# SPDX-License-Identifier: GPL-3.0-or-later

"""Persist and upload real-robot gait frames outside the motor control loop."""

import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

from constants import OBSERVATION_DOF_ORDER
from observer import RobotState


LOGGER = logging.getLogger(__name__)
DEVICE_API = "/api/ingest/device"
MAX_FRAME_BYTES = 16 * 1024
BATCH_SIZE = 64
WRITE_INTERVAL_S = 0.1
PERMANENT_REJECTIONS = {409, 413, 422}


def _encode_frame(sender_id, session_id, sequence, state, targets):
    joints = []
    for name in OBSERVATION_DOF_ORDER:
        joint = {
            "name": name,
            "position_rad": float(state.motor_positions[name]),
            "velocity_rad_s": float(state.motor_velocities[name]),
        }
        for field, readings in (
            ("target_rad", targets), ("current_a", state.motor_currents),
            ("voltage_v", state.motor_voltages),
        ):
            if name in readings:
                joint[field] = float(readings[name])
        joints.append(joint)

    frame = {
        "sender_id": sender_id,
        "session_id": session_id,
        "frame_seq": sequence,
        "captured_at": datetime.fromtimestamp(state.captured_at_ns / 1e9, timezone.utc).isoformat(),
        "imu": {
            "orientation_wxyz": state.body_quat,
            "gyro_rad_s": state.gyro,
            "accel_m_s2": state.acc,
        },
        "joints": joints,
    }
    payload = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError("Frame exceeds 16 KiB")
    return payload


class GaitUploader:
    def __init__(self, server_url: str, sender_id: str, spool: Path):
        server = urlsplit(server_url)
        if (server.scheme not in {"http", "https"} or not server.hostname
                or server.path not in {"", "/"} or server.query or server.fragment or server.username is not None):
            raise ValueError("Gait upload server must be an HTTP(S) origin")
        if not (1 <= len(sender_id) <= 64 and sender_id.isascii()
                and all(char.isalnum() or char in "_.-" for char in sender_id)):
            raise ValueError("Invalid gait upload sender ID")
        connection_type = HTTPSConnection if server.scheme == "https" else HTTPConnection
        self._http = connection_type(server.hostname, server.port, timeout=1.0)
        self._sender_id = sender_id
        self._spool = spool
        self._session_id: str | None = None
        self._samples: Queue[tuple[str, RobotState, dict[str, float]]] = Queue(maxsize=250)
        self._dropped = 0
        self._writer_stop = Event()
        self._sender_stop = Event()
        self._spooled = Event()

        spool.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS pending_frames (
                    sender_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    frame_seq INTEGER NOT NULL,
                    payload BLOB NOT NULL,
                    rejected_status INTEGER,
                    PRIMARY KEY (sender_id, session_id, frame_seq)
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS pending_session_order
                ON pending_frames (sender_id, session_id, frame_seq) WHERE rejected_status IS NULL
            """)

        self._writer = Thread(target=self._write_samples, name="gait-spool", daemon=True)
        self._sender = Thread(target=self._send_pending, name="gait-upload", daemon=True)
        self._writer.start()
        self._sender.start()

    def record(self, walking: bool, state: RobotState, targets: dict[str, float]) -> None:
        if not walking:
            self._session_id = None
            return
        if self._session_id is None:
            self._session_id = str(uuid4())
        if not state.imu_valid:
            return
        try:
            self._samples.put_nowait((self._session_id, state, targets))
        except Full:
            self._dropped += 1

    def close(self) -> None:
        deadline = monotonic() + 1.5
        self._sender_stop.set()
        self._spooled.set()
        self._writer_stop.set()
        self._writer.join(timeout=max(0.0, deadline - monotonic()))
        if self._writer.is_alive():
            LOGGER.warning("Gait spool did not finish writing before shutdown")
        self._sender.join(timeout=max(0.0, deadline - monotonic()))

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._spool, timeout=1.0)

    def _write_samples(self) -> None:
        last_session = None
        sequence = 0
        warned_invalid = False
        reported_drops = 0
        try:
            with closing(self._connect()) as db:
                while not self._writer_stop.wait(WRITE_INTERVAL_S) or not self._samples.empty():
                    rows = []
                    for _ in range(BATCH_SIZE):
                        try:
                            session, state, targets = self._samples.get_nowait()
                        except Empty:
                            break
                        if session != last_session:
                            last_session, sequence = session, 0
                        try:
                            payload = _encode_frame(self._sender_id, session, sequence, state, targets)
                        except (KeyError, ValueError, TypeError) as error:
                            if not warned_invalid:
                                LOGGER.warning("Skipping invalid gait sample: %s", error)
                                warned_invalid = True
                            continue
                        warned_invalid = False
                        rows.append((self._sender_id, session, sequence, payload))
                        sequence += 1

                    if rows:
                        self._save_rows(db, rows)
                        self._spooled.set()
                    if self._dropped != reported_drops:
                        reported_drops = self._dropped
                        LOGGER.warning("Gait spool queue full; skipped %d samples so far", reported_drops)
        except sqlite3.Error as error:
            LOGGER.error("Could not persist gait samples: %s", error)

    def _save_rows(self, db, rows) -> None:
        while True:
            try:
                with db:
                    db.executemany("INSERT OR IGNORE INTO pending_frames VALUES (?, ?, ?, ?, NULL)", rows)
                return
            except sqlite3.Error as error:
                if self._writer_stop.wait(1.0):
                    raise
                LOGGER.warning("Gait spool write failed, retrying: %s", error)

    def _request(self, method, path, payload=None):
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        self._http.request(method, DEVICE_API + path, body=payload, headers=headers)
        response = self._http.getresponse()
        reply = response.read(MAX_FRAME_BYTES + 1)
        if len(reply) > MAX_FRAME_BYTES:
            raise ValueError("Rob-Data response exceeds 16 KiB")
        return response.status, reply

    def _missing_frames(self, sender, session, first, last) -> set[int]:
        expected = last - first + 1
        query = urlencode({"first_frame_seq": first, "expected_frames": expected})
        status, body = self._request("GET", f"/sessions/{sender}/{session}?{query}")
        if status != 200:
            raise ValueError(f"Session status HTTP {status}")
        reply = json.loads(body)
        if not isinstance(reply, dict) or reply.get("expected_frames") != expected:
            raise ValueError("Unexpected session status response")
        ranges = reply.get("missing_ranges")
        if not isinstance(ranges, list):
            raise ValueError("Missing session frame ranges")
        missing = set()
        for span in ranges:
            if (not isinstance(span, list) or len(span) != 2
                    or not all(type(value) is int for value in span)
                    or not first <= span[0] <= span[1] <= last):
                raise ValueError("Invalid missing frame range")
            missing.update(range(span[0], span[1] + 1))
        if reply.get("stored_frames") != expected - len(missing):
            raise ValueError("Inconsistent session status response")
        return missing

    def _upload_batch(self, db) -> bool:
        start = db.execute("""
            SELECT sender_id, session_id, frame_seq FROM pending_frames
            WHERE rejected_status IS NULL ORDER BY rowid LIMIT 1
        """).fetchone()
        if start is None:
            return False
        sender, session, first = start
        rows = db.execute("""
            SELECT frame_seq, payload FROM pending_frames WHERE rejected_status IS NULL
            AND sender_id = ? AND session_id = ? AND frame_seq BETWEEN ? AND ? ORDER BY frame_seq
        """, (sender, session, first, first + BATCH_SIZE - 1)).fetchall()
        missing = self._missing_frames(sender, session, first, rows[-1][0])
        confirmed = []
        rejected = []
        try:
            for sequence, payload in rows:
                if self._sender_stop.is_set():
                    break
                key = sender, session, sequence
                if sequence not in missing:
                    confirmed.append(key)
                    continue
                status, body = self._request("POST", "/frames", payload)
                if status in PERMANENT_REJECTIONS:
                    LOGGER.error("Rob-Data rejected gait frame %s/%d: HTTP %d", session, sequence, status)
                    rejected.append((status, *key))
                    continue
                if status != 200:
                    raise ValueError(f"Frame upload HTTP {status}")
                reply = json.loads(body)
                if (not isinstance(reply, dict) or reply.get("frame_seq") != sequence
                        or type(reply.get("accepted")) is not bool):
                    raise ValueError("Unexpected frame acknowledgement")
                confirmed.append(key)
        finally:
            with db:
                db.executemany("""
                    DELETE FROM pending_frames WHERE sender_id = ? AND session_id = ? AND frame_seq = ?
                """, confirmed)
                db.executemany("""
                    UPDATE pending_frames SET rejected_status = ?
                    WHERE sender_id = ? AND session_id = ? AND frame_seq = ?
                """, rejected)
        return True

    def _send_pending(self) -> None:
        retry_s = 1.0
        try:
            with closing(self._connect()) as db:
                while not self._sender_stop.is_set():
                    self._spooled.clear()
                    try:
                        sent = self._upload_batch(db)
                    except (OSError, HTTPException, ValueError, sqlite3.Error) as error:
                        self._http.close()
                        if retry_s == 1.0:
                            LOGGER.warning("Gait upload unavailable; retaining local frames: %s", error)
                        self._sender_stop.wait(retry_s)
                        retry_s = min(10.0, retry_s * 2)
                        continue
                    retry_s = 1.0
                    if not sent:
                        self._spooled.wait(1.0)
        except sqlite3.Error as error:
            LOGGER.error("Could not read pending gait frames: %s", error)
        finally:
            self._http.close()
