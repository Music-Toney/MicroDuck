import json
import sqlite3
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, perf_counter, sleep, time_ns
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import numpy as np

from constants import IMU_MOUNT_QUAT, OBSERVATION_DOF_ORDER
from gait_upload import GaitUploader
from imu_reader import IMUSnapshot, _normalize_quat, _quat_conj, quat_apply_inverse
from observer import Observer, RobotState


def device_state():
    return RobotState(
        captured_at_ns=time_ns(), imu_valid=True,
        body_quat=[1.0, 0.0, 0.0, 0.0], gyro=[0.1, -0.2, 0.3], acc=[9.81, 0.0, 0.0],
        motor_positions=dict.fromkeys(OBSERVATION_DOF_ORDER, 0.1),
        motor_velocities=dict.fromkeys(OBSERVATION_DOF_ORDER, -0.2),
    )


class IngestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, response):
        body = json.dumps(response).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.server.online:
            self.reply(503, {})
            return
        path = urlsplit(self.path)
        session = path.path.rsplit("/", 1)[-1]
        query = parse_qs(path.query)
        first = int(query["first_frame_seq"][0])
        expected = int(query["expected_frames"][0])
        missing = [[seq, seq] for seq in range(first, first + expected) if (session, seq) not in self.server.stored]
        self.reply(200, {"missing_ranges": missing, "stored_frames": expected - len(missing), "expected_frames": expected})

    def do_POST(self):
        payload = self.rfile.read(int(self.headers["Content-Length"]))
        frame = json.loads(payload)
        sequence = frame["frame_seq"]
        self.server.posts.append(payload)
        if sequence == 1:
            self.reply(422, {})
            return
        self.server.stored[(frame["session_id"], sequence)] = payload
        if sequence == 0:
            self.close_connection = True  # Stored successfully, but the response was lost.
            return
        self.reply(200, {"accepted": False, "frame_seq": sequence})

    def log_message(self, *args):
        pass


class GaitUploadTest(unittest.TestCase):
    def test_offline_walks_are_saved_as_separate_sessions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gait.sqlite3"
            uploader = GaitUploader("http://127.0.0.1:1", "microduck-test", path)
            state = device_state()
            targets = {"left_knee": 0.5}
            try:
                uploader.record(False, state, targets)
                uploader.record(True, state, targets)
                uploader.record(True, RobotState(), targets)
                uploader.record(True, state, targets)
                uploader.record(False, state, targets)
                uploader.record(True, state, targets)
            finally:
                uploader.close()

            with sqlite3.connect(path) as db:
                frames = [json.loads(row[0]) for row in db.execute("SELECT payload FROM pending_frames ORDER BY rowid")]

        self.assertEqual([frame["frame_seq"] for frame in frames], [0, 1, 0])
        self.assertEqual(frames[0]["session_id"], frames[1]["session_id"])
        self.assertNotEqual(UUID(frames[0]["session_id"]), UUID(frames[2]["session_id"]))
        first = frames[0]
        self.assertEqual(first["sender_id"], "microduck-test")
        self.assertAlmostEqual(datetime.fromisoformat(first["captured_at"]).timestamp(), state.captured_at_ns / 1e9, places=5)
        self.assertEqual(first["imu"]["accel_m_s2"], [9.81, 0.0, 0.0])
        self.assertEqual(first["imu"]["orientation_wxyz"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual([joint["name"] for joint in first["joints"]], OBSERVATION_DOF_ORDER)
        knee = next(joint for joint in first["joints"] if joint["name"] == "left_knee")
        self.assertEqual(knee, {"name": "left_knee", "position_rad": 0.1, "velocity_rad_s": -0.2, "target_rad": 0.5})

    def test_reopens_spool_and_resumes_after_a_lost_ack(self):
        with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), IngestHandler) as server:
            server.online = False
            server.posts = []
            server.stored = {}
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                path = Path(directory) / "gait.sqlite3"
                origin = f"http://127.0.0.1:{server.server_port}"
                uploader = GaitUploader(origin, "microduck-test", path)
                try:
                    for _ in range(3):
                        uploader.record(True, device_state(), {})
                finally:
                    uploader.close()

                with sqlite3.connect(path) as db:
                    originals = [row[0] for row in db.execute("SELECT payload FROM pending_frames ORDER BY rowid")]
                self.assertEqual(len(originals), 3)
                self.assertEqual(server.posts, [])
                server.online = True
                uploader = GaitUploader(origin, "microduck-renamed", path)
                try:
                    with sqlite3.connect(path) as db:
                        deadline = monotonic() + 5.0
                        pending = None
                        while monotonic() < deadline:
                            pending = db.execute("SELECT payload, rejected_status FROM pending_frames").fetchall()
                            if pending == [(originals[1], 422)]:
                                break
                            sleep(0.02)
                    self.assertEqual(pending, [(originals[1], 422)])
                    self.assertEqual(server.posts, originals)
                    self.assertEqual(sorted(seq for _, seq in server.stored), [0, 2])
                finally:
                    uploader.close()
            finally:
                server.shutdown()
                thread.join()


class ObserverTest(unittest.TestCase):
    def test_hardware_observer_uses_one_snapshot_for_all_imu_fields(self):
        mount = _normalize_quat(IMU_MOUNT_QUAT)
        raw_quat = _quat_conj(mount)  # The body is level with zero yaw.
        raw_gyro = tuple(quat_apply_inverse(raw_quat, (0.1, 0.2, 0.3)))

        class Controller:
            def __init__(self):
                self.snapshot_reads = 0

            def sync_read_present_position(self, ids):
                return [0.1] * len(ids)

            def sync_read_present_velocity(self, ids):
                return [-0.2] * len(ids)

            def read_imu_snapshot(self):
                self.snapshot_reads += 1
                return IMUSnapshot(perf_counter(), raw_quat, raw_gyro, (9.81, 0, 0), True, 0)

        controller = Controller()
        state = Observer(controller).read_state(0.02)
        self.assertEqual(controller.snapshot_reads, 1)
        self.assertTrue(state.imu_valid)
        self.assertEqual(state.acc, [9.81, 0, 0])
        self.assertEqual(state.gyro, list(raw_gyro))
        np.testing.assert_allclose(state.body_quat, (1, 0, 0, 0), atol=1e-6)
        np.testing.assert_allclose(state.policy_gyro, (0.3, 0.2, -0.1), atol=1e-6)
        np.testing.assert_allclose(state.projected_gravity, (1, 0, 0), atol=1e-6)
        self.assertGreater(state.captured_at_ns, 0)
