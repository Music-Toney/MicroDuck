# SPDX-License-Identifier: GPL-3.0-or-later

"""Send live control samples to Rob-Data over UDP."""

import socket
import struct
from typing import TYPE_CHECKING
from uuid import uuid4

from constants import OBSERVATION_DOF_ORDER

if TYPE_CHECKING:
    from observer import RobotState


FRAME = struct.Struct("!4s16sQQB52f")


class GaitPreviewSender:
    def __init__(self, host: str, port: int, sender_id: str):
        if not (1 <= len(sender_id) <= 64 and sender_id.isascii()
                and all(char.isalnum() or char in "_.-" for char in sender_id)):
            raise ValueError("Invalid gait preview sender ID")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid gait preview port")
        address = socket.inet_pton(socket.AF_INET, host)
        self._destination = (socket.inet_ntop(socket.AF_INET, address), port)
        self._sender_id = sender_id.encode("ascii")
        self._session_id = uuid4().bytes
        self._sequence = 0

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setblocking(False)
        except OSError:
            self._socket.close()
            raise

    def record(self, state: "RobotState", targets: dict[str, float]) -> None:
        if not state.imu_valid:
            return

        try:
            frame = FRAME.pack(
                b"MDP1", self._session_id, self._sequence, state.captured_at_ns, len(self._sender_id),
                *state.body_quat, *state.gyro, *state.acc,
                *(state.motor_positions[name] for name in OBSERVATION_DOF_ORDER),
                *(state.motor_velocities[name] for name in OBSERVATION_DOF_ORDER),
                *(targets[name] for name in OBSERVATION_DOF_ORDER),
            )
        except (KeyError, OverflowError, struct.error):
            return

        self._sequence += 1
        try:
            self._socket.sendto(frame + self._sender_id, self._destination)
        except OSError:
            # An unavailable route or full send buffer may drop this preview frame.
            pass

    def close(self) -> None:
        self._socket.close()
