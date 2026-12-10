import socket
import struct
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch
from uuid import UUID

from constants import OBSERVATION_DOF_ORDER
from gait_preview import GaitPreviewSender
from observer import RobotState


PACKET = struct.Struct("!4s16sQQB52f")
SENDER_ID = "microduck-test"


class GaitPreviewTest(unittest.TestCase):
    def setUp(self):
        self.receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(self.receiver.close)
        self.receiver.bind(("127.0.0.1", 0))
        self.receiver.settimeout(0.1)
        self.preview = GaitPreviewSender(*self.receiver.getsockname(), SENDER_ID)
        self.addCleanup(self.preview.close)
        self.names = OBSERVATION_DOF_ORDER
        self.positions = [index / 8 for index in range(len(self.names))]
        self.velocities = [-value for value in self.positions]
        self.targets = [value + 2 for value in self.positions]
        self.commands = dict(reversed(list(zip(self.names, self.targets))))
        self.state = RobotState(
            captured_at_ns=1_791_234_567_890_123_456,
            imu_valid=True,
            quat=[1.0, 0.0, 0.0, 0.0],
            body_quat=[0.5, -0.5, 0.5, -0.5],
            gyro=[0.125, 0.25, -0.5],
            acc=[1.0, -2.0, 9.75],
            motor_positions=dict(reversed(list(zip(self.names, self.positions)))),
            motor_velocities=dict(reversed(list(zip(self.names, self.velocities)))),
        )

    def test_sends_valid_control_frames_in_one_session(self):
        self.preview.record(replace(self.state, imu_valid=False), self.commands)
        self.preview.record(self.state, self.commands)
        self.preview.record(self.state, self.commands)
        self.preview.record(replace(self.state, imu_valid=False), self.commands)
        self.preview.record(self.state, self.commands)

        datagrams = [self.receiver.recv(1024) for _ in range(3)]
        first, second, third = [PACKET.unpack_from(data) for data in datagrams]
        with self.assertRaises(TimeoutError):
            self.receiver.recv(1024)

        magic, session_id, sequence, timestamp, sender_len, *values = first
        self.assertEqual(magic, b"MDP1")
        self.assertEqual(UUID(bytes=session_id).version, 4)
        self.assertEqual(timestamp, self.state.captured_at_ns)
        self.assertEqual(sender_len, len(SENDER_ID))
        self.assertEqual(datagrams[0][PACKET.size:], SENDER_ID.encode("ascii"))
        self.assertEqual(values, self.state.body_quat + self.state.gyro + self.state.acc
                         + self.positions + self.velocities + self.targets)
        self.assertEqual([sequence, second[2], third[2]], [0, 1, 2])
        self.assertEqual(session_id, second[1])
        self.assertEqual(session_id, third[1])

    def test_skips_incomplete_samples(self):
        self.preview.record(self.state, {})
        self.preview.record(self.state, self.commands)

        frame = PACKET.unpack_from(self.receiver.recv(1024))
        self.assertEqual(frame[2], 0)
        self.assertEqual(list(frame[-14:]), self.targets)
        with self.assertRaises(TimeoutError):
            self.receiver.recv(1024)

    def test_drops_socket_errors_without_retrying_the_sample(self):
        preview_socket = Mock()
        preview_socket.sendto.side_effect = [BlockingIOError, OSError, None]
        with patch("gait_preview.socket.socket", return_value=preview_socket):
            preview = GaitPreviewSender(*self.receiver.getsockname(), SENDER_ID)

        try:
            for _ in range(3):
                preview.record(self.state, self.commands)
        finally:
            preview.close()

        preview_socket.setblocking.assert_called_once_with(False)
        preview_socket.close.assert_called_once_with()
        attempts = [PACKET.unpack_from(call.args[0]) for call in preview_socket.sendto.call_args_list]
        self.assertEqual([frame[2] for frame in attempts], [0, 1, 2])
