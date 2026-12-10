import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from constants import KP_DEFAULT, KP_RL, MOTOR_TO_ID, NEUTRAL_POSE, OBSERVATION_DOF_ORDER
from input.input_source import UserInput
from moves.move import MotorCommand, MoveState
from moves.walk import WalkMove
from observer import Observation, RobotState


class WalkMoveTest(unittest.TestCase):
    def setUp(self):
        self.controller = Mock()
        self.policy = Mock()
        self.policy.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map={
            "joint_names": ",".join(OBSERVATION_DOF_ORDER),
            "default_joint_pos": ",".join("0.2" for _ in OBSERVATION_DOF_ORDER),
        })
        self.policy.get_inputs.return_value = [SimpleNamespace(name="obs", shape=(1, 51))]
        self.policy.run.return_value = [np.full((1, len(OBSERVATION_DOF_ORDER)), 0.1)]
        with patch("moves.walk.ort.InferenceSession", return_value=self.policy):
            self.move = WalkMove(controller=self.controller)
        self.move.state = MoveState.STARTING

    def tick(self, time_s, vx=0.0, positions=NEUTRAL_POSE, velocities=None):
        state = RobotState(
            time_s=time_s, body_quat=[1, 0, 0, 0], gyro=[0, 0, 0], projected_gravity=[1, 0, 0],
            motor_positions=positions,
            motor_velocities=dict.fromkeys(OBSERVATION_DOF_ORDER, 0.0) | (velocities or {}),
        )
        obs = Observation(state, UserInput(velocity={"vx": vx, "vy": 0.0, "vtheta": 0.0}))
        command = MotorCommand()
        if self.move.state == MoveState.STARTING:
            self.move.on_start(obs, command)
        else:
            self.move.step(obs, command)
        return command.target_angles

    def test_enabling_walk_at_zero_blends_in_the_policy(self):
        self.assertEqual(self.tick(0.0), NEUTRAL_POSE)
        self.assertAlmostEqual(self.tick(0.75)["right_ankle"], (NEUTRAL_POSE["right_ankle"] + 0.2) / 2)
        self.assertAlmostEqual(self.tick(1.5)["right_ankle"], 0.2)
        self.assertEqual(self.move.state, MoveState.ACTIVE)
        self.policy.run.assert_not_called()
        self.assertAlmostEqual(self.tick(1.65)["right_ankle"], 0.25)
        self.assertAlmostEqual(self.tick(1.8)["right_ankle"], 0.3)
        observed = self.policy.run.call_args.args[1]["obs"][0]
        self.assertEqual(observed[-3:], [0.0, 0.0, 0.0])
        self.assertEqual(self.policy.run.call_count, 2)
        self.controller.sync_write_kp.assert_called_once_with(list(MOTOR_TO_ID.values()), [KP_RL] * len(MOTOR_TO_ID))

    def test_zero_speed_keeps_the_policy_running_until_walk_is_disabled(self):
        self.tick(0.0, vx=0.05)
        self.assertAlmostEqual(self.tick(1.5, vx=0.05)["right_ankle"], 0.2)
        self.policy.run.assert_not_called()
        self.assertAlmostEqual(self.tick(1.52, vx=0.05)["right_ankle"], 0.3)
        self.assertAlmostEqual(self.tick(1.54)["right_ankle"], 0.3)
        self.assertEqual(self.policy.run.call_count, 2)

        self.move.on_stop(Observation(), MotorCommand())
        self.assertEqual(self.move.state, MoveState.INACTIVE)
        ids = list(MOTOR_TO_ID.values())
        self.assertEqual(self.controller.sync_write_kp.call_args_list,
                         [call(ids, [KP_RL] * len(ids)), call(ids, [KP_DEFAULT] * len(ids))])

    def test_reversed_hardware_head_and_neck_use_matching_policy_feedback(self):
        reversed_joints = ("head_pitch", "neck_pitch")
        with patch("moves.walk.ort.InferenceSession", return_value=self.policy):
            self.move = WalkMove(controller=self.controller, reversed_joints=reversed_joints)
        self.move.state = MoveState.STARTING
        starting = self.tick(0.0, vx=0.05)
        halfway = self.tick(0.75, vx=0.05)
        at_reference = self.tick(1.5, vx=0.05)
        positions = dict(NEUTRAL_POSE, head_pitch=-0.15, neck_pitch=-0.15)
        velocities = dict.fromkeys(reversed_joints, -0.4)
        targets = self.tick(1.52, vx=0.05, positions=positions, velocities=velocities)
        observed = self.policy.run.call_args.args[1]["obs"][0]
        for name in reversed_joints:
            with self.subTest(joint=name):
                self.assertAlmostEqual(starting[name], NEUTRAL_POSE[name])
                self.assertAlmostEqual(halfway[name], (NEUTRAL_POSE[name] - 0.2) / 2)
                self.assertAlmostEqual(at_reference[name], -0.2)
                self.assertAlmostEqual(targets[name], -0.3)
                joint = OBSERVATION_DOF_ORDER.index(name)
                self.assertAlmostEqual(observed[6 + joint], -0.05)
                self.assertAlmostEqual(observed[6 + len(OBSERVATION_DOF_ORDER) + joint], 0.4)
        self.assertAlmostEqual(targets["head_yaw"], 0.3)

        standby = MotorCommand()
        self.move.on_stop(Observation(), standby)
        self.assertEqual(standby.target_angles, NEUTRAL_POSE)
