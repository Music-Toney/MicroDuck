# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

import onnxruntime as ort
import numpy as np

from constants import MOTOR_TO_ID, NEUTRAL_POSE, KP_DEFAULT, KP_RL, OBSERVATION_DOF_ORDER
from controller import ControllerProtocol
from imu_reader import quat_apply_inverse
from observer import Observation
from moves.move import MotorCommand, Move, MoveState


# Set to True to log motor positions and voltages during the walk move
# Note: requires to set observe_voltage = True in the Observer to log voltages
LOGGING = False

# Policy name
AGENT_NAME = "walk.onnx"


class WalkMove(Move):
    """Walk using a RL policy trained in simulation."""

    def __init__(self, controller: ControllerProtocol | None = None, *, reversed_joints: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._controller = controller
        self._joint_signs = {
            name: -1.0 if name in reversed_joints else 1.0
            for name in OBSERVATION_DOF_ORDER
        }
        self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)
        self._transition_duration_s = 1.5
        self._transition_start_s: float | None = None
        self._transition_pose: dict[str, float] = {}
        self._balance_blend_start_s: float | None = None

        # Load ONNX policy
        self._ort_session = ort.InferenceSession(f"src/agents/{AGENT_NAME}")

        self.action_scale = 1.0

        # Reference pose: read from ONNX metadata
        meta = self._ort_session.get_modelmeta().custom_metadata_map
        names = meta["joint_names"].split(",")
        positions = [float(v) for v in meta["default_joint_pos"].split(",")]
        if names != OBSERVATION_DOF_ORDER:
            raise ValueError(
                "ONNX joint_names order does not match OBSERVATION_DOF_ORDER: "
                f"{names} != {OBSERVATION_DOF_ORDER}"
            )
        self._default_pose: dict[str, float] = dict(zip(names, positions))

        # Detect reference phase from model input size:
        # base_obs = gyro(3) + proj_grav(3) + pos(N) + vel(N) + action(N) + cmd(3)
        # phase_obs = base_obs + phase(2)
        base_obs_size = 3 + 3 + 3 * len(OBSERVATION_DOF_ORDER) + 3
        self._use_reference_phase: bool = self._ort_session.get_inputs()[0].shape[1] > base_obs_size
        self._phase_step = 0
        self._phase_total_steps = 20

        # Safety parameters
        self._projected_gravity_z_threshold = -0.5  # Threshold for detecting a fall based on projected gravity

        # Logging
        self.position = {name: [] for name in MOTOR_TO_ID}
        self.voltage = {name: [] for name in MOTOR_TO_ID}
        
    def on_start(self, obs: Observation, command: MotorCommand) -> None:
        if self._transition_start_s is None:
            self._transition_start_s = obs.robot_state.time_s
            self._transition_pose = {
                name: obs.robot_state.motor_positions.get(name, NEUTRAL_POSE[name])
                for name in self._default_pose
            }
            self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)
            self._phase_step = 0

        elapsed_s = max(0.0, obs.robot_state.time_s - self._transition_start_s)
        progress = min(elapsed_s / self._transition_duration_s, 1.0)
        smooth_progress = progress * progress * (3.0 - 2.0 * progress)
        for name, start in self._transition_pose.items():
            target = self._joint_signs[name] * self._default_pose[name]
            command.target_angles[name] = start + smooth_progress * (target - start)

        if progress >= 1.0:
            self._set_kp(KP_RL)
            self._transition_start_s = None
            self._transition_pose.clear()
            if not any(abs(value) > 1e-6 for value in obs.user_input.velocity.values()):
                self._balance_blend_start_s = obs.robot_state.time_s
            self.state = MoveState.ACTIVE

    def _set_kp(self, kp: int) -> None:
        if self._controller is not None:
            ids = list(MOTOR_TO_ID.values())
            self._controller.sync_write_kp(ids, [kp] * len(ids))

    def step(self, obs: Observation, command: MotorCommand) -> None:
        # Update reference phase
        if self._use_reference_phase:
            commanded_vel = np.mean([np.abs(obs.user_input.velocity["vx"]), np.abs(obs.user_input.velocity["vy"]), np.abs(obs.user_input.velocity["vtheta"])])
            if commanded_vel > 0.01:
                self._phase_step += 1
            else:
                self._phase_step = 0

        # Safety check is in body frame. The policy projected_gravity is in the
        # mounted IMU frame, where upright z is not expected to be -1.
        body_projected_gravity = obs.robot_state.projected_gravity
        if obs.robot_state.body_quat:
            body_projected_gravity = quat_apply_inverse(obs.robot_state.body_quat, [0.0, 0.0, -1.0])
        if body_projected_gravity[2] > self._projected_gravity_z_threshold:
            return
        
        # Run policy
        input_obs = self.build_observation(obs)
        ort_inputs = {self._ort_session.get_inputs()[0].name: [input_obs]}
        ort_outs = self._ort_session.run(None, ort_inputs)
        action = ort_outs[0][0]
        if self._balance_blend_start_s is not None:
            progress = min((obs.robot_state.time_s - self._balance_blend_start_s) / 0.3, 1.0)
            action = action * (progress * progress * (3.0 - 2.0 * progress))
            if progress >= 1.0:
                self._balance_blend_start_s = None
        self._last_action = action.tolist()

        # Update command
        for i, name in enumerate(OBSERVATION_DOF_ORDER):
            target = self._default_pose[name] + action[i] * self.action_scale
            command.target_angles[name] = self._joint_signs[name] * target

        # Log positions and voltages
        if LOGGING:
            for name in MOTOR_TO_ID.keys():
                self.position[name].append(obs.robot_state.motor_positions[name])
                self.voltage[name].append(obs.robot_state.motor_voltages[name])

    def build_observation(self, obs: Observation) -> list[float]:
        """Build policy observation from robot state."""
        input_obs = []
        
        # IMU data: gyroscope and projected gravity in the policy IMU frame
        input_obs.extend(obs.robot_state.policy_gyro or obs.robot_state.gyro)
        input_obs.extend(obs.robot_state.projected_gravity)
        
        # Motor positions
        for name in OBSERVATION_DOF_ORDER:
            input_obs.append(self._joint_signs[name] * obs.robot_state.motor_positions[name] - self._default_pose[name])
        
        # Motor velocities
        for name in OBSERVATION_DOF_ORDER:
            input_obs.append(self._joint_signs[name] * obs.robot_state.motor_velocities[name])
        
        # Last action
        input_obs.extend(self._last_action)

        # Command
        input_obs.append(obs.user_input.velocity["vx"])
        input_obs.append(obs.user_input.velocity["vy"])
        input_obs.append(obs.user_input.velocity["vtheta"])

        # Reference phase
        if self._use_reference_phase:
            reference_phase = (self._phase_step % self._phase_total_steps) / self._phase_total_steps * 2 * np.pi
            input_obs.append(np.cos(reference_phase))
            input_obs.append(np.sin(reference_phase))

        return input_obs

    def on_stop(self, obs: Observation, command: MotorCommand) -> None:
        self._transition_start_s = None
        self._transition_pose.clear()
        self._balance_blend_start_s = None
        self._set_kp(KP_DEFAULT)
        self.state = MoveState.INACTIVE

        # Save json logs
        if LOGGING:
            import json
            with open("walk_log.json", "w") as f:
                json.dump({
                    "position": self.position,
                    "voltage": self.voltage,
                }, f, indent=4)
