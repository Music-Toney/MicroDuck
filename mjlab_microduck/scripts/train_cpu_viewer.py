"""Watch a short Microduck PPO training run in the native MuJoCo viewer."""

import argparse
import os
from contextlib import chdir
from dataclasses import asdict
from tempfile import TemporaryDirectory
from time import perf_counter, sleep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--steps-per-second",
        type=int,
        default=5,
        help="Maximum training environment steps per wall-clock second (default: 5)",
    )
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.steps_per_second < 1:
        parser.error("--steps-per-second must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    with TemporaryDirectory(prefix="microduck-training-") as run_dir, chdir(run_dir):
        train_with_viewer(args.iterations, args.steps_per_second, run_dir)


def train_with_viewer(iterations: int, steps_per_second: int, log_dir: str) -> None:
    import mujoco.viewer
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    import mjlab_microduck.tasks  # noqa: F401

    task = "Mjlab-Velocity-Microduck"
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(task)
    agent_cfg.logger = "tensorboard"
    agent_cfg.algorithm.num_learning_epochs = 1
    env_cfg.seed = agent_cfg.seed
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    step_interval = 1 / steps_per_second
    sim = env.sim
    model = sim.mj_model
    display_data = mujoco.MjData(model)

    class VisibleTrainingEnv(RslRlVecEnvWrapper):
        def step(self, actions):
            if not viewer.is_running():
                raise KeyboardInterrupt
            started = perf_counter()
            observations = super().step(actions)
            with viewer.lock():
                display_data.qpos[:] = sim.data.qpos[0].numpy()
                display_data.qvel[:] = sim.data.qvel[0].numpy()
                mujoco.mj_forward(model, display_data)
            viewer.sync()
            sleep(max(0.0, step_interval - (perf_counter() - started)))
            return observations

    try:
        with mujoco.viewer.launch_passive(
            model, display_data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = env.scene["robot"].indexing.root_body_id
                viewer.cam.distance = env_cfg.viewer.distance
                viewer.cam.azimuth = env_cfg.viewer.azimuth
                viewer.cam.elevation = env_cfg.viewer.elevation
            wrapped = VisibleTrainingEnv(env, clip_actions=agent_cfg.clip_actions)
            runner_cls = load_runner_cls(task)
            runner = runner_cls(wrapped, asdict(agent_cfg), log_dir, device="cpu")
            print(
                f"MuJoCo window ready. CPU training capped at {steps_per_second} steps/s.",
                flush=True,
            )
            runner.learn(num_learning_iterations=iterations)
    except KeyboardInterrupt:
        print("Training stopped.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
