#!/usr/bin/env python3
"""Wrapper script to train Unitree Go2 using Isaac Lab.

Maps simplified task names and arguments to the correct Isaac Lab training scripts.

Usage (from workspace/IsaacLab/source/isaaclab_tasks/):
    python tasks/locomotion/velocity/vel_train.py --task=go2_flat --max_steps=5
    python tasks/locomotion/velocity/vel_train.py --task=go2_rough --rl_backend=sb3
    python tasks/locomotion/velocity/vel_train.py --task=go2_flat --num_envs=128
"""

import argparse
import os
import sys

ISAACLAB_PATH = "/home/chou/.openclaw/workspace/IsaacLab"

# Map simplified task names to Isaac Lab task IDs
TASK_MAP = {
    "go2_flat": "Isaac-Velocity-Flat-Unitree-Go2-v0",
    "go2_rough": "Isaac-Velocity-Rough-Unitree-Go2-v0",
    "go2_flat_play": "Isaac-Velocity-Flat-Unitree-Go2-Play-v0",
    "go2_rough_play": "Isaac-Velocity-Rough-Unitree-Go2-Play-v0",
}

# Map RL backend names to script subdirectories
RL_BACKEND_MAP = {
    "rsl_rl": "rsl_rl",
    "sb3": "sb3",
    "skrl": "skrl",
    "rl_games": "rl_games",
}


def main():
    parser = argparse.ArgumentParser(
        description="Train Unitree Go2 with Isaac Lab",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Task names:
  go2_flat   -> Isaac-Velocity-Flat-Unitree-Go2-v0   (flat terrain)
  go2_rough  -> Isaac-Velocity-Rough-Unitree-Go2-v0  (rough terrain)

Examples:
  python vel_train.py --task=go2_flat --max_steps=5
  python vel_train.py --task=go2_rough --rl_backend=sb3
  python vel_train.py --task=go2_flat --num_envs=128 --device=cuda:0
""",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="go2_flat",
        choices=list(TASK_MAP.keys()),
        help="Task to train: go2_flat or go2_rough (default: go2_flat)",
    )
    parser.add_argument(
        "--rl_backend",
        type=str,
        default="rsl_rl",
        choices=list(RL_BACKEND_MAP.keys()),
        help="RL framework to use (default: rsl_rl)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Max training iterations (each ~100 policy updates)",
    )
    parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--device", type=str, default=None, help="Training device (e.g., cuda:0)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args, extra_args = parser.parse_known_args()

    # Set required environment variables for Jetson/Isaac Sim
    os.environ["ACCEPT_EULA"] = "Y"
    ld_preload = os.environ.get("LD_PRELOAD", "")
    libgomp = "/lib/aarch64-linux-gnu/libgomp.so.1"
    if libgomp not in ld_preload:
        os.environ["LD_PRELOAD"] = (ld_preload + ":" + libgomp).lstrip(":")

    # Resolve task ID and backend
    task_id = TASK_MAP[args.task]
    backend = RL_BACKEND_MAP[args.rl_backend]

    # Path to the actual training script
    train_script = os.path.join(
        ISAACLAB_PATH, "scripts", "reinforcement_learning", backend, "train.py"
    )
    if not os.path.isfile(train_script):
        print(f"[ERROR] Training script not found: {train_script}")
        sys.exit(1)

    # Path to isaaclab.sh launcher
    isaaclab_sh = os.path.join(ISAACLAB_PATH, "isaaclab.sh")
    if not os.path.isfile(isaaclab_sh):
        print(f"[ERROR] isaaclab.sh not found: {isaaclab_sh}")
        sys.exit(1)

    # Build command
    cmd = [isaaclab_sh, "-p", train_script, "--task", task_id, "--headless"]

    if args.max_steps is not None:
        cmd += ["--max_iterations", str(args.max_steps)]
    if args.num_envs is not None:
        cmd += ["--num_envs", str(args.num_envs)]
    if args.device is not None:
        cmd += ["--device", args.device]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    cmd += extra_args

    print("=" * 60)
    print(f"Task:       {args.task}  ->  {task_id}")
    print(f"RL Backend: {args.rl_backend}")
    print(f"Command:    {' '.join(cmd)}")
    print("=" * 60)

    # Replace current process with the training command
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
