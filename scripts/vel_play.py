#!/usr/bin/env python3
"""Wrapper script to play/evaluate a trained Unitree Go2 model using Isaac Lab.

Usage (from workspace/IsaacLab/source/isaaclab_tasks/):
    python tasks/locomotion/velocity/vel_play.py --task=go2_flat --use_last_run=True
    python tasks/locomotion/velocity/vel_play.py --task=go2_rough --checkpoint=path/to/model.pt
"""

import argparse
import os
import sys

ISAACLAB_PATH = "/home/chou/.openclaw/workspace/IsaacLab"

# Map simplified task names to Isaac Lab play task IDs
TASK_MAP = {
    "go2_flat": "Isaac-Velocity-Flat-Unitree-Go2-Play-v0",
    "go2_rough": "Isaac-Velocity-Rough-Unitree-Go2-Play-v0",
}

RL_BACKEND_MAP = {
    "rsl_rl": "rsl_rl",
    "sb3": "sb3",
    "skrl": "skrl",
    "rl_games": "rl_games",
}


def main():
    parser = argparse.ArgumentParser(description="Play/evaluate a trained Unitree Go2 model")
    parser.add_argument(
        "--task",
        type=str,
        default="go2_flat",
        choices=list(TASK_MAP.keys()),
        help="Task: go2_flat or go2_rough (default: go2_flat)",
    )
    parser.add_argument(
        "--rl_backend",
        type=str,
        default="rsl_rl",
        choices=list(RL_BACKEND_MAP.keys()),
        help="RL framework (default: rsl_rl)",
    )
    parser.add_argument("--use_last_run", type=str, default=None, help="Load latest training run")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments")
    parser.add_argument("--device", type=str, default=None, help="Device (e.g., cuda:0)")
    args, extra_args = parser.parse_known_args()

    os.environ["ACCEPT_EULA"] = "Y"
    ld_preload = os.environ.get("LD_PRELOAD", "")
    libgomp = "/lib/aarch64-linux-gnu/libgomp.so.1"
    if libgomp not in ld_preload:
        os.environ["LD_PRELOAD"] = (ld_preload + ":" + libgomp).lstrip(":")

    task_id = TASK_MAP[args.task]
    backend = RL_BACKEND_MAP[args.rl_backend]

    play_script = os.path.join(
        ISAACLAB_PATH, "scripts", "reinforcement_learning", backend, "play.py"
    )
    if not os.path.isfile(play_script):
        print(f"[ERROR] Play script not found: {play_script}")
        sys.exit(1)

    isaaclab_sh = os.path.join(ISAACLAB_PATH, "isaaclab.sh")

    cmd = [isaaclab_sh, "-p", play_script, "--task", task_id, "--headless"]

    if args.use_last_run:
        cmd += ["--load_run", "-1"]
    if args.checkpoint:
        cmd += ["--checkpoint", args.checkpoint]
    if args.num_envs is not None:
        cmd += ["--num_envs", str(args.num_envs)]
    if args.device is not None:
        cmd += ["--device", args.device]
    cmd += extra_args

    print("=" * 60)
    print(f"Task:       {args.task}  ->  {task_id}")
    print(f"RL Backend: {args.rl_backend}")
    print(f"Command:    {' '.join(cmd)}")
    print("=" * 60)

    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
