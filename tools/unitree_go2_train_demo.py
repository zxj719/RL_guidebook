#!/usr/bin/env python3
"""Unitree Go2-W 强化学习训练示例脚本

Shows available tasks and the correct commands to run training.

Note: Full Isaac Lab imports (isaaclab, isaaclab_tasks) require SimulationApp
to be initialized first via isaaclab.sh or AppLauncher.
"""

import argparse
import importlib.metadata
import os
import sys

ISAACLAB_PATH = "/home/chou/.openclaw/workspace/IsaacLab"

# Correct Isaac Lab task IDs for Unitree Go2
TASK_MAP = {
    "go2_flat": "Isaac-Velocity-Flat-Unitree-Go2-v0",
    "go2_rough": "Isaac-Velocity-Rough-Unitree-Go2-v0",
}


def main():
    parser = argparse.ArgumentParser(description="Unitree Go2-W 强化学习训练演示")
    parser.add_argument(
        "--task",
        type=str,
        default="go2_flat",
        choices=list(TASK_MAP.keys()),
        help="Task to train (go2_flat, go2_rough)",
    )
    parser.add_argument(
        "--rl_backend",
        type=str,
        default="rsl_rl",
        choices=["rsl_rl", "sb3", "skrl", "rl_games"],
        help="RL framework",
    )
    parser.add_argument("--max_steps", type=int, default=15000, help="Training iterations")
    parser.add_argument("--device", type=str, default="cuda:0", help="Training device")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--debug", action="store_true", help="Debug mode (fewer steps)")

    args = parser.parse_args()

    if args.debug:
        args.max_steps = 100

    task_id = TASK_MAP[args.task]

    print("=" * 60)
    print("Unitree Go2-W 强化学习训练")
    print("=" * 60)
    print(f"Task:        {args.task}")
    print(f"Task ID:     {task_id}")
    print(f"RL Backend:  {args.rl_backend}")
    print(f"Device:      {args.device}")
    print(f"Seed:        {args.seed}")
    print(f"Max Steps:   {args.max_steps}")
    print("=" * 60)

    # Check package availability via metadata (no SimulationApp needed)
    print("\n依赖检查:")
    packages = {
        "isaaclab": "Isaac Lab",
        "isaaclab_tasks": "Isaac Lab Tasks",
        "isaaclab_rl": "Isaac Lab RL",
    }
    for pkg, name in packages.items():
        try:
            ver = importlib.metadata.version(pkg)
            print(f"  ✓ {name}: {ver}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  ✗ {name}: Not installed")

    try:
        import torch

        print(f"  ✓ PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    except ImportError:
        print("  ✗ PyTorch: Not installed")

    # Show the correct training commands
    print("\n" + "=" * 60)
    print("训练命令:")
    print("=" * 60)

    train_script = f"{ISAACLAB_PATH}/scripts/reinforcement_learning/{args.rl_backend}/train.py"

    print(f"\n方法 1: 使用 isaaclab.sh (推荐)")
    print(f"  cd {ISAACLAB_PATH}")
    print(f"  export ACCEPT_EULA=Y")
    print(f"  export LD_PRELOAD=\"$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1\"")
    print(f"  ./isaaclab.sh -p {train_script} \\")
    print(f"      --task {task_id} \\")
    print(f"      --headless \\")
    print(f"      --max_iterations {args.max_steps}")

    print(f"\n方法 2: 使用 vel_train.py 包装脚本")
    print(f"  cd {ISAACLAB_PATH}/source/isaaclab_tasks")
    print(f"  python tasks/locomotion/velocity/vel_train.py \\")
    print(f"      --task={args.task} \\")
    print(f"      --rl_backend={args.rl_backend} \\")
    print(f"      --max_steps={args.max_steps}")

    print("\n" + "=" * 60)
    print("可用任务:")
    for short_name, full_id in TASK_MAP.items():
        print(f"  {short_name:12s} -> {full_id}")
    print("=" * 60)


if __name__ == "__main__":
    main()
