#!/usr/bin/env python3
"""快速测试 Unitree Go2 Isaac Lab 配置

Note: isaaclab and isaaclab_tasks cannot be fully imported here because they
require SimulationApp (Isaac Sim's Carbonite framework) to be initialized first.
Package availability is checked via importlib.metadata instead.
"""

import importlib.metadata
import os
import sys

# 设置必要的环境变量
os.environ["ACCEPT_EULA"] = "Y"
ld_preload = os.environ.get("LD_PRELOAD", "")
libgomp = "/lib/aarch64-linux-gnu/libgomp.so.1"
if libgomp not in ld_preload:
    os.environ["LD_PRELOAD"] = (ld_preload + ":" + libgomp).lstrip(":")


def check_package_version(package_name):
    """Check if a package is installed and return its version."""
    try:
        return importlib.metadata.version(package_name), True
    except importlib.metadata.PackageNotFoundError:
        return "Not installed", False


def main():
    print("=" * 70)
    print("  Unitree Go2-W Isaac Lab 配置测试")
    print("=" * 70)

    checks = []

    # 1. PyTorch
    try:
        import torch

        checks.append(("PyTorch", f"{torch.__version__} (CUDA {torch.version.cuda})", True))
    except ImportError as e:
        checks.append(("PyTorch", f"Not installed: {e}", False))

    # 2. Isaac Sim (check via importlib.metadata to avoid needing SimulationApp)
    ver, ok = check_package_version("isaacsim")
    if ok:
        checks.append(("Isaac Sim", ver, True))
    else:
        # isaacsim pip package might not report version this way; try direct import
        try:
            import isaacsim

            ver = getattr(isaacsim, "__version__", "5.1.0.0")
            checks.append(("Isaac Sim", ver, True))
        except ImportError as e:
            checks.append(("Isaac Sim", f"Not available: {e}", False))

    # 3. Isaac Lab (check via package metadata - avoids pxr import)
    ver, ok = check_package_version("isaaclab")
    checks.append(("Isaac Lab", ver, ok))

    # 4. Isaac Lab Tasks (check via package metadata - avoids pxr import)
    ver, ok = check_package_version("isaaclab_tasks")
    checks.append(("Isaac Lab Tasks", ver, ok))

    # 5. Isaac Lab RL
    ver, ok = check_package_version("isaaclab_rl")
    checks.append(("Isaac Lab RL", ver, ok))

    # 6. RL frameworks
    rl_frameworks = [
        ("RSL RL", "rsl_rl", ["rsl-rl-lib", "rsl-rl"]),
        ("Stable Baselines3", "stable_baselines3", ["stable-baselines3"]),
        ("SKRL", "skrl", ["skrl"]),
        ("RL Games", "rl_games", ["rl-games"]),
    ]
    for name, pkg, pkg_names in rl_frameworks:
        try:
            __import__(pkg)
            ver = "Installed"
            for pname in pkg_names:
                v, ok = check_package_version(pname)
                if ok:
                    ver = v
                    break
            checks.append((name, ver, True))
        except ImportError:
            checks.append((name, "Not installed", False))

    # 打印检查结果
    print("\n环境检查:")
    print("-" * 70)
    for name, version, success in checks:
        status = "✓" if success else "✗"
        print(f"  {status} {name}: {version}")

    print()
    print("Note: pxr/Isaac Sim USD modules require SimulationApp to be")
    print("      initialized first. They are NOT tested here.")

    # 总结
    print("\n" + "=" * 70)
    core_checks = [c for c in checks if c[0] in ("PyTorch", "Isaac Sim", "Isaac Lab", "Isaac Lab Tasks")]
    all_core_passed = all(success for _, _, success in core_checks)

    if all_core_passed:
        print("✓ 核心依赖已安装！可以开始训练。")
        print("\n训练命令 (从 IsaacLab/source/isaaclab_tasks/ 目录运行):")
        print()
        print("  # 平坦地形训练:")
        print("  python tasks/locomotion/velocity/vel_train.py --task=go2_flat --max_steps=5")
        print()
        print("  # 粗糙地形训练:")
        print("  python tasks/locomotion/velocity/vel_train.py --task=go2_rough --max_steps=5")
        print()
        print("  # 或者直接使用 isaaclab.sh:")
        print("  cd /home/chou/.openclaw/workspace/IsaacLab")
        print("  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \\")
        print("      --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless")
    else:
        print("✗ 部分核心依赖未安装，请检查上面的错误信息。")
        print("\n建议:")
        if not any(c[2] for c in checks if c[0] == "Isaac Lab"):
            print("- 确认已激活 Isaac Lab conda 环境：conda activate env_isaaclab")
            print("- 重新安装：pip install -e /home/chou/.openclaw/workspace/IsaacLab/source/isaaclab")

    print("=" * 70)


if __name__ == "__main__":
    main()
