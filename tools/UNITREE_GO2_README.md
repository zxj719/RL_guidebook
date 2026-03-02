# Unitree Go2-W 强化学习环境配置指南

## ✅ 已完成的配置

### 安装状态
- **系统**: Jetson Orin (R38, 2025 年 12 月)
- **CUDA**: 13.0 ✓
- **Python**: 3.11.14 ✓  (`/home/chou/miniconda3/envs/env_isaaclab/bin/python`)
- **Isaac Sim**: 5.1.0.0 ✓
- **Isaac Lab**: 0.54.3 ✓
- **PyTorch**: 2.9.0+cu130 ✓

### 已安装的 RL 框架
- ✓ RSL RL (rsl_rl)
- ✓ Stable Baselines3 (SAC, PPO 等)
- ✓ SKRL
- ✓ RL Games

### 支持的 Unitree Go2 任务 (正确的 Isaac Lab 任务 ID)
- `Isaac-Velocity-Flat-Unitree-Go2-v0` — 平坦地形 locomotion
- `Isaac-Velocity-Rough-Unitree-Go2-v0` — 粗糙地形 locomotion

---

## ⚠️ 重要说明：关于 `pxr` 模块

Isaac Lab 使用 NVIDIA Omniverse/USD 框架，**必须先通过 `SimulationApp` 初始化** 后才能导入任何 `pxr`、`omni.*` 或 `isaaclab` 模块。

直接运行 `import pxr` 会报错 `No module named 'pxr'`，这是正常的。

**正确做法**：始终通过 `isaaclab.sh -p` 启动脚本，它会正确初始化整个环境。

---

## 🚀 第一步：设置环境变量

每次训练前设置（或加入 ~/.bashrc）：

```bash
export PATH=/home/chou/miniconda3/bin:$PATH
source /home/chou/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab

# Jetson Orin 必须设置
export ACCEPT_EULA=Y
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"
```

---

## 🎮 第二步：验证安装

使用修复后的测试脚本（不依赖 SimulationApp）：

```bash
/home/chou/miniconda3/envs/env_isaaclab/bin/python /home/chou/.openclaw/workspace/test_quick_start.py
```

---

## 🏃 第三步：运行 Unitree Go2 训练

### 方法 A：使用 vel_train.py 包装脚本（推荐，映射简短名称）

```bash
cd /home/chou/.openclaw/workspace/IsaacLab/source/isaaclab_tasks

# 训练平坦地形 (5 个 iteration)
python tasks/locomotion/velocity/vel_train.py --task=go2_flat --max_steps=5

# 训练粗糙地形
python tasks/locomotion/velocity/vel_train.py --task=go2_rough --max_steps=5

# 使用 Stable Baselines3
python tasks/locomotion/velocity/vel_train.py --task=go2_flat --rl_backend=sb3 --max_steps=5

# 多环境并行
python tasks/locomotion/velocity/vel_train.py --task=go2_flat --num_envs=128
```

### 方法 B：直接使用 isaaclab.sh（完整控制）

```bash
cd /home/chou/.openclaw/workspace/IsaacLab
export ACCEPT_EULA=Y
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"

# 使用 RSL RL 训练平坦地形
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 \
    --headless \
    --max_iterations 5

# 使用 RSL RL 训练粗糙地形
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Rough-Unitree-Go2-v0 \
    --headless \
    --max_iterations 5

# 使用 Stable Baselines3
./isaaclab.sh -p scripts/reinforcement_learning/sb3/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 \
    --headless
```

### 方法 C：播放/测试已训练的模型

```bash
cd /home/chou/.openclaw/workspace/IsaacLab/source/isaaclab_tasks

# 播放最近训练的模型
python tasks/locomotion/velocity/vel_play.py --task=go2_flat --use_last_run=True

# 或者直接用 isaaclab.sh
cd /home/chou/.openclaw/workspace/IsaacLab
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --headless \
    --load_run -1
```

---

## 📋 任务名称对照表

| 简短名称 (vel_train.py) | Isaac Lab 任务 ID |
|---|---|
| `go2_flat` | `Isaac-Velocity-Flat-Unitree-Go2-v0` |
| `go2_rough` | `Isaac-Velocity-Rough-Unitree-Go2-v0` |

---

## 📊 训练输出说明

训练时会生成以下文件（在 IsaacLab/ 目录下）：
- `logs/rsl_rl/UnitreeGo2Flat/DATE/` — 训练日志和模型
- `logs/rsl_rl/UnitreeGo2Flat/DATE/params/` — 配置文件备份

监控训练进度：
```bash
cd /home/chou/.openclaw/workspace/IsaacLab
tensorboard --logdir=logs
# 浏览器访问 http://localhost:6006
```

---

## 🔧 环境配置脚本

### `setup_isaaclab_env.sh`
```bash
source /home/chou/.openclaw/workspace/setup_isaaclab_env.sh
```

### `unitree_go2_train_demo.py`
显示可用任务和正确训练命令：
```bash
/home/chou/miniconda3/envs/env_isaaclab/bin/python \
    /home/chou/.openclaw/workspace/unitree_go2_train_demo.py
```

---

## 💡 快速使用建议

### 1. 首次使用
```bash
# 激活环境
conda activate env_isaaclab
export ACCEPT_EULA=Y
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"

# 验证安装
/home/chou/miniconda3/envs/env_isaaclab/bin/python test_quick_start.py

# 开始训练！
cd /home/chou/.openclaw/workspace/IsaacLab
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless --max_iterations 5
```

### 2. 训练参数建议
- `--max_iterations=5` 或 `10` (每次迭代约 100 次 policy 更新)
- `--num_envs=64` 或 `128` (Jetson Orin 建议从小值开始)
- 设备固定为 `cuda:0` (Jetson Orin 的唯一 GPU)

### 3. 多环境并行
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless --num_envs=128
```

---

## 🚨 常见问题

### Q: `No module named 'pxr'`
A: 这是正常的！直接 `import pxr` 不工作，必须通过 `isaaclab.sh -p` 启动脚本，它会先初始化 SimulationApp（Carbonite 框架）再加载 USD/pxr。

### Q: `conda run -n env_isaaclab python` 使用了系统 Python
A: 已知问题。请直接使用完整路径：
```bash
/home/chou/miniconda3/envs/env_isaaclab/bin/python your_script.py
# 或者激活后使用
conda activate env_isaaclab && python your_script.py
```

### Q: `Unable to find the Isaac Sim directory`
A: 确保已设置 LD_PRELOAD 并使用正确的 Python：
```bash
conda activate env_isaaclab
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"
```

### Q: 训练太慢
A: 减少 `--num_envs`（例如 `--num_envs=32`），Jetson Orin 内存有限。

### Q: `--max_steps` 参数不识别
A: 正确的 isaaclab.sh 参数名是 `--max_iterations`。`vel_train.py` 包装脚本接受 `--max_steps` 并自动转换。

---

## 📚 参考资料

- Isaac Lab 文档：https://isaac-sim.github.io/IsaacLab
- Unitree Go2 配置：`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/`
- 训练脚本：`IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py`

---

## ✨ 快速开始（一键复制）

```bash
conda activate env_isaaclab
export ACCEPT_EULA=Y
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"
cd /home/chou/.openclaw/workspace/IsaacLab
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless --max_iterations 5
```
