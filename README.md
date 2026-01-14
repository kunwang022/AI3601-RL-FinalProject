# DQN for Atari - 强化学习课程项目

基于 PyTorch 实现的 Deep Q-Network (DQN) 算法，用于 Atari 游戏任务。

## 📋 项目结构

```
Final-Project/
├── run.py                  # 主入口脚本
├── utils.py                # 工具函数（Atari预处理、ReplayBuffer）
├── agents/
│   ├── __init__.py
│   └── dqn.py             # DQN 算法实现
├── requirements.txt        # 依赖包
├── logs/                   # TensorBoard 日志（自动创建）
└── models/                 # 模型保存目录（自动创建）
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练 DQN（⚡️ 并行加速版）

#### 推荐：8个并行环境（提速8倍！）
```bash
# Windows PowerShell
.\train_fast.ps1

# 或者直接运行
python run.py --algo dqn --env_name BreakoutNoFrameskip-v4 --n_envs 8 --device cuda
```

#### 调整并行环境数
```bash
# 4个环境（适合4核CPU）
python run.py --algo dqn --env_name BreakoutNoFrameskip-v4 --n_envs 4

# 16个环境（适合8核+CPU）
python run.py --algo dqn --env_name BreakoutNoFrameskip-v4 --n_envs 16
```

#### 基础训练（单环境，较慢）
```bash
python run.py --algo dqn --env_name BreakoutNoFrameskip-v4 --n_envs 1
```

#### 完整参数示例
```bash
python run.py \
    --algo dqn \
    --env_name BreakoutNoFrameskip-v4 \
    --seed 42 \
    --total_timesteps 10000000 \
    --learning_rate 1e-4 \
    --gamma 0.99 \
    --buffer_size 100000 \
    --batch_size 32 \
    --epsilon_start 1.0 \
    --epsilon_end 0.01 \
    --epsilon_decay 1000000 \
    --target_update_freq 10000 \
    --save_freq 100000 \
    --device cuda
```

### 3. 监控训练过程

在新的终端窗口运行：
```bash
tensorboard --logdir=./logs
```

然后在浏览器访问 `http://localhost:6006`

### 4. 测试训练好的模型

```bash
python run.py --algo dqn --env_name BreakoutNoFrameskip-v4 --test --load_path ./models/dqn_BreakoutNoFrameskip-v4_latest.pt
```

## 🎮 支持的 Atari 游戏

- BreakoutNoFrameskip-v4
- PongNoFrameskip-v4
- SpaceInvadersNoFrameskip-v4
- SeaquestNoFrameskip-v4
- EnduroNoFrameskip-v4
- 等等...（所有 Atari 游戏）

## 📊 关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--total_timesteps` | 10000000 | 总训练步数 |
| `--learning_rate` | 1e-4 | 学习率 |
| `--gamma` | 0.99 | 折扣因子 |
| `--buffer_size` | 100000 | 经验回放缓冲区大小 |
| `--batch_size` | 32 | 训练批次大小 |
| `--epsilon_start` | 1.0 | 起始探索率 |
| `--epsilon_end` | 0.01 | 最终探索率 |
| `--epsilon_decay` | 1000000 | epsilon 线性衰减步数 |
| `--target_update_freq` | 10000 | 目标网络硬更新频率 |

## 🏗️ DQN 网络架构

**Nature DQN (2015):**
```
Input: (Batch, 4, 84, 84) - 4帧灰度图堆叠
├── Conv1: 32 filters, 8x8, stride 4, ReLU
├── Conv2: 64 filters, 4x4, stride 2, ReLU
├── Conv3: 64 filters, 3x3, stride 1, ReLU
├── Flatten: 7×7×64 = 3136
├── FC1: 512 units, ReLU
└── Output: n_actions (线性层)
```

## 📈 预期训练时间

### ⚡️ 并行环境加速（推荐）

| 配置 | 预期FPS | 10M步耗时 | 说明 |
|------|---------|-----------|------|
| 8个并行环境 + RTX 4060 | 800-1200 | **2-3小时** | ⭐ 推荐配置 |
| 16个并行环境 + RTX 4060 | 1200-1800 | **1.5-2小时** | 需要8核+CPU |
| 4个并行环境 + RTX 4060 | 400-600 | 4-5小时 | 适合4核CPU |
| 单环境 + RTX 4060 | 150-250 | 11-18小时 | 不推荐 |

**加速效果：并行环境能让训练快 4-8 倍！**

## 🔧 问题排查

### CUDA 内存不足
减小 `--buffer_size` 或 `--batch_size`

### 训练不稳定
- 检查 `--epsilon_decay` 是否合理
- 尝试调整 `--learning_rate`
- 确保 `--target_update_freq` 足够大

### 环境安装问题
```bash
# 如果 Atari ROM 未安装
pip install gymnasium[accept-rom-license]

# 如果 OpenCV 有问题
pip install opencv-python-headless
```

## 📝 代码特性

✅ Nature DQN 标准架构  
✅ 经验回放 (Experience Replay)  
✅ 目标网络硬更新 (Target Network)  
✅ Epsilon-Greedy 探索策略  
✅ 标准 Atari 预处理  
✅ TensorBoard 可视化  
✅ 模型保存/加载  
✅ 梯度裁剪防止爆炸  

## 📚 参考文献

- [Human-level control through deep reinforcement learning (Nature 2015)](https://www.nature.com/articles/nature14236)
- [Playing Atari with Deep Reinforcement Learning (NIPS 2013)](https://arxiv.org/abs/1312.5602)

## 👨‍💻 作者

强化学习课程项目 - 2026年1月
