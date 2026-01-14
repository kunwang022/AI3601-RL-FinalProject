"""
DQN (Deep Q-Network) 算法实现
用于 Atari 游戏任务
支持并行环境加速训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from utils import make_atari_env, ReplayBuffer


# ==================== Nature DQN 网络 ====================

class DQN(nn.Module):
    """
    Nature DQN 网络架构
    Input: (Batch, 4, 84, 84)
    参考: Human-level control through deep reinforcement learning (Nature 2015)
    """
    def __init__(self, n_actions):
        super(DQN, self).__init__()
        
        # 卷积层
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # 全连接层
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, n_actions)
    
    def forward(self, x):
        """
        前向传播
        Args:
            x: shape (batch, 4, 84, 84), 已归一化到 [0, 1]
        Returns:
            Q值: shape (batch, n_actions)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ==================== DQN Agent ====================

class DQNAgent:
    """DQN 智能体"""
    
    def __init__(self, 
                 n_actions,
                 device='cpu',
                 learning_rate=1e-4,
                 gamma=0.99,
                 buffer_size=100000,
                 batch_size=32,
                 epsilon_start=1.0,
                 epsilon_end=0.01,
                 epsilon_decay=1000000,
                 target_update_freq=10000,
                 train_freq=4):
        """
        初始化 DQN Agent
        
        Args:
            n_actions: 动作空间大小
            device: 训练设备 ('cuda' or 'cpu')
            learning_rate: 学习率
            gamma: 折扣因子
            buffer_size: 经验回放缓冲区大小
            batch_size: 训练批次大小
            epsilon_start: epsilon-greedy 初始值
            epsilon_end: epsilon-greedy 最终值
            epsilon_decay: epsilon 衰减步数
            target_update_freq: 目标网络更新频率
        """
        self.n_actions = n_actions
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.train_freq = train_freq  # 训练频率：每N步训练一次
        
        # Q 网络和目标网络
        self.q_net = DQN(n_actions).to(device)
        self.target_net = DQN(n_actions).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(buffer_size, obs_shape=(4, 84, 84), device=device)
        
        # 训练步数
        self.train_step_count = 0
    
    def get_epsilon(self, step):
        """计算当前的 epsilon 值（线性衰减）"""
        epsilon = self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (step / self.epsilon_decay)
        return max(epsilon, self.epsilon_end)
    
    def select_action(self, state, epsilon):
        """
        使用 epsilon-greedy 策略选择动作
        
        Args:
            state: 观察状态 (4, 84, 84)
            epsilon: 探索率
        Returns:
            action: 整数动作
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)
        else:
            with torch.no_grad():
                state_tensor = torch.as_tensor(state, device=self.device).float().unsqueeze(0) / 255.0
                q_values = self.q_net(state_tensor)
                return q_values.argmax(dim=1).item()
    
    def train_step(self):
        """
        从经验回放中采样并训练一步
        
        Returns:
            loss: 当前步的损失值
        """
        # 检查缓冲区是否有足够的数据
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # 从缓冲区采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # 🔥 修复：确保维度对齐，防止广播错误
        rewards = rewards.squeeze()  # [batch, 1] -> [batch]
        dones = dones.squeeze()      # [batch, 1] -> [batch]
        
        # 计算当前 Q 值
        q_values = self.q_net(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # [batch]
        
        # 计算目标 Q 值
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            next_q_values = next_q_values.max(dim=1)[0]  # [batch]
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)  # [batch]
        
        # 计算损失（现在形状完全对齐：[batch] vs [batch]）
        loss = F.mse_loss(q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（可选，但有助于稳定训练）
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()
        
        # 更新计数
        self.train_step_count += 1
        
        # 定期更新目标网络（硬更新）
        if self.train_step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        
        return loss.item()
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'q_net_state_dict': self.q_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_step_count': self.train_step_count,
        }, path)
        print(f"模型已保存到: {path}")
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint['q_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_step_count = checkpoint.get('train_step_count', 0)
        print(f"模型已从 {path} 加载")


# ==================== 训练函数 ====================

def train(args):
    """
    DQN 训练主函数（支持并行环境加速）
    
    Args:
        args: 命令行参数对象
    """
    # 并行环境数量（根据CPU核心数调整）
    n_envs = getattr(args, 'n_envs', 8)  # 默认8个并行环境
    
    # 创建并行环境
    print(f"\n创建 {n_envs} 个并行环境...")
    
    def make_env(rank):
        def _init():
            return make_atari_env(args.env_name, seed=args.seed + rank)
        return _init
    
    # === Windows 稳定模式：强制使用 DummyVecEnv 避免多进程死锁 ===
    # Windows 下 SubprocVecEnv 会因为 spawn 方式启动进程导致死锁
    # DummyVecEnv 在单进程中串行运行多个环境，稳定且高效
    env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    print(f"✓ 使用 DummyVecEnv (Windows 稳定模式)，避免多进程死锁")
    
    n_actions = env.action_space.n
    
    print(f"\n环境信息:")
    print(f"  并行环境数: {n_envs}")
    print(f"  观察空间: {env.observation_space.shape}")
    print(f"  动作空间: {n_actions}")
    print(f"  预期加速: {n_envs}x")
    print(f"  训练频率: 每{args.train_freq}步训练一次")
    print(f"  预计训练次数: {args.total_timesteps // args.train_freq}次")
    
    # 创建 Agent
    agent = DQNAgent(
        n_actions=n_actions,
        device=args.device,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        target_update_freq=args.target_update_freq,
        train_freq=args.train_freq,
    )
    
    # 加载预训练模型（如果提供）
    if args.load_path and os.path.exists(args.load_path):
        agent.load(args.load_path)
    
    # TensorBoard 日志
    log_path = os.path.join(args.log_dir, f"dqn_{args.env_name}_{args.seed}")
    writer = SummaryWriter(log_path)
    print(f"\nTensorBoard 日志目录: {log_path}")
    print(f"运行命令查看: tensorboard --logdir={args.log_dir}\n")
    
    # 训练循环
    obs = env.reset()
    episode_rewards_buf = np.zeros(n_envs)  # 每个环境的当前episode奖励
    episode_count = 0
    episode_rewards = []  # 完成的episode奖励
    recent_loss = 0.0
    total_steps = 0  # 实际收集的总步数
    train_count = 0  # 训练次数计数
    
    print("开始训练...\n")
    progress_bar = tqdm(range(0, args.total_timesteps, n_envs), desc="训练进度")
    
    for _ in progress_bar:
        # 计算当前 epsilon（使用实际步数）
        epsilon = agent.get_epsilon(total_steps)
        
        # 为每个环境选择动作
        actions = np.array([agent.select_action(obs[i], epsilon) for i in range(n_envs)])
        
        # 执行动作（并行）
        next_obs, rewards, dones, infos = env.step(actions)
        
        # 存储经验（逐个环境）
        for i in range(n_envs):
            # 🔥 修复：处理环境自动重置，获取真实的terminal observation
            real_next_obs = next_obs[i]
            if dones[i]:
                # 环境自动重置后，next_obs[i]是新游戏的初始状态
                # 真正导致结束的那一帧需要从infos中提取
                if "final_observation" in infos[i]:  # Gymnasium 新版标准
                    real_next_obs = infos[i]["final_observation"]
                elif "terminal_observation" in infos[i]:  # SB3 旧版
                    real_next_obs = infos[i]["terminal_observation"]
            
            # 存入Buffer（使用真实的terminal observation）
            agent.replay_buffer.add(obs[i], actions[i], rewards[i], real_next_obs, dones[i])
            episode_rewards_buf[i] += rewards[i]
            
            # Episode 结束
            if dones[i]:
                episode_count += 1
                
                # 🔥 修复：记录真实的未裁剪奖励（而非clip后的{-1,0,1}）
                true_reward = episode_rewards_buf[i]  # 默认值
                if "episode" in infos[i]:
                    # SB3的Monitor wrapper会添加真实分数
                    true_reward = infos[i]["episode"]["r"]
                
                episode_rewards.append(true_reward)
                episode_rewards_buf[i] = 0
                
                # 记录到 TensorBoard（使用真实奖励）
                writer.add_scalar('train/episode_reward', true_reward, total_steps)
                writer.add_scalar('train/episode_length', infos[i].get("episode", {}).get("l", 0), total_steps)
        
        # 更新状态
        obs = next_obs
        total_steps += n_envs  # 增加实际步数
        
        # 训练（每 train_freq 步训练一次）
        if total_steps >= args.batch_size and total_steps % args.train_freq == 0:
            loss = agent.train_step()
            train_count += 1
            
            # 更新最近的 loss
            if loss is not None:
                recent_loss = loss
            
            # 记录损失（每训练100次记录一次，避免过于频繁）
            if loss is not None and train_count % 100 == 0:
                writer.add_scalar('train/loss', loss, total_steps)
                writer.add_scalar('train/epsilon', epsilon, total_steps)
                writer.add_scalar('train/buffer_size', len(agent.replay_buffer), total_steps)
        
        # 更新进度条
        if len(episode_rewards) > 0:
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            progress_bar.set_postfix({
                'Steps': total_steps,
                'Ep': episode_count,
                'LastR': f'{episode_rewards[-1]:.1f}',
                'Avg100': f'{avg_reward:.1f}',
                'Loss': f'{recent_loss:.4f}',
                'ε': f'{epsilon:.3f}',
                'Buf': len(agent.replay_buffer)
            })
        
        # 保存模型
        if total_steps % args.save_freq == 0 and total_steps > 0:
            save_path = os.path.join(args.save_dir, f"dqn_{args.env_name}_step_{total_steps}.pt")
            agent.save(save_path)
            
            # 同时保存最新模型
            latest_path = os.path.join(args.save_dir, f"dqn_{args.env_name}_latest.pt")
            agent.save(latest_path)
    
    # 训练结束，保存最终模型
    final_path = os.path.join(args.save_dir, f"dqn_{args.env_name}_final.pt")
    agent.save(final_path)
    
    # 关闭
    writer.close()
    env.close()
    
    print(f"\n训练完成!")
    print(f"总步数: {total_steps}")
    print(f"总训练次数: {train_count}")
    print(f"总 Episodes: {episode_count}")
    if len(episode_rewards) > 0:
        print(f"平均奖励 (最后100个): {np.mean(episode_rewards[-100:]):.2f}")
        print(f"最佳奖励: {np.max(episode_rewards):.2f}")
    print(f"最终 Loss: {recent_loss:.4f}")
    print(f"最终 Epsilon: {epsilon:.4f}")


# ==================== 测试函数 ====================

def test(args):
    """
    DQN 测试函数
    
    Args:
        args: 命令行参数对象
    """
    # 创建环境（测试时不需要某些训练用的 wrapper）
    env = gym.make(args.env_name, render_mode='human')
    
    # 应用必要的预处理
    from utils import WarpFrame, FrameStack
    env = WarpFrame(env)
    env = FrameStack(env, 4)
    
    n_actions = env.action_space.n
    
    print(f"\n测试环境: {args.env_name}")
    print(f"动作空间: {n_actions}")
    
    # 创建 Agent
    agent = DQNAgent(
        n_actions=n_actions,
        device=args.device,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
    )
    
    # 加载模型
    if args.load_path and os.path.exists(args.load_path):
        agent.load(args.load_path)
    else:
        print(f"错误: 未找到模型文件 {args.load_path}")
        return
    
    # 测试循环
    n_episodes = 10
    episode_rewards = []
    
    print(f"\n开始测试 {n_episodes} 个 Episodes...\n")
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 使用贪婪策略（epsilon=0）
            action = agent.select_action(obs, epsilon=0.0)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{n_episodes}: Reward = {episode_reward:.1f}")
    
    env.close()
    
    print(f"\n测试完成!")
    print(f"平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"最大奖励: {np.max(episode_rewards):.2f}")
    print(f"最小奖励: {np.min(episode_rewards):.2f}")
