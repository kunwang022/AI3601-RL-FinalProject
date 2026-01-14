"""
工具函数和环境包装器
包含Atari预处理、Replay Buffer等
"""

import numpy as np
import gymnasium as gym
import cv2
from collections import deque
import torch

# 注册 Atari 环境（必须！）
try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    print("警告: ale_py 未安装，请运行: pip install ale-py autorom[accept-rom-license]")
except Exception as e:
    print(f"警告: 注册 Atari 环境时出错: {e}")


# ==================== Atari 环境预处理 ====================

class NoopResetEnv(gym.Wrapper):
    """环境重置时执行随机数量的无操作(NOOP)"""
    def __init__(self, env, noop_max=30):
        super().__init__(env)
        self.noop_max = noop_max
        self.noop_action = 0
        assert env.unwrapped.get_action_meanings()[0] == 'NOOP'

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = np.random.randint(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class MaxAndSkipEnv(gym.Wrapper):
    """跳帧并返回最近两帧的最大值"""
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self._obs_buffer = deque(maxlen=2)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._obs_buffer.append(obs)
            total_reward += reward
            if terminated or truncated:
                break
        max_frame = np.max(np.stack(self._obs_buffer), axis=0)
        return max_frame, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        self._obs_buffer.clear()
        obs, info = self.env.reset(**kwargs)
        self._obs_buffer.append(obs)
        return obs, info


class FireResetEnv(gym.Wrapper):
    """某些Atari游戏需要FIRE动作来开始游戏"""
    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == 'FIRE'
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(1)
        if terminated or truncated:
            self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(2)
        if terminated or truncated:
            self.env.reset(**kwargs)
        return obs, {}


class EpisodicLifeEnv(gym.Wrapper):
    """将生命作为episode结束的标志"""
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, _, _, info = self.env.step(0)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class ClipRewardEnv(gym.RewardWrapper):
    """将奖励裁剪到{-1, 0, 1}"""
    def __init__(self, env):
        super().__init__(env)

    def reward(self, reward):
        return np.sign(reward)


class WarpFrame(gym.ObservationWrapper):
    """将帧转换为84x84灰度图"""
    def __init__(self, env, width=84, height=84, grayscale=True):
        super().__init__(env)
        self._width = width
        self._height = height
        self._grayscale = grayscale
        if self._grayscale:
            num_colors = 1
        else:
            num_colors = 3
        
        new_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(self._height, self._width, num_colors),
            dtype=np.uint8,
        )
        original_space = self.observation_space
        self.observation_space = new_space
        assert original_space.dtype == np.uint8 and len(original_space.shape) == 3

    def observation(self, obs):
        if self._grayscale:
            obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        obs = cv2.resize(obs, (self._width, self._height), interpolation=cv2.INTER_AREA)
        if self._grayscale:
            obs = np.expand_dims(obs, -1)
        return obs


class FrameStack(gym.Wrapper):
    """堆叠最近的n帧作为观察（返回 channels-first 格式用于 PyTorch）"""
    def __init__(self, env, k):
        super().__init__(env)
        self.k = k
        self.frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        # 修改为 channels-first: (k, H, W)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(k, shp[0], shp[1]),
            dtype=env.observation_space.dtype
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        assert len(self.frames) == self.k
        # 堆叠并转换为 channels-first: (k, H, W)
        frames = np.stack(list(self.frames), axis=0)  # (k, H, W, 1)
        frames = frames.squeeze(-1)  # 移除最后一维 -> (k, H, W)
        return frames


def make_atari_env(env_id, seed=0):
    """创建带有标准预处理的Atari环境"""
    env = gym.make(env_id)
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    
    # 某些游戏需要FIRE来开始
    if 'FIRE' in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    
    env = EpisodicLifeEnv(env)
    env = ClipRewardEnv(env)
    env = WarpFrame(env)
    env = FrameStack(env, 4)
    
    env.reset(seed=seed)
    env.action_space.seed(seed)
    
    return env


# ==================== Replay Buffer ====================

class ReplayBuffer:
    """经验回放缓冲区（用于DQN等off-policy算法）"""
    def __init__(self, capacity, obs_shape, device='cpu'):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        # 预分配内存
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
    
    def add(self, obs, action, reward, next_obs, done):
        """添加一条经验"""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size):
        """随机采样一批经验"""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        batch = (
            torch.as_tensor(self.obs[indices], device=self.device).float() / 255.0,
            torch.as_tensor(self.actions[indices], device=self.device).long(),
            torch.as_tensor(self.rewards[indices], device=self.device).float(),
            torch.as_tensor(self.next_obs[indices], device=self.device).float() / 255.0,
            torch.as_tensor(self.dones[indices], device=self.device).float(),
        )
        
        return batch
    
    def __len__(self):
        return self.size


# ==================== Rollout Buffer (用于PPO) ====================

class RolloutBuffer:
    """轨迹缓冲区（用于PPO等on-policy算法）"""
    def __init__(self, buffer_size, obs_shape, action_dim, device='cpu'):
        self.buffer_size = buffer_size
        self.device = device
        self.reset()
        
        # 预分配内存
        self.observations = np.zeros((buffer_size, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size,), dtype=np.float32)
        self.returns = np.zeros((buffer_size,), dtype=np.float32)
        self.dones = np.zeros((buffer_size,), dtype=np.float32)
        self.values = np.zeros((buffer_size,), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size,), dtype=np.float32)
        self.advantages = np.zeros((buffer_size,), dtype=np.float32)
    
    def reset(self):
        """重置缓冲区"""
        self.ptr = 0
        self.full = False
    
    def add(self, obs, action, reward, done, value, log_prob):
        """添加一条轨迹数据"""
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        
        self.ptr += 1
        if self.ptr == self.buffer_size:
            self.full = True
    
    def compute_returns_and_advantages(self, last_value, gamma=0.99, gae_lambda=0.95):
        """计算回报和优势函数"""
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]
            
            delta = self.rewards[step] + gamma * next_value * next_non_terminal - self.values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        
        self.returns = self.advantages + self.values
    
    def get(self):
        """获取所有数据"""
        assert self.full or self.ptr == self.buffer_size
        
        # 标准化优势函数
        advantages = self.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        data = {
            'observations': torch.as_tensor(self.observations, device=self.device),
            'actions': torch.as_tensor(self.actions, device=self.device),
            'returns': torch.as_tensor(self.returns, device=self.device),
            'advantages': torch.as_tensor(advantages, device=self.device),
            'log_probs': torch.as_tensor(self.log_probs, device=self.device),
        }
        
        return data
