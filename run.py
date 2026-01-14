"""
强化学习课程项目 - 主入口脚本
支持 Value-based (DQN) 和 Policy-based (PPO) 算法
"""

import argparse
import os
import random
import numpy as np
import torch


def set_seed(seed):
    """设置随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='强化学习课程项目')
    
    # 核心参数
    parser.add_argument('--algo', type=str, default='dqn', 
                        choices=['dqn', 'ppo'],
                        help='选择算法: dqn (Value-based) 或 ppo (Policy-based)')
    parser.add_argument('--env_name', type=str, default='BreakoutNoFrameskip-v4',
                        help='环境名称 (例如: BreakoutNoFrameskip-v4, Hopper-v4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--train', action='store_true', default=True,
                        help='训练模式 (默认为True)')
    parser.add_argument('--test', dest='train', action='store_false',
                        help='测试模式')
    
    # 训练参数（快速训练版本，展示算法理解）
    parser.add_argument('--total_timesteps', type=int, default=500000,
                        help='总训练步数（优化为50万步，约20-30分钟完成）')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--buffer_size', type=int, default=100000,
                        help='Replay Buffer大小 (仅用于DQN，已优化为100K节省内存)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='折扣因子')
    parser.add_argument('--train_freq', type=int, default=8,
                        help='训练频率（每N个环境步进行一次梯度更新，降低资源占用）')
    
    # DQN特定参数（调优说明：epsilon衰减控制探索-利用平衡）
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                        help='DQN起始epsilon值 - 初期100%探索')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                        help='DQN最终epsilon值 - 保持5%探索避免过早收敛')
    parser.add_argument('--epsilon_decay', type=int, default=500000,
                        help='DQN epsilon衰减步数（总步数的50%，平衡探索与利用）')
    parser.add_argument('--target_update_freq', type=int, default=5000,
                        help='DQN目标网络更新频率（每5K步更新，提高学习稳定性）')
    
    # PPO特定参数
    parser.add_argument('--n_steps', type=int, default=2048,
                        help='PPO每次更新收集的步数')
    parser.add_argument('--n_epochs', type=int, default=10,
                        help='PPO每次更新的训练轮数')
    parser.add_argument('--clip_range', type=float, default=0.2,
                        help='PPO裁剪范围')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                        help='PPO GAE lambda参数')
    
    # 日志和保存
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='TensorBoard日志目录')
    parser.add_argument('--save_dir', type=str, default='./models',
                        help='模型保存目录')
    parser.add_argument('--save_freq', type=int, default=100000,
                        help='模型保存频率（每10万步保存，便于观察训练进度）')
    parser.add_argument('--log_freq', type=int, default=2000,
                        help='日志记录频率')
    
    # 并行环境加速（平衡速度与资源占用）
    parser.add_argument('--n_envs', type=int, default=8,
                        help='并行环境数量（8个环境，平衡训练速度与系统负载）')
    
    # 设备
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='训练设备')
    
    # 加载预训练模型
    parser.add_argument('--load_path', type=str, default=None,
                        help='加载预训练模型的路径')
    
    args = parser.parse_args()
    
    # 自动选择设备
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return args


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建保存和日志目录
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 打印配置信息
    print("=" * 60)
    print("强化学习课程项目")
    print("=" * 60)
    print(f"算法: {args.algo.upper()}")
    print(f"环境: {args.env_name}")
    print(f"模式: {'训练' if args.train else '测试'}")
    print(f"设备: {args.device}")
    print(f"随机种子: {args.seed}")
    print("=" * 60)
    
    # 根据算法类型选择不同的训练/测试流程
    if args.algo == 'dqn':
        from agents.dqn import train as train_dqn, test as test_dqn
        if args.train:
            print("\n开始训练 DQN...")
            train_dqn(args)
        else:
            print("\n开始测试 DQN...")
            test_dqn(args)
    
    elif args.algo == 'ppo':
        from agents.ppo import train as train_ppo, test as test_ppo
        if args.train:
            print("\n开始训练 PPO...")
            train_ppo(args)
        else:
            print("\n开始测试 PPO...")
            test_ppo(args)
    
    print("\n任务完成!")


if __name__ == '__main__':
    main()
