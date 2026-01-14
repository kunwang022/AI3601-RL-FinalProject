#!/bin/bash
# DQN 并行训练脚本（提速8倍）

echo "========================================="
echo "DQN 并行训练 - 8个环境并行"
echo "========================================="

python run.py \
    --algo dqn \
    --env_name BreakoutNoFrameskip-v4 \
    --seed 42 \
    --n_envs 8 \
    --total_timesteps 10000000 \
    --device cuda \
    --batch_size 32 \
    --buffer_size 100000 \
    --learning_rate 1e-4 \
    --save_freq 500000

echo ""
echo "训练完成！"
echo "查看结果: tensorboard --logdir=./logs"
