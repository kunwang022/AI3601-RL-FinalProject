# 强化学习课程项目 - 快速训练脚本（优化版：20-30分钟完成）

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "强化学习课程项目 - 快速训练版本" -ForegroundColor Cyan  
Write-Host "算法: DQN (Deep Q-Network)" -ForegroundColor Cyan
Write-Host "环境: BreakoutNoFrameskip-v4" -ForegroundColor Cyan
Write-Host "总步数: 50万步 (约20-30分钟)" -ForegroundColor Green
Write-Host "重点: 展示算法理解与调优能力" -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "训练配置说明:" -ForegroundColor Yellow
Write-Host "- 并行环境: 8个 (平衡速度与资源)" -ForegroundColor White
Write-Host "- Epsilon衰减: 25万步 (50%探索期)" -ForegroundColor White
Write-Host "- 目标网络更新: 每5K步" -ForegroundColor White
Write-Host "- Buffer大小: 10万" -ForegroundColor White
Write-Host "- 详见: DQN_调优说明.md" -ForegroundColor White
Write-Host ""

python run.py `
    --algo dqn `
    --env_name BreakoutNoFrameskip-v4 `
    --seed 42 `
    --n_envs 8 `
    --total_timesteps 500000 `
    --device cpu `
    --batch_size 32 `
    --buffer_size 100000 `
    --learning_rate 1e-4 `
    --train_freq 8 `
    --epsilon_start 1.0 `
    --epsilon_end 0.05 `
    --epsilon_decay 250000 `
    --target_update_freq 5000 `
    --save_freq 100000 `
    --log_freq 1000

Write-Host ""
Write-Host "训练完成！" -ForegroundColor Green
Write-Host "查看训练曲线: tensorboard --logdir=./logs" -ForegroundColor Yellow
Write-Host "查看调优说明: DQN_调优说明.md" -ForegroundColor Yellow
