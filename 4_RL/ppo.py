"""PPO：采样 → critic 估计优势 → 对同一批数据做多次裁剪更新。"""

import torch
from torch import nn
from torch.nn import functional as F

from .common import (
    action_distribution, clipped_policy_loss, optimizer_step,
    reference_kl, sampled_logp, train_online,
)


# reward：这一次答对了吗？这批里是 1 或 0。
# critic[index]：还没看这次回答时，预计这个 prompt 能得多少分？同一 prompt 的 12 次尝试共用这个基准。
# advantage = reward - critic[index]：这次结果比预期好多少？

def train(policy, reference, task, *, steps=9, group_size=12,
          learning_rate=1e-4, update_epochs=3, clip_eps=0.2, kl_beta=0.02):
    if update_epochs < 1 or not 0 < clip_eps < 1 or kl_beta < 0:
        raise ValueError("PPO 需要正更新轮数、0 < clip_eps < 1、非负 KL 系数。")
    # 教学版 critic 每个训练 prompt 一个标量 V(x)，拟合回答的终局奖励。
    # 文本模式也用这个基准广播到各 token；未实现逐状态 value 或 GAE。
    device = next(policy.parameters()).device
    critic = nn.Parameter(torch.zeros(len(task.train_examples), device=device))
    optimizer = torch.optim.AdamW([
        {"params": policy.parameters()},
        {"params": [critic], "lr": 0.05, "weight_decay": 0.0},
    ], lr=learning_rate)

    def update(index, rollout):
        with torch.no_grad():
            # 奖励来自任务，critic 只预测期望回报。优势在本批更新中保持固定。
            # 每条训练 prompt 对应一个可训练的数字
            advantages = rollout.rewards - critic[index]
            ref_log_probs = action_distribution(reference, rollout) if kl_beta else None

        for _ in range(update_epochs):
            log_probs = action_distribution(policy, rollout)
            new_logp = sampled_logp(log_probs, rollout)
            actor_loss = clipped_policy_loss(
                new_logp, rollout.old_logp, advantages, rollout.mask, clip_eps,
            )
            # 旧策略只用于概率比；冻结的 SFT 参考策略只用于 KL。
            kl = reference_kl(log_probs, ref_log_probs, rollout.mask) if kl_beta else 0.0
            value_loss = F.mse_loss(critic[index].expand_as(rollout.rewards),
                                    rollout.rewards)
            loss = actor_loss + 0.5 * value_loss + kl_beta * kl
            optimizer_step(optimizer, loss)
        return {
            "loss": loss.item(), "actor_loss": actor_loss.item(),
            "value_loss": value_loss.item(), "critic": critic[index].item(),
            "advantage_mean": advantages.mean().item(), "kl": kl.item() if kl_beta else 0.0,
        }

    return train_online(policy, task, steps=steps, group_size=group_size, update=update)
