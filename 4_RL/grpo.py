"""GRPO：用同一 prompt 的相对奖励算优势，替代 PPO 的 critic。"""

import torch

from .common import (
    action_distribution, clipped_policy_loss, optimizer_step,
    reference_kl, sampled_logp, train_online,
)


def train(policy, reference, task, *, steps=9, group_size=12,
          learning_rate=1e-4, update_epochs=3, clip_eps=0.2, kl_beta=0.02):
    if group_size < 2 or update_epochs < 1 or not 0 < clip_eps < 1 or kl_beta < 0:
        raise ValueError("GRPO 需要至少两条采样、正更新轮数、0 < clip_eps < 1、非负 KL 系数。")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)

    def update(_index, rollout):
        with torch.no_grad():
            # 同一 prompt 的回答横向比较。奖励全同则优势全零。
            reward_mean = rollout.rewards.mean()
            reward_std = rollout.rewards.std(unbiased=False)
            advantages = (rollout.rewards - reward_mean) / (reward_std + 1e-8)
            ref_log_probs = action_distribution(reference, rollout) if kl_beta else None

        for _ in range(update_epochs):
            log_probs = action_distribution(policy, rollout)
            new_logp = sampled_logp(log_probs, rollout)
            actor_loss = clipped_policy_loss(
                new_logp, rollout.old_logp, advantages, rollout.mask, clip_eps,
            )
            # 算KL；在大词表上会增加内存开销。
            kl = reference_kl(log_probs, ref_log_probs, rollout.mask) if kl_beta else 0.0
            loss = actor_loss + kl_beta * kl
            if reward_std.item() > 0 or kl_beta:
                optimizer_step(optimizer, loss)
        return {"loss": loss.item(), "actor_loss": actor_loss.item(),
                "reward_std": reward_std.item(), "kl": kl.item() if kl_beta else 0.0}

    return train_online(policy, task, steps=steps, group_size=group_size, update=update)
