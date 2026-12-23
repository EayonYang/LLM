"""REINFORCE：用采样得到的回报加权动作的 log probability。"""

import torch

from .common import action_distribution, optimizer_step, sampled_logp, train_online


def train(policy, task, *, steps=9, group_size=12, learning_rate=1e-4):
    """没有参考模型或 critic；每批新样本更新一次。"""
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)

    def update(_index, rollout):
        logp = sampled_logp(action_distribution(policy, rollout), rollout)
        # 一条回答是多步动作的联合概率：沿有效 token 求和，不含 prompt 或填充。
        sequence_logp = logp.masked_fill(~rollout.mask, 0).sum(dim=1)
        # 对同一批采样，得分越高，增加整条回答概率的动力越大。
        loss = -(rollout.rewards * sequence_logp).mean()
        if rollout.rewards.ne(0).any():
            optimizer_step(optimizer, loss)
        return {"loss": loss.item()}

    return train_online(policy, task, steps=steps, group_size=group_size, update=update)
