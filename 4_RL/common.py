"""共享模型接口、回答打分和在线算法的 rollout 循环。"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from data_loader import format_prompt
from generator import get_eos_id
from utils import load_checkpoint


def load_policy(path, device="cpu", *, with_reference=True):
    """从同一 checkpoint 初始化策略与可选的冻结参考模型。"""
    policy, tokenizer, checkpoint = load_checkpoint(path, device=device)
    reference = None
    if with_reference:
        # 本地 GPT 的 MLP 含闭包，因此重新加载，避免 deepcopy 后引用原模块。
        reference, _, _ = load_checkpoint(path, device=device)
        reference.requires_grad_(False)
    # load_checkpoint 已调用 eval() 关闭 dropout；eval() 不妨碍策略求梯度。
    return policy, reference, tokenizer, checkpoint


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} 需要至少一行 JSON 对象。")
    return rows


def encode_prompt(tokenizer, instruction, prompt_input):
    return tokenizer.encode(format_prompt(instruction, prompt_input))


def completion_logp(model, tokenizer, instruction, prompt_input, answer):
    """DPO：给已有的回答（含 EOS）打分，不生成新答案。"""
    prompt = encode_prompt(tokenizer, instruction, prompt_input)
    eos_id = get_eos_id(tokenizer)
    if eos_id is None:
        raise ValueError("完整回答打分需要 tokenizer 自带 EOS。")
    completion = tokenizer.encode(answer) + [eos_id]
    ids = torch.tensor(prompt + completion, device=next(model.parameters()).device)
    if ids.numel() - 1 > model.block_size:
        raise ValueError("prompt 与回答超过模型上下文长度。")

    logits, _ = model(ids[:-1].unsqueeze(0))
    # 最后一个 prompt 位置预测首个回答 token；每一行取真实动作对应的列。
    log_probs = logits[0, len(prompt) - 1:].log_softmax(dim=-1)
    return log_probs.gather(-1, ids[len(prompt):, None]).sum()


@dataclass
class Rollout:
    """同一 prompt 的一组实际回答；每个回答有一个终局奖励。"""

    input_ids: torch.Tensor    # [G, prompt + response - 1]，供重新前向打分
    actions: torch.Tensor      # [G, response]，全词表 ID 或受限候选下标
    mask: torch.Tensor         # [G, response]，真实生成（含首次 EOS）为 True
    rewards: torch.Tensor      # [G]，奖励来自任务而非价值估计
    prompt_length: int
    temperature: float
    answers: list[str]
    candidate_ids: torch.Tensor | None = None
    old_logp: torch.Tensor | None = None


def action_distribution(model, rollout):
    """返回生成位置的完整 log 分布；与实际采样使用相同的温度和动作空间。"""
    if rollout.candidate_ids is not None:
        # 单步候选模式的所有回答共享 prompt，无需重复计算相同的 logits。
        logits, _ = model(rollout.input_ids[:1])
        scores = logits[:, -1:, rollout.candidate_ids]
        return (scores / rollout.temperature).log_softmax(dim=-1).expand(
            rollout.actions.size(0), -1, -1
        )

    logits, _ = model(rollout.input_ids)
    # 只取预测新 token 的位置，不给 prompt 算策略 loss。
    return (logits[:, rollout.prompt_length - 1:] / rollout.temperature).log_softmax(dim=-1)


def sampled_logp(log_probs, rollout):
    """从每一步的完整分布中，取这次真实采到的动作。"""
    return log_probs.gather(-1, rollout.actions.unsqueeze(-1)).squeeze(-1)


def response_mean(values, mask):
    """先对每个回答的有效 token 取均值，再对组取均值。"""
    return (values.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()


def clipped_policy_loss(new_logp, old_logp, advantages, mask, clip_eps):
    """PPO/GRPO：裁剪的是目标的收益，不是把概率直接限制在区间里。"""
    delta = (new_logp - old_logp).masked_fill(~mask, 0)
    ratio = delta.exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    advantage = advantages[:, None]  # 同一个回答的终局优势作用于该回答的有效 token。
    objective = torch.minimum(ratio * advantage, clipped * advantage)
    return -response_mean(objective, mask)


def reference_kl(log_probs, ref_log_probs, mask):
    """在采样前缀上计算准确的单步 KL(policy || reference)，再对回答取均值。"""
    token_kl = (log_probs.exp() * (log_probs - ref_log_probs)).sum(dim=-1)
    return response_mean(token_kl, mask)


def optimizer_step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def train_online(policy, task, *, steps, group_size, update):
    """在线方法的统一外循环：选 prompt → 采样与打分 → 更新 → 记录。"""
    if steps < 1 or group_size < 1 or not task.train_examples:
        raise ValueError("在线训练需要非空数据、正步数、正采样数。")

    history = []
    for step in range(steps):
        index = step % len(task.train_examples)
        example = task.train_examples[index]
        with torch.no_grad():
            rollout = task.sample(policy, example, group_size)
            # 采样结束后立即记录旧 logp；后续复用该批时严禁覆盖它。
            rollout.old_logp = sampled_logp(action_distribution(policy, rollout), rollout)
        metrics = update(index, rollout)

        record = {
            "step": step + 1,
            "input": example["input"],
            "reward": rollout.rewards.mean().item(),
            "answer_tokens": rollout.mask.sum(dim=1).float().mean().item(),
            "preview": rollout.answers[:3],
            **metrics,
        }
        history.append(record)
        print(f"步 {step + 1:2d} | 输入={example['input']!r} | "
              f"采样均奖={record['reward']:.3f} | loss={record['loss']:.4f} | "
              f"回答示例={record['preview']!r}")
    return history
