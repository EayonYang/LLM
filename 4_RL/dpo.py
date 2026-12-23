"""DPO：比较同一 prompt 的完整回答，也允许把直接 EOS 标成负例。"""

import torch
from torch.nn import functional as F

from generator import generate_answer, get_eos_id
from .common import completion_logp, encode_prompt, optimizer_step, read_jsonl


def load_pairs(path):
    """JSONL 一行一对；rejected="" 表示空回答，即只给 EOS 打分。"""
    pairs = read_jsonl(path)
    for index, row in enumerate(pairs, start=1):
        fields = ("instruction", "input", "chosen", "rejected")
        if any(not isinstance(row.get(key), str) for key in fields):
            raise ValueError(f"{path} 第 {index} 条缺少 DPO 字符串字段")
        if not row["chosen"].strip() or row["chosen"] == row["rejected"]:
            raise ValueError(f"{path} 第 {index} 条需要非空且不同的正例")
    return pairs


def preference_gap(model, tokenizer, instruction, prompt_input, chosen, rejected):
    chosen_logp = completion_logp(model, tokenizer, instruction, prompt_input, chosen)
    rejected_logp = completion_logp(model, tokenizer, instruction, prompt_input, rejected)
    return chosen_logp - rejected_logp


def train(policy, reference, tokenizer, pairs, *, steps=24, learning_rate=1e-4, beta=0.1):
    """每步取一个 prompt；同一正例的多个负例先分别算 loss，再取平均。"""
    groups = {}
    for row in pairs:
        key = (row["instruction"], row["input"], row["chosen"])
        groups.setdefault(key, []).append(row["rejected"])
    if not groups or steps < 1 or beta <= 0:
        raise ValueError("训练需要偏好对、正步数和正 beta。")

    examples = list(groups)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)
    # 参考模型对同一 prompt 的好坏回答分差固定，每对只算一次。
    with torch.no_grad():
        ref_gaps = {
            key: torch.stack([
                preference_gap(reference, tokenizer, *key, rejected)
                for rejected in negatives
            ])
            for key, negatives in groups.items()
        }

    history = []
    for step in range(steps):
        key = examples[step % len(examples)]
        instruction, prompt_input, chosen = key
        chosen_logp = completion_logp(policy, tokenizer, instruction, prompt_input, chosen)
        gaps = torch.stack([
            chosen_logp - completion_logp(policy, tokenizer, instruction, prompt_input, rejected)
            for rejected in groups[key]
        ])
        # gaps 表示当前更偏爱谁；margins 表示比 SFT 起点往正例方向走了多少。
        margins = gaps - ref_gaps[key]
        # 两组仍在同一训练步看到同一 prompt；新增负例不会给 King 增加优化器步数。
        loss = -F.logsigmoid(beta * margins).mean()

        # 只对 policy 反传：提高相对偏好不保证 chosen 的绝对概率上涨。
        optimizer_step(optimizer, loss)

        history.append({
            "step": step + 1, "prompt_input": prompt_input, "loss": loss.item(),
            "policy_gap": gaps.detach().tolist(), "margin": margins.detach().tolist(),
        })
        if step == 0 or (step + 1) % len(examples) == 0 or step + 1 == steps:
            print(f"步 {step + 1:2d} | {prompt_input:5s} | loss={loss.item():.4f}")
    return history


@torch.no_grad()
def inspect_answer(model, tokenizer, pair, max_new_tokens=16):
    """并排返回完整序列分数和实际贪心生成；空序列的分数就是首步 log P(EOS)。"""
    instruction, word = pair["instruction"], pair["input"]
    chosen, rejected = pair["chosen"], pair["rejected"]
    score = {
        answer: completion_logp(model, tokenizer, instruction, word, answer).item()
        for answer in (chosen, rejected, "")
    }
    device = next(model.parameters()).device
    inputs = torch.tensor([encode_prompt(tokenizer, instruction, word)], device=device)
    logits, _ = model(inputs)
    first = logits[0, -1].log_softmax(dim=-1)
    eos_id = get_eos_id(tokenizer)
    chosen_first = tokenizer.encode(chosen)[0]
    best_token = first.argmax().item()
    generated = generate_answer(model, tokenizer, instruction, word, max_new_tokens=max_new_tokens)
    return {
        "chosen_logp": score[chosen],
        "rejected_logp": score[rejected],
        "eos_logp": score[""],
        "first_chosen_p": first[chosen_first].exp().item(),
        "first_eos_p": first[eos_id].exp().item(),
        "first_token": "EOS" if best_token == eos_id else tokenizer.decode([best_token]),
        "generated": generated,
        "exact_match": generated.strip() == chosen,
    }
