"""任务定义与算法分离：任务负责动作空间、采样、奖励、评估。"""

import json
import math
from pathlib import Path

import torch
from torch.distributions import Categorical

from generator import generate_answer, get_eos_id
from .common import Rollout, encode_prompt, read_jsonl


class CopyTask:
    """保留单 token 候选模式，方便检查 PPO 比值和 critic。"""
    # 专门为 PPO / GRPO 训练设计的可控实验环境（Task Environment）
    # 构造一个非常简单的单 Token 复制任务，让模型根据输入中的一个词，预测并复制同一个词

    def __init__(self, tokenizer, device, data_path, temperature=2.0):
        # 1.读取json数据：instruction\train_words\held_out_word
        data = json.loads(Path(data_path).read_text(encoding="utf-8"))
        self.instruction = data["instruction"]
        self.words = (*data["train_words"], data["held_out_word"])
        if len(self.words) < 2 or len(set(self.words)) != len(self.words):
            raise ValueError("需要至少一个训练词和一个不同的留出词。")
        if temperature <= 0:
            raise ValueError("temperature 必须为正。")
        self.temperature = temperature

        # 2. tokenizer编码
        encoded = [tokenizer.encode(word) for word in self.words]
        if any(len(ids) != 1 for ids in encoded):
            raise ValueError("候选模式要求每个词只占一个 token；多 token 答案请用 text 模式。")
        self.token_ids = torch.tensor([ids[0] for ids in encoded], device=device)
        if self.token_ids.unique().numel() != len(self.words):
            raise ValueError("候选词必须对应不同的 token ID。")

        # 3. 构建prompt
        self.prompts = {
            word: torch.tensor([encode_prompt(tokenizer,
                                              self.instruction, word)], device=device)
            for word in self.words}
        self.train_examples = [{"input": word, "expected": word}
                               for word in self.words[:-1]]
        self.eval_examples = [{"input": self.words[-1], "expected": self.words[-1]}]

    def log_probs(self, model, word):
        # 获取模型对所有候选答案的对数概率
        logits, _ = model(self.prompts[word])
        return (logits[0, -1, self.token_ids] / self.temperature).log_softmax(dim=-1)

    @torch.no_grad() # 函数内部的 PyTorch 运算不记录梯度
    def sample(self, model, example, group_size):
        # 用当前模型采样回答、计算奖励、构造 Rollout

        # 1. 获取输入，并且从当前policy模型中采样actions
        word = example["input"]
        # 先获得模型对候选答案的Log Probability(1*词表大小)，再转化为一个离散概率分布，从这个分布中采样 group_size 次。模拟生成了group次答案。
        # 例如，actions = tensor([2, 0, 2, 3])表示4次采样，分别结果是对应候选词索引2的苹果、橘子等等
        actions = Categorical(logits=self.log_probs(model, word)).sample((group_size,)) # 候选词索引，不是原始词表中的Token ID
        # GRPO 需要针对同一个Prompt生成多个回答Actions，通过组内奖励比较构建相对 Advantage
        # 2.奖励函数
        # 找到正确答案example["expected"]在候选词self.words中的位置,即正确Action的词索引。如果相等则等于1.
        # 注意Reward 不是模型预测的概率。Probability：模型认为某个答案有多大可能性。Reward：环境根据实际答案给出的评价。
        rewards = (actions == self.words.index(example["expected"])).float()
        prompt = self.prompts[word]
        return Rollout(
            input_ids=prompt.expand(group_size, -1), actions=actions[:, None],
            mask=torch.ones_like(actions[:, None], dtype=torch.bool), rewards=rewards,
            prompt_length=prompt.size(1), temperature=self.temperature,
            answers=[self.words[index] for index in actions.tolist()], candidate_ids=self.token_ids,
        )

    @torch.no_grad()
    def evaluate(self, model, example):
        # 使用贪心策略进行评估
        scores = self.log_probs(model, example["input"])
        answer = self.words[scores.argmax().item()]
        return {
            "input": example["input"], "expected": example["expected"], "answer": answer,
            "reward": float(answer == example["expected"]),
            "p_correct": scores[self.words.index(example["expected"])].exp().item(),
        }


def exact_match(example, answer):
    """默认评分函数；可传入其他有限实数奖励，如格式检查或任务校验。"""
    return float(answer.strip() == example["expected"].strip())


class TextTask:
    """从全词表生成多 token 回答，评分函数通过 reward_fn 注入。"""

    def __init__(self, tokenizer, train_path, eval_path, *, max_new_tokens=8,
                 temperature=1.0, reward_fn=exact_match):
        self.tokenizer = tokenizer
        self.eos_id = get_eos_id(tokenizer)
        if self.eos_id is None or max_new_tokens < 1 or temperature <= 0:
            raise ValueError("文本任务需要 EOS、正温度和正的生成长度。")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.reward_fn = reward_fn
        self.train_examples = self._load_examples(train_path)
        self.eval_examples = self._load_examples(eval_path)
        train_keys = {(row["instruction"], row["input"]) for row in self.train_examples}
        if any((row["instruction"], row["input"]) in train_keys for row in self.eval_examples):
            raise ValueError("文本任务的留出 prompt 不能参与训练。")

    @staticmethod
    def _load_examples(path):
        rows = read_jsonl(path)
        for row in rows:
            if any(not isinstance(row.get(key), str) for key in ("instruction", "input", "expected")):
                raise ValueError(f"{path} 各行需要字符串 instruction、input、expected。")
        return rows

    def _reward(self, example, answer):
        reward = float(self.reward_fn(example, answer))
        if not math.isfinite(reward):
            raise ValueError("reward_fn 必须返回有限实数。")
        return reward

    @torch.no_grad()
    def sample(self, model, example, group_size):
        prompt = encode_prompt(self.tokenizer, example["instruction"], example["input"])
        if len(prompt) + self.max_new_tokens > model.block_size:
            raise ValueError("prompt 加生成预算超过模型上下文，请缩短输入或生成长度。")
        device = next(model.parameters()).device
        inputs = torch.tensor([prompt], device=device).repeat(group_size, 1)

        # 自回归 rollout：从完整词表采样，避免 generate 的额外采样配置改变分母。
        finished = torch.zeros(group_size, device=device, dtype=torch.bool)
        for _ in range(self.max_new_tokens):
            logits, _ = model(inputs)
            action = Categorical(logits=logits[:, -1] / self.temperature).sample()
            action = action.masked_fill(finished, self.eos_id)
            inputs = torch.cat([inputs, action[:, None]], dim=1)
            finished |= action.eq(self.eos_id)
            if finished.all():
                break

        actions = inputs[:, len(prompt):]
        is_eos = actions.eq(self.eos_id)
        # 首个 EOS 是实际采取的动作；之后补齐的 EOS 不参与 loss。
        mask = (is_eos.cumsum(dim=1) - is_eos.long()).eq(0)
        answers = [
            self.tokenizer.decode(response[valid & response.ne(self.eos_id)].tolist())
            for response, valid in zip(actions, mask)
        ]
        rewards = torch.tensor([self._reward(example, answer) for answer in answers], device=device)
        return Rollout(inputs[:, :-1], actions, mask, rewards, len(prompt), self.temperature, answers)

    @torch.no_grad()
    def evaluate(self, model, example):
        answer = generate_answer(
            model, self.tokenizer, example["instruction"], example["input"],
            max_new_tokens=self.max_new_tokens,
        )
        return {"input": example["input"], "expected": example["expected"],
                "answer": answer, "reward": self._reward(example, answer)}
