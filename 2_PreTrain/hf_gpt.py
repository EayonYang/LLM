import torch
from torch import nn
from torch.nn import functional as F


class HFGPT(nn.Module):
    """把 Transformers 的 GPT-2 接到本项目的 Trainer 接口。"""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.block_size = model.config.n_positions

    def forward(self, input_ids, targets=None):
        """targets 已经由 Dataset 移位，直接用对应位置的 logits 计算 loss。"""
        logits = self.model(input_ids=input_ids, use_cache=False).logits
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    def configure_optimizers(self, train_config):
        return torch.optim.AdamW(
            self.parameters(),
            lr=train_config.learning_rate,
            betas=train_config.betas,
            weight_decay=train_config.weight_decay,
        )

    def generate(self, input_ids, *, max_new_tokens, **kwargs):
        """沿用 HF 的生成循环；它使用绝对位置索引，不能超出位置表。"""
        if input_ids.size(1) + max_new_tokens > self.block_size:
            raise ValueError("提示词长度与生成长度之和超过了 GPT-2 的上下文长度。")

        # 单条 prompt 不含 padding；显式传 mask，允许 pad_id 与 EOS 相同。
        eos_id = kwargs.get("eos_token_id", self.model.config.eos_token_id)
        if kwargs.get("do_sample", False):
            kwargs.setdefault("top_k", 0)
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            pad_token_id=eos_id,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )
