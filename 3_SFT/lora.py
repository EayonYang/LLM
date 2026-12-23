"""用 LoRA 微调本地 GPT 的 QKV 投影。运行 python -m 3_SFT.lora 观察一次参数更新。"""

import math
from functools import partial
from importlib import import_module
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data_loader import SFTDataset, collate_sft
from generator import get_eos_id
from trainer import Trainer
from utils import load_checkpoint

GPT = import_module("2_PreTrain.gpt").GPT


class LoRALinear(nn.Module):
    """在现有 Linear 的输出上加 (alpha / rank) * B(A(x))。"""

    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear 需要包装 nn.Linear。")
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("rank 必须在 1 到 min(in_features, out_features) 之间。")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha 必须是有限正数。")

        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        # 跟随基座权重的 dtype 和 device。A 随机，B 为零，初始增量恰好为零。
        self.lora_A = nn.Parameter(base.weight.new_empty(rank,
                                                         base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features,
                                                         rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return self.base(x) + self.scale * update

    @torch.no_grad()
    def merged_weight(self):
        """返回可用于普通 Linear 的合并权重。"""
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


class LoRAGPT(nn.Module):
    """给已加载的本地 GPT 加入 LoRA，复用 Trainer 和 generate_answer 的接口。"""

    def __init__(self, model, *, rank=4, alpha=8.0):
        super().__init__()
        if not isinstance(model, GPT):
            raise TypeError("LoRAGPT 需要本项目的本地 GPT。")
        layers = [LoRALinear(block.attn.c_attn, rank, alpha)
                  for block in model.transformer.h]
        self.model = model.requires_grad_(False)
        # 已做过全量训练的基座可能留有梯度，清掉后 Trainer 的裁剪只考虑 A、B。
        self.model.zero_grad(set_to_none=True)
        for block, layer in zip(self.model.transformer.h, layers):
            block.attn.c_attn = layer
        self.block_size = model.block_size
        self.train(model.training)

    def forward(self, idx, targets=None):
        return self.model(idx, targets)

    def generate(self, idx, *args, **kwargs):
        return self.model.generate(idx, *args, **kwargs)

    def _adapter_parameters(self):
        return {
            name: param
            for name, param in self.named_parameters()
            if name.endswith((".lora_A", ".lora_B"))
        }

    def configure_optimizers(self, train_config):
        return torch.optim.AdamW(
            self._adapter_parameters().values(),
            lr=train_config.learning_rate,
            betas=train_config.betas,
            weight_decay=train_config.weight_decay,
        )

    def adapter_state_dict(self):
        """取出 A/B 张量的独立 CPU 副本，便于单独保存。"""
        return {name: param.detach().cpu().clone() for name, param in self._adapter_parameters().items()}

    @torch.no_grad()
    def load_adapter_state_dict(self, state):
        """将 A/B 张量装入已使用同一基座、rank 和 alpha 构建的模型。"""
        params = self._adapter_parameters()
        if state.keys() != params.keys():
            raise ValueError("adapter 参数名与模型不匹配。")
        for name, param in params.items():
            if not isinstance(state[name], torch.Tensor) or state[name].shape != param.shape:
                raise ValueError(f"{name} 的形状与模型不匹配。")
        for name, param in params.items():
            param.copy_(state[name])


def main():
    torch.manual_seed(1337)
    sft_dir = Path(__file__).resolve().parent
    path = sft_dir.parent / "2_PreTrain" / "checkpoint" / "local-best.pt"
    base, tok, _ = load_checkpoint(path, device="cpu")
    eos_id = get_eos_id(tok)
    train_set = SFTDataset(sft_dir / "data" / "train.jsonl", tok, base.block_size, eos_id)
    val_set = SFTDataset(sft_dir / "data" / "val.jsonl", tok, base.block_size, eos_id)
    collate_fn = partial(collate_sft, pad_id=eos_id)
    train_loader = DataLoader(train_set, batch_size=len(train_set),
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=len(val_set),
                            collate_fn=collate_fn)

    idx, targets = next(iter(train_loader))
    with torch.no_grad():
        before, _ = base(idx, targets)
        model = LoRAGPT(base, rank=4, alpha=8)
        initial, _ = model(idx, targets)
    torch.testing.assert_close(initial, before, rtol=0, atol=0)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"初始 logits 逐元素一致。LoRA 可训练参数 {trainable:,} / {total:,} ({trainable / total:.4%})")

    config = Trainer.get_default_config()
    config.device = "cpu"
    config.epochs = 1
    config.learning_rate = 1e-3
    config.weight_decay = 0.0
    trainer = Trainer(model, train_loader, val_loader, config)
    trainer.train()

    layer = base.transformer.h[0].attn.c_attn
    print(f"首步梯度范数 A={layer.lora_A.grad.norm().item():.6f}, B={layer.lora_B.grad.norm().item():.6f}")
    print("基座投影梯度", layer.base.weight.grad)
    with torch.no_grad():
        x = torch.randn(2, 3, layer.base.in_features)
        torch.testing.assert_close(layer(x), F.linear(x, layer.merged_weight(), layer.base.bias))
    print("已验证首层 LoRA 分支和合并权重的输出一致。")


if __name__ == "__main__":
    main()
