"""手写分块在线 Softmax，并用 PyTorch SDPA 对照。运行 python -m 2_PreTrain.flash_attention。"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from utils import load_checkpoint


def online_causal_attention(q, k, v, *, tile_size=32, dropout_p=0.0):
    """等长的因果自注意力。Q、K、V 的形状均为 [batch, heads, time, head_dim]。"""
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.size(-2) == 0:
        raise ValueError("Q、K、V 需要是相同形状的非空四维张量。")
    if tile_size < 1:
        raise ValueError("tile_size 必须大于 0。")

    length, head_dim = q.shape[-2:]
    scale = 1.0 / math.sqrt(head_dim)
    output_dtype = q.dtype
    if output_dtype in (torch.float16, torch.bfloat16):
        q, k, v = q.float(), k.float(), v.float()

    outputs = []
    positions = torch.arange(length, device=q.device)

    # # 外层循环拿一个Q块，内层依次拿K、V块。
    for q_start in range(0, length, tile_size):
        q_end = min(q_start + tile_size, length)
        q_tile = q[:, :, q_start:q_end]
        row_shape = q_tile.shape[:-1] + (1,)
        running_max = q_tile.new_full(row_shape, float("-inf"))
        running_sum = q_tile.new_zeros(row_shape)
        running_value = torch.zeros_like(q_tile)

        # q_end 之后的 key 对这个 query 块的所有行都在未来，可以整块跳过。
        for k_start in range(0, q_end, tile_size):
            k_end = min(k_start + tile_size, q_end)
            k_tile, v_tile = k[:, :, k_start:k_end], v[:, :, k_start:k_end]
            scores = (q_tile @ k_tile.transpose(-2, -1)) * scale
            allowed = positions[k_start:k_end] <= positions[q_start:q_end, None]
            scores = scores.masked_fill(~allowed, float("-inf"))

            # 新旧块必须使用同一个最大值作为指数基准。
            new_max = torch.maximum(running_max, scores.amax(dim=-1, keepdim=True))
            old_scale = torch.exp(running_max - new_max)
            weights = torch.exp(scores - new_max)
            running_sum = old_scale * running_sum + weights.sum(dim=-1, keepdim=True)
            # 对 V 的加权项应用 attention dropout，分母仍是完整的 Softmax 分母。
            weights = F.dropout(weights, p=dropout_p) if dropout_p else weights
            running_value = old_scale * running_value + weights @ v_tile
            running_max = new_max

        outputs.append(running_value / running_sum)

    return torch.cat(outputs, dim=-2).to(output_dtype)


class FlashCausalSelfAttention(nn.Module):
    """沿用原 Attention 的投影矩阵和 dropout，替换中间的注意力计算。"""

    def __init__(self, original, implementation="sdpa", tile_size=32):
        super().__init__()
        if implementation not in ("online", "sdpa"):
            raise ValueError("implementation 可选 online 或 sdpa。")
        self.implementation = implementation
        self.tile_size = tile_size
        self.n_head = original.n_head
        self.n_embd = original.n_embd
        self.c_attn = original.c_attn
        self.c_proj = original.c_proj
        self.attn_dropout = original.attn_dropout
        self.resid_dropout = original.resid_dropout
        # 沿用已有 checkpoint 的键和形状。两条新路径自行处理因果掩码。
        self.register_buffer("bias", original.bias)
        self.train(original.training)

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = (
            part.reshape(batch, length, self.n_head, channels // self.n_head).transpose(1, 2)
            for part in self.c_attn(x).split(self.n_embd, dim=-1)
        )
        # SDPA 直接使用 dropout_p，因此 eval 时要显式传 0。
        dropout_p = self.attn_dropout.p if self.training else 0.0
        if self.implementation == "online":
            y = online_causal_attention(q, k, v, tile_size=self.tile_size, dropout_p=dropout_p)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        y = y.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.resid_dropout(self.c_proj(y))


def enable_flash_attention(model, *, implementation="sdpa", tile_size=32):
    """在内存中替换本地 GPT 各层的 attention，保留原参数、设备和 checkpoint 键。"""
    for block in model.transformer.h:
        block.attn = FlashCausalSelfAttention(block.attn, implementation, tile_size)
    return model


@torch.inference_mode()
def main():
    path = Path(__file__).with_name("checkpoint") / "local-best.pt"
    model, tok, _ = load_checkpoint(path, device="cpu")
    idx = torch.tensor([tok.encode("Hello, world. Today I am learning how attention works.")])
    expected, _ = model(idx)

    for implementation in ("online", "sdpa"):
        enable_flash_attention(model, implementation=implementation, tile_size=4)
        logits, _ = model(idx)
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
        print(implementation, "与原 Attention 的 logits 最大误差", (logits - expected).abs().max().item())
    print("当前 SDPA 对照运行在 CPU。")


if __name__ == "__main__":
    main()
