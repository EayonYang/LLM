"""在现有本地 GPT 上逐层缓存 K、V。运行 python -m 2_PreTrain.kv_cache 查看对照。"""

import math
from pathlib import Path

import torch
from torch.nn import functional as F

from utils import load_checkpoint


def _cached_attention(attn, x, past, past_len):
    batch, length, channels = x.shape
    q, k_new, v_new = attn.c_attn(x).split(channels, dim=-1)
    q, k_new, v_new = (
        part.reshape(batch, length, attn.n_head, channels // attn.n_head).transpose(1, 2)
        for part in (q, k_new, v_new)
    )

    # Q 只有本次输入的位置。K、V 在 token 维拼接历史和本次输入。
    k, v = k_new, v_new
    if past is not None:
        k_old, v_old = past
        k = torch.cat((k_old, k_new), dim=-2)
        v = torch.cat((v_old, v_new), dim=-2)

    total_len = past_len + length
    scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    # 使用原因果矩阵的对应行。query 的第 0 行位于全局位置 past_len。
    mask = attn.bias[:, :, past_len:total_len, :total_len].bool()
    weights = attn.attn_dropout(F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1))
    y = (weights @ v).transpose(1, 2).contiguous().view(batch, length, channels)
    return attn.resid_dropout(attn.c_proj(y)), (k, v)


@torch.inference_mode()
def forward_with_cache(model, idx, past_key_values=None):
    """输入本次新增的 token，返回这些位置的 logits 和各层 (K, V)。需先 model.eval()。"""
    if model.training:
        raise ValueError("KV Cache 推理需要先调用 model.eval()。")
    if idx.ndim != 2 or idx.size(1) == 0:
        raise ValueError("idx 应为形状 [batch, 本次输入长度] 的非空序列。")

    blocks = model.transformer.h
    past_len = 0
    if past_key_values is not None:
        if len(past_key_values) != len(blocks):
            raise ValueError("缓存需要和模型的层数一致。")
        past_len = past_key_values[0][0].size(-2)

    total_len = past_len + idx.size(1)
    if total_len > model.block_size:
        raise ValueError("缓存与本次输入超出位置表，请从最近的完整窗口重新 prefill。")

    # 本地 GPT 用绝对位置嵌入。新 token 的位置从 past_len 接着数。
    positions = torch.arange(past_len, total_len, device=idx.device)
    x = model.transformer.drop(model.transformer.wte(idx) +
                               model.transformer.wpe(positions))
    present_key_values = []
    for layer, block in enumerate(blocks):
        past = past_key_values[layer] if past_key_values is not None else None
        attn_out, present = _cached_attention(block.attn, block.ln_1(x),
                                              past, past_len)
        x = x + attn_out
        x = x + block.mlpf(block.ln_2(x))
        present_key_values.append(present)

    logits = model.lm_head(model.transformer.ln_f(x))
    return logits, tuple(present_key_values)


@torch.inference_mode()
def generate_with_cache(model, idx, max_new_tokens, temperature=1.0,
                        do_sample=False,
                        top_k=None, eos_token_id=None):
    """与 GPT.generate 一样返回 prompt 加续写，并复用每层历史 K、V。"""
    past = None
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        if past is None or idx.size(1) > model.block_size:
            # 首次 prefill。窗口移动后，沿用原 GPT 的行为，从位置 0 重建。
            logits, past = forward_with_cache(model, idx[:, -model.block_size:])
        else:
            logits, past = forward_with_cache(model, idx[:, -1:], past)

        logits = logits[:, -1, :]
        if do_sample:
            logits = logits / temperature
            if top_k is not None:
                scores, candidates = torch.topk(logits, min(top_k, logits.size(-1)))
                sampled = torch.multinomial(F.softmax(scores, dim=-1), 1)
                next_id = candidates.gather(-1, sampled)
            else:
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
        else:
            next_id = logits.argmax(dim=-1, keepdim=True)

        if eos_token_id is not None:
            next_id = next_id.masked_fill(finished[:, None], eos_token_id)
            finished |= next_id[:, 0].eq(eos_token_id)
        idx = torch.cat((idx, next_id), dim=1)
        if eos_token_id is not None and finished.all():
            break

    return idx


@torch.inference_mode()
def main():
    path = Path(__file__).with_name("checkpoint") / "local-best.pt"
    model, tok, _ = load_checkpoint(path, device="cpu")
    prompt = torch.tensor([tok.encode("Hello, world. I am learning KV cache.")])

    split = 3
    _, cache = forward_with_cache(model, prompt[:, :split])
    tail_logits, longer_cache = forward_with_cache(model, prompt[:, split:], cache)
    full_logits, _ = model(prompt)
    torch.testing.assert_close(tail_logits, full_logits[:, split:],
                               rtol=1e-4, atol=1e-4)
    print("第一层 K 形状", tuple(cache[0][0].shape), "→", tuple(longer_cache[0][0].shape))
    print("分段 logits 最大误差", (tail_logits - full_logits[:, split:]).abs().max().item())

    cached_ids = generate_with_cache(model, prompt, max_new_tokens=8)
    plain_ids = model.generate(prompt, max_new_tokens=8)
    torch.testing.assert_close(cached_ids, plain_ids)
    print("两条路径的贪心 token 一致。续写", repr(tok.decode(cached_ids[0].tolist())))


if __name__ == "__main__":
    main()
