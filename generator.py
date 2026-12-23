"""字符串推理入口：预训练做原始文本续写，SFT 按训练模板续写回答。"""

import torch
from data_loader import format_prompt


def get_eos_id(tok):
    """复用 tokenizer 已有的结束符；字符级词表没有约定的 EOS。"""
    if tok.method == "tiktoken":
        return tok.backend.eot_token
    if tok.method == "sentencepiece":
        eos_id = tok.backend.eos_id()
        return eos_id if eos_id >= 0 else None
    if tok.method == "bpe":
        return tok.backend.encoder.get("<|endoftext|>")
    return None


@torch.inference_mode()
def generate_text(model, tok, prompt, max_new_tokens=32, *, do_sample=False,
                  temperature=1.0, top_k=None, include_prompt=True):
    """两种模型统一接收 token IDs，返回续写；默认同时保留原 prompt。"""
    prompt_ids = tok.encode(prompt)
    if not prompt_ids:
        raise ValueError("请输入非空的提示词。")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0。")
    if do_sample and (temperature <= 0 or (top_k is not None and top_k < 1)):
        raise ValueError("采样时 temperature 必须大于 0，top_k 必须为正整数或 None")

    # 模型吃的是 [batch, time] 格式的整数索引，并且输入和参数必须在同一设备。
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = get_eos_id(tok)

    # 贪心模式只选最大 logits；temperature 和 top_k 只在采样时传入。
    options = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
    if eos_id is not None:
        options["eos_token_id"] = eos_id
    if do_sample:
        options["temperature"] = temperature
        if top_k is not None:
            options["top_k"] = min(top_k, tok.vocab_size)

    # 训练回调也会调用这里。临时关闭 dropout，生成后恢复调用前的模式。
    was_training = model.training
    model.eval()
    try:
        output = model.generate(input_ids, **options)
    finally:
        model.train(was_training)

    # 两类 model.generate 都返回 prompt + 新 token；只在生成部分查找 EOS。
    new_ids = output[0, len(prompt_ids):].tolist()
    if eos_id in new_ids:
        new_ids = new_ids[:new_ids.index(eos_id)]
    return tok.decode(prompt_ids + new_ids if include_prompt else new_ids)


def generate_answer(model, tok, instruction, input_text="", max_new_tokens=16, *,
                    do_sample=False, temperature=1.0, top_k=None):
    """SFT 推理复用 Dataset 的模板；返回回答，不包含 Instruction/Input。"""
    prompt = format_prompt(instruction, input_text)
    return generate_text(
        model, tok, prompt, max_new_tokens=max_new_tokens,
        do_sample=do_sample, temperature=temperature, top_k=top_k,
        include_prompt=False,
    )
