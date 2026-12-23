"""把检索证据装进生成模型的上下文，并返回实际使用的来源。"""

from dataclasses import dataclass

from data_loader import format_prompt
from generator import generate_text
from utils import load_checkpoint
from .model_files import resolve_hf_model

INSTRUCTION = "Answer in the question's language using only the evidence. Cite its [number]. If insufficient, say so."
NO_EVIDENCE = "没有找到能放进上下文的证据，无法根据资料回答。"


def _evidence_text(question, hits):
    lines = [f"[{index}] {hit.chunk.text}" for index, hit in enumerate(hits, start=1)]
    return "Evidence:\n" + "\n\n".join(lines) + f"\nQuestion: {question}"


@dataclass(frozen=True)
class Result:
    text: str
    sources: list
    prompt_tokens: int
    # 只在有可用证据、且真正调用生成器时设置。
    generated: bool


class LocalGenerator:
    """加载项目自有的 GPT checkpoint，复用原 tokenizer 与生成接口。"""

    def __init__(self, checkpoint, *, device):
        self.model, self.tokenizer, _ = load_checkpoint(checkpoint, device=device)
        self.context_size = self.model.block_size

    def prompt(self, question, hits):
        return self.format_messages(INSTRUCTION, _evidence_text(question, hits))

    def format_messages(self, system_text, user_text):
        return format_prompt(system_text, user_text)

    def encode(self, prompt):
        return self.tokenizer.encode(prompt)

    def generate(self, prompt, *, max_new_tokens):
        return generate_text(
            self.model, self.tokenizer, prompt, max_new_tokens=max_new_tokens,
            include_prompt=False,
        ).strip()


class HFGenerator:
    """加载 Transformers 生成模型；可用 Hub ID 或完整的本地模型目录。"""

    def __init__(self, model_name, *, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name, local_only = resolve_hf_model(model_name, for_generation=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype="auto", local_files_only=local_only,
        ).to(device).eval()
        self.context_size = getattr(self.model.config, "max_position_embeddings", None)
        if self.context_size is None:
            raise ValueError("生成模型的 config 未声明上下文窗口。")

    def prompt(self, question, hits):
        return self.format_messages(INSTRUCTION, _evidence_text(question, hits))

    def format_messages(self, system_text, user_text):
        if self.tokenizer.chat_template:
            messages = [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # 普通 base 模型可能没有聊天模板，只能做文本续写。
        return format_prompt(system_text, user_text)

    def encode(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=not bool(self.tokenizer.chat_template))

    def generate(self, prompt, *, max_new_tokens):
        import torch

        device = next(self.model.parameters()).device
        input_ids = torch.tensor([self.encode(prompt)], dtype=torch.long, device=device)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id,
            )
        return self.tokenizer.decode(output[0, input_ids.size(1):], skip_special_tokens=True).strip()


def answer(question, hits, generator, *, max_new_tokens=24, build_prompt=None):
    """按相似度顺序塞入完整片段，预留生成预算，绝不静默截断 prompt。"""
    if not hits:
        return Result(NO_EVIDENCE, [], 0, False)
    if not 0 < max_new_tokens < generator.context_size:
        raise ValueError("max_new_tokens 必须大于 0 且小于生成模型的上下文窗口。")

    # 两种 RAG 可以共用上下文预算；不指定时仍用手写版的提示词。
    build_prompt = generator.prompt if build_prompt is None else build_prompt
    budget = generator.context_size - max_new_tokens
    if len(generator.encode(build_prompt(question, []))) > budget:
        raise ValueError("仅问题与模板就超出 prompt 预算，请缩短问题或生成预算。")

    used = []
    for hit in hits:
        candidate = used + [hit]
        if len(generator.encode(build_prompt(question, candidate))) <= budget:
            used = candidate
    if not used:
        return Result(NO_EVIDENCE, [], 0, False)

    prompt = build_prompt(question, used)
    text = generator.generate(prompt, max_new_tokens=max_new_tokens)
    return Result(text, used, len(generator.encode(prompt)), True)
