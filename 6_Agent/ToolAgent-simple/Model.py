import json
import re
from uuid import uuid4

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Model:
    def __init__(self, path="Qwen/Qwen2.5-0.5B-Instruct"):
        # 使用本机已有缓存，不下载模型；Embedding 模型不用于这里的对话决策。
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
        ).eval()

    def generate(self, messages, tools):
        # Qwen 的模板会把工具名称、参数说明和历史一起整理成模型输入。

        inputs = self.tokenizer.apply_chat_template(
            messages, tools=tools, # 传入工具列表tools就会把工具说明和调用格式一起放进输入
            add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        with torch.inference_mode():
            # 这里的逻辑，因为LLM在训练的时候见过工具请求的指令：用户提出问题-判断需要那个工具-输出工具名称和参数-读取工具结果-回答用户
            output = self.model.generate(
                **inputs, max_new_tokens=256, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        # 只取新生成的部分，不把输入问题重复当成回答。
        size = inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(output[0, size:], skip_special_tokens=True)
        print('model generate output:\n', text)

        #! 把生成的文字识别为工具请求。
        # Qwen 模型生成原始文字中的<tool_call>...</tool_call>通过解析代码组装成为字典中的turn["tool_calls"]
        # 模型的工具请求形如 <tool_call>{"name":...,"arguments":...}</tool_call>。
        blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
        if text.count("<tool_call>") != len(blocks) or text.count("</tool_call>") != len(blocks):
            raise ValueError("模型生成的工具请求不完整")

        turn = {
            "role": "assistant",
            "content": re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip(),
        }
        if blocks:
            turn["tool_calls"] = [
                {"id": uuid4().hex,
                 "type": "function",
                 "function": json.loads(block)}
                for block in blocks
            ]
        return turn
