"""本地模型：接收消息和工具说明，返回模型生成的原始文字。"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Model:
    def __init__(self):
        path = "Qwen/Qwen2.5-0.5B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
        ).eval()

    def generate(self, messages, tools):
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        size = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(output[0, size:], skip_special_tokens=True).strip()
