"""只负责调用本地 LLM，返回文字；不在这里判断 Agent 的动作格式。"""


class Model:
    def __init__(
        self,
        path="Qwen/Qwen2.5-0.5B-Instruct",
        device="cpu",
        max_new_tokens=256,
        max_context_tokens=8192,
    ):
        # 延迟导入，让只测试 Agent 的程序不用加载模型库。
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens

        # 保留原来的本地模型加载方式，不在运行时下载权重。
        self.tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.float32,
        )
        self.model = self.model.to(device)
        self.model.eval()

    def generate(self, messages, tools=None):
        # 原生工具调用传 tools，文本 ReAct 传 None。
        template_args = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "enable_thinking": False,
        }
        if tools:
            template_args["tools"] = tools

        inputs = self.tokenizer.apply_chat_template(
            messages,
            **template_args,
        )
        inputs = inputs.to(self.device)

        # 超长时明确报错，避免随意切掉一半工具请求或结果。
        input_size = inputs["input_ids"].shape[1]
        total_size = input_size + self.max_new_tokens
        if total_size > self.max_context_tokens:
            raise ValueError("上下文超过预算，请开始新会话或缩短历史")

        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # 只解码新增 token，返回原始文字，给 Agent 判断如何处理。
        new_tokens = output[0, input_size:]
        text = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        )
        return text.strip()
