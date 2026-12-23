"""复用本地 Transformers 推理方式，适配框架的聊天模型与工具消息接口。"""

import json
import re
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr


REACT_FORMAT = """
Respond with exactly one Action and Action Input JSON, OR Final Answer.
Request ONE tool, then STOP and wait for the real Observation.
For each multiplication request a tool, including every step of a chained calculation.
Never generate Observation yourself. The example dialogue is only a format example.
Available tools:
"""


def to_qwen_messages(messages):
    """框架消息对象 → 当前 Qwen 聊天模板接受的普通字典。"""
    roles = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}
    result = []
    for message in messages:
        if message.type not in roles or not isinstance(message.content, str):
            raise ValueError("这个教学适配器仅支持 system/human/ai/tool 文本消息")
        item = {"role": roles[message.type], "content": message.content}

        if message.type == "ai" and message.tool_calls:
            calls = []
            for call in message.tool_calls:
                calls.append({
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["args"]},
                })
            item["tool_calls"] = calls

        if message.type == "tool":
            item["tool_call_id"] = message.tool_call_id
            if message.name:
                item["name"] = message.name
        result.append(item)
    return result


def parse_qwen_response(text):
    """原始工具标签 → AIMessage.tool_calls；这里只解析，不执行工具。"""
    pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    blocks = re.findall(pattern, text, flags=re.S)
    if text.count("<tool_call") != len(blocks):
        raise ValueError("模型返回了不完整的工具开始标签")
    if text.count("</tool_call") != len(blocks):
        raise ValueError("模型返回了不完整的工具结束标签")

    calls = []
    for block in blocks:
        request = json.loads(block)
        if not isinstance(request, dict):
            raise ValueError("工具请求必须是 JSON 字典")
        name = request.get("name")
        arguments = request.get("arguments")
        if not isinstance(name, str) or not name:
            raise ValueError("工具请求需要有效名称")
        if not isinstance(arguments, dict):
            raise ValueError("工具 arguments 必须是字典")
        # LangChain 使用 name / args / id；不同于旧代码中的 function 外壳。
        calls.append({"name": name, "args": arguments, "id": uuid4().hex})

    content = re.sub(pattern, "", text, flags=re.S).strip()
    if not calls and not content:
        raise ValueError("模型返回了空内容")
    return AIMessage(content=content, tool_calls=calls)


def to_react_messages(messages, tools, examples):
    """框架仍用结构化消息；只在模型边界转成小模型更能遵循的文本协议。"""
    history = to_qwen_messages(messages)
    system_parts = []
    conversation = []
    for item in history:
        if item["role"] == "system":
            system_parts.append(item["content"])
            continue
        if item["role"] == "assistant" and item.get("tool_calls"):
            calls = item["tool_calls"]
            if len(calls) != 1:
                raise ValueError("文本适配器每轮只支持一个工具请求")
            call = calls[0]["function"]
            text = "Action: " + call["name"] + "\n"
            text += "Action Input: " + json.dumps(call["arguments"], ensure_ascii=False)
            item = {"role": "assistant", "content": text}
        elif item["role"] == "assistant":
            item = {"role": "assistant", "content": "Final Answer: " + item["content"]}
        elif item["role"] == "tool":
            item = {"role": "user", "content": "Observation: " + item["content"]}
        conversation.append(item)

    system_prompt = "\n".join(system_parts) + REACT_FORMAT
    system_prompt += json.dumps(tools, ensure_ascii=False)
    # 示例只影响输入上下文，不会由框架当成当前工具调用去执行。
    return [{"role": "system", "content": system_prompt}] + examples + conversation


def parse_react_response(text):
    """Action 文本同样转成 AIMessage.tool_calls，上层 Agent 不必改写循环。"""
    text = text.strip()
    if re.search(r"(?m)^Observation:", text):
        raise ValueError("模型不能编造 Observation")
    if text.startswith("Final Answer:"):
        if re.search(r"(?m)^Action(?: Input)?:", text):
            raise ValueError("不能同时申请工具和给出答案")
        answer = text[len("Final Answer:"):].strip()
        if not answer:
            raise ValueError("Final Answer 不能为空")
        return AIMessage(content=answer)

    pattern = r"Action:[ \t]*([A-Za-z_][A-Za-z0-9_-]*)[ \t]*\r?\n"
    pattern += r"Action Input:[ \t]*(\{.*\})"
    match = re.fullmatch(pattern, text, flags=re.S)
    if match is None:
        raise ValueError("需要一个 Action 和 Action Input，或 Final Answer")
    arguments = json.loads(match.group(2))
    if not isinstance(arguments, dict):
        raise ValueError("Action Input 必须是 JSON 字典")
    call = {"name": match.group(1), "args": arguments, "id": uuid4().hex}
    return AIMessage(content="", tool_calls=[call])


class LocalQwenChat(BaseChatModel):
    """适配接口，不修改权重，也不模拟模型。只实现本练习需要的文本工具调用。"""

    # BaseChatModel 本身基于 Pydantic；这些是可配置字段。
    model_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    protocol: str = "react"
    format_examples: list[dict] = Field(default_factory=list)
    device: str = "cpu"
    max_new_tokens: int = 256
    max_context_tokens: int = 8192
    verbose: bool = True

    # 权重与 tokenizer 是运行时对象，用 PrivateAttr 保存，不作为配置序列化。
    _tokenizer: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)
    _torch: Any = PrivateAttr(default=None)
    _model_calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self):
        return "local-qwen-transformers"

    @property
    def model_calls(self):
        return self._model_calls

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        # bind 只产生“带工具配置的可调用模型”，此处没有开始推理。
        if tool_choice not in (None, "auto"):
            raise NotImplementedError("当前适配器仅支持默认/auto 工具选择")
        schemas = []
        for tool in tools:
            schemas.append(convert_to_openai_tool(tool))
        return self.bind(tools=schemas, **kwargs)

    def _load(self):
        # 延迟加载：导入入口和运行离线测试时，不必加载权重。
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.float32,
        )
        self._model = self._model.to(self.device)
        self._model.eval()

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # BaseChatModel.invoke 最终调用本方法；外部不需要直接调用 _generate。
        if stop:
            raise NotImplementedError("当前适配器未实现自定义 stop 序列")
        self._load()
        self._model_calls += 1
        tools = kwargs.get("tools", [])
        if self.protocol == "react":
            history = to_react_messages(messages, tools, self.format_examples)
        elif self.protocol == "native":
            history = to_qwen_messages(messages)
        else:
            raise ValueError("protocol 只能是 react 或 native")
        template_args = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "enable_thinking": False,
        }
        if tools and self.protocol == "native":
            template_args["tools"] = tools
        inputs = self._tokenizer.apply_chat_template(history, **template_args)
        inputs = inputs.to(self.device)
        input_size = inputs["input_ids"].shape[1]
        if input_size + self.max_new_tokens > self.max_context_tokens:
            raise ValueError("上下文超过预算，请缩短历史或开始新会话")

        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        text = self._tokenizer.decode(
            output[0, input_size:],
            skip_special_tokens=True,
        ).strip()
        if self.verbose:
            print("[本地模型] 调用", self._model_calls, "，输入消息", len(messages), "条")
            print("[模型输入协议]", self.protocol, "；加入格式示例后", len(history), "条")
            print("[模型原文]\n" + text)

        if self.protocol == "react":
            message = parse_react_response(text)
        else:
            message = parse_qwen_response(text)
        message.response_metadata["raw_text"] = text
        return ChatResult(generations=[ChatGeneration(message=message)])
