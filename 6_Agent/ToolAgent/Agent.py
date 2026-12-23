"""沿用简单版本的 Agent 循环；原生工具格式也放在本文件内解释。"""

import json
import re
from copy import deepcopy
from uuid import uuid4


REPAIR_PROMPT = (
    "上次输出格式不合法。需要工具时，请根据工具说明填写完整的 "
    "<tool_call> JSON </tool_call>，JSON 包含 name 和 arguments。"
    "不需要工具时直接回答，不要编造工具执行结果。"
)


class ToolAgent:
    def __init__(
        self,
        model,
        environment,
        memory,
        max_steps=6,
        max_tool_calls=6,
        max_parse_retries=1,
        verbose=False,
    ):
        if max_steps < 1:
            raise ValueError("max_steps 必须大于零")
        if max_tool_calls < 0 or max_parse_retries < 0:
            raise ValueError("工具次数和格式重试次数不能为负数")

        self.model = model
        self.environment = environment
        self.memory = memory
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_parse_retries = max_parse_retries
        self.verbose = verbose
        self.trace = []

    def parse_response(self, text):
        # 和旧 Model.py 的解析逻辑相同，只是放回当前 Agent 中。
        if not isinstance(text, str):
            raise ValueError("Model.generate 必须返回文字")

        pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
        blocks = re.findall(pattern, text, flags=re.S)
        if text.count("<tool_call") != len(blocks):
            raise ValueError("工具请求的开始标签不完整")
        if text.count("</tool_call") != len(blocks):
            raise ValueError("工具请求的结束标签不完整")

        calls = []
        for block in blocks:
            request = json.loads(block)
            if not isinstance(request, dict):
                raise ValueError("工具请求必须是 JSON 字典")

            name = request.get("name")
            arguments = request.get("arguments")
            if not isinstance(name, str) or not name:
                raise ValueError("工具请求缺少有效的 name")
            if not isinstance(arguments, dict):
                raise ValueError("工具请求缺少 arguments 字典")

            # 沿用原来 call['function'] 的结构，不引入新数据类。
            function_info = {
                "name": name,
                "arguments": arguments,
            }
            call = {
                "id": uuid4().hex,
                "type": "function",
                "function": function_info,
            }
            calls.append(call)

        content = re.sub(pattern, "", text, flags=re.S).strip()
        if not calls and not content:
            raise ValueError("模型返回了空内容")

        return {
            "role": "assistant",
            "content": content,
            "tool_calls": calls,
        }

    def finish(self, status, answer, step, tool_count):
        # 普通字典就能向调用方说明结果，不强制新增 schema.py。
        return {
            "status": status,
            "answer": answer,
            "steps": step,
            "tool_calls": tool_count,
            "trace": deepcopy(self.trace),
        }

    def run(self, question):
        self.trace = []
        tool_count = 0
        parse_retries = 0
        self.memory.add({"role": "user", "content": question})

        for step in range(1, self.max_steps + 1):
            # 1. 模型收到上下文消息列表和工具说明。
            messages = self.memory.snapshot()
            tools = self.environment.schemas()
            try:
                text = self.model.generate(messages, tools)
            except Exception as exc:
                return self.finish(
                    "model_error", str(exc), step, tool_count
                )

            if self.verbose:
                print("\n模型第", step, "步输出：")
                print(text)

            # 2. 本 Agent 判断：模型是在申请工具，还是最终回答。
            try:
                turn = self.parse_response(text)
            except ValueError as exc:
                if parse_retries >= self.max_parse_retries:
                    return self.finish(
                        "parse_error", str(exc), step, tool_count
                    )
                if step == self.max_steps:
                    return self.finish(
                        "parse_error", str(exc), step, tool_count
                    )
                parse_retries += 1
                self.memory.add({
                    "role": "user",
                    "content": REPAIR_PROMPT,
                })
                continue

            parse_retries = 0
            self.memory.add(turn)

            if not turn["tool_calls"]:
                return self.finish(
                    "completed", turn["content"], step, tool_count
                )

            # 3. Python 执行工具，不由模型直接执行函数。
            budget_exhausted = False
            for call in turn["tool_calls"]:
                toolcall = call["function"]
                if tool_count >= self.max_tool_calls:
                    budget_exhausted = True
                    observation = {
                        "ok": False,
                        "error": "tool_budget_exceeded",
                    }
                else:
                    tool_count += 1
                    observation = self.environment.step(toolcall)

                if self.verbose:
                    print("工具请求：", toolcall)
                    print("工具结果：", observation)

                self.trace.append({
                    "step": step,
                    "call_id": call["id"],
                    "tool": toolcall["name"],
                    "arguments": toolcall["arguments"],
                    "observation": observation,
                })

                # 4. 保存真实结果，让下一轮模型能够读到。
                message = {
                    "role": "tool",
                    "name": toolcall["name"],
                    "tool_call_id": call["id"],
                    "content": json.dumps(
                        observation,
                        ensure_ascii=False,
                    ),
                }
                self.memory.add(message)

            # 一批请求中的每条都已补齐响应，才因为预算停止。
            if budget_exhausted:
                return self.finish(
                    "tool_limit",
                    "工具调用次数已耗尽，任务尚未完成。",
                    step,
                    tool_count,
                )

        return self.finish(
            "step_limit",
            "模型调用步数已耗尽，任务尚未完成。",
            self.max_steps,
            tool_count,
        )
