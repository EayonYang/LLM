"""独立的文本 ReAct Agent；主要流程与 ToolAgent 相同，区别直接写在本文件。"""

import json
import re
from copy import deepcopy
from uuid import uuid4


REPAIR_PROMPT = (
    "Invalid format. Before an Action, output one short Thought: line "
    "(at most 100 characters), then Action: and Action Input: JSON. "
    "Or output Final Answer:. Never generate Observation yourself."
)


class ReActAgent:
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
        # [区别 1] 这里识别 Action 文本，而不是原生 tool_call 标签。
        if not isinstance(text, str):
            raise ValueError("Model.generate 必须返回文字")
        text = text.strip()

        # Observation 只能由程序的真实工具结果产生。
        if re.search(r"(?m)^Observation:", text):
            raise ValueError("模型不能自行生成 Observation")
        if "<tool_call" in text:
            raise ValueError("当前 Agent 使用 Action 格式")

        action_pattern = r"(?m)^Action:[ \t]*([A-Za-z_][A-Za-z0-9_-]*)[ \t]*$"
        actions = list(re.finditer(action_pattern, text))
        final = re.search(r"(?m)^Final Answer:[ \t]*", text)

        if final:
            if actions or re.search(r"(?m)^Action Input:", text):
                raise ValueError("一次只能申请动作或给出答案")
            answer = text[final.end():].strip()
            if not answer:
                raise ValueError("Final Answer 不能为空")
            return {
                "role": "assistant",
                "content": answer,
                "tool_calls": [],
            }

        if len(actions) != 1:
            raise ValueError("请给出一个 Action 或 Final Answer")

        action = actions[0]

        # [新增] Action 前必须有一句简短说明，不能只在提示中口头要求。
        thought_line = text[:action.start()].strip()
        if not thought_line.startswith("Thought:"):
            raise ValueError("Action 前需要一行 Thought")
        thought = thought_line[len("Thought:"):].strip()
        if not thought:
            raise ValueError("Thought 不能为空")
        if len(thought.splitlines()) != 1:
            raise ValueError("Thought 只能占一行")
        if len(thought) > 100:
            raise ValueError("Thought 最多 100 个字符，请简短说明动作目的")

        input_matches = list(re.finditer(r"(?m)^Action Input:[ \t]*", text))
        if len(input_matches) != 1:
            raise ValueError("需要唯一的 Action Input")
        input_match = input_matches[0]
        if input_match.start() < action.end():
            raise ValueError("Action Input 必须在 Action 后面")
        if text[action.end():input_match.start()].strip():
            raise ValueError("Action 和参数之间不能夹入其他内容")

        # 一轮只接收一个完整参数字典，后面不能附带伪造结果。
        payload = text[input_match.end():].strip()
        arguments, end = json.JSONDecoder().raw_decode(payload)
        if payload[end:].strip():
            raise ValueError("参数后不能附带其他动作或回答")
        if not isinstance(arguments, dict):
            raise ValueError("Action Input 必须是 JSON 字典")

        # 转成与 ToolAgent 相同的字典，执行工具的部分就可以保持一致。
        function_info = {
            "name": action.group(1),
            "arguments": arguments,
        }
        call = {
            "id": uuid4().hex,
            "type": "function",
            "function": function_info,
        }
        return {
            "role": "assistant",
            "content": "",
            "thought": thought,  # 仅作本次动作说明，不参与工具参数。
            "tool_calls": [call],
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
            # [区别 2] 工具说明已在 main.py 的提示词里，这里不启用原生模板。
            tools = None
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
            # [区别 3] 保存 Action 原文，不在历史里写原生 tool_calls 字段。
            assistant_message = {
                "role": "assistant",
                "content": text,
            }
            self.memory.add(assistant_message)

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

                self.trace.append({
                    "step": step,
                    "thought": turn["thought"],  # 将说明与真实工具结果对应。
                    "call_id": call["id"],
                    "tool": toolcall["name"],
                    "arguments": toolcall["arguments"],
                    "observation": observation,
                })

                # [区别 4] 用 Observation 文本回填，不使用原生 tool 角色。
                observation_text = json.dumps(
                    observation,
                    ensure_ascii=False,
                )
                message = {
                    "role": "user",
                    "content": "Observation: " + observation_text,
                }
                self.memory.add(message)

                # 显示刚写进历史的真实观察，便于看清 ReAct 的反馈环节。
                if self.verbose:
                    print(message["content"])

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
