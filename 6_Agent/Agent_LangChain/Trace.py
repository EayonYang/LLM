"""展示消息与执行证据；这些函数在运行后观察结果，不替 Agent 选工具。"""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

from Tools import execution_log


def show_messages(messages):
    print("\n[本次运行结束后的消息]")
    for index, message in enumerate(messages, 1):
        print(index, message.type, ":", message.content)
        if isinstance(message, AIMessage) and message.tool_calls:
            print("   tool_calls =", message.tool_calls)
        if isinstance(message, ToolMessage):
            print("   tool_call_id =", message.tool_call_id, "，status =", message.status)


def verify_example(messages, example):
    """同时检查真实函数记录、消息配对和最终数值，避免只凭答案判断。"""
    expected_arguments = example["expected_arguments"]
    expected_values = example["expected_values"]
    assert len(execution_log) == len(expected_values), "真实函数执行次数不符"

    # 收集申请位置，用 ID 检查结果确实位于相应工具申请之后。
    requests = {}
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                requests[call["id"]] = (index, call)

    observations = []
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage):
            request_index, call = requests[message.tool_call_id]
            assert request_index < index, "工具结果早于工具请求"
            assert message.status == "success", "工具返回错误"
            assert call["name"] == "multiply", "没有调用预期工具"
            observations.append(json.loads(message.content))

    assert len(observations) == len(expected_values), "工具结果消息次数不符"
    for index, record in enumerate(execution_log):
        assert record["ok"], "真实函数执行失败"
        assert record["arguments"] == expected_arguments[index], "工具输入参数不符"
        assert record["result"] == observations[index], "消息与真实返回不一致"
        value = observations[index]["current_res"]["value"]
        assert value == expected_values[index], "真实工具数值不符"

    final = messages[-1]
    assert isinstance(final, AIMessage) and not final.tool_calls, "模型尚未结束"
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", final.content)
    assert numbers and float(numbers[-1]) == expected_values[-1], "最终答案数值不符"
    print("[验收通过] 真实执行记录、ToolMessage 和最终回答相符。")
