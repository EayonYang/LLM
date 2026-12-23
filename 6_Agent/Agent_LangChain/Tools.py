"""两个版本共享同一真实乘法工具；框架接管旧 Tool 包装器的主要职责。"""

import json
import math

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict


class MultiplyArgs(BaseModel):
    # 沿用手写项目的参数约束；同一份定义用于模型说明与执行前校验。
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    a: float
    b: float


# 仅作为顺序运行练习的执行证据。不是会话记忆，也不用于控制模型动作。
# 每个案例开始前清空；多用户服务应换成按运行隔离的日志/事件存储。
execution_log = []


@tool(args_schema=MultiplyArgs)
def multiply(a: float, b: float):
    """计算两个数字的乘积；连续计算时使用上一步工具返回的数值。"""
    arguments = {"a": a, "b": b}
    print("[真实工具执行] multiply 输入：", arguments)
    try:
        value = a * b
        if not math.isfinite(value):
            raise ValueError("乘积溢出，不是有限数值")
    except Exception as exc:
        execution_log.append({"name": "multiply", "arguments": arguments, "ok": False})
        # ToolException 可以被工具包装器转换成错误 ToolMessage，交回模型。
        raise ToolException(str(exc)) from exc

    result = {"ok": True, "current_res": {"value": value}}
    execution_log.append({
        "name": "multiply",
        "arguments": arguments,
        "ok": True,
        "result": result,
    })
    print("[真实工具返回]", result)
    return result


def validation_error_message(error):
    return json.dumps({"ok": False, "error": "invalid_arguments", "detail": str(error)})


def execution_error_message(error):
    return json.dumps({"ok": False, "error": "tool_execution_failed", "detail": str(error)})


# 框架先校验再调用函数；失败转为消息，避免把参数错误当成功结果。
multiply.handle_validation_error = validation_error_message
multiply.handle_tool_error = execution_error_message
