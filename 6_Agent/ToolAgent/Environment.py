"""负责管理工具列表、按名称选择工具，并统一返回成功或失败。"""

import json

from pydantic import ValidationError


class Environment:
    def __init__(self, tools):
        self.tools = {}

        # 用普通循环注册，明确显示“名称对应工具对象”的过程。
        for tool in tools:
            if tool.name in self.tools:
                raise ValueError("工具名称不能重复：" + tool.name)
            self.tools[tool.name] = tool

    def schemas(self):
        descriptions = []
        for tool in self.tools.values():
            descriptions.append(tool.schema())
        return descriptions

    def step(self, toolcall):
        # toolcall 是一个普通字典，不依赖额外的 ToolCall 类。
        if not isinstance(toolcall, dict):
            return {
                "ok": False,
                "error": "invalid_call",
                "detail": "工具请求必须是字典",
            }

        name = toolcall.get("name")
        arguments = toolcall.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return {
                "ok": False,
                "error": "invalid_call",
                "detail": "请求需要 name 字符串和 arguments 字典",
            }

        if name not in self.tools:
            return {
                "ok": False,
                "error": "unknown_tool",
                "name": name,
            }

        # Environment 找工具；Tool.invoke 检查参数并调用真实函数。
        current_tool = self.tools[name]
        try:
            current_res = current_tool.invoke(arguments)
        except ValidationError as exc:
            return {
                "ok": False,
                "error": "invalid_arguments",
                "detail": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": "tool_execution_failed",
                "detail": str(exc),
            }

        # 结果必须能写成 JSON 文字，才能交回模型。
        try:
            json.dumps(current_res, allow_nan=False)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_result",
                "detail": "工具结果必须是可序列化的有限 JSON 数据",
            }

        # 沿用简单版本中的 current_res 字段，减少不必要的命名改动。
        return {
            "ok": True,
            "current_res": current_res,
        }
