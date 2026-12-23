"""保留原来的 Tool 包装器、乘法函数和 tool_list，不再多拆业务模块。"""

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict


@dataclass
class Tool:
    name: str
    description: str
    arguments: type[BaseModel]  # 参数说明和检查共用这一份定义。
    function: Callable         # 保存真正要执行的函数对象。

    def schema(self):
        # 这里给模型看说明，不把真实函数传给模型。
        function_info = {
            "name": self.name,
            "description": self.description,
            "parameters": self.arguments.model_json_schema(),
        }
        return {
            "type": "function",
            "function": function_info,
        }

    def invoke(self, arguments):
        # invoke 是所有工具统一的入口：先检查，再执行。
        checked_args = self.arguments.model_validate(arguments)
        values = checked_args.model_dump()
        return self.function(**values)


class MultiplyArgs(BaseModel):
    # 拒绝数字字符串、多余字段以及 NaN / Infinity。
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )
    a: float
    b: float


def multiply(a: float, b: float):
    # 实际业务函数只负责计算，不处理模型、记忆和消息格式。
    return {"value": a * b}


def tool_list():
    # 新增工具时，在这里注册名称、用途、参数类和函数。
    multiply_tool = Tool(
        name="multiply",
        description="计算两个数字的乘积。",
        arguments=MultiplyArgs,
        function=multiply,
    )
    tools = [multiply_tool]
    return tools
