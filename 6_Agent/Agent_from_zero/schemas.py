

# 用来集中定义各模块之间传递的数据格式。
# 先生成工具请求，model接受内容和工具，生成回复并把内部对象转换成历史消息。

# schemas.py 是一种代码组织习惯，Python 并不要求必须有这个文件。项目很小时可以放在一起，当前拆开更方便你理解模块边界。
# 把这些定义放在独立文件中，有三个作用：
# - 统一格式：Model 和 Environment 对字段名称、数据类型有一致约定。
# - 校验数据：使用 Pydantic 时，可以发现缺少字段、字段类型错误等问题。
# - 减少耦合：Model、Agent、Environment 都导入公共数据定义，避免为了使用一个数据类而互相导入业务模块。

from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field



# 给工具名称、参数和消息约定统一格式，是常见做法
class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # 每次创建工具请求时，生成一个新的调用 ID。
    id: str = Field(default_factory=lambda: uuid4().hex)
    name: str = Field(min_length=1) # Field为注释属性赋值
    arguments: dict

# class AssistantTurn:
#     content : str
#     tool_calls : list[ToolCall]

class AssistantTurn(BaseModel):
    # 请求工具时，可以暂时没有回答正文。
    content: str = ""

    # 普通回答时，可以没有工具请求。
    # 第一版每轮最多调用一个工具。
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        max_length=1,
    )

    def to_message(self) -> dict:
        """转换为可以保存到会话历史中的消息。"""

        message = {
            "role": "assistant",
            "content": self.content,
        }

        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for call in self.tool_calls
            ]

        return message

class RunResult(BaseModel):
    status: str
    answer: str
    steps: int


# 举例：
######! 1.一个工具请求类似：
# ToolCall(name='multuply', arguments={"value1":23, "value2":45})

######! 2.AssistantTurn.to_message()类似：
# {
#     "role": "assistant",
#     "content": "",
#     "tool_call":
#         [{"id":'...', "type": "function", "function": {"name":'multiply', "arguments":{"a": 37, "b": 12}}}, # 参数可能不同模型格式不一样
#          {"id":'...', "type": "function", "function": {"name":'multiply2', "arguments":{"a2": 37, "b2": 12}}}, ]
# }
