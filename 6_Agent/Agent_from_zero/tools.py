

# Tool：校验具体参数，再执行真正的业务函数

from dataclasses import dataclass
from typing import Callable
from pydantic import BaseModel, ConfigDict, Field

@dataclass
class Tool:
    name: str
    description: str
    args_type: type[BaseModel]
    handler: Callable
    # 工具定义：工具名称、描述、工具所需参数和工具的函数
    # 工具属性：格式校验schema和执行invoke


    def schema(self) -> dict:
        """返回模型可读的工具说明。"""
        return {"type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": self.args_type.model_json_schema(),
                }}

    def invoke(self, arguments: dict):
        """校验参数，再执行 handler。"""
        args = self.args_type.model_validate(arguments)
        return self.handler(**args.model_dump())

class MultiplyArgs(BaseModel):
    # 需要检查请求结构因此继承BaseModel
    model_config = ConfigDict(extra="forbid")

    a: float = Field(ge=-1e12, le=1e12)
    b: float = Field(ge=-1e12, le=1e12)


def multiply(a: float, b: float) -> dict:
    return {"value": a * b}

def build_tools(retriever=None) -> list[Tool]:
    # 始终注册 multiply。
    # 提供了 Retriever 时，再注册 search_notes。
    # 返回工具列表。
    tools = [Tool("multiply", "计算两个数的乘积。", MultiplyArgs, multiply)]
    if retriever is not None:
        tools.append(Tool(
            "search_notes", "检索本地笔记，返回原文、来源和相似度。",
            SearchArgs, retriever.search,
        ))
    return tools


class SearchArgs(BaseModel):

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=2, ge=1, le=5)
