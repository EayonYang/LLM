"""真实 stdio 客户端，并把 MCP 工具适配成原 Environment 可接受的对象。"""

import json
import os
import sys
from contextlib import contextmanager

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters

from existing import ROOT, Environment


class MCPTool:
    def __init__(self, definition, client, portal):
        self.name = definition.name
        self.definition = definition
        self.client = client
        self.portal = portal

    def schema(self):
        # 将 MCP 返回的 input_schema 转成旧 Model 接收的 function 格式。
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.definition.description or "",
                "parameters": self.definition.input_schema,
            },
        }

    def invoke(self, arguments):
        # Agent 是同步代码；portal 把异步 I/O 交给后台事件循环并等待结果。
        result = self.portal.call(self.client.call_tool, self.name, arguments)
        if result.is_error:
            detail = "\n".join(
                block.text for block in result.content if block.type == "text"
            )
            # 让已有 Environment 将工具错误回填给模型，不能把错误当成成功。
            raise RuntimeError(detail or "MCP 工具调用失败")
        if not isinstance(result.structured_content, dict):
            raise ValueError("本教学示例要求工具返回结构化字典")
        return result.structured_content


@contextmanager
def connect_tools():
    # 使用当前解释器和绝对路径，从任何工作目录运行都能启动同一环境的服务端。
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-u", str(ROOT / "mcp_server.py")],
        cwd=str(ROOT),
    )
    with start_blocking_portal() as portal:
        # async with Client 的进入和退出由 portal 管理，退出时关闭服务端子进程。
        with portal.wrap_async_context_manager(
            Client(parameters, read_timeout_seconds=15)
        ) as client:
            definitions = portal.call(client.list_tools)
            yield [MCPTool(item, client, portal) for item in definitions.tools]


def main():
    # 不经过模型，先单独验证“发现工具 → 调用工具”的真实链路。
    print("MCP 客户端 pid：", os.getpid())
    with connect_tools() as tools:
        environment = Environment(tools)
        print("服务端提供的工具：")
        print(json.dumps(environment.schemas(), ensure_ascii=False, indent=2))
        observation = environment.step({
            "name": "multiply",
            "arguments": {"a": 37, "b": 12},
        })
        print("真实调用结果：", observation)
        if not observation["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
