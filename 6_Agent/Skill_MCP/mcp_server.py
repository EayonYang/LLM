"""把原来的乘法函数暴露为 MCP 工具；本进程不加载 LLM。"""

import os
import sys

from mcp.server import MCPServer
from pydantic import StrictFloat

from existing import MultiplyArgs, multiply as local_multiply

# 快速创建一个mcp server的函数
mcp = MCPServer("learning-multiply", log_level="WARNING")


# 装饰器：从函数的注释中提取函数的用途以及参数的含义
@mcp.tool() #将函数登记为可发现、可调用的 MCP 工具
def multiply(a: StrictFloat, b: StrictFloat) -> dict[str, float]:
    """计算两个数字的乘积，返回含 value 的字典。"""
    # SDK 检查类型；沿用原参数类继续检查有限值。
    checked = MultiplyArgs(a=a, b=b)
    result = local_multiply(**checked.model_dump())
    # stdio 的 stdout 留给 MCP 协议，教学日志必须写到 stderr。
    print(
        f"[MCP 服务端 pid={os.getpid()}] multiply({a}, {b}) -> {result}",
        file=sys.stderr,
        flush=True,
    )
    return result




if __name__ == "__main__":
    mcp.run(transport="stdio")
