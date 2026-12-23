

# Environment：提供工具说明，并按名字找到工具，把工具请求变成执行结果。

from schemas import ToolCall

class LocalEnvironment:
    def __init__(self, tools):
        # 使用字典注册工具
        self.tools = {tool.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("工具名称不能重复")

    def schemas(self) -> list[dict]:
        # 生成给模型看的工具说明，包括参数的 JSON Schema
        return [tool.schema() for tool in self.tools.values()]

    def step(self, call: ToolCall) -> dict:
        # 检查工具是否注册→ 校验参数→ 执行业务函数→ 返回统一结果
        # 可以把call当作当前被召回的工具
        if call.name not in self.tools:
            return {"ok": False, "error": "unknown_tool", "name": call.name}
        try:
            data = self.tools[call.name].invoke(call.arguments)
            return {"ok": True, "data": data}
        except ValueError as exc:
            return {"ok": False, "error": "invalid_arguments", "detail": str(exc)}
        except Exception:
            logger.exception("工具执行失败: %s", call.name)
            return {"ok": False, "error": "tool_execution_failed"}
