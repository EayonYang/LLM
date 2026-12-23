
# 给出环境中所有可用的tool，并且提供运行接口

class Environment:
    def __init__(self, tools):
        self.tools = {tool.name: tool for tool in tools}

    def schemas(self):
        # 给模型看工具说明；真正的 Python 函数仍保存在 Tool 对象中。
        return [tool.schema() for tool in self.tools.values()]

    def step(self, toolcall):
        # toolcall 是字典，例如 {"name": "multiply", "arguments": {"a": 37, "b": 12}}。

        current_tool_name = toolcall["name"]
        current_tool_arg = toolcall["arguments"]

        if current_tool_name not in self.tools:
            return {'ok':False, 'error':'unknown_tool','name':current_tool_name}

        try:
            current_tool = self.tools[current_tool_name]
            current_res = current_tool.invoke(current_tool_arg)
            return {"ok": True, "current_res": current_res}
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": "invalid_arguments", "detail": str(exc)}
