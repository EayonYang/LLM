import json


class ToolAgent:
    def __init__(self, model, environment, memory, max_steps):
        self.model = model
        self.environment = environment # 管理和执行工具列表
        self.memory = memory           # 上下文记忆
        self.max_steps = max_steps

    def run(self, question):

        self.memory.add({"role": "user", "content": question})
        print('ToolAgent starts:',self.memory.msg)

        for step in range(1, self.max_steps + 1):
            # 给模型的是消息列表和工具说明，不是 Memory / Environment 对象。
            turn = self.model.generate(
                self.memory.msg, self.environment.schemas()
            )
            print(f"\n第 {step} 步，模型输出：", turn)
            self.memory.add(turn)

            # 模型没有提出工具请求，说明这一轮可以直接回答。
            if not turn.get("tool_calls"):
                return turn["content"]

            # 模型只提出请求，Python 在这里真正执行工具。
            for call in turn["tool_calls"]:
                toolcall = call["function"]
                print("执行工具：", toolcall["name"], toolcall["arguments"])
                observation = self.environment.step(toolcall)
                print("工具返回：", observation)

                # 保存工具结果，下一次 generate() 就能读到它。
                self.memory.add({
                    "role": "tool",
                    "name": toolcall["name"],
                    "tool_call_id": call["id"],
                    "content": json.dumps(observation, ensure_ascii=False),
                })

        return "已达到步数上限，任务尚未完成。"
