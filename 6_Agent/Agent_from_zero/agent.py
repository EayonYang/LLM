



import json
import logging
from environments import LocalEnvironment
from memory import ConversationMemory
from models.base import ChatModel
from schemas import RunResult

logger = logging.getLogger(__name__)

# Agent：组织参数、调用模型、执行请求、回填上下文

class Agent:
    def __init__(self, model: ChatModel,
                 environment: LocalEnvironment,
                 memory: ConversationMemory,
                 max_steps: int = 6):
        if max_steps < 1:
            raise ValueError("max_steps 必须大于零")
        #! agent组装接受model、environment、memory、
        self.model = model
        self.environment = environment # 管理和执行工具列表
        self.memory = memory           # 上下文记忆
        self.max_steps = max_steps

    def run(self, question: str) -> RunResult:
        #! 1.添加assistant问题
        self.memory.append({"role": "user", "content": question})

        for step in range(1, self.max_steps + 1):
            logger.info("model_step=%s", step)
            #! 2.模型每一轮生成回复
            try:
                # 告诉模型上下文记忆，和工具列表
                turn = self.model.generate(
                    self.memory.snapshot(), self.environment.schemas()
                )
                print('turn:',turn)
            except (ValueError, RuntimeError):
                logger.exception("模型调用或解析失败")
                return self._finish("model_error", "模型调用或输出解析失败。", step)

            #! 2.记录模型实际提出的请求:模型运行输入msg+tool
            self.memory.append(turn.to_message())
            #! 3.如果没有工具请求，表示模型结束本轮
            if not turn.tool_calls:
                return RunResult(status="completed", answer=turn.content, steps=step)

            #! 4.如果有工具请求，则调用工具并执行
            for call in turn.tool_calls:
                logger.info("tool=%s arguments=%s", call.name, call.arguments)
                observation = self.environment.step(call)
                self.memory.append({
                    "role": "tool", "name": call.name, "tool_call_id": call.id,
                    "content": json.dumps(observation, ensure_ascii=False),
                })
                print('memory',self.memory)
        return self._finish("step_limit", "已达到本轮步数上限，任务尚未完成。", self.max_steps)

    def _finish(self, status: str, answer: str, steps: int) -> RunResult:
        self.memory.append({"role": "assistant", "content": answer})
        return RunResult(status=status, answer=answer, steps=steps)
