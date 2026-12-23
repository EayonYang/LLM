# 定义模型接口：给模型消息和工具说明，模型返回一次决策。


from typing import Protocol
from schemas import AssistantTurn

class ChatModel(Protocol):
    def generate(self,
                 messages: list[dict],
                 tools: list[dict]
                 ) -> AssistantTurn:
        ...
