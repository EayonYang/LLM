# 实现会话记忆，不断的append字典

from copy import deepcopy # 深拷贝，是为了避免调用方意外修改已保存的历史


class ConversationMemory:
    def __init__(self, system_prompt: str):
        self.messages = [
            {"role": "system", "content": system_prompt}
        ]

    def append(self, message: dict):
        self.messages.append(deepcopy(message))

    def snapshot(self) -> list[dict]:
        return deepcopy(self.messages)
