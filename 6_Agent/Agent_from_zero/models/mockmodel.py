

from schemas import AssistantTurn

# 用于验证实际工具是否执行、结果是否回填、循环是否结束。


class MockModel:
    def __init__(self, turns: list[AssistantTurn]):
        self.turns = iter(turns)

    def generate(self, messages, tools):
        try:
            return next(self.turns)
        except StopIteration as exc:
            raise ValueError("MockModel 的预设响应已用完") from exc
