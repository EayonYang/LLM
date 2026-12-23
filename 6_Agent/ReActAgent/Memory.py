"""保留原来的 msg 和 add，用构造参数接收业务提示词。"""

from copy import deepcopy


class Memory:
    def __init__(self, system_prompt):
        # 不再把某个业务的提示词写死在 Memory 文件中。
        self.system_prompt = system_prompt
        self.msg = [
            {"role": "system", "content": system_prompt},
        ]

    def add(self, msg):
        if not isinstance(msg, dict):
            raise ValueError("消息必须是字典")

        role = msg.get("role")
        if role not in ("user", "assistant", "tool"):
            raise ValueError("消息角色必须是 user、assistant 或 tool")

        if not isinstance(msg.get("content"), str):
            raise ValueError("消息 content 必须是字符串")

        # 外部修改原字典时，不影响已经写入的历史。
        self.msg.append(deepcopy(msg))

    def snapshot(self):
        # 给模型一个副本，保留你熟悉的消息列表形式。
        return deepcopy(self.msg)

    def reset(self):
        # 新会话保留规则，清掉上一会话的具体消息。
        self.msg = [
            {"role": "system", "content": self.system_prompt},
        ]
