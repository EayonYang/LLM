import argparse
import logging
import config
from agent import Agent
from environments import LocalEnvironment
from memory import ConversationMemory
from prompt import SYSTEM_PROMPT
from tools import build_tools

# 只负责组装对象和处理命令行参数

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--backend", choices=["mock", "local"], default="mock")
#     parser.add_argument("--rag", action="store_true")
#     parser.add_argument("--question", default="请调用 multiply 计算 37 乘以 12。")
#     args = parser.parse_args()
#     logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

#     retriever = None
#     if args.rag:
#         from model.embedding import QwenEmbedding
#         from retriever import NoteRetriever
#         embedding = QwenEmbedding(config.EMBEDDING_MODEL_PATH, config.DEVICE)
#         retriever = NoteRetriever(embedding, config.NOTES_DIR)

#     if args.backend == "mock":
#         from model.mock import MockModel
#         from schemas import AssistantTurn, ToolCall
#         model = MockModel([
#             AssistantTurn(tool_calls=[
#                 ToolCall(name="multiply", arguments={"a": 37, "b": 12})
#             ]),
#             AssistantTurn(content="37 × 12 = 444。"),
#         ])
#     else:
#         from model.local_chat import LocalChatModel
#         model = LocalChatModel(config.CHAT_MODEL_PATH, config.DEVICE)

#     # agent组装需要模型，工具和上下文
#     agent = Agent(
#         model, LocalEnvironment(build_tools(retriever)),
#         ConversationMemory(SYSTEM_PROMPT), config.MAX_STEPS,
#     )
#     print(agent.run(args.question).model_dump_json(indent=2))


# if __name__ == "__main__":
#     main()

from models.mockmodel import MockModel
from schemas import AssistantTurn, ToolCall
model = MockModel([
            AssistantTurn(tool_calls=[
                ToolCall(name="multiply", arguments={"a": 37, "b": 12})
            ]),
            AssistantTurn(content="37 × 12 = 444。"),
        ])
retriever = None
agent = Agent(
        model,
        LocalEnvironment(build_tools(retriever)),
        ConversationMemory(SYSTEM_PROMPT), config.MAX_STEPS,
    )
result = agent.run("请调用 multiply 计算 37 乘以 12。")
print(result.model_dump_json(indent=2))
