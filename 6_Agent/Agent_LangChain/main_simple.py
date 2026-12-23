"""LangChain 入口：直接看到模型 → 工具 → create_agent → invoke。"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from Model import LocalQwenChat
from Tools import execution_log, multiply
from Trace import show_messages, verify_example
from config import (
    DEVICE,
    EXAMPLES,
    FORMAT_EXAMPLES,
    GRAPH_RECURSION_LIMIT,
    MAX_CONTEXT_TOKENS,
    MAX_MODEL_ROUNDS,
    MAX_NEW_TOKENS,
    MAX_TOOL_CALLS,
    MODEL_PATH,
    MODEL_PROTOCOL,
    SYSTEM_PROMPT,
)


# HumanMessage →AIMessage(工具请求) →ToolMessage(工具结果) →AIMessage(答案)
def main():
    model = LocalQwenChat(
        model_path=MODEL_PATH,
        protocol=MODEL_PROTOCOL,
        format_examples=FORMAT_EXAMPLES,
        device=DEVICE,
        max_new_tokens=MAX_NEW_TOKENS,
        max_context_tokens=MAX_CONTEXT_TOKENS,
    )
    tools = [multiply]

    # 内存 checkpointer 保留同一 thread 的状态；退出进程后会丢失。
    checkpointer = InMemorySaver()
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[
            # 超预算抛出明确错误；不会把限制消息伪装成成功答案。
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_ROUNDS, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="error"),
        ],
    )

    # failures = 0
    run_config = {
            "configurable": {"thread_id": "langchain"},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }
    result = agent.invoke(
        {'messages':HumanMessage(content="先用工具计算37×12，等工具返回后，再将结果乘以2")},
        config=run_config
    )
    print(result)

    # for index, example in enumerate(EXAMPLES, 1):
    #     print("\n===== LangChain：", example["name"], "=====")
    #     print("用户：", example["question"])
    #     execution_log.clear()
    #     before = model.model_calls
    #     run_config = {
    #         "configurable": {"thread_id": "langchain-" + str(index)},
    #         "recursion_limit": GRAPH_RECURSION_LIMIT,
    #     }
    #     try:
    #         # create_agent 内部完成：模型 → 工具 → 追加 ToolMessage → 模型。
    #         result = agent.invoke(
    #             {"messages": [HumanMessage(content=example["question"])]},
    #             config=run_config,
    #         )
    #         show_messages(result["messages"])
    #         verify_example(result["messages"], example)
    #         print("模型轮数：", model.model_calls - before)
    #         print("真实函数执行次数：", len(execution_log))
    #         print("最终回答：", result["messages"][-1].content)
    #     except Exception as exc:
    #         failures += 1
    #         print("[运行失败]", type(exc).__name__, ":", str(exc))
    # if failures:
    #     raise SystemExit(1)


if __name__ == "__main__":
    main()
