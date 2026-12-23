"""LangGraph 入口：显式展示状态、节点、条件边、回边和结束。"""

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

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
    PAUSE_BEFORE_TOOLS,
    SYSTEM_PROMPT,
)


class AgentState(TypedDict):
    # TypedDict 描述字典字段，不是 Pydantic 参数校验器。
    # add_messages 合并新消息；节点只返回新增消息，不必重复返回全部历史。
    messages: Annotated[list[AnyMessage], add_messages]
    model_rounds: int
    tool_calls: int
    node_visits: int
    status: str
    error: str


class GraphNodes:
    """只保存节点需要的依赖；各方法直接对应图上的一个工作单元或路由。"""

    def __init__(self, model, tools, max_model_rounds, max_tool_calls):
        if max_model_rounds < 1 or max_tool_calls < 0:
            raise ValueError("模型预算至少为 1，工具预算不能为负数")
        self.model = model.bind_tools(tools)
        # ToolNode 接管注册、按名分派、执行和 ToolMessage 配对。
        self.tool_node = ToolNode(tools, handle_tool_errors=True)
        self.max_model_rounds = max_model_rounds
        self.max_tool_calls = max_tool_calls

    def call_model(self, state):
        visits = state["node_visits"] + 1
        if state["model_rounds"] >= self.max_model_rounds:
            return {"status": "model_limit", "node_visits": visits}

        print("[模型节点] 已调用", state["model_rounds"], "轮；历史", len(state["messages"]), "条")
        # 系统提示每次调用时提供，不重复追加进会话状态。
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        try:
            reply = self.model.invoke(messages)
        except Exception as exc:
            return {
                "status": "model_error",
                "error": str(exc),
                "model_rounds": state["model_rounds"] + 1,
                "node_visits": visits,
            }
        status = "running" if reply.tool_calls else "completed"
        return {
            "messages": [reply],
            "model_rounds": state["model_rounds"] + 1,
            "node_visits": visits,
            "status": status,
        }

    def run_tools(self, state):
        calls = state["messages"][-1].tool_calls
        visits = state["node_visits"] + 1
        if state["tool_calls"] + len(calls) > self.max_tool_calls:
            # 整批超预算就不执行，并给每个请求补上对应错误消息。
            replies = []
            for call in calls:
                replies.append(ToolMessage(
                    content=json.dumps({"ok": False, "error": "tool_budget_exceeded"}),
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                ))
            return {"messages": replies, "status": "tool_limit", "node_visits": visits}

        result = self.tool_node.invoke({"messages": state["messages"]})
        count = state["tool_calls"] + len(calls)
        print("[工具节点] 追加", len(result["messages"]), "条 ToolMessage；累计尝试", count, "次")
        return {
            "messages": result["messages"],
            "tool_calls": count,
            "node_visits": visits,
            "status": "running",
        }

    def after_model(self, state):
        # 模型正常给答案，或模型错误/预算耗尽，都转向结束。
        if state["status"] != "running":
            return "end"
        return "tools"

    def after_tools(self, state):
        if state["status"] == "tool_limit":
            return "end"
        return "model"


def build_graph(
    model,
    tools,
    max_model_rounds=MAX_MODEL_ROUNDS,
    max_tool_calls=MAX_TOOL_CALLS,
    checkpointer=None,
    pause_before_tools=False,
):
    nodes = GraphNodes(model, tools, max_model_rounds, max_tool_calls)
    builder = StateGraph(AgentState)
    builder.add_node("model", nodes.call_model)
    builder.add_node("tools", nodes.run_tools)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", nodes.after_model, {"tools": "tools", "end": END})
    builder.add_conditional_edges("tools", nodes.after_tools, {"model": "model", "end": END})

    # 静态断点用于本练习的暂停/恢复演示；恢复需要同一个 checkpointer。
    if pause_before_tools and checkpointer is None:
        raise ValueError("暂停演示需要 checkpointer")
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["tools"] if pause_before_tools else None,
    )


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
    checkpointer = InMemorySaver()
    graph = build_graph(
        model,
        tools,
        checkpointer=checkpointer,
        pause_before_tools=PAUSE_BEFORE_TOOLS,
    )

    failures = 0
    for index, example in enumerate(EXAMPLES, 1):
        print("\n===== LangGraph：", example["name"], "=====")
        print("用户：", example["question"])
        execution_log.clear()
        run_config = {
            "configurable": {"thread_id": "langgraph-" + str(index)},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }
        initial_state = {
            "messages": [HumanMessage(content=example["question"])],
            "model_rounds": 0,
            "tool_calls": 0,
            "node_visits": 0,
            "status": "running",
            "error": "",
        }
        try:
            result = graph.invoke(initial_state, config=run_config)
            # 开启断点时，入口自动恢复，以便演示完整执行；这里不等待人工输入。
            while graph.get_state(run_config).next:
                print("[调试暂停] 下一节点：", graph.get_state(run_config).next)
                print("[演示恢复] 保留现有状态，用同一 thread_id 继续。")
                result = graph.invoke(None, config=run_config)

            show_messages(result["messages"])
            print("状态：", result["status"], "；错误：", result["error"])
            print("模型轮数：", result["model_rounds"])
            print("工具尝试次数：", result["tool_calls"])
            print("节点访问次数：", result["node_visits"])
            assert result["status"] == "completed", "图未正常完成任务"
            verify_example(result["messages"], example)
            print("最终回答：", result["messages"][-1].content)
        except Exception as exc:
            failures += 1
            print("[运行失败]", type(exc).__name__, ":", str(exc))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
