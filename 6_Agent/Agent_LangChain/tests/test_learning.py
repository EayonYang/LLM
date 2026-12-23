"""离线流程测试：模型输出预设，乘法工具仍真实执行；不加载本地权重。"""

import json
import unittest
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from pydantic import PrivateAttr

from Model import (
    LocalQwenChat,
    parse_qwen_response,
    parse_react_response,
    to_qwen_messages,
    to_react_messages,
)
from Tools import execution_log, multiply
from Trace import verify_example
from config import EXAMPLES, FORMAT_EXAMPLES, SYSTEM_PROMPT
from main_graph import build_graph


class OfflineModel(BaseChatModel):
    """只用于测试框架流转；不能用这些预设输出证明真实 LLM 的能力。"""

    outputs: list
    _index: int = PrivateAttr(default=0)
    _seen: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "offline-test-only"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._seen.append(list(messages))
        output = self.outputs[self._index]
        self._index += 1
        if isinstance(output, Exception):
            raise output
        return ChatResult(generations=[ChatGeneration(message=output)])


def request(a=37, b=12, name="multiply"):
    return AIMessage(content="", tool_calls=[{
        "name": name,
        "args": {"a": a, "b": b},
        "id": uuid4().hex,
    }])


def initial(question="请用工具计算 37×12。"):
    return {
        "messages": [HumanMessage(content=question)],
        "model_rounds": 0,
        "tool_calls": 0,
        "node_visits": 0,
        "status": "running",
        "error": "",
    }


def chain(model, rounds=6, calls=6, checkpointer=None):
    return create_agent(
        model=model,
        tools=[multiply],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[
            ModelCallLimitMiddleware(run_limit=rounds, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=calls, exit_behavior="error"),
        ],
    )


class LearningTests(unittest.TestCase):
    def setUp(self):
        execution_log.clear()

    def test_entries_import_without_loading_weights(self):
        import main
        import main_graph
        model = LocalQwenChat(verbose=False)
        model.bind_tools([multiply])
        self.assertIsNone(model._model)
        self.assertTrue(callable(main.main))
        self.assertTrue(callable(main_graph.main))

    def test_adapter_preserves_tool_request_and_result(self):
        reply = parse_qwen_response(
            '<tool_call>{"name":"multiply","arguments":{"a":37,"b":12}}</tool_call>'
        )
        call = reply.tool_calls[0]
        observation = multiply.invoke({**call, "type": "tool_call"})
        messages = to_qwen_messages([
            SystemMessage(content="规则"),
            HumanMessage(content="37×12"),
            reply,
            observation,
        ])
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["arguments"], {"a":37,"b":12})
        self.assertEqual(messages[3]["tool_call_id"], call["id"])
        self.assertEqual(json.loads(messages[3]["content"])["current_res"]["value"], 444)

    def test_incomplete_model_output_is_not_an_answer(self):
        for text in ["", "<tool_call>{", '<tool_call>{"name":"multiply"}</tool_call>']:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_qwen_response(text)

    def test_text_protocol_preserves_framework_call_and_real_observation(self):
        action = parse_react_response('Action: multiply\nAction Input: {"a":37,"b":12}')
        call = action.tool_calls[0]
        observation = multiply.invoke({**call, "type":"tool_call"})
        original = [SystemMessage(content="规则"),HumanMessage(content="37×12"),action,observation]
        converted = to_react_messages(original, [], FORMAT_EXAMPLES)
        self.assertEqual(len(original), 4)
        self.assertEqual(len(converted), 4 + len(FORMAT_EXAMPLES))
        self.assertTrue(converted[-1]["content"].startswith("Observation: "))
        self.assertIn("444.0", converted[-1]["content"])
        self.assertEqual(converted[-2]["content"].splitlines()[0], "Action: multiply")
        self.assertEqual(len(execution_log), 1)

    def test_text_protocol_rejects_forged_or_mixed_output(self):
        action = 'Action: multiply\nAction Input: {"a":37,"b":12}'
        invalid = [action+'\nObservation: 444', action+'\nFinal Answer: 444', 'Final Answer:']
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_react_response(text)

    def test_direct_real_tool(self):
        self.assertEqual(multiply.invoke({"a":37,"b":12})["current_res"]["value"], 444)
        self.assertEqual(len(execution_log), 1)

    def test_both_flows_deliver_real_result_to_next_model(self):
        for framework in ["langchain", "langgraph"]:
            with self.subTest(framework=framework):
                execution_log.clear()
                model = OfflineModel(outputs=[request(), AIMessage(content="结果为444。")])
                agent = chain(model) if framework == "langchain" else build_graph(model, [multiply])
                result = agent.invoke(initial())
                verify_example(result["messages"], EXAMPLES[0])
                message = model._seen[1][-1]
                self.assertIsInstance(message, ToolMessage)
                self.assertEqual(json.loads(message.content)["current_res"]["value"], 444)

    def test_both_flows_support_two_dependent_actions(self):
        for framework in ["langchain", "langgraph"]:
            with self.subTest(framework=framework):
                execution_log.clear()
                model = OfflineModel(outputs=[request(), request(444,2), AIMessage(content="结果为888。")])
                agent = chain(model) if framework == "langchain" else build_graph(model, [multiply])
                result = agent.invoke(initial(EXAMPLES[1]["question"]))
                verify_example(result["messages"], EXAMPLES[1])
                self.assertEqual(len(model._seen), 3)
                if framework == "langgraph":
                    self.assertEqual(result["node_visits"], 5)

    def test_bad_arguments_return_error_without_entering_function(self):
        for args in [{"a":"37","b":12}, {"a":37,"b":12,"extra":1}, {"a":float("nan"),"b":12}]:
            with self.subTest(args=args):
                call = {"name":"multiply","args":args,"id":uuid4().hex,"type":"tool_call"}
                result = multiply.invoke(call)
                self.assertEqual(result.status, "error")
                self.assertEqual(json.loads(result.content)["error"], "invalid_arguments")
        self.assertEqual(execution_log, [])

    def test_both_flows_return_execution_failure_to_model(self):
        for framework in ["langchain", "langgraph"]:
            with self.subTest(framework=framework):
                execution_log.clear()
                model = OfflineModel(outputs=[request(1e308,2), AIMessage(content="计算溢出。")])
                agent = chain(model) if framework == "langchain" else build_graph(model, [multiply])
                agent.invoke(initial())
                message = model._seen[1][-1]
                self.assertEqual(message.status, "error")
                self.assertEqual(json.loads(message.content)["error"], "tool_execution_failed")
                self.assertFalse(execution_log[0]["ok"])

    def test_unknown_tool_does_not_execute_multiply(self):
        for framework in ["langchain", "langgraph"]:
            with self.subTest(framework=framework):
                model = OfflineModel(outputs=[request(name="unknown"), AIMessage(content="工具不存在。")])
                agent = chain(model) if framework == "langchain" else build_graph(model, [multiply])
                agent.invoke(initial())
                self.assertEqual(model._seen[1][-1].status, "error")
        self.assertEqual(execution_log, [])

    def test_langchain_model_and_tool_budgets(self):
        model = OfflineModel(outputs=[request(), request()])
        with self.assertRaisesRegex(Exception, "Model call limit"):
            chain(model, rounds=1).invoke(initial())
        self.assertEqual(len(execution_log), 1)
        execution_log.clear()
        with self.assertRaisesRegex(Exception, "Tool call limit"):
            chain(OfflineModel(outputs=[request()]), calls=0).invoke(initial())
        self.assertEqual(execution_log, [])

    def test_graph_model_and_tool_budgets(self):
        graph = build_graph(OfflineModel(outputs=[request()]), [multiply], max_model_rounds=1)
        result = graph.invoke(initial())
        self.assertEqual(result["status"], "model_limit")
        self.assertEqual(result["model_rounds"], 1)
        execution_log.clear()
        graph = build_graph(OfflineModel(outputs=[request()]), [multiply], max_tool_calls=0)
        result = graph.invoke(initial())
        self.assertEqual(result["status"], "tool_limit")
        self.assertEqual(result["messages"][-1].status, "error")
        self.assertEqual(execution_log, [])

    def test_graph_runtime_limit_is_separate(self):
        graph = build_graph(OfflineModel(outputs=[request()]), [multiply])
        with self.assertRaises(GraphRecursionError):
            graph.invoke(initial(), config={"recursion_limit":1})

    def test_graph_model_exception_is_reported(self):
        graph = build_graph(OfflineModel(outputs=[RuntimeError("模型不可用")]), [multiply])
        result = graph.invoke(initial())
        self.assertEqual(result["status"], "model_error")
        self.assertIn("模型不可用", result["error"])
        self.assertEqual(result["model_rounds"], 1)

    def test_pause_before_tool_and_resume_without_repeating_model(self):
        model = OfflineModel(outputs=[request(), AIMessage(content="结果为444。")])
        graph = build_graph(model, [multiply], checkpointer=InMemorySaver(), pause_before_tools=True)
        config = {"configurable":{"thread_id":"pause-test"}}
        graph.invoke(initial(), config=config)
        self.assertEqual(graph.get_state(config).next, ("tools",))
        self.assertEqual(execution_log, [])
        result = graph.invoke(None, config=config)
        verify_example(result["messages"], EXAMPLES[0])
        self.assertEqual(len(model._seen), 2)

    def test_checkpoint_keeps_thread_history_only_in_this_saver(self):
        saver = InMemorySaver()
        model = OfflineModel(outputs=[AIMessage(content="你好"),AIMessage(content="继续")])
        graph = build_graph(model, [multiply], checkpointer=saver)
        config = {"configurable":{"thread_id":"same-thread"}}
        graph.invoke(initial("你好"), config=config)
        result = graph.invoke(initial("继续"), config=config)
        self.assertEqual(len(result["messages"]), 4)
        other = build_graph(OfflineModel(outputs=[]), [multiply], checkpointer=InMemorySaver())
        self.assertEqual(other.get_state(config).values, {})


if __name__ == "__main__":
    unittest.main()
