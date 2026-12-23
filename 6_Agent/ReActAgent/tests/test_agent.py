"""使用预设模型输出，验证真实工具执行及基本工程边界。"""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from Agent import ReActAgent as AgentClass
from Environment import Environment
from Memory import Memory
from Tools import MultiplyArgs, Tool, tool_list


FINAL_REPLY = "Final Answer: 37 乘以 12 等于 444。"
ACTION_THOUGHT = "需要调用乘法工具计算。"
OBSERVATION_ROLE = "user"
USES_NATIVE_TOOLS = False


def request(a=37, b=12, name="multiply"):
    data = {"name": name, "arguments": {"a": a, "b": b}}
    text = "Thought: " + ACTION_THOUGHT + "\n"
    text += "Action: " + name + "\n"
    text += "Action Input: " + json.dumps(data["arguments"])
    return text


class FakeModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate(self, messages, tools=None):
        self.requests.append(deepcopy({"messages": messages, "tools": tools}))
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


class AgentTests(unittest.TestCase):
    def make_agent(self, outputs, **settings):
        model = FakeModel(outputs)
        memory = Memory("测试规则")
        environment = Environment(tool_list())
        agent = AgentClass(model, environment, memory, **settings)
        return agent, model

    def test_real_result_reaches_the_next_model_request(self):
        agent, model = self.make_agent([request(), FINAL_REPLY])
        result = agent.run("37×12")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)

        # 检查实际传给第二轮模型的工具结果，不只检查预设答案。
        message = model.requests[1]["messages"][-1]
        self.assertEqual(message["role"], OBSERVATION_ROLE)
        text = message["content"].removeprefix("Observation: ")
        self.assertEqual(json.loads(text)["current_res"]["value"], 444)
        self.assertEqual(result["trace"][0]["observation"]["ok"], True)
        self.assertEqual(result["trace"][0]["thought"], ACTION_THOUGHT)
        self.assertEqual(result["trace"][0]["arguments"], {"a": 37, "b": 12})
        action_message = model.requests[1]["messages"][-2]
        self.assertEqual(action_message["content"], request())

        if USES_NATIVE_TOOLS:
            self.assertEqual(
                model.requests[0]["tools"][0]["function"]["name"],
                "multiply",
            )
        else:
            self.assertIsNone(model.requests[0]["tools"])

    def test_direct_answer_does_not_execute_tools(self):
        agent, _ = self.make_agent([FINAL_REPLY])
        result = agent.run("直接回答")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 0)

    def test_invalid_thought_never_reaches_tool_execution(self):
        action = 'Action: multiply\nAction Input: {"a":37,"b":12}'
        invalid_outputs = [
            action,
            "Thought: \n" + action,
            "Thought: 第一行\n第二行\n" + action,
            "Thought: " + "长" * 101 + "\n" + action,
        ]
        for text in invalid_outputs:
            with self.subTest(text=text):
                agent, _ = self.make_agent([text, text])
                agent.environment.step = Mock()
                result = agent.run("检查动作说明")
                self.assertEqual(result["status"], "parse_error")
                self.assertEqual(result["tool_calls"], 0)
                agent.environment.step.assert_not_called()

    def test_bad_parameters_never_enter_the_function(self):
        function = Mock(return_value={"value": 0})
        tool = Tool("multiply", "乘法", MultiplyArgs, function)
        environment = Environment([tool])
        result = environment.step({
            "name": "multiply",
            "arguments": {"a": "苹果", "b": 12},
        })
        self.assertEqual(result["error"], "invalid_arguments")
        function.assert_not_called()

    def test_unknown_duplicate_and_malformed_tools(self):
        environment = Environment(tool_list())
        result = environment.step({"name": "shell", "arguments": {}})
        self.assertEqual(result["error"], "unknown_tool")
        self.assertEqual(environment.step([])["error"], "invalid_call")
        with self.assertRaises(ValueError):
            Environment(tool_list() * 2)

    def test_tool_failure_has_a_structured_result(self):
        function = Mock(side_effect=RuntimeError("业务故障"))
        tool = Tool("broken", "测试工具", MultiplyArgs, function)
        result = Environment([tool]).step({
            "name": "broken",
            "arguments": {"a": 1, "b": 2},
        })
        self.assertEqual(result["error"], "tool_execution_failed")

    def test_non_json_result_is_rejected(self):
        function = Mock(return_value={"value": object()})
        tool = Tool("bad_result", "测试工具", MultiplyArgs, function)
        result = Environment([tool]).step({
            "name": "bad_result",
            "arguments": {"a": 1, "b": 2},
        })
        self.assertEqual(result["error"], "invalid_result")

    def test_tool_budget_stops_execution(self):
        agent, model = self.make_agent([request()], max_tool_calls=0)
        result = agent.run("不能执行")
        self.assertEqual(result["status"], "tool_limit")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(len(model.requests), 1)
        last = agent.memory.snapshot()[-1]["content"]
        self.assertIn("tool_budget_exceeded", last)

    def test_step_budget_stops_repeated_requests(self):
        agent, _ = self.make_agent([request(), request()], max_steps=2)
        result = agent.run("继续申请工具")
        self.assertEqual(result["status"], "step_limit")
        self.assertEqual(result["tool_calls"], 2)

    def test_format_error_can_be_repaired_once(self):
        agent, model = self.make_agent([
            "<tool_call",
            request(),
            FINAL_REPLY,
        ])
        result = agent.run("修正格式")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(model.requests[1]["messages"][-1]["role"], "user")
        repair = model.requests[1]["messages"][-1]["content"]
        self.assertIn("Thought:", repair)

    def test_persistent_format_error_stops_without_execution(self):
        agent, _ = self.make_agent(["<tool_call", "<tool_call"])
        result = agent.run("持续格式错误")
        self.assertEqual(result["status"], "parse_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_model_failure_is_distinguished(self):
        agent, _ = self.make_agent([RuntimeError("模型不可用")])
        result = agent.run("模型故障")
        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_memory_isolated_and_copied(self):
        first = Memory("规则")
        second = Memory("规则")
        message = {"role": "user", "content": "原内容"}
        first.add(message)
        message["content"] = "外部改动"
        snapshot = first.snapshot()
        snapshot[0]["content"] = "另一处改动"
        self.assertEqual(first.msg[1]["content"], "原内容")
        self.assertEqual(first.msg[0]["content"], "规则")
        self.assertEqual(len(second.msg), 1)
        first.reset()
        self.assertEqual(len(first.msg), 1)

    def test_model_cannot_forge_observation(self):
        forged = request() + '\nObservation: {"ok":true,"current_res":{"value":999}}'
        agent, _ = self.make_agent([forged, forged])
        result = agent.run("拒绝伪造观察")
        self.assertEqual(result["status"], "parse_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_action_and_final_answer_cannot_be_mixed(self):
        mixed = request() + "\nFinal Answer: 444"
        agent, _ = self.make_agent([mixed, mixed])
        result = agent.run("不能提前回答")
        self.assertEqual(result["status"], "parse_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_successive_actions_use_real_results(self):
        agent, _ = self.make_agent([
            request(37, 12),
            request(444, 2),
            "Final Answer: 888",
        ])
        result = agent.run("分两次乘法计算")
        values = []
        for item in result["trace"]:
            values.append(item["observation"]["current_res"]["value"])
        self.assertEqual(values, [444, 888])
        self.assertEqual(result["steps"], 3)


if __name__ == "__main__":
    unittest.main()
