"""用预设模型检查数据流；MCP 测试仍启动真实服务端子进程。"""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from existing import Environment, tool_list
from main import run_agent
from mcp_client import connect_tools
from skill import discover_skills, load_skill


class ScriptedModel:
    """只用于测试，不冒充真实 LLM。第二轮的输入才是主要断言对象。"""

    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.requests = []

    def generate(self, messages, tools=None):
        self.requests.append(deepcopy({"messages": messages, "tools": tools}))
        if len(self.requests) == 1:
            call = {"name": "multiply", "arguments": {"a": self.a, "b": self.b}}
            return "<tool_call>" + json.dumps(call) + "</tool_call>"
        return "测试模型已收到工具结果。"


class SkillTests(unittest.TestCase):
    def test_discover_select_and_disable_skill(self):
        metadata = discover_skills()
        self.assertEqual(metadata[0]["name"], "multiply-report")
        self.assertNotIn("body", metadata[0])
        for skill_name in ("multiply-report", "none"):
            with self.subTest(skill=skill_name):
                model = ScriptedModel(37, 12)
                result = run_agent(model, tool_list(), "计算 37×12", skill_name, False)
                prompt = model.requests[0]["messages"][0]["content"]
                self.assertEqual("当前任务使用 Skill" in prompt, skill_name != "none")
                self.assertEqual(result["trace"][0]["observation"]["current_res"]["value"], 444)

    def test_unknown_skill_and_path_escape_are_rejected(self):
        for name in ("not-present", "../ToolAgent", "/tmp"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_skill(name)

    def test_add_another_skill_without_changing_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            skill_dir = root / "check-result"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                '---\nname: check-result\ndescription: "检查结果---练习"\n---\n'
                '读取真实工具结果后再说明单位。\n', encoding="utf-8"
            )
            with patch("skill.SKILLS_DIR", root):
                self.assertEqual(discover_skills()[0]["name"], "check-result")
                self.assertIn("说明单位", load_skill("check-result"))

    def test_invalid_skill_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "sample"
            folder.mkdir()
            path = folder / "SKILL.md"
            for content in (
                "没有 frontmatter",
                "---\nname: sample\n",
                "---\nname: wrong-name\ndescription: 示例\n---\n正文",
                "---\nname: sample\ndescription: 示例\n---\n",
            ):
                with self.subTest(content=content), patch("skill.SKILLS_DIR", root):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        discover_skills()


class MCPTests(unittest.TestCase):
    def test_discovery_execution_error_and_recovery_across_processes(self):
        with connect_tools() as tools:
            environment = Environment(tools)
            schema = environment.schemas()[0]["function"]
            self.assertEqual(schema["name"], "multiply")
            self.assertEqual(set(schema["parameters"]["required"]), {"a", "b"})
            for arguments in ({"a": "37", "b": 12}, {"a": True, "b": 12}, {"a": 37}):
                with self.subTest(arguments=arguments):
                    result = environment.step({"name": "multiply", "arguments": arguments})
                    self.assertFalse(result["ok"])
                    self.assertEqual(result["error"], "tool_execution_failed")
            # 同一连接在错误后仍能处理后续请求，结果来自真实服务端。
            for a, b in ((37, 12), (19, 23), (-2.5, 4), (0, 9)):
                with self.subTest(a=a, b=b):
                    remote = environment.step({"name": "multiply", "arguments": {"a": a, "b": b}})
                    local = Environment(tool_list()).step({"name": "multiply", "arguments": {"a": a, "b": b}})
                    self.assertEqual(remote, local)
                    self.assertEqual(remote["current_res"]["value"], a * b)
            self.assertFalse(environment.step({"name": "missing", "arguments": {}})["ok"])

    def test_mcp_result_reaches_original_agent_next_model_request(self):
        model = ScriptedModel(19, 23)
        with connect_tools() as tools:
            result = run_agent(model, tools, "计算 19×23", verbose=False)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)
        first_request = model.requests[0]
        self.assertEqual(first_request["tools"][0]["function"]["name"], "multiply")
        tool_message = model.requests[1]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(json.loads(tool_message["content"])["current_res"]["value"], 437)
        self.assertEqual(tool_message["tool_call_id"], result["trace"][0]["call_id"])


if __name__ == "__main__":
    unittest.main()
