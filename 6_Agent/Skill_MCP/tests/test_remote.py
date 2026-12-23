"""不访问公网：验证第三方结果兼容、失败处理、原 Agent 回填和文件落盘。"""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from existing import Environment
from remote_mcp import RemoteMCPTool, document_text, save_document, unpack_result, run_remote_agent


def mcp_result(data=None, text=None, error=False):
    content = [SimpleNamespace(type="text", text=text)] if text is not None else []
    return SimpleNamespace(is_error=error, structured_content=data, content=content)


class RemoteTests(unittest.TestCase):
    def test_structured_and_text_results(self):
        data = {"statusCode": 200, "body": "# 文件标题\n正文"}
        self.assertEqual(unpack_result(mcp_result(data)), data)
        self.assertEqual(unpack_result(mcp_result(text="纯文本")), {"text": "纯文本"})
        with self.assertRaises(ValueError):
            unpack_result(mcp_result())

    def test_mcp_errors_and_http_errors_are_separate_failures(self):
        with self.assertRaisesRegex(RuntimeError, "拒绝访问"):
            unpack_result(mcp_result(text="拒绝访问", error=True))
        for status in (404, 429, 500):
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                document_text({"statusCode": status, "body": "错误页面"})

    def test_save_body_and_receipt_without_http_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "document.md"
            path, receipt = save_document(
                {"statusCode": 200, "body": "# 文档\n中文正文\n"}, output,
                "https://service.example/mcp", "fetch", {"url": "https://example.com/file.md"},
            )
            self.assertEqual(path.read_text(encoding="utf-8"), "# 文档\n中文正文\n")
            record = json.loads(receipt.read_text())
            self.assertEqual(record["http_status"], 200)
            self.assertEqual(record["execution_mode"], "direct")
            self.assertNotIn("Authorization", record)

    def test_http_failure_does_not_write_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failed.md"
            with self.assertRaises(RuntimeError):
                save_document({"statusCode": 404, "body": "not found"}, output, "server", "fetch", {})
            self.assertFalse(output.exists())

    def test_original_agent_receives_remote_result(self):
        definition = SimpleNamespace(name="fetch", description="读取公开文本", input_schema={"type": "object"})
        portal = Mock()
        portal.call.return_value = mcp_result(text="# 远程文档\n真实数据")
        tool = RemoteMCPTool(definition, Mock(), portal)
        requests = []

        class ScriptedModel:
            def generate(self, messages, tools=None):
                requests.append(deepcopy(messages))
                if len(requests) == 1:
                    return '<tool_call>{"name":"fetch","arguments":{"url":"https://example.com/file.md"}}</tool_call>'
                return "已读取远程文档。"

        result = run_remote_agent(ScriptedModel(), [tool], "读取文件", verbose=False)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(json.loads(requests[1][-1]["content"])["current_res"]["text"], "# 远程文档\n真实数据")
        portal.call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
