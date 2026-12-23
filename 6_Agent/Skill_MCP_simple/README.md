# 最简单的远程 MCP Agent

先读 `main.py`，再读 `Model.py`。两个 Python 文件放在同一目录，可以直接看到完整流程。

- [main.py](main.py)：消息列表、远程 MCP 连接、工具发现、Agent 循环。
- [Model.py](Model.py)：调用已有缓存的本地 Qwen 模型，返回原始文字。

## 运行

本机已经准备好 `.venv`：

```bash
cd 6_Agent/Skill_MCP_simple
.venv/bin/python main.py
```

本机环境复用了原 `llm` 环境的模型库，MCP SDK 安装在新目录的 `.venv` 中。

模型继续使用已有缓存的 `Qwen/Qwen2.5-0.5B-Instruct`。MCP 连接使用网络，抓取在第三方服务器上执行。

已使用本目录的 `.venv` 实跑：发现 `web_access_fetch`，第一轮模型申请抓取，目标返回 HTTP 200，第二轮模型读取结果并生成中文回答。共 2 次模型调用、1 次真实远程工具调用。

在其他环境安装依赖：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

还需要提前准备模型缓存；`local_files_only=True` 表示本程序不下载权重。

## 跟着一次调用读代码

```text
Client(MCP_URL)                  连接远程服务器
    ↓
client.list_tools()              获取工具名称、用途、参数 Schema
    ↓
model.generate(messages, tools)  模型生成工具请求文字
    ↓
json.loads(block)               解析工具名称与参数
    ↓
client.call_tool(name, args)     远程服务器真正执行抓取
    ↓
messages.append(role="tool")    保存真实工具结果
    ↓
model.generate(...)             模型读取结果并生成回答
```

其中两个 URL 的含义不同：

| 变量 | 含义 |
| --- | --- |
| `MCP_URL` | 提供工具的远程 MCP 服务地址 |
| `FILE_URL` | 交给工具读取的公开文件地址 |

`tools` 是给模型看的说明；`client` 才负责发送真实调用。模型生成的 `<tool_call>` 由 Python 解析，再转为 MCP 请求。

消息列表同时充当本次会话的记忆。`tool_call_id` 将模型请求与工具结果配对。最多运行 4 轮，每轮调用一次模型。

默认使用 String 的 `web_access_fetch` 工具读取公开 README。先修改顶部的 `FILE_URL` 尝试另一个公开文本文件；更换服务时，需要同时核对它的工具名和参数。[服务方文档](https://docs.usestring.ai/mcp/remote)、[MCP SDK 客户端文档](https://py.sdk.modelcontextprotocol.io/client/)

这里仅展示远程 MCP Agent 的基本流程：不加载 Skill，不写文件，不做认证、自动重试或格式修复。MCP 错误标志会随结果回填，连接或解析异常则直接显示 Python 错误，便于定位。本例没有借用旧目录的 Agent 或适配器代码。

默认服务的匿名抓取受每日额度限制，需要正常的网络连接。正文完整回填模型，终端仅展示工具结果的前 300 个字符。
