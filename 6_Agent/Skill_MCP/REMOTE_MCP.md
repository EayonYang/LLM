# 调用别人托管的 MCP Server：读取公开文件

这个例子让你的程序直接连接第三方 HTTP MCP Server，由对方读取公开 URL，再将正文传回来保存为本地文件。客户端是新加的 [remote_mcp.py](remote_mcp.py)，原 Agent、模型、Environment、Skill 和本地乘法示例均保持原样。

## 1. 先分清两个 URL

| 参数 | 示例 | 作用 |
| --- | --- | --- |
| `--server` | `https://mcp.usestring.ai` | 别人托管的 MCP 服务地址，客户端连接它 |
| `--url` | `https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/main/README.md` | 要读取的公开文件地址，作为工具参数发送给服务端 |

默认连接 String 的远程 MCP 服务，使用其 `web_access_fetch` 工具。服务方公开说明该服务采用 Streamable HTTP，无 Key 的公开抓取受每日额度限制。服务、额度与工具名可能变化，因此客户端每次连接都会发现工具，而不会假装固定工具始终可用。[服务方文档](https://docs.usestring.ai/mcp/remote)

这里读取的是 UTF-8 文本内容，如 `.md`、`.txt` 和网页，不是 ZIP、图片或 PDF 的二进制下载器。第三方服务器读取的是它能访问的 URL，不能凭你电脑的文件路径读取你本地的私有文件。

## 2. 直接运行

使用之前已经准备好的虚拟环境，无需新装依赖：

```bash
cd 6_Agent/Skill_MCP
```

先查看服务端实际提供了哪些工具及参数：

```bash
.venv/bin/python remote_mcp.py --list-tools
```

这一步不加载模型、不读取目标文件、不保存文件。默认匿名连接时，实际发现了 `web_access_fetch`、`web_access_search` 和 `web_access_product_help`；服务方可能调整列表，以你的本次结果为准。

直接读取默认公开 README 并保存：

```bash
.venv/bin/python remote_mcp.py
```

输出文件：

```text
downloads/README.remote.md                 服务端返回的文件正文
downloads/README.remote.md.receipt.json    本次请求、时间、状态及正文摘要值
```

把文件 URL 换成你要读的公开地址：

```bash
.venv/bin/python remote_mcp.py \
  --url "https://example.com" \
  --format markdown \
  --output downloads/example.md
```

`raw` 请求服务端返回目标正文；`markdown` 请求服务端将网页转换为 Markdown。保存时取返回结果中的 `body`，不会把 HTTP 状态和响应头混进正文。

指定输出路径后，再次运行会替换该路径下的示例输出及对应调用记录。若要保留多次结果，请使用不同的 `--output`。

## 3. 接回原来的 Agent

```bash
.venv/bin/python remote_mcp.py --agent --output downloads/README.agent.md
```

这个入口复用原来的 `ToolAgent`、`Model`、`Memory`、`Environment`。本地 Qwen 根据发现的工具说明生成 `<tool_call>`，由原 Agent 解析并执行，然后再次读取工具结果并回答。

它使用文件读取任务的提示词，不加载乘法专用 Skill。为了让流程清楚，模型只看到 `--tool` 选中的那一个工具。

程序还检查 Agent 是否真正按指定参数调用了工具：仅有 `completed` 或一段“我已经读过”的模型回答不足以保存文件。保存的正文来自工具观察，不是模型重新编写的内容。

```mermaid
sequenceDiagram
    participant Model as 本机 Qwen（仅 --agent）
    participant Host as 本机 Agent / 客户端
    participant MCP as 第三方 MCP Server
    participant URL as 公开文件网站
    Host->>MCP: HTTPS 连接并发现工具
    MCP-->>Host: 工具名称、用途和参数 Schema
    opt 使用 --agent
        Host->>Model: 用户任务 + 选中工具的说明
        Model-->>Host: 工具调用请求
    end
    Host->>MCP: call_tool(name, arguments)
    MCP->>URL: 读取公开文件
    URL-->>MCP: 文件正文
    MCP-->>Host: MCP 工具结果
    Host->>Host: 检查状态并保存正文
```

## 4. 对照旧 stdio 示例读代码

| 部分 | 之前的 mcp_client.py | 新的 remote_mcp.py |
| --- | --- | --- |
| 工具提供方 | 你的 `mcp_server.py` 子进程 | 别人运行的 HTTPS 服务 |
| 连接参数 | `StdioServerParameters(command, args)` | 服务端 URL 与 HTTP 客户端 |
| 传输 | 子进程 stdin / stdout | Streamable HTTP |
| 工具发现 | `client.list_tools()` | 同样调用 |
| 工具执行 | `client.call_tool(...)` | 同样调用 |
| 与原 Environment 的衔接 | `MCPTool` | 继承它的 `RemoteMCPTool` |
| 本地启动服务端 | 需要，由 SDK 自动启动 | 不需要 |

新增代码中，最关键的连接逻辑是：

```python
transport = streamable_http_client(server_url, http_client=http_client)
client = Client(transport, read_timeout_seconds=timeout)
```

后面仍然是：

```python
definitions = portal.call(client.list_tools)
result = self.portal.call(self.client.call_tool, self.name, arguments)
```

`portal` 仍然用于把异步客户端接给同步 Agent。HTTP 客户端和 MCP 连接分别进入受管理的上下文，退出时关闭；代码不启动本地服务端。

额外写 `RemoteMCPTool` 是因为第三方工具经常只有 `TextContent`，而之前的乘法适配器要求 `structured_content` 是字典。新适配器保留结构化字典，或把文本整理成 `{"text": ...}`，因此原 Environment 仍能序列化结果并回填模型。

需要分别检查两层成功状态：

1. MCP 工具结果的 `is_error`：工具调用是否失败。
2. 抓取结果的 `statusCode`：目标文件网站是否返回成功状态。

即使 MCP 返回成功，也可能拿到目标网站的 404 页面。程序会拒绝把这类结果当成文件保存。

## 5. 换成另一家服务

先用它公布的 MCP 端点发现工具：

```bash
.venv/bin/python remote_mcp.py \
  --server "https://gitmcp.io/modelcontextprotocol/python-sdk" \
  --list-tools
```

上面的 GitMCP 是另一家提供公开仓库文档读取能力的远程服务。本次连接成功，发现了 `fetch_python_sdk_documentation`、文档搜索、代码搜索和 URL 内容读取等工具。先按它的使用说明读取该仓库文档：

```bash
.venv/bin/python remote_mcp.py \
  --server "https://gitmcp.io/modelcontextprotocol/python-sdk" \
  --tool fetch_python_sdk_documentation \
  --arguments '{}' \
  --output downloads/gitmcp-docs.md
```

这条调用的工具名和参数与 String 不同，正是为什么要先发现工具。MCP 统一发现、调用和结果传输，不会把每家服务的业务工具名和参数统一成同一个函数。[GitMCP 项目说明](https://github.com/idosal/git-mcp)

`--arguments` 指定后会覆盖 `--url` 和 `--format`。本例的保存函数识别 `body`、`text`、`result` 三种文本字段；如果另一家服务返回不同结构，请对照其结果调整 `document_text()`。

对于要求 Bearer Token 的服务器，可以在终端中事先设置一个环境变量，然后只将变量名交给程序：

```bash
.venv/bin/python remote_mcp.py \
  --server "https://你的服务地址/mcp" \
  --token-env MY_MCP_TOKEN \
  --list-tools
```

程序只在显式指定 `--token-env` 时发送认证信息，不把 token 放进提示词、文件或调用记录；错误输出也会隐藏该值。完整 OAuth 登录流程不在本例范围内。默认公开服务不需要设置 token。

## 6. 验证和运行边界

```bash
.venv/bin/python -m unittest discover -s tests -v
```

原六项检查与新增五项检查共十一项已通过。新增检查覆盖结构化和纯文本结果、MCP 工具错误与目标 HTTP 错误、正文和调用记录保存、错误时不写文件、原 Agent 的工具结果回填。它们不依赖公网，也不将模拟测试当成远程服务可用性的证明。

运行后可在本地查看 `downloads/*.receipt.json`。其中 SHA-256 用于标识这次收到并保存的正文，不代表独立验证了上游原文件的签名或完整性。

2026-11-30 本机实跑结果：

| 入口 | 远程服务 | 实际结果 |
| --- | --- | --- |
| 默认直接调用 | String | 目标 HTTP 200，保存 README 正文 4,561 字符 |
| `--agent` | String | 原 ToolAgent＋真实本地 Qwen，2 次模型调用、1 次工具调用，保存同一份 4,561 字符正文 |
| 自定义服务和参数 | GitMCP | 调用仓库文档工具，保存纯文本结果 8,595 字符 |

前两份文件内容一致，SHA-256 与调用记录匹配。小模型的中文概述仍可能不够准确，落盘正文始终取自工具结果；校验原有文件确认，已有 Python 文件内容没有变化。

默认服务无 Key 抓取有每日额度，公开端点也可能限流或调整接口。程序遇到网络、认证或限流错误会退出，不会悄悄改用本地普通 HTTP 下载或编造文件内容。可以用 `--timeout 60` 调整等待时间，连接沿用当前机器正常的 TLS 验证与代理配置。

接入其他服务时，使用其明确公布的 **Streamable HTTP MCP 端点**；普通网页地址不是 MCP 端点。本例不使用旧 SSE 端点，也不把下载到本机运行的第三方 stdio 服务称为“对方托管的服务”。

本次曾检查旧教程常见的 `remote.mcpservers.org/fetch/mcp`，在当前网络中 TLS 连接失败；因此默认采用已实际连接并返回内容的 String 服务。[官方 Python SDK HTTP 客户端说明](https://py.sdk.modelcontextprotocol.io/client/transports/)
