# 在现有 ToolAgent 上学习 Skill 与 MCP

> 下一步：[直接调用第三方远程 MCP Server 抓取公开文件](REMOTE_MCP.md)。新增客户端支持 HTTP 工具发现、文件保存，以及接回原 ToolAgent。

这个例子继续计算你熟悉的 `37×12`。先保持工具本地执行，观察加载 Skill 后回答方式的变化；再把同一个乘法工具放到另一个 Python 进程中，通过 MCP 调用。这样可以分别看到两个新增部分负责什么。

**原有 ToolAgent、ReActAgent、Agent_LangChain 的 Python 文件均未修改。** 本目录通过 [existing.py](existing.py) 导入 ToolAgent 的原模块，继续使用相同的本地模型、Memory、Environment 和 Agent 循环。

2026-11-30 本机实际验证：本地工具＋Skill、MCP 工具＋Skill 均完成 `37×12=444`，均为两次真实模型调用、一次真实工具执行，并输出 Skill 要求的三行报告。模型是已有缓存的 `Qwen/Qwen2.5-0.5B-Instruct`，CPU 推理；没有下载模型，也不需要 API Key。

另外实跑了不加载 Skill 的本地对照，以及通过 MCP 计算 `19×23=437` 的完整流程；前者正常简洁回答，后者仍按 Skill 输出三行报告。

## 1. 先把几个概念放回你的代码

| 名称 | 本例中的实体 | 负责什么 |
| --- | --- | --- |
| 模型 | 原 `ToolAgent/Model.py` | 读取消息与工具说明，生成工具请求或最终回答 |
| Agent | 原 `ToolAgent/Agent.py` | 解析模型输出，执行、回填结果，再调用模型 |
| 工具 | 原 `ToolAgent/Tools.py` 的 `multiply` | 真正执行 `a * b` |
| Skill | `skills/multiply-report/SKILL.md` | 告诉模型如何完成这类任务，以及报告怎么写 |
| MCP 服务端 | `mcp_server.py` | 按 MCP 协议向客户端提供乘法工具 |
| MCP 客户端 | `mcp_client.py` | 连接服务端、发现工具、发送调用请求、收取结果 |

Skill 的正文会被加入系统提示，但它有自己的名称、用途描述和可复用目录，宿主程序负责发现、选择和加载。仅创建一个 Markdown 文件，不会自动让你的 Python Agent 具备 Skill 能力。本例中的加载动作由 `skill.py` 和 `main.py` 明确完成。[Agent Skills 格式规范](https://agentskills.io/specification)

MCP 是宿主与能力提供方之间的通信协议。这里用官方 SDK 实现真实客户端和服务端；`multiply` 仍然做原来的乘法。本例只实现 MCP 的工具能力，协议还支持资源、提示模板等能力。[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)

**Skill 改变交给模型的任务指引；MCP 改变工具如何被发现与调用。** 二者可以组合，也可以分别使用。MCP 服务端不需要加载大模型，模型也不会直接获得服务端的 Python 函数对象。

## 2. 文件和阅读顺序

```text
Skill_MCP/
├── main.py                         沿用原方式组装 Agent，选择 Skill 和工具来源
├── existing.py                     导入相邻 ToolAgent 的原模块
├── skill.py                        发现 Skill 元信息、加载选中正文
├── skills/
│   └── multiply-report/
│       └── SKILL.md                可直接修改的真实 Skill
├── mcp_server.py                   注册并运行 MCP 乘法服务
├── mcp_client.py                   客户端＋适配器，也能单独运行
├── requirements.txt
├── tests/test_learning.py          数据流与跨进程验证
└── .venv/                          本机已创建的学习环境，不是源代码
```

建议顺序：`SKILL.md → skill.py → main.py → mcp_server.py → mcp_client.py`。最后再回到原 `ToolAgent/Agent.py`，看它为什么不需要为 MCP 重写循环。

## 3. 直接运行：四步对照

本机环境已经准备好。先进入本目录；以下命令都在这里运行：

```bash
cd 6_Agent/Skill_MCP
```

### 第一步：原来的本地工具，不加载 Skill

```bash
.venv/bin/python main.py --backend local --skill none
```

执行路径仍是 `Agent → Environment → Tool.invoke → multiply`。这一步建立对照基线，最终回答不受本例 Skill 的三行格式约束。

### 第二步：本地工具，加上 Skill

```bash
.venv/bin/python main.py --backend local
```

工具来源仍是原 `tool_list()`。变化是 `load_skill()` 将正文追加到系统提示。真实模型本次输出为：

```text
算式：37 × 12
工具结果：444.0
结论：37和12的乘积是444.0。
```

Skill 没有在 Python 中拼接这三行，也没有提供 `444`。工具产生数值，模型读取数值并生成报告。指令遵循依赖模型能力，本次成功不代表任何问题都能稳定完成。

### 第三步：先不使用模型，单独测试 MCP

```bash
.venv/bin/python mcp_client.py
```

客户端会自动启动服务端、发现其工具，调用 `multiply(37, 12)`，最后关闭连接与子进程。无需另开终端或手动管理服务。

输出包含客户端 PID、服务端 PID、工具 Schema，以及：

```text
真实调用结果： {'ok': True, 'current_res': {'value': 444.0}}
```

两个不同 PID 帮你确认函数在另一个进程执行。这一步只验证 MCP 链路，不涉及模型自主选择工具。

### 第四步：Skill＋MCP＋原来的 Agent

```bash
.venv/bin/python main.py
```

默认是 `--backend mcp --skill multiply-report`。本次实际轨迹为：

```text
模型第 1 步：申请 multiply，参数 a=37、b=12
MCP 服务端：执行原乘法函数，得到 {'value': 444.0}
Environment：返回 {'ok': True, 'current_res': {'value': 444.0}}
模型第 2 步：读取真实工具结果，生成三行报告
运行状态：completed；模型步数：2；工具次数：1
```

你也可以分别改变工具来源、Skill 或问题：

```bash
.venv/bin/python main.py --list-skills
.venv/bin/python main.py --backend mcp --skill none
.venv/bin/python main.py --question "请用工具计算 19 乘以 23。"
```

`--list-skills` 不会加载模型。四种组合共用同一个 `run_agent()`，因此可以集中观察 Skill 与 MCP 各自带来的变化。

## 4. Skill 是怎样创建和加载的

打开 [SKILL.md](skills/multiply-report/SKILL.md)。文件顶部的 YAML 包含：

```yaml
name: multiply-report
description: 使用 multiply 工具计算两个数字的乘积，并生成带算式、工具结果和结论的简短中文报告。适用于单次乘法计算。
```

`name` 是选择 Skill 时使用的标识；`description` 说明适用任务；分隔行下的 Markdown 正文才是执行指引。

沿着 `main.py` 看两行关键代码：

```python
system_prompt += load_skill(skill_name)
memory = Memory(system_prompt)
```

正文先进入系统提示，系统提示再进入已有 Memory。原 Agent 调用 `memory.snapshot()` 时，模型自然就能看到这些指引。这里没有训练，没有给模型新增一套推理接口。

`discover_skills()` 只向调用方返回名称与描述，`load_skill(name)` 才返回选中 Skill 的正文。为了保持简单，**本例由 `--skill` 显式选择 Skill，没有实现模型自动挑选或运行中动态加载**。加载器扫描文件时会读取并校验文件，但不会把全部正文暴露给模型。这是一个最小的宿主实现，不是完整的 Skills 运行平台。

自己新建一个 Skill 时：

1. 在 `skills/` 下新建目录，例如 `explain-multiply/`。
2. 添加 `SKILL.md`，顶端写 `name: explain-multiply` 和有针对性的 `description`。
3. 正文写“调用乘法工具后，向初学者解释两个乘数与结果的含义”等任务指引。
4. 用下面命令发现、选择并运行，无需改加载器或 Agent：

```bash
.venv/bin/python main.py --list-skills
.venv/bin/python main.py --backend local --skill explain-multiply
```

Skill 的名称要与目录一致，使用小写字母、数字和连字符。先保持一个 `SKILL.md` 就够了；有实际需要时再添加 `references/`、`scripts/` 等资源。本例加载器只负责主文件，不会自动读取引用文件或执行脚本。

## 5. MCP 是怎样创建和接入的

### 5.1 服务端：注册函数，再运行协议服务

在 [mcp_server.py](mcp_server.py) 中：

```python
mcp = MCPServer("learning-multiply", log_level="WARNING")

@mcp.tool()
def multiply(a: StrictFloat, b: StrictFloat) -> dict[str, float]:
    ...

mcp.run(transport="stdio")
```

`@mcp.tool()` 将函数登记为可发现、可调用的 MCP 工具。SDK 根据参数和返回值的类型标注生成 Schema，说明文字来自 docstring。函数体复用原 `MultiplyArgs` 和 `multiply`，避免维护另一份乘法业务。

这里的 stdio 使用父子进程的标准输入与输出传递协议消息，不开放网络端口。**服务端调试信息写到 stderr**，因为向 stdout 随意 `print()` 会干扰协议。客户端自己的终端输出不受这个限制。

单独运行 `mcp_server.py` 后等待输入是正常行为；入门时直接运行 `mcp_client.py` 更容易观察完整流程。

### 5.2 客户端：连接、发现、调用

在 [mcp_client.py](mcp_client.py) 中：

```text
StdioServerParameters     指定用哪个 Python、运行哪个服务端文件
Client                   启动连接并完成协议协商
client.list_tools()      得到名称、用途与参数 Schema
client.call_tool(...)    发送工具名和参数，等待服务端结果
退出 with                关闭连接并清理服务端子进程
```

这里使用 `sys.executable` 启动服务端，确保父子进程使用同一虚拟环境；脚本路径使用绝对路径，避免依赖当前工作目录。[官方客户端文档](https://py.sdk.modelcontextprotocol.io/client/)

### 5.3 为什么不用改你的 Environment 和 Agent

原 Environment 只要求工具对象有 `name`、`schema()` 和 `invoke(arguments)`。新 `MCPTool` 正好提供这三个接口：

| 接口 | 原 Tool | 新 MCPTool |
| --- | --- | --- |
| `schema()` | 用 Pydantic 参数类生成说明 | 把服务端发现的 `input_schema` 转成原模型的 function 格式 |
| `invoke(arguments)` | 校验参数，调用本地函数 | 发送 MCP 请求，取回结构化结果 |
| 返回值 | `{"value": 444.0}` | `{"value": 444.0}` |

因此原 `Environment.step()` 仍能包装 `ok/current_res`，原 Agent 仍能保存 `role="tool"` 消息，再调用模型。**模型输出的 `<tool_call>`、传给 Environment 的普通字典、进程间传输的 MCP 消息，是三个不同层次的表示。** 不能把给本地函数套上 `<tool_call>` 标签就当成实现了 MCP。

原 Agent 是同步代码，而 MCP SDK 的客户端是异步代码。这里用 AnyIO 的 `start_blocking_portal()` 让后台线程运行事件循环，`portal.call()` 等待异步调用完成；`wrap_async_context_manager()` 管理连接的进入和退出。这几行只负责衔接调用方式，不负责选工具或执行乘法。这样无需将原来的 `Agent.run()` 全面改成 async。

```mermaid
sequenceDiagram
    participant Model as 原 Model / 本地 Qwen
    participant Agent as 原 Agent + Memory
    participant Env as 原 Environment
    participant Client as MCPTool / 客户端
    participant Server as MCP 服务端子进程
    Note over Agent: 系统提示已加入选中的 Skill
    Agent->>Model: 消息历史 + 服务端工具说明
    Model-->>Agent: multiply 请求，参数 37、12
    Agent->>Env: step({name, arguments})
    Env->>Client: invoke(arguments)
    Client->>Server: MCP 工具调用
    Server-->>Client: 结构化结果 {value:444}
    Client-->>Env: {value:444}
    Env-->>Agent: {ok:true,current_res:{value:444}}
    Note over Agent: 保存真实工具消息
    Agent->>Model: 包含工具结果的新历史
    Model-->>Agent: 按 Skill 生成报告
```

## 6. 推荐你亲手做的两个小修改

**练习一：只改 Skill 正文。** 把三行报告改成“计算过程／结果／一句解释”，再次运行 `--backend local`。检查模型看到的指引和最终回答，而乘法函数与 Agent 循环都不用动。

**练习二：只在 MCP 服务端新增工具。** 在 `mcp.run(...)` 之前加入：

```python
@mcp.tool()
def add(a: StrictFloat, b: StrictFloat) -> dict[str, float]:
    """计算两个数字的和。"""
    return {"value": a + b}
```

重新运行 `mcp_client.py`，先确认工具列表出现 `add`。再把其中演示用的请求改为 `{"name":"add","arguments":{"a":2,"b":3}}`，观察真实结果。客户端适配器不用新增 `if name == "add"` 分支，因为它通过服务端发现工具。

要让模型使用加法，还需相应调整本例的任务提示和 Skill 适用范围，不能继续拿“单次乘法报告”去要求所有任务。

## 7. 环境与验证

本机 `.venv` 基于原 `llm` 环境的 Python 3.11.16，通过 `--system-site-packages` 复用其 PyTorch、Transformers 和其他已有库。新安装的 MCP 包及依赖位于本目录的虚拟环境，原 conda 环境未修改。这种环境继承已有库，并非完全隔离的依赖副本。

实际使用：MCP SDK 2.3.0、AnyIO 4.16.0、PyYAML 6.0.3、Pydantic 2.14.3、Transformers 5.23.0、PyTorch 2.15.0。`requirements.txt` 复用原 ToolAgent 的模型依赖，并固定新增的直接依赖。

在其他机器重建时，使用 Python 3.11 或更新的兼容版本，在本目录运行：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

在这台机器重建并复用原有模型库时，可以将第一条替换为：

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/llm/bin/python -m venv --system-site-packages .venv
```

仍需提前具备本地模型缓存。沿用的 `Model.py` 设置了 `local_files_only=True`，不会自动下载权重。可以指定已有权重目录：

```bash
AGENT_MODEL_PATH="/你的本地指令模型目录" .venv/bin/python main.py
```

运行自动检查：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

六项测试已通过。覆盖 Skill 的发现、选择、关闭、新建和无效文件处理，以及真实 MCP 子进程中的工具发现、非法参数拒绝、错误后恢复、多组数值与结果消息回填。测试中的 `ScriptedModel` 是预设输出，用来检查数据流；本页开头的两次完整运行则使用真实本地 Qwen，二者证据范围不同。

原 ToolAgent 的十四项测试也已通过。通过修改前后的文件校验值确认，原有 Python 文件内容未变；`6_Agent/README.md` 仅增加了本教程入口。

需要理解的边界：

- Skill 通过提示影响模型，不能保证模型必定遵守格式或调用工具。原 Agent 的 `completed` 仅表示模型结束回答，仍应结合 `trace` 检查真实调用。
- MCP 工具错误中的 `is_error` 会被适配器转成异常，由原 Environment 包装成 `tool_execution_failed`。本地参数错误则是原来的 `invalid_arguments`，两条路径的错误分类不同。
- SDK 拒绝字符串数字、布尔值和缺少参数；本例的远端参数模型默认忽略额外字段，而原本地 `MultiplyArgs` 拒绝额外字段。普通数值计算结果相同，不代表两套参数入口的所有细节一致。
- 本例只读取结构化字典结果，不处理图片、资源或其他内容类型；客户端设置了 15 秒请求等待时间，不自动重试工具执行。
- 本例目录中的 Skill 由本例 Python 程序加载，MCP 也由本例连接；没有修改 Codex 或其他桌面客户端的全局配置。
- 代码使用官方 SDK v2 的 `MCPServer`、`Client`、`input_schema`、`structured_content` 和 `is_error`。阅读使用 `FastMCP`、`ClientSession` 或驼峰属性的旧示例时，先核对 SDK 版本，避免混用接口。[官方版本迁移说明](https://py.sdk.modelcontextprotocol.io/migration/)
