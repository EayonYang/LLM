# 从手写 Agent 学习 LangChain 与 LangGraph

这里提供两个使用同一真实本地模型、同一乘法工具的可运行实现。先运行 [main.py](main.py) 学高层 Agent，再阅读 [main_graph.py](main_graph.py) 看清循环如何变成图。

2026-11-29 实际核验结果：

| 版本 | 37×12 | 先 37×12，再将真实结果乘 2 | 工具执行证据 |
| --- | --- | --- | --- |
| LangChain `create_agent` | 444；2 轮模型、1 次工具 | 888；3 轮模型、2 次工具 | 函数内部执行记录、配对 ToolMessage、最终回答一致 |
| 显式 LangGraph | 444；2 轮模型、1 次工具、3 次节点访问 | 888；3 轮模型、2 次工具、5 次节点访问 | 同样检查真实函数与工具消息 |
| LangGraph 调试断点 | 工具前暂停，再恢复得到 444 | 两次分别暂停，再恢复得到 888 | 暂停前没有执行相应工具，恢复后继续 |

原有 ToolAgent、ReActAgent 的文件保持原样。这里没有云模型账户、API Key 或后台模型服务的前置要求。

**一个实际遇到的重要限制：** 原生工具模板能完成基础案例，但现有 Qwen2.5-0.5B 在连续案例中提前结束。最终默认采用文本动作协议适配，并提供另一组数字的格式示例，实跑后完成两次真实调用。框架内部始终使用标准的 `AIMessage.tool_calls` 与 `ToolMessage`。下面会解释这个选择，不能把接口适配成功误认为模型天然具备可靠的多步能力。

## 阅读路线

1. [现有手写项目实际做了什么](#old-code)
2. [两个框架的关系与选型](#frameworks)
3. [文件安排与学习顺序](#files)
4. [环境、安装和运行](#run)
5. [本地模型为什么需要适配](#adapter)
6. [手写实现与框架组件对应表](#mapping)
7. [沿着一次真实 37×12 走完流程](#one-step)
8. [连续调用、计数与循环限制](#multi-step)
9. [消息、状态、checkpoint 和暂停恢复](#state)
10. [错误处理与排查](#errors)
11. [验证范围与动手练习](#practice)
12. [版本记录与官方资料](#references)

<a id="old-code"></a>
## 1. 现有手写项目实际做了什么

这里依据两个目录的 README 与六个核心文件核对，包含 ReActAgent 最近加入的必需 Thought；并非根据目录名判断。

### 1.1 模型加载和调用

两个项目的 Model.py 相同：用 `AutoTokenizer`、`AutoModelForCausalLM` 加载 `Qwen/Qwen2.5-0.5B-Instruct`，设置 `local_files_only=True`、float32、CPU、eval 和 inference_mode。

`generate(messages, tools=None)` 依次执行聊天模板编码、上下文预算检查、`model.generate()`、只解码新 token，最终返回字符串。默认最多生成 256 token，输入加预留输出不能超过程序配置的 8192 token；超出会报错，没有自动摘要。

因此，旧 Model 能真实生成工具请求文字，但它没有 LangChain 的 `bind_tools()`，返回值也不是 `AIMessage`。不能直接把它传入高层 `create_agent()` 后就假定工具调用会工作。

### 1.2 工具说明、校验、执行与回填

旧 Tools.py 中：

- `MultiplyArgs(BaseModel)` 定义 a、b，两者用于生成 JSON Schema 和运行时校验。
- `Tool` dataclass 保存名称、用途、参数类和函数对象。
- `Tool.invoke()` 先校验，再 `model_dump()`，最后调用真实函数。
- `multiply()` 真正计算 `a * b`，返回 `{"value": ...}`。

旧 Environment.py 注册名称到 Tool 的映射，按名称分派，拒绝未知工具，将参数错误、执行错误和不能序列化的结果整理成错误字典；成功返回 `{"ok":true,"current_res":{"value":444.0}}`。

Agent 收到结果后追加到 Memory，再调用模型。**回填结果和再次推理是两个动作。** `memory.add()` 不会自动调用模型，也不会更新模型权重。

### 1.3 消息和循环

Memory.py 用列表保存系统提示与消息，写入、读取时深拷贝；reset 只保留系统提示。它是进程内会话历史，没有数据库持久化。

两个 Agent 都执行：

```text
追加用户问题 → 读取历史 → 生成 → 解析
                           ├── 无工具请求 → 返回答案
                           └── 有工具请求 → 执行 → 回填 → 下一轮生成
```

它们都有模型轮次、工具次数与格式重试预算；模型异常、解析失败、工具上限、模型轮次耗尽会走不同结束状态。工具错误可以回填供后续模型处理。`completed` 表示协议结束，不自动证明业务成功。

### 1.4 ToolAgent 与 ReActAgent 的实际差异

| 部分 | ToolAgent | ReActAgent |
| --- | --- | --- |
| 工具说明 | 每轮通过 tools 参数交给原生聊天模板 | main.py 放入系统提示 |
| 模型输出 | `<tool_call>` 内的 JSON，或直接回答 | Thought＋Action＋Action Input，或 Final Answer |
| Thought | 不要求独立字段 | Action 前必须有简短 Thought，单行、非空、最多 100 字符 |
| 解析后的执行数据 | 普通工具请求字典 | 同样转成工具请求字典，并保留 thought |
| 模型历史 | assistant 的结构化 tool_calls | assistant 的原始文本 |
| 工具结果历史 | role=tool，带 tool_call_id | role=user，内容带 Observation 前缀 |
| 真实执行 | Environment → Tool.invoke → multiply | 相同 |

旧 ReAct 的 `trace` 现在保存 Thought 与工具观察。它的格式示例由 main.py 加入，Memory.reset 后不会自动补回。四个基础文件 Model、Tools、Environment、Memory 仍是各项目独立保存的相同实现。

<a id="frameworks"></a>
## 2. 两个框架的关系与选型

### 2.1 先用你已经理解的 Agent.run 来认识它们

**LangChain Agent 提供一个可以组装和扩展的常见 Agent 循环。** 传入符合接口的模型、工具、系统提示，再调用 `agent.invoke()`，框架组织模型请求、工具分派和消息回填。

**LangGraph 提供组织状态与执行流程的运行时。** 你决定哪些节点做事、节点返回什么状态更新、什么条件走哪条边，以及什么时候循环或结束。

当前 LangChain 的高层 Agent 使用 LangGraph 作为底层运行基础。它们可以理解为“常见 Agent 的高层组装入口”和“显式控制流程的底层编排”。本项目采用 `langchain.agents.create_agent`，不混入旧教程的 `initialize_agent`、`AgentExecutor` 或旧式 `create_react_agent` 接口。[LangChain 官方概览](https://docs.langchain.com/oss/python/langchain/overview)

### 2.2 比较表

| 维度 | LangChain Agent | 直接使用 LangGraph | 对应你的手写实现 |
| --- | --- | --- | --- |
| 定位 | 常见工具 Agent 的高层创建与扩展 | 状态与流程的显式编排 | 都可以承载原 Agent.run |
| 抽象层次 | 主要配置模型、工具、提示、中间件 | 明确状态、节点、边、编译与运行 | 高层隐藏循环细节；图把循环展开 |
| 流程控制 | 标准循环由框架提供，通过 middleware 等扩展 | 自己规定分支、回边、终止和节点边界 | 原来的 if、for、return 变成路由与边 |
| 状态管理 | 默认消息状态，可扩展状态与接 checkpointer | 自定义状态字段和更新规则，可接 checkpointer | 原 Memory 与计数器有了明确状态载体 |
| 适用场景 | 常见工具调用、对话、标准 Agent 加少量扩展 | 复杂分支、固定步骤混合模型决策、定制恢复路径 | 根据控制需求选择 |
| 学习成本 | 先理解消息、模型和工具接口 | 还需理解状态更新、路由和运行步数 | 你已有循环经验，可继续读图实现 |
| 代码责任 | 框架替你完成大部分循环 | 你定义流程，框架调度执行 | 工具业务逻辑仍由你编写 |

高层 Agent 也可以保存状态、支持人工介入；并不是“LangChain 只能简单对话，LangGraph 才能记忆”。区别在于需要自己控制到什么程度。[LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)、[LangGraph 概览](https://docs.langchain.com/oss/python/langgraph/overview)

### 2.3 LangGraph 必须依赖 LangChain 吗

不要求使用高层 `langchain` 包或其 `create_agent()`。节点可以直接调用普通 Python 函数、模型服务、数据库，状态也可以是业务数据。

包名需要分清：本次安装的 Python `langgraph==1.2.24` 依赖基础包 `langchain-core`；这不等于要求采用高层 LangChain Agent。本项目主动共享基础包中的 `BaseChatModel`、消息对象和工具对象，让两个版本可以对照。[LangGraph 官方说明](https://docs.langchain.com/oss/python/langgraph/overview)

### 2.4 按需求选，不按名字选

| 需求 | 可以先怎样做 | 什么时候直接写图更合适 |
| --- | --- | --- |
| 简单工具调用 | create_agent | 想学习或修改执行顺序时 |
| 多轮对话 | create_agent＋checkpointer＋同一 thread_id | 状态和路由有更多业务规则时 |
| 标准工具循环 | 使用高层循环与预算中间件 | 工具前后要插入独立分支时 |
| 少量行为扩展 | middleware | 多个分支相互影响、难以在回调中读清时 |
| 自定义业务状态 | 扩展 Agent 状态也可以 | 多节点共享任务状态和检查点时 |
| 固定流程混合模型决策 | 可以在业务代码中组合调用 | 希望显式管理整张流程、重试与恢复边界时 |
| 暂停、恢复、人工介入 | 高层 Agent 也有相关能力 | 需要精确决定暂停位置、状态和后续路由时 |

### 2.5 ReAct、Tool Calling、框架分别在哪一层

- ReAct 是组织推理、行动与观察反馈的方法。
- Tool Calling 是模型表达工具请求、程序执行并回传结果的交互能力与协议。
- LangChain、LangGraph 是实现这些行为的开发工具与运行框架。

一个 LangGraph 图可以承载 ReAct 风格循环，也可以只做固定工作流。高层工具 Agent 也可以利用观察连续决策。本项目没有要求模型展示长篇思考，重点是实际动作、工具证据和可读的流程。

<a id="files"></a>
## 3. 文件安排与学习顺序

两个版本放在一个扁平项目里，使用两个入口；不需要为相同依赖再复制两套目录。

```text
Agent_LangChain/
├── main.py                  LangChain：create_agent 与调用
├── main_graph.py            LangGraph：状态、节点、边、编译与调用
├── Model.py                 同一本地模型适配器
├── Tools.py                 同一参数类、真实工具、错误处理与执行记录
├── config.py                模型配置、预算、格式示例和两个实际问题
├── Trace.py                 显示消息，验收实际执行证据
├── tests/test_learning.py   离线模型输出下的真实工具与流程测试
├── requirements.txt         核心依赖版本
├── versions.json            实际 Python、包版本和模型缓存快照
├── run_langchain.log        高层版本的真实模型运行记录
├── run_langgraph.log        显式图版本的真实模型运行记录
├── run_pause_resume.log     真实模型的调试暂停/恢复记录
├── run_native_limit.log     原生模式提前结束的失败记录
├── test_results.log         离线测试结果
├── README.md
└── .venv/                   本次创建的学习环境，不应提交或复制为源代码
```

建议顺序：

1. 先运行 main.py，看模型原文、真实工具输出与消息历史。
2. 阅读 [main.py 的 main](main.py#L26)，对应原来实例组装的位置。
3. 阅读 [Tools.py](Tools.py)，理解 `@tool` 接管了什么。
4. 阅读 [main_graph.py 的状态与节点](main_graph.py#L31)，再看 build_graph。
5. 最后阅读 [Model.py](Model.py)，集中理解接口转换，不必一开始逐行读完它。

这里没有新增空的 Environment.py 或 Memory.py：框架已经提供对应的工具执行、消息状态与检查点能力。Trace.py 只观察和验收结果，不控制工具选择。

<a id="run"></a>
## 4. 环境、安装和运行

### 4.1 代码目录与 Python 环境是两个问题

目录决定代码怎样组织；虚拟环境决定使用哪套 Python 包。两个入口需要兼容的同一套依赖，因此共享一个 `.venv` 即可。

本机已经创建 `.venv` 并安装依赖。它基于原 `llm` 环境的 Python 3.11.16，使用 `--system-site-packages` 复用已有 PyTorch、Transformers 和缓存权重；新框架包安装在本目录，不修改原环境。它会继承原环境的运行库，并非完全封闭的依赖副本。

### 4.2 现在直接运行

```bash
cd 6_Agent/Agent_LangChain
.venv/bin/python main.py
.venv/bin/python main_graph.py
```

每个入口都会先运行基础案例，再运行连续两次乘法案例。也可以先激活环境再用 `python`：

```bash
source .venv/bin/activate
python main.py
python main_graph.py
python -m unittest discover -s tests -v
```

### 4.3 在另一台机器重新安装

用 Python 3.11 创建普通环境再安装锁定的核心依赖：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

还需要本地具备兼容的 Qwen 指令模型权重；本项目使用 `local_files_only=True`，不自动下载。若在本机重建并希望复用原 llm 包，可用下面一条创建命令替代普通 venv 创建命令：

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/llm/bin/python -m venv --system-site-packages .venv
```

不要直接复制 `.venv` 到其他路径；安装与虚拟环境中的脚本可能保存原路径。源代码可以复制。

### 4.4 配置在哪里

先看 [config.py](config.py)。模型路径、设备、生成长度、上下文预算和循环预算都在那里。

```bash
AGENT_MODEL_PATH="/你的本地指令模型目录" .venv/bin/python main.py
AGENT_DEVICE=cpu .venv/bin/python main_graph.py
```

这两个命令展示变量用法；第一个路径需要替换，不能直接运行占位路径。默认模型名会读取本机 Hugging Face 缓存。

当前没有服务地址和凭据，因为模型在本进程内运行。未来若接远端服务，应更换模型适配，地址、模型名和密钥通过配置/环境变量提供，避免写死凭据。本项目没有添加未经验证的云服务分支。

`Qwen3-Embedding-0.6B` 是嵌入用途的模型，适合后续检索练习；它不等价于这里用来生成动作和答案的 Instruct 模型。

<a id="adapter"></a>
## 5. 本地模型为什么需要适配

### 5.1 旧接口与新接口的差别

| 边界 | 旧实现 | 当前框架需要 |
| --- | --- | --- |
| 调用入口 | `model.generate(messages, tools)` | 聊天模型的 `invoke(messages)` |
| 配置工具 | 每次传说明字典 | `bind_tools(tools)` 产生带工具配置的模型 |
| 输入消息 | 普通字典列表 | SystemMessage、HumanMessage、AIMessage、ToolMessage |
| 工具请求结果 | 字符串，Agent 再解析 | `AIMessage.tool_calls` 中的 name、args、id |
| 工具执行 | Environment/Tool | 由 Agent 内部或 ToolNode 完成 |

新的 `LocalQwenChat(BaseChatModel)` 实现 `_generate`、`_llm_type` 和本练习需要的 `bind_tools`。外部调用 `invoke`；它最后进入 `_generate` 进行真实本地推理。`ChatResult`、`ChatGeneration` 是返回框架的封装，不是业务结果类。[BaseChatModel 官方接口](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel)

`bind_tools()` 只保存工具说明，既不会加载权重，也不会执行工具。`convert_to_openai_tool()` 在这里生成通用工具说明格式，名字里的 OpenAI 不表示调用了 OpenAI 服务，也不需要它的 API Key。

### 5.2 为什么默认是文本协议，而非原生模板

实际先验证了 `native` 模式：基础 37×12 成功；连续案例第一次工具返回 444 后，模型直接给出最终回答，没有请求第二次工具。失败证据保存在 [run_native_limit.log](run_native_limit.log)。

随后验证了与原 ReAct 项目相近的文本协议，加上 `2×3，再乘4` 的示例，模型才在当前题目中依次生成 `multiply(37,12)`、`multiply(444,2)`。默认因此设置为 `react`。

```text
框架的消息与工具配置
        ↓ Model.py 转换
LLM 输入：工具说明＋文本格式示例＋真实会话
        ↓ 本地 Qwen 真实生成
Action / Action Input 或 Final Answer
        ↓ Model.py 解析
AIMessage.tool_calls 或普通 AIMessage
        ↓ 框架执行
ToolMessage 保存真实结果
```

这一步改变的是模型边界的提示/输出协议。LangChain 版本仍使用 `create_agent`；LangGraph 版本仍显式运行节点与条件边，没有让 Python 根据题目中的数字自动拼出当前请求。

### 5.3 哪些是示例，哪些是真实执行

`FORMAT_EXAMPLES` 是给模型看的六条格式示例，数字是 2、3、4；它们不进入框架会话状态，也不执行工具或进入 execution_log。它们作为模型输入的一部分，会占上下文 token。

`EXAMPLES` 中的 question 才是当前问题。expected_arguments、expected_values 仅由运行后的验收函数读取，不交给模型，不参与工具执行。当前的 444、888 必须由真实函数产生。

离线预设模型只出现在 tests/test_learning.py。两个正常入口从来不使用 OfflineModel。

### 5.4 适配范围要明确

当前适配器支持本项目验证过的文本消息、默认/auto 工具选择、完整回复；文本模式每轮一个动作。没有实现多模态、自定义 stop、强制指定工具或真正的逐 token 流式输出，也不保证任意模型只换路径就兼容。

为了对照，可以运行原生模式：

```bash
AGENT_MODEL_PROTOCOL=native .venv/bin/python main.py
```

对当前小模型，连续案例已观测到失败，入口会返回非零退出码。换更强模型或不同模板时，重新核对调用协议、参数形状与行为，不能只验证“它有 bind_tools 方法”。

<a id="mapping"></a>
## 6. 手写实现 → LangChain → LangGraph

### 6.1 总体对应表

| 手写实现 | LangChain 版本 | 显式 LangGraph 版本 | 是否直接复用 |
| --- | --- | --- | --- |
| Model.generate | LocalQwenChat.invoke，由 Agent 调用 | 绑定工具后，在模型节点 invoke | 推理方式复用；接口与消息需要适配 |
| 工具描述与 schema | `@tool(args_schema=MultiplyArgs)` | 同一个工具对象 | 参数类与业务逻辑可复用；旧 dataclass Tool 不直接传入 |
| Tool.invoke 的检查 | 框架工具对象执行参数校验 | 同样执行参数校验 | 不必再写同一套包装器 |
| Environment 的注册与分派 | create_agent 内部工具执行节点 | 显式创建 ToolNode | 具体函数复用，执行调度交给框架 |
| Memory.msg | Agent 状态中的 messages | AgentState.messages | 旧列表不能直接当框架 Memory 对象使用 |
| Memory.add | 框架追加消息 | 节点返回新增消息，add_messages 合并 | 复用数据含义，改用框架更新接口 |
| memory.snapshot | Agent 读取当前状态 | 节点读取 state | 不再自己反复深拷贝整个对话 |
| Agent.run(question) | `agent.invoke({"messages": [...]})` | `graph.invoke(initial_state)` | 整个任务执行入口 |
| model.generate 一次 | `model.invoke(messages)` | 模型节点中的一次 invoke | 单轮生成，不等于完整任务 |
| 工具请求字典 | AIMessage.tool_calls | 相同 | 字段改为 name、args、id |
| 工具结果字典写回 | ToolMessage，由内部执行器产生 | ToolMessage，由 ToolNode 产生 | 数据内容可沿用；外层换成消息对象 |
| for 循环与 if 分支 | create_agent 提供标准循环 | 节点＋条件边＋回边 | 高层与显式编排的主要差别 |
| 无调用则 completed | 没有工具请求时结束高层循环 | 模型节点设置 completed，条件边到 END | 业务验收仍需额外检查 |
| max_steps | ModelCallLimitMiddleware | state.model_rounds 与节点检查 | 不要直接用图递归限制代替 |
| max_tool_calls | ToolCallLimitMiddleware | state.tool_calls 与工具节点检查 | 尝试次数不等于成功次数 |
| 原先没有 checkpoint | create_agent 接 InMemorySaver | compile 接 InMemorySaver | 新的运行时能力，非原列表自动持久化 |

最容易直接迁移的是**不依赖消息和模型的业务函数**。需要适配的是模型接口、工具包装、消息对象和状态更新方式。

### 6.2 @tool 替你做了什么

原先 Tool dataclass 保存名称、用途、参数类和函数引用。这里写：

```python
@tool(args_schema=MultiplyArgs)
def multiply(a: float, b: float):
    """计算两个数字的乘积。"""
    # 实际实现还有有限数值检查、日志和错误转换。
    ...
```

框架根据函数名、docstring 和参数类创建工具对象。参数类仍在 Tools.py，既给模型生成参数说明，又在调用前校验输入；没有新增 schema.py。

`multiply.invoke({"a":37,"b":12})` 可以独立执行。框架内部传入带 id 的完整 ToolCall 时，工具包装器还能返回带对应 tool_call_id 的 ToolMessage。ToolNode 不只负责算乘法，还负责选择工具、组织调用与结果消息。[官方 Tools 文档](https://docs.langchain.com/oss/python/langchain/tools)

### 6.3 不同位置的 invoke 含义不同

```text
model.invoke(messages)         一次模型生成
multiply.invoke(arguments)     一次工具调用
agent.invoke(input_state)      运行高层 Agent 循环
graph.invoke(input_state)      推进图，直到结束、报错或暂停
```

它们共用可调用接口的命名，不代表做了相同的事。不要因为都叫 invoke，就误以为框架模型直接执行了乘法。

### 6.4 图中的三个新增概念

**State 是节点之间传递的业务字典。** AgentState 用 TypedDict 说明字段形状；它不像 MultiplyArgs 的 BaseModel 那样负责工具参数的运行时校验。

**Reducer 决定一个字段怎样接收更新。** messages 使用 `Annotated[..., add_messages]`，所以节点返回 `{"messages":[reply]}` 会合并新增消息；按消息 ID 也可以更新对应消息。普通计数器字段则用本次返回值替换旧值。[Graph API 的状态与更新规则](https://docs.langchain.com/oss/python/langgraph/graph-api)

**Node 做事，Edge 决定下一步。** call_model 调用模型，run_tools 执行工具；after_model、after_tools 是路由函数。build_graph 把这些方法连接起来，没有把调度藏进多层入口。

```mermaid
flowchart TD
    S([START]) --> M[model 节点：读取消息并调用模型]
    M --> C{status 是否为 running}
    C -->|是：模型申请工具| T[tools 节点：检查预算并执行 ToolNode]
    C -->|否：答案、模型错误或模型上限| E([END])
    T --> B{是否因工具预算停止}
    B -->|否：结果已追加| M
    B -->|是| E
```

图中有回边，因此是有环的 Agent 图。条件判断本身不是这里额外注册的工作节点，不计入 node_visits。

GraphNodes 只是集中保存模型与 ToolNode 依赖的普通类。模型权重不放入 AgentState；checkpoint 保存任务状态，不用序列化整份 PyTorch 模型。

<a id="one-step"></a>
## 7. 沿着一次真实 37×12 走完流程

### 7.1 问题进入哪里

LangChain 入口创建 `HumanMessage`，放入 `agent.invoke()` 的 messages。LangGraph 入口创建同样的 HumanMessage，连同初始计数器交给 `graph.invoke()`。

框架根据当前状态调用模型。系统提示在调用时提供，未反复写入 messages；因此基础案例运行结束后的状态有四条消息，而不是旧 Memory 中含 system 的五条：

```text
HumanMessage → AIMessage(工具请求) → ToolMessage(结果) → AIMessage(答案)
```

### 7.2 模型真正收到什么

第一次模型接口收到“系统提示＋当前用户问题”，共 2 条。默认文本适配再加入工具说明、格式规则和六条教学示例，送进 Qwen 的聊天模板后是 8 条。它们再编码成 token，才进入真实权重推理。

模型实际输出：

```text
Action: multiply
Action Input: {"a":37,"b":12}
```

Model.py 把这段文字转换成框架消息，类似：

```python
AIMessage(
    content="",
    tool_calls=[{
        "name": "multiply",
        "args": {"a": 37, "b": 12},
        "id": "本次程序产生的唯一编号",
    }],
)
```

id 是程序生成的关联编号，不是模型计算的结果。这个阶段还没有执行乘法。

### 7.3 谁执行乘法

高层 Agent 的内部工具节点，或你显式定义的 run_tools 节点，发现工具请求后调用工具。

```text
找到 multiply
  → MultiplyArgs 校验 37、12
  → 进入 Tools.py 的真实函数
  → a * b 得到 444.0
  → 返回成功字典
```

真实控制台记录：

```text
[真实工具执行] multiply 输入： {'a': 37.0, 'b': 12.0}
[真实工具返回] {'ok': True, 'current_res': {'value': 444.0}}
```

整数符合当前 float 字段的校验要求，会变为 37.0 和 12.0；数字字符串会被严格配置拒绝。

### 7.4 结果如何回填

框架保存 `ToolMessage`，content 为 JSON 字符串，tool_call_id 与前面的请求 id 一致：

```text
ToolMessage
  name: multiply
  tool_call_id: 与请求相同的编号
  status: success
  content: {"ok":true,"current_res":{"value":444.0}}
```

LangChain 自动继续标准循环；LangGraph 的条件边将工具节点连回模型节点。下一轮模型接口收到系统提示＋用户问题＋请求＋结果，共 4 条；文本适配加入示例后为 10 条。

在模型边界，ToolMessage 会转成 `Observation: ...` 文本，但**框架状态里仍然是 ToolMessage**。不要把“模型序列化输入”与“程序保存的消息对象”混为一谈。

### 7.5 最后怎样结束

模型实际输出 `Final Answer: 444.0`。适配器去掉格式前缀，得到没有 tool_calls 的 AIMessage。

LangChain 的标准循环结束；LangGraph 的模型节点将 status 设为 completed，条件边转到 END。随后 Trace.py 交叉检查真实函数记录、工具消息配对和最终数字，才打印验收通过。

完整输出见 [run_langchain.log](run_langchain.log) 与 [run_langgraph.log](run_langgraph.log)。

<a id="multi-step"></a>
## 8. 连续调用、计数与循环限制

### 8.1 同一个问题里的两次真实动作

当前第二题不是在入口直接执行两个乘法，而是一次交给 Agent：

```text
先用工具计算 37×12，等工具返回后，再将结果乘以 2。
```

真实轨迹的关键部分如下，省略随机调用编号：

```text
第 1 轮模型：Action: multiply
             Action Input: {"a":37,"b":12}
真实工具：   37.0 * 12.0 → 444.0

第 2 轮模型：Action: multiply
             Action Input: {"a":444,"b":2}
真实工具：   444.0 * 2.0 → 888.0

第 3 轮模型：Final Answer: 888
```

框架状态最终有 6 条真实消息：用户、请求1、结果1、请求2、结果2、最终回答。输入模型的系统提示和格式示例不在这 6 条里。

这条轨迹验证了当前配置的一次成功行为。增加图节点不会自动增强模型能力；换题目、模型或版本以后仍应重新验收。

### 8.2 三类“次数”不要混用

| 指标 | 含义 | 基础案例 | 连续案例 |
| --- | --- | --- | --- |
| 模型轮数 | 调用聊天模型生成一次回复 | 2 | 3 |
| 工具尝试次数 | 发往工具执行边界的调用数，失败也可计入 | 1 | 2 |
| 成功函数执行次数 | 本次真正进入并完成乘法函数的次数 | 1 | 2 |
| 显式图的节点访问次数 | model、tools 工作节点被访问的次数 | 3 | 5 |
| 图运行 super-step | 运行时的调度步；并行节点可能在同一步 | 不用模型轮数推算高层 Agent 的内部步数 | 同左 |

`recursion_limit=30` 限制图运行的调度步数，不是 Python 递归栈深度，也不是“允许 30 次模型调用”。LangChain 的中间件会引入额外图工作；本项目没有用自己的 3/5 节点访问数冒充它的内部调度数。[Graph API：super-step 与运行限制](https://docs.langchain.com/oss/python/langgraph/graph-api)

日志中的本地模型编号是同一模型对象的累计调用数，所以第二题会显示调用 3、4、5；入口输出的第二题“模型轮数”为本题的 3。

### 8.3 限制怎样生效

- LangChain 用 `ModelCallLimitMiddleware` 和 `ToolCallLimitMiddleware`，run_limit 限制本次调用，超出抛出明确异常，入口标记失败。
- LangGraph 在状态中保存 model_rounds、tool_calls，自行检查并转入 model_limit 或 tool_limit。
- 图的 recursion_limit 另作运行时兜底；它不能替代明确的业务预算。

显式图中，一批请求若会超过工具预算，整批都不执行，为每个请求补错误 ToolMessage 后结束。文本适配默认每轮只有一个请求，便于逐步观察。

次数上限不能打断一次卡住的模型或工具。硬超时、取消、外部操作幂等和生产环境并发隔离没有在这个学习项目中实现。[官方预算中间件](https://docs.langchain.com/oss/python/langchain/middleware/built-in)

<a id="state"></a>
## 9. 消息、状态、checkpoint 和暂停恢复

### 9.1 用具体内容区别它们

| 概念 | 本项目里的内容 | 生命周期与用途 |
| --- | --- | --- |
| 会话消息 | HumanMessage、工具请求、ToolMessage、最终回答 | 提供会话历史，是状态的一部分 |
| 模型上下文 | 系统提示、工具说明、格式示例、真实消息编码后的输入 | 这一次模型实际看到的内容，有 token 预算 |
| 运行状态 | messages、model_rounds、tool_calls、status 等 | 节点根据它工作并返回更新 |
| checkpoint | 由 checkpointer 保存的图状态及执行进度快照 | 同一 thread 可以继续会话、查看状态或恢复执行 |
| 长期记忆 Store | 本项目没有实现 | 可保存跨 thread 的应用信息，不能与检查点混称 |

两个入口都使用 InMemorySaver。它能在同一个 Python 进程、同一个 saver 实例内保留 thread 状态；退出进程后会丢失。**这不是已经落盘的持久化记忆。** 生产恢复需要适当的持久化后端与执行设计。[官方 Persistence 说明](https://docs.langchain.com/oss/python/langgraph/persistence)

### 9.2 thread_id 为什么重要

默认两个案例使用不同 thread_id，避免第一题污染第二题。你想继续同一段对话时，重复使用同一个 Agent/图、checkpointer 和 thread_id，并只提交新增用户消息。

在已经创建 agent 的 Python 代码中，可以把下面两轮作为后续练习；它不属于本文记录的两项验收案例：

```python
chat_config = {"configurable": {"thread_id": "my-chat"}}
first = agent.invoke(
    {"messages": [HumanMessage(content="请用工具计算8×9。")]},
    config=chat_config,
)
second = agent.invoke(
    {"messages": [HumanMessage(content="把上一步的工具结果再乘以2。")]},
    config=chat_config,
)
```

不要把上一轮返回的完整 messages 再当成新增输入重复提交。显式图复用 thread 时，还需要决定计数器按 thread 累计还是每次调用重置；当前入口为每个独立案例传入零值，消息则交给 add_messages 合并。

### 9.3 实际运行调试暂停与恢复

```bash
AGENT_PAUSE_BEFORE_TOOLS=1 .venv/bin/python main_graph.py
```

编译时设置 `interrupt_before=["tools"]`，并接入 checkpointer。一次暂停会显示：

```text
[调试暂停] 下一节点： ('tools',)
[演示恢复] 保留现有状态，用同一 thread_id 继续。
```

这时已保存模型的工具申请，但相应工具尚未执行。入口使用 `graph.invoke(None, config=同一配置)` 自动演示恢复，不要求你输入审批，也没有假装发生了人工确认。

两次乘法会分别暂停，恢复后依然总共是 3 轮模型、2 次工具、5 次工作节点访问。原始记录见 [run_pause_resume.log](run_pause_resume.log)。

静态断点适合调试。官方建议实际人工介入流程使用动态 `interrupt()` 与 `Command(resume=...)`，需要再设计批准/拒绝分支；本项目没有实现那套审批流程。[官方中断与调试断点说明](https://docs.langchain.com/oss/python/langgraph/interrupts)

恢复会再进入一次 invoke，运行时步数预算有其调用边界；显式图把业务计数保存在 state 中，避免仅依赖某一次 invoke 的调度步数限制整个任务。

<a id="errors"></a>
## 10. 错误处理与排查

| 现象 | 检查或处理位置 | 含义 |
| --- | --- | --- |
| `ModuleNotFoundError: langchain` | 确认使用 `.venv/bin/python` | 可能运行了未安装新依赖的原环境 |
| 模型文件缺失 | config.py 的 MODEL_PATH，本地缓存 | 项目不会自动下载权重 |
| 直接接旧 Model，缺 bind_tools 或消息类型不符 | Model.py 适配器 | 能生成文字不等于满足框架工具接口 |
| 参数为字符串、多余字段、NaN/Infinity | MultiplyArgs | 执行前返回 invalid_arguments，函数不会运行 |
| 有限输入的乘积溢出 | multiply → ToolException | 转成 status=error 的 ToolMessage，供模型读取 |
| 请求未知工具 | 工具节点 | 返回工具错误，不执行任意同名 Python 代码 |
| 格式错误、工具 JSON 截断 | 模型适配器解析 | 清楚报错；当前未加入旧 Agent 的格式修复重试 |
| ModelCallLimitExceededError | 高层模型预算中间件 | 超过本次模型调用预算，不是完成业务 |
| ToolCallLimitExceededError | 高层工具预算中间件 | 工具预算耗尽 |
| model_limit / tool_limit | 显式图状态 | 图按定义停止，入口不将其视为成功 |
| GraphRecursionError | recursion_limit | 调度步数耗尽；检查模型是否重复调用、流程是否收敛 |
| 数字正确，验收仍失败 | Trace.verify_example | 可能没真正调用工具，或漏做一步；应检查执行证据 |
| 重新启动后没有历史 | InMemorySaver | 当前实现本来只在进程内保存 |

工具参数校验与工具执行失败分开处理。当前 multiply 将普通业务异常转成 ToolException，工具包装器再转成错误消息；LangGraph 的 ToolNode 另开启了工具错误处理。

以后添加别的工具，任意 RuntimeError 不会仅因设置 handle_tool_error 就自动变成 ToolException。可以在工具边界转换业务异常，或为高层 Agent 增加明确的工具错误中间件；不要假定所有异常都自动恢复。

模型层错误：高层入口捕获异常并标记运行失败；显式图保存 model_error 和错误文字，再通过条件边结束。模型失败的尝试也计入显式图的 model_rounds。

### 10.1 本项目的边界

没有做自动摘要、数据库记忆、跨进程恢复、生产并发、自动重试有副作用的操作或完整 Agent 质量评估。execution_log 是顺序学习案例的进程内证据；并发、多用户场景应换成按 run/thread 隔离的事件记录。

这次的默认模式已实跑通过，但小模型对提示、问题措辞和版本仍敏感。框架状态完成与业务验收通过是两个判断，本项目特意把它们分开。

<a id="practice"></a>
## 11. 验证范围与动手练习

### 11.1 已完成的验证

- 两个入口正常导入，导入时不加载权重、不运行任务。
- 工具函数可独立调用，参数类生成明确 schema。
- 17 项离线测试通过：使用标明的 OfflineModel，真实工具照常执行。
- 离线测试覆盖消息转换、两步反馈、参数拒绝、执行溢出、未知工具、模型/工具预算、图运行上限、模型异常、thread 状态与暂停恢复。
- 两个入口的真实 Qwen 基础与连续案例均通过，记录保存在各自运行日志。
- 真实 Qwen 的静态暂停/恢复演示通过。
- `pip check` 通过；实际核心版本保存在 versions.json。
- 原有两个手写项目通过修改前后文件内容校验，保持原样。

可以自己重跑：

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python main.py
.venv/bin/python main_graph.py
```

测试结果见 [test_results.log](test_results.log)。离线模型证明的是编排与执行边界，真实日志才证明本次模型配置确实生成了相应动作。

验收同时检查：真实函数执行次数和参数、请求/结果 ID 配对、工具消息与真实返回一致、最终数值。学习验收使用 assert；它不是生产业务的权限或持久化保证。

### 11.2 建议依次动手

1. **只改一个问题。** 在 config.py 将 37×12 改成 8×9，同时更新验收期望；观察请求、结果和最终回答。
2. **改变连续步骤的最后因子。** 将乘2改为乘3，更新第二次预期参数和结果；检查模型是否真的发出第二个请求。
3. **体验两个预算。** 将 MAX_MODEL_ROUNDS 改为1，再将 MAX_TOOL_CALLS 改为0，比较高层异常与显式图状态。
4. **暂停时查看状态。** 在 main_graph.py 的暂停显示处查看 graph.get_state(config).values，确认请求已存在、工具结果尚不存在。
5. **练习同 thread 对话。** 把两个用户轮次接到同一个 checkpointer 和 thread_id，理解“只交新增消息”。
6. **增加加法工具。** 定义参数类、业务函数和 @tool，将它放进两个入口的 tools 列表；同步更新提示和验收案例。Trace.py 当前专门验收乘法，需要相应扩展，不能让验收规则仍只认 multiply。
7. **给图加一个业务分支。** 在工具后判断结果是否达到阈值，走不同的确定性节点；比较它与让模型自行决定的差别。
8. **再研究真正的人工中断与持久化。** 先弄清拒绝以后如何结束、执行是否会重复，再考虑动态 interrupt 和落盘后端。

每次只增加一个主要变化，先确认谁读状态、谁更新状态、谁决定下一步，再看新增代码是否必要。

<a id="references"></a>
## 12. 版本记录与官方资料

### 12.1 本次实际运行版本

| 项目 | 验证版本 |
| --- | --- |
| Python | 3.11.16，macOS arm64 |
| langchain | 1.5.2 |
| langchain-core | 1.8.4 |
| langgraph | 1.2.24 |
| langgraph-prebuilt | 1.1.3 |
| langgraph-checkpoint | 4.3.2 |
| langgraph-sdk | 0.4.14 |
| Transformers | 5.23.0 |
| PyTorch | 2.15.0 |
| Pydantic | 2.14.3 |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct，本地 float32 CPU |
| 默认模型协议 | react 文本适配；框架内部为标准工具消息 |

核心依赖锁定在 requirements.txt；模型缓存快照及更多实际版本见 [versions.json](versions.json)。没有声称对所有传递依赖完成跨平台全量锁定，也没有验证 GPU、其他模型或云服务分支。

### 12.2 按问题阅读官方资料

| 想弄清的问题 | 官方资料 |
| --- | --- |
| 高层 Agent 是什么，与 LangGraph 有何关系 | [LangChain Overview](https://docs.langchain.com/oss/python/langchain/overview) |
| create_agent、模型、工具与调用 | [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents) |
| @tool、参数 schema、工具返回值 | [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools) |
| 自定义聊天模型要提供什么 | [BaseChatModel Reference](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel) |
| 模型轮次、工具次数限制 | [Built-in Middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in) |
| LangGraph 的定位与独立使用 | [LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview) |
| 图、工具节点和循环入门 | [LangGraph Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart) |
| 状态、Reducer、条件边、super-step | [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| checkpoint、thread 与 Store | [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) |
| 静态调试断点与动态人工介入 | [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) |

文档在实施时核对；代码接口又通过本机安装版本的签名和实际运行验证。后续升级依赖时，先重跑离线测试，再运行真实工具案例，保留同样的执行证据。
