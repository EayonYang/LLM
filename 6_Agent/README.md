# 从两个乘法 Agent 看懂 Agent：代码对照与开发笔记

## 子项目导航

| 入口 | 适合观察的行为 |
| --- | --- |
| [Agent_from_zero](Agent_from_zero/main.py) · [本地交互图](agent-business-map.html) | 用 MockModel 提出动作，真实执行乘法。交互图下载后用浏览器打开。 |
| [最简循环](ToolAgent-simple/main.py) → [ToolAgent](ToolAgent/README.md) → [ReActAgent](ReActAgent/README.md) | 从简单循环过渡到协议解析、输入校验、重试与终止 |
| [LangChain 与 LangGraph](Agent_LangChain/README.md) | 同一乘法工具的两种编排、连续调用、暂停和恢复 |
| [Skill 与 MCP](Skill_MCP/README.md) · [远程示例](Skill_MCP_simple/README.md) | 对比提示规范、本地函数与跨进程工具 |
| [mini-SWE-agent 中文学习指南](mini-swe-agent-main/README.md) | 上游源码阅读与离线轨迹分析 |

以下为阶段性对照笔记，行号以当时版本为准。

> 后续动手学习：[Skill 与 MCP 最小实践](Skill_MCP/README.md)。在复用 ToolAgent 原有代码的基础上，新增一个 Skill、真实 MCP 服务端与客户端，并用本地调用和跨进程调用对照理解二者。

> 后续实现更新：ReActAgent 已在本文的对照基线之后增加“Action 前必须有简短 Thought”的校验、提取与记录，并将默认问题改为 37×12。最新运行过程与逐处修改说明见 [ReActAgent README](ReActAgent/README.md)。本文下面保留修改前的对照记录，因此“Thought 可选、未解析”及原代码行号描述的是更新前的版本。

本文以当前目录中的两个独立项目为主线，先追踪 `37 × 12`，再讨论其他架构。重点是把每个概念放回具体文件、参数和调用位置。

代码与资料核对日期：2026-11-29。本次只新增本文档，没有修改 Python 文件。文中的代码片段用于定位和解释现有逻辑；标为“伪代码”或“扩展示例”的部分不代表当前项目已经实现。

先回答最容易困惑的问题：**两个核心循环确实很相似。当前最直接的差异是工具交互协议、提示词和消息回填方式；ReAct 的方法含义则是把推理、行动和外部反馈连接起来。不能只凭类名或 `Thought:` 标签判断一个系统是否实现了充分的 ReAct 行为。**

这次实跑两个项目的 `37 × 12`，均得到 `444`，都是两次模型调用、一次真实工具执行。ReAct 的真实输出没有 `Thought:`。它的提示词允许省略 Thought，解析器也没有提取、校验或单独保存 Thought。因此，当前项目适合用来学习 **ReAct 风格的文本动作—观察循环**；这条成功的乘法轨迹本身，不能证明模型展示了论文中的显式推理过程。

## 阅读路线

- [1. 先建立一张业务与文件对应图](#part-1)
- [2. 两个 Agent.py 逐段对照](#part-2)
- [3. 用 37×12 追踪全部参数](#part-3)
- [4. Thought、Action、Observation 究竟在哪里](#part-4)
- [5. 从现有代码理解基础知识](#part-5)
- [6. 所有 Agent 共用的开发核心](#part-6)
- [7. 用同一组问题比较不同架构](#part-7)
- [8. 架构模式与开发框架的区别](#part-8)
- [9. 如何复用、迁移与逐步工程化](#part-9)
- [10. 当前实现能保证什么，还缺什么](#part-10)
- [11. 阅读架构教程时需要校准的认识](#part-11)
- [12. 建议的学习练习与参考资料](#part-12)

第一次读，先读第 1～4 节；准备自己迁移项目时，再读第 6～10 节。

<a id="part-1"></a>
## 1. 先建立一张业务与文件对应图

### 1.1 这两个项目各自可以独立运行

```text
6_Agent/
├── README.md                 ← 本文
├── ToolAgent/
│   ├── main.py               ← 组装实例、写业务提示、提出问题
│   ├── Agent.py              ← 原生工具格式的解析与循环
│   ├── Model.py              ← 加载聊天模型，生成文字
│   ├── Environment.py        ← 注册工具、按名字找到工具、统一结果
│   ├── Tools.py              ← 工具说明、参数检查、真实乘法函数
│   ├── Memory.py             ← 保存本次会话消息
│   └── tests/                ← 循环与错误边界的验证
└── ReActAgent/
    ├── main.py               ← 同样直接组装，增加文本格式提示与示例
    ├── Agent.py              ← 解析 Action / Final Answer，回填 Observation
    ├── Model.py              ← 与 ToolAgent 中的文件内容相同
    ├── Environment.py        ← 与 ToolAgent 中的文件内容相同
    ├── Tools.py              ← 与 ToolAgent 中的文件内容相同
    ├── Memory.py             ← 与 ToolAgent 中的文件内容相同
    └── tests/
```

这里列出核心文件，省略了各项目已有的说明、依赖和改动记录。两个目录没有互相导入；四个公共职责文件是独立副本，目前内容完全一致。

### 1.2 把“请用工具计算 37×12”放进去

```mermaid
sequenceDiagram
    participant Main as main.py
    participant Agent as Agent.py
    participant Memory as Memory.py
    participant Model as Model.py / LLM
    participant Env as Environment.py
    participant Tool as Tools.py / Tool
    participant Fn as Tools.py / multiply
    Main->>Agent: run("请用工具计算 37 乘以 12")
    Agent->>Memory: add(用户问题)
    Agent->>Memory: snapshot()
    Memory-->>Agent: messages
    Agent->>Model: generate(messages, tools 或 None)
    Model-->>Agent: 工具请求文字
    Note over Agent: parse_response(text) 得到 name、arguments
    Agent->>Memory: add(模型的工具请求)
    Agent->>Env: step({name: multiply, arguments: {a:37,b:12}})
    Env->>Tool: invoke({a:37,b:12})
    Note over Tool: MultiplyArgs 检查参数
    Tool->>Fn: multiply(a=37.0,b=12.0)
    Fn-->>Tool: {value:444.0}
    Tool-->>Env: {value:444.0}
    Env-->>Agent: {ok:true,current_res:{value:444.0}}
    Agent->>Memory: add(真实工具结果)
    Agent->>Memory: snapshot()
    Agent->>Model: generate(包含工具结果的 messages, tools 或 None)
    Model-->>Agent: 最终答案
    Agent-->>Main: {status:completed,answer:...,steps:2,tool_calls:1}
```

图中最重要的分工：**模型提出“请调用 multiply”；Python 程序才真正执行 `a * b`。** 工具名称与参数是模型生成的，乘法结果来自真实函数。

ReAct 的工具说明已提前写入系统消息，所以第二个参数传 `None`；这不表示模型看不到工具说明。

### 1.3 Environment、Memory、上下文各是什么

在当前项目中：

- `Environment` 是工具管理与执行边界，里面有可调用的工具对象。
- `Memory` 保存系统规则、用户问题、模型回复、工具结果等消息。
- 模型这一次的“上下文”是消息经过聊天模板处理后的输入，工具说明也可能由模板加入。

所以，`Environment` 不等于上下文。模型也不会直接拿到 Python 的 `environment`、`memory` 或 `multiply` 对象；它读到的是它们提供的文字、结构化说明，以及模板编码后的 token。

<a id="part-2"></a>
## 2. 两个 Agent.py 逐段对照

下面的行号对应本次核对的文件。后续自己修改代码后，行号可能变化，方法名仍可用来定位。

### 2.1 先看总体对照

| 段落 | ToolAgent | ReActAgent | 对业务的影响 |
| --- | --- | --- | --- |
| 保存依赖与预算 | [构造方法](ToolAgent/Agent.py#L17) | [构造方法](ReActAgent/Agent.py#L16) | 相同：接收 model、environment、memory |
| 解析模型输出 | [parse_response](ToolAgent/Agent.py#L41) | [parse_response](ReActAgent/Agent.py#L40) | 核心差异：标签 JSON 与 Action 文本 |
| 统一运行结果 | [finish](ToolAgent/Agent.py#L88) | [finish](ReActAgent/Agent.py#L105) | 相同的普通字典接口 |
| 加入用户问题 | [run 开始](ToolAgent/Agent.py#L98) | [run 开始](ReActAgent/Agent.py#L115) | 相同：保留已有消息，追加本次问题 |
| 准备模型输入 | [messages 与 tools](ToolAgent/Agent.py#L104) | [messages 与 tools](ReActAgent/Agent.py#L121) | 原生模板接收 tools；文本 ReAct 传 None |
| 调用模型 | [generate](ToolAgent/Agent.py#L109) | [generate](ReActAgent/Agent.py#L127) | 使用同一个 Model 接口 |
| 格式修复 | [解析与重试](ToolAgent/Agent.py#L119) | [解析与重试](ReActAgent/Agent.py#L137) | 流程相同，修复提示不同 |
| 保存模型回复 | [memory.add(turn)](ToolAgent/Agent.py#L139) | [保存原文](ReActAgent/Agent.py#L158) | 保存的消息结构不同 |
| 判断结束 | [无工具请求则结束](ToolAgent/Agent.py#L141) | [Final Answer 对应结束](ReActAgent/Agent.py#L164) | 都转成“没有 tool_calls”这个内部判断 |
| 执行工具 | [environment.step](ToolAgent/Agent.py#L148) | [environment.step](ReActAgent/Agent.py#L171) | 基本相同，真实乘法没有更换 |
| 记录轨迹 | [trace.append](ToolAgent/Agent.py#L164) | [trace.append](ReActAgent/Agent.py#L187) | 相同的工具请求与结果记录 |
| 回填工具结果 | [role=tool](ToolAgent/Agent.py#L173) | [Observation 文本](ReActAgent/Agent.py#L195) | 两份循环中另一处关键差异 |
| 达到预算则停止 | [tool_limit / step_limit](ToolAgent/Agent.py#L185) | [tool_limit / step_limit](ReActAgent/Agent.py#L207) | 相同：停止不等于任务成功 |

### 2.2 构造方法：先把可以复用的东西交给 Agent

两边都保存：

```python
self.model = model                  # 生成下一步回复
self.environment = environment      # 执行工具请求
self.memory = memory                # 保存会话
```

这三行的价值是让 Agent 编排流程，而不负责加载权重或编写乘法。把乘法换成查订单，Agent 不必知道查订单的 SQL 或 HTTP 请求怎么写。

预算也相同，但含义不同：

- `max_steps`：最多调用几次模型；格式错误后的重试也占一次。
- `max_tool_calls`：最多允许几次进入工具执行边界的尝试。
- `max_parse_retries`：连续格式错误时，最多追加几次修复提示；一次成功解析后会清零。

这里一次 `step` 指一次模型轮次。第一步可以调用工具，第二步只生成最终回答；它不等于“一次完整业务任务”，也不一定等于“一次工具执行”。

### 2.3 parse_response：两种外部格式，转成同一个内部结构

ToolAgent 期待：

```text
<tool_call>
{"name":"multiply","arguments":{"a":37,"b":12}}
</tool_call>
```

ReActAgent 期待：

```text
Action: multiply
Action Input: {"a":37,"b":12}
```

解析后，两边都得到类似的普通字典：

```python
{
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "本次由 Python 生成的调用编号",
            "type": "function",
            "function": {
                "name": "multiply",
                "arguments": {"a": 37, "b": 12},
            },
        },
    ],
}
```

**这个统一结构，才是执行部分可以基本不变的直接原因。** 工具执行不需要关心原文用了尖括号还是 `Action:`。

两边还有三个实际区别：

1. ToolAgent 的解析器可以收集同一回复里的多个工具请求；当前执行代码会依次执行，并没有并行调度。
2. ReActAgent 将回复分成 Action 分支和 Final Answer 分支；动作分支只接收一个 Action，参数之后不允许再附加其他输出。
3. ReActAgent 会拒绝模型输出中的行首 `Observation:`，以及原生 `<tool_call>` 格式。这是格式边界检查，不是对工具内容的全面安全验证。

### 2.4 模型输入：差异不只在 Agent.py

ToolAgent 在每轮调用前执行：

```python
messages = self.memory.snapshot()
tools = self.environment.schemas()
text = self.model.generate(messages, tools)
```

`Model.py` 把工具说明放入 `apply_chat_template(..., tools=tools)`，由当前模型的工具模板组织输入。

ReActAgent 每轮执行：

```python
messages = self.memory.snapshot()
tools = None
text = self.model.generate(messages, tools)
```

但在 [ReActAgent/main.py](ReActAgent/main.py#L23)，工具说明已经序列化并放入系统提示。随后又加入四条 `2×3` 的示例消息，演示“输出动作就停下，等待程序提供观察，再回答”。

所以，切换当前两种策略时，需要配合修改的地方是 **`Agent.py` 和 `main.py` 中的提示及组装**。四个基础模块可以保持原样。仅仅更换类名，不改变提示和消息协议，可能导致模型继续输出另一种格式。

### 2.5 保存模型回复：内部统一，不代表历史消息相同

ToolAgent 将解析得到的 `turn` 存入历史：

```python
self.memory.add(turn)
```

这里有结构化的 `tool_calls`，后续聊天模板可以识别它。

ReActAgent 保存原始文字：

```python
assistant_message = {
    "role": "assistant",
    "content": text,
}
self.memory.add(assistant_message)
```

因此，如果未来模型真的输出了可选的 `Thought:`，它会作为原文的一部分保留在 Memory 中。但当前代码不会把它单独放进 `turn["thought"]` 或 `trace["thought"]`；这些字段目前不存在。

### 2.6 执行工具：这里就是两边共用的业务核心

两边都包含：

```python
toolcall = call["function"]
observation = self.environment.step(toolcall)
```

后面的实际调用链都是：

```text
Environment.step(toolcall)
  → self.tools["multiply"]
  → Tool.invoke({"a":37,"b":12})
  → MultiplyArgs.model_validate(...)
  → checked_args.model_dump()
  → self.function(**values)
  → multiply(a=37.0,b=12.0)
  → {"value":444.0}
```

真正产生 `444.0` 的一行在 [Tools.py 的 multiply](ToolAgent/Tools.py#L46)：

```python
return {"value": a * b}
```

ReAct 并没有发明另一套乘法执行机制。它改变的是模型如何提出动作、读回结果并决定下一步。

### 2.7 回填结果：两种“送回模型”的方式

ToolAgent 保存原生工具消息：

```python
message = {
    "role": "tool",
    "name": toolcall["name"],
    "tool_call_id": call["id"],
    "content": json.dumps(observation, ensure_ascii=False),
}
self.memory.add(message)
```

ReActAgent 保存文本观察：

```python
observation_text = json.dumps(observation, ensure_ascii=False)
message = {
    "role": "user",
    "content": "Observation: " + observation_text,
}
self.memory.add(message)
```

这里 `role="user"` 是当前文本协议借用的消息通道，表示“给模型新的外部输入”；它并不意味着结果来自人类用户。`Observation:` 前缀由 Agent 添加，里面的数据来自 Environment。

两种方式都必须再进行下一次 `generate()`，模型才能读到结果。`memory.add()` 自身不会触发推理，也不会训练或更新模型参数。

### 2.8 判断完成：当前两边都采用简单的终止条件

ToolAgent 没有解析出工具请求时，将剩余文字视为答案。ReActAgent 解析到 `Final Answer:` 后，生成空 `tool_calls`，于是也走到同样的结束分支。

因此，`status="completed"` 的准确意思是：**模型按当前协议结束了本次流程。** 它没有自动证明答案正确、确实先调用过工具，或所有业务要求都已满足。业务成功要另设验证标准。

<a id="part-3"></a>
## 3. 用 37×12 追踪全部参数

### 3.1 本次实际核验的范围

两边都使用当前 `Model.py` 和本地已缓存的 `Qwen/Qwen2.5-0.5B-Instruct`，在 CPU 上推理，没有下载权重。

ToolAgent 的 `main.py` 默认问题就是 `37×12`。ReActAgent 的默认问题仍是 `19×23`；本次核验只在运行进程里把传给 `run()` 的问题换成 `37×12`，保留其真实系统提示、四条示例和执行代码，文件没有修改。

下面保留实际输出文字，省略加载权重的进度、空白差异和随机生成的调用编号。这是一次成功样本，不代表小模型每次都一定成功。

### 3.2 第一次 generate：模型申请工具

| 项目 | ToolAgent | ReActAgent |
| --- | --- | --- |
| 真实问题 | 请用工具计算 37 乘以 12。 | 请用工具计算 37 乘以 12。 |
| 工具说明来源 | `environment.schemas()` → 聊天模板的 tools 参数 | `main.py` → 系统提示中的工具说明 |
| 输入历史 | 系统提示＋当前问题 | 系统提示＋四条格式示例＋当前问题 |
| 解析后工具名 | `multiply` | `multiply` |
| 解析后参数 | `{"a":37,"b":12}` | `{"a":37,"b":12}` |

ToolAgent 第一步真实输出：

```text
<tool_call>
{"name": "multiply", "arguments": {"a": 37, "b": 12}}
</tool_call>
```

ReActAgent 第一步真实输出：

```text
Action: multiply
Action Input: {"a":37,"b":12}
```

此时 `444` 还没有由工具产生。模型输出的只是调用请求。

### 3.3 parse_response：把文字变成 Python 可以处理的数据

两边都把请求整理为：

```python
toolcall = {
    "name": "multiply",
    "arguments": {
        "a": 37,
        "b": 12,
    },
}
```

调用编号由 `uuid4().hex` 在程序中生成，用来标识这一笔请求；不是模型生成的答案，也不参与乘法。

### 3.4 Environment → Tool → 函数：真实执行发生在这里

对应 [Environment.step](ToolAgent/Environment.py#L24) 和 [Tool.invoke](ToolAgent/Tools.py#L28)：

```python
# Environment.step 中：通过注册表找到那个 Tool 对象。
current_tool = self.tools["multiply"]

# Environment 将参数字典交给包装器。
current_res = current_tool.invoke({"a": 37, "b": 12})
```

包装器内部的等价过程是：

```python
# MultiplyArgs 检查 a、b 是可接受的有限数值，没有多余字段。
checked_args = MultiplyArgs.model_validate({"a": 37, "b": 12})

# 字段定义是 float；这里的整数会得到 37.0、12.0。
values = checked_args.model_dump()

# 注册时保存的是 multiply 函数本身。
current_res = multiply(**values)

# 等价于 multiply(a=37.0, b=12.0)。
# current_res == {"value": 444.0}
```

Environment 再包装成功状态：

```python
observation = {
    "ok": True,
    "current_res": {
        "value": 444.0,
    },
}
```

到这里，结果来自可定位的 Python 计算。下一步是把它写成 JSON 文字放回消息历史。

### 3.5 Observation 被加入历史，而后才有第二次模型调用

两边送回的结果内容相同：

```json
{"ok": true, "current_res": {"value": 444.0}}
```

差别在外层消息。ToolAgent 用 `role="tool"` 和 `tool_call_id`；ReActAgent 用 `role="user"` 和 `Observation:` 前缀。

第二轮的 `snapshot()` 会包含这条新消息。模型不需要“记住上一轮程序的局部变量”，因为程序已把相关结果重新提供给它。

第二次模型真实输出：

```text
ToolAgent：
计算结果为：444.0

ReActAgent：
Final Answer: 37 乘以 12 等于 444。
```

ReAct 解析器去掉 `Final Answer:` 后，把后面的中文作为 `answer` 返回。

### 3.6 整个会话的消息顺序

ToolAgent 的本次新会话：

```text
system     规则
user       请用工具计算 37 乘以 12
assistant  content=""，tool_calls=[multiply(37,12)]
tool       {"ok":true,"current_res":{"value":444.0}}
assistant  计算结果为：444.0
```

ReActAgent 的本次新会话：

```text
system     规则与可用工具说明
user       2×3 的示例问题                         ┐
assistant  Action: multiply / Action Input: ...  │ 四条格式示例
user       Observation: ...value=6...            │ 由 main.py 预先写入
assistant  Final Answer: ...6...                 ┘
user       请用工具计算 37 乘以 12
assistant  Action: multiply / Action Input: {"a":37,"b":12}
user       Observation: {"ok":true,"current_res":{"value":444.0}}
assistant  Final Answer: 37 乘以 12 等于 444。
```

示例里的 `6` 是开发者事先提供的教学内容；本次 `444.0` 才来自实际工具执行。示例消息不计入本次 `steps` 和 `tool_calls`。

### 3.7 返回 main.py 的结果

两边这次的共同结果可概括为：

```python
{
    "status": "completed",
    "answer": "各自的最终回答文字",
    "steps": 2,
    "tool_calls": 1,
    "trace": [
        {
            "step": 1,
            "call_id": "本次调用编号",
            "tool": "multiply",
            "arguments": {"a": 37, "b": 12},
            "observation": {
                "ok": True,
                "current_res": {"value": 444.0},
            },
        },
    ],
}
```

这里 `trace` 记录工具事件，没有记录完整模型输入、全部原始输出、Thought、耗时或 token 使用量。不要把它理解成完整推理日志。

<a id="part-4"></a>
## 4. Thought、Action、Observation 究竟在哪里

### 4.1 先区分“谁写说明”与“谁产生这次的数据”

| 内容 | 谁规定它的形式 | 本次由谁产生 | 当前代码中的位置 |
| --- | --- | --- | --- |
| 可用工具说明 | 开发者定义参数与用途 | `Tool.schema()` 生成说明字典 | `Tools.py` → `Environment.schemas()` |
| Thought | 开发者可在提示中要求简短说明 | 如果输出，是 LLM 生成的文字 | `main.py` 允许；`Agent.py` 未单独解析 |
| Action | 提示词或模型工具模板规定格式 | LLM 选择工具名、生成参数 | `Model.generate()` 返回后由解析器识别 |
| 工具执行 | 开发者编写真实函数 | Python 程序执行 | `Environment.step()` → `Tool.invoke()` → `multiply()` |
| Observation 的数据 | Environment 的返回约定 | 真实工具结果或执行边界产生的错误 | `Environment.py`；预算错误由 `Agent.py` 产生 |
| `Observation:` 前缀 | 文本 ReAct 协议 | `Agent.py` 拼接 | ReActAgent 的结果回填段 |
| Final Answer | 提示词规定结束形式 | LLM 根据可见上下文生成 | 第二轮 `generate()`，再经解析器提取 |
| 调用编号 | 程序的关联规则 | Python 的 `uuid4()` | 两边的 `parse_response()` |

“Action”可以指模型提出的动作，也可以泛指随后发生的执行。看代码时最好拆成两步：**模型申请动作 → 程序检查并执行动作**，这样不会误以为模型已经运行了函数。

### 4.2 当前项目中没有独立的 Thought 实现

在 [ReActAgent/main.py](ReActAgent/main.py#L39) 可以看到：

```text
A short Thought: line is optional.
```

但是 `parse_response()` 没有搜索 `Thought:`，也没有要求它出现。当前的四条示例同样没有 Thought。因此，本次直接输出 Action 完全符合现有提示和解析规则。

另外，`Model.py` 中的 `enable_thinking=False` 是交给聊天模板的参数，具体作用取决于模型与模板；它与这里自定义的 `Thought:` 文本协议是两个问题。不能仅凭这个变量名推断当前是否实现了 ReAct。

为了帮助阅读，可以写出下面这个**教学示例**，但它不是本次实跑输出：

```text
Thought: 这个问题需要乘法工具，先申请计算，再根据工具结果回答。
Action: multiply
Action Input: {"a":37,"b":12}
```

程序执行工具以后再提供：

```text
Observation: {"ok":true,"current_res":{"value":444.0}}
```

下一轮模型再给出答案。不能让同一次模型输出中的自编 `Observation: 444` 冒充真实执行结果。

可见的 Thought 是一种对外说明或推理轨迹，不能视为模型内部计算过程的完整、可靠记录；它写得有条理，也不能代替真实工具证据和任务验证。

### 4.3 那么 ReAct 的方法含义是什么

ReAct 原始工作研究的是把推理轨迹与行动交替组织，让外部反馈帮助更新后续决策；并非仅给工具请求换一个名字，也不要求每一次行动前都输出长篇推理。原始项目也讨论了稀疏推理轨迹。[ReAct 原始项目](https://react-lm.github.io/)

放回你的代码，可以分成三层来看：

1. **流程骨架**：调用模型 → 执行动作 → 回填结果 → 再调用模型。两边都有。
2. **交互格式**：`tool_calls`，或者 `Action / Action Input / Observation / Final Answer`。两边不同。
3. **解决问题的方法**：是否利用实际观察来调整判断、继续收集信息或修正动作。这需要观察多步任务中的行为，不能只看格式。

当前 ReAct 项目把第二层显式做成了文本协议，并具备第一层反馈循环；本次样本没有展示独立的 Thought。**它没有比 ToolAgent 多出一个隐藏的“推理引擎”。**

### 4.4 为什么只用乘法，不容易看出策略差异

`37×12` 只有一次明确的工具选择，正确路径基本就是“乘法 → 结果 → 回答”。它很适合验证调用链，却不足以证明复杂规划、反思或动态决策能力。

更能观察反馈作用的扩展任务是：

```text
先查询一件商品的实时单价和数量，计算总价。
如果库存不足，就查找替代商品，再重新计算。
```

模型事先不知道库存，所以必须读 Observation 后决定下一步。若无论查询结果是什么，都机械调用同一组工具，就没有充分利用反馈。

对你当前的乘法项目，也可以逐步观察“工具不存在”“参数不合法”时，模型是否能读到错误并改正。这里暂不增加工具或修改代码。

只用已有 multiply，也能设计一个更长的练习：“先算 37×12，再把真实结果乘以 2”。下面是期望的流程示意，并非本次实跑记录：

| 模型轮次 | 动作或回答 | 程序产生的观察 |
| --- | --- | --- |
| 1 | 申请 `multiply(37,12)` | `value=444.0` |
| 2 | 读取上一条结果，再申请 `multiply(444.0,2)` | `value=888.0` |
| 3 | 根据两次结果给出答案 | 不再调用工具 |

两种现有循环都能承载这种交互。更有价值的检查是第二次请求是否真正利用上一条结果，而非是否打印了三个英文标签。

### 4.5 ReAct 与 Function Calling 可以同时使用

二者回答的问题不同：

- ReAct：怎样把推理、行动和观察组织成解决问题的过程？
- Function Calling：模型怎样表达一个可被程序识别的工具请求？

所以，一个采用原生工具调用的 Agent，也可以按 ReAct 的方法工作。反过来，文本 ReAct 也需要一个工具执行器；`Action:` 文字不会自己执行函数。

当前项目中的名称可以更精确地读为：

```text
ToolAgent   = 使用当前 Qwen 工具模板的单 Agent 工具循环
ReActAgent  = 使用文本 ReAct 风格协议的单 Agent 工具循环
```

这里的“原生”指使用模型支持的工具模板，不是操作系统原生函数调用，也不代表直接获得某个云 API 的结构化返回。当前 `Model.generate()` 两边返回的都是字符串。

<a id="part-5"></a>
## 5. 从现有代码理解基础知识

### 5.1 一个乘法请求经过四种不同的“东西”

| 名称 | 乘法中的具体内容 | 作用 |
| --- | --- | --- |
| 工具说明 | “multiply 接受 a、b 两个数，计算乘积” | 告诉模型可以申请什么 |
| 工具请求 | `{"name":"multiply","arguments":{"a":37,"b":12}}` | 表示这次想做什么 |
| 工具实现 | `def multiply(a, b): ...` | 真正完成业务计算 |
| 工具观察 | `{"ok":true,"current_res":{"value":444.0}}` | 告诉模型实际发生了什么 |

不要把它们都叫成“工具”。说明不等于请求，请求不等于执行，执行结果也不等于最终自然语言答案。

### 5.2 为什么需要 Tool 包装器

裸函数只知道“给我 a、b，我返回乘积”。Agent 还需要知道：

- 它叫什么名字，什么时候适合使用？
- 参数要求是什么，收到不合法参数怎么办？
- 怎样以统一方式调用它？

当前 `Tool` 将这些信息放在一起。`Environment` 负责从工具柜中找到正确工具，`Tool.invoke()` 负责检查参数并交给真实函数，`multiply()` 只负责计算。

```text
Environment：根据名字找到工具
Tool：说明工具、检查参数、统一调用入口
multiply：执行具体业务
```

只有一个乘法函数时，直接调用也能工作。包装器的价值在于未来添加搜索、读文件、查订单等工具时，Agent 仍然只需调用统一的 `invoke(arguments)`。

`invoke`、`run`、`step` 都是开发者选择的方法名，没有规定每个工具必须再写一层 `run()`。**当前真正的业务入口是普通函数 `multiply()`，不存在必须经过的 `Tool.run()`。**

### 5.3 没有 from Tools import *，为什么仍能执行函数

因为函数对象在组装时已被传进来了：

```python
# Tools.py 中注册：function 保存函数对象，不是函数名字符串。
multiply_tool = Tool(
    name="multiply",
    description="计算两个数字的乘积。",
    arguments=MultiplyArgs,
    function=multiply,
)
```

`main.py` 调用 `tool_list()` 得到对象，再交给 `Environment(tools)`。Environment 建立 `self.tools[tool.name] = tool` 的注册表。

随后 `self.function(**values)` 就能调用此前保存的函数。`**values` 将 `{"a":37.0,"b":12.0}` 展开成关键字参数 `a=37.0, b=12.0`。

工具名用于查注册表；函数引用用于真正调用。两者通过注册信息关联起来，而不是靠运行时搜索同名 Python 函数。当前没有 `eval()`，也不会根据任意字符串执行 Python 代码。

### 5.4 BaseModel：先用“参数检查表”来理解

`Tools.py` 中的 `MultiplyArgs` 可以看成一张可执行的检查表：

```python
class MultiplyArgs(BaseModel):
    # 当前文件还配置了严格检查、禁止额外字段、禁止 NaN/Infinity。
    a: float
    b: float
```

`BaseModel` 是 Pydantic 提供的基类。继承以后，参数类就能使用校验、导出数据和生成 JSON Schema 等功能；它与 LLM 的 `Model` 类没有关系。

这几个方法放在乘法中理解就够了：

| 方法 | 直观含义 | 乘法中的用途 |
| --- | --- | --- |
| `model_json_schema()` | 把检查表写成机器可读的说明书 | 生成给模型看的 a、b 字段要求 |
| `model_validate(data)` | 按检查表验收一份输入 | 校验本次 `{"a":37,"b":12}` |
| `model_dump()` | 把验收后的对象变回字典 | 得到可传给函数的参数 |
| `model_dump_json()` | 把验收后的对象导出为 JSON 字符串 | 适合需要直接发送文字的场景；当前 Tool.invoke 没用它 |

注意三个相近的名字：`model_json_schema()` 输出的是**格式说明**，`model_dump()` 输出的是**数据字典**，`model_dump_json()` 输出的是**数据的 JSON 文字**。[Pydantic 模型文档](https://docs.pydantic.dev/latest/concepts/models/)

例如，当前严格参数配置下，`{"a":"37","b":12}` 中的数字字符串会被拒绝；`{"a":37,"b":12}` 可以接受，导出的 float 字段为 `37.0` 和 `12.0`。工具代码必须实际调用校验方法，检查才会发生。

### 5.5 @dataclass：替你写装配信息的初始化方法

当前 `Tool` 有 `name`、`description`、`arguments`、`function` 四个字段。标准库的 `@dataclass` 会根据字段生成 `__init__` 等方法，于是可以直接 `Tool(name=..., function=...)`。

普通 dataclass 通常不会仅因字段上写了类型，就自动校验传入值。当前参数的严格检查来自 `MultiplyArgs.model_validate()`，不是 `@dataclass`。[Python dataclasses 文档](https://docs.python.org/3/library/dataclasses.html)

| 需求 | 当前选择 | 原因 |
| --- | --- | --- |
| 保存程序内部的工具配置和函数引用 | `@dataclass Tool` | 方便构造、访问这些字段 |
| 检查模型生成的参数 | `MultiplyArgs(BaseModel)` | 需要运行时校验和 JSON Schema |
| 表示当前工具请求和结果 | 普通字典 | 结构少、直观，现有解析器和 Environment 已有检查 |

它们不是互斥的“高级”和“低级”写法，也不是所有内部对象必须用 dataclass、所有外部对象必须用 BaseModel。根据需要选择即可。

以前的 `ToolCall() takes no arguments`、`RunResult() takes no arguments`，本质是类没有能接收这些字段的初始化方法。仅在普通类中写 `name: str`，不会自动产生 `__init__(name=...)`；需要自己写初始化方法，或使用 dataclass / BaseModel 等生成机制。当前版本用普通字典承接这些数据，减少了学习时必须理解的类。

### 5.6 schema 是什么，为什么目前不用 schema.py

Schema 可以先理解为“双方同意的数据长相”。它不是某个固定文件名。

当前已经有三种数据约定：

1. 工具说明：`name`、`description`、`parameters`。
2. 工具请求：`name`、`arguments`。
3. 工具结果：`ok`、`current_res` 或 `error`。

而且参数定义同时用于“生成说明”和“执行前检查”：

```text
MultiplyArgs
  ├── model_json_schema() → 告诉模型参数要求
  └── model_validate()    → 检查实际收到的参数
```

这才是统一定义发挥作用的地方。模型看到说明并不保证一定遵守；执行前的校验仍然必要。

当多个模块都反复定义同一种消息或结果，独立的 `schemas.py` 才可能帮助集中维护类型。导入统一类型并实际使用它，后续模块才能受益；仅创建这个文件，不会自动改变其他文件的行为。

例如，将来可以统一 `ToolRequest`，让解析器产出它，Environment 接收它。但这是进一步的重构选择，当前少量字典还清楚时，不需要为“工程化”先增加文件。

### 5.7 protocol 文件与 MCP 不是一回事

Python 中的 `typing.Protocol` 可以描述“这个对象应该有哪些方法”，例如约定模型有 `generate(messages, tools)`。它主要服务于接口说明和静态类型检查；不会自动加载模型、转换消息或实现运行时参数校验。

当前两个 Agent 直接使用约定好的同名方法，也能实现替换。等到模型提供方、工具来源很多，接口容易误用时，再考虑增加 Protocol。

MCP 则是应用与工具/上下文服务之间的通信协议，涉及客户端、服务端和传输，采用 JSON-RPC 等规范。它可以接入本机进程或远端服务。当前 `Tool.invoke()` 是同一进程里的函数调用，**不是 MCP**。[MCP 架构文档](https://modelcontextprotocol.io/docs/learn/architecture)

未来可以在 Environment 后面增加 MCP 适配器，再把返回值整理成当前 Observation 格式；上层循环仍可复用。但接入服务、发现工具和转换数据需要实际实现。

### 5.8 模型为什么会输出工具请求

LLM 不会看到 Python 函数后就自动获得执行能力。一般要满足这些条件：

1. 所选模型具备足够的指令遵循或工具调用能力。
2. 用它适配的聊天模板或提示，提供工具用途、参数和输出格式。
3. 生成的内容由程序解析成工具请求。
4. 程序执行，再把真实结果交回模型。

当前 ToolAgent 走模型支持的工具模板；ReActAgent 走显式文本提示和示例。它们不是“所有 LLM 都天然保证正确”的能力。不同模型或服务也不一定输出 `<tool_call>`；有的 API 直接返回结构化字段，另一些模型需要自行解析文字。[Transformers 工具调用说明](https://huggingface.co/docs/transformers/main/chat_extras)

因此，换模型时要核对：聊天模板、输出协议、参数是字典还是 JSON 字符串、工具结果角色和调用编号规则。不能只换权重路径，就假定旧解析器仍通用。Qwen 官方也针对具体模型讨论了工具模板选择。[Qwen Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html)

### 5.9 Memory、State、Context、Embedding 别混在一起

| 概念 | 当前项目里的例子 | 不应误以为 |
| --- | --- | --- |
| Memory | `self.msg` 中的会话消息 | 模型权重被更新了 |
| State，运行状态 | step、tool_count、trace、当前任务结果 | 所有状态都必须转成对话文字 |
| Context，上下文 | 本轮真正送给模型的系统提示、历史、结果、工具说明 | Environment 对象本身 |
| 长期记忆 | 当前没有实现；可由数据库或文件保存并按需取回 | 一个 list 自动实现长期记忆 |
| Embedding | 将文本编码成向量，用于相似度检索等 | 负责生成 Action 和自然语言答案的聊天模型 |

你最初指定的 `Qwen/Qwen3-Embedding-0.6B` 适合放到知识检索能力中，不能直接当成当前指令聊天模型的等价替换。它的主要用途是文本表示与检索；当前两个项目做决策和生成回复的是 Qwen2.5 Instruct。[Qwen3-Embedding 官方模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

<a id="part-6"></a>
## 6. 所有 Agent 共用的开发核心

### 6.1 先问：谁负责决定下一步

可以先用三个问题判断一个实现的核心：

1. **看到什么？** 本轮输入包含哪些规则、任务、状态和证据？
2. **能做什么？** 可用工具是什么，参数和权限边界是什么？
3. **谁决定继续还是停止？** 是预先写好的程序规则，还是模型根据当前观察选择？

模型负责提出决策；运行程序负责检查、执行、记录并落实边界。即使让模型选择下一步，也不等于让它决定所有权限、预算和执行规则。

### 6.2 将两个 Agent 压缩成同一段伪代码

以下故意省略了两边已有的错误与预算处理，只用于理解，不要直接替换现有实现：

```python
def run(question):
    memory.add(用户问题)

    while 还有预算:
        messages = memory.snapshot()
        text = model.generate(messages, 工具说明或None)
        turn = parse_response(text)
        memory.add(模型本轮回复)

        if turn没有工具请求:
            return 最终回答

        for call in turn["tool_calls"]:
            toolcall = call["function"]
            observation = environment.step(toolcall)
            memory.add(按当前协议编码的observation)

    return 预算耗尽
```

最关键的闭环是最后一次 `memory.add(observation)` 连回下一轮 `model.generate()`。如果没有回填，模型不知道真实结果；如果没有下一轮调用，模型也不会自动读到新增消息。

### 6.3 三个“合同”决定能否复用

这里的合同就是稳定的输入输出约定，不要求先写成新文件。

| 边界 | 当前约定 | 复用价值 |
| --- | --- | --- |
| Agent ↔ Model | `generate(messages, tools=None) → str` | 替换加载与推理实现时，尽量保留调用方式 |
| Agent ↔ Environment | `step({name, arguments}) → dict` | 替换具体工具时，尽量保留结果格式 |
| Agent ↔ Memory | `add(message)`、`snapshot()` | 更换保存方式时，保留基本交互方式 |

还要关注数据语义：两个模型即使都返回 `str`，字符串格式也可能不同；两个工具即使都返回 `dict`，字段含义也可能不同。仅有相同方法名还不够。

### 6.4 分清“业务变了”与“策略变了”

| 变化 | 例子 | 通常从哪里改起 |
| --- | --- | --- |
| 问题变了 | 37×12 → 19×23 | `main.py` 的 question |
| 工具能力变了 | 乘法 → 查询订单 | `Tools.py` 的函数、参数类与注册信息 |
| 行为要求变了 | 必须用工具；回答要带来源 | `main.py` 的系统提示，加上必要的程序验证 |
| 交互协议变了 | 原生工具格式 → 文本 ReAct | `Agent.py` 的解析与回填，配合 `main.py` 提示 |
| 控制策略变了 | 每步决定 → 先规划再执行 | `Agent.py` 的状态和流转，可能增加计划状态 |
| 推理后端变了 | 本地 Transformers → 模型服务 | `Model.py` 适配，核对消息与请求格式 |
| 运行方式变了 | 单用户脚本 → 多用户服务 | 会话隔离、持久化、并发和服务入口 |

这解释了你的原始理解为什么“基本正确，但需要补充”：**清晰分工可以让大部分能力复用；不同策略需要的状态、协议和运行条件，也可能使改动超出 Agent.py。**

<a id="part-7"></a>
## 7. 用同一组问题比较不同架构

### 7.1 先拆开六个容易混用的维度

“Agent 框架”在交流中可能指不同层面的东西。先确定自己在谈哪一层：

| 层面 | 例子 | 回答的问题 |
| --- | --- | --- |
| 业务任务 | 计算、客服、代码修改 | 要完成什么？ |
| 控制模式 | ReAct、规划执行、反思、固定工作流 | 怎样组织下一步？ |
| 动作表达协议 | 原生 tool_calls、文本 Action、可执行代码 | 怎样表达要做的动作？ |
| 模型与推理后端 | Qwen、其他指令模型、本地推理或模型服务 | 谁生成决策，如何调用？ |
| 开发框架/运行时 | LangChain、LangGraph、LlamaIndex、CrewAI | 哪些通用能力交给现成软件？ |
| 信息与运行能力 | RAG、长期记忆、持久化、人工介入 | 从哪里取证据，怎样保存和控制执行？ |

这些维度可以组合。比如“用 LangGraph 编排、原生工具调用、带检索工具和人工确认的单 Agent”，并不存在矛盾。

以下小节中的扩展流程，是基于你当前六文件接口给出的设计分析，并不是说项目已经包含这些功能。

### 7.2 总览：不要只比较名称，要比较状态与控制权

| 模式 | 谁决定下一步 | 主要增加什么状态 | 当前代码怎样演化 | 主要代价 |
| --- | --- | --- | --- | --- |
| Chat | 通常由外部对话轮次推动 | 会话历史 | 保留 Model、Memory，简化 Agent | 外部事实和执行能力有限 |
| 工具调用循环 | 模型决定申请工具或回答 | 工具请求、执行结果、预算 | 当前 ToolAgent | 格式、参数和执行可靠性 |
| ReAct 风格循环 | 模型结合观察决定动作 | 必要的决策说明与观察轨迹 | 当前 ReActAgent 展示文本协议 | 多轮成本；文字说明不保证正确 |
| Plan & Execute | 规划器给计划，执行器推进，必要时重规划 | 计划、步骤状态、依赖 | 改造 Agent 的控制与状态 | 计划错误与重规划成本 |
| Reflection / Evaluator | 生成者产候选，评估者决定是否重做 | 候选、评语、评分、尝试次数 | 在产出后增加评价分支 | 评价是否可信；额外调用 |
| RAG + Agent | Agent 可选择何时、如何检索 | 文档片段、来源、检索记录 | 将检索注册为工具 | 数据准备、检索质量、上下文预算 |
| Workflow / 状态图 | 代码定义允许的路径，条件决定具体流转 | 业务状态、节点输出、检查点 | 将循环拆为节点或固定步骤 | 需要设计路径与恢复语义 |
| Multi-Agent | 协调者或路由规则分派，各 Agent 在边界内执行 | 子任务、各自会话、汇总与总预算 | 复用单 Agent，增加协调层 | 协调、重复工作、共享状态冲突 |
| CodeAct | 模型提出代码动作，执行环境反馈 | 代码、执行会话、输出与异常 | 动作解析和执行环境明显变化 | 代码执行隔离与资源管理 |

没有哪一行天然比另一行“更高级”。应比较在同样任务与验收标准下，增加的结构是否带来足够收益。

### 7.3 Chat：先把对话系统做好

```text
用户问题 → 读取历史 → 模型回复 → 保存回复 → 返回
```

如果把当前工具循环去掉，只保留 Model 和 Memory，就能得到一个简洁的聊天封装。项目里叫 `ChatAgent` 还是 `ChatBot` 并没有统一的强制定义。

对 `37×12`，模型可能直接回答 `444`。但即使回答正确，也没有证据表明它执行了乘法函数。若业务要求“必须由计算工具产生结果”，就应保留工具路径并做验证。

可复用 Model 和 Memory；Environment 与 Tools 在不需要工具时可以不参与。聊天任务并不需要为了符合某个目录模板而创建空工具模块。

### 7.4 Tool Calling：把模型决策与真实执行连接起来

```text
模型申请 multiply(37,12)
    → 程序验收并执行
    → 回填 444.0
    → 模型回答
```

这就是你当前 ToolAgent。重要之处并不是用了某个类名，而是把模型输出变成受控、可记录的业务调用。

工具也可以只读数据，或者改变外部系统。新增具有副作用的工具时，执行权限、重复请求和失败后是否能重试，属于工具及运行边界需要解决的实际问题；不能让模型输出一个合法 JSON 就直接视为允许执行。

### 7.5 ReAct：重点观察它怎样利用反馈

当前 ReActAgent 把动作和反馈写成便于阅读的文本。对乘法，下一次读到 `444.0` 后回答；对更复杂任务，则可以根据新观察继续取证、改变动作或结束。

但这两件事要分开：

- “解析器识别了 `Action:`”说明文本协议工作了。
- “模型根据实际结果调整了下一步”说明反馈参与了决策。

如果未来希望学习显式的决策说明，可以研究如何让短说明与动作、观察对应，并记录在可观察事件中；不需要先要求模型输出长篇 Thought，也不能通过补一个标签就宣称推理能力提高。

### 7.6 Plan & Execute：把长任务的待办状态显式保存

```text
生成计划 → 检查计划 → 执行当前步骤 → 记录结果
                                ↓
                     继续计划 / 重规划 / 完成
```

用 `37×12` 来规划没有太大必要。一份“第一步乘法，第二步回答”的计划只增加了结构。

当任务变成“读取多项订单、按规则计算、核对差异、整理报告”，显式计划才可能帮助跟踪进度。可以保存：步骤编号、描述、依赖、状态、结果引用，以及未完成部分。

在当前项目上的变化重点：

- `Agent.py` 增加计划生成、推进和重规划逻辑。
- Model、Environment、真实工具通常仍可复用。
- 计划最好有独立的运行状态，不能只在 prompt 中写一句“请先制定计划”。

静态计划按原计划推进；动态计划在新证据出现时更新。若步骤依赖前一步结果，就不能在执行前可靠地填好全部具体参数。

### 7.7 Reflection / Evaluator：先有标准，再谈“反思”

```text
产生候选结果 → 按标准评价 → 通过则返回
                         → 不通过则反馈并重试
```

对 `37×12`，可以直接检查真实工具结果是否是 `444`、是否调用了指定工具、回答是否与结果一致；这些明确标准不一定需要再调用一个 LLM。

对摘要、代码或报告，评估可能结合测试、格式校验、业务规则和模型判断。若只问同一个模型“你觉得自己对不对”，它可能重复原来的错误。

当前代码中：格式解析失败后追加 `REPAIR_PROMPT` 是**格式修复**；工具返回 `invalid_arguments` 后让模型重试属于**反馈纠错**。它们不等于已经实现了完整的候选生成—评价—优化架构。

学术工作 Reflexion 还强调将任务反馈后的语言反思存入经验记忆，帮助后续尝试，并不靠这一步更新模型权重。不要把所有“再想一下”的提示都当成同一种方法。[Reflexion 论文](https://arxiv.org/abs/2303.11366)

增加反思的判断依据应是错误能被发现、反馈能用于改进，而不是循环次数更多。使用同一个模型做评价，也会增加推理调用、token 和耗时。

### 7.8 RAG + Agent：把检索当成获取证据的一种动作

RAG 的核心是把外部检索内容提供给生成模型，而不是把知识全部压在模型参数中。[RAG 原始论文](https://arxiv.org/abs/2005.11401)

结合你已有的 Embedding 模型，可以把它放在下面的位置：

```text
离线准备：
文档 → 清洗分段 → Embedding 编码 → 保存向量、原文和来源

在线查询：
Agent 生成查询 → search_docs 工具
                  → 查询文本的 Embedding
                  → 找到相关片段
                  → 返回片段、来源与必要元数据
                  → 写回 Observation
                  → 模型依据证据回答或继续检索
```

在这个扩展设计里，当前 Agent 循环可以继续使用。主要新增的是文档准备、索引/检索实现，以及 Tools 中的工具注册；检索的底层工作不会因为注册一个函数名就自动完成。

“先固定检索，再回答”可以是工作流；“由模型判断是否需要检索、改写查询并继续搜索”可以是 Agent 控制。RAG 不是与 ReAct、规划执行相互排斥的一类。

检索带来源，不代表回答自动有据可查；还需要保留来源映射、要求引用，并验证引用是否支持结论。检索也不会扩大模型固有的上下文窗口，它让程序从大量外部资料中挑选本轮适合送入的部分。

### 7.9 Workflow / 状态图：把允许的流转明确写出来

如果业务规则已确定，例如：

```text
读取输入 → 校验 a、b → 执行 multiply → 组装结果 → 返回
```

完全可以用普通函数完成，不需要模型来决定调用什么工具。这条路径的可控性来自明确规则。

更复杂的系统可以把你当前循环拆成节点：

```text
模型节点 → 有工具请求？ → 工具节点 → 模型节点
                    └→ 无请求 → 结束
```

这张图包含回边，是有环状态图。若明确要求有向无环图 DAG，就不能保留这种回边；重试和迭代要通过其他执行设计表达。LangGraph 的官方工具循环本身就有“工具节点回到模型节点”的边，它不只支持 DAG。[LangGraph 工作流与 Agent 示例](https://docs.langchain.com/oss/python/langgraph/workflows-agents)

从当前项目迁移时，可以复用模型调用、参数检查和真实工具逻辑，把 step、消息、结果等放入图状态。图编排并不会自动修复错误的业务规则。

还要区分：**可枚举的流程结构，不等于每次输出完全相同。** 即使图无环，模型输出、外部数据和条件路由也可能变化；重试、幂等和断点恢复同样需要实现或配置。

### 7.10 Multi-Agent：先说明为什么需要多个独立执行者

```text
协调者
  ├── 子任务 A → Agent A 的独立消息与工具边界
  └── 子任务 B → Agent B 的独立消息与工具边界
       ↓
校验与汇总 → 最终结果
```

对 `37×12`，再拆成“规划 Agent、计算 Agent、审查 Agent”通常只增加成本。对可独立开展的研究、不同权限下的操作、多个文件范围的任务，拆分才可能有意义。

基于你当前项目，可以复用单 Agent 的实现，给不同实例传入不同 system prompt、Memory 和工具集合，再增加协调者。但要解决：

- 子任务如何定义输入、输出和验收要求？
- 哪些任务独立，哪些必须等待前置结果？
- 失败如何汇总，谁负责最终判断？
- 谁限制整个系统的总调用数，而不只是每个子 Agent 的局部预算？

多个 Agent 可以共用模型权重或服务，不意味着必须加载多份权重；独立 Memory 也不自动提供操作系统级隔离。普通 `for` 循环里逐个调用 `run()` 是串行，真正并发还需要相应的任务调度和资源控制。

### 7.11 CodeAct：动作从参数字典变成代码

CodeAct 研究用可执行 Python 代码表达动作，再根据执行环境反馈继续交互。[CodeAct 论文](https://arxiv.org/abs/2402.01030)

对乘法来说，动作可能表达为一段计算代码，而不是 `name="multiply"` 加参数。这样更容易组合计算、循环和已有库，也使执行面明显扩大。

因此，这种迁移不能只换 `Agent.py` 的正则：需要代码执行环境、会话状态、输出捕获、资源限制和执行边界。当前白名单工具注册表的假设也会改变。它适合后续单独研究，不是第一个工具 Agent 必须增加的功能。

### 7.12 人工介入、路由、并行是可以组合的能力

人工介入可以在动作执行前暂停，保存待执行动作，收到决定后恢复；路由先判断问题交给哪条路径；并行将独立子任务同时推进。它们可以嵌入单 Agent、工作流或多 Agent 系统。

例如，固定工作流中某一个节点可以是 Agent；该 Agent 使用检索工具，并在某类外部操作前等待人工确认。不必把它们理解为只能选择一种的完整“框架”。提示链、路由、并行、协调者与评价优化等组合模式，可以参照 Anthropic 对这些概念的梳理；其中关于具体工具的内容带有发表时的背景。[Building effective agents](https://www.anthropic.com/research/building-effective-agents)

<a id="part-8"></a>
## 8. 架构模式与开发框架的区别

### 8.1 ReAct 是方法，LangGraph 是实现工具

你目前的 ReAct 实现，可以用普通 Python 组织，也可以在某个 SDK 的运行时中实现。相同的开发框架，也可能支持多种 Agent 和工作流模式。

以下只比较官方文档中可核对的定位，不作流行度排名，也不表示任何一个框架只适用于表中的场景：

| 框架 | 主要可利用的能力 | 与当前六文件的对应关系 | 需要看清的边界 |
| --- | --- | --- | --- |
| LangChain | 模型/工具集成、Agent 循环、中间件 | 可以接管部分 Model 适配、工具包装和 Agent 编排 | 框架消息与工具类型需要适配。[官方 Agents 文档](https://docs.langchain.com/oss/python/langchain/agents) |
| LangGraph | 状态、节点、边，以及持久执行、流式与人工介入等运行能力 | 可将 Agent 循环改写成状态图 | 它不规定只能采用一种 Agent 架构，也不等于 DAG。[官方概览](https://docs.langchain.com/oss/python/langgraph/overview) |
| LlamaIndex | 数据与检索相关集成，以及 FunctionAgent、ReActAgent、AgentWorkflow 等 | 可接管检索工具、模型适配和相关 Agent 工作流 | 数据接入与执行仍需配置，不会自动理解本地所有文档。[官方 Agents 文档](https://developers.llamaindex.ai/python/framework/module_guides/deploying/agents/) |
| CrewAI | Agent、Task、Crew 协作，以及管理状态和执行的 Flow | 可把不同职责实例组织成协作单元与流程 | 角色名称不等于隔离或并行，需要看实际流程设置。[官方介绍](https://docs.crewai.com/en/introduction) |

如果以后增加其他 SDK，仍然用同样的问题检查：它替我完成了哪个边界？增加了哪些状态？工具和消息如何转换？中途失败能否恢复？

### 8.2 为什么不能保证“切换框架只改 Agent.py”

你自己定义的三个接口没有变时，可以把改动集中在策略层。但换成外部 SDK 后，常见的变化是：

```text
自己的 Model.generate → 框架的模型接口
自己的 Tool 对象       → 框架的 Tool/函数包装
自己的消息字典         → 框架的消息与状态类型
自己的 run 返回字典    → 框架的事件流或状态结果
```

业务函数如 `multiply()` 通常最容易复用，因为它不依赖模型与消息类型。Tool 包装器和模型调用层可能需要薄的适配层，Agent 控制层需要按框架运行方式重组。

**可以争取保持业务能力稳定；不能预先承诺所有基础文件永远一行不改。** 复用的目标是让变化有边界，而不是禁止合理修改。

<a id="part-9"></a>
## 9. 如何复用、迁移与逐步工程化

### 9.1 先验证能力，再决定架构

一个适合当前阶段的开发顺序是：

1. **写清任务和验收标准。** 例如“必须执行 multiply(37,12)，工具结果是 444，最终回答与之相符”。
2. **先把真实函数跑通。** 没有 LLM 时，`multiply(a=37,b=12)` 也应该正确。
3. **确定工具说明、参数与结果约定。** 确保函数名字、注册名字和字段含义一致。
4. **用固定模型输出验证循环。** 先让测试模型依次返回“申请乘法”“最终回答”，排除模型生成波动。
5. **接入真实 LLM。** 检查原文、解析后的请求、真实结果和历史消息。
6. **加入有证据支持的错误处理。** 格式坏了、参数错了、工具失败、预算耗尽时分别怎样结束？
7. **增加一项新能力，验证复用边界。** 比如加法工具或检索工具，而不是同时引入多 Agent、数据库和新 SDK。
8. **在实际需求出现时补运行能力。** 多会话、持久化、超时、并发和服务入口逐项加入。

工程化不是先把文件拆多，而是让每个输入输出、错误和执行结果都有明确归属。

### 9.2 只新增一个工具，实际要做哪些事

“多一个功能函数即可”只描述了最底层业务实现。沿用当前设计，完整步骤是：

```text
真实业务函数
    + 参数类
    + 工具名称与用途说明
    + Tool 注册项
    → tool_list()
    → Environment 注册表
    → schemas() 对模型可见
```

例如增加 `add(a,b)`，需要提供对应的参数约定和 Tool 实例，然后放进 `tool_list()`。Agent 不应新增 `if name == "add"` 分支；Environment 已经负责按名称分派。

现有 ToolAgent 每轮读取 `environment.schemas()`；ReActAgent 在 `main.py` 组装时将说明写进系统提示。启动前新增工具，两者都能通过现有路径得到更新后的说明。若要运行过程中动态增删工具，ReAct 的系统说明也要同步更新；当前没有实现这项能力。

### 9.3 换业务时，尽量保留哪些东西

| 部分 | 建议保留的约定 | 需要针对业务调整的内容 |
| --- | --- | --- |
| main.py | 直接、可读的实例组装 | 业务提示、问题、工具选择、模型配置 |
| Agent.py | 循环、错误状态、预算与返回接口 | 是否规划、评价、等待、路由等策略 |
| Model.py | 尽量稳定的调用入口 | 加载方式、后端、消息转换、输出格式适配 |
| Environment.py | 按名分派，统一成功与失败 | 权限、远端调用、执行超时等实际需求 |
| Tools.py | 参数与说明共用定义，业务函数职责清晰 | 工具函数、参数类、用途、注册 |
| Memory.py | add / snapshot 的清楚语义 | 会话隔离、持久化、历史管理 |

当前两个项目保留独立副本，利于你对照学习和复制迁移。代价是公共修复需要同步两份。等重复维护成为真实负担时，再考虑抽成包；现在不必为了消除所有重复而破坏可读性。

### 9.4 schema.py 或 Protocol 什么时候才值得加

用“遇到了什么问题”来决定，而不是按模板补文件：

| 实际出现的问题 | 可考虑的改进 | 为什么此时有价值 |
| --- | --- | --- |
| 很多文件重复定义请求/结果，字段经常不一致 | 独立的数据类型或 schemas.py | 把同一种约定集中维护 |
| 多个模型后端接口相似但常传错参数 | Model Protocol 或适配器 | 显式描述替换对象应该实现什么 |
| 工具越来越多，Tools.py 难以查找 | 按业务分组，再在一处注册 | 让工具实现独立演化 |
| 一个循环包含规划、评价、人工暂停等多种状态 | 明确状态对象或状态图 | 避免状态散落在提示词和局部变量里 |
| 需要命令行参数、多种部署方式 | 保留直观 main.py，再增加对应入口 | 解决真实使用方式，而非隐藏主流程 |

即使增加类型文件，也应保持入口直观：模型、工具环境、记忆、Agent 在哪里创建，问题在哪里进入，结果在哪里返回，应当一眼可见。

### 9.5 从本地学习项目迁移到服务，要补的是运行约束

建议按需要推进，不必一次全部实现：

- **会话隔离**：每个用户/任务有自己的 Memory 与运行状态；共享有可变 `self.trace` 的 Agent 实例，需要考虑并发冲突。
- **执行超时与取消**：`max_steps` 只能限制次数，不能中断卡住的一次模型调用或工具请求。
- **持久化与恢复**：保存已完成步骤、待执行请求和结果；重启后不能只凭一段含糊的聊天记录恢复副作用操作。
- **重试与幂等**：网络失败后，区分“确实未执行”和“已执行但响应丢失”，避免重复下单或重复写入。
- **可观察性**：记录运行编号、工具名、参数摘要、结果状态、耗时与资源消耗，必要时过滤敏感内容。
- **业务验证**：规定完成条件和错误处理，而不是只检查模型有没有输出 Final Answer。

这些能力有的由工具/环境承担，有的属于服务与运行时。没有必要全塞进 `Agent.py`。

<a id="part-10"></a>
## 10. 当前实现能保证什么，还缺什么

### 10.1 已经具备的明确边界

| 现有机制 | 实际作用 | 作用范围 |
| --- | --- | --- |
| 工具注册表 | 只按已注册名称找工具，重复名称报错 | 不是任意 Python 代码执行器 |
| 参数校验 | 检查类型、必需字段、额外字段和有限数值 | 不保证模型选择了正确工具或正确业务数值 |
| 统一错误结果 | 区分 unknown_tool、invalid_arguments、tool_execution_failed 等 | 工具错误可作为观察供后续模型读取 |
| 结果 JSON 检查 | 避免返回无法正常交回模型的数据 | 不保证业务语义正确 |
| 格式修复上限 | 不合法回复不会立即执行，允许有限重试 | 不保证下一次输出一定合法 |
| max_steps / max_tool_calls | 给循环和执行尝试设上限 | 不是耗时上限或全系统成本上限 |
| Memory 深拷贝 | 外部修改字典，不会顺带改掉已保存历史 | 不是数据库事务或多会话并发隔离 |
| 工具 trace | 可查看调用参数与观察结果 | 不是完整的模型行为轨迹 |

工具次数计的是进入执行边界的尝试：未知工具、参数错误等也会占用次数。达到次数后再申请工具，Agent 会返回预算错误并停止；刚好用完次数后直接给出最终答案，仍可正常完成。

ToolAgent 同轮有多个请求时，会逐条处理并补齐对应工具响应；超预算的请求得到错误结果。它不是多个工具同时并行执行。

### 10.2 当前没有做的事，不能靠提示词假定已经做到

| 常见误解 | 当前实际情况 |
| --- | --- |
| system prompt 写“必须用工具”，就绝不会直接回答 | 当前完成分支没有检查至少执行过一次工具 |
| ReAct 解析通过，就一定输出过 Thought | Thought 可省略，也没有单独校验 |
| Observation 被标成数据，就能完全防止指令注入 | 文字约定不是权限隔离，格式检查也不等于内容可信 |
| `role="tool"` 是工具结果，所以一定正确 | 正确性取决于工具实现、输入和数据来源 |
| 有 max_steps，所以所有卡住的执行都会停止 | 单次调用缺少硬超时/取消机制 |
| `status="completed"` 说明业务已完成 | 只说明当前协议走到了结束分支 |
| 已有会话 Memory，就有长期记忆 | 当前只是进程中的消息列表 |
| `do_sample=False` 代表所有环境中逐字可复现 | 后端、版本、硬件及运行条件仍可能影响结果 |

还有几处与当前代码直接相关的细节：

1. **上下文预算是显式检查，不是自动整理。** 当前 `max_context_tokens=8192` 是程序设置的预算；超过时模型层抛错，Agent 返回 `model_error`，不会自动摘要或压缩历史。
2. **run 不自动清空会话。** 每次运行会清空本次 trace 和计数，但保留 Memory，再追加问题。是否继续对话由调用者决定。
3. **Memory.reset 只保留系统提示。** ReAct 的四条示例是 main.py 后加的；reset 后不会自动补回这些示例。
4. **输出被截断也可能变成格式错误。** `max_new_tokens` 不足时，完整动作或 JSON 可能没生成完，解析器不会替模型补齐。
5. **错误恢复有边界。** 工具错误会回填；模型调用异常直接结束。格式重试使用固定修复提示，没有复杂的诊断与恢复状态机。

这些是后续可按需求补充的能力，不影响当前“读懂并跑通最小工具循环”的学习价值。

### 10.3 怎样验证 Agent，才不会只验证模型会背 444

至少把三个层次分开：

| 层次 | 重点问题 | 合理证据 |
| --- | --- | --- |
| 真实工具 | multiply 本身算对了吗？参数边界对吗？ | 函数结果与校验失败情况 |
| 流程编排 | 请求被执行了吗？结果回填了吗？预算生效了吗？ | 固定输出的测试模型、调用记录、消息历史 |
| 真实模型集成 | 当前提示、模板、解析器能配合工作吗？ | 实跑原文、实际 trace、终止状态 |

对 `37×12`，只断言最终回答包含 `444` 不够，因为模型可能直接猜对。更有意义的是：存在一次 multiply 调用，参数为 37 和 12，Observation 为 444，最终回答与它一致。

增加测试时应围绕真实边界：不完整标签、Action 与 Final Answer 混用、未知工具、参数错误、工具抛异常、非 JSON 结果、预算耗尽。然后再用少量真实模型样本验证集成；不要把依赖大模型生成的测试当成唯一的基础验证。

### 10.4 如何比较架构是否真的带来收益

给不同实现同样的任务、工具、模型和验收标准，再比较：

- 任务成功率，以及失败属于格式、工具、推理还是执行问题。
- 模型调用数、工具尝试数、输入输出 token 与总耗时。
- 错误以后能否恢复，结果是否有可追溯的证据。
- 为此增加的实现与维护复杂度。

当前 `37×12` 的两次模型调用和一次工具执行，能证明这条调用链工作；不能据此比较两种架构在复杂业务上的优劣。切换架构时还要尽量固定模型、工具和评测任务，否则无法判断收益来自哪里。

<a id="part-11"></a>
## 11. 阅读架构教程时需要校准的认识

你给的文章以单 Agent、规划执行、多 Agent、反思、RAG 和工作流组织内容，可以作为学习目录。本笔记则进一步按“控制方式、动作协议、信息来源、运行能力”拆开比较。[菜鸟教程：Agent 架构](https://m.runoob.com/ai-agent/agent-architecture.html)

阅读时尤其注意以下判断，它们来自前面代码与流程分析：

- **没有固定的工具轮次分界线。** 是否拆分要看依赖、上下文、权限和质量，而非仅看调用次数。
- **无环不等于结果确定。** 图中仍可能包含模型、外部数据与条件分支；恢复和可靠性也不是画图后自动获得的。
- **多 Agent 不自动并行或隔离。** 要看调度、独立状态与执行边界；子 Agent 生命周期也由实现决定。
- **RAG 不等于扩大上下文，反思也不等于没有成本。** 前者选择外部证据，后者增加评价与修改过程。

不要把“生产推荐”“最可靠”等标签当成普遍结论。固定规则适合明确流程，模型决策适合需要动态判断的部分，复杂系统往往将它们组合。选择依据应来自任务约束和验证结果。

<a id="part-12"></a>
## 12. 建议的学习练习与参考资料

### 12.1 按这个顺序自己练，不需要一次重构

1. **画出本次参数流。** 不看本文，写出 `text → turn → toolcall → values → current_res → observation → messages` 各自是什么。
2. **换一个乘法问题。** 找到真实工具结果产生的位置，区分模型轮次和工具次数。
3. **阅读两种解析器。** 说明为何不同原文最后能交给同一个 `Environment.step()`。
4. **主动构造一个不合法请求。** 看格式错误与参数错误分别在哪一层处理，是否真的执行了函数。
5. **增加一个加法工具。** 只改必要的工具定义与注册，检查 Agent 是否需要知道具体业务函数。
6. **给任务增加可验证的完成条件。** 比如必须有工具执行证据，而非只看 Final Answer。
7. **接入文档检索。** 使用已有 Embedding 模型做检索能力，保留当前生成模型负责决策和回答。
8. **选择一种新控制模式单独复现。** 先做有明确评价标准的反思，或有显式步骤状态的规划执行；每次只增加一个主要变化。
9. **最后再迁移一个 SDK。** 明确哪些逻辑被 SDK 接管，哪些仍由业务代码负责。

做完前四项，应该能回答这句最核心的话：**模型为什么会提出这个动作，程序在哪里真正执行，结果如何进入下一次模型输入？** 之后讨论架构，才有具体的代码落点。

### 12.2 本地代码导航

| 要看什么 | ToolAgent | ReActAgent |
| --- | --- | --- |
| 实例组装与提示 | [main.py](ToolAgent/main.py) | [main.py](ReActAgent/main.py) |
| 解析与循环 | [Agent.py](ToolAgent/Agent.py) | [Agent.py](ReActAgent/Agent.py) |
| 模型与聊天模板 | [Model.py](ToolAgent/Model.py) | [Model.py](ReActAgent/Model.py) |
| 工具管理与结果 | [Environment.py](ToolAgent/Environment.py) | [Environment.py](ReActAgent/Environment.py) |
| 校验、包装与真实函数 | [Tools.py](ToolAgent/Tools.py) | [Tools.py](ReActAgent/Tools.py) |
| 会话消息 | [Memory.py](ToolAgent/Memory.py) | [Memory.py](ReActAgent/Memory.py) |

### 12.3 参考资料与阅读目的

优先把当前代码读懂，再按问题查资料。以下为本次核对的原始研究和官方文档，具体 SDK 接口以你使用的版本为准。

| 问题 | 资料 |
| --- | --- |
| ReAct 原本研究的是什么 | [ReAct 原始项目与论文入口](https://react-lm.github.io/) |
| 工具模板、模型请求与真实执行如何配合 | [Transformers Tool use](https://huggingface.co/docs/transformers/main/chat_extras)、[Qwen Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html) |
| 参数检查、字典与 JSON 导出是什么 | [Pydantic Models](https://docs.pydantic.dev/latest/concepts/models/) |
| dataclass 自动生成什么 | [Python dataclasses](https://docs.python.org/3/library/dataclasses.html) |
| 工作流与模型控制的 Agent 如何组合 | [Building effective agents](https://www.anthropic.com/research/building-effective-agents) |
| 状态图与有环工具循环怎样实现 | [LangGraph Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)、[LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview) |
| 框架如何包装一个 Agent 循环 | [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents) |
| 检索相关框架中的不同 Agent 实现 | [LlamaIndex Agents](https://developers.llamaindex.ai/python/framework/module_guides/deploying/agents/) |
| 多角色与流程怎样组织 | [CrewAI Introduction](https://docs.crewai.com/en/introduction) |
| 语言反馈记忆、代码动作、检索增强的原始研究 | [Reflexion](https://arxiv.org/abs/2303.11366)、[CodeAct](https://arxiv.org/abs/2402.01030)、[RAG](https://arxiv.org/abs/2005.11401) |
| 现有 Embedding 模型的用途 | [Qwen3-Embedding-0.6B 官方模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| 本地工具包装与跨服务协议有何区别 | [MCP Architecture](https://modelcontextprotocol.io/docs/learn/architecture) |
| 扩展架构分类的入门目录 | [你提供的菜鸟教程](https://m.runoob.com/ai-agent/agent-architecture.html) |
