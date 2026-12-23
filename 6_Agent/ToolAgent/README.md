# 从简单版本逐步改进的 ToolAgent

本项目沿用 `ToolAgent-simple` 的调用顺序，核心仍只有 6 个 Python 文件。没有 CLI、Runner、继承式运行器，也没有单独的 Schema.py 或 Protocol.py。

`main.py` 明确创建 Model、Memory、Environment 和 ToolAgent，最后直接调用 `agent.run(question)`。原来的 `ToolAgent-simple` 保留不动。

## 运行

```bash
# 从仓库根目录进入子项目，先激活已安装依赖的环境
cd 6_Agent/ToolAgent
python main.py
```

更换问题时，直接修改 main.py 中的 `question`。更换模型路径、设备和预算，也直接修改 main.py 中对应的构造参数，不需要寻找隐藏的命令行装配函数。

新环境需要安装依赖时：

```bash
python -m pip install -r requirements.txt
```

默认使用已有缓存的 Qwen2.5-0.5B-Instruct，真实工具计算 37×12 后返回 444。Embedding 模型仍不用于这里的对话生成。

## 文件顺序

```text
main.py          组装对象、提示词、具体问题
Agent.py         模型决策、判断工具请求、执行、回填、结束
Model.py         调用真实 LLM，只返回原始文字
Environment.py   工具注册、按名称选择、统一成功失败结果
Tools.py         Tool 包装器、参数检查类、乘法函数、注册列表
Memory.py        保存消息、读取副本、重置会话
```

阅读时先看 main.py，再看 Agent.run。Agent.parse_response 紧邻运行流程，直接说明原生工具标签怎样变成字典，不需要跳到其他协议模块。

## 为什么这次不加 schema.py

Schema 首先表示“数据格式约定”，不表示必须有一个叫 schema.py 的文件。

当前几种数据的形状都能直接在代码中读到：

```python
# 交给 Environment 的一次请求。
{"name": "multiply", "arguments": {"a": 37, "b": 12}}

# Environment 沿用简单版的结果字段。
{"ok": True, "current_res": {"value": 444.0}}

# Agent 对外返回普通字典。
{"status": "completed", "answer": "444", "steps": 2,
 "tool_calls": 1, "trace": []}
```

Tool 的 schema() 方法仍然存在：它把参数说明整理成给模型看的 JSON Schema。这个方法与是否新建 schema.py 文件是两件事。

现在唯一需要更明确检查的地方是工具参数，所以将 MultiplyArgs 放在乘法函数旁边。它既生成参数说明，又检查实际输入，不另建一组跨层数据类。

将来如果消息字段越来越多、多个解析器需要共同检查相同结构，再考虑把这些约定集中到 schema.py。当前保持字典更接近你已有的代码。

## 为什么不加 protocol.py

两种 Agent 确实有不同的输出格式，但目前分别放在各自 Agent.parse_response 中就能读清楚。

原来 Model.py 同时负责“调用模型”和“识别工具标签”。这次只把后者移到 Agent.py：两种项目可以使用相同 Model，而分别理解原生工具标签或文本 Action。

当同一种解析方式需要被很多 Agent 使用，或者 Agent.py 长到不方便阅读时，再单独拆 Protocol.py。工程化不是文件越多越好，而是每一处拆分能解决具体的重复或变化问题。

## 为什么还有 Tool 包装器

```text
Environment.step(request)
    找到 self.tools[request['name']]
        ↓
Tool.invoke(request['arguments'])
    检查参数，展开参数
        ↓
multiply(a=37, b=12)
    实际计算
```

Environment 负责“选哪一个工具”。Tool 把名称、用途、参数要求、真实函数放在一起，并提供统一的 invoke 入口。multiply 只负责乘法。

包装器不是语言要求，也不是 MCP。工具很少时也可以把函数直接放进字典，但说明信息和参数检查仍然需要有人负责。这里保留原来的 Tool，避免 Environment 为每个业务工具写不同分支。

MCP 是客户端和服务端之间的通信协议，包含工具发现和调用等消息，例如 tools/list、tools/call。当前是同一个 Python 程序里的函数调用，没有 MCP 客户端、服务端或传输层。[MCP 官方架构说明](https://modelcontextprotocol.io/docs/learn/architecture)

## 相比简单版补了什么

- 工具参数真正校验：错误类型、多余字段、非有限数字不会直接进入业务函数。
- 重复工具名明确报错，未知工具返回结构化错误。
- 工具结果必须能写成 JSON，沿用 current_res 字段。
- Model 返回文字，Agent 直接解释自己的动作格式。
- Memory 的提示词从 main 注入，历史以副本交给模型。
- run 返回普通结果字典，明确区分完成、模型错误、格式错误和预算耗尽。
- 模型轮数、工具次数分别限制；格式错误允许有限纠正。
- 原生工具请求与结果通过 ID 配对，批量请求不能绕过预算。

`completed` 表示模型结束本轮，不保证业务答案一定正确。trace 记录实际工具请求和返回，便于确认并非只打印了一个预设答案。

当前仍是顺序执行、进程内记忆。没有加入硬超时、自动摘要、数据库或外部写操作事务；max_steps 不能中断卡住的单次工具调用。

## 两个项目怎样复用

ToolAgent 与 ReActAgent 各自拥有完整的 6 个核心文件，彼此没有 import，也不需要先安装另一个项目。

Model.py、Environment.py、Tools.py、Memory.py 的内容完全相同，分别保存在两个目录中。主要差异在 Agent.py 与 main.py 中，并在 ReAct 版本标注了 `[区别]`。

如果只是换成订单助手等另一种业务，通常修改 Tools.py 中的业务函数、参数类和 tool_list，以及 main.py 中的提示词即可。新增函数之后，还要注册名称、用途和参数说明，模型才能发现并使用它。

如果是切换 Agent 交互策略，就可能还要修改 Agent 的解析和消息回填。若切换到另一个 SDK 框架，消息对象和运行状态接口也可能需要适配。

相同的 Memory 类可以复用，但不同协议的旧会话历史不能直接混用。每个会话创建自己的 Model / Environment / Memory / Agent 组合；模型权重可以在同进程中由不同会话共享，但不要对同一个 Agent 实例并发 run。

## 验证

```bash
python -m unittest discover -s tests -v
```

测试模型只预设文字响应，乘法函数仍真实执行，并检查结果确实进入下一次模型输入。真实 LLM 验证可直接运行 main.py。

逐项改动见 [CHANGES.md](CHANGES.md)，与 ToolAgent-simple 的红绿对照见 [changes.html](changes.html)。
