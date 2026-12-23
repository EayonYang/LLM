# 独立且扁平的 ReActAgent

这个目录可以单独拷贝运行，不会 import 另一个 ToolAgent 项目。核心仍只有 main.py、Agent.py、Model.py、Environment.py、Tools.py、Memory.py 六个文件。

Model、Environment、Tools、Memory 与 ToolAgent 中的版本内容相同，但在本目录各自保存一份。主要差异都直接标注在 Agent.py 和 main.py 中。

## 运行

```bash
# 从仓库根目录进入子项目，先激活已安装依赖的环境
cd 6_Agent/ReActAgent
python main.py
```

新环境先安装 requirements.txt。默认使用已有缓存的 Qwen2.5-0.5B-Instruct，问题为 37×12。需要改变问题时，直接修改 main.py 中的 question。

## main.py 做什么

1. 明确创建本地 Model。
2. 调用 tool_list() 得到真实工具对象，并创建 Environment。
3. 将工具说明写进 ReAct 系统提示，创建 Memory。
4. 放入四条明确标注的数学格式示例，帮助小模型按轮次停止。
5. 直接创建 ReActAgent 并 run(question)，最后打印结果。

没有 main_cli、共享入口工厂或跨项目继承。可以从头到尾看到装配过程。

## Agent.py 中的四处区别

| 位置 | 原生 ToolAgent | 当前 ReActAgent |
|---|---|---|
| parse_response | 读 tool_call 标签中的 JSON | 读 Thought、Action、Action Input、Final Answer |
| 传给 Model 的 tools | Environment.schemas() | None，工具目录已在提示词中 |
| 保存模型输出 | assistant 含 tool_calls 字段 | assistant 保存 Action 原文 |
| 交回真实结果 | role=tool，带请求 ID | role=user，文字以 Observation 开头 |

工具被请求后，查找工具、invoke、执行乘法、返回观察、再次决策的核心顺序没有改变。

```text
Thought: 需要调用乘法工具计算。
Action: multiply
Action Input: {"a":37,"b":12}
        ↓ Python 实际执行 multiply(37, 12)
Observation: {"ok": true, "current_res": {"value": 444.0}}
        ↓ 保存观察；下一轮模型读到结果
Final Answer: 37 乘以 12 等于 444。
```

上面的模型文字与结果来自本次真实运行；箭头是为了说明阶段而添加的。运行状态为 completed，模型调用 2 次，工具执行 1 次。

Thought 现在是申请工具前必需的一行简短行动说明，不能为空，最多 100 个字符。Final Answer 不需要再加 Thought。这个字段便于解释当前动作，不代表模型内部思考的完整记录。模型自行生成 Observation、把动作与答案混在同一轮时，程序仍会拒绝并给有限次数的纠正机会。

## 这次最小改动：逐处解释原因

没有新增 Python 文件，也没有更换 Model、Environment、Tools 或 Memory。业务代码只改 main.py 和 Agent.py，测试在原测试文件中补充。

| 改动位置 | 改了什么 | 为什么需要 |
| --- | --- | --- |
| [main.py：系统提示](main.py#L34) | 从“可选 Thought”改为 Action 前必须有一句简短 Thought | 模型先知道新的输出约定；只改解析器会让原格式被拒绝 |
| [main.py：示例消息](main.py#L56) | 2×3 的动作示例也加 Thought | 示例要与提示一致，帮助小模型模仿正确格式 |
| [main.py：实际问题](main.py#L84) | 默认问题改为 37×12 | 直接运行就能看到要求的演示；示例的 2×3 仍只是格式示例 |
| [Agent.py：REPAIR_PROMPT](Agent.py#L9) | 格式修复提示也明确要求 Thought | 忘记 Thought 时，下一轮纠正提示不能仍教旧格式 |
| [Agent.py：解析 Thought](Agent.py#L74) | 取 Action 之前的文字，检查 Thought 前缀、非空、单行和长度 | 将提示约定变成程序真正执行的检查；无效格式不会调用工具 |
| [Agent.py：解析结果](Agent.py#L113) | 动作分支增加 `thought` 字符串 | 后续代码能够明确访问它，而不是把它藏在原文中 |
| [Agent.py：trace](Agent.py#L201) | 工具事件增加 `thought` | 将本次动作说明与参数、真实观察放在同一条记录中 |
| [Agent.py：显示 Observation](Agent.py#L210) | 打印实际写入历史的 Observation 文本 | 终端展示与下一轮模型收到的结果一致，便于看到反馈过程 |

### Thought 是数据字段，不是新增一轮模型调用

第一轮模型一次输出三行：Thought、Action、Action Input。解析后，各部分的去向是：

```text
Thought 的文字
    → turn["thought"]
    → result["trace"][0]["thought"]

Action 与 Action Input
    → turn["tool_calls"][0]["function"]
    → {"name":"multiply","arguments":{"a":37,"b":12}}
    → Environment.step(...)
    → Tool.invoke(...)
    → multiply(a=37.0, b=12.0)
```

完整的模型原文仍以 assistant 消息保存在 Memory。Thought 不放入 arguments，也不传给乘法函数；它只解释当前工具动作的目的。

### Observation 为什么还要由程序提供

真实函数产生 `{"value":444.0}`，Environment 包装成成功结果，Agent 再拼接 `Observation:` 前缀并写回 Memory。下一轮 `generate()` 才读到它，并输出 Final Answer。

因此，完整过程并不是让模型一次性编出四个标签：第一轮模型负责 Thought 和 Action，中间由 Python 真正执行工具，第二轮模型负责最终回答。

## 为什么有四条格式示例

这里的小模型可能把一个写在系统提示里的完整例子全部续写出来，连 Observation 都编造。将例子拆成独立聊天消息，有助于它学会一轮只生成 Action，等程序提供真实结果之后再回答。

main.py 中的 2×3 是明确的格式示例，不算当前用户任务的执行记录。当前任务的结果要查看 result['trace'] 中 Environment 真正返回的 observation。更换业务时，应替换或清除这些业务示例。

## 为什么不再拆 schema.py 或 protocol.py

当前直接用同样的字典记录请求和运行结果；格式约定不必以独立文件存在。两种输出的解析也都在各自 Agent.parse_response 中，所以目前不用额外协议层。

当多个 Agent 真正需要共享复杂的格式检查或同一种解析器时，再抽出模块。当前优先保证可以沿着 main → Agent → Model / Environment / Memory 读完一次执行。

## Tool 包装器是否是 MCP

不是。Environment 按名称找到 Tool，Tool.invoke 检查参数并调用 function，multiply 完成计算。这是本地 Python 调用。

Tool 把名称、描述、参数说明与函数放在一起，给不同工具一个统一入口。它是一种可选的代码组织方式，不会仅因为有 schema 或 invoke 就成为 MCP。MCP 还规定了客户端、服务端和通信协议。[MCP 官方架构](https://modelcontextprotocol.io/docs/learn/architecture)

## 对“只改 Agent”的准确理解

如果只是换业务，通常换工具函数、输入参数类、注册列表和 main 中的提示词即可，Agent 循环可能完全不变。

如果换的是原生工具调用与文本 ReAct 这种交互策略，动作格式和消息回填不同，因此 Agent 以及 main 中的提示词需要变化。模型权重与四个通用文件可以保持相同。

如果切换的是另一种 SDK 框架，还可能需要处理它的消息对象、状态和模型接口，不能保证永远只改 Agent.py。

这里是两个独立实现：共同代码以相同文件分别保存，不会互相调用。它们的 Memory 类相同，但已有的历史协议不同；切换策略时应新建会话或显式转换历史。

## 测试

```bash
python -m unittest discover -s tests -v
```

本次 16 项测试通过。新增检查包括缺失、空白、多行或过长的 Thought 不会进入工具执行；同时检查 Thought 进入 trace、工具参数保持不变、真实结果到达第二轮模型。原有错误参数、工具允许列表、预算、会话隔离，以及拒绝模型伪造 Observation 的检查仍然保留。

运行状态 completed 表示模型结束本轮，不自动证明它选对了工具或完成了全部业务要求。

与原生 ToolAgent 的具体对照见 [CHANGES.md](CHANGES.md) 和 [changes.html](changes.html)。
