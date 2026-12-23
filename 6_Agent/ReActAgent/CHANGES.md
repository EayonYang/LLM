# 相对 ToolAgent 的必要改动

两个项目独立运行，互不 import。共同底座不再通过另一个项目提供，而是在各自目录保存内容相同的文件。

## 完全相同的四个文件

- Model.py：messages 和可选 tools 交给 LLM，返回文字。
- Environment.py：注册工具、按名称选择工具、统一执行结果。
- Tools.py：Tool 包装器、MultiplyArgs、multiply 与 tool_list。
- Memory.py：注入规则、保存消息、获取副本、重置会话。

## Agent.py 的必要区别

1. 类名是 ReActAgent。
2. parse_response 解析 Action / Action Input / Final Answer，而不是原生工具标签。
3. tools 参数为 None，避免模型聊天模板再次插入原生工具协议。
4. assistant 消息保存 Action 原文，不带原生 tool_calls 字段。
5. Environment 的真实结果写成 Observation 文本。
6. 格式纠正提示也使用 ReAct 的约定。

除此以外，模型决策、工具执行、回填后再次决策、预算和结果字典的主流程保持相同。

## main.py 的必要区别

1. 工具目录与 ReAct 格式规则明确写入 system_prompt。
2. 用独立消息提供数学格式示例，不让模型自己续写观察。
3. 选择 ReActAgent 类。
4. 使用不同问题验证结果不是只记住了 444。

## 没有额外引入的东西

没有 Runner、CLI、Protocol 类、统一继承层，也没有跨项目安装依赖。main.py 可以直接读，也可以直接执行。

现在的字典已经体现格式约定。如果将来格式变得复杂，再决定是否集中到 schema.py；现在不为了模块数量而增加文件。

## 新增工具与换业务

新增真实函数后，仍需输入参数类和注册项。因为模型要知道它叫什么、何时使用、参数怎样填写，Environment 也要知道名称对应哪个对象。

ReAct 与 ToolAgent 不只是不同任务名称：它们当前采用不同的交互格式。不同业务常常不需要改 Agent；不同策略通常要改动作解析和消息回填；不同 SDK 框架还可能改变更底层的接口。

红绿对照见 [changes.html](changes.html)。
