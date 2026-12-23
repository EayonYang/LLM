# 基于 ToolAgent simple 的最小工程改进

原始 ToolAgent-simple 不修改。本次按它的代码风格组织：普通类、字典、for 循环、显式构造参数，一行尽量只表达一个动作。

## 组织变化

| 简单版 | 当前版本 | 原因 |
|---|---|---|
| main.py 在顶层装配并运行 | main() 中直接装配，末尾用标准入口保护 | 保持过程可见，同时避免导入文件就执行 |
| ToolAgent.py | Agent.py 中的 ToolAgent 类 | 两个项目都在 Agent.py 对照策略实现 |
| Model 生成并解析原生工具格式 | Model 只生成文字，Agent.parse_response 解析 | Model 可以不变，策略可以分别理解不同动作格式 |
| Memory 写死乘法提示词 | main 提供 system_prompt | 更换业务不必改 Memory |
| Tool 中手写参数说明 | MultiplyArgs 同时生成说明并检查参数 | 给模型看的格式和执行前检查保持一致 |

## 有意没有新增的模块

- 没有 CLI、main_cli 或 argparse 入口：运行过程在 main.py 直接可见。
- 没有 Runner 或继承层：run 循环完整放在 Agent.py。
- 没有 schema.py：跨层仍使用你熟悉的普通字典。
- 没有 protocol.py：格式解析放在当前 Agent 的一个方法内。
- 没有单独 BusinessTools.py：当前仅有乘法工具，先与 Tool 包装器放在同一文件。
- 没有跨项目依赖：ReActAgent 可以单独拷贝运行。

## 有意补上的边界

1. 错误参数不执行函数；函数错误与参数错误分开返回。
2. 未知工具、重复名称和不可序列化结果有明确反馈。
3. 模型失败、解析失败、次数耗尽通过 status 区分。
4. 读取历史使用副本，不让模型适配器意外修改 Memory。
5. 模型上下文预算、决策轮数与工具尝试次数分别检查。
6. 格式修正最多尝试指定次数，不无限重试。
7. 原生工具的一批请求都写入对应成功或错误消息后再停止。

这些检查直接出现在原来那条调用链上，没有另建一套隐藏运行器。

红绿对照见 [changes.html](changes.html)。
