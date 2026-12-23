# mini-SWE-agent 中文学习指南

> 本目录是 [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) 的学习副本，保留上游 [MIT 许可](LICENSE.md)、带注释的源码、离线示例及轨迹。上游测试和扩展文档通过链接查阅。演示会在工作目录写入文件，历史轨迹中的本机路径已替换。

这份本地代码是 **mini-SWE-agent 2.4.6**（见 [包入口](src/minisweagent/__init__.py)）。它接收一段任务描述，让语言模型决定要执行的 Shell 命令，把命令结果送回模型，再决定下一步。一次运行最后返回退出状态和提交内容；执行过程中可能改动工作目录里的文件，配置了输出路径时还会保存一份运行轨迹。

**最快的入口：**先打开 [离线演示](src/minisweagent/run/offline_demo.py) 和 [已有轨迹](offline.traj.json)，用同一条动作理解「谁提出命令、谁真正执行、下一轮看到了什么」。然后读 [DefaultAgent.step](src/minisweagent/agents/default.py)，最后再读真实模型适配和交互 CLI。只需能读 Python 类、字典和异常，并了解基本 Shell 命令与退出码。

读完应能回答三个问题：

1. 模型说「我要读文件」后，命令究竟在哪里执行？
2. 命令执行失败时，什么信息会交给下一轮？为什么失败不一定结束？
3. 模型如何提交结果？日志里的 `Submitted` 能证明什么，又不能证明什么？

## 1. 先建立全貌

```text
任务 task → 入口组装 Agent / Model / Environment
          → 渲染 system、user 消息 → messages
                    ↓
          检查限制 → model.query(messages)
                    ↓
          assistant 消息 + extra.actions
                    ↓
          env.execute(action) → 输出、退出码、异常摘要
                    ↓
          适配成 observation（观察消息）→ 追加到 messages → 下一轮
                    └─ 提交 / 达到限制 → exit 消息 → 返回状态和提交内容
          配了 output_path 时，每轮更新 .traj.json
```

| 阶段 | 作用 | 代码入口 | 输入 → 输出 | 关键概念 |
| --- | --- | --- | --- | --- |
| 组装 | 决定用什么模型、控制流和执行环境 | [offline_demo.py](src/minisweagent/run/offline_demo.py)；[mini.py](src/minisweagent/run/mini.py) 的 `main` | 任务与配置 → Agent 实例 | 离线用固定脚本；`mini` 默认用交互式 Agent 和本机环境 |
| 初始化 | 把任务填进提示词 | [default.py](src/minisweagent/agents/default.py) 的 `run`、`_render_template`；[mini.yaml](src/minisweagent/config/mini.yaml) | `task`、模板变量 → `system`、`user` 消息 | Jinja 模板、消息历史 |
| 决策 | 产生可执行的动作 | [default.py](src/minisweagent/agents/default.py) 的 `query`；[litellm_model.py](src/minisweagent/models/litellm_model.py) 的 `query` | 历史消息 → `assistant`、`extra.actions` | 工具调用、模型请求次数 |
| 执行并回填 | 执行命令、把结果整理成消息 | [local.py](src/minisweagent/environments/local.py) 的 `execute`；[actions_toolcall.py](src/minisweagent/models/utils/actions_toolcall.py) 的 `format_toolcall_observation_messages` | 动作字典 → 进程结果 → 观察消息 | 退出码、工作目录、调用 ID |
| 结束与记录 | 提交或在上限处退出，并保留可回看的数据 | [local.py](src/minisweagent/environments/local.py) 的 `_check_finished`；[default.py](src/minisweagent/agents/default.py) 的 `run`、`save` | 结束事件 → `exit_status`、`submission`、可选轨迹文件 | 终止条件、轨迹 |

这里的 Agent 与你学过的 **RAG（检索增强生成）**共用「把外部信息带回模型」的思路。固定的两步 RAG 通常先检索，再生成；这里每轮由模型选择命令，环境输出决定下一轮模型能看到什么。**本项目主线没有向量索引、RAG 检索、Skills 加载、MCP 工具发现或 LangGraph。** 命令产生的信息直接进入消息历史；轨迹也不是自动加载的长期记忆或恢复检查点。

## 2. 源码怎么读：30 分钟路线

| 顺序 | 看什么 | 源码入口 | 读完能解释什么 |
| --- | --- | --- | --- |
| 1 · 5 分钟 | 看一次完整运行，找到三大部件 | [offline_demo.py](src/minisweagent/run/offline_demo.py) 与 [offline.traj.json](offline.traj.json) | 固定模型给了哪四个动作？哪些结果真的来自操作系统？ |
| 2 · 8 分钟 | 精读控制循环 | [default.py](src/minisweagent/agents/default.py) 的 `run → step → query / execute_actions` | 一条命令的结果什么时候进入消息？最后在哪一行判断退出？ |
| 3 · 6 分钟 | 精读实际执行 | [local.py](src/minisweagent/environments/local.py) 的 `execute`、`_run`、`_check_finished` | 本机权限、工作目录、输出、超时与提交分别是谁控制的？ |
| 4 · 6 分钟 | 看真实模型如何收发工具调用 | [litellm_model.py](src/minisweagent/models/litellm_model.py) 与 [actions_toolcall.py](src/minisweagent/models/utils/actions_toolcall.py) | 为什么 `tool_calls` 要转换成动作？结果用哪个 ID 对上请求？ |
| 5 · 5 分钟 | 回到 CLI 与配置 | [mini.py](src/minisweagent/run/mini.py)、[interactive.py](src/minisweagent/agents/interactive.py)、[mini.yaml](src/minisweagent/config/mini.yaml) | `mini` 为什么会询问是否执行？怎样限制模型调用次数？ |

[签名协议](src/minisweagent/__init__.py)（`Agent`、`Model`、`Environment`）可以在第 2 步顺手看：三者通过约定的方法衔接，所以可以把真实模型换成固定输出模型，同时保留同一套控制和执行流程。第一遍可略读模型供应商适配、容器环境与批量评测。

## 3. 用已有离线轨迹走完一轮任务

[offline_demo.py](src/minisweagent/run/offline_demo.py) 把四条响应预先交给 [DeterministicModel](src/minisweagent/models/test_models.py)。它按顺序返回响应，不会根据上一轮结果自由选动作，也不会调用模型 API。下面的数据来自**已经保存的** [offline.traj.json](offline.traj.json) 和 [agent_demo.txt](agent_demo.txt)，本次更新没有重跑。

| 阶段 | 保存下来的数据 | 要理解的机制 |
| --- | --- | --- |
| 初始任务 | 「演示 Agent 的命令执行循环」 | 任务经 `instance_template` 放进 `user` 消息；`system` 是另一条消息。 |
| 动作 1 | `extra.actions = [{"command": "pwd"}]`；输出为仓库路径，退出码 `0` | 模型响应是一份执行请求，`LocalEnvironment` 才执行命令。 |
| 动作 2 | `printf 'hello agent\n' > agent_demo.txt`，退出码 `0`，没有终端输出 | 命令可以改变文件，即使观察消息里的输出为空。 |
| 动作 3 | `cat agent_demo.txt`，输出 `hello agent`，退出码 `0` | 观察消息提供文件内容，真实模型可以据此改变后续动作。 |
| 动作 4 | 提交命令的首行输出为 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`，后面是「离线复现成功」 | 执行环境识别提交信号并产生 `exit` 消息。 |

轨迹记录 `exit_status: Submitted`、`instance_cost: 0.0` 和 `api_calls: 4`。这里 `api_calls` 是 Agent 的**模型接口调用计数**，四次都是本地固定响应。离线观察使用 `role: user` 并带有 `extra.raw_output`、`returncode`；下一节的真实结构化工具路径才使用 `role: tool` 和 `tool_call_id`。

## 4. 关键机制：代码怎样让循环成立

### 4.1 一步只有两件事：请求模型、执行动作

[DefaultAgent.step](src/minisweagent/agents/default.py) 的核心就是：

```python
return self.execute_actions(self.query())
```

`query` 先检查步数、费用和经过时间，再把历史消息给模型适配器。收到响应后，先把 `assistant` 消息追加到历史；`execute_actions` 再顺序执行 `extra.actions` 中的命令，让模型适配器把结果格式化并写回历史。下一步重新读取这段历史。这就是本项目的「行动 → 观察 → 再决策」循环；Python 代码不预先规定第一步一定要读哪个文件。

### 4.2 结构化工具请求和观察如何配对

正式 CLI 默认选择 `LitellmModel`（见 [模型选择](src/minisweagent/models/__init__.py)）。它向模型声明名为 `bash` 的工具，参数包含 `command`。[parse_toolcall_actions](src/minisweagent/models/utils/actions_toolcall.py) 把供应商返回的工具调用转成内部字典，例如 `{"command": "pwd", "tool_call_id": "call_1"}`（教学示意）。执行后同一个 ID 进入 `role: tool` 的结果消息，让模型知道哪条输出对应哪条调用。适配器发 API 请求前会去掉内部 `extra`；轨迹保留那些诊断字段。

[文本适配器](src/minisweagent/models/litellm_textbased_model.py) 是另一条支线：从文本提取动作，不要求供应商原生工具调用；它通常配合 [mini_textbased.yaml](src/minisweagent/config/mini_textbased.yaml)。理解主线时记住同一个事实：输入格式可以变，Agent 消费的仍是 `extra.actions`。

### 4.3 本地执行、终止与故障的区别

[LocalEnvironment](src/minisweagent/environments/local.py) 用 `subprocess.Popen(shell=True)` 启动每个命令，合并标准输出与标准错误。每个动作是独立的 Shell 进程，文件修改可以留给下一轮；单独一轮的 `cd` 或 `export` 不会自动沿用。**本地环境不是沙箱**：`cwd` 只是起点，命令拥有启动进程的本机权限，并继承环境变量。真实任务优先在隔离或可丢弃的环境试验；交互确认不等于系统隔离。参见 [执行环境说明](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/advanced/environments.md)。

- **命令失败**通常只是观察：普通非零退出码继续回到模型；单条命令超时被整理为 `returncode=-1` 和异常说明。
- **格式错误**是模型输出未满足接口要求，例如没有 tool call 或 JSON 参数无效。Agent 会把反馈放回历史，连续达到阈值才产生 `RepeatedFormatError`。
- **提交**由环境识别：命令成功且去掉开头空白后的首行是完成标记，才产生 `Submitted`。后续输出行成为提交内容。`mini.yaml` 要求真实模型把提交命令单独发出；离线脚本额外打印一行，是借现有解析规则演示载荷。`Submitted` 只表明收到了完成信号，不证明修复正确。
- **调用限制**在下一次模型请求前检查。它与单条 Shell 命令的超时分别控制不同环节；费用上限也不保证已完成的请求不会把总花费推过阈值。

## 5. 怎么最小运行与检查

要求 Python **3.10+**，依赖和命令注册见 [pyproject.toml](pyproject.toml)。下面是按本地源码核对的用法，**本次未安装或执行**。建议先直接读保存的轨迹；只在想复现时运行示例。

```bash
cd 6_Agent/mini-swe-agent-main
python -m pip install -e .
# 已有保存记录可直接看；如果装好了 Inspector，可这样浏览：
mini-extra inspector offline.traj.json
```

离线复现可在新目录运行。离线脚本实际执行固定的四条命令，会写 `agent_demo.txt` 和 `offline.traj.json`；以下做法保留仓库里原来的文件，并为演示使用单独的全局配置目录：

```bash
demo_dir="$(mktemp -d)"
(
  cd "$demo_dir" || exit
  MSWEA_GLOBAL_CONFIG_DIR="$demo_dir/config" python -m minisweagent.run.offline_demo
)
printf '产物目录：%s\n' "$demo_dir"
```

若想尝试真实模型，先按 [模型配置指南](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/models/quickstart.md) 配好供应商与模型，在用于试验的项目目录运行 `mini -m '<供应商/模型名>' -t '<任务描述>' -o '<轨迹路径>'`。它可能调用模型 API；首次运行还会进入配置流程。学习时保留默认 `confirm`，先检查模型提出的命令。真实模型的供应商、凭据和可用性以自己的环境为准，本地轨迹没有验证它们。

| 我想改变什么 | 配置或入口 | 影响 |
| --- | --- | --- |
| 限制循环长度 | `agent.step_limit`，默认 `0` 表示不限制；例如 `-c mini.yaml -c agent.step_limit=4` | 限制模型请求次数，不等于命令条数。指定 `-c` 时要显式带上基础 YAML，否则不自动加载默认配置。 |
| 控制费用、时间和格式重试 | `cost_limit=3.0`，`wall_time_limit_seconds=0`，`max_consecutive_format_errors=3` | 时间限制默认关闭；连续格式错误计数在正常一步后清零。 |
| 选择确认方式 | `mini.yaml` 默认 `mode: confirm`；[InteractiveAgent](src/minisweagent/agents/interactive.py) 另支持 `human`、`yolo` | `confirm` 对未匹配白名单的动作询问确认；`human` 由人输入命令；`yolo` 由程序直接执行模型命令。离线脚本用的是 `DefaultAgent`，没有交互确认逻辑。 |
| 调整观察或记录 | `model.observation_template`、`environment.timeout`（本地默认 30 秒）、`mini -o` | 默认 CLI 模板保留长输出的头尾，轨迹仍可保留原始输出；`mini` 默认将轨迹保存到全局配置目录的 `last_mini_run.traj.json`。 |

## 6. 动手验证理解

先看现成测试断言：[Agent 循环测试](https://github.com/SWE-agent/mini-swe-agent/blob/main/tests/agents/test_default.py) 检查退出、限额及观察是否追加；[本地环境测试](https://github.com/SWE-agent/mini-swe-agent/blob/main/tests/environments/test_local.py) 检查退出码、工作目录、标准错误和超时；[工具调用测试](https://github.com/SWE-agent/mini-swe-agent/blob/main/tests/models/test_actions_toolcall.py) 检查参数解析和结果配对。安装了 `pytest` 等开发依赖后，可在根目录按需运行 `python -m pytest tests/agents/test_default.py tests/environments/test_local.py tests/models/test_actions_toolcall.py`；本次只阅读了测试。

| 练习 | 从哪里入手 | 看什么、解释什么 |
| --- | --- | --- |
| 分清请求和结果 | [离线轨迹](offline.traj.json) 里找 `cat agent_demo.txt` | 一条消息是命令，下一条才是文件内容。哪个字段记录真实退出码？ |
| 理解多步状态 | 在临时副本的 [离线演示](src/minisweagent/run/offline_demo.py) 把一条普通命令换成 `cd /tmp`，下一条用 `pwd` | 下一轮目录是否改变？为什么文件能保留而 Shell 的当前目录不保留？ |
| 验证终止条件 | 在临时副本中，给离线演示的 `config["agent"]["step_limit"]` 赋值 `2` | 看 `LimitsExceeded` 和调用次数。哪两条动作执行了？为什么没有走到提交？ |
| 区分回放和 Agent 决策 | 对照 [DeterministicModel](src/minisweagent/models/test_models.py) 与 [LitellmModel](src/minisweagent/models/litellm_model.py) 的 `query` | 前者为什么即使看不到观察也能按顺序继续？后者在第几步收到上一条工具结果？ |

延伸阅读：[仓库内控制流说明](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/advanced/control_flow.md)、[轨迹结构](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/usage/output_files.md)、[v2 迁移](https://github.com/SWE-agent/mini-swe-agent/blob/main/docs/advanced/v2_migration.md)、[原 README](README-old.md)、[上游文档](https://mini-swe-agent.com/latest/) 与 [MIT 许可](LICENSE.md)。上游在线文档可能会更新，阅读本地副本时以本仓库源码为准。
