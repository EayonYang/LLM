# 代码、数据与实验记录的来源

[返回项目](../README.md)

本仓库把课堂练习、带注释的参考实现、训练记录和后续对照实验放到同一条学习路径中。仓库根目录的 [MIT 许可](../LICENSE) 适用于自有部分。下列第三方材料保留各自的来源与许可。

| 材料 | 在仓库中的用途 | 来源 |
| --- | --- | --- |
| GPT 与自注意力教学 | 两份 Notebook 的课程起点、Bigram 和注意力推导 | Andrej Karpathy 的 [Zero to Hero](https://karpathy.ai/zero-to-hero.html) 与 [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) |
| GPT 与 BPE | 对照模型结构、注释张量形状、组织训练和推理接口 | [minGPT](https://github.com/karpathy/minGPT) 及其 [MIT 许可](licenses/minGPT.txt)，[OpenAI GPT-2](https://github.com/openai/gpt-2) 及其[许可](licenses/gpt-2.txt) |
| [Tiny Shakespeare](../data/input.txt) | 预训练和顺序验证切分，1,115,394 个字符 | William Shakespeare 作品的 [char-rnn 教学语料](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) |
| Python 3.12 文档 | 从 HTML 提取正文、清理导航和空白后保存为纯文本。报告保留命中的片段 | Python Software Foundation 及贡献者，[逐篇来源](../5_RAG/data/python312/clean-12/sources.json) · [文档许可](https://docs.python.org/3.12/license.html) · [许可副本](licenses/Python-3.12.txt) |
| Qwen 系列模型 | 稠密检索、问答、Agent 工具调用 | [Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[Embedding 8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)、[Instruct 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| mini-SWE-agent 2.4.6 | 阅读外部项目的控制流，保留带注释的源代码、[中文学习笔记](../6_Agent/mini-swe-agent-main/README.md)和离线示例 | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) · [上游 MIT 许可](../6_Agent/mini-swe-agent-main/LICENSE.md) |

## 怎样区分材料

- [主 Notebook](../LLM_test.ipynb) 保留历史训练输出。整理时改为从项目根目录定位，调整了依赖单元的顺序，移除了本地环境告警和一次未成功加载 HF 权重的错误堆栈。默认本地模型不需要该权重。
- [RAG 报告](../5_RAG/data/python312/reports) 包含逐题排序、模型回答和统计字段。模型的本地绝对路径已替换为公开模型名。报告里的生成文字作为实验观察保留，可能含错误。
- [Agent 对照笔记](../6_Agent/README.md) 记录较早的两种协议。后续版本的 Thought 校验见 [ReActAgent 变更记录](../6_Agent/ReActAgent/CHANGES.md)。[框架实验](../6_Agent/Agent_LangChain/README.md) 保留成功与失败日志。
- [本次 CPU 核验记录](runs) 使用原有本地检查点，去除了机器路径。模型权重、向量索引、下载缓存、虚拟环境、编辑器配置、历史备份与上游项目的发布配置不纳入版本控制。
