# 从一个 token 到一次工具调用

用 PyTorch 复现小型 GPT，追踪它如何学会续写、回答指令，再用检索和工具完成任务。这个仓库记录了我在六个阶段反复追问的一个问题：**模型看起来做对了，我能用什么证据验证它？**

[实验复盘](docs/experiments.md) · [复现指南](docs/reproduce.md) · [主 Notebook](LLM_test.ipynb) · [早期推导](LLM_test-v1.ipynb) · [数据和代码来源](docs/sources.md)


## 六个阶段的学习路线

| 阶段 | 我想弄清的问题 | 代码和记录 |
| --- | --- | --- |
| 01 分词与样本 | 同一句话为什么会得到不同长度的序列？输入和预测目标怎样相差一位？ | [四种分词接口](1_tokenizer/tokenizer.py) · [BPE](1_tokenizer/bpe.py) · [Dataset](data_loader.py) |
| 02 GPT 预训练 | 因果掩码如何遮住未来？复用 KV 或分块计算后，输出是否一致？ | [GPT](2_PreTrain/gpt.py) · [注意力推导](2_PreTrain/attention_notes.md) · [训练器](trainer.py) |
| 03 SFT 与 LoRA | 如何只监督回答？冻结基座后第一步梯度流向哪里？ | [训练样例](3_SFT/data/train.jsonl) · [LoRA 笔记](3_SFT/lora_notes.md) · [实现](3_SFT/lora.py) |
| 04 偏好与奖励 | DPO 怎样比较两条回答？组内奖励上升能否迁移到留出词？ | [算法对照](4_RL/README.md) · [统一入口](4_RL/run.py) · [奖励与任务](4_RL/tasks.py) |
| 05 RAG | 关键词、稠密向量和排序融合各自漏掉了什么？ | [检索实践](5_RAG/README.md) · [12 道题](5_RAG/data/python312/python312_benchmark.jsonl) · [逐题报告](5_RAG/data/python312/reports) |
| 06 Agent | 模型提出动作后，谁校验参数、执行函数、回填观察并决定停止？ | [协议对照](6_Agent/README.md) · [LangGraph](6_Agent/Agent_LangChain/README.md) · [Skill 与 MCP](6_Agent/Skill_MCP/README.md) |

前四阶段围绕本地 GPT 展开。RAG 和 Agent 实验另用 Qwen 系列模型，方便单独观察检索和工具执行。早期 Notebook 保留 Bigram、矩阵加权和自注意力的课堂推导。主 Notebook 串起训练与检索，Agent 放在独立子项目中。


## 下一步

我会优先补两类证据。第一类是留出评估，把复述任务按词长、词频和 token 数分组，观察 `King → Crown` 这类错误是否集中在特定条件下。第二类是逐条证据标注，给 RAG 增加无答案问题，检查模型能否在缺乏依据时拒答。具体对照设计见[实验复盘](docs/experiments.md)。

本仓库用于学习和复现。SFT 仅有 6 条训练、3 条验证样例，候选式 GRPO 仅留出 1 个输入，RAG 仅有 12 道题。结果用于分析这些样例里的行为，无法据此给算法或模型做通用排名。

自有部分沿用 [MIT License](LICENSE)。课堂代码、上游项目与数据的出处及适用许可见[来源说明](docs/sources.md)。
