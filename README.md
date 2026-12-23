# 从一个 token 到一次工具调用

用 PyTorch 复现小型 GPT，追踪它如何学会续写、回答指令，再用检索和工具完成任务。这个仓库记录了我在六个阶段反复追问的一个问题：**模型看起来做对了，我能用什么证据验证它？**

[实验复盘](docs/experiments.md) · [复现指南](docs/reproduce.md) · [主 Notebook](LLM_test.ipynb) · [早期推导](LLM_test-v1.ipynb) · [数据和代码来源](docs/sources.md)

## 三个值得先看的结果

- **训练 500 轮，为什么加载第 24 轮？** 在 Tiny Shakespeare 上，第 24 轮的验证损失最低，为 5.7095。之后训练损失从 4.5493 降至 3.9892，验证损失却升至 6.2378。这个分岔解释了 [保存最佳权重的条件](trainer.py)。
- **检索命中 12 题，为什么只有 8 题通过关键词检查？** 在 [8B 语义检索报告](5_RAG/data/python312/reports/qwen-8B-mlx-int8-instruct.json) 中，`Path.mkdir` 的首个片段就包含关键参数，生成模型却提出了 `mkpath`。这促使我分开检查文档、片段、回答和引用。
- **算出 444，为什么测试失败？** 任务要求先计算 `37 × 12`，再把结果乘 2。[一次原生工具调用](6_Agent/Agent_LangChain/run_native_limit.log) 在 444 就结束了。[显式图的执行记录](6_Agent/Agent_LangChain/run_langgraph.log) 则能追踪到第二次调用的参数 `444, 2` 和结果 888。

![预训练和 SFT 的逐轮训练与验证损失，圆点标记最低验证损失](docs/loss.svg)

曲线来自 [Notebook](LLM_test.ipynb) 保留的 500 轮预训练和 200 轮 SFT 输出。两图纵轴范围不同，SFT 只对回答和结束符计分，两阶段的损失绝对值不宜直接比较。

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

## 快速核对结果

只要有 Python 3.10+，就能从已保存的逐轮输出和六份 JSON 明细重新计算表中指标，无需模型权重。

```bash
git clone https://github.com/EayonYang/LLM.git
cd LLM
python3 scripts/review_results.py
```

要动手做一个实验，可以先用 CPU 对随机构造的小模型做一致性测试，再从仓库内的 Python 3.12 文档重建索引。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m 5_RAG.run build --index /tmp/llm-tfidf.npz
python -m 5_RAG.run eval --index /tmp/llm-tfidf.npz --top-k 3
```

基线包含 683 个片段。预期结果为 `Hit@3=0.833`、`MRR@3=0.750`。完整训练、离线 Agent 测试、可选模型和环境说明见[复现指南](docs/reproduce.md)。

## 下一步

我会优先补两类证据。第一类是留出评估，把复述任务按词长、词频和 token 数分组，观察 `King → Crown` 这类错误是否集中在特定条件下。第二类是逐条证据标注，给 RAG 增加无答案问题，检查模型能否在缺乏依据时拒答。具体对照设计见[实验复盘](docs/experiments.md)。

本仓库用于学习和复现。SFT 仅有 6 条训练、3 条验证样例，候选式 GRPO 仅留出 1 个输入，RAG 仅有 12 道题。结果用于分析这些样例里的行为，无法据此给算法或模型做通用排名。

自有部分沿用 [MIT License](LICENSE)。课堂代码、上游项目与数据的出处及适用许可见[来源说明](docs/sources.md)。
