# 复现指南

[项目首页](../README.md) · [实验复盘](experiments.md) · [来源与许可](sources.md)

所有顶层命令均从仓库根目录执行。下面按所需资源分层，可以独立复跑检索、注意力和工具调用测试。目录以数字开头，使用 `python -m` 或 `importlib.import_module` 进入模块，避免直接写 `from 2_PreTrain import ...`。

## 1　只用标准库核对数字

```bash
python3 scripts/review_results.py
```

脚本从主 Notebook 的输出中提取两段训练日志，检查轮次是否连续，计算最低验证损失，并从六份报告逐题重算 Hit@3、MRR@3、关键词与引用编号通过率。若明细与汇总不一致会报错。加 `--plot` 会重写 [loss.svg](loss.svg)。自己重新训练时建议另存 Notebook，保留原始输出以便比较。

## 2　在 CPU 上检查代码

建议为核心代码单建 Python 3.11 环境。以下命令适用于 macOS 或 Linux。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python 6_Agent/Agent_from_zero/main.py
(cd 6_Agent/ToolAgent && python -m unittest discover -s tests -v)
(cd 6_Agent/ReActAgent && python -m unittest discover -s tests -v)
```

[核心测试](../tests/test_core.py) 用随机小模型核对因果标签、SFT 掩码及 EOS、LoRA 梯度及合并、KV 缓存跨窗口与分块注意力。Agent 的离线测试分别从子目录运行，避免同名模块互相影响。Mock 模型按预设顺序提出动作，乘法函数实际执行。预期显示 `444` 和 `completed`。

## 3　复跑检索基线

```bash
python -m 5_RAG.run build --index /tmp/llm-tfidf.npz
python -m 5_RAG.run ask "How do I create missing parent directories with Path.mkdir?" --index /tmp/llm-tfidf.npz --top-k 3
python -m 5_RAG.run eval --index /tmp/llm-tfidf.npz --top-k 3 --report /tmp/llm-ranks.json
```

使用仓库内清洗好的 12 篇文档，得到 683 个片段和 5,232 维特征。默认 `ask` 展示检索片段。默认题集为 [python312_benchmark.jsonl](../5_RAG/data/python312/python312_benchmark.jsonl)，含答案关键词。`python_docs_eval.jsonl` 是早期纯来源题集，`eval.jsonl` 对应另一组示例文档，不适用于此基线。`fetch-kb` 会重新下载或清洗数据，文档版本变化可能改变片段编号和结果。

语义检索、MLX 量化和 LangChain 流程见 [RAG 说明](../5_RAG/README.md)。Notebook 默认从仓库的上一级目录读取 `Qwen3-Embedding-0.6B`，可修改第 5 节的 `embedding_model` 和 [langchain_rag.py](../5_RAG/langchain_rag.py) 中的 `EMBEDDING_MODEL`。仅加载自己构建且可信的 FAISS 索引。生成端另用 `Qwen/Qwen2.5-0.5B-Instruct`。

## 4　从训练到偏好优化

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab LLM_test.ipynb
```

1. 在根目录打开 Notebook，选择当前环境内核。第 1 节保留 `MODEL_BACKEND = "local"`。Tiny Shakespeare 随仓库提供。tiktoken 首次使用可能联网获取词表。若有 SentencePiece 模型，可放在 `data/tok400.model`，没有则跳过此项。HF 权重路径为独立选项，需能访问模型或有本地缓存。
2. 第 2 节使用 `train_config.epochs = 500`。初次检查可调为 1。验证损失下降时写入 `2_PreTrain/checkpoint/local-best.pt`，运行推理单元后继续第 3 节。每次新训练都可能覆盖同名文件，请另存想保留的检查点。
3. 第 3 节做全量 SFT，学习率 `5e-5`，batch size 为 2，共 200 轮。初次也可调为 1。保存路径是 `3_SFT/checkpoint/sft-best.pt`。LoRA 演示单独运行，只做一次参数更新。
4. 第 4 节使用上一步产出的 SFT 权重。短训练能检查接口，无法复现完整训练的具体数值。运行方式与算法差异见 [4_RL](../4_RL/README.md)。

```bash
python -m 2_PreTrain.kv_cache
python -m 2_PreTrain.flash_attention
python -m 3_SFT.lora
python -m 4_RL.run --method grpo --steps 24
```

## 5　运行带模型的 Agent

[ToolAgent](../6_Agent/ToolAgent/README.md)、[ReActAgent](../6_Agent/ReActAgent/README.md)、[LangChain 与 LangGraph](../6_Agent/Agent_LangChain/README.md)、[Skill 与 MCP](../6_Agent/Skill_MCP/README.md) 各自有依赖。请在相应子目录独立创建环境，按各自 `requirements.txt` 安装。历史记录使用的环境与版本见 [versions.json](../6_Agent/Agent_LangChain/versions.json)。核心 Notebook 和不同示例对 Transformers 的版本要求不同，建议分开安装。

ToolAgent 使用 `local_files_only=True`，事先缓存 `Qwen/Qwen2.5-0.5B-Instruct` 或指定本地目录。远程 MCP 示例会向外部服务发送请求，初次运行可先选择本地工具和本地 MCP。mini-SWE-agent 学习副本包含执行 Shell 命令的环境，先阅读其[离线轨迹](../6_Agent/mini-swe-agent-main/offline.traj.json)，如需运行请在隔离的临时工作目录中操作。

## 本次核验范围

整理时在 macOS 的 CPU 环境使用 Python 3.14.7、PyTorch 2.16.0 核查了两份 Notebook 的文件格式以及 4 项核心测试、14 项 ToolAgent 测试和 16 项 ReActAgent 测试。另用受限批次跑通了主 Notebook 的本地 GPT 预训练、SFT 和 GRPO 路径，并从清洗文档重建了 TF-IDF 基线。

使用原有本地权重核验了 [KV Cache、分块注意力和 LoRA](runs/modules.txt)，以及 [DPO](runs/dpo.txt)、[REINFORCE](runs/reinforce.txt)、[PPO](runs/ppo.txt) 各一步和 [GRPO 24 步](runs/grpo.txt)。权重没有随仓库发布。500 轮预训练、200 轮 SFT、Qwen 检索与生成、联网 MCP 和真实模型 Agent 的完整结果来自原学习材料，本次未全部重跑。
