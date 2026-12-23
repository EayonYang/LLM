# RAG 学习示例

从 `LLM_test.ipynb` 第五部分按顺序运行。5-1 手写切片、TF-IDF、Qwen Embedding、余弦搜索和 RRF；5-2 用 LangChain 实现 **Loader → Chunker → FAISS → BM25 + 向量召回 → RRF → 本地 Instruct**。

5-2 的代码都在 `langchain_rag.py`。在运行 Notebook 的 Python 环境安装依赖 `python -m pip install -r 5_RAG/requirements-langchain.txt`。5-2 只使用 `data/python312/clean-12`，索引保存在 `kb/python312-faiss`。首次运行构建并保存 FAISS，后续可直接重载本机可信索引；修改文档、切片或编码器后设 `LC_REBUILD = True`。BM25 每次用同一批切片建在内存。生成端用本地 Qwen2.5-0.5B-Instruct。

5-2 会在同一个 Python 环境启动独立的 `faiss_worker.py` 进程。Notebook 中的 PyTorch 只负责 Qwen 编码；FAISS 子进程只负责建库、读索引和向量搜索。即使原生库异常退出，也会转换成 Python 报错，不会终止 Notebook 内核。`llm` 和专用 RAG 内核都可用。

手写版也可从项目根目录用终端跑。默认读取 `data/python312/clean-12` 和同目录的 12 道评估题：

```bash
# 如需重新抓取才执行 python -m 5_RAG.run fetch-kb --limit 12
python -m 5_RAG.run build --index /tmp/rag-tfidf.npz
python -m 5_RAG.run ask "How do I create missing parent directories with Path.mkdir?" \
  --index /tmp/rag-tfidf.npz --top-k 3
python -m 5_RAG.run eval --index /tmp/rag-tfidf.npz --top-k 3
```

默认只检索。传 `--generator hf --model Qwen/Qwen2.5-0.5B-Instruct` 可接 Instruct 模型，或传 `--generator local --model` 和项目格式的 `.pt` 路径。小上下文模型可能塞不下 900 字符的片段；可以减小切片后重新建库。只换生成模型不需要重建索引。

- `documents.py`：文件 → 带来源编号的文本片段。增大切片能带进更多上下文，也可能混入干扰信息。
- `embeddings.py`：TF-IDF 是词项基线；Qwen 把每段文本表示成一个向量，查询加检索指令，文档不加。
- `retrieval.py`：L2 归一化后做矩阵乘向量，再按相似度取 Top-K。小库用精确搜索，大库再考虑近似近邻。
- `answering.py`：用生成端 tokenizer 计算预算、拼入完整证据。输出的来源是实际传给模型的片段；引用编号由模型生成，仍需要核对。
- `data/python312/python312_benchmark.jsonl`：按来源评估检索。Hit@K 表示前 K 项至少命中一个标注来源，MRR@K 是首个命中名次倒数的平均值。这两项不衡量回答质量。

先比较检索指标，再逐条核对生成是否得到正确答案、是否确实受引文支持。没有匹配证据的情况也应单独测试；稠密向量几乎总能找到最近项，`--min-score` 应在自己的验证集上校准，相似度不是答对的概率。

## 用本机下载的 Qwen 权重

`--embedding-model` 和 HF 生成端的 `--model` 都可以接完整目录，或者其中一个采用官方命名的 Safetensors 分片。分片路径只是入口：程序仍根据同目录的 `model.safetensors.index.json` 加载整套权重。先检查文件清单，不加载权重：

```bash
python -m 5_RAG.run check-model $HOME/Downloads/model-00003-of-00004.safetensors
```

该文件是 Qwen3-Embedding-8B 的第 3 片，用在检索端。可以建独立目录，用符号链接复用已下载的分片，再补齐其他文件：

```bash
dest="$HOME/Downloads/Qwen3-Embedding-8B"
mkdir -p "$dest"
ln -s "$HOME/Downloads/model-00003-of-00004.safetensors" "$dest/model-00003-of-00004.safetensors"
hf download Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af \
  config.json tokenizer_config.json tokenizer.json model.safetensors.index.json \
  model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00004-of-00004.safetensors \
  --local-dir "$dest"
python -m 5_RAG.run check-model "$dest"
```

如果终端找不到 `hf`，先激活安装了 `huggingface_hub` 的 Python 环境。检查通过后，建库时传 `--embedding-model "$dest"`；回答端用 `--generator local --model 你的.pt`，或者 `--generator hf --model 千问Instruct模型目录`。这套 8B Embedding 的权重约 15.2 GB，还需要推理内存；学习或排障可以先用 TF-IDF 或 0.6B 检索模型。不要对这个 Embedding 模型使用生成端参数。

## 中等规模知识库：Python 官方文档

默认 12 篇，也可用 `--limit 1…16` 控制规模。原始 HTML 缓存在 `raw`；正文提取后写到独立的 `clean-12` 目录；`sources.json` 把文本文件名映射到官方 URL，并记录许可证。再次运行时复用缓存；要刷新才加 `--refresh`。

```bash
# 如需重新抓取才执行 python -m 5_RAG.run fetch-kb --limit 12
python -m 5_RAG.run build --docs 5_RAG/data/python312/clean-12 \
  --chunk-size 900 --overlap 140 --index /tmp/rag-python312.npz
python -m 5_RAG.run ask "How do I create missing parent directories with Path.mkdir?" \
  --index /tmp/rag-python312.npz --top-k 3
python -m 5_RAG.run eval --index /tmp/rag-python312.npz \
  --questions 5_RAG/data/python312/python_docs_eval.jsonl --top-k 3
```

想改用 Qwen，在上面的 `build` 加 `--embedding-model "$dest" --embedding-batch-size 1`，并把索引另存为 `/tmp/rag-python312-qwen.npz`。改回答模型不需要重新建库。文档库默认切片 900 字符；你的本地教学 GPT 窗口只有 128 token，长证据可能放不下，建议用较短切片或用有更大上下文的 Instruct 模型。

## 对照词项、语义和混合检索

接口使用 `--retrieval tfidf|dense|hybrid`；`eval` 还支持 `all`。两路必须由同一批 900 字符、重叠 140 字符的片段建库。混合检索先从两路各取 `--candidate-k` 条候选，用 RRF（Reciprocal Rank Fusion）累加 `1 / (rrf_k + rank)`，再返回最终 Top-K。余弦分数和 RRF 分数不能作横向比较。

```bash
rag="5_RAG"
kb="$rag/data/python312"
model="$HOME/Downloads/Qwen3-Embedding-8B"
python -m 5_RAG.run build --docs "$kb/clean-12" --index "$kb/tfidf-12.npz"

# 在运行 Notebook 或终端的同一个 Python 环境安装一次 Apple MLX 依赖。
python -m pip install mlx-lm
python -m 5_RAG.run check-model "$model"
python -m 5_RAG.run build --docs "$kb/clean-12" --chunk-size 900 --overlap 140 \
  --embedding-model "$model" --embedding-backend mlx --embedding-bits 8 \
  --embedding-max-length 320 --embedding-batch-size 16 \
  --device mps --index "$kb/qwen-8B-mlx-int8.npz"

python -m 5_RAG.run eval --index "$kb/tfidf-12.npz" --dense-index "$kb/qwen-8B-mlx-int8.npz" \
  --retrieval all --device mps --questions "$kb/python312_benchmark.jsonl" \
  --top-k 3 --report /tmp/python312-ranks.json

# 独立运行：复用上一步的片段，不需要再次加载 Embedding 模型。
python -m 5_RAG.run eval-generation --model Qwen/Qwen2.5-0.5B-Instruct \
  --retrieval-report /tmp/python312-ranks.json --report /tmp/python312-answers.json \
  --device mps --max-new-tokens 96

python -m 5_RAG.run ask "Which tool can lazily flatten a list of iterables?" \
  --index "$kb/tfidf-12.npz" --dense-index "$kb/qwen-8B-mlx-int8.npz" \
  --retrieval hybrid --device mps --top-k 3
```

本机 8B 对照选 MLX，将官方 Safetensors 的线性层与词嵌入权重逐层量化为 8 bit。模型目录保留原始 BF16 文件。量化设置和编码后端记录在索引里，查询时会按相同配置恢复。想用 Transformers 的原始精度，可以移除两个 MLX 参数并另存索引。

两路使用同一组片段，Embedding 以 320 token 为上限，其中 24 个文档片段在编码时会截断尾部。索引仍保存完整文本，检索命中后生成端可以读取原始片段。改变 token 上限需要重建稠密索引。

分阶段检查：

1. **准备数据**：核对文档清单、来源链接、清洗后正文和代码示例是否完整。检查片段边界是否截断关键参数。
2. **建库**：核对向量矩阵的行数和维度、是否有零向量、模型是否发生 tokenizer 截断。查询编码器必须和入库一致。
3. **检索**：用同样的题目、切片和 Top-K 比较 Hit@K、MRR@K、SourceRecall@K。当前标注粒度是文档文件；实际最好进一步标注支持答案的段落。
4. **上下文**：看命中的文档是否真的进入生成上下文（`gold_in_context`），以及预算裁掉了哪些片段。
5. **生成**：关键词和引用编号用于找问题，不能证明事实正确。应打开报告核对回答的每个主要结论、所引用的原文，以及无证据时是否拒答。要比较检索的影响，使用同一个 Instruct 模型、提示词和输出预算。

第三方模型常见角色：Embedding 的输出是向量；可选的 Reranker 接收问题和候选文本，给二者的相关度评分；Base/Instruct 的生成模型输出 token，Instruct 通常更擅长按证据答题；LoRA 则是需要配套基座的适配器。加载外部模型时，先识别任务和格式，再准备配套的模型配置、tokenizer 和权重，最后用单条样例核对输出类型。不要混用两类模型的 tokenizer。

仓库保留 [0.6B 实验报告](data/python312/reports/qwen-0.6B-instruct.json)，索引需自行重建。用相同的 12 题、同样的三条证据预算和 Qwen2.5-0.5B-Instruct 比较，TF-IDF、0.6B 语义、RRF 的文档 Hit@3 分别是 10/12、11/12、12/12；答案关键词检查分别是 5/12、4/12、5/12。这是小样本教学结果，不是通用排名。查询文本、完整命中文段、单路名次、实际进入 prompt 的片段和生成答案都在报告里。

本机 8B（MLX 8 位）实测：TF-IDF、纯 8B 语义、RRF 的文档 Hit@3 依次是 10/12、12/12、12/12，MRR@3 是 0.750、1.000、0.958。统一用 Qwen2.5-0.5B-Instruct 在 MPS 上生成，关键词检查依次通过 5/12、8/12、5/12，三组均无有效编号引用。`Counter` 题的正确来源在纯 8B 检索排第一，在 RRF 排第二。`Path.mkdir` 题的相关片段进入了三组上下文，生成仍未给出 `parents=True`。详见 `data/python312/reports/qwen-8B-mlx-int8-instruct.json`。
