"""用 LangChain 实现 Python 文档问答：加载 → 切片 → 建库 → 双路召回 → RRF → 生成。"""

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embeddings import QwenEmbedder
from .model_files import resolve_hf_model


RAG_DIR = Path(__file__).resolve().parent
DOCS_DIR = RAG_DIR / "data" / "python312" / "clean-12"
INDEX_DIR = RAG_DIR / "kb" / "python312-faiss"
EMBEDDING_MODEL = RAG_DIR.parents[1] / "Qwen3-Embedding-0.6B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


#! 1. 数据准备：LangChain loader 只读取 clean-12 内的 .txt；sources.json 只用于回溯。
def load_documents():
    loader = DirectoryLoader(
        str(DOCS_DIR), glob="*.txt", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = sorted(loader.load(), key=lambda doc: doc.metadata["source"])
    if not documents:
        raise ValueError(f"没有在 {DOCS_DIR} 找到 .txt 文档。")

    urls = json.loads((DOCS_DIR / "sources.json").read_text(encoding="utf-8"))["sources"]
    for doc in documents:
        name = Path(doc.metadata["source"]).name
        doc.metadata.update(source=name, url=urls.get(name))
    return documents


def split_documents(documents, *, chunk_size=900, chunk_overlap=140):
    # 优先按段落、换行和空格切分，超长文本才细切；900/140 的单位都是字符。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        chunk_id = f'{chunk.metadata["source"]}:{chunk.metadata["start_index"]}'
        # FAISS 用 id 存文档；EnsembleRetriever 用 metadata 中的同一个键合并两路结果。
        chunk.id = chunk_id
        chunk.metadata["chunk_id"] = chunk_id
    return chunks


#! 2. 建库：项目的 Qwen 编码器保留 last-token pooling 与查询指令；FAISS 调用 LangChain 接口。
class QwenEmbeddings(Embeddings):
    def __init__(self, model=EMBEDDING_MODEL, *, device="cpu"):
        self.encoder = QwenEmbedder(model, device=device, max_length=320, batch_size=8)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.encode([text], is_query=True)[0].tolist()


def _index_settings(chunks, embeddings):
    # 保留文档快照的摘要和检索模型配置，避免改了切片或模型却读到旧索引。
    payload = [[doc.id, doc.page_content, doc.metadata] for doc in chunks]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {"chunks_sha256": hashlib.sha256(encoded).hexdigest(),
            "embedding": embeddings.encoder.spec()}


def _faiss_request(operation, index_dir, data=None):
    # PyTorch留在Notebook；FAISS 使用另一个Python进程，避免两份OpenMP在同一进程相遇。
    worker = Path(__file__).with_name("faiss_worker.py")
    process = subprocess.run(
        [sys.executable, str(worker), operation, str(index_dir)],
        input=json.dumps(data or {}), text=True, encoding="utf-8", capture_output=True,
    )
    if process.returncode != 0:
        details = process.stderr.strip() or process.stdout.strip() or "子进程没有输出。"
        raise RuntimeError(f"FAISS {operation} 失败（退出码 {process.returncode}）：{details}")
    return json.loads(process.stdout)


@dataclass(frozen=True)
class FaissIndex:
    """Notebook 持有的是索引路径和编码器，不直接持有 FAISS 的原生对象。"""

    directory: Path
    embeddings: Embeddings
    count: int
    dimension: int

    def search_ids(self, question, *, k):
        vector = self.embeddings.embed_query(question)
        if len(vector) != self.dimension:
            raise ValueError("查询向量维度与 FAISS 索引不一致，请检查 Embedding 模型。")
        # directory:FAISS索引文件所在的目录路径。{}字典给出搜索的具体参数
        # 在self.directory指定的FAISS索引里，找出与 vector 最相似的 k 个向量。
        return _faiss_request("search", self.directory, {"vector": vector, "k": k})


def build_faiss(chunks, embeddings, *, index_dir=INDEX_DIR):
    index_dir = Path(index_dir)
    texts = [doc.page_content for doc in chunks]
    # PyTorch 计算向量，再把普通 Python 数据交给独立进程里的 LangChain FAISS。
    info = _faiss_request("build", index_dir, {
        "texts": texts,
        "vectors": embeddings.embed_documents(texts),
        "metadata": [doc.metadata for doc in chunks],
        "ids": [doc.id for doc in chunks],
    })
    settings = _index_settings(chunks, embeddings)
    (index_dir / "manifest.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return FaissIndex(index_dir, embeddings, **info)


def load_faiss(chunks, embeddings, *, index_dir=INDEX_DIR, trusted=False):
    # LangChain 的 .pkl 只能加载自己刚构建或明确可信的本地文件。
    if not trusted:
        raise ValueError("只允许读取自己构建的可信 FAISS 索引；确认后传 trusted=True。")
    index_dir = Path(index_dir)
    saved = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if saved != _index_settings(chunks, embeddings):
        raise ValueError("文档、切片或 Embedding 配置变了，请重新建库。")
    if not (index_dir / "index.pkl").is_file():
        raise FileNotFoundError(f"缺少 {index_dir / 'index.pkl'}，请重新建库。")
    info = _faiss_request("inspect", index_dir)
    if info["count"] != len(chunks):
        raise ValueError("FAISS 索引的向量数量与当前片段不一致，请重新建库。")
    return FaissIndex(index_dir, embeddings, **info)


#! 3. 多路召回：BM25 负责词项，FAISS负责语义。两路各取 candidate_k 条候选。
def bm25_tokens(text):
    # 英文和 Python API：Path.mkdir 拆为 path、mkdir，exist_ok 仍是一个词。
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_retrievers(chunks, store, *, candidate_k=12):
    if candidate_k < 1:
        raise ValueError("candidate_k 必须为正。")

    #! 用chunks构建BM25索引,preprocess_func=bm25_tokens指定分词函数
    bm25 = BM25Retriever.from_documents(chunks, k=candidate_k,
                                        preprocess_func=bm25_tokens)
    # ID找chunk文档
    docs_by_id = {doc.id: doc for doc in chunks}

    #! 自定义稠密检索
    def search_dense(question):
        # 父进程编码问题 → 子进程搜索 → 父进程按片段 ID 找回原文。
        # 调用向量存储的自定义方法search_ids，返回相似度最高的candidate_k个片段的ID列表
        ids = store.search_ids(question, k=candidate_k)
        return [docs_by_id[chunk_id] for chunk_id in ids]

    # 返回两个检索器：bm25是标准的BM25Retriever，第二个是一个RunnableLambda，包装了自定义的search_dense函数。
    # RunnableLambda把普通函数包装成LangChain的Runnable，使其支持.invoke()、.batch() 以及和其它Runnable 组合。包装后，dense.invoke(question)等价于search_dense(question)，返回Document列表.因此可以继续传给 EnsembleRetriever 或被 .invoke(query) 调用。
    return bm25, RunnableLambda(search_dense)


# 4. RRF 融合：同一片段的贡献为两路 1 / (c + 名次) 之和；名次从 1 开始。
def retrieve(question, bm25, dense, *, top_k=4, rrf_c=60):
    if not question.strip() or not 1 <= top_k <= bm25.k or rrf_c < 1:
        raise ValueError("问题不能为空，并且需要 1 <= top_k <= candidate_k、rrf_c >= 1。")

    # Query查询中提取出的关键词集合，就是对question分词
    terms = set(bm25_tokens(question))
    #! 对 BM25 召回invoke的每个文档chunk，用bm25_tokens分词后与terms求交集，只有包含至少一个关键词的文档才保留
    bm25_hits = [doc for doc in bm25.invoke(question)
                 if terms.intersection(bm25_tokens(doc.page_content))] if terms else []
    #! 直接拿到向量检索器返回的前candidate_k个文档
    dense_hits = dense.invoke(question)
    #! 构建融合器，EnsembleRetriever 是 LangChain 提供的多路检索融合类，基于加权倒数排名融合（Weighted Reciprocal Rank Fusion）工作
    fusion = EnsembleRetriever(retrievers=[bm25, dense], weights=[1.0, 1.0],
                               c=rrf_c, id_key="chunk_id") #id_key用于判定两个检索结果是否属于“同一文档”的唯一标识键
    # 调用库的融合方法，weighted_reciprocal_rank是EnsembleRetriever内部实际执行RRF 融合的方法.
    # 正常情况下，调用 fusion.invoke(query) 时，它会自动分别调用两个检索器再融合。但这段代码已经提前拿到了 bm25_hits 和 dense_hits，所以直接把这个方法拿出来用，传入两份榜单，避免重复检索。
    fused = fusion.weighted_reciprocal_rank([bm25_hits, dense_hits])[:top_k]
    return {"bm25": bm25_hits, "dense": dense_hits, "rrf": fused}


# 5. LLM 生成：结构化消息 → 模型原生聊天模板 → 本地 Instruct → 回答字符串。
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the excerpts. Give the exact Python API or argument when present. "
               "Use the question's language, be concise, and cite evidence as [1], [2], etc. "
               "If the excerpts do not answer the question, say so."),
    ("human", "Excerpts:\n{context}\n\nQuestion: {question}"),
])


def build_answer_chain(model=INSTRUCT_MODEL, *, device="cpu", max_new_tokens=96):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    model, local_only = resolve_hf_model(model, for_generation=True)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
    causal_lm = AutoModelForCausalLM.from_pretrained(model, dtype="auto", local_files_only=local_only).eval()
    pipe = pipeline(
        "text-generation", model=causal_lm, tokenizer=tokenizer, device=device,
        max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False, add_special_tokens=False,
    )

    def apply_chat_template(value):
        messages = [{"role": role, "content": msg.content}
                    for role, msg in zip(("system", "user"), value.to_messages(), strict=True)]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # | 是 LangChain 的 LCEL：把左侧组件的输出作为右侧组件的输入。
    return PROMPT | RunnableLambda(apply_chat_template) | HuggingFacePipeline(pipeline=pipe) | StrOutputParser()


def answer(question, hits, chain):
    if not hits:
        return "没有找到可以用于回答的证据。"
    context = "\n\n".join(
        f'[{number}] {doc.metadata["source"]}\n{doc.page_content}'
        for number, doc in enumerate(hits, start=1)
    )
    return chain.invoke({"context": context, "question": question}).strip()
