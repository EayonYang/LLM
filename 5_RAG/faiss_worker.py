"""FAISS 子进程。只收向量，不加载 PyTorch 或模型；用 JSON 与 Notebook 交换结果。"""

import json
import sys
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings


class PrecomputedEmbeddings(Embeddings):
    """LangChain 需要 Embeddings 对象；这里的向量已经由父进程计算。"""

    def embed_documents(self, texts):
        raise NotImplementedError("子进程只接收已计算的文档向量。")

    def embed_query(self, text):
        raise NotImplementedError("子进程只接收已计算的查询向量。")


def run(operation, index_dir, data):
    embeddings = PrecomputedEmbeddings()
    if operation == "build":
        store = FAISS.from_embeddings(
            zip(data["texts"], data["vectors"], strict=True), embeddings,
            metadatas=data["metadata"], ids=data["ids"], normalize_L2=True,
        )
        store.save_local(str(index_dir))
        return {"count": store.index.ntotal, "dimension": store.index.d}
    if operation == "inspect":
        import faiss

        index = faiss.read_index(str(index_dir / "index.faiss"))
        return {"count": index.ntotal, "dimension": index.d}
    if operation == "search":
        # 父进程已通过 load_faiss 的可信路径检查。
        store = FAISS.load_local(
            str(index_dir), embeddings, normalize_L2=True, allow_dangerous_deserialization=True,
        )
        documents = store.similarity_search_by_vector(data["vector"], k=data["k"])
        return [doc.id for doc in documents]
    raise ValueError(f"未知的 FAISS 操作：{operation}")


if __name__ == "__main__":
    action, directory = sys.argv[1:]
    print(json.dumps(run(action, Path(directory), json.load(sys.stdin))))
