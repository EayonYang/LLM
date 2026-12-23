"""向量归一化、余弦相似度、精确 Top-K 和索引持久化。

检索方式实现：
- TF-IDF：根据查询词语文档次的重叠程度进行检索
- Qwen检索：利用Qwen向量模型提取语义向量，根据语义相似度检索；
- 混合检索：RRF融合两路检索结果

"""


import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .documents import Chunk


def normalize(rows):
    """避免没有可识别词项的零向量产生 NaN。"""
    rows = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms > 0, norms, 1.0)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] | None = None


class VectorIndex:
    def __init__(self, chunks, vectors, embedder_spec):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder_spec = embedder_spec
        if vectors.ndim != 2 or not len(chunks) or vectors.shape[0] != len(chunks):
            raise ValueError("索引向量的行数必须与非空片段列表一致。")

    @classmethod
    def build(cls, chunks, embedder):
        #! 建库编码
        vectors = normalize(embedder.encode([chunk.text for chunk in chunks]))
        return cls(chunks, vectors, embedder.spec())

    def search(self, query, embedder, *, top_k=3, min_score=None):
        # 1.检查query是否有效
        if not query.strip() or top_k < 1:
            raise ValueError("查询不能为空，top_k 必须为正。")
        # 2.编码器要一致
        if embedder.spec() != self.embedder_spec:
            raise ValueError("查询编码器与索引配置不同；更换编码器后需要重新入库。")
        # 3.对查询进行编码 #! 查询编码
        query_vector = normalize(embedder.encode([query], is_query=True))[0]
        if query_vector.shape != self.vectors.shape[1:]:
            raise ValueError("查询向量与索引维度不符，请使用入库时的编码器。")
        if not query_vector.any():
            return []

        # 4.计算余弦相似度。[N, D] @ [D] = [N]。单位向量点积等于余弦相似度。
        scores = self.vectors @ query_vector
        if min_score is None and self.embedder_spec["kind"] == "tfidf":
            # TF-IDF 只有在 Query 和 Document 存在词项重叠时，通常才会产生正的点积
            min_score = np.finfo(np.float32).eps  # 词项完全无交集时不给无关证据
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        return [
            Hit(self.chunks[index], float(scores[index]))
            for index in ranked if min_score is None or scores[index] >= min_score
        ]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"embedder": self.embedder_spec, "chunks": [asdict(chunk) for chunk in self.chunks]}
        with path.open("wb") as file:
            # 索引保存
            np.savez_compressed(file, vectors=self.vectors, metadata=json.dumps(metadata, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            return cls([Chunk(**row) for row in metadata["chunks"]],
                       archive["vectors"], metadata["embedder"])


def reciprocal_rank_fusion(tfidf_hits, dense_hits, *, top_k, rank_constant=60):
    """RRF：融合名次，不直接相加 TF-IDF 和语义向量的相似度。"""
    # 倒数排名融合，两种方法得到的分数分布、含义、尺度不一样
    if top_k < 1 or rank_constant < 1:
        raise ValueError("top_k 和 RRF 常数必须为正。")
    # scores：  记录每个 Chunk 的 RRF 分数
    # chunks：	保存 Chunk 对象
    # ranks：	记录 Chunk 在不同检索方式中的排名
    scores, chunks, ranks = {}, {}, {}
    # tfidf_hits：TF-IDF检索结果。dense_hits：Dense检索结果。
    # 依次遍历两种检索方法得到的结果，并且对于每一种检索方法依次记录hit的chunk
    for method, hits in (("tfidf", tfidf_hits), ("dense", dense_hits)):
        for rank, hit in enumerate(hits, start=1):
            key = hit.chunk.id # 使用Chunk的ID作为唯一标识。
            chunks[key] = hit.chunk # 保存原始文本片段。
            # 如果Chunk第一次出现，就从0开始累加。后面就在原有分数基础上继续累加。
            # eg：scores["chunk_i"] = 1 / 61 + 1 / 62
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank)
            ranks.setdefault(key, {})[method] = rank
    # 首先按 RRF 分数降序。
    # 如果 RRF 分数相同，优先考虑在某一路排名更靠前的 Chunk。
    # 如果仍然相同，按 Chunk ID 排序，保证结果稳定。
    keys = sorted(scores, key=lambda key: (-scores[key], min(ranks[key].values()), key))
    # 返回融合后的结果。
    return [Hit(chunks[key], scores[key], ranks[key]) for key in keys[:top_k]]


class Retriever:
    """把两套索引放在同一个接口下；生成端只接收 list[Hit]。"""

    def __init__(self, *, tfidf=None, dense=None):
        self.indexes = {"tfidf": tfidf, "dense": dense}
        for method, pair in self.indexes.items():
            if pair is not None:
                expected = {"tfidf": "tfidf", "dense": "qwen"}[method]
                if pair[0].embedder_spec["kind"] != expected:
                    raise ValueError(f"{method} 参数收到不匹配的索引。")
        if tfidf and dense and tfidf[0].chunks != dense[0].chunks:
            raise ValueError("混合检索要求两套索引使用相同文档和切片，请用相同参数重新建库。")

    def _search(self, query, method, top_k, min_score):
        # 统一调用底层检索
        if self.indexes[method] is None:
            raise ValueError(f"缺少 {method} 索引。")
        index, embedder = self.indexes[method]
        return index.search(query, embedder, top_k=top_k, min_score=min_score)

    def search(self, query, *, method="tfidf", top_k=3, candidate_k=12,
               rank_constant=60, min_score=None):

        if method in self.indexes:
            return self._search(query, method, top_k, min_score)
        if method != "hybrid":
            raise ValueError(f"未知检索方式：{method}")
        if min_score is not None:
            raise ValueError("混合检索的 RRF 分数不是余弦相似度；请不要传 --min-score。")
        return self.compare(query, top_k=top_k, candidate_k=candidate_k,
                            rank_constant=rank_constant)["hybrid"]

    def compare(self, query, *, top_k=3, candidate_k=12, rank_constant=60):
        """每条问题只算一次语义向量，在同一批候选上对照三种排序。"""
        if not 1 <= top_k <= candidate_k:
            raise ValueError("需要 1 <= top_k <= candidate_k。")
        tfidf = self._search(query, "tfidf", candidate_k, None)
        dense = self._search(query, "dense", candidate_k, None)
        return {"tfidf": tfidf[:top_k], "dense": dense[:top_k],
                "hybrid": reciprocal_rank_fusion(tfidf, dense, top_k=top_k,
                                                 rank_constant=rank_constant)}
