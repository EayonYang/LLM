"""两种可替换的文本编码器：词项匹配基线，以及 Qwen3 语义向量。"""

import re
from collections import Counter
from importlib.util import find_spec

import numpy as np

from .model_files import resolve_hf_model


def _terms(text):
    """负责将文本切分成词项：英文按词，汉字保留单字和相邻双字。"""
    terms = []
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if part[0].isascii():
            terms.append(part)
        else:
            terms.extend(part)
            terms.extend(part[i:i + 2] for i in range(len(part) - 1))
    return terms


class TfidfEmbedder:
    """基于TF-IDF（Term Frequency–Inverse Document Frequency，词频–逆文档频率）的文本向量化器。
    目的：将文本转换成一个固定维度的数值向量，使计算机能够通过向量计算文本之间的相似性；
    TF-IDF 会建立一个统一的词汇表，然后将每篇文档转换成一个向量。每个维度代表一个词，数值表示该词对当前文档的重要程度；
    TF-IDF：词频*逆文档频率【衡量一个词在整个语料库中多稀有】。一个词词频很高，但是在所有文档中都出现了就不具有区分度了
    """

    def __init__(self, vocabulary, idf):
        # 定义变量：词汇表
        self.vocabulary = vocabulary
        # 定义变量：每个词项对应的 IDF 权重
        self.idf = np.asarray(idf, dtype=np.float32)

    @classmethod
    def fit(cls, documents):
        # 1.从语料库学习词汇表和2.IDF

        #! 1.把文档中的每一个字母/词计数，得到每一个词在文章中的出现频率【一个文档出现多次也算一次，用set实现】
        frequencies = Counter(term for text in documents for term in set(_terms(text)))
        if not frequencies:
            raise ValueError("文档没有可用于 TF-IDF 的词项。")
        vocabulary = {term: index
                      for index, term in enumerate(sorted(frequencies))}
        #! 2.计算平滑IDF，提高少见词的权重；当前语料中到处都有的词权重较低。
        idf = [1 + np.log((1 + len(documents)) / (1 + frequencies[term])) for term in vocabulary]
        return cls(vocabulary, idf)

    def encode(self, texts, *, is_query=False):
        # 将文本转换为向量
        # 1.创建全零向量：文件数*词汇表
        vectors = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float32)
        # 2.遍历每一篇文件，
        for row, text in enumerate(texts):
            # 统计当前文档中的词频，获得单词在词汇表中的索引
            for term, count in Counter(_terms(text)).items():
                column = self.vocabulary.get(term)
                if column is not None:
                    # 计算TF-IDF
                    vectors[row, column] = count * self.idf[column]
        return vectors

    def spec(self):
        # 保存模型配置
        return {"kind": "tfidf", "vocabulary": self.vocabulary, "idf": self.idf.tolist()}


class QwenEmbedder:
    """用 Qwen3-Embedding 的最后一个有效 token 表示整段文本。"""

    QUERY_INSTRUCTION = "Given a question, retrieve passages that answer it"

    def __init__(self, model_name, *, device, max_length=512, batch_size=4,
                 query_instruction=QUERY_INSTRUCTION, revision=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name, local_only = resolve_hf_model(model_name)
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        options = {"revision": revision, "local_files_only": local_only}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **options)
        # 有 Accelerate 时直接加载到目标设备，避免同时保留完整的 CPU 与 GPU 权重。
        direct = str(device) != "cpu" and find_spec("accelerate") is not None
        placement = {"device_map": {"": device}} if direct else {}
        self.model = AutoModel.from_pretrained(
            self.model_name, dtype="auto", **options, **placement,
        ).eval()
        if not direct:
            self.model.to(device)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        if not 0 < max_length <= getattr(self.model.config, "max_position_embeddings", max_length):
            raise ValueError("Embedding max_length 必须在模型的上下文窗口内。")
        if batch_size < 1:
            raise ValueError("batch_size 必须为正。")

    def encode(self, texts, *, is_query=False):
        torch = self.torch
        if is_query:
            # Qwen 检索方式：给查询加任务说明，文档不加。
            texts = [f"Instruct: {self.query_instruction}\nQuery:{text}" for text in texts]
        device = next(self.model.parameters()).device
        parts = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(
                    texts[start:start + self.batch_size], padding=True,
                    truncation=True, max_length=self.max_length, return_tensors="pt",
                ).to(device)
                hidden = self.model(**batch, use_cache=False).last_hidden_state
                # 用 attention mask 找最后一个有效 token，避免把 padding 取成向量。
                mask = batch["attention_mask"].bool()
                positions = torch.arange(mask.shape[1], device=device)
                last = positions.masked_fill(~mask, -1).max(dim=1).values
                if (last < 0).any():
                    raise ValueError("编码后出现空输入。")
                pooled = hidden[torch.arange(mask.shape[0], device=device), last]
                parts.append(pooled.float().cpu().numpy())
        return np.concatenate(parts, axis=0)

    def spec(self):
        return {"kind": "qwen", "model_name": self.model_name,
                "max_length": self.max_length, "query_instruction": self.query_instruction,
                "revision": self.revision}


def create_qwen_embedder(model_name, *, device, backend="torch", **options):
    """建库和从索引恢复时共用入口；只有选 MLX 才导入它的实现。"""
    if backend == "mlx":
        from .embeddings_mlx import MLXQwenEmbedder

        return MLXQwenEmbedder(model_name, device=device, **options)
    if backend == "torch":
        return QwenEmbedder(model_name, device=device, **options)
    raise ValueError(f"未知的 Qwen 编码后端：{backend!r}")


def restore_embedder(spec, *, device):
    """用入库时的词表或模型配置编码问题，保证同一向量空间。"""
    if spec["kind"] == "tfidf":
        return TfidfEmbedder(spec["vocabulary"], spec["idf"])
    if spec["kind"] == "qwen":
        options = {key: value for key, value in spec.items() if key != "kind"}
        return create_qwen_embedder(**options, device=device)
    raise ValueError(f"未知的编码器：{spec['kind']!r}")
