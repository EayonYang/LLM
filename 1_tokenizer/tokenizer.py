"""统一分词入口：选择后端，统一 encode / decode / vocab_size。

在项目根目录中使用：
    import tokenizer
    tok = tokenizer.get_tokenizer("tiktoken", encoding_name="cl100k_base")
    ids = tok.encode("你好，LLM！")
    text = tok.decode(ids)

支持四种 method：
    char          根据 text 构建字符词表。
    tiktoken      加载 tiktoken 的现成编码。
    sentencepiece 加载已训练的 .model 文件。
    bpe           调用同目录 bpe.py 中的 Encoder 实现。
所有方法都统一提供：
    tok.encode(text)      # 返回一维 token ID 列表
    tok.decode(ids)       # 返回文本
    tok.vocab_size        # 模型所需词表大小
    tok.backend           # 原始后端对象，方便研究和调试
SentencePiece 的训练放在调用端，通过原生 SentencePieceTrainer 完成。
本文件只组织调用，不重复实现 bpe.py 中的算法。
"""

import json
from pathlib import Path


class Tokenizer:
    """用一个小包装，统一各分词库的接口。backend 保留原始对象供调试。"""

    def __init__(self, method="tiktoken", *, text=None,
                 encoding_name="cl100k_base", model_name=None, model_path=None):
       
        
        self.method = method.strip().lower()
        self.backend = None

        if self.method != "char" and text is not None:
            raise ValueError("text 只用于构建 char 词表；其他方法加载已有分词器。")

        if self.method == "char":
            if not isinstance(text, str) or not text:
                raise ValueError("char 方法需要非空的训练文本 text。")
            chars = sorted(set(text))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = dict(enumerate(chars))
            self.vocab_size = len(chars)

        elif self.method == "tiktoken":
            import tiktoken

            if model_path is not None:
                raise ValueError("tiktoken 请指定 encoding_name 或 model_name。")
            if model_name is None:
                self.backend = tiktoken.get_encoding(encoding_name)
            else:
                self.backend = tiktoken.encoding_for_model(model_name)
            self.vocab_size = self.backend.n_vocab

        elif self.method == "sentencepiece":
            import sentencepiece as spm

            if model_path is None:
                raise ValueError("sentencepiece 需要 model_path 指向已训练的 .model 文件。")
            path = Path(model_path).expanduser()
            self.backend = spm.SentencePieceProcessor(model_file=str(path))
            self.vocab_size = self.backend.get_piece_size()

        elif self.method == "bpe":
            # 相对导入：调用同一文件夹中的 bpe.py。
            from . import bpe

            if model_path is None:
                # bpe.py 的默认入口：加载/缓存 GPT-2 词表和合并规则。
                self.backend = bpe.get_encoder()
            else:
                # 也支持离线加载：目录中放置 encoder.json 和 vocab.bpe。
                folder = Path(model_path).expanduser()
                encoder = json.loads((folder / "encoder.json").read_text(encoding="utf-8"))
                lines = (folder / "vocab.bpe").read_text(encoding="utf-8").splitlines()
                merges = [tuple(line.split()) for line in lines[1:] if line.strip()]
                self.backend = bpe.Encoder(encoder, merges)
            self.vocab_size = max(self.backend.encoder.values()) + 1

        else:
            raise ValueError("method 必须是 char、tiktoken、sentencepiece 或 bpe。")

    def encode(self, text, **kwargs):
        """字符串 -> 一维整数列表；额外参数直接传给对应后端。"""
        if not isinstance(text, str):
            raise TypeError("encode 的输入必须是字符串。")
        if self.method == "char":
            if kwargs:
                raise TypeError("char.encode 不需要额外参数。")
            return [self.stoi[ch] for ch in text]
        if self.method == "sentencepiece":
            return self.backend.encode(text, out_type=int, **kwargs)
        return self.backend.encode(text, **kwargs)

    def decode(self, ids, **kwargs):
        """一维整数列表 -> 字符串；也接受一维 Tensor / NumPy 数组。"""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = list(ids)
        if self.method == "char":
            if kwargs:
                raise TypeError("char.decode 不需要额外参数。")
            return "".join(self.itos[idx] for idx in ids)
        return self.backend.decode(ids, **kwargs)


def get_tokenizer(method="tiktoken", **kwargs):
    """工厂函数：根据 method 返回具有统一接口的 Tokenizer。"""
    return Tokenizer(method, **kwargs)
