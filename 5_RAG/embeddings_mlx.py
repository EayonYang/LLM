"""Apple 芯片上的 Qwen3 Embedding，直接使用官方 Safetensors 权重。"""

import json
import logging
from pathlib import Path

import numpy as np

from .embeddings import QwenEmbedder
from .model_files import INDEX, resolve_hf_model


logger = logging.getLogger(__name__)


class MLXQwenEmbedder:
    """保持与 Transformers 编码器相同的查询格式和 last-token pooling。"""

    def __init__(self, model_name, *, device, max_length=512, batch_size=8,
                 query_instruction=QwenEmbedder.QUERY_INSTRUCTION, revision=None, bits=None):
        try:
            import mlx.core as mx
            from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
        except ImportError as error:
            raise ValueError("MLX 编码器需要 Apple 芯片和 mlx-lm，请在当前环境安装 mlx-lm。") from error
        from transformers import AutoTokenizer

        self.model_name, local = resolve_hf_model(model_name)
        if not local:
            raise ValueError("MLX 编码器需要已下载的 Qwen3-Embedding 模型目录。")
        if str(device) not in {"cpu", "mps"}:
            raise ValueError("MLX 编码器支持 --device cpu 或 mps。")
        self.mx = mx
        self.device = mx.cpu if str(device) == "cpu" else mx.gpu
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self.revision = revision
        self.bits = bits
        if bits not in (None, 8):
            raise ValueError("MLX 量化参数支持 8 bit。")

        directory = Path(self.model_name)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "qwen3":
            raise ValueError("此 MLX 编码器支持 Qwen3-Embedding。")
        if not 0 < max_length <= config["max_position_embeddings"] or batch_size < 1:
            raise ValueError("请检查 Embedding 的 max_length 和 batch_size。")
        self.hidden_size = config["hidden_size"]
        index = directory / INDEX
        names = ["model.safetensors"]
        if index.is_file():
            names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        with mx.stream(self.device):
            self.model = Qwen3Model(ModelArgs.from_dict(config))
            weights = [(name.removeprefix("model."), tensor) for file in names
                       for name, tensor in mx.load(str(directory / file)).items()]
            self.model.load_weights(weights, strict=True)
            del weights
            if bits is not None:
                self._quantize_model()
            self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.tokenizer.padding_side = "right"

    def _quantize_model(self):
        import mlx.nn as nn

        # 逐层量化并立即求值，以减少原始权重和量化权重同时占用的内存。
        for layer in self.model.layers:
            nn.quantize(layer, group_size=64, bits=self.bits)
            self.mx.eval(layer.parameters())
        self.model.embed_tokens = self.model.embed_tokens.to_quantized(group_size=64, bits=self.bits)
        self.mx.eval(self.model.embed_tokens.parameters())

    def encode(self, texts, *, is_query=False):
        if is_query:
            texts = [f"Instruct: {self.query_instruction}\nQuery:{text}" for text in texts]
        ids = self.tokenizer(texts, truncation=True, max_length=self.max_length)["input_ids"]
        lengths = [len(item) for item in ids]
        if not lengths or min(lengths) == 0:
            raise ValueError("编码输入不能为空。")

        # 相近长度放进同一批，减少 padding，再按输入顺序填回向量矩阵。
        order = sorted(range(len(texts)), key=lengths.__getitem__)
        vectors = np.empty((len(texts), self.hidden_size), dtype=np.float32)
        mx = self.mx
        with mx.stream(self.device):
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                batch = self.tokenizer.pad({"input_ids": [ids[i] for i in rows]},
                                           padding=True, return_tensors="np")
                hidden = self.model(mx.array(batch["input_ids"]))
                # 因果注意力下，最后一个有效 token 看不到它右侧的 padding。
                last = mx.array([lengths[i] - 1 for i in rows])
                vectors[rows] = np.array(hidden[mx.arange(len(rows)), last].astype(mx.float32))
                if len(order) >= 64 and start % (8 * self.batch_size) == 0:
                    logger.info("已编码 %d/%d 个片段", start + len(rows), len(order))
        return vectors

    def spec(self):
        return {"kind": "qwen", "backend": "mlx", "model_name": self.model_name,
                "max_length": self.max_length, "query_instruction": self.query_instruction,
                "revision": self.revision, "bits": self.bits}
