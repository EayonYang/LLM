"""把 Hugging Face 本地目录或单个分片路径解析成完整模型目录。"""

import json
import re
from pathlib import Path

INDEX = "model.safetensors.index.json"
SHARD_NAME = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")


def resolve_hf_model(model_name, *, for_generation=False):
    """返回 (加载路径或 Hub ID, 是否仅从本地读取)。"""
    original = str(model_name)
    path = Path(original).expanduser()
    if for_generation and "qwen3-embedding" in original.lower():
        raise ValueError("Qwen3-Embedding 用于检索，请通过 --embedding-model使用。")

    local = path.exists() or path.is_absolute() or original.startswith(("./", "../", "~")) \
        or path.suffix == ".safetensors"
    if not local:
        return original, False
    if not path.exists():
        raise FileNotFoundError(f"找不到模型路径：{path}")

    if path.is_dir():
        directory = path
    elif path.suffix == ".safetensors":
        # 解析父目录而不是分片本身：本地目录可能用符号链接复用已经下载的分片。
        directory = path.parent
    else:
        raise ValueError("请传入 Hugging Face 模型目录或 .safetensors 分片。")

    if not path.is_dir() and path.name != "model.safetensors" and not SHARD_NAME.fullmatch(path.name):
        raise ValueError("请提供采用官方命名的 model.safetensors 或 model-xxxxx-of-yyyyy.safetensors。")

    index_path = directory / INDEX
    missing = [name for name in ("config.json", "tokenizer_config.json")
               if not (directory / name).is_file()]
    if not (directory / "tokenizer.json").is_file() and not all(
        (directory / name).is_file() for name in ("vocab.json", "merges.txt")
    ) and not (directory / "tokenizer.model").is_file():
        missing.append("tokenizer.json（或对应的 tokenizer 词表文件）")

    weight_map = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index_path} 中没有有效的 weight_map。")
        if any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
               for name in weight_map.values()):
            raise ValueError(f"{index_path} 含无效的分片文件名。")
        shard_names = set(weight_map.values())
        if path.is_file() and path.name not in shard_names:
            raise ValueError(f"{path.name} 不在此目录的权重索引里，请确认分片来自同一模型版本。")
        missing.extend(name for name in sorted(shard_names) if not (directory / name).is_file())
    elif not (directory / "model.safetensors").is_file() or SHARD_NAME.fullmatch(path.name):
        missing.append(INDEX)
        match = SHARD_NAME.fullmatch(path.name)
        if match is None:
            match = next((SHARD_NAME.fullmatch(part.name)
                          for part in sorted(directory.glob("model-*-of-*.safetensors"))
                          if SHARD_NAME.fullmatch(part.name)), None)
        if match:
            count = int(match[2])
            names = (f"model-{part:05d}-of-{count:05d}.safetensors" for part in range(1, count + 1))
            missing.extend(name for name in names if not (directory / name).is_file())
        else:
            missing.append("model.safetensors 或完整分片")

    if missing:
        raise FileNotFoundError(f"模型目录不完整：{directory}\n缺少：{', '.join(missing)}")

    if for_generation:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        embedding = (directory / "1_Pooling").is_dir() or (directory / "config_sentence_transformers.json").is_file()
        # 官方 Qwen3 Embedding 的 config 也可能写 CausalLM；无绑定、无 lm_head 的基础权重不能生成。
        if (not embedding and config.get("model_type") == "qwen3"
                and config.get("tie_word_embeddings") is False):
            if weight_map is None:
                from safetensors import safe_open

                with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
                    names = weights.keys()
            else:
                names = weight_map
            embedding = "lm_head.weight" not in names
        if embedding:
            raise ValueError("此本地权重用于 Embedding，请用于 --embedding-model；生成端使用 .pt 或 Instruct 模型。")

    return str(directory.resolve()), True
