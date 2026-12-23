"""读入本地文本，切成可检索且可以回溯来源的片段。"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    url: str | None = None


def load_chunks(directory, chunk_size=200, overlap=30):
    """按字符滑窗切分 UTF-8 .md/.txt；保留相对路径和片段编号。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"文档目录不存在：{directory}")
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError("需要 chunk_size > 0，且 0 <= overlap < chunk_size。")

    manifest = directory/"sources.json"
    urls = json.loads(manifest.read_text(encoding="utf-8")).get("sources", {}) if manifest.is_file() else {}
    chunks = []
    # 读取指定目录下的所有文件
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        source = path.relative_to(directory).as_posix() # 文件名
        text = path.read_text(encoding="utf-8").strip() # 文件内容
        if not text:
            continue
        # 下一块从上一块末尾往前 overlap 个字符，减少边界处丢失信息。
        stride = chunk_size - overlap
        for index, start in enumerate(range(0, len(text), stride), start=1):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(f"{source}:{index}", source, piece, urls.get(source)))
            if end == len(text):
                break
    if not chunks:
        raise ValueError(f"{directory} 没有非空的 .txt 或 .md 文档。")
    return chunks
