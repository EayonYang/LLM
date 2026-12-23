"""下载少量 Python 官方文档：HTML 原始缓存 → 提取正文 → 生成文本与来源清单。"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "https://docs.python.org/3.12/library/"
PAGES = (
    "pathlib", "json", "csv", "sqlite3", "argparse", "re",
    "datetime", "collections", "itertools", "heapq", "functools",
    "hashlib", "logging", "urllib.request", "zipfile", "subprocess",
)
MAX_PAGE_BYTES = 4 * 1024 * 1024


class MainText(HTMLParser):
    """只取 Sphinx 文档的正文，略过导航栏、锚点按钮和脚本。"""

    BLOCKS = {"p", "li", "dt", "dd", "pre", "h1", "h2", "h3", "h4", "tr", "br", "div"}
    HIDDEN = {"script", "style"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
            "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if not self.stack and attrs.get("role") != "main" and tag != "main":
            return
        ignored = (tag in self.HIDDEN or "headerlink" in attrs.get("class", "").split()
                   or (bool(self.stack) and self.stack[-1][1]))
        if not ignored and tag in self.BLOCKS:
            self.parts.append("\n")
        if tag not in self.VOID:
            self.stack.append((tag, ignored))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            opened, ignored = self.stack[index]
            if opened == tag:
                del self.stack[index:]
                if not ignored and tag in self.BLOCKS:
                    self.parts.append("\n")
                break

    def handle_data(self, data):
        if self.stack and not self.stack[-1][1]:
            self.parts.append(data)

    def text(self):
        content = "".join(self.parts).replace("\xa0", " ")
        return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", content).strip()


def prepare_python_docs(workspace, *, limit=12, refresh=False):
    """保留 raw/ 便于复查与复用，只把 clean/ 交给切片器。"""
    if not 1 <= limit <= len(PAGES):
        raise ValueError(f"limit 必须在 1 到 {len(PAGES)} 之间。")
    workspace = Path(workspace)
    raw = workspace / "raw"
    # 各规模独立输出；从 12 改成 4 不会让旧页面混入同一个索引。
    clean = workspace / f"clean-{limit}"
    raw.mkdir(parents=True, exist_ok=True)
    clean.mkdir(parents=True, exist_ok=True)

    sources = {}
    for module in PAGES[:limit]:
        url = f"{BASE_URL}{module}.html"
        cached = raw/f"{module}.html"
        if refresh or not cached.is_file():
            request = Request(url, headers={"User-Agent": "LLM-Code-RAG-learning/1.0"})
            with urlopen(request, timeout=20) as response:
                payload = response.read(MAX_PAGE_BYTES + 1)
            if len(payload) > MAX_PAGE_BYTES:
                raise ValueError(f"页面超出大小限制：{url}")
        else:
            payload = cached.read_bytes()

        parser = MainText()
        parser.feed(payload.decode("utf-8"))
        body = parser.text()
        if not body:
            raise ValueError(f"没有提取到正文：{url}")
        if refresh or not cached.is_file():
            cached.write_bytes(payload)
        filename = f"{module}.txt"
        (clean / filename).write_text(body + "\n", encoding="utf-8")
        sources[filename] = url

    manifest = {"license": "https://docs.python.org/3.12/license.html", "sources": sources}
    (clean / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return clean
