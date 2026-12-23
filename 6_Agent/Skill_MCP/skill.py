"""教学版 Skill 加载器：列出元信息，选中后才把正文加入模型上下文。"""

import re
from pathlib import Path

import yaml


SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def read_skill(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---":
        raise ValueError(f"{path} 必须以 YAML frontmatter 开始")
    try:
        end = lines.index("---", 1)
    except ValueError as exc:
        raise ValueError(f"{path} 缺少 frontmatter 的结束分隔行") from exc
    metadata = yaml.safe_load("\n".join(lines[1:end]))
    if not isinstance(metadata, dict):
        raise ValueError(f"{path} 缺少 Skill 元信息")
    name = metadata.get("name", "")
    description = metadata.get("description", "")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("Skill 名称使用小写字母、数字和连字符")
    if len(name) > 64 or name != path.parent.name:
        raise ValueError("Skill 名称须与目录名一致，且不超过 64 字符")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ValueError("Skill description 须为 1～1024 字符的说明")
    body = "\n".join(lines[end + 1:]).strip()
    if not body:
        raise ValueError("Skill 正文不能为空")
    return {"name": name, "description": description}, body


def discover_skills():
    # 调用方只获得名称和用途，不把所有 Skill 的正文塞给模型。
    return [read_skill(path)[0] for path in sorted(SKILLS_DIR.glob("*/SKILL.md"))]


def load_skill(name):
    # 用已发现的名称查找，避免把任意输入当成文件路径。
    names = {item["name"] for item in discover_skills()}
    if name not in names:
        raise ValueError(f"未知 Skill：{name}；可用：{', '.join(sorted(names))}")
    metadata, body = read_skill(SKILLS_DIR / name / "SKILL.md")
    return f"\n\n当前任务使用 Skill：{metadata['name']}\n{body}"
