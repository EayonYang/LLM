"""分别评估检索和生成：来源命中、覆盖率、排名与答案检查。"""

import json
import re
from pathlib import Path

from .answering import answer
from .documents import Chunk
from .retrieval import Hit


def load_questions(path):
    questions = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not questions or any(not isinstance(row, dict) or not row.get("question")
                            or not isinstance(row.get("sources"), list) or not row["sources"]
                            for row in questions):
        raise ValueError("评估文件需要题目和非空的正确来源 sources。")
    return questions


def retrieval_metrics(row, hits):
    relevant = set(row["sources"])
    ordered_sources = [hit.chunk.source for hit in hits]
    rank = next((n for n, source in enumerate(ordered_sources, 1) if source in relevant), 0)
    return {"hit": int(rank > 0), "rank": rank, "rr": 1 / rank if rank else 0.0,
            "recall": len(relevant.intersection(ordered_sources)) / len(relevant)}


def inspect_generation(row, hits, generator, *, max_new_tokens=96):
    result = answer(row["question"], hits, generator, max_new_tokens=max_new_tokens)
    citations = [int(n) for n in re.findall(r"\[(\d+)\]", result.text)]
    expected = set(row["sources"])
    keyword_groups = row.get("answer_terms")  # 每组里的任意一个写法都可命中。
    terms_ok = (all(any(term.lower() in result.text.lower() for term in group) for group in keyword_groups)
                if keyword_groups else None)
    return {
        "answer": result.text,
        "generated": result.generated,
        "prompt_tokens": result.prompt_tokens,
        "context": [hit.chunk.id for hit in result.sources],
        "gold_in_context": any(hit.chunk.source in expected for hit in result.sources),
        "answer_terms_ok": terms_ok,
        "citation_ids": citations,
        "citation_ids_valid": bool(citations) and all(1 <= n <= len(result.sources) for n in citations),
        # 正确来源只是引用的最低要求；是否支持具体结论需要核对原文。
        "cites_gold_source": any(1 <= n <= len(result.sources) and result.sources[n - 1].chunk.source in expected
                                 for n in citations),
    }


def evaluate(questions, search, *, top_k=None):
    records = []
    for row in questions:
        rankings = search(row["question"])
        methods = {}
        for name, hits in rankings.items():
            result = retrieval_metrics(row, hits)
            result["top_k"] = [
                {"id": hit.chunk.id, "source": hit.chunk.source, "score": hit.score,
                 "ranks": hit.ranks, "url": hit.chunk.url, "text": hit.chunk.text}
                for hit in hits
            ]
            methods[name] = result
        records.append({**row, "methods": methods})

    summary = {}
    for name in records[0]["methods"]:
        rows = [item["methods"][name] for item in records]
        metrics = {label: sum(row[key] for row in rows) / len(rows)
                   for label, key in (("Hit@K", "hit"), ("MRR@K", "rr"), ("SourceRecall@K", "recall"))}
        summary[name] = metrics
    return {"count": len(records), "top_k": top_k, "summary": summary, "questions": records}


def evaluate_generation(report, generator, *, max_new_tokens=96):
    """复用保存的 Top-K；此时可以先释放检索模型，再加载生成模型。"""
    for row in report["questions"]:
        for result in row["methods"].values():
            hits = [Hit(Chunk(item["id"], item["source"], item["text"], item["url"]),
                        item["score"], item["ranks"]) for item in result["top_k"]]
            result["generation"] = inspect_generation(row, hits, generator, max_new_tokens=max_new_tokens)
    for name, metrics in report["summary"].items():
        gen = [row["methods"][name]["generation"] for row in report["questions"]]
        checked = [row["answer_terms_ok"] for row in gen if row["answer_terms_ok"] is not None]
        if checked:
            metrics["AnswerTermsPass"] = sum(checked) / len(checked)
        for key in ("gold_in_context", "citation_ids_valid", "cites_gold_source"):
            metrics[key] = sum(row[key] for row in gen) / len(gen)
    return report
