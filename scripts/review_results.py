"""Read stored outputs without model weights or third-party packages."""
import argparse
import json
from math import isclose
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "5_RAG/data/python312"


def training_logs():
    book = json.loads((ROOT / "LLM_test.ipynb").read_text(encoding="utf-8"))
    pattern = r"Epoch (\d+)/(\d+) \| train_loss=([\d.]+) \| val_loss=([\d.]+)"
    logs = []
    for cell in book["cells"]:
        text = "".join(line for out in cell.get("outputs", []) for line in out.get("text", []))
        matches = re.findall(pattern, text)
        if matches:
            rows = [(int(i), float(t), float(v)) for i, _, t, v in matches]
            if [r[0] for r in rows] != list(range(1, int(matches[0][1]) + 1)):
                raise ValueError("Notebook 中的逐轮输出不完整")
            logs.append(rows)
    if len(logs) != 2:
        raise ValueError("需保留预训练和 SFT 两段逐轮输出")
    return logs


def check_reports():
    questions = [json.loads(s) for s in (DATA / "python312_benchmark.jsonl").read_text().splitlines()]
    for path in sorted((DATA / "reports").glob("*.json")):
        report = json.loads(path.read_text())
        if report["count"] != len(questions) or len(report["questions"]) != len(questions):
            raise ValueError(path)
        for name, summary in report["summary"].items():
            hits = rr = passed = valid = 0
            for truth, row in zip(questions, report["questions"]):
                if truth["question"] != row["question"] or truth["sources"] != row["sources"]:
                    raise ValueError(f"{path} 题目或来源标注变化")
                result = row["methods"][name]
                top = result["top_k"]
                if len(top) != report["top_k"]:
                    raise ValueError(f"{path} 返回数量变化")
                rank = next((i for i, item in enumerate(top, 1) if item["source"] in truth["sources"]), 0)
                hits += int(rank > 0)
                rr += 1 / rank if rank else 0
                if "generation" in result:
                    gen = result["generation"]
                    answer = gen["answer"].lower()
                    passed += all(any(t.lower() in answer for t in group) for group in truth["answer_terms"])
                    ids = [int(i) for i in re.findall(r"\[(\d+)\]", answer)]
                    valid += bool(ids) and all(1 <= n <= len(gen["context"]) for n in ids)
            n = len(questions)
            metrics = {"Hit@K": hits/n, "MRR@K": rr/n}
            info = ""
            if "AnswerTermsPass" in summary:
                metrics.update(AnswerTermsPass=passed/n, citation_ids_valid=valid/n)
                info = f"  terms={passed}/{n}  valid citations={valid}/{n}"
            for key, value in metrics.items():
                if not isclose(value, summary[key]):
                    raise ValueError(f"{path} {name} {key} 汇总与明细不一致")
            print(f"{path.stem:29} {name:7} Hit@{report['top_k']}={hits}/{n}  MRR={rr/n:.3f}{info}")


def chart(logs):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="340" viewBox="0 0 1000 340">',
           '<title>Training and validation loss by epoch</title>',
           '<rect width="100%" height="100%" fill="#f8fafc" rx="14"/>',
           '<g font-family="Arial, sans-serif" font-size="15" fill="#334155">']
    for j, (label, rows, lo, hi, step) in enumerate(zip(
            ["Pretraining", "SFT"], logs, [3, 2], [9, 16], [1, 2])):
        left = 52 + j * 490
        def x(i):
            return left + 412 * (i-1) / (len(rows)-1)
        def y(v):
            return 277 - (v-lo) * 207 / (hi-lo)
        svg.append(f'<text x="{left}" y="34" font-size="21" font-weight="bold">{label}</text>')
        for v in range(lo, hi+1, step):
            svg.append(f'<path stroke="#dae2ea" d="M{left} {y(v)}h412"/>')
            svg.append(f'<text x="{left-12}" y="{y(v)+5}" text-anchor="end">{v}</text>')
        for i in [1] + list(range(len(rows)//5, len(rows)+1, len(rows)//5)):
            svg.append(f'<text x="{x(i)}" y="301" text-anchor="middle">{i}</text>')
        for k, color, name in [(1, "#1466a7", "Train"), (2, "#b04716", "Validation")]:
            points = " ".join(f"{x(row[0]):.1f},{y(row[k]):.1f}" for row in rows)
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.9" points="{points}"/>')
            svg.append(f'<text x="{left+187+85*(k-1)}" y="34" fill="{color}" font-weight="bold">{name}</text>')
        i, _, best = min(rows, key=lambda r: r[2])
        svg.append(f'<circle cx="{x(i)}" cy="{y(best)}" r="5" fill="#b04716" stroke="white"/>')
        svg.append(f'<text x="{left+206}" y="327" text-anchor="middle">Epoch  ·  min validation {best:.4f} at {i}</text>')
    (ROOT / "docs/loss.svg").write_text("\n".join(svg + ["</g></svg>\n"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Regenerate docs/loss.svg")
    logs = training_logs()
    for label, rows in zip(["Pretraining", "SFT"], logs):
        print(label, "(epoch, train, val)  best:", min(rows, key=lambda r: r[2]), " last:", rows[-1])
    check_reports()
    if parser.parse_args().plot:
        chart(logs)
