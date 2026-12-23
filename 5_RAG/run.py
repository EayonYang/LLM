"""入库、检索、问答和检索评估的 CLI；从项目根目录用 python -m 5_RAG.run。"""

import argparse
import json
from pathlib import Path

from utils import get_device
from .answering import HFGenerator, LocalGenerator, answer
from .documents import load_chunks
from .embeddings import TfidfEmbedder, create_qwen_embedder, restore_embedder
from .evaluation import evaluate as evaluate_rankings, evaluate_generation, load_questions
from .knowledge_base import prepare_python_docs
from .model_files import resolve_hf_model
from .retrieval import Retriever, VectorIndex

RAG_DIR = Path(__file__).resolve().parent
PYTHON_DOCS_DIR = RAG_DIR / "data" / "python312"


def build_index(args):
    if args.embedding_model:
        # 尽早检查分片，避免读完文档才发现模型缺文件。
        resolve_hf_model(args.embedding_model)
    chunks = load_chunks(args.docs, chunk_size=args.chunk_size, overlap=args.overlap)
    if not args.embedding_model:
        model = TfidfEmbedder.fit([chunk.text for chunk in chunks])
    else:
        if args.embedding_bits and args.embedding_backend != "mlx":
            raise ValueError("--embedding-bits 需要使用 --embedding-backend mlx。")
        quantization = {"bits": args.embedding_bits} if args.embedding_bits else {}
        model = create_qwen_embedder(
            args.embedding_model, device=get_device(args.device), backend=args.embedding_backend,
            max_length=args.embedding_max_length, batch_size=args.embedding_batch_size, **quantization,
        )
    index = VectorIndex.build(chunks, model)
    index.save(args.index)
    print(f"索引已保存到 {args.index}：{len(chunks)} 个片段，维度 {index.vectors.shape[1]}")


def _show_hits(hits):
    for number, hit in enumerate(hits, start=1):
        label = "RRF" if hit.ranks else "cosine"
        print(f"[{number}] {hit.chunk.id}  {label}={hit.score:.4f}"
              f"{f' ranks={hit.ranks}' if hit.ranks else ''}")
        if hit.chunk.url:
            print(f"来源：{hit.chunk.url}")
        print(hit.chunk.text)


def ask(args, hits, device):
    print("检索结果：")
    _show_hits(hits)
    if not hits:
        print("没有找到匹配的片段。")
        return
    if args.generator == "none":
        return
    if not args.model:
        raise ValueError("--generator local 或 hf 时需要 --model。")

    generator_type = LocalGenerator if args.generator == "local" else HFGenerator
    generator = generator_type(args.model, device=device)
    result = answer(args.question, hits, generator, max_new_tokens=args.max_new_tokens)
    print(f"回答（输入 {result.prompt_tokens} token）：")
    print(result.text or "（模型未生成正文）")
    if result.sources:
        print("实际传入模型的证据编号：")
        for number, hit in enumerate(result.sources, start=1):
            print(f"  [{number}] {hit.chunk.id}")


def load_retriever(index_path, dense_index_path=None, *, device, method=None):
    indexes = {}
    for path in (index_path, dense_index_path):
        if path is None:
            continue
        index = VectorIndex.load(path)
        role = {"tfidf": "tfidf", "qwen": "dense"}.get(index.embedder_spec["kind"])
        if role and method in {"tfidf", "dense"} and method != role:
            continue  # 只跑单路时，无须加载另一路模型。
        if not role or role in indexes:
            raise ValueError("需要不同类型的索引：一个 TF-IDF 和一个语义向量库。")
        indexes[role] = index, restore_embedder(index.embedder_spec, device=device)
    return Retriever(**indexes)


def _print_report(report, destination=None):
    for row in report["questions"]:
        print(row["question"])
        for name, result in row["methods"].items():
            print(f"  {name}: {[hit['id'] for hit in result['top_k']]} | 正确来源名次={result['rank'] or '未命中'}")
            if "generation" in result:
                generation = result["generation"]
                print(f"    {generation['prompt_tokens']} token | {generation['answer']!r}")
    for name, scores in report["summary"].items():
        top_k = report.get("top_k")
        print(f"{name} | n={report['count']} | " + " | ".join(
            f"{k.replace('@K', f'@{top_k}') if top_k else k}={v:.3f}" for k, v in scores.items()
        ))
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"报告：{destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch-kb", help="下载 Python 官方文档、提取正文并生成来源清单")
    fetch.add_argument("--workspace", type=Path, default=PYTHON_DOCS_DIR)
    fetch.add_argument("--limit", type=int, default=12)
    fetch.add_argument("--refresh", action="store_true", help="重新请求已缓存的页面")

    check = commands.add_parser("check-model", help="仅检查模型目录和分片，不加载权重")
    check.add_argument("model")
    check.add_argument("--role", choices=("embedding", "generation"), default="embedding")

    build = commands.add_parser("build", help="读文档并构建向量索引")
    build.add_argument("--docs", type=Path, default=PYTHON_DOCS_DIR / "clean-12")
    build.add_argument("--index", type=Path, required=True)
    build.add_argument("--chunk-size", type=int, default=900, help="文档切分长度（字符）")
    build.add_argument("--overlap", type=int, default=140)
    build.add_argument("--embedding-model", help="Qwen3-Embedding 模型 ID、完整目录或其中一个分片")
    build.add_argument("--embedding-backend", choices=("torch", "mlx"), default="torch")
    build.add_argument("--embedding-bits", type=int, choices=(8,), help="MLX 可选的 8 位权重量化")
    build.add_argument("--embedding-max-length", type=int, default=512)
    build.add_argument("--embedding-batch-size", type=int, default=4)
    build.add_argument("--device", default="cpu")

    ask_parser = commands.add_parser("ask", help="检索；可选用模型生成答案")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--generator", choices=("none", "local", "hf"), default="none")
    ask_parser.add_argument("--model", help="项目 .pt、HF repo ID、完整模型目录或其中一个分片")
    ask_parser.add_argument("--max-new-tokens", type=int, default=24)
    eval_parser = commands.add_parser("eval", help="用带正确来源的题目评估检索")
    eval_parser.add_argument("--questions", type=Path, default=PYTHON_DOCS_DIR / "python312_benchmark.jsonl")
    eval_parser.add_argument("--report", type=Path)
    generate = commands.add_parser("eval-generation", help="复用检索报告，用同一模型评估各组答案")
    generate.add_argument("--retrieval-report", type=Path, required=True)
    generate.add_argument("--report", type=Path)
    generate.add_argument("--model", required=True)
    generate.add_argument("--generator", choices=("local", "hf"), default="hf")
    generate.add_argument("--max-new-tokens", type=int, default=96)
    generate.add_argument("--device", default="cpu")

    for subparser in (ask_parser, eval_parser):
        subparser.add_argument("--index", type=Path, required=True)
        subparser.add_argument("--dense-index", type=Path, help="hybrid/all 时的语义向量索引")
        methods = ("tfidf", "dense", "hybrid")
        subparser.add_argument("--retrieval", choices=methods + (("all",) if subparser is eval_parser else ()),
                               help="省略时使用 --index 的类型")
        subparser.add_argument("--candidate-k", type=int, default=12)
        subparser.add_argument("--rrf-k", type=int, default=60)
        subparser.add_argument("--top-k", type=int, default=3)
        subparser.add_argument("--min-score", type=float)
        subparser.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.command == "fetch-kb":
        directory = prepare_python_docs(args.workspace, limit=args.limit, refresh=args.refresh)
        print(f"已准备 {args.limit} 篇文档；建库时传 --docs {directory}")
    elif args.command == "check-model":
        source, local = resolve_hf_model(args.model, for_generation=args.role == "generation")
        print(f"{'本地文件清单已通过检查' if local else 'Hub ID（未联网检查）'}：{source}")
    elif args.command == "build":
        build_index(args)
    elif args.command == "eval-generation":
        report = json.loads(args.retrieval_report.read_text(encoding="utf-8"))
        generator_type = LocalGenerator if args.generator == "local" else HFGenerator
        generator = generator_type(args.model, device=get_device(args.device))
        evaluate_generation(report, generator, max_new_tokens=args.max_new_tokens)
        _print_report(report, args.report)
    else:
        device = get_device(args.device)
        retriever = load_retriever(args.index, args.dense_index, device=device, method=args.retrieval)
        method = args.retrieval or next(name for name, pair in retriever.indexes.items() if pair)
        options = {"top_k": args.top_k, "candidate_k": args.candidate_k, "rank_constant": args.rrf_k}
        if args.command == "ask":
            hits = retriever.search(args.question, method=method, min_score=args.min_score, **options)
            del retriever  # 大向量模型可先释放，再载入回答模型。
            if device.type == "mps":
                import torch
                torch.mps.empty_cache()
            ask(args, hits, device)
        else:
            rows = load_questions(args.questions)
            if method == "all":
                if args.min_score is not None:
                    raise ValueError("all 不接受 --min-score；不同检索方法的分数尺度不同。")
                search = lambda question: retriever.compare(question, **options)
            else:
                search = lambda question: {
                    method: retriever.search(question, method=method, min_score=args.min_score, **options)
                }
            _print_report(evaluate_rankings(rows, search, top_k=args.top_k), args.report)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
