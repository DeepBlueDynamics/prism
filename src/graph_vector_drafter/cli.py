from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PipelineConfig
from .pipeline import GraphVectorDrafter
from .types import Document


def _read_jsonl(path: str) -> list[Document]:
    documents = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            documents.append(Document(str(item.get("id", line_number)), item["text"], item.get("metadata", {})))
    return documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gvd", description="Graph Vector Drafter pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build an index from JSONL")
    build.add_argument("corpus")
    build.add_argument("index")
    build.add_argument("--pca-dimensions", type=int, default=64)
    build.add_argument("--embedding-provider", choices=("gemini", "hashing"), default="gemini")
    build.add_argument("--embedding-model", default="gemini-embedding-2")
    build.add_argument("--embedding-task-name", default="question answering")
    build.add_argument("--embedding-dimensions", type=int, default=768)
    build.add_argument("--outlier-percentile", type=float, default=95.0)
    build.add_argument("--community-probes", type=int, default=32)
    query = sub.add_parser("query", help="query a saved index")
    query.add_argument("index")
    query.add_argument("text")
    evaluate = sub.add_parser("evaluate", help="evaluate a saved index against labeled queries")
    evaluate.add_argument("index")
    evaluate.add_argument("queries")
    evaluate.add_argument("--output", help="path to save the JSON report")
    draft_evaluate = sub.add_parser("draft-evaluate", help="evaluate speculative drafter metrics on a JSONL corpus")
    draft_evaluate.add_argument("corpus")
    draft_evaluate.add_argument("--output", help="path to save the JSON report")
    generate_on_policy = sub.add_parser(
        "generate-on-policy",
        help="generate on-policy target corpus from index and queries"
    )
    generate_on_policy.add_argument("index")
    generate_on_policy.add_argument("queries")
    generate_on_policy.add_argument("output")
    generate_on_policy.add_argument("--model", help="target model name")
    generate_on_policy.add_argument("--api-base", help="target API base URL")
    generate_on_policy.add_argument("--timeout", type=float, default=180.0)
    generate_on_policy.add_argument("--max-evidence-chars", type=int, default=24_000)
    generate_on_policy.add_argument("--max-tokens", type=int, default=1_024)
    generate_on_policy.add_argument("--resume", action="store_true")
    generate_on_policy.add_argument(
        "--retrieve-evidence",
        action="store_true",
        help="ignore relevant_doc_ids and retrieve evidence through the index",
    )
    train_drafter = sub.add_parser("train-vector-drafter", help="train the vector-prefix alignment projection adapter")
    train_drafter.add_argument("index")
    train_drafter.add_argument("output")
    train_drafter.add_argument("--model-name", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    train_drafter.add_argument("--epochs", type=int, default=3)
    train_drafter.add_argument("--batch-size", type=int, default=4)
    train_drafter.add_argument("--lr", type=float, default=1e-4)
    train_drafter.add_argument("--gradient-accumulation-steps", type=int, default=1)
    train_drafter.add_argument("--prefix-tokens", type=int, default=8)
    train_drafter.add_argument("--seed", type=int, default=42)
    train_drafter.add_argument("--max-length", type=int, default=384)
    train_drafter.add_argument("--work-id", action="append", dest="work_ids",
                               help="train only this work_id; repeat for multiple works")
    train_drafter.add_argument("--mock-lm", action="store_true", help="use a small mock model and tokenizer for offline testing")
    crossmodal = sub.add_parser("crossmodal-evaluate", help="evaluate aligned text/image/audio embeddings")
    crossmodal.add_argument("manifest", help="JSON fixture manifest")
    crossmodal.add_argument("output", help="JSON report destination")
    crossmodal.add_argument("--model", default="gemini-embedding-2")
    crossmodal.add_argument("--dimensions", type=int, default=768)
    crossmodal.add_argument("--seed", type=int, default=42)
    crossmodal.add_argument("--embeddings-output", help="optional safe NPZ of normalized fixture embeddings")
    label_drafter = sub.add_parser("train-label-drafter", help="train and evaluate a cross-modal semantic label drafter")
    label_drafter.add_argument("manifest")
    label_drafter.add_argument("embeddings", help="safe NPZ produced by crossmodal-evaluate")
    label_drafter.add_argument("output", help="model and metrics output directory")
    label_drafter.add_argument("--seed", type=int, default=42)
    label_drafter.add_argument("--regularization", type=float, default=1e-2)
    compression = sub.add_parser("compression-evaluate", help="evaluate PCA and MRL embedding shrinkage")
    compression.add_argument("manifest")
    compression.add_argument("embeddings")
    compression.add_argument("output", help="JSON report destination")
    compression.add_argument("--dimensions", default="8,16,32,64,128,256,384,512,768")
    compression.add_argument("--regularization", type=float, default=1e-2)
    compression.add_argument("--outlier-percentile", type=float, default=95.0)
    fidelity = sub.add_parser("fidelity-evaluate", help="stress-test geometry, neighborhoods, decoding, quantization, and noise")
    fidelity.add_argument("manifest")
    fidelity.add_argument("embeddings")
    fidelity.add_argument("output", help="JSON report destination")
    fidelity.add_argument("--dimensions", default="8,16,32,64,128,256,384,512,768")
    fidelity.add_argument("--seed", type=int, default=42)
    fidelity.add_argument("--test-fraction", type=float, default=0.2)
    fidelity.add_argument("--regularization", type=float, default=1e-2)
    fidelity.add_argument("--outlier-percentile", type=float, default=95.0)
    fidelity.add_argument("--max-geometry-pairs", type=int, default=200_000)
    fidelity.add_argument("--neighbor-block-size", type=int, default=256)
    stats = sub.add_parser("stats", help="show index statistics")
    stats.add_argument("index")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build":
        config = PipelineConfig(
            embedding_provider=args.embedding_provider,
            embedding_model=args.embedding_model,
            embedding_task_name=args.embedding_task_name,
            pca_dimensions=args.pca_dimensions,
            embedding_dimensions=args.embedding_dimensions,
            outlier_percentile=args.outlier_percentile,
            community_probe_count=args.community_probes,
        )
        pipeline = GraphVectorDrafter(config).fit(_read_jsonl(args.corpus))
        pipeline.save(args.index)
        print(json.dumps(pipeline.stats(), indent=2))
    elif args.command == "query":
        result = GraphVectorDrafter.load(args.index).query(args.text)
        print(json.dumps({
            "route": result.route,
            "answer": result.answer,
            "community_id": result.community_id,
            "verified": result.verified,
            "hits": [{"id": h.document.id, "score": h.score} for h in result.hits],
            "diagnostics": result.diagnostics,
        }, indent=2))
    elif args.command == "evaluate":
        from .evaluation import run_evaluation
        report = run_evaluation(args.index, args.queries)
        print(json.dumps(report, indent=2))
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif args.command == "draft-evaluate":
        from .speculative import run_speculative_evaluation
        report = run_speculative_evaluation(args.corpus)
        print(json.dumps(report, indent=2))
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif args.command == "generate-on-policy":
        from .generator import generate_on_policy_corpus
        count = generate_on_policy_corpus(
            args.index,
            args.queries,
            args.output,
            model=args.model,
            api_base=args.api_base,
            timeout=args.timeout,
            max_evidence_chars=args.max_evidence_chars,
            max_tokens=args.max_tokens,
            resume=args.resume,
            prefer_labeled_evidence=not args.retrieve_evidence,
        )
        print(json.dumps({"generated_records": count}, indent=2))
    elif args.command == "train-vector-drafter":
        from .train_cli import train_vector_drafter
        report = train_vector_drafter(
            args.index,
            args.output,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            prefix_tokens=args.prefix_tokens,
            seed=args.seed,
            max_length=args.max_length,
            mock_lm=args.mock_lm,
            work_ids=args.work_ids,
        )
        print(json.dumps(report.get("final_metrics", {}), indent=2))
    elif args.command == "crossmodal-evaluate":
        from .crossmodal import evaluate_crossmodal_manifest
        report = evaluate_crossmodal_manifest(
            args.manifest, args.output, model=args.model,
            dimensions=args.dimensions, seed=args.seed,
            embeddings_output=args.embeddings_output,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "train-label-drafter":
        from .label_drafter import train_label_drafter
        report = train_label_drafter(
            args.manifest, args.embeddings, args.output,
            seed=args.seed, regularization=args.regularization,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "compression-evaluate":
        from .compression import run_compression_sweep
        report = run_compression_sweep(
            args.manifest, args.embeddings, args.output,
            dimensions=[int(value) for value in args.dimensions.split(",")],
            regularization=args.regularization,
            outlier_percentile=args.outlier_percentile,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "fidelity-evaluate":
        from .fidelity import run_fidelity_evaluation
        report = run_fidelity_evaluation(
            args.manifest, args.embeddings, args.output,
            dimensions=[int(value) for value in args.dimensions.split(",")],
            seed=args.seed, test_fraction=args.test_fraction,
            regularization=args.regularization,
            outlier_percentile=args.outlier_percentile,
            max_geometry_pairs=args.max_geometry_pairs,
            neighbor_block_size=args.neighbor_block_size,
        )
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(GraphVectorDrafter.load(args.index).stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
