"""Command-line entry points."""

from __future__ import annotations

import argparse
import os
import sys

from .adapters import ADAPTERS, check_with_reference
from .backends import MockBackend, build_backend
from .config import load_experiment, load_models
from .datasets import audit_tasks, find_duplicates, load_tasks, read_jsonl, save_tasks
from .run import evaluate_saved_runs, run_demo, run_experiment
from .service import app_from_files


def _audit(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    print(audit_tasks(tasks).to_string(index=False))
    duplicates = find_duplicates(tasks)
    print(f"\nduplicates: {len(duplicates)}")
    for kept, dropped in duplicates:
        print(f"  {dropped} duplicates {kept}")
    return 0


def _convert(args: argparse.Namespace) -> int:
    tasks = []
    sources = (
        ("humaneval_plus", args.humaneval_plus),
        ("mbpp_plus", args.mbpp_plus),
        ("cruxeval", args.cruxeval),
        ("humanevalfix", args.humanevalfix),
        ("ds1000", args.ds1000),
        ("live_codebench", args.livecodebench),
    )
    for source, path in sources:
        if path:
            converted = ADAPTERS[source](read_jsonl(path))
            print(f"{source}: {len(converted)} tasks")
            tasks += converted
    if not tasks:
        print("nothing to convert: pass at least one dataset path")
        return 1
    if not args.no_check:
        tasks, notes = check_with_reference(tasks)
        for task_id, note in notes:
            print(f"  {task_id}: {note}")
    save_tasks(args.output, tasks)
    print(f"{len(tasks)} tasks -> {args.output}")
    return 0


def _pilot(args: argparse.Namespace) -> int:
    from .pilot import run_pilot

    config = load_experiment(args.config)
    config.repeats = args.repeats
    config.price_snapshot_date = config.price_snapshot_date or "unknown"
    if args.max_tokens:
        config.max_tokens = args.max_tokens
    paths = run_pilot(
        args.tasks, args.output, args.models.split(","), args.per_type, config,
        sandbox=args.sandbox,
        gpu=args.gpu,
        think_max_tokens=args.think_max_tokens,
        skip_analysis=args.skip_analysis,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    print(paths["summary"] if "summary" in paths else paths["runs"])
    return 0


def _run(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    models = load_models(args.models)
    config = load_experiment(args.config)
    if config.price_snapshot_date == "":
        config.price_snapshot_date = "unknown"
    if args.backend == "mock":
        backend = MockBackend(seed=config.seed)
    else:
        kwargs = {}
        if args.base_url:
            kwargs["base_url"] = args.base_url
        if args.api_key:
            kwargs["api_key"] = args.api_key
        backend = build_backend(args.backend, **kwargs)
    paths = run_experiment(
        tasks,
        models,
        backend,
        config,
        output_dir=args.output,
        embedder_name=args.embedder,
        strongest_model_id=args.strongest,
        verbose=not args.quiet,
    )
    print(paths["summary"])
    return 0


def _demo(args: argparse.Namespace) -> int:
    paths = run_demo(args.output, repeats=args.repeats, verbose=not args.quiet)
    print(paths["summary"])
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    paths = evaluate_saved_runs(
        args.runs,
        args.tasks,
        args.models,
        args.config,
        args.output,
        embedder_name=args.embedder,
        light=args.light,
    )
    print(paths["summary"])
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    backend = None
    if args.proxy:
        if args.backend == "mock":
            backend = MockBackend()
        else:
            kwargs = {}
            if args.base_url:
                kwargs["base_url"] = args.base_url
            backend = build_backend(args.backend, **kwargs)
    app = app_from_files(
        args.aggregate,
        args.models,
        args.config,
        backend=backend,
        proxy=args.proxy,
    )
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not os.environ.get(
        "ROUTER_API_KEY"
    ):
        print("warning: serving on a non-local host without ROUTER_API_KEY", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pipeline.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="audit a task JSONL file")
    audit.add_argument("--tasks", required=True)
    audit.set_defaults(func=_audit)

    convert = sub.add_parser("convert", help="convert benchmark rows to task JSONL")
    convert.add_argument("--humaneval-plus", default=None, help="evalplus/humanevalplus rows JSONL")
    convert.add_argument("--mbpp-plus", default=None, help="evalplus/mbppplus rows JSONL")
    convert.add_argument("--cruxeval", default=None, help="cruxeval-org/cruxeval rows JSONL")
    convert.add_argument(
        "--humanevalfix", default=None, help="bigcode/humanevalpack (python) rows JSONL"
    )
    convert.add_argument("--ds1000", default=None, help="xlangai/DS-1000 rows JSONL")
    convert.add_argument(
        "--livecodebench", default=None, help="LiveCodeBench testN.jsonl (use --no-check)"
    )
    convert.add_argument("--output", default="data/tasks.jsonl")
    convert.add_argument(
        "--no-check",
        action="store_true",
        help="skip running reference solutions against sample and full tests",
    )
    convert.set_defaults(func=_convert)

    pilot = sub.add_parser("pilot", help="real models on Modal, then evaluate")
    pilot.add_argument("--tasks", default="data/tasks.jsonl")
    pilot.add_argument("--models", default="qwen3-1.7b,qwen3-4b,qwen3-8b,phi-4-mini")
    pilot.add_argument("--per-type", type=int, default=75)
    pilot.add_argument("--repeats", type=int, default=3)
    pilot.add_argument("--config", default="pipeline/configs/experiment.example.yaml")
    pilot.add_argument("--output", default="runs/pilot")
    pilot.add_argument("--max-tokens", type=int, default=0, help="for models without thinking")
    pilot.add_argument("--think-max-tokens", type=int, default=None, help="override thinking-model output cap (default 16384)")
    pilot.add_argument("--skip-analysis", action="store_true", help="leave saved-run analysis for a Modal CPU worker")
    pilot.add_argument("--sandbox", action="store_true", help="execute code on Modal, not locally")
    pilot.add_argument("--gpu", choices=("A10", "L40S"), default="A10")
    pilot.add_argument("--shard-index", type=int, default=0)
    pilot.add_argument("--num-shards", type=int, default=1)
    pilot.set_defaults(func=_pilot)

    run = sub.add_parser("run", help="generate the task x model matrix and evaluate")
    run.add_argument("--tasks", required=True)
    run.add_argument("--models", required=True)
    run.add_argument("--config", default=None)
    run.add_argument("--output", default="runs/experiment")
    run.add_argument("--backend", default="mock", choices=["mock", "openai", "vllm"])
    run.add_argument("--base-url", default=None)
    run.add_argument("--api-key", default=None)
    run.add_argument("--embedder", default="tfidf")
    run.add_argument("--strongest", default=None)
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=_run)

    demo = sub.add_parser("demo", help="run the synthetic end-to-end demo")
    demo.add_argument("--output", default="runs/demo")
    demo.add_argument("--repeats", type=int, default=3)
    demo.add_argument("--quiet", action="store_true")
    demo.set_defaults(func=_demo)

    evaluate = sub.add_parser("evaluate", help="evaluate an existing runs.jsonl")
    evaluate.add_argument("--runs", required=True)
    evaluate.add_argument("--tasks", required=True)
    evaluate.add_argument("--models", required=True)
    evaluate.add_argument("--config", default=None)
    evaluate.add_argument("--output", default="runs/evaluation")
    evaluate.add_argument(
        "--embedder", default="tfidf", help="tfidf, hashing, st, or st:<model name>"
    )
    evaluate.add_argument(
        "--light", action="store_true", help="skip ablations and verifier replay"
    )
    evaluate.set_defaults(func=_evaluate)

    serve = sub.add_parser("serve", help="serve an OpenAI-compatible routing endpoint")
    serve.add_argument("--aggregate", required=True)
    serve.add_argument("--models", required=True)
    serve.add_argument("--config", default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--proxy", action="store_true")
    serve.add_argument(
        "--backend", default="openai", choices=["openai", "vllm", "mock"]
    )
    serve.add_argument("--base-url", default=None)
    serve.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
