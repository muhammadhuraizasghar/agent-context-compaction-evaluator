"""Command-line interface.

    python -m agent_context_compaction_evaluator eval [--json] [--markdown FILE]
    python -m agent_context_compaction_evaluator demo [--budget N]
    python -m agent_context_compaction_evaluator strategies
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import generate_benchmark, generate_transcript
from .metrics import evaluate, format_breakdowns, format_markdown, format_table
from .strategies import default_strategies

DEFAULT_BUDGETS = (128, 256, 512)


def _parse_budgets(raw: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(part) for part in raw.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"budgets must be comma-separated integers, got {raw!r}"
        ) from None
    if not budgets or any(b <= 0 for b in budgets):
        raise argparse.ArgumentTypeError("budgets must be positive integers")
    if len(set(budgets)) != len(budgets):
        raise argparse.ArgumentTypeError(
            "budgets must not contain duplicates"
        )
    return budgets


def _cmd_eval(args: argparse.Namespace) -> int:
    benchmark = generate_benchmark(
        seed=args.seed,
        num_transcripts=args.transcripts,
        num_turns=args.turns,
        facts_per_transcript=args.facts,
    )
    report = evaluate(
        benchmark, default_strategies(), args.budgets, seed=args.seed
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_table(report))
        print(format_breakdowns(report))
    if args.markdown:
        Path(args.markdown).write_text(format_markdown(report), encoding="utf-8")
        print(f"\nMarkdown report written to {args.markdown}", file=sys.stderr)
    if args.json_file:
        Path(args.json_file).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(f"JSON report written to {args.json_file}", file=sys.stderr)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    generated = generate_transcript(seed=args.seed, index=0, num_turns=args.turns)
    transcript = generated.transcript
    original_tokens = transcript.token_cost()
    print(
        f"Demo transcript (seed={args.seed}): {len(transcript)} messages, "
        f"~{original_tokens} estimated tokens, "
        f"{len(generated.facts)} planted facts, budget={args.budget} tokens."
    )
    print("\nPlanted facts (value [type, position]):")
    for fact in generated.facts:
        print(f"  - {fact.value} [{fact.fact_type}, {fact.position_bucket}] "
              f"({fact.topic})")
    # Retrieval-style strategies are shown with the first fact's probe as the
    # query, which is how they would be used at answer time.
    demo_query = generated.facts[0].probe_question
    print(f"\nQuery used for retrieval-based strategies: {demo_query!r}")
    for strategy in default_strategies():
        context = strategy.compact(transcript, args.budget, query=demo_query)
        retained = sum(
            1 for fact in generated.facts
            if fact.value.lower() in context.content_text.lower()
        )
        print(
            f"\n=== {strategy.name} "
            f"({context.compacted_tokens}/{args.budget} tokens, "
            f"{context.compression_ratio:.1f}x compression, "
            f"{retained}/{len(generated.facts)} fact values retained) ==="
        )
        preview = context.text
        if len(preview) > args.preview_chars:
            preview = preview[: args.preview_chars].rstrip() + "\n… [preview truncated]"
        print(preview)
    return 0


def _cmd_strategies(_args: argparse.Namespace) -> int:
    for strategy in default_strategies():
        print(f"{strategy.name:<28} {strategy.description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-context-compaction-evaluator",
        description=(
            "Evaluate context-compaction strategies for long-horizon LLM "
            "agents on a reproducible synthetic benchmark."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "eval", help="Run the benchmark and print a results table."
    )
    eval_parser.add_argument("--seed", type=int, default=42)
    eval_parser.add_argument("--transcripts", type=int, default=20)
    eval_parser.add_argument("--turns", type=int, default=90,
                             help="Body turns per transcript (default 90).")
    eval_parser.add_argument("--facts", type=int, default=18,
                             help="Planted facts per transcript, divisible by 3.")
    eval_parser.add_argument(
        "--budgets", type=_parse_budgets, default=DEFAULT_BUDGETS,
        help="Comma-separated token budgets (default 128,256,512).",
    )
    eval_parser.add_argument("--json", action="store_true",
                             help="Print the full report as JSON instead of a table.")
    eval_parser.add_argument("--json-file", metavar="PATH",
                             help="Also write the full report as JSON to PATH.")
    eval_parser.add_argument("--markdown", metavar="PATH",
                             help="Also write a Markdown report to PATH.")
    eval_parser.set_defaults(func=_cmd_eval)

    demo_parser = subparsers.add_parser(
        "demo", help="Show one transcript compacted by every strategy."
    )
    demo_parser.add_argument("--seed", type=int, default=42)
    demo_parser.add_argument("--turns", type=int, default=90)
    demo_parser.add_argument("--budget", type=int, default=256)
    demo_parser.add_argument("--preview-chars", type=int, default=1200)
    demo_parser.set_defaults(func=_cmd_demo)

    strategies_parser = subparsers.add_parser(
        "strategies", help="List the available compaction strategies."
    )
    strategies_parser.set_defaults(func=_cmd_strategies)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
