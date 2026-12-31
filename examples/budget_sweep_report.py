"""Sweep token budgets and print probe success per strategy.

Run from the repository root after installing the package:

    python examples/budget_sweep_report.py

The same seeded benchmark is evaluated at three budgets so the trade-off
is visible in one table: how much probe success each strategy buys as the
compacted context is allowed to grow. Budgets must be positive and
distinct; ``evaluate`` rejects duplicates so a repeated budget cannot
masquerade as an independent measurement.
"""

from __future__ import annotations

from agent_context_compaction_evaluator import (
    default_strategies,
    evaluate,
    generate_benchmark,
)

BUDGETS = (128, 256, 512)


def main() -> None:
    benchmark = generate_benchmark(
        seed=42, num_transcripts=5, num_turns=90, facts_per_transcript=18
    )
    report = evaluate(benchmark, default_strategies(), BUDGETS, seed=42)

    print(f"{'strategy':<28}" + "".join(f"{budget:>10}" for budget in BUDGETS))
    for strategy in default_strategies():
        cells = []
        for budget in BUDGETS:
            result = next(
                r for r in report.results
                if r.strategy == strategy.name and r.budget == budget
            )
            cells.append(f"{result.success_rate * 100:>9.1f}%")
        print(f"{strategy.name:<28}" + "".join(cells))

    assert len(report.results) == len(default_strategies()) * len(BUDGETS)
    for result in report.results:
        assert result.avg_compacted_tokens <= result.budget


if __name__ == "__main__":
    main()
