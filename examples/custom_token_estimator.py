"""Plug a custom token estimator into every strategy and compare fairly.

Run from the repository root after installing the package:

    python examples/custom_token_estimator.py

The built-in estimator approximates BPE tokenizers at four characters per
token. When you know your model's real tokenizer, implement the
``TokenEstimator`` protocol (one ``estimate(text) -> int`` method) and pass
it to ``default_strategies``; budget enforcement, truncation, and the
reported token counts all follow your estimator, so strategies are still
compared under one shared budget.

This example uses a whitespace word counter scaled by 1.3, a common rough
words-to-tokens conversion for English prose, and prints probe success
under both estimators at the same nominal budget. The numbers differ
because the budget now buys a different amount of text, which is exactly
why the estimator must be held constant inside one comparison.
"""

from __future__ import annotations

import math

from agent_context_compaction_evaluator import (
    default_strategies,
    evaluate,
    generate_benchmark,
)

BUDGET = 256


class WordRatioEstimator:
    """Estimate tokens as words * 1.3, rounded up; empty text costs zero."""

    def estimate(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text.split()) * 1.3))


def success_by_strategy(estimator=None) -> dict[str, float]:
    benchmark = generate_benchmark(
        seed=42, num_transcripts=5, num_turns=90, facts_per_transcript=18
    )
    strategies = (
        default_strategies() if estimator is None else default_strategies(estimator)
    )
    report = evaluate(benchmark, strategies, (BUDGET,), seed=42)
    return {r.strategy: r.success_rate for r in report.results}


def main() -> None:
    baseline = success_by_strategy()
    custom = success_by_strategy(WordRatioEstimator())
    assert baseline.keys() == custom.keys()
    print(f"probe success at budget={BUDGET} tokens")
    print(f"{'strategy':<28}{'char-ratio':>12}{'word-ratio':>12}")
    for name in baseline:
        print(
            f"{name:<28}{baseline[name] * 100:>11.1f}%"
            f"{custom[name] * 100:>11.1f}%"
        )


if __name__ == "__main__":
    main()
