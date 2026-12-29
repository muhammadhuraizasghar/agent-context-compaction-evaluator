"""Benchmark a custom summarizer against the built-in baselines.

Run from the repository root after installing the package:

    python examples/custom_summarizer_strategy.py

A real LLM adapter implements the same two members shown here: a ``name``
and ``summarize(messages, max_tokens)``. The example summarizer is
deliberately simple and deterministic. It keeps sentences that carry
identifiers, numbers, or decision language, which is the minimum a
summarizer must preserve for the planted-fact probes to stay answerable.
``SummarizerBackedStrategy`` enforces the token budget even if a summarizer
returns too much text, so the comparison stays fair.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from agent_context_compaction_evaluator import (
    Message,
    SummarizerBackedStrategy,
    TruncationStrategy,
    evaluate,
    generate_benchmark,
)
from agent_context_compaction_evaluator.tokens import estimate_tokens

_SIGNAL = re.compile(r"\b[A-Z]{2,}[-_]\d+\b|\d|decid|constraint|budget|owner", re.I)


class SignalSentenceSummarizer:
    """Keep signal-bearing sentences, in original order, within budget."""

    name = "signal-sentences"

    def summarize(self, messages: Sequence[Message], max_tokens: int) -> str:
        kept: list[str] = []
        used = 0
        for message in messages:
            for sentence in re.split(r"(?<=[.!?])\s+", message.content):
                if not _SIGNAL.search(sentence):
                    continue
                cost = estimate_tokens(sentence)
                if used + cost > max_tokens:
                    continue
                kept.append(sentence)
                used += cost
        return " ".join(kept)


def main() -> None:
    benchmark = generate_benchmark(seed=42, num_transcripts=3)
    strategies = [
        TruncationStrategy("tail"),
        SummarizerBackedStrategy(SignalSentenceSummarizer()),
    ]
    report = evaluate(benchmark, strategies, budgets=[256, 512], seed=42)
    for result in report.results:
        print(
            f"{result.strategy:28s} budget={result.budget:4d} "
            f"probe_success={result.success_rate:.1%} "
            f"retention={result.retention_rate:.1%}"
        )


if __name__ == "__main__":
    main()
