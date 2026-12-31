"""Evaluation runner and metric aggregation.

For every (strategy, budget) pair the runner compacts each benchmark
transcript and probes every planted fact. Two architectural details matter:

* Query-blind strategies (truncation, summarization) compact once per
  transcript; the same compacted context answers every probe, exactly as in
  an agent loop where compaction happens before future questions are known.
* Query-aware strategies (retrieval, hybrid) compact once per probe with
  the probe as the query, modelling a memory store queried at answer time.

Latency is the mean wall-clock time per compaction call. It is indicative
only -- it depends on the machine -- and is excluded from determinism checks.
Every other number is a deterministic function of the seed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from .answering import answer_is_correct, extract_answer, value_is_retained
from .benchmark import GeneratedTranscript
from .strategies import CompactionStrategy

#: Strategies that receive the probe question at compaction time.
QUERY_AWARE_STRATEGIES = frozenset({"retrieval-memory", "hybrid-summary-retrieval"})


@dataclass
class Breakdown:
    probes: int = 0
    successes: int = 0
    retained: int = 0

    @property
    def success_rate(self) -> float:
        return self.successes / self.probes if self.probes else 0.0

    @property
    def retention_rate(self) -> float:
        return self.retained / self.probes if self.probes else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "probes": self.probes,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "retention_rate": round(self.retention_rate, 4),
        }


@dataclass
class StrategyResult:
    strategy: str
    budget: int
    probes: int = 0
    successes: int = 0
    retained: int = 0
    total_original_tokens: int = 0
    total_compacted_tokens: int = 0
    compaction_calls: int = 0
    total_latency_ms: float = 0.0
    by_fact_type: dict[str, Breakdown] = field(default_factory=dict)
    by_position: dict[str, Breakdown] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.successes / self.probes if self.probes else 0.0

    @property
    def retention_rate(self) -> float:
        return self.retained / self.probes if self.probes else 0.0

    @property
    def avg_compacted_tokens(self) -> float:
        # Averaged per probe evaluation so query-aware and query-blind
        # strategies are comparable on the context size actually presented.
        return self.total_compacted_tokens / self.probes if self.probes else 0.0

    @property
    def avg_original_tokens(self) -> float:
        return self.total_original_tokens / self.probes if self.probes else 0.0

    @property
    def compression_ratio(self) -> float:
        if self.total_compacted_tokens == 0:
            return float("inf")
        return self.total_original_tokens / self.total_compacted_tokens

    @property
    def mean_latency_ms(self) -> float:
        if self.compaction_calls == 0:
            return 0.0
        return self.total_latency_ms / self.compaction_calls

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "budget": self.budget,
            "probes": self.probes,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "fact_retention_rate": round(self.retention_rate, 4),
            "avg_original_tokens": round(self.avg_original_tokens, 1),
            "avg_compacted_tokens": round(self.avg_compacted_tokens, 1),
            "compression_ratio": round(self.compression_ratio, 2),
            "mean_compaction_latency_ms": round(self.mean_latency_ms, 3),
            "compaction_calls": self.compaction_calls,
            "by_fact_type": {
                k: v.to_dict() for k, v in sorted(self.by_fact_type.items())
            },
            "by_position": {
                k: v.to_dict() for k, v in sorted(self.by_position.items())
            },
        }


@dataclass(frozen=True)
class EvaluationReport:
    seed: int
    num_transcripts: int
    num_turns: int
    facts_per_transcript: int
    budgets: tuple[int, ...]
    results: tuple[StrategyResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "num_transcripts": self.num_transcripts,
            "num_turns": self.num_turns,
            "facts_per_transcript": self.facts_per_transcript,
            "budgets": list(self.budgets),
            "results": [r.to_dict() for r in self.results],
        }


def _record(
    result: StrategyResult,
    fact_type: str,
    position: str,
    success: bool,
    retained: bool,
) -> None:
    result.probes += 1
    result.successes += int(success)
    result.retained += int(retained)
    for table, key in ((result.by_fact_type, fact_type), (result.by_position, position)):
        bucket = table.setdefault(key, Breakdown())
        bucket.probes += 1
        bucket.successes += int(success)
        bucket.retained += int(retained)


def evaluate(
    benchmark: Sequence[GeneratedTranscript],
    strategies: Sequence[CompactionStrategy],
    budgets: Sequence[int],
    seed: int = 42,
) -> EvaluationReport:
    """Run every strategy at every budget over the benchmark transcripts."""
    if not benchmark:
        raise ValueError("benchmark must contain at least one transcript")
    if not strategies:
        raise ValueError("at least one strategy is required")
    if not budgets:
        raise ValueError("at least one budget is required")
    if any(budget <= 0 for budget in budgets):
        raise ValueError("budgets must be positive integers")
    if len(set(budgets)) != len(budgets):
        # A repeated budget would produce duplicate result rows that look
        # like independent measurements in tables and reports.
        raise ValueError("budgets must not contain duplicates")
    results: list[StrategyResult] = []
    for strategy in strategies:
        query_aware = strategy.name in QUERY_AWARE_STRATEGIES
        for budget in budgets:
            result = StrategyResult(strategy=strategy.name, budget=budget)
            for generated in benchmark:
                transcript = generated.transcript
                shared_context = None
                if not query_aware:
                    start = time.perf_counter()
                    shared_context = strategy.compact(transcript, budget)
                    result.total_latency_ms += (time.perf_counter() - start) * 1000
                    result.compaction_calls += 1
                for fact in generated.facts:
                    if query_aware:
                        start = time.perf_counter()
                        context = strategy.compact(
                            transcript, budget, query=fact.probe_question
                        )
                        result.total_latency_ms += (
                            time.perf_counter() - start
                        ) * 1000
                        result.compaction_calls += 1
                    else:
                        assert shared_context is not None
                        context = shared_context
                    if not context.within_budget:
                        raise AssertionError(
                            f"{strategy.name} exceeded budget {budget}: "
                            f"{context.compacted_tokens} tokens"
                        )
                    text = context.content_text
                    answer = extract_answer(text, fact.probe_question, fact.fact_type)
                    _record(
                        result,
                        fact.fact_type,
                        fact.position_bucket,
                        success=answer_is_correct(answer, fact.value),
                        retained=value_is_retained(text, fact.value),
                    )
                    result.total_original_tokens += context.original_tokens
                    result.total_compacted_tokens += context.compacted_tokens
            results.append(result)
    first = benchmark[0]
    return EvaluationReport(
        seed=seed,
        num_transcripts=len(benchmark),
        num_turns=len(first.transcript) - 1,
        facts_per_transcript=len(first.facts),
        budgets=tuple(budgets),
        results=tuple(results),
    )


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def format_table(report: EvaluationReport) -> str:
    """Plain-text results table for the terminal."""
    header = (
        f"{'strategy':<28} {'budget':>6} {'success':>8} {'retained':>9} "
        f"{'avg tok':>8} {'ratio':>6} {'ms/call':>8}"
    )
    lines = [
        f"seed={report.seed} transcripts={report.num_transcripts} "
        f"turns={report.num_turns} facts/transcript={report.facts_per_transcript}",
        header,
        "-" * len(header),
    ]
    for r in report.results:
        lines.append(
            f"{r.strategy:<28} {r.budget:>6} {_pct(r.success_rate):>8} "
            f"{_pct(r.retention_rate):>9} {r.avg_compacted_tokens:>8.0f} "
            f"{r.compression_ratio:>5.1f}x {r.mean_latency_ms:>8.2f}"
        )
    return "\n".join(lines)


def format_breakdowns(report: EvaluationReport) -> str:
    """Success rate by fact position, per strategy and budget."""
    lines = ["", "Probe success by fact position (early / middle / late):"]
    for r in report.results:
        parts = []
        for bucket in ("early", "middle", "late"):
            breakdown = r.by_position.get(bucket)
            parts.append(_pct(breakdown.success_rate) if breakdown else "n/a")
        lines.append(
            f"  {r.strategy:<28} budget={r.budget:<5} "
            f"early={parts[0]:>6} middle={parts[1]:>6} late={parts[2]:>6}"
        )
    lines.append("")
    lines.append("Probe success by fact type:")
    for r in report.results:
        parts = ", ".join(
            f"{fact_type}={_pct(b.success_rate)}"
            for fact_type, b in sorted(r.by_fact_type.items())
        )
        lines.append(f"  {r.strategy:<28} budget={r.budget:<5} {parts}")
    return "\n".join(lines)


def format_markdown(report: EvaluationReport) -> str:
    """Markdown report suitable for committing or pasting into a README."""
    lines = [
        "# Context-compaction evaluation report",
        "",
        f"- Seed: `{report.seed}`",
        f"- Transcripts: {report.num_transcripts} "
        f"({report.num_turns} body turns each, "
        f"{report.facts_per_transcript} planted facts each)",
        f"- Budgets (estimated tokens): {', '.join(str(b) for b in report.budgets)}",
        "",
        "| Strategy | Budget | Probe success | Fact retention | "
        "Avg compacted tokens | Compression | Mean compaction latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.results:
        lines.append(
            f"| {r.strategy} | {r.budget} | {_pct(r.success_rate)} "
            f"({r.successes}/{r.probes}) | {_pct(r.retention_rate)} | "
            f"{r.avg_compacted_tokens:.0f} | {r.compression_ratio:.1f}x | "
            f"{r.mean_latency_ms:.2f} ms |"
        )
    lines += [
        "",
        "## Probe success by fact position",
        "",
        "| Strategy | Budget | Early | Middle | Late |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in report.results:
        cells = []
        for bucket in ("early", "middle", "late"):
            breakdown = r.by_position.get(bucket)
            cells.append(_pct(breakdown.success_rate) if breakdown else "n/a")
        lines.append(
            f"| {r.strategy} | {r.budget} | {cells[0]} | {cells[1]} | {cells[2]} |"
        )
    lines += [
        "",
        "## Probe success by fact type",
        "",
        "| Strategy | Budget | " +
        " | ".join(sorted(report.results[0].by_fact_type)) + " |",
        "|---|---:|" + "---:|" * len(report.results[0].by_fact_type),
    ]
    for r in report.results:
        cells = [
            _pct(r.by_fact_type[t].success_rate)
            for t in sorted(report.results[0].by_fact_type)
        ]
        lines.append(f"| {r.strategy} | {r.budget} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Latency is wall-clock per compaction call on the machine that ran "
        "the evaluation and is indicative only. All other numbers are a "
        "deterministic function of the seed. Token counts use the documented "
        "character-ratio approximation (see `tokens.py`), and probes are "
        "answered by deterministic extraction, not by an LLM.",
        "",
    ]
    return "\n".join(lines)
