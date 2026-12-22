"""Context-compaction strategies.

Every strategy implements the same protocol::

    compact(transcript, budget, query=None) -> CompactedContext

and guarantees ``compacted_tokens <= budget``. ``query`` is the question the
compacted context will be used to answer, when the architecture knows it:
retrieval-memory systems query their store at answer time, so they receive
it; truncation and summarization compact blind, ahead of any future question,
and ignore it. That asymmetry is intentional -- it models how these systems
actually behave in an agent loop, and the benchmark documents it.

Strategies provided:

* :class:`TruncationStrategy` -- head / tail (sliding window) / head+tail.
* :class:`ExtractiveSummaryStrategy` -- deterministic salience-based summary.
* :class:`RetrievalMemoryStrategy` -- TF-IDF retrieval over all turns.
* :class:`HybridSummaryRetrievalStrategy` -- summary + retrieved turns.
* :class:`SummarizerBackedStrategy` -- adapter for any ``Summarizer``
  (e.g. a real LLM) so it can be benchmarked against the baselines.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import CompactedContext, Message, Transcript, build_compacted
from .retrieval import TfidfIndex
from .summarizer import ExtractiveSummarizer, Summarizer
from .tokens import (
    DEFAULT_ESTIMATOR,
    MESSAGE_OVERHEAD_TOKENS,
    TokenEstimator,
    truncate_text_to_tokens,
)


@runtime_checkable
class CompactionStrategy(Protocol):
    name: str
    description: str

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        ...


def _fit_messages(
    prioritized: list[Message],
    budget: int,
    estimator: TokenEstimator,
) -> list[Message]:
    """Greedily take messages in priority order until ``budget`` is full.

    A message that does not fit whole is truncated to the remaining budget
    (rather than skipped) when it is the highest-priority remaining one and
    at least a few tokens are left; smaller later messages may still fit
    after a too-large one is skipped. The result is returned in original
    transcript order.
    """
    if budget <= 0:
        return []
    chosen: list[Message] = []
    remaining = budget
    for position, message in enumerate(prioritized):
        cost = message.token_cost(estimator)
        if cost <= remaining:
            chosen.append(message)
            remaining -= cost
        elif position == 0 and remaining > MESSAGE_OVERHEAD_TOKENS + 2:
            # The single most important message alone exceeds the budget:
            # keep a truncated version instead of losing it entirely.
            content_budget = remaining - MESSAGE_OVERHEAD_TOKENS
            truncated = truncate_text_to_tokens(
                message.content, content_budget, estimator
            )
            if truncated:
                chosen.append(message.with_content(truncated))
                remaining -= chosen[-1].token_cost(estimator)
        # Otherwise skip it; a shorter message later may still fit.
        if remaining <= MESSAGE_OVERHEAD_TOKENS:
            break
    chosen.sort(key=lambda m: m.index)
    return chosen


class TruncationStrategy:
    """Keep a contiguous slice of the transcript; drop the rest.

    Modes:

    * ``tail`` -- sliding window: system prompt + most recent turns. This is
      what most agent frameworks do by default, and it silently forgets
      everything early.
    * ``head`` -- system prompt + earliest turns; forgets recent state.
    * ``head_tail`` -- half the budget to the start, half to the end; the
      middle is dropped, which is where "lost in the middle" shows up.

    System messages are always kept first (truncated only if they alone
    exceed the budget).
    """

    def __init__(
        self,
        mode: str = "tail",
        estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    ) -> None:
        if mode not in ("head", "tail", "head_tail"):
            raise ValueError(f"unknown truncation mode {mode!r}")
        self.mode = mode
        self.estimator = estimator
        self.name = f"truncation-{mode.replace('_', '-')}"
        self.description = {
            "head": "Keep system prompt + earliest turns that fit; drop the rest.",
            "tail": "Sliding window: system prompt + most recent turns that fit.",
            "head_tail": "Keep the first half and last half of the budget; drop the middle.",
        }[mode]

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        original = transcript.token_cost(self.estimator)
        if budget <= 0:
            return build_compacted(self.name, [], budget, original, self.estimator)
        system = list(transcript.system_messages)
        rest = [m for m in transcript.messages if m.role != "system"]
        kept_system = _fit_messages(system, budget, self.estimator)
        remaining = budget - sum(m.token_cost(self.estimator) for m in kept_system)

        if self.mode == "head":
            kept = _fit_messages(rest, remaining, self.estimator)
        elif self.mode == "tail":
            kept = _fit_messages(list(reversed(rest)), remaining, self.estimator)
        else:  # head_tail
            head_budget = remaining // 2
            head = _fit_messages(rest, head_budget, self.estimator)
            head_ids = {m.index for m in head}
            tail_pool = [m for m in reversed(rest) if m.index not in head_ids]
            tail_budget = remaining - sum(
                m.token_cost(self.estimator) for m in head
            )
            tail = _fit_messages(tail_pool, tail_budget, self.estimator)
            kept = head + tail
        messages = sorted(kept_system + kept, key=lambda m: m.index)
        return build_compacted(
            self.name,
            messages,
            budget,
            original,
            self.estimator,
            metadata={"mode": self.mode, "kept_messages": len(messages)},
        )


class ExtractiveSummaryStrategy:
    """Replace the transcript with a salience-scored extractive summary."""

    name = "extractive-summary"
    description = (
        "Deterministic extractive summary: keep the highest-salience "
        "sentences (IDs, numbers, names, decisions) that fit the budget."
    )

    def __init__(self, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> None:
        self.estimator = estimator
        self.summarizer = ExtractiveSummarizer(estimator)

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        original = transcript.token_cost(self.estimator)
        if budget <= MESSAGE_OVERHEAD_TOKENS:
            return build_compacted(self.name, [], budget, original, self.estimator)
        system = list(transcript.system_messages)
        kept_system = _fit_messages(system, budget, self.estimator)
        system_cost = sum(m.token_cost(self.estimator) for m in kept_system)
        summary_budget = budget - system_cost - MESSAGE_OVERHEAD_TOKENS
        messages = list(kept_system)
        if summary_budget > 0:
            body = [m for m in transcript.messages if m.role != "system"]
            summary = self.summarizer.summarize(body, summary_budget)
            if summary:
                messages.append(Message(role="system", content=summary, index=-1))
        messages.sort(key=lambda m: m.index)
        return build_compacted(
            self.name, messages, budget, original, self.estimator,
            metadata={"summarizer": self.summarizer.name},
        )


class RetrievalMemoryStrategy:
    """Store every turn externally; retrieve the most relevant to the query.

    The query is the current question (or, when none is supplied, the last
    user message). Retrieved turns are returned in original order. Unlike
    truncation/summarization this architecture never destroys information --
    it only risks failing to retrieve it -- which is why it is evaluated
    query-by-query in the benchmark.
    """

    name = "retrieval-memory"
    description = (
        "Keep all turns in a TF-IDF store; retrieve the top turns relevant "
        "to the current query within the budget."
    )

    def __init__(self, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> None:
        self.estimator = estimator

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        original = transcript.token_cost(self.estimator)
        if budget <= 0:
            return build_compacted(self.name, [], budget, original, self.estimator)
        system = list(transcript.system_messages)
        kept_system = _fit_messages(system, budget, self.estimator)
        remaining = budget - sum(m.token_cost(self.estimator) for m in kept_system)

        effective_query = query
        if not effective_query:
            last_user = transcript.last_user_message()
            effective_query = last_user.content if last_user else ""

        body = [m for m in transcript.messages if m.role != "system"]
        hits = TfidfIndex(body).search(effective_query)
        if hits:
            prioritized = [hit.message for hit in hits]
        else:
            # No lexical overlap at all: fall back to recency, like a
            # sliding window, rather than returning an empty context.
            prioritized = list(reversed(body))
        kept = _fit_messages(prioritized, remaining, self.estimator)
        messages = sorted(kept_system + kept, key=lambda m: m.index)
        return build_compacted(
            self.name,
            messages,
            budget,
            original,
            self.estimator,
            metadata={
                "query_used": bool(effective_query),
                "retrieved_messages": len(kept),
                "fallback_recency": not bool(hits),
            },
        )


class HybridSummaryRetrievalStrategy:
    """Half the budget to an extractive summary, half to retrieved turns.

    Retrieval runs first; the summary is then built from the turns that were
    *not* retrieved, so the two halves do not waste budget duplicating each
    other. This mirrors production designs that keep a rolling summary for
    general state plus a retrieval store for exact details.
    """

    name = "hybrid-summary-retrieval"
    description = (
        "Split the budget between an extractive summary of non-retrieved "
        "turns and TF-IDF-retrieved turns relevant to the query."
    )

    def __init__(
        self,
        summary_fraction: float = 0.5,
        estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    ) -> None:
        if not 0.0 < summary_fraction < 1.0:
            raise ValueError("summary_fraction must be between 0 and 1")
        self.summary_fraction = summary_fraction
        self.estimator = estimator
        self.summarizer = ExtractiveSummarizer(estimator)
        self._retrieval = RetrievalMemoryStrategy(estimator)

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        original = transcript.token_cost(self.estimator)
        if budget <= MESSAGE_OVERHEAD_TOKENS:
            return build_compacted(self.name, [], budget, original, self.estimator)
        system = list(transcript.system_messages)
        kept_system = _fit_messages(system, budget, self.estimator)
        system_cost = sum(m.token_cost(self.estimator) for m in kept_system)
        usable = budget - system_cost

        retrieval_budget = int(usable * (1.0 - self.summary_fraction))
        body = [m for m in transcript.messages if m.role != "system"]
        effective_query = query
        if not effective_query:
            last_user = transcript.last_user_message()
            effective_query = last_user.content if last_user else ""
        hits = TfidfIndex(body).search(effective_query)
        prioritized = (
            [hit.message for hit in hits] if hits else list(reversed(body))
        )
        retrieved = _fit_messages(prioritized, retrieval_budget, self.estimator)
        retrieved_cost = sum(m.token_cost(self.estimator) for m in retrieved)
        retrieved_ids = {m.index for m in retrieved}

        summary_budget = usable - retrieved_cost - MESSAGE_OVERHEAD_TOKENS
        messages = list(kept_system) + retrieved
        if summary_budget > 0:
            rest = [m for m in body if m.index not in retrieved_ids]
            summary = self.summarizer.summarize(rest, summary_budget)
            if summary:
                messages.append(Message(role="system", content=summary, index=-1))
        messages.sort(key=lambda m: m.index)
        return build_compacted(
            self.name,
            messages,
            budget,
            original,
            self.estimator,
            metadata={
                "summary_fraction": self.summary_fraction,
                "retrieved_messages": len(retrieved),
            },
        )


class SummarizerBackedStrategy:
    """Adapt any :class:`~.summarizer.Summarizer` into a compaction strategy.

    This is the integration point for a real LLM summarizer: implement
    ``summarize(messages, max_tokens) -> str`` with your model call and the
    benchmark will evaluate it exactly like the built-in baselines. Output
    that exceeds the budget is truncated, so a misbehaving summarizer cannot
    break the budget invariant -- it just loses its tail, which the metrics
    will reflect.
    """

    def __init__(
        self,
        summarizer: Summarizer,
        estimator: TokenEstimator = DEFAULT_ESTIMATOR,
        name: str | None = None,
    ) -> None:
        self.summarizer = summarizer
        self.estimator = estimator
        self.name = name or f"summarizer-{summarizer.name}"
        self.description = f"Summary produced by the '{summarizer.name}' summarizer."

    def compact(
        self, transcript: Transcript, budget: int, query: str | None = None
    ) -> CompactedContext:
        original = transcript.token_cost(self.estimator)
        if budget <= MESSAGE_OVERHEAD_TOKENS:
            return build_compacted(self.name, [], budget, original, self.estimator)
        system = list(transcript.system_messages)
        kept_system = _fit_messages(system, budget, self.estimator)
        system_cost = sum(m.token_cost(self.estimator) for m in kept_system)
        summary_budget = budget - system_cost - MESSAGE_OVERHEAD_TOKENS
        messages = list(kept_system)
        truncated = False
        if summary_budget > 0:
            body = [m for m in transcript.messages if m.role != "system"]
            summary = self.summarizer.summarize(body, summary_budget)
            if self.estimator.estimate(summary) > summary_budget:
                summary = truncate_text_to_tokens(
                    summary, summary_budget, self.estimator
                )
                truncated = True
            if summary:
                messages.append(Message(role="system", content=summary, index=-1))
        messages.sort(key=lambda m: m.index)
        return build_compacted(
            self.name,
            messages,
            budget,
            original,
            self.estimator,
            metadata={"summarizer": self.summarizer.name, "truncated": truncated},
        )


def default_strategies(
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
) -> list[CompactionStrategy]:
    """The strategy set used by the CLI and the benchmark defaults."""
    return [
        TruncationStrategy("head", estimator),
        TruncationStrategy("tail", estimator),
        TruncationStrategy("head_tail", estimator),
        ExtractiveSummaryStrategy(estimator),
        RetrievalMemoryStrategy(estimator),
        HybridSummaryRetrievalStrategy(estimator=estimator),
    ]
