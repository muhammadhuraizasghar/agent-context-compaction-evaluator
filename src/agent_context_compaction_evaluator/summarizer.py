"""Pluggable summarizer interface plus a deterministic reference summarizer.

Real agent systems usually compact context by asking an LLM to summarize the
older turns. That makes evaluation awkward: results depend on the model, the
prompt, temperature, and an API key. This module separates the *interface*
from any particular model:

* :class:`Summarizer` is the protocol a real LLM adapter implements.
* :class:`ExtractiveSummarizer` is a deterministic, dependency-free reference
  implementation. It scores every sentence for salience -- identifiers,
  numbers, named entities, decision/constraint language, and rare terms --
  and keeps the highest-scoring sentences that fit the budget, in original
  order. It never invents text, so anything in its output was in the input.
* :class:`SummarizerBackedStrategy` (in ``strategies.py``) turns any
  ``Summarizer`` into a compaction strategy, so an LLM adapter can be dropped
  into the benchmark and compared against the baselines on equal footing.

See ``docs/design.md`` for a worked example of wiring a real LLM summarizer.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from .models import Message
from .text import content_tokens, split_sentences
from .tokens import DEFAULT_ESTIMATOR, TokenEstimator, truncate_text_to_tokens

_ID_RE = re.compile(r"\b[A-Z]{2,}[-_]\d+\b")
_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+\b")

#: Words that signal a sentence carries a decision, constraint, or commitment
#: -- exactly the content an agent must not lose when its context is compacted.
#: Weights reflect signal strength: an explicit "decision"/"constraint" marker
#: is worth more than a passing "confirmed". A flat keyword count would let
#: sentences that happen to stack weak markers (approved + budget + confirmed)
#: systematically crowd out explicit decisions, which is the opposite of what
#: a compaction summary should do.
KEYWORD_WEIGHTS: dict[str, float] = {
    "decision": 3.0,
    "decided": 3.0,
    "constraint": 3.0,
    "must": 2.5,
    "never": 2.0,
    "required": 2.0,
    "requirement": 2.0,
    "deadline": 2.0,
    "owner": 2.0,
    "responsible": 2.0,
    "assigned": 1.5,
    "budget": 1.5,
    "approved": 1.0,
    "approval": 1.0,
    "agreed": 1.0,
    "chosen": 1.0,
    "selected": 1.0,
    "committed": 1.0,
    "priority": 1.0,
    "blocked": 1.0,
    "risk": 1.0,
    "always": 0.5,
    "confirmed": 0.5,
    "final": 0.5,
}
DECISION_KEYWORDS = frozenset(KEYWORD_WEIGHTS)

ROLE_WEIGHTS = {"system": 1.5, "user": 1.25, "assistant": 1.0, "tool": 0.8}


@runtime_checkable
class Summarizer(Protocol):
    """Interface for anything that can summarize messages into a budget."""

    name: str

    def summarize(self, messages: Sequence[Message], max_tokens: int) -> str:
        """Return a summary of ``messages`` fitting ``max_tokens`` tokens.

        Implementations should respect the budget, but callers must not rely
        on it: :class:`~.strategies.SummarizerBackedStrategy` truncates
        over-budget output so the budget invariant always holds.
        """
        ...


@dataclass(frozen=True)
class ScoredSentence:
    text: str
    score: float
    message_index: int
    sentence_index: int


def score_sentences(messages: Sequence[Message]) -> list[ScoredSentence]:
    """Score every sentence in ``messages`` for salience.

    Score components (additive, then scaled by the source role's weight):

    * identifier pattern (``TXN-48291``): +3.0 each, capped
    * number: +1.5 each, capped -- numbers are usually load-bearing facts
    * multi-word capitalized entity (a name): +1.5 each, capped
    * decision/constraint keyword: +2.0 each, capped
    * rarity: mean IDF of the sentence's content terms across the transcript,
      so sentences about unusual topics outrank routine status chatter
    * a small length penalty keeps one-line facts ahead of rambling turns
    """
    per_message: list[list[str]] = [split_sentences(m.content) for m in messages]
    all_sentences = [s for sentences in per_message for s in sentences]
    doc_freq: Counter[str] = Counter()
    for sentence in all_sentences:
        doc_freq.update(set(content_tokens(sentence)))
    n = max(1, len(all_sentences))

    def idf(term: str) -> float:
        return math.log((1 + n) / (1 + doc_freq.get(term, 0))) + 1.0

    scored: list[ScoredSentence] = []
    for message, sentences in zip(messages, per_message):
        for sentence_index, sentence in enumerate(sentences):
            terms = content_tokens(sentence)
            rarity = sum(idf(t) for t in set(terms)) / max(1, len(set(terms)))
            score = rarity
            score += 3.0 * min(2, len(_ID_RE.findall(sentence)))
            score += 1.5 * min(3, len(_NUMBER_RE.findall(sentence)))
            score += 1.5 * min(2, len(_ENTITY_RE.findall(sentence)))
            lowered = set(terms)
            keyword_score = sum(
                KEYWORD_WEIGHTS[word] for word in lowered & DECISION_KEYWORDS
            )
            score += min(4.0, keyword_score)
            score -= 0.02 * max(0, len(terms) - 20)
            score *= ROLE_WEIGHTS.get(message.role, 1.0)
            scored.append(
                ScoredSentence(
                    text=sentence,
                    score=score,
                    message_index=message.index,
                    sentence_index=sentence_index,
                )
            )
    return scored


class ExtractiveSummarizer:
    """Deterministic extractive summarizer; the reference implementation.

    Selects the highest-salience sentences that fit ``max_tokens`` and emits
    them in original transcript order. Same input, same output, every run --
    which is what makes it usable as a benchmark baseline and in tests.
    """

    name = "extractive"

    def __init__(self, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> None:
        self.estimator = estimator

    def summarize(self, messages: Sequence[Message], max_tokens: int) -> str:
        if max_tokens <= 0 or not messages:
            return ""
        header = "Summary of earlier context:"
        header_cost = self.estimator.estimate(header + "\n")
        if header_cost >= max_tokens:
            return truncate_text_to_tokens(header, max_tokens, self.estimator)
        remaining = max_tokens - header_cost

        ranked = sorted(
            score_sentences(messages),
            key=lambda s: (-s.score, s.message_index, s.sentence_index),
        )
        chosen: list[ScoredSentence] = []
        seen: set[str] = set()
        for candidate in ranked:
            if candidate.text in seen:
                continue
            line = f"- {candidate.text}"
            cost = self.estimator.estimate(line + "\n")
            if cost <= remaining:
                chosen.append(candidate)
                seen.add(candidate.text)
                remaining -= cost
        if not chosen:
            # Even the best sentence does not fit whole; keep a truncated
            # version of it rather than returning an empty summary.
            best = ranked[0].text if ranked else ""
            body = truncate_text_to_tokens(f"- {best}", remaining, self.estimator)
            return f"{header}\n{body}" if body else header
        chosen.sort(key=lambda s: (s.message_index, s.sentence_index))
        lines = [header] + [f"- {s.text}" for s in chosen]
        return "\n".join(lines)
