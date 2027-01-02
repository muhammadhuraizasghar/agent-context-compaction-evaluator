"""Deterministic token estimation.

This project deliberately has no runtime dependencies, so it cannot ship a
real model tokenizer (tiktoken, SentencePiece, a Hugging Face tokenizer, ...).
Instead it uses a documented approximation that is good enough to compare
compaction strategies against a shared budget:

* English prose tokenizes to roughly 4 characters per token with the
  byte-pair encodings used by current frontier models, so the estimator is
  ``ceil(len(text) / 4)`` for non-empty text.
* Each message additionally carries a fixed overhead of
  :data:`MESSAGE_OVERHEAD_TOKENS` tokens, standing in for the role marker and
  chat-template scaffolding a real API would add around every turn.

Consequences to keep in mind when reading benchmark numbers:

* Absolute token counts will differ from any specific model's tokenizer,
  typically by 10-20% on prose and more on code or non-English text.
* *Relative* comparisons between strategies under the same estimator and the
  same budget are meaningful, which is what this evaluator is for.
* The estimator is monotonic in text length and exact for the empty string,
  which is all the budget-enforcement code relies on.

If you need exact counts for a specific model, implement the
:class:`TokenEstimator` protocol with that model's tokenizer and pass it to
the strategies; nothing else in the codebase assumes this approximation.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

#: Approximate characters per token for English prose under BPE tokenizers.
CHARS_PER_TOKEN = 4

#: Fixed per-message overhead for role markers / chat-template scaffolding.
MESSAGE_OVERHEAD_TOKENS = 4


@runtime_checkable
class TokenEstimator(Protocol):
    """Anything that can estimate the token cost of a piece of text."""

    def estimate(self, text: str) -> int:
        """Return the estimated number of tokens in ``text``."""
        ...


class CharRatioTokenEstimator:
    """The default estimator: ``ceil(len(text) / chars_per_token)``."""

    def __init__(self, chars_per_token: int = CHARS_PER_TOKEN) -> None:
        # NaN would make every estimate raise inside math.ceil and infinity
        # would report one token for any text, so reject both up front.
        if isinstance(chars_per_token, bool) or not isinstance(chars_per_token, (int, float)) or not math.isfinite(chars_per_token) or chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive and finite")
        self.chars_per_token = chars_per_token

    def estimate(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))


#: Shared default instance; strategies accept an override for exact tokenizers.
DEFAULT_ESTIMATOR = CharRatioTokenEstimator()


def estimate_tokens(text: str, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> int:
    """Estimate tokens in raw text (no message overhead)."""
    return estimator.estimate(text)


def estimate_message_tokens(
    content: str,
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    overhead: int = MESSAGE_OVERHEAD_TOKENS,
) -> int:
    """Estimate tokens for one chat message, including template overhead."""
    if isinstance(overhead, bool) or not isinstance(overhead, int) or overhead < 0:
        # A fractional overhead made every message cost a float, so token
        # totals stopped being integers and budget comparisons drifted.
        raise ValueError("overhead must be a non-negative integer")
    return overhead + estimator.estimate(content)


def truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
) -> str:
    """Return the longest prefix of ``text`` that fits in ``max_tokens``.

    A trailing ellipsis is appended when text is actually cut, and the result
    (ellipsis included) is guaranteed to fit the budget under ``estimator``.
    The search is a binary search over prefix length, so it works with any
    monotonic estimator, not just the character-ratio default.
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ValueError("max_tokens must be an integer")
    if max_tokens <= 0:
        return ""
    if estimator.estimate(text) <= max_tokens:
        return text
    ellipsis = "…"
    if estimator.estimate(ellipsis) > max_tokens:
        return ""
    lo, hi = 0, len(text)
    # Invariant: prefix of length lo fits (with ellipsis), hi does not.
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimator.estimate(text[:mid] + ellipsis) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis
