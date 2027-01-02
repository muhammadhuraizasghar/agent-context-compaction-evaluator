"""Deterministic answer extraction from a compacted context.

The benchmark must measure *retention* -- did the fact survive compaction? --
not the reading comprehension of whichever LLM happens to answer. So probes
are answered by a deterministic extractor:

1. Split the compacted context into sentences.
2. Rank sentences by content-word overlap with the probe question.
3. From the best-matching sentence, extract a typed answer when the fact
   type has a recognizable shape (an ID pattern, a number); otherwise return
   the sentence itself as the answer.

A probe succeeds when the expected value appears in the extracted answer.
This is intentionally stricter than "the value appears somewhere in the
context" (reported separately as fact retention): a fact buried in a context
where a more question-similar sentence shadows it counts as retained but not
successfully answered, which mirrors a real model being distracted by
near-miss context. The limitation cuts both ways and is documented in the
README: this extractor is weaker than a good LLM reader and stronger than a
careless one.
"""

from __future__ import annotations

import re

from .text import content_tokens, split_sentences

_ID_RE = re.compile(r"\b[A-Z]{2,}[-_]\d+\b")
# The optional leading minus keeps a negative balance or delta negative:
# without it "-4200 dollars" extracted as "4200", flipping the fact.
# The lookbehind stops a hyphen joining an identifier (TXN-48291) or a
# range (10-20) from being read as a sign.
_NUMBER_RE = re.compile(r"(?<!\w)-?\d[\d,]*(?:\.\d+)?\b")

#: Minimum question/sentence content-word overlap to attempt an answer.
MIN_OVERLAP = 2


def rank_sentences(context_text: str, question: str) -> list[tuple[int, str]]:
    """Sentences in ``context_text`` ranked by overlap with ``question``."""
    question_terms = set(content_tokens(question))
    if not question_terms:
        return []
    scored: list[tuple[int, int, str]] = []
    for position, sentence in enumerate(split_sentences(context_text)):
        overlap = len(question_terms & set(content_tokens(sentence)))
        if overlap:
            scored.append((overlap, -position, sentence))
    scored.sort(reverse=True)
    return [(overlap, sentence) for overlap, _neg_pos, sentence in scored]


def extract_answer(
    context_text: str, question: str, fact_type: str = ""
) -> str | None:
    """Extract an answer to ``question`` from ``context_text``, or ``None``."""
    ranked = rank_sentences(context_text, question)
    if not ranked or ranked[0][0] < MIN_OVERLAP:
        return None
    best_sentence = ranked[0][1]
    if fact_type == "id":
        match = _ID_RE.search(best_sentence)
        return match.group(0) if match else best_sentence
    if fact_type == "number":
        match = _NUMBER_RE.search(best_sentence)
        return match.group(0) if match else best_sentence
    # Names, decisions, and constraints are phrases; the sentence is the
    # extracted answer and success checks the expected phrase inside it.
    return best_sentence


def _contains_value(text: str, expected_value: str) -> bool:
    """Case-insensitive containment that respects value boundaries.

    A plain substring check scores expected ``"42"`` as present in
    ``"420 items"`` and expected ``"TXN-4829"`` as present in
    ``"TXN-48291"``, inflating both probe success and retention. When the
    expected value starts or ends with a word character, the neighbouring
    character in the text must not also be a word character (or a hyphen
    joining it into a longer identifier).
    """
    if not expected_value:
        return False
    pattern = re.escape(expected_value)
    if expected_value[0].isalnum() or expected_value[0] == "_":
        pattern = r"(?<![A-Za-z0-9_-])" + pattern
    if expected_value[-1].isalnum() or expected_value[-1] == "_":
        pattern = pattern + r"(?![A-Za-z0-9_-])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def answer_is_correct(answer: str | None, expected_value: str) -> bool:
    if answer is None:
        return False
    return _contains_value(answer, expected_value)


def value_is_retained(context_text: str, expected_value: str) -> bool:
    """True when the exact value appears anywhere in the compacted context."""
    return _contains_value(context_text, expected_value)
