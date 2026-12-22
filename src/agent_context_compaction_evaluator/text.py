"""Small text utilities shared by summarization, retrieval, and answering."""

from __future__ import annotations

import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")

#: Function words that carry no topical signal for retrieval or salience.
STOPWORDS = frozenset(
    """
    a an the and or but if then else of at by for with about into through
    after over between out against during without before under around among
    is are was were be been being have has had do does did will would shall
    should can could may might must i you he she it we they this that these
    those am an as to in on from what which who whom whose when where why how
    all any both each few more most other some such no nor not only own same
    so than too very just also there here
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping hyphenated IDs intact.

    ``TXN-48291`` tokenizes to ``["txn-48291"]`` rather than ``["txn",
    "48291"]`` so exact identifiers stay searchable as a unit.
    """
    return _WORD_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences (newlines also break sentences)."""
    sentences = []
    for chunk in text.split("\n"):
        for match in _SENTENCE_RE.findall(chunk):
            sentence = match.strip(" \t-•*")
            if sentence:
                sentences.append(sentence)
    return sentences


def term_frequencies(text: str) -> Counter[str]:
    return Counter(content_tokens(text))
