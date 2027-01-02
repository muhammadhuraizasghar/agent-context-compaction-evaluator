"""TF-IDF retrieval over transcript turns, implemented with the stdlib only.

This is the retrieval-memory half of the evaluator: keep every turn in an
external store, and at query time pull back only the turns most relevant to
the current question. TF-IDF with cosine similarity is a deliberately simple,
fully deterministic baseline -- no embeddings service, no API key, and the
same ranking on every machine. A production system would likely swap in dense
embeddings behind the same interface; see ``docs/design.md``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .models import Message
from .text import content_tokens


@dataclass(frozen=True)
class RetrievalHit:
    message: Message
    score: float


class TfidfIndex:
    """An in-memory TF-IDF index over a fixed set of messages.

    Term weight is ``tf * idf`` with ``tf`` normalized by document length and
    smoothed inverse document frequency ``log((1 + N) / (1 + df)) + 1``, so
    terms appearing in every document still get a small positive weight
    instead of vanishing. Ranking is by cosine similarity to the query.
    """

    def __init__(self, messages: list[Message] | tuple[Message, ...]) -> None:
        self.messages: tuple[Message, ...] = tuple(messages)
        doc_tokens = [content_tokens(m.content) for m in self.messages]
        self._doc_counts: list[Counter[str]] = [Counter(t) for t in doc_tokens]
        self._doc_lengths = [max(1, len(t)) for t in doc_tokens]

        doc_freq: Counter[str] = Counter()
        for counts in self._doc_counts:
            doc_freq.update(counts.keys())
        n = len(self.messages)
        self._idf: dict[str, float] = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        # IDF for a term never seen in the corpus: maximally rare.
        self._default_idf = math.log(1 + n) + 1.0 if n else 1.0
        self._doc_vectors = [self._vectorize_counts(c, length)
                             for c, length in zip(self._doc_counts, self._doc_lengths)]
        self._doc_norms = [
            math.sqrt(sum(w * w for w in vec.values())) or 1.0
            for vec in self._doc_vectors
        ]

    def _idf_of(self, term: str) -> float:
        return self._idf.get(term, self._default_idf)

    def _vectorize_counts(self, counts: Counter[str], length: int) -> dict[str, float]:
        return {
            term: (count / length) * self._idf_of(term)
            for term, count in counts.items()
        }

    def query_vector(self, query: str) -> dict[str, float]:
        tokens = content_tokens(query)
        if not tokens:
            return {}
        return self._vectorize_counts(Counter(tokens), len(tokens))

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        """Return messages ranked by cosine similarity to ``query``.

        Ties break toward the earlier message so results are deterministic.
        Messages with zero similarity are omitted.
        """
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
        ):
            # hits[:-1] would silently drop the last hit instead of
            # signalling the caller passed a nonsensical limit; a float
            # limit crashed the slice and True silently meant top_k=1.
            raise ValueError("top_k must be a non-negative integer")
        qvec = self.query_vector(query)
        if not qvec or not self.messages:
            return []
        qnorm = math.sqrt(sum(w * w for w in qvec.values())) or 1.0
        hits: list[RetrievalHit] = []
        for message, dvec, dnorm in zip(
            self.messages, self._doc_vectors, self._doc_norms
        ):
            # Dot product over the smaller side.
            if len(qvec) < len(dvec):
                dot = sum(w * dvec.get(term, 0.0) for term, w in qvec.items())
            else:
                dot = sum(w * qvec.get(term, 0.0) for term, w in dvec.items())
            score = dot / (qnorm * dnorm)
            if score > 0:
                hits.append(RetrievalHit(message=message, score=score))
        hits.sort(key=lambda h: (-h.score, h.message.index))
        return hits[:top_k] if top_k is not None else hits
