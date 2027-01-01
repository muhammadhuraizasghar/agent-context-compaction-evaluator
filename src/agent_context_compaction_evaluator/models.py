"""Core data model: messages, transcripts, and compacted contexts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .tokens import DEFAULT_ESTIMATOR, TokenEstimator, estimate_message_tokens

VALID_ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True)
class Message:
    """One turn in an agent transcript.

    ``index`` is the message's position in the original transcript. Strategies
    preserve it so a compacted context can always be traced back to, and
    re-ordered into, the original conversation order.
    """

    role: str
    content: str
    index: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"invalid role {self.role!r}; expected one of {VALID_ROLES}"
            )
        # Non-string content only failed later, deep inside the token
        # estimator or sentence splitter, with an error that named neither
        # the message nor the field. A boolean index is an int subclass,
        # so True would silently sort as position 1.
        if not isinstance(self.content, str):
            raise ValueError("message content must be a string")
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise ValueError("message index must be an integer")

    def token_cost(self, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> int:
        return estimate_message_tokens(self.content, estimator)

    def with_content(self, content: str) -> "Message":
        return Message(
            role=self.role, content=content, index=self.index, metadata=self.metadata
        )


@dataclass(frozen=True)
class Transcript:
    """An ordered, immutable sequence of messages."""

    messages: tuple[Message, ...]

    def __init__(self, messages: Iterable[Message]) -> None:
        # Re-index defensively: callers may build messages with placeholder
        # indices, but inside a transcript the position is authoritative.
        items = list(messages)
        for item in items:
            if not isinstance(item, Message):
                # Transcript("hello") iterated characters and failed with
                # AttributeError on str.role instead of naming the mistake.
                raise ValueError(
                    "transcript messages must be Message instances, "
                    f"got {type(item).__name__}"
                )
        msgs = tuple(
            Message(role=m.role, content=m.content, index=i, metadata=m.metadata)
            for i, m in enumerate(items)
        )
        object.__setattr__(self, "messages", msgs)

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.messages)

    def token_cost(self, estimator: TokenEstimator = DEFAULT_ESTIMATOR) -> int:
        return sum(m.token_cost(estimator) for m in self.messages)

    @property
    def system_messages(self) -> tuple[Message, ...]:
        return tuple(m for m in self.messages if m.role == "system")

    @property
    def text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)

    def last_user_message(self) -> Message | None:
        for message in reversed(self.messages):
            if message.role == "user":
                return message
        return None


@dataclass(frozen=True)
class CompactedContext:
    """The result of running one strategy under one token budget.

    Invariant: ``compacted_tokens <= budget`` whenever ``budget >= 0``. Every
    strategy in this package upholds it, including when a single message is
    larger than the whole budget (it is truncated, not dropped silently or
    allowed to overflow).
    """

    strategy: str
    messages: tuple[Message, ...]
    budget: int
    original_tokens: int
    compacted_tokens: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def within_budget(self) -> bool:
        return self.compacted_tokens <= self.budget

    @property
    def compression_ratio(self) -> float:
        """Original tokens divided by compacted tokens (>= 1 when shrinking)."""
        if self.compacted_tokens == 0:
            return float("inf") if self.original_tokens else 1.0
        return self.original_tokens / self.compacted_tokens

    @property
    def text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)

    @property
    def content_text(self) -> str:
        """Message contents only, without role prefixes (for extraction)."""
        return "\n".join(m.content for m in self.messages)


def build_compacted(
    strategy: str,
    messages: Sequence[Message],
    budget: int,
    original_tokens: int,
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    metadata: Mapping[str, Any] | None = None,
) -> CompactedContext:
    """Assemble a :class:`CompactedContext`, computing its token cost."""
    msgs = tuple(messages)
    return CompactedContext(
        strategy=strategy,
        messages=msgs,
        budget=budget,
        original_tokens=original_tokens,
        compacted_tokens=sum(m.token_cost(estimator) for m in msgs),
        metadata=dict(metadata or {}),
    )
