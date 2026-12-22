"""Reproducible synthetic benchmark: long agent transcripts with planted facts.

Real agent transcripts are private, unlabelled, and impossible to score
exactly. This generator trades realism for measurability:

* Each transcript is a long-horizon agent session (system prompt plus many
  user/assistant/tool turns of routine work).
* A known set of *key facts* -- identifiers, numbers, decisions, constraints,
  and accountable-owner names -- is planted at known positions (early /
  middle / late thirds), each tied to a unique topic phrase.
* The remaining turns are distractor chatter: plausible routine work that
  contains none of the planted values.
* Every fact has a probe question that can only be answered if the fact
  survived compaction.

Generation is fully seeded: the same seed produces byte-identical
transcripts on any machine, so results are reproducible and regressions are
detectable. The obvious limitation -- synthetic transcripts are cleaner than
real ones, and each fact is stated exactly once in a single sentence -- is
discussed in the README and ``docs/design.md``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .models import Message, Transcript

FACT_TYPES = ("id", "number", "decision", "constraint", "name")
POSITION_BUCKETS = ("early", "middle", "late")

SYSTEM_PROMPT = (
    "You are an autonomous engineering agent working through a long task list. "
    "Keep track of identifiers, budgets, decisions, constraints, and owners "
    "mentioned along the way; you will be asked about them later."
)

TOPICS = (
    "payment gateway migration",
    "inventory sync service",
    "customer onboarding flow",
    "search indexing pipeline",
    "billing reconciliation job",
    "mobile release train",
    "data warehouse backfill",
    "fraud detection rules",
    "email deliverability audit",
    "warehouse routing engine",
    "support ticket triage",
    "partner api integration",
    "checkout latency work",
    "identity verification step",
    "recommendation ranking model",
    "log retention policy",
    "database sharding plan",
    "feature flag cleanup",
    "vendor contract renewal",
    "incident response runbook",
    "analytics event schema",
    "image processing queue",
    "subscription renewal flow",
    "access control review",
    "cache invalidation design",
    "offline sync protocol",
    "pricing experiment setup",
    "translation vendor handoff",
    "backup restore drill",
    "rate limiting rollout",
    "audit trail export",
    "geocoding service swap",
    "notification preference center",
    "legacy report retirement",
    "session storage redesign",
    "webhook retry logic",
    "catalog import pipeline",
    "sla reporting dashboard",
    "key rotation schedule",
    "staging environment rebuild",
)

_ID_PREFIXES = ("TXN", "INV", "REQ", "TKT", "DEP", "MIG", "SEC", "OPS", "REL", "AUD")

_DECISION_OPTIONS = (
    "PostgreSQL", "Redis Streams", "Kafka", "SQLite", "ClickHouse",
    "gRPC", "GraphQL", "REST with webhooks", "server-sent events",
    "blue-green deployment", "canary releases", "feature-flagged rollout",
    "event sourcing", "CQRS", "a modular monolith", "microservices",
    "WebSockets", "long polling", "batch processing", "stream processing",
    "optimistic locking", "pessimistic locking", "vector search",
    "full-text search",
)

_CONSTRAINTS = (
    "no external network calls",
    "no customer data leaves the region",
    "read-only access to production",
    "zero downtime during the switch",
    "all changes behind a feature flag",
    "no schema changes on Fridays",
    "encryption at rest for every record",
    "manual review before any deletion",
    "backward compatibility for two releases",
    "no new third-party dependencies",
    "audit logging on every write",
    "rate limits stay below the vendor cap",
    "fallbacks for every external call",
    "no personally identifiable data in logs",
    "idempotent handlers for every event",
    "graceful degradation under load",
    "secrets only through the vault",
    "tests required for every migration",
    "no direct writes to the ledger",
    "access reviews every quarter",
    "data retention capped at ninety days",
    "signed artifacts for every release",
    "sandbox isolation for untrusted code",
    "explicit consent before data sharing",
)

_FIRST_NAMES = (
    "Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gustavo", "Hana",
    "Ibrahim", "Julia", "Kofi", "Lena", "Mateo", "Nadia", "Omar", "Priya",
    "Ruth", "Stefan", "Tara", "Yusuf",
)
_LAST_NAMES = (
    "Ahmed", "Brown", "Costa", "Dubois", "Evans", "Fischer", "Garcia",
    "Haddad", "Ivanov", "Johnson", "Khan", "Lopez", "Mensah", "Nguyen",
    "Osei", "Patel", "Rossi", "Smith", "Tanaka", "Weber",
)

_MODULES = (
    "parser", "scheduler", "renderer", "validator", "exporter", "importer",
    "formatter", "collector", "dispatcher", "aggregator", "watcher",
    "compiler", "indexer", "serializer", "monitor", "planner",
)

_DISTRACTORS = (
    "I inspected the {module} module and the recent log output looks consistent with the previous run of the same checks.",
    "Please continue checking the {module} area and report anything unusual you notice while going through the remaining files.",
    "The test suite for the {module} component finished with every check passing and no warnings in the captured output.",
    "I refactored a small helper inside the {module} code so the branching reads more clearly for the next reviewer.",
    "Looking at the {module} traces from the last hour, the latency pattern matches what we saw during the earlier session.",
    "The documentation page for the {module} workflow was updated with the new screenshots and a short troubleshooting section.",
    "I compared the {module} output against the reference snapshot and the differences are limited to ordering of entries.",
    "There is a minor naming inconsistency in the {module} package that we can clean up whenever the surrounding work settles.",
    "The {module} job completed its scheduled pass and wrote the usual summary lines to the shared activity log.",
    "I walked through the {module} configuration files and everything matches the settings we discussed in the planning thread.",
    "A few stale comments in the {module} source mention an older approach; removing them would make the file easier to scan.",
    "The {module} dashboard panels are rendering correctly again after the frontend cache was refreshed earlier today.",
)

# Near-miss distractors: turns that mention a topic without stating its fact,
# and tool-style output carrying numbers / build tags. Without these, lexical
# retrieval and salience scoring would face no competition at all and the
# benchmark would flatter both. They never contain a planted value.
_TOPIC_DISTRACTORS = (
    "We reviewed the {topic} status again and the remaining work items are progressing as expected this week.",
    "There was a short discussion about the {topic} in the standup, mostly covering scheduling and handoffs.",
    "The {topic} came up in passing while planning the next sprint, with no changes to report so far.",
    "I skimmed the latest notes on the {topic} and everything still matches the plan from earlier.",
)

_NUMERIC_DISTRACTORS = (
    "The {module} build finished as build {number} and the artifacts were uploaded to the shared storage location.",
    "Tool output: the {module} scan processed {number} records in the last pass with no errors flagged.",
    "The {module} pipeline run tagged BLD-{number} completed and its logs were archived for later inspection.",
    "Metrics snapshot for the {module} service shows {number} requests handled during the measurement window.",
)


def _distractor_content(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.20:
        return rng.choice(_TOPIC_DISTRACTORS).format(topic=rng.choice(TOPICS))
    if roll < 0.40:
        return rng.choice(_NUMERIC_DISTRACTORS).format(
            module=rng.choice(_MODULES), number=rng.randrange(1000, 99999)
        )
    return rng.choice(_DISTRACTORS).format(module=rng.choice(_MODULES))


@dataclass(frozen=True)
class PlantedFact:
    fact_id: str
    fact_type: str
    value: str
    statement: str
    probe_question: str
    topic: str
    position_bucket: str
    turn_index: int  # index into Transcript.messages


@dataclass(frozen=True)
class GeneratedTranscript:
    transcript: Transcript
    facts: tuple[PlantedFact, ...]
    seed: int
    index: int


def _fact_content(
    rng: random.Random,
    fact_type: str,
    topic: str,
    used_values: set[str],
) -> tuple[str, str, str]:
    """Return (value, statement, probe_question) for one planted fact."""
    if fact_type == "id":
        while True:
            value = f"{rng.choice(_ID_PREFIXES)}-{rng.randrange(10000, 99999)}"
            if value not in used_values:
                break
        statement = (
            f"For the {topic}, the tracking identifier is {value}. "
            "Keep it noted for later reconciliation work."
        )
        probe = f"What is the tracking identifier for the {topic}?"
    elif fact_type == "number":
        while True:
            value = str(rng.randrange(4000, 98000))
            if value not in used_values:
                break
        statement = (
            f"The approved budget for the {topic} is {value} dollars, "
            "as confirmed by the finance team this week."
        )
        probe = f"What is the approved budget in dollars for the {topic}?"
    elif fact_type == "decision":
        value = rng.choice([o for o in _DECISION_OPTIONS if o not in used_values])
        statement = (
            f"Decision for the {topic}: use {value} as the primary approach "
            "going forward from this point."
        )
        probe = f"What was the decision on the primary approach for the {topic}?"
    elif fact_type == "constraint":
        value = rng.choice([c for c in _CONSTRAINTS if c not in used_values])
        statement = (
            f"Constraint for the {topic}: {value} at all times, "
            "without exception during this project."
        )
        probe = f"What is the constraint that applies at all times to the {topic}?"
    elif fact_type == "name":
        while True:
            value = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            if value not in used_values:
                break
        statement = (
            f"The accountable owner for the {topic} is {value}, "
            "who signs off on changes before release."
        )
        probe = f"Who is the accountable owner who signs off on the {topic}?"
    else:  # pragma: no cover - guarded by FACT_TYPES at call sites
        raise ValueError(f"unknown fact type {fact_type!r}")
    used_values.add(value)
    return value, statement, probe


def _fact_slots(
    rng: random.Random, num_turns: int, facts_per_bucket: int
) -> list[tuple[int, str]]:
    """Choose distinct body-turn slots, evenly spread within each third."""
    slots: list[tuple[int, str]] = []
    third = num_turns // 3
    bounds = {
        "early": (0, third),
        "middle": (third, 2 * third),
        "late": (2 * third, num_turns),
    }
    for bucket in POSITION_BUCKETS:
        start, end = bounds[bucket]
        span = end - start
        if facts_per_bucket > span:
            raise ValueError(
                f"not enough turns ({num_turns}) for {facts_per_bucket} facts per bucket"
            )
        chosen: set[int] = set()
        for i in range(facts_per_bucket):
            # Evenly spaced anchor plus seeded jitter, kept distinct.
            anchor = start + int((i + 0.5) * span / facts_per_bucket)
            for attempt in range(span):
                candidate = anchor + rng.randrange(-2, 3) if attempt == 0 else start + attempt
                candidate = max(start, min(end - 1, candidate))
                if candidate not in chosen:
                    chosen.add(candidate)
                    break
        slots.extend((slot, bucket) for slot in sorted(chosen))
    return sorted(slots)


def generate_transcript(
    seed: int,
    index: int = 0,
    num_turns: int = 90,
    facts_per_transcript: int = 18,
) -> GeneratedTranscript:
    """Generate one deterministic transcript with planted facts.

    ``num_turns`` counts body turns after the system prompt.
    ``facts_per_transcript`` must be divisible by 3 so early/middle/late
    buckets are balanced.
    """
    if facts_per_transcript % 3 != 0:
        raise ValueError("facts_per_transcript must be divisible by 3")
    if facts_per_transcript > len(TOPICS):
        raise ValueError(f"at most {len(TOPICS)} facts per transcript")
    rng = random.Random(seed * 1_000_003 + index)
    facts_per_bucket = facts_per_transcript // 3
    slots = _fact_slots(rng, num_turns, facts_per_bucket)
    slot_bucket = dict(slots)
    topics = rng.sample(TOPICS, facts_per_transcript)
    # Rotate the fact-type cycle per transcript so types are balanced across
    # positions over a benchmark run, not locked to one bucket.
    type_offset = index % len(FACT_TYPES)
    used_values: set[str] = set()

    messages: list[Message] = [Message(role="system", content=SYSTEM_PROMPT)]
    facts: list[PlantedFact] = []
    fact_counter = 0
    distractor_roles = ("assistant", "user", "tool", "assistant")
    for turn in range(num_turns):
        if turn in slot_bucket:
            fact_type = FACT_TYPES[(fact_counter + type_offset) % len(FACT_TYPES)]
            topic = topics[fact_counter]
            value, statement, probe = _fact_content(rng, fact_type, topic, used_values)
            role = "user" if fact_counter % 2 == 0 else "assistant"
            messages.append(Message(role=role, content=statement))
            facts.append(
                PlantedFact(
                    fact_id=f"t{index}-f{fact_counter}",
                    fact_type=fact_type,
                    value=value,
                    statement=statement,
                    probe_question=probe,
                    topic=topic,
                    position_bucket=slot_bucket[turn],
                    turn_index=len(messages) - 1,
                )
            )
            fact_counter += 1
        else:
            content = _distractor_content(rng)
            role = distractor_roles[turn % len(distractor_roles)]
            messages.append(Message(role=role, content=content))
    return GeneratedTranscript(
        transcript=Transcript(messages),
        facts=tuple(facts),
        seed=seed,
        index=index,
    )


def generate_benchmark(
    seed: int = 42,
    num_transcripts: int = 20,
    num_turns: int = 90,
    facts_per_transcript: int = 18,
) -> list[GeneratedTranscript]:
    """Generate ``num_transcripts`` deterministic transcripts from ``seed``."""
    if num_transcripts <= 0:
        raise ValueError("num_transcripts must be positive")
    return [
        generate_transcript(seed, i, num_turns, facts_per_transcript)
        for i in range(num_transcripts)
    ]
