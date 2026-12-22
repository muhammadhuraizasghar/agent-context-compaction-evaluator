"""Evaluate context-compaction strategies for long-horizon LLM agents.

Strategies (truncation, extractive summarization, TF-IDF retrieval memory,
and a hybrid) are compared on a reproducible synthetic benchmark: seeded
long-horizon transcripts with planted key facts, probed after compaction
under several token budgets. See the README for results and limitations.
"""

from .answering import extract_answer
from .benchmark import (
    GeneratedTranscript,
    PlantedFact,
    generate_benchmark,
    generate_transcript,
)
from .metrics import EvaluationReport, StrategyResult, evaluate
from .models import CompactedContext, Message, Transcript
from .retrieval import TfidfIndex
from .strategies import (
    CompactionStrategy,
    ExtractiveSummaryStrategy,
    HybridSummaryRetrievalStrategy,
    RetrievalMemoryStrategy,
    SummarizerBackedStrategy,
    TruncationStrategy,
    default_strategies,
)
from .summarizer import ExtractiveSummarizer, Summarizer
from .tokens import estimate_tokens

__version__ = "0.1.0"

__all__ = [
    "CompactedContext",
    "CompactionStrategy",
    "EvaluationReport",
    "ExtractiveSummarizer",
    "ExtractiveSummaryStrategy",
    "GeneratedTranscript",
    "HybridSummaryRetrievalStrategy",
    "Message",
    "PlantedFact",
    "RetrievalMemoryStrategy",
    "StrategyResult",
    "Summarizer",
    "SummarizerBackedStrategy",
    "TfidfIndex",
    "Transcript",
    "TruncationStrategy",
    "__version__",
    "default_strategies",
    "estimate_tokens",
    "evaluate",
    "extract_answer",
    "generate_benchmark",
    "generate_transcript",
]
