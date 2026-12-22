import unittest

from agent_context_compaction_evaluator.benchmark import generate_transcript
from agent_context_compaction_evaluator.models import Message, Transcript
from agent_context_compaction_evaluator.strategies import (
    ExtractiveSummaryStrategy,
    HybridSummaryRetrievalStrategy,
    RetrievalMemoryStrategy,
    SummarizerBackedStrategy,
    TruncationStrategy,
    default_strategies,
)


def make_transcript(turns: int = 40) -> Transcript:
    messages = [Message(role="system", content="You are a helpful agent.")]
    for i in range(turns):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append(
            Message(
                role=role,
                content=f"Turn {i}: routine status discussion about module {i} "
                "and the general progress of the ongoing work items.",
            )
        )
    return Transcript(messages)


class BudgetComplianceTests(unittest.TestCase):
    def test_every_strategy_respects_every_budget(self):
        generated = generate_transcript(seed=7, index=0)
        query = generated.facts[0].probe_question
        for strategy in default_strategies():
            for budget in (0, 8, 32, 64, 128, 256, 512, 4096):
                with self.subTest(strategy=strategy.name, budget=budget):
                    context = strategy.compact(
                        generated.transcript, budget, query=query
                    )
                    self.assertTrue(context.within_budget)
                    self.assertLessEqual(context.compacted_tokens, budget)

    def test_single_oversized_message_is_truncated_not_dropped(self):
        transcript = Transcript(
            [
                Message(role="system", content="sys"),
                Message(role="user", content="important detail " * 200),
            ]
        )
        context = TruncationStrategy("tail").compact(transcript, 64)
        self.assertTrue(context.within_budget)
        self.assertIn("important detail", context.content_text)

    def test_system_prompt_is_preserved(self):
        transcript = make_transcript()
        for strategy in default_strategies():
            with self.subTest(strategy=strategy.name):
                context = strategy.compact(transcript, 256, query="module 3")
                self.assertIn("helpful agent", context.content_text)


class TruncationTests(unittest.TestCase):
    def test_head_keeps_early_turns_and_drops_late(self):
        context = TruncationStrategy("head").compact(make_transcript(), 160)
        self.assertIn("Turn 0:", context.content_text)
        self.assertNotIn("Turn 39:", context.content_text)

    def test_tail_keeps_late_turns_and_drops_early(self):
        context = TruncationStrategy("tail").compact(make_transcript(), 160)
        self.assertIn("Turn 39:", context.content_text)
        self.assertNotIn("Turn 0:", context.content_text)

    def test_head_tail_drops_the_middle(self):
        context = TruncationStrategy("head_tail").compact(make_transcript(), 256)
        self.assertIn("Turn 0:", context.content_text)
        self.assertIn("Turn 39:", context.content_text)
        self.assertNotIn("Turn 20:", context.content_text)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            TruncationStrategy("middle-out")


class SummaryAndRetrievalTests(unittest.TestCase):
    def test_extractive_summary_retains_identifier_fact(self):
        messages = [Message(role="system", content="You are a helpful agent.")]
        for i in range(30):
            messages.append(
                Message(
                    role="assistant",
                    content=f"Routine check of module {i} completed with "
                    "nothing unusual to report from the logs.",
                )
            )
        messages.insert(
            10,
            Message(
                role="user",
                content="For the payment gateway migration, the tracking "
                "identifier is TXN-48291. Keep it noted.",
            ),
        )
        context = ExtractiveSummaryStrategy().compact(Transcript(messages), 192)
        self.assertIn("TXN-48291", context.content_text)

    def test_retrieval_finds_relevant_early_turn(self):
        generated = generate_transcript(seed=11, index=0)
        early_fact = next(
            f for f in generated.facts if f.position_bucket == "early"
        )
        context = RetrievalMemoryStrategy().compact(
            generated.transcript, 192, query=early_fact.probe_question
        )
        self.assertIn(early_fact.value, context.content_text)

    def test_retrieval_without_query_falls_back_to_last_user_turn(self):
        context = RetrievalMemoryStrategy().compact(make_transcript(), 192)
        self.assertTrue(context.within_budget)
        self.assertGreater(len(context.messages), 1)

    def test_retrieval_with_unrelated_query_still_returns_context(self):
        context = RetrievalMemoryStrategy().compact(
            make_transcript(), 192, query="zebra xylophone quasar"
        )
        self.assertTrue(context.within_budget)
        self.assertTrue(context.metadata["fallback_recency"])

    def test_hybrid_contains_retrieved_fact_and_summary(self):
        generated = generate_transcript(seed=13, index=0)
        fact = generated.facts[5]
        context = HybridSummaryRetrievalStrategy().compact(
            generated.transcript, 384, query=fact.probe_question
        )
        self.assertTrue(context.within_budget)
        self.assertIn(fact.value, context.content_text)
        self.assertIn("Summary of earlier context", context.content_text)

    def test_invalid_summary_fraction_rejected(self):
        with self.assertRaises(ValueError):
            HybridSummaryRetrievalStrategy(summary_fraction=1.0)


class FakeSummarizer:
    """Deterministic stand-in for an LLM summarizer (no API key needed)."""

    name = "fake"

    def __init__(self, output: str) -> None:
        self.output = output

    def summarize(self, messages, max_tokens):  # noqa: ANN001, ANN202
        return self.output


class SummarizerAdapterTests(unittest.TestCase):
    def test_fake_summarizer_output_is_used(self):
        strategy = SummarizerBackedStrategy(
            FakeSummarizer("Summary: the identifier is TXN-48291.")
        )
        context = strategy.compact(make_transcript(), 256)
        self.assertIn("TXN-48291", context.content_text)
        self.assertEqual(strategy.name, "summarizer-fake")

    def test_over_budget_summarizer_output_is_truncated(self):
        strategy = SummarizerBackedStrategy(FakeSummarizer("word " * 5000))
        context = strategy.compact(make_transcript(), 128)
        self.assertTrue(context.within_budget)
        self.assertTrue(context.metadata["truncated"])


if __name__ == "__main__":
    unittest.main()
