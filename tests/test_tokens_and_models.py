import math
import unittest

from agent_context_compaction_evaluator.models import (
    CompactedContext,
    Message,
    Transcript,
)
from agent_context_compaction_evaluator.tokens import (
    MESSAGE_OVERHEAD_TOKENS,
    CharRatioTokenEstimator,
    estimate_message_tokens,
    estimate_tokens,
    truncate_text_to_tokens,
)


class TokenEstimatorTests(unittest.TestCase):
    def test_empty_text_is_zero_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)

    def test_approximation_is_chars_over_four(self):
        self.assertEqual(estimate_tokens("a" * 40), 10)
        self.assertEqual(estimate_tokens("a" * 41), 11)

    def test_estimator_is_monotonic(self):
        counts = [estimate_tokens("word " * n) for n in range(1, 30)]
        self.assertEqual(counts, sorted(counts))

    def test_message_tokens_include_overhead(self):
        self.assertEqual(
            estimate_message_tokens("a" * 40), 10 + MESSAGE_OVERHEAD_TOKENS
        )

    def test_invalid_chars_per_token_rejected(self):
        with self.assertRaises(ValueError):
            CharRatioTokenEstimator(chars_per_token=0)

    def test_non_finite_chars_per_token_rejected(self):
        for value in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                CharRatioTokenEstimator(chars_per_token=value)

    def test_negative_message_overhead_rejected(self):
        with self.assertRaises(ValueError):
            estimate_message_tokens("hello", overhead=-1)

    def test_truncate_fits_budget_and_marks_cut(self):
        text = "This is a fairly long sentence that will not fit in ten tokens."
        truncated = truncate_text_to_tokens(text, 10)
        self.assertLessEqual(estimate_tokens(truncated), 10)
        self.assertTrue(truncated.endswith("…"))

    def test_truncate_is_noop_when_text_fits(self):
        self.assertEqual(truncate_text_to_tokens("short", 100), "short")

    def test_truncate_to_zero_budget_is_empty(self):
        self.assertEqual(truncate_text_to_tokens("anything", 0), "")


class ModelTests(unittest.TestCase):
    def test_invalid_role_rejected(self):
        with self.assertRaises(ValueError):
            Message(role="narrator", content="hello")

    def test_transcript_reindexes_messages(self):
        transcript = Transcript(
            [
                Message(role="system", content="sys", index=99),
                Message(role="user", content="hi", index=99),
            ]
        )
        self.assertEqual([m.index for m in transcript.messages], [0, 1])

    def test_transcript_token_cost_sums_messages(self):
        transcript = Transcript(
            [
                Message(role="system", content="a" * 40),
                Message(role="user", content="b" * 80),
            ]
        )
        expected = sum(m.token_cost() for m in transcript.messages)
        self.assertEqual(transcript.token_cost(), expected)
        self.assertEqual(len(transcript.system_messages), 1)

    def test_last_user_message(self):
        transcript = Transcript(
            [
                Message(role="user", content="first"),
                Message(role="assistant", content="reply"),
                Message(role="user", content="second"),
            ]
        )
        self.assertEqual(transcript.last_user_message().content, "second")

    def test_compression_ratio_and_budget_flag(self):
        context = CompactedContext(
            strategy="x",
            messages=(),
            budget=100,
            original_tokens=1000,
            compacted_tokens=250,
        )
        self.assertEqual(context.compression_ratio, 4.0)
        self.assertFalse(context.within_budget)


if __name__ == "__main__":
    unittest.main()


class MessageValidationTests(unittest.TestCase):
    def test_non_string_content_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            Message(role="user", content=123)  # type: ignore[arg-type]

    def test_boolean_index_rejected(self):
        with self.assertRaises(ValueError):
            Message(role="user", content="hi", index=True)

    def test_transcript_rejects_non_message_items(self):
        with self.assertRaises(ValueError):
            Transcript("hello")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Transcript([{"role": "user", "content": "hi"}])  # type: ignore[list-item]


class TokenArgumentValidationTests(unittest.TestCase):
    def test_boolean_chars_per_token_rejected(self):
        with self.assertRaises(ValueError):
            CharRatioTokenEstimator(True)  # type: ignore[arg-type]

    def test_fractional_overhead_rejected(self):
        with self.assertRaises(ValueError):
            estimate_message_tokens("hi", overhead=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            estimate_message_tokens("hi", overhead=True)

    def test_fractional_truncate_budget_rejected(self):
        with self.assertRaises(ValueError):
            truncate_text_to_tokens("hello world", 2.5)  # type: ignore[arg-type]
