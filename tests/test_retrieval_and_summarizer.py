import unittest

from agent_context_compaction_evaluator.answering import (
    answer_is_correct,
    extract_answer,
    value_is_retained,
)
from agent_context_compaction_evaluator.models import Message, Transcript
from agent_context_compaction_evaluator.retrieval import TfidfIndex
from agent_context_compaction_evaluator.summarizer import (
    ExtractiveSummarizer,
    score_sentences,
)
from agent_context_compaction_evaluator.text import split_sentences
from agent_context_compaction_evaluator.tokens import estimate_tokens


def messages(*contents: str) -> list[Message]:
    transcript = Transcript(
        [Message(role="assistant", content=c) for c in contents]
    )
    return list(transcript.messages)


class TfidfTests(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex(
            messages(
                "The payment gateway migration uses a new checkout flow.",
                "The warehouse routing engine assigns drivers to routes.",
                "Payment gateway logs show checkout latency improving.",
                "The cafeteria menu changes every Friday afternoon.",
            )
        )

    def test_most_relevant_message_ranks_first(self):
        hits = self.index.search("payment gateway migration checkout")
        self.assertEqual(hits[0].message.index, 0)
        self.assertGreater(hits[0].score, hits[1].score)

    def test_no_overlap_returns_no_hits(self):
        self.assertEqual(self.index.search("zebra xylophone"), [])

    def test_top_k_limits_results(self):
        hits = self.index.search("payment gateway checkout", top_k=1)
        self.assertEqual(len(hits), 1)

    def test_negative_top_k_is_rejected(self):
        with self.assertRaises(ValueError):
            self.index.search("payment gateway checkout", top_k=-1)
        self.assertEqual(
            self.index.search("payment gateway checkout", top_k=0), []
        )

    def test_identifier_is_searchable_as_a_unit(self):
        index = TfidfIndex(
            messages(
                "The tracking identifier is TXN-48291 for reconciliation.",
                "Another identifier TXN-11111 belongs to a different task.",
            )
        )
        hits = index.search("TXN-48291")
        self.assertEqual(hits[0].message.index, 0)

    def test_ranking_is_deterministic(self):
        first = [h.message.index for h in self.index.search("payment checkout")]
        second = [h.message.index for h in self.index.search("payment checkout")]
        self.assertEqual(first, second)


class SplitSentencesTests(unittest.TestCase):
    def test_decimal_values_are_not_split(self):
        self.assertEqual(
            split_sentences("The threshold is 3.14 units. It held."),
            ["The threshold is 3.14 units.", "It held."],
        )

    def test_version_strings_stay_intact(self):
        self.assertEqual(
            split_sentences("Version 1.2.3 shipped today."),
            ["Version 1.2.3 shipped today."],
        )

    def test_leading_minus_sign_is_preserved_but_bullets_are_stripped(self):
        self.assertEqual(
            split_sentences("-5 degrees was recorded.\n- bullet point here."),
            ["-5 degrees was recorded.", "bullet point here."],
        )


    def test_abbreviations_do_not_split_sentences(self):
        self.assertEqual(
            split_sentences("Dr. Smith approved it, e.g. the budget. Ms. Lee agreed."),
            ["Dr. Smith approved it, e.g. the budget.", "Ms. Lee agreed."],
        )
        self.assertEqual(
            split_sentences("The U.S. rollout finished. It worked."),
            ["The U.S. rollout finished.", "It worked."],
        )


class SummarizerTests(unittest.TestCase):
    def test_summary_respects_token_budget(self):
        msgs = messages(
            *[
                f"Sentence number {i} discusses routine module checks and logs."
                for i in range(40)
            ]
        )
        summary = ExtractiveSummarizer().summarize(msgs, 80)
        self.assertLessEqual(estimate_tokens(summary), 80)

    def test_summary_is_deterministic(self):
        msgs = messages(
            "Decision for the cache design: use Redis as the primary approach.",
            "Routine log check completed with nothing unusual to report.",
            "The approved budget for the cache design is 25000 dollars.",
        )
        summarizer = ExtractiveSummarizer()
        self.assertEqual(
            summarizer.summarize(msgs, 120), summarizer.summarize(msgs, 120)
        )

    def test_decision_sentence_outscores_chatter(self):
        msgs = messages(
            "Routine log check completed with nothing unusual to report today.",
            "Decision for the cache design: use Redis as the primary approach.",
        )
        scored = {s.text: s.score for s in score_sentences(msgs)}
        decision = next(t for t in scored if t.startswith("Decision"))
        chatter = next(t for t in scored if t.startswith("Routine"))
        self.assertGreater(scored[decision], scored[chatter])

    def test_empty_input_gives_empty_summary(self):
        self.assertEqual(ExtractiveSummarizer().summarize([], 100), "")


class AnsweringTests(unittest.TestCase):
    CONTEXT = (
        "Summary of earlier context:\n"
        "- For the payment gateway migration, the tracking identifier is TXN-48291.\n"
        "- The approved budget for the search indexing pipeline is 31000 dollars."
    )

    def test_extracts_identifier(self):
        answer = extract_answer(
            self.CONTEXT,
            "What is the tracking identifier for the payment gateway migration?",
            "id",
        )
        self.assertEqual(answer, "TXN-48291")
        self.assertTrue(answer_is_correct(answer, "TXN-48291"))

    def test_extracts_number(self):
        answer = extract_answer(
            self.CONTEXT,
            "What is the approved budget in dollars for the search indexing pipeline?",
            "number",
        )
        self.assertEqual(answer, "31000")

    def test_unrelated_question_gets_no_answer(self):
        self.assertIsNone(
            extract_answer(self.CONTEXT, "Who won the football match?", "name")
        )

    def test_retention_is_case_insensitive_substring(self):
        self.assertTrue(value_is_retained(self.CONTEXT, "txn-48291"))
        self.assertFalse(value_is_retained(self.CONTEXT, "TXN-00000"))

    def test_value_matching_respects_boundaries(self):
        # A shorter expected value must not match inside a longer number
        # or identifier, which previously inflated success and retention.
        self.assertFalse(answer_is_correct("total 420 items", "42"))
        self.assertTrue(answer_is_correct("total 42 items", "42"))
        self.assertFalse(value_is_retained("id TXN-48291 closed", "TXN-4829"))
        self.assertFalse(value_is_retained("id TXN-48291 closed", "48291"))
        self.assertTrue(value_is_retained("budget is $31,000 today", "$31,000"))


if __name__ == "__main__":
    unittest.main()


class TopKValidationTests(unittest.TestCase):
    def test_float_and_boolean_top_k_rejected(self):
        index = TfidfIndex(messages("alpha beta gamma", "alpha delta"))
        with self.assertRaises(ValueError):
            index.search("alpha", top_k=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            index.search("alpha", top_k=True)


class NegativeNumberExtractionTests(unittest.TestCase):
    def test_negative_value_keeps_its_sign(self):
        answer = extract_answer(
            "The account balance change was -4200 dollars this quarter.",
            "What was the account balance change in dollars?",
            "number",
        )
        self.assertEqual(answer, "-4200")

    def test_identifier_hyphen_is_not_a_sign(self):
        answer = extract_answer(
            "The tracking identifier TXN-48291 was issued for the shipment today.",
            "What tracking identifier was issued for the shipment?",
            "number",
        )
        self.assertEqual(answer, "48291")


class InitialsSentenceSplitTests(unittest.TestCase):
    def test_capital_initials_stay_in_sentence(self):
        self.assertEqual(
            split_sentences("J. R. R. Tolkien wrote it. Next sentence here."),
            ["J. R. R. Tolkien wrote it.", "Next sentence here."],
        )
