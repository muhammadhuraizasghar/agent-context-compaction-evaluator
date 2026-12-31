"""Accounting tests for the evaluation runner.

Query-blind strategies compact once per transcript and reuse the context
for every probe, while query-aware strategies compact once per probe.
These tests pin that difference down through ``compaction_calls``, and
check that token averages are per probe so the two kinds of strategy stay
comparable in the same table.
"""

import unittest

from agent_context_compaction_evaluator.benchmark import generate_benchmark
from agent_context_compaction_evaluator.metrics import evaluate
from agent_context_compaction_evaluator.strategies import (
    RetrievalMemoryStrategy,
    TruncationStrategy,
)


class CompactionCallAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = generate_benchmark(
            seed=7, num_transcripts=2, num_turns=30, facts_per_transcript=6
        )
        cls.report = evaluate(
            cls.benchmark,
            [TruncationStrategy("tail"), RetrievalMemoryStrategy()],
            budgets=(256,),
            seed=7,
        )
        cls.by_name = {result.strategy: result for result in cls.report.results}

    def test_query_blind_strategy_compacts_once_per_transcript(self):
        result = self.by_name["truncation-tail"]
        self.assertEqual(result.compaction_calls, 2)
        self.assertEqual(result.probes, 2 * 6)

    def test_query_aware_strategy_compacts_once_per_probe(self):
        result = self.by_name["retrieval-memory"]
        self.assertEqual(result.compaction_calls, 2 * 6)
        self.assertEqual(result.probes, 2 * 6)

    def test_token_averages_are_per_probe(self):
        for result in self.report.results:
            self.assertAlmostEqual(
                result.avg_compacted_tokens,
                result.total_compacted_tokens / result.probes,
            )
            self.assertAlmostEqual(
                result.avg_original_tokens,
                result.total_original_tokens / result.probes,
            )
            self.assertLessEqual(result.avg_compacted_tokens, result.budget)

    def test_report_dict_carries_compaction_calls(self):
        rows = {row["strategy"]: row for row in self.report.to_dict()["results"]}
        self.assertEqual(rows["truncation-tail"]["compaction_calls"], 2)
        self.assertEqual(rows["retrieval-memory"]["compaction_calls"], 12)


if __name__ == "__main__":
    unittest.main()
