import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from agent_context_compaction_evaluator.benchmark import (
    FACT_TYPES,
    POSITION_BUCKETS,
    generate_benchmark,
    generate_transcript,
)
from agent_context_compaction_evaluator.cli import main
from agent_context_compaction_evaluator.metrics import (
    evaluate,
    format_markdown,
    format_table,
)
from agent_context_compaction_evaluator.strategies import default_strategies


class BenchmarkGenerationTests(unittest.TestCase):
    def test_same_seed_same_transcript(self):
        first = generate_transcript(seed=42, index=3)
        second = generate_transcript(seed=42, index=3)
        self.assertEqual(first.transcript.text, second.transcript.text)
        self.assertEqual(first.facts, second.facts)

    def test_different_seed_different_transcript(self):
        self.assertNotEqual(
            generate_transcript(seed=1, index=0).transcript.text,
            generate_transcript(seed=2, index=0).transcript.text,
        )

    def test_facts_balanced_across_positions(self):
        generated = generate_transcript(seed=42, index=0)
        counts = {bucket: 0 for bucket in POSITION_BUCKETS}
        for fact in generated.facts:
            counts[fact.position_bucket] += 1
        self.assertEqual(counts, {"early": 6, "middle": 6, "late": 6})

    def test_fact_statements_are_in_transcript_at_recorded_turn(self):
        generated = generate_transcript(seed=42, index=0)
        for fact in generated.facts:
            message = generated.transcript.messages[fact.turn_index]
            self.assertEqual(message.content, fact.statement)
            self.assertIn(fact.value, fact.statement)
            self.assertIn(fact.topic, fact.probe_question)
            self.assertIn(fact.fact_type, FACT_TYPES)

    def test_fact_values_unique_within_transcript(self):
        generated = generate_transcript(seed=42, index=0)
        values = [fact.value for fact in generated.facts]
        self.assertEqual(len(values), len(set(values)))

    def test_invalid_fact_count_rejected(self):
        with self.assertRaises(ValueError):
            generate_transcript(seed=1, facts_per_transcript=17)


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = generate_benchmark(seed=42, num_transcripts=4)
        cls.report = evaluate(
            cls.benchmark, default_strategies(), budgets=(128, 512), seed=42
        )

    def test_every_strategy_and_budget_reported(self):
        self.assertEqual(len(self.report.results), 6 * 2)
        for result in self.report.results:
            self.assertEqual(result.probes, 4 * 18)
            self.assertGreaterEqual(result.success_rate, 0.0)
            self.assertLessEqual(result.success_rate, 1.0)
            self.assertLessEqual(result.avg_compacted_tokens, result.budget)

    def test_breakdowns_sum_to_total_probes(self):
        for result in self.report.results:
            self.assertEqual(
                sum(b.probes for b in result.by_position.values()), result.probes
            )
            self.assertEqual(
                sum(b.probes for b in result.by_fact_type.values()), result.probes
            )
            self.assertEqual(
                sum(b.successes for b in result.by_position.values()),
                result.successes,
            )

    def test_evaluation_is_deterministic_excluding_latency(self):
        again = evaluate(
            self.benchmark, default_strategies(), budgets=(128, 512), seed=42
        )
        def strip_latency(report):
            data = report.to_dict()
            for row in data["results"]:
                row.pop("mean_compaction_latency_ms")
            return data
        self.assertEqual(strip_latency(self.report), strip_latency(again))

    def test_retrieval_beats_tail_truncation_at_small_budget(self):
        by_name = {
            (r.strategy, r.budget): r for r in self.report.results
        }
        self.assertGreater(
            by_name[("retrieval-memory", 128)].success_rate,
            by_name[("truncation-tail", 128)].success_rate,
        )

    def test_head_truncation_loses_late_facts(self):
        head = next(
            r for r in self.report.results
            if r.strategy == "truncation-head" and r.budget == 128
        )
        self.assertEqual(head.by_position["late"].success_rate, 0.0)

    def test_table_and_markdown_render(self):
        table = format_table(self.report)
        self.assertIn("retrieval-memory", table)
        markdown = format_markdown(self.report)
        self.assertIn("| Strategy | Budget |", markdown)
        self.assertIn("Probe success by fact position", markdown)


class EvaluateValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = generate_benchmark(
            seed=1, num_transcripts=1, num_turns=10, facts_per_transcript=3
        )

    def test_empty_strategies_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.benchmark, [], budgets=(128,))

    def test_empty_budgets_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.benchmark, default_strategies(), budgets=())

    def test_non_positive_budget_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.benchmark, default_strategies(), budgets=(128, 0))

    def test_duplicate_budgets_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.benchmark, default_strategies(), budgets=(256, 256))

    def test_cli_rejects_duplicate_budgets(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["eval", "--budgets", "256,256"])


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_strategies_listing(self):
        code, out, _ = self.run_cli(["strategies"])
        self.assertEqual(code, 0)
        self.assertIn("hybrid-summary-retrieval", out)

    def test_eval_json_output_parses(self):
        code, out, _ = self.run_cli(
            ["eval", "--transcripts", "2", "--budgets", "128,256", "--json"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["seed"], 42)
        self.assertEqual(len(data["results"]), 6 * 2)
        self.assertIn("by_position", data["results"][0])

    def test_eval_writes_markdown_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            code, out, _ = self.run_cli(
                ["eval", "--transcripts", "2", "--budgets", "256",
                 "--markdown", str(path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("extractive-summary", out)
            self.assertIn("# Context-compaction evaluation report",
                          path.read_text(encoding="utf-8"))

    def test_demo_shows_every_strategy(self):
        code, out, _ = self.run_cli(["demo", "--budget", "256"])
        self.assertEqual(code, 0)
        for strategy in default_strategies():
            self.assertIn(strategy.name, out)
        self.assertIn("planted facts", out)


if __name__ == "__main__":
    unittest.main()
