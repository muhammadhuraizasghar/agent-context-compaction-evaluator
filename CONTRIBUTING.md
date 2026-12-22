# Contributing

Thanks for your interest. This project evaluates context-compaction
strategies for long-horizon LLM agents; contributions that make the
measurement more honest or the strategy set more complete are especially
welcome.

## Development setup

No runtime dependencies — Python 3.11+ is enough:

```bash
git clone https://github.com/muhammadhuraizasghar/agent-context-compaction-evaluator
cd agent-context-compaction-evaluator
PYTHONPATH=src python -m agent_context_compaction_evaluator eval
```

## Running tests

The test suite uses `unittest` style and runs under either runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# or
pip install -e ".[dev]"
python -m pytest
```

## Adding a strategy

1. Implement the `CompactionStrategy` protocol (`name`, `description`,
   `compact(transcript, budget, query=None)`) in
   `src/agent_context_compaction_evaluator/strategies.py`, or wrap a
   summarizer with `SummarizerBackedStrategy`.
2. Uphold the budget invariant: `compacted_tokens <= budget` for every
   budget, including tiny ones. The existing budget-compliance test will
   check this if you add the strategy to `default_strategies()`.
3. Decide honestly whether your strategy is query-blind (compacts before
   future questions are known) or query-aware (retrieves at answer time),
   and document which. If query-aware, add its name to
   `QUERY_AWARE_STRATEGIES` in `metrics.py`.
4. Add tests for its retention behavior, and include before/after benchmark
   numbers (same seed) in the pull request description.

## Benchmark changes

The benchmark is seeded and deterministic. Changes to transcript generation
change every published number, so call that out explicitly in the pull
request and update the results table in the README with a fresh run,
including the exact command used.

## Style

- Typed Python (`from __future__ import annotations`, annotations on public
  APIs), standard library only for the core package.
- No new runtime dependencies without a strong reason; optional integrations
  belong behind the `Summarizer` / `TokenEstimator` protocols.
- Keep claims honest: if a number comes from the synthetic benchmark, say so.
