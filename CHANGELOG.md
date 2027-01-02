# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions follow semantic versioning.

## [Unreleased]

### Added

- Security policy covering supported versions, private reporting, and the
  data-sharing boundaries around plugged-in summarizers and retained text.
- Runnable example of benchmarking a custom summarizer against the
  truncation baseline (`examples/custom_summarizer_strategy.py`).
- Budget-sweep example printing probe success per strategy across budgets
  (`examples/budget_sweep_report.py`).
- Metrics accounting tests pinning compaction-call counts for query-blind
  versus query-aware strategies and per-probe token averages.
- "Interpreting a run" guidance in the README, covering budget validation,
  retention versus probe success, and compaction-call accounting.
- Custom token estimator example (`examples/custom_token_estimator.py`)
  showing a word-ratio estimator plugged into every default strategy.

### Fixed

- Probe success and fact retention now match expected values on value
  boundaries instead of raw substrings, so `42` no longer matches inside
  `420` and a shorter identifier no longer matches inside a longer one.
- `TfidfIndex.search` rejects a negative `top_k` instead of silently
  slicing hits from the end of the ranking.
- Sentence splitting keeps common abbreviations (`Dr.`, `e.g.`, `U.S.`)
  inside their sentence instead of emitting fragments.
- `CharRatioTokenEstimator` now rejects NaN and infinite
  `chars_per_token` values, and `estimate_message_tokens` rejects a
  negative overhead instead of under-counting message cost.
- Sentence splitting no longer breaks decimal values (`3.14`) or version
  strings (`1.2.3`) into fragments, and a leading minus sign on a number
  is preserved instead of being stripped as a bullet marker.
- `evaluate` now rejects an empty strategy list, an empty budget list,
  non-positive budgets, and duplicate budgets, instead of returning an
  empty report that crashed the Markdown formatter or duplicate result
  rows. The CLI rejects duplicate `--budgets` values the same way.
- `Message` now rejects non-string content and boolean indices at
  construction, and `Transcript` rejects non-`Message` items with a clear
  error instead of an `AttributeError` from iterating a string.
- Token helpers now reject boolean or fractional counts:
  `CharRatioTokenEstimator(True)`, a fractional message overhead, and a
  fractional truncation budget previously produced float token totals.
- `TfidfIndex.search` now rejects float and boolean `top_k` values, which
  previously crashed the slice or silently meant `top_k=1`.
- Number extraction now keeps the sign of a negative value, so a balance
  change of -4200 no longer extracts as 4200, while the hyphen inside an
  identifier such as `TXN-48291` is still not read as a sign.
- Sentence splitting now keeps single capital initials (`J. R. R. Tolkien`)
  inside their sentence instead of emitting one-letter fragments.

## [0.1.0] - 2026-12-22

### Added

- Reproducible synthetic benchmark for long-horizon agent context compaction,
  with seeded transcripts and single-fact retention probes.
- Truncation, extractive summary, retrieval-memory, and hybrid strategies
  behind one interface, so a real LLM summarizer can be plugged in later.
- Probe-success, token, and latency reporting per strategy, with the
  known-query lexical ceiling labelled as such in the README.
- Command-line interface, design notes in `docs/design.md`, and a 57-test
  suite that runs with no third-party dependencies.
- PolyForm Noncommercial License 1.0.0 with its Required Notice.
