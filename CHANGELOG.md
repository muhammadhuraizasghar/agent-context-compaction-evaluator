# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions follow semantic versioning.

## [Unreleased]

### Added

- Security policy covering supported versions, private reporting, and the
  data-sharing boundaries around plugged-in summarizers and retained text.
- Runnable example of benchmarking a custom summarizer against the
  truncation baseline (`examples/custom_summarizer_strategy.py`).

### Fixed

- `CharRatioTokenEstimator` now rejects NaN and infinite
  `chars_per_token` values, and `estimate_message_tokens` rejects a
  negative overhead instead of under-counting message cost.

- Troubleshooting guidance for interpreting compaction quality results,
  including why a high retention score can still hide multi-hop failures.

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
