# Agent Context Compaction Evaluator

Evaluate context-compaction strategies for long-horizon LLM agents on a
reproducible synthetic benchmark: seeded agent transcripts with planted key
facts (identifiers, numbers, decisions, constraints, owner names), compacted
under several token budgets, then probed with questions that can only be
answered if each fact survived compaction.

Standard library only — no runtime dependencies, no API key, Python 3.11+.

## The problem

A long-running agent loop accumulates context: system prompt, user turns,
tool output, intermediate reasoning. The context window is finite and every
token in it is paid for on every step, so sooner or later something has to
give. The usual options are:

- **Truncate** — keep the most recent turns (a sliding window) and silently
  forget everything earlier, including the identifier, budget, or constraint
  the user stated at the start.
- **Summarize** — compress older turns into a summary, and hope the
  summarizer keeps the load-bearing details instead of the fluent ones.
- **Retrieve** — store every turn externally and pull back only what is
  relevant to the current question, risking retrieval misses instead of
  information destruction.
- **Hybrid** — a rolling summary for general state plus retrieval for exact
  details.

These choices are usually made by gut feeling. This project measures them:
same transcripts, same budgets, same probe questions, broken down by fact
type and by where in the transcript the fact appeared (early / middle / late),
so effects like "lost in the middle" are visible in numbers rather than
anecdotes.

## Strategies evaluated

| Strategy | Query-aware? | How it works |
|---|---|---|
| `truncation-head` | No | System prompt + earliest turns that fit |
| `truncation-tail` | No | Sliding window: system prompt + most recent turns |
| `truncation-head-tail` | No | Half the budget to the start, half to the end; middle dropped |
| `extractive-summary` | No | Deterministic salience-scored sentence selection (IDs, numbers, names, decision/constraint language, rare terms) |
| `retrieval-memory` | Yes | TF-IDF index over all turns; top turns for the current query |
| `hybrid-summary-retrieval` | Yes | Half the budget to retrieved turns, half to an extractive summary of the rest |

"Query-aware" matters: truncation and summarization compact *before* future
questions are known, so they are evaluated blind, once per transcript.
Retrieval architectures query their store at answer time, so they receive
the probe question — that is how they actually behave in an agent loop, and
it is a real architectural advantage, not a benchmark trick. It also means
retrieval numbers here are a ceiling under favourable conditions (see
Limitations).

A real LLM summarizer can be plugged in behind the `Summarizer` protocol and
benchmarked against these baselines on equal footing; see
[`docs/design.md`](docs/design.md).

## Architecture

```
                        ┌──────────────────────────────┐
   seed ───────────────►│ benchmark.py                 │
                        │ seeded transcripts + planted │
                        │ facts + probe questions      │
                        └──────────────┬───────────────┘
                                       │ Transcript, PlantedFact[]
                                       ▼
                        ┌──────────────────────────────┐
                        │ metrics.py  evaluate()       │
                        │ for each strategy × budget:  │
                        │ compact, probe, aggregate    │
                        └──────┬───────────────┬───────┘
                               │               │
              compact(transcript, budget, query?)   extract_answer()
                               │               │
                               ▼               ▼
                 ┌───────────────────┐  ┌──────────────────┐
                 │ strategies.py     │  │ answering.py     │
                 │ truncation        │  │ deterministic    │
                 │ extractive summary│  │ extraction (no   │
                 │ TF-IDF retrieval  │  │ LLM in the loop) │
                 │ hybrid            │  └──────────────────┘
                 │ summarizer-backed │
                 └─────────┬─────────┘
                           │ uses
              ┌────────────┼─────────────────┐
              ▼            ▼                 ▼
         tokens.py    summarizer.py     retrieval.py
         budget +     salience scoring  TF-IDF index
         estimator    Summarizer proto. (stdlib only)
```

Every strategy guarantees `compacted_tokens <= budget`, including when a
single message is larger than the whole budget (it is truncated, not allowed
to overflow). Token counts use a documented approximation
(`ceil(chars / 4)` plus per-message overhead; see `tokens.py`) because the
core ships no model tokenizer.

## Quickstart

```bash
git clone https://github.com/muhammadhuraizasghar/agent-context-compaction-evaluator
cd agent-context-compaction-evaluator

# No install needed (standard library only):
PYTHONPATH=src python -m agent_context_compaction_evaluator eval
PYTHONPATH=src python -m agent_context_compaction_evaluator demo --budget 256
PYTHONPATH=src python -m agent_context_compaction_evaluator strategies

# Or install it:
pip install .
agent-context-compaction-evaluator eval --json
agent-context-compaction-evaluator eval --markdown report.md
```

Useful `eval` options: `--seed`, `--transcripts`, `--turns`, `--facts`,
`--budgets 128,256,512`, `--json`, `--json-file PATH`, `--markdown PATH`.

Library use:

```python
from agent_context_compaction_evaluator import (
    Message, Transcript, RetrievalMemoryStrategy, generate_benchmark,
    default_strategies, evaluate,
)

transcript = Transcript([
    Message(role="system", content="You are an engineering agent."),
    Message(role="user", content="The tracking identifier is TXN-48291."),
    # ... many more turns ...
])
context = RetrievalMemoryStrategy().compact(
    transcript, budget=256, query="What is the tracking identifier?"
)
assert context.within_budget
print(context.text)

report = evaluate(generate_benchmark(seed=42), default_strategies(),
                  budgets=(128, 256, 512), seed=42)
```

## Results

Real run, reproducible with exactly this command (Python 3.12, this repo at
v0.1.0). Latency is wall-clock per compaction call on the machine that ran it
and is indicative only; every other number is a deterministic function of
the seed.

```bash
PYTHONPATH=src python -m agent_context_compaction_evaluator eval \
    --seed 42 --transcripts 20 --turns 90 --facts 18 --budgets 128,256,512
```

Setup: 20 transcripts × 91 messages (system prompt + 90 body turns),
averaging ~3,018 estimated tokens each, with 18 planted facts per transcript
(6 early / 6 middle / 6 late) — 360 probes per strategy/budget row.

| Strategy | Budget | Probe success | Fact retention | Avg compacted tokens | Compression | Mean compaction latency |
|---|---:|---:|---:|---:|---:|---:|
| truncation-head | 128 | 1.1% (4/360) | 1.1% | 123 | 24.6x | 0.07 ms |
| truncation-head | 256 | 6.7% (24/360) | 6.7% | 252 | 12.0x | 0.06 ms |
| truncation-head | 512 | 15.0% (54/360) | 15.0% | 498 | 6.1x | 0.09 ms |
| truncation-tail | 128 | 1.9% (7/360) | 1.9% | 121 | 24.9x | 0.08 ms |
| truncation-tail | 256 | 7.2% (26/360) | 7.2% | 253 | 11.9x | 0.06 ms |
| truncation-tail | 512 | 14.4% (52/360) | 14.4% | 502 | 6.0x | 0.08 ms |
| truncation-head-tail | 128 | 2.2% (8/360) | 2.2% | 122 | 24.8x | 0.09 ms |
| truncation-head-tail | 256 | 5.6% (20/360) | 5.6% | 252 | 12.0x | 0.08 ms |
| truncation-head-tail | 512 | 14.4% (52/360) | 14.4% | 500 | 6.0x | 0.10 ms |
| extractive-summary | 128 | 14.4% (52/360) | 14.4% | 123 | 24.5x | 3.20 ms |
| extractive-summary | 256 | 32.8% (118/360) | 32.8% | 249 | 12.1x | 3.22 ms |
| extractive-summary | 512 | 75.6% (272/360) | 75.6% | 500 | 6.0x | 3.18 ms |
| retrieval-memory | 128 | 100.0% (360/360) | 100.0% | 120 | 25.2x | 1.33 ms |
| retrieval-memory | 256 | 100.0% (360/360) | 100.0% | 219 | 13.8x | 1.42 ms |
| retrieval-memory | 512 | 100.0% (360/360) | 100.0% | 277 | 10.9x | 1.28 ms |
| hybrid-summary-retrieval | 128 | 100.0% (360/360) | 100.0% | 119 | 25.3x | 4.62 ms |
| hybrid-summary-retrieval | 256 | 100.0% (360/360) | 100.0% | 251 | 12.0x | 4.54 ms |
| hybrid-summary-retrieval | 512 | 100.0% (360/360) | 100.0% | 502 | 6.0x | 4.38 ms |

Probe success by fact position at budget 512:

| Strategy | Early | Middle | Late |
|---|---:|---:|---:|
| truncation-head | 45.0% | 0.0% | 0.0% |
| truncation-tail | 0.0% | 0.0% | 43.3% |
| truncation-head-tail | 20.8% | 0.0% | 22.5% |
| extractive-summary | 74.2% | 75.8% | 76.7% |
| retrieval-memory | 100.0% | 100.0% | 100.0% |
| hybrid-summary-retrieval | 100.0% | 100.0% | 100.0% |

### What the numbers say

- **Truncation forgets by position, completely.** At ~6x compression every
  truncation variant answers only ~15% of probes, and the position breakdown
  shows why: head keeps early facts and nothing else, tail (the sliding
  window most frameworks default to) keeps late facts and nothing else, and
  head+tail scores **0.0% on middle facts at every budget** — lost-in-the-
  middle as a direct consequence of the strategy, not the model.
- **Extractive summarization is position-flat but type-skewed.** It reaches
  75.6% at budget 512 with no early/middle/late gap, but at budget 128 it
  retains 61.1% of identifiers and **0.0% of decisions and constraints**:
  salience heuristics favour machine-looking tokens (IDs, numbers, build
  tags in tool output) over plainly-worded decisions. That bias is exactly
  the kind of failure a summary-based agent would silently inherit.
- **Retrieval hits the ceiling here — read that carefully.** 100% at every
  budget is what happens when the query is known at answer time *and* the
  probe shares vocabulary with the fact statement, so TF-IDF lexical match
  is nearly exact. It demonstrates the architectural advantage of not
  destroying information, not a real-world accuracy claim. Note also that
  retrieval only spends 277 of its 512-token budget (it returns only
  positively-similar turns), while the hybrid fills the budget with summary
  text — insurance for questions retrieval would miss, at extra token and
  latency cost, with no measured benefit on this benchmark.
- **Success equals retention in this run.** Whenever a fact value survived
  compaction, the deterministic extractor also found it. The two metrics
  diverge when surviving facts are shadowed by more question-similar
  near-miss context; this benchmark's near-miss distractors were not
  confusable enough to cause that, which is itself a limitation below.

## How the benchmark works

1. **Generate** (`benchmark.py`): seeded transcripts of routine agent work
   (user/assistant/tool turns), with 18 planted facts per transcript tied to
   unique topic phrases, plus near-miss distractors — topic mentions without
   the fact, and tool output carrying build numbers/tags that compete for
   salience and retrieval rank.
2. **Compact** (`strategies.py`): each strategy compresses the transcript to
   each budget. Query-blind strategies compact once per transcript;
   query-aware ones compact per probe.
3. **Probe** (`answering.py`): a deterministic extractor ranks sentences in
   the compacted context by overlap with the probe question and extracts a
   typed answer. No LLM answers the probes, so the measurement is about
   *retention*, not about which model reads best.
4. **Aggregate** (`metrics.py`): probe success, fact retention, compacted
   tokens, compression ratio, compaction latency, and breakdowns by fact
   type and position. Output as a table, JSON, or a Markdown report.

## Design decisions

- **Deterministic everything.** Seeded generation, deterministic strategies,
  deterministic extraction. Same seed → same numbers (except latency), so
  regressions are detectable in CI and results are reproducible by anyone.
- **Standard library only.** TF-IDF, salience scoring, and token estimation
  are implemented directly. The benchmark runs anywhere with no API key,
  which matters more for an evaluator than squeezing out retrieval quality.
- **Budget as a hard invariant.** Every strategy, including the adapter for
  external summarizers, guarantees `compacted_tokens <= budget`. An
  over-budget LLM summary is truncated rather than trusted.
- **Honest asymmetry.** Query-aware and query-blind strategies are evaluated
  the way they behave in real agent loops, and the difference is documented
  wherever numbers are presented.
- **Pluggable seams.** `Summarizer` (swap in a real LLM), `TokenEstimator`
  (swap in a real tokenizer), and `CompactionStrategy` (add a strategy) are
  protocols, so the baselines here are a floor to beat, not a closed set.

## Interpreting a run

- Budgets must be positive and distinct. `evaluate` and the CLI reject an
  empty strategy list, an empty budget list, and duplicate budgets, so a
  repeated budget cannot appear as two independent rows in a report.
  The same fail-fast rule applies to the inputs around a run: message
  content must be a string, token counts and `top_k` must be whole numbers
  rather than booleans or fractions, and a negative fact value keeps its
  sign when the extractor reads it back.
- Compare strategies at the same budget first. A larger budget buys every
  strategy more room; the interesting question is which strategy keeps
  probe success highest when the budget is tight.
- Retention and probe success measure different things. High retention
  with low success means fact values survive compaction but the extractor
  is distracted by near-miss sentences, which is a context-ordering
  problem rather than a storage problem.
- Query-aware strategies (retrieval, hybrid) compact once per probe;
  query-blind ones compact once per transcript. The `compaction_calls`
  field in JSON output makes that cost difference explicit, and token
  averages are reported per probe so both kinds stay comparable.
- Decimal values and version strings are preserved by sentence splitting,
  so a fact such as a `3.14` threshold is probed as one value instead of
  two fragments.
- Expected values are matched on value boundaries, not as raw substrings,
  so an expected `42` does not count as retained inside `420`, and a
  shorter identifier does not match inside a longer one.
- Token counts follow the estimator you pass in. The default approximates
  BPE tokenizers at four characters per token; hold the estimator constant
  inside one comparison, since the same nominal budget buys a different
  amount of text under a different estimator
  (`examples/custom_token_estimator.py`).

## Limitations

- **Synthetic transcripts.** Facts are stated once, in a single clean
  sentence, tied to a unique topic phrase. Real transcripts restate, correct,
  and contradict facts, bury them in code and tool output, and refer to them
  anaphorically ("that identifier from earlier"). Absolute percentages will
  not transfer; relative strategy behaviour is the point.
- **Lexical retrieval is favoured.** Probes share vocabulary with fact
  statements, so TF-IDF looks stronger than it would on paraphrased or
  implicit questions. Dense-embedding retrieval and paraphrase probes are on
  the roadmap.
- **Deterministic extractor ≠ LLM reader.** The probe answerer is weaker
  than a good LLM at inference across sentences and stronger than a careless
  one at exact-value recall. It measures retention, not end-task success.
- **Token approximation.** `ceil(chars / 4)` + overhead differs from any
  specific model's tokenizer, typically by 10–20% on prose. Comparisons
  under a shared estimator are meaningful; absolute token counts are
  approximate.
- **Single-turn probes.** Each probe needs exactly one fact. Multi-hop
  questions ("given the budget and the constraint, is X allowed?") and
  state-tracking over updates are not yet covered.
- **Latency is indicative.** Pure-Python, single machine, no I/O. An LLM
  summarizer would be orders of magnitude slower and is not represented in
  these latency numbers.

## Roadmap

- Paraphrased and anaphoric probe questions to stress lexical retrieval.
- Fact updates and contradictions (the later statement should win).
- Multi-fact / multi-hop probes.
- Optional dense-embedding retrieval behind the same interface.
- A reference LLM-summarizer adapter example with recorded outputs, so its
  cost/quality trade-off can be compared without an API key in CI.
- Longer transcripts (500+ turns) and code/tool-output-heavy distractors.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 71 tests, no deps
pip install -e ".[dev]" && python -m pytest             # same suite via pytest
```

See [`docs/design.md`](docs/design.md) for metric definitions, the salience
and TF-IDF details, and how to plug in a real LLM summarizer.
[`CONTRIBUTING.md`](CONTRIBUTING.md) covers adding strategies.

## License

PolyForm Noncommercial License 1.0.0 — see [LICENSE](LICENSE).

Free for local, personal, research, educational and other non-commercial use. Commercial use is not permitted without prior written permission from Muhammad Huraiz Asghar.
