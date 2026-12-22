# Design notes

Deeper design for the agent context compaction evaluator: what is measured,
how each strategy works internally, where the seams are for real models, and
what the benchmark deliberately does not claim.

## 1. The measurement problem

Comparing compaction strategies on real agent transcripts is hard for three
reasons: the transcripts are private, nobody labelled which facts mattered,
and scoring an answer usually means asking another LLM, which mixes
compaction quality with reader quality. This project trades realism for
measurability:

- transcripts are **synthetic and seeded**, so anyone can regenerate them
  byte-for-byte;
- facts are **planted at known positions with known values**, so retention
  is checkable exactly;
- probes are answered by a **deterministic extractor**, so the number
  reflects whether the fact survived compaction, not how well a particular
  model reads.

The cost of that trade is documented in the README's Limitations section and
in §7 below. The benchmark is a floor and a regression detector, not a
leaderboard.

## 2. Data model

- `Message(role, content, index, metadata)` — one turn. Roles are
  `system | user | assistant | tool`. `index` is the position in the
  original transcript and is preserved through compaction so output can be
  re-ordered into conversation order and traced back.
- `Transcript(messages)` — immutable, re-indexes defensively on construction.
- `CompactedContext(strategy, messages, budget, original_tokens,
  compacted_tokens, metadata)` — the result of one compaction. Invariant:
  `compacted_tokens <= budget` for every strategy and every budget,
  including 0 and budgets smaller than the system prompt.

## 3. Token estimation

The core has no runtime dependencies, so it cannot bundle a model tokenizer.
`tokens.py` uses `ceil(len(text) / 4)` for text plus a fixed 4-token
per-message overhead for role/template scaffolding. English prose under BPE
tokenizers averages roughly 4 characters per token; expect 10–20% deviation
from any specific model on prose, more on code.

What the rest of the code relies on is only that the estimator is monotonic
and exact on empty input. `truncate_text_to_tokens` binary-searches prefix
length against the estimator, so any monotonic estimator works. To use exact
counts, implement the `TokenEstimator` protocol with your model's tokenizer
and pass it to the strategies:

```python
class MyTokenizer:
    def estimate(self, text: str) -> int:
        return len(my_tokenizer.encode(text))

strategy = ExtractiveSummaryStrategy(estimator=MyTokenizer())
```

## 4. Strategies

All strategies implement:

```python
class CompactionStrategy(Protocol):
    name: str
    description: str
    def compact(self, transcript, budget, query=None) -> CompactedContext: ...
```

`query` is the question the compacted context will answer, when the
architecture knows it. Query-blind strategies ignore it.

### 4.1 Truncation (`TruncationStrategy`)

System messages are kept first; the remaining budget is filled greedily from
the head, the tail (sliding window), or half-and-half. A message that does
not fit whole is skipped in favour of shorter later ones, except the single
highest-priority message, which is truncated rather than dropped. Output is
restored to original order. Cost: O(n) token estimates. Failure mode is
purely positional, which the position breakdown makes obvious.

### 4.2 Extractive summarization (`ExtractiveSummaryStrategy`)

Built on `ExtractiveSummarizer` (§5). The system prompt is kept verbatim;
the rest of the budget holds one synthetic system message containing the
selected sentences in original order. Because selection is extractive, the
summary can omit facts but can never invent them — the opposite risk profile
from an LLM summary.

### 4.3 Retrieval memory (`RetrievalMemoryStrategy`)

All non-system turns go into a TF-IDF index (§6). At query time the
highest-cosine turns that fit the budget are returned in original order.
Only positively-similar turns are returned, so the strategy often spends
less than its budget — a real token saving, visible in the results table.
With no query, the last user message is used; with zero lexical overlap it
falls back to recency (sliding-window behaviour) rather than returning an
empty context.

### 4.4 Hybrid (`HybridSummaryRetrievalStrategy`)

Retrieval runs first with `(1 - summary_fraction)` of the usable budget
(default half). The extractive summary is then built **only from turns that
were not retrieved**, so the two halves do not spend budget duplicating each
other. This mirrors production designs with a rolling summary plus a
retrieval store. On this benchmark it matches retrieval's success at higher
token/latency cost; its value would show on questions retrieval misses,
which the current probes rarely produce (see roadmap).

### 4.5 Summarizer-backed (`SummarizerBackedStrategy`)

Adapter from any `Summarizer` to a strategy; see §8.

## 5. Salience scoring (extractive summarizer)

Every sentence is scored, then the top sentences fitting the budget are kept
in original order. Components (additive, scaled by source-role weight:
system 1.5, user 1.25, assistant 1.0, tool 0.8):

| Signal | Weight |
|---|---|
| Identifier pattern (`TXN-48291`) | +3.0 each, capped at 2 |
| Number | +1.5 each, capped at 3 |
| Multi-word capitalized entity (a name) | +1.5 each, capped at 2 |
| Decision/constraint keyword | weighted per word, capped at +4 total |
| Term rarity | mean IDF of content terms across the transcript |
| Length | −0.02 per content term beyond 20 |

Keyword weights reflect signal strength (`decision`/`constraint` = 3.0,
`must` = 2.5, `owner`/`deadline`/`required` = 2.0, `approved` = 1.0,
`confirmed` = 0.5, …). A flat keyword count was tried first and let
sentences stacking weak markers crowd out explicit decisions; the weighted
version is better but the type breakdown still shows the structural bias:
identifiers and numbers look salient to heuristics, plainly-worded decisions
and constraints do not. Any production summarizer prompt should be checked
for the same bias.

Duplicate sentences are selected at most once. If even the best sentence
does not fit whole, a truncated version is kept instead of an empty summary.

## 6. TF-IDF retrieval

Implemented in `retrieval.py` with the standard library only:

- Tokenization lowercases and keeps hyphenated identifiers intact
  (`TXN-48291` → `txn-48291`), so exact IDs are searchable as a unit.
  Stopwords are removed.
- Term weight `tf * idf`, `tf` normalized by document length, smoothed
  `idf = log((1 + N) / (1 + df)) + 1` so corpus-wide terms keep a small
  positive weight.
- Ranking by cosine similarity; ties break toward the earlier message, so
  ranking is fully deterministic. Zero-similarity documents are omitted.

The index is rebuilt per compaction call in this evaluator (transcripts are
small and it keeps strategies stateless). A production memory store would
index incrementally; the interface (`TfidfIndex(messages).search(query)`)
does not change.

## 7. Benchmark generation

`benchmark.py`, seeded via `random.Random(seed * 1_000_003 + index)` per
transcript:

- System prompt plus `num_turns` body turns (default 90).
- `facts_per_transcript` planted facts (default 18), split evenly across
  early/middle/late thirds at evenly-spaced slots with seeded jitter. Fact
  types cycle (`id`, `number`, `decision`, `constraint`, `name`) with a
  per-transcript rotation so type and position are not confounded.
- Each fact is tied to a unique topic phrase sampled without replacement
  (40 topics), stated in one sentence, with a probe question naming the
  topic and the fact type. Values are unique within a transcript.
- Distractors: ~60% routine module chatter, ~20% topic mentions that state
  no fact (near-misses for retrieval and extraction), ~20% tool-style output
  with build numbers/tags (near-misses for salience scoring). Distractors
  never contain a planted value.

Known simplifications, in roughly decreasing order of impact: probes share
vocabulary with fact statements (favours lexical retrieval); facts are never
updated, corrected, or contradicted; each probe needs one fact; distractor
text is cleaner and more repetitive than real tool output; no code blocks.

## 8. Plugging in a real LLM summarizer

Implement the `Summarizer` protocol with your model call and wrap it:

```python
from agent_context_compaction_evaluator import (
    SummarizerBackedStrategy, generate_benchmark, default_strategies, evaluate,
)

class LlmSummarizer:
    name = "my-llm-summarizer"

    def summarize(self, messages, max_tokens: int) -> str:
        transcript_text = "\n".join(f"{m.role}: {m.content}" for m in messages)
        return call_my_model(
            system=(
                "Summarize this agent transcript for a future agent that must "
                "answer questions about identifiers, budgets, decisions, "
                "constraints, and owners mentioned in it. Preserve exact "
                f"values. Stay under {max_tokens} tokens."
            ),
            user=transcript_text,
        )

strategies = default_strategies() + [SummarizerBackedStrategy(LlmSummarizer())]
report = evaluate(generate_benchmark(seed=42), strategies,
                  budgets=(128, 256, 512), seed=42)
```

Notes:

- The adapter truncates over-budget output, so a summarizer that ignores
  `max_tokens` loses its tail and the metrics will show it. Asking for a
  token limit in the prompt is approximate; consider a repair pass that
  re-summarizes or trims if you need the tail preserved.
- LLM summarization is query-blind in this evaluation (one summary per
  transcript), matching how rolling summaries are used in agent loops. If
  your design summarizes per-question, that is a different architecture —
  implement `CompactionStrategy` directly and register it as query-aware in
  `metrics.QUERY_AWARE_STRATEGIES`, and say so when presenting numbers.
- Record model name, prompt, and temperature alongside results; unlike the
  built-in baselines, LLM numbers are not reproducible from the seed alone.
- Latency and dollar cost of the summarizer call are not currently in the
  metrics; compaction latency will include the call if it happens inside
  `summarize`, but API cost needs its own accounting.

The deterministic `ExtractiveSummarizer` is the reference implementation of
the same protocol, and the test suite includes a fake summarizer showing the
adapter contract without any API key.

## 9. Metric definitions

Per strategy × budget, over all transcripts and probes:

- **Probe success rate** — fraction of probes where the deterministic
  extractor's answer contains the expected value. The extractor ranks
  compacted-context sentences by content-word overlap with the probe
  (minimum overlap 2), then extracts a typed value (ID/number pattern) or
  returns the sentence (name/decision/constraint).
- **Fact retention rate** — fraction of probes whose exact value appears
  anywhere in the compacted context, whether or not extraction found it.
  Retention ≥ success; the gap measures shadowing by near-miss context.
- **Avg compacted tokens** — mean compacted-context size per probe
  evaluation, so query-aware and query-blind strategies are comparable on
  the context actually presented to the answering step.
- **Compression ratio** — total original tokens / total compacted tokens
  over probe evaluations.
- **Mean compaction latency** — wall-clock milliseconds per `compact()` call.
  Query-blind strategies compact once per transcript, query-aware once per
  probe; the per-call mean keeps that honest. Indicative only.
- **Breakdowns** — success and retention by fact type and by position
  bucket (early/middle/late third of the body turns).

`evaluate()` asserts the budget invariant on every compaction; a strategy
that overflows fails the run loudly instead of producing flattering numbers.

## 10. Determinism

Generation, strategies, extraction, and aggregation are deterministic
functions of the seed and configuration. The only nondeterministic output is
latency. The test suite checks transcript determinism and full-report
determinism with latency stripped. Python's `random` with an integer seed is
stable across versions for the methods used here (`choice`, `sample`,
`randrange`, `random`).

## 11. Extension points, summarized

| Seam | Protocol | Built-in | Swap in |
|---|---|---|---|
| Summarization | `Summarizer` | `ExtractiveSummarizer` | LLM API adapter |
| Token counting | `TokenEstimator` | `CharRatioTokenEstimator` | Real model tokenizer |
| Compaction | `CompactionStrategy` | 6 strategies | Your architecture |
| Retrieval | `TfidfIndex.search` | TF-IDF cosine | Dense embeddings |
| Benchmark | `generate_benchmark` | Synthetic planted facts | Recorded real transcripts with labelled facts |
