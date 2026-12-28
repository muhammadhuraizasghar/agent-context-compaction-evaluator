# Troubleshooting

## Compaction saves tokens but task quality drops

Token savings alone are not success. Compare task outcomes with and without compaction on the same tasks; if quality drops, inspect what was removed. Decisions, constraints, file paths, and unresolved errors usually must survive compaction, while verbose tool output and superseded plans are safer to drop.

## The agent repeats work after compaction

Repeated work usually means completion state was lost: which steps finished, which files changed, or which checks passed. Keep an explicit done/next summary in the compacted context instead of relying on narrative summary to preserve it.

## The agent contradicts earlier instructions after compaction

Check whether user constraints and corrections were preserved verbatim or paraphrased. Paraphrasing can soften a hard constraint into a preference. Pin original instructions and later corrections so compaction cannot rewrite them.

## How to evaluate a compaction change

Report tokens saved, task success, repeated-step rate, and constraint violations together. A change that saves 30% of tokens but doubles repeated work is a regression, not an optimization.
