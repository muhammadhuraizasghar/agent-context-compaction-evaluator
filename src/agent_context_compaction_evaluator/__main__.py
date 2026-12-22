"""Allow ``python -m agent_context_compaction_evaluator ...``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
