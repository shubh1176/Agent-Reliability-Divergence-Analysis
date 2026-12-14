"""`tau2` CLI with the project's agents registered.

    uv run --env-file .env python scripts/tau2_run.py run --domain airline --agent guarded_agent \
        --agent-llm ollama_chat/qwen3:4b --agent-llm-args '{"guard_mode": "targeted"}' ...

Agents added: guarded_agent (see src/divergence/guarded_agent.py). Extra keys in --agent-llm-args
starting with guard_ configure it: guard_mode (targeted|always), guard_n_votes, guard_grounding,
guard_vote, guard_recovery.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from divergence.guarded_agent import create_guarded_agent  # noqa: E402
from tau2.registry import registry  # noqa: E402

registry.register_agent_factory(create_guarded_agent, "guarded_agent")

from tau2.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
