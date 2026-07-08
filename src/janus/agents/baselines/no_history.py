"""NoHistory ablation: Janus without the endogenous ``history_attempt`` summary.

Isolates the contribution of the running summary of past attempts. The recent
interaction window and the semantic code workspace are retained.
"""

from __future__ import annotations

from janus.agents.janus import JanusAgent


class NoHistoryAgent(JanusAgent):
    STABLE_SECTIONS = ("task", "current_code_workspace", "recent_interactions")
