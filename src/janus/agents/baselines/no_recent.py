"""NoRecent ablation: Janus without the raw ``recent_interactions`` section.

Isolates the contribution of keeping a short verbatim tail of the transcript.
The endogenous ``history_attempt`` summary and the semantic code workspace are
retained; only the recent-interaction window is removed.
"""

from __future__ import annotations

from janus.agents.janus import JanusAgent


class NoRecentAgent(JanusAgent):
    STABLE_SECTIONS = ("task", "current_code_workspace", "history_attempt")
