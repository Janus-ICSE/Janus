"""Full-history baseline: the vanilla mini-swe-agent with no context management.

Every step replays the entire raw chat transcript to the model. This is the
uncompressed reference point that every context-management method is compared
against; its solve rate is the ceiling and its token cost is the worst case.
"""

from __future__ import annotations

from janus.core.runtime import DefaultAgent


class FullHistoryAgent(DefaultAgent):
    """The unmodified scaffold. Kept as a named agent for a fair comparison."""
