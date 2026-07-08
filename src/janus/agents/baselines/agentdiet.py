"""AgentDiet baseline.

Compression method for LLM-agent interaction histories: an external LLM compresses
the dialogue history within a sliding window. Representative of externalized
summarization.

External open-source method; use its upstream implementation directly.
"""

from __future__ import annotations

from janus.agents.baselines._stub import ExternalOpenSourceBaseline


class AgentDietAgent(ExternalOpenSourceBaseline):
    method_name = "AgentDiet"
    install = "see the upstream release"
    reference = "xiao2025agentdiet"
