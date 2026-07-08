"""Agent registry: map a CLI name to an agent factory + metadata.

All agents share the same mini-swe-agent scaffold (``janus.core``) and differ only
in their context-management strategy, mirroring the paper's evaluation protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from janus.agents.baselines import (
    AgentDietAgent,
    ExtSumAgent,
    FullHistoryAgent,
    LineBasedAgent,
    LLMLingua2Agent,
    Mem0Agent,
    NoHistoryAgent,
    NoRecentAgent,
    TruncationAgent,
)
from janus.agents.janus import JanusAgent

AgentFactory = Callable[..., Any]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    factory: AgentFactory
    family: str
    description: str
    needs_summarizer: bool = False
    available: bool = True
    aliases: tuple[str, ...] = field(default_factory=tuple)


def _plain(cls: type) -> AgentFactory:
    def factory(*, model: Any, env: Any, config: Any = None, summarizer: Any = None, **_: Any) -> Any:
        del summarizer
        return cls(model=model, env=env, config=config)

    return factory


def _ext_sum(cls: type) -> AgentFactory:
    def factory(*, model: Any, env: Any, config: Any = None, summarizer: Any = None, **_: Any) -> Any:
        return cls(model=model, env=env, config=config, summarizer=summarizer)

    return factory


_SPECS: tuple[AgentSpec, ...] = (
    AgentSpec(
        name="janus",
        factory=_plain(JanusAgent),
        family="method",
        description="Janus: state-process separation (design path W3-R1-S4-O1).",
    ),
    AgentSpec(
        name="full-history",
        factory=_plain(FullHistoryAgent),
        family="baseline",
        description="Vanilla mini-swe-agent replaying the full raw transcript.",
        aliases=("full", "vanilla"),
    ),
    AgentSpec(
        name="truncation",
        factory=_plain(TruncationAgent),
        family="baseline",
        description="Keep only the most recent interactions (default 10).",
        aliases=("trunc",),
    ),
    AgentSpec(
        name="no-recent",
        factory=_plain(NoRecentAgent),
        family="ablation",
        description="Janus without the recent_interactions section.",
    ),
    AgentSpec(
        name="no-history",
        factory=_plain(NoHistoryAgent),
        family="ablation",
        description="Janus without the endogenous history_attempt summary.",
    ),
    AgentSpec(
        name="line-based",
        factory=_plain(LineBasedAgent),
        family="ablation",
        description="Janus with line-number subscriptions instead of semantic chunks.",
    ),
    AgentSpec(
        name="ext-sum-same",
        factory=_ext_sum(ExtSumAgent),
        family="ablation",
        description="External summarizer sharing the main agent's model source.",
        needs_summarizer=False,
    ),
    AgentSpec(
        name="ext-sum-cross",
        factory=_ext_sum(ExtSumAgent),
        family="ablation",
        description="External summarizer using a different model (requires --summarizer-*).",
        needs_summarizer=True,
    ),
    AgentSpec(
        name="agentdiet",
        factory=_plain(AgentDietAgent),
        family="baseline",
        description="AgentDiet history compression (external open-source; use upstream).",
        available=False,
    ),
    AgentSpec(
        name="llmlingua2",
        factory=_plain(LLMLingua2Agent),
        family="baseline",
        description="LLMLingua-2 prompt compression (external open-source; pip install llmlingua).",
        available=False,
    ),
    AgentSpec(
        name="mem0",
        factory=_plain(Mem0Agent),
        family="baseline",
        description="Mem0 external memory store (external open-source; pip install mem0ai).",
        available=False,
    ),
)


_REGISTRY: dict[str, AgentSpec] = {}
for _spec in _SPECS:
    _REGISTRY[_spec.name] = _spec
    for _alias in _spec.aliases:
        _REGISTRY[_alias] = _spec


def available_agents() -> list[str]:
    return [spec.name for spec in _SPECS]


def get_spec(name: str) -> AgentSpec:
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown agent {name!r}. Available: {', '.join(available_agents())}.")
    return _REGISTRY[key]


def describe_agents() -> str:
    lines = []
    for spec in _SPECS:
        tag = "" if spec.available else "  [external open-source]"
        lines.append(f"  {spec.name:<14} ({spec.family}) {spec.description}{tag}")
    return "\n".join(lines)
