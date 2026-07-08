"""Mem0 baseline.

General agent-memory system: evicted interactions are consolidated into distilled
experience in an external store, extracted as facts by an LLM and retrieved by
similarity each step.

External open-source method; use its upstream implementation directly.
"""

from __future__ import annotations

from janus.agents.baselines._stub import ExternalOpenSourceBaseline


class Mem0Agent(ExternalOpenSourceBaseline):
    method_name = "Mem0"
    install = "pip install mem0ai"
    repo = "https://github.com/mem0ai/mem0"
    reference = "chhikara2025mem0"
