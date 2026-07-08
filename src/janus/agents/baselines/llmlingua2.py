"""LLMLingua-2 baseline.

Prompt-compression method that removes redundant tokens using perplexity/token
classification from a smaller language model.

External open-source method; use its upstream implementation directly.
"""

from __future__ import annotations

from janus.agents.baselines._stub import ExternalOpenSourceBaseline


class LLMLingua2Agent(ExternalOpenSourceBaseline):
    method_name = "LLMLingua-2"
    install = "pip install llmlingua"
    repo = "https://github.com/microsoft/LLMLingua"
    reference = "pan-etal-2024-llmlingua"
