"""External-summary variants: ExtSum-Same and ExtSum-Cross.

Janus generates the next action and its ``history_attempt`` summary update in the
*same* inference step (endogenous summarization). These variants decouple the two:
the main agent only produces actions, and a separate summarizer model rewrites the
recent transcript into the running summary *post hoc*.

- ``ExtSum-Same``: summarizer shares the main agent's model source (pass the same
  model instance, or leave ``summarizer=None`` to reuse the main model).
- ``ExtSum-Cross``: summarizer is a different model (pass a distinct instance).

Selecting a variant is a matter of which ``summarizer`` model you wire in via the
registry / CLI; the agent logic is identical.
"""

from __future__ import annotations

from typing import Any

from janus.agents.janus import JanusAgent

_EXTSUM_SYSTEM = (
    "You are a summarizer for a coding agent. Given the most recent "
    "assistant/observation interactions, write a concise running summary of what "
    "has been attempted and learned so far. Output only the summary text."
)

_EXTSUM_USER_TEMPLATE = (
    "Recent interactions:\n\n{transcript}\n\n"
    "Write an updated summary of the attempt history (a few sentences)."
)


class ExtSumAgent(JanusAgent):
    """Janus with summary generation offloaded to an external summarizer model."""

    def __init__(self, *, model: Any, env: Any, summarizer: Any | None = None, config: Any | None = None, **kwargs: Any) -> None:
        super().__init__(model=model, env=env, config=config, **kwargs)
        self.summarizer = summarizer if summarizer is not None else model

    def _build_stable_system_content(self, original_system: str) -> str:
        # The summary is produced externally, so we drop the endogenous
        # memory-update instruction that the base Janus agent injects.
        return original_system

    def _extract_memory_update(self, content: str) -> str:
        del content
        recent = self._split_interaction_messages(self._collect_interaction_messages(self.messages))
        if not recent:
            return ""
        transcript = self._format_interaction_history(recent)
        prompt = [
            {"role": "system", "content": _EXTSUM_SYSTEM},
            {"role": "user", "content": _EXTSUM_USER_TEMPLATE.format(transcript=transcript)},
        ]
        try:
            result = self.summarizer.query(prompt)
        except Exception:
            return ""
        return (result.get("content") or "").strip()
