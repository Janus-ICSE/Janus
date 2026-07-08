"""Truncation baseline: keep only the most recent interactions.

A representative direct-truncation strategy. The system prompt and the task
message are always preserved; everything in between is dropped except the last
``keep_recent`` interaction pairs (one assistant action + one observation each).
The paper uses ``keep_recent = 10``.
"""

from __future__ import annotations

import copy
import time
from typing import Any

from janus.core.runtime import DefaultAgent, LimitsExceeded


class TruncationAgent(DefaultAgent):
    def __init__(
        self,
        *,
        model: Any,
        env: Any,
        config: Any | None = None,
        keep_recent: int = 10,
    ) -> None:
        super().__init__(model=model, env=env, config=config)
        self.keep_recent = keep_recent

    def query(self) -> dict[str, Any]:
        if 0 < self.config.step_limit <= self.model.n_calls or 0 < self.config.cost_limit <= self.model.cost:
            raise LimitsExceeded("Agent reached step/cost limit.")

        truncated = self._build_truncated_messages()
        response = self.model.query(truncated)
        self.trajectory.append(
            {
                "step": len(self.trajectory),
                "timestamp": time.time(),
                "llm_input": truncated,
                "llm_input_original": copy.deepcopy(self.messages),
                "llm_output": copy.deepcopy(response),
                "kept_interactions": self.keep_recent,
            }
        )
        self.add_message("assistant", **response)
        return response

    def _build_truncated_messages(self) -> list[dict[str, Any]]:
        messages = self.messages
        if len(messages) <= 2:
            return copy.deepcopy(messages)
        head = copy.deepcopy(messages[:2])
        interactions = messages[2:]
        kept = interactions[-self.keep_recent * 2 :] if self.keep_recent > 0 else []
        return head + copy.deepcopy(kept)
