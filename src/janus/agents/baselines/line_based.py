"""LineBased ablation: line-number subscriptions instead of semantic chunks.

Janus builds its ``current_code_workspace`` from tree-sitter semantic chunks
(functions/classes). LineBased instead reconstructs the workspace from raw line
intervals: when the agent reads a code span it records the ``(file, start, end)``
interval and carries it forward as a subscription; after an edit it applies a
simple net line-shift to intervals below the change and re-subscribes the edited
region. All other Janus sections (task / history / recent interactions) are
unchanged, so this isolates the value of *semantic* code tracking.
"""

from __future__ import annotations

import time
from typing import Any

from janus.agents.janus import _DIFF_CONTEXT_LINES, JanusAgent, WorkspaceBlock


class LineBasedAgent(JanusAgent):
    def run(self, task: str) -> tuple[str, str]:
        self._line_subs: dict[str, list[list[Any]]] = {}
        self._lb_snapshots: dict[str, bytes] = {}
        self._lb_processed = 0
        return super().run(task)

    def _build_current_code_workspace(self, messages: list[dict[str, Any]]) -> list[WorkspaceBlock]:
        pairs = self._iter_assistant_user_pairs(self._collect_interaction_messages(messages))
        for assistant_message, user_message in pairs[self._lb_processed :]:
            self._lb_process(assistant_message, user_message)
        self._lb_processed = len(pairs)
        return self._lb_render()

    def _lb_process(self, assistant_message: dict[str, Any], user_message: dict[str, Any]) -> None:
        action = self._extract_action_from_message(assistant_message.get("content", ""))
        if not action:
            return
        timestamp = float(user_message.get("timestamp", time.time()))

        read_target = self._parse_read_command(action)
        if read_target is not None:
            self._lb_subscribe(
                read_target["file_path"],
                read_target["start_line"],
                read_target["end_line"],
                timestamp,
            )

        if self._is_file_modifying_action(action):
            returncode = self._extract_returncode(user_message.get("content", ""))
            if returncode is not None and returncode != 0:
                return
            for file_path in self._extract_files_from_action(action):
                self._lb_capture_edit(file_path, timestamp)

    def _lb_subscribe(self, file_path: str, start: int, end: int, timestamp: float) -> None:
        state = self._ensure_file_state(file_path)
        if state is None:
            return
        total_lines = len(state.source_bytes.decode(errors="replace").splitlines())
        if total_lines == 0:
            return
        start = max(1, min(start, total_lines))
        end = min(total_lines, max(start, end))
        self._lb_snapshots[file_path] = state.source_bytes
        subs = self._line_subs.setdefault(file_path, [])
        subs.append([start, end, timestamp])
        self._line_subs[file_path] = self._lb_merge(subs)

    def _lb_capture_edit(self, file_path: str, timestamp: float) -> None:
        old_bytes = self._lb_snapshots.get(file_path)
        new_state = self._refresh_file_state(file_path)
        if new_state is None:
            return
        new_bytes = new_state.source_bytes
        if old_bytes is None or old_bytes == new_bytes:
            self._lb_snapshots[file_path] = new_bytes
            return

        changed_lines = self._diff_bytes(old_bytes, new_bytes, file_path)
        old_total = len(old_bytes.decode(errors="replace").splitlines())
        new_total = len(new_bytes.decode(errors="replace").splitlines())
        delta = new_total - old_total

        if changed_lines and delta:
            pivot = min(changed_lines)
            for sub in self._line_subs.get(file_path, []):
                if sub[0] > pivot:
                    sub[0] = max(1, sub[0] + delta)
                    sub[1] = max(sub[0], sub[1] + delta)

        self._lb_snapshots[file_path] = new_bytes

        if changed_lines:
            low = max(1, min(changed_lines) - _DIFF_CONTEXT_LINES)
            high = min(new_total, max(changed_lines) + _DIFF_CONTEXT_LINES)
            self._lb_subscribe(file_path, low, high, timestamp)

    @staticmethod
    def _lb_merge(subs: list[list[Any]]) -> list[list[Any]]:
        if len(subs) <= 1:
            return subs
        ordered = sorted(subs, key=lambda item: (item[0], item[1]))
        merged: list[list[Any]] = [list(ordered[0])]
        for start, end, timestamp in ordered[1:]:
            last = merged[-1]
            if start <= last[1] + 1:
                last[1] = max(last[1], end)
                last[2] = max(last[2], timestamp)
            else:
                merged.append([start, end, timestamp])
        return merged

    def _lb_render(self) -> list[WorkspaceBlock]:
        flat: list[tuple[str, int, int, float]] = []
        for file_path, subs in self._line_subs.items():
            for start, end, timestamp in subs:
                flat.append((file_path, start, end, timestamp))
        flat.sort(key=lambda item: item[3], reverse=True)
        flat = flat[: self.max_monitored_chunks]

        blocks: list[WorkspaceBlock] = []
        for file_path, start, end, timestamp in flat:
            state = self._ensure_file_state(file_path)
            if state is None:
                continue
            lines = state.source_bytes.decode(errors="replace").splitlines()
            if not lines:
                continue
            begin = max(1, min(start, len(lines)))
            finish = min(len(lines), end, begin + self.max_workspace_lines_per_block - 1)
            if finish < begin:
                continue
            blocks.append(
                WorkspaceBlock(
                    file_path=file_path,
                    start_line=begin,
                    end_line=finish,
                    content="\n".join(lines[begin - 1 : finish]),
                    source="line_subscription",
                    timestamp=timestamp,
                )
            )
        blocks.sort(key=lambda block: (block.file_path, block.start_line))
        return blocks
