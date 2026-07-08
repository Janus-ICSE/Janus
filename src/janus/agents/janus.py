from __future__ import annotations

import copy
import difflib
import hashlib
import re
import shlex
import time
from dataclasses import dataclass
from typing import Any

from janus.core.runtime import DefaultAgent, LimitsExceeded

_FILE_PATH_PATTERN = re.compile(r"(?<![\w/.-])(?:\.{0,2}/)?[A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+")
_OUTPUT_PATTERN = re.compile(r"<output>\n?(.*?)\n?</output>", re.DOTALL)
_RETURNCODE_PATTERN = re.compile(r"<returncode>(-?\d+)</returncode>")
_MEMORY_UPDATE_PATTERN = re.compile(r"<memory_update>\s*(.*?)\s*</memory_update>", re.DOTALL)
_SED_READ_PATTERN = re.compile(r"sed\s+-n\s+['\"](?P<start>\d+),(?P<end>\d+)p['\"]\s+(?P<file>.+)")
_NUMBERED_READ_PATTERN = re.compile(
    r"nl\s+-ba\s+(?P<file>.+?)\s*\|\s*sed\s+-n\s+['\"](?P<start>\d+),(?P<end>\d+)p['\"]"
)
_HEAD_READ_PATTERN = re.compile(r"head\s+-n\s+(?P<count>\d+)\s+(?P<file>.+)")
_TAIL_READ_PATTERN = re.compile(r"tail\s+-n\s+\+(?P<start>\d+)\s+(?P<file>.+)")
_NL_BA_FILE_PATTERN = re.compile(r"nl\s+-ba\s+(?P<file>\S+)")
_NL_OUTPUT_LINE_RE = re.compile(r"^\s+(\d+)\t", re.MULTILINE)

_RECENT_OUTPUT_HEAD = 2000
_RECENT_OUTPUT_TAIL = 1500
_DIFF_CONTEXT_LINES = 15
_MAX_CHUNK_LINES = 200

_O1_SYSTEM_SUFFIX = """

You will receive a reconstructed stable context window instead of the raw chat history.

Rules for interpreting the window:
1. `<task>` is the authoritative task objective.
2. `<current_code_workspace>` is the authoritative view of currently relevant code.
3. `<history_attempt>` is your attempt history.
4. `<recent_interactions>` is the chronological raw transcript of the most recent assistant/user exchanges.
5. If history_attempt conflicts with recent interactions or the code workspace, prefer the newer information.
6. If recent interactions conflict with the code workspace, prefer the code workspace for current code state.

OUTPUT FORMAT:
Your response MUST contain:
1. A THOUGHT section.
2. Exactly one bash code block.
3. A `<memory_update>` section that records what was learned in this step.
"""

_PYTHON_CHUNK_TYPES = {"function_definition", "class_definition"}
_UNINITIALIZED = object()
_PYTHON_PARSER: tuple[Any, Any] | None | object = _UNINITIALIZED


def _preview_text(text: str, *, max_chars: int = 160) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."


@dataclass(slots=True)
class WorkspaceBlock:
    file_path: str
    start_line: int
    end_line: int
    content: str
    source: str
    timestamp: float


@dataclass(slots=True)
class SemanticChunk:
    chunk_id: str
    file_path: str
    name: str
    kind: str
    start_line: int
    end_line: int
    content: str
    parent_name: str = ""

    def to_workspace_block(self, *, timestamp: float) -> WorkspaceBlock:
        return WorkspaceBlock(
            file_path=self.file_path,
            start_line=self.start_line,
            end_line=self.end_line,
            content=self.content,
            source=f"semantic_chunk({self.kind})",
            timestamp=timestamp,
        )


@dataclass(slots=True)
class MemoryEntry:
    step: int
    content: str
    timestamp: float


@dataclass(slots=True)
class FileState:
    content_hash: str
    source_bytes: bytes
    chunks: list[SemanticChunk]


def _get_python_parser() -> tuple[Any, Any] | None:
    global _PYTHON_PARSER
    if _PYTHON_PARSER is not _UNINITIALIZED:
        return _PYTHON_PARSER if _PYTHON_PARSER is not None else None
    try:
        import tree_sitter as ts
        import tree_sitter_python as tslang

        language = ts.Language(tslang.language())
        parser = ts.Parser(language)
        _PYTHON_PARSER = (parser, language)
        return _PYTHON_PARSER
    except Exception:
        _PYTHON_PARSER = None
        return None


def _walk_python_chunks(
    node: Any,
    file_path: str,
    source: bytes,
    out: list[SemanticChunk],
    parent_name: str,
) -> None:
    if node.type in _PYTHON_CHUNK_TYPES:
        name_node = node.child_by_field_name("name")
        name = name_node.text.decode() if name_node else f"_anon_{node.start_point[0]}"
        chunk = SemanticChunk(
            chunk_id=f"{file_path}::{parent_name}::{name}" if parent_name else f"{file_path}::{name}",
            file_path=file_path,
            name=name,
            kind=node.type,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            content=source[node.start_byte : node.end_byte].decode(errors="replace"),
            parent_name=parent_name,
        )
        out.append(chunk)
        next_parent = f"{parent_name}::{name}" if parent_name else name
        for child in node.children:
            _walk_python_chunks(child, file_path, source, out, next_parent)
        return
    for child in node.children:
        _walk_python_chunks(child, file_path, source, out, parent_name)


def _parse_python_chunks(file_path: str, source_bytes: bytes) -> list[SemanticChunk]:
    if not file_path.endswith(".py"):
        return []
    parser_pair = _get_python_parser()
    if parser_pair is None:
        return []
    parser, _language = parser_pair
    tree = parser.parse(source_bytes)
    chunks: list[SemanticChunk] = []
    _walk_python_chunks(tree.root_node, file_path, source_bytes, chunks, parent_name="")
    return chunks


def _chunks_covering_lines(chunks: list[SemanticChunk], start: int, end: int) -> list[SemanticChunk]:
    covering = [chunk for chunk in chunks if chunk.start_line <= end and chunk.end_line >= start]
    if len(covering) <= 1:
        return covering
    parent_ids = set()
    for chunk in covering:
        if chunk.parent_name:
            parent_ids.add(f"{chunk.file_path}::{chunk.parent_name}")
    filtered = [chunk for chunk in covering if chunk.chunk_id not in parent_ids]
    return filtered or covering


def _chunks_for_diff_lines(chunks: list[SemanticChunk], changed_lines: set[int]) -> list[SemanticChunk]:
    if not changed_lines:
        return []
    return [chunk for chunk in chunks if any(chunk.start_line <= line <= chunk.end_line for line in changed_lines)]


def _parse_unified_diff_lines(diff_output: str) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    current_file: str | None = None
    hunk_new_start = 0
    hunk_offset = 0

    for line in diff_output.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            current_file = path
            result.setdefault(current_file, set())
        elif line.startswith("@@ "):
            match = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if match:
                hunk_new_start = int(match.group(1))
                hunk_offset = 0
        elif current_file is not None:
            if line.startswith("+") and not line.startswith("+++"):
                result[current_file].add(hunk_new_start + hunk_offset)
                hunk_offset += 1
            elif line.startswith("-") and not line.startswith("---"):
                result[current_file].add(hunk_new_start + hunk_offset)
            else:
                hunk_offset += 1
    return result


class JanusAgent(DefaultAgent):
    """Janus: state-process separation for coding-agent memory.

    Minimal extraction of the final paper implementation (design path
    ``W3-R1-S4-O1``). At each step Janus reconstructs a stable context window
    from four sections -- ``task``, ``history_attempt`` (endogenous summary),
    ``recent_interactions``, and ``current_code_workspace`` (semantic code
    chunks tracked from reads/edits) -- instead of replaying the raw chat log.
    """

    def __init__(
        self,
        *,
        model: Any,
        env: Any,
        recent_turns: int = 2,
        max_monitored_chunks: int = 30,
        max_workspace_lines_per_block: int = 150,
        o1_max_memory_items: int = 8,
        o1_memory_max_chars_per_item: int = 600,
        config: Any | None = None,
    ) -> None:
        super().__init__(model=model, env=env, config=config)
        self.recent_turns = recent_turns
        self.max_monitored_chunks = max_monitored_chunks
        self.max_workspace_lines_per_block = max_workspace_lines_per_block
        self.o1_max_memory_items = o1_max_memory_items
        self.o1_memory_max_chars_per_item = o1_memory_max_chars_per_item
        self._o1_memory: list[MemoryEntry] = []
        self._monitored_ids: dict[str, float] = {}
        self._file_states: dict[str, FileState] = {}

    def run(self, task: str) -> tuple[str, str]:
        self._o1_memory = []
        self._monitored_ids = {}
        self._file_states = {}
        return super().run(task)

    def query(self) -> dict[str, Any]:
        if 0 < self.config.step_limit <= self.model.n_calls or 0 < self.config.cost_limit <= self.model.cost:
            raise LimitsExceeded("Agent reached step/cost limit.")

        original_messages = copy.deepcopy(self.messages)
        workspace_blocks = self._build_current_code_workspace(original_messages)
        stable_messages = self._build_llm_input_stable(original_messages, workspace_blocks)
        response = self.model.query(stable_messages)

        memory_update = self._extract_memory_update(response.get("content", ""))
        if memory_update:
            self._o1_memory.append(
                MemoryEntry(
                    step=len(self.trajectory),
                    content=self._clip_memory_text(memory_update),
                    timestamp=time.time(),
                )
            )

        self.trajectory.append(
            {
                "step": len(self.trajectory),
                "timestamp": time.time(),
                "llm_input": copy.deepcopy(stable_messages),
                "llm_input_original": original_messages,
                "llm_input_stable": copy.deepcopy(stable_messages),
                "llm_output": copy.deepcopy(response),
                "o1_memory_update": memory_update,
                "o1_memory_history": [
                    {"step": entry.step, "content": entry.content, "timestamp": entry.timestamp}
                    for entry in self._o1_memory
                ],
                "workspace_block_count": len(workspace_blocks),
            }
        )
        self.add_message("assistant", **response)
        return response

    def get_stable_context_summary(self) -> dict[str, Any]:
        blocks = self._build_current_code_workspace(copy.deepcopy(self.messages))
        return {
            "design_path_id": "W3-R1-S4-O1",
            "recent_turns": self.recent_turns,
            "memory_entries": len(self._o1_memory),
            "workspace_blocks": len(blocks),
            "monitored_ids": len(self._monitored_ids),
        }

    def _build_llm_input_stable(
        self,
        messages: list[dict[str, Any]],
        workspace_blocks: list[WorkspaceBlock],
    ) -> list[dict[str, Any]]:
        if len(messages) < 2:
            return copy.deepcopy(messages)
        system_message = copy.deepcopy(messages[0])
        system_message["content"] = self._build_stable_system_content(system_message.get("content", ""))
        user_message = {
            "role": "user",
            "content": self._build_stable_user_content(messages, workspace_blocks),
            "timestamp": time.time(),
        }
        return [system_message, user_message]

    def _build_stable_system_content(self, original_system: str) -> str:
        return f"{original_system.rstrip()}{_O1_SYSTEM_SUFFIX}"

    #: Stable-context sections rendered into the user message, in order.
    #: Ordered from least to most volatile so the stable prefix is prefix-cache
    #: friendly (see the paper's Module Ordering): the static task anchor first,
    #: then the semantic code workspace, historical attempts, and finally the
    #: recent interaction buffer. Variants override this to ablate a section.
    STABLE_SECTIONS: tuple[str, ...] = (
        "task",
        "current_code_workspace",
        "history_attempt",
        "recent_interactions",
    )

    def _build_stable_user_content(
        self,
        messages: list[dict[str, Any]],
        workspace_blocks: list[WorkspaceBlock],
    ) -> str:
        task_message = messages[1].get("content", "") if len(messages) > 1 else ""
        recent_messages = self._split_interaction_messages(self._collect_interaction_messages(messages))
        available = {
            "task": task_message,
            "history_attempt": self._render_agent_memory(),
            "recent_interactions": self._format_interaction_history(recent_messages),
            "current_code_workspace": self._render_current_code_workspace(workspace_blocks),
        }
        sections = [(name, available[name]) for name in self.STABLE_SECTIONS]
        return "\n\n".join(f"<{name}>\n{content}\n</{name}>" for name, content in sections)

    @staticmethod
    def _collect_interaction_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return copy.deepcopy(messages[2:]) if len(messages) > 2 else []

    def _split_interaction_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not messages:
            return []
        return copy.deepcopy(messages[-self.recent_turns * 2 :])

    def _format_interaction_history(self, messages: list[dict[str, Any]]) -> str:
        if not messages:
            return "No recent interactions yet."
        chunks = []
        for index, message in enumerate(messages, start=1):
            content = self._truncate_output_blocks(message.get("content", ""))
            chunks.append(f"[{index}] {message.get('role', 'unknown').upper()}\n{content}")
        return "\n\n".join(chunks)

    def _truncate_output_blocks(self, text: str) -> str:
        limit = _RECENT_OUTPUT_HEAD + _RECENT_OUTPUT_TAIL

        def _replace(match: re.Match[str]) -> str:
            body = match.group(1)
            if len(body) <= limit:
                return match.group(0)
            return (
                f"<output>\n{body[:_RECENT_OUTPUT_HEAD]}\n"
                f"[...{len(body) - limit} chars truncated...]\n"
                f"{body[-_RECENT_OUTPUT_TAIL:]}\n</output>"
            )

        return _OUTPUT_PATTERN.sub(_replace, text)

    def _extract_memory_update(self, content: str) -> str:
        match = _MEMORY_UPDATE_PATTERN.search(content)
        return match.group(1).strip() if match else ""

    def _clip_memory_text(self, text: str) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= self.o1_memory_max_chars_per_item:
            return text.strip()
        return normalized[: self.o1_memory_max_chars_per_item - 3] + "..."

    def _render_agent_memory(self) -> str:
        if not self._o1_memory:
            return "No attempts yet."
        kept = self._o1_memory[-self.o1_max_memory_items :]
        return "\n".join(f"[Step {entry.step}] {entry.content}" for entry in kept)

    def _build_current_code_workspace(self, messages: list[dict[str, Any]]) -> list[WorkspaceBlock]:
        for assistant_message, user_message in self._iter_assistant_user_pairs(self._collect_interaction_messages(messages)):
            self._process_pair(assistant_message, user_message)
        return self._render_monitored_chunks()

    @staticmethod
    def _iter_assistant_user_pairs(messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        pairs = []
        for index in range(len(messages) - 1):
            if messages[index].get("role") == "assistant" and messages[index + 1].get("role") == "user":
                pairs.append((messages[index], messages[index + 1]))
        return pairs

    def _process_pair(self, assistant_message: dict[str, Any], user_message: dict[str, Any]) -> None:
        action = self._extract_action_from_message(assistant_message.get("content", ""))
        if not action:
            return
        timestamp = float(user_message.get("timestamp", time.time()))

        read_target = self._parse_read_command(action)
        if read_target is not None:
            self._subscribe_read(
                file_path=read_target["file_path"],
                start_line=read_target["start_line"],
                end_line=read_target["end_line"],
                timestamp=timestamp,
            )
        else:
            self._try_subscribe_from_output(action, user_message.get("content", ""), timestamp)

        if self._is_file_modifying_action(action):
            returncode = self._extract_returncode(user_message.get("content", ""))
            if returncode is not None and returncode != 0:
                return
            for file_path in self._extract_files_from_action(action):
                self._capture_edit(file_path, timestamp=timestamp)

    def _extract_action_from_message(self, content: str) -> str | None:
        actions = re.findall(self.config.action_regex, content, re.DOTALL)
        if len(actions) != 1:
            return None
        return actions[0].strip()

    def _parse_read_command(self, action: str) -> dict[str, Any] | None:
        numbered_match = _NUMBERED_READ_PATTERN.search(action)
        if numbered_match:
            return {
                "file_path": self._normalize_shell_path(numbered_match.group("file")),
                "start_line": int(numbered_match.group("start")),
                "end_line": int(numbered_match.group("end")),
            }
        sed_match = _SED_READ_PATTERN.search(action)
        if sed_match:
            return {
                "file_path": self._normalize_shell_path(sed_match.group("file")),
                "start_line": int(sed_match.group("start")),
                "end_line": int(sed_match.group("end")),
            }
        head_match = _HEAD_READ_PATTERN.search(action)
        if head_match:
            return {
                "file_path": self._normalize_shell_path(head_match.group("file")),
                "start_line": 1,
                "end_line": int(head_match.group("count")),
            }
        tail_match = _TAIL_READ_PATTERN.search(action)
        if tail_match:
            start_line = int(tail_match.group("start"))
            return {
                "file_path": self._normalize_shell_path(tail_match.group("file")),
                "start_line": start_line,
                "end_line": start_line + self.max_workspace_lines_per_block - 1,
            }
        cat_match = re.search(r"cat\s+(?P<file>.+)", action)
        if cat_match:
            return {
                "file_path": self._normalize_shell_path(cat_match.group("file")),
                "start_line": 1,
                "end_line": self.max_workspace_lines_per_block,
            }
        return None

    @staticmethod
    def _normalize_shell_path(raw_path: str) -> str:
        cleaned = re.split(r"\s*(?:\|\||&&|;)\s*", raw_path.strip())[0].strip()
        try:
            tokens = shlex.split(cleaned)
        except ValueError:
            tokens = [cleaned.strip("\"'")]
        return tokens[0] if tokens else cleaned.strip("\"'")

    def _try_subscribe_from_output(self, action: str, observation: str, timestamp: float) -> None:
        nl_match = _NL_BA_FILE_PATTERN.search(action)
        if not nl_match:
            return
        file_path = self._normalize_shell_path(nl_match.group("file"))
        output_text = self._extract_output_text(observation)
        if not output_text:
            return
        line_numbers = [int(value) for value in _NL_OUTPUT_LINE_RE.findall(output_text)]
        if not line_numbers:
            return
        self._subscribe_read(file_path=file_path, start_line=min(line_numbers), end_line=max(line_numbers), timestamp=timestamp)

    def _subscribe_read(self, *, file_path: str, start_line: int, end_line: int, timestamp: float) -> None:
        state = self._ensure_file_state(file_path)
        if state is None:
            return
        covered = _chunks_covering_lines(state.chunks, start_line, end_line)
        normal_chunks = [chunk for chunk in covered if (chunk.end_line - chunk.start_line + 1) <= _MAX_CHUNK_LINES]
        if normal_chunks:
            for chunk in normal_chunks:
                self._monitored_ids[chunk.chunk_id] = timestamp
            self._monitored_ids.pop(f"{file_path}::__file__", None)
            return
        if covered:
            total_lines = len(state.source_bytes.decode(errors="replace").splitlines())
            padded_start = max(1, start_line - _DIFF_CONTEXT_LINES)
            padded_end = min(total_lines, end_line + _DIFF_CONTEXT_LINES)
            self._monitored_ids[f"{file_path}::__diff_L{padded_start}-{padded_end}"] = timestamp
            self._monitored_ids.pop(f"{file_path}::__file__", None)
            return
        self._monitored_ids[f"{file_path}::__file__"] = timestamp

    def _capture_edit(self, file_path: str, *, timestamp: float) -> None:
        old_state = self._file_states.get(file_path)
        new_state = self._refresh_file_state(file_path)
        if old_state is None or new_state is None:
            return
        if old_state.content_hash == new_state.content_hash:
            return

        changed_lines = self._diff_bytes(old_state.source_bytes, new_state.source_bytes, file_path)
        if not changed_lines:
            return

        affected = _chunks_for_diff_lines(new_state.chunks, changed_lines)
        normal_chunks = [chunk for chunk in affected if (chunk.end_line - chunk.start_line + 1) <= _MAX_CHUNK_LINES]
        for chunk in normal_chunks:
            self._monitored_ids[chunk.chunk_id] = timestamp
        if normal_chunks:
            self._monitored_ids.pop(f"{file_path}::__file__", None)

        covered_by_normal: set[int] = set()
        for chunk in normal_chunks:
            covered_by_normal.update(range(chunk.start_line, chunk.end_line + 1))
        uncovered = changed_lines - covered_by_normal
        if uncovered:
            self._add_synthetic_diff(file_path, uncovered, new_state, timestamp)

    def _add_synthetic_diff(
        self,
        file_path: str,
        changed_lines: set[int],
        state: FileState,
        timestamp: float,
    ) -> None:
        old_synthetics = [chunk_id for chunk_id in self._monitored_ids if chunk_id.startswith(f"{file_path}::__diff_L")]
        for chunk_id in old_synthetics:
            del self._monitored_ids[chunk_id]

        total_lines = len(state.source_bytes.decode(errors="replace").splitlines())
        gap = _DIFF_CONTEXT_LINES * 2
        sorted_lines = sorted(changed_lines)
        clusters: list[list[int]] = [[sorted_lines[0]]]
        for line in sorted_lines[1:]:
            if line - clusters[-1][-1] > gap:
                clusters.append([line])
            else:
                clusters[-1].append(line)

        for cluster in clusters:
            start = max(1, min(cluster) - _DIFF_CONTEXT_LINES)
            end = min(total_lines, max(cluster) + _DIFF_CONTEXT_LINES)
            self._monitored_ids[f"{file_path}::__diff_L{start}-{end}"] = timestamp
        self._monitored_ids.pop(f"{file_path}::__file__", None)

    def _ensure_file_state(self, file_path: str) -> FileState | None:
        if file_path in self._file_states:
            return self._file_states[file_path]
        return self._refresh_file_state(file_path)

    def _refresh_file_state(self, file_path: str) -> FileState | None:
        result = self.env.execute(f"cat {shlex.quote(file_path)}")
        if result.get("returncode") != 0:
            return None
        source_bytes = result.get("output", "").encode(errors="replace")
        state = FileState(
            content_hash=hashlib.md5(source_bytes).hexdigest(),
            source_bytes=source_bytes,
            chunks=_parse_python_chunks(file_path, source_bytes),
        )
        self._file_states[file_path] = state
        return state

    @staticmethod
    def _diff_bytes(old_bytes: bytes, new_bytes: bytes, file_path: str) -> set[int]:
        diff = difflib.unified_diff(
            old_bytes.decode(errors="replace").splitlines(keepends=True),
            new_bytes.decode(errors="replace").splitlines(keepends=True),
            fromfile="a/" + file_path,
            tofile="b/" + file_path,
        )
        return _parse_unified_diff_lines("".join(diff)).get(file_path, set())

    def _render_monitored_chunks(self) -> list[WorkspaceBlock]:
        if len(self._monitored_ids) > self.max_monitored_chunks:
            oldest_ids = sorted(self._monitored_ids, key=self._monitored_ids.get)[: len(self._monitored_ids) - self.max_monitored_chunks]
            for chunk_id in oldest_ids:
                del self._monitored_ids[chunk_id]

        blocks: list[WorkspaceBlock] = []
        stale_ids: list[str] = []
        for chunk_id, timestamp in list(self._monitored_ids.items()):
            if chunk_id.endswith("::__file__"):
                file_path = chunk_id.rsplit("::", 1)[0]
                state = self._ensure_file_state(file_path)
                if state is None:
                    stale_ids.append(chunk_id)
                    continue
                all_lines = state.source_bytes.decode(errors="replace").splitlines()
                end_line = min(len(all_lines), self.max_workspace_lines_per_block)
                blocks.append(
                    WorkspaceBlock(
                        file_path=file_path,
                        start_line=1,
                        end_line=end_line,
                        content="\n".join(all_lines[:end_line]),
                        source="file_fallback",
                        timestamp=timestamp,
                    )
                )
                continue

            diff_match = re.match(r"(.+)::__diff_L(\d+)-(\d+)$", chunk_id)
            if diff_match:
                file_path = diff_match.group(1)
                start_line = int(diff_match.group(2))
                end_line = int(diff_match.group(3))
                state = self._ensure_file_state(file_path)
                if state is None:
                    stale_ids.append(chunk_id)
                    continue
                lines = state.source_bytes.decode(errors="replace").splitlines()
                actual_end = min(len(lines), end_line)
                blocks.append(
                    WorkspaceBlock(
                        file_path=file_path,
                        start_line=start_line,
                        end_line=actual_end,
                        content="\n".join(lines[start_line - 1 : actual_end]),
                        source="diff_region",
                        timestamp=timestamp,
                    )
                )
                continue

            file_path = chunk_id.split("::", 1)[0]
            state = self._ensure_file_state(file_path)
            if state is None:
                stale_ids.append(chunk_id)
                continue
            matches = [chunk for chunk in state.chunks if chunk.chunk_id == chunk_id]
            if not matches:
                stale_ids.append(chunk_id)
                continue
            blocks.append(matches[0].to_workspace_block(timestamp=timestamp))

        for chunk_id in stale_ids:
            self._monitored_ids.pop(chunk_id, None)

        blocks = self._deduplicate_blocks(blocks)
        blocks.sort(key=lambda block: (block.file_path, block.start_line))
        return blocks

    @staticmethod
    def _deduplicate_blocks(blocks: list[WorkspaceBlock]) -> list[WorkspaceBlock]:
        if len(blocks) <= 1:
            return blocks
        result: list[WorkspaceBlock] = []
        by_file: dict[str, list[WorkspaceBlock]] = {}
        for block in blocks:
            by_file.setdefault(block.file_path, []).append(block)
        for file_blocks in by_file.values():
            file_blocks.sort(key=lambda block: (block.start_line, -block.end_line))
            kept: list[WorkspaceBlock] = []
            for block in file_blocks:
                if kept and block.start_line >= kept[-1].start_line and block.end_line <= kept[-1].end_line:
                    continue
                kept.append(block)
            result.extend(kept)
        return result

    @staticmethod
    def _render_current_code_workspace(blocks: list[WorkspaceBlock]) -> str:
        if not blocks:
            return "No current code workspace yet."
        return "\n\n".join(
            (
                f'<code_block file="{block.file_path}" '
                f'lines="{block.start_line}-{block.end_line}" '
                f'source="{block.source}">\n'
                f"{block.content}\n"
                f"</code_block>"
            )
            for block in blocks
        )

    @staticmethod
    def _extract_output_text(content: str) -> str:
        match = _OUTPUT_PATTERN.search(content)
        return match.group(1) if match else ""

    @staticmethod
    def _extract_returncode(content: str) -> int | None:
        match = _RETURNCODE_PATTERN.search(content)
        return int(match.group(1)) if match else None

    @staticmethod
    def _extract_files_from_action(action: str) -> list[str]:
        seen: set[str] = set()
        files: list[str] = []
        for match in _FILE_PATH_PATTERN.findall(action):
            if match.startswith("<"):
                continue
            normalized = JanusAgent._normalize_shell_path(match)
            if normalized not in seen:
                seen.add(normalized)
                files.append(normalized)
        return files

    @staticmethod
    def _is_file_modifying_action(action: str) -> bool:
        lowered = action.lower()
        edit_tokens = (
            "write_text(",
            ".write_text(",
            "sed -i",
            "perl -0pi",
            "cat <<",
            "git apply",
            "patch ",
            ".open(\"w\"",
            ".open('w'",
            "open(\"",
            "open('",
        )
        if any(token in lowered for token in edit_tokens):
            return True
        return bool(re.search(r"open\([^)]*,\s*['\"](?:w|a|x|wb|ab|r\+)['\"]", action))
