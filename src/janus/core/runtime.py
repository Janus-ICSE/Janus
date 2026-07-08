from __future__ import annotations

import copy
import os
import platform
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

from jinja2 import StrictUndefined, Template


DEFAULT_SYSTEM_TEMPLATE = """You are a helpful assistant that can interact with a computer.

Your response must contain exactly one bash code block.
Include a THOUGHT section before your command.
"""

DEFAULT_INSTANCE_TEMPLATE = """Please solve this issue: {{task}}

You can execute bash commands and edit files to implement the necessary changes.

## Recommended Workflow

1. Inspect the repository and identify relevant files
2. Read the relevant code and understand the current behavior
3. Make the necessary changes
4. Run focused commands to verify your progress when useful
5. Finish by issuing `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as a standalone command

## Important Rules

1. Every response must contain exactly one bash action
2. The action must be enclosed in triple backticks
3. Directory or environment variable changes are not persistent between steps, so include them directly in the command when needed

<system_information>
{{system}} {{release}} {{version}} {{machine}}
</system_information>
"""

DEFAULT_ACTION_OBSERVATION_TEMPLATE = """<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}"""

DEFAULT_FORMAT_ERROR_TEMPLATE = """Please always provide exactly one bash action in triple backticks. Found {{actions|length}} actions.

Format the response like this:

THOUGHT: explain the next step

```bash
<action>
```
"""

DEFAULT_TIMEOUT_TEMPLATE = """The last command <command>{{action['action']}}</command> timed out and was killed.

{% if output | length < 10000 -%}
<output>
{{output}}
</output>
{%- else -%}
<warning>Output was too long and has been truncated.</warning>
<output_head>
{{ output[:5000] }}
</output_head>
<elided_chars>{{ output | length - 10000 }} characters elided</elided_chars>
<output_tail>
{{ output[-5000:] }}
</output_tail>
{%- endif %}
Please try another command and avoid interactive input.
"""


@dataclass(slots=True)
class AgentConfig:
    system_template: str = DEFAULT_SYSTEM_TEMPLATE
    instance_template: str = DEFAULT_INSTANCE_TEMPLATE
    timeout_template: str = DEFAULT_TIMEOUT_TEMPLATE
    format_error_template: str = DEFAULT_FORMAT_ERROR_TEMPLATE
    action_observation_template: str = DEFAULT_ACTION_OBSERVATION_TEMPLATE
    action_regex: str = r"```bash\s*\n(.*?)\n```"
    step_limit: int = 0
    cost_limit: float = 0.0


@dataclass(slots=True)
class LocalEnvironment:
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    timeout: int = 30

    def execute(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        resolved_cwd = cwd or self.cwd or os.getcwd()
        result = subprocess.run(
            command,
            shell=True,
            text=True,
            cwd=resolved_cwd,
            env=os.environ | self.env,
            timeout=timeout or self.timeout,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {"output": result.stdout, "returncode": result.returncode}

    def get_template_vars(self) -> dict[str, Any]:
        return {
            "cwd": self.cwd or os.getcwd(),
            "timeout": self.timeout,
            **platform.uname()._asdict(),
        }


@dataclass(slots=True)
class DeterministicModel:
    outputs: list[str]
    cost_per_call: float = 1.0
    cost: float = field(init=False, default=0.0)
    n_calls: int = field(init=False, default=0)
    _index: int = field(init=False, default=-1)

    def __post_init__(self) -> None:
        self.cost = 0.0
        self.n_calls = 0
        self._index = -1

    def query(self, messages: list[dict[str, str]], **_: Any) -> dict[str, str]:
        del messages
        self._index += 1
        self.n_calls += 1
        self.cost += self.cost_per_call
        return {"content": self.outputs[self._index]}

    @staticmethod
    def get_template_vars() -> dict[str, Any]:
        return {}


class NonTerminatingException(Exception):
    pass


class FormatError(NonTerminatingException):
    pass


class ExecutionTimeoutError(NonTerminatingException):
    pass


class TerminatingException(Exception):
    pass


class Submitted(TerminatingException):
    pass


class LimitsExceeded(TerminatingException):
    pass


class DefaultAgent:
    def __init__(
        self,
        *,
        model: Any,
        env: Any,
        config: AgentConfig | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.config = config or AgentConfig()
        self.messages: list[dict[str, Any]] = []
        self.trajectory: list[dict[str, Any]] = []
        self.extra_template_vars: dict[str, Any] = {}

    def render_template(self, template: str, **kwargs: Any) -> str:
        template_vars = {}
        if hasattr(self.env, 'get_template_vars'):
            template_vars.update(self.env.get_template_vars())
        if hasattr(self.model, 'get_template_vars'):
            template_vars.update(self.model.get_template_vars())
        template_vars.update(self.extra_template_vars)
        template_vars.update(kwargs)
        return Template(template, undefined=StrictUndefined).render(**template_vars)

    def add_message(self, role: str, content: str, **kwargs: Any) -> None:
        self.messages.append({"role": role, "content": content, "timestamp": time.time(), **kwargs})

    def run(self, task: str, **kwargs: Any) -> tuple[str, str]:
        self.extra_template_vars = {"task": task, **kwargs}
        self.messages = []
        self.trajectory = []
        self.add_message("system", self.render_template(self.config.system_template))
        self.add_message("user", self.render_template(self.config.instance_template))
        while True:
            try:
                self.step()
            except NonTerminatingException as exc:
                self.add_message("user", str(exc))
            except TerminatingException as exc:
                self.add_message("user", str(exc))
                return type(exc).__name__, str(exc)

    def step(self) -> dict[str, Any]:
        return self.get_observation(self.query())

    def query(self) -> dict[str, Any]:
        if 0 < self.config.step_limit <= self.model.n_calls or 0 < self.config.cost_limit <= self.model.cost:
            raise LimitsExceeded("Agent reached step/cost limit.")
        llm_input = copy.deepcopy(self.messages)
        response = self.model.query(self.messages)
        self.trajectory.append(
            {
                "step": len(self.trajectory),
                "timestamp": time.time(),
                "llm_input": llm_input,
                "llm_output": copy.deepcopy(response),
            }
        )
        self.add_message("assistant", **response)
        return response

    def get_observation(self, response: dict[str, Any]) -> dict[str, Any]:
        output = self.execute_action(self.parse_action(response))
        observation = self.render_template(self.config.action_observation_template, output=output)
        self.add_message("user", observation)
        return output

    def parse_action(self, response: dict[str, Any]) -> dict[str, Any]:
        actions = re.findall(self.config.action_regex, response["content"], re.DOTALL)
        if len(actions) != 1:
            raise FormatError(self.render_template(self.config.format_error_template, actions=actions))
        return {"action": actions[0].strip(), **response}

    def execute_action(self, action: dict[str, Any]) -> dict[str, Any]:
        try:
            output = self.env.execute(action["action"])
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            text = exc.output.decode("utf-8", errors="replace") if getattr(exc, "output", None) else ""
            raise ExecutionTimeoutError(self.render_template(self.config.timeout_template, action=action, output=text)) from exc
        self.has_finished(output)
        return output | {"action": action["action"]}

    def has_finished(self, output: dict[str, Any]) -> None:
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() in {"MINI_SWE_AGENT_FINAL_OUTPUT", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}:
            raise Submitted("".join(lines[1:]))
