from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class OpenAIChatModel:
    model_name: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    cost: float = field(init=False, default=0.0)
    n_calls: int = field(init=False, default=0)
    prompt_tokens: int = field(init=False, default=0)
    completion_tokens: int = field(init=False, default=0)
    cached_prompt_tokens: int = field(init=False, default=0)
    last_usage: dict[str, Any] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.cost = 0.0
        self.n_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_prompt_tokens = 0
        self.last_usage = {}

    def query(self, messages: list[dict[str, str]], **_: Any) -> dict[str, Any]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI backend requires the `openai` package. Install it first, "
                "or use the deterministic backend for scripted runs."
            ) from exc

        client_kwargs: dict[str, Any] = {}
        if self.api_key:
            client_kwargs['api_key'] = self.api_key
        if self.base_url:
            client_kwargs['base_url'] = self.base_url
        client = OpenAI(**client_kwargs)

        request: dict[str, Any] = {
            'model': self.model_name,
            'messages': [{'role': item['role'], 'content': item['content']} for item in messages],
        }
        if self.max_tokens is not None:
            request['max_tokens'] = self.max_tokens
        if self.temperature is not None:
            request['temperature'] = self.temperature

        response = client.chat.completions.create(**request)
        self.n_calls += 1
        content = response.choices[0].message.content or ''

        usage_payload: dict[str, Any] = {}
        usage = getattr(response, 'usage', None)
        if usage is not None:
            prompt_tokens = int(getattr(usage, 'prompt_tokens', 0) or 0)
            completion_tokens = int(getattr(usage, 'completion_tokens', 0) or 0)
            total_tokens = int(getattr(usage, 'total_tokens', prompt_tokens + completion_tokens) or 0)
            cached_tokens = 0
            details = getattr(usage, 'prompt_tokens_details', None)
            if details is not None:
                cached_tokens = int(getattr(details, 'cached_tokens', 0) or 0)
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cached_prompt_tokens += cached_tokens
            usage_payload = {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
                'cached_prompt_tokens': cached_tokens,
                'uncached_prompt_tokens': max(0, prompt_tokens - cached_tokens),
                'noncached_total_tokens': max(0, prompt_tokens - cached_tokens) + completion_tokens,
            }
        self.last_usage = usage_payload
        return {'content': content, 'usage': usage_payload}

    def get_template_vars(self) -> dict[str, Any]:
        return {'model_name': self.model_name}


def load_deterministic_outputs(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get('outputs'), list):
        outputs = payload['outputs']
        if all(isinstance(item, str) for item in outputs):
            return outputs
    raise ValueError("Deterministic outputs file must be a JSON string list or {'outputs': [...]} object.")
