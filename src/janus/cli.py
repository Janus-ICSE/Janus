from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from janus.core.models import OpenAIChatModel, load_deterministic_outputs
from janus.core.runtime import AgentConfig, LocalEnvironment
from janus.registry import describe_agents, get_spec

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / 'core' / 'config' / 'mini.yaml'


def _parse_env_assignments(values: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in values:
        if '=' not in item:
            raise ValueError(f"Invalid --env value: {item!r}. Expected KEY=VALUE.")
        key, value = item.split('=', 1)
        env[key] = value
    return env


def _load_config(path: str | None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    return payload or {}


def _resolve(cli_value: Any, config_value: Any, default: Any) -> Any:
    if cli_value is not None:
        return cli_value
    if config_value is not None:
        return config_value
    return default


def _build_model(
    *,
    backend: str,
    outputs_file: str | None,
    model_name: str | None,
    api_key: str | None,
    base_url: str | None,
    temperature: float,
    max_tokens: int | None,
) -> Any:
    if backend == 'deterministic':
        if not outputs_file:
            raise ValueError('An outputs file is required when using the deterministic backend.')
        from janus.core.runtime import DeterministicModel

        return DeterministicModel(outputs=load_deterministic_outputs(outputs_file))

    if not model_name:
        raise ValueError('A model name is required when using the openai backend.')

    return OpenAIChatModel(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _save_run(
    path: str | None,
    *,
    agent: Any,
    agent_name: str,
    task: str,
    backend: str,
    model_name: str | None,
    exit_status: str,
    result: str,
) -> None:
    if not path:
        return
    payload: dict[str, Any] = {
        'agent': agent_name,
        'task': task,
        'exit_status': exit_status,
        'result': result,
        'model_backend': backend,
        'model_name': model_name,
        'messages': agent.messages,
        'trajectory': agent.trajectory,
    }
    if hasattr(agent, 'get_stable_context_summary'):
        payload['stable_context_summary'] = agent.get_stable_context_summary()
    Path(path).write_text(json.dumps(payload, indent=2), encoding='utf-8')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run a Janus-family agent with a minimal mini-swe-agent scaffold.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Available agents:\n' + describe_agents(),
    )
    parser.add_argument('--task', help='Task or issue description for the agent.')
    parser.add_argument('--agent', help='Which agent/strategy to run (default: janus).')
    parser.add_argument('--list-agents', action='store_true', help='List available agents and exit.')
    parser.add_argument('--config', help='Path to a mini-swe-agent style YAML config file.')
    parser.add_argument('--cwd', help='Working directory used by the local environment.')
    parser.add_argument('--timeout', type=int, help='Per-command timeout in seconds.')
    parser.add_argument('--step-limit', type=int, help='Maximum number of model calls. 0 disables the limit.')
    parser.add_argument('--cost-limit', type=float, help='Maximum model cost. 0 disables the limit.')
    parser.add_argument('--env', action='append', default=[], help='Extra environment variable assignment in KEY=VALUE form.')
    parser.add_argument('--model-backend', choices=['deterministic', 'openai'], help='Model backend to use.')
    parser.add_argument('--outputs-file', help='JSON file containing scripted model outputs for deterministic runs.')
    parser.add_argument('--model-name', help='Model name for the OpenAI-compatible backend.')
    parser.add_argument('--api-key', help='API key for the OpenAI-compatible backend.')
    parser.add_argument('--base-url', help='Base URL for an OpenAI-compatible endpoint.')
    parser.add_argument('--temperature', type=float, help='Sampling temperature for the OpenAI-compatible backend.')
    parser.add_argument('--max-tokens', type=int, help='Maximum output tokens for the OpenAI-compatible backend.')
    parser.add_argument('--summarizer-backend', choices=['deterministic', 'openai'], help='Backend for the external summarizer (ext-sum-cross).')
    parser.add_argument('--summarizer-model-name', help='Model name for the external summarizer.')
    parser.add_argument('--summarizer-api-key', help='API key for the external summarizer.')
    parser.add_argument('--summarizer-base-url', help='Base URL for the external summarizer.')
    parser.add_argument('--summarizer-outputs-file', help='Scripted outputs for a deterministic summarizer.')
    parser.add_argument('--trajectory-file', help='Optional path to save the run trajectory JSON.')
    parser.add_argument('--print-summary', action='store_true', help='Print the stable-context summary after the run (Janus-family only).')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_agents:
        print('Available agents:')
        print(describe_agents())
        return 0

    if not args.task:
        parser.error('--task is required (unless --list-agents is used).')

    config = _load_config(args.config)
    default_agent_config = AgentConfig()

    agent_section = config.get('agent', {})
    environment_section = config.get('environment', {})
    model_section = config.get('model', {})
    summarizer_section = model_section.get('summarizer', {}) or {}

    agent_name = _resolve(args.agent, agent_section.get('name'), 'janus')
    try:
        spec = get_spec(agent_name)
    except KeyError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    cwd = _resolve(args.cwd, environment_section.get('cwd'), '.')
    timeout = int(_resolve(args.timeout, environment_section.get('timeout'), 30))
    step_limit = int(float(_resolve(args.step_limit, agent_section.get('step_limit'), 0)))
    cost_limit = float(_resolve(args.cost_limit, agent_section.get('cost_limit'), 0.0))
    backend = _resolve(args.model_backend, model_section.get('backend'), 'deterministic')
    outputs_file = _resolve(args.outputs_file, model_section.get('outputs_file'), None)
    model_name = _resolve(args.model_name, model_section.get('model_name'), None)
    api_key = _resolve(args.api_key, model_section.get('api_key'), None)
    base_url = _resolve(args.base_url, model_section.get('base_url'), None)
    temperature = float(_resolve(args.temperature, model_section.get('temperature'), 0.0))
    max_tokens = _resolve(args.max_tokens, model_section.get('max_tokens'), None)

    env_vars = dict(environment_section.get('env', {}))
    env_vars.update(_parse_env_assignments(args.env))

    agent_config = AgentConfig(
        system_template=agent_section.get('system_template', default_agent_config.system_template),
        instance_template=agent_section.get('instance_template', default_agent_config.instance_template),
        timeout_template=agent_section.get('timeout_template', default_agent_config.timeout_template),
        format_error_template=agent_section.get('format_error_template', default_agent_config.format_error_template),
        action_observation_template=agent_section.get('action_observation_template', default_agent_config.action_observation_template),
        action_regex=agent_section.get('action_regex', default_agent_config.action_regex),
        step_limit=step_limit,
        cost_limit=cost_limit,
    )

    try:
        model = _build_model(
            backend=backend,
            outputs_file=outputs_file,
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        summarizer = None
        summarizer_requested = any(
            [args.summarizer_backend, args.summarizer_model_name, args.summarizer_outputs_file, summarizer_section]
        )
        if spec.needs_summarizer or summarizer_requested:
            summarizer = _build_model(
                backend=_resolve(args.summarizer_backend, summarizer_section.get('backend'), backend),
                outputs_file=_resolve(args.summarizer_outputs_file, summarizer_section.get('outputs_file'), None),
                model_name=_resolve(args.summarizer_model_name, summarizer_section.get('model_name'), None),
                api_key=_resolve(args.summarizer_api_key, summarizer_section.get('api_key'), None),
                base_url=_resolve(args.summarizer_base_url, summarizer_section.get('base_url'), None),
                temperature=float(_resolve(None, summarizer_section.get('temperature'), 0.0)),
                max_tokens=_resolve(None, summarizer_section.get('max_tokens'), None),
            )

        env = LocalEnvironment(cwd=cwd, env=env_vars, timeout=timeout)
        agent = spec.factory(model=model, env=env, config=agent_config, summarizer=summarizer)
        exit_status, result = agent.run(args.task)
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    _save_run(
        args.trajectory_file,
        agent=agent,
        agent_name=spec.name,
        task=args.task,
        backend=backend,
        model_name=model_name,
        exit_status=exit_status,
        result=result,
    )
    print(f'Agent: {spec.name}')
    print(f'Exit status: {exit_status}')
    if result:
        print(result, end='' if result.endswith('\n') else '\n')
    if args.print_summary and hasattr(agent, 'get_stable_context_summary'):
        print(json.dumps(agent.get_stable_context_summary(), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
