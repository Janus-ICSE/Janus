# Janus Artifact

This directory contains a runnable artifact for the **Janus** paper. Janus is a
context-management method for repository-level coding agents, built on the
principle of **state-process separation**: at each step it reconstructs a stable
context window (task, an endogenous attempt summary, a short recent-interaction
window, and a semantically tracked code workspace) instead of replaying the raw
chat log.

The artifact bundles Janus together with a set of comparison baselines, all on a
single minimal `mini-swe-agent`-style scaffold. This mirrors the paper's protocol:
the agent scaffold and verification loop are fixed, and only the context-management
strategy changes.

![Janus framework overview](docs/framework.png)

Before each model call, Janus renders a stable context window from four modules,
ordered from least to most volatile: a static task anchor, the semantic code
workspace, the historical attempts log, and the recent interaction buffer.

## Layout

```text
artifact/
├── README.md
├── docs/framework.png             # framework overview figure (from the paper)
├── pyproject.toml
└── src/janus/
    ├── cli.py                     # CLI entry point (--agent selects the strategy)
    ├── registry.py                # agent name -> factory + metadata
    ├── core/                      # shared mini-swe-agent scaffold
    │   ├── runtime.py             # DefaultAgent, LocalEnvironment, templates
    │   ├── models.py              # OpenAI-compatible + deterministic models
    │   └── config/mini.yaml       # default config
    └── agents/
        ├── janus.py               # the Janus method (JanusAgent, path W3-R1-S4-O1)
        └── baselines/
            ├── full_history.py    # vanilla full-transcript agent
            ├── truncation.py      # keep last N interactions
            ├── no_recent.py        \
            ├── no_history.py        } internal ablations of Janus
            ├── line_based.py       /
            ├── ext_sum.py         # ExtSum-Same / ExtSum-Cross
            ├── agentdiet.py        \
            ├── llmlingua2.py        } external open-source baselines (use upstream)
            └── mem0.py            /
```

## Dependencies

- Python 3.10+
- `tree_sitter`, `tree_sitter_python`, `jinja2`, `pyyaml`
- optional: `openai` (for the OpenAI-compatible backend)

## Run

```bash
PYTHONPATH=src python -m janus \
  --agent janus \
  --task "Inspect the repository and continue." \
  --model-backend openai \
  --model-name gpt-4o-mini \
  --api-key "$OPENAI_API_KEY" \
  --base-url "https://your-endpoint/v1"
```

Select a different strategy with `--agent`, e.g. `--agent truncation` or
`--agent no-recent`. For `ext-sum-cross`, additionally pass a summarizer model:

```bash
PYTHONPATH=src python -m janus --agent ext-sum-cross \
  --task "..." \
  --model-backend openai --model-name gpt-5 --api-key "$KEY" --base-url "$URL" \
  --summarizer-backend openai --summarizer-model-name gpt-4o \
  --summarizer-api-key "$KEY" --summarizer-base-url "$URL"
```

Model and endpoint can also be set in `src/janus/core/config/mini.yaml` (under
`model.*` and `model.summarizer.*`), or pass a custom file with `--config`.

Save a run for later inspection with `--trajectory-file path.json`. The JSON
records the per-step reconstructed context window and model output, so you can
inspect exactly what Janus fed the model at each step.
