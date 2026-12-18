# Infera

Autonomous multi-agent scientific discovery engine operating over epistemic knowledge graphs (`Trackinizer` / `trax`).

Infera coordinates specialized coding-CLI agents — **`Scientist`**, **`Researcher`**, **`Planner`**, **`Coder`**, and **`Critic`** — across full epistemic graphs, backed by scholarly search (**`wesearch`**), live AST/runtime package inspection (**`pkg-atlas`** for **`priml`** and **`configgle`**), isolated local or **Modal GPU** execution sandboxes, and blind before/after evaluation referees (**`Graders`**, **`Auditor`**, **`Chief`**).

---

## Architecture

```text
Infera/
├── AGENTS.md                 # Repository guide & discipline-agnostic scientific protocol
├── pyproject.toml            # Package definition & CLI entrypoints (`infera`, `infera-lab`)
├── lab/
│   ├── __main__.py           # Campaign CLI runner (`infera` / `python -m lab`)
│   ├── campaign.py           # Multi-round campaign loop & self-improving skill evolution
│   ├── round.py              # Wave scheduler & front-closure state machine
│   ├── explorer.py           # Parallel multi-cluster graph comprehension
│   ├── scientist.py          # Hypothesis originator & cross-cluster integrator
│   ├── researcher.py         # External literature & primary-text investigator
│   ├── planner.py            # Experimental protocol, controls & ablation architect
│   ├── coder.py              # Empirical sandbox & GPU experimental engineer
│   ├── critic.py             # Independent methodological & statistical adversary
│   ├── graders.py            # Blind side-randomized before/after referees
│   ├── chief.py              # Pareto dominance reconciler (Substance, Discovery, Coverage, Calibration)
│   ├── auditor.py            # Referee reliability & self-consistency checks
│   ├── reader.py / corpus.py # Live HTTP (`trax`) & materialized offline graph engines
│   ├── tools.py              # Multi-CLI execution bench (`claude`, `sagent`, `gemini`, `codex`)
│   ├── sandbox.py / modal_exec.py # Local subprocess & remote Modal GPU execution
│   ├── pkg_atlas/            # `pkg-atlas` stdio MCP server (`priml` & `configgle` live index)
│   └── skills/               # Packaged skills (`trax`, `priml`, `configgle`) provisioned per turn
└── tests/                    # Full unit, contract, PGlite store, MCP & end-to-end test suite
```

### Integrated Tooling & MCP Servers

- **Epistemic Knowledge Graph (`trackinizer` / `trax`):** Tracks `Issue`, `Belief`, `Paper`, `Experiment`, `CodeChange`, `WebSearch`, `WebResult`, and `AgentSession` nodes with typed provenance edges.
- **Scholarly & Web Discovery (`wesearch`):** Enabled by default (`--wesearch` / `--no-wesearch`). Automatically attached via `wesearch.mcp.server` for `claude` and `gemini`, natively built into `sagent` (`PaperSearch`, `PaperDetails`, `PaperFetch`, `PaperAuthor`, `WebSearch`, `WebFetch`), and importable directly in Python (`import wesearch`).
- **Live Package Atlas (`lab.pkg_atlas`):** Zero-bloat stdio MCP server (`pkg-atlas`) automatically attached to `PLANNER` and `CODER` turns to search, inspect inherited `.Config` schemas, and read source across `priml` and `configgle`.
- **Multi-CLI Runner Support (`lab.tools.Bench`):** Drive campaigns via `--cli claude|sagent|gemini|codex`, with optional dedicated coder routing (`--coder-cli`, `--coder-model`) and dynamic per-turn skill provisioning (no dotfolder clutter in the repository root).

---

## Quickstart

```bash
# Install dependencies
uv sync

# 1. Start a local Trackinizer graph server
uv run python -m trackinizer.server \
  --datadir /tmp/infera_pgdata \
  --port 8837 \
  --no-auth \
  --log-level WARNING

# 2. Launch an autonomous discovery campaign
uv run infera \
  --url http://127.0.0.1:8837 \
  --cli claude \
  --coder-cli sagent \
  --gpu modal \
  --rounds 3 \
  --turns 24 \
  --autonomy sandboxed \
  --workdir workdir_run1
```

You can also run offline against a serialized graph snapshot without booting an HTTP server:

```bash
uv run infera --graph lab/_support/graph_structure.json --rounds 1 --workdir workdir_offline
```

---

## Testing

```bash
uv run pytest
```
