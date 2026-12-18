# Infera

Autonomous multi-agent scientific discovery engine (`Scientist`, `Researcher`, `Planner`, `Coder`, `Critic`, and independent `Auditor`/`Graders`) operating over epistemic knowledge graphs (`Trackinizer` / `trax`).

## Quickstart

```bash
uv sync

# 1. Start a clean local Trackinizer graph server
uv run python -m trackinizer.server --datadir /tmp/infera_pgdata --port 8837 --no-auth --log-level WARNING

# 2. Run an autonomous discovery campaign (Claude, Gemini/Sagent, or Codex + optional Modal GPUs)
uv run python -m lab \
  --url http://127.0.0.1:8837 \
  --cli claude \
  --coder-cli claude \
  --gpu modal \
  --rounds 3 \
  --turns 18 \
  --autonomy sandboxed \
  --workdir workdir_run1
```

## Running Tests

```bash
uv run pytest lab/ -q
```
