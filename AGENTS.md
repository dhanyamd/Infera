# Infera — Agent & Campaign Guidelines

Infera is an autonomous multi-agent scientific discovery engine operating over epistemic knowledge graphs (`Trackinizer` / `trax`).

## Repository Map

- `lab/` — Core autonomous discovery engine:
  - **Working Agents:** `scientist.py` (hypothesis synthesis & integration), `researcher.py` (external literature & primary-text audit), `planner.py` (experimental design & ablations), `coder.py` (empirical sandbox & GPU execution), `critic.py` (methodological & statistical adversary).
  - **Orchestration & Graph Comprehension:** `campaign.py`, `round.py`, `explorer.py` (parallel multi-cluster comprehension), `reader.py`, `corpus.py`, `atlas.py`, `contracts.py`.
  - **Runtime & Execution:** `tools.py` (CLI runners: `claude`, `sagent`, `gemini`, `codex`), `sandbox.py`, `modal_exec.py`.
  - **Blind Evaluation (isolated from working agents):** `graders.py`, `chief.py`, `auditor.py`, `standard.py`, `substance.py`, `coverage.py`, `discovery.py`, `calibration.py`.
  - **MCP & Packaged Skills:** `lab/pkg_atlas/` (`pkg-atlas` stdio MCP server for live AST/runtime package inspection of `priml` and `configgle`), `lab/skills/` (`trax`, `priml`, `configgle` skills provisioned dynamically into per-turn workspaces).
- `tests/` — Full unit, contract, PGlite store, MCP protocol, and end-to-end campaign test suite (`uv run pytest`).

## Operational Protocol

### 1. Multi-Channel External Discovery & Established Baselines
- **Primary texts and full ecosystem evidence:** Never rely on abstracts or a single preprint server alone. Inspect complete primary derivations, experimental protocols, appendices, reference implementations, datasets, maintained benchmarks, and public replication or errata records.
- **Head-to-head against established domain workhorses:** Benchmark every proposed mechanism directly against the field-proven incumbents practitioners actually deploy alongside recent challengers — never compare exclusively against newer niche variants while omitting standard baselines.

### 2. Controls, Leak Audits & Fair Calibration
- **Null controls and leak audits first:** Whenever early runs show unexpected gains or anomalously beat an unconstrained reference, immediately audit input construction, information or future leakage, ordering assumptions, and isolated structural components rather than tuning hyperparameters blindly.
- **Balanced evaluation partitions:** Verify deterministic, stratified, or algebraic split rules explicitly so target distributions stay balanced across training and evaluation sets without unintended bias or label inversion.
- **Per-regime baseline calibration:** Run a fast single-trial scale or learning-rate calibration sweep for every competing baseline in each target regime prior to multi-seed evaluation so no baseline is handicapped by defaults transferred from another method family.
- **Clean auxiliary anchors:** Anchor auxiliary estimators or objectives strictly on verified reference observations rather than rejected negatives, separating base-rate bias from conditional signal.

### 3. Boundary Stressing, Resource Parity & Statistical Rigor
- **Stress beyond nominal regimes:** Push evaluations past comfortable nominal settings — testing capacity ceilings, extended horizons, extreme load or selection regimes, degraded precision or measurement noise, and realistic deployment constraints (zero-modification drop-in vs. lightweight adaptation).
- **Byte-for-byte resource parity & transparent ablations:** Account for every auxiliary parameter, state tensor, and compute overhead within matched budgets; confirm primary claims across paired multi-seed trials (`N >= 6`) using two-sided statistical tests; and report null, negative, or non-essential ablations alongside positive results.
