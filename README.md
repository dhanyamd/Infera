<div align="center">

# INFERA

### Autonomous Scientific Discovery over Epistemic Knowledge Graphs

</div>

---

Modern AI can generate hypotheses, summarize papers, and write code—yet true autonomous scientific discovery remains unsolved because **every conventional agent loop breaks at the exact points where real science gets hard**:

1. **Fragmented Context & Novelty Illusions** — Top-*k* retrieval only sees isolated slices of large research corpora, missing the structural tensions linking distant lines of work. Without full topological visibility and primary-literature reconstruction, agents rediscover established results, build on obsolete assumptions, or treat exiting scripts as evidence without testing what could refute the mechanism.
2. **Self-Grading & Scalar Metric Mirage** — Evaluating research inside the same context that generated it lets agents optimize for the rubric instead of the truth. Collapsing experimental substance, frontier novelty, corpus coverage, and uncertainty calibration into a single scalar score hides quiet regressions in rigor behind higher volume and confident prose.
3. **Accumulating Prompt Drift Instead of Learning** — Without blinded before/after comparisons and falsifiable method updates, multi-round agent loops accumulate uncalibrated heuristics rather than compounding real scientific capability.

**Infera** is built from first principles to close all three gaps simultaneously—pairing **100% DFS topological comprehension** across the entire epistemic graph with **primary-text prior-art reconstruction**, **matched-budget GPU experimentation**, **independent statistical critique**, and an **unreachable, Pareto-reconciled four-axis evaluation plane** where neither discovery nor progress can be faked.

---

## Architecture

```mermaid
flowchart LR
    G0[("Epistemic Graph\n(Before)")] --> EXP["Explorer\nFull-DFS Cluster Topology"]

    subgraph DISCOVERY["Epistemic Discovery Collective"]
        direction LR
        EXP --> SCI["Scientist\nCross-Cluster Synthesis"]
        SCI <-->|"Prior Art & Counter-Evidence"| RES["Researcher\nPrimary Literature"]
        SCI --> PLN["Planner\nDiscriminating Design"]
        PLN --> COD["Coder\nPreflight & Compute"]
        COD --> CRT["Critic\nIndependent Refutation"]
        CRT -->|"Flawed Execution"| COD
        CRT -->|"Flawed Protocol"| PLN
        CRT -->|"Survived"| SCI
    end

    SCI --> G1[("Epistemic Graph\n(After)")]

    subgraph EVAL["Orthogonal Evaluation Plane"]
        direction TB
        REF["Blind Referees\nSubstance · Discovery\nCoverage · Calibration"]
        CHF["Chief Reconciler\nNon-Dominated Method Update"]
        REF --> CHF
    end

    G0 & G1 -->|"Side-Randomized Pair"| REF
    CHF -.->|"Next-Round Method (Revisable)"| SCI
```

---

## What Sets Infera Apart

- **Whole-Graph Topological Comprehension (`atlas.py`, `explorer.py`)** — Instead of RAG heuristics or truncated context windows, Infera partitions connected families and isolated islands directly from graph structure, walks every node and cross-cluster bridge in parallel full-DFS passes, and maps the entire corpus before a single hypothesis is formed.
- **Empirically Grounded Execution Trails (`contracts.py`, `round.py`, `coder.py`)** — Working roles operate under isolated system charters and strict handoff schemas where progress advances strictly from observed tool trails: live external literature checks, core-computation preflight testing, isolated GPU execution, and independent critique over raw code and intermediate states.
- **Unreachable Pareto Evaluation (`graders.py`, `auditor.py`, `chief.py`, `campaign.py`)** — Progress is judged outside the working context on side-randomized `(Left, Right)` graph transitions by four isolated referees (**Substance**, **Discovery**, **Coverage**, **Calibration**), anchored by deterministic row-citation checks and null-pair identity controls (`Auditor`). **Chief** forbids scalar trade-offs—refusing to hide a regression on one standard behind gains on others—and distills round-to-round method updates that each declare a target axis and an observable test that could falsify them.

---

## Research Collective

| Role | Module | Responsibility |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions connected families and islands (`atlas.py`) and runs parallel full-DFS reads across the entire corpus. |
| **Scientist** | `lab/scientist.py` | Turns cross-cluster tensions into falsifiable fronts and integrates only empirical findings that survive independent critique. |
| **Researcher** | `lab/researcher.py` | Reconstructs the external field from complete primary texts, derivations, reference codebases, and errata before compute is spent. |
| **Planner** | `lab/planner.py` | Formulates discriminating protocols calibrated against established domain incumbents under matched compute and parameter budgets. |
| **Coder** | `lab/coder.py` | Inspects live API internals, validates core logic with automated preflight checks, and runs sweeps on local or cloud GPU compute (`sandbox.py`, `modal_exec.py`). |
| **Critic** | `lab/critic.py` | Interrogates raw code, data splits, numerical behavior, and control arms rather than trusting narrative summaries. |
| **Referees & Chief** | `lab/graders.py` · `lab/chief.py` | Scores blinded before/after transitions across four orthogonal standards with null-pair reliability probes (`auditor.py`) and Pareto verdict reconciliation. |

---

## Quickstart

```bash
# Install dependencies
uv sync

# 1. Start a local graph server
uv run python -m trackinizer.server \
  --datadir /tmp/infera_pgdata \
  --port 8837 \
  --no-auth \
  --log-level WARNING

# 2. Launch a discovery campaign
uv run infera \
  --url http://127.0.0.1:8837 \
  --rounds 3 \
  --turns 24 \
  --autonomy sandboxed \
  --workdir workdir_run1
```

Run tests:

```bash
uv run pytest
```

---

## Repository Structure

```text
Infera/
├── AGENTS.md          # Discipline-agnostic experimental & statistical principles
├── pyproject.toml     # Package definition & CLI entrypoints
├── lab/
│   ├── __main__.py    # Campaign CLI (`infera`)
│   ├── campaign.py · round.py · contracts.py
│   ├── explorer.py · scientist.py · researcher.py · planner.py · coder.py · critic.py
│   ├── atlas.py · reader.py · corpus.py
│   ├── graders.py · auditor.py · chief.py · standard.py
│   ├── substance.py · discovery.py · coverage.py · calibration.py
│   ├── tools.py · sandbox.py · modal_exec.py
│   ├── pkg_atlas/     # Package inspection MCP server
│   ├── skills/        # Packaged skills provisioned per turn
│   └── _support/      # CLI adapters & reference fixtures
└── tests/             # Unit, contract, store, MCP & end-to-end tests
```
