<div align="center">

# INFERA

### Autonomous Scientific Discovery over Epistemic Knowledge Graphs

</div>

---
Autonomous scientific discovery fails whenever a system lowers its own bar faster than it advances the science.

As research corpora grow into thousands of interdependent claims, papers, experiments, and code revisions, conventional agent loops hit two fundamental limits:

1. **Myopic Discovery & Unchallenged Results** : Agents retrieving local text fragments miss structural contradictions bridging distant lines of work, mistake rediscovered literature (*known to whom?*) for new insight, and accept experiments simply because scripts terminated without testing what could refute the underlying mechanism.
2. **Scalar Illusion & Self-Referential Progress** : Systems that summarize progress into a single score—or evaluate outputs inside the same context where agents generate them allow gains in volume or confident prose to mask regressions in evidence, calibration, or experimental rigor.

**Infera** is designed from first principles as the first unified autonomous research architecture where neither discovery nor progress can be faked: prior systems rely on local retrieval slices, self-graded proxy runs, or scalar benchmark averages, whereas every round in Infera begins with full topological comprehension of the entire epistemic graph, drives hypotheses through external primary-literature reconstruction, matched-budget GPU experimentation, and independent critique, and measures genuine scientific climb through an unreachable, non-dominated four-axis evaluation plane.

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

## Why Infera Works

- **100% Topological Visibility Before Hypothesis Generation (`atlas.py`, `explorer.py`):** Rather than cherry-picking retrieved chunks, Infera partitions the graph purely from its own connected families and islands, walks every node and cross-cluster edge in full DFS order across parallel readers, and delivers a complete structural map so distant contradictions surface naturally.
- **Role Isolation & Typed Execution Trails (`contracts.py`, `round.py`, `coder.py`):** Working roles carry standing charters isolated in system prompts, exchange strict schemas, and route progress strictly from observed tool trails—combining live external literature inspection, core-computation preflight checks, GPU sandbox execution, and independent critique of raw code and intermediate outputs.
- **Blind, Non-Dominated Evaluation (`graders.py`, `auditor.py`, `chief.py`, `campaign.py`):** Four isolated referees evaluate side-randomized `(Left, Right)` graph transitions across **Substance**, **Discovery**, **Coverage**, and **Calibration**, backed by deterministic row-citation checks and null-pair identity controls (`Auditor`). **Chief** forbids scalar averaging—refusing to hide a regression on one standard behind gains on three others—and carries forward explicit, falsifiable method updates naming both the target axis and the measurement that settles whether they worked.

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
