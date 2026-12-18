# Infera

**Autonomous multi-agent scientific discovery over epistemic knowledge graphs.**

Infera orchestrates a specialized team of research agents — **Explorer**, **Scientist**, **Researcher**, **Planner**, **Coder**, and **Critic** — to map large knowledge graphs, surface open questions, verify prior art, design and execute computational experiments, audit findings, and update the graph with traceable provenance.

---

## System Flow

```mermaid
flowchart LR
    G0[("Knowledge Graph\n(Before)")] --> EXP["Explorer"]
    EXP --> SCI["Scientist"]
    SCI --> RES["Researcher"]
    RES --> PLN["Planner"]
    PLN --> COD["Coder"]
    COD --> CRT["Critic"]
    CRT -->|"Revise"| COD
    CRT -->|"Cleared"| SCI
    SCI --> G1[("Knowledge Graph\n(After)")]
    G0 & G1 --> EVAL["Independent\nEvaluation"]
```

---

## Multi-Agent Architecture

### Discovery Collective

| Agent | Module | Responsibility |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions the knowledge graph and runs parallel comprehension passes across clusters. |
| **Scientist** | `lab/scientist.py` | Synthesizes open fronts from the mapped graph and integrates verified results back in. |
| **Researcher** | `lab/researcher.py` | Audits hypotheses against external literature, reference implementations, and benchmarks. |
| **Planner** | `lab/planner.py` | Designs falsifiable experimental protocols, baselines, controls, and statistical criteria. |
| **Coder** | `lab/coder.py` | Verifies dependencies, executes experiments in isolated environments, and records outputs. |
| **Critic** | `lab/critic.py` | Independently audits executed code, methodology, and results before integration. |

### Evaluation Layer

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Referees** | `lab/graders.py` | Independent before/after evaluation across **Substance**, **Discovery**, **Coverage**, and **Calibration** (`substance.py`, `discovery.py`, `coverage.py`, `calibration.py`). |
| **Auditor** | `lab/auditor.py` | Verifies referee reliability and consistency across rounds. |
| **Chief** | `lab/chief.py` | Reconciles per-axis verdicts and summarizes round-level progress. |

---

## Repository Structure

```text
Infera/
├── AGENTS.md                 # Repository guide & discipline-agnostic scientific protocol
├── README.md                 # System overview, flow diagram & agent map
├── pyproject.toml            # Package metadata, dependencies & CLI entrypoints
├── lab/                      # Core autonomous discovery engine
│   ├── __init__.py
│   ├── __main__.py           # Campaign CLI entrypoint (`infera` / `python -m lab`)
│   ├── campaign.py           # Multi-round campaign orchestrator
│   ├── round.py              # Round scheduler & turn routing
│   ├── contracts.py          # Typed report contracts & role registry
│   ├── atlas.py              # Graph clustering & partition indexing
│   ├── reader.py             # Live & snapshot graph reader
│   ├── corpus.py             # Local corpus query CLI (`graph.py`)
│   ├── explorer.py           # Parallel multi-cluster graph comprehension
│   ├── scientist.py          # Hypothesis synthesis & integration agent
│   ├── researcher.py         # External literature & prior-art agent
│   ├── planner.py            # Experimental design agent
│   ├── coder.py              # Sandbox execution & engineering agent
│   ├── critic.py             # Independent methodological audit agent
│   ├── standard.py           # Evaluation standard registry
│   ├── substance.py          # Substance evaluation metric
│   ├── discovery.py          # Discovery evaluation metric
│   ├── coverage.py           # Coverage evaluation metric
│   ├── calibration.py        # Calibration evaluation metric
│   ├── graders.py            # Independent before/after evaluators
│   ├── auditor.py            # Evaluator reliability auditor
│   ├── chief.py              # Verdict reconciler
│   ├── tools.py              # Multi-CLI agent execution bench & MCP/skill wiring
│   ├── sandbox.py            # Isolated command & container sandbox
│   ├── modal_exec.py         # Remote cloud GPU execution bridge
│   ├── pkg_atlas/            # Live Python package inspection MCP server
│   ├── skills/               # Packaged agent skills
│   └── _support/             # Runtime adapters & reference fixtures
└── tests/                    # Unit, contract, store, MCP & end-to-end test suite
    ├── conftest.py
    ├── system_test.py
    ├── round_test.py
    ├── campaign_test.py
    ├── explorer_test.py
    ├── reader_test.py
    ├── corpus_test.py
    ├── scientist_test.py
    ├── researcher_test.py
    ├── planner_test.py
    ├── coder_test.py
    ├── critic_test.py
    ├── graders_test.py
    ├── auditor_test.py
    ├── standard_test.py
    ├── contracts_test.py
    ├── pkg_atlas_test.py
    ├── sandbox_test.py
    └── endtoend_test.py
```
