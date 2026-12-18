<div align="center">

# INFERA

### Autonomous Scientific Discovery over Epistemic Knowledge Graphs

</div>

---

Modern AI can generate hypotheses, summarize papers, and write code yet true autonomous scientific discovery remains unsolved because every conventional agent loop breaks at the exact points where real science gets hard:

1. **Fragmented Context & Novelty Illusions** : Top-k retrieval only sees isolated slices of large research corpora, missing the structural tensions linking distant lines of work. Without full topological visibility and primary-literature reconstruction, agents rediscover established results, build on obsolete assumptions, or treat exiting scripts as evidence without testing what could refute the mechanism.
2. **Self-Grading & Scalar Metric Mirage** : Evaluating research inside the same context that generated it lets agents optimize for the rubric instead of the truth. Collapsing experimental substance, frontier novelty, corpus coverage, and uncertainty calibration into a single scalar score hides quiet regressions in rigor behind higher volume and confident prose.
3. **Accumulating Prompt Drift Instead of Learning** : Without blinded before/after comparisons and falsifiable method updates, multi-round agent loops accumulate uncalibrated heuristics rather than compounding real scientific capability.

Infera is built from first principles to close all three gaps uniting full-graph topological comprehension to surface hidden cross-cluster reasoning, deep primary-literature reasoning, matched-budget GPU experimentation, and rigorous multi-perspective critique to turn fragmented evidence into genuine frontier breakthroughs.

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

- **Whole-Graph Topological Comprehension (`atlas.py`, `explorer.py`)** : Instead of RAG heuristics or truncated context windows, Infera partitions connected families and isolated islands directly from graph structure, walks every node and cross-cluster bridge in parallel full-DFS passes, and maps the entire corpus before a single hypothesis is formed.
- **Empirically Grounded Execution Trails (`contracts.py`, `round.py`, `coder.py`)** : Working roles operate under isolated system charters and strict handoff schemas where progress advances strictly from observed tool trails: live external literature checks, core computation preflight testing, isolated GPU execution, and independent critique over raw code and intermediate states.
- **Orthogonal Scientific Standards (`substance.py`, `discovery.py`, `coverage.py`, `calibration.py`)** : Rather than collapsing science into a single tunable score, Infera isolates four irreducible properties: Substance(the capacity to be wrong claims that commit to explicit refuting states rather than hedged prose true under any outcome), Discovery(removing real uncertaintycross-cluster insights separated from live rivals by discriminating experiments, never unrun ideas or copied literature), Coverage(the map against the external territory measuring internal claims against the outside field so tidy closed bubbles cannot mistake rediscovery for progress), Calibration(knowing what to lean on graduated confidence anchored to independent evidence rather than uniform overclaiming). A gain on one never compensates for a regression on another.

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
├── AGENTS.md                   # Repository map & discipline-agnostic scientific protocol
├── README.md                   # System overview, architecture & agent specifications
├── pyproject.toml              # Package metadata, dependencies & CLI entrypoints
├── lab/                        # Core autonomous discovery engine
│   ├── __init__.py
│   ├── __main__.py             # Campaign CLI runner (`infera` / `python -m lab`)
│   ├── campaign.py             # Multi-round orchestration & method evolution
│   ├── round.py                # Concurrent wavefront scheduler & closure tracking
│   ├── contracts.py            # Typed handoff schemas, role registry & isolation guards
│   ├── atlas.py                # Connected component & island graph partitioning
│   ├── reader.py               # Live HTTP & snapshot graph reader + DFS renderer
│   ├── corpus.py               # Materialized local graph traversal & path query engine (`graph.py`)
│   ├── explorer.py             # Parallel multi-cluster full-DFS comprehension engine
│   ├── scientist.py            # Cross-cluster synthesis & belief integration agent
│   ├── researcher.py           # Primary literature, prior-art & benchmark agent
│   ├── planner.py              # Experimental design, baseline & control architect
│   ├── coder.py                # API grounding, preflight checks & compute engineer
│   ├── critic.py               # Independent statistical & code adversary
│   ├── standard.py             # Versioned four-axis scientific standard registry
│   ├── substance.py            # Falsifiability & empirical commitment standard
│   ├── discovery.py            # Consequential insight & rival-separation standard
│   ├── coverage.py             # External field & prior-art coverage standard
│   ├── calibration.py          # Confidence-to-evidence alignment standard
│   ├── graders.py              # Blind, side-randomized referees & citation checks
│   ├── auditor.py              # Referee reliability, flip-rate & null-pair auditor
│   ├── chief.py                # Non-dominated verdict reconciler & lesson synthesizer
│   ├── tools.py                # Multi-CLI execution bench & dynamic workspace wiring
│   ├── sandbox.py              # Isolated command & container execution sandbox
│   ├── modal_exec.py           # Remote cloud GPU compute bridge
│   ├── pkg_atlas/              # Live AST & runtime MRO package inspection MCP server
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── indexer.py          # AST + runtime config & symbol indexer with cache
│   │   ├── models.py           # Typed inspection & search models
│   │   └── server.py           # Zero-$defs stdio MCP server (`pkg-atlas`)
│   ├── skills/                 # Packaged domain skills provisioned dynamically per turn
│   └── _support/               # CLI adapters & offline reference graph fixtures
└── tests/                      # Full unit, contract, database, MCP & end-to-end suite
    ├── conftest.py             # Shared embedded database fixtures
    ├── system_test.py          # Cross-role charter, schema, routing & firewall invariants
    ├── main_test.py            # CLI parsing & entrypoint tests
    ├── campaign_test.py        # Multi-round progression, quota-wall & carryover tests
    ├── round_test.py           # Wavefront scheduling, repair & closure ledger tests
    ├── contracts_test.py       # Envelope validation & role discovery tests
    ├── atlas_test.py           # Cluster partitioning & island decomposition tests
    ├── reader_test.py          # Snapshot, rendering & DFS cluster ordering tests
    ├── corpus_test.py          # Local graph query & traversal tests
    ├── explorer_test.py        # Multi-cluster comprehension & coverage tests
    ├── scientist_test.py       # Scientist charter & epistemic edge tests
    ├── researcher_test.py      # Researcher charter & external lookup tests
    ├── planner_test.py         # Planner charter & experimental design tests
    ├── coder_test.py           # Preflight check, crash handling & review routing tests
    ├── critic_test.py          # Critic charter & objection/clearance tests
    ├── graders_test.py         # Side-randomization & citation check tests
    ├── auditor_test.py         # Reliability, position-bias & null-pair audit tests
    ├── standard_test.py        # Metric vocabulary & fingerprint tests
    ├── pkg_atlas_test.py       # Indexer & live stdio MCP roundtrip tests
    ├── sandbox_test.py         # Sandbox isolation & timeout tests
    ├── sagent_adapter_test.py  # Adapter routing, skill provisioning & MCP tests
    └── endtoend_test.py        # Full multi-turn discovery round integration tests
```
