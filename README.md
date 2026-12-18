# Infera

**Autonomous multi-agent scientific discovery over structured epistemic knowledge graphs.**

Infera orchestrates a closed-loop research collective — **Explorer**, **Scientist**, **Researcher**, **Planner**, **Coder**, and **Critic** — that reads an entire knowledge graph of questions, beliefs, papers, code changes, and experiments; identifies unresolved contradictions and frontier hypotheses; grounds them against external primary literature; designs and executes falsifiable computational experiments; subjects every result to adversarial audit; and integrates surviving findings back into the graph with full provenance.

An architectural firewall separates **discovery** from **evaluation**: working agents never see the grading rubric, and downstream **Referees**, **Auditor**, and **Chief** judge blind, side-randomized before/after graph snapshots without ever writing back into the corpus they evaluate.

---

## System Flow

### 1. End-to-End Campaign Lifecycle

```mermaid
flowchart TD
    G0[("Epistemic Knowledge Graph\n(Snapshot Before Round N)")] --> EXP["Explorer\nParallel Multi-Cluster Comprehension"]
    EXP -->|"Full Cluster Map +\nMaterialized Local Corpus"| SCI_OPEN["Scientist (Opening)\nCross-Cluster Synthesis & Sealed Fronts"]

    subgraph ROUND["Autonomous Discovery Round (Concurrent Wave Scheduler)"]
        direction TB
        SCI_OPEN -->|"Seals Falsifiable Issues"| RES["Researcher\nExternal Primary Literature & Prior-Art Audit"]
        RES -->|"Novelty, Baselines &\nCounter-Evidence"| PLN["Planner\nExperimental Design, Null Controls & Matched Budgets"]
        PLN -->|"Sealed Protocol &\nRefutation Criteria"| COD["Coder\nLibrary/API Verification, Preflight Check & Empirical Execution"]
        COD -->|"Executed Code, Raw Logs &\nReproducible Artifacts"| CRT["Critic\nAdversarial Code, Leak & Statistical Audit"]
        CRT -->|"Objection / Defect Found"| COD
        CRT -->|"Design Flaw Found"| PLN
        CRT -->|"Independent Clearance"| SCI_INT["Scientist (Integration)\nBelief Calibration & Next-Cycle Routing"]
        SCI_INT -->|"Incumbent Still Leads"| PLN
    end

    ROUND -->|"Typed Provenance Edges\n& Artifact Records"| G1[("Epistemic Knowledge Graph\n(Snapshot After Round N)")]

    subgraph EVAL["Quarantined Blind Evaluation & Self-Improvement (Zero Graph Writes)"]
        direction TB
        BLIND["Side-Randomized Blind Pair\n(Left vs. Right Snapshot)"]
        BLIND --> R_SUB["Referee: Substance"]
        BLIND --> R_DIS["Referee: Discovery"]
        BLIND --> R_COV["Referee: Coverage"]
        BLIND --> R_CAL["Referee: Calibration"]
        AUD["Auditor\nNull-Pair & Self-Consistency Checks"] -.-> BLIND
        R_SUB & R_DIS & R_COV & R_CAL --> CHF["Chief\nPareto Dominance Reckoning (No Scalar Averaging)"]
        CHF -->|"Falsifiable Method Lesson\n(Target Axis + Observable Test)"| SKILL["Evolved Operational Protocol\n(Carried into Round N + 1)"]
    end

    G0 & G1 --> BLIND
    SKILL -.->|"Offered (Revisable, Never Imposed)"| SCI_OPEN
```

### 2. Per-Front Closure State Machine

A discovery round cannot self-certify completion on prose alone. The wave scheduler tracks an explicit **Front Closure Ledger** derived from observed tool trails and typed envelopes for every sealed front (`Issue#k`):

```mermaid
flowchart LR
    OPEN(["Front Sealed\nby Scientist"]) --> LIT["External Literature\nVerified Live"]
    LIT --> PLAN["Falsifiable Protocol\n& Controls Specified"]
    PLAN --> EXEC["Observed Exit-0\nSandbox / GPU Execution"]
    EXEC --> REV{"Independent\nCritic Audit"}
    REV -->|"Objection"| EXEC
    REV -->|"Cleared"| INT{"Scientist\nIntegration"}
    INT -->|"Incumbent Still Ahead\n(Conceded Margin)"| PLAN
    INT -->|"Hypothesis Settled /\nBounded / Evidenced Blocker"| CLOSED(["Front Closed\nin Ledger"])
```

---

## Multi-Agent Architecture

### Working Discovery Collective

Working agents receive standing role charters in their system prompt and untrusted graph renders in the user turn. Every handoff validates against a strict JSON Schema (`contracts.Report`) before routing.

| Agent | Module | Epistemic Responsibility |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions large graphs into connected epistemic families and islands (`atlas.py`), dispatches parallel read-only comprehension batches, and synthesizes a lossless cross-cluster map so downstream agents never reason over a silently truncated slice. |
| **Scientist** | `lab/scientist.py` | Reads across clusters to expose structural tensions, unverified assumptions, and frontier questions; seals each active front as an `Issue` with an explicit falsification condition; and integrates only Critic-cleared empirical findings at round end. |
| **Researcher** | `lab/researcher.py` | Investigates the external world — primary papers, full derivations, appendices, reference implementations, benchmarks, and errata — filing supporting and refuting external evidence with signed `valence` so rediscoveries are caught before compute is spent. |
| **Planner** | `lab/planner.py` | Translates a grounded front into a decisive experimental specification: established domain workhorse baselines, per-regime calibration sweeps, shuffled/null controls, byte-for-byte resource parity, and multi-seed statistical tests. |
| **Coder** | `lab/coder.py` | Inspects library signatures, package internals, and external documentation before coding; runs an automated core-computation preflight check; executes the full empirical sweep in an isolated local or remote GPU sandbox; and records raw diagnostics, seeds, and code commits. |
| **Critic** | `lab/critic.py` | Audits the executed code and raw outputs rather than the author's summary — checking for data/future leakage, split imbalance, uncalibrated baselines, proxy drift, or numerical instability — issuing either blocking objections or formal clearance. |

### Quarantined Evaluation & Self-Improvement Layer

To prevent Goodharting and self-referential grade pollution, evaluation agents are structurally unroutable from the working loop (`contracts._discovered`) and possess no mechanism to write into the knowledge graph.

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Blind Referees** | `lab/graders.py` | Four isolated referees compare randomized `(Left, Right)` before/after graph snapshots, each holding exactly one standard: **Substance** (`substance.py`), **Discovery** (`discovery.py`), **Coverage** (`coverage.py`), or **Calibration** (`calibration.py`), backed by verbatim quote verification against real graph rows. |
| **Auditor** | `lab/auditor.py` | Audits referee reliability via null-pair identity checks (comparing a snapshot against itself to detect hallucinated movement) and side-swap invariance. |
| **Chief** | `lab/chief.py` | Reconciles the four independent readings under strict **Pareto dominance** — refusing weighted sums or scalar scores so a regression on one scientific standard can never be masked by gains on three others — and distills one falsifiable operational lesson for the next round. |

---

## Repository Structure

```text
Infera/
├── AGENTS.md                 # Repository map & discipline-agnostic scientific protocol
├── README.md                 # System architecture, flow diagrams & agent specifications
├── pyproject.toml            # Package metadata, dependencies & CLI entrypoints
├── lab/                      # Core autonomous discovery engine
│   ├── __init__.py
│   ├── __main__.py           # Campaign CLI entrypoint (`infera` / `python -m lab`)
│   ├── campaign.py           # Multi-round campaign loop & operational protocol evolution
│   ├── round.py              # Concurrent wave scheduler & front-closure ledger
│   ├── contracts.py          # Typed JSON-Schema envelopes, dynamic role registry & guards
│   ├── atlas.py              # Connected epistemic family & island decomposition
│   ├── reader.py             # Live HTTP & snapshot graph reader + DFS cluster renderer
│   ├── corpus.py             # Materialized local graph query & traversal CLI (`graph.py`)
│   ├── explorer.py           # Parallel multi-cluster graph comprehension engine
│   ├── scientist.py          # Hypothesis originator & cross-cluster integrator
│   ├── researcher.py         # External primary-literature & prior-art investigator
│   ├── planner.py            # Experimental protocol, control & ablation architect
│   ├── coder.py              # Empirical engineer (preflight verification + full execution)
│   ├── critic.py             # Independent methodological & statistical adversary
│   ├── standard.py           # Fingerprinted evaluation standard registry
│   ├── substance.py          # Scientific substance rubric
│   ├── discovery.py          # Epistemic discovery rubric
│   ├── coverage.py           # Corpus coverage rubric
│   ├── calibration.py        # Belief calibration rubric
│   ├── graders.py            # Blind side-randomized before/after referees & quote verifier
│   ├── auditor.py            # Referee null-pair & reliability auditor
│   ├── chief.py              # Pareto dominance reconciler & lesson synthesizer
│   ├── tools.py              # Multi-CLI agent execution bench, session trail & MCP/skill wiring
│   ├── sandbox.py            # Subprocess & container execution sandbox
│   ├── modal_exec.py         # Remote cloud GPU execution bridge
│   ├── pkg_atlas/            # Live AST/runtime Python package inspection MCP server
│   │   ├── indexer.py        # AST + runtime MRO config & symbol indexer with disk cache
│   │   ├── models.py         # Typed inspection & search response models
│   │   └── server.py         # Zero-$defs stdio MCP server (`pkg-atlas`)
│   ├── skills/               # Packaged agent skills provisioned dynamically per turn
│   └── _support/             # CLI session adapter & offline reference graph fixtures
└── tests/                    # Comprehensive unit, contract, database & end-to-end test suite
    ├── conftest.py           # Shared embedded database fixtures
    ├── system_test.py        # Cross-role charter, schema, routing & firewall invariants
    ├── round_test.py         # Wave scheduling, repair & front-closure ledger tests
    ├── campaign_test.py      # Multi-round climb, quota-wall & protocol persistence tests
    ├── explorer_test.py      # Multi-cluster comprehension & coverage tests
    ├── reader_test.py        # Graph snapshot, rendering & DFS cluster ordering tests
    ├── corpus_test.py        # Local corpus query & path traversal tests
    ├── scientist_test.py     # Scientist charter & epistemic edge contract tests
    ├── researcher_test.py    # Researcher charter & external verification tests
    ├── planner_test.py       # Planner charter & experimental design contract tests
    ├── coder_test.py         # Coder preflight, crash handling & review routing tests
    ├── critic_test.py        # Critic charter & adversarial clearance/objection tests
    ├── graders_test.py       # Blind side-assignment & verbatim quote check tests
    ├── auditor_test.py       # Referee reliability & null-pair audit tests
    ├── standard_test.py      # Rubric integrity & fingerprint tests
    ├── contracts_test.py     # Envelope validation & role discovery tests
    ├── pkg_atlas_test.py     # Package indexer & live stdio MCP roundtrip tests
    ├── sandbox_test.py       # Sandbox execution, timeout & isolation tests
    └── endtoend_test.py      # Full multi-turn discovery round integration tests
```
