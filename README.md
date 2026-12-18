# Infera

**Autonomous multi-agent scientific discovery and closed-loop empirical verification over epistemic knowledge graphs.**

Infera orchestrates an adversarial, schema-constrained collective of specialized research agents (**Explorer**, **Scientist**, **Researcher**, **Planner**, **Coder**, and **Critic**) atop a provenance-tracked knowledge graph. Rather than prompting a single model over truncated text, Infera partitions whole epistemic graphs into coherent inquiry manifolds, grounds hypotheses against external literature and domain baselines, executes falsifiable compute sweeps in isolated local or cloud GPU sandboxes, audits empirical claims against raw execution traces, and evolves its operational protocol across rounds via a strictly decoupled, multi-axis evaluation plane.

---

## System Architecture & Execution Topology

```mermaid
flowchart LR
    KG0[("Epistemic Graph\n(State t)")] --> PART["Topological Partitioning\n& Parallel Comprehension"]

    subgraph DISC["Closed-Loop Discovery Manifold (Concurrent Front Wavefronts)"]
        direction TB
        PART -->|"Cross-Cluster\nSynthesis"| SCI["Scientist\nFront Formulation & Belief Calibration"]
        SCI <-->|"Prior-Art & Counter-\nEvidence Audit"| RES["Researcher\nPrimary Literature & Prior-Art Engine"]
        SCI -->|"Falsifiable\nFrontiers"| PLN["Planner\nControls, Baselines & Statistical Design"]
        PLN -->|"Sealed Protocol"| COD["Coder\nAPI Grounding, Preflight & GPU Execution"]
        COD -->|"Raw Traces &\nArtifacts"| CRT["Critic\nLeak, Numerics & Statistical Adversary"]
        CRT -->|"Execution Defect"| COD
        CRT -->|"Protocol / Control Defect"| PLN
        CRT -->|"Cleared"| SCI
    end

    SCI -->|"Provenance-Verified\nCommits"| KG1[("Epistemic Graph\n(State t + 1)")]

    subgraph META["Decoupled Evaluation & Meta-Protocol Plane"]
        direction TB
        EVAL["Blind Multi-Axis Referees\nSubstance · Discovery · Coverage · Calibration"]
        AUD["Reliability &\nConsistency Auditor"] -.-> EVAL
        EVAL --> CHF["Multi-Objective Reconciler\n& Protocol Distillation"]
    end

    KG0 & KG1 --> EVAL
    CHF -.->|"Falsifiable Method Update"| SCI
```

---

## Multi-Agent Collective

### Epistemic Discovery Plane

Working agents operate under isolated role charters, communicate exclusively through validated structured contracts, and inspect live local/remote corpus tools without visibility into downstream evaluation criteria.

| Role | Module | Core Capability |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Decomposes large knowledge graphs into connected epistemic components (`atlas.py`), dispatches parallel cluster-comprehension passes, and builds a unified structural index across domains. |
| **Scientist** | `lab/scientist.py` | Performs cross-cluster synthesis to surface unresolved structural contradictions, initiates falsifiable research fronts, tracks multi-cycle pivots, and integrates verified outcomes into calibrated beliefs. |
| **Researcher** | `lab/researcher.py` | Conducts deep external investigation across primary publications, appendices, and reference implementations to establish novelty, identify dominant incumbents, and prevent redundant rediscovery. |
| **Planner** | `lab/planner.py` | Converts grounded questions into rigorous experimental specifications enforcing matched resource budgets, null/shuffled controls, balanced splits, and multi-trial statistical power. |
| **Coder** | `lab/coder.py` | Inspects installed library internals and external specifications before implementation, executes core-logic preflight checks, runs empirical sweeps on local or remote GPU compute, and preserves reproducible artifacts. |
| **Critic** | `lab/critic.py` | Acts as an adversarial reviewer over raw code, execution traces, and data splits — rejecting proxy metrics, uncalibrated baselines, data leakage, or numerical artifacts before any result is integrated. |

### Decoupled Evaluation & Calibration Plane

Evaluation runs strictly downstream over before/after graph snapshots with randomized ordering, independent axis isolation, and zero write access back into the discovery corpus.

| Component | Module | Core Capability |
| :--- | :--- | :--- |
| **Multi-Axis Referees** | `lab/graders.py` | Evaluates corpus delta independently across four orthogonal standards — **Substance** (`substance.py`), **Discovery** (`discovery.py`), **Coverage** (`coverage.py`), and **Calibration** (`calibration.py`) — anchored by programmatic citation verification. |
| **Reliability Auditor** | `lab/auditor.py` | Runs identity-pair null controls and invariance probes to measure referee calibration and detect spurious grading drift. |
| **Reconciler (Chief)** | `lab/chief.py` | Synthesizes all four independent axes without scalar trade-off masking and distills bounded, testable methodological updates for subsequent campaign rounds. |

---

## Repository Structure

```text
Infera/
├── AGENTS.md                 # Repository map & discipline-agnostic scientific protocol
├── README.md                 # Architecture topology, agent matrix & codebase map
├── pyproject.toml            # Package specification, dependencies & CLI entrypoints
├── lab/                      # Core autonomous discovery engine
│   ├── __init__.py
│   ├── __main__.py           # Campaign CLI runner (`infera` / `python -m lab`)
│   ├── campaign.py           # Multi-round orchestration & meta-protocol evolution
│   ├── round.py              # Concurrent wavefront scheduler & closure state tracking
│   ├── contracts.py          # Typed schema boundaries, role registry & structural guards
│   ├── atlas.py              # Connected epistemic cluster & island partitioning
│   ├── reader.py             # Live API & snapshot graph engine with DFS neighborhood rendering
│   ├── corpus.py             # Materialized local graph traversal & path query engine (`graph.py`)
│   ├── explorer.py           # Parallel multi-cluster graph comprehension engine
│   ├── scientist.py          # Hypothesis origination & epistemic integration agent
│   ├── researcher.py         # External primary-literature & prior-art verification agent
│   ├── planner.py            # Experimental design, control & parity architect
│   ├── coder.py              # Pre-flighted empirical verification & compute engineer
│   ├── critic.py             # Adversarial code, split & statistical auditor
│   ├── standard.py           # Versioned multi-axis evaluation standard registry
│   ├── substance.py          # Empirical & technical substance rubric
│   ├── discovery.py          # Frontier discovery & novelty rubric
│   ├── coverage.py           # Graph traversal & evidence completeness rubric
│   ├── calibration.py        # Belief confidence & uncertainty calibration rubric
│   ├── graders.py            # Side-randomized referee engine & citation verifier
│   ├── auditor.py            # Referee consistency & null-pair reliability auditor
│   ├── chief.py              # Multi-objective verdict reconciler & protocol distiller
│   ├── tools.py              # Multi-CLI execution harness, telemetry & dynamic workspace wiring
│   ├── sandbox.py            # Isolated execution environment & resource guardrails
│   ├── modal_exec.py         # Remote cloud GPU compute bridge
│   ├── pkg_atlas/            # Live AST & runtime MRO package inspection MCP server
│   ├── skills/               # Packaged domain skills provisioned dynamically per turn
│   └── _support/             # Session adapters & offline reference graph fixtures
└── tests/                    # Unit, contract, embedded database, MCP & end-to-end test suite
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
