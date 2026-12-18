<div align="center">

# INFERA

### Closed-Loop Autonomous Scientific Discovery over Epistemic Knowledge Graphs

</div>

---

Current AI research agents break down at four structural points: they reason over truncated slices of large literature corpora instead of global topology; they mistake post-hoc synthesis of existing papers for original discovery; they validate hypotheses inside self-confirming toy experiments lacking matched baselines or null controls; and they optimize their own behavior inside the same context used to evaluate progress—turning metric improvement into Goodhart drift.

**Infera** resolves these failure modes through a strict architectural separation between **epistemic discovery** and **blinded empirical evaluation**. During discovery, a multi-agent collective decomposes an evolving knowledge graph into connected topic families and isolated islands, maps cross-cluster tensions, tests novelty against external primary literature and reference implementations, executes preflight-checked experiments on local or cloud GPUs against calibrated domain incumbents, and gates belief updates on independent methodological critique. Downstream, an unreachable evaluation plane compares randomized before/after graph transitions across four decoupled scientific axes without scalar averaging—distilling falsifiable protocol updates across successive research cycles.

---

## System Topology & Information Flow

```mermaid
flowchart TB
    subgraph GRAPH["Epistemic Knowledge Substrate"]
        G0[("Knowledge Graph G_t\nIssues · Beliefs · Papers · Experiments · Code")]
        G1[("Knowledge Graph G_t+1\nProvenance-Linked Updates")]
    end

    subgraph COMP["1 · Topological Decomposition & Global Comprehension"]
        direction LR
        ATL["Connected-Component &\nIsland Partitioning"]
        EXP["Parallel Explorer Fleet\nCluster Neighborhood Reads"]
        CMAP["Cross-Cluster\nStructural Map"]
        ATL --> EXP --> CMAP
    end

    subgraph WAVE["2 · Concurrent Discovery Wavefront (Role-Isolated · Schema-Typed)"]
        direction TB
        SCI_O["Scientist (Opening)\nCross-Cluster Contradictions & Sealed Fronts"]
        RES["Researcher Fleet\nPrimary Literature, Benchmarks & Errata"]
        PLN["Planner Fleet\nMatched-Budget Protocols, Baselines & Null Controls"]
        COD["Coder Fleet\nAPI Grounding · Preflight Check · Local / Cloud GPU Compute"]
        CRT["Critic Fleet\nCode Trace, Leak & Statistical Review"]
        SCI_I["Scientist (Integration)\nBelief Calibration & Next-Cycle Routing"]

        SCI_O -->|"Open Fronts"| RES
        RES -->|"Novelty & Incumbent Evidence"| PLN
        PLN -->|"Sealed Experiment Design"| COD
        COD -->|"Raw Traces & Reproducible Artifacts"| CRT
        CRT -->|"Execution / Numerical Defect"| COD
        CRT -->|"Protocol / Control Defect"| PLN
        CRT -->|"Cleared Result"| SCI_I
        SCI_I -->|"Incumbent Leads / Pivot"| PLN
    end

    subgraph EVAL["3 · Quarantined Evaluation Plane (Blind · Zero Write Access)"]
        direction TB
        PAIR["Side-Randomized Graph Pair (G_t , G_t+1)\nWithheld Provenance & Ordering"]
        subgraph AXES["Four Orthogonal Referees + Verbatim Quote Checks"]
            direction LR
            R1["Substance"]
            R2["Discovery"]
            R3["Coverage"]
            R4["Calibration"]
        end
        AUD["Reliability Auditor\nNull-Pair Identity & Swap Checks"]
        CHF["Chief Reconciler\nStrict Pareto Dominance (No Scalar Sums)"]
        SKILL["Operational Protocol Update\n(Target Axis + Observable Falsification Test)"]

        PAIR --> AXES
        AUD -.->|"Calibration Probe"| PAIR
        AXES --> CHF --> SKILL
    end

    G0 --> COMP --> WAVE
    WAVE -->|"Structured Commits & Signed Edges"| G1
    G0 & G1 --> PAIR
    SKILL -.->|"Offered Next Cycle (Revisable)"| SCI_O

    WAVE x--x|"Architectural Firewall\n(Metrics & Referees Unreachable)"| EVAL
```

---

## Core Design Principles

1. **Full-Topology Graph Comprehension (`atlas.py`, `explorer.py`, `reader.py`)**
   Instead of sampling local subgraphs, Infera extracts connected epistemic families and isolated islands from the graph, renders neighborhoods deterministically, and dispatches parallel read-only explorers so frontier selection sees cross-cluster contradictions across the whole corpus.

2. **Empirical Execution Over Prose Claims (`round.py`, `coder.py`, `sandbox.py`, `modal_exec.py`)**
   Progress across research fronts is tracked from observed tool trails rather than self-reported summaries: live external verification, an automated core-computation preflight check before full sweeps, exit-0 sandbox or cloud GPU runs, and independent critic clearance over raw code and traces.

3. **Firewall Separation & Pareto Non-Domination (`contracts.py`, `graders.py`, `auditor.py`, `chief.py`)**
   Working agents cannot route to or inspect grading components. Four blind referees compare side-randomized `(G_t, G_{t+1})` transitions along orthogonal criteria (**Substance**, **Discovery**, **Coverage**, **Calibration**) with programmatic citation checks against stored records. Transitions hold only when no standard regresses, preventing inflated scores on one dimension from masking unsupported claims on another.

4. **Falsifiable Inter-Round Adaptation (`campaign.py`)**
   Protocol lessons carried into round `t + 1` must explicitly declare both the target standard and a concrete observable test—preventing unverified heuristics from compounding across cycles.

---

## Collective & Module Architecture

### Discovery Plane
- **Explorer** (`lab/explorer.py`) — Partitions graph topology (`atlas.py`, `corpus.py`) and runs parallel comprehension passes to construct a complete cross-cluster map.
- **Scientist** (`lab/scientist.py`) — Identifies frontier contradictions across clusters, seals falsifiable issues, and integrates surviving outcomes into calibrated beliefs.
- **Researcher** (`lab/researcher.py`) — Grounds open fronts against primary papers, full mathematical derivations, official implementations, and benchmark errata before compute is spent.
- **Planner** (`lab/planner.py`) — Specifies falsifiable experiments with established domain workhorse baselines, per-regime calibration, shuffled/null controls, and byte-level resource parity.
- **Coder** (`lab/coder.py`) — Inspects live library internals and docs prior to coding, executes automated core-logic preflight checks, runs empirical sweeps on local or Modal GPU compute, and records reproducible artifacts.
- **Critic** (`lab/critic.py`) — Reviews executed code, split construction, numerical stability, and statistical power against the sealed protocol, returning blocking objections or clearance.

### Evaluation Plane
- **Referees & Standards** (`lab/graders.py`, `lab/standard.py`, `lab/{substance,discovery,coverage,calibration}.py`) — Blind, side-randomized before/after evaluators operating over isolated single-axis rubrics.
- **Auditor & Chief** (`lab/auditor.py`, `lab/chief.py`) — Verifies referee self-consistency via identity-pair controls and reconciles all four axes under strict non-domination.

---

## Repository Structure

```text
Infera/
├── AGENTS.md          # Discipline-agnostic experimental & statistical protocol
├── pyproject.toml     # Package definition & CLI entrypoints
├── lab/
│   ├── __main__.py    # Campaign CLI (`infera`)
│   ├── campaign.py · round.py · contracts.py
│   ├── explorer.py · scientist.py · researcher.py · planner.py · coder.py · critic.py
│   ├── atlas.py · reader.py · corpus.py
│   ├── graders.py · auditor.py · chief.py · standard.py
│   ├── substance.py · discovery.py · coverage.py · calibration.py
│   ├── tools.py · sandbox.py · modal_exec.py
│   ├── pkg_atlas/     # Live AST & runtime package inspection MCP server
│   ├── skills/        # Packaged skills provisioned dynamically per turn
│   └── _support/      # CLI session adapters & reference graph fixtures
└── tests/             # Unit, contract, store, MCP & end-to-end test suite
```
