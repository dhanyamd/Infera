<div align="center">

# INFERA

**Autonomous Scientific Discovery & Adversarial Verification over Epistemic Graphs**

</div>

---

Modern research agents fail in predictable ways: they reason over truncated slices of prior work, confuse literature synthesis with novelty, hack proxies inside uncalibrated experiments, and evaluate themselves on the same context they write into.

**Infera** separates **discovery** from **evaluation** across two orthogonal planes. A collective of specialized agents decomposes entire knowledge graphs into topological inquiry manifolds, surfaces cross-domain contradictions, grounds fronts in external primary literature, executes falsifiable compute sweeps against domain workhorses, and subjects every code trace to adversarial audit—while a strictly quarantined evaluation plane scores blinded before/after graph snapshots without scalar trade-offs.

---

## Architecture

```mermaid
flowchart LR
    G0[("Graph G_t")] --> EXP["Topological Partitioning\n(Explorer)"]

    subgraph DISCOVERY["Epistemic Discovery Plane"]
        direction TB
        EXP --> SCI["Scientist\nSynthesis & Belief Calibration"]
        SCI <-->|"Prior Art & Counter-Evidence"| RES["Researcher\nPrimary Literature Audit"]
        SCI -->|"Falsifiable Fronts"| PLN["Planner\nControls, Parity & Baselines"]
        PLN -->|"Sealed Protocol"| COD["Coder\nPreflight & Compute Execution"]
        COD -->|"Code & Raw Traces"| CRT["Critic\nLeak & Statistical Adversary"]
        CRT -->|"Execution Defect"| COD
        CRT -->|"Design Defect"| PLN
        CRT -->|"Cleared"| SCI
    end

    SCI --> G1[("Graph G_t+1")]

    subgraph EVALUATION["Quarantined Evaluation Plane"]
        direction TB
        REF["Blind Multi-Axis Referees\nSubstance · Discovery · Coverage · Calibration"]
        AUD["Null-Pair Auditor"] -.-> REF
        REF --> CHF["Reconciler\nVerdict & Method Update"]
    end

    G0 & G1 -->|"Randomized Pair"| REF
    CHF -.->|"Next-Round Protocol"| SCI
```

---

## Agents & Isolation Boundaries

### Discovery Collective
Agents operate under isolated system charters, exchange typed schemas, and interact with live corpus and sandbox tools directly rather than trusting prose summaries.

- **Explorer** (`lab/explorer.py`) — Decomposes connected graph families and islands (`atlas.py`) for parallel full-corpus comprehension.
- **Scientist** (`lab/scientist.py`) — Synthesizes cross-cluster tensions into falsifiable fronts and integrates only independently cleared empirical outcomes.
- **Researcher** (`lab/researcher.py`) — Audits hypotheses against full primary texts, reference implementations, benchmarks, and public errata.
- **Planner** (`lab/planner.py`) — Formulates protocols enforcing established incumbents, per-regime calibration, null/shuffled controls, and matched resource budgets.
- **Coder** (`lab/coder.py`) — Verifies dependencies and library internals, runs core-logic preflight checks, executes local or remote GPU sweeps, and logs raw diagnostics.
- **Critic** (`lab/critic.py`) — Audits executed code, splits, numerics, and statistical validity; routes blocking defects back to `Coder` or `Planner`.

### Quarantined Evaluation Plane
Evaluation agents cannot be invoked by the discovery loop and have zero write path into the graph.

- **Blind Referees** (`lab/graders.py`) — Four isolated evaluators scoring randomized `(G_t, G_t+1)` pairs independently along **Substance**, **Discovery**, **Coverage**, and **Calibration** with programmatic citation verification.
- **Auditor & Reconciler** (`lab/auditor.py`, `lab/chief.py`) — Verifies referee invariance on null identity pairs, reconciles orthogonal axes without scalar averaging, and distills testable protocol updates for subsequent rounds.

---

## Codebase Layout

```text
Infera/
├── AGENTS.md          # Discipline-agnostic experimental & statistical protocol
├── pyproject.toml     # Package definition & CLI entrypoints
├── lab/
│   ├── __main__.py    # Campaign CLI (`infera`)
│   ├── campaign.py    # Multi-round loop & protocol evolution
│   ├── round.py       # Concurrent wavefront scheduler
│   ├── contracts.py   # Typed handoff schemas & isolation guards
│   ├── explorer.py · scientist.py · researcher.py · planner.py · coder.py · critic.py
│   ├── atlas.py · reader.py · corpus.py
│   ├── graders.py · auditor.py · chief.py · standard.py
│   ├── substance.py · discovery.py · coverage.py · calibration.py
│   ├── tools.py · sandbox.py · modal_exec.py
│   ├── pkg_atlas/     # Live AST/runtime package inspection MCP server
│   ├── skills/        # Packaged skills provisioned per turn
│   └── _support/      # CLI adapters & reference graph fixtures
└── tests/             # Unit, contract, store, MCP & end-to-end test suite
```
