<div align="center">

# INFERA

### Autonomous Scientific Discovery over Epistemic Knowledge Graphs

</div>

---

Current AI research agents fail in predictable structural ways: they reason over truncated slices of prior work, mistake literature synthesis for novelty, validate claims on uncalibrated proxy experiments, and optimize inside the same context used to evaluate progress.

**Infera** resolves these failures by uniting **full-graph topological comprehension**, **closed-loop empirical falsification** across real compute, and **blind orthogonal evaluation**—evolving research strategy across cycles without scalar metric hacking.

---

## Architecture

```mermaid
flowchart LR
    G0[("Graph G_t")] --> EXP["Explorer\nTopological Decomposition"]

    subgraph DISCOVERY["Discovery Wavefront"]
        direction LR
        SCI["Scientist\nSynthesis & Calibration"] <-->|"Prior Art"| RES["Researcher\nPrimary Literature"]
        SCI --> PLN["Planner\nControls & Baselines"]
        PLN --> COD["Coder\nPreflight & Compute"]
        COD --> CRT["Critic\nStatistical & Code Review"]
        CRT -->|"Revise"| COD
        CRT -->|"Redesign"| PLN
        CRT -->|"Cleared"| SCI
    end

    EXP --> SCI
    SCI --> G1[("Graph G_t+1")]

    subgraph EVAL["Orthogonal Evaluation"]
        direction TB
        REF["Blind Referees\nSubstance · Discovery\nCoverage · Calibration"]
        CHF["Pareto Reconciler\n& Protocol Update"]
        REF --> CHF
    end

    G0 & G1 -->|"Randomized Pair"| REF
    CHF -.->|"Next Cycle"| SCI
```

---

## Multi-Agent Collective

- **Explorer** (`lab/explorer.py`, `atlas.py`) — Partitions connected epistemic families and isolated islands for parallel, lossless global comprehension before hypothesis selection.
- **Scientist** (`lab/scientist.py`) — Surfaces cross-cluster contradictions as falsifiable fronts and calibrates beliefs strictly from cleared empirical outcomes.
- **Researcher** (`lab/researcher.py`) — Grounds open questions against primary papers, derivations, reference implementations, and benchmarks prior to execution.
- **Planner** (`lab/planner.py`) — Designs controlled protocols against calibrated domain incumbents with matched budgets, null controls, and multi-trial statistics.
- **Coder** (`lab/coder.py`, `sandbox.py`, `modal_exec.py`) — Inspects library internals, validates core logic via automated preflight checks, and runs empirical sweeps on local or cloud GPU compute.
- **Critic** (`lab/critic.py`) — Stress-tests executed code, data splits, numerics, and statistical validity before any result reaches integration.
- **Referees & Chief** (`lab/graders.py`, `lab/auditor.py`, `lab/chief.py`) — Evaluates randomized `(G_t, G_{t+1})` transitions independently across **Substance**, **Discovery**, **Coverage**, and **Calibration** without scalar trade-offs, distilling testable strategy updates across rounds.

---

## Structure

```text
Infera/
├── AGENTS.md          # Experimental & statistical principles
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
│   ├── skills/        # Packaged skills
│   └── _support/      # Runtime adapters & reference fixtures
└── tests/             # Unit, contract, store, MCP & end-to-end tests
```
