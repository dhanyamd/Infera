<div align="center">

# INFERA

**Autonomous scientific discovery over evolving knowledge graphs.**

</div>

---

Infera coordinates a specialized research collective—**Explorer**, **Scientist**, **Researcher**, **Planner**, **Coder**, and **Critic**—to read across connected knowledge graphs, formulate falsifiable hypotheses, synthesize prior literature, run empirical experiments on real compute, and refine beliefs over successive research cycles.

---

## Architecture

```mermaid
flowchart LR
    G0[("Knowledge Graph\n(Before)")] --> EXP["Explorer\nCorpus Topology"]
    EXP --> SCI["Scientist\nConjecture & Integration"]

    subgraph CYCLE["Discovery Cycle"]
        direction TB
        SCI <-->|"Prior Art"| RES["Researcher"]
        SCI --> PLN["Planner"]
        PLN --> COD["Coder"]
        COD --> CRT["Critic"]
        CRT -->|"Iterate"| PLN
        CRT -->|"Converged"| SCI
    end

    SCI --> G1[("Knowledge Graph\n(After)")]
    G0 & G1 --> EVAL["Multi-Axis Evaluation"]
    EVAL -.->|"Evolving Strategy"| SCI
```

---

## Research Collective

- **Explorer** (`lab/explorer.py`) — Decomposes graph structure into connected components for parallel, full-context comprehension.
- **Scientist** (`lab/scientist.py`) — Synthesizes cross-domain tensions into open research fronts and integrates validated outcomes into updated beliefs.
- **Researcher** (`lab/researcher.py`) — Investigates external primary literature, reference implementations, and empirical benchmarks.
- **Planner** (`lab/planner.py`) — Formulates falsifiable experimental designs with matched baselines, controls, and statistical criteria.
- **Coder** (`lab/coder.py`) — Grounds implementation against live APIs, executes preflight checks and GPU runs, and preserves reproducible artifacts.
- **Critic** (`lab/critic.py`) — Stress-tests experimental code, controls, and empirical claims before findings are integrated.

---

## Independent Evaluation

Downstream evaluators compare blinded `(Before, After)` graph states orthogonally across **Substance**, **Discovery**, **Coverage**, and **Calibration** (`lab/graders.py`, `lab/chief.py`, `lab/auditor.py`) to track genuine scientific progress across rounds and refine future research strategy.

---

## Structure

```text
Infera/
├── AGENTS.md          # Campaign and experimental principles
├── pyproject.toml     # Package definition & CLI entrypoints
├── lab/
│   ├── __main__.py    # Campaign runner (`infera`)
│   ├── campaign.py · round.py · contracts.py
│   ├── explorer.py · scientist.py · researcher.py · planner.py · coder.py · critic.py
│   ├── atlas.py · reader.py · corpus.py
│   ├── graders.py · chief.py · auditor.py · standard.py
│   ├── substance.py · discovery.py · coverage.py · calibration.py
│   ├── tools.py · sandbox.py · modal_exec.py
│   ├── pkg_atlas/     # Package inspection MCP server
│   ├── skills/        # Packaged agent skills
│   └── _support/      # Runtime adapters & reference graph fixtures
└── tests/             # Full unit, contract & integration test suite
```
