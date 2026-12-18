<div align="center">

# INFERA

### Autonomous Scientific Discovery & Empirical Falsification at Scale

</div>

---

Frontier AI systems excel at answering isolated questions, yet autonomous scientific discovery remains fundamentally brittle. Single-agent loops break down at four predictable boundaries:

1. **Fragmented Context:** Reading only top-k snippets leaves cross-domain tensions and structural contradictions invisible across large bodies of prior work.
2. **Rediscovery Confused with Novelty:** Literature summaries frequently mistake existing methods or long-settled negative results for new research frontiers.
3. **Uncalibrated Empirical Loops:** Unchecked experiment scripts quietly drift toward convenient proxies, miss domain incumbents, or fail on subtle leakage and split bugs.
4. **Corrupted Self-Evaluation:** Agents asked to judge progress inside the same context they write into optimize the metric rather than the science.

**Infera** resolves these bottlenecks by coordinating a specialized research collective across **topological graph decomposition**, **primary-literature synthesis**, **isolated GPU experimentation**, and **blinded multi-axis evaluation**—turning raw hypotheses, papers, code commits, and experimental outcomes into cumulative scientific progress.

---

## Architecture

```mermaid
flowchart LR
    G0[("Research Graph\n(State t)")] --> EXP["Explorer\nTopological Decomposition"]

    subgraph DISCOVERY["Autonomous Discovery Wavefront"]
        direction LR
        EXP --> SCI["Scientist\nCross-Cluster Synthesis"]
        SCI <-->|"Prior Art & Counter-Evidence"| RES["Researcher\nPrimary Literature"]
        SCI --> PLN["Planner\nBaselines & Controls"]
        PLN --> COD["Coder\nPreflight & Compute"]
        COD --> CRT["Critic\nStatistical Adversary"]
        CRT -->|"Revise Code"| COD
        CRT -->|"Refine Design"| PLN
        CRT -->|"Cleared"| SCI
    end

    SCI -->|"Provenance-Linked Commits"| G1[("Research Graph\n(State t + 1)")]

    subgraph EVAL["Orthogonal Evaluation Plane"]
        direction TB
        REF["Blind Referees\nSubstance · Discovery\nCoverage · Calibration"]
        CHF["Pareto Reconciler\n& Strategy Evolution"]
        REF --> CHF
    end

    G0 & G1 -->|"Side-Randomized Pair"| REF
    CHF -.->|"Falsifiable Method Update"| SCI
```

---

## Core Capabilities

### Full-Topology Graph Comprehension
Instead of truncating long research histories or relying on naive retrieval chunks, Infera partitions connected inquiry families and isolated islands algorithmically, dispatches parallel read-only explorer passes, and builds a unified cross-cluster map. Hypothesis generation operates with global visibility across every open question, belief, paper, and prior experiment.

### Deep Prior-Art & Baseline Grounding
Before spending compute on an idea, **Researcher** inspects full primary publications—derivations, appendices, reference codebases, maintained benchmarks, and public errata—recording both supporting evidence and refutations. **Planner** translates grounded fronts into decisive protocols calibrated against established domain incumbents under matched compute and parameter budgets.

### Preflighted Empirical Execution
**Coder** inspects live library internals and external specifications before writing experiment code, runs an automated core-logic preflight check to catch structural bugs early, and scales validated sweeps onto isolated local environments or cloud GPU sandboxes while preserving seeds, raw traces, and code revisions.

### Methodological & Statistical Critique
Before any finding updates a belief, **Critic** examines the actual code, data splits, numerical behavior, and control arms rather than trusting narrative summaries—routing execution flaws back to **Coder** or protocol flaws back to **Planner**.

### Blinded Multi-Axis Evaluation & Pareto Reconciliation
Evaluation is structurally separated from the working collective. Four independent referees score randomized `(Before, After)` transitions along orthogonal axes—**Substance**, **Discovery**, **Coverage**, and **Calibration**—enforcing non-domination across all four dimensions so regressions on one front cannot hide behind gains on another, while distilling falsifiable method updates for subsequent rounds.

---

## Research Collective

| Role | Module | Responsibility |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions connected families and islands (`atlas.py`) and synthesizes a lossless global structural map via parallel reads. |
| **Scientist** | `lab/scientist.py` | Surfaces cross-cluster contradictions as falsifiable fronts and integrates only independently cleared empirical outcomes into calibrated beliefs. |
| **Researcher** | `lab/researcher.py` | Grounds hypotheses against primary papers, derivations, reference codebases, and benchmark errata before compute allocation. |
| **Planner** | `lab/planner.py` | Designs falsifiable experiments with established incumbents, per-regime calibration sweeps, null controls, and matched budgets. |
| **Coder** | `lab/coder.py` | Inspects API internals, runs preflight checks, executes local or cloud GPU sweeps (`sandbox.py`, `modal_exec.py`), and preserves reproducible artifacts. |
| **Critic** | `lab/critic.py` | Independently stress-tests executed code, splits, numerics, and statistical tests prior to integration. |
| **Referees & Chief** | `lab/graders.py` · `lab/chief.py` | Blind before/after evaluators across four orthogonal standards paired with non-dominated verdict reconciliation and null-pair calibration (`auditor.py`). |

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

# 2. Launch an autonomous discovery campaign
uv run infera \
  --url http://127.0.0.1:8837 \
  --rounds 3 \
  --turns 24 \
  --autonomy sandboxed \
  --workdir workdir_run1
```

Run the test suite:

```bash
uv run pytest
```

---

## Repository Structure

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
│   ├── skills/        # Packaged skills provisioned per turn
│   └── _support/      # CLI adapters & reference fixtures
└── tests/             # Unit, contract, store, MCP & end-to-end tests
```
