<div align="center">

# INFERA

### Autonomous Scientific Discovery over Epistemic Graphs

</div>

---

Most research agents fail for structural reasons, not reasoning strength: they read truncated fragments instead of global problem topology, mistake literature synthesis for novelty, test claims inside uncalibrated proxy runs, and judge progress inside the same context they write into.

**Infera** organizes discovery as a structured multi-agent system over an evolving epistemic graph—pairing full-topology comprehension and primary-literature grounding with isolated GPU experimentation, independent critique, and blinded multi-axis evaluation.

---

## Architecture

```mermaid
flowchart LR
    G0[("Epistemic Graph\n(State t)")] --> EXP["Explorer\nTopological Decomposition"]

    subgraph DISCOVERY["Discovery Wavefront"]
        direction LR
        EXP --> SCI["Scientist\nCross-Cluster Synthesis"]
        SCI <-->|"Prior Art & Counter-Evidence"| RES["Researcher\nPrimary Literature"]
        SCI --> PLN["Planner\nBaselines & Controls"]
        PLN --> COD["Coder\nPreflight & Compute"]
        COD --> CRT["Critic\nStatistical Review"]
        CRT -->|"Revise Code"| COD
        CRT -->|"Refine Design"| PLN
        CRT -->|"Cleared"| SCI
    end

    SCI --> G1[("Epistemic Graph\n(State t + 1)")]

    subgraph EVAL["Orthogonal Evaluation Plane"]
        direction TB
        REF["Blind Referees\nSubstance · Discovery\nCoverage · Calibration"]
        CHF["Pareto Reconciler\n& Strategy Evolution"]
        REF --> CHF
    end

    G0 & G1 -->|"Randomized Pair"| REF
    CHF -.->|"Method Update"| SCI
```

---

## Research Collective

| Role | Module | Scope |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions connected families and islands (`atlas.py`) via parallel reads so frontier selection sees the entire graph. |
| **Scientist** | `lab/scientist.py` | Surfaces cross-cluster tensions into falsifiable research fronts and integrates cleared empirical outcomes into calibrated beliefs. |
| **Researcher** | `lab/researcher.py` | Inspects full primary texts, derivations, reference implementations, and benchmark errata before compute is allocated. |
| **Planner** | `lab/planner.py` | Formulates controlled experimental designs calibrated against established domain incumbents under matched budgets. |
| **Coder** | `lab/coder.py` | Inspects live API internals, validates core logic with automated preflight checks, and runs sweeps on local or cloud GPU compute (`sandbox.py`, `modal_exec.py`). |
| **Critic** | `lab/critic.py` | Stress-tests executed code, data splits, numerical stability, and statistical power prior to integration. |
| **Referees & Chief** | `lab/graders.py` · `lab/chief.py` | Scores blinded `(Before, After)` transitions independently across **Substance**, **Discovery**, **Coverage**, and **Calibration** without scalar averaging, paired with null-pair calibration (`auditor.py`). |

---

## Key Design Choices

- **Global Topology First:** Connected-component decomposition and parallel cluster mapping ensure hypotheses emerge from cross-cluster tensions across the whole corpus rather than local retrieval bias.
- **No Unchecked Integration:** Belief updates are gated on observed external literature checks, passing preflight and sandboxed GPU execution traces, and independent review of raw outputs.
- **Firewall & Non-Domination:** Evaluators are unreachable from the discovery loop and hold orthogonal axes without weighted sums, so gains on one standard cannot mask regressions on another; round-to-round method updates must declare both a target axis and an observable test.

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
