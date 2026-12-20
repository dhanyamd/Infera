<div align="center">

# INFERA

### Self-Improving Autonomous Scientific Discovery over Epistemic Knowledge Graphs

<img width="1540" height="1040" alt="image" src="https://github.com/user-attachments/assets/8ab26604-fce1-4e9c-a2c3-1042de9240c9" />

</div>

---

Standard coding and research agents fail on real scientific R&D for three practical reasons:

1. **Partial Context & Hallucinated APIs:** Top-k vector search pulls only the loudest snippets, burying smaller/unexplored research threads, missing links across separate lines of work, and leaving agents to guess package signatures, compiler flags, or paper results instead of reading actual code and primary texts.
2. **Exit-0 Proxy Bias Instead of Real Falsification:** Typical agent loops edit a script, run a toy smoke check, see `exit 0`, and declare a win — with no matched baselines, no leak/split checks, no real GPU sweep, and no test designed to prove the hypothesis wrong.
3. **Lost State & Repeated Mistakes Across Rounds:** Passing raw chat transcripts from round to round fills context windows with stale guesses and dead code — agents forget which runs actually executed, which ideas were already disproved, and why a run failed.

Infera solves this with an end-to-end engineering pipeline: a typed epistemic knowledge graph (`trackinizer/`), zero-starvation 100%-DFS cluster comprehension (`corpus.py`, `explorer.py`), a persistent polyglot Context Engine and primary literature search (`pkg_atlas/`, `wesearch/`), isolated GPU/sandbox execution (`sandbox.py`, `modal_exec.py`, `sagent/`), independent code auditing (`critic.py`), and cross-round method updates.

---

## Architecture

```mermaid
flowchart LR
    G0[("Trackinizer Graph (Before)\nPostgreSQL · Typed Epistemic IR")] --> EXP["Explorer\n100% DFS Cluster & Unlinked Flow Map"]

    subgraph DISCOVERY["Tool-Trail-Gated Collective (sagent · claude · gemini)"]
        direction LR
        EXP --> SCI["Scientist\nCross-Cluster & External Synthesis"]
        SCI <-->|"Prior Art & Primary Texts"| RES["Researcher\nwesearch MCP · pkg-atlas MCP"]
        SCI --> PLN["Planner\nPre-Registered Protocol · configgle"]
        PLN --> COD["Coder\npkg-atlas MCP · sagent\n(priml optional for ML science)"]
        COD --> CRT["Critic\nRaw Code & Numerical Audit"]
        CRT -->|"Execution Defect"| COD
        CRT -->|"Protocol Flaw"| PLN
        CRT -->|"Cleared"| SCI
    end

    SCI --> G1[("Trackinizer Graph (After)\nVerified Issues & Beliefs")]

    subgraph EVAL["Blinded Orthogonal Evaluation & Method Evolution"]
        direction TB
        REF["Blind A/B Referees\nSubstance · Discovery · Coverage · Calibration"]
        CHF["Chief Reconciler\nPareto Verdict & MUTATED_SKILL.md"]
        REF --> CHF
    end

    G0 & G1 -->|"Side-Randomized Snapshot Pair"| REF
    CHF -.->|"Next-Round Method"| SCI
```

---

## Core Engineering

### 1. Epistemic Knowledge Graph & Zero-Starvation Traversal (`trackinizer/`, `corpus.py`, `explorer.py`)
Models scientific state as typed records (`Issue`, `Belief`, `Experiment`, `Paper`, `CodeChange`) linked by signed valence edges (`proves`, `disproves`, `narrows`, `requires`) in PostgreSQL. Partitions graphs deterministically into size-stratified `family`/`island` clusters interleaved round-robin so dense hubs never bury sparse branches, while parallel 100%-DFS readers extract cross-cluster parallels before synthesis begins.

### 2. Polyglot Context Engine (`lab/pkg_atlas/`)
Open-source 10-tool MCP server (`pkg-atlas`, `stdio` + hosted `streamable-http`) with flat zero-`$defs` schemas shared across every working role. Pairs live Python AST + MRO `.Config` reflection with persistent incremental SQLite FTS5 indexing across any UTF-8 language/DSL via universal symbol extraction (Rust, CUDA, SystemVerilog, Lean, Julia, Zig, etc.), CSV schemas, arXiv/PDFs, `sitemap.xml` crawls, and zero-exec `pypi:` / `npm:` / `crates:` / `github:` ingestion.

### 3. Blinded Orthogonal Evaluation & Pareto Method Evolution (`graders.py`, `auditor.py`, `chief.py`)
Prevents reward hacking by grading side-randomized `(Before, After)` graph snapshots across four non-compensatory axes — **Substance**, **Discovery**, **Coverage**, and **Calibration** — gated by null-pair flip-rate reliability audits. Non-dominated updates only are compiled into `MUTATED_SKILL.md` for subsequent rounds.

---

## Research Collective

| Role | Module | Responsibility |
| :--- | :--- | :--- |
| **Explorer** | `lab/explorer.py` | Partitions `family` & `island` clusters (`atlas.py`, `corpus.py`) and runs parallel full-DFS reads + unlinked flow extraction. |
| **Scientist** | `lab/scientist.py` | Synthesizes cross-cluster, internal, and external-frontier tensions into sealed `Issue`s; integrates only Critic-cleared findings. |
| **Researcher** | `lab/researcher.py` | Reconstructs prior art, primary derivations, reference implementations, and failure records via `wesearch`. |
| **Planner** | `lab/planner.py` | Designs discriminating experiments, baselines, controls, and regime-breaking stress checks with matched compute parity. |
| **Coder** | `lab/coder.py` | Inspects live APIs via `pkg-atlas`, runs core preflight checks, and executes local/Modal GPU experiments (`sandbox.py`, `modal_exec.py`). |
| **Critic** | `lab/critic.py` | Audits raw scripts, data splits, leak controls, numerical stability, and unmeasured regressions independently. |
| **Referees & Chief** | `lab/graders.py` · `lab/chief.py` | Runs blind randomized A/B verdicts over the 4 orthogonal axes + `auditor.py` null-pair probes and reconciles `MUTATED_SKILL.md`. |

---

## Quickstart

```bash
# Install environment (links local lab, trackinizer, wesearch, priml, configgle, sagent)
uv sync

# 1. Start a local Trackinizer graph server
uv run python -m trackinizer.server \
  --datadir /tmp/infera_pgdata \
  --port 8845 \
  --no-auth \
  --log-level WARNING

# 2. Launch a discovery campaign (claude, gemini, or sagent)
uv run infera \
  --url http://127.0.0.1:8845 \
  --cli claude \
  --rounds 3 \
  --turns 24 \
  --autonomy sandboxed \
  --workdir workdir_run1

# Optional: run with hybrid CODER on sagent or launch the live Ghostty TUI
uv run infera --url http://127.0.0.1:8845 --cli claude --coder-cli sagent --tui
uv run infera --tui --demo --domain ml
```

Run tests:

```bash
uv run pytest
```

---

## Repository Structure

```text
Infera/
├── AGENTS.md                   # Discipline-agnostic operational scientific protocol
├── README.md                   # Architecture, systems overview & usage
├── pyproject.toml              # Unified dependencies, package roots & CLI entrypoints
├── lab/                        # Core autonomous discovery engine
│   ├── __main__.py             # CLI runner (`infera`, `infera-lab`, `python -m lab`)
│   ├── campaign.py             # Multi-round orchestration & MUTATED_SKILL evolution
│   ├── round.py                # Concurrent wavefront scheduler & closure ledger
│   ├── contracts.py            # Typed handoff schemas, role isolation & seal gates
│   ├── atlas.py                # Connected component & island graph partitioning
│   ├── reader.py               # Live HTTP & snapshot graph reader + DFS renderer
│   ├── corpus.py               # Stratified cluster ordering & `graph.py` query CLI
│   ├── explorer.py             # Parallel cluster DFS comprehension & shared-thread extractor
│   ├── scientist.py            # Front synthesis, seal authoring & integration
│   ├── researcher.py           # Primary literature & reference implementation audit
│   ├── planner.py              # Experimental protocol, control & stress-test designer
│   ├── coder.py                # API-grounded execution & preflight engineer
│   ├── critic.py               # Independent code, split, leak & numerical adversary
│   ├── standard.py             # Versioned 4-axis scientific standard registry
│   ├── substance.py            # Falsifiability & refutation commitment evaluator
│   ├── discovery.py            # Consequential insight & rival-separation evaluator
│   ├── coverage.py             # External prior-art & field-coverage evaluator
│   ├── calibration.py          # Confidence-to-evidence alignment evaluator
│   ├── graders.py              # Blind side-randomized A/B referees
│   ├── auditor.py              # Null-pair flip-rate & referee reliability auditor
│   ├── chief.py                # Pareto non-dominated verdict & lesson reconciler
│   ├── tools.py                # Multi-CLI launcher (claude/gemini/sagent) & MCP/skills bench
│   ├── sandbox.py              # Isolated local execution sandbox
│   ├── modal_exec.py           # Remote Modal GPU execution bridge
│   ├── pkg_atlas/              # 10-tool AST/MRO + SQLite FTS5 polyglot Context Engine MCP (`pkg-atlas`)
│   ├── tui/                    # 12.5 Hz Ghostty/Textual + resvg-py Kitty Graphics UI (`infera-tui`)
│   ├── skills/                 # Dynamically linked skills (`trax`, `priml`, `configgle`)
│   └── _support/               # Adapters (`sagent_adapter.py`) & graph seeders (`seed_ml_science_graph.py`)
├── trackinizer/                # Epistemic graph server, PostgreSQL store, `trax` CLI & session IR adapters
├── wesearch/                   # Primary literature (`s2`, `openalex`) & web search MCP/tooling
├── priml/                      # Composable PyTorch layers, optimizers (`Muon`, `NorMuon`), cost & stats
├── configgle/                  # Typed `Cls.Config(...) -> .make()` hierarchical configuration system
├── sagent/                     # Multi-provider coding agent CLI, native search/remote tools & journal runtime
└── tests/                      # Unit, contract, database, MCP, TUI & end-to-end test suites
```

---

## Future Plan: Commercial Packaging & Remote Deployment

### 1. Closed-Source On-Premises Appliance (BYOC / Lab GPUs)
- **Compiled Multi-Stage Image:** Multi-stage Linux `Dockerfile` compiling `lab/`, `trackinizer/`, `wesearch/`, `pkg_atlas/`, and `sagent/` via Nuitka into native `.so`/ELF binaries and stripping `.py` source and `.git` history from the runtime layer.
- **In-Memory Asset Packing:** Embed internal skills, charters, rubrics, TUI stylesheets, and schema assets (`lab/skills/`, `AGENTS.md`, SQL/prompt templates) as encrypted byte constants inside the compiled binary rather than plaintext files on disk.
- **Signed Offline Licensing & Billing:** Pair private OCI pull credentials with an Ed25519-signed `INFERA_LICENSE_KEY` (verified locally via an embedded public key for org, seat/GPU caps, and expiry), enabling per-seat or GPU-tier licensing while lab data and GPUs stay completely inside their firewall.

### 2. Hosted Cloud Service (Optional SaaS / Standalone MCP)
- **Remote Polyglot Context Engine:** Run `pkg-atlas` over `streamable-http` (`/mcp`) with Bearer token auth (`token_verifier`), backed by **Turso** (remote SQLite `FTS5`) and **Cloudflare R2** (unpacked package/PDF cache).
- **Managed Control Plane:** Pair **Trackinizer** on **Neon / Supabase** PostgreSQL with serverless/container runners (**Cloud Run / HF Spaces / Modal**) for labs preferring metered hosted compute over on-prem execution.
