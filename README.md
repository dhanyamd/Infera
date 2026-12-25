<div align="center">

# INFERA

### Self-Improving Autonomous Scientific Discovery over Epistemic Knowledge 

<img width="1540" height="1040" alt="image" src="https://github.com/user-attachments/assets/8ab26604-fce1-4e9c-a2c3-1042de9240c9" />

</div>

---

Standard AI agents struggle on real research and engineering work for three simple, well-documented reasons:

1. **Unstructured data and scattered context:** Real R&D lives across messy experiment logs, codebases, papers, and spreadsheets. Dumping raw text or vector snippets into a prompt breaks cause-and-effect chains, hides connections between separate lines of work, and causes agents to miss smaller findings.
2. **API and paper hallucinations:** Models routinely guess library signatures, config flags, or paper results from stale training data — especially in fast-moving repos, custom toolchains, or unfamiliar domains — instead of checking primary sources and real code.
3. **Weak verification and skipped checks:** Agents often declare success after a basic smoke test passes, without checking for data leaks, comparing fairly against baselines, or running tests that could disprove their own answer.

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

1. **Epistemic Graph & Full-Cluster Traversal:** Stores issues, beliefs, experiments, papers, and code changes as typed records linked by directional evidence edges (`proves`, `disproves`, `narrows`, `requires`) in PostgreSQL. Splits the graph by top-level issue family and connected component into large, medium, and small clusters read round-robin by parallel DFS workers so smaller branches are never buried under dense hubs, surfacing cross-cluster links before hypothesis planning starts.
2. **Domain-Agnostic R&D & Multi-Use-Case Execution:** Built to operate without domain presets across ML systems, silicon/RTL verification, biotech/chemistry, quantitative modeling, physics simulation, and complex software/infrastructure debugging. Supports invention, mechanism discovery, hyperparameter/kernel optimization, regression diagnosis, and fault isolation under pre-registered controls, isolated sandbox execution, and independent adversarial code checks.
3. **Primary Context Engine (`pkg-atlas` MCP):** Open-source 20-tool MCP server shared across all 7 discovery roles (`--context` / `--context-scope`) and runnable standalone (`stdio` / HTTP / `--watch`). See [Primary Context Engine (`pkg-atlas` MCP)](#primary-context-engine-pkg-atlas-mcp) below.

---

## Primary Context Engine (`pkg-atlas` MCP)

Standard coding and RAG MCPs break down on real R&D because they only do 1-hop text lookup or only index code. `pkg-atlas` unifies four retrieval engines over one zero-setup SQLite primary store so every agent can pull exact primary evidence on demand across any domain:

- **Triple-Fusion Default Retrieval (`BM25` + `Neural Dense` + `HippoRAG 2 PPR` → Cross-Encoder):** Automatically uses cloud SOTA models (`Voyage voyage-code-3/rerank-2`, `OpenAI text-embedding-3-large`, `Gemini gemini-embedding-001`, `Cohere rerank-v3.5`, `Jina`) or config-driven local PyTorch transformers (`BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2` on MPS/CUDA/CPU) with automatic IVF ANN indexing at scale. Max-evidence fusion hits **100% Recall@1** on exact code/flags and paraphrased single-hop queries while preserving **multi-hop HippoRAG 2 bridges** (Recognition Memory + vectorized `scipy.sparse` undirected PPR) when the answer never mentions the query's words.
- **Structural Code Intelligence (`tree-sitter`):** Pure AST import disambiguation, leading doc-comment AST chunking, BFS blast-radius analysis (`atlas_callers`, `atlas_impact`), and Aider/RepoGraph-style directed PageRank repo maps (`atlas_repomap`) across Python, JS/TS, Rust, Go, Java, Bash, and SQL — plus exact `atlas_grep` and `atlas_git_context`.
- **Adaptive `N`-Hop `atlas_oracle` & Cross-Agent Memory:** Iteratively chases bridge concepts and call chains across up to `max_hops=5` with balanced per-origin citations, optional web search (`Exa` / `Tavily` / `wesearch`), multi-provider LLM synthesis, and 5-tier cross-agent memory + handoff packets (`atlas_memory_*`, `atlas_handoff`).
- **Universal Zero-Exec Ingestion (Any Domain, Any Format):** Indexes local repos, large logs/reports (`>512KB` head+tail preview), `.ipynb` notebooks, `.docx`/`.xlsx`/`.pptx`/`.epub`, `.pdf` folders, `.sqlite`/`.db`, `.npy`/`.npz` (`allow_pickle=False`), `.h5`/`.hdf5`, `.parquet`/`.jsonl`/`.csv`, local `.zip`/`.tar.*` archives, Obsidian `vault:`, `openapi:`, `hf:`, `github:`, `pypi:`, `npm:`, `crates:`, `go:`, `arxiv:`, `doi:`, JS-rendered web docs (`r.jina.ai`), and custom `register_connector` feeds.

```bash
# Attach lab repos, papers, notes, and datasets directly to an Infera campaign
uv run infera --url http://127.0.0.1:8845 --context ./lab_repo,./papers,vault:./notes,arxiv:2502.14802

# Or run pkg-atlas standalone for Cursor / Claude Code / Codex / Antigravity
uv run python -m lab.pkg_atlas --watch ./my_repo --scope my_repo
```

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

# 2. Launch a discovery campaign (CODER defaults to sagent; pass --coder-cli same to match --cli)
uv run infera \
  --url http://127.0.0.1:8845 \
  --cli claude \
  --rounds 3 \
  --turns 24 \
  --autonomy sandboxed \
  --workdir workdir_run1

# Optional: launch the live Ghostty Discovery TUI
uv run infera --url http://127.0.0.1:8845 --cli claude --tui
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
│   ├── pkg_atlas/              # 20-tool Triple-Fusion + HippoRAG-2 + Tree-Sitter Context Engine MCP (`pkg-atlas`)
│   ├── tui/                    # 12.5 Hz Ghostty/Textual + resvg-py Kitty Graphics UI (`infera-tui`)
│   ├── skills/                 # Dynamically linked skills (`trax`, `priml`, `configgle`)
│   ├── inventions/             # Discovered mechanisms, writeups, code & Modal GPU benchmark results
│   └── support/                # Adapters (`sagent_adapter.py`) & graph seeders (`seed_ml_science_graph.py`)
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
