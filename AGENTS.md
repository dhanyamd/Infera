# Universal Standalone Agent & Campaign Rules (`AGENTS.md`)

Any agent, model, or autonomous runner (`--cli claude|codex|gemini`, Antigravity, or fresh chat session) starting without prior conversation context operates by these rules. This file is **never modified by autonomous rounds** (`workdir_*/MUTATED_SKILL.md` is strictly per-workdir runtime output) and stays **100% topic- and discipline-agnostic** so it applies equally to any scientific or engineering domain.

## Operational Protocol

### 1. Multi-Channel External Discovery & Standard Incumbents
- **Never treat a single preprint server or abstract snippet as the field:** Alongside complete primary texts (full derivations, methods, experimental protocols, and appendices — never abstracts alone), examine reference implementations, datasets, practitioner reports, maintained benchmarks/registries, and public correction, replication, or defect records.
- **Benchmark against established domain workhorses first:** Evaluate every proposed mechanism head-to-head against the dominant field-proven incumbents practitioners actually rely on alongside recent challengers — never curate a comparison pool of only newer niche methods while omitting standard baselines.

### 2. Controls, Leak Audits, Split Balance & Fair Calibration
- **Verify unconstrained references and shuffled/null controls first:** Whenever early results show unexpected gains or beat an unconstrained reference anomalously, immediately audit input construction, information/future leakage, ordering assumptions, and isolated structural components rather than tuning parameters blindly.
- **Verify balanced evaluation splits:** Explicitly inspect deterministic, algebraic, or stratified split rules so target class/value distributions stay balanced across training and evaluation partitions without unintended bias or label inversion.
- **Calibrate every rival baseline per regime:** Run a fast single-trial scale/parameter calibration sweep for every baseline in each target regime prior to multi-trial evaluation so no rival is handicapped by defaults copied from a different method family.
- **Keep auxiliary anchors clean:** Anchor auxiliary objectives or estimators strictly on verified/clean reference observations rather than corrupting them on rejected negatives, and separate background/base-rate bias from conditional signal.

### 3. Boundary Stressing, Resource Parity & Honest Ablations
- **Push past comfortable nominal passes:** Iterate through diagnostic stages past theoretical capacity ceilings, extreme load/horizon/selection regimes, and degraded measurement/precision conditions, and evaluate realistic deployment constraints (zero-modification drop-in vs lightweight constrained adaptation on fixed systems).
- **Full resource parity & transparent ablations:** Account for every auxiliary parameter, state variable, or overhead byte-for-byte within matched budgets; confirm primary claims across multiple paired trials (`N>=6`) with two-sided statistical tests; and report null, failed, or non-essential ablations alongside positive results.
