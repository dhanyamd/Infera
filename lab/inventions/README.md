# Infera — Research Inventions

Three distinct LLM training inventions discovered autonomously by Infera and verified on Modal GPUs (`H100`, `A100`, `L40S`, and `L4`). Each subfolder holds the full mechanism breakdown, baseline comparisons, code, and raw benchmark JSONs.

---

### 1. Fluon (`AlignTrust_Int8_Rel` / `AlignTrust_Int8_Clean`) — 4×–8× Smaller Optimizer That Beats Full-Precision Muon
*Folder:* [`01_fluon_optimizer/`](01_fluon_optimizer/README.md)

- **The Problem:** Training modern LLMs eats massive GPU memory just for optimizer state. Standard **AdamW** uses **200%** extra parameter memory, and even newer spectral optimizers like **Muon** still take **80%–98%** extra memory because they have to keep a separate full AdamW optimizer running on embeddings and 1D layers.
- **What We Invented:** Fluon is the **first single, AdamW-free 8-bit quantized optimizer** that adapts every hidden matrix step dynamically to its live weight RMS scale while tracking lightweight per-row variance on embeddings — cutting optimizer state down to just **`25.16%`** across the entire model with **zero** separate AdamW optimizer.
- **Verified Result (`124M GPT-2`, `157.3M` FineWeb-Edu tokens, Modal H100, `N=3` seeds):** Ranked **#1 overall (`41.24` perplexity)** — beating full-precision `Muon_Keller` (`41.61`), `Muon_8bit` (`42.32`), `AF-Muon` (`43.55`), and `AdamW` (`59.33`) while using **`3.9×` less optimizer memory than Muon** and **`7.9×` less than AdamW**.

---

### 2. `EMA-Aligned-Clip` (`Arm8_EMA_Aligned_Clip`) — Stopping Training Spikes Without Crushing Rare Knowledge
*Folder:* [`02_ema_aligned_clip/`](02_ema_aligned_clip/README.md)

- **The Problem:** Standard gradient clipping shrinks the *entire* update vector equally whenever a training spike occurs. While that stabilizes training, it accidentally **squashes fresh gradient updates for rare facts and long-tail tokens** — causing standard clipping to hurt rare-token learning worse than no clipping at all (`20.25` vs `19.95` rare-token loss).
- **What We Invented:** Instead of shrinking everything blindly, `EMA-Aligned-Clip` decomposes every gradient relative to past momentum: it **clips hard along the repeating momentum direction** (where runaway instability builds up) while leaving **new perpendicular directions completely untouched** so rare facts still learn at full strength.
- **Verified Result (Modal `L4` `N=8` seeds + `124M GPT-2` Modal `H100`):** Ranked **#1 across every benchmark**, boosting rare-fact accuracy by **`+6.9` percentage points** (`0.693` vs `0.623` Global Clip) with the **lowest spike rate** on L4, and cutting **124M GPT-2 H100** perplexity from `1451.4` (`Global Clip`) / `1483.6` (`Unclipped`) down to **`1297.3` PPL** (`rare-token loss 15.67` vs `20.25`).

---

### 3. `RO_BOUNDED` & `RO_BOUNDED_MU` (`CustomLMHead`) — Stable `bfloat16` Output Heads Without Weight Explosion or Memory Waste
*Folder:* [`03_ro_bounded_lm_head/`](03_ro_bounded_lm_head/README.md)

- **The Problem:** Sharing weights between input embeddings and the output prediction layer saves memory, but in fast **`bfloat16` precision** the output layer fights the input layer: logit norms drift upward and spike under higher learning rates, while untying weights leaves low-frequency facts unreliable (`66.6%` rare-fact recall with large seed-to-seed variance).
- **What We Invented:** Replaced the raw output linear weight with a **bounded geometric decomposition** of the shared embedding: (1) normalized input unit directions, (2) a learned **bounded magnitude scale** ($\le 16.0$) so logits physically cannot blow up, and (3) a compact **orthogonal low-rank residual** (`rank 16`) that lets the output head adjust predictions without corrupting input embeddings (plus mean-centering in `_MU`).
- **Verified Result (Pure `bfloat16` Multi-Query Recall & Language Modeling, Modal A100, `N=3` seeds):** **`RO_BOUNDED` reached `98.1%` rare-fact recall** (`+31.5` points over untied weights and `+18.0` points over mean-centered tied weights), while **`RO_BOUNDED_MU` reduced weight drift by >100× (`0.0038` vs `0.4517` tied)** and cut extreme learning-rate spikes **4×–6×**.

---

## Use Cases & Field Breakthroughs

### 1. Breaking the Optimizer Memory–Quality Frontier (`Fluon`)
- **The ML Bottleneck:** Until now, ML teams faced a hard ceiling: full-precision `Muon` wins on quality (`41.61` PPL) at **`97.57%`** optimizer state (because it still needs FP32 `AdamW` on embeddings/1D weights), `AdamW` burns **`200%`** state (`59.33` PPL), and prior quantized/AdamW-free attempts (`Muon_8bit`, `AF_Muon`) all lost perplexity (`42.32`–`43.55` PPL).
- **The Breakthrough:** **Fluon compresses total optimizer state across the entire model to `25.16%` (`3.9×` smaller than Muon, `7.9×` smaller than AdamW) with zero AdamW anywhere — and STILL ranks #1 overall (`41.24` PPL)**, beating full-precision `Muon_Keller`.
- **ML Use Cases:**
  - **Higher-Capacity Pretraining on Fixed Clusters:** Free `~72%–175%` parameter-equivalent VRAM straight back into larger batch sizes, longer context windows, or bigger architectures without adding GPUs.
  - **Full-Parameter Fine-Tuning & RLHF on Smaller Hardware:** Replace parameter-limited `LoRA` workarounds or weaker `AdamW_8bit` (`59.43` PPL) with full-model optimization where GPU memory previously wouldn't fit.

### 2. Fixing the Hidden Flaw in Standard Gradient Clipping (`EMA-Aligned-Clip`)
- **The ML Bottleneck:** Virtually every LLM training stack relies on global gradient norm clipping (`clip_grad_norm_`) to stop loss spikes — blindly scaling down *every* gradient direction equally. On `124M` GPT-2 (`FineWeb-Edu`), standard **Global Clip actually hurt rare tokens worse than no clipping (`20.25` vs `19.95` rare-token loss)**.
- **The Breakthrough:** Separating gradients along momentum EMA $m$ shows spikes build up along the aligned axis $g_\parallel$, while rare facts live orthogonally ($g_\perp$). Clipping *only* the excess aligned spike cuts L4 late spikes in half (`0.0007` vs `0.0014`–`0.0023`), boosts **`param_rare` accuracy `+6.9` pts**, and slashes `124M` GPT-2 rare-token loss from **`20.25` down to `15.67`** (`1297.3` vs `1451.4` PPL).
- **ML Use Cases:**
  - **Drop-In Upgrade to `clip_grad_norm_` for Pretraining:** Achieve both *fewer* late training spikes and *sharper* tail retention (`Zipf` + `MQAR` ranked #1 across `8` seeds) with zero extra model parameters.
  - **Continual Pretraining & Long-Tail Post-Training:** Preserve rare APIs, code symbols, scientific terms, and low-resource tokens during continual learning or domain adaptation instead of suppressing unfamiliar orthogonal gradients.

### 3. Eliminating the `bfloat16` Tied-vs-Untied LM Head Trade-Off (`RO_BOUNDED` / `RO_BOUNDED_MU`)
- **The ML Bottleneck:** In pure **`bfloat16`**, LLM architectures face an ugly split: **untied LM heads** double vocabulary VRAM and collapse to **`66.6% ± 25.3%`** rare-fact recall, while **tied weights** suffer `0.45` weight drift and **`344–522` Zipf spikes** under aggressive learning rates (`lr=0.02`).
- **The Breakthrough:** Replacing the raw output projection with a radially bounded (`gamma <= 16`) unit-embedding head + orthogonal rank-16 residual keeps weights tied while giving the head independent output capacity — hitting **`98.1%` rare-fact recall** (`+31.5` pts over untied), cutting weight drift **`>100×` (`0.0038`)**, and cutting extreme-LR spikes **`4×–6×`** in native `bfloat16`.
- **ML Use Cases:**
  - **Aggressive High-LR Pretraining in Pure `bfloat16`:** Train cleanly at higher learning rates (`lr=0.01–0.02`) without `FP32` master-head casts or softmax rounding explosion (`bf16_softmax_kl` cut to `7.51e-5`).
  - **Large-Vocab Multilingual & Compact Edge SLMs:** Keep tied-embedding memory savings (`V × d` stored once + tiny rank-16 residual) while matching or beating untied precision on long-tail tokens where vocabulary dominates total model RAM.

### Why All Three Together Matter for ML
Across optimizer memory (`Fluon`), gradient stabilization (`EMA-Aligned-Clip`), and output-head geometry (`RO_BOUNDED`), each discovery eliminates a core training compromise once treated as unavoidable — delivering **4×–8× smaller optimizer state without accuracy loss**, **fewer spikes without starving rare gradients**, and **98.1% rare recall in pure `bfloat16`**.

---

## Completed ML Science Discovery (`Issue#18` → `Issue#19` → `Issue#20` / `Issue#22`)

Not every run is a drop-in optimizer trick — Infera also runs controlled architectural science and refuses to hype a failed control.

### 4. Span-vs-Window Softmax Placement Law (`Belief#12`, `Belief#13`, `Belief#14`) — *Verified at `4L` (`N=6`) & Generalized to `8L` `1:7` (`N=4`)*
- **The Problem:** Modern long-context hybrids (Qwen3.5, Nemotron-H, Granite 4, Kimi Linear) mix fast linear/SSM layers with just a few expensive softmax attention layers. Recent papers contradict each other on **where** to put them — **front** (early) vs **back** (late).
- **What Infera Discovered:**
  1. **Caught its own shortcut (`Issue#18`):** With duplicate values allowed, our `CRITIC` caught that even an 8-layer pure-softmax baseline got stuck at the **key-blind ceiling (`13.8%`)** — stopping honestly instead of publishing a bogus win.
  2. **Found the real training bottleneck (`Belief#11`):** Factorial bisection proved **255 keys** learn cleanly, while **48+ values** or **8 layers** block induction — flipping the usual assumption that key matching is the hard part.
  3. **Proved the sign flip at `4L` (`Issue#19` / `Belief#12`, `6/6` seeds, `p = 0.03125`, zero shortcuts):** On a 4-layer `GatedDeltaNet` hybrid (`1` sliding-window attention + `3` recurrent layers, exact parameter & state parity, `perm_eval ≈ 0.25`, `R3 = 1.000`):
     - **Outside the window (`W=72`, `FAR`, `ρ_max = 1.56 > 1`):** **Front (`d=0`) holds `97.6%`**, while **Back (`d=3`) crashes to `20.1%`** (`Δ = −77.5` pts mean / `−90.4` pts median; `5/6` seeds trapped in the local-window shortcut basin).
     - **Inside the window (`W=128`, `ρ_max < 1`):** **Back (`d=3`) wins on speed & reliability** (`6/6` vs `5/6` transitions, **`1.8–2×` faster** to `95%`, converged median gap `+0.6%`).
  4. **Generalized front placement (`d=0`) to `8L (1:7)` & audited decay-gate escape (`Issue#20` / `Issue#22`, `Experiment#17`, `Artifact#12`, `Artifact#13`, `Belief#13` `[proven, 0.80]`, `Belief#14` `[proven, 0.78]`):**
     - When a quick `8L (1:7)`, `L=256`, `W=144` bridge (`Experiment#16`, `betas=(0.9,0.999)`) saw `d=0` stall at `ln(4)` (`0.262/0.245`, `0.249/0.253`), Infera sealed a strict Stage 0 kill-gate (`Issue#22`) at matched `L=128`, `W=72`, `AdamW betas=(0.9,0.98)`, native `flash-linear-attention==0.6.2` Triton kernels, exact `priml.cost` parity (`n_params=520,844`, `flops_total=28,339,644,416`, `bytes_state=512`), and unmodified `priml` `dt_bias=1.0` init (`experiments/issue20/run_issue20_sealed.py`).
     - **`8L` `d=0` solved both `NEAR` and out-of-window `FAR` on `3/4` seeds (`Belief#13`):** `s0 = 97.51% / 96.83%`, `s1 = 97.80% / 97.51%`, `s2 = 97.71% / 97.71%` (`s3 = 25.44% / 24.32%`), matching budget-matched `4L` (`Experiment#15`) within `[-0.39, +0.98]` pts with clean chance controls (`perm ≈ 0.25`, `perm_global ≈ 0.0625`, Bonferroni `p = 0.36`). This triggered `Issue#22`'s Stage 0 kill-gate, falsifying the `n_after = 7` depth-death premise.
     - **Decay-gate escape mechanism (`Belief#14`):** All `4/4` seeds spontaneously escaped `priml`'s `dt_bias=1.0` decay floor (median initial `α = 2.74e-5`, Jensen mean `0.0476`) past `α > 0.9` on at least one head — yet non-transitioned `s3` proved decay-floor escape alone unlocks only in-sequence value-set extraction (`FAR 6.9% → 24.7%`, `vl 2.11 → 1.40 ≈ ln 4`), not key→value induction.
- **Why It Matters & Scope:** Both competing camps in the literature are right in opposite `distance / window` regimes, and **early placement (`d=0`) generalizes from `4L (1:3)` to `8L (1:7)` without modifying `priml` initialization** (`Belief#12`, `Belief#13`, `Belief#14`). Isolating pure `L=256/W=144` vs `AdamW betas=(0.9,0.999)` effects on `Experiment#16` and full pretrained scale remain open future work.
