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

## Audited ML Science Runs (Non-Invention / Open Frontiers)

Not every autonomous research run produces a drop-in invention immediately — and Infera is explicitly built **not to fake a win when a control fails**. Below is the latest audited discovery front from the ML Science corpus (`http://127.0.0.1:8846`).

### Hybrid SSM + Softmax Placement (`Issue#18` → `Issue#19`) — *Status: Diagnostic Finding Proven (`Belief#10`), Primary Hypothesis Untested*
*Corpus records:* `Issue#18` (`stopped`), `Experiment#13` (`50/50` Modal T4 cells, `sha256: 664fe21b...`), `Artifact#9` (`CRITIC` audit), `Belief#10` (`proven`, `0.84`), `Issue#19` (`active` follow-up).

- **The Problem Front (Why It Matters for ML):** Fast long-context hybrids (e.g., Jamba, Qwen3.5 / Gated DeltaNet stacks) mix cheap `O(L)` linear/SSM layers with a tiny budget (1–2 layers) of expensive `O(L²)` full-softmax attention layers. Recent literature contradicts itself on **where** to spend those softmax layers — *early* (`compute-then-carry`) vs *middle/late* (`carry-then-spend`). `Issue#18` tested whether the span-to-window ratio `ρ = g/W` triggers a sign flip between the two regimes.
- **What Was Actually Discovered (`Belief#10` — Narrow Diagnostic Finding, *Not* a New Architecture):**
  - On an 8-layer `d_model=64` hybrid (1 softmax + 7 pure-torch `GatedDeltaNet` layers, `485,900` params, `512` state bytes, `L=128`, `n_pairs=8`, `V=256`, `n=6` paired seeds, Modal T4), moving the single softmax layer from late (`d=7`) to early (`d=0`) flipped accuracy from global chance (`1/256 ≈ 0.0039`) to near the in-sequence ceiling at `W=96` (`0.0940/0.0876` vs `0.0037/0.0038`, `Δ = −0.0903/−0.0837`, `p = 0.03125`) and `W=128` (`0.1370/0.1330` vs `0.0039/0.0047`, `Δ = −0.1331/−0.1283`, `p = 0.03125`), with no flip at `W96_far` (`ρ = 1.109`). `W=24` (`p ≥ 0.50`) and the `R3` counting control (`early ≈ 0.485, late ≈ 0.483–0.487, p = 1.0`) stayed flat at chance.
- **What the Independent `CRITIC` Caught (`Artifact#9` — Why This Was *Not* Claimed as a Breakthrough):**
  - Values were sampled **with replacement** from `V=256`, creating duplicate-value bias (`P(≥1 dup) = 0.104577`) and an exact multinomial **key-blind Bayes-optimal ceiling of `0.138178`** (`CE = 2.060580`).
  - Even the 8-layer `pure_softmax_ref` failed the sealed `>= 95%` NEAR recall gate, stopping at `0.1382/0.1343` (`val_loss = 2.2728`, `perm_eval = 0.1426/0.1350`). Because permuting key–value assignments left accuracy unchanged, the run measured **unordered value-set extraction**, *not* genuine key→value induction.
  - Accordingly, `Issue#18` was **stopped** per its own positive-control rule, and `Belief#6` (`unproven`, `0.67`) was **not** falsified on genuine MQAR.
- **Real ML Science Value & Next Step (`Issue#19`):**
  - **Value demonstrated today:** Shows the autonomous loop enforces real scientific integrity — catching a subtle benchmark-design shortcut automatically instead of publishing a bogus claim against established prior art.
  - **Target use cases once `Issue#19` solves genuine key→value recall** (sampling values *without replacement*, passing `>= 95%` pure-softmax gate with `perm_eval → ~1/N`, learnable `R3` control `> 85%`, `n ≥ 8` paired seeds): a principled layer-placement law telling labs building long-context coding/RAG/edge hybrid LLMs **exactly where to place their scarce softmax layers** without burning GPU-hours on blind trial-and-error.
