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

## Completed ML Science Discovery (Issue#18 → Issue#19 → Issue#20 / Issue#22)

Not every run is a drop-in optimizer trick — Infera also runs controlled architectural experiments and catches its own failed controls.

### 4. Span-vs-Window Softmax Placement Law (Belief#12, Belief#13, Belief#14)
- **The Problem:** Hybrid long-context models (Qwen3.5, Nemotron-H, Granite 4, Kimi Linear) mix fast recurrent/linear layers with a few expensive softmax attention layers. Recent papers contradict each other on where to put those softmax layers — near the front (early) or near the back (late).
- **The Finding:** Put softmax **early (front)** whenever retrieval spans exceed the attention window — otherwise back placement collapses from **97.6% to 20.1%**. Put softmax **late (back)** only when spans stay inside the window, where it converges **1.8–2× faster**. Early placement also scales cleanly from 4 layers (1:3) to 8 layers (1:7) with standard initialization.
- **How Infera Proved It:**
  - **Self-audit (Issue#18, Belief#11):** Our Critic caught a key-blind shortcut ceiling (13.8%) on an early setup instead of reporting a bogus win, then isolated the true bottleneck to large value vocabularies (48+ values) rather than key count (255 keys learned cleanly).
  - **4-layer sign flip (Issue#19, Belief#12, 6/6 seeds, p = 0.03125):** On a parameter- and state-matched 4L GatedDeltaNet hybrid (1 sliding-window attention + 3 recurrent layers):
    - Beyond the attention window (W=72, FAR): Front (layer 0) holds 97.6%, while Back (layer 3) collapses to 20.1% (5/6 seeds trapped in a local shortcut).
    - Inside the attention window (W=128): Back (layer 3) wins on speed and reliability (6/6 vs 5/6 seeds, 1.8–2× faster to 95%).
  - **Scales to 8L 1:7 (Issue#20 / Issue#22, Belief#13, Belief#14):** Front placement (layer 0) on an 8L 1:7 GatedDeltaNet hybrid with standard `priml` initialization (L=128, W=72, AdamW betas=(0.9, 0.98)) solved both NEAR and out-of-window FAR on 3/4 seeds (97.5%/96.8%, 97.8%/97.5%, 97.7%/97.7%; 4th seed stayed at 25.4%/24.3%). This falsified the assumption that 7 recurrent layers after attention kill recall, and showed that all 4/4 seeds naturally escape `priml`'s initial decay floor (necessary to read in-sequence values, though not sufficient alone for full key→value induction).
- **Why It Matters:** Both sides of the literature are right — just in opposite distance-vs-window regimes — and early placement works at 8L (1:7) without special initialization hacks. Longer-context L=256 / beta2 sensitivity and pretrained scale remain open future work.
