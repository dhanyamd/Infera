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
