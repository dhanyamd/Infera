# Infera — Discovered Research Inventions

Three distinct, independently discovered LLM training mechanisms produced by autonomous research rounds on Modal GPUs (across optimizers, gradient clipping, and low-precision output head geometry).

| # | Invention | Origin Front | Problem Solved | Key Result | Folder |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Fluon (`AlignTrust_Int8_Rel` / `AlignTrust_Int8_Clean`)** | Optimizer State & Spectral Quantization | Replaces mixed `Muon + AdamW` (`80–98%` state) with a single stochastic-INT8 RMS-scaled optimizer | **#1 on 124M GPT-2 (`157.3M` FineWeb-Edu, H100 `N=3`)**: `41.24 ± 0.06` PPL at **`25.16%`** optimizer state (`3.9×` smaller than Muon, `0` AdamW) | [01_fluon_optimizer](01_fluon_optimizer/README.md) |
| 2 | **`EMA-Aligned-Clip` (`Arm8_EMA_Aligned_Clip`)** | Gradient Clipping & Rare-Token Learning (`Issue#885` / `Issue#888`) | Standard global clipping shrinks orthogonal tail updates alongside spike bursts, stalling rare-token recall | **#1 across L4 (`64` runs) & 124M H100**: `+6.90 pp` rare recall on Modal L4; **`1297.3` PPL (`15.67` rare loss)** vs Global Clip `1451.4` (`20.25` rare loss) | [02_ema_aligned_clip](02_ema_aligned_clip/README.md) |
| 3 | **`RO_BOUNDED` & `RO_BOUNDED_MU` (`CustomLMHead`)** | BF16 Tied-Embedding & Softmax Geometry (`Issue#886` / `Issue#887`) | Pure `bfloat16` weight tying couples input reading and output logits while unconstrained norms spike/drift | **Modal A100 (`N=3`, pure BF16 `zipf_mqar`)**: **`98.10%` rare recall** (`+31.5 pts` vs `UNTIED`, `+18.0 pts` vs `TIED_MU`); `RO_BOUNDED_MU` cuts `mean_w` drift to `0.0038` | [03_ro_bounded_lm_head](03_ro_bounded_lm_head/README.md) |
