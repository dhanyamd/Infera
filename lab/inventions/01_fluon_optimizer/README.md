# Invention 1: Fluon (`AlignTrust_Int8_Rel` / `AlignTrust_Int8_Clean`)

- **Topic:** Optimizer State Memory Compression & Spectral Quantization
- **Origin & Discovery Progression:** Evolved from Round 8 (`Issue#907` / `Belief#654` small-scale sweeps against calibrated `APOLLO`, `Scion`, `Adafactor`, `SOAP`, `Lion`, and `Hybrid_Muon_AdamW`) and scaled to **124M GPT-2 (`157.3M` FineWeb-Edu tokens)** on Modal **L40S** & **H100** (`trackinizer-reference/modal_opt_bench.py`, `run_gemini_hydrogen_r1/issue890_modal/fluon_*.py`).

---

## 1. What Existed Before
- Incumbent 2D spectral optimizers (`Muon_Keller`, `Muon_Moonlight`) consume **`97.57%`** optimizer state relative to FP32 parameters because they store high-precision momentum plus a separate full **AdamW** optimizer for embeddings and 1D layers.
- Quantized variants (`Muon_8bit` arXiv:2509.23106 at `80.56%` state; `MuonQ4` arXiv:2605.11396 at `72.83%` state) still retain an FP32 AdamW hybrid head/embedding block.
- `AF_Muon` (arXiv:2610.01395, `50.0%` state) drops AdamW on embeddings/1D using normalized BF16 first-moment buffers, but sacrifices validation perplexity (`43.55` PPL vs `41.61` `Muon_Keller`).

---

## 2. How Fluon Works (`modal_opt_bench.py`)
1. **Row-wise Stochastic INT8 Momentum (`0` AdamW):** Stores first momentum in signed `int8` (`mq`) with per-row float32 scales (`ms`), eliminating float32/bfloat16 momentum buffers across *all* parameter groups (`25.16%` total optimizer state vs FP32 weights).
2. **RMS-Matched Normalized Spectral Step (2D hidden layers):** Applies Newton-Schulz orthogonalization (`steps=5`), normalizes `u` to unit RMS, and scales the step dynamically by the live parameter RMS (`p_rms = p.float().pow(2).mean().sqrt().clamp_min(0.05)`) rather than Moonlight's static scalar factor.
3. **Row-wise Second Moment on Embeddings/1D (`vr`):** Instead of full per-element `v` or dropping second-moment adaptation completely (`AF_Muon`), stores a single row-mean scalar EMA `vr` per vocabulary row (`0.95` decay) for Adam-style conditioning at negligible byte overhead (`~0.06%`).
4. **Optional Alignment Modulation + SpikeGuard (`AlignTrust_Int8_Rel` vs `AlignTrust_Int8_Clean`):** Scales LR trust factor (`1.0..2.2x`) by gradient-momentum cosine EMA (`al`) and clips transient norm spikes against `ve` — later ablated cleanly to isolate speedup vs accuracy.

---

## 3. Observed Modal H100 Results (`124M GPT-2`, `FineWeb-Edu`, `157.3M` Tokens, `N=3` Seeds)

From [`results/main_results.json`](results/main_results.json) (seeds `101, 102, 103`, interior-calibrated LRs, `NVIDIA H100 80GB HBM3`):

| Rank | Optimizer | State (vs FP32) | Calibrated LR | Peak VRAM | Val Loss ↓ | Val PPL ↓ | Throughput |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`AlignTrust_Int8_Rel` (Fluon)** | **`25.16%`** | `0.03` | **`21,438.2 MB`** | **`3.7195 ± 0.0013`** | **`41.24 ± 0.06`** | `348,994 tok/s` |
| 2 | `Muon_Keller` (`BF16 + AdamW`) | `97.57%` | `0.06` | `21,785.2 MB` | `3.7284 ± 0.0022` | `41.61 ± 0.09` | `409,982 tok/s` |
| 3 | `Muon_Moonlight` (`BF16 + AdamW`) | `97.57%` | `0.005` | `21,785.2 MB` | `3.7418 ± 0.0030` | `42.17 ± 0.13` | `408,167 tok/s` |
| 4 | `Muon_8bit` (`arXiv:2509.23106` + `AdamW`) | `80.56%` | `0.005` | `21,700.5 MB` | `3.7452 ± 0.0027` | `42.32 ± 0.12` | `390,836 tok/s` |
| 5 | `MuonQ4` (`arXiv:2605.11396` + `AdamW`) | `72.83%` | `0.015` | `21,664.0 MB` | `3.8539 ± 0.0013` | `47.18 ± 0.06` | `305,495 tok/s` |
| 6 | `AdamW_FP32` | `200.00%` | `0.001` | `22,274.0 MB` | `4.0832 ± 0.0057` | `59.33 ± 0.34` | `439,307 tok/s` |
| 7 | `AdamW_8bit` (`bitsandbytes`) | `50.78%` | `0.001` | `21,555.2 MB` | `4.0848 ± 0.0053` | `59.43 ± 0.32` | `425,427 tok/s` |

*(± values above denote sample `stdev` across `N=3` seeds.)*

### Ablations & Head-to-Head (`N=3` H100, [`results/ablate_results.json`](results/ablate_results.json))

| Variant | State (vs FP32) | Val Loss ↓ | Val PPL ↓ | Throughput | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AlignTrust_Int8_Clean`** *(no Boost/SpikeGuard)* | **`25.16%`** | **`3.7209`** | **`41.30`** | **`381,156 tok/s`** | Dropping cosine Boost/SpikeGuard preserves accuracy (`41.30` vs `41.24`) while boosting H100 throughput `+9.2%`. |
| `AlignTrust_Int8_Hyb` *(with FP32 AdamW emb/1D)* | `80.56%` | `3.7208` | `41.30` | `366,495 tok/s` | Row-wise `vr` matches full FP32 AdamW embeddings at `<1/3` total state. |
| `AF_Muon` (`arXiv:2610.01395`, BF16 AdamW-free) | `50.00%` | `3.7738` | `43.55` | `407,550 tok/s` | `Fluon` uses ~`2×` less state (`25.16%` vs `50.0%`) and beats `AF_Muon` by **`-2.31` PPL**. |

---

## 4. Saved Result Artifacts
- [`results/main_results.json`](results/main_results.json)
- [`results/ablate_results.json`](results/ablate_results.json)
- [`results/controls_results.json`](results/controls_results.json)
- [`results/causal_ablation_results.json`](results/causal_ablation_results.json)
