# Invention 2: `EMA-Aligned-Clip` (`Arm8_EMA_Aligned_Clip`)

- **Topic:** Directional Gradient Clipping & Rare-Token Learning Preservation
- **Origin Front:** `Issue#885` / `Issue#888` (`run_gemini_hydrogen_r1/issue890_modal/benchmark_env.py`, `fineweb_124m_h100.py`).
- **Compute Used:** Modal **L4** (`64` paired runs: `8 arms × 8 seeds`) + Modal **H100** (`124M GPT-2` FineWeb-Edu validation).

---

## 1. What Existed Before
- **Global Norm Clipping (`Arm2_GlobalGC`, `c=1.0`):** Rescales the entire gradient vector uniformly whenever total gradient norm bursts (`g <- alpha * g`), reducing late loss spikes at the cost of damping fresh, low-frequency **rare-token gradient directions** equally.
- **Z-Score / Adaptive Tensor Clipping (`ZClip`, `AdaGC`, `StableAdamW`):** Adapt step sizes or tensor-wise ceilings, yet none separated gradient energy along existing momentum from orthogonal innovation directions.

---

## 2. How `EMA-Aligned-Clip` Works (`benchmark_env.py` L832–L864)
At each step, compute the global projection of the current gradient $g$ onto AdamW's accumulated first-moment EMA direction $m$:

$$g_{\parallel} = \frac{\langle g, m \rangle}{\|m\|_2}$$

- Only if $|g_{\parallel}| > c_{\text{par}}$ (for example `c_par = 0.30` on `124M GPT-2`), subtract **only the excess aligned spike component** along $m / \|m\|_2$:

$$g \leftarrow g - \left(\frac{g_{\parallel} - \operatorname{sign}(g_{\parallel})\, c_{\text{par}}}{\|m\|_2}\right) m$$

- **The orthogonal component $g_\perp = g - g_\parallel \frac{m}{\|m\|_2}$ passes completely unclipped** — preventing spike-suppression from starving rare tokens and novel recall circuits.

---

## 3. Observed Modal Results

### A. Modal L4 Multi-Seed Mechanistic Benchmark (`N=8` paired seeds, [`results/stage2_analysis.json`](results/stage2_analysis.json))

| Arm | `param_rare` Acc ↑ | `2–6` Exposure Acc ↑ | `mqar_rare` Acc ↑ | `zipf` Loss ↓ | Late Spike Rate ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arm8_EMA_Aligned_Clip`** | **`0.6931`** (`+0.0690` vs Unclipped) | **`0.7032`** | **`0.1497`** | **`3.0046`** | **`0.0007`** |
| `Arm1_Unclipped` | `0.6240` | `0.6242` | `0.1318` | `3.0100` | `0.0014` |
| `Arm2_GlobalGC` | `0.6231` | `0.6257` | `0.1309` | `3.0113` | `0.0023` |
| `Arm3_ZClip` | `0.6194` | `0.6189` | `0.1235` | `3.0123` | `0.0023` |
| `Arm4_AdaGC` | `0.6151` | `0.6128` | `0.1333` | `3.0118` | `0.0019` |
| `Arm5_StableAdamW` | `0.6039` | `0.6041` | `0.1267` | `3.0125` | `0.0023` |

### B. Modal H100 `124M GPT-2` (`FineWeb-Edu`, Seeds `101, 102`, `c_par = 0.30`, [`results/fineweb_124m_h100.json`](results/fineweb_124m_h100.json))

| Arm | Seed 101 Val Loss (PPL) | Seed 102 Val Loss (PPL) | Mean Val Loss ↓ (Mean PPL) | Mean Rare-Token Loss ↓ | Mean Clip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arm8_EMA_Aligned_Clip`** | **`7.1077`** (`1221.38`) | **`7.2249`** (`1373.27`) | **`7.1663`** (**`1297.3`**) | **`15.6741`** | `54.5%` |
| `Arm2_GlobalGC` (`c=1.0`) | `7.2872` (`1461.46`) | `7.2733` (`1441.31`) | `7.2803` (`1451.4`) | `20.2481` *(worse than unclipped!)* | `79.9%` |
| `Arm1_Unclipped` | `7.3172` (`1505.97`) | `7.2870` (`1461.20`) | `7.3021` (`1483.6`) | `19.9541` | `0.0%` |

---

## 4. Saved Result Artifacts
- [`results/fineweb_124m_h100.json`](results/fineweb_124m_h100.json)
- [`results/stage2_analysis.json`](results/stage2_analysis.json)
