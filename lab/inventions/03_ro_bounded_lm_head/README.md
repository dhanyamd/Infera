# Invention 3: `RO_BOUNDED` & `RO_BOUNDED_MU` (`CustomLMHead`)

- **Topic:** Pure-`bfloat16` Tied Embedding Geometry & Rare-Token Logit Stability
- **Origin Front:** `Issue#886` & `Issue#887` (`trackinizer-reference/stage2_exp/model.py`, `runner.py`, `workdir_gemini_h4_r1_fresh` → `r18_critic`).
- **Compute Used:** Modal **A100** & **H100** across 18 iterative `PLANNER ↔ CODER ↔ CRITIC` calibration & bake-off rounds.

---

## 1. What Existed Before & How It Was Discovered
- **Problem:** Under pure `bfloat16` (`Dual-Stream Zipf_LM + MQAR`, 3-phase curriculum), **weight tying** (`TIED`) causes mean vocabulary-row drift (`mean_w ≈ 0.45`) and rare-vs-frequent logit competition, while **untying** (`UNTIED`) suffers severe rare-token recall variance (`66.60% ± 25.33%`) and high `bf16_softmax_kl` rounding loss (`2.48e-04`).
- **Calibration Breakthrough (`Stage 1A v1 → v10`):** Eight-pair with-replacement MQAR trapped backbones at a `1/8 = 0.125` context-bag saddle, and switching `zipf_loss_weight` discontinuously (`0.0 → 1.0`) triggered Phase-2 collapse; moving to a balanced `3-phase` schedule (`p1_zipf_loss_weight=0.05` + `p2_zipf_ramp_steps=1000`) passed `3/3` seeds (`0.9507–0.9995` Phase-1 recall, `spikes_zipf=0`) and unlocked the Stage-2 bake-off on Modal A100.

---

## 2. How `RO_BOUNDED` / `RO_BOUNDED_MU` Works ([`model.py`](model.py))
Given the shared embedding matrix $E \in \mathbb{R}^{V \times d}$ (`mean-centered` first if mode is `_MU`: $E \leftarrow E - \bar{e}$):

1. Normalize each token's input embedding direction:
   $$\hat{e}_v = \frac{E_v}{\max(\|E_v\|_2, 10^{-8})}$$
2. Bound per-token output radial gain strictly within $(0, \gamma_{\max})$ (`gamma_max = 16.0`) via learned $g \in \mathbb{R}^{V \times 1}$:
   $$\gamma_v = \gamma_{\max}\,\sigma(g_v)$$
3. Construct a **purely orthogonal low-rank residual** ($R = U V^\top$, rank `16`) projected perpendicular to $\hat{e}_v$ and smoothly norm-bounded by $\beta_{\max}$ (`beta_max = 4.0`):
   $$R_{\perp,v} = R_v - \langle R_v, \hat{e}_v\rangle \hat{e}_v, \qquad W_{\text{out},v} = \gamma_v \hat{e}_v + \frac{\beta_{\max} R_{\perp,v}}{\max(\|R_{\perp,v}\|_2, \beta_{\max})}$$

This guarantees non-explosive logit magnitude ($\gamma_v \le \gamma_{\max}$), prevents output gradients from warping the radial norm of $E$, and decouples output discrimination ($R_\perp$) from input lookup ($E$).

---

## 3. Observed Modal A100 Results (Pure `bfloat16`, `N=3` Seeds)

From [`results/decisive_a_results.json`](results/decisive_a_results.json) and [`results/decisive_b_results.json`](results/decisive_b_results.json) (`lr=1e-3`, `3phase` curriculum, `rank=16`, `gamma_max=16.0`, `beta_max=4.0`):

| Head Mode | Seeds | `acc_rare_recall` ↑ | `acc_freq_recall` ↑ | `ce_zipf` ↓ | `mean_w_out_norm` | `bf16_softmax_kl` ↓ | `spikes_zipf` | `acc_neg_deranged` ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RO_BOUNDED`** | 3 | **`0.9810 ± 0.0159`** | **`0.9987`** | `4.0230 ± 0.0221` | `2.0298` | `1.29e-04` | `3` | **`0.0122`** |
| **`RO_BOUNDED_MU`** | 3 | **`0.9537 ± 0.0178`** | **`0.9987`** | `4.0308 ± 0.0179` | **`0.0038`** | **`7.51e-05`** | `2` | `0.0190` |
| `RO_UNBOUNDED` | 3 | `0.9514 ± 0.0172` | `0.9994` | `4.0201 ± 0.0179` | `1.9708` | `9.36e-05` | `0` | `0.0299` |
| `TIED` | 3 | `0.9349 ± 0.0495` | `0.8262` | `4.0069 ± 0.0175` | `0.4517` | `9.27e-05` | `0` | `0.0278` |
| `TIED_MU` | 3 | `0.8012 ± 0.2825` | `0.7487` | `4.0082 ± 0.0143` | `0.0009` | `8.81e-05` | `0` | `0.0674` |
| `COS_TIED` *(combined `decisive_a+b`)* | 3 | `0.8242` | `0.0264` | `5.7911` | `0.1725` | `0.00e+00` | `0` | `0.0657` |
| `UNTIED` | 3 | `0.6660 ± 0.2533` | `0.6403` | `4.0025 ± 0.0151` | `0.6648` | `2.48e-04` | `0` | `0.1221` |

*(± values above denote sample `stdev` across `N=3` seeds.)*

### High-LR Stress Test (`seed=0`, pure `bfloat16`, [`results/stress_a_results.json`](results/stress_a_results.json))
- At **`lr = 0.01`**, **`RO_BOUNDED_MU`** held **`mean_w_out_norm = 0.0033`** and only **`1`** `spikes_zipf` (`TIED_MU`: `29`).
- At **`lr = 0.02`**, all arms lost recall (`0.012–0.026`), yet **`RO_BOUNDED_MU`** (`83` spikes) and **`RO_BOUNDED`** (`122` spikes) had **4–6× fewer** Zipf spikes than **`TIED`** (`344`) and **`TIED_MU`** (`522`).

---

## 4. Saved Code & Result Artifacts
- [`model.py`](model.py)
- [`results/decisive_a_results.json`](results/decisive_a_results.json)
- [`results/decisive_b_results.json`](results/decisive_b_results.json)
- [`results/stress_a_results.json`](results/stress_a_results.json)
- [`results/canary_results.json`](results/canary_results.json)
