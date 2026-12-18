# `priml` Complete Composition & "When to Use / How to Write" Playbook (`0.1.10`)

Every import path, class name, and signature below is verified against `priml==0.1.10` + `configgle` installed in `.venv`.

---

## Critical Gotchas Caught Live (Read First)

1. **`CompositeOptimizer.Config`** takes `Makeable`s (`PartialConfig(FusedAdamW, ...)` or `Muon.Config(...)` — NEVER bare `functools.partial`), and **`opt_cfg.make()(model)`** accepts the `nn.Module` (`model`), NOT `model.named_parameters()`.
2. **Parameter filters live in `priml.optimizers.parameter_filter`** (`excluding`, `matching`, `complement`, `with_ndim`, `trainable`, `everything`), NOT top-level `priml.optimizers`.
3. **Token losses live in `priml.loss.token`** (`CrossEntropyTokens`, `StablemaxTokens`, `MeanOverActive`, `MeanOverBatch`), wrapped via `SimpleLoss.Config(loss_fn=CrossEntropyTokens.Config(...), target_key="label")`.
4. **`RoPE.Config` defaults `channels_head=64`**: inside `Attention.Config(channels_in=D, num_heads=H, rope=RoPE.Config(channels_head=D // H))`, match `channels_head` explicitly unless `D // H == 64`.
5. **`priml.model.attention.gated_delta_net`** requires the optional `fla` CUDA package (not installed here). Use **`priml.math.gated_delta_rule`** (`chunk_gated_delta_rule`, `recurrent_gated_delta_rule`), which is pure PyTorch and runs anywhere (CPU / MPS / CUDA).
6. **Apple MPS compatibility**: `torch.linalg.eigh` is missing on some MPS builds — use `priml.math.stats.pca_power` instead of `pca_eigh` when running PCA on MPS.

---

## Quick Decision Table: When to Use What

| Goal / Problem | Reach For (`priml` Module) | Skip Rewriting From Scratch |
|---|---|---|
| Custom mechanism / layer that plugs into stacks & sweeps | `class Config(Fig["MyMod"])` + `@override def finalize` + `cfg.make()` | Custom YAML/dict glue |
| Autoregressive / encoder-decoder LM | `Transformer`, `TransformerBlock`, `Attention`/`ValueGatedAttention`/`MultiHeadLatentAttention`, `RoPE`/`RoPEMixed`, `RMSNorm`, `SwiGLU`/`SwiGLUReluSquared`, `KVCache`, `generate` | Standard causal mask / RoPE / KV cache |
| Pre-wired flagship LMs | `Qwen3`, `Qwen35`, `KimiK2`, `NanoChatLM` (`baselines.nanochat`) | Manual HF/NanoChat boilerplate |
| Mixture of Experts | `MoE` + `SigmoidRouter` (DS-V3/Kimi-K2 aux-loss-free) or `SoftmaxRouter` | Top-k scatter/gather routing |
| Linear RNN / SSM / Sequence Scan | `priml.math.gated_delta_rule` (`chunk_gated_delta_rule`, `recurrent_gated_delta_rule`), `priml.model.min_gru` (`MinGRU`, `MinGRUBlock`, `Highway`, `Scan`) | Naive sequential Python loops |
| Graphs / Relational / Molecules | `priml.model.graphormer` (`Graphormer`, `GraphAttention`, `GraphBlock`), `priml.model.ggnn` (`GGNN`, `GraphBatch`) | Ad-hoc adjacency message passing |
| Vision / Spatial / Medical / Diffusion AE | `priml.model.resnet` (`ResNet`), `convnext` (`ConvNeXt`), `vnet` (`VNet`), `MLPMixerBlock`, `MMDiTBlock`, `AdaLNZero`, `Patchify`/`Unpatchify`, `PCAWhiteningConv2d`, `ae` (`INVAE`, `RAE`, `VTP`) | Custom ResNet/ConvNeXt/UNet |
| Split matrix vs vector/embed optimizers | `CompositeOptimizer` + `Muon`/`FusedMuon`/`NorMuon` + `FusedAdamW`/`AuxAdam`/`SignSGD`/`Newton`/`AdamATan2` | Manual multi-optimizer `.step()` loops |
| LR schedules without scheduler state | `priml.math.schedules` (`warmup`, `cosine`, `polynomial`, `one_cycle`, `trapezoidal`, `multiply_schedules`) + `remember_initial_lrs` + `apply_lr_schedule` | Stateful `torch.optim.lr_scheduler` |
| Statistical rigor & paired evals (`N>=6`) | `priml.math.stats` (`paired_t_interval`, `paired_bootstrap_interval`, `holm`, `exact_binomial_bounds`, `paired_binary_table`, `spearman`, `jsd`, `pca_power`) | Hand-rolled t-tests / bootstrap |
| Losses & domain objectives | `SimpleLoss`, `WeightedSum`, `CrossEntropyTokens`, `StablemaxTokens`, `DiffusionLoss`, `LPIPSLoss`, `ACTLoss`, `PPO`/`ClippedPolicyLoss`, `contrastive_flow_loss` | Boilerplate loss wrappers |
| Metrics & tokenizers-agnostic LM eval | `BitsPerByte`, `TopK`, `BinaryAccuracy`, `ROCAUC`, `Utilization` | Token-dependent PPL comparisons |
| Diffusion & flow matching math | `priml.math.diffusion` (`target_v`, `target_eps`, `target_rectified_flow`, `ddpm_ddim`, `sample`, log-SNR schedules, CFG rescale) | Custom Euler/DDIM math |
| Quantization / STE / Numerically stable ops | `priml.math.quantization.*` (`lloyd_max`, `quantile_levels`, `quantize`), `priml.math.numeric` (`matrix_signum_via_newtonschulz`, `ste_clamp`, `ste_round`, `kahan_sum`, `softcap`, `l2norm`) | Unstable log/exp/NS code |
| Determinism & Weyl probes | `priml.math.seed` (`set_seed_local`, `salt`, `enable_determinism`), `priml.math.probability.weyl_randn`, `priml.testing.bfb` | Flaky unseeded baselines |
| Zero-GPU compute/memory budgeting | `priml.cost` (`cost`, `matmul_cost`, `elementwise_cost`, `reduction_cost`, `intensity`, `peak`, `utilization`) | Guessing FLOPs or bytes moved |

---

## 1. Standalone PyTorch + `priml` vs Full `TrainStep` / `TrainLoop`

- **Use standalone PyTorch + `priml` primitives (`priml.optimizers`, `priml.model`, `priml.math`, `priml.cost`)** for rapid hypothesis controls (`Stage 1` sanity checks, synthetic/spectral/ODE experiments, < 5 min runs) where custom inner loops are clearer than a full trainer.
- **Use `TrainStep` + `TrainLoop` (or `EpochTrainLoop`)** when running multi-arm `Stage 2` bakeoffs needing unified budgets (`train_budget_steps` / `train_budget_sec` / `train_budget_epochs`), gradient accumulation, `EMA`, checkpoints (`Checkpointer`), FSDP/DDP/TP (`FullySharded`, `DataParallel`, `TensorParallel`, `HybridSharded`), or `Float8ModelQuantization`.

---

## 2. Writing Custom Composable Models (`Config(Fig[...])` + `.finalize()`)

Match `priml`'s `(channels_in, channels_out)` inference contract so any custom operator drops straight into `TransformerBlock`, `Sequential`, or `configgle.traverse`:

```python
from __future__ import annotations
from dataclasses import KW_ONLY
from typing import Self, override
import torch
from torch import Tensor, nn
from configgle import Fig
from priml.model import Linear, RMSNorm, normal


class LowRankOrthoResidual(nn.Module):
    class Config(Fig["LowRankOrthoResidual"]):
        channels_in: int = -1
        channels_out: int = -1
        _: KW_ONLY
        rank: int = 8
        gamma: float = 0.1

        @override
        def finalize(self) -> Self:
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            elif self.channels_in == -1:
                self.channels_in = self.channels_out
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.norm = RMSNorm.Config(channels_in=config.channels_in).make()
        self.u = Linear.Config(
            channels_in=config.channels_in, channels_out=config.rank,
            bias=False, init_weight=normal,
        ).make()
        self.v = Linear.Config(
            channels_in=config.rank, channels_out=config.channels_out, bias=False,
        ).make()

    def forward(self, x: Tensor) -> Tensor:
        return x + self.config.gamma * self.v(self.u(self.norm(x)))
```

---

## 3. Sequence, Attention, KV-Cache, MoE & Recurrence (`priml.model` & `priml.math`)

### 3a. Transformer Stack (`Transformer` + `TransformerBlock` + `Attention` + `RoPE` + `SwiGLUReluSquared`)
```python
from priml.model import (
    Transformer, TransformerBlock, Attention, RoPE,
    SwiGLUReluSquared, RMSNorm, Embedding, Linear,
)

lm_cfg = Transformer.Config(
    channels_in=64,
    channels_out=128,   # vocab size on proj_out
    num_layers=2,
    proj_in=Embedding.Config(channels_in=128, channels_out=64),
    block=TransformerBlock.Config(
        attn=Attention.Config(
            num_heads=4,
            causal=True,
            rope=RoPE.Config(channels_head=16),  # must match 64 // 4
        ),
        ffn=SwiGLUReluSquared.Config(expansion=4.0, round_to=32),
        norm1=RMSNorm.Config(),
        norm2=RMSNorm.Config(),
    ),
    proj_out=Linear.Config(bias=False),
)
lm = lm_cfg.make()
```

### 3b. MLA (`MultiHeadLatentAttention`), `MoE`, & `KVCache`
```python
from priml.model.attention.mla import MultiHeadLatentAttention
from priml.model.attention.kvcache import KVCache
from priml.model import MoE, SigmoidRouter, SwiGLU

mla = MultiHeadLatentAttention.Config(
    channels_in=64, num_heads=4, channels_qk_nope_head=16,
    channels_qk_rope_head=8, channels_v_head=16,
    kv_lora_rank=16, q_lora_rank=32, causal=True,
).make()

moe = MoE.Config(
    channels_in=64,
    router=SigmoidRouter.Config(num_experts=4, top_k=2),
    expert=SwiGLU.Config(channels_hidden=128),
).make()

sym_cache = KVCache.alloc(batch=2, num_heads=4, max_seq=32, channels_head=16)
mla_cache = KVCache.alloc(batch=2, num_heads=1, max_seq=32, channels_head=16, channels_v_head=8)
```

### 3c. Linear Recurrence & SSMs (`chunk_gated_delta_rule`, `MinGRU`)
- Use `chunk_gated_delta_rule` / `recurrent_gated_delta_rule` (`priml.math.gated_delta_rule`) for linear delta-rule attention in pure PyTorch.
- Use `MinGRU` / `MinGRUBlock` / `Highway` (`priml.model.min_gru`) for fast scan-based gated recurrences (`[B, T, C]`).

### 3d. Graphs, Vision & Scientific Backbones (`priml.model.*`)
- **Graphs**: `Graphormer.Config(...)` (shortest-path + degree + multi-hop edge biases) or `GGNN.Config(...)` + `GraphBatch` (`priml.model.ggnn`).
- **Vision / Spatial / Patches**: `ResNet.Config(...)` (`priml.model.resnet`), `ConvNeXt.Config(...)` (`priml.model.convnext`), `VNet.Config(...)` (`priml.model.vnet`), `MLPMixerBlock`, `MMDiTBlock` + `AdaLNZero`, `PCAWhiteningConv2d` (`priml.model.whitening`).
- **Latent Autoencoders**: `INVAE`, `RAE`, `VTP` (`priml.model.ae.{invae,rae,vtp}`).

---

## 4. Optimizers, Parameter Filters & Stateless Schedules (`priml.optimizers`)

- **`Muon` / `FusedMuon` / `NorMuon`**: Use on 2D+ hidden linear/conv weights (`Muon.eligible_tensor`), NEVER on embeddings, LayerNorm/RMSNorm vectors, or classification/LM heads.
- **`FusedAdamW` / `AuxAdam`**: Use for embeddings, heads, 1D gains/biases, or baseline comparison.
- **`Newton`**: Exact-Hessian second-order optimizer for tiny/ill-conditioned problems (`requires_closure=True`, expects closure returning loss).
- **`SignSGD` / `AdamATan2`**: Extreme communication-constrained or scale-free gradient steps.
- **`CompositeOptimizer`**: Mix any subset cleanly into one optimizer via `select=[...]`:

```python
from functools import partial
import torch
from configgle import PartialConfig
from priml.optimizers import (
    CompositeOptimizer, FusedAdamW, Muon, NorMuon,
    apply_lr_scale, apply_lr_schedule, remember_initial_lrs, clip_grad_norm,
)
from priml.optimizers.parameter_filter import excluding, matching, complement
from priml.math.schedules import warmup, cosine, multiply_schedules

on_matrix = excluding(Muon.eligible_tensor, "embed", "lm_head", "proj_out")
opt_cfg = CompositeOptimizer.Config(
    optimizers=[
        PartialConfig(FusedAdamW, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0),
        Muon.Config(lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.01),
    ],
    select=[complement(on_matrix), on_matrix],
    drop_empty=True,
)
opt = opt_cfg.make()(lm)   # <-- pass nn.Module, NOT named_parameters()

sched = multiply_schedules(partial(warmup, fraction=0.1), cosine)
remember_initial_lrs([opt])   # expects an Iterable[Optimizer]
apply_lr_scale([opt], sched(0.5))
# or custom per-initial-lr mapping: apply_lr_schedule([opt], lambda lr0: lr0 * sched(0.5))
```

---

## 5. Losses, Metrics & Training Scaffolding (`priml.loss`, `priml.metrics`, `priml.train`)

```python
import torch
import torch.nn.functional as F
from configgle import PartialConfig
from priml.loss import SimpleLoss, WeightedSum
from priml.loss.token import CrossEntropyTokens, StablemaxTokens
from priml.metrics import BitsPerByte, TopK, BinaryAccuracy, Utilization

# Token CE or float64-stable Stablemax (keyword-only ignore_index)
ce = CrossEntropyTokens.Config(label_smoothing=0.05).make()
smax = StablemaxTokens.Config().make()
loss_tok = ce(logits, targets, ignore_index=-100)   # shape [B, S]

# Wrap plain PyTorch loss as {"loss": Tensor} for TrainStep via SimpleLoss
simple = SimpleLoss.Config(
    loss_fn=F.mse_loss, target_key="label", kwargs={"reduction": "none"},
).make()   # simple(pred, label=y) -> {"loss": Tensor}

# Multi-term loss: expects Makeables (PartialConfig), returns {"loss": total, "loss_0": ..., "loss_1": ...}
weighted = WeightedSum.Config(
    fns=[PartialConfig(F.mse_loss, reduction="none"), PartialConfig(F.l1_loss, reduction="none")],
    weights=[1.0, 0.25],
).make()
```

- **Other built-in objectives**: `DiffusionLoss` (`priml.loss`), `LPIPSLoss` (`priml.loss`), `ACTLoss` (`priml.loss.act`), `PPO` / `ClippedPolicyLoss` / `clipped_policy_loss` (`priml.loss.policy_gradient`), `contrastive_flow_loss` (`priml.loss.contrastive_flow`).
- **`TrainStep` & `TrainLoop` / `EpochTrainLoop`**: Subclass `TrainStep` + `class Config(Makes["MyStep"], TrainStep.Config, kw_only=True)` when you need checkpointing (`Checkpointer`), `EMA`, FSDP (`FullySharded`), DDP (`DataParallel`), `Float8ModelQuantization`, or `EpochTrainLoop` + `EarlyStopping`. Inspect `priml.baselines.cifar10.train_step` for a compact complete template.

---

## 6. Statistical Validation, Math Primitives & Roofline Cost (`priml.math`, `priml.cost`, `priml.testing`)

### 6a. Paired Multi-Trial Hypothesis Testing (`priml.math.stats`)
Use directly for `AGENTS.md` `N>=6` statistical verification and multiple-comparison adjustment:
- `paired_t_interval(diffs, level=0.95, min_pairs=6)`, `paired_bootstrap_interval`, `holm` (Holm-Bonferroni adjusted p-values), `exact_binomial_bounds`, `paired_binary_table`, `rate_difference_lower_bound`, `spearman`, `jsd`, `total_variation`, `pca_power` / `pca_svd` / `pca_eigh`.

### 6b. Numerics, Quantization, Diffusion, RL & Seeds (`priml.math.*`)
- **`priml.math.numeric`**: `matrix_signum_via_newtonschulz`, `matrix_signum_via_coefficients`, `ste_clamp`, `ste_round`, `kahan_sum`, `softcap`, `l2norm`, `safe_rsqrt`, `log1mexp`.
- **`priml.math.quantization.{fits,lloyd_max,nearest}`**: `lloyd_max`, `gaussian_levels`, `quantile_levels`, `moment_matched_levels`, `quantize`, `dequantize`.
- **`priml.math.diffusion`**: `target_v`, `target_eps`, `target_rectified_flow`, `ddpm_ddim`, `sample`, `log_snr_from_log_time_per_logtan`, `rescale_classifier_free_guidance`.
- **`priml.math.advantage`**: `generalized_advantage`, `q_lambda_targets`, `explained_variance`.
- **`priml.math.frequency`**: `dct1d`, `dctnd`, `idct1d`, `idctnd`.
- **`priml.math.seed` & `priml.math.probability`**: `set_seed_local`, `salt`, `enable_determinism`, `weyl_rand`, `weyl_randn`.

### 6c. Analytical Roofline Cost (`priml.cost`) & Bit-Determinism (`priml.testing.bfb`)
```python
import torch
from priml import cost as theoretical
from priml.model import Linear

lin_cfg = Linear.Config(channels_in=64, channels_out=128).finalize()
c = theoretical.cost(lin_cfg, batch_size=32, seq_len=128, dtype=torch.bfloat16)
print(c)   # prints primal/adjoint/total FLOPs, bytes, arithmetic intensity
print("Params:", c.params, "Active:", c.params_active, "State bytes:", c.bytes_state)
print("Peak table:", theoretical.peak()["h100", torch.bfloat16])
```
- Use `host_agnostic_numerics()` and `assert_bfb_against_golden(...)` (`priml.testing.bfb`) for bitwise reproducibility checks.

---

## 7. Domain Baselines Ready to Study / Fork (`priml.baselines.*`)

Do NOT restrict research to language models or FineWeb — inspect the domain matching your discovered front:
- **Language / KV / Attention**: `nanochat`, `kvcache`, `mlsbench`, `name_that_llm`
- **Vision / Diffusion / Medical**: `cifar10`, `imagenet`, `speedrundit`, `rsna_knee`
- **Reasoning / Discrete Optimization**: `arcagi`, `sudoku`, `maze`, `convextok`
- **Science / Time-Series / Physical / Chemistry**: `oscillator`, `etth1`, `wellbore_geology`, `motor_imagery`, `casmi2026`
- **RL / World Models**: `craftax`
