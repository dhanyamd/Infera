# `priml` Composition Recipes & API Contracts

---

## Key API Contracts

1. **`CompositeOptimizer.Config`** expects `Makeable` entries (`PartialConfig(FusedAdamW, ...)` or `Muon.Config(...)`, not `functools.partial`), and **`opt_cfg.make()(model)`** takes the `nn.Module` (`model`), not `model.named_parameters()`.
2. **Parameter filters live in `priml.optimizers.parameter_filter`** (`excluding`, `matching`, `complement`, `with_ndim`, `trainable`, `everything`).
3. **Token losses live in `priml.loss.token`** (`CrossEntropyTokens`, `StablemaxTokens`, `MeanOverActive`, `MeanOverBatch`), wrapped via `SimpleLoss.Config(loss_fn=CrossEntropyTokens.Config(...), target_key="label")`.
4. **`RoPE.Config` defaults to `channels_head=64`**: inside `Attention.Config(channels_in=D, num_heads=H, rope=RoPE.Config(channels_head=D // H))`, set `channels_head` explicitly whenever `D // H != 64`.
5. **Linear delta-rule recurrence without optional CUDA extensions**: `priml.model.attention.gated_delta_net` requires the optional `fla` CUDA package; use **`priml.math.gated_delta_rule`** (`chunk_gated_delta_rule`, `recurrent_gated_delta_rule`) for pure-PyTorch execution on CPU, MPS, or CUDA.
6. **Apple MPS PCA**: use `priml.math.stats.pca_power` (or `pca_svd`) rather than `pca_eigh` on Apple MPS builds where `torch.linalg.eigh` is unavailable.

---

## Quick Decision Table

| Task | `priml` Module / Entry Point |
|---|---|
| Custom configurable layer or mechanism | `class Config(Fig["MyMod"])` + `@override def finalize` + `cfg.make()` |
| Autoregressive / encoder-decoder Transformer | `Transformer`, `TransformerBlock`, `Attention`, `ValueGatedAttention`, `MultiHeadLatentAttention`, `RoPE`, `RMSNorm`, `SwiGLU`, `SwiGLUReluSquared`, `KVCache`, `generate` |
| Pre-wired reference LMs | `Qwen3`, `Qwen35`, `KimiK2`, `NanoChatLM` (`priml.baselines.nanochat`) |
| Mixture of Experts | `MoE` + `SigmoidRouter` (aux-loss-free) or `SoftmaxRouter` |
| Linear RNN / SSM / sequence scan | `priml.math.gated_delta_rule` (`chunk_gated_delta_rule`, `recurrent_gated_delta_rule`), `priml.model.min_gru` (`MinGRU`, `MinGRUBlock`, `Highway`, `Scan`) |
| Graph & molecular backbones | `priml.model.graphormer` (`Graphormer`, `GraphAttention`), `priml.model.ggnn` (`GGNN`, `GraphBatch`) |
| Vision, spatial & diffusion backbones | `ResNet`, `ConvNeXt`, `VNet`, `MLPMixerBlock`, `MMDiTBlock`, `AdaLNZero`, `Patchify`, `PCAWhiteningConv2d`, `INVAE`, `RAE`, `VTP` |
| Hybrid matrix + vector optimization | `CompositeOptimizer` + `Muon`/`FusedMuon`/`NorMuon` + `FusedAdamW`/`AuxAdam`/`SignSGD`/`Newton`/`AdamATan2` |
| Stateless learning-rate schedules | `priml.math.schedules` (`warmup`, `cosine`, `polynomial`, `one_cycle`, `trapezoidal`, `multiply_schedules`) + `remember_initial_lrs` + `apply_lr_scale` |
| Paired multi-seed statistics (`N >= 6`) | `priml.math.stats` (`paired_t_interval`, `paired_bootstrap_interval`, `holm`, `exact_binomial_bounds`, `paired_binary_table`, `spearman`, `jsd`, `pca_power`) |
| Objectives & evaluation metrics | `SimpleLoss`, `WeightedSum`, `CrossEntropyTokens`, `StablemaxTokens`, `DiffusionLoss`, `LPIPSLoss`, `ACTLoss`, `PPO`, `BitsPerByte`, `TopK`, `BinaryAccuracy`, `ROCAUC`, `Utilization` |
| Analytical FLOP & memory roofline | `priml.cost` (`cost`, `matmul_cost`, `elementwise_cost`, `reduction_cost`, `intensity`, `peak`, `utilization`) |
| Determinism & Weyl probes | `priml.math.seed` (`set_seed_local`, `salt`, `enable_determinism`), `priml.math.probability.weyl_randn`, `priml.testing.bfb` |

---

## 1. Choosing Standalone Primitives vs. `TrainStep` / `TrainLoop`

- **Standalone PyTorch + `priml` primitives (`priml.optimizers`, `priml.model`, `priml.math`, `priml.cost`)**: Best for rapid mechanism controls, synthetic/spectral probes, and compact single-file experiments where an explicit training loop maximizes clarity.
- **`TrainStep` + `TrainLoop` / `EpochTrainLoop`**: Best for full multi-arm bake-offs needing unified step/time/epoch budgets, gradient accumulation, `EMA`, `Checkpointer`, `FullySharded` / `DataParallel` / `TensorParallel`, or `Float8ModelQuantization`.

---

## 2. Authoring Composable Modules (`Config(Fig[...])` + `.finalize()`)

Follow `(channels_in, channels_out)` inference so custom blocks compose cleanly inside `TransformerBlock`, `Sequential`, or `configgle.traverse`:

```python
from __future__ import annotations
from dataclasses import KW_ONLY
from typing import Self, override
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
            channels_in=config.channels_in,
            channels_out=config.rank,
            bias=False,
            init_weight=normal,
        ).make()
        self.v = Linear.Config(
            channels_in=config.rank,
            channels_out=config.channels_out,
            bias=False,
        ).make()

    def forward(self, x: Tensor) -> Tensor:
        return x + self.config.gamma * self.v(self.u(self.norm(x)))
```

---

## 3. Sequence, Attention, KV-Cache & MoE Composition

```python
from priml.model import (
    Attention,
    Embedding,
    Linear,
    MoE,
    RMSNorm,
    RoPE,
    SigmoidRouter,
    SwiGLU,
    SwiGLUReluSquared,
    Transformer,
    TransformerBlock,
)
from priml.model.attention.kvcache import KVCache
from priml.model.attention.mla import MultiHeadLatentAttention

lm = Transformer.Config(
    channels_in=64,
    channels_out=128,
    num_layers=2,
    proj_in=Embedding.Config(channels_in=128, channels_out=64),
    block=TransformerBlock.Config(
        attn=Attention.Config(
            num_heads=4,
            causal=True,
            rope=RoPE.Config(channels_head=16),  # matches 64 // 4
        ),
        ffn=SwiGLUReluSquared.Config(expansion=4.0, round_to=32),
        norm1=RMSNorm.Config(),
        norm2=RMSNorm.Config(),
    ),
    proj_out=Linear.Config(bias=False),
).make()

mla = MultiHeadLatentAttention.Config(
    channels_in=64,
    num_heads=4,
    channels_qk_nope_head=16,
    channels_qk_rope_head=8,
    channels_v_head=16,
    kv_lora_rank=16,
    q_lora_rank=32,
    causal=True,
).make()

moe = MoE.Config(
    channels_in=64,
    router=SigmoidRouter.Config(num_experts=4, top_k=2),
    expert=SwiGLU.Config(channels_hidden=128),
).make()

cache = KVCache.alloc(batch=2, num_heads=4, max_seq=32, channels_head=16)
```

---

## 4. Optimizers, Parameter Filters & Stateless Schedules

- **`Muon` / `FusedMuon` / `NorMuon`**: Apply only to 2D+ hidden linear/convolutional weights (`Muon.eligible_tensor`), excluding embeddings, 1D norm gains/biases, and output heads.
- **`FusedAdamW` / `AuxAdam`**: Apply to embeddings, output heads, 1D parameters, and AdamW baselines.

```python
from functools import partial
from configgle import PartialConfig
from priml.math.schedules import cosine, multiply_schedules, warmup
from priml.optimizers import (
    CompositeOptimizer,
    FusedAdamW,
    Muon,
    apply_lr_scale,
    remember_initial_lrs,
)
from priml.optimizers.parameter_filter import complement, excluding

on_matrix = excluding(Muon.eligible_tensor, "embed", "lm_head", "proj_out")
opt_cfg = CompositeOptimizer.Config(
    optimizers=[
        PartialConfig(FusedAdamW, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0),
        Muon.Config(lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.01),
    ],
    select=[complement(on_matrix), on_matrix],
    drop_empty=True,
)
opt = opt_cfg.make()(lm)

sched = multiply_schedules(partial(warmup, fraction=0.1), cosine)
remember_initial_lrs([opt])
apply_lr_scale([opt], sched(0.5))
```

---

## 5. Losses, Paired Statistical Verification & Roofline Cost

```python
import torch
import torch.nn.functional as F
from configgle import PartialConfig
from priml import cost as theoretical
from priml.loss import SimpleLoss, WeightedSum
from priml.loss.token import CrossEntropyTokens, StablemaxTokens
from priml.math.stats import holm, paired_bootstrap_interval, paired_t_interval
from priml.model import Linear

ce = CrossEntropyTokens.Config(label_smoothing=0.05).make()
smax = StablemaxTokens.Config().make()

weighted = WeightedSum.Config(
    fns=[PartialConfig(F.mse_loss, reduction="none"), PartialConfig(F.l1_loss, reduction="none")],
    weights=[1.0, 0.25],
).make()

lin_cfg = Linear.Config(channels_in=64, channels_out=128).finalize()
c = theoretical.cost(lin_cfg, batch_size=32, seq_len=128, dtype=torch.bfloat16)
```

---

## 6. Reference Domain Baselines (`priml.baselines.*`)

Use `atlas_modules(package="priml", include_baselines=True)` or `atlas_source(...)` to inspect reference implementations across domains:

- **Language & KV-Cache:** `nanochat`, `kvcache`, `mlsbench`, `name_that_llm`
- **Vision, Diffusion & Medical Imaging:** `cifar10`, `imagenet`, `speedrundit`, `rsna_knee`
- **Reasoning & Discrete Optimization:** `arcagi`, `sudoku`, `maze`, `convextok`
- **Physical Sciences, Time-Series & Chemistry:** `oscillator`, `etth1`, `wellbore_geology`, `motor_imagery`, `casmi2026`
- **Reinforcement Learning:** `craftax`
