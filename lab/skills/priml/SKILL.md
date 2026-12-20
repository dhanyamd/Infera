---
name: priml
description: Composable PyTorch models, optimizers (Muon, NorMuon, CompositeOptimizer, FusedAdamW), training loops, roofline cost estimation (priml.cost), paired statistics, and domain baselines.
---

# `priml` Reference Guide

`priml` provides composable PyTorch architectures, matrix-aware optimizers, training loops, analytical roofline cost tracing, and statistical verification utilities built on `configgle`'s `Cls.Config(...) -> .make()` pattern.

## Core Modules

- **`priml.model`** — Composable layers and backbones (`Transformer`, `TransformerBlock`, `Attention`, `ValueGatedAttention`, `MultiHeadLatentAttention`, `KVCache`, `MoE`, `RMSNorm`, `SwiGLU`, `SwiGLUReluSquared`, `Embedding`, `Linear`, `RoPE`) plus domain models (`resnet`, `convnext`, `vnet`, `ggnn`, `graphormer`, `min_gru`, `whitening`, `ae`).
- **`priml.optimizers`** — Matrix and vector optimizers (`Muon`, `FusedMuon`, `NorMuon`, `FusedAdamW`, `AuxAdam`, `CompositeOptimizer`, `Newton`, `SignSGD`, `AdamATan2`), parameter routing (`priml.optimizers.parameter_filter`: `matching`, `excluding`, `complement`, `with_ndim`), and stateless schedule helpers (`remember_initial_lrs`, `apply_lr_scale`, `apply_lr_schedule`, `clip_grad_norm`).
- **`priml.train`** — Training scaffolding (`TrainLoop`, `EpochTrainLoop`, `TrainStep`, `GANTrainStep`, `EMA`, `EarlyStopping`, `Float8ModelQuantization`, `DataParallel`, `FullySharded`, `TensorParallel`, `Checkpointer`).
- **`priml.loss` & `priml.metrics`** — `CrossEntropyTokens`, `StablemaxTokens` (`priml.loss.token`), `SimpleLoss`, `WeightedSum`, `DiffusionLoss`, `LPIPSLoss`, `ACTLoss`, `PPO`, `ClippedPolicyLoss`, `contrastive_flow_loss`, `BitsPerByte`, `TopK`, `BinaryAccuracy`, `ROCAUC`, `Utilization`.
- **`priml.math`** — Pure-PyTorch `chunk_gated_delta_rule` and `recurrent_gated_delta_rule`, paired hypothesis tests (`paired_t_interval`, `paired_bootstrap_interval`, `holm`, `spearman`, `pca_power`), diffusion/flow matching (`priml.math.diffusion`), RL GAE (`priml.math.advantage`), quantization (`priml.math.quantization`), numerics (`matrix_signum_via_newtonschulz`, `ste_clamp`, `kahan_sum`), `dctnd`, `weyl_randn`, deterministic seeding, and stateless `schedules`.
- **`priml.cost` & `priml.testing.bfb`** — Analytical FLOPs, memory traffic, arithmetic intensity (`cost`, `peak`), and bitwise reproducibility (`host_agnostic_numerics`, `assert_bfb_against_golden`).
- **`priml.inference`, `priml.kernel`, `priml.memory`, `priml.compile`, `priml.data`, `priml.timer` & `priml.train.budget`** — KV-cache inference loops, Triton/custom kernel wrappers, memory/activation checkpointing, `torch.compile` helpers, dataset pipelines, wall-clock timers, and wall/FLOP budget accounting.
- **`priml.baselines`** — Reference domain configurations across language (`nanochat`, `kvcache`, `mlsbench`, `name_that_llm`), vision (`cifar10`, `imagenet`, `speedrundit`, `rsna_knee`), reasoning (`arcagi`, `sudoku`, `maze`, `convextok`), physical/time-series sciences (`oscillator`, `etth1`, `wellbore_geology`, `motor_imagery`, `casmi2026`), and RL (`craftax`).

## Common Patterns

### 1. Standalone PyTorch Optimizers
```python
from priml.optimizers import FusedAdamW, Muon

opt_2d = Muon(
    params_2d, lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5
)
opt_aux = FusedAdamW(
    params_aux, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
)
```

### 2. Per-Parameter Routing with `CompositeOptimizer`
```python
from configgle import PartialConfig
from priml.optimizers import CompositeOptimizer, FusedAdamW, NorMuon
from priml.optimizers.parameter_filter import excluding, matching

opt_cfg = CompositeOptimizer.Config(
    optimizers=[
        PartialConfig(FusedAdamW, lr=0.0049, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        NorMuon.Config(),
    ],
    select=[
        matching("lm_head"),
        excluding(NorMuon.eligible_tensor, "embed", "lm_head"),
    ],
    drop_empty=True,
)
opt = opt_cfg.make()(model)  # pass the nn.Module directly
```

## Live Inspection (`pkg-atlas` MCP) & Recipes

- Read [recipes.md](./recipes.md) in this directory for complete composition patterns, API contracts, custom `Config(Fig[...])` modules, paired statistical tests, and roofline cost examples.
- Use the **`pkg-atlas`** MCP tools (automatically attached for `PLANNER` and `CODER`) for live AST and runtime inspection across `priml` and `configgle`:
  - `atlas_packages()` — overview of indexed packages and module counts.
  - `atlas_modules(package="priml", prefix="...")` — browse modules and docstrings (`include_baselines=True` to include `priml.baselines.*`).
  - `atlas_search(query="...", kind="...")` — search classes, functions, `.Config` definitions, or fields.
  - `atlas_inspect(target="...")` — inspect exact signatures, docstrings, and inherited `.Config` fields.
  - `atlas_source(target="...")` — read exact source lines of any module, class, or baseline.
