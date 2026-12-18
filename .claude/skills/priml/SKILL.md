---
name: priml
description: Full guide to priml (0.1.10) — when/how to compose Transformer/ML models, Muon/NorMuon/CompositeOptimizer, TrainLoop, BitsPerByte, roofline cost tracing (priml.cost), paired stats, and domain baselines.
---

# `priml` (`0.1.10`) Developer Guide for Experiments

`priml` is installed in `.venv` (`import priml`). Every configurable building block uses `configgle`'s `Cls.Config(...)` -> `.make()` factory pattern, and supports analytical roofline cost estimation via `priml.cost`.

## When to Use Which Module
- **`priml.model` & `priml.model.*`**: Composable layers/backbones (`Transformer`, `TransformerBlock`, `Attention`, `ValueGatedAttention`, `MultiHeadLatentAttention`, `KVCache`, `MoE`, `RMSNorm`, `SwiGLU`/`SwiGLUReluSquared`, `Embedding`, `Linear`, `RoPE`), plus domain architectures (`priml.model.{resnet,convnext,vnet,ggnn,graphormer,min_gru,whitening,ae}`).
- **`priml.optimizers` & `priml.optimizers.parameter_filter`**: Ready-to-use optimizers (`Muon`, `FusedMuon`, `NorMuon`, `FusedAdamW`, `AuxAdam`, `CompositeOptimizer`, `Newton`, `SignSGD`, `AdamATan2`), parameter routing (`matching`, `excluding`, `complement`, `with_ndim`), and stateless helpers (`remember_initial_lrs`, `apply_lr_schedule`, `clip_grad_norm`).
- **`priml.train` & `priml.train.epoch_loop`**: Modular training scaffolding (`TrainLoop`, `EpochTrainLoop`, `TrainStep`, `GANTrainStep`, `EMA`, `EarlyStopping`, `Float8ModelQuantization`, `DataParallel`, `FullySharded`, `TensorParallel`, `Checkpointer`, trackers).
- **`priml.loss`, `priml.loss.token` & `priml.metrics`**: `CrossEntropyTokens`, `StablemaxTokens`, `SimpleLoss`, `WeightedSum`, `DiffusionLoss`, `LPIPSLoss`, `ACTLoss`, `PPO`/`ClippedPolicyLoss`, `contrastive_flow_loss`, `BitsPerByte`, `TopK`, `BinaryAccuracy`, `ROCAUC`, `Utilization`.
- **`priml.math.*`**: Pure-Torch `chunk_gated_delta_rule`/`recurrent_gated_delta_rule`, statistical tests & MPS PCA (`paired_t_interval`, `paired_bootstrap_interval`, `holm`, `spearman`, `pca_power`), diffusion/flow matching (`priml.math.diffusion`), RL GAE (`priml.math.advantage`), quantization (`priml.math.quantization.*`), numerics (`matrix_signum_via_newtonschulz`, `ste_clamp`, `kahan_sum`), frequency (`dctnd`), probability (`weyl_randn`), seeds, and stateless `schedules`.
- **`priml.cost` & `priml.testing.bfb`**: Analytical FLOPs, bytes moved, arithmetic intensity (`cost`, `peak`), and bit-exact portability (`host_agnostic_numerics`, `assert_bfb_against_golden`).
- **`priml.baselines.*`**: Working domain configs across language (`nanochat`, `kvcache`, `mlsbench`, `name_that_llm`), vision (`cifar10`, `imagenet`, `speedrundit`, `rsna_knee`), reasoning (`arcagi`, `sudoku`, `maze`, `convextok`), science/time-series/chemistry (`oscillator`, `etth1`, `wellbore_geology`, `motor_imagery`, `casmi2026`), and RL (`craftax`).

## Quick Verified Patterns (`priml==0.1.10`)

### 1. Direct PyTorch Optimizers (Standalone or inside custom scripts)
```python
from priml.optimizers import Muon, FusedAdamW

opt_2d = Muon(
    params_2d, lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5
)
opt_aux = FusedAdamW(
    params_aux, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
)
```

### 2. Composite Per-Parameter Optimizer Routing (`CompositeOptimizer.Config`)
```python
from configgle import PartialConfig
from priml.optimizers import CompositeOptimizer, FusedAdamW, NorMuon
from priml.optimizers.parameter_filter import matching, excluding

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
opt = opt_cfg.make()(model)  # pass nn.Module, NOT model.named_parameters()
```

### 3. Complete Playbook & Live 793-Module Lookup (`priml-atlas` MCP)
- **MUST READ `.claude/skills/priml/recipes.md`** for **when to use each family**, how to write custom `Config(Fig[...])` + `.finalize()` blocks, Transformers/MLA/`KVCache`/`MoE`/`chunk_gated_delta_rule`, `TrainStep`/`TrainLoop`, paired `N>=6` statistical tests, caught gotchas (`RoPE.Config(channels_head=...)`, `priml.optimizers.parameter_filter`, `pca_power` on MPS), and `priml.cost`.
- **Use the `priml-atlas` MCP tools** for 100%-complete, zero-bloat live inspection across **all 793 `priml` modules (1,862 classes, 2,648 functions) + 17 `configgle` modules**:
  - `atlas_modules(package="priml", prefix="...")` — browse modules cleanly with docstrings & export counts (`include_baselines=True` for reference recipes).
  - `atlas_search(query="...", kind="...")` — find any class, function, `.Config`, `.Config` field, or module.
  - `atlas_inspect(target="...")` — get exact signatures, full docstrings, **all inherited + own `.Config` fields**, and methods (works on modules, classes, and short names like `CompositeOptimizer`).
  - `atlas_source(target="...")` — read exact source lines of any block or baseline (`priml.baselines.cifar10.experiments`, etc.).

```bash
uv run --no-sync python -c "import inspect, priml.optimizers as o; print(inspect.signature(o.NorMuon.__init__))"
```
