"""Issue#20 / Issue#22 — Sealed Staged 8L (1:7) Softmax Placement Program (Modal A100, native FLA Triton).

Implements the exact sealed design in Issue#22 (narrowing Issue#20):
  - Native flash-linear-attention Triton kernel ONLY (NO pure-torch fallback monkey-patch)
  - AdamW(betas=(0.9, 0.98), wd=0.01 on >=2D non-embed/non-norm/non-bias, 0.0 elsewhere)
  - 2% linear warmup then CONSTANT LR (cosine prohibited)
  - timeout=1800 per cell, max_containers=8
  - Incremental JSONL persistence to workdir_claude_scientist_new/issue20_out/cells_cache.jsonl
  - Per-row parity, SHA, version, and per-eval-step decay-gate telemetry
    (A_log min/med/max, dt_bias min/med/max, mean(exp(g)), frac(exp(g)>0.9))

Stages (CLI --stage):
  preflight   : CUDA/FLA/init/window/parity smoke checks + ref8L_W16_s0 (8k steps)
  stage0      : L/W confound gate (8L 1:7 d=0 priml init, L=128, W=72, s0..s3, 16k)
  stage1a     : R-init diagnostic (8L 1:7 d=0 fla_dt init, s0..s3, 16k)
  stage1b     : R-formation exclusion (8L 1:7 d=7 priml init, s0..s3, 16k)
  stage1b_fla : Optional 2-seed fallback (8L 1:7 d=7 fla_dt init, s0..s1, 16k)
  stage1c     : Calibrated non-associative control r3_fixed_slot_noisy (d in {0,4,7}, s0..s1, 8k)
  stage2a_n4  : Branch A (priml) interior depths d in {2,4,6}, s0..s3 (12 cells)
  stage2a_s45 : Branch A (priml) extend d in {0,2,4,6,7} to s4..s5 (10 cells -> n=6)
  stage2a_s67 : Branch A (priml) escalate specified --depths to s6..s7 (-> n=8)
  stage2b_n4  : Branch B (fla_dt) d in {2,4,6,7}, s0..s3 (16 cells)
  stage2b_s47 : Branch B (fla_dt) escalate specified --depths to s4..s7 (-> n=8)
  analyze     : Recompute exact 2^n paired sign-flip tests, transition counts, medians, CIs, and V1-V3 plots
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/Users/dhanyamd/Projects/alphaseek/Infera")
TREEKLE_DIR = REPO_ROOT / ".venv/lib/python3.14/site-packages/treekle"
OUT_DIR = REPO_ROOT / "workdir_claude_scientist_new/issue20_out"
CACHE_PATH = OUT_DIR / "cells_cache.jsonl"
PREFLIGHT_PATH = OUT_DIR / "preflight.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libturbojpeg0-dev", "libgl1", "libglib2.0-0", "git")
    .uv_pip_install(
        "torch",
        "torchvision",
        "numpy",
        "jaxtyping",
        "typeguard",
        "typing_extensions",
        "scipy",
        "wrapt",
        "pillow",
        "pyturbojpeg",
        "imagesize",
        "imageio-ffmpeg",
        "opencv-contrib-python-headless",
        "webp",
        "tqdm",
        "safetensors",
        "huggingface_hub",
        "einops",
        "flash-linear-attention",
    )
    .add_local_dir(str(REPO_ROOT / "priml"), remote_path="/work/priml", copy=False, ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO_ROOT / "configgle"), remote_path="/work/configgle", copy=False, ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(TREEKLE_DIR), remote_path="/work/treekle", copy=False, ignore=["__pycache__", "*.pyc"])
)

app = modal.App("infera-issue20-sealed")


def _script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _cell_key(cfg: dict[str, Any]) -> str:
    canon = {
        "stage": str(cfg["stage"]),
        "name": str(cfg["name"]),
        "init_mode": str(cfg.get("init_mode", "priml")),
        "mode": str(cfg.get("mode", "mqar")),
        "depths": [int(d) for d in cfg["depths"]],
        "n_layers": int(cfg.get("n_layers", 8)),
        "d_model": int(cfg.get("d_model", 64)),
        "n_heads": int(cfg.get("n_heads", 2)),
        "seq_len": int(cfg.get("seq_len", 128)),
        "window": int(cfg.get("window", 72)),
        "n_pairs": int(cfg.get("n_pairs", 4)),
        "n_vals": int(cfg.get("n_vals", 16)),
        "n_keys": int(cfg.get("n_keys", 255)),
        "seed": int(cfg["seed"]),
        "lr": float(cfg.get("lr", 1e-3)),
        "betas": [float(b) for b in cfg.get("betas", [0.9, 0.98])],
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "batch_size": int(cfg.get("batch_size", 64)),
        "steps": int(cfg.get("steps", 16000)),
        "warmup_frac": float(cfg.get("warmup_frac", 0.02)),
        "eval_every": int(cfg.get("eval_every", 2000)),
        "eval_batches": int(cfg.get("eval_batches", 16)),
        "r3_eps": float(cfg.get("r3_eps", 0.25)),
        "force_fp32": bool(cfg.get("force_fp32", True)),
    }
    return json.dumps(canon, sort_keys=True)


def _load_cache(script_sha: str | None = None) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not CACHE_PATH.exists():
        return cache
    for line in CACHE_PATH.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != "ok" or "cell_key" not in row:
            continue
        if script_sha is not None and row.get("script_sha256") != script_sha:
            continue
        cache[row["cell_key"]] = row
    return cache


def _append_cache(row: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _base_cfg(
    stage: str,
    name: str,
    depths: list[int],
    seed: int,
    *,
    init_mode: str = "priml",
    mode: str = "mqar",
    window: int = 72,
    steps: int = 16000,
    eval_every: int = 2000,
    **overrides: Any,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "stage": stage,
        "name": name,
        "init_mode": init_mode,
        "mode": mode,
        "depths": list(depths),
        "n_layers": 8,
        "d_model": 64,
        "n_heads": 2,
        "seq_len": 128,
        "window": window,
        "n_pairs": 4,
        "n_vals": 16,
        "n_keys": 255,
        "seed": seed,
        "lr": 1e-3,
        "betas": [0.9, 0.98],
        "weight_decay": 0.01,
        "batch_size": 64,
        "steps": steps,
        "warmup_frac": 0.02,
        "eval_every": eval_every,
        "eval_batches": 16,
        "r3_eps": 0.25,
        "force_fp32": True,
    }
    cfg.update(overrides)
    return cfg


@app.function(image=image, gpu="A100", timeout=600)
def run_preflight_checks() -> dict[str, Any]:
    import os
    if "/work" not in sys.path:
        sys.path.insert(0, "/work")
    os.chdir("/tmp")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr
    import priml
    import priml.model.attention.gated_delta_net as gdn_mod
    from priml.cost import cost as priml_cost
    from priml.model.attention.attention import Attention
    from priml.model.attention.gated_delta_net import GatedDeltaNet
    from priml.model.attention.rope import RoPE
    from priml.model.transformer.block import TransformerBlock

    assert torch.cuda.is_available(), "CUDA required on Modal A100"
    gpu_name = torch.cuda.get_device_name(0)
    fla_version = str(getattr(fla, "__version__", "unknown"))
    priml_version = str(getattr(priml, "__version__", "unknown"))

    # Verify priml lazy import resolves to real fla.ops module (no pure-torch monkey-patch)
    wrapped = getattr(gdn_mod.chunk_gated_delta_rule, "__wrapped__", gdn_mod.chunk_gated_delta_rule)
    gdn_module_name = getattr(wrapped, "__module__", "")
    assert fla_chunk_gdr.__module__.startswith("fla."), f"Unexpected FLA module: {fla_chunk_gdr.__module__}"
    assert gdn_module_name.startswith("fla."), f"gdn_mod.chunk_gated_delta_rule resolved to {gdn_module_name!r}, expected fla.*"

    D, NH, CH, CK, CV = 64, 2, 32, 16, 16
    NLAYERS = 8
    L = 128
    W = 72
    BS = 64
    VOCAB = 1 + 255 + 16
    QPOS = [64, 65, 112, 113]
    device = "cuda"

    def build_model(depths: tuple[int, ...], init_mode: str, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        class _Stack(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(VOCAB, D)
                nn.init.normal_(self.embed.weight, std=0.02)
                s = set(depths)
                blocks = []
                for i in range(NLAYERS):
                    if i in s:
                        mixer = Attention.Config(
                            D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH)
                        ).finalize()
                    else:
                        mixer = GatedDeltaNet.Config(
                            D, D, num_heads_k=NH, num_heads_v=NH, channels_k_head=CK, channels_v_head=CV
                        ).finalize()
                    blocks.append(TransformerBlock.Config(D, D, attn=mixer).finalize().make())
                self.blocks = nn.ModuleList(blocks)
                self.norm = nn.LayerNorm(D)
                self.head = nn.Linear(D, VOCAB, bias=False)
                self.register_buffer("qpos_idx", torch.tensor(QPOS, dtype=torch.long), persistent=False)

                if init_mode == "fla_dt":
                    with torch.no_grad():
                        for blk in self.blocks:
                            if isinstance(blk.attn, GatedDeltaNet):
                                dt = torch.exp(
                                    torch.empty_like(blk.attn.dt_bias).uniform_(
                                        math.log(0.001), math.log(0.1)
                                    )
                                ).clamp_(min=1e-4)
                                inv_dt = dt + torch.log(-torch.expm1(-dt))
                                blk.attn.dt_bias.copy_(inv_dt)
                elif init_mode != "priml":
                    raise ValueError(f"Unknown init_mode: {init_mode}")

            def forward(self, tokens: torch.Tensor, win: int = -1) -> torch.Tensor:
                h = self.embed(tokens)
                for blk in self.blocks:
                    h = blk(h, window=win)
                return self.head(self.norm(h.index_select(1, self.qpos_idx)))

        return _Stack().to(device)

    # 1. Window cutoff exact test on single RoPE causal Attention block (W=72 and W=16)
    attn_blk = TransformerBlock.Config(
        D, D, attn=Attention.Config(D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH)).finalize()
    ).finalize().make().to(device).eval()
    cutoff_results: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        x1 = torch.randn(2, L, D, device=device)
        x2 = x1.clone()
        x2[:, 0, :] += 10.0
        for w_test in (16, 72):
            y1 = attn_blk(x1, window=w_test)
            y2 = attn_blk(x2, window=w_test)
            diff_at_w = float((y1[:, w_test, :] - y2[:, w_test, :]).abs().max().item())
            diff_at_w_p1 = float((y1[:, w_test + 1, :] - y2[:, w_test + 1, :]).abs().max().item())
            diff_after = float((y1[:, w_test + 1 :, :] - y2[:, w_test + 1 :, :]).abs().max().item())
            assert diff_at_w > 0.0, f"W={w_test}: expected nonzero diff at t={w_test}"
            assert diff_at_w_p1 == 0.0, f"W={w_test}: expected diff_at_W_plus_1 == 0.0, got {diff_at_w_p1}"
            assert diff_after == 0.0, f"W={w_test}: expected diff after W == 0.0, got {diff_after}"
            cutoff_results[f"W{w_test}"] = {
                "diff_at_W": diff_at_w,
                "diff_at_W_plus_1": diff_at_w_p1,
                "diff_after_W": diff_after,
            }

    # 2. Init verification + CUDA fp32 forward/backward smoke check
    def measure_alpha(m: nn.Module, x_tok: torch.Tensor) -> dict[str, float]:
        captured: list[tuple[GatedDeltaNet, torch.Tensor]] = []
        hooks = []
        for blk in m.blocks:
            if isinstance(blk.attn, GatedDeltaNet):
                def _hook(mod: nn.Module, inp: Any, out: torch.Tensor, gdn_ref: GatedDeltaNet = blk.attn) -> None:
                    captured.append((gdn_ref, out.detach()))
                hooks.append(blk.attn.proj_a.register_forward_hook(_hook))
        try:
            with torch.no_grad():
                _ = m(x_tok, win=W)
        finally:
            for h in hooks:
                h.remove()
        alphas = []
        for gdn_ref, a in captured:
            g = -gdn_ref.A_log.float().exp() * F.softplus(a.float() + gdn_ref.dt_bias)
            alphas.append(torch.exp(g).reshape(-1))
        all_a = torch.cat(alphas)
        return {
            "mean_alpha": float(all_a.mean().item()),
            "median_alpha": float(all_a.median().item()),
            "min_alpha": float(all_a.min().item()),
            "max_alpha": float(all_a.max().item()),
            "frac_alpha_gt_0p9": float((all_a > 0.9).float().mean().item()),
        }

    tk_smoke = torch.randint(1, VOCAB, (4, L), device=device)
    tg_smoke = torch.randint(256, VOCAB, (4, 4), device=device)
    init_stats: dict[str, dict[str, float]] = {}
    for im in ("priml", "fla_dt"):
        m = build_model((0,), im, seed=0)
        assert all(p.is_cuda for p in m.parameters())
        # Verify fp32 forward+backward succeeds on FLA Triton
        m.train()
        lg = m(tk_smoke, win=W)
        assert lg.dtype == torch.float32, f"Expected fp32 logits, got {lg.dtype}"
        loss = F.cross_entropy(lg.reshape(-1, VOCAB), tg_smoke.reshape(-1))
        loss.backward()
        m.zero_grad(set_to_none=True)
        stats = measure_alpha(m, tk_smoke)
        init_stats[im] = stats
        if im == "priml":
            # A ~ Uniform(0,16): exp(-E[A]*softplus(1)) = 2.74e-5 is the median,
            # while E[exp(-A*softplus(1))] = (1 - exp(-16c))/(16c) = 0.0476 (Jensen's inequality).
            assert stats["median_alpha"] < 1e-3 and stats["mean_alpha"] < 0.15, (
                f"priml init out of expected range: {stats}"
            )
        else:
            assert 0.40 <= stats["mean_alpha"] <= 0.999, f"fla_dt init mean_alpha={stats['mean_alpha']} outside [0.40, 0.999]"

    # 3. priml.cost parity check across d in {0,2,4,6,7} x init_mode in {priml, fla_dt}
    attn_cfg = TransformerBlock.Config(
        D, D, attn=Attention.Config(D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH)).finalize()
    ).finalize()
    gdn_cfg = TransformerBlock.Config(
        D, D, attn=GatedDeltaNet.Config(D, D, num_heads_k=NH, num_heads_v=NH, channels_k_head=CK, channels_v_head=CV).finalize()
    ).finalize()
    ca = priml_cost(attn_cfg, seq_len=L, batch_size=BS, dtype=torch.float32)
    cg = priml_cost(gdn_cfg, seq_len=L, batch_size=BS, dtype=torch.float32)

    parity_rows = []
    ref_tuple = None
    for d in (0, 2, 4, 6, 7):
        for im in ("priml", "fla_dt"):
            m = build_model((d,), im, seed=0)
            n_params = int(sum(p.numel() for p in m.parameters()))
            n_attn = 1
            n_gdn = NLAYERS - n_attn
            bytes_state = int(n_attn * ca.bytes_state + n_gdn * cg.bytes_state)
            block_params = int(n_attn * ca.params + n_gdn * cg.params)
            flops_total = int(
                n_attn * sum(v for k, v in ca.cells.items() if k[0] == "flops")
                + n_gdn * sum(v for k, v in cg.cells.items() if k[0] == "flops")
            )
            state_elements = int(n_gdn * NH * CK * CV)
            tup = (n_params, block_params, flops_total, bytes_state, state_elements, n_attn, n_gdn)
            if ref_tuple is None:
                ref_tuple = tup
            assert tup == ref_tuple, f"Parity mismatch at d={d}, init={im}: {tup} != {ref_tuple}"
            parity_rows.append({
                "d": d, "init_mode": im,
                "n_params": n_params, "block_params": block_params, "flops_total": flops_total,
                "bytes_state": bytes_state, "state_elements": state_elements,
                "n_attn": n_attn, "n_gdn": n_gdn,
            })

    # 4. Also verify R3 Bayes-optimal ceiling analytically
    eps = 0.25
    n_vals = 16
    bayes_ce = -(1.0 - eps) * math.log(1.0 - eps) - eps * math.log(eps / (n_vals - 1))

    res = {
        "status": "ok",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "fla_version": fla_version,
        "priml_version": priml_version,
        "gdn_module": gdn_module_name,
        "fla_chunk_gdr_module": fla_chunk_gdr.__module__,
        "fp32_fla_ok": True,
        "window_cutoffs": cutoff_results,
        "init_stats": init_stats,
        "parity_reference": parity_rows[0],
        "parity_all_identical": True,
        "parity_count": len(parity_rows),
        "r3_bayes_acc": 1.0 - eps,
        "r3_bayes_ce": round(bayes_ce, 6),
        "r3_floor_acc": 1.0 / n_vals,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.function(image=image, gpu="A100", timeout=1800, max_containers=8)
def run_cell(cfg: dict[str, Any]) -> dict[str, Any]:
    import os
    import time as _time

    if "/work" not in sys.path:
        sys.path.insert(0, "/work")
    os.chdir("/tmp")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr
    import priml
    import priml.model.attention.gated_delta_net as gdn_mod
    from priml.cost import cost as priml_cost
    from priml.model.attention.attention import Attention
    from priml.model.attention.gated_delta_net import GatedDeltaNet
    from priml.model.attention.rope import RoPE
    from priml.model.transformer.block import TransformerBlock

    assert torch.cuda.is_available(), "CUDA required on Modal A100"
    wrapped = getattr(gdn_mod.chunk_gated_delta_rule, "__wrapped__", gdn_mod.chunk_gated_delta_rule)
    gdn_module_name = getattr(wrapped, "__module__", "")
    assert fla_chunk_gdr.__module__.startswith("fla."), f"Unexpected FLA module: {fla_chunk_gdr.__module__}"
    assert gdn_module_name.startswith("fla."), f"Expected native FLA Triton, got {gdn_module_name!r}"

    device = "cuda"
    D = int(cfg["d_model"])
    NH = int(cfg["n_heads"])
    CH = D // NH
    CK = CV = CH // 2
    NLAYERS = int(cfg["n_layers"])
    N_PAIRS = int(cfg["n_pairs"])
    N_VALS = int(cfg["n_vals"])
    N_KEYS = int(cfg["n_keys"])
    L = int(cfg["seq_len"])
    KEY_LO, KEY_HI = 1, 1 + N_KEYS
    VAL_LO, VAL_HI = KEY_HI, KEY_HI + N_VALS
    VOCAB = VAL_HI
    NQ = N_PAIRS // 2
    NEAR_Q = list(range(64, 64 + NQ))
    FAR_Q = list(range(112, 112 + NQ))
    QPOS = NEAR_Q + FAR_Q
    assert 2 * N_PAIRS <= NEAR_Q[0]
    assert NEAR_Q[-1] < FAR_Q[0]
    assert FAR_Q[-1] < L

    depths = tuple(int(d) for d in cfg["depths"])
    init_mode = str(cfg["init_mode"])
    mode = str(cfg["mode"])
    window = int(cfg["window"])
    lr = float(cfg["lr"])
    betas = (float(cfg["betas"][0]), float(cfg["betas"][1]))
    wd = float(cfg["weight_decay"])
    steps = int(cfg["steps"])
    warmup_frac = float(cfg["warmup_frac"])
    seed = int(cfg["seed"])
    bs = int(cfg["batch_size"])
    eval_every = int(cfg["eval_every"])
    eval_batches = int(cfg["eval_batches"])
    r3_eps = float(cfg.get("r3_eps", 0.25))

    def make_batch(B: int, rng: torch.Generator, m: str) -> tuple[torch.Tensor, torch.Tensor]:
        keys = torch.argsort(torch.rand(B, N_KEYS, generator=rng), dim=1)[:, :N_PAIRS] + KEY_LO
        vals = torch.argsort(torch.rand(B, N_VALS, generator=rng), dim=1)[:, :N_PAIRS] + VAL_LO
        tokens = torch.zeros(B, L, dtype=torch.long)
        tokens[:, 0 : 2 * N_PAIRS : 2] = keys
        tokens[:, 1 : 2 * N_PAIRS : 2] = vals
        perm = torch.argsort(torch.rand(B, N_PAIRS, generator=rng), dim=1)
        q_pis = torch.cat([perm[:, :NQ], perm[:, NQ : 2 * NQ]], dim=1)
        tokens[:, QPOS] = keys.gather(1, q_pis)
        if m == "mqar":
            targets_q = vals.gather(1, q_pis)
        elif m == "permuted_key":
            rpis = torch.argsort(torch.rand(B, N_PAIRS, generator=rng), dim=1)[:, : 2 * NQ]
            targets_q = vals.gather(1, rpis)
        elif m == "permuted_key_global":
            targets_q = torch.randint(VAL_LO, VAL_HI, (B, 2 * NQ), generator=rng)
        elif m == "r3_fixed_slot_noisy":
            # Fixed slot copy: query slot j copies tokens[:, 1 + 2*j], independent of query key,
            # with deterministic uniform corruption eps=0.25 over the other (N_VALS - 1) values.
            slots = [1 + 2 * j for j in range(2 * NQ)]
            clean = tokens[:, slots].clone()
            corrupt = torch.rand(B, 2 * NQ, generator=rng) < r3_eps
            shift = torch.randint(1, N_VALS, (B, 2 * NQ), generator=rng)
            noisy = VAL_LO + ((clean - VAL_LO + shift) % N_VALS)
            targets_q = torch.where(corrupt, noisy, clean)
        else:
            raise ValueError(f"Unknown mode: {m}")
        return tokens.to(device), targets_q.to(device)

    class Stack8L(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, D)
            nn.init.normal_(self.embed.weight, std=0.02)
            s = set(depths)
            blocks = []
            for i in range(NLAYERS):
                if i in s:
                    mixer = Attention.Config(
                        D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH)
                    ).finalize()
                else:
                    mixer = GatedDeltaNet.Config(
                        D, D, num_heads_k=NH, num_heads_v=NH, channels_k_head=CK, channels_v_head=CV
                    ).finalize()
                blocks.append(TransformerBlock.Config(D, D, attn=mixer).finalize().make())
            self.blocks = nn.ModuleList(blocks)
            self.norm = nn.LayerNorm(D)
            self.head = nn.Linear(D, VOCAB, bias=False)
            self.register_buffer("qpos_idx", torch.tensor(QPOS, dtype=torch.long), persistent=False)

            if init_mode == "fla_dt":
                with torch.no_grad():
                    for blk in self.blocks:
                        if isinstance(blk.attn, GatedDeltaNet):
                            dt = torch.exp(
                                torch.empty_like(blk.attn.dt_bias).uniform_(
                                    math.log(0.001), math.log(0.1)
                                )
                            ).clamp_(min=1e-4)
                            inv_dt = dt + torch.log(-torch.expm1(-dt))
                            blk.attn.dt_bias.copy_(inv_dt)
            elif init_mode != "priml":
                raise ValueError(f"Unknown init_mode: {init_mode}")

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            h = self.embed(tokens)
            for blk in self.blocks:
                h = blk(h, window=window)
            return self.head(self.norm(h.index_select(1, self.qpos_idx)))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng_tr = torch.Generator().manual_seed(10000 + seed)
    model = Stack8L().to(device)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_attn = len(depths)
    n_gdn = NLAYERS - n_attn
    attn_cfg = TransformerBlock.Config(
        D, D, attn=Attention.Config(D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH)).finalize()
    ).finalize()
    gdn_cfg = TransformerBlock.Config(
        D, D, attn=GatedDeltaNet.Config(D, D, num_heads_k=NH, num_heads_v=NH, channels_k_head=CK, channels_v_head=CV).finalize()
    ).finalize()
    ca = priml_cost(attn_cfg, seq_len=L, batch_size=bs, dtype=torch.float32)
    cg = priml_cost(gdn_cfg, seq_len=L, batch_size=bs, dtype=torch.float32)
    bytes_state = int(n_attn * ca.bytes_state + n_gdn * cg.bytes_state)
    block_params = int(n_attn * ca.params + n_gdn * cg.params)
    cells_sum = int(n_attn * sum(ca.cells.values()) + n_gdn * sum(cg.cells.values()))
    flops_total = int(
        n_attn * sum(v for k, v in ca.cells.items() if k[0] == "flops")
        + n_gdn * sum(v for k, v in cg.cells.items() if k[0] == "flops")
    )
    bytes_total = int(
        n_attn * sum(v for k, v in ca.cells.items() if k[0] == "bytes")
        + n_gdn * sum(v for k, v in cg.cells.items() if k[0] == "bytes")
    )
    state_elements = int(n_gdn * NH * CK * CV)

    # Probe fp32 strictly (no silent bf16 mixing across arms).
    use_bf16 = False
    tk0, tg0 = make_batch(4, torch.Generator().manual_seed(0), mode)
    lg0 = model(tk0)
    F.cross_entropy(lg0.reshape(-1, VOCAB), tg0.reshape(-1)).backward()
    model.zero_grad(set_to_none=True)

    # Mandatory Fix 1: AdamW(betas=(0.9, 0.98)), wd=0.01 on >=2D non-embed/non-norm/non-bias ONLY.
    decay_params, nodecay_params = [], []
    nodecay_names: set[str] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed" not in name and "norm" not in name and not name.endswith(".bias"):
            decay_params.append(p)
        else:
            nodecay_params.append(p)
            nodecay_names.add(name)
    assert any("embed" in n for n in nodecay_names), "embed must have weight_decay=0.0"
    for name, _ in model.named_parameters():
        if "dt_bias" in name or "A_log" in name:
            assert name in nodecay_names, f"{name} must have weight_decay=0.0"

    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )

    def collect_gdn_telemetry(x_tok: torch.Tensor) -> tuple[list[dict[str, Any]], float | None, float | None]:
        gdn_layers: list[tuple[int, GatedDeltaNet]] = [
            (i, blk.attn) for i, blk in enumerate(model.blocks) if isinstance(blk.attn, GatedDeltaNet)
        ]
        if not gdn_layers:
            return [], None, None
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for idx, gdn_mod_i in gdn_layers:
            def _hook(mod: nn.Module, inp: Any, out: torch.Tensor, li: int = idx) -> None:
                captured[li] = out.detach()
            hooks.append(gdn_mod_i.proj_a.register_forward_hook(_hook))
        try:
            with torch.no_grad():
                _ = model(x_tok)
        finally:
            for h in hooks:
                h.remove()
        layer_rows = []
        alpha_means = []
        frac_09s = []
        for idx, gdn_mod_i in gdn_layers:
            a_log = gdn_mod_i.A_log.detach().float()
            dt_b = gdn_mod_i.dt_bias.detach().float()
            a_out = captured[idx].float()
            g = -a_log.exp() * F.softplus(a_out + dt_b)
            alpha = torch.exp(g)
            ma = float(alpha.mean().item())
            f09 = float((alpha > 0.9).float().mean().item())
            alpha_means.append(ma)
            frac_09s.append(f09)
            layer_rows.append({
                "layer": idx,
                "A_log_min": round(float(a_log.min().item()), 5),
                "A_log_med": round(float(a_log.median().item()), 5),
                "A_log_max": round(float(a_log.max().item()), 5),
                "dt_bias_min": round(float(dt_b.min().item()), 5),
                "dt_bias_med": round(float(dt_b.median().item()), 5),
                "dt_bias_max": round(float(dt_b.max().item()), 5),
                "mean_alpha": round(ma, 6),
                "median_alpha": round(float(alpha.median().item()), 6),
                "frac_alpha_gt_0p9": round(f09, 6),
                "mean_g": round(float(g.mean().item()), 5),
            })
        return layer_rows, round(sum(alpha_means) / len(alpha_means), 6), round(sum(frac_09s) / len(frac_09s), 6)

    def evaluate(m: str, with_gdn_stats: bool = False) -> tuple[float, float, float, list[dict[str, Any]], float | None, float | None]:
        model.eval()
        no = nt = fo = ft = 0
        vl = 0.0
        rng_e = torch.Generator().manual_seed(777000 + seed)
        first_tk: torch.Tensor | None = None
        with torch.no_grad():
            for bi in range(eval_batches):
                tk, tg = make_batch(bs, rng_e, m)
                if bi == 0:
                    first_tk = tk
                lg = model(tk)
                vl += F.cross_entropy(lg.reshape(-1, VOCAB), tg.reshape(-1)).item()
                pred = lg.argmax(dim=-1)
                no += int((pred[:, :NQ] == tg[:, :NQ]).sum().item())
                nt += bs * NQ
                fo += int((pred[:, NQ:] == tg[:, NQ:]).sum().item())
                ft += bs * NQ
        gdn_rows: list[dict[str, Any]] = []
        ma_all: float | None = None
        f09_all: float | None = None
        if with_gdn_stats and first_tk is not None:
            gdn_rows, ma_all, f09_all = collect_gdn_telemetry(first_tk)
        model.train()
        return no / nt, fo / ft, vl / eval_batches, gdn_rows, ma_all, f09_all

    t0 = _time.perf_counter()
    wu = max(1, int(steps * warmup_frac))
    f50_n = f50_f = f60_n = f60_f = f95_n = f95_f = None
    hist: list[dict[str, Any]] = []

    # Log step-0 baseline including initial decay gate statistics.
    na0, fa0, vl0, gdn0, ma0, f09_0 = evaluate(mode, with_gdn_stats=True)
    hist.append({
        "step": 0, "near": round(na0, 5), "far": round(fa0, 5), "vl": round(vl0, 5),
        "mean_alpha_all": ma0, "frac_alpha_gt_0p9_all": f09_0, "gdn": gdn0,
    })

    model.train()
    for step in range(1, steps + 1):
        cl = lr * step / wu if step <= wu else lr
        for pg in opt.param_groups:
            pg["lr"] = cl
        tk, tg = make_batch(bs, rng_tr, mode)
        opt.zero_grad(set_to_none=True)
        lg = model(tk)
        loss = F.cross_entropy(lg.reshape(-1, VOCAB), tg.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            na, fa, vl, gdn_r, ma_a, f09_a = evaluate(mode, with_gdn_stats=True)
            hist.append({
                "step": step, "near": round(na, 5), "far": round(fa, 5), "vl": round(vl, 5),
                "mean_alpha_all": ma_a, "frac_alpha_gt_0p9_all": f09_a, "gdn": gdn_r,
            })
            if f50_n is None and na >= 0.50:
                f50_n = step
            if f50_f is None and fa >= 0.50:
                f50_f = step
            if f60_n is None and na >= 0.60:
                f60_n = step
            if f60_f is None and fa >= 0.60:
                f60_f = step
            if f95_n is None and na >= 0.95:
                f95_n = step
            if f95_f is None and fa >= 0.95:
                f95_f = step
            print(
                f"  [{cfg['name']}] step {step:5d}: near={na:.4f} far={fa:.4f} vl={vl:.4f} "
                f"alpha={ma_a} >0.9={f09_a} ({_time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    elapsed_s = _time.perf_counter() - t0
    na, fa, vl, _, _, _ = evaluate(mode, with_gdn_stats=False)
    pna = pfa = gna = gfa = None
    if mode == "mqar":
        pna, pfa, _, _, _, _ = evaluate("permuted_key", with_gdn_stats=False)
        gna, gfa, _, _, _, _ = evaluate("permuted_key_global", with_gdn_stats=False)

    pair_span_near = NEAR_Q[-1] - 1
    pair_span_far = FAR_Q[-1] - 1
    rho_max_near = NEAR_Q[-1] / window
    rho_max_far = FAR_Q[-1] / window

    return {
        "status": "ok",
        "cell_key": cfg["_cell_key"],
        "name": cfg["name"],
        "stage": cfg["stage"],
        "init_mode": init_mode,
        "mode": mode,
        "depths": list(depths),
        "n_layers": NLAYERS,
        "seq_len": L,
        "window": window,
        "n_pairs": N_PAIRS,
        "n_vals": N_VALS,
        "n_keys": N_KEYS,
        "seed": seed,
        "lr": lr,
        "betas": list(betas),
        "weight_decay": wd,
        "schedule": "constant_after_warmup",
        "warmup_frac": warmup_frac,
        "steps": steps,
        "eval_every": eval_every,
        "eval_batches": eval_batches,
        "use_bf16": use_bf16,
        "kernel": "fla_triton",
        "gdn_module": gdn_module_name,
        "fla_version": str(getattr(fla, "__version__", "unknown")),
        "torch_version": torch.__version__,
        "priml_version": str(getattr(priml, "__version__", "unknown")),
        "gpu_name": torch.cuda.get_device_name(0),
        "script_sha256": cfg["_script_sha256"],
        "git_sha": cfg["_git_sha"],
        "n_params": n_params,
        "block_params": block_params,
        "flops_total": flops_total,
        "bytes_total": bytes_total,
        "cells_sum": cells_sum,
        "bytes_state": bytes_state,
        "state_elements": state_elements,
        "n_attn": n_attn,
        "n_gdn": n_gdn,
        "rho_max_near": round(rho_max_near, 4),
        "rho_max_far": round(rho_max_far, 4),
        "pair_span_near": round(pair_span_near / window, 4),
        "pair_span_far": round(pair_span_far / window, 4),
        "near_acc": round(na, 6),
        "far_acc": round(fa, 6),
        "val_loss": round(vl, 6),
        "perm_near": round(pna, 6) if pna is not None else None,
        "perm_far": round(pfa, 6) if pfa is not None else None,
        "perm_global_near": round(gna, 6) if gna is not None else None,
        "perm_global_far": round(gfa, 6) if gfa is not None else None,
        "f50_near": f50_n,
        "f50_far": f50_f,
        "f60_near": f60_n,
        "f60_far": f60_f,
        "f95_near": f95_n,
        "f95_far": f95_f,
        "ms_per_step": round(1000.0 * elapsed_s / steps, 3),
        "elapsed_s": round(elapsed_s, 1),
        "history": hist,
    }


def _dispatch(cfgs: list[dict[str, Any]], *, run_preflight_first: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    script_sha = _script_sha256()
    git_sha = _git_sha()
    cache = _load_cache(script_sha)

    done: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []
    for c in cfgs:
        ck = _cell_key(c)
        c["_cell_key"] = ck
        c["_script_sha256"] = script_sha
        c["_git_sha"] = git_sha
        if ck in cache:
            done.append(cache[ck])
        else:
            todo.append(c)

    print(f"[DISPATCH] total={len(cfgs)} cached={len(done)} to_run={len(todo)} (sha256={script_sha[:12]} git={git_sha[:12]})", flush=True)
    failures: list[dict[str, Any]] = []
    pf_res: dict[str, Any] | None = None
    if not todo and not run_preflight_first:
        return done, failures, pf_res

    with modal.enable_output():
        with app.run():
            if run_preflight_first:
                print("[PREFLIGHT] Running CUDA/FLA/init/window/parity smoke checks on Modal A100...", flush=True)
                pf_res = run_preflight_checks.remote()
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                PREFLIGHT_PATH.write_text(json.dumps(pf_res, indent=2))
                print(f"[PREFLIGHT OK] saved to {PREFLIGHT_PATH}", flush=True)
            if todo:
                for cfg, r in zip(todo, run_cell.map(todo, return_exceptions=True)):
                    if isinstance(r, BaseException):
                        print(f"  [ERR] {cfg['name']}: {r}", flush=True)
                        failures.append({"name": cfg["name"], "stage": cfg["stage"], "error": str(r)})
                    else:
                        done.append(r)
                        _append_cache(r)
                        ps = f" perm=({r['perm_near']:.3f}/{r['perm_far']:.3f})" if r["perm_near"] is not None else ""
                        a_end = r["history"][-1]["mean_alpha_all"] if r["history"] else None
                        print(
                            f"  [OK] {r['stage']:10s} {r['name']:24s} near={r['near_acc']:.4f} far={r['far_acc']:.4f} "
                            f"vl={r['val_loss']:.4f} f95=({r['f95_near']}/{r['f95_far']}){ps} a_end={a_end} ({r['elapsed_s']}s)",
                            flush=True,
                        )
    return done, failures, pf_res


def paired_perm_test(a: list[float], b: list[float]) -> dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test on Delta = a - b."""
    import numpy as np

    a_ = np.array(a, dtype=float)
    b_ = np.array(b, dtype=float)
    d = a_ - b_
    n = len(d)
    obs = float(d.mean())
    med = float(np.median(d))
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit_map = {
        2: 12.706204736432095, 3: 4.302652729911275, 4: 3.182446305284263,
        5: 2.7764451051977987, 6: 2.570581835636314, 7: 2.4469118487916806,
        8: 2.3646242515927844,
    }
    t_crit = t_crit_map.get(n, 1.96)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += -d[i] if (mask >> i) & 1 else d[i]
        if abs(s / n) >= abs(obs) - 1e-12:
            extreme += 1
    return {
        "n": n,
        "mean_a": round(float(a_.mean()), 5),
        "mean_b": round(float(b_.mean()), 5),
        "med_a": round(float(np.median(a_)), 5),
        "med_b": round(float(np.median(b_)), 5),
        "delta_mean": round(obs, 5),
        "delta_median": round(med, 5),
        "sd_paired": round(sd, 5),
        "ci95_lo": round(obs - t_crit * se, 5),
        "ci95_hi": round(obs + t_crit * se, 5),
        "p_two_sided": round(extreme / total, 6),
        "extreme": extreme,
        "total_perms": total,
        "floor_p": round(2.0 / total, 7),
        "per_seed_a": [round(float(x), 5) for x in a_],
        "per_seed_b": [round(float(x), 5) for x in b_],
        "per_seed_delta": [round(float(x), 5) for x in d],
    }


def analyze_and_plot() -> dict[str, Any]:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(_load_cache(None).values())
    if not rows:
        raise RuntimeError(f"No rows in {CACHE_PATH}")

    # Group latest ok row per (init_mode, mode, depth, window, seed) for MQAR / R3
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in rows:
        if r["mode"] == "mqar" and len(r["depths"]) == 1:
            k = ("mqar", r["init_mode"], r["depths"][0], r["window"], r["seed"])
            by_key[k] = r
        elif r["mode"] == "r3_fixed_slot_noisy" and len(r["depths"]) == 1:
            k = ("r3", r["init_mode"], r["depths"][0], r["window"], r["seed"])
            by_key[k] = r

    summary: dict[str, Any] = {"n_total_rows": len(rows), "groups": {}, "contrasts": {}}

    def summarize_group(tag: str, mode_k: str, init_m: str, depths_list: list[int], win: int = 72) -> dict[int, dict[int, dict[str, Any]]]:
        data: dict[int, dict[int, dict[str, Any]]] = {}
        grp = {}
        for d in depths_list:
            dmap = {k[4]: v for k, v in by_key.items() if k[:4] == (mode_k, init_m, d, win)}
            if not dmap:
                continue
            data[d] = dmap
            seeds = sorted(dmap)
            n = len(seeds)
            near = [dmap[s]["near_acc"] for s in seeds]
            far = [dmap[s]["far_acc"] for s in seeds]
            vl = [dmap[s]["val_loss"] for s in seeds]
            f95n = [dmap[s]["f95_near"] for s in seeds]
            f95f = [dmap[s]["f95_far"] for s in seeds]
            f60n = [dmap[s]["f60_near"] for s in seeds]
            f60f = [dmap[s]["f60_far"] for s in seeds]
            grp[str(d)] = {
                "n": n, "seeds": seeds,
                "near_mean": round(float(np.mean(near)), 5), "near_med": round(float(np.median(near)), 5),
                "far_mean": round(float(np.mean(far)), 5), "far_med": round(float(np.median(far)), 5),
                "vl_mean": round(float(np.mean(vl)), 5),
                "t50_near": f"{sum(x >= 0.50 for x in near)}/{n}",
                "t50_far": f"{sum(x >= 0.50 for x in far)}/{n}",
                "t95_near": f"{sum(x >= 0.95 for x in near)}/{n}",
                "t95_far": f"{sum(x >= 0.95 for x in far)}/{n}",
                "per_seed_near": [round(x, 5) for x in near],
                "per_seed_far": [round(x, 5) for x in far],
                "f95_near": f95n, "f95_far": f95f,
                "f60_near": f60n, "f60_far": f60f,
                "perm_near": [dmap[s]["perm_near"] for s in seeds],
                "perm_far": [dmap[s]["perm_far"] for s in seeds],
                "perm_global_near": [dmap[s]["perm_global_near"] for s in seeds],
                "perm_global_far": [dmap[s]["perm_global_far"] for s in seeds],
                "alpha_init": [dmap[s]["history"][0]["mean_alpha_all"] for s in seeds],
                "alpha_end": [dmap[s]["history"][-1]["mean_alpha_all"] for s in seeds],
                "ms_per_step_mean": round(float(np.mean([dmap[s]["ms_per_step"] for s in seeds])), 3),
            }
        summary["groups"][tag] = grp
        return data

    depths_all = [0, 2, 4, 6, 7]
    d_priml = summarize_group("mqar_priml", "mqar", "priml", depths_all)
    d_fla = summarize_group("mqar_fla_dt", "mqar", "fla_dt", depths_all)
    d_r3 = summarize_group("r3_priml", "r3", "priml", [0, 4, 7])

    # Exact paired contrasts
    def add_contrast(name: str, data: dict[int, dict[int, dict[str, Any]]], da: int, db: int, metric: str) -> None:
        if da not in data or db not in data:
            return
        common = sorted(set(data[da]) & set(data[db]))
        if len(common) < 2:
            return
        va = [data[da][s][metric] for s in common]
        vb = [data[db][s][metric] for s in common]
        summary["contrasts"][name] = paired_perm_test(va, vb)

    for tag, dmap in [("priml", d_priml), ("fla_dt", d_fla)]:
        for metric in ("near_acc", "far_acc"):
            if dmap:
                ds = sorted(dmap)
                for da in ds:
                    for db in ds:
                        if da > db and (da in (0, 2, 4, 6, 7) and db in (0, 7) or (da == 7 and db in (0, 2, 4, 6))):
                            add_contrast(f"{tag}_d{da}_vs_d{db}_{metric}", dmap, da, db, metric)
                # Adjacent comparisons + peak vs endpoints
                for da in (2, 4, 6):
                    add_contrast(f"{tag}_d{da}_vs_d0_{metric}", dmap, da, 0, metric)
                    add_contrast(f"{tag}_d{da}_vs_d7_{metric}", dmap, da, 7, metric)

    # Also init comparison at d=0 and d=7
    for d in (0, 7):
        if d in d_fla and d in d_priml:
            common = sorted(set(d_fla[d]) & set(d_priml[d]))
            if len(common) >= 2:
                for metric in ("near_acc", "far_acc"):
                    summary["contrasts"][f"fla_vs_priml_d{d}_{metric}"] = paired_perm_test(
                        [d_fla[d][s][metric] for s in common],
                        [d_priml[d][s][metric] for s in common],
                    )

    # R3 contrasts
    for metric in ("near_acc", "far_acc"):
        add_contrast(f"r3_d4_vs_d0_{metric}", d_r3, 4, 0, metric)
        add_contrast(f"r3_d7_vs_d0_{metric}", d_r3, 7, 0, metric)
        add_contrast(f"r3_d7_vs_d4_{metric}", d_r3, 7, 4, metric)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # V1: Paired-seed accuracy-vs-depth curves (panels: priml, fla_dt, R3)
    panels = []
    if d_priml:
        panels.append(("MQAR: priml init (dt_bias=1.0)", d_priml, 0.25, 1.0, "in-seq chance 0.25"))
    if d_fla:
        panels.append(("MQAR: fla_dt init (inv_softplus)", d_fla, 0.25, 1.0, "in-seq chance 0.25"))
    if d_r3:
        panels.append(("R3: r3_fixed_slot_noisy (eps=0.25)", d_r3, 0.0625, 0.75, "floor 0.0625 / Bayes 0.75"))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
        for ax, (title, dmap, floor_y, ceil_y, ref_lbl) in zip(axes[0], panels):
            ds = sorted(dmap)
            seeds_all = sorted({s for d in ds for s in dmap[d]})
            for s in seeds_all:
                xs = [d for d in ds if s in dmap[d]]
                yn = [dmap[d][s]["near_acc"] for d in xs]
                yf = [dmap[d][s]["far_acc"] for d in xs]
                ax.plot(xs, yn, "-o", color="#1f77b4", alpha=0.30, markersize=4, linewidth=1.0)
                ax.plot(xs, yf, "--s", color="#d62728", alpha=0.30, markersize=4, linewidth=1.0)
            med_n = [float(np.median([dmap[d][s]["near_acc"] for s in dmap[d]])) for d in ds]
            med_f = [float(np.median([dmap[d][s]["far_acc"] for s in dmap[d]])) for d in ds]
            ax.plot(ds, med_n, "-o", color="#1f77b4", linewidth=2.4, markersize=7, label="NEAR median")
            ax.plot(ds, med_f, "--s", color="#d62728", linewidth=2.4, markersize=7, label="FAR median")
            ax.axhline(floor_y, color="gray", linestyle=":", linewidth=1.0, label=ref_lbl)
            if ceil_y < 1.0:
                ax.axhline(ceil_y, color="green", linestyle="-.", linewidth=1.0, label="Bayes ceiling")
            for i, d in enumerate(ds):
                n_ = len(dmap[d])
                kn = sum(dmap[d][s]["near_acc"] >= 0.50 for s in dmap[d])
                kf = sum(dmap[d][s]["far_acc"] >= 0.50 for s in dmap[d])
                ax.annotate(f"N:{kn}/{n_}\nF:{kf}/{n_}", (d, -0.02), ha="center", va="top", fontsize=7.5, annotation_clip=False)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Softmax layer depth d (8L 1:7)")
            ax.set_ylabel("Exact-match accuracy")
            ax.set_xticks(ds)
            ax.set_ylim(-0.04, 1.06)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5, loc="best")
        fig.suptitle("V1: Paired-Seed Accuracy vs Softmax Placement Depth (Issue#20 / Issue#22)", fontsize=12, y=1.02)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v1_accuracy_vs_depth.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # V2: Step-wise learning curves co-plotted with mean(exp(g)) across 0..16k
    mqar_groups = [(lbl, dmap) for lbl, dmap in [("priml", d_priml), ("fla_dt", d_fla)] if dmap]
    if mqar_groups:
        n_rows = len(mqar_groups)
        fig, axes = plt.subplots(n_rows, 2, figsize=(11.5, 4.0 * n_rows), squeeze=False)
        cmap = plt.get_cmap("tab10")
        for ri, (lbl, dmap) in enumerate(mqar_groups):
            ax_acc, ax_alp = axes[ri, 0], axes[ri, 1]
            for di, d in enumerate(sorted(dmap)):
                col = cmap(di)
                for s, r in sorted(dmap[d].items()):
                    steps_h = [h["step"] for h in r["history"]]
                    near_h = [h["near"] for h in r["history"]]
                    far_h = [h["far"] for h in r["history"]]
                    alp_h = [h["mean_alpha_all"] if h["mean_alpha_all"] is not None else float("nan") for h in r["history"]]
                    ax_acc.plot(steps_h, near_h, "-", color=col, alpha=0.45, linewidth=1.2, label=f"d={d} NEAR" if s == sorted(dmap[d])[0] else None)
                    ax_acc.plot(steps_h, far_h, ":", color=col, alpha=0.45, linewidth=1.2, label=f"d={d} FAR" if s == sorted(dmap[d])[0] else None)
                    ax_alp.plot(steps_h, alp_h, "-", color=col, alpha=0.55, linewidth=1.3, label=f"d={d}" if s == sorted(dmap[d])[0] else None)
            ax_acc.axhline(0.25, color="gray", linestyle="--", linewidth=0.9)
            ax_acc.set_title(f"{lbl}: NEAR (solid) / FAR (dotted) vs step", fontsize=10, fontweight="bold")
            ax_acc.set_xlabel("Step")
            ax_acc.set_ylabel("Accuracy")
            ax_acc.set_ylim(0.0, 1.05)
            ax_acc.grid(alpha=0.25)
            ax_acc.legend(fontsize=7, ncol=2, loc="best")
            ax_alp.set_title(f"{lbl}: mean(exp(g)) across 7 GDN layers", fontsize=10, fontweight="bold")
            ax_alp.set_xlabel("Step")
            ax_alp.set_ylabel("mean alpha = mean(exp(g))")
            ax_alp.set_yscale("log")
            ax_alp.set_ylim(1e-6, 1.15)
            ax_alp.grid(alpha=0.25, which="both")
            ax_alp.legend(fontsize=7.5, loc="best")
        fig.suptitle("V2: Learning Trajectories & GDN Decay-Gate Evolution (Issue#20 / Issue#22)", fontsize=12, y=1.01)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v2_trajectories_and_alpha.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # V3: first95 strip/survival plot separating speed from capability
    if mqar_groups:
        fig, axes = plt.subplots(1, len(mqar_groups), figsize=(5.8 * len(mqar_groups), 4.4), squeeze=False)
        for ax, (lbl, dmap) in zip(axes[0], mqar_groups):
            ds = sorted(dmap)
            for i, d in enumerate(ds):
                seeds = sorted(dmap[d])
                for s in seeds:
                    r = dmap[d][s]
                    jitter = (s - (len(seeds) - 1) / 2.0) * 0.055
                    vn = r["f95_near"] if r["f95_near"] is not None else 17800
                    vf = r["f95_far"] if r["f95_far"] is not None else 17800
                    mn = "o" if r["f95_near"] is not None else "x"
                    mf = "s" if r["f95_far"] is not None else "x"
                    ax.scatter(i + jitter - 0.02, vn, color="#1f77b4", marker=mn, s=42, alpha=0.85,
                               label="NEAR f95 (x=censored>16k)" if (i == 0 and s == seeds[0]) else None)
                    ax.scatter(i + jitter + 0.02, vf, color="#d62728", marker=mf, s=42, alpha=0.85,
                               label="FAR f95 (x=censored>16k)" if (i == 0 and s == seeds[0]) else None)
            ax.axhline(16000, color="gray", linestyle="--", linewidth=1.0, label="budget 16k")
            ax.set_xticks(range(len(ds)))
            ax.set_xticklabels([f"d={d}" for d in ds])
            ax.set_ylim(0, 19200)
            ax.set_ylabel("first95 step (censored >16k at top)")
            ax.set_title(f"V3 ({lbl}): first95 speed vs non-convergence", fontsize=10, fontweight="bold")
            ax.grid(alpha=0.25, axis="y")
            ax.legend(fontsize=7.5, loc="best")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v3_first95_strip.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    print(f"[ANALYZE] saved {summary_path} and plots V1-V3 in {OUT_DIR}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "preflight", "stage0", "stage1a", "stage1b", "stage1b_fla", "stage1c",
            "stage2a_n4", "stage2a_s45", "stage2a_s67",
            "stage2b_n4", "stage2b_s47",
            "analyze",
        ],
    )
    parser.add_argument("--depths", default="", help="Comma-separated depths for stage2a_s67 / stage2b_s47")
    parser.add_argument("--seeds", default="", help="Optional comma-separated seed override")
    args = parser.parse_args()

    if args.stage == "analyze":
        analyze_and_plot()
        return

    seeds_override = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds.strip() else None
    depths_override = [int(x) for x in args.depths.split(",") if x.strip()] if args.depths.strip() else None

    cfgs: list[dict[str, Any]] = []
    run_pf = False

    if args.stage == "preflight":
        run_pf = True
        # Also run 8L pure-softmax ref at W=16 (G0b window plumbing check, 8000 steps)
        cfgs.append(_base_cfg("g0b", "g0b_ref8L_W16_s0", list(range(8)), 0, window=16, steps=8000, eval_every=2000))
    elif args.stage == "stage0":
        run_pf = not PREFLIGHT_PATH.exists()
        for s in (seeds_override or [0, 1, 2, 3]):
            cfgs.append(_base_cfg("stage0", f"d0_8L_W72_priml_s{s}", [0], s, init_mode="priml", window=72, steps=16000))
    elif args.stage == "stage1a":
        for s in (seeds_override or [0, 1, 2, 3]):
            cfgs.append(_base_cfg("stage1a", f"d0_8L_W72_fla_s{s}", [0], s, init_mode="fla_dt", window=72, steps=16000))
    elif args.stage == "stage1b":
        for s in (seeds_override or [0, 1, 2, 3]):
            cfgs.append(_base_cfg("stage1b", f"d7_8L_W72_priml_s{s}", [7], s, init_mode="priml", window=72, steps=16000))
    elif args.stage == "stage1b_fla":
        for s in (seeds_override or [0, 1]):
            cfgs.append(_base_cfg("stage1b_fla", f"d7_8L_W72_fla_s{s}", [7], s, init_mode="fla_dt", window=72, steps=16000))
    elif args.stage == "stage1c":
        for d in (depths_override or [0, 4, 7]):
            for s in (seeds_override or [0, 1]):
                cfgs.append(_base_cfg("stage1c", f"r3_d{d}_8L_W72_priml_s{s}", [d], s, init_mode="priml", mode="r3_fixed_slot_noisy", window=72, steps=8000, eval_every=1000))
    elif args.stage == "stage2a_n4":
        for d in (depths_override or [2, 4, 6]):
            for s in (seeds_override or [0, 1, 2, 3]):
                cfgs.append(_base_cfg("stage2a", f"d{d}_8L_W72_priml_s{s}", [d], s, init_mode="priml", window=72, steps=16000))
    elif args.stage == "stage2a_s45":
        for d in (depths_override or [0, 2, 4, 6, 7]):
            for s in (seeds_override or [4, 5]):
                cfgs.append(_base_cfg("stage2a", f"d{d}_8L_W72_priml_s{s}", [d], s, init_mode="priml", window=72, steps=16000))
    elif args.stage == "stage2a_s67":
        if not depths_override:
            raise ValueError("--depths required for stage2a_s67")
        for d in depths_override:
            for s in (seeds_override or [6, 7]):
                cfgs.append(_base_cfg("stage2a", f"d{d}_8L_W72_priml_s{s}", [d], s, init_mode="priml", window=72, steps=16000))
    elif args.stage == "stage2b_n4":
        for d in (depths_override or [2, 4, 6, 7]):
            for s in (seeds_override or [0, 1, 2, 3]):
                cfgs.append(_base_cfg("stage2b", f"d{d}_8L_W72_fla_s{s}", [d], s, init_mode="fla_dt", window=72, steps=16000))
    elif args.stage == "stage2b_s47":
        if not depths_override:
            raise ValueError("--depths required for stage2b_s47")
        for d in depths_override:
            for s in (seeds_override or [4, 5, 6, 7]):
                cfgs.append(_base_cfg("stage2b", f"d{d}_8L_W72_fla_s{s}", [d], s, init_mode="fla_dt", window=72, steps=16000))

    t0 = time.perf_counter()
    done, failures, pf_res = _dispatch(cfgs, run_preflight_first=run_pf)
    el = round(time.perf_counter() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{args.stage}_results.json"
    payload = {
        "stage": args.stage,
        "status": "complete" if not failures else "partial",
        "elapsed_s": el,
        "n_ok": len(done),
        "n_total": len(cfgs),
        "failures": failures,
        "preflight": pf_res,
        "results": done,
    }
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"[{args.stage.upper()} DONE] {len(done)}/{len(cfgs)} ok, {len(failures)} err, {el}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
