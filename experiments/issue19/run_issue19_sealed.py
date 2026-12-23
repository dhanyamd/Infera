"""Issue#19 — Sealed Span-vs-Window Softmax Placement Experiment (Modal T4).

Implements issue19_out/issue19_sealed_design.md strictly:
  - 4-layer stack: 1 Attention (RoPE, causal, forward window=W) + 3 GatedDeltaNet (pure-torch fp32 CUDA shim)
  - Task: keys w/o replacement from [1, 256) (255 keys); values w/o replacement from [256, 256+n_vals) (default 24 -> VOCAB=280)
  - Exact key-blind ceiling = 1/n_pairs (P(dup)=0), chance_global = 1/n_vals
  - Optimization: AdamW(betas=(0.9, 0.98), wd=0.01 on >=2D non-embed/non-norm/non-bias, 0.0 elsewhere),
    grad_clip=1.0, bs=64, 2% linear warmup then CONSTANT LR (cosine prohibited), 12000 steps, eval every 500
  - Validation contract:
      G0(a) CUDA + versions
      G0(b) window plumbing known-answer (pure_softmax_ref W=16 FAR <= chance_inseq + 0.05)
      G0(c) per-row priml.cost parity across d in {0,1,2,3}
      G1    pure_softmax_ref W=128, 3 seeds (>=2/3 near_acc >= 0.95)
      G1b   budget check: pure_softmax_ref W=128, 4 seeds (>=3/4 >= 0.95) + hybrid d0 W=128, 4 seeds
      G2    permuted_key & permuted_key_global negative controls per arm
      G3    R3 query_half control (d in {0..3}, W=72, n=8)
      G4    step-time / elapsed_s parity across placements
  - Stress arms:
      S1    W=16 (in main grid)
      S2    n_pairs=16, W=128, d in {0..3}, n=4
      S3    V_val=48, W=128, d=0, n=2
  - Analysis: exact 2^n paired sign-flip permutation test, df=n-1 t-CI, transition count (>=0.5) paired sign test,
    MDE=0.0625, telemetry.jsonl, and V1-V4 matplotlib figures.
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
OUT_DIR = REPO_ROOT / "workdir_claude_scientist_new/issue19_out"
CACHE_PATH = OUT_DIR / "cells_cache.jsonl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libturbojpeg0-dev", "libgl1", "libglib2.0-0")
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
    )
    .add_local_dir(str(REPO_ROOT / "priml"), remote_path="/work/priml", copy=False, ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO_ROOT / "configgle"), remote_path="/work/configgle", copy=False, ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(TREEKLE_DIR), remote_path="/work/treekle", copy=False, ignore=["__pycache__", "*.pyc"])
)

app = modal.App("infera-issue19-sealed")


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
        "stage": cfg["stage"],
        "name": cfg["name"],
        "depths": list(cfg["depths"]),
        "window": int(cfg["window"]),
        "n_layers": int(cfg.get("n_layers", 4)),
        "d_model": int(cfg.get("d_model", 64)),
        "n_heads": int(cfg.get("n_heads", 2)),
        "n_pairs": int(cfg.get("n_pairs", 8)),
        "n_vals": int(cfg.get("n_vals", 24)),
        "seq_len": int(cfg.get("seq_len", 128)),
        "lr": float(cfg.get("lr", 1e-3)),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "batch_size": int(cfg.get("batch_size", 64)),
        "steps": int(cfg.get("steps", 12000)),
        "warmup_frac": float(cfg.get("warmup_frac", 0.02)),
        "seed": int(cfg["seed"]),
        "mode": str(cfg.get("mode", "mqar")),
        "r3_variant": cfg.get("r3_variant") if cfg.get("mode", "mqar") == "counting" else None,
        "use_rope": bool(cfg.get("use_rope", True)),
        "eval_every": int(cfg.get("eval_every", 500)),
        "eval_batches": int(cfg.get("eval_batches", 16)),
        "eval_perm_null": bool(cfg.get("eval_perm_null", True)),
    }
    return json.dumps(canon, sort_keys=True)


def _load_cache(script_sha: str) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not CACHE_PATH.exists():
        return cache
    for line in CACHE_PATH.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("script_sha256") == script_sha and row.get("status") == "ok" and "cell_key" in row:
            cache[row["cell_key"]] = row
    return cache


def _append_cache(row: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a") as f:
        f.write(json.dumps(row) + "\n")


@app.function(image=image, gpu="T4", timeout=1800, max_containers=24)
def run_cell(cfg: dict[str, Any]) -> dict[str, Any]:
    import os
    import time as _time

    if "/work" not in sys.path:
        sys.path.insert(0, "/work")
    os.chdir("/tmp")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    import priml
    import priml.model.attention.gated_delta_net as gdn_mod
    from priml.cost import cost as priml_cost
    from priml.model.attention.attention import Attention
    from priml.model.attention.gated_delta_net import GatedDeltaNet
    from priml.model.attention.rope import RoPE
    from priml.model.transformer.block import TransformerBlock

    # Pure-PyTorch fp32 GatedDeltaNet path on CUDA (avoids fla/Triton on sm_75).
    gdn_mod.chunk_gated_delta_rule = gdn_mod.gated_delta_rule.chunk_gated_delta_rule

    assert torch.cuda.is_available(), "CUDA required on Modal T4"
    device = "cuda"
    D = int(cfg.get("d_model", 64))
    NH = int(cfg.get("n_heads", 2))
    CH = D // NH
    CK = CV = CH // 2
    NLAYERS = int(cfg.get("n_layers", 4))
    N_PAIRS = int(cfg.get("n_pairs", 8))
    N_VALS = int(cfg.get("n_vals", 24))
    L = int(cfg.get("seq_len", 128))
    KEY_LO, KEY_HI = 1, 256
    VAL_LO = 256
    VAL_HI = VAL_LO + N_VALS
    VOCAB = VAL_HI
    NQ = N_PAIRS // 2
    NEAR_Q = list(range(64, 64 + NQ))
    FAR_Q = list(range(112, 112 + NQ))
    QPOS = NEAR_Q + FAR_Q
    assert 2 * N_PAIRS <= NEAR_Q[0], f"pair block overlaps NEAR_Q: 2*{N_PAIRS} > {NEAR_Q[0]}"
    assert NEAR_Q[-1] < FAR_Q[0], "NEAR_Q overlaps FAR_Q"
    assert FAR_Q[-1] < L, "FAR_Q exceeds seq_len"

    depths = tuple(cfg["depths"])
    window = int(cfg["window"])
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 0.01))
    steps = int(cfg.get("steps", 12000))
    warmup_frac = float(cfg.get("warmup_frac", 0.02))
    seed = int(cfg["seed"])
    bs = int(cfg.get("batch_size", 64))
    mode = str(cfg.get("mode", "mqar"))
    r3_variant = str(cfg.get("r3_variant", "query_half"))
    use_rope = bool(cfg.get("use_rope", True))
    eval_every = int(cfg.get("eval_every", 500))
    eval_batches = int(cfg.get("eval_batches", 16))
    eval_perm_null = bool(cfg.get("eval_perm_null", True))

    def make_batch(B: int, rng: torch.Generator, m: str) -> tuple[torch.Tensor, torch.Tensor]:
        n_keys = KEY_HI - KEY_LO
        keys = torch.argsort(torch.rand(B, n_keys, generator=rng), dim=1)[:, :N_PAIRS] + KEY_LO
        vals = torch.argsort(torch.rand(B, N_VALS, generator=rng), dim=1)[:, :N_PAIRS] + VAL_LO

        tokens = torch.zeros(B, L, dtype=torch.long)
        tokens[:, 0 : 2 * N_PAIRS : 2] = keys
        tokens[:, 1 : 2 * N_PAIRS : 2] = vals

        perm = torch.argsort(torch.rand(B, N_PAIRS, generator=rng), dim=1)
        q_pis = torch.cat([perm[:, :NQ], perm[:, NQ : 2 * NQ]], dim=1)
        q_keys = keys.gather(1, q_pis)
        tokens[:, QPOS] = q_keys

        if m == "mqar":
            targets_q = vals.gather(1, q_pis)
        elif m == "permuted_key":
            rand_pis = torch.argsort(torch.rand(B, N_PAIRS, generator=rng), dim=1)[:, : 2 * NQ]
            targets_q = vals.gather(1, rand_pis)
        elif m == "permuted_key_global":
            targets_q = torch.randint(VAL_LO, VAL_HI, (B, 2 * NQ), generator=rng)
        elif m == "counting":
            if r3_variant == "query_half":
                y = (q_keys >= 128).long()
                targets_q = (VAL_LO + y).contiguous()
            else:
                raise ValueError(f"Unsupported r3_variant: {r3_variant}")
        else:
            raise ValueError(f"Unknown mode: {m}")

        return tokens.to(device), targets_q.to(device)

    class HybridStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, D)
            nn.init.normal_(self.embed.weight, std=0.02)
            s = set(depths)
            blocks = []
            for i in range(NLAYERS):
                if i in s:
                    mixer = Attention.Config(
                        D, D, num_heads=NH, channels_head=CH,
                        causal=True, rope=RoPE.Config(CH) if use_rope else None,
                    ).finalize()
                else:
                    mixer = GatedDeltaNet.Config(
                        D, D, num_heads_k=NH, num_heads_v=NH,
                        channels_k_head=CK, channels_v_head=CV,
                    ).finalize()
                blocks.append(TransformerBlock.Config(D, D, attn=mixer).finalize().make())
            self.blocks = nn.ModuleList(blocks)
            self.norm = nn.LayerNorm(D)
            self.head = nn.Linear(D, VOCAB, bias=False)
            self.register_buffer("qpos_idx", torch.tensor(QPOS, dtype=torch.long), persistent=False)

        def forward(self, tokens: torch.Tensor, win: int = -1) -> torch.Tensor:
            h = self.embed(tokens)
            for blk in self.blocks:
                h = blk(h, window=win)
            h = h.index_select(1, self.qpos_idx)
            return self.head(self.norm(h))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng_tr = torch.Generator().manual_seed(10000 + seed)

    model = HybridStack().to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_attn = len(depths)
    n_gdn = NLAYERS - n_attn

    attn_cfg = TransformerBlock.Config(
        D, D, attn=Attention.Config(D, D, num_heads=NH, channels_head=CH, causal=True, rope=RoPE.Config(CH) if use_rope else None).finalize()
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

    # Weight decay strictly 0.01 on >=2D non-embedding, non-norm, non-bias params; 0.0 otherwise.
    decay_params, nodecay_params = [], []
    embed_in_nodecay = False
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed" not in name and "norm" not in name and not name.endswith(".bias"):
            decay_params.append(p)
        else:
            nodecay_params.append(p)
            if "embed" in name:
                embed_in_nodecay = True
    assert embed_in_nodecay, "embed weight must have weight_decay=0.0"

    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.98),
    )

    wu = max(1, int(steps * warmup_frac))

    def lr_at(step: int) -> float:
        # Sealed: 2% linear warmup then CONSTANT LR (cosine prohibited).
        if step <= wu:
            return lr * (step / wu)
        return lr

    def evaluate(m: str) -> tuple[float, float, float]:
        model.eval()
        no = nt = fo = ft = 0
        vl = 0.0
        rng_e = torch.Generator().manual_seed(777000 + seed)
        with torch.no_grad():
            for _ in range(eval_batches):
                tk, tg = make_batch(bs, rng_e, m)
                lg = model(tk, win=window)
                vl += F.cross_entropy(lg.reshape(-1, VOCAB), tg.reshape(-1)).item()
                pred = lg.argmax(dim=-1)
                no += int((pred[:, :NQ] == tg[:, :NQ]).sum().item())
                nt += bs * NQ
                fo += int((pred[:, NQ:] == tg[:, NQ:]).sum().item())
                ft += bs * NQ
        model.train()
        return no / max(nt, 1), fo / max(ft, 1), vl / eval_batches

    t0 = _time.perf_counter()
    hist: list[dict[str, Any]] = []
    first50_near: int | None = None
    first50_far: int | None = None
    first95_near: int | None = None
    first95_far: int | None = None

    model.train()
    for step in range(1, steps + 1):
        cl = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cl
        tk, tg = make_batch(bs, rng_tr, mode)
        opt.zero_grad(set_to_none=True)
        lg = model(tk, win=window)
        loss = F.cross_entropy(lg.reshape(-1, VOCAB), tg.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if eval_every > 0 and (step % eval_every == 0 or step == steps):
            na, fa, vl = evaluate(mode)
            hist.append({"step": step, "near": round(na, 5), "far": round(fa, 5), "vl": round(vl, 5), "lr": round(cl, 7)})
            if first50_near is None and na >= 0.50:
                first50_near = step
            if first50_far is None and fa >= 0.50:
                first50_far = step
            if first95_near is None and na >= 0.95:
                first95_near = step
            if first95_far is None and fa >= 0.95:
                first95_far = step

    elapsed_s = _time.perf_counter() - t0
    na, fa, vl = evaluate(mode)
    g_near = NEAR_Q[-1] - 1
    g_far = FAR_Q[-1] - 1

    out: dict[str, Any] = {
        "status": "ok",
        "cell_key": cfg["_cell_key"],
        "script_sha256": cfg["_script_sha256"],
        "git_sha": cfg["_git_sha"],
        "stage": cfg["stage"],
        "name": cfg["name"],
        "mode": mode,
        "r3_variant": r3_variant if mode == "counting" else None,
        "softmax_depths": list(depths),
        "window": window,
        "window_semantics": "offset >= 0 and offset <= W inclusive (W previous keys + self)",
        "g_near": g_near,
        "g_far": g_far,
        "rho_near": round(g_near / window, 4),
        "rho_far": round(g_far / window, 4),
        "d_model": D,
        "n_heads": NH,
        "n_layers": NLAYERS,
        "n_pairs": N_PAIRS,
        "n_vals": N_VALS,
        "vocab": VOCAB,
        "seq_len": L,
        "lr": lr,
        "schedule": "constant_after_warmup",
        "warmup_frac": warmup_frac,
        "weight_decay": wd,
        "weight_decay_rule": ">=2D non-embed non-norm non-bias only",
        "n_decay_tensors": len(decay_params),
        "n_nodecay_tensors": len(nodecay_params),
        "batch_size": bs,
        "steps": steps,
        "seed": seed,
        "near_acc": round(na, 6),
        "far_acc": round(fa, 6),
        "val_loss": round(vl, 6),
        "first50_near": first50_near,
        "first50_far": first50_far,
        "first95_near": first95_near,
        "first95_far": first95_far,
        "n_params": n_params,
        "block_params": block_params,
        "bytes_state": bytes_state,
        "state_elements": state_elements,
        "n_attn": n_attn,
        "n_gdn": n_gdn,
        "flops_total": flops_total,
        "bytes_total": bytes_total,
        "cells_sum": cells_sum,
        "elapsed_s": round(elapsed_s, 2),
        "ms_per_step": round(1000.0 * elapsed_s / steps, 3),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "priml_version": str(getattr(priml, "__version__", "unknown")),
        "values_without_replacement": True,
        "keys_without_replacement": True,
        "chance_inseq": round(1.0 / N_PAIRS, 6),
        "chance_global": round(1.0 / N_VALS, 6),
        "ln_n_pairs": round(math.log(N_PAIRS), 6),
        "history": hist,
    }
    if eval_perm_null and mode == "mqar":
        pna, pfa, pvl = evaluate("permuted_key")
        gna, gfa, gvl = evaluate("permuted_key_global")
        out.update({
            "perm_eval_near": round(pna, 6),
            "perm_eval_far": round(pfa, 6),
            "perm_eval_vl": round(pvl, 6),
            "perm_global_eval_near": round(gna, 6),
            "perm_global_eval_far": round(gfa, 6),
            "perm_global_eval_vl": round(gvl, 6),
        })
    return out


def _dispatch(cfgs: list[dict[str, Any]], use_cache: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    script_sha = _script_sha256()
    git_sha = _git_sha()
    cache = _load_cache(script_sha) if use_cache else {}

    done: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []
    for c in cfgs:
        ck = _cell_key(c)
        c["_cell_key"] = ck
        c["_script_sha256"] = script_sha
        c["_git_sha"] = git_sha
        if use_cache and ck in cache:
            done.append(cache[ck])
        else:
            todo.append(c)

    print(f"[DISPATCH] total={len(cfgs)} cached={len(done)} to_run={len(todo)} (script_sha256={script_sha[:12]} git_sha={git_sha[:12]})", flush=True)
    failures: list[dict[str, Any]] = []
    if not todo:
        return done, failures

    with modal.enable_output():
        with app.run():
            retry_todo: list[dict[str, Any]] = []
            for cfg, res in zip(todo, run_cell.map(todo, return_exceptions=True)):
                if isinstance(res, Exception):
                    print(f"  [ERR1] {cfg['name']}: {res}", flush=True)
                    retry_todo.append(cfg)
                else:
                    done.append(res)
                    _append_cache(res)
                    perm_s = f" perm=({res['perm_eval_near']:.3f}/{res['perm_eval_far']:.3f})" if "perm_eval_near" in res else ""
                    print(
                        f"  [OK] {res['stage']:7s} {res['name']:24s} near={res['near_acc']:.4f} far={res['far_acc']:.4f} "
                        f"vl={res['val_loss']:.4f} f50=({res['first50_near']}/{res['first50_far']}) "
                        f"f95=({res['first95_near']}/{res['first95_far']}){perm_s} ({res['elapsed_s']:.1f}s)",
                        flush=True,
                    )
            if retry_todo:
                print(f"[RETRY] Re-running {len(retry_todo)} failed cell(s) once...", flush=True)
                for cfg, res in zip(retry_todo, run_cell.map(retry_todo, return_exceptions=True)):
                    if isinstance(res, Exception):
                        print(f"  [ERR2] {cfg['name']}: {res}", flush=True)
                        failures.append({"name": cfg["name"], "stage": cfg["stage"], "cell_key": cfg["_cell_key"], "error": str(res)})
                    else:
                        done.append(res)
                        _append_cache(res)
                        print(f"  [OK-RETRY] {res['name']} near={res['near_acc']:.4f} far={res['far_acc']:.4f} ({res['elapsed_s']:.1f}s)", flush=True)
    return done, failures


def paired_perm_test(late: list[float], early: list[float]) -> dict[str, Any]:
    import numpy as np

    l_ = np.array(late, dtype=float)
    e_ = np.array(early, dtype=float)
    d = l_ - e_
    n = len(d)
    obs = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit_map = {2: 12.706204736432095, 3: 4.302652729911275, 4: 3.182446305284263, 6: 2.570581835636314, 8: 2.3646242515927844}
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
        "mean_early": round(float(e_.mean()), 5),
        "mean_late": round(float(l_.mean()), 5),
        "delta": round(obs, 5),
        "sd_paired": round(sd, 5),
        "ci95_lo": round(obs - t_crit * se, 5),
        "ci95_hi": round(obs + t_crit * se, 5),
        "p_two_sided": round(extreme / total, 6),
        "floor_p": round(2.0 / total, 7),
        "per_seed_early": [round(float(x), 5) for x in e_],
        "per_seed_late": [round(float(x), 5) for x in l_],
        "per_seed_delta": [round(float(x), 5) for x in d],
    }


def paired_sign_test_binary(late_bin: list[int], early_bin: list[int]) -> dict[str, Any]:
    n_pos = sum(1 for l, e in zip(late_bin, early_bin) if l > e)
    n_neg = sum(1 for l, e in zip(late_bin, early_bin) if l < e)
    m = n_pos + n_neg
    if m == 0:
        p = 1.0
    else:
        k = min(n_pos, n_neg)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / (2.0 ** m)
        p = min(1.0, 2.0 * tail)
    return {
        "early_count": int(sum(early_bin)),
        "late_count": int(sum(late_bin)),
        "n": len(late_bin),
        "discordant_late_win": n_pos,
        "discordant_early_win": n_neg,
        "p_two_sided": round(p, 6),
    }


def _base_cfg(stage: str, name: str, depths: list[int], window: int, seed: int, **overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "stage": stage,
        "name": name,
        "depths": depths,
        "window": window,
        "n_layers": 4,
        "d_model": 64,
        "n_heads": 2,
        "n_pairs": 8,
        "n_vals": 24,
        "seq_len": 128,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "batch_size": 64,
        "steps": 12000,
        "warmup_frac": 0.02,
        "seed": seed,
        "mode": "mqar",
        "r3_variant": None,
        "use_rope": True,
        "eval_every": 500,
        "eval_batches": 16,
        "eval_perm_null": True,
    }
    cfg.update(overrides)
    return cfg


def run_preflight(steps: int = 12000, n_vals: int = 24, n_pairs: int = 8, tag: str = "preflight") -> dict[str, Any]:
    """G0(a,b,c) + G1 (3 seeds ref W=128) + G1b (4 seeds ref W=128 + 4 seeds d0 W=128)."""
    cfgs: list[dict[str, Any]] = []
    # G0(b) window check: pure_softmax_ref at W=16 must NOT recall FAR queries
    for s in (0, 1):
        cfgs.append(_base_cfg("g0b", f"g0b_ref_W16_s{s}", [0, 1, 2, 3], 16, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))
    # G1 + G1b ref: pure_softmax_ref W=128 seeds {0,1,2,3}
    for s in (0, 1, 2, 3):
        cfgs.append(_base_cfg("g1_ref", f"ref_W128_s{s}", [0, 1, 2, 3], 128, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))
    # G1b hybrid d0: d0 W=128 seeds {0,1,2,3} (reused verbatim in grid!)
    for s in (0, 1, 2, 3):
        cfgs.append(_base_cfg("dec", f"dec_d0_W128_s{s}", [0], 128, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))

    t0 = time.perf_counter()
    results, failures = _dispatch(cfgs)
    el = round(time.perf_counter() - t0, 2)

    g0b = sorted([r for r in results if r["stage"] == "g0b"], key=lambda x: x["seed"])
    refs = sorted([r for r in results if r["stage"] == "g1_ref"], key=lambda x: x["seed"])
    d0s = sorted([r for r in results if r["stage"] == "dec"], key=lambda x: x["seed"])

    chance_inseq = 1.0 / n_pairs
    g0b_pass = len(g0b) == 2 and all(r["far_acc"] <= chance_inseq + 0.05 for r in g0b)
    g1_refs_3 = [r for r in refs if r["seed"] in (0, 1, 2)]
    g1_pass = sum(1 for r in g1_refs_3 if r["near_acc"] >= 0.95) >= 2
    g1b_ref_pass = sum(1 for r in refs if r["near_acc"] >= 0.95) >= 3
    g1b_d0_pass = sum(1 for r in d0s if r["near_acc"] >= 0.95) >= 3

    # G2 negative control bounds on refs and d0s
    perm_lo = 0.08 if n_pairs == 8 else max(0.0, chance_inseq - 0.045)
    perm_hi = 0.17 if n_pairs == 8 else chance_inseq + 0.045
    gperm_lo = 0.015 if n_vals == 24 else max(0.0, 1.0 / n_vals - 0.027)
    gperm_hi = 0.075 if n_vals == 24 else 1.0 / n_vals + 0.033
    g2_refs_pass = all(
        perm_lo <= r["perm_eval_near"] <= perm_hi and gperm_lo <= r["perm_global_eval_near"] <= gperm_hi
        for r in refs
    )
    g2_d0_pass = all(
        perm_lo <= r["perm_eval_near"] <= perm_hi and gperm_lo <= r["perm_global_eval_near"] <= gperm_hi
        for r in d0s
    )

    summary = {
        "tag": tag,
        "status": "complete" if not failures else "incomplete",
        "elapsed_s": el,
        "script_sha256": _script_sha256(),
        "git_sha": _git_sha(),
        "steps": steps,
        "n_vals": n_vals,
        "n_pairs": n_pairs,
        "failures": failures,
        "gates": {
            "G0b_window_ref_W16_far_le_chance_plus_0.05": g0b_pass,
            "G1_ref_W128_at_least_2_of_3_ge_0.95": g1_pass,
            "G1b_ref_W128_at_least_3_of_4_ge_0.95": g1b_ref_pass,
            "G1b_d0_W128_at_least_3_of_4_ge_0.95": g1b_d0_pass,
            "G2_refs_perm_bounds_pass": g2_refs_pass,
            "G2_d0_perm_bounds_pass": g2_d0_pass,
            "g1_ref_pass_count": f"{sum(1 for r in g1_refs_3 if r['near_acc'] >= 0.95)}/{len(g1_refs_3)}",
            "g1b_ref_pass_count": f"{sum(1 for r in refs if r['near_acc'] >= 0.95)}/{len(refs)}",
            "g1b_d0_pass_count": f"{sum(1 for r in d0s if r['near_acc'] >= 0.95)}/{len(d0s)}",
        },
        "results": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== PREFLIGHT SUMMARY ({tag}, {el}s) ===", flush=True)
    print(json.dumps(summary["gates"], indent=2), flush=True)
    print(f"Saved {out_path}", flush=True)
    return summary


def run_grid(steps: int = 12000, n_vals: int = 24, n_pairs: int = 8) -> dict[str, Any]:
    """Full sealed grid: 128 MQAR + 32 G3 + 16 S2 + 2 S3 (+ G0b/G1 refs from cache or rerun)."""
    cfgs: list[dict[str, Any]] = []
    # Main grid: d in {0,1,2,3} x W in {16,48,72,128} x n=8 paired seeds = 128 cells
    for W in (16, 48, 72, 128):
        for s in range(8):
            for d in (0, 1, 2, 3):
                cfgs.append(_base_cfg("dec", f"dec_d{d}_W{W}_s{s}", [d], W, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))
    # G3: query_half non-associative control, d in {0..3}, W=72, n=8 = 32 cells
    for s in range(8):
        for d in (0, 1, 2, 3):
            cfgs.append(_base_cfg(
                "r3", f"r3_qh_d{d}_W72_s{s}", [d], 72, s,
                steps=min(steps, 2000), n_vals=n_vals, n_pairs=n_pairs,
                mode="counting", r3_variant="query_half", eval_perm_null=False,
            ))
    # S2: capacity boundary n_pairs=16, W=128, d in {0..3}, n=4 = 16 cells
    for s in range(4):
        for d in (0, 1, 2, 3):
            cfgs.append(_base_cfg("s2", f"s2_np16_d{d}_W128_s{s}", [d], 128, s, steps=steps, n_vals=n_vals, n_pairs=16))
    # S3: failure boundary V_val=48, W=128, d=0, n=2 = 2 cells
    for s in (0, 1):
        cfgs.append(_base_cfg("s3", f"s3_v48_d0_W128_s{s}", [0], 128, s, steps=steps, n_vals=48, n_pairs=n_pairs))

    # Also ensure refs + g0b are included via cache
    for s in (0, 1):
        cfgs.append(_base_cfg("g0b", f"g0b_ref_W16_s{s}", [0, 1, 2, 3], 16, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))
    for s in (0, 1, 2, 3):
        cfgs.append(_base_cfg("g1_ref", f"ref_W128_s{s}", [0, 1, 2, 3], 128, s, steps=steps, n_vals=n_vals, n_pairs=n_pairs))

    t0 = time.perf_counter()
    results, failures = _dispatch(cfgs)
    el = round(time.perf_counter() - t0, 2)
    return analyze_results(results, failures, elapsed_s=el, steps=steps, n_vals=n_vals, n_pairs=n_pairs)


def analyze_results(
    results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    elapsed_s: float = 0.0,
    steps: int = 12000,
    n_vals: int = 24,
    n_pairs: int = 8,
) -> dict[str, Any]:
    g0b = sorted([r for r in results if r["stage"] == "g0b"], key=lambda x: x["seed"])
    refs = sorted([r for r in results if r["stage"] == "g1_ref"], key=lambda x: x["seed"])
    decs = [r for r in results if r["stage"] == "dec"]
    r3s = [r for r in results if r["stage"] == "r3"]
    s2s = [r for r in results if r["stage"] == "s2"]
    s3s = [r for r in results if r["stage"] == "s3"]

    # G0(c) parity assertion across placements at each fixed W
    parity_checks: dict[str, Any] = {}
    for W in (16, 48, 72, 128):
        rows_w = [r for r in decs if r["window"] == W]
        sigs = {(r["n_params"], r["block_params"], r["bytes_state"], r["state_elements"], r["n_attn"], r["n_gdn"], r["cells_sum"]) for r in rows_w}
        parity_checks[f"W{W}"] = {
            "unique_signatures": len(sigs),
            "byte_identical": len(sigs) == 1,
            "signature": list(next(iter(sigs))) if sigs else None,
            "n_rows": len(rows_w),
        }

    # G0(b), G1, G1b
    chance_inseq = 1.0 / n_pairs
    g0b_pass = len(g0b) > 0 and all(r["far_acc"] <= chance_inseq + 0.05 for r in g0b)
    g1_3 = [r for r in refs if r["seed"] in (0, 1, 2)]
    g1_pass = sum(1 for r in g1_3 if r["near_acc"] >= 0.95) >= 2
    g1b_ref_pass = sum(1 for r in refs if r["near_acc"] >= 0.95) >= 3

    # G2 negative control check per arm (on seed 0 and also flag any failing seed)
    g2_arm_seed0: dict[str, Any] = {}
    g2_all_bad: list[dict[str, Any]] = []
    for r in decs + refs:
        ok_p = 0.08 <= r["perm_eval_near"] <= 0.17 and 0.08 <= r["perm_eval_far"] <= 0.17
        ok_g = 0.015 <= r["perm_global_eval_near"] <= 0.075 and 0.015 <= r["perm_global_eval_far"] <= 0.075
        if r["seed"] == 0:
            g2_arm_seed0[r["name"]] = {
                "perm_eval_near": r["perm_eval_near"],
                "perm_eval_far": r["perm_eval_far"],
                "perm_global_eval_near": r["perm_global_eval_near"],
                "perm_global_eval_far": r["perm_global_eval_far"],
                "pass": ok_p and ok_g,
            }
        if not (ok_p and ok_g):
            g2_all_bad.append({
                "name": r["name"],
                "near_acc": r["near_acc"],
                "perm_near": r["perm_eval_near"],
                "perm_far": r["perm_eval_far"],
                "gperm_near": r["perm_global_eval_near"],
                "gperm_far": r["perm_global_eval_far"],
            })

    # Primary contrasts A (endpoint), B (timing), transition count
    contrasts_d3_d0: dict[str, Any] = {}
    depth_profiles: dict[str, Any] = {}
    timing_summary: dict[str, Any] = {}
    g4_step_times: dict[str, Any] = {}
    g_near = 64 + (n_pairs // 2) - 1 - 1
    g_far = 112 + (n_pairs // 2) - 1 - 1

    for W in (16, 48, 72, 128):
        g4_step_times[f"W{W}"] = {}
        for d in (0, 1, 2, 3):
            rs = [r["elapsed_s"] for r in decs if r["window"] == W and r["softmax_depths"] == [d]]
            ms = [r["ms_per_step"] for r in decs if r["window"] == W and r["softmax_depths"] == [d]]
            g4_step_times[f"W{W}"][f"d{d}"] = {
                "mean_elapsed_s": round(sum(rs) / len(rs), 2) if rs else None,
                "mean_ms_per_step": round(sum(ms) / len(ms), 3) if ms else None,
            }

        for gk, g_val in (("near", g_near), ("far", g_far)):
            col = f"{gk}_acc"
            rho = round(g_val / W, 4)
            ck = f"W{W}_{gk}"
            by_d: dict[int, list[dict[str, Any]]] = {}
            for d in (0, 1, 2, 3):
                by_d[d] = sorted([r for r in decs if r["window"] == W and r["softmax_depths"] == [d]], key=lambda x: x["seed"])
            # Paired seeds present in both d0 and d3
            d0_map = {r["seed"]: r for r in by_d[0]}
            d3_map = {r["seed"]: r for r in by_d[3]}
            common = sorted(set(d0_map) & set(d3_map))
            e = [d0_map[s][col] for s in common]
            l_ = [d3_map[s][col] for s in common]
            st = paired_perm_test(l_, e)
            eb = [1 if d0_map[s]["near_acc"] >= 0.5 else 0 for s in common]
            lb = [1 if d3_map[s]["near_acc"] >= 0.5 else 0 for s in common]
            eb_g = [1 if x >= 0.5 else 0 for x in e]
            lb_g = [1 if x >= 0.5 else 0 for x in l_]
            sig_bin = paired_sign_test_binary(lb_g, eb_g)
            st.update({
                "rho": rho,
                "g": g_val,
                "window": W,
                "gap_class": gk,
                "transition_sign_test": sig_bin,
                "meets_mde_0.0625": abs(st["delta"]) >= 0.0625,
                "significant_p_le_0.05": st["p_two_sided"] <= 0.05,
                "established": abs(st["delta"]) >= 0.0625 and st["p_two_sided"] <= 0.05,
            })
            contrasts_d3_d0[ck] = st

            depth_profiles[ck] = {
                f"d{d}": {
                    "mean": round(sum(r[col] for r in by_d[d]) / len(by_d[d]), 5) if by_d[d] else None,
                    "val_loss_mean": round(sum(r["val_loss"] for r in by_d[d]) / len(by_d[d]), 5) if by_d[d] else None,
                    "trans_ge_0.5": f"{sum(1 for r in by_d[d] if r[col] >= 0.5)}/{len(by_d[d])}",
                    "trans_ge_0.95": f"{sum(1 for r in by_d[d] if r[col] >= 0.95)}/{len(by_d[d])}",
                    "per_seed": [round(r[col], 5) for r in by_d[d]],
                }
                for d in (0, 1, 2, 3)
            }
            timing_summary[ck] = {
                f"d{d}": {
                    "first50": [r[f"first50_{gk}"] for r in by_d[d]],
                    "first95": [r[f"first95_{gk}"] for r in by_d[d]],
                    "n_reached_50": sum(1 for r in by_d[d] if r[f"first50_{gk}"] is not None),
                    "n_reached_95": sum(1 for r in by_d[d] if r[f"first95_{gk}"] is not None),
                }
                for d in (0, 1, 2, 3)
            }

    # G3 query_half control
    r3_summary: dict[str, Any] = {}
    for gk in ("near", "far"):
        col = f"{gk}_acc"
        d0_r3 = sorted([r for r in r3s if r["softmax_depths"] == [0]], key=lambda x: x["seed"])
        d3_r3 = sorted([r for r in r3s if r["softmax_depths"] == [3]], key=lambda x: x["seed"])
        st = paired_perm_test([r[col] for r in d3_r3], [r[col] for r in d0_r3]) if d0_r3 and d3_r3 else {}
        all_means = {
            f"d{d}": round(sum(r[col] for r in r3s if r["softmax_depths"] == [d]) / max(1, sum(1 for r in r3s if r["softmax_depths"] == [d])), 5)
            for d in (0, 1, 2, 3)
        }
        all_ge_85 = all(r[col] >= 0.85 for r in r3s)
        r3_pass = all_ge_85 and (abs(st.get("delta", 1.0)) <= 0.05) and (st.get("p_two_sided", 0.0) > 0.05)
        r3_summary[f"W72_{gk}"] = {"means": all_means, "d3_minus_d0": st, "all_rows_ge_0.85": all_ge_85, "pass": r3_pass}

    # S2 capacity boundary (n_pairs=16, W=128)
    s2_summary: dict[str, Any] = {}
    for gk in ("near", "far"):
        col = f"{gk}_acc"
        d0_s2 = sorted([r for r in s2s if r["softmax_depths"] == [0]], key=lambda x: x["seed"])
        d3_s2 = sorted([r for r in s2s if r["softmax_depths"] == [3]], key=lambda x: x["seed"])
        s2_summary[f"S2_np16_W128_{gk}"] = {
            "means": {
                f"d{d}": round(sum(r[col] for r in s2s if r["softmax_depths"] == [d]) / max(1, sum(1 for r in s2s if r["softmax_depths"] == [d])), 5)
                for d in (0, 1, 2, 3)
            },
            "d3_minus_d0": paired_perm_test([r[col] for r in d3_s2], [r[col] for r in d0_s2]) if d0_s2 and d3_s2 else {},
        }

    # S3 failure boundary (V_val=48, W=128, d=0)
    s3_summary = [
        {"name": r["name"], "seed": r["seed"], "near_acc": r["near_acc"], "far_acc": r["far_acc"], "val_loss": r["val_loss"], "first95_near": r["first95_near"], "perm_eval_near": r.get("perm_eval_near")}
        for r in sorted(s3s, key=lambda x: x["seed"])
    ]

    # Outcome classification (exact §6 rules)
    max_arm_mean = max((v["mean"] for p in depth_profiles.values() for v in p.values() if v["mean"] is not None), default=0.0)
    established_in = [v for v in contrasts_d3_d0.values() if v["rho"] < 1.0 and v["established"]]
    established_out = [v for v in contrasts_d3_d0.values() if v["rho"] > 1.0 and v["established"]]
    if not (g1_pass and g0b_pass):
        verdict = "INSTRUMENT_FAILURE"
    elif not all(v["pass"] for v in r3_summary.values()):
        verdict = "VOID_G3_MOVED"
    elif max_arm_mean <= 2.0 * chance_inseq:
        verdict = "INCONCLUSIVE_FLOOR"
    elif any(v["delta"] < 0 for v in established_in) and any(v["delta"] > 0 for v in established_out) and not any(v["delta"] > 0 for v in established_in) and not any(v["delta"] < 0 for v in established_out):
        verdict = "SIGN_FLIP_RHO_CONFIRMED"
    elif any(v["delta"] > 0 for v in established_in) and any(v["delta"] < 0 for v in established_out):
        verdict = "SIGN_FLIP_REVERSED"
    elif (established_in or established_out) and all(v["delta"] < 0 for v in established_in + established_out):
        verdict = "EARLY_WINS_ALL_ESTABLISHED_RHO"
    elif (established_in or established_out) and all(v["delta"] > 0 for v in established_in + established_out):
        verdict = "LATE_WINS_ALL_ESTABLISHED_RHO"
    else:
        verdict = "INERT_OR_MIXED_CHECK_DETAILS"

    payload = {
        "status": "complete" if not failures else "incomplete",
        "verdict_auto": verdict,
        "elapsed_s": elapsed_s,
        "script_sha256": _script_sha256(),
        "git_sha": _git_sha(),
        "config": {
            "n_layers": 4, "d_model": 64, "n_heads": 2, "channels_head": 32,
            "channels_k_head": 16, "channels_v_head": 16, "n_pairs": n_pairs,
            "n_vals": n_vals, "vocab": 256 + n_vals, "seq_len": 128,
            "lr": 1e-3, "betas": [0.9, 0.98], "weight_decay": 0.01,
            "schedule": "2%_linear_warmup_then_constant", "steps": steps,
            "batch_size": 64, "eval_every": 500, "eval_batches": 16,
            "windows": [16, 48, 72, 128], "placements": [0, 1, 2, 3], "n_seeds": 8,
            "mde": 0.0625, "values_without_replacement": True, "keys_without_replacement": True,
            "window_semantics": "offset >= 0 and offset <= W inclusive (W previous keys + self)",
        },
        "gates": {
            "G0b_pass": g0b_pass,
            "G0c_parity": parity_checks,
            "G1_pass": g1_pass,
            "G1b_ref_pass": g1b_ref_pass,
            "G2_seed0": g2_arm_seed0,
            "G2_any_flagged_count": len(g2_all_bad),
            "G2_flagged_rows": g2_all_bad[:20],
            "G3_query_half": r3_summary,
            "G4_step_times": g4_step_times,
        },
        "contrasts_d3_minus_d0": contrasts_d3_d0,
        "depth_profiles": depth_profiles,
        "timing_summary": timing_summary,
        "stress": {"S2_capacity_np16": s2_summary, "S3_vval48": s3_summary},
        "failures": failures,
        "refs": refs,
        "g0b": g0b,
        "decisive": decs,
        "r3": r3s,
        "s2": s2s,
        "s3": s3s,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "issue19_sealed_results.json"
    out_path.write_text(json.dumps(payload, indent=2))

    # Write telemetry.jsonl (one row per gap class per run + plot hooks)
    telem_path = OUT_DIR / "telemetry.jsonl"
    with telem_path.open("w") as f:
        for r in results:
            for gk in ("near", "far"):
                f.write(json.dumps({
                    "stage": r["stage"],
                    "name": r["name"],
                    "placement": r["softmax_depths"],
                    "window": r["window"],
                    "seed": r["seed"],
                    "gap_class": gk,
                    "rho": r[f"rho_{gk}"],
                    "acc": r[f"{gk}_acc"],
                    "val_loss": r["val_loss"],
                    "first50": r[f"first50_{gk}"],
                    "first95": r[f"first95_{gk}"],
                    "state_elements": r["state_elements"],
                    "bytes_state": r["bytes_state"],
                    "n_params": r["n_params"],
                    "elapsed_s": r["elapsed_s"],
                    "chance_inseq": r["chance_inseq"],
                    "device": r["device"],
                }) + "\n")

    print(f"\n=== ISSUE#19 VERDICT: {verdict} (elapsed={elapsed_s}s, failures={len(failures)}) ===", flush=True)
    print("\n=== PAIRED CONTRASTS Delta = d3 - d0 ===", flush=True)
    for ck in sorted(contrasts_d3_d0, key=lambda k: contrasts_d3_d0[k]["rho"]):
        v = contrasts_d3_d0[ck]
        print(
            f"  {ck:9s} rho={v['rho']:.3f} | d0={v['mean_early']:.4f} d3={v['mean_late']:.4f} "
            f"| Delta={v['delta']:+.4f} CI95=[{v['ci95_lo']:+.4f},{v['ci95_hi']:+.4f}] "
            f"p={v['p_two_sided']:.5f} est={v['established']} "
            f"trans=({v['transition_sign_test']['early_count']}->{v['transition_sign_test']['late_count']}/{v['n']})",
            flush=True,
        )
    print("\n=== G3 QUERY_HALF CONTROL (W=72) ===", flush=True)
    print(json.dumps(r3_summary, indent=2), flush=True)
    print("\n=== S2 CAPACITY BOUNDARY (n_pairs=16, W=128) ===", flush=True)
    print(json.dumps(s2_summary, indent=2), flush=True)
    print("\n=== S3 FAILURE BOUNDARY (V_val=48, W=128, d=0) ===", flush=True)
    print(json.dumps(s3_summary, indent=2), flush=True)
    print(f"Saved {out_path} and {telem_path}", flush=True)
    return payload


def make_plots() -> None:
    """Generate mandatory V1-V4 matplotlib visualizations from issue19_sealed_results.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    res_path = OUT_DIR / "issue19_sealed_results.json"
    data = json.loads(res_path.read_text())
    decs = data["decisive"]
    r3s = data["r3"]
    contrasts = data["contrasts_d3_minus_d0"]
    plot_dir = OUT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # V1: Crossover curve (Delta = d3 - d0 vs log rho)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for gk, marker, color, label in (("near", "o", "#1f77b4", "NEAR (g=66)"), ("far", "s", "#d62728", "FAR (g=114)")):
        pts = sorted([v for v in contrasts.values() if v["gap_class"] == gk], key=lambda x: x["rho"])
        xs = [p["rho"] for p in pts]
        ys = [p["delta"] for p in pts]
        yerr_lo = [p["delta"] - p["ci95_lo"] for p in pts]
        yerr_hi = [p["ci95_hi"] - p["delta"] for p in pts]
        ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt=f"-{marker}", color=color, capsize=4, lw=1.8, markersize=6, label=label)
        for p in pts:
            ax.annotate(f"W={p['window']}", (p["rho"], p["delta"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=color)
    ax.axhline(0.0, color="black", lw=1.0, ls="-")
    ax.axhspan(-0.0625, 0.0625, color="gray", alpha=0.14, label="MDE band (±0.0625)")
    ax.axvline(1.0, color="#2ca02c", lw=1.2, ls="--", label="ρ = 1 boundary")
    ax.set_xscale("log")
    ax.set_xlabel("ρ = g / W  (log scale)")
    ax.set_ylabel("Δ = acc(d=3) − acc(d=0)  (paired 95% t-CI)")
    ax.set_title("Issue#19 V1: Placement Sign-Flip Crossover Curve (d=3 late vs d=0 early, n=8)")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    v1_path = plot_dir / "v1_crossover_curve.png"
    fig.savefig(v1_path, dpi=160)
    plt.close(fig)

    # V2: Paired-seed slope plot per (W, class) across d=0,1,2,3
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2), sharex=True, sharey=True)
    for row_i, gk in enumerate(("near", "far")):
        col = f"{gk}_acc"
        for col_i, W in enumerate((16, 48, 72, 128)):
            ax = axes[row_i, col_i]
            for s in range(8):
                ys = []
                for d in (0, 1, 2, 3):
                    m = [r[col] for r in decs if r["window"] == W and r["softmax_depths"] == [d] and r["seed"] == s]
                    ys.append(m[0] if m else np.nan)
                ax.plot([0, 1, 2, 3], ys, marker="o", ms=3.5, alpha=0.7, lw=1.2)
            ax.axhline(0.125, color="gray", ls=":", lw=0.9)
            ax.axhline(0.95, color="green", ls="--", lw=0.8, alpha=0.5)
            g_val = 66 if gk == "near" else 114
            ax.set_title(f"W={W} {gk.upper()} (ρ={g_val/W:.2f})", fontsize=9.5)
            if col_i == 0:
                ax.set_ylabel(f"{gk.upper()} exact-match")
            if row_i == 1:
                ax.set_xlabel("softmax depth d")
            ax.set_xticks([0, 1, 2, 3])
            ax.set_ylim(-0.03, 1.05)
            ax.grid(True, alpha=0.2)
    fig.suptitle("Issue#19 V2: Paired-Seed Depth Profiles (bimodality visible per seed)", fontsize=12)
    fig.tight_layout()
    v2_path = plot_dir / "v2_paired_seed_slopes.png"
    fig.savefig(v2_path, dpi=160)
    plt.close(fig)

    # V3: Transition-timing curves (near_acc vs step, faceted by W, colored by d)
    d_colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, W in zip(axes.flat, (16, 48, 72, 128)):
        for d in (0, 1, 2, 3):
            rs = [r for r in decs if r["window"] == W and r["softmax_depths"] == [d]]
            for i, r in enumerate(rs):
                xs = [h["step"] for h in r["history"]]
                ys = [h["near"] for h in r["history"]]
                ax.plot(xs, ys, color=d_colors[d], alpha=0.45, lw=1.1, label=f"d={d}" if i == 0 else None)
        ax.axhline(0.125, color="gray", ls=":", lw=0.9)
        ax.axhline(0.95, color="black", ls="--", lw=0.8, alpha=0.4)
        ax.set_title(f"W={W} (ρ_near={66/W:.2f}, ρ_far={114/W:.2f})", fontsize=10)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc="upper left")
    fig.supxlabel("Training step (constant LR after 2% warmup)")
    fig.supylabel("NEAR exact-match recall")
    fig.suptitle("Issue#19 V3: Transition-Timing Curves (endpoint vs speed)", fontsize=12)
    fig.tight_layout()
    v3_path = plot_dir / "v3_transition_timing.png"
    fig.savefig(v3_path, dpi=160)
    plt.close(fig)

    # V4: Control panel (R3 query_half + perm_eval dot plot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for d in (0, 1, 2, 3):
        ys = [r["near_acc"] for r in r3s if r["softmax_depths"] == [d]]
        xs = np.full(len(ys), d) + np.linspace(-0.12, 0.12, len(ys))
        ax1.scatter(xs, ys, color=d_colors[d], alpha=0.8, s=28)
    ax1.axhline(0.85, color="green", ls="--", lw=1.0, label="R3 min threshold (0.85)")
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xlabel("softmax depth d")
    ax1.set_ylabel("R3 query_half NEAR acc")
    ax1.set_title("G3 Non-Associative Control (W=72, n=8)")
    ax1.set_ylim(0.5, 1.04)
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.2)

    arms = []
    for W in (16, 48, 72, 128):
        for d in (0, 1, 2, 3):
            arms.append((W, d))
    for i, (W, d) in enumerate(arms):
        rs = [r for r in decs if r["window"] == W and r["softmax_depths"] == [d] and "perm_eval_near" in r]
        p_near = [r["perm_eval_near"] for r in rs]
        p_glob = [r["perm_global_eval_near"] for r in rs]
        ax2.scatter(np.full(len(p_near), i) - 0.12, p_near, color="#1f77b4", s=16, alpha=0.65, label="perm_eval (1/8)" if i == 0 else None)
        ax2.scatter(np.full(len(p_glob), i) + 0.12, p_glob, color="#ff7f0e", s=16, alpha=0.65, label="perm_global (1/24)" if i == 0 else None)
    ax2.axhspan(0.08, 0.17, color="#1f77b4", alpha=0.12)
    ax2.axhspan(0.015, 0.075, color="#ff7f0e", alpha=0.12)
    ax2.set_xticks(range(len(arms)))
    ax2.set_xticklabels([f"W{W}\nd{d}" for W, d in arms], fontsize=6.5)
    ax2.set_ylabel("Permuted negative-control accuracy")
    ax2.set_title("G2 Negative Controls (all seeds, bands shaded)")
    ax2.set_ylim(0.0, 0.25)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    v4_path = plot_dir / "v4_control_panel.png"
    fig.savefig(v4_path, dpi=160)
    plt.close(fig)

    # Append plot entries to telemetry.jsonl
    telem_path = OUT_DIR / "telemetry.jsonl"
    with telem_path.open("a") as f:
        for title, p in (
            ("V1: Placement Crossover Curve (Delta vs log rho)", v1_path),
            ("V2: Paired-Seed Depth Profiles", v2_path),
            ("V3: Transition-Timing Curves", v3_path),
            ("V4: G3 & G2 Control Panel", v4_path),
        ):
            f.write(json.dumps({"visual_path": str(p), "title": title, "library": "matplotlib"}) + "\n")
    print(f"Saved V1-V4 plots in {plot_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "grid", "analyze", "plots"])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--n-vals", type=int, default=24)
    ap.add_argument("--n-pairs", type=int, default=8)
    ap.add_argument("--tag", type=str, default="preflight_gate")
    args = ap.parse_args()
    if args.cmd == "preflight":
        run_preflight(steps=args.steps, n_vals=args.n_vals, n_pairs=args.n_pairs, tag=args.tag)
    elif args.cmd == "grid":
        run_grid(steps=args.steps, n_vals=args.n_vals, n_pairs=args.n_pairs)
    elif args.cmd == "analyze":
        cache = _load_cache(_script_sha256())
        analyze_results(list(cache.values()), [], steps=args.steps, n_vals=args.n_vals, n_pairs=args.n_pairs)
    elif args.cmd == "plots":
        make_plots()
