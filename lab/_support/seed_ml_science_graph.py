"""Seed a clean, balanced, multi-domain ML-Science epistemic graph into Trackinizer.

Designed specifically so Explorer, Scientist, Researcher, Planner, Coder, and Critic
can discover genuine cross-cluster mechanisms, unresolved contradictions, and
testable inventions across 8 distinct ML sub-fields — with zero filler templates.

Usage:
  uv run python -m lab._support.seed_ml_science_graph --url http://127.0.0.1:8845
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from typing import Any, Dict, List, Mapping, Tuple

from trackinizer.client.client import Client


ACTOR = "ml-science-seed@infera.local"


def _build_corpus() -> Tuple[Dict[str, Tuple[str, Dict[str, Any]]], List[Tuple[str, str, str, Dict[str, Any]]]]:
    """Return ``(nodes_by_key, edges)`` spanning 8 rich ML-Science islands + bridges."""
    nodes: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    edges: List[Tuple[str, str, str, Dict[str, Any]]] = []

    def add(key: str, kind: str, **fields: Any) -> str:
        nodes[key] = (kind, dict(fields))
        return key

    def link(src: str, dst: str, kind: str, *, note: str = "", valence: float | None = None, labels: List[str] | None = None) -> None:
        meta: Dict[str, Any] = {}
        if note:
            meta["note"] = note
        if valence is not None:
            meta["valence"] = valence
        if labels:
            meta["labels"] = labels
        edges.append((src, dst, kind, meta))

    # =========================================================================
    # 1. OPTIMIZER SPECTRAL GEOMETRY & ORTHOGONALIZED MOMENTUM (specopt)
    # =========================================================================
    add(
        "c1_root", "Issue",
        title="Conditioning 2D hidden updates without destabilizing 1D embeddings and late training",
        issue_kind="question", priority="high", status="active", labels=["optimizer", "spectral"],
        description="Muon-style Newton-Schulz orthogonalization beats AdamW per-step on 350M-1.3B dense models, yet NS-5 matrix multiplications consume 16-19% of step time and break down when applied uniformly to embedding/RMSNorm parameters or high weight-decay schedules.",
    )
    add(
        "c1_sub_ns", "Issue",
        title="Can low-degree spectral polynomials preserve conditioning while cutting NS-5 matmul cost?",
        issue_kind="question", priority="high", status="active", labels=["optimizer"],
        description="Compare 5-step Newton-Schulz against 2-step Chebyshev/spectral approximations with explicit Frobenius/RMS rescaling across transformer block depths.",
    )
    add(
        "c1_sub_emb", "Issue",
        title="Isolate why spectral updates hurt token embeddings & norms past 10B tokens",
        issue_kind="bug", priority="medium", status="active", labels=["optimizer"],
        description="Dual-optimizer hybrid configs (Muon on hidden 2D matrices, AdamW on embeddings/unembeddings/norms) still exhibit sudden gradient-norm spikes near cosine lr decay unless beta2/weight-decay trust bounds are decoupled.",
    )
    add(
        "c1_paper_muon", "Paper",
        title="Muon: An optimizer for hidden layers in neural networks",
        source="https://kellerjordan.github.io/posts/muon/", venue="TechReport", publish_date="2024-10-01",
        authors=["Keller Jordan"], labels=["optimizer"],
        abstract="Applies orthogonalized momentum via 5 Newton-Schulz iterations to 2D weight matrices in transformer hidden layers, matching AdamW validation perplexity in ~30% fewer training tokens while excluding 1D norms and embedding tables.",
    )
    add(
        "c1_paper_mod", "Paper",
        title="Modular Duality in Deep Learning: Operator Norms for Non-Uniform Layers",
        source="arXiv:2410.21265", venue="arXiv", publish_date="2024-10-28",
        authors=["Jeremy Bernstein", "Laker Newhouse"], labels=["optimizer", "theory"],
        abstract="Derives layer-specific dual-norm steepest descent rules showing RMS->RMS operator normalization matches spectral updates on linear blocks while embedding lookup and unembedding logits require max-of-row / l1->linf geometry.",
    )
    add(
        "c1_exp_ns5", "Experiment",
        title="Baseline sweep: AdamW vs Muon NS-5 at 1.3B FineWeb-Edu",
        status="complete", labels=["optimizer"],
        config={"model_params": "1.3B", "tokens": "15B", "dtype": "bf16", "ns_steps": 5, "lr_hidden": 0.02},
        outcome="Muon NS-5 reached val_loss 2.241 vs AdamW 2.318 (-0.077), using 24% fewer tokens, but NS-5 kernels added 17.8% wall-clock step overhead in micro-batches <= 64.",
        description="Measured tensor-core occupancy during 5-step Newton-Schulz orthogonalization across attn_qkv, mlp_up, and mlp_down.",
    )
    add(
        "c1_exp_ns2", "Experiment",
        title="Truncated NS-2 without per-layer spectral rescaling under BF16",
        status="complete", labels=["optimizer"],
        config={"model_params": "1.3B", "tokens": "10B", "dtype": "bf16", "ns_steps": 2},
        outcome="Step time improved 15.2%, but singular values drifted to [0.41, 1.88] in layers 18-24 causing 2/5 seeds to spike past gnorm 9.4 at 6.8k steps.",
        description="Bare truncation of Newton-Schulz breaks fixed-point contraction on ill-conditioned late-layer MLP projections.",
    )
    add(
        "c1_exp_decay_spike", "Experiment",
        title="Coupled weight decay vs decoupled spectral clip under AdamW+Muon hybrid",
        status="complete", labels=["optimizer"],
        config={"weight_decay": 0.1, "beta2": 0.95, "clip": "spectral_block", "seeds": 6},
        outcome="With weight_decay=0.1 and spectral clipping, 4/6 seeds suffered gnorm spikes (>11.2) around step 5,400 when LR decay interacted with second-moment EMA lag; zero-decay control had 0/6 spikes.",
        description="Unexplained resonance between spectral scaling and weight decay on fast-changing residual projections.",
    )
    add(
        "c1_code_sched", "CodeChange",
        title="Log per-layer singular-value spectrum sigma_min/sigma_max in Muon trainer",
        status="complete",
        # rich info carried in description via Artifact/Belief links
    )
    add(
        "c1_art_spec", "Artifact",
        title="Layerwise singular-value decay profile across NS-5 vs NS-2",
        status="complete",
        description="SVD telemetry on 1.3B checkpoints shows condition number kappa=sigma_max/sigma_min drops from 28.4 to 1.18 after NS-5, whereas NS-2 leaves kappa=4.6 in MLP gate projections unless Frobenius normalization precedes the polynomial.",
    )
    add(
        "c1_bel_ortho", "Belief",
        title="5-step Newton-Schulz overhead (>15% step time) is necessary to bound deep MLP spectra",
        judgement="unproven", confidence=0.55, status="active", labels=["optimizer"],
        description="NS-5 stabilizes deep layers while naive NS-2 diverges. Open whether spectral pre-scaling or lower-degree minimax polynomials keep sigma in [0.85, 1.10] at <=2 matmuls.",
    )
    add(
        "c1_bel_decay", "Belief",
        title="Hybrid weight decay + beta2 lag drives late-stage spectral update spikes",
        judgement="unproven", confidence=0.62, status="active", labels=["optimizer"],
        description="Zero-decay controls eliminate spikes, implying weight decay interacts nonlinearly with normalized momentum direction.",
    )
    add(
        "c1_sess", "AgentSession",
        title="Profile Muon CUDA kernel stalls and singular-value drift across 24 layers",
        cli="claude", status="active",
        started="2026-12-19T14:45:49.122680+00:00",
        rooms=["specopt"], audience="open",
        description="Session captured Nsight kernel stall (17.8% step time in NS-5 matmuls) and layerwise SVD condition numbers across L01-L24.",
    )

    link("c1_sub_ns", "c1_root", "narrows")
    link("c1_sub_emb", "c1_root", "narrows")
    link("c1_paper_mod", "c1_paper_muon", "cites_paper")
    link("c1_sess", "c1_root", "produced_by")
    link("c1_code_sched", "c1_sess", "produced_by")
    link("c1_exp_ns5", "c1_sub_ns", "produced_by")
    link("c1_exp_ns2", "c1_sub_ns", "produced_by")
    link("c1_exp_decay_spike", "c1_sub_emb", "produced_by")
    link("c1_art_spec", "c1_exp_ns2", "produced_by")
    link("c1_code_sched", "c1_bel_ortho", "favors", valence=-0.2)
    link("c1_exp_ns5", "c1_bel_ortho", "proves", valence=0.7, note="NS-5 keeps deep layers stable at 17.8% overhead")
    link("c1_exp_ns2", "c1_bel_ortho", "favors", valence=-0.35, note="Only naive unnormalized NS-2 failed; normalized low-order not tested")
    link("c1_art_spec", "c1_bel_ortho", "favors", valence=-0.5, note="Failure concentrated only in unnormalized MLP gate projections")
    link("c1_exp_decay_spike", "c1_bel_decay", "proves", valence=0.8, note="0/6 spikes under zero-decay control vs 4/6 with wd=0.1")

    # =========================================================================
    # 2. KV-CACHE LOW-BIT QUANTIZATION & CHANNEL OUTLIERS (kvquant)
    # =========================================================================
    add(
        "c2_root", "Issue",
        title="Push KV-cache compression to <=2.5 bits/elem without key-outlier accuracy collapse",
        issue_kind="question", priority="high", status="active", labels=["kvcache", "quantization"],
        description="Keys show massive fixed-channel outliers (up to 42x RMS) prior to RoPE while Values are smooth per-token; naive INT2 key quantization destroys retrieval past 16k tokens even when PPL barely shifts (+0.18).",
    )
    add(
        "c2_sub_had", "Issue",
        title="Does online Walsh-Hadamard key rotation beat per-channel zero-point scaling on latency vs recall?",
        issue_kind="question", priority="high", status="active", labels=["kvcache"],
        description="Compare per-channel FP16-scale INT2 keys against Hadamard-rotated INT2 keys at sequence lengths 8k-128k under GQA 8:1.",
    )
    add(
        "c2_paper_kvq", "Paper",
        title="KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization",
        source="arXiv:2401.18079", venue="NeurIPS", publish_date="2024-01-31",
        authors=["Coleman Hooper", "Sehoon Kim"], labels=["kvcache", "quantization"],
        abstract="Demonstrates that pre-RoPE per-channel Key quantization combined with non-uniform sensitivity-weighted 2-bit datatypes and per-vector dense-and-sparse outlier isolation retains <0.1 ppl degradation up to 128k context.",
    )
    add(
        "c2_paper_kivi", "Paper",
        title="KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
        source="arXiv:2402.02750", venue="ICML", publish_date="2024-02-05",
        authors=["Zirui Liu", "Jiayi Yuan"], labels=["kvcache", "quantization"],
        abstract="Quantizes Key cache per-channel along the sequence dimension and Value cache per-token along the head dimension, leaving a tiny streaming FP16 residual buffer of size 32-128 tokens.",
    )
    add(
        "c2_exp_int2_raw", "Experiment",
        title="Per-token symmetric INT2 K+V on 8B Llama GQA at 32k RULER benchmark",
        status="complete", labels=["kvcache"],
        config={"bits_k": 2, "bits_v": 2, "group_size": 64, "seq_len": 32768},
        outcome="WikiText-2 PPL moved only +0.19 (6.12 -> 6.31), yet multi-key retrieval accuracy on RULER dropped from 91.4% to 23.8% due to attention sink and pre-RoPE key channel collapse.",
        description="Strong divergence between average perplexity and exact associative recall under 2-bit keys.",
    )
    add(
        "c2_exp_asymm", "Experiment",
        title="K-channel INT2 + V-token INT2 with 1% FP16 outlier sparse buffer",
        status="complete", labels=["kvcache"],
        config={"bits_k": 2, "k_axis": "per_channel", "v_axis": "per_token", "sparse_outlier_pct": 0.01},
        outcome="RULER 32k accuracy recovered to 86.2% (-5.2 pts vs FP16), memory cut 6.1x, decode throughput +2.7x, though sparse gather branches degraded prefill latency by 11%.",
        description="Sparse outlier gather introduces irregular memory access during FlashAttention decode.",
    )
    add(
        "c2_art_keynorm", "Artifact",
        title="Headwise Key vs Value kurtosis distribution across layers 1-32",
        status="complete",
        description="Layers 1, 2, 19, and 29 show pre-RoPE Key excess kurtosis > 84.0 in 3 fixed head dimensions, whereas Value kurtosis stays < 5.2 across all layers.",
    )
    add(
        "c2_bel_sink", "Belief",
        title="Sparse 1% FP16 outlier preservation is strictly required for 2-bit Key recall",
        judgement="unproven", confidence=0.58, status="active", labels=["kvcache"],
        description="Per-channel scaling + 1% outlier bypass hits 86.2% on RULER, leaving a 5.2% gap and 11% gather overhead. Unclear whether fast structured Hadamard/block rotation eliminates the need for sparse gather.",
    )
    add(
        "c2_ws", "WebSearch",
        title="Search recent Hadamard incoherent processing and FlashAttention quantized kernels",
        status="complete",
        query="QuaRot SpinQuant online Hadamard KV cache INT2 quantization FlashAttention",
        provider="wesearch",
    )

    link("c2_sub_had", "c2_root", "narrows")
    link("c2_paper_kivi", "c2_paper_kvq", "cites_paper")
    link("c2_ws", "c2_sub_had", "produced_by")
    link("c2_exp_int2_raw", "c2_sub_had", "produced_by")
    link("c2_exp_asymm", "c2_sub_had", "produced_by")
    link("c2_art_keynorm", "c2_exp_int2_raw", "produced_by")
    link("c2_exp_asymm", "c2_bel_sink", "proves", valence=0.65, note="Sparse bypass recovers +62.4 pts RULER accuracy over naive INT2")
    link("c2_art_keynorm", "c2_bel_sink", "favors", valence=0.4, note="Kurtosis > 84 localized to 3 fixed channels")

    # =========================================================================
    # 3. MIXTURE-OF-EXPERTS (MoE) ROUTING COLLAPSE & SPECIALIZATION (moe)
    # =========================================================================
    add(
        "c3_root", "Issue",
        title="Eliminate deep-layer MoE routing collapse without sacrificing domain specialization",
        issue_kind="question", priority="high", status="active", labels=["moe", "routing"],
        description="Top-2 of 64 fine-grained MoE transformers show expert load balance via aux-loss-free bias updates, yet router entropy still collapses in layers 20-28 when mixing code, math, and web text.",
    )
    add(
        "c3_sub_bias", "Issue",
        title="Does aux-loss-free bias update speed create oscillation vs specialization lock-in?",
        issue_kind="question", priority="high", status="active", labels=["moe"],
        description="Vary bias update rate gamma in [1e-4, 5e-3] and measure both All-to-All straggler skew and MMLU/HumanEval specialization orthogonality.",
    )
    add(
        "c3_paper_ds", "Paper",
        title="Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts",
        source="arXiv:2408.15664", venue="arXiv", publish_date="2024-08-28",
        authors=["Lean Wang", "Huazuo Gao"], labels=["moe"],
        abstract="Replaces differentiable auxiliary load-balancing penalties (which fight the language modeling gradient) with dynamic per-expert routing bias terms updated proportional to batch overload sign, improving both balance and validation perplexity.",
    )
    add(
        "c3_paper_sink", "Paper",
        title="ST-MoE: Designing Stable and Transferable Sparse Expert Models",
        source="arXiv:2202.08906", venue="JMLR", publish_date="2022-02-18",
        authors=["Barret Zoph", "Irwan Bello"], labels=["moe"],
        abstract="Documents router z-loss stabilization for BF16 precision and shows fine-tuning can suffer severe instability when router gate logits grow unbounded.",
    )
    add(
        "c3_exp_auxloss", "Experiment",
        title="Standard aux_loss (alpha=0.02) vs aux-loss-free bias (gamma=0.001) on 1.5B-A250M MoE",
        status="complete", labels=["moe"],
        config={"experts": 64, "top_k": 4, "shared": 2, "tokens": "30B", "gamma": 0.001},
        outcome="Aux-loss-free beat aux_loss 0.02 by -0.024 val_loss (2.011 vs 2.035) and +1.9% MMLU, but layers 22-28 had 9/64 experts dropping below 0.25x average load during domain transitions.",
        description="Bias update lag causes transient expert starvation when consecutive macro-batches shift from web text to Python code.",
    )
    add(
        "c3_exp_fastbias", "Experiment",
        title="Aggressive bias update gamma=0.01 eliminates starvation but destroys code specialization",
        status="complete", labels=["moe"],
        config={"experts": 64, "top_k": 4, "gamma": 0.01},
        outcome="Max-to-mean expert load ratio dropped to 1.07 (99% balanced), yet HumanEval pass@1 fell -3.4% as bias oscillation shuffled syntax tokens across arbitrary experts.",
        description="Clear Pareto tension between hardware balance and semantic expert consistency.",
    )
    add(
        "c3_art_entropy", "Artifact",
        title="Per-layer router entropy and code-vs-math Jaccard overlap trace",
        status="complete",
        description="Under gamma=0.01, code-to-prose expert Jaccard similarity in layer 24 jumps from 0.14 to 0.61, erasing specialization cleanly tracked at gamma=0.001.",
    )
    add(
        "c3_bel_pareto", "Belief",
        title="Static scalar bias learning rate gamma cannot simultaneously cure starvation and preserve specialization",
        judgement="unproven", confidence=0.71, status="active", labels=["moe"],
        description="gamma=0.001 starves 9/64 experts on domain switches; gamma=0.01 balances hardware but erases -3.4% HumanEval specialization.",
    )

    link("c3_sub_bias", "c3_root", "narrows")
    link("c3_paper_ds", "c3_paper_sink", "cites_paper")
    link("c3_exp_auxloss", "c3_sub_bias", "produced_by")
    link("c3_exp_fastbias", "c3_sub_bias", "produced_by")
    link("c3_art_entropy", "c3_exp_fastbias", "produced_by")
    link("c3_exp_auxloss", "c3_bel_pareto", "proves", valence=0.7, note="Starvation of 9/64 experts under slow bias rate")
    link("c3_exp_fastbias", "c3_bel_pareto", "proves", valence=0.75, note="-3.4% HumanEval collapse under fast bias rate")

    # =========================================================================
    # 4. SPECULATIVE DECODING & TREE VERIFICATION CROSSOVER (specdec)
    # =========================================================================
    add(
        "c4_root", "Issue",
        title="Maintain >2.4x speculative decoding speedup under non-greedy sampling and batch >= 16",
        issue_kind="question", priority="high", status="active", labels=["inference", "specdec"],
        description="Multi-token / hidden-state speculative drafters achieve 2.9x latency wins at B=1 greedy, but collapse below 1.2x (or slower than standard autoregressive) past B=16 and temperature >= 0.7.",
    )
    add(
        "c4_sub_batch", "Issue",
        title="Why does target tree-verification cross from memory-bound to compute-bound at B=16?",
        issue_kind="question", priority="high", status="active", labels=["specdec"],
        description="Profile draft depth K, tree branching width, and verifier attention cost across B={1, 4, 8, 16, 32} on H100.",
    )
    add(
        "c4_paper_eagle", "Paper",
        title="EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees",
        source="arXiv:2406.16858", venue="EMNLP", publish_date="2024-06-24",
        authors=["Yuhui Li", "Fangyun Wei"], labels=["inference", "specdec"],
        abstract="Uses confidence scores from contextual hidden-state draft heads to dynamically prune unlikely tree branches at decode time, achieving 3.05x-4.26x speedup on greedy and temperature=1 B=1 generation.",
    )
    add(
        "c4_paper_magicdec", "Paper",
        title="MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Speculative Decoding",
        source="arXiv:2408.11049", venue="arXiv", publish_date="2024-08-20",
        authors=["Juntao Chen", "Vatsal Agrawal"], labels=["inference", "specdec"],
        abstract="Shows high-throughput batched or long-context regimes remain KV-bandwidth bound during verification so sparse-KV drafts maintain large speedups even at batch size 32-64 where dense drafts fail.",
    )
    add(
        "c4_exp_sweep", "Experiment",
        title="EAGLE-style hidden drafter sweep across B=1..32 and T={0.0, 0.7, 1.0}",
        status="complete", labels=["specdec"],
        config={"target": "Llama-3-8B", "draft_tokens": 24, "batch_sizes": [1, 4, 8, 16, 32], "temps": [0.0, 0.7, 1.0]},
        outcome="At B=1, T=0.0 speedup=3.12x (mean accepted tau=4.1). At B=16, T=0.8 speedup fell to 1.08x (tau=2.2); at B=32, T=0.8 throughput regressed to 0.87x baseline due to FFN + tree-attention FLOP saturation.",
        description="Static tree verification budgets waste compute verifying low-probability nodes once arithmetic intensity crosses hardware ridge point.",
    )
    add(
        "c4_art_roof", "Artifact",
        title="H100 roofline crossover plot for verified tree size M vs batch B",
        status="complete",
        description="At B=16, any tree > 14 candidate tokens flips H100 verification from HBM-bandwidth limited to TensorCore FLOP limited unless draft KV verification is pruned adaptively by per-request entropy.",
    )
    add(
        "c4_bel_crossover", "Belief",
        title="Adaptive per-request tree size shrinking with batch B recovers >1.7x speedup at B=32",
        judgement="unproven", confidence=0.60, status="active", labels=["specdec"],
        description="Static 24-node trees lose -13% throughput at B=32; shrinking draft tree width inversely with active batch compute utilization has not yet been tested at mixed temperatures.",
    )

    link("c4_sub_batch", "c4_root", "narrows")
    link("c4_paper_magicdec", "c4_paper_eagle", "cites_paper")
    link("c4_exp_sweep", "c4_sub_batch", "produced_by")
    link("c4_art_roof", "c4_exp_sweep", "produced_by")
    link("c4_exp_sweep", "c4_bel_crossover", "favors", valence=0.55, note="Measures exact B=16/32 degradation curve motivating adaptive depth")
    link("c4_art_roof", "c4_bel_crossover", "proves", valence=0.75, note="Pins exact 14-token roofline transition at B=16")

    # =========================================================================
    # 5. HYBRID STATE-SPACE / LINEAR RECURRENCE ASSOCIATIVE CAPACITY (ssm)
    # =========================================================================
    add(
        "c5_root", "Issue",
        title="Break the fixed-state associative recall ceiling in Linear/SSM hybrid architectures",
        issue_kind="question", priority="high", status="active", labels=["ssm", "architecture"],
        description="Pure linear-recurrence / DeltaNet models train in O(N) time yet lag softmax attention on dense multi-query associative recall and copy tasks whenever unique key-value pairs exceed effective matrix state rank.",
    )
    add(
        "c5_sub_ratio", "Issue",
        title="Find minimum softmax-to-DeltaNet layer ratio preserving 100% MQAR recall at 64k",
        issue_kind="question", priority="high", status="active", labels=["ssm"],
        description="Compare 1:3, 1:7, and 1:15 full-softmax interleaved layers vs DeltaNet fast-weight state expansion d_state={64, 128, 256}.",
    )
    add(
        "c5_paper_deltanet", "Paper",
        title="Parallelizing Linear Transformers with the Delta Rule over Sequence Length",
        source="arXiv:2406.06484", venue="NeurIPS", publish_date="2024-06-10",
        authors=["Songlin Yang", "Bailin Wang"], labels=["ssm", "architecture"],
        abstract="Replaces additive linear-attention accumulation with delta-rule rank-1 memory overwrites chunked for hardware-efficient tensor-core parallelism, sharpening associative recall relative to Mamba/GLA while remaining bounded by d_k x d_v state capacity.",
    )
    add(
        "c5_paper_jamba", "Paper",
        title="Hybrid Transformer-Mamba Language Models: Scaling Law & Recall Tradeoffs",
        source="arXiv:2403.19887", venue="arXiv", publish_date="2024-03-28",
        authors=["Opher Lieber", "Barak Lenz"], labels=["ssm"],
        abstract="Shows interleaving 1 full self-attention layer per 7 Mamba layers recovers nearly full Transformer in-context recall while keeping KV cache memory 8x smaller.",
    )
    add(
        "c5_exp_mqar", "Experiment",
        title="MQAR & RULER recall across pure DeltaNet vs 1:7 / 1:15 Softmax hybrids",
        status="complete", labels=["ssm"],
        config={"model_params": "1.1B", "d_head": 128, "kv_pairs": [16, 64, 256, 512], "ratio": ["pure", "1:15", "1:7"]},
        outcome="Pure DeltaNet achieved 98% recall at 64 pairs, collapsing to 41% at 512 pairs. 1:7 hybrid held 96.4% at 512 pairs; 1:15 hybrid unexpectedly stayed at 93.8% when softmax layers sat in upper half (layers 15, 23).",
        description="Placement of sparse softmax layers matters disproportionately: bottom-layer softmax placement scored only 72.1% vs upper-half 93.8%.",
    )
    add(
        "c5_bel_place", "Belief",
        title="Full softmax capacity is only needed in middle-to-upper composition layers of SSM hybrids",
        judgement="unproven", confidence=0.67, status="active", labels=["ssm"],
        description="At identical 1:15 softmax fraction, placing softmax layers at depth >= 0.5x outperforms early placement by +21.7 pts on 512-pair MQAR.",
    )

    link("c5_sub_ratio", "c5_root", "narrows")
    link("c5_paper_jamba", "c5_paper_deltanet", "cites_paper")
    link("c5_exp_mqar", "c5_sub_ratio", "produced_by")
    link("c5_exp_mqar", "c5_bel_place", "proves", valence=0.82, note="21.7-pt placement asymmetry at fixed 1:15 compute budget")

    # =========================================================================
    # 6. RL POST-TRAINING: ENTROPY COLLAPSE & LENGTH / VERIFIER EXPLOITS (rl)
    # =========================================================================
    add(
        "c6_root", "Issue",
        title="Prevent GRPO entropy collapse and reward-hacking verbosity spirals in verifiable reasoning",
        issue_kind="question", priority="high", status="active", labels=["rl", "alignment"],
        description="Outcome-only RL raises pass@1 temporarily but triggers sharp policy entropy collapse (0.48 -> 0.06 nats) after 400 steps, killing pass@16 diversity and driving 3.1x token inflation.",
    )
    add(
        "c6_sub_kl", "Issue",
        title="Test token-level vs sequence-level clipping and length-neutral advantage normalization",
        issue_kind="question", priority="high", status="active", labels=["rl"],
        description="Compare standard GRPO group-mean/std normalization vs token-mean loss (Dr. GRPO) with adaptive KL coef against pass@1 and pass@16 on MATH-500.",
    )
    add(
        "c6_paper_drgrpo", "Paper",
        title="Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)",
        source="arXiv:2503.20783", venue="arXiv", publish_date="2025-03-26",
        authors=["Zichen Liu", "Changyu Chen"], labels=["rl"],
        abstract="Identifies an optimization response-length bias inside standard GRPO's per-sequence length division and difficulty std division, showing Dr. GRPO removes artificial CoT length inflation on wrong answers without accuracy loss.",
    )
    add(
        "c6_exp_grpo", "Experiment",
        title="GRPO vs Dr. GRPO on 7B Qwen-Math across 1,200 RL steps",
        status="complete", labels=["rl"],
        config={"base_model": "7B", "steps": 1200, "group_size": 16, "kl_beta": 0.001},
        outcome="GRPO pass@1 rose +14.2% by step 500 then stagnated while mean response tokens ballooned 620 -> 1,940 (+3.1x) and pass@16 dropped -6.8%. Dr. GRPO kept responses at 810 tokens while still losing -4.9% pass@16 after step 800.",
        description="Eliminating length bias solves token bloat cleanly, but policy entropy collapse still destroys multi-attempt diversity past 800 steps.",
    )
    add(
        "c6_art_ent", "Artifact",
        title="Token-entropy vs pass@k bifurcation trajectory across RL steps 0-1200",
        status="complete",
        description="Once mean next-token entropy drops below 0.11 nats around step 680, pass@1 plateaus while pass@16 decays linearly at -0.9%/100 steps.",
    )
    add(
        "c6_bel_ent", "Belief",
        title="Removing GRPO length normalization alone does not halt late-step entropy collapse",
        judgement="proven", confidence=0.86, status="active", labels=["rl"],
        description="Dr. GRPO controls response length (810 vs 1,940 tokens) yet still suffers -4.9% pass@16 erosion once entropy drops under 0.11 nats.",
    )

    link("c6_sub_kl", "c6_root", "narrows")
    link("c6_exp_grpo", "c6_sub_kl", "produced_by")
    link("c6_art_ent", "c6_exp_grpo", "produced_by")
    link("c6_exp_grpo", "c6_bel_ent", "proves", valence=0.88, note="Pass@16 still falls -4.9% after step 800 despite flat token length")
    link("c6_paper_drgrpo", "c6_bel_ent", "favors", valence=0.6)

    # =========================================================================
    # 7. FP8 / SUB-8-BIT TRAINING DYNAMICS & ACTIVATION OUTLIERS (fp8)
    # =========================================================================
    add(
        "c7_root", "Issue",
        title="Diagnose delayed-scaling FP8 SwiGLU outlier spikes and stochastic-rounding underflow",
        issue_kind="question", priority="high", status="active", labels=["fp8", "kernels"],
        description="E4M3 tensor-wise delayed scaling diverges past 25B tokens on 3B models due to SwiGLU product amplification; fine-grained 1x128 tile scaling stabilizes training at +4% kernel cost, but small gradient coordinates still underflow without stochastic rounding.",
    )
    add(
        "c7_paper_dsfp8", "Paper",
        title="DeepSeek-V3 Technical Report: Fine-Grained Tile-Wise FP8 Mixed Precision Training",
        source="arXiv:2412.19437", venue="arXiv", publish_date="2024-12-27",
        authors=["DeepSeek-AI"], labels=["fp8", "kernels"],
        abstract="Introduces 1x128 activation tile-wise and 128x128 weight block-wise E4M3 quantization with periodic FP32 master accumulation every 4 K-tiles to eliminate tensor-core under-accumulation and outlier clipping loss.",
    )
    add(
        "c7_exp_fp8", "Experiment",
        title="Tensorwise delayed-amax vs 1x128 tile FP8 on 1.8B SwiGLU model",
        status="complete", labels=["fp8"],
        config={"params": "1.8B", "tokens": "40B", "scaling": ["tensor_delayed", "tile_1x128"], "accum_fp32_interval": 128},
        outcome="Tensorwise delayed scaling spiked at 26B tokens (NaN loss after RMSNorm gain hit 18.7 -> SwiGLU up*gate product > E4M3 max 448). Tile 1x128 completed 40B tokens smoothly matching BF16 within +0.004 val_loss (+3.8% kernel overhead).",
        description="Outlier amplification concentrates in post-RMSNorm SwiGLU channels before spreading downstream.",
    )
    add(
        "c7_art_act", "Artifact",
        title="Max |activation| growth curve across RMSNorm -> QKV vs RMSNorm -> SwiGLU",
        status="complete",
        description="Channel-wise outliers reach |x| > 90 in both SwiGLU inputs AND post-RMSNorm Q/K projections starting at 18B tokens whenever global RMSNorm weight penalty is absent.",
    )
    add(
        "c7_bel_fp8", "Belief",
        title="SwiGLU & post-RMSNorm outlier channels cross hardware precision boundaries simultaneously",
        judgement="unproven", confidence=0.69, status="active", labels=["fp8"],
        description="Same 18B-token RMSNorm weight-growth signature triggers both FP8 E4M3 overflow and downstream Key projection heavy tails.",
    )

    link("c7_exp_fp8", "c7_root", "produced_by")
    link("c7_art_act", "c7_exp_fp8", "produced_by")
    link("c7_exp_fp8", "c7_bel_fp8", "proves", valence=0.78)

    # =========================================================================
    # 8. RECURSIVE SYNTHETIC DATA AUTOPHAGY & CURRICULUM MIXING (autophagy)
    # =========================================================================
    add(
        "c8_root", "Issue",
        title="Quantify & prevent tail-knowledge autophagy across recursive synthetic-data generations",
        issue_kind="question", priority="high", status="active", labels=["data", "autophagy"],
        description="Training generation N+1 on uncurated synthetic text from generation N preserves top-1 validation perplexity through Gen-3 while silently collapsing long-tail entity recall and n-gram entropy by >45%.",
    )
    add(
        "c8_paper_mad", "Paper",
        title="AI models collapse when trained on recursively generated data",
        source="doi:10.1038/s41586-024-07566-y", venue="Nature", publish_date="2024-07-24",
        authors=["Ilia Shumailov", "Zakhar Shumaylov"], labels=["data", "autophagy"],
        abstract="Proves analytically and empirically that recursive replacement of real data with model samples induces irreversible tail-mode loss (model collapse) unless fresh human or verified grounding data is retained alongside synthetic rollouts.",
    )
    add(
        "c8_exp_gen", "Experiment",
        title="5-generation recursive FineWeb-synthetic training sweep (0%, 25%, 50% real anchor)",
        status="complete", labels=["data"],
        config={"generations": 5, "real_anchor_pct": [0.0, 0.25, 0.50], "model": "500M"},
        outcome="At 0% real anchor, Gen-1..4 WikiText PPL drifted modestly (14.2 -> 14.9) while rare-fact QA plummeted 61% -> 14% and distinct 4-gram ratio fell 0.81 -> 0.44. Retaining 25% verified human anchor arrested PPL drift but still lost 19% rare-fact recall unless stratified by rarity.",
        description="Uniform random retention fails to protect infrequent tail facts under temperature<1 synthetic sampling.",
    )
    add(
        "c8_bel_tail", "Belief",
        title="Aggregate validation perplexity hides severe tail-distribution collapse under synthetic loops",
        judgement="proven", confidence=0.91, status="active", labels=["data"],
        description="Only +0.7 PPL delta accompanied a -47 pt rare-fact collapse; uniform 25% real mixing still erodes tail facts.",
    )

    link("c8_exp_gen", "c8_root", "produced_by")
    link("c8_exp_gen", "c8_bel_tail", "proves", valence=0.92, note="+0.7 PPL delta vs -47 pt rare-fact collapse")
    link("c8_paper_mad", "c8_bel_tail", "proves", valence=0.85)

    # =========================================================================
    # GENUINE CROSS-CLUSTER STRUCTURAL BRIDGES (multi-hop discovery fuel!)
    # =========================================================================
    # Bridge A: FP8 RMSNorm outlier channel growth (Cluster 7) <-> KV-Cache 2-bit Key Kurtosis (Cluster 2)!
    link(
        "c7_art_act", "c2_bel_sink", "favors", valence=0.72,
        note="CROSS-CLUSTER BRIDGE: The exact 3 extreme Key-kurtosis channels in Cluster 2 coincide with unconstrained RMSNorm weight growth identified in Cluster 7 FP8 training runs."
    )
    link("c2_sub_had", "c7_root", "requires", note="Test whether regularizing RMSNorm gain eliminates need for sparse 1% KV outlier buffer")

    # Bridge B: Optimizer 2D spectral vs 1D norm conditioning (Cluster 1) <-> MoE router specialization collapse (Cluster 3)!
    link(
        "c1_paper_mod", "c3_bel_pareto", "favors", valence=0.65,
        note="CROSS-CLUSTER BRIDGE: Router gate W_gate is N -> E linear unembedding-like projection (needs l2->linf / column norm control, NOT Muon NS-5)."
    )
    link("c3_sub_bias", "c1_sub_emb", "requires", note="MoE gate logit growth shares operator-norm mismatch with embedding/unembedding layers")

    # Bridge C: RL entropy collapse (<0.11 nats, Cluster 6) <-> Speculative decoding acceptance distortion (Cluster 4)!
    link(
        "c6_art_ent", "c4_bel_crossover", "favors", valence=0.6,
        note="CROSS-CLUSTER BRIDGE: Post-RL entropy collapse inflates draft acceptance rate on boilerplate phrasing while starving reasoning diversity."
    )

    # Bridge D: Model Autophagy tail collapse (Cluster 8) <-> RL pass@16 diversity loss (Cluster 6)!
    link(
        "c8_bel_tail", "c6_bel_ent", "favors", valence=0.7,
        note="CROSS-CLUSTER BRIDGE: Unverified self-generated RL rollouts follow the same tail-mode erasure law even before formal self-training."
    )

    # Bridge E: KV quantization memory limits (Cluster 2) <-> SSM/DeltaNet hybrid ratio (Cluster 5)!
    link(
        "c2_exp_int2_raw", "c5_bel_place", "favors", valence=0.55,
        note="CROSS-CLUSTER BRIDGE: Both 2-bit Key compression and fixed-rank linear recurrence degrade at matched associative-binding capacity per head."
    )

    link("c1_paper_muon", "c1_bel_ortho", "favors", valence=0.5, note="Baseline Muon NS-5 formulation")
    link("c2_paper_kvq", "c2_bel_sink", "favors", valence=0.6, note="Pre-RoPE 1% dense-and-sparse outlier protection")
    link("c3_paper_ds", "c3_bel_pareto", "favors", valence=0.5, note="Aux-loss-free dynamic bias scheduling")
    link("c4_paper_eagle", "c4_bel_crossover", "favors", valence=0.5, note="Dynamic draft tree pruning baseline")
    link("c5_paper_deltanet", "c5_bel_place", "favors", valence=0.4, note="Fast-weight delta-rule recurrence state capacity")
    link("c7_paper_dsfp8", "c7_bel_fp8", "favors", valence=0.6, note="1x128 tile-wise E4M3 quantization eliminates delayed-scaling lag")
    link("c2_ws", "c2_bel_sink", "favors", valence=-0.25, note="Hadamard rotation papers suggest outlier channel redistribution")

    return nodes, edges


def seed_server(url: str) -> Dict[str, Any]:
    """Create all nodes and edges cleanly via Trackinizer's HTTP Client."""
    nodes, edges = _build_corpus()
    client = Client(url)
    client.wait_until_ready()

    key_to_uuid: Dict[str, uuid.UUID] = {}
    prio_map = {"critical": 0, "high": 1, "medium": 2, "low": 3, "backlog": 4}
    for key, (kind, fields) in nodes.items():
        body = dict(fields)
        if kind == "Issue":
            ik = body.get("issue_kind")
            if isinstance(ik, str):
                body["issue_kind"] = [ik]
            pr = body.get("priority")
            if isinstance(pr, str):
                body["priority"] = prio_map.get(pr.lower(), 1)
        if kind in ("Paper", "Experiment", "Belief", "CodeChange", "AgentSession", "WebSearch", "WebResult"):
            body.setdefault("owner", ACTOR)
        uid = client.submit(kind, body)
        key_to_uuid[key] = uid

    edge_count = 0
    for src_key, dst_key, ekind, meta in edges:
        client.add_edge(
            key_to_uuid[src_key],
            key_to_uuid[dst_key],
            ekind,
            actor=ACTOR,
            note=str(meta.get("note", "")),
            valence=meta.get("valence"),
            labels=meta.get("labels"),
        )
        edge_count += 1

    return {"records": len(key_to_uuid), "edges": edge_count, "url": url}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed rich 8-cluster ML-Science graph")
    parser.add_argument("--url", default=os.environ.get("TRACKINIZER_URL", "http://127.0.0.1:8845"))
    args = parser.parse_args(argv)
    summary = seed_server(args.url)
    print(f"Seeded ML-Science graph: {summary['records']} records, {summary['edges']} edges -> {summary['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
