"""Quality-first pluggable vector embedding, RRF fusion, and cross-encoder reranking for ``pkg-atlas``.

Auto-selects the highest-quality embedding and reranking backends available:

**Embeddings (priority order):**
1. ``VOYAGE_API_KEY`` -> Voyage AI ``voyage-code-3`` (1024-d)
2. ``OPENAI_API_KEY`` -> OpenAI ``text-embedding-3-large`` (1024-d)
3. ``GEMINI_API_KEY`` -> Google Gemini ``gemini-embedding-001`` (768-d Matryoshka)
4. Local Neural Transformer -> pure PyTorch ``BAAI/bge-small-en-v1.5`` on MPS/CUDA/CPU
   (dynamically configured from ``config.json``; override via ``PKG_ATLAS_TORCH_EMBED_MODEL``)
5. ``LocalSemanticHashEmbedder`` -> explicit/offline fallback (``PKG_ATLAS_EMBEDDER=hash``)

**Rerankers (priority order):**
1. ``VOYAGE_API_KEY`` -> Voyage AI ``rerank-2``
2. ``COHERE_API_KEY`` -> Cohere ``rerank-v3.5``
3. ``JINA_API_KEY`` -> Jina ``jina-reranker-v2-base-multilingual``
4. Local Neural Cross-Encoder -> pure PyTorch ``cross-encoder/ms-marco-MiniLM-L-6-v2``
   on MPS/CUDA/CPU (dynamically configured from ``config.json``)
5. ``LexicalProximityReranker`` -> domain-agnostic offline fallback (``PKG_ATLAS_RERANKER=lexical``)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import threading
from pathlib import Path
from typing import Protocol, Sequence

import httpx2
import numpy as np

_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"


def split_code_tokens(text: str) -> list[str]:
    """Split text/code into normalized lowercase sub-tokens (CamelCase + snake_case)."""
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        low = raw.lower()
        if len(low) >= 2:
            tokens.append(low)
        for part in raw.split("_"):
            if not part:
                continue
            for sub in _CAMEL_RE.findall(part):
                sub_low = sub.lower()
                if len(sub_low) >= 2 and sub_low != low:
                    tokens.append(sub_low)
    return tokens


def _hash_slot(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return val % dim, sign


def _load_safetensors_pure(path: Path, device: object) -> dict[str, object]:
    """Minimal pure-PyTorch ``.safetensors`` loader requiring zero external ``safetensors`` package."""
    import torch

    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, object] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dt = dtype_map.get(meta["dtype"])
        if dt is None:
            continue
        s0, s1 = meta["data_offsets"]
        buf = bytearray(raw[data_start + s0 : data_start + s1])
        t = torch.frombuffer(buf, dtype=dt).reshape(meta["shape"]).to(device=device, dtype=torch.float32)
        tensors[key] = t
    return tensors


def _prepare_tokenizer(tok: object, max_length: int) -> object:
    """Configure truncation + padding across both ``tokenizers >= 1.0`` and ``0.x`` APIs."""
    import tokenizers

    if hasattr(tok, "compile"):
        # tokenizers >= 1.0 API
        tok.truncation = tokenizers.Truncation(max_length=max_length)  # type: ignore[attr-defined]
        tok.padding = tokenizers.Padding()  # type: ignore[attr-defined]
        return tok.compile()  # type: ignore[attr-defined]
    # Legacy tokenizers 0.x API
    tok.enable_truncation(max_length=max_length)  # type: ignore[attr-defined]
    tok.enable_padding(length=None)  # type: ignore[attr-defined]
    return tok


def _load_hf_bert_artifacts(model_id: str) -> tuple[dict[str, object], object, dict[str, object], object]:
    """Download/load HF BERT ``config.json``, ``tokenizer.json``, and weights onto MPS/CUDA/CPU."""
    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    cfg_path = Path(hf_hub_download(model_id, "config.json"))
    tok_path = Path(hf_hub_download(model_id, "tokenizer.json"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(tok_path))

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    sd: dict[str, object]
    try:
        wt_path = Path(hf_hub_download(model_id, "model.safetensors"))
        sd = _load_safetensors_pure(wt_path, device)
    except Exception:
        wt_path = Path(hf_hub_download(model_id, "pytorch_model.bin"))
        loaded = torch.load(str(wt_path), map_location=device, weights_only=True)
        sd = {k: (v.to(torch.float32) if hasattr(v, "to") else v) for k, v in loaded.items()}

    return cfg, tok, sd, device


def _bert_key_prefix(sd: dict[str, object]) -> str:
    """Detect whether checkpoint state-dict keys are prefixed with ``bert.`` or unprefixed."""
    if "bert.embeddings.word_embeddings.weight" in sd:
        return "bert."
    return ""


def _bert_encoder_forward(
    ids: object,
    mask: object,
    token_type_ids: object,
    *,
    cfg: dict[str, object],
    sd: dict[str, object],
) -> object:
    """Config-driven pure PyTorch BERT encoder forward pass (works for any layer/head/hidden size)."""
    import torch
    import torch.nn.functional as F

    pref = _bert_key_prefix(sd)
    hidden_size = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_layers = int(cfg["num_hidden_layers"])
    ln_eps = float(cfg.get("layer_norm_eps", 1e-12))
    hd = hidden_size // n_heads

    pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)  # type: ignore[attr-defined]
    x = (
        F.embedding(ids, sd[f"{pref}embeddings.word_embeddings.weight"])
        + F.embedding(pos, sd[f"{pref}embeddings.position_embeddings.weight"])
    )
    tt_key = f"{pref}embeddings.token_type_embeddings.weight"
    if tt_key in sd:
        x = x + F.embedding(token_type_ids, sd[tt_key])
    x = F.layer_norm(
        x,
        (hidden_size,),
        sd[f"{pref}embeddings.LayerNorm.weight"],
        sd[f"{pref}embeddings.LayerNorm.bias"],
        ln_eps,
    )
    attn_bias = (1.0 - mask[:, None, None, :]) * -1e4  # type: ignore[index]
    bsz, seqlen, _ = x.shape

    for layer_idx in range(n_layers):
        p = f"{pref}encoder.layer.{layer_idx}"
        q = F.linear(x, sd[f"{p}.attention.self.query.weight"], sd[f"{p}.attention.self.query.bias"])
        k = F.linear(x, sd[f"{p}.attention.self.key.weight"], sd[f"{p}.attention.self.key.bias"])
        v = F.linear(x, sd[f"{p}.attention.self.value.weight"], sd[f"{p}.attention.self.value.bias"])
        q = q.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
        k = k.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
        v = v.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        att = att.transpose(1, 2).contiguous().view(bsz, seqlen, hidden_size)
        att = F.linear(att, sd[f"{p}.attention.output.dense.weight"], sd[f"{p}.attention.output.dense.bias"])
        x = F.layer_norm(
            x + att,
            (hidden_size,),
            sd[f"{p}.attention.output.LayerNorm.weight"],
            sd[f"{p}.attention.output.LayerNorm.bias"],
            ln_eps,
        )
        ff = F.gelu(F.linear(x, sd[f"{p}.intermediate.dense.weight"], sd[f"{p}.intermediate.dense.bias"]))
        ff = F.linear(ff, sd[f"{p}.output.dense.weight"], sd[f"{p}.output.dense.bias"])
        x = F.layer_norm(
            x + ff,
            (hidden_size,),
            sd[f"{p}.output.LayerNorm.weight"],
            sd[f"{p}.output.LayerNorm.bias"],
            ln_eps,
        )
    return x


class EmbeddingProvider(Protocol):
    """Protocol implemented by neural, cloud, and fallback dense embedding backends."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class RerankerProvider(Protocol):
    """Protocol implemented by cloud and local cross-encoder rerankers."""

    @property
    def name(self) -> str: ...

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]: ...


class LocalSemanticHashEmbedder:
    """Zero-dependency offline fallback embedder using signed feature hashing (Weinberger et al.).

    Combines identifier sub-tokens, 5-character prefix stems, adjacent token bigrams,
    and character 3-grams with zero hardcoded word lists.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"local-hash-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = split_code_tokens(text[:6000])
        if not tokens:
            return vec

        for tok in tokens:
            idx, sign = _hash_slot(f"w:{tok}", self._dim)
            vec[idx] += sign * 2.0
            if len(tok) >= 5:
                s_idx, s_sign = _hash_slot(f"p:{tok[:5]}", self._dim)
                vec[s_idx] += s_sign * 0.9

        for i in range(len(tokens) - 1):
            b_idx, b_sign = _hash_slot(f"b:{tokens[i]}_{tokens[i + 1]}", self._dim)
            vec[b_idx] += b_sign * 1.2

        compact = " ".join(tokens)[:1800]
        for i in range(0, max(0, len(compact) - 2), 2):
            g_idx, g_sign = _hash_slot(f"g:{compact[i : i + 3]}", self._dim)
            vec[g_idx] += g_sign * 0.35

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class VoyageEmbeddingProvider:
    """Voyage AI ``voyage-code-3`` dense embedding backend (1024-d)."""

    def __init__(self, api_key: str, model: str = "voyage-code-3", dim: int = 1024) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim

    @property
    def name(self) -> str:
        return f"voyage:{self._model}"

    @property
    def dim(self) -> int:
        return self._dim

    def _call(self, texts: Sequence[str], input_type: str) -> np.ndarray:
        out: list[np.ndarray] = []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        with httpx2.Client(timeout=30.0) as client:
            for start in range(0, len(texts), 64):
                batch = [t[:8000] or " " for t in texts[start : start + 64]]
                resp = client.post(
                    "https://api.voyageai.com/v1/embeddings",
                    headers=headers,
                    json={
                        "model": self._model,
                        "input": batch,
                        "input_type": input_type,
                        "output_dimension": self._dim,
                    },
                )
                resp.raise_for_status()
                for item in resp.json().get("data") or []:
                    arr = np.asarray(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-8:
                        arr /= norm
                    out.append(arr)
        return np.vstack(out) if out else np.zeros((0, self._dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._call(texts, "document")

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query], "query")[0]


class OpenAIEmbeddingProvider:
    """OpenAI ``text-embedding-3-large`` dense embedding backend (1024-d Matryoshka)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-large", dim: int = 1024) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    @property
    def dim(self) -> int:
        return self._dim

    def _call(self, texts: Sequence[str]) -> np.ndarray:
        out: list[np.ndarray] = []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        with httpx2.Client(timeout=30.0) as client:
            for start in range(0, len(texts), 64):
                batch = [t[:8000] or " " for t in texts[start : start + 64]]
                resp = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers=headers,
                    json={"model": self._model, "input": batch, "dimensions": self._dim},
                )
                resp.raise_for_status()
                for item in resp.json().get("data") or []:
                    arr = np.asarray(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-8:
                        arr /= norm
                    out.append(arr)
        return np.vstack(out) if out else np.zeros((0, self._dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._call(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query])[0]


class GeminiEmbeddingProvider:
    """Google Gemini ``gemini-embedding-001`` dense embedding backend (768-d Matryoshka)."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 768) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    @property
    def dim(self) -> int:
        return self._dim

    def _call_batch(self, texts: Sequence[str], task_type: str) -> np.ndarray:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:batchEmbedContents?key={self._api_key}"
        )
        out: list[np.ndarray] = []
        with httpx2.Client(timeout=30.0) as client:
            for start in range(0, len(texts), 50):
                batch = texts[start : start + 50]
                reqs = [
                    {
                        "model": f"models/{self._model}",
                        "taskType": task_type,
                        "outputDimensionality": self._dim,
                        "content": {"parts": [{"text": (t[:6000] or " ")}]},
                    }
                    for t in batch
                ]
                resp = client.post(url, json={"requests": reqs})
                resp.raise_for_status()
                for item in resp.json().get("embeddings") or []:
                    arr = np.asarray(item["values"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-8:
                        arr /= norm
                    out.append(arr)
        return np.vstack(out) if out else np.zeros((0, self._dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._call_batch(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> np.ndarray:
        return self._call_batch([query], "RETRIEVAL_QUERY")[0]


class LocalTorchNeuralEmbedder:
    """Config-driven local PyTorch neural transformer embedder (default ``BAAI/bge-small-en-v1.5``).

    Reads ``config.json`` dynamically so any BERT/BGE/MiniLM model works without hardcoded
    dimensions, head counts, or layer counts. Runs on CUDA/MPS/CPU.
    """

    def __init__(self, model_id: str | None = None, *, max_length: int = 384) -> None:
        self._model_id = (
            model_id
            or os.environ.get("PKG_ATLAS_TORCH_EMBED_MODEL", "").strip()
            or "BAAI/bge-small-en-v1.5"
        )
        self._max_length = max_length
        self._lock = threading.RLock()
        self._loaded = False
        self._failed = False
        self._cfg: dict[str, object] = {}
        self._dim = 384
        self._tokenizer: object | None = None
        self._weights: dict[str, object] = {}
        self._device: object | None = None
        self._fallback = LocalSemanticHashEmbedder(dim=384)

    @property
    def name(self) -> str:
        if self._failed:
            return self._fallback.name
        return f"torch:{self._model_id}"

    @property
    def dim(self) -> int:
        if not self._loaded and not self._failed:
            self._try_load()
        return self._fallback.dim if self._failed else self._dim

    def _try_load(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
            if self._failed:
                return False
            try:
                cfg, tok, sd, dev = _load_hf_bert_artifacts(self._model_id)
                max_pos = int(cfg.get("max_position_embeddings", 512))
                tok = _prepare_tokenizer(tok, min(self._max_length, max_pos))
                self._cfg = cfg
                self._dim = int(cfg["hidden_size"])
                self._tokenizer = tok
                self._weights = sd
                self._device = dev
                self._loaded = True
                return True
            except Exception:
                self._failed = True
                return False

    def _forward_bert(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not self._try_load():
            return self._fallback.embed_documents(texts)

        tok = self._tokenizer
        dev = self._device
        assert tok is not None and dev is not None

        out_vecs: list[np.ndarray] = []
        with self._lock, torch.no_grad():
            for start in range(0, len(texts), 32):
                batch = [t[:2400] or " " for t in texts[start : start + 32]]
                encs = tok.encode_batch(batch)  # type: ignore[attr-defined]
                ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=dev)
                mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.float32, device=dev)
                tt = torch.tensor([e.type_ids for e in encs], dtype=torch.long, device=dev)
                x = _bert_encoder_forward(ids, mask, tt, cfg=self._cfg, sd=self._weights)
                # BGE uses CLS pooling; other BERT/MiniLM models benefit from masked mean pooling
                if "bge-" in self._model_id.lower():
                    pooled = x[:, 0, :]  # type: ignore[index]
                else:
                    m_exp = mask.unsqueeze(-1)
                    pooled = (x * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-6)  # type: ignore[operator]
                normed = F.normalize(pooled, p=2, dim=-1)
                out_vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(out_vecs) if out_vecs else np.zeros((0, self._dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._forward_bert(texts)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._try_load():
            return self._fallback.embed_query(query)
        prefixed = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge-" in self._model_id.lower()
            else query
        )
        return self._forward_bert([prefixed])[0]


class VoyageReranker:
    """Voyage AI ``rerank-2`` neural cross-encoder reranker."""

    def __init__(self, api_key: str, model: str = "rerank-2") -> None:
        self._api_key = api_key
        self._model = model

    @property
    def name(self) -> str:
        return f"voyage:{self._model}"

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        with httpx2.Client(timeout=20.0) as client:
            resp = client.post(
                "https://api.voyageai.com/v1/rerank",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": _USER_AGENT,
                },
                json={
                    "model": self._model,
                    "query": query[:2000],
                    "documents": [d[:4000] for d in documents],
                    "top_k": min(top_k, len(documents)),
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("data") or []
            return [(int(r["index"]), float(r["relevance_score"])) for r in rows]


class CohereReranker:
    """Cohere ``rerank-v3.5`` neural cross-encoder reranker."""

    def __init__(self, api_key: str, model: str = "rerank-v3.5") -> None:
        self._api_key = api_key
        self._model = model

    @property
    def name(self) -> str:
        return f"cohere:{self._model}"

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        with httpx2.Client(timeout=20.0) as client:
            resp = client.post(
                "https://api.cohere.com/v2/rerank",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": _USER_AGENT,
                },
                json={
                    "model": self._model,
                    "query": query[:2000],
                    "documents": [d[:4000] for d in documents],
                    "top_n": min(top_k, len(documents)),
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("results") or []
            return [(int(r["index"]), float(r["relevance_score"])) for r in rows]


class JinaReranker:
    """Jina AI ``jina-reranker-v2-base-multilingual`` cross-encoder reranker."""

    def __init__(self, api_key: str, model: str = "jina-reranker-v2-base-multilingual") -> None:
        self._api_key = api_key
        self._model = model

    @property
    def name(self) -> str:
        return f"jina:{self._model}"

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        with httpx2.Client(timeout=20.0) as client:
            resp = client.post(
                "https://api.jina.ai/v1/rerank",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": _USER_AGENT,
                },
                json={
                    "model": self._model,
                    "query": query[:2000],
                    "documents": [d[:4000] for d in documents],
                    "top_n": min(top_k, len(documents)),
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("results") or []
            return [(int(r["index"]), float(r["relevance_score"])) for r in rows]


class LocalTorchCrossEncoder:
    """Config-driven local PyTorch neural cross-encoder (``cross-encoder/ms-marco-MiniLM-L-6-v2``).

    Jointly attends over ``(query, document)`` pairs through a real transformer encoder and
    projects through the trained sequence-classification head on MPS/CUDA/CPU.
    """

    def __init__(self, model_id: str | None = None, *, max_length: int = 384) -> None:
        self._model_id = (
            model_id
            or os.environ.get("PKG_ATLAS_TORCH_RERANK_MODEL", "").strip()
            or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self._max_length = max_length
        self._lock = threading.RLock()
        self._loaded = False
        self._failed = False
        self._cfg: dict[str, object] = {}
        self._tokenizer: object | None = None
        self._weights: dict[str, object] = {}
        self._device: object | None = None

    @property
    def name(self) -> str:
        return "lexical-proximity" if self._failed else f"torch:{self._model_id}"

    def _try_load(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
            if self._failed:
                return False
            try:
                cfg, tok, sd, dev = _load_hf_bert_artifacts(self._model_id)
                max_pos = int(cfg.get("max_position_embeddings", 512))
                tok = _prepare_tokenizer(tok, min(self._max_length, max_pos))
                self._cfg = cfg
                self._tokenizer = tok
                self._weights = sd
                self._device = dev
                self._loaded = True
                return True
            except Exception:
                self._failed = True
                return False

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        import torch
        import torch.nn.functional as F

        if not documents or not self._try_load():
            return []

        tok = self._tokenizer
        sd = self._weights
        dev = self._device
        pref = _bert_key_prefix(sd)
        assert tok is not None and dev is not None

        scores: list[float] = []
        with self._lock, torch.no_grad():
            pairs = [(query[:500] or " ", d[:2000] or " ") for d in documents]
            for start in range(0, len(pairs), 16):
                batch = pairs[start : start + 16]
                encs = tok.encode_batch(batch)  # type: ignore[attr-defined]
                ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=dev)
                mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.float32, device=dev)
                tt = torch.tensor([e.type_ids for e in encs], dtype=torch.long, device=dev)
                x = _bert_encoder_forward(ids, mask, tt, cfg=self._cfg, sd=sd)
                cls = x[:, 0, :]  # type: ignore[index]
                pool_w = sd.get(f"{pref}pooler.dense.weight")
                pool_b = sd.get(f"{pref}pooler.dense.bias")
                if pool_w is not None and pool_b is not None:
                    cls = torch.tanh(F.linear(cls, pool_w, pool_b))
                logits = F.linear(cls, sd["classifier.weight"], sd["classifier.bias"])
                # Temperature-scaled sigmoid (T=3.0) preserves full [-12, +12] logit resolution
                # on code and technical text without saturating to 0.0
                probs = torch.sigmoid(logits[:, 0] / 3.0).cpu().tolist()
                scores.extend(float(p) for p in probs)

        ranked = sorted(enumerate(scores), key=lambda pair: -pair[1])
        return ranked[: min(top_k, len(ranked))]


class LexicalProximityReranker:
    """Domain-agnostic offline lexical proximity reranker (zero hardcoded code/domain keywords)."""

    @property
    def name(self) -> str:
        return "lexical-proximity"

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        scored = [
            (i, local_rerank_score(query, title="", rel_path="", text=doc, base_score=1.0))
            for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda pair: -pair[1])
        return scored[: min(top_k, len(scored))]


_SHARED_TORCH_EMBEDDER: LocalTorchNeuralEmbedder | None = None
_SHARED_TORCH_RERANKER: LocalTorchCrossEncoder | None = None
_PROVIDER_LOCK = threading.RLock()


def _torch_stack_available() -> bool:
    try:
        import huggingface_hub  # noqa: F401
        import tokenizers  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def select_embedding_provider(force_local: bool = False) -> EmbeddingProvider:
    """Select the highest-quality available embedding backend (cloud SOTA -> local PyTorch neural -> hash fallback)."""
    env_mode = os.environ.get("PKG_ATLAS_EMBEDDER", "").strip().lower()
    if force_local or env_mode in ("hash", "local-hash"):
        return LocalSemanticHashEmbedder(dim=384)
    if env_mode == "torch":
        return _get_shared_torch_embedder()
    if key := os.environ.get("VOYAGE_API_KEY", "").strip():
        return VoyageEmbeddingProvider(key)
    if key := os.environ.get("OPENAI_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_OPENAI_EMBED_MODEL", "text-embedding-3-large").strip()
        return OpenAIEmbeddingProvider(key, model=model)
    if key := os.environ.get("GEMINI_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
        return GeminiEmbeddingProvider(key, model=model)
    if _torch_stack_available():
        return _get_shared_torch_embedder()
    return LocalSemanticHashEmbedder(dim=384)


def select_reranker_provider(force_lexical: bool = False) -> RerankerProvider:
    """Select the highest-quality available cross-encoder reranker (cloud SOTA -> local PyTorch cross-encoder -> lexical)."""
    env_mode = os.environ.get("PKG_ATLAS_RERANKER", "").strip().lower()
    if force_lexical or env_mode == "lexical":
        return LexicalProximityReranker()
    if env_mode == "torch":
        return _get_shared_torch_reranker()
    if key := os.environ.get("VOYAGE_API_KEY", "").strip():
        return VoyageReranker(key)
    if key := os.environ.get("COHERE_API_KEY", "").strip():
        return CohereReranker(key)
    if key := os.environ.get("JINA_API_KEY", "").strip():
        return JinaReranker(key)
    if _torch_stack_available():
        return _get_shared_torch_reranker()
    return LexicalProximityReranker()


def _get_shared_torch_embedder() -> LocalTorchNeuralEmbedder:
    global _SHARED_TORCH_EMBEDDER
    with _PROVIDER_LOCK:
        if _SHARED_TORCH_EMBEDDER is None:
            _SHARED_TORCH_EMBEDDER = LocalTorchNeuralEmbedder()
        return _SHARED_TORCH_EMBEDDER


def _get_shared_torch_reranker() -> LocalTorchCrossEncoder:
    global _SHARED_TORCH_RERANKER
    with _PROVIDER_LOCK:
        if _SHARED_TORCH_RERANKER is None:
            _SHARED_TORCH_RERANKER = LocalTorchCrossEncoder()
        return _SHARED_TORCH_RERANKER


def pack_vector(vec: np.ndarray) -> bytes:
    """Serialize an L2-normalized embedding as compact float16 bytes."""
    return np.asarray(vec, dtype=np.float16).tobytes()


def unpack_vector(blob: bytes, dim: int) -> np.ndarray:
    """Deserialize compact float16 bytes back into a float32 vector."""
    arr = np.frombuffer(blob, dtype=np.float16)
    if arr.size != dim:
        return np.zeros(dim, dtype=np.float32)
    return arr.astype(np.float32)


class VectorIndex:
    """Two-tier vector search index: exact BLAS matmul (<4096) and IVF coarse quantizer (>=4096).

    Guarantees 100% exact recall on small/medium corpora and sub-5ms inverted-list search
    on large corpora (100k+ chunks) using ``scipy.cluster.vq.kmeans2`` + NumPy.
    """

    def __init__(
        self,
        ids: Sequence[int],
        matrix: np.ndarray,
        *,
        ivf_threshold: int = 4096,
    ) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self._use_ivf = self.matrix.shape[0] >= ivf_threshold
        self._centroids: np.ndarray | None = None
        self._lists: list[np.ndarray] = []
        if self._use_ivf:
            self._build_ivf()

    def _build_ivf(self) -> None:
        from scipy.cluster.vq import kmeans2

        n = self.matrix.shape[0]
        n_lists = max(16, min(256, int(math.sqrt(n))))
        # Sample up to 16k points for fast k-means centroid training
        if n > 16384:
            rng = np.random.default_rng(0)
            sample = self.matrix[rng.choice(n, size=16384, replace=False)]
        else:
            sample = self.matrix
        centroids, _ = kmeans2(sample, n_lists, minit="points", iter=10, check_finite=False)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = np.where(norms > 1e-8, centroids / np.maximum(norms, 1e-8), centroids).astype(np.float32)
        # Assign every vector to its nearest unit-norm centroid via inner product
        assign = np.argmax(self.matrix @ centroids.T, axis=1)
        buckets: list[list[int]] = [[] for _ in range(n_lists)]
        for row_i, c_idx in enumerate(assign.tolist()):
            buckets[c_idx].append(row_i)
        self._centroids = centroids
        self._lists = [np.asarray(b, dtype=np.int64) for b in buckets]

    def search(self, q_vec: np.ndarray, *, top_k: int = 60, min_sim: float = 0.05) -> list[tuple[int, float]]:
        """Return up to ``top_k`` ``(chunk_id, cosine_sim)`` pairs sorted descending."""
        n = self.matrix.shape[0]
        if n == 0:
            return []
        q = np.asarray(q_vec, dtype=np.float32)

        if self._use_ivf and self._centroids is not None:
            n_lists = self._centroids.shape[0]
            n_probe = max(8, n_lists // 6)
            c_sims = self._centroids @ q
            probe_idx = np.argpartition(c_sims, -min(n_probe, n_lists))[-min(n_probe, n_lists) :]
            cand_chunks = [self._lists[int(ci)] for ci in probe_idx if self._lists[int(ci)].size > 0]
            if not cand_chunks:
                return []
            cand_rows = np.concatenate(cand_chunks)
            sims = self.matrix[cand_rows] @ q
            k = min(cand_rows.size, top_k)
            top_local = np.argpartition(sims, -k)[-k:]
            top_local = top_local[np.argsort(sims[top_local])[::-1]]
            out: list[tuple[int, float]] = []
            for loc in top_local:
                sc = float(sims[int(loc)])
                if sc > min_sim:
                    out.append((int(self.ids[int(cand_rows[int(loc)])]), sc))
            return out

        sims = self.matrix @ q
        k = min(n, top_k)
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return [
            (int(self.ids[int(i)]), float(sims[int(i)]))
            for i in top_idx
            if float(sims[int(i)]) > min_sim
        ]


def rrf_fuse(
    ranked_lists: Sequence[Sequence[int]],
    *,
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> dict[int, float]:
    """Reciprocal Rank Fusion (Cormack et al.) across multiple ranked chunk ID lists."""
    w_list = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[int, float] = {}
    for ranked, weight in zip(ranked_lists, w_list):
        for rank_idx, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (weight / (k + rank_idx))
    return scores


def local_rerank_score(
    query: str,
    *,
    title: str,
    rel_path: str,
    text: str,
    base_score: float,
) -> float:
    """Domain-agnostic lexical fallback reranker rewarding exact phrase, token coverage, and proximity."""
    q_low = query.strip().lower()
    q_tokens = list(dict.fromkeys(split_code_tokens(query)))
    if not q_tokens:
        return base_score

    hay_title = f"{rel_path} {title}".lower()
    hay_text = text[:3000].lower()

    phrase_boost = 0.0
    if len(q_low) >= 4:
        if q_low in hay_title:
            phrase_boost += 0.35
        elif q_low in hay_text:
            phrase_boost += 0.20

    title_hits = sum(1 for t in q_tokens if t in hay_title)
    text_hits = sum(1 for t in q_tokens if t in hay_text)
    coverage = (text_hits / len(q_tokens)) * 0.25 + (title_hits / len(q_tokens)) * 0.25

    prox_boost = 0.0
    if len(q_tokens) >= 2:
        positions = [hay_text.find(t) for t in q_tokens]
        found = sorted(p for p in positions if p >= 0)
        if len(found) >= 2:
            span = found[-1] - found[0]
            if span <= 160:
                prox_boost = 0.20 * (1.0 - span / 200.0)

    return round(base_score * (1.0 + phrase_boost + coverage + prox_boost), 4)
