"""Pluggable hybrid vector embedding, RRF fusion, and reranking engine for ``pkg-atlas``.

Runs 100% locally with zero API keys by default via ``LocalSemanticHashEmbedder``
(identifier-splitting + stem + bigram + character n-gram dense embeddings in
NumPy/float16), and automatically upgrades to SOTA cloud providers whenever an
optional API key is configured:

- ``VOYAGE_API_KEY`` -> Voyage AI ``voyage-code-3`` embeddings + ``rerank-2``
- ``OPENAI_API_KEY`` -> OpenAI ``text-embedding-3-small``
- ``GEMINI_API_KEY`` -> Google Gemini ``text-embedding-004``
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol, Sequence

import httpx2
import numpy as np

_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"

# Lightweight domain concept expansion so offline semantic queries bridge
# common engineering synonyms (e.g. "auth" <-> "authentication" <-> "token").
_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("auth", "authenticate", "authentication", "login", "jwt", "token", "oauth", "credential"),
    ("db", "database", "sql", "sqlite", "postgres", "query", "schema", "migration"),
    ("cache", "memoize", "ttl", "lru", "store", "persist", "checkpoint"),
    ("err", "error", "exception", "fail", "failure", "crash", "traceback", "timeout"),
    ("cfg", "config", "configuration", "settings", "option", "override", "param", "parameter"),
    ("opt", "optimize", "optimizer", "muon", "adam", "adamw", "sgd", "gradient", "lr"),
    ("quant", "quantize", "quantization", "int8", "int4", "fp8", "bf16", "scale"),
    ("eval", "evaluate", "evaluation", "benchmark", "metric", "score", "verifier", "judge", "rubric"),
    ("async", "await", "concurrent", "parallel", "thread", "worker", "pool", "lock"),
    ("graph", "node", "edge", "caller", "callee", "dependency", "import", "impact"),
    ("embed", "embedding", "vector", "semantic", "cosine", "rerank", "retrieval", "search"),
    ("test", "pytest", "assert", "fixture", "mock", "regression", "unit"),
    ("http", "api", "endpoint", "route", "rest", "openapi", "swagger", "request", "response"),
)

_SYNONYM_CANONICAL: dict[str, str] = {}
for _idx, _group in enumerate(_CONCEPT_GROUPS):
    _canon = f"__concept_{_idx}"
    for _word in _group:
        _SYNONYM_CANONICAL[_word] = _canon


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


class EmbeddingProvider(Protocol):
    """Protocol implemented by local and cloud dense embedding backends."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class LocalSemanticHashEmbedder:
    """Zero-dependency offline dense embedder for code, docs, and papers.

    Uses signed feature hashing (Weinberger et al.) over four complementary views:
    1. Split identifier sub-tokens (CamelCase + snake_case)
    2. Porter-like prefix stems (4- and 6-char prefixes)
    3. Adjacent token bigrams (captures phrases like "rate limit" or "row scale")
    4. Character 3- and 4-grams + engineering concept folding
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
        clipped = text[:6000]
        tokens = split_code_tokens(clipped)
        if not tokens:
            return vec

        # 1. Exact & split sub-tokens + concept folding + prefix stems
        for tok in tokens:
            idx, sign = _hash_slot(f"w:{tok}", self._dim)
            vec[idx] += sign * 2.0
            if len(tok) >= 5:
                s_idx, s_sign = _hash_slot(f"p:{tok[:5]}", self._dim)
                vec[s_idx] += s_sign * 0.9
            canon = _SYNONYM_CANONICAL.get(tok)
            if canon:
                c_idx, c_sign = _hash_slot(f"c:{canon}", self._dim)
                vec[c_idx] += c_sign * 1.4

        # 2. Token bigrams (phrase structure)
        for i in range(len(tokens) - 1):
            b_idx, b_sign = _hash_slot(f"b:{tokens[i]}_{tokens[i + 1]}", self._dim)
            vec[b_idx] += b_sign * 1.2

        # 3. Character 3-grams on compact normalized text (typo & morphology resilience)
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
    """Optional SOTA Voyage AI ``voyage-code-3`` embedder + ``rerank-2`` reranker."""

    def __init__(self, api_key: str, model: str = "voyage-code-3", dim: int = 1024) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim
        self._fallback = LocalSemanticHashEmbedder(dim=384)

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
        batch_size = 64
        with httpx2.Client(timeout=30.0) as client:
            for start in range(0, len(texts), batch_size):
                batch = [t[:8000] or " " for t in texts[start : start + batch_size]]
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
                data = resp.json().get("data") or []
                for item in data:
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

    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        with httpx2.Client(timeout=20.0) as client:
            resp = client.post(
                "https://api.voyageai.com/v1/rerank",
                headers=headers,
                json={
                    "model": "rerank-2-lite",
                    "query": query[:2000],
                    "documents": [d[:4000] for d in documents],
                    "top_k": min(top_k, len(documents)),
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("data") or []
            return [(int(r["index"]), float(r["relevance_score"])) for r in rows]


class OpenAIEmbeddingProvider:
    """Optional OpenAI ``text-embedding-3-small`` embedding backend."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 512) -> None:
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
    """Optional Google Gemini ``text-embedding-004`` embedding backend."""

    def __init__(self, api_key: str, model: str = "text-embedding-004", dim: int = 768) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    @property
    def dim(self) -> int:
        return self._dim

    def _call_batch(self, texts: Sequence[str]) -> np.ndarray:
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
        return self._call_batch(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call_batch([query])[0]


class LocalTorchNeuralEmbedder:
    """Opt-in zero-API-key offline neural transformer embedder (``BAAI/bge-small-en-v1.5``).

    Uses already-installed ``torch`` + ``tokenizers`` (pure PyTorch BERT forward pass
    with zero ``transformers``/``onnxruntime`` dependency) so true 384-d semantic
    embeddings run locally on Apple Silicon MPS or CPU when ``PKG_ATLAS_EMBEDDER=torch``.
    """

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model_id = model_id
        self._dim = 384
        self._loaded = False
        self._tokenizer: object | None = None
        self._weights: dict[str, object] = {}
        self._device: object | None = None

    @property
    def name(self) -> str:
        return f"torch:{self._model_id}"

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_path = hf_hub_download(self._model_id, "tokenizer.json")
        wt_path = hf_hub_download(self._model_id, "pytorch_model.bin")
        tok = Tokenizer.from_file(tok_path)
        tok.enable_truncation(max_length=256)
        tok.enable_padding(length=None)
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        sd = torch.load(wt_path, map_location=device, weights_only=True)
        self._tokenizer = tok
        self._weights = sd
        self._device = device
        self._loaded = True

    def _forward_bert(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure_loaded()
        tok = self._tokenizer
        sd = self._weights
        dev = self._device
        assert tok is not None and dev is not None

        out_vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), 32):
                batch = [t[:2000] or " " for t in texts[start : start + 32]]
                encs = tok.encode_batch(batch)  # type: ignore[attr-defined]
                ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=dev)
                mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.float32, device=dev)
                pos = torch.arange(ids.shape[1], device=dev).unsqueeze(0)
                tt = torch.zeros_like(ids)

                x = (
                    F.embedding(ids, sd["embeddings.word_embeddings.weight"])
                    + F.embedding(pos, sd["embeddings.position_embeddings.weight"])
                    + F.embedding(tt, sd["embeddings.token_type_embeddings.weight"])
                )
                x = F.layer_norm(
                    x,
                    (self._dim,),
                    sd["embeddings.LayerNorm.weight"],
                    sd["embeddings.LayerNorm.bias"],
                    1e-12,
                )
                attn_bias = (1.0 - mask[:, None, None, :]) * -1e4
                n_heads = 6
                hd = self._dim // n_heads
                bsz, seqlen, _ = x.shape

                for layer_idx in range(12):
                    p = f"encoder.layer.{layer_idx}"
                    q = F.linear(x, sd[f"{p}.attention.self.query.weight"], sd[f"{p}.attention.self.query.bias"])
                    k = F.linear(x, sd[f"{p}.attention.self.key.weight"], sd[f"{p}.attention.self.key.bias"])
                    v = F.linear(x, sd[f"{p}.attention.self.value.weight"], sd[f"{p}.attention.self.value.bias"])
                    q = q.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
                    k = k.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
                    v = v.view(bsz, seqlen, n_heads, hd).transpose(1, 2)
                    att = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
                    att = att.transpose(1, 2).contiguous().view(bsz, seqlen, self._dim)
                    att = F.linear(att, sd[f"{p}.attention.output.dense.weight"], sd[f"{p}.attention.output.dense.bias"])
                    x = F.layer_norm(
                        x + att,
                        (self._dim,),
                        sd[f"{p}.attention.output.LayerNorm.weight"],
                        sd[f"{p}.attention.output.LayerNorm.bias"],
                        1e-12,
                    )
                    ff = F.gelu(F.linear(x, sd[f"{p}.intermediate.dense.weight"], sd[f"{p}.intermediate.dense.bias"]))
                    ff = F.linear(ff, sd[f"{p}.output.dense.weight"], sd[f"{p}.output.dense.bias"])
                    x = F.layer_norm(
                        x + ff,
                        (self._dim,),
                        sd[f"{p}.output.LayerNorm.weight"],
                        sd[f"{p}.output.LayerNorm.bias"],
                        1e-12,
                    )

                cls = F.normalize(x[:, 0, :], p=2, dim=-1)
                out_vecs.append(cls.cpu().numpy().astype(np.float32))
        return np.vstack(out_vecs) if out_vecs else np.zeros((0, self._dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._forward_bert(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._forward_bert([f"Represent this sentence for searching relevant passages: {query}"])[0]


def select_embedding_provider(force_local: bool = False) -> EmbeddingProvider:
    """Auto-select best configured embedding backend; defaults to fast offline embedder."""
    env_mode = os.environ.get("PKG_ATLAS_EMBEDDER", "").strip().lower()
    if force_local or env_mode == "local":
        return LocalSemanticHashEmbedder(dim=384)
    if env_mode == "torch":
        return LocalTorchNeuralEmbedder()
    if key := os.environ.get("VOYAGE_API_KEY", "").strip():
        return VoyageEmbeddingProvider(key)
    if key := os.environ.get("OPENAI_API_KEY", "").strip():
        return OpenAIEmbeddingProvider(key)
    if key := os.environ.get("GEMINI_API_KEY", "").strip():
        return GeminiEmbeddingProvider(key)
    return LocalSemanticHashEmbedder(dim=384)


def pack_vector(vec: np.ndarray) -> bytes:
    """Serialize an L2-normalized embedding as compact float16 bytes."""
    return np.asarray(vec, dtype=np.float16).tobytes()


def unpack_vector(blob: bytes, dim: int) -> np.ndarray:
    """Deserialize compact float16 bytes back into a float32 vector."""
    arr = np.frombuffer(blob, dtype=np.float16)
    if arr.size != dim:
        return np.zeros(dim, dtype=np.float32)
    return arr.astype(np.float32)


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
    """Fast local cross-signal reranker rewarding exact phrase, symbol-def, and tight term proximity."""
    q_low = query.strip().lower()
    q_tokens = list(dict.fromkeys(split_code_tokens(query)))
    if not q_tokens:
        return base_score

    hay_title = f"{rel_path} {title}".lower()
    hay_text = text[:3000].lower()

    # Exact phrase match boost
    phrase_boost = 0.0
    if len(q_low) >= 4:
        if q_low in hay_title:
            phrase_boost += 0.35
        elif q_low in hay_text:
            phrase_boost += 0.20

    # Coverage ratio of split tokens (including title/path boost)
    title_hits = sum(1 for t in q_tokens if t in hay_title)
    text_hits = sum(1 for t in q_tokens if t in hay_text)
    coverage = (text_hits / len(q_tokens)) * 0.25 + (title_hits / len(q_tokens)) * 0.25

    # Tight proximity bonus when >=2 query terms occur within 160 chars of each other
    prox_boost = 0.0
    if len(q_tokens) >= 2:
        positions = [hay_text.find(t) for t in q_tokens]
        found = sorted(p for p in positions if p >= 0)
        if len(found) >= 2:
            span = found[-1] - found[0]
            if span <= 160:
                prox_boost = 0.20 * (1.0 - span / 200.0)

    # Definition bonus (functions/classes rank above incidental mentions)
    def_boost = 0.08 if any(
        marker in hay_text[:240]
        for marker in ("def ", "class ", "fn ", "func ", "struct ", "interface ", "export ")
    ) else 0.0

    return round(base_score * (1.0 + phrase_boost + coverage + prox_boost + def_boost), 4)
