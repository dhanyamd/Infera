"""Provider-agnostic LLM client for ``pkg-atlas`` (OpenIE extraction & Oracle synthesis).

Auto-selects the highest-quality configured provider with zero hardcoded vendor lock-in:
1. Explicit CLI command override (``PKG_ATLAS_LLM_CMD`` or caller-specified env var)
2. ``OPENAI_API_KEY`` -> OpenAI Chat Completions (default ``gpt-4o-mini``)
3. ``ANTHROPIC_API_KEY`` -> Anthropic Messages API (default ``claude-haiku-4-5``)
4. ``GEMINI_API_KEY`` -> Google Gemini ``generateContent`` (default ``gemini-2.5-flash``)
5. ``OPENROUTER_API_KEY`` -> OpenRouter Chat Completions (default ``openai/gpt-4o-mini``)
"""

from __future__ import annotations

import os
import shlex
import subprocess
from typing import Sequence

import httpx2

_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"


def active_llm_provider(*, cmd_env: str = "PKG_ATLAS_LLM_CMD") -> str:
    """Return the name of the active LLM provider, or empty string if none is configured."""
    if os.environ.get(cmd_env, "").strip() or os.environ.get("PKG_ATLAS_LLM_CMD", "").strip():
        return "cli"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return f"openai:{os.environ.get('PKG_ATLAS_LLM_MODEL', 'gpt-4o-mini').strip()}"
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return f"anthropic:{os.environ.get('PKG_ATLAS_LLM_MODEL', 'claude-haiku-4-5').strip()}"
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return f"gemini:{os.environ.get('PKG_ATLAS_LLM_MODEL', 'gemini-2.5-flash').strip()}"
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        return f"openrouter:{os.environ.get('PKG_ATLAS_LLM_MODEL', 'openai/gpt-4o-mini').strip()}"
    return ""


def call_llm(
    prompt: str,
    *,
    system: str = "",
    json_mode: bool = False,
    command: Sequence[str] | None = None,
    cmd_env: str = "PKG_ATLAS_LLM_CMD",
    timeout: float = 35.0,
) -> tuple[str, str]:
    """Call the best configured LLM provider and return ``(text, error_message)``."""
    # 1. Explicit command passed directly or via env var
    cmd_tuple: tuple[str, ...] | None = tuple(command) if command else None
    if cmd_tuple is None:
        raw_cmd = os.environ.get(cmd_env, "").strip() or os.environ.get("PKG_ATLAS_LLM_CMD", "").strip()
        if raw_cmd:
            cmd_tuple = tuple(shlex.split(raw_cmd))
    if cmd_tuple:
        full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt
        try:
            proc = subprocess.run(
                list(cmd_tuple),
                input=full_prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=True,
            )
            return proc.stdout.strip(), ""
        except Exception as exc:
            return "", f"CLI LLM error: {type(exc).__name__}: {exc}"

    # 2. OpenAI API
    if key := os.environ.get("OPENAI_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_LLM_MODEL", "gpt-4o-mini").strip()
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        payload: dict[str, object] = {"model": model, "messages": msgs, "temperature": 0.0}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            with httpx2.Client(timeout=timeout) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                        "User-Agent": _USER_AGENT,
                    },
                    json=payload,
                )
                r.raise_for_status()
                choices = r.json().get("choices") or []
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip() if choices else ""
                return text, ""
        except Exception as exc:
            return "", f"OpenAI LLM error: {type(exc).__name__}: {exc}"

    # 3. Anthropic Messages API
    if key := os.environ.get("ANTHROPIC_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_LLM_MODEL", "claude-haiku-4-5").strip()
        payload = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        try:
            with httpx2.Client(timeout=timeout) as client:
                r = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                        "User-Agent": _USER_AGENT,
                    },
                    json=payload,
                )
                r.raise_for_status()
                blocks = r.json().get("content") or []
                text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict)).strip()
                return text, ""
        except Exception as exc:
            return "", f"Anthropic LLM error: {type(exc).__name__}: {exc}"

    # 4. Google Gemini API
    if key := os.environ.get("GEMINI_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_LLM_MODEL", "gemini-2.5-flash").strip()
        gen_cfg: dict[str, object] = {"temperature": 0.0}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"parts": [{"text": f"{system}\n\n{prompt}".strip() if system else prompt}]}],
            "generationConfig": gen_cfg,
        }
        try:
            with httpx2.Client(timeout=timeout) as client:
                r = client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                    headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
                    json=payload,
                )
                r.raise_for_status()
                cands = r.json().get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
                return text, ""
        except Exception as exc:
            return "", f"Gemini LLM error: {type(exc).__name__}: {exc}"

    # 5. OpenRouter API
    if key := os.environ.get("OPENROUTER_API_KEY", "").strip():
        model = os.environ.get("PKG_ATLAS_LLM_MODEL", "openai/gpt-4o-mini").strip()
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        payload = {"model": model, "messages": msgs, "temperature": 0.0}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            with httpx2.Client(timeout=timeout) as client:
                r = client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                        "User-Agent": _USER_AGENT,
                    },
                    json=payload,
                )
                r.raise_for_status()
                choices = r.json().get("choices") or []
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip() if choices else ""
                return text, ""
        except Exception as exc:
            return "", f"OpenRouter LLM error: {type(exc).__name__}: {exc}"

    return "", "No LLM provider configured (set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, or PKG_ATLAS_LLM_CMD)."
