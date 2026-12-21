"""Real-time CLI transcript & sandbox telemetry stream tailer (sub-80ms latency).

Watches active agent turn directories and CLI transcript journals (Claude
``~/.claude/projects/.../*.jsonl``, Gemini ``~/.gemini/tmp/.../chats/*.json``,
Sagent ``session.jsonl``) plus sandbox ``telemetry.jsonl`` files, filtering out
low-signal shell noise and emitting structured ``agent_thought``, ``agent_tool``,
and ``telemetry_tick`` events to ``TUIStore``.
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


_NOISE_CMD_RE = re.compile(
    r"^\s*(?:ls(?:\s+\S+)*|pwd|whoami|which\s+\S+|true|echo\s+.*|.+\s+(?:--help|-h)|cat\s+/dev/null)\s*$",
    re.IGNORECASE,
)

_STEP_RE = re.compile(r"\bstep[=:\s]+(\d[\d,]*)\s*/\s*(\d[\d,]*)", re.IGNORECASE)
_LOSS_RE = re.compile(r"\b(val_loss|loss|ppl|bpb)[=:\s]+([0-9]+\.[0-9]+)", re.IGNORECASE)
_TOK_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)?k?\s*tok/s|[0-9]+\.[0-9]+x)", re.IGNORECASE)
_GNORM_RE = re.compile(r"\bgnorm[=:\s]+([0-9]+\.[0-9]+)", re.IGNORECASE)
_DROOP_RE = re.compile(r"\bdroop[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*mV", re.IGNORECASE)
_SLACK_RE = re.compile(r"\bslack[=:\s]+([+-]?[0-9]+(?:\.[0-9]+)?)\s*ps", re.IGNORECASE)
_IC50_RE = re.compile(r"\bIC50[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*nM", re.IGNORECASE)
_HERG_RE = re.compile(r"\bhERG[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*uM", re.IGNORECASE)
_SHARPE_RE = re.compile(r"\b(?:OOS\s+)?Sharpe[=:\s]+([+-]?[0-9]+\.[0-9]+)", re.IGNORECASE)


def is_noise_command(cmd: str) -> bool:
    """Return True for boilerplate discovery commands that clutter the live trace."""
    s = cmd.strip()
    if not s:
        return True
    if _NOISE_CMD_RE.match(s):
        return True
    if "--json-schema" in s or "required_json_schema" in s:
        return True
    return False


def compute_edit_diff_stats(old_text: str, new_text: str, path_label: str = "") -> Tuple[str, str]:
    """Return ``('(+added/-removed)', unified_diff_text)`` for a file edit."""
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path_label or 'file'}",
            tofile=f"b/{path_label or 'file'}",
            lineterm="",
            n=2,
        )
    )
    added = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
    if added == 0 and removed == 0 and new_lines:
        added = len(new_lines)
    return f"(+{added}/-{removed})", "\n".join(diff[:80])


def parse_telemetry_line(
    line: str,
    *,
    default_exp: str = "exp-live",
    front_idx: int = 1,
    base_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Parse either a JSON telemetry/visual line or plain-text metric output into ``telemetry_tick``."""
    s = line.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and any(
                k in obj
                for k in (
                    "primary", "loss", "val_loss", "step", "matrix_2d",
                    "sharpe", "ic50", "droop", "visual_path", "image_path",
                    "figure_path", "plot_path", "svg_path", "svg",
                    "text_panels", "view",
                )
            ):
                ev: Dict[str, Any] = {"type": "telemetry_tick", "front_idx": int(obj.get("front_idx") or front_idx)}
                ev.update(obj)
                if base_dir is not None:
                    for key in ("visual_path", "image_path", "figure_path", "plot_path", "svg_path"):
                        raw_p = str(ev.get(key) or "").strip()
                        if raw_p and not Path(raw_p).is_absolute():
                            cand = (base_dir / raw_p).resolve()
                            if cand.is_file():
                                ev[key] = str(cand)
                if "primary" not in ev:
                    for key in ("val_loss", "loss", "droop", "ic50", "sharpe"):
                        if key in obj:
                            ev["primary"] = float(obj[key])
                            break
                return ev
        except ValueError:
            pass

    step_m = _STEP_RE.search(s)
    step = int(step_m.group(1).replace(",", "")) if step_m else 0
    total = int(step_m.group(2).replace(",", "")) if step_m else 100

    loss_m = _LOSS_RE.search(s)
    if loss_m:
        val = float(loss_m.group(2))
        tok_m = _TOK_RE.search(s)
        gn_m = _GNORM_RE.search(s)
        parts = [f"{loss_m.group(1).lower()} {val:.3f}"]
        if tok_m:
            parts.append(tok_m.group(1))
        if gn_m:
            parts.append(f"gnorm {gn_m.group(1)}")
        if step_m:
            parts.append(f"step {step:,}/{total:,}")
        return {
            "type": "telemetry_tick",
            "exp_id": default_exp,
            "name": default_exp,
            "front_idx": front_idx,
            "step": step or 1,
            "total_steps": total,
            "primary": val,
            "primary_fmt": f"{val:.3f}",
            "secondary_fmt": tok_m.group(1) if tok_m else "",
            "telemetry_line": " · ".join(parts),
        }

    droop_m = _DROOP_RE.search(s)
    if droop_m:
        val = float(droop_m.group(1))
        sl_m = _SLACK_RE.search(s)
        return {
            "type": "telemetry_tick",
            "exp_id": default_exp,
            "name": default_exp,
            "front_idx": front_idx,
            "primary_name": "IR-DROP",
            "secondary_name": "SLACK",
            "step": step or 50,
            "total_steps": total,
            "primary": val,
            "primary_fmt": f"{val:.1f}mV",
            "secondary_fmt": f"{sl_m.group(1)}ps" if sl_m else "",
            "telemetry_line": s[:96],
        }

    ic50_m = _IC50_RE.search(s)
    if ic50_m:
        val = float(ic50_m.group(1))
        hg_m = _HERG_RE.search(s)
        return {
            "type": "telemetry_tick",
            "exp_id": default_exp,
            "name": default_exp,
            "front_idx": front_idx,
            "primary_name": "IC50",
            "secondary_name": "hERG",
            "step": step or 50,
            "total_steps": total,
            "primary": val,
            "primary_fmt": f"{val:.1f}nM",
            "secondary_fmt": f"{hg_m.group(1)}uM" if hg_m else "",
            "telemetry_line": s[:96],
        }

    sh_m = _SHARPE_RE.search(s)
    if sh_m:
        val = float(sh_m.group(1))
        return {
            "type": "telemetry_tick",
            "exp_id": default_exp,
            "name": default_exp,
            "front_idx": front_idx,
            "primary_name": "SHARPE",
            "step": step or 50,
            "total_steps": total,
            "primary": val,
            "primary_fmt": f"{val:.2f}",
            "telemetry_line": s[:96],
        }
    return None


def classify_tool_call(name: str, args: MappingLike) -> Optional[Dict[str, Any]]:
    """Map a raw CLI tool invocation into a high-signal ``code.html`` trace row."""
    lname = name.lower()
    d = dict(args) if isinstance(args, dict) else {}

    # 1. File Edit / Write
    if any(k in lname for k in ("edit", "write", "replace", "patch", "create_file")):
        raw_path = str(d.get("file_path") or d.get("path") or d.get("target_file") or "artifact.py")
        short_path = _short_path(raw_path)
        old_s = str(d.get("old_string") or d.get("old_str") or d.get("target") or "")
        new_s = str(d.get("new_string") or d.get("new_str") or d.get("content") or d.get("replacement") or "")
        badge, diff_txt = compute_edit_diff_stats(old_s, new_s, short_path)
        return {
            "kind": "edit",
            "text": short_path,
            "badge": badge,
            "badge_color": "mint",
            "file_path": short_path,
            "diff_text": diff_txt,
        }

    # 2. Bash / Shell execution
    if any(k in lname for k in ("bash", "shell", "command", "exec", "terminal")):
        cmd = str(d.get("command") or d.get("cmd") or "").strip()
        first_line = cmd.splitlines()[0].strip() if cmd else ""
        if is_noise_command(first_line):
            return None
        return {
            "kind": "bash",
            "text": first_line[:88],
            "badge": "running",
            "badge_color": "sky",
        }

    # 3. Search / Literature / Graph / Read
    if any(k in lname for k in ("papersearch", "paper_search")):
        q = str(d.get("query") or d.get("q") or "").strip()
        return {"kind": "tool", "text": f"paper_search {q[:74]}", "badge": "wesearch", "badge_color": "lilac"}
    if any(k in lname for k in ("paperfetch", "paper_fetch", "paperdetails", "paper_details")):
        pid = str(d.get("paper_id") or d.get("id") or d.get("url") or "").strip()
        return {"kind": "tool", "text": f"read_paper {pid[:72]}", "badge": "primary text", "badge_color": "lilac"}
    if any(k in lname for k in ("websearch", "web_search", "google_web_search")):
        q = str(d.get("query") or d.get("q") or "").strip()
        return {"kind": "tool", "text": f"web_search {q[:74]}", "badge": "external", "badge_color": "sky"}
    if any(k in lname for k in ("webfetch", "web_fetch")):
        url = str(d.get("url") or "").strip()
        return {"kind": "tool", "text": f"web_fetch {url[:74]}", "badge": "fetch", "badge_color": "sky"}
    if any(k in lname for k in ("read", "view_file")):
        p = _short_path(str(d.get("file_path") or d.get("path") or ""))
        if not p:
            return None
        return {"kind": "tool", "text": f"read_file {p}", "badge": "", "badge_color": "muted"}
    if "remote" in lname:
        cmd = str(d.get("command") or d.get("host") or d.get("action") or "").strip()
        return {"kind": "bash", "text": f"remote {cmd[:80]}".strip(), "badge": "remote", "badge_color": "sky"}
    if any(k in lname for k in ("agentspawn", "agentsend", "agentsession")):
        target = str(d.get("name") or d.get("agent_id") or d.get("prompt") or "").strip()
        return {"kind": "tool", "text": f"{name} {target[:64]}".strip(), "badge": "team", "badge_color": "lilac"}
    if "grep" in lname or "search" in lname:
        pat = str(d.get("pattern") or d.get("query") or "").strip()
        if not pat:
            return None
        return {"kind": "tool", "text": f"grep {pat[:74]}", "badge": "", "badge_color": "muted"}

    summary = " ".join(f"{k}={v}" for k, v in list(d.items())[:2])[:64]
    return {"kind": "tool", "text": f"{name} {summary}".strip(), "badge": "", "badge_color": "muted"}


MappingLike = Any


def _short_path(raw: str) -> str:
    if not raw:
        return ""
    parts = Path(raw).parts
    if len(parts) <= 3:
        return "/".join(parts)
    return "/".join(parts[-3:])


class SessionStreamTailer:
    """70ms background tailer streaming live CLI actions & telemetry into ``on_event``."""

    def __init__(
        self,
        *,
        cwd: Path,
        cli: str,
        adapter: Any,
        role: str,
        on_event: Callable[[Dict[str, Any]], None],
        front: str = "",
        front_idx: int = 1,
        session_path_hint: Optional[Path] = None,
        poll_interval: float = 0.07,
    ) -> None:
        self.cwd = cwd.resolve()
        self.cli = cli
        self.adapter = adapter
        self.role = role
        self.on_event = on_event
        self.front = front
        self.front_idx = front_idx
        self.session_path_hint = session_path_hint
        self.poll_interval = poll_interval

        self._started_wall = time.time()
        self._started_mono = time.monotonic()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._session_file: Optional[Path] = None
        self._file_offset: int = 0
        self._last_mtime_ns: int = 0
        self._last_size: int = 0
        self._last_scan_mono: float = 0.0
        self._telemetry_offsets: Dict[Path, int] = {}
        self._seen_items: Set[str] = set()
        self._discovered: Optional[List[Path]] = None
        self._discover_mono: float = 0.0

    def start(self) -> None:
        self._emit(
            {
                "type": "agent_start",
                "role": self.role,
                "front": self.front,
                "cwd": str(self.cwd),
            }
        )
        self._thread = threading.Thread(target=self._loop, name=f"infera-tail-{self.role}", daemon=True)
        self._thread.start()

    def stop(self, *, cost_usd: float = 0.0, seconds: Optional[float] = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        try:
            self._poll_once()
        except Exception:
            pass
        elapsed = seconds if seconds is not None else (time.monotonic() - self._started_mono)
        self._emit(
            {
                "type": "agent_end",
                "role": self.role,
                "front": self.front,
                "cwd": str(self.cwd),
                "cost_usd": cost_usd,
                "seconds": elapsed,
            }
        )

    def _emit(self, ev: Dict[str, Any]) -> None:
        try:
            self.on_event(ev)
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_interval):
            try:
                self._poll_once()
            except Exception:
                pass

    def _poll_once(self) -> None:
        self._poll_telemetry_files()
        self._poll_transcript()

    def _discover_metric_files(self) -> List[Path]:
        """Find everything in the workspace that could be carrying metrics.

        Besides an explicit ``telemetry.jsonl``, this picks up the unbuffered
        ``_stdout.log`` that ``Sandbox.launch`` writes for every experiment. That
        is what makes a training script which merely ``print()``s its steps show
        up as a live curve: no instrumentation, no agreed schema, just stdout.

        Directory discovery is throttled to 1 Hz; the tail offsets below are read
        every poll, so new lines still land within the poll interval.
        """
        now = time.monotonic()
        if self._discovered is not None and now - self._discover_mono < 1.0:
            return self._discovered
        self._discover_mono = now

        found: List[Path] = []
        direct = self.cwd / "telemetry.jsonl"
        if direct.is_file():
            found.append(direct)
        try:
            for p in self.cwd.glob("*.jsonl"):
                if p != direct and ("telemetry" in p.name.lower() or "visual" in p.name.lower()):
                    found.append(p)
            # Sandbox run directories: <cwd>/**/<run>/_stdout.log
            for pattern in ("*/_stdout.log", "*/*/_stdout.log",
                            "*/telemetry.jsonl", "*/visuals.jsonl", "*/out/metrics.jsonl"):
                for p in self.cwd.glob(pattern):
                    if p.is_file() and p not in found:
                        found.append(p)
                        if len(found) >= 24:
                            break
        except OSError:
            pass
        self._discovered = found
        return found

    def _poll_telemetry_files(self) -> None:
        for path in self._discover_metric_files():
            prev = self._telemetry_offsets.get(path, 0)
            try:
                size = path.stat().st_size
                if size < prev:          # truncated / restarted
                    prev = 0
                elif size == prev:
                    continue
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(prev)
                    chunk = fh.read()
                    self._telemetry_offsets[path] = fh.tell()
            except OSError:
                continue
            # A sandbox run directory names the experiment, so two concurrent
            # experiments become two curves instead of one jittering line.
            if path.name == "_stdout.log":
                exp = f"exp-{path.parent.name}"[:24]
            else:
                exp = f"exp-{self.cwd.name[-6:]}"
            for ln in chunk.splitlines():
                tick = parse_telemetry_line(
                    ln, default_exp=exp, front_idx=self.front_idx, base_dir=path.parent
                )
                if tick is not None:
                    tick.setdefault("name", exp)
                    self._emit(tick)

    def _locate_transcript(self) -> Optional[Path]:
        if self._session_file is not None and self._session_file.is_file():
            return self._session_file
        if self.session_path_hint is not None and self.session_path_hint.is_file():
            self._session_file = self.session_path_hint
            return self._session_file

        if self.cli == "claude":
            slug = re.sub(r"[^a-zA-Z0-9]", "-", str(self.cwd))
            proj_dir = Path.home() / ".claude" / "projects" / slug
            if proj_dir.is_dir():
                recent = sorted(
                    (p for p in proj_dir.glob("*.jsonl") if p.stat().st_mtime >= self._started_wall - 2.0),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if recent:
                    self._session_file = recent[0]
                    return self._session_file
            return None

        if self.cli == "gemini":
            g_tmp = Path.home() / ".gemini" / "tmp"
            if g_tmp.is_dir():
                best_g: Optional[Tuple[float, Path]] = None
                for p in g_tmp.glob("*/chats/session-*.json"):
                    try:
                        mtime = p.stat().st_mtime
                    except OSError:
                        continue
                    if mtime >= self._started_wall - 2.0 and (best_g is None or mtime > best_g[0]):
                        best_g = (mtime, p)
                if best_g is not None:
                    self._session_file = best_g[1]
                    return self._session_file
            return None

        # Throttle broad adapter fallback scans to <=2 Hz so idle ticks cost <0.1ms
        now = time.monotonic()
        if now - self._last_scan_mono < 0.5:
            return None
        self._last_scan_mono = now

        if self.adapter is not None and hasattr(self.adapter, "session_dirs"):
            best: Optional[Tuple[float, Path]] = None
            for root in self.adapter.session_dirs():
                rp = Path(root)
                if not rp.is_dir():
                    continue
                try:
                    for p in rp.rglob("*"):
                        if not p.is_file():
                            continue
                        if hasattr(self.adapter, "matches_session_file") and not self.adapter.matches_session_file(p):
                            continue
                        mtime = p.stat().st_mtime
                        if mtime >= self._started_wall - 1.5:
                            if best is None or mtime > best[0]:
                                best = (mtime, p)
                except OSError:
                    continue
            if best is not None:
                self._session_file = best[1]
                return self._session_file
        return None

    def _poll_transcript(self) -> None:
        path = self._locate_transcript()
        if path is None:
            return
        whole = bool(getattr(self.adapter, "whole_file", False)) or path.suffix == ".json"
        if whole:
            self._parse_whole_json_session(path)
        else:
            self._parse_jsonl_increment(path)

    def _parse_jsonl_increment(self, path: Path) -> None:
        try:
            st = path.stat()
            if st.st_size <= self._file_offset and st.st_mtime_ns == self._last_mtime_ns:
                return
            self._last_mtime_ns = st.st_mtime_ns
            self._last_size = st.st_size
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self._file_offset)
                chunk = fh.read()
                self._file_offset = fh.tell()
        except OSError:
            return
        if not chunk:
            return
        for line in chunk.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict):
                self._extract_from_json_event(obj)

    def _parse_whole_json_session(self, path: Path) -> None:
        try:
            st = path.stat()
            if st.st_mtime_ns == self._last_mtime_ns and st.st_size == self._last_size:
                return
            self._last_mtime_ns = st.st_mtime_ns
            self._last_size = st.st_size
            raw = path.read_text(encoding="utf-8", errors="replace")
            obj = json.loads(raw)
        except (OSError, ValueError):
            return
        if not isinstance(obj, dict):
            return
        for idx, msg in enumerate(obj.get("messages") or ()):
            if not isinstance(msg, dict):
                continue
            for t_i, th in enumerate(msg.get("thoughts") or ()):
                if isinstance(th, dict):
                    key = f"th-{idx}-{t_i}"
                    if key not in self._seen_items:
                        self._seen_items.add(key)
                        subj = str(th.get("subject") or th.get("description") or "").strip()
                        if subj:
                            self._emit({"type": "agent_thought", "cwd": str(self.cwd), "subject": subj})
            for c_i, tc in enumerate(msg.get("toolCalls") or ()):
                if not isinstance(tc, dict):
                    continue
                key = f"tc-{idx}-{c_i}-{tc.get('status', '')}"
                if key in self._seen_items:
                    continue
                self._seen_items.add(key)
                tname = str(tc.get("name") or "")
                targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                classified = classify_tool_call(tname, targs)
                if classified:
                    res_txt = json.dumps(tc.get("result") or "")
                    self._enrich_with_result(classified, res_txt)
                    self._emit({"type": "agent_tool", "cwd": str(self.cwd), **classified})

    def _extract_from_json_event(self, obj: Dict[str, Any]) -> None:
        # Handle Claude JSONL assistant/user content blocks & Sagent IR records
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                itype = str(item.get("type") or "")
                if itype == "thinking":
                    txt = str(item.get("thinking") or "").strip()
                    first = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
                    if first:
                        self._emit({"type": "agent_thought", "cwd": str(self.cwd), "subject": first[:72]})
                elif itype == "tool_use":
                    tid = str(item.get("id") or f"{item.get('name')}-{len(self._seen_items)}")
                    if tid in self._seen_items:
                        continue
                    self._seen_items.add(tid)
                    tname = str(item.get("name") or "")
                    tinput = item.get("input") if isinstance(item.get("input"), dict) else {}
                    classified = classify_tool_call(tname, tinput)
                    if classified:
                        self._emit({"type": "agent_tool", "cwd": str(self.cwd), **classified})
                elif itype == "tool_result":
                    out = str(item.get("content") or "")
                    for ln in out.splitlines()[-12:]:
                        tick = parse_telemetry_line(
                            ln,
                            default_exp=f"exp-{self.cwd.name[-6:]}",
                            front_idx=self.front_idx,
                        )
                        if tick is not None:
                            self._emit(tick)
        # Sagent normalized IR records (`Thinking`, `ToolCall`, `ToolMessage`, `TokenUsage`)
        py_obj = str(obj.get("py/object") or "")
        if py_obj == "Thinking":
            subj = str(obj.get("summary") or "").strip()
            if not subj:
                txt = str(obj.get("content") or "").strip()
                subj = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
            if subj:
                self._emit({"type": "agent_thought", "cwd": str(self.cwd), "subject": subj[:72]})
        elif py_obj == "ToolMessage":
            chunks: List[str] = []
            for key in ("shown",):
                if obj.get(key):
                    chunks.append(str(obj[key]))
            for key in ("stdout", "stderr"):
                seq = obj.get(key)
                if isinstance(seq, list):
                    chunks.extend(str(x) for x in seq if isinstance(x, str))
            for chunk in chunks:
                for ln in chunk.splitlines()[-12:]:
                    tick = parse_telemetry_line(
                        ln,
                        default_exp=f"exp-{self.cwd.name[-6:]}",
                        front_idx=self.front_idx,
                    )
                    if tick is not None:
                        self._emit(tick)
        elif (py_obj == "ToolCall" or (obj.get("name") and isinstance(obj.get("arguments"), dict))):
            cid = str(obj.get("call_id") or "")
            if cid and cid in self._seen_items:
                return
            if cid:
                self._seen_items.add(cid)
            classified = classify_tool_call(str(obj["name"]), obj.get("arguments") or {})
            if classified:
                self._emit({"type": "agent_tool", "cwd": str(self.cwd), **classified})

    def _enrich_with_result(self, classified: Dict[str, Any], result_text: str) -> None:
        if not result_text:
            return
        if classified.get("kind") == "bash":
            if "exit 0" in result_text.lower() or '"exit_code": 0' in result_text.lower():
                classified["badge"] = "exit 0"
                classified["badge_color"] = "mint"
            elif "error" in result_text.lower() or "failed" in result_text.lower():
                classified["badge"] = "failed"
                classified["badge_color"] = "rose"
        for ln in result_text.splitlines()[-10:]:
            tick = parse_telemetry_line(
                ln,
                default_exp=f"exp-{self.cwd.name[-6:]}",
                front_idx=self.front_idx,
            )
            if tick is not None:
                self._emit(tick)
