"""Append-only event transport between the engine and the TUI.

The TUI never polls the engine. Producers — agent tailers, the campaign loop,
and sandbox/GPU workers — publish structured events; the TUI drains them on a
20 Hz timer, so a metric printed by a training step reaches the screen in well
under a second.

Two sinks, both always on:

in-process queue
    How a TUI sharing the process with the engine actually receives events.
    No broker, no socket, no serialisation round-trip.
append-only JSONL spool
    A durable log beside the run. It survives a restart, so a TUI reopened
    mid-campaign replays what it missed, and it is readable by anything that
    shares the directory — which is how a sandbox or a GPU worker writing to a
    mounted volume streams into a TUI on a laptop.

``INFERA_BUS_URL=file://<path>`` moves the spool; otherwise it lands in the
workdir. There is deliberately no message broker here: a single-writer append
log plus an in-process queue already delivers sub-200ms, and a broker would add
an operational dependency to buy nothing.

    bus = EventBus.from_env(workdir)
    bus.publish({"type": "telemetry_tick", "step": 120, "primary": 2.31})
    for event in bus.drain():       # non-blocking, newest batch
        store.ingest_event(event)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = ["EventBus", "pump_into"]


class EventBus:
    """Fan-in queue for live engine events, backed by an append-only log."""

    def __init__(self, spool: Optional[Path] = None) -> None:
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=20_000)
        self._lock = threading.Lock()
        self._spool: Optional[Path] = spool
        self._spool_fh = None
        self._dropped = 0
        if self._spool is not None:
            try:
                self._spool.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                self._spool = None

    @classmethod
    def from_env(cls, workdir: str | os.PathLike[str] | None = None) -> "EventBus":
        """Build the bus, spooling under ``INFERA_BUS_URL`` or the workdir."""
        url = os.environ.get("INFERA_BUS_URL", "").strip()
        if url.startswith("file://"):
            return cls(Path(url[7:]))
        if workdir:
            return cls(Path(workdir) / ".infera-bus.jsonl")
        return cls(None)

    # -- producing ------------------------------------------------------

    def publish(self, event: Dict[str, Any]) -> None:
        """Hand one event to both sinks. Never raises, never blocks."""
        event.setdefault("ts", time.time())
        if self._spool is not None:
            self._append_spool(event)
        try:
            self._q.put_nowait(event)
        except queue.Full:
            self._dropped += 1

    def _append_spool(self, event: Dict[str, Any]) -> None:
        try:
            with self._lock:
                if self._spool_fh is None:
                    self._spool_fh = self._spool.open("a", encoding="utf-8")
                self._spool_fh.write(json.dumps(event, default=str) + "\n")
                self._spool_fh.flush()
        except OSError:
            # Losing the durable copy must not take the live stream down.
            self._spool = None

    # -- consuming ------------------------------------------------------

    def replay_spool(self, since: float = 0.0) -> List[Dict[str, Any]]:
        """Read back spooled events, so a restarted TUI re-enters mid-campaign."""
        if self._spool is None or not self._spool.is_file():
            return []
        out: List[Dict[str, Any]] = []
        try:
            with self._spool.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if float(event.get("ts") or 0.0) >= since:
                        out.append(event)
        except OSError:
            return out
        return out

    def tail_spool(self, offset: int = 0) -> Tuple[List[Dict[str, Any]], int]:
        """Read complete JSONL records appended to the spool after ``offset``."""
        if self._spool is None or not self._spool.is_file():
            return [], 0
        out: List[Dict[str, Any]] = []
        try:
            size = self._spool.stat().st_size
            pos = 0 if size < offset else max(0, offset)
            with self._spool.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
        except OSError:
            return out, offset
        if not chunk:
            return out, pos
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return out, pos
        consumed = chunk[: last_nl + 1]
        for raw in consumed.decode("utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                out.append(event)
        return out, pos + last_nl + 1

    def drain(self, limit: int = 2000) -> Iterator[Dict[str, Any]]:
        """Yield every event queued so far, without blocking."""
        for _ in range(limit):
            try:
                yield self._q.get_nowait()
            except queue.Empty:
                return

    @property
    def dropped(self) -> int:
        """Events discarded because the consumer fell behind."""
        return self._dropped

    def close(self) -> None:
        with self._lock:
            if self._spool_fh is not None:
                try:
                    self._spool_fh.close()
                except OSError:
                    pass
                self._spool_fh = None


def pump_into(bus: EventBus, sink: Callable[[Dict[str, Any]], None], limit: int = 2000) -> int:
    """Drain ``bus`` into ``sink``; returns how many events were delivered."""
    count = 0
    for event in bus.drain(limit=limit):
        try:
            sink(event)
        except Exception:
            continue
        count += 1
    return count
