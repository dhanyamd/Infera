"""Sagent CLI adapter.

Sessions live under ``$XDG_DATA_HOME/rekursiv-ai/sagent/projects/<cwd-slug>/<id>/session.jsonl``
(using :func:`trackinizer.lib.userdirs.data_dir` when ``$XDG_DATA_HOME`` is
unset), append-only JSONL written directly in the shared session IR via
:func:`trackinizer.sagent.scripts.convert_session.sagent.normalize`.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import re

from trackinizer.lib.userdirs import data_dir
from trackinizer.runs.adapters.custom_types import Subagent
from trackinizer.sagent.scripts.convert_session import sagent
from trackinizer.sagent.scripts.convert_session.tail import Tail


if TYPE_CHECKING:
    from collections.abc import Iterable

    from trackinizer.types.streams import TraxRecord


def cwd_slug(cwd: Path, *, max_len: int = 200) -> str:
    """Return the per-directory slug sagent uses under ``projects/``."""
    path = str(cwd.resolve())
    slug = re.sub(
        r"[^a-zA-Z0-9/]",
        lambda m: f"-{m.group().encode('utf-8').hex()}-",
        path,
    ).replace("/", "_")
    if len(slug) <= max_len:
        return slug
    h = 0xCBF29CE484222325
    for byte in path.encode():
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{slug[:max_len]}-{h:x}"


class SagentAdapter:
    """Locates ``sagent`` CLI ``session.jsonl`` transcripts."""

    name: str = "sagent"
    cli_binary: str = "sagent"
    whole_file: bool = False
    parent_session_env: frozenset[str] = frozenset()
    session_switch_commands: frozenset[str] = frozenset({"clear", "resume"})

    @property
    def _projects_dir(self) -> Path:
        return data_dir() / "rekursiv-ai" / "sagent" / "projects"

    def session_dirs(self) -> Iterable[Path]:
        """Return the directories ``sagent`` writes session journals under."""
        return (self._projects_dir,)

    def matches_session_file(self, path: Path) -> bool:
        """Whether ``path`` is a ``sagent`` session journal (not legacy/log)."""
        return path.name == "session.jsonl"

    def session_scope(self) -> Path | None:
        """Return this working directory's project folder under ``projects/``."""
        return self._projects_dir / cwd_slug(Path.cwd())

    def session_path(self, cwd: Path, session_id: str) -> Path:
        """Return the journal path for ``session_id`` run in ``cwd``."""
        return self._projects_dir / cwd_slug(cwd) / session_id / "session.jsonl"

    def session_id_from_path(self, path: Path) -> str | None:
        """Extract the session directory id from ``.../<id>/session.jsonl``."""
        if path.name == "session.jsonl":
            return path.parent.name or None
        if path.suffix != ".jsonl":
            return None
        return path.stem or None

    def resumed_session(self, cli_args: tuple[str, ...]) -> str | None:
        """Return the resumed session id from ``sagent`` CLI arguments."""
        options = cli_args[: cli_args.index("--")] if "--" in cli_args else cli_args
        resumed: str | None = None
        consumed = False
        for arg, following in pairwise((*options, "-")):
            if consumed:
                consumed = False
            elif arg in {"--continue", "--continue-all"}:
                resumed = ""
            elif arg == "--resume":
                consumed = following[:1] != "-"
                resumed = following if consumed else ""
            elif arg.startswith("--resume="):
                resumed = arg.partition("=")[2]
        return resumed

    def subagent(self, path: Path) -> Subagent | None:
        """Return parent/child relation for spawned ``<id>/<uuid>/session.jsonl``."""
        if path.name != "session.jsonl":
            return None
        if not (path.parent.parent / "session.jsonl").is_file():
            return None
        child = path.parent.name
        parent = path.parent.parent.name
        if not child or not parent:
            return None
        return Subagent(child=child, parent=parent)

    def reader(self) -> Tail[TraxRecord]:
        """Return a fresh IR reader for one ``sagent`` session journal."""
        return Tail(sagent.normalize)
