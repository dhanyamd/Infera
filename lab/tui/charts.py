"""Sub-7ms Rust SVG (``resvg-py``) chart, 2D heatmap & epistemic DAG renderers.

Replaces ``matplotlib`` in all live TUI rendering paths so multi-curve telemetry
trajectories, 2D diagnostic matrices, and the Tab ``[2]`` Trackinizer Graph
Explorer DAG render off-thread in ~5-7ms per Retina frame without blocking the
Textual event loop.

Automatically uses terminal graphics protocols (Kitty / Ghostty / iTerm2 /
WezTerm / Sixel via ``textual-image``) on interactive TTYs and falls back cleanly
to ``rich-pixels`` half-block rendering in non-TTY / headless sessions.
"""

from __future__ import annotations

from html import escape
import io
import os
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image as PILImage
import resvg_py
from rich_pixels import Pixels
from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Static

from lab.tui.state import (
    GraphEdgeArrow,
    GraphNodeBox,
    LiveRunItem,
    Matrix2DState,
    TUIStore,
    VisualArtifactState,
)


_HEATMAP_STOPS: Tuple[str, ...] = (
    "#1C2230",
    "#232A3B",
    "#334155",
    "#475569",
    "#5B7696",
    "#7CA8D6",
    "#93C5FD",
    "#BAE6FD",
    "#E0F2FE",
    "#F5F6F8",
)

_RUN_HEX: Dict[str, str] = {
    "mint": "#A7F3D0",
    "sky": "#BAE6FD",
    "lilac": "#D8B4FE",
    "rose": "#FBCFE8",
    "amber": "#FDBA74",
    "silver": "#94A3B8",
}

_FONT_CACHE: Optional[List[str]] = None
_TTY_IMAGE_CLASS: Optional[type] = None
_TTY_PROBED: bool = False


def _resolve_mono_fonts() -> List[str]:
    """Locate a single fast monospace font so ``resvg-py`` skips system font scans."""
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE

    candidates: List[Path] = []
    home = Path.home()
    search_dirs = [
        home / "Library" / "Fonts",
        Path("/Library/Fonts"),
        home / ".local" / "share" / "fonts",
        Path("/usr/share/fonts"),
    ]
    for d in search_dirs:
        if d.is_dir():
            for pat in ("GeistMono-Regular.otf", "GeistMono-Regular.ttf", "*GeistMono*Regular*", "*GeistMono*.ttf", "*GeistMono*.otf", "*JetBrainsMono*Regular*"):
                hits = sorted(d.rglob(pat))
                if hits:
                    candidates.append(hits[0])
                    break
        if candidates:
            break

    fallbacks = [
        Path("/System/Library/Fonts/Monaco.ttf"),
        Path("/System/Library/Fonts/SFNSMono.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    for fb in fallbacks:
        if fb.is_file():
            candidates.append(fb)
            break

    # Geist Mono ships no Greek block, so sigma would rasterise as .notdef.
    # A second file lets resvg fall back per-glyph and keeps the UI's typeface
    # for everything it does cover.
    for greek in (Path("/System/Library/Fonts/Menlo.ttc"),
                  Path("/System/Library/Fonts/SFNSMono.ttf"),
                  Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")):
        if greek.is_file() and str(greek) not in [str(c) for c in candidates]:
            candidates.append(greek)
            break

    _FONT_CACHE = [str(c) for c in candidates]
    return _FONT_CACHE


def _probe_tty_image_widget() -> Optional[type]:
    """Use direct ``TGPImage`` (Kitty Graphics Protocol) in Ghostty/Kitty/WezTerm.

    Avoids ``AutoImage``'s blocking stdin capability probe, which emits escape
    bytes and can time out into blocky ``HalfcellImage`` fallback.
    """
    global _TTY_IMAGE_CLASS, _TTY_PROBED
    if _TTY_PROBED:
        return _TTY_IMAGE_CLASS
    _TTY_PROBED = True
    if os.environ.get("INFERA_TUI_FORCE_PIXELS") == "1":
        return None
    term_prog = os.environ.get("TERM_PROGRAM", "").lower()
    term = os.environ.get("TERM", "").lower()
    has_tgp = (
        bool(os.environ.get("KITTY_WINDOW_ID"))
        or bool(os.environ.get("GHOSTTY_RESOURCES_DIR"))
        or "kitty" in term
        or "ghostty" in term
        or term_prog in ("ghostty", "wezterm")
    )
    if not has_tgp:
        return None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    try:
        from textual_image.widget import TGPImage

        _TTY_IMAGE_CLASS = TGPImage
    except Exception:
        _TTY_IMAGE_CLASS = None
    return _TTY_IMAGE_CLASS


def render_svg_to_pil(svg: str, *, zoom: float = 1.5) -> PILImage.Image:
    """Rasterize an opaque ``#050607`` SVG string to an RGB ``PIL.Image`` in ~3-6ms via ``resvg-py``."""
    fonts = _resolve_mono_fonts()
    png_bytes = resvg_py.svg_to_bytes(
        svg,
        zoom=zoom,
        skip_system_fonts=bool(fonts),
        font_files=fonts if fonts else None,
        font_family="Geist Mono, Monaco, SF Mono, Menlo, monospace",
        background="#050607",
    )
    img = PILImage.open(io.BytesIO(png_bytes))
    return img.convert("RGB") if img.mode != "RGB" else img


def load_visual_to_pil(visual: VisualArtifactState, *, zoom: float = 1.5) -> Optional[PILImage.Image]:
    """Load any figure/diagram emitted by an experiment (`.png`, `.svg`, inline SVG, etc.)."""
    if visual.svg.strip():
        try:
            return render_svg_to_pil(visual.svg, zoom=zoom)
        except Exception:
            return None
    if not visual.path:
        return None
    p = Path(visual.path)
    if not p.is_file():
        return None
    if p.suffix.lower() == ".svg":
        try:
            return render_svg_to_pil(p.read_text(encoding="utf-8", errors="replace"), zoom=zoom)
        except Exception:
            return None
    try:
        img = PILImage.open(p)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = PILImage.new("RGBA", rgba.size, (5, 6, 7, 255))
            return PILImage.alpha_composite(bg, rgba).convert("RGB")
        return img.convert("RGB") if img.mode != "RGB" else img
    except Exception:
        return None


def _fmt_step_k(val: float) -> str:
    if val >= 1000:
        k = val / 1000.0
        return f"{k:.2f}k".rstrip("0").rstrip(".") + ("k" if not f"{k:.2f}".endswith("00") else "")
    return f"{int(round(val))}"


def _compact_k(val: float) -> str:
    if abs(val) >= 1000:
        k = val / 1000.0
        if abs(k - round(k)) < 0.05:
            return f"{int(round(k))}k"
        return f"{k:.2f}".rstrip("0").rstrip(".") + "k"
    return f"{int(round(val))}"


def _fmt_y_tick(val: float) -> str:
    span = abs(val)
    if span >= 100:
        return f"{val:.0f}"
    if span >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def build_trajectory_svg(store: TUIStore, width: int = 320, height: int = 128) -> str:
    """Build the ``code.html`` live multi-curve trajectory SVG (viewBox 0 0 320 128)."""
    with store.lock:
        runs = [
            LiveRunItem(
                exp_id=r.exp_id,
                front_idx=r.front_idx,
                front_tag=r.front_tag,
                name=r.name,
                dot_color=r.dot_color,
                step=r.step,
                total_steps=r.total_steps,
                state=r.state,
                primary_val=r.primary_val,
                primary_fmt=r.primary_fmt,
                secondary_fmt=r.secondary_fmt,
                is_baseline=r.is_baseline,
                dashed=r.dashed,
                series_x=list(r.series_x),
                series_y=list(r.series_y),
                band_half=r.band_half,
            )
            for r in store.runs
            if r.series_x and r.series_y
        ]
        y_min = store.plot_y_min
        y_max = store.plot_y_max

    if y_max <= y_min:
        y_max = y_min + 1.0

    x_left, x_right = 38.0, 304.0
    y_top, y_bot = 16.0, 98.0

    max_x = max(
        [float(r.total_steps) for r in runs if r.total_steps > 0]
        + [max(r.series_x) for r in runs if r.series_x]
        + [100.0]
    )

    def map_x(xv: float) -> float:
        frac = max(0.0, min(1.0, xv / max(1e-6, max_x)))
        return x_left + frac * (x_right - x_left)

    def map_y(yv: float) -> float:
        frac = max(0.0, min(1.0, (yv - y_min) / max(1e-6, y_max - y_min)))
        return y_bot - frac * (y_bot - y_top)

    y_mid = 0.5 * (y_min + y_max)
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="w-full flex-1 min-h-[140px]" font-family="Geist Mono, monospace">',
        '<line x1="34" y1="16" x2="308" y2="16" stroke="#22252E" stroke-width="1" stroke-dasharray="2 3"/>',
        '<line x1="34" y1="54" x2="308" y2="54" stroke="#22252E" stroke-width="1" stroke-dasharray="2 3"/>',
        '<line x1="34" y1="92" x2="308" y2="92" stroke="#22252E" stroke-width="1" stroke-dasharray="2 3"/>',
        '<line x1="34" y1="10" x2="34" y2="102" stroke="#52586A" stroke-width="1"/>',
        '<line x1="34" y1="102" x2="308" y2="102" stroke="#52586A" stroke-width="1"/>',
        f'<text x="29" y="19" text-anchor="end" fill="#94A3B8" font-size="8.5">{escape(_fmt_y_tick(y_max))}</text>',
        f'<text x="29" y="57" text-anchor="end" fill="#94A3B8" font-size="8.5">{escape(_fmt_y_tick(y_mid))}</text>',
        f'<text x="29" y="95" text-anchor="end" fill="#94A3B8" font-size="8.5">{escape(_fmt_y_tick(y_min))}</text>',
    ]

    # Vertical live cursor for the furthest active LIVE run
    live_runs = [r for r in runs if r.state == "LIVE" and r.series_x]
    if live_runs:
        lead_live = live_runs[0]
        cx = map_x(lead_live.series_x[-1])
        parts.append(
            f'<line x1="{cx:.1f}" y1="12" x2="{cx:.1f}" y2="102" stroke="#BAE6FD" '
            f'stroke-width="1" stroke-dasharray="2 2" opacity="0.55"/>'
        )
        cursor_txt = f"{_compact_k(lead_live.series_x[-1])} (live)"
        cw = len(cursor_txt) * 4.5
        parts.append(
            f'<rect x="{cx - cw / 2 - 1.6:.1f}" y="2.8" width="{cw + 3.2:.1f}" height="9.6" '
            f'fill="#050607" opacity="0.92"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="10" text-anchor="middle" fill="#BAE6FD" font-size="8">'
            f'{escape(cursor_txt)}</text>'
        )

    used_label_ys: List[float] = []

    def place_label_y(raw_y: float) -> float:
        y = max(16.0, min(100.0, raw_y))
        for prev in used_label_ys:
            if abs(y - prev) < 9.0:
                y = prev - 9.5 if prev > 28.0 else prev + 9.5
        y = max(15.0, min(101.0, y))
        used_label_ys.append(y)
        return y

    # Labels are drawn last, over a halo of the well's own background, so a
    # curve passing underneath cannot strike through the text. Collected here
    # and flushed after every polyline for exactly that reason.
    label_layer: List[str] = []

    def emit_label(tx: float, ty: float, anchor: str, fill: str, text: str,
                   *, weight: str = "600", size: float = 7.8) -> None:
        width = len(text) * size * 0.56
        if anchor == "end":
            rx = tx - width
        elif anchor == "middle":
            rx = tx - width / 2
        else:
            rx = tx
        label_layer.append(
            f'<rect x="{rx - 1.6:.1f}" y="{ty - size + 0.8:.1f}" '
            f'width="{width + 3.2:.1f}" height="{size + 1.6:.1f}" fill="#050607" opacity="0.92"/>'
        )
        label_layer.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" fill="{fill}" '
            f'font-size="{size}" font-weight="{weight}">{escape(text)}</text>'
        )

    # Render baselines first, then completed/live candidates on top
    ordered = sorted(runs, key=lambda r: (0 if r.is_baseline else 1, 0 if r.state == "DONE" else 1))
    base_idx = 0
    for r in ordered:
        pts = [(map_x(x), map_y(y)) for x, y in zip(r.series_x, r.series_y)]
        if len(pts) < 2:
            continue
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        if r.is_baseline:
            stroke = "#64748B" if base_idx % 2 == 1 else "#94A3B8"
            dash = "4 3" if base_idx % 2 == 1 else "3 2"
            lbl_fill = "#94A3B8" if base_idx % 2 == 1 else "#D0D4DD"
            base_idx += 1
            parts.append(
                f'<polyline fill="none" stroke="{stroke}" stroke-width="1.25" '
                f'stroke-dasharray="{dash}" points="{pts_str}"/>'
            )
            lx, ly = pts[-1]
            ly_txt = place_label_y(ly - 6.0)
            short_lbl = f"{r.name.replace(' Baseline', '')[:12]} {r.primary_fmt}"
            emit_label(min(302.0, lx), ly_txt, "end", lbl_fill, short_lbl, weight="400")
        else:
            stroke = _RUN_HEX.get(r.dot_color, "#BAE6FD")
            if r.band_half > 0:
                upper = [(map_x(x), map_y(y + r.band_half)) for x, y in zip(r.series_x, r.series_y)]
                lower = [(map_x(x), map_y(y - r.band_half)) for x, y in reversed(list(zip(r.series_x, r.series_y)))]
                poly_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in (upper + lower))
                parts.append(f'<polygon fill="{stroke}" opacity="0.10" points="{poly_str}"/>')
            sw = "1.9" if r.state == "DONE" else "1.55"
            parts.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="{sw}" points="{pts_str}"/>')
            lx, ly = pts[-1]
            parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.8" fill="{stroke}"/>')
            short_name = r.name.replace("-RMS", "").split()[0][:9]
            if r.state == "DONE":
                anchor, tx = "end", max(110.0, lx - 7.0)
                ly_txt = place_label_y(min(99.0, ly + 9.0))
            elif lx < 145.0:
                anchor, tx = "start", lx + 7.0
                ly_txt = place_label_y(ly - 9.0)
            else:
                anchor, tx = "end", max(106.0, lx - 7.0)
                ly_txt = place_label_y(ly - 9.0)
            emit_label(tx, ly_txt, anchor, stroke, f"{short_name} {r.primary_fmt}")

    parts.extend(label_layer)
    parts.append('<text x="38" y="117" fill="#94A3B8" font-size="8.5">0</text>')
    parts.append(
        f'<text x="171" y="117" text-anchor="middle" fill="#94A3B8" font-size="8.5">'
        f'{escape(_compact_k(max_x * 0.5))}</text>'
    )
    parts.append(
        f'<text x="304" y="117" text-anchor="end" fill="#94A3B8" font-size="8.5">'
        f'{escape(_compact_k(max_x))}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _value_to_heat_hex(val: float, vmin: float, vmax: float) -> str:
    span = max(1e-6, vmax - vmin)
    frac = max(0.0, min(1.0, (val - vmin) / span))
    idx = min(len(_HEATMAP_STOPS) - 1, int(round(frac * (len(_HEATMAP_STOPS) - 1))))
    return _HEATMAP_STOPS[idx]


def build_matrix_svg(matrix: Matrix2DState, width: int = 215, height: int = 128) -> str:
    """Build the ``code.html`` 5x5 2D diagnostic heatmap matrix SVG (viewBox 0 0 215 128)."""
    cols = (list(matrix.col_headers) + ["C1", "C2", "C3", "C4", "C5"])[:5]
    rows = (list(matrix.row_labels) + ["R1", "R2", "R3", "R4", "R5"])[:5]
    vals = matrix.values or [[0.5] * 5 for _ in range(5)]
    sums = list(matrix.row_summaries)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="w-full flex-1 min-h-[140px]" font-family="Geist Mono, monospace">',
    ]

    col_xs = (44, 72, 100, 128, 156)
    for cx, ch in zip(col_xs, cols):
        parts.append(
            f'<text x="{cx}" y="12" text-anchor="middle" fill="#A6AEBC" font-size="8">'
            f"{escape(str(ch)[:5])}</text>"
        )
    parts.append(
        f'<text x="194" y="12" text-anchor="middle" fill="#A6AEBC" font-size="8">'
        f"{escape(matrix.summary_header[:6])}</text>"
    )

    rect_xs = (31, 59, 87, 115, 143)
    row_ys = (18, 36, 54, 72, 90)
    for r_i, ry in enumerate(row_ys):
        if r_i >= len(rows):
            break
        rlbl = rows[r_i]
        rvals = vals[r_i] if r_i < len(vals) else [matrix.vmin] * 5
        parts.append(
            f'<text x="27" y="{ry + 11}" text-anchor="end" fill="#B8C0CE" font-size="8.2">'
            f"{escape(str(rlbl)[:6])}</text>"
        )
        for c_i, rx in enumerate(rect_xs):
            v = rvals[c_i] if c_i < len(rvals) else matrix.vmin
            fill = _value_to_heat_hex(v, matrix.vmin, matrix.vmax)
            parts.append(f'<rect x="{rx}" y="{ry}" width="26" height="15" rx="1" fill="{fill}"/>')
        s_txt = sums[r_i] if r_i < len(sums) else (f"{max(rvals):.2f}" if rvals else "—")
        hi = rvals and max(rvals) >= matrix.vmin + 0.82 * (matrix.vmax - matrix.vmin)
        s_fill = "#F5F6F8" if hi else "#D0D4DD"
        parts.append(
            f'<text x="210" y="{ry + 11}" text-anchor="end" fill="{s_fill}" font-size="8.3">'
            f"{escape(str(s_txt)[:6])}</text>"
        )

    # Calibrated bottom scale bar matching code.html lines 536-543
    parts.append(
        f'<text x="31" y="121" fill="#A6AEBC" font-size="8">{escape(matrix.scale_min_label[:6])}</text>'
    )
    swatches = ("#1C2230", "#334155", "#5B7696", "#93C5FD", "#BAE6FD", "#F5F6F8")
    for idx, sw in enumerate(swatches):
        parts.append(f'<rect x="{56 + idx * 15}" y="114" width="14" height="7" fill="{sw}"/>')
    parts.append(
        f'<text x="149" y="121" fill="#A6AEBC" font-size="8">{escape(matrix.scale_max_label[:11])}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def build_graph_dag_svg(store: TUIStore, width: int = 760, height: int = 220) -> str:
    """Build Tab ``[2] Graph`` (``Trackinizer Graph Explorer``) SVG DAG (viewBox 0 0 760 220)."""
    with store.lock:
        nodes = [
            GraphNodeBox(
                handle=n.handle,
                top_label=n.top_label,
                bottom_label=n.bottom_label,
                col=n.col,
                row=n.row,
                border_color=n.border_color,
                top_color=n.top_color,
                bottom_color=n.bottom_color,
                dashed=n.dashed,
            )
            for n in store.graph_nodes
        ]
        edges = [
            GraphEdgeArrow(src=e.src, dst=e.dst, color=e.color, dashed=e.dashed, kind=e.kind)
            for e in store.graph_edges
        ]

    col_x = {0: 10, 1: 210, 2: 400, 3: 595}
    col_w = {0: 145, 1: 135, 2: 135, 3: 155}
    row_y_by_count = {
        1: [84],
        2: [36, 134],
        3: [18, 86, 154],
    }
    per_col: Dict[int, List[GraphNodeBox]] = {}
    for n in nodes:
        per_col.setdefault(n.col, []).append(n)

    coords: Dict[str, Tuple[int, int, int, int]] = {}
    for c, cnodes in per_col.items():
        ys = row_y_by_count.get(min(3, max(1, len(cnodes))), [18, 86, 154])
        for i, n in enumerate(cnodes[:3]):
            x = col_x.get(c, 10 + c * 190)
            w = col_w.get(c, 140)
            y = ys[min(i, len(ys) - 1)]
            h = 48
            coords[n.handle] = (x, y, w, h)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="w-full h-auto" font-family="Geist Mono, monospace">',
        "<defs>",
        '<marker id="arrow-muted" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">'
        '<path d="M0,0 L6,3 L0,6 Z" fill="#8E95A3"/></marker>',
        '<marker id="arrow-mint" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">'
        '<path d="M0,0 L6,3 L0,6 Z" fill="#A7F3D0"/></marker>',
        '<marker id="arrow-lilac" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">'
        '<path d="M0,0 L6,3 L0,6 Z" fill="#D8B4FE"/></marker>',
        "</defs>",
    ]

    for e in edges:
        if e.src not in coords or e.dst not in coords:
            continue
        sx, sy, sw, sh = coords[e.src]
        dx, dy, _, dh = coords[e.dst]
        x1, y1 = sx + sw, sy + sh // 2
        x2, y2 = dx - 4, dy + dh // 2
        marker = (
            "url(#arrow-mint)"
            if e.color.upper() == "#A7F3D0"
            else ("url(#arrow-lilac)" if e.color.upper() == "#D8B4FE" else "url(#arrow-muted)")
        )
        dash = ' stroke-dasharray="4 3"' if e.dashed else ""
        parts.append(
            f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{e.color}" '
            f'stroke-width="1.3" fill="none"{dash} marker-end="{marker}"/>'
        )

    for n in nodes:
        if n.handle not in coords:
            continue
        x, y, w, h = coords[n.handle]
        dash = ' stroke-dasharray="3 2"' if n.dashed else ""
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#0D0E12" '
            f'stroke="{n.border_color}" stroke-width="1.3"{dash}/>'
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 18}" fill="{n.top_color}" font-size="10" font-weight="600">'
            f"{escape(n.top_label[:21])}</text>"
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 35}" fill="{n.bottom_color}" font-size="10">'
            f"{escape(n.bottom_label[:21])}</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


class DynamicChartWidget(Widget):
    """Non-blocking Retina SVG chart widget with automatic TTY / half-block fallback."""

    DEFAULT_CSS = """
    DynamicChartWidget {
        width: 1fr;
        height: 1fr;
        background: #050607;
    }
    DynamicChartWidget > Static {
        width: 1fr;
        height: 1fr;
        background: #050607;
    }
    """

    def __init__(
        self,
        svg_builder: Optional[Callable[[], str]] = None,
        *,
        pil_builder: Optional[Callable[[], Optional[PILImage.Image]]] = None,
        sig_builder: Optional[Callable[[], str]] = None,
        zoom: float = 2.0,
        widget_id: Optional[str] = None,
    ) -> None:
        super().__init__(id=widget_id)
        self._svg_builder = svg_builder
        self._pil_builder = pil_builder
        self._sig_builder = sig_builder
        self._zoom = zoom
        self._img_cls = _probe_tty_image_widget()
        self._inner: Optional[Widget] = None
        self._last_svg: str = ""
        self._last_pil: Optional[PILImage.Image] = None

    def compose(self) -> ComposeResult:
        if self._img_cls is not None:
            try:
                blank = PILImage.new("RGB", (64, 32), (5, 6, 7))
                self._inner = self._img_cls(blank)
                yield self._inner
                return
            except Exception:
                self._img_cls = None
        self._inner = Static("", expand=True)
        yield self._inner

    def on_mount(self) -> None:
        self.request_redraw(force=True)

    def on_resize(self) -> None:
        if self._last_pil is not None and self._img_cls is None:
            self._apply_pil(self._last_pil)

    def request_redraw(self, *, force: bool = False) -> None:
        """Rasterize the latest SVG or custom image in a worker thread and swap cleanly."""
        svg = self._svg_builder() if self._svg_builder is not None else ""
        sig = self._sig_builder() if self._sig_builder is not None else svg
        if not force and sig == self._last_svg:
            return
        self._last_svg = sig
        zoom = self._zoom

        def _work() -> Optional[PILImage.Image]:
            if self._pil_builder is not None:
                custom = self._pil_builder()
                if custom is not None:
                    return custom
            if svg:
                return render_svg_to_pil(svg, zoom=zoom)
            return None

        def _apply_on_main() -> None:
            img = _work()
            if img is not None:
                self.app.call_from_thread(self._apply_pil, img)

        self.run_worker(_apply_on_main, thread=True, exclusive=True, group=self.id or "chart")

    def _apply_pil(self, img: PILImage.Image) -> None:
        self._last_pil = img
        if self._inner is None:
            return
        if self._img_cls is not None and hasattr(self._inner, "image"):
            try:
                setattr(self._inner, "image", img)
                return
            except Exception:
                pass
        if isinstance(self._inner, Static):
            w = max(28, self.size.width or 44)
            h = max(12, (self.size.height or 8) * 2)
            resized = img.resize((w, h), PILImage.Resampling.BILINEAR)
            self._inner.update(Pixels.from_image(resized))
