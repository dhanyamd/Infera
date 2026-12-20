"""Native terminal-cell renderers for the Infera visualisation well.

Every plot in ``02 LIVE RESULTS`` is drawn straight onto the character grid with
Rich ``Segment``s instead of being rasterised to a bitmap. Braille sub-cells give
the trajectory curves 2x4 resolution per cell, so the result stays crisp at any
font size, in any terminal, with no graphics protocol, no ``resvg`` rasterisation
and no blurry half-block fallback.

Three widgets live here:

``TrajectoryChart``
    Multi-curve metric trajectory with dashed baselines, inline end labels, a
    live cursor and calibrated axes.
``MatrixHeatmap``
    The 5-column diagnostic matrix with row summaries and a calibrated scale bar.
``SparkStats``
    Compact fallback used when a front has a single series and a table would be
    mostly empty.

All three read a snapshot out of ``TUIStore`` under its lock and cache the built
grid against ``(width, height, chart_version)``, so repainting costs nothing
between data ticks.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from rich.segment import Segment
from rich.style import Style
from textual.strip import Strip
from textual.widget import Widget

from lab.tui.state import Matrix2DState, TUIStore

__all__ = [
    "HEATMAP_STOPS",
    "RUN_HEX",
    "MatrixHeatmap",
    "SparkStats",
    "TrajectoryChart",
]


WELL_BG = "#050607"
AXIS_HEX = "#52586A"
GRID_HEX = "#272B36"
TICK_HEX = "#94A3B8"
LABEL_HEX = "#B8C0CE"

HEATMAP_STOPS: Tuple[str, ...] = (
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

RUN_HEX: Dict[str, str] = {
    "mint": "#A7F3D0",
    "sky": "#BAE6FD",
    "lilac": "#D8B4FE",
    "rose": "#FBCFE8",
    "amber": "#FDBA74",
    "silver": "#94A3B8",
}

# Quadrant sub-cells, not braille: Geist Mono — the UI's specified typeface —
# ships the complete U+2580..U+259F block range but no U+28xx braille at all,
# so braille would render as tofu. Quadrants halve the vertical resolution and
# draw solid strokes, which match the mock's anti-aliased curves more closely.
_QUAD_BITS = (
    (0x1, 0x4),  # left column:  top, bottom
    (0x2, 0x8),  # right column: top, bottom
)
_QUAD_CHARS = (
    " ", "\u2598", "\u259d", "\u2580", "\u2596", "\u258c", "\u259e", "\u259b",
    "\u2597", "\u259a", "\u2590", "\u259c", "\u2584", "\u2599", "\u259f", "\u2588",
)

_Cell = Tuple[str, str]  # (character, foreground hex)


def _blank(width: int, height: int) -> List[List[_Cell]]:
    return [[(" ", WELL_BG) for _ in range(width)] for _ in range(height)]


def _put(grid: List[List[_Cell]], x: int, y: int, text: str, hexcolor: str) -> None:
    """Write ``text`` at ``(x, y)``, clipped to the grid."""
    if y < 0 or y >= len(grid):
        return
    row = grid[y]
    for i, ch in enumerate(text):
        col = x + i
        if 0 <= col < len(row):
            row[col] = (ch, hexcolor)


def _put_right(grid: List[List[_Cell]], x_end: int, y: int, text: str, hexcolor: str) -> None:
    _put(grid, x_end - len(text) + 1, y, text, hexcolor)


def _rows_to_strips(grid: List[List[_Cell]]) -> List[Strip]:
    """Collapse a character grid into one ``Strip`` per row, merging colour runs."""
    strips: List[Strip] = []
    for row in grid:
        segments: List[Segment] = []
        buf: List[str] = []
        cur: Optional[str] = None
        for ch, hexcolor in row:
            if hexcolor != cur:
                if buf:
                    segments.append(Segment("".join(buf), Style(color=cur, bgcolor=WELL_BG)))
                    buf = []
                cur = hexcolor
            buf.append(ch)
        if buf:
            segments.append(Segment("".join(buf), Style(color=cur, bgcolor=WELL_BG)))
        strips.append(Strip(segments))
    return strips


class _GridWidget(Widget):
    """Widget that paints a cached character grid built by ``_build_grid``."""

    DEFAULT_CSS = """
    _GridWidget {
        width: 1fr;
        height: 1fr;
        background: #050607;
    }
    """

    def __init__(self, *, widget_id: Optional[str] = None) -> None:
        super().__init__(id=widget_id)
        self._strips: List[Strip] = []
        self._cache_key: Optional[Tuple] = None

    # -- subclass hooks -------------------------------------------------

    def cache_key(self) -> Tuple:
        return (self.size.width, self.size.height)

    def build_grid(self, width: int, height: int) -> List[List[_Cell]]:
        raise NotImplementedError

    # -- painting -------------------------------------------------------

    def refresh_data(self) -> None:
        self._cache_key = None
        self.refresh()

    def _ensure(self) -> None:
        key = self.cache_key()
        if key == self._cache_key and self._strips:
            return
        width, height = self.size.width, self.size.height
        if width < 4 or height < 2:
            self._strips = []
            self._cache_key = key
            return
        self._strips = _rows_to_strips(self.build_grid(width, height))
        self._cache_key = key

    def render_line(self, y: int) -> Strip:
        self._ensure()
        if y < len(self._strips):
            return self._strips[y].adjust_cell_length(self.size.width)
        return Strip.blank(self.size.width, Style(bgcolor=WELL_BG))


# ----------------------------------------------------------------------
# Trajectory chart
# ----------------------------------------------------------------------


def _compact_k(val: float) -> str:
    if abs(val) >= 1000:
        k = val / 1000.0
        if abs(k - round(k)) < 0.05:
            return f"{int(round(k))}k"
        return f"{k:.1f}k"
    return f"{int(round(val))}"


def _fmt_tick(val: float) -> str:
    span = abs(val)
    if span >= 100:
        return f"{val:.0f}"
    if span >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


class _Series:
    __slots__ = ("name", "hex", "xs", "ys", "dashed", "label", "emphasis")

    def __init__(self, name: str, hexcolor: str, xs: Sequence[float], ys: Sequence[float],
                 dashed: bool, label: str, emphasis: bool) -> None:
        self.name = name
        self.hex = hexcolor
        self.xs = list(xs)
        self.ys = list(ys)
        self.dashed = dashed
        self.label = label
        self.emphasis = emphasis


class TrajectoryChart(_GridWidget):
    """Braille line chart for the live primary-metric trajectory."""

    def __init__(self, store: TUIStore, *, widget_id: Optional[str] = None) -> None:
        super().__init__(widget_id=widget_id)
        self.store = store

    def cache_key(self) -> Tuple:
        with self.store.lock:
            return (self.size.width, self.size.height, self.store.chart_version,
                    self.store.selected_front)

    def _snapshot(self) -> Tuple[List[_Series], float, float, float, Optional[float]]:
        with self.store.lock:
            y_min, y_max = self.store.plot_y_min, self.store.plot_y_max
            series: List[_Series] = []
            live_x: Optional[float] = None
            max_x = 100.0
            for run in self.store.runs:
                if len(run.series_x) < 2 or len(run.series_y) < 2:
                    continue
                max_x = max(max_x, float(run.total_steps), max(run.series_x))
                if run.is_baseline:
                    series.append(_Series(
                        run.name, "#8993A6", run.series_x, run.series_y, True,
                        f"{run.name.replace(' Baseline', '')} {run.primary_fmt}", False,
                    ))
                else:
                    if run.state == "LIVE" and live_x is None:
                        live_x = run.series_x[-1]
                    short = run.name.replace("-RMS", "").split()[0][:10]
                    series.append(_Series(
                        run.name, RUN_HEX.get(run.dot_color, "#BAE6FD"),
                        run.series_x, run.series_y, False,
                        f"{short} {run.primary_fmt}", run.state == "DONE",
                    ))
        if y_max <= y_min:
            y_max = y_min + 1.0
        # Baselines paint first so live candidates sit on top of them.
        series.sort(key=lambda s: (0 if s.dashed else 1, 0 if s.emphasis else 1))
        return series, y_min, y_max, max_x, live_x

    def build_grid(self, width: int, height: int) -> List[List[_Cell]]:
        grid = _blank(width, height)
        series, y_min, y_max, max_x, live_x = self._snapshot()

        gutter = min(6, max(4, max(len(_fmt_tick(y_max)), len(_fmt_tick(y_min))) + 1))
        axis_col = gutter
        plot_x0 = gutter + 1
        plot_w = width - plot_x0
        plot_h = height - 2          # last two rows: x-axis rule, x tick labels
        axis_row = height - 2
        tick_row = height - 1
        if plot_w < 6 or plot_h < 2:
            return grid

        # Dotted horizontal gridlines + y tick labels. Below four rows there is
        # no room for a mid tick, so only the bounds are drawn.
        grid_rows = (0, plot_h // 2, plot_h - 1) if plot_h >= 4 else (0, plot_h - 1)
        tick_vals = ((y_max, 0.5 * (y_min + y_max), y_min) if plot_h >= 4
                     else (y_max, y_min))
        for gr in grid_rows:
            for cx in range(plot_x0, width, 2):
                _put(grid, cx, gr, "─", GRID_HEX)
        for gr, val in zip(grid_rows, tick_vals):
            _put_right(grid, gutter - 2, gr, _fmt_tick(val), TICK_HEX)

        # L-shaped axis.
        for ry in range(plot_h):
            _put(grid, axis_col, ry, "│", AXIS_HEX)
        _put(grid, axis_col, axis_row, "└", AXIS_HEX)
        _put(grid, plot_x0, axis_row, "─" * plot_w, AXIS_HEX)

        def map_x(xv: float) -> float:
            return max(0.0, min(1.0, xv / max(1e-6, max_x))) * (plot_w * 2 - 1)

        def map_y(yv: float) -> float:
            frac = max(0.0, min(1.0, (yv - y_min) / max(1e-6, y_max - y_min)))
            return (1.0 - frac) * (plot_h * 2 - 1)

        # Quadrant accumulator: cell -> (sub-cell mask, colour).
        dots: Dict[Tuple[int, int], Tuple[int, str]] = {}

        def plot_px(px: int, py: int, hexcolor: str) -> None:
            if px < 0 or py < 0 or px >= plot_w * 2 or py >= plot_h * 2:
                return
            cx, sx = divmod(px, 2)
            cy, sy = divmod(py, 2)
            mask, _ = dots.get((cx, cy), (0, hexcolor))
            dots[(cx, cy)] = (mask | _QUAD_BITS[sx][sy], hexcolor)

        for s in series:
            pts = [(map_x(x), map_y(y)) for x, y in zip(s.xs, s.ys)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0))) + 1)
                for i in range(steps + 1):
                    t = i / steps
                    px = int(round(x0 + (x1 - x0) * t))
                    py = int(round(y0 + (y1 - y0) * t))
                    if s.dashed and (px // 2) % 2:
                        continue  # dash gap
                    plot_px(px, py, s.hex)

        for (cx, cy), (mask, hexcolor) in dots.items():
            col = plot_x0 + cx
            if 0 <= col < width and 0 <= cy < plot_h:
                grid[cy][col] = (_QUAD_CHARS[mask], hexcolor)

        # Live cursor.
        if live_x is not None and plot_w > 10:
            col = plot_x0 + int(map_x(live_x)) // 2
            if plot_x0 < col < width:
                for ry in range(1, plot_h):
                    if grid[ry][col] == (" ", WELL_BG):
                        grid[ry][col] = ("┆", "#3E4A5C")
                tag = f"{_compact_k(live_x)} live"
                _put(grid, max(plot_x0, min(width - len(tag), col - len(tag) // 2)), 0, tag, "#BAE6FD")

        # Inline end labels, nudged apart so they never collide. A short plot
        # cannot carry one label per curve without turning into noise, so the
        # label budget shrinks with the available height.
        label_budget = 0 if plot_h < 3 else (1 if plot_h < 5 else (2 if plot_h < 8 else len(series)))
        used: List[int] = []
        for s in reversed(series):
            if not s.xs:
                continue
            if len(used) >= label_budget and not s.emphasis:
                ex, ey = map_x(s.xs[-1]), map_y(s.ys[-1])
                if not s.dashed:
                    col = min(width - 1, plot_x0 + int(ex) // 2)
                    row = max(0, min(plot_h - 1, int(ey) // 2))
                    grid[row][col] = ("●", s.hex)
                continue
            ex, ey = map_x(s.xs[-1]), map_y(s.ys[-1])
            col = plot_x0 + int(ex) // 2
            row = max(0, min(plot_h - 1, int(ey) // 2))
            if not s.dashed:
                dot_col = min(width - 1, col)
                grid[row][dot_col] = ("●", s.hex)
            label = s.label[: max(6, plot_w - 2)]
            lrow = row
            while lrow in used and lrow > 0:
                lrow -= 1
            if lrow in used:
                lrow = min(plot_h - 1, row + 1)
            used.append(lrow)
            start = col - len(label) - 1
            if start < plot_x0:
                start = min(col + 2, width - len(label))
            _put(grid, max(plot_x0, start), lrow, label, s.hex)

        # X tick labels.
        _put(grid, plot_x0, tick_row, "0", TICK_HEX)
        mid = _compact_k(max_x * 0.5)
        _put(grid, plot_x0 + plot_w // 2 - len(mid) // 2, tick_row, mid, TICK_HEX)
        _put_right(grid, width - 1, tick_row, _compact_k(max_x), TICK_HEX)
        return grid


# ----------------------------------------------------------------------
# Diagnostic matrix heatmap
# ----------------------------------------------------------------------


def heat_hex(val: float, vmin: float, vmax: float) -> str:
    span = max(1e-6, vmax - vmin)
    frac = max(0.0, min(1.0, (val - vmin) / span))
    return HEATMAP_STOPS[min(len(HEATMAP_STOPS) - 1, int(round(frac * (len(HEATMAP_STOPS) - 1))))]


class MatrixHeatmap(_GridWidget):
    """Five-column diagnostic matrix with row summaries and a calibrated scale."""

    def __init__(self, store: TUIStore, *, widget_id: Optional[str] = None) -> None:
        super().__init__(widget_id=widget_id)
        self.store = store

    def _matrix(self) -> Matrix2DState:
        with self.store.lock:
            return self.store.per_front_matrices.get(self.store.selected_front, self.store.matrix)

    def cache_key(self) -> Tuple:
        with self.store.lock:
            return (self.size.width, self.size.height, self.store.chart_version,
                    self.store.selected_front)

    def build_grid(self, width: int, height: int) -> List[List[_Cell]]:
        grid = _blank(width, height)
        mat = self._matrix()
        cols = (list(mat.col_headers) + ["C1", "C2", "C3", "C4", "C5"])[:5]
        rows = (list(mat.row_labels) + ["R1", "R2", "R3", "R4", "R5"])[:5]
        vals = mat.values or [[mat.vmin] * 5 for _ in range(5)]
        sums = list(mat.row_summaries)

        n_rows = min(len(rows), max(1, height - 3))
        lbl_w = min(5, max(3, max(len(str(r)) for r in rows[:n_rows])))
        sum_w = min(7, max(4, max((len(str(s)) for s in sums[:n_rows]), default=4) + 1))
        avail = width - lbl_w - sum_w - 2
        cell_w = max(2, min(6, (avail - 4) // 5))
        grid_w = cell_w * 5 + 4
        x0 = lbl_w + 1 + max(0, (avail - grid_w) // 2)

        # Column headers.
        for i, head in enumerate(cols):
            cx = x0 + i * (cell_w + 1)
            text = str(head)[:cell_w]
            _put(grid, cx + max(0, (cell_w - len(text)) // 2), 0, text, "#A6AEBC")
        _put_right(grid, width - 1, 0, mat.summary_header[:sum_w], "#A6AEBC")

        # Heat rows.
        for r_i in range(n_rows):
            ry = 1 + r_i
            if ry >= height - 2:
                break
            _put_right(grid, lbl_w - 1, ry, str(rows[r_i])[:lbl_w], LABEL_HEX)
            row_vals = vals[r_i] if r_i < len(vals) else [mat.vmin] * 5
            for c_i in range(5):
                v = row_vals[c_i] if c_i < len(row_vals) else mat.vmin
                _put(grid, x0 + c_i * (cell_w + 1), ry, "█" * cell_w,
                     heat_hex(v, mat.vmin, mat.vmax))
            summary = sums[r_i] if r_i < len(sums) else (f"{max(row_vals):.2f}" if row_vals else "-")
            hot = bool(row_vals) and max(row_vals) >= mat.vmin + 0.82 * (mat.vmax - mat.vmin)
            _put_right(grid, width - 1, ry, str(summary)[:sum_w], "#F5F6F8" if hot else "#D0D4DD")

        # Calibrated scale bar on the last row.
        bar_row = height - 1
        swatches = ("#1C2230", "#334155", "#5B7696", "#93C5FD", "#BAE6FD", "#F5F6F8")
        lo = mat.scale_min_label[:6]
        hi = mat.scale_max_label[:12]
        sw_w = max(1, min(3, (width - len(lo) - len(hi) - 3) // len(swatches)))
        sx = len(lo) + 1
        _put(grid, 0, bar_row, lo, "#A6AEBC")
        for i, sw in enumerate(swatches):
            _put(grid, sx + i * sw_w, bar_row, "█" * sw_w, sw)
        _put(grid, min(width - len(hi), sx + len(swatches) * sw_w + 1), bar_row, hi, "#A6AEBC")
        return grid


# ----------------------------------------------------------------------
# Compact single-series fallback
# ----------------------------------------------------------------------


_SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: Sequence[float], width: int, *, lower_is_better: bool = True) -> str:
    """Render ``values`` as a fixed-width unicode sparkline."""
    if not values or width < 2:
        return ""
    pts = list(values)
    if len(pts) > width:
        stride = len(pts) / width
        pts = [pts[min(len(pts) - 1, int(i * stride))] for i in range(width)]
    lo, hi = min(pts), max(pts)
    span = max(1e-9, hi - lo)
    return "".join(_SPARK[min(7, int((v - lo) / span * 7.999))] for v in pts)


class SparkStats(_GridWidget):
    """Large-type current value plus a sparkline, for single-series fronts."""

    def __init__(self, store: TUIStore, *, widget_id: Optional[str] = None) -> None:
        super().__init__(widget_id=widget_id)
        self.store = store

    def cache_key(self) -> Tuple:
        with self.store.lock:
            return (self.size.width, self.size.height, self.store.chart_version,
                    self.store.selected_front)

    def build_grid(self, width: int, height: int) -> List[List[_Cell]]:
        grid = _blank(width, height)
        with self.store.lock:
            runs = [r for r in self.store.runs if not r.is_baseline and r.series_y][:4]
            snap = [(r.name, RUN_HEX.get(r.dot_color, "#BAE6FD"), r.primary_fmt,
                     r.secondary_fmt, list(r.series_y)) for r in runs]
            lower = self.store.plot_lower_is_better
        if not snap:
            _put(grid, 0, 0, "no numeric telemetry on this front yet", "#A6AEBC")
            return grid
        spark_w = max(8, width - 34)
        for i, (name, hexcolor, pfmt, sfmt, ys) in enumerate(snap):
            ry = i * 2
            if ry >= height:
                break
            _put(grid, 0, ry, name[:22], hexcolor)
            _put_right(grid, width - 1, ry, f"{pfmt}  {sfmt}".strip(), "#F5F6F8")
            if ry + 1 < height:
                _put(grid, 0, ry + 1, sparkline(ys, spark_w, lower_is_better=lower), hexcolor)
        return grid
