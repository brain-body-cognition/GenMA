"""Lightweight Nature-inspired Matplotlib style helper for scientific figures.

Copy into a project's scripts/ directory or import directly so scripts stay standalone.
Supports both publication mode (tight crop, captions handled by Quarto/Typst) and
standalone exploratory mode (baked-in takeaway headline + explanatory footer note).
"""
from __future__ import annotations

import textwrap
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

# Muted, colourblind-safe palette (Okabe–Ito / Nature-inspired)
PALETTE = {
    "slate": "#3B4A59",
    "teal": "#1F7A73",
    "vermilion": "#C2463A",
    "ochre": "#C47D1A",
    "purple": "#665191",
    "blue": "#2B6CB0",
    "grey": "#7A828A",
    "light_grey": "#D6DCE2",
}

CYCLE = [
    PALETTE["teal"],
    PALETTE["vermilion"],
    PALETTE["purple"],
    PALETTE["ochre"],
    PALETTE["blue"],
    PALETTE["slate"],
]


def mm(millimetres: float) -> float:
    """Convert millimetres to inches (146 mm = single-col working paper; 183 mm = Nature full width)."""
    return millimetres / 25.4


def apply_style(base_size: float = 8.2) -> None:
    """Apply clean sans-serif publication defaults to Matplotlib rcParams."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base_size,
            "axes.titlesize": base_size + 0.6,
            "axes.titleweight": "normal",
            "axes.labelsize": base_size,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111111",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "xtick.labelsize": base_size - 0.5,
            "ytick.labelsize": base_size - 0.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": base_size - 0.4,
            "lines.linewidth": 1.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_label(
    ax,
    letter: str,
    title: str | None = None,
    *,
    uppercase: bool = False,
    dx_pts: float = -22.0,
    dy_pts: float = 6.0,
    x: float | None = None,
    y: float | None = None,
) -> None:
    """Add a Nature-style bold panel tag anchored in physical points from the axis top-left."""
    tag = letter.upper() if uppercase else letter.lower()
    if x is not None or y is not None:
        tx, ty = (-0.14 if x is None else x), (1.07 if y is None else y)
        trans = ax.transAxes
    else:
        tx, ty = 0.0, 1.0
        trans = mtransforms.offset_copy(ax.transAxes, fig=ax.figure, x=dx_pts, y=dy_pts, units="points")
    ax.text(
        tx,
        ty,
        tag,
        transform=trans,
        fontsize=mpl.rcParams["font.size"] + 1.8,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )
    if title:
        ax.set_title(title, loc="left", pad=dy_pts, fontweight="normal", color="#111111")


def end_labels(
    ax,
    items: list[tuple[float, str, str]],
    *,
    x: float | None = None,
    min_gap_frac: float = 0.08,
    dx_pts: float = 5.0,
    bold: bool = True,
    fontsize: float | None = None,
) -> None:
    """Place collision-free right-edge curve labels given [(y_val, label, color), ...]."""
    if not items:
        return
    x_pos = ax.get_xlim()[1] if x is None else x
    y0, y1 = ax.get_ylim()
    min_gap = abs(y1 - y0) * min_gap_frac
    ordered = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in ordered]
    for _ in range(12):
        moved = False
        for i in range(1, len(ys)):
            diff = ys[i] - ys[i - 1]
            if diff < min_gap:
                shift = (min_gap - diff) / 2.0
                ys[i - 1] -= shift
                ys[i] += shift
                moved = True
        if not moved:
            break
    fsize = (mpl.rcParams["font.size"] - 0.6) if fontsize is None else fontsize
    weight = "bold" if bold else "normal"
    for (orig_y, label, col), placed_y in zip(ordered, ys):
        color = PALETTE.get(col, col)
        ax.annotate(
            label,
            xy=(x_pos, orig_y),
            xytext=(dx_pts, 0) if abs(placed_y - orig_y) < min_gap * 0.25 else (dx_pts + 3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=color,
            fontsize=fsize,
            fontweight=weight,
            clip_on=False,
        ) if abs(placed_y - orig_y) < min_gap * 0.25 else ax.text(
            x_pos,
            placed_y,
            f"  {label}",
            va="center",
            ha="left",
            color=color,
            fontsize=fsize,
            fontweight=weight,
            clip_on=False,
        )


def timeline_rail(
    ax,
    events: list[tuple[float, str, str]],
    *,
    spans: list[tuple[float, float, str]] | None = None,
    branches: list[tuple[float, str]] | None = None,
    fontsize: float | None = None,
) -> None:
    """Draw a bare Nature-style horizontal time rail (no rounded boxes or pastel cards).

    events: [(x_pos, top_label, bottom_time), ...] in [0, 1] rail coordinates.
    spans: optional [(x0, x1, phase_label), ...] centred above the rail between ticks.
    branches: optional [(x_pos, outcome_label), ...] hanging cleanly below the rail.
    """
    fsize = (mpl.rcParams["font.size"] - 0.5) if fontsize is None else fontsize
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    y_rail = 0.52
    xs = [e[0] for e in events]
    ax.plot([min(xs), max(xs)], [y_rail, y_rail], color="#111111", lw=0.95)
    for x, top_lbl, bot_lbl in events:
        ax.plot([x, x], [y_rail - 0.10, y_rail + 0.14], color="#111111", lw=0.85)
        if top_lbl:
            ax.text(x, y_rail + 0.20, top_lbl, ha="center", va="bottom", fontsize=fsize, color="#111111")
        if bot_lbl:
            ax.text(x, y_rail - 0.15, bot_lbl, ha="center", va="top", fontsize=fsize - 0.5, color="#333333")
    for x0, x1, lbl in spans or []:
        ax.text((x0 + x1) / 2.0, y_rail + 0.05, lbl, ha="center", va="bottom", fontsize=fsize - 0.3, color="#222222")
    for x, lbl in branches or []:
        ax.plot([x, x], [y_rail, y_rail - 0.22], color="#222222", lw=0.8)
        ax.annotate(
            "",
            xy=(x + 0.045, y_rail - 0.22),
            xytext=(x, y_rail - 0.22),
            arrowprops=dict(arrowstyle="-|>", color="#222222", lw=0.8, mutation_scale=7),
        )
        ax.text(x + 0.055, y_rail - 0.22, lbl, ha="left", va="center", fontsize=fsize - 0.4, color="#222222")


def forest_or_dumbbell(
    ax,
    labels: list[str],
    est: list[float] | np.ndarray,
    *,
    lo: list[float] | np.ndarray | None = None,
    hi: list[float] | np.ndarray | None = None,
    compare: list[float] | np.ndarray | None = None,
    compare_lo: list[float] | np.ndarray | None = None,
    compare_hi: list[float] | np.ndarray | None = None,
    zero_line: bool = True,
    primary_color: str = "teal",
    compare_color: str = "grey",
    primary_label: str | None = None,
    compare_label: str | None = None,
) -> None:
    """Plot a horizontal forest plot or paired raw-vs-adjusted dumbbell shift plot."""
    est_a = np.asarray(est, float)
    y = np.arange(len(labels))[::-1].astype(float)
    c1 = PALETTE.get(primary_color, primary_color)
    c2 = PALETTE.get(compare_color, compare_color)
    if zero_line:
        ax.axvline(0, color="#888888", ls="--", lw=0.75, zorder=0)
    if compare is not None:
        cmp_a = np.asarray(compare, float)
        dy = 0.14
        for yi, a, b in zip(y, cmp_a, est_a):
            ax.plot([a, b], [yi, yi], color=PALETTE["light_grey"], lw=1.3, zorder=1)
        if compare_lo is not None and compare_hi is not None:
            ax.errorbar(
                cmp_a, y + dy, xerr=[cmp_a - np.asarray(compare_lo), np.asarray(compare_hi) - cmp_a],
                fmt="o", ms=4.2, color=c2, lw=1.3, capsize=0, label=compare_label, zorder=3,
            )
        else:
            ax.scatter(cmp_a, y + dy, s=20, color=c2, label=compare_label, zorder=3)
        y_prim = y - dy
    else:
        y_prim = y
    if lo is not None and hi is not None:
        ax.errorbar(
            est_a, y_prim, xerr=[est_a - np.asarray(lo), np.asarray(hi) - est_a],
            fmt="o", ms=4.6, color=c1, lw=1.5, capsize=0, label=primary_label, zorder=4,
        )
    else:
        ax.scatter(est_a, y_prim, s=24, color=c1, label=primary_label, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    if primary_label or compare_label:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, handletextpad=0.35, columnspacing=1.0)


def shade_window(ax, x0: float, x1: float, label: str | None = None, *, color: str = "#F5D7A8", alpha: float = 0.30, y_frac: float = 0.96) -> None:
    """Highlight an analysis or task window with subtle shading and an optional direct label."""
    ax.axvspan(x0, x1, color=color, alpha=alpha, lw=0, zorder=0)
    if label:
        ax.text(
            (x0 + x1) / 2.0,
            y_frac,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=mpl.rcParams["font.size"] - 0.8,
            color="#4A3A1E",
        )


def direct_label(ax, x: float, y: float, text: str, *, color: str = "#222222", ha: str = "left", va: str = "center", dx: float = 0.0, dy: float = 0.0) -> None:
    """Place a clean direct label beside a curve, peak, or reference line."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        ha=ha,
        va=va,
        fontsize=mpl.rcParams["font.size"] - 0.5,
    )


def add_standalone_note(
    fig,
    headline: str | None = None,
    note: str | None = None,
    *,
    wrap_chars: int | None = None,
    auto_margin: bool = True,
) -> None:
    """Attach a title and wrapped explanatory note inside a standalone exploratory PNG.

    Automatically estimates line wrap from the figure width and reserves enough top/bottom
    margin (expanding figure height if needed) so the title and note never collide with axes
    or panel labels. Works with both standard subplots and constrained_layout.
    """
    fig_w_in, fig_h_in = fig.get_size_inches()
    base_pt = float(mpl.rcParams["font.size"])
    head_pt = base_pt + 1.4
    note_pt = max(6.5, base_pt - 0.8)

    wrapped_head = None
    head_lines = 0
    if headline:
        head_chars = max(35, int((0.95 * fig_w_in * 72.0) / (0.56 * head_pt)))
        wrapped_head = textwrap.fill(headline.strip(), width=head_chars)
        head_lines = wrapped_head.count("\n") + 1

    wrapped_note = None
    note_lines = 0
    if note:
        chars = wrap_chars or max(45, int((0.95 * fig_w_in * 72.0) / (0.50 * note_pt)))
        wrapped_note = "\n".join(
            textwrap.fill(para.strip(), width=chars) if para.strip() else ""
            for para in note.strip().splitlines()
        )
        note_lines = wrapped_note.count("\n") + 1

    head_block_in = (head_lines * head_pt * 1.28 + 10.0) / 72.0 if head_lines else 0.0
    note_block_in = (note_lines * note_pt * 1.32 + 12.0) / 72.0 if note_lines else 0.0

    if auto_margin and (head_lines or note_lines):
        layout_engine = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
        is_constrained = layout_engine is not None and layout_engine.__class__.__name__.startswith("Constrained")

        if is_constrained:
            extra_in = head_block_in + note_block_in
            new_h_in = fig_h_in + extra_in
            fig.set_size_inches(fig_w_in, new_h_in, forward=True)
            bottom_frac = (note_block_in + 0.08) / new_h_in if note_lines else 0.0
            top_frac = (head_block_in + 0.06) / new_h_in if head_lines else 0.0
            layout_engine.set(rect=(0.0, bottom_frac, 1.0, max(0.35, 1.0 - bottom_frac - top_frac)))
            fig_h_in = new_h_in
        else:
            sp = fig.subplotpars
            cur_top_in = (1.0 - sp.top) * fig_h_in
            cur_bot_in = sp.bottom * fig_h_in
            req_top_in = (head_block_in + 0.28) if head_lines else cur_top_in
            req_bot_in = (note_block_in + 0.62) if note_lines else cur_bot_in

            need_top_in = max(cur_top_in, req_top_in)
            need_bot_in = max(cur_bot_in, req_bot_in)
            extra_in = max(0.0, need_top_in - cur_top_in) + max(0.0, need_bot_in - cur_bot_in)

            if extra_in > 0.01:
                new_h_in = fig_h_in + extra_in
                fig.set_size_inches(fig_w_in, new_h_in, forward=True)
                fig.subplots_adjust(
                    top=1.0 - (need_top_in / new_h_in),
                    bottom=need_bot_in / new_h_in,
                )
                fig_h_in = new_h_in

    if wrapped_head:
        top_pad = 0.08 / fig_h_in
        fig.text(
            0.02,
            1.0 - top_pad,
            wrapped_head,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=head_pt,
            color="#111111",
            linespacing=1.22,
        )
    if wrapped_note:
        bot_pad = 0.08 / fig_h_in
        fig.text(
            0.02,
            bot_pad,
            wrapped_note,
            ha="left",
            va="bottom",
            fontsize=note_pt,
            color="#333333",
            linespacing=1.28,
        )
