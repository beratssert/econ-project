"""Static report figures (PNG) with one validated categorical palette.

Rules: fixed slot order (never cycled), one y-axis per chart, 2px lines, recessive grid,
legend for >= 2 series plus direct end labels (several slots sit below 3:1 contrast on the light
surface, so identity never relies on color alone), text in ink colors, not series colors.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated light-mode slots 1-4
NEUTRAL = "#8a8984"


def _style(ax, title: str, ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def line_chart(series: dict[str, pd.Series], title: str, ylabel: str, path: Path,
               neutral: set[str] | None = None) -> Path:
    """At most 4 colored series; names in `neutral` are drawn gray (benchmarks)."""
    neutral = neutral or set()
    colored = [k for k in series if k not in neutral]
    if len(colored) > len(SERIES):
        raise ValueError("more than 4 colored series: fold or facet instead")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _style(ax, title, ylabel)
    slot = 0
    for name, s in series.items():
        s = s.dropna()
        if name in neutral:
            color, style = NEUTRAL, "--"
        else:
            color, style = SERIES[slot], "-"
            slot += 1
        ax.plot(s.index, s.values, color=color, linewidth=2, linestyle=style, label=name)
        ax.annotate(name, (s.index[-1], s.values[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK_2, fontsize=8, va="center")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    return _save(fig, path)


def grouped_bars(df: pd.DataFrame, category: str, groups: list[str], title: str, ylabel: str,
                 path: Path, fmt: str = "{:.1%}") -> Path:
    """Bars for up to 4 groups per category, value labels on every bar (few bars)."""
    if len(groups) > len(SERIES):
        raise ValueError("more than 4 groups")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _style(ax, title, ylabel)
    x = np.arange(len(df))
    width = 0.8 / len(groups)
    for i, g in enumerate(groups):
        vals = df[g].to_numpy(dtype=float)
        bars = ax.bar(x + (i - (len(groups) - 1) / 2) * width, vals, width,
                      color=SERIES[i], edgecolor=SURFACE, linewidth=2, label=g)
        for b, v in zip(bars, vals, strict=True):
            if np.isfinite(v):
                ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                            xytext=(0, 3 if v >= 0 else -10), textcoords="offset points",
                            ha="center", fontsize=7, color=INK_2)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    if "%" in fmt:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xticks(x, df[category].astype(str), rotation=0 if len(df) < 8 else 30,
                  ha="center" if len(df) < 8 else "right")
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    return _save(fig, path)
