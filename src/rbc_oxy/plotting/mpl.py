"""Publication-ready Matplotlib plotting backend for ``rbc-oxy``.

Styled after the ``theme_rbc3`` and ``plot_hill`` conventions from
Chatzinikolaou et al. (2024): clean black left/bottom axes, removed top/right
spines, zero axis padding on ``[0, 100]`` ODC panels, dashed vertical
:math:`P_{50}` reference lines, and directional shift arrows.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.plotting._common import (
    DEFAULT_PALETTE,
    ODCCurveData,
    ODCShiftData,
    require_matplotlib,
    validate_capillary_profile,
)

_MPL_LINESTYLES: dict[str, str] = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
    "dashdot": "-.",
    "-": "-",
    "--": "--",
    ":": ":",
    "-.": "-.",
}


def _apply_journal_style(
    ax: Any,
    *,
    xlabel: str,
    ylabel: str,
    title: str | None = None,
    grid: bool = False,
) -> None:
    """Apply clean publication-grade styling to a Matplotlib Axes without
    mutating global ``rcParams``.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        which="major",
        colors="black",
        labelsize=11,
        width=0.8,
        length=4,
    )
    ax.set_xlabel(xlabel, fontsize=12, fontweight="bold", color="black", labelpad=6)
    ax.set_ylabel(ylabel, fontsize=12, fontweight="bold", color="black", labelpad=6)

    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", color="black", pad=10)

    if grid:
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#888888")
    else:
        ax.grid(False)


def _configure_odc_axes(
    ax: Any,
    *,
    po2_max: float,
    as_percent: bool,
    title: str | None,
    grid: bool,
) -> None:
    """Configure axis limits, ticks, and labels for an ODC panel."""
    y_max = 100.0 if as_percent else 1.0
    ylabel = "Oxygen saturation (%)" if as_percent else "Oxygen saturation (fraction)"
    _apply_journal_style(
        ax,
        xlabel="Partial pressure of oxygen (mmHg)",
        ylabel=ylabel,
        title=title,
        grid=grid,
    )
    ax.set_xlim(0.0, po2_max)
    ax.set_ylim(0.0, y_max)

    if np.isclose(po2_max, 100.0):
        ax.set_xticks(np.arange(0.0, 101.0, 20.0))
    if as_percent:
        ax.set_yticks(np.arange(0.0, 101.0, 20.0))
    else:
        ax.set_yticks(np.linspace(0.0, 1.0, 6))


def plot_odc_mpl(
    curves: Sequence[ODCCurveData],
    *,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.0, 4.3),
    show_p50: bool = True,
    show_p50_labels: bool = False,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    title: str | None = None,
    grid: bool = False,
) -> tuple[Any, Any]:
    """Render one or more ODC curves with Matplotlib.

    Returns
    -------
    tuple[Figure, Axes]
        The Matplotlib figure and axes objects.
    """
    plt = require_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    y_half = 50.0 if as_percent else 0.5

    for curve in curves:
        ls = _MPL_LINESTYLES.get(curve.linestyle, curve.linestyle)
        ax.plot(
            curve.po2,
            curve.so2,
            color=curve.color,
            linestyle=ls,
            linewidth=curve.linewidth,
            label=curve.label,
        )
        if show_p50 and 0.0 <= curve.p50 <= po2_max:
            ax.axvline(
                x=curve.p50,
                color=curve.color,
                linestyle="--",
                linewidth=1.0,
                alpha=0.85,
            )
            if show_p50_labels:
                ax.annotate(
                    f"P50 = {curve.p50:.2f} mmHg",
                    xy=(curve.p50, y_half),
                    xytext=(6, 0),
                    textcoords="offset points",
                    fontsize=9.5,
                    color=curve.color,
                    va="center",
                )

    _configure_odc_axes(
        ax,
        po2_max=po2_max,
        as_percent=as_percent,
        title=title,
        grid=grid,
    )

    if show_legend and len(curves) > 0:
        ax.legend(frameon=False, loc="lower right", fontsize=10)

    fig.tight_layout()
    return fig, ax


def plot_odc_shift_mpl(
    shift_data: ODCShiftData,
    *,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.0, 4.3),
    show_p50: bool = True,
    show_arrow: bool = True,
    show_delta_p50: bool = True,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    title: str | None = None,
    grid: bool = False,
) -> tuple[Any, Any]:
    """Render a baseline vs. shifted ODC comparison with shift arrow in Matplotlib.

    Returns
    -------
    tuple[Figure, Axes]
        The Matplotlib figure and axes objects.
    """
    fig, ax = plot_odc_mpl(
        [shift_data.baseline, shift_data.shifted],
        ax=ax,
        figsize=figsize,
        show_p50=show_p50,
        show_p50_labels=False,
        show_legend=show_legend,
        as_percent=as_percent,
        po2_max=po2_max,
        title=title,
        grid=grid,
    )

    base_p50 = shift_data.baseline.p50
    shift_p50 = shift_data.shifted.p50
    arrow_y = shift_data.arrow_y

    if show_arrow and not np.isclose(base_p50, shift_p50, atol=1e-3):
        ax.annotate(
            "",
            xy=(shift_p50, arrow_y),
            xytext=(base_p50, arrow_y),
            arrowprops={
                "arrowstyle": "->",
                "color": shift_data.shifted.color,
                "lw": 1.75,
                "mutation_scale": 14,
            },
        )

    if show_delta_p50:
        sign = "+" if shift_data.delta_p50 >= 0 else ""
        text_x = max(base_p50, shift_p50) + 0.03 * po2_max
        text_x = min(text_x, 0.70 * po2_max)
        ax.text(
            text_x,
            arrow_y,
            (
                f"P50 = {shift_p50:.2f} mmHg\n"
                f"(ΔP50 = {sign}{shift_data.delta_p50:.2f} mmHg)"
            ),
            color=shift_data.shifted.color,
            fontsize=10,
            fontweight="bold",
            va="center",
        )

    fig.tight_layout()
    return fig, ax


def plot_capillary_profile_mpl(
    profile: CapillaryProfileResult,
    *,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.5, 4.5),
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = False,
) -> tuple[Any, Any]:
    """Plot capillary :math:`P_{\\text{O}_2}` and :math:`S_{\\text{O}_2}`
    offloading profiles along normalized capillary position using Matplotlib.

    Returns
    -------
    tuple[Figure, Axes]
        The Matplotlib figure and primary (left :math:`P_{\\text{O}_2}`) axes.
        The secondary :math:`S_{\\text{O}_2}` twin axes is attached to ``fig``
        (accessible as ``fig.axes[1]``).
    """
    validate_capillary_profile(profile)
    plt = require_matplotlib()

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    po2_color = DEFAULT_PALETTE[0]
    so2_color = DEFAULT_PALETTE[1]

    so2_vals = profile.so2 * 100.0 if as_percent else profile.so2
    so2_label = (
        "Oxygen saturation (%)" if as_percent else "Oxygen saturation (fraction)"
    )

    line_po2 = ax.plot(
        profile.fractional_distance,
        profile.po2_mmhg,
        color=po2_color,
        linewidth=2.0,
        label="PO2 (mmHg)",
    )
    _apply_journal_style(
        ax,
        xlabel="Normalized capillary position (x / L)",
        ylabel="Capillary PO2 (mmHg)",
        title=title,
        grid=grid,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)

    ax_so2 = ax.twinx()
    line_so2 = ax_so2.plot(
        profile.fractional_distance,
        so2_vals,
        color=so2_color,
        linestyle="--",
        linewidth=2.0,
        label=so2_label,
    )
    ax_so2.spines["top"].set_visible(False)
    ax_so2.spines["right"].set_color(so2_color)
    ax_so2.spines["right"].set_linewidth(0.8)
    ax_so2.tick_params(axis="y", colors=so2_color, labelsize=11, width=0.8)
    ax_so2.set_ylabel(
        so2_label, fontsize=12, fontweight="bold", color=so2_color, labelpad=6
    )
    ax_so2.set_ylim(0.0, 100.0 if as_percent else 1.0)

    if show_legend:
        lines = line_po2 + line_so2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, frameon=False, loc="lower left", fontsize=10)

    fig.tight_layout()
    return fig, ax


def save_publication_figure(
    fig: Any,
    path: str | Path,
    *,
    dpi: int = 320,
    transparent: bool = False,
) -> Path:
    """Export a Matplotlib figure at publication quality (SVG, PDF, PNG, EPS).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    path : str or Path
        Output file path; format is inferred from the file extension
        (e.g., ``.svg``, ``.pdf``, ``.png``).
    dpi : int, default 320
        Resolution in dots per inch (matches standard journal requirements).
    transparent : bool, default False
        Whether to export with a transparent background.

    Returns
    -------
    Path
        Resolved path of the saved figure.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=dpi,
        bbox_inches="tight",
        transparent=transparent,
    )
    return out_path
