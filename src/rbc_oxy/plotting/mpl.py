"""Publication-ready Matplotlib plotting backend for ``rbc-oxy``.

Styled after the ``theme_rbc3`` and ``plot_hill`` conventions from
Chatzinikolaou et al. (2024): clean black left/bottom axes, removed top/right
spines, zero axis padding on ``[0, 100]`` ODC panels, dashed vertical
:math:`P_{50}` reference lines, and directional shift arrows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rbc_oxy.capillary.coupled import CoupledCapillaryResult
from rbc_oxy.capillary.cth import CTHResult, gamma_transit_time_pdf
from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.nirs.forward import NIRSForwardResult
from rbc_oxy.nirs.occlusion import ArterialOcclusionNIRSResult
from rbc_oxy.plotting._common import (
    DEFAULT_PALETTE,
    ODCCurveData,
    ODCPanelSpec,
    ODCShiftData,
    normalize_cth_results,
    normalize_nirs_forward_results,
    normalize_nirs_occlusion_results,
    normalize_odc_panels,
    normalize_wagner_results,
    require_matplotlib,
    validate_capillary_profile,
    validate_coupled_capillary,
    validate_vo2_unit,
)
from rbc_oxy.transport.vo2 import WagnerResult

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


def plot_odc_panel_mpl(
    panels: Sequence[ODCPanelSpec | ODCShiftData],
    *,
    figsize: tuple[float, float] = (10.5, 7.5),
    show_p50: bool = True,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    suptitle: str | None = None,
    grid: bool = False,
) -> tuple[Any, Any]:
    """Render a 2x2 publication panel grid of ODC shifts in Matplotlib.

    Returns
    -------
    tuple[Figure, ndarray[Axes]]
        The Matplotlib figure and 2x2 array of Axes objects.
    """
    specs = normalize_odc_panels(panels)
    plt = require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    flat_axes = axes.ravel()

    for idx, spec in enumerate(specs):
        ax = flat_axes[idx]
        plot_odc_shift_mpl(
            spec.shift_data,
            ax=ax,
            show_p50=show_p50,
            show_arrow=spec.show_arrow,
            show_delta_p50=spec.show_delta_p50,
            show_legend=show_legend,
            as_percent=as_percent,
            po2_max=po2_max,
            title=spec.title,
            grid=grid,
        )
        if spec.tag:
            ax.text(
                -0.12,
                1.05,
                spec.tag,
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
                color="black",
                va="bottom",
                ha="left",
            )

    for unused in range(len(specs), 4):
        flat_axes[unused].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold", color="black")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    else:
        fig.tight_layout()
    return fig, axes


def plot_wagner_diagram_mpl(
    results: WagnerResult | Sequence[WagnerResult] | Mapping[str, WagnerResult],
    *,
    vo2_unit: str = "l_min",
    show_intersection: bool = True,
    show_annotations: bool = True,
    show_legend: bool = True,
    colors: Sequence[str] | None = None,
    title: str | None = None,
    grid: bool = False,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.5, 4.8),
) -> tuple[Any, Any]:
    """Render a Wagner (1996) convective-diffusive O2 transport diagram.

    Plots convective O2 delivery curves (solid) and diffusive O2 transfer lines
    (dashed) against venous/capillary PO2 (mmHg) with equilibrium VO2max
    intersection markers.

    Returns
    -------
    tuple[Figure, Axes]
        The Matplotlib figure and axes objects.
    """
    labeled = normalize_wagner_results(results)
    unit_norm = validate_vo2_unit(vo2_unit)
    scale = 1.0 / 1000.0 if unit_norm == "l_min" else 1.0
    ylabel = "VO2 (L O2 / min)" if unit_norm == "l_min" else "VO2 (mL O2 / min)"

    plt = require_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    palette = tuple(colors) if colors is not None else DEFAULT_PALETTE
    max_po2 = 0.0
    max_y = 0.0

    for i, (label, res) in enumerate(labeled):
        color = palette[i % len(palette)]
        conv_y = res.convective_vo2_ml_min * scale
        diff_y = res.diffusive_vo2_ml_min * scale

        ax.plot(
            res.pvo2_grid_mmhg,
            conv_y,
            color=color,
            linestyle="-",
            linewidth=2.0,
            label=f"{label} (Convective)",
        )
        ax.plot(
            res.pvo2_grid_mmhg,
            diff_y,
            color=color,
            linestyle="--",
            linewidth=2.0,
            label=f"{label} (Diffusive)",
        )

        vo2_star = res.vo2max_ml_min * scale
        if show_intersection:
            ax.scatter(
                [res.pvo2_mmhg],
                [vo2_star],
                color=color,
                s=48,
                zorder=5,
            )
            if show_annotations:
                ax.annotate(
                    f"VO2max={vo2_star:.2f}, PvO2={res.pvo2_mmhg:.1f}",
                    xy=(res.pvo2_mmhg, vo2_star),
                    xytext=(6, 8),
                    textcoords="offset points",
                    fontsize=9.0,
                    fontweight="bold",
                    color=color,
                )

        max_po2 = max(max_po2, float(np.max(res.pvo2_grid_mmhg)))
        max_y = max(max_y, float(np.max(conv_y)), float(np.max(diff_y)), vo2_star)

    _apply_journal_style(
        ax,
        xlabel="Venous / capillary PO2 (mmHg)",
        ylabel=ylabel,
        title=title,
        grid=grid,
    )
    ax.set_xlim(0.0, max_po2 if max_po2 > 0.0 else 100.0)
    ax.set_ylim(0.0, max_y * 1.12 if max_y > 0.0 else 1.0)

    if show_legend:
        ax.legend(frameon=False, loc="upper right", fontsize=9.0)

    fig.tight_layout()
    return fig, ax


def plot_coupled_capillary_mpl(
    profile: CoupledCapillaryResult,
    *,
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = False,
    figsize: tuple[float, float] = (10.0, 6.5),
) -> tuple[Any, Any]:
    """Render a 2x2 coupled O2-CO2-pH capillary transit figure in Matplotlib.

    Returns
    -------
    tuple[Figure, ndarray[Axes]]
        The Matplotlib figure and 2x2 array of primary Axes objects.
    """
    validate_coupled_capillary(profile)
    plt = require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    x = profile.fractional_distance
    c0, c1 = DEFAULT_PALETTE[0], DEFAULT_PALETTE[1]
    c2, c3 = DEFAULT_PALETTE[2], DEFAULT_PALETTE[3]

    # [0, 0]: PO2 and PCO2 (mmHg)
    ax00 = axes[0, 0]
    ax00.plot(x, profile.po2_mmhg, color=c0, linewidth=2.0, label="PO2 (mmHg)")
    ax00.plot(
        x,
        profile.pco2_mmhg,
        color=c1,
        linestyle="--",
        linewidth=2.0,
        label="PCO2 (mmHg)",
    )
    _apply_journal_style(
        ax00,
        xlabel="Normalized capillary position (x / L)",
        ylabel="Partial pressure (mmHg)",
        title="Gas Partial Pressures",
        grid=grid,
    )
    ax00.set_xlim(0.0, 1.0)
    ax00.set_ylim(bottom=0.0)
    if show_legend:
        ax00.legend(frameon=False, loc="best", fontsize=9.5)

    # [0, 1]: SO2 and SHbCO2 (% or fraction)
    ax01 = axes[0, 1]
    scale = 100.0 if as_percent else 1.0
    sat_unit = "%" if as_percent else "fraction"
    ax01.plot(
        x, profile.so2 * scale, color=c0, linewidth=2.0, label=f"SO2 ({sat_unit})"
    )
    ax01.plot(
        x,
        profile.shbco2 * scale,
        color=c1,
        linestyle="--",
        linewidth=2.0,
        label=f"SHbCO2 ({sat_unit})",
    )
    _apply_journal_style(
        ax01,
        xlabel="Normalized capillary position (x / L)",
        ylabel=f"Hemoglobin saturation ({sat_unit})",
        title="Hemoglobin O2 & Carbamino Saturation",
        grid=grid,
    )
    ax01.set_xlim(0.0, 1.0)
    ax01.set_ylim(0.0, 100.0 if as_percent else 1.0)
    if show_legend:
        ax01.legend(frameon=False, loc="best", fontsize=9.5)

    # [1, 0]: Dynamic plasma pH (left) & P50 (right twin)
    ax10 = axes[1, 0]
    ln_ph = ax10.plot(
        x, profile.ph_plasma, color=c2, linewidth=2.0, label="Plasma pH"
    )
    _apply_journal_style(
        ax10,
        xlabel="Normalized capillary position (x / L)",
        ylabel="Plasma pH",
        title="Bohr Shift & Acid-Base Profile",
        grid=grid,
    )
    ax10.set_xlim(0.0, 1.0)

    ax10_r = ax10.twinx()
    ln_p50 = ax10_r.plot(
        x, profile.p50_mmhg, color=c1, linestyle="--", linewidth=2.0, label="P50 (mmHg)"
    )
    ax10_r.spines["top"].set_visible(False)
    ax10_r.spines["right"].set_color(c1)
    ax10_r.spines["right"].set_linewidth(0.8)
    ax10_r.tick_params(axis="y", colors=c1, labelsize=11, width=0.8)
    ax10_r.set_ylabel(
        "P50 (mmHg)", fontsize=12, fontweight="bold", color=c1, labelpad=6
    )
    if show_legend:
        lines = ln_ph + ln_p50
        ax10.legend(
            lines,
            [ln.get_label() for ln in lines],
            frameon=False,
            loc="best",
            fontsize=9.5,
        )

    # [1, 1]: Blood O2 content (left) & CO2 content (right twin)
    ax11 = axes[1, 1]
    ln_o2 = ax11.plot(
        x,
        profile.o2_content_ml_dl,
        color=c0,
        linewidth=2.0,
        label="O2 content (mL O2/dL)",
    )
    _apply_journal_style(
        ax11,
        xlabel="Normalized capillary position (x / L)",
        ylabel="Blood O2 content (mL O2 / dL)",
        title="Total Blood Gas Contents",
        grid=grid,
    )
    ax11.set_xlim(0.0, 1.0)

    ax11_r = ax11.twinx()
    ln_co2 = ax11_r.plot(
        x,
        profile.co2_content_ml_dl,
        color=c3,
        linestyle="--",
        linewidth=2.0,
        label="CO2 content (mL CO2/dL)",
    )
    ax11_r.spines["top"].set_visible(False)
    ax11_r.spines["right"].set_color(c3)
    ax11_r.spines["right"].set_linewidth(0.8)
    ax11_r.tick_params(axis="y", colors=c3, labelsize=11, width=0.8)
    ax11_r.set_ylabel(
        "Blood CO2 content (mL CO2 / dL)",
        fontsize=12,
        fontweight="bold",
        color=c3,
        labelpad=6,
    )
    if show_legend:
        lines = ln_o2 + ln_co2
        ax11.legend(
            lines,
            [ln.get_label() for ln in lines],
            frameon=False,
            loc="best",
            fontsize=9.5,
        )

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", color="black")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    else:
        fig.tight_layout()
    return fig, axes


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


def plot_cth_extraction_mpl(
    results: CTHResult | Sequence[CTHResult] | Mapping[str, CTHResult],
    *,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = False,
    figsize: tuple[float, float] = (10.2, 4.4),
) -> tuple[Any, Any]:
    """Render Gamma CTH transit-time distribution and OER penalty with Matplotlib."""
    items = normalize_cth_results(results)
    plt = require_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    ax_pdf, ax_oer = axes[0], axes[1]

    c0, c1 = DEFAULT_PALETTE[0], DEFAULT_PALETTE[1]
    palette = DEFAULT_PALETTE

    if len(items) == 1:
        _, res = items[0]
        if res.cth_s > 0.0 and np.all(np.isfinite(res.pdf_values)):
            tau_max = max(float(res.tau_nodes_s[-1]), res.mtt_s + 3.0 * res.cth_s)
            tau_grid = np.linspace(1e-4, tau_max, 300, dtype=np.float64)
            pdf_grid = np.asarray(
                gamma_transit_time_pdf(tau_grid, mtt_s=res.mtt_s, cth_s=res.cth_s),
                dtype=np.float64,
            )
            ax_pdf.plot(
                tau_grid,
                pdf_grid,
                color=c0,
                linewidth=2.2,
                label="Transit-time PDF h(τ)",
            )
            ax_pdf.fill_between(tau_grid, 0.0, pdf_grid, color=c0, alpha=0.12)
        else:
            ax_pdf.axvline(
                res.mtt_s,
                color=c0,
                linewidth=2.4,
                label=f"Homogeneous τ={res.mtt_s:.2f} s",
            )
        ax_pdf.axvline(
            res.mtt_s,
            color="black",
            linestyle=":",
            linewidth=1.2,
            label=f"MTT={res.mtt_s:.2f} s",
        )
        _apply_journal_style(
            ax_pdf,
            xlabel="Capillary transit time τ (s)",
            ylabel="Probability density h(τ) (s⁻¹)",
            title="Gamma Transit-Time Distribution",
            grid=grid,
        )
        ax_pdf_r = ax_pdf.twinx()
        ln_s = ax_pdf_r.plot(
            res.tau_nodes_s,
            res.exit_so2 * 100.0,
            color=c1,
            linestyle="--",
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            label="Exit SO2 (%)",
        )
        ax_pdf_r.spines["top"].set_visible(False)
        ax_pdf_r.spines["right"].set_color(c1)
        ax_pdf_r.tick_params(axis="y", colors=c1, labelsize=10)
        ax_pdf_r.set_ylabel("Exit SO2 (%)", fontsize=11, fontweight="bold", color=c1)
        ax_pdf_r.set_ylim(0.0, 100.0)
        if show_legend:
            h1, l1 = ax_pdf.get_legend_handles_labels()
            h2, l2 = ln_s, [ln.get_label() for ln in ln_s]
            ax_pdf.legend(h1 + h2, l1 + l2, frameon=False, loc="best", fontsize=8.5)

        bars = ["Homogeneous\n(CTH=0)", f"CTH={res.cth_s:.2f} s\n(CV={res.cv:.2f})"]
        vals = [res.oer_homogeneous * 100.0, res.oer_effective * 100.0]
        ax_oer.bar(
            bars, vals, color=[c0, c1], width=0.52, edgecolor="black", linewidth=0.8
        )
        _apply_journal_style(
            ax_oer,
            xlabel="Microvascular flow regime",
            ylabel="Oxygen extraction ratio (%)",
            title="CTH Functional Shunting Penalty",
            grid=grid,
        )
        ax_oer.set_ylim(0.0, max(vals) * 1.25 if max(vals) > 0.0 else 100.0)
        ax_oer.annotate(
            f"ΔOER = {-res.extraction_penalty * 100.0:+.2f}%\n"
            f"({-res.relative_extraction_penalty_pct:+.1f}% rel.)",
            xy=(1, vals[1]),
            xytext=(0.55, max(vals) * 1.07 if max(vals) > 0.0 else 50.0),
            fontsize=9.5,
            fontweight="bold",
            color=c1,
        )
    else:
        cth_vals: list[float] = []
        oer_eff_vals: list[float] = []
        oer_hom_ref = items[0][1].oer_homogeneous * 100.0
        for idx, (lbl, res) in enumerate(items):
            col = palette[idx % len(palette)]
            if res.cth_s > 0.0 and np.all(np.isfinite(res.pdf_values)):
                tau_max = max(float(res.tau_nodes_s[-1]), res.mtt_s + 3.0 * res.cth_s)
                tau_grid = np.linspace(1e-4, tau_max, 300, dtype=np.float64)
                pdf_grid = np.asarray(
                    gamma_transit_time_pdf(tau_grid, mtt_s=res.mtt_s, cth_s=res.cth_s),
                    dtype=np.float64,
                )
                ax_pdf.plot(tau_grid, pdf_grid, color=col, linewidth=2.0, label=lbl)
            else:
                ax_pdf.axvline(
                    res.mtt_s, color=col, linestyle="--", linewidth=2.0, label=lbl
                )
            cth_vals.append(res.cth_s)
            oer_eff_vals.append(res.oer_effective * 100.0)

        _apply_journal_style(
            ax_pdf,
            xlabel="Capillary transit time τ (s)",
            ylabel="Probability density h(τ) (s⁻¹)",
            title="Gamma Transit-Time Distributions",
            grid=grid,
        )
        if show_legend:
            ax_pdf.legend(frameon=False, loc="best", fontsize=8.5)

        order = np.argsort(cth_vals)
        cth_sorted = np.asarray(cth_vals, dtype=np.float64)[order]
        oer_sorted = np.asarray(oer_eff_vals, dtype=np.float64)[order]
        ax_oer.plot(
            cth_sorted,
            oer_sorted,
            color=c1,
            marker="o",
            linewidth=2.2,
            label="Flow-weighted OER",
        )
        ax_oer.axhline(
            oer_hom_ref,
            color=c0,
            linestyle="--",
            linewidth=1.5,
            label=f"Homogeneous limit ({oer_hom_ref:.1f}%)",
        )
        _apply_journal_style(
            ax_oer,
            xlabel="CTH (SD of transit time, s)",
            ylabel="Oxygen extraction ratio (%)",
            title="OER Decline vs. Transit-Time Heterogeneity",
            grid=grid,
        )
        if show_legend:
            ax_oer.legend(frameon=False, loc="best", fontsize=8.5)

    if title:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", color="black")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    else:
        fig.tight_layout()
    return fig, axes


def plot_nirs_occlusion_mpl(
    results: ArterialOcclusionNIRSResult
    | Sequence[ArterialOcclusionNIRSResult]
    | Mapping[str, ArterialOcclusionNIRSResult],
    *,
    show_components: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = False,
    figsize: tuple[float, float] = (10.2, 4.4),
) -> tuple[Any, Any]:
    """Render zero-flow arterial occlusion CW-NIRS trajectories with Matplotlib."""
    items = normalize_nirs_occlusion_results(results)
    plt = require_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    ax_deoxy, ax_tsi = axes[0], axes[1]
    palette = DEFAULT_PALETTE

    if len(items) == 1:
        _, res = items[0]
        t = res.time_s
        ax_deoxy.plot(
            t,
            res.delta_deoxy_heme_um,
            color=palette[0],
            linewidth=2.3,
            label="ΔDeoxy-Heme (Hb+Mb)",
        )
        if show_components:
            ax_deoxy.plot(
                t,
                res.delta_hhb_um,
                color=palette[1],
                linestyle="--",
                linewidth=1.9,
                label="ΔHHb (capillary Hb)",
            )
            delta_hmb = res.hmb_um - res.hmb_um[0]
            ax_deoxy.plot(
                t,
                delta_hmb,
                color=palette[2],
                linestyle=":",
                linewidth=1.9,
                label="ΔHMb (tissue Mb)",
            )
        ax_tsi.plot(t, res.tsi_pct, color=palette[1], linewidth=2.3, label="TSI (%)")
    else:
        for idx, (lbl, res) in enumerate(items):
            col = palette[idx % len(palette)]
            t = res.time_s
            ax_deoxy.plot(
                t,
                res.delta_deoxy_heme_um,
                color=col,
                linewidth=2.1,
                label=f"{lbl} (Hb+Mb)",
            )
            if show_components:
                ax_deoxy.plot(
                    t,
                    res.delta_hhb_um,
                    color=col,
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.85,
                    label=f"{lbl} (ΔHHb)",
                )
            ax_tsi.plot(t, res.tsi_pct, color=col, linewidth=2.1, label=lbl)

    _apply_journal_style(
        ax_deoxy,
        xlabel="Occlusion time (s)",
        ylabel="ΔDeoxy-heme concentration (µM)",
        title="Arterial Occlusion Deoxy-Heme Kinetics",
        grid=grid,
    )
    ax_deoxy.set_xlim(left=0.0)
    if show_legend:
        ax_deoxy.legend(frameon=False, loc="best", fontsize=8.5)

    _apply_journal_style(
        ax_tsi,
        xlabel="Occlusion time (s)",
        ylabel="Tissue Saturation Index (%)",
        title="Muscle TSI% Desaturation Trajectory",
        grid=grid,
    )
    ax_tsi.set_xlim(left=0.0)
    ax_tsi.set_ylim(0.0, 100.0)
    if show_legend:
        ax_tsi.legend(frameon=False, loc="best", fontsize=8.5)

    if title:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", color="black")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    else:
        fig.tight_layout()
    return fig, axes


def plot_nirs_decomposition_mpl(
    results: NIRSForwardResult
    | Sequence[NIRSForwardResult]
    | Mapping[str, NIRSForwardResult],
    *,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = False,
    figsize: tuple[float, float] = (7.6, 4.6),
) -> tuple[Any, Any]:
    """Render stacked CW-NIRS Hb + Mb heme decomposition bar chart with Matplotlib."""
    items = normalize_nirs_forward_results(results)
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)

    labels = [lbl for lbl, _ in items]
    x = np.arange(len(items), dtype=np.float64)
    o2hb = np.array([r.o2hb_um for _, r in items], dtype=np.float64)
    hhb = np.array([r.hhb_um for _, r in items], dtype=np.float64)
    o2mb = np.array([r.o2mb_um for _, r in items], dtype=np.float64)
    hmb = np.array([r.hmb_um for _, r in items], dtype=np.float64)

    width = 0.55 if len(items) > 1 else 0.38
    b1 = o2hb
    b2 = b1 + hhb
    b3 = b2 + o2mb

    ax.bar(x, o2hb, width=width, color="#D55E00", label="O2Hb (Hb)")
    ax.bar(x, hhb, width=width, bottom=b1, color="#5E3C99", label="HHb (Hb)")
    ax.bar(
        x,
        o2mb,
        width=width,
        bottom=b2,
        color="#E66101",
        hatch="//",
        edgecolor="white",
        label="O2Mb (Mb)",
    )
    ax.bar(
        x,
        hmb,
        width=width,
        bottom=b3,
        color="#0072B2",
        hatch="//",
        edgecolor="white",
        label="HMb (Mb)",
    )

    totals = b3 + hmb
    for idx, (_, res) in enumerate(items):
        ax.text(
            x[idx],
            totals[idx] * 1.02 if totals[idx] > 0.0 else 1.0,
            f"TSI {res.tsi_pct:.1f}%\n(Hb {res.hb_signal_fraction * 100:.0f}% / "
            f"Mb {res.mb_signal_fraction * 100:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="black",
        )

    _apply_journal_style(
        ax,
        xlabel="Condition",
        ylabel="Heme-equivalent concentration (µM)",
        title=title or "CW-NIRS Hb + Mb Chromophore Decomposition",
        grid=grid,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if np.max(totals) > 0.0:
        ax.set_ylim(0.0, float(np.max(totals)) * 1.18)
    if show_legend:
        ax.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=2)

    fig.tight_layout()
    return fig, ax
