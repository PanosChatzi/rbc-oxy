"""Dual-backend plotting engine (Matplotlib & Plotly) for ``rbc-oxy``.

Every public plotting function accepts ``backend="matplotlib"`` (returning
``(fig, ax)`` for publication-ready static figures) or ``backend="plotly"``
(returning an interactive ``plotly.graph_objects.Figure``).

Plotting libraries are imported lazily so ``import rbc_oxy`` always works
even when optional visualization dependencies are not installed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rbc_oxy.capillary.coupled import CoupledCapillaryResult
from rbc_oxy.capillary.cth import CTHResult
from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.constants import STANDARD_HILL_N, PhysiologicalState
from rbc_oxy.nirs.forward import NIRSForwardResult
from rbc_oxy.nirs.occlusion import ArterialOcclusionNIRSResult
from rbc_oxy.plotting._common import (
    DEFAULT_PALETTE,
    DEFAULT_PO2_MAX,
    DEFAULT_PO2_POINTS,
    ODCCurveData,
    ODCPanelSpec,
    ODCShiftData,
    prepare_odc_curve,
    prepare_odc_curves,
    prepare_odc_shift,
    validate_backend,
)
from rbc_oxy.plotting.mpl import (
    plot_capillary_profile_mpl,
    plot_coupled_capillary_mpl,
    plot_cth_extraction_mpl,
    plot_nirs_decomposition_mpl,
    plot_nirs_occlusion_mpl,
    plot_odc_mpl,
    plot_odc_panel_mpl,
    plot_odc_shift_mpl,
    plot_wagner_diagram_mpl,
    save_publication_figure,
)
from rbc_oxy.plotting.plotly import (
    plot_capillary_profile_plotly,
    plot_coupled_capillary_plotly,
    plot_cth_extraction_plotly,
    plot_nirs_decomposition_plotly,
    plot_nirs_occlusion_plotly,
    plot_odc_panel_plotly,
    plot_odc_plotly,
    plot_odc_shift_plotly,
    plot_wagner_diagram_plotly,
)
from rbc_oxy.transport.vo2 import WagnerResult


def plot_odc(
    states: PhysiologicalState
    | Sequence[PhysiologicalState]
    | Mapping[str, PhysiologicalState]
    | None = None,
    *,
    backend: str = "matplotlib",
    model: str = "dash",
    po2_max: float = DEFAULT_PO2_MAX,
    n_points: int = DEFAULT_PO2_POINTS,
    as_percent: bool = True,
    show_p50: bool = True,
    show_p50_labels: bool = False,
    show_legend: bool = True,
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    linewidth: float = 2.0,
    title: str | None = None,
    grid: bool | None = None,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.0, 4.3),
    p50: float | Sequence[float] | None = None,
    n: float = STANDARD_HILL_N,
    dynamic_n: bool = False,
    **model_kwargs: Any,
) -> Any:
    """Plot one or more oxygen-hemoglobin dissociation curves (ODCs).

    Parameters
    ----------
    states : PhysiologicalState, Sequence, Mapping, or None, optional
        One or more physiological states to plot. Passing a ``dict`` (e.g.,
        ``{"Rest": rest_state, "Exercise": ex_state}``) uses keys as legend
        labels. Defaults to :data:`STANDARD_STATE`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    model : {"dash", "hill", "severinghaus", "kelman", "adair"}, default "dash"
        Dissociation model.
    po2_max : float, default 100.0
        Upper limit of :math:`P_{\\text{O}_2}` axis in ``mmHg``.
    n_points : int, default 201
        Number of curve evaluation points.
    as_percent : bool, default True
        Plot :math:`S_{\\text{O}_2}` as percentage (0–100%) if ``True``, or
        fraction (0–1) if ``False``.
    show_p50 : bool, default True
        Draw dashed vertical reference lines at each curve's :math:`P_{50}`.
    show_p50_labels : bool, default False
        Annotate each vertical :math:`P_{50}` line with its numeric value.
    show_legend : bool, default True
        Display legend.
    colors : Sequence[str], optional
        Custom color cycle (defaults to black/red publication palette).
    linestyles : Sequence[str], optional
        Custom line style cycle (e.g., ``("solid", "dashed")``).
    linewidth : float, default 2.0
        Curve line width in points.
    title : str, optional
        Optional plot title.
    grid : bool, optional
        Show background gridlines (defaults to ``False`` for Matplotlib
        publication styling, ``True`` for Plotly).
    ax : matplotlib.axes.Axes, optional
        Existing Matplotlib axes to draw onto (ignored for Plotly).
    figsize : tuple[float, float], default (7.0, 4.3)
        Figure size in inches for Matplotlib (ignored for Plotly).
    p50 : float or Sequence[float], optional
        :math:`P_{50}` value(s) in ``mmHg`` when ``model="hill"``.
    n : float, default 2.7
        Hill cooperativity coefficient when ``model="hill"``.
    dynamic_n : bool, default False
        Use variable Hill coefficient when ``model="hill"``.
    **model_kwargs
        Additional keyword arguments passed to the Dash equilibrium solver.

    Returns
    -------
    tuple[Figure, Axes] or plotly.graph_objects.Figure
        ``(fig, ax)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    curves = prepare_odc_curves(
        states,
        model=model,
        po2_max=po2_max,
        n_points=n_points,
        as_percent=as_percent,
        colors=colors,
        linestyles=linestyles,
        linewidth=linewidth,
        p50=p50,
        n=n,
        dynamic_n=dynamic_n,
        **model_kwargs,
    )

    if backend_norm == "matplotlib":
        return plot_odc_mpl(
            curves,
            ax=ax,
            figsize=figsize,
            show_p50=show_p50,
            show_p50_labels=show_p50_labels,
            show_legend=show_legend,
            as_percent=as_percent,
            po2_max=po2_max,
            title=title,
            grid=False if grid is None else grid,
        )

    return plot_odc_plotly(
        curves,
        show_p50=show_p50,
        show_p50_labels=show_p50_labels,
        show_legend=show_legend,
        as_percent=as_percent,
        po2_max=po2_max,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_odc_shift(
    baseline: PhysiologicalState | None = None,
    shifted: PhysiologicalState | None = None,
    *,
    backend: str = "matplotlib",
    model: str = "dash",
    po2_max: float = DEFAULT_PO2_MAX,
    n_points: int = DEFAULT_PO2_POINTS,
    as_percent: bool = True,
    baseline_label: str = "Baseline",
    shifted_label: str = "Shifted",
    baseline_color: str = DEFAULT_PALETTE[0],
    shifted_color: str = DEFAULT_PALETTE[1],
    baseline_linestyle: str = "solid",
    shifted_linestyle: str = "solid",
    linewidth: float = 2.0,
    show_p50: bool = True,
    show_arrow: bool = True,
    show_delta_p50: bool = True,
    show_legend: bool = True,
    arrow_y: float | None = None,
    title: str | None = None,
    grid: bool | None = None,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.0, 4.3),
    p50_baseline: float | None = None,
    p50_shifted: float | None = None,
    n: float = STANDARD_HILL_N,
    dynamic_n: bool = False,
    **model_kwargs: Any,
) -> Any:
    """Plot a baseline vs. shifted ODC with :math:`P_{50}` shift arrow.

    Mirrors ``plot_hill()`` and the ODC comparison panels in
    Chatzinikolaou et al. (2024). Supports ``model`` in
    ``{"dash", "hill", "severinghaus", "kelman", "adair"}``.

    Returns
    -------
    tuple[Figure, Axes] or plotly.graph_objects.Figure
        ``(fig, ax)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    shift_data = prepare_odc_shift(
        baseline=baseline,
        shifted=shifted,
        model=model,
        po2_max=po2_max,
        n_points=n_points,
        as_percent=as_percent,
        baseline_label=baseline_label,
        shifted_label=shifted_label,
        baseline_color=baseline_color,
        shifted_color=shifted_color,
        baseline_linestyle=baseline_linestyle,
        shifted_linestyle=shifted_linestyle,
        linewidth=linewidth,
        arrow_y=arrow_y,
        p50_baseline=p50_baseline,
        p50_shifted=p50_shifted,
        n=n,
        dynamic_n=dynamic_n,
        **model_kwargs,
    )

    if backend_norm == "matplotlib":
        return plot_odc_shift_mpl(
            shift_data,
            ax=ax,
            figsize=figsize,
            show_p50=show_p50,
            show_arrow=show_arrow,
            show_delta_p50=show_delta_p50,
            show_legend=show_legend,
            as_percent=as_percent,
            po2_max=po2_max,
            title=title,
            grid=False if grid is None else grid,
        )

    return plot_odc_shift_plotly(
        shift_data,
        show_p50=show_p50,
        show_arrow=show_arrow,
        show_delta_p50=show_delta_p50,
        show_legend=show_legend,
        as_percent=as_percent,
        po2_max=po2_max,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_capillary_profile(
    profile: CapillaryProfileResult,
    *,
    backend: str = "matplotlib",
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool | None = None,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.5, 4.5),
) -> Any:
    """Plot capillary :math:`P_{\\text{O}_2}` and :math:`S_{\\text{O}_2}`
    offloading profiles along normalized capillary position.

    Parameters
    ----------
    profile : CapillaryProfileResult
        Result returned by :func:`rbc_oxy.simulate_capillary_offloading`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    as_percent : bool, default True
        Display :math:`S_{\\text{O}_2}` in ``%`` (0–100) if ``True``, or
        fraction ``[0, 1]`` if ``False``.
    show_legend : bool, default True
        Display legend.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    ax : matplotlib.axes.Axes, optional
        Existing Matplotlib axes to draw onto (ignored for Plotly).
    figsize : tuple[float, float], default (7.5, 4.5)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, Axes] or plotly.graph_objects.Figure
        ``(fig, ax)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_capillary_profile_mpl(
            profile,
            ax=ax,
            figsize=figsize,
            as_percent=as_percent,
            show_legend=show_legend,
            title=title,
            grid=False if grid is None else grid,
        )

    return plot_capillary_profile_plotly(
        profile,
        as_percent=as_percent,
        show_legend=show_legend,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_odc_panel(
    panels: Sequence[ODCPanelSpec | ODCShiftData],
    *,
    backend: str = "matplotlib",
    show_p50: bool = True,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = DEFAULT_PO2_MAX,
    suptitle: str | None = None,
    grid: bool | None = None,
    figsize: tuple[float, float] = (10.5, 7.5),
) -> Any:
    """Plot a 2x2 multi-panel grid of ODC baseline-vs-shifted comparisons.

    Parameters
    ----------
    panels : Sequence[ODCPanelSpec | ODCShiftData]
        Sequence of 1 to 4 panel specifications or shift data objects.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    show_p50 : bool, default True
        Draw dashed vertical reference lines at each curve's :math:`P_{50}`.
    show_legend : bool, default True
        Display subplot legends.
    as_percent : bool, default True
        Plot :math:`S_{\\text{O}_2}` in ``%`` (0–100) if ``True``, or fraction if
        ``False``.
    po2_max : float, default 100.0
        Upper limit of :math:`P_{\\text{O}_2}` axis in ``mmHg``.
    suptitle : str, optional
        Optional overall figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    figsize : tuple[float, float], default (10.5, 7.5)
        Figure size in inches for Matplotlib (ignored for Plotly).

    Returns
    -------
    tuple[Figure, ndarray[Axes]] or plotly.graph_objects.Figure
        ``(fig, axes)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_odc_panel_mpl(
            panels,
            figsize=figsize,
            show_p50=show_p50,
            show_legend=show_legend,
            as_percent=as_percent,
            po2_max=po2_max,
            suptitle=suptitle,
            grid=False if grid is None else grid,
        )

    return plot_odc_panel_plotly(
        panels,
        show_p50=show_p50,
        show_legend=show_legend,
        as_percent=as_percent,
        po2_max=po2_max,
        suptitle=suptitle,
        grid=True if grid is None else grid,
    )


def plot_wagner_diagram(
    results: WagnerResult | Sequence[WagnerResult] | Mapping[str, WagnerResult],
    *,
    backend: str = "matplotlib",
    vo2_unit: str = "l_min",
    show_intersection: bool = True,
    show_annotations: bool = True,
    show_legend: bool = True,
    colors: Sequence[str] | None = None,
    title: str | None = None,
    grid: bool | None = None,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7.5, 4.8),
) -> Any:
    """Plot a Wagner (1996) convective-diffusive O2 transport diagram.

    Parameters
    ----------
    results : WagnerResult, Sequence[WagnerResult], or Mapping[str, WagnerResult]
        One or more results returned by :func:`rbc_oxy.wagner_vo2max`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    vo2_unit : {"l_min", "ml_min"}, default "l_min"
        Vertical axis units: ``L O2 / min`` (``"l_min"``) or
        ``mL O2 / min`` (``"ml_min"``).
    show_intersection : bool, default True
        Highlight equilibrium VO2max intersection point(s).
    show_annotations : bool, default True
        Annotate equilibrium VO2max and PvO2 (mmHg) values.
    show_legend : bool, default True
        Display legend.
    colors : Sequence[str], optional
        Custom color cycle per condition.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    ax : matplotlib.axes.Axes, optional
        Existing Matplotlib axes to draw onto (ignored for Plotly).
    figsize : tuple[float, float], default (7.5, 4.8)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, Axes] or plotly.graph_objects.Figure
        ``(fig, ax)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_wagner_diagram_mpl(
            results,
            vo2_unit=vo2_unit,
            show_intersection=show_intersection,
            show_annotations=show_annotations,
            show_legend=show_legend,
            colors=colors,
            title=title,
            grid=False if grid is None else grid,
            ax=ax,
            figsize=figsize,
        )

    return plot_wagner_diagram_plotly(
        results,
        vo2_unit=vo2_unit,
        show_intersection=show_intersection,
        show_annotations=show_annotations,
        show_legend=show_legend,
        colors=colors,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_coupled_capillary(
    profile: CoupledCapillaryResult,
    *,
    backend: str = "matplotlib",
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool | None = None,
    figsize: tuple[float, float] = (10.0, 6.5),
) -> Any:
    """Plot coupled O2-CO2-pH capillary transit profiles in a 2x2 grid.

    Parameters
    ----------
    profile : CoupledCapillaryResult
        Result returned by :func:`rbc_oxy.simulate_coupled_capillary`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    as_percent : bool, default True
        Display :math:`S_{\\text{O}_2}` and :math:`S_{\\text{HbCO}_2}` in ``%``
        (0–100) if ``True``, or fraction ``[0, 1]`` if ``False``.
    show_legend : bool, default True
        Display legends.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    figsize : tuple[float, float], default (10.0, 6.5)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, ndarray[Axes]] or plotly.graph_objects.Figure
        ``(fig, axes)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_coupled_capillary_mpl(
            profile,
            as_percent=as_percent,
            show_legend=show_legend,
            title=title,
            grid=False if grid is None else grid,
            figsize=figsize,
        )

    return plot_coupled_capillary_plotly(
        profile,
        as_percent=as_percent,
        show_legend=show_legend,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_cth_extraction(
    results: CTHResult | Sequence[CTHResult] | Mapping[str, CTHResult],
    *,
    backend: str = "matplotlib",
    show_legend: bool = True,
    title: str | None = None,
    grid: bool | None = None,
    figsize: tuple[float, float] = (10.2, 4.4),
) -> Any:
    """Plot Gamma capillary transit-time heterogeneity (CTH) and extraction penalty.

    Parameters
    ----------
    results : CTHResult, Sequence[CTHResult], or Mapping[str, CTHResult]
        One or more results returned by :func:`rbc_oxy.simulate_cth`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    show_legend : bool, default True
        Display legend.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    figsize : tuple[float, float], default (10.2, 4.4)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, ndarray[Axes]] or plotly.graph_objects.Figure
        ``(fig, axes)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_cth_extraction_mpl(
            results,
            show_legend=show_legend,
            title=title,
            grid=False if grid is None else grid,
            figsize=figsize,
        )

    return plot_cth_extraction_plotly(
        results,
        show_legend=show_legend,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_nirs_occlusion(
    results: ArterialOcclusionNIRSResult
    | Sequence[ArterialOcclusionNIRSResult]
    | Mapping[str, ArterialOcclusionNIRSResult],
    *,
    backend: str = "matplotlib",
    show_components: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool | None = None,
    figsize: tuple[float, float] = (10.2, 4.4),
) -> Any:
    """Plot zero-flow arterial occlusion CW-NIRS Hb + Mb kinetics.

    Parameters
    ----------
    results : ArterialOcclusionNIRSResult, Sequence, or Mapping
        One or more results returned by
        :func:`rbc_oxy.simulate_arterial_occlusion_nirs`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    show_components : bool, default True
        Overlay individual ``ΔHHb`` (and ``ΔHMb`` for a single trajectory).
    show_legend : bool, default True
        Display legend.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    figsize : tuple[float, float], default (10.2, 4.4)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, ndarray[Axes]] or plotly.graph_objects.Figure
        ``(fig, axes)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_nirs_occlusion_mpl(
            results,
            show_components=show_components,
            show_legend=show_legend,
            title=title,
            grid=False if grid is None else grid,
            figsize=figsize,
        )

    return plot_nirs_occlusion_plotly(
        results,
        show_components=show_components,
        show_legend=show_legend,
        title=title,
        grid=True if grid is None else grid,
    )


def plot_nirs_decomposition(
    results: NIRSForwardResult
    | Sequence[NIRSForwardResult]
    | Mapping[str, NIRSForwardResult],
    *,
    backend: str = "matplotlib",
    show_legend: bool = True,
    title: str | None = None,
    grid: bool | None = None,
    figsize: tuple[float, float] = (7.6, 4.6),
) -> Any:
    """Plot stacked CW-NIRS Hb + Mb chromophore decomposition (in uM heme).

    Parameters
    ----------
    results : NIRSForwardResult, Sequence, or Mapping
        One or more results returned by :func:`rbc_oxy.predict_nirs_from_capillary`
        or :func:`rbc_oxy.predict_nirs_from_saturations`.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Visualization backend.
    show_legend : bool, default True
        Display legend.
    title : str, optional
        Optional figure title.
    grid : bool, optional
        Show gridlines (default ``False`` for Matplotlib, ``True`` for Plotly).
    figsize : tuple[float, float], default (7.6, 4.6)
        Figure size in inches for Matplotlib.

    Returns
    -------
    tuple[Figure, Axes] or plotly.graph_objects.Figure
        ``(fig, ax)`` when ``backend="matplotlib"``; ``go.Figure`` when
        ``backend="plotly"``.
    """
    backend_norm = validate_backend(backend)
    if backend_norm == "matplotlib":
        return plot_nirs_decomposition_mpl(
            results,
            show_legend=show_legend,
            title=title,
            grid=False if grid is None else grid,
            figsize=figsize,
        )

    return plot_nirs_decomposition_plotly(
        results,
        show_legend=show_legend,
        title=title,
        grid=True if grid is None else grid,
    )


__all__ = [
    "DEFAULT_PALETTE",
    "ODCCurveData",
    "ODCPanelSpec",
    "ODCShiftData",
    "prepare_odc_curve",
    "prepare_odc_curves",
    "prepare_odc_shift",
    "plot_odc",
    "plot_odc_shift",
    "plot_odc_panel",
    "plot_capillary_profile",
    "plot_coupled_capillary",
    "plot_wagner_diagram",
    "plot_cth_extraction",
    "plot_nirs_occlusion",
    "plot_nirs_decomposition",
    "save_publication_figure",
]
