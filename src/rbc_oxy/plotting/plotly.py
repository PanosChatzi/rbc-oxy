"""Interactive Plotly plotting backend for ``rbc-oxy``.

Produces interactive ``plotly.graph_objects.Figure`` charts suitable for
Jupyter notebooks and Streamlit dashboards, with rich hover tooltips,
interactive legend toggling, :math:`P_{50}` reference lines, and shift arrows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    require_plotly,
    validate_capillary_profile,
    validate_coupled_capillary,
    validate_vo2_unit,
)
from rbc_oxy.transport.vo2 import WagnerResult

_PLOTLY_DASH: dict[str, str] = {
    "solid": "solid",
    "dashed": "dash",
    "dotted": "dot",
    "dashdot": "dashdot",
    "-": "solid",
    "--": "dash",
    ":": "dot",
    "-.": "dashdot",
}


def _configure_odc_layout(
    fig: Any,
    *,
    po2_max: float,
    as_percent: bool,
    title: str | None,
    show_legend: bool,
    grid: bool,
) -> None:
    """Apply clean scientific styling to a Plotly ODC figure."""
    y_max = 100.0 if as_percent else 1.0
    ylabel = "Oxygen saturation (%)" if as_percent else "Oxygen saturation (fraction)"

    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.02} if title else None,
        hovermode="x unified",
        showlegend=show_legend,
        legend={
            "x": 0.98,
            "y": 0.04,
            "xanchor": "right",
            "yanchor": "bottom",
            "bgcolor": "rgba(255,255,255,0.8)",
        },
        margin={"l": 65, "r": 30, "t": 50 if title else 25, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 13, "color": "black"},
    )
    fig.update_xaxes(
        title_text="Partial pressure of oxygen (mmHg)",
        range=[0.0, po2_max],
        dtick=20.0 if np.isclose(po2_max, 100.0) else None,
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=False,
        showgrid=grid,
        ticks="outside",
        tickcolor="black",
    )
    fig.update_yaxes(
        title_text=ylabel,
        range=[0.0, y_max],
        dtick=20.0 if as_percent else 0.2,
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=False,
        showgrid=grid,
        ticks="outside",
        tickcolor="black",
    )


def plot_odc_plotly(
    curves: Sequence[ODCCurveData],
    *,
    show_p50: bool = True,
    show_p50_labels: bool = False,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render one or more ODC curves with Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure.
    """
    go = require_plotly()
    fig = go.Figure()

    unit = "%" if as_percent else ""
    fmt = ".1f" if as_percent else ".3f"

    for curve in curves:
        dash = _PLOTLY_DASH.get(curve.linestyle, "solid")
        fig.add_trace(
            go.Scatter(
                x=curve.po2,
                y=curve.so2,
                mode="lines",
                name=curve.label,
                line={"color": curve.color, "width": curve.linewidth, "dash": dash},
                hovertemplate=(
                    f"<b>{curve.label}</b><br>"
                    "PO2: %{x:.1f} mmHg<br>"
                    f"SO2: %{{y:{fmt}}}{unit}<br>"
                    f"P50: {curve.p50:.2f} mmHg"
                    "<extra></extra>"
                ),
            )
        )
        if show_p50 and 0.0 <= curve.p50 <= po2_max:
            vline_kwargs: dict[str, Any] = {
                "x": curve.p50,
                "line_dash": "dash",
                "line_color": curve.color,
                "line_width": 1.2,
                "opacity": 0.85,
            }
            if show_p50_labels:
                vline_kwargs["annotation_text"] = f"P50={curve.p50:.2f}"
                vline_kwargs["annotation_position"] = "top right"
            fig.add_vline(**vline_kwargs)

    _configure_odc_layout(
        fig,
        po2_max=po2_max,
        as_percent=as_percent,
        title=title,
        show_legend=show_legend,
        grid=grid,
    )
    return fig


def plot_odc_shift_plotly(
    shift_data: ODCShiftData,
    *,
    show_p50: bool = True,
    show_arrow: bool = True,
    show_delta_p50: bool = True,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render a baseline vs. shifted ODC comparison with shift arrow in Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure.
    """
    fig = plot_odc_plotly(
        [shift_data.baseline, shift_data.shifted],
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
        fig.add_annotation(
            x=shift_p50,
            y=arrow_y,
            ax=base_p50,
            ay=arrow_y,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2.0,
            arrowcolor=shift_data.shifted.color,
        )

    if show_delta_p50:
        sign = "+" if shift_data.delta_p50 >= 0 else ""
        text_x = min(max(base_p50, shift_p50) + 0.03 * po2_max, 0.72 * po2_max)
        fig.add_annotation(
            x=text_x,
            y=arrow_y,
            xref="x",
            yref="y",
            text=(
                f"<b>P50 = {shift_p50:.2f} mmHg</b><br>"
                f"(ΔP50 = {sign}{shift_data.delta_p50:.2f} mmHg)"
            ),
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            font={"size": 12, "color": shift_data.shifted.color},
        )

    return fig


def plot_capillary_profile_plotly(
    profile: CapillaryProfileResult,
    *,
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Plot capillary :math:`P_{\\text{O}_2}` and :math:`S_{\\text{O}_2}`
    offloading profiles along normalized capillary position using Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive dual-axis Plotly figure.
    """
    validate_capillary_profile(profile)
    go = require_plotly()

    po2_color = DEFAULT_PALETTE[0]
    so2_color = DEFAULT_PALETTE[1]
    so2_vals = profile.so2 * 100.0 if as_percent else profile.so2
    so2_label = (
        "Oxygen saturation (%)" if as_percent else "Oxygen saturation (fraction)"
    )
    so2_unit = "%" if as_percent else ""
    so2_fmt = ".1f" if as_percent else ".3f"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=profile.fractional_distance,
            y=profile.po2_mmhg,
            mode="lines",
            name="PO2 (mmHg)",
            line={"color": po2_color, "width": 2.2},
            yaxis="y1",
            hovertemplate="PO2: %{y:.2f} mmHg<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=profile.fractional_distance,
            y=so2_vals,
            mode="lines",
            name=so2_label,
            line={"color": so2_color, "width": 2.2, "dash": "dash"},
            yaxis="y2",
            hovertemplate=f"SO2: %{{y:{so2_fmt}}}{so2_unit}<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.02} if title else None,
        hovermode="x unified",
        showlegend=show_legend,
        legend={"x": 0.02, "y": 0.04, "xanchor": "left", "yanchor": "bottom"},
        margin={"l": 65, "r": 70, "t": 50 if title else 25, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 13, "color": "black"},
        xaxis={
            "title": "Normalized capillary position (x / L)",
            "range": [0.0, 1.0],
            "showline": True,
            "linecolor": "black",
            "showgrid": grid,
        },
        yaxis={
            "title": {"text": "Capillary PO2 (mmHg)", "font": {"color": po2_color}},
            "rangemode": "tozero",
            "showline": True,
            "linecolor": po2_color,
            "showgrid": grid,
        },
        yaxis2={
            "title": {"text": so2_label, "font": {"color": so2_color}},
            "overlaying": "y",
            "side": "right",
            "range": [0.0, 100.0 if as_percent else 1.0],
            "showline": True,
            "linecolor": so2_color,
            "showgrid": False,
        },
    )
    return fig


def plot_odc_panel_plotly(
    panels: Sequence[ODCPanelSpec | ODCShiftData],
    *,
    show_p50: bool = True,
    show_legend: bool = True,
    as_percent: bool = True,
    po2_max: float = 100.0,
    suptitle: str | None = None,
    grid: bool = True,
) -> Any:
    """Render a 2x2 interactive panel grid of ODC shifts in Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive 2x2 subplot Plotly figure.
    """
    specs = normalize_odc_panels(panels)
    go = require_plotly()
    from plotly.subplots import make_subplots

    titles: list[str] = []
    for spec in specs:
        if spec.tag and spec.title:
            titles.append(f"{spec.tag} {spec.title}")
        elif spec.tag:
            titles.append(spec.tag)
        elif spec.title:
            titles.append(spec.title)
        else:
            titles.append("")
    while len(titles) < 4:
        titles.append("")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=tuple(titles),
        horizontal_spacing=0.10,
        vertical_spacing=0.14,
    )

    unit = "%" if as_percent else ""
    fmt = ".1f" if as_percent else ".3f"
    y_max = 100.0 if as_percent else 1.0
    ylabel = "Oxygen saturation (%)" if as_percent else "Oxygen saturation (fraction)"

    for idx, spec in enumerate(specs):
        row = idx // 2 + 1
        col = idx % 2 + 1
        axis_suffix = "" if idx == 0 else str(idx + 1)
        shift_data = spec.shift_data

        for curve in (shift_data.baseline, shift_data.shifted):
            dash = _PLOTLY_DASH.get(curve.linestyle, "solid")
            fig.add_trace(
                go.Scatter(
                    x=curve.po2,
                    y=curve.so2,
                    mode="lines",
                    name=curve.label,
                    legendgroup=f"panel_{idx}",
                    showlegend=show_legend,
                    line={"color": curve.color, "width": curve.linewidth, "dash": dash},
                    hovertemplate=(
                        f"<b>{curve.label}</b><br>"
                        "PO2: %{x:.1f} mmHg<br>"
                        f"SO2: %{{y:{fmt}}}{unit}<br>"
                        f"P50: {curve.p50:.2f} mmHg"
                        "<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
            if show_p50 and 0.0 <= curve.p50 <= po2_max:
                fig.add_vline(
                    x=curve.p50,
                    line_dash="dash",
                    line_color=curve.color,
                    line_width=1.2,
                    opacity=0.85,
                    row=row,
                    col=col,
                )

        base_p50 = shift_data.baseline.p50
        shift_p50 = shift_data.shifted.p50
        arrow_y = shift_data.arrow_y

        if spec.show_arrow and not np.isclose(base_p50, shift_p50, atol=1e-3):
            fig.add_annotation(
                x=shift_p50,
                y=arrow_y,
                ax=base_p50,
                ay=arrow_y,
                xref=f"x{axis_suffix}",
                yref=f"y{axis_suffix}",
                axref=f"x{axis_suffix}",
                ayref=f"y{axis_suffix}",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.2,
                arrowwidth=2.0,
                arrowcolor=shift_data.shifted.color,
            )

        if spec.show_delta_p50:
            sign = "+" if shift_data.delta_p50 >= 0 else ""
            text_x = min(max(base_p50, shift_p50) + 0.03 * po2_max, 0.68 * po2_max)
            fig.add_annotation(
                x=text_x,
                y=arrow_y,
                xref=f"x{axis_suffix}",
                yref=f"y{axis_suffix}",
                text=(
                    f"<b>P50 = {shift_p50:.2f} mmHg</b><br>"
                    f"(ΔP50 = {sign}{shift_data.delta_p50:.2f} mmHg)"
                ),
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                font={"size": 11, "color": shift_data.shifted.color},
            )

        fig.update_xaxes(
            title_text="PO2 (mmHg)" if row == 2 or idx + 2 >= len(specs) else None,
            range=[0.0, po2_max],
            showline=True,
            linecolor="black",
            showgrid=grid,
            ticks="outside",
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title_text=ylabel if col == 1 else None,
            range=[0.0, y_max],
            showline=True,
            linecolor="black",
            showgrid=grid,
            ticks="outside",
            row=row,
            col=col,
        )

    fig.update_layout(
        template="plotly_white",
        title={"text": suptitle, "x": 0.5} if suptitle else None,
        showlegend=show_legend,
        height=700,
        width=960,
        margin={"l": 65, "r": 30, "t": 70 if suptitle else 45, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "black"},
    )
    return fig


def plot_wagner_diagram_plotly(
    results: WagnerResult | Sequence[WagnerResult] | Mapping[str, WagnerResult],
    *,
    vo2_unit: str = "l_min",
    show_intersection: bool = True,
    show_annotations: bool = True,
    show_legend: bool = True,
    colors: Sequence[str] | None = None,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render an interactive Wagner (1996) O2 transport diagram in Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure showing convective delivery curves (solid),
        diffusive O2 lines (dashed), and VO2max equilibrium points.
    """
    labeled = normalize_wagner_results(results)
    unit_norm = validate_vo2_unit(vo2_unit)
    scale = 1.0 / 1000.0 if unit_norm == "l_min" else 1.0
    ylabel = "VO2 (L O2 / min)" if unit_norm == "l_min" else "VO2 (mL O2 / min)"
    unit_str = "L O2/min" if unit_norm == "l_min" else "mL O2/min"
    fmt = ".2f" if unit_norm == "l_min" else ".0f"

    go = require_plotly()
    fig = go.Figure()
    palette = tuple(colors) if colors is not None else DEFAULT_PALETTE
    max_po2 = 0.0
    max_y = 0.0

    for i, (label, res) in enumerate(labeled):
        color = palette[i % len(palette)]
        conv_y = res.convective_vo2_ml_min * scale
        diff_y = res.diffusive_vo2_ml_min * scale

        fig.add_trace(
            go.Scatter(
                x=res.pvo2_grid_mmhg,
                y=conv_y,
                mode="lines",
                name=f"{label} (Convective)",
                line={"color": color, "width": 2.2, "dash": "solid"},
                hovertemplate=(
                    f"<b>{label} (Convective)</b><br>"
                    "PvO2: %{x:.1f} mmHg<br>"
                    f"VO2: %{{y:{fmt}}} {unit_str}"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.pvo2_grid_mmhg,
                y=diff_y,
                mode="lines",
                name=f"{label} (Diffusive)",
                line={"color": color, "width": 2.2, "dash": "dash"},
                hovertemplate=(
                    f"<b>{label} (Diffusive)</b><br>"
                    "PvO2: %{x:.1f} mmHg<br>"
                    f"VO2: %{{y:{fmt}}} {unit_str}"
                    "<extra></extra>"
                ),
            )
        )

        vo2_star = res.vo2max_ml_min * scale
        if show_intersection:
            fig.add_trace(
                go.Scatter(
                    x=[res.pvo2_mmhg],
                    y=[vo2_star],
                    mode="markers",
                    name=f"{label} (VO2max)",
                    marker={"color": color, "size": 9, "line": {"width": 1}},
                    hovertemplate=(
                        f"<b>{label} Equilibrium</b><br>"
                        f"VO2max: {vo2_star:{fmt}} {unit_str}<br>"
                        f"PvO2: {res.pvo2_mmhg:.2f} mmHg<br>"
                        f"Pcap: {res.mean_pcap_o2_mmhg:.2f} mmHg"
                        "<extra></extra>"
                    ),
                )
            )
            if show_annotations:
                fig.add_annotation(
                    x=res.pvo2_mmhg,
                    y=vo2_star,
                    xref="x",
                    yref="y",
                    text=(
                        f"<b>VO2max={vo2_star:{fmt}} {unit_str}</b><br>"
                        f"PvO2={res.pvo2_mmhg:.1f} mmHg"
                    ),
                    showarrow=True,
                    arrowhead=2,
                    ax=28,
                    ay=-28,
                    font={"size": 11, "color": color},
                )

        max_po2 = max(max_po2, float(np.max(res.pvo2_grid_mmhg)))
        max_y = max(max_y, float(np.max(conv_y)), float(np.max(diff_y)), vo2_star)

    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.02} if title else None,
        hovermode="closest",
        showlegend=show_legend,
        legend={
            "x": 0.98,
            "y": 0.98,
            "xanchor": "right",
            "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0.85)",
        },
        margin={"l": 70, "r": 30, "t": 50 if title else 25, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 13, "color": "black"},
        xaxis={
            "title": "Venous / capillary PO2 (mmHg)",
            "range": [0.0, max_po2 if max_po2 > 0.0 else 100.0],
            "showline": True,
            "linecolor": "black",
            "showgrid": grid,
            "ticks": "outside",
        },
        yaxis={
            "title": ylabel,
            "range": [0.0, max_y * 1.12 if max_y > 0.0 else 1.0],
            "showline": True,
            "linecolor": "black",
            "showgrid": grid,
            "ticks": "outside",
        },
    )
    return fig


def plot_coupled_capillary_plotly(
    profile: CoupledCapillaryResult,
    *,
    as_percent: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render a 2x2 interactive coupled O2-CO2-pH capillary figure in Plotly.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive 2x2 Plotly figure with secondary y-axes for pH/P50 and
        O2/CO2 blood contents.
    """
    validate_coupled_capillary(profile)
    go = require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{"secondary_y": True}, {"secondary_y": True}]],
        subplot_titles=(
            "Gas Partial Pressures",
            "Hemoglobin O2 & Carbamino Saturation",
            "Bohr Shift & Acid-Base Profile",
            "Total Blood Gas Contents",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.14,
    )

    x = profile.fractional_distance
    c0, c1 = DEFAULT_PALETTE[0], DEFAULT_PALETTE[1]
    c2, c3 = DEFAULT_PALETTE[2], DEFAULT_PALETTE[3]

    # (1, 1): PO2 and PCO2 (mmHg)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.po2_mmhg,
            mode="lines",
            name="PO2 (mmHg)",
            line={"color": c0, "width": 2.2},
            hovertemplate="PO2: %{y:.2f} mmHg<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.pco2_mmhg,
            mode="lines",
            name="PCO2 (mmHg)",
            line={"color": c1, "width": 2.2, "dash": "dash"},
            hovertemplate="PCO2: %{y:.2f} mmHg<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # (1, 2): SO2 and SHbCO2 (% or fraction)
    scale = 100.0 if as_percent else 1.0
    sat_unit = "%" if as_percent else "fraction"
    sat_fmt = ".1f" if as_percent else ".3f"
    sat_suffix = "%" if as_percent else ""
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.so2 * scale,
            mode="lines",
            name=f"SO2 ({sat_unit})",
            line={"color": c0, "width": 2.2},
            hovertemplate=f"SO2: %{{y:{sat_fmt}}}{sat_suffix}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.shbco2 * scale,
            mode="lines",
            name=f"SHbCO2 ({sat_unit})",
            line={"color": c1, "width": 2.2, "dash": "dash"},
            hovertemplate=f"SHbCO2: %{{y:{sat_fmt}}}{sat_suffix}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # (2, 1): Plasma pH (primary) and P50 (secondary)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.ph_plasma,
            mode="lines",
            name="Plasma pH",
            line={"color": c2, "width": 2.2},
            hovertemplate="pH: %{y:.4f}<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.p50_mmhg,
            mode="lines",
            name="P50 (mmHg)",
            line={"color": c1, "width": 2.2, "dash": "dash"},
            hovertemplate="P50: %{y:.2f} mmHg<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    # (2, 2): O2 content (primary) and CO2 content (secondary)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.o2_content_ml_dl,
            mode="lines",
            name="O2 content (mL O2/dL)",
            line={"color": c0, "width": 2.2},
            hovertemplate="O2: %{y:.2f} mL O2/dL<extra></extra>",
        ),
        row=2,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=profile.co2_content_ml_dl,
            mode="lines",
            name="CO2 content (mL CO2/dL)",
            line={"color": c3, "width": 2.2, "dash": "dash"},
            hovertemplate="CO2: %{y:.2f} mL CO2/dL<extra></extra>",
        ),
        row=2,
        col=2,
        secondary_y=True,
    )

    for r in (1, 2):
        for c in (1, 2):
            fig.update_xaxes(
                title_text="Normalized capillary position (x / L)" if r == 2 else None,
                range=[0.0, 1.0],
                showline=True,
                linecolor="black",
                showgrid=grid,
                row=r,
                col=c,
            )

    fig.update_yaxes(
        title_text="Partial pressure (mmHg)",
        rangemode="tozero",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=f"Hemoglobin saturation ({sat_unit})",
        range=[0.0, 100.0 if as_percent else 1.0],
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title_text="Plasma pH",
        showline=True,
        linecolor=c2,
        showgrid=grid,
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="P50 (mmHg)",
        showline=True,
        linecolor=c1,
        showgrid=False,
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(
        title_text="Blood O2 content (mL O2 / dL)",
        showline=True,
        linecolor=c0,
        showgrid=grid,
        row=2,
        col=2,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Blood CO2 content (mL CO2 / dL)",
        showline=True,
        linecolor=c3,
        showgrid=False,
        row=2,
        col=2,
        secondary_y=True,
    )

    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.5} if title else None,
        showlegend=show_legend,
        height=680,
        width=980,
        margin={"l": 65, "r": 70, "t": 70 if title else 45, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "black"},
    )
    return fig


def plot_cth_extraction_plotly(
    results: CTHResult | Sequence[CTHResult] | Mapping[str, CTHResult],
    *,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render Gamma CTH distribution and extraction penalty with Plotly."""
    items = normalize_cth_results(results)
    go = require_plotly()
    from plotly.subplots import make_subplots

    is_single = len(items) == 1
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"secondary_y": is_single}, {"secondary_y": False}]],
        subplot_titles=(
            "Gamma Transit-Time Distribution",
            "CTH Functional Shunting Penalty"
            if is_single
            else "OER vs. Transit-Time Heterogeneity",
        ),
        horizontal_spacing=0.14,
    )
    c0, c1 = DEFAULT_PALETTE[0], DEFAULT_PALETTE[1]
    palette = DEFAULT_PALETTE

    if is_single:
        _, res = items[0]
        if res.cth_s > 0.0 and np.all(np.isfinite(res.pdf_values)):
            tau_max = max(float(res.tau_nodes_s[-1]), res.mtt_s + 3.0 * res.cth_s)
            tau_grid = np.linspace(1e-4, tau_max, 300, dtype=np.float64)
            pdf_grid = np.asarray(
                gamma_transit_time_pdf(tau_grid, mtt_s=res.mtt_s, cth_s=res.cth_s),
                dtype=np.float64,
            )
            fig.add_trace(
                go.Scatter(
                    x=tau_grid,
                    y=pdf_grid,
                    mode="lines",
                    fill="tozeroy",
                    name="Transit-time PDF h(τ)",
                    line={"color": c0, "width": 2.2},
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
        fig.add_vline(
            x=res.mtt_s,
            line_dash="dot",
            line_color="black",
            annotation_text=f"MTT={res.mtt_s:.2f} s",
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.tau_nodes_s,
                y=res.exit_so2 * 100.0,
                mode="lines+markers",
                name="Exit SO2 (%)",
                line={"color": c1, "width": 2.0, "dash": "dash"},
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Bar(
                x=["Homogeneous (CTH=0)", f"CTH={res.cth_s:.2f} s (CV={res.cv:.2f})"],
                y=[res.oer_homogeneous * 100.0, res.oer_effective * 100.0],
                marker_color=[c0, c1],
                name="OER (%)",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="Probability density h(τ) (s⁻¹)",
            showgrid=grid,
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text="Exit SO2 (%)",
            range=[0.0, 100.0],
            showgrid=False,
            row=1,
            col=1,
            secondary_y=True,
        )
    else:
        cth_vals: list[float] = []
        oer_vals: list[float] = []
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
                fig.add_trace(
                    go.Scatter(
                        x=tau_grid,
                        y=pdf_grid,
                        mode="lines",
                        name=lbl,
                        line={"color": col, "width": 2.1},
                    ),
                    row=1,
                    col=1,
                )
            cth_vals.append(res.cth_s)
            oer_vals.append(res.oer_effective * 100.0)

        order = np.argsort(cth_vals)
        fig.add_trace(
            go.Scatter(
                x=np.asarray(cth_vals, dtype=np.float64)[order],
                y=np.asarray(oer_vals, dtype=np.float64)[order],
                mode="lines+markers",
                name="Effective OER (%)",
                line={"color": c1, "width": 2.3},
            ),
            row=1,
            col=2,
        )
        fig.add_hline(
            y=oer_hom_ref,
            line_dash="dash",
            line_color=c0,
            annotation_text=f"Homogeneous {oer_hom_ref:.1f}%",
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="Probability density h(τ) (s⁻¹)",
            showgrid=grid,
            row=1,
            col=1,
        )

    fig.update_xaxes(
        title_text="Capillary transit time τ (s)",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Microvascular regime" if is_single else "CTH (s)",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title_text="Oxygen extraction ratio (%)",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=2,
    )
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.5} if title else None,
        showlegend=show_legend,
        height=440,
        margin={"l": 65, "r": 55, "t": 70 if title else 45, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "black"},
    )
    return fig


def plot_nirs_occlusion_plotly(
    results: ArterialOcclusionNIRSResult
    | Sequence[ArterialOcclusionNIRSResult]
    | Mapping[str, ArterialOcclusionNIRSResult],
    *,
    show_components: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render zero-flow arterial occlusion CW-NIRS trajectories with Plotly."""
    items = normalize_nirs_occlusion_results(results)
    go = require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Arterial Occlusion Deoxy-Heme Kinetics",
            "Muscle TSI% Desaturation Trajectory",
        ),
        horizontal_spacing=0.12,
    )
    palette = DEFAULT_PALETTE

    if len(items) == 1:
        _, res = items[0]
        t = res.time_s
        fig.add_trace(
            go.Scatter(
                x=t,
                y=res.delta_deoxy_heme_um,
                mode="lines",
                name="ΔDeoxy-Heme (Hb+Mb)",
                line={"color": palette[0], "width": 2.4},
            ),
            row=1,
            col=1,
        )
        if show_components:
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=res.delta_hhb_um,
                    mode="lines",
                    name="ΔHHb (capillary Hb)",
                    line={"color": palette[1], "width": 2.0, "dash": "dash"},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=res.hmb_um - res.hmb_um[0],
                    mode="lines",
                    name="ΔHMb (tissue Mb)",
                    line={"color": palette[2], "width": 2.0, "dash": "dot"},
                ),
                row=1,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=res.tsi_pct,
                mode="lines",
                name="TSI (%)",
                line={"color": palette[1], "width": 2.4},
            ),
            row=1,
            col=2,
        )
    else:
        for idx, (lbl, res) in enumerate(items):
            col = palette[idx % len(palette)]
            t = res.time_s
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=res.delta_deoxy_heme_um,
                    mode="lines",
                    name=f"{lbl} (Hb+Mb)",
                    line={"color": col, "width": 2.2},
                ),
                row=1,
                col=1,
            )
            if show_components:
                fig.add_trace(
                    go.Scatter(
                        x=t,
                        y=res.delta_hhb_um,
                        mode="lines",
                        name=f"{lbl} (ΔHHb)",
                        line={"color": col, "width": 1.6, "dash": "dash"},
                    ),
                    row=1,
                    col=1,
                )
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=res.tsi_pct,
                    mode="lines",
                    name=f"{lbl} TSI%",
                    line={"color": col, "width": 2.2},
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

    fig.update_xaxes(
        title_text="Occlusion time (s)",
        rangemode="tozero",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Occlusion time (s)",
        rangemode="tozero",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title_text="ΔDeoxy-heme concentration (µM)",
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Tissue Saturation Index (%)",
        range=[0.0, 100.0],
        showline=True,
        linecolor="black",
        showgrid=grid,
        row=1,
        col=2,
    )
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.5} if title else None,
        showlegend=show_legend,
        height=440,
        margin={"l": 65, "r": 35, "t": 70 if title else 45, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "black"},
    )
    return fig


def plot_nirs_decomposition_plotly(
    results: NIRSForwardResult
    | Sequence[NIRSForwardResult]
    | Mapping[str, NIRSForwardResult],
    *,
    show_legend: bool = True,
    title: str | None = None,
    grid: bool = True,
) -> Any:
    """Render stacked CW-NIRS Hb + Mb heme decomposition chart with Plotly."""
    items = normalize_nirs_forward_results(results)
    go = require_plotly()

    labels = [lbl for lbl, _ in items]
    fig = go.Figure(
        data=[
            go.Bar(
                name="O2Hb (Hb)",
                x=labels,
                y=[r.o2hb_um for _, r in items],
                marker_color="#D55E00",
            ),
            go.Bar(
                name="HHb (Hb)",
                x=labels,
                y=[r.hhb_um for _, r in items],
                marker_color="#5E3C99",
            ),
            go.Bar(
                name="O2Mb (Mb)",
                x=labels,
                y=[r.o2mb_um for _, r in items],
                marker_color="#E66101",
            ),
            go.Bar(
                name="HMb (Mb)",
                x=labels,
                y=[r.hmb_um for _, r in items],
                marker_color="#0072B2",
            ),
        ]
    )
    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        title={"text": title or "CW-NIRS Hb + Mb Chromophore Decomposition", "x": 0.02},
        showlegend=show_legend,
        xaxis_title="Condition",
        yaxis_title="Heme-equivalent concentration (µM)",
        margin={"l": 65, "r": 30, "t": 55, "b": 60},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "black"},
    )
    fig.update_xaxes(showline=True, linecolor="black", showgrid=False)
    fig.update_yaxes(
        title_text="Heme-equivalent concentration (µM)",
        showline=True,
        linecolor="black",
        showgrid=grid,
        rangemode="tozero",
    )
    return fig
