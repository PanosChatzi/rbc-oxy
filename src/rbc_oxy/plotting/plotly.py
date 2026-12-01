"""Interactive Plotly plotting backend for ``rbc-oxy``.

Produces interactive ``plotly.graph_objects.Figure`` charts suitable for
Jupyter notebooks and Streamlit dashboards, with rich hover tooltips,
interactive legend toggling, :math:`P_{50}` reference lines, and shift arrows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.plotting._common import (
    DEFAULT_PALETTE,
    ODCCurveData,
    ODCShiftData,
    require_plotly,
    validate_capillary_profile,
)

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
