"""Shared data preparation and backend utilities for ``rbc_oxy.plotting``.

This module has no hard dependency on ``matplotlib`` or ``plotly`` so that
core numerical functions in ``rbc_oxy`` can always be imported cleanly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from rbc_oxy.capillary.coupled import CoupledCapillaryResult
from rbc_oxy.capillary.cth import CTHResult
from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.constants import (
    STANDARD_HILL_N,
    STANDARD_P50,
    STANDARD_STATE,
    PhysiologicalState,
)
from rbc_oxy.nirs.forward import NIRSForwardResult
from rbc_oxy.nirs.occlusion import ArterialOcclusionNIRSResult
from rbc_oxy.saturation.classic import (
    p50_adair,
    p50_kelman,
    p50_severinghaus,
    so2_adair,
    so2_kelman,
    so2_severinghaus,
)
from rbc_oxy.saturation.dash import dash_oxygen_equilibrium
from rbc_oxy.saturation.hill import so2_hill
from rbc_oxy.transport.vo2 import WagnerResult

PlotBackend = Literal["matplotlib", "plotly"]
DissociationModel = Literal["dash", "hill", "severinghaus", "kelman", "adair"]

# Matches the user's R publication palette (black = baseline/control,
# red = shifted/experimental) with colorblind-safe fallbacks for 3+ curves.
DEFAULT_PALETTE: tuple[str, ...] = (
    "#000000",
    "#D62728",
    "#1F77B4",
    "#2CA02C",
    "#9467BD",
    "#FF7F0E",
)

DEFAULT_PO2_MAX: float = 100.0
DEFAULT_PO2_POINTS: int = 201


@dataclass(frozen=True)
class ODCCurveData:
    """Prepared oxygen-hemoglobin dissociation curve data for plotting.

    Attributes:
        label: Human-readable series label.
        po2: Oxygen partial pressure grid in ``mmHg``.
        so2: Oxygen saturation values (``%`` in ``[0, 100]`` if
            ``as_percent=True``, else fractional ``[0, 1]``).
        p50: Apparent :math:`P_{50}` in ``mmHg`` for this curve.
        as_percent: Whether ``so2`` is expressed as a percentage (0–100%).
        color: Line color string (hex or named color).
        linestyle: Line style (``"solid"``, ``"dashed"``, ``"dotted"``, or
            ``"dashdot"``).
        linewidth: Line width in points.
    """

    label: str
    po2: np.ndarray
    so2: np.ndarray
    p50: float
    as_percent: bool = True
    color: str = "#000000"
    linestyle: str = "solid"
    linewidth: float = 2.0


@dataclass(frozen=True)
class ODCShiftData:
    """Prepared baseline vs. shifted ODC comparison data.

    Attributes:
        baseline: Baseline / reference curve data.
        shifted: Shifted / experimental curve data.
        delta_p50: Shift in :math:`P_{50}` (``shifted.p50 - baseline.p50``)
            in ``mmHg``. Positive values indicate a rightward shift
            (reduced oxygen affinity).
        arrow_y: Vertical coordinate for the horizontal shift arrow
            (percentage if ``as_percent=True``, else fraction).
    """

    baseline: ODCCurveData
    shifted: ODCCurveData
    delta_p50: float
    arrow_y: float


@dataclass(frozen=True)
class ODCPanelSpec:
    """Configuration for a single panel inside a 2x2 ODC comparison grid.

    Attributes
    ----------
    shift_data : ODCShiftData
        Prepared baseline vs. shifted ODC comparison data.
    tag : str, default=""
        Panel label tag placed at top-left (e.g., ``"A."``, ``"B."``).
    title : str, optional
        Panel title text.
    show_arrow : bool, default=True
        Whether to draw the horizontal P50 shift arrow.
    show_delta_p50 : bool, default=True
        Whether to annotate P50 and ΔP50 in mmHg.
    """

    shift_data: ODCShiftData
    tag: str = ""
    title: str | None = None
    show_arrow: bool = True
    show_delta_p50: bool = True


def validate_backend(backend: str) -> PlotBackend:
    """Validate and normalize the requested plotting backend name."""
    normalized = backend.strip().lower()
    if normalized not in ("matplotlib", "plotly"):
        raise ValueError(
            f"Unsupported plotting backend {backend!r}. "
            "Choose 'matplotlib' or 'plotly'."
        )
    return normalized  # type: ignore[return-value]


def validate_model(model: str) -> DissociationModel:
    """Validate and normalize the dissociation model name."""
    normalized = model.strip().lower()
    if normalized not in ("dash", "hill", "severinghaus", "kelman", "adair"):
        raise ValueError(
            f"Unsupported dissociation model {model!r}. Choose from "
            "'dash', 'hill', 'severinghaus', 'kelman', or 'adair'."
        )
    return normalized  # type: ignore[return-value]


def require_matplotlib() -> Any:
    """Lazily import ``matplotlib.pyplot`` with a clear installation hint."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for backend='matplotlib'. "
            'Install plotting dependencies with: pip install "rbc-oxy[plot]"'
        ) from exc
    return plt


def require_plotly() -> Any:
    """Lazily import ``plotly.graph_objects`` with a clear installation hint."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for backend='plotly'. "
            'Install plotting dependencies with: pip install "rbc-oxy[plot]"'
        ) from exc
    return go


def _default_state_label(state: PhysiologicalState, index: int) -> str:
    """Generate a concise descriptive label for a physiological state."""
    if state == STANDARD_STATE and index == 0:
        return "Standard (pH 7.40, 37 °C)"
    return (
        f"pH {state.ph_plasma:.2f}, PCO2 {state.pco2:.0f}, "
        f"BPG {state.bpg_mm:.2f} mM, {state.temp_c:.1f} °C"
    )


def prepare_odc_curve(
    state: PhysiologicalState | None = None,
    *,
    model: str = "dash",
    po2_max: float = DEFAULT_PO2_MAX,
    n_points: int = DEFAULT_PO2_POINTS,
    as_percent: bool = True,
    label: str | None = None,
    color: str = DEFAULT_PALETTE[0],
    linestyle: str = "solid",
    linewidth: float = 2.0,
    p50: float | None = None,
    n: float = STANDARD_HILL_N,
    dynamic_n: bool = False,
    **model_kwargs: Any,
) -> ODCCurveData:
    """Evaluate a single oxygen-hemoglobin dissociation curve for plotting.

    Parameters
    ----------
    state : PhysiologicalState, optional
        Physiological conditions for the Dash model (defaults to
        :data:`STANDARD_STATE`). Ignored for ``model="hill"`` unless used
        for labeling.
    model : {"dash", "hill", "severinghaus", "kelman", "adair"}, default "dash"
        Dissociation model used to compute :math:`S_{\\text{O}_2}(P_{\\text{O}_2})`.
    po2_max : float, default 100.0
        Upper bound of the :math:`P_{\\text{O}_2}` grid in ``mmHg`` (must be > 0).
    n_points : int, default 201
        Number of grid points between ``0`` and ``po2_max`` (must be >= 2).
    as_percent : bool, default True
        If ``True``, return :math:`S_{\\text{O}_2}` in ``%`` (0–100). If
        ``False``, return fractional saturation in ``[0, 1]``.
    label : str, optional
        Legend label for the curve.
    color : str, default "#000000"
        Line color.
    linestyle : str, default "solid"
        Line style (``"solid"``, ``"dashed"``, ``"dotted"``, ``"dashdot"``).
    linewidth : float, default 2.0
        Line width in points.
    p50 : float, optional
        :math:`P_{50}` in ``mmHg`` when ``model="hill"`` (defaults to
        :data:`STANDARD_P50`). Ignored when ``model="dash"``.
    n : float, default 2.7
        Hill cooperativity coefficient when ``model="hill"``.
    dynamic_n : bool, default False
        Whether to use the variable Hill coefficient in ``so2_hill``.
    **model_kwargs
        Additional keyword arguments forwarded to
        :func:`dash_oxygen_equilibrium` (e.g., ``ph``, ``pco2``, ``bpg_mm``,
        ``temp_c``, ``is_blood_ph``, ``k4_var``).
    """
    model_norm = validate_model(model)
    if po2_max <= 0:
        raise ValueError(f"po2_max must be positive, got {po2_max}.")
    if n_points < 2:
        raise ValueError(f"n_points must be at least 2, got {n_points}.")

    po2 = np.linspace(0.0, float(po2_max), int(n_points), dtype=np.float64)

    if model_norm == "dash":
        active_state = STANDARD_STATE if state is None else state
        eq = dash_oxygen_equilibrium(
            po2,
            state=active_state,
            as_percent=as_percent,
            **model_kwargs,
        )
        so2 = np.asarray(eq.so2, dtype=np.float64)
        p50_val = float(np.asarray(eq.p50).flat[0])
        curve_label = (
            label if label is not None else _default_state_label(active_state, 0)
        )
    elif model_norm == "hill":
        p50_val = float(STANDARD_P50 if p50 is None else p50)
        so2 = np.asarray(
            so2_hill(
                po2,
                p50=p50_val,
                n=n,
                dynamic_n=dynamic_n,
                as_percent=as_percent,
            ),
            dtype=np.float64,
        )
        curve_label = (
            label if label is not None else f"Hill (P50={p50_val:.1f} mmHg)"
        )
    else:
        active_state = STANDARD_STATE if state is None else state
        classic_dispatch: dict[str, tuple[str, Any, Any]] = {
            "severinghaus": ("Severinghaus", so2_severinghaus, p50_severinghaus),
            "kelman": ("Kelman", so2_kelman, p50_kelman),
            "adair": ("Adair", so2_adair, p50_adair),
        }
        display_name, so2_fn, p50_fn = classic_dispatch[model_norm]
        so2 = np.asarray(
            so2_fn(po2, state=active_state, as_percent=as_percent, **model_kwargs),
            dtype=np.float64,
        )
        p50_val = float(
            np.asarray(p50_fn(state=active_state, **model_kwargs)).flat[0]
        )
        curve_label = (
            label if label is not None else f"{display_name} (P50={p50_val:.1f} mmHg)"
        )

    return ODCCurveData(
        label=curve_label,
        po2=po2,
        so2=so2,
        p50=p50_val,
        as_percent=as_percent,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
    )


def prepare_odc_curves(
    states: PhysiologicalState
    | Sequence[PhysiologicalState]
    | Mapping[str, PhysiologicalState]
    | None = None,
    *,
    model: str = "dash",
    po2_max: float = DEFAULT_PO2_MAX,
    n_points: int = DEFAULT_PO2_POINTS,
    as_percent: bool = True,
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    linewidth: float = 2.0,
    p50: float | Sequence[float] | None = None,
    n: float = STANDARD_HILL_N,
    dynamic_n: bool = False,
    **model_kwargs: Any,
) -> list[ODCCurveData]:
    """Prepare one or more ODC curves from states, mappings, or Hill P50 values."""
    model_norm = validate_model(model)
    palette = tuple(colors) if colors is not None else DEFAULT_PALETTE
    styles = tuple(linestyles) if linestyles is not None else ("solid",)

    if model_norm == "hill" and states is None and p50 is not None:
        if isinstance(p50, Sequence) and not isinstance(p50, (str, bytes)):
            p50_list = [float(val) for val in p50]
        else:
            p50_list = [float(p50)]
        return [
            prepare_odc_curve(
                model="hill",
                po2_max=po2_max,
                n_points=n_points,
                as_percent=as_percent,
                p50=val,
                n=n,
                dynamic_n=dynamic_n,
                color=palette[i % len(palette)],
                linestyle=styles[i % len(styles)],
                linewidth=linewidth,
            )
            for i, val in enumerate(p50_list)
        ]

    labeled_states: list[tuple[str | None, PhysiologicalState]]
    if states is None:
        labeled_states = [(None, STANDARD_STATE)]
    elif isinstance(states, PhysiologicalState):
        labeled_states = [(None, states)]
    elif isinstance(states, Mapping):
        if len(states) == 0:
            raise ValueError("states mapping must contain at least one entry.")
        labeled_states = [(str(k), v) for k, v in states.items()]
    else:
        state_seq = list(states)
        if len(state_seq) == 0:
            raise ValueError("states sequence must contain at least one entry.")
        labeled_states = [
            (_default_state_label(st, i), st) for i, st in enumerate(state_seq)
        ]

    curves: list[ODCCurveData] = []
    for i, (lbl, st) in enumerate(labeled_states):
        curves.append(
            prepare_odc_curve(
                state=st,
                model=model_norm,
                po2_max=po2_max,
                n_points=n_points,
                as_percent=as_percent,
                label=lbl,
                color=palette[i % len(palette)],
                linestyle=styles[i % len(styles)],
                linewidth=linewidth,
                p50=p50 if isinstance(p50, (int, float)) else None,
                n=n,
                dynamic_n=dynamic_n,
                **model_kwargs,
            )
        )
    return curves


def prepare_odc_shift(
    baseline: PhysiologicalState | None = None,
    shifted: PhysiologicalState | None = None,
    *,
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
    arrow_y: float | None = None,
    p50_baseline: float | None = None,
    p50_shifted: float | None = None,
    n: float = STANDARD_HILL_N,
    dynamic_n: bool = False,
    **model_kwargs: Any,
) -> ODCShiftData:
    """Prepare a baseline vs. shifted ODC comparison with shift arrow geometry."""
    model_norm = validate_model(model)

    if model_norm == "hill":
        p50_base = float(STANDARD_P50 if p50_baseline is None else p50_baseline)
        if p50_shifted is None:
            raise ValueError(
                "p50_shifted must be provided when plotting an ODC shift "
                "with model='hill'."
            )
        p50_shift = float(p50_shifted)
        base_curve = prepare_odc_curve(
            model="hill",
            po2_max=po2_max,
            n_points=n_points,
            as_percent=as_percent,
            label=baseline_label,
            color=baseline_color,
            linestyle=baseline_linestyle,
            linewidth=linewidth,
            p50=p50_base,
            n=n,
            dynamic_n=dynamic_n,
        )
        shift_curve = prepare_odc_curve(
            model="hill",
            po2_max=po2_max,
            n_points=n_points,
            as_percent=as_percent,
            label=shifted_label,
            color=shifted_color,
            linestyle=shifted_linestyle,
            linewidth=linewidth,
            p50=p50_shift,
            n=n,
            dynamic_n=dynamic_n,
        )
    else:
        base_state = STANDARD_STATE if baseline is None else baseline
        if shifted is None:
            raise ValueError(
                "shifted PhysiologicalState must be provided when plotting an "
                f"ODC shift with model={model_norm!r}."
            )
        base_curve = prepare_odc_curve(
            state=base_state,
            model=model_norm,
            po2_max=po2_max,
            n_points=n_points,
            as_percent=as_percent,
            label=baseline_label,
            color=baseline_color,
            linestyle=baseline_linestyle,
            linewidth=linewidth,
            **model_kwargs,
        )
        shift_curve = prepare_odc_curve(
            state=shifted,
            model=model_norm,
            po2_max=po2_max,
            n_points=n_points,
            as_percent=as_percent,
            label=shifted_label,
            color=shifted_color,
            linestyle=shifted_linestyle,
            linewidth=linewidth,
            **model_kwargs,
        )

    y_arrow = (85.0 if as_percent else 0.85) if arrow_y is None else float(arrow_y)
    return ODCShiftData(
        baseline=base_curve,
        shifted=shift_curve,
        delta_p50=shift_curve.p50 - base_curve.p50,
        arrow_y=y_arrow,
    )


def validate_capillary_profile(
    profile: CapillaryProfileResult,
) -> CapillaryProfileResult:
    """Validate that the supplied object is a :class:`CapillaryProfileResult`."""
    if not isinstance(profile, CapillaryProfileResult):
        raise TypeError(
            "profile must be a CapillaryProfileResult returned by "
            f"simulate_capillary_offloading(), got {type(profile).__name__}."
        )
    return profile


def validate_coupled_capillary(
    profile: CoupledCapillaryResult,
) -> CoupledCapillaryResult:
    """Validate that the supplied object is a :class:`CoupledCapillaryResult`."""
    if not isinstance(profile, CoupledCapillaryResult):
        raise TypeError(
            "profile must be a CoupledCapillaryResult returned by "
            f"simulate_coupled_capillary(), got {type(profile).__name__}."
        )
    return profile


def validate_vo2_unit(vo2_unit: str) -> Literal["l_min", "ml_min"]:
    """Validate and normalize the VO2 display unit (``'l_min'`` or ``'ml_min'``)."""
    normalized = vo2_unit.strip().lower()
    if normalized not in ("l_min", "ml_min"):
        raise ValueError(
            f"Unsupported vo2_unit {vo2_unit!r}. Choose 'l_min' or 'ml_min'."
        )
    return normalized  # type: ignore[return-value]


def normalize_odc_panels(
    panels: Sequence[ODCPanelSpec | ODCShiftData],
) -> list[ODCPanelSpec]:
    """Validate 1–4 ODC shift panels and normalize them into :class:`ODCPanelSpec`."""
    if isinstance(panels, (str, bytes)) or not isinstance(panels, Sequence):
        raise TypeError(
            "panels must be a sequence of 1 to 4 ODCShiftData/ODCPanelSpec."
        )
    panel_list = list(panels)
    if not (1 <= len(panel_list) <= 4):
        raise ValueError(
            f"panels must contain between 1 and 4 items, got {len(panel_list)}."
        )

    specs: list[ODCPanelSpec] = []
    for i, item in enumerate(panel_list):
        default_tag = f"{chr(65 + i)}."
        if isinstance(item, ODCPanelSpec):
            specs.append(
                ODCPanelSpec(
                    shift_data=item.shift_data,
                    tag=item.tag if item.tag else default_tag,
                    title=item.title,
                    show_arrow=item.show_arrow,
                    show_delta_p50=item.show_delta_p50,
                )
            )
        elif isinstance(item, ODCShiftData):
            specs.append(ODCPanelSpec(shift_data=item, tag=default_tag))
        else:
            raise TypeError(
                "Each panel must be an ODCPanelSpec or ODCShiftData, "
                f"got {type(item).__name__}."
            )
    return specs


def normalize_wagner_results(
    results: WagnerResult | Sequence[WagnerResult] | Mapping[str, WagnerResult],
) -> list[tuple[str, WagnerResult]]:
    """Normalize a WagnerResult, sequence, or mapping into label/result pairs."""
    if isinstance(results, WagnerResult):
        return [(f"Wagner ({results.method})", results)]

    if isinstance(results, Mapping):
        if len(results) == 0:
            raise ValueError("results mapping must contain at least one WagnerResult.")
        out: list[tuple[str, WagnerResult]] = []
        for k, v in results.items():
            if not isinstance(v, WagnerResult):
                raise TypeError(
                    f"All entries must be WagnerResult, got {type(v).__name__}."
                )
            out.append((str(k), v))
        return out

    if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        res_list = list(results)
        if len(res_list) == 0:
            raise ValueError("results sequence must contain at least one WagnerResult.")
        out_seq: list[tuple[str, WagnerResult]] = []
        for i, item in enumerate(res_list):
            if not isinstance(item, WagnerResult):
                raise TypeError(
                    f"All entries must be WagnerResult, got {type(item).__name__}."
                )
            out_seq.append((f"Condition {i + 1} ({item.method})", item))
        return out_seq

    raise TypeError(
        "results must be a WagnerResult, sequence of WagnerResult, or mapping of "
        f"label -> WagnerResult, got {type(results).__name__}."
    )


def _normalize_labeled_results(
    results: Any,
    expected_cls: type[Any],
    type_label: str,
    single_label_fn: Any,
    seq_label_fn: Any,
) -> list[tuple[str, Any]]:
    """Normalize a single result, sequence, or mapping into ``(label, item)`` pairs."""
    if isinstance(results, expected_cls):
        return [(single_label_fn(results), results)]

    if isinstance(results, Mapping):
        if len(results) == 0:
            raise ValueError(
                f"results mapping must contain at least one {type_label}."
            )
        out: list[tuple[str, Any]] = []
        for k, v in results.items():
            if not isinstance(v, expected_cls):
                raise TypeError(
                    f"All entries must be {type_label}, got {type(v).__name__}."
                )
            out.append((str(k), v))
        return out

    if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        res_list = list(results)
        if len(res_list) == 0:
            raise ValueError(
                f"results sequence must contain at least one {type_label}."
            )
        out_seq: list[tuple[str, Any]] = []
        for i, item in enumerate(res_list):
            if not isinstance(item, expected_cls):
                raise TypeError(
                    f"All entries must be {type_label}, got {type(item).__name__}."
                )
            out_seq.append((seq_label_fn(i, item), item))
        return out_seq

    raise TypeError(
        f"results must be a {type_label}, sequence of {type_label}, or mapping of "
        f"label -> {type_label}, got {type(results).__name__}."
    )


def normalize_cth_results(
    results: CTHResult | Sequence[CTHResult] | Mapping[str, CTHResult],
) -> list[tuple[str, CTHResult]]:
    """Normalize a CTHResult, sequence, or mapping into ``(label, CTHResult)`` pairs."""
    return _normalize_labeled_results(
        results,
        CTHResult,
        "CTHResult",
        lambda r: f"CTH={r.cth_s:.2f} s (MTT={r.mtt_s:.2f} s)",
        lambda i, r: f"Condition {i + 1} (CTH={r.cth_s:.2f} s)",
    )


def normalize_nirs_occlusion_results(
    results: ArterialOcclusionNIRSResult
    | Sequence[ArterialOcclusionNIRSResult]
    | Mapping[str, ArterialOcclusionNIRSResult],
) -> list[tuple[str, ArterialOcclusionNIRSResult]]:
    """Normalize arterial occlusion NIRS result(s) into ``(label, result)`` pairs."""
    return _normalize_labeled_results(
        results,
        ArterialOcclusionNIRSResult,
        "ArterialOcclusionNIRSResult",
        lambda r: f"Occlusion (D_eff={r.effective_conductance:.3f})",
        lambda i, r: f"Condition {i + 1} (D_eff={r.effective_conductance:.3f})",
    )


def normalize_nirs_forward_results(
    results: NIRSForwardResult
    | Sequence[NIRSForwardResult]
    | Mapping[str, NIRSForwardResult],
) -> list[tuple[str, NIRSForwardResult]]:
    """Normalize forward NIRS result(s) into ``(label, NIRSForwardResult)`` pairs."""
    return _normalize_labeled_results(
        results,
        NIRSForwardResult,
        "NIRSForwardResult",
        lambda r: f"TSI={r.tsi_pct:.1f}%",
        lambda i, r: f"Condition {i + 1} (TSI={r.tsi_pct:.1f}%)",
    )
