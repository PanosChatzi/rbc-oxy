"""Whole-body O2 consumption (Fick principle) and Wagner VO2max equilibrium models.

Implements:

- **Fick Principle**: Whole-body oxygen uptake (VO2) from cardiac output and
  arteriovenous oxygen content difference, both from explicit contents
  (``vo2_fick``) and from arterial/venous ``PhysiologicalState`` bundles
  (``fick_from_states``).
- **Wagner (1996) O2 Transport Equilibrium**: Coupled convective O2 delivery
  ``VO2 = Q * (CaO2 - CvO2(PvO2))`` and peripheral diffusive O2 transfer
  ``VO2 = DMO2 * (Pcap_O2(PvO2) - PO2_mito)`` using either linear mean
  capillary PO2 scaling (``method="linear"``) or exact Bohr-integrated
  mean capillary PO2 (``method="bohr"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_ARTERIAL_PO2,
    STANDARD_STATE,
    STANDARD_VENOUS_PO2,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar
from rbc_oxy.saturation.dyshemoglobin import functional_so2
from rbc_oxy.transport.capacity import blood_oxygen_content, oxygen_delivery

ScalarOrArray = Union[float, NDArray[np.float64]]


@dataclass(frozen=True)
class FickResult:
    """Result bundle for whole-body Fick oxygen uptake calculation.

    Attributes
    ----------
    vo2_ml_min : float
        Whole-body oxygen consumption in mL O2 / min.
    vo2_l_min : float
        Whole-body oxygen consumption in L O2 / min.
    vo2_ml_kg_min : float or None
        Mass-specific oxygen consumption in mL O2 / kg / min when
        ``body_mass_kg`` is provided, else ``None``.
    do2_ml_min : float
        Systemic arterial oxygen delivery in mL O2 / min.
    cao2_ml_dl : float
        Arterial blood oxygen content in mL O2 / dL blood.
    cvo2_ml_dl : float
        Mixed venous blood oxygen content in mL O2 / dL blood.
    av_o2_diff_ml_dl : float
        Arteriovenous oxygen content difference in mL O2 / dL blood.
    extraction_ratio : float
        Systemic oxygen extraction ratio (fraction in [0, 1]).
    """

    vo2_ml_min: float
    vo2_l_min: float
    vo2_ml_kg_min: float | None
    do2_ml_min: float
    cao2_ml_dl: float
    cvo2_ml_dl: float
    av_o2_diff_ml_dl: float
    extraction_ratio: float


@dataclass(frozen=True)
class WagnerResult:
    """Result bundle for Wagner convective-diffusive VO2max equilibrium.

    Attributes
    ----------
    vo2max_ml_min : float
        Equilibrium maximal oxygen uptake in mL O2 / min.
    vo2max_l_min : float
        Equilibrium maximal oxygen uptake in L O2 / min.
    vo2max_ml_kg_min : float or None
        Mass-specific VO2max in mL O2 / kg / min when ``body_mass_kg`` is
        provided, else ``None``.
    pvo2_mmhg : float
        Equilibrium effluent venous oxygen partial pressure in mmHg.
    mean_pcap_o2_mmhg : float
        Mean capillary oxygen partial pressure at equilibrium in mmHg.
    do2_ml_min : float
        Systemic arterial oxygen delivery in mL O2 / min.
    cao2_ml_dl : float
        Arterial blood oxygen content in mL O2 / dL blood.
    cvo2_ml_dl : float
        Equilibrium venous blood oxygen content in mL O2 / dL blood.
    sao2 : float
        Arterial functional oxygen saturation (fraction in [0, 1]).
    svo2 : float
        Equilibrium venous functional oxygen saturation (fraction in [0, 1]).
    extraction_ratio : float
        Oxygen extraction ratio ``vo2max_ml_min / do2_ml_min`` (in [0, 1]).
    cardiac_output_l_min : float
        Cardiac output in L / min.
    dmo2_ml_min_mmhg : float
        Muscle/peripheral O2 diffusing capacity in mL O2 / min / mmHg.
    po2_arterial_mmhg : float
        Arterial oxygen partial pressure in mmHg.
    po2_mito_mmhg : float
        Mitochondrial sink oxygen partial pressure in mmHg.
    method : str
        Mean capillary PO2 method used (``"linear"`` or ``"bohr"``).
    pvo2_grid_mmhg : numpy.ndarray
        Venous PO2 grid on ``[0, po2_arterial]`` in mmHg (length ``n_points``).
    convective_vo2_ml_min : numpy.ndarray
        Convective O2 delivery curve on ``pvo2_grid_mmhg`` in mL O2 / min.
    diffusive_vo2_ml_min : numpy.ndarray
        Diffusive O2 flux curve on ``pvo2_grid_mmhg`` in mL O2 / min.
    """

    vo2max_ml_min: float
    vo2max_l_min: float
    vo2max_ml_kg_min: float | None
    pvo2_mmhg: float
    mean_pcap_o2_mmhg: float
    do2_ml_min: float
    cao2_ml_dl: float
    cvo2_ml_dl: float
    sao2: float
    svo2: float
    extraction_ratio: float
    cardiac_output_l_min: float
    dmo2_ml_min_mmhg: float
    po2_arterial_mmhg: float
    po2_mito_mmhg: float
    method: str
    pvo2_grid_mmhg: NDArray[np.float64]
    convective_vo2_ml_min: NDArray[np.float64]
    diffusive_vo2_ml_min: NDArray[np.float64]


def vo2_fick(
    cardiac_output_l_min: ArrayLike,
    cao2_ml_dl: ArrayLike,
    cvo2_ml_dl: ArrayLike,
    *,
    body_mass_kg: ArrayLike | None = None,
) -> ScalarOrArray:
    """Calculate whole-body oxygen uptake (VO2) via the Fick principle.

    .. math::

        \\dot{V}_{\\text{O}_2} =
        Q \\cdot (C_{a\\text{O}_2} - C_{v\\text{O}_2}) \\cdot 10

    Parameters
    ----------
    cardiac_output_l_min : float or array_like
        Cardiac output in L / min (must be finite and >= 0).
    cao2_ml_dl : float or array_like
        Arterial blood oxygen content in mL O2 / dL blood (finite and >= 0).
    cvo2_ml_dl : float or array_like
        Mixed venous blood oxygen content in mL O2 / dL blood
        (finite, >= 0, and <= ``cao2_ml_dl``).
    body_mass_kg : float or array_like, optional
        Body mass in kg (must be finite and > 0). When provided, returns
        mass-specific VO2 in mL O2 / kg / min instead of mL O2 / min.

    Returns
    -------
    float or numpy.ndarray
        Oxygen consumption in mL O2 / min (or mL O2 / kg / min if
        ``body_mass_kg`` is provided).
    """
    q_arr, q_scalar = _as_float_array(cardiac_output_l_min)
    ca_arr, ca_scalar = _as_float_array(cao2_ml_dl)
    cv_arr, cv_scalar = _as_float_array(cvo2_ml_dl)

    if not np.all(np.isfinite(q_arr) & (q_arr >= 0.0)):
        raise ValueError(
            "cardiac_output_l_min must be finite and non-negative (>= 0 L/min)."
        )
    if not np.all(np.isfinite(ca_arr) & (ca_arr >= 0.0)):
        raise ValueError(
            "cao2_ml_dl must be finite and non-negative (>= 0 mL O2/dL)."
        )
    if not np.all(np.isfinite(cv_arr) & (cv_arr >= 0.0)):
        raise ValueError(
            "cvo2_ml_dl must be finite and non-negative (>= 0 mL O2/dL)."
        )
    if np.any(cv_arr > ca_arr):
        raise ValueError("cvo2_ml_dl must not exceed cao2_ml_dl.")

    vo2 = q_arr * (ca_arr - cv_arr) * 10.0
    is_scalar = q_scalar and ca_scalar and cv_scalar

    if body_mass_kg is not None:
        mass_arr, mass_scalar = _as_float_array(body_mass_kg)
        if not np.all(np.isfinite(mass_arr) & (mass_arr > 0.0)):
            raise ValueError(
                "body_mass_kg must be finite and strictly positive (> 0 kg)."
            )
        vo2 = vo2 / mass_arr
        is_scalar = is_scalar and mass_scalar

    return _unwrap_if_scalar(np.asarray(vo2, dtype=np.float64), is_scalar)


def fick_from_states(
    cardiac_output_l_min: float,
    po2_arterial: float = STANDARD_ARTERIAL_PO2,
    po2_venous: float = STANDARD_VENOUS_PO2,
    *,
    arterial_state: PhysiologicalState | None = None,
    venous_state: PhysiologicalState | None = None,
    body_mass_kg: float | None = None,
    hufner: float = HUFNER_CONSTANT,
    solubility: float = O2_SOLUBILITY_PLASMA,
) -> FickResult:
    """Calculate Fick oxygen consumption from arterial and venous states.

    Computes functional O2 saturation (incorporating Dash allosteric effects,
    COHb/MetHb left-shift, and HbF) and blood O2 content (using
    ``state.functional_hb_g_dl``) for both arterial and mixed venous blood.

    Parameters
    ----------
    cardiac_output_l_min : float
        Cardiac output in L / min (must be finite and >= 0).
    po2_arterial : float, default=100.0
        Arterial oxygen partial pressure in mmHg (must be finite and >= 0).
    po2_venous : float, default=40.0
        Mixed venous oxygen partial pressure in mmHg (must be finite and >= 0).
    arterial_state : PhysiologicalState, optional
        Arterial physiological parameter bundle (defaults to ``STANDARD_STATE``).
    venous_state : PhysiologicalState, optional
        Mixed venous physiological parameter bundle (defaults to ``arterial_state``).
    body_mass_kg : float, optional
        Body mass in kg (must be finite and > 0 if provided).
    hufner : float, default=1.34
        Hufner's constant in mL O2 / g Hb (must be finite and > 0).
    solubility : float, default=0.0031
        Bunsen O2 solubility in mL O2 / dL blood / mmHg (must be finite and > 0).

    Returns
    -------
    FickResult
        Frozen dataclass summarizing VO2, DO2, O2 contents, and extraction ratio.
    """
    if not math.isfinite(cardiac_output_l_min) or cardiac_output_l_min < 0.0:
        raise ValueError(
            "cardiac_output_l_min must be finite and non-negative (>= 0 L/min)."
        )
    if not math.isfinite(po2_arterial) or po2_arterial < 0.0:
        raise ValueError("po2_arterial must be finite and non-negative (>= 0 mmHg).")
    if not math.isfinite(po2_venous) or po2_venous < 0.0:
        raise ValueError("po2_venous must be finite and non-negative (>= 0 mmHg).")
    if not math.isfinite(hufner) or hufner <= 0.0:
        raise ValueError("hufner must be finite and strictly positive (> 0).")
    if not math.isfinite(solubility) or solubility <= 0.0:
        raise ValueError("solubility must be finite and strictly positive (> 0).")
    if body_mass_kg is not None and (
        not math.isfinite(body_mass_kg) or body_mass_kg <= 0.0
    ):
        raise ValueError(
            "body_mass_kg must be finite and strictly positive (> 0 kg)."
        )

    art_st = arterial_state if arterial_state is not None else STANDARD_STATE
    ven_st = venous_state if venous_state is not None else art_st

    sao2 = float(functional_so2(po2_arterial, state=art_st))
    svo2 = float(functional_so2(po2_venous, state=ven_st))

    cao2 = float(
        blood_oxygen_content(
            po2_arterial, sao2, state=art_st, hufner=hufner, solubility=solubility
        )
    )
    cvo2 = float(
        blood_oxygen_content(
            po2_venous, svo2, state=ven_st, hufner=hufner, solubility=solubility
        )
    )

    if cvo2 > cao2 + 1e-12:
        raise ValueError(
            f"Venous O2 content ({cvo2:.4f} mL O2/dL) exceeds arterial O2 content "
            f"({cao2:.4f} mL O2/dL)."
        )

    av_diff = max(cao2 - cvo2, 0.0)
    do2 = float(oxygen_delivery(cardiac_output_l_min, cao2))
    vo2 = float(cardiac_output_l_min * av_diff * 10.0)
    vo2_l = vo2 / 1000.0
    vo2_kg = (vo2 / float(body_mass_kg)) if body_mass_kg is not None else None
    oer = av_diff / cao2 if cao2 > 0.0 else 0.0

    return FickResult(
        vo2_ml_min=vo2,
        vo2_l_min=vo2_l,
        vo2_ml_kg_min=vo2_kg,
        do2_ml_min=do2,
        cao2_ml_dl=cao2,
        cvo2_ml_dl=cvo2,
        av_o2_diff_ml_dl=av_diff,
        extraction_ratio=oer,
    )


def _validate_wagner_inputs(
    cardiac_output_l_min: float,
    dmo2_ml_min_mmhg: float,
    po2_arterial: float,
    po2_mito: float,
    k_cap: float,
    method: str,
    body_mass_kg: float | None,
    hufner: float,
    solubility: float,
    n_points: int,
) -> None:
    """Validate scalar inputs for Wagner convective-diffusive equilibrium."""
    if not math.isfinite(cardiac_output_l_min) or cardiac_output_l_min < 0.0:
        raise ValueError(
            "cardiac_output_l_min must be finite and non-negative (>= 0 L/min)."
        )
    if not math.isfinite(dmo2_ml_min_mmhg) or dmo2_ml_min_mmhg < 0.0:
        raise ValueError(
            "dmo2_ml_min_mmhg must be finite and non-negative (>= 0 mL O2/min/mmHg)."
        )
    if not math.isfinite(po2_arterial) or po2_arterial <= 0.0:
        raise ValueError(
            "po2_arterial must be finite and strictly positive (> 0 mmHg)."
        )
    if not math.isfinite(po2_mito) or not (0.0 <= po2_mito < po2_arterial):
        raise ValueError(
            "po2_mito must be finite and satisfy 0 <= po2_mito < po2_arterial."
        )
    if not math.isfinite(k_cap) or k_cap <= 0.0:
        raise ValueError("k_cap must be finite and strictly positive (> 0).")
    if method not in ("linear", "bohr"):
        raise ValueError(f"method must be 'linear' or 'bohr', got {method!r}.")
    if body_mass_kg is not None and (
        not math.isfinite(body_mass_kg) or body_mass_kg <= 0.0
    ):
        raise ValueError(
            "body_mass_kg must be finite and strictly positive (> 0 kg)."
        )
    if not math.isfinite(hufner) or hufner <= 0.0:
        raise ValueError("hufner must be finite and strictly positive (> 0).")
    if not math.isfinite(solubility) or solubility <= 0.0:
        raise ValueError("solubility must be finite and strictly positive (> 0).")
    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, (int, np.integer))
        or n_points < 2
    ):
        raise ValueError("n_points must be an integer >= 2.")


def wagner_vo2max(
    cardiac_output_l_min: float = 20.0,
    dmo2_ml_min_mmhg: float = 70.0,
    po2_arterial: float = STANDARD_ARTERIAL_PO2,
    *,
    state: PhysiologicalState | None = None,
    arterial_state: PhysiologicalState | None = None,
    venous_state: PhysiologicalState | None = None,
    po2_mito: float = 0.0,
    k_cap: float = 2.0,
    method: Literal["linear", "bohr"] = "linear",
    body_mass_kg: float | None = None,
    hufner: float = HUFNER_CONSTANT,
    solubility: float = O2_SOLUBILITY_PLASMA,
    n_points: int = 101,
) -> WagnerResult:
    """Solve Wagner's convective-diffusive O2 transport equilibrium for VO2max.

    Finds the unique effluent venous PO2 (``PvO2``) where Fick convective O2
    delivery equals diffusive O2 transfer from capillary blood to mitochondria:

    .. math::

        \\dot{V}_{\\text{O}_2}
        = Q (C_{a\\text{O}_2} - C_{v\\text{O}_2}(P_{v\\text{O}_2})) \\cdot 10
        = D_{M\\text{O}_2}
        (\\bar{P}_{\\text{cap,O}_2}(P_{v\\text{O}_2}) - P_{\\text{mito,O}_2})

    Parameters
    ----------
    cardiac_output_l_min : float, default=20.0
        Maximal cardiac output in L / min (must be finite and >= 0).
    dmo2_ml_min_mmhg : float, default=70.0
        Peripheral/muscle O2 diffusing capacity in mL O2 / min / mmHg
        (must be finite and >= 0).
    po2_arterial : float, default=100.0
        Arterial oxygen partial pressure in mmHg (must be finite and > 0).
    state : PhysiologicalState, optional
        Shared physiological parameter bundle for arterial and venous blood
        (defaults to ``STANDARD_STATE``).
    arterial_state : PhysiologicalState, optional
        Arterial physiological parameter bundle (overrides ``state``).
    venous_state : PhysiologicalState, optional
        Capillary/venous physiological parameter bundle (overrides ``state``).
    po2_mito : float, default=0.0
        Mitochondrial O2 partial pressure sink in mmHg
        (``0 <= po2_mito < po2_arterial``).
    k_cap : float, default=2.0
        Linear capillary-to-venous PO2 proportionality factor
        ``Pcap = k_cap * PvO2`` used when ``method="linear"`` (> 0).
    method : {"linear", "bohr"}, default="linear"
        Mean capillary PO2 model: linear proportionality (``"linear"``) or
        exact Bohr-integrated capillary profile (``"bohr"``).
    body_mass_kg : float, optional
        Body mass in kg (must be finite and > 0 if provided).
    hufner : float, default=1.34
        Hufner's constant in mL O2 / g Hb (must be finite and > 0).
    solubility : float, default=0.0031
        Bunsen O2 solubility in mL O2 / dL blood / mmHg (must be finite and > 0).
    n_points : int, default=101
        Number of evaluation points for ``pvo2_grid_mmhg`` (must be >= 2).

    Returns
    -------
    WagnerResult
        Frozen dataclass containing VO2max, equilibrium PvO2, mean capillary PO2,
        DO2, CaO2, CvO2, saturations, extraction ratio, and plotted curves.
    """
    _validate_wagner_inputs(
        cardiac_output_l_min=cardiac_output_l_min,
        dmo2_ml_min_mmhg=dmo2_ml_min_mmhg,
        po2_arterial=po2_arterial,
        po2_mito=po2_mito,
        k_cap=k_cap,
        method=method,
        body_mass_kg=body_mass_kg,
        hufner=hufner,
        solubility=solubility,
        n_points=n_points,
    )

    art_st = (
        arterial_state
        if arterial_state is not None
        else (state if state is not None else STANDARD_STATE)
    )
    ven_st = (
        venous_state
        if venous_state is not None
        else (state if state is not None else STANDARD_STATE)
    )

    def content_ven(po2_val: ArrayLike) -> ScalarOrArray:
        so2_val = functional_so2(po2_val, state=ven_st)
        return blood_oxygen_content(
            po2_val, so2_val, state=ven_st, hufner=hufner, solubility=solubility
        )

    sao2 = float(functional_so2(po2_arterial, state=art_st))
    cao2 = float(
        blood_oxygen_content(
            po2_arterial, sao2, state=art_st, hufner=hufner, solubility=solubility
        )
    )
    do2 = float(oxygen_delivery(cardiac_output_l_min, cao2))

    def conv_vo2(pv: float) -> float:
        return float(
            cardiac_output_l_min * (cao2 - float(content_ven(pv))) * 10.0
        )

    def mean_pcap(pv: float) -> float:
        if method == "linear":
            return float(k_cap * pv)
        if pv <= po2_mito + 1e-7:
            return float(po2_mito)
        if pv >= po2_arterial - 1e-9:
            return float(po2_arterial)
        grid = (
            np.geomspace(pv - po2_mito, po2_arterial - po2_mito, 400) + po2_mito
        )
        c_grid = np.asarray(content_ven(grid), dtype=np.float64)
        dc = np.diff(c_grid)
        p_mid = 0.5 * (grid[:-1] + grid[1:])
        bohr_int = float(np.sum(dc / (p_mid - po2_mito)))
        if bohr_int <= 0.0:
            return float(pv)
        return float(po2_mito + float(c_grid[-1] - c_grid[0]) / bohr_int)

    def diff_vo2(pv: float) -> float:
        return float(dmo2_ml_min_mmhg * max(mean_pcap(pv) - po2_mito, 0.0))

    if cardiac_output_l_min == 0.0 or cao2 == 0.0:
        vo2max = 0.0
        pvo2 = (
            min(float(po2_mito) / float(k_cap), float(po2_arterial))
            if method == "linear"
            else float(po2_mito)
        )
    elif dmo2_ml_min_mmhg == 0.0:
        vo2max = 0.0
        pvo2 = float(po2_arterial)
    else:
        lo = 0.0 if method == "linear" else float(po2_mito) + 1e-6
        hi = float(po2_arterial)
        while conv_vo2(hi) - diff_vo2(hi) > 0.0:
            hi *= 2.0
            if hi > 1.0e6:
                raise RuntimeError(
                    "Failed to bracket Wagner equilibrium PvO2."
                )
        if conv_vo2(lo) - diff_vo2(lo) <= 0.0:
            pvo2 = lo
            vo2max = max(conv_vo2(pvo2), 0.0)
        else:
            pvo2 = float(
                brentq(
                    lambda pv: conv_vo2(pv) - diff_vo2(pv),
                    lo,
                    hi,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )
            vo2max = float(diff_vo2(pvo2))

    svo2 = float(functional_so2(pvo2, state=ven_st))
    cvo2 = float(content_ven(pvo2))
    mean_pcap_val = float(mean_pcap(pvo2))
    oer = vo2max / do2 if do2 > 0.0 else 0.0
    vo2max_l = vo2max / 1000.0
    vo2max_kg = (vo2max / float(body_mass_kg)) if body_mass_kg is not None else None

    pvo2_grid = np.linspace(0.0, float(po2_arterial), int(n_points), dtype=np.float64)
    c_ven_grid = np.asarray(content_ven(pvo2_grid), dtype=np.float64)
    conv_grid = np.asarray(
        cardiac_output_l_min * (cao2 - c_ven_grid) * 10.0, dtype=np.float64
    )
    diff_grid = np.array([diff_vo2(float(pv)) for pv in pvo2_grid], dtype=np.float64)

    return WagnerResult(
        vo2max_ml_min=vo2max,
        vo2max_l_min=vo2max_l,
        vo2max_ml_kg_min=vo2max_kg,
        pvo2_mmhg=pvo2,
        mean_pcap_o2_mmhg=mean_pcap_val,
        do2_ml_min=do2,
        cao2_ml_dl=cao2,
        cvo2_ml_dl=cvo2,
        sao2=sao2,
        svo2=svo2,
        extraction_ratio=oer,
        cardiac_output_l_min=float(cardiac_output_l_min),
        dmo2_ml_min_mmhg=float(dmo2_ml_min_mmhg),
        po2_arterial_mmhg=float(po2_arterial),
        po2_mito_mmhg=float(po2_mito),
        method=method,
        pvo2_grid_mmhg=pvo2_grid,
        convective_vo2_ml_min=conv_grid,
        diffusive_vo2_ml_min=diff_grid,
    )
