"""Dyshemoglobin (COHb, MetHb) and fetal hemoglobin (HbF) O2 dissociation models.

Implements mechanistic extensions of the Dash, Korman & Bassingthwaighte (2016)
hemoglobin-oxygen equilibrium model to account for:

- **Fetal hemoglobin (HbF)**: Lower intrinsic P50 (19.0 mmHg) and attenuated
  2,3-BPG sensitivity (25% of HbA) per Bunn & Briehl (1970) and
  Delivoria-Papadopoulos et al. (1971).
- **Carboxyhemoglobin (COHb)** and **Methemoglobin (MetHb)**: Non-O2-binding
  species that lock partially liganded/oxidized tetramers toward the high-affinity
  R-state, producing a left-shift in P50 and attenuated Hill cooperativity
  (Roughton & Darling, 1944; Darling & Roughton, 1942; Okada et al., 1976).
- **Functional vs. Fractional Saturation**: Explicit separation between
  functional O2 saturation ``O2Hb / (O2Hb + HHb)`` and co-oximetry fractional
  oxyhemoglobin ``O2Hb / Hb_total`` satisfying
  ``FO2Hb + FHHb + FCOHb + FMetHb = 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from rbc_oxy.constants import (
    COHB_SHIFT_COEFF,
    HBF_BPG_SENSITIVITY_FACTOR,
    METHB_SHIFT_COEFF,
    STANDARD_BPG_MM,
    STANDARD_HBF_P50,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import (
    HILL_ALPHA,
    HILL_BETA,
    HILL_GAMMA,
    _as_float_array,
    _resolve_state_params,
    _unwrap_if_scalar,
    hill_n_dash,
    p50_dash,
)

ScalarOrArray = Union[float, NDArray[np.float64]]


@dataclass(frozen=True)
class DyshemoglobinResult:
    """Output of the coupled HbA / HbF / COHb / MetHb equilibrium calculation.

    Attributes
    ----------
    functional_so2 : float or numpy.ndarray
        Oxygen saturation of reversible O2-binding hemoglobin
        ``O2Hb / (O2Hb + HHb)`` in [0, 1] (or [0, 100]% if ``as_percent=True``).
        Equals ``0.0`` when ``f_cohb + f_methb == 1.0``.
    fractional_fo2hb : float or numpy.ndarray
        Co-oximetry oxyhemoglobin fraction of total hemoglobin
        ``O2Hb / Hb_total = functional_so2 * (1 - f_cohb - f_methb)`` in [0, 1]
        (or [0, 100]% if ``as_percent=True``).
    fractional_fhhb : float or numpy.ndarray
        Co-oximetry deoxyhemoglobin fraction of total hemoglobin
        ``HHb / Hb_total = (1 - functional_so2) * (1 - f_cohb - f_methb)``
        in [0, 1] (or [0, 100]% if ``as_percent=True``).
    f_cohb : float or numpy.ndarray
        Carboxyhemoglobin fraction of total hemoglobin in [0, 1]
        (or [0, 100]% if ``as_percent=True``).
    f_methb : float or numpy.ndarray
        Methemoglobin fraction of total hemoglobin in [0, 1]
        (or [0, 100]% if ``as_percent=True``).
    f_hbf : float or numpy.ndarray
        Fetal hemoglobin fraction of total hemoglobin in [0, 1]
        (or [0, 100]% if ``as_percent=True``).
    p50_hba_eff : float or numpy.ndarray
        Effective adult hemoglobin (HbA) P50 in mmHg after allosteric and
        COHb/MetHb R-state left-shift.
    p50_hbf_eff : float or numpy.ndarray
        Effective fetal hemoglobin (HbF) P50 in mmHg after attenuated 2,3-BPG,
        pH/PCO2/temperature, and COHb/MetHb R-state left-shift.
    """

    functional_so2: ScalarOrArray
    fractional_fo2hb: ScalarOrArray
    fractional_fhhb: ScalarOrArray
    f_cohb: ScalarOrArray
    f_methb: ScalarOrArray
    f_hbf: ScalarOrArray
    p50_hba_eff: ScalarOrArray
    p50_hbf_eff: ScalarOrArray


def _resolve_dyshemoglobin_fractions(
    f_cohb: ArrayLike | None,
    f_methb: ArrayLike | None,
    f_hbf: ArrayLike | None,
    state: PhysiologicalState | None,
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Resolve dyshemoglobin and HbF fractions from kwargs and optional state."""
    base_cohb = state.f_cohb if state is not None else 0.0
    base_methb = state.f_methb if state is not None else 0.0
    base_hbf = state.f_hbf if state is not None else 0.0

    return (
        base_cohb if f_cohb is None else f_cohb,
        base_methb if f_methb is None else f_methb,
        base_hbf if f_hbf is None else f_hbf,
    )


def _validate_fractions(
    f_cohb_arr: NDArray[np.float64],
    f_methb_arr: NDArray[np.float64],
    f_hbf_arr: NDArray[np.float64],
) -> None:
    """Validate dyshemoglobin and HbF fractions in [0, 1] with sum <= 1."""
    if not np.all(
        np.isfinite(f_cohb_arr) & (f_cohb_arr >= 0.0) & (f_cohb_arr <= 1.0)
    ):
        raise ValueError("f_cohb must be finite and within [0, 1].")
    if not np.all(
        np.isfinite(f_methb_arr) & (f_methb_arr >= 0.0) & (f_methb_arr <= 1.0)
    ):
        raise ValueError("f_methb must be finite and within [0, 1].")
    if not np.all(np.isfinite(f_hbf_arr) & (f_hbf_arr >= 0.0) & (f_hbf_arr <= 1.0)):
        raise ValueError("f_hbf must be finite and within [0, 1].")
    total = f_cohb_arr + f_methb_arr + f_hbf_arr
    if not np.all(total <= 1.0 + 1e-12):
        raise ValueError(
            "Combined fraction (f_cohb + f_methb + f_hbf) must be <= 1.0."
        )


def _hill_saturation(
    po2_arr: NDArray[np.float64],
    p50_arr: NDArray[np.float64],
    n_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate (PO2 / P50)^n / (1 + (PO2 / P50)^n) cleanly at 0 and large PO2."""
    ratio = po2_arr / p50_arr
    with np.errstate(over="ignore", invalid="ignore"):
        ratio_n = np.power(ratio, n_arr)
        sat = np.where(np.isinf(ratio_n), 1.0, ratio_n / (1.0 + ratio_n))
    return np.asarray(np.where(po2_arr == 0.0, 0.0, sat), dtype=np.float64)


def p50_hbf(
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    p50_s: ArrayLike = STANDARD_HBF_P50,
    bpg_sensitivity: ArrayLike = HBF_BPG_SENSITIVITY_FACTOR,
) -> ScalarOrArray:
    """Calculate fetal hemoglobin (HbF) P50 in mmHg.

    Applies the Dash et al. (2016) allosteric shifts for pH, PCO2, and
    temperature around ``p50_s=19.0`` mmHg, with 2,3-BPG responsiveness
    attenuated by ``bpg_sensitivity`` (default 0.25 per Bunn & Briehl, 1970;
    Delivoria-Papadopoulos et al., 1971).

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular
        erythrocyte pH (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
        Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    p50_s : float or array_like, default=19.0
        Reference HbF P50 at standard conditions in mmHg (must be > 0).
    bpg_sensitivity : float or array_like, default=0.25
        Relative 2,3-BPG sensitivity of HbF compared to HbA in [0, 1].

    Returns
    -------
    float or numpy.ndarray
        Apparent fetal hemoglobin P50 in mmHg.
    """
    ph_val, pco2_val, bpg_val, temp_val = _resolve_state_params(
        ph, pco2, bpg_mm, temp_c, state
    )

    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    sens_arr, sens_scalar = _as_float_array(bpg_sensitivity)

    if not np.all(np.isfinite(bpg_arr) & (bpg_arr >= 0.0)):
        raise ValueError("bpg_mm must be finite and non-negative (>= 0 mM).")
    if not np.all(np.isfinite(sens_arr) & (sens_arr >= 0.0) & (sens_arr <= 1.0)):
        raise ValueError("bpg_sensitivity must be finite and within [0, 1].")

    bpg_eff = STANDARD_BPG_MM + sens_arr * (bpg_arr - STANDARD_BPG_MM)
    bpg_eff_arg: ArrayLike = (
        float(bpg_eff.item()) if (bpg_scalar and sens_scalar) else bpg_eff
    )

    return p50_dash(
        ph=ph_val,
        pco2=pco2_val,
        bpg_mm=bpg_eff_arg,
        temp_c=temp_val,
        is_blood_ph=is_blood_ph,
        p50_s=p50_s,
    )


def so2_hbf(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    p50_s: ArrayLike = STANDARD_HBF_P50,
    bpg_sensitivity: ArrayLike = HBF_BPG_SENSITIVITY_FACTOR,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate pure fetal hemoglobin (HbF) oxygen saturation.

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    p50_s : float or array_like, default=19.0
        Reference HbF P50 at standard conditions in mmHg.
    bpg_sensitivity : float or array_like, default=0.25
        Relative 2,3-BPG sensitivity of HbF compared to HbA in [0, 1].
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Fetal hemoglobin O2 saturation in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0.0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    p50_val = p50_hbf(
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        state=state,
        is_blood_ph=is_blood_ph,
        p50_s=p50_s,
        bpg_sensitivity=bpg_sensitivity,
    )
    p50_arr, p50_scalar = _as_float_array(p50_val)
    n_arr = np.asarray(hill_n_dash(po2_arr), dtype=np.float64)

    sat = _hill_saturation(po2_arr, p50_arr, n_arr)
    if as_percent:
        sat = sat * 100.0

    return _unwrap_if_scalar(sat, po2_scalar and p50_scalar)


def _prepare_effective_parameters(
    ph: ArrayLike | None,
    pco2: ArrayLike | None,
    bpg_mm: ArrayLike | None,
    temp_c: ArrayLike | None,
    f_cohb: ArrayLike | None,
    f_methb: ArrayLike | None,
    f_hbf: ArrayLike | None,
    state: PhysiologicalState | None,
    is_blood_ph: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    bool,
    bool,
    bool,
    bool,
]:
    """Validate and compute effective HbA/HbF P50s and dyshemoglobin arrays."""
    ph_val, pco2_val, bpg_val, temp_val = _resolve_state_params(
        ph, pco2, bpg_mm, temp_c, state
    )
    cohb_val, methb_val, hbf_val = _resolve_dyshemoglobin_fractions(
        f_cohb, f_methb, f_hbf, state
    )

    f_cohb_arr, f_cohb_scalar = _as_float_array(cohb_val)
    f_methb_arr, f_methb_scalar = _as_float_array(methb_val)
    f_hbf_arr, f_hbf_scalar = _as_float_array(hbf_val)
    _validate_fractions(f_cohb_arr, f_methb_arr, f_hbf_arr)

    p50_hba_base = p50_dash(
        ph=ph_val,
        pco2=pco2_val,
        bpg_mm=bpg_val,
        temp_c=temp_val,
        is_blood_ph=is_blood_ph,
    )
    p50_hbf_base = p50_hbf(
        ph=ph_val,
        pco2=pco2_val,
        bpg_mm=bpg_val,
        temp_c=temp_val,
        is_blood_ph=is_blood_ph,
    )
    p50_hba_arr, p50_base_scalar = _as_float_array(p50_hba_base)
    p50_hbf_arr, _ = _as_float_array(p50_hbf_base)

    shift_factor = np.exp(
        -COHB_SHIFT_COEFF * f_cohb_arr - METHB_SHIFT_COEFF * f_methb_arr
    )
    p50_hba_eff = np.asarray(p50_hba_arr * shift_factor, dtype=np.float64)
    p50_hbf_eff = np.asarray(p50_hbf_arr * shift_factor, dtype=np.float64)

    p50_eff_scalar = p50_base_scalar and f_cohb_scalar and f_methb_scalar
    return (
        p50_hba_eff,
        p50_hbf_eff,
        f_cohb_arr,
        f_methb_arr,
        f_hbf_arr,
        p50_eff_scalar,
        f_cohb_scalar,
        f_methb_scalar,
        f_hbf_scalar,
    )


def dyshemoglobin_equilibrium(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    f_cohb: ArrayLike | None = None,
    f_methb: ArrayLike | None = None,
    f_hbf: ArrayLike | None = None,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    as_percent: bool = False,
) -> DyshemoglobinResult:
    """Evaluate coupled HbA, HbF, COHb, and MetHb oxygen equilibrium.

    Computes both functional oxygen saturation ``O2Hb / (O2Hb + HHb)`` and
    co-oximetry fractional species (``FO2Hb``, ``FHHb``, ``FCOHb``, ``FMetHb``)
    accounting for COHb/MetHb R-state left-shift, cooperativity attenuation,
    and fetal hemoglobin (HbF) oxygen affinity.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
        Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
        Overrides ``state.temp_c``.
    f_cohb : float or array_like, optional
        Carboxyhemoglobin fraction in [0, 1] (default 0.0).
        Overrides ``state.f_cohb``.
    f_methb : float or array_like, optional
        Methemoglobin fraction in [0, 1] (default 0.0).
        Overrides ``state.f_methb``.
    f_hbf : float or array_like, optional
        Fetal hemoglobin fraction in [0, 1] (default 0.0).
        Overrides ``state.f_hbf``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    as_percent : bool, default=False
        If True, return saturations and hemoglobin fractions on a 0–100% scale
        instead of 0–1 fractions (``p50_hba_eff`` and ``p50_hbf_eff`` remain
        in mmHg).

    Returns
    -------
    DyshemoglobinResult
        Frozen dataclass containing functional and fractional saturations,
        hemoglobin fractions, and effective HbA/HbF P50 values (mmHg).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0.0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    (
        p50_hba_eff,
        p50_hbf_eff,
        f_cohb_arr,
        f_methb_arr,
        f_hbf_arr,
        p50_eff_scalar,
        f_cohb_scalar,
        f_methb_scalar,
        f_hbf_scalar,
    ) = _prepare_effective_parameters(
        ph, pco2, bpg_mm, temp_c, f_cohb, f_methb, f_hbf, state, is_blood_ph
    )

    nh_arr = np.asarray(hill_n_dash(po2_arr), dtype=np.float64)
    locked_bias = np.clip(f_cohb_arr + 0.5 * f_methb_arr, 0.0, 1.0)
    n_eff = np.asarray(1.0 + (nh_arr - 1.0) * (1.0 - locked_bias), dtype=np.float64)

    s_hba = _hill_saturation(po2_arr, p50_hba_eff, n_eff)
    s_hbf = _hill_saturation(po2_arr, p50_hbf_eff, n_eff)

    f_func = np.maximum(0.0, 1.0 - f_cohb_arr - f_methb_arr)
    safe_f_func = np.where(f_func > 1e-15, f_func, 1.0)
    w_hbf = np.where(f_func > 1e-15, np.clip(f_hbf_arr / safe_f_func, 0.0, 1.0), 0.0)
    func_so2 = np.asarray(
        np.where(f_func > 1e-15, (1.0 - w_hbf) * s_hba + w_hbf * s_hbf, 0.0),
        dtype=np.float64,
    )

    fo2hb = np.asarray(func_so2 * f_func, dtype=np.float64)
    fhhb = np.asarray((1.0 - func_so2) * f_func, dtype=np.float64)

    scale = 100.0 if as_percent else 1.0
    all_scalar = po2_scalar and p50_eff_scalar and f_hbf_scalar

    return DyshemoglobinResult(
        functional_so2=_unwrap_if_scalar(func_so2 * scale, all_scalar),
        fractional_fo2hb=_unwrap_if_scalar(fo2hb * scale, all_scalar),
        fractional_fhhb=_unwrap_if_scalar(fhhb * scale, all_scalar),
        f_cohb=_unwrap_if_scalar(f_cohb_arr * scale, f_cohb_scalar),
        f_methb=_unwrap_if_scalar(f_methb_arr * scale, f_methb_scalar),
        f_hbf=_unwrap_if_scalar(f_hbf_arr * scale, f_hbf_scalar),
        p50_hba_eff=_unwrap_if_scalar(p50_hba_eff, p50_eff_scalar),
        p50_hbf_eff=_unwrap_if_scalar(p50_hbf_eff, p50_eff_scalar),
    )


def functional_so2(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    f_cohb: ArrayLike | None = None,
    f_methb: ArrayLike | None = None,
    f_hbf: ArrayLike | None = None,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate functional O2 saturation ``O2Hb / (O2Hb + HHb)``.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    f_cohb : float or array_like, optional
        Carboxyhemoglobin fraction in [0, 1] (default 0.0).
    f_methb : float or array_like, optional
        Methemoglobin fraction in [0, 1] (default 0.0).
    f_hbf : float or array_like, optional
        Fetal hemoglobin fraction in [0, 1] (default 0.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Functional oxygen saturation in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    return dyshemoglobin_equilibrium(
        po2=po2,
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        f_cohb=f_cohb,
        f_methb=f_methb,
        f_hbf=f_hbf,
        state=state,
        is_blood_ph=is_blood_ph,
        as_percent=as_percent,
    ).functional_so2


def fractional_fo2hb(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    f_cohb: ArrayLike | None = None,
    f_methb: ArrayLike | None = None,
    f_hbf: ArrayLike | None = None,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate co-oximetry fractional oxyhemoglobin ``O2Hb / Hb_total``.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    f_cohb : float or array_like, optional
        Carboxyhemoglobin fraction in [0, 1] (default 0.0).
    f_methb : float or array_like, optional
        Methemoglobin fraction in [0, 1] (default 0.0).
    f_hbf : float or array_like, optional
        Fetal hemoglobin fraction in [0, 1] (default 0.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    as_percent : bool, default=False
        If True, return fraction on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Fractional oxyhemoglobin in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    return dyshemoglobin_equilibrium(
        po2=po2,
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        f_cohb=f_cohb,
        f_methb=f_methb,
        f_hbf=f_hbf,
        state=state,
        is_blood_ph=is_blood_ph,
        as_percent=as_percent,
    ).fractional_fo2hb


def _eval_scalar_functional_so2(
    po2_val: float,
    p50_hba_eff: float,
    p50_hbf_eff: float,
    locked_bias: float,
    w_hbf: float,
) -> float:
    """Fast scalar evaluation of functional SO2 for root-finding."""
    if po2_val <= 0.0:
        return 0.0
    nh = HILL_ALPHA - HILL_BETA * (10.0 ** (-(po2_val / HILL_GAMMA)))
    n_eff = 1.0 + (nh - 1.0) * (1.0 - locked_bias)
    r_a = (po2_val / p50_hba_eff) ** n_eff
    r_b = (po2_val / p50_hbf_eff) ** n_eff
    s_a = 1.0 if math.isinf(r_a) else r_a / (1.0 + r_a)
    s_b = 1.0 if math.isinf(r_b) else r_b / (1.0 + r_b)
    return (1.0 - w_hbf) * s_a + w_hbf * s_b


def _solve_single_p50_dyshemoglobin(
    p50_hba_eff: float,
    p50_hbf_eff: float,
    f_cohb: float,
    f_methb: float,
    f_hbf: float,
) -> float:
    """Solve for the exact PO2 (mmHg) where functional_so2 == 0.5."""
    f_func = 1.0 - f_cohb - f_methb
    w_hbf = min(1.0, max(0.0, f_hbf / f_func))
    locked_bias = min(1.0, max(0.0, f_cohb + 0.5 * f_methb))

    def residual(po2_guess: float) -> float:
        return (
            _eval_scalar_functional_so2(
                po2_guess, p50_hba_eff, p50_hbf_eff, locked_bias, w_hbf
            )
            - 0.5
        )

    low = 1e-6
    high = 500.0
    while residual(low) > 0.0:
        low *= 0.1
        if low < 1e-15:
            low = 0.0
            break
    while residual(high) < 0.0:
        high *= 2.0
        if high > 1.0e9:
            raise RuntimeError("Failed to bracket P50 solution for dyshemoglobin.")

    root = brentq(residual, low, high, xtol=1e-12, rtol=1e-12)
    return float(root)


def p50_dyshemoglobin(
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    f_cohb: ArrayLike | None = None,
    f_methb: ArrayLike | None = None,
    f_hbf: ArrayLike | None = None,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
) -> ScalarOrArray:
    """Calculate effective blood P50 (mmHg) at ``functional_so2 == 0.5``.

    Solves via ``scipy.optimize.brentq`` on ``[1e-6, 500.0]`` mmHg for the
    exact PO2 where functional oxygen saturation equals 0.5.

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    f_cohb : float or array_like, optional
        Carboxyhemoglobin fraction in [0, 1] (default 0.0).
    f_methb : float or array_like, optional
        Methemoglobin fraction in [0, 1] (default 0.0).
    f_hbf : float or array_like, optional
        Fetal hemoglobin fraction in [0, 1] (default 0.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).

    Returns
    -------
    float or numpy.ndarray
        Effective blood P50 in mmHg.
    """
    (
        p50_hba_eff,
        p50_hbf_eff,
        f_cohb_arr,
        f_methb_arr,
        f_hbf_arr,
        p50_eff_scalar,
        _,
        _,
        f_hbf_scalar,
    ) = _prepare_effective_parameters(
        ph, pco2, bpg_mm, temp_c, f_cohb, f_methb, f_hbf, state, is_blood_ph
    )

    if not np.all(f_cohb_arr + f_methb_arr < 1.0 - 1e-12):
        raise ValueError(
            "p50_dyshemoglobin is undefined when f_cohb + f_methb >= 1.0."
        )

    b_a, b_f, b_co, b_met, b_hbf = np.broadcast_arrays(
        p50_hba_eff, p50_hbf_eff, f_cohb_arr, f_methb_arr, f_hbf_arr
    )
    all_scalar = p50_eff_scalar and f_hbf_scalar

    if all_scalar:
        return _solve_single_p50_dyshemoglobin(
            float(b_a.item()),
            float(b_f.item()),
            float(b_co.item()),
            float(b_met.item()),
            float(b_hbf.item()),
        )

    out = np.empty(b_a.shape, dtype=np.float64)
    for idx in np.ndindex(b_a.shape):
        out[idx] = _solve_single_p50_dyshemoglobin(
            float(b_a[idx]),
            float(b_f[idx]),
            float(b_co[idx]),
            float(b_met[idx]),
            float(b_hbf[idx]),
        )
    return out


def _solve_single_po2_dyshemoglobin(
    target_so2: float,
    p50_hba_eff: float,
    p50_hbf_eff: float,
    f_cohb: float,
    f_methb: float,
    f_hbf: float,
    *,
    target: Literal["functional", "fractional"],
    rtol: float,
    xtol: float,
) -> float:
    """Invert dyshemoglobin equilibrium for a single scalar target saturation."""
    if target_so2 == 0.0:
        return 0.0

    f_func = 1.0 - f_cohb - f_methb
    w_hbf = min(1.0, max(0.0, f_hbf / f_func))
    locked_bias = min(1.0, max(0.0, f_cohb + 0.5 * f_methb))
    target_func = target_so2 if target == "functional" else target_so2 / f_func

    ratio = target_func / (1.0 - target_func)
    n_min = 1.0
    n_max = HILL_ALPHA
    p_low = min(p50_hba_eff, p50_hbf_eff)
    p_high = max(p50_hba_eff, p50_hbf_eff)
    candidates = (
        p_low * (ratio ** (1.0 / n_min)),
        p_low * (ratio ** (1.0 / n_max)),
        p_high * (ratio ** (1.0 / n_min)),
        p_high * (ratio ** (1.0 / n_max)),
    )
    low = max(1e-12, min(candidates) * 0.5)
    high = max(candidates) * 2.0

    def residual(po2_guess: float) -> float:
        return (
            _eval_scalar_functional_so2(
                po2_guess, p50_hba_eff, p50_hbf_eff, locked_bias, w_hbf
            )
            - target_func
        )

    while residual(low) > 0.0:
        low *= 0.1
        if low < 1e-15:
            low = 0.0
            break
    while residual(high) < 0.0:
        high *= 2.0
        if high > 1.0e9:
            raise RuntimeError(
                f"Failed to bracket PO2 solution for target so2={target_so2}."
            )

    root = brentq(residual, low, high, xtol=xtol, rtol=rtol)
    return float(root)


def po2_dyshemoglobin(
    so2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    f_cohb: ArrayLike | None = None,
    f_methb: ArrayLike | None = None,
    f_hbf: ArrayLike | None = None,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    is_percent: bool = False,
    target: Literal["functional", "fractional"] = "functional",
    rtol: float = 1e-12,
    xtol: float = 1e-12,
) -> ScalarOrArray:
    """Invert the dyshemoglobin model to compute PO2 (mmHg) from saturation.

    Uses ``scipy.optimize.brentq`` to solve for the oxygen partial pressure
    producing the requested functional saturation ``O2Hb / (O2Hb + HHb)`` or
    fractional oxyhemoglobin ``O2Hb / Hb_total``.

    Parameters
    ----------
    so2 : float or array_like
        Target saturation in [0, 1) (if ``target="functional"``) or
        [0, ``1 - f_cohb - f_methb``) (if ``target="fractional"``).
        Interpreted on a 0–100% scale when ``is_percent=True``.
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    f_cohb : float or array_like, optional
        Carboxyhemoglobin fraction in [0, 1] (default 0.0).
    f_methb : float or array_like, optional
        Methemoglobin fraction in [0, 1] (default 0.0).
    f_hbf : float or array_like, optional
        Fetal hemoglobin fraction in [0, 1] (default 0.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.
    target : {"functional", "fractional"}, default="functional"
        Whether ``so2`` specifies functional saturation or fractional FO2Hb.
    rtol : float, default=1e-12
        Relative tolerance for Brent root-finding.
    xtol : float, default=1e-12
        Absolute tolerance (mmHg) for Brent root-finding.

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    if target not in ("functional", "fractional"):
        raise ValueError("target must be 'functional' or 'fractional'.")
    if not math.isfinite(rtol) or rtol <= 0.0:
        raise ValueError(f"rtol must be finite and strictly positive, got {rtol}.")
    if not math.isfinite(xtol) or xtol <= 0.0:
        raise ValueError(f"xtol must be finite and strictly positive, got {xtol}.")

    so2_arr, so2_scalar = _as_float_array(so2)
    if is_percent:
        so2_arr = so2_arr / 100.0
    if not np.all(np.isfinite(so2_arr) & (so2_arr >= 0.0)):
        raise ValueError("so2 must be finite and non-negative.")

    (
        p50_hba_eff,
        p50_hbf_eff,
        f_cohb_arr,
        f_methb_arr,
        f_hbf_arr,
        p50_eff_scalar,
        _,
        _,
        f_hbf_scalar,
    ) = _prepare_effective_parameters(
        ph, pco2, bpg_mm, temp_c, f_cohb, f_methb, f_hbf, state, is_blood_ph
    )

    f_func = 1.0 - f_cohb_arr - f_methb_arr
    if target == "functional":
        if not np.all(f_func > 1e-12):
            raise ValueError(
                "po2_dyshemoglobin is undefined when f_cohb + f_methb >= 1.0."
            )
        if not np.all(so2_arr < 1.0):
            scale_msg = "[0, 100)" if is_percent else "[0, 1)"
            raise ValueError(
                f"functional so2 must lie within {scale_msg} for finite PO2 inversion."
            )
    else:
        if not np.all(so2_arr < f_func - 1e-12):
            raise ValueError(
                "fractional so2 must be strictly less than (1 - f_cohb - f_methb) "
                "for finite PO2 inversion."
            )

    b_so2, b_a, b_f, b_co, b_met, b_hbf = np.broadcast_arrays(
        so2_arr, p50_hba_eff, p50_hbf_eff, f_cohb_arr, f_methb_arr, f_hbf_arr
    )
    all_scalar = so2_scalar and p50_eff_scalar and f_hbf_scalar

    if all_scalar:
        return _solve_single_po2_dyshemoglobin(
            float(b_so2.item()),
            float(b_a.item()),
            float(b_f.item()),
            float(b_co.item()),
            float(b_met.item()),
            float(b_hbf.item()),
            target=target,
            rtol=rtol,
            xtol=xtol,
        )

    out = np.empty(b_so2.shape, dtype=np.float64)
    for idx in np.ndindex(b_so2.shape):
        out[idx] = _solve_single_po2_dyshemoglobin(
            float(b_so2[idx]),
            float(b_a[idx]),
            float(b_f[idx]),
            float(b_co[idx]),
            float(b_met[idx]),
            float(b_hbf[idx]),
            target=target,
            rtol=rtol,
            xtol=xtol,
        )
    return out
