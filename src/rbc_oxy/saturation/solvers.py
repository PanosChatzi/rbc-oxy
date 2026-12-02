"""Numerical solvers for inverting hemoglobin-oxygen dissociation models."""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from rbc_oxy.constants import PhysiologicalState
from rbc_oxy.saturation.dash import (
    HILL_ALPHA,
    HILL_BETA,
    STANDARD_W_PL,
    _as_float_array,
    _resolve_state_params,
    _unwrap_if_scalar,
    dash_oxygen_equilibrium,
    o2_solubility_dash,
    so2_dash,
)

ScalarOrArray = Union[float, NDArray[np.float64]]


def _solve_single_po2_dash(
    target_so2: float,
    ph: float,
    pco2: float,
    bpg_mm: float,
    temp_c: float,
    *,
    is_blood_ph: bool,
    w_pl: float,
    p50_var: bool,
    rtol: float,
    xtol: float,
) -> float:
    """Invert the variable-K4 Dash model for a single scalar target SO2 in [0, 1)."""
    if target_so2 == 0.0:
        return 0.0

    # Evaluate P50 once to construct a tight, guaranteed sign-changing bracket
    eq_ref = dash_oxygen_equilibrium(
        po2=1.0,
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        is_blood_ph=is_blood_ph,
        w_pl=w_pl,
        p50_var=p50_var,
        k4_var=True,
    )
    p50_val = float(eq_ref.p50)

    if np.isclose(target_so2, 0.5, rtol=0.0, atol=1e-15):
        return p50_val

    ratio = target_so2 / (1.0 - target_so2)
    n_min = HILL_ALPHA - HILL_BETA  # 1.62 (limit as PO2 -> 0)
    n_max = HILL_ALPHA  # 2.82 (limit as PO2 -> inf)

    est_a = p50_val * (ratio ** (1.0 / n_min))
    est_b = p50_val * (ratio ** (1.0 / n_max))
    low = min(est_a, est_b) * 0.5
    high = max(est_a, est_b) * 2.0

    def residual(po2_guess: float) -> float:
        return (
            float(
                so2_dash(
                    po2=po2_guess,
                    ph=ph,
                    pco2=pco2,
                    bpg_mm=bpg_mm,
                    temp_c=temp_c,
                    is_blood_ph=is_blood_ph,
                    w_pl=w_pl,
                    p50_var=p50_var,
                    k4_var=True,
                )
            )
            - target_so2
        )

    # Guarantee sign change on [low, high] even at extreme saturations
    while residual(low) > 0.0:
        low *= 0.1
        if low == 0.0:
            break
    while residual(high) < 0.0:
        high *= 2.0
        if high > 1.0e9:
            raise RuntimeError(
                f"Failed to bracket PO2 solution for target so2={target_so2}."
            )

    root = brentq(residual, low, high, xtol=xtol, rtol=rtol)
    return float(root)


def po2_dash(
    so2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    w_pl: ArrayLike = STANDARD_W_PL,
    p50_var: bool = True,
    k4_var: bool = True,
    is_percent: bool = False,
    rtol: float = 1e-12,
    xtol: float = 1e-12,
) -> ScalarOrArray:
    """Invert the Dash et al. (2016) model to compute PO2 (mmHg) from SO2.

    Uses an exact analytical formula when ``k4_var=False`` and SciPy's
    Brent root-finding method (``scipy.optimize.brentq``) when ``k4_var=True``.

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1) (or [0, 100) if ``is_percent=True``).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65).
    temp_c : float or array_like, optional
        Temperature in degrees Celsius (default 37.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is plasma pH (True) or intracellular RBC pH (False).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma.
    p50_var : bool, default=True
        Compute dynamic P50 from allosteric effectors (True) or use 26.8 mmHg (False).
    k4_var : bool, default=True
        Match variable ``K4'`` model (True) or fixed ``K4'`` model (False).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.
    rtol : float, default=1e-12
        Relative tolerance for Brent's method when ``k4_var=True``.
    xtol : float, default=1e-12
        Absolute tolerance (mmHg) for Brent's method when ``k4_var=True``.

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    ph_val, pco2_val, bpg_val, temp_val = _resolve_state_params(
        ph, pco2, bpg_mm, temp_c, state
    )

    so2_arr, so2_scalar = _as_float_array(so2)
    ph_arr, ph_scalar = _as_float_array(ph_val)
    pco2_arr, pco2_scalar = _as_float_array(pco2_val)
    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    w_arr, w_scalar = _as_float_array(w_pl)

    if is_percent:
        so2_arr = so2_arr / 100.0

    if not np.all(np.isfinite(so2_arr) & (so2_arr >= 0.0) & (so2_arr < 1.0)):
        scale_msg = "[0, 100)" if is_percent else "[0, 1)"
        raise ValueError(f"so2 must lie within {scale_msg} for finite PO2 inversion.")
    if not math.isfinite(rtol) or rtol <= 0.0:
        raise ValueError(f"rtol must be finite and strictly positive, got {rtol}.")
    if not math.isfinite(xtol) or xtol <= 0.0:
        raise ValueError(f"xtol must be finite and strictly positive, got {xtol}.")

    all_scalar = (
        so2_scalar
        and ph_scalar
        and pco2_scalar
        and bpg_scalar
        and temp_scalar
        and w_scalar
    )

    if not k4_var:
        # Closed-form exact inversion because K_HbO2 is independent of PO2
        eq = dash_oxygen_equilibrium(
            po2=1.0,
            ph=ph_arr,
            pco2=pco2_arr,
            bpg_mm=bpg_arr,
            temp_c=temp_arr,
            is_blood_ph=is_blood_ph,
            w_pl=w_arr,
            p50_var=p50_var,
            k4_var=False,
        )
        ao2 = np.asarray(o2_solubility_dash(temp_arr, w_arr), dtype=np.float64)
        k_hbo2 = np.asarray(eq.k_hbo2, dtype=np.float64)
        po2_out = so2_arr / ((1.0 - so2_arr) * k_hbo2 * ao2)
        return _unwrap_if_scalar(np.asarray(po2_out, dtype=np.float64), all_scalar)

    # Validate parameter bounds once via a dummy forward evaluation before iterating
    _ = dash_oxygen_equilibrium(
        po2=1.0,
        ph=ph_arr,
        pco2=pco2_arr,
        bpg_mm=bpg_arr,
        temp_c=temp_arr,
        is_blood_ph=is_blood_ph,
        w_pl=w_arr,
        p50_var=p50_var,
        k4_var=True,
    )

    b_so2, b_ph, b_pco2, b_bpg, b_temp, b_w = np.broadcast_arrays(
        so2_arr, ph_arr, pco2_arr, bpg_arr, temp_arr, w_arr
    )

    if all_scalar:
        return _solve_single_po2_dash(
            float(b_so2.item()),
            float(b_ph.item()),
            float(b_pco2.item()),
            float(b_bpg.item()),
            float(b_temp.item()),
            is_blood_ph=is_blood_ph,
            w_pl=float(b_w.item()),
            p50_var=p50_var,
            rtol=rtol,
            xtol=xtol,
        )

    out = np.empty(b_so2.shape, dtype=np.float64)
    for idx in np.ndindex(b_so2.shape):
        out[idx] = _solve_single_po2_dash(
            float(b_so2[idx]),
            float(b_ph[idx]),
            float(b_pco2[idx]),
            float(b_bpg[idx]),
            float(b_temp[idx]),
            is_blood_ph=is_blood_ph,
            w_pl=float(b_w[idx]),
            p50_var=p50_var,
            rtol=rtol,
            xtol=xtol,
        )
    return out
