"""Classic empirical and mechanistic hemoglobin-oxygen dissociation models.

Implements three foundational models of the human blood oxygen dissociation
curve (ODC) for cross-model comparison, benchmarking, and clinical blood-gas
validation:

- **Severinghaus (1979)**: Standard rational-cubic empirical ODC with pH,
  temperature, and base-excess shifts, plus exact analytical Cardano cubic
  inversion (*J. Appl. Physiol.* 46(3):599–602).
- **Kelman (1966)**: Classic 7-parameter rational polynomial ODC with Bohr,
  temperature, and PCO2 shifts, augmented on ``0 <= P_vir < 10.0`` mmHg with
  an exact C1-continuous power-toe bridge to eliminate the low-PO2 polynomial
  artifact (*J. Appl. Physiol.* 21(4):1375–1376).
- **Adair (1925) / Winslow et al. (1977)**: Four-step sequential O2-binding
  polynomial with human whole-blood equilibrium constants and allosteric
  virtual-PO2 scaling via Dash et al. (2016) P50 shifts.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from rbc_oxy.constants import (
    STANDARD_P50,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_TEMP_C,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import (
    _as_float_array,
    _unwrap_if_scalar,
    p50_dash,
)

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Kelman (1966) Rational Polynomial Constants
# ---------------------------------------------------------------------------

#: Kelman (1966) numerator coefficients (a1..a3) and denominator coefficients (a4..a7)
KELMAN_A1: float = -8.5322289e3
KELMAN_A2: float = 2.1214010e3
KELMAN_A3: float = -6.7073989e1
KELMAN_A4: float = 9.3596087e5
KELMAN_A5: float = -3.1346258e4
KELMAN_A6: float = 2.3961674e3
KELMAN_A7: float = -6.7104406e1


def _kelman_poly_scalar(x: float) -> float:
    """Evaluate Kelman (1966) rational polynomial for scalar virtual PO2 >= 10 mmHg."""
    num = x * (KELMAN_A1 + x * (KELMAN_A2 + x * (KELMAN_A3 + x)))
    den = KELMAN_A4 + x * (KELMAN_A5 + x * (KELMAN_A6 + x * (KELMAN_A7 + x)))
    return num / den


def _kelman_poly_array(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate Kelman (1966) rational polynomial for array virtual PO2 >= 10 mmHg."""
    with np.errstate(over="ignore", invalid="ignore"):
        num = x * (KELMAN_A1 + x * (KELMAN_A2 + x * (KELMAN_A3 + x)))
        den = KELMAN_A4 + x * (KELMAN_A5 + x * (KELMAN_A6 + x * (KELMAN_A7 + x)))
        out = np.where(np.isinf(num) & np.isinf(den), 1.0, num / den)
    return np.asarray(out, dtype=np.float64)


def _compute_kelman_bridge_constants() -> tuple[float, float]:
    """Precompute exact C1-continuous power-toe parameters at virtual PO2 = 10 mmHg."""
    x0 = 10.0
    num = x0 * (KELMAN_A1 + x0 * (KELMAN_A2 + x0 * (KELMAN_A3 + x0)))
    d_num = KELMAN_A1 + x0 * (2.0 * KELMAN_A2 + x0 * (3.0 * KELMAN_A3 + 4.0 * x0))
    den = KELMAN_A4 + x0 * (KELMAN_A5 + x0 * (KELMAN_A6 + x0 * (KELMAN_A7 + x0)))
    d_den = KELMAN_A5 + x0 * (2.0 * KELMAN_A6 + x0 * (3.0 * KELMAN_A7 + 4.0 * x0))
    s10 = num / den
    ds10 = (d_num * den - num * d_den) / (den * den)
    alpha_toe = x0 * ds10 / s10
    return s10, alpha_toe


_KELMAN_S10, _KELMAN_ALPHA_TOE = _compute_kelman_bridge_constants()

# ---------------------------------------------------------------------------
# Adair (1925) / Winslow et al. (1977) Whole-Blood Constants
# ---------------------------------------------------------------------------

#: Standard Adair stepwise O2 association constant a1 (mmHg^-1) at pH 7.4, 40 mmHg, 37 C
ADAIR_A1_STD: float = 2.18e-2

#: Standard Adair stepwise O2 association constant a2 (mmHg^-2) at pH 7.4, 40 mmHg, 37 C
ADAIR_A2_STD: float = 9.12e-4

#: Standard Adair stepwise O2 association constant a3 (mmHg^-3) at pH 7.4, 40 mmHg, 37 C
ADAIR_A3_STD: float = 3.75e-6

#: Standard Adair stepwise O2 association constant a4 (mmHg^-4) at pH 7.4, 40 mmHg, 37 C
ADAIR_A4_STD: float = 2.47e-6


# ---------------------------------------------------------------------------
# Shared Validation Helpers
# ---------------------------------------------------------------------------


def _validate_so2_target(
    so2: ArrayLike,
    *,
    is_percent: bool,
) -> tuple[NDArray[np.float64], bool]:
    """Convert and validate finite saturation target in [0, 1) (or [0, 100)%)."""
    so2_arr, is_scalar = _as_float_array(so2)
    if is_percent:
        so2_arr = so2_arr / 100.0
    if not np.all(np.isfinite(so2_arr) & (so2_arr >= 0.0) & (so2_arr < 1.0)):
        scale_msg = "[0, 100)" if is_percent else "[0, 1)"
        raise ValueError(f"so2 must lie within {scale_msg} for finite PO2 inversion.")
    return so2_arr, is_scalar


def _severinghaus_shift(
    ph: ArrayLike | None,
    temp_c: ArrayLike | None,
    base_excess: ArrayLike,
    state: PhysiologicalState | None,
) -> tuple[NDArray[np.float64], bool]:
    """Validate Severinghaus parameters and return virtual-PO2 shift factor."""
    ph_val = (
        (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
        if ph is None
        else ph
    )
    temp_val = (
        (state.temp_c if state is not None else STANDARD_TEMP_C)
        if temp_c is None
        else temp_c
    )

    ph_arr, ph_scalar = _as_float_array(ph_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    be_arr, be_scalar = _as_float_array(base_excess)

    if not np.all(np.isfinite(ph_arr) & (ph_arr >= 5.0) & (ph_arr <= 9.0)):
        raise ValueError("ph must lie within physiological bounds [5.0, 9.0].")
    if not np.all(np.isfinite(temp_arr) & (temp_arr > 0.0) & (temp_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")
    if not np.all(np.isfinite(be_arr) & (be_arr >= -40.0) & (be_arr <= 40.0)):
        raise ValueError("base_excess must lie within [-40.0, 40.0] mEq/L.")

    exponent = (
        0.48 * (ph_arr - 7.4)
        - 0.024 * (temp_arr - 37.0)
        - 0.0013 * be_arr
    )
    shift = np.asarray(np.power(10.0, exponent), dtype=np.float64)
    return shift, ph_scalar and temp_scalar and be_scalar


def _kelman_shift(
    ph: ArrayLike | None,
    pco2: ArrayLike | None,
    temp_c: ArrayLike | None,
    state: PhysiologicalState | None,
) -> tuple[NDArray[np.float64], bool]:
    """Validate Kelman parameters and return virtual-PO2 shift factor."""
    ph_val = (
        (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
        if ph is None
        else ph
    )
    pco2_val = (
        (state.pco2 if state is not None else STANDARD_PCO2)
        if pco2 is None
        else pco2
    )
    temp_val = (
        (state.temp_c if state is not None else STANDARD_TEMP_C)
        if temp_c is None
        else temp_c
    )

    ph_arr, ph_scalar = _as_float_array(ph_val)
    pco2_arr, pco2_scalar = _as_float_array(pco2_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)

    if not np.all(np.isfinite(ph_arr) & (ph_arr >= 5.0) & (ph_arr <= 9.0)):
        raise ValueError("ph must lie within physiological bounds [5.0, 9.0].")
    if not np.all(np.isfinite(pco2_arr) & (pco2_arr > 0.0)):
        raise ValueError("pco2 must be finite and strictly positive (> 0 mmHg).")
    if not np.all(np.isfinite(temp_arr) & (temp_arr > 0.0) & (temp_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")

    exponent = (
        0.024 * (37.0 - temp_arr)
        + 0.40 * (ph_arr - 7.4)
        + 0.06 * (math.log10(40.0) - np.log10(pco2_arr))
    )
    shift = np.asarray(np.power(10.0, exponent), dtype=np.float64)
    return shift, ph_scalar and pco2_scalar and temp_scalar


def _validate_adair_constants(a1: float, a2: float, a3: float, a4: float) -> None:
    """Validate Adair overall association constants (a1..a3 >= 0, a4 > 0)."""
    for name, val in (("a1", a1), ("a2", a2), ("a3", a3)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"{name} must be finite and non-negative (>= 0), got {val}."
            )
    if not math.isfinite(a4) or a4 <= 0.0:
        raise ValueError(
            f"a4 must be finite and strictly positive (> 0), got {a4}."
        )


def _adair_shift_ratio(
    ph: ArrayLike | None,
    pco2: ArrayLike | None,
    bpg_mm: ArrayLike | None,
    temp_c: ArrayLike | None,
    state: PhysiologicalState | None,
    is_blood_ph: bool,
) -> tuple[NDArray[np.float64], bool]:
    """Compute P50 / STANDARD_P50 allosteric virtual-PO2 scaling for Adair."""
    if all(v is None for v in (ph, pco2, bpg_mm, temp_c, state)):
        return np.asarray(1.0, dtype=np.float64), True

    p50_val = p50_dash(
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        state=state,
        is_blood_ph=is_blood_ph,
    )
    p50_arr, p50_scalar = _as_float_array(p50_val)
    return np.asarray(p50_arr / STANDARD_P50, dtype=np.float64), p50_scalar


# ---------------------------------------------------------------------------
# Severinghaus (1979)
# ---------------------------------------------------------------------------


def so2_severinghaus(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    base_excess: ArrayLike = 0.0,
    *,
    state: PhysiologicalState | None = None,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin O2 saturation using the Severinghaus (1979) equation.

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    base_excess : float or array_like, default=0.0
        Base excess in mEq/L within [-40.0, 40.0].
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0.0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    shift, shift_scalar = _severinghaus_shift(ph, temp_c, base_excess, state)
    p_vir = po2_arr * shift

    with np.errstate(over="ignore", invalid="ignore"):
        p_cubed = np.power(p_vir, 3.0)
        num = p_cubed + 150.0 * p_vir
        so2 = np.where(np.isinf(p_cubed), 1.0, num / (num + 23400.0))

    so2 = np.asarray(np.where(po2_arr == 0.0, 0.0, so2), dtype=np.float64)
    if as_percent:
        so2 = so2 * 100.0

    return _unwrap_if_scalar(so2, po2_scalar and shift_scalar)


def po2_severinghaus(
    so2: ArrayLike,
    ph: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    base_excess: ArrayLike = 0.0,
    *,
    state: PhysiologicalState | None = None,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Invert the Severinghaus (1979) equation analytically via Cardano's formula.

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1) (or [0, 100) if ``is_percent=True``).
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    base_excess : float or array_like, default=0.0
        Base excess in mEq/L within [-40.0, 40.0].
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    so2_arr, so2_scalar = _validate_so2_target(so2, is_percent=is_percent)
    shift, shift_scalar = _severinghaus_shift(ph, temp_c, base_excess, state)

    k_val = 23400.0 * so2_arr / (1.0 - so2_arr)
    half_k = 0.5 * k_val
    u_val = np.cbrt(half_k + np.hypot(half_k, math.sqrt(125000.0)))
    p_vir = np.where(so2_arr == 0.0, 0.0, u_val - 50.0 / u_val)
    po2_out = np.asarray(p_vir / shift, dtype=np.float64)

    return _unwrap_if_scalar(po2_out, so2_scalar and shift_scalar)


def p50_severinghaus(
    ph: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    base_excess: ArrayLike = 0.0,
    *,
    state: PhysiologicalState | None = None,
) -> ScalarOrArray:
    """Calculate Severinghaus (1979) P50 in mmHg.

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    base_excess : float or array_like, default=0.0
        Base excess in mEq/L within [-40.0, 40.0].
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.

    Returns
    -------
    float or numpy.ndarray
        Severinghaus P50 in mmHg (~26.8568 mmHg at standard conditions).
    """
    return po2_severinghaus(
        0.5, ph=ph, temp_c=temp_c, base_excess=base_excess, state=state
    )


# ---------------------------------------------------------------------------
# Kelman (1966)
# ---------------------------------------------------------------------------


def so2_kelman(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin O2 saturation using the Kelman (1966) model.

    Uses Kelman's 7-parameter rational polynomial for virtual PO2 ``>= 10.0``
    mmHg and an exact C1-continuous power-toe bridge on ``0 <= P_vir < 10.0``
    mmHg to avoid the raw polynomial's negative excursion below 4.3 mmHg.

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (must be > 0, default 40.0).
        Overrides ``state.pco2``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0.0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    shift, shift_scalar = _kelman_shift(ph, pco2, temp_c, state)
    x_vir = po2_arr * shift

    x_high = np.where(x_vir >= 10.0, x_vir, 10.0)
    s_high = _kelman_poly_array(x_high)
    x_low = np.where(x_vir < 10.0, x_vir, 0.0)
    s_low = _KELMAN_S10 * np.power(x_low / 10.0, _KELMAN_ALPHA_TOE)

    so2 = np.asarray(np.where(x_vir >= 10.0, s_high, s_low), dtype=np.float64)
    if as_percent:
        so2 = so2 * 100.0

    return _unwrap_if_scalar(so2, po2_scalar and shift_scalar)


def _solve_single_kelman_vir_po2(target_so2: float) -> float:
    """Invert the Kelman curve for a single scalar target saturation in [0, 1)."""
    if target_so2 == 0.0:
        return 0.0
    if target_so2 <= _KELMAN_S10:
        return 10.0 * ((target_so2 / _KELMAN_S10) ** (1.0 / _KELMAN_ALPHA_TOE))

    high = 500.0
    while _kelman_poly_scalar(high) <= target_so2:
        high *= 2.0
        if high > 1.0e9:
            raise RuntimeError(
                f"Failed to bracket Kelman PO2 for target so2={target_so2}."
            )

    root = brentq(
        lambda x_val: _kelman_poly_scalar(x_val) - target_so2,
        10.0,
        high,
        xtol=1e-12,
        rtol=1e-12,
    )
    return float(root)


def po2_kelman(
    so2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Invert the Kelman (1966) model to compute PO2 (mmHg) from saturation.

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1) (or [0, 100) if ``is_percent=True``).
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (must be > 0, default 40.0).
        Overrides ``state.pco2``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    so2_arr, so2_scalar = _validate_so2_target(so2, is_percent=is_percent)
    shift, shift_scalar = _kelman_shift(ph, pco2, temp_c, state)

    b_so2, b_shift = np.broadcast_arrays(so2_arr, shift)
    if so2_scalar and shift_scalar:
        x_vir = _solve_single_kelman_vir_po2(float(b_so2.item()))
        return float(x_vir / float(b_shift.item()))

    out = np.empty(b_so2.shape, dtype=np.float64)
    for idx in np.ndindex(b_so2.shape):
        x_vir = _solve_single_kelman_vir_po2(float(b_so2[idx]))
        out[idx] = x_vir / float(b_shift[idx])
    return out


def p50_kelman(
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
) -> ScalarOrArray:
    """Calculate Kelman (1966) P50 in mmHg.

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH in [5.0, 9.0] (default 7.4). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (must be > 0, default 40.0).
        Overrides ``state.pco2``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius in (0, 60) (default 37.0).
        Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.

    Returns
    -------
    float or numpy.ndarray
        Kelman P50 in mmHg (~26.8355 mmHg at standard conditions).
    """
    return po2_kelman(0.5, ph=ph, pco2=pco2, temp_c=temp_c, state=state)


# ---------------------------------------------------------------------------
# Adair (1925) / Winslow et al. (1977)
# ---------------------------------------------------------------------------


def _adair_poly_scalar(
    p_vir: float, a1: float, a2: float, a3: float, a4: float
) -> float:
    """Evaluate Adair 4-step fractional saturation for scalar virtual PO2."""
    num = p_vir * (
        a1 + p_vir * (2.0 * a2 + p_vir * (3.0 * a3 + 4.0 * a4 * p_vir))
    )
    den = 4.0 * (1.0 + p_vir * (a1 + p_vir * (a2 + p_vir * (a3 + a4 * p_vir))))
    if math.isinf(num) and math.isinf(den):
        return 1.0
    return num / den


def so2_adair(
    po2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    a1: float = ADAIR_A1_STD,
    a2: float = ADAIR_A2_STD,
    a3: float = ADAIR_A3_STD,
    a4: float = ADAIR_A4_STD,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin O2 saturation using the Adair (1925) 4-step model.

    Uses human whole-blood Adair constants from Winslow et al. (1977) by
    default, with optional allosteric virtual-PO2 scaling via Dash et al.
    (2016) P50 shifts.

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC
        pH (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
        Overrides ``state.temp_c``.
    a1 : float, default=2.18e-2
        First Adair overall association constant in mmHg^-1 (>= 0).
    a2 : float, default=9.12e-4
        Second Adair overall association constant in mmHg^-2 (>= 0).
    a3 : float, default=3.75e-6
        Third Adair overall association constant in mmHg^-3 (>= 0).
    a4 : float, default=2.47e-6
        Fourth Adair overall association constant in mmHg^-4 (> 0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100]% if ``as_percent=True``).
    """
    _validate_adair_constants(a1, a2, a3, a4)
    po2_arr, po2_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0.0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    shift_ratio, shift_scalar = _adair_shift_ratio(
        ph, pco2, bpg_mm, temp_c, state, is_blood_ph
    )
    p_vir = po2_arr / shift_ratio

    with np.errstate(over="ignore", invalid="ignore"):
        num = p_vir * (
            a1 + p_vir * (2.0 * a2 + p_vir * (3.0 * a3 + 4.0 * a4 * p_vir))
        )
        den = 4.0 * (1.0 + p_vir * (a1 + p_vir * (a2 + p_vir * (a3 + a4 * p_vir))))
        so2 = np.where(np.isinf(num) & np.isinf(den), 1.0, num / den)

    so2 = np.asarray(np.where(po2_arr == 0.0, 0.0, so2), dtype=np.float64)
    if as_percent:
        so2 = so2 * 100.0

    return _unwrap_if_scalar(so2, po2_scalar and shift_scalar)


def _solve_single_adair_vir_po2(
    target_so2: float, a1: float, a2: float, a3: float, a4: float
) -> float:
    """Invert the Adair 4-step curve for scalar target saturation in [0, 1)."""
    if target_so2 == 0.0:
        return 0.0

    high = max(500.0, 10.0 * ((1.0 / a4) ** 0.25))
    while _adair_poly_scalar(high, a1, a2, a3, a4) <= target_so2:
        high *= 2.0
        if high > 1.0e12:
            raise RuntimeError(
                f"Failed to bracket Adair PO2 for target so2={target_so2}."
            )

    root = brentq(
        lambda p_val: _adair_poly_scalar(p_val, a1, a2, a3, a4) - target_so2,
        0.0,
        high,
        xtol=1e-12,
        rtol=1e-12,
    )
    return float(root)


def po2_adair(
    so2: ArrayLike,
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    a1: float = ADAIR_A1_STD,
    a2: float = ADAIR_A2_STD,
    a3: float = ADAIR_A3_STD,
    a4: float = ADAIR_A4_STD,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Invert the Adair (1925) 4-step model to compute PO2 (mmHg) from saturation.

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1) (or [0, 100) if ``is_percent=True``).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC
        pH (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
        Overrides ``state.temp_c``.
    a1 : float, default=2.18e-2
        First Adair overall association constant in mmHg^-1 (>= 0).
    a2 : float, default=9.12e-4
        Second Adair overall association constant in mmHg^-2 (>= 0).
    a3 : float, default=3.75e-6
        Third Adair overall association constant in mmHg^-3 (>= 0).
    a4 : float, default=2.47e-6
        Fourth Adair overall association constant in mmHg^-4 (> 0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    _validate_adair_constants(a1, a2, a3, a4)
    so2_arr, so2_scalar = _validate_so2_target(so2, is_percent=is_percent)
    shift_ratio, shift_scalar = _adair_shift_ratio(
        ph, pco2, bpg_mm, temp_c, state, is_blood_ph
    )

    b_so2, b_shift = np.broadcast_arrays(so2_arr, shift_ratio)
    if so2_scalar and shift_scalar:
        p_vir = _solve_single_adair_vir_po2(
            float(b_so2.item()), a1, a2, a3, a4
        )
        return float(p_vir * float(b_shift.item()))

    out = np.empty(b_so2.shape, dtype=np.float64)
    for idx in np.ndindex(b_so2.shape):
        p_vir = _solve_single_adair_vir_po2(float(b_so2[idx]), a1, a2, a3, a4)
        out[idx] = p_vir * float(b_shift[idx])
    return out


def p50_adair(
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    a1: float = ADAIR_A1_STD,
    a2: float = ADAIR_A2_STD,
    a3: float = ADAIR_A3_STD,
    a4: float = ADAIR_A4_STD,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
) -> ScalarOrArray:
    """Calculate Adair (1925) P50 in mmHg.

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC
        pH (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 mM).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
        Overrides ``state.temp_c``.
    a1 : float, default=2.18e-2
        First Adair overall association constant in mmHg^-1 (>= 0).
    a2 : float, default=9.12e-4
        Second Adair overall association constant in mmHg^-2 (>= 0).
    a3 : float, default=3.75e-6
        Third Adair overall association constant in mmHg^-3 (>= 0).
    a4 : float, default=2.47e-6
        Fourth Adair overall association constant in mmHg^-4 (> 0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is extracellular plasma pH (True) or RBC pH (False).

    Returns
    -------
    float or numpy.ndarray
        Adair P50 in mmHg (~26.7003 mmHg at standard Winslow constants).
    """
    return po2_adair(
        0.5,
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        a1=a1,
        a2=a2,
        a3=a3,
        a4=a4,
        state=state,
        is_blood_ph=is_blood_ph,
    )
