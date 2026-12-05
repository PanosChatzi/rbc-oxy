"""Alveolar gas equation, barometric altitude pressure, and H2O vapor pressure.

Implements the Fenn, Rahn & Otis (1946) alveolar gas equation, West (1996)
and ISA barometric altitude pressure models, Antoine saturated water vapor
pressure, and alveolar-arterial O2 gradient conversion.
"""

from __future__ import annotations

import math
from typing import Literal, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.constants import STANDARD_PCO2, STANDARD_TEMP_C
from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Alveolar Gas & Atmospheric Reference Constants
# ---------------------------------------------------------------------------

#: Standard sea-level barometric pressure (mmHg)
SEA_LEVEL_PRESSURE_MMHG: float = 760.0

#: Saturated alveolar H2O vapor pressure at 37 C (mmHg)
WATER_VAPOR_PRESSURE_37C_MMHG: float = 47.0

#: Fractional inspired O2 in dry air (dimensionless)
STANDARD_FIO2: float = 0.2093

#: Resting respiratory exchange ratio (dimensionless)
STANDARD_RER: float = 0.80


def barometric_pressure_altitude(
    altitude_m: ArrayLike = 0.0,
    *,
    model: Literal["west", "isa"] = "west",
    p0_mmhg: float = SEA_LEVEL_PRESSURE_MMHG,
) -> ScalarOrArray:
    """Calculate barometric pressure as a function of altitude (mmHg).

    Parameters
    ----------
    altitude_m : float or array_like, default=0.0
        Altitude above sea level in meters (must be finite and in
        [-500.0, 11000.0] m).
    model : {"west", "isa"}, default="west"
        Atmospheric pressure model:
        - ``"west"``: West (1996) *J. Appl. Physiol.* 81:1850 physiological
          altitude-pressure curve normalized to ``p0_mmhg`` at 0 m.
        - ``"isa"``: International Standard Atmosphere troposphere lapse model.
    p0_mmhg : float, default=760.0
        Sea-level reference barometric pressure in mmHg (must be finite and > 0).

    Returns
    -------
    float or numpy.ndarray
        Barometric pressure in mmHg.
    """
    if model not in ("west", "isa"):
        raise ValueError(f"model must be 'west' or 'isa', got {model!r}.")

    p0_val = float(p0_mmhg)
    if not math.isfinite(p0_val) or p0_val <= 0.0:
        raise ValueError("p0_mmhg must be finite and strictly positive (> 0 mmHg).")

    alt_arr, is_scalar = _as_float_array(altitude_m)
    if not np.all(np.isfinite(alt_arr)) or np.any(
        (alt_arr < -500.0) | (alt_arr > 11000.0)
    ):
        raise ValueError(
            "altitude_m must be finite and within [-500.0, 11000.0] m."
        )

    if model == "west":
        h_km = alt_arr / 1000.0
        pb = p0_val * np.exp(-0.1112 * h_km - 0.00149 * np.square(h_km))
    else:
        pb = p0_val * np.power(1.0 - 0.0065 * alt_arr / 288.15, 5.25588)

    return _unwrap_if_scalar(np.asarray(pb, dtype=np.float64), is_scalar)


def water_vapor_pressure(
    temp_c: ArrayLike = STANDARD_TEMP_C,
) -> ScalarOrArray:
    """Calculate saturated water vapor pressure using the Antoine equation (mmHg).

    Parameters
    ----------
    temp_c : float or array_like, default=37.0
        Temperature in degrees Celsius (must be finite and within (0.0, 60.0) C).

    Returns
    -------
    float or numpy.ndarray
        Saturated H2O vapor pressure in mmHg (~46.95 mmHg at 37.0 C).
    """
    temp_arr, is_scalar = _as_float_array(temp_c)
    if not np.all(np.isfinite(temp_arr)) or np.any(
        (temp_arr <= 0.0) | (temp_arr >= 60.0)
    ):
        raise ValueError(
            "temp_c must be finite and within (0.0, 60.0) degrees Celsius."
        )

    ph2o = np.power(10.0, 8.07131 - 1730.63 / (233.426 + temp_arr))
    return _unwrap_if_scalar(np.asarray(ph2o, dtype=np.float64), is_scalar)


def alveolar_po2(
    fio2: ArrayLike = STANDARD_FIO2,
    barometric_pressure_mmhg: ArrayLike = SEA_LEVEL_PRESSURE_MMHG,
    paco2_mmhg: ArrayLike = STANDARD_PCO2,
    rer: ArrayLike = STANDARD_RER,
    *,
    ph2o_mmhg: ArrayLike = WATER_VAPOR_PRESSURE_37C_MMHG,
    exact_form: bool = True,
    clip_zero: bool = False,
) -> ScalarOrArray:
    """Calculate alveolar oxygen partial pressure PAO2 (mmHg).

    Implements the Fenn, Rahn & Otis (1946) alveolar gas equation in exact or
    simplified clinical form.

    Parameters
    ----------
    fio2 : float or array_like, default=0.2093
        Inspired oxygen fraction in dry gas (must be finite and in [0.0, 1.0]).
    barometric_pressure_mmhg : float or array_like, default=760.0
        Ambient barometric pressure in mmHg (must be finite and > ``ph2o_mmhg``).
    paco2_mmhg : float or array_like, default=40.0
        Alveolar / arterial CO2 partial pressure in mmHg (must be finite and >= 0).
    rer : float or array_like, default=0.80
        Respiratory exchange ratio VCO2 / VO2 (dimensionless; finite and > 0).
    ph2o_mmhg : float or array_like, default=47.0
        Inspired saturated H2O vapor pressure at body temperature in mmHg
        (must be finite and >= 0).
    exact_form : bool, default=True
        If True, use the exact Fenn-Rahn-Otis equation
        ``PIO2 - (PaCO2 / RER) * (1 - FiO2 * (1 - RER))``.
        If False, use the simplified clinical equation ``PIO2 - PaCO2 / RER``.
    clip_zero : bool, default=False
        If True, clamp negative PAO2 values to 0.0 mmHg.

    Returns
    -------
    float or numpy.ndarray
        Alveolar oxygen partial pressure PAO2 in mmHg.
    """
    fio2_arr, fio2_scalar = _as_float_array(fio2)
    pb_arr, pb_scalar = _as_float_array(barometric_pressure_mmhg)
    paco2_arr, paco2_scalar = _as_float_array(paco2_mmhg)
    rer_arr, rer_scalar = _as_float_array(rer)
    ph2o_arr, ph2o_scalar = _as_float_array(ph2o_mmhg)

    if not np.all(np.isfinite(fio2_arr)) or np.any(
        (fio2_arr < 0.0) | (fio2_arr > 1.0)
    ):
        raise ValueError("fio2 must be finite and lie within [0.0, 1.0].")
    if not np.all(np.isfinite(ph2o_arr)) or np.any(ph2o_arr < 0.0):
        raise ValueError("ph2o_mmhg must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(pb_arr)) or np.any(pb_arr <= ph2o_arr):
        raise ValueError(
            "barometric_pressure_mmhg must be finite and strictly greater than "
            "ph2o_mmhg."
        )
    if not np.all(np.isfinite(paco2_arr)) or np.any(paco2_arr < 0.0):
        raise ValueError("paco2_mmhg must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(rer_arr)) or np.any(rer_arr <= 0.0):
        raise ValueError("rer must be finite and strictly positive (> 0).")

    pio2 = fio2_arr * (pb_arr - ph2o_arr)
    if exact_form:
        pao2 = pio2 - (paco2_arr / rer_arr) * (1.0 - fio2_arr * (1.0 - rer_arr))
    else:
        pao2 = pio2 - (paco2_arr / rer_arr)

    if clip_zero:
        pao2 = np.maximum(pao2, 0.0)

    all_scalar = (
        fio2_scalar and pb_scalar and paco2_scalar and rer_scalar and ph2o_scalar
    )
    return _unwrap_if_scalar(np.asarray(pao2, dtype=np.float64), all_scalar)


def arterial_po2_from_alveolar(
    pao2_alveolar: ArrayLike,
    aa_gradient_mmhg: ArrayLike = 5.0,
) -> ScalarOrArray:
    """Estimate arterial PO2 (PaO2) from alveolar PAO2 and A-a O2 gradient (mmHg).

    Parameters
    ----------
    pao2_alveolar : float or array_like
        Alveolar oxygen partial pressure PAO2 in mmHg (must be finite and >= 0).
    aa_gradient_mmhg : float or array_like, default=5.0
        Alveolar-arterial oxygen gradient (PAO2 - PaO2) in mmHg (must be
        finite and >= 0).

    Returns
    -------
    float or numpy.ndarray
        Arterial oxygen partial pressure PaO2 in mmHg, floored at 0.0 mmHg.
    """
    pao2_arr, pao2_scalar = _as_float_array(pao2_alveolar)
    aa_arr, aa_scalar = _as_float_array(aa_gradient_mmhg)

    if not np.all(np.isfinite(pao2_arr)) or np.any(pao2_arr < 0.0):
        raise ValueError("pao2_alveolar must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(aa_arr)) or np.any(aa_arr < 0.0):
        raise ValueError(
            "aa_gradient_mmhg must be finite and non-negative (>= 0 mmHg)."
        )

    pao2_art = np.maximum(pao2_arr - aa_arr, 0.0)
    return _unwrap_if_scalar(
        np.asarray(pao2_art, dtype=np.float64), pao2_scalar and aa_scalar
    )
