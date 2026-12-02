"""Hill model for hemoglobin-oxygen dissociation.

Implements the classic Hill (1910) cooperative binding equation:

.. math::

    S_{\\text{O}_2} = \\frac{P_{\\text{O}_2}^n}{P_{\\text{O}_2}^n + P_{50}^n}

where :math:`P_{\\text{O}_2}` is oxygen partial pressure (mmHg),
:math:`P_{50}` is the partial pressure at 50% hemoglobin saturation (mmHg),
and :math:`n` is the Hill cooperativity coefficient (dimensionless).

All core functions are vectorized via NumPy and preserve scalar return types
when given scalar inputs.
"""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.constants import STANDARD_HILL_N, STANDARD_P50
from rbc_oxy.saturation.dash import hill_n_dash

ScalarOrArray = Union[float, NDArray[np.float64]]


def _as_float_array(value: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    """Convert input to a float64 NumPy array and report if it was scalar."""
    arr = np.asarray(value, dtype=np.float64)
    return arr, arr.ndim == 0


def _unwrap_if_scalar(result: NDArray[np.float64], is_scalar: bool) -> ScalarOrArray:
    """Return a Python float if all inputs were scalars, else a float64 ndarray."""
    if is_scalar:
        return float(result.item())
    return result


def so2_hill(
    po2: ArrayLike,
    p50: ArrayLike = STANDARD_P50,
    n: ArrayLike = STANDARD_HILL_N,
    *,
    dynamic_n: bool = False,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin oxygen saturation (SO2) using the Hill equation.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    p50 : float or array_like, default=26.8
        Partial pressure of oxygen at 50% saturation in mmHg (must be > 0).
    n : float or array_like, default=2.7
        Hill cooperativity coefficient (must be > 0). Ignored when ``dynamic_n=True``.
    dynamic_n : bool, default=False
        If True, compute PO2-dependent Hill coefficient ``nH(PO2)`` via Dash et al.
        (2016) Equation 11, matching R ``rbcOxy::hill_model(..., nhill.var = TRUE)``.
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Fractional oxygen saturation in [0, 1] (or [0, 100] if ``as_percent=True``).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    p50_arr, p50_scalar = _as_float_array(p50)

    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(p50_arr) & (p50_arr > 0)):
        raise ValueError("p50 must be finite and strictly positive (> 0 mmHg).")

    if dynamic_n:
        n_arr = np.asarray(hill_n_dash(po2_arr), dtype=np.float64)
        n_scalar = po2_scalar
    else:
        n_arr, n_scalar = _as_float_array(n)
        if not np.all(np.isfinite(n_arr) & (n_arr > 0)):
            raise ValueError(
                "Hill coefficient n must be finite and strictly positive (> 0)."
            )

    po2_n = np.power(po2_arr, n_arr)
    p50_n = np.power(p50_arr, n_arr)
    so2 = po2_n / (po2_n + p50_n)

    if as_percent:
        so2 = so2 * 100.0

    is_scalar = po2_scalar and p50_scalar and n_scalar
    return _unwrap_if_scalar(so2, is_scalar)


def po2_hill(
    so2: ArrayLike,
    p50: ArrayLike = STANDARD_P50,
    n: ArrayLike = STANDARD_HILL_N,
    *,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Calculate PO2 (mmHg) from saturation via the inverse Hill equation.

    .. math::

        P_{\\text{O}_2} = P_{50}
        \\left(\\frac{S_{\\text{O}_2}}{1 - S_{\\text{O}_2}}\\right)^{1/n}

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1) (or [0, 100) if ``is_percent=True``).
    p50 : float or array_like, default=26.8
        Partial pressure of oxygen at 50% saturation in mmHg (must be > 0).
    n : float or array_like, default=2.7
        Hill cooperativity coefficient (must be > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` as percentage (0–100) instead of fraction (0–1).

    Returns
    -------
    float or numpy.ndarray
        Oxygen partial pressure in mmHg.
    """
    so2_arr, so2_scalar = _as_float_array(so2)
    p50_arr, p50_scalar = _as_float_array(p50)
    n_arr, n_scalar = _as_float_array(n)

    if is_percent:
        so2_arr = so2_arr / 100.0

    if not np.all(np.isfinite(so2_arr) & (so2_arr >= 0) & (so2_arr < 1)):
        scale_msg = "[0, 100)" if is_percent else "[0, 1)"
        raise ValueError(f"so2 must lie within {scale_msg} for finite PO2 inversion.")
    if not np.all(np.isfinite(p50_arr) & (p50_arr > 0)):
        raise ValueError("p50 must be finite and strictly positive (> 0 mmHg).")
    if not np.all(np.isfinite(n_arr) & (n_arr > 0)):
        raise ValueError(
            "Hill coefficient n must be finite and strictly positive (> 0)."
        )

    ratio = so2_arr / (1.0 - so2_arr)
    po2 = p50_arr * np.power(ratio, 1.0 / n_arr)

    is_scalar = so2_scalar and p50_scalar and n_scalar
    return _unwrap_if_scalar(po2, is_scalar)


def p50_hill(
    po2: ArrayLike,
    so2: ArrayLike,
    n: ArrayLike = STANDARD_HILL_N,
    *,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Estimate P50 from paired (PO2, SO2) measurements using the Hill equation.

    .. math::

        P_{50} = P_{\\text{O}_2}
        \\left(\\frac{1 - S_{\\text{O}_2}}{S_{\\text{O}_2}}\\right)^{1/n}

    Parameters
    ----------
    po2 : float or array_like
        Measured oxygen partial pressure in mmHg (must be > 0).
    so2 : float or array_like
        Measured saturation in (0, 1) (or (0, 100) if ``is_percent=True``).
    n : float or array_like, default=2.7
        Assumed Hill cooperativity coefficient (must be > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` as percentage (0–100) instead of fraction (0–1).

    Returns
    -------
    float or numpy.ndarray
        Estimated P50 in mmHg.
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    so2_arr, so2_scalar = _as_float_array(so2)
    n_arr, n_scalar = _as_float_array(n)

    if is_percent:
        so2_arr = so2_arr / 100.0

    if not np.all(np.isfinite(po2_arr) & (po2_arr > 0)):
        raise ValueError("po2 must be finite and strictly positive (> 0 mmHg).")
    if not np.all(np.isfinite(so2_arr) & (so2_arr > 0) & (so2_arr < 1)):
        scale_msg = "(0, 100)" if is_percent else "(0, 1)"
        raise ValueError(f"so2 must lie strictly within {scale_msg}.")
    if not np.all(np.isfinite(n_arr) & (n_arr > 0)):
        raise ValueError(
            "Hill coefficient n must be finite and strictly positive (> 0)."
        )

    p50 = po2_arr * np.power((1.0 - so2_arr) / so2_arr, 1.0 / n_arr)

    is_scalar = po2_scalar and so2_scalar and n_scalar
    return _unwrap_if_scalar(p50, is_scalar)


def hill_coefficient(
    po2: ArrayLike,
    so2: ArrayLike,
    *,
    is_percent: bool = False,
) -> tuple[float, float]:
    """Fit the Hill cooperativity coefficient (n) and P50 from ODC data.

    Uses ordinary least-squares linear regression on the Hill plot:

    .. math::

        \\ln\\left(\\frac{S_{\\text{O}_2}}{1 - S_{\\text{O}_2}}\\right)
        = n \\ln(P_{\\text{O}_2}) - n \\ln(P_{50})

    Parameters
    ----------
    po2 : array_like
        Observed oxygen partial pressures in mmHg (at least 2 distinct points > 0).
    so2 : array_like
        Observed saturations in (0, 1) (or (0, 100) if ``is_percent=True``).
    is_percent : bool, default=False
        If True, interpret ``so2`` as percentage (0–100) instead of fraction (0–1).

    Returns
    -------
    tuple of (float, float)
        Fitted ``(n, p50)`` where ``n`` is the Hill slope and ``p50`` is in mmHg.
    """
    po2_arr = np.asarray(po2, dtype=np.float64).ravel()
    so2_arr = np.asarray(so2, dtype=np.float64).ravel()

    if is_percent:
        so2_arr = so2_arr / 100.0

    if po2_arr.shape != so2_arr.shape:
        raise ValueError("po2 and so2 must have the same number of elements.")
    if po2_arr.size < 2:
        raise ValueError("At least 2 data points are required to fit Hill parameters.")
    if not np.all(np.isfinite(po2_arr) & (po2_arr > 0)):
        raise ValueError(
            "All po2 values must be finite and strictly positive (> 0 mmHg)."
        )
    if not np.all(np.isfinite(so2_arr) & (so2_arr > 0) & (so2_arr < 1)):
        scale_msg = "(0, 100)" if is_percent else "(0, 1)"
        raise ValueError(f"All so2 values must lie strictly within {scale_msg}.")
    if np.allclose(po2_arr, po2_arr[0]):
        raise ValueError("po2 values must contain at least two distinct pressures.")

    x = np.log(po2_arr)
    y = np.log(so2_arr / (1.0 - so2_arr))
    slope, intercept = np.polyfit(x, y, deg=1)

    if slope <= 0:
        raise ValueError(
            f"Fitted Hill coefficient must be positive, got {slope:.4f}. "
            "Check that saturation increases with PO2."
        )

    n_fit = float(slope)
    p50_fit = float(np.exp(-intercept / slope))
    return n_fit, p50_fit
