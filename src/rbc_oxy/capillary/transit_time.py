"""Erythrocyte capillary transit time models (Richardson et al., 1993, 1994).

Provides 1-to-1 formula parity with R ``rbcOxy::compute_transit_time()``
(``R/rbc_flux.R``) plus volume/flow transit-time helpers.
"""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar

ScalarOrArray = Union[float, NDArray[np.float64]]

#: Standard capillary tortuosity/branching constant (1.0=anisotropic, 2.0=random)
STANDARD_TORTUOSITY: float = 1.2

#: Conversion factor from mm^2 to um^2
_UM2_PER_MM2: float = 1_000_000.0


def capillary_cross_sectional_area(cap_diameter_um: ArrayLike) -> ScalarOrArray:
    """Calculate individual capillary cross-sectional area in um^2.

    Parameters
    ----------
    cap_diameter_um : float or array_like
        Mean capillary inner diameter in micrometers (um; must be > 0).

    Returns
    -------
    float or numpy.ndarray
        Capillary cross-sectional area in um^2.
    """
    d_arr, d_scalar = _as_float_array(cap_diameter_um)
    if np.any(d_arr <= 0.0):
        raise ValueError("cap_diameter_um must be strictly positive (> 0 um).")

    area = np.asarray(np.pi * np.square(d_arr / 2.0), dtype=np.float64)
    return _unwrap_if_scalar(area, d_scalar)


def capillary_transit_time(
    cap_diameter_um: ArrayLike,
    cap_density_per_mm2: ArrayLike,
    blood_flow_ml_s_g: ArrayLike,
    tortuosity: ArrayLike = STANDARD_TORTUOSITY,
) -> ScalarOrArray:
    """Calculate erythrocyte capillary transit time in seconds.

    Implements Richardson et al. (1993, 1994) as ported from R
    ``rbcOxy::compute_transit_time()``:

    .. math::

        \\tau_{\\text{cap}} = \\frac{\\pi (d / 2)^2 \\cdot \\rho_{\\text{cap}}
        \\cdot \\kappa}{10^6 \\cdot Q}

    Parameters
    ----------
    cap_diameter_um : float or array_like
        Mean individual capillary diameter in micrometers (um; must be > 0).
    cap_density_per_mm2 : float or array_like
        Capillary density in capillaries / mm^2 (must be > 0).
    blood_flow_ml_s_g : float or array_like
        Tissue/muscle blood flow rate in mL / s / g (must be > 0).
    tortuosity : float or array_like, default=1.2
        Capillary tortuosity and branching factor (dimensionless; must be > 0).

    Returns
    -------
    float or numpy.ndarray
        Mean erythrocyte capillary transit time in seconds (s).
    """
    d_arr, d_scalar = _as_float_array(cap_diameter_um)
    dens_arr, dens_scalar = _as_float_array(cap_density_per_mm2)
    flow_arr, flow_scalar = _as_float_array(blood_flow_ml_s_g)
    tort_arr, tort_scalar = _as_float_array(tortuosity)

    if np.any(d_arr <= 0.0):
        raise ValueError("cap_diameter_um must be strictly positive (> 0 um).")
    if np.any(dens_arr <= 0.0):
        raise ValueError(
            "cap_density_per_mm2 must be strictly positive (> 0 / mm^2)."
        )
    if np.any(flow_arr <= 0.0):
        raise ValueError("blood_flow_ml_s_g must be strictly positive (> 0 mL/s/g).")
    if np.any(tort_arr <= 0.0):
        raise ValueError("tortuosity must be strictly positive (> 0).")

    cap_area = np.pi * np.square(d_arr / 2.0)
    fractional_area = (cap_area * dens_arr) / _UM2_PER_MM2
    adjusted_area = fractional_area * tort_arr
    transit_time_s = np.asarray(adjusted_area / flow_arr, dtype=np.float64)

    all_scalar = d_scalar and dens_scalar and flow_scalar and tort_scalar
    return _unwrap_if_scalar(transit_time_s, all_scalar)


def transit_time_from_volume_flow(
    capillary_volume_ml: ArrayLike,
    blood_flow_ml_s: ArrayLike,
) -> ScalarOrArray:
    """Calculate capillary transit time from vascular volume and flow rate.

    Computes :math:`\\tau_{\\text{cap}} = V_{\\text{cap}} / Q_{\\text{cap}}`.

    Parameters
    ----------
    capillary_volume_ml : float or array_like
        Capillary blood volume in mL (must be >= 0).
    blood_flow_ml_s : float or array_like
        Capillary blood flow rate in mL / s (must be > 0).

    Returns
    -------
    float or numpy.ndarray
        Mean capillary transit time in seconds (s).
    """
    vol_arr, vol_scalar = _as_float_array(capillary_volume_ml)
    flow_arr, flow_scalar = _as_float_array(blood_flow_ml_s)

    if np.any(vol_arr < 0.0):
        raise ValueError("capillary_volume_ml must be non-negative (>= 0 mL).")
    if np.any(flow_arr <= 0.0):
        raise ValueError("blood_flow_ml_s must be strictly positive (> 0 mL/s).")

    transit = np.asarray(vol_arr / flow_arr, dtype=np.float64)
    return _unwrap_if_scalar(transit, vol_scalar and flow_scalar)
