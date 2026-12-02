"""Dash, Korman & Bassingthwaighte (2016) hemoglobin-oxygen dissociation model.

Implements the explicit, multi-variable hemoglobin-oxygen saturation model from:

- Dash, R. K., & Bassingthwaighte, J. B. (2010). Erratum to: Blood HbO2 and HbCO2
  dissociation curves at varied O2, CO2, pH, 2,3-DPG and temperature levels.
  *Annals of Biomedical Engineering*, 38(4), 1683–1701. (PMID: 20162361)
- Dash, R. K., Korman, B., & Bassingthwaighte, J. B. (2016). Simple accurate
  mathematical models of blood HbO2 and HbCO2 dissociation curves at varied
  physiological conditions: evaluation and comparison with other models.
  *European Journal of Applied Physiology*, 116(1), 97–113. (PMID: 26298270)
- Siggaard-Andersen, O., Rorth, M., Norgaard-Pedersen, B., Andersen, O. S., &
  Johansen, E. (1971). Oxygen-linked hydrogen ion binding of human hemoglobin.
  *Scandinavian Journal of Clinical and Laboratory Investigation*.

Provides 1-to-1 formula parity with the companion R package ``rbcOxy``
(``PanosChatzi/erythrocyte-oxygen-metabolism``) while supporting NumPy
vectorization, broadcasting, and ``PhysiologicalState`` inputs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.constants import (
    STANDARD_BPG_MM,
    STANDARD_P50,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_PH_RBC,
    STANDARD_TEMP_C,
    PhysiologicalState,
)

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Dash et al. (2016) Table 1 Model Constants
# ---------------------------------------------------------------------------

#: Variable Hill coefficient parameters (Eq. 11, Table 1)
HILL_ALPHA: float = 2.82
HILL_BETA: float = 1.20
HILL_GAMMA: float = 29.25

#: Fractional water space of plasma (dimensionless)
STANDARD_W_PL: float = 0.94

#: Carbamino & proton binding equilibrium constants (Table 1)
K2_PRIME1: float = 21.5
K3_PRIME1: float = 11.3
K4_PRIME1_STD: float = 2.03e5

K2_PRIME2: float = 1.0e-6
K3_PRIME2: float = 1.0e-6
K5_PRIME2: float = 2.4e-8
K6_PRIME2: float = 1.2e-8


def _as_float_array(value: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    """Convert input to a float64 NumPy array and report whether it was scalar."""
    arr = np.asarray(value, dtype=np.float64)
    return arr, arr.ndim == 0


def _unwrap_if_scalar(result: NDArray[np.float64], is_scalar: bool) -> ScalarOrArray:
    """Return a Python float when all inputs were scalar, else a float64 ndarray."""
    if is_scalar:
        return float(result.item())
    return np.asarray(result, dtype=np.float64)


def _resolve_state_params(
    ph: ArrayLike | None,
    pco2: ArrayLike | None,
    bpg_mm: ArrayLike | None,
    temp_c: ArrayLike | None,
    state: PhysiologicalState | None,
) -> tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]:
    """Resolve physiological parameters from explicit kwargs and optional state."""
    base_ph = state.ph_plasma if state is not None else STANDARD_PH_PLASMA
    base_pco2 = state.pco2 if state is not None else STANDARD_PCO2
    base_bpg = state.bpg_mm if state is not None else STANDARD_BPG_MM
    base_temp = state.temp_c if state is not None else STANDARD_TEMP_C

    return (
        base_ph if ph is None else ph,
        base_pco2 if pco2 is None else pco2,
        base_bpg if bpg_mm is None else bpg_mm,
        base_temp if temp_c is None else temp_c,
    )


@dataclass(frozen=True)
class DashEquilibriumResult:
    """Detailed output of the Dash et al. (2016) HbO2 equilibrium calculation.

    Mirrors the named list returned by R ``rbcOxy::model_oxy_dash()`` (``SHbO2``,
    ``K4prime``, ``KHbO2``) plus derived ``p50``, ``n_hill``, and ``ph_rbc``.

    Attributes
    ----------
    so2 : float or numpy.ndarray
        Hemoglobin oxygen saturation as fraction in [0, 1] (or [0, 100]% if
        ``as_percent=True``).
    k4_prime : float or numpy.ndarray
        Apparent O2 binding constant ``K4'`` in M^-1.
    k_hbo2 : float or numpy.ndarray
        Apparent overall Hb-O2 equilibrium association constant ``KHbO2`` in M^-1.
    p50 : float or numpy.ndarray
        Apparent hemoglobin P50 in mmHg.
    n_hill : float or numpy.ndarray
        PO2-dependent Hill cooperativity coefficient (dimensionless).
    ph_rbc : float or numpy.ndarray
        Intracellular erythrocyte pH (dimensionless).
    """

    so2: ScalarOrArray
    k4_prime: ScalarOrArray
    k_hbo2: ScalarOrArray
    p50: ScalarOrArray
    n_hill: ScalarOrArray
    ph_rbc: ScalarOrArray


def rbc_ph(ph_plasma: ArrayLike = STANDARD_PH_PLASMA) -> ScalarOrArray:
    """Convert plasma pH to intracellular erythrocyte pH (Siggaard-Andersen, 1971).

    .. math::

        \\text{pH}_{\\text{rbc}} = 0.795 \\cdot \\text{pH}_{\\text{plasma}} + 1.357

    Parameters
    ----------
    ph_plasma : float or array_like, default=7.4
        Extracellular plasma pH (must lie within [5.0, 9.0]).

    Returns
    -------
    float or numpy.ndarray
        Intracellular erythrocyte pH (7.24 at plasma pH 7.4).
    """
    ph_arr, is_scalar = _as_float_array(ph_plasma)
    if not np.all(np.isfinite(ph_arr) & (ph_arr >= 5.0) & (ph_arr <= 9.0)):
        raise ValueError("ph_plasma must lie within physiological bounds [5.0, 9.0].")
    result = 0.795 * ph_arr + 1.357
    return _unwrap_if_scalar(result, is_scalar)


def hill_n_dash(po2: ArrayLike) -> ScalarOrArray:
    """Calculate the PO2-dependent Hill coefficient nH (Dash et al., 2016, Eq. 11).

    .. math::

        n_{\\text{H}}(P_{\\text{O}_2}) = 2.82
        - 1.20 \\cdot 10^{-P_{\\text{O}_2} / 29.25}

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be >= 0).

    Returns
    -------
    float or numpy.ndarray
        Dynamic Hill cooperativity coefficient (dimensionless).
    """
    po2_arr, is_scalar = _as_float_array(po2)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")
    nh = HILL_ALPHA - HILL_BETA * np.power(10.0, -(po2_arr / HILL_GAMMA))
    return _unwrap_if_scalar(nh, is_scalar)


def o2_solubility_dash(
    temp_c: ArrayLike = STANDARD_TEMP_C,
    w_pl: ArrayLike = STANDARD_W_PL,
) -> ScalarOrArray:
    """Calculate O2 solubility in blood water in M/mmHg (Dash et al., 2016, Eq. 2a).

    Parameters
    ----------
    temp_c : float or array_like, default=37.0
        Temperature in degrees Celsius (must be within (0, 60)).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].

    Returns
    -------
    float or numpy.ndarray
        Oxygen solubility coefficient ``ao2`` in M / mmHg.
    """
    t_arr, t_scalar = _as_float_array(temp_c)
    w_arr, w_scalar = _as_float_array(w_pl)
    if not np.all(np.isfinite(t_arr) & (t_arr > 0.0) & (t_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")
    if not np.all(np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr <= 1.0)):
        raise ValueError("w_pl must lie within (0, 1].")

    dt = t_arr - 37.0
    ao2 = (1.37 - 0.0137 * dt + 0.00058 * np.square(dt)) * (1.0e-6 / w_arr)
    return _unwrap_if_scalar(ao2, t_scalar and w_scalar)


def co2_solubility_dash(
    temp_c: ArrayLike = STANDARD_TEMP_C,
    w_pl: ArrayLike = STANDARD_W_PL,
) -> ScalarOrArray:
    """Calculate CO2 solubility in blood water in M/mmHg (Dash et al., 2016, Eq. 2b).

    Parameters
    ----------
    temp_c : float or array_like, default=37.0
        Temperature in degrees Celsius (must be within (0, 60)).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].

    Returns
    -------
    float or numpy.ndarray
        Carbon dioxide solubility coefficient ``aco2`` in M / mmHg.
    """
    t_arr, t_scalar = _as_float_array(temp_c)
    w_arr, w_scalar = _as_float_array(w_pl)
    if not np.all(np.isfinite(t_arr) & (t_arr > 0.0) & (t_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")
    if not np.all(np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr <= 1.0)):
        raise ValueError("w_pl must lie within (0, 1].")

    dt = t_arr - 37.0
    aco2 = (3.07 - 0.057 * dt + 0.002 * np.square(dt)) * (1.0e-5 / w_arr)
    return _unwrap_if_scalar(aco2, t_scalar and w_scalar)


def free_o2_dash(
    po2: ArrayLike,
    temp_c: ArrayLike = STANDARD_TEMP_C,
    w_pl: ArrayLike = STANDARD_W_PL,
) -> ScalarOrArray:
    """Calculate free dissolved O2 concentration in blood water space (Eq. 2a).

    Parameters
    ----------
    po2 : float or array_like
        Oxygen partial pressure in mmHg (must be finite and >= 0).
    temp_c : float or array_like, default=37.0
        Blood temperature in degrees Celsius (must be within (0, 60)).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma (dimensionless, in (0, 1]).

    Returns
    -------
    float or numpy.ndarray
        Free dissolved oxygen concentration in M (mol / L).
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    t_arr, t_scalar = _as_float_array(temp_c)
    w_arr, w_scalar = _as_float_array(w_pl)
    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")

    ao2 = np.asarray(o2_solubility_dash(t_arr, w_arr), dtype=np.float64)
    return _unwrap_if_scalar(ao2 * po2_arr, po2_scalar and t_scalar and w_scalar)


def free_co2_dash(
    pco2: ArrayLike,
    temp_c: ArrayLike = STANDARD_TEMP_C,
    w_pl: ArrayLike = STANDARD_W_PL,
) -> ScalarOrArray:
    """Calculate free dissolved CO2 concentration in blood water space (Eq. 2b).

    Parameters
    ----------
    pco2 : float or array_like
        Carbon dioxide partial pressure in mmHg (must be finite and >= 0).
    temp_c : float or array_like, default=37.0
        Blood temperature in degrees Celsius (must be within (0, 60)).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma (dimensionless, in (0, 1]).

    Returns
    -------
    float or numpy.ndarray
        Free dissolved carbon dioxide concentration in M (mol / L).
    """
    pco2_arr, pco2_scalar = _as_float_array(pco2)
    t_arr, t_scalar = _as_float_array(temp_c)
    w_arr, w_scalar = _as_float_array(w_pl)
    if not np.all(np.isfinite(pco2_arr) & (pco2_arr >= 0)):
        raise ValueError("pco2 must be finite and non-negative (>= 0 mmHg).")

    aco2 = np.asarray(co2_solubility_dash(t_arr, w_arr), dtype=np.float64)
    return _unwrap_if_scalar(aco2 * pco2_arr, pco2_scalar and t_scalar and w_scalar)


def _compute_f_factors(
    ph_rbc_arr: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Calculate binding polynomial factors F1–F4 (Dash et al., 2016, Eqs. 4a–4d)."""
    h_conc = np.power(10.0, -ph_rbc_arr)
    f1 = 1.0 + (K2_PRIME2 / h_conc)
    f2 = 1.0 + (K3_PRIME2 / h_conc)
    f3 = 1.0 + (h_conc / K5_PRIME2)
    f4 = 1.0 + (h_conc / K6_PRIME2)
    return f1, f2, f3, f4


#: Upper threshold above which an intracellular RBC pH input triggers a sanity warning
_HIGH_RBC_PH_WARNING_THRESHOLD: float = 7.35


def _warn_if_high_rbc_ph(
    ph_arr: NDArray[np.float64],
    is_blood_ph: bool,
    *,
    stacklevel: int = 3,
) -> None:
    """Warn if is_blood_ph=False is passed with pH values typical of plasma (> 7.35)."""
    if not is_blood_ph and np.any(ph_arr > _HIGH_RBC_PH_WARNING_THRESHOLD):
        max_ph = float(np.max(ph_arr))
        warnings.warn(
            f"is_blood_ph=False treats 'ph' as intracellular erythrocyte pH "
            f"(standard reference pH_s=7.24), but received ph up to {max_ph:.3f} "
            f"(> {_HIGH_RBC_PH_WARNING_THRESHOLD}). If your input is extracellular "
            "blood/plasma pH (~7.40 at rest), use is_blood_ph=True (default).",
            UserWarning,
            stacklevel=stacklevel,
        )


def _compute_p50_from_rbc_ph(
    ph_rbc_arr: NDArray[np.float64],
    pco2_arr: NDArray[np.float64],
    bpg_arr: NDArray[np.float64],
    temp_arr: NDArray[np.float64],
    p50_s_arr: NDArray[np.float64],
    ph_s_arr: NDArray[np.float64],
    pco2_s_arr: NDArray[np.float64],
    bpg_s_arr: NDArray[np.float64],
    temp_s_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate Dash et al. (2016) Eqs. 9a–9d & 10 from intracellular RBC pH."""
    dph = ph_rbc_arr - ph_s_arr
    dco2 = pco2_arr - pco2_s_arr
    # Convert mM -> M to match Dash et al. (2016) Eq. 9c coefficients
    dbpg_m = (bpg_arr - bpg_s_arr) * 1.0e-3
    dtemp = temp_arr - temp_s_arr

    p50_dph = p50_s_arr - 25.535 * dph + 10.646 * (dph**2) - 1.764 * (dph**3)
    p50_dco2 = p50_s_arr + 0.1273 * dco2 + 1.083e-4 * (dco2**2)
    p50_dbpg = p50_s_arr + 795.63 * dbpg_m - 19660.89 * (dbpg_m**2)
    p50_dtemp = (
        p50_s_arr
        + 1.435 * dtemp
        + 4.163e-2 * (dtemp**2)
        + 6.86e-4 * (dtemp**3)
    )

    return (
        p50_s_arr
        * (p50_dph / p50_s_arr)
        * (p50_dco2 / p50_s_arr)
        * (p50_dbpg / p50_s_arr)
        * (p50_dtemp / p50_s_arr)
    )


def p50_dash(
    ph: ArrayLike | None = None,
    pco2: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    p50_s: ArrayLike = STANDARD_P50,
    ph_s: ArrayLike = STANDARD_PH_RBC,
    pco2_s: ArrayLike = STANDARD_PCO2,
    bpg_s_mm: ArrayLike = STANDARD_BPG_MM,
    temp_s: ArrayLike = STANDARD_TEMP_C,
) -> ScalarOrArray:
    """Calculate hemoglobin P50 (mmHg) from pH, PCO2, 2,3-BPG, and temperature.

    Implements Equations 9a–9d and Equation 10 from Dash et al. (2016), matching
    R ``rbcOxy::model_p50()``.

    Parameters
    ----------
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular
        erythrocyte pH (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular erythrocyte 2,3-BPG concentration in mM (default 4.65 mM,
        equivalent to ``4.65e-3`` M in Dash et al.). Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0). Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional parameter bundle providing defaults for ``ph``, ``pco2``,
        ``bpg_mm``, and ``temp_c``.
    is_blood_ph : bool, default=True
        If True, convert ``ph`` from plasma pH to erythrocyte pH via ``rbc_ph()``.
        If False, treat ``ph`` directly as intracellular erythrocyte pH.
    p50_s : float or array_like, default=26.8
        Reference P50 at standard conditions (mmHg).
    ph_s : float or array_like, default=7.24
        Reference intracellular erythrocyte pH.
    pco2_s : float or array_like, default=40.0
        Reference PCO2 (mmHg).
    bpg_s_mm : float or array_like, default=4.65
        Reference intracellular 2,3-BPG concentration (mM).
    temp_s : float or array_like, default=37.0
        Reference temperature (degrees Celsius).

    Returns
    -------
    float or numpy.ndarray
        Apparent hemoglobin P50 in mmHg.
    """
    ph_val, pco2_val, bpg_val, temp_val = _resolve_state_params(
        ph, pco2, bpg_mm, temp_c, state
    )

    ph_arr, ph_scalar = _as_float_array(ph_val)
    pco2_arr, pco2_scalar = _as_float_array(pco2_val)
    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)

    p50_s_arr, p50_s_scalar = _as_float_array(p50_s)
    ph_s_arr, ph_s_scalar = _as_float_array(ph_s)
    pco2_s_arr, pco2_s_scalar = _as_float_array(pco2_s)
    bpg_s_arr, bpg_s_scalar = _as_float_array(bpg_s_mm)
    temp_s_arr, temp_s_scalar = _as_float_array(temp_s)

    if not np.all(np.isfinite(ph_arr) & (ph_arr >= 5.0) & (ph_arr <= 9.0)):
        raise ValueError("ph must lie within physiological bounds [5.0, 9.0].")
    if not np.all(np.isfinite(pco2_arr) & (pco2_arr >= 0)):
        raise ValueError("pco2 must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(bpg_arr) & (bpg_arr >= 0)):
        raise ValueError("bpg_mm must be finite and non-negative (>= 0 mM).")
    if not np.all(np.isfinite(temp_arr) & (temp_arr > 0.0) & (temp_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")
    if not np.all(np.isfinite(p50_s_arr) & (p50_s_arr > 0)):
        raise ValueError("p50_s must be finite and strictly positive (> 0 mmHg).")
    if not np.all(np.isfinite(ph_s_arr) & (ph_s_arr >= 5.0) & (ph_s_arr <= 9.0)):
        raise ValueError("ph_s must lie within physiological bounds [5.0, 9.0].")
    if not np.all(np.isfinite(pco2_s_arr) & (pco2_s_arr >= 0)):
        raise ValueError("pco2_s must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(bpg_s_arr) & (bpg_s_arr >= 0)):
        raise ValueError("bpg_s_mm must be finite and non-negative (>= 0 mM).")
    if not np.all(np.isfinite(temp_s_arr) & (temp_s_arr > 0.0) & (temp_s_arr < 60.0)):
        raise ValueError("temp_s must lie within (0, 60) degrees Celsius.")

    _warn_if_high_rbc_ph(ph_arr, is_blood_ph, stacklevel=3)

    ph_rbc_arr = (
        np.asarray(rbc_ph(ph_arr), dtype=np.float64) if is_blood_ph else ph_arr
    )

    p50 = _compute_p50_from_rbc_ph(
        ph_rbc_arr,
        pco2_arr,
        bpg_arr,
        temp_arr,
        p50_s_arr,
        ph_s_arr,
        pco2_s_arr,
        bpg_s_arr,
        temp_s_arr,
    )

    is_scalar = (
        ph_scalar
        and pco2_scalar
        and bpg_scalar
        and temp_scalar
        and p50_s_scalar
        and ph_s_scalar
        and pco2_s_scalar
        and bpg_s_scalar
        and temp_s_scalar
    )
    return _unwrap_if_scalar(p50, is_scalar)


def dash_oxygen_equilibrium(
    po2: ArrayLike,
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
    as_percent: bool = False,
) -> DashEquilibriumResult:
    """Evaluate the full Dash et al. (2016) HbO2 equilibrium model (Eqs. 1a, 3a, 7).

    Matches R ``rbcOxy::model_oxy_dash()`` and returns ``SHbO2``, ``K4prime``,
    ``KHbO2``, ``p50``, ``n_hill``, and ``ph_rbc`` in a frozen
    :class:`DashEquilibriumResult`.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC pH
        (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0). Overrides ``state.pco2``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65). Overrides
        ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Temperature in degrees Celsius (default 37.0). Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle.
    is_blood_ph : bool, default=True
        Whether ``ph`` is plasma pH (True) or intracellular RBC pH (False).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma.
    p50_var : bool, default=True
        If True, compute P50 dynamically from pH, PCO2, 2,3-BPG, and temperature.
        If False, hold P50 fixed at ``STANDARD_P50`` (26.8 mmHg).
    k4_var : bool, default=True
        If True, compute apparent ``K4'`` dynamically using Eq. 7 and variable ``nH``.
        If False, hold ``K4'`` fixed at ``2.03e5`` (Table 1 standard value).
    as_percent : bool, default=False
        If True, return ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    DashEquilibriumResult
        Equilibrium saturation and intermediate equilibrium constants.
    """
    ph_val, pco2_val, bpg_val, temp_val = _resolve_state_params(
        ph, pco2, bpg_mm, temp_c, state
    )

    po2_arr, po2_scalar = _as_float_array(po2)
    ph_arr, ph_scalar = _as_float_array(ph_val)
    pco2_arr, pco2_scalar = _as_float_array(pco2_val)
    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    w_arr, w_scalar = _as_float_array(w_pl)

    if not np.all(np.isfinite(po2_arr) & (po2_arr >= 0)):
        raise ValueError("po2 must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(pco2_arr) & (pco2_arr >= 0)):
        raise ValueError("pco2 must be finite and non-negative (>= 0 mmHg).")
    if not np.all(np.isfinite(bpg_arr) & (bpg_arr >= 0)):
        raise ValueError("bpg_mm must be finite and non-negative (>= 0 mM).")
    if not np.all(np.isfinite(ph_arr) & (ph_arr >= 5.0) & (ph_arr <= 9.0)):
        raise ValueError("ph must lie within physiological bounds [5.0, 9.0].")
    if not np.all(np.isfinite(temp_arr) & (temp_arr > 0.0) & (temp_arr < 60.0)):
        raise ValueError("temp_c must lie within (0, 60) degrees Celsius.")
    if not np.all(np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr <= 1.0)):
        raise ValueError("w_pl must lie within (0, 1].")

    _warn_if_high_rbc_ph(ph_arr, is_blood_ph, stacklevel=3)

    ph_rbc_arr = (
        np.asarray(rbc_ph(ph_arr), dtype=np.float64) if is_blood_ph else ph_arr
    )

    ao2 = np.asarray(o2_solubility_dash(temp_arr, w_arr), dtype=np.float64)
    aco2 = np.asarray(co2_solubility_dash(temp_arr, w_arr), dtype=np.float64)
    free_o2 = ao2 * po2_arr
    free_co2 = aco2 * pco2_arr

    f1, f2, f3, f4 = _compute_f_factors(ph_rbc_arr)

    if p50_var:
        p50_arr = _compute_p50_from_rbc_ph(
            ph_rbc_arr,
            pco2_arr,
            bpg_arr,
            temp_arr,
            np.asarray(STANDARD_P50, dtype=np.float64),
            np.asarray(STANDARD_PH_RBC, dtype=np.float64),
            np.asarray(STANDARD_PCO2, dtype=np.float64),
            np.asarray(STANDARD_BPG_MM, dtype=np.float64),
            np.asarray(STANDARD_TEMP_C, dtype=np.float64),
        )
    else:
        p50_arr = np.asarray(STANDARD_P50, dtype=np.float64)

    nh_arr = np.asarray(hill_n_dash(po2_arr), dtype=np.float64)

    if k4_var:
        num = np.power(free_o2, nh_arr - 1.0) * (K2_PRIME1 * free_co2 * f1 + f3)
        den = np.power(ao2 * p50_arr, nh_arr) * (K3_PRIME1 * free_co2 * f2 + f4)
        k4_prime = num / den
    else:
        k4_prime = np.asarray(K4_PRIME1_STD, dtype=np.float64)

    k_hbo2 = (
        k4_prime * (K3_PRIME1 * free_co2 * f2 + f4) / (K2_PRIME1 * free_co2 * f1 + f3)
    )
    kh_o2 = k_hbo2 * free_o2
    so2_arr = kh_o2 / (1.0 + kh_o2)

    if as_percent:
        so2_arr = so2_arr * 100.0

    all_scalar = (
        po2_scalar
        and ph_scalar
        and pco2_scalar
        and bpg_scalar
        and temp_scalar
        and w_scalar
    )
    p50_scalar = (
        True
        if not p50_var
        else (ph_scalar and pco2_scalar and bpg_scalar and temp_scalar)
    )

    return DashEquilibriumResult(
        so2=_unwrap_if_scalar(np.asarray(so2_arr, dtype=np.float64), all_scalar),
        k4_prime=_unwrap_if_scalar(
            np.asarray(k4_prime, dtype=np.float64), all_scalar if k4_var else True
        ),
        k_hbo2=_unwrap_if_scalar(np.asarray(k_hbo2, dtype=np.float64), all_scalar),
        p50=_unwrap_if_scalar(p50_arr, p50_scalar),
        n_hill=_unwrap_if_scalar(nh_arr, po2_scalar),
        ph_rbc=_unwrap_if_scalar(ph_rbc_arr, ph_scalar),
    )


def so2_dash(
    po2: ArrayLike,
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
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin oxygen saturation (SO2) using Dash et al. (2016).

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be >= 0).
    ph : float or array_like, optional
        Plasma pH (default 7.4) or intracellular RBC pH if ``is_blood_ph=False``.
    pco2 : float or array_like, optional
        Partial pressure of CO2 in mmHg (default 40.0).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        Whether ``ph`` is plasma pH (True) or intracellular RBC pH (False).
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma.
    p50_var : bool, default=True
        Compute dynamic P50 from allosteric effectors (True) or use 26.8 mmHg (False).
    k4_var : bool, default=True
        Compute dynamic ``K4'`` with PO2-dependent Hill coefficient (True) or
        fixed ``K4' = 2.03e5`` (False).
    as_percent : bool, default=False
        If True, return saturation on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100] if ``as_percent=True``).
    """
    result = dash_oxygen_equilibrium(
        po2=po2,
        ph=ph,
        pco2=pco2,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        state=state,
        is_blood_ph=is_blood_ph,
        w_pl=w_pl,
        p50_var=p50_var,
        k4_var=k4_var,
        as_percent=as_percent,
    )
    return result.so2
