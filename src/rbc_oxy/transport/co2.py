"""Whole-blood carbon dioxide transport, buffering, and Haldane shift models.

Implements the Dash & Bassingthwaighte (2010, 2016) carbamino-CO2, dissolved
CO2, and Gibbs-Donnan bicarbonate equilibria together with the Siggaard-Andersen
(1974) / Van Slyke closed-buffer blood pH solver for physiological Haldane
coupling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from rbc_oxy.constants import (
    STANDARD_ARTERIAL_PO2,
    STANDARD_BPG_MM,
    STANDARD_HB_G_DL,
    STANDARD_HCT,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_TEMP_C,
    STANDARD_VENOUS_PO2,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import (
    K2_PRIME1,
    K3_PRIME1,
    _as_float_array,
    _compute_f_factors,
    _unwrap_if_scalar,
    dash_oxygen_equilibrium,
    free_co2_dash,
    free_o2_dash,
    rbc_ph,
    so2_dash,
)
from rbc_oxy.transport.capacity import (
    HB_MOLAR_MASS_G_MOL,
    STANDARD_WATER_PLASMA,
    STANDARD_WATER_RBC,
)

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# CO2 Transport & Buffering Constants
# ---------------------------------------------------------------------------

#: STPD molar volume of CO2 (L CO2 / mol; mol/L * 22.256 * 100 -> mL CO2 / dL blood)
CO2_MOLAR_VOLUME_L_MOL: float = 22.256

#: Apparent plasma carbonic acid pK1 at 37 C (dimensionless)
#: Temperature dependence: pK1(T) = 6.0907 - 0.0047 * (temp_c - 37.0)
CARBONIC_PK1_STD: float = 6.0907

#: Plasma non-bicarbonate buffer value (mM / pH unit; Siggaard-Andersen 1974)
VAN_SLYKE_BETA_INTERCEPT: float = 7.7

#: Hemoglobin non-bicarbonate buffer slope (mM / pH unit per g/dL Hb)
VAN_SLYKE_BETA_HB_SLOPE: float = 1.43

#: Net whole-blood oxylabile H+ uptake per heme deoxygenated (mol H+ / mol heme O2)
HALDANE_PROTON_COEFF: float = 0.30


@dataclass(frozen=True)
class CO2TransportResult:
    """Whole-blood CO2 speciation and total content result.

    All content fields are in ``mL CO2 / dL blood`` by default, or
    ``mol CO2 / L blood`` when ``as_molar=True``.

    Attributes
    ----------
    total_co2 : float or numpy.ndarray
        Total whole-blood CO2 content (``dissolved_co2 + bicarbonate_co2 +
        carbamino_co2``) in mL CO2 / dL blood (or mol CO2 / L blood).
    dissolved_co2 : float or numpy.ndarray
        Physically dissolved CO2 in whole-blood water space in mL CO2 / dL blood
        (or mol CO2 / L blood).
    bicarbonate_co2 : float or numpy.ndarray
        Whole-blood HCO3- across plasma and erythrocyte water spaces under
        Gibbs-Donnan equilibrium in mL CO2 / dL blood (or mol CO2 / L blood).
    carbamino_co2 : float or numpy.ndarray
        Hemoglobin-bound carbamino-CO2 (HbCO2) in mL CO2 / dL blood
        (or mol CO2 / L blood).
    shbco2 : float or numpy.ndarray
        Fractional hemoglobin carbamino-CO2 saturation in [0, 1] (dimensionless).
    """

    total_co2: ScalarOrArray
    dissolved_co2: ScalarOrArray
    bicarbonate_co2: ScalarOrArray
    carbamino_co2: ScalarOrArray
    shbco2: ScalarOrArray


def _check_non_negative(arr: NDArray[np.float64], name: str, unit: str) -> None:
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative (>= 0 {unit}).")


def _check_positive(arr: NDArray[np.float64], name: str, unit: str) -> None:
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive (> 0 {unit}).")


def _check_open_unit(arr: NDArray[np.float64], name: str) -> None:
    if not np.all(np.isfinite(arr)) or np.any((arr <= 0.0) | (arr >= 1.0)):
        raise ValueError(f"{name} must be finite and lie strictly within (0, 1).")


def _check_half_open_unit(arr: NDArray[np.float64], name: str) -> None:
    if not np.all(np.isfinite(arr)) or np.any((arr <= 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must be finite and lie within (0, 1].")


def _check_ph(arr: NDArray[np.float64], name: str = "ph") -> None:
    if not np.all(np.isfinite(arr)) or np.any((arr < 5.0) | (arr > 9.0)):
        raise ValueError(f"{name} must be finite and lie within [5.0, 9.0].")


def _check_temp_c(arr: NDArray[np.float64], name: str = "temp_c") -> None:
    if not np.all(np.isfinite(arr)) or np.any((arr <= 0.0) | (arr >= 60.0)):
        raise ValueError(
            f"{name} must be finite and lie within (0, 60) degrees Celsius."
        )


def _format_co2_concentration(
    mol_l: NDArray[np.float64],
    is_scalar: bool,
    as_molar: bool,
) -> ScalarOrArray:
    """Convert mol CO2 / L blood to mL CO2 / dL blood unless as_molar=True."""
    out = mol_l if as_molar else mol_l * CO2_MOLAR_VOLUME_L_MOL * 100.0
    return _unwrap_if_scalar(np.asarray(out, dtype=np.float64), is_scalar)


def shbco2_dash(
    pco2: ArrayLike,
    po2: ArrayLike = STANDARD_ARTERIAL_PO2,
    ph: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    w_pl: ArrayLike = STANDARD_WATER_PLASMA,
    p50_var: bool = True,
    k4_var: bool = True,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate fractional carbamino-hemoglobin saturation SHbCO2 (Dash et al., 2016).

    Implements Dash et al. (2016) Eqs. 1b & 3b linking O2 and CO2 binding via
    H+ / carbamate allosteric linkage.

    Parameters
    ----------
    pco2 : float or array_like
        Partial pressure of CO2 in mmHg (must be finite and >= 0).
    po2 : float or array_like, default=100.0
        Partial pressure of O2 in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC pH
        (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    bpg_mm : float or array_like, optional
        Intracellular erythrocyte 2,3-BPG concentration in mM (default 4.65).
        Overrides ``state.bpg_mm``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0). Overrides ``state.temp_c``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        If True, ``ph`` is extracellular plasma pH; if False, intracellular RBC pH.
    w_pl : float or array_like, default=0.94
        Fractional water space of plasma (dimensionless, in (0, 1]).
    p50_var : bool, default=True
        Use dynamic P50 from allosteric effectors (True) or fixed 26.8 mmHg (False).
    k4_var : bool, default=True
        Use dynamic ``K4'`` (True) or fixed ``2.03e5`` M^-1 (False).
    as_percent : bool, default=False
        If True, return saturation on a 0-100% scale instead of [0, 1] fraction.

    Returns
    -------
    float or numpy.ndarray
        Carbamino-hemoglobin saturation ``SHbCO2`` in [0, 1] (or [0, 100]%).
    """
    ph_val = (
        ph
        if ph is not None
        else (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
    )
    bpg_val = (
        bpg_mm
        if bpg_mm is not None
        else (state.bpg_mm if state is not None else STANDARD_BPG_MM)
    )
    temp_val = (
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )

    pco2_arr, pco2_scalar = _as_float_array(pco2)
    po2_arr, po2_scalar = _as_float_array(po2)
    ph_arr, ph_scalar = _as_float_array(ph_val)
    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    w_arr, w_scalar = _as_float_array(w_pl)

    _check_non_negative(pco2_arr, "pco2", "mmHg")
    _check_non_negative(po2_arr, "po2", "mmHg")
    _check_ph(ph_arr)
    _check_non_negative(bpg_arr, "bpg_mm", "mM")
    _check_temp_c(temp_arr)
    _check_half_open_unit(w_arr, "w_pl")

    ph_rbc_arr = (
        np.asarray(rbc_ph(ph_arr), dtype=np.float64) if is_blood_ph else ph_arr
    )
    f1, f2, f3, f4 = _compute_f_factors(ph_rbc_arr)
    free_o2 = np.asarray(free_o2_dash(po2_arr, temp_arr, w_arr), dtype=np.float64)
    free_co2 = np.asarray(free_co2_dash(pco2_arr, temp_arr, w_arr), dtype=np.float64)

    eq = dash_oxygen_equilibrium(
        po2_arr,
        ph=ph_arr,
        pco2=pco2_arr,
        bpg_mm=bpg_arr,
        temp_c=temp_arr,
        is_blood_ph=is_blood_ph,
        w_pl=w_arr,
        p50_var=p50_var,
        k4_var=k4_var,
    )
    k4_o2 = np.where(
        po2_arr == 0.0,
        0.0,
        np.asarray(eq.k4_prime, dtype=np.float64) * free_o2,
    )
    k_hbco2 = (K2_PRIME1 * f1 + K3_PRIME1 * k4_o2 * f2) / (f3 + k4_o2 * f4)
    shbco2 = (k_hbco2 * free_co2) / (1.0 + k_hbco2 * free_co2)
    if as_percent:
        shbco2 = shbco2 * 100.0

    all_scalar = (
        pco2_scalar
        and po2_scalar
        and ph_scalar
        and bpg_scalar
        and temp_scalar
        and w_scalar
    )
    return _unwrap_if_scalar(np.asarray(shbco2, dtype=np.float64), all_scalar)


def dissolved_co2_dash(
    pco2: ArrayLike,
    temp_c: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    water_plasma: ArrayLike = STANDARD_WATER_PLASMA,
    water_rbc: ArrayLike = STANDARD_WATER_RBC,
    as_molar: bool = False,
) -> ScalarOrArray:
    """Calculate physically dissolved CO2 in whole-blood water space.

    Parameters
    ----------
    pco2 : float or array_like
        Partial pressure of CO2 in mmHg (must be finite and >= 0).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hct : float or array_like, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    water_plasma : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].
    water_rbc : float or array_like, default=0.65
        Fractional water space of erythrocytes in (0, 1].
    as_molar : bool, default=False
        If True, return concentration in mol CO2 / L blood instead of mL CO2 / dL blood.

    Returns
    -------
    float or numpy.ndarray
        Dissolved CO2 concentration in mL CO2 / dL blood (or mol CO2 / L blood).
    """
    temp_val = (
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )
    hct_val = (
        hct if hct is not None else (state.hct if state is not None else STANDARD_HCT)
    )

    pco2_arr, pco2_scalar = _as_float_array(pco2)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    hct_arr, hct_scalar = _as_float_array(hct_val)
    w_pl_arr, w_pl_scalar = _as_float_array(water_plasma)
    w_rbc_arr, w_rbc_scalar = _as_float_array(water_rbc)

    _check_non_negative(pco2_arr, "pco2", "mmHg")
    _check_temp_c(temp_arr)
    _check_open_unit(hct_arr, "hct")
    _check_half_open_unit(w_pl_arr, "water_plasma")
    _check_half_open_unit(w_rbc_arr, "water_rbc")

    blood_w = (1.0 - hct_arr) * w_pl_arr + hct_arr * w_rbc_arr
    free_co2 = np.asarray(
        free_co2_dash(pco2_arr, temp_arr, w_pl_arr), dtype=np.float64
    )
    mol_l = blood_w * free_co2

    all_scalar = (
        pco2_scalar and temp_scalar and hct_scalar and w_pl_scalar and w_rbc_scalar
    )
    return _format_co2_concentration(mol_l, all_scalar, as_molar)


def bicarbonate_dash(
    pco2: ArrayLike,
    ph: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    water_plasma: ArrayLike = STANDARD_WATER_PLASMA,
    water_rbc: ArrayLike = STANDARD_WATER_RBC,
    as_molar: bool = False,
) -> ScalarOrArray:
    """Calculate whole-blood bicarbonate (HCO3-) across plasma and RBC water spaces.

    Uses temperature-dependent carbonic acid apparent ``pK1(T)`` and
    Gibbs-Donnan proton/bicarbonate partitioning between plasma and RBC water.

    Parameters
    ----------
    pco2 : float or array_like
        Partial pressure of CO2 in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC pH
        (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hct : float or array_like, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        If True, ``ph`` is extracellular plasma pH; if False, intracellular RBC pH.
    water_plasma : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].
    water_rbc : float or array_like, default=0.65
        Fractional water space of erythrocytes in (0, 1].
    as_molar : bool, default=False
        If True, return concentration in mol CO2 / L blood instead of mL CO2 / dL blood.

    Returns
    -------
    float or numpy.ndarray
        Whole-blood bicarbonate content in mL CO2 / dL blood (or mol CO2 / L blood).
    """
    ph_val = (
        ph
        if ph is not None
        else (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
    )
    temp_val = (
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )
    hct_val = (
        hct if hct is not None else (state.hct if state is not None else STANDARD_HCT)
    )

    pco2_arr, pco2_scalar = _as_float_array(pco2)
    ph_arr, ph_scalar = _as_float_array(ph_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    hct_arr, hct_scalar = _as_float_array(hct_val)
    w_pl_arr, w_pl_scalar = _as_float_array(water_plasma)
    w_rbc_arr, w_rbc_scalar = _as_float_array(water_rbc)

    _check_non_negative(pco2_arr, "pco2", "mmHg")
    _check_ph(ph_arr)
    _check_temp_c(temp_arr)
    _check_open_unit(hct_arr, "hct")
    _check_half_open_unit(w_pl_arr, "water_plasma")
    _check_half_open_unit(w_rbc_arr, "water_rbc")

    if is_blood_ph:
        ph_pl = ph_arr
        ph_rbc_val = np.asarray(rbc_ph(ph_pl), dtype=np.float64)
    else:
        ph_rbc_val = ph_arr
        ph_pl = (ph_rbc_val - 1.357) / 0.795

    r_donnan = np.power(10.0, ph_rbc_val - ph_pl)
    pk1 = CARBONIC_PK1_STD - 0.0047 * (temp_arr - 37.0)
    k1 = np.power(10.0, -pk1)

    co2_w = np.asarray(free_co2_dash(pco2_arr, temp_arr, w_pl_arr), dtype=np.float64)
    hco3_pl_w = k1 * co2_w / np.power(10.0, -ph_pl)
    mol_l = ((1.0 - hct_arr) * w_pl_arr + hct_arr * w_rbc_arr * r_donnan) * hco3_pl_w

    all_scalar = (
        pco2_scalar
        and ph_scalar
        and temp_scalar
        and hct_scalar
        and w_pl_scalar
        and w_rbc_scalar
    )
    return _format_co2_concentration(mol_l, all_scalar, as_molar)


def carbamino_co2_dash(
    pco2: ArrayLike,
    po2: ArrayLike = STANDARD_ARTERIAL_PO2,
    ph: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    hb_g_dl: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    water_plasma: ArrayLike = STANDARD_WATER_PLASMA,
    as_molar: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin-bound carbamino-CO2 (HbCO2) content in blood.

    Parameters
    ----------
    pco2 : float or array_like
        Partial pressure of CO2 in mmHg (must be finite and >= 0).
    po2 : float or array_like, default=100.0
        Partial pressure of O2 in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC pH
        (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 or ``state.bpg_mm``).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hb_g_dl : float or array_like, optional
        Total blood hemoglobin concentration in g/dL (default 15.0 or
        ``state.hb_g_dl``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        If True, ``ph`` is extracellular plasma pH; if False, intracellular RBC pH.
    water_plasma : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].
    as_molar : bool, default=False
        If True, return concentration in mol CO2 / L blood instead of mL CO2 / dL blood.

    Returns
    -------
    float or numpy.ndarray
        Carbamino-CO2 concentration in mL CO2 / dL blood (or mol CO2 / L blood).
    """
    hb_val = (
        hb_g_dl
        if hb_g_dl is not None
        else (state.hb_g_dl if state is not None else STANDARD_HB_G_DL)
    )
    hb_arr, hb_scalar = _as_float_array(hb_val)
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")

    shbco2 = shbco2_dash(
        pco2,
        po2=po2,
        ph=ph,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        state=state,
        is_blood_ph=is_blood_ph,
        w_pl=water_plasma,
    )
    shbco2_scalar = isinstance(shbco2, float)
    shbco2_arr = np.asarray(shbco2, dtype=np.float64)
    mol_l = 4.0 * (hb_arr * 10.0 / HB_MOLAR_MASS_G_MOL) * shbco2_arr
    return _format_co2_concentration(mol_l, hb_scalar and shbco2_scalar, as_molar)


def blood_co2_content_dash(
    pco2: ArrayLike,
    po2: ArrayLike = STANDARD_ARTERIAL_PO2,
    ph: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    hb_g_dl: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    is_blood_ph: bool = True,
    water_plasma: ArrayLike = STANDARD_WATER_PLASMA,
    water_rbc: ArrayLike = STANDARD_WATER_RBC,
    as_molar: bool = False,
) -> CO2TransportResult:
    """Calculate whole-blood CO2 content and speciation (Dash et al., 2016).

    Computes physically dissolved CO2, Gibbs-Donnan distributed bicarbonate
    (HCO3-), and oxygen-linked carbamino-CO2 (HbCO2), returning all five
    fields with consistent broadcasted scalar or ``float64`` ``ndarray`` shape.

    Parameters
    ----------
    pco2 : float or array_like
        Partial pressure of CO2 in mmHg (must be finite and >= 0).
    po2 : float or array_like, default=100.0
        Partial pressure of O2 in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Plasma pH (when ``is_blood_ph=True``, default 7.4) or intracellular RBC pH
        (when ``is_blood_ph=False``). Overrides ``state.ph_plasma``.
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 or ``state.bpg_mm``).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hb_g_dl : float or array_like, optional
        Total hemoglobin concentration in g/dL (default 15.0 or ``state.hb_g_dl``).
    hct : float or array_like, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    is_blood_ph : bool, default=True
        If True, ``ph`` is extracellular plasma pH; if False, intracellular RBC pH.
    water_plasma : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].
    water_rbc : float or array_like, default=0.65
        Fractional water space of erythrocytes in (0, 1].
    as_molar : bool, default=False
        If True, return CO2 contents in mol CO2 / L blood instead of mL CO2 / dL blood.

    Returns
    -------
    CO2TransportResult
        Frozen dataclass containing ``total_co2``, ``dissolved_co2``,
        ``bicarbonate_co2``, ``carbamino_co2``, and ``shbco2``.
    """
    dissolved = dissolved_co2_dash(
        pco2,
        temp_c=temp_c,
        hct=hct,
        state=state,
        water_plasma=water_plasma,
        water_rbc=water_rbc,
        as_molar=as_molar,
    )
    bicarb = bicarbonate_dash(
        pco2,
        ph=ph,
        temp_c=temp_c,
        hct=hct,
        state=state,
        is_blood_ph=is_blood_ph,
        water_plasma=water_plasma,
        water_rbc=water_rbc,
        as_molar=as_molar,
    )
    shbco2 = shbco2_dash(
        pco2,
        po2=po2,
        ph=ph,
        bpg_mm=bpg_mm,
        temp_c=temp_c,
        state=state,
        is_blood_ph=is_blood_ph,
        w_pl=water_plasma,
    )

    hb_val = (
        hb_g_dl
        if hb_g_dl is not None
        else (state.hb_g_dl if state is not None else STANDARD_HB_G_DL)
    )
    hb_arr, hb_scalar = _as_float_array(hb_val)
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")

    carbamino_mol = 4.0 * (hb_arr * 10.0 / HB_MOLAR_MASS_G_MOL) * np.asarray(
        shbco2, dtype=np.float64
    )
    carbamino = _format_co2_concentration(
        carbamino_mol, hb_scalar and isinstance(shbco2, float), as_molar
    )

    all_scalar = (
        isinstance(dissolved, float)
        and isinstance(bicarb, float)
        and isinstance(carbamino, float)
        and isinstance(shbco2, float)
    )
    diss_b, bic_b, carb_b, shb_b = np.broadcast_arrays(
        np.asarray(dissolved, dtype=np.float64),
        np.asarray(bicarb, dtype=np.float64),
        np.asarray(carbamino, dtype=np.float64),
        np.asarray(shbco2, dtype=np.float64),
    )
    tot_b = diss_b + bic_b + carb_b

    return CO2TransportResult(
        total_co2=_unwrap_if_scalar(tot_b, all_scalar),
        dissolved_co2=_unwrap_if_scalar(diss_b, all_scalar),
        bicarbonate_co2=_unwrap_if_scalar(bic_b, all_scalar),
        carbamino_co2=_unwrap_if_scalar(carb_b, all_scalar),
        shbco2=_unwrap_if_scalar(shb_b, all_scalar),
    )


def solve_blood_ph(
    pco2: ArrayLike,
    po2: ArrayLike,
    *,
    pco2_ref: float | None = None,
    po2_ref: float = STANDARD_ARTERIAL_PO2,
    ph_ref: float | None = None,
    bpg_mm: float | None = None,
    temp_c: float | None = None,
    hb_g_dl: float | None = None,
    hct: float | None = None,
    state: PhysiologicalState | None = None,
    haldane_coupled: bool = True,
) -> ScalarOrArray:
    """Solve closed-buffer whole-blood plasma pH via Van Slyke / Siggaard-Andersen.

    Finds the plasma pH balancing whole-blood bicarbonate change, non-bicarbonate
    buffering (plasma + hemoglobin), and optional Haldane oxylabile proton uptake
    relative to a reference arterial state.

    Parameters
    ----------
    pco2 : float or array_like
        Target CO2 partial pressure in mmHg (must be finite and > 0).
    po2 : float or array_like
        Target O2 partial pressure in mmHg (must be finite and >= 0).
    pco2_ref : float, optional
        Reference CO2 partial pressure in mmHg (default 40.0 or ``state.pco2``; > 0).
    po2_ref : float, default=100.0
        Reference O2 partial pressure in mmHg (>= 0).
    ph_ref : float, optional
        Reference plasma pH (default 7.4 or ``state.ph_plasma``; in [5.5, 8.5]).
    bpg_mm : float, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 or ``state.bpg_mm``).
    temp_c : float, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hb_g_dl : float, optional
        Blood hemoglobin concentration in g/dL. Defaults to ``state.hb_g_dl`` for
        non-bicarbonate buffering and ``state.functional_hb_g_dl`` for Haldane
        proton uptake when ``state`` is given; otherwise 15.0 g/dL.
    hct : float, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    haldane_coupled : bool, default=True
        If True, include oxylabile H+ uptake/release from ``SO2`` shifts.

    Returns
    -------
    float or numpy.ndarray
        Solved closed-buffer plasma pH (dimensionless).
    """
    pco2_ref_val = float(
        pco2_ref
        if pco2_ref is not None
        else (state.pco2 if state is not None else STANDARD_PCO2)
    )
    ph_ref_val = float(
        ph_ref
        if ph_ref is not None
        else (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
    )
    po2_ref_val = float(po2_ref)
    bpg_val = float(
        bpg_mm
        if bpg_mm is not None
        else (state.bpg_mm if state is not None else STANDARD_BPG_MM)
    )
    temp_val = float(
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )
    hb_val = float(
        hb_g_dl
        if hb_g_dl is not None
        else (state.hb_g_dl if state is not None else STANDARD_HB_G_DL)
    )
    functional_hb = float(
        hb_g_dl
        if hb_g_dl is not None
        else (state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL)
    )
    hct_val = float(
        hct if hct is not None else (state.hct if state is not None else STANDARD_HCT)
    )

    pco2_arr, pco2_scalar = _as_float_array(pco2)
    po2_arr, po2_scalar = _as_float_array(po2)

    _check_positive(pco2_arr, "pco2", "mmHg")
    _check_non_negative(po2_arr, "po2", "mmHg")

    if not np.isfinite(pco2_ref_val) or pco2_ref_val <= 0.0:
        raise ValueError("pco2_ref must be finite and strictly positive (> 0 mmHg).")
    if not np.isfinite(po2_ref_val) or po2_ref_val < 0.0:
        raise ValueError("po2_ref must be finite and non-negative (>= 0 mmHg).")
    if not np.isfinite(ph_ref_val) or not (5.5 <= ph_ref_val <= 8.5):
        raise ValueError("ph_ref must be finite and lie within [5.5, 8.5].")
    if not np.isfinite(bpg_val) or bpg_val < 0.0:
        raise ValueError("bpg_mm must be finite and non-negative (>= 0 mM).")
    if not np.isfinite(temp_val) or not (0.0 < temp_val < 60.0):
        raise ValueError(
            "temp_c must be finite and lie within (0, 60) degrees Celsius."
        )
    if not np.isfinite(hb_val) or hb_val < 0.0:
        raise ValueError("hb_g_dl must be finite and non-negative (>= 0 g/dL).")
    if not np.isfinite(hct_val) or not (0.0 < hct_val < 1.0):
        raise ValueError("hct must be finite and lie strictly within (0, 1).")

    beta_nb = VAN_SLYKE_BETA_INTERCEPT + VAN_SLYKE_BETA_HB_SLOPE * hb_val
    heme_mm = 4.0 * (functional_hb * 10.0 / HB_MOLAR_MASS_G_MOL) * 1000.0
    hco3_ref_mm = (
        float(
            bicarbonate_dash(
                pco2_ref_val,
                ph=ph_ref_val,
                temp_c=temp_val,
                hct=hct_val,
                as_molar=True,
            )
        )
        * 1000.0
    )
    so2_ref = float(
        so2_dash(
            po2_ref_val,
            ph=ph_ref_val,
            pco2=pco2_ref_val,
            bpg_mm=bpg_val,
            temp_c=temp_val,
        )
    )

    pco2_b, po2_b = np.broadcast_arrays(pco2_arr, po2_arr)
    out = np.empty(pco2_b.shape, dtype=np.float64)

    def _residual(ph: float, pco2_i: float, po2_i: float) -> float:
        hco3_mm = (
            float(
                bicarbonate_dash(
                    pco2_i,
                    ph=ph,
                    temp_c=temp_val,
                    hct=hct_val,
                    as_molar=True,
                )
            )
            * 1000.0
        )
        haldane_term = 0.0
        if haldane_coupled:
            so2_i = float(
                so2_dash(
                    po2_i,
                    ph=ph,
                    pco2=pco2_i,
                    bpg_mm=bpg_val,
                    temp_c=temp_val,
                )
            )
            haldane_term = HALDANE_PROTON_COEFF * heme_mm * (so2_i - so2_ref)
        return (hco3_mm - hco3_ref_mm) + beta_nb * (ph - ph_ref_val) + haldane_term

    for idx in np.ndindex(pco2_b.shape):
        pco2_i = float(pco2_b[idx])
        po2_i = float(po2_b[idx])
        out[idx] = float(brentq(_residual, 5.2, 8.8, args=(pco2_i, po2_i), xtol=1e-12))

    return _unwrap_if_scalar(out, pco2_scalar and po2_scalar)


def haldane_shift(
    pco2: ArrayLike = STANDARD_PCO2,
    po2_low: ArrayLike = STANDARD_VENOUS_PO2,
    po2_high: ArrayLike = STANDARD_ARTERIAL_PO2,
    ph: ArrayLike | None = None,
    bpg_mm: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    hb_g_dl: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    closed_buffer: bool = False,
    as_molar: bool = False,
) -> ScalarOrArray:
    """Calculate the Haldane shift in whole-blood CO2 content at constant PCO2.

    Computes ``C_CO2(pco2, po2_low) - C_CO2(pco2, po2_high)``, which is positive
    when deoxygenated blood (``po2_low < po2_high``) carries more CO2 than
    oxygenated blood at identical PCO2.

    Parameters
    ----------
    pco2 : float or array_like, default=40.0
        Constant CO2 partial pressure in mmHg (must be finite and >= 0; > 0 if
        ``closed_buffer=True``).
    po2_low : float or array_like, default=40.0
        Lower (e.g., venous) O2 partial pressure in mmHg (must be finite and >= 0).
    po2_high : float or array_like, default=100.0
        Higher (e.g., arterial) O2 partial pressure in mmHg (must be finite and >= 0).
    ph : float or array_like, optional
        Reference plasma pH at ``po2_high`` (default 7.4 or ``state.ph_plasma``).
    bpg_mm : float or array_like, optional
        Intracellular 2,3-BPG concentration in mM (default 4.65 or ``state.bpg_mm``).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    hb_g_dl : float or array_like, optional
        Total hemoglobin concentration in g/dL (default 15.0 or ``state.hb_g_dl``).
    hct : float or array_like, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    closed_buffer : bool, default=False
        If False, evaluate isohydric Haldane shift at constant plasma pH
        (carbamino-CO2 difference only). If True, solve closed-buffer blood pH at
        ``po2_low`` via :func:`solve_blood_ph` to capture physiological HCO3-
        formation from deoxy-Hb H+ uptake.
    as_molar : bool, default=False
        If True, return shift in mol CO2 / L blood instead of mL CO2 / dL blood.

    Returns
    -------
    float or numpy.ndarray
        Haldane CO2 content shift in mL CO2 / dL blood (or mol CO2 / L blood).
    """
    ph_val = (
        ph
        if ph is not None
        else (state.ph_plasma if state is not None else STANDARD_PH_PLASMA)
    )
    bpg_val = (
        bpg_mm
        if bpg_mm is not None
        else (state.bpg_mm if state is not None else STANDARD_BPG_MM)
    )
    temp_val = (
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )
    hb_val = (
        hb_g_dl
        if hb_g_dl is not None
        else (state.hb_g_dl if state is not None else STANDARD_HB_G_DL)
    )
    hct_val = (
        hct if hct is not None else (state.hct if state is not None else STANDARD_HCT)
    )

    pco2_arr, pco2_scalar = _as_float_array(pco2)
    po2_lo_arr, po2_lo_scalar = _as_float_array(po2_low)
    po2_hi_arr, po2_hi_scalar = _as_float_array(po2_high)
    ph_arr, ph_scalar = _as_float_array(ph_val)
    bpg_arr, bpg_scalar = _as_float_array(bpg_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    hb_arr, hb_scalar = _as_float_array(hb_val)
    hct_arr, hct_scalar = _as_float_array(hct_val)

    _check_non_negative(pco2_arr, "pco2", "mmHg")
    _check_non_negative(po2_lo_arr, "po2_low", "mmHg")
    _check_non_negative(po2_hi_arr, "po2_high", "mmHg")
    _check_ph(ph_arr)
    _check_non_negative(bpg_arr, "bpg_mm", "mM")
    _check_temp_c(temp_arr)
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")
    _check_open_unit(hct_arr, "hct")

    all_scalar = (
        pco2_scalar
        and po2_lo_scalar
        and po2_hi_scalar
        and ph_scalar
        and bpg_scalar
        and temp_scalar
        and hb_scalar
        and hct_scalar
    )

    if not closed_buffer:
        ph_low: ArrayLike = ph_arr
    else:
        _check_positive(pco2_arr, "pco2", "mmHg")
        if (
            pco2_scalar
            and po2_hi_scalar
            and ph_scalar
            and bpg_scalar
            and temp_scalar
            and hb_scalar
            and hct_scalar
        ):
            ph_low = solve_blood_ph(
                pco2_arr,
                po2_lo_arr,
                pco2_ref=float(pco2_arr.item()),
                po2_ref=float(po2_hi_arr.item()),
                ph_ref=float(ph_arr.item()),
                bpg_mm=float(bpg_arr.item()),
                temp_c=float(temp_arr.item()),
                hb_g_dl=(
                    None
                    if hb_g_dl is None and state is not None
                    else float(hb_arr.item())
                ),
                hct=float(hct_arr.item()),
                state=state,
            )
        else:
            (
                pco2_b,
                po2_lo_b,
                po2_hi_b,
                ph_b,
                bpg_b,
                temp_b,
                hb_b,
                hct_b,
            ) = np.broadcast_arrays(
                pco2_arr,
                po2_lo_arr,
                po2_hi_arr,
                ph_arr,
                bpg_arr,
                temp_arr,
                hb_arr,
                hct_arr,
            )
            ph_low_arr = np.empty(pco2_b.shape, dtype=np.float64)
            for idx in np.ndindex(pco2_b.shape):
                ph_low_arr[idx] = float(
                    solve_blood_ph(
                        float(pco2_b[idx]),
                        float(po2_lo_b[idx]),
                        pco2_ref=float(pco2_b[idx]),
                        po2_ref=float(po2_hi_b[idx]),
                        ph_ref=float(ph_b[idx]),
                        bpg_mm=float(bpg_b[idx]),
                        temp_c=float(temp_b[idx]),
                        hb_g_dl=(
                            None
                            if hb_g_dl is None and state is not None
                            else float(hb_b[idx])
                        ),
                        hct=float(hct_b[idx]),
                        state=state,
                    )
                )
            ph_low = ph_low_arr

    c_low = blood_co2_content_dash(
        pco2_arr,
        po2=po2_lo_arr,
        ph=ph_low,
        bpg_mm=bpg_arr,
        temp_c=temp_arr,
        hb_g_dl=hb_arr,
        hct=hct_arr,
        as_molar=as_molar,
    )
    c_high = blood_co2_content_dash(
        pco2_arr,
        po2=po2_hi_arr,
        ph=ph_arr,
        bpg_mm=bpg_arr,
        temp_c=temp_arr,
        hb_g_dl=hb_arr,
        hct=hct_arr,
        as_molar=as_molar,
    )
    diff = np.asarray(c_low.total_co2, dtype=np.float64) - np.asarray(
        c_high.total_co2, dtype=np.float64
    )
    return _unwrap_if_scalar(diff, all_scalar)
