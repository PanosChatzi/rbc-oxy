"""Blood oxygen content, capacity, delivery, and extraction equations.

Implements standard clinical blood oxygen content equations alongside 1-to-1
ports of Dunn et al. (2016) and Dash et al. (2016) from the companion R package
``rbcOxy`` (``R/oxygen_transport.R``).
"""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    HUFNER_CONSTANT_THEORETICAL,
    O2_SOLUBILITY_PLASMA,
    STANDARD_HB_G_DL,
    STANDARD_HCT,
    STANDARD_TEMP_C,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import (
    _as_float_array,
    _unwrap_if_scalar,
    o2_solubility_dash,
)

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Transport & Conversion Constants (Dash et al., 2016; Dunn, 2016)
# ---------------------------------------------------------------------------

#: Molecular mass of human hemoglobin tetramer (g/mol)
HB_MOLAR_MASS_G_MOL: float = 64458.0

#: Molar volume of O2 used in Dash et al. (2016) Table 1 (L O2 / mol)
O2_MOLAR_VOLUME_L_MOL: float = 22.256

#: Conversion factor from kPa to mmHg (mmHg / kPa)
MMHG_PER_KPA: float = 7.50062

#: Dissolved O2 solubility in plasma used in Dunn (2016) (mL O2 / dL blood / kPa)
DUNN_O2_SOLUBILITY_KPA: float = 0.0225

#: Standard fractional water space of plasma (dimensionless)
STANDARD_WATER_PLASMA: float = 0.94

#: Standard fractional water space of erythrocytes (dimensionless)
STANDARD_WATER_RBC: float = 0.65


def _resolve_hb(
    hb_g_dl: ArrayLike | None,
    state: PhysiologicalState | None,
) -> ArrayLike:
    """Resolve Hb concentration (g/dL), defaulting to functional Hb from state."""
    if hb_g_dl is not None:
        return hb_g_dl
    if state is not None:
        return state.functional_hb_g_dl
    return STANDARD_HB_G_DL


def _check_non_negative(arr: NDArray[np.float64], name: str, unit: str) -> None:
    """Validate that all array elements are finite and >= 0."""
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative (>= 0 {unit}).")


def _check_positive(arr: NDArray[np.float64], name: str, unit: str) -> None:
    """Validate that all array elements are finite and > 0."""
    suffix = f" {unit}" if unit else ""
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(
            f"{name} must be finite and strictly positive (> 0{suffix})."
        )


def _prepare_so2_array(
    so2: ArrayLike,
    *,
    is_percent: bool,
) -> tuple[NDArray[np.float64], bool]:
    """Validate oxygen saturation in [0, 1] (or [0, 100]) and return fraction."""
    so2_arr, is_scalar = _as_float_array(so2)
    if is_percent:
        so2_arr = so2_arr / 100.0
    if not np.all(np.isfinite(so2_arr)) or np.any((so2_arr < 0.0) | (so2_arr > 1.0)):
        scale = "[0, 100]" if is_percent else "[0, 1]"
        raise ValueError(f"so2 must be finite and lie within {scale}.")
    return so2_arr, is_scalar


def dissolved_oxygen(
    po2: ArrayLike,
    solubility: ArrayLike = O2_SOLUBILITY_PLASMA,
) -> ScalarOrArray:
    """Calculate physically dissolved O2 in blood (mL O2 / dL blood).

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be finite and >= 0).
    solubility : float or array_like, default=0.0031
        Bunsen O2 solubility coefficient in mL O2 / dL blood / mmHg
        (must be finite and > 0).

    Returns
    -------
    float or numpy.ndarray
        Dissolved oxygen content in mL O2 / dL blood.
    """
    po2_arr, po2_scalar = _as_float_array(po2)
    sol_arr, sol_scalar = _as_float_array(solubility)

    _check_non_negative(po2_arr, "po2", "mmHg")
    _check_positive(sol_arr, "solubility", "")

    result = np.asarray(sol_arr * po2_arr, dtype=np.float64)
    return _unwrap_if_scalar(result, po2_scalar and sol_scalar)


def bound_oxygen(
    so2: ArrayLike,
    hb_g_dl: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    hufner: ArrayLike = HUFNER_CONSTANT,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Calculate hemoglobin-bound O2 content in blood (mL O2 / dL blood).

    Parameters
    ----------
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100] if ``is_percent=True``).
    hb_g_dl : float or array_like, optional
        Functional hemoglobin concentration in g/dL. When ``None`` and ``state`` is
        provided, defaults to ``state.functional_hb_g_dl``
        (``state.hb_g_dl * (1 - f_cohb - f_methb)``); otherwise defaults to 15.0 g/dL.
        Passing ``hb_g_dl`` explicitly uses its value directly without dyshemoglobin
        scaling.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle supplying default
        ``functional_hb_g_dl``.
    hufner : float or array_like, default=1.34
        Hufner's O2-binding constant in mL O2 / g Hb (must be finite and > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Hemoglobin-bound oxygen content in mL O2 / dL blood.
    """
    hb_val = _resolve_hb(hb_g_dl, state)

    so2_arr, so2_scalar = _prepare_so2_array(so2, is_percent=is_percent)
    hb_arr, hb_scalar = _as_float_array(hb_val)
    huf_arr, huf_scalar = _as_float_array(hufner)

    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")
    _check_positive(huf_arr, "hufner", "mL O2 / g Hb")

    result = np.asarray(hb_arr * huf_arr * so2_arr, dtype=np.float64)
    return _unwrap_if_scalar(result, so2_scalar and hb_scalar and huf_scalar)


def blood_oxygen_content(
    po2: ArrayLike,
    so2: ArrayLike,
    hb_g_dl: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    hufner: ArrayLike = HUFNER_CONSTANT,
    solubility: ArrayLike = O2_SOLUBILITY_PLASMA,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Calculate total blood O2 content (mL O2 / dL blood).

    Computes :math:`C_{\\text{O}_2} = (\\text{Hb} \\cdot \\gamma \\cdot S_{\\text{O}_2})
    + (\\alpha_{\\text{O}_2} \\cdot P_{\\text{O}_2})`.

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be finite and >= 0).
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100] if ``is_percent=True``).
    hb_g_dl : float or array_like, optional
        Functional hemoglobin concentration in g/dL. When ``None`` and ``state`` is
        provided, defaults to ``state.functional_hb_g_dl``
        (``state.hb_g_dl * (1 - f_cohb - f_methb)``); otherwise defaults to 15.0 g/dL.
        Passing ``hb_g_dl`` explicitly uses its value directly without dyshemoglobin
        scaling.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle supplying default
        ``functional_hb_g_dl``.
    hufner : float or array_like, default=1.34
        Hufner's constant in mL O2 / g Hb (must be finite and > 0).
    solubility : float or array_like, default=0.0031
        Bunsen O2 solubility in mL O2 / dL blood / mmHg (must be finite and > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Total blood oxygen content in mL O2 / dL blood.
    """
    hb_val = _resolve_hb(hb_g_dl, state)

    po2_arr, po2_scalar = _as_float_array(po2)
    so2_arr, so2_scalar = _prepare_so2_array(so2, is_percent=is_percent)
    hb_arr, hb_scalar = _as_float_array(hb_val)
    huf_arr, huf_scalar = _as_float_array(hufner)
    sol_arr, sol_scalar = _as_float_array(solubility)

    _check_non_negative(po2_arr, "po2", "mmHg")
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")
    _check_positive(huf_arr, "hufner", "mL O2 / g Hb")
    _check_positive(sol_arr, "solubility", "")

    total = (hb_arr * huf_arr * so2_arr) + (sol_arr * po2_arr)
    all_scalar = (
        po2_scalar and so2_scalar and hb_scalar and huf_scalar and sol_scalar
    )
    return _unwrap_if_scalar(np.asarray(total, dtype=np.float64), all_scalar)


def blood_oxygen_content_dunn(
    po2: ArrayLike,
    so2: ArrayLike,
    hb_g_dl: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    hufner: ArrayLike = HUFNER_CONSTANT_THEORETICAL,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Calculate total blood O2 content using Dunn (2016) (mL O2 / dL blood).

    Matches R ``rbcOxy::compute_oxygen_capacity()`` 1-to-1:

    .. math::

        C_{\\text{O}_2} = (\\gamma \\cdot \\text{Hb} \\cdot S_{\\text{O}_2})
        + 0.0225 \\cdot \\frac{P_{\\text{O}_2}}{7.50062}

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be finite and >= 0).
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100] if ``is_percent=True``).
    hb_g_dl : float or array_like, optional
        Functional hemoglobin concentration in g/dL. When ``None`` and ``state`` is
        provided, defaults to ``state.functional_hb_g_dl``
        (``state.hb_g_dl * (1 - f_cohb - f_methb)``); otherwise defaults to 15.0 g/dL.
        Passing ``hb_g_dl`` explicitly uses its value directly without dyshemoglobin
        scaling.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle supplying default
        ``functional_hb_g_dl``.
    hufner : float or array_like, default=1.39
        Hemoglobin O2-binding capacity in mL O2 / g Hb (must be finite and > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Total blood oxygen content in mL O2 / dL blood.
    """
    hb_val = _resolve_hb(hb_g_dl, state)

    po2_arr, po2_scalar = _as_float_array(po2)
    so2_arr, so2_scalar = _prepare_so2_array(so2, is_percent=is_percent)
    hb_arr, hb_scalar = _as_float_array(hb_val)
    huf_arr, huf_scalar = _as_float_array(hufner)

    _check_non_negative(po2_arr, "po2", "mmHg")
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")
    _check_positive(huf_arr, "hufner", "mL O2 / g Hb")

    total = (huf_arr * hb_arr * so2_arr) + (
        DUNN_O2_SOLUBILITY_KPA * (po2_arr / MMHG_PER_KPA)
    )
    all_scalar = po2_scalar and so2_scalar and hb_scalar and huf_scalar
    return _unwrap_if_scalar(np.asarray(total, dtype=np.float64), all_scalar)


def blood_oxygen_content_dash(
    po2: ArrayLike,
    so2: ArrayLike,
    hb_g_dl: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    temp_c: ArrayLike | None = None,
    *,
    state: PhysiologicalState | None = None,
    water_plasma: ArrayLike = STANDARD_WATER_PLASMA,
    water_rbc: ArrayLike = STANDARD_WATER_RBC,
    is_percent: bool = False,
    as_molar: bool = False,
) -> ScalarOrArray:
    """Calculate total blood O2 content via Dash et al. (2016) Table 1.

    Matches R ``rbcOxy::compute_oxygen_dash()`` 1-to-1 while accepting
    ``hb_g_dl`` in ``g/dL`` (converted internally to ``g/L`` via ``hb_g_dl * 10``).

    Parameters
    ----------
    po2 : float or array_like
        Partial pressure of oxygen in mmHg (must be finite and >= 0).
    so2 : float or array_like
        Hemoglobin oxygen saturation in [0, 1] (or [0, 100] if ``is_percent=True``).
    hb_g_dl : float or array_like, optional
        Functional hemoglobin concentration in g/dL. When ``None`` and ``state`` is
        provided, defaults to ``state.functional_hb_g_dl``
        (``state.hb_g_dl * (1 - f_cohb - f_methb)``); otherwise defaults to 15.0 g/dL.
        Passing ``hb_g_dl`` explicitly uses its value directly without dyshemoglobin
        scaling.
    hct : float or array_like, optional
        Blood hematocrit fraction in (0, 1) (default 0.45 or ``state.hct``).
    temp_c : float or array_like, optional
        Blood temperature in degrees Celsius (default 37.0 or ``state.temp_c``).
    state : PhysiologicalState, optional
        Optional physiological parameter bundle; explicit kwargs override fields.
    water_plasma : float or array_like, default=0.94
        Fractional water space of plasma in (0, 1].
    water_rbc : float or array_like, default=0.65
        Fractional water space of erythrocytes in (0, 1].
    is_percent : bool, default=False
        If True, interpret ``so2`` on a 0–100% scale instead of 0–1 fraction.
    as_molar : bool, default=False
        If True, return concentration in mol O2 / L blood instead of mL O2 / dL blood.

    Returns
    -------
    float or numpy.ndarray
        Total blood oxygen content in mL O2 / dL blood (or mol O2 / L if ``as_molar``).
    """
    hb_val = _resolve_hb(hb_g_dl, state)
    hct_val: ArrayLike = (
        hct
        if hct is not None
        else (state.hct if state is not None else STANDARD_HCT)
    )
    temp_val: ArrayLike = (
        temp_c
        if temp_c is not None
        else (state.temp_c if state is not None else STANDARD_TEMP_C)
    )

    po2_arr, po2_scalar = _as_float_array(po2)
    so2_arr, so2_scalar = _prepare_so2_array(so2, is_percent=is_percent)
    hb_arr, hb_scalar = _as_float_array(hb_val)
    hct_arr, hct_scalar = _as_float_array(hct_val)
    temp_arr, temp_scalar = _as_float_array(temp_val)
    w_pl_arr, w_pl_scalar = _as_float_array(water_plasma)
    w_rbc_arr, w_rbc_scalar = _as_float_array(water_rbc)

    _check_non_negative(po2_arr, "po2", "mmHg")
    _check_non_negative(hb_arr, "hb_g_dl", "g/dL")
    if not np.all(np.isfinite(hct_arr)) or np.any((hct_arr <= 0.0) | (hct_arr >= 1.0)):
        raise ValueError("hct must be finite and lie strictly within (0, 1).")
    if not np.all(np.isfinite(temp_arr)):
        raise ValueError("temp_c must be finite.")
    if not np.all(np.isfinite(w_pl_arr)):
        raise ValueError("water_plasma must be finite.")
    if not np.all(np.isfinite(w_rbc_arr)) or np.any(
        (w_rbc_arr <= 0.0) | (w_rbc_arr > 1.0)
    ):
        raise ValueError("water_rbc must be finite and lie within (0, 1].")

    # o2_solubility_dash validates temp_c in (0, 60) and water_plasma in (0, 1]
    ao2 = np.asarray(o2_solubility_dash(temp_arr, w_pl_arr), dtype=np.float64)

    blood_w = (1.0 - hct_arr) * w_pl_arr + hct_arr * w_rbc_arr
    blood_hb_g_l = hb_arr * 10.0
    hb_mol_l = blood_hb_g_l / HB_MOLAR_MASS_G_MOL
    erythro_hb = hb_mol_l / hct_arr

    total_o2_mol_l = (
        blood_w * ao2 * po2_arr + 4.0 * hct_arr * erythro_hb * so2_arr
    )
    out = (
        total_o2_mol_l
        if as_molar
        else total_o2_mol_l * O2_MOLAR_VOLUME_L_MOL * 100.0
    )

    all_scalar = (
        po2_scalar
        and so2_scalar
        and hb_scalar
        and hct_scalar
        and temp_scalar
        and w_pl_scalar
        and w_rbc_scalar
    )
    return _unwrap_if_scalar(np.asarray(out, dtype=np.float64), all_scalar)


def arteriovenous_difference(
    cao2: ArrayLike,
    cvo2: ArrayLike,
) -> ScalarOrArray:
    """Calculate arteriovenous oxygen content difference (mL O2 / dL blood).

    Parameters
    ----------
    cao2 : float or array_like
        Arterial oxygen content in mL O2 / dL blood (must be finite and >= 0).
    cvo2 : float or array_like
        Venous oxygen content in mL O2 / dL blood (must be finite and >= 0).

    Returns
    -------
    float or numpy.ndarray
        Arteriovenous O2 difference ``cao2 - cvo2`` in mL O2 / dL blood.
    """
    ca_arr, ca_scalar = _as_float_array(cao2)
    cv_arr, cv_scalar = _as_float_array(cvo2)

    _check_non_negative(ca_arr, "cao2", "mL O2 / dL")
    _check_non_negative(cv_arr, "cvo2", "mL O2 / dL")

    diff = np.asarray(ca_arr - cv_arr, dtype=np.float64)
    return _unwrap_if_scalar(diff, ca_scalar and cv_scalar)


def oxygen_delivery(
    cardiac_output_l_min: ArrayLike,
    cao2_ml_dl: ArrayLike,
) -> ScalarOrArray:
    """Calculate systemic oxygen delivery DO2 in mL O2 / min.

    Computes ``cardiac_output_l_min * cao2_ml_dl * 10.0`` (converting
    ``L/min * mL/dL`` to ``mL O2 / min`` via ``10 dL/L``). Matches R
    ``rbcOxy::compute_oxygen_delivery(co, total.oxygen)`` 1-to-1 in
    ``mL O2 / min``, which also multiplies by ``10`` dL/L.

    Parameters
    ----------
    cardiac_output_l_min : float or array_like
        Cardiac output in L / min (must be finite and >= 0).
    cao2_ml_dl : float or array_like
        Arterial blood oxygen content in mL O2 / dL blood (must be finite and >= 0).

    Returns
    -------
    float or numpy.ndarray
        Systemic oxygen delivery in mL O2 / min.
    """
    co_arr, co_scalar = _as_float_array(cardiac_output_l_min)
    ca_arr, ca_scalar = _as_float_array(cao2_ml_dl)

    _check_non_negative(co_arr, "cardiac_output_l_min", "L/min")
    _check_non_negative(ca_arr, "cao2_ml_dl", "mL O2 / dL")

    do2 = np.asarray(co_arr * ca_arr * 10.0, dtype=np.float64)
    return _unwrap_if_scalar(do2, co_scalar and ca_scalar)


def oxygen_extraction_ratio(
    cao2: ArrayLike,
    cvo2: ArrayLike,
    *,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate systemic or tissue oxygen extraction ratio (OER).

    Computes :math:`\\text{OER} = (C_a\\text{O}_2 - C_v\\text{O}_2) / C_a\\text{O}_2`.

    Parameters
    ----------
    cao2 : float or array_like
        Arterial oxygen content in mL O2 / dL blood (must be finite and > 0).
    cvo2 : float or array_like
        Venous oxygen content in mL O2 / dL blood
        (must be finite and satisfy 0 <= cvo2 <= cao2).
    as_percent : bool, default=False
        If True, return OER on a 0–100% scale instead of 0–1 fraction.

    Returns
    -------
    float or numpy.ndarray
        Oxygen extraction ratio in [0, 1] (or [0, 100] if ``as_percent=True``).
    """
    ca_arr, ca_scalar = _as_float_array(cao2)
    cv_arr, cv_scalar = _as_float_array(cvo2)

    _check_positive(ca_arr, "cao2", "mL O2 / dL")
    _check_non_negative(cv_arr, "cvo2", "mL O2 / dL")
    if np.any(cv_arr > ca_arr):
        raise ValueError("cvo2 must not exceed cao2 for oxygen extraction ratio.")

    oer = (ca_arr - cv_arr) / ca_arr
    if as_percent:
        oer = oer * 100.0

    return _unwrap_if_scalar(np.asarray(oer, dtype=np.float64), ca_scalar and cv_scalar)
