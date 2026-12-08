"""Skeletal-muscle myoglobin oxygen equilibrium and fiber-type concentration anchors.

Parameterizes skeletal-muscle myoglobin (Mb) O2 saturation, tissue dissolved
O2 solubility, mitochondrial half-saturation PO2 (``Pc``), and fiber-type
specific ``[Mb]`` and maximal respiration ``VO2,max`` (``M0``) from:

- Al-Shammari, H., et al. (2026). *The Journal of Physiology* (PMID ``41347781``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.capillary.resistance import (
    _validate_finite_array,
    _validate_finite_scalar,
)
from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Published Skeletal-Muscle Myoglobin & Tissue Constants (Al-Shammari 2026)
# ---------------------------------------------------------------------------

#: Myoglobin half-saturation oxygen partial pressure p50,Mb in mmHg
#: (Al-Shammari et al., 2026, Table 2)
MYOGLOBIN_P50_MMHG: float = 5.3

#: Skeletal-muscle O2 solubility alpha in mL O2 / (mL tissue * mmHg)
#: (Al-Shammari et al., 2026, Table 2)
TISSUE_O2_SOLUBILITY: float = 3.89e-5

#: Mitochondrial PO2 at half-maximal O2 consumption Pc in mmHg
#: (Al-Shammari et al., 2026, Table 2)
MITO_PO2_HALF_DEMAND_MMHG: float = 0.5

#: Molar volume of O2 at STPD in mL O2 / mmol O2
O2_MOLAR_VOLUME_ML_PER_MMOL: float = 22.414

#: Molecular weight of human hemoglobin monomer (per heme) in g / mol
HB_MONOMER_MW_G_MOL: float = 16115.0


@dataclass(frozen=True)
class FiberTypePreset:
    """Immutable skeletal-muscle fiber-type biophysical parameter bundle.

    Attributes
    ----------
    name : str
        Short preset identifier (``"type_i"``, ``"type_iia"``, ``"type_iibx"``,
        or ``"mixed_vl"``).
    label : str
        Human-readable fiber-type label.
    mb_conc_ml_o2_per_ml : float
        Myoglobin O2-binding capacity in ``mL O2 / mL tissue``.
    mb_conc_um : float
        Intracellular myoglobin concentration in ``µM`` (``µmol/L``).
    vo2_max_ml_o2_per_ml_s : float
        Basal/reference fiber O2 consumption rate ``M0`` in ``mL O2 / (mL * s)``.
    p50_mb_mmhg : float
        Myoglobin P50 in ``mmHg``.
    citation : str
        Literature source string.
    """

    name: str
    label: str
    mb_conc_ml_o2_per_ml: float
    mb_conc_um: float
    vo2_max_ml_o2_per_ml_s: float
    p50_mb_mmhg: float
    citation: str


def _make_fiber_preset(
    name: str,
    label: str,
    mb_conc_ml_o2_per_ml: float,
    vo2_max_ml_o2_per_ml_s: float,
    citation: str,
) -> FiberTypePreset:
    mb_um = (mb_conc_ml_o2_per_ml / O2_MOLAR_VOLUME_ML_PER_MMOL) * 1.0e6
    return FiberTypePreset(
        name=name,
        label=label,
        mb_conc_ml_o2_per_ml=mb_conc_ml_o2_per_ml,
        mb_conc_um=mb_um,
        vo2_max_ml_o2_per_ml_s=vo2_max_ml_o2_per_ml_s,
        p50_mb_mmhg=MYOGLOBIN_P50_MMHG,
        citation=citation,
    )


#: Fiber-type presets anchored to Al-Shammari et al. (2026, Table 2, PMID 41347781)
FIBER_TYPE_PRESETS: dict[str, FiberTypePreset] = {
    "type_i": _make_fiber_preset(
        name="type_i",
        label="Type I (Slow Oxidative)",
        mb_conc_ml_o2_per_ml=0.0102,
        vo2_max_ml_o2_per_ml_s=1.57e-4,
        citation="Al-Shammari et al. (2026), J Physiol (PMID 41347781)",
    ),
    "type_iia": _make_fiber_preset(
        name="type_iia",
        label="Type IIa (Fast Oxidative-Glycolytic)",
        mb_conc_ml_o2_per_ml=0.00498,
        vo2_max_ml_o2_per_ml_s=1.382e-4,
        citation="Al-Shammari et al. (2026), J Physiol (PMID 41347781)",
    ),
    "type_iibx": _make_fiber_preset(
        name="type_iibx",
        label="Type IIb/x (Fast Glycolytic)",
        mb_conc_ml_o2_per_ml=0.00155,
        vo2_max_ml_o2_per_ml_s=7.85e-5,
        citation="Al-Shammari et al. (2026), J Physiol (PMID 41347781)",
    ),
    "mixed_vl": _make_fiber_preset(
        name="mixed_vl",
        label="Mixed Vastus Lateralis (50% I / 35% IIa / 15% IIb/x)",
        mb_conc_ml_o2_per_ml=0.50 * 0.0102 + 0.35 * 0.00498 + 0.15 * 0.00155,
        vo2_max_ml_o2_per_ml_s=0.50 * 1.57e-4 + 0.35 * 1.382e-4 + 0.15 * 7.85e-5,
        citation=(
            "Volume-weighted human VL mixture from Al-Shammari et al. (2026) "
            "fiber parameters (PMID 41347781)"
        ),
    ),
}

#: Default skeletal-muscle myoglobin concentration in uM (mixed VL preset)
STANDARD_MB_CONC_UM: float = FIBER_TYPE_PRESETS["mixed_vl"].mb_conc_um


def so2_myoglobin(
    po2: ArrayLike,
    *,
    p50_mb: ArrayLike = MYOGLOBIN_P50_MMHG,
    as_percent: bool = False,
) -> ScalarOrArray:
    """Calculate monomeric myoglobin oxygen saturation from tissue PO2.

    Computes the non-cooperative hyperbolic equilibrium:

    .. math::

        S_{\\text{O}_2,\\text{Mb}}(P_{\\text{O}_2}) =
        \\frac{P_{\\text{O}_2}}{P_{\\text{O}_2} + P_{50,\\text{Mb}}}

    Parameters
    ----------
    po2 : float or array_like
        Intracellular tissue oxygen partial pressure in ``mmHg`` (must be >= 0).
    p50_mb : float or array_like, default=5.3
        Myoglobin half-saturation PO2 in ``mmHg`` (must be > 0).
    as_percent : bool, default=False
        If True, return saturation in ``%`` (0–100) rather than fraction [0, 1].

    Returns
    -------
    float or numpy.ndarray
        Myoglobin oxygen saturation (fraction [0, 1], or ``%`` if ``as_percent=True``).
    """
    p_arr, p_scalar = _as_float_array(po2)
    p50_arr, p50_scalar = _as_float_array(p50_mb)
    _validate_finite_array("po2", p_arr, min_val=0.0)
    _validate_finite_array("p50_mb", p50_arr, min_val=0.0, strict_min=True)

    so2 = np.asarray(p_arr / (p_arr + p50_arr), dtype=np.float64)
    if as_percent:
        so2 = so2 * 100.0
    return _unwrap_if_scalar(so2, p_scalar and p50_scalar)


def po2_myoglobin(
    so2: ArrayLike,
    *,
    p50_mb: ArrayLike = MYOGLOBIN_P50_MMHG,
    is_percent: bool = False,
) -> ScalarOrArray:
    """Invert myoglobin O2 saturation to intracellular tissue PO2 in mmHg.

    Computes :math:`P_{\\text{O}_2} = P_{50,\\text{Mb}} S_{\\text{O}_2,\\text{Mb}} /
    (1 - S_{\\text{O}_2,\\text{Mb}})`.

    Parameters
    ----------
    so2 : float or array_like
        Myoglobin oxygen saturation in ``[0, 1)`` (or ``[0, 100)`` when
        ``is_percent=True``).
    p50_mb : float or array_like, default=5.3
        Myoglobin half-saturation PO2 in ``mmHg`` (must be > 0).
    is_percent : bool, default=False
        If True, interpret ``so2`` as percentage in ``[0, 100)``.

    Returns
    -------
    float or numpy.ndarray
        Tissue oxygen partial pressure in ``mmHg``.
    """
    s_arr, s_scalar = _as_float_array(so2)
    p50_arr, p50_scalar = _as_float_array(p50_mb)
    _validate_finite_array("so2", s_arr)
    _validate_finite_array("p50_mb", p50_arr, min_val=0.0, strict_min=True)

    s_frac = s_arr / 100.0 if is_percent else s_arr
    if np.any((s_frac < 0.0) | (s_frac >= 1.0)):
        raise ValueError(
            "Myoglobin saturation must satisfy 0 <= so2 < 1 "
            "(or [0, 100) if is_percent=True)."
        )

    po2 = np.asarray(p50_arr * (s_frac / (1.0 - s_frac)), dtype=np.float64)
    return _unwrap_if_scalar(po2, s_scalar and p50_scalar)


def myoglobin_oxygen_content(
    po2: ArrayLike,
    *,
    mb_conc_um: float = STANDARD_MB_CONC_UM,
    p50_mb: float = MYOGLOBIN_P50_MMHG,
) -> ScalarOrArray:
    """Calculate O2 bound to skeletal-muscle myoglobin in ``mL O2 / mL tissue``.

    Parameters
    ----------
    po2 : float or array_like
        Intracellular tissue PO2 in ``mmHg`` (must be >= 0).
    mb_conc_um : float, default=315.67
        Myoglobin concentration in ``µM`` (must be >= 0).
    p50_mb : float, default=5.3
        Myoglobin P50 in ``mmHg`` (must be > 0).

    Returns
    -------
    float or numpy.ndarray
        Myoglobin-bound oxygen concentration in ``mL O2 / mL tissue``.
    """
    conc = _validate_finite_scalar("mb_conc_um", mb_conc_um, min_val=0.0)
    mb_ml_per_ml = conc * O2_MOLAR_VOLUME_ML_PER_MMOL * 1.0e-6
    so2 = so2_myoglobin(po2, p50_mb=p50_mb, as_percent=False)
    if isinstance(so2, float):
        return float(mb_ml_per_ml * so2)
    return np.asarray(mb_ml_per_ml * so2, dtype=np.float64)


__all__ = [
    "MYOGLOBIN_P50_MMHG",
    "TISSUE_O2_SOLUBILITY",
    "MITO_PO2_HALF_DEMAND_MMHG",
    "O2_MOLAR_VOLUME_ML_PER_MMOL",
    "HB_MONOMER_MW_G_MOL",
    "STANDARD_MB_CONC_UM",
    "FiberTypePreset",
    "FIBER_TYPE_PRESETS",
    "so2_myoglobin",
    "po2_myoglobin",
    "myoglobin_oxygen_content",
]
