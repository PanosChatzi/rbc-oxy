"""Microvascular O2 offloading resistance and hematocrit-dependent MTC scaling.

Implements biophysical scaling helpers mapping erythrocyte membrane O2
permeability, single-cell offloading time constants (``tau_offload`` /
``FlowScore``), and capillary hematocrit into an effective microvascular O2
diffusing conductance via a series-resistance partition:

- **Membrane O2 permeability & channel-mediated efflux**:
  Zhao et al. (2025, bioRxiv ``10.1101/2025.03.05.639948``) and
  Occhipinti et al. (2025, bioRxiv ``10.1101/2025.03.05.639964``).
- **Single-cell FlowScore & ``tau_o2_offload`` kinetics**:
  Rabcuka et al. (2025, *eBioMedicine*, PMID ``39674089``) and
  Rabcuka et al. (2025, *Transfusion*, PMID ``41122829``).
- **Hematocrit-dependent capillary mass-transfer coefficient (MTC)**:
  Stievano et al. (2026, bioRxiv ``10.64898/2026.11.19.767880``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar

ScalarOrArray = Union[float, NDArray[np.float64]]

# ---------------------------------------------------------------------------
# Published Reference Constants
# ---------------------------------------------------------------------------

#: Baseline RBC plasma-membrane O2 permeability SC-PM,O2 in cm/s
#: (WT/Ctrl; Occhipinti et al., 2025)
STANDARD_MEMBRANE_PERMEABILITY_CM_S: float = 0.1546

#: Theoretical water-equivalent plasma-membrane O2 permeability upper bound in cm/s
#: (Occhipinti et al., 2025)
WATER_EQUIVALENT_PERMEABILITY_CM_S: float = 22.63

#: Fraction of single-RBC offloading resistance attributable to plasma membrane at
#: WT/Ctrl permeability (1 - 4.0358 / 5.9953 = 0.3268; Occhipinti et al., 2025)
STANDARD_MEMBRANE_RESISTANCE_SHARE: float = 0.33

#: Freshly drawn single-cell O2 offloading time constant tau_o2_offload / FlowScore in s
#: (Rabcuka et al., 2025, eBioMedicine)
STANDARD_TAU_OFFLOAD_S: float = 1.0

#: 95th-percentile reference blood FlowScore attrition threshold in s
#: (Rabcuka et al., 2025, eBioMedicine)
FLOWSCORE_ATTRITION_THRESHOLD_S: float = 1.331

#: Constant RBC-plasma O2 mass transfer coefficient KC in m^3 O2/(s*mmHg*m^2)
#: evaluated at mean capillary tube hematocrit Ht = 0.31 (Stievano et al., 2026)
STIEVANO_MTC_REF: float = 2.67e-8

#: Zero-hematocrit regularization limit K(0) in m^3 O2/(s*mmHg*m^2)
#: (Stievano et al., 2026)
STIEVANO_MTC_ZERO_HCT: float = 6.5e-10

#: Mean cortical capillary tube hematocrit Ht (dimensionless fraction; Stievano 2026)
STIEVANO_HT_REF: float = 0.31

#: Network-average discharge hematocrit Hd (dimensionless fraction; Stievano 2026)
STIEVANO_HD_REF: float = 0.37

#: Half-saturation hematocrit parameter for smooth MTC scaling across Hd = 0.09..0.96
STIEVANO_HCT_HALF: float = 0.25

#: Default intracapillary (RBC + plasma) share f_RBC of total microvascular O2
#: transfer resistance in the series-resistance partition (dimensionless in [0, 1])
STANDARD_RBC_RESISTANCE_FRACTION: float = 0.5


def _validate_finite_scalar(
    name: str,
    value: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate that ``value`` is a finite non-boolean float within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_val is not None:
        if strict_min and val <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {val}.")
        if not strict_min and val < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}.")
    return val


def _validate_finite_array(
    name: str,
    arr: NDArray[np.float64],
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> None:
    """Validate that every element of ``arr`` is finite and within bounds."""
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN or +/-inf).")
    if min_val is not None:
        if strict_min and np.any(arr <= min_val):
            raise ValueError(f"{name} must be strictly > {min_val}.")
        if not strict_min and np.any(arr < min_val):
            raise ValueError(f"{name} must be >= {min_val}.")
    if max_val is not None and np.any(arr > max_val):
        raise ValueError(f"{name} must be <= {max_val}.")


@dataclass(frozen=True)
class OffloadingResistanceParams:
    """Immutable parameter bundle for intracapillary O2 offloading resistance.

    Models total microvascular O2 transfer resistance as two resistances in series:
    an intracapillary RBC/plasma compartment (fraction ``rbc_resistance_fraction``)
    modulated by erythrocyte membrane O2 permeability, single-cell ``tau_offload_s``
    (or ``FlowScore``), and capillary hematocrit, plus a fixed extracapillary
    interstitial/tissue resistance (``1 - rbc_resistance_fraction``).

    Attributes
    ----------
    membrane_permeability_cm_s : float, default=0.1546
        RBC plasma-membrane O2 permeability ``SC-PM,O2`` in ``cm/s`` (must be > 0).
    tau_offload_s : float or None, default=None
        Single-cell O2 offloading time constant (or ``FlowScore``) in ``s``
        (must be > 0 when provided; ``None`` uses baseline ``reference_tau_s``).
    hct : float or None, default=None
        Capillary tube or discharge hematocrit as a fraction in ``[0, 1]``
        (``None`` disables Hct-dependent MTC scaling).
    hct_ref : float, default=0.31
        Reference capillary hematocrit in ``(0, 1]`` where ``hct_mtc_scaling_factor``
        equals ``1.0`` (Stievano et al., 2026).
    rbc_resistance_fraction : float, default=0.5
        Dimensionless intracapillary share ``f_RBC`` in ``[0, 1]`` of total
        microvascular resistance (``1.0`` recovers pure multiplicative scaling;
        ``0.0`` leaves conductance invariant).
    membrane_share : float, default=0.33
        Dimensionless fraction in ``[0, 1]`` of single-RBC offloading resistance
        attributable to the plasma membrane at ``reference_permeability_cm_s``.
    reference_permeability_cm_s : float, default=0.1546
        Baseline membrane O2 permeability in ``cm/s`` (must be > 0).
    reference_tau_s : float, default=1.0
        Baseline single-cell offloading time constant in ``s`` (must be > 0).
    """

    membrane_permeability_cm_s: float = STANDARD_MEMBRANE_PERMEABILITY_CM_S
    tau_offload_s: float | None = None
    hct: float | None = None
    hct_ref: float = STIEVANO_HT_REF
    rbc_resistance_fraction: float = STANDARD_RBC_RESISTANCE_FRACTION
    membrane_share: float = STANDARD_MEMBRANE_RESISTANCE_SHARE
    reference_permeability_cm_s: float = STANDARD_MEMBRANE_PERMEABILITY_CM_S
    reference_tau_s: float = STANDARD_TAU_OFFLOAD_S

    def __post_init__(self) -> None:
        _validate_finite_scalar(
            "membrane_permeability_cm_s",
            self.membrane_permeability_cm_s,
            min_val=0.0,
            strict_min=True,
        )
        if self.tau_offload_s is not None:
            _validate_finite_scalar(
                "tau_offload_s", self.tau_offload_s, min_val=0.0, strict_min=True
            )
        if self.hct is not None:
            _validate_finite_scalar("hct", self.hct, min_val=0.0, max_val=1.0)
        _validate_finite_scalar(
            "hct_ref", self.hct_ref, min_val=0.0, max_val=1.0, strict_min=True
        )
        _validate_finite_scalar(
            "rbc_resistance_fraction",
            self.rbc_resistance_fraction,
            min_val=0.0,
            max_val=1.0,
        )
        _validate_finite_scalar(
            "membrane_share", self.membrane_share, min_val=0.0, max_val=1.0
        )
        _validate_finite_scalar(
            "reference_permeability_cm_s",
            self.reference_permeability_cm_s,
            min_val=0.0,
            strict_min=True,
        )
        _validate_finite_scalar(
            "reference_tau_s", self.reference_tau_s, min_val=0.0, strict_min=True
        )


def membrane_offloading_resistance(
    membrane_permeability_cm_s: ArrayLike = STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    *,
    reference_permeability_cm_s: float = STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    membrane_share: float = STANDARD_MEMBRANE_RESISTANCE_SHARE,
) -> ScalarOrArray:
    """Compute dimensionless RBC offloading resistance from membrane O2 permeability.

    Uses the series resistance decomposition from Occhipinti et al. (2025):

    .. math::

        R_{\\text{mem}} = (1 - f_{\\text{mem}}) +
        f_{\\text{mem}} \\cdot \\frac{P_{M,\\text{ref}}}{P_M}

    At ``membrane_permeability_cm_s == reference_permeability_cm_s``, returns
    ``1.0``. The reciprocal ``1 / R_mem`` reproduces Occhipinti et al. (2025)
    shape-corrected ``k_HbO2`` ratios across AQP1/RhAG knockouts and pCMBS/DIDS
    blockade as well as the water-equivalent membrane upper limit.

    Parameters
    ----------
    membrane_permeability_cm_s : float or array_like, default=0.1546
        RBC plasma-membrane O2 permeability ``SC-PM,O2`` in ``cm/s`` (must be > 0).
    reference_permeability_cm_s : float, default=0.1546
        Baseline permeability in ``cm/s`` (must be > 0).
    membrane_share : float, default=0.33
        Dimensionless fraction of total single-RBC resistance residing in the
        plasma membrane at baseline, in ``[0, 1]``.

    Returns
    -------
    float or numpy.ndarray
        Dimensionless offloading resistance multiplier ``R_mem`` (1.0 at baseline).
    """
    ref_pm = _validate_finite_scalar(
        "reference_permeability_cm_s",
        reference_permeability_cm_s,
        min_val=0.0,
        strict_min=True,
    )
    f_mem = _validate_finite_scalar(
        "membrane_share", membrane_share, min_val=0.0, max_val=1.0
    )
    pm_arr, pm_scalar = _as_float_array(membrane_permeability_cm_s)
    _validate_finite_array(
        "membrane_permeability_cm_s", pm_arr, min_val=0.0, strict_min=True
    )

    res = np.asarray((1.0 - f_mem) + f_mem * (ref_pm / pm_arr), dtype=np.float64)
    return _unwrap_if_scalar(res, pm_scalar)


def flowscore_offloading_resistance(
    tau_offload_s: ArrayLike = STANDARD_TAU_OFFLOAD_S,
    *,
    reference_tau_s: float = STANDARD_TAU_OFFLOAD_S,
) -> ScalarOrArray:
    """Compute RBC offloading resistance from ``tau_offload_s`` / ``FlowScore``.

    Computes ``R_tau = tau_offload_s / reference_tau_s`` based on Rabcuka et al.
    (2025), where fresh RBCs exhibit ``tau_o2_offload ~ 1.0 s`` and cold-stored
    or stiffened units lengthen up to ``1.28–1.66 s``.

    Parameters
    ----------
    tau_offload_s : float or array_like, default=1.0
        Single-cell O2 offloading time constant (or ``FlowScore``) in seconds
        (``s``; must be > 0).
    reference_tau_s : float, default=1.0
        Baseline freshly drawn offloading time constant in seconds (``s``; > 0).

    Returns
    -------
    float or numpy.ndarray
        Dimensionless offloading resistance multiplier ``R_tau`` (1.0 at baseline).
    """
    ref_tau = _validate_finite_scalar(
        "reference_tau_s", reference_tau_s, min_val=0.0, strict_min=True
    )
    tau_arr, tau_scalar = _as_float_array(tau_offload_s)
    _validate_finite_array("tau_offload_s", tau_arr, min_val=0.0, strict_min=True)

    res = np.asarray(tau_arr / ref_tau, dtype=np.float64)
    return _unwrap_if_scalar(res, tau_scalar)


def capillary_mtc_hct(
    hct: ArrayLike,
    *,
    mtc_ref: float = STIEVANO_MTC_REF,
    mtc_zero: float = STIEVANO_MTC_ZERO_HCT,
    hct_ref: float = STIEVANO_HT_REF,
    hct_half: float = STIEVANO_HCT_HALF,
) -> ScalarOrArray:
    """Calculate hematocrit-dependent RBC-plasma mass-transfer coefficient (MTC).

    Implements a smooth rational saturation curve anchored to Stievano et al.
    (2026) at 37 °C:

    .. math::

        K(H) = K_0 + (K_{\\text{ref}} - K_0) \\cdot
        \\frac{H \\cdot (H_{\\text{ref}} + H_{1/2})}{
            H_{\\text{ref}} \\cdot (H + H_{1/2})
        }

    Satisfies ``K(0) = mtc_zero`` (``6.5e-10 m^3 O2/(s*mmHg*m^2)``),
    ``K(hct_ref) = mtc_ref`` (``2.67e-8 m^3 O2/(s*mmHg*m^2)`` at ``Ht = 0.31``),
    captures pronounced low-hematocrit reduction (e.g., ``Hd = 0.09``), and
    saturates at high hematocrit (``Hd = 0.80–0.96``).

    Parameters
    ----------
    hct : float or array_like
        Capillary tube or discharge hematocrit as a fraction in ``[0, 1]``
        (dimensionless).
    mtc_ref : float, default=2.67e-8
        Reference MTC in ``m^3 O2/(s*mmHg*m^2)`` at ``hct = hct_ref``.
    mtc_zero : float, default=6.5e-10
        Zero-hematocrit regularization floor ``K(0)`` in ``m^3 O2/(s*mmHg*m^2)``
        (must satisfy ``0 < mtc_zero < mtc_ref``).
    hct_ref : float, default=0.31
        Reference capillary hematocrit in ``(0, 1]`` (dimensionless).
    hct_half : float, default=0.25
        Half-saturation hematocrit scale in ``(0, inf)`` (dimensionless).

    Returns
    -------
    float or numpy.ndarray
        Effective capillary mass-transfer coefficient ``K(H)`` in
        ``m^3 O2/(s*mmHg*m^2)``.
    """
    k_ref = _validate_finite_scalar("mtc_ref", mtc_ref, min_val=0.0, strict_min=True)
    k_zero = _validate_finite_scalar(
        "mtc_zero", mtc_zero, min_val=0.0, strict_min=True
    )
    if k_zero >= k_ref:
        raise ValueError(
            f"mtc_zero ({k_zero}) must be strictly less than mtc_ref ({k_ref})."
        )
    h_ref = _validate_finite_scalar(
        "hct_ref", hct_ref, min_val=0.0, max_val=1.0, strict_min=True
    )
    h_half = _validate_finite_scalar("hct_half", hct_half, min_val=0.0, strict_min=True)

    h_arr, h_scalar = _as_float_array(hct)
    _validate_finite_array("hct", h_arr, min_val=0.0, max_val=1.0)

    scaled = (h_arr * (h_ref + h_half)) / (h_ref * (h_arr + h_half))
    k_val = np.asarray(k_zero + (k_ref - k_zero) * scaled, dtype=np.float64)
    return _unwrap_if_scalar(k_val, h_scalar)


def hct_mtc_scaling_factor(
    hct: ArrayLike,
    *,
    hct_ref: float = STIEVANO_HT_REF,
    mtc_ref: float = STIEVANO_MTC_REF,
    mtc_zero: float = STIEVANO_MTC_ZERO_HCT,
    hct_half: float = STIEVANO_HCT_HALF,
) -> ScalarOrArray:
    """Return normalized Hct-dependent MTC factor ``K(hct) / K(hct_ref)``.

    Parameters
    ----------
    hct : float or array_like
        Capillary hematocrit fraction in ``[0, 1]`` (dimensionless).
    hct_ref : float, default=0.31
        Reference capillary hematocrit in ``(0, 1]`` where factor equals ``1.0``.
    mtc_ref : float, default=2.67e-8
        Reference MTC in ``m^3 O2/(s*mmHg*m^2)``.
    mtc_zero : float, default=6.5e-10
        Zero-hematocrit floor in ``m^3 O2/(s*mmHg*m^2)``.
    hct_half : float, default=0.25
        Half-saturation hematocrit scale (dimensionless; > 0).

    Returns
    -------
    float or numpy.ndarray
        Dimensionless MTC scaling factor (``1.0`` at ``hct == hct_ref``).
    """
    k_val = capillary_mtc_hct(
        hct,
        mtc_ref=mtc_ref,
        mtc_zero=mtc_zero,
        hct_ref=hct_ref,
        hct_half=hct_half,
    )
    k_ref = _validate_finite_scalar("mtc_ref", mtc_ref, min_val=0.0, strict_min=True)
    if isinstance(k_val, float):
        return float(k_val / k_ref)
    return np.asarray(k_val / k_ref, dtype=np.float64)


def effective_diffusing_conductance(
    base_conductance: ArrayLike,
    *,
    params: OffloadingResistanceParams | None = None,
    membrane_permeability_cm_s: ArrayLike | None = None,
    tau_offload_s: ArrayLike | None = None,
    hct: ArrayLike | None = None,
    hct_ref: float = STIEVANO_HT_REF,
    rbc_resistance_fraction: float = STANDARD_RBC_RESISTANCE_FRACTION,
    membrane_share: float = STANDARD_MEMBRANE_RESISTANCE_SHARE,
    reference_permeability_cm_s: float = STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    reference_tau_s: float = STANDARD_TAU_OFFLOAD_S,
) -> ScalarOrArray:
    """Scale microvascular O2 diffusing conductance via series RBC resistance.

    Combines membrane permeability resistance ``R_mem``, kinetic ``FlowScore``
    resistance ``R_tau``, and Hct-dependent capillary MTC scaling ``s_Hct`` into
    an intracapillary resistance factor ``R_intracap = (R_mem * R_tau) / s_Hct``,
    then applies the series-resistance partition:

    .. math::

        D_{\\text{eff}} =
        \\frac{D_0}{(1 - f_{\\text{RBC}}) + f_{\\text{RBC}} \\cdot R_{\\text{intracap}}}

    Parameters
    ----------
    base_conductance : float or array_like
        Baseline microvascular O2 diffusing conductance ``D0`` in
        ``(mL O2 / dL blood) / (s * mmHg)`` (must be >= 0).
    params : OffloadingResistanceParams, optional
        Pre-validated resistance parameter bundle. Cannot be combined with
        explicit ``membrane_permeability_cm_s``, ``tau_offload_s``, or ``hct``
        keyword overrides.
    membrane_permeability_cm_s : float or array_like, optional
        RBC membrane O2 permeability in ``cm/s`` (defaults to ``0.1546 cm/s``).
    tau_offload_s : float or array_like, optional
        Single-cell ``tau_offload`` / ``FlowScore`` in ``s`` (defaults to ``1.0 s``).
    hct : float or array_like, optional
        Capillary hematocrit fraction in ``[0, 1]`` (``None`` disables Hct scaling).
    hct_ref : float, default=0.31
        Reference hematocrit where Hct-MTC scaling equals ``1.0``.
    rbc_resistance_fraction : float, default=0.5
        Intracapillary share ``f_RBC`` in ``[0, 1]`` (``1.0`` yields pure
        multiplicative scaling).
    membrane_share : float, default=0.33
        Plasma-membrane share in ``[0, 1]`` of single-RBC resistance.
    reference_permeability_cm_s : float, default=0.1546
        Baseline membrane permeability in ``cm/s`` (> 0).
    reference_tau_s : float, default=1.0
        Baseline single-cell offloading time constant in ``s`` (> 0).

    Returns
    -------
    float or numpy.ndarray
        Effective microvascular O2 diffusing conductance ``D_eff`` in
        ``(mL O2 / dL blood) / (s * mmHg)``.
    """
    d0_arr, d0_scalar = _as_float_array(base_conductance)
    _validate_finite_array("base_conductance", d0_arr, min_val=0.0)

    if params is not None:
        if (
            membrane_permeability_cm_s is not None
            or tau_offload_s is not None
            or hct is not None
        ):
            raise ValueError(
                "Pass either 'params' OR individual keyword overrides "
                "(membrane_permeability_cm_s, tau_offload_s, hct), not both."
            )
        pm_val: ArrayLike = params.membrane_permeability_cm_s
        tau_val: ArrayLike = (
            params.reference_tau_s
            if params.tau_offload_s is None
            else params.tau_offload_s
        )
        hct_val: ArrayLike | None = params.hct
        h_ref = params.hct_ref
        f_rbc = params.rbc_resistance_fraction
        f_mem = params.membrane_share
        ref_pm = params.reference_permeability_cm_s
        ref_tau = params.reference_tau_s
    else:
        pm_val = (
            reference_permeability_cm_s
            if membrane_permeability_cm_s is None
            else membrane_permeability_cm_s
        )
        tau_val = reference_tau_s if tau_offload_s is None else tau_offload_s
        hct_val = hct
        h_ref = hct_ref
        f_rbc = _validate_finite_scalar(
            "rbc_resistance_fraction",
            rbc_resistance_fraction,
            min_val=0.0,
            max_val=1.0,
        )
        f_mem = membrane_share
        ref_pm = reference_permeability_cm_s
        ref_tau = reference_tau_s

    r_mem = membrane_offloading_resistance(
        pm_val,
        reference_permeability_cm_s=ref_pm,
        membrane_share=f_mem,
    )
    r_tau = flowscore_offloading_resistance(
        tau_val,
        reference_tau_s=ref_tau,
    )
    r_mem_arr, r_mem_scalar = _as_float_array(r_mem)
    r_tau_arr, r_tau_scalar = _as_float_array(r_tau)

    if hct_val is not None:
        s_hct = hct_mtc_scaling_factor(hct_val, hct_ref=h_ref)
        s_hct_arr, s_hct_scalar = _as_float_array(s_hct)
    else:
        s_hct_arr = np.asarray(1.0, dtype=np.float64)
        s_hct_scalar = True

    r_intracap = (r_mem_arr * r_tau_arr) / s_hct_arr
    total_resistance = (1.0 - f_rbc) + f_rbc * r_intracap
    d_eff = np.asarray(d0_arr / total_resistance, dtype=np.float64)

    all_scalar = d0_scalar and r_mem_scalar and r_tau_scalar and s_hct_scalar
    return _unwrap_if_scalar(d_eff, all_scalar)


def resolve_conductance_with_resistance(
    base_conductance: float,
    *,
    resistance: OffloadingResistanceParams | None = None,
    hct_mtc_scaling: bool = False,
    state_hct: float | None = None,
) -> float:
    """Resolve scalar effective conductance from optional resistance/Hct flags.

    Returns ``float(base_conductance)`` unchanged when ``resistance is None`` and
    ``hct_mtc_scaling is False``.
    """
    d0 = _validate_finite_scalar("base_conductance", base_conductance, min_val=0.0)
    if not isinstance(hct_mtc_scaling, bool):
        raise ValueError(
            f"hct_mtc_scaling must be a bool, got {hct_mtc_scaling!r}."
        )
    if resistance is not None and not isinstance(
        resistance, OffloadingResistanceParams
    ):
        raise ValueError(
            "resistance must be an OffloadingResistanceParams instance or None."
        )

    if resistance is None and not hct_mtc_scaling:
        return d0

    if resistance is None:
        hct_use = STIEVANO_HT_REF if state_hct is None else state_hct
        return float(
            effective_diffusing_conductance(
                d0,
                hct=hct_use,
            )
        )

    if hct_mtc_scaling and resistance.hct is None:
        hct_use = STIEVANO_HT_REF if state_hct is None else state_hct
        effective_params = OffloadingResistanceParams(
            membrane_permeability_cm_s=resistance.membrane_permeability_cm_s,
            tau_offload_s=resistance.tau_offload_s,
            hct=hct_use,
            hct_ref=resistance.hct_ref,
            rbc_resistance_fraction=resistance.rbc_resistance_fraction,
            membrane_share=resistance.membrane_share,
            reference_permeability_cm_s=resistance.reference_permeability_cm_s,
            reference_tau_s=resistance.reference_tau_s,
        )
    else:
        effective_params = resistance

    return float(effective_diffusing_conductance(d0, params=effective_params))


__all__ = [
    "STANDARD_MEMBRANE_PERMEABILITY_CM_S",
    "WATER_EQUIVALENT_PERMEABILITY_CM_S",
    "STANDARD_MEMBRANE_RESISTANCE_SHARE",
    "STANDARD_TAU_OFFLOAD_S",
    "FLOWSCORE_ATTRITION_THRESHOLD_S",
    "STIEVANO_MTC_REF",
    "STIEVANO_MTC_ZERO_HCT",
    "STIEVANO_HT_REF",
    "STIEVANO_HD_REF",
    "STIEVANO_HCT_HALF",
    "STANDARD_RBC_RESISTANCE_FRACTION",
    "OffloadingResistanceParams",
    "membrane_offloading_resistance",
    "flowscore_offloading_resistance",
    "capillary_mtc_hct",
    "hct_mtc_scaling_factor",
    "effective_diffusing_conductance",
    "resolve_conductance_with_resistance",
]
