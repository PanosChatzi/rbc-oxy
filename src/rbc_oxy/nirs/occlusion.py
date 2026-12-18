"""Zero-flow arterial occlusion CW-NIRS forward model (Hb + Mb closed compartment).

Simulates closed-compartment capillary-to-tissue O2 offloading and mitochondrial
O2 depletion during zero convective blood flow (``Q = 0``, e.g., 5-minute cuff
arterial occlusion ``occ5``) to separate intracapillary RBC membrane offloading
resistance from tissue respiratory demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid, solve_ivp

from rbc_oxy.capillary.resistance import (
    OffloadingResistanceParams,
    _validate_finite_scalar,
    resolve_conductance_with_resistance,
)
from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_HB_G_DL,
    STANDARD_HCT,
    PhysiologicalState,
)
from rbc_oxy.nirs.forward import (
    NIRSOpticalConfig,
    _tissue_hb_heme_um,
    _tissue_mb_heme_um,
)
from rbc_oxy.nirs.myoglobin import (
    MITO_PO2_HALF_DEMAND_MMHG,
    O2_MOLAR_VOLUME_ML_PER_MMOL,
    TISSUE_O2_SOLUBILITY,
    so2_myoglobin,
)
from rbc_oxy.saturation.dash import so2_dash
from rbc_oxy.transport.capacity import blood_oxygen_content


@dataclass(frozen=True)
class ArterialOcclusionNIRSResult:
    """Result bundle from a zero-flow arterial occlusion Hb + Mb NIRS simulation.

    Attributes
    ----------
    time_s : numpy.ndarray
        Time points along the occlusion in seconds (``s``).
    po2_cap_mmhg : numpy.ndarray
        Capillary blood PO2 trajectory in ``mmHg``.
    po2_tissue_mmhg : numpy.ndarray
        Intracellular skeletal-muscle tissue PO2 trajectory in ``mmHg``.
    so2_hb : numpy.ndarray
        Microvascular hemoglobin O2 saturation trajectory (fraction ``[0, 1]``).
    so2_mb : numpy.ndarray
        Skeletal-muscle myoglobin O2 saturation trajectory (fraction ``[0, 1]``).
    o2hb_um : numpy.ndarray
        Oxygenated hemoglobin heme concentration in ``µM`` (scaled by optically
        active functional Hb ``state.functional_hb_g_dl``).
    hhb_um : numpy.ndarray
        Deoxygenated hemoglobin heme concentration in ``µM`` (scaled by
        optically active functional Hb ``state.functional_hb_g_dl``).
    o2mb_um : numpy.ndarray
        Oxygenated myoglobin heme concentration in ``µM``.
    hmb_um : numpy.ndarray
        Deoxygenated myoglobin heme concentration in ``µM``.
    o2_heme_um : numpy.ndarray
        Combined oxygenated heme ``o2hb_um + o2mb_um`` in ``µM``.
    deoxy_heme_um : numpy.ndarray
        Combined deoxygenated heme ``hhb_um + hmb_um`` in ``µM``.
    delta_hhb_um : numpy.ndarray
        Change in hemoglobin deoxy-heme from ``t = 0`` in ``µM``.
    delta_deoxy_heme_um : numpy.ndarray
        Change in combined CW-NIRS deoxy-heme from ``t = 0`` in ``µM``.
    tsi_pct : numpy.ndarray
        Tissue Saturation Index ``100 * o2_heme_um / total_heme_um`` in ``%``.
    vo2_tissue_ml_o2_ml_s : numpy.ndarray
        Tissue compartment O2 consumption rate in ``mL O2 / (mL tissue * s)``.
    total_o2_store_ml_o2_ml : numpy.ndarray
        Total combined capillary + tissue O2 content per unit muscle volume in
        ``mL O2 / mL muscle``.
    cumulative_o2_consumed_ml_o2_ml : numpy.ndarray
        Cumulative O2 consumed per unit muscle volume from ``t = 0`` in
        ``mL O2 / mL muscle``.
    total_heme_um : float
        Total optically active tissue Hb + Mb heme concentration in ``µM``
        (functional oxy/deoxy Hb + Mb; equals total Hb + Mb when
        ``f_methb = f_cohb = 0``).
    hb_signal_fraction : float
        Hemoglobin fraction of total heme signal (dimensionless ``[0, 1]``).
    mb_signal_fraction : float
        Myoglobin fraction of total heme signal (dimensionless ``[0, 1]``).
    effective_conductance : float
        Effective capillary-to-tissue diffusing conductance ``D_eff`` in
        ``(mL O2 / dL blood) / (s * mmHg)``.
    t_occ_s : float
        Total arterial occlusion duration in seconds (``s``).
    """

    time_s: NDArray[np.float64]
    po2_cap_mmhg: NDArray[np.float64]
    po2_tissue_mmhg: NDArray[np.float64]
    so2_hb: NDArray[np.float64]
    so2_mb: NDArray[np.float64]
    o2hb_um: NDArray[np.float64]
    hhb_um: NDArray[np.float64]
    o2mb_um: NDArray[np.float64]
    hmb_um: NDArray[np.float64]
    o2_heme_um: NDArray[np.float64]
    deoxy_heme_um: NDArray[np.float64]
    delta_hhb_um: NDArray[np.float64]
    delta_deoxy_heme_um: NDArray[np.float64]
    tsi_pct: NDArray[np.float64]
    vo2_tissue_ml_o2_ml_s: NDArray[np.float64]
    total_o2_store_ml_o2_ml: NDArray[np.float64]
    cumulative_o2_consumed_ml_o2_ml: NDArray[np.float64]
    total_heme_um: float
    hb_signal_fraction: float
    mb_signal_fraction: float
    effective_conductance: float
    t_occ_s: float


def simulate_arterial_occlusion_nirs(
    t_occ_s: float = 300.0,
    *,
    po2_cap_initial: float = 50.0,
    po2_tissue_initial: float = 30.0,
    vo2_tissue_ml_o2_ml_s: float = 5.0e-5,
    diffusing_conductance: float = 0.05,
    po2_mito_half: float = MITO_PO2_HALF_DEMAND_MMHG,
    tissue_o2_solubility: float = TISSUE_O2_SOLUBILITY,
    state: PhysiologicalState | None = None,
    resistance: OffloadingResistanceParams | None = None,
    hct_mtc_scaling: bool = False,
    config: NIRSOpticalConfig | None = None,
    hufner: float = HUFNER_CONSTANT,
    o2_solubility: float = O2_SOLUBILITY_PLASMA,
    n_points: int = 301,
) -> ArterialOcclusionNIRSResult:
    """Simulate zero-flow arterial occlusion Hb + Mb desaturation and NIRS signals.

    Integrates the mass-conserving 2-compartment closed ODE system (``Q = 0``):

    .. math::

        \\frac{dP_{\\text{cap}}}{dt} =
        \\frac{-0.01 \\cdot D_{\\text{eff}} (P_{\\text{cap}} - P_{\\text{tis}})}
        {\\beta_b(P_{\\text{cap}})},
        \\qquad
        \\frac{dP_{\\text{tis}}}{dt} =
        \\frac{\\frac{f_b}{f_t} \\cdot 0.01 \\cdot D_{\\text{eff}}
        (P_{\\text{cap}} - P_{\\text{tis}}) -
        \\dot{V}\\text{O}_{2,\\text{tis}}(P_{\\text{tis}})}
        {\\beta_t(P_{\\text{tis}})}

    where :math:`\\dot{V}\\text{O}_{2,\\text{tis}}(P_{\\text{tis}}) =
    M_0 \\frac{P_{\\text{tis}}}{P_{\\text{tis}} + P_c}`.

    Parameters
    ----------
    t_occ_s : float, default=300.0
        Arterial occlusion duration in seconds (``s``; must be > 0; ``300 s``
        corresponds to 5-min ``occ5``).
    po2_cap_initial : float, default=50.0
        Initial microvascular capillary PO2 at cuff inflation in ``mmHg`` (>= 0).
    po2_tissue_initial : float, default=30.0
        Initial intracellular muscle tissue PO2 at cuff inflation in ``mmHg`` (>= 0).
    vo2_tissue_ml_o2_ml_s : float, default=5.0e-5
        Maximal/resting tissue O2 consumption rate ``M0`` in
        ``mL O2 / (mL tissue * s)`` (must be >= 0).
    diffusing_conductance : float, default=0.05
        Baseline zero-flow capillary-to-tissue O2 diffusing conductance in
        ``(mL O2 / dL blood) / (s * mmHg)`` (must be >= 0).
    po2_mito_half : float, default=0.5
        Mitochondrial PO2 at half-maximal demand ``Pc`` in ``mmHg`` (must be > 0).
    tissue_o2_solubility : float, default=3.89e-5
        Muscle dissolved O2 solubility in ``mL O2 / (mL tissue * mmHg)`` (> 0).
    state : PhysiologicalState, optional
        Blood/erythrocyte state (defaults to ``STANDARD_STATE`` values). Both
        the capillary O2 capacitance/store ODE and the optically active
        oxy/deoxy Hb heme scaling (``o2hb_um``, ``hhb_um``, ``total_heme_um``,
        ``tsi_pct``) use ``state.functional_hb_g_dl``
        (``state.hb_g_dl * (1 - f_cohb - f_methb)``), excluding non-O2-binding
        dyshemoglobins (MetHb, COHb) while matching total ``state.hb_g_dl``
        identically when ``f_methb = f_cohb = 0``.
    resistance : OffloadingResistanceParams, optional
        Optional intracapillary RBC offloading resistance parameters scaling
        ``diffusing_conductance`` to ``D_eff``.
    hct_mtc_scaling : bool, default=False
        Apply Stievano (2026) Hct-dependent MTC scaling to ``diffusing_conductance``.
    config : NIRSOpticalConfig, optional
        Optical Hb + Mb NIRS configuration bundle.
    hufner : float, default=1.34
        Hufner's constant in ``mL O2 / g Hb`` (> 0).
    o2_solubility : float, default=0.0031
        Plasma O2 solubility in ``mL O2 / dL blood / mmHg`` (> 0).
    n_points : int, default=301
        Number of evaluation time points across ``[0, t_occ_s]`` (must be >= 2).

    Returns
    -------
    ArterialOcclusionNIRSResult
        Frozen trajectory bundle containing PO2, Hb/Mb saturations, heme-equivalent
        NIRS chromophores, ``TSI%``, and exact O2 mass-conservation diagnostics.
    """
    t_end = _validate_finite_scalar("t_occ_s", t_occ_s, min_val=0.0, strict_min=True)
    p_cap0 = _validate_finite_scalar("po2_cap_initial", po2_cap_initial, min_val=0.0)
    p_tis0 = _validate_finite_scalar(
        "po2_tissue_initial", po2_tissue_initial, min_val=0.0
    )
    m0 = _validate_finite_scalar(
        "vo2_tissue_ml_o2_ml_s", vo2_tissue_ml_o2_ml_s, min_val=0.0
    )
    d0 = _validate_finite_scalar(
        "diffusing_conductance", diffusing_conductance, min_val=0.0
    )
    pc = _validate_finite_scalar(
        "po2_mito_half", po2_mito_half, min_val=0.0, strict_min=True
    )
    alpha_t = _validate_finite_scalar(
        "tissue_o2_solubility", tissue_o2_solubility, min_val=0.0, strict_min=True
    )
    huf = _validate_finite_scalar("hufner", hufner, min_val=0.0, strict_min=True)
    alpha_b = _validate_finite_scalar(
        "o2_solubility", o2_solubility, min_val=0.0, strict_min=True
    )
    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, (int, np.integer))
        or n_points < 2
    ):
        raise ValueError(f"n_points must be an integer >= 2, got {n_points!r}.")

    cfg = NIRSOpticalConfig() if config is None else config
    if not isinstance(cfg, NIRSOpticalConfig):
        raise ValueError("config must be a NIRSOpticalConfig instance or None.")

    hb_func = state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL
    hct = state.hct if state is not None else STANDARD_HCT

    d_eff = resolve_conductance_with_resistance(
        d0,
        resistance=resistance,
        hct_mtc_scaling=hct_mtc_scaling,
        state_hct=hct,
    )
    # Convert conductance from (mL O2/dL blood)/(s*mmHg) to (mL O2/mL blood)/(s*mmHg)
    d_eff_ml = 0.01 * d_eff

    f_b = cfg.blood_volume_fraction
    f_t = 1.0 - f_b
    hb_micro_func = hb_func * cfg.microvascular_hct_ratio
    mb_ml_o2_ml = cfg.resolved_mb_conc_um * O2_MOLAR_VOLUME_ML_PER_MMOL * 1.0e-6
    p50_mb = cfg.p50_mb_mmhg

    def beta_blood(p_c: float) -> float:
        p_s = max(p_c, 0.0)
        eps = max(1e-5 * p_s, 1e-5)
        p_lo = max(p_s - eps, 0.0)
        p_hi = p_s + eps
        s_lo = float(so2_dash(p_lo, state=state))
        s_hi = float(so2_dash(p_hi, state=state))
        dso2_dp = (s_hi - s_lo) / (p_hi - p_lo)
        return 0.01 * (hb_micro_func * huf * dso2_dp + alpha_b)

    def beta_tissue(p_t: float) -> float:
        p_s = max(p_t, 0.0)
        return mb_ml_o2_ml * p50_mb / ((p_s + p50_mb) ** 2) + alpha_t

    def rhs(_t: float, y: NDArray[np.float64]) -> list[float]:
        p_c = max(float(y[0]), 0.0)
        p_t = max(float(y[1]), 0.0)
        flux = d_eff_ml * (p_c - p_t)
        vo2 = m0 * p_t / (p_t + pc) if m0 > 0.0 and p_t > 0.0 else 0.0
        dp_c = -flux / beta_blood(p_c) if flux != 0.0 else 0.0
        net_t = (f_b / f_t) * flux - vo2
        dp_t = net_t / beta_tissue(p_t) if net_t != 0.0 else 0.0
        return [dp_c, dp_t]

    t_eval = np.linspace(0.0, t_end, int(n_points), dtype=np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        [p_cap0, p_tis0],
        t_eval=t_eval,
        method="Radau",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(
            f"Arterial occlusion NIRS ODE integration failed: {sol.message}"
        )

    po2_cap = np.maximum(np.asarray(sol.y[0], dtype=np.float64), 0.0)
    po2_tis = np.maximum(np.asarray(sol.y[1], dtype=np.float64), 0.0)

    so2_hb = np.asarray(so2_dash(po2_cap, state=state), dtype=np.float64)
    so2_mb = np.asarray(
        so2_myoglobin(po2_tis, p50_mb=p50_mb), dtype=np.float64
    )

    # Optically active oxy/deoxy Hb heme scales with functional Hb (excludes MetHb/COHb)
    thb_um = _tissue_hb_heme_um(hb_func, cfg)
    tmb_um = _tissue_mb_heme_um(cfg)

    o2hb_um = np.asarray(thb_um * so2_hb, dtype=np.float64)
    hhb_um = np.asarray(thb_um * (1.0 - so2_hb), dtype=np.float64)
    o2mb_um = np.asarray(tmb_um * so2_mb, dtype=np.float64)
    hmb_um = np.asarray(tmb_um * (1.0 - so2_mb), dtype=np.float64)

    o2_heme_um = np.asarray(o2hb_um + o2mb_um, dtype=np.float64)
    deoxy_heme_um = np.asarray(hhb_um + hmb_um, dtype=np.float64)
    total_heme_um = float(thb_um + tmb_um)

    delta_hhb_um = np.asarray(hhb_um - hhb_um[0], dtype=np.float64)
    delta_deoxy_heme_um = np.asarray(
        deoxy_heme_um - deoxy_heme_um[0], dtype=np.float64
    )
    tsi_pct = np.asarray(
        (100.0 * o2_heme_um / total_heme_um)
        if total_heme_um > 0.0
        else np.zeros_like(o2_heme_um),
        dtype=np.float64,
    )

    # Exact O2 content balance per unit muscle volume (mL O2 / mL muscle)
    c_blood_ml_ml = 0.01 * np.asarray(
        blood_oxygen_content(
            po2_cap,
            so2_hb,
            hb_g_dl=hb_micro_func,
            hufner=huf,
            solubility=alpha_b,
        ),
        dtype=np.float64,
    )
    c_tissue_ml_ml = np.asarray(
        mb_ml_o2_ml * so2_mb + alpha_t * po2_tis, dtype=np.float64
    )
    total_o2_store = np.asarray(
        f_b * c_blood_ml_ml + f_t * c_tissue_ml_ml, dtype=np.float64
    )

    vo2_tis = np.asarray(
        m0 * po2_tis / (po2_tis + pc) if m0 > 0.0 else np.zeros_like(po2_tis),
        dtype=np.float64,
    )
    cum_consumed = np.asarray(
        cumulative_trapezoid(f_t * vo2_tis, t_eval, initial=0.0), dtype=np.float64
    )

    hb_sig_frac = thb_um / total_heme_um if total_heme_um > 0.0 else 0.0
    mb_sig_frac = tmb_um / total_heme_um if total_heme_um > 0.0 else 0.0

    return ArterialOcclusionNIRSResult(
        time_s=t_eval,
        po2_cap_mmhg=po2_cap,
        po2_tissue_mmhg=po2_tis,
        so2_hb=so2_hb,
        so2_mb=so2_mb,
        o2hb_um=o2hb_um,
        hhb_um=hhb_um,
        o2mb_um=o2mb_um,
        hmb_um=hmb_um,
        o2_heme_um=o2_heme_um,
        deoxy_heme_um=deoxy_heme_um,
        delta_hhb_um=delta_hhb_um,
        delta_deoxy_heme_um=delta_deoxy_heme_um,
        tsi_pct=tsi_pct,
        vo2_tissue_ml_o2_ml_s=vo2_tis,
        total_o2_store_ml_o2_ml=total_o2_store,
        cumulative_o2_consumed_ml_o2_ml=cum_consumed,
        total_heme_um=total_heme_um,
        hb_signal_fraction=float(hb_sig_frac),
        mb_signal_fraction=float(mb_sig_frac),
        effective_conductance=float(d_eff),
        t_occ_s=t_end,
    )


__all__ = [
    "ArterialOcclusionNIRSResult",
    "simulate_arterial_occlusion_nirs",
]
