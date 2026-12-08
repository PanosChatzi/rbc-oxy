"""Capillary transit-time heterogeneity (CTH) model (Jespersen & Østergaard, 2012).

Models microvascular functional shunting caused by heterogeneous erythrocyte
capillary transit times modeled as a Gamma probability density parameterized by
mean transit time ``MTT`` (s) and capillary transit-time heterogeneity ``CTH``
(standard deviation ``cth_s`` in s, or coefficient of variation ``cv = CTH / MTT``).

Integrates single-trajectory autonomous capillary ODEs (``coupled`` Bohr-Haldane
mode or single-gas ``kinetics`` mode) with Gauss-Legendre quantile quadrature
to compute flow-weighted effective O2 extraction, extraction penalty relative to
the homogeneous capillary limit, bed-averaged capillary saturation, and mixed-venous
effluent ``PvO2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.stats import gamma as gamma_dist

from rbc_oxy.capillary.coupled import (
    _postprocess_coupled_profiles,
    _solve_coupled_ivp,
    _validate_coupled_inputs,
    simulate_coupled_capillary,
)
from rbc_oxy.capillary.kinetics import (
    _solve_kinetics_ivp,
    simulate_capillary_offloading,
)
from rbc_oxy.capillary.resistance import (
    OffloadingResistanceParams,
    _validate_finite_array,
    _validate_finite_scalar,
    resolve_conductance_with_resistance,
)
from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_ARTERIAL_PO2,
    STANDARD_BPG_MM,
    STANDARD_HB_G_DL,
    STANDARD_HCT,
    STANDARD_HILL_N,
    STANDARD_P50,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_TEMP_C,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import _as_float_array, _unwrap_if_scalar, so2_dash
from rbc_oxy.saturation.hill import so2_hill
from rbc_oxy.transport.capacity import blood_oxygen_content
from rbc_oxy.transport.co2 import solve_blood_ph

ScalarOrArray = Union[float, NDArray[np.float64]]
_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def gamma_transit_time_pdf(
    tau_s: ArrayLike,
    mtt_s: float = 0.75,
    cth_s: float = 0.25,
) -> ScalarOrArray:
    """Evaluate the Jespersen & Østergaard (2012) Gamma transit-time PDF.

    Computes:

    .. math::

        h(\\tau) = \\frac{\\beta^\\alpha}{\\Gamma(\\alpha)}
        \\tau^{\\alpha - 1} e^{-\\beta \\tau},
        \\qquad \\alpha = \\left(\\frac{\\text{MTT}}{\\text{CTH}}\\right)^2,
        \\qquad \\beta = \\frac{\\text{MTT}}{\\text{CTH}^2}

    Parameters
    ----------
    tau_s : float or array_like
        Capillary transit time(s) in seconds (``s``; must be >= 0).
    mtt_s : float, default=0.75
        Mean capillary transit time in seconds (``s``; must be > 0).
    cth_s : float, default=0.25
        Capillary transit-time heterogeneity (standard deviation) in seconds
        (``s``; must be > 0).

    Returns
    -------
    float or numpy.ndarray
        Probability density ``h(tau)`` in ``s^-1``.
    """
    mtt = _validate_finite_scalar("mtt_s", mtt_s, min_val=0.0, strict_min=True)
    cth = _validate_finite_scalar("cth_s", cth_s, min_val=0.0, strict_min=True)

    tau_arr, tau_scalar = _as_float_array(tau_s)
    _validate_finite_array("tau_s", tau_arr, min_val=0.0)

    alpha = (mtt / cth) ** 2
    scale = (cth ** 2) / mtt
    pdf = np.asarray(gamma_dist.pdf(tau_arr, a=alpha, scale=scale), dtype=np.float64)
    return _unwrap_if_scalar(pdf, tau_scalar)


@dataclass(frozen=True)
class CTHResult:
    """Result bundle from a Gamma capillary transit-time heterogeneity simulation.

    Attributes
    ----------
    mtt_s : float
        Mean capillary transit time in seconds (``s``).
    cth_s : float
        Capillary transit-time heterogeneity (SD) in seconds (``s``).
    cv : float
        Coefficient of variation ``cth_s / mtt_s`` (dimensionless).
    gamma_alpha : float
        Gamma shape parameter ``(mtt_s / cth_s)^2`` (dimensionless; ``inf`` in
        the homogeneous limit).
    gamma_beta : float
        Gamma rate parameter ``mtt_s / cth_s^2`` in ``s^-1`` (``inf`` in the
        homogeneous limit).
    tau_nodes_s : numpy.ndarray
        Quadrature capillary transit-time nodes in seconds (``s``).
    weights : numpy.ndarray
        Normalized flow quadrature weights summing to ``1.0`` (dimensionless).
    pdf_values : numpy.ndarray
        Gamma PDF values ``h(tau_nodes_s)`` in ``s^-1``.
    exit_po2_mmhg : numpy.ndarray
        Capillary exit PO2 at each quadrature node in ``mmHg``.
    exit_so2 : numpy.ndarray
        Capillary exit hemoglobin O2 saturation at each node (fraction ``[0, 1]``).
    exit_co2_ml_dl : numpy.ndarray
        Capillary exit total blood O2 content at each node in ``mL O2 / dL blood``.
    exit_oer : numpy.ndarray
        Per-pathway fractional O2 extraction at each node (fraction ``[0, 1]``).
    arterial_so2 : float
        Arterial inlet hemoglobin O2 saturation (fraction ``[0, 1]``).
    mean_capillary_so2 : float
        Volume-weighted bed-average capillary hemoglobin saturation
        (fraction ``[0, 1]``).
    ca_o2_ml_dl : float
        Arterial inlet blood O2 content in ``mL O2 / dL blood``.
    cv_o2_ml_dl : float
        Flow-weighted mixed-venous O2 content in ``mL O2 / dL blood``.
    pv_o2_mmhg : float
        Effective mixed-venous PO2 inverted from ``cv_o2_ml_dl`` in ``mmHg``.
    sv_o2 : float
        Effective mixed-venous hemoglobin O2 saturation at ``pv_o2_mmhg``
        (fraction ``[0, 1]``).
    o2_unloaded_ml_dl : float
        Flow-weighted O2 unloaded ``ca_o2_ml_dl - cv_o2_ml_dl`` in
        ``mL O2 / dL blood``.
    oer_effective : float
        Flow-weighted effective oxygen extraction ratio (dimensionless ``[0, 1]``).
    oer_homogeneous : float
        Homogeneous single-capillary OER at ``transit_time_s = mtt_s``
        (dimensionless ``[0, 1]``).
    extraction_penalty : float
        CTH extraction loss ``oer_homogeneous - oer_effective`` (dimensionless).
    relative_extraction_penalty_pct : float
        Relative CTH extraction loss ``100 * extraction_penalty / oer_homogeneous``
        in ``%`` (``0.0`` when ``oer_homogeneous == 0.0``).
    mode : str
        Integration mode used (``"coupled"`` or ``"kinetics"``).
    """

    mtt_s: float
    cth_s: float
    cv: float
    gamma_alpha: float
    gamma_beta: float
    tau_nodes_s: NDArray[np.float64]
    weights: NDArray[np.float64]
    pdf_values: NDArray[np.float64]
    exit_po2_mmhg: NDArray[np.float64]
    exit_so2: NDArray[np.float64]
    exit_co2_ml_dl: NDArray[np.float64]
    exit_oer: NDArray[np.float64]
    arterial_so2: float
    mean_capillary_so2: float
    ca_o2_ml_dl: float
    cv_o2_ml_dl: float
    pv_o2_mmhg: float
    sv_o2: float
    o2_unloaded_ml_dl: float
    oer_effective: float
    oer_homogeneous: float
    extraction_penalty: float
    relative_extraction_penalty_pct: float
    mode: str


def _invert_venous_po2(
    target_co2_ml_dl: float,
    *,
    p_upper: float,
    co2_upper: float,
    co2_of_p,
) -> float:
    """Invert blood O2 content curve C(P) == target_co2_ml_dl via Brent root-finding."""
    if target_co2_ml_dl <= 0.0:
        return 0.0
    if target_co2_ml_dl >= co2_upper:
        return float(p_upper)

    f_lo = co2_of_p(0.0) - target_co2_ml_dl
    f_hi = co2_of_p(p_upper) - target_co2_ml_dl
    if f_lo >= 0.0:
        return 0.0
    if f_hi <= 0.0:
        return float(p_upper)
    return float(brentq(lambda p: co2_of_p(p) - target_co2_ml_dl, 0.0, p_upper))


def simulate_cth(
    po2_arterial: float = STANDARD_ARTERIAL_PO2,
    po2_tissue: float = 20.0,
    mtt_s: float = 0.75,
    cth_s: float | None = None,
    *,
    cv: float | None = None,
    mode: Literal["coupled", "kinetics"] = "coupled",
    o2_diffusing_conductance: float = 0.25,
    co2_diffusing_conductance: float = 5.0,
    pco2_arterial: float | None = None,
    pco2_tissue: float = 46.0,
    respiratory_quotient: float | None = None,
    bohr_effect: bool = True,
    haldane_effect: bool = True,
    model: Literal["dash", "hill"] = "dash",
    p50: float = STANDARD_P50,
    hill_n: float = STANDARD_HILL_N,
    state: PhysiologicalState | None = None,
    resistance: OffloadingResistanceParams | None = None,
    hct_mtc_scaling: bool = False,
    hufner: float = HUFNER_CONSTANT,
    o2_solubility: float = O2_SOLUBILITY_PLASMA,
    n_quad: int = 32,
) -> CTHResult:
    """Simulate microvascular O2 extraction under Gamma transit-time heterogeneity.

    Integrates Jespersen & Østergaard (2012) Gamma-distributed capillary transit
    times via a single-trajectory dense-output solve of the autonomous capillary
    ODE combined with Gauss-Legendre quantile quadrature.

    Parameters
    ----------
    po2_arterial : float, default=100.0
        Arterial inlet PO2 in ``mmHg`` (must be > 0).
    po2_tissue : float, default=20.0
        Mean tissue sink PO2 in ``mmHg`` (``0 <= po2_tissue <= po2_arterial``).
    mtt_s : float, default=0.75
        Mean capillary transit time in seconds (``s``; must be > 0).
    cth_s : float, optional
        Capillary transit-time heterogeneity (SD) in seconds (``s``; must be >= 0).
        Defaults to ``0.25 s`` if both ``cth_s`` and ``cv`` are omitted. Mutually
        exclusive with ``cv``.
    cv : float, optional
        Coefficient of variation ``cth_s / mtt_s`` (dimensionless; must be >= 0).
        Mutually exclusive with ``cth_s``.
    mode : {"coupled", "kinetics"}, default="coupled"
        Capillary physics backend: ``"coupled"`` (full Bohr-Haldane O2-CO2-pH
        system) or ``"kinetics"`` (fast single-gas O2 offloading).
    o2_diffusing_conductance : float, default=0.25
        Baseline O2 diffusing conductance in ``(mL O2 / dL blood) / (s * mmHg)``.
    co2_diffusing_conductance : float, default=5.0
        Baseline CO2 diffusing conductance in ``(mL CO2 / dL blood) / (s * mmHg)``
        (used when ``mode="coupled"``).
    pco2_arterial : float, optional
        Arterial inlet PCO2 in ``mmHg`` (defaults to ``state.pco2`` or 40.0).
    pco2_tissue : float, default=46.0
        Tissue sink PCO2 in ``mmHg`` (used when ``mode="coupled"``).
    respiratory_quotient : float, optional
        Optional fixed capillary RQ overriding diffusive CO2 driving in
        ``mode="coupled"``.
    bohr_effect : bool, default=True
        Enable dynamic Bohr shifts in ``mode="coupled"``.
    haldane_effect : bool, default=True
        Enable dynamic Haldane shifts in ``mode="coupled"``.
    model : {"dash", "hill"}, default="dash"
        ODC model used when ``mode="kinetics"``.
    p50 : float, default=26.8
        Hill P50 in ``mmHg`` when ``mode="kinetics"`` and ``model="hill"``.
    hill_n : float, default=2.7
        Hill exponent when ``mode="kinetics"`` and ``model="hill"``.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle.
    resistance : OffloadingResistanceParams, optional
        Optional intracapillary offloading resistance parameters.
    hct_mtc_scaling : bool, default=False
        Apply Stievano (2026) Hct-dependent MTC scaling using ``resistance.hct``
        or ``state.hct``.
    hufner : float, default=1.34
        Hufner's constant in ``mL O2 / g Hb`` (must be > 0).
    o2_solubility : float, default=0.0031
        Plasma O2 solubility in ``mL O2 / dL blood / mmHg`` (must be > 0).
    n_quad : int, default=32
        Number of Gauss-Legendre quantile quadrature nodes (must be >= 4).

    Returns
    -------
    CTHResult
        Frozen result bundle containing flow-weighted OER, homogeneous limit OER,
        extraction penalty, bed-average capillary SO2, mixed-venous PvO2/SvO2,
        and quadrature node arrays.
    """
    mtt = _validate_finite_scalar("mtt_s", mtt_s, min_val=0.0, strict_min=True)
    if cth_s is not None and cv is not None:
        raise ValueError("Pass either 'cth_s' or 'cv', not both.")
    if cth_s is not None:
        cth = _validate_finite_scalar("cth_s", cth_s, min_val=0.0)
        cv_val = cth / mtt
    elif cv is not None:
        cv_val = _validate_finite_scalar("cv", cv, min_val=0.0)
        cth = cv_val * mtt
    else:
        cth = 0.25
        cv_val = cth / mtt

    if mode not in ("coupled", "kinetics"):
        raise ValueError(f"mode must be 'coupled' or 'kinetics', got {mode!r}.")
    if (
        isinstance(n_quad, bool)
        or not isinstance(n_quad, (int, np.integer))
        or n_quad < 4
    ):
        raise ValueError(f"n_quad must be an integer >= 4, got {n_quad!r}.")

    pco2_art = (
        (state.pco2 if state is not None else STANDARD_PCO2)
        if pco2_arterial is None
        else pco2_arterial
    )

    if mode == "coupled":
        _validate_coupled_inputs(
            po2_arterial=po2_arterial,
            po2_tissue=po2_tissue,
            pco2_art=pco2_art,
            pco2_tissue=pco2_tissue,
            transit_time_s=mtt,
            o2_diffusing_conductance=o2_diffusing_conductance,
            co2_diffusing_conductance=co2_diffusing_conductance,
            respiratory_quotient=respiratory_quotient,
            hufner=hufner,
            o2_solubility=o2_solubility,
            n_points=101,
        )
    else:
        _validate_finite_scalar(
            "po2_arterial", po2_arterial, min_val=0.0, strict_min=True
        )
        _validate_finite_scalar("po2_tissue", po2_tissue, min_val=0.0)
        if po2_arterial < po2_tissue:
            raise ValueError("po2_arterial must be >= po2_tissue.")
        _validate_finite_scalar(
            "o2_diffusing_conductance", o2_diffusing_conductance, min_val=0.0
        )
        if model not in ("dash", "hill"):
            raise ValueError(f"model must be 'dash' or 'hill', got {model!r}.")
        _validate_finite_scalar("p50", p50, min_val=0.0, strict_min=True)
        _validate_finite_scalar("hill_n", hill_n, min_val=0.0, strict_min=True)
        _validate_finite_scalar("hufner", hufner, min_val=0.0, strict_min=True)
        _validate_finite_scalar(
            "o2_solubility", o2_solubility, min_val=0.0, strict_min=True
        )

    # Homogeneous limit: converge cleanly to single-capillary solution at MTT
    if cth == 0.0 or cv_val < 1e-6:
        if mode == "coupled":
            homo = simulate_coupled_capillary(
                po2_arterial=po2_arterial,
                po2_tissue=po2_tissue,
                pco2_arterial=pco2_art,
                pco2_tissue=pco2_tissue,
                transit_time_s=mtt,
                o2_diffusing_conductance=o2_diffusing_conductance,
                co2_diffusing_conductance=co2_diffusing_conductance,
                respiratory_quotient=respiratory_quotient,
                state=state,
                bohr_effect=bohr_effect,
                haldane_effect=haldane_effect,
                hufner=hufner,
                o2_solubility=o2_solubility,
                resistance=resistance,
                hct_mtc_scaling=hct_mtc_scaling,
            )
            ca_o2 = float(homo.o2_content_ml_dl[0])
            cv_o2 = float(homo.o2_content_ml_dl[-1])
            oer_h = float(homo.o2_extraction_ratio)
        else:
            homo_k = simulate_capillary_offloading(
                po2_arterial=po2_arterial,
                po2_tissue=po2_tissue,
                transit_time_s=mtt,
                diffusing_conductance=o2_diffusing_conductance,
                model=model,
                state=state,
                p50=p50,
                hill_n=hill_n,
                hufner=hufner,
                solubility=o2_solubility,
                resistance=resistance,
                hct_mtc_scaling=hct_mtc_scaling,
            )
            homo = homo_k
            ca_o2 = float(homo_k.co2_ml_dl[0])
            cv_o2 = float(homo_k.co2_ml_dl[-1])
            oer_h = float(homo_k.extraction_ratio)

        mean_cap_so2 = float(_trapezoid(homo.so2, homo.fractional_distance))
        pv_o2 = float(homo.po2_mmhg[-1])
        sv_o2 = float(homo.so2[-1])
        unloaded = float(ca_o2 - cv_o2)

        return CTHResult(
            mtt_s=mtt,
            cth_s=cth,
            cv=cv_val,
            gamma_alpha=math.inf,
            gamma_beta=math.inf,
            tau_nodes_s=np.array([mtt], dtype=np.float64),
            weights=np.array([1.0], dtype=np.float64),
            pdf_values=np.array([math.inf], dtype=np.float64),
            exit_po2_mmhg=np.array([pv_o2], dtype=np.float64),
            exit_so2=np.array([sv_o2], dtype=np.float64),
            exit_co2_ml_dl=np.array([cv_o2], dtype=np.float64),
            exit_oer=np.array([oer_h], dtype=np.float64),
            arterial_so2=float(homo.so2[0]),
            mean_capillary_so2=mean_cap_so2,
            ca_o2_ml_dl=ca_o2,
            cv_o2_ml_dl=cv_o2,
            pv_o2_mmhg=pv_o2,
            sv_o2=sv_o2,
            o2_unloaded_ml_dl=unloaded,
            oer_effective=oer_h,
            oer_homogeneous=oer_h,
            extraction_penalty=0.0,
            relative_extraction_penalty_pct=0.0,
            mode=mode,
        )

    # Heterogeneous Gamma CTH quadrature nodes (Gauss-Legendre on quantile u in (0, 1))
    alpha = (mtt / cth) ** 2
    beta = mtt / (cth ** 2)
    scale = (cth ** 2) / mtt

    x_leg, w_leg = np.polynomial.legendre.leggauss(int(n_quad))
    u_quad = 0.5 * (1.0 + x_leg)
    weights = np.asarray(0.5 * w_leg, dtype=np.float64)
    tau_nodes = np.maximum(
        np.asarray(gamma_dist.ppf(u_quad, a=alpha, scale=scale), dtype=np.float64),
        1e-9,
    )
    pdf_values = np.asarray(
        gamma_dist.pdf(tau_nodes, a=alpha, scale=scale), dtype=np.float64
    )

    t_max = max(float(tau_nodes[-1]), mtt)
    hct = state.hct if state is not None else STANDARD_HCT
    d_o2_eff = resolve_conductance_with_resistance(
        float(o2_diffusing_conductance),
        resistance=resistance,
        hct_mtc_scaling=hct_mtc_scaling,
        state_hct=hct,
    )

    ph_art = state.ph_plasma if state is not None else STANDARD_PH_PLASMA
    bpg_mm = state.bpg_mm if state is not None else STANDARD_BPG_MM
    temp_c = state.temp_c if state is not None else STANDARD_TEMP_C
    hb_total = state.hb_g_dl if state is not None else STANDARD_HB_G_DL
    hb_func = state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL

    t_grid_base = np.linspace(0.0, t_max, max(401, 8 * int(n_quad)), dtype=np.float64)
    t_grid = np.unique(np.concatenate(([0.0, mtt], t_grid_base, tau_nodes)))

    if mode == "coupled":
        sol = _solve_coupled_ivp(
            po2_arterial=po2_arterial,
            po2_tissue=po2_tissue,
            pco2_art=pco2_art,
            pco2_tissue=pco2_tissue,
            t_end_s=t_max,
            d_o2_eff=d_o2_eff,
            co2_diffusing_conductance=co2_diffusing_conductance,
            respiratory_quotient=respiratory_quotient,
            state=state,
            bohr_effect=bohr_effect,
            haldane_effect=haldane_effect,
            hufner=hufner,
            o2_solubility=o2_solubility,
            dense_output=True,
        )
        y_nodes = sol.sol(tau_nodes)
        profs_nodes = _postprocess_coupled_profiles(
            t_eval=tau_nodes,
            po2_raw=y_nodes[0],
            pco2_raw=y_nodes[1],
            po2_arterial=po2_arterial,
            pco2_art=pco2_art,
            state=state,
            bohr_effect=bohr_effect,
            haldane_effect=haldane_effect,
            hufner=hufner,
            o2_solubility=o2_solubility,
        )
        y_zero_mtt = sol.sol(np.array([0.0, mtt], dtype=np.float64))
        profs_zm = _postprocess_coupled_profiles(
            t_eval=np.array([0.0, mtt], dtype=np.float64),
            po2_raw=y_zero_mtt[0],
            pco2_raw=y_zero_mtt[1],
            po2_arterial=po2_arterial,
            pco2_art=pco2_art,
            state=state,
            bohr_effect=bohr_effect,
            haldane_effect=haldane_effect,
            hufner=hufner,
            o2_solubility=o2_solubility,
        )
        y_grid = sol.sol(t_grid)
        so2_grid = _postprocess_coupled_profiles(
            t_eval=t_grid,
            po2_raw=y_grid[0],
            pco2_raw=y_grid[1],
            po2_arterial=po2_arterial,
            pco2_art=pco2_art,
            state=state,
            bohr_effect=bohr_effect,
            haldane_effect=haldane_effect,
            hufner=hufner,
            o2_solubility=o2_solubility,
        )["so2"]

        exit_po2 = profs_nodes["po2_mmhg"]
        exit_so2 = profs_nodes["so2"]
        exit_co2 = profs_nodes["o2_content_ml_dl"]
        exit_pco2 = profs_nodes["pco2_mmhg"]

        art_so2 = float(profs_zm["so2"][0])
        ca_o2 = float(profs_zm["o2_content_ml_dl"][0])
        co2_mtt = float(profs_zm["o2_content_ml_dl"][1])

        pco2_mix = float(np.sum(weights * exit_pco2))

        def mixed_so2_of_p(p: float) -> float:
            ph_loc = float(
                solve_blood_ph(
                    pco2_mix,
                    p if haldane_effect else po2_arterial,
                    pco2_ref=pco2_art,
                    po2_ref=po2_arterial,
                    ph_ref=ph_art,
                    bpg_mm=bpg_mm,
                    temp_c=temp_c,
                    hb_g_dl=hb_total,
                    hct=hct,
                    state=state,
                    haldane_coupled=haldane_effect,
                )
            )
            return float(
                so2_dash(
                    p,
                    ph=ph_loc if bohr_effect else ph_art,
                    pco2=pco2_mix if bohr_effect else pco2_art,
                    bpg_mm=bpg_mm,
                    temp_c=temp_c,
                )
            )

        def mixed_co2_of_p(p: float) -> float:
            return float(
                blood_oxygen_content(
                    p,
                    mixed_so2_of_p(p),
                    hb_g_dl=hb_func,
                    hufner=hufner,
                    solubility=o2_solubility,
                )
            )

    else:
        sol = _solve_kinetics_ivp(
            po2_arterial=po2_arterial,
            po2_tissue=po2_tissue,
            t_end_s=t_max,
            d_eff=d_o2_eff,
            model=model,
            state=state,
            p50=p50,
            hill_n=hill_n,
            hufner=hufner,
            solubility=o2_solubility,
            dense_output=True,
        )

        def eval_so2_arr(p_arr: NDArray[np.float64]) -> NDArray[np.float64]:
            if model == "dash":
                return np.asarray(so2_dash(p_arr, state=state), dtype=np.float64)
            return np.asarray(
                so2_hill(p_arr, p50=p50, n=hill_n), dtype=np.float64
            )

        exit_po2 = np.maximum(np.asarray(sol.sol(tau_nodes)[0], dtype=np.float64), 0.0)
        exit_so2 = eval_so2_arr(exit_po2)
        exit_co2 = np.asarray(
            blood_oxygen_content(
                exit_po2,
                exit_so2,
                hb_g_dl=hb_total,
                hufner=hufner,
                solubility=o2_solubility,
            ),
            dtype=np.float64,
        )

        p_zm = np.maximum(
            np.asarray(
                sol.sol(np.array([0.0, mtt], dtype=np.float64))[0], dtype=np.float64
            ),
            0.0,
        )
        so2_zm = eval_so2_arr(p_zm)
        co2_zm = np.asarray(
            blood_oxygen_content(
                p_zm,
                so2_zm,
                hb_g_dl=hb_total,
                hufner=hufner,
                solubility=o2_solubility,
            ),
            dtype=np.float64,
        )
        art_so2 = float(so2_zm[0])
        ca_o2 = float(co2_zm[0])
        co2_mtt = float(co2_zm[1])

        p_grid = np.maximum(np.asarray(sol.sol(t_grid)[0], dtype=np.float64), 0.0)
        so2_grid = eval_so2_arr(p_grid)

        def mixed_so2_of_p(p: float) -> float:
            if model == "dash":
                return float(so2_dash(p, state=state))
            return float(so2_hill(p, p50=p50, n=hill_n))

        def mixed_co2_of_p(p: float) -> float:
            return float(
                blood_oxygen_content(
                    p,
                    mixed_so2_of_p(p),
                    hb_g_dl=hb_total,
                    hufner=hufner,
                    solubility=o2_solubility,
                )
            )

    exit_oer = np.asarray(
        (ca_o2 - exit_co2) / ca_o2 if ca_o2 > 0.0 else np.zeros_like(exit_co2),
        dtype=np.float64,
    )
    cv_o2 = float(np.sum(weights * exit_co2))
    o2_unloaded = float(ca_o2 - cv_o2)
    oer_effective = float(o2_unloaded / ca_o2) if ca_o2 > 0.0 else 0.0
    oer_homogeneous = float((ca_o2 - co2_mtt) / ca_o2) if ca_o2 > 0.0 else 0.0
    penalty = float(oer_homogeneous - oer_effective)
    rel_penalty_pct = (
        float(100.0 * penalty / oer_homogeneous) if oer_homogeneous > 0.0 else 0.0
    )

    p_upper = max(float(po2_arterial), float(np.max(exit_po2)))
    pv_o2 = _invert_venous_po2(
        cv_o2,
        p_upper=p_upper,
        co2_upper=ca_o2,
        co2_of_p=mixed_co2_of_p,
    )
    sv_o2 = mixed_so2_of_p(pv_o2)

    # Volume-weighted bed-average capillary SO2:
    # sum(w_k * tau_k * mean_SO2(tau_k)) / sum(w_k * tau_k)
    cum_so2 = cumulative_trapezoid(so2_grid, t_grid, initial=0.0)
    mean_so2_per_node = np.interp(tau_nodes, t_grid, cum_so2) / tau_nodes
    denom = float(np.sum(weights * tau_nodes))
    mean_cap_so2 = (
        float(np.sum(weights * tau_nodes * mean_so2_per_node) / denom)
        if denom > 0.0
        else art_so2
    )

    return CTHResult(
        mtt_s=mtt,
        cth_s=cth,
        cv=cv_val,
        gamma_alpha=float(alpha),
        gamma_beta=float(beta),
        tau_nodes_s=tau_nodes,
        weights=weights,
        pdf_values=pdf_values,
        exit_po2_mmhg=exit_po2,
        exit_so2=exit_so2,
        exit_co2_ml_dl=exit_co2,
        exit_oer=exit_oer,
        arterial_so2=art_so2,
        mean_capillary_so2=mean_cap_so2,
        ca_o2_ml_dl=ca_o2,
        cv_o2_ml_dl=cv_o2,
        pv_o2_mmhg=pv_o2,
        sv_o2=sv_o2,
        o2_unloaded_ml_dl=o2_unloaded,
        oer_effective=oer_effective,
        oer_homogeneous=oer_homogeneous,
        extraction_penalty=penalty,
        relative_extraction_penalty_pct=rel_penalty_pct,
        mode=mode,
    )


__all__ = [
    "CTHResult",
    "gamma_transit_time_pdf",
    "simulate_cth",
]
