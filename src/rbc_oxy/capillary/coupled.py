"""Coupled O2-CO2-pH microvascular capillary transit model.

Integrates simultaneous capillary O2 unloading and CO2 loading with dynamic
intravascular plasma pH (Van Slyke / Siggaard-Andersen closed buffer with
Haldane oxylabile H+ exchange), dynamic Bohr P50 shifts, and Dash et al.
(2016) HbO2 / HbCO2 equilibrium.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from rbc_oxy.capillary.resistance import (
    OffloadingResistanceParams,
    resolve_conductance_with_resistance,
)
from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_ARTERIAL_PO2,
    STANDARD_BPG_MM,
    STANDARD_HB_G_DL,
    STANDARD_HCT,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_TEMP_C,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import p50_dash, so2_dash
from rbc_oxy.transport.capacity import blood_oxygen_content
from rbc_oxy.transport.co2 import (
    blood_co2_content_dash,
    shbco2_dash,
    solve_blood_ph,
)


@dataclass(frozen=True)
class CoupledCapillaryResult:
    """Result bundle from a coupled O2-CO2-pH capillary transit simulation.

    Attributes
    ----------
    time_s : numpy.ndarray
        Time points along the capillary transit in seconds.
    fractional_distance : numpy.ndarray
        Normalized capillary position ``time_s / transit_time_s`` (dimensionless
        in [0, 1]).
    po2_mmhg : numpy.ndarray
        Capillary blood oxygen partial pressure profile in mmHg.
    pco2_mmhg : numpy.ndarray
        Capillary blood carbon dioxide partial pressure profile in mmHg.
    ph_plasma : numpy.ndarray
        Capillary plasma pH profile (dimensionless).
    p50_mmhg : numpy.ndarray
        Local hemoglobin P50 profile in mmHg.
    so2 : numpy.ndarray
        Hemoglobin oxygen saturation profile (fraction in [0, 1]).
    shbco2 : numpy.ndarray
        Hemoglobin carbamino-CO2 saturation profile (fraction in [0, 1]).
    o2_content_ml_dl : numpy.ndarray
        Total blood O2 content profile in mL O2 / dL blood.
    co2_content_ml_dl : numpy.ndarray
        Total blood CO2 content profile in mL CO2 / dL blood.
    o2_unloaded_ml_dl : float
        Total O2 unloaded across the capillary (``o2_content[0] - o2_content[-1]``)
        in mL O2 / dL blood.
    co2_loaded_ml_dl : float
        Total CO2 loaded across the capillary (``co2_content[-1] - co2_content[0]``)
        in mL CO2 / dL blood.
    o2_extraction_ratio : float
        Fractional oxygen extraction ``o2_unloaded_ml_dl / o2_content[0]``
        (dimensionless in [0, 1]).
    respiratory_exchange_ratio : float
        Capillary respiratory exchange ratio ``co2_loaded_ml_dl / o2_unloaded_ml_dl``
        (dimensionless; ``0.0`` when ``o2_unloaded_ml_dl == 0.0``).
    transit_time_s : float
        Total capillary transit duration in seconds.
    bohr_effect : bool
        Whether dynamic Bohr shifts from PCO2 and plasma pH were enabled.
    haldane_effect : bool
        Whether Haldane O2-linked CO2/H+ coupling was enabled.
    """

    time_s: NDArray[np.float64]
    fractional_distance: NDArray[np.float64]
    po2_mmhg: NDArray[np.float64]
    pco2_mmhg: NDArray[np.float64]
    ph_plasma: NDArray[np.float64]
    p50_mmhg: NDArray[np.float64]
    so2: NDArray[np.float64]
    shbco2: NDArray[np.float64]
    o2_content_ml_dl: NDArray[np.float64]
    co2_content_ml_dl: NDArray[np.float64]
    o2_unloaded_ml_dl: float
    co2_loaded_ml_dl: float
    o2_extraction_ratio: float
    respiratory_exchange_ratio: float
    transit_time_s: float
    bohr_effect: bool
    haldane_effect: bool


def _validate_coupled_inputs(
    po2_arterial: float,
    po2_tissue: float,
    pco2_art: float,
    pco2_tissue: float,
    transit_time_s: float,
    o2_diffusing_conductance: float,
    co2_diffusing_conductance: float,
    respiratory_quotient: float | None,
    hufner: float,
    o2_solubility: float,
    n_points: int,
) -> None:
    """Validate scalar parameters for coupled capillary ODE integration."""
    if not math.isfinite(po2_arterial) or po2_arterial <= 0.0:
        raise ValueError(
            "po2_arterial must be finite and strictly positive (> 0 mmHg)."
        )
    if not math.isfinite(po2_tissue) or not (0.0 <= po2_tissue <= po2_arterial):
        raise ValueError(
            "po2_tissue must be finite and satisfy 0 <= po2_tissue <= po2_arterial."
        )
    if not math.isfinite(pco2_art) or pco2_art <= 0.0:
        raise ValueError(
            "pco2_arterial must be finite and strictly positive (> 0 mmHg)."
        )
    if respiratory_quotient is None:
        if not math.isfinite(pco2_tissue) or pco2_tissue < pco2_art:
            raise ValueError(
                "pco2_tissue must be finite and >= pco2_arterial in diffusive mode."
            )
    else:
        if not math.isfinite(respiratory_quotient) or respiratory_quotient < 0.0:
            raise ValueError(
                "respiratory_quotient must be finite and non-negative (>= 0)."
            )
    if not math.isfinite(transit_time_s) or transit_time_s <= 0.0:
        raise ValueError("transit_time_s must be finite and strictly positive (> 0 s).")
    if not math.isfinite(o2_diffusing_conductance) or o2_diffusing_conductance < 0.0:
        raise ValueError(
            "o2_diffusing_conductance must be finite and non-negative (>= 0)."
        )
    if not math.isfinite(co2_diffusing_conductance) or co2_diffusing_conductance < 0.0:
        raise ValueError(
            "co2_diffusing_conductance must be finite and non-negative (>= 0)."
        )
    if not math.isfinite(hufner) or hufner <= 0.0:
        raise ValueError(
            "hufner must be finite and strictly positive (> 0 mL O2/g Hb)."
        )
    if not math.isfinite(o2_solubility) or o2_solubility <= 0.0:
        raise ValueError(
            "o2_solubility must be finite and strictly positive (> 0 mL O2/dL/mmHg)."
        )
    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, (int, np.integer))
        or n_points < 2
    ):
        raise ValueError("n_points must be an integer >= 2.")


def _solve_coupled_ivp(
    *,
    po2_arterial: float,
    po2_tissue: float,
    pco2_art: float,
    pco2_tissue: float,
    t_end_s: float,
    d_o2_eff: float,
    co2_diffusing_conductance: float,
    respiratory_quotient: float | None,
    state: PhysiologicalState | None,
    bohr_effect: bool,
    haldane_effect: bool,
    hufner: float,
    o2_solubility: float,
    t_eval: NDArray[np.float64] | None = None,
    dense_output: bool = False,
):
    """Integrate the autonomous 2-variable coupled O2-CO2-pH capillary ODE."""
    ph_art = state.ph_plasma if state is not None else STANDARD_PH_PLASMA
    bpg_mm = state.bpg_mm if state is not None else STANDARD_BPG_MM
    temp_c = state.temp_c if state is not None else STANDARD_TEMP_C
    hb_total = state.hb_g_dl if state is not None else STANDARD_HB_G_DL
    hb_func = state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL
    hct = state.hct if state is not None else STANDARD_HCT

    def local_eq(po2: float, pco2: float) -> tuple[float, float, float]:
        po2_s = max(float(po2), 0.0)
        pco2_s = max(float(pco2), 1e-3)
        ph_loc = float(
            solve_blood_ph(
                pco2_s,
                po2_s if haldane_effect else po2_arterial,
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
        so2_loc = float(
            so2_dash(
                po2_s,
                ph=ph_loc if bohr_effect else ph_art,
                pco2=pco2_s if bohr_effect else pco2_art,
                bpg_mm=bpg_mm,
                temp_c=temp_c,
            )
        )
        o2_c = float(
            blood_oxygen_content(
                po2_s,
                so2_loc,
                hb_g_dl=hb_func,
                hufner=hufner,
                solubility=o2_solubility,
            )
        )
        co2_c = float(
            blood_co2_content_dash(
                pco2_s,
                po2=po2_s if haldane_effect else po2_arterial,
                ph=ph_loc,
                bpg_mm=bpg_mm,
                temp_c=temp_c,
                hb_g_dl=hb_total,
                hct=hct,
            ).total_co2
        )
        return ph_loc, o2_c, co2_c

    def rhs(_t: float, y: NDArray[np.float64]) -> list[float]:
        po2 = max(float(y[0]), 0.0)
        pco2 = max(float(y[1]), 1e-3)

        d_o2_dt = -d_o2_eff * max(po2 - po2_tissue, 0.0)
        d_co2_dt = (
            (-respiratory_quotient * d_o2_dt)
            if respiratory_quotient is not None
            else (co2_diffusing_conductance * max(pco2_tissue - pco2, 0.0))
        )

        if d_o2_dt == 0.0 and d_co2_dt == 0.0:
            return [0.0, 0.0]

        eps_o2 = max(1e-4 * po2, 1e-5)
        p_lo = max(po2 - eps_o2, 0.0)
        p_hi = po2 + eps_o2
        dp = p_hi - p_lo

        eps_co2 = max(1e-4 * pco2, 1e-5)
        c_lo = max(pco2 - eps_co2, 1e-4)
        c_hi = pco2 + eps_co2
        dc = c_hi - c_lo

        _, o2_p_lo, co2_p_lo = local_eq(p_lo, pco2)
        _, o2_p_hi, co2_p_hi = local_eq(p_hi, pco2)
        _, o2_c_lo, co2_c_lo = local_eq(po2, c_lo)
        _, o2_c_hi, co2_c_hi = local_eq(po2, c_hi)

        jac = np.array(
            [
                [(o2_p_hi - o2_p_lo) / dp, (o2_c_hi - o2_c_lo) / dc],
                [(co2_p_hi - co2_p_lo) / dp, (co2_c_hi - co2_c_lo) / dc],
            ],
            dtype=np.float64,
        )
        deriv = np.linalg.solve(
            jac, np.array([d_o2_dt, d_co2_dt], dtype=np.float64)
        )
        return [float(deriv[0]), float(deriv[1])]

    sol = solve_ivp(
        rhs,
        (0.0, float(t_end_s)),
        [float(po2_arterial), float(pco2_art)],
        t_eval=t_eval,
        dense_output=dense_output,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Coupled capillary ODE integration failed: {sol.message}")
    return sol


def _postprocess_coupled_profiles(
    *,
    t_eval: NDArray[np.float64],
    po2_raw: NDArray[np.float64],
    pco2_raw: NDArray[np.float64],
    po2_arterial: float,
    pco2_art: float,
    state: PhysiologicalState | None,
    bohr_effect: bool,
    haldane_effect: bool,
    hufner: float,
    o2_solubility: float,
) -> dict[str, NDArray[np.float64]]:
    """Evaluate coupled pH, P50, SO2, SHbCO2, and blood gas content along profiles."""
    ph_art = state.ph_plasma if state is not None else STANDARD_PH_PLASMA
    bpg_mm = state.bpg_mm if state is not None else STANDARD_BPG_MM
    temp_c = state.temp_c if state is not None else STANDARD_TEMP_C
    hb_total = state.hb_g_dl if state is not None else STANDARD_HB_G_DL
    hb_func = state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL
    hct = state.hct if state is not None else STANDARD_HCT

    po2_prof = np.maximum(np.asarray(po2_raw, dtype=np.float64), 0.0)
    pco2_prof = np.maximum(np.asarray(pco2_raw, dtype=np.float64), 1e-3)

    po2_for_haldane = (
        po2_prof if haldane_effect else np.full_like(po2_prof, float(po2_arterial))
    )
    ph_prof = np.asarray(
        solve_blood_ph(
            pco2_prof,
            po2_for_haldane,
            pco2_ref=float(pco2_art),
            po2_ref=float(po2_arterial),
            ph_ref=float(ph_art),
            bpg_mm=float(bpg_mm),
            temp_c=float(temp_c),
            hb_g_dl=float(hb_total),
            hct=float(hct),
            state=state,
            haldane_coupled=haldane_effect,
        ),
        dtype=np.float64,
    )

    ph_for_o2 = ph_prof if bohr_effect else np.full_like(ph_prof, float(ph_art))
    pco2_for_o2 = (
        pco2_prof if bohr_effect else np.full_like(pco2_prof, float(pco2_art))
    )

    p50_prof = np.asarray(
        p50_dash(
            ph=ph_for_o2,
            pco2=pco2_for_o2,
            bpg_mm=bpg_mm,
            temp_c=temp_c,
        ),
        dtype=np.float64,
    )
    so2_prof = np.asarray(
        so2_dash(
            po2_prof,
            ph=ph_for_o2,
            pco2=pco2_for_o2,
            bpg_mm=bpg_mm,
            temp_c=temp_c,
        ),
        dtype=np.float64,
    )
    shbco2_prof = np.asarray(
        shbco2_dash(
            pco2_prof,
            po2=po2_for_haldane,
            ph=ph_prof,
            bpg_mm=bpg_mm,
            temp_c=temp_c,
        ),
        dtype=np.float64,
    )
    o2_content_prof = np.asarray(
        blood_oxygen_content(
            po2_prof,
            so2_prof,
            hb_g_dl=hb_func,
            hufner=hufner,
            solubility=o2_solubility,
        ),
        dtype=np.float64,
    )
    co2_content_prof = np.asarray(
        blood_co2_content_dash(
            pco2_prof,
            po2=po2_for_haldane,
            ph=ph_prof,
            bpg_mm=bpg_mm,
            temp_c=temp_c,
            hb_g_dl=hb_total,
            hct=hct,
        ).total_co2,
        dtype=np.float64,
    )
    return {
        "time_s": t_eval,
        "po2_mmhg": po2_prof,
        "pco2_mmhg": pco2_prof,
        "ph_plasma": ph_prof,
        "p50_mmhg": p50_prof,
        "so2": so2_prof,
        "shbco2": shbco2_prof,
        "o2_content_ml_dl": o2_content_prof,
        "co2_content_ml_dl": co2_content_prof,
    }


def simulate_coupled_capillary(
    po2_arterial: float = STANDARD_ARTERIAL_PO2,
    po2_tissue: float = 20.0,
    pco2_arterial: float | None = None,
    pco2_tissue: float = 46.0,
    transit_time_s: float = 0.75,
    o2_diffusing_conductance: float = 0.25,
    co2_diffusing_conductance: float = 5.0,
    *,
    respiratory_quotient: float | None = None,
    state: PhysiologicalState | None = None,
    bohr_effect: bool = True,
    haldane_effect: bool = True,
    hufner: float = HUFNER_CONSTANT,
    o2_solubility: float = O2_SOLUBILITY_PLASMA,
    n_points: int = 101,
    resistance: OffloadingResistanceParams | None = None,
    hct_mtc_scaling: bool = False,
) -> CoupledCapillaryResult:
    """Simulate coupled capillary O2 unloading, CO2 loading, and pH dynamics.

    Integrates the coupled 2-variable mass-balance ODE system for
    ``[PO2(t), PCO2(t)]`` along erythrocyte capillary transit using the
    2x2 blood O2/CO2 capacitance Jacobian and closed-buffer Van Slyke plasma pH
    equilibrium.

    Parameters
    ----------
    po2_arterial : float, default=100.0
        Arterial inlet oxygen partial pressure in mmHg (must be > 0).
    po2_tissue : float, default=20.0
        Mean tissue sink PO2 in mmHg (``0 <= po2_tissue <= po2_arterial``).
    pco2_arterial : float, optional
        Arterial inlet CO2 partial pressure in mmHg (defaults to ``state.pco2``
        or 40.0 mmHg).
    pco2_tissue : float, default=46.0
        Tissue CO2 partial pressure in mmHg (must be ``>= pco2_arterial`` when
        ``respiratory_quotient is None``).
    transit_time_s : float, default=0.75
        Capillary erythrocyte transit duration in seconds (must be > 0).
    o2_diffusing_conductance : float, default=0.25
        Effective O2 diffusing conductance in (mL O2 / dL blood) / (s * mmHg).
    co2_diffusing_conductance : float, default=5.0
        Effective CO2 diffusing conductance in (mL CO2 / dL blood) / (s * mmHg).
    respiratory_quotient : float, optional
        If provided, imposes local metabolic CO2 flux
        ``dC_CO2/dt = -RQ * dC_O2/dt`` instead of diffusive CO2 driving.
    state : PhysiologicalState, optional
        Optional physiological parameter bundle.
    bohr_effect : bool, default=True
        If True, update Hb P50 dynamically with local plasma pH and PCO2.
    haldane_effect : bool, default=True
        If True, include O2-linked oxylabile H+ and carbamino-CO2 coupling.
    hufner : float, default=1.34
        Hufner's constant in mL O2 / g Hb (must be > 0).
    o2_solubility : float, default=0.0031
        Bunsen O2 solubility in mL O2 / dL blood / mmHg (must be > 0).
    n_points : int, default=101
        Number of evaluation points along the capillary profile (must be >= 2).
    resistance : OffloadingResistanceParams, optional
        Optional intracapillary O2 offloading resistance parameters. When omitted
        and ``hct_mtc_scaling=False``, ``o2_diffusing_conductance`` is used
        unmodified.
    hct_mtc_scaling : bool, default=False
        If True, apply Stievano (2026) Hct-dependent MTC scaling to
        ``o2_diffusing_conductance`` using ``resistance.hct`` or ``state.hct``.

    Returns
    -------
    CoupledCapillaryResult
        Frozen dataclass containing capillary PO2, PCO2, plasma pH, P50, SO2,
        SHbCO2, O2/CO2 content profiles, and integrated gas-exchange metrics.
    """
    pco2_art = (
        (state.pco2 if state is not None else STANDARD_PCO2)
        if pco2_arterial is None
        else pco2_arterial
    )
    hct = state.hct if state is not None else STANDARD_HCT

    _validate_coupled_inputs(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        pco2_art=pco2_art,
        pco2_tissue=pco2_tissue,
        transit_time_s=transit_time_s,
        o2_diffusing_conductance=o2_diffusing_conductance,
        co2_diffusing_conductance=co2_diffusing_conductance,
        respiratory_quotient=respiratory_quotient,
        hufner=hufner,
        o2_solubility=o2_solubility,
        n_points=n_points,
    )

    d_o2_eff = resolve_conductance_with_resistance(
        float(o2_diffusing_conductance),
        resistance=resistance,
        hct_mtc_scaling=hct_mtc_scaling,
        state_hct=hct,
    )

    t_eval = np.linspace(0.0, float(transit_time_s), int(n_points), dtype=np.float64)
    sol = _solve_coupled_ivp(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        pco2_art=pco2_art,
        pco2_tissue=pco2_tissue,
        t_end_s=float(transit_time_s),
        d_o2_eff=d_o2_eff,
        co2_diffusing_conductance=co2_diffusing_conductance,
        respiratory_quotient=respiratory_quotient,
        state=state,
        bohr_effect=bohr_effect,
        haldane_effect=haldane_effect,
        hufner=hufner,
        o2_solubility=o2_solubility,
        t_eval=t_eval,
        dense_output=False,
    )

    profs = _postprocess_coupled_profiles(
        t_eval=t_eval,
        po2_raw=sol.y[0],
        pco2_raw=sol.y[1],
        po2_arterial=po2_arterial,
        pco2_art=pco2_art,
        state=state,
        bohr_effect=bohr_effect,
        haldane_effect=haldane_effect,
        hufner=hufner,
        o2_solubility=o2_solubility,
    )

    o2_content_prof = profs["o2_content_ml_dl"]
    co2_content_prof = profs["co2_content_ml_dl"]
    o2_unloaded = float(o2_content_prof[0] - o2_content_prof[-1])
    co2_loaded = float(co2_content_prof[-1] - co2_content_prof[0])
    extraction = (
        float(o2_unloaded / o2_content_prof[0]) if o2_content_prof[0] > 0.0 else 0.0
    )
    rer = float(co2_loaded / o2_unloaded) if o2_unloaded != 0.0 else 0.0

    return CoupledCapillaryResult(
        time_s=t_eval,
        fractional_distance=t_eval / float(transit_time_s),
        po2_mmhg=profs["po2_mmhg"],
        pco2_mmhg=profs["pco2_mmhg"],
        ph_plasma=profs["ph_plasma"],
        p50_mmhg=profs["p50_mmhg"],
        so2=profs["so2"],
        shbco2=profs["shbco2"],
        o2_content_ml_dl=o2_content_prof,
        co2_content_ml_dl=co2_content_prof,
        o2_unloaded_ml_dl=o2_unloaded,
        co2_loaded_ml_dl=co2_loaded,
        o2_extraction_ratio=extraction,
        respiratory_exchange_ratio=rer,
        transit_time_s=float(transit_time_s),
        bohr_effect=bohr_effect,
        haldane_effect=haldane_effect,
    )
