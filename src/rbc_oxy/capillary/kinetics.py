"""Dynamic microvascular capillary O2 offloading kinetics via ODE integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_ARTERIAL_PO2,
    STANDARD_HB_G_DL,
    STANDARD_HILL_N,
    STANDARD_P50,
    PhysiologicalState,
)
from rbc_oxy.saturation.dash import so2_dash
from rbc_oxy.saturation.hill import so2_hill
from rbc_oxy.transport.capacity import blood_oxygen_content


@dataclass(frozen=True)
class CapillaryProfileResult:
    """Result bundle from a dynamic capillary O2 offloading simulation.

    Attributes
    ----------
    time_s : numpy.ndarray
        Time points along the capillary transit in seconds.
    fractional_distance : numpy.ndarray
        Normalized capillary position ``time_s / transit_time_s`` in [0, 1].
    po2_mmhg : numpy.ndarray
        Capillary blood PO2 profile in mmHg.
    so2 : numpy.ndarray
        Hemoglobin oxygen saturation profile (fraction in [0, 1]).
    co2_ml_dl : numpy.ndarray
        Total blood oxygen content profile in mL O2 / dL blood.
    o2_unloaded_ml_dl : float
        Total oxygen unloaded across the capillary (``co2[0] - co2[-1]``)
        in mL O2 / dL blood.
    extraction_ratio : float
        Fractional oxygen extraction ``o2_unloaded_ml_dl / co2[0]``.
    transit_time_s : float
        Total capillary transit duration in seconds.
    model : str
        Dissociation model used (``"dash"`` or ``"hill"``).
    """

    time_s: NDArray[np.float64]
    fractional_distance: NDArray[np.float64]
    po2_mmhg: NDArray[np.float64]
    so2: NDArray[np.float64]
    co2_ml_dl: NDArray[np.float64]
    o2_unloaded_ml_dl: float
    extraction_ratio: float
    transit_time_s: float
    model: str


def simulate_capillary_offloading(
    po2_arterial: float = STANDARD_ARTERIAL_PO2,
    po2_tissue: float = 20.0,
    transit_time_s: float = 0.75,
    diffusing_conductance: float = 0.25,
    *,
    model: Literal["dash", "hill"] = "dash",
    state: PhysiologicalState | None = None,
    p50: float = STANDARD_P50,
    hill_n: float = STANDARD_HILL_N,
    hufner: float = HUFNER_CONSTANT,
    solubility: float = O2_SOLUBILITY_PLASMA,
    n_points: int = 101,
) -> CapillaryProfileResult:
    """Simulate dynamic capillary O2 unloading along an erythrocyte transit path.

    Integrates the coupled microvascular O2 mass-balance ODE:

    .. math::

        \\frac{dC_{\\text{O}_2}}{dt} = -D_{\\text{O}_2}
        \\left(P_{\\text{O}_2}(t) - P_{\\text{O}_2,\\text{tissue}}\\right),
        \\qquad
        \\frac{dP_{\\text{O}_2}}{dt} =
        \\frac{-D_{\\text{O}_2}
        \\left(P_{\\text{O}_2} - P_{\\text{O}_2,\\text{tissue}}\\right)}
        {\\beta(P_{\\text{O}_2})}

    where :math:`\\beta(P_{\\text{O}_2}) = dC_{\\text{O}_2} / dP_{\\text{O}_2}` is the
    local effective blood O2 capacitance evaluated from the selected ODC model.

    Parameters
    ----------
    po2_arterial : float, default=100.0
        Arterial inlet oxygen partial pressure in mmHg (must be > 0).
    po2_tissue : float, default=20.0
        Mean tissue/mitochondrial sink PO2 in mmHg (0 <= po2_tissue <= po2_arterial).
    transit_time_s : float, default=0.75
        Capillary erythrocyte transit time in seconds (must be > 0).
    diffusing_conductance : float, default=0.25
        Effective microvascular O2 diffusing conductance in
        (mL O2 / dL blood) / (s * mmHg) (must be >= 0).
    model : {"dash", "hill"}, default="dash"
        Oxygen dissociation curve model used to evaluate local saturation and
        capacitance.
    state : PhysiologicalState, optional
        Physiological state bundle (used for ``hb_g_dl`` and, when ``model="dash"``,
        allosteric modulators ``ph_plasma``, ``pco2``, ``temp_c``, ``bpg_mm``).
    p50 : float, default=26.8
        P50 in mmHg used when ``model="hill"`` (must be > 0).
    hill_n : float, default=2.7
        Hill cooperativity coefficient used when ``model="hill"`` (must be > 0).
    hufner : float, default=1.34
        Hufner's constant in mL O2 / g Hb (must be > 0).
    solubility : float, default=0.0031
        Bunsen O2 solubility in mL O2 / dL blood / mmHg (must be > 0).
    n_points : int, default=101
        Number of evaluation points along the capillary profile (must be >= 2).

    Returns
    -------
    CapillaryProfileResult
        Frozen result object containing time, fractional distance, PO2, SO2,
        CO2 profiles, unloaded O2, and extraction ratio.
    """
    if po2_arterial <= 0.0:
        raise ValueError("po2_arterial must be strictly positive (> 0 mmHg).")
    if po2_tissue < 0.0:
        raise ValueError("po2_tissue must be non-negative (>= 0 mmHg).")
    if po2_arterial < po2_tissue:
        raise ValueError("po2_arterial must be >= po2_tissue.")
    if transit_time_s <= 0.0:
        raise ValueError("transit_time_s must be strictly positive (> 0 s).")
    if diffusing_conductance < 0.0:
        raise ValueError("diffusing_conductance must be non-negative (>= 0).")
    if model not in ("dash", "hill"):
        raise ValueError(f"model must be 'dash' or 'hill', got {model!r}.")
    if p50 <= 0.0:
        raise ValueError("p50 must be strictly positive (> 0 mmHg).")
    if hill_n <= 0.0:
        raise ValueError("hill_n must be strictly positive (> 0).")
    if hufner <= 0.0:
        raise ValueError("hufner must be strictly positive (> 0).")
    if solubility <= 0.0:
        raise ValueError("solubility must be strictly positive (> 0).")
    if n_points < 2:
        raise ValueError("n_points must be >= 2.")

    hb_g_dl = state.hb_g_dl if state is not None else STANDARD_HB_G_DL

    def so2_scalar(p: float) -> float:
        p_safe = max(p, 0.0)
        if model == "dash":
            return float(so2_dash(p_safe, state=state))
        return float(so2_hill(p_safe, p50=p50, n=hill_n))

    def capacitance(p: float) -> float:
        eps = max(1e-5 * p, 1e-6)
        p_lo = max(p - eps, 0.0)
        p_hi = p + eps
        dso2_dp = (so2_scalar(p_hi) - so2_scalar(p_lo)) / (p_hi - p_lo)
        return hb_g_dl * hufner * dso2_dp + solubility

    def rhs(_t: float, y: NDArray[np.float64]) -> list[float]:
        p = max(float(y[0]), 0.0)
        driving = max(p - po2_tissue, 0.0)
        if driving == 0.0 or diffusing_conductance == 0.0:
            return [0.0]
        return [-(diffusing_conductance * driving) / capacitance(p)]

    t_eval = np.linspace(0.0, float(transit_time_s), n_points, dtype=np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, float(transit_time_s)),
        [float(po2_arterial)],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Capillary ODE integration failed: {sol.message}")

    po2_prof = np.maximum(np.asarray(sol.y[0], dtype=np.float64), 0.0)
    if model == "dash":
        so2_prof = np.asarray(so2_dash(po2_prof, state=state), dtype=np.float64)
    else:
        so2_prof = np.asarray(
            so2_hill(po2_prof, p50=p50, n=hill_n), dtype=np.float64
        )

    co2_prof = np.asarray(
        blood_oxygen_content(
            po2_prof,
            so2_prof,
            hb_g_dl=hb_g_dl,
            hufner=hufner,
            solubility=solubility,
        ),
        dtype=np.float64,
    )

    o2_unloaded = float(co2_prof[0] - co2_prof[-1])
    extraction = float(o2_unloaded / co2_prof[0]) if co2_prof[0] > 0.0 else 0.0

    return CapillaryProfileResult(
        time_s=t_eval,
        fractional_distance=t_eval / float(transit_time_s),
        po2_mmhg=po2_prof,
        so2=so2_prof,
        co2_ml_dl=co2_prof,
        o2_unloaded_ml_dl=o2_unloaded,
        extraction_ratio=extraction,
        transit_time_s=float(transit_time_s),
        model=model,
    )
