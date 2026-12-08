"""Capillary transit time and dynamic microvascular O2 offloading models."""

from __future__ import annotations

from rbc_oxy.capillary.coupled import (
    CoupledCapillaryResult,
    simulate_coupled_capillary,
)
from rbc_oxy.capillary.cth import (
    CTHResult,
    gamma_transit_time_pdf,
    simulate_cth,
)
from rbc_oxy.capillary.kinetics import (
    CapillaryProfileResult,
    simulate_capillary_offloading,
)
from rbc_oxy.capillary.resistance import (
    FLOWSCORE_ATTRITION_THRESHOLD_S,
    STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    STANDARD_MEMBRANE_RESISTANCE_SHARE,
    STANDARD_RBC_RESISTANCE_FRACTION,
    STANDARD_TAU_OFFLOAD_S,
    STIEVANO_HCT_HALF,
    STIEVANO_HD_REF,
    STIEVANO_HT_REF,
    STIEVANO_MTC_REF,
    STIEVANO_MTC_ZERO_HCT,
    WATER_EQUIVALENT_PERMEABILITY_CM_S,
    OffloadingResistanceParams,
    capillary_mtc_hct,
    effective_diffusing_conductance,
    flowscore_offloading_resistance,
    hct_mtc_scaling_factor,
    membrane_offloading_resistance,
)
from rbc_oxy.capillary.transit_time import (
    capillary_cross_sectional_area,
    capillary_transit_time,
    transit_time_from_volume_flow,
)

__all__ = [
    "capillary_cross_sectional_area",
    "capillary_transit_time",
    "transit_time_from_volume_flow",
    "CapillaryProfileResult",
    "simulate_capillary_offloading",
    "CoupledCapillaryResult",
    "simulate_coupled_capillary",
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
    "CTHResult",
    "gamma_transit_time_pdf",
    "simulate_cth",
]
