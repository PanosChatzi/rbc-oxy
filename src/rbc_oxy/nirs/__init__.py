"""Coupled hemoglobin + myoglobin NIRS forward models for skeletal muscle."""

from __future__ import annotations

from rbc_oxy.nirs.forward import (
    FiberTypeName,
    NIRSForwardResult,
    NIRSOpticalConfig,
    predict_nirs_from_capillary,
    predict_nirs_from_saturations,
)
from rbc_oxy.nirs.myoglobin import (
    FIBER_TYPE_PRESETS,
    HB_MONOMER_MW_G_MOL,
    MITO_PO2_HALF_DEMAND_MMHG,
    MYOGLOBIN_P50_MMHG,
    O2_MOLAR_VOLUME_ML_PER_MMOL,
    STANDARD_MB_CONC_UM,
    TISSUE_O2_SOLUBILITY,
    FiberTypePreset,
    myoglobin_oxygen_content,
    po2_myoglobin,
    so2_myoglobin,
)
from rbc_oxy.nirs.occlusion import (
    ArterialOcclusionNIRSResult,
    simulate_arterial_occlusion_nirs,
)

__all__ = [
    "MYOGLOBIN_P50_MMHG",
    "TISSUE_O2_SOLUBILITY",
    "MITO_PO2_HALF_DEMAND_MMHG",
    "O2_MOLAR_VOLUME_ML_PER_MMOL",
    "HB_MONOMER_MW_G_MOL",
    "STANDARD_MB_CONC_UM",
    "FiberTypeName",
    "FiberTypePreset",
    "FIBER_TYPE_PRESETS",
    "so2_myoglobin",
    "po2_myoglobin",
    "myoglobin_oxygen_content",
    "NIRSOpticalConfig",
    "NIRSForwardResult",
    "predict_nirs_from_saturations",
    "predict_nirs_from_capillary",
    "ArterialOcclusionNIRSResult",
    "simulate_arterial_occlusion_nirs",
]
