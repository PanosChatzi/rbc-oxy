"""Physiological and physical constants for erythrocyte oxygen metabolism.

Default reference values correspond to standard normal human adult arterial
blood conditions used in Dash & Bassingthwaighte (2004, 2010) and reviewed in
Chatzinikolaou et al. (Acta Physiologica, 2024).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Standard Hemoglobin-Oxygen Dissociation Reference Constants
# ---------------------------------------------------------------------------

#: Standard human hemoglobin P50 (mmHg) at pH=7.4, PCO2=40 mmHg, T=37 C, 2,3-BPG=4.65 mM
STANDARD_P50: float = 26.8

#: Standard Hill cooperativity coefficient (dimensionless)
STANDARD_HILL_N: float = 2.7

#: Standard plasma pH (dimensionless)
STANDARD_PH_PLASMA: float = 7.4

#: Standard intracellular erythrocyte pH at plasma pH 7.4 (dimensionless)
STANDARD_PH_RBC: float = 7.24

#: Standard partial pressure of carbon dioxide (mmHg)
STANDARD_PCO2: float = 40.0

#: Standard body temperature (degrees Celsius)
STANDARD_TEMP_C: float = 37.0

#: Standard intracellular 2,3-bisphosphoglycerate concentration (mM)
#: Dash & Bassingthwaighte (2004, 2010) standard reference value
STANDARD_BPG_MM: float = 4.65

#: Standard Gibbs-Donnan ratio across the erythrocyte membrane at plasma pH 7.4
DONNAN_RATIO_STD: float = 0.69

# ---------------------------------------------------------------------------
# Blood Oxygen Transport & Gas Solubility Constants
# ---------------------------------------------------------------------------

#: Hüfner's constant (mL O2 bound per g of functional hemoglobin, clinical standard)
HUFNER_CONSTANT: float = 1.34

#: Theoretical maximum Hüfner's constant (mL O2 per g pure hemoglobin)
HUFNER_CONSTANT_THEORETICAL: float = 1.39

#: Bunsen solubility coefficient of O2 in plasma at 37 C (mL O2 / dL blood / mmHg)
O2_SOLUBILITY_PLASMA: float = 0.0031

#: Molar O2 solubility in blood water at 37 C (M / mmHg; Dash & Bassingthwaighte)
O2_SOLUBILITY_MOL: float = 1.46e-6

#: Standard hemoglobin concentration (g/dL)
STANDARD_HB_G_DL: float = 15.0

#: Standard hematocrit (volume fraction, 0-1)
STANDARD_HCT: float = 0.45

#: Standard arterial PO2 (mmHg)
STANDARD_ARTERIAL_PO2: float = 100.0

#: Standard mixed venous PO2 (mmHg)
STANDARD_VENOUS_PO2: float = 40.0

# ---------------------------------------------------------------------------
# Dyshemoglobin & Hemoglobin Variant Constants
# ---------------------------------------------------------------------------

#: Standard human fetal hemoglobin P50 (mmHg) at pH=7.4, PCO2=40 mmHg, T=37 C
STANDARD_HBF_P50: float = 19.0

#: Relative 2,3-BPG allosteric sensitivity of HbF vs HbA (dimensionless)
HBF_BPG_SENSITIVITY_FACTOR: float = 0.25

#: Exponential P50 left-shift coefficient for COHb
#: (dimensionless; Roughton & Darling 1944 / Okada et al. 1976)
COHB_SHIFT_COEFF: float = 1.95

#: Exponential P50 left-shift coefficient for MetHb
#: (dimensionless; Darling & Roughton 1942 / Okada et al. 1976)
METHB_SHIFT_COEFF: float = 0.95


@dataclass(frozen=True)
class PhysiologicalState:
    """Immutable container for blood and erythrocyte physiological parameters.

    Parameters
    ----------
    ph_plasma : float, default=7.4
        Extracellular plasma pH (dimensionless).
    pco2 : float, default=40.0
        Partial pressure of carbon dioxide in mmHg.
    temp_c : float, default=37.0
        Blood temperature in degrees Celsius.
    bpg_mm : float, default=4.65
        Intracellular erythrocyte 2,3-BPG concentration in mM.
    hb_g_dl : float, default=15.0
        Total blood hemoglobin concentration in g/dL.
    hct : float, default=0.45
        Blood hematocrit as a fraction (0 < hct < 1, dimensionless).
    f_cohb : float, default=0.0
        Fraction of total hemoglobin present as carboxyhemoglobin (COHb) in [0, 1].
    f_methb : float, default=0.0
        Fraction of total hemoglobin present as methemoglobin (MetHb) in [0, 1].
    f_hbf : float, default=0.0
        Fraction of total hemoglobin present as fetal hemoglobin (HbF) in [0, 1].
    """

    ph_plasma: float = STANDARD_PH_PLASMA
    pco2: float = STANDARD_PCO2
    temp_c: float = STANDARD_TEMP_C
    bpg_mm: float = STANDARD_BPG_MM
    hb_g_dl: float = STANDARD_HB_G_DL
    hct: float = STANDARD_HCT
    f_cohb: float = 0.0
    f_methb: float = 0.0
    f_hbf: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.ph_plasma) or not (6.0 <= self.ph_plasma <= 8.5):
            raise ValueError(
                "ph_plasma must be finite and within physiological bounds [6.0, 8.5], "
                f"got {self.ph_plasma}"
            )
        if not math.isfinite(self.pco2) or self.pco2 < 0:
            raise ValueError(
                f"pco2 must be finite and non-negative, got {self.pco2}"
            )
        if not math.isfinite(self.temp_c) or not (0.0 < self.temp_c < 60.0):
            raise ValueError(
                "temp_c must be finite and within (0, 60) degrees Celsius, "
                f"got {self.temp_c}"
            )
        if not math.isfinite(self.bpg_mm) or self.bpg_mm < 0:
            raise ValueError(
                f"bpg_mm must be finite and non-negative, got {self.bpg_mm}"
            )
        if not math.isfinite(self.hb_g_dl) or self.hb_g_dl < 0:
            raise ValueError(
                f"hb_g_dl must be finite and non-negative, got {self.hb_g_dl}"
            )
        if not math.isfinite(self.hct) or not (0.0 < self.hct < 1.0):
            raise ValueError(f"hct must be finite and in (0, 1), got {self.hct}")

        for name, val in (
            ("f_cohb", self.f_cohb),
            ("f_methb", self.f_methb),
            ("f_hbf", self.f_hbf),
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"{name} must be finite and within [0.0, 1.0], got {val}"
                )

        total_variant_fraction = self.f_cohb + self.f_methb + self.f_hbf
        if total_variant_fraction > 1.0 + 1e-12:
            raise ValueError(
                "Sum of f_cohb + f_methb + f_hbf must not exceed 1.0, "
                f"got {total_variant_fraction}"
            )

    @property
    def f_hba(self) -> float:
        """Adult functional HbA fraction of total hemoglobin (dimensionless, [0, 1])."""
        return max(0.0, 1.0 - self.f_cohb - self.f_methb - self.f_hbf)

    @property
    def f_functional(self) -> float:
        """Reversible O2-capable Hb fraction HbA + HbF (dimensionless, [0, 1])."""
        return max(0.0, 1.0 - self.f_cohb - self.f_methb)

    @property
    def functional_hb_g_dl(self) -> float:
        """Functional O2-carrying hemoglobin concentration in g/dL."""
        return self.hb_g_dl * self.f_functional


#: Default resting physiological state
STANDARD_STATE: PhysiologicalState = PhysiologicalState()
