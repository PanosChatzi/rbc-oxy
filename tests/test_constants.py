"""Unit tests for physiological constants and PhysiologicalState."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from rbc_oxy.constants import (
    COHB_SHIFT_COEFF,
    HBF_BPG_SENSITIVITY_FACTOR,
    HUFNER_CONSTANT,
    METHB_SHIFT_COEFF,
    O2_SOLUBILITY_PLASMA,
    STANDARD_BPG_MM,
    STANDARD_HBF_P50,
    STANDARD_HILL_N,
    STANDARD_P50,
    STANDARD_PCO2,
    STANDARD_PH_PLASMA,
    STANDARD_STATE,
    STANDARD_TEMP_C,
    PhysiologicalState,
)


class TestConstants(unittest.TestCase):
    def test_standard_reference_values(self) -> None:
        self.assertAlmostEqual(STANDARD_P50, 26.8)
        self.assertAlmostEqual(STANDARD_HILL_N, 2.7)
        self.assertAlmostEqual(STANDARD_PH_PLASMA, 7.4)
        self.assertAlmostEqual(STANDARD_PCO2, 40.0)
        self.assertAlmostEqual(STANDARD_TEMP_C, 37.0)
        self.assertAlmostEqual(STANDARD_BPG_MM, 4.65)
        self.assertAlmostEqual(HUFNER_CONSTANT, 1.34)
        self.assertAlmostEqual(O2_SOLUBILITY_PLASMA, 0.0031)
        self.assertAlmostEqual(STANDARD_HBF_P50, 19.0)
        self.assertAlmostEqual(HBF_BPG_SENSITIVITY_FACTOR, 0.25)
        self.assertAlmostEqual(COHB_SHIFT_COEFF, 1.95)
        self.assertAlmostEqual(METHB_SHIFT_COEFF, 0.95)

    def test_standard_state_is_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            STANDARD_STATE.ph_plasma = 7.2  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            STANDARD_STATE.f_cohb = 0.1  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            STANDARD_STATE.f_methb = 0.1  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            STANDARD_STATE.f_hbf = 0.1  # type: ignore[misc]

    def test_dyshemoglobin_defaults_and_properties(self) -> None:
        # Positional backward compatibility preserved
        positional = PhysiologicalState(7.4, 40.0, 37.0, 4.65, 15.0, 0.45)
        self.assertEqual(positional.f_cohb, 0.0)
        self.assertEqual(positional.f_methb, 0.0)
        self.assertEqual(positional.f_hbf, 0.0)
        self.assertAlmostEqual(positional.f_hba, 1.0)
        self.assertAlmostEqual(positional.f_functional, 1.0)
        self.assertAlmostEqual(positional.functional_hb_g_dl, 15.0)

        # HbF remains functional O2-carrying Hb; COHb and MetHb reduce it
        mixed = PhysiologicalState(
            hb_g_dl=16.0, f_cohb=0.10, f_methb=0.05, f_hbf=0.25
        )
        self.assertAlmostEqual(mixed.f_hba, 0.60)
        self.assertAlmostEqual(mixed.f_functional, 0.85)
        self.assertAlmostEqual(mixed.functional_hb_g_dl, 13.6)

        # Pure neonatal HbF retains 100% functional O2 capacity
        neonate = PhysiologicalState(hb_g_dl=18.0, f_hbf=0.80)
        self.assertAlmostEqual(neonate.f_hba, 0.20)
        self.assertAlmostEqual(neonate.f_functional, 1.0)
        self.assertAlmostEqual(neonate.functional_hb_g_dl, 18.0)

        # Boundary sum == 1.0 is valid
        boundary = PhysiologicalState(f_cohb=0.4, f_methb=0.3, f_hbf=0.3)
        self.assertAlmostEqual(boundary.f_hba, 0.0)
        self.assertAlmostEqual(boundary.f_functional, 0.3)

    def test_physiological_state_validation(self) -> None:
        custom = PhysiologicalState(ph_plasma=7.2, pco2=50.0, temp_c=38.5, bpg_mm=6.0)
        self.assertEqual(custom.ph_plasma, 7.2)

        with self.assertRaises(ValueError):
            PhysiologicalState(ph_plasma=5.0)
        with self.assertRaises(ValueError):
            PhysiologicalState(pco2=-1.0)
        with self.assertRaises(ValueError):
            PhysiologicalState(temp_c=0.0)
        with self.assertRaises(ValueError):
            PhysiologicalState(bpg_mm=-0.5)
        with self.assertRaises(ValueError):
            PhysiologicalState(hb_g_dl=-2.0)
        with self.assertRaises(ValueError):
            PhysiologicalState(hct=1.0)

        # Dyshemoglobin / HbF bounds & sum checks
        for bad_frac in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                PhysiologicalState(f_cohb=bad_frac)
            with self.assertRaises(ValueError):
                PhysiologicalState(f_methb=bad_frac)
            with self.assertRaises(ValueError):
                PhysiologicalState(f_hbf=bad_frac)

        with self.assertRaises(ValueError):
            PhysiologicalState(f_cohb=0.5, f_methb=0.4, f_hbf=0.2)

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                PhysiologicalState(ph_plasma=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(pco2=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(temp_c=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(bpg_mm=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(hb_g_dl=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(hct=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(f_cohb=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(f_methb=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(f_hbf=non_finite)


if __name__ == "__main__":
    unittest.main()
