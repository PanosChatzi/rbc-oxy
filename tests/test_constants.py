"""Unit tests for physiological constants and PhysiologicalState."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from rbc_oxy.constants import (
    HUFNER_CONSTANT,
    O2_SOLUBILITY_PLASMA,
    STANDARD_BPG_MM,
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

    def test_standard_state_is_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            STANDARD_STATE.ph_plasma = 7.2  # type: ignore[misc]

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

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                PhysiologicalState(pco2=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(bpg_mm=non_finite)
            with self.assertRaises(ValueError):
                PhysiologicalState(hb_g_dl=non_finite)


if __name__ == "__main__":
    unittest.main()
