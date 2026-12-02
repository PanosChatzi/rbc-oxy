"""Unit tests for the Hill hemoglobin-oxygen dissociation model."""

from __future__ import annotations

import unittest

import numpy as np

import rbc_oxy as rbc


class TestHillModel(unittest.TestCase):
    def test_so2_at_p50_is_half(self) -> None:
        so2 = rbc.so2_hill(rbc.STANDARD_P50)
        self.assertIsInstance(so2, float)
        self.assertAlmostEqual(so2, 0.5, places=12)

        so2_pct = rbc.so2_hill(rbc.STANDARD_P50, as_percent=True)
        self.assertAlmostEqual(so2_pct, 50.0, places=12)

    def test_so2_at_zero_po2(self) -> None:
        self.assertEqual(rbc.so2_hill(0.0), 0.0)

    def test_so2_physiological_landmarks(self) -> None:
        # Normal arterial PO2 (100 mmHg) -> ~97.2% saturation (P50=26.8, n=2.7)
        arterial = rbc.so2_hill(100.0)
        self.assertGreater(arterial, 0.97)
        self.assertLess(arterial, 0.98)

        # Normal mixed venous PO2 (40 mmHg) -> ~74.7% saturation
        venous = rbc.so2_hill(40.0)
        self.assertGreater(venous, 0.74)
        self.assertLess(venous, 0.76)

    def test_vectorized_so2_and_broadcasting(self) -> None:
        po2_vals = np.array([0.0, 26.8, 40.0, 100.0])
        so2_vals = rbc.so2_hill(po2_vals)
        self.assertIsInstance(so2_vals, np.ndarray)
        self.assertEqual(so2_vals.shape, (4,))
        self.assertAlmostEqual(so2_vals[0], 0.0)
        self.assertAlmostEqual(so2_vals[1], 0.5)
        self.assertTrue(np.all(np.diff(so2_vals) > 0))

        # Broadcasting across varying P50 values at fixed PO2
        p50_shifts = np.array([20.0, 26.8, 35.0])
        shifted = rbc.so2_hill(40.0, p50=p50_shifts)
        self.assertIsInstance(shifted, np.ndarray)
        # Rightward shift (higher P50) lowers saturation at same PO2
        self.assertTrue(np.all(np.diff(shifted) < 0))

    def test_po2_hill_exact_roundtrip(self) -> None:
        po2_in = np.linspace(1.0, 120.0, 50)
        so2 = rbc.so2_hill(po2_in, p50=28.0, n=2.6)
        po2_out = rbc.po2_hill(so2, p50=28.0, n=2.6)
        np.testing.assert_allclose(po2_out, po2_in, rtol=1e-12)

        # Percent roundtrip & scalar output
        p_half = rbc.po2_hill(50.0, p50=26.8, is_percent=True)
        self.assertIsInstance(p_half, float)
        self.assertAlmostEqual(p_half, 26.8, places=12)

        # Zero saturation -> zero PO2
        self.assertEqual(rbc.po2_hill(0.0), 0.0)

    def test_p50_hill_estimation(self) -> None:
        p50_true = 30.5
        n_true = 2.65
        so2_obs = rbc.so2_hill(42.0, p50=p50_true, n=n_true)
        p50_est = rbc.p50_hill(42.0, so2_obs, n=n_true)
        self.assertIsInstance(p50_est, float)
        self.assertAlmostEqual(p50_est, p50_true, places=12)

        p50_est_pct = rbc.p50_hill(42.0, so2_obs * 100.0, n=n_true, is_percent=True)
        self.assertAlmostEqual(p50_est_pct, p50_true, places=12)

    def test_hill_coefficient_fitting(self) -> None:
        p50_true = 27.4
        n_true = 2.85
        po2_pts = np.array([15.0, 25.0, 35.0, 50.0, 75.0])
        so2_pts = rbc.so2_hill(po2_pts, p50=p50_true, n=n_true)

        n_fit, p50_fit = rbc.hill_coefficient(po2_pts, so2_pts)
        self.assertAlmostEqual(n_fit, n_true, places=10)
        self.assertAlmostEqual(p50_fit, p50_true, places=10)

        n_fit_pct, p50_fit_pct = rbc.hill_coefficient(
            po2_pts, so2_pts * 100.0, is_percent=True
        )
        self.assertAlmostEqual(n_fit_pct, n_true, places=10)
        self.assertAlmostEqual(p50_fit_pct, p50_true, places=10)

    def test_input_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            rbc.so2_hill(-5.0)
        with self.assertRaises(ValueError):
            rbc.so2_hill(50.0, p50=0.0)
        with self.assertRaises(ValueError):
            rbc.so2_hill(50.0, n=-1.0)

        with self.assertRaises(ValueError):
            rbc.po2_hill(-0.1)
        with self.assertRaises(ValueError):
            rbc.po2_hill(1.0)
        with self.assertRaises(ValueError):
            rbc.po2_hill(100.0, is_percent=True)

        with self.assertRaises(ValueError):
            rbc.p50_hill(0.0, 0.5)
        with self.assertRaises(ValueError):
            rbc.p50_hill(40.0, 0.0)
        with self.assertRaises(ValueError):
            rbc.p50_hill(40.0, 1.0)

        with self.assertRaises(ValueError):
            rbc.hill_coefficient([40.0], [0.75])
        with self.assertRaises(ValueError):
            rbc.hill_coefficient([40.0, 40.0], [0.5, 0.75])
        with self.assertRaises(ValueError):
            rbc.hill_coefficient([20.0, 60.0], [0.8, 0.2])

        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rbc.so2_hill(bad)
            with self.assertRaises(ValueError):
                rbc.so2_hill(40.0, p50=bad)
            with self.assertRaises(ValueError):
                rbc.po2_hill(bad)
            with self.assertRaises(ValueError):
                rbc.p50_hill(bad, 0.5)
            with self.assertRaises(ValueError):
                rbc.hill_coefficient([20.0, bad], [0.3, 0.7])


if __name__ == "__main__":
    unittest.main()
