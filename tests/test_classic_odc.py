"""Tests for classic ODC models (Severinghaus, Kelman, and Adair)."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy.saturation as sat_pkg
from rbc_oxy import (
    ADAIR_A1_STD,
    ADAIR_A2_STD,
    ADAIR_A3_STD,
    ADAIR_A4_STD,
    STANDARD_STATE,
    PhysiologicalState,
    p50_adair,
    p50_kelman,
    p50_severinghaus,
    po2_adair,
    po2_kelman,
    po2_severinghaus,
    so2_adair,
    so2_dash,
    so2_kelman,
    so2_severinghaus,
)

NON_FINITE = (float("nan"), float("inf"), float("-inf"))


class TestExports:
    """Verify public re-exports for Phase 7 classic ODC symbols."""

    def test_kelman_and_adair_constants_exported(self) -> None:
        kelman_names = [f"KELMAN_A{i}" for i in range(1, 8)]
        for name in kelman_names:
            assert hasattr(sat_pkg, name)
            assert isinstance(getattr(sat_pkg, name), float)

        for val in (ADAIR_A1_STD, ADAIR_A2_STD, ADAIR_A3_STD, ADAIR_A4_STD):
            assert isinstance(val, float)
            assert val > 0.0


class TestClassicLandmarksAndCrossValidation:
    """Published landmarks, C1 smoothness, non-cooperative Adair limit, and parity."""

    def test_severinghaus_1979_rational_landmarks(self) -> None:
        assert so2_severinghaus(0.0) == 0.0
        assert so2_severinghaus(20.0) == pytest.approx(
            (8000.0 + 3000.0) / 34400.0, rel=1e-14
        )
        assert so2_severinghaus(40.0) == pytest.approx(
            70000.0 / 93400.0, rel=1e-14
        )
        assert so2_severinghaus(60.0) == pytest.approx(
            225000.0 / 248400.0, rel=1e-14
        )
        assert so2_severinghaus(100.0) == pytest.approx(
            1015000.0 / 1038400.0, rel=1e-14
        )
        assert p50_severinghaus() == pytest.approx(26.8568037, rel=1e-6)

    def test_kelman_1966_landmarks_and_c1_toe_bridge(self) -> None:
        assert so2_kelman(0.0) == 0.0
        assert so2_kelman(10.0) == pytest.approx(0.08663714, abs=1e-6)
        assert so2_kelman(20.0) == pytest.approx(0.338312, abs=1e-5)
        assert so2_kelman(26.8) == pytest.approx(0.499268, abs=1e-5)
        assert so2_kelman(40.0) == pytest.approx(0.741155, abs=1e-5)
        assert so2_kelman(60.0) == pytest.approx(0.910571, abs=1e-5)
        assert so2_kelman(100.0) == pytest.approx(0.974902, abs=1e-5)
        assert p50_kelman() == pytest.approx(26.833249, abs=1e-5)

        # Strict monotonicity across the x = 10.0 mmHg toe bridge
        po2_grid = np.linspace(0.0, 15.0, 301)
        so2_grid = so2_kelman(po2_grid)
        assert np.all(np.diff(so2_grid) > 0.0)

        # C1 smoothness across x = 10.0 mmHg
        h = 1e-6
        s10 = so2_kelman(10.0)
        slope_left = (s10 - so2_kelman(10.0 - h)) / h
        slope_right = (so2_kelman(10.0 + h) - s10) / h
        assert slope_left == pytest.approx(slope_right, rel=1e-5)

    def test_adair_winslow_1977_landmarks_and_noncooperative_limit(self) -> None:
        assert so2_adair(0.0) == 0.0
        assert p50_adair() == pytest.approx(26.7003, abs=1e-3)
        assert so2_adair(20.0) == pytest.approx(0.31855, abs=1e-4)
        assert so2_adair(40.0) == pytest.approx(0.75303, abs=1e-4)
        assert so2_adair(60.0) == pytest.approx(0.90042, abs=1e-4)
        assert so2_adair(100.0) == pytest.approx(0.96908, abs=1e-4)

        # Non-cooperative limit: identical independent sites reduce to Langmuir/Hill n=1
        k = 1.0 / 26.8
        a1 = 4.0 * k
        a2 = 6.0 * k**2
        a3 = 4.0 * k**3
        a4 = k**4
        po2_vals = np.array([0.0, 10.0, 26.8, 40.0, 100.0])
        expected = (k * po2_vals) / (1.0 + k * po2_vals)
        actual = so2_adair(po2_vals, a1=a1, a2=a2, a3=a3, a4=a4)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
        assert p50_adair(a1=a1, a2=a2, a3=a3, a4=a4) == pytest.approx(
            1.0 / k, rel=1e-12
        )

    def test_cross_model_physiological_agreement(self) -> None:
        po2 = np.array([20.0, 40.0, 60.0, 100.0])
        s_sev = so2_severinghaus(po2)
        s_kel = so2_kelman(po2)
        s_ada = so2_adair(po2)
        s_dsh = so2_dash(po2)

        np.testing.assert_allclose(s_sev, s_dsh, atol=0.025)
        np.testing.assert_allclose(s_kel, s_dsh, atol=0.025)
        np.testing.assert_allclose(s_ada, s_dsh, atol=0.025)
        np.testing.assert_allclose(s_sev, s_kel, atol=0.025)
        np.testing.assert_allclose(s_sev, s_ada, atol=0.025)


class TestAllostericShiftsAndStateIntegration:
    """Right/left ODC shifts and PhysiologicalState precedence."""

    def test_right_shift_directions(self) -> None:
        # Baseline P50 and SO2 at 30 mmHg
        p50_sev0 = p50_severinghaus()
        p50_kel0 = p50_kelman()
        p50_ada0 = p50_adair()
        s_sev0 = so2_severinghaus(30.0)
        s_kel0 = so2_kelman(30.0)
        s_ada0 = so2_adair(30.0)

        # Acidosis (pH = 7.2) shifts right
        assert p50_severinghaus(ph=7.2) > p50_sev0
        assert p50_kelman(ph=7.2) > p50_kel0
        assert p50_adair(ph=7.2) > p50_ada0
        assert so2_severinghaus(30.0, ph=7.2) < s_sev0
        assert so2_kelman(30.0, ph=7.2) < s_kel0
        assert so2_adair(30.0, ph=7.2) < s_ada0

        # Hyperthermia (temp_c = 39.0) shifts right
        assert p50_severinghaus(temp_c=39.0) > p50_sev0
        assert p50_kelman(temp_c=39.0) > p50_kel0
        assert p50_adair(temp_c=39.0) > p50_ada0
        assert so2_severinghaus(30.0, temp_c=39.0) < s_sev0
        assert so2_kelman(30.0, temp_c=39.0) < s_kel0
        assert so2_adair(30.0, temp_c=39.0) < s_ada0

        # Hypercapnia (pco2 = 60.0) shifts right in Kelman and Adair
        assert p50_kelman(pco2=60.0) > p50_kel0
        assert p50_adair(pco2=60.0) > p50_ada0
        assert so2_kelman(30.0, pco2=60.0) < s_kel0
        assert so2_adair(30.0, pco2=60.0) < s_ada0

        # Positive base excess (+10 mEq/L) shifts right in Severinghaus
        assert p50_severinghaus(base_excess=10.0) > p50_sev0
        assert so2_severinghaus(30.0, base_excess=10.0) < s_sev0

        # Elevated 2,3-BPG (7.0 mM) shifts right in Adair
        assert p50_adair(bpg_mm=7.0) > p50_ada0
        assert so2_adair(30.0, bpg_mm=7.0) < s_ada0

    def test_standard_state_equivalence_and_kwarg_override(self) -> None:
        # STANDARD_STATE matches no-state defaults to rtol=1e-14
        assert so2_severinghaus(40.0, state=STANDARD_STATE) == pytest.approx(
            so2_severinghaus(40.0), rel=1e-14
        )
        assert po2_severinghaus(0.75, state=STANDARD_STATE) == pytest.approx(
            po2_severinghaus(0.75), rel=1e-14
        )
        assert p50_severinghaus(state=STANDARD_STATE) == pytest.approx(
            p50_severinghaus(), rel=1e-14
        )

        assert so2_kelman(40.0, state=STANDARD_STATE) == pytest.approx(
            so2_kelman(40.0), rel=1e-14
        )
        assert po2_kelman(0.75, state=STANDARD_STATE) == pytest.approx(
            po2_kelman(0.75), rel=1e-14
        )
        assert p50_kelman(state=STANDARD_STATE) == pytest.approx(
            p50_kelman(), rel=1e-14
        )

        assert so2_adair(40.0, state=STANDARD_STATE) == pytest.approx(
            so2_adair(40.0), rel=1e-14
        )
        assert po2_adair(0.75, state=STANDARD_STATE) == pytest.approx(
            po2_adair(0.75), rel=1e-14
        )
        assert p50_adair(state=STANDARD_STATE) == pytest.approx(
            p50_adair(), rel=1e-14
        )

        # Explicit kwargs override state
        shifted = PhysiologicalState(
            ph_plasma=7.2, pco2=60.0, temp_c=39.0, bpg_mm=6.5
        )
        assert so2_severinghaus(
            35.0, ph=7.4, temp_c=37.0, state=shifted
        ) == pytest.approx(so2_severinghaus(35.0), rel=1e-14)
        assert so2_kelman(
            35.0, ph=7.4, pco2=40.0, temp_c=37.0, state=shifted
        ) == pytest.approx(so2_kelman(35.0), rel=1e-14)
        assert so2_adair(
            35.0, ph=7.4, pco2=40.0, bpg_mm=4.65, temp_c=37.0, state=shifted
        ) == pytest.approx(so2_adair(35.0), rel=1e-14)


class TestInverseRoundtripConsistency:
    """Exact forward/inverse roundtrip and percent-scale consistency."""

    @pytest.mark.parametrize(
        "state",
        [
            None,
            PhysiologicalState(ph_plasma=7.2, pco2=55.0, temp_c=39.0, bpg_mm=6.0),
        ],
    )
    def test_roundtrip_standard_and_shifted(
        self, state: PhysiologicalState | None
    ) -> None:
        po2_grid = np.array([0.0, 2.0, 8.5, 10.0, 26.8, 40.0, 100.0, 250.0])

        for so2_fn, po2_fn, p50_fn in (
            (so2_severinghaus, po2_severinghaus, p50_severinghaus),
            (so2_kelman, po2_kelman, p50_kelman),
            (so2_adair, po2_adair, p50_adair),
        ):
            s_frac = so2_fn(po2_grid, state=state)
            p_back = po2_fn(s_frac, state=state)
            np.testing.assert_allclose(p_back, po2_grid, rtol=1e-10, atol=1e-12)

            s_pct = so2_fn(po2_grid, state=state, as_percent=True)
            np.testing.assert_allclose(s_pct, s_frac * 100.0, rtol=1e-14)
            p_back_pct = po2_fn(s_pct, state=state, is_percent=True)
            np.testing.assert_allclose(p_back_pct, po2_grid, rtol=1e-10, atol=1e-12)

            p50 = p50_fn(state=state)
            assert so2_fn(p50, state=state) == pytest.approx(0.5, abs=1e-12)


class TestScalarVectorizationAndNonMutation:
    """Scalar float vs float64 ndarray return types, broadcasting, and immutability."""

    def test_scalar_returns_python_float(self) -> None:
        for fn, args in (
            (so2_severinghaus, (40.0,)),
            (po2_severinghaus, (0.75,)),
            (p50_severinghaus, ()),
            (so2_kelman, (40.0,)),
            (po2_kelman, (0.75,)),
            (p50_kelman, ()),
            (so2_adair, (40.0,)),
            (po2_adair, (0.75,)),
            (p50_adair, ()),
        ):
            out = fn(*args)
            assert type(out) is float

    def test_broadcasting_and_non_mutation(self) -> None:
        po2_col = np.array([[5.0], [26.8], [40.0], [100.0]])
        ph_row = np.array([[7.2, 7.4, 7.6]])
        po2_orig = po2_col.copy()
        ph_orig = ph_row.copy()

        for so2_fn, po2_fn, p50_fn in (
            (so2_severinghaus, po2_severinghaus, p50_severinghaus),
            (so2_kelman, po2_kelman, p50_kelman),
            (so2_adair, po2_adair, p50_adair),
        ):
            s_2d = so2_fn(po2_col, ph=ph_row)
            assert isinstance(s_2d, np.ndarray)
            assert s_2d.dtype == np.float64
            assert s_2d.shape == (4, 3)

            s_orig = s_2d.copy()
            p_2d = po2_fn(s_2d, ph=ph_row)
            assert isinstance(p_2d, np.ndarray)
            assert p_2d.dtype == np.float64
            assert p_2d.shape == (4, 3)
            np.testing.assert_allclose(p_2d, np.broadcast_to(po2_col, (4, 3)))

            p50_vec = p50_fn(ph=ph_row[0])
            assert isinstance(p50_vec, np.ndarray)
            assert p50_vec.dtype == np.float64
            assert p50_vec.shape == (3,)

            # Caller arrays never mutated
            np.testing.assert_array_equal(po2_col, po2_orig)
            np.testing.assert_array_equal(ph_row, ph_orig)
            np.testing.assert_array_equal(s_2d, s_orig)


class TestFiniteSafeValidation:
    """Invalid physiological bounds and NaN/inf inputs must raise ValueError."""

    def test_domain_bounds(self) -> None:
        # Negative PO2
        for fn in (so2_severinghaus, so2_kelman, so2_adair):
            with pytest.raises(ValueError):
                fn(-0.1)
            with pytest.raises(ValueError):
                fn(np.array([10.0, -1.0]))

        # Invalid SO2 (< 0 or >= 1, or >= 100 in percent)
        for fn in (po2_severinghaus, po2_kelman, po2_adair):
            for bad_s in (-0.01, 1.0, 1.2):
                with pytest.raises(ValueError):
                    fn(bad_s)
            for bad_pct in (-1.0, 100.0, 105.0):
                with pytest.raises(ValueError):
                    fn(bad_pct, is_percent=True)

        # Invalid pH / temp_c across all 3 models
        for so2_fn, po2_fn, p50_fn in (
            (so2_severinghaus, po2_severinghaus, p50_severinghaus),
            (so2_kelman, po2_kelman, p50_kelman),
            (so2_adair, po2_adair, p50_adair),
        ):
            for bad_ph in (4.5, 9.5):
                with pytest.raises(ValueError):
                    so2_fn(40.0, ph=bad_ph)
                with pytest.raises(ValueError):
                    po2_fn(0.5, ph=bad_ph)
                with pytest.raises(ValueError):
                    p50_fn(ph=bad_ph)
            for bad_temp in (0.0, -5.0, 60.0, 65.0):
                with pytest.raises(ValueError):
                    so2_fn(40.0, temp_c=bad_temp)
                with pytest.raises(ValueError):
                    po2_fn(0.5, temp_c=bad_temp)
                with pytest.raises(ValueError):
                    p50_fn(temp_c=bad_temp)

        # Severinghaus base_excess bounds
        for bad_be in (-45.0, 45.0):
            with pytest.raises(ValueError):
                so2_severinghaus(40.0, base_excess=bad_be)
            with pytest.raises(ValueError):
                po2_severinghaus(0.5, base_excess=bad_be)
            with pytest.raises(ValueError):
                p50_severinghaus(base_excess=bad_be)

        # Kelman pco2 <= 0
        for bad_pco2 in (0.0, -5.0):
            with pytest.raises(ValueError):
                so2_kelman(40.0, pco2=bad_pco2)
            with pytest.raises(ValueError):
                po2_kelman(0.5, pco2=bad_pco2)
            with pytest.raises(ValueError):
                p50_kelman(pco2=bad_pco2)

        # Adair coefficient bounds (a1..a3 >= 0, a4 > 0)
        for bad_kw in (
            {"a1": -0.01},
            {"a2": -1e-4},
            {"a3": -1e-6},
            {"a4": 0.0},
            {"a4": -1e-6},
        ):
            with pytest.raises(ValueError):
                so2_adair(40.0, **bad_kw)
            with pytest.raises(ValueError):
                po2_adair(0.5, **bad_kw)
            with pytest.raises(ValueError):
                p50_adair(**bad_kw)

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_non_finite_rejected_everywhere(self, bad: float) -> None:
        # Severinghaus
        with pytest.raises(ValueError):
            so2_severinghaus(bad)
        with pytest.raises(ValueError):
            so2_severinghaus(40.0, ph=bad)
        with pytest.raises(ValueError):
            so2_severinghaus(40.0, temp_c=bad)
        with pytest.raises(ValueError):
            so2_severinghaus(40.0, base_excess=bad)
        with pytest.raises(ValueError):
            po2_severinghaus(bad)
        with pytest.raises(ValueError):
            po2_severinghaus(0.5, ph=bad)
        with pytest.raises(ValueError):
            po2_severinghaus(0.5, temp_c=bad)
        with pytest.raises(ValueError):
            po2_severinghaus(0.5, base_excess=bad)
        with pytest.raises(ValueError):
            p50_severinghaus(ph=bad)
        with pytest.raises(ValueError):
            p50_severinghaus(temp_c=bad)
        with pytest.raises(ValueError):
            p50_severinghaus(base_excess=bad)

        # Kelman
        with pytest.raises(ValueError):
            so2_kelman(bad)
        with pytest.raises(ValueError):
            so2_kelman(40.0, ph=bad)
        with pytest.raises(ValueError):
            so2_kelman(40.0, pco2=bad)
        with pytest.raises(ValueError):
            so2_kelman(40.0, temp_c=bad)
        with pytest.raises(ValueError):
            po2_kelman(bad)
        with pytest.raises(ValueError):
            po2_kelman(0.5, ph=bad)
        with pytest.raises(ValueError):
            po2_kelman(0.5, pco2=bad)
        with pytest.raises(ValueError):
            po2_kelman(0.5, temp_c=bad)
        with pytest.raises(ValueError):
            p50_kelman(ph=bad)
        with pytest.raises(ValueError):
            p50_kelman(pco2=bad)
        with pytest.raises(ValueError):
            p50_kelman(temp_c=bad)

        # Adair
        with pytest.raises(ValueError):
            so2_adair(bad)
        with pytest.raises(ValueError):
            so2_adair(40.0, ph=bad)
        with pytest.raises(ValueError):
            so2_adair(40.0, pco2=bad)
        with pytest.raises(ValueError):
            so2_adair(40.0, bpg_mm=bad)
        with pytest.raises(ValueError):
            so2_adair(40.0, temp_c=bad)
        with pytest.raises(ValueError):
            po2_adair(bad)
        with pytest.raises(ValueError):
            po2_adair(0.5, ph=bad)
        with pytest.raises(ValueError):
            po2_adair(0.5, pco2=bad)
        with pytest.raises(ValueError):
            po2_adair(0.5, bpg_mm=bad)
        with pytest.raises(ValueError):
            po2_adair(0.5, temp_c=bad)
        with pytest.raises(ValueError):
            p50_adair(ph=bad)
        with pytest.raises(ValueError):
            p50_adair(pco2=bad)
        with pytest.raises(ValueError):
            p50_adair(bpg_mm=bad)
        with pytest.raises(ValueError):
            p50_adair(temp_c=bad)
        for coeff in ("a1", "a2", "a3", "a4"):
            with pytest.raises(ValueError):
                so2_adair(40.0, **{coeff: bad})
            with pytest.raises(ValueError):
                po2_adair(0.5, **{coeff: bad})
            with pytest.raises(ValueError):
                p50_adair(**{coeff: bad})
