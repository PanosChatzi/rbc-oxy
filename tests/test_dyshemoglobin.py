"""Tests for dyshemoglobin (COHb, MetHb) and fetal hemoglobin (HbF) models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import rbc_oxy
from rbc_oxy import (
    COHB_SHIFT_COEFF,
    HBF_BPG_SENSITIVITY_FACTOR,
    METHB_SHIFT_COEFF,
    STANDARD_BPG_MM,
    STANDARD_HBF_P50,
    STANDARD_P50,
    DyshemoglobinResult,
    PhysiologicalState,
    dyshemoglobin_equilibrium,
    fractional_fo2hb,
    functional_so2,
    p50_dash,
    p50_dyshemoglobin,
    p50_hbf,
    po2_dyshemoglobin,
    so2_dash,
    so2_hbf,
)


class TestDashParityAndBaseline:
    """Verify exact parity with Dash et al. (2016) when dyshemoglobin/HbF = 0."""

    def test_zero_dyshemoglobin_matches_dash_scalar(self) -> None:
        for po2 in [0.0, 10.0, 26.8, 40.0, 75.0, 100.0, 250.0]:
            res = dyshemoglobin_equilibrium(po2=po2)
            expected_so2 = so2_dash(po2=po2)
            expected_p50 = p50_dash()
            assert res.functional_so2 == pytest.approx(
                expected_so2, rel=1e-13, abs=1e-15
            )
            assert res.fractional_fo2hb == pytest.approx(
                expected_so2, rel=1e-13, abs=1e-15
            )
            assert res.fractional_fhhb == pytest.approx(
                1.0 - expected_so2, rel=1e-13, abs=1e-15
            )
            assert res.p50_hba_eff == pytest.approx(expected_p50, rel=1e-13, abs=1e-15)

    @pytest.mark.parametrize(
        ("ph", "pco2", "bpg_mm", "temp_c"),
        [
            (7.2, 55.0, 4.65, 37.0),
            (7.6, 25.0, 6.5, 39.0),
            (7.35, 45.0, 3.0, 34.0),
        ],
    )
    def test_zero_dyshemoglobin_matches_dash_nonstandard_vectorized(
        self, ph: float, pco2: float, bpg_mm: float, temp_c: float
    ) -> None:
        po2 = np.array([0.0, 15.0, 26.8, 40.0, 95.0, 150.0])
        res = dyshemoglobin_equilibrium(
            po2=po2, ph=ph, pco2=pco2, bpg_mm=bpg_mm, temp_c=temp_c
        )
        expected_so2 = so2_dash(po2=po2, ph=ph, pco2=pco2, bpg_mm=bpg_mm, temp_c=temp_c)
        expected_p50 = p50_dash(ph=ph, pco2=pco2, bpg_mm=bpg_mm, temp_c=temp_c)
        np.testing.assert_allclose(
            res.functional_so2, expected_so2, rtol=1e-13, atol=1e-15
        )
        np.testing.assert_allclose(
            res.fractional_fo2hb, expected_so2, rtol=1e-13, atol=1e-15
        )
        assert res.p50_hba_eff == pytest.approx(expected_p50, rel=1e-13, abs=1e-15)

        p50_eff = p50_dyshemoglobin(ph=ph, pco2=pco2, bpg_mm=bpg_mm, temp_c=temp_c)
        assert p50_eff == pytest.approx(expected_p50, rel=1e-12, abs=1e-12)


class TestConservationIdentity:
    """Co-oximetry fractions must always sum to 1.0 (or 100.0%)."""

    def test_conservation_across_arrays(self) -> None:
        po2 = np.array([0.0, 15.0, 40.0, 100.0])[:, None, None]
        f_cohb = np.array([0.0, 0.1, 0.25])[None, :, None]
        f_methb = np.array([0.0, 0.05, 0.15])[None, None, :]
        f_hbf = 0.2

        res = dyshemoglobin_equilibrium(
            po2=po2, f_cohb=f_cohb, f_methb=f_methb, f_hbf=f_hbf
        )
        total_frac = (
            res.fractional_fo2hb + res.fractional_fhhb + res.f_cohb + res.f_methb
        )
        np.testing.assert_allclose(total_frac, 1.0, rtol=1e-14, atol=1e-15)

        res_pct = dyshemoglobin_equilibrium(
            po2=po2, f_cohb=f_cohb, f_methb=f_methb, f_hbf=f_hbf, as_percent=True
        )
        total_pct = (
            res_pct.fractional_fo2hb
            + res_pct.fractional_fhhb
            + res_pct.f_cohb
            + res_pct.f_methb
        )
        np.testing.assert_allclose(total_pct, 100.0, rtol=1e-14, atol=1e-13)
        np.testing.assert_allclose(res_pct.f_hbf, 20.0, rtol=1e-14)
        np.testing.assert_allclose(res_pct.functional_so2, res.functional_so2 * 100.0)


class TestPhysiologicalLandmarksAndMonotonicity:
    """Verify HbF, COHb, and MetHb biophysical landmarks and directional effects."""

    def test_hbf_standard_p50_and_bpg_attenuation(self) -> None:
        assert p50_hbf() == pytest.approx(STANDARD_HBF_P50, rel=1e-14)
        assert p50_hbf() == pytest.approx(19.0, rel=1e-14)
        assert so2_hbf(0.0) == 0.0
        assert so2_hbf(19.0) == pytest.approx(0.5, rel=1e-14)
        assert so2_hbf(19.0, as_percent=True) == pytest.approx(50.0, rel=1e-14)

        # Raise 2,3-BPG from 4.65 to 8.65 mM (+4.0 mM): HbF sees 25% of delta BPG
        bpg_high = STANDARD_BPG_MM + 4.0
        bpg_eff_expected = STANDARD_BPG_MM + HBF_BPG_SENSITIVITY_FACTOR * 4.0
        p50_f_high = p50_hbf(bpg_mm=bpg_high)
        assert p50_f_high == pytest.approx(
            p50_dash(bpg_mm=bpg_eff_expected, p50_s=STANDARD_HBF_P50),
            rel=1e-14,
        )
        delta_hbf = p50_f_high - p50_hbf()
        delta_hba = p50_dash(bpg_mm=bpg_high) - p50_dash()
        assert 0.0 < delta_hbf < 0.3 * delta_hba

    def test_cohb_and_methb_left_shift_landmarks(self) -> None:
        # 20% COHb (~18.1 mmHg) shifts ~twice as strongly as 20% MetHb (~22.2 mmHg)
        p50_base = p50_dyshemoglobin()
        p50_co20 = p50_dyshemoglobin(f_cohb=0.20)
        p50_met20 = p50_dyshemoglobin(f_methb=0.20)

        assert p50_base == pytest.approx(STANDARD_P50, rel=1e-12)
        assert p50_co20 == pytest.approx(
            STANDARD_P50 * np.exp(-COHB_SHIFT_COEFF * 0.20), rel=1e-12
        )
        assert p50_met20 == pytest.approx(
            STANDARD_P50 * np.exp(-METHB_SHIFT_COEFF * 0.20), rel=1e-12
        )
        assert p50_co20 == pytest.approx(18.145, abs=0.05)
        assert p50_met20 == pytest.approx(22.163, abs=0.05)
        assert (p50_base - p50_co20) > 1.8 * (p50_base - p50_met20)

    def test_sports_medicine_3_5_percent_methb_landmark(self) -> None:
        # 3.5% MetHb (nitrate/nitrite or endurance stress benchmark)
        res = dyshemoglobin_equilibrium(po2=40.0, f_methb=0.035)
        base = dyshemoglobin_equilibrium(po2=40.0)
        assert res.p50_hba_eff == pytest.approx(
            STANDARD_P50 * np.exp(-METHB_SHIFT_COEFF * 0.035), rel=1e-13
        )
        assert res.functional_so2 > base.functional_so2
        assert res.fractional_fo2hb == pytest.approx(
            res.functional_so2 * 0.965, rel=1e-14
        )
        assert res.fractional_fo2hb < res.functional_so2

    def test_monotonicity_in_po2_and_fractions(self) -> None:
        po2_grid = np.array([0.0, 10.0, 25.0, 40.0, 70.0, 100.0])
        s_grid = functional_so2(po2_grid, f_cohb=0.1, f_methb=0.05, f_hbf=0.1)
        assert np.all(np.diff(s_grid) > 0.0)

        p50_vs_cohb = p50_dyshemoglobin(f_cohb=np.array([0.0, 0.1, 0.2, 0.4]))
        p50_vs_methb = p50_dyshemoglobin(f_methb=np.array([0.0, 0.1, 0.2, 0.4]))
        p50_vs_hbf = p50_dyshemoglobin(f_hbf=np.array([0.0, 0.25, 0.5, 1.0]))
        assert np.all(np.diff(p50_vs_cohb) < 0.0)
        assert np.all(np.diff(p50_vs_methb) < 0.0)
        assert np.all(np.diff(p50_vs_hbf) < 0.0)


class TestInverseSolversAndRoundtrips:
    """Verify exact roundtrip consistency for dyshemoglobin inverse solvers."""

    def test_p50_dyshemoglobin_gives_half_functional_saturation(self) -> None:
        cases = [
            (0.0, 0.0, 0.0),
            (0.2, 0.0, 0.0),
            (0.0, 0.15, 0.0),
            (0.0, 0.0, 1.0),
            (0.1, 0.05, 0.4),
        ]
        for f_cohb, f_methb, f_hbf in cases:
            p50_val = p50_dyshemoglobin(f_cohb=f_cohb, f_methb=f_methb, f_hbf=f_hbf)
            so2_at_p50 = functional_so2(
                p50_val, f_cohb=f_cohb, f_methb=f_methb, f_hbf=f_hbf
            )
            assert so2_at_p50 == pytest.approx(0.5, rel=1e-12, abs=1e-12)

    def test_po2_functional_roundtrip_scalar_and_array(self) -> None:
        po2_in = 37.5
        s_func = functional_so2(po2_in, f_cohb=0.12, f_methb=0.04, f_hbf=0.25)
        po2_back = po2_dyshemoglobin(
            s_func, f_cohb=0.12, f_methb=0.04, f_hbf=0.25, target="functional"
        )
        assert po2_back == pytest.approx(po2_in, rel=1e-11, abs=1e-11)

        po2_arr = np.array([0.0, 12.0, 26.8, 45.0, 95.0, 160.0])
        s_pct = functional_so2(
            po2_arr, f_cohb=0.1, f_methb=0.05, f_hbf=0.3, as_percent=True
        )
        po2_arr_back = po2_dyshemoglobin(
            s_pct,
            f_cohb=0.1,
            f_methb=0.05,
            f_hbf=0.3,
            is_percent=True,
            target="functional",
        )
        np.testing.assert_allclose(po2_arr_back, po2_arr, rtol=1e-11, atol=1e-11)

    def test_po2_fractional_roundtrip_scalar_and_array(self) -> None:
        po2_in = 52.0
        fo2hb = fractional_fo2hb(po2_in, f_cohb=0.15, f_methb=0.05, f_hbf=0.2)
        po2_back = po2_dyshemoglobin(
            fo2hb, f_cohb=0.15, f_methb=0.05, f_hbf=0.2, target="fractional"
        )
        assert po2_back == pytest.approx(po2_in, rel=1e-11, abs=1e-11)

        po2_arr = np.array([0.0, 18.0, 40.0, 100.0])
        fo2hb_pct = fractional_fo2hb(
            po2_arr, f_cohb=0.2, f_methb=0.1, f_hbf=0.1, as_percent=True
        )
        po2_arr_back = po2_dyshemoglobin(
            fo2hb_pct,
            f_cohb=0.2,
            f_methb=0.1,
            f_hbf=0.1,
            is_percent=True,
            target="fractional",
        )
        np.testing.assert_allclose(po2_arr_back, po2_arr, rtol=1e-11, atol=1e-11)

    def test_po2_zero_exact(self) -> None:
        assert po2_dyshemoglobin(0.0, f_cohb=0.2, target="functional") == 0.0
        assert po2_dyshemoglobin(0.0, f_cohb=0.2, target="fractional") == 0.0


class TestVectorizationStateAndEdgeCases:
    """Verify scalar/ndarray types, immutability, PhysiologicalState, and bounds."""

    def test_scalar_returns_float_and_array_returns_float64_no_mutation(self) -> None:
        assert isinstance(p50_hbf(), float)
        assert isinstance(so2_hbf(20.0), float)
        assert isinstance(functional_so2(40.0, f_cohb=0.1), float)
        assert isinstance(fractional_fo2hb(40.0, f_cohb=0.1), float)
        assert isinstance(p50_dyshemoglobin(f_cohb=0.1), float)
        assert isinstance(po2_dyshemoglobin(0.5, f_cohb=0.1), float)

        res_scalar = dyshemoglobin_equilibrium(
            40.0, f_cohb=0.1, f_methb=0.05, f_hbf=0.2
        )
        assert isinstance(res_scalar, DyshemoglobinResult)
        for field_val in (
            res_scalar.functional_so2,
            res_scalar.fractional_fo2hb,
            res_scalar.fractional_fhhb,
            res_scalar.f_cohb,
            res_scalar.f_methb,
            res_scalar.f_hbf,
            res_scalar.p50_hba_eff,
            res_scalar.p50_hbf_eff,
        ):
            assert isinstance(field_val, float)

        with pytest.raises(FrozenInstanceError):
            res_scalar.functional_so2 = 0.0  # type: ignore[misc]

        po2_in = np.array([20.0, 40.0, 80.0], dtype=np.float64)
        po2_copy = po2_in.copy()
        f_cohb_in = np.array([[0.0], [0.2]], dtype=np.float64)
        f_cohb_copy = f_cohb_in.copy()

        res_vec = dyshemoglobin_equilibrium(po2_in, f_cohb=f_cohb_in)
        assert isinstance(res_vec.functional_so2, np.ndarray)
        assert res_vec.functional_so2.dtype == np.float64
        assert res_vec.functional_so2.shape == (2, 3)
        np.testing.assert_array_equal(po2_in, po2_copy)
        np.testing.assert_array_equal(f_cohb_in, f_cohb_copy)

        p50_vec = p50_dyshemoglobin(f_cohb=f_cohb_in)
        assert isinstance(p50_vec, np.ndarray)
        assert p50_vec.dtype == np.float64
        assert p50_vec.shape == (2, 1)

        po2_vec = po2_dyshemoglobin(res_vec.functional_so2, f_cohb=f_cohb_in)
        assert isinstance(po2_vec, np.ndarray)
        assert po2_vec.dtype == np.float64
        assert po2_vec.shape == (2, 3)

    def test_physiological_state_and_kwarg_overrides(self) -> None:
        state = PhysiologicalState(
            ph_plasma=7.3,
            pco2=48.0,
            bpg_mm=5.5,
            temp_c=38.0,
            f_cohb=0.1,
            f_methb=0.05,
            f_hbf=0.25,
        )
        res_state = dyshemoglobin_equilibrium(40.0, state=state)
        res_explicit = dyshemoglobin_equilibrium(
            40.0,
            ph=7.3,
            pco2=48.0,
            bpg_mm=5.5,
            temp_c=38.0,
            f_cohb=0.1,
            f_methb=0.05,
            f_hbf=0.25,
        )
        assert res_state.functional_so2 == pytest.approx(res_explicit.functional_so2)
        assert res_state.fractional_fo2hb == pytest.approx(
            res_explicit.fractional_fo2hb
        )
        assert res_state.p50_hba_eff == pytest.approx(res_explicit.p50_hba_eff)

        # Explicit kwargs override state
        res_override = dyshemoglobin_equilibrium(40.0, state=state, f_cohb=0.0)
        assert res_override.f_cohb == 0.0
        assert res_override.f_methb == 0.05
        assert res_override.f_hbf == 0.25

        assert p50_dyshemoglobin(state=state) == pytest.approx(
            p50_dyshemoglobin(
                ph=7.3,
                pco2=48.0,
                bpg_mm=5.5,
                temp_c=38.0,
                f_cohb=0.1,
                f_methb=0.05,
                f_hbf=0.25,
            )
        )

    def test_complete_dyshemoglobin_edge_case(self) -> None:
        res = dyshemoglobin_equilibrium(po2=100.0, f_cohb=0.6, f_methb=0.4)
        assert res.functional_so2 == 0.0
        assert res.fractional_fo2hb == 0.0
        assert res.fractional_fhhb == 0.0
        assert res.f_cohb + res.f_methb == pytest.approx(1.0)

        with pytest.raises(ValueError):
            p50_dyshemoglobin(f_cohb=0.6, f_methb=0.4)
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.5, f_cohb=0.6, f_methb=0.4, target="functional")
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.0, f_cohb=0.6, f_methb=0.4, target="fractional")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"po2": -1.0},
            {"po2": float("nan")},
            {"po2": float("inf")},
            {"po2": float("-inf")},
            {"po2": 40.0, "f_cohb": -0.01},
            {"po2": 40.0, "f_cohb": 1.01},
            {"po2": 40.0, "f_cohb": float("nan")},
            {"po2": 40.0, "f_methb": -0.1},
            {"po2": 40.0, "f_methb": float("inf")},
            {"po2": 40.0, "f_hbf": -0.05},
            {"po2": 40.0, "f_hbf": 1.2},
            {"po2": 40.0, "f_cohb": 0.6, "f_methb": 0.5},
            {"po2": 40.0, "f_cohb": 0.4, "f_methb": 0.3, "f_hbf": 0.4},
            {"po2": 40.0, "bpg_mm": -1.0},
            {"po2": 40.0, "bpg_mm": float("nan")},
        ],
    )
    def test_invalid_equilibrium_inputs_raise_value_error(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            dyshemoglobin_equilibrium(**kwargs)  # type: ignore[arg-type]

    def test_invalid_hbf_and_solver_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            p50_hbf(bpg_mm=-0.5)
        with pytest.raises(ValueError):
            p50_hbf(bpg_sensitivity=-0.1)
        with pytest.raises(ValueError):
            p50_hbf(bpg_sensitivity=1.1)
        with pytest.raises(ValueError):
            so2_hbf(-1.0)
        with pytest.raises(ValueError):
            po2_dyshemoglobin(-0.1)
        with pytest.raises(ValueError):
            po2_dyshemoglobin(1.0, target="functional")
        with pytest.raises(ValueError):
            po2_dyshemoglobin(100.0, is_percent=True, target="functional")
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.8, f_cohb=0.2, target="fractional")
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.7, f_cohb=0.2, f_methb=0.1, target="fractional")
        with pytest.raises(ValueError):
            po2_dyshemoglobin(float("nan"))
        with pytest.raises(ValueError):
            po2_dyshemoglobin(float("inf"))
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.5, target="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.5, rtol=0.0)
        with pytest.raises(ValueError):
            po2_dyshemoglobin(0.5, xtol=float("nan"))


def test_top_level_exports() -> None:
    for symbol in [
        "STANDARD_HBF_P50",
        "HBF_BPG_SENSITIVITY_FACTOR",
        "COHB_SHIFT_COEFF",
        "METHB_SHIFT_COEFF",
        "DyshemoglobinResult",
        "p50_hbf",
        "so2_hbf",
        "dyshemoglobin_equilibrium",
        "functional_so2",
        "fractional_fo2hb",
        "p50_dyshemoglobin",
        "po2_dyshemoglobin",
    ]:
        assert hasattr(rbc_oxy, symbol)
    for sat_symbol in [
        "DyshemoglobinResult",
        "p50_hbf",
        "so2_hbf",
        "dyshemoglobin_equilibrium",
        "functional_so2",
        "fractional_fo2hb",
        "p50_dyshemoglobin",
        "po2_dyshemoglobin",
    ]:
        assert hasattr(rbc_oxy.saturation, sat_symbol)
