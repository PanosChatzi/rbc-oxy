"""Unit tests for the Dash, Korman & Bassingthwaighte (2016) model and solvers."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy as rbc


class TestDashHelpers:
    def test_rbc_ph_standard_and_vectorized(self) -> None:
        val = rbc.rbc_ph(7.4)
        assert isinstance(val, float)
        assert val == pytest.approx(7.24, abs=1e-12)

        vals = rbc.rbc_ph([7.2, 7.4, 7.6])
        assert isinstance(vals, np.ndarray)
        assert vals.dtype == np.float64
        assert np.all(np.diff(vals) > 0)

    def test_hill_n_dash_bounds_and_monotonicity(self) -> None:
        n0 = rbc.hill_n_dash(0.0)
        assert isinstance(n0, float)
        assert n0 == pytest.approx(1.62, abs=1e-12)

        po2 = np.array([0.0, 20.0, 40.0, 100.0, 500.0])
        nh = rbc.hill_n_dash(po2)
        assert isinstance(nh, np.ndarray)
        assert np.all(np.diff(nh) > 0)
        assert nh[-1] == pytest.approx(2.82, abs=1e-10)

    def test_solubility_and_free_gases(self) -> None:
        ao2_37 = rbc.o2_solubility_dash(37.0)
        assert isinstance(ao2_37, float)
        assert ao2_37 == pytest.approx(1.37e-6 / 0.94, rel=1e-12)

        # Higher temperature lowers gas solubility
        assert rbc.o2_solubility_dash(40.0) < ao2_37
        assert rbc.co2_solubility_dash(40.0) < rbc.co2_solubility_dash(37.0)

        assert rbc.free_o2_dash(100.0, 37.0) == pytest.approx(ao2_37 * 100.0, rel=1e-12)
        assert rbc.free_co2_dash(40.0, 37.0) == pytest.approx(
            rbc.co2_solubility_dash(37.0) * 40.0, rel=1e-12
        )


class TestDashP50AndSaturation:
    def test_p50_standard_conditions(self) -> None:
        p50 = rbc.p50_dash()
        assert isinstance(p50, float)
        assert p50 == pytest.approx(rbc.STANDARD_P50, abs=1e-12)

        # Passing intracellular RBC pH directly (no warning at normal 7.24)
        p50_direct = rbc.p50_dash(ph=7.24, is_blood_ph=False)
        assert p50_direct == pytest.approx(rbc.STANDARD_P50, abs=1e-12)

    def test_high_rbc_ph_warning_when_is_blood_ph_false(self) -> None:
        # Passing plasma-like pH (7.43) with is_blood_ph=False emits a UserWarning
        with pytest.warns(UserWarning, match="is_blood_ph=False"):
            p50_val = rbc.p50_dash(ph=7.43, is_blood_ph=False)
        assert p50_val < rbc.STANDARD_P50

        with pytest.warns(UserWarning, match="is_blood_ph=False"):
            _ = rbc.so2_dash(40.0, ph=7.43, is_blood_ph=False)

        # Normal blood/plasma alkalosis with is_blood_ph=True must NOT warn
        # even though rbc_ph(7.60) = 7.399 > 7.35
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = rbc.p50_dash(ph=7.60, is_blood_ph=True)
            _ = rbc.so2_dash(40.0, ph=7.60, is_blood_ph=True)
        assert len(caught) == 0

    def test_p50_allosteric_directions(self) -> None:
        base = rbc.p50_dash()
        # Bohr effect: acidosis (lower pH) shifts curve right -> higher P50
        assert rbc.p50_dash(ph=7.2) > base
        assert rbc.p50_dash(ph=7.6) < base
        # Hypercapnia increases P50
        assert rbc.p50_dash(pco2=60.0) > base
        # Elevated 2,3-BPG increases P50
        assert rbc.p50_dash(bpg_mm=6.5) > base
        # Fever increases P50; hypothermia decreases P50
        assert rbc.p50_dash(temp_c=39.5) > base
        assert rbc.p50_dash(temp_c=33.0) < base

    def test_state_and_kwarg_override(self) -> None:
        exercise = rbc.PhysiologicalState(
            ph_plasma=7.15, pco2=50.0, temp_c=38.5, bpg_mm=6.0
        )
        p50_from_state = rbc.p50_dash(state=exercise)
        p50_from_kwargs = rbc.p50_dash(ph=7.15, pco2=50.0, temp_c=38.5, bpg_mm=6.0)
        assert p50_from_state == pytest.approx(p50_from_kwargs, rel=1e-14)

        # Explicit kwarg overrides the corresponding field on state
        p50_override = rbc.p50_dash(state=exercise, temp_c=37.0)
        p50_expected = rbc.p50_dash(ph=7.15, pco2=50.0, temp_c=37.0, bpg_mm=6.0)
        assert p50_override == pytest.approx(p50_expected, rel=1e-14)

        so2_state = rbc.so2_dash(40.0, state=exercise)
        so2_kwargs = rbc.so2_dash(40.0, ph=7.15, pco2=50.0, temp_c=38.5, bpg_mm=6.0)
        assert so2_state == pytest.approx(so2_kwargs, rel=1e-14)

    def test_so2_dash_landmarks_and_vectorization(self) -> None:
        # At PO2 = 0 -> SO2 = 0
        assert rbc.so2_dash(0.0) == 0.0
        # At PO2 = P50 -> SO2 = 0.5 exactly (for k4_var=True)
        assert rbc.so2_dash(rbc.STANDARD_P50) == pytest.approx(0.5, abs=1e-12)
        assert rbc.so2_dash(rbc.STANDARD_P50, as_percent=True) == pytest.approx(
            50.0, abs=1e-10
        )

        # Under altered physiological conditions, SO2(P50_altered) == 0.5
        p50_ex = rbc.p50_dash(ph=7.15, pco2=50.0, bpg_mm=6.0, temp_c=38.5)
        assert rbc.so2_dash(
            p50_ex, ph=7.15, pco2=50.0, bpg_mm=6.0, temp_c=38.5
        ) == pytest.approx(0.5, abs=1e-12)

        # Normal arterial (100 mmHg) & venous (40 mmHg) landmarks
        s_art = rbc.so2_dash(100.0)
        s_ven = rbc.so2_dash(40.0)
        assert 0.97 < s_art < 0.985
        assert 0.74 < s_ven < 0.77

        # Vectorized PO2 curve & broadcasting across pH
        po2_arr = np.array([0.0, 26.8, 40.0, 100.0])
        so2_arr = rbc.so2_dash(po2_arr)
        assert isinstance(so2_arr, np.ndarray)
        assert so2_arr.shape == (4,)
        assert np.all(np.diff(so2_arr) > 0)

        ph_arr = np.array([7.1, 7.4, 7.6])
        so2_ph = rbc.so2_dash(40.0, ph=ph_arr)
        assert isinstance(so2_ph, np.ndarray)
        assert np.all(np.diff(so2_ph) > 0)  # Higher pH -> left shift -> higher SO2

    def test_dash_equilibrium_result_fields(self) -> None:
        eq = rbc.dash_oxygen_equilibrium(100.0)
        assert isinstance(eq, rbc.DashEquilibriumResult)
        assert eq.so2 == pytest.approx(rbc.so2_dash(100.0), rel=1e-14)
        assert eq.p50 == pytest.approx(26.8, abs=1e-12)
        assert eq.ph_rbc == pytest.approx(7.24, abs=1e-12)
        assert eq.k4_prime > 0
        assert eq.k_hbo2 > 0

    def test_hill_dynamic_n_matches_dash_standard(self) -> None:
        po2 = np.linspace(0.0, 120.0, 25)
        s_hill_dyn = rbc.so2_hill(po2, p50=26.8, dynamic_n=True)
        s_dash = rbc.so2_dash(po2)
        np.testing.assert_allclose(s_hill_dyn, s_dash, rtol=1e-12, atol=1e-12)


class TestDashSolvers:
    def test_po2_dash_exact_roundtrip_variable_k4(self) -> None:
        po2_in = np.array([0.0, 5.0, 15.0, 26.8, 40.0, 75.0, 100.0, 200.0])
        so2_vals = rbc.so2_dash(po2_in)
        po2_out = rbc.po2_dash(so2_vals)
        assert isinstance(po2_out, np.ndarray)
        np.testing.assert_allclose(po2_out, po2_in, rtol=1e-10, atol=1e-10)

        # Scalar roundtrip under exercise acidosis + percent flag
        exercise = rbc.PhysiologicalState(
            ph_plasma=7.15, pco2=50.0, temp_c=38.5, bpg_mm=6.0
        )
        s_pct = rbc.so2_dash(45.0, state=exercise, as_percent=True)
        p_rec = rbc.po2_dash(s_pct, state=exercise, is_percent=True)
        assert isinstance(p_rec, float)
        assert p_rec == pytest.approx(45.0, rel=1e-10)

        # 50% saturation returns exact P50
        p50_ex = rbc.p50_dash(state=exercise)
        assert rbc.po2_dash(0.5, state=exercise) == pytest.approx(p50_ex, rel=1e-12)

    def test_po2_dash_exact_roundtrip_fixed_k4(self) -> None:
        po2_in = np.array([0.0, 10.0, 40.0, 100.0])
        so2_vals = rbc.so2_dash(po2_in, k4_var=False)
        po2_out = rbc.po2_dash(so2_vals, k4_var=False)
        np.testing.assert_allclose(po2_out, po2_in, rtol=1e-12, atol=1e-12)

    def test_po2_dash_broadcasting(self) -> None:
        ph_vals = np.array([7.15, 7.40, 7.55])
        po2_half = rbc.po2_dash(0.5, ph=ph_vals)
        p50_vals = rbc.p50_dash(ph=ph_vals)
        np.testing.assert_allclose(po2_half, p50_vals, rtol=1e-12)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            rbc.rbc_ph(4.0)
        with pytest.raises(ValueError):
            rbc.hill_n_dash(-1.0)
        with pytest.raises(ValueError):
            rbc.o2_solubility_dash(temp_c=0.0)
        with pytest.raises(ValueError):
            rbc.o2_solubility_dash(w_pl=0.0)
        with pytest.raises(ValueError):
            rbc.p50_dash(pco2=-5.0)
        with pytest.raises(ValueError):
            rbc.p50_dash(bpg_mm=-1.0)
        with pytest.raises(ValueError):
            rbc.so2_dash(-10.0)
        with pytest.raises(ValueError):
            rbc.po2_dash(-0.1)
        with pytest.raises(ValueError):
            rbc.po2_dash(1.0)
        with pytest.raises(ValueError):
            rbc.po2_dash(100.0, is_percent=True)

        # Reference parameter & solver tolerance validation
        with pytest.raises(ValueError):
            rbc.p50_dash(ph_s=4.0)
        with pytest.raises(ValueError):
            rbc.p50_dash(pco2_s=-1.0)
        with pytest.raises(ValueError):
            rbc.p50_dash(temp_s=0.0)
        with pytest.raises(ValueError):
            rbc.po2_dash(0.5, rtol=0.0)
        with pytest.raises(ValueError):
            rbc.po2_dash(0.5, xtol=-1e-9)

        # Non-finite (NaN / inf) rejection across Dash functions
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError):
                rbc.rbc_ph(bad)
            with pytest.raises(ValueError):
                rbc.hill_n_dash(bad)
            with pytest.raises(ValueError):
                rbc.free_o2_dash(bad)
            with pytest.raises(ValueError):
                rbc.free_co2_dash(bad)
            with pytest.raises(ValueError):
                rbc.p50_dash(pco2=bad)
            with pytest.raises(ValueError):
                rbc.so2_dash(bad)
            with pytest.raises(ValueError):
                rbc.po2_dash(bad)
            with pytest.raises(ValueError):
                rbc.po2_dash(0.5, rtol=bad)
