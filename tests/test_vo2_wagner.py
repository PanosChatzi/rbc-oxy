"""Tests for Fick O2 consumption and Wagner VO2max equilibrium models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import rbc_oxy
from rbc_oxy import (
    FickResult,
    PhysiologicalState,
    WagnerResult,
    alveolar_po2,
    barometric_pressure_altitude,
    fick_from_states,
    vo2_fick,
    wagner_vo2max,
)


class TestFickModels:
    """Verify vo2_fick and fick_from_states landmarks, vectorization, and shifts."""

    def test_vo2_fick_resting_landmark_and_vectorization(self) -> None:
        vo2_abs = vo2_fick(5.0, 20.0, 15.0)
        assert isinstance(vo2_abs, float)
        assert vo2_abs == pytest.approx(250.0, rel=1e-14)

        vo2_rel = vo2_fick(5.0, 20.0, 15.0, body_mass_kg=70.0)
        assert isinstance(vo2_rel, float)
        assert vo2_rel == pytest.approx(250.0 / 70.0, rel=1e-14)

        q_arr = np.array([5.0, 10.0, 20.0], dtype=np.float64)
        q_copy = q_arr.copy()
        ca = np.array([[20.0], [18.0]], dtype=np.float64)
        cv = 14.0
        out = vo2_fick(q_arr, ca, cv)
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.float64
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out[0], q_arr * 6.0 * 10.0)
        np.testing.assert_allclose(out[1], q_arr * 4.0 * 10.0)
        np.testing.assert_array_equal(q_arr, q_copy)

    def test_fick_from_states_bohr_and_dyshemoglobin(self) -> None:
        res_std = fick_from_states(5.0, body_mass_kg=70.0)
        assert isinstance(res_std, FickResult)
        assert res_std.vo2_l_min == pytest.approx(res_std.vo2_ml_min / 1000.0)
        assert res_std.vo2_ml_kg_min == pytest.approx(res_std.vo2_ml_min / 70.0)
        assert res_std.av_o2_diff_ml_dl == pytest.approx(
            res_std.cao2_ml_dl - res_std.cvo2_ml_dl
        )
        assert res_std.extraction_ratio == pytest.approx(
            res_std.av_o2_diff_ml_dl / res_std.cao2_ml_dl
        )

        # Venous Bohr shift (acidosis + hypercapnia) facilitates O2 unloading
        art = PhysiologicalState()
        ven_acid = PhysiologicalState(ph_plasma=7.30, pco2=48.0, temp_c=38.0)
        res_bohr = fick_from_states(5.0, arterial_state=art, venous_state=ven_acid)
        assert res_bohr.cao2_ml_dl == pytest.approx(res_std.cao2_ml_dl)
        assert res_bohr.cvo2_ml_dl < res_std.cvo2_ml_dl
        assert res_bohr.vo2_ml_min > res_std.vo2_ml_min

        # 10% MetHb reduces functional Hb and arterial O2 content
        met_state = PhysiologicalState(f_methb=0.10)
        res_met = fick_from_states(5.0, arterial_state=met_state)
        assert res_met.cao2_ml_dl < res_std.cao2_ml_dl
        assert res_met.do2_ml_min < res_std.do2_ml_min

        with pytest.raises(FrozenInstanceError):
            res_std.vo2_ml_min = 0.0  # type: ignore[misc]


class TestWagnerVO2max:
    """Verify Wagner equilibrium landmarks, self-consistency, and sensitivities."""

    def test_exercise_landmarks_linear_and_bohr(self) -> None:
        ex_state = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5
        )
        res_lin = wagner_vo2max(
            20.0,
            70.0,
            100.0,
            state=ex_state,
            method="linear",
            body_mass_kg=70.0,
        )
        assert isinstance(res_lin, WagnerResult)
        assert res_lin.method == "linear"
        assert res_lin.vo2max_ml_min == pytest.approx(2974.0, abs=15.0)
        assert res_lin.pvo2_mmhg == pytest.approx(21.24, abs=0.15)
        assert res_lin.vo2max_l_min == pytest.approx(res_lin.vo2max_ml_min / 1000.0)
        assert res_lin.vo2max_ml_kg_min == pytest.approx(res_lin.vo2max_ml_min / 70.0)

        res_bohr = wagner_vo2max(
            20.0,
            70.0,
            100.0,
            state=ex_state,
            method="bohr",
            body_mass_kg=70.0,
        )
        assert res_bohr.method == "bohr"
        assert res_bohr.vo2max_ml_min == pytest.approx(2780.0, abs=25.0)
        assert res_bohr.pvo2_mmhg == pytest.approx(23.58, abs=0.25)
        assert (res_bohr.mean_pcap_o2_mmhg / res_bohr.pvo2_mmhg) == pytest.approx(
            1.68, abs=0.05
        )

    @pytest.mark.parametrize("method", ["linear", "bohr"])
    def test_intersection_self_consistency_and_grid(self, method: str) -> None:
        ex_state = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5
        )
        res = wagner_vo2max(
            20.0,
            70.0,
            100.0,
            state=ex_state,
            po2_mito=1.5,
            method=method,  # type: ignore[arg-type]
            n_points=51,
        )
        conv_at_pv = res.cardiac_output_l_min * (res.cao2_ml_dl - res.cvo2_ml_dl) * 10.0
        diff_at_pv = res.dmo2_ml_min_mmhg * (
            res.mean_pcap_o2_mmhg - res.po2_mito_mmhg
        )
        assert conv_at_pv == pytest.approx(res.vo2max_ml_min, rel=1e-7)
        assert diff_at_pv == pytest.approx(res.vo2max_ml_min, rel=1e-7)
        assert res.extraction_ratio == pytest.approx(
            res.vo2max_ml_min / res.do2_ml_min, rel=1e-12
        )

        assert res.pvo2_grid_mmhg.shape == (51,)
        assert res.convective_vo2_ml_min.shape == (51,)
        assert res.diffusive_vo2_ml_min.shape == (51,)
        assert res.pvo2_grid_mmhg[0] == 0.0
        assert res.pvo2_grid_mmhg[-1] == pytest.approx(res.po2_arterial_mmhg)
        assert res.convective_vo2_ml_min[-1] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("method", ["linear", "bohr"])
    def test_directional_sensitivities(self, method: str) -> None:
        base_state = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5
        )
        base = wagner_vo2max(20.0, 70.0, 100.0, state=base_state, method=method)  # type: ignore[arg-type]

        # Higher cardiac output -> higher VO2max and higher PvO2
        hi_q = wagner_vo2max(25.0, 70.0, 100.0, state=base_state, method=method)  # type: ignore[arg-type]
        assert hi_q.vo2max_ml_min > base.vo2max_ml_min
        assert hi_q.pvo2_mmhg > base.pvo2_mmhg

        # Higher DMO2 -> higher VO2max, lower PvO2, higher extraction ratio
        hi_dm = wagner_vo2max(20.0, 100.0, 100.0, state=base_state, method=method)  # type: ignore[arg-type]
        assert hi_dm.vo2max_ml_min > base.vo2max_ml_min
        assert hi_dm.pvo2_mmhg < base.pvo2_mmhg
        assert hi_dm.extraction_ratio > base.extraction_ratio

        # Higher Hb -> higher VO2max
        hi_hb_st = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5, hb_g_dl=18.0
        )
        hi_hb = wagner_vo2max(20.0, 70.0, 100.0, state=hi_hb_st, method=method)  # type: ignore[arg-type]
        assert hi_hb.vo2max_ml_min > base.vo2max_ml_min

        # Altitude hypoxia (3000 m) coupled with alveolar_po2 -> lower VO2max
        pb_3000 = barometric_pressure_altitude(3000.0)
        pao2_3000 = alveolar_po2(barometric_pressure_mmhg=pb_3000)
        pa_3000 = max(pao2_3000 - 5.0, 1.0)
        alt = wagner_vo2max(20.0, 70.0, pa_3000, state=base_state, method=method)  # type: ignore[arg-type]
        assert alt.vo2max_ml_min < base.vo2max_ml_min

        # Elevated MetHb / COHb -> lower VO2max
        met_st = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5, f_methb=0.15
        )
        co_st = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5, f_cohb=0.15
        )
        assert (
            wagner_vo2max(20.0, 70.0, 100.0, state=met_st, method=method).vo2max_ml_min  # type: ignore[arg-type]
            < base.vo2max_ml_min
        )
        assert (
            wagner_vo2max(20.0, 70.0, 100.0, state=co_st, method=method).vo2max_ml_min  # type: ignore[arg-type]
            < base.vo2max_ml_min
        )

        # Rightward Bohr shift (normal arterial + acidotic/high-BPG venous)
        # increases VO2max and PvO2 compared with unshifted venous blood
        sea_art = PhysiologicalState()
        no_shift = wagner_vo2max(
            20.0,
            70.0,
            100.0,
            arterial_state=sea_art,
            venous_state=sea_art,
            method=method,  # type: ignore[arg-type]
        )
        right_ven = PhysiologicalState(ph_plasma=7.20, pco2=50.0, bpg_mm=6.5)
        with_bohr = wagner_vo2max(
            20.0,
            70.0,
            100.0,
            arterial_state=sea_art,
            venous_state=right_ven,
            method=method,  # type: ignore[arg-type]
        )
        assert with_bohr.vo2max_ml_min > no_shift.vo2max_ml_min
        assert with_bohr.pvo2_mmhg > no_shift.pvo2_mmhg


class TestEdgeCasesValidationAndExports:
    """Verify zero-flow, zero-diffusion, bounds errors, and Phase 9 exports."""

    def test_zero_flow_and_zero_diffusion_edge_cases(self) -> None:
        z_flow = wagner_vo2max(0.0, 70.0, 100.0, po2_mito=2.0, method="linear")
        assert z_flow.vo2max_ml_min == 0.0
        assert z_flow.pvo2_mmhg == pytest.approx(1.0)
        assert z_flow.extraction_ratio == 0.0

        z_flow_bohr = wagner_vo2max(0.0, 70.0, 100.0, po2_mito=2.0, method="bohr")
        assert z_flow_bohr.vo2max_ml_min == 0.0
        assert z_flow_bohr.pvo2_mmhg == pytest.approx(2.0)

        z_diff = wagner_vo2max(20.0, 0.0, 100.0)
        assert z_diff.vo2max_ml_min == 0.0
        assert z_diff.pvo2_mmhg == pytest.approx(100.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"cardiac_output_l_min": -1.0},
            {"cardiac_output_l_min": float("nan")},
            {"dmo2_ml_min_mmhg": -0.5},
            {"dmo2_ml_min_mmhg": float("inf")},
            {"po2_arterial": 0.0},
            {"po2_arterial": float("-inf")},
            {"po2_mito": -0.1},
            {"po2_mito": 100.0},
            {"po2_mito": float("nan")},
            {"k_cap": 0.0},
            {"method": "invalid"},
            {"body_mass_kg": 0.0},
            {"hufner": 0.0},
            {"solubility": -0.001},
            {"n_points": 1},
            {"n_points": True},
        ],
    )
    def test_wagner_invalid_inputs_raise_value_error(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            wagner_vo2max(**kwargs)  # type: ignore[arg-type]

    def test_fick_invalid_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            vo2_fick(-1.0, 20.0, 15.0)
        with pytest.raises(ValueError):
            vo2_fick(5.0, 15.0, 20.0)
        with pytest.raises(ValueError):
            vo2_fick(5.0, 20.0, -1.0)
        with pytest.raises(ValueError):
            vo2_fick(5.0, 20.0, 15.0, body_mass_kg=0.0)
        with pytest.raises(ValueError):
            vo2_fick(float("nan"), 20.0, 15.0)
        with pytest.raises(ValueError):
            fick_from_states(5.0, po2_arterial=40.0, po2_venous=100.0)
        with pytest.raises(ValueError):
            fick_from_states(float("inf"))
        with pytest.raises(ValueError):
            fick_from_states(5.0, body_mass_kg=-70.0)

    def test_top_level_phase9_exports(self) -> None:
        for symbol in [
            "SEA_LEVEL_PRESSURE_MMHG",
            "WATER_VAPOR_PRESSURE_37C_MMHG",
            "STANDARD_FIO2",
            "STANDARD_RER",
            "barometric_pressure_altitude",
            "water_vapor_pressure",
            "alveolar_po2",
            "arterial_po2_from_alveolar",
            "FickResult",
            "WagnerResult",
            "vo2_fick",
            "fick_from_states",
            "wagner_vo2max",
        ]:
            assert hasattr(rbc_oxy, symbol)
            assert hasattr(rbc_oxy.transport, symbol)
