"""Tests for the coupled O2-CO2-pH microvascular capillary transit model."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import rbc_oxy
from rbc_oxy import (
    CoupledCapillaryResult,
    PhysiologicalState,
    simulate_capillary_offloading,
    simulate_coupled_capillary,
)


class TestCoupledCapillaryProfilesAndEffects:
    """Verify monotonicity, Bohr enhancement, and Haldane H+ buffering."""

    def test_monotonic_profiles_and_result_structure(self) -> None:
        res = simulate_coupled_capillary()
        assert isinstance(res, CoupledCapillaryResult)
        assert res.bohr_effect is True
        assert res.haldane_effect is True
        assert res.time_s.shape == (101,)
        assert res.fractional_distance[0] == pytest.approx(0.0)
        assert res.fractional_distance[-1] == pytest.approx(1.0)

        # PO2 and SO2 decrease monotonically along capillary transit
        assert np.all(np.diff(res.po2_mmhg) <= 1e-12)
        assert np.all(np.diff(res.so2) <= 1e-12)
        assert res.o2_unloaded_ml_dl > 0.0
        assert 0.0 < res.o2_extraction_ratio < 1.0

        # PCO2, CO2 content, and carbamino saturation increase monotonically;
        # net arterial-to-venous P50 rises and plasma pH falls
        assert np.all(np.diff(res.pco2_mmhg) >= -1e-12)
        assert np.all(np.diff(res.co2_content_ml_dl) >= -1e-12)
        assert np.all(np.diff(res.shbco2) >= -1e-12)
        assert res.p50_mmhg[-1] > res.p50_mmhg[0]
        assert res.ph_plasma[-1] < res.ph_plasma[0]
        assert res.co2_loaded_ml_dl > 0.0
        assert res.respiratory_exchange_ratio == pytest.approx(
            res.co2_loaded_ml_dl / res.o2_unloaded_ml_dl
        )

        # In RQ-coupled mode (and diffusive mode without Haldane rebound),
        # P50 and pH are also strictly monotonic along the entire capillary
        res_rq = simulate_coupled_capillary(respiratory_quotient=0.85)
        assert np.all(np.diff(res_rq.p50_mmhg) >= -1e-12)
        assert np.all(np.diff(res_rq.ph_plasma) <= 1e-12)
        res_no_haldane = simulate_coupled_capillary(haldane_effect=False)
        assert np.all(np.diff(res_no_haldane.p50_mmhg) >= -1e-12)
        assert np.all(np.diff(res_no_haldane.ph_plasma) <= 1e-12)

        with pytest.raises(FrozenInstanceError):
            res.o2_unloaded_ml_dl = 0.0  # type: ignore[misc]

    def test_bohr_effect_enhances_o2_unloading_and_p50(self) -> None:
        res_bohr = simulate_coupled_capillary(bohr_effect=True, haldane_effect=True)
        res_no_bohr = simulate_coupled_capillary(bohr_effect=False, haldane_effect=True)

        assert res_bohr.o2_unloaded_ml_dl > res_no_bohr.o2_unloaded_ml_dl
        assert res_bohr.p50_mmhg[-1] > res_no_bohr.p50_mmhg[-1]
        assert np.allclose(res_no_bohr.p50_mmhg, res_no_bohr.p50_mmhg[0])

    def test_haldane_effect_enhances_co2_loading_and_buffers_ph(self) -> None:
        res_haldane = simulate_coupled_capillary(bohr_effect=True, haldane_effect=True)
        res_no_haldane = simulate_coupled_capillary(
            bohr_effect=True, haldane_effect=False
        )

        assert res_haldane.co2_loaded_ml_dl > res_no_haldane.co2_loaded_ml_dl
        # Deoxygenated Hb binds H+, reducing the net arterial-to-venous pH drop
        assert res_haldane.ph_plasma[-1] > res_no_haldane.ph_plasma[-1]


class TestRQModeAndDegenerateParity:
    """Verify exact RQ mass balance and degenerate parity with O2-only model."""

    def test_respiratory_quotient_mass_balance(self) -> None:
        d_o2 = 0.25
        po2_tissue = 20.0
        rq = 0.85
        res = simulate_coupled_capillary(
            po2_arterial=100.0,
            po2_tissue=po2_tissue,
            o2_diffusing_conductance=d_o2,
            respiratory_quotient=rq,
            n_points=401,
        )
        assert res.respiratory_exchange_ratio == pytest.approx(rq, rel=1e-4)

        # Numerical integral of -dC_O2/dt = d_o2 * max(po2 - po2_tissue, 0)
        flux_o2 = d_o2 * np.maximum(res.po2_mmhg - po2_tissue, 0.0)
        integral_o2 = float(
            np.sum(0.5 * (flux_o2[:-1] + flux_o2[1:]) * np.diff(res.time_s))
        )
        assert res.o2_unloaded_ml_dl == pytest.approx(integral_o2, rel=1e-4)

    def test_degenerate_parity_with_simulate_capillary_offloading(self) -> None:
        coupled = simulate_coupled_capillary(
            po2_arterial=100.0,
            po2_tissue=20.0,
            pco2_arterial=40.0,
            pco2_tissue=40.0,
            transit_time_s=0.75,
            o2_diffusing_conductance=0.25,
            co2_diffusing_conductance=0.0,
            haldane_effect=False,
            bohr_effect=True,
            n_points=101,
        )
        o2_only = simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
            diffusing_conductance=0.25,
            model="dash",
            n_points=101,
        )
        np.testing.assert_allclose(coupled.po2_mmhg, o2_only.po2_mmhg, rtol=1e-5)
        assert coupled.o2_unloaded_ml_dl == pytest.approx(
            o2_only.o2_unloaded_ml_dl, rel=1e-5
        )
        np.testing.assert_allclose(coupled.pco2_mmhg, 40.0, rtol=1e-12)
        np.testing.assert_allclose(coupled.ph_plasma, 7.4, rtol=1e-12)


class TestEdgeCasesValidationAndExports:
    """Verify zero-conductance edge case, PhysiologicalState, and validation."""

    def test_zero_conductance_and_physiological_state(self) -> None:
        state = PhysiologicalState(
            ph_plasma=7.35, pco2=42.0, bpg_mm=5.2, temp_c=38.0, hb_g_dl=16.0, hct=0.48
        )
        res_zero = simulate_coupled_capillary(
            o2_diffusing_conductance=0.0,
            co2_diffusing_conductance=0.0,
            state=state,
        )
        np.testing.assert_allclose(res_zero.po2_mmhg, 100.0)
        np.testing.assert_allclose(res_zero.pco2_mmhg, 42.0)
        np.testing.assert_allclose(res_zero.ph_plasma, 7.35)
        assert res_zero.o2_unloaded_ml_dl == 0.0
        assert res_zero.co2_loaded_ml_dl == 0.0
        assert res_zero.respiratory_exchange_ratio == 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"po2_arterial": 0.0},
            {"po2_arterial": -10.0},
            {"po2_arterial": float("nan")},
            {"po2_tissue": -1.0},
            {"po2_tissue": 110.0},
            {"po2_tissue": float("inf")},
            {"pco2_arterial": 0.0},
            {"pco2_arterial": float("-inf")},
            {"pco2_tissue": 35.0},
            {"pco2_tissue": float("nan")},
            {"respiratory_quotient": -0.1},
            {"respiratory_quotient": float("nan")},
            {"transit_time_s": 0.0},
            {"transit_time_s": float("inf")},
            {"o2_diffusing_conductance": -0.1},
            {"o2_diffusing_conductance": float("nan")},
            {"co2_diffusing_conductance": -0.1},
            {"co2_diffusing_conductance": float("inf")},
            {"hufner": 0.0},
            {"o2_solubility": 0.0},
            {"n_points": 1},
            {"n_points": True},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            simulate_coupled_capillary(**kwargs)  # type: ignore[arg-type]

    def test_top_level_phase8_exports(self) -> None:
        for symbol in [
            "CO2_MOLAR_VOLUME_L_MOL",
            "CARBONIC_PK1_STD",
            "CO2TransportResult",
            "shbco2_dash",
            "dissolved_co2_dash",
            "bicarbonate_dash",
            "carbamino_co2_dash",
            "blood_co2_content_dash",
            "solve_blood_ph",
            "haldane_shift",
            "CoupledCapillaryResult",
            "simulate_coupled_capillary",
        ]:
            assert hasattr(rbc_oxy, symbol)
