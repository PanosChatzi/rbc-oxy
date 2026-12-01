"""Unit tests for capillary transit time and dynamic O2 offloading kinetics."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy as rbc


class TestCapillaryTransitTime:
    def test_richardson_reference_example(self) -> None:
        area = rbc.capillary_cross_sectional_area(6.0)
        assert isinstance(area, float)
        assert area == pytest.approx(np.pi * 9.0, rel=1e-14)

        # From man/compute_transit_time.Rd example:
        # d=6 um, density=200 / mm^2, flow=0.06416667 mL/s/g, tortuosity=1.2
        tau = rbc.capillary_transit_time(
            cap_diameter_um=6.0,
            cap_density_per_mm2=200.0,
            blood_flow_ml_s_g=0.06416667,
            tortuosity=1.2,
        )
        expected = ((np.pi * 9.0 * 200.0) / 1_000_000.0) * 1.2 / 0.06416667
        assert isinstance(tau, float)
        assert tau == pytest.approx(expected, rel=1e-14)
        assert tau == pytest.approx(0.10575334720897864, rel=1e-12)

    def test_directional_dependencies_and_volume_flow(self) -> None:
        base = rbc.capillary_transit_time(6.0, 300.0, 0.05, tortuosity=1.2)
        # Higher capillary density -> longer transit time
        assert rbc.capillary_transit_time(6.0, 450.0, 0.05) > base
        # Higher blood flow -> shorter transit time
        assert rbc.capillary_transit_time(6.0, 300.0, 0.10) < base
        # Higher tortuosity -> longer transit time
        assert rbc.capillary_transit_time(6.0, 300.0, 0.05, tortuosity=1.6) > base

        tau_vf = rbc.transit_time_from_volume_flow(0.05, 0.10)
        assert isinstance(tau_vf, float)
        assert tau_vf == pytest.approx(0.5, rel=1e-14)

    def test_vectorization_and_validation(self) -> None:
        flows = np.array([0.02, 0.05, 0.10])
        taus = rbc.capillary_transit_time(6.0, 300.0, flows)
        assert isinstance(taus, np.ndarray)
        assert taus.dtype == np.float64
        assert np.all(np.diff(taus) < 0)

        tau_vf_vec = rbc.transit_time_from_volume_flow(
            np.array([0.0, 0.04, 0.08]), 0.04
        )
        np.testing.assert_allclose(tau_vf_vec, [0.0, 1.0, 2.0])

        with pytest.raises(ValueError):
            rbc.capillary_cross_sectional_area(0.0)
        with pytest.raises(ValueError):
            rbc.capillary_transit_time(-6.0, 200.0, 0.05)
        with pytest.raises(ValueError):
            rbc.capillary_transit_time(6.0, 0.0, 0.05)
        with pytest.raises(ValueError):
            rbc.capillary_transit_time(6.0, 200.0, 0.0)
        with pytest.raises(ValueError):
            rbc.capillary_transit_time(6.0, 200.0, 0.05, tortuosity=-1.0)
        with pytest.raises(ValueError):
            rbc.transit_time_from_volume_flow(-0.1, 0.1)
        with pytest.raises(ValueError):
            rbc.transit_time_from_volume_flow(0.1, 0.0)


class TestCapillaryKinetics:
    def test_monotonic_profile_and_mass_conservation(self) -> None:
        conductance = 0.25
        po2_tissue = 20.0
        prof = rbc.simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=po2_tissue,
            transit_time_s=0.75,
            diffusing_conductance=conductance,
            model="dash",
        )
        assert isinstance(prof, rbc.CapillaryProfileResult)
        assert prof.po2_mmhg.shape == (101,)
        assert prof.fractional_distance[0] == pytest.approx(0.0)
        assert prof.fractional_distance[-1] == pytest.approx(1.0)
        assert np.all(np.diff(prof.po2_mmhg) < 0)
        assert np.all(np.diff(prof.so2) < 0)
        assert np.all(np.diff(prof.co2_ml_dl) < 0)
        assert np.all(prof.po2_mmhg >= po2_tissue)
        assert prof.o2_unloaded_ml_dl > 0.0
        assert 0.0 < prof.extraction_ratio < 1.0

        # Mass conservation: integral of D * (PO2 - PO2_tissue) dt == CO2(0) - CO2(T)
        integrated_flux = float(
            np.trapezoid(conductance * (prof.po2_mmhg - po2_tissue), prof.time_s)
        )
        assert prof.o2_unloaded_ml_dl == pytest.approx(integrated_flux, rel=1e-2)

    def test_zero_conductance_and_hill_model(self) -> None:
        prof_zero = rbc.simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
            diffusing_conductance=0.0,
        )
        np.testing.assert_allclose(prof_zero.po2_mmhg, 100.0)
        assert prof_zero.o2_unloaded_ml_dl == pytest.approx(0.0, abs=1e-12)
        assert prof_zero.extraction_ratio == pytest.approx(0.0, abs=1e-12)

        prof_hill = rbc.simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
            diffusing_conductance=0.25,
            model="hill",
        )
        assert prof_hill.model == "hill"
        assert prof_hill.o2_unloaded_ml_dl > 0.0

    def test_bohr_right_shift_enhances_o2_unloading(self) -> None:
        rest_state = rbc.PhysiologicalState()
        exercise_state = rbc.PhysiologicalState(
            ph_plasma=7.15, pco2=50.0, temp_c=38.5, bpg_mm=6.0
        )
        prof_rest = rbc.simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=20.0,
            transit_time_s=0.5,
            diffusing_conductance=0.25,
            model="dash",
            state=rest_state,
        )
        prof_ex = rbc.simulate_capillary_offloading(
            po2_arterial=100.0,
            po2_tissue=20.0,
            transit_time_s=0.5,
            diffusing_conductance=0.25,
            model="dash",
            state=exercise_state,
        )
        # Right-shifted ODC maintains higher driving PO2 gradient and extracts more O2
        assert prof_ex.o2_unloaded_ml_dl > prof_rest.o2_unloaded_ml_dl
        assert prof_ex.extraction_ratio > prof_rest.extraction_ratio

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(po2_arterial=0.0)
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(po2_tissue=-1.0)
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(po2_arterial=30.0, po2_tissue=40.0)
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(transit_time_s=0.0)
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(diffusing_conductance=-0.1)
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(model="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rbc.simulate_capillary_offloading(n_points=1)
