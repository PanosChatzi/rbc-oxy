"""Unit tests for whole-blood CO2 transport, buffering, and Haldane shift."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState
from rbc_oxy.transport import (
    CARBONIC_PK1_STD,
    CO2_MOLAR_VOLUME_L_MOL,
    CO2TransportResult,
    bicarbonate_dash,
    blood_co2_content_dash,
    carbamino_co2_dash,
    dissolved_co2_dash,
    haldane_shift,
    shbco2_dash,
    solve_blood_ph,
)

NON_FINITE = (float("nan"), float("inf"), float("-inf"))


class TestCO2SpeciationLandmarks:
    """Dash (2016) SHbCO2 and arterial/venous whole-blood CO2 content landmarks."""

    def test_shbco2_dash_landmarks(self) -> None:
        s_art = shbco2_dash(40.0, po2=100.0, ph=7.4, temp_c=37.0)
        s_deoxy = shbco2_dash(40.0, po2=0.0, ph=7.4, temp_c=37.0)
        s_ven = shbco2_dash(46.0, po2=40.0, ph=7.37, temp_c=37.0)

        assert type(s_art) is float
        assert type(s_deoxy) is float
        assert type(s_ven) is float
        assert s_art == pytest.approx(0.0468, abs=2e-3)
        assert s_deoxy == pytest.approx(0.1319, abs=2e-3)
        assert s_ven == pytest.approx(0.0716, abs=2e-3)

        assert shbco2_dash(40.0, po2=100.0, as_percent=True) == pytest.approx(
            s_art * 100.0, rel=1e-14
        )
        assert shbco2_dash(0.0, po2=100.0) == 0.0

    def test_arterial_vs_venous_whole_blood_co2_and_partitions(self) -> None:
        art = blood_co2_content_dash(40.0, po2=100.0, ph=7.4)
        ven = blood_co2_content_dash(46.0, po2=40.0, ph=7.37)

        assert isinstance(art, CO2TransportResult)
        assert 42.0 < art.total_co2 < 48.0
        assert 46.0 < ven.total_co2 < 52.0
        assert ven.total_co2 > art.total_co2

        # Exact additive decomposition
        assert art.total_co2 == pytest.approx(
            art.dissolved_co2 + art.bicarbonate_co2 + art.carbamino_co2, rel=1e-14
        )
        assert ven.total_co2 == pytest.approx(
            ven.dissolved_co2 + ven.bicarbonate_co2 + ven.carbamino_co2, rel=1e-14
        )

        # Total CO2 pool partition (~4-8% dissolved, ~88-95% HCO3-, ~1.5-6% carbamino)
        assert 0.04 <= art.dissolved_co2 / art.total_co2 <= 0.08
        assert 0.88 <= art.bicarbonate_co2 / art.total_co2 <= 0.95
        assert 0.015 <= art.carbamino_co2 / art.total_co2 <= 0.06

        # Arteriovenous delta CO2 partition (~8-12% dissolved, ~70-82% HCO3-,
        # ~10-20% carbamino)
        delta_tot = ven.total_co2 - art.total_co2
        delta_dis = ven.dissolved_co2 - art.dissolved_co2
        delta_bic = ven.bicarbonate_co2 - art.bicarbonate_co2
        delta_crb = ven.carbamino_co2 - art.carbamino_co2

        assert 0.08 <= delta_dis / delta_tot <= 0.12
        assert 0.70 <= delta_bic / delta_tot <= 0.82
        assert 0.10 <= delta_crb / delta_tot <= 0.20

    def test_molar_conversion_and_result_immutability(self) -> None:
        scale = CO2_MOLAR_VOLUME_L_MOL * 100.0
        assert pytest.approx(6.0907, rel=1e-14) == CARBONIC_PK1_STD

        assert dissolved_co2_dash(40.0) == pytest.approx(
            dissolved_co2_dash(40.0, as_molar=True) * scale, rel=1e-13
        )
        assert bicarbonate_dash(40.0) == pytest.approx(
            bicarbonate_dash(40.0, as_molar=True) * scale, rel=1e-13
        )
        assert carbamino_co2_dash(40.0, po2=100.0) == pytest.approx(
            carbamino_co2_dash(40.0, po2=100.0, as_molar=True) * scale, rel=1e-13
        )

        res_ml = blood_co2_content_dash(40.0, po2=100.0)
        res_mol = blood_co2_content_dash(40.0, po2=100.0, as_molar=True)
        assert res_ml.total_co2 == pytest.approx(res_mol.total_co2 * scale, rel=1e-13)
        assert res_ml.dissolved_co2 == pytest.approx(
            res_mol.dissolved_co2 * scale, rel=1e-13
        )
        assert res_ml.bicarbonate_co2 == pytest.approx(
            res_mol.bicarbonate_co2 * scale, rel=1e-13
        )
        assert res_ml.carbamino_co2 == pytest.approx(
            res_mol.carbamino_co2 * scale, rel=1e-13
        )
        assert res_ml.shbco2 == pytest.approx(res_mol.shbco2, rel=1e-14)

        with pytest.raises(FrozenInstanceError):
            res_ml.total_co2 = 0.0  # type: ignore[misc]


class TestHaldaneShiftAndClosedBufferPH:
    """Haldane shift sign, magnitude, and closed-buffer Van Slyke pH solver."""

    def test_solve_blood_ph_landmarks(self) -> None:
        # Exact identity at arterial reference
        ph_ref = solve_blood_ph(40.0, 100.0)
        assert type(ph_ref) is float
        assert ph_ref == pytest.approx(7.40, abs=1e-12)

        # Venous blood (PCO2=46, PO2=40): Haldane H+ uptake buffers acidification
        ph_coupled = solve_blood_ph(46.0, 40.0, haldane_coupled=True)
        ph_uncoupled = solve_blood_ph(46.0, 40.0, haldane_coupled=False)
        assert ph_coupled == pytest.approx(7.371, abs=0.005)
        assert ph_uncoupled == pytest.approx(7.362, abs=0.005)
        assert ph_coupled > ph_uncoupled

    def test_haldane_shift_sign_and_closed_buffer_amplification(self) -> None:
        iso_pos = haldane_shift(40.0, po2_low=40.0, po2_high=100.0)
        iso_zero = haldane_shift(40.0, po2_low=100.0, po2_high=100.0)
        iso_neg = haldane_shift(40.0, po2_low=100.0, po2_high=40.0)

        assert type(iso_pos) is float
        assert iso_pos > 0.0
        assert iso_zero == 0.0
        assert iso_neg < 0.0
        assert iso_neg == pytest.approx(-iso_pos, rel=1e-13)

        closed_pos = haldane_shift(
            40.0, po2_low=40.0, po2_high=100.0, closed_buffer=True
        )
        closed_zero = haldane_shift(
            40.0, po2_low=100.0, po2_high=100.0, closed_buffer=True
        )
        closed_neg = haldane_shift(
            40.0, po2_low=100.0, po2_high=40.0, closed_buffer=True
        )

        assert type(closed_pos) is float
        assert closed_pos > 0.0
        assert closed_zero == pytest.approx(0.0, abs=1e-12)
        assert closed_neg < 0.0
        # Closed-buffer shift is ~2-3x larger than isohydric shift
        ratio = closed_pos / iso_pos
        assert 1.8 < ratio < 4.0

        # Molar scale consistency
        assert closed_pos == pytest.approx(
            haldane_shift(
                40.0,
                po2_low=40.0,
                po2_high=100.0,
                closed_buffer=True,
                as_molar=True,
            )
            * CO2_MOLAR_VOLUME_L_MOL
            * 100.0,
            rel=1e-13,
        )


class TestStateVectorizationAndValidation:
    """PhysiologicalState integration, broadcasting, non-mutation, and validation."""

    def test_state_integration_and_explicit_override(self) -> None:
        assert blood_co2_content_dash(40.0, state=STANDARD_STATE).total_co2 == (
            pytest.approx(blood_co2_content_dash(40.0).total_co2, rel=1e-14)
        )

        custom = PhysiologicalState(
            ph_plasma=7.3, pco2=45.0, temp_c=38.0, bpg_mm=5.5, hb_g_dl=12.0, hct=0.36
        )
        res_state = blood_co2_content_dash(45.0, po2=50.0, state=custom)
        res_kw = blood_co2_content_dash(
            45.0,
            po2=50.0,
            ph=7.3,
            bpg_mm=5.5,
            temp_c=38.0,
            hb_g_dl=12.0,
            hct=0.36,
        )
        assert res_state.total_co2 == pytest.approx(res_kw.total_co2, rel=1e-14)

        # Explicit kwarg overrides state
        res_ovr = blood_co2_content_dash(45.0, po2=50.0, hb_g_dl=15.0, state=custom)
        assert res_ovr.carbamino_co2 > res_state.carbamino_co2

        # Dyshemoglobin state lowers functional_hb_g_dl in solve_blood_ph Haldane term
        co_state = PhysiologicalState(hb_g_dl=15.0, f_cohb=0.40)
        ph_norm = solve_blood_ph(40.0, 20.0)
        ph_co = solve_blood_ph(40.0, 20.0, state=co_state)
        assert ph_co < ph_norm

    def test_vectorization_broadcasting_and_non_mutation(self) -> None:
        pco2_col = np.array([[35.0], [40.0], [46.0]])
        po2_row = np.array([[40.0, 100.0]])
        pco2_orig = pco2_col.copy()
        po2_orig = po2_row.copy()

        res = blood_co2_content_dash(pco2_col, po2=po2_row)
        for field in (
            res.total_co2,
            res.dissolved_co2,
            res.bicarbonate_co2,
            res.carbamino_co2,
            res.shbco2,
        ):
            assert isinstance(field, np.ndarray)
            assert field.dtype == np.float64
            assert field.shape == (3, 2)

        ph_grid = solve_blood_ph(pco2_col, po2_row)
        assert isinstance(ph_grid, np.ndarray)
        assert ph_grid.dtype == np.float64
        assert ph_grid.shape == (3, 2)

        hs_vec = haldane_shift(
            pco2=np.array([40.0, 46.0]),
            po2_low=40.0,
            po2_high=100.0,
            closed_buffer=True,
        )
        assert isinstance(hs_vec, np.ndarray)
        assert hs_vec.dtype == np.float64
        assert hs_vec.shape == (2,)
        assert np.all(hs_vec > 0.0)

        np.testing.assert_array_equal(pco2_col, pco2_orig)
        np.testing.assert_array_equal(po2_row, po2_orig)

    def test_bounds_and_non_finite_validation(self) -> None:
        with pytest.raises(ValueError):
            shbco2_dash(-1.0)
        with pytest.raises(ValueError):
            shbco2_dash(40.0, po2=-1.0)
        with pytest.raises(ValueError):
            shbco2_dash(40.0, ph=4.5)
        with pytest.raises(ValueError):
            shbco2_dash(40.0, bpg_mm=-0.1)
        with pytest.raises(ValueError):
            shbco2_dash(40.0, temp_c=60.0)
        with pytest.raises(ValueError):
            shbco2_dash(40.0, w_pl=0.0)
        with pytest.raises(ValueError):
            dissolved_co2_dash(-1.0)
        with pytest.raises(ValueError):
            dissolved_co2_dash(40.0, hct=1.0)
        with pytest.raises(ValueError):
            bicarbonate_dash(40.0, water_rbc=0.0)
        with pytest.raises(ValueError):
            carbamino_co2_dash(40.0, hb_g_dl=-1.0)
        with pytest.raises(ValueError):
            solve_blood_ph(0.0, 40.0)
        with pytest.raises(ValueError):
            solve_blood_ph(40.0, 40.0, ph_ref=9.0)
        with pytest.raises(ValueError):
            haldane_shift(0.0, closed_buffer=True)

        for bad in NON_FINITE:
            with pytest.raises(ValueError):
                shbco2_dash(bad)
            with pytest.raises(ValueError):
                dissolved_co2_dash(40.0, temp_c=bad)
            with pytest.raises(ValueError):
                bicarbonate_dash(40.0, ph=bad)
            with pytest.raises(ValueError):
                carbamino_co2_dash(40.0, hb_g_dl=bad)
            with pytest.raises(ValueError):
                blood_co2_content_dash(40.0, po2=bad)
            with pytest.raises(ValueError):
                solve_blood_ph(40.0, bad)
            with pytest.raises(ValueError):
                solve_blood_ph(40.0, 40.0, pco2_ref=bad)
            with pytest.raises(ValueError):
                haldane_shift(40.0, po2_low=bad)
