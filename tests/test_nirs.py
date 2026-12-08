"""Unit & biophysical conservation tests for the coupled Hb + Mb NIRS subpackage."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy as rbc
from rbc_oxy.nirs import (
    FIBER_TYPE_PRESETS,
    MYOGLOBIN_P50_MMHG,
    NIRSForwardResult,
    NIRSOpticalConfig,
    myoglobin_oxygen_content,
    po2_myoglobin,
    predict_nirs_from_capillary,
    predict_nirs_from_saturations,
    simulate_arterial_occlusion_nirs,
    so2_myoglobin,
)


class TestMyoglobinEquilibrium:
    """Tests for Al-Shammari (2026) myoglobin O2 equilibrium and fiber presets."""

    def test_landmarks_and_exact_roundtrip(self) -> None:
        assert so2_myoglobin(0.0) == 0.0
        assert so2_myoglobin(MYOGLOBIN_P50_MMHG) == pytest.approx(0.5, abs=1e-14)
        assert so2_myoglobin(MYOGLOBIN_P50_MMHG, as_percent=True) == pytest.approx(
            50.0, abs=1e-12
        )

        p_grid = np.array([0.0, 0.5, 2.0, 5.3, 15.0, 40.0], dtype=np.float64)
        s_grid = so2_myoglobin(p_grid)
        assert isinstance(s_grid, np.ndarray)
        p_back = po2_myoglobin(s_grid)
        np.testing.assert_allclose(p_back, p_grid, rtol=1e-12, atol=1e-12)

        s_pct = so2_myoglobin(p_grid, as_percent=True)
        p_back_pct = po2_myoglobin(s_pct, is_percent=True)
        np.testing.assert_allclose(p_back_pct, p_grid, rtol=1e-12, atol=1e-12)

    def test_fiber_type_presets_ordering(self) -> None:
        assert (
            FIBER_TYPE_PRESETS["type_i"].mb_conc_um
            > FIBER_TYPE_PRESETS["mixed_vl"].mb_conc_um
            > FIBER_TYPE_PRESETS["type_iia"].mb_conc_um
            > FIBER_TYPE_PRESETS["type_iibx"].mb_conc_um
        )
        c_i = myoglobin_oxygen_content(
            5.3, mb_conc_um=FIBER_TYPE_PRESETS["type_i"].mb_conc_um
        )
        assert isinstance(c_i, float)
        assert c_i == pytest.approx(0.5 * 0.0102, rel=1e-6)

    def test_invalid_myoglobin_inputs(self) -> None:
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                so2_myoglobin(bad)
        for bad_s in (-0.01, 1.0, 1.2, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                po2_myoglobin(bad_s)


class TestFlowingNIRSForwardModel:
    """Tests for optical-compartment CW-NIRS forward mapping."""

    def test_chromophore_conservation_and_modes(self) -> None:
        prof = rbc.simulate_capillary_offloading(n_points=51)
        coupled = rbc.simulate_coupled_capillary(n_points=51)
        cth = rbc.simulate_cth(mtt_s=0.75, cth_s=0.30, mode="kinetics", n_quad=20)

        for res_in in (prof, coupled, cth):
            nirs = predict_nirs_from_capillary(res_in, po2_tissue=15.0)
            assert isinstance(nirs, NIRSForwardResult)
            assert 0.0 <= nirs.tsi_pct <= 100.0
            assert nirs.o2hb_um + nirs.hhb_um == pytest.approx(nirs.thb_um, rel=1e-12)
            assert nirs.o2mb_um + nirs.hmb_um == pytest.approx(nirs.tmb_um, rel=1e-12)
            assert nirs.o2_heme_um + nirs.deoxy_heme_um == pytest.approx(
                nirs.total_heme_um, rel=1e-12
            )
            assert nirs.hb_signal_fraction + nirs.mb_signal_fraction == pytest.approx(
                1.0, rel=1e-12
            )
            assert nirs.hb_deoxy_fraction + nirs.mb_deoxy_fraction == pytest.approx(
                1.0, rel=1e-12
            )

    def test_fiber_type_mb_share_sensitivity(self) -> None:
        nirs_i = predict_nirs_from_saturations(
            0.70, 5.0, config=NIRSOpticalConfig(fiber_type="type_i")
        )
        nirs_iibx = predict_nirs_from_saturations(
            0.70, 5.0, config=NIRSOpticalConfig(fiber_type="type_iibx")
        )
        assert nirs_i.mb_signal_fraction > nirs_iibx.mb_signal_fraction
        assert nirs_i.tmb_um > nirs_iibx.tmb_um

    def test_config_and_type_validation(self) -> None:
        with pytest.raises(ValueError, match="must equal 1.0"):
            NIRSOpticalConfig(
                arterial_weight=0.2, capillary_weight=0.2, venous_weight=0.2
            )
        with pytest.raises(TypeError, match="CapillaryProfileResult"):
            predict_nirs_from_capillary("invalid")  # type: ignore[arg-type]


class TestZeroFlowArterialOcclusionNIRS:
    """Tests for closed-compartment zero-flow arterial occlusion (occ5)."""

    def test_exact_o2_mass_conservation(self) -> None:
        occ = simulate_arterial_occlusion_nirs(
            t_occ_s=300.0,
            po2_cap_initial=50.0,
            po2_tissue_initial=30.0,
            vo2_tissue_ml_o2_ml_s=5.0e-5,
            n_points=301,
        )
        store_drop = float(
            occ.total_o2_store_ml_o2_ml[0] - occ.total_o2_store_ml_o2_ml[-1]
        )
        consumed = float(occ.cumulative_o2_consumed_ml_o2_ml[-1])
        assert store_drop > 0.0
        assert store_drop == pytest.approx(consumed, rel=1e-3, abs=1e-6)

        # Chromophore monotonicity over 5-min occlusion
        assert occ.tsi_pct[-1] < occ.tsi_pct[0]
        assert occ.delta_deoxy_heme_um[-1] > 0.0
        assert occ.delta_hhb_um[-1] > 0.0
        assert occ.so2_hb[-1] < occ.so2_hb[0]
        assert occ.so2_mb[-1] < occ.so2_mb[0]

    def test_zero_vo2_pure_equilibration_limit(self) -> None:
        occ_eq = simulate_arterial_occlusion_nirs(
            t_occ_s=300.0,
            po2_cap_initial=45.0,
            po2_tissue_initial=15.0,
            vo2_tissue_ml_o2_ml_s=0.0,
            n_points=101,
        )
        # With zero consumption, total muscle O2 store is conserved exactly
        np.testing.assert_allclose(
            occ_eq.total_o2_store_ml_o2_ml,
            occ_eq.total_o2_store_ml_o2_ml[0],
            rtol=1e-4,
        )
        # Capillary and tissue equilibrate toward a common PO2
        assert abs(occ_eq.po2_cap_mmhg[-1] - occ_eq.po2_tissue_mmhg[-1]) < 1.0

    def test_paradox_probe_resistance_direction_in_occ5(self) -> None:
        """Higher RBC resistance widens Pcap - Ptis and lowers ΔHHb at matched M0."""
        occ_ctrl = simulate_arterial_occlusion_nirs(
            t_occ_s=300.0,
            vo2_tissue_ml_o2_ml_s=5.0e-5,
            n_points=151,
        )
        occ_blocked = simulate_arterial_occlusion_nirs(
            t_occ_s=300.0,
            vo2_tissue_ml_o2_ml_s=5.0e-5,
            resistance=rbc.OffloadingResistanceParams(
                membrane_permeability_cm_s=0.0281,
                tau_offload_s=1.66,
                rbc_resistance_fraction=0.75,
            ),
            n_points=151,
        )
        grad_ctrl = occ_ctrl.po2_cap_mmhg - occ_ctrl.po2_tissue_mmhg
        grad_blocked = occ_blocked.po2_cap_mmhg - occ_blocked.po2_tissue_mmhg
        assert float(np.mean(grad_blocked[10:])) > float(np.mean(grad_ctrl[10:]))
        # Capillary Hb unloads less under higher membrane resistance (occ5 HHb < 0)
        assert occ_blocked.delta_hhb_um[50] < occ_ctrl.delta_hhb_um[50]

    def test_invalid_occlusion_inputs(self) -> None:
        for bad in (0.0, -10.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                simulate_arterial_occlusion_nirs(t_occ_s=bad)
        for bad_nn in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                simulate_arterial_occlusion_nirs(po2_cap_initial=bad_nn)
            with pytest.raises(ValueError):
                simulate_arterial_occlusion_nirs(vo2_tissue_ml_o2_ml_s=bad_nn)
