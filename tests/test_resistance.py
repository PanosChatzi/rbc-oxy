"""Unit & literature-benchmark tests for microvascular offloading resistance."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy as rbc
from rbc_oxy.capillary.resistance import (
    FLOWSCORE_ATTRITION_THRESHOLD_S,
    STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    STANDARD_TAU_OFFLOAD_S,
    STIEVANO_HT_REF,
    STIEVANO_MTC_REF,
    STIEVANO_MTC_ZERO_HCT,
    WATER_EQUIVALENT_PERMEABILITY_CM_S,
    OffloadingResistanceParams,
    capillary_mtc_hct,
    effective_diffusing_conductance,
    flowscore_offloading_resistance,
    hct_mtc_scaling_factor,
    membrane_offloading_resistance,
)


class TestMembraneAndFlowScoreResistance:
    """Tests for membrane O2 permeability & FlowScore resistance models."""

    def test_baseline_identities(self) -> None:
        r_mem = membrane_offloading_resistance(STANDARD_MEMBRANE_PERMEABILITY_CM_S)
        r_tau = flowscore_offloading_resistance(STANDARD_TAU_OFFLOAD_S)
        assert isinstance(r_mem, float)
        assert isinstance(r_tau, float)
        assert r_mem == pytest.approx(1.0, abs=1e-14)
        assert r_tau == pytest.approx(1.0, abs=1e-14)

        d_eff = effective_diffusing_conductance(0.25)
        assert isinstance(d_eff, float)
        assert d_eff == pytest.approx(0.25, abs=1e-14)
        assert (
            effective_diffusing_conductance(0.0, membrane_permeability_cm_s=0.05) == 0.0
        )

    def test_occhipinti_2025_table3_channel_block_ratios(self) -> None:
        """1 / R_mem should reproduce Occhipinti et al. (2025) k_HbO2 ratios."""
        k_wt = 4.0358
        benchmarks = [
            (0.1546, 4.0358 / k_wt),  # WT/Ctrl
            (0.1213, 3.6828 / k_wt),  # AQP1-KO
            (0.0983, 3.3582 / k_wt),  # RhAG-KO
            (0.0693, 2.7988 / k_wt),  # dKO
            (0.0281, 1.5282 / k_wt),  # WT + pCMBS
            (0.0673, 2.7533 / k_wt),  # WT + DIDS
            (0.0143, 0.8687 / k_wt),  # dKO + pCMBS
            (0.0376, 1.8937 / k_wt),  # dKO + DIDS
            (WATER_EQUIVALENT_PERMEABILITY_CM_S, 5.9953 / k_wt),  # H2O upper bound
        ]
        for pm, k_ratio in benchmarks:
            r_mem = float(membrane_offloading_resistance(pm))
            assert 1.0 / r_mem == pytest.approx(k_ratio, abs=0.035)

    def test_rabcuka_2025_storage_and_attrition_ordering(self) -> None:
        """Resistance should scale monotonically across fresh vs. stored RBCs."""
        fresh = float(flowscore_offloading_resistance(1.0))
        solx_d42 = float(flowscore_offloading_resistance(1.28))
        paggsm_d42 = float(flowscore_offloading_resistance(1.35))
        sagm_d42 = float(flowscore_offloading_resistance(1.66))
        assert 1.0 == fresh < solx_d42 < paggsm_d42 < sagm_d42
        assert pytest.approx(1.331) == FLOWSCORE_ATTRITION_THRESHOLD_S

    def test_stievano_2026_hct_mtc_anchors_and_low_hct_regime(self) -> None:
        k_zero = capillary_mtc_hct(0.0)
        k_ref = capillary_mtc_hct(STIEVANO_HT_REF)
        assert isinstance(k_zero, float)
        assert isinstance(k_ref, float)
        assert k_zero == pytest.approx(STIEVANO_MTC_ZERO_HCT, rel=1e-12)
        assert k_ref == pytest.approx(STIEVANO_MTC_REF, rel=1e-12)
        assert hct_mtc_scaling_factor(STIEVANO_HT_REF) == pytest.approx(1.0, rel=1e-12)

        # Low-Hct regime (Hd = 0.09) vs network ref (0.37) vs high-Hct (0.80..0.96)
        s_low = float(hct_mtc_scaling_factor(0.09))
        s_net = float(hct_mtc_scaling_factor(0.37))
        s_80 = float(hct_mtc_scaling_factor(0.80))
        s_96 = float(hct_mtc_scaling_factor(0.96))
        assert 0.0 < s_low < 0.60 < 1.0 < s_net < s_80 < s_96
        assert (s_96 - s_80) / s_80 < 0.10  # saturation across high-Hct range

    def test_series_partition_limits(self) -> None:
        # f_rbc = 0: extracapillary-only, invariant to intracapillary perturbations
        d_ext = effective_diffusing_conductance(
            0.25,
            membrane_permeability_cm_s=0.0281,
            tau_offload_s=1.66,
            hct=0.09,
            rbc_resistance_fraction=0.0,
        )
        assert d_ext == pytest.approx(0.25, rel=1e-14)

        # f_rbc = 1: pure multiplicative scaling D0 * s_hct / (R_mem * R_tau)
        pm = 0.0693
        tau = 1.35
        h = 0.20
        d_mult = effective_diffusing_conductance(
            0.25,
            membrane_permeability_cm_s=pm,
            tau_offload_s=tau,
            hct=h,
            rbc_resistance_fraction=1.0,
        )
        expected = (
            0.25
            * float(hct_mtc_scaling_factor(h))
            / (
                float(membrane_offloading_resistance(pm))
                * float(flowscore_offloading_resistance(tau))
            )
        )
        assert d_mult == pytest.approx(expected, rel=1e-12)

    def test_vectorization_broadcasting_and_immutability(self) -> None:
        pm_arr = np.array([0.1546, 0.0983, 0.0693, 0.0281], dtype=np.float64)
        pm_orig = pm_arr.copy()
        r_arr = membrane_offloading_resistance(pm_arr)
        assert isinstance(r_arr, np.ndarray)
        assert r_arr.dtype == np.float64
        assert np.all(np.diff(r_arr) > 0.0)
        np.testing.assert_array_equal(pm_arr, pm_orig)

        tau_grid = np.array([[1.0], [1.5]], dtype=np.float64)
        hct_grid = np.array([[0.09, 0.31, 0.45]], dtype=np.float64)
        d_grid = effective_diffusing_conductance(
            0.25,
            membrane_permeability_cm_s=pm_arr[0],
            tau_offload_s=tau_grid,
            hct=hct_grid,
        )
        assert isinstance(d_grid, np.ndarray)
        assert d_grid.shape == (2, 3)

    def test_invalid_inputs_raise_value_error(self) -> None:
        for bad in (-0.1, 0.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                membrane_offloading_resistance(bad)
            with pytest.raises(ValueError):
                flowscore_offloading_resistance(bad)
            with pytest.raises(ValueError):
                OffloadingResistanceParams(membrane_permeability_cm_s=bad)

        for bad_hct in (-0.01, 1.01, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                capillary_mtc_hct(bad_hct)

        with pytest.raises(ValueError):
            effective_diffusing_conductance(0.25, rbc_resistance_fraction=1.2)
        with pytest.raises(ValueError):
            effective_diffusing_conductance(
                0.25,
                params=OffloadingResistanceParams(),
                tau_offload_s=1.2,
            )


class TestCapillaryIntegrationBackwardCompat:
    """Verify backward-compatible integration into kinetics and coupled ODEs."""

    def test_capillary_offloading_default_parity_and_resistance_effect(self) -> None:
        base_v02 = rbc.simulate_capillary_offloading(
            po2_arterial=95.0, po2_tissue=20.0, transit_time_s=0.75
        )
        # Explicit default OffloadingResistanceParams() leaves kinetics unchanged
        res_default = rbc.simulate_capillary_offloading(
            po2_arterial=95.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
            resistance=OffloadingResistanceParams(),
        )
        np.testing.assert_allclose(base_v02.po2_mmhg, res_default.po2_mmhg, rtol=1e-12)

        # Channel blockade + slowed FlowScore reduces O2 unloading
        res_blocked = rbc.simulate_capillary_offloading(
            po2_arterial=95.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
            resistance=OffloadingResistanceParams(
                membrane_permeability_cm_s=0.0281, tau_offload_s=1.66
            ),
        )
        assert res_blocked.o2_unloaded_ml_dl < base_v02.o2_unloaded_ml_dl
        assert res_blocked.po2_mmhg[-1] > base_v02.po2_mmhg[-1]

    def test_coupled_capillary_resistance_and_low_hct_regime(self) -> None:
        base = rbc.simulate_coupled_capillary(n_points=51)
        res_default = rbc.simulate_coupled_capillary(
            n_points=51, resistance=OffloadingResistanceParams()
        )
        np.testing.assert_allclose(base.po2_mmhg, res_default.po2_mmhg, rtol=1e-12)

        low_hct = rbc.PhysiologicalState(hct=0.09)
        coupled_const = rbc.simulate_coupled_capillary(
            n_points=51, state=low_hct, hct_mtc_scaling=False
        )
        coupled_scaled = rbc.simulate_coupled_capillary(
            n_points=51, state=low_hct, hct_mtc_scaling=True
        )
        # Constant MTC overestimates capillary O2 extraction at Hd=0.09
        assert coupled_scaled.o2_unloaded_ml_dl < coupled_const.o2_unloaded_ml_dl
        assert coupled_scaled.po2_mmhg[-1] > coupled_const.po2_mmhg[-1]
