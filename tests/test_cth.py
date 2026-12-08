"""Unit & mathematical-limit tests for Jespersen-Ostergaard Gamma CTH."""

from __future__ import annotations

import math

import numpy as np
import pytest

import rbc_oxy as rbc
from rbc_oxy.capillary.cth import CTHResult, gamma_transit_time_pdf, simulate_cth


class TestGammaTransitTimePDF:
    """Verify Gamma PDF normalization, mean, variance, and validation."""

    def test_pdf_normalization_mean_and_variance(self) -> None:
        mtt = 0.75
        cth = 0.25
        tau = np.linspace(1e-5, 5.0, 20000, dtype=np.float64)
        pdf = gamma_transit_time_pdf(tau, mtt_s=mtt, cth_s=cth)
        assert isinstance(pdf, np.ndarray)
        trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
        integral = float(trap(pdf, tau))
        mean = float(trap(tau * pdf, tau))
        var = float(trap(((tau - mean) ** 2) * pdf, tau))
        assert integral == pytest.approx(1.0, rel=1e-4)
        assert mean == pytest.approx(mtt, rel=1e-4)
        assert math.sqrt(var) == pytest.approx(cth, rel=1e-3)

    def test_scalar_and_invalid_pdf_inputs(self) -> None:
        val = gamma_transit_time_pdf(0.75, mtt_s=0.75, cth_s=0.25)
        assert isinstance(val, float)
        assert val > 0.0

        for bad in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                gamma_transit_time_pdf(bad)
        for bad_pos in (0.0, -0.5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                gamma_transit_time_pdf(0.5, mtt_s=bad_pos)
            with pytest.raises(ValueError):
                gamma_transit_time_pdf(0.5, cth_s=bad_pos)


class TestSimulateCTH:
    """Tests for Gamma CTH capillary extraction and mixed-venous inversion."""

    @pytest.mark.parametrize("mode", ["coupled", "kinetics"])
    def test_homogeneous_limit_convergence(self, mode: str) -> None:
        res_exact0 = simulate_cth(
            po2_arterial=95.0,
            po2_tissue=20.0,
            mtt_s=0.75,
            cth_s=0.0,
            mode=mode,  # type: ignore[arg-type]
        )
        assert isinstance(res_exact0, CTHResult)
        assert res_exact0.extraction_penalty == 0.0
        assert res_exact0.oer_effective == pytest.approx(
            res_exact0.oer_homogeneous, rel=1e-12
        )

        # Direct comparison with single-capillary reference
        if mode == "coupled":
            ref = rbc.simulate_coupled_capillary(
                po2_arterial=95.0, po2_tissue=20.0, transit_time_s=0.75
            )
            assert res_exact0.oer_effective == pytest.approx(
                ref.o2_extraction_ratio, rel=1e-9
            )
            assert res_exact0.pv_o2_mmhg == pytest.approx(
                float(ref.po2_mmhg[-1]), rel=1e-9
            )
        else:
            ref_k = rbc.simulate_capillary_offloading(
                po2_arterial=95.0, po2_tissue=20.0, transit_time_s=0.75
            )
            assert res_exact0.oer_effective == pytest.approx(
                ref_k.extraction_ratio, rel=1e-9
            )
            assert res_exact0.pv_o2_mmhg == pytest.approx(
                float(ref_k.po2_mmhg[-1]), rel=1e-9
            )

        # Smooth convergence as CV -> 0
        res_tiny = simulate_cth(
            po2_arterial=95.0,
            po2_tissue=20.0,
            mtt_s=0.75,
            cv=0.02,
            mode=mode,  # type: ignore[arg-type]
            n_quad=32,
        )
        assert res_tiny.oer_effective == pytest.approx(
            res_exact0.oer_homogeneous, abs=1e-3
        )
        assert abs(res_tiny.extraction_penalty) < 1e-3

    @pytest.mark.parametrize("mode", ["coupled", "kinetics"])
    def test_functional_shunting_monotonicity(self, mode: str) -> None:
        """Increasing CTH at fixed MTT strictly reduces OER and raises PvO2."""
        cth_levels = [0.0, 0.20, 0.45, 0.75, 1.10]
        results = [
            simulate_cth(
                po2_arterial=95.0,
                po2_tissue=20.0,
                mtt_s=0.75,
                cth_s=c,
                mode=mode,  # type: ignore[arg-type]
                n_quad=28,
            )
            for c in cth_levels
        ]
        oers = [r.oer_effective for r in results]
        penalties = [r.extraction_penalty for r in results]
        pvo2s = [r.pv_o2_mmhg for r in results]

        assert np.all(np.diff(oers) < 0.0)
        assert np.all(np.diff(penalties) > 0.0)
        assert np.all(np.diff(pvo2s) > 0.0)

    def test_quadrature_weights_and_venous_consistency(self) -> None:
        res = simulate_cth(
            po2_arterial=95.0,
            po2_tissue=18.0,
            mtt_s=0.75,
            cth_s=0.35,
            mode="kinetics",
            n_quad=32,
        )
        assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-12)
        assert np.all(res.weights > 0.0)
        assert np.all(np.diff(res.tau_nodes_s) > 0.0)
        assert 0.0 < res.mean_capillary_so2 < res.arterial_so2
        assert res.sv_o2 < res.mean_capillary_so2 < res.arterial_so2

        # True mixed-venous PvO2 / SvO2 must reproduce flow-weighted CvO2
        cvo2_check = float(rbc.blood_oxygen_content(res.pv_o2_mmhg, res.sv_o2))
        assert cvo2_check == pytest.approx(res.cv_o2_ml_dl, rel=1e-6)

    def test_cth_with_resistance_and_cv_alias(self) -> None:
        r_base = simulate_cth(mtt_s=0.80, cv=0.40, mode="kinetics", n_quad=24)
        assert r_base.cth_s == pytest.approx(0.32, rel=1e-12)

        r_res = simulate_cth(
            mtt_s=0.80,
            cv=0.40,
            mode="kinetics",
            resistance=rbc.OffloadingResistanceParams(
                membrane_permeability_cm_s=0.0281, tau_offload_s=1.66
            ),
            n_quad=24,
        )
        assert r_res.oer_effective < r_base.oer_effective

    def test_invalid_cth_inputs(self) -> None:
        with pytest.raises(ValueError, match="either 'cth_s' or 'cv'"):
            simulate_cth(cth_s=0.2, cv=0.3)
        with pytest.raises(ValueError, match="mode"):
            simulate_cth(mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_quad"):
            simulate_cth(n_quad=2)
        with pytest.raises(ValueError):
            simulate_cth(n_quad=True)  # type: ignore[arg-type]
        for bad in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                simulate_cth(cth_s=bad)
            with pytest.raises(ValueError):
                simulate_cth(cv=bad)
