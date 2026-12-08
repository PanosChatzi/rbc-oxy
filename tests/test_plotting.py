"""Tests for the dual-backend plotting module (Matplotlib & Plotly)."""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go

import rbc_oxy
from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState
from rbc_oxy.plotting import (
    ODCCurveData,
    ODCPanelSpec,
    ODCShiftData,
    plot_capillary_profile,
    plot_coupled_capillary,
    plot_cth_extraction,
    plot_nirs_decomposition,
    plot_nirs_occlusion,
    plot_odc,
    plot_odc_panel,
    plot_odc_shift,
    plot_wagner_diagram,
    prepare_odc_curve,
    prepare_odc_curves,
    prepare_odc_shift,
    save_publication_figure,
)


class TestPlottingDataPrep:
    def test_prepare_odc_curve_dash_default(self) -> None:
        curve = prepare_odc_curve()
        assert isinstance(curve, ODCCurveData)
        assert curve.po2.shape == (201,)
        assert curve.so2.shape == (201,)
        assert curve.po2[0] == 0.0
        assert curve.po2[-1] == 100.0
        assert np.isclose(curve.so2[0], 0.0, atol=1e-9)
        assert 95.0 < curve.so2[-1] < 99.0
        assert 25.0 < curve.p50 < 28.0

    def test_prepare_odc_curve_fraction_and_hill(self) -> None:
        curve = prepare_odc_curve(
            model="hill",
            p50=30.0,
            n=2.7,
            as_percent=False,
            po2_max=120.0,
            n_points=121,
        )
        assert curve.p50 == pytest.approx(30.0)
        assert curve.so2.max() <= 1.0
        # At PO2 = 30.0 mmHg (index 30), SO2 must be exactly 0.5
        assert curve.so2[30] == pytest.approx(0.5, rel=1e-12)

    def test_prepare_odc_curves_mapping(self) -> None:
        exercise = PhysiologicalState(
            ph_plasma=7.25, pco2=48.0, bpg_mm=5.2, temp_c=38.5
        )
        curves = prepare_odc_curves({"Rest": STANDARD_STATE, "Exercise": exercise})
        assert len(curves) == 2
        assert curves[0].label == "Rest"
        assert curves[1].label == "Exercise"
        assert curves[1].p50 > curves[0].p50

    def test_prepare_odc_shift_dash_and_hill(self) -> None:
        exercise = PhysiologicalState(
            ph_plasma=7.20, pco2=50.0, bpg_mm=5.5, temp_c=39.0
        )
        shift = prepare_odc_shift(STANDARD_STATE, exercise)
        assert isinstance(shift, ODCShiftData)
        assert shift.delta_p50 > 5.0
        assert shift.arrow_y == pytest.approx(85.0)

        hill_shift = prepare_odc_shift(
            model="hill",
            p50_baseline=26.8,
            p50_shifted=32.0,
            as_percent=False,
        )
        assert hill_shift.delta_p50 == pytest.approx(5.2)
        assert hill_shift.arrow_y == pytest.approx(0.85)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unsupported plotting backend"):
            plot_odc(backend="bokeh")
        with pytest.raises(ValueError, match="Unsupported dissociation model"):
            prepare_odc_curve(model="unknown_model")
        with pytest.raises(ValueError, match="po2_max"):
            prepare_odc_curve(po2_max=0.0)
        with pytest.raises(ValueError, match="n_points"):
            prepare_odc_curve(n_points=1)
        with pytest.raises(ValueError, match="at least one entry"):
            prepare_odc_curves({})
        with pytest.raises(ValueError, match="shifted PhysiologicalState"):
            prepare_odc_shift(STANDARD_STATE, None)
        with pytest.raises(ValueError, match="p50_shifted"):
            prepare_odc_shift(model="hill", p50_baseline=26.8)
        with pytest.raises(TypeError, match="CapillaryProfileResult"):
            plot_capillary_profile("not-a-profile")  # type: ignore[arg-type]


class TestMatplotlibBackend:
    def test_plot_odc_single_and_multi(self) -> None:
        exercise = PhysiologicalState(ph_plasma=7.25, temp_c=38.5)
        fig, ax = plot_odc(
            {"Control": STANDARD_STATE, "Exercise": exercise},
            backend="matplotlib",
            show_p50=True,
            show_p50_labels=True,
            title="Oxygen-Hemoglobin Dissociation",
        )
        assert fig is not None
        assert ax.get_xlim() == (0.0, 100.0)
        assert ax.get_ylim() == (0.0, 100.0)
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
        # 2 ODC curves + 2 vertical P50 lines
        assert len(ax.lines) == 4
        plt.close(fig)

    def test_plot_odc_shift_and_export(self, tmp_path: Path) -> None:
        acidosis = PhysiologicalState(ph_plasma=7.20, pco2=50.0, temp_c=38.5)
        fig, ax = plot_odc_shift(
            STANDARD_STATE,
            acidosis,
            backend="matplotlib",
            baseline_label="Pre-exercise",
            shifted_label="Post-exercise",
            shifted_linestyle="dashed",
            title="Bohr + Temperature Shift",
        )
        assert len(ax.lines) == 4
        out_svg = save_publication_figure(fig, tmp_path / "odc_shift.svg")
        assert out_svg.exists()
        assert out_svg.stat().st_size > 0
        plt.close(fig)

    def test_plot_odc_on_existing_axes_fraction(self) -> None:
        fig_ext, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig_ret, ax_ret = plot_odc(
            model="hill",
            p50=[24.0, 26.8, 32.0],
            as_percent=False,
            ax=axes[0],
        )
        assert fig_ret is fig_ext
        assert ax_ret is axes[0]
        assert ax_ret.get_ylim() == (0.0, 1.0)
        plt.close(fig_ext)

    def test_plot_capillary_profile_mpl(self) -> None:
        profile = rbc_oxy.simulate_capillary_offloading(
            po2_arterial=95.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
        )
        fig, ax = plot_capillary_profile(
            profile,
            backend="matplotlib",
            title="Capillary Offloading",
        )
        assert len(fig.axes) == 2
        assert ax.get_xlim() == (0.0, 1.0)
        plt.close(fig)


class TestPlotlyBackend:
    def test_plot_odc_plotly(self) -> None:
        exercise = PhysiologicalState(ph_plasma=7.25, temp_c=38.5)
        fig = plot_odc(
            {"Rest": STANDARD_STATE, "Exercise": exercise},
            backend="plotly",
            show_p50=True,
            title="Interactive ODC",
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        assert fig.layout.title.text == "Interactive ODC"
        assert len(fig.layout.shapes) == 2  # Two P50 vlines

    def test_plot_odc_shift_plotly(self) -> None:
        fig = plot_odc_shift(
            model="hill",
            p50_baseline=26.8,
            p50_shifted=32.0,
            backend="plotly",
            title="Hill Rightward Shift",
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        # Shift arrow + delta P50 text annotation
        assert len(fig.layout.annotations) == 2

    def test_plot_capillary_profile_plotly(self) -> None:
        profile = rbc_oxy.simulate_capillary_offloading(
            po2_arterial=95.0,
            po2_tissue=20.0,
            transit_time_s=0.75,
        )
        fig = plot_capillary_profile(
            profile,
            backend="plotly",
            title="Interactive Capillary Profile",
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        assert fig.layout.yaxis2.side == "right"


class TestOptionalDependencyIsolation:
    def test_core_import_does_not_eagerly_import_plotting_libs(self) -> None:
        code = (
            "import sys, rbc_oxy; "
            "assert 'matplotlib' not in sys.modules; "
            "assert 'plotly' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_missing_matplotlib_raises_helpful_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def fake_import(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("matplotlib"):
                raise ImportError("simulated missing matplotlib")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError, match=r'rbc-oxy\[plot\]'):
            plot_odc(backend="matplotlib")


class TestPhase10PlottingExtensions:
    @pytest.mark.parametrize("model", ["severinghaus", "kelman", "adair"])
    def test_classic_models_plot_odc_and_shift_dual_backend(
        self, model: str
    ) -> None:
        acidosis = PhysiologicalState(ph_plasma=7.20, pco2=50.0, temp_c=38.5)
        fig_mpl, ax_mpl = plot_odc(
            {"Rest": STANDARD_STATE, "Acidosis": acidosis},
            backend="matplotlib",
            model=model,
        )
        assert len(ax_mpl.lines) == 4
        plt.close(fig_mpl)

        fig_ply = plot_odc(
            {"Rest": STANDARD_STATE, "Acidosis": acidosis},
            backend="plotly",
            model=model,
        )
        assert isinstance(fig_ply, go.Figure)
        assert len(fig_ply.data) == 2

        fig_sh_mpl, ax_sh_mpl = plot_odc_shift(
            STANDARD_STATE, acidosis, backend="matplotlib", model=model
        )
        assert len(ax_sh_mpl.lines) == 4
        plt.close(fig_sh_mpl)

        fig_sh_ply = plot_odc_shift(
            STANDARD_STATE, acidosis, backend="plotly", model=model
        )
        assert isinstance(fig_sh_ply, go.Figure)
        assert len(fig_sh_ply.data) == 2

    def test_plot_odc_panel_dual_backend_and_svg_export(
        self, tmp_path: Path
    ) -> None:
        acid = PhysiologicalState(ph_plasma=7.20)
        heat = PhysiologicalState(temp_c=39.5)
        bpg = PhysiologicalState(bpg_mm=7.0)
        co2 = PhysiologicalState(pco2=60.0)
        panels = [
            ODCPanelSpec(prepare_odc_shift(STANDARD_STATE, acid), tag="A.", title="pH"),
            ODCPanelSpec(
                prepare_odc_shift(STANDARD_STATE, heat), tag="B.", title="Temp"
            ),
            prepare_odc_shift(STANDARD_STATE, bpg),
            prepare_odc_shift(STANDARD_STATE, co2),
        ]

        fig_mpl, axes_mpl = plot_odc_panel(
            panels, backend="matplotlib", suptitle="Allosteric Panels"
        )
        assert axes_mpl.shape == (2, 2)
        out_svg = save_publication_figure(
            fig_mpl, tmp_path / "odc_panels.svg", dpi=320
        )
        assert out_svg.exists()
        assert out_svg.stat().st_size > 0
        plt.close(fig_mpl)

        fig_ply = plot_odc_panel(
            panels, backend="plotly", suptitle="Interactive Panels"
        )
        assert isinstance(fig_ply, go.Figure)
        assert len(fig_ply.data) == 8

    @pytest.mark.parametrize("vo2_unit", ["l_min", "ml_min"])
    @pytest.mark.parametrize("method", ["linear", "bohr"])
    def test_plot_wagner_diagram_dual_backend(
        self, vo2_unit: str, method: str
    ) -> None:
        ex_st = PhysiologicalState(
            ph_plasma=7.25, pco2=45.0, temp_c=38.5, bpg_mm=5.5
        )
        res_base = rbc_oxy.wagner_vo2max(
            20.0, 70.0, 100.0, state=ex_st, method=method  # type: ignore[arg-type]
        )
        res_hi = rbc_oxy.wagner_vo2max(
            25.0, 90.0, 100.0, state=ex_st, method=method  # type: ignore[arg-type]
        )

        # Single WagnerResult
        fig_s, ax_s = plot_wagner_diagram(
            res_base, backend="matplotlib", vo2_unit=vo2_unit
        )
        assert len(ax_s.lines) == 2
        plt.close(fig_s)

        # Mapping overlay
        overlay = {"Baseline": res_base, "Trained": res_hi}
        fig_m, ax_m = plot_wagner_diagram(
            overlay, backend="matplotlib", vo2_unit=vo2_unit
        )
        assert len(ax_m.lines) == 4
        plt.close(fig_m)

        fig_p = plot_wagner_diagram(
            overlay, backend="plotly", vo2_unit=vo2_unit
        )
        assert isinstance(fig_p, go.Figure)
        assert len(fig_p.data) == 6  # 2 curves + 1 marker per condition

    def test_plot_coupled_capillary_dual_backend(self) -> None:
        prof = rbc_oxy.simulate_coupled_capillary(n_points=51)
        fig_m, axes_m = plot_coupled_capillary(
            prof, backend="matplotlib", title="Coupled Capillary"
        )
        assert axes_m.shape == (2, 2)
        assert len(fig_m.axes) == 6  # 4 primary + 2 twin axes
        plt.close(fig_m)

        fig_p = plot_coupled_capillary(
            prof, backend="plotly", as_percent=False, title="Interactive Coupled"
        )
        assert isinstance(fig_p, go.Figure)
        assert len(fig_p.data) == 8

    def test_phase10_validation_and_top_level_exports(self) -> None:
        shift = prepare_odc_shift(
            STANDARD_STATE, PhysiologicalState(ph_plasma=7.2)
        )
        with pytest.raises(ValueError, match="between 1 and 4"):
            plot_odc_panel([])
        with pytest.raises(ValueError, match="between 1 and 4"):
            plot_odc_panel([shift] * 5)

        w_res = rbc_oxy.wagner_vo2max(20.0, 70.0, 100.0)
        with pytest.raises(ValueError, match="vo2_unit"):
            plot_wagner_diagram(w_res, vo2_unit="dl_min")
        with pytest.raises(TypeError, match="WagnerResult"):
            plot_wagner_diagram("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="CoupledCapillaryResult"):
            plot_coupled_capillary("bad")  # type: ignore[arg-type]

        for sym in (
            "ODCPanelSpec",
            "plot_odc_panel",
            "plot_wagner_diagram",
            "plot_coupled_capillary",
            "plot_cth_extraction",
            "plot_nirs_occlusion",
            "plot_nirs_decomposition",
        ):
            assert hasattr(rbc_oxy, sym)
            assert hasattr(rbc_oxy.plotting, sym)

    def test_v03_cth_and_nirs_plots_dual_backend(self) -> None:
        cth_1 = rbc_oxy.simulate_cth(mtt_s=0.75, cth_s=0.25, mode="kinetics", n_quad=16)
        cth_2 = rbc_oxy.simulate_cth(mtt_s=0.75, cth_s=0.55, mode="kinetics", n_quad=16)

        # Single CTHResult
        fig_c1, axes_c1 = plot_cth_extraction(cth_1, backend="matplotlib")
        assert len(axes_c1) == 2
        plt.close(fig_c1)
        fig_c1p = plot_cth_extraction(cth_1, backend="plotly")
        assert isinstance(fig_c1p, go.Figure)

        # CTH sweep Mapping
        cth_map = {"Low CTH": cth_1, "High CTH": cth_2}
        fig_cm, _ = plot_cth_extraction(cth_map, backend="matplotlib")
        plt.close(fig_cm)
        fig_cp = plot_cth_extraction(cth_map, backend="plotly")
        assert isinstance(fig_cp, go.Figure)

        # Occlusion NIRS single + Mapping
        occ_base = rbc_oxy.simulate_arterial_occlusion_nirs(t_occ_s=120.0, n_points=51)
        occ_blk = rbc_oxy.simulate_arterial_occlusion_nirs(
            t_occ_s=120.0,
            resistance=rbc_oxy.OffloadingResistanceParams(membrane_permeability_cm_s=0.05),
            n_points=51,
        )
        fig_o1, _ = plot_nirs_occlusion(occ_base, backend="matplotlib")
        plt.close(fig_o1)
        fig_o1p = plot_nirs_occlusion(occ_base, backend="plotly")
        assert isinstance(fig_o1p, go.Figure)

        occ_map = {"Control": occ_base, "Blocked": occ_blk}
        fig_om, _ = plot_nirs_occlusion(occ_map, backend="matplotlib")
        plt.close(fig_om)
        fig_op = plot_nirs_occlusion(occ_map, backend="plotly")
        assert isinstance(fig_op, go.Figure)

        # NIRS decomposition single + Mapping
        nirs_1 = rbc_oxy.predict_nirs_from_capillary(cth_1, po2_tissue=15.0)
        nirs_2 = rbc_oxy.predict_nirs_from_capillary(
            cth_2,
            po2_tissue=10.0,
            config=rbc_oxy.NIRSOpticalConfig(fiber_type="type_i"),
        )
        fig_d1, _ = plot_nirs_decomposition(nirs_1, backend="matplotlib")
        plt.close(fig_d1)
        fig_dm, _ = plot_nirs_decomposition(
            {"VL": nirs_1, "Type I": nirs_2}, backend="matplotlib"
        )
        plt.close(fig_dm)
        fig_dp = plot_nirs_decomposition(
            {"VL": nirs_1, "Type I": nirs_2}, backend="plotly"
        )
        assert isinstance(fig_dp, go.Figure)

        with pytest.raises(TypeError, match="CTHResult"):
            plot_cth_extraction("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="ArterialOcclusionNIRSResult"):
            plot_nirs_occlusion("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="NIRSForwardResult"):
            plot_nirs_decomposition("bad")  # type: ignore[arg-type]
