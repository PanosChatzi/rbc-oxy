"""End-to-end tests for all six tabs of the Streamlit explorer app."""

from __future__ import annotations

import pytest

import rbc_oxy as rbc

pytest.importorskip("streamlit")


@pytest.mark.parametrize(
    "model_choice", ["dash", "hill", "severinghaus", "kelman", "adair"]
)
def test_all_streamlit_tabs_execute_cleanly(model_choice: str) -> None:
    from rbc_oxy.app import streamlit_app

    assert "Standard Rest" in streamlit_app.PRESETS
    assert "Heavy Exercise" in streamlit_app.PRESETS
    assert callable(streamlit_app.main)

    state = streamlit_app.PRESETS["Heavy Exercise"]

    # Tab 1: ODC shift & SVG export
    odc_res = streamlit_app.compute_odc_tab(
        state,
        model_choice=model_choice,  # type: ignore[arg-type]
        preset_name="Heavy Exercise",
        hill_p50=30.0,
        hill_n=2.7,
    )
    assert 20.0 < odc_res["p50_cur"] < 45.0
    assert odc_res["svg_bytes"].startswith(b"<?xml") or b"<svg" in odc_res["svg_bytes"]
    assert len(odc_res["fig_plotly"].data) == 2

    # Tab 2: Blood oxygen transport capacity
    tr_res = streamlit_app.compute_transport_tab(
        state,
        po2_art=100.0,
        po2_ven=40.0,
        cardiac_output=5.0,
        model_choice=model_choice,  # type: ignore[arg-type]
        hill_p50=30.0,
        hill_n=2.7,
    )
    assert tr_res["cao2_dash"] > tr_res["cvo2_dash"] > 0.0
    assert tr_res["do2"] > 0.0
    assert 0.0 < tr_res["oer_pct"] < 100.0
    assert tr_res["cao2_dunn"] > tr_res["cvo2_dunn"] > 0.0

    # Tab 3: Capillary offloading profile
    cap_res = streamlit_app.compute_capillary_tab(
        state,
        po2_arterial=95.0,
        po2_tissue=20.0,
        transit_time_s=0.75,
        diffusing_conductance=0.25,
        model_choice=model_choice,  # type: ignore[arg-type]
        hill_p50=30.0,
        hill_n=2.7,
    )
    profile = cap_res["profile"]
    assert profile.o2_unloaded_ml_dl > 0.0
    assert 0.0 < profile.extraction_ratio < 1.0
    assert len(cap_res["fig_cap"].data) == 2


def test_all_presets_valid_in_dash() -> None:
    from rbc_oxy.app import streamlit_app

    for name, state in streamlit_app.PRESETS.items():
        p50 = float(rbc.p50_dash(state=state))
        assert 15.0 < p50 < 45.0, f"Unexpected P50 for preset {name}: {p50}"


def test_clamp_hb_fractions() -> None:
    from rbc_oxy.app import streamlit_app

    f_co, f_met, f_hbf, clamped = streamlit_app._clamp_hb_fractions(10.0, 15.0, 30.0)
    assert not clamped
    assert f_co == pytest.approx(0.10)
    assert f_met == pytest.approx(0.15)
    assert f_hbf == pytest.approx(0.30)

    f_co2, f_met2, f_hbf2, clamped2 = streamlit_app._clamp_hb_fractions(
        40.0, 30.0, 80.0
    )
    assert clamped2
    assert f_co2 == pytest.approx(0.40)
    assert f_met2 == pytest.approx(0.30)
    assert f_hbf2 == pytest.approx(0.30)
    assert f_co2 + f_met2 + f_hbf2 == pytest.approx(1.0)


def test_dyshemoglobin_tab_with_variants() -> None:
    from rbc_oxy.app import streamlit_app

    state = rbc.PhysiologicalState(f_cohb=0.10, f_methb=0.15, f_hbf=0.20)
    res = streamlit_app.compute_dyshemoglobin_tab(state)

    assert set(res["p50_models"].keys()) == {"Dash", "Severinghaus", "Kelman", "Adair"}
    for name, p50_val in res["p50_models"].items():
        assert 20.0 < p50_val < 35.0, f"Unexpected P50 for {name}: {p50_val}"

    assert res["p50_dyshemoglobin"] is not None
    assert 0.0 < res["p50_dyshemoglobin"] < res["p50_models"]["Dash"]
    assert res["functional_hb_g_dl"] == pytest.approx(state.hb_g_dl * 0.75)
    assert res["so2_art_func"] > res["fo2hb_art"] > 0.0
    assert len(res["fig_plotly"].data) == 7
    assert res["svg_bytes"].startswith(b"<?xml") or b"<svg" in res["svg_bytes"]

    # Boundary: 100% dyshemoglobin (COHb=50%, MetHb=50%) does not raise
    all_dys_state = rbc.PhysiologicalState(f_cohb=0.50, f_methb=0.50)
    all_dys_res = streamlit_app.compute_dyshemoglobin_tab(all_dys_state)
    assert all_dys_res["p50_dyshemoglobin"] is None
    assert all_dys_res["functional_hb_g_dl"] == pytest.approx(0.0)


def test_coupled_capillary_tab() -> None:
    from rbc_oxy.app import streamlit_app

    state = streamlit_app.PRESETS["Standard Rest"]
    res = streamlit_app.compute_coupled_capillary_tab(
        state,
        po2_arterial=95.0,
        po2_tissue=20.0,
        pco2_tissue=46.0,
        transit_time_s=0.75,
        bohr_effect=True,
        haldane_effect=True,
    )

    profile = res["profile"]
    assert profile.o2_unloaded_ml_dl > 0.0
    assert profile.co2_loaded_ml_dl > 0.0
    assert 0.5 < profile.respiratory_exchange_ratio < 1.5

    co2_art = res["co2_art"]
    co2_ven = res["co2_ven"]
    assert float(co2_ven.total_co2) > float(co2_art.total_co2) > 0.0
    assert float(co2_art.dissolved_co2) > 0.0
    assert float(co2_art.bicarbonate_co2) > 0.0
    assert float(co2_art.carbamino_co2) > 0.0

    assert res["haldane_closed_buffer"] > res["haldane_isohydric"] > 0.0
    assert len(res["fig_plotly"].data) >= 6
    assert res["svg_bytes"].startswith(b"<?xml") or b"<svg" in res["svg_bytes"]


@pytest.mark.parametrize("method", ["linear", "bohr"])
def test_wagner_tab_altitude_and_methb(method: str) -> None:
    from rbc_oxy.app import streamlit_app

    state = rbc.PhysiologicalState(f_methb=0.15)
    res = streamlit_app.compute_wagner_tab(
        state,
        cardiac_output_l_min=20.0,
        dmo2_ml_min_mmhg=70.0,
        altitude_m=3000.0,
        po2_mito=0.0,
        method=method,  # type: ignore[arg-type]
        body_mass_kg=70.0,
    )

    assert res["pb_mmhg"] < 760.0
    assert 0.0 < res["po2_arterial"] < res["pao2_alveolar"] < 100.0

    base = res["base_result"]
    cur = res["cur_result"]
    assert 0.0 < cur.vo2max_l_min < base.vo2max_l_min
    assert cur.vo2max_ml_kg_min is not None and cur.vo2max_ml_kg_min > 0.0
    assert 0.0 < cur.pvo2_mmhg < res["po2_arterial"]

    assert len(res["fig_plotly"].data) >= 4
    assert res["svg_bytes"].startswith(b"<?xml") or b"<svg" in res["svg_bytes"]


def test_literature_presets_and_citation_helpers() -> None:
    from rbc_oxy.app import streamlit_app

    assert "10.1111/apha.14081" in streamlit_app.CITATION_BIBTEX
    assert "rbc-oxy" in streamlit_app.CITATION_BIBTEX
    assert f"version = {{{rbc.__version__}}}" in streamlit_app.CITATION_BIBTEX

    # Every literature preset fits inside the expanded Streamlit slider ranges
    for key, info in rbc.LITERATURE_PRESETS.items():
        st = info.state
        assert 6.30 <= st.ph_plasma <= 7.70, key
        assert 15.0 <= st.pco2 <= 140.0, key
        assert 0.0 <= st.bpg_mm <= 8.0, key
        assert 33.0 <= st.temp_c <= 42.0, key
        assert 6.0 <= st.hb_g_dl <= 22.0, key
        assert 0.20 <= st.hct <= 0.65, key

        notices = streamlit_app.format_preset_warnings(info)
        assert info.doi in str(notices["provenance"])
        assert notices["defaulted_notice"] is not None
        if info.is_stored_rbc:
            assert notices["caveat_warning"] is not None
            assert "2,3-BPG" in notices["caveat_warning"]


def test_microvascular_nirs_tab() -> None:
    from rbc_oxy.app import streamlit_app

    state = streamlit_app.PRESETS["Heavy Exercise"]
    res = streamlit_app.compute_microvascular_nirs_tab(
        state,
        membrane_permeability_cm_s=0.0693,
        tau_offload_s=1.35,
        mtt_s=0.75,
        cth_s=0.30,
        cth_mode="kinetics",
        fiber_type="type_i",
        t_occ_s=180.0,
    )

    assert res["effective_conductance"] < 0.25
    assert res["cth_result"].extraction_penalty > 0.0
    assert 0.0 < res["nirs_flowing"].tsi_pct < 100.0
    assert (
        res["occ_current"].effective_conductance
        < res["occ_baseline"].effective_conductance
    )
    assert res["occ_current"].delta_deoxy_heme_um[-1] > 0.0
    assert len(res["fig_cth_plotly"].data) >= 2
    assert len(res["fig_occ_plotly"].data) >= 4
    assert len(res["fig_decomp_plotly"].data) == 4
    assert res["svg_cth_bytes"].startswith(b"<?xml") or b"<svg" in res["svg_cth_bytes"]
    assert res["svg_occ_bytes"].startswith(b"<?xml") or b"<svg" in res["svg_occ_bytes"]


def test_explorer_cascade_navigation_structure() -> None:
    from rbc_oxy.app import streamlit_app

    sections = streamlit_app.EXPLORER_SECTIONS
    assert len(sections) == 3
    all_view_ids = [vid for views in sections.values() for vid, _ in views]
    assert set(all_view_ids) == {
        "odc",
        "dyshb",
        "transport",
        "capillary",
        "coupled",
        "nirs",
        "wagner",
    }
    assert len(all_view_ids) == 7
    assert set(streamlit_app.SECTION_META) == set(sections)
    for name in sections:
        assert streamlit_app._section_label(name).endswith(name)
