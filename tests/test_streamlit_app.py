"""End-to-end tests for all three tabs of the Streamlit explorer app."""

from __future__ import annotations

import pytest

import rbc_oxy as rbc

pytest.importorskip("streamlit")


@pytest.mark.parametrize("model_choice", ["dash", "hill"])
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
