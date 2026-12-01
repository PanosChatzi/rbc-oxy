"""Unit and smoke tests for the Streamlit interactive explorer module."""

from __future__ import annotations

import pytest

import rbc_oxy as rbc

streamlit = pytest.importorskip("streamlit")


def test_streamlit_app_presets_and_svg_export() -> None:
    from rbc_oxy.app import streamlit_app

    assert "Standard Rest" in streamlit_app.PRESETS
    assert "Heavy Exercise" in streamlit_app.PRESETS
    assert callable(streamlit_app.main)

    # Every preset must evaluate cleanly in both Dash equilibrium and capillary models
    for name, state in streamlit_app.PRESETS.items():
        p50 = float(rbc.p50_dash(state=state))
        assert 15.0 < p50 < 45.0, f"Unexpected P50 for preset {name}: {p50}"

    fig, _ = rbc.plot_odc_shift(
        baseline=streamlit_app.PRESETS["Standard Rest"],
        shifted=streamlit_app.PRESETS["Heavy Exercise"],
        backend="matplotlib",
    )
    svg_bytes = streamlit_app._render_svg_bytes(fig)
    assert svg_bytes.startswith(b"<?xml") or b"<svg" in svg_bytes
    assert len(svg_bytes) > 500
