"""Interactive Streamlit explorer for erythrocyte oxygen metabolism (``rbc-oxy``).

Run locally with::

    streamlit run src/rbc_oxy/app/streamlit_app.py
"""

from __future__ import annotations

import io
from typing import Any, Literal

import matplotlib
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rbc_oxy as rbc
from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState

ModelName = Literal["dash", "hill"]

PRESETS: dict[str, PhysiologicalState] = {
    "Standard Rest": STANDARD_STATE,
    "Heavy Exercise": PhysiologicalState(
        ph_plasma=7.22,
        pco2=48.0,
        temp_c=38.8,
        bpg_mm=4.95,
        hb_g_dl=15.5,
        hct=0.47,
    ),
    "High Altitude (Acclimatized)": PhysiologicalState(
        ph_plasma=7.46,
        pco2=30.0,
        temp_c=37.0,
        bpg_mm=6.20,
        hb_g_dl=17.5,
        hct=0.52,
    ),
    "Fever / Hyperthermia": PhysiologicalState(
        ph_plasma=7.38,
        pco2=38.0,
        temp_c=40.0,
        bpg_mm=4.65,
        hb_g_dl=15.0,
        hct=0.45,
    ),
    "Metabolic Acidosis": PhysiologicalState(
        ph_plasma=7.15,
        pco2=32.0,
        temp_c=37.0,
        bpg_mm=4.65,
        hb_g_dl=15.0,
        hct=0.45,
    ),
}


def _render_svg_bytes(fig: Any) -> bytes:
    """Serialize a Matplotlib figure to UTF-8 SVG bytes and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", dpi=320, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def compute_odc_tab(
    state: PhysiologicalState,
    *,
    model_choice: ModelName,
    preset_name: str,
    hill_p50: float = rbc.STANDARD_P50,
    hill_n: float = rbc.STANDARD_HILL_N,
) -> dict[str, Any]:
    """Compute metrics and Plotly/Matplotlib figures for Tab 1 (ODC)."""
    ph_rbc_val = float(rbc.rbc_ph(state.ph_plasma))
    if model_choice == "dash":
        p50_std = float(rbc.p50_dash(state=STANDARD_STATE))
        p50_cur = float(rbc.p50_dash(state=state))
        so2_art = float(rbc.so2_dash(100.0, state=state, as_percent=True))
        so2_ven = float(rbc.so2_dash(40.0, state=state, as_percent=True))
        fig_plotly = rbc.plot_odc_shift(
            baseline=STANDARD_STATE,
            shifted=state,
            backend="plotly",
            model="dash",
            baseline_label="Standard (pH 7.40, 37 °C)",
            shifted_label=preset_name,
            shifted_linestyle="dashed",
            title="Oxygen-Hemoglobin Dissociation Curve Shift",
        )
        fig_mpl, _ = rbc.plot_odc_shift(
            baseline=STANDARD_STATE,
            shifted=state,
            backend="matplotlib",
            model="dash",
            baseline_label="Standard (pH 7.40, 37 °C)",
            shifted_label=preset_name,
            shifted_linestyle="dashed",
            title="Oxygen-Hemoglobin Dissociation Curve Shift",
        )
    else:
        p50_std = float(rbc.STANDARD_P50)
        p50_cur = float(hill_p50)
        so2_art = float(rbc.so2_hill(100.0, p50=hill_p50, n=hill_n, as_percent=True))
        so2_ven = float(rbc.so2_hill(40.0, p50=hill_p50, n=hill_n, as_percent=True))
        fig_plotly = rbc.plot_odc_shift(
            backend="plotly",
            model="hill",
            p50_baseline=rbc.STANDARD_P50,
            p50_shifted=hill_p50,
            n=hill_n,
            baseline_label=f"Standard Hill (P50={rbc.STANDARD_P50:.1f})",
            shifted_label=f"Shifted Hill (P50={hill_p50:.1f})",
            shifted_linestyle="dashed",
            title="Hill Oxygen Dissociation Curve Shift",
        )
        fig_mpl, _ = rbc.plot_odc_shift(
            backend="matplotlib",
            model="hill",
            p50_baseline=rbc.STANDARD_P50,
            p50_shifted=hill_p50,
            n=hill_n,
            baseline_label=f"Standard Hill (P50={rbc.STANDARD_P50:.1f})",
            shifted_label=f"Shifted Hill (P50={hill_p50:.1f})",
            shifted_linestyle="dashed",
            title="Hill Oxygen Dissociation Curve Shift",
        )

    return {
        "p50_cur": p50_cur,
        "delta_p50": p50_cur - p50_std,
        "ph_rbc": ph_rbc_val,
        "so2_art": so2_art,
        "so2_ven": so2_ven,
        "fig_plotly": fig_plotly,
        "svg_bytes": _render_svg_bytes(fig_mpl),
    }


def compute_transport_tab(
    state: PhysiologicalState,
    *,
    po2_art: float,
    po2_ven: float,
    cardiac_output: float,
    model_choice: ModelName = "dash",
    hill_p50: float = rbc.STANDARD_P50,
    hill_n: float = rbc.STANDARD_HILL_N,
) -> dict[str, Any]:
    """Compute blood oxygen content, delivery, and extraction for Tab 2."""
    if model_choice == "dash":
        so2_art = float(rbc.so2_dash(po2_art, state=state))
        so2_ven = float(rbc.so2_dash(po2_ven, state=state))
    else:
        so2_art = float(rbc.so2_hill(po2_art, p50=hill_p50, n=hill_n))
        so2_ven = float(rbc.so2_hill(po2_ven, p50=hill_p50, n=hill_n))

    cao2_dash = float(rbc.blood_oxygen_content_dash(po2_art, so2_art, state=state))
    cvo2_dash = float(rbc.blood_oxygen_content_dash(po2_ven, so2_ven, state=state))
    av_diff = float(rbc.arteriovenous_difference(cao2_dash, cvo2_dash))
    do2 = float(rbc.oxygen_delivery(cardiac_output, cao2_dash))
    oer_pct = (
        float(rbc.oxygen_extraction_ratio(cao2_dash, cvo2_dash, as_percent=True))
        if cvo2_dash <= cao2_dash
        else 0.0
    )

    cao2_dunn = float(
        rbc.blood_oxygen_content_dunn(po2_art, so2_art, hb_g_dl=state.hb_g_dl)
    )
    cvo2_dunn = float(
        rbc.blood_oxygen_content_dunn(po2_ven, so2_ven, hb_g_dl=state.hb_g_dl)
    )
    dissolved_art = float(rbc.dissolved_oxygen(po2_art))
    dissolved_ven = float(rbc.dissolved_oxygen(po2_ven))

    return {
        "cao2_dash": cao2_dash,
        "cvo2_dash": cvo2_dash,
        "av_diff": av_diff,
        "do2": do2,
        "oer_pct": oer_pct,
        "cao2_dunn": cao2_dunn,
        "cvo2_dunn": cvo2_dunn,
        "dissolved_art": dissolved_art,
        "dissolved_ven": dissolved_ven,
    }


def compute_capillary_tab(
    state: PhysiologicalState,
    *,
    po2_arterial: float = 95.0,
    po2_tissue: float = 20.0,
    transit_time_s: float = 0.75,
    diffusing_conductance: float = 0.25,
    model_choice: ModelName = "dash",
    hill_p50: float = rbc.STANDARD_P50,
    hill_n: float = rbc.STANDARD_HILL_N,
) -> dict[str, Any]:
    """Simulate capillary O2 offloading and build the Plotly profile for Tab 3."""
    profile = rbc.simulate_capillary_offloading(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        transit_time_s=transit_time_s,
        diffusing_conductance=diffusing_conductance,
        state=state,
        model=model_choice,
        p50=hill_p50,
        hill_n=hill_n,
    )
    fig_cap = rbc.plot_capillary_profile(
        profile,
        backend="plotly",
        title="Capillary PO2 & SO2 Offloading Profile",
    )
    return {
        "profile": profile,
        "fig_cap": fig_cap,
    }


def main() -> None:
    """Launch the ``rbc-oxy`` Streamlit dashboard."""
    st.set_page_config(
        page_title="rbc-oxy | Erythrocyte Oxygen Metabolism",
        page_icon="🩸",
        layout="wide",
    )

    st.title("rbc-oxy: Erythrocyte Oxygen Metabolism Explorer")
    st.caption(
        "Companion Python explorer to Chatzinikolaou et al., "
        "*Acta Physiologica* (2024), 240(3), e14081."
    )

    with st.sidebar:
        st.header("Physiological Controls")
        preset_name = st.selectbox(
            "Preset Scenario",
            list(PRESETS.keys()),
            filter_mode=None,
        )
        preset = PRESETS[preset_name]

        model_choice: ModelName = st.radio(
            "Dissociation Model",
            options=["dash", "hill"],
            format_func=lambda m: (
                "Dash & Bassingthwaighte (2016)" if m == "dash" else "Hill Equation"
            ),
        )

        st.subheader("Allosteric & Blood Parameters")
        ph_plasma = st.slider(
            "Plasma pH",
            min_value=6.80,
            max_value=7.70,
            value=float(preset.ph_plasma),
            step=0.01,
        )
        pco2 = st.slider(
            "PCO2 (mmHg)",
            min_value=20.0,
            max_value=80.0,
            value=float(preset.pco2),
            step=1.0,
        )
        bpg_mm = st.slider(
            "2,3-BPG (mM)",
            min_value=2.0,
            max_value=8.0,
            value=float(preset.bpg_mm),
            step=0.05,
        )
        temp_c = st.slider(
            "Temperature (°C)",
            min_value=33.0,
            max_value=42.0,
            value=float(preset.temp_c),
            step=0.1,
        )
        hb_g_dl = st.slider(
            "Hemoglobin (g/dL)",
            min_value=6.0,
            max_value=22.0,
            value=float(preset.hb_g_dl),
            step=0.5,
        )
        hct = st.slider(
            "Hematocrit (fraction)",
            min_value=0.20,
            max_value=0.65,
            value=float(preset.hct),
            step=0.01,
        )
        cardiac_output = st.slider(
            "Cardiac Output (L/min)",
            min_value=2.0,
            max_value=25.0,
            value=5.0,
            step=0.5,
        )

        hill_p50 = rbc.STANDARD_P50
        hill_n = rbc.STANDARD_HILL_N
        if model_choice == "hill":
            st.subheader("Hill Parameters")
            hill_p50 = st.slider("Shifted P50 (mmHg)", 15.0, 45.0, 30.0, 0.2)
            hill_n = st.slider("Hill coefficient (n)", 1.5, 4.0, 2.7, 0.05)

    state = PhysiologicalState(
        ph_plasma=ph_plasma,
        pco2=pco2,
        temp_c=temp_c,
        bpg_mm=bpg_mm,
        hb_g_dl=hb_g_dl,
        hct=hct,
    )

    tab_odc, tab_transport, tab_capillary = st.tabs(
        [
            "1. Oxygen Dissociation Curve",
            "2. Blood Oxygen Transport",
            "3. Capillary Offloading",
        ]
    )

    with tab_odc:
        odc_res = compute_odc_tab(
            state,
            model_choice=model_choice,
            preset_name=preset_name,
            hill_p50=hill_p50,
            hill_n=hill_n,
        )
        odc_res["fig_plotly"].update_layout(height=500)

        col_chart, col_metrics = st.columns([2, 1], gap="large")
        with col_chart:
            st.plotly_chart(odc_res["fig_plotly"], use_container_width=True)
        with col_metrics:
            st.subheader("Key Metrics")
            st.metric(
                "Apparent P50",
                f"{odc_res['p50_cur']:.2f} mmHg",
                f"{odc_res['delta_p50']:+.2f} mmHg vs. std",
            )
            st.metric("Intracellular pH (RBC)", f"{odc_res['ph_rbc']:.3f}")
            st.metric("Arterial SO2 (100 mmHg)", f"{odc_res['so2_art']:.1f}%")
            st.metric("Venous SO2 (40 mmHg)", f"{odc_res['so2_ven']:.1f}%")
            st.divider()
            st.download_button(
                label="Download Publication Figure (SVG, 320 DPI)",
                data=odc_res["svg_bytes"],
                file_name="rbc_oxy_odc_shift.svg",
                mime="image/svg+xml",
                use_container_width=True,
            )

    with tab_transport:
        col_a, col_v = st.columns(2)
        po2_art = col_a.slider("Arterial PO2 (mmHg)", 50.0, 120.0, 100.0, 1.0)
        po2_ven = col_v.slider("Mixed Venous PO2 (mmHg)", 15.0, 60.0, 40.0, 1.0)

        if po2_ven > po2_art:
            st.warning("Mixed venous PO2 exceeds arterial PO2; adjust sliders.")
        else:
            tr_res = compute_transport_tab(
                state,
                po2_art=po2_art,
                po2_ven=po2_ven,
                cardiac_output=cardiac_output,
                model_choice=model_choice,
                hill_p50=hill_p50,
                hill_n=hill_n,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("CaO2 (Dash)", f"{tr_res['cao2_dash']:.2f} mL/dL")
            m2.metric("CvO2 (Dash)", f"{tr_res['cvo2_dash']:.2f} mL/dL")
            m3.metric("O2 Delivery (DO2)", f"{tr_res['do2']:.0f} mL/min")
            m4.metric(
                "Extraction Ratio (OER)",
                f"{tr_res['oer_pct']:.1f}%",
                f"Δ={tr_res['av_diff']:.2f} mL/dL",
            )

            st.subheader("Model Comparison (mL O2 / dL blood)")
            st.table(
                {
                    "Metric": ["Arterial Content (CaO2)", "Venous Content (CvO2)"],
                    "Dash & Bassingthwaighte": [
                        f"{tr_res['cao2_dash']:.3f}",
                        f"{tr_res['cvo2_dash']:.3f}",
                    ],
                    "Dunn (Hüfner 1.39)": [
                        f"{tr_res['cao2_dunn']:.3f}",
                        f"{tr_res['cvo2_dunn']:.3f}",
                    ],
                    "Dissolved O2": [
                        f"{tr_res['dissolved_art']:.3f}",
                        f"{tr_res['dissolved_ven']:.3f}",
                    ],
                }
            )

    with tab_capillary:
        k1, k2, k3 = st.columns(3)
        transit_s = k1.slider("Transit Time (s)", 0.20, 2.00, 0.75, 0.05)
        po2_tissue = k2.slider("Tissue PO2 (mmHg)", 5.0, 35.0, 20.0, 1.0)
        k_diff = k3.slider(
            "Diffusing Conductance (mL/dL/mmHg/s)",
            0.05,
            1.00,
            0.25,
            0.05,
        )

        cap_res = compute_capillary_tab(
            state,
            po2_arterial=95.0,
            po2_tissue=po2_tissue,
            transit_time_s=transit_s,
            diffusing_conductance=k_diff,
            model_choice=model_choice,
            hill_p50=hill_p50,
            hill_n=hill_n,
        )
        cap_res["fig_cap"].update_layout(height=480)
        profile = cap_res["profile"]

        col_cap_chart, col_cap_metrics = st.columns([2, 1], gap="large")
        with col_cap_chart:
            st.plotly_chart(cap_res["fig_cap"], use_container_width=True)
        with col_cap_metrics:
            st.subheader("Offloading Summary")
            st.metric("End-Capillary PO2", f"{profile.po2_mmhg[-1]:.2f} mmHg")
            st.metric("O2 Unloaded", f"{profile.o2_unloaded_ml_dl:.2f} mL/dL")
            st.metric("Capillary Extraction", f"{profile.extraction_ratio * 100:.1f}%")


if __name__ == "__main__":
    main()
