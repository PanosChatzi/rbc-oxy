"""Interactive Streamlit explorer for erythrocyte oxygen metabolism (``rbc-oxy``).

Run locally with::

    streamlit run src/rbc_oxy/app/streamlit_app.py
"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any, Literal

import matplotlib
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rbc_oxy as rbc
from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState
from rbc_oxy.presets import (
    LITERATURE_PRESETS,
    LiteraturePreset,
    get_preset_info,
)

ModelName = Literal["dash", "hill", "severinghaus", "kelman", "adair"]

MODEL_LABELS: dict[ModelName, str] = {
    "dash": "Dash & Bassingthwaighte (2016)",
    "hill": "Hill Equation",
    "severinghaus": "Severinghaus (1979)",
    "kelman": "Kelman (1966)",
    "adair": "Adair (1925)",
}

EXPLORER_SECTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "Hemoglobin & Blood": (
        ("odc", "Oxygen Dissociation Curve"),
        ("dyshb", "Dyshemoglobins & Classic Models"),
        ("transport", "Blood O2 Transport"),
    ),
    "Capillary & NIRS": (
        ("capillary", "Capillary Offloading"),
        ("coupled", "Coupled O2-CO2-pH"),
        ("nirs", "CTH, Resistance & NIRS"),
    ),
    "Systemic VO2max": (("wagner", "Wagner VO2max & Altitude"),),
}

#: Icon and one-line description shown for each physiological scale.
SECTION_META: dict[str, tuple[str, str]] = {
    "Hemoglobin & Blood": (
        "🩸",
        "Hemoglobin-O2 affinity, dyshemoglobins, and blood O2 content.",
    ),
    "Capillary & NIRS": (
        "🧬",
        "Microvascular offloading, transit-time heterogeneity, and muscle NIRS.",
    ),
    "Systemic VO2max": (
        "🏃",
        "Whole-body convective-diffusive O2 transport and altitude.",
    ),
}

_STATE_ODC_MODELS: dict[str, tuple[Callable[..., Any], Callable[..., Any], str]] = {
    "dash": (
        rbc.p50_dash,
        rbc.so2_dash,
        "Oxygen-Hemoglobin Dissociation Curve Shift",
    ),
    "severinghaus": (
        rbc.p50_severinghaus,
        rbc.so2_severinghaus,
        "Severinghaus (1979) ODC Shift",
    ),
    "kelman": (
        rbc.p50_kelman,
        rbc.so2_kelman,
        "Kelman (1966) ODC Shift",
    ),
    "adair": (
        rbc.p50_adair,
        rbc.so2_adair,
        "Adair (1925) ODC Shift",
    ),
}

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

CITATION_BIBTEX: str = (
    "@software{chatzinikolaou_rbc_oxy,\n"
    "  author  = {Chatzinikolaou, Panagiotis N.},\n"
    "  title   = {{rbc-oxy}: Mathematical modeling of erythrocyte oxygen "
    "and CO2 metabolism in Python},\n"
    f"  version = {{{rbc.__version__}}},\n"
    "  year    = {2026},\n"
    "  doi     = {10.5281/zenodo.24942458},\n"
    "  url     = {https://github.com/PanosChatzi/rbc-oxy},\n"
    "  license = {MIT}\n"
    "}\n\n"
    "@article{chatzinikolaou_2024_apha,\n"
    "  author  = {Chatzinikolaou, Panagiotis N. and Margaritelis, Nikos V. and\n"
    "             Paschalis, Vassilis and Theodorou, Anastasios A. and\n"
    "             Vrabas, Ioannis S. and Kyparos, Antonis and\n"
    "             D'Alessandro, Angelo and Nikolaidis, Michalis G.},\n"
    "  title   = {Erythrocyte metabolism},\n"
    "  journal = {Acta Physiologica},\n"
    "  year    = {2024},\n"
    "  volume  = {240},\n"
    "  number  = {3},\n"
    "  pages   = {e14081},\n"
    "  doi     = {10.1111/apha.14081}\n"
    "}"
)


def format_preset_warnings(preset_info: LiteraturePreset) -> dict[str, str | None]:
    """Build user-facing provenance, defaulted-field, and caveat notices.

    Parameters
    ----------
    preset_info : LiteraturePreset
        Metadata record from :data:`rbc_oxy.presets.LITERATURE_PRESETS`.

    Returns
    -------
    dict[str, str or None]
        Dictionary with keys ``provenance``, ``defaulted_notice``,
        ``caveat_warning``, and ``is_stored_rbc``.
    """
    links = [f"[DOI]({preset_info.doi_url})"]
    if preset_info.pubmed_url is not None and preset_info.pmid is not None:
        links.append(f"[PMID {preset_info.pmid}]({preset_info.pubmed_url})")
    provenance = f"**Source:** {preset_info.citation} ({' · '.join(links)})"
    if preset_info.measured_p50_mmhg is not None:
        provenance += f" — Measured P50: **{preset_info.measured_p50_mmhg:.2f} mmHg**."

    defaulted_notice: str | None = None
    if preset_info.defaulted_fields:
        fields_str = ", ".join(f"`{f}`" for f in preset_info.defaulted_fields)
        defaulted_notice = (
            f"Retained at `STANDARD_STATE` defaults (not numerically curated in "
            f"source study): {fields_str}."
        )

    return {
        "provenance": provenance,
        "defaulted_notice": defaulted_notice,
        "caveat_warning": preset_info.caveat,
    }


def _render_svg_bytes(fig: Any) -> bytes:
    """Serialize a Matplotlib figure to UTF-8 SVG bytes and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", dpi=320, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _clamp_hb_fractions(
    cohb_pct: float,
    methb_pct: float,
    hbf_pct: float,
) -> tuple[float, float, float, bool]:
    """Convert percentage sliders to [0, 1] fractions, clamping if sum > 100%."""
    f_cohb = min(max(cohb_pct / 100.0, 0.0), 1.0)
    f_methb = min(max(methb_pct / 100.0, 0.0), max(0.0, 1.0 - f_cohb))
    remaining = max(0.0, 1.0 - f_cohb - f_methb)
    raw_hbf = max(hbf_pct / 100.0, 0.0)
    f_hbf = min(raw_hbf, remaining)
    was_clamped = (cohb_pct + methb_pct + hbf_pct) > 100.0 + 1e-9
    return f_cohb, f_methb, f_hbf, was_clamped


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
    if model_choice == "hill":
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
    elif model_choice in _STATE_ODC_MODELS:
        p50_fn, so2_fn, title = _STATE_ODC_MODELS[model_choice]
        p50_std = float(p50_fn(state=STANDARD_STATE))
        p50_cur = float(p50_fn(state=state))
        so2_art = float(so2_fn(100.0, state=state, as_percent=True))
        so2_ven = float(so2_fn(40.0, state=state, as_percent=True))
        fig_plotly = rbc.plot_odc_shift(
            baseline=STANDARD_STATE,
            shifted=state,
            backend="plotly",
            model=model_choice,
            baseline_label="Standard (pH 7.40, 37 °C)",
            shifted_label=preset_name,
            shifted_linestyle="dashed",
            title=title,
        )
        fig_mpl, _ = rbc.plot_odc_shift(
            baseline=STANDARD_STATE,
            shifted=state,
            backend="matplotlib",
            model=model_choice,
            baseline_label="Standard (pH 7.40, 37 °C)",
            shifted_label=preset_name,
            shifted_linestyle="dashed",
            title=title,
        )
    else:
        raise ValueError(f"Unsupported model_choice: {model_choice!r}")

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
    if model_choice == "hill":
        so2_art = float(rbc.so2_hill(po2_art, p50=hill_p50, n=hill_n))
        so2_ven = float(rbc.so2_hill(po2_ven, p50=hill_p50, n=hill_n))
    elif model_choice in _STATE_ODC_MODELS:
        _, so2_fn, _ = _STATE_ODC_MODELS[model_choice]
        so2_art = float(so2_fn(po2_art, state=state))
        so2_ven = float(so2_fn(po2_ven, state=state))
    else:
        raise ValueError(f"Unsupported model_choice: {model_choice!r}")

    cao2_dash = float(rbc.blood_oxygen_content_dash(po2_art, so2_art, state=state))
    cvo2_dash = float(rbc.blood_oxygen_content_dash(po2_ven, so2_ven, state=state))
    av_diff = float(rbc.arteriovenous_difference(cao2_dash, cvo2_dash))
    do2 = float(rbc.oxygen_delivery(cardiac_output, cao2_dash))
    oer_pct = (
        float(rbc.oxygen_extraction_ratio(cao2_dash, cvo2_dash, as_percent=True))
        if cvo2_dash <= cao2_dash
        else 0.0
    )

    cao2_dunn = float(rbc.blood_oxygen_content_dunn(po2_art, so2_art, state=state))
    cvo2_dunn = float(rbc.blood_oxygen_content_dunn(po2_ven, so2_ven, state=state))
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
    cap_model: Literal["dash", "hill"] = "hill" if model_choice == "hill" else "dash"
    profile = rbc.simulate_capillary_offloading(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        transit_time_s=transit_time_s,
        diffusing_conductance=diffusing_conductance,
        state=state,
        model=cap_model,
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


def compute_dyshemoglobin_tab(state: PhysiologicalState) -> dict[str, Any]:
    """Compare classic ODC models and compute dyshemoglobin/HbF equilibrium (Tab 4)."""
    po2_grid = np.linspace(0.0, 100.0, 201, dtype=np.float64)

    classic_specs: tuple[tuple[str, str, str], ...] = (
        ("Dash", "#000000", "solid"),
        ("Severinghaus", "#1F77B4", "dashed"),
        ("Kelman", "#2CA02C", "dotted"),
        ("Adair", "#9467BD", "dashdot"),
    )
    classic_key_map = {
        "Dash": "dash",
        "Severinghaus": "severinghaus",
        "Kelman": "kelman",
        "Adair": "adair",
    }

    p50_models: dict[str, float] = {}
    so2_models: dict[str, np.ndarray] = {}
    so2_art_models: dict[str, float] = {}
    so2_ven_models: dict[str, float] = {}

    for label, _, _ in classic_specs:
        p50_fn, so2_fn, _ = _STATE_ODC_MODELS[classic_key_map[label]]
        p50_models[label] = float(p50_fn(state=state))
        so2_models[label] = np.asarray(
            so2_fn(po2_grid, state=state, as_percent=True), dtype=np.float64
        )
        so2_art_models[label] = float(so2_fn(100.0, state=state, as_percent=True))
        so2_ven_models[label] = float(so2_fn(40.0, state=state, as_percent=True))

    dyshb_eq = rbc.dyshemoglobin_equilibrium(po2_grid, state=state, as_percent=True)
    p50_dyshb: float | None = (
        float(rbc.p50_dyshemoglobin(state=state))
        if state.f_functional > 1e-12
        else None
    )
    functional_hb_g_dl = float(state.functional_hb_g_dl)
    so2_art_func = float(rbc.functional_so2(100.0, state=state, as_percent=True))
    fo2hb_art = float(rbc.fractional_fo2hb(100.0, state=state, as_percent=True))
    so2_ven_func = float(rbc.functional_so2(40.0, state=state, as_percent=True))
    fo2hb_ven = float(rbc.fractional_fo2hb(40.0, state=state, as_percent=True))

    plotly_dash_map = {
        "solid": "solid",
        "dashed": "dash",
        "dotted": "dot",
        "dashdot": "dashdot",
    }

    fig_plotly = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Classic ODC Models at Current State",
            "Dyshemoglobin & HbF: Functional SO2 vs FO2Hb",
        ),
        horizontal_spacing=0.10,
    )
    for label, color, ls in classic_specs:
        fig_plotly.add_trace(
            go.Scatter(
                x=po2_grid,
                y=so2_models[label],
                mode="lines",
                name=f"{label} (P50={p50_models[label]:.1f})",
                line={"color": color, "width": 2.2, "dash": plotly_dash_map[ls]},
            ),
            row=1,
            col=1,
        )

    fig_plotly.add_trace(
        go.Scatter(
            x=po2_grid,
            y=so2_models["Dash"],
            mode="lines",
            name="Pure HbA Reference (Dash)",
            line={"color": "#555555", "width": 1.8, "dash": "dash"},
        ),
        row=1,
        col=2,
    )
    fig_plotly.add_trace(
        go.Scatter(
            x=po2_grid,
            y=np.asarray(dyshb_eq.functional_so2, dtype=np.float64),
            mode="lines",
            name="Functional SO2 (%)",
            line={"color": "#D62728", "width": 2.5},
        ),
        row=1,
        col=2,
    )
    fig_plotly.add_trace(
        go.Scatter(
            x=po2_grid,
            y=np.asarray(dyshb_eq.fractional_fo2hb, dtype=np.float64),
            mode="lines",
            name="Co-oximetry FO2Hb (%)",
            line={"color": "#1F77B4", "width": 2.5},
        ),
        row=1,
        col=2,
    )
    fig_plotly.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin={"l": 60, "r": 25, "t": 55, "b": 55},
        legend={"orientation": "h", "y": -0.22, "x": 0.5, "xanchor": "center"},
    )
    fig_plotly.update_xaxes(title_text="PO2 (mmHg)", range=[0.0, 100.0])
    fig_plotly.update_yaxes(title_text="Saturation / Fraction (%)", range=[0.0, 100.0])

    mpl_ls_map = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}
    fig_mpl, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for label, color, ls in classic_specs:
        axes[0].plot(
            po2_grid,
            so2_models[label],
            color=color,
            linestyle=mpl_ls_map[ls],
            linewidth=1.8,
            label=f"{label} (P50={p50_models[label]:.1f})",
        )
    axes[0].set_title("Classic ODC Models at State")
    axes[0].set_xlabel("PO2 (mmHg)")
    axes[0].set_ylabel("O2 Saturation (%)")
    axes[0].set_xlim(0.0, 100.0)
    axes[0].set_ylim(0.0, 100.0)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    axes[1].plot(
        po2_grid,
        so2_models["Dash"],
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label="Pure HbA (Dash)",
    )
    axes[1].plot(
        po2_grid,
        dyshb_eq.functional_so2,
        color="#D62728",
        linestyle="-",
        linewidth=2.0,
        label="Functional SO2 (%)",
    )
    axes[1].plot(
        po2_grid,
        dyshb_eq.fractional_fo2hb,
        color="#1F77B4",
        linestyle="-",
        linewidth=2.0,
        label="Co-oximetry FO2Hb (%)",
    )
    axes[1].set_title("Dyshemoglobin & HbF Equilibrium")
    axes[1].set_xlabel("PO2 (mmHg)")
    axes[1].set_ylabel("Saturation / Fraction (%)")
    axes[1].set_xlim(0.0, 100.0)
    axes[1].set_ylim(0.0, 100.0)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig_mpl.tight_layout()

    return {
        "po2_grid": po2_grid,
        "p50_models": p50_models,
        "so2_models": so2_models,
        "so2_art_models": so2_art_models,
        "so2_ven_models": so2_ven_models,
        "dyshb_eq": dyshb_eq,
        "p50_dyshemoglobin": p50_dyshb,
        "functional_hb_g_dl": functional_hb_g_dl,
        "so2_art_func": so2_art_func,
        "fo2hb_art": fo2hb_art,
        "so2_ven_func": so2_ven_func,
        "fo2hb_ven": fo2hb_ven,
        "fig_plotly": fig_plotly,
        "svg_bytes": _render_svg_bytes(fig_mpl),
    }


def compute_coupled_capillary_tab(
    state: PhysiologicalState,
    *,
    po2_arterial: float = 95.0,
    po2_tissue: float = 20.0,
    pco2_tissue: float = 46.0,
    transit_time_s: float = 0.75,
    bohr_effect: bool = True,
    haldane_effect: bool = True,
) -> dict[str, Any]:
    """Compute coupled O2-CO2-pH profile, CO2 speciation, and Haldane shift."""
    profile = rbc.simulate_coupled_capillary(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        pco2_tissue=pco2_tissue,
        transit_time_s=transit_time_s,
        state=state,
        bohr_effect=bohr_effect,
        haldane_effect=haldane_effect,
    )

    po2_art_val = float(profile.po2_mmhg[0])
    pco2_art_val = float(profile.pco2_mmhg[0])
    ph_art_val = float(profile.ph_plasma[0])
    po2_ven_val = float(profile.po2_mmhg[-1])
    pco2_ven_val = float(profile.pco2_mmhg[-1])
    ph_ven_val = float(profile.ph_plasma[-1])

    co2_art = rbc.blood_co2_content_dash(
        pco2_art_val,
        po2=po2_art_val,
        ph=ph_art_val,
        state=state,
    )
    co2_ven = rbc.blood_co2_content_dash(
        pco2_ven_val,
        po2=po2_ven_val,
        ph=ph_ven_val,
        state=state,
    )

    haldane_isohydric = float(
        rbc.haldane_shift(
            pco2=state.pco2,
            po2_low=po2_ven_val,
            po2_high=po2_art_val,
            state=state,
            closed_buffer=False,
        )
    )
    haldane_closed_buffer = float(
        rbc.haldane_shift(
            pco2=state.pco2,
            po2_low=po2_ven_val,
            po2_high=po2_art_val,
            state=state,
            closed_buffer=True,
        )
    )

    fig_plotly = rbc.plot_coupled_capillary(
        profile,
        backend="plotly",
        as_percent=True,
        title="Coupled O2-CO2-pH Capillary Transit Dynamics",
    )
    fig_mpl, _ = rbc.plot_coupled_capillary(
        profile,
        backend="matplotlib",
        as_percent=True,
        title="Coupled O2-CO2-pH Capillary Transit Dynamics",
    )

    return {
        "profile": profile,
        "co2_art": co2_art,
        "co2_ven": co2_ven,
        "haldane_isohydric": haldane_isohydric,
        "haldane_closed_buffer": haldane_closed_buffer,
        "fig_plotly": fig_plotly,
        "svg_bytes": _render_svg_bytes(fig_mpl),
    }


def compute_wagner_tab(
    state: PhysiologicalState,
    *,
    cardiac_output_l_min: float = 20.0,
    dmo2_ml_min_mmhg: float = 70.0,
    altitude_m: float = 0.0,
    po2_mito: float = 0.0,
    method: Literal["linear", "bohr"] = "linear",
    body_mass_kg: float = 70.0,
) -> dict[str, Any]:
    """Compute altitude alveolar/arterial PO2 and Wagner VO2max equilibrium (Tab 6)."""
    pb_sea = float(rbc.barometric_pressure_altitude(0.0))
    ph2o_sea = float(rbc.water_vapor_pressure(STANDARD_STATE.temp_c))
    pao2_sea = float(
        rbc.alveolar_po2(
            barometric_pressure_mmhg=pb_sea,
            paco2_mmhg=STANDARD_STATE.pco2,
            ph2o_mmhg=ph2o_sea,
            clip_zero=True,
        )
    )
    art_po2_sea = float(rbc.arterial_po2_from_alveolar(pao2_sea))

    pb_mmhg = float(rbc.barometric_pressure_altitude(altitude_m))
    ph2o_mmhg = float(rbc.water_vapor_pressure(state.temp_c))
    pao2_alveolar = float(
        rbc.alveolar_po2(
            barometric_pressure_mmhg=pb_mmhg,
            paco2_mmhg=state.pco2,
            ph2o_mmhg=ph2o_mmhg,
            clip_zero=True,
        )
    )
    po2_arterial = float(rbc.arterial_po2_from_alveolar(pao2_alveolar))

    base_res = rbc.wagner_vo2max(
        cardiac_output_l_min=cardiac_output_l_min,
        dmo2_ml_min_mmhg=dmo2_ml_min_mmhg,
        po2_arterial=art_po2_sea,
        state=STANDARD_STATE,
        po2_mito=po2_mito,
        method=method,
        body_mass_kg=body_mass_kg,
    )
    cur_res = rbc.wagner_vo2max(
        cardiac_output_l_min=cardiac_output_l_min,
        dmo2_ml_min_mmhg=dmo2_ml_min_mmhg,
        po2_arterial=po2_arterial,
        state=state,
        po2_mito=po2_mito,
        method=method,
        body_mass_kg=body_mass_kg,
    )

    results_map = {"Baseline (Sea Level)": base_res, "Current": cur_res}
    fig_plotly = rbc.plot_wagner_diagram(
        results_map,
        backend="plotly",
        vo2_unit="l_min",
        title="Wagner Convective-Diffusive O2 Transport Diagram",
    )
    fig_mpl, _ = rbc.plot_wagner_diagram(
        results_map,
        backend="matplotlib",
        vo2_unit="l_min",
        title="Wagner Convective-Diffusive O2 Transport Diagram",
    )

    return {
        "pb_mmhg": pb_mmhg,
        "pao2_alveolar": pao2_alveolar,
        "po2_arterial": po2_arterial,
        "base_result": base_res,
        "cur_result": cur_res,
        "fig_plotly": fig_plotly,
        "svg_bytes": _render_svg_bytes(fig_mpl),
    }


def compute_microvascular_nirs_tab(
    state: PhysiologicalState,
    *,
    po2_arterial: float = 95.0,
    po2_tissue: float = 20.0,
    mtt_s: float = 0.75,
    cth_s: float = 0.25,
    cth_mode: Literal["coupled", "kinetics"] = "coupled",
    membrane_permeability_cm_s: float = rbc.STANDARD_MEMBRANE_PERMEABILITY_CM_S,
    tau_offload_s: float = rbc.STANDARD_TAU_OFFLOAD_S,
    rbc_resistance_fraction: float = rbc.STANDARD_RBC_RESISTANCE_FRACTION,
    hct_mtc_scaling: bool = False,
    fiber_type: rbc.FiberTypeName = "mixed_vl",
    blood_volume_fraction: float = 0.03,
    t_occ_s: float = 300.0,
    vo2_tissue_ml_o2_ml_s: float = 5.0e-5,
) -> dict[str, Any]:
    """Compute Tab 7 data: CTH, offloading resistance, flowing NIRS, and occlusion."""
    res_params = rbc.OffloadingResistanceParams(
        membrane_permeability_cm_s=membrane_permeability_cm_s,
        tau_offload_s=tau_offload_s,
        hct=state.hct if hct_mtc_scaling else None,
        rbc_resistance_fraction=rbc_resistance_fraction,
    )
    d_eff = float(rbc.effective_diffusing_conductance(0.25, params=res_params))

    cth_res = rbc.simulate_cth(
        po2_arterial=po2_arterial,
        po2_tissue=po2_tissue,
        mtt_s=mtt_s,
        cth_s=cth_s,
        mode=cth_mode,
        state=state,
        resistance=res_params,
        hct_mtc_scaling=hct_mtc_scaling,
        n_quad=24,
    )

    cfg = rbc.NIRSOpticalConfig(
        blood_volume_fraction=blood_volume_fraction,
        fiber_type=fiber_type,
    )
    nirs_flowing = rbc.predict_nirs_from_capillary(
        cth_res,
        po2_tissue=po2_tissue,
        state=state,
        config=cfg,
    )

    occ_base = rbc.simulate_arterial_occlusion_nirs(
        t_occ_s=t_occ_s,
        vo2_tissue_ml_o2_ml_s=vo2_tissue_ml_o2_ml_s,
        state=state,
        config=cfg,
        n_points=151,
    )
    occ_res = rbc.simulate_arterial_occlusion_nirs(
        t_occ_s=t_occ_s,
        vo2_tissue_ml_o2_ml_s=vo2_tissue_ml_o2_ml_s,
        state=state,
        resistance=res_params,
        hct_mtc_scaling=hct_mtc_scaling,
        config=cfg,
        n_points=151,
    )

    occ_map = {"Baseline (WT/Fresh)": occ_base, "Current Resistance": occ_res}

    fig_cth_plotly = rbc.plot_cth_extraction(
        cth_res,
        backend="plotly",
        title="Gamma CTH Distribution & O2 Extraction Penalty",
    )
    fig_cth_mpl, _ = rbc.plot_cth_extraction(
        cth_res,
        backend="matplotlib",
        title="Gamma CTH Distribution & O2 Extraction Penalty",
    )

    fig_occ_plotly = rbc.plot_nirs_occlusion(
        occ_map,
        backend="plotly",
        title="Zero-Flow Arterial Occlusion (Hb + Mb) NIRS Forward Model",
    )
    fig_occ_mpl, _ = rbc.plot_nirs_occlusion(
        occ_map,
        backend="matplotlib",
        title="Zero-Flow Arterial Occlusion (Hb + Mb) NIRS Forward Model",
    )

    fig_decomp_plotly = rbc.plot_nirs_decomposition(
        {"Flowing CTH": nirs_flowing},
        backend="plotly",
        title="Flowing Steady-State CW-NIRS Hb + Mb Decomposition",
    )

    return {
        "resistance_params": res_params,
        "effective_conductance": d_eff,
        "cth_result": cth_res,
        "nirs_flowing": nirs_flowing,
        "occ_baseline": occ_base,
        "occ_current": occ_res,
        "fig_cth_plotly": fig_cth_plotly,
        "fig_occ_plotly": fig_occ_plotly,
        "fig_decomp_plotly": fig_decomp_plotly,
        "svg_cth_bytes": _render_svg_bytes(fig_cth_mpl),
        "svg_occ_bytes": _render_svg_bytes(fig_occ_mpl),
    }


def _section_label(section: str) -> str:
    """Return the icon-prefixed display label for a physiological scale."""
    icon, _ = SECTION_META[section]
    return f"{icon} {section}"


def _render_cascade_nav() -> str:
    """Render the guided 2-step physiological cascade navigator.

    Step 1 selects the physiological scale (top bar); Step 2 selects a module
    from the sub-view bar that belongs to that scale only. Returns the active
    view identifier.
    """
    section_names = list(EXPLORER_SECTIONS.keys())
    default_sec = st.session_state.get("rbc_nav_section", section_names[0])
    if default_sec not in EXPLORER_SECTIONS:
        default_sec = section_names[0]

    seg_fn = getattr(st, "segmented_control", None)
    pills_fn = getattr(st, "pills", None)

    with st.container(border=True):
        # ---- Step 1: physiological scale (top bar) -------------------------
        step1_label = "**Step 1 · Choose a physiological scale**"
        if seg_fn is not None:
            chosen_sec = seg_fn(
                step1_label,
                options=section_names,
                default=default_sec,
                format_func=_section_label,
                key="rbc_nav_section_ctrl",
            )
        else:
            chosen_sec = st.radio(
                step1_label,
                options=section_names,
                index=section_names.index(default_sec),
                format_func=_section_label,
                horizontal=True,
                key="rbc_nav_section_ctrl",
            )

        section = default_sec if chosen_sec is None else str(chosen_sec)
        st.session_state["rbc_nav_section"] = section
        icon, description = SECTION_META[section]

        views = EXPLORER_SECTIONS[section]
        view_ids = [vid for vid, _ in views]
        view_labels = dict(views)

        # ---- Step 2: module within the chosen scale (indented sub-bar) -----
        indent, sub = st.columns([0.04, 0.96], gap="small")
        indent.markdown(
            "<div style='font-size:1.6rem;line-height:2.6rem;"
            "text-align:right;opacity:0.55;'>↳</div>",
            unsafe_allow_html=True,
        )
        with sub:
            step2_label = f"**Step 2 · Choose a module in {icon} {section}**"
            if len(views) == 1:
                active_view = view_ids[0]
                st.markdown(step2_label)
                st.caption(
                    f"This scale has a single module: **{view_labels[active_view]}**."
                )
            else:
                state_key = f"rbc_nav_view_{section}"
                default_view = st.session_state.get(state_key, view_ids[0])
                if default_view not in view_labels:
                    default_view = view_ids[0]

                if pills_fn is not None:
                    chosen_view = pills_fn(
                        step2_label,
                        options=view_ids,
                        default=default_view,
                        format_func=lambda vid: view_labels[vid],
                        key=f"rbc_nav_view_ctrl_{section}",
                    )
                else:
                    chosen_view = st.radio(
                        step2_label,
                        options=view_ids,
                        index=view_ids.index(default_view),
                        format_func=lambda vid: view_labels[vid],
                        horizontal=True,
                        key=f"rbc_nav_view_ctrl_{section}",
                    )
                active_view = default_view if chosen_view is None else str(chosen_view)
                st.session_state[state_key] = active_view
            st.caption(description)

    # ---- Breadcrumb ---------------------------------------------------------
    st.markdown(f"#### {icon} {section} › {view_labels[active_view]}")
    return active_view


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
        preset_source = st.radio(
            "Preset Source",
            options=["Standard Scenarios", "Literature Presets (2025–2026)"],
            horizontal=False,
        )

        active_lit_info: LiteraturePreset | None = None
        if preset_source == "Standard Scenarios":
            preset_name = st.selectbox(
                "Preset Scenario",
                list(PRESETS.keys()),
                filter_mode=None,
            )
            preset = PRESETS[preset_name]
        else:
            lit_keys = list(LITERATURE_PRESETS.keys())
            lit_key = st.selectbox(
                "Literature Preset",
                lit_keys,
                format_func=lambda k: (
                    f"[{LITERATURE_PRESETS[k].category}] "
                    f"{LITERATURE_PRESETS[k].label}"
                ),
            )
            active_lit_info = get_preset_info(lit_key)
            preset_name = active_lit_info.label
            preset = active_lit_info.state

            notices = format_preset_warnings(active_lit_info)
            st.caption(notices["provenance"])
            if active_lit_info.notes:
                st.caption(active_lit_info.notes)
            if notices["defaulted_notice"] is not None:
                st.info(notices["defaulted_notice"])
            if notices["caveat_warning"] is not None:
                if active_lit_info.is_stored_rbc:
                    st.warning(f"⚠️ {notices['caveat_warning']}")
                else:
                    st.warning(notices["caveat_warning"])

        model_choice: ModelName = st.radio(
            "Dissociation Model",
            options=["dash", "hill", "severinghaus", "kelman", "adair"],
            format_func=lambda m: MODEL_LABELS[m],
        )

        st.subheader("Allosteric & Blood Parameters")
        ph_plasma = st.slider(
            "Plasma pH",
            min_value=6.30,
            max_value=7.70,
            value=float(preset.ph_plasma),
            step=0.01,
        )
        pco2 = st.slider(
            "PCO2 (mmHg)",
            min_value=15.0,
            max_value=140.0,
            value=float(preset.pco2),
            step=0.5,
        )
        bpg_mm = st.slider(
            "2,3-BPG (mM)",
            min_value=0.0,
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

        st.subheader("Dyshemoglobins & HbF")
        cohb_pct = st.slider(
            "COHb (%)",
            min_value=0.0,
            max_value=50.0,
            value=float(preset.f_cohb * 100.0),
            step=0.5,
        )
        methb_pct = st.slider(
            "MetHb (%)",
            min_value=0.0,
            max_value=50.0,
            value=float(preset.f_methb * 100.0),
            step=0.5,
        )
        hbf_pct = st.slider(
            "HbF (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(preset.f_hbf * 100.0),
            step=1.0,
        )
        f_cohb, f_methb, f_hbf, was_clamped = _clamp_hb_fractions(
            cohb_pct, methb_pct, hbf_pct
        )
        if was_clamped:
            st.warning(
                "COHb + MetHb + HbF exceeds 100%; HbF was clamped to "
                f"{f_hbf * 100.0:.1f}%."
            )

        hill_p50 = rbc.STANDARD_P50
        hill_n = rbc.STANDARD_HILL_N
        if model_choice == "hill":
            st.subheader("Hill Parameters")
            hill_p50 = st.slider("Shifted P50 (mmHg)", 15.0, 45.0, 30.0, 0.2)
            hill_n = st.slider("Hill coefficient (n)", 1.5, 4.0, 2.7, 0.05)

        st.divider()
        with st.expander("How to Cite", expanded=False):
            st.markdown(
                "If you use **`rbc-oxy`** in research or teaching, please cite "
                "both the Python package (`rbc-oxy`, MIT License, "
                "[doi:10.5281/zenodo.24942458]"
                "(https://doi.org/10.5281/zenodo.24942458), "
                "[GitHub](https://github.com/PanosChatzi/rbc-oxy)) and the "
                "accompanying review paper:\n\n"
                "> Chatzinikolaou, P. N., et al. (2024). *Erythrocyte metabolism*. "
                "**Acta Physiologica**, 240(3), e14081. "
                "[doi:10.1111/apha.14081](https://doi.org/10.1111/apha.14081)"
            )
            st.code(CITATION_BIBTEX, language="bibtex")

    state = PhysiologicalState(
        ph_plasma=ph_plasma,
        pco2=pco2,
        temp_c=temp_c,
        bpg_mm=bpg_mm,
        hb_g_dl=hb_g_dl,
        hct=hct,
        f_cohb=f_cohb,
        f_methb=f_methb,
        f_hbf=f_hbf,
    )

    active_view = _render_cascade_nav()

    if active_view == "odc":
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
            st.plotly_chart(odc_res["fig_plotly"], width="stretch")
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
                width="stretch",
            )

    elif active_view == "transport":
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

    elif active_view == "capillary":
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
            st.plotly_chart(cap_res["fig_cap"], width="stretch")
        with col_cap_metrics:
            st.subheader("Offloading Summary")
            st.metric("End-Capillary PO2", f"{profile.po2_mmhg[-1]:.2f} mmHg")
            st.metric("O2 Unloaded", f"{profile.o2_unloaded_ml_dl:.2f} mL/dL")
            st.metric("Capillary Extraction", f"{profile.extraction_ratio * 100:.1f}%")

    elif active_view == "dyshb":
        dyshb_res = compute_dyshemoglobin_tab(state)
        dyshb_res["fig_plotly"].update_layout(height=480)

        col_d_chart, col_d_metrics = st.columns([2, 1], gap="large")
        with col_d_chart:
            st.plotly_chart(dyshb_res["fig_plotly"], width="stretch")
        with col_d_metrics:
            st.subheader("Dyshemoglobin & Co-oximetry")
            p50_d = dyshb_res["p50_dyshemoglobin"]
            st.metric(
                "Apparent P50 (DysHb)",
                f"{p50_d:.2f} mmHg" if p50_d is not None else "Undefined (100% DysHb)",
            )
            st.metric(
                "Functional Hb",
                f"{dyshb_res['functional_hb_g_dl']:.2f} g/dL",
                f"of {state.hb_g_dl:.1f} g/dL total",
            )
            st.metric(
                "Arterial Functional SO2 (100 mmHg)",
                f"{dyshb_res['so2_art_func']:.1f}%",
            )
            st.metric(
                "Arterial Co-oximetry FO2Hb",
                f"{dyshb_res['fo2hb_art']:.1f}%",
            )
            st.divider()
            st.download_button(
                label="Download Classic & DysHb Figure (SVG, 320 DPI)",
                data=dyshb_res["svg_bytes"],
                file_name="rbc_oxy_dyshemoglobin_classic.svg",
                mime="image/svg+xml",
                width="stretch",
            )

        st.subheader("Classic ODC Model Comparison at Current State")
        model_names = ["Dash", "Severinghaus", "Kelman", "Adair"]
        st.table(
            {
                "Model": model_names,
                "P50 (mmHg)": [
                    f"{dyshb_res['p50_models'][m]:.2f}" for m in model_names
                ],
                "SO2 @ 100 mmHg (%)": [
                    f"{dyshb_res['so2_art_models'][m]:.1f}" for m in model_names
                ],
                "SO2 @ 40 mmHg (%)": [
                    f"{dyshb_res['so2_ven_models'][m]:.1f}" for m in model_names
                ],
            }
        )

    elif active_view == "coupled":
        c1, c2, c3, c4 = st.columns(4)
        coupled_po2_art = c1.slider(
            "Arterial PO2 (mmHg)", 50.0, 120.0, 95.0, 1.0, key="coupled_po2_art"
        )
        coupled_po2_tis = c2.slider(
            "Tissue PO2 (mmHg)", 5.0, 40.0, 20.0, 1.0, key="coupled_po2_tis"
        )
        coupled_pco2_tis = c3.slider(
            "Tissue PCO2 (mmHg)",
            35.0,
            90.0,
            max(46.0, float(state.pco2)),
            1.0,
            key="coupled_pco2_tis",
        )
        coupled_transit = c4.slider(
            "Transit Time (s)", 0.20, 2.00, 0.75, 0.05, key="coupled_transit"
        )
        b_col, h_col = st.columns(2)
        bohr_effect = b_col.checkbox("Dynamic Bohr Effect", value=True)
        haldane_effect = h_col.checkbox("Haldane O2-CO2 Coupling", value=True)

        if coupled_po2_tis > coupled_po2_art:
            st.warning("Tissue PO2 exceeds arterial PO2; adjust sliders.")
        elif coupled_pco2_tis < state.pco2:
            st.warning(
                "Tissue PCO2 is lower than arterial PCO2; "
                "increase Tissue PCO2 or lower sidebar PCO2."
            )
        else:
            coupled_res = compute_coupled_capillary_tab(
                state,
                po2_arterial=coupled_po2_art,
                po2_tissue=coupled_po2_tis,
                pco2_tissue=coupled_pco2_tis,
                transit_time_s=coupled_transit,
                bohr_effect=bohr_effect,
                haldane_effect=haldane_effect,
            )
            coupled_res["fig_plotly"].update_layout(height=580)
            c_prof = coupled_res["profile"]

            st.plotly_chart(coupled_res["fig_plotly"], width="stretch")

            cm1, cm2, cm3, cm4 = st.columns(4)
            cm1.metric("O2 Unloaded", f"{c_prof.o2_unloaded_ml_dl:.2f} mL/dL")
            cm2.metric("CO2 Loaded", f"{c_prof.co2_loaded_ml_dl:.2f} mL/dL")
            cm3.metric("Capillary RER", f"{c_prof.respiratory_exchange_ratio:.2f}")
            cm4.metric(
                "Haldane Shift (Closed-Buffer)",
                f"{coupled_res['haldane_closed_buffer']:.3f} mL/dL",
                f"Isohydric: {coupled_res['haldane_isohydric']:.3f} mL/dL",
            )

            co2_a = coupled_res["co2_art"]
            co2_v = coupled_res["co2_ven"]
            st.subheader("Blood CO2 Speciation (mL CO2 / dL blood)")
            st.table(
                {
                    "Species": [
                        "Dissolved CO2",
                        "Bicarbonate (HCO3-)",
                        "Carbamino-CO2 (HbCO2)",
                        "Total CO2",
                    ],
                    "Arterial Inlet": [
                        f"{float(co2_a.dissolved_co2):.3f}",
                        f"{float(co2_a.bicarbonate_co2):.3f}",
                        f"{float(co2_a.carbamino_co2):.3f}",
                        f"{float(co2_a.total_co2):.3f}",
                    ],
                    "Venous Outlet": [
                        f"{float(co2_v.dissolved_co2):.3f}",
                        f"{float(co2_v.bicarbonate_co2):.3f}",
                        f"{float(co2_v.carbamino_co2):.3f}",
                        f"{float(co2_v.total_co2):.3f}",
                    ],
                }
            )
            st.download_button(
                label="Download Coupled Capillary Figure (SVG, 320 DPI)",
                data=coupled_res["svg_bytes"],
                file_name="rbc_oxy_coupled_capillary.svg",
                mime="image/svg+xml",
                width="stretch",
            )

    elif active_view == "wagner":
        w1, w2, w3, w4 = st.columns(4)
        q_wagner = w1.slider(
            "Max Cardiac Output (L/min)", 5.0, 35.0, 20.0, 0.5, key="wagner_q"
        )
        dmo2 = w2.slider(
            "Muscle DMO2 (mL/min/mmHg)", 10.0, 140.0, 70.0, 2.0, key="wagner_dmo2"
        )
        altitude_m = w3.slider(
            "Altitude (m)", 0.0, 6000.0, 0.0, 250.0, key="wagner_alt"
        )
        po2_mito = w4.slider(
            "Mitochondrial PO2 (mmHg)",
            0.0,
            10.0,
            0.0,
            0.5,
            key="wagner_pmito",
            help=(
                "Exercise skeletal-muscle intracellular PO2 sink is typically "
                "1.0–5.0 mmHg at 10× basal M0 (Al-Shammari et al., 2026)."
            ),
        )
        w5, w6 = st.columns(2)
        wagner_method: Literal["linear", "bohr"] = w5.radio(
            "Mean Capillary PO2 Method",
            options=["linear", "bohr"],
            format_func=lambda m: (
                "Linear (Pcap = 2·PvO2)"
                if m == "linear"
                else "Bohr-Integrated Capillary"
            ),
            horizontal=True,
        )
        body_mass_kg = float(
            w6.number_input(
                "Body Mass (kg)",
                min_value=30.0,
                max_value=150.0,
                value=70.0,
                step=1.0,
            )
        )

        pb_check = float(rbc.barometric_pressure_altitude(altitude_m))
        ph2o_check = float(rbc.water_vapor_pressure(state.temp_c))
        pao2_check = float(
            rbc.alveolar_po2(
                barometric_pressure_mmhg=pb_check,
                paco2_mmhg=state.pco2,
                ph2o_mmhg=ph2o_check,
                clip_zero=True,
            )
        )
        po2_art_check = float(rbc.arterial_po2_from_alveolar(pao2_check))

        if po2_art_check <= po2_mito:
            st.warning(
                f"Estimated arterial PO2 ({po2_art_check:.1f} mmHg) does not exceed "
                f"mitochondrial PO2 ({po2_mito:.1f} mmHg); lower altitude or PCO2."
            )
        else:
            wag_res = compute_wagner_tab(
                state,
                cardiac_output_l_min=q_wagner,
                dmo2_ml_min_mmhg=dmo2,
                altitude_m=altitude_m,
                po2_mito=po2_mito,
                method=wagner_method,
                body_mass_kg=body_mass_kg,
            )
            wag_res["fig_plotly"].update_layout(height=500)
            cur = wag_res["cur_result"]
            base = wag_res["base_result"]

            col_w_chart, col_w_metrics = st.columns([2, 1], gap="large")
            with col_w_chart:
                st.plotly_chart(wag_res["fig_plotly"], width="stretch")
            with col_w_metrics:
                st.subheader("Wagner Equilibrium")
                st.metric(
                    "VO2max (Current)",
                    f"{cur.vo2max_l_min:.2f} L/min",
                    f"{cur.vo2max_l_min - base.vo2max_l_min:+.2f} L/min vs. sea level",
                )
                if cur.vo2max_ml_kg_min is not None:
                    st.metric(
                        "Relative VO2max",
                        f"{cur.vo2max_ml_kg_min:.1f} mL/kg/min",
                    )
                st.metric("Equilibrium PvO2", f"{cur.pvo2_mmhg:.1f} mmHg")
                st.metric("Barometric Pressure", f"{wag_res['pb_mmhg']:.1f} mmHg")
                st.metric("Estimated PaO2", f"{wag_res['po2_arterial']:.1f} mmHg")
                st.divider()
                st.download_button(
                    label="Download Wagner Diagram (SVG, 320 DPI)",
                    data=wag_res["svg_bytes"],
                    file_name="rbc_oxy_wagner_vo2max.svg",
                    mime="image/svg+xml",
                    width="stretch",
                )

    elif active_view == "nirs":
        n1, n2, n3, n4 = st.columns(4)
        pm_o2 = n1.slider(
            "Membrane PM,O2 (cm/s)",
            0.02,
            0.25,
            float(rbc.STANDARD_MEMBRANE_PERMEABILITY_CM_S),
            0.005,
            key="nirs_pm_o2",
        )
        tau_off = n2.slider(
            "tau_offload / FlowScore (s)",
            0.70,
            2.00,
            float(rbc.STANDARD_TAU_OFFLOAD_S),
            0.05,
            key="nirs_tau_off",
        )
        f_rbc = n3.slider(
            "RBC Resistance Share (f_RBC)",
            0.0,
            1.0,
            float(rbc.STANDARD_RBC_RESISTANCE_FRACTION),
            0.05,
            key="nirs_f_rbc",
        )
        hct_mtc_on = n4.checkbox(
            "Enable Stievano Hct-MTC Scaling",
            value=False,
            key="nirs_hct_mtc",
        )

        m1, m2, m3, m4 = st.columns(4)
        mtt_s = m1.slider(
            "Mean Transit Time (s)", 0.30, 2.00, 0.75, 0.05, key="nirs_mtt"
        )
        cth_s = m2.slider("CTH (SD, s)", 0.00, 1.00, 0.25, 0.05, key="nirs_cth")
        po2_tis_nirs = m3.slider(
            "Tissue Sink PO2 (mmHg)", 2.0, 35.0, 20.0, 1.0, key="nirs_ptis"
        )
        cth_mode: Literal["coupled", "kinetics"] = m4.radio(
            "CTH Solver Mode",
            options=["coupled", "kinetics"],
            horizontal=True,
            key="nirs_cth_mode",
        )

        o1, o2, o3, o4 = st.columns(4)
        fiber_choice: rbc.FiberTypeName = o1.selectbox(
            "Muscle Fiber Type",
            options=list(rbc.FIBER_TYPE_PRESETS.keys()),
            format_func=lambda k: rbc.FIBER_TYPE_PRESETS[k].label,
            index=list(rbc.FIBER_TYPE_PRESETS.keys()).index("mixed_vl"),
            filter_mode=None,
            key="nirs_fiber",
        )
        f_blood = o2.slider(
            "Muscle Blood Volume Fraction",
            0.01,
            0.08,
            0.03,
            0.005,
            key="nirs_fblood",
        )
        t_occ_s = o3.slider(
            "Arterial Occlusion Duration (s)",
            60.0,
            600.0,
            300.0,
            30.0,
            key="nirs_tocc",
        )
        vo2_tis_e5 = o4.slider(
            "Resting Tissue VO2 (×10⁻⁵ mL/mL/s)",
            1.0,
            15.0,
            5.0,
            0.5,
            key="nirs_vo2tis",
        )

        nirs_res = compute_microvascular_nirs_tab(
            state,
            po2_arterial=95.0,
            po2_tissue=po2_tis_nirs,
            mtt_s=mtt_s,
            cth_s=cth_s,
            cth_mode=cth_mode,
            membrane_permeability_cm_s=pm_o2,
            tau_offload_s=tau_off,
            rbc_resistance_fraction=f_rbc,
            hct_mtc_scaling=hct_mtc_on,
            fiber_type=fiber_choice,
            blood_volume_fraction=f_blood,
            t_occ_s=t_occ_s,
            vo2_tissue_ml_o2_ml_s=vo2_tis_e5 * 1.0e-5,
        )

        cth_obj = nirs_res["cth_result"]
        nf = nirs_res["nirs_flowing"]
        occ_cur = nirs_res["occ_current"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Effective D_eff", f"{nirs_res['effective_conductance']:.3f}")
        k2.metric(
            "Effective OER (CTH)",
            f"{cth_obj.oer_effective * 100.0:.1f}%",
            f"{-cth_obj.extraction_penalty * 100.0:+.2f}% vs. hom.",
        )
        k3.metric("Flowing NIRS TSI%", f"{nf.tsi_pct:.1f}%")
        k4.metric(
            "Hb / Mb Heme Share",
            f"{nf.hb_signal_fraction * 100:.0f}% / {nf.mb_signal_fraction * 100:.0f}%",
        )
        k5.metric("End-Occlusion ΔHHb", f"{occ_cur.delta_hhb_um[-1]:+.1f} µM")

        st.plotly_chart(nirs_res["fig_cth_plotly"], width="stretch")
        col_occ, col_dec = st.columns([2, 1], gap="large")
        with col_occ:
            st.plotly_chart(nirs_res["fig_occ_plotly"], width="stretch")
        with col_dec:
            st.plotly_chart(nirs_res["fig_decomp_plotly"], width="stretch")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Download CTH Figure (SVG, 320 DPI)",
            data=nirs_res["svg_cth_bytes"],
            file_name="rbc_oxy_cth_extraction.svg",
            mime="image/svg+xml",
            width="stretch",
        )
        dl2.download_button(
            label="Download NIRS Occlusion Figure (SVG, 320 DPI)",
            data=nirs_res["svg_occ_bytes"],
            file_name="rbc_oxy_nirs_occlusion.svg",
            mime="image/svg+xml",
            width="stretch",
        )


if __name__ == "__main__":
    main()
