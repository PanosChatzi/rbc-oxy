"""Generate the publication-grade 2x2 summary figure for the JOSS manuscript.

Run from the repository root::

    python paper/make_figure.py

Writes ``paper/figure1.png`` (300 DPI) illustrating the three biological levels
modeled by ``rbc-oxy`` v0.3.0:
  A. Hemoglobin & Blood: equilibrium ODC (rest, exercise Bohr shift, 20% COHb).
  B. Microvascular Offloading & Gamma CTH: extraction penalty from transit-time
     heterogeneity and elevated single-RBC offloading resistance (FlowScore).
  C. Coupled Hb + Mb Muscle NIRS: zero-flow arterial occlusion separating Hb vs.
     Mb saturation and RBC membrane/FlowScore resistance effects.
  D. Systemic VO2max (Wagner diagram): convective-diffusive equilibrium across
     exercise Bohr shift, impaired microvascular DO2, and 3000 m altitude.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import rbc_oxy as rbc
from rbc_oxy import (
    STANDARD_STATE,
    NIRSOpticalConfig,
    OffloadingResistanceParams,
    PhysiologicalState,
)

# Colorblind-safe Okabe-Ito inspired publication palette
INK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
SLATE = "#374151"


def _style_axis(ax: plt.Axes, tag: str, title: str) -> None:
    """Apply clean journal typography and subtle framing."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=INK, labelsize=8.5, length=3.5, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        f"{tag}  {title}",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        pad=8,
    )


def build_joss_figure(output_path: Path) -> Path:
    """Render and save ``paper/figure1.png``."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelsize": 9.2,
            "axes.labelcolor": INK,
            "legend.fontsize": 7.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=300)
    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        top=0.93,
        bottom=0.08,
        wspace=0.25,
        hspace=0.34,
    )

    # ------------------------------------------------------------------
    # Panel A: Hemoglobin & Blood — ODC, Bohr Shift & 20% COHb
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    po2 = np.linspace(0.0, 120.0, 400)
    ex_state = PhysiologicalState(
        ph_plasma=7.22, pco2=48.0, temp_c=38.8, bpg_mm=4.95, hb_g_dl=15.5, hct=0.47
    )
    cohb_state = PhysiologicalState(f_cohb=0.20)

    so2_rest = rbc.so2_dash(po2, state=STANDARD_STATE, as_percent=True)
    so2_ex = rbc.so2_dash(po2, state=ex_state, as_percent=True)
    eq_cohb = rbc.dyshemoglobin_equilibrium(po2, state=cohb_state, as_percent=True)

    p50_rest = rbc.p50_dash(state=STANDARD_STATE)
    p50_ex = rbc.p50_dash(state=ex_state)
    p50_cohb = rbc.p50_dyshemoglobin(state=cohb_state)

    ax_a.plot(
        po2,
        so2_rest,
        color=BLUE,
        lw=2.1,
        label=f"Standard rest ($P_{{50}}$ = {p50_rest:.1f} mmHg)",
    )
    ax_a.plot(
        po2,
        so2_ex,
        color=VERMILION,
        lw=2.1,
        ls="--",
        label=f"Exercise Bohr shift ($P_{{50}}$ = {p50_ex:.1f} mmHg)",
    )
    ax_a.plot(
        po2,
        eq_cohb.fractional_fo2hb,
        color=PURPLE,
        lw=2.1,
        ls="-.",
        label=f"20% COHb ($F\\mathrm{{O_2Hb}}$, $P_{{50}}$ = {p50_cohb:.1f} mmHg)",
    )

    ax_a.axhline(50.0, color=MUTED, lw=0.8, ls=":", alpha=0.8)
    ax_a.scatter(
        [p50_rest, p50_ex],
        [50.0, 50.0],
        color=[BLUE, VERMILION],
        s=28,
        zorder=5,
    )
    ax_a.annotate(
        "Bohr right shift\n(+O$_2$ unloading)",
        xy=(p50_ex, 50.0),
        xytext=(54.0, 31.0),
        fontsize=7.8,
        color=VERMILION,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.0},
    )
    cohb_100 = rbc.dyshemoglobin_equilibrium(
        100.0, state=cohb_state, as_percent=True
    ).fractional_fo2hb
    ax_a.annotate(
        "COHb ceiling (80%)",
        xy=(100.0, float(cohb_100)),
        xytext=(68.0, 62.0),
        fontsize=7.6,
        color=PURPLE,
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.9},
    )
    ax_a.set_xlim(0, 120)
    ax_a.set_ylim(0, 105)
    ax_a.set_xlabel(r"$P\mathrm{O_2}$ (mmHg)")
    ax_a.set_ylabel(r"Saturation / $F\mathrm{O_2Hb}$ (%)")
    ax_a.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor=GRID,
        loc="lower right",
    )
    _style_axis(ax_a, "A.", "Hemoglobin & Blood: ODC, Bohr & Dyshemoglobins")

    # ------------------------------------------------------------------
    # Panel B: Microvascular CTH & RBC Offloading Resistance
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    cv_grid = np.linspace(0.05, 1.35, 18)
    mtt_s = 0.75
    d_o2_base = 0.25

    oer_fresh = np.empty_like(cv_grid)
    oer_stiff = np.empty_like(cv_grid)
    oer_low_pm = np.empty_like(cv_grid)

    res_stiff = OffloadingResistanceParams(tau_offload_s=1.66)
    res_low_pm = OffloadingResistanceParams(membrane_permeability_cm_s=0.014)

    for idx, cv in enumerate(cv_grid):
        r_fresh = rbc.simulate_cth(
            po2_arterial=95.0,
            po2_tissue=10.0,
            mtt_s=mtt_s,
            cv=float(cv),
            o2_diffusing_conductance=d_o2_base,
            state=ex_state,
            mode="kinetics",
            n_quad=24,
        )
        r_stiff = rbc.simulate_cth(
            po2_arterial=95.0,
            po2_tissue=10.0,
            mtt_s=mtt_s,
            cv=float(cv),
            o2_diffusing_conductance=d_o2_base,
            state=ex_state,
            mode="kinetics",
            resistance=res_stiff,
            n_quad=24,
        )
        r_pm = rbc.simulate_cth(
            po2_arterial=95.0,
            po2_tissue=10.0,
            mtt_s=mtt_s,
            cv=float(cv),
            o2_diffusing_conductance=d_o2_base,
            state=ex_state,
            mode="kinetics",
            resistance=res_low_pm,
            n_quad=24,
        )
        oer_fresh[idx] = 100.0 * r_fresh.oer_effective
        oer_stiff[idx] = 100.0 * r_stiff.oer_effective
        oer_low_pm[idx] = 100.0 * r_pm.oer_effective

    oer_homog = 100.0 * r_fresh.oer_homogeneous

    ax_b.axhline(
        oer_homog,
        color=MUTED,
        lw=1.0,
        ls=":",
        label=f"Homogeneous limit ({oer_homog:.1f}%)",
    )
    ax_b.plot(
        cv_grid,
        oer_fresh,
        color=BLUE,
        lw=2.1,
        label=r"Fresh RBC ($\tau_{\mathrm{offload}}$ = 1.0 s)",
    )
    ax_b.plot(
        cv_grid,
        oer_stiff,
        color=AMBER,
        lw=2.1,
        ls="--",
        label=r"Elevated FlowScore ($\tau_{\mathrm{offload}}$ = 1.66 s)",
    )
    ax_b.plot(
        cv_grid,
        oer_low_pm,
        color=VERMILION,
        lw=2.1,
        ls="-.",
        label=r"Channel-blocked $P_{M,\mathrm{O_2}}$ (0.014 cm/s)",
    )
    ax_b.fill_between(
        cv_grid,
        oer_fresh,
        oer_homog,
        color=BLUE,
        alpha=0.10,
    )
    y_min_b = max(0.0, float(np.min(oer_low_pm)) - 13.0)
    y_max_b = min(100.0, oer_homog + 5.5)
    ax_b.annotate(
        "CTH shunting penalty",
        xy=(1.18, float(np.interp(1.18, cv_grid, oer_fresh)) + 1.8),
        xytext=(0.76, oer_homog + 2.0),
        fontsize=7.6,
        color=BLUE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9},
    )
    ax_b.set_xlim(0.05, 1.35)
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_b.set_xlabel("Transit-time heterogeneity (CV = CTH / MTT)")
    ax_b.set_ylabel(r"Effective $\mathrm{O_2}$ extraction (%)")
    ax_b.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor=GRID,
        loc="lower left",
    )
    _style_axis(ax_b, "B.", "Capillary Level: Gamma CTH & Offloading Resistance")

    # ------------------------------------------------------------------
    # Panel C: Muscle NIRS — Zero-Flow Arterial Occlusion (Hb + Mb)
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    nirs_cfg = NIRSOpticalConfig(fiber_type="mixed_vl")
    occ_ctrl = rbc.simulate_arterial_occlusion_nirs(
        t_occ_s=300.0,
        vo2_tissue_ml_o2_ml_s=8.0e-5,
        diffusing_conductance=0.008,
        state=STANDARD_STATE,
        config=nirs_cfg,
    )
    occ_res = rbc.simulate_arterial_occlusion_nirs(
        t_occ_s=300.0,
        vo2_tissue_ml_o2_ml_s=8.0e-5,
        diffusing_conductance=0.008,
        state=STANDARD_STATE,
        config=nirs_cfg,
        resistance=OffloadingResistanceParams(membrane_permeability_cm_s=0.014),
    )

    t_s = occ_ctrl.time_s
    ax_c.plot(
        t_s, occ_ctrl.tsi_pct, color=INK, lw=2.2, label="NIRS TSI (Hb + Mb, normal)"
    )
    ax_c.plot(
        t_s,
        100.0 * occ_ctrl.so2_hb,
        color=BLUE,
        lw=1.9,
        ls="--",
        label=r"Capillary Hb $S\mathrm{O_2}$ (normal)",
    )
    ax_c.plot(
        t_s,
        100.0 * occ_ctrl.so2_mb,
        color=TEAL,
        lw=1.9,
        ls="-.",
        label=r"Intracellular Mb $S\mathrm{O_2}$ (normal)",
    )
    ax_c.plot(
        occ_res.time_s,
        100.0 * occ_res.so2_hb,
        color=VERMILION,
        lw=2.1,
        ls=":",
        label=r"Capillary Hb $S\mathrm{O_2}$ (low $P_{M,\mathrm{O_2}}$)",
    )
    t_annot = 110.0
    hb_res_val = float(np.interp(t_annot, occ_res.time_s, 100.0 * occ_res.so2_hb))
    ax_c.annotate(
        r"Trapped RBC $\mathrm{O_2}$" + "\n" + r"(blunted $\Delta\mathrm{HHb}$)",
        xy=(t_annot, hb_res_val),
        xytext=(155.0, max(hb_res_val + 18.0, 56.0)),
        fontsize=7.6,
        color=VERMILION,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.9},
    )
    ax_c.set_xlim(0, 300)
    ax_c.set_ylim(0, 105)
    ax_c.set_xlabel("Arterial occlusion time (s)")
    ax_c.set_ylabel("Saturation / TSI (%)")
    ax_c.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor=GRID,
        loc="upper right",
    )
    _style_axis(ax_c, "C.", "Tissue NIRS: Zero-Flow Occlusion (Hb + Mb)")

    # ------------------------------------------------------------------
    # Panel D: Systemic VO2max — Wagner Convective-Diffusive Diagram
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    pb_alt = rbc.barometric_pressure_altitude(3000.0)
    pao2_alt = rbc.alveolar_po2(barometric_pressure_mmhg=pb_alt, paco2_mmhg=34.0)
    pa_alt = rbc.arterial_po2_from_alveolar(pao2_alt, aa_gradient_mmhg=5.0)

    w_base = rbc.wagner_vo2max(
        cardiac_output_l_min=22.0,
        dmo2_ml_min_mmhg=75.0,
        po2_arterial=95.0,
        state=STANDARD_STATE,
        method="bohr",
    )
    w_bohr = rbc.wagner_vo2max(
        cardiac_output_l_min=22.0,
        dmo2_ml_min_mmhg=75.0,
        po2_arterial=95.0,
        state=ex_state,
        method="bohr",
    )
    w_low_do2 = rbc.wagner_vo2max(
        cardiac_output_l_min=22.0,
        dmo2_ml_min_mmhg=45.0,
        po2_arterial=95.0,
        state=ex_state,
        method="bohr",
    )
    w_alt = rbc.wagner_vo2max(
        cardiac_output_l_min=22.0,
        dmo2_ml_min_mmhg=75.0,
        po2_arterial=pa_alt,
        state=ex_state,
        method="bohr",
    )

    ax_d.plot(
        w_base.pvo2_grid_mmhg,
        w_base.convective_vo2_ml_min / 1000.0,
        color=BLUE,
        lw=1.9,
        label=f"Sea-level standard ({w_base.vo2max_l_min:.2f} L/min)",
    )
    ax_d.plot(
        w_bohr.pvo2_grid_mmhg,
        w_bohr.convective_vo2_ml_min / 1000.0,
        color=TEAL,
        lw=2.0,
        ls="--",
        label=f"Exercise Bohr shift ({w_bohr.vo2max_l_min:.2f} L/min)",
    )
    ax_d.plot(
        w_alt.pvo2_grid_mmhg,
        w_alt.convective_vo2_ml_min / 1000.0,
        color=PURPLE,
        lw=1.9,
        ls="-.",
        label=f"3000 m altitude ({w_alt.vo2max_l_min:.2f} L/min)",
    )

    ax_d.plot(
        w_bohr.pvo2_grid_mmhg,
        w_bohr.diffusive_vo2_ml_min / 1000.0,
        color=SLATE,
        lw=1.4,
        ls="-",
        alpha=0.8,
    )
    ax_d.plot(
        w_low_do2.pvo2_grid_mmhg,
        w_low_do2.diffusive_vo2_ml_min / 1000.0,
        color=VERMILION,
        lw=1.8,
        ls=":",
        label=f"Impaired $D\\mathrm{{O_2}}$ ({w_low_do2.vo2max_l_min:.2f} L/min)",
    )

    pts = [
        (w_base, BLUE),
        (w_bohr, TEAL),
        (w_low_do2, VERMILION),
        (w_alt, PURPLE),
    ]
    for w_res, col in pts:
        ax_d.scatter(
            [w_res.pvo2_mmhg],
            [w_res.vo2max_l_min],
            color=col,
            edgecolor="white",
            linewidth=0.9,
            s=46,
            zorder=6,
        )

    normal_do2_y = float(
        np.interp(
            10.0, w_bohr.pvo2_grid_mmhg, w_bohr.diffusive_vo2_ml_min / 1000.0
        )
    )
    ax_d.annotate(
        r"Normal $D\mathrm{O_2}$",
        xy=(10.0, normal_do2_y),
        xytext=(3.0, 2.85),
        fontsize=7.6,
        color=SLATE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.8},
    )
    ax_d.annotate(
        r"Lower $D\mathrm{O_2}$" + "\n(resistance / CTH)",
        xy=(w_low_do2.pvo2_mmhg, w_low_do2.vo2max_l_min),
        xytext=(44.5, 1.85),
        fontsize=7.5,
        color=VERMILION,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.9},
    )

    ax_d.set_xlim(0, 62)
    ax_d.set_ylim(0, 5.6)
    ax_d.set_xlabel(r"Mixed venous $P_v\mathrm{O_2}$ (mmHg)")
    ax_d.set_ylabel(r"$\dot{V}\mathrm{O_2}$ (L min$^{-1}$)")
    ax_d.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor=GRID,
        loc="upper right",
    )
    _style_axis(
        ax_d, "D.", r"Systemic Level: Wagner $\dot{V}\mathrm{O}_{2\max}$ Equilibrium"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    out = build_joss_figure(Path(__file__).resolve().parent / "figure1.png")
    print(f"Saved JOSS summary figure to {out} ({out.stat().st_size:,} bytes)")
