"""Generate the rbc-oxy v0.3.0 launch figures (PNG @ 220 dpi + SVG).

Every curve is computed with ``rbc_oxy`` v0.3.0; this script only arranges and
re-sizes the Matplotlib output for social-media slides.

Run from the repository root::

    .\\.venv\\Scripts\\python.exe scripts\\make_launch_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import rbc_oxy as rbc  # noqa: E402
from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "launch" / "v0.3.0" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0B1220"
RED = "#D62728"
BLUE = "#1F77B4"
ORANGE = "#E66100"
GREEN = "#1B9E77"
GREY = "#555555"


def boost(fig, scale: float) -> None:
    """Scale every text element (titles, ticks, legends, annotations)."""
    fig.canvas.draw()
    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * scale)


def save(fig, name: str, scale: float = 1.25) -> None:
    boost(fig, scale)
    fig.tight_layout()
    rbc.save_publication_figure(fig, OUT / f"{name}.png", dpi=220)
    rbc.save_publication_figure(fig, OUT / f"{name}.svg")
    plt.close(fig)
    print("saved", name)


def tag(ax, letter: str) -> None:
    ax.text(
        -0.02,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=17,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="right",
    )


# ---------------------------------------------------------------------------
# Fig 1 - Scale 1: Hemoglobin & blood (2x2)
# ---------------------------------------------------------------------------
def fig1_scale1() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.2))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    work = PhysiologicalState(ph_plasma=7.25, pco2=55.0, temp_c=40.0)
    p50_rest = float(rbc.p50_dash(state=STANDARD_STATE))
    p50_work = float(rbc.p50_dash(state=work))
    rbc.plot_odc_shift(
        STANDARD_STATE,
        work,
        ax=ax_a,
        model="dash",
        baseline_label=f"Rest (P50 {p50_rest:.1f})",
        shifted_label=f"Heavy exercise (P50 {p50_work:.1f})",
        shifted_color=RED,
        show_legend=True,
        show_delta_p50=False,
        show_arrow=False,
        title="Bohr effect: pH 7.25, PCO\u2082 55, 40 \u00b0C",
    )
    bpg = PhysiologicalState(bpg_mm=7.0)
    p50_bpg = float(rbc.p50_dash(state=bpg))
    rbc.plot_odc_shift(
        STANDARD_STATE,
        bpg,
        ax=ax_b,
        model="dash",
        baseline_label=f"2,3-BPG 4.65 mM (P50 {p50_rest:.1f})",
        shifted_label=f"2,3-BPG 7.0 mM (P50 {p50_bpg:.1f})",
        shifted_color=ORANGE,
        show_legend=True,
        show_delta_p50=False,
        show_arrow=False,
        title="2,3-BPG",
    )
    print(
        "  P50 rest/work/bpg:",
        round(p50_rest, 2),
        round(p50_work, 2),
        round(p50_bpg, 2),
    )

    po2 = np.linspace(0.0, 100.0, 201)
    ref = rbc.so2_dash(po2, state=STANDARD_STATE, as_percent=True)
    ax_c.plot(po2, ref, color="black", lw=2.0, ls="--", label="Normal HbA")
    scen = (
        ("COHb 20 %", PhysiologicalState(f_cohb=0.20), RED),
        ("MetHb 20 %", PhysiologicalState(f_methb=0.20), ORANGE),
        ("HbF 80 %", PhysiologicalState(f_hbf=0.80), BLUE),
    )
    for label, st, color in scen:
        eq = rbc.dyshemoglobin_equilibrium(po2, state=st, as_percent=True)
        ax_c.plot(po2, eq.functional_so2, color=color, lw=2.4, label=label)
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 100)
    ax_c.set_xlabel("Partial pressure of oxygen (mmHg)", fontweight="bold")
    ax_c.set_ylabel("Functional saturation (%)", fontweight="bold")
    ax_c.set_title("Dyshemoglobins & HbF", fontweight="bold")
    ax_c.legend(frameon=False, loc="lower right")

    pco2 = np.linspace(10.0, 80.0, 141)
    oxy = np.asarray(
        rbc.blood_co2_content_dash(pco2, po2=100.0, state=STANDARD_STATE).total_co2
    )
    deoxy = np.asarray(
        rbc.blood_co2_content_dash(pco2, po2=20.0, state=STANDARD_STATE).total_co2
    )
    gap = deoxy - oxy
    ax_d.plot(pco2, gap, color=BLUE, lw=2.6)
    ax_d.fill_between(pco2, 0.0, gap, color=BLUE, alpha=0.12)
    i = int(np.argmin(np.abs(pco2 - 40.0)))
    ax_d.plot([40.0], [gap[i]], "o", color=INK, ms=7)
    ax_d.annotate(
        f"{gap[i]:.1f} mL CO\u2082/dL extra\n"
        f"({100.0 * gap[i] / deoxy[i]:.1f} % of content)\n"
        f"at PCO\u2082 40 mmHg",
        xy=(40.0, gap[i]),
        xytext=(44, gap[i] * 0.45),
        arrowprops={"arrowstyle": "->", "color": INK},
        fontsize=10.5,
        color=INK,
    )
    print(
        "  Haldane gap at PCO2 40 (mL/dL):",
        round(float(gap[i]), 3),
        " content:",
        round(float(deoxy[i]), 2),
    )
    ax_d.set_ylim(0, float(gap.max()) * 1.3)
    ax_d.set_xlim(10, 80)
    ax_d.set_xlabel("Partial pressure of CO\u2082 (mmHg)", fontweight="bold")
    ax_d.set_ylabel("Extra CO\u2082 carried (mL/dL)", fontweight="bold")
    ax_d.set_title(
        "Haldane: deoxy blood (PO\u2082 20)\n"
        "carries more CO\u2082 than oxy (PO\u2082 100)",
        fontweight="bold",
    )

    for ax, letter in zip(axes.ravel(), "ABCD"):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        tag(ax, letter)
    save(fig, "fig1_scale1_blood", scale=1.2)


# ---------------------------------------------------------------------------
# Fig 2 - Scale 2a: coupled Bohr-Haldane capillary
# ---------------------------------------------------------------------------
def fig2_coupled() -> None:
    prof = rbc.simulate_coupled_capillary(
        po2_arterial=95.0,
        po2_tissue=20.0,
        pco2_tissue=46.0,
        transit_time_s=0.75,
    )
    print(
        "  coupled: PO2",
        round(float(prof.po2_mmhg[0]), 1),
        "->",
        round(float(prof.po2_mmhg[-1]), 1),
        " pH",
        round(float(prof.ph_plasma[0]), 3),
        "->",
        round(float(prof.ph_plasma[-1]), 3),
        " extraction",
        round(prof.o2_extraction_ratio, 3),
        " RER",
        round(prof.respiratory_exchange_ratio, 2),
    )
    print("  coupled fields:", [a for a in dir(prof) if not a.startswith("_")])
    fig, axes = rbc.plot_coupled_capillary(
        prof,
        backend="matplotlib",
        as_percent=True,
        title=None,
        figsize=(11.5, 8.0),
        show_legend=False,
    )
    a00, a01, a10, a11 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    a00.text(0.22, 76.0, "PO\u2082", color="black", fontsize=13, fontweight="bold")
    a00.text(0.6, 49.0, "PCO\u2082", color=RED, fontsize=13, fontweight="bold")
    a01.set_title("Hb O\u2082 & carbamino saturation", fontweight="bold")
    a01.text(0.45, 86.0, "SO\u2082", color="black", fontsize=13, fontweight="bold")
    a01.text(
        0.45, 11.0, "Carbamino (SHbCO\u2082)", color=RED, fontsize=13, fontweight="bold"
    )
    a10.text(
        0.55,
        0.2,
        "Plasma pH \u2193",
        transform=a10.transAxes,
        color=BLUE,
        fontsize=13,
        fontweight="bold",
    )
    a10.text(
        0.52,
        0.72,
        "P50 \u2191 (Bohr)",
        transform=a10.transAxes,
        color=RED,
        fontsize=13,
        fontweight="bold",
    )
    a11.text(
        0.3,
        0.1,
        "O\u2082 content \u2193",
        transform=a11.transAxes,
        color="black",
        fontsize=13,
        fontweight="bold",
    )
    a11.text(
        0.48,
        0.66,
        "CO\u2082 content \u2191",
        transform=a11.transAxes,
        color=GREEN,
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "fig2_capillary_bohr_haldane", scale=1.15)


# ---------------------------------------------------------------------------
# Fig 3 - Scale 2b: offloading resistance (membrane / FlowScore / Hct)
# ---------------------------------------------------------------------------
def fig3_resistance() -> None:
    base_g = 0.25
    OR = rbc.OffloadingResistanceParams
    cases = [
        ("Fresh RBC\n(\u03c4 = 1.0 s)", OR()),
        ("Stiffened RBC\n(\u03c4 = 1.28 s)", OR(tau_offload_s=1.28)),
        ("Cold-stored RBC\n(\u03c4 = 1.66 s)", OR(tau_offload_s=1.66)),
        ("Membrane P\u2098\n0.08 cm/s", OR(membrane_permeability_cm_s=0.08)),
        ("Capillary Hct\n0.09", OR(hct=0.09)),
        (
            "Combined\n\u03c4 1.66 + P\u2098 0.08",
            OR(tau_offload_s=1.66, membrane_permeability_cm_s=0.08),
        ),
    ]
    vals = [
        100.0 * float(rbc.effective_diffusing_conductance(base_g, params=p)) / base_g
        for _, p in cases
    ]
    for (n, _), v in zip(cases, vals):
        print("  D_eff", n.replace("\n", " "), round(v, 1))

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.0, 6.0), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    colors = [INK, ORANGE, ORANGE, BLUE, GREEN, RED]
    ypos = np.arange(len(cases))[::-1]
    ax_l.barh(ypos, vals, color=colors, height=0.62)
    for y, v in zip(ypos, vals):
        ax_l.text(
            v + 1.5,
            y,
            f"{v:.0f} %",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
    ax_l.set_yticks(ypos)
    ax_l.set_yticklabels([c[0] for c in cases])
    ax_l.set_xlim(0, 125)
    ax_l.set_xlabel(
        "Effective diffusing conductance D_eff (% of baseline)", fontweight="bold"
    )
    ax_l.set_title("How much O\u2082 transfer is left?", fontweight="bold")

    combined = cases[-1][1]
    p0 = rbc.simulate_capillary_offloading(
        po2_arterial=95.0, po2_tissue=20.0, transit_time_s=0.75
    )
    p1 = rbc.simulate_capillary_offloading(
        po2_arterial=95.0,
        po2_tissue=20.0,
        transit_time_s=0.75,
        resistance=combined,
    )
    t0 = np.asarray(p0.time_s)
    ax_r.plot(t0, np.asarray(p0.po2_mmhg), color="black", lw=2.4, label="Baseline")
    ax_r.plot(
        np.asarray(p1.time_s),
        np.asarray(p1.po2_mmhg),
        color=RED,
        lw=2.4,
        ls="--",
        label="Combined resistance (D_eff \u221237 %)",
    )
    ax_r.axhline(20.0, color=GREY, lw=1.0, ls=":")
    ax_r.set_xlabel("Time in capillary (s)", fontweight="bold")
    ax_r.set_ylabel("Capillary PO\u2082 (mmHg)", fontweight="bold")
    ax_r.set_title("Slower hand-off along the capillary", fontweight="bold")
    ax_r.legend(frameon=False)
    print(
        "  exit PO2 base/res:",
        round(float(p0.po2_mmhg[-1]), 2),
        round(float(p1.po2_mmhg[-1]), 2),
        " extraction base/res:",
        round(p0.extraction_ratio, 4),
        round(p1.extraction_ratio, 4),
    )
    for ax in (ax_l, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    tag(ax_l, "A")
    tag(ax_r, "B")
    save(fig, "fig3_offloading_resistance", scale=1.2)


# ---------------------------------------------------------------------------
# Fig 4 - Scale 2c: Gamma CTH functional shunting
# ---------------------------------------------------------------------------
def fig4_cth() -> None:
    res = rbc.simulate_cth(
        po2_arterial=95.0,
        po2_tissue=20.0,
        mtt_s=0.75,
        cth_s=0.5,
        mode="coupled",
        n_quad=24,
    )
    print(
        "  CTH OER hom/eff:",
        round(res.oer_homogeneous, 4),
        round(res.oer_effective, 4),
        "penalty %:",
        round(res.relative_extraction_penalty_pct, 2),
        "PvO2:",
        round(res.pv_o2_mmhg, 2),
    )
    fig, _ = rbc.plot_cth_extraction(
        res, backend="matplotlib", title=None, figsize=(11.0, 5.6)
    )
    save(fig, "fig4_cth_functional_shunting", scale=1.2)


# ---------------------------------------------------------------------------
# Fig 5 - Level 5: Muscle tissue & NIRS (Hb + Mb split & zero-flow occlusion)
# ---------------------------------------------------------------------------
def fig5_nirs_hb_mb_occlusion() -> None:
    cth = rbc.simulate_cth(
        po2_arterial=95.0,
        po2_tissue=20.0,
        mtt_s=0.75,
        cth_s=0.25,
        mode="coupled",
        n_quad=24,
    )
    fibers = [
        ("Type I\n(oxidative)", "type_i"),
        ("Mixed VL\n(human quad)", "mixed_vl"),
        ("Type IIa\n(fast ox.)", "type_iia"),
        ("Type IIb/x\n(glycolytic)", "type_iibx"),
    ]
    hb_pcts, mb_pcts = [], []
    for _label, key in fibers:
        cfg = rbc.NIRSOpticalConfig(fiber_type=key)
        res_f = rbc.predict_nirs_from_capillary(cth, po2_tissue=20.0, config=cfg)
        hb_p = 100.0 * float(res_f.hb_signal_fraction)
        mb_p = 100.0 * float(res_f.mb_signal_fraction)
        hb_pcts.append(hb_p)
        mb_pcts.append(mb_p)
        print("  NIRS fiber", key, f"Hb={hb_p:.1f}% Mb={mb_p:.1f}%")

    kw = {"t_occ_s": 300.0, "vo2_tissue_ml_o2_ml_s": 2.0e-5, "n_points": 151}
    base = rbc.simulate_arterial_occlusion_nirs(**kw)
    res_occ = rbc.simulate_arterial_occlusion_nirs(
        resistance=rbc.OffloadingResistanceParams(
            tau_offload_s=2.0, membrane_permeability_cm_s=0.04
        ),
        **kw,
    )
    t = np.asarray(base.time_s)
    sel = t >= 20.0
    b_d = np.asarray(base.delta_hhb_um)
    r_d = np.asarray(res_occ.delta_hhb_um)
    pct = np.full_like(t, np.nan)
    pct[sel] = 100.0 * (r_d[sel] - b_d[sel]) / b_d[sel]
    k = int(np.nanargmin(pct))
    print(
        "  occlusion max dHHb diff:",
        f"{float(pct[k]):.2f}% at {float(t[k]):.0f}s; 300s: {float(pct[-1]):.2f}%",
    )

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(11.8, 5.7), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    ypos = np.arange(len(fibers))[::-1]
    ax_l.barh(ypos, hb_pcts, color=RED, height=0.58, label="Blood Hb")
    ax_l.barh(
        ypos,
        mb_pcts,
        left=hb_pcts,
        color=BLUE,
        height=0.58,
        label="Muscle Mb",
    )
    for y, hp, mp in zip(ypos, hb_pcts, mb_pcts):
        ax_l.text(
            hp / 2.0,
            y,
            f"{hp:.0f}%",
            va="center",
            ha="center",
            color="white",
            fontsize=11,
            fontweight="bold",
        )
        ax_l.text(
            hp + mp / 2.0,
            y,
            f"{mp:.0f}%",
            va="center",
            ha="center",
            color="white",
            fontsize=11,
            fontweight="bold",
        )
    ax_l.set_yticks(ypos)
    ax_l.set_yticklabels([f[0] for f in fibers])
    ax_l.set_xlim(0, 100)
    ax_l.set_xlabel("Share of muscle NIRS signal (%)", fontweight="bold")
    ax_l.set_title("Hb vs Mb optical blend by fiber type", fontweight="bold")
    ax_l.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )

    ax_r.axhline(0.0, color=GREY, lw=1.0)
    ax_r.plot(t[sel], pct[sel], color=RED, lw=2.8, label="High RBC resistance")
    ax_r.fill_between(t[sel], 0.0, pct[sel], color=RED, alpha=0.14)
    ax_r.plot([t[k]], [pct[k]], "o", color=INK, ms=7)
    ax_r.annotate(
        f"{pct[k]:.1f}% at {t[k]:.0f} s\n(O\u2082 trapped longer in RBC)",
        xy=(t[k], pct[k]),
        xytext=(t[k] + 35, pct[k] + 0.5),
        arrowprops={"arrowstyle": "->", "color": INK},
        fontsize=10.5,
        color=INK,
        fontweight="bold",
    )
    ax_r.set_xlim(0, 300)
    ax_r.set_ylim(min(float(pct[k]) * 1.45, -7.5), 0.8)
    ax_r.set_xlabel("Zero-flow arterial occlusion time (s)", fontweight="bold")
    ax_r.set_ylabel("Capillary \u0394HHb vs baseline (%)", fontweight="bold")
    ax_r.set_title("Zero-flow cuff: resistance blunts \u0394HHb", fontweight="bold")

    for ax in (ax_l, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    tag(ax_l, "A")
    tag(ax_r, "B")
    save(fig, "fig5_nirs_hb_mb_occlusion", scale=1.18)


# ---------------------------------------------------------------------------
# Fig 6 - Level 6: Wagner VO2max (P50 shift vs 63% microvascular conductance)
# ---------------------------------------------------------------------------
def fig6_wagner() -> None:
    work = PhysiologicalState(ph_plasma=7.25, pco2=55.0, temp_c=40.0)
    w_base = rbc.wagner_vo2max(
        cardiac_output_l_min=25.0,
        dmo2_ml_min_mmhg=90.0,
        po2_arterial=95.0,
        state=STANDARD_STATE,
        method="linear",
        body_mass_kg=70.0,
    )
    w_bohr = rbc.wagner_vo2max(
        cardiac_output_l_min=25.0,
        dmo2_ml_min_mmhg=90.0,
        po2_arterial=95.0,
        state=work,
        method="linear",
        body_mass_kg=70.0,
    )
    w_res = rbc.wagner_vo2max(
        cardiac_output_l_min=25.0,
        dmo2_ml_min_mmhg=90.0 * 0.631,
        po2_arterial=95.0,
        state=work,
        method="linear",
        body_mass_kg=70.0,
    )
    for name, w in (
        ("Baseline (P50 26.8, D 100%)", w_base),
        ("Right-shift (P50 37.8, D 100%)", w_bohr),
        ("Right-shift + D 63%", w_res),
    ):
        print(
            "  Wagner",
            name,
            f"VO2max={w.vo2max_l_min:.2f} L/min",
            f"PvO2={w.pvo2_mmhg:.1f} mmHg",
            f"OER={w.extraction_ratio * 100:.1f}%",
        )

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    # Convective curves (Fick delivery)
    ax.plot(
        w_base.pvo2_grid_mmhg,
        w_base.convective_vo2_ml_min / 1000.0,
        color="black",
        lw=2.6,
        label="Convective: Baseline (P\u2085\u2080 26.8 mmHg)",
    )
    ax.plot(
        w_bohr.pvo2_grid_mmhg,
        w_bohr.convective_vo2_ml_min / 1000.0,
        color=BLUE,
        lw=2.6,
        label="Convective: Right-shifted P\u2085\u2080 (37.8 mmHg)",
    )
    # Diffusive lines (Fick diffusion)
    ax.plot(
        w_base.pvo2_grid_mmhg,
        w_base.diffusive_vo2_ml_min / 1000.0,
        color="black",
        lw=2.2,
        ls="--",
        label="Diffusive: Normal DMO\u2082 (100%)",
    )
    ax.plot(
        w_res.pvo2_grid_mmhg,
        w_res.diffusive_vo2_ml_min / 1000.0,
        color=RED,
        lw=2.4,
        ls="--",
        label="Diffusive: RBC resistance DMO\u2082 (63%)",
    )

    # Three operating points — placed in unobstructed white space
    pts = [
        (
            w_base,
            "black",
            f"\u2460 Baseline\n{w_base.vo2max_l_min:.2f} L/min",
            (1.8, 2.95),
        ),
        (
            w_bohr,
            BLUE,
            (
                f"\u2461 Right-shift P\u2085\u2080\n"
                f"{w_bohr.vo2max_l_min:.2f} L/min (+11%)"
            ),
            (40.5, 3.95),
        ),
        (
            w_res,
            RED,
            (
                f"\u2462 + RBC resistance (63%)\n"
                f"{w_res.vo2max_l_min:.2f} L/min (\u22128%)"
            ),
            (40.5, 2.35),
        ),
    ]
    for w, color, text, xy_txt in pts:
        ax.plot(
            w.pvo2_mmhg,
            w.vo2max_l_min,
            "o",
            color=color,
            ms=9.5,
            mec="white",
            mew=1.5,
            zorder=5,
        )
        ax.annotate(
            text,
            xy=(w.pvo2_mmhg, w.vo2max_l_min),
            xytext=xy_txt,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.7},
            color=color,
            fontsize=10.8,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.9,
            },
        )

    ax.set_xlim(0, 64)
    ax.set_ylim(0, 5.4)
    ax.set_xlabel("Venous / capillary PO\u2082 (mmHg)", fontweight="bold")
    ax.set_ylabel("Whole-body VO\u2082 (L O\u2082 / min)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=9.6,
        columnspacing=1.2,
    )
    save(fig, "fig6_wagner_vo2max", scale=1.18)


if __name__ == "__main__":
    fig1_scale1()
    fig2_coupled()
    fig3_resistance()
    fig4_cth()
    fig5_nirs_hb_mb_occlusion()
    fig6_wagner()
