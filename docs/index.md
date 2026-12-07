# rbc-oxy

**Mechanistic lung-to-muscle $\text{O}_2$ and $\text{CO}_2$ transport modeling in Python.**

`rbc-oxy` provides vectorized, finite-safe numerical implementations of erythrocyte oxygen and carbon dioxide transport physiology — spanning alveolar gas exchange, five published hemoglobin–oxygen dissociation curve (ODC) models, dyshemoglobins and fetal hemoglobin, whole-blood $\text{CO}_2$ speciation and Haldane buffering, coupled Bohr–Haldane capillary transit kinetics, and convective–diffusive Wagner $\dot{V}\text{O}_{2\max}$ equilibrium.

Companion Python package to the R package [`PanosChatzi/erythrocyte-oxygen-metabolism`](https://github.com/PanosChatzi/erythrocyte-oxygen-metabolism) (`rbcOxy`) and the review paper:

> Chatzinikolaou, P. N., Margaritelis, N. V., Paschalis, V., Theodorou, A. A., Vrabas, I. S., Kyparos, A., D'Alessandro, A., & Nikolaidis, M. G. (2024). *Erythrocyte metabolism*. **Acta Physiologica**, 240(3), e14081. <https://doi.org/10.1111/apha.14081>

## Key Capabilities

- **Five Hemoglobin–$\text{O}_2$ Dissociation Models:** Hill, Dash–Korman–Bassingthwaighte (2016) with Siggaard-Andersen (1971) $\text{pH}_{\text{rbc}}$, Severinghaus (1979), Kelman (1966), and Adair (1925) / Winslow (1977), each with fast exact/numerical inverses.
- **Dyshemoglobins & Variants:** Distinct co-oximetry semantics (`functional_so2` vs. `fractional_fo2hb`), $\text{COHb}$ / $\text{MetHb}$ leftward shifts, and fetal hemoglobin ($\text{HbF}$) with blunted 2,3-BPG sensitivity.
- **Full $\text{CO}_2$ Speciation & Coupled Capillary ODEs:** Dissolved $\text{CO}_2$, $\text{HCO}_3^-$, carbamino-$\text{HbCO}_2$, Van Slyke closed-buffer $\text{pH}$ solver (`solve_blood_ph`), Haldane shift, and simultaneous Bohr–Haldane capillary transit (`simulate_coupled_capillary`).
- **Systemic $\text{O}_2$ Cascade & Wagner $\dot{V}\text{O}_{2\max}$:** Altitude barometric pressure (`west`/`isa`), Alveolar Gas Equation ($P_A\text{O}_2$), Fick principle (`vo2_fick`, `fick_from_states`), and convective–diffusive `wagner_vo2max` (`method="linear"` or Bohr-integrated `method="bohr"`).
- **Curated Literature Presets:** 21 provenance-annotated `PhysiologicalState` presets (`rbc_oxy.presets`) from 2025–2026 studies with explicit defaulted-field tracking and modeling caveats.
- **Dual-Backend Plotting & Interactive Explorer:** Publication Matplotlib figures (320 DPI vector SVG export), interactive Plotly figures, and a 6-tab Streamlit web app ([rbc-oxygen-metabolism.streamlit.app](https://rbc-oxygen-metabolism.streamlit.app/)).

## Installation

```bash
# Core numerical package (NumPy + SciPy only)
pip install rbc-oxy

# With Matplotlib + Plotly plotting backends
pip install "rbc-oxy[plot]"

# With Streamlit interactive explorer
pip install "rbc-oxy[plot,app]"

# Development + documentation tooling
pip install -e ".[all]"
```

## Quickstart

```python
import rbc_oxy as rbc
from rbc_oxy import PhysiologicalState, STANDARD_STATE

# 1. Compare standard resting vs. post-VO2max literature preset (Kjeld et al., 2026)
post_ex = rbc.get_preset("kjeld_bhd_art_post_vo2max_lac")
print(f"Standard P50:     {rbc.p50_dash(state=STANDARD_STATE):.2f} mmHg")
print(f"Post-VO2max P50:  {rbc.p50_dash(state=post_ex):.2f} mmHg")  # 28.49 mmHg

# 2. Coupled Bohr-Haldane capillary offloading at exercise mitochondrial PO2 (2.0 mmHg)
coupled = rbc.simulate_coupled_capillary(
    po2_arterial=95.0,
    po2_tissue=2.0,
    pco2_tissue=52.0,
    transit_time_s=0.75,
    state=post_ex,
)
print(f"O2 unloaded: {coupled.o2_unloaded_ml_dl:.2f} mL O2/dL "
      f"(OER={coupled.o2_extraction_ratio:.1%})")

# 3. Bohr-integrated Wagner VO2max at sea level vs. 3000 m altitude
pb_3000 = rbc.barometric_pressure_altitude(3000.0, model="west")
pao2_3000 = rbc.arterial_po2_from_alveolar(
    rbc.alveolar_po2(barometric_pressure_mmhg=pb_3000, paco2_mmhg=32.0),
    aa_gradient_mmhg=5.0,
)
wag_sea = rbc.wagner_vo2max(state=post_ex, po2_mito=2.0, method="bohr")
wag_alt = rbc.wagner_vo2max(
    po2_arterial=pao2_3000, state=post_ex, po2_mito=2.0, method="bohr"
)
print(f"VO2max: {wag_sea.vo2max_l_min:.2f} L/min (sea level) vs. "
      f"{wag_alt.vo2max_l_min:.2f} L/min (3000 m)")
```

## How to Cite

If you use `rbc-oxy` in academic work, please cite both the archived software package (`doi:10.5281/zenodo.24942458`, see `CITATION.cff`) and Chatzinikolaou et al. (*Acta Physiologica*, 2024; 240(3): e14081; `doi:10.1111/apha.14081`).
