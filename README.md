# rbc-oxy

[![CI](https://github.com/PanosChatzi/rbc-oxy/actions/workflows/ci.yml/badge.svg)](https://github.com/PanosChatzi/rbc-oxy/actions/workflows/ci.yml)
[![Docs](https://github.com/PanosChatzi/rbc-oxy/actions/workflows/docs.yml/badge.svg)](https://panoschatzi.github.io/rbc-oxy/)
[![PyPI](https://img.shields.io/pypi/v/rbc-oxy)](https://pypi.org/project/rbc-oxy/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24942458.svg)](https://doi.org/10.5281/zenodo.24942458)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rbc-oxygen-metabolism.streamlit.app/)
[![Release](https://img.shields.io/github/v/release/PanosChatzi/rbc-oxy)](https://github.com/PanosChatzi/rbc-oxy/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

Python package for modeling and simulating **erythrocyte oxygen and $\text{CO}_2$ metabolism**, from alveolar gas exchange and hemoglobin-oxygen dissociation to coupled Bohr–Haldane capillary transit and Wagner $\dot{V}\text{O}_{2\max}$.

Companion Python implementation to the R package [`PanosChatzi/erythrocyte-oxygen-metabolism`](https://github.com/PanosChatzi/erythrocyte-oxygen-metabolism) (`rbcOxy`) and the review paper:

> Chatzinikolaou, P. N., Margaritelis, N. V., Paschalis, V., Theodorou, A. A., Vrabas, I. S., Kyparos, A., D'Alessandro, A., & Nikolaidis, M. G. (2024). *Erythrocyte metabolism*. **Acta Physiologica**, 240(3), e14081. https://doi.org/10.1111/apha.14081

## Features

- **Hemoglobin-Oxygen Dissociation Models**
  - **Hill equation**: `so2_hill`, `po2_hill`, `p50_hill`, `hill_coefficient` (constant or $P_{\text{O}_2}$-dependent variable Hill exponent).
  - **Dash, Korman & Bassingthwaighte (2016)** + Siggaard-Andersen (1971) $\text{pH}_{\text{rbc}}$: `rbc_ph`, `p50_dash`, `so2_dash`, `po2_dash`, `dash_oxygen_equilibrium` accounting for $\text{pH}$, $P_{\text{CO}_2}$, temperature, and $2,3\text{-BPG}$.
  - **Classic Clinical ODC Models**: Severinghaus (1979) (`so2_severinghaus`, `po2_severinghaus`, `p50_severinghaus`), Kelman (1966) (`so2_kelman`, `po2_kelman`, `p50_kelman`), and Adair (1925) / Winslow (1977) (`so2_adair`, `po2_adair`, `p50_adair`) with analytical/numerical inverses.
- **Dyshemoglobins & Hb Variants**
  - Extended `PhysiologicalState` (`f_cohb`, `f_methb`, `f_hbf`, `functional_hb_g_dl`), co-oximetry `functional_so2` vs. `fractional_fo2hb`, $\text{COHb}$ / $\text{MetHb}$ left-shift (`dyshemoglobin_equilibrium`, `p50_dyshemoglobin`, `po2_dyshemoglobin`), and fetal hemoglobin (`so2_hbf`, `p50_hbf`).
- **Full $\text{CO}_2$ Transport, Haldane Effect & Coupled Capillary Kinetics**
  - Dash (2010, 2016) $\text{CO}_2$ speciation (`dissolved_co2_dash`, `bicarbonate_dash`, `carbamino_co2_dash`, `blood_co2_content_dash`), `haldane_shift`, and closed-buffer Van Slyke pH solver (`solve_blood_ph`).
  - Blood $\text{O}_2$ content (`blood_oxygen_content`, `blood_oxygen_content_dunn`, `blood_oxygen_content_dash`), Richardson (1993/1994) capillary transit time (`capillary_transit_time`), single-gas `simulate_capillary_offloading`, and coupled Bohr–Haldane `simulate_coupled_capillary`.
- **Microvascular Offloading Resistance & Capillary Transit-Time Heterogeneity (`v0.3.0`)**
  - `OffloadingResistanceParams`, `membrane_offloading_resistance` (Zhao & Occhipinti/Boron 2025), `flowscore_offloading_resistance` (Rabcuka et al., 2025 `tau_offload` / `FlowScore`), `capillary_mtc_hct` & `hct_mtc_scaling_factor` (Stievano et al., 2026), and series-partitioned `effective_diffusing_conductance`.
  - Jespersen & Østergaard (2012) Gamma capillary transit-time heterogeneity (`gamma_transit_time_pdf`, `simulate_cth`, `CTHResult`) quantifying functional shunting penalties and mixed-venous $P_v\text{O}_2$.
- **Coupled $\text{Hb} + \text{Mb}$ CW-NIRS Forward Model (`rbc_oxy.nirs`, `v0.3.0`)**
  - Myoglobin O₂ equilibrium (`so2_myoglobin`, `po2_myoglobin`, `myoglobin_oxygen_content`) and Al-Shammari et al. (2026) fiber-type presets (`FIBER_TYPE_PRESETS`: `type_i`, `type_iia`, `type_iibx`, `mixed_vl`).
  - Flowing CW-NIRS optical-compartment mapping (`predict_nirs_from_capillary`, `predict_nirs_from_saturations`, `NIRSOpticalConfig`) and zero-flow arterial occlusion (`simulate_arterial_occlusion_nirs`, `Q = 0`) predicting `TSI%`, `ΔHHb`, `ΔHMb`, and `ΔDeoxy-Heme` (`µM` heme).
- **Systemic $\text{O}_2$ Cascade & Wagner $\dot{V}\text{O}_{2\max}$**
  - Altitude barometric pressure (`barometric_pressure_altitude` with `west`/`isa` models), `water_vapor_pressure`, `alveolar_po2`, `arterial_po2_from_alveolar`, Fick principle (`vo2_fick`, `fick_from_states`), and `wagner_vo2max` (`method="linear"` and exact Bohr-integrated `method="bohr"`). For exercising skeletal muscle ($10\times M_0$), biophysical fiber modeling grounds non-zero intracellular/mitochondrial sink `po2_mito = 1.0–5.0 mmHg` (Al-Shammari et al., 2026).
- **Curated Literature Presets (`rbc_oxy.presets`)**
  - 21 provenance-annotated `PhysiologicalState` presets (`LITERATURE_PRESETS`, `ALL_PRESETS`, `get_preset`, `get_preset_info`, `list_presets`) from 2025–2026 human exercise, hypoxia, blood-storage, inflammation, and aging studies, with explicit `defaulted_fields` flags and a stored-RBC 2,3-BPG depletion caveat (Rogers et al., 2026 vs. Rabcuka et al., 2025).
- **Dual-Backend Plotting, Docs & Interactive Streamlit Explorer**
  - `plot_odc` (all 5 models), `plot_odc_shift`, `plot_odc_panel` (2×2 A.–D. journal figure + 320 DPI SVG export), `plot_capillary_profile`, `plot_coupled_capillary`, `plot_wagner_diagram`, `plot_cth_extraction`, `plot_nirs_occlusion`, and `plot_nirs_decomposition` (`backend="matplotlib"` or `"plotly"`).
  - Interactive Streamlit explorer (`src/rbc_oxy/app/streamlit_app.py`) organized as a lazy-evaluated 3-scale physiological cascade (*Hemoglobin & Blood*, *Capillary & NIRS*, *Systemic VO2max*) across 7 modules, with Standard Scenarios & Literature Presets selectors, defaulted-field/stored-RBC caveats, and a "How to Cite" box.
  - Full **MkDocs Material** documentation (`mkdocs.yml`, `docs/`) deployed via GitHub Pages.
- **Validated Against R `rbcOxy` & Published Benchmarks**
  - Cross-validated against R 4.4.2 golden fixtures (`tests/fixtures/*.csv`, relative tolerance $\le 10^{-11}$) and empirical human exercise, Bohr-slope, and offloading benchmarks (`tests/test_literature_validation.py`).

## Installation

```bash
# Core numerical package (NumPy + SciPy)
pip install rbc-oxy

# With Matplotlib + Plotly visualization backends
pip install "rbc-oxy[plot]"

# With Streamlit interactive explorer
pip install "rbc-oxy[plot,app]"

# Editable development install
pip install -e ".[all]"
```

## Quickstart

```python
import rbc_oxy as rbc
from rbc_oxy import PhysiologicalState, STANDARD_STATE

# 1. Dash & Bassingthwaighte (2016) equilibrium under exercise stress
exercise = PhysiologicalState(ph_plasma=7.22, pco2=48.0, temp_c=38.8, bpg_mm=4.95)
print(f"Rest P50:     {rbc.p50_dash(state=STANDARD_STATE):.2f} mmHg")
print(f"Exercise P50: {rbc.p50_dash(state=exercise):.2f} mmHg")

# 2. Publication Matplotlib ODC shift figure (or switch backend="plotly")
fig, ax = rbc.plot_odc_shift(
    baseline=STANDARD_STATE,
    shifted=exercise,
    backend="matplotlib",
    baseline_label="Rest",
    shifted_label="Exercise",
    shifted_linestyle="dashed",
)
rbc.save_publication_figure(fig, "odc_shift.svg", dpi=320)

# 3. Coupled Bohr-Haldane capillary offloading
coupled = rbc.simulate_coupled_capillary(
    po2_arterial=95.0, po2_tissue=20.0, pco2_tissue=46.0, transit_time_s=0.75
)

# 4. Lung-to-muscle O2 cascade & Wagner VO2max diagram (3000 m altitude)
pb_alt = rbc.barometric_pressure_altitude(3000.0, model="west")
pao2_alv = rbc.alveolar_po2(barometric_pressure_mmhg=pb_alt, paco2_mmhg=32.0)
pao2_art = rbc.arterial_po2_from_alveolar(pao2_alv, aa_gradient_mmhg=5.0)
wag_sea = rbc.wagner_vo2max(state=exercise, method="bohr")
wag_alt = rbc.wagner_vo2max(po2_arterial=pao2_art, state=exercise, method="bohr")
fig_w, ax_w = rbc.plot_wagner_diagram(
    {"Sea Level": wag_sea, "3000 m": wag_alt}, backend="matplotlib"
)

# 5. Microvascular resistance, Gamma CTH & arterial-occlusion Hb+Mb NIRS (v0.3.0)
res = rbc.OffloadingResistanceParams(membrane_permeability_cm_s=0.0693, tau_offload_s=1.35)
cth = rbc.simulate_cth(mtt_s=0.75, cth_s=0.35, state=exercise, resistance=res)
nirs_flow = rbc.predict_nirs_from_capillary(cth, po2_tissue=15.0, state=exercise)
nirs_occ = rbc.simulate_arterial_occlusion_nirs(t_occ_s=300.0, resistance=res)
```

See [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) and [notebooks/v02_wagner_bohr_haldane.ipynb](notebooks/v02_wagner_bohr_haldane.ipynb) for complete runnable tutorials.

## Interactive Explorer (Streamlit)

Try the live web app directly in your browser: **[rbc-oxygen-metabolism.streamlit.app](https://rbc-oxygen-metabolism.streamlit.app/)**

Or run it locally:

```bash
streamlit run src/rbc_oxy/app/streamlit_app.py
```

## Development, Docs & Testing

```bash
pytest -v
ruff check src tests
mkdocs build --strict
```

## Contributing & Support

Contributions, bug reports, and model/preset requests are welcome — please see [CONTRIBUTING.md](CONTRIBUTING.md), our [Code of Conduct](CODE_OF_CONDUCT.md), and [GitHub Issues](https://github.com/PanosChatzi/rbc-oxy/issues).

See [PLAN.md](PLAN.md) for the full engineering roadmap and [CITATION.cff](CITATION.cff) for citation metadata.
