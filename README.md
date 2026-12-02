# rbc-oxy

[![CI](https://github.com/PanosChatzi/rbc-oxy/actions/workflows/ci.yml/badge.svg)](https://github.com/PanosChatzi/rbc-oxy/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rbc-oxy)](https://pypi.org/project/rbc-oxy/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rbc-oxygen-metabolism.streamlit.app/)
[![Release](https://img.shields.io/github/v/release/PanosChatzi/rbc-oxy)](https://github.com/PanosChatzi/rbc-oxy/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

Python package for modeling and simulating **erythrocyte oxygen metabolism**, hemoglobin-oxygen dissociation curves (ODC), blood oxygen transport capacity, and microvascular capillary offloading kinetics.

Companion Python implementation to the R package [`PanosChatzi/erythrocyte-oxygen-metabolism`](https://github.com/PanosChatzi/erythrocyte-oxygen-metabolism) (`rbcOxy`) and the review paper:

> Chatzinikolaou, P. N., Margaritelis, N. V., Paschalis, V., Theodorou, A. A., Vrabas, I. S., Kyparos, A., D'Alessandro, A., & Nikolaidis, M. G. (2024). *Erythrocyte metabolism*. **Acta Physiologica**, 240(3), e14081. https://doi.org/10.1111/apha.14081

## Features

- **Hemoglobin-Oxygen Dissociation Models**
  - **Hill equation**: `so2_hill`, `po2_hill`, `p50_hill`, `hill_coefficient` (supports constant or PO₂-dependent variable Hill exponent).
  - **Dash, Korman & Bassingthwaighte (2016)** + Siggaard-Andersen (1971) $\text{pH}_{\text{rbc}}$: `rbc_ph`, `p50_dash`, `so2_dash`, `po2_dash`, `dash_oxygen_equilibrium` accounting for $\text{pH}$, $P_{\text{CO}_2}$, temperature, and $2,3\text{-BPG}$.
- **Blood Oxygen Transport & Capillary Kinetics**
  - Dissolved vs. hemoglobin-bound oxygen (`blood_oxygen_content`, `blood_oxygen_content_dunn`, `blood_oxygen_content_dash`), arteriovenous difference, oxygen delivery ($\dot{D}\text{O}_2$), and extraction ratio (OER).
  - Richardson (1993/1994) capillary transit time (`capillary_transit_time`) and ODE-based capillary $\text{O}_2$ offloading (`simulate_capillary_offloading`).
- **Dual-Backend Plotting (`matplotlib` + `plotly`)**
  - `plot_odc`, `plot_odc_shift`, `plot_capillary_profile` with `backend="matplotlib"` (journal-ready static figures + 320 DPI SVG export) or `backend="plotly"` (interactive web charts).
- **Interactive Streamlit Explorer**
  - Browser-based simulator (`src/rbc_oxy/app/streamlit_app.py`) with physiological presets, real-time Plotly charts, and one-click publication SVG export.
- **Validated Against R `rbcOxy`**
  - Cross-validated against R 4.4.2 golden fixtures (`tests/fixtures/*.csv`, relative tolerance $\le 10^{-11}$).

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

# 3. Blood oxygen content & capillary offloading
so2_art = rbc.so2_dash(100.0, state=STANDARD_STATE)
cao2 = rbc.blood_oxygen_content_dash(100.0, so2_art, state=STANDARD_STATE)
do2 = rbc.oxygen_delivery(cardiac_output_l_min=5.0, cao2_ml_dl=cao2)
profile = rbc.simulate_capillary_offloading(
    po2_arterial=95.0, po2_tissue=20.0, transit_time_s=0.75
)
```

See [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) for a complete runnable tutorial.

## Interactive Explorer (Streamlit)

Try the live web app directly in your browser: **[rbc-oxygen-metabolism.streamlit.app](https://rbc-oxygen-metabolism.streamlit.app/)**

Or run it locally:

```bash
streamlit run src/rbc_oxy/app/streamlit_app.py
```

## Development & Testing

```bash
pytest -v
ruff check src tests
```

See [PLAN.md](PLAN.md) for the full 5-phase engineering roadmap.
