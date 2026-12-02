# `rbc-oxy` Development Plan & Antigravity Learning Roadmap

Companion Python package to the R package [`erythrocyte-oxygen-metabolism`](https://github.com/PanosChatzi/erythrocyte-oxygen-metabolism) and the review paper *"Erythrocyte metabolism"* (Chatzinikolaou et al., *Acta Physiologica*, 2024, 240(3), e14081).

- **GitHub Repo**: `PanosChatzi/rbc-oxy`
- **PyPI Package**: `rbc-oxy`
- **Python Import**: `import rbc_oxy`
- **Core Models**: Hill equation + Dash & Bassingthwaighte (2004, 2010)
- **Plotting Backends**: Matplotlib (publication figures) + Plotly (interactive web app)

---

## Overall Progress

| Phase | Name | Status |
| :--- | :--- | :--- |
| **Phase 1** | Foundation, Constants & Hill Model | Completed |
| **Phase 2** | Dash & Bassingthwaighte Model + Numerical Solvers | Completed |
| **Phase 3** | Blood Oxygen Transport Capacity & Capillary Transit | Completed |
| **Phase 4** | Dual-Backend Plotting Engine (Matplotlib + Plotly) | Completed |
| **Phase 5** | R-Parity Validation, Interactive Streamlit App & Packaging | Completed |

---

## Phase 1: Foundation, Constants & Hill Model

**Goal**: Establish a modern Python package structure (`src/` layout), define standard physiological constants, implement the vectorized Hill dissociation model, and verify with automated tests.

- [x] **1.1** Inspect local Python environment (`Python 3.14`, `numpy`, `uv`, `git`).
- [x] **1.2** Create package metadata (`pyproject.toml`), `.gitignore`, and `README.md`.
- [x] **1.3** Implement `src/rbc_oxy/constants.py` (standard physiological constants & `PhysiologicalState` dataclass).
- [x] **1.4** Implement `src/rbc_oxy/saturation/hill.py` (`so2_hill`, `po2_hill`, `p50_hill`, `hill_coefficient`).
- [x] **1.5** Write unit tests (`tests/test_constants.py`, `tests/test_hill.py`) and verify editable installation + test pass (11/11 passing).

---

## Phase 2: Dash & Bassingthwaighte Model + Numerical Solvers

**Goal**: Implement the full multi-variable Dash, Korman & Bassingthwaighte (2016) hemoglobin-oxygen dissociation model accounting for $\text{pH}$, $P_{\text{CO}_2}$, temperature, and $2,3\text{-BPG}$ with 1-to-1 parity to R `rbcOxy`, plus fast SciPy numerical inversion.

- [x] **2.1** Implement plasma-to-erythrocyte $\text{pH}_{\text{rbc}}$ conversion (Siggaard-Andersen 1971) and apparent $P_{50}$ shift equations (`src/rbc_oxy/saturation/dash.py`).
- [x] **2.2** Implement `so2_dash()` and `dash_oxygen_equilibrium()` supporting vectorized inputs and `PhysiologicalState` presets.
- [x] **2.3** Implement `p50_dash()` and `po2_dash()` via analytical/SciPy Brent root finding (`src/rbc_oxy/saturation/solvers.py`).
- [x] **2.4** Generate R 4.4.2 golden fixtures (`scripts/generate_r_fixtures.R` -> `tests/fixtures/*.csv`), cross-validate against `rbcOxy` + 120 real study observations (`tests/test_r_parity.py`), and create local skill `.agents/skills/validate-r-parity/SKILL.md`.

---

## Phase 3: Blood Oxygen Transport Capacity & Capillary Transit

**Goal**: Model total blood oxygen content, dissolved vs. bound oxygen, systemic delivery/extraction metrics, and microvascular capillary transit dynamics.

- [x] **3.1** Implement `src/rbc_oxy/transport/capacity.py`:
  - `dissolved_oxygen()`, `bound_oxygen()`, `blood_oxygen_content()` ($C_{\text{O}_2}$)
  - `blood_oxygen_content_dunn()` and `blood_oxygen_content_dash()` (1-to-1 R `rbcOxy` parity)
  - `arteriovenous_difference()` ($C_a\text{O}_2 - C_v\text{O}_2$), `oxygen_delivery()` ($\dot{D}\text{O}_2$), and `oxygen_extraction_ratio()` ($\text{OER}$)
- [x] **3.2** Implement `src/rbc_oxy/capillary/transit_time.py` (`capillary_cross_sectional_area`, `capillary_transit_time`, `transit_time_from_volume_flow`).
- [x] **3.3** Implement `src/rbc_oxy/capillary/kinetics.py` (`simulate_capillary_offloading` & `CapillaryProfileResult` using `scipy.integrate.solve_ivp`).
- [x] **3.4** Write unit tests (`tests/test_transport.py`, `tests/test_capillary.py`) and extend R golden fixtures + parity tests (`tests/test_r_parity.py`).

---

## Phase 4: Dual-Backend Plotting Engine (Matplotlib + Plotly)

**Goal**: Provide a clean, unified plotting API producing journal-ready static figures (Matplotlib) and interactive web charts (Plotly).

- [x] **4.1** Design shared plot data preparation layer (`src/rbc_oxy/plotting/_common.py`).
- [x] **4.2** Implement Matplotlib backend (`src/rbc_oxy/plotting/mpl.py`) with publication styling, $P_{50}$ drop-lines, shift arrows, and vector export helpers.
- [x] **4.3** Implement Plotly backend (`src/rbc_oxy/plotting/plotly.py`) with interactive hover templates and condition overlays.
- [x] **4.4** Expose unified public functions (`plot_odc`, `plot_odc_shift`, `plot_capillary_profile`) with `backend="matplotlib" | "plotly"`.
- [x] **4.5** Add plotting smoke tests (`tests/test_plotting.py`, 57/57 passing) and example Jupyter notebook (`notebooks/quickstart.ipynb`).

---

## Phase 5: R-Parity Validation, Interactive App & Release

**Goal**: Verify numerical parity against the original R package (`rbcOxy`), launch a Streamlit interactive explorer, and prepare for GitHub/PyPI release.

- [x] **5.1** Cross-validate Python outputs against R `rbcOxy` golden fixtures (from `erythrocyte-oxygen-metabolism` + experimental datasets in `erythrocyte_study_statistical_analyses`; verified at `rtol <= 1e-11`).
- [x] **5.2** Build Streamlit interactive explorer (`src/rbc_oxy/app/streamlit_app.py`) mirroring the R Shiny app with Plotly charts and 320 DPI Matplotlib SVG download.
- [x] **5.3** Set up GitHub Actions CI workflow (`.github/workflows/ci.yml`: `pytest` + `ruff` + `uv build`), polish `README.md`, and verify clean `uv build` wheel & sdist.
- [x] **5.4** Initialize local git repository, tag `v0.1.0`, and cross-link with `PanosChatzi/erythrocyte-oxygen-metabolism`.
- [x] **5.5** Configure PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`) and prepare `v0.1.1` release.

---

## Future Roadmap (`v0.2` & Ecosystem Architecture)

Ideas saved for future planning sessions:

- **`rbc-oxy v0.2` (Blood-Gas & Microvascular Transport)**:
  - Classic/clinical ODC models: Severinghaus (1979), Kelman (1966), and Adair (1925) 4-step binding.
  - Full $\text{CO}_2$ transport & Haldane effect (Dash & Bassingthwaighte 2010/2016) coupled with $\text{O}_2$ saturation.
  - Dyshemoglobins & variants ($\text{COHb}$, $\text{MetHb}$, $\text{HbF}$).
  - Coupled Bohr–Haldane capillary offloading + 2×2 publication panel figure helper (`odc_panel.svg`).
- **Separate Repository (Erythrocyte Glycolysis & Coupled Muscle Bioenergetics)**:
  - Keep metabolic ODE networks (RBC glycolysis / Rapoport–Luebering shunt / pentose phosphate pathway + skeletal muscle PCr–CK, glycolysis, and oxidative phosphorylation) in a dedicated repository that imports `rbc-oxy` via `pip install rbc-oxy` to couple dynamic intracellular 2,3-BPG and $\text{pH}_{\text{rbc}}$ to capillary $\text{O}_2$ offloading.

---

## Parallel Track: Antigravity Mastery Roadmap

| Level | Topic | Status |
| :--- | :--- | :--- |
| **Level 1** | Core workflow: Model selection, slash commands, `@` mentions, and local vs. global rules (`AGENTS.md` created) | Completed |
| **Level 2** | Authoring your first project skill (`.agents/skills/validate-r-parity/`) & using `/grill-me` | Completed |
| **Level 3** | Model selection & Orchestrator covered; Subagents (`research` demonstrated in Phase 4) & `/learn` | Completed |
| **Level 4** | Multi-agent workflows (`/teamwork`, `/boost`, `run_workflow`) & Hooks (`.agents/hooks.json` created) | Completed |
| **Level 5** | Packaging reusable Plugins (`sci-py-physiology`), Marketplace Science plugins & `/schedule` | Completed |

---

## Follow-Up Notes: Companion R Repositories

Items discovered during Python port & R parity validation to fix/review in the original R repositories:

1. **`PanosChatzi/erythrocyte_study_statistical_analyses`** (`quantitative_analysis/p50_analysis.R`, lines 34–71):
   - **Fix 1 (`dpg_s` vs. `dpg_rbc`)**: All 6 `model_p50()` calls pass participant 2,3-BPG values into `dpg_s = p50_data$bpg_...` instead of `dpg_rbc = p50_data$bpg_...`. Because `dpg_rbc` stays at the default `4.65e-3`, `(dpg_rbc - dpg_s)` flips sign, reversing the 2,3-BPG effect on $P_{50}$ (which flips the `exp_post - con_post` mean contrast from `-0.254` to `+0.509 mmHg`).
   - **Fix 2 (`is_blood_ph = FALSE` on plasma-scale pH)**: The same calls pass `pH_*` values (~7.43 at rest) with `is_blood_ph = FALSE`, skipping plasma-to-erythrocyte conversion (`rbc_ph()`) and comparing against intracellular reference `pH_s = 7.24`. Verify whether `pH_*` in `p50_data.csv` is extracellular blood/plasma pH; if so, switch to `is_blood_ph = TRUE` (otherwise resting $P_{50}$ shifts down by ~3.6–4.0 mmHg, from ~26.4 to ~22.4 mmHg).
2. **`PanosChatzi/erythrocyte-oxygen-metabolism`** (`man/compute_oxygen_dash.Rd` & `R/oxygen_transport.R`):
   - **Docstring unit mismatch**: `man/compute_oxygen_dash.Rd` `\value{}` states `M (mol/L)`, whereas `compute_oxygen_dash()` multiplies by `22.256 * 100` and actually returns `mL O2 / 100 mL blood` (`mL O2 / dL blood`).
   - **Unit scaling in `compute_oxygen_delivery()`**: `compute_oxygen_delivery(co, total.oxygen)` multiplies `co * total.oxygen` directly without a `× 10` dL/L factor when `co` is in `L/min` and `total.oxygen` is in `mL O2 / dL`.
