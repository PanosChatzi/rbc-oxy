# `rbc-oxy` Development Plan & Antigravity Learning Roadmap

> **Programme Context:** This file tracks package-level implementation milestones for `rbc-oxy`.
> For the overarching multi-repository research programme roadmap, see `../rbc-muscle-literature/ROADMAP.md` (private research hub).

Companion Python package to the R package [`erythrocyte-oxygen-metabolism`](https://github.com/PanosChatzi/erythrocyte-oxygen-metabolism) and the review paper *"Erythrocyte metabolism"* (Chatzinikolaou et al., *Acta Physiologica*, 2024, 240(3), e14081).

- **GitHub Repo**: `PanosChatzi/rbc-oxy`
- **PyPI Package**: `rbc-oxy`
- **Python Import**: `import rbc_oxy`
- **Core Models**: Hill + Dash & Bassingthwaighte (2004, 2010, 2016) + Severinghaus (1979) + Kelman (1966) + Adair (1925) + Wagner (1996) $\dot{V}\text{O}_{2\max}$
- **Plotting Backends**: Matplotlib (publication figures) + Plotly (interactive web app)

---

## Overall Progress

| Phase | Name | Status |
| :--- | :--- | :--- |
| **Phase 1** | Foundation, Constants & Hill Model (`v0.1`) | Completed |
| **Phase 2** | Dash & Bassingthwaighte Model + Numerical Solvers (`v0.1`) | Completed |
| **Phase 3** | Blood Oxygen Transport Capacity & Capillary Transit (`v0.1`) | Completed |
| **Phase 4** | Dual-Backend Plotting Engine (Matplotlib + Plotly) (`v0.1`) | Completed |
| **Phase 5** | R-Parity Validation, Interactive Streamlit App & Packaging (`v0.1.1`) | Completed |
| **Phase 6** | Dyshemoglobins & Hb Variants ($\text{COHb}$, $\text{MetHb}$, $\text{HbF}$) (`v0.2`) | Completed |
| **Phase 7** | Classic & Clinical ODC Models (Severinghaus, Kelman, Adair) (`v0.2`) | Completed |
| **Phase 8** | Full $\text{CO}_2$ Transport, Haldane Effect & Coupled Bohr–Haldane Capillary (`v0.2`) | Completed |
| **Phase 9** | Systemic $\text{O}_2$ Cascade: Alveolar $P_A\text{O}_2$, Fick $\dot{V}\text{O}_2$ & Wagner $\dot{V}\text{O}_{2\max}$ (`v0.2`) | Completed |
| **Phase 10** | Dual-Backend `v0.2` Plotting (2×2 Panel, Wagner Diagram, Coupled Capillary) & Streamlit Upgrade (`v0.2`) | Completed |
| **Phase 11** | Documentation, Verification, `v0.2.0` Release & PyPI Trusted Publishing (`v0.2`) | Completed |
| **Phase 12** | Literature Presets, Validation Tests, MkDocs Material & JOSS Draft (`v0.2.1`) | Completed |
| **Phase 13** | Microvascular Resistance, Gamma CTH & Coupled $\text{Hb}+\text{Mb}$ NIRS (`v0.3.0`–`v0.3.1`) | Completed |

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

## Milestone B: `rbc-oxy v0.2` — Mechanistic Blood-to-Muscle Transport

Full mechanistic expansion from alveolar gas ($P_A\text{O}_2$) → erythrocyte hemoglobin/$\text{CO}_2$/dyshemoglobin biophysics → coupled Bohr–Haldane capillary offloading → systemic Fick $\dot{V}\text{O}_2$ & Wagner convective–diffusive $\dot{V}\text{O}_{2\max}$.

### Phase 6: Dyshemoglobins & Hemoglobin Variants ($\text{COHb}$, $\text{MetHb}$, $\text{HbF}$)
- [x] **6.1** Extend `PhysiologicalState` in `src/rbc_oxy/constants.py` with backward-compatible defaults (`f_cohb=0.0`, `f_methb=0.0`, `f_hbf=0.0`, finite/sum-to-$\le 1$ validation) plus `functional_hb_g_dl` and `f_hba` properties.
- [x] **6.2** Implement `src/rbc_oxy/saturation/dyshemoglobin.py`:
  - Distinct co-oximetry semantics: `functional_so2` vs. `fractional_fo2hb` (`DyshemoglobinResult`).
  - Haldane–Douglas / Darling–Roughton leftward ODC shift for $\text{COHb}$ & $\text{MetHb}$.
  - Fetal hemoglobin ($\text{HbF}$) lower $P_{50}$ (~19 mmHg) & blunted 2,3-BPG sensitivity in HbA/HbF mixtures.
- [x] **6.3** Update `src/rbc_oxy/transport/capacity.py` so `bound_oxygen()` / `blood_oxygen_content()` respect `state.functional_hb_g_dl` when `state` is supplied (and tidy the stale R `compute_oxygen_delivery` docstring note).
- [x] **6.4** Write comprehensive unit tests (`tests/test_dyshemoglobin.py`) covering landmarks, co-oximetry identities, MetHb/COHb left-shift monotonicity, HbF BPG insensitivity, vectorization, and `NaN`/`inf`/bounds checks; run `pytest` + `ruff`.

### Phase 7: Classic & Clinical ODC Models (Severinghaus, Kelman, Adair)
- [x] **7.1** Implement `src/rbc_oxy/saturation/classic.py`:
  - `so2_severinghaus()` & `po2_severinghaus()` (Severinghaus 1979 equation + optional pH / temperature / base-excess virtual $P_{\text{O}_2}$ shift).
  - `so2_kelman()` & `po2_kelman()` (Kelman 1966 7-parameter rational polynomial + virtual $P_{\text{O}_2}$ pH/$P_{\text{CO}_2}$/$T$ adjustment).
  - `so2_adair()`, `po2_adair()`, & `p50_adair()` (Adair 1925 4-step sequential binding with published human adult standard constants $a_1..a_4$ + custom override).
- [x] **7.2** Export all classic ODC functions from `rbc_oxy.saturation` and top-level `rbc_oxy`.
- [x] **7.3** Write unit tests (`tests/test_classic_odc.py`) cross-validating against Severinghaus (1979) Table 1, Kelman (1966) landmarks, exact roundtrips, broadcasting, and invalid inputs; run `pytest` + `ruff`.

### Phase 8: Full $\text{CO}_2$ Transport, Haldane Effect & Coupled Bohr–Haldane Capillary Offloading
- [x] **8.1** Implement `src/rbc_oxy/transport/co2.py` (Dash & Bassingthwaighte 2010/2016):
  - `shbco2_dash()` (carbamino-Hb saturation coupled to $S_{\text{HbO}_2}$), `dissolved_co2_dash()`, `bicarbonate_dash()`, `carbamino_co2_dash()`, `blood_co2_content_dash()` (`CO2TransportResult`), and `haldane_shift()`.
- [x] **8.2** Implement `src/rbc_oxy/capillary/coupled.py`:
  - `simulate_coupled_capillary()` & `CoupledCapillaryResult` integrating coupled $P_{\text{O}_2}(t)$, $P_{\text{CO}_2}(t)$, and dynamic $\text{pH}(t)$ along capillary transit (in-transit Bohr + Haldane effects), keeping `simulate_capillary_offloading()` 100% backward-compatible.
- [x] **8.3** Write unit tests (`tests/test_co2_transport.py`, `tests/test_coupled_capillary.py`) covering arterial/venous $\text{CO}_2$ compartment proportions (~5–7% dissolved, ~85–90% $\text{HCO}_3^-$, ~5–10% carbamino), Haldane shift sign/magnitude, coupled Bohr enhancement of $\text{O}_2$ unloading, mass conservation, and edge cases; run `pytest` + `ruff`.

### Phase 9: Systemic $\text{O}_2$ Cascade — Alveolar $P_A\text{O}_2$, Fick $\dot{V}\text{O}_2$ & Wagner $\dot{V}\text{O}_{2\max}$
- [x] **9.1** Implement `src/rbc_oxy/transport/alveolar.py`:
  - `barometric_pressure_altitude()` (ISA/West altitude pressure), `alveolar_po2()` (Alveolar Gas Equation $P_A\text{O}_2$), and `arterial_po2_from_alveolar()` ($A\text{-}a$ gradient helper).
- [x] **9.2** Implement `src/rbc_oxy/transport/vo2.py`:
  - `vo2_fick()` and `fick_from_states()` (absolute `mL O2 / min` & relative `mL/kg/min`).
  - `wagner_vo2max()` & `WagnerResult` solving convective Fick delivery $\dot{V}\text{O}_2 = \dot{Q}(C_a\text{O}_2 - C_v\text{O}_2)$ against diffusive conductance $\dot{V}\text{O}_2 = D_M\text{O}_2(\bar{P}_{\text{cap}}\text{O}_2 - P_{\text{mito}}\text{O}_2)$ with both `method="linear"` (classic Wagner $k \cdot P_v\text{O}_2$) and `method="bohr"` (exact Bohr-integrated mean capillary $P_{\text{O}_2}$).
- [x] **9.3** Write unit tests (`tests/test_alveolar.py`, `tests/test_vo2_wagner.py`) validating sea-level/altitude $P_A\text{O}_2$, Fick conservation, Wagner $\dot{V}\text{O}_{2\max}$ directional sensitivities ($\uparrow \dot{Q}$, $\uparrow D_M\text{O}_2$, $\uparrow \text{Hb}$, hypoxia, MetHb, Bohr $P_{50}$ shift), and linear vs. Bohr consistency; run `pytest` + `ruff`.

### Phase 10: Dual-Backend `v0.2` Plotting & Streamlit Explorer Upgrade
- [x] **10.1** Extend `plot_odc()` to accept `model="severinghaus" | "kelman" | "adair"` in addition to `"dash"` and `"hill"`.
- [x] **10.2** Add dual-backend (Matplotlib + Plotly) helpers in `src/rbc_oxy/plotting/`:
  - `plot_odc_panel()` (2×2 publication panel with `A.`–`D.` tags, $P_{50}$ drop-lines, shift arrows, 320 DPI SVG export).
  - `plot_wagner_diagram()` (convective curve, diffusive line, intersection marker, and multi-condition overlays).
  - `plot_coupled_capillary()` ($P_{\text{O}_2}$, $P_{\text{CO}_2}$, $\text{pH}$, and $S_{\text{O}_2}$ along capillary transit).
- [x] **10.3** Upgrade `src/rbc_oxy/app/streamlit_app.py` with interactive tabs for Classic ODC & Dyshemoglobins, $\text{CO}_2$ / Haldane Effect & Coupled Capillary, and Wagner $\dot{V}\text{O}_{2\max}$ Explorer.
- [x] **10.4** Add smoke/unit tests (`tests/test_plotting.py`, `tests/test_streamlit_app.py`) and verify optional-dependency isolation; run `pytest` + `ruff`.

### Phase 11: Documentation, Verification & `v0.2.0` Release
- [x] **11.1** Update `README.md`, add `notebooks/v02_wagner_bohr_haldane.ipynb`, and update `CITATION.cff` (`0.2.0`).
- [x] **11.2** Run full test suite (`pytest -v`: 198/198 passing), linter (`ruff check src tests`), R-parity verification, notebook cell verification, and clean `uv build` (`rbc_oxy-0.2.0-py3-none-any.whl` + `rbc_oxy-0.2.0.tar.gz`).
- [x] **11.3** Bump version to `0.2.0` in `pyproject.toml`, `src/rbc_oxy/__init__.py`, and `CITATION.cff`; ready for user-approved `git commit` / `git tag v0.2.0` / `git push` & PyPI Trusted Publishing release.

### Phase 12: Literature Presets, Validation, MkDocs & JOSS Submission (`v0.2.1`)
- [x] **12.1** Promote 21 provenance-annotated `PhysiologicalState` presets (`src/rbc_oxy/presets.py`) with `LiteraturePreset` metadata, defaulted-field flags, and stored-RBC 2,3-BPG depletion caveats.
- [x] **12.2** Add automated literature cross-validation suite (`tests/test_literature_validation.py`) covering Kjeld (2026), Rogers (2026), Skattebo (2025), Rabcuka (2025), and Al-Shammari (2026).
- [x] **12.3** Upgrade Streamlit explorer (`src/rbc_oxy/app/streamlit_app.py`) with Literature Presets selector, defaulted-field/stored-RBC caveats, and "How to Cite" box.
- [x] **12.4** Set up MkDocs Material documentation (`mkdocs.yml`, `docs/`, `.github/workflows/docs.yml`) and verify `mkdocs build --strict`.
- [x] **12.5** Draft JOSS manuscript (`paper/paper.md`, `paper/paper.bib`) and bump metadata to `v0.2.1` (`pyproject.toml`, `__init__.py`, `CITATION.cff`), ready for user-approved commit, Zenodo DOI minting, and PyPI release.

---

### Phase 13: Microvascular Offloading Resistance, Gamma CTH & Coupled $\text{Hb}+\text{Mb}$ NIRS (`v0.3.0`)
- [x] **13.1** Implement series-partitioned RBC membrane $\text{O}_2$ permeability / `FlowScore` resistance and Stievano (2026) Hct-MTC scaling (`src/rbc_oxy/capillary/resistance.py`), and integrate cleanly into `simulate_capillary_offloading()` and `simulate_coupled_capillary()`.
- [x] **13.2** Implement Jespersen & Østergaard (2012) Gamma capillary transit-time heterogeneity (`src/rbc_oxy/capillary/cth.py`, `CTHResult`, `simulate_cth`) with single-trajectory dense ODE integration + Gauss–Legendre quantile quadrature.
- [x] **13.3** Implement coupled $\text{Hb}+\text{Mb}$ CW-NIRS forward model (`src/rbc_oxy/nirs/{myoglobin,forward,occlusion}.py`) covering flowing capillary/CTH mapping and zero-flow arterial occlusion (`occ5`).
- [x] **13.4** Add dual-backend (`matplotlib` + `plotly`) plotting helpers (`plot_cth_extraction`, `plot_nirs_occlusion`, `plot_nirs_decomposition`), 7th Streamlit Explorer tab, updated docs (`equations.md`, `api.md`, `README.md`), and `v0.3.0` metadata.
- [x] **13.5** Add comprehensive unit & benchmark test suites (`tests/test_resistance.py`, `tests/test_cth.py`, `tests/test_nirs.py`, plus plotting/Streamlit coverage) and verify `ruff`, `pytest`, `mkdocs build --strict`, and clean package build.
- [x] **13.6** Update JOSS manuscript (`paper/paper.md`, `paper/paper.bib`) for `v0.3.0`, generate reproducible 2x2 summary figure (`paper/make_figure.py` -> `paper/figure1.png`), add automated JOSS PDF workflow (`.github/workflows/joss-paper.yml`), add `notebooks/v03_resistance_cth_nirs.ipynb`, and exclude local `launch/` assets in `.gitignore`.
- [x] **13.7** (`v0.3.1` patch) Scale optically active oxy/deoxy Hb heme in `rbc_oxy.nirs` (`forward.py`, `occlusion.py`) by `state.functional_hb_g_dl` when dyshemoglobins (`f_methb`, `f_cohb`) are present (preserving identical outputs at zero dyshemoglobin), add dyshemoglobin optical scaling tests in `tests/test_nirs.py`, sync dynamic `CITATION_BIBTEX` version in `streamlit_app.py`, and bump metadata to `v0.3.1`.

---

## Future Ecosystem Architecture (`v0.3+` & Separate Metabolic Repo)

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

## Follow-Up Notes: Companion R Repositories (Milestone A — Completed)

All items discovered during Python port & R parity validation have been resolved and pushed in both companion R repositories, and `rbc-oxy` golden fixtures + parity tests have been re-synced:

1. **`PanosChatzi/erythrocyte_study_statistical_analyses`** (`quantitative_analysis/p50_analysis.R`, commit `721915d`):
   - [x] **Fix 1 (`dpg_s` vs. `dpg_rbc`)**: Updated all 6 `model_p50()` calls from `dpg_s =` to `dpg_rbc =` (fixing the July 2025 refactor regression in `432684e`; confirmed saved `p50_statistics.RData` and the published *Sports Medicine* manuscript already used the correct values).
   - [x] **Fix 2 (`is_blood_ph = TRUE`)**: Switched all 6 calls to `is_blood_ph = TRUE` (confirmed whole-blood/plasma pH measurement in Section 2.7 of the paper) and fixed `quantitative_results` save paths on lines 92 & 184.
2. **`PanosChatzi/erythrocyte-oxygen-metabolism`** (`man/compute_oxygen_dash.Rd`, `R/oxygen_transport.R`, `NAMESPACE`, commit `18a1b22`):
   - [x] **Docstring unit mismatch**: Updated `man/compute_oxygen_dash.Rd` `\value{}` from `M (mol/L)` to `mL O2 / 100 mL blood` (`mL O2 / dL blood`), and fixed the `g/L` comment on `compute_oxygen_capacity_2()`.
   - [x] **Unit scaling & export in `compute_oxygen_delivery()`**: Added the `× 10` dL/L conversion factor (`mL O2 / min`), exported in `NAMESPACE`, added `man/compute_oxygen_delivery.Rd` + `testthat` tests, regenerated `tests/fixtures/r_golden_transport.csv`, and verified exact 1-to-1 parity in `tests/test_r_parity.py`.
