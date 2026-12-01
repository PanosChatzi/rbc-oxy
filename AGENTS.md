# AGENTS.md — `rbc-oxy` Workspace Rules

Project-specific guidelines for developing the `rbc-oxy` Python package (companion to `PanosChatzi/erythrocyte-oxygen-metabolism` and Chatzinikolaou et al., *Acta Physiologica*, 2024).

## 1. Project & Packaging Conventions
- **Package / Repo**: `rbc-oxy` | **Import name**: `rbc_oxy` (`src/` layout).
- **Python compatibility**: Support Python `>= 3.9` with `from __future__ import annotations` and complete type hints.
- **Core math scope (v0.1)**: Stick to **Hill** and **Dash & Bassingthwaighte (2004, 2010)** models unless explicitly expanded.
- **Living Roadmap**: Whenever a step or phase is completed, update [PLAN.md](PLAN.md) checkboxes and phase status table in the same turn.

## 2. Physiological Units & Scientific Standards
Always document units explicitly in docstrings and use these defaults consistently across modules:
- **Gas partial pressures (`po2`, `pco2`, `p50`)**: `mmHg`
- **Oxygen saturation (`so2`)**: Fractional `[0, 1]` by default; support optional `as_percent` / `is_percent` keyword-only flags (`0–100%`).
- **Temperature (`temp_c`)**: Degrees Celsius (`°C`, default `37.0`)
- **2,3-BPG (`bpg_mm`)**: Intracellular concentration in `mM` (default `4.65` per Dash & Bassingthwaighte)
- **Hemoglobin (`hb_g_dl`)**: `g/dL` (default `15.0`); **Hematocrit (`hct`)**: fraction `(0, 1)` (default `0.45`)
- **Blood oxygen content**: `mL O2 / dL blood` (Hüfner's constant `1.34`, Bunsen solubility `0.0031`)
- **Input validation**: Always validate physiological bounds (e.g., `po2 >= 0`, `p50 > 0`, `n > 0`) and raise descriptive `ValueError` exceptions.

## 3. Numerical & API Design Rules
- **Vectorization**: All mathematical functions must accept either a Python scalar (`int`/`float`) or any NumPy `ArrayLike` (`list`, `np.ndarray`). Return a Python `float` when all inputs are scalar, and a `float64` `np.ndarray` otherwise.
- **Immutability**: Prefer frozen dataclasses (e.g., `PhysiologicalState`) for parameter bundles; never mutate caller-supplied arrays in place.
- **Dual Plotting Backends**: Plotting functions in `rbc_oxy.plotting` must accept `backend="matplotlib"` (publication-ready figures returning `(fig, ax)`) and `backend="plotly"` (interactive web/Streamlit figures returning `fig`). Keep plotting dependencies optional so core math imports without them.

## 4. Testing & Verification
- Every new mathematical function or model requires unit tests covering:
  1. Standard physiological reference landmarks (e.g., $P_{50} \Rightarrow S_{\text{O}_2} = 0.5$, arterial/venous values).
  2. Scalar, vectorized, and broadcasting behavior.
  3. Exact inverse/roundtrip consistency where applicable.
  4. Invalid input `ValueError` checks.
  5. Cross-validation tolerances against published tables or R `rbcOxy` golden fixtures (`rtol`/`atol` explicitly documented).
- Run tests and linter in the project virtual environment before reporting completion:
  ```powershell
  .\.venv\Scripts\pytest.exe -v
  .\.venv\Scripts\ruff.exe check src tests
  ```
