---
name: validate-r-parity
description: >-
  Use this skill when the user asks to cross-validate rbc-oxy Python outputs
  against the companion R package (erythrocyte-oxygen-metabolism / rbcOxy) or
  experimental crossover study datasets, or when regenerating R golden test
  fixtures after adding new physiological models.
---

# Validate Python vs. R (`rbcOxy`) Parity

This skill regenerates golden CSV reference fixtures directly from the local R
reference repository using `Rscript` and verifies that `rbc_oxy` matches the R
outputs to tight numerical tolerances.

## Prerequisites

1. Local R reference repositories cloned under `.references/` (gitignored):
   - `.references/erythrocyte-oxygen-metabolism`
   - `.references/erythrocyte_study_statistical_analyses`
2. Local R installation (e.g. `C:\Program Files\R\R-4.4.2\bin\Rscript.exe` or `Rscript` on `PATH`).
3. Project virtual environment `.venv` with `pytest` installed.

## Steps

1. **Regenerate golden CSV fixtures from R**:
   Run the generator script [generate_r_fixtures.R](../../../scripts/generate_r_fixtures.R) using `Rscript`:
   ```powershell
   & "C:\Program Files\R\R-4.4.2\bin\Rscript.exe" scripts/generate_r_fixtures.R
   ```
   (If adding a new model in Phases 3+, extend `scripts/generate_r_fixtures.R` first so it writes a new `tests/fixtures/r_golden_<module>.csv`.)

2. **Run Python parity tests**:
   ```powershell
   .\.venv\Scripts\pytest.exe tests/test_r_parity.py -v
   ```

3. **Run the full test suite & linter**:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   .\.venv\Scripts\ruff.exe check src tests
   ```

## Validation Criteria

- All fixture CSVs in `tests/fixtures/` exist and are non-empty.
- Every parity assertion passes within documented tolerances (`rtol=1e-12` / `1e-11` for unrounded floating-point formulas, exact 3-decimal match where R calls `round(x, 3)`).
- Never commit `.references/` to Git; DO commit `scripts/generate_r_fixtures.R` and `tests/fixtures/*.csv` so CI can verify R parity without needing R installed.
