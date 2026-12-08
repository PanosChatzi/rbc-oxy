# Contributing to `rbc-oxy`

Thank you for your interest in contributing to **`rbc-oxy`**! Contributions from exercise physiologists, hematologists, biomedical engineers, and scientific Python developers are warmly welcome.

## Ways to Contribute

- **Report bugs or numerical discrepancies:** Open a [Bug Report](https://github.com/PanosChatzi/rbc-oxy/issues/new?template=bug_report.md) with a minimal reproducible example, expected vs. actual values (with units), and your Python/`rbc-oxy` versions.
- **Request models or literature presets:** Open a [Feature Request](https://github.com/PanosChatzi/rbc-oxy/issues/new?template=feature_request.md) including peer-reviewed references (DOI/PMID) and explicit physical units.
- **Ask questions or seek support:** Use [GitHub Issues](https://github.com/PanosChatzi/rbc-oxy/issues) for usage questions, physiological assumptions, or integration with other modeling tools.
- **Submit pull requests:** Fork the repository, create a focused feature branch, and open a PR against `main`.

## Local Development Setup

```bash
git clone https://github.com/PanosChatzi/rbc-oxy.git
cd rbc-oxy

# Create a virtual environment and install all optional extras (plot, app, dev, docs)
uv venv
uv pip install -e ".[all]"
```

*(Standard `python -m venv .venv && pip install -e ".[all]"` works equally well.)*

## Scientific & Engineering Standards

Every pull request must adhere to the package's numerical and scientific contracts:

1. **Minimal core runtime dependencies:** Keep core math in `src/rbc_oxy/` strictly dependent on `numpy` and `scipy`. Optional libraries (`matplotlib`, `plotly`, `streamlit`) must remain isolated and lazily imported.
2. **Explicit physical units:** Document units (`mmHg`, `mM`, `°C`, `g/dL`, `mL O2 / dL`, `s`) in every NumPy-style docstring (`Parameters`, `Returns`, `Attributes`).
3. **Finite-safe validation:** Validate all physiological and numerical bounds using `math.isfinite()` / `np.isfinite()` and raise descriptive `ValueError` exceptions on out-of-bounds, `NaN`, or `±inf` inputs.
4. **Vectorization & immutability:** Accept either Python scalars (`int`/`float`) or NumPy `ArrayLike` inputs, returning a Python `float` for scalar inputs and a `float64` `np.ndarray` otherwise. Never mutate caller-supplied arrays in place, and prefer `@dataclass(frozen=True)` for parameter and result bundles.
5. **Dual-backend plotting:** Any new visualization helper in `rbc_oxy.plotting` must support both `backend="matplotlib"` (returning `(fig, ax)`) and `backend="plotly"` (returning `fig`).
6. **Provenance & zero fabrication:** All literature presets and validation benchmarks must cite verified peer-reviewed DOIs/PMIDs and explicitly flag any fields left at `STANDARD_STATE` defaults.

## Testing, Linting & Documentation Checks

Before opening a pull request, confirm all checks pass locally:

```bash
# Linter
ruff check src tests

# Full test suite (unit, R-parity, literature validation, plotting, Streamlit)
pytest -v

# Strict documentation build
mkdocs build --strict
```

## Code of Conduct

All contributors and maintainers are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).
