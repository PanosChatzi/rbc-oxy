---
title: 'rbc-oxy: A Mechanistic Lung-to-Muscle $\mathrm{O_2}$ and $\mathrm{CO_2}$ Transport Package in Python'
tags:
  - Python
  - physiology
  - erythrocyte
  - hemoglobin
  - oxygen transport
  - exercise physiology
  - computational biology
authors:
  - name: Panagiotis N. Chatzinikolaou
    orcid: 0000-0002-8136-1638
    affiliation: 1
affiliations:
  - name: Department of Physical Education and Sport Science at Serres, Aristotle University of Thessaloniki, Greece
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

Erythrocytes regulate tissue oxygenation not as passive carriers of hemoglobin, but as dynamic biophysical and biochemical reactors linking pulmonary gas exchange to skeletal-muscle bioenergetics [@Chatzinikolaou2024]. `rbc-oxy` is an open-source, lightweight Python package for mechanistic modeling and simulation of lung-to-muscle oxygen ($\mathrm{O_2}$) and carbon dioxide ($\mathrm{CO_2}$) transport. Built strictly on `NumPy` [@Harris2020] and `SciPy` [@Virtanen2020], `rbc-oxy` provides vectorized, unit-explicit, finite-safe implementations of five hemoglobin--$\mathrm{O_2}$ dissociation curve (ODC) models, dyshemoglobin and fetal hemoglobin equilibria, whole-blood $\mathrm{CO_2}$ speciation with Haldane buffering, coupled Bohr--Haldane capillary transit ordinary differential equations (ODEs), alveolar gas exchange, Fick $\dot{V}\mathrm{O}_2$, and convective--diffusive Wagner $\dot{V}\mathrm{O}_{2\max}$ equilibrium. The package further ships 21 provenance-annotated physiological presets curated from peer-reviewed human studies, dual-backend plotting helpers (Matplotlib and Plotly), a strict MkDocs Material documentation site, and a six-tab interactive Streamlit explorer for research and teaching.

# Statement of Need

Quantitative analysis of blood gas transport and exercise limitation requires coupling equations spanning multiple physiological scales: atmospheric and alveolar gas tensions, intracellular erythrocyte $\mathrm{pH}_{\mathrm{rbc}}$ and allosteric modulation of hemoglobin affinity ($P_{50}$), reversible versus non-functional dyshemoglobin capacity ($\mathrm{COHb}$, $\mathrm{MetHb}$), dynamic $\mathrm{O_2}$--$\mathrm{CO_2}$--$\mathrm{pH}$ exchange during sub-second capillary transit, and whole-body convective--diffusive $\dot{V}\mathrm{O}_{2\max}$ matching [@Wagner1996]. In practice, physiologists and computational modelers frequently re-implement isolated ODC formulas in ad-hoc spreadsheets or custom scripts that lack explicit unit contracts, omit numerical inversion, ignore $\mathrm{pH}_{\mathrm{rbc}}$ Gibbs--Donnan conversion, or neglect coupled Bohr--Haldane feedback. These fragmented implementations hamper reproducibility, obscure subtle modeling caveats (such as extrapolating adult 2,3-BPG polynomials to 2,3-BPG-depleted stored red blood cells), and create friction when integrating gas transport into broader metabolic simulations.

# State of the Field

Existing open-source tools address adjacent niches rather than modular, scriptable lung-to-muscle blood gas modeling in Python. Whole-body physiological engines such as BioGears and HumMod simulate organ-level hemodynamics via large compiled codebases that are poorly suited for lightweight Python parameter sweeps or unit-tested library composition. Conversely, browser calculators and clinical blood-gas utilities typically expose single empirical ODC equations without vectorization, inverse solvers, capillary ODEs, or Wagner convective--diffusive integration. `rbc-oxy` originated as the Python companion to the R package `rbcOxy` (`erythrocyte-oxygen-metabolism`) accompanying @Chatzinikolaou2024, preserving verified machine-precision parity (`rtol <= 1e-11`) with the core R formulations while expanding into a comprehensive, standalone Python ecosystem covering dyshemoglobins, classic clinical ODC models, full $\mathrm{CO_2}$/Haldane transport, coupled capillary transit, Wagner $\dot{V}\mathrm{O}_{2\max}$, and curated empirical presets.

# Software Design and Key Capabilities

`rbc-oxy` follows a modular `src/` package layout governed by three explicit architectural tradeoffs designed for long-term scientific maintainability:

- **Minimal numerical core vs. monolithic simulators:** Core modules depend strictly on `NumPy` and `SciPy`; plotting (`matplotlib`, `plotly`), web dashboard (`streamlit`), and documentation (`mkdocs-material`) libraries are isolated as optional extras and lazily imported so headless batch simulations and downstream packages remain lightweight.
- **Explicit unit contracts and immutability:** Every public mathematical function accepts Python scalars or `NumPy` array-like inputs, returns a scalar `float` or `float64` `ndarray` without mutating caller arrays, enforces `math.isfinite()` / `np.isfinite()` domain validation, and packages multi-field inputs and outputs into immutable frozen dataclasses (`PhysiologicalState`, `DashEquilibriumResult`, `DyshemoglobinResult`, `CO2TransportResult`, `CapillaryProfileResult`, `CoupledCapillaryResult`, `FickResult`, `WagnerResult`).
- **Reduced-order buffering and modular scope boundaries:** Coupled capillary dynamics solve a closed-buffer Van Slyke/Siggaard-Andersen plasma $\mathrm{pH}$ balance rather than a full cellular electroneutrality system, achieving fast, stable ODE integration while keeping lung-to-muscle gas transport decoupled from intracellular glycolytic/redox ODE networks.

The library is organized into six core modules:

1. **Constants and Curated Presets (`constants`, `presets`):** Defines `PhysiologicalState` (plasma $\mathrm{pH}$, $P_{\mathrm{CO_2}}$, temperature, intracellular 2,3-BPG, $[\mathrm{Hb}]$, hematocrit fraction, $f_{\mathrm{COHb}}$, $f_{\mathrm{MetHb}}$, $f_{\mathrm{HbF}}$) alongside 21 immutable `LiteraturePreset` records with DOI/PMID provenance, explicit tracking of fields retained at `STANDARD_STATE` defaults, and modeling caveats (including the stored-RBC 2,3-BPG depletion caveat).
2. **Hemoglobin--$\mathrm{O_2}$ Saturation (`saturation`):** Implements the Hill equation [@Hill1910], the Dash--Korman--Bassingthwaighte model [@Dash2004; @Dash2010; @Dash2016] with Siggaard-Andersen intracellular $\mathrm{pH}_{\mathrm{rbc}}$ conversion [@SiggaardAndersen1971], Severinghaus [@Severinghaus1979], Kelman [@Kelman1966], Adair [@Adair1925], and coupled $\mathrm{HbA}$/$\mathrm{HbF}$/$\mathrm{COHb}$/$\mathrm{MetHb}$ equilibria separating functional saturation ($S_{\mathrm{O_2}}$) from co-oximetry fractional oxyhemoglobin ($F_{\mathrm{O_2Hb}}$), all with analytical or bracketed Brent inverse solvers.
3. **Systemic $\mathrm{O_2}$ and $\mathrm{CO_2}$ Transport (`transport`):** Computes blood $\mathrm{O_2}$ content and delivery, whole-blood $\mathrm{CO_2}$ speciation (dissolved $\mathrm{CO_2}$, $\mathrm{HCO_3^-}$, carbamino-$\mathrm{HbCO_2}$), closed-buffer Van Slyke $\mathrm{pH}$ and Haldane shifts, altitude barometric pressure and alveolar $P_A\mathrm{O_2}$, Fick $\dot{V}\mathrm{O}_2$, and Wagner $\dot{V}\mathrm{O}_{2\max}$ [@Wagner1996] using either linear or exact Bohr-integrated mean capillary $P_{\mathrm{O_2}}$.
4. **Capillary Transit and Kinetics (`capillary`):** Implements @Richardson1993 capillary transit-time geometry, single-gas $\mathrm{O_2}$ offloading ODEs, and simultaneous two-variable $[P_{\mathrm{O_2}}(t), P_{\mathrm{CO_2}}(t)]$ coupled Bohr--Haldane transit integration via `scipy.integrate.solve_ivp`.
5. **Dual-Backend Plotting and Interactive Explorer (`plotting`, `app`):** Exposes unified plotting functions (`plot_odc`, `plot_odc_shift`, `plot_odc_panel`, `plot_capillary_profile`, `plot_coupled_capillary`, `plot_wagner_diagram`) supporting publication-grade Matplotlib SVG export (320 DPI) and interactive Plotly charts, powering a live six-tab Streamlit explorer.

Automated verification combines continuous integration (`ruff` and `pytest` across Python 3.10--3.14), R 4.4.2 golden-fixture parity tests (`rtol <= 1e-11`), and literature cross-validation benchmarks spanning post-$\dot{V}\mathrm{O}_{2\max}$ arterial $P_{50}$ [@Kjeld2026], fresh whole-blood Bohr slopes and stored-RBC left shifts [@Rogers2026], sex-stratified invasive leg $\mathrm{O_2}$ extraction [@Skattebo2025], single-cell offloading time-constant envelopes [@Rabcuka2025], and exercising muscle mitochondrial sink $P_{\mathrm{O_2}}$ bounds [@AlShammari2026].

# Research Impact

`rbc-oxy` supports mechanistic re-analysis of human exercise and oxidative-stress trials [@Chatzinikolaou2025], rapid hypothesis testing across hypoxic, acidotic, dyshemoglobinemic, and transfused-blood scenarios, and interactive graduate physiology instruction. By keeping core gas-transport physics decoupled from intracellular metabolic ODE networks, `rbc-oxy` serves as a reusable, well-tested transport layer for multiscale erythrocyte-to-skeletal-muscle modeling pipelines.

# AI Usage Disclosure

Generative AI coding and writing assistants (Google Antigravity / Gemini models) were used during development of `rbc-oxy` to assist with code scaffolding, unit-test generation, documentation formatting, and manuscript drafting. All physiological specifications, model selection, architectural tradeoffs, literature provenance curation, numerical verification against R `rbcOxy` golden fixtures (`rtol <= 1e-11`) and published empirical benchmarks, and final edits to source code and manuscript text were directed, reviewed, and validated by the human author, who assumes full responsibility for the software and paper.

# Acknowledgements

The author thanks collaborators in the erythrocyte metabolism and exercise physiology community whose experimental and theoretical studies motivated and benchmarked this package.

# References
