---
title: 'rbc-oxy: A Multiscale Mechanistic Package for Erythrocyte $\mathrm{O_2}$--$\mathrm{CO_2}$ Transport, Microvascular Kinetics, and Muscle NIRS in Python'
tags:
  - Python
  - physiology
  - erythrocyte
  - hemoglobin
  - oxygen transport
  - near-infrared spectroscopy
  - exercise physiology
  - computational biology
authors:
  - name: Panagiotis N. Chatzinikolaou
    orcid: 0000-0002-8136-1638
    affiliation: 1
affiliations:
  - name: Department of Physical Education and Sport Science at Serres, Aristotle University of Thessaloniki, Greece
    index: 1
date: 15 December 2026
bibliography: paper.bib
---

# Summary

Erythrocytes regulate tissue oxygenation not as passive hemoglobin bags, but as dynamic biophysical and biochemical reactors linking pulmonary gas exchange to skeletal-muscle bioenergetics [@Chatzinikolaou2024]. `rbc-oxy` is an open-source, lightweight Python package for mechanistic modeling across three coupled biological levels: (1) **hemoglobin and blood equilibria** (five oxygen dissociation curve [ODC] models, dyshemoglobins, fetal hemoglobin, and $\mathrm{CO_2}$/Haldane buffering), (2) **microvascular capillary kinetics and muscle near-infrared spectroscopy (NIRS)** (coupled Bohr--Haldane transit ordinary differential equations [ODEs], red blood cell [RBC] membrane permeability and `FlowScore` offloading resistance, hematocrit-dependent mass transfer, Gamma capillary transit-time heterogeneity [CTH], and coupled hemoglobin--myoglobin [Hb+Mb] NIRS forward and zero-flow arterial occlusion models), and (3) **systemic $\dot{V}\mathrm{O}_{2\max}$ integration** (altitude alveolar gas exchange, Fick $\dot{V}\mathrm{O}_2$, and Bohr-integrated Wagner convective--diffusive equilibrium). Built strictly on `NumPy` [@Harris2020] and `SciPy` [@Virtanen2020], `rbc-oxy` pairs vectorized, unit-explicit physics with 21 literature presets, dual-backend Matplotlib/Plotly visualization, MkDocs Material documentation, and a guided three-level Streamlit explorer.

# Statement of Need

Quantitative analysis of exercise limitation and microvascular dysfunction requires coupling equations spanning molecular affinity to whole-body performance: alveolar gas tensions, intracellular erythrocyte $\mathrm{pH}_{\mathrm{rbc}}$ and allosteric $P_{50}$ shifts, dyshemoglobin capacity ($\mathrm{COHb}$, $\mathrm{MetHb}$), dynamic $\mathrm{O_2}$--$\mathrm{CO_2}$--$\mathrm{pH}$ exchange during sub-second capillary transit, intracapillary offloading bottlenecks, microvascular flow maldistribution [@Jespersen2012], optical Hb+Mb mixing in muscle NIRS [@Barstow2019], and convective--diffusive $\dot{V}\mathrm{O}_{2\max}$ matching [@Wagner1996]. In practice, physiologists often re-implement isolated ODC formulas in ad-hoc spreadsheets lacking unit contracts, inverse solvers, $\mathrm{pH}_{\mathrm{rbc}}$ Gibbs--Donnan conversion, or coupled microvascular kinetics. Moreover, recent human crossover data show that equilibrium right-shifts in $P_{50}$ can coexist with *blunted* skeletal-muscle NIRS deoxygenation during exercise and arterial occlusion [@Chatzinikolaou2025], motivating open software that moves beyond equilibrium $P_{50}$ to test membrane permeability, single-cell unloading kinetics, CTH shunting, and Hb+Mb optical contributions in one reproducible pipeline.

# State of the Field

Existing open-source tools target adjacent niches rather than modular, scriptable multiscale blood-gas modeling in Python. Whole-body physiological engines such as BioGears and HumMod simulate organ-level hemodynamics via large compiled codebases poorly suited for lightweight Python parameter sweeps, NIRS forward modeling, or unit-tested library composition. Conversely, clinical blood-gas utilities typically expose single empirical ODC formulas without vectorization, inverse solvers, capillary ODEs, CTH quadrature, or Wagner integration. `rbc-oxy` originated as the Python companion to the R package `rbcOxy` (`erythrocyte-oxygen-metabolism`) accompanying @Chatzinikolaou2024, preserving verified machine-precision parity (`rtol <= 1e-11`) with the core R formulations while expanding into a standalone Python ecosystem spanning blood equilibria, microvascular resistance and CTH, coupled Hb+Mb NIRS, and systemic $\dot{V}\mathrm{O}_{2\max}$.

# Software Design and Key Capabilities

`rbc-oxy` follows a modular `src/` layout governed by three architectural principles:

- **Minimal numerical core:** Core modules depend strictly on `NumPy` and `SciPy`; plotting (`matplotlib`, `plotly`), dashboard (`streamlit`), and documentation (`mkdocs-material`) libraries are optional extras loaded lazily so headless batch workflows stay lightweight.
- **Explicit units, finite-safe validation, and immutability:** Public mathematical functions accept Python scalars or `NumPy` array-like inputs, return scalar `float` or `float64` `ndarray` values without mutating caller arrays, validate domains with `isfinite()` checks, and package multi-field parameters and results in frozen dataclasses (`PhysiologicalState`, `OffloadingResistanceParams`, `CoupledCapillaryResult`, `CTHResult`, `NIRSForwardResult`, `ArterialOcclusionNIRSResult`, `WagnerResult`).
- **Modular scope boundaries:** Coupled capillary dynamics use a closed-buffer Van Slyke/Siggaard-Andersen plasma $\mathrm{pH}$ balance for fast, stiff-safe integration while keeping lung-to-muscle gas transport decoupled from intracellular glycolytic/redox ODE networks.

The package comprises seven core subpackages:

1. **Constants & Presets (`constants`, `presets`):** Defines `PhysiologicalState` and 21 provenance-annotated `LiteraturePreset` records with DOI/PMID links, explicit default-tracking, and caveats (e.g., stored-RBC 2,3-BPG depletion).
2. **Hemoglobin--$\mathrm{O_2}$ Saturation (`saturation`):** Implements Hill [@Hill1910], Dash--Korman--Bassingthwaighte [@Dash2004; @Dash2010; @Dash2016] with Siggaard-Andersen $\mathrm{pH}_{\mathrm{rbc}}$ conversion [@SiggaardAndersen1971], Severinghaus [@Severinghaus1979], Kelman [@Kelman1966], Adair [@Adair1925], and coupled $\mathrm{HbA}$/$\mathrm{HbF}$/$\mathrm{COHb}$/$\mathrm{MetHb}$ equilibria distinguishing functional $S_{\mathrm{O_2}}$ from co-oximetry $F_{\mathrm{O_2Hb}}$, all with analytical or Brent inverse solvers.
3. **Capillary Kinetics, Resistance & CTH (`capillary`):** Combines @Richardson1993 transit geometry, single-gas and coupled $[P_{\mathrm{O_2}}(t), P_{\mathrm{CO_2}}(t)]$ Bohr--Haldane ODEs, series-partitioned RBC offloading resistance incorporating membrane $\mathrm{O_2}$ permeability [@Occhipinti2025], single-cell `FlowScore`/$\tau_{\mathrm{offload}}$ kinetics [@Rabcuka2025], and hematocrit-dependent mass transfer [@Stievano2026], plus Gauss--Legendre Gamma CTH quadrature [@Jespersen2012].
4. **Coupled Hb+Mb Muscle NIRS (`nirs`):** Couples microvascular Hb (arterial/capillary/venous weights) with fiber-type-resolved skeletal-muscle Mb [@AlShammari2026; @Barstow2019] to predict flowing tissue saturation index (`TSI%`), heme-equivalent chromophores, and closed-compartment zero-flow arterial occlusion dynamics that isolate RBC offloading resistance from convective CTH.
5. **Systemic $\mathrm{O_2}$/$\mathrm{CO_2}$ Transport (`transport`):** Computes blood $\mathrm{O_2}$ content, whole-blood $\mathrm{CO_2}$ speciation (dissolved, $\mathrm{HCO_3^-}$, carbamino), Haldane shifts, altitude alveolar $P_A\mathrm{O_2}$, Fick $\dot{V}\mathrm{O}_2$, and linear or exact Bohr-integrated Wagner $\dot{V}\mathrm{O}_{2\max}$ [@Wagner1996].
6. **Dual-Backend Plotting & Explorer (`plotting`, `app`):** Provides unified Matplotlib (320 DPI SVG/PNG) and interactive Plotly functions across all three levels (Figure 1), powering a three-level, seven-module Streamlit explorer.

![Multiscale oxygen transport cascade simulated with `rbc-oxy` v0.3.0 (reproducible via `paper/make_figure.py`). **A.** Equilibrium ODC comparing standard rest, exercise Bohr shift, and 20% $\mathrm{COHb}$ fractional $F\mathrm{O_2Hb}$. **B.** Capillary $\mathrm{O_2}$ extraction versus Gamma transit-time heterogeneity ($\mathrm{CV} = \mathrm{CTH}/\mathrm{MTT}$) for fresh RBCs, elevated single-cell `FlowScore` ($\tau_{\mathrm{offload}} = 1.66\;\mathrm{s}$), and channel-blocked membrane permeability ($P_{M,\mathrm{O_2}} = 0.014\;\mathrm{cm/s}$). **C.** Zero-flow arterial occlusion NIRS (`mixed_vl` fiber preset) separating composite `TSI%`, capillary Hb, intracellular Mb, and blunted Hb deoxygenation under elevated membrane resistance. **D.** Bohr-integrated Wagner $\dot{V}\mathrm{O}_{2\max}$ equilibrium linking microvascular diffusing conductance ($D_{\mathrm{O_2}}$), Bohr shifts, and 3,000 m altitude hypoxia.](figure1.png){ width=100% }

Automated CI (`ruff` and `pytest` across Python 3.10--3.14) verifies R 4.4.2 golden-fixture parity (`rtol <= 1e-11`) and literature benchmarks spanning post-$\dot{V}\mathrm{O}_{2\max}$ arterial $P_{50}$ [@Kjeld2026], fresh-blood Bohr slopes and stored-RBC shifts [@Rogers2026], invasive leg $\mathrm{O_2}$ extraction [@Skattebo2025], `FlowScore` offloading envelopes [@Rabcuka2025], and exercising muscle mitochondrial $P_{\mathrm{O_2}}$ bounds [@AlShammari2026].

# Research Impact

`rbc-oxy` enables mechanistic re-analysis of human exercise, oxidative-stress, and muscle NIRS studies [@Chatzinikolaou2025], rapid hypothesis testing across hypoxic, dyshemoglobinemic, transfused-blood, and microvascular-shunting scenarios, and interactive graduate physiology teaching. By separating gas-transport and optical forward physics from intracellular metabolic networks, `rbc-oxy` provides a reusable transport layer for multiscale erythrocyte-to-muscle modeling pipelines.

# AI Usage Disclosure

Generative AI coding and writing assistants (Google Antigravity / Gemini models) assisted with code scaffolding, unit-test generation, documentation formatting, and manuscript drafting. All physiological specifications, model selection, architectural tradeoffs, literature provenance curation, numerical verification against R `rbcOxy` golden fixtures and empirical benchmarks, and final edits to source code and manuscript text were directed, reviewed, and validated by the human author, who assumes full responsibility for the software and paper.

# Acknowledgements

The author thanks collaborators in the erythrocyte metabolism and exercise physiology community whose experimental and theoretical studies motivated and benchmarked this package.

# References
