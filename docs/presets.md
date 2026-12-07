# Curated Literature Presets

`rbc_oxy.presets` ships **21 ready-to-use `PhysiologicalState` presets** distilled from peer-reviewed erythrocyte and exercise-physiology studies (2025–2026). Every preset carries immutable `LiteraturePreset` provenance metadata (`doi`, `pmid`, `citation`, `defaulted_fields`, `caveat`, `is_stored_rbc`, and `measured_p50_mmhg`).

All hematocrit values (`hct`) are converted to dimensionless fractions in `(0, 1)`. Any `PhysiologicalState` field not numerically reported in a source study is retained at `STANDARD_STATE` defaults and explicitly listed in `defaulted_fields`.

## Usage

```python
import rbc_oxy as rbc

# List all presets or filter by domain category
print(rbc.list_presets())
print(rbc.list_presets(category="Exercise Acid–Base & Lactate"))

# Retrieve a PhysiologicalState or full provenance metadata
state = rbc.get_preset("kjeld_bhd_art_post_vo2max_lac")
info = rbc.get_preset_info("kjeld_bhd_art_post_vo2max_lac")

print(info.citation, info.doi_url)
print("Defaulted fields:", info.defaulted_fields)
print(f"Predicted P50: {rbc.p50_dash(state=state):.2f} mmHg "
      f"(measured: {info.measured_p50_mmhg:.2f} mmHg)")
```

## Critical Modeling Caveats

!!! warning "Stored-RBC 2,3-BPG Depletion Caveat (Rabcuka et al., 2025 vs. Rogers et al., 2026)"
    During refrigerated blood-bank storage, intracellular 2,3-BPG depletes markedly, shifting the hemoglobin ODC far to the left (**Rogers et al., 2026**: `P50 = 13.8 mmHg` in AS-1 Day 42 sRBCc at pH 7.4, 37 °C vs. `24.0 mmHg` in fresh whole blood). Because molar `bpg_mm` was not tabulated in **Rabcuka et al. (2025)**, the stored-RBC presets retain `STANDARD_BPG_MM = 4.65 mM`.

    Passing undepleted `bpg_mm = 4.65 mM` into `p50_dash(state)` at Day 42 bag acidosis (`ph_plasma = 6.4`, `pco2 = 98.3–135.0 mmHg`) extrapolates Dash's cubic $\Delta\text{pH}$ polynomial to `70.6–81.4 mmHg`. **Do not interpret `p50_dash` on stored-RBC presets as true in-vivo affinity without accounting for 2,3-BPG loss.** All four stored-RBC presets set `is_stored_rbc=True` and attach `STORED_RBC_BPG_CAVEAT`.

!!! note "Other Study-Specific Modeling Caveats"
    - **Chatzinikolaou et al. (2025):** Post-exercise presets scale `bpg_mm` by curated relative changes (`+14%` control, `+22%` oxidative stress) and set measured `f_methb`, while `ph_plasma`, `pco2`, and `temp_c` remain at `STANDARD_STATE` defaults; therefore `p50_dash` yields `~27.3–27.6 mmHg` rather than the measured in-vivo post-exercise `P50` (`35.54–36.05 mmHg`).
    - **Kjeld et al. (2026):** `p50_dash` closely matches post-$\dot{V}\text{O}_{2\max}$ arterial `P50` (`28.49` vs. `28.5 ± 1.2 mmHg`), but Dash (2016) does not parameterize the small direct allosteric lactate shift (`+0.6 mmHg` at `6.1` vs. `1.0 mM` lactate at matched pH/$P_{\text{CO}_2}$).
    - **Staier et al. (2025):** `LPS + dexamethasone` increases `P50` to `29.2 mmHg` (`+8.55%`) and lowers Hill $n$ to `2.47` independently of 2,3-BPG, which `p50_dash` with `STANDARD_BPG_MM` does not capture.

## Preset Catalog

| Key | Study (DOI) | Non-Default Parameters | Measured $P_{50}$ | Caveat Flag |
| :--- | :--- | :--- | :---: | :---: |
| `chatzinikolaou_control_rest` | Chatzinikolaou et al., 2025 (`10.1007/s40279-025-02279-2`) | `f_methb=0.029` | 27.15 mmHg | Defaulted acid–base/T |
| `chatzinikolaou_control_post_ex` | Chatzinikolaou et al., 2025 (`10.1007/s40279-025-02279-2`) | `bpg_mm=5.301`, `f_methb=0.035` | 35.54 mmHg | Defaulted acid–base/T |
| `chatzinikolaou_oxstress_post_ex` | Chatzinikolaou et al., 2025 (`10.1007/s40279-025-02279-2`) | `bpg_mm=5.673`, `f_methb=0.035` | 36.05 mmHg | Defaulted acid–base/T |
| `kjeld_bhd_art_rest` | Kjeld et al., 2026 (`10.14814/phy2.70698`) | `ph_plasma=7.447`, `pco2=37.0`, `hb_g_dl=15.63` | 23.10 mmHg | — |
| `kjeld_bhd_art_post_ric_lac` | Kjeld et al., 2026 (`10.14814/phy2.70698`) | `ph_plasma=7.444`, `pco2=36.0`, `hb_g_dl=15.63` | 23.90 mmHg | Unmodeled lactate shift |
| `kjeld_bhd_art_post_vo2max_lac` | Kjeld et al., 2026 (`10.14814/phy2.70698`) | `ph_plasma=7.238`, `pco2=27.5`, `hb_g_dl=15.63` | 28.50 mmHg | — |
| `kjeld_bhd_ven_post_vo2max_lac` | Kjeld et al., 2026 (`10.14814/phy2.70698`) | `ph_plasma=7.179`, `pco2=56.9`, `hb_g_dl=15.63` | 31.46 mmHg | — |
| `kjeld_ctrl_art_post_vo2max` | Kjeld et al., 2026 (`10.14814/phy2.70698`) | `ph_plasma=7.224`, `pco2=28.4`, `hb_g_dl=14.66` | 30.00 mmHg | — |
| `forbes_normoxia_rest` | Forbes et al., 2025 (`10.1165/rcmb.2024-0178le`) | `ph_plasma=7.43` | — | — |
| `forbes_hypoxia_rest` | Forbes et al., 2025 (`10.1165/rcmb.2024-0178le`) | `ph_plasma=7.47` | — | — |
| `forbes_hypoxia_max_ex` | Forbes et al., 2025 (`10.1165/rcmb.2024-0178le`) | `ph_plasma=7.44` | — | Uncurated BPG change |
| `rabcuka_sagm_day2` | Rabcuka et al., 2025 (`10.1111/trf.18452`) | `ph_plasma=6.9`, `pco2=69.0`, `hct=0.636` | — | **Stored-RBC BPG** |
| `rabcuka_sagm_day42` | Rabcuka et al., 2025 (`10.1111/trf.18452`) | `ph_plasma=6.4`, `pco2=98.3` | — | **Stored-RBC BPG** |
| `rabcuka_solx_day42` | Rabcuka et al., 2025 (`10.1111/trf.18452`) | `ph_plasma=6.4`, `pco2=135.0` | — | **Stored-RBC BPG** |
| `rogers_srbcc_as1_day42` | Rogers et al., 2026 (`10.1016/j.brci.2026.100054`) | `ph_plasma=7.4`, `temp_c=37.0` | 13.80 mmHg | **Stored-RBC BPG** |
| `staier_control` | Staier et al., 2025 (`10.1007/s10753-025-02386-2`) | `ph_plasma=7.39`, `pco2=34.0`, `temp_c=37.0` | 26.90 mmHg | — |
| `staier_lps` | Staier et al., 2025 (`10.1007/s10753-025-02386-2`) | `ph_plasma=7.38`, `pco2=32.0`, `temp_c=37.0` | 26.90 mmHg | — |
| `staier_lps_dexamethasone` | Staier et al., 2025 (`10.1007/s10753-025-02386-2`) | `ph_plasma=7.40`, `pco2=31.0`, `temp_c=37.0` | 29.20 mmHg | BPG-independent shift |
| `yu_young_21_55y` | Yu et al., 2025 (`10.1111/acel.14482`) | `hb_g_dl=14.3`, `hct=0.428` | — | — |
| `yu_elderly_70_89y` | Yu et al., 2025 (`10.1111/acel.14482`) | `hb_g_dl=13.9`, `hct=0.419` | — | — |
| `yu_longevity_90_102y` | Yu et al., 2025 (`10.1111/acel.14482`) | `hb_g_dl=12.6`, `hct=0.382` | — | — |
