# API Reference

All public functions, constants, and frozen dataclasses are re-exported at the top level of `rbc_oxy` and organized into six thematic subpackages/modules.

## Constants & Physiological State

::: rbc_oxy.constants
    options:
      members:
        - PhysiologicalState
        - STANDARD_STATE

## Curated Literature Presets

::: rbc_oxy.presets
    options:
      members:
        - LiteraturePreset
        - STORED_RBC_BPG_CAVEAT
        - list_presets
        - get_preset
        - get_preset_info

## Hemoglobin–Oxygen Dissociation (`rbc_oxy.saturation`)

### Hill Model
::: rbc_oxy.saturation.hill
    options:
      members:
        - so2_hill
        - po2_hill
        - p50_hill
        - hill_coefficient

### Dash, Korman & Bassingthwaighte (2016)
::: rbc_oxy.saturation.dash
    options:
      members:
        - DashEquilibriumResult
        - rbc_ph
        - hill_n_dash
        - p50_dash
        - so2_dash
        - dash_oxygen_equilibrium

::: rbc_oxy.saturation.solvers
    options:
      members:
        - po2_dash

### Classic Clinical ODC Models
::: rbc_oxy.saturation.classic
    options:
      members:
        - so2_severinghaus
        - po2_severinghaus
        - p50_severinghaus
        - so2_kelman
        - po2_kelman
        - p50_kelman
        - so2_adair
        - po2_adair
        - p50_adair

### Dyshemoglobins & Fetal Hemoglobin
::: rbc_oxy.saturation.dyshemoglobin
    options:
      members:
        - DyshemoglobinResult
        - p50_hbf
        - so2_hbf
        - dyshemoglobin_equilibrium
        - functional_so2
        - fractional_fo2hb
        - p50_dyshemoglobin
        - po2_dyshemoglobin

## Systemic Gas Transport (`rbc_oxy.transport`)

### Blood $\text{O}_2$ Capacity & Delivery
::: rbc_oxy.transport.capacity
    options:
      members:
        - dissolved_oxygen
        - bound_oxygen
        - blood_oxygen_content
        - blood_oxygen_content_dunn
        - blood_oxygen_content_dash
        - arteriovenous_difference
        - oxygen_delivery
        - oxygen_extraction_ratio

### Whole-Blood $\text{CO}_2$ & Haldane Buffering
::: rbc_oxy.transport.co2
    options:
      members:
        - CO2TransportResult
        - shbco2_dash
        - dissolved_co2_dash
        - bicarbonate_dash
        - carbamino_co2_dash
        - blood_co2_content_dash
        - solve_blood_ph
        - haldane_shift

### Alveolar Gas Exchange
::: rbc_oxy.transport.alveolar
    options:
      members:
        - barometric_pressure_altitude
        - water_vapor_pressure
        - alveolar_po2
        - arterial_po2_from_alveolar

### Fick $\dot{V}\text{O}_2$ & Wagner $\dot{V}\text{O}_{2\max}$
::: rbc_oxy.transport.vo2
    options:
      members:
        - FickResult
        - WagnerResult
        - vo2_fick
        - fick_from_states
        - wagner_vo2max

## Capillary Transit & Coupled Offloading (`rbc_oxy.capillary`)

::: rbc_oxy.capillary.transit_time
    options:
      members:
        - capillary_cross_sectional_area
        - capillary_transit_time
        - transit_time_from_volume_flow

::: rbc_oxy.capillary.kinetics
    options:
      members:
        - CapillaryProfileResult
        - simulate_capillary_offloading

::: rbc_oxy.capillary.coupled
    options:
      members:
        - CoupledCapillaryResult
        - simulate_coupled_capillary

::: rbc_oxy.capillary.resistance
    options:
      members:
        - OffloadingResistanceParams
        - membrane_offloading_resistance
        - flowscore_offloading_resistance
        - capillary_mtc_hct
        - hct_mtc_scaling_factor
        - effective_diffusing_conductance

::: rbc_oxy.capillary.cth
    options:
      members:
        - CTHResult
        - gamma_transit_time_pdf
        - simulate_cth

## Coupled Hb + Mb NIRS Forward Models (`rbc_oxy.nirs`)

::: rbc_oxy.nirs.myoglobin
    options:
      members:
        - FiberTypePreset
        - FIBER_TYPE_PRESETS
        - so2_myoglobin
        - po2_myoglobin
        - myoglobin_oxygen_content

::: rbc_oxy.nirs.forward
    options:
      members:
        - NIRSOpticalConfig
        - NIRSForwardResult
        - predict_nirs_from_saturations
        - predict_nirs_from_capillary

::: rbc_oxy.nirs.occlusion
    options:
      members:
        - ArterialOcclusionNIRSResult
        - simulate_arterial_occlusion_nirs

## Dual-Backend Plotting (`rbc_oxy.plotting`)

::: rbc_oxy.plotting
    options:
      members:
        - plot_odc
        - plot_odc_shift
        - plot_odc_panel
        - plot_capillary_profile
        - plot_coupled_capillary
        - plot_wagner_diagram
        - plot_cth_extraction
        - plot_nirs_occlusion
        - plot_nirs_decomposition
        - save_publication_figure
