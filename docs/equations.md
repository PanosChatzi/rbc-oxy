# Physiological Equations & Units Guide

Every function and frozen dataclass in `rbc-oxy` enforces explicit physical units and finite-safe bounds (`math.isfinite` / `np.isfinite`).

## 1. Standard Units & Reference Constants

| Symbol / Argument | Physical Quantity | Unit | Default (`STANDARD_STATE`) | Valid Domain |
| :--- | :--- | :--- | :---: | :--- |
| `po2`, `p50`, `pco2` | Gas partial pressures | $\text{mmHg}$ | $P_{50}=26.8$, $P_{\text{CO}_2}=40.0$ | $\ge 0$ ($P_{50} > 0$) |
| `so2`, `shbco2` | Hemoglobin gas saturation | fraction $[0, 1]$ (or `%` with `as_percent=True`) | — | $[0, 1]$ |
| `ph_plasma` | Extracellular plasma $\text{pH}$ | dimensionless | `7.40` | $[6.0, 8.5]$ |
| `ph_rbc` | Intracellular erythrocyte $\text{pH}$ | dimensionless | `7.24` | derived via Donnan |
| `temp_c` | Blood temperature | $^\circ\text{C}$ | `37.0` | $(0, 60)$ |
| `bpg_mm` | Intracellular 2,3-BPG | $\text{mM}$ | `4.65` | $\ge 0$ |
| `hb_g_dl` | Total hemoglobin concentration | $\text{g/dL}$ | `15.0` | $\ge 0$ |
| `hct` | Blood hematocrit | fraction $(0, 1)$ | `0.45` | $(0, 1)$ |
| `f_cohb`, `f_methb`, `f_hbf` | Variant/dyshemoglobin fractions | fraction $[0, 1]$ | `0.0` | sum $\le 1.0$ |
| $C_{\text{O}_2}$, $C_{\text{CO}_2}$ | Whole-blood gas content | $\text{mL gas / dL blood}$ | — | $\ge 0$ |
| $\dot{Q}$ (`cardiac_output_l_min`) | Blood flow / cardiac output | $\text{L / min}$ | `20.0` (Wagner) | $\ge 0$ |
| $\dot{D}\text{O}_2$, $\dot{V}\text{O}_2$ | Delivery / uptake | $\text{mL O}_2\text{ / min}$ | — | $\ge 0$ |
| $D_{M\text{O}_2}$ (`dmo2_ml_min_mmhg`) | Muscle $\text{O}_2$ diffusing capacity | $\text{mL O}_2\text{ / min / mmHg}$ | `70.0` | $\ge 0$ |
| $t_{\text{transit}}$ (`transit_time_s`) | Capillary transit duration | $\text{s}$ | `0.75` | $> 0$ |

---

## 2. Hemoglobin–Oxygen Dissociation Models

### Hill Equation (`rbc_oxy.saturation.hill`)

$$
S_{\text{O}_2}(P_{\text{O}_2}) = \frac{P_{\text{O}_2}^{n}}{P_{\text{O}_2}^{n} + P_{50}^{n}},
\qquad
P_{\text{O}_2}(S_{\text{O}_2}) = P_{50} \left(\frac{S_{\text{O}_2}}{1 - S_{\text{O}_2}}\right)^{1/n}
$$

### Dash, Korman & Bassingthwaighte (2016) (`rbc_oxy.saturation.dash`)

Plasma $\text{pH}$ is converted to intracellular erythrocyte $\text{pH}_{\text{rbc}}$ using the Siggaard-Andersen (1971) Gibbs–Donnan relation:

$$
\text{pH}_{\text{rbc}} = 7.24 + 0.795 \cdot (\text{pH}_{\text{plasma}} - 7.40)
$$

Apparent $P_{50}$ incorporates independent allosteric shifts from $\Delta\text{pH}_{\text{rbc}}$, $\Delta P_{\text{CO}_2}$, $\Delta[\text{2,3-BPG}]$, and $\Delta T$, combined with the $P_{\text{O}_2}$-dependent Hill exponent:

$$
n(P_{\text{O}_2}) = \alpha - \beta \cdot 10^{-P_{\text{O}_2} / \gamma},
\qquad \alpha = 2.82,\; \beta = 1.20,\; \gamma = 29.25\;\text{mmHg}
$$

Inversion (`po2_dash`) uses bracketed SciPy Brent root-finding to machine precision.

### Classic Clinical Models (`rbc_oxy.saturation.classic`)

- **Severinghaus (1979):** rational polynomial in $P_{\text{O}_2}$ with virtual $P_{\text{O}_2}$ scaling for $\text{pH}$, temperature, and base excess.
- **Kelman (1966):** 7-parameter rational polynomial with virtual $P_{\text{O}_2}$ shift for $\text{pH}$, $P_{\text{CO}_2}$, and $T$.
- **Adair (1925) / Winslow (1977):** 4-step sequential oxygenation equation parameterized by $a_1, a_2, a_3, a_4$.

---

## 3. Dyshemoglobins & Fetal Hemoglobin (`rbc_oxy.saturation.dyshemoglobin`)

`PhysiologicalState` separates total hemoglobin (`hb_g_dl`) from reversible $\text{O}_2$-carrying hemoglobin:

$$
[\text{Hb}]_{\text{func}} = [\text{Hb}]_{\text{total}} \cdot (1 - f_{\text{COHb}} - f_{\text{MetHb}})
$$

Co-oximetry distinguishes **functional saturation** ($S_{\text{O}_2,\text{func}}$, percentage of functional binding sites oxygenated) from **fractional oxyhemoglobin** ($F_{\text{O}_2\text{Hb}} = S_{\text{O}_2,\text{func}} \cdot (1 - f_{\text{COHb}} - f_{\text{MetHb}})$). Both $\text{COHb}$ and $\text{MetHb}$ induce leftward shifts in the remaining functional sites (`COHB_SHIFT_COEFF = 1.95`, `METHB_SHIFT_COEFF = 0.95`), while $\text{HbF}$ has lower intrinsic $P_{50} = 19.0\;\text{mmHg}$ and $0.25\times$ 2,3-BPG sensitivity.

---

## 4. Blood $\text{O}_2$ & $\text{CO}_2$ Content, Haldane Effect & Capillary Kinetics

### Blood Oxygen Content (`rbc_oxy.transport.capacity`)

$$
C_{\text{O}_2} = \underbrace{H_{\text{Hüfner}} \cdot [\text{Hb}]_{\text{func}} \cdot S_{\text{O}_2}}_{\text{Bound O}_2} + \underbrace{\alpha_{\text{O}_2} \cdot P_{\text{O}_2}}_{\text{Dissolved O}_2}
\qquad (\text{mL O}_2\text{ / dL blood})
$$

with clinical default $H_{\text{Hüfner}} = 1.34\;\text{mL O}_2/\text{g Hb}$ (Dunn variant: $1.39$) and $\alpha_{\text{O}_2} = 0.0031\;\text{mL O}_2/(\text{dL}\cdot\text{mmHg})$.

### Whole-Blood $\text{CO}_2$ Speciation (`rbc_oxy.transport.co2`)

`blood_co2_content_dash` partitions total whole-blood $\text{CO}_2$ into dissolved $\text{CO}_2$, bicarbonate ($\text{HCO}_3^-$), and carbamino-hemoglobin ($\text{HbCO}_2$ coupled to $S_{\text{O}_2}$ via `shbco2_dash`). `solve_blood_ph` solves the closed-buffer Van Slyke / Siggaard-Andersen plasma $\text{pH}$ balance including oxylabile $\text{H}^+$ release/uptake (Haldane effect).

### Coupled Capillary Transit (`rbc_oxy.capillary.coupled`)

`simulate_coupled_capillary` integrates the 2-variable mass-balance ODE system for $[P_{\text{O}_2}(t), P_{\text{CO}_2}(t)]$ across capillary transit using the local $2 \times 2$ blood $\text{O}_2$/$\text{CO}_2$ capacitance Jacobian, dynamically updating plasma $\text{pH}(t)$ and apparent $P_{50}(t)$ in transit.

---

## 5. Systemic $\text{O}_2$ Cascade & Wagner $\dot{V}\text{O}_{2\max}$ (`rbc_oxy.transport`)

### Alveolar Gas Equation (`rbc_oxy.transport.alveolar`)

$$
P_A\text{O}_2 = F_I\text{O}_2 (P_B - P_{\text{H}_2\text{O}}) - P_a\text{CO}_2 \left(F_I\text{O}_2 + \frac{1 - F_I\text{O}_2}{R}\right)
$$

### Fick Principle & Wagner Equilibrium (`rbc_oxy.transport.vo2`)

$$
\dot{V}\text{O}_2 = \dot{Q} \cdot (C_a\text{O}_2 - C_v\text{O}_2(P_v\text{O}_2)) \cdot 10
= D_{M\text{O}_2} \cdot \left(\bar{P}_{\text{cap}}\text{O}_2(P_v\text{O}_2) - P_{\text{mito}}\text{O}_2\right)
$$

- `method="linear"` uses Wagner's classical approximation $\bar{P}_{\text{cap}}\text{O}_2 = k_{\text{cap}} P_v\text{O}_2$ ($k_{\text{cap}} = 2$).
- `method="bohr"` computes the exact Bohr-integrated mean capillary $P_{\text{O}_2}$ along the nonlinear ODC.

!!! tip "Exercise Mitochondrial Sink ($P_{\text{mito}}\text{O}_2$)"
    While `po2_mito=0.0 mmHg` is retained as the classic ideal-sink default for backward compatibility, biophysical fiber modeling at $10\times$ basal metabolic demand ($M_0$) places exercising skeletal-muscle intracellular $P_{\text{O}_2}$ at **`1.0–5.0 mmHg`** (Al-Shammari et al., 2026, *J Physiol*, `doi:10.1113/JP288043`).

---

## 6. Offloading Resistance, Hematocrit MTC & Capillary Transit-Time Heterogeneity (`rbc_oxy.capillary`)

### Series-Resistance Partition & Stievano Hematocrit MTC (`rbc_oxy.capillary.resistance`)

Total microvascular diffusing conductance $D_{\text{eff}}$ couples intracapillary resistance $R_{\text{intracap}} = (R_{\text{mem}} \cdot R_{\tau}) / s_{\text{Hct}}$ in series with fixed extracapillary tissue resistance $(1 - f_{\text{RBC}})$:

$$
R_{\text{mem}} = (1 - f_{\text{mem}}) + f_{\text{mem}} \frac{P_{M,\text{ref}}}{P_M},
\qquad
R_{\tau} = \frac{\tau_{\text{offload}}}{\tau_{\text{ref}}},
\qquad
s_{\text{Hct}}(H) = \frac{K(H)}{K_{\text{ref}}}
$$

$$
K(H) = K_0 + (K_{\text{ref}} - K_0)\frac{H (H_{\text{ref}} + H_{1/2})}{H_{\text{ref}}(H + H_{1/2})},
\qquad
D_{\text{eff}} = \frac{D_0}{(1 - f_{\text{RBC}}) + f_{\text{RBC}} R_{\text{intracap}}}
$$

- **Membrane $\text{O}_2$ permeability:** $P_{M,\text{ref}} = 0.1546\;\text{cm/s}$, $f_{\text{mem}} = 0.33$ (Zhao et al., 2025; Occhipinti et al., 2025).
- **Single-cell `FlowScore` / $\tau_{\text{offload}}$:** $\tau_{\text{ref}} = 1.0\;\text{s}$ fresh vs. $1.28\text{–}1.66\;\text{s}$ stored (Rabcuka et al., 2025).
- **Hematocrit-dependent MTC:** $K_{\text{ref}} = 2.67\times 10^{-8}\;\text{m}^3\;\text{O}_2/(\text{s}\cdot\text{mmHg}\cdot\text{m}^2)$ at $H_t = 0.31$, regularization limit $K_0 = 6.5\times 10^{-10}$, $H_{1/2} = 0.25$ (Stievano et al., 2026).

### Gamma Capillary Transit-Time Heterogeneity (`rbc_oxy.capillary.cth`)

`simulate_cth` integrates Jespersen & Østergaard (2012) Gamma-distributed transit times ($\alpha = (\text{MTT}/\text{CTH})^2$, $\beta = \text{MTT}/\text{CTH}^2$) over flow-weighted capillary exit contents:

$$
C_{v,\text{O}_2} = \int_0^\infty h(\tau)\, C_{\text{O}_2,\text{exit}}(\tau)\,d\tau,
\qquad
\text{Extraction Penalty} = \text{OER}_{\text{hom}}(\text{MTT}) - \text{OER}_{\text{eff}}
$$

---

## 7. Coupled $\text{Hb} + \text{Mb}$ CW-NIRS Forward Model (`rbc_oxy.nirs`)

### Optical Compartment & Myoglobin Equilibrium (`rbc_oxy.nirs.myoglobin`, `rbc_oxy.nirs.forward`)

Myoglobin saturation follows non-cooperative hyperbolic binding with $P_{50,\text{Mb}} = 5.3\;\text{mmHg}$ and fiber-type $[\text{Mb}]$ anchors (`type_i`, `type_iia`, `type_iibx`, `mixed_vl`; Al-Shammari et al., 2026):

$$
S_{\text{O}_2,\text{Mb}}(P_{\text{O}_2,\text{tis}}) = \frac{P_{\text{O}_2,\text{tis}}}{P_{\text{O}_2,\text{tis}} + P_{50,\text{Mb}}},
\qquad
\text{TSI\%} = 100 \cdot \frac{[\text{O}_2\text{Hb}] + [\text{O}_2\text{Mb}]}{[\text{tHb}] + [\text{tMb}]}
$$

where all chromophore concentrations are reported as **heme-equivalent** $\mu\text{M}$ in interrogated muscle (4 hemes/tetramer for $\text{Hb}$, 1 heme/monomer for $\text{Mb}$). When `PhysiologicalState` carries non-zero dyshemoglobins (`f_methb`, `f_cohb`), optically active hemoglobin heme scaling uses `state.functional_hb_g_dl` ($\text{Hb}_{\text{total}} \cdot (1 - f_{\text{COHb}} - f_{\text{MetHb}})$), matching total `state.hb_g_dl` identically when $f_{\text{MetHb}} = f_{\text{COHb}} = 0$.

### Zero-Flow Arterial Occlusion ODE (`rbc_oxy.nirs.occlusion`)

At $\dot{Q} = 0$ (e.g., 5-min `occ5`), closed capillary-to-tissue $\text{O}_2$ transfer couples to Michaelis–Menten mitochondrial consumption ($P_c = 0.5\;\text{mmHg}$, $\alpha_{\text{tis}} = 3.89\times 10^{-5}\;\text{mL O}_2/(\text{mL}\cdot\text{mmHg})$):

$$
\frac{dP_{\text{cap}}}{dt} = \frac{-0.01 D_{\text{eff}}(P_{\text{cap}} - P_{\text{tis}})}{\beta_b(P_{\text{cap}})},
\qquad
\frac{dP_{\text{tis}}}{dt} = \frac{\frac{f_b}{1 - f_b}\,0.01 D_{\text{eff}}(P_{\text{cap}} - P_{\text{tis}}) - M_0 \frac{P_{\text{tis}}}{P_{\text{tis}} + P_c}}{\beta_t(P_{\text{tis}})}
$$
