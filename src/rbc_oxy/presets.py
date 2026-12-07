"""Literature-grounded ``PhysiologicalState`` presets for ``rbc-oxy``.

Each preset encodes empirically reported physiological conditions from
peer-reviewed erythrocyte and exercise-physiology studies (2025--2026) with
explicit physical units, DOI/PMID provenance, and transparent flagging of every
``PhysiologicalState`` field retained at ``STANDARD_STATE`` defaults.

Physical Units (inherited from :class:`rbc_oxy.constants.PhysiologicalState`)
-----------------------------------------------------------------------------
- ``ph_plasma`` : dimensionless (default ``7.4``, valid ``[6.0, 8.5]``)
- ``pco2`` : mmHg (default ``40.0``, valid ``>= 0``)
- ``temp_c`` : degrees Celsius (default ``37.0``, valid ``(0, 60)``)
- ``bpg_mm`` : mM intracellular 2,3-BPG (default ``4.65``, valid ``>= 0``)
- ``hb_g_dl`` : g/dL total hemoglobin (default ``15.0``, valid ``>= 0``)
- ``hct`` : dimensionless fraction in ``(0, 1)`` (default ``0.45``; published
  percentage hematocrits are divided by 100)
- ``f_cohb``, ``f_methb``, ``f_hbf`` : dimensionless fractions in ``[0, 1]``
  with ``f_cohb + f_methb + f_hbf <= 1.0`` (defaults ``0.0``)

Stored-RBC 2,3-BPG Depletion Caveat
-----------------------------------
In refrigerated blood-bank units (Rabcuka et al., 2025; Rogers et al., 2026),
intracellular 2,3-BPG depletes progressively during storage, causing a strong
leftward ODC shift (e.g., ``P50 = 13.8 mmHg`` at pH 7.4, 37 C in AS-1 Day 42
sRBCc vs. ``24.0 mmHg`` in fresh whole blood; Rogers et al., 2026). Because
Rabcuka et al. (2025) did not tabulate molar 2,3-BPG, the stored-RBC presets
retain ``STANDARD_BPG_MM = 4.65 mM``. Evaluating ``p50_dash`` at severe bag
acidosis (``ph_plasma = 6.4``, ``pco2 = 98.3--135.0 mmHg``) with undepleted
``bpg_mm = 4.65 mM`` extrapolates the cubic ``dph`` polynomial to
``70.6--81.4 mmHg`` and must NOT be interpreted as true in-vivo affinity
without accounting for 2,3-BPG depletion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from rbc_oxy.constants import STANDARD_BPG_MM, PhysiologicalState

#: Valid field names on :class:`PhysiologicalState` for defaulted-field tracking.
_VALID_STATE_FIELDS: frozenset[str] = frozenset(
    {
        "ph_plasma",
        "pco2",
        "temp_c",
        "bpg_mm",
        "hb_g_dl",
        "hct",
        "f_cohb",
        "f_methb",
        "f_hbf",
    }
)

#: Shared caveat text for refrigerated/stored erythrocyte presets.
STORED_RBC_BPG_CAVEAT: str = (
    "Stored-RBC 2,3-BPG depletion caveat (Rogers et al., 2026 vs. Rabcuka et al., "
    "2025): 2,3-BPG is depleted during refrigerated storage (reducing AS-1 Day 42 "
    "P50 to 13.8 mmHg at pH 7.4, 37 °C vs. 24.0 mmHg in fresh whole blood), but "
    "molar bpg_mm was not measured in the source study and remains at "
    "STANDARD_BPG_MM = 4.65 mM. Do not interpret p50_dash(state) at bag acidosis "
    "(pH 6.4, PCO2 98.3–135.0 mmHg) as true stored-RBC affinity without accounting "
    "for 2,3-BPG loss."
)


@dataclass(frozen=True)
class LiteraturePreset:
    """Immutable metadata and provenance record for a literature-curated state.

    Attributes
    ----------
    key : str
        Canonical machine-readable preset identifier.
    label : str
        Human-readable label suitable for plots and UI dropdowns.
    category : str
        Physiological or experimental domain category.
    state : PhysiologicalState
        Validated parameter bundle (all ``hct`` values as fractions in ``(0, 1)``).
    citation : str
        Concise bibliographic citation (Author, Year, Journal).
    doi : str
        Verified Digital Object Identifier (without ``https://doi.org/`` prefix).
    pmid : str or None
        Verified PubMed identifier when indexed, else ``None``.
    defaulted_fields : tuple[str, ...]
        Names of ``PhysiologicalState`` fields retained at ``STANDARD_STATE``
        defaults because they were unmeasured or uncurated numerically in the
        source paper.
    caveat : str or None, default=None
        Explicit physiological or modeling caveat (e.g., stored-RBC 2,3-BPG
        depletion or unmodeled allosteric effects).
    is_stored_rbc : bool, default=False
        True if the preset represents refrigerated/stored blood-bank RBCs
        subject to the 2,3-BPG depletion caveat.
    measured_p50_mmhg : float or None, default=None
        Empirically reported P50 in mmHg from the source study, when available.
    notes : str, default=""
        Brief summary of experimental conditions and source units.
    """

    key: str
    label: str
    category: str
    state: PhysiologicalState
    citation: str
    doi: str
    pmid: str | None
    defaulted_fields: tuple[str, ...]
    caveat: str | None = None
    is_stored_rbc: bool = False
    measured_p50_mmhg: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.key or not self.key.strip():
            raise ValueError("Preset key must be a non-empty string.")
        if not self.doi or not self.doi.strip():
            raise ValueError(f"Preset {self.key!r} must include a non-empty DOI.")
        unknown = set(self.defaulted_fields) - _VALID_STATE_FIELDS
        if unknown:
            raise ValueError(
                f"Preset {self.key!r} lists unknown defaulted_fields: {sorted(unknown)}"
            )
        if self.measured_p50_mmhg is not None and (
            not math.isfinite(self.measured_p50_mmhg)
            or self.measured_p50_mmhg <= 0.0
        ):
            raise ValueError(
                "measured_p50_mmhg must be finite and strictly positive (> 0 mmHg), "
                f"got {self.measured_p50_mmhg}"
            )

    @property
    def doi_url(self) -> str:
        """Clickable HTTPS DOI resolution URL."""
        return f"https://doi.org/{self.doi}"

    @property
    def pubmed_url(self) -> str | None:
        """Clickable PubMed URL when ``pmid`` is available, else ``None``."""
        if self.pmid is None:
            return None
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


# ---------------------------------------------------------------------------
# 1. Chatzinikolaou et al., 2025 (Sports Medicine, 55, 3157-3181)
#    DOI: 10.1007/s40279-025-02279-2 | PMID: 40719977
#    Defaulted across all 3 presets: ph_plasma=7.4, pco2=40.0 mmHg,
#    temp_c=37.0 C, hb_g_dl=15.0 g/dL, hct=0.45, f_cohb=0.0, f_hbf=0.0
#    (plus baseline bpg_mm=4.65 mM prior to relative post-exercise scaling).
# ---------------------------------------------------------------------------

#: Resting control state from Chatzinikolaou et al. (2025), f_methb=0.029 (2.9%).
CHATZINIKOLAOU_2025_CONTROL_REST: PhysiologicalState = PhysiologicalState(
    f_methb=0.029,
)

#: Post-arm-exercise control state from Chatzinikolaou et al. (2025):
#: bpg_mm scaled +14% from STANDARD_BPG_MM (5.301 mM), f_methb=0.035 (3.5%).
CHATZINIKOLAOU_2025_CONTROL_POST_EX: PhysiologicalState = PhysiologicalState(
    bpg_mm=STANDARD_BPG_MM * 1.14,
    f_methb=0.035,
)

#: Post-arm-exercise oxidative-stress state from Chatzinikolaou et al. (2025):
#: bpg_mm scaled +22% from STANDARD_BPG_MM (5.673 mM), f_methb=0.035 (3.5%).
CHATZINIKOLAOU_2025_OXSTRESS_POST_EX: PhysiologicalState = PhysiologicalState(
    bpg_mm=STANDARD_BPG_MM * 1.22,
    f_methb=0.035,
)

# ---------------------------------------------------------------------------
# 2. Kjeld et al., 2026 (Physiological Reports)
#    DOI: 10.14814/phy2.70698 | PMID: 41499326
#    Defaulted: temp_c=37.0 C, bpg_mm=4.65 mM (unmeasured), hct=0.45
#    (unmeasured), f_cohb=0.0, f_methb=0.0, f_hbf=0.0.
# ---------------------------------------------------------------------------

#: Resting arterial blood in breath-hold divers (Kjeld et al., 2026).
KJELD_2026_BHD_ART_REST_NATIVE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.447,
    pco2=37.0,
    hb_g_dl=15.63,
)

#: Post-RIC arterial blood with exogenous lactate (6.1 mM; Kjeld et al., 2026).
KJELD_2026_BHD_ART_POST_RIC_LACTATE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.444,
    pco2=36.0,
    hb_g_dl=15.63,
)

#: Post-VO2max arterial blood with lactate (22.5 mM; Kjeld et al., 2026).
KJELD_2026_BHD_ART_POST_VO2MAX_LACTATE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.238,
    pco2=27.5,
    hb_g_dl=15.63,
)

#: Post-VO2max venous blood with lactate (17.6 mM; Kjeld et al., 2026).
KJELD_2026_BHD_VEN_POST_VO2MAX_LACTATE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.179,
    pco2=56.9,
    hb_g_dl=15.63,
)

#: Post-VO2max arterial blood in matched judo controls (Kjeld et al., 2026).
KJELD_2026_CTRL_ART_POST_VO2MAX_NATIVE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.224,
    pco2=28.4,
    hb_g_dl=14.66,
)

# ---------------------------------------------------------------------------
# 3. Forbes et al., 2025 (Am J Respir Cell Mol Biol)
#    DOI: 10.1165/rcmb.2024-0178le
#    Defaulted: pco2=40.0 mmHg, temp_c=37.0 C, bpg_mm=4.65 mM,
#    hb_g_dl=15.0 g/dL, hct=0.45, f_cohb=0.0, f_methb=0.0, f_hbf=0.0.
# ---------------------------------------------------------------------------

#: Resting normoxic state (SaO2=97.0%; Forbes et al., 2025).
FORBES_2025_NORMOXIA_REST: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.43,
)

#: Resting acute hypoxia (FIO2=0.12, SaO2=82.0%; Forbes et al., 2025).
FORBES_2025_HYPOXIA_REST: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.47,
)

#: Maximal exercise under acute hypoxia (FIO2=0.12, SaO2=67.0%; Forbes et al., 2025).
FORBES_2025_HYPOXIA_MAX_EX: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.44,
)

# ---------------------------------------------------------------------------
# 4. Rabcuka et al., 2025 (Transfusion; DOI: 10.1111/trf.18452, PMID: 41122829)
#    & Rogers et al., 2026 (DOI: 10.1016/j.brci.2026.100054, PMID: 42453356)
#    SEE STORED_RBC_BPG_CAVEAT before passing into p50_dash()!
# ---------------------------------------------------------------------------

#: Day 2 SAGM stored RBC unit (hct=0.636 from 63.6%; Rabcuka et al., 2025).
RABCUKA_2025_STORED_SAGM_DAY2: PhysiologicalState = PhysiologicalState(
    ph_plasma=6.9,
    pco2=69.0,
    hct=0.636,
)

#: Day 42 SAGM stored RBC unit (tau_o2_offload=1.66 s; Rabcuka et al., 2025).
RABCUKA_2025_STORED_SAGM_DAY42: PhysiologicalState = PhysiologicalState(
    ph_plasma=6.4,
    pco2=98.3,
)

#: Day 42 SOLX (AS-7) stored RBC unit (tau_o2_offload=1.28 s; Rabcuka et al., 2025).
RABCUKA_2025_STORED_SOLX_DAY42: PhysiologicalState = PhysiologicalState(
    ph_plasma=6.4,
    pco2=135.0,
)

#: Day 42 AS-1 sRBCc Hemox assay state (pH 7.4, 37 C; observed P50=13.8 mmHg
#: due to 2,3-BPG depletion; Rogers et al., 2026).
ROGERS_2026_STORED_SRBCC_AS1_DAY42: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.4,
    temp_c=37.0,
)

# ---------------------------------------------------------------------------
# 5. Staier et al., 2025 (Inflammation)
#    DOI: 10.1007/s10753-025-02386-2 | PMID: 41408001
#    Defaulted: bpg_mm=4.65 mM (reported as umol/g Hb without MCHC),
#    hb_g_dl=15.0 g/dL, hct=0.45, f_cohb=0.0, f_methb=0.0, f_hbf=0.0.
# ---------------------------------------------------------------------------

#: Control whole blood after 2 h incubation at 37 C (Staier et al., 2025).
STAIER_2025_CONTROL: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.39,
    pco2=34.0,
    temp_c=37.0,
)

#: Acute LPS endotoxin incubation at 37 C (Staier et al., 2025).
STAIER_2025_LPS_ENDOTOXIN: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.38,
    pco2=32.0,
    temp_c=37.0,
)

#: LPS + dexamethasone incubation at 37 C (measured P50=29.2 mmHg; Staier et al., 2025).
STAIER_2025_LPS_DEXAMETHASONE: PhysiologicalState = PhysiologicalState(
    ph_plasma=7.40,
    pco2=31.0,
    temp_c=37.0,
)

# ---------------------------------------------------------------------------
# 6. Yu et al., 2025 (Aging Cell)
#    DOI: 10.1111/acel.14482 | PMID: 39924931
#    Defaulted: ph_plasma=7.4, pco2=40.0 mmHg, temp_c=37.0 C, bpg_mm=4.65 mM,
#    f_cohb=0.0, f_methb=0.0, f_hbf=0.0.
# ---------------------------------------------------------------------------

#: Young adult cohort (21--55 y; Hb=14.3 g/dL, Hct=0.428; Yu et al., 2025).
YU_2025_AGING_YOUNG_21_55Y: PhysiologicalState = PhysiologicalState(
    hb_g_dl=14.3,
    hct=0.428,
)

#: Elderly adult cohort (70--89 y; Hb=13.9 g/dL, Hct=0.419; Yu et al., 2025).
YU_2025_AGING_ELDERLY_70_89Y: PhysiologicalState = PhysiologicalState(
    hb_g_dl=13.9,
    hct=0.419,
)

#: Longevity cohort (90--102 y; Hb=12.6 g/dL, Hct=0.382; Yu et al., 2025).
YU_2025_AGING_LONGEVITY_90_102Y: PhysiologicalState = PhysiologicalState(
    hb_g_dl=12.6,
    hct=0.382,
)

# ---------------------------------------------------------------------------
# Registry of All Curated Presets with Provenance & Caveats
# ---------------------------------------------------------------------------

_CHATZINIKOLAOU_POST_EX_CAVEAT: str = (
    "ph_plasma (7.4), pco2 (40.0 mmHg), and temp_c (37.0 °C) are retained at "
    "STANDARD_STATE defaults (and bpg_mm is scaled from STANDARD_BPG_MM=4.65 mM). "
    "Consequently p50_dash predicts ~27.3–27.6 mmHg rather than the empirically "
    "measured in-vivo post-exercise P50 (35.54–36.05 mmHg) driven by exercise "
    "acidosis, hypercapnia, and hyperthermia."
)

_PRESET_RECORDS: tuple[LiteraturePreset, ...] = (
    LiteraturePreset(
        key="chatzinikolaou_control_rest",
        label="Chatzinikolaou 2025 — Control Rest (MetHb 2.9%)",
        category="Exercise & Redox",
        state=CHATZINIKOLAOU_2025_CONTROL_REST,
        citation="Chatzinikolaou et al. (2025), Sports Medicine, 55, 3157–3181",
        doi="10.1007/s40279-025-02279-2",
        pmid="40719977",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_hbf",
        ),
        measured_p50_mmhg=27.15,
        notes=(
            "Baseline venous/resting MetHb = 2.9%; measured in-vivo P50 = 27.15 mmHg."
        ),
    ),
    LiteraturePreset(
        key="chatzinikolaou_control_post_ex",
        label="Chatzinikolaou 2025 — Control Post-Exercise (+14% BPG, MetHb 3.5%)",
        category="Exercise & Redox",
        state=CHATZINIKOLAOU_2025_CONTROL_POST_EX,
        citation="Chatzinikolaou et al. (2025), Sports Medicine, 55, 3157–3181",
        doi="10.1007/s40279-025-02279-2",
        pmid="40719977",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_hbf",
        ),
        caveat=_CHATZINIKOLAOU_POST_EX_CAVEAT,
        measured_p50_mmhg=35.54,
        notes=(
            "bpg_mm = 4.65 * 1.14 = 5.301 mM (+14.0% relative post-arm-exercise "
            "change); MetHb = 3.5%; measured in-vivo P50 = 35.54 mmHg."
        ),
    ),
    LiteraturePreset(
        key="chatzinikolaou_oxstress_post_ex",
        label=(
            "Chatzinikolaou 2025 — Oxidative Stress Post-Exercise "
            "(+22% BPG, MetHb 3.5%)"
        ),
        category="Exercise & Redox",
        state=CHATZINIKOLAOU_2025_OXSTRESS_POST_EX,
        citation="Chatzinikolaou et al. (2025), Sports Medicine, 55, 3157–3181",
        doi="10.1007/s40279-025-02279-2",
        pmid="40719977",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_hbf",
        ),
        caveat=_CHATZINIKOLAOU_POST_EX_CAVEAT,
        measured_p50_mmhg=36.05,
        notes=(
            "bpg_mm = 4.65 * 1.22 = 5.673 mM (+22.0% relative post-arm-exercise "
            "change under oxidative stress); MetHb = 3.5%; measured in-vivo "
            "P50 = 36.05 mmHg (pre-exercise 26.59 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="kjeld_bhd_art_rest",
        label="Kjeld 2026 — Breath-Hold Divers Arterial Rest",
        category="Exercise Acid–Base & Lactate",
        state=KJELD_2026_BHD_ART_REST_NATIVE,
        citation="Kjeld et al. (2026), Physiological Reports",
        doi="10.14814/phy2.70698",
        pmid="41499326",
        defaulted_fields=("temp_c", "bpg_mm", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=23.1,
        notes=(
            "Native resting arterial blood (pH 7.447, PCO2 37.0 mmHg, Hb 15.63 g/dL "
            "converted from 9.7 mmol/L, lactate 1.1 mM; measured P50 = 23.1 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="kjeld_bhd_art_post_ric_lac",
        label="Kjeld 2026 — Breath-Hold Divers Post-RIC + Lactate",
        category="Exercise Acid–Base & Lactate",
        state=KJELD_2026_BHD_ART_POST_RIC_LACTATE,
        citation="Kjeld et al. (2026), Physiological Reports",
        doi="10.14814/phy2.70698",
        pmid="41499326",
        defaulted_fields=("temp_c", "bpg_mm", "hct", "f_cohb", "f_methb", "f_hbf"),
        caveat=(
            "At matched pH/PCO2, +5 mM exogenous lactate (6.1 vs. 1.0 mM) produced "
            "a +0.6 mmHg direct allosteric P50 shift (23.9 vs. 23.3 mmHg, p=0.036) "
            "that is not parameterized in Dash et al. (2016)."
        ),
        measured_p50_mmhg=23.9,
        notes=(
            "Post-RIC arterial blood with lactate 6.1 mM (pH 7.444, PCO2 36.0 mmHg, "
            "Hb 15.63 g/dL; measured P50 = 23.9 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="kjeld_bhd_art_post_vo2max_lac",
        label="Kjeld 2026 — Breath-Hold Divers Post-VO2max Arterial",
        category="Exercise Acid–Base & Lactate",
        state=KJELD_2026_BHD_ART_POST_VO2MAX_LACTATE,
        citation="Kjeld et al. (2026), Physiological Reports",
        doi="10.14814/phy2.70698",
        pmid="41499326",
        defaulted_fields=("temp_c", "bpg_mm", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=28.5,
        notes=(
            "Post-VO2max arterial blood (pH 7.238, PCO2 27.5 mmHg, Hb 15.63 g/dL, "
            "lactate 22.5 mM; measured P50 = 28.5 ± 1.2 mmHg vs. "
            "p50_dash = 28.49 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="kjeld_bhd_ven_post_vo2max_lac",
        label="Kjeld 2026 — Breath-Hold Divers Post-VO2max Venous",
        category="Exercise Acid–Base & Lactate",
        state=KJELD_2026_BHD_VEN_POST_VO2MAX_LACTATE,
        citation="Kjeld et al. (2026), Physiological Reports",
        doi="10.14814/phy2.70698",
        pmid="41499326",
        defaulted_fields=("temp_c", "bpg_mm", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=31.46,
        notes=(
            "Paired post-VO2max venous blood (pH 7.179, PCO2 56.9 mmHg, "
            "Hb 15.63 g/dL, lactate 17.6 mM; measured P50 = 31.46 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="kjeld_ctrl_art_post_vo2max",
        label="Kjeld 2026 — Matched Controls Post-VO2max Arterial",
        category="Exercise Acid–Base & Lactate",
        state=KJELD_2026_CTRL_ART_POST_VO2MAX_NATIVE,
        citation="Kjeld et al. (2026), Physiological Reports",
        doi="10.14814/phy2.70698",
        pmid="41499326",
        defaulted_fields=("temp_c", "bpg_mm", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=30.0,
        notes=(
            "Matched judo control post-VO2max arterial blood (pH 7.224, "
            "PCO2 28.4 mmHg, Hb 14.66 g/dL from 9.1 mmol/L; measured P50 = 30.0 mmHg)."
        ),
    ),
    LiteraturePreset(
        key="forbes_normoxia_rest",
        label="Forbes 2025 — Normoxia Rest (pH 7.43)",
        category="Acute Hypoxia",
        state=FORBES_2025_NORMOXIA_REST,
        citation="Forbes et al. (2025), Am J Respir Cell Mol Biol",
        doi="10.1165/rcmb.2024-0178le",
        pmid=None,
        defaulted_fields=(
            "pco2",
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        notes=(
            "Normoxic resting baseline (pH 7.43, SaO2 = 97.0%, "
            "VO2max = 42.0 mL/kg/min)."
        ),
    ),
    LiteraturePreset(
        key="forbes_hypoxia_rest",
        label="Forbes 2025 — Acute Hypoxia Rest (FIO2 0.12, pH 7.47)",
        category="Acute Hypoxia",
        state=FORBES_2025_HYPOXIA_REST,
        citation="Forbes et al. (2025), Am J Respir Cell Mol Biol",
        doi="10.1165/rcmb.2024-0178le",
        pmid=None,
        defaulted_fields=(
            "pco2",
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        notes="Acute hypoxia at rest (FIO2 = 0.12, pH 7.47, SaO2 = 82.0%).",
    ),
    LiteraturePreset(
        key="forbes_hypoxia_max_ex",
        label="Forbes 2025 — Acute Hypoxia Max Exercise (FIO2 0.12, pH 7.44)",
        category="Acute Hypoxia",
        state=FORBES_2025_HYPOXIA_MAX_EX,
        citation="Forbes et al. (2025), Am J Respir Cell Mol Biol",
        doi="10.1165/rcmb.2024-0178le",
        pmid=None,
        defaulted_fields=(
            "pco2",
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        caveat=(
            "Only arterial pH (7.44) was curated numerically; a qualitative 2,3-BPG "
            "decrease was noted in the source letter while bpg_mm remains at 4.65 mM."
        ),
        notes=(
            "Acute hypoxia at maximal exercise (FIO2 = 0.12, 140 W, pH 7.44, "
            "SaO2 = 67.0%, VO2max = 26.4 mL/kg/min)."
        ),
    ),
    LiteraturePreset(
        key="rabcuka_sagm_day2",
        label="Rabcuka 2025 — Stored RBC SAGM Day 2 (pH 6.90, Hct 0.636)",
        category="Blood Storage Lesion",
        state=RABCUKA_2025_STORED_SAGM_DAY2,
        citation="Rabcuka et al. (2025), Transfusion",
        doi="10.1111/trf.18452",
        pmid="41122829",
        defaulted_fields=("temp_c", "bpg_mm", "hb_g_dl", "f_cohb", "f_methb", "f_hbf"),
        caveat=STORED_RBC_BPG_CAVEAT,
        is_stored_rbc=True,
        notes=(
            "Day 2 SAGM unit (pH 6.9, PCO2 69.0 mmHg, analyzer Hct 0.636 from "
            "63.6%; temp_c defaulted to in-vivo/assay 37.0 °C vs. 2–6 °C storage)."
        ),
    ),
    LiteraturePreset(
        key="rabcuka_sagm_day42",
        label="Rabcuka 2025 — Stored RBC SAGM Day 42 (pH 6.40, PCO2 98.3)",
        category="Blood Storage Lesion",
        state=RABCUKA_2025_STORED_SAGM_DAY42,
        citation="Rabcuka et al. (2025), Transfusion",
        doi="10.1111/trf.18452",
        pmid="41122829",
        defaulted_fields=(
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        caveat=STORED_RBC_BPG_CAVEAT,
        is_stored_rbc=True,
        notes=(
            "Day 42 SAGM unit (pH 6.4, PCO2 98.3 mmHg; single-cell tau_o2_offload = "
            "1.66 ± 0.15 s, FlowScore = 1.71 s). Only Day 2 Hct (0.636) was tabulated."
        ),
    ),
    LiteraturePreset(
        key="rabcuka_solx_day42",
        label="Rabcuka 2025 — Stored RBC SOLX/AS-7 Day 42 (pH 6.40, PCO2 135)",
        category="Blood Storage Lesion",
        state=RABCUKA_2025_STORED_SOLX_DAY42,
        citation="Rabcuka et al. (2025), Transfusion",
        doi="10.1111/trf.18452",
        pmid="41122829",
        defaulted_fields=(
            "temp_c",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        caveat=STORED_RBC_BPG_CAVEAT,
        is_stored_rbc=True,
        notes=(
            "Day 42 SOLX (AS-7) unit (pH 6.4, PCO2 135.0 mmHg; single-cell "
            "tau_o2_offload = 1.28 ± 0.08 s, FlowScore = 1.43 s)."
        ),
    ),
    LiteraturePreset(
        key="rogers_srbcc_as1_day42",
        label="Rogers 2026 — Stored sRBCc AS-1 Day 42 (Hemox pH 7.4, P50 13.8)",
        category="Blood Storage Lesion",
        state=ROGERS_2026_STORED_SRBCC_AS1_DAY42,
        citation="Rogers et al. (2026), Blood Red Cells & Iron",
        doi="10.1016/j.brci.2026.100054",
        pmid="42453356",
        defaulted_fields=(
            "pco2",
            "bpg_mm",
            "hb_g_dl",
            "hct",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        caveat=STORED_RBC_BPG_CAVEAT,
        is_stored_rbc=True,
        measured_p50_mmhg=13.8,
        notes=(
            "Controlled Hemox assay at pH 7.4, 37 °C: observed P50 = 13.8 mmHg "
            "(-42.5% vs. fresh whole blood 24.0 mmHg) with blunted Bohr slope "
            "(-0.3793 vs. -0.438 dlog10(P50)/dpH) and -36.9% L-TOF."
        ),
    ),
    LiteraturePreset(
        key="staier_control",
        label="Staier 2025 — Whole Blood Control (37 °C, 2 h)",
        category="Inflammation & Glucocorticoids",
        state=STAIER_2025_CONTROL,
        citation="Staier et al. (2025), Inflammation",
        doi="10.1007/s10753-025-02386-2",
        pmid="41408001",
        defaulted_fields=("bpg_mm", "hb_g_dl", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=26.9,
        notes=(
            "2 h incubation at 37 °C (pH 7.39, PCO2 34.0 mmHg; "
            "2,3-BPG = 10.9 µmol/g Hb without MCHC to convert to mM; "
            "measured P50 = 26.9 mmHg, Hill n = 2.63)."
        ),
    ),
    LiteraturePreset(
        key="staier_lps",
        label="Staier 2025 — LPS Endotoxin (37 °C, 2 h)",
        category="Inflammation & Glucocorticoids",
        state=STAIER_2025_LPS_ENDOTOXIN,
        citation="Staier et al. (2025), Inflammation",
        doi="10.1007/s10753-025-02386-2",
        pmid="41408001",
        defaulted_fields=("bpg_mm", "hb_g_dl", "hct", "f_cohb", "f_methb", "f_hbf"),
        measured_p50_mmhg=26.9,
        notes=(
            "LPS endotoxin exposure (pH 7.38, PCO2 32.0 mmHg, 37 °C; "
            "2,3-BPG = 10.1 µmol/g Hb; measured P50 = 26.9 mmHg, Hill n = 2.65)."
        ),
    ),
    LiteraturePreset(
        key="staier_lps_dexamethasone",
        label="Staier 2025 — LPS + Dexamethasone (P50 29.2 mmHg)",
        category="Inflammation & Glucocorticoids",
        state=STAIER_2025_LPS_DEXAMETHASONE,
        citation="Staier et al. (2025), Inflammation",
        doi="10.1007/s10753-025-02386-2",
        pmid="41408001",
        defaulted_fields=("bpg_mm", "hb_g_dl", "hct", "f_cohb", "f_methb", "f_hbf"),
        caveat=(
            "LPS + dexamethasone shifts measured P50 to 29.2 mmHg (+8.55%, p=0.02) "
            "and lowers Hill n to 2.47 despite slightly lower 2,3-BPG (9.6 vs. "
            "10.9 µmol/g Hb), reflecting a 2,3-BPG-independent mechanism not "
            "captured by p50_dash with STANDARD_BPG_MM."
        ),
        measured_p50_mmhg=29.2,
        notes=(
            "LPS + dexamethasone (pH 7.40, PCO2 31.0 mmHg, 37 °C; measured "
            "P50 = 29.2 mmHg, Hill n = 2.47)."
        ),
    ),
    LiteraturePreset(
        key="yu_young_21_55y",
        label="Yu 2025 — Aging Cohort: Young Adults (21–55 y)",
        category="Human Aging",
        state=YU_2025_AGING_YOUNG_21_55Y,
        citation="Yu et al. (2025), Aging Cell",
        doi="10.1111/acel.14482",
        pmid="39924931",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "bpg_mm",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        notes=(
            "Young cohort (Hb = 14.3 g/dL, Hct = 0.428, MCV = 92.9 fL, "
            "MCHC = 33.6 g/dL)."
        ),
    ),
    LiteraturePreset(
        key="yu_elderly_70_89y",
        label="Yu 2025 — Aging Cohort: Elderly (70–89 y)",
        category="Human Aging",
        state=YU_2025_AGING_ELDERLY_70_89Y,
        citation="Yu et al. (2025), Aging Cell",
        doi="10.1111/acel.14482",
        pmid="39924931",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "bpg_mm",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        notes=(
            "Elderly cohort (Hb = 13.9 g/dL, Hct = 0.419, MCV = 94.8 fL, "
            "MCHC = 33.3 g/dL)."
        ),
    ),
    LiteraturePreset(
        key="yu_longevity_90_102y",
        label="Yu 2025 — Aging Cohort: Longevity (90–102 y)",
        category="Human Aging",
        state=YU_2025_AGING_LONGEVITY_90_102Y,
        citation="Yu et al. (2025), Aging Cell",
        doi="10.1111/acel.14482",
        pmid="39924931",
        defaulted_fields=(
            "ph_plasma",
            "pco2",
            "temp_c",
            "bpg_mm",
            "f_cohb",
            "f_methb",
            "f_hbf",
        ),
        notes=(
            "Longevity cohort (Hb = 12.6 g/dL, Hct = 0.382, MCV = 97.6 fL, "
            "MCHC = 32.8 g/dL)."
        ),
    ),
)

#: Read-only mapping from preset key to full :class:`LiteraturePreset` metadata.
LITERATURE_PRESETS: Mapping[str, LiteraturePreset] = MappingProxyType(
    {record.key: record for record in _PRESET_RECORDS}
)

#: Read-only mapping from preset key to :class:`PhysiologicalState`.
ALL_PRESETS: Mapping[str, PhysiologicalState] = MappingProxyType(
    {record.key: record.state for record in _PRESET_RECORDS}
)


def list_presets(*, category: str | None = None) -> tuple[str, ...]:
    """Return available literature preset keys, optionally filtered by category.

    Parameters
    ----------
    category : str, optional
        Exact category name (e.g., ``"Exercise & Redox"``,
        ``"Blood Storage Lesion"``). If ``None``, returns all preset keys.

    Returns
    -------
    tuple[str, ...]
        Ordered tuple of matching preset keys.
    """
    if category is None:
        return tuple(LITERATURE_PRESETS.keys())
    return tuple(
        key
        for key, preset in LITERATURE_PRESETS.items()
        if preset.category == category
    )


def get_preset_info(name: str) -> LiteraturePreset:
    """Retrieve the full :class:`LiteraturePreset` metadata record by key.

    Parameters
    ----------
    name : str
        Preset key from :data:`LITERATURE_PRESETS`.

    Returns
    -------
    LiteraturePreset
        Frozen metadata bundle including ``state``, provenance, defaulted
        fields, and modeling caveats.

    Raises
    ------
    ValueError
        If ``name`` is not a recognized preset key.
    """
    if name not in LITERATURE_PRESETS:
        available = ", ".join(LITERATURE_PRESETS.keys())
        raise ValueError(
            f"Unknown literature preset {name!r}. Available presets: {available}"
        )
    return LITERATURE_PRESETS[name]


def get_preset(name: str) -> PhysiologicalState:
    """Retrieve a literature-grounded :class:`PhysiologicalState` by preset key.

    Parameters
    ----------
    name : str
        Preset key from :data:`ALL_PRESETS`.

    Returns
    -------
    PhysiologicalState
        Validated physiological parameter bundle.

    Raises
    ------
    ValueError
        If ``name`` is not a recognized preset key.
    """
    return get_preset_info(name).state


__all__ = [
    "STORED_RBC_BPG_CAVEAT",
    "LiteraturePreset",
    "LITERATURE_PRESETS",
    "ALL_PRESETS",
    "list_presets",
    "get_preset_info",
    "get_preset",
    "CHATZINIKOLAOU_2025_CONTROL_REST",
    "CHATZINIKOLAOU_2025_CONTROL_POST_EX",
    "CHATZINIKOLAOU_2025_OXSTRESS_POST_EX",
    "KJELD_2026_BHD_ART_REST_NATIVE",
    "KJELD_2026_BHD_ART_POST_RIC_LACTATE",
    "KJELD_2026_BHD_ART_POST_VO2MAX_LACTATE",
    "KJELD_2026_BHD_VEN_POST_VO2MAX_LACTATE",
    "KJELD_2026_CTRL_ART_POST_VO2MAX_NATIVE",
    "FORBES_2025_NORMOXIA_REST",
    "FORBES_2025_HYPOXIA_REST",
    "FORBES_2025_HYPOXIA_MAX_EX",
    "RABCUKA_2025_STORED_SAGM_DAY2",
    "RABCUKA_2025_STORED_SAGM_DAY42",
    "RABCUKA_2025_STORED_SOLX_DAY42",
    "ROGERS_2026_STORED_SRBCC_AS1_DAY42",
    "STAIER_2025_CONTROL",
    "STAIER_2025_LPS_ENDOTOXIN",
    "STAIER_2025_LPS_DEXAMETHASONE",
    "YU_2025_AGING_YOUNG_21_55Y",
    "YU_2025_AGING_ELDERLY_70_89Y",
    "YU_2025_AGING_LONGEVITY_90_102Y",
]
