"""Automated literature cross-validation tests for ``rbc-oxy`` presets and models.

Anchors numerical outputs against peer-reviewed empirical benchmarks (2025--2026):

- **Kjeld et al., 2026** (*Physiological Reports*, DOI: 10.14814/phy2.70698,
  PMID: 41499326): arterial/venous acid-base vs. ``p50_dash`` calibration at
  post-VO2max exercise (predicted 28.49 mmHg vs. measured 28.5 +/- 1.2 mmHg).
- **Rogers et al., 2026** (*Blood Red Cells & Iron*,
  DOI: 10.1016/j.brci.2026.100054, PMID: 42453356): fresh whole-blood Bohr
  slope (dlog10(P50)/dpH = -0.438 +/- 0.01 SEM across pH 6.8--7.6 at 37 C) and
  stored-RBC 2,3-BPG depletion left-shift (AS-1 Day 42 P50 = 13.8 mmHg).
- **Skattebo et al., 2025** (*Journal of Physiology*, DOI: 10.1113/JP289218,
  PMID: 40974561): sex-stratified invasive human leg O2 extraction (92.4% males
  vs. 90.8% females) and ``a-fvO2 diff`` scaling with arterial ``[Hb]``.
- **Rabcuka et al., 2025** (*eBioMedicine*, DOI: 10.1016/j.ebiom.2024.105498,
  PMID: 39674089; *Transfusion*, DOI: 10.1111/trf.18452, PMID: 41122829):
  single-cell O2 offloading time constant envelope (``tau_o2_offload``
  ~1.0 s fresh to 1.28 s SOLX Day 42 and 1.66 s SAGM Day 42).
- **Al-Shammari et al., 2026** (*Journal of Physiology*, DOI: 10.1113/JP288043,
  PMID: 41347781): exercising skeletal-muscle intracellular/mitochondrial
  sink PO2 (1.0--5.0 mmHg at 10x basal M0).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import rbc_oxy as rbc
from rbc_oxy.constants import STANDARD_STATE, PhysiologicalState
from rbc_oxy.presets import (
    ALL_PRESETS,
    KJELD_2026_BHD_ART_POST_VO2MAX_LACTATE,
    KJELD_2026_BHD_ART_REST_NATIVE,
    KJELD_2026_BHD_VEN_POST_VO2MAX_LACTATE,
    KJELD_2026_CTRL_ART_POST_VO2MAX_NATIVE,
    LITERATURE_PRESETS,
    RABCUKA_2025_STORED_SAGM_DAY42,
    RABCUKA_2025_STORED_SOLX_DAY42,
    STORED_RBC_BPG_CAVEAT,
    LiteraturePreset,
    get_preset,
    get_preset_info,
    list_presets,
)


class TestLiteraturePresetsRegistry:
    """Validate provenance, units, immutability, and caveats of all 21 presets."""

    def test_all_21_presets_present_and_immutable(self) -> None:
        assert len(ALL_PRESETS) == 21
        assert len(LITERATURE_PRESETS) == 21
        assert set(ALL_PRESETS.keys()) == set(LITERATURE_PRESETS.keys())
        assert len(list_presets()) == 21

        with pytest.raises(TypeError):
            ALL_PRESETS["new_key"] = STANDARD_STATE  # type: ignore[index]
        with pytest.raises(TypeError):
            LITERATURE_PRESETS["new_key"] = get_preset_info(  # type: ignore[index]
                "chatzinikolaou_control_rest"
            )

    def test_preset_units_defaulted_fields_and_provenance(self) -> None:
        for key, record in LITERATURE_PRESETS.items():
            st = record.state
            assert isinstance(st, PhysiologicalState)
            assert st == ALL_PRESETS[key]
            assert get_preset(key) == st
            assert get_preset_info(key) == record

            # Hematocrit must always be a dimensionless fraction in (0, 1)
            assert 0.0 < st.hct < 1.0
            assert record.doi.startswith("10.")
            assert record.doi_url == f"https://doi.org/{record.doi}"
            if record.pmid is not None:
                assert record.pmid.isdigit()
                assert record.pubmed_url == (
                    f"https://pubmed.ncbi.nlm.nih.gov/{record.pmid}/"
                )
            else:
                assert record.pubmed_url is None

            # Every field listed in defaulted_fields must match STANDARD_STATE
            for field_name in record.defaulted_fields:
                expected = getattr(STANDARD_STATE, field_name)
                assert getattr(st, field_name) == pytest.approx(expected), (
                    f"{key}.{field_name} marked defaulted but differs "
                    "from STANDARD_STATE"
                )

    def test_stored_rbc_presets_carry_bpg_depletion_caveat(self) -> None:
        stored_keys = {
            "rabcuka_sagm_day2",
            "rabcuka_sagm_day42",
            "rabcuka_solx_day42",
            "rogers_srbcc_as1_day42",
        }
        flagged = {k for k, v in LITERATURE_PRESETS.items() if v.is_stored_rbc}
        assert flagged == stored_keys

        for key in stored_keys:
            info = get_preset_info(key)
            assert info.caveat == STORED_RBC_BPG_CAVEAT
            assert "bpg_mm" in info.defaulted_fields

        # Quantitatively confirm the bag-acidosis polynomial extrapolation caveat
        p50_sagm42_default_bpg = float(
            rbc.p50_dash(state=RABCUKA_2025_STORED_SAGM_DAY42)
        )
        p50_solx42_default_bpg = float(
            rbc.p50_dash(state=RABCUKA_2025_STORED_SOLX_DAY42)
        )
        assert 70.0 < p50_sagm42_default_bpg < 72.0
        assert 80.0 < p50_solx42_default_bpg < 83.0

        # Depleting 2,3-BPG shifts p50_dash leftward (~ -3.93 mmHg at 0.2 mM),
        # though Dash's polynomial does not reach Rogers (2026) 13.8 mmHg
        p50_low_bpg = float(rbc.p50_dash(ph=7.4, pco2=40.0, bpg_mm=0.2, temp_c=37.0))
        p50_std_bpg = float(rbc.p50_dash(ph=7.4, pco2=40.0, bpg_mm=4.65, temp_c=37.0))
        assert p50_low_bpg < p50_std_bpg - 3.5
        assert p50_low_bpg > 13.8

    def test_preset_lookup_and_metadata_validation_errors(self) -> None:
        assert "rabcuka_sagm_day42" in list_presets(category="Blood Storage Lesion")
        assert list_presets(category="Nonexistent Category") == ()

        with pytest.raises(ValueError, match="Unknown literature preset"):
            get_preset("does_not_exist")
        with pytest.raises(ValueError, match="Unknown literature preset"):
            get_preset_info("does_not_exist")

        for bad_p50 in (float("nan"), float("inf"), -1.0, 0.0):
            with pytest.raises(ValueError, match="measured_p50_mmhg"):
                LiteraturePreset(
                    key="bad_p50",
                    label="Bad",
                    category="Test",
                    state=STANDARD_STATE,
                    citation="Test",
                    doi="10.1000/test",
                    pmid=None,
                    defaulted_fields=(),
                    measured_p50_mmhg=bad_p50,
                )

        with pytest.raises(ValueError, match="unknown defaulted_fields"):
            LiteraturePreset(
                key="bad_field",
                label="Bad",
                category="Test",
                state=STANDARD_STATE,
                citation="Test",
                doi="10.1000/test",
                pmid=None,
                defaulted_fields=("not_a_real_field",),
            )


class TestP50DashLiteratureValidation:
    """Cross-validate ``p50_dash`` against Kjeld (2026) and Rogers (2026)."""

    def test_kjeld_2026_post_vo2max_arterial_and_venous_p50(self) -> None:
        """Kjeld et al. (2026): predicted 28.49 mmHg vs. 28.5 +/- 1.2 mmHg."""
        p50_art_post = float(rbc.p50_dash(state=KJELD_2026_BHD_ART_POST_VO2MAX_LACTATE))
        assert p50_art_post == pytest.approx(28.49, abs=0.05)
        assert abs(p50_art_post - 28.5) <= 1.2  # Within +/- 1 SD (28.5 +/- 1.2 mmHg)

        # Matched judo controls post-VO2max arterial (measured 30.0 mmHg)
        p50_ctrl_post = float(
            rbc.p50_dash(state=KJELD_2026_CTRL_ART_POST_VO2MAX_NATIVE)
        )
        assert p50_ctrl_post == pytest.approx(29.15, abs=0.25)
        assert abs(p50_ctrl_post - 30.0) <= 1.2

        # Resting arterial -> post-VO2max arterial -> post-VO2max venous monotonicity
        p50_art_rest = float(rbc.p50_dash(state=KJELD_2026_BHD_ART_REST_NATIVE))
        p50_ven_post = float(rbc.p50_dash(state=KJELD_2026_BHD_VEN_POST_VO2MAX_LACTATE))
        assert p50_art_rest < p50_art_post < p50_ven_post
        # Measured venous P50 = 31.46 mmHg; Dash captures the large acidotic/hypercapnic
        # rightward shift from arterial to venous blood
        assert p50_ven_post > 31.0

    def test_rogers_2026_fresh_whole_blood_bohr_slope(self) -> None:
        """Rogers et al. (2026): fresh whole blood Bohr slope = -0.438 +/- 0.01."""
        ph_grid = np.array([6.8, 7.2, 7.4, 7.6], dtype=np.float64)
        ph_copy = ph_grid.copy()
        p50_vals = rbc.p50_dash(ph=ph_grid, pco2=40.0, bpg_mm=4.65, temp_c=37.0)

        # Non-mutation & vectorization check
        np.testing.assert_array_equal(ph_grid, ph_copy)
        assert isinstance(p50_vals, np.ndarray)
        assert p50_vals.dtype == np.float64

        # Monotonic Bohr effect: higher pH -> lower P50
        assert np.all(np.diff(p50_vals) < 0.0)

        # Linear Bohr slope dlog10(P50)/dpH across physiological pH 7.2--7.6:
        # Rogers (2026) fresh whole blood Hemox slope = -0.438 +/- 0.01 SEM.
        # In Dash (2016), plasma pH maps to pH_rbc via the Siggaard-Andersen
        # Donnan slope (0.795), giving dlog10(P50)/dpH_rbc ~ -0.414 and
        # dlog10(P50)/dpH_plasma ~ -0.329 (steeper over full pH 6.8--7.6).
        phys_mask = ph_grid >= 7.2
        ph_rbc_grid = np.asarray(rbc.rbc_ph(ph_grid), dtype=np.float64)
        slope_plasma_phys, _ = np.polyfit(
            ph_grid[phys_mask], np.log10(p50_vals[phys_mask]), 1
        )
        slope_rbc_phys, _ = np.polyfit(
            ph_rbc_grid[phys_mask], np.log10(p50_vals[phys_mask]), 1
        )
        assert -0.40 <= slope_plasma_phys <= -0.28
        assert -0.48 <= slope_rbc_phys <= -0.38
        assert abs(slope_rbc_phys - (-0.438)) < 0.04

        # Full Rogers assay range [6.8, 7.6]: intracellular Bohr slope ~ -0.404
        # (close to Rogers -0.438 +/- 0.01) and plasma Bohr slope ~ -0.321
        slope_rbc_full, _ = np.polyfit(ph_rbc_grid, np.log10(p50_vals), 1)
        slope_plasma_full, _ = np.polyfit(ph_grid, np.log10(p50_vals), 1)
        assert -0.46 <= slope_rbc_full <= -0.38
        assert -0.38 <= slope_plasma_full <= -0.28


class TestFickWagnerSkattebo2025:
    """Cross-validate ``vo2_fick`` & ``wagner_vo2max(method='bohr')`` (Skattebo)."""

    def test_skattebo_2025_invasive_two_leg_fick_vo2max(self) -> None:
        """Verify ``vo2_fick`` reproduces Skattebo (2025) invasive 2-leg VO2max."""
        # Males: Q_leg = 20.9 L/min, leg diff = 17.9 mL/dL -> measured 3.77 L/min
        vo2_male_l_min = float(rbc.vo2_fick(20.9, 17.9, 0.0)) / 1000.0
        # Females: Q_leg = 14.2 L/min, leg diff = 16.0 mL/dL -> measured 2.25 L/min
        vo2_female_l_min = float(rbc.vo2_fick(14.2, 16.0, 0.0)) / 1000.0

        assert vo2_male_l_min == pytest.approx(3.77, rel=0.015)
        assert vo2_female_l_min == pytest.approx(2.25, rel=0.015)

        # Vectorized check across both sexes simultaneously
        q_arr = np.array([20.9, 14.2], dtype=np.float64)
        diff_arr = np.array([17.9, 16.0], dtype=np.float64)
        vo2_vec = rbc.vo2_fick(q_arr, diff_arr, np.zeros_like(diff_arr))
        assert isinstance(vo2_vec, np.ndarray)
        np.testing.assert_allclose(
            vo2_vec / 1000.0, [vo2_male_l_min, vo2_female_l_min], rtol=1e-12
        )

    def test_skattebo_2025_sex_stratified_extraction_and_hb_scaling(self) -> None:
        """Verify leg extraction (~92.4% M vs 90.8% F) and [Hb]-scaled a-fvO2 diff."""
        # Skattebo et al. (2025) invasive exercise parameters:
        # Males: [Hb]=15.6 g/dL, Hct=0.458, T_art=39.0 C, T_fem=39.2 C,
        #        Q_2leg=20.9 L/min
        # Females: [Hb]=14.1 g/dL (-9.7%), Hct=0.422, T_art=38.8 C, T_fem=38.9 C,
        #          Q_2leg=14.2 L/min
        male_art = PhysiologicalState(
            ph_plasma=7.34, pco2=36.0, temp_c=39.0, hb_g_dl=15.6, hct=0.458
        )
        male_ven = PhysiologicalState(
            ph_plasma=7.18, pco2=56.0, temp_c=39.2, hb_g_dl=15.6, hct=0.458
        )
        female_art = PhysiologicalState(
            ph_plasma=7.34, pco2=36.0, temp_c=38.8, hb_g_dl=14.1, hct=0.422
        )
        female_ven = PhysiologicalState(
            ph_plasma=7.18, pco2=56.0, temp_c=38.9, hb_g_dl=14.1, hct=0.422
        )

        # Direct content/extraction check at reported femoral vein SO2 (6.8% M, 8.1% F)
        po2_art = 100.0
        sao2_m = float(rbc.so2_dash(po2_art, state=male_art))
        sao2_f = float(rbc.so2_dash(po2_art, state=female_art))
        po2_fv_m = float(rbc.po2_dash(0.068, state=male_ven))
        po2_fv_f = float(rbc.po2_dash(0.081, state=female_ven))

        cao2_m = float(rbc.blood_oxygen_content(po2_art, sao2_m, state=male_art))
        cvo2_m = float(rbc.blood_oxygen_content(po2_fv_m, 0.068, state=male_ven))
        cao2_f = float(rbc.blood_oxygen_content(po2_art, sao2_f, state=female_art))
        cvo2_f = float(rbc.blood_oxygen_content(po2_fv_f, 0.081, state=female_ven))

        oer_m_direct = float(rbc.oxygen_extraction_ratio(cao2_m, cvo2_m))
        oer_f_direct = float(rbc.oxygen_extraction_ratio(cao2_f, cvo2_f))
        assert oer_m_direct == pytest.approx(0.924, abs=0.015)
        assert oer_f_direct == pytest.approx(0.908, abs=0.015)

        av_diff_m = cao2_m - cvo2_m
        av_diff_f = cao2_f - cvo2_f
        hb_ratio = 14.1 / 15.6  # 0.9038 (-9.62%, reported -9.7%)
        emp_diff_ratio = 16.0 / 17.9  # 0.8939 (-10.6%, reported -10.4%)
        assert (av_diff_f / av_diff_m) == pytest.approx(hb_ratio, abs=0.025)
        assert (av_diff_f / av_diff_m) == pytest.approx(emp_diff_ratio, abs=0.025)

        # Wagner Bohr-integrated leg equilibrium with matched diffusive-to-convective
        # conductance ratio DMO2 / (beta * Q_leg) (scaling with Q_leg * [Hb] per
        # Wagner's theorem E = 1 - exp(-D / (beta * Q))) and Al-Shammari (2026)
        # exercise po2_mito = 2.0 mmHg
        dmo2_per_q_male = 5.8  # mL O2 / min / mmHg per (L/min) leg blood flow
        wag_m = rbc.wagner_vo2max(
            cardiac_output_l_min=20.9,
            dmo2_ml_min_mmhg=20.9 * dmo2_per_q_male,
            po2_arterial=po2_art,
            arterial_state=male_art,
            venous_state=male_ven,
            po2_mito=2.0,
            method="bohr",
        )
        wag_f = rbc.wagner_vo2max(
            cardiac_output_l_min=14.2,
            dmo2_ml_min_mmhg=14.2 * dmo2_per_q_male * hb_ratio,
            po2_arterial=po2_art,
            arterial_state=female_art,
            venous_state=female_ven,
            po2_mito=2.0,
            method="bohr",
        )

        # High, sex-conserved leg extraction bracketing 92.4% (M) and 90.8% (F)
        assert 0.89 <= wag_m.extraction_ratio <= 0.95
        assert 0.89 <= wag_f.extraction_ratio <= 0.95
        assert abs(wag_m.extraction_ratio - wag_f.extraction_ratio) < 0.015

        # Wagner a-fvO2 diff scales proportionally with arterial [Hb]
        wag_av_m = wag_m.cao2_ml_dl - wag_m.cvo2_ml_dl
        wag_av_f = wag_f.cao2_ml_dl - wag_f.cvo2_ml_dl
        assert (wag_av_f / wag_av_m) == pytest.approx(hb_ratio, abs=0.015)

        # 2-leg VO2max tracks invasive Skattebo measurements (3.77 vs 2.25 L/min)
        assert wag_m.vo2max_l_min == pytest.approx(3.77, rel=0.08)
        assert wag_f.vo2max_l_min == pytest.approx(2.25, rel=0.10)
        assert wag_m.vo2max_l_min > wag_f.vo2max_l_min

    def test_al_shammari_2026_nonzero_po2_mito_reduces_wagner_vo2max(self) -> None:
        """Al-Shammari et al. (2026): exercise po2_mito 1-5 mmHg lowers VO2max."""
        exercise_state = PhysiologicalState(
            ph_plasma=7.22, pco2=48.0, temp_c=38.8, bpg_mm=4.95
        )
        vo2_by_pmito = [
            rbc.wagner_vo2max(
                cardiac_output_l_min=20.0,
                dmo2_ml_min_mmhg=70.0,
                po2_arterial=95.0,
                state=exercise_state,
                po2_mito=pmito,
                method="bohr",
            ).vo2max_l_min
            for pmito in (0.0, 1.0, 3.0, 5.0)
        ]
        # Strictly decreasing VO2max as intracellular PO2 sink rises from 0 to 5 mmHg
        assert all(math.isfinite(v) and v > 0.0 for v in vo2_by_pmito)
        assert vo2_by_pmito[0] > vo2_by_pmito[1] > vo2_by_pmito[2] > vo2_by_pmito[3]


class TestCapillaryOffloadingLiteratureEnvelope:
    """Envelope checks vs. Rabcuka (2025) tau_offload & Al-Shammari (2026) po2_mito."""

    def test_rabcuka_2025_tau_offload_conductance_envelope(self) -> None:
        """Rabcuka et al. (2025): tau_o2_offload 1.0 s (fresh) -> 1.28 s -> 1.66 s."""
        # Inverse scaling of effective diffusing conductance across empirical
        # single-cell offloading time constants (fresh 1.0 s, SOLX Day 42 1.28 s,
        # SAGM Day 42 1.66 s) at physiological capillary transit time 0.75 s
        k_fresh = 0.25  # (mL O2 / dL) / (s * mmHg)
        taus_s = (1.00, 1.28, 1.66)
        profiles = [
            rbc.simulate_capillary_offloading(
                po2_arterial=95.0,
                po2_tissue=5.0,  # Al-Shammari (2026) exercise upper bound
                transit_time_s=0.75,
                diffusing_conductance=k_fresh * (1.00 / tau),
                state=STANDARD_STATE,
                model="dash",
            )
            for tau in taus_s
        ]

        # Longer tau (slower offloading) monotonically impairs O2 unloading/extraction
        # and leaves higher end-capillary PO2
        assert (
            profiles[0].o2_unloaded_ml_dl
            > profiles[1].o2_unloaded_ml_dl
            > profiles[2].o2_unloaded_ml_dl
            > 0.0
        )
        assert (
            profiles[0].extraction_ratio
            > profiles[1].extraction_ratio
            > profiles[2].extraction_ratio
            > 0.0
        )
        assert (
            profiles[0].po2_mmhg[-1]
            < profiles[1].po2_mmhg[-1]
            < profiles[2].po2_mmhg[-1]
            < 95.0
        )
        for prof in profiles:
            assert np.all(np.isfinite(prof.po2_mmhg))
            assert np.all(prof.po2_mmhg >= 5.0 - 1e-6)
            assert np.all(prof.po2_mmhg <= 95.0 + 1e-6)

    @pytest.mark.parametrize("po2_mito_ex", [1.0, 3.0, 5.0])
    def test_coupled_capillary_exercise_sink_envelope(
        self, po2_mito_ex: float
    ) -> None:
        """Al-Shammari (2026): coupled Bohr-Haldane transit at po2_mito 1-5 mmHg."""
        res_bohr = rbc.simulate_coupled_capillary(
            po2_arterial=95.0,
            po2_tissue=po2_mito_ex,
            pco2_tissue=52.0,
            transit_time_s=0.75,
            o2_diffusing_conductance=0.25,
            state=STANDARD_STATE,
            bohr_effect=True,
            haldane_effect=True,
        )
        res_no_bohr = rbc.simulate_coupled_capillary(
            po2_arterial=95.0,
            po2_tissue=po2_mito_ex,
            pco2_tissue=52.0,
            transit_time_s=0.75,
            o2_diffusing_conductance=0.25,
            state=STANDARD_STATE,
            bohr_effect=False,
            haldane_effect=True,
        )

        # Profiles remain finite, strictly bounded, and show physiological gas exchange
        assert np.all(np.isfinite(res_bohr.po2_mmhg))
        assert np.all(np.isfinite(res_bohr.pco2_mmhg))
        assert np.all(np.isfinite(res_bohr.ph_plasma))
        assert res_bohr.po2_mmhg[0] == pytest.approx(95.0)
        assert res_bohr.po2_mmhg[-1] >= po2_mito_ex - 1e-6
        assert res_bohr.po2_mmhg[-1] < res_bohr.po2_mmhg[0]
        assert res_bohr.pco2_mmhg[-1] > res_bohr.pco2_mmhg[0]
        assert 0.0 < res_bohr.o2_extraction_ratio < 1.0
        assert res_bohr.co2_loaded_ml_dl > 0.0

        # In-transit dynamic Bohr effect enhances capillary O2 unloading across 1-5 mmHg
        assert res_bohr.o2_unloaded_ml_dl > res_no_bohr.o2_unloaded_ml_dl

    def test_lower_exercise_po2_tissue_increases_coupled_o2_unloading(self) -> None:
        """Exercise po2_tissue = 1.0 mmHg unloads more O2 than 5.0 mmHg."""
        res_1 = rbc.simulate_coupled_capillary(
            po2_arterial=95.0,
            po2_tissue=1.0,
            pco2_tissue=52.0,
            transit_time_s=0.75,
            o2_diffusing_conductance=0.25,
            state=STANDARD_STATE,
        )
        res_5 = rbc.simulate_coupled_capillary(
            po2_arterial=95.0,
            po2_tissue=5.0,
            pco2_tissue=52.0,
            transit_time_s=0.75,
            o2_diffusing_conductance=0.25,
            state=STANDARD_STATE,
        )
        assert res_1.o2_unloaded_ml_dl > res_5.o2_unloaded_ml_dl
        assert res_1.o2_extraction_ratio > res_5.o2_extraction_ratio
