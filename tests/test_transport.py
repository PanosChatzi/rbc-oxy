"""Unit tests for blood oxygen transport capacity, delivery, and extraction."""

from __future__ import annotations

import numpy as np
import pytest

import rbc_oxy as rbc


class TestOxygenTransport:
    def test_physiological_landmarks(self) -> None:
        # Arterial: PO2 = 100 mmHg, SO2 = 0.972, Hb = 15.0 g/dL
        dissolved_art = rbc.dissolved_oxygen(100.0)
        bound_art = rbc.bound_oxygen(0.972, hb_g_dl=15.0)
        cao2 = rbc.blood_oxygen_content(100.0, 0.972, hb_g_dl=15.0)
        assert isinstance(dissolved_art, float)
        assert isinstance(bound_art, float)
        assert isinstance(cao2, float)
        assert dissolved_art == pytest.approx(0.31, abs=1e-12)
        assert bound_art == pytest.approx(19.5372, abs=1e-12)
        assert cao2 == pytest.approx(19.8472, abs=1e-12)

        # Mixed venous: PO2 = 40 mmHg, SO2 = 0.75, Hb = 15.0 g/dL
        cvo2 = rbc.blood_oxygen_content(40.0, 0.75, hb_g_dl=15.0)
        assert cvo2 == pytest.approx(15.199, abs=1e-12)

        av_diff = rbc.arteriovenous_difference(cao2, cvo2)
        assert isinstance(av_diff, float)
        assert av_diff == pytest.approx(4.6482, abs=1e-12)

        # DO2 = 5.0 L/min * 19.8472 mL/dL * 10 dL/L = 992.36 mL/min
        do2 = rbc.oxygen_delivery(5.0, cao2)
        assert isinstance(do2, float)
        assert do2 == pytest.approx(992.36, abs=1e-10)

        # OER ~ 23.4%
        oer = rbc.oxygen_extraction_ratio(cao2, cvo2)
        oer_pct = rbc.oxygen_extraction_ratio(cao2, cvo2, as_percent=True)
        assert isinstance(oer, float)
        assert oer == pytest.approx(av_diff / cao2, rel=1e-12)
        assert oer_pct == pytest.approx(oer * 100.0, rel=1e-12)

    def test_dunn_and_dash_variants_and_percent_flag(self) -> None:
        cao2_dunn = rbc.blood_oxygen_content_dunn(100.0, 0.972, hb_g_dl=15.0)
        cao2_dunn_pct = rbc.blood_oxygen_content_dunn(
            100.0, 97.2, hb_g_dl=15.0, is_percent=True
        )
        assert isinstance(cao2_dunn, float)
        assert cao2_dunn == pytest.approx(cao2_dunn_pct, rel=1e-14)
        assert 20.0 < cao2_dunn < 21.0

        # Dash model in both mL/dL and mol/L
        dash_ml_dl = rbc.blood_oxygen_content_dash(100.0, 0.972)
        dash_mol_l = rbc.blood_oxygen_content_dash(100.0, 0.972, as_molar=True)
        assert isinstance(dash_ml_dl, float)
        assert isinstance(dash_mol_l, float)
        assert dash_ml_dl == pytest.approx(dash_mol_l * 22.256 * 100.0, rel=1e-12)
        assert 20.0 < dash_ml_dl < 21.0

        # is_percent consistency across bound_oxygen, blood_oxygen_content, dash
        assert rbc.bound_oxygen(97.2, is_percent=True) == pytest.approx(
            rbc.bound_oxygen(0.972), rel=1e-14
        )
        assert rbc.blood_oxygen_content(100.0, 97.2, is_percent=True) == pytest.approx(
            rbc.blood_oxygen_content(100.0, 0.972), rel=1e-14
        )
        assert rbc.blood_oxygen_content_dash(
            100.0, 97.2, is_percent=True
        ) == pytest.approx(dash_ml_dl, rel=1e-14)

    def test_state_and_kwarg_override(self) -> None:
        anemia = rbc.PhysiologicalState(hb_g_dl=10.0, hct=0.30, temp_c=38.0)
        assert rbc.bound_oxygen(0.97, state=anemia) == pytest.approx(
            rbc.bound_oxygen(0.97, hb_g_dl=10.0), rel=1e-14
        )
        assert rbc.blood_oxygen_content(100.0, 0.97, state=anemia) == pytest.approx(
            rbc.blood_oxygen_content(100.0, 0.97, hb_g_dl=10.0), rel=1e-14
        )
        assert rbc.blood_oxygen_content_dunn(
            100.0, 0.97, state=anemia
        ) == pytest.approx(
            rbc.blood_oxygen_content_dunn(100.0, 0.97, hb_g_dl=10.0), rel=1e-14
        )
        assert rbc.blood_oxygen_content_dash(
            100.0, 0.97, state=anemia
        ) == pytest.approx(
            rbc.blood_oxygen_content_dash(
                100.0, 0.97, hb_g_dl=10.0, hct=0.30, temp_c=38.0
            ),
            rel=1e-14,
        )
        # Explicit kwarg overrides state
        assert rbc.blood_oxygen_content_dash(
            100.0, 0.97, hb_g_dl=12.0, state=anemia
        ) == pytest.approx(
            rbc.blood_oxygen_content_dash(
                100.0, 0.97, hb_g_dl=12.0, hct=0.30, temp_c=38.0
            ),
            rel=1e-14,
        )

    def test_dyshemoglobin_state_capacity_scaling(self) -> None:
        dyshb_state = rbc.PhysiologicalState(
            hb_g_dl=15.0, f_methb=0.10, f_cohb=0.05
        )
        expected_func_hb = 15.0 * 0.85  # 12.75 g/dL

        assert rbc.bound_oxygen(0.97, state=dyshb_state) == pytest.approx(
            rbc.bound_oxygen(0.97, hb_g_dl=expected_func_hb), rel=1e-14
        )
        assert rbc.blood_oxygen_content(
            100.0, 0.97, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content(100.0, 0.97, hb_g_dl=expected_func_hb),
            rel=1e-14,
        )
        assert rbc.blood_oxygen_content_dunn(
            100.0, 0.97, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content_dunn(
                100.0, 0.97, hb_g_dl=expected_func_hb
            ),
            rel=1e-14,
        )
        assert rbc.blood_oxygen_content_dash(
            100.0, 0.97, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content_dash(
                100.0, 0.97, hb_g_dl=expected_func_hb
            ),
            rel=1e-14,
        )

        # Explicit hb_g_dl overrides state.functional_hb_g_dl directly
        assert rbc.bound_oxygen(
            0.97, hb_g_dl=15.0, state=dyshb_state
        ) == pytest.approx(rbc.bound_oxygen(0.97, hb_g_dl=15.0), rel=1e-14)
        assert rbc.blood_oxygen_content(
            100.0, 0.97, hb_g_dl=15.0, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content(100.0, 0.97, hb_g_dl=15.0), rel=1e-14
        )
        assert rbc.blood_oxygen_content_dunn(
            100.0, 0.97, hb_g_dl=15.0, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content_dunn(100.0, 0.97, hb_g_dl=15.0), rel=1e-14
        )
        assert rbc.blood_oxygen_content_dash(
            100.0, 0.97, hb_g_dl=15.0, state=dyshb_state
        ) == pytest.approx(
            rbc.blood_oxygen_content_dash(100.0, 0.97, hb_g_dl=15.0), rel=1e-14
        )

        # HbF remains functional O2-carrying hemoglobin
        fetal_state = rbc.PhysiologicalState(hb_g_dl=15.0, f_hbf=0.80)
        assert rbc.bound_oxygen(0.97, state=fetal_state) == pytest.approx(
            rbc.bound_oxygen(0.97, hb_g_dl=15.0), rel=1e-14
        )

    def test_vectorization_and_broadcasting(self) -> None:
        po2 = np.array([20.0, 40.0, 100.0])
        so2 = rbc.so2_dash(po2)
        co2 = rbc.blood_oxygen_content(po2, so2)
        assert isinstance(co2, np.ndarray)
        assert co2.dtype == np.float64
        assert co2.shape == (3,)
        assert np.all(np.diff(co2) > 0)

        # Broadcasting across Hb levels
        hbs = np.array([10.0, 15.0, 18.0])
        co2_hb = rbc.blood_oxygen_content(100.0, 0.972, hb_g_dl=hbs)
        assert isinstance(co2_hb, np.ndarray)
        assert np.all(np.diff(co2_hb) > 0)

        dunn_vec = rbc.blood_oxygen_content_dunn(po2, so2)
        dash_vec = rbc.blood_oxygen_content_dash(po2, so2)
        assert isinstance(dunn_vec, np.ndarray)
        assert isinstance(dash_vec, np.ndarray)

        do2_vec = rbc.oxygen_delivery(np.array([5.0, 10.0, 20.0]), 20.0)
        np.testing.assert_allclose(do2_vec, [1000.0, 2000.0, 4000.0])

        oer_vec = rbc.oxygen_extraction_ratio(20.0, np.array([15.0, 10.0, 5.0]))
        np.testing.assert_allclose(oer_vec, [0.25, 0.50, 0.75])

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            rbc.dissolved_oxygen(-1.0)
        with pytest.raises(ValueError):
            rbc.dissolved_oxygen(100.0, solubility=0.0)
        with pytest.raises(ValueError):
            rbc.bound_oxygen(1.1)
        with pytest.raises(ValueError):
            rbc.bound_oxygen(-0.1)
        with pytest.raises(ValueError):
            rbc.bound_oxygen(0.5, hb_g_dl=-1.0)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content(-10.0, 0.5)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content(100.0, 0.5, hufner=0.0)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content_dunn(100.0, 1.2)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content_dash(100.0, 0.95, hct=0.0)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content_dash(100.0, 0.95, hct=1.0)
        with pytest.raises(ValueError):
            rbc.blood_oxygen_content_dash(100.0, 0.95, water_rbc=0.0)
        with pytest.raises(ValueError):
            rbc.arteriovenous_difference(-1.0, 10.0)
        with pytest.raises(ValueError):
            rbc.oxygen_delivery(-5.0, 20.0)
        with pytest.raises(ValueError):
            rbc.oxygen_extraction_ratio(0.0, 0.0)
        with pytest.raises(ValueError):
            rbc.oxygen_extraction_ratio(15.0, 18.0)

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                rbc.dissolved_oxygen(non_finite)
            with pytest.raises(ValueError):
                rbc.bound_oxygen(non_finite)
            with pytest.raises(ValueError):
                rbc.bound_oxygen(0.5, hb_g_dl=non_finite)
            with pytest.raises(ValueError):
                rbc.blood_oxygen_content(non_finite, 0.5)
            with pytest.raises(ValueError):
                rbc.blood_oxygen_content_dunn(100.0, non_finite)
            with pytest.raises(ValueError):
                rbc.blood_oxygen_content_dash(100.0, 0.95, temp_c=non_finite)
            with pytest.raises(ValueError):
                rbc.arteriovenous_difference(non_finite, 10.0)
            with pytest.raises(ValueError):
                rbc.oxygen_delivery(non_finite, 20.0)
            with pytest.raises(ValueError):
                rbc.oxygen_extraction_ratio(20.0, non_finite)
