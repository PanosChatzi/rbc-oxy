"""Unit tests for alveolar gas equation, altitude pressure, and H2O vapor."""

from __future__ import annotations

import numpy as np
import pytest

from rbc_oxy.transport.alveolar import (
    SEA_LEVEL_PRESSURE_MMHG,
    STANDARD_FIO2,
    STANDARD_RER,
    WATER_VAPOR_PRESSURE_37C_MMHG,
    alveolar_po2,
    arterial_po2_from_alveolar,
    barometric_pressure_altitude,
    water_vapor_pressure,
)

NON_FINITE = (float("nan"), float("inf"), float("-inf"))


class TestBarometricAndVaporPressure:
    """Verify West (1996), ISA altitude pressure, and Antoine H2O vapor."""

    def test_altitude_pressure_landmarks_and_monotonicity(self) -> None:
        assert SEA_LEVEL_PRESSURE_MMHG == 760.0
        assert WATER_VAPOR_PRESSURE_37C_MMHG == 47.0
        assert STANDARD_FIO2 == 0.2093
        assert STANDARD_RER == 0.80

        pb_sea = barometric_pressure_altitude(0.0)
        pb_2500 = barometric_pressure_altitude(2500.0)
        pb_5300 = barometric_pressure_altitude(5300.0)
        pb_everest_west = barometric_pressure_altitude(8848.0, model="west")
        pb_everest_isa = barometric_pressure_altitude(8848.0, model="isa")

        assert type(pb_sea) is float
        assert type(pb_everest_west) is float
        assert type(pb_everest_isa) is float

        assert pb_sea == pytest.approx(760.0, rel=1e-14)
        assert pb_2500 == pytest.approx(570.2, abs=0.5)
        assert pb_5300 == pytest.approx(404.3, abs=0.5)
        assert pb_everest_west == pytest.approx(252.8, abs=0.5)
        assert pb_everest_isa == pytest.approx(236.2, abs=0.5)
        assert pb_everest_west > pb_everest_isa

        # Monotonic decrease with altitude across both models
        altitudes = np.array([-200.0, 0.0, 1500.0, 3000.0, 5300.0, 8848.0, 10000.0])
        for model in ("west", "isa"):
            pbs = barometric_pressure_altitude(altitudes, model=model)
            assert isinstance(pbs, np.ndarray)
            assert pbs.dtype == np.float64
            assert np.all(np.diff(pbs) < 0.0)

        # Custom p0 scaling
        assert barometric_pressure_altitude(0.0, p0_mmhg=750.0) == pytest.approx(
            750.0, rel=1e-14
        )

    def test_water_vapor_pressure_antoine(self) -> None:
        ph2o_37 = water_vapor_pressure(37.0)
        assert type(ph2o_37) is float
        assert ph2o_37 == pytest.approx(46.95, abs=0.1)

        temps = np.array([20.0, 30.0, 37.0, 40.0, 50.0])
        ph2o_vec = water_vapor_pressure(temps)
        assert isinstance(ph2o_vec, np.ndarray)
        assert ph2o_vec.dtype == np.float64
        assert np.all(np.diff(ph2o_vec) > 0.0)


class TestAlveolarAndArterialPO2:
    """Verify exact vs simplified alveolar gas equation and A-a gradient."""

    def test_alveolar_po2_exact_vs_simplified_and_rer_unity(self) -> None:
        pao2_exact = alveolar_po2()
        pao2_simp = alveolar_po2(exact_form=False)

        assert type(pao2_exact) is float
        assert type(pao2_simp) is float
        assert pao2_exact == pytest.approx(101.32, abs=0.05)
        assert pao2_simp == pytest.approx(99.23, abs=0.05)
        assert pao2_exact > pao2_simp

        # Exact equality when RER == 1.0
        assert alveolar_po2(rer=1.0, exact_form=True) == pytest.approx(
            alveolar_po2(rer=1.0, exact_form=False), rel=1e-14
        )

    def test_hyperoxia_altitude_hypoxia_and_clip_zero(self) -> None:
        # 100% O2 breathing at sea level: 1.0 * (760 - 47) - 40/0.8 * (1 - 1*(1-0.8))
        pao2_hyper = alveolar_po2(fio2=1.0)
        assert pao2_hyper == pytest.approx(673.0, abs=0.1)

        # Altitude hypoxia (Everest summit West pressure ~252.8 mmHg, PaCO2=10 mmHg)
        pb_everest = barometric_pressure_altitude(8848.0, model="west")
        pao2_everest = alveolar_po2(
            barometric_pressure_mmhg=pb_everest, paco2_mmhg=10.0
        )
        assert 28.0 < pao2_everest < 35.0

        # Severe hypoventilation/hypoxia can go negative unless clip_zero=True
        pao2_neg = alveolar_po2(
            fio2=0.10, barometric_pressure_mmhg=300.0, paco2_mmhg=50.0
        )
        pao2_clipped = alveolar_po2(
            fio2=0.10,
            barometric_pressure_mmhg=300.0,
            paco2_mmhg=50.0,
            clip_zero=True,
        )
        assert pao2_neg < 0.0
        assert pao2_clipped == 0.0

    def test_arterial_po2_from_alveolar(self) -> None:
        pao2_art = arterial_po2_from_alveolar(101.32, aa_gradient_mmhg=5.0)
        assert type(pao2_art) is float
        assert pao2_art == pytest.approx(96.32, rel=1e-14)

        # Floored at 0.0 when A-a gradient exceeds PAO2
        assert arterial_po2_from_alveolar(10.0, aa_gradient_mmhg=25.0) == 0.0


class TestVectorizationBroadcastingAndValidation:
    """Verify array broadcasting, immutability, and ValueError guards."""

    def test_broadcasting_and_non_mutation(self) -> None:
        fio2_col = np.array([[0.21], [0.40], [1.0]])
        pb_row = np.array([[500.0, 760.0]])
        fio2_orig = fio2_col.copy()
        pb_orig = pb_row.copy()

        pao2_2d = alveolar_po2(fio2=fio2_col, barometric_pressure_mmhg=pb_row)
        assert isinstance(pao2_2d, np.ndarray)
        assert pao2_2d.dtype == np.float64
        assert pao2_2d.shape == (3, 2)

        art_2d = arterial_po2_from_alveolar(pao2_2d, aa_gradient_mmhg=5.0)
        assert isinstance(art_2d, np.ndarray)
        assert art_2d.dtype == np.float64
        assert art_2d.shape == (3, 2)

        np.testing.assert_array_equal(fio2_col, fio2_orig)
        np.testing.assert_array_equal(pb_row, pb_orig)

    def test_domain_and_non_finite_validation(self) -> None:
        with pytest.raises(ValueError):
            barometric_pressure_altitude(0.0, model="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            barometric_pressure_altitude(-501.0)
        with pytest.raises(ValueError):
            barometric_pressure_altitude(11001.0)
        with pytest.raises(ValueError):
            barometric_pressure_altitude(0.0, p0_mmhg=0.0)
        with pytest.raises(ValueError):
            water_vapor_pressure(0.0)
        with pytest.raises(ValueError):
            water_vapor_pressure(60.0)
        with pytest.raises(ValueError):
            alveolar_po2(fio2=-0.01)
        with pytest.raises(ValueError):
            alveolar_po2(fio2=1.01)
        with pytest.raises(ValueError):
            alveolar_po2(barometric_pressure_mmhg=47.0, ph2o_mmhg=47.0)
        with pytest.raises(ValueError):
            alveolar_po2(barometric_pressure_mmhg=40.0, ph2o_mmhg=47.0)
        with pytest.raises(ValueError):
            alveolar_po2(paco2_mmhg=-1.0)
        with pytest.raises(ValueError):
            alveolar_po2(rer=0.0)
        with pytest.raises(ValueError):
            alveolar_po2(ph2o_mmhg=-1.0)
        with pytest.raises(ValueError):
            arterial_po2_from_alveolar(-1.0)
        with pytest.raises(ValueError):
            arterial_po2_from_alveolar(100.0, aa_gradient_mmhg=-1.0)

        for bad in NON_FINITE:
            with pytest.raises(ValueError):
                barometric_pressure_altitude(bad)
            with pytest.raises(ValueError):
                barometric_pressure_altitude(0.0, p0_mmhg=bad)
            with pytest.raises(ValueError):
                water_vapor_pressure(bad)
            with pytest.raises(ValueError):
                alveolar_po2(fio2=bad)
            with pytest.raises(ValueError):
                alveolar_po2(barometric_pressure_mmhg=bad)
            with pytest.raises(ValueError):
                alveolar_po2(paco2_mmhg=bad)
            with pytest.raises(ValueError):
                alveolar_po2(rer=bad)
            with pytest.raises(ValueError):
                alveolar_po2(ph2o_mmhg=bad)
            with pytest.raises(ValueError):
                arterial_po2_from_alveolar(bad)
            with pytest.raises(ValueError):
                arterial_po2_from_alveolar(100.0, aa_gradient_mmhg=bad)
