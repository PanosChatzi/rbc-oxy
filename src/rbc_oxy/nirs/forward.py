"""Mechanistic CW-NIRS (Hb + Mb) optical-compartment forward model.

Combines microvascular hemoglobin saturation across arterial/capillary/venous
volume weights with intracellular skeletal-muscle myoglobin saturation into
heme-equivalent chromophore concentrations (``µM``; 4 hemes per Hb tetramer,
1 heme per Mb monomer) and tissue saturation index (``TSI%``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rbc_oxy.capillary.coupled import CoupledCapillaryResult
from rbc_oxy.capillary.cth import CTHResult
from rbc_oxy.capillary.kinetics import CapillaryProfileResult
from rbc_oxy.capillary.resistance import _validate_finite_scalar
from rbc_oxy.constants import STANDARD_HB_G_DL, PhysiologicalState
from rbc_oxy.nirs.myoglobin import (
    FIBER_TYPE_PRESETS,
    HB_MONOMER_MW_G_MOL,
    MYOGLOBIN_P50_MMHG,
    so2_myoglobin,
)

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))

FiberTypeName = Literal["type_i", "type_iia", "type_iibx", "mixed_vl"]


@dataclass(frozen=True)
class NIRSOpticalConfig:
    """Configuration for the coupled Hb + Mb CW-NIRS optical-compartment model.

    Attributes
    ----------
    arterial_weight : float, default=0.10
        Microvascular volume weight for arterial Hb (dimensionless in ``[0, 1]``).
    capillary_weight : float, default=0.20
        Microvascular volume weight for capillary Hb (dimensionless in ``[0, 1]``).
    venous_weight : float, default=0.70
        Microvascular volume weight for venous Hb (dimensionless in ``[0, 1]``).
    blood_volume_fraction : float, default=0.03
        Muscle blood volume fraction ``f_blood`` (dimensionless in ``(0, 1)``).
    microvascular_hct_ratio : float, default=0.70
        Fahraeus capillary-to-systemic hematocrit/Hb dilution ratio in ``(0, 1]``.
    fiber_type : {"type_i", "type_iia", "type_iibx", "mixed_vl"}, default="mixed_vl"
        Skeletal-muscle fiber-type preset for myoglobin concentration.
    mb_conc_um : float or None, default=None
        Optional explicit intracellular myoglobin concentration in ``µM``
        (must be >= 0; overrides ``fiber_type`` when provided).
    p50_mb_mmhg : float, default=5.3
        Myoglobin P50 in ``mmHg`` (must be > 0).
    hb_monomer_mw_g_mol : float, default=16115.0
        Hemoglobin monomer molecular weight (g / mol heme; must be > 0).
    """

    arterial_weight: float = 0.10
    capillary_weight: float = 0.20
    venous_weight: float = 0.70
    blood_volume_fraction: float = 0.03
    microvascular_hct_ratio: float = 0.70
    fiber_type: FiberTypeName = "mixed_vl"
    mb_conc_um: float | None = None
    p50_mb_mmhg: float = MYOGLOBIN_P50_MMHG
    hb_monomer_mw_g_mol: float = HB_MONOMER_MW_G_MOL

    def __post_init__(self) -> None:
        w_a = _validate_finite_scalar(
            "arterial_weight", self.arterial_weight, min_val=0.0, max_val=1.0
        )
        w_c = _validate_finite_scalar(
            "capillary_weight", self.capillary_weight, min_val=0.0, max_val=1.0
        )
        w_v = _validate_finite_scalar(
            "venous_weight", self.venous_weight, min_val=0.0, max_val=1.0
        )
        if not math.isclose(w_a + w_c + w_v, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "arterial_weight + capillary_weight + venous_weight must equal 1.0, "
                f"got {w_a + w_c + w_v}."
            )
        f_b = _validate_finite_scalar(
            "blood_volume_fraction",
            self.blood_volume_fraction,
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        if f_b >= 1.0:
            raise ValueError(
                f"blood_volume_fraction must be strictly < 1.0, got {f_b}."
            )
        _validate_finite_scalar(
            "microvascular_hct_ratio",
            self.microvascular_hct_ratio,
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        if self.fiber_type not in FIBER_TYPE_PRESETS:
            raise ValueError(
                f"Unknown fiber_type {self.fiber_type!r}; choose from "
                f"{sorted(FIBER_TYPE_PRESETS)}."
            )
        if self.mb_conc_um is not None:
            _validate_finite_scalar("mb_conc_um", self.mb_conc_um, min_val=0.0)
        _validate_finite_scalar(
            "p50_mb_mmhg", self.p50_mb_mmhg, min_val=0.0, strict_min=True
        )
        _validate_finite_scalar(
            "hb_monomer_mw_g_mol",
            self.hb_monomer_mw_g_mol,
            min_val=0.0,
            strict_min=True,
        )

    @property
    def resolved_mb_conc_um(self) -> float:
        """Resolved intracellular myoglobin concentration in ``µM``."""
        if self.mb_conc_um is not None:
            return float(self.mb_conc_um)
        return float(FIBER_TYPE_PRESETS[self.fiber_type].mb_conc_um)


@dataclass(frozen=True)
class NIRSForwardResult:
    """CW-NIRS optical-compartment output bundle (heme-equivalent concentrations).

    All chromophore concentrations are expressed in ``µM`` heme-equivalent
    in interrogated muscle volume (4 hemes per Hb tetramer, 1 heme per Mb monomer).

    Attributes
    ----------
    tsi_pct : float
        Tissue Saturation Index ``100 * o2_heme_um / total_heme_um`` in ``%``.
    o2hb_um : float
        Oxygenated hemoglobin heme concentration in ``µM`` (scaled by optically
        active functional Hb when ``state`` carries dyshemoglobins).
    hhb_um : float
        Deoxygenated hemoglobin heme concentration in ``µM`` (scaled by
        optically active functional Hb when ``state`` carries dyshemoglobins).
    thb_um : float
        Optically active (functional oxy + deoxy) hemoglobin heme concentration
        in ``µM`` (excludes non-O2-binding MetHb/COHb when ``state`` carries
        dyshemoglobins; identical to total Hb when ``f_methb = f_cohb = 0``).
    o2mb_um : float
        Oxygenated myoglobin heme concentration in ``µM``.
    hmb_um : float
        Deoxygenated myoglobin heme concentration in ``µM``.
    tmb_um : float
        Total myoglobin heme concentration in ``µM``.
    o2_heme_um : float
        Combined oxygenated heme ``o2hb_um + o2mb_um`` in ``µM``.
    deoxy_heme_um : float
        Combined deoxygenated heme ``hhb_um + hmb_um`` (CW-NIRS ``HHb+HMb``)
        in ``µM``.
    total_heme_um : float
        Combined total heme ``thb_um + tmb_um`` in ``µM``.
    so2_hb : float
        Optically weighted microvascular hemoglobin saturation (fraction ``[0, 1]``).
    so2_mb : float
        Myoglobin oxygen saturation at ``po2_tissue_mmhg`` (fraction ``[0, 1]``).
    hb_signal_fraction : float
        Hemoglobin share ``thb_um / total_heme_um`` of total NIRS heme signal
        (dimensionless in ``[0, 1]``).
    mb_signal_fraction : float
        Myoglobin share ``tmb_um / total_heme_um`` of total NIRS heme signal
        (dimensionless in ``[0, 1]``).
    hb_deoxy_fraction : float
        Hemoglobin share ``hhb_um / deoxy_heme_um`` of deoxygenated NIRS signal
        (dimensionless in ``[0, 1]``; ``0.0`` if ``deoxy_heme_um == 0.0``).
    mb_deoxy_fraction : float
        Myoglobin share ``hmb_um / deoxy_heme_um`` of deoxygenated NIRS signal
        (dimensionless in ``[0, 1]``; ``0.0`` if ``deoxy_heme_um == 0.0``).
    po2_tissue_mmhg : float
        Intracellular tissue oxygen partial pressure in ``mmHg``.
    """

    tsi_pct: float
    o2hb_um: float
    hhb_um: float
    thb_um: float
    o2mb_um: float
    hmb_um: float
    tmb_um: float
    o2_heme_um: float
    deoxy_heme_um: float
    total_heme_um: float
    so2_hb: float
    so2_mb: float
    hb_signal_fraction: float
    mb_signal_fraction: float
    hb_deoxy_fraction: float
    mb_deoxy_fraction: float
    po2_tissue_mmhg: float


def _tissue_hb_heme_um(
    hb_g_dl: float,
    cfg: NIRSOpticalConfig,
) -> float:
    """Convert systemic ``hb_g_dl`` (g/dL) to tissue Hb heme in ``µM``.

    Callers supplying a :class:`~rbc_oxy.constants.PhysiologicalState` pass
    ``state.functional_hb_g_dl`` so that only optically active, O2-capable
    hemoglobin (excluding non-O2-binding MetHb and COHb) enters the
    two-chromophore oxy/deoxy Hb heme pool (identical to ``state.hb_g_dl``
    when ``f_methb = f_cohb = 0``).
    """
    blood_heme_um = ((10.0 * hb_g_dl) / cfg.hb_monomer_mw_g_mol) * 1.0e6
    return float(
        cfg.blood_volume_fraction * cfg.microvascular_hct_ratio * blood_heme_um
    )


def _tissue_mb_heme_um(cfg: NIRSOpticalConfig) -> float:
    """Convert intracellular Mb concentration (``µM``) to tissue Mb heme in ``µM``."""
    return float((1.0 - cfg.blood_volume_fraction) * cfg.resolved_mb_conc_um)


def predict_nirs_from_saturations(
    so2_hb: float,
    po2_tissue: float,
    *,
    hb_g_dl: float | None = None,
    state: PhysiologicalState | None = None,
    config: NIRSOpticalConfig | None = None,
) -> NIRSForwardResult:
    """Compute CW-NIRS Hb + Mb optical metrics from microvascular SO2 and tissue PO2.

    Parameters
    ----------
    so2_hb : float
        Optically weighted microvascular hemoglobin saturation (fraction ``[0, 1]``).
    po2_tissue : float
        Intracellular skeletal-muscle tissue PO2 in ``mmHg`` (must be >= 0).
    hb_g_dl : float, optional
        Optically active systemic hemoglobin concentration in ``g/dL``. When
        ``None`` and ``state`` is provided, defaults to
        ``state.functional_hb_g_dl`` (``state.hb_g_dl * (1 - f_cohb - f_methb)``),
        excluding non-O2-binding dyshemoglobins (MetHb, COHb) from the
        reversible oxy/deoxy Hb heme pool (identical to total ``state.hb_g_dl``
        when ``f_methb = f_cohb = 0``). Passing ``hb_g_dl`` explicitly uses its
        value directly without additional dyshemoglobin scaling. Defaults to
        ``15.0 g/dL`` when both ``hb_g_dl`` and ``state`` are ``None``.
    state : PhysiologicalState, optional
        Optional physiological state providing default optically active
        functional Hb (``state.functional_hb_g_dl``).
    config : NIRSOpticalConfig, optional
        Optical compartment configuration (defaults to ``NIRSOpticalConfig()``).

    Returns
    -------
    NIRSForwardResult
        Frozen dataclass containing ``TSI%``, Hb/Mb heme chromophores in ``µM``,
        and relative Hb vs. Mb signal fractions.
    """
    s_hb = _validate_finite_scalar("so2_hb", so2_hb, min_val=0.0, max_val=1.0)
    p_tis = _validate_finite_scalar("po2_tissue", po2_tissue, min_val=0.0)
    cfg = NIRSOpticalConfig() if config is None else config
    if not isinstance(cfg, NIRSOpticalConfig):
        raise ValueError("config must be a NIRSOpticalConfig instance or None.")

    hb_val = (
        (state.functional_hb_g_dl if state is not None else STANDARD_HB_G_DL)
        if hb_g_dl is None
        else hb_g_dl
    )
    hb_eff = _validate_finite_scalar("hb_g_dl", hb_val, min_val=0.0)

    thb_um = _tissue_hb_heme_um(hb_eff, cfg)
    tmb_um = _tissue_mb_heme_um(cfg)
    s_mb = float(so2_myoglobin(p_tis, p50_mb=cfg.p50_mb_mmhg))

    o2hb_um = thb_um * s_hb
    hhb_um = thb_um * (1.0 - s_hb)
    o2mb_um = tmb_um * s_mb
    hmb_um = tmb_um * (1.0 - s_mb)

    o2_heme_um = o2hb_um + o2mb_um
    deoxy_heme_um = hhb_um + hmb_um
    total_heme_um = thb_um + tmb_um

    tsi_pct = 100.0 * o2_heme_um / total_heme_um if total_heme_um > 0.0 else 0.0
    hb_sig_frac = thb_um / total_heme_um if total_heme_um > 0.0 else 0.0
    mb_sig_frac = tmb_um / total_heme_um if total_heme_um > 0.0 else 0.0
    hb_deoxy_frac = hhb_um / deoxy_heme_um if deoxy_heme_um > 0.0 else 0.0
    mb_deoxy_frac = hmb_um / deoxy_heme_um if deoxy_heme_um > 0.0 else 0.0

    return NIRSForwardResult(
        tsi_pct=float(tsi_pct),
        o2hb_um=float(o2hb_um),
        hhb_um=float(hhb_um),
        thb_um=float(thb_um),
        o2mb_um=float(o2mb_um),
        hmb_um=float(hmb_um),
        tmb_um=float(tmb_um),
        o2_heme_um=float(o2_heme_um),
        deoxy_heme_um=float(deoxy_heme_um),
        total_heme_um=float(total_heme_um),
        so2_hb=float(s_hb),
        so2_mb=float(s_mb),
        hb_signal_fraction=float(hb_sig_frac),
        mb_signal_fraction=float(mb_sig_frac),
        hb_deoxy_fraction=float(hb_deoxy_frac),
        mb_deoxy_fraction=float(mb_deoxy_frac),
        po2_tissue_mmhg=float(p_tis),
    )


def predict_nirs_from_capillary(
    result: CapillaryProfileResult | CoupledCapillaryResult | CTHResult,
    *,
    po2_tissue: float | None = None,
    state: PhysiologicalState | None = None,
    hb_g_dl: float | None = None,
    config: NIRSOpticalConfig | None = None,
) -> NIRSForwardResult:
    """Map a flowing capillary or CTH simulation result into CW-NIRS signals.

    Computes the optical Hb saturation as:

    .. math::

        S_{\\text{O}_2,\\text{Hb}} =
        w_a S_{a\\text{O}_2} + w_c \\bar{S}_{\\text{cap,O}_2} + w_v S_{v\\text{O}_2}

    combined with skeletal-muscle myoglobin saturation evaluated at ``po2_tissue``.

    Parameters
    ----------
    result : CapillaryProfileResult, CoupledCapillaryResult, or CTHResult
        Output object from ``simulate_capillary_offloading``,
        ``simulate_coupled_capillary``, or ``simulate_cth``.
    po2_tissue : float, optional
        Intracellular skeletal-muscle tissue PO2 in ``mmHg`` (defaults to the
        outlet/mixed-venous PO2 of ``result`` when omitted).
    state : PhysiologicalState, optional
        Optional physiological state providing default optically active
        functional Hb (``state.functional_hb_g_dl``; excludes non-O2-binding
        MetHb/COHb and equals total ``state.hb_g_dl`` when
        ``f_methb = f_cohb = 0``).
    hb_g_dl : float, optional
        Explicit optically active systemic hemoglobin concentration in ``g/dL``
        (overrides ``state.functional_hb_g_dl`` without additional
        dyshemoglobin scaling).
    config : NIRSOpticalConfig, optional
        Optical compartment configuration.

    Returns
    -------
    NIRSForwardResult
        Frozen CW-NIRS optical chromophore and TSI% result bundle.
    """
    cfg = NIRSOpticalConfig() if config is None else config
    if not isinstance(cfg, NIRSOpticalConfig):
        raise ValueError("config must be a NIRSOpticalConfig instance or None.")

    if isinstance(result, CTHResult):
        s_art = float(result.arterial_so2)
        s_cap = float(result.mean_capillary_so2)
        s_ven = float(result.sv_o2)
        default_p_tis = float(result.pv_o2_mmhg)
    elif isinstance(result, (CapillaryProfileResult, CoupledCapillaryResult)):
        s_art = float(result.so2[0])
        s_cap = float(_trapezoid(result.so2, result.fractional_distance))
        s_ven = float(result.so2[-1])
        default_p_tis = float(result.po2_mmhg[-1])
    else:
        raise TypeError(
            "result must be a CapillaryProfileResult, CoupledCapillaryResult, "
            f"or CTHResult, got {type(result).__name__}."
        )

    p_tis = default_p_tis if po2_tissue is None else po2_tissue
    so2_hb = (
        cfg.arterial_weight * s_art
        + cfg.capillary_weight * s_cap
        + cfg.venous_weight * s_ven
    )
    so2_hb = min(max(float(so2_hb), 0.0), 1.0)
    return predict_nirs_from_saturations(
        so2_hb=so2_hb,
        po2_tissue=p_tis,
        hb_g_dl=hb_g_dl,
        state=state,
        config=cfg,
    )


__all__ = [
    "FiberTypeName",
    "NIRSOpticalConfig",
    "NIRSForwardResult",
    "predict_nirs_from_saturations",
    "predict_nirs_from_capillary",
]
