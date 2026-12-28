"""Automated tests for Phase 9 XRD, (h k l) plane slicing, and convex hull phase stability."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from src.crystal_basics import build_ideal_cubic_structure
from src.diffraction_and_planes import (
    build_xrd_plotly,
    compute_hkl_plane_geometry,
    compute_simulated_xrd,
    parse_experimental_xrd_csv,
)
from src.phase_stability import (
    analyze_convex_hull_stability,
    build_phase_diagram_plotly,
)
from src.visualization import build_3d_crystal_figure


def _mock_hull_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"material_id": "mp-1", "formula": "Fe", "chemsys": "Fe", "crystal_system": "Cubic", "formation_energy_ev_atom": 0.0, "energy_above_hull_ev_atom": 0.0},
            {"material_id": "mp-2", "formula": "Cr", "chemsys": "Cr", "crystal_system": "Cubic", "formation_energy_ev_atom": 0.0, "energy_above_hull_ev_atom": 0.0},
            {"material_id": "mp-3", "formula": "Ni", "chemsys": "Ni", "crystal_system": "Cubic", "formation_energy_ev_atom": 0.0, "energy_above_hull_ev_atom": 0.0},
            {"material_id": "mp-4", "formula": "FeNi3", "chemsys": "Fe-Ni", "crystal_system": "Cubic", "formation_energy_ev_atom": -0.10, "energy_above_hull_ev_atom": 0.0},
            {"material_id": "mp-5", "formula": "FeNi", "chemsys": "Fe-Ni", "crystal_system": "Tetragonal", "formation_energy_ev_atom": -0.09, "energy_above_hull_ev_atom": 0.0},
            {"material_id": "mp-6", "formula": "CrFe", "chemsys": "Cr-Fe", "crystal_system": "Tetragonal", "formation_energy_ev_atom": -0.04, "energy_above_hull_ev_atom": 0.0},
        ]
    )


def test_simulated_xrd_and_experimental_overlay() -> None:
    """Verify Cu Ka peaks for FCC Cu and idealised Phase 1 proxy handling."""
    cu = Structure(
        Lattice.cubic(3.61),
        ["Cu"] * 4,
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    )
    res = compute_simulated_xrd(cu, two_theta_min=15.0, two_theta_max=90.0)
    assert res.used_dummy_proxy is False
    assert not res.peaks_df.empty
    top_peak = res.peaks_df.sort_values("Intensity (%)", ascending=False).iloc[0]
    assert top_peak["Miller (hkl)"] == "(1 1 1)"
    assert top_peak["TwoTheta (deg)"] == pytest.approx(43.42, abs=0.3)

    # Idealised Phase 1 model with DummySpecies X0+ must simulate cleanly via Fe proxy
    ideal_bcc = build_ideal_cubic_structure("BCC", lattice_constant=4.0)
    ideal_xrd = compute_simulated_xrd(ideal_bcc)
    assert ideal_xrd.used_dummy_proxy is True
    assert not ideal_xrd.peaks_df.empty

    exp_csv = b"two_theta,intensity\n43.4,500\n50.6,230\n74.3,130\n"
    exp_df = parse_experimental_xrd_csv(exp_csv)
    assert exp_df["Intensity"].max() == pytest.approx(100.0)

    fig = build_xrd_plotly(res, exp_df=exp_df)
    assert len(fig.data) == 4  # profile + stems + markers + experimental trace


def test_hkl_plane_geometry_cubic_hexagonal_and_3d_overlay() -> None:
    """Verify exact d_hkl, polygon vertices, planar density, and 3D Mesh3d overlay."""
    cu = Structure(
        Lattice.cubic(3.61),
        ["Cu"] * 4,
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    )
    p111 = compute_hkl_plane_geometry(cu, hkl=(1, 1, 1))
    assert p111.d_hkl_ang == pytest.approx(3.61 / math.sqrt(3.0), rel=1e-6)
    assert len(p111.vertices_cart) == 3
    assert p111.atoms_on_plane == 3
    assert p111.polygon_area_ang2 > 5.0
    assert p111.planar_density_per_ang2 > 0.0

    # Hexagonal (0 0 1) plane d_hkl must equal c regardless of non-90 gamma angle
    hex_ti = Structure(
        Lattice.hexagonal(2.95, 4.68),
        ["Ti", "Ti"],
        [[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]],
    )
    p001 = compute_hkl_plane_geometry(hex_ti, hkl=(0, 0, 1))
    assert p001.d_hkl_ang == pytest.approx(4.68, rel=1e-6)
    assert len(p001.vertices_cart) == 4

    fig_3d = build_3d_crystal_figure(cu, hkl_plane=(1, 1, 1))
    assert any(trace.type == "mesh3d" for trace in fig_3d.data)


def test_convex_hull_binary_ternary_below_and_above_hull() -> None:
    """Verify convex hull math works cleanly whether custom Ef lies below or above hull."""
    cat = _mock_hull_catalog()

    # Binary Fe-Ni above hull (+0.08 eV/atom above -0.10 hull)
    bin_report = analyze_convex_hull_stability("FeNi3", predicted_ef_ev_atom=-0.02, catalog_df=cat)
    assert bin_report.num_elements == 2
    assert bin_report.hull_energy_ev_atom == pytest.approx(-0.10, abs=1e-6)
    assert bin_report.signed_e_above_hull_ev_atom == pytest.approx(0.08, abs=1e-6)
    assert not bin_report.decomposition_df.empty
    fig_bin = build_phase_diagram_plotly(bin_report)
    assert len(fig_bin.data) >= 2

    # Ternary Fe-Cr-Ni BELOW existing catalog hull (-0.25 eV/atom) must not raise ValueError
    ter_report = analyze_convex_hull_stability(
        {"Fe": 0.7, "Cr": 0.2, "Ni": 0.1},
        predicted_ef_ev_atom=-0.25,
        catalog_df=cat,
    )
    assert ter_report.num_elements == 3
    assert ter_report.signed_e_above_hull_ev_atom < 0.0
    fig_ter = build_phase_diagram_plotly(ter_report)
    assert any(trace.type == "scatterternary" for trace in fig_ter.data)

    # Quinary alloy fallback decomposition bar chart
    qui_report = analyze_convex_hull_stability("CoCrFeMnNi", predicted_ef_ev_atom=-0.12, catalog_df=cat)
    assert qui_report.num_elements == 5
    fig_qui = build_phase_diagram_plotly(qui_report)
    assert len(fig_qui.data) >= 1
