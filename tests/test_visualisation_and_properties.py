"""Automated pytest suite for AlloyScope Phase 4 visualisation and property analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pymatgen.core import Lattice, Structure

matplotlib.use("Agg")

from src.property_analysis import (
    add_derived_mechanical_ratios,
    compare_materials,
    compute_structure_property_correlations,
    export_phase4_tables,
    export_structure_cif,
    export_table_csv,
    format_side_by_side_comparison,
    summarize_by_category,
)
from src.visualization import (
    build_3d_crystal_figure,
    generate_all_static_figures,
)


def _sample_analysis_df() -> pd.DataFrame:
    """Create a synthetic in-memory DataFrame for testing Phase 4 analytics."""
    return pd.DataFrame(
        [
            {
                "material_id": "mp-13",
                "formula": "Fe",
                "material_category": "Pure Metals",
                "spacegroup_symbol": "Im-3m",
                "spacegroup_number": 229,
                "crystal_system": "Cubic",
                "bravais_lattice": "Body-Centred Cubic (cI)",
                "num_sites_unit_cell": 2,
                "calculated_density_g_cm3": 7.90,
                "volume_per_atom_ang3": 11.73,
                "atomic_number_density_per_ang3": 0.085,
                "nearest_neighbor_distance_ang": 2.48,
                "mean_first_shell_cn": 8.0,
                "mean_hoppe_econ": 11.6,
                "hard_sphere_apf": 0.680,
                "formation_energy_ev_atom": 0.0,
                "energy_above_hull_ev_atom": 0.0,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 207.0,
                "shear_modulus_vrh_gpa": 67.5,
            },
            {
                "material_id": "mp-134",
                "formula": "Al",
                "material_category": "Pure Metals",
                "spacegroup_symbol": "Fm-3m",
                "spacegroup_number": 225,
                "crystal_system": "Cubic",
                "bravais_lattice": "Face-Centred Cubic (cF)",
                "num_sites_unit_cell": 1,
                "calculated_density_g_cm3": 2.72,
                "volume_per_atom_ang3": 16.47,
                "atomic_number_density_per_ang3": 0.061,
                "nearest_neighbor_distance_ang": 2.86,
                "mean_first_shell_cn": 12.0,
                "mean_hoppe_econ": 12.0,
                "hard_sphere_apf": 0.740,
                "formation_energy_ev_atom": 0.0,
                "energy_above_hull_ev_atom": 0.0,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 76.9,
                "shear_modulus_vrh_gpa": -14.0,  # Negative DFT shear noise must yield NaN K/G
            },
            {
                "material_id": "mp-631",
                "formula": "TiC",
                "material_category": "Ceramics & Carbides",
                "spacegroup_symbol": "Fm-3m",
                "spacegroup_number": 225,
                "crystal_system": "Cubic",
                "bravais_lattice": "Face-Centred Cubic (cF)",
                "num_sites_unit_cell": 2,
                "calculated_density_g_cm3": 4.89,
                "volume_per_atom_ang3": 10.16,
                "atomic_number_density_per_ang3": 0.098,
                "nearest_neighbor_distance_ang": 2.17,
                "mean_first_shell_cn": 6.0,
                "mean_hoppe_econ": 6.04,
                "hard_sphere_apf": np.nan,
                "formation_energy_ev_atom": -0.89,
                "energy_above_hull_ev_atom": 0.0,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 250.0,
                "shear_modulus_vrh_gpa": 180.0,
            },
            {
                "material_id": "mp-1143",
                "formula": "Al2O3",
                "material_category": "Ceramics & Oxides",
                "spacegroup_symbol": "R-3c",
                "spacegroup_number": 167,
                "crystal_system": "Trigonal",
                "bravais_lattice": "Rhombohedral (hR)",
                "num_sites_unit_cell": 10,
                "calculated_density_g_cm3": 3.87,
                "volume_per_atom_ang3": 8.74,
                "atomic_number_density_per_ang3": 0.114,
                "nearest_neighbor_distance_ang": 1.87,
                "mean_first_shell_cn": 4.8,
                "mean_hoppe_econ": 4.72,
                "hard_sphere_apf": np.nan,
                "formation_energy_ev_atom": -3.20,
                "energy_above_hull_ev_atom": 0.0,
                "band_gap_ev": 5.9,
                "is_metal": False,
                "bulk_modulus_vrh_gpa": 238.0,
                "shear_modulus_vrh_gpa": 152.0,
            },
        ]
    )


def test_mechanical_ratios_and_category_summary() -> None:
    """Verify Pugh K/G ratio handling and category summary aggregation."""
    df = _sample_analysis_df()
    enriched = add_derived_mechanical_ratios(df)

    fe_ratio = enriched.loc[enriched["material_id"] == "mp-13", "pugh_k_over_g_ratio"].iloc[0]
    al_ratio = enriched.loc[enriched["material_id"] == "mp-134", "pugh_k_over_g_ratio"].iloc[0]
    assert fe_ratio == pytest.approx(207.0 / 67.5)
    assert pd.isna(al_ratio)

    summary = summarize_by_category(df)
    assert len(summary) == 3
    metals_row = summary.loc[summary["material_category"] == "Pure Metals"].iloc[0]
    assert int(metals_row["material_count"]) == 2
    assert metals_row["mean_first_shell_cn"] == pytest.approx(10.0)


def test_correlations_and_multi_material_comparison() -> None:
    """Verify correlation table computation and ordered material comparison."""
    df = _sample_analysis_df()
    corr_df = compute_structure_property_correlations(df)
    assert not corr_df.empty
    assert {"pearson_r", "spearman_rho", "sample_count"}.issubset(corr_df.columns)

    comp = compare_materials(df, ["mp-1143", "mp-13"])
    assert list(comp["material_id"]) == ["mp-1143", "mp-13"]

    side_by_side = format_side_by_side_comparison(comp)
    assert list(side_by_side.columns) == ["mp-1143 (Al2O3)", "mp-13 (Fe)"]

    with pytest.raises(ValueError, match="not found"):
        compare_materials(df, ["mp-does-not-exist"])


def test_csv_and_cif_exports(tmp_path: Path) -> None:
    """Verify Phase 4 CSV tables and CIF structures export and reload cleanly."""
    df = _sample_analysis_df()
    src_csv = tmp_path / "crystal_analysis_summary.csv"
    df.to_csv(src_csv, index=False)

    tables_dir = tmp_path / "tables"
    exported = export_phase4_tables(
        csv_path=src_csv,
        tables_dir=tables_dir,
        benchmark_ids=("mp-13", "mp-631"),
    )
    assert set(exported.keys()) == {
        "category_summary",
        "structure_property_correlations",
        "benchmark_comparison",
    }
    for path in exported.values():
        assert path.exists() and path.stat().st_size > 0

    custom_csv = export_table_csv(df, "custom.csv", output_dir=tables_dir)
    assert custom_csv.exists()

    fe_struct = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cif_path = export_structure_cif(fe_struct, "fe_export", output_dir=tables_dir)
    assert cif_path.exists()
    reloaded = Structure.from_file(cif_path)
    assert reloaded.volume == pytest.approx(fe_struct.volume, rel=1e-4)


def test_generate_static_matplotlib_figures(tmp_path: Path) -> None:
    """Verify all four Phase 4 Matplotlib figures generate valid non-empty PNGs."""
    df = _sample_analysis_df()
    fig_paths = generate_all_static_figures(df, figures_dir=tmp_path / "figures")
    plt.close("all")

    assert len(fig_paths) == 4
    for path in fig_paths.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 5_000


def test_build_3d_plotly_crystal_figure(tmp_path: Path) -> None:
    """Verify 3D Plotly unit cell, supercell, CN colouring, and HTML export."""
    tic = Structure(
        Lattice.cubic(4.33),
        ["Ti", "C"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    # Build primitive-like FCC TiC (or simple CsCl-like binary) and expand 2x2x2
    fig_species = build_3d_crystal_figure(
        structure=tic,
        supercell=(2, 2, 2),
        color_by="species",
        html_output_path=tmp_path / "tic_2x2x2.html",
    )
    assert isinstance(fig_species, go.Figure)
    assert (tmp_path / "tic_2x2x2.html").exists()
    trace_names = [trace.name for trace in fig_species.data]
    assert "Cell Boundary" in trace_names
    assert "Species: Ti" in trace_names
    assert "Species: C" in trace_names

    fig_cn = build_3d_crystal_figure(
        structure=tic,
        supercell=(1, 1, 1),
        color_by="coordination",
        show_bonds=True,
    )
    assert isinstance(fig_cn, go.Figure)
    assert any(trace.name == "Sites (CN)" for trace in fig_cn.data)

    with pytest.raises(ValueError, match="species"):
        build_3d_crystal_figure(tic, color_by="invalid_mode")

    with pytest.raises(ValueError, match="supercell"):
        build_3d_crystal_figure(tic, supercell=(0, 1, 1))
