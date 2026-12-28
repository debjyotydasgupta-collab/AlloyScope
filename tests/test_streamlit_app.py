"""Unit and AppTest integration suite for Phase 5 Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from pymatgen.core import Lattice, Structure
from streamlit.testing.v1 import AppTest

from src.dashboard_helpers import (
    build_ideal_models_dataframe,
    build_property_scatter_plotly,
    compute_cutoff_neighbor_table,
    compute_pair_correlation_stats,
    dataframe_to_csv_bytes,
    filter_materials_dataframe,
    structure_to_cif_string,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "material_id": "mp-13",
                "formula": "Fe",
                "material_category": "Pure Metals",
                "spacegroup_symbol": "Im-3m",
                "crystal_system": "Cubic",
                "nearest_neighbor_distance_ang": 2.48,
                "mean_first_shell_cn": 8.0,
                "mean_hoppe_econ": 11.6,
                "calculated_density_g_cm3": 7.90,
                "energy_above_hull_ev_atom": 0.0,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 207.0,
                "shear_modulus_vrh_gpa": 67.5,
            },
            {
                "material_id": "mp-631",
                "formula": "TiC",
                "material_category": "Ceramics & Carbides",
                "spacegroup_symbol": "Fm-3m",
                "crystal_system": "Cubic",
                "nearest_neighbor_distance_ang": 2.17,
                "mean_first_shell_cn": 6.0,
                "mean_hoppe_econ": 6.04,
                "calculated_density_g_cm3": 4.89,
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
                "crystal_system": "Trigonal",
                "nearest_neighbor_distance_ang": 1.87,
                "mean_first_shell_cn": 4.8,
                "mean_hoppe_econ": 4.72,
                "calculated_density_g_cm3": 3.87,
                "energy_above_hull_ev_atom": 0.02,
                "band_gap_ev": 5.9,
                "is_metal": False,
                "bulk_modulus_vrh_gpa": 238.0,
                "shear_modulus_vrh_gpa": 152.0,
            },
        ]
    )


def test_filter_materials_dataframe_modes() -> None:
    """Verify category, crystal system, stability, metals, and text filtering."""
    df = _sample_df()

    assert len(filter_materials_dataframe(df, categories=[])) == 0
    assert len(filter_materials_dataframe(df, crystal_systems=["Trigonal"])) == 1
    assert len(filter_materials_dataframe(df, stability_only=True)) == 2
    assert len(filter_materials_dataframe(df, metals_only=True)) == 2
    assert len(filter_materials_dataframe(df, max_ehull=0.01)) == 2

    search_tic = filter_materials_dataframe(df, search_query="tic")
    assert list(search_tic["material_id"]) == ["mp-631"]


def test_cutoff_neighbor_table_and_exports() -> None:
    """Verify periodic cutoff table, CIF text export, and CSV bytes."""
    bcc_fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    nbrs_first = compute_cutoff_neighbor_table(bcc_fe, site_index=0, cutoff_ang=2.6)
    assert len(nbrs_first) == 8
    assert list(nbrs_first["Species"]) == ["Fe"] * 8

    nbrs_two_shells = compute_cutoff_neighbor_table(bcc_fe, site_index=0, cutoff_ang=3.0)
    assert len(nbrs_two_shells) == 14

    cif_str = structure_to_cif_string(bcc_fe)
    assert "_cell_length_a" in cif_str
    reloaded = Structure.from_str(cif_str, fmt="cif")
    assert reloaded.num_sites == 2

    csv_bytes = dataframe_to_csv_bytes(_sample_df())
    assert b"mp-631" in csv_bytes


def test_ideal_table_and_scatter_plotly() -> None:
    """Verify idealised benchmark table builder and Plotly scatter helper."""
    ideal_df = build_ideal_models_dataframe()
    assert len(ideal_df) == 3
    assert set(ideal_df["material_id"]) == {"Ideal_SC", "Ideal_BCC", "Ideal_FCC"}

    df = _sample_df()
    fig = build_property_scatter_plotly(
        df,
        x_col="nearest_neighbor_distance_ang",
        y_col="bulk_modulus_vrh_gpa",
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3

    n, pearson_r, spearman_rho = compute_pair_correlation_stats(
        df,
        "nearest_neighbor_distance_ang",
        "bulk_modulus_vrh_gpa",
    )
    assert n == 3
    assert pearson_r is not None and spearman_rho is not None


def test_streamlit_apptest_loads_and_interacts() -> None:
    """Run app.py via Streamlit AppTest and verify zero uncaught exceptions."""
    root = Path(__file__).resolve().parent.parent
    expected_rows = len(pd.read_csv(root / "data" / "processed" / "crystal_analysis_summary.csv"))
    app_path = root / "app.py"
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
    assert at.metric[0].value == str(expected_rows)

    # Filter by search query in Materials Project mode
    at.sidebar.text_input[0].set_value("mp-631").run()
    assert not at.exception
    assert at.metric[0].value == "1"

    # Clear query and switch to Idealised Models mode
    at.sidebar.text_input[0].set_value("").run()
    at.sidebar.radio[0].set_value("Idealised Models (Phase 1, a = 4.0 A)").run()
    assert not at.exception
    assert at.metric[0].value == "3"

    # Trigger Tab 6 Custom Alloy & Compound Designer prediction
    designer_btns = [b for b in at.button if b.key == "run_alloy_designer_btn"]
    assert len(designer_btns) == 1
    designer_btns[0].click().run()
    assert not at.exception
    assert any("Bulk Modulus K_VRH" == m.label for m in at.metric)
    assert any("Estimated ΔE_hull" == m.label for m in at.metric)

    # Toggle (h k l) plane overlay inside Tab 2
    hkl_checks = [cb for cb in at.checkbox if cb.key == "tab2_show_hkl"]
    assert len(hkl_checks) == 1
    hkl_checks[0].check().run()
    assert not at.exception
