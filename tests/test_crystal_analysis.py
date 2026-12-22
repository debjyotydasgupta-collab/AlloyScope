"""Automated pytest suite for AlloyScope Phase 3 crystal structure analysis."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from src.crystal_analysis import (
    analyze_crystal_structure,
    analyze_symmetry,
    batch_analyze_structures,
    calculate_hoppe_econ,
    compute_hard_sphere_apf,
    compute_periodic_distance_matrix_numpy,
    group_radial_shells,
    verify_distance_matrix_against_pymatgen,
)
from src.crystal_basics import build_ideal_cubic_structure


@pytest.mark.parametrize(
    ("structure_type", "expected_sg", "expected_num", "expected_bravais", "expected_cn", "expected_dnn", "expected_apf"),
    [
        ("SC", "Pm-3m", 221, "Primitive Cubic (cP)", 6, 4.0, math.pi / 6.0),
        ("BCC", "Im-3m", 229, "Body-Centred Cubic (cI)", 8, 2.0 * math.sqrt(3.0), math.sqrt(3.0) * math.pi / 8.0),
        ("FCC", "Fm-3m", 225, "Face-Centred Cubic (cF)", 12, 2.0 * math.sqrt(2.0), math.sqrt(2.0) * math.pi / 6.0),
    ],
)
def test_ideal_cubic_benchmarks(
    structure_type: str,
    expected_sg: str,
    expected_num: int,
    expected_bravais: str,
    expected_cn: int,
    expected_dnn: float,
    expected_apf: float,
) -> None:
    """Verify symmetry, CN, nearest distance, and APF on SC, BCC, and FCC."""
    struct = build_ideal_cubic_structure(structure_type, lattice_constant=4.0)
    report = analyze_crystal_structure(struct, identifier=f"Ideal_{structure_type}")

    assert report.symmetry.spacegroup_symbol == expected_sg
    assert report.symmetry.spacegroup_number == expected_num
    assert report.symmetry.bravais_lattice == expected_bravais
    assert report.pbc_distance_matrix_matches_pymatgen is True

    assert report.geometric.nearest_neighbor_distance_ang == pytest.approx(expected_dnn, rel=1e-10)
    assert report.mean_first_shell_cn == pytest.approx(float(expected_cn), abs=1e-12)
    assert report.site_coordinations[0].pymatgen_mdnn_cn == expected_cn
    assert report.geometric.hard_sphere_apf == pytest.approx(expected_apf, rel=1e-10)


def test_periodic_distance_matrix_matches_pymatgen_skewed_triclinic() -> None:
    """Verify NumPy MIC image search matches pymatgen on a skewed triclinic cell."""
    lattice = Lattice.from_parameters(
        a=3.4,
        b=4.2,
        c=5.1,
        alpha=64.0,
        beta=76.0,
        gamma=118.0,
    )
    coords = [
        [0.02, 0.98, 0.05],
        [0.95, 0.04, 0.92],
        [0.48, 0.51, 0.45],
        [0.25, 0.72, 0.80],
    ]
    struct = Structure(lattice, ["Al", "Al", "Ti", "Ti"], coords)

    numpy_dmat = compute_periodic_distance_matrix_numpy(struct)
    assert numpy_dmat.shape == (4, 4)
    assert np.allclose(numpy_dmat, numpy_dmat.T, atol=1e-12)
    assert np.allclose(np.diag(numpy_dmat), 0.0, atol=1e-12)
    assert verify_distance_matrix_against_pymatgen(struct, atol=1e-10) is True


def test_rock_salt_binary_compound_coordination_and_apf_none() -> None:
    """Verify species-resolved CN=6 in rock-salt TiC and APF=None for multi-element."""
    a = 4.33
    lattice = Lattice.cubic(a)
    species = ["Ti", "Ti", "Ti", "Ti", "C", "C", "C", "C"]
    coords = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ]
    rocksalt = Structure(lattice, species, coords)
    report = analyze_crystal_structure(rocksalt, identifier="TiC_rocksalt")

    assert report.symmetry.spacegroup_symbol == "Fm-3m"
    assert report.symmetry.spacegroup_number == 225
    assert report.geometric.nearest_neighbor_distance_ang == pytest.approx(a / 2.0, rel=1e-10)
    assert report.mean_first_shell_cn == pytest.approx(6.0, abs=1e-12)
    assert report.site_coordinations[0].first_shell_species == {"C": 6}
    assert report.site_coordinations[4].first_shell_species == {"Ti": 6}
    assert report.geometric.hard_sphere_apf is None
    assert compute_hard_sphere_apf(rocksalt, a / 2.0) is None


def test_radial_shells_and_hoppe_econ() -> None:
    """Verify radial shell separation and Hoppe ECoN on distorted shells."""
    distances = [1.87, 1.87, 1.87, 1.99, 1.99, 1.99, 2.68, 2.82, 2.82, 2.82]
    species = ["O"] * 6 + ["Al"] * 4
    shells = group_radial_shells(distances, species, rel_tol=0.10, max_shells=2)

    assert len(shells) == 2
    assert shells[0].coordination_number == 6
    assert shells[0].species_counts == {"O": 6}
    assert shells[1].coordination_number == 4
    assert shells[1].species_counts == {"Al": 4}

    # Exact equal-distance octahedral shell gives ECoN == 6.0
    assert calculate_hoppe_econ([2.0] * 6) == pytest.approx(6.0, rel=1e-6)
    # Slightly distorted octahedron gives ECoN close to 6
    econ_distorted = calculate_hoppe_econ(distances)
    assert 5.5 < econ_distorted < 6.2


def test_batch_analyze_structures_with_tmp_files(tmp_path: Path) -> None:
    """Verify batch analysis reads structures, merges metadata, and exports CSV."""
    struct_dir = tmp_path / "structures"
    struct_dir.mkdir()
    fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cu = Structure(
        Lattice.cubic(3.61),
        ["Cu", "Cu", "Cu", "Cu"],
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    fe.to(filename=str(struct_dir / "mp-test-fe_Fe.json"))
    cu.to(filename=str(struct_dir / "mp-test-cu_Cu.json"))

    meta_csv = tmp_path / "all_materials_cleaned.csv"
    pd.DataFrame(
        [
            {
                "material_id": "mp-test-fe",
                "material_category": "Pure Metals",
                "chemsys": "Fe",
                "formation_energy_ev_atom": 0.0,
                "energy_above_hull_ev_atom": 0.0,
                "is_stable": True,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 170.0,
                "shear_modulus_vrh_gpa": 82.0,
                "theoretical": False,
            },
            {
                "material_id": "mp-test-cu",
                "material_category": "Pure Metals",
                "chemsys": "Cu",
                "formation_energy_ev_atom": 0.0,
                "energy_above_hull_ev_atom": 0.0,
                "is_stable": True,
                "band_gap_ev": 0.0,
                "is_metal": True,
                "bulk_modulus_vrh_gpa": 140.0,
                "shear_modulus_vrh_gpa": 48.0,
                "theoretical": False,
            },
        ]
    ).to_csv(meta_csv, index=False)

    out_csv = tmp_path / "crystal_analysis_summary.csv"
    result_df = batch_analyze_structures(
        structures_dir=struct_dir,
        metadata_csv=meta_csv,
        output_csv=out_csv,
    )

    assert out_csv.exists()
    assert len(result_df) == 2
    assert bool(result_df["pbc_distance_matrix_verified"].all()) is True

    fe_row = result_df.loc[result_df["material_id"] == "mp-test-fe"].iloc[0]
    cu_row = result_df.loc[result_df["material_id"] == "mp-test-cu"].iloc[0]
    assert fe_row["spacegroup_symbol"] == "Im-3m"
    assert fe_row["mean_first_shell_cn"] == pytest.approx(8.0)
    assert cu_row["spacegroup_symbol"] == "Fm-3m"
    assert cu_row["mean_first_shell_cn"] == pytest.approx(12.0)


def test_real_downloaded_benchmark_structures_if_present() -> None:
    """Validate real downloaded Fe, Cu, Ti, TiC, and Al2O3 structures if available."""
    expected_cases = [
        ("data/structures/mp-13_Fe.json", "Im-3m", 229, 8.0),
        ("data/structures/mp-30_Cu.json", "Fm-3m", 225, 12.0),
        ("data/structures/mp-46_Ti.json", "P6_3/mmc", 194, 12.0),
        ("data/structures/mp-631_TiC.json", "Fm-3m", 225, 6.0),
        ("data/structures/mp-1143_Al2O3.json", "R-3c", 167, 4.8),
    ]
    for rel_path, expected_sg, expected_num, expected_mean_cn in expected_cases:
        path = Path(rel_path)
        if not path.exists():
            continue
        struct = Structure.from_file(path)
        report = analyze_crystal_structure(struct, identifier=path.stem)
        assert report.symmetry.spacegroup_symbol == expected_sg
        assert report.symmetry.spacegroup_number == expected_num
        assert report.mean_first_shell_cn == pytest.approx(expected_mean_cn, abs=1e-6)
        assert report.pbc_distance_matrix_matches_pymatgen is True
