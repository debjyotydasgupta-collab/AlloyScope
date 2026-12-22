"""End-to-end integration and scientific invariant tests for AlloyScope (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Element, Lattice, Structure

matplotlib.use("Agg")

from src.crystal_analysis import batch_analyze_structures
from src.dashboard_helpers import (
    compute_cutoff_neighbor_table,
    filter_materials_dataframe,
    structure_to_cif_string,
)
from src.data_acquisition import acquire_presets
from src.mp_client import MaterialsProjectClient
from src.property_analysis import (
    compare_materials,
    export_phase4_tables,
    load_analysis_dataset,
)
from src.visualization import build_3d_crystal_figure, generate_all_static_figures


class _CrystalSys(Enum):
    CUBIC = "Cubic"
    TETRAGONAL = "Tetragonal"


@dataclass
class _Sym:
    symbol: str
    number: int
    crystal_system: _CrystalSys


@dataclass
class _MockDoc:
    material_id: str
    formula_pretty: str
    chemsys: str
    elements: list[Any]
    nelements: int
    nsites: int
    volume: float
    density: float
    density_atomic: float
    symmetry: _Sym
    formation_energy_per_atom: float
    energy_above_hull: float
    is_stable: bool
    band_gap: float
    is_gap_direct: bool
    is_metal: bool
    is_magnetic: bool
    total_magnetization: float
    bulk_modulus: dict[str, float] | None
    shear_modulus: dict[str, float] | None
    theoretical: bool
    deprecated: bool
    structure: Structure


class _FakeMPRester:
    def __init__(self, docs: list[_MockDoc]) -> None:
        self._docs = docs

        class _Route:
            def __init__(self, items: list[_MockDoc]) -> None:
                self._items = items

            def search(self, **_kwargs: Any) -> list[_MockDoc]:
                return self._items

        class _Mat:
            def __init__(self, items: list[_MockDoc]) -> None:
                self.summary = _Route(items)

        self.materials = _Mat(docs)

    def __enter__(self) -> _FakeMPRester:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_end_to_end_pipeline_acquisition_to_dashboard_exports(tmp_path: Path) -> None:
    """Verify full Phase 2 -> 3 -> 4 -> 5 workflow with isolated mocked data."""
    cu_prim = Structure(
        Lattice.from_parameters(2.55, 2.55, 2.55, 60.0, 60.0, 60.0),
        ["Cu"],
        [[0.0, 0.0, 0.0]],
    )
    fe_bcc = Structure(
        Lattice.cubic(2.87),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    tic = Structure(
        Lattice.cubic(4.33),
        ["Ti", "Ti", "Ti", "Ti", "C", "C", "C", "C"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
    )
    docs_by_preset = {
        "Fe": [
            _MockDoc(
                material_id="mp-e2e-cu",
                formula_pretty="Cu",
                chemsys="Cu",
                elements=[Element("Cu")],
                nelements=1,
                nsites=1,
                volume=cu_prim.volume,
                density=cu_prim.density,
                density_atomic=cu_prim.volume,
                symmetry=_Sym("Fm-3m", 225, _CrystalSys.CUBIC),
                formation_energy_per_atom=0.0,
                energy_above_hull=0.0,
                is_stable=True,
                band_gap=0.0,
                is_gap_direct=False,
                is_metal=True,
                is_magnetic=False,
                total_magnetization=0.0,
                bulk_modulus={"vrh": 151.0},
                shear_modulus={"vrh": 50.0},
                theoretical=False,
                deprecated=False,
                structure=cu_prim,
            ),
            _MockDoc(
                material_id="mp-e2e-fe",
                formula_pretty="Fe",
                chemsys="Fe",
                elements=[Element("Fe")],
                nelements=1,
                nsites=2,
                volume=fe_bcc.volume,
                density=fe_bcc.density,
                density_atomic=fe_bcc.volume / 2.0,
                symmetry=_Sym("Im-3m", 229, _CrystalSys.CUBIC),
                formation_energy_per_atom=0.0,
                energy_above_hull=0.0,
                is_stable=True,
                band_gap=0.0,
                is_gap_direct=False,
                is_metal=True,
                is_magnetic=True,
                total_magnetization=4.4,
                bulk_modulus={"vrh": 207.0},
                shear_modulus={"vrh": 68.0},
                theoretical=False,
                deprecated=False,
                structure=fe_bcc,
            ),
        ],
        "TiC": [
            _MockDoc(
                material_id="mp-e2e-tic",
                formula_pretty="TiC",
                chemsys="C-Ti",
                elements=[Element("C"), Element("Ti")],
                nelements=2,
                nsites=8,
                volume=tic.volume,
                density=tic.density,
                density_atomic=tic.volume / 8.0,
                symmetry=_Sym("Fm-3m", 225, _CrystalSys.CUBIC),
                formation_energy_per_atom=-0.95,
                energy_above_hull=0.0,
                is_stable=True,
                band_gap=0.0,
                is_gap_direct=False,
                is_metal=True,
                is_magnetic=False,
                total_magnetization=0.0,
                bulk_modulus={"vrh": 250.0},
                shear_modulus={"vrh": 180.0},
                theoretical=False,
                deprecated=False,
                structure=tic,
            )
        ],
    }

    def _rester_factory(_key: str):
        class _Router:
            def __init__(self) -> None:
                class _R:
                    def search(self, **kwargs: Any) -> list[_MockDoc]:
                        if "chemsys" in kwargs:
                            return docs_by_preset["Fe"]
                        return docs_by_preset["TiC"]

                class _M:
                    summary = _R()

                self.materials = _M()

            def __enter__(self):
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

        return _Router()

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    structures_dir = tmp_path / "structures"
    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"

    client = MaterialsProjectClient(
        api_key="dummy_e2e_key",
        cache_dir=raw_dir,
        min_request_interval_sec=0.0,
        rester_factory=_rester_factory,
    )

    # Phase 2: Acquire & clean
    _, combined_df = acquire_presets(
        preset_names=["pure_metals", "carbides"],
        client=client,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        structures_dir=structures_dir,
    )
    assert len(combined_df) == 3

    # Phase 3: Batch structural analysis
    analysis_csv = processed_dir / "crystal_analysis_summary.csv"
    analysis_df = batch_analyze_structures(
        structures_dir=structures_dir,
        metadata_csv=processed_dir / "all_materials_cleaned.csv",
        output_csv=analysis_csv,
    )
    assert len(analysis_df) == 3
    assert bool(analysis_df["pbc_distance_matrix_verified"].all()) is True

    # Phase 4: Property analysis, tables, static PNGs, and 3D Plotly (1-atom + supercell)
    loaded_df = load_analysis_dataset(analysis_csv)
    table_paths = export_phase4_tables(
        csv_path=analysis_csv,
        tables_dir=tables_dir,
        benchmark_ids=("mp-e2e-cu", "mp-e2e-fe", "mp-e2e-tic"),
    )
    assert len(table_paths) == 3

    fig_paths = generate_all_static_figures(loaded_df, figures_dir=figures_dir)
    plt.close("all")
    assert len(fig_paths) == 4

    # Check 1-atom primitive Cu renders cleanly both at (1, 1, 1) and (2, 2, 2)
    fig_unit = build_3d_crystal_figure(cu_prim, supercell=(1, 1, 1), show_bonds=True)
    fig_super = build_3d_crystal_figure(cu_prim, supercell=(2, 2, 2), color_by="coordination")
    assert len(fig_unit.data) >= 4
    assert len(fig_super.data) >= 4

    # Phase 5: Dashboard filtering, neighbor table, and CIF export round-trip
    metals_only = filter_materials_dataframe(loaded_df, categories=["Pure Metals"])
    assert len(metals_only) == 2
    comp = compare_materials(loaded_df, ["mp-e2e-cu", "mp-e2e-tic"])
    assert len(comp) == 2

    nbr_tbl = compute_cutoff_neighbor_table(cu_prim, site_index=0, cutoff_ang=3.0)
    assert len(nbr_tbl) == 12
    cif_text = structure_to_cif_string(cu_prim)
    reloaded = Structure.from_str(cif_text, fmt="cif")
    assert reloaded.volume == pytest.approx(cu_prim.volume, rel=1e-4)
    assert reloaded.num_sites == cu_prim.num_sites

    # Standardized CIF (symprec=0.01) converts 1-site primitive FCC to 4-site conventional cell
    std_cif = structure_to_cif_string(cu_prim, symprec=0.01)
    reloaded_std = Structure.from_str(std_cif, fmt="cif")
    assert reloaded_std.num_sites == 4
    assert reloaded_std.volume / reloaded_std.num_sites == pytest.approx(
        cu_prim.volume / cu_prim.num_sites, rel=1e-4
    )


def test_real_dataset_scientific_consistency_if_present() -> None:
    """Audit consistency between Phase 2 and Phase 3 datasets when populated."""
    p2_path = Path("data/processed/all_materials_cleaned.csv")
    p3_path = Path("data/processed/crystal_analysis_summary.csv")
    if not (p2_path.exists() and p3_path.exists()):
        pytest.skip("Live datasets not populated locally.")

    p2 = pd.read_csv(p2_path)
    p3 = pd.read_csv(p3_path)
    assert len(p2) == len(p3)
    assert bool(p3["pbc_distance_matrix_verified"].all()) is True

    merged = p3.merge(
        p2[["material_id", "volume_ang3", "density_g_cm3"]],
        on="material_id",
        suffixes=("_p3", "_p2"),
    )
    assert np.allclose(merged["volume_ang3_p3"], merged["volume_ang3_p2"], atol=1e-8)
    assert np.allclose(
        merged["calculated_density_g_cm3"], merged["density_g_cm3"], atol=1e-8
    )

    # Multi-element materials must never report a hard-sphere equal-radius APF
    multi_elem = merged[merged["chemsys"].astype(str).str.contains("-")]
    assert multi_elem["hard_sphere_apf"].isna().all()
