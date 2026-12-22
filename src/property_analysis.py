"""Structure-property relationship analysis, comparison, and export tools.

Phase 4 module for AlloyScope. Analyses relationships between crystal
geometry descriptors (nearest-neighbour distance, coordination number, atomic
number density) and physical properties (density, formation energy, band gap,
elastic moduli), builds side-by-side multi-material comparisons, and exports
CSV tables and CIF crystal files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from src.config import PROCESSED_DATA_DIR, STRUCTURES_DIR, TABLES_DIR

STRUCTURAL_FEATURES: tuple[str, ...] = (
    "nearest_neighbor_distance_ang",
    "mean_first_shell_cn",
    "mean_hoppe_econ",
    "volume_per_atom_ang3",
    "atomic_number_density_per_ang3",
)

PHYSICAL_PROPERTIES: tuple[str, ...] = (
    "calculated_density_g_cm3",
    "formation_energy_ev_atom",
    "energy_above_hull_ev_atom",
    "band_gap_ev",
    "bulk_modulus_vrh_gpa",
    "shear_modulus_vrh_gpa",
)

COMPARISON_COLUMNS: tuple[str, ...] = (
    "material_id",
    "formula",
    "material_category",
    "spacegroup_symbol",
    "spacegroup_number",
    "crystal_system",
    "bravais_lattice",
    "num_sites_unit_cell",
    "calculated_density_g_cm3",
    "volume_per_atom_ang3",
    "nearest_neighbor_distance_ang",
    "mean_first_shell_cn",
    "mean_hoppe_econ",
    "hard_sphere_apf",
    "formation_energy_ev_atom",
    "energy_above_hull_ev_atom",
    "band_gap_ev",
    "is_metal",
    "bulk_modulus_vrh_gpa",
    "shear_modulus_vrh_gpa",
    "pugh_k_over_g_ratio",
)


def load_analysis_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the Phase 3 structural analysis summary table and add derived ratios."""
    target_path = (
        PROCESSED_DATA_DIR / "crystal_analysis_summary.csv"
        if csv_path is None
        else Path(csv_path)
    )
    if not target_path.exists():
        raise FileNotFoundError(
            f"Analysis summary CSV not found at {target_path}. Run "
            "`python -m src.crystal_analysis --batch` first."
        )

    df = pd.read_csv(target_path)
    return add_derived_mechanical_ratios(df)


def add_derived_mechanical_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add Pugh's K/G ductility ratio where both K and G are strictly positive.

    Physical significance:
        Pugh (1954) proposed that the ratio of bulk modulus (K, resistance to
        volume change) to shear modulus (G, resistance to plastic shear)
        correlates with intrinsic ductility vs. brittleness in polycrystalline
        metals and alloys (K/G > ~1.75 tends toward ductile behaviour; lower
        values indicate brittle, directional bonding such as ceramics).
        Entries with non-positive DFT elastic fit values are left as NaN.
    """
    enriched = df.copy()
    if {"bulk_modulus_vrh_gpa", "shear_modulus_vrh_gpa"}.issubset(enriched.columns):
        k_vals = pd.to_numeric(enriched["bulk_modulus_vrh_gpa"], errors="coerce")
        g_vals = pd.to_numeric(enriched["shear_modulus_vrh_gpa"], errors="coerce")
        valid = (k_vals > 0) & (k_vals <= 600.0) & (g_vals > 0) & (g_vals <= 600.0)
        enriched["pugh_k_over_g_ratio"] = np.where(valid, k_vals / g_vals, np.nan)
    else:
        enriched["pugh_k_over_g_ratio"] = np.nan
    return enriched


def summarize_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-category structural and physical summary statistics."""
    if df.empty or "material_category" not in df.columns:
        return pd.DataFrame()

    enriched = add_derived_mechanical_ratios(df)
    grouped = (
        enriched.groupby("material_category", dropna=False)
        .agg(
            material_count=("material_id", "count"),
            mean_density_g_cm3=("calculated_density_g_cm3", "mean"),
            mean_d_nn_ang=("nearest_neighbor_distance_ang", "mean"),
            mean_first_shell_cn=("mean_first_shell_cn", "mean"),
            mean_hoppe_econ=("mean_hoppe_econ", "mean"),
            mean_formation_energy_ev_atom=("formation_energy_ev_atom", "mean"),
            mean_band_gap_ev=("band_gap_ev", "mean"),
            mean_bulk_modulus_gpa=("bulk_modulus_vrh_gpa", "mean"),
            mean_shear_modulus_gpa=("shear_modulus_vrh_gpa", "mean"),
            mean_pugh_k_over_g=("pugh_k_over_g_ratio", "mean"),
        )
        .reset_index()
        .sort_values("material_count", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def compute_structure_property_correlations(
    df: pd.DataFrame,
    structural_cols: Sequence[str] = STRUCTURAL_FEATURES,
    property_cols: Sequence[str] = PHYSICAL_PROPERTIES,
) -> pd.DataFrame:
    """Compute pairwise Pearson and Spearman correlations with sample counts."""
    rows: list[dict[str, Any]] = []
    for struct_col in structural_cols:
        if struct_col not in df.columns:
            continue
        for prop_col in property_cols:
            if prop_col not in df.columns:
                continue
            pair = df[[struct_col, prop_col]].apply(pd.to_numeric, errors="coerce").dropna()
            n_samples = len(pair)
            if n_samples < 3 or pair[struct_col].nunique() < 2 or pair[prop_col].nunique() < 2:
                pearson_r = np.nan
                spearman_rho = np.nan
            else:
                pearson_r = float(pair[struct_col].corr(pair[prop_col], method="pearson"))
                spearman_rho = float(pair[struct_col].corr(pair[prop_col], method="spearman"))

            rows.append(
                {
                    "structural_descriptor": struct_col,
                    "physical_property": prop_col,
                    "sample_count": n_samples,
                    "pearson_r": pearson_r,
                    "spearman_rho": spearman_rho,
                    "abs_spearman_rho": abs(spearman_rho) if np.isfinite(spearman_rho) else np.nan,
                }
            )

    corr_df = pd.DataFrame(rows)
    if not corr_df.empty:
        corr_df = corr_df.sort_values(
            by="abs_spearman_rho",
            ascending=False,
            na_position="last",
        ).reset_index(drop=True)
    return corr_df


def compare_materials(
    df: pd.DataFrame,
    material_ids: Sequence[str],
) -> pd.DataFrame:
    """Build a side-by-side comparison table for chosen ``material_id`` values."""
    if not material_ids:
        raise ValueError("Provide at least one material_id for comparison.")

    enriched = add_derived_mechanical_ratios(df)
    normalized_ids = [mid.strip() for mid in material_ids if mid and mid.strip()]
    subset = enriched[enriched["material_id"].isin(normalized_ids)].copy()

    missing = [mid for mid in normalized_ids if mid not in set(subset["material_id"])]
    if missing:
        raise ValueError(
            f"Requested material_id(s) not found in dataset: {', '.join(missing)}."
        )

    order_map = {mid: idx for idx, mid in enumerate(normalized_ids)}
    subset["_order"] = subset["material_id"].map(order_map)
    subset = subset.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    available_cols = [col for col in COMPARISON_COLUMNS if col in subset.columns]
    return subset[available_cols]


def format_side_by_side_comparison(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Transpose a material comparison table so each material is one column."""
    if comparison_df.empty:
        return pd.DataFrame()
    labels = [
        f"{row['material_id']} ({row['formula']})"
        for _, row in comparison_df.iterrows()
    ]
    transposed = comparison_df.set_index(pd.Index(labels)).T
    transposed.index.name = "Descriptor"
    return transposed


def export_table_csv(
    df: pd.DataFrame,
    filename: str,
    output_dir: Path | None = None,
) -> Path:
    """Export a summary or comparison DataFrame to ``outputs/tables/``."""
    target_dir = TABLES_DIR if output_dir is None else Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    df.to_csv(target_path, index=False, encoding="utf-8")
    return target_path


def export_structure_cif(
    structure: Structure,
    filename: str,
    output_dir: Path | None = None,
    symprec: float | None = None,
) -> Path:
    """Export a ``pymatgen.core.Structure`` to CIF format cleanly."""
    target_dir = TABLES_DIR if output_dir is None else Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = filename if filename.lower().endswith(".cif") else f"{filename}.cif"
    target_path = target_dir / safe_name
    CifWriter(structure, symprec=symprec).write_file(str(target_path))
    return target_path


def export_phase4_tables(
    csv_path: Path | None = None,
    tables_dir: Path | None = None,
    benchmark_ids: Sequence[str] = ("mp-13", "mp-30", "mp-46", "mp-631", "mp-1143"),
) -> dict[str, Path]:
    """Generate and export Phase 4 summary, correlation, and benchmark tables."""
    df = load_analysis_dataset(csv_path=csv_path)
    target_dir = TABLES_DIR if tables_dir is None else Path(tables_dir)

    category_summary = summarize_by_category(df)
    correlations = compute_structure_property_correlations(df)

    exported: dict[str, Path] = {
        "category_summary": export_table_csv(
            category_summary, "category_summary.csv", output_dir=target_dir
        ),
        "structure_property_correlations": export_table_csv(
            correlations, "structure_property_correlations.csv", output_dir=target_dir
        ),
    }

    available_benchmarks = [mid for mid in benchmark_ids if mid in set(df["material_id"])]
    if available_benchmarks:
        comp_df = compare_materials(df, available_benchmarks)
        exported["benchmark_comparison"] = export_table_csv(
            comp_df, "benchmark_comparison.csv", output_dir=target_dir
        )

    return exported


def load_structure_by_id(
    material_id: str,
    structures_dir: Path | None = None,
) -> Structure:
    """Load a downloaded JSON/CIF structure from ``data/structures/`` by ID."""
    target_dir = STRUCTURES_DIR if structures_dir is None else Path(structures_dir)
    matches = sorted(target_dir.glob(f"{material_id}_*.json"))
    if not matches:
        matches = sorted(target_dir.glob(f"{material_id}_*.cif"))
    if not matches:
        raise FileNotFoundError(
            f"No structure file found for '{material_id}' in {target_dir}."
        )
    return Structure.from_file(matches[0])


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 4 — Property Analysis & Table Exports"
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export category summary, correlation, and benchmark comparison CSVs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 4 structure-property analysis and exports."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    df = load_analysis_dataset()
    category_df = summarize_by_category(df)
    print("AlloyScope Phase 4 — Category Summary:")
    print(category_df.to_string(index=False))

    if args.export:
        paths = export_phase4_tables()
        print("\nExported tables:")
        for label, path in paths.items():
            print(f"  - {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
