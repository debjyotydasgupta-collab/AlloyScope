"""Computational crystal structure analysis for AlloyScope (Phase 3).

Provides modular, beginner-readable functions for:
1. Symmetry and Bravais lattice identification via ``SpacegroupAnalyzer``.
2. All-pairs periodic distance matrix computation in NumPy using the
   Minimum Image Convention (with multi-cell periodic image shifts) and
   verification against ``pymatgen``.
3. Nearest-neighbour shell grouping, first-shell coordination numbers (CN),
   Hoppe Effective Coordination Number (ECoN), and species-resolved bonding.
4. Volumetric descriptors and hard-sphere Atomic Packing Factor (APF)
   calculations for single-element crystals.
5. Batch analysis over downloaded Materials Project structures in
   ``data/structures/``.
"""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pymatgen.analysis.local_env import EconNN, MinimumDistanceNN
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from src.config import PROCESSED_DATA_DIR, STRUCTURES_DIR
from src.crystal_basics import build_all_ideal_cubic_structures

# Pearson crystal-system initial letters used to form standard Bravais symbols
# such as cP (Simple Cubic), cI (BCC), cF (FCC), hP (Hexagonal), etc.
_SYSTEM_PEARSON_PREFIX: dict[str, str] = {
    "triclinic": "a",
    "monoclinic": "m",
    "orthorhombic": "o",
    "tetragonal": "t",
    "trigonal": "h",
    "hexagonal": "h",
    "cubic": "c",
}

_BRAVAIS_LABELS: dict[str, str] = {
    "cP": "Primitive Cubic (cP)",
    "cI": "Body-Centred Cubic (cI)",
    "cF": "Face-Centred Cubic (cF)",
    "tP": "Primitive Tetragonal (tP)",
    "tI": "Body-Centred Tetragonal (tI)",
    "oP": "Primitive Orthorhombic (oP)",
    "oS": "Base-Centred Orthorhombic (oS)",
    "oC": "Base-Centred Orthorhombic (oC)",
    "oI": "Body-Centred Orthorhombic (oI)",
    "oF": "Face-Centred Orthorhombic (oF)",
    "hP": "Hexagonal Primitive (hP)",
    "hR": "Rhombohedral (hR)",
    "mP": "Primitive Monoclinic (mP)",
    "mS": "Base-Centred Monoclinic (mS)",
    "mC": "Base-Centred Monoclinic (mC)",
    "aP": "Triclinic Primitive (aP)",
}


@dataclass(frozen=True)
class SymmetrySummary:
    """Symmetry and Bravais classification summary for a crystal structure."""

    spacegroup_symbol: str
    spacegroup_number: int
    crystal_system: str
    lattice_type: str
    centering: str
    bravais_lattice: str
    point_group: str
    pearson_symbol: str
    conventional_num_sites: int
    primitive_num_sites: int


@dataclass(frozen=True)
class NeighbourShell:
    """A single radial coordination shell around a reference atomic site."""

    shell_index: int
    mean_distance_ang: float
    min_distance_ang: float
    max_distance_ang: float
    coordination_number: int
    species_counts: dict[str, int]


@dataclass(frozen=True)
class SiteCoordinationSummary:
    """Coordination and local-environment descriptors for one atomic site."""

    site_index: int
    species: str
    nearest_distance_ang: float
    first_shell_cn: int
    hoppe_econ: float
    pymatgen_mdnn_cn: int | None
    pymatgen_econ_cn: float | None
    first_shell_species: dict[str, int]
    shells: tuple[NeighbourShell, ...]


@dataclass(frozen=True)
class GeometricDescriptors:
    """Volumetric, packing, and bond-length descriptors for a unit cell."""

    num_sites: int
    num_elements: int
    is_elemental: bool
    volume_ang3: float
    volume_per_atom_ang3: float
    atomic_number_density_per_ang3: float
    calculated_density_g_cm3: float | None
    nearest_neighbor_distance_ang: float
    bond_length_min_ang: float
    bond_length_max_ang: float
    bond_length_mean_ang: float
    bond_length_std_ang: float
    hard_sphere_apf: float | None


@dataclass(frozen=True)
class CrystalAnalysisReport:
    """Combined Phase 3 analysis report for a single crystal structure."""

    identifier: str
    formula: str
    symmetry: SymmetrySummary
    geometric: GeometricDescriptors
    site_coordinations: tuple[SiteCoordinationSummary, ...]
    mean_first_shell_cn: float
    mean_hoppe_econ: float
    pbc_distance_matrix_matches_pymatgen: bool


def _classify_bravais_lattice(
    crystal_system: str,
    spacegroup_symbol: str,
    pearson_symbol: str,
) -> tuple[str, str]:
    """Derive lattice centering letter and human-readable Bravais label."""
    centering = spacegroup_symbol[0] if spacegroup_symbol else "P"
    prefix = _SYSTEM_PEARSON_PREFIX.get(crystal_system.lower(), "")
    pearson_code = (
        pearson_symbol[:2]
        if len(pearson_symbol) >= 2
        else f"{prefix}{centering}"
    )
    label = _BRAVAIS_LABELS.get(
        pearson_code,
        _BRAVAIS_LABELS.get(
            f"{prefix}{centering}",
            f"{crystal_system.title()} ({centering})",
        ),
    )
    return centering, label


def analyze_symmetry(
    structure: Structure,
    symprec: float = 0.01,
    angle_tolerance: float = 5.0,
) -> SymmetrySummary:
    """Identify space group, crystal system, point group, and Bravais lattice."""
    sga = SpacegroupAnalyzer(
        structure,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    sg_symbol = str(sga.get_space_group_symbol())
    sg_number = int(sga.get_space_group_number())
    crystal_system = str(sga.get_crystal_system())
    lattice_type = str(sga.get_lattice_type())
    point_group = str(sga.get_point_group_symbol())
    pearson_symbol = str(sga.get_pearson_symbol())

    centering, bravais_label = _classify_bravais_lattice(
        crystal_system=crystal_system,
        spacegroup_symbol=sg_symbol,
        pearson_symbol=pearson_symbol,
    )
    conv_struct = sga.get_conventional_standard_structure()
    prim_struct = sga.get_primitive_standard_structure()

    return SymmetrySummary(
        spacegroup_symbol=sg_symbol,
        spacegroup_number=sg_number,
        crystal_system=crystal_system,
        lattice_type=lattice_type,
        centering=centering,
        bravais_lattice=bravais_label,
        point_group=point_group,
        pearson_symbol=pearson_symbol,
        conventional_num_sites=int(conv_struct.num_sites),
        primitive_num_sites=int(prim_struct.num_sites),
    )


def compute_periodic_distance_matrix_numpy(
    structure: Structure,
    image_radius: int = 2,
) -> NDArray[np.float64]:
    """Compute the N x N periodic atomic distance matrix in pure NumPy.

    Physical significance:
        Under periodic boundary conditions, the distance between site ``i`` and
        site ``j`` is the shortest Euclidean distance between ``i`` and *all*
        periodic images of ``j``:

            d_ij = min_{n in Z^3} || (f_j - f_i + n) @ M ||_2

        Wrapping ``df = f_j - f_i`` into ``[-0.5, 0.5)^3`` handles orthogonal
        cells directly, and additionally checking integer shifts
        ``n in {-image_radius, ..., +image_radius}^3`` ensures exact shortest
        distances even in skewed hexagonal, monoclinic, or triclinic cells.
    """
    frac_coords = np.mod(np.asarray(structure.frac_coords, dtype=np.float64), 1.0)
    lattice_matrix = np.asarray(structure.lattice.matrix, dtype=np.float64)
    n_sites = frac_coords.shape[0]

    if n_sites == 0:
        return np.empty((0, 0), dtype=np.float64)

    # Search integer image shifts around the wrapped displacement in row chunks
    # so memory stays small even for large supercells (e.g., 100+ atoms).
    axis_range = range(-image_radius, image_radius + 1)
    shifts = np.array(
        list(itertools.product(axis_range, axis_range, axis_range)),
        dtype=np.float64,
    )  # shape (S, 3)

    distance_matrix = np.empty((n_sites, n_sites), dtype=np.float64)
    chunk_size = 16
    for start in range(0, n_sites, chunk_size):
        end = min(start + chunk_size, n_sites)
        delta_frac = frac_coords[None, :, :] - frac_coords[start:end, None, :]
        delta_frac = delta_frac - np.round(delta_frac)
        shifted_frac = delta_frac[:, :, None, :] + shifts[None, None, :, :]
        cart_vecs = shifted_frac @ lattice_matrix
        distances = np.linalg.norm(cart_vecs, axis=-1)
        distance_matrix[start:end, :] = np.min(distances, axis=-1)

    np.fill_diagonal(distance_matrix, 0.0)
    return distance_matrix


def verify_distance_matrix_against_pymatgen(
    structure: Structure,
    atol: float = 1e-10,
) -> bool:
    """Confirm NumPy periodic distance matrix matches ``structure.distance_matrix``."""
    numpy_dmat = compute_periodic_distance_matrix_numpy(structure)
    return bool(np.allclose(numpy_dmat, structure.distance_matrix, atol=atol))


def get_adaptive_neighbor_cutoff(
    structure: Structure,
    initial_cutoff: float = 5.5,
    max_scale: float = 3.0,
) -> float:
    """Determine a periodic cutoff guaranteed to capture nearest-neighbour shells.

    Starts at a compact cutoff (5.5 A) to avoid scanning thousands of distant
    atoms in large supercells, and expands only if needed for sparse or large
    lattice-constant structures.
    """
    max_edge = float(max(structure.lattice.abc))
    cutoff = float(initial_cutoff)
    max_cutoff = max(initial_cutoff * 2.0, max_scale * max_edge)

    while cutoff <= max_cutoff:
        neighbors = structure.get_neighbors(structure[0], cutoff)
        if neighbors:
            d_min = min(float(n.nn_distance) for n in neighbors)
            # Ensure at least 1.65 * d_min so 1st and 2nd shells are captured
            needed = max(cutoff, 1.65 * d_min)
            return min(needed, max_cutoff)
        cutoff *= 1.5
    return max_cutoff


def calculate_hoppe_econ(distances: Sequence[float]) -> float:
    """Compute Hoppe's Effective Coordination Number (ECoN) from sorted distances.

    Hoppe (1979) defines a smooth exponentially weighted coordination number
    using iteratively converged or minimum-referenced effective bond lengths:

        w_i = exp(1 - (d_i / d_av)^6),   ECoN = sum_i w_i

    where ``d_av`` is solved self-consistently starting from ``d_min``.
    """
    arr = np.asarray(distances, dtype=np.float64)
    arr = arr[arr > 1e-8]
    if arr.size == 0:
        return 0.0

    d_min = float(np.min(arr))
    d_av = d_min
    for _ in range(15):
        weights = np.exp(1.0 - (arr / d_av) ** 6)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            break
        next_d_av = float(np.sum(arr * weights) / weight_sum)
        if abs(next_d_av - d_av) < 1e-10:
            d_av = next_d_av
            break
        d_av = next_d_av

    final_weights = np.exp(1.0 - (arr / d_av) ** 6)
    return float(np.sum(final_weights))


def group_radial_shells(
    distances: Sequence[float],
    species_labels: Sequence[str],
    rel_tol: float = 0.10,
    max_shells: int = 3,
) -> tuple[NeighbourShell, ...]:
    """Group sorted neighbour distances into radial coordination shells.

    A new shell starts whenever a neighbour's distance exceeds
    ``(1 + rel_tol) * current_shell_min``. With ``rel_tol = 0.10`` (10%),
    distorted octahedra/HCP layers (typically 2-6% bond spread) remain in the
    first shell while next-nearest cubic/BCC shells (~15.5% in BCC, ~41.4% in
    SC/FCC) cleanly separate into the second shell.
    """
    if not distances:
        return ()

    paired = sorted(
        zip(distances, species_labels),
        key=lambda item: item[0],
    )
    shells: list[NeighbourShell] = []

    current_dists: list[float] = [float(paired[0][0])]
    current_species: list[str] = [str(paired[0][1])]
    shell_min = float(paired[0][0])

    for dist, sp in paired[1:]:
        dist_val = float(dist)
        if dist_val <= shell_min * (1.0 + rel_tol):
            current_dists.append(dist_val)
            current_species.append(str(sp))
        else:
            shells.append(
                NeighbourShell(
                    shell_index=len(shells) + 1,
                    mean_distance_ang=float(np.mean(current_dists)),
                    min_distance_ang=float(np.min(current_dists)),
                    max_distance_ang=float(np.max(current_dists)),
                    coordination_number=len(current_dists),
                    species_counts=dict(sorted(Counter(current_species).items())),
                )
            )
            if len(shells) >= max_shells:
                return tuple(shells)
            current_dists = [dist_val]
            current_species = [str(sp)]
            shell_min = dist_val

    if len(shells) < max_shells and current_dists:
        shells.append(
            NeighbourShell(
                shell_index=len(shells) + 1,
                mean_distance_ang=float(np.mean(current_dists)),
                min_distance_ang=float(np.min(current_dists)),
                max_distance_ang=float(np.max(current_dists)),
                coordination_number=len(current_dists),
                species_counts=dict(sorted(Counter(current_species).items())),
            )
        )

    return tuple(shells)


def _species_label(site: Any) -> str:
    """Return a clean species symbol string (works for real and DummySpecies)."""
    if hasattr(site, "specie"):
        return str(getattr(site.specie, "symbol", site.specie))
    return str(site.species_string)


def _summarize_site_from_neighbors(
    structure: Structure,
    site_index: int,
    neighbors: Sequence[Any],
    shell_rel_tol: float = 0.10,
    mdnn: MinimumDistanceNN | None = None,
    econnn: EconNN | None = None,
    compute_local_env: bool = True,
) -> tuple[SiteCoordinationSummary, list[float]]:
    """Build site coordination summary and first-shell bond lengths from neighbors."""
    if not neighbors:
        raise ValueError(
            f"No periodic neighbours provided for site {site_index}."
        )

    neighbors_sorted = sorted(neighbors, key=lambda n: n.nn_distance)
    distances = [float(n.nn_distance) for n in neighbors_sorted]
    sp_labels = [_species_label(n) for n in neighbors_sorted]

    shells = group_radial_shells(
        distances=distances,
        species_labels=sp_labels,
        rel_tol=shell_rel_tol,
        max_shells=3,
    )
    first_shell = shells[0]
    hoppe_econ = calculate_hoppe_econ(distances)

    pymatgen_mdnn_cn: int | None = None
    pymatgen_econ_cn: float | None = None
    if compute_local_env:
        mdnn_calc = mdnn if mdnn is not None else MinimumDistanceNN(tol=shell_rel_tol)
        econ_calc = econnn if econnn is not None else EconNN()
        pymatgen_mdnn_cn = int(mdnn_calc.get_cn(structure, site_index))
        pymatgen_econ_cn = float(econ_calc.get_cn(structure, site_index))

    d_min = distances[0]
    first_shell_bonds = [d for d in distances if d <= d_min * (1.0 + shell_rel_tol)]

    summary = SiteCoordinationSummary(
        site_index=site_index,
        species=_species_label(structure[site_index]),
        nearest_distance_ang=float(d_min),
        first_shell_cn=first_shell.coordination_number,
        hoppe_econ=hoppe_econ,
        pymatgen_mdnn_cn=pymatgen_mdnn_cn,
        pymatgen_econ_cn=pymatgen_econ_cn,
        first_shell_species=first_shell.species_counts,
        shells=shells,
    )
    return summary, first_shell_bonds


def analyze_site_coordination(
    structure: Structure,
    site_index: int,
    cutoff: float | None = None,
    shell_rel_tol: float = 0.10,
    mdnn: MinimumDistanceNN | None = None,
    econnn: EconNN | None = None,
    compute_local_env: bool = True,
) -> SiteCoordinationSummary:
    """Compute nearest-neighbour shells and coordination numbers for one site."""
    search_cutoff = (
        cutoff
        if cutoff is not None
        else get_adaptive_neighbor_cutoff(structure)
    )
    neighbors = structure.get_neighbors(structure[site_index], search_cutoff)
    if not neighbors:
        raise ValueError(
            f"No periodic neighbours found for site {site_index} within "
            f"{search_cutoff:.2f} A."
        )
    summary, _ = _summarize_site_from_neighbors(
        structure=structure,
        site_index=site_index,
        neighbors=neighbors,
        shell_rel_tol=shell_rel_tol,
        mdnn=mdnn,
        econnn=econnn,
        compute_local_env=compute_local_env,
    )
    return summary


def compute_hard_sphere_apf(
    structure: Structure,
    nearest_neighbor_distance: float,
) -> float | None:
    """Compute equal-radius hard-sphere Atomic Packing Factor for elemental cells.

    For single-element structures where nearest neighbours touch at radius
    ``r = d_NN / 2``:

        APF = (N_sites * (4/3) * pi * r^3) / V_cell

    Returns ``None`` for multi-element compounds because equal atomic radii
    cannot be assumed across distinct chemical species.
    """
    if len(structure.composition.elements) != 1:
        return None
    if nearest_neighbor_distance <= 0 or structure.volume <= 0:
        return None

    radius = 0.5 * nearest_neighbor_distance
    sphere_volume = (4.0 / 3.0) * math.pi * (radius**3)
    return float((structure.num_sites * sphere_volume) / structure.volume)


def _safe_crystal_density(structure: Structure) -> float | None:
    """Return density in g/cm^3, or None for massless DummySpecies models."""
    if any(getattr(sp, "symbol", "") == "X" for sp in structure.species):
        return None
    try:
        density = float(structure.density)
        return density if math.isfinite(density) and density > 0 else None
    except Exception:
        return None


def analyze_crystal_structure(
    structure: Structure,
    identifier: str = "",
    shell_rel_tol: float = 0.10,
    local_env_sites: set[int] | None = None,
) -> CrystalAnalysisReport:
    """Run complete Phase 3 crystallographic analysis on a ``Structure``."""
    symmetry = analyze_symmetry(structure)
    pbc_matches = verify_distance_matrix_against_pymatgen(structure)

    cutoff = get_adaptive_neighbor_cutoff(structure)
    all_neighbors = structure.get_all_neighbors(cutoff)
    mdnn = MinimumDistanceNN(tol=shell_rel_tol)
    econnn = EconNN()

    site_reports_list: list[SiteCoordinationSummary] = []
    all_first_shell_bonds: list[float] = []

    for idx in range(structure.num_sites):
        neighbors_idx = all_neighbors[idx]
        if not neighbors_idx:
            # Fallback in case an unusually large cell has one sparse site
            fallback_cutoff = get_adaptive_neighbor_cutoff(
                structure, initial_cutoff=cutoff * 1.5
            )
            neighbors_idx = structure.get_neighbors(structure[idx], fallback_cutoff)

        run_local_env = (
            True if local_env_sites is None else (idx in local_env_sites)
        )
        summary, first_bonds = _summarize_site_from_neighbors(
            structure=structure,
            site_index=idx,
            neighbors=neighbors_idx,
            shell_rel_tol=shell_rel_tol,
            mdnn=mdnn,
            econnn=econnn,
            compute_local_env=run_local_env,
        )
        site_reports_list.append(summary)
        all_first_shell_bonds.extend(first_bonds)

    site_reports = tuple(site_reports_list)
    first_shell_dists = [
        report.nearest_distance_ang for report in site_reports
    ]

    d_nn = float(min(first_shell_dists))
    n_sites = int(structure.num_sites)
    volume = float(structure.volume)
    unique_elements = len(structure.composition.elements)

    geometric = GeometricDescriptors(
        num_sites=n_sites,
        num_elements=unique_elements,
        is_elemental=(unique_elements == 1),
        volume_ang3=volume,
        volume_per_atom_ang3=volume / n_sites,
        atomic_number_density_per_ang3=n_sites / volume,
        calculated_density_g_cm3=_safe_crystal_density(structure),
        nearest_neighbor_distance_ang=d_nn,
        bond_length_min_ang=float(np.min(all_first_shell_bonds)),
        bond_length_max_ang=float(np.max(all_first_shell_bonds)),
        bond_length_mean_ang=float(np.mean(all_first_shell_bonds)),
        bond_length_std_ang=float(np.std(all_first_shell_bonds)),
        hard_sphere_apf=compute_hard_sphere_apf(structure, d_nn),
    )

    mean_cn = float(np.mean([r.first_shell_cn for r in site_reports]))
    mean_econ = float(np.mean([r.hoppe_econ for r in site_reports]))

    return CrystalAnalysisReport(
        identifier=identifier or structure.composition.reduced_formula,
        formula=structure.composition.reduced_formula,
        symmetry=symmetry,
        geometric=geometric,
        site_coordinations=site_reports,
        mean_first_shell_cn=mean_cn,
        mean_hoppe_econ=mean_econ,
        pbc_distance_matrix_matches_pymatgen=pbc_matches,
    )


def report_to_flat_dict(report: CrystalAnalysisReport) -> dict[str, Any]:
    """Flatten a ``CrystalAnalysisReport`` into one tabular dictionary row."""
    site0 = report.site_coordinations[0]
    shell1 = site0.shells[0]
    shell2 = site0.shells[1] if len(site0.shells) > 1 else None

    return {
        "material_id": report.identifier,
        "formula": report.formula,
        "spacegroup_symbol": report.symmetry.spacegroup_symbol,
        "spacegroup_number": report.symmetry.spacegroup_number,
        "crystal_system": report.symmetry.crystal_system.title(),
        "bravais_lattice": report.symmetry.bravais_lattice,
        "point_group": report.symmetry.point_group,
        "pearson_symbol": report.symmetry.pearson_symbol,
        "num_sites_unit_cell": report.geometric.num_sites,
        "conventional_num_sites": report.symmetry.conventional_num_sites,
        "primitive_num_sites": report.symmetry.primitive_num_sites,
        "volume_ang3": report.geometric.volume_ang3,
        "volume_per_atom_ang3": report.geometric.volume_per_atom_ang3,
        "atomic_number_density_per_ang3": report.geometric.atomic_number_density_per_ang3,
        "calculated_density_g_cm3": report.geometric.calculated_density_g_cm3,
        "nearest_neighbor_distance_ang": report.geometric.nearest_neighbor_distance_ang,
        "bond_length_min_ang": report.geometric.bond_length_min_ang,
        "bond_length_max_ang": report.geometric.bond_length_max_ang,
        "bond_length_mean_ang": report.geometric.bond_length_mean_ang,
        "bond_length_std_ang": report.geometric.bond_length_std_ang,
        "mean_first_shell_cn": report.mean_first_shell_cn,
        "mean_hoppe_econ": report.mean_hoppe_econ,
        "site0_first_shell_cn": site0.first_shell_cn,
        "site0_pymatgen_mdnn_cn": site0.pymatgen_mdnn_cn,
        "site0_pymatgen_econ_cn": site0.pymatgen_econ_cn,
        "site0_shell1_mean_ang": shell1.mean_distance_ang,
        "site0_shell2_mean_ang": shell2.mean_distance_ang if shell2 else None,
        "site0_shell2_cn": shell2.coordination_number if shell2 else None,
        "hard_sphere_apf": report.geometric.hard_sphere_apf,
        "pbc_distance_matrix_verified": report.pbc_distance_matrix_matches_pymatgen,
    }


def batch_analyze_structures(
    structures_dir: Path | None = None,
    metadata_csv: Path | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Analyse all downloaded JSON structures and merge with Phase 2 metadata."""
    target_structures_dir = (
        STRUCTURES_DIR if structures_dir is None else Path(structures_dir)
    )
    target_metadata_csv = (
        PROCESSED_DATA_DIR / "all_materials_cleaned.csv"
        if metadata_csv is None
        else Path(metadata_csv)
    )
    target_output_csv = (
        PROCESSED_DATA_DIR / "crystal_analysis_summary.csv"
        if output_csv is None
        else Path(output_csv)
    )

    meta_df: pd.DataFrame | None = None
    allowed_ids: set[str] | None = None
    if target_metadata_csv.exists():
        meta_df = pd.read_csv(target_metadata_csv)
        if "material_id" in meta_df.columns:
            allowed_ids = set(meta_df["material_id"].astype(str))

    json_files = sorted(target_structures_dir.glob("*.json"))
    rows: list[dict[str, Any]] = []

    for json_path in json_files:
        # Filenames follow <material_id>_<formula>.json
        material_id = json_path.stem.split("_", 1)[0]
        if allowed_ids is not None and material_id not in allowed_ids:
            continue
        structure = Structure.from_file(json_path)
        report = analyze_crystal_structure(
            structure,
            identifier=material_id,
            local_env_sites={0},
        )
        rows.append(report_to_flat_dict(report))

    analysis_df = pd.DataFrame(rows)
    if analysis_df.empty:
        target_output_csv.parent.mkdir(parents=True, exist_ok=True)
        analysis_df.to_csv(target_output_csv, index=False, encoding="utf-8")
        return analysis_df

    if meta_df is not None:
        merge_cols = [
            col
            for col in (
                "material_id",
                "material_category",
                "chemsys",
                "formation_energy_ev_atom",
                "energy_above_hull_ev_atom",
                "is_stable",
                "band_gap_ev",
                "is_metal",
                "bulk_modulus_vrh_gpa",
                "shear_modulus_vrh_gpa",
                "theoretical",
            )
            if col in meta_df.columns
        ]
        analysis_df = analysis_df.merge(
            meta_df[merge_cols],
            on="material_id",
            how="inner",
        )

    sort_cols = [
        col
        for col in ("material_category", "energy_above_hull_ev_atom", "material_id")
        if col in analysis_df.columns
    ]
    if sort_cols:
        analysis_df = analysis_df.sort_values(
            by=sort_cols,
            na_position="last",
        ).reset_index(drop=True)

    target_output_csv.parent.mkdir(parents=True, exist_ok=True)
    analysis_df.to_csv(target_output_csv, index=False, encoding="utf-8")
    return analysis_df


def format_analysis_report(report: CrystalAnalysisReport) -> str:
    """Format a ``CrystalAnalysisReport`` for clear terminal output."""
    sym = report.symmetry
    geo = report.geometric
    apf_str = (
        f"{geo.hard_sphere_apf:.4f}"
        if geo.hard_sphere_apf is not None
        else "N/A (multi-element)"
    )
    density_str = (
        f"{geo.calculated_density_g_cm3:.4f} g/cm^3"
        if geo.calculated_density_g_cm3 is not None
        else "N/A (dummy species)"
    )
    lines = [
        f"=== {report.identifier} ({report.formula}) ===",
        f"Space group       : {sym.spacegroup_symbol} (#{sym.spacegroup_number})",
        f"Bravais lattice   : {sym.bravais_lattice} | Pearson: {sym.pearson_symbol} | Point group: {sym.point_group}",
        f"Sites (cell/conv/prim): {geo.num_sites} / {sym.conventional_num_sites} / {sym.primitive_num_sites}",
        f"Volume / V_atom   : {geo.volume_ang3:.4f} A^3 / {geo.volume_per_atom_ang3:.4f} A^3/atom",
        f"Density           : {density_str}",
        f"Nearest distance  : {geo.nearest_neighbor_distance_ang:.4f} A (mean 1st-shell: {geo.bond_length_mean_ang:.4f} A)",
        f"Mean CN (1st/ECoN): {report.mean_first_shell_cn:.2f} / {report.mean_hoppe_econ:.2f}",
        f"Hard-sphere APF   : {apf_str}",
        f"NumPy MIC == pymatgen distance_matrix: {report.pbc_distance_matrix_matches_pymatgen}",
    ]
    for site_rep in report.site_coordinations[:3]:
        shell_desc = "; ".join(
            f"S{s.shell_index}: {s.coordination_number}@{s.mean_distance_ang:.3f}A {s.species_counts}"
            for s in site_rep.shells[:2]
        )
        lines.append(
            f"  Site {site_rep.site_index} ({site_rep.species}): CN={site_rep.first_shell_cn}, "
            f"ECoN={site_rep.hoppe_econ:.2f} | {shell_desc}"
        )
    if len(report.site_coordinations) > 3:
        lines.append(
            f"  ... ({len(report.site_coordinations) - 3} additional sites omitted)"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 3 — Computational Crystal Structure Analysis"
    )
    parser.add_argument(
        "--demo-ideal",
        action="store_true",
        help="Analyse Phase 1 idealised SC, BCC, and FCC models (a = 4.0 A).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a CIF or JSON structure file to analyse.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Analyse all downloaded structures in data/structures/ and export CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 3 crystal structure analysis."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.file is not None:
        structure = Structure.from_file(args.file)
        report = analyze_crystal_structure(structure, identifier=args.file.stem)
        print(format_analysis_report(report))
        return 0

    if args.batch:
        df = batch_analyze_structures()
        print(
            f"Analysed {len(df)} structures -> "
            f"{PROCESSED_DATA_DIR / 'crystal_analysis_summary.csv'}"
        )
        return 0

    # Default / --demo-ideal: inspect Phase 1 idealised SC, BCC, and FCC structures
    print("AlloyScope Phase 3 — Idealised Benchmark Verification (a = 4.00 A)")
    print("(Educational models only; not experimental material parameters)\n")
    for name, struct in build_all_ideal_cubic_structures().items():
        report = analyze_crystal_structure(struct, identifier=f"Ideal_{name}")
        print(format_analysis_report(report))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
