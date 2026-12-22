"""Idealised cubic crystal structure construction and geometric inspection.

Phase 1 educational module for AlloyScope. Constructs Simple Cubic (SC),
Body-Centred Cubic (BCC), and Face-Centred Cubic (FCC) conventional unit cells
using ``pymatgen`` without calling any external database API.

Important scientific note:
    All structures generated with the default settings use an illustrative
    lattice parameter of a = 4.0 A and a neutral dummy species (``X0+``).
    They are **idealised educational models** designed to isolate geometric
    differences (site count, packing, fractional vs. Cartesian coordinates),
    not experimentally measured material structures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pymatgen.core import DummySpecies, Lattice, Structure

from src.config import DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER

EDUCATIONAL_MODEL_NOTE: str = (
    "Idealised educational model (illustrative a = {a:.2f} A, placeholder "
    "species); NOT an experimentally measured material structure."
)

# Conventional unit-cell basis sites in fractional coordinates (u, v, w).
# Under periodic boundary conditions, corners (1,0,0), (0,1,0), etc. are
# periodic images of (0,0,0), so only unique sites within [0, 1)^3 are stored.
IDEAL_CUBIC_BASES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "SC": ((0.0, 0.0, 0.0),),
    "BCC": (
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
    ),
    "FCC": (
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.0),
    ),
}

CUBIC_STRUCTURE_TITLES: dict[str, str] = {
    "SC": "Simple Cubic (SC)",
    "BCC": "Body-Centred Cubic (BCC)",
    "FCC": "Face-Centred Cubic (FCC)",
}


@dataclass(frozen=True)
class CrystalSummary:
    """Structured summary of key crystallographic properties for a unit cell."""

    structure_type: str
    title: str
    model_note: str
    lattice_parameters: tuple[float, float, float]
    lattice_angles: tuple[float, float, float]
    lattice_matrix: NDArray[np.float64]
    frac_coords: NDArray[np.float64]
    cart_coords: NDArray[np.float64]
    num_sites: int
    volume: float


def build_ideal_cubic_structure(
    structure_type: str,
    lattice_constant: float = DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER,
    species: str | DummySpecies | None = None,
) -> Structure:
    """Build an idealised conventional cubic unit cell using ``pymatgen``.

    Parameters
    ----------
    structure_type:
        One of ``"SC"``, ``"BCC"``, or ``"FCC"`` (case-insensitive).
    lattice_constant:
        Conventional cubic edge length ``a`` in angstroms (default ``4.0``).
    species:
        Chemical or dummy species placed at every lattice basis site. Defaults
        to ``DummySpecies("X")`` so purely geometric comparisons are never
        mistaken for experimental element data.

    Returns
    -------
    pymatgen.core.Structure
        Periodic conventional cubic crystal structure.
    """
    if lattice_constant <= 0:
        raise ValueError(
            f"Lattice constant must be positive; received {lattice_constant}."
        )

    normalized_type = structure_type.strip().upper()
    if normalized_type not in IDEAL_CUBIC_BASES:
        supported = ", ".join(IDEAL_CUBIC_BASES)
        raise ValueError(
            f"Unsupported cubic structure type '{structure_type}'. "
            f"Choose one of: {supported}."
        )

    basis_coords = IDEAL_CUBIC_BASES[normalized_type]
    site_species = DummySpecies("X") if species is None else species

    # Lattice.cubic(a) constructs M = a * I_3, where rows are lattice vectors
    # a1 = (a, 0, 0), a2 = (0, a, 0), a3 = (0, 0, a) in angstroms.
    lattice = Lattice.cubic(lattice_constant)
    species_list = [site_species] * len(basis_coords)

    structure = Structure(
        lattice=lattice,
        species=species_list,
        coords=basis_coords,
        coords_are_cartesian=False,
    )
    structure.properties["model_type"] = normalized_type
    structure.properties["is_idealised_educational_model"] = True
    structure.properties["model_note"] = EDUCATIONAL_MODEL_NOTE.format(
        a=lattice_constant
    )
    return structure


def build_all_ideal_cubic_structures(
    lattice_constant: float = DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER,
    species: str | DummySpecies | None = None,
) -> dict[str, Structure]:
    """Construct SC, BCC, and FCC idealised conventional cells at identical ``a``."""
    return {
        name: build_ideal_cubic_structure(
            structure_type=name,
            lattice_constant=lattice_constant,
            species=species,
        )
        for name in IDEAL_CUBIC_BASES
    }


def fractional_to_cartesian_numpy(
    frac_coords: ArrayLike,
    lattice_matrix: ArrayLike,
) -> NDArray[np.float64]:
    """Convert fractional coordinates to Cartesian coordinates using NumPy.

    In ``pymatgen``, the 3x3 lattice matrix ``M`` stores the three lattice
    vectors as **rows**:

        M = [a1; a2; a3]

    For a fractional coordinate row vector ``f = [u, v, w]``, the Cartesian
    position vector is the linear combination:

        r_cart = u * a1 + v * a2 + w * a3 = f @ M

    This helper works identically for a single vector of shape ``(3,)`` or a
    batch of ``N`` atomic sites of shape ``(N, 3)``.
    """
    frac_array = np.asarray(frac_coords, dtype=np.float64)
    matrix_array = np.asarray(lattice_matrix, dtype=np.float64)

    if matrix_array.shape != (3, 3):
        raise ValueError(
            f"lattice_matrix must have shape (3, 3); got {matrix_array.shape}."
        )
    if frac_array.ndim not in (1, 2) or frac_array.shape[-1] != 3:
        raise ValueError(
            "frac_coords must have shape (3,) or (N, 3); "
            f"got {frac_array.shape}."
        )

    return frac_array @ matrix_array


def verify_fractional_to_cartesian(
    structure: Structure,
    atol: float = 1e-10,
) -> bool:
    """Verify that NumPy matrix multiplication matches ``pymatgen`` coordinates."""
    numpy_cart = fractional_to_cartesian_numpy(
        structure.frac_coords,
        structure.lattice.matrix,
    )
    return bool(np.allclose(numpy_cart, structure.cart_coords, atol=atol))


def summarize_structure(
    structure: Structure,
    structure_type: str,
) -> CrystalSummary:
    """Extract key lattice and coordinate properties from a ``Structure``."""
    normalized_type = structure_type.strip().upper()
    title = CUBIC_STRUCTURE_TITLES.get(normalized_type, normalized_type)
    a = float(structure.lattice.a)
    model_note = str(
        structure.properties.get(
            "model_note",
            EDUCATIONAL_MODEL_NOTE.format(a=a),
        )
    )

    return CrystalSummary(
        structure_type=normalized_type,
        title=title,
        model_note=model_note,
        lattice_parameters=tuple(float(x) for x in structure.lattice.abc),  # type: ignore[arg-type]
        lattice_angles=tuple(float(x) for x in structure.lattice.angles),  # type: ignore[arg-type]
        lattice_matrix=np.asarray(structure.lattice.matrix, dtype=np.float64),
        frac_coords=np.asarray(structure.frac_coords, dtype=np.float64),
        cart_coords=np.asarray(structure.cart_coords, dtype=np.float64),
        num_sites=int(structure.num_sites),
        volume=float(structure.volume),
    )


def _format_matrix(matrix: NDArray[np.float64], indent: str = "  ") -> str:
    """Format a 2D NumPy matrix into aligned rows for readable terminal output."""
    return "\n".join(
        f"{indent}[ " + "  ".join(f"{val:8.4f}" for val in row) + " ]"
        for row in matrix
    )


def format_structure_summary(summary: CrystalSummary) -> str:
    """Format a ``CrystalSummary`` into a clear human-readable report block."""
    a, b, c = summary.lattice_parameters
    alpha, beta, gamma = summary.lattice_angles
    lines = [
        f"=== {summary.title} ===",
        f"Note                        : {summary.model_note}",
        f"Lattice parameters (a,b,c)  : ({a:.4f}, {b:.4f}, {c:.4f}) A",
        f"Lattice angles (a,b,g)      : ({alpha:.2f}, {beta:.2f}, {gamma:.2f}) deg",
        f"Atomic sites (conv. cell)   : {summary.num_sites}",
        f"Unit cell volume            : {summary.volume:.4f} A^3",
        "Lattice matrix (rows = a1, a2, a3 in A):",
        _format_matrix(summary.lattice_matrix),
        "Fractional atomic coordinates (u, v, w):",
        _format_matrix(summary.frac_coords),
        "Cartesian atomic coordinates (x, y, z in A):",
        _format_matrix(summary.cart_coords),
    ]
    return "\n".join(lines)


def display_ideal_cubic_structures(
    lattice_constant: float = DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER,
    species: str | DummySpecies | None = None,
) -> list[CrystalSummary]:
    """Construct, inspect, and print summaries for SC, BCC, and FCC models."""
    structures = build_all_ideal_cubic_structures(
        lattice_constant=lattice_constant,
        species=species,
    )
    summaries: list[CrystalSummary] = []

    print("=" * 72)
    print("AlloyScope Phase 1 — Idealised Cubic Crystal Structure Comparison")
    print(
        f"Notice: These are idealised educational models at a = {lattice_constant:.2f} A,"
    )
    print("NOT experimentally measured material structures.")
    print("=" * 72)

    for name, structure in structures.items():
        summary = summarize_structure(structure, structure_type=name)
        matches_pymatgen = verify_fractional_to_cartesian(structure)
        summaries.append(summary)
        print()
        print(format_structure_summary(summary))
        print(f"NumPy vs. pymatgen coords match : {matches_pymatgen}")

    return summaries


if __name__ == "__main__":
    display_ideal_cubic_structures()
