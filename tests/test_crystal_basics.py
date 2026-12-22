"""Automated pytest validation suite for AlloyScope Phase 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from src.config import get_mp_api_key, get_project_config
from src.crystal_basics import (
    build_all_ideal_cubic_structures,
    build_ideal_cubic_structure,
    fractional_to_cartesian_numpy,
    summarize_structure,
    verify_fractional_to_cartesian,
)


@pytest.mark.parametrize(
    ("structure_type", "expected_sites"),
    [
        ("SC", 1),
        ("BCC", 2),
        ("FCC", 4),
    ],
)
def test_conventional_unit_cell_site_counts(
    structure_type: str,
    expected_sites: int,
) -> None:
    """Verify SC has 1, BCC has 2, and FCC has 4 sites per conventional cell."""
    structure = build_ideal_cubic_structure(structure_type)
    assert structure.num_sites == expected_sites
    summary = summarize_structure(structure, structure_type)
    assert summary.num_sites == expected_sites
    assert structure.properties["is_idealised_educational_model"] is True


@pytest.mark.parametrize("structure_type", ["SC", "BCC", "FCC"])
@pytest.mark.parametrize("lattice_constant", [4.0, 3.5, 5.25])
def test_cubic_unit_cell_volume_equals_a_cubed(
    structure_type: str,
    lattice_constant: float,
) -> None:
    """Verify unit cell volume equals a^3 across cubic types and parameters."""
    structure = build_ideal_cubic_structure(
        structure_type=structure_type,
        lattice_constant=lattice_constant,
    )
    expected_volume = lattice_constant**3
    assert structure.volume == pytest.approx(expected_volume, rel=1e-12)
    assert structure.lattice.abc == pytest.approx(
        (lattice_constant, lattice_constant, lattice_constant)
    )
    assert structure.lattice.angles == pytest.approx((90.0, 90.0, 90.0))


def test_build_all_ideal_cubic_structures_defaults() -> None:
    """Verify default builder creates SC, BCC, and FCC at a = 4.0 A."""
    structures = build_all_ideal_cubic_structures()
    assert list(structures.keys()) == ["SC", "BCC", "FCC"]
    assert structures["SC"].num_sites == 1
    assert structures["BCC"].num_sites == 2
    assert structures["FCC"].num_sites == 4
    for struct in structures.values():
        assert struct.volume == pytest.approx(64.0)


@pytest.mark.parametrize(
    ("structure_type", "expected_cart"),
    [
        ("SC", [[0.0, 0.0, 0.0]]),
        ("BCC", [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
        (
            "FCC",
            [
                [0.0, 0.0, 0.0],
                [0.0, 2.0, 2.0],
                [2.0, 0.0, 2.0],
                [2.0, 2.0, 0.0],
            ],
        ),
    ],
)
def test_fractional_to_cartesian_cubic_structures(
    structure_type: str,
    expected_cart: list[list[float]],
) -> None:
    """Verify NumPy and pymatgen fractional-to-Cartesian conversion at a = 4.0 A."""
    structure = build_ideal_cubic_structure(structure_type, lattice_constant=4.0)
    numpy_cart = fractional_to_cartesian_numpy(
        structure.frac_coords,
        structure.lattice.matrix,
    )
    assert np.allclose(numpy_cart, expected_cart, atol=1e-12)
    assert np.allclose(structure.cart_coords, expected_cart, atol=1e-12)
    assert verify_fractional_to_cartesian(structure) is True


def test_fractional_to_cartesian_general_triclinic_lattice() -> None:
    """Verify row-vector NumPy conversion matches pymatgen for non-orthogonal cells."""
    lattice = Lattice.from_parameters(
        a=3.2,
        b=4.1,
        c=5.0,
        alpha=78.0,
        beta=84.0,
        gamma=110.0,
    )
    frac_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.5, 0.75],
            [0.8, 0.1, 0.4],
        ]
    )
    structure = Structure(lattice, ["X", "X", "X"], frac_points)

    numpy_batch = fractional_to_cartesian_numpy(frac_points, lattice.matrix)
    assert np.allclose(numpy_batch, structure.cart_coords, atol=1e-12)

    single_frac = np.array([0.25, 0.5, 0.75])
    numpy_single = fractional_to_cartesian_numpy(single_frac, lattice.matrix)
    pymatgen_single = lattice.get_cartesian_coords(single_frac)
    assert np.allclose(numpy_single, pymatgen_single, atol=1e-12)


def test_invalid_inputs_raise_value_error() -> None:
    """Verify defensive validation on lattice parameters, types, and shapes."""
    with pytest.raises(ValueError, match="positive"):
        build_ideal_cubic_structure("SC", lattice_constant=0.0)

    with pytest.raises(ValueError, match="Unsupported cubic structure type"):
        build_ideal_cubic_structure("HCP")

    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        fractional_to_cartesian_numpy([0.0, 0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(ValueError, match=r"\(3,\) or \(N, 3\)"):
        fractional_to_cartesian_numpy([0.0, 0.0], np.eye(3))


def test_config_works_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Phase 1 configuration works cleanly when MP_API_KEY is unset."""
    monkeypatch.delenv("MP_API_KEY", raising=False)
    missing_env = tmp_path / ".env.missing"

    assert get_mp_api_key(required=False, env_path=missing_env) is None
    cfg = get_project_config(env_path=missing_env)
    assert cfg.mp_api_key_configured is False
    assert cfg.default_lattice_parameter == pytest.approx(4.0)

    with pytest.raises(ValueError, match="MP_API_KEY"):
        get_mp_api_key(required=True, env_path=missing_env)


def test_config_ignores_placeholder_and_reads_valid_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify placeholder keys are ignored and real env keys are read."""
    placeholder_env = tmp_path / ".env.placeholder"
    placeholder_env.write_text(
        "MP_API_KEY=your_materials_project_api_key_here\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("MP_API_KEY", raising=False)
    assert get_mp_api_key(required=False, env_path=placeholder_env) is None

    monkeypatch.setenv("MP_API_KEY", "test_key_value_not_real")
    assert get_mp_api_key(required=True, env_path=placeholder_env) == "test_key_value_not_real"
