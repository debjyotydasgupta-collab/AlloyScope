"""Automated tests for Phase 8 custom alloy designer, GroupKFold ML & prototypes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from src.alloy_designer import (
    ALLOY_TARGET_SPECS,
    METALLURGY_NUMERIC_FEATURES,
    build_candidate_prototype_structure,
    deduplicate_ground_states,
    element_valence_electrons,
    evaluate_hume_rothery_rules,
    extract_metallurgy_features,
    parse_element_fractions,
    predict_custom_alloy,
    sweep_binary_composition,
    sweep_ternary_composition,
    train_alloy_design_suite,
)
from src.dashboard_helpers import (
    build_binary_sweep_plotly,
    build_crystal_system_prob_plotly,
    build_ternary_sweep_plotly,
    parse_uploaded_structure_bytes,
    structure_to_cif_string,
)


def _synthetic_catalog_df() -> pd.DataFrame:
    """Build a deterministic ground-state + polymorph-duplicate synthetic catalog."""
    entries = [
        ("mp-s1", "Fe", "Fe", "Cubic", 0.0, 0.0, 0.0, True, 190.0, 80.0),
        ("mp-s2", "Cr", "Cr", "Cubic", 0.0, 0.0, 0.0, True, 195.0, 115.0),
        ("mp-s3", "Ni", "Ni", "Cubic", 0.0, 0.0, 0.0, True, 192.0, 75.0),
        ("mp-s4", "Ti", "Ti", "Hexagonal", 0.0, 0.0, 0.0, True, 112.0, 44.0),
        ("mp-s5", "Al", "Al", "Cubic", 0.0, 0.0, 0.0, True, 78.0, 26.0),
        ("mp-s6", "Cu", "Cu", "Cubic", 0.0, 0.0, 0.0, True, 140.0, 48.0),
        ("mp-s7", "Fe3Ni", "Fe-Ni", "Cubic", 0.0, -0.11, 0.0, True, 185.0, 74.0),
        ("mp-s8", "Ni3Al", "Al-Ni", "Cubic", 0.0, -0.42, 0.0, True, 175.0, 66.0),
        ("mp-s9", "TiAl", "Al-Ti", "Tetragonal", 0.0, -0.40, 0.0, True, 125.0, 72.0),
        ("mp-s10", "Ti3Al", "Al-Ti", "Hexagonal", 0.0, -0.28, 0.0, True, 118.0, 56.0),
        ("mp-s11", "CrFe", "Cr-Fe", "Tetragonal", 0.0, -0.05, 0.0, True, 200.0, 95.0),
        ("mp-s12", "CuZn", "Cu-Zn", "Cubic", 0.0, -0.12, 0.0, True, 115.0, 45.0),
        ("mp-s13", "FeCo", "Co-Fe", "Cubic", 0.0, -0.10, 0.0, True, 198.0, 82.0),
        ("mp-s14", "TiC", "C-Ti", "Cubic", 0.0, -0.95, 0.0, True, 250.0, 180.0),
        ("mp-s15", "WC", "C-W", "Hexagonal", 0.0, -0.45, 0.0, True, 385.0, 275.0),
        ("mp-s16", "SiC", "C-Si", "Cubic", 0.0, -0.35, 1.5, False, 215.0, 185.0),
        ("mp-s17", "SiC", "C-Si", "Hexagonal", 0.02, -0.33, 2.2, False, 212.0, 180.0),
        ("mp-s18", "TiN", "N-Ti", "Cubic", 0.0, -1.75, 0.0, True, 275.0, 195.0),
        ("mp-s19", "AlN", "Al-N", "Hexagonal", 0.0, -1.60, 4.1, False, 195.0, 120.0),
        ("mp-s20", "BN", "B-N", "Cubic", 0.0, -1.30, 4.5, False, 375.0, 340.0),
        ("mp-s21", "Al2O3", "Al-O", "Trigonal", 0.0, -3.40, 5.9, False, 238.0, 152.0),
        ("mp-s22", "MgO", "Mg-O", "Cubic", 0.0, -3.10, 4.4, False, 160.0, 118.0),
        ("mp-s23", "TiO2", "O-Ti", "Tetragonal", 0.0, -3.20, 2.1, False, 210.0, 105.0),
        ("mp-s24", "SiO2", "O-Si", "Trigonal", 0.0, -3.15, 5.7, False, 40.0, 35.0),
        ("mp-s25", "SiO2", "O-Si", "Orthorhombic", 0.04, -3.10, 5.8, False, 38.0, 32.0),
        ("mp-s26", "ZrO2", "O-Zr", "Monoclinic", 0.0, -3.65, 3.6, False, 190.0, 88.0),
    ]
    rows = []
    for mid, formula, chemsys, cs, ehull, ef, eg, is_metal, k, g in entries:
        rows.append(
            {
                "material_id": mid,
                "formula": formula,
                "chemsys": chemsys,
                "material_category": "Metals" if is_metal else "Ceramics",
                "crystal_system": cs,
                "spacegroup_symbol": "Pm-3m",
                "spacegroup_number": 221,
                "formation_energy_ev_atom": ef,
                "energy_above_hull_ev_atom": ehull,
                "band_gap_ev": eg,
                "is_metal": is_metal,
                "calculated_density_g_cm3": 5.0,
                "bulk_modulus_vrh_gpa": k,
                "shear_modulus_vrh_gpa": g,
            }
        )
    return pd.DataFrame(rows)


def test_parse_fractions_and_metallurgy_features() -> None:
    """Verify formula + mapping parsing, VEC, delta, and mixing entropy."""
    from pymatgen.core import Element

    assert element_valence_electrons(Element("Fe")) == pytest.approx(8.0)
    assert element_valence_electrons(Element("Al")) == pytest.approx(3.0)
    assert element_valence_electrons(Element("O")) == pytest.approx(6.0)

    comp, fracs = parse_element_fractions({"Fe": 60.0, "Cr": 20.0, "Ni": 20.0})
    assert sum(fracs.values()) == pytest.approx(1.0)
    assert fracs["Fe"] == pytest.approx(0.6)
    assert comp.reduced_formula == "CrFe3Ni"

    feats = extract_metallurgy_features(fracs)
    assert set(METALLURGY_NUMERIC_FEATURES).issubset(feats.keys())
    assert feats["comp_fraction_metal"] == pytest.approx(1.0)
    assert feats["comp_mixing_entropy_r"] > 0.9

    hume = evaluate_hume_rothery_rules(feats)
    assert hume.is_metallic_blend is True
    assert 6.0 < hume.vec < 9.0

    # Equimolar Cantor HEA should satisfy VEC >= 8.0 -> FCC favoured
    cantor_hume = evaluate_hume_rothery_rules(extract_metallurgy_features("CoCrFeMnNi"))
    assert cantor_hume.vec == pytest.approx(8.0)
    assert "FCC" in cantor_hume.suggested_metallic_lattice


def test_deduplicate_ground_states_removes_polymorph_overload() -> None:
    """Verify duplicate formulas collapse to lowest energy_above_hull ground states."""
    df = _synthetic_catalog_df()
    dedup = deduplicate_ground_states(df)
    assert len(dedup) == df["formula"].nunique()
    sio2_row = dedup[dedup["formula"] == "SiO2"].iloc[0]
    assert sio2_row["material_id"] == "mp-s24"


def test_train_predict_prototype_and_sweeps() -> None:
    """Verify full Phase 8 ML training, custom alloy prediction, prototypes & sweeps."""
    df = _synthetic_catalog_df()
    suite = train_alloy_design_suite(catalog_df=df, n_estimators=30, evaluate_cv=True)

    assert set(ALLOY_TARGET_SPECS.keys()).issubset(suite.property_models.keys())
    assert suite.property_models["bulk_modulus_vrh_gpa"].group_cv_r2 is not None
    assert suite.structure_classifier.group_cv_accuracy is not None

    pred = predict_custom_alloy({"Fe": 70.0, "Cr": 20.0, "Ni": 10.0}, suite=suite)
    assert pred.candidate_structure.num_sites >= 4
    assert math.isclose(sum(pred.crystal_system_probs["probability"]), 1.0, abs_tol=1e-6)
    assert pred.property_estimates["bulk_modulus_vrh_gpa"][0] > 0.0
    assert not pred.similar_materials_df.empty

    # Verify Vegard candidate prototype is CIF-serializable and round-trips cleanly
    cif_text = structure_to_cif_string(pred.candidate_structure)
    reloaded = parse_uploaded_structure_bytes("prototype.cif", cif_text.encode("utf-8"))
    assert reloaded.num_sites == pred.candidate_structure.num_sites

    # Verify POSCAR parsing too
    poscar_bytes = reloaded.to(fmt="poscar").encode("utf-8")
    reloaded_poscar = parse_uploaded_structure_bytes("POSCAR", poscar_bytes)
    assert reloaded_poscar.num_sites == reloaded.num_sites

    # Verify crystal prob Plotly + Binary & Ternary sweeps
    prob_fig = build_crystal_system_prob_plotly(pred.crystal_system_probs)
    assert len(prob_fig.data) == 1

    bin_df = sweep_binary_composition("Fe", "Ni", suite=suite, num_steps=5)
    assert len(bin_df) == 5
    bin_fig = build_binary_sweep_plotly(bin_df, "Fe", "Ni", "bulk_modulus_vrh_gpa", "K_VRH (GPa)")
    assert len(bin_fig.data) == 1

    ter_df = sweep_ternary_composition("Fe", "Cr", "Ni", suite=suite, step_pct=25)
    assert len(ter_df) == 15  # triangle grid points at 25% step
    ter_fig = build_ternary_sweep_plotly(ter_df, "Fe", "Cr", "Ni", "vec", "VEC")
    assert len(ter_fig.data) == 1
