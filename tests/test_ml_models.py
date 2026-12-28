"""Automated pytest suite for Phase 7 Machine Learning property models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from src.dashboard_helpers import (
    build_feature_importance_plotly,
    build_ml_parity_plotly,
)
from src.ml_models import (
    ALL_NUMERIC_ML_FEATURES,
    ML_TARGET_SPECS,
    benchmark_models_for_target,
    extract_composition_features,
    featurize_materials_dataframe,
    predict_from_structure,
    prepare_target_dataset,
    run_full_ml_benchmark,
    train_and_evaluate_model,
)


def _synthetic_ml_dataframe(n_rows: int = 36) -> pd.DataFrame:
    """Build deterministic synthetic materials data for fast offline ML tests."""
    rng = np.random.default_rng(42)
    formulas = ["Fe", "Cu", "Al", "Ti", "Ni", "TiC", "SiC", "WC", "Al2O3", "MgO", "TiN", "Ni3Al"]
    systems = ["Cubic", "Hexagonal", "Trigonal", "Tetragonal"]
    cats = ["Pure Metals", "Ceramics & Carbides", "Ceramics & Oxides", "Intermetallics"]

    rows = []
    for idx in range(n_rows):
        formula = formulas[idx % len(formulas)]
        d_nn = float(1.8 + 1.2 * (idx % 5) / 4.0 + rng.normal(0, 0.03))
        cn = float(4.0 + 2.0 * (idx % 5))
        vol_atom = float(8.5 + 1.4 * (idx % 6))
        num_dens = 1.0 / vol_atom
        density = float(3.2 + 0.6 * (idx % 8))
        # Smooth physical-like relationships for testing learnability
        k_vrh = float(280.0 - 45.0 * (d_nn - 1.8) + 250.0 * num_dens + rng.normal(0, 4.0))
        if idx == 3:
            k_vrh = -5.0  # Invalid DFT negative modulus that must be filtered
        delta_ef = float(-3.5 if "O" in formula else (-0.8 if "C" in formula or "N" in formula else -0.1))
        e_g = float(4.2 if "O" in formula else (1.5 if formula == "SiC" else 0.0))

        rows.append(
            {
                "material_id": f"mp-syn-{idx}",
                "formula": formula,
                "material_category": cats[idx % len(cats)],
                "spacegroup_number": 225 if idx % 2 == 0 else 194,
                "crystal_system": systems[idx % len(systems)],
                "volume_per_atom_ang3": vol_atom,
                "atomic_number_density_per_ang3": num_dens,
                "calculated_density_g_cm3": density,
                "nearest_neighbor_distance_ang": d_nn,
                "mean_first_shell_cn": cn,
                "mean_hoppe_econ": cn + 0.2,
                "bulk_modulus_vrh_gpa": k_vrh,
                "shear_modulus_vrh_gpa": 999.0,  # Must NOT be used as input feature
                "formation_energy_ev_atom": delta_ef,
                "energy_above_hull_ev_atom": 0.0,  # Must NOT be used as input feature
                "band_gap_ev": e_g,
                "is_metal": e_g == 0.0,  # Must NOT be used as input feature
            }
        )
    return pd.DataFrame(rows)


def test_composition_feature_extraction() -> None:
    """Verify weighted elemental descriptors on pure metal and binary ceramic."""
    fe_feats = extract_composition_features("Fe")
    assert fe_feats["num_elements"] == 1.0
    assert fe_feats["comp_mean_atomic_number"] == pytest.approx(26.0)
    assert fe_feats["comp_std_atomic_number"] == pytest.approx(0.0)
    assert fe_feats["comp_fraction_metal"] == pytest.approx(1.0)

    al2o3_feats = extract_composition_features("Al2O3")
    assert al2o3_feats["num_elements"] == 2.0
    assert al2o3_feats["comp_fraction_metal"] == pytest.approx(0.4)
    assert al2o3_feats["comp_std_electronegativity"] > 0.5


def test_target_preparation_filters_non_positive_bulk_modulus_and_no_leakage() -> None:
    """Verify K<=0 rows are excluded and forbidden sibling targets are never features."""
    df = _synthetic_ml_dataframe()
    prepared_k = prepare_target_dataset(df, "bulk_modulus_vrh_gpa")
    assert len(prepared_k) == len(df) - 1
    assert (prepared_k["bulk_modulus_vrh_gpa"] > 0).all()

    forbidden = {"shear_modulus_vrh_gpa", "energy_above_hull_ev_atom", "is_metal", "pugh_k_over_g_ratio"}
    assert forbidden.isdisjoint(set(ALL_NUMERIC_ML_FEATURES))


@pytest.mark.parametrize("target_col", list(ML_TARGET_SPECS.keys()))
def test_train_evaluate_and_predict_from_structure(target_col: str) -> None:
    """Verify pipeline training, CV metrics, parity Plotly charts, and live inference."""
    df = _synthetic_ml_dataframe(n_rows=36)
    res = train_and_evaluate_model(
        df=df,
        target_column=target_col,
        model_name="Random Forest",
        cv_folds=4,
    )
    assert res.n_total >= 35
    assert np.isfinite(res.holdout_r2)
    assert np.isfinite(res.cv_mae_mean) and res.cv_mae_mean >= 0
    assert res.group_cv_r2_mean is not None and np.isfinite(res.group_cv_r2_mean)
    assert set(res.predictions_df["split"]) == {"Train", "Test (Holdout)"}
    assert not res.feature_importances_df.empty

    parity_fig = build_ml_parity_plotly(
        res.predictions_df,
        res.target_label,
        res.model_name,
        res.holdout_r2,
        res.holdout_mae,
    )
    imp_fig = build_feature_importance_plotly(res.feature_importances_df)
    assert len(parity_fig.data) >= 2
    assert len(imp_fig.data) == 1

    fe_struct = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    pred = predict_from_structure(fe_struct, trained_result=res)
    assert np.isfinite(pred)


def test_benchmark_all_models_and_export(tmp_path: Path) -> None:
    """Verify full 4-model benchmark comparison and CSV export."""
    df = _synthetic_ml_dataframe(n_rows=36)
    summary, models = benchmark_models_for_target(df, "formation_energy_ev_atom")
    assert len(summary) == 4
    assert set(models.keys()) == {"Random Forest", "Extra Trees", "Gradient Boosting", "Ridge Baseline"}

    out_csv = tmp_path / "ml_benchmark_metrics.csv"
    full_bench = run_full_ml_benchmark(df, output_csv=out_csv)
    assert out_csv.exists()
    assert len(full_bench) == 12  # 3 targets * 4 models
