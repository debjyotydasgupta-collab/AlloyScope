"""Machine learning feature engineering, training, evaluation, and inference.

Phase 7 module for AlloyScope. Combines compositional descriptors (computed
from chemical formulas via ``pymatgen``) with Phase 3 crystallographic
descriptors to train and cross-validate regression models predicting:
    1. Bulk Modulus ``K_VRH`` (GPa)
    2. Formation Energy ``Delta E_f`` (eV/atom)
    3. DFT Band Gap ``E_g`` (eV)

Anti-leakage design:
    Each target specification explicitly restricts input features to
    compositional + structural descriptors and excludes derived or sibling
    electronic/mechanical/thermodynamic target columns (e.g., ``shear_modulus``
    is excluded when predicting ``bulk_modulus``; ``is_metal`` is excluded when
    predicting ``band_gap``; ``energy_above_hull`` is excluded when predicting
    ``formation_energy``).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Structure
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DATA_DIR
from src.crystal_analysis import CrystalAnalysisReport, analyze_crystal_structure

COMPOSITIONAL_FEATURES: tuple[str, ...] = (
    "num_elements",
    "comp_mean_atomic_number",
    "comp_std_atomic_number",
    "comp_mean_atomic_mass",
    "comp_mean_electronegativity",
    "comp_std_electronegativity",
    "comp_mean_atomic_radius",
    "comp_mean_row",
    "comp_mean_group",
    "comp_fraction_metal",
)

STRUCTURAL_ML_FEATURES: tuple[str, ...] = (
    "volume_per_atom_ang3",
    "atomic_number_density_per_ang3",
    "calculated_density_g_cm3",
    "nearest_neighbor_distance_ang",
    "mean_first_shell_cn",
    "mean_hoppe_econ",
    "spacegroup_number",
)

CATEGORICAL_ML_FEATURES: tuple[str, ...] = ("crystal_system",)

ALL_NUMERIC_ML_FEATURES: tuple[str, ...] = (
    COMPOSITIONAL_FEATURES + STRUCTURAL_ML_FEATURES
)

MODEL_NAMES: tuple[str, ...] = (
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "Ridge Baseline",
)


@dataclass(frozen=True)
class TargetSpec:
    """Configuration defining a prediction target and safe input features."""

    column: str
    label: str
    unit: str
    positive_only: bool = False
    max_value: float | None = None
    description: str = ""


ML_TARGET_SPECS: dict[str, TargetSpec] = {
    "bulk_modulus_vrh_gpa": TargetSpec(
        column="bulk_modulus_vrh_gpa",
        label="Bulk Modulus K_VRH (GPa)",
        unit="GPa",
        positive_only=True,
        max_value=600.0,
        description="Hydrostatic elastic stiffness from composition and crystal packing.",
    ),
    "formation_energy_ev_atom": TargetSpec(
        column="formation_energy_ev_atom",
        label="Formation Energy Delta E_f (eV/atom)",
        unit="eV/atom",
        positive_only=False,
        description="Thermodynamic formation enthalpy relative to pure elements.",
    ),
    "band_gap_ev": TargetSpec(
        column="band_gap_ev",
        label="DFT Band Gap E_g (eV)",
        unit="eV",
        positive_only=False,
        description="Electronic band gap from electronegativity, bond length, and coordination.",
    ),
}


@dataclass
class MLTrainingResult:
    """Fitted ML pipeline alongside holdout, cross-validation, and importance metrics."""

    target_column: str
    target_label: str
    unit: str
    model_name: str
    n_total: int
    n_train: int
    n_test: int
    holdout_r2: float
    holdout_mae: float
    holdout_rmse: float
    cv_r2_mean: float
    cv_r2_std: float
    cv_mae_mean: float
    cv_rmse_mean: float
    predictions_df: pd.DataFrame
    feature_importances_df: pd.DataFrame
    pipeline: Pipeline
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    group_cv_r2_mean: float | None = None
    group_cv_mae_mean: float | None = None


def _weighted_mean_and_std(
    values: Sequence[float | None],
    weights: Sequence[float],
) -> tuple[float, float]:
    """Compute composition-weighted mean and standard deviation cleanly."""
    valid_pairs = [
        (float(v), float(w))
        for v, w in zip(values, weights)
        if v is not None and not math.isnan(float(v))
    ]
    if not valid_pairs:
        return math.nan, math.nan

    vals = np.array([pair[0] for pair in valid_pairs], dtype=np.float64)
    wts = np.array([pair[1] for pair in valid_pairs], dtype=np.float64)
    wt_sum = float(np.sum(wts))
    if wt_sum <= 0:
        return math.nan, math.nan

    mean_val = float(np.sum(vals * wts) / wt_sum)
    var_val = float(np.sum(wts * ((vals - mean_val) ** 2)) / wt_sum)
    return mean_val, float(math.sqrt(max(0.0, var_val)))


def extract_composition_features(formula: str) -> dict[str, float]:
    """Extract elemental summary descriptors from a chemical formula."""
    comp = Composition(str(formula))
    fracs = comp.fractional_composition
    elements = list(fracs.elements)
    weights = [float(fracs[el]) for el in elements]

    z_mean, z_std = _weighted_mean_and_std([el.Z for el in elements], weights)
    mass_mean, _ = _weighted_mean_and_std(
        [float(el.atomic_mass) for el in elements], weights
    )
    en_mean, en_std = _weighted_mean_and_std(
        [getattr(el, "X", None) for el in elements], weights
    )
    radii = [
        el.atomic_radius
        if el.atomic_radius is not None
        else getattr(el, "atomic_radius_calculated", None)
        for el in elements
    ]
    radius_mean, _ = _weighted_mean_and_std(radii, weights)
    row_mean, _ = _weighted_mean_and_std([el.row for el in elements], weights)
    group_mean, _ = _weighted_mean_and_std([el.group for el in elements], weights)
    metal_frac = float(
        sum(w for el, w in zip(elements, weights) if bool(el.is_metal))
    )

    return {
        "num_elements": float(len(elements)),
        "comp_mean_atomic_number": z_mean,
        "comp_std_atomic_number": z_std,
        "comp_mean_atomic_mass": mass_mean,
        "comp_mean_electronegativity": en_mean,
        "comp_std_electronegativity": en_std,
        "comp_mean_atomic_radius": radius_mean,
        "comp_mean_row": row_mean,
        "comp_mean_group": group_mean,
        "comp_fraction_metal": metal_frac,
    }


def featurize_materials_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Append compositional descriptor columns to an AlloyScope analysis table."""
    if df.empty:
        enriched = df.copy()
        for col in COMPOSITIONAL_FEATURES:
            enriched[col] = pd.Series(dtype="float64")
        return enriched

    comp_rows = [
        extract_composition_features(formula)
        for formula in df["formula"].astype(str)
    ]
    comp_df = pd.DataFrame(comp_rows, index=df.index)

    enriched = df.copy()
    for col in COMPOSITIONAL_FEATURES:
        enriched[col] = pd.to_numeric(comp_df[col], errors="coerce")

    for col in STRUCTURAL_ML_FEATURES:
        if col in enriched.columns:
            enriched[col] = pd.to_numeric(enriched[col], errors="coerce")

    return enriched


def _create_estimator(model_name: str, random_state: int = 42) -> Any:
    """Instantiate a scikit-learn regression estimator by display name."""
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=250,
            random_state=random_state,
            n_jobs=1,
        )
    if model_name == "Extra Trees":
        return ExtraTreesRegressor(
            n_estimators=250,
            random_state=random_state,
            n_jobs=1,
        )
    if model_name == "Gradient Boosting":
        return HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            random_state=random_state,
        )
    if model_name == "Ridge Baseline":
        return Ridge(alpha=1.0)

    available = ", ".join(MODEL_NAMES)
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {available}.")


def build_regression_pipeline(
    model_name: str,
    numeric_features: Sequence[str] = ALL_NUMERIC_ML_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_ML_FEATURES,
    random_state: int = 42,
) -> Pipeline:
    """Build a leakage-free scikit-learn preprocessing + estimator Pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(numeric_features)),
            ("cat", categorical_transformer, list(categorical_features)),
        ]
    )
    estimator = _create_estimator(model_name=model_name, random_state=random_state)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )


def get_target_spec(target_column: str) -> TargetSpec:
    """Look up a registered ML target specification."""
    if target_column not in ML_TARGET_SPECS:
        available = ", ".join(ML_TARGET_SPECS)
        raise ValueError(
            f"Unsupported ML target '{target_column}'. Available: {available}."
        )
    return ML_TARGET_SPECS[target_column]


def prepare_target_dataset(
    df: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:
    """Featurize and filter rows having valid ground-truth values for a target."""
    spec = get_target_spec(target_column)
    featurized = featurize_materials_dataframe(df)

    if spec.column not in featurized.columns:
        raise ValueError(f"Target column '{spec.column}' missing from dataset.")

    featurized[spec.column] = pd.to_numeric(featurized[spec.column], errors="coerce")
    valid = featurized.dropna(subset=[spec.column]).copy()
    if spec.positive_only:
        valid = valid[valid[spec.column] > 0].copy()
    if spec.max_value is not None:
        valid = valid[valid[spec.column] <= spec.max_value].copy()
    return valid.reset_index(drop=True)


def train_and_evaluate_model(
    df: pd.DataFrame,
    target_column: str,
    model_name: str = "Random Forest",
    test_size: float = 0.20,
    cv_folds: int = 5,
    random_state: int = 42,
) -> MLTrainingResult:
    """Train, cross-validate, and evaluate an ML model for a chosen target."""
    spec = get_target_spec(target_column)
    valid_df = prepare_target_dataset(df, target_column=target_column)
    if len(valid_df) < 10:
        raise ValueError(
            f"Need at least 10 valid materials to train '{target_column}'; "
            f"found {len(valid_df)}."
        )

    num_feats = tuple(c for c in ALL_NUMERIC_ML_FEATURES if c in valid_df.columns)
    cat_feats = tuple(c for c in CATEGORICAL_ML_FEATURES if c in valid_df.columns)
    feature_cols = list(num_feats + cat_feats)

    X = valid_df[feature_cols]
    y = valid_df[spec.column].astype(float)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        valid_df.index,
        test_size=test_size,
        random_state=random_state,
    )

    pipeline = build_regression_pipeline(
        model_name=model_name,
        numeric_features=num_feats,
        categorical_features=cat_feats,
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    holdout_r2 = float(r2_score(y_test, y_pred_test))
    holdout_mae = float(mean_absolute_error(y_test, y_pred_test))
    holdout_rmse = float(root_mean_squared_error(y_test, y_pred_test))

    # 5-fold cross-validation across all valid materials
    n_splits = min(cv_folds, len(valid_df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        build_regression_pipeline(
            model_name=model_name,
            numeric_features=num_feats,
            categorical_features=cat_feats,
            random_state=random_state,
        ),
        X,
        y,
        cv=kf,
        scoring={
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        },
        n_jobs=1,
    )

    # GroupKFold by chemical system / formula exposes polymorph leakage cleanly
    group_cv_r2: float | None = None
    group_cv_mae: float | None = None
    group_col = "chemsys" if "chemsys" in valid_df.columns else (
        "formula" if "formula" in valid_df.columns else None
    )
    if group_col is not None:
        groups = valid_df[group_col].astype(str)
        n_group_splits = min(cv_folds, int(groups.nunique()))
        if n_group_splits >= 2:
            gkf = GroupKFold(n_splits=n_group_splits)
            g_scores = cross_validate(
                build_regression_pipeline(
                    model_name=model_name,
                    numeric_features=num_feats,
                    categorical_features=cat_feats,
                    random_state=random_state,
                ),
                X,
                y,
                groups=groups,
                cv=gkf,
                scoring={
                    "r2": "r2",
                    "neg_mae": "neg_mean_absolute_error",
                },
                n_jobs=1,
            )
            group_cv_r2 = float(np.mean(g_scores["test_r2"]))
            group_cv_mae = float(-np.mean(g_scores["test_neg_mae"]))

    # Permutation importance on the held-out test set across input columns
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=8,
        random_state=random_state,
        scoring="r2",
        n_jobs=1,
    )
    importances_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Combined train + test prediction DataFrame for parity plots
    train_part = valid_df.loc[idx_train, ["material_id", "formula", "material_category"]].copy()
    train_part["actual"] = y_train.values
    train_part["predicted"] = y_pred_train
    train_part["residual"] = train_part["predicted"] - train_part["actual"]
    train_part["split"] = "Train"

    test_part = valid_df.loc[idx_test, ["material_id", "formula", "material_category"]].copy()
    test_part["actual"] = y_test.values
    test_part["predicted"] = y_pred_test
    test_part["residual"] = test_part["predicted"] - test_part["actual"]
    test_part["split"] = "Test (Holdout)"

    predictions_df = pd.concat([train_part, test_part], ignore_index=True)

    return MLTrainingResult(
        target_column=spec.column,
        target_label=spec.label,
        unit=spec.unit,
        model_name=model_name,
        n_total=len(valid_df),
        n_train=len(X_train),
        n_test=len(X_test),
        holdout_r2=holdout_r2,
        holdout_mae=holdout_mae,
        holdout_rmse=holdout_rmse,
        cv_r2_mean=float(np.mean(cv_scores["test_r2"])),
        cv_r2_std=float(np.std(cv_scores["test_r2"])),
        cv_mae_mean=float(-np.mean(cv_scores["test_neg_mae"])),
        cv_rmse_mean=float(-np.mean(cv_scores["test_neg_rmse"])),
        predictions_df=predictions_df,
        feature_importances_df=importances_df,
        pipeline=pipeline,
        numeric_features=num_feats,
        categorical_features=cat_feats,
        group_cv_r2_mean=group_cv_r2,
        group_cv_mae_mean=group_cv_mae,
    )


def benchmark_models_for_target(
    df: pd.DataFrame,
    target_column: str,
    model_names: Sequence[str] = MODEL_NAMES,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, MLTrainingResult]]:
    """Train and compare all candidate ML models for a single target property."""
    rows: list[dict[str, Any]] = []
    results: dict[str, MLTrainingResult] = {}

    for name in model_names:
        res = train_and_evaluate_model(
            df=df,
            target_column=target_column,
            model_name=name,
            random_state=random_state,
        )
        results[name] = res
        rows.append(
            {
                "target": res.target_column,
                "target_label": res.target_label,
                "model": res.model_name,
                "n_total": res.n_total,
                "holdout_r2": res.holdout_r2,
                "holdout_mae": res.holdout_mae,
                "holdout_rmse": res.holdout_rmse,
                "cv_r2_mean": res.cv_r2_mean,
                "cv_r2_std": res.cv_r2_std,
                "cv_mae_mean": res.cv_mae_mean,
                "cv_rmse_mean": res.cv_rmse_mean,
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    return summary_df, results


def run_full_ml_benchmark(
    df: pd.DataFrame,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Benchmark all ML models across K_VRH, Delta E_f, and E_g."""
    frames = []
    for target_col in ML_TARGET_SPECS:
        summary_df, _ = benchmark_models_for_target(df, target_column=target_col)
        frames.append(summary_df)

    combined = pd.concat(frames, ignore_index=True)
    target_path = (
        PROCESSED_DATA_DIR / "ml_benchmark_metrics.csv"
        if output_csv is None
        else Path(output_csv)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target_path, index=False, encoding="utf-8")
    return combined


def predict_from_structure(
    structure: Structure,
    trained_result: MLTrainingResult,
    report: CrystalAnalysisReport | None = None,
) -> float:
    """Predict a target property for any ``Structure`` using a fitted pipeline."""
    active_report = (
        report
        if report is not None
        else analyze_crystal_structure(structure, local_env_sites=set())
    )
    formula = structure.composition.reduced_formula
    comp_feats = extract_composition_features(formula)
    row: dict[str, Any] = {
        **comp_feats,
        "volume_per_atom_ang3": active_report.geometric.volume_per_atom_ang3,
        "atomic_number_density_per_ang3": active_report.geometric.atomic_number_density_per_ang3,
        "calculated_density_g_cm3": active_report.geometric.calculated_density_g_cm3,
        "nearest_neighbor_distance_ang": active_report.geometric.nearest_neighbor_distance_ang,
        "mean_first_shell_cn": active_report.mean_first_shell_cn,
        "mean_hoppe_econ": active_report.mean_hoppe_econ,
        "spacegroup_number": active_report.symmetry.spacegroup_number,
        "crystal_system": active_report.symmetry.crystal_system.title(),
    }
    feature_cols = list(
        trained_result.numeric_features + trained_result.categorical_features
    )
    X_single = pd.DataFrame([{col: row.get(col) for col in feature_cols}])
    return float(trained_result.pipeline.predict(X_single)[0])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to benchmark all ML models on crystal_analysis_summary.csv."""
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 7 — ML Property Prediction Benchmark"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROCESSED_DATA_DIR / "crystal_analysis_summary.csv",
        help="Path to crystal_analysis_summary.csv",
    )
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    bench_df = run_full_ml_benchmark(df)
    print(f"Trained & evaluated ML suite on {len(df)} materials:")
    print(
        bench_df[
            [
                "target",
                "model",
                "n_total",
                "holdout_r2",
                "holdout_mae",
                "cv_r2_mean",
                "cv_mae_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
