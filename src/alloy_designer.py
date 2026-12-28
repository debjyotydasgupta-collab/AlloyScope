"""Phase 8 — Custom Alloy & Compound Designer, Composition ML & Prototype Studio.

Combines physical-metallurgy descriptors (Hume-Rothery size mismatch ``delta``,
Valence Electron Concentration ``VEC``, electronegativity spread, mixing entropy)
with composition-only ``scikit-learn`` pipelines evaluated via ``GroupKFold``
(grouped by chemical system ``chemsys`` to prevent polymorph leakage) and
a Vegard-scaled 3D candidate crystal prototype builder.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element, Lattice, Structure
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DATA_DIR, get_mp_api_key

CATALOG_CSV_PATH: Path = PROCESSED_DATA_DIR / "ml_materials_catalog.csv"
ALLOY_CV_METRICS_PATH: Path = PROCESSED_DATA_DIR / "alloy_design_cv_metrics.csv"

EXCLUDED_CATALOG_ELEMENTS: tuple[str, ...] = (
    "He", "Ne", "Ar", "Kr", "Xe", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
    "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Po", "At", "Tc", "Pm",
)

CATALOG_SUMMARY_FIELDS: tuple[str, ...] = (
    "material_id",
    "formula_pretty",
    "chemsys",
    "nelements",
    "nsites",
    "volume",
    "density",
    "density_atomic",
    "symmetry",
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    "band_gap",
    "is_metal",
    "bulk_modulus",
    "shear_modulus",
    "deprecated",
)

METALLURGY_NUMERIC_FEATURES: tuple[str, ...] = (
    "num_elements",
    "comp_mean_atomic_number",
    "comp_std_atomic_number",
    "comp_mean_atomic_mass",
    "comp_mean_electronegativity",
    "comp_std_electronegativity",
    "comp_range_electronegativity",
    "comp_mean_atomic_radius",
    "comp_delta_radius_pct",
    "comp_mean_row",
    "comp_mean_group",
    "comp_mean_vec",
    "comp_std_vec",
    "comp_mixing_entropy_r",
    "comp_fraction_metal",
    "comp_estimated_packing_density",
)

CRYSTAL_SYSTEM_CLASSES: tuple[str, ...] = (
    "Cubic",
    "Hexagonal",
    "Tetragonal",
    "Orthorhombic",
    "Trigonal",
    "Monoclinic",
    "Triclinic",
)


@dataclass(frozen=True)
class AlloyTargetSpec:
    """Configuration for a composition-only ML regression target."""

    column: str
    label: str
    unit: str
    positive_only: bool = False
    max_value: float | None = None
    non_negative: bool = False


ALLOY_TARGET_SPECS: dict[str, AlloyTargetSpec] = {
    "bulk_modulus_vrh_gpa": AlloyTargetSpec(
        column="bulk_modulus_vrh_gpa",
        label="Bulk Modulus K_VRH",
        unit="GPa",
        positive_only=True,
        max_value=600.0,
    ),
    "shear_modulus_vrh_gpa": AlloyTargetSpec(
        column="shear_modulus_vrh_gpa",
        label="Shear Modulus G_VRH",
        unit="GPa",
        positive_only=True,
        max_value=600.0,
    ),
    "formation_energy_ev_atom": AlloyTargetSpec(
        column="formation_energy_ev_atom",
        label="Formation Energy Delta E_f",
        unit="eV/atom",
    ),
    "band_gap_ev": AlloyTargetSpec(
        column="band_gap_ev",
        label="DFT Band Gap E_g",
        unit="eV",
        non_negative=True,
    ),
}


@dataclass(frozen=True)
class HumeRotheryAssessment:
    """Physical metallurgy and solid-solution diagnostics for a composition."""

    vec: float
    delta_radius_pct: float
    delta_electronegativity: float
    mixing_entropy_r: float
    metal_fraction: float
    is_metallic_blend: bool
    suggested_metallic_lattice: str
    solid_solution_likelihood: str
    metallurgy_summary: str


@dataclass
class CompositionPropertyModel:
    """Trained composition-only property regressor with CV & GroupKFold metrics."""

    target_column: str
    target_label: str
    unit: str
    n_formulas: int
    n_chemsys: int
    kfold_r2: float | None
    kfold_mae: float | None
    group_cv_r2: float | None
    group_cv_mae: float | None
    pipeline: Pipeline
    feature_columns: tuple[str, ...]
    feature_importances_df: pd.DataFrame


@dataclass
class CompositionStructureClassifier:
    """Trained composition-only crystal-system classifier."""

    n_formulas: int
    n_chemsys: int
    stratified_accuracy: float | None
    group_cv_accuracy: float | None
    classes: tuple[str, ...]
    pipeline: Pipeline
    feature_columns: tuple[str, ...]


@dataclass
class AlloyDesignSuite:
    """Bundled Phase 8 predictive models and reference ground-state library."""

    catalog_df: pd.DataFrame
    feature_matrix_df: pd.DataFrame
    property_models: dict[str, CompositionPropertyModel]
    structure_classifier: CompositionStructureClassifier
    scaler_mean: np.ndarray
    scaler_std: np.ndarray


@dataclass
class CustomAlloyPrediction:
    """Complete ML + physical metallurgy prediction for a custom composition."""

    normalized_formula: str
    element_fractions: dict[str, float]
    features: dict[str, float]
    hume_rothery: HumeRotheryAssessment
    property_estimates: dict[str, tuple[float, float]]
    pugh_k_over_g: float | None
    mechanical_character: str
    electronic_character: str
    crystal_system_probs: pd.DataFrame
    top_crystal_system: str
    candidate_structure: Structure
    prototype_note: str
    similar_materials_df: pd.DataFrame


def element_valence_electrons(element: Element) -> float:
    """Return total s+p+d Valence Electron Concentration (Guo et al. convention)."""
    if element.is_lanthanoid or element.is_actinoid:
        return 3.0
    if element.group <= 12:
        return float(element.group)
    return float(element.group - 10)


def _element_unified_radius(element: Element) -> float | None:
    """Return empirical atomic radius in angstroms with calculated fallback."""
    if element.atomic_radius is not None:
        return float(element.atomic_radius)
    calc_r = getattr(element, "atomic_radius_calculated", None)
    if calc_r is not None:
        return float(calc_r)
    return None


def _element_metallic_or_atomic_radius(element: Element) -> float:
    """Return metallic radius for metals when available, falling back cleanly."""
    if element.is_metal:
        met_r = getattr(element, "metallic_radius", None)
        if met_r is not None:
            return float(met_r)
    unified = _element_unified_radius(element)
    return unified if unified is not None else 1.35


def parse_element_fractions(
    composition_input: Mapping[str, float] | str,
) -> tuple[Composition, dict[str, float]]:
    """Parse a formula string or `{element: amount}` mapping into normalized fractions."""
    if isinstance(composition_input, str):
        text = composition_input.strip()
        if not text:
            raise ValueError("Provide a chemical formula or select at least one element.")
        comp = Composition(text)
    elif isinstance(composition_input, Mapping):
        cleaned: dict[str, float] = {}
        for sym, amount in composition_input.items():
            val = float(amount)
            if val <= 0:
                continue
            el = Element(str(sym).strip())
            cleaned[el.symbol] = cleaned.get(el.symbol, 0.0) + val
        if not cleaned:
            raise ValueError("Select at least one element with positive composition.")
        comp = Composition(cleaned)
    else:
        raise TypeError("composition_input must be a formula string or element mapping.")

    frac_comp = comp.fractional_composition
    fractions = {el.symbol: float(frac_comp[el]) for el in frac_comp.elements}
    return comp, fractions


def _weighted_stats(
    values: Sequence[float | None],
    weights: Sequence[float],
) -> tuple[float, float, float]:
    """Return weighted (mean, std, range) ignoring missing values cleanly."""
    pairs = [
        (float(v), float(w))
        for v, w in zip(values, weights)
        if v is not None and not math.isnan(float(v))
    ]
    if not pairs:
        return math.nan, math.nan, math.nan

    vals = np.array([p[0] for p in pairs], dtype=np.float64)
    wts = np.array([p[1] for p in pairs], dtype=np.float64)
    wt_sum = float(np.sum(wts))
    if wt_sum <= 0:
        return math.nan, math.nan, math.nan

    mean_v = float(np.sum(vals * wts) / wt_sum)
    var_v = float(np.sum(wts * ((vals - mean_v) ** 2)) / wt_sum)
    range_v = float(np.max(vals) - np.min(vals))
    return mean_v, float(math.sqrt(max(0.0, var_v))), range_v


def extract_metallurgy_features(
    composition_input: Mapping[str, float] | str,
) -> dict[str, float]:
    """Compute 16 composition-only + Hume-Rothery descriptors for any composition."""
    _, fractions = parse_element_fractions(composition_input)
    elements = [Element(sym) for sym in fractions]
    weights = [fractions[sym] for sym in fractions]

    z_mean, z_std, _ = _weighted_stats([el.Z for el in elements], weights)
    mass_mean, _, _ = _weighted_stats([float(el.atomic_mass) for el in elements], weights)
    en_mean, en_std, en_range = _weighted_stats(
        [getattr(el, "X", None) for el in elements], weights
    )
    radii = [_element_unified_radius(el) for el in elements]
    r_mean, r_std, _ = _weighted_stats(radii, weights)
    delta_r_pct = (
        100.0 * (r_std / r_mean)
        if (not math.isnan(r_mean) and r_mean > 0 and not math.isnan(r_std))
        else math.nan
    )

    row_mean, _, _ = _weighted_stats([el.row for el in elements], weights)
    group_mean, _, _ = _weighted_stats([el.group for el in elements], weights)
    vec_vals = [element_valence_electrons(el) for el in elements]
    vec_mean, vec_std, _ = _weighted_stats(vec_vals, weights)

    entropy_r = float(-sum(w * math.log(w) for w in weights if w > 0.0))
    metal_frac = float(sum(w for el, w in zip(elements, weights) if bool(el.is_metal)))

    # Purely compositional sphere-packing density estimate (g/cm^3)
    # Using empirical ~0.68 packing efficiency solely as a consistent feature scale.
    valid_vol_pairs = [
        (float(el.atomic_mass), r, w)
        for el, r, w in zip(elements, radii, weights)
        if r is not None and r > 0
    ]
    if valid_vol_pairs:
        avg_mass = sum(m * w for m, _, w in valid_vol_pairs) / sum(w for _, _, w in valid_vol_pairs)
        avg_sphere_vol = sum(((4.0 / 3.0) * math.pi * (r ** 3)) * w for _, r, w in valid_vol_pairs) / sum(
            w for _, _, w in valid_vol_pairs
        )
        # 1 amu / A^3 = 1.660539 g/cm^3; approximate 0.68 packing factor
        est_density = float((avg_mass * 1.660539 * 0.68) / avg_sphere_vol)
    else:
        est_density = math.nan

    return {
        "num_elements": float(len(elements)),
        "comp_mean_atomic_number": z_mean,
        "comp_std_atomic_number": z_std,
        "comp_mean_atomic_mass": mass_mean,
        "comp_mean_electronegativity": en_mean,
        "comp_std_electronegativity": en_std,
        "comp_range_electronegativity": en_range,
        "comp_mean_atomic_radius": r_mean,
        "comp_delta_radius_pct": delta_r_pct,
        "comp_mean_row": row_mean,
        "comp_mean_group": group_mean,
        "comp_mean_vec": vec_mean,
        "comp_std_vec": vec_std,
        "comp_mixing_entropy_r": entropy_r,
        "comp_fraction_metal": metal_frac,
        "comp_estimated_packing_density": est_density,
    }


def evaluate_hume_rothery_rules(features: Mapping[str, float]) -> HumeRotheryAssessment:
    """Interpret Hume-Rothery size mismatch, VEC, and entropy physically."""
    vec = float(features.get("comp_mean_vec", 0.0))
    delta_r = float(features.get("comp_delta_radius_pct", 0.0))
    if math.isnan(delta_r):
        delta_r = 0.0
    delta_chi = float(features.get("comp_std_electronegativity", 0.0))
    if math.isnan(delta_chi):
        delta_chi = 0.0
    entropy_r = float(features.get("comp_mixing_entropy_r", 0.0))
    metal_frac = float(features.get("comp_fraction_metal", 0.0))
    is_metallic = metal_frac >= 0.85

    if is_metallic:
        if vec >= 8.0:
            lattice_hint = "FCC (Fm-3m)"
        elif vec <= 6.87:
            lattice_hint = "BCC (Im-3m)"
        else:
            lattice_hint = "Dual-Phase / HCP (BCC + FCC / P6_3/mmc)"

        if delta_r <= 4.5 and delta_chi <= 0.25:
            ss_label = "High (Random Solid Solution Favoured)"
        elif delta_r <= 6.6 and delta_chi <= 0.40:
            ss_label = "Moderate (Solid Solution / Weak Ordering)"
        else:
            ss_label = "Low (Ordered Intermetallic / Laves Phase Favoured)"

        summary = (
            f"Metallic blend (`VEC = {vec:.2f}`, `delta = {delta_r:.2f}%`, "
            f"`DeltaS_mix = {entropy_r:.2f}R`): Guo VEC rule points toward **{lattice_hint}**; "
            f"{ss_label.lower()}."
        )
    else:
        lattice_hint = "Compound / Ceramic / Covalent Lattice"
        ss_label = "Non-Metallic / Mixed Ionic-Covalent Compound"
        summary = (
            f"Compound with non-metal/metalloid character (`metal_fraction = {metal_frac:.2f}`, "
            f"`DeltaChi = {delta_chi:.2f}`): expects directional covalent/ionic coordination "
            "(carbide, nitride, oxide, or intermetallic semiconductor)."
        )

    return HumeRotheryAssessment(
        vec=vec,
        delta_radius_pct=delta_r,
        delta_electronegativity=delta_chi,
        mixing_entropy_r=entropy_r,
        metal_fraction=metal_frac,
        is_metallic_blend=is_metallic,
        suggested_metallic_lattice=lattice_hint,
        solid_solution_likelihood=ss_label,
        metallurgy_summary=summary,
    )


def deduplicate_ground_states(df: pd.DataFrame) -> pd.DataFrame:
    """Keep at most one lowest-energy ground-state entry per unique formula."""
    if df.empty or "formula" not in df.columns:
        return df.copy()

    working = df.copy()
    if "energy_above_hull_ev_atom" not in working.columns:
        working["energy_above_hull_ev_atom"] = 0.0
    if "formation_energy_ev_atom" not in working.columns:
        working["formation_energy_ev_atom"] = 0.0

    working["_sort_ehull"] = pd.to_numeric(
        working["energy_above_hull_ev_atom"], errors="coerce"
    ).fillna(999.0)
    working["_sort_ef"] = pd.to_numeric(
        working["formation_energy_ev_atom"], errors="coerce"
    ).fillna(999.0)
    if "bulk_modulus_vrh_gpa" in working.columns:
        k_num = pd.to_numeric(working["bulk_modulus_vrh_gpa"], errors="coerce")
        working["_has_k"] = ((k_num > 0) & (k_num <= 600.0)).astype(int)
    else:
        working["_has_k"] = 0

    dedup = (
        working.sort_values(
            by=["_sort_ehull", "_has_k", "_sort_ef"],
            ascending=[True, False, True],
        )
        .drop_duplicates(subset=["formula"], keep="first")
        .drop(columns=["_sort_ehull", "_sort_ef", "_has_k"])
        .reset_index(drop=True)
    )
    return dedup


def _sanitize_modulus_series(series: pd.Series) -> pd.Series:
    """Convert non-positive or diverged DFT moduli (>600 GPa) to NaN."""
    vals = pd.to_numeric(series, errors="coerce")
    return vals.where((vals > 0.0) & (vals <= 600.0), np.nan)


def load_design_catalog(
    catalog_path: Path | None = None,
    summary_path: Path | None = None,
) -> pd.DataFrame:
    """Load and merge Materials Project ground states for custom alloy ML."""
    c_path = CATALOG_CSV_PATH if catalog_path is None else Path(catalog_path)
    s_path = (
        PROCESSED_DATA_DIR / "crystal_analysis_summary.csv"
        if summary_path is None
        else Path(summary_path)
    )

    frames: list[pd.DataFrame] = []
    if c_path.exists():
        frames.append(pd.read_csv(c_path))
    if s_path.exists():
        frames.append(pd.read_csv(s_path))

    if not frames:
        raise FileNotFoundError(
            "No processed materials catalog found. Expected "
            f"{c_path} or {s_path}."
        )

    keep_cols = [
        "material_id",
        "formula",
        "chemsys",
        "material_category",
        "crystal_system",
        "spacegroup_symbol",
        "spacegroup_number",
        "formation_energy_ev_atom",
        "energy_above_hull_ev_atom",
        "band_gap_ev",
        "is_metal",
        "calculated_density_g_cm3",
        "bulk_modulus_vrh_gpa",
        "shear_modulus_vrh_gpa",
    ]
    normalized_frames = []
    for frame in frames:
        sub = frame.copy()
        if "formula" not in sub.columns and "formula_pretty" in sub.columns:
            sub["formula"] = sub["formula_pretty"]
        if "calculated_density_g_cm3" not in sub.columns and "density_g_cm3" in sub.columns:
            sub["calculated_density_g_cm3"] = sub["density_g_cm3"]
        for col in keep_cols:
            if col not in sub.columns:
                sub[col] = np.nan
        normalized_frames.append(sub[keep_cols])

    combined = pd.concat(normalized_frames, ignore_index=True)
    combined["formula"] = combined["formula"].astype(str).str.strip()
    combined = combined[combined["formula"] != ""].copy()

    # Derive chemsys deterministically if absent in synthetic/custom CSVs
    missing_chemsys = combined["chemsys"].isna() | (combined["chemsys"].astype(str).str.strip() == "")
    if missing_chemsys.any():
        derived = []
        for f in combined.loc[missing_chemsys, "formula"]:
            try:
                derived.append(Composition(str(f)).chemical_system)
            except Exception:
                derived.append(str(f))
        combined.loc[missing_chemsys, "chemsys"] = derived

    combined["bulk_modulus_vrh_gpa"] = _sanitize_modulus_series(combined["bulk_modulus_vrh_gpa"])
    combined["shear_modulus_vrh_gpa"] = _sanitize_modulus_series(combined["shear_modulus_vrh_gpa"])
    if "crystal_system" in combined.columns:
        combined["crystal_system"] = combined["crystal_system"].astype(str).str.title()

    return deduplicate_ground_states(combined)


def featurize_metallurgy_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Append the 16 composition-only metallurgy features to a materials table."""
    rows = [extract_metallurgy_features(str(f)) for f in df["formula"].astype(str)]
    feat_df = pd.DataFrame(rows, index=df.index)
    enriched = df.copy()
    for col in METALLURGY_NUMERIC_FEATURES:
        enriched[col] = pd.to_numeric(feat_df[col], errors="coerce")
    return enriched


def _train_single_property_model(
    feat_df: pd.DataFrame,
    spec: AlloyTargetSpec,
    n_estimators: int = 160,
    random_state: int = 42,
    evaluate_cv: bool = True,
    precomputed_metrics: Mapping[str, Any] | None = None,
) -> CompositionPropertyModel:
    """Train one composition-only regressor with optional KFold + GroupKFold validation."""
    sub = feat_df.copy()
    sub[spec.column] = pd.to_numeric(sub[spec.column], errors="coerce")
    sub = sub.dropna(subset=[spec.column]).copy()
    if spec.positive_only:
        sub = sub[sub[spec.column] > 0.0].copy()
    if spec.max_value is not None:
        sub = sub[sub[spec.column] <= spec.max_value].copy()
    if spec.non_negative:
        sub = sub[sub[spec.column] >= 0.0].copy()
    sub = sub.reset_index(drop=True)

    feature_cols = list(METALLURGY_NUMERIC_FEATURES)
    X = sub[feature_cols]
    y = sub[spec.column].astype(float)
    groups = sub["chemsys"].astype(str)
    unique_groups = int(groups.nunique())

    def _make_pipe() -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    ExtraTreesRegressor(
                        n_estimators=n_estimators,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    kfold_r2: float | None = None
    kfold_mae: float | None = None
    group_r2: float | None = None
    group_mae: float | None = None

    if evaluate_cv:
        n_splits = max(2, min(5, len(sub)))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        kf_scores = cross_validate(
            _make_pipe(),
            X,
            y,
            cv=kf,
            scoring={"r2": "r2", "neg_mae": "neg_mean_absolute_error"},
            n_jobs=1,
        )
        kfold_r2 = float(np.mean(kf_scores["test_r2"]))
        kfold_mae = float(-np.mean(kf_scores["test_neg_mae"]))

        n_group_splits = min(5, unique_groups)
        if n_group_splits >= 2:
            gkf = GroupKFold(n_splits=n_group_splits)
            g_scores = cross_validate(
                _make_pipe(),
                X,
                y,
                groups=groups,
                cv=gkf,
                scoring={"r2": "r2", "neg_mae": "neg_mean_absolute_error"},
                n_jobs=1,
            )
            group_r2 = float(np.mean(g_scores["test_r2"]))
            group_mae = float(-np.mean(g_scores["test_neg_mae"]))
        else:
            group_r2 = kfold_r2
            group_mae = kfold_mae
    elif precomputed_metrics:
        kfold_r2 = precomputed_metrics.get("kfold_r2")
        kfold_mae = precomputed_metrics.get("kfold_mae")
        group_r2 = precomputed_metrics.get("group_cv_r2")
        group_mae = precomputed_metrics.get("group_cv_mae")

    full_pipe = _make_pipe()
    full_pipe.fit(X, y)

    importances = full_pipe.named_steps["regressor"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return CompositionPropertyModel(
        target_column=spec.column,
        target_label=spec.label,
        unit=spec.unit,
        n_formulas=len(sub),
        n_chemsys=unique_groups,
        kfold_r2=kfold_r2,
        kfold_mae=kfold_mae,
        group_cv_r2=group_r2,
        group_cv_mae=group_mae,
        pipeline=full_pipe,
        feature_columns=tuple(feature_cols),
        feature_importances_df=imp_df,
    )


def _train_crystal_system_classifier(
    feat_df: pd.DataFrame,
    n_estimators: int = 160,
    random_state: int = 42,
    evaluate_cv: bool = True,
    precomputed_metrics: Mapping[str, Any] | None = None,
) -> CompositionStructureClassifier:
    """Train composition-only classifier across valid ground-state crystal systems."""
    sub = feat_df[feat_df["crystal_system"].isin(CRYSTAL_SYSTEM_CLASSES)].copy()
    class_counts = sub["crystal_system"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index.tolist()
    sub = sub[sub["crystal_system"].isin(valid_classes)].reset_index(drop=True)

    feature_cols = list(METALLURGY_NUMERIC_FEATURES)
    X = sub[feature_cols]
    y = sub["crystal_system"].astype(str)
    groups = sub["chemsys"].astype(str)
    unique_groups = int(groups.nunique())

    def _make_clf() -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=n_estimators,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    strat_accuracy: float | None = None
    group_accuracy: float | None = None
    if evaluate_cv:
        min_class_n = int(y.value_counts().min())
        n_splits = max(2, min(5, min_class_n))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        skf_acc = cross_validate(_make_clf(), X, y, cv=skf, scoring="accuracy", n_jobs=1)
        strat_accuracy = float(np.mean(skf_acc["test_score"]))

        n_group_splits = min(5, unique_groups)
        if n_group_splits >= 2:
            gkf = GroupKFold(n_splits=n_group_splits)
            g_acc = cross_validate(
                _make_clf(), X, y, groups=groups, cv=gkf, scoring="accuracy", n_jobs=1
            )
            group_accuracy = float(np.mean(g_acc["test_score"]))
        else:
            group_accuracy = strat_accuracy
    elif precomputed_metrics:
        strat_accuracy = precomputed_metrics.get("kfold_r2")
        group_accuracy = precomputed_metrics.get("group_cv_r2")

    full_clf = _make_clf()
    full_clf.fit(X, y)
    classes = tuple(str(c) for c in full_clf.named_steps["classifier"].classes_)

    return CompositionStructureClassifier(
        n_formulas=len(sub),
        n_chemsys=unique_groups,
        stratified_accuracy=strat_accuracy,
        group_cv_accuracy=group_accuracy,
        classes=classes,
        pipeline=full_clf,
        feature_columns=tuple(feature_cols),
    )


def load_design_cv_metrics(csv_path: Path | None = None) -> dict[str, dict[str, float]]:
    """Load precomputed Phase 8 CV/GroupKFold metrics keyed by target column."""
    target_path = ALLOY_CV_METRICS_PATH if csv_path is None else Path(csv_path)
    if not target_path.exists():
        return {}
    df = pd.read_csv(target_path)
    out: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        key = str(row["target"])
        out[key] = {
            k: float(row[k])
            for k in ("kfold_r2", "kfold_mae", "group_cv_r2", "group_cv_mae")
            if k in row and pd.notna(row[k])
        }
    return out


def save_design_cv_metrics(
    suite: AlloyDesignSuite,
    output_csv: Path | None = None,
) -> Path:
    """Persist Phase 8 CV/GroupKFold metrics for instant UI display."""
    rows: list[dict[str, Any]] = []
    for col, mod in suite.property_models.items():
        rows.append(
            {
                "target": col,
                "label": mod.target_label,
                "unit": mod.unit,
                "n_formulas": mod.n_formulas,
                "n_chemsys": mod.n_chemsys,
                "kfold_r2": mod.kfold_r2,
                "kfold_mae": mod.kfold_mae,
                "group_cv_r2": mod.group_cv_r2,
                "group_cv_mae": mod.group_cv_mae,
            }
        )
    clf = suite.structure_classifier
    rows.append(
        {
            "target": "crystal_system",
            "label": "Crystal System (7-class)",
            "unit": "accuracy",
            "n_formulas": clf.n_formulas,
            "n_chemsys": clf.n_chemsys,
            "kfold_r2": clf.stratified_accuracy,
            "kfold_mae": np.nan,
            "group_cv_r2": clf.group_cv_accuracy,
            "group_cv_mae": np.nan,
        }
    )
    target_path = ALLOY_CV_METRICS_PATH if output_csv is None else Path(output_csv)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target_path, index=False, encoding="utf-8")
    return target_path


def train_alloy_design_suite(
    catalog_df: pd.DataFrame | None = None,
    n_estimators: int = 160,
    random_state: int = 42,
    evaluate_cv: bool = True,
    cv_metrics_csv: Path | None = None,
) -> AlloyDesignSuite:
    """Train all composition-only property regressors and crystal classifier."""
    base_df = load_design_catalog() if catalog_df is None else deduplicate_ground_states(catalog_df)
    feat_df = featurize_metallurgy_dataframe(base_df)
    precomputed = {} if evaluate_cv else load_design_cv_metrics(cv_metrics_csv)

    property_models: dict[str, CompositionPropertyModel] = {}
    for col, spec in ALLOY_TARGET_SPECS.items():
        if col in feat_df.columns and feat_df[col].notna().sum() >= 10:
            property_models[col] = _train_single_property_model(
                feat_df,
                spec=spec,
                n_estimators=n_estimators,
                random_state=random_state,
                evaluate_cv=evaluate_cv,
                precomputed_metrics=precomputed.get(col),
            )

    clf = _train_crystal_system_classifier(
        feat_df,
        n_estimators=n_estimators,
        random_state=random_state,
        evaluate_cv=evaluate_cv,
        precomputed_metrics=precomputed.get("crystal_system"),
    )

    mat = feat_df[list(METALLURGY_NUMERIC_FEATURES)].astype(float).fillna(0.0).to_numpy()
    mean_vec = np.mean(mat, axis=0)
    std_vec = np.where(np.std(mat, axis=0) > 1e-9, np.std(mat, axis=0), 1.0)

    return AlloyDesignSuite(
        catalog_df=base_df,
        feature_matrix_df=feat_df,
        property_models=property_models,
        structure_classifier=clf,
        scaler_mean=mean_vec,
        scaler_std=std_vec,
    )


def _allocate_site_species(
    fractions: Mapping[str, float],
    total_sites: int,
    seed: int = 42,
) -> list[str]:
    """Allocate integer site occupancies summing exactly to ``total_sites``."""
    ordered = sorted(fractions.items(), key=lambda kv: (-kv[1], kv[0]))
    raw_counts = [frac * total_sites for _, frac in ordered]
    int_counts = [int(math.floor(c)) for c in raw_counts]
    remainder = total_sites - sum(int_counts)

    remainders = sorted(
        enumerate(raw_counts),
        key=lambda item: -(item[1] - int_counts[item[0]]),
    )
    for idx, _ in remainders[:remainder]:
        int_counts[idx] += 1

    # Ensure every selected element gets at least 1 site if total_sites >= len(ordered)
    if total_sites >= len(ordered):
        for i, count in enumerate(int_counts):
            if count == 0:
                max_idx = int(np.argmax(int_counts))
                int_counts[max_idx] -= 1
                int_counts[i] += 1

    species_list: list[str] = []
    for (sym, _), count in zip(ordered, int_counts):
        species_list.extend([sym] * count)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(species_list))
    return [species_list[int(i)] for i in perm]


def build_candidate_prototype_structure(
    element_fractions: Mapping[str, float],
    predicted_crystal_system: str,
    hume_rothery: HumeRotheryAssessment,
) -> tuple[Structure, str]:
    """Construct a Vegard-scaled 3D candidate prototype Structure (estimate only)."""
    elements = [Element(sym) for sym in element_fractions]
    weights = [element_fractions[sym] for sym in element_fractions]
    avg_radius = sum(_element_metallic_or_atomic_radius(el) * w for el, w in zip(elements, weights))

    # Single pure element -> clean 1x1x1 conventional unit cell
    if len(element_fractions) == 1:
        sym = next(iter(element_fractions))
        if predicted_crystal_system == "Hexagonal" or "HCP" in hume_rothery.suggested_metallic_lattice:
            a = 2.0 * avg_radius
            c = a * 1.633
            struct = Structure(
                Lattice.hexagonal(a, c),
                [sym, sym],
                [[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]],
            )
            return struct, f"Estimated Vegard HCP prototype (a={a:.3f} A, c={c:.3f} A; not DFT-relaxed)"
        if "BCC" in hume_rothery.suggested_metallic_lattice:
            a = (4.0 * avg_radius) / math.sqrt(3.0)
            struct = Structure(
                Lattice.cubic(a),
                [sym, sym],
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            )
            return struct, f"Estimated Vegard BCC prototype (a={a:.3f} A; not DFT-relaxed)"
        a = 2.0 * math.sqrt(2.0) * avg_radius
        struct = Structure(
            Lattice.cubic(a),
            [sym] * 4,
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        )
        return struct, f"Estimated Vegard FCC prototype (a={a:.3f} A; not DFT-relaxed)"

    # Metallic multi-element alloy -> decorated Vegard supercell matching target ratios
    if hume_rothery.is_metallic_blend:
        if "HCP" in hume_rothery.suggested_metallic_lattice or predicted_crystal_system == "Hexagonal":
            a = 2.0 * avg_radius
            c = a * 1.633
            base = Structure(
                Lattice.hexagonal(a, c),
                ["X0+", "X0+"],
                [[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]],
            )
            base.make_supercell([3, 3, 2])
            species = _allocate_site_species(element_fractions, base.num_sites)
            struct = Structure(base.lattice, species, base.frac_coords)
            return (
                struct,
                f"Estimated Vegard HCP 3x3x2 solid-solution supercell (a_cell={a:.3f} A, {struct.num_sites} sites; not DFT-relaxed)",
            )

        if "BCC" in hume_rothery.suggested_metallic_lattice or (
            predicted_crystal_system == "Cubic" and hume_rothery.vec <= 7.4
        ):
            a = (4.0 * avg_radius) / math.sqrt(3.0)
            base = Structure(
                Lattice.cubic(a),
                ["X0+", "X0+"],
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            )
            base.make_supercell([3, 3, 2])
            species = _allocate_site_species(element_fractions, base.num_sites)
            struct = Structure(base.lattice, species, base.frac_coords)
            return (
                struct,
                f"Estimated Vegard BCC 3x3x2 alloy supercell (a_cell={a:.3f} A, {struct.num_sites} sites; not DFT-relaxed)",
            )

        a = 2.0 * math.sqrt(2.0) * avg_radius
        base = Structure(
            Lattice.cubic(a),
            ["X0+"] * 4,
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        )
        base.make_supercell([2, 2, 2])
        species = _allocate_site_species(element_fractions, base.num_sites)
        struct = Structure(base.lattice, species, base.frac_coords)
        return (
            struct,
            f"Estimated Vegard FCC 2x2x2 alloy supercell (a_cell={a:.3f} A, {struct.num_sites} sites; not DFT-relaxed)",
        )

    # Binary ordered compounds / ceramics (1:1 or 1:3)
    sorted_pairs = sorted(element_fractions.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(sorted_pairs) == 2:
        (s_major, f_major), (s_minor, f_minor) = sorted_pairs
        if 0.42 <= f_minor <= 0.58:
            r_sum = _element_metallic_or_atomic_radius(Element(s_major)) + _element_metallic_or_atomic_radius(
                Element(s_minor)
            )
            if hume_rothery.delta_electronegativity >= 0.45:
                # B1 Rocksalt prototype (CN=6)
                a = 2.0 * max(1.9, r_sum)
                struct = Structure(
                    Lattice.cubic(a),
                    [s_major] * 4 + [s_minor] * 4,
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
                return struct, f"Estimated Rocksalt (B1, Fm-3m) prototype (a={a:.3f} A; not DFT-relaxed)"
            a = (2.0 * r_sum) / math.sqrt(3.0)
            struct = Structure(
                Lattice.cubic(a),
                [s_major, s_minor],
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            )
            return struct, f"Estimated CsCl (B2, Pm-3m) ordered AB prototype (a={a:.3f} A; not DFT-relaxed)"

        if 0.20 <= f_minor <= 0.30:
            a = 2.0 * math.sqrt(2.0) * avg_radius
            struct = Structure(
                Lattice.cubic(a),
                [s_minor, s_major, s_major, s_major],
                [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
            )
            return struct, f"Estimated L1_2 (Cu3Au-type) A3B prototype (a={a:.3f} A; not DFT-relaxed)"

    # General Vegard-volume 16-site supercell shaped to predicted crystal system
    target_sites = 16
    avg_atomic_vol = sum(
        ((4.0 / 3.0) * math.pi * ((_element_unified_radius(el) or 1.2) ** 3)) * w
        for el, w in zip(elements, weights)
    ) / 0.62
    total_vol = avg_atomic_vol * target_sites
    base_len = total_vol ** (1.0 / 3.0)

    if predicted_crystal_system in ("Hexagonal", "Trigonal"):
        a = (total_vol / (1.35 * (math.sqrt(3.0) / 2.0))) ** (1.0 / 3.0)
        lattice = Lattice.hexagonal(a, 1.35 * a)
    elif predicted_crystal_system == "Tetragonal":
        a = (total_vol / 1.25) ** (1.0 / 3.0)
        lattice = Lattice.tetragonal(a, 1.25 * a)
    elif predicted_crystal_system == "Orthorhombic":
        a = base_len * 0.90
        b = base_len * 1.00
        c = total_vol / (a * b)
        lattice = Lattice.orthorhombic(a, b, c)
    else:
        lattice = Lattice.cubic(base_len)

    base = Structure(
        Lattice.cubic(1.0),
        ["X0+", "X0+"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    base.make_supercell([2, 2, 2])
    species = _allocate_site_species(element_fractions, base.num_sites)
    struct = Structure(lattice, species, base.frac_coords)
    return (
        struct,
        f"Estimated Vegard {predicted_crystal_system} {struct.num_sites}-site prototype (not DFT-relaxed)",
    )


def _predict_tree_mean_and_std(
    model: CompositionPropertyModel,
    X_row: pd.DataFrame,
) -> tuple[float, float]:
    """Return ensemble mean prediction and cross-tree standard deviation."""
    scaler = model.pipeline.named_steps["scaler"]
    imputer = model.pipeline.named_steps["imputer"]
    regressor = model.pipeline.named_steps["regressor"]

    X_trans = scaler.transform(imputer.transform(X_row[list(model.feature_columns)]))
    tree_preds = np.array([tree.predict(X_trans)[0] for tree in regressor.estimators_], dtype=np.float64)
    mean_pred = float(np.mean(tree_preds))
    std_pred = float(np.std(tree_preds))

    spec = ALLOY_TARGET_SPECS[model.target_column]
    if spec.positive_only:
        mean_pred = max(0.0, mean_pred)
    if spec.non_negative:
        mean_pred = max(0.0, mean_pred)
    return mean_pred, std_pred


def find_similar_known_materials(
    features: Mapping[str, float],
    suite: AlloyDesignSuite,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return top-k chemically closest materials from the ground-state catalog."""
    query_vec = np.array(
        [
            0.0 if math.isnan(float(features.get(col, 0.0))) else float(features.get(col, 0.0))
            for col in METALLURGY_NUMERIC_FEATURES
        ],
        dtype=np.float64,
    )
    cat_mat = (
        suite.feature_matrix_df[list(METALLURGY_NUMERIC_FEATURES)]
        .astype(float)
        .fillna(0.0)
        .to_numpy()
    )

    z_query = (query_vec - suite.scaler_mean) / suite.scaler_std
    z_cat = (cat_mat - suite.scaler_mean) / suite.scaler_std
    dists = np.linalg.norm(z_cat - z_query, axis=1)

    top_idx = np.argsort(dists)[:top_k]
    cols = [
        c
        for c in (
            "material_id",
            "formula",
            "crystal_system",
            "spacegroup_symbol",
            "formation_energy_ev_atom",
            "band_gap_ev",
            "bulk_modulus_vrh_gpa",
            "shear_modulus_vrh_gpa",
        )
        if c in suite.catalog_df.columns
    ]
    out = suite.catalog_df.iloc[top_idx][cols].copy()
    out.insert(2, "feature_distance", np.round(dists[top_idx], 3))
    return out.reset_index(drop=True)


def predict_custom_alloy(
    composition_input: Mapping[str, float] | str,
    suite: AlloyDesignSuite,
) -> CustomAlloyPrediction:
    """Predict properties, uncertainty, crystal systems, and 3D prototype for an alloy."""
    comp, fractions = parse_element_fractions(composition_input)
    feats = extract_metallurgy_features(fractions)
    hume = evaluate_hume_rothery_rules(feats)

    X_row = pd.DataFrame([{col: feats.get(col) for col in METALLURGY_NUMERIC_FEATURES}])

    estimates: dict[str, tuple[float, float]] = {}
    for target_col, model in suite.property_models.items():
        estimates[target_col] = _predict_tree_mean_and_std(model, X_row)

    pugh_ratio: float | None = None
    mech_char = "Insufficient Elastic Prediction"
    if "bulk_modulus_vrh_gpa" in estimates and "shear_modulus_vrh_gpa" in estimates:
        k_est = estimates["bulk_modulus_vrh_gpa"][0]
        g_est = estimates["shear_modulus_vrh_gpa"][0]
        if k_est > 0 and g_est > 1.0:
            pugh_ratio = float(k_est / g_est)
            mech_char = (
                "Ductile-Tending (Pugh K/G > 1.75)"
                if pugh_ratio > 1.75
                else "Brittle / Stiff Shear (Pugh K/G <= 1.75)"
            )

    eg_est = estimates.get("band_gap_ev", (0.0, 0.0))[0]
    if eg_est < 0.15 and hume.is_metallic_blend:
        elec_char = "Metallic Conductor (Predicted E_g ~ 0 eV)"
    elif eg_est < 0.25:
        elec_char = "Metallic / Narrow-Gap Semimetal"
    elif eg_est < 2.0:
        elec_char = f"Semiconductor (Predicted E_g ~ {eg_est:.2f} eV)"
    else:
        elec_char = f"Wide-Gap Insulator / Ceramic (Predicted E_g ~ {eg_est:.2f} eV)"

    clf_pipe = suite.structure_classifier.pipeline
    probs = clf_pipe.predict_proba(X_row[list(suite.structure_classifier.feature_columns)])[0]
    probs_df = (
        pd.DataFrame(
            {
                "crystal_system": list(suite.structure_classifier.classes),
                "probability": probs,
            }
        )
        .sort_values("probability", ascending=False)
        .reset_index(drop=True)
    )
    top_cs = str(probs_df.iloc[0]["crystal_system"])

    candidate_struct, proto_note = build_candidate_prototype_structure(
        element_fractions=fractions,
        predicted_crystal_system=top_cs,
        hume_rothery=hume,
    )
    similar_df = find_similar_known_materials(feats, suite=suite, top_k=5)

    return CustomAlloyPrediction(
        normalized_formula=comp.reduced_formula,
        element_fractions=fractions,
        features=feats,
        hume_rothery=hume,
        property_estimates=estimates,
        pugh_k_over_g=pugh_ratio,
        mechanical_character=mech_char,
        electronic_character=elec_char,
        crystal_system_probs=probs_df,
        top_crystal_system=top_cs,
        candidate_structure=candidate_struct,
        prototype_note=proto_note,
        similar_materials_df=similar_df,
    )


def sweep_binary_composition(
    element_a: str,
    element_b: str,
    suite: AlloyDesignSuite,
    num_steps: int = 21,
) -> pd.DataFrame:
    """Sweep A_(1-x) B_x across x in [0, 1] and predict properties + VEC."""
    el_a = Element(element_a).symbol
    el_b = Element(element_b).symbol
    if el_a == el_b:
        raise ValueError("Choose two distinct elements for a binary composition sweep.")

    xs = np.linspace(0.0, 1.0, num_steps)
    feat_rows = []
    hume_rows = []
    for x in xs:
        fracs = {el_a: float(1.0 - x), el_b: float(x)}
        cleaned = {k: v for k, v in fracs.items() if v > 1e-6}
        feats = extract_metallurgy_features(cleaned)
        hume = evaluate_hume_rothery_rules(feats)
        feat_rows.append(feats)
        hume_rows.append(hume)

    X_df = pd.DataFrame(feat_rows)[list(METALLURGY_NUMERIC_FEATURES)]
    out = pd.DataFrame(
        {
            "fraction_b": xs,
            "formula": [f"{el_a}{1.0 - x:.2f}{el_b}{x:.2f}" for x in xs],
            "vec": [h.vec for h in hume_rows],
            "delta_radius_pct": [h.delta_radius_pct for h in hume_rows],
            "suggested_lattice": [h.suggested_metallic_lattice for h in hume_rows],
        }
    )
    for col, model in suite.property_models.items():
        out[col] = model.pipeline.predict(X_df[list(model.feature_columns)])
        if ALLOY_TARGET_SPECS[col].non_negative or ALLOY_TARGET_SPECS[col].positive_only:
            out[col] = np.clip(out[col], 0.0, None)

    if {"bulk_modulus_vrh_gpa", "shear_modulus_vrh_gpa"}.issubset(out.columns):
        g_safe = np.where(out["shear_modulus_vrh_gpa"] > 1.0, out["shear_modulus_vrh_gpa"], np.nan)
        out["pugh_k_over_g_ratio"] = out["bulk_modulus_vrh_gpa"] / g_safe

    return out


def sweep_ternary_composition(
    element_a: str,
    element_b: str,
    element_c: str,
    suite: AlloyDesignSuite,
    step_pct: int = 10,
) -> pd.DataFrame:
    """Sweep a ternary simplex A-B-C cleanly on a uniform percentage grid."""
    el_a = Element(element_a).symbol
    el_b = Element(element_b).symbol
    el_c = Element(element_c).symbol
    if len({el_a, el_b, el_c}) != 3:
        raise ValueError("Choose three distinct elements for a ternary sweep.")

    grid: list[tuple[float, float, float]] = []
    for pa in range(0, 101, step_pct):
        for pb in range(0, 101 - pa, step_pct):
            pc = 100 - pa - pb
            grid.append((pa / 100.0, pb / 100.0, pc / 100.0))

    feat_rows = []
    hume_rows = []
    for fa, fb, fc in grid:
        cleaned = {k: v for k, v in ((el_a, fa), (el_b, fb), (el_c, fc)) if v > 1e-6}
        feats = extract_metallurgy_features(cleaned)
        hume_rows.append(evaluate_hume_rothery_rules(feats))
        feat_rows.append(feats)

    X_df = pd.DataFrame(feat_rows)[list(METALLURGY_NUMERIC_FEATURES)]
    out = pd.DataFrame(
        {
            el_a: [100.0 * g[0] for g in grid],
            el_b: [100.0 * g[1] for g in grid],
            el_c: [100.0 * g[2] for g in grid],
            "vec": [h.vec for h in hume_rows],
            "delta_radius_pct": [h.delta_radius_pct for h in hume_rows],
            "suggested_lattice": [h.suggested_metallic_lattice for h in hume_rows],
        }
    )
    for col, model in suite.property_models.items():
        out[col] = model.pipeline.predict(X_df[list(model.feature_columns)])
        if ALLOY_TARGET_SPECS[col].non_negative or ALLOY_TARGET_SPECS[col].positive_only:
            out[col] = np.clip(out[col], 0.0, None)

    if {"bulk_modulus_vrh_gpa", "shear_modulus_vrh_gpa"}.issubset(out.columns):
        g_safe = np.where(out["shear_modulus_vrh_gpa"] > 1.0, out["shear_modulus_vrh_gpa"], np.nan)
        out["pugh_k_over_g_ratio"] = out["bulk_modulus_vrh_gpa"] / g_safe

    return out


def _doc_field(doc: Any, name: str, default: Any = None) -> Any:
    if isinstance(doc, Mapping):
        return doc.get(name, default)
    return getattr(doc, name, default)


def _extract_vrh_modulus(val: Any) -> float:
    if val is None:
        return math.nan
    if isinstance(val, (int, float)):
        f_val = float(val)
        return f_val if 0.0 < f_val <= 600.0 else math.nan
    vrh = val.get("vrh") if isinstance(val, Mapping) else getattr(val, "vrh", None)
    if vrh is None:
        return math.nan
    f_val = float(vrh)
    return f_val if 0.0 < f_val <= 600.0 else math.nan


def acquire_balanced_ml_catalog(
    output_csv: Path | None = None,
    api_key: str | None = None,
    elastic_max_records: int = 2500,
    metal_max_records: int = 1200,
) -> pd.DataFrame:
    """Fetch a compact, diverse ground-state Materials Project catalog for ML."""
    from mp_api.client import MPRester

    resolved_key = api_key or get_mp_api_key(required=True)
    assert resolved_key is not None

    records: list[dict[str, Any]] = []
    excluded_set = set(EXCLUDED_CATALOG_ELEMENTS)
    fields = list(CATALOG_SUMMARY_FIELDS)

    with MPRester(resolved_key) as mpr:
        elastic_docs = mpr.materials.summary.search(
            is_stable=True,
            deprecated=False,
            num_elements=(1, 3),
            k_vrh=(1.0, 600.0),
            g_vrh=(1.0, 600.0),
            fields=fields,
            chunk_size=1000,
            num_chunks=max(1, math.ceil(elastic_max_records / 1000)),
        )
        metal_docs = mpr.materials.summary.search(
            is_stable=True,
            deprecated=False,
            num_elements=(1, 2),
            is_metal=True,
            fields=fields,
            chunk_size=1000,
            num_chunks=max(1, math.ceil(metal_max_records / 1000)),
        )

    for doc in list(elastic_docs) + list(metal_docs):
        if bool(_doc_field(doc, "deprecated", False)):
            continue
        chemsys_str = str(_doc_field(doc, "chemsys", ""))
        if excluded_set.intersection(chemsys_str.split("-")):
            continue
        sym = _doc_field(doc, "symmetry")
        cs_raw = _doc_field(sym, "crystal_system") if sym is not None else None
        cs_str = str(getattr(cs_raw, "value", cs_raw) or "Unknown").title()

        records.append(
            {
                "material_id": str(_doc_field(doc, "material_id", "")),
                "formula": str(_doc_field(doc, "formula_pretty", "")),
                "chemsys": str(_doc_field(doc, "chemsys", "")),
                "material_category": (
                    "Pure Metals / Alloys"
                    if bool(_doc_field(doc, "is_metal", False))
                    else "Non-Metallic / Ceramics"
                ),
                "crystal_system": cs_str,
                "spacegroup_symbol": str(_doc_field(sym, "symbol", "")) if sym is not None else "",
                "spacegroup_number": _doc_field(sym, "number", np.nan) if sym is not None else np.nan,
                "formation_energy_ev_atom": _doc_field(doc, "formation_energy_per_atom", np.nan),
                "energy_above_hull_ev_atom": _doc_field(doc, "energy_above_hull", 0.0),
                "band_gap_ev": _doc_field(doc, "band_gap", np.nan),
                "is_metal": _doc_field(doc, "is_metal", np.nan),
                "calculated_density_g_cm3": _doc_field(doc, "density", np.nan),
                "bulk_modulus_vrh_gpa": _extract_vrh_modulus(_doc_field(doc, "bulk_modulus")),
                "shear_modulus_vrh_gpa": _extract_vrh_modulus(_doc_field(doc, "shear_modulus")),
            }
        )

    raw_df = pd.DataFrame(records)
    dedup = deduplicate_ground_states(raw_df)
    target = CATALOG_CSV_PATH if output_csv is None else Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    dedup.to_csv(target, index=False, encoding="utf-8")
    return dedup


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to build the balanced catalog and report GroupKFold accuracy."""
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 8 — Custom Alloy ML & Balanced Catalog CLI"
    )
    parser.add_argument(
        "--build-catalog",
        action="store_true",
        help="Query Materials Project for stable ground-state elastic & metallic records.",
    )
    args = parser.parse_args(argv)

    if args.build_catalog:
        cat_df = acquire_balanced_ml_catalog()
        print(f"Saved {len(cat_df)} deduplicated ground-state materials to {CATALOG_CSV_PATH}")

    suite = train_alloy_design_suite()
    metrics_path = save_design_cv_metrics(suite)
    print(f"Saved Phase 8 CV metrics to {metrics_path}")
    print(
        f"\nTrained AlloyDesignSuite on {len(suite.catalog_df)} unique formulas "
        f"({suite.catalog_df['chemsys'].nunique()} unique chemsys):"
    )
    for col, mod in suite.property_models.items():
        print(
            f"  - {col:24s} | n={mod.n_formulas:4d} | KFold R2={mod.kfold_r2:.3f} "
            f"(MAE={mod.kfold_mae:.3f}) | GroupKFold R2={mod.group_cv_r2:.3f} "
            f"(MAE={mod.group_cv_mae:.3f})"
        )
    clf = suite.structure_classifier
    print(
        f"  - crystal_system ({len(clf.classes)} cls) | n={clf.n_formulas:4d} | "
        f"StratKFold acc={clf.stratified_accuracy:.3f} | "
        f"GroupKFold acc={clf.group_cv_accuracy:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
