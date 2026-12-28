"""Helper functions powering the AlloyScope Streamlit dashboard (Phase 5).

Keeps filtering, neighbour cutoff tables, interactive Plotly property plots,
and in-memory CSV/CIF export serialization decoupled from Streamlit UI code so
all behaviour remains straightforward to unit-test.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from src.crystal_analysis import analyze_crystal_structure, report_to_flat_dict
from src.crystal_basics import build_all_ideal_cubic_structures
from src.property_analysis import add_derived_mechanical_ratios
from src.visualization import CATEGORY_COLORS

PLOTTABLE_NUMERIC_COLUMNS: dict[str, str] = {
    "nearest_neighbor_distance_ang": "Nearest-Neighbour Distance d_NN (A)",
    "mean_first_shell_cn": "Mean First-Shell Coordination Number",
    "mean_hoppe_econ": "Mean Hoppe Effective CN (ECoN)",
    "volume_per_atom_ang3": "Volume per Atom (A^3/atom)",
    "atomic_number_density_per_ang3": "Atomic Number Density (atoms/A^3)",
    "calculated_density_g_cm3": "Calculated Density (g/cm^3)",
    "formation_energy_ev_atom": "Formation Energy Delta E_f (eV/atom)",
    "energy_above_hull_ev_atom": "Energy Above Hull E_hull (eV/atom)",
    "band_gap_ev": "DFT Band Gap (eV)",
    "bulk_modulus_vrh_gpa": "Bulk Modulus K_VRH (GPa)",
    "shear_modulus_vrh_gpa": "Shear Modulus G_VRH (GPa)",
    "pugh_k_over_g_ratio": "Pugh Ratio (K / G)",
    "hard_sphere_apf": "Hard-Sphere APF (Elemental Only)",
}


def filter_materials_dataframe(
    df: pd.DataFrame,
    categories: Sequence[str] | None = None,
    crystal_systems: Sequence[str] | None = None,
    stability_only: bool = False,
    metals_only: bool = False,
    max_ehull: float | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter the materials dataset cleanly based on sidebar widget values."""
    if df.empty:
        return df.copy()

    filtered = add_derived_mechanical_ratios(df)

    if categories is not None:
        if len(categories) == 0:
            return filtered.iloc[0:0].copy()
        filtered = filtered[filtered["material_category"].isin(list(categories))]

    if crystal_systems is not None:
        if len(crystal_systems) == 0:
            return filtered.iloc[0:0].copy()
        filtered = filtered[filtered["crystal_system"].isin(list(crystal_systems))]

    if stability_only and "energy_above_hull_ev_atom" in filtered.columns:
        ehull = pd.to_numeric(filtered["energy_above_hull_ev_atom"], errors="coerce")
        filtered = filtered[ehull <= 1e-6]

    if metals_only and "is_metal" in filtered.columns:
        filtered = filtered[filtered["is_metal"].fillna(False).astype(bool)]

    if max_ehull is not None and "energy_above_hull_ev_atom" in filtered.columns:
        ehull = pd.to_numeric(filtered["energy_above_hull_ev_atom"], errors="coerce")
        filtered = filtered[ehull.isna() | (ehull <= float(max_ehull) + 1e-9)]

    query = search_query.strip().lower()
    if query:
        formula_match = (
            filtered["formula"].astype(str).str.lower().str.contains(query, regex=False)
        )
        id_match = (
            filtered["material_id"].astype(str).str.lower().str.contains(query, regex=False)
        )
        sg_match = (
            filtered["spacegroup_symbol"]
            .astype(str)
            .str.lower()
            .str.contains(query, regex=False)
        )
        filtered = filtered[formula_match | id_match | sg_match]

    return filtered.reset_index(drop=True)


def compute_cutoff_neighbor_table(
    structure: Structure,
    site_index: int = 0,
    cutoff_ang: float = 3.5,
) -> pd.DataFrame:
    """Return a sorted table of periodic neighbours within ``cutoff_ang``."""
    if site_index < 0 or site_index >= structure.num_sites:
        raise IndexError(
            f"site_index {site_index} out of bounds for {structure.num_sites} sites."
        )
    if cutoff_ang <= 0:
        raise ValueError("cutoff_ang must be positive.")

    neighbors = structure.get_neighbors(structure[site_index], float(cutoff_ang))
    neighbors_sorted = sorted(neighbors, key=lambda n: n.nn_distance)

    rows: list[dict[str, Any]] = []
    for rank, nbr in enumerate(neighbors_sorted, start=1):
        species_name = (
            str(nbr.specie.symbol)
            if hasattr(nbr, "specie")
            else str(nbr.species_string)
        )
        img = tuple(int(x) for x in nbr.image)
        frac = tuple(round(float(x), 4) for x in nbr.frac_coords)
        rows.append(
            {
                "Rank": rank,
                "Species": species_name,
                "Distance (A)": round(float(nbr.nn_distance), 4),
                "Cell Image Shift": str(img),
                "Fractional Coords": str(frac),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Rank",
            "Species",
            "Distance (A)",
            "Cell Image Shift",
            "Fractional Coords",
        ],
    )


def structure_to_cif_string(
    structure: Structure,
    symprec: float | None = None,
) -> str:
    """Serialize a ``Structure`` into exact CIF text (preserving supercells)."""
    return str(CifWriter(structure, symprec=symprec))


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes for download buttons."""
    return df.to_csv(index=False).encode("utf-8")


def build_ideal_models_dataframe() -> pd.DataFrame:
    """Build a Phase 1 + Phase 3 summary table for idealised SC, BCC, and FCC."""
    rows: list[dict[str, Any]] = []
    for name, struct in build_all_ideal_cubic_structures().items():
        report = analyze_crystal_structure(struct, identifier=f"Ideal_{name}")
        row = report_to_flat_dict(report)
        row["material_category"] = "Idealised Educational Models (a = 4.0 A)"
        row["formation_energy_ev_atom"] = np.nan
        row["energy_above_hull_ev_atom"] = np.nan
        row["band_gap_ev"] = np.nan
        row["is_metal"] = None
        row["bulk_modulus_vrh_gpa"] = np.nan
        row["shear_modulus_vrh_gpa"] = np.nan
        row["pugh_k_over_g_ratio"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_property_scatter_plotly(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str | None = None,
) -> go.Figure:
    """Create an interactive Plotly scatter plot coloured by material category."""
    fig = go.Figure()

    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns '{x_col}' and '{y_col}' must exist in DataFrame.")

    clean_df = df.copy()
    clean_df[x_col] = pd.to_numeric(clean_df[x_col], errors="coerce")
    clean_df[y_col] = pd.to_numeric(clean_df[y_col], errors="coerce")
    clean_df = clean_df.dropna(subset=[x_col, y_col])

    categories = (
        clean_df["material_category"].dropna().unique()
        if "material_category" in clean_df.columns
        else ["Materials"]
    )

    for cat in categories:
        sub = (
            clean_df[clean_df["material_category"] == cat]
            if "material_category" in clean_df.columns
            else clean_df
        )
        if sub.empty:
            continue

        hover_text = [
            (
                f"<b>{row.get('material_id', '')} — {row.get('formula', '')}</b><br>"
                f"Space Group: {row.get('spacegroup_symbol', 'N/A')} ({row.get('crystal_system', 'N/A')})<br>"
                f"{PLOTTABLE_NUMERIC_COLUMNS.get(x_col, x_col)}: {row[x_col]:.4g}<br>"
                f"{PLOTTABLE_NUMERIC_COLUMNS.get(y_col, y_col)}: {row[y_col]:.4g}"
            )
            for _, row in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="markers",
                name=f"{cat} (n={len(sub)})",
                text=hover_text,
                hoverinfo="text",
                marker=dict(
                    size=10,
                    color=CATEGORY_COLORS.get(str(cat), "#1f77b4"),
                    line=dict(color="#111111", width=0.8),
                    opacity=0.88,
                ),
            )
        )

    x_label = PLOTTABLE_NUMERIC_COLUMNS.get(x_col, x_col)
    y_label = PLOTTABLE_NUMERIC_COLUMNS.get(y_col, y_col)
    fig.update_layout(
        title=title or f"{y_label} vs. {x_label}",
        xaxis_title=x_label,
        yaxis_title=y_label,
        hovermode="closest",
        height=480,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
    )
    return fig


def compute_pair_correlation_stats(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> tuple[int, float | None, float | None]:
    """Compute sample size, Pearson r, and Spearman rho for two numeric columns."""
    if x_col not in df.columns or y_col not in df.columns:
        return 0, None, None
    pair = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(pair)
    if n < 3 or pair[x_col].nunique() < 2 or pair[y_col].nunique() < 2:
        return n, None, None
    pearson_r = float(pair[x_col].corr(pair[y_col], method="pearson"))
    spearman_rho = float(pair[x_col].corr(pair[y_col], method="spearman"))
    return n, pearson_r, spearman_rho


def build_ml_parity_plotly(
    predictions_df: pd.DataFrame,
    target_label: str,
    model_name: str,
    holdout_r2: float,
    holdout_mae: float,
) -> go.Figure:
    """Create an interactive Predicted vs. DFT parity plot for train & test splits."""
    fig = go.Figure()
    if predictions_df.empty:
        return fig

    min_val = float(min(predictions_df["actual"].min(), predictions_df["predicted"].min()))
    max_val = float(max(predictions_df["actual"].max(), predictions_df["predicted"].max()))
    pad = 0.05 * (max_val - min_val if max_val > min_val else 1.0)

    fig.add_trace(
        go.Scatter(
            x=[min_val - pad, max_val + pad],
            y=[min_val - pad, max_val + pad],
            mode="lines",
            name="Ideal Parity (y = x)",
            line=dict(color="#334155", dash="dash", width=1.8),
            hoverinfo="skip",
        )
    )

    split_styles = {
        "Train": dict(color="#64748b", symbol="circle", size=7, opacity=0.45),
        "Test (Holdout)": dict(color="#2563eb", symbol="diamond", size=10, opacity=0.92),
    }

    for split_name, style in split_styles.items():
        sub = predictions_df[predictions_df["split"] == split_name]
        if sub.empty:
            continue
        hover = [
            (
                f"<b>{row['material_id']} — {row['formula']}</b> ({split_name})<br>"
                f"Category: {row.get('material_category', 'N/A')}<br>"
                f"DFT Actual: {row['actual']:.4g}<br>"
                f"ML Predicted: {row['predicted']:.4g}<br>"
                f"Residual: {row['residual']:+.4g}"
            )
            for _, row in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["actual"],
                y=sub["predicted"],
                mode="markers",
                name=f"{split_name} (n={len(sub)})",
                text=hover,
                hoverinfo="text",
                marker=dict(
                    color=style["color"],
                    symbol=style["symbol"],
                    size=style["size"],
                    opacity=style["opacity"],
                    line=dict(color="#0f172a", width=0.6),
                ),
            )
        )

    fig.update_layout(
        title=(
            f"{model_name}: {target_label}<br>"
            f"<sup>Holdout R² = {holdout_r2:.3f} | Holdout MAE = {holdout_mae:.3f}</sup>"
        ),
        xaxis_title=f"Materials Project DFT {target_label}",
        yaxis_title=f"ML Predicted {target_label}",
        height=470,
        margin=dict(l=20, r=20, t=60, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="left", x=0),
    )
    return fig


def build_feature_importance_plotly(
    importances_df: pd.DataFrame,
    top_n: int = 12,
) -> go.Figure:
    """Plot top permutation feature importances from a held-out ML evaluation."""
    fig = go.Figure()
    if importances_df.empty:
        return fig

    top_df = importances_df.head(top_n).iloc[::-1]
    fig.add_trace(
        go.Bar(
            x=top_df["importance_mean"],
            y=top_df["feature"],
            orientation="h",
            error_x=dict(type="data", array=top_df["importance_std"], visible=True),
            marker=dict(color="#2563eb", opacity=0.85),
        )
    )
    fig.update_layout(
        title=f"Top {len(top_df)} Permutation Feature Importances (Holdout R² Drop)",
        xaxis_title="Mean Importance (Decrease in R² on Shuffle)",
        yaxis_title="Input Descriptor",
        height=470,
        margin=dict(l=20, r=20, t=55, b=30),
    )
    return fig


def parse_uploaded_structure_bytes(filename: str, raw_bytes: bytes) -> Structure:
    """Parse an uploaded `.cif`, `.json` (pymatgen), or POSCAR/CONTCAR file."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded file is empty.")

    lower_name = filename.strip().lower()
    if lower_name.endswith(".cif"):
        return Structure.from_str(text, fmt="cif")
    if lower_name.endswith(".json"):
        return Structure.from_str(text, fmt="json")
    if lower_name.endswith((".vasp", ".poscar")) or "poscar" in lower_name or "contcar" in lower_name:
        return Structure.from_str(text, fmt="poscar")

    # Fallback auto-detection when extension is omitted or unusual
    for fmt in ("cif", "poscar", "json"):
        try:
            return Structure.from_str(text, fmt=fmt)
        except Exception:
            continue
    raise ValueError(
        f"Could not parse '{filename}' as CIF, VASP POSCAR, or pymatgen JSON."
    )


def build_crystal_system_prob_plotly(probs_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of predicted crystal-system probabilities."""
    fig = go.Figure()
    if probs_df.empty:
        return fig

    ordered = probs_df.iloc[::-1]
    pcts = ordered["probability"].astype(float) * 100.0
    fig.add_trace(
        go.Bar(
            x=pcts,
            y=ordered["crystal_system"],
            orientation="h",
            text=[f"{p:.1f}%" for p in pcts],
            textposition="auto",
            marker=dict(color="#1f6feb", opacity=0.88),
        )
    )
    fig.update_layout(
        title="ML Crystal System Probability Distribution",
        xaxis_title="Predicted Probability (%)",
        yaxis_title="Crystal System",
        xaxis=dict(range=[0, max(100.0, float(pcts.max()) + 10.0)]),
        height=320,
        margin=dict(l=20, r=20, t=48, b=30),
    )
    return fig


def build_binary_sweep_plotly(
    sweep_df: pd.DataFrame,
    el_a: str,
    el_b: str,
    y_col: str,
    y_label: str,
) -> go.Figure:
    """Plot predicted property trends across binary A_(1-x) B_x composition."""
    fig = go.Figure()
    if sweep_df.empty or y_col not in sweep_df.columns:
        return fig

    x_pct = sweep_df["fraction_b"].astype(float) * 100.0
    hover = [
        (
            f"<b>{row['formula']}</b><br>"
            f"{y_label}: {row[y_col]:.3g}<br>"
            f"VEC: {row['vec']:.2f} | delta: {row['delta_radius_pct']:.2f}%<br>"
            f"Hume-Rothery: {row['suggested_lattice']}"
        )
        for _, row in sweep_df.iterrows()
    ]
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df[y_col],
            mode="lines+markers",
            text=hover,
            hoverinfo="text",
            line=dict(color="#1f6feb", width=2.8),
            marker=dict(size=7, color="#0f172a"),
        )
    )
    fig.update_layout(
        title=f"Binary Sweep ({el_a}–{el_b}): {y_label}",
        xaxis_title=f"Atomic % {el_b} (remainder {el_a})",
        yaxis_title=y_label,
        height=380,
        margin=dict(l=20, r=20, t=50, b=35),
    )
    return fig


def build_ternary_sweep_plotly(
    sweep_df: pd.DataFrame,
    el_a: str,
    el_b: str,
    el_c: str,
    color_col: str,
    color_label: str,
) -> go.Figure:
    """Plot an interactive Plotly ternary scatter map across an A-B-C alloy grid."""
    fig = go.Figure()
    if sweep_df.empty or color_col not in sweep_df.columns:
        return fig

    hover = [
        (
            f"<b>{el_a}{row[el_a]:.0f}-{el_b}{row[el_b]:.0f}-{el_c}{row[el_c]:.0f}</b><br>"
            f"{color_label}: {row[color_col]:.3g}<br>"
            f"VEC: {row['vec']:.2f} | delta: {row['delta_radius_pct']:.2f}%<br>"
            f"{row['suggested_lattice']}"
        )
        for _, row in sweep_df.iterrows()
    ]
    fig.add_trace(
        go.Scatterternary(
            a=sweep_df[el_a],
            b=sweep_df[el_b],
            c=sweep_df[el_c],
            mode="markers",
            text=hover,
            hoverinfo="text",
            marker=dict(
                size=11,
                color=sweep_df[color_col],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=color_label),
                line=dict(color="#1e293b", width=0.5),
            ),
        )
    )
    fig.update_layout(
        title=f"Ternary Composition Map ({el_a}–{el_b}–{el_c}): {color_label}",
        ternary=dict(
            sum=100,
            aaxis=dict(title=f"{el_a} (%)"),
            baxis=dict(title=f"{el_b} (%)"),
            caxis=dict(title=f"{el_c} (%)"),
        ),
        height=480,
        margin=dict(l=30, r=30, t=60, b=30),
    )
    return fig
