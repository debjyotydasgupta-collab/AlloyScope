"""Static Matplotlib figures and interactive 3D Plotly crystal visualisations.

Phase 4 module for AlloyScope. Produces publication-quality static plots in
``outputs/figures/`` and interactive 3D unit-cell / supercell structures using
Plotly (ready for notebooks and Phase 5 Streamlit integration).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure
from pymatgen.core import Structure

from src.config import FIGURES_DIR, STRUCTURES_DIR
from src.crystal_analysis import analyze_crystal_structure, get_adaptive_neighbor_cutoff
from src.diffraction_and_planes import compute_hkl_plane_geometry
from src.property_analysis import load_analysis_dataset, load_structure_by_id

# Consistent colour palette across all AlloyScope categories
CATEGORY_COLORS: dict[str, str] = {
    "Pure Metals": "#1f77b4",
    "Binary Alloys": "#2ca02c",
    "Ternary Alloys": "#17becf",
    "Intermetallics": "#9467bd",
    "Ceramics & Carbides": "#d62728",
    "Ceramics & Nitrides": "#8c564b",
    "Ceramics & Oxides": "#ff7f0e",
}

ELEMENT_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
)


def _category_color(category: str) -> str:
    return CATEGORY_COLORS.get(str(category), "#7f7f7f")


def plot_coordination_distribution(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Figure:
    """Create a 2-panel figure of crystal systems and coordination numbers."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel A: Crystal system frequency across dataset
    sys_counts = df["crystal_system"].value_counts()
    axes[0].barh(
        sys_counts.index[::-1],
        sys_counts.values[::-1],
        color="#3b75af",
        edgecolor="black",
        linewidth=0.6,
    )
    axes[0].set_title("Crystal System Distribution (n = {})".format(len(df)))
    axes[0].set_xlabel("Number of Materials")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # Panel B: Mean first-shell CN across material categories (ordered)
    categories = [
        cat for cat in CATEGORY_COLORS if cat in set(df["material_category"])
    ]
    remaining = [
        cat for cat in df["material_category"].dropna().unique() if cat not in categories
    ]
    ordered_cats = categories + list(remaining)
    data_groups = [
        df.loc[df["material_category"] == cat, "mean_first_shell_cn"].dropna().values
        for cat in ordered_cats
    ]

    bp = axes[1].boxplot(
        data_groups,
        tick_labels=[c.replace("Ceramics & ", "") for c in ordered_cats],
        patch_artist=True,
        showmeans=True,
    )
    for patch, cat in zip(bp["boxes"], ordered_cats):
        patch.set_facecolor(_category_color(cat))
        patch.set_alpha(0.65)
    axes[1].set_title("First-Shell Coordination Number by Material Class")
    axes[1].set_ylabel("Mean First-Shell CN")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "AlloyScope — Symmetry & Coordination Structure Overview",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_structure_property_relationships(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Figure:
    """Plot nearest-neighbour spacing vs. bulk modulus and density relationships."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)

    categories = df["material_category"].dropna().unique()

    # Panel A: Nearest-neighbour bond length vs. Bulk Modulus (K_VRH)
    elastic_df = df.dropna(subset=["nearest_neighbor_distance_ang", "bulk_modulus_vrh_gpa"])
    for cat in categories:
        sub = elastic_df[elastic_df["material_category"] == cat]
        if sub.empty:
            continue
        axes[0].scatter(
            sub["nearest_neighbor_distance_ang"],
            sub["bulk_modulus_vrh_gpa"],
            label=f"{cat} (n={len(sub)})",
            color=_category_color(cat),
            alpha=0.82,
            edgecolors="black",
            linewidth=0.5,
            s=55,
        )
    axes[0].set_title("Bond Length vs. Bulk Modulus (K_VRH)")
    axes[0].set_xlabel("Nearest-Neighbour Distance d_NN (A)")
    axes[0].set_ylabel("Bulk Modulus K_VRH (GPa)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8, loc="upper right")

    # Panel B: Atomic number density vs. Electronic band gap
    for cat in categories:
        sub = df[df["material_category"] == cat]
        if sub.empty:
            continue
        axes[1].scatter(
            sub["atomic_number_density_per_ang3"],
            sub["band_gap_ev"],
            label=cat,
            color=_category_color(cat),
            alpha=0.82,
            edgecolors="black",
            linewidth=0.5,
            s=55,
        )
    axes[1].set_title("Atomic Packing Density vs. Band Gap")
    axes[1].set_xlabel("Atomic Number Density (atoms / A^3)")
    axes[1].set_ylabel("DFT Band Gap (eV)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        "AlloyScope — Structure–Property Relationships (DFT Materials Project Data)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_phase_stability_hull(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Figure:
    """Plot formation energy vs. energy above hull across material categories."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)

    for cat in df["material_category"].dropna().unique():
        sub = df[df["material_category"] == cat]
        ax.scatter(
            sub["energy_above_hull_ev_atom"],
            sub["formation_energy_ev_atom"],
            label=f"{cat} (n={len(sub)})",
            color=_category_color(cat),
            alpha=0.85,
            edgecolors="black",
            linewidth=0.5,
            s=60,
        )

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, label="Convex Hull (E_hull = 0)")
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_title("Thermodynamic Phase Stability: Formation Energy vs. Energy Above Hull")
    ax.set_xlabel("Energy Above Hull E_hull (eV/atom)")
    ax.set_ylabel("Formation Energy Delta E_f (eV/atom)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_density_vs_coordination(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Figure:
    """Plot calculated mass density vs. Hoppe Effective Coordination Number."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)

    for cat in df["material_category"].dropna().unique():
        sub = df[df["material_category"] == cat]
        ax.scatter(
            sub["mean_hoppe_econ"],
            sub["calculated_density_g_cm3"],
            label=f"{cat} (n={len(sub)})",
            color=_category_color(cat),
            alpha=0.85,
            edgecolors="black",
            linewidth=0.5,
            s=60,
        )

    ax.set_title("Mass Density vs. Effective Coordination Number (Hoppe ECoN)")
    ax.set_xlabel("Mean Hoppe Effective Coordination Number (ECoN)")
    ax.set_ylabel("Calculated Density (g/cm^3)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_all_static_figures(
    df: pd.DataFrame,
    figures_dir: Path | None = None,
    close_figures: bool = True,
) -> dict[str, Path]:
    """Generate and save all four Phase 4 static PNG figures."""
    target_dir = FIGURES_DIR if figures_dir is None else Path(figures_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, tuple[Any, str]] = {
        "coordination_distribution": (
            plot_coordination_distribution,
            "01_coordination_and_symmetry.png",
        ),
        "structure_property": (
            plot_structure_property_relationships,
            "02_structure_property_relationships.png",
        ),
        "phase_stability": (
            plot_phase_stability_hull,
            "03_phase_stability_hull.png",
        ),
        "density_vs_econ": (
            plot_density_vs_coordination,
            "04_density_vs_hoppe_econ.png",
        ),
    }

    saved: dict[str, Path] = {}
    for key, (plot_fn, filename) in outputs.items():
        out_path = target_dir / filename
        fig = plot_fn(df, output_path=out_path)
        if close_figures:
            plt.close(fig)
        saved[key] = out_path
    return saved


def _unit_cell_edge_segments(lattice_matrix: np.ndarray) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return x, y, z trace lists (None-separated) for the 12 unit-cell edges."""
    edge_pairs = (
        ((0, 0, 0), (1, 0, 0)),
        ((0, 0, 0), (0, 1, 0)),
        ((0, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)),
        ((0, 1, 0), (1, 1, 0)),
        ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (1, 0, 1)),
        ((0, 0, 1), (0, 1, 1)),
        ((1, 1, 0), (1, 1, 1)),
        ((1, 0, 1), (1, 1, 1)),
        ((0, 1, 1), (1, 1, 1)),
    )
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for start_f, end_f in edge_pairs:
        p0 = np.asarray(start_f, dtype=float) @ lattice_matrix
        p1 = np.asarray(end_f, dtype=float) @ lattice_matrix
        xs.extend([float(p0[0]), float(p1[0]), None])
        ys.extend([float(p0[1]), float(p1[1]), None])
        zs.extend([float(p0[2]), float(p1[2]), None])
    return xs, ys, zs


def build_3d_crystal_figure(
    structure: Structure,
    title: str | None = None,
    supercell: tuple[int, int, int] = (1, 1, 1),
    color_by: str = "species",
    show_bonds: bool = True,
    show_unit_cell: bool = True,
    show_lattice_vectors: bool = True,
    bond_rel_tol: float = 0.10,
    hkl_plane: tuple[int, int, int] | None = None,
    html_output_path: Path | None = None,
) -> go.Figure:
    """Build an interactive 3D Plotly visualisation of a unit cell or supercell.

    Parameters
    ----------
    structure:
        Periodic ``pymatgen.core.Structure`` to visualise.
    title:
        Optional figure title.
    supercell:
        Integer scaling ``(nx, ny, nz)`` along lattice vectors (default ``(1, 1, 1)``).
    color_by:
        ``"species"`` (distinct colours per chemical element) or
        ``"coordination"`` (colour scale mapped to each site's first-shell CN).
    show_bonds:
        Draw first-shell bonds inside the displayed cell/supercell.
    show_unit_cell:
        Draw the 12 edges of the displayed bounding lattice box.
    show_lattice_vectors:
        Draw labelled ``a1``, ``a2``, ``a3`` basis vectors from the origin.
    bond_rel_tol:
        Relative distance tolerance above ``d_min`` for drawing first-shell bonds.
    html_output_path:
        Optional path to save a standalone interactive HTML visualisation.
    """
    normalized_color = color_by.strip().lower()
    if normalized_color not in ("species", "coordination"):
        raise ValueError("color_by must be 'species' or 'coordination'.")
    if any(dim < 1 for dim in supercell):
        raise ValueError(f"supercell dimensions must be >= 1; got {supercell}.")

    display_struct = structure.copy()
    if supercell != (1, 1, 1):
        display_struct.make_supercell(list(supercell))

    report = analyze_crystal_structure(
        display_struct,
        shell_rel_tol=bond_rel_tol,
        local_env_sites=set(),  # Only need our fast radial CN per site
    )

    fig = go.Figure()
    lattice_matrix = np.asarray(display_struct.lattice.matrix, dtype=np.float64)

    # 1. Unit-cell / supercell bounding box
    if show_unit_cell:
        bx, by, bz = _unit_cell_edge_segments(lattice_matrix)
        fig.add_trace(
            go.Scatter3d(
                x=bx,
                y=by,
                z=bz,
                mode="lines",
                name="Cell Boundary",
                line=dict(color="#555555", width=2),
                hoverinfo="skip",
            )
        )

    # 2. Lattice basis vectors a1, a2, a3
    if show_lattice_vectors:
        vec_colors = ("#d62728", "#2ca02c", "#1f77b4")
        for idx, (label, col) in enumerate(zip(("a1", "a2", "a3"), vec_colors)):
            tip = lattice_matrix[idx]
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, float(tip[0])],
                    y=[0.0, float(tip[1])],
                    z=[0.0, float(tip[2])],
                    mode="lines+text",
                    name=f"Vector {label}",
                    text=["", label],
                    textposition="top center",
                    line=dict(color=col, width=5),
                    hovertemplate=f"{label} = ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}) A<extra></extra>",
                )
            )

    # 3. Internal first-shell bonds (direct pairs inside display cell without wrapping artifacts)
    if show_bonds and display_struct.num_sites > 1:
        cutoff = get_adaptive_neighbor_cutoff(display_struct)
        d_nn = report.geometric.nearest_neighbor_distance_ang
        max_bond = d_nn * (1.0 + bond_rel_tol)
        cart = np.asarray(display_struct.cart_coords, dtype=np.float64)
        # Draw direct Euclidean bonds inside the displayed box for clean visual polyhedra
        bond_x: list[float | None] = []
        bond_y: list[float | None] = []
        bond_z: list[float | None] = []
        for i in range(display_struct.num_sites):
            site_max = report.site_coordinations[i].nearest_distance_ang * (1.0 + bond_rel_tol)
            limit = max(max_bond, site_max)
            for j in range(i + 1, display_struct.num_sites):
                dist = float(np.linalg.norm(cart[j] - cart[i]))
                if 1e-6 < dist <= min(limit, cutoff):
                    bond_x.extend([float(cart[i, 0]), float(cart[j, 0]), None])
                    bond_y.extend([float(cart[i, 1]), float(cart[j, 1]), None])
                    bond_z.extend([float(cart[i, 2]), float(cart[j, 2]), None])
        if bond_x:
            fig.add_trace(
                go.Scatter3d(
                    x=bond_x,
                    y=bond_y,
                    z=bond_z,
                    mode="lines",
                    name="Nearest Bonds",
                    line=dict(color="rgba(120, 120, 120, 0.55)", width=3),
                    hoverinfo="skip",
                )
            )

    # 4. Atomic sites
    cart_coords = np.asarray(display_struct.cart_coords, dtype=np.float64)
    frac_coords = np.asarray(display_struct.frac_coords, dtype=np.float64)
    species_list = [sc.species for sc in report.site_coordinations]
    cn_list = [sc.first_shell_cn for sc in report.site_coordinations]
    dnn_list = [sc.nearest_distance_ang for sc in report.site_coordinations]

    hover_texts = [
        (
            f"Site {i} ({species_list[i]})<br>"
            f"Frac: ({frac_coords[i, 0]:.3f}, {frac_coords[i, 1]:.3f}, {frac_coords[i, 2]:.3f})<br>"
            f"Cart: ({cart_coords[i, 0]:.3f}, {cart_coords[i, 1]:.3f}, {cart_coords[i, 2]:.3f}) A<br>"
            f"1st-shell CN: {cn_list[i]} | d_min: {dnn_list[i]:.3f} A"
        )
        for i in range(display_struct.num_sites)
    ]

    if normalized_color == "species":
        unique_species = list(dict.fromkeys(species_list))
        for sp_idx, sp in enumerate(unique_species):
            mask = [i for i, val in enumerate(species_list) if val == sp]
            fig.add_trace(
                go.Scatter3d(
                    x=cart_coords[mask, 0],
                    y=cart_coords[mask, 1],
                    z=cart_coords[mask, 2],
                    mode="markers",
                    name=f"Species: {sp}",
                    text=[hover_texts[i] for i in mask],
                    hoverinfo="text",
                    marker=dict(
                        size=11 if display_struct.num_sites <= 32 else 7,
                        color=ELEMENT_PALETTE[sp_idx % len(ELEMENT_PALETTE)],
                        line=dict(color="#111111", width=1),
                    ),
                )
            )
    else:
        fig.add_trace(
            go.Scatter3d(
                x=cart_coords[:, 0],
                y=cart_coords[:, 1],
                z=cart_coords[:, 2],
                mode="markers",
                name="Sites (CN)",
                text=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=11 if display_struct.num_sites <= 32 else 7,
                    color=cn_list,
                    colorscale="Viridis",
                    colorbar=dict(title="1st-Shell CN"),
                    line=dict(color="#111111", width=1),
                ),
            )
        )

    # Optional crystallographic (h k l) plane sliced in the primary unit cell
    if hkl_plane is not None:
        plane_geom = compute_hkl_plane_geometry(structure, hkl=hkl_plane)
        verts = plane_geom.vertices_cart
        if len(verts) >= 3:
            n_v = len(verts)
            h_i, k_i, l_i = plane_geom.hkl
            plane_label = f"Plane ({h_i} {k_i} {l_i}) | d={plane_geom.d_hkl_ang:.3f} A"
            fig.add_trace(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=[0] * (n_v - 2),
                    j=list(range(1, n_v - 1)),
                    k=list(range(2, n_v)),
                    name=plane_label,
                    color="#14b8a6",
                    opacity=0.32,
                    showlegend=True,
                    hovertext=(
                        f"<b>{plane_label}</b><br>"
                        f"Area: {plane_geom.polygon_area_ang2:.2f} A^2<br>"
                        f"Planar density: {plane_geom.planar_density_per_ang2:.4f} atoms/A^2"
                    ),
                    hoverinfo="text",
                )
            )
            ring = np.vstack([verts, verts[0:1]])
            fig.add_trace(
                go.Scatter3d(
                    x=ring[:, 0],
                    y=ring[:, 1],
                    z=ring[:, 2],
                    mode="lines",
                    name=f"({h_i} {k_i} {l_i}) Border",
                    line=dict(color="#0f766e", width=4),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    cell_desc = "Unit Cell" if supercell == (1, 1, 1) else f"{supercell[0]}x{supercell[1]}x{supercell[2]} Supercell"
    fig_title = title or (
        f"{display_struct.composition.reduced_formula} ({report.symmetry.spacegroup_symbol}) — {cell_desc}"
    )
    fig.update_layout(
        title=fig_title,
        scene=dict(
            xaxis_title="x (A)",
            yaxis_title="y (A)",
            zaxis_title="z (A)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=45),
        legend=dict(itemsizing="constant"),
    )

    if html_output_path is not None:
        html_output_path = Path(html_output_path)
        html_output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(html_output_path), include_plotlyjs="cdn")

    return fig


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 4 — Scientific Visualisation"
    )
    parser.add_argument(
        "--generate-all",
        action="store_true",
        help="Generate all static PNG plots and sample interactive 3D HTML crystal views.",
    )
    parser.add_argument(
        "--material-id",
        type=str,
        default="mp-631",
        help="Material ID from data/structures/ to render as an interactive 3D HTML crystal.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 4 figure and 3D crystal generation."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    df = load_analysis_dataset()
    saved_figs = generate_all_static_figures(df)
    print("Generated static figures:")
    for name, path in saved_figs.items():
        print(f"  - {name}: {path}")

    if args.generate_all:
        struct = load_structure_by_id(args.material_id, structures_dir=STRUCTURES_DIR)
        html_path = FIGURES_DIR / f"{args.material_id}_3d_supercell.html"
        build_3d_crystal_figure(
            structure=struct,
            supercell=(2, 2, 2),
            color_by="species",
            html_output_path=html_path,
        )
        print(f"  - interactive_3d: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
