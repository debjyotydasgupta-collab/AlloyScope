"""Phase 9 — Thermodynamic Convex Hull & Competing Phase Analysis.

Constructs local binary, ternary, and multicomponent phase diagrams from the
curated Materials Project formation-energy ground-state catalog using
``pymatgen.analysis.phase_diagram``, evaluates distance above the convex hull,
and identifies competing equilibrium decomposition phases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd
import plotly.graph_objects as go
from pymatgen.analysis.phase_diagram import PDEntry, PDPlotter, PhaseDiagram
from pymatgen.core import Composition

from src.alloy_designer import load_design_catalog, parse_element_fractions


@dataclass
class ConvexHullReport:
    """Convex-hull phase stability summary for a custom or reference composition."""

    formula: str
    elements: tuple[str, ...]
    num_elements: int
    predicted_ef_ev_atom: float
    hull_energy_ev_atom: float
    signed_e_above_hull_ev_atom: float
    n_catalog_entries: int
    n_stable_phases: int
    decomposition_df: pd.DataFrame
    phase_diagram: PhaseDiagram | None
    system_entries_df: pd.DataFrame
    stability_note: str


def _build_system_entries(
    elements: tuple[str, ...],
    catalog_df: pd.DataFrame,
) -> tuple[list[PDEntry], pd.DataFrame]:
    """Extract all catalog phases inside ``elements`` and pin elemental refs at 0.0."""
    el_set = set(elements)
    matched_rows: list[dict[str, object]] = []
    entries: list[PDEntry] = []

    for _, row in catalog_df.iterrows():
        chemsys_raw = str(row.get("chemsys", ""))
        row_els = {s.strip() for s in chemsys_raw.split("-") if s.strip()}
        if not row_els or not row_els.issubset(el_set):
            continue
        ef_val = pd.to_numeric(row.get("formation_energy_ev_atom"), errors="coerce")
        if pd.isna(ef_val):
            continue

        formula_str = str(row.get("formula", "")).strip()
        try:
            comp = Composition(formula_str)
        except Exception:
            continue

        # Standardize elemental reference endpoints to exactly 0.0 eV/atom
        if len(comp.elements) == 1:
            continue

        total_ef = float(ef_val) * float(comp.num_atoms)
        mat_id = str(row.get("material_id", formula_str))
        entries.append(PDEntry(comp, total_ef, name=f"{comp.reduced_formula} ({mat_id})"))
        matched_rows.append(
            {
                "material_id": mat_id,
                "formula": comp.reduced_formula,
                "crystal_system": row.get("crystal_system", "Unknown"),
                "formation_energy_ev_atom": float(ef_val),
                "energy_above_hull_ev_atom": row.get("energy_above_hull_ev_atom", 0.0),
            }
        )

    for sym in elements:
        entries.append(PDEntry(Composition(sym), 0.0, name=f"{sym} (elemental ref)"))
        matched_rows.append(
            {
                "material_id": f"ref-{sym}",
                "formula": sym,
                "crystal_system": "Elemental Ref",
                "formation_energy_ev_atom": 0.0,
                "energy_above_hull_ev_atom": 0.0,
            }
        )

    sys_df = (
        pd.DataFrame(matched_rows)
        .sort_values("formation_energy_ev_atom", ascending=True)
        .reset_index(drop=True)
    )
    return entries, sys_df


def analyze_convex_hull_stability(
    composition_input: Mapping[str, float] | str,
    predicted_ef_ev_atom: float,
    catalog_df: pd.DataFrame | None = None,
) -> ConvexHullReport:
    """Compute convex-hull reference energy and competing phases for any composition."""
    comp, _ = parse_element_fractions(composition_input)
    elements = tuple(sorted(el.symbol for el in comp.elements))
    n_el = len(elements)

    if n_el == 1:
        sym = elements[0]
        decomp_df = pd.DataFrame(
            [
                {
                    "Competing Phase": f"{sym} (elemental ref)",
                    "Formula": sym,
                    "Molar Fraction": 1.0,
                    "Formation Energy (eV/atom)": 0.0,
                }
            ]
        )
        return ConvexHullReport(
            formula=comp.reduced_formula,
            elements=elements,
            num_elements=1,
            predicted_ef_ev_atom=float(predicted_ef_ev_atom),
            hull_energy_ev_atom=0.0,
            signed_e_above_hull_ev_atom=float(predicted_ef_ev_atom),
            n_catalog_entries=1,
            n_stable_phases=1,
            decomposition_df=decomp_df,
            phase_diagram=None,
            system_entries_df=pd.DataFrame(),
            stability_note="Pure elemental system (elemental reference state = 0.000 eV/atom).",
        )

    active_catalog = load_design_catalog() if catalog_df is None else catalog_df
    entries, sys_df = _build_system_entries(elements, catalog_df=active_catalog)
    pd_diag = PhaseDiagram(entries)

    hull_e = float(pd_diag.get_hull_energy_per_atom(comp))
    signed_above = float(predicted_ef_ev_atom) - hull_e
    decomp_map = pd_diag.get_decomposition(comp)

    decomp_rows = [
        {
            "Competing Phase": entry.name,
            "Formula": entry.composition.reduced_formula,
            "Molar Fraction": round(float(frac), 4),
            "Formation Energy (eV/atom)": round(float(entry.energy_per_atom), 4),
        }
        for entry, frac in decomp_map.items()
    ]
    decomp_df = (
        pd.DataFrame(decomp_rows)
        .sort_values("Molar Fraction", ascending=False)
        .reset_index(drop=True)
    )

    n_compound_entries = max(0, len(entries) - n_el)
    if signed_above <= 0.025:
        verdict = (
            f"Near/Below Catalog Convex Hull (`ΔE_hull_est = {signed_above:+.3f} eV/atom`): "
            "thermodynamically competitive with existing catalog phases (within ML MAE)."
        )
    elif signed_above <= 0.10:
        verdict = (
            f"Moderately Metastable (`ΔE_hull_est = {signed_above:+.3f} eV/atom`): "
            "may form via rapid cooling / solid-solution mixing entropy (`-TΔS_mix`) at high T."
        )
    else:
        verdict = (
            f"Above Catalog Hull (`ΔE_hull_est = {signed_above:+.3f} eV/atom`): "
            "equilibrium favours decomposition into the competing phases listed below."
        )

    if n_compound_entries == 0:
        verdict += (
            f" *(Note: no multi-element compounds in `{'-'.join(elements)}` were present "
            "in the local catalog, so hull compares only against elemental endpoints.)*"
        )

    return ConvexHullReport(
        formula=comp.reduced_formula,
        elements=elements,
        num_elements=n_el,
        predicted_ef_ev_atom=float(predicted_ef_ev_atom),
        hull_energy_ev_atom=hull_e,
        signed_e_above_hull_ev_atom=signed_above,
        n_catalog_entries=len(entries),
        n_stable_phases=len(pd_diag.stable_entries),
        decomposition_df=decomp_df,
        phase_diagram=pd_diag,
        system_entries_df=sys_df,
        stability_note=verdict,
    )


def build_phase_diagram_plotly(report: ConvexHullReport) -> go.Figure:
    """Create a Plotly Binary/Ternary Convex Hull diagram (or decomposition bar for >=4D)."""
    if report.phase_diagram is not None and report.num_elements in (2, 3):
        pd_diag = report.phase_diagram
        fig = PDPlotter(pd_diag, backend="plotly").get_plot()
        comp = Composition(report.formula)
        ordered_els = [el.symbol for el in pd_diag.elements]

        if report.num_elements == 2:
            x_frac = float(comp.get_atomic_fraction(ordered_els[1]))
            fig.add_trace(
                go.Scatter(
                    x=[x_frac],
                    y=[report.predicted_ef_ev_atom],
                    mode="markers+text",
                    name=f"Your Design: {report.formula}",
                    text=[f"  ★ {report.formula}"],
                    textposition="top right",
                    marker=dict(
                        symbol="star",
                        size=15,
                        color="#dc2626",
                        line=dict(color="#111827", width=1.2),
                    ),
                )
            )
            fig.update_layout(
                title=f"Binary Convex Hull Phase Diagram ({'-'.join(ordered_els)})",
                height=460,
                margin=dict(l=30, r=20, t=55, b=35),
            )
            return fig

        a_f = float(comp.get_atomic_fraction(ordered_els[0]))
        b_f = float(comp.get_atomic_fraction(ordered_els[1]))
        c_f = float(comp.get_atomic_fraction(ordered_els[2]))
        fig.add_trace(
            go.Scatterternary(
                a=[a_f],
                b=[b_f],
                c=[c_f],
                mode="markers+text",
                name=f"Your Design: {report.formula}",
                text=[f"★ {report.formula}"],
                textposition="top center",
                marker=dict(
                    symbol="star",
                    size=16,
                    color="#dc2626",
                    line=dict(color="#111827", width=1.2),
                ),
            )
        )
        fig.update_layout(
            title=f"Ternary Convex Hull Phase Diagram ({'-'.join(ordered_els)})",
            height=500,
            margin=dict(l=30, r=30, t=55, b=35),
        )
        return fig

    # Fallback bar chart for 1-component or >=4-component systems (e.g. Cantor HEAs)
    fig = go.Figure()
    if not report.decomposition_df.empty:
        fig.add_trace(
            go.Bar(
                x=report.decomposition_df["Molar Fraction"] * 100.0,
                y=report.decomposition_df["Competing Phase"],
                orientation="h",
                text=[f"{v * 100:.1f}%" for v in report.decomposition_df["Molar Fraction"]],
                textposition="auto",
                marker=dict(color="#1f6feb", opacity=0.88),
            )
        )
    fig.update_layout(
        title=f"Equilibrium Phase Decomposition Shares ({report.formula})",
        xaxis_title="Equilibrium Molar Fraction (%)",
        yaxis_title="Competing Phase",
        height=320,
        margin=dict(l=20, r=20, t=48, b=35),
    )
    return fig
