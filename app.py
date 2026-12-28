"""Interactive Streamlit dashboard for AlloyScope (Phase 5).

Run from the AlloyScope directory with:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st
from pymatgen.core import Structure

from src.alloy_designer import (
    AlloyDesignSuite,
    CustomAlloyPrediction,
    predict_custom_alloy,
    sweep_binary_composition,
    sweep_ternary_composition,
    train_alloy_design_suite,
)
from src.config import PROCESSED_DATA_DIR, STRUCTURES_DIR, get_mp_api_key
from src.crystal_analysis import (
    CrystalAnalysisReport,
    analyze_crystal_structure,
    batch_analyze_structures,
)
from src.crystal_basics import build_ideal_cubic_structure
from src.dashboard_helpers import (
    PLOTTABLE_NUMERIC_COLUMNS,
    build_binary_sweep_plotly,
    build_crystal_system_prob_plotly,
    build_feature_importance_plotly,
    build_ideal_models_dataframe,
    build_ml_parity_plotly,
    build_property_scatter_plotly,
    build_ternary_sweep_plotly,
    compute_cutoff_neighbor_table,
    compute_pair_correlation_stats,
    dataframe_to_csv_bytes,
    filter_materials_dataframe,
    parse_uploaded_structure_bytes,
    structure_to_cif_string,
)
from src.data_acquisition import acquire_dataset
from src.diffraction_and_planes import (
    build_xrd_plotly,
    compute_hkl_plane_geometry,
    compute_simulated_xrd,
    parse_experimental_xrd_csv,
)
from src.ml_models import (
    ML_TARGET_SPECS,
    MODEL_NAMES,
    MLTrainingResult,
    benchmark_models_for_target,
    predict_from_structure,
    train_and_evaluate_model,
)
from src.mp_client import MaterialsProjectError, get_query_preset, list_query_presets
from src.phase_stability import (
    analyze_convex_hull_stability,
    build_phase_diagram_plotly,
)
from src.property_analysis import (
    compare_materials,
    compute_structure_property_correlations,
    format_side_by_side_comparison,
    load_analysis_dataset,
    load_structure_by_id,
    summarize_by_category,
)
from src.visualization import build_3d_crystal_figure

st.set_page_config(
    page_title="AlloyScope — Materials Informatics Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_load_analysis_df() -> pd.DataFrame:
    return load_analysis_dataset(PROCESSED_DATA_DIR / "crystal_analysis_summary.csv")


@st.cache_data(show_spinner=False)
def _cached_load_ideal_df() -> pd.DataFrame:
    return build_ideal_models_dataframe()


@st.cache_resource(show_spinner=False)
def _cached_load_structure(material_id: str, is_ideal_mode: bool) -> Structure:
    if is_ideal_mode:
        struct_type = material_id.replace("Ideal_", "")
        return build_ideal_cubic_structure(struct_type)
    return load_structure_by_id(material_id, structures_dir=STRUCTURES_DIR)


@st.cache_resource(show_spinner=False)
def _cached_train_ml_model(
    n_rows_key: int,
    target_col: str,
    model_name: str,
) -> MLTrainingResult:
    full_df = _cached_load_analysis_df()
    return train_and_evaluate_model(
        df=full_df,
        target_column=target_col,
        model_name=model_name,
    )


@st.cache_data(show_spinner=False)
def _cached_benchmark_target(n_rows_key: int, target_col: str) -> pd.DataFrame:
    full_df = _cached_load_analysis_df()
    bench_df, _ = benchmark_models_for_target(full_df, target_column=target_col)
    return bench_df


@st.cache_data(show_spinner=False)
def _cached_load_precomputed_benchmarks() -> pd.DataFrame:
    bench_path = PROCESSED_DATA_DIR / "ml_benchmark_metrics.csv"
    if not bench_path.exists():
        return pd.DataFrame()
    return pd.read_csv(bench_path)


@st.cache_resource(show_spinner=False)
def _cached_analyze_by_id(material_id: str, is_ideal_mode: bool) -> CrystalAnalysisReport:
    struct = _cached_load_structure(material_id, is_ideal_mode=is_ideal_mode)
    return analyze_crystal_structure(
        struct,
        identifier=material_id,
        local_env_sites={0},
    )


@st.cache_resource(show_spinner=False)
def _cached_train_alloy_suite() -> AlloyDesignSuite:
    return train_alloy_design_suite(n_estimators=120, evaluate_cv=False)


def _render_sidebar(full_df: pd.DataFrame) -> tuple[bool, pd.DataFrame]:
    """Render sidebar mode selection, crystal/property filters, and MP refresh."""
    st.sidebar.title("AlloyScope Controls")

    dataset_mode = st.sidebar.radio(
        "Dataset Mode",
        options=[
            "Materials Project Dataset (DFT)",
            "Idealised Models (Phase 1, a = 4.0 A)",
        ],
        index=0,
    )
    is_ideal_mode = dataset_mode.startswith("Idealised")

    if is_ideal_mode:
        st.sidebar.info(
            "Idealised SC, BCC, and FCC models use a = 4.0 A and placeholder "
            "species X0+ for geometric education only."
        )
        return True, _cached_load_ideal_df()

    st.sidebar.subheader("Filter Materials")
    all_categories = sorted(full_df["material_category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Material Category",
        options=all_categories,
        default=all_categories,
    )

    all_systems = sorted(full_df["crystal_system"].dropna().unique().tolist())
    selected_systems = st.sidebar.multiselect(
        "Crystal System",
        options=all_systems,
        default=all_systems,
    )

    ehull_series = pd.to_numeric(full_df["energy_above_hull_ev_atom"], errors="coerce")
    max_ehull_bound = float(max(0.05, ehull_series.max())) if not ehull_series.dropna().empty else 0.05
    max_ehull = st.sidebar.slider(
        "Max Energy Above Hull (eV/atom)",
        min_value=0.0,
        max_value=round(max_ehull_bound, 3),
        value=round(max_ehull_bound, 3),
        step=0.005,
    )

    stability_only = st.sidebar.checkbox("Stable Ground States Only (E_hull = 0)", value=False)
    metals_only = st.sidebar.checkbox("Metals Only", value=False)
    search_query = st.sidebar.text_input(
        "Search Formula, MP-ID, or Space Group",
        placeholder="e.g. Fe, TiC, mp-13, Fm-3m",
    )

    filtered_df = filter_materials_dataframe(
        full_df,
        categories=selected_categories,
        crystal_systems=selected_systems,
        stability_only=stability_only,
        metals_only=metals_only,
        max_ehull=max_ehull,
        search_query=search_query,
    )

    with st.sidebar.expander("Materials Project Sync (Optional)", expanded=False):
        key_ready = get_mp_api_key(required=False) is not None
        st.write(f"`MP_API_KEY` Configured: **{key_ready}**")
        if not key_ready:
            st.caption(
                "Public read-only mode: browsing the curated 488-material DFT "
                "dataset (live Materials Project sync requires a configured `MP_API_KEY`)."
            )
        presets = list(list_query_presets().keys())
        chosen_preset = st.selectbox("Query Preset", options=presets, index=0)
        if st.button("Refresh Selected Preset", disabled=not key_ready):
            try:
                with st.spinner(f"Acquiring '{chosen_preset}' and running Phase 3 analysis..."):
                    acquire_dataset(get_query_preset(chosen_preset))
                    batch_analyze_structures()
                _cached_load_analysis_df.clear()
                st.success(f"Updated '{chosen_preset}'.")
                st.rerun()
            except MaterialsProjectError as exc:
                st.error(f"API sync failed: {exc}")

    return False, filtered_df


def _render_kpi_strip(filtered_df: pd.DataFrame) -> None:
    """Display high-level metrics for the active filtered dataset."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Materials Selected", len(filtered_df))
    col2.metric(
        "Crystal Systems",
        int(filtered_df["crystal_system"].nunique()) if not filtered_df.empty else 0,
    )
    mean_cn = (
        pd.to_numeric(filtered_df["mean_first_shell_cn"], errors="coerce").mean()
        if not filtered_df.empty
        else float("nan")
    )
    mean_dnn = (
        pd.to_numeric(filtered_df["nearest_neighbor_distance_ang"], errors="coerce").mean()
        if not filtered_df.empty
        else float("nan")
    )
    col3.metric(
        "Mean 1st-Shell CN",
        f"{mean_cn:.2f}" if pd.notna(mean_cn) else "N/A",
    )
    col4.metric(
        "Mean d_NN (A)",
        f"{mean_dnn:.3f}" if pd.notna(mean_dnn) else "N/A",
    )


def _render_explorer_tab(filtered_df: pd.DataFrame, is_ideal_mode: bool) -> None:
    """Tab 1: Interactive filtered table, category summaries, and CSV export."""
    st.subheader("Filtered Materials Dataset")
    display_cols = [
        col
        for col in (
            "material_id",
            "formula",
            "material_category",
            "spacegroup_symbol",
            "spacegroup_number",
            "crystal_system",
            "bravais_lattice",
            "calculated_density_g_cm3",
            "nearest_neighbor_distance_ang",
            "mean_first_shell_cn",
            "mean_hoppe_econ",
            "hard_sphere_apf",
            "formation_energy_ev_atom",
            "energy_above_hull_ev_atom",
            "band_gap_ev",
            "bulk_modulus_vrh_gpa",
            "shear_modulus_vrh_gpa",
            "pugh_k_over_g_ratio",
        )
        if col in filtered_df.columns
    ]
    st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

    st.download_button(
        label="Download Filtered Table (CSV)",
        data=dataframe_to_csv_bytes(filtered_df[display_cols]),
        file_name="alloyscope_ideal_models.csv" if is_ideal_mode else "alloyscope_filtered_materials.csv",
        mime="text/csv",
    )

    if not is_ideal_mode and not filtered_df.empty:
        st.subheader("Category Summary")
        st.dataframe(
            summarize_by_category(filtered_df).round(4),
            width="stretch",
            hide_index=True,
        )


def _render_viewer_tab(filtered_df: pd.DataFrame, is_ideal_mode: bool) -> None:
    """Tab 2: Interactive 3D Plotly viewer, nearest-neighbour cutoff, and CIF export."""
    st.subheader("3D Crystal Structure Viewer & Nearest-Neighbour Inspector")

    options = [
        f"{row['material_id']} | {row['formula']} ({row['spacegroup_symbol']})"
        for _, row in filtered_df.iterrows()
    ]
    id_lookup = {
        opt: str(row["material_id"])
        for opt, (_, row) in zip(options, filtered_df.iterrows())
    }
    default_idx = 0
    for idx, opt in enumerate(options):
        if opt.startswith("mp-631 "):
            default_idx = idx
            break

    uploaded_file = None
    with st.expander("Upload External Crystal Structure (.cif, POSCAR, .json)", expanded=False):
        uploaded_file = st.file_uploader(
            "Analyze any custom crystal structure with AlloyScope's Phase 3 & 3D engine",
            type=["cif", "json", "vasp", "poscar"],
            key="tab2_cif_uploader",
        )

    if uploaded_file is not None:
        try:
            base_structure = parse_uploaded_structure_bytes(
                uploaded_file.name, uploaded_file.getvalue()
            )
            material_id = uploaded_file.name.rsplit(".", 1)[0]
            report = analyze_crystal_structure(
                base_structure,
                identifier=material_id,
                local_env_sites={0},
            )
            st.success(
                f"Loaded uploaded structure `{uploaded_file.name}` "
                f"({base_structure.composition.reduced_formula}, {base_structure.num_sites} sites)."
            )
        except Exception as exc:
            st.error(f"Could not parse uploaded file: {exc}")
            return
    else:
        chosen_label = st.selectbox("Select Structure", options=options, index=default_idx)
        material_id = id_lookup[chosen_label]
        base_structure = _cached_load_structure(material_id, is_ideal_mode=is_ideal_mode)
        report = _cached_analyze_by_id(material_id, is_ideal_mode=is_ideal_mode)

    ctrl_col, view_col = st.columns([1, 2.3])
    with ctrl_col:
        st.markdown("**Supercell Expansion**")
        c1, c2, c3 = st.columns(3)
        nx = c1.slider("nx", min_value=1, max_value=3, value=1)
        ny = c2.slider("ny", min_value=1, max_value=3, value=1)
        nz = c3.slider("nz", min_value=1, max_value=3, value=1)

        color_by = st.radio(
            "Colour Atoms By",
            options=["species", "coordination"],
            index=0,
            horizontal=True,
        )
        show_bonds = st.checkbox("Show First-Shell Bonds", value=True)
        show_cell = st.checkbox("Show Unit-Cell Box", value=True)
        show_vectors = st.checkbox("Show Lattice Vectors (a1, a2, a3)", value=True)

        st.markdown("**Crystallographic (h k l) Plane Overlay**")
        show_hkl_plane = st.checkbox("Overlay (h k l) Plane", value=False, key="tab2_show_hkl")
        active_hkl: tuple[int, int, int] | None = None
        if show_hkl_plane:
            hp1, hp2, hp3 = st.columns(3)
            h_idx = int(hp1.number_input("h", min_value=-4, max_value=4, value=1, step=1, key="tab2_h"))
            k_idx = int(hp2.number_input("k", min_value=-4, max_value=4, value=1, step=1, key="tab2_k"))
            l_idx = int(hp3.number_input("l", min_value=-4, max_value=4, value=1, step=1, key="tab2_l"))
            if (h_idx, k_idx, l_idx) == (0, 0, 0):
                st.warning("Miller indices (h, k, l) cannot all be 0.")
            else:
                active_hkl = (h_idx, k_idx, l_idx)

        display_struct = base_structure.copy()
        if (nx, ny, nz) != (1, 1, 1):
            display_struct.make_supercell([nx, ny, nz])

        st.markdown("**Crystallographic Summary**")
        summary_md = (
            f"- **Space Group:** `{report.symmetry.spacegroup_symbol}` (#{report.symmetry.spacegroup_number})\n"
            f"- **Bravais Lattice:** {report.symmetry.bravais_lattice} (`{report.symmetry.pearson_symbol}`)\n"
            f"- **Unit-Cell Sites:** {report.geometric.num_sites} (conv: {report.symmetry.conventional_num_sites})\n"
            f"- **Shortest Distance (d_NN):** `{report.geometric.nearest_neighbor_distance_ang:.4f} A`\n"
            f"- **Mean CN (1st-Shell / ECoN):** `{report.mean_first_shell_cn:.2f}` / `{report.mean_hoppe_econ:.2f}`\n"
            f"- **Hard-Sphere APF:** `{f'{report.geometric.hard_sphere_apf:.4f}' if report.geometric.hard_sphere_apf is not None else 'N/A (multi-element)'}`\n"
            f"- **NumPy MIC == pymatgen:** `{report.pbc_distance_matrix_matches_pymatgen}`"
        )
        if active_hkl is not None:
            plane_info = compute_hkl_plane_geometry(base_structure, hkl=active_hkl)
            summary_md += (
                f"\n- **Plane ({active_hkl[0]} {active_hkl[1]} {active_hkl[2]}) d_hkl:** "
                f"`{plane_info.d_hkl_ang:.4f} A` "
                f"({plane_info.atoms_on_plane} atoms, `{plane_info.planar_density_per_ang2:.4f} atoms/A^2`)"
            )
        st.write(summary_md)

        cif_text = structure_to_cif_string(display_struct)
        st.download_button(
            label="Download Displayed Structure (CIF)",
            data=cif_text.encode("utf-8"),
            file_name=f"{material_id}_{report.formula}_{nx}x{ny}x{nz}.cif",
            mime="chemical/x-cif",
        )

    with view_col:
        fig_3d = build_3d_crystal_figure(
            structure=base_structure,
            supercell=(nx, ny, nz),
            color_by=color_by,
            show_bonds=show_bonds,
            show_unit_cell=show_cell,
            show_lattice_vectors=show_vectors,
            hkl_plane=active_hkl,
        )
        fig_3d.update_layout(height=560)
        st.plotly_chart(fig_3d, width="stretch")

    st.divider()
    with st.expander("Simulated Powder X-Ray Diffraction (XRD)", expanded=False):
        xc1, xc2, xc3 = st.columns([1, 1.4, 1.2])
        wavelength = xc1.selectbox(
            "X-Ray Source",
            options=["CuKa", "MoKa", "CoKa", "FeKa"],
            index=0,
            key="tab2_xrd_source",
        )
        t2_range = xc2.slider(
            "2-Theta Range (deg)",
            min_value=5,
            max_value=120,
            value=(10, 90),
            step=5,
            key="tab2_xrd_range",
        )
        exp_xrd_file = xc3.file_uploader(
            "Overlay Experimental XRD CSV (2theta, intensity)",
            type=["csv", "txt"],
            key="tab2_exp_xrd_upload",
        )
        exp_xrd_df = None
        if exp_xrd_file is not None:
            try:
                exp_xrd_df = parse_experimental_xrd_csv(exp_xrd_file.getvalue())
            except Exception as exc:
                st.warning(f"Could not parse experimental XRD CSV: {exc}")

        xrd_res = compute_simulated_xrd(
            base_structure,
            two_theta_min=float(t2_range[0]),
            two_theta_max=float(t2_range[1]),
            wavelength=wavelength,
        )
        if xrd_res.used_dummy_proxy:
            st.caption(
                "Idealised `X0+` placeholder sites mapped to an `Fe` scattering proxy "
                "to illustrate systematic SC / BCC / FCC Bragg absences."
            )
        xrd_fig = build_xrd_plotly(xrd_res, exp_df=exp_xrd_df)
        st.plotly_chart(xrd_fig, width="stretch")
        if not xrd_res.peaks_df.empty:
            st.dataframe(xrd_res.peaks_df.head(20), width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Nearest-Neighbour Cutoff Inspector (Periodic Boundary Conditions)**")
    n1, n2 = st.columns([1, 2])
    site_idx = n1.number_input(
        "Reference Site Index",
        min_value=0,
        max_value=max(0, base_structure.num_sites - 1),
        value=0,
        step=1,
    )
    default_cut = round(max(3.0, min(8.0, report.geometric.nearest_neighbor_distance_ang * 1.45)), 2)
    cutoff_ang = n2.slider(
        "Cutoff Radius (A)",
        min_value=1.5,
        max_value=8.0,
        value=float(default_cut),
        step=0.1,
    )
    nbr_df = compute_cutoff_neighbor_table(
        base_structure,
        site_index=int(site_idx),
        cutoff_ang=float(cutoff_ang),
    )
    species_counts = dict(sorted(Counter(nbr_df["Species"]).items())) if not nbr_df.empty else {}
    st.write(
        f"Found **{len(nbr_df)}** periodic neighbours around site `{int(site_idx)}` "
        f"within `{cutoff_ang:.2f} A`: `{species_counts}`"
    )
    st.dataframe(nbr_df, width="stretch", hide_index=True)


def _render_correlations_tab(filtered_df: pd.DataFrame, is_ideal_mode: bool) -> None:
    """Tab 3: Interactive structure-property scatter plots and correlation metrics."""
    st.subheader("Structure–Property Relationships")
    if is_ideal_mode:
        st.info(
            "Idealised Phase 1 models only hold geometric properties (a = 4.0 A). "
            "Switch to the Materials Project Dataset in the sidebar to explore "
            "structure–property correlations."
        )
        return

    available_cols = [c for c in PLOTTABLE_NUMERIC_COLUMNS if c in filtered_df.columns]
    c1, c2 = st.columns(2)
    x_default = available_cols.index("nearest_neighbor_distance_ang") if "nearest_neighbor_distance_ang" in available_cols else 0
    y_default = available_cols.index("bulk_modulus_vrh_gpa") if "bulk_modulus_vrh_gpa" in available_cols else 1

    x_col = c1.selectbox(
        "X-Axis Descriptor",
        options=available_cols,
        index=x_default,
        format_func=lambda col: PLOTTABLE_NUMERIC_COLUMNS.get(col, col),
    )
    y_col = c2.selectbox(
        "Y-Axis Property",
        options=available_cols,
        index=y_default,
        format_func=lambda col: PLOTTABLE_NUMERIC_COLUMNS.get(col, col),
    )

    n_samples, pearson_r, spearman_rho = compute_pair_correlation_stats(
        filtered_df, x_col, y_col
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Valid Pairs (n)", n_samples)
    m2.metric("Pearson r", f"{pearson_r:.3f}" if pearson_r is not None else "N/A")
    m3.metric("Spearman rho", f"{spearman_rho:.3f}" if spearman_rho is not None else "N/A")

    fig = build_property_scatter_plotly(filtered_df, x_col=x_col, y_col=y_col)
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Ranked Structure–Property Correlations (Current Selection)**")
    corr_table = compute_structure_property_correlations(filtered_df)
    st.dataframe(corr_table.round(4), width="stretch", hide_index=True)


def _render_comparison_tab(filtered_df: pd.DataFrame, is_ideal_mode: bool) -> None:
    """Tab 4: Side-by-side multi-material comparison and exports."""
    st.subheader("Side-by-Side Material Comparison")

    all_ids = filtered_df["material_id"].astype(str).tolist()
    label_map = {
        str(row["material_id"]): f"{row['material_id']} — {row['formula']} ({row['spacegroup_symbol']})"
        for _, row in filtered_df.iterrows()
    }
    preferred_defaults = [mid for mid in ("mp-13", "mp-30", "mp-46", "mp-631", "mp-1143") if mid in all_ids]
    default_selection = preferred_defaults if preferred_defaults else all_ids[: min(3, len(all_ids))]

    selected_ids = st.multiselect(
        "Choose Materials to Compare",
        options=all_ids,
        default=default_selection,
        format_func=lambda mid: label_map.get(mid, mid),
    )

    if not selected_ids:
        st.warning("Select at least one material above to compare.")
        return

    comp_df = compare_materials(filtered_df, selected_ids)
    side_by_side = format_side_by_side_comparison(comp_df)
    formatted_comparison = side_by_side.map(
        lambda val: (
            "N/A"
            if pd.isna(val)
            else (f"{val:.4f}" if isinstance(val, float) else str(val))
        )
    )
    st.dataframe(formatted_comparison, width="stretch")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download Comparison Table (CSV)",
        data=dataframe_to_csv_bytes(comp_df),
        file_name="alloyscope_material_comparison.csv",
        mime="text/csv",
    )

    cif_target = dl2.selectbox(
        "Export Single Structure as CIF",
        options=selected_ids,
        format_func=lambda mid: label_map.get(mid, mid),
    )
    cif_struct = _cached_load_structure(cif_target, is_ideal_mode=is_ideal_mode)
    dl2.download_button(
        label=f"Download {cif_target} (CIF)",
        data=structure_to_cif_string(cif_struct).encode("utf-8"),
        file_name=f"{cif_target}_{cif_struct.composition.reduced_formula}.cif",
        mime="chemical/x-cif",
    )


def _render_ml_tab(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    is_ideal_mode: bool,
) -> None:
    """Tab 5: Multi-target ML training, parity plots, importances & live prediction."""
    st.subheader("Machine Learning Property Predictor")
    if is_ideal_mode:
        st.info(
            "Switch Dataset Mode in the sidebar to the Materials Project Dataset "
            "to train and evaluate ML property predictors."
        )
        return

    st.caption(
        "Trains leakage-free scikit-learn pipelines using composition descriptors "
        "(electronegativity, atomic radius, group/row, metal fraction) plus Phase 3 "
        "crystallographic features (d_NN, CN, ECoN, density, space group, crystal system)."
    )

    precomp_df = _cached_load_precomputed_benchmarks()
    if not precomp_df.empty:
        with st.expander("Precomputed Full-Dataset ML Benchmark Summary (12 Runs)", expanded=False):
            st.dataframe(precomp_df.round(4), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    target_keys = list(ML_TARGET_SPECS.keys())
    chosen_target = c1.selectbox(
        "Target Property to Predict",
        options=target_keys,
        index=0,
        format_func=lambda key: ML_TARGET_SPECS[key].label,
    )
    chosen_model = c2.selectbox(
        "Regression Model",
        options=list(MODEL_NAMES),
        index=0,
    )

    if st.button("Train Selected Model & Inspect Parity / Importances", key="run_tab5_ml_btn"):
        st.session_state["tab5_ml_active"] = True

    if not st.session_state.get("tab5_ml_active", False):
        st.info(
            "Click **Train Selected Model & Inspect Parity / Importances** above to fit "
            "the live scikit-learn pipeline and plot holdout parity & permutation importances "
            "(deferred until click so the initial page loads quickly)."
        )
        return

    with st.spinner(f"Training {chosen_model} for {ML_TARGET_SPECS[chosen_target].label}..."):
        result = _cached_train_ml_model(len(full_df), chosen_target, chosen_model)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Valid Materials", f"{result.n_total} ({result.n_train}/{result.n_test} split)")
    m2.metric("Holdout R²", f"{result.holdout_r2:.3f}")
    m3.metric(f"Holdout MAE ({result.unit})", f"{result.holdout_mae:.3f}")
    m4.metric("5-Fold CV R²", f"{result.cv_r2_mean:.3f} ± {result.cv_r2_std:.3f}")
    m5.metric(
        "GroupKFold (chemsys) R²",
        f"{result.group_cv_r2_mean:.3f}" if result.group_cv_r2_mean is not None else "N/A",
    )

    p1, p2 = st.columns(2)
    with p1:
        parity_fig = build_ml_parity_plotly(
            predictions_df=result.predictions_df,
            target_label=result.target_label,
            model_name=result.model_name,
            holdout_r2=result.holdout_r2,
            holdout_mae=result.holdout_mae,
        )
        st.plotly_chart(parity_fig, width="stretch")
    with p2:
        imp_fig = build_feature_importance_plotly(result.feature_importances_df, top_n=12)
        st.plotly_chart(imp_fig, width="stretch")

    with st.expander("Compare All 4 Models (5-Fold Cross-Validation)", expanded=False):
        bench_df = _cached_benchmark_target(len(full_df), chosen_target)
        st.dataframe(bench_df.round(4), width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Predict Property for an Individual Crystal Structure**")
    pred_options = [
        f"{row['material_id']} | {row['formula']} ({row['spacegroup_symbol']})"
        for _, row in filtered_df.iterrows()
    ]
    pred_lookup = {
        opt: str(row["material_id"])
        for opt, (_, row) in zip(pred_options, filtered_df.iterrows())
    }
    chosen_pred_label = st.selectbox(
        "Select Material for ML vs. DFT Comparison",
        options=pred_options,
        index=0,
        key="ml_predict_material",
    )
    pred_mat_id = pred_lookup[chosen_pred_label]
    pred_struct = _cached_load_structure(pred_mat_id, is_ideal_mode=False)
    pred_value = predict_from_structure(pred_struct, trained_result=result)

    row_match = full_df.loc[full_df["material_id"] == pred_mat_id].iloc[0]
    dft_val = pd.to_numeric(row_match.get(chosen_target), errors="coerce")

    pm1, pm2, pm3 = st.columns(3)
    pm1.metric(f"ML Predicted ({result.unit})", f"{pred_value:.3f}")
    pm2.metric(
        f"Materials Project DFT ({result.unit})",
        f"{dft_val:.3f}" if pd.notna(dft_val) else "Not in MP",
    )
    pm3.metric(
        f"Prediction Error ({result.unit})",
        f"{(pred_value - dft_val):+.3f}" if pd.notna(dft_val) else "N/A",
    )


def _render_alloy_designer_tab() -> None:
    """Tab 6: Custom Alloy & Compound Composer, Property + Crystal Structure ML."""
    st.subheader("Custom Alloy & Compound Designer (ML + Metallurgy Studio)")
    st.caption(
        "Compose any hypothetical alloy or inorganic compound by selecting elements and ratios "
        "or typing a formula. Predictions use composition-only ExtraTrees pipelines trained on "
        "deduplicated Materials Project ground states (evaluated via unseen-chemistry GroupKFold), "
        "combined with Hume-Rothery / VEC metallurgy rules and a Vegard-scaled 3D prototype generator."
    )

    presets: dict[str, dict[str, float]] = {
        "304 Stainless Steel (Fe70Cr20Ni10)": {"Fe": 70.0, "Cr": 20.0, "Ni": 10.0},
        "Ti-6Al-4V Aerospace Alloy (Ti86Al10V4)": {"Ti": 86.0, "Al": 10.0, "V": 4.0},
        "Cantor HEA (Co20Cr20Fe20Mn20Ni20)": {"Co": 20.0, "Cr": 20.0, "Fe": 20.0, "Mn": 20.0, "Ni": 20.0},
        "Ni3Al Superalloy Intermetallic (Ni75Al25)": {"Ni": 75.0, "Al": 25.0},
        "TiC Refractory Carbide (Ti50C50)": {"Ti": 50.0, "C": 50.0},
        "Al2O3 Corundum Oxide (Al40O60)": {"Al": 40.0, "O": 60.0},
    }
    element_pool = [
        "Fe", "Cr", "Ni", "Co", "Mn", "Ti", "Al", "V", "Nb", "Mo", "W", "Ta",
        "Zr", "Cu", "Mg", "Zn", "Sn", "Ag", "Au", "Li", "C", "N", "O", "Si", "B", "P", "S",
    ]

    ctrl1, ctrl2 = st.columns([1.2, 1.8])
    with ctrl1:
        input_mode = st.radio(
            "Composition Input Mode",
            options=["Element Picker (at.%)", "Chemical Formula"],
            horizontal=True,
            key="alloy_input_mode",
        )
    with ctrl2:
        chosen_preset = st.selectbox(
            "Load Example Alloy / Compound Preset",
            options=["Custom"] + list(presets.keys()),
            index=1,
            key="alloy_preset_select",
        )

    composition_spec: dict[str, float] | str
    if input_mode == "Chemical Formula":
        default_formula = "CoCrFeMnNi" if chosen_preset == "Custom" else (
            "".join(f"{el}{int(pct)}" if float(pct).is_integer() else f"{el}{pct}" for el, pct in presets[chosen_preset].items())
        )
        formula_text = st.text_input(
            "Chemical Formula (supports decimals & parentheses, e.g. Fe0.6Cr0.2Ni0.2, TiC, Al2O3)",
            value=default_formula,
            key=f"alloy_formula_{chosen_preset}",
        )
        composition_spec = formula_text
    else:
        preset_map = presets.get(chosen_preset, {"Fe": 60.0, "Cr": 20.0, "Ni": 20.0})
        default_elems = list(preset_map.keys())
        selected_elems = st.multiselect(
            "Select Elements (1 to 6)",
            options=element_pool,
            default=default_elems,
            max_selections=6,
            key=f"alloy_elem_{chosen_preset}",
        )
        if not selected_elems:
            st.warning("Select at least one element above to compose an alloy or compound.")
            return
        amt_cols = st.columns(len(selected_elems))
        raw_amounts: dict[str, float] = {}
        for idx, sym in enumerate(selected_elems):
            default_amt = float(preset_map.get(sym, round(100.0 / len(selected_elems), 2)))
            raw_amounts[sym] = amt_cols[idx].number_input(
                f"{sym} (at. weight)",
                min_value=0.0,
                max_value=1000.0,
                value=default_amt,
                step=1.0,
                key=f"alloy_amt_{chosen_preset}_{sym}",
            )
        composition_spec = raw_amounts

    if st.button("Predict Properties & Possible Crystal Structures", type="primary", key="run_alloy_designer_btn"):
        st.session_state["tab6_designer_active"] = True

    if not st.session_state.get("tab6_designer_active", False):
        st.info(
            "Configure elements above and click **Predict Properties & Possible Crystal Structures** "
            "to train/load the composition-only ML ensemble (`~7s` on first click, cached thereafter)."
        )
        return

    with st.spinner("Training / loading ground-state composition ML ensemble..."):
        suite = _cached_train_alloy_suite()

    try:
        pred: CustomAlloyPrediction = predict_custom_alloy(composition_spec, suite=suite)
    except Exception as exc:
        st.error(f"Invalid composition input: {exc}")
        return

    st.success(
        f"**Normalized Formula:** `{pred.normalized_formula}` | "
        f"**Top Predicted Crystal System:** `{pred.top_crystal_system}` | "
        f"**Electronic Character:** {pred.electronic_character} | "
        f"**Mechanical Behaviour:** {pred.mechanical_character}"
    )

    k_est, k_std = pred.property_estimates.get("bulk_modulus_vrh_gpa", (float("nan"), 0.0))
    g_est, g_std = pred.property_estimates.get("shear_modulus_vrh_gpa", (float("nan"), 0.0))
    ef_est, ef_std = pred.property_estimates.get("formation_energy_ev_atom", (float("nan"), 0.0))
    eg_est, eg_std = pred.property_estimates.get("band_gap_ev", (float("nan"), 0.0))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Bulk Modulus K_VRH", f"{k_est:.1f} ± {k_std:.1f} GPa")
    c2.metric("Shear Modulus G_VRH", f"{g_est:.1f} ± {g_std:.1f} GPa")
    c3.metric("Pugh Ratio (K / G)", f"{pred.pugh_k_over_g:.2f}" if pred.pugh_k_over_g is not None else "N/A")
    c4.metric("Formation Energy ΔE_f", f"{ef_est:+.3f} ± {ef_std:.3f} eV/at")
    c5.metric("Band Gap E_g", f"{eg_est:.2f} ± {eg_std:.2f} eV")

    with st.expander("Model Honest Validation Metrics (Ground-State Unseen-Chemistry GroupKFold)", expanded=False):
        cv_rows = [
            {
                "Target": m.target_label,
                "Unique Formulas": m.n_formulas,
                "Unique ChemSys": m.n_chemsys,
                "Random 5-Fold R²": m.kfold_r2,
                "GroupKFold (chemsys) R²": m.group_cv_r2,
                "GroupKFold MAE": f"{m.group_cv_mae:.3f} {m.unit}" if m.group_cv_mae is not None else "N/A",
            }
            for m in suite.property_models.values()
        ]
        st.dataframe(pd.DataFrame(cv_rows).round(3), width="stretch", hide_index=True)
        clf_info = suite.structure_classifier
        if clf_info.group_cv_accuracy is not None:
            st.caption(
                f"Crystal System Classifier (7 classes across {clf_info.n_formulas} ground-state formulas): "
                f"Stratified 5-Fold Accuracy = `{clf_info.stratified_accuracy:.3f}` | "
                f"Unseen-Chemistry GroupKFold Accuracy = `{clf_info.group_cv_accuracy:.3f}`"
            )

    left_col, right_col = st.columns([1.05, 1.35])
    with left_col:
        st.markdown("**Physical Metallurgy & Hume-Rothery Rules**")
        hr = pred.hume_rothery
        st.write(hr.metallurgy_summary)
        st.write(
            f"- **Valence Electron Concentration (`VEC`):** `{hr.vec:.2f}`\n"
            f"- **Atomic Size Mismatch (`δ`):** `{hr.delta_radius_pct:.2f}%` "
            "(solid solution typically favoured for `δ < 6.6%`)\n"
            f"- **Electronegativity Spread (`Δχ`):** `{hr.delta_electronegativity:.3f}`\n"
            f"- **Mixing Entropy (`ΔS_mix / R`):** `{hr.mixing_entropy_r:.3f}`\n"
            f"- **Vegard Phase Hint:** `{hr.suggested_metallic_lattice}`\n"
            f"- **Solid-Solution Likelihood:** {hr.solid_solution_likelihood}"
        )
        prob_fig = build_crystal_system_prob_plotly(pred.crystal_system_probs)
        st.plotly_chart(prob_fig, width="stretch")

    with right_col:
        st.markdown("**Estimated Candidate 3D Crystal Prototype**")
        st.info(
            f"**{pred.prototype_note}** — This 3D structure places your elements onto the "
            "most likely lattice prototype scaled via Vegard atomic radii for geometry "
            "inspection (not a DFT-relaxed minimum)."
        )
        proto_fig = build_3d_crystal_figure(
            structure=pred.candidate_structure,
            supercell=(1, 1, 1),
            color_by="species",
            show_bonds=True,
            show_unit_cell=True,
            show_lattice_vectors=True,
            title=f"Estimated Prototype: {pred.normalized_formula} ({pred.top_crystal_system})",
        )
        proto_fig.update_layout(height=500)
        st.plotly_chart(proto_fig, width="stretch")
        st.download_button(
            label=f"Download {pred.normalized_formula} Candidate Prototype (CIF)",
            data=structure_to_cif_string(pred.candidate_structure).encode("utf-8"),
            file_name=f"{pred.normalized_formula}_{pred.top_crystal_system}_prototype.cif",
            mime="chemical/x-cif",
        )

    st.divider()
    st.markdown("**Thermodynamic Convex Hull & Competing Equilibrium Phases (`PhaseDiagram`)**")
    hull_report = analyze_convex_hull_stability(
        pred.element_fractions,
        predicted_ef_ev_atom=ef_est,
        catalog_df=suite.catalog_df,
    )
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("ML Predicted ΔE_f", f"{hull_report.predicted_ef_ev_atom:+.3f} eV/at")
    h2.metric("Catalog Hull Energy", f"{hull_report.hull_energy_ev_atom:+.3f} eV/at")
    h3.metric("Estimated ΔE_hull", f"{hull_report.signed_e_above_hull_ev_atom:+.3f} eV/at")
    h4.metric("Catalog Subspace Phases", f"{hull_report.n_catalog_entries} ({hull_report.n_stable_phases} on hull)")
    st.write(hull_report.stability_note)

    hd1, hd2 = st.columns([1.3, 1.0])
    with hd1:
        hull_fig = build_phase_diagram_plotly(hull_report)
        st.plotly_chart(hull_fig, width="stretch")
    with hd2:
        st.markdown("**Equilibrium Competing Phases at Target Composition**")
        st.dataframe(hull_report.decomposition_df, width="stretch", hide_index=True)

    with st.expander("Simulated Prototype Powder XRD Pattern (Cu Kα)", expanded=False):
        proto_xrd = compute_simulated_xrd(pred.candidate_structure, two_theta_min=15.0, two_theta_max=90.0)
        st.plotly_chart(
            build_xrd_plotly(
                proto_xrd,
                title=f"Estimated Prototype XRD (Cu Kα): {pred.normalized_formula}",
            ),
            width="stretch",
        )
        if not proto_xrd.peaks_df.empty:
            st.dataframe(proto_xrd.peaks_df.head(15), width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Most Chemically Similar Real Materials (Materials Project DFT Reference)**")
    st.dataframe(pred.similar_materials_df.round(4), width="stretch", hide_index=True)

    with st.expander("Explore Binary / Ternary Composition Landscape (Sweeps)", expanded=False):
        sweep_mode = st.radio(
            "Sweep Type",
            options=["Binary Curve (A–B)", "Ternary Heatmap (A–B–C)"],
            horizontal=True,
            key="alloy_sweep_mode",
        )
        sweep_props = {
            "bulk_modulus_vrh_gpa": "Predicted Bulk Modulus K_VRH (GPa)",
            "shear_modulus_vrh_gpa": "Predicted Shear Modulus G_VRH (GPa)",
            "pugh_k_over_g_ratio": "Predicted Pugh Ductility Ratio (K / G)",
            "formation_energy_ev_atom": "Predicted Formation Energy (eV/atom)",
            "band_gap_ev": "Predicted Band Gap (eV)",
            "vec": "Valence Electron Concentration (VEC)",
        }
        chosen_sweep_prop = st.selectbox(
            "Property to Map",
            options=list(sweep_props.keys()),
            format_func=lambda k: sweep_props[k],
            key="alloy_sweep_prop",
        )
        if sweep_mode.startswith("Binary"):
            sc1, sc2 = st.columns(2)
            sw_a = sc1.selectbox("Element A (0%)", options=element_pool, index=element_pool.index("Fe"), key="sw_bin_a")
            sw_b = sc2.selectbox("Element B (100%)", options=element_pool, index=element_pool.index("Ni"), key="sw_bin_b")
            if sw_a == sw_b:
                st.warning("Pick two distinct elements.")
            else:
                bin_df = sweep_binary_composition(sw_a, sw_b, suite=suite, num_steps=21)
                bin_fig = build_binary_sweep_plotly(
                    bin_df, sw_a, sw_b, chosen_sweep_prop, sweep_props[chosen_sweep_prop]
                )
                st.plotly_chart(bin_fig, width="stretch")
        else:
            tc1, tc2, tc3 = st.columns(3)
            tw_a = tc1.selectbox("Corner A", options=element_pool, index=element_pool.index("Fe"), key="sw_ter_a")
            tw_b = tc2.selectbox("Corner B", options=element_pool, index=element_pool.index("Cr"), key="sw_ter_b")
            tw_c = tc3.selectbox("Corner C", options=element_pool, index=element_pool.index("Ni"), key="sw_ter_c")
            if len({tw_a, tw_b, tw_c}) < 3:
                st.warning("Pick three distinct elements.")
            else:
                ter_df = sweep_ternary_composition(tw_a, tw_b, tw_c, suite=suite, step_pct=10)
                ter_fig = build_ternary_sweep_plotly(
                    ter_df, tw_a, tw_b, tw_c, chosen_sweep_prop, sweep_props[chosen_sweep_prop]
                )
                st.plotly_chart(ter_fig, width="stretch")


def main() -> None:
    """Entry point for the AlloyScope Streamlit application."""
    st.title("AlloyScope — Computational Materials Explorer")
    st.caption(
        "Interactive crystallography, Materials Project DFT property analysis, "
        "periodic nearest-neighbour inspection, 3D structure visualisation, ML prediction, "
        "and custom alloy & compound design."
    )

    try:
        full_df = _cached_load_analysis_df()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    is_ideal_mode, filtered_df = _render_sidebar(full_df)
    _render_kpi_strip(filtered_df)

    if filtered_df.empty:
        st.warning(
            "No materials match the active sidebar filters. Relax one or more "
            "filters to inspect structures."
        )
        return

    tab_explore, tab_viewer, tab_corr, tab_compare, tab_ml, tab_designer = st.tabs(
        [
            "Dataset Explorer",
            "3D Viewer & Neighbours",
            "Structure–Property Analysis",
            "Material Comparison",
            "ML Property Predictor",
            "Custom Alloy & Compound Designer",
        ]
    )

    with tab_explore:
        _render_explorer_tab(filtered_df, is_ideal_mode=is_ideal_mode)
    with tab_viewer:
        _render_viewer_tab(filtered_df, is_ideal_mode=is_ideal_mode)
    with tab_corr:
        _render_correlations_tab(filtered_df, is_ideal_mode=is_ideal_mode)
    with tab_compare:
        _render_comparison_tab(filtered_df, is_ideal_mode=is_ideal_mode)
    with tab_ml:
        _render_ml_tab(full_df, filtered_df, is_ideal_mode=is_ideal_mode)
    with tab_designer:
        _render_alloy_designer_tab()


if __name__ == "__main__":
    main()
