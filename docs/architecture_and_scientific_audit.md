# AlloyScope Architecture, Units & Scientific Audit (Phase 6)

This document summarises the final architecture of **AlloyScope**, the physical units and conventions used across every module, and the findings from our Phase 6 scientific audit of the 125-material dataset.

---

## 1. System Architecture & Data Flow

```text
  [.env / MP_API_KEY]
          │
          ▼
   src/config.py ──────────────────────────────────────┐
          │                                            │
          ▼                                            ▼
  src/mp_client.py                            src/crystal_basics.py
  (MPRester + presets + cache + retries)      (Phase 1 SC/BCC/FCC ideal models)
          │                                            │
          ▼                                            │
  src/data_acquisition.py                              │
  ├── data/raw/*_raw.json                              │
  ├── data/structures/*.cif, *.json                    │
  └── data/processed/all_materials_cleaned.csv         │
          │                                            │
          └──────────────────────┬─────────────────────┘
                                 ▼
                      src/crystal_analysis.py
                      (SpacegroupAnalyzer, NumPy MIC distance matrix,
                       radial shells, Hoppe ECoN, hard-sphere APF)
                                 │
                                 ▼
              data/processed/crystal_analysis_summary.csv
                                 │
             ┌───────────────────┴───────────────────┐
             ▼                                       ▼
   src/property_analysis.py                src/visualization.py
   (Correlations, Pugh K/G,                (Matplotlib PNGs in outputs/figures/
    comparisons, CSV/CIF exports)           & interactive 3D Plotly figures)
             │                                       │
             └───────────────────┬───────────────────┘
                                 ▼
                      src/dashboard_helpers.py
                                 │
                                 ▼
                              app.py
                   (Interactive Streamlit Dashboard)
```

---

## 2. Physical Units & Data Schema Conventions

| Field / Metric | Unit | Source / Physical Meaning |
|---|---|---|
| Lattice lengths (`a`, `b`, `c`) | $\text{\AA}$ ($10^{-10}\text{ m}$) | `pymatgen.core.Lattice` |
| Lattice angles (`alpha`, `beta`, `gamma`) | degrees ($^\circ$) | Interaxial angles |
| Lattice matrix (`M`) | $\text{\AA}$ (row vectors) | Rows are $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$; $\mathbf{R}_{\text{cart}} = \mathbf{F}\mathbf{M}$ |
| Unit-cell & atomic volume (`volume_ang3`, `volume_per_atom_ang3`) | $\text{\AA}^3$, $\text{\AA}^3/\text{atom}$ | $|\det(\mathbf{M})|$ and $V / N_{\text{sites}}$ |
| Atomic number density | $\text{atoms}/\text{\AA}^3$ | $N_{\text{sites}} / V$ |
| Density (`density_g_cm3`, `calculated_density_g_cm3`) | $\text{g/cm}^3$ | Mass per unit volume (`None` for dummy `X0+` models) |
| Nearest-neighbour & shell distances | $\text{\AA}$ | Shortest periodic distance via Minimum Image Convention |
| Formation energy ($\Delta E_f$) & Energy above hull ($E_{\text{hull}}$) | $\text{eV/atom}$ | $0\text{ K}$ DFT thermodynamic stability from Materials Project |
| Band gap ($E_g$) | $\text{eV}$ | DFT electronic band gap |
| Bulk & shear moduli ($K_{\text{VRH}}, G_{\text{VRH}}$) | $\text{GPa}$ | Voigt–Reuss–Hill polycrystalline elastic averages |
| Pugh ratio (`pugh_k_over_g_ratio`) | dimensionless | $K_{\text{VRH}} / G_{\text{VRH}}$ (computed only where $K, G > 0$) |
| Hard-sphere APF (`hard_sphere_apf`) | dimensionless | Equal-radius packing fraction (computed for single-element crystals only) |

---

## 3. Phase 6 Scientific & Edge-Case Audit Findings

During Phase 6, all **125** acquired Materials Project entries (`data/processed/crystal_analysis_summary.csv`) and all code modules were audited quantitatively:

1. **Volumetric & Density Exactness:**  
   Comparing Phase 2 Materials Project metadata against Phase 3 calculations from exported `.json` crystal files yielded maximum differences of **$5.68 \times 10^{-14}\text{ \AA}^3$** in unit-cell volume and **$8.88 \times 10^{-16}\text{ g/cm}^3$** in density across all 125 materials.

2. **Periodic Minimum Image Convention (MIC) Verification:**  
   Our pure NumPy periodic distance matrix (checking integer periodic shifts $\mathbf{n} \in \{-2, \dots, +2\}^3$) agreed within $10^{-10}\text{ \AA}$ with `pymatgen.core.Structure.distance_matrix` on **125 / 125** structures across all seven crystal systems (including skewed triclinic cells and the 150-site `Mg149Al` supercell).

3. **Distorted Oxide Polyhedra vs. Strict Radial Cutoffs (`TiO2`, `ZrO2`):**  
   Four distorted oxides (`mp-2574` tetragonal $\text{ZrO}_2$, `mp-1439` $\text{Pbcn}$ $\text{TiO}_2$, `mp-554278` $\text{C2/m}$ $\text{TiO}_2$, and `mp-1101022` $\text{I4/m}$ $\text{TiO}_2$) split their distorted coordination polyhedra when using a strict $+10\%$ first-shell cutoff (`mean_first_shell_cn = 2.67` because e.g. tetragonal $\text{ZrO}_2$ has 4 bonds at $2.077\text{ \AA}$ and 4 bonds at $2.393\text{ \AA}$, a $15.2\%$ spread).  
   - **Design resolution:** Keeping **both** strict `first_shell_cn` (which cleanly isolates BCC's 8 nearest neighbours from its 6 second-shell neighbours at $+15.5\%$) **and** continuous **Hoppe ECoN** (`6.60` for $\text{t-ZrO}_2$, `5.64` for $\text{Pbcn TiO}_2$) plus `pymatgen` `EconNN` (`8.0` and `6.0`) preserves scientific transparency for both symmetric metals and distorted ceramics.

4. **Negative DFT Shear Moduli in Upstream Data:**  
   Three metallic/intermetallic entries (`mp-134` Al: $-13.986\text{ GPa}$, `mp-1039119` $\text{MgAl}_3$: $-3.025\text{ GPa}$, `mp-978271` $\text{Mg}_3\text{Al}$: $-0.105\text{ GPa}$) report negative Voigt–Reuss–Hill shear moduli in the upstream Materials Project dataset (reflecting soft modes / numerical elastic tensor fitting anomalies).  
   - **Design resolution:** AlloyScope preserves raw Materials Project values honestly without altering upstream records, while `add_derived_mechanical_ratios()` guards Pugh's ratio ($K/G$) with `K > 0` and `G > 0` so those entries evaluate to `NaN` rather than producing physically meaningless negative ratios.

5. **DFT ($0\text{ K}$) vs. Experimental Measurements:**  
   Materials Project properties are $0\text{ K}$ DFT predictions (for instance, standard PBE DFT can slightly underestimate semiconductor/oxide band gaps relative to experiment). Idealised Phase 1 models ($a = 4.0\text{ \AA}$, species `X0+`) remain explicitly separated from Materials Project data in both the codebase and the Streamlit UI.

6. **CIF Export Standardization vs. Exact Cell Export:**  
   `pymatgen.io.cif.CifWriter` with `symprec=0.01` automatically standardizes primitive cells and collapses supercells back into the symmetric conventional cell. Therefore, interactive UI/supercell CIF exports (`structure_to_cif_string` and `export_structure_cif`) default to `symprec=None` to preserve exact cell geometry and supercell atom counts, while still allowing `symprec=0.01` when conventional symmetry standardization is explicitly requested.

7. **Phase 7 Dataset Expansion & Elastic-Tensor Outlier Audit (488 Materials):**  
   Expanding acquisition from 125 to **488** materials across 7 classes revealed 6 upstream Materials Project entries with diverged DFT elastic fits (`mp-569794` Ta at $-8.47 \times 10^6\text{ GPa}$, `mp-601842` $\text{Fe}_9\text{Co}_7$ at $+1.83 \times 10^6\text{ GPa}$, `mp-978269` $\text{MgZn}_2$ at $-1.11 \times 10^4\text{ GPa}$, `mp-54` Co at $-1127.6\text{ GPa}$, `mp-16964` $\text{SiO}_2$ at $-3.48\text{ GPa}$, and `mp-1808` $\text{Ti}_2\text{Ni}$ at $641.3\text{ GPa}$). Guarding `0 < K, G <= 600 GPa` in `clean_materials_dataframe()` leaves **182** clean physical bulk-modulus records (`12.5–380.2 GPa`) and lifts Extra Trees CV $R^2$ on $K_{\text{VRH}}$ to `0.808` (alongside `0.995` on $\Delta E_f$ and `0.977` on $E_g$ across all 488 structures).
