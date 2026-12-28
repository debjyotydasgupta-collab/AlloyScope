# AlloyScope Project Roadmap

This roadmap outlines the structured, phase-by-phase development plan for **AlloyScope** — an interactive computational materials exploration and informatics platform.

---

## Phase 1: Environment Setup and Crystallography Fundamentals *(Completed)*
- Inspect local Python tooling and configure an isolated virtual environment (`.venv`).
- Install core scientific, crystallographic, plotting, and testing dependencies (`numpy`, `pandas`, `pymatgen`, `mp-api`, `matplotlib`, `plotly`, `streamlit`, `jupyter`, `python-dotenv`, `pytest`).
- Establish a clean, modular repository structure (`data/`, `notebooks/`, `src/`, `tests/`, `outputs/`, `docs/`).
- Prepare environment-variable-based configuration (`src/config.py`, `.env.example`) for future Materials Project API access without hardcoding credentials or requiring a key yet.
- Construct idealised educational models of Simple Cubic (SC), Body-Centred Cubic (BCC), and Face-Centred Cubic (FCC) crystal structures at an illustrative lattice parameter ($a = 4.0\text{ \AA}$) using `pymatgen`.
- Implement reusable Python helpers for structure creation, property extraction, and fractional-to-Cartesian coordinate transformation.
- Build an interactive, beginner-friendly Jupyter notebook (`notebooks/01_crystallography_basics.ipynb`) explaining crystallography foundations and verifying NumPy matrix math against `pymatgen`.
- Validate structure invariants and coordinate transforms with automated `pytest` tests.

---

## Phase 2: Materials Data Acquisition *(Completed)*
- Configure authenticated access to the Materials Project database using `mp-api` (`MPRester`) and the `MP_API_KEY` environment variable.
- Implement reproducible query helpers to retrieve crystal structures and metadata for pure metals, binary/ternary alloys, intermetallics, ceramics, carbides, and oxides.
- Store raw API responses and downloaded CIF/JSON structures in `data/raw/` and `data/structures/`.
- Parse and clean retrieved property records (space group, crystal system, density, formation energy per atom, band gap, energy above hull) into structured `pandas` tables in `data/processed/`.
- Add rate-limit-aware caching, error handling, and unit tests using mocked API payloads.

---

## Phase 3: Computational Crystal Structure Analysis *(Completed)*
- Implement crystal structure identification and symmetry inspection (space group number, Hermann–Mauguin symbol, Bravais lattice classification).
- Compute all-pairs atomic distance matrices using periodic boundary conditions (Minimum Image Convention) and `pymatgen` periodic neighbour tools.
- Perform nearest-neighbour shell analysis, radial distance sorting, and effective coordination number calculations.
- Compute geometric descriptors such as atomic packing factor (APF) estimates, interatomic bond length distributions, and volumetric density comparisons.
- Validate geometric invariants on known ideal and experimental benchmark structures.

---

## Phase 4: Scientific Visualisation and Property Analysis *(Completed)*
- Create static publication-quality figures (`matplotlib`) saved to `outputs/figures/` (e.g., coordination distributions, structure–property scatter plots, phase stability / energy-above-hull comparisons).
- Build interactive 3D crystal unit-cell and supercell visualisations (`plotly`) showing lattice vectors, unit-cell bounding boxes, and atomic sites coloured by species or coordination environment.
- Implement side-by-side multi-material property and structural comparison utilities.
- Export cleaned summary tables (`outputs/tables/`) to CSV and structures to CIF format.

---

## Phase 5: Streamlit Application Development *(Completed)*
- Design and implement an interactive `streamlit` dashboard uniting data query/selection, crystallographic metrics, 3D Plotly structure viewer, and material comparison panels.
- Add interactive controls for crystal family filtering, supercell expansion, nearest-neighbour cutoff inspection, and structure–property correlation plots.
- Provide one-click CSV property table and CIF structure file downloads directly from the UI.

---

## Phase 6: Validation and Documentation *(Completed)*
- Expand end-to-end automated `pytest` coverage across data parsers, periodic geometry kernels, export pipelines, and configuration handling.
- Audit scientific assumptions, units, and edge cases across metallic, intermetallic, and ceramic systems.
- Finalise comprehensive user guides, architecture notes, reproducibility checks, and developer documentation.

---

## Phase 7: Expanded Dataset & Machine Learning Property Suite *(Completed)*
- Expand curated Materials Project acquisition to 488 unique structures across pure metals, binary/ternary alloys, intermetallics, carbides, nitrides, and oxides.
- Guard against diverged upstream DFT elastic-tensor singularities (`<= 0` or `> 600 GPa`) during data cleaning.
- Implement compositional (`pymatgen`) + Phase 3 crystallographic feature engineering and leakage-free `scikit-learn` pipelines (`src/ml_models.py`) predicting Bulk Modulus ($K_{\text{VRH}}$), Formation Energy ($\Delta E_f$), and DFT Band Gap ($E_g$).
- Add an interactive **ML Property Predictor** tab in `app.py`, educational notebook `notebooks/05_ml_property_prediction.ipynb`, and automated tests (`tests/test_ml_models.py`).

---

## Phase 8: Custom Alloy & Compound Designer, GroupKFold Audit & Cloud UX *(Completed)*
- Acquire a deduplicated ground-state Materials Project catalog (`data/processed/ml_materials_catalog.csv` merging to `4,255` unique formulas across `2,723` chemical systems) and evaluate composition-only generalization honestly using `GroupKFold(groups=chemsys)`.
- Implement physical-metallurgy descriptors (Hume-Rothery size mismatch $\delta$, Guo `VEC`, mixing entropy $\Delta S_{\text{mix}}/R$), multi-target property + uncertainty estimation ($K_{\text{VRH}}$, $G_{\text{VRH}}$, Pugh $K/G$, $\Delta E_f$, $E_g$), 7-class `crystal_system` prediction, nearest DFT analog search, binary/ternary sweeps, and Vegard-scaled 3D prototype structure synthesis (`src/alloy_designer.py`).
- Upgrade `app.py` with Tab 6 (**Custom Alloy & Compound Designer**), external `.cif`/`POSCAR`/`.json` upload in Tab 2, `GroupKFold` reporting in Tab 5, and deferred ML training for fast cold boots on Streamlit Community Cloud.

---

## Phase 9: Powder XRD Simulation, `(h k l)` Slip Planes & Convex Hulls *(Completed)*
- Implement `pymatgen` powder XRD simulation (`Cu Kα`, `Mo Kα`, `Co Kα`, `Fe Kα`) with Gaussian peak broadening, Bragg `(h k l)` reflection tables, and optional experimental XRD `.csv` overlay (`src/diffraction_and_planes.py`).
- Add exact reciprocal-space `(h k l)` plane slicing inside `build_3d_crystal_figure` (`Mesh3d` plane overlay, $d_{hkl}$ spacing, and planar atomic packing density) integrated into Tab 2 of `app.py`.
- Implement thermodynamic Convex Hull phase diagrams (`pymatgen.analysis.phase_diagram`) across the curated ground-state catalog (`src/phase_stability.py`), displaying catalog hull energy, estimated $\Delta E_{\text{hull}}$, and equilibrium decomposition phases inside Tab 6.
