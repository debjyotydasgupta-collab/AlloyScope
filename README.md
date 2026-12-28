# AlloyScope

An interactive computational materials science and materials informatics platform for retrieving, analysing, and visualising crystallographic and physical properties of crystalline metals, alloys, intermetallic compounds, ceramics, carbides, and oxides.

**Live Web App:** https://debjyotydasgupta-collab-alloyscope-app-jgyuwy.streamlit.app/

---

## Scientific Motivation

Understanding how atomic-scale crystal geometry governs macroscopic material behaviour—such as slip systems, packing efficiency, phase stability, and mechanical or electronic properties—is central to physical metallurgy and alloy design. While textbooks illustrate ideal lattices statically, modern materials research pairs formal crystallography with programmatic tools such as `pymatgen`, `numpy`, and the Materials Project database to inspect real and theoretical crystal structures reproducibly.

## Problem Statement

Students and researchers learning computational materials informatics often face a steep gap between abstract crystallographic definitions (lattices, motifs, fractional coordinates, periodic boundary conditions) and modern programmatic workflows (API-backed structure retrieval, periodic geometry kernels, and interactive visualisation). **AlloyScope** bridges that gap step by step—starting from first-principles crystallography in Python and expanding into automated Materials Project querying, periodic analysis, and an interactive Streamlit dashboard.

## Project Objectives

Over its full development lifecycle, AlloyScope will provide:
1. Materials Project API integration (`mp-api`).
2. Automated materials data acquisition and local caching.
3. Crystal structure and symmetry identification.
4. Atomic distance matrix calculation under periodic boundary conditions.
5. Nearest-neighbour shell and coordination number analysis.
6. Interactive 3D crystal structure visualisation.
7. Structure–property relationship analysis and multi-material comparison.
8. Interactive Streamlit dashboard with CSV and CIF export.

---

## Technology Stack

- **Language:** Python 3.12+ *(Phase 1 built and verified in an isolated `.venv` using Python 3.14.5)*
- **Numerical & Data Analysis:** `numpy`, `pandas`
- **Crystallography & Materials API:** `pymatgen`, `mp-api`, `python-dotenv`
- **Visualisation & Dashboard:** `matplotlib`, `plotly`, `streamlit`
- **Interactive Learning & Testing:** `jupyter`, `pytest`
- **Version Control:** Git and GitHub

---

## Installation Instructions (Windows PowerShell)

1. **Navigate to the project directory:**
   ```powershell
   cd C:\materialsproject\AlloyScope
   ```

2. **Create and activate an isolated Python virtual environment (`.venv`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script activation in your session, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` first, or invoke `.\.venv\Scripts\python.exe` directly without modifying global Python.)*

3. **Install the tested dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
   *(For local `pytest` checks and Jupyter notebooks, also install development tools with `pip install -r requirements-dev.txt`. The exact `.venv` freeze is preserved in `requirements-lock.txt`.)*

4. **Configure `MP_API_KEY` for Phase 2 live queries:**
   Copy `.env.example` to `.env` and add your personal Materials Project API key from `https://next-gen.materialsproject.org/api`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Offline crystallography basics and unit tests work without an API key; live downloads in Phase 2 require `MP_API_KEY` in `.env`.

---

## Usage

### Phase 1 — Crystallography Fundamentals
- **Print idealised SC, BCC, and FCC unit cell summaries ($a = 4.0\text{ \AA}$):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.crystal_basics
  ```
  > *Note:* The SC, BCC, and FCC models constructed in Phase 1 use an illustrative $a = 4.0\text{ \AA}$ with a placeholder species (`X0+`) for geometric comparison only. They are idealised educational models and not experimentally measured material structures.

### Phase 2 — Materials Data Acquisition
- **List curated Materials Project presets (offline):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.data_acquisition --list-presets
  ```
- **Download and process one preset or all presets (requires `MP_API_KEY` in `.env`):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.data_acquisition --preset pure_metals
  .\.venv\Scripts\python.exe -m src.data_acquisition --all
  ```

### Phase 3 — Computational Crystal Structure Analysis
- **Inspect Phase 1 idealised benchmarks (symmetry, PBC distance matrix, CN, ECoN, APF):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.crystal_analysis --demo-ideal
  ```
- **Inspect a single downloaded CIF/JSON crystal structure:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.crystal_analysis --file data\structures\mp-13_Fe.json
  ```
- **Run batch structural analysis across all downloaded structures (`data/processed/crystal_analysis_summary.csv`):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.crystal_analysis --batch
  ```

### Phase 4 — Scientific Visualisation and Property Analysis
- **Export category summaries, correlations, and benchmark comparisons to `outputs/tables/`:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.property_analysis --export
  ```
- **Generate publication-quality Matplotlib PNGs and an interactive 3D supercell HTML viewer in `outputs/figures/`:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.visualization --generate-all --material-id mp-631
  ```

### Phase 5, 7 & 8 — Interactive Streamlit Dashboard, ML Benchmarks & Custom Alloy Designer
- **Launch the AlloyScope web application (6 interactive tabs including Custom Alloy & Compound Designer and external `.cif`/`POSCAR` upload):**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```
- **Run the Phase 7 ML benchmark across all 4 models and 3 targets (`data/processed/ml_benchmark_metrics.csv`):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.ml_models
  ```
- **Run the Phase 8 ground-state composition ML & `GroupKFold` validation suite (`data/processed/alloy_design_cv_metrics.csv`):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.alloy_designer
  ```

### Live Cloud Deployment (Streamlit Community Cloud)
**Live URL:** https://debjyotydasgupta-collab-alloyscope-app-jgyuwy.streamlit.app/

AlloyScope is deployed on [Streamlit Community Cloud](https://share.streamlit.io/) from GitHub (`debjyotydasgupta-collab/AlloyScope`, branch `main`, main file `app.py`, Python `3.12`):
- Cross-platform runtime dependencies live in `requirements.txt` (excluding OS-specific local packages).
- Streamlit runtime/theme defaults live in `.streamlit/config.toml`.
- Leave `MP_API_KEY` unset in Streamlit Cloud Secrets for public read-only hosting: all 5 interactive tabs operate directly on the committed 488-material DFT dataset (`data/processed/crystal_analysis_summary.csv` and `data/structures/`), with live API refreshes disabled safely.

### Validation & Notebooks
- **Run all automated validation tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Launch the educational Jupyter notebooks:**
  ```powershell
  .\.venv\Scripts\python.exe -m jupyter notebook notebooks\01_crystallography_basics.ipynb
  .\.venv\Scripts\python.exe -m jupyter notebook notebooks\02_materials_data_acquisition.ipynb
  .\.venv\Scripts\python.exe -m jupyter notebook notebooks\03_crystal_structure_analysis.ipynb
  .\.venv\Scripts\python.exe -m jupyter notebook notebooks\04_visualisation_and_property_analysis.ipynb
  .\.venv\Scripts\python.exe -m jupyter notebook notebooks\05_ml_property_prediction.ipynb
  ```

---

## Repository Structure

```text
AlloyScope/
├── app.py                          # Interactive 6-tab Streamlit dashboard
├── data/
│   ├── raw/                        # Raw API payloads & cache JSON (Phase 2)
│   ├── processed/                  # Cleaned CSVs, analysis, ML & Phase 8 catalogs
│   └── structures/                 # Exported CIF & JSON structures (Phase 2)
├── notebooks/
│   ├── 01_crystallography_basics.ipynb
│   ├── 02_materials_data_acquisition.ipynb
│   ├── 03_crystal_structure_analysis.ipynb
│   ├── 04_visualisation_and_property_analysis.ipynb
│   └── 05_ml_property_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                   # Project paths & MP_API_KEY loader
│   ├── crystal_basics.py           # Idealised SC/BCC/FCC models & coordinate math
│   ├── mp_client.py                # Rate-limit-aware MPRester client & 7 presets
│   ├── data_acquisition.py         # Raw/CIF/JSON persistence & DataFrame cleaning
│   ├── crystal_analysis.py         # Symmetry, PBC distance matrix, CN, ECoN & APF
│   ├── property_analysis.py        # Correlations, Pugh ratios, comparisons & exports
│   ├── visualization.py            # Matplotlib figures & interactive 3D Plotly crystals
│   ├── dashboard_helpers.py        # Filtering, neighbour cutoff, upload & sweep plots
│   ├── diffraction_and_planes.py   # Simulated XRD & (h k l) plane geometry (Phase 9)
│   ├── ml_models.py                # Compositional/structural ML pipelines (Phase 7)
│   ├── phase_stability.py          # Convex hull phase diagrams (Phase 9)
│   └── alloy_designer.py           # Custom alloy ML, GroupKFold & Vegard prototypes (Phase 8)
├── tests/
│   ├── test_crystal_basics.py      # Phase 1 crystallography tests
│   ├── test_data_acquisition.py    # Phase 2 mocked API & cleaning tests
│   ├── test_crystal_analysis.py    # Phase 3 symmetry, MIC, CN & APF tests
│   ├── test_visualisation_and_properties.py  # Phase 4 visuals & export tests
│   ├── test_streamlit_app.py       # Phase 5/8 helper & Streamlit AppTest suite
│   ├── test_end_to_end.py          # Phase 6 full pipeline & consistency tests
│   ├── test_ml_models.py           # Phase 7 ML featurization & CV tests
│   ├── test_alloy_designer.py      # Phase 8 composition ML, prototype & sweep tests
│   └── test_diffraction_and_phase_stability.py  # Phase 9 XRD, (hkl) & hull tests
├── outputs/
│   ├── figures/                    # Exported Matplotlib PNGs & 3D Plotly HTMLs
│   └── tables/                     # Exported summary & comparison CSVs
├── docs/
│   ├── architecture_and_scientific_audit.md  # Units, architecture & audit
│   ├── learning_notes.md           # Scientific & Python reference notes
│   └── project_roadmap.md          # Seven-phase project plan
├── .streamlit/
│   └── config.toml                 # Streamlit headless, privacy & theme settings
├── .env.example                    # Template for MP_API_KEY (never commit .env)
├── .gitignore
├── requirements.txt                # Cross-platform runtime dependencies (cloud & local)
├── requirements-dev.txt            # Local testing & Jupyter dependencies
├── requirements-lock.txt           # Exact Windows .venv package freeze
└── README.md
```

---

## Current Development Status

**Phase 1 — Environment Setup and Crystallography Fundamentals (Completed)**
- Isolated `.venv`, offline configuration (`src/config.py`), reusable SC/BCC/FCC crystallography module (`src/crystal_basics.py`), interactive notebook `01_crystallography_basics.ipynb`, and `pytest` checks.

**Phase 2 — Materials Data Acquisition (Completed & Expanded to 488 Materials)**
- Rate-limit-aware, cache-backed `MPRester` wrapper (`src/mp_client.py`) and cleaning/export pipeline (`src/data_acquisition.py`) with 488 unique Materials Project structures retrieved across pure metals, binary/ternary alloys, intermetallics, carbides, nitrides, and oxides.

**Phase 3 — Computational Crystal Structure Analysis (Completed)**
- Symmetry and Bravais lattice inspection (`SpacegroupAnalyzer`), explicit NumPy Minimum Image Convention (MIC) periodic distance matrix verified against `pymatgen`, radial coordination shells, Hoppe ECoN, hard-sphere APF for elemental crystals, batch analysis (`data/processed/crystal_analysis_summary.csv`), notebook `03_crystal_structure_analysis.ipynb`, and `tests/test_crystal_analysis.py`.

**Phase 4 — Scientific Visualisation and Property Analysis (Completed)**
- Structure–property correlations, Pugh ductility ratios ($K/G$), multi-material comparisons, and CSV/CIF exports (`src/property_analysis.py`), plus publication-quality Matplotlib plots and interactive 3D Plotly crystal visualisations (`src/visualization.py`), notebook `04_visualisation_and_property_analysis.ipynb`, and `tests/test_visualisation_and_properties.py`.

**Phase 5 — Streamlit Application Development (Completed)**
- Interactive 5-tab web dashboard (`app.py` + `src/dashboard_helpers.py`) uniting crystal-system/category filtering, 3D Plotly unit-cell & supercell rendering, periodic nearest-neighbour cutoff inspection, structure–property scatter analysis, side-by-side material comparisons, ML property prediction, and one-click CSV/CIF exports, verified with `tests/test_streamlit_app.py`.

**Phase 6 — Validation and Documentation (Completed)**
- End-to-end integration and real-dataset scientific consistency tests (`tests/test_end_to_end.py`), quantitative audit of units, distorted oxide polyhedra, and singular DFT elastic moduli ([docs/architecture_and_scientific_audit.md](docs/architecture_and_scientific_audit.md)), and complete user/developer documentation.

**Phase 7 — Expanded Dataset & Machine Learning Suite (Completed)**
- Expanded curated dataset to 488 materials (7 categories) and implemented leakage-free `scikit-learn` pipelines (`src/ml_models.py`) combining compositional + crystallographic descriptors to predict Bulk Modulus ($K_{\text{VRH}}$), Formation Energy ($\Delta E_f$), and DFT Band Gap ($E_g$), integrated into Tab 5 of `app.py`, notebook `05_ml_property_prediction.ipynb`, and `tests/test_ml_models.py`.

**Phase 8 — Custom Alloy & Compound Designer, GroupKFold Audit & Cloud Enhancements (Completed)**
- Built a deduplicated `4,255`-formula (`2,723` chemical systems) ground-state ML catalog (`data/processed/ml_materials_catalog.csv`) preventing polymorph overload (e.g., removing the `145`-entry `SiO2` skew).
- Implemented `src/alloy_designer.py` with 16 composition-only physical metallurgy descriptors (Hume-Rothery size mismatch $\delta$, Guo `VEC`, mixing entropy $\Delta S_{\text{mix}}/R$, electronegativity spread, composition-only packing density), `ExtraTreesRegressor` uncertainty estimates, 7-class `crystal_system` classification evaluated via unseen-chemistry `GroupKFold`, Vegard-scaled 3D prototype builder + `.cif` export, and binary/ternary composition sweeps.
- Added Tab 6 (**Custom Alloy & Compound Designer**) and external `.cif`/`POSCAR`/`.json` upload in Tab 2 of `app.py`, plus deferred heavy ML training so initial page load stays fast on Streamlit Community Cloud.

**Phase 9 — Diffraction, `(h k l)` Slip Planes & Thermodynamic Convex Hulls (Completed)**
- Implemented simulated powder XRD (`Cu Kα`, `Mo Kα`, `Co Kα`, `Fe Kα`) with Gaussian peak broadening, Bragg `(h k l)` annotations, Phase 1 idealised proxy support, and experimental XRD `.csv` overlay (`src/diffraction_and_planes.py`).
- Implemented exact reciprocal-space `(h k l)` crystal plane slicing (`go.Mesh3d` overlay inside Tab 2's 3D viewer) reporting interplanar spacing $d_{hkl}$ and planar atomic density.
- Built local binary, ternary, and multicomponent thermodynamic convex hull analysis (`pymatgen.analysis.phase_diagram`) inside Tab 6 (`src/phase_stability.py`) showing $\Delta E_{\text{hull}}$ estimates and competing equilibrium decomposition phases.

---

## Future Development Roadmap

See [docs/project_roadmap.md](docs/project_roadmap.md) for full phase milestones:
- **Phase 1:** Environment Setup and Crystallography Fundamentals *(Completed)*
- **Phase 2:** Materials Data Acquisition *(Completed)*
- **Phase 3:** Computational Crystal Structure Analysis *(Completed)*
- **Phase 4:** Scientific Visualisation and Property Analysis *(Completed)*
- **Phase 5:** Streamlit Application Development *(Completed)*
- **Phase 6:** Validation and Documentation *(Completed)*
- **Phase 7:** Expanded Dataset & Machine Learning Property Suite *(Completed)*
- **Phase 8:** Custom Alloy & Compound Designer & GroupKFold Validation *(Completed)*
- **Phase 9:** Powder XRD Simulation, `(h k l)` Planes & Convex Hull Stability *(Completed)*
