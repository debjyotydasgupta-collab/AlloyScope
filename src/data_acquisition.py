"""Materials data storage, structure export, parsing, and cleaning pipeline.

Phase 2 module for AlloyScope. Persists raw API responses to ``data/raw/``,
exports crystal structures to CIF and JSON files in ``data/structures/``, and
parses/cleans retrieved material properties into structured ``pandas`` CSV
tables under ``data/processed/``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from monty.json import MontyEncoder
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, STRUCTURES_DIR
from src.mp_client import (
    CURATED_QUERY_PRESETS,
    MaterialQuerySpec,
    MaterialsProjectAuthError,
    MaterialsProjectClient,
    MaterialsProjectError,
    QueryResult,
    _to_json_ready,
    get_query_preset,
)

PROCESSED_COLUMNS: tuple[str, ...] = (
    "material_id",
    "formula",
    "chemsys",
    "material_category",
    "elements",
    "num_elements",
    "num_sites",
    "spacegroup_symbol",
    "spacegroup_number",
    "crystal_system",
    "volume_ang3",
    "density_g_cm3",
    "formation_energy_ev_atom",
    "energy_above_hull_ev_atom",
    "is_stable",
    "band_gap_ev",
    "is_gap_direct",
    "is_metal",
    "is_magnetic",
    "total_magnetization_mu_b",
    "bulk_modulus_vrh_gpa",
    "shear_modulus_vrh_gpa",
    "theoretical",
    "deprecated",
    "structure_cif_path",
    "structure_json_path",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "num_elements",
    "num_sites",
    "spacegroup_number",
    "volume_ang3",
    "density_g_cm3",
    "formation_energy_ev_atom",
    "energy_above_hull_ev_atom",
    "band_gap_ev",
    "total_magnetization_mu_b",
    "bulk_modulus_vrh_gpa",
    "shear_modulus_vrh_gpa",
)


@dataclass(frozen=True)
class AcquisitionArtifact:
    """Summary of files generated during a single dataset acquisition run."""

    query_name: str
    category: str
    raw_count: int
    cleaned_count: int
    from_cache: bool
    raw_json_path: Path
    processed_csv_path: Path
    structure_files_count: int


def sanitize_filename_token(token: str) -> str:
    """Sanitize a chemical formula or material ID for safe Windows filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    return cleaned.strip("_") or "unknown"


def _coerce_structure(structure_obj: Any) -> Structure | None:
    """Convert a ``Structure`` or serialized dict into a ``Structure`` object."""
    if isinstance(structure_obj, Structure):
        return structure_obj
    if isinstance(structure_obj, Mapping) and "lattice" in structure_obj:
        return Structure.from_dict(dict(structure_obj))
    return None


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read either a dict key or an object attribute."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _format_elements(elements_value: Any) -> str | None:
    """Format a list of ``Element`` objects or symbols into a clean string."""
    if not elements_value:
        return None
    symbols: list[str] = []
    for elem in elements_value:
        symbol = getattr(elem, "symbol", None)
        symbols.append(str(symbol if symbol is not None else elem))
    return ", ".join(symbols)


def _format_crystal_system(value: Any) -> str | None:
    """Convert a ``CrystalSystem`` enum or string to a readable label."""
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _extract_vrh_modulus(modulus_obj: Any) -> float | None:
    """Extract the Voigt-Reuss-Hill (``vrh``) elastic modulus in GPa if present."""
    if isinstance(modulus_obj, Mapping):
        val = modulus_obj.get("vrh")
        return float(val) if val is not None else None
    return None


def save_raw_payload(
    result: QueryResult,
    output_dir: Path = RAW_DATA_DIR,
    filename: str | None = None,
) -> Path:
    """Persist raw retrieved API records and metadata to ``data/raw/``."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = filename or f"{sanitize_filename_token(result.query_name)}_raw.json"
    output_path = target_dir / target_name

    payload = {
        "query_name": result.query_name,
        "category": result.category,
        "fetched_at_utc": result.fetched_at_utc,
        "from_cache": result.from_cache,
        "query_params": _to_json_ready(result.query_params),
        "record_count": len(result.records),
        "records": [_to_json_ready(rec) for rec in result.records],
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, cls=MontyEncoder, indent=2)
    return output_path


def save_structure_files(
    records: Sequence[Mapping[str, Any]],
    structures_dir: Path = STRUCTURES_DIR,
    formats: Sequence[str] = ("cif", "json"),
) -> dict[str, dict[str, Path]]:
    """Save crystal structures as CIF and/or JSON files in ``data/structures/``."""
    target_dir = Path(structures_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    normalized_formats = tuple(fmt.strip().lower() for fmt in formats)

    for fmt in normalized_formats:
        if fmt not in ("cif", "json"):
            raise ValueError(f"Unsupported structure format '{fmt}'. Use 'cif' or 'json'.")

    saved_paths: dict[str, dict[str, Path]] = {}

    for rec in records:
        material_id = rec.get("material_id")
        if not material_id:
            continue
        structure = _coerce_structure(rec.get("structure"))
        if structure is None:
            continue

        formula = rec.get("formula_pretty") or structure.composition.reduced_formula
        stem = f"{sanitize_filename_token(str(material_id))}_{sanitize_filename_token(str(formula))}"
        entry_paths: dict[str, Path] = {}

        if "cif" in normalized_formats:
            cif_path = target_dir / f"{stem}.cif"
            CifWriter(structure).write_file(str(cif_path))
            entry_paths["cif"] = cif_path

        if "json" in normalized_formats:
            json_path = target_dir / f"{stem}.json"
            with json_path.open("w", encoding="utf-8") as handle:
                json.dump(structure.as_dict(), handle, indent=2)
            entry_paths["json"] = json_path

        if entry_paths:
            saved_paths[str(material_id)] = entry_paths

    return saved_paths


def extract_record_row(
    record: Mapping[str, Any],
    category: str = "",
    structure_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Flatten a single summary record into a tabular dictionary."""
    symmetry = record.get("symmetry")
    structure = _coerce_structure(record.get("structure"))

    # Use structure.volume / num_sites as fallback only if summary fields omitted
    volume_val = record.get("volume")
    if volume_val is None and structure is not None:
        volume_val = structure.volume

    nsites_val = record.get("nsites")
    if nsites_val is None and structure is not None:
        nsites_val = structure.num_sites

    cif_path = structure_paths.get("cif") if structure_paths else None
    json_path = structure_paths.get("json") if structure_paths else None

    return {
        "material_id": record.get("material_id"),
        "formula": record.get("formula_pretty"),
        "chemsys": record.get("chemsys"),
        "material_category": category or None,
        "elements": _format_elements(record.get("elements")),
        "num_elements": record.get("nelements"),
        "num_sites": nsites_val,
        "spacegroup_symbol": _read_attr_or_key(symmetry, "symbol"),
        "spacegroup_number": _read_attr_or_key(symmetry, "number"),
        "crystal_system": _format_crystal_system(
            _read_attr_or_key(symmetry, "crystal_system")
        ),
        "volume_ang3": volume_val,
        "density_g_cm3": record.get("density"),
        "formation_energy_ev_atom": record.get("formation_energy_per_atom"),
        "energy_above_hull_ev_atom": record.get("energy_above_hull"),
        "is_stable": record.get("is_stable"),
        "band_gap_ev": record.get("band_gap"),
        "is_gap_direct": record.get("is_gap_direct"),
        "is_metal": record.get("is_metal"),
        "is_magnetic": record.get("is_magnetic"),
        "total_magnetization_mu_b": record.get("total_magnetization"),
        "bulk_modulus_vrh_gpa": _extract_vrh_modulus(record.get("bulk_modulus")),
        "shear_modulus_vrh_gpa": _extract_vrh_modulus(record.get("shear_modulus")),
        "theoretical": record.get("theoretical"),
        "deprecated": bool(record.get("deprecated", False)),
        "structure_cif_path": str(cif_path) if cif_path is not None else None,
        "structure_json_path": str(json_path) if json_path is not None else None,
    }


def parse_summary_records(
    records: Sequence[Mapping[str, Any]],
    category: str = "",
    structure_paths_by_id: Mapping[str, Mapping[str, Path]] | None = None,
) -> pd.DataFrame:
    """Convert raw summary records into a structured ``pandas.DataFrame``."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        material_id = rec.get("material_id")
        paths = (
            structure_paths_by_id.get(str(material_id))
            if structure_paths_by_id and material_id is not None
            else None
        )
        rows.append(
            extract_record_row(rec, category=category, structure_paths=paths)
        )

    if not rows:
        return pd.DataFrame(columns=list(PROCESSED_COLUMNS))
    return pd.DataFrame(rows, columns=list(PROCESSED_COLUMNS))


def clean_materials_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, validate, deduplicate, and deterministically sort material records."""
    if df.empty:
        return pd.DataFrame(columns=list(PROCESSED_COLUMNS))

    cleaned = df.copy()

    # Normalize identifier strings and drop rows without essential keys
    cleaned["material_id"] = cleaned["material_id"].astype("string").str.strip()
    cleaned["formula"] = cleaned["formula"].astype("string").str.strip()
    cleaned = cleaned.dropna(subset=["material_id", "formula"])
    cleaned = cleaned[(cleaned["material_id"] != "") & (cleaned["formula"] != "")]

    # Exclude deprecated entries if any slipped into raw payloads
    if "deprecated" in cleaned.columns:
        is_deprecated = cleaned["deprecated"].fillna(False).astype(bool)
        cleaned = cleaned[~is_deprecated]

    # Coerce physical numeric columns without inventing missing measurements
    for col in NUMERIC_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Enforce physical positivity when volume or density is provided
    for positive_col in ("volume_ang3", "density_g_cm3"):
        valid_mask = cleaned[positive_col].isna() | (cleaned[positive_col] > 0)
        cleaned = cleaned[valid_mask]

    # Guard against diverged DFT elastic-tensor singularities (e.g., |K| > 600 GPa or <= 0)
    for modulus_col in ("bulk_modulus_vrh_gpa", "shear_modulus_vrh_gpa"):
        if modulus_col in cleaned.columns:
            vals = cleaned[modulus_col]
            cleaned[modulus_col] = vals.where((vals > 0) & (vals <= 600.0))

    # Remove duplicate material_id rows deterministically
    cleaned = cleaned.drop_duplicates(subset=["material_id"], keep="first")

    # Cast integer counts to nullable Int64 where appropriate
    for int_col in ("num_elements", "num_sites", "spacegroup_number"):
        cleaned[int_col] = cleaned[int_col].round().astype("Int64")

    cleaned = cleaned.sort_values(
        by=["material_category", "energy_above_hull_ev_atom", "material_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    return cleaned


def save_processed_table(
    df: pd.DataFrame,
    filename: str,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Save a cleaned materials DataFrame to CSV in ``data/processed/``."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def acquire_dataset(
    spec: MaterialQuerySpec,
    client: MaterialsProjectClient | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    structures_dir: Path | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    save_structures: bool = True,
    structure_formats: Sequence[str] = ("cif", "json"),
) -> tuple[AcquisitionArtifact, pd.DataFrame]:
    """Execute one reproducible acquisition workflow end to end."""
    target_raw_dir = RAW_DATA_DIR if raw_dir is None else Path(raw_dir)
    target_processed_dir = (
        PROCESSED_DATA_DIR if processed_dir is None else Path(processed_dir)
    )
    target_structures_dir = (
        STRUCTURES_DIR if structures_dir is None else Path(structures_dir)
    )

    active_client = (
        client
        if client is not None
        else MaterialsProjectClient(cache_dir=target_raw_dir)
    )
    result = active_client.fetch_summary_records(
        spec=spec,
        use_cache=use_cache,
        force_refresh=force_refresh,
    )

    raw_path = save_raw_payload(result, output_dir=target_raw_dir)
    structure_paths_by_id: dict[str, dict[str, Path]] = {}
    if save_structures and result.records:
        structure_paths_by_id = save_structure_files(
            result.records,
            structures_dir=target_structures_dir,
            formats=structure_formats,
        )

    raw_df = parse_summary_records(
        result.records,
        category=spec.category,
        structure_paths_by_id=structure_paths_by_id,
    )
    cleaned_df = clean_materials_dataframe(raw_df)
    csv_name = f"{sanitize_filename_token(spec.name)}_cleaned.csv"
    csv_path = save_processed_table(
        cleaned_df,
        filename=csv_name,
        output_dir=target_processed_dir,
    )

    artifact = AcquisitionArtifact(
        query_name=spec.name,
        category=spec.category,
        raw_count=len(result.records),
        cleaned_count=len(cleaned_df),
        from_cache=result.from_cache,
        raw_json_path=raw_path,
        processed_csv_path=csv_path,
        structure_files_count=sum(
            len(paths) for paths in structure_paths_by_id.values()
        ),
    )
    return artifact, cleaned_df


def acquire_presets(
    preset_names: Sequence[str] | None = None,
    client: MaterialsProjectClient | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    structures_dir: Path | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> tuple[list[AcquisitionArtifact], pd.DataFrame]:
    """Run acquisition for multiple curated presets and build a combined CSV."""
    target_raw_dir = RAW_DATA_DIR if raw_dir is None else Path(raw_dir)
    target_processed_dir = (
        PROCESSED_DATA_DIR if processed_dir is None else Path(processed_dir)
    )
    target_structures_dir = (
        STRUCTURES_DIR if structures_dir is None else Path(structures_dir)
    )

    names = list(preset_names) if preset_names else list(CURATED_QUERY_PRESETS.keys())
    active_client = (
        client
        if client is not None
        else MaterialsProjectClient(cache_dir=target_raw_dir)
    )

    artifacts: list[AcquisitionArtifact] = []
    frames: list[pd.DataFrame] = []

    for name in names:
        spec = get_query_preset(name)
        artifact, df = acquire_dataset(
            spec=spec,
            client=active_client,
            raw_dir=target_raw_dir,
            processed_dir=target_processed_dir,
            structures_dir=target_structures_dir,
            use_cache=use_cache,
            force_refresh=force_refresh,
        )
        artifacts.append(artifact)
        if not df.empty:
            frames.append(df)

    combined = (
        clean_materials_dataframe(pd.concat(frames, ignore_index=True))
        if frames
        else pd.DataFrame(columns=list(PROCESSED_COLUMNS))
    )
    save_processed_table(
        combined,
        filename="all_materials_cleaned.csv",
        output_dir=target_processed_dir,
    )
    return artifacts, combined


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 2 Materials Project acquisition."""
    parser = argparse.ArgumentParser(
        description="AlloyScope Phase 2 — Materials Project Data Acquisition"
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List all curated query presets and exit (offline).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Acquire a single curated preset by name (e.g., pure_metals).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Acquire all curated presets and generate all_materials_cleaned.csv.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore cached raw responses and query the Materials Project API.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for reproducible Materials Project data acquisition."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_presets or (args.preset is None and not args.all):
        print("AlloyScope Phase 2 — Curated Materials Project Query Presets:")
        for key, spec in CURATED_QUERY_PRESETS.items():
            print(f"  - {key:15s} | {spec.category:20s} | {spec.description}")
        if args.preset is None and not args.all and not args.list_presets:
            print(
                "\nTip: Pass --preset <name> or --all to run acquisition "
                "(requires MP_API_KEY in .env unless cached)."
            )
        return 0

    try:
        if args.all:
            artifacts, combined = acquire_presets(force_refresh=args.force_refresh)
            for art in artifacts:
                source = "cache" if art.from_cache else "API"
                print(
                    f"[{art.query_name}] {art.cleaned_count} materials ({source}) "
                    f"-> {art.processed_csv_path.name}"
                )
            print(f"Combined cleaned records: {len(combined)}")
            return 0

        spec = get_query_preset(args.preset)
        artifact, _ = acquire_dataset(spec=spec, force_refresh=args.force_refresh)
        source = "cache" if artifact.from_cache else "API"
        print(
            f"[{artifact.query_name}] {artifact.cleaned_count} materials ({source}) "
            f"-> {artifact.processed_csv_path}"
        )
        return 0
    except MaterialsProjectAuthError as exc:
        print(f"Authentication required: {exc}", file=sys.stderr)
        return 1
    except (MaterialsProjectError, ValueError) as exc:
        print(f"Acquisition failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
