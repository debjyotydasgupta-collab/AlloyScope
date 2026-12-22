"""Mocked unit tests for AlloyScope Phase 2 Materials Project acquisition."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Element, Lattice, Structure

from src.data_acquisition import (
    PROCESSED_COLUMNS,
    acquire_dataset,
    acquire_presets,
    clean_materials_dataframe,
    main as acquisition_cli_main,
    parse_summary_records,
    save_structure_files,
)
from src.mp_client import (
    MaterialsProjectAuthError,
    MaterialsProjectClient,
    MaterialsProjectRateLimitError,
    get_query_preset,
    list_query_presets,
)


class _DummyCrystalSystem(Enum):
    CUBIC = "Cubic"
    TETRAGONAL = "Tetragonal"


@dataclass
class _DummySymmetry:
    symbol: str
    number: int
    crystal_system: Any


@dataclass
class _DummySummaryDoc:
    material_id: str
    formula_pretty: str
    chemsys: str
    elements: list[Any]
    nelements: int
    nsites: int
    volume: float
    density: float
    density_atomic: float
    symmetry: Any
    formation_energy_per_atom: float | None
    energy_above_hull: float | None
    is_stable: bool
    band_gap: float | None
    is_gap_direct: bool | None
    is_metal: bool | None
    is_magnetic: bool | None
    total_magnetization: float | None
    bulk_modulus: dict[str, float] | None
    shear_modulus: dict[str, float] | None
    theoretical: bool
    deprecated: bool
    structure: Structure


class _FakeHttpError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeSummaryRoute:
    def __init__(self, handler) -> None:
        self._handler = handler

    def search(self, **kwargs: Any) -> list[Any]:
        return self._handler(**kwargs)


class _FakeMaterialsNamespace:
    def __init__(self, handler) -> None:
        self.summary = _FakeSummaryRoute(handler)


class _FakeMPRester:
    def __init__(self, handler) -> None:
        self.materials = _FakeMaterialsNamespace(handler)

    def __enter__(self) -> _FakeMPRester:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _sample_docs() -> list[_DummySummaryDoc]:
    """Create in-memory mock SummaryDoc records for unit tests only."""
    fe_bcc = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    tic_rocksalt = Structure(
        Lattice.cubic(4.33),
        ["Ti", "Ti", "Ti", "Ti", "C", "C", "C", "C"],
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
    return [
        _DummySummaryDoc(
            material_id="mp-test-fe",
            formula_pretty="Fe",
            chemsys="Fe",
            elements=[Element("Fe")],
            nelements=1,
            nsites=2,
            volume=fe_bcc.volume,
            density=7.87,
            density_atomic=fe_bcc.volume / 2.0,
            symmetry=_DummySymmetry("Im-3m", 229, _DummyCrystalSystem.CUBIC),
            formation_energy_per_atom=0.0,
            energy_above_hull=0.0,
            is_stable=True,
            band_gap=0.0,
            is_gap_direct=False,
            is_metal=True,
            is_magnetic=True,
            total_magnetization=4.4,
            bulk_modulus={"vrh": 170.0},
            shear_modulus={"vrh": 82.0},
            theoretical=False,
            deprecated=False,
            structure=fe_bcc,
        ),
        _DummySummaryDoc(
            material_id="mp-test-tic",
            formula_pretty="TiC",
            chemsys="C-Ti",
            elements=[Element("C"), Element("Ti")],
            nelements=2,
            nsites=8,
            volume=tic_rocksalt.volume,
            density=4.93,
            density_atomic=tic_rocksalt.volume / 8.0,
            symmetry=_DummySymmetry("Fm-3m", 225, _DummyCrystalSystem.CUBIC),
            formation_energy_per_atom=-0.95,
            energy_above_hull=0.0,
            is_stable=True,
            band_gap=0.0,
            is_gap_direct=False,
            is_metal=True,
            is_magnetic=False,
            total_magnetization=0.0,
            bulk_modulus=None,  # Missing optional elastic property
            shear_modulus=None,
            theoretical=False,
            deprecated=False,
            structure=tic_rocksalt,
        ),
    ]


def test_curated_presets_cover_all_material_families() -> None:
    """Verify all six target material families have valid presets and search kwargs."""
    presets = list_query_presets()
    expected_keys = {
        "pure_metals",
        "binary_alloys",
        "ternary_alloys",
        "intermetallics",
        "carbides",
        "oxides",
    }
    assert expected_keys.issubset(presets.keys())
    cache_keys = {spec.cache_key() for spec in presets.values()}
    assert len(cache_keys) == len(presets)

    carbides = get_query_preset("CARBIDES")
    kwargs = carbides.to_search_kwargs()
    assert kwargs["deprecated"] is False
    assert "TiC" in kwargs["formula"]
    assert "fields" in kwargs


def test_client_requires_api_key_when_cache_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify MaterialsProjectAuthError is raised cleanly without MP_API_KEY."""
    monkeypatch.delenv("MP_API_KEY", raising=False)
    client = MaterialsProjectClient(
        cache_dir=tmp_path / "raw",
        env_path=tmp_path / ".env.missing",
    )
    spec = get_query_preset("pure_metals")

    with pytest.raises(MaterialsProjectAuthError, match="MP_API_KEY"):
        client.fetch_summary_records(spec, use_cache=True)


def test_client_caches_and_reloads_structures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify live fetch writes cache and subsequent call uses cache offline."""
    calls: list[dict[str, Any]] = []
    docs = _sample_docs()

    def handler(**kwargs: Any) -> list[Any]:
        calls.append(kwargs)
        return docs

    client = MaterialsProjectClient(
        api_key="dummy_test_key",
        cache_dir=tmp_path / "raw",
        min_request_interval_sec=0.0,
        rester_factory=lambda _key: _FakeMPRester(handler),
    )
    spec = get_query_preset("pure_metals")

    first = client.fetch_summary_records(spec, use_cache=True)
    assert first.from_cache is False
    assert len(calls) == 1
    assert first.cache_path is not None and first.cache_path.exists()
    assert isinstance(first.records[0]["structure"], Structure)

    # Now remove API key and create fresh client pointing at the same cache
    monkeypatch.delenv("MP_API_KEY", raising=False)
    offline_client = MaterialsProjectClient(
        api_key=None,
        cache_dir=tmp_path / "raw",
        env_path=tmp_path / ".env.missing",
        rester_factory=lambda _key: _FakeMPRester(handler),
    )
    cached = offline_client.fetch_summary_records(spec, use_cache=True)
    assert cached.from_cache is True
    assert len(calls) == 1  # No extra API call
    assert len(cached.records) == 2
    assert isinstance(cached.records[0]["structure"], Structure)

    # Force refresh bypasses cache and hits API again
    refreshed = client.fetch_summary_records(spec, use_cache=True, force_refresh=True)
    assert refreshed.from_cache is False
    assert len(calls) == 2


def test_client_retries_on_rate_limit_then_succeeds(tmp_path: Path) -> None:
    """Verify exponential backoff retries succeed on transient 429 errors."""
    attempts = 0
    sleep_delays: list[float] = []
    docs = _sample_docs()[:1]

    def handler(**_kwargs: Any) -> list[Any]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _FakeHttpError("Too many requests (429 rate limit)", status_code=429)
        return docs

    client = MaterialsProjectClient(
        api_key="dummy_test_key",
        cache_dir=tmp_path / "raw",
        min_request_interval_sec=0.0,
        max_retries=3,
        backoff_base_sec=0.5,
        rester_factory=lambda _key: _FakeMPRester(handler),
        sleep_fn=sleep_delays.append,
    )
    result = client.fetch_summary_records(get_query_preset("pure_metals"), use_cache=False)

    assert attempts == 3
    assert sleep_delays == [0.5, 1.0]
    assert len(result.records) == 1


def test_client_rate_limit_exhaustion_and_auth_no_key_leak(tmp_path: Path) -> None:
    """Verify exhausted 429 and 401 errors raise clear exceptions without leaking key."""
    secret = "SECRET_SHOULD_NEVER_APPEAR"

    def rate_limit_handler(**_kwargs: Any):
        raise _FakeHttpError("429 rate limit exceeded", status_code=429)

    rate_client = MaterialsProjectClient(
        api_key=secret,
        cache_dir=tmp_path / "raw",
        min_request_interval_sec=0.0,
        max_retries=1,
        backoff_base_sec=0.1,
        rester_factory=lambda _key: _FakeMPRester(rate_limit_handler),
        sleep_fn=lambda _sec: None,
    )
    with pytest.raises(MaterialsProjectRateLimitError) as rl_err:
        rate_client.fetch_summary_records(get_query_preset("oxides"), use_cache=False)
    assert secret not in str(rl_err.value)

    auth_attempts = 0

    def auth_handler(**_kwargs: Any):
        nonlocal auth_attempts
        auth_attempts += 1
        raise _FakeHttpError(f"401 Unauthorized for {secret}", status_code=401)

    auth_client = MaterialsProjectClient(
        api_key=secret,
        cache_dir=tmp_path / "raw",
        min_request_interval_sec=0.0,
        max_retries=3,
        rester_factory=lambda _key: _FakeMPRester(auth_handler),
        sleep_fn=lambda _sec: None,
    )
    with pytest.raises(MaterialsProjectAuthError) as auth_err:
        auth_client.fetch_summary_records(get_query_preset("oxides"), use_cache=False)
    assert auth_attempts == 1  # Do not retry bad auth
    assert secret not in str(auth_err.value)


def test_save_structure_files_cif_and_json_roundtrip(tmp_path: Path) -> None:
    """Verify CIF and JSON exports can be reloaded by pymatgen accurately."""
    docs = _sample_docs()
    records = [
        {"material_id": d.material_id, "formula_pretty": d.formula_pretty, "structure": d.structure}
        for d in docs
    ]
    saved = save_structure_files(records, structures_dir=tmp_path / "structures")
    assert set(saved.keys()) == {"mp-test-fe", "mp-test-tic"}

    reloaded_cif = Structure.from_file(saved["mp-test-fe"]["cif"])
    with saved["mp-test-fe"]["json"].open("r", encoding="utf-8") as handle:
        reloaded_json = Structure.from_dict(json.load(handle))

    assert reloaded_cif.volume == pytest.approx(docs[0].structure.volume, rel=1e-4)
    assert reloaded_json.volume == pytest.approx(docs[0].structure.volume, rel=1e-12)
    assert reloaded_json.num_sites == docs[0].structure.num_sites


def test_parse_and_clean_materials_dataframe() -> None:
    """Verify parsing, deduplication, deprecated filtering, and missing-value preservation."""
    docs = _sample_docs()
    bad_volume_doc = _DummySummaryDoc(
        **{
            **docs[0].__dict__,
            "material_id": "mp-bad-vol",
            "volume": -5.0,
        }
    )
    deprecated_doc = _DummySummaryDoc(
        **{
            **docs[0].__dict__,
            "material_id": "mp-old",
            "deprecated": True,
        }
    )
    duplicate_doc = docs[0]

    raw_records = [
        doc.__dict__ for doc in [docs[1], docs[0], duplicate_doc, deprecated_doc, bad_volume_doc]
    ]
    raw_df = parse_summary_records(raw_records, category="Mixed Test")
    assert list(raw_df.columns) == list(PROCESSED_COLUMNS)

    cleaned = clean_materials_dataframe(raw_df)
    assert len(cleaned) == 2
    assert list(cleaned["material_id"]) == ["mp-test-fe", "mp-test-tic"]

    tic_row = cleaned.loc[cleaned["material_id"] == "mp-test-tic"].iloc[0]
    assert tic_row["spacegroup_symbol"] == "Fm-3m"
    assert int(tic_row["spacegroup_number"]) == 225
    assert tic_row["crystal_system"] == "Cubic"
    assert pd.isna(tic_row["bulk_modulus_vrh_gpa"])  # Preserves missing values as NaN
    assert not np.isfinite(tic_row["shear_modulus_vrh_gpa"])


def test_acquire_dataset_and_presets_end_to_end_mocked(tmp_path: Path) -> None:
    """Verify full mocked acquisition writes raw JSON, structures, and cleaned CSV."""
    docs = _sample_docs()
    client = MaterialsProjectClient(
        api_key="dummy_test_key",
        cache_dir=tmp_path / "raw",
        min_request_interval_sec=0.0,
        rester_factory=lambda _key: _FakeMPRester(lambda **_kw: docs),
    )

    artifact, df = acquire_dataset(
        spec=get_query_preset("carbides"),
        client=client,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        structures_dir=tmp_path / "structures",
    )
    assert artifact.raw_count == 2
    assert artifact.cleaned_count == 2
    assert artifact.structure_files_count == 4  # 2 CIF + 2 JSON
    assert artifact.raw_json_path.exists()
    assert artifact.processed_csv_path.exists()
    assert len(df) == 2

    reloaded_csv = pd.read_csv(artifact.processed_csv_path)
    assert set(reloaded_csv["material_id"]) == {"mp-test-fe", "mp-test-tic"}

    artifacts, combined = acquire_presets(
        preset_names=["pure_metals", "carbides"],
        client=client,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        structures_dir=tmp_path / "structures",
    )
    assert len(artifacts) == 2
    assert (tmp_path / "processed" / "all_materials_cleaned.csv").exists()
    assert len(combined) == 2  # Deduplicated by material_id across presets


def test_cli_list_presets_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify CLI lists presets offline and handles missing API key cleanly."""
    exit_code = acquisition_cli_main(["--list-presets"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "pure_metals" in captured.out
    assert "oxides" in captured.out

    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.setattr("src.config.ENV_FILE", tmp_path / ".env.missing")
    monkeypatch.setattr("src.data_acquisition.RAW_DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr("src.data_acquisition.PROCESSED_DATA_DIR", tmp_path / "processed")
    monkeypatch.setattr("src.data_acquisition.STRUCTURES_DIR", tmp_path / "structures")
    err_code = acquisition_cli_main(["--preset", "pure_metals"])
    err_captured = capsys.readouterr()
    assert err_code == 1
    assert "Authentication required" in err_captured.err
