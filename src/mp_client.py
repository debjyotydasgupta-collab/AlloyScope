"""Materials Project API client, query presets, caching, and retry logic.

Phase 2 module for AlloyScope. Provides reproducible query specifications
covering pure metals, binary/ternary alloys, intermetallics, carbides, and
oxides, paired with local JSON caching and rate-limit-aware retries.

Security & scientific integrity:
    - API credentials are loaded exclusively via ``src.config.get_mp_api_key``.
    - API keys are never written to logs, exceptions, or cache files.
    - No external API requests are triggered automatically on module import.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from monty.json import MontyDecoder, MontyEncoder
from mp_api.client import MPRester
from mp_api.client.core import MPRestError

from src.config import RAW_DATA_DIR, get_mp_api_key

# Curated SummaryDoc fields used across AlloyScope Phase 2-4 workflows.
DEFAULT_SUMMARY_FIELDS: tuple[str, ...] = (
    "material_id",
    "formula_pretty",
    "chemsys",
    "elements",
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
    "is_gap_direct",
    "is_metal",
    "is_magnetic",
    "total_magnetization",
    "bulk_modulus",
    "shear_modulus",
    "theoretical",
    "deprecated",
    "structure",
)


class MaterialsProjectError(RuntimeError):
    """Base exception for AlloyScope Materials Project client failures."""


class MaterialsProjectAuthError(MaterialsProjectError):
    """Raised when the MP API key is missing, invalid, or unauthorised."""


class MaterialsProjectRateLimitError(MaterialsProjectError):
    """Raised when Materials Project API rate limits persist after retries."""


class MaterialsProjectQueryError(MaterialsProjectError):
    """Raised when a query fails due to invalid inputs or network/API errors."""


@dataclass(frozen=True)
class MaterialQuerySpec:
    """Reproducible specification for a Materials Project summary search."""

    name: str
    category: str
    description: str
    chemsys: tuple[str, ...] | None = None
    formulas: tuple[str, ...] | None = None
    elements: tuple[str, ...] | None = None
    exclude_elements: tuple[str, ...] | None = None
    num_elements: tuple[int, int] | None = None
    is_stable: bool | None = None
    energy_above_hull: tuple[float, float] | None = (0.0, 0.05)
    deprecated: bool = False
    chunk_size: int = 100
    num_chunks: int | None = 1
    fields: tuple[str, ...] = DEFAULT_SUMMARY_FIELDS

    def to_search_kwargs(self) -> dict[str, Any]:
        """Convert this query spec into arguments for ``summary.search(...)``."""
        kwargs: dict[str, Any] = {
            "deprecated": self.deprecated,
            "chunk_size": self.chunk_size,
            "fields": list(self.fields),
        }
        if self.num_chunks is not None:
            kwargs["num_chunks"] = self.num_chunks
        if self.chemsys:
            kwargs["chemsys"] = list(self.chemsys)
        if self.formulas:
            kwargs["formula"] = list(self.formulas)
        if self.elements:
            kwargs["elements"] = list(self.elements)
        if self.exclude_elements:
            kwargs["exclude_elements"] = list(self.exclude_elements)
        if self.num_elements is not None:
            kwargs["num_elements"] = self.num_elements
        if self.is_stable is not None:
            kwargs["is_stable"] = self.is_stable
        if self.energy_above_hull is not None:
            kwargs["energy_above_hull"] = self.energy_above_hull
        return kwargs

    def cache_key(self) -> str:
        """Compute a short deterministic hash identifying this query."""
        canonical = json.dumps(
            {
                "name": self.name,
                "category": self.category,
                "search_kwargs": self.to_search_kwargs(),
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


CURATED_QUERY_PRESETS: dict[str, MaterialQuerySpec] = {
    "pure_metals": MaterialQuerySpec(
        name="pure_metals",
        category="Pure Metals",
        description=(
            "Representative elemental metallic and metalloid phases "
            "(Fe, Cu, Al, Ti, Ni, W, Cr, Co, Mo, V, Nb, Ta, Zr, Mg, Zn, Si, Mn, Sn, Ag, Au)."
        ),
        chemsys=(
            "Fe", "Cu", "Al", "Ti", "Ni", "W", "Cr", "Co", "Mo", "V",
            "Nb", "Ta", "Zr", "Mg", "Zn", "Si", "Mn", "Sn", "Ag", "Au",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=120,
    ),
    "binary_alloys": MaterialQuerySpec(
        name="binary_alloys",
        category="Binary Alloys",
        description=(
            "Engineering binary metallic systems (Fe-Ni, Fe-Cr, Fe-Co, Fe-Al, Fe-Mo, "
            "Fe-V, Ti-Al, Ti-V, Ti-Nb, Ni-Al, Ni-Cr, Ni-Ti, Cu-Zn, Cu-Sn, Cu-Al, Al-Mg, "
            "Al-Si, Al-Cr, Mg-Zn, Mo-Nb, Co-Cr, Zr-Ti)."
        ),
        chemsys=(
            "Fe-Ni", "Fe-Cr", "Fe-Co", "Fe-Al", "Fe-Mo", "Fe-V",
            "Ti-Al", "Ti-V", "Ti-Nb", "Ni-Al", "Ni-Cr", "Ni-Ti",
            "Cu-Zn", "Cu-Sn", "Cu-Al", "Al-Mg", "Al-Si", "Al-Cr",
            "Mg-Zn", "Mo-Nb", "Co-Cr", "Zr-Ti",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=200,
    ),
    "ternary_alloys": MaterialQuerySpec(
        name="ternary_alloys",
        category="Ternary Alloys",
        description=(
            "Stainless steel, superalloy, and titanium ternary systems "
            "(Fe-Cr-Ni, Ti-Al-V, Ti-Al-Cr, Ni-Cr-Al, Ni-Fe-Al, Fe-Ni-Co, "
            "Al-Mg-Si, Al-Cu-Mg, Fe-Mn-Si, Co-Cr-Ni, Nb-Ti-V, Ti-Nb-Zr)."
        ),
        chemsys=(
            "Fe-Cr-Ni", "Ti-Al-V", "Ti-Al-Cr", "Ni-Cr-Al", "Ni-Fe-Al",
            "Fe-Ni-Co", "Al-Mg-Si", "Al-Cu-Mg", "Fe-Mn-Si", "Co-Cr-Ni",
            "Nb-Ti-V", "Ti-Nb-Zr",
        ),
        energy_above_hull=(0.0, 0.08),
        chunk_size=150,
    ),
    "intermetallics": MaterialQuerySpec(
        name="intermetallics",
        category="Intermetallics",
        description=(
            "Ordered structural intermetallics and silicides "
            "(Ni3Al, TiAl, Ti3Al, Fe3Al, FeAl, NiAl, CoAl, Cu3Au, Fe3Si, Ti5Si3, MoSi2, Nb3Sn, Mg2Si, Al3Ti, Al3Ni)."
        ),
        formulas=(
            "Ni3Al", "TiAl", "Ti3Al", "Fe3Al", "FeAl", "NiAl", "CoAl", "Cu3Au",
            "Fe3Si", "Ti5Si3", "MoSi2", "Nb3Sn", "Mg2Si", "Al3Ti", "Al3Ni",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=100,
    ),
    "carbides": MaterialQuerySpec(
        name="carbides",
        category="Ceramics & Carbides",
        description=(
            "Refractory and structural carbides "
            "(TiC, SiC, WC, ZrC, VC, NbC, TaC, Cr3C2, B4C, Fe3C, Mo2C, HfC)."
        ),
        formulas=(
            "TiC", "SiC", "WC", "ZrC", "VC", "NbC",
            "TaC", "Cr3C2", "B4C", "Fe3C", "Mo2C", "HfC",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=100,
    ),
    "nitrides": MaterialQuerySpec(
        name="nitrides",
        category="Ceramics & Nitrides",
        description=(
            "Hard refractory and wide-gap engineering nitrides "
            "(TiN, Si3N4, AlN, BN, ZrN, VN, CrN, GaN, TaN, HfN)."
        ),
        formulas=(
            "TiN", "Si3N4", "AlN", "BN", "ZrN",
            "VN", "CrN", "GaN", "TaN", "HfN",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=100,
    ),
    "oxides": MaterialQuerySpec(
        name="oxides",
        category="Ceramics & Oxides",
        description=(
            "Structural, refractory, and functional oxides "
            "(Al2O3, TiO2, ZrO2, MgO, Fe2O3, Fe3O4, Cr2O3, SiO2, ZnO, NiO, "
            "Cu2O, CuO, CaO, Y2O3, MgAl2O4, BaTiO3, SrTiO3, MnO2, V2O5)."
        ),
        formulas=(
            "Al2O3", "TiO2", "ZrO2", "MgO", "Fe2O3", "Fe3O4", "Cr2O3", "SiO2",
            "ZnO", "NiO", "Cu2O", "CuO", "CaO", "Y2O3", "MgAl2O4", "BaTiO3",
            "SrTiO3", "MnO2", "V2O5",
        ),
        energy_above_hull=(0.0, 0.05),
        chunk_size=200,
    ),
}


@dataclass
class QueryResult:
    """Container holding raw query records alongside provenance metadata."""

    query_name: str
    category: str
    records: list[dict[str, Any]]
    from_cache: bool
    cache_path: Path | None
    fetched_at_utc: str
    query_params: dict[str, Any]


def list_query_presets() -> dict[str, MaterialQuerySpec]:
    """Return a copy of the curated Phase 2 material query presets."""
    return dict(CURATED_QUERY_PRESETS)


def get_query_preset(name: str) -> MaterialQuerySpec:
    """Look up a curated query preset by name (case-insensitive)."""
    normalized = name.strip().lower()
    if normalized not in CURATED_QUERY_PRESETS:
        available = ", ".join(CURATED_QUERY_PRESETS)
        raise ValueError(
            f"Unknown query preset '{name}'. Available presets: {available}."
        )
    return CURATED_QUERY_PRESETS[normalized]


def _to_json_ready(value: Any) -> Any:
    """Recursively convert Pydantic/Enum/pymatgen objects for JSON caching."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "as_dict") and callable(value.as_dict):
        return value.as_dict()
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _to_json_ready(value.model_dump())
    if isinstance(value, Mapping):
        return {str(k): _to_json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_ready(item) for item in value]
    return str(value)


def normalize_summary_doc(doc: Any) -> dict[str, Any]:
    """Convert an ``MPRester`` summary document or dict into a plain dict.

    If ``doc`` is a Pydantic ``SummaryDoc`` (or a test mock object), its
    ``structure`` attribute is preserved as a ``pymatgen.core.Structure``
    instance while nested metadata objects are safely unwrapped.
    """
    if isinstance(doc, Mapping):
        return dict(doc)

    if hasattr(doc, "model_dump") and callable(doc.model_dump):
        # Extract fields explicitly rather than dumping Structure to dict first
        # so callers receive live pymatgen Structure objects directly.
        fields_dict: dict[str, Any] = {}
        model_fields = getattr(type(doc), "model_fields", {})
        for field_name in model_fields:
            if hasattr(doc, field_name):
                fields_dict[field_name] = getattr(doc, field_name)
        return fields_dict

    # Fallback for lightweight mock objects in tests
    return {
        key: val
        for key, val in vars(doc).items()
        if not key.startswith("_")
    }


def _default_rester_factory(api_key: str) -> MPRester:
    """Create a standard ``MPRester`` context manager with document models."""
    return MPRester(
        api_key=api_key,
        use_document_model=True,
        mute_progress_bars=True,
        notify_db_version=False,
    )


def _extract_status_code(exc: BaseException) -> int | None:
    """Safely extract an HTTP status code from an exception if present."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_auth_error(exc: BaseException) -> bool:
    """Return True if an exception represents an authentication failure."""
    status = _extract_status_code(exc)
    if status in (401, 403):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("unauthorized", "forbidden", "invalid api key", "api key")
    )


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception indicates HTTP 429 or API throttling."""
    status = _extract_status_code(exc)
    if status == 429:
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("429", "rate limit", "too many requests"))


def _is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception is likely transient and safe to retry."""
    if _is_rate_limit_error(exc):
        return True
    status = _extract_status_code(exc)
    if status in (500, 502, 503, 504):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


class MaterialsProjectClient:
    """Rate-limit-aware, cache-backed wrapper around ``mp_api.client.MPRester``."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = RAW_DATA_DIR,
        min_request_interval_sec: float = 0.25,
        max_retries: int = 3,
        backoff_base_sec: float = 1.0,
        cache_ttl_hours: float | None = 24.0,
        env_path: Path | None = None,
        rester_factory: Callable[[str], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if min_request_interval_sec < 0:
            raise ValueError("min_request_interval_sec cannot be negative.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if backoff_base_sec < 0:
            raise ValueError("backoff_base_sec cannot be negative.")

        self._explicit_api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.min_request_interval_sec = float(min_request_interval_sec)
        self.max_retries = int(max_retries)
        self.backoff_base_sec = float(backoff_base_sec)
        self.cache_ttl_hours = cache_ttl_hours
        self.env_path = env_path
        self._rester_factory = (
            rester_factory if rester_factory is not None else _default_rester_factory
        )
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_time: float | None = None

    def _resolve_api_key(self) -> str:
        """Resolve an explicit or environment ``MP_API_KEY`` safely."""
        if self._explicit_api_key and self._explicit_api_key.strip():
            return self._explicit_api_key.strip()
        try:
            key = get_mp_api_key(required=True, env_path=self.env_path)
        except ValueError as exc:
            raise MaterialsProjectAuthError(str(exc)) from exc
        assert key is not None
        return key

    def _cache_file_for(self, spec: MaterialQuerySpec) -> Path:
        """Return the deterministic cache file path for a query spec."""
        return self.cache_dir / f"{spec.name}_{spec.cache_key()}.cache.json"

    def _is_cache_fresh(self, cache_path: Path) -> bool:
        """Check whether a cache file exists and is within ``cache_ttl_hours``."""
        if not cache_path.exists():
            return False
        if self.cache_ttl_hours is None:
            return True
        age_seconds = time.time() - cache_path.stat().st_mtime
        return age_seconds <= self.cache_ttl_hours * 3600.0

    def _read_cache(self, cache_path: Path) -> QueryResult:
        """Deserialize a cached query payload using ``MontyDecoder``."""
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, cls=MontyDecoder)
        return QueryResult(
            query_name=payload["query_name"],
            category=payload["category"],
            records=list(payload["records"]),
            from_cache=True,
            cache_path=cache_path,
            fetched_at_utc=payload["fetched_at_utc"],
            query_params=dict(payload["query_params"]),
        )

    def _write_cache(self, cache_path: Path, result: QueryResult) -> None:
        """Persist a query payload to cache JSON using ``MontyEncoder``."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_records = [_to_json_ready(rec) for rec in result.records]
        payload = {
            "query_name": result.query_name,
            "category": result.category,
            "fetched_at_utc": result.fetched_at_utc,
            "query_params": _to_json_ready(result.query_params),
            "record_count": len(serializable_records),
            "records": serializable_records,
        }
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, cls=MontyEncoder, indent=2)

    def _throttle(self) -> None:
        """Enforce minimum spacing between consecutive live API requests."""
        if self._last_request_time is not None and self.min_request_interval_sec > 0:
            elapsed = self._clock() - self._last_request_time
            remaining = self.min_request_interval_sec - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_time = self._clock()

    def fetch_summary_records(
        self,
        spec: MaterialQuerySpec,
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> QueryResult:
        """Retrieve summary documents for ``spec`` with caching and retry logic."""
        cache_path = self._cache_file_for(spec)
        if use_cache and not force_refresh and self._is_cache_fresh(cache_path):
            return self._read_cache(cache_path)

        api_key = self._resolve_api_key()
        search_kwargs = spec.to_search_kwargs()
        last_exc: BaseException | None = None

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                with self._rester_factory(api_key) as mpr:
                    docs = mpr.materials.summary.search(**search_kwargs)
                records = [normalize_summary_doc(doc) for doc in docs]
                fetched_at = datetime.now(timezone.utc).isoformat()
                result = QueryResult(
                    query_name=spec.name,
                    category=spec.category,
                    records=records,
                    from_cache=False,
                    cache_path=cache_path if use_cache else None,
                    fetched_at_utc=fetched_at,
                    query_params=asdict(spec),
                )
                if use_cache:
                    self._write_cache(cache_path, result)
                return result
            except Exception as exc:
                last_exc = exc
                if _is_auth_error(exc):
                    raise MaterialsProjectAuthError(
                        "Materials Project authentication failed. Check that "
                        "MP_API_KEY in `.env` is valid and active."
                    ) from exc

                if _is_transient_error(exc) and attempt < self.max_retries:
                    delay = self.backoff_base_sec * (2**attempt)
                    if delay > 0:
                        self._sleep(delay)
                    continue

                if _is_rate_limit_error(exc):
                    raise MaterialsProjectRateLimitError(
                        f"Materials Project rate limit persisted after "
                        f"{self.max_retries + 1} attempts for query '{spec.name}'."
                    ) from exc

                if isinstance(exc, MPRestError):
                    raise MaterialsProjectQueryError(
                        f"Materials Project API error for query '{spec.name}': {exc}"
                    ) from exc

                raise MaterialsProjectQueryError(
                    f"Unexpected error querying '{spec.name}': {exc}"
                ) from exc

        raise MaterialsProjectQueryError(
            f"Query '{spec.name}' failed after retries: {last_exc}"
        )
