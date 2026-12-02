"""Validated data adapter for the approved Allen Cell Types mouse VISp JSON subset."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from neurogenesis.experiments.manifest import file_sha256

APPROVED_SPECIES = "Mus musculus"
APPROVED_MODALITY_TOKEN = "electrophysiology"
EXPECTED_ALLEN_UNITS: dict[str, str] = {
    "vrest": "mV",
    "ri": "MOhm",
    "tau": "ms",
    "threshold_v_long_square": "mV",
    "fast_trough_v_long_square": "mV",
    "threshold_i_long_square": "pA",
    "f_i_curve_slope": "Hz/pA",
    "avg_isi": "ms",
    "latency": "s",
    "adaptation": "dimensionless",
    "sweep_stimulus_amplitude": "pA",
    "sweep_stimulus_duration": "s",
}

REQUIRED_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "source_name",
        "source_url",
        "dataset_title",
        "accession_or_persistent_id",
        "version",
        "retrieved_at_utc",
        "species",
        "modality",
        "license_spdx",
        "license_url",
        "access_requirements",
        "redistribution_allowed",
        "raw_data_location",
        "checksums",
    }
)
ALLOWED_MANIFEST_KEYS = REQUIRED_MANIFEST_KEYS | frozenset(
    {"brain_region", "experiment_or_task", "data_use_terms_url", "source_paper_doi", "notes"}
)


@dataclass(frozen=True)
class AllenCellRecord:
    """Validated mouse single-neuron electrophysiology summary record."""

    specimen_id: int
    specimen_name: str
    species: str
    brain_region: str
    dendrite_type: str
    vrest_mv: float
    ri_mohm: float
    tau_ms: float
    threshold_i_pa: float
    threshold_v_mv: float
    fast_trough_v_mv: float
    f_i_curve_slope_hz_per_pa: float
    adaptation: float
    latency_s: float
    avg_isi_ms: float | None = None


@dataclass(frozen=True)
class AllenSweepRecord:
    """Validated Allen Cell Types Long Square sweep summary record."""

    specimen_id: int
    sweep_number: int
    stimulus_name: str
    stimulus_amplitude_pa: float
    stimulus_duration_s: float
    num_spikes: int
    raw_stimulus_units: str


@dataclass(frozen=True)
class ValidatedAllenBundle:
    """Manifest-verified mouse VISp Allen Cell Types subset."""

    manifest: dict[str, Any]
    units: dict[str, str]
    specimens: tuple[AllenCellRecord, ...]
    sweeps_by_specimen: dict[int, tuple[AllenSweepRecord, ...]]


def _require_nonempty_str(obj: dict[str, Any], key: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field '{key}' must be a non-empty string.")
    return val.strip()


def _require_finite_float(
    obj: dict[str, Any],
    key: str,
    *,
    low: float | None = None,
    high: float | None = None,
) -> float:
    raw = obj.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"Field '{key}' must be a finite number, got {raw!r}.")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Field '{key}' must be finite, got {val!r}.")
    if low is not None and val < low:
        raise ValueError(f"Field '{key}'={val} is below physiological minimum {low}.")
    if high is not None and val > high:
        raise ValueError(f"Field '{key}'={val} exceeds physiological maximum {high}.")
    return val


def validate_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Validate dataset manifest schema, species/modality labels, and checksum structure."""
    path = Path(manifest_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Dataset manifest must deserialize to a YAML mapping.")

    missing = REQUIRED_MANIFEST_KEYS - set(raw.keys())
    if missing:
        raise ValueError(f"Dataset manifest missing required fields: {sorted(missing)}")
    extra = set(raw.keys()) - ALLOWED_MANIFEST_KEYS
    if extra:
        raise ValueError(f"Dataset manifest contains disallowed fields: {sorted(extra)}")

    if raw["schema_version"] != 1:
        raise ValueError(f"Unsupported manifest schema_version: {raw['schema_version']!r}")
    for key in (
        "source_name",
        "source_url",
        "dataset_title",
        "accession_or_persistent_id",
        "version",
        "retrieved_at_utc",
        "license_spdx",
        "license_url",
        "raw_data_location",
    ):
        _require_nonempty_str(raw, key)

    species = _require_nonempty_str(raw, "species")
    if species != APPROVED_SPECIES:
        raise ValueError(f"Unapproved dataset species {species!r}; expected {APPROVED_SPECIES!r}.")
    modality = _require_nonempty_str(raw, "modality")
    if APPROVED_MODALITY_TOKEN not in modality.lower():
        raise ValueError(
            f"Dataset modality {modality!r} does not match {APPROVED_MODALITY_TOKEN!r}."
        )
    if not isinstance(raw["redistribution_allowed"], bool):
        raise ValueError("Manifest 'redistribution_allowed' must be a boolean.")
    if not isinstance(raw["access_requirements"], list) or not all(
        isinstance(item, str) and item.strip() for item in raw["access_requirements"]
    ):
        raise ValueError("Manifest 'access_requirements' must be a list of non-empty strings.")

    checksums = raw["checksums"]
    if not isinstance(checksums, list):
        raise ValueError("Manifest 'checksums' must be a list.")
    for idx, entry in enumerate(checksums):
        if not isinstance(entry, dict) or set(entry.keys()) != {"algorithm", "value", "path"}:
            raise ValueError(f"Manifest checksums[{idx}] must contain algorithm, value, path.")
        if entry["algorithm"] != "sha256":
            raise ValueError(f"Unsupported checksum algorithm: {entry['algorithm']!r}.")
        _require_nonempty_str(entry, "value")
        _require_nonempty_str(entry, "path")

    return dict(raw)


def _verify_bundle_checksum(
    manifest: dict[str, Any],
    bundle_path: Path,
    base_dir: Path,
) -> None:
    checksums: list[dict[str, str]] = manifest["checksums"]
    if not checksums:
        raise ValueError("Manifest 'checksums' is empty; cannot verify raw bundle integrity.")

    resolved_bundle = bundle_path.resolve()
    actual_hash = file_sha256(resolved_bundle)
    if actual_hash == "missing":
        raise FileNotFoundError(f"Dataset bundle file not found: {resolved_bundle}")

    matched = False
    for entry in checksums:
        candidate = (base_dir / entry["path"]).resolve()
        if candidate == resolved_bundle or candidate.name == resolved_bundle.name:
            if entry["value"] != actual_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {resolved_bundle}: "
                    f"manifest={entry['value']} actual={actual_hash}"
                )
            matched = True
    if not matched:
        raise ValueError(f"No manifest checksum entry references {bundle_path.name}.")


def _parse_specimen(raw: dict[str, Any]) -> AllenCellRecord:
    specimen_id = raw.get("specimen_id")
    if isinstance(specimen_id, bool) or not isinstance(specimen_id, int) or specimen_id <= 0:
        raise ValueError(f"Invalid specimen_id: {specimen_id!r}")
    species = _require_nonempty_str(raw, "species")
    if species != APPROVED_SPECIES:
        raise ValueError(
            f"Specimen {specimen_id} has unapproved species {species!r}; "
            f"expected {APPROVED_SPECIES!r}."
        )
    brain_region = _require_nonempty_str(raw, "brain_region")
    if not brain_region.startswith("VISp"):
        raise ValueError(f"Specimen {specimen_id} region {brain_region!r} is outside VISp.")
    dendrite_type = _require_nonempty_str(raw, "dendrite_type")
    if dendrite_type not in {"spiny", "aspiny", "sparsely spiny"}:
        raise ValueError(f"Specimen {specimen_id} invalid dendrite_type {dendrite_type!r}.")

    vrest = _require_finite_float(raw, "vrest", low=-110.0, high=-30.0)
    ri = _require_finite_float(raw, "ri", low=1.0, high=5000.0)
    tau = _require_finite_float(raw, "tau", low=0.5, high=500.0)
    thresh_i = _require_finite_float(raw, "threshold_i_long_square", low=1.0, high=2000.0)
    thresh_v = _require_finite_float(raw, "threshold_v_long_square", low=-70.0, high=20.0)
    trough_v = _require_finite_float(raw, "fast_trough_v_long_square", low=-110.0, high=10.0)
    if thresh_v <= vrest:
        raise ValueError(
            f"Specimen {specimen_id}: threshold_v_long_square ({thresh_v}) <= vrest ({vrest})."
        )
    if trough_v >= thresh_v:
        raise ValueError(
            f"Specimen {specimen_id}: fast_trough_v ({trough_v}) >= threshold_v ({thresh_v})."
        )

    slope = _require_finite_float(raw, "f_i_curve_slope", low=0.0, high=10.0)
    adaptation = _require_finite_float(raw, "adaptation", low=-1.0, high=2.0)
    latency_s = _require_finite_float(raw, "latency", low=0.0, high=2.0)
    raw_isi = raw.get("avg_isi")
    avg_isi: float | None = None
    if raw_isi is not None:
        avg_isi = _require_finite_float(raw, "avg_isi", low=1.0, high=2000.0)

    return AllenCellRecord(
        specimen_id=specimen_id,
        specimen_name=_require_nonempty_str(raw, "specimen_name"),
        species=species,
        brain_region=brain_region,
        dendrite_type=dendrite_type,
        vrest_mv=vrest,
        ri_mohm=ri,
        tau_ms=tau,
        threshold_i_pa=thresh_i,
        threshold_v_mv=thresh_v,
        fast_trough_v_mv=trough_v,
        f_i_curve_slope_hz_per_pa=slope,
        adaptation=adaptation,
        latency_s=latency_s,
        avg_isi_ms=avg_isi,
    )


def _parse_sweep(raw: dict[str, Any], valid_specimen_ids: set[int]) -> AllenSweepRecord:
    specimen_id = raw.get("specimen_id")
    if isinstance(specimen_id, bool) or not isinstance(specimen_id, int):
        raise ValueError(f"Invalid sweep specimen_id: {specimen_id!r}")
    if specimen_id not in valid_specimen_ids:
        raise ValueError(f"Sweep references unknown specimen_id={specimen_id}.")
    sweep_number = raw.get("sweep_number")
    if isinstance(sweep_number, bool) or not isinstance(sweep_number, int) or sweep_number < 0:
        raise ValueError(f"Invalid sweep_number: {sweep_number!r}")

    stim_name = _require_nonempty_str(raw, "stimulus_name")
    if stim_name != "Long Square":
        raise ValueError(f"Unsupported sweep stimulus_name {stim_name!r}; expected 'Long Square'.")

    amp_pa = _require_finite_float(raw, "stimulus_absolute_amplitude", low=-500.0, high=2000.0)
    dur_s = _require_finite_float(raw, "stimulus_duration", low=0.5, high=1.5)
    raw_units = _require_nonempty_str(raw, "stimulus_units")
    if raw_units not in {"Amps", "pA"}:
        raise ValueError(f"Unexpected sweep stimulus_units {raw_units!r}.")

    raw_spikes = raw.get("num_spikes")
    if raw_spikes is None:
        num_spikes = 0
    elif isinstance(raw_spikes, bool) or not isinstance(raw_spikes, int) or raw_spikes < 0:
        raise ValueError(f"Invalid sweep num_spikes: {raw_spikes!r}")
    else:
        num_spikes = raw_spikes

    # Guard against unscaled Amperes (e.g. 6e-11 instead of 60 pA) on spiking sweeps.
    if num_spikes > 0 and amp_pa < 1.0:
        raise ValueError(
            f"Specimen {specimen_id} sweep {sweep_number} has num_spikes={num_spikes} "
            f"with amplitude {amp_pa}; expected picoamperes (pA), not Amperes."
        )

    return AllenSweepRecord(
        specimen_id=specimen_id,
        sweep_number=sweep_number,
        stimulus_name=stim_name,
        stimulus_amplitude_pa=amp_pa,
        stimulus_duration_s=dur_s,
        num_spikes=num_spikes,
        raw_stimulus_units=raw_units,
    )


def load_validated_allen_bundle(
    *,
    manifest_path: str | Path,
    bundle_path: str | Path,
    checksum_base_dir: str | Path | None = None,
    verify_checksums: bool = True,
) -> ValidatedAllenBundle:
    """Load and validate an Allen Cell Types mouse VISp JSON subset against its manifest."""
    manifest = validate_manifest(manifest_path)
    bundle_file = Path(bundle_path)
    if verify_checksums:
        base_dir = Path(checksum_base_dir) if checksum_base_dir is not None else Path.cwd()
        _verify_bundle_checksum(manifest, bundle_file, base_dir)

    payload = json.loads(bundle_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Bundle JSON must decode to a JSON object.")
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported bundle schema_version: {payload.get('schema_version')!r}")
    if payload.get("species") != APPROVED_SPECIES:
        raise ValueError(
            f"Bundle species {payload.get('species')!r} does not match {APPROVED_SPECIES!r}."
        )
    modality = payload.get("modality")
    if not isinstance(modality, str) or APPROVED_MODALITY_TOKEN not in modality.lower():
        raise ValueError(f"Bundle modality {modality!r} is missing {APPROVED_MODALITY_TOKEN!r}.")

    units = payload.get("units")
    if not isinstance(units, dict):
        raise ValueError("Bundle 'units' dictionary is required.")
    for unit_key, expected_unit in EXPECTED_ALLEN_UNITS.items():
        if units.get(unit_key) != expected_unit:
            raise ValueError(
                f"Unit mismatch for '{unit_key}': expected {expected_unit!r}, "
                f"got {units.get(unit_key)!r}."
            )

    raw_specimens = payload.get("specimens")
    raw_sweeps = payload.get("sweeps")
    if not isinstance(raw_specimens, list) or not raw_specimens:
        raise ValueError("Bundle 'specimens' must be a non-empty list.")
    if not isinstance(raw_sweeps, list) or not raw_sweeps:
        raise ValueError("Bundle 'sweeps' must be a non-empty list.")

    specimens = tuple(_parse_specimen(item) for item in raw_specimens)
    specimen_map = {rec.specimen_id: rec for rec in specimens}
    if len(specimen_map) != len(specimens):
        raise ValueError("Duplicate specimen_id entries in bundle.")

    grouped: dict[int, list[AllenSweepRecord]] = {sid: [] for sid in specimen_map}
    for raw_sweep in raw_sweeps:
        sweep = _parse_sweep(raw_sweep, set(specimen_map.keys()))
        grouped[sweep.specimen_id].append(sweep)

    sweeps_by_specimen: dict[int, tuple[AllenSweepRecord, ...]] = {}
    for sid, cell in specimen_map.items():
        cell_sweeps = sorted(grouped[sid], key=lambda s: (s.stimulus_amplitude_pa, s.sweep_number))
        if not cell_sweeps:
            raise ValueError(f"Specimen {sid} has zero Long Square sweeps.")
        spiking_amps = [s.stimulus_amplitude_pa for s in cell_sweeps if s.num_spikes > 0]
        if not spiking_amps:
            raise ValueError(f"Specimen {sid} has zero spiking Long Square sweeps.")
        min_spiking_amp = min(spiking_amps)
        if abs(min_spiking_amp - cell.threshold_i_pa) > 25.0:
            raise ValueError(
                f"Specimen {sid} rheobase mismatch: feature={cell.threshold_i_pa} pA vs "
                f"min spiking sweep={min_spiking_amp} pA."
            )
        sweeps_by_specimen[sid] = tuple(cell_sweeps)

    return ValidatedAllenBundle(
        manifest=manifest,
        units={str(k): str(v) for k, v in units.items()},
        specimens=specimens,
        sweeps_by_specimen=sweeps_by_specimen,
    )
