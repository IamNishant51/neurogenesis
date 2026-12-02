"""Offline unit tests for Allen Cell Types mouse VISp manifest and data adapter (T062)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from neurogenesis.data import (
    EXPECTED_ALLEN_UNITS,
    load_validated_allen_bundle,
    validate_manifest,
)
from neurogenesis.experiments.manifest import file_sha256


def _write_verified_pair(
    tmp_path: Path,
    manifest_override: dict[str, object] | None = None,
    bundle_override: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    base_manifest = yaml.safe_load(
        Path("tests/fixtures/allen_visp_synthetic_manifest.yaml").read_text(encoding="utf-8")
    )
    base_bundle = json.loads(
        Path("tests/fixtures/allen_visp_synthetic_bundle.json").read_text(encoding="utf-8")
    )
    if bundle_override is not None:
        base_bundle.update(bundle_override)
    if manifest_override is not None:
        base_manifest.update(manifest_override)

    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(base_bundle, indent=2), encoding="utf-8", newline="\n")

    if manifest_override is None or "checksums" not in manifest_override:
        base_manifest["checksums"] = [
            {"algorithm": "sha256", "value": file_sha256(bundle_path), "path": bundle_path.name}
        ]
    base_manifest["raw_data_location"] = str(bundle_path)

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(base_manifest, sort_keys=False), encoding="utf-8", newline="\n"
    )
    return manifest_path, bundle_path


def test_real_m6_manifest_passes_schema_validation() -> None:
    manifest = validate_manifest(Path("data/manifests/allen-cell-types-mouse-visp.yaml"))
    assert manifest["species"] == "Mus musculus"
    assert manifest["redistribution_allowed"] is False


def test_adapter_loads_verified_synthetic_fixture(tmp_path: Path) -> None:
    manifest_path, bundle_path = _write_verified_pair(tmp_path)
    bundle = load_validated_allen_bundle(
        manifest_path=manifest_path,
        bundle_path=bundle_path,
        checksum_base_dir=tmp_path,
        verify_checksums=True,
    )
    assert len(bundle.specimens) == 2
    assert bundle.specimens[0].dendrite_type == "spiny"
    assert bundle.specimens[1].dendrite_type == "aspiny"
    assert bundle.sweeps_by_specimen[900001][0].num_spikes == 0
    assert bundle.sweeps_by_specimen[900001][1].stimulus_amplitude_pa == 80.0


def test_adapter_rejects_human_species_and_bad_modality(tmp_path: Path) -> None:
    manifest_human, bundle_path = _write_verified_pair(
        tmp_path, manifest_override={"species": "Homo sapiens"}
    )
    with pytest.raises(ValueError, match="species"):
        load_validated_allen_bundle(
            manifest_path=manifest_human,
            bundle_path=bundle_path,
            checksum_base_dir=tmp_path,
        )

    bundle_bad = json.loads(
        Path("tests/fixtures/allen_visp_synthetic_bundle.json").read_text(encoding="utf-8")
    )
    bundle_bad["specimens"][0]["species"] = "Homo sapiens"
    manifest_path, bundle_file = _write_verified_pair(
        tmp_path, bundle_override={"specimens": bundle_bad["specimens"]}
    )
    with pytest.raises(ValueError, match="unapproved species"):
        load_validated_allen_bundle(
            manifest_path=manifest_path,
            bundle_path=bundle_file,
            checksum_base_dir=tmp_path,
        )

    manifest_mod, bundle_file = _write_verified_pair(
        tmp_path, manifest_override={"modality": "fMRI/BOLD"}
    )
    with pytest.raises(ValueError, match="modality"):
        load_validated_allen_bundle(
            manifest_path=manifest_mod,
            bundle_path=bundle_file,
            checksum_base_dir=tmp_path,
        )


def test_adapter_rejects_unit_mismatch_and_ampere_unscaled_sweeps(tmp_path: Path) -> None:
    bad_units = copy.deepcopy(EXPECTED_ALLEN_UNITS)
    bad_units["latency"] = "ms"
    manifest_path, bundle_path = _write_verified_pair(
        tmp_path, bundle_override={"units": bad_units}
    )
    with pytest.raises(ValueError, match="Unit mismatch"):
        load_validated_allen_bundle(
            manifest_path=manifest_path,
            bundle_path=bundle_path,
            checksum_base_dir=tmp_path,
        )

    bundle_orig = json.loads(
        Path("tests/fixtures/allen_visp_synthetic_bundle.json").read_text(encoding="utf-8")
    )
    bundle_orig["sweeps"][1]["stimulus_absolute_amplitude"] = 8e-11
    manifest_path, bundle_path = _write_verified_pair(
        tmp_path, bundle_override={"sweeps": bundle_orig["sweeps"]}
    )
    with pytest.raises(ValueError, match="picoamperes"):
        load_validated_allen_bundle(
            manifest_path=manifest_path,
            bundle_path=bundle_path,
            checksum_base_dir=tmp_path,
        )


def test_adapter_rejects_checksum_mismatch_and_extra_manifest_fields(tmp_path: Path) -> None:
    manifest_bad_hash, bundle_path = _write_verified_pair(
        tmp_path,
        manifest_override={
            "checksums": [{"algorithm": "sha256", "value": "0" * 64, "path": "bundle.json"}]
        },
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_validated_allen_bundle(
            manifest_path=manifest_bad_hash,
            bundle_path=bundle_path,
            checksum_base_dir=tmp_path,
            verify_checksums=True,
        )

    manifest_extra, bundle_path = _write_verified_pair(
        tmp_path, manifest_override={"unexpected_key": "disallowed"}
    )
    with pytest.raises(ValueError, match="disallowed fields"):
        validate_manifest(manifest_extra)
