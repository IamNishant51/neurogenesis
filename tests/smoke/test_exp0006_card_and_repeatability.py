"""Offline smoke tests for EXP-0006 card and deterministic LIF calibration runner."""

from __future__ import annotations

from pathlib import Path

import yaml

from experiments.run_exp0006 import evaluate_lif_against_bundle
from neurogenesis.data import load_validated_allen_bundle
from neurogenesis.experiments.manifest import file_sha256


def test_exp0006_card_schema_and_sources_exist() -> None:
    card = yaml.safe_load(
        Path("experiments/cards/EXP-0006-m6-mouse-lif-calibration.yaml").read_text(encoding="utf-8")
    )
    assert card["id"] == "EXP-0006"
    assert card["status"] == "complete"
    assert card["owner_approval"] == "approved-for-m6-pilot"
    assert card["seeds"] == [101, 102, 103, 104, 105]

    sources_doc = yaml.safe_load(Path("research/SOURCES.yaml").read_text(encoding="utf-8"))
    source_ids = {item["id"] for item in sources_doc["sources"]}
    for sid in card["source_ids"]:
        assert sid in source_ids


def test_exp0006_offline_synthetic_repeatability(tmp_path: Path) -> None:
    manifest = yaml.safe_load(
        Path("tests/fixtures/allen_visp_synthetic_manifest.yaml").read_text(encoding="utf-8")
    )
    bundle_src = Path("tests/fixtures/allen_visp_synthetic_bundle.json")
    bundle_copy = tmp_path / "bundle.json"
    bundle_copy.write_text(bundle_src.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    manifest["checksums"] = [
        {"algorithm": "sha256", "value": file_sha256(bundle_copy), "path": bundle_copy.name}
    ]
    manifest["raw_data_location"] = str(bundle_copy)
    manifest_copy = tmp_path / "manifest.yaml"
    manifest_copy.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n"
    )

    bundle = load_validated_allen_bundle(
        manifest_path=manifest_copy,
        bundle_path=bundle_copy,
        checksum_base_dir=tmp_path,
        verify_checksums=True,
    )

    run_a = evaluate_lif_against_bundle(bundle, output_dir=tmp_path / "run-a", seeds=(101, 102))
    run_b = evaluate_lif_against_bundle(bundle, output_dir=tmp_path / "run-b", seeds=(101, 102))

    assert run_a["conditions"] == run_b["conditions"]
    assert run_a["per_cell_rows"] == run_b["per_cell_rows"]
    assert (tmp_path / "run-a" / "per_cell_metrics.csv").read_text(encoding="utf-8") == (
        tmp_path / "run-b" / "per_cell_metrics.csv"
    ).read_text(encoding="utf-8")
