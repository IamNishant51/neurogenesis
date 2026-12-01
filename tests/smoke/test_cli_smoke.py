"""End-to-end offline CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurogenesis.cli.main import main


def test_cli_smoke_is_repeatable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_a = main(
        [
            "--config",
            "configs/experiments/smoke.yaml",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-a",
        ]
    )
    out_a = json.loads(capsys.readouterr().out)
    exit_b = main(
        [
            "--config",
            "configs/experiments/smoke.yaml",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-b",
        ]
    )
    out_b = json.loads(capsys.readouterr().out)

    assert exit_a == 0
    assert exit_b == 0
    assert out_a["transition_digest"] == out_b["transition_digest"]
    assert out_a["mean_return"] == out_b["mean_return"]
    assert out_a["completion_rate"] == out_b["completion_rate"]
