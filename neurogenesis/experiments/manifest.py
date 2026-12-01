"""Run manifest schema, provenance helpers, and structured JSONL logger."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

RunStatus = Literal["running", "completed", "failed"]


@dataclass
class RunManifest:
    """Immutable provenance record for an experiment run."""

    schema_version: int
    run_id: str
    experiment_id: str
    split: str
    created_at_utc: str
    git_commit: str
    git_dirty: bool
    config_hash: str
    uv_lock_hash: str
    seeds: dict[str, int]
    runtime: dict[str, str]
    status: RunStatus = "running"

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to a plain dictionary."""
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        """Write manifest to YAML with deterministic UTF-8 LF formatting."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        target.write_text(text, encoding="utf-8", newline="\n")


def _run_git(repo_root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file, or 'missing' if absent."""
    if not path.is_file():
        return "missing"
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_run_manifest(
    *,
    run_id: str,
    experiment_id: str,
    split: str,
    config_hash: str,
    seeds: dict[str, int],
    repo_root: Path | None = None,
    created_at_utc: str | None = None,
) -> RunManifest:
    """Collect git, lockfile, and runtime provenance into a RunManifest."""
    root = repo_root or Path.cwd()
    git_commit = _run_git(root, "rev-parse", "HEAD") or "unknown"
    git_status = _run_git(root, "status", "--porcelain")
    git_dirty = True if git_status is None else bool(git_status)
    timestamp = created_at_utc or datetime.now(UTC).isoformat()

    return RunManifest(
        schema_version=1,
        run_id=run_id,
        experiment_id=experiment_id,
        split=split,
        created_at_utc=timestamp,
        git_commit=git_commit,
        git_dirty=git_dirty,
        config_hash=config_hash,
        uv_lock_hash=file_sha256(root / "uv.lock"),
        seeds=dict(seeds),
        runtime={
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        status="running",
    )


class StructuredLogger:
    """Append-only structured JSONL event logger."""

    def __init__(self, log_path: str | Path) -> None:
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", newline="\n")

    def log(self, event: str, level: str = "INFO", **fields: Any) -> None:
        """Write one structured JSON record."""
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level": level,
            "event": event,
            **fields,
        }
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        """Close underlying file handle."""
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> StructuredLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
