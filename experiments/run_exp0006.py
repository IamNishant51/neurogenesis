"""Preregistered EXP-0006: Allen Cell Types mouse VISp single-neuron LIF calibration pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from neurogenesis.data import (
    EXPECTED_ALLEN_UNITS,
    AllenCellRecord,
    AllenSweepRecord,
    ValidatedAllenBundle,
    load_validated_allen_bundle,
)
from neurogenesis.experiments.manifest import build_run_manifest, file_sha256
from neurogenesis.experiments.seeds import set_global_seeds
from neurogenesis.learners.lif import LIFCell, LIFConfig

ALLEN_RMA_URL = "https://api.brain-map.org/api/v2/data/query.json"
DEFAULT_MANIFEST_PATH = Path("data/manifests/allen-cell-types-mouse-visp.yaml")
DEFAULT_RAW_BUNDLE_PATH = Path(
    "data/raw/allen_cell_types/mus_musculus_visp/allen_visp_long_square_subset.json"
)
DEFAULT_OUTPUT_DIR = Path("artifacts/EXP-0006")


def _query_rma_json(criteria: str) -> list[dict[str, Any]]:
    encoded = urllib.parse.quote(criteria, safe=":,[]$'")
    url = f"{ALLEN_RMA_URL}?criteria={encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "NeuroGenesis-M6-Pilot/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    if not payload.get("success", False):
        raise RuntimeError(f"Allen RMA query failed: {payload}")
    rows = payload.get("msg")
    if not isinstance(rows, list):
        raise RuntimeError(f"Unexpected RMA payload format: {type(rows)!r}")
    return rows


def _specimen_eligible_summary(row: dict[str, Any]) -> bool:
    required_floats = (
        "ef__vrest",
        "ef__ri",
        "ef__tau",
        "ef__threshold_i_long_square",
        "ef__fast_trough_v_long_square",
        "ef__f_i_curve_slope",
        "ef__adaptation",
    )
    for key in required_floats:
        val = row.get(key)
        if not isinstance(val, int | float) or not math.isfinite(float(val)):
            return False
    vrest = float(row["ef__vrest"])
    ri = float(row["ef__ri"])
    tau = float(row["ef__tau"])
    thresh_i = float(row["ef__threshold_i_long_square"])
    return (
        -110.0 <= vrest <= -30.0 and 1.0 <= ri <= 5000.0 and 0.5 <= tau <= 500.0 and thresh_i >= 1.0
    )


def _ephys_feature_eligible(feat: dict[str, Any]) -> bool:
    required_floats = (
        "vrest",
        "ri",
        "tau",
        "threshold_i_long_square",
        "threshold_v_long_square",
        "fast_trough_v_long_square",
        "f_i_curve_slope",
        "adaptation",
        "latency",
    )
    for key in required_floats:
        val = feat.get(key)
        if not isinstance(val, int | float) or not math.isfinite(float(val)):
            return False
    vrest = float(feat["vrest"])
    thresh_v = float(feat["threshold_v_long_square"])
    trough_v = float(feat["fast_trough_v_long_square"])
    return thresh_v > vrest and trough_v < thresh_v


def acquire_allen_visp_subset(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    bundle_path: Path = DEFAULT_RAW_BUNDLE_PATH,
    per_dendrite_limit: int = 6,
) -> ValidatedAllenBundle:
    """Acquire deterministic Mus musculus VISp subset outside Git and verify manifest."""
    criteria = (
        "model::ApiCellTypesSpecimenDetail,"
        "rma::criteria,[donor__species$eq'Mus musculus']"
        "[structure_parent__acronym$eq'VISp'],"
        "rma::options[num_rows$eqall][order$eq'specimen__id asc']"
    )
    rows = _query_rma_json(criteria)

    selected_rows: dict[str, list[dict[str, Any]]] = {"spiny": [], "aspiny": []}
    for row in rows:
        dtype = row.get("tag__dendrite_type")
        if dtype not in selected_rows or len(selected_rows[dtype]) >= per_dendrite_limit:
            continue
        if _specimen_eligible_summary(row):
            sid = int(row["specimen__id"])
            feat_rows = _query_rma_json(f"model::EphysFeature,rma::criteria,[specimen_id$eq{sid}]")
            if not feat_rows or not _ephys_feature_eligible(feat_rows[0]):
                continue
            sweep_rows = _query_rma_json(
                f"model::EphysSweep,rma::criteria,[specimen_id$eq{sid}]"
                "[stimulus_name$eq'Long Square'],"
                "rma::options[num_rows$eqall][order$eq'sweep_number asc']"
            )
            valid_sweeps = [
                sw
                for sw in sweep_rows
                if isinstance(sw.get("stimulus_duration"), int | float)
                and 0.5 <= float(sw["stimulus_duration"]) <= 1.5
                and isinstance(sw.get("stimulus_absolute_amplitude"), int | float)
            ]
            spiking_sweeps = [
                sw
                for sw in valid_sweeps
                if isinstance(sw.get("num_spikes"), int) and sw["num_spikes"] > 0
            ]
            if len(spiking_sweeps) < 2:
                continue
            row["_ephys_feature"] = feat_rows[0]
            row["_long_square_sweeps"] = valid_sweeps
            selected_rows[dtype].append(row)
        if all(len(v) >= per_dendrite_limit for v in selected_rows.values()):
            break

    if any(len(v) < per_dendrite_limit for v in selected_rows.values()):
        counts = {k: len(v) for k, v in selected_rows.items()}
        raise RuntimeError(f"Insufficient eligible specimens found from {len(rows)} rows: {counts}")

    ordered = sorted(
        selected_rows["spiny"] + selected_rows["aspiny"],
        key=lambda item: int(item["specimen__id"]),
    )

    specimens_json: list[dict[str, Any]] = []
    sweeps_json: list[dict[str, Any]] = []
    for item in ordered:
        feat = item["_ephys_feature"]
        specimens_json.append(
            {
                "specimen_id": int(item["specimen__id"]),
                "specimen_name": str(item["specimen__name"]),
                "species": str(item["donor__species"]),
                "brain_region": str(item["structure__acronym"]),
                "dendrite_type": str(item["tag__dendrite_type"]),
                "vrest": float(feat["vrest"]),
                "ri": float(feat["ri"]),
                "tau": float(feat["tau"]),
                "threshold_i_long_square": float(feat["threshold_i_long_square"]),
                "threshold_v_long_square": float(feat["threshold_v_long_square"]),
                "fast_trough_v_long_square": float(feat["fast_trough_v_long_square"]),
                "f_i_curve_slope": float(feat["f_i_curve_slope"]),
                "adaptation": float(feat["adaptation"]),
                "latency": float(feat["latency"]),
                "avg_isi": float(feat["avg_isi"]) if feat.get("avg_isi") is not None else None,
            }
        )
        for sw in item["_long_square_sweeps"]:
            sweeps_json.append(
                {
                    "specimen_id": int(item["specimen__id"]),
                    "sweep_number": int(sw["sweep_number"]),
                    "stimulus_name": str(sw["stimulus_name"]),
                    "stimulus_absolute_amplitude": float(sw["stimulus_absolute_amplitude"]),
                    "stimulus_duration": float(sw["stimulus_duration"]),
                    "stimulus_units": str(sw["stimulus_units"]),
                    "num_spikes": sw["num_spikes"],
                }
            )

    bundle_payload = {
        "schema_version": 1,
        "source": "Allen Cell Types Database (RMA API v2)",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "species": "Mus musculus",
        "modality": "whole-cell current-clamp patch-clamp electrophysiology",
        "units": dict(EXPECTED_ALLEN_UNITS),
        "specimens": specimens_json,
        "sweeps": sweeps_json,
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text(json.dumps(bundle_payload, indent=2), encoding="utf-8", newline="\n")

    digest = file_sha256(bundle_path)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["retrieved_at_utc"] = bundle_payload["retrieved_at_utc"]
    manifest["raw_data_location"] = bundle_path.as_posix()
    manifest["checksums"] = [
        {"algorithm": "sha256", "value": digest, "path": bundle_path.as_posix()}
    ]
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n"
    )

    return load_validated_allen_bundle(
        manifest_path=manifest_path,
        bundle_path=bundle_path,
        verify_checksums=True,
    )


def calibrated_lif_config(cell: AllenCellRecord) -> LIFConfig:
    """Map biological subthreshold/threshold observables onto NeuroGenesis LIFConfig."""
    dt_ms = min(1.0, 0.5 * cell.tau_ms)
    return LIFConfig(
        tau_m_ms=cell.tau_ms,
        v_rest_mv=cell.vrest_mv,
        v_th_mv=cell.threshold_v_mv,
        v_reset_mv=cell.fast_trough_v_mv,
        r_m_mohm=cell.ri_mohm,
        dt_ms=dt_ms,
        refractory_ms=2.0,
    )


def simulate_lif_sweeps_batch(
    cfg: LIFConfig,
    sweeps: tuple[AllenSweepRecord, ...],
    *,
    noise_sigma_na: float = 0.0,
    generator: torch.Generator | None = None,
) -> list[tuple[int, float, float | None, float | None]]:
    """Run deterministic Forward Euler LIFCell rollouts for all sweeps in one batch."""
    n_batch = len(sweeps)
    step_counts = [max(1, round(sw.stimulus_duration_s * 1000.0 / cfg.dt_ms)) for sw in sweeps]
    max_steps = max(step_counts)
    cell = LIFCell(size=1, config=cfg)
    cell.reset_state(batch_size=n_batch)
    base_na = torch.tensor(
        [[sw.stimulus_amplitude_pa / 1000.0] for sw in sweeps], dtype=torch.float32
    )

    noise: Tensor | None = None
    if noise_sigma_na > 0.0:
        noise = (
            torch.randn((max_steps, n_batch, 1), generator=generator, dtype=torch.float32)
            * noise_sigma_na
        )

    spike_steps: list[list[int]] = [[] for _ in range(n_batch)]
    with torch.no_grad():
        for step_idx in range(max_steps):
            inp = base_na if noise is None else base_na + noise[step_idx]
            spk, _ = cell(inp)
            fired = (spk[:, 0] > 0.0).tolist()
            for idx, did_fire in enumerate(fired):
                if did_fire and step_idx < step_counts[idx]:
                    spike_steps[idx].append(step_idx)

    results: list[tuple[int, float, float | None, float | None]] = []
    for sw, s_steps in zip(sweeps, spike_steps, strict=True):
        spike_count = len(s_steps)
        rate_hz = spike_count / sw.stimulus_duration_s
        latency_ms = ((s_steps[0] + 1) * cfg.dt_ms) if s_steps else None
        adaptation: float | None = None
        if spike_count >= 3:
            isis = np.diff(np.array(s_steps, dtype=np.float64)) * cfg.dt_ms
            denom = isis[1:] + isis[:-1]
            safe_denom = np.where(denom > 0.0, denom, 1.0)
            diffs = np.where(denom > 0.0, (isis[1:] - isis[:-1]) / safe_denom, 0.0)
            adaptation = float(np.mean(diffs))
        elif spike_count >= 1:
            adaptation = 0.0
        results.append((spike_count, rate_hz, latency_ms, adaptation))
    return results


def estimate_lif_rheobase_pa(cfg: LIFConfig) -> float:
    """Find minimum 5 pA step eliciting >=1 spike over 1.0 s (capped at 2000 pA)."""
    amps = list(range(5, 2005, 5))
    steps = max(1, round(1000.0 / cfg.dt_ms))
    cell = LIFCell(size=1, config=cfg)
    cell.reset_state(batch_size=len(amps))
    inp_na = torch.tensor([[amp / 1000.0] for amp in amps], dtype=torch.float32)
    spiked = torch.zeros(len(amps), dtype=torch.bool)
    with torch.no_grad():
        for _ in range(steps):
            spk, _ = cell(inp_na)
            spiked |= spk[:, 0] > 0.0
            if bool(spiked.all().item()):
                break
    indices = torch.nonzero(spiked, as_tuple=False)
    if indices.numel() == 0:
        return 2000.0
    return float(amps[int(indices[0, 0].item())])


def _hero_sweep(cell: AllenCellRecord, sweeps: tuple[AllenSweepRecord, ...]) -> AllenSweepRecord:
    target = cell.threshold_i_pa + 40.0
    spiking = [s for s in sweeps if s.num_spikes > 0]
    return min(spiking, key=lambda s: abs(s.stimulus_amplitude_pa - target))


def _evaluate_condition_on_cell(
    cell: AllenCellRecord,
    sweeps: tuple[AllenSweepRecord, ...],
    cfg: LIFConfig,
    *,
    noise_sigma_na: float = 0.0,
    seed: int | None = None,
    precomputed_rheobase_pa: float | None = None,
) -> dict[str, Any]:
    gen: torch.Generator | None = None
    if noise_sigma_na > 0.0 and seed is not None:
        set_global_seeds(seed, "train")
        gen = torch.Generator().manual_seed(seed)

    if noise_sigma_na > 0.0:
        sim_rheobase = float("nan")
    elif precomputed_rheobase_pa is not None:
        sim_rheobase = precomputed_rheobase_pa
    else:
        sim_rheobase = estimate_lif_rheobase_pa(cfg)

    sim_amps_pos: list[float] = []
    sim_rates_pos: list[float] = []
    sweep_abs_errs: list[float] = []
    adapt_vals: list[float] = []

    hero = _hero_sweep(cell, sweeps)
    hero_latency_err_ms = float("nan")

    batch_out = simulate_lif_sweeps_batch(cfg, sweeps, noise_sigma_na=noise_sigma_na, generator=gen)
    for sw, (_, sim_rate, sim_lat_ms, sim_adapt) in zip(sweeps, batch_out, strict=True):
        obs_rate = sw.num_spikes / sw.stimulus_duration_s
        sweep_abs_errs.append(abs(sim_rate - obs_rate))
        if sim_rate > 0.0 and sw.stimulus_amplitude_pa > 0.0:
            sim_amps_pos.append(sw.stimulus_amplitude_pa)
            sim_rates_pos.append(sim_rate)
        if sim_adapt is not None and sw.sweep_number == hero.sweep_number:
            adapt_vals.append(sim_adapt)
        if sw.sweep_number == hero.sweep_number and sim_lat_ms is not None:
            hero_latency_err_ms = abs(sim_lat_ms - cell.latency_s * 1000.0)

    if len(sim_amps_pos) >= 2:
        sim_slope = float(np.polyfit(np.array(sim_amps_pos), np.array(sim_rates_pos), 1)[0])
    else:
        sim_slope = 0.0

    sim_adapt_mean = mean(adapt_vals) if adapt_vals else 0.0
    return {
        "specimen_id": cell.specimen_id,
        "dendrite_type": cell.dendrite_type,
        "obs_rheobase_pa": cell.threshold_i_pa,
        "sim_rheobase_pa": sim_rheobase if not math.isnan(sim_rheobase) else None,
        "rheobase_abs_err_pa": (
            abs(sim_rheobase - cell.threshold_i_pa) if not math.isnan(sim_rheobase) else None
        ),
        "sweep_rate_mae_hz": mean(sweep_abs_errs),
        "obs_fi_slope_hz_per_pa": cell.f_i_curve_slope_hz_per_pa,
        "sim_fi_slope_hz_per_pa": sim_slope,
        "fi_slope_abs_err_hz_per_pa": abs(sim_slope - cell.f_i_curve_slope_hz_per_pa),
        "obs_adaptation": cell.adaptation,
        "sim_adaptation": sim_adapt_mean,
        "adaptation_abs_err": abs(sim_adapt_mean - cell.adaptation),
        "obs_hero_latency_ms": cell.latency_s * 1000.0,
        "hero_latency_abs_err_ms": (
            hero_latency_err_ms if not math.isnan(hero_latency_err_ms) else None
        ),
    }


def evaluate_lif_against_bundle(
    bundle: ValidatedAllenBundle,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seeds: tuple[int, ...] = (101, 102, 103, 104, 105),
) -> dict[str, Any]:
    """Run EXP-0006 conditions on a validated bundle and write deterministic artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    default_cfg = LIFConfig()
    default_rheobase_pa = estimate_lif_rheobase_pa(default_cfg)

    per_cell_rows: list[dict[str, Any]] = []
    for cell in bundle.specimens:
        sweeps = bundle.sweeps_by_specimen[cell.specimen_id]
        row_def = _evaluate_condition_on_cell(
            cell, sweeps, default_cfg, precomputed_rheobase_pa=default_rheobase_pa
        )
        row_def["condition"] = "lif_default_uncalibrated"
        per_cell_rows.append(row_def)

        cal_cfg = calibrated_lif_config(cell)
        row_cal = _evaluate_condition_on_cell(cell, sweeps, cal_cfg)
        row_cal["condition"] = "lif_cell_calibrated"
        per_cell_rows.append(row_cal)

        noisy_subrows = [
            _evaluate_condition_on_cell(cell, sweeps, cal_cfg, noise_sigma_na=0.01, seed=s)
            for s in seeds
        ]
        lat_errs = [
            r["hero_latency_abs_err_ms"]
            for r in noisy_subrows
            if r["hero_latency_abs_err_ms"] is not None
        ]
        per_cell_rows.append(
            {
                "condition": "lif_cell_noisy_deterministic",
                "specimen_id": cell.specimen_id,
                "dendrite_type": cell.dendrite_type,
                "obs_rheobase_pa": cell.threshold_i_pa,
                "sim_rheobase_pa": None,
                "rheobase_abs_err_pa": None,
                "sweep_rate_mae_hz": mean(r["sweep_rate_mae_hz"] for r in noisy_subrows),
                "obs_fi_slope_hz_per_pa": cell.f_i_curve_slope_hz_per_pa,
                "sim_fi_slope_hz_per_pa": mean(r["sim_fi_slope_hz_per_pa"] for r in noisy_subrows),
                "fi_slope_abs_err_hz_per_pa": mean(
                    r["fi_slope_abs_err_hz_per_pa"] for r in noisy_subrows
                ),
                "obs_adaptation": cell.adaptation,
                "sim_adaptation": mean(r["sim_adaptation"] for r in noisy_subrows),
                "adaptation_abs_err": mean(r["adaptation_abs_err"] for r in noisy_subrows),
                "obs_hero_latency_ms": cell.latency_s * 1000.0,
                "hero_latency_abs_err_ms": mean(lat_errs) if lat_errs else None,
            }
        )

    csv_path = output_dir / "per_cell_metrics.csv"
    fieldnames = [
        "condition",
        "specimen_id",
        "dendrite_type",
        "obs_rheobase_pa",
        "sim_rheobase_pa",
        "rheobase_abs_err_pa",
        "sweep_rate_mae_hz",
        "obs_fi_slope_hz_per_pa",
        "sim_fi_slope_hz_per_pa",
        "fi_slope_abs_err_hz_per_pa",
        "obs_adaptation",
        "sim_adaptation",
        "adaptation_abs_err",
        "obs_hero_latency_ms",
        "hero_latency_abs_err_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_cell_rows)

    summary_conditions: dict[str, Any] = {}
    for cond in ("lif_default_uncalibrated", "lif_cell_calibrated", "lif_cell_noisy_deterministic"):
        subset = [r for r in per_cell_rows if r["condition"] == cond]
        rh_errs = [
            float(r["rheobase_abs_err_pa"]) for r in subset if r["rheobase_abs_err_pa"] is not None
        ]
        lat_errs = [
            float(r["hero_latency_abs_err_ms"])
            for r in subset
            if r["hero_latency_abs_err_ms"] is not None
        ]
        by_dtype: dict[str, dict[str, float]] = {}
        for dtype in sorted({str(r["dendrite_type"]) for r in subset}):
            sub_d = [r for r in subset if r["dendrite_type"] == dtype]
            by_dtype[dtype] = {
                "count": float(len(sub_d)),
                "sweep_rate_mae_hz": mean(float(r["sweep_rate_mae_hz"]) for r in sub_d),
                "fi_slope_mae_hz_per_pa": mean(
                    float(r["fi_slope_abs_err_hz_per_pa"]) for r in sub_d
                ),
                "adaptation_mae": mean(float(r["adaptation_abs_err"]) for r in sub_d),
            }
        summary_conditions[cond] = {
            "n_cells": len(subset),
            "rheobase_mae_pa": mean(rh_errs) if rh_errs else None,
            "rheobase_rmse_pa": math.sqrt(mean(e * e for e in rh_errs)) if rh_errs else None,
            "sweep_firing_rate_mae_hz": mean(float(r["sweep_rate_mae_hz"]) for r in subset),
            "fi_slope_mae_hz_per_pa": mean(float(r["fi_slope_abs_err_hz_per_pa"]) for r in subset),
            "adaptation_index_mae": mean(float(r["adaptation_abs_err"]) for r in subset),
            "hero_latency_mae_ms": mean(lat_errs) if lat_errs else None,
            "by_dendrite_type": by_dtype,
        }

    manifest = build_run_manifest(
        run_id="exp0006-lif-pilot",
        experiment_id="EXP-0006",
        split="val",
        config_hash=file_sha256(Path("experiments/cards/EXP-0006-m6-mouse-lif-calibration.yaml")),
        seeds={"pilot_seeds": seeds[0], "num_seeds": len(seeds)},
    )
    manifest.status = "completed"
    manifest.save_yaml(output_dir / "run_manifest.yaml")

    summary = {
        "experiment_id": "EXP-0006",
        "accession": bundle.manifest["accession_or_persistent_id"],
        "species": bundle.manifest["species"],
        "n_specimens": len(bundle.specimens),
        "specimen_ids": [c.specimen_id for c in bundle.specimens],
        "seeds": list(seeds),
        "conditions": summary_conditions,
        "per_cell_rows": per_cell_rows,
    }
    summary_path = output_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run preregistered EXP-0006 Allen VISp LIF pilot.")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_RAW_BUNDLE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.skip_download and args.bundle.exists():
        bundle = load_validated_allen_bundle(
            manifest_path=args.manifest,
            bundle_path=args.bundle,
            verify_checksums=True,
        )
    else:
        bundle = acquire_allen_visp_subset(manifest_path=args.manifest, bundle_path=args.bundle)

    run_a = evaluate_lif_against_bundle(bundle, output_dir=args.output_dir / "run-a")
    run_b = evaluate_lif_against_bundle(bundle, output_dir=args.output_dir / "run-b")
    identical = (
        run_a["conditions"] == run_b["conditions"]
        and run_a["per_cell_rows"] == run_b["per_cell_rows"]
    )

    out = {"identical_repeatability": identical, **run_a}
    summary_file = args.output_dir / "comparison_summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {"identical_repeatability": identical, "conditions": out["conditions"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
