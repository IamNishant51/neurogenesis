"""Integration tests for firing-rate, silence, and weight-norm stability checks (T023)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from neurogenesis.config import ExperimentConfig, LearnerConfig, PlasticityConfig, SNNConfig
from neurogenesis.experiments import SNNDiagnosticsRecorder, StabilityThresholds, run_experiment
from neurogenesis.learners import SNNQLearner


def test_stability_checks_detect_silence_firing_bounds_and_weight_runaway(tmp_path: Path) -> None:
    silent_run = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-STAB-SILENT",
            seed=11,
            episodes=2,
            output_dir=str(tmp_path),
            learner=LearnerConfig(
                kind="snn_fixed",
                snn=SNNConfig(hidden_size=8, num_steps=4, v_th_mv=500.0),
            ),
        ),
        run_id="silent",
    )
    silent_diag = json.loads(
        (silent_run.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
    )
    assert silent_diag["stability"]["all_units_silent"] is True
    assert silent_diag["stability"]["firing_rate_within_bounds"] is False
    assert silent_diag["stability"]["is_stable"] is False

    # Nominal R-STDP run stays within firing-rate and bounded weight checks.
    nominal_run = run_experiment(
        ExperimentConfig(
            experiment_id="EXP-STAB-NOMINAL",
            seed=11,
            episodes=6,
            output_dir=str(tmp_path),
            learner=LearnerConfig(
                kind="snn_rstdp",
                learning_rate=0.01,
                snn=SNNConfig(hidden_size=16, num_steps=8, dt_ms=1.0),
                plasticity=PlasticityConfig(rule="rstdp", enabled=True),
            ),
        ),
        run_id="nominal",
    )
    nominal_diag = json.loads(
        (nominal_run.artifact_dir / "neural_diagnostics.json").read_text(encoding="utf-8")
    )
    assert nominal_diag["stability"]["weights_bounded"] is True
    assert nominal_diag["stability"]["weight_norm_runaway"] is False
    assert nominal_diag["stability"]["firing_rate_within_bounds"] is True
    assert nominal_diag["stability"]["is_stable"] is True

    # Direct recorder test for runaway weight norm detection.
    learner = SNNQLearner(
        observation_dim=6,
        action_count=4,
        snn_config=SNNConfig(hidden_size=8, num_steps=4, dt_ms=1.0),
        trainable=False,
        seed=19,
    )
    recorder = SNNDiagnosticsRecorder(
        learner,
        thresholds=StabilityThresholds(
            max_total_weight_l2_norm=10.0,
            max_weight_norm_growth_ratio=2.0,
        ),
    )
    obs = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    learner.act(obs)
    recorder.record_step()
    with torch.no_grad():
        learner.network.fc_in.weight.mul_(25.0)
    recorder.finish_episode(0)
    runaway_dir = tmp_path / "runaway"
    runaway_dir.mkdir(parents=True, exist_ok=True)
    recorder.write_artifacts(
        runaway_dir,
        experiment_id="EXP-STAB-RUNAWAY",
        run_id="runaway",
        seed=19,
        split="train",
        learner_kind="snn_fixed",
    )
    runaway_diag = json.loads((runaway_dir / "neural_diagnostics.json").read_text(encoding="utf-8"))
    assert runaway_diag["stability"]["weight_norm_runaway"] is True
    assert runaway_diag["stability"]["is_stable"] is False
