# EXP-0006 — Allen Cell Types Mouse VISp Single-Neuron LIF Calibration Pilot (`M6`)

## 1. Research Question & Hypothesis (Preregistered)

- **Question (`EXP-0006`):** How closely does `neurogenesis.learners.lif.LIFCell` (`dt_ms = 1.0`, `refractory_ms = 2.0`), parameterized per cell from recorded subthreshold and threshold measurements (`vrest`, `ri`, `tau`, `threshold_v_long_square`, `fast_trough_v_long_square`), match observed single-neuron firing responses (`threshold_i_long_square` rheobase, `f_i_curve_slope`, per-sweep firing rate, hero first-spike latency, and ISI `adaptation` index) in *Mus musculus* primary visual cortex (`VISp`) under 1.0 s `Long Square` current injections, compared against the uncalibrated default `LIFConfig()`?
- **Preregistered Hypothesis:** Per-cell physical parameterization of `LIFConfig` will substantially reduce rheobase and $f\text{--}I$ error compared to `LIFConfig()` (`r_m_mohm = 10.0`), while a memoryless non-adapting LIF will systematically miss spike-frequency adaptation, high-current rate saturation, and delayed first-spike onset latencies.

## 2. Dataset Provenance & Governance

- **Resource:** Allen Cell Types Database (`https://celltypes.brain-map.org/`), RMA API v2 (`ApiCellTypesSpecimenDetail`, `EphysFeature`, `EphysSweep`)
- **Primary citation:** Gouwens et al. (2019), *Classification of electrophysiological and morphological types in mouse visual cortex*, Nature Neuroscience 22, 1182–1195 (`https://doi.org/10.1038/s41593-019-0417-0`); dataset cited per Allen Institute Citation Policy (`https://alleninstitute.org/legal/citation-policy`)
- **Terms & governance:** Non-commercial research/educational use only (`https://alleninstitute.org/legal/terms-of-use`); `redistribution_allowed: false`; raw external subset stored outside Git under `data/raw/allen_cell_types/mus_musculus_visp/allen_visp_long_square_subset.json` (`SHA-256: 568c2ffadd87939c0d5e52b94d92e07086ad0dd248d215782bd27bbf61be724b`, retrieved `2026-12-02T06:57:02.148195+00:00`, manifest [`allen-cell-types-mouse-visp.yaml`](../../data/manifests/allen-cell-types-mouse-visp.yaml))
- **Subset (`n = 12` `Mus musculus` `VISp` cells, ascending `specimen_id`):**
  - 6 `spiny`: `313860745`, `313861828`, `313861934`, `313862022`, `314529406`, `314617802`
  - 6 `aspiny`: `313861539`, `313861608`, `313862134`, `313862274`, `313862306`, `318331264`
- **Human cells excluded:** Zero `Homo sapiens` records downloaded or evaluated.
- **No learner/benchmark contamination:** External electrophysiology data was used solely for open-loop `LIFCell` physical calibration analysis and never used to tune any `GridWorld` or continual-learning task hyperparameter.

## 3. Experimental Conditions & Budgets

1. **`lif_default_uncalibrated` (control):** Default `LIFConfig()` (`tau_m_ms=20.0`, `v_rest_mv=-70.0`, `v_th_mv=-55.0`, `v_reset_mv=-75.0`, `r_m_mohm=10.0`, `dt_ms=1.0`, `refractory_ms=2.0`) evaluated on each cell's exact Long Square current sweeps ($I_{\text{nA}} = I_{\text{pA}} / 1000.0$).
2. **`lif_cell_calibrated`:** Per-cell `LIFConfig` with `v_rest_mv=vrest`, `r_m_mohm=ri`, `tau_m_ms=tau`, `v_th_mv=threshold_v_long_square`, `v_reset_mv=fast_trough_v_long_square`, `dt_ms=min(1.0, 0.5*tau)`, `refractory_ms=2.0`.
3. **`lif_cell_noisy_deterministic`:** Same calibrated `LIFConfig` with 5 seeded zero-mean Gaussian current jitter replicates ($\sigma = 0.01\,\text{nA} = 10\,\text{pA}$, seeds `101..105`).

## 4. Results (`OBSERVED` / `DERIVED` from `artifacts/EXP-0006/comparison_summary.json`)

### Aggregate Metrics Across `n = 12` Cells

| Condition | Rheobase MAE (pA) | Rheobase RMSE (pA) | Sweep Rate MAE (Hz) | $f\text{--}I$ Slope MAE (Hz/pA) | Adaptation Index MAE | Hero Latency MAE (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `lif_default_uncalibrated` | 1375.83 | 1379.62 | 12.13 | 0.6027 | 0.0637 | N/A (0 cells spiked on hero sweep) |
| `lif_cell_calibrated` | 98.33 | 116.48 | 12.35 | 0.4886 | 0.0637 | 5.03 ($n=2$ deterministic hero-spiking cells) |
| `lif_cell_noisy_deterministic` | N/A | N/A | 12.33 | 0.5049 | 0.0668 | 101.80 ($n=4$ hero-spiking under noise) |

### Stratified Breakdown by Dendrite Type

| Condition | Group ($n=6$ each) | Sweep Rate MAE (Hz) | $f\text{--}I$ Slope MAE (Hz/pA) | Adaptation Index MAE |
|---|---|---:|---:|---:|
| `lif_default_uncalibrated` | `aspiny` | 18.07 | 1.0384 | 0.0219 |
| `lif_default_uncalibrated` | `spiny` | 6.18 | 0.1670 | 0.1055 |
| `lif_cell_calibrated` | `aspiny` | 17.68 | 0.5567 | 0.0219 |
| `lif_cell_calibrated` | `spiny` | 7.02 | 0.4205 | 0.1055 |
| `lif_cell_noisy_deterministic` | `aspiny` | 17.65 | 0.5530 | 0.0280 |
| `lif_cell_noisy_deterministic` | `spiny` | 7.01 | 0.4567 | 0.1055 |

### Determinism & Repeatability (`OBSERVED`)

- Running `evaluate_lif_against_bundle` twice consecutively (`run-a` vs `run-b`) across all 12 cells and seeds `101..105` produced **bitwise identical** condition summaries and per-cell rows (`identical_repeatability: true`).

## 5. Honest Negative Results & Mechanistic Findings

1. **Passive calibration improves rheobase scale by 13.99x (`1375.83 -> 98.33 pA` MAE), but still overestimates rheobase (`sim > obs` on 10/12 cells):** Because steady-state LIF threshold current $(V_{\text{th}} - V_{\text{rest}})/R_m$ uses linear hyperpolarizing $R_m$ (`ri`), `lif_cell_calibrated` predicted higher rheobases (`140–400 pA` on `spiny` cells vs `50–190 pA` observed) and consequently **did not spike at all on the recorded hero sweep (`rheobase + 40 pA`) for 10 of 12 cells**.
2. **Overall `sweep_firing_rate_mae_hz` did NOT improve (`12.13 Hz -> 12.35 Hz`), and `spiny` $f\text{--}I$ slope error worsened (`0.1670 -> 0.4205 Hz/pA`):** On the 3 `spiny` cells that fired suprathreshold in the calibrated LIF (`313860745`, `313861828`, `313861934`), a non-adapting LIF exhibits an unrealistically steep linear gain (`0.70–0.95 Hz/pA` vs `0.067–0.182 Hz/pA` observed), severely overshooting high-current firing rates. Only fast-spiking `aspiny` interneurons improved on $f\text{--}I$ slope error (`1.0384 -> 0.5567 Hz/pA`).
3. **Zero adaptation discrepancy (`OBSERVED` structural limitation):** Deterministic `LIFCell` outputs exact `adaptation = 0.0` (constant periodic inter-spike intervals), whereas biological `spiny` neurons showed positive spike-frequency adaptation up to `0.289` (`313862022`) and `0.252` (`313861934`). Adding spike-triggered afterhyperpolarization currents (`LIF-ASC`, Allen GLIF Level 3+) would be required to capture adapting firing curves (`HYPOTHESIS`, not implemented in M6).

## 6. Modality Limitations & Explicit Non-Claims

- **Modality scope:** Results apply strictly to somatic step current-clamp recordings in an isolated acute slice preparation from 12 *Mus musculus* `VISp` neurons.
- **No learner-efficacy claim:** `EXP-0006` does **not** calibrate or validate reinforcement-learning performance, continual learning, replay (`EXP-0004`), or meta-plasticity (`EXP-0005`), where the bounded meta-controller did not reliably beat the frozen incumbent, no learner beat the random floor on held-out generated tasks, and R-STDP remained weak.
- **No cognition/whole-brain claims:** Nothing in this pilot supports claims regarding human-like intelligence, consciousness, sentience, memory consolidation, or whole-brain emulation (`SCIENTIFIC_SCOPE.md`).

## 7. Reproduction Command

```powershell
uv run python experiments/run_exp0006.py
```

(Or offline against the existing verified external bundle: `uv run python experiments/run_exp0006.py --skip-download`.)
