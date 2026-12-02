# M6 Dataset Selection — Question-First Review (`T060`)

## 1. Specific Scientific Question

> **Question:** When `neurogenesis.learners.lif.LIFCell` (`LIFConfig`: `tau_m_ms`, `v_rest_mv`, `v_th_mv`, `v_reset_mv`, `r_m_mohm`, `dt_ms=1.0 ms`, `refractory_ms`) is parameterized from single-neuron subthreshold and threshold measurements recorded in *Mus musculus* primary visual cortex (`VISp`) under the Allen Cell Types Database 1.0 s Long Square step current protocol, how closely does this point-neuron LIF model match observed rheobase (`threshold_i_long_square` [pA]), suprathreshold frequency-current slope (`f_i_curve_slope` [spikes/s/pA]), and per-sweep firing rate vs current step (`num_spikes` / `stimulus_duration`), and where does a non-adapting LIF systematically diverge from biological neurons (e.g., nonzero spike-frequency `adaptation`, first-spike `latency`, and firing-rate saturation)?

### Modality & Scope Boundaries

- **What this question can answer:** Intrinsic single-cell passive membrane and spiking input-output calibration (`mV`, `MOhm`, `ms`, `pA`, `spikes/s`, dimensionless `adaptation` index) for a single-compartment LIF abstraction in isolated slice current-clamp conditions.
- **What this data CANNOT answer:** Reinforcement-learning policy performance, continual learning, plasticity, behavior, consciousness, human cognition, or whole-brain network dynamics (`M6` must not be used to claim that the NeuroGenesis RL learner works).

## 2. Evaluation of Primary Candidate: Allen Cell Types Database

Evaluated **first** per `data/DATASETS.md` and M6 protocol against the live portal (`https://celltypes.brain-map.org/`), API documentation (`https://brain-map.org/support/documentation/cell-types-database-api`), legal terms (`https://alleninstitute.org/legal/terms-of-use`), and live RMA metadata endpoint (`https://api.brain-map.org/api/v2/data/query.json`):

- **OBSERVED species & sample availability:** Live RMA query `[donor__species$eq'Mus musculus']` returned `total_rows: 1920` mouse whole-cell patch-clamp recordings. Human specimens (`Homo sapiens`) are explicitly excluded.
- **OBSERVED protocol & variable fit:** Standardized `Long Square` (1.0 s step current injections from `-110 pA` up to `rheobase + 160 pA` in `20 pA` steps, with `10 pA` steps near rheobase) provides the exact observables required to parameterize `LIFConfig` (`vrest` -> `v_rest_mv`, `ri` / `input_resistance_mohm` -> `r_m_mohm`, `tau` -> `tau_m_ms`, `threshold_v_long_square` -> `v_th_mv`, `fast_trough_v_long_square` -> `v_reset_mv` proxy) and evaluate spiking output (`threshold_i_long_square`, `f_i_curve_slope`, `adaptation`, `latency`, and per-sweep `EphysSweep.num_spikes`).
- **OBSERVED dependency & size suitability:**
  - `allensdk==2.16.2` (PyPI upload `2023-11-30`) pins `numpy (<1.24)`, `pandas (==1.5.3)`, and `scipy (<1.11)`, making it incompatible with this project's pinned Python 3.12 / `numpy >= 2.1.0` environment.
  - Full single-cell `.nwb` files are ~34 MB per cell (`WellKnownFile` `496895112`: `Content-Length: 35930021` bytes via HTTP `HEAD`), which is unnecessarily large for step firing-rate/feature calibration.
  - Direct HTTPS queries to the official Allen Brain Map RMA JSON API (`ApiCellTypesSpecimenDetail`, `EphysFeature`, `EphysSweep`) require zero new third-party dependencies and keep the external subset under ~100 KB total.
- **Decision:** **SELECTED** — Allen Cell Types Database, *Mus musculus* `VISp` Long Square electrophysiology features and per-sweep spike summary subset via the official RMA JSON API (no human cells, no full `.nwb` bulk download).

## 3. Alternative Evaluated: DANDI Archive

- **Decision:** **NOT SELECTED.** Allen Cell Types Database already provides standardized *Mus musculus* single-neuron current-clamp step protocols paired with direct LIF observables, so falling back to DANDI is unnecessary (`T060`).

## 4. Verified Schema & Unit Findings (Pre-Download Check)

Observed directly on specimen `313860745` (`Rorb-IRES2-Cre-D;Ai14-168047.01.02.01`, `VISp5`) and AllenSDK source (`allensdk/ephys/ephys_features.py`, `allensdk/ephys/ephys_extractor.py`):

1. `EphysSweep.stimulus_units` reports `'Amps'` in legacy RMA metadata even though `stimulus_absolute_amplitude` numeric values (`-110.0` to `+210.0`, matching `threshold_i_long_square = 60.0` pA and Long Square protocol `-110 pA` steps) are physically in **picoamperes (`pA`)**. The `T062` adapter must validate `stimulus_absolute_amplitude` magnitude & protocol bounds explicitly rather than trusting the `"Amps"` label.
2. `EphysSweep.num_spikes` is `null` (JSON `None`) rather than `0` on non-spiking sweeps (`sweep_number=24, 30, 31, 32, 42`); the adapter must validate and distinguish missing/null non-spiking counts carefully.
3. `EphysFeature.latency` is stored in **seconds (`s`)** (e.g., `0.06211` s for `313860745`, computed by `t[spikes[0]] - start` on the hero sweep), contradicting secondary glossaries that print `(ms)`.
4. `EphysFeature.tau` (`25.083` for `313860745`) and `avg_isi` (`63.346` for `313860745`) in RMA JSON are stored in **milliseconds (`ms`)**, while `vrest`, `threshold_v_long_square`, `fast_trough_v_long_square` are in **mV**, `ri` / `input_resistance_mohm` in **MOhm**, `threshold_i_long_square` in **pA**, `f_i_curve_slope` in **spikes/s/pA** (`Hz/pA`), and `adaptation` is **dimensionless**.
