# Dataset Manifest & Terms Review (`T061`)

- **Dataset:** Allen Cell Types Database (`Mus musculus`, `VISp` Long Square electrophysiology subset)
- **Manifest file:** [`allen-cell-types-mouse-visp.yaml`](allen-cell-types-mouse-visp.yaml)
- **Review date (UTC):** `2026-12-02`
- **Status:** Cleared for non-commercial research download outside Git (zero raw files acquired at time of commit).

## 1. Access & Terms Review Checklist

| Check | Status | Verified Evidence |
|---|---|---|
| Account / registration required? | **No** | `https://api.brain-map.org/api/v2/data/query.json` responds HTTP `200` anonymously over HTTPS. |
| Click-through / signed DUA required? | **No** | No DUA form or gated download; public Terms of Use apply upon access. |
| Payment required? | **No** | Public courtesy resource (`https://alleninstitute.org/legal/terms-of-use`). |
| Commercial use / redistribution allowed? | **No** | Allen Institute Terms of Use (updated `2026-10-23`) limit use/redistribution to non-commercial research/education and prohibit commercial redistribution without written permission (`terms@alleninstitute.org`). Set `redistribution_allowed: false` in manifest and keep raw data outside Git. |
| License SPDX identifier | **`NOASSERTION`** | Custom Allen Institute Terms of Use (not an open OSI/CC SPDX license); `LICENSE_POLICY.md` preserves original terms and excludes external data from repository Apache-2.0 licensing. |
| Attribution / Citation obligation | **Required** | Cite both `Allen Institute (2015/2018). Allen Cell Types Database [dataset]. celltypes.brain-map.org` and primary paper Gouwens et al. (2019), *Nature Neuroscience* 22, 1182-1195 (`https://doi.org/10.1038/s41593-019-0417-0`), plus per-specimen URLs where referenced. |
| IP restriction note | **Observed** | "Freedom to Innovate" clause forbids asserting IP infringement claims against Allen Institute for independently developed Improvements. |

## 2. Protocol, Variables & Verified Units

| Source Model / Field | Physical Meaning | Verified Unit | Notes / Quirk |
|---|---|---|---|
| `EphysFeature.vrest` | Resting membrane potential | `mV` | Pre-stimulus baseline across Long Square sweeps |
| `EphysFeature.ri` / `input_resistance_mohm` | Membrane input resistance | `MOhm` | Used in LIF current-to-voltage gain $R_m I$ (`mV / nA = MOhm`) |
| `EphysFeature.tau` | Membrane time constant $\tau_m$ | `ms` | Serialized in `ms` in RMA JSON (`ephys_extractor.py` computes `s` internally) |
| `EphysFeature.threshold_i_long_square` | Long Square rheobase current | `pA` | `1 nA = 1000 pA` when converting into `neurogenesis.learners.lif.LIFCell` |
| `EphysFeature.threshold_v_long_square` | Spike threshold membrane voltage | `mV` | Candidate `v_th_mv` for calibrated `LIFConfig` |
| `EphysFeature.fast_trough_v_long_square` | Post-spike fast trough voltage | `mV` | Candidate `v_reset_mv` proxy for calibrated `LIFConfig` |
| `EphysFeature.f_i_curve_slope` | Suprathreshold $f\text{--}I$ slope | `spikes/s/pA` (`Hz/pA`) | Linear fit across suprathreshold Long Square sweeps |
| `EphysFeature.latency` | Time from step onset to first spike | `s` | Computed on hero sweep (`rheobase + 40 pA`); `ms = 1000 * s` |
| `EphysFeature.adaptation` | Inter-spike interval adaptation index | `dimensionless` | Ideal non-adapting LIF yields `0.0` (exact constant ISI) |
| `EphysSweep.stimulus_absolute_amplitude` | Step current amplitude | `pA` | Legacy RMA `stimulus_units` field says `'Amps'`, but values are `pA` |
| `EphysSweep.stimulus_duration` | Current step duration | `s` | ~`1.0 s` for `Long Square` protocol |
| `EphysSweep.num_spikes` | Action potential count in sweep | `count` (`int`) | RMA JSON stores `null` instead of `0` on non-spiking sweeps |

## 3. Planned Subset (Not Yet Downloaded)

- Species strictly restricted to `Mus musculus` (`donor__species='Mus musculus'`), excluding `Homo sapiens`.
- Cortical area strictly restricted to `VISp` (`structure_parent__acronym='VISp'`).
- Deterministic ascending `specimen__id` selection: first 6 `spiny` and first 6 `aspiny` cells (12 cells total) with non-null `EphysFeature` calibration fields (`tau`, `ri`, `vrest`, `threshold_i_long_square`, `threshold_v_long_square`, `fast_trough_v_long_square`, `f_i_curve_slope`, `adaptation`, `latency`) and their `Long Square` `EphysSweep` rows.
- Exact download files saved only outside Git under `data/raw/allen_cell_types/mus_musculus_visp/`, with SHA-256 digests recorded back into the manifest upon acquisition in `T063`.
