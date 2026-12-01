# ADR-0002: Minimal PyTorch LIF core over snnTorch for M1

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

`implementation/TECH_STACK.md` requires evaluating `snnTorch` (`https://snntorch.readthedocs.io/en/latest/`) before selecting the M1 spiking dynamics layer. M1 (`T010`–`T013`) requires:
1. Explicit physical units and time step (`tau_m_ms`, `v_rest_mv`, `v_th_mv`, `v_reset_mv`, `r_m_mohm`, `dt_ms`, `refractory_ms`) matching `architecture/LEARNING_RULES.md`.
2. Full state reset and exact save/load round-trip reproducibility (`T011`).
3. Direct spike, membrane, activity, and weight diagnostics (`T012`).
4. Cross-platform CPU determinism on Windows (`win_amd64`) and Linux CI (`ubuntu-latest`), keeping `uv.lock` pinned.

Live PyPI metadata check (`2026-12-02`):
- `snntorch==1.0.0` (MIT License, uploaded `2026-06-29T13:30:13Z`, `Requires-Python: >=3.9`): its `snntorch-1.0.0-py2.py3-none-any.whl` metadata omits `Requires-Dist` declarations (`None` in PyPI metadata). Scientifically, `snn.Leaky` parameterizes leak via a dimensionless scalar `beta` with normalized `dt = 1`, `V_rest = 0`, `R_m = 1`, and without built-in physical-unit refractory state or `dt`-scaled Forward Euler integration. Supporting M1 physical units (`mV`, `ms`, `MOhm`, `nA`) and refractory counters would require wrapping/overriding `snn.Leaky` anyway.
- `torch==2.15.0+cpu` from the official PyTorch CPU wheel index (`https://download.pytorch.org/whl/cpu`) provides cross-platform CPU wheels (`win_amd64`, `manylinux_2_28_x86_64`, `macosx_14_0_arm64`) without multi-gigabyte CUDA toolkit dependencies in CI, paired with `numpy==2.5.5`.

## Decision

Implement M1 spiking neuron dynamics directly on `torch` (`torch==2.15.0+cpu` + `numpy==2.5.5` pinned in `uv.lock` via `pytorch-cpu` index) using a small, explicitly tested `LIFCell(nn.Module)` and `SpikingPolicyNetwork(nn.Module)` rather than adding `snntorch` as a runtime dependency. Keep the model interface backend-neutral so M2+ comparisons or external simulators (`snntorch`, Brian 2, NEST) remain optional future baselines.

## Consequences

- Fewer dependencies and exact control over discrete Forward Euler / exponential LIF equations, physical units, refractory timers, deterministic CPU RNG, and `state_dict` / checkpoint round-trips.
- Smaller, faster cross-platform CI installs via `pytorch-cpu`.
- GPU acceleration remains optional via local CUDA index overrides without changing model code; CPU determinism is enforced by default.

## Reconsideration criteria

Revisit adding `snntorch` (or Brian 2 / NEST) if M2+ requires complex built-in multi-compartment neuron models, NIR hardware export, or higher-throughput CUDA kernel benchmarks where a wrapper provides net savings.
