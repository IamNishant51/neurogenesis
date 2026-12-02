# NeuroGenesis — Final Close-Out Report (`M0`–`M7`)

> **Verdict (`OBSERVED`):** Across milestones **M0–M7** (`T000`–`T072` in [TASKS.md](TASKS.md)) and preregistered experiments **EXP-0001** through **EXP-0007**, the NeuroGenesis engineering harness ran reproducibly under deterministic seeding and split isolation, **but the scientific results are mixed and mostly negative**. Primary hypothesis **H1** and meta-plasticity hypothesis **H4** (`PROJECT_CHARTER.md`) are **not supported** on the tested synthetic benchmarks: simple tabular/linear baselines repeatedly matched or outperformed brain-inspired spiking learners at lower compute cost, local STDP/R-STDP did not reliably learn sparse-reward tasks, replay helped only in narrow cases, slow bounded meta-adaptation did not reliably beat the frozen incumbent, single-compartment LIF calibration captured rheobase scale without matching firing-rate curves or adaptation, and both preregistered M7 evolutionary candidates were `rejected`.

---

## 1. Central Research Question & Hypotheses

From [PROJECT_CHARTER.md](PROJECT_CHARTER.md) and [README.md](README.md):

> **Can a resource-bounded artificial learner, starting from a controlled and explicitly documented initialization, improve its ability to learn unfamiliar tasks through experience while retaining prior capabilities, and can that improvement be attributed to specific brain-inspired mechanisms rather than to data leakage, extra compute or an LLM acting as an undisclosed teacher?**

Preregistered evaluation against this question tested five hypotheses without LLM teachers or hidden test labels:

- **H1:** Combining predictive state representations, local/semi-local plasticity with eligibility traces, experience replay/consolidation, and learning-progress exploration outperforms matched non-plastic and single-mechanism baselines (`NOT SUPPORTED` on the tested 4x4/5x5 GridWorlds).
- **H2:** Prediction error or learning-progress curiosity improves exploration over random/reward-only baselines (`MIXED / NEGATIVE` for task return in `EXP-0003`; `SUPPORTED` specifically for `LP_t` suppressing stochastic-TV noise-chasing relative to raw prediction error).
- **H3:** Experience replay reduces continual forgetting under matched capacity/compute (`MIXED`: `SUPPORTED` for `linear_rate` in `EXP-0004`, `REFUTED` for `tabular_q` via observation aliasing and inert for `snn_rstdp`).
- **H4:** A slow bounded meta-controller beats fixed hyperparameters on held-out sequences (`NOT SUPPORTED` in `EXP-0005`).
- **H5:** Procedural curriculum skills transfer across tasks and grid sizes (`4x4 -> 5x5`) (`MIXED / WEAK` in `EXP-0005`, where no learner surpassed the `0.587` random completion floor on held-out `5x5` tasks).

---

## 2. Milestone-by-Milestone Results (`M0`–`M7`)

| Milestone / Exp | Mechanism Under Test | Outcome Summary (`OBSERVED`) | Card / Report |
|---|---|---|---|
| **M0** (`T000`–`T008`) | Reproducible `uv` skeleton, config/manifest schema, seeded 5x5 `GridWorld`, `random`, `tabular_q`, `linear_rate`, CLI smoke | **Engineering gate met:** deterministic runs, CI workflows, artifact bundles (`configs/experiments/smoke.yaml`). | [TASKS.md](TASKS.md) |
| **M1 / EXP-0001** (`T010`–`T013`) | Forward-Euler `LIFCell` + `SpikingPolicyNetwork` (`snn_surrogate`, `snn_fixed`) vs non-spiking baselines (`5` seeds, `100` eps, `5x5` train) | **`snn_surrogate` (`+0.58728`, `91.0%`) lost to `tabular_q` (`+0.74144`, `97.6%`, ~60.5x faster)**; `linear_rate` averaged `+0.33316` (converged faster on 4/5 seeds, failed on `seed=104`); `snn_fixed` scored `-0.96796` (`2.6%`), below `random` (`-0.65204`). | [Card](experiments/cards/EXP-0001-m1-snn-baseline.yaml) · [Report](experiments/reports/EXP-0001-m1-baseline-comparison.md) |
| **M2 / EXP-0002** (`T020`–`T023`) | Fixed control (`snn_fixed`), pair `snn_stdp` (2-factor), `snn_rstdp` (3-factor eligibility trace) (`5` seeds, `100` eps) | **Local plasticity failed to beat `snn_fixed`:** `snn_stdp` diverged via `weight_norm_runaway` on **`5/5` seeds** (`-0.99420`, `0.4%`, L2 growth `4.76x`). `snn_rstdp` stayed stable (`0/5` unstable) but scored `-0.97404` (`2.0%`), below `random` (`-0.65204`). | [Card](experiments/cards/EXP-0002-m2-plasticity-comparison.yaml) · [Report](experiments/reports/EXP-0002-m2-plasticity-comparison.md) |
| **M3 / EXP-0003** (`T030`–`T033`) | `NextStatePredictor` MLP + `prediction_error` and windowed `learning_progress` (`LP_t`) curiosity, clean & stochastic-TV (`85` runs) | **Intrinsic reward lowered clean `snn_surrogate` return** (`+0.58728` -> `+0.41704` pred-error, `+0.08056` LP) and did not solve `snn_rstdp` (`0.132` / `0.014` completion). **On stochastic-TV (`noise_dim=4`)**, `LP_t` cut distractor visits ~3x (`0.161011 -> 0.054835`) and intrinsic reward ~3.6x (`0.039041 -> 0.010805`). | [Card](experiments/cards/EXP-0003-m3-prediction-curiosity.yaml) · [Report](experiments/reports/EXP-0003-m3-prediction-curiosity.md) |
| **M4 / EXP-0004** (`T040`–`T043`) | Bounded episodic memory (`capacity=450`) & replay (`fifo+uniform`, `reservoir+task_balanced`) over 3 sequential `5x5` tasks (`split="test"` eval) | **Mixed:** memory without replay was strictly inert (`replay_steps=0`). **`linear_rate` + `reservoir_balanced` improved** (`return -0.4968 -> -0.1293`, forgetting `0.8912 -> 0.5288`, transfer `+0.3700`). **`tabular_q` was hurt** (`+0.4765 -> -0.4392`) by 6D observation aliasing. **`snn_rstdp` remained at random floor** (`0.093` completion) at ~2x wall clock (`92.05 s`). | [Card](experiments/cards/EXP-0004-m4-replay-ablation.yaml) · [Report](experiments/reports/EXP-0004-m4-replay-ablation.md) |
| **M5 / EXP-0005** (`T050`–`T053`) | Slow bounded `MetaController` (`5`-ep interval) vs frozen incumbent across `fixed_m4`, `heldout_generated` (`5x5`), and `cross_env_4x4_to_5x5` (`5` seeds) | **Meta-controller did not reliably beat frozen incumbent** (`linear_rate_meta` better on `fixed_m4` `+0.6872` transfer but doubled forgetting `0.4728 -> 1.0736`, worse on `cross_env` `-0.6459` vs `-0.4011`; `22%–45%` phase-switch rollbacks). **No learner beat `random_reference` completion (`0.587`) on `heldout_generated`.** `snn_rstdp_meta` stayed at `0.080–0.227`. | [Card](experiments/cards/EXP-0005-m5-meta-transfer.yaml) · [Report](experiments/reports/EXP-0005-m5-meta-transfer.md) |
| **M6 / EXP-0006** (`T060`–`T063`) | Non-human data pilot: `LIFCell` passive/threshold calibration on `n=12` Allen Cell Types *Mus musculus* `VISp` Long Square neurons (`6` spiny, `6` aspiny) | **Rheobase MAE improved 13.99x (`1375.83 -> 98.33 pA`), but overall sweep-rate MAE did not (`12.13 -> 12.35 Hz`).** Linear hyperpolarizing `ri` overestimated rheobase on `10/12` cells; `spiny` $f\text{--}I$ slope error worsened (`0.1670 -> 0.4205 Hz/pA`); deterministic LIF had `adaptation = 0.0` vs up to `0.289` biological ISI adaptation. | [Card](experiments/cards/EXP-0006-m6-mouse-lif-calibration.yaml) · [Report](experiments/reports/EXP-0006-m6-mouse-lif-calibration.md) |
| **M7 / EXP-0007** (`T070`–`T072`) | Isolated bounded candidate schema, read-only evaluator/ledger, regression gates, manual promotion (`linear_rate` frozen incumbent vs 2 candidates, `3` seeds) | **Both candidates `rejected` on `3/3` seeds (`cand-rstdp-ablation`: `0.296` completion and `3.0x` runtime budget failure; `cand-rate-replay-lr`: `0.111` completion, forgetting up to `0.93`).** Incumbent stayed frozen; zero auto-promotion occurred. Separate smoke tests verified both `rejected` and `proposed` (without promotion) paths from a constrained baseline. | [Card](experiments/cards/EXP-0007-m7-controlled-evolution.yaml) · [Report](experiments/reports/EXP-0007-m7-controlled-evolution.md) |

---

## 3. What Worked vs. What Did Not Work

### What Worked (`OBSERVED`)

- **Reproducible, leakage-resistant software architecture:** Deterministic CPU seeds, config hashing, SHA-256 transition and spike-train digests repeated bitwise identically across consecutive same-seed runs in `EXP-0001` through `EXP-0007`. Disjoint train/val/test namespaces and `verify_no_task_leakage` separated curriculum generation from held-out scoring (`T051`–`T052`).
- **Diagnostic instrumentation catching real failure modes:** Stability checks detected weight-norm runaway (`5/5` seeds on `snn_stdp` in `EXP-0002`), and stochastic-TV noise diagnostics empirically verified both noise-seeking under raw `prediction_error` (`0.161011` distractor visit rate) and ~3x suppression under windowed `LP_t` (`0.054835` in `EXP-0003`).
- **Narrow replay benefit for shared-weight linear function approximation:** Under 3-task sequential switching with `capacity = 450`, `reservoir + task_balanced` replay reduced `linear_rate` forgetting (`0.8912 -> 0.5288`) and lifted completion (`0.280 -> 0.480`) in `EXP-0004`.
- **Single-cell rheobase scale calibration:** Using recorded passive and threshold measurements (`vrest`, `ri`, `tau`, `threshold_v_long_square`, `fast_trough_v_long_square`) brought `LIFCell` rheobase from `1375.83 pA` MAE down to `98.33 pA` and improved `aspiny` fast-spiking $f\text{--}I$ slope error (`1.0384 -> 0.5567 Hz/pA`) in `EXP-0006`.
- **Hard safety and regression boundaries in candidate evaluation:** `neurogenesis/evolution.py` and `evolution_worker.py` enforced whitelist/bounds rejection, credential/network stripping, read-only train-only worker manifests, independent held-out scoring, append-only promotion/rejection/rollback ledgers, and automatic rejection of regressive candidates without modifying `active_incumbent_id` (`EXP-0007`).

### What Did Not Work (`OBSERVED`)

- **Spiking learners vs. simple non-spiking baselines:** Surrogate-gradient `snn_surrogate` (`356` params) scored lower return and ran ~60x slower on CPU than `tabular_q` on static 5x5 `GridWorld` (`EXP-0001`), while `snn_fixed` performed worse than uniform random (`2.6%` vs `25.0%` completion).
- **Local STDP and sparse-reward three-factor R-STDP:** Pair-based `snn_stdp` blew up weight norms (`4.4x–5.0x`) without solving the task (`EXP-0002`), and `snn_rstdp` stayed near or below random across `EXP-0002`, `EXP-0003` (even with intrinsic exploration), `EXP-0004` (even with `4,788` replay steps), `EXP-0005` (even under meta-adaptation), and `EXP-0007`. With sparse `+1.0` rewards and `-0.02` step penalties, small negative step RPEs and symmetric pre/post spike timing failed to discover long optimal paths within 20–100 episodes (`DERIVED`).
- **Naive replay on aliased state representations:** Without a task ID in the 6D `GridWorld` observation `(x_norm, y_norm, blocked_*)`, off-task replay overwrote shared state values on `tabular_q` (`+0.4765 -> -0.4392` return in `EXP-0004`).
- **Curiosity on easy clean tasks:** Adding intrinsic bonuses (`prediction_error` or `LP_t`) diluted shortest-path pressure on clean 5x5 `GridWorld`, dropping `snn_surrogate` mean return (`+0.58728 -> +0.41704` / `+0.08056`, `EXP-0003`).
- **Naive coordinate meta-plasticity over non-stationary phases:** `MetaController` suffered `22%–45%` rollbacks when task boundaries lowered raw training episode returns every 30 episodes, failed to consistently beat the frozen incumbent, and added compute overhead (`EXP-0005`).
- **Non-adapting LIF against biological mouse cortical spike trains:** Linear passive `ri` overestimated rheobase (`sim > obs` on `10/12` cells, leaving `10/12` silent on the hero sweep), deterministic firing overshot `spiny` $f\text{--}I$ slopes once active, and zero-memory `LIFCell` produced `adaptation = 0.0` against real pyramidal adaptation up to `0.289` (`EXP-0006`).
- **M7 candidate evolution on a strong linear baseline:** Mutating `linear_rate` to higher `learning_rate=0.15`, `epsilon=0.05`, and `replay_steps=2` in 20-episode sequential phases destabilized retention (`forgetting` up to `0.93`, `0.111` mean completion) and was rejected alongside `snn_rstdp` (`EXP-0007`).

---

## 4. Limitations & Explicit Non-Claims

- **Small synthetic task scale:** Behavioral experiments tested deterministic `4x4` and `5x5` `GridWorld` mazes with short horizons (`20–100` episodes, `3–6` tasks, `3–5` seeds) on CPU (`torch==2.5+` CPU / single-threaded continual runners). Short random `5x5` procedural layouts (`d* = 4..6`) allowed `random_reference` to reach `58.7%` completion in `50` steps (`EXP-0005`), compressing headroom above chance.
- **State aliasing by design:** 6D observations omit task identifiers, confounding replay (`EXP-0004`) and meta-plasticity (`EXP-0005`) unless explicit task context or modular heads are added.
- **Limited meta-controller and evolution space:** `MetaController` used simple coordinate hill-climbing on sliding train episode returns, and M7 allowed bounded config/variant mutations only (no gradient meta-learning, structural growth, or source-code synthesis). On Windows hosts, Python `subprocess` isolation lacks OS container/cgroups `RLIMIT_*` enforcement (`SAFETY_AND_SECURITY.md` §2).
- **Biological simplification (`SCIENTIFIC_SCOPE.md`):** `LIFCell` is a single-compartment Forward-Euler point abstraction (`dt=1 ms`) with scalar current injection and no spike-triggered adaptation, dendritic compartments, or biophysics. `snn_stdp` / `snn_rstdp` use simplified scalar traces and a single scalar TD RPE modulator — not biological dopamine circuits.
- **Strict non-claims:** Nothing in M0–M7 demonstrates AGI, consciousness, sentience, human-like general learning, or whole-brain emulation. No claims extend beyond the synthetic `GridWorld` suite and the 12 isolated mouse `VISp` slice recordings.

---

## 5. Data-Governance Notes (`M6` Allen Mouse `VISp` Pilot)

Full governance records are in [data/DATASETS.md](data/DATASETS.md), [data/DATA_GOVERNANCE.md](data/DATA_GOVERNANCE.md), [data/DATASET_SELECTION_M6.md](data/DATASET_SELECTION_M6.md), [data/manifests/allen-cell-types-mouse-visp.yaml](data/manifests/allen-cell-types-mouse-visp.yaml), and [data/manifests/allen-cell-types-mouse-visp-terms-review.md](data/manifests/allen-cell-types-mouse-visp-terms-review.md):

- **Exact source & accession:** Allen Cell Types Database (`https://celltypes.brain-map.org/`), RMA API v2 (`ApiCellTypesSpecimenDetail`, `EphysFeature`, `EphysSweep`), accession `allen-cell-types-db:Mus-musculus-VISp-LongSquare`, version `2018-06-mouse-expansion; CellTypes_Ephys_Overview_v2_2017-10-16; RMA-v2`, retrieved `2026-12-02T06:57:02.148195+00:00`.
- **Species, brain region, modality, subset (`n = 12`):** Whole-cell patch-clamp slice recordings (`Long Square` 1.0 s steps) strictly from *Mus musculus* primary visual cortex (`VISp`): 6 `spiny` (`313860745`, `313861828`, `313861934`, `313862022`, `314529406`, `314617802`) and 6 `aspiny` (`313861539`, `313861608`, `313862134`, `313862274`, `313862306`, `318331264`) specimens. Zero `Homo sapiens` records were downloaded or analyzed.
- **Terms & license:** Governed by the [Allen Institute Terms of Use](https://alleninstitute.org/legal/terms-of-use) (`license_spdx: NOASSERTION`, updated `2026-10-23`) and [Citation Policy](https://alleninstitute.org/legal/citation-policy) citing Allen Cell Types Database and Gouwens et al. (2019), *Nature Neuroscience* 22, 1182–1195 (`https://doi.org/10.1038/s41593-019-0417-0`). Non-commercial research/educational use only; `redistribution_allowed: false`.
- **Isolation & checksums:** Raw downloaded JSON stays outside Git (`data/raw/allen_cell_types/mus_musculus_visp/allen_visp_long_square_subset.json`, SHA-256 `568c2ffadd87939c0d5e52b94d92e07086ad0dd248d215782bd27bbf61be724b`). Unit tests run against a tiny synthetic fixture ([allen_visp_synthetic_bundle.json](tests/fixtures/allen_visp_synthetic_bundle.json)) without network access. External electrophysiology data was never used to tune or evaluate any continual-learning `GridWorld` task or M7 candidate.
- **Schema quirks validated in `neurogenesis/data.py`:** RMA `EphysSweep.stimulus_units` reports `'Amps'` even though numeric values (`-110` to `+210`) are in **pA**; non-spiking sweeps store `num_spikes: null`; `EphysFeature.latency` is in **seconds** while `tau` and `avg_isi` are in **milliseconds**.

---

## 6. Reproduction Commands

```powershell
# 1. Install pinned environment
uv sync --locked

# 2. Run smoke runner and full verification suite
uv run neurogenesis-smoke
uv run ruff format --check .
uv run ruff check .
uv run mypy neurogenesis tests
uv run pytest

# 3. Reproduce preregistered experiments (outputs saved under gitignored artifacts/)
uv run python experiments/run_exp0001.py
uv run python experiments/run_exp0002.py
uv run python experiments/run_exp0003.py
uv run python experiments/run_exp0004.py
uv run python experiments/run_exp0005.py
uv run python experiments/run_exp0006.py          # or add --skip-download if data/raw/ already populated
uv run python -m experiments.run_exp0007
```

---

## 7. Possible Future Research Directions (Proposals Only)

No **M8** milestone exists and none is scheduled here; any follow-up would require a new owner-approved charter/card before implementation:

1. **Adapting spiking neuron models (`LIF-ASC` / GLIF Level 3):** Test whether adding spike-triggered afterhyperpolarization currents reduces the `EXP-0006` `spiny` $f\text{--}I$ slope error and `adaptation` gap on *Mus musculus* `VISp` slice data without bloating single-cell simulation time (`HYPOTHESIS`).
2. **Task-context separation for continual replay:** Compare task-conditioned inputs or separate task readout heads against context-free 6D inputs to isolate whether replay improves SNN/tabular continual learning once goal aliasing is removed (`HYPOTHESIS`).
3. **Dense local credit assignment / surrogate-eligibility hybrids:** Investigate whether synaptic eligibility traces paired with denser critic/advantage signals or normalized multiplicative STDP avoid the `EXP-0002` runaway and sparse-reward stagnation seen in `snn_rstdp` (`HYPOTHESIS`).
4. **Validation-gated meta-plasticity on harder, longer-horizon benchmarks:** Evaluate task-boundary-aware validation rollouts (instead of sliding training returns) on non-trivial procedural benchmarks where a random policy fails near `0%` (`HYPOTHESIS`).
