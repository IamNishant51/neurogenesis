# Technology Stack and Dependency Policy

## Initial choices

- **Language:** Python 3.11+ as the initial target. Verify every selected dependency against the exact Python version and OS before pinning. If a required neuroscience package constrains Python, document the conflict and use a dedicated optional environment rather than silently lowering the whole project's runtime.
- **Package/environment manager:** `uv` with committed lock file.
- **Core tensor/autograd:** PyTorch, installed using the official selector for OS, Python and CUDA: https://pytorch.org/get-started/locally/ . Do not paste an arbitrary CUDA wheel command from an old blog.
- **SNN layer:** start by evaluating snnTorch (https://snntorch.readthedocs.io/). Keep the model interface backend-neutral enough to compare with Brian 2 (https://brian2.readthedocs.io/) or NEST (https://nest-simulator.readthedocs.io/). Do not install every simulator at once. Evaluate BrainTrace as a separate JAX-based online-learning candidate (docs: https://brainx.chaobrain.com/braintrace/ ; code: https://github.com/chaobrain/braintrace); do not add it as a dependency until its API, license, CUDA/JAX compatibility and reproducibility have been tested.
- **Environment API:** Gymnasium (https://gymnasium.farama.org/) or a small internal adapter that follows its concepts.
- **Neural data:** PyNWB (https://pynwb.readthedocs.io/), BIDS validators/tooling where required, and source-specific SDKs.
- **Experiment tracking:** local JSON/YAML/CSV manifests first; add MLflow only when run volume justifies a service.
- **Tests:** pytest; property-based tests may use Hypothesis if the dependency review approves it.
- **Quality:** Ruff for formatting/linting; mypy or Pyright for static typing. Select one type checker and use it consistently.

## Optional tools: evaluate, do not blindly adopt

| Tool | Best fit | Why not default everywhere |
|---|---|---|
| Brian 2 | Flexible clock-driven SNN experiments | Different simulation semantics/performance from PyTorch SNNs |
| NEST | Large network dynamics and connectivity studies | Heavier system-level setup |
| NEURON | Morphologically detailed cells and biophysics | Greater complexity than initial LIF needs |
| Arbor | High-performance multi-compartment models | HPC-style focus; not first milestone |
| Nengo | Neural engineering and cognitive architectures | Distinct modeling paradigm and APIs |

## GPU policy

Target a single 6 GB VRAM consumer GPU as a constrained local development profile, with CPU fallback. The first models must fit in this budget. Measure peak VRAM and batch size; do not assume every simulator uses CUDA. Large neuroscience datasets should be streamed/subsetted instead of loaded completely into RAM/VRAM.

## Dependency admission checklist

Before adding a runtime dependency, record:
- supported Python versions;
- Windows/Linux support;
- CUDA/backend requirements;
- license;
- recent release and maintenance status;
- known security advisories;
- installation and CI feasibility;
- reason it is needed now rather than later.

Use the official current documentation. Pin exact versions in `uv.lock` after testing. No dependency version is asserted by this document to be current forever.
