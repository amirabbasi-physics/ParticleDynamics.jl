# ParticleDynamics.jl v1.0.0 — Scientific Validation Tutorials

This directory hosts **14 progressive, literature-backed scientific tutorials**
(`T01` through `T14`) covering the full `ParticleDynamics.jl v1.0.0` feature
set — from reduced-unit Lennard-Jones fluids and canonical thermostats to rigid
water, `LJPME` surface tension, concentrated electrolytes, DNA counterion
condensation, confined nanopores, 2D melting, active matter, entangled polymers,
4 fs HMR biomolecules, semi-isotropic membranes, and machine-learned potentials.

Each tutorial folder contains:
- `run.jl` — GPU simulation script supporting both fast smoke mode
  (`TUTORIAL_FAST=1`, `< 60 s`) and full production defaults.
- `analyze.jl` — pure-Julia block-averaged uncertainty analysis and quantitative
  verification against the cited peer-reviewed benchmark(s).
- `plot.py` — reproducible 300-DPI Matplotlib figure generator producing the
  documentation figures under `docs/src/assets/tutorials/`.

## Running a tutorial

```bash
# Quick GPU smoke run (< 60 s)
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl

# Full production validation run
julia --project tutorials/T01_lj_eos_transport/run.jl
julia --project tutorials/T01_lj_eos_transport/analyze.jl
```

See the narrative documentation pages under `docs/src/tutorials/` for physics
background, API walkthroughs, figures, and quantitative comparison tables.
