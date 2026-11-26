# ParticleDynamics.jl v1.0.0 — Scientific Validation Tutorials

This directory hosts **14 progressive, self-contained, literature-backed scientific
tutorials** (`T01` through `T14`) covering the full `ParticleDynamics.jl v1.0.0`
feature set — from reduced-unit Lennard-Jones fluids and canonical thermostats to
rigid water, hydrodynamic diffusion scaling, `LJPME` surface tension, concentrated
electrolytes, DNA counterion condensation, confined nanopores, 2D melting, active
matter and two-temperature mixtures, entangled polymer melts, 4 fs HMR biomolecular
free-energy landscapes, semi-isotropic lipid bilayers, and solvated helical proteins.

Each tutorial folder contains:
- `run.jl` — GPU simulation script supporting both fast smoke mode
  (`TUTORIAL_FAST=1`) and full production defaults (zero external data files).
- `analyze.jl` — pure-Julia block-averaged uncertainty analysis and quantitative
  verification against the cited peer-reviewed benchmark(s).
- `plot.py` — reproducible 300-DPI Matplotlib figure generator producing the
  documentation figures under `docs/src/assets/tutorials/`.

## Directory Index

| # | Folder | Documentation | Primary Reference(s) |
|---|---|---|---|
| **T01** | `T01_lj_eos_transport/` | [`T01_lj_eos_transport.md`](../docs/src/tutorials/T01_lj_eos_transport.md) | Johnson et al. (1993); Meier et al. (2004) |
| **T02** | `T02_thermostat_accuracy/` | [`T02_thermostat_accuracy.md`](../docs/src/tutorials/T02_thermostat_accuracy.md) | Leimkuhler & Matthews (2013); Bussi et al. (2007) |
| **T03** | `T03_jarzynski_free_energy/` | [`T03_jarzynski_free_energy.md`](../docs/src/tutorials/T03_jarzynski_free_energy.md) | Jarzynski (1997); Hummer & Szabo (2001) |
| **T04** | `T04_rigid_water_spce_tip3p/` | [`T04_rigid_water_spce_tip3p.md`](../docs/src/tutorials/T04_rigid_water_spce_tip3p.md) | Berendsen et al. (1987); Vega & Abascal (2011) |
| **T05** | `T05_yeh_hummer_diffusion/` | [`T05_yeh_hummer_diffusion.md`](../docs/src/tutorials/T05_yeh_hummer_diffusion.md) | Yeh & Hummer (2004) |
| **T06** | `T06_ljpme_surface_tension/` | [`T06_ljpme_surface_tension.md`](../docs/src/tutorials/T06_ljpme_surface_tension.md) | Vega & de Miguel (2007); Isele-Holder et al. (2012) |
| **T07** | `T07_nacl_electrolytes/` | [`T07_nacl_electrolytes.md`](../docs/src/tutorials/T07_nacl_electrolytes.md) | Joung & Cheatham (2008, 2009) |
| **T08** | `T08_dna_manning_condensation/` | [`T08_dna_manning_condensation.md`](../docs/src/tutorials/T08_dna_manning_condensation.md) | Manning (1969); Deserno, Holm & May (2000) |
| **T09** | `T09_slit_nanopore_confinement/` | [`T09_slit_nanopore_confinement.md`](../docs/src/tutorials/T09_slit_nanopore_confinement.md) | Snook & Henderson (1978); Magda et al. (1985) |
| **T10** | `T10_2d_melting_hexatic/` | [`T10_2d_melting_hexatic.md`](../docs/src/tutorials/T10_2d_melting_hexatic.md) | Bernard & Krauth (2011); Kapfer & Krauth (2015) |
| **T11** | `T11_active_matter_twot/` | [`T11_active_matter_twot.md`](../docs/src/tutorials/T11_active_matter_twot.md) | Fodor et al. (2016); Weber, Weber & Frey (2016) |
| **T12** | `T12_kremer_grest_polymers/` | [`T12_kremer_grest_polymers.md`](../docs/src/tutorials/T12_kremer_grest_polymers.md) | Kremer & Grest (1990); Auhl et al. (2003) |
| **T13** | `T13_alanine_dipeptide_hmr/` | [`T13_alanine_dipeptide_hmr.md`](../docs/src/tutorials/T13_alanine_dipeptide_hmr.md) | Hopkins et al. (2015); Prada-Gracia et al. (2009) |
| **T14** | `T14_bilayer_protein_npt/` | [`T14_bilayer_protein_npt.md`](../docs/src/tutorials/T14_bilayer_protein_npt.md) | Wennberg et al. (2013); Hopkins et al. (2015) |

## Running a tutorial

```bash
# Quick GPU smoke run
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl

# Full production validation run
julia --project tutorials/T01_lj_eos_transport/run.jl
julia --project tutorials/T01_lj_eos_transport/analyze.jl
```

See the narrative documentation pages under `docs/src/tutorials/` for physics
background, API walkthroughs, figures, and quantitative comparison tables.
