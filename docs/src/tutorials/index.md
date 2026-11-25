# Scientific Validation Tutorials

The `ParticleDynamics.jl v1.0.0` tutorial curriculum consists of **14 progressive,
self-contained GPU tutorials** (`tutorials/T01_*` through `tutorials/T14_*`).
Each tutorial introduces a distinct part of the package API and quantitatively
reproduces a classic result from the computational physics and chemistry
literature with block-averaged error bars.

Every tutorial supports both a fast smoke mode (`TUTORIAL_FAST=1`, completing in
under 60 seconds on a single GPU) and full production defaults:

```bash
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl
```

## Curriculum Overview

| # | Tutorial | Key Features Introduced | Reference Literature |
|---|---|---|---|
| **T01** | Equation of State & Transport of the Lennard-Jones Fluid | `Workflow`, `LennardJones`, `:ell` NVE, `VirialObservable`, `VACFObservable`, `MSDObservable` | Johnson et al. (1993); Meier et al. (2004) |
| **T02** | Canonical Thermostat Accuracy (`BAOAB`, `CSVR`, `NHC`) | `BAOAB`, `BAOABFast`, `CSVR`, `NoseHooverChain`, `InMemoryWriter`, `BathExchangeObservable` | Leimkuhler & Matthews (2013); Bussi et al. (2007) |
| **T03** | Nonequilibrium Work & Free Energy via Jarzynski Equality | Custom GPU `AbstractExternalPotential`, on-the-fly `dU`/`dq` work & heat | Jarzynski (1997); Hummer & Szabo (2001) |
| **T04** | Rigid Water Benchmark: SPC/E vs TIP3P | `ClusterPairList` (`:fixed64`), `C²-ESP` + `CompactFFT`, `RigidWaterConstraint`, `StochasticCellRescaling` & `MonteCarloBarostat` | Berendsen et al. (1987); Vega & Abascal (2011) |
| **T05** | Hydrodynamic Finite-Size Scaling of Self-Diffusion | Multi-box `step_many!`, `UnwrapFeature`, `GSDWriter` + `read_gsd_frame!`, `MSDObservable` | Yeh & Hummer (2004) |
| **T06** | Liquid–Vapor Surface Tension with `DispersionESP` (`LJPME`) | Dual-mesh `DispersionESP`, `tune_dispersion`, `:force_switch`, anisotropic pressure tensor | Vega & de Miguel (2007); Isele-Holder et al. (2012) |
| **T07** | Aqueous NaCl Electrolytes (0.5–5 M) | Multi-type `PairTable`, Lorentz–Berthelot mixing, `TypeSelection` per-species `MSDObservable` | Joung & Cheatham (2008, 2009) |
| **T08** | DNA / Polyelectrolyte Manning Counterion Condensation | High-charge rod, monovalent/divalent counterions, `net_charge=:background`, `FreezeGroup`, `C²-ESP` | Manning (1969); Deserno, Holm & May (2000) |
| **T09** | Confined Fluids in Slit Nanopores | Atomistic `FreezeGroup` walls, `:additive` `AbstractExternalPotential` (9–3 Steele wall), `FIRE` `minimize!`, anisotropic MSD | Snook & Henderson (1978); Magda et al. (1985) |
| **T10** | 2D Melting & the Hexatic Phase Transition | 2D `Box2`, `hex_random_2d`, `SoftRepulsive`/`WCA`, 2D `VirialObservable`, `CollisionObservable`, $\psi_6$ & $g_6(r)$ | Bernard & Krauth (2011); Kapfer & Krauth (2015) |
| **T11** | Active Matter (AOUP MIPS) & Two-Temperature Mixtures | `ActiveOrnsteinUhlenbeck` (`EulerHeun`, `OUSpectrum`), two-bath `Langevin`, `BathExchangeObservable` ($\dot{S}$) | Fodor et al. (2016); Grosberg & Joanny (2015) |
| **T12** | Entangled Polymer Melts & GSD Checkpoint Restarts | `FENEBondForce` + `WCA`, `CosineSquaredAngleForce`, `GSDWriter` + `ParticleSystem.from_gsd` restart | Kremer & Grest (1990) |
| **T13** | Alanine Dipeptide 4 fs HMR Ramachandran & Unit Invariance | Full bonded stack, 1–4 exceptions, `ConstraintClusters`, `FIRE`, `nm/kJ·mol⁻¹` vs `Å/kcal·mol⁻¹` | Hopkins et al. (2015); Prada-Gracia et al. (2009) |
| **T14** | Anisotropic Bilayer, Solvated `DHFR` & MLIP Bridge | Semi-isotropic `MonteCarloBarostat` (`scale=:molecules`), `LJPME`, 10 ns `DHFR`, `MACE`/`Orb` hybrid bridge | Wennberg et al. (2013); Bartók et al. (2018) |
