# Scientific Validation Tutorials

The `ParticleDynamics v1.0.0` tutorial curriculum consists of **14 progressive,
self-contained GPU tutorials** (`tutorials/T01_*` through `tutorials/T14_*`),
backed by **28 publication-grade validation figures**, **14 path-traced studio
Fresnel snapshots**, and **10 live trajectory dashboard movies**. Each tutorial
introduces a distinct part of the package API and quantitatively reproduces a
classic result from the computational physics and chemistry literature with
block-averaged error bars.

Every tutorial requires zero external datasets or cluster paths and supports both
a fast GPU smoke mode (`TUTORIAL_FAST=1`) and full production defaults:

```bash
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl
```

## Fresnel Studio Visual Gallery

All snapshots and looping dashboard movies are path-traced directly from GPU
GSD trajectories using the shared studio Fresnel pipeline
(`tutorials/_fresnel_studio.py`, `fresnel.light.lightbox()` soft studio lighting
on `#f7f9fc` with rough tactile spheres and minimum-image bond cylinders):

```@raw html
<div class="pd-gallery">
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t14_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <a href="./T14_bilayer_protein_npt">T14: Lipid Bilayer LJPME &amp; 4 fs α-Helix</a>
      <span class="pd-badge-movie">Movie</span><br>
      Semiisotropic LJPME bilayer (15,872 atoms) and 4 fs HMR Ace–Ala₁₂–Nme with live area-per-lipid &amp; backbone RMSD.
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t13_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <a href="./T13_alanine_dipeptide_hmr">T13: Alanine Dipeptide 4 fs HMR</a>
      <span class="pd-badge-movie">Movie</span><br>
      Live β/PII ↔ αR conformational transitions tracked directly on the 2D Ramachandran free-energy landscape F(φ, ψ).
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t11_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <a href="./T11_active_matter_twot">T11: Active AOUP MIPS &amp; Weber Two-T</a>
      <span class="pd-badge-movie">Movie</span><br>
      Split active motility-induced phase separation and hot–cold two-temperature hexatic demixing with live order parameters.
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t12_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <a href="./T12_kremer_grest_polymers">T12: Entangled Kremer–Grest Melts</a>
      <span class="pd-badge-movie">Movie</span><br>
      8,000-bead entangled polymer melt (N = 100) showing live Rouse → reptation downturn g₁(t)/t¹ᐟ².
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t06_snapshot.png" alt="T06 SPC/E liquid-vapor slab with dual-mesh LJPME">
    <div class="pd-gallery-meta">
      <a href="./T06_ljpme_surface_tension">T06: LJPME Liquid–Vapor Slab</a>
      <span class="pd-badge-movie">Movie</span><br>
      1,000 rigid SPC/E waters in a 3.2 × 3.2 × 9.6 nm³ box with Gibbs capillary interfaces highlighted.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t10_snapshot.png" alt="T10 2D melting hexatic coexistence snapshot">
    <div class="pd-gallery-meta">
      <a href="./T10_2d_melting_hexatic">T10: 2D Melting &amp; Hexatic Phase</a>
      <span class="pd-badge-movie">Movie</span><br>
      16,384-disk 2D phase progression colored by local orientational order arg(ψ₆) across liquid, coexistence, hexatic, and solid.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t08_snapshot.png" alt="T08 DNA Manning counterion condensation snapshot">
    <div class="pd-gallery-meta">
      <a href="./T08_dna_manning_condensation">T08: DNA Manning Condensation</a>
      <span class="pd-badge-movie">Movie</span><br>
      Side-by-side monovalent Na⁺ vs. divalent Mg²⁺ counterion sheaths condensing onto a frozen B-DNA rod.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t09_snapshot.png" alt="T09 Slit nanopore confinement snapshot">
    <div class="pd-gallery-meta">
      <a href="./T09_slit_nanopore_confinement">T09: Slit Nanopore Layering</a>
      <span class="pd-badge-movie">Movie</span><br>
      Oscillatory solvation layers confined between frozen atomistic FCC(100) crystalline walls.
    </div>
  </div>
</div>
```

## Curriculum Overview

| # | Tutorial | Visuals | Key Features Introduced | Reference Literature | Headline Validation |
|---|---|---|---|---|---|
| **[T01](T01_lj_eos_transport.md)** | Equation of State & Transport of the Lennard-Jones Fluid | Snapshot | `Workflow`, `LennardJones`, `:ell` NVE, `VirialObservable`, `VACFObservable`, `MSDObservable` | Johnson et al. (1993); Meier et al. (2004) | MBWR EOS within `0.04–1.0%`; Einstein vs. Green–Kubo ``D^*`` parity `0.03%` |
| **[T02](T02_thermostat_accuracy.md)** | Canonical Thermostat Accuracy (`BAOAB`, `CSVR`, `NHC`) | Snapshot | `BAOAB`, `BAOABFast`, `CSVR`, `NoseHooverChain`, `InMemoryWriter`, `BathExchangeObservable` | Leimkuhler & Matthews (2013); Bussi et al. (2007) | `13.6×` smaller `BAOAB` bias at ``\Delta t=0.02``; `CSVR` ``\langle K\rangle/K_{\text{can}}=1.0002`` |
| **[T03](T03_jarzynski_free_energy.md)** | Nonequilibrium Work & Free Energy via Jarzynski Equality | Snapshot | GPU-capturable `AbstractExternalPotential`, `262k`-trajectory batching, `dU`/`dq` | Jarzynski (1997); Hummer & Szabo (2001) | ``\Delta F = -2.559\,k_B T`` recovered to `0.004–0.035 k_B T`; PMF `RMSE = 0.010 k_B T` |
| **[T04](T04_rigid_water_spce_tip3p.md)** | Rigid Water Benchmark: SPC/E vs TIP3P | Movie + Snapshot | `ClusterPairList` (`:fixed64`), `C²-ESP` + `CompactFFT`, `SETTLE`, `StochasticCellRescaling` & `MonteCarloBarostat` | Berendsen et al. (1987); Vega & Abascal (2011) | SPC/E ``\rho=0.994``, ``\varepsilon_0=66\pm 3`` vs. TIP3P ``\rho=0.979``, ``\varepsilon_0=94\pm 7``; barostat parity `0.01%` |
| **[T05](T05_yeh_hummer_diffusion.md)** | Hydrodynamic Finite-Size Scaling of Self-Diffusion | Snapshot | Multi-box `step_many!`, `UnwrapFeature`, `GSDWriter(write_unwrapped=true)` + `read_gsd_frame!`, `MSDObservable` | Yeh & Hummer (2004) | SPC/E ``D_0=2.78\pm 0.04`` (`+0.9%`), ``\eta=0.738`` (`+1.2%`), ``R^2=0.983``; GSD parity `1.35e-9 nm²` |
| **[T06](T06_ljpme_surface_tension.md)** | Liquid–Vapor Surface Tension with `DispersionESP` (`LJPME`) | Movie + Snapshot | Dual-mesh `DispersionESP`, `tune_dispersion`, `:force_switch`, `:potential_switch`, slab `PressureObservable` | Vega & de Miguel (2007); Isele-Holder et al. (2012) | Cutoff-independent SPC/E ``\gamma=62.37\text{–}62.38\text{ mN/m}`` vs. `-12.1%` truncated bias |
| **[T07](T07_nacl_electrolytes.md)** | Aqueous NaCl Electrolytes (0.5–5 m) | Movie + Snapshot | Multi-type `PairTable`, Lorentz–Berthelot mixing, `TypeSelection` per-species `MSDObservable` | Joung & Cheatham (2008, 2009) | `0–5 m` density within `0.80%` of exp.; `Na–O` `0.238 nm`, `Cl–O` `0.313 nm`, zero precipitation |
| **[T08](T08_dna_manning_condensation.md)** | DNA / Polyelectrolyte Manning Counterion Condensation | Movie + Snapshot | High-charge rod, `FreezeGroup`, monovalent & divalent counterions, `net_charge=:background`, `C²-ESP` | Manning (1969); Deserno, Holm & May (2000) | ``z=+1`` ``P(R_M)=0.764`` vs. PB `0.762`; ``z=+2`` `+0.145` correlation over-condensation |
| **[T09](T09_slit_nanopore_confinement.md)** | Confined Fluids in Slit Nanopores | Movie + Snapshot | Atomistic `FreezeGroup` walls, `:additive` `AbstractExternalPotential` (Steele 9–3), selective `FIRE`, anisotropic MSD | Snook & Henderson (1978); Magda et al. (1985) | Oscillatory ``\rho(z)`` & ``P_{zz}(H)`` (``\bar{\lambda}=0.92\,\sigma``); `-46%` corrugation drag |
| **[T10](T10_2d_melting_hexatic.md)** | 2D Melting & the Hexatic Phase Transition | Movie + Snapshot | 2D `PeriodicBox`, `hex_sites_in_box_2d`, 2D `WCA` + custom GPU `r⁻¹²`, `CollisionObservable`, ``\psi_6`` & ``g_6(r)`` | Bernard & Krauth (2011); Kapfer & Krauth (2015) | `6σ` Mayer–Wood coexistence loop; liquid ``\to`` hexatic (``\eta_6 \le 1/4``) ``\to`` solid |
| **[T11](T11_active_matter_twot.md)** | Active Matter (AOUP MIPS) & Two-Temperature Mixtures | Movie + Snapshot | `ActiveOrnsteinUhlenbeck` (`EulerHeun`, `OUSpectrum`), two-bath `Langevin`, `BathExchangeObservable`, GSD restart | Fodor et al. (2016); Weber, Weber & Frey (2016) | AOUP MIPS (`BC = 0.72`) + `5×10⁵×` EPR growth; Weber hot–cold hexatic demixing (`91σ`) |
| **[T12](T12_kremer_grest_polymers.md)** | Entangled Polymer Melts & GSD Checkpoint Restarts | Movie + Snapshot | `FENEBondForce` + `WCA`, `CosineSquaredAngleForce`, `GSDWriter` + `ParticleSystem.from_gsd` restart | Kremer & Grest (1990); Auhl et al. (2003) | ``N=100`` Rouse ``\to`` reptation (``\tau_e=3{,}230\,\tau``, ``C_\infty=1.81``); bitwise `0.0` GSD restart |
| **[T13](T13_alanine_dipeptide_hmr.md)** | Alanine Dipeptide 4 fs HMR Ramachandran & Unit Invariance | Movie + Snapshot | Full AMBER bonded stack, 1–4 `scaled_pairs`, `ConstraintClusters` + `apply_hmr`, `FIRE`, `nm/kJ` vs. `Å/kcal` | Hopkins et al. (2015); Prada-Gracia et al. (2009) | `4,535 ns/day` (`1.71×` HMR), ``\vert \Delta\Delta F\vert =0.045\text{ kcal/mol}``; F64 unit parity `≤ 5e-15` |
| **[T14](T14_bilayer_protein_npt.md)** | Semi-Isotropic `LJPME` Bilayer & Solvated ``\alpha``-Helix Protein | Movie + Snapshot | `MonteCarloBarostat(:semiisotropic, scale=:molecules)`, `dispersion_from_gsd`, `4 fs` HMR `Ace–Ala₁₂–Nme` + GSD restart | Wennberg et al. (2013); Hopkins et al. (2015) | Trunc. LJ `+10.4%` (`25σ`) ``A_L`` bias vs. `LJPME`; `2,992 ns/day` helix stability (`dXH=2.4e-7 nm`) |

## Re-Rendering Fresnel Snapshots & Movies

The visualization pipeline is fully reproducible and takes explicit CLI paths
with zero hardcoded cluster locations:

```bash
conda env create -f tutorials/fresnel_environment.yml
conda activate pd-fresnel

# Render high-resolution path-traced studio snapshots (samples=48)
python tutorials/render_snapshots.py \
  --media-dir /path/to/trajectories \
  --p2-root /path/to/tutorial-outputs \
  --out-dir docs/src/assets/tutorials \
  --targets all --samples 48

# Render 1280×720 H.264 live validation dashboard movies (24 fps)
python tutorials/render_movies.py \
  --media-dir /path/to/trajectories \
  --p2-root /path/to/tutorial-outputs \
  --out-dir docs/src/assets/tutorials \
  --targets all --samples 16 --fps 24
```
