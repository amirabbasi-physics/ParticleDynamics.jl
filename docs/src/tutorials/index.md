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
      <a href="./T11_active_matter_twot">T11: Active AOUP MIPS &amp; Weber Two-T WCA</a>
      <span class="pd-badge-movie">Movie</span><br>
      Overdamped AOUP motility-induced phase separation and purely repulsive 2D WCA hot–cold demixing with live order parameters.
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t12_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <a href="./T12_kremer_grest_polymers">T12: Kremer–Grest Polymer Melts</a>
      <span class="pd-badge-movie">Movie</span><br>
      7,000-bead polymer melt (70 chains × N = 100) showing live Rouse → entanglement-onset slowing g₁(t)/t¹ᐟ².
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
      <a href="./T10_2d_melting_hexatic">T10: 2D Melting &amp; Hexatic Crossover</a>
      <span class="pd-badge-movie">Movie</span><br>
      4,096-disk 2D phase progression colored by local orientational order arg(ψ₆) across liquid, coexistence, crossover, and solid.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t08_snapshot.png" alt="T08 DNA Manning counterion condensation snapshot">
    <div class="pd-gallery-meta">
      <a href="./T08_dna_manning_condensation">T08: Polyelectrolyte Manning Condensation</a>
      <span class="pd-badge-movie">Movie</span><br>
      Side-by-side monovalent (z = +1) vs. divalent (z = +2) WCA counterion sheaths around a frozen DNA-like cylindrical rod (ξ = 4.2).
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
| **[T01](T01_lj_eos_transport.md)** | Equation of State & Transport of the Lennard-Jones Fluid | Snapshot | `Workflow`, `LennardJones`, `:ell` NVE, `VirialObservable`, `VACFObservable`, `MSDObservable` | Johnson et al. (1993); Meier et al. (2004); Thol et al. (2015, 2016) | Tail-corrected ``U^*`` within `0.23%` and ``\lvert\Delta P^*\rvert \le 0.015`` vs. MBWR; Einstein & GK ``D^*`` within Meier et al. bounds |
| **[T02](T02_thermostat_accuracy.md)** | Canonical Thermostat Accuracy (`BAOAB`, `CSVR`, `NHC`) | Snapshot | `BAOAB`, `BAOABFast`, `CSVR`, `NoseHooverChain`, `InMemoryWriter`, `BathExchangeObservable` | Leimkuhler & Matthews (2013); Bussi et al. (2007) | At ``\Delta t=0.02``: `BAOAB`/`CSVR` ``\Delta\langle U/N\rangle`` consistent with zero (`≤ 1.1σ`) vs. `NHC` ``+0.0247\pm 0.0036`` (`+6.9σ`, ``c_{v,\text{conf}}\Delta T``) |
| **[T03](T03_jarzynski_free_energy.md)** | Nonequilibrium Work & Free Energy via Jarzynski Equality | Snapshot | GPU-capturable `AbstractExternalPotential`, `262k`-trajectory batching, `dU`/`dq` | Jarzynski (1997); Hummer & Szabo (2001); Sivak et al. (2013) | ``\Delta F = -2.559\,k_B T`` recovered within ``\le 1.2\sigma`` (`0.004–0.035 k_B T`); PMF `RMSE = 0.010 k_B T` |
| **[T04](T04_rigid_water_spce_tip3p.md)** | Rigid Water Benchmark: SPC/E vs TIP3P | Movie + Snapshot | `ClusterPairList` (`:fixed64`), `C²-ESP` + `CompactFFT`, `SETTLE`, `StochasticCellRescaling` & `MonteCarloBarostat` | Berendsen et al. (1987); Vega & Abascal (2011) | Truncated ``r_c=1.2`` nm: SPC/E ``\rho=0.9938\pm 0.0005``, ``\varepsilon_0=66\pm 3`` vs. TIP3P ``\rho=0.9786\pm 0.0003``, ``\varepsilon_0=94\pm 7``; barostat ``\Delta\rho/\rho = -0.009\pm 0.062\%`` |
| **[T05](T05_yeh_hummer_diffusion.md)** | Hydrodynamic Finite-Size Scaling of Self-Diffusion | Snapshot | Multi-box `step_many!`, `UnwrapFeature`, `GSDWriter(write_unwrapped=true)` + `read_gsd_frame!`, `MSDObservable` | Yeh & Hummer (2004); González & Abascal (2010); Tazi et al. (2012) | TIP3P ``D_0=6.07\pm 0.04`` (`0.55σ` vs. YH), ``\eta=0.299\pm 0.017``; SPC/E ``D_0=2.78\pm 0.04``, ``\eta=0.738\pm 0.075`` (`0.12σ` vs. G&A) |
| **[T06](T06_ljpme_surface_tension.md)** | Liquid–Vapor Surface Tension with `DispersionESP` (`LJPME`) | Movie + Snapshot | Dual-mesh `DispersionESP`, `tune_dispersion`, `:force_switch`, `:potential_switch`, slab `PressureObservable` | Vega & de Miguel (2007); Isele-Holder et al. (2012); Janeček (2006) | Cutoff-consistent SPC/E ``\gamma=62.4\pm 1.1\text{ mN/m}`` (``\Delta=-0.01\pm 1.50``, `0.01σ`) vs. `-7.54 ± 1.41 mN/m` (`5.4σ`) truncated bias |
| **[T07](T07_nacl_electrolytes.md)** | Aqueous NaCl Electrolytes (0–5 m) | Movie + Snapshot | Multi-type `PairTable`, Lorentz–Berthelot mixing, `TypeSelection` per-species `MSDObservable` | Joung & Cheatham (2008, 2009); Nezbeda et al. (2016); Chambers et al. (1956) | `Na–O` `0.238 nm` (`CN=5.8`), `Cl–O` `0.313 nm` (`CN=7.1–7.2`); ``V_\phi`` & metastability audited (`5 m` supersaturated); ``H_R^{-1}=0.70\pm 0.09`` |
| **[T08](T08_dna_manning_condensation.md)** | Polyelectrolyte Manning Counterion Condensation (Primitive Model) | Movie + Snapshot | High-charge rod, `FreezeGroup`, monovalent & divalent WCA counterions, `net_charge=:background`, `C²-ESP` | Manning (1969); Deserno, Holm & May (2000) | ``z=+1`` ``P(R_M)=0.7643\pm 0.0009`` (with ``-0.0156\pm 0.0013`` WCA contact depletion); ``z=+2`` ``+0.1043\pm 0.0015`` correlation over-condensation |
| **[T09](T09_slit_nanopore_confinement.md)** | Confined Fluids in Slit Nanopores | Movie + Snapshot | Atomistic `FreezeGroup` walls, `:additive` `AbstractExternalPotential` (Steele 9–3), selective `FIRE`, anisotropic MSD | Snook & Henderson (1978); Magda et al. (1985) | Oscillatory ``\rho(z)`` & ``P_{zz}(H)`` (``\bar{\lambda}=0.92\pm 0.05\,\sigma``); ``D_\parallel(3\sigma)/D_{\text{bulk}}=0.676\pm 0.030`` (`-9.7σ`) |
| **[T10](T10_2d_melting_hexatic.md)** | 2D Melting & Finite-Size Hexatic Crossover | Movie + Snapshot | 2D `PeriodicBox`, `hex_sites_in_box_2d`, 2D `WCA` + custom GPU `r⁻¹²`, `CollisionObservable`, ``\psi_6`` & ``g_6(r)`` | Bernard & Krauth (2011); Kapfer & Krauth (2015) | ``N=4{,}096`` EOS coexistence slope collapse (``-0.10\pm 0.06``); liquid ``\to`` crossover ``\to`` solid & ``r^{-12}`` progression |
| **[T11](T11_active_matter_twot.md)** | Active Matter (AOUP MIPS) & Two-Temperature WCA Mixtures | Movie + Snapshot | `ActiveOrnsteinUhlenbeck` (`EulerHeun`, `OUSpectrum`), two-bath `Langevin`, `WCA`, `BathExchangeObservable`, GSD restart | Fodor et al. (2016); Martin et al. (2021); Weber, Weber & Frey (2016) | AOUP MIPS (`BC = 0.718`, non-monotonic ``\dot{s}_{\text{Fodor}}`` + ``\Delta t/2`` check); purely repulsive 2D WCA demixing (``f_{\text{like}}=0.5006\to 0.6500``, `37/37` physics PASS) |
| **[T12](T12_kremer_grest_polymers.md)** | Kremer–Grest Polymer Melts & GSD Checkpoint Restarts | Movie + Snapshot | `FENEBondForce` + `WCA`, `CosineSquaredAngleForce`, `GSDWriter` + `ParticleSystem.from_gsd` restart | Kremer & Grest (1990); Auhl et al. (2003); Hsu & Kremer (2016) | ``70\times 100`` (`7,000` beads): ``C_\infty=1.806\pm 0.037``, entanglement-onset slowing ``\alpha_{\min}=0.362\pm 0.005`` (`Z≈1.15`); GSD reload `0.0` |
| **[T13](T13_alanine_dipeptide_hmr.md)** | Alanine Dipeptide 4 fs HMR Ramachandran & Unit Invariance | Movie + Snapshot | Full AMBER bonded stack, 1–4 `scaled_pairs`, `ConstraintClusters` + `apply_hmr`, `FIRE`, `friction_rate`, `nm/kJ` vs. `Å/kcal` | Hopkins et al. (2015); Prada-Gracia et al. (2009); Vymětal & Vondrášek (2010) | `4,270 ns/day` (`1.62×` HMR), ``\Delta\Delta F(\alpha_R-P_{II}) = -0.13 \pm 0.89\text{ kJ/mol}`` (`0.15σ`), ``\Delta\rho`` `1.13σ`; F64 unit audit `≤ 2.61e-15` |
| **[T14](T14_bilayer_protein_npt.md)** | Semi-Isotropic `LJPME` Bilayer & Solvated ``\alpha``-Helix Protein | Movie + Snapshot | `MonteCarloBarostat(:semiisotropic, scale=:molecules)`, `dispersion_from_gsd`, `friction_rate`, `4 fs` HMR `Ace–Ala₁₂–Nme` + GSD restart | Wennberg et al. (2013, 2015); Yu et al. (2021); Hopkins et al. (2015) | Trunc. LJ `+5.8%` (`13.7σ`) ``A_L`` bias vs. `LJPME` (`5.6×` cutoff suppression); `3,000 ns/day` (`1.66×`) helix with ``\Delta\rho`` `0.21σ` |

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
