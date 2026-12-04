# Scientific Validation Tutorials

The `ParticleDynamics v1.2.0` tutorial suite contains 14 self-contained GPU validation studies (`T01` through `T14`), accompanied by 28 analysis figures, 14 path-traced Fresnel snapshots, and 10 trajectory movies. Each tutorial exercises a distinct subsystem of the package and compares block-averaged observables directly against published benchmarks.

No external datasets or cluster paths are required. Every script supports a fast smoke mode (`TUTORIAL_FAST=1`) as well as production defaults:

```bash
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl
```

## Trajectory Gallery

All snapshots and movies are path-traced directly from GPU GSD trajectories (`tutorials/_fresnel_studio.py`).

```@raw html
<div class="pd-gallery">
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t14_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T14</span><a href="./T14_bilayer_protein_npt">Lipid Bilayer LJPME &amp; 4 fs α-Helix</a><br>
      Semi-isotropic LJPME DMPC bilayer (15,872 atoms) and 4 fs HMR Ace–Ala₁₂–Nme.
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t13_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T13</span><a href="./T13_alanine_dipeptide_hmr">Alanine Dipeptide 4 fs HMR</a><br>
      β/PII ↔ αR transitions tracked on the 2D Ramachandran surface F(φ, ψ).
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t11_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T11</span><a href="./T11_active_matter_twot">Active AOUP MIPS &amp; Two-T WCA</a><br>
      Motility-induced phase separation and purely repulsive 2D WCA demixing.
    </div>
  </div>
  <div class="pd-gallery-item">
    <video autoplay loop muted playsinline controls preload="metadata">
      <source src="../assets/tutorials/t12_movie.mp4" type="video/mp4">
    </video>
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T12</span><a href="./T12_kremer_grest_polymers">Kremer–Grest Polymer Melts</a><br>
      7,000-bead melt (70 × 100) showing the Rouse-to-entanglement downturn g₁(t)/t¹ᐟ².
    </div>
  </div>
</div>

<div class="pd-gallery-strip">
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t06_snapshot.png" alt="T06 SPC/E liquid-vapor slab with dual-mesh LJPME">
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T06</span><a href="./T06_ljpme_surface_tension">LJPME Slab</a><br>
      SPC/E liquid–vapor surface tension.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t10_snapshot.png" alt="T10 2D melting hexatic coexistence snapshot">
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T10</span><a href="./T10_2d_melting_hexatic">2D Hexatic</a><br>
      4,096-disk melting &amp; orientational order.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t08_snapshot.png" alt="T08 DNA Manning counterion condensation snapshot">
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T08</span><a href="./T08_dna_manning_condensation">Manning DNA</a><br>
      Monovalent vs. divalent counterion sheaths.
    </div>
  </div>
  <div class="pd-gallery-item">
    <img src="../assets/tutorials/t09_snapshot.png" alt="T09 Slit nanopore confinement snapshot">
    <div class="pd-gallery-meta">
      <span class="pd-gallery-code">T09</span><a href="./T09_slit_nanopore_confinement">Slit Nanopore</a><br>
      Oscillatory layering between FCC(100) walls.
    </div>
  </div>
</div>
```

## Curriculum

| # | Tutorial | Key Features | Reference | Validation Summary |
|---|---|---|---|---|
| **[T01](T01_lj_eos_transport.md)** | Lennard-Jones EOS & Transport | `LennardJones`, `:ell` NVE, `VirialObservable`, `VACFObservable`, `MSDObservable` | Johnson et al. (1993); Meier et al. (2004); Thol et al. (2015, 2016) | Tail-corrected ``U^*`` within `0.23%` and ``\lvert\Delta P^*\rvert \le 0.015`` vs. MBWR; Einstein & GK ``D^*`` within Meier et al. bounds |
| **[T02](T02_thermostat_accuracy.md)** | Canonical Thermostat Accuracy | `BAOAB`, `BAOABFast`, `CSVR`, `NoseHooverChain`, `BathExchangeObservable` | Leimkuhler & Matthews (2013); Bussi et al. (2007) | At ``\Delta t=0.02``: `BAOAB`/`CSVR` ``\Delta\langle U/N\rangle`` within ``\le 1.1\sigma`` of zero vs. `NHC` ``+0.0247\pm 0.0036`` (`+6.9σ`) |
| **[T03](T03_jarzynski_free_energy.md)** | Jarzynski Work & PMF | GPU-capturable `AbstractExternalPotential`, `262k`-trajectory batching | Jarzynski (1997); Hummer & Szabo (2001); Sivak et al. (2013) | ``\Delta F = -2.559\,k_B T`` recovered within ``\le 1.2\sigma`` (`0.004–0.035 k_B T`); PMF `RMSE = 0.010 k_B T` |
| **[T04](T04_rigid_water_spce_tip3p.md)** | Rigid Water: SPC/E vs TIP3P | `ClusterPairList` (`:fixed64`), `C²-ESP` + `CompactFFT`, `:df64` `SETTLE`, C-rescale & MC barostats | Berendsen et al. (1987); Vega & Abascal (2011) | Truncated ``r_c=1.2`` nm: SPC/E ``\rho=0.9938\pm 0.0005``, ``\varepsilon_0=66\pm 3`` vs. TIP3P ``\rho=0.9786\pm 0.0003``, ``\varepsilon_0=94\pm 7``; barostat ``\Delta\rho/\rho = -0.009\pm 0.062\%`` |
| **[T05](T05_yeh_hummer_diffusion.md)** | Yeh–Hummer Finite-Size Diffusion | Multi-box `step_many!`, `Float64` `UnwrapFeature`, `GSDWriter(write_unwrapped=true)` | Yeh & Hummer (2004); González & Abascal (2010); Tazi et al. (2012) | TIP3P ``D_0=6.07\pm 0.04`` (`0.55σ` vs. YH), ``\eta=0.299\pm 0.017``; SPC/E ``D_0=2.78\pm 0.04``, ``\eta=0.738\pm 0.075`` (`0.12σ` vs. G&A) |
| **[T06](T06_ljpme_surface_tension.md)** | LJPME Liquid–Vapor Surface Tension | Dual-mesh `DispersionESP`, `tune_dispersion`, `:force_switch`, `:potential_switch`, slab `PressureObservable` | Vega & de Miguel (2007); Isele-Holder et al. (2012); Janeček (2006) | Cutoff-consistent SPC/E ``\gamma=62.4\pm 1.1\text{ mN/m}`` (``\Delta=-0.01\pm 1.50``, `0.01σ`) vs. `-7.54 ± 1.41 mN/m` (`5.4σ`) truncated bias |
| **[T07](T07_nacl_electrolytes.md)** | Aqueous NaCl Electrolytes (0–5 m) | Multi-type `PairTable`, Lorentz–Berthelot mixing, per-species `TypeSelection` MSD | Joung & Cheatham (2008, 2009); Nezbeda et al. (2016); Chambers et al. (1956) | `Na–O` `0.238 nm` (`CN=5.8`), `Cl–O` `0.313 nm` (`CN=7.1–7.2`); ``V_\phi`` & metastability audited (`5 m` supersaturated); ``H_R^{-1}=0.70\pm 0.09`` |
| **[T08](T08_dna_manning_condensation.md)** | Polyelectrolyte Manning Condensation | Frozen charged rod, `FreezeGroup`, monovalent & divalent WCA counterions, `net_charge=:background`, `C²-ESP` | Manning (1969); Deserno, Holm & May (2000) | ``z=+1`` ``P(R_M)=0.7643\pm 0.0009`` (with ``-0.0156\pm 0.0013`` WCA contact depletion); ``z=+2`` ``+0.1043\pm 0.0015`` correlation over-condensation |
| **[T09](T09_slit_nanopore_confinement.md)** | Confined Fluids in Slit Nanopores | Atomistic `FreezeGroup` walls, `:additive` `AbstractExternalPotential` (Steele 9–3), selective `FIRE`, anisotropic MSD | Snook & Henderson (1978); Magda et al. (1985) | Oscillatory ``\rho(z)`` & ``P_{zz}(H)`` (``\bar{\lambda}=0.92\pm 0.05\,\sigma``); ``D_\parallel(3\sigma)/D_{\text{bulk}}=0.676\pm 0.030`` (`-9.7σ`) |
| **[T10](T10_2d_melting_hexatic.md)** | 2D Melting & Hexatic Crossover | 2D `PeriodicBox`, `hex_sites_in_box_2d`, 2D `WCA` + custom GPU `r⁻¹²`, `CollisionObservable`, ``\psi_6`` & ``g_6(r)`` | Bernard & Krauth (2011); Kapfer & Krauth (2015) | ``N=4{,}096`` EOS coexistence slope collapse (``-0.10\pm 0.06``); liquid ``\to`` crossover ``\to`` solid & ``r^{-12}`` progression |
| **[T11](T11_active_matter_twot.md)** | Active AOUP MIPS & Two-T WCA | `ActiveOrnsteinUhlenbeck` (`EulerHeun`, `OUSpectrum`), two-bath `Langevin`, `WCA`, `BathExchangeObservable` | Fodor et al. (2016); Martin et al. (2021); Weber, Weber & Frey (2016) | AOUP MIPS (`BC = 0.718`, non-monotonic ``\dot{s}_{\text{Fodor}}`` + ``\Delta t/2`` check); 2D WCA demixing (``f_{\text{like}}=0.5006\to 0.6500``, `37/37` PASS) |
| **[T12](T12_kremer_grest_polymers.md)** | Kremer–Grest Polymer Melts | `FENEBondForce` + `WCA`, `CosineSquaredAngleForce`, `Float64` MSD, `GSDWriter` + `ParticleSystem.from_gsd` restart | Kremer & Grest (1990); Auhl et al. (2003); Hsu & Kremer (2016) | ``70\times 100`` (`7,000` beads): ``C_\infty=1.806\pm 0.037``, entanglement slowing ``\alpha_{\min}=0.362\pm 0.005`` (`Z≈1.15`); GSD reload `0.0` |
| **[T13](T13_alanine_dipeptide_hmr.md)** | Alanine Dipeptide 4 fs HMR | AMBER bonded stack, 1–4 `scaled_pairs`, `:df64` `ConstraintClusters` + `apply_hmr`, `FIRE`, `nm/kJ` vs. `Å/kcal` | Hopkins et al. (2015); Prada-Gracia et al. (2009); Vymětal & Vondrášek (2010) | `12,355 steps/s` (`1.62×` HMR time rate), ``\Delta\Delta F(\alpha_R-P_{II}) = -0.13 \pm 0.89\text{ kJ/mol}`` (`0.15σ`), ``\Delta\rho`` `1.13σ`; F64 unit audit `≤ 2.61e-15` |
| **[T14](T14_bilayer_protein_npt.md)** | Semi-Isotropic LJPME Bilayer & Helix | `MonteCarloBarostat(:semiisotropic, scale=:molecules)`, `dispersion_from_gsd`, `4 fs` HMR `Ace–Ala₁₂–Nme` + GSD restart | Wennberg et al. (2013, 2015); Yu et al. (2021); Hopkins et al. (2015) | Trunc. LJ `+5.8%` (`13.7σ`) ``A_L`` bias vs. `LJPME` (`5.6×` cutoff suppression); `8,681 steps/s` (`1.66×` HMR time rate) helix with ``\Delta\rho`` `0.21σ` |

## Rendering Snapshots & Movies

The Fresnel visualization scripts take explicit CLI paths and reproduce every image and video in this section:

```bash
conda env create -f tutorials/fresnel_environment.yml
conda activate pd-fresnel

# Path-traced snapshots (samples=48)
python tutorials/render_snapshots.py \
  --media-dir /path/to/trajectories \
  --p2-root /path/to/tutorial-outputs \
  --out-dir docs/src/assets/tutorials \
  --targets all --samples 48

# 1280×720 H.264 validation movies (24 fps)
python tutorials/render_movies.py \
  --media-dir /path/to/trajectories \
  --p2-root /path/to/tutorial-outputs \
  --out-dir docs/src/assets/tutorials \
  --targets all --samples 16 --fps 24
```
