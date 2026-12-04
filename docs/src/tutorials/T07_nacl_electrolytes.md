# Tutorial T07: Aqueous NaCl Electrolytes (0–5 m)

**Scripts:** `tutorials/T07_nacl_electrolytes/run.jl` · `tutorials/T07_nacl_electrolytes/analyze.jl` · `tutorials/T07_nacl_electrolytes/plot.py`

Concentrated aqueous electrolytes test both nonbonded force-field balance and multi-species GPU molecular dynamics. Older biomolecular monovalent ion parameters routinely suffered from rapid artificial salt clustering well below the experimental NaCl solubility limit (``6.15\,\text{m}`` at ``298.15\,\text{K}``). **Joung & Cheatham (2008, 2009)** parameterized water-model-specific alkali-halide Lennard-Jones models against hydration free energies, crystal lattice energies, and lattice constants, improving hydration-shell geometry and delaying premature aggregation. At the same time, direct thermodynamic solubility studies (**Joung & Cheatham 2009**; **Nezbeda, Moučka & Smith 2016**) established that the equilibrium solubility of the Joung–Cheatham SPC/E NaCl model is ``\approx 3.6\text{–}3.7\,\text{mol/kg}``, so ``5.0\,\text{m}`` solutions are **supersaturated (metastable)** with respect to the crystal phase, and short nanosecond MD runs probe metastable liquid structure and transport rather than thermodynamic solubility.

This tutorial runs a **Joung & Cheatham (2008, 2009)** aqueous NaCl concentration sweep in SPC/E water across four molalities (``0\,\text{m}``, ``1.0\,\text{m}``, ``3.0\,\text{m}``, and ``5.0\,\text{m}`` at ``298.15\,\text{K}`` and ``1\,\text{bar}``) while exercising six `ParticleDynamics v1.2.0` capabilities on the GPU:

1. **Multi-type [`PairTable`](@ref) with automatic Lorentz–Berthelot mixing and active LJ type compaction:** Declaring 4 atom types (`:OW`, `:HW`, `:Na`, `:Cl`) with per-type ``(\sigma, \varepsilon)`` vectors forms arithmetic/geometric pair matrices and compacts zero-LJ hydrogens (`:HW`, ``\varepsilon_{\mathrm{HW}} = 0``) out of the GPU pair kernel (`4 types -> 3 active LJ types`).
2. **Deterministic [`ClusterPairList`](@ref) (`force_accumulation=:fixed64`):** 8×8 tile Newton-3 traversal in `Float32` with 64-bit fixed-point associative slot force accumulation (`2⁻³⁰` resolution).
3. **Smooth ``C^2``-continuous [`ESP`](@ref) (`continuity=:c2`) + `CompactFFT`:** Prolate-spheroidal Ewald splitting whose real-space force and curvature vanish at ``r_c = 1.00\,\text{nm}``, paired with intramolecular exclusions via `Topology(exclusions=...)`.
4. **Double-float [`RigidWaterConstraint`](@ref) (`settle_mode=:df64`):** Analytic `SETTLE` / `RATTLE` rigid SPC/E water geometry at ``\Delta t = 2\,\text{fs}`` (`max|Δr| <= 1.49e-7 nm` in `Float32`).
5. **GPU-resident [`StochasticCellRescaling`](@ref) (`DeviceCRescale`):** Zero-sync NPT density equilibration with molecular virials, rigid water COM volume scaling, and a `Float64` shadow box in `v1.2.0` (`8,626–8,880 steps/s`, `~1,500 ns/day` on a single RTX A5000).
6. **Per-species [`TypeSelection`](@ref) [`MSDObservable`](@ref) + [`GSDWriter`](@ref) (`write_unwrapped=true`):** Simultaneous GPU self-diffusion for `OW`, `Na+`, and `Cl-` backed by `Float64` unwrapped tracking in `v1.2.0`, cross-checked against unwrapped GSD trajectories for multi-origin diffusion, partial RDFs, Nernst–Einstein conductivity ``\sigma_{\mathrm{NE}}``, and collective Einstein–Helfand conductivity ``\sigma_{\mathrm{EH}}``.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t07_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T07):</strong> Concentrated 5 m aqueous Joung–Cheatham NaCl brine (3,180 atoms, amber Na⁺, emerald Cl⁻, highlighted first hydration shells) with live ion–oxygen RDFs g(r) and per-species ionic MSDs showing D(Cl⁻) &gt; D(Na⁺) and metastable dispersed ions over the 800 ps NVT window (<code>tutorials/render_movies.py --targets T07</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of 5 m aqueous NaCl brine with hydration shells](../assets/tutorials/t07_snapshot.png)

---

## Running the Tutorial

All scripts live in `tutorials/T07_nacl_electrolytes/`:

```bash
# Quick GPU smoke verification (216 H2O, rc = 0.80 nm)
TUTORIAL_FAST=1 julia --project tutorials/T07_nacl_electrolytes/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T07_nacl_electrolytes/analyze.jl

# Full production validation (1000 H2O, rc = 1.00 nm, 300 ps NPT + 500-800 ps NVT)
julia --project tutorials/T07_nacl_electrolytes/run.jl
julia --project tutorials/T07_nacl_electrolytes/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T07_nacl_electrolytes/plot.py
```

---

## 1. Physical Model & Force Field

All simulations use standard biomolecular units (``\text{nm}``, ``\text{kJ}\cdot\text{mol}^{-1}``, ``\text{ps}``, ``\text{amu}``, ``e``), with Boltzmann constant ``k_B = 8.3144626 \times 10^{-3}\,\text{kJ}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}`` (``k_B T = 2.47896\,\text{kJ}\cdot\text{mol}^{-1}`` at ``298.15\,\text{K}``), Coulomb prefactor ``f = e^2 N_A / (4\pi\varepsilon_0) = 138.935458\,\text{kJ}\cdot\text{nm}\cdot\text{mol}^{-1}\cdot e^{-2}``, and pressure conversion ``1\,\text{bar} = 0.0602214\,\text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-3}``.

### SPC/E Water + Joung & Cheatham (2008) NaCl Parameters

| Species | Mass (``\text{amu}``) | Charge ``q`` (``e``) | ``\sigma`` (``\text{nm}``) | ``\varepsilon`` (``\text{kJ}\cdot\text{mol}^{-1}``) | Notes |
|---|---:|---:|---:|---:|---|
| `OW` | ``15.9994`` | ``-0.8476`` | ``0.316557`` | ``0.650194`` | Rigid SPC/E (``r_{\mathrm{OH}} = 0.10\,\text{nm}``, ``\theta_{\mathrm{HOH}} = 109.47^\circ``, ``r_{\mathrm{HH}} = 0.163298\,\text{nm}``) |
| `HW` | ``1.0080`` | ``+0.4238`` | ``0.0`` | ``0.0`` | Zero-LJ site (compacted out of GPU pair table) |
| `Na+` | ``22.98977`` | ``+1.0000`` | ``0.2159538`` | ``1.4754533`` | JC (2008) Table 4: ``R_{\min}/2 = 1.212\,\text{Å}``, ``\varepsilon = 0.3526418\,\text{kcal/mol}`` |
| `Cl-` | ``35.4530`` | ``-1.0000`` | ``0.4830453`` | ``0.05349244`` | JC (2008) Table 4: ``R_{\min}/2 = 2.711\,\text{Å}``, ``\varepsilon = 0.0127850\,\text{kcal/mol}`` |

Cross-interactions obey **Lorentz–Berthelot** combining rules for all active pairs (``\varepsilon_i, \varepsilon_j > 0``):

```math
\sigma_{ij} = \frac{\sigma_i + \sigma_j}{2}, \qquad \varepsilon_{ij} = \sqrt{\varepsilon_i \varepsilon_j},
```

with all `:HW` Lennard-Jones interactions zero. Nonbonded short-range interactions and real-space `ESP(continuity=:c2)` electrostatics use ``r_c = 1.00\,\text{nm}`` in production without long-range LJ dispersion tail corrections (``1{,}000\,\text{H}_2\text{O}`` + ``0, 18, 54, 90`` NaCl pairs corresponding to ``0.0, 1.0, 3.0, 5.0\,\text{m}``; scaled to ``216\,\text{H}_2\text{O}`` at ``r_c = 0.80\,\text{nm}`` in `TUTORIAL_FAST=1`). Note that if [`DispersionESP`](@ref) is appended to size-asymmetric Lorentz–Berthelot electrolytes such as NaCl (``\sigma_{\mathrm{Cl}}/\sigma_{\mathrm{Na}} = 2.24``), `ParticleDynamics v1.2.0` automatically computes composition-weighted Rank-1 SVD dispersion mesh charges, reducing reciprocal-space ``C_6`` cross-term error by ``15.6\times`` relative to geometric-mean ``\sqrt{c_{6,ii}}`` charges at zero runtime cost.

### Hydration Shells, Apparent Molar Volume, and Collective Ionic Conductivity

1. **First-shell coordination:** From the partial radial distribution function ``g_{\alpha\beta}(r)`` integrated up to its first minimum ``r_{\min}``,
   ```math
   n_{\alpha\beta}(r) = 4\pi \rho_\beta \int_0^r g_{\alpha\beta}(r')\,{r'}^2\,\mathrm{d}r', \qquad \mathrm{CN}(\alpha\text{–}\beta) = n_{\alpha\beta}(r_{\min}).
   ```
   Despite its much smaller bare diameter (``\sigma_{\mathrm{Na}^+} = 0.216\,\text{nm} < \sigma_{\mathrm{Cl}^-} = 0.483\,\text{nm}``), ``\mathrm{Na}^+`` has a higher surface charge density and pulls water oxygens into a tight, strongly bound first hydration shell (``r_{\max} \approx 0.236\text{–}0.238\,\text{nm}``, ``\mathrm{CN} \approx 5.3\text{–}5.8`` across neutron-diffraction and JC-SPC/E studies; Mancinelli et al. 2007; Joung & Cheatham 2008, 2009). Conversely, ``\mathrm{Cl}^-`` forms a broader, hydrogen-bonded shell (``r_{\max} \approx 0.313\text{–}0.318\,\text{nm}``, ``\mathrm{CN} \approx 6.4\text{–}7.4``, with the integrated count sensitive to the placement of the shallow first minimum ``r_{\min} \approx 0.37\text{–}0.39\,\text{nm}``). Consequently, the effective hydrodynamic radius of hydrated ``\mathrm{Na}^+`` exceeds that of ``\mathrm{Cl}^-``, inverting the bare-size expectation so that ``D_{\mathrm{Cl}^-} > D_{\mathrm{Na}^+}`` across all concentrations.

2. **Apparent molar volume ``V_\phi``:** To separate pure-solvent density offsets (such as LJ truncation at ``r_c = 1.00\,\text{nm}``) from the volumetric accuracy of the ion model, we evaluate the apparent molar volume of dissolved NaCl:
   ```math
   V_\phi = \frac{1000(\rho_0 - \rho)}{m \rho \rho_0} + \frac{M_{\mathrm{NaCl}}}{\rho} \quad (\text{cm}^3/\text{mol}),
   ```
   where ``\rho_0`` is the pure-water density of the same force field and cutoff, ``\rho`` is the solution density at molality ``m``, and ``M_{\mathrm{NaCl}} = 58.4428\,\text{g/mol}``.

3. **Nernst–Einstein vs. Collective Einstein–Helfand Conductivity:** From unwrapped trajectories ``\mathbf{r}_i^{\mathrm{unwrap}}(t)`` in a fixed equilibrium volume ``V = \langle V \rangle_{\mathrm{NPT}}``, the individual species self-diffusion coefficients ``D_\alpha = \lim_{t\to\infty}\frac{1}{6}\frac{\mathrm{d}}{\mathrm{d}t}\langle |\Delta\mathbf{r}_i(t)|^2 \rangle_{\alpha}`` define the ideal **Nernst–Einstein** conductivity (assuming uncorrelated ionic motion):
   ```math
   \sigma_{\mathrm{NE}} = \frac{e^2}{V k_B T}\left( N_{\mathrm{Na}} z_{\mathrm{Na}}^2 D_{\mathrm{Na}} + N_{\mathrm{Cl}} z_{\mathrm{Cl}}^2 D_{\mathrm{Cl}} \right).
   ```
   Including all distinct cation–cation, anion–anion, and cation–anion cross-correlations yields the collective **Einstein–Helfand** conductivity from the total ionic charge-dipole displacement ``\Delta\mathbf{M}_q(t) = \sum_{i\in\mathrm{ions}} z_i\,[\mathbf{r}_i^{\mathrm{unwrap}}(t_0+t) - \mathbf{r}_i^{\mathrm{unwrap}}(t_0)]`` (invariant to uniform center-of-mass drift by electroneutrality ``\sum_i z_i = 0``):
   ```math
   \sigma_{\mathrm{EH}} = \lim_{t\to\infty}\frac{e^2}{6 V k_B T}\frac{\mathrm{d}}{\mathrm{d}t}\left\langle \left|\Delta\mathbf{M}_q(t)\right|^2 \right\rangle.
   ```
   The dimensionless **inverse Haven ratio** (ionicity) ``H_R^{-1} = \sigma_{\mathrm{EH}} / \sigma_{\mathrm{NE}}`` quantifies dynamic ion–ion correlations: ``H_R^{-1} = 1`` for uncorrelated ions, whereas transient ion pairing and oppositely charged ionic atmospheres suppress net charge transport (``H_R^{-1} < 1``) in concentrated brines.

---

## 2. `ParticleDynamics` Workflow API Walkthrough

### Multi-Type `PairTable`, `ClusterPairList(:fixed64)`, and `ESP(continuity=:c2)`

Supplying per-type vectors to [`PairTable`](@ref) constructs the Lorentz–Berthelot interaction matrices automatically; the cluster engine compacts `:HW` out of the active LJ table (`n_act = 3`) while retaining its charges for real-space and `CompactFFT` reciprocal electrostatics:

```julia
using ParticleDynamics

pt = PairTable(
    type_names = [:OW, :HW, :Na, :Cl],
    sigma      = [0.316557, 0.0, 0.2159538, 0.4830453],
    epsilon    = [0.650194, 0.0, 1.4754533, 0.05349244],
    cutoff     = 1.00,
)

forces = Force[
    LennardJones(
        pair_table   = pt,
        pairs        = :neighborlist,
        neighborlist = ClusterPairList(buffer=0.10, force_accumulation=:fixed64),
        vdw_modifier = :none,
    ),
    ESP(
        coulomb_prefactor = 138.935458,
        real_cutoff       = 1.00,
        tolerance         = 1e-4,
        continuity        = :c2,
        exclusions        = :topology,    # excludes intramolecular water O-H / H-H pairs
    ),
]
```

### GPU-Resident NPT Equilibration (`DeviceCRescale` + `SETTLE(:df64)`)

Each concentration equilibrates for ``80\,\text{ps}`` and samples density for ``300\,\text{ps}`` at ``298.15\,\text{K}`` and ``1\,\text{bar}`` with GPU-resident [`StochasticCellRescaling`](@ref) (``\tau_P = 1.5\,\text{ps}``, ``\kappa_T = 4.5 \times 10^{-5}\,\text{bar}^{-1}``, applied every 10 steps) and [`CSVR`](@ref) (``\tau_T = 0.5\,\text{ps}``):

```julia
all_grp = Group(:all, AllSelection())
ow_grp  = Group(:ow,  TypeSelection(:OW))
na_grp  = Group(:na,  TypeSelection(:Na))
cl_grp  = Group(:cl,  TypeSelection(:Cl))

rw_constraint = RigidWaterConstraint(triples; oh=0.10, hh=0.163298, settle_mode=:df64)

baro_npt = StochasticCellRescaling(
    pressure        = 0.0602214076,             # 1 bar in kJ/(mol·nm³)
    kT              = 2.47895703,               # 298.15 K
    compressibility = 4.5e-5 / 0.0602214076,    # liquid water compressibility
    tau             = 1.5,
    interval        = 10,
)

sim = Simulation(
    system;
    groups      = Groups(all_grp, ow_grp, na_grp, cl_grp),
    integrator  = Integrator(
        dt          = 0.002,
        scheme      = VelocityVerlet(),
        forces      = forces,
        methods     = [ConstantVolume(all_grp; thermostat=CSVR(kT=2.47895703, tau=0.5))],
        constraints = [rw_constraint],
        barostat    = baro_npt,
    ),
    observables = [thermo, press, msd_ow, msd_na, msd_cl],
    precision   = Float32,
)
```

### Equilibrium-Volume NVT Lock, Per-Species `MSDObservable`, and Unwrapped `GSDWriter`

After NPT production, `run.jl` rigidly rescales the cell to the equilibrium box length ``L_{\mathrm{eq}} = \langle V \rangle_{\mathrm{NPT}}^{1/3}`` via [`set_cell_and_molecules!`](@ref), zeroes total linear momentum, switches `sim.integrator` to NVT (`barostat=nothing`, weak `CSVR` with ``\tau_T = 2.0\,\text{ps}``), synchronizes unwrapped buffers via [`sync_unwrapped!`](@ref), and runs ``500\text{–}800\,\text{ps}`` of transport production with aligned 500-step GPU batches logging both GPU [`MSDObservable`](@ref) windows (`InMemoryWriter`) and continuous unwrapped coordinates (`GSDWriter(write_unwrapped=true)`). In the updated `run.jl`, `zero_com_momentum!(sim)` is applied before every NVT window to prevent cumulative lab-frame COM drift across windows without disrupting unwrapped positional continuity:

```julia
set_cell_and_molecules!(state(sim), (L_eq, L_eq, L_eq))
zero_com_momentum!(sim)
sim.integrator = Integrator(
    dt=0.002, scheme=VelocityVerlet(), forces=forces,
    methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=2.47895703, tau=2.0))],
    constraints=[rw_constraint], barostat=nothing,
)
prepare!(sim)
# ... settle 20 ps, sync_unwrapped!(state(sim)), then log 16 x 50 ps windows
# calling zero_com_momentum!(sim) before each window:
gsd_writer = GSDWriter(gsd_path; every=500, write_unwrapped=true, write_start=false, mode=:replace)
```

---

## 3. Results & Literature Validation

All recorded production results below were executed on an NVIDIA RTX A5000 (`Float32`, `ClusterPairList(:fixed64)`, `ESP(:c2)` with `CompactFFT` meshes `(15, 15, 15)` / `(16, 16, 16)`, `RigidWaterConstraint(:df64)` with ``\max|\Delta r| \le 1.49 \times 10^{-7}\,\text{nm}``, `DeviceCRescale` NPT throughput `8,626–8,880 steps/s` ``\approx 1{,}500\,\text{ns/day}``). Uncertainties are 8-block standard errors of the mean (SEM).

### Part A: Hydration Structure, Metastable Dispersion & Solution Density

![Aqueous NaCl Hydration Shells, Ion Pairing, and NPT Solution Density](../assets/tutorials/t07_structure_density.png)

#### Solution Density, Apparent Molar Volume ``V_\phi``, & NPT Thermodynamics (1,000 H₂O, 300 ps NPT at 298.15 K, 1 bar)

| State (``N_{\mathrm{NaCl}}/1000\,\text{H}_2\text{O}``) | ``m`` (``\text{mol/kg}``) | ``c`` (``\text{M}``) | ``\langle L \rangle`` (``\text{nm}``) | ``\langle P \rangle`` (``\text{bar}``) | ``\rho_{\mathrm{GPU}}`` (``\text{g/cm}^3``) | ``\rho_{\mathrm{exp}}`` (``\text{g/cm}^3``) | ``\Delta\rho`` (z-score) | ``V_{\phi,\mathrm{GPU}}`` (``\text{cm}^3/\text{mol}``) | ``V_{\phi,\mathrm{exp}}`` (``\text{cm}^3/\text{mol}``) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure SPC/E (``0``) | ``0.000`` | ``0.000`` | ``3.1157 \pm 0.0010`` | ``-1.9 \pm 15.7`` | ``0.9891 \pm 0.0010`` | ``0.9970`` | ``-0.0079 \pm 0.0010`` (``-0.80\%``, ``7.9\sigma``) | — | — |
| ``1\,\text{m}`` NaCl (``18``) | ``0.999`` | ``0.975 \pm 0.001`` | ``3.1303 \pm 0.0012`` | ``-15.0 \pm 27.9`` | ``1.0323 \pm 0.0012`` | ``1.0361`` | ``-0.0038 \pm 0.0012`` (``-0.37\%``, ``3.2\sigma``) | ``14.26 \pm 1.57`` (``-23.2\%``) | ``18.57`` |
| ``3\,\text{m}`` NaCl (``54``) | ``2.997`` | ``2.834 \pm 0.003`` | ``3.1630 \pm 0.0010`` | ``-3.2 \pm 26.5`` | ``1.1110 \pm 0.0011`` | ``1.1064`` | ``+0.0046 \pm 0.0011`` (``+0.42\%``, ``4.2\sigma``) | ``15.59 \pm 0.49`` (``-21.0\%``) | ``19.75`` |
| ``5\,\text{m}`` NaCl (``90``) | ``4.996`` | ``4.528 \pm 0.003`` | ``3.2077 \pm 0.0006`` | ``+11.5 \pm 22.6`` | ``1.1711 \pm 0.0007`` | ``1.1676`` | ``+0.0035 \pm 0.0007`` (``+0.30\%``, ``5.0\sigma``) | ``18.45 \pm 0.24`` (``-11.0\%``) | ``20.73`` |

Examining the signed density residuals and apparent molar volume ``V_\phi`` reveals an instructive **cancellation of errors** rather than uniform sub-percent accuracy:

- At ``0\,\text{m}``, omitting the long-range Lennard-Jones dispersion tail beyond ``r_c = 1.00\,\text{nm}`` depresses pure SPC/E density by ``-0.0079 \pm 0.0010\,\text{g/cm}^3`` (``-0.80\%``, ``7.9\sigma``; Tutorial T06 shows that [`DispersionESP`](@ref) restores bulk SPC/E density to ``\approx 0.996\text{–}0.997\,\text{g/cm}^3``).
- Adding Joung–Cheatham NaCl shifts the signed density residual upward from ``-0.80\%`` at ``0\,\text{m}`` to ``-0.37\%`` at ``1\,\text{m}``, crossing zero to ``+0.42\%`` at ``3\,\text{m}`` and ``+0.30\%`` at ``5\,\text{m}``. Computing ``V_\phi`` directly exposes why: JC-SPC/E **underestimates the apparent molar volume by ``11\text{–}23\%``** (``14.26 \pm 1.57`` vs. ``18.57\,\text{cm}^3/\text{mol}`` at ``1\,\text{m}``; ``15.59 \pm 0.49`` vs. ``19.75\,\text{cm}^3/\text{mol}`` at ``3\,\text{m}``; ``18.45 \pm 0.24`` vs. ``20.73\,\text{cm}^3/\text{mol}`` at ``5\,\text{m}``), producing an overly steep ``\mathrm{d}\rho/\mathrm{d}m`` that partially cancels the ``-0.8\%`` omitted water dispersion tail at high salt concentration.

#### Hydration Shell Geometry & Metastable Ion-Pairing Diagnostic

In `analyze.jl`, first-shell coordination numbers are integrated up to the smoothed first RDF minimum ``r_{\min}`` located automatically inside ``[0.31, 0.36]\,\text{nm}`` (O–O), ``[0.29, 0.35]\,\text{nm}`` (Na–O), ``[0.35, 0.42]\,\text{nm}`` (Cl–O), and ``[0.33, 0.40]\,\text{nm}`` (Na–Cl), with per-state ``r_{\min}`` values written to `summary_structure.csv`:

| State | ``r_{\max}(\text{O–O})`` (``\text{nm}``) | ``r_{\max}(\text{Na–O})`` (``\text{nm}``) | ``\mathrm{CN}(\text{Na–O})`` | ``r_{\max}(\text{Cl–O})`` (``\text{nm}``) | ``\mathrm{CN}(\text{Cl–O})`` | ``\mathrm{CN}_{\mathrm{CIP}}(\text{Na–Cl})`` |
|---|---:|---:|---:|---:|---:|---:|
| ``0.0\,\text{m}`` | ``0.2753 \pm 0.0004`` (``g=3.11``) | — | — | — | — | — |
| ``1.0\,\text{m}`` | ``0.2750 \pm 0.0002`` (``g=2.95``) | ``0.2381 \pm 0.0006`` | ``5.79 \pm 0.01`` | ``0.3126 \pm 0.0007`` | ``7.07 \pm 0.01`` | ``0.022 \pm 0.003`` |
| ``3.0\,\text{m}`` | ``0.2752 \pm 0.0003`` (``g=2.63``) | ``0.2374 \pm 0.0004`` | ``5.80 \pm 0.01`` | ``0.3116 \pm 0.0006`` | ``7.18 \pm 0.01`` | ``0.064 \pm 0.005`` |
| ``5.0\,\text{m}`` | ``0.2765 \pm 0.0003`` (``g=2.30``) | ``0.2375 \pm 0.0003`` | ``5.77 \pm 0.01`` | ``0.3128 \pm 0.0006`` | ``7.24 \pm 0.01`` | ``0.105 \pm 0.007`` |
| **Literature Refs.** | ``0.275`` (SPC/E) | ``0.236\text{–}0.238`` | ``5.3\text{–}5.8`` | ``0.313\text{–}0.318`` | ``6.4\text{–}7.4`` | *see metastability note* |

*Hydration reference ranges compile **Joung & Cheatham (2008, 2009)** (SPC/E MD: ``r_{\max}(\text{Na–O}) \approx 0.238\,\text{nm}``, ``\mathrm{CN} \approx 5.6\text{–}5.8``; ``r_{\max}(\text{Cl–O}) \approx 0.315\,\text{nm}``, ``\mathrm{CN} \approx 6.7\text{–}7.3`` depending on ``r_{\min}``) and **Mancinelli et al. (2007)** (neutron diffraction with isotopic substitution: ``r_{\max}(\text{Na–O}) \approx 0.234\text{–}0.238\,\text{nm}``, ``\mathrm{CN} \approx 5.3``; ``r_{\max}(\text{Cl–O}) \approx 0.316\,\text{nm}``, ``\mathrm{CN} \approx 6.4\text{–}7.0``).*

Key structural observations:
- The ``\mathrm{Na}^+\text{–O}`` peak sits at ``0.2374\text{–}0.2381\,\text{nm}`` with ``\mathrm{CN}(\text{Na–O}) = 5.77\text{–}5.80``, nearly invariant across concentration.
- The ``\mathrm{Cl}^-\text{–O}`` peak lies at ``0.3116\text{–}0.3128\,\text{nm}`` with ``\mathrm{CN}(\text{Cl–O}) = 7.07\text{–}7.24`` (sensitive to the shallow first minimum near ``r_{\min} \approx 0.38\text{–}0.39\,\text{nm}``; integrated to the same ``r_{\min}``, all three concentrations lie inside the `6.4–7.4` literature range).
- **Solubility and metastability caveat at ``5.0\,\text{m}``:** At ``5.0\,\text{m}`` (``4.53\,\text{M}``), ``g_{\mathrm{Na-Cl}}(r)`` shows a modest contact ion-pair (CIP) peak near ``0.286\,\text{nm}`` (``g \approx 1.10``) alongside a stronger solvent-separated ion-pair (SSIP) peak near ``0.50\,\text{nm}`` (``g \approx 2.6``), with ``\mathrm{CN}_{\mathrm{CIP}}(\text{Na–Cl}) = 0.105 \pm 0.007``. **This does not prove thermodynamic solubility at ``5.0\,\text{m}``.** Direct chemical-potential and coexistence calculations (**Joung & Cheatham 2009**; **Nezbeda, Moučka & Smith 2016**) show that the equilibrium solubility of JC-SPC/E NaCl is ``\approx 3.6\text{–}3.7\,\text{mol/kg}``, so the ``5.0\,\text{m}`` state is **supersaturated and metastable**. Homogeneous crystal nucleation from a ``90``-ion-pair brine is a rare activated event requiring much longer trajectories or crystal-seeding / chemical-potential methods; the low ``\mathrm{CN}_{\mathrm{CIP}}`` over ``\sim 1.1\,\text{ns}`` simply confirms that the simulation samples a metastable dispersed liquid state without rapid unphysical clustering.

---

### Part B: Species Self-Diffusion & Collective Ionic Conductivity

![Aqueous NaCl Species Self-Diffusion, Charge-Current MSD, and Conductivity](../assets/tutorials/t07_ionic_transport.png)

| State | ``D_{\mathrm{H_2O}}`` GSD / GPU (``10^{-9}\,\text{m}^2/\text{s}``) | ``D_{\mathrm{Na}^+}`` GSD / GPU (``10^{-9}\,\text{m}^2/\text{s}``) | ``D_{\mathrm{Cl}^-}`` GSD / GPU (``10^{-9}\,\text{m}^2/\text{s}``) | ``\sigma_{\mathrm{NE}}`` (``\text{S/m}``) | ``\sigma_{\mathrm{EH}}`` (``\text{S/m}``) | ``\sigma_{\mathrm{exp}}`` (``\text{S/m}``) | ``H_R^{-1} = \sigma_{\mathrm{EH}}/\sigma_{\mathrm{NE}}`` |
|---|---:|---:|---:|---:|---:|---:|---:|
| ``0.0\,\text{m}`` | ``2.474 \pm 0.041`` / ``2.484 \pm 0.056`` | — | — | — | — | ``0.0`` | — |
| ``1.0\,\text{m}`` | ``2.120 \pm 0.032`` / ``2.138 \pm 0.042`` | ``0.926 \pm 0.036`` / ``1.003 \pm 0.090`` | ``1.228 \pm 0.101`` / ``1.301 \pm 0.106`` | ``7.92 \pm 0.35`` | ``6.11 \pm 1.02`` | ``\approx 8.4`` | ``0.771 \pm 0.108`` |
| ``3.0\,\text{m}`` | ``1.408 \pm 0.019`` / ``1.425 \pm 0.019`` | ``0.650 \pm 0.024`` / ``0.644 \pm 0.020`` | ``0.818 \pm 0.024`` / ``0.883 \pm 0.048`` | ``15.76 \pm 0.42`` | ``14.46 \pm 3.70`` | ``\approx 19.0`` | ``0.917 \pm 0.224`` |
| ``5.0\,\text{m}`` | ``0.927 \pm 0.018`` / ``0.955 \pm 0.023`` | ``0.454 \pm 0.016`` / ``0.465 \pm 0.023`` | ``0.551 \pm 0.020`` / ``0.558 \pm 0.026`` | ``17.19 \pm 0.60`` | ``12.08 \pm 1.34`` | ``\approx 23.8`` | ``0.703 \pm 0.088`` |

*Experimental specific conductivities ``\sigma_{\mathrm{exp}}`` at ``298.15\,\text{K}`` are interpolated at the corresponding molarities (``0.975, 2.834, 4.528\,\text{M}``) from **Chambers, Stokes & Stokes (1956)** (*J. Phys. Chem.* **60**, 985–986), where aqueous NaCl conductivity rises monotonically toward ``\approx 25.1\,\text{S/m}`` near saturation (``\approx 5.3\,\text{M}`` / ``6.15\,\text{m}``). Note that the recorded table values for ``\sigma_{\mathrm{NE}}`` and ``\sigma_{\mathrm{EH}}`` were evaluated with the full-step ``T_{\mathrm{nvt}} \approx 296\,\text{K}`` (a ``+0.7\%`` factor relative to ``298.15\,\text{K}``); `analyze.jl` now uses the thermodynamic target ``T = 298.15\,\text{K}``.*

Key transport findings and methodological diagnostics:
1. **Diagnosis of the recorded online vs. offline `D` offset:** In the recorded dataset above, online GPU `MSDObservable` exceeded offline COM-subtracted GSD `D` in **9 of 10** species–concentration pairs, by up to `+8.3%` (`1 m Na+`: `1.003` vs. `0.926`) and `+7.9%` (`3 m Cl-`: `0.883` vs. `0.818`). Although each individual pair falls within `~0.1–1.2σ`, the `9/10` sign bias is systematic rather than random noise: (i) `zero_com_momentum!` was previously invoked only once before all 16 consecutive NVT windows, allowing cumulative lab-frame `Float32` PME/SETTLE COM drift to inflate the unsubtracted online `MSDObservable`; and (ii) online single-origin windows were fitted over `[10, 45] ps` while offline sliding-origin COM-subtracted curves were fitted over `[8, 36] ps`. Both issues are now fixed in `run.jl` (per-window `zero_com_momentum!`) and `analyze.jl` (aligned `[8, 36] ps` fitting windows) for fresh runs.
2. **Concentration-dependent dynamical slowing:** Increasing salt from ``0\,\text{m}`` to ``5\,\text{m}`` slows water self-diffusion by ``2.67\times`` (``2.474 \to 0.927 \times 10^{-9}\,\text{m}^2/\text{s}``) and slows both ``\mathrm{Na}^+`` and ``\mathrm{Cl}^-`` monotonically by ``> 2\times`` from ``1\,\text{m}`` to ``5\,\text{m}``. (Because these are finite cubic cells with ``L \approx 3.12\text{–}3.21\,\text{nm}``, single-particle ``D`` values include a negative ``O(1/L)`` Yeh–Hummer finite-size shift as demonstrated in Tutorial T05; collective ``\sigma_{\mathrm{EH}}`` is unaffected by the leading ``1/L`` self-diffusion shift.)
3. **Mobility hierarchy (``D_{\mathrm{Cl}^-} > D_{\mathrm{Na}^+}``):** ``\mathrm{Cl}^-`` diffuses ``21\%\text{–}33\%`` faster than ``\mathrm{Na}^+`` at every concentration (`ΔD = +0.302 ± 0.107` at `1 m`, `+0.168 ± 0.034` at `3 m`, `+0.097 ± 0.026 × 10⁻⁹ m²/s` at `5 m`) despite its ``2.24\times`` larger bare Lennard-Jones ``\sigma``, reflecting the tighter electrostricted hydration shell around ``\mathrm{Na}^+``.
4. **Collective ion–ion anticorrelation & comparison with experimental conductivity:** At ``5\,\text{m}``, collective cross-correlations suppress conductivity below the Nernst–Einstein estimate with inverse Haven ratio ``H_R^{-1} = 0.703 \pm 0.088`` (``\Delta = -0.297 \pm 0.088``, ``3.4\sigma`` below unity). However, the apparent dip in ``\sigma_{\mathrm{EH}}`` between ``3\,\text{m}`` (``14.46 \pm 3.70\,\text{S/m}``) and ``5\,\text{m}`` (``12.08 \pm 1.34\,\text{S/m}``) is **`Δσ = -2.38 ± 3.94 S/m` (`0.60σ`)**, which is **not statistically significant** and does not establish a conductivity turnover. Experimentally (**Chambers, Stokes & Stokes 1956**), aqueous NaCl conductivity at ``298.15\,\text{K}`` increases monotonically across this entire range (``8.4 \to 19.0 \to 23.8\,\text{S/m}`` at ``1, 3, 5\,\text{m}``) toward ``\approx 25.1\,\text{S/m}`` near saturation (``\approx 5.3\,\text{M}`` / ``6.15\,\text{m}``). The ``\approx 50\%`` shortfall of JC-SPC/E ``\sigma_{\mathrm{EH}}`` at ``5\,\text{m}`` relative to experiment reflects a well-known limitation of nonpolarizable full-charge (``\pm 1\,e``) ion force fields, which overestimate solution viscosity and ionic friction in concentrated brines.

---

## References

1. I. S. Joung and T. E. Cheatham III, *"Determination of Alkali and Halide Monovalent Ion Parameters for Use in Explicitly Solvated Biomolecular Simulations,"* *J. Phys. Chem. B* **112**(30), 9020–9041 (2008). DOI: [10.1021/jp8001614](https://doi.org/10.1021/jp8001614)
2. I. S. Joung and T. E. Cheatham III, *"Molecular Dynamics Simulations of the Dynamic and Energetic Properties of Alkali and Halide Ions Using Water-Model-Specific Ion Parameters,"* *J. Phys. Chem. B* **113**(40), 13279–13290 (2009). DOI: [10.1021/jp902584c](https://doi.org/10.1021/jp902584c)
3. I. Nezbeda, F. Moučka, and W. R. Smith, *"Recent progress in molecular simulation of aqueous electrolytes: force fields, chemical potentials and solubility,"* *Mol. Phys.* **114**(11), 1665–1690 (2016). DOI: [10.1080/00268976.2016.1165296](https://doi.org/10.1080/00268976.2016.1165296)
4. R. Mancinelli, A. Botti, F. Bruni, M. A. Ricci, and A. K. Soper, *"Hydration of Sodium, Potassium, and Chloride Ions in Solution and the Concept of Structure Maker/Breaker,"* *J. Phys. Chem. B* **111**(48), 13570–13577 (2007). DOI: [10.1021/jp075913v](https://doi.org/10.1021/jp075913v)
5. J. F. Chambers, J. M. Stokes, and R. H. Stokes, *"Conductances of Concentrated Aqueous Sodium and Potassium Chloride Solutions at 25°,"* *J. Phys. Chem.* **60**(7), 985–986 (1956). DOI: [10.1021/j150541a040](https://doi.org/10.1021/j150541a040)
6. A. Lo Surdo, E. M. Alzola, and F. J. Millero, *"The (p, V, T) properties of concentrated aqueous electrolytes. I. Densities and apparent molar volumes of NaCl, Na₂SO₄, MgCl₂, and MgSO₄ solutions from 0.1 mol·kg⁻¹ to saturation and from 273.15 to 323.15 K,"* *J. Chem. Thermodyn.* **14**(7), 649–662 (1982). DOI: [10.1016/0021-9614(82)90080-5](https://doi.org/10.1016/0021-9614(82)90080-5)
7. H. J. C. Berendsen, J. R. Grigera, and T. P. Straatsma, *"The missing term in effective pair potentials,"* *J. Phys. Chem.* **91**(24), 6269–6271 (1987). DOI: [10.1021/j100308a038](https://doi.org/10.1021/j100308a038)
8. M. Bernetti and G. Bussi, *"Pressure control using stochastic cell rescaling,"* *J. Chem. Phys.* **153**(11), 114107 (2020). DOI: [10.1063/5.0020514](https://doi.org/10.1063/5.0020514)
9. S. Miyamoto and P. A. Kollman, *"SETTLE: An analytical version of the SHAKE and RATTLE algorithm for rigid water models,"* *J. Comput. Chem.* **13**(8), 952–962 (1992). DOI: [10.1002/jcc.540130805](https://doi.org/10.1002/jcc.540130805)
