# Tutorial T08: Primitive Cylindrical Polyelectrolyte Electrostatics & Manning Counterion Condensation

**Scripts:** [`tutorials/T08_dna_manning_condensation/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T08_dna_manning_condensation/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T08_dna_manning_condensation/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T08_dna_manning_condensation/plot.py)

Double-stranded B-DNA carries two elementary negative charges per ``0.34\,\text{nm}`` base pair (axial charge spacing ``b = 0.17\,\text{nm}``), giving a dimensionless Manning linear charge-density parameter ``\xi = l_B / b = 0.71\,\text{nm} / 0.17\,\text{nm} \approx 4.2 \gg 1`` in room-temperature water. Whenever the effective line-charge parameter ``\xi_{\text{eff}} = z\xi`` exceeds unity, the logarithmic cylindrical Coulomb attraction overwhelms radial translational entropy and a macroscopic fraction ``f_{\text{Manning}} = 1 - 1/(z\xi)`` of counterions of valency ``z`` condenses onto the rod, as predicted by **Manning (1969)** and analyzed via the cylindrical Poisson–Boltzmann (PB) cell model and molecular dynamics by **Deserno, Holm & May (2000)**.

Here we study a **primitive-model (implicit-solvent) cylindrical polyelectrolyte rod** calibrated to B-DNA's linear charge density (``\xi = 4.2``) with mobile monovalent (``z = +1``) and divalent (``z = +2``) WCA counterions, rather than an atomistic model of B-DNA or explicitly hydrated ``\text{Na}^+`` / ``\text{Mg}^{2+}``. As detailed in Section 1, the rod–ion contact radius ``r_0 = \sigma \leftrightarrow 0.68\,\text{nm}`` is thinner than B-DNA's physical steric radius (``\approx 1.0\,\text{nm}``, ion–axis contact ``\approx 1.2\,\text{nm}``), which raises the surface electrostatic coupling parameter ``\Xi`` by ``\approx 1.5\text{–}1.8\times`` relative to atomistic B-DNA. Within this primitive-model framework, we reproduce the **Manning (1969)** and **Deserno, Holm & May (2000)** benchmarks across four polyelectrolyte cells while exercising `ParticleDynamics v1.2.0` electrostatics and constraint capabilities:

1. **Immobile periodic charged rod via `FreezeGroup(rod; mode=:hold)`**, pinning 160 charged monomers along the ``z``-axis (``\max|\Delta\mathbf{r}_{\text{rod}}| = 0``) while excluding frozen DOFs from the mobile-ion thermostat, observables, and automatic COM-momentum removal.
2. **Multi-type `WCA` excluded volume via `PairTable` on `ClusterPairList(force_accumulation=:fixed64)`** (`Float32`), zeroing rod–rod steric work (``\varepsilon_{\text{Rod,Rod}} = 0``) while retaining deterministic 64-bit fixed-point pair-force summation.
3. **`ESP(continuity=:c2)` + `CompactFFT`** long-range electrostatics (`P = 6`, `mesh = (24, 24, 32)`), audited directly against a `Float64` (``\varepsilon = 10^{-8}``) reference to ``3.30 \times 10^{-4}`` relative counterion force error at ``0.288\,\text{ms}`` per force call.
4. **Explicit `net_charge=:background` uniform jellium control vs. strict electroneutrality (`net_charge=:error`)**, verifying both the non-neutral safety guard and analytical background-energy matching (``|\Delta U_{\text{bg}}| = 7 \times 10^{-8}``) under partial counterion neutralization.
5. **`BAOAB` Langevin dynamics** with **`TableWriter`** (thermodynamic traces) and **`InMemoryWriter`** (radial and condensed axial correlation histograms across 8 statistical blocks).

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t08_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T08):</strong> Side-by-side primitive cylindrical polyelectrolyte cells at DNA-like linear charge density (ξ = 4.2) with monovalent z = +1 (left, close to cylindrical Poisson–Boltzmann outside the WCA contact zone) vs. divalent z = +2 counterions (right, showing strong correlation-induced over-condensation) alongside live P(R_M, t) and radial P(r) curves (<code>tutorials/render_movies.py --targets T08</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of primitive cylindrical polyelectrolyte Manning counterion condensation for z=+1 vs z=+2](../assets/tutorials/t08_snapshot.png)

---

## 1. Physical Model & Analytical PB Cell Solution

All simulations use reduced Bjerrum / WCA units (``\sigma = 1``, ``\varepsilon = 1``, ``k_B T = 1``, ``m = 1``, ``\tau = \sigma\sqrt{m/\varepsilon} = 1``), in which the Bjerrum length equals the Coulomb prefactor ``l_B = C / (k_B T) = C`` (``\varepsilon_r = 1``).

### Primitive Rod Geometry & Coupling Regimes

A rigid, periodically continuous line of charged beads lies along ``(x, y) = (0, 0)`` in an orthorhombic periodic box of dimensions ``L_x = L_y = 28.0\,\sigma`` and ``L_z = 40.0\,\sigma``, composed of ``N_{\text{rod}} = 160`` monomers at uniform axial spacing ``b = 0.25\,\sigma``. The area-equivalent cylindrical Wigner–Seitz (WS) cell radius and rod–ion excluded contact radius are:

```math
R = \frac{L_x}{\sqrt{\pi}} = 15.7973\,\sigma, \qquad r_0 = 1.0\,\sigma, \qquad \ln\!\left(\frac{R}{r_0}\right) = 2.7598,
```

with an inscribed cylinder radius ``R_{\text{inscr}} = L_x / 2 = 14.0\,\sigma``. Mapping ``\sigma \leftrightarrow 0.68\,\text{nm}`` sets ``b = 0.25\,\sigma \leftrightarrow 0.17\,\text{nm}`` and ``l_B = 1.05\,\sigma \leftrightarrow 0.71\,\text{nm}`` (water at ``298\,\text{K}``), matching the **B-DNA linear charge density** ``\xi = |q_{\text{rod}}| l_B / b = 4.20``.

**Model scope note (`r_0` and coupling parameter ``\Xi``):** Because this primitive model uses a single-bead-radius contact distance ``r_0 = \sigma \leftrightarrow 0.68\,\text{nm}``, the rod is narrower than physical B-DNA (steric radius ``\approx 1.0\,\text{nm}``, hydrated ion–axis contact ``r_0 \approx 1.2\,\text{nm}``, where ``b/r_0 \approx 0.14\text{–}0.17`` rather than ``0.25``). Since the cylindrical surface electrostatic coupling parameter ``\Xi = z^3 l_B \xi / r_0`` (Netz 2001) scales inversely with ``r_0``, this thinner primitive cylinder increases ``\Xi`` by **`1.47–1.76×`** (`~1.5–1.8×`) relative to atomistic B-DNA (amplifying both contact-layer steric crowding for ``z = +1`` and correlation-driven over-condensation for ``z = +2``). In addition, continuum dielectric solvent and WCA counterion spheres omit ion-specific hydration shells and helical groove binding.

| Case | ``z`` | ``q_{\text{rod}}`` | ``N_{\text{ion}}`` | ``l_B/\sigma`` | ``\xi_{\text{eff}} = z\xi`` | ``\Xi = z^3 l_B \xi / r_0`` | `net_charge` (``Q_{\text{net}}``) | Physical Regime (Primitive Rod Model) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `mono_bdna` | ``+1`` | ``-1.0`` | ``160`` | ``1.05`` | ``4.20`` | ``4.41`` | `:error` (``0``) | DNA-like ``\xi = 4.2``, monovalent ``z=+1`` (moderate coupling; PB + contact steric crowding) |
| `diva_bdna` | ``+2`` | ``-1.0`` | ``80`` | ``1.05`` | ``8.40`` | ``35.28`` | `:error` (``0``) | DNA-like ``\xi = 4.2``, divalent ``z=+2`` (strong coupling; correlation over-condensation) |
| `subcrit_weak` | ``+1`` | ``-0.5`` | ``80`` | ``0.25`` | ``0.50`` | ``0.12`` | `:error` (``0``) | Sub-critical weak rod (``\xi_{\text{eff}} < \xi_c < 1``; no condensation) |
| `bg_partial` | ``+1`` | ``-1.0`` | ``80`` | ``1.05`` | ``4.20`` | ``4.41`` | `:background` (``-80\,e``) | 50% explicit counterions + 50% uniform neutralizing jellium |

### Analytical Cylindrical Poisson–Boltzmann Cell Model (Point-Ion Hard Wall)

For point counterions of valency ``z`` neutralizing a cylindrical hard rod of radius ``r_0`` inside a salt-free WS cell of radius ``R``, the cumulative counterion charge fraction within radius ``r`` is:

```math
P(r) = \frac{1}{N_{\text{rod}} |q_{\text{rod}}|} \int_0^r 2\pi r' L_z\, z n(r')\,\mathrm{d}r'.
```

The analytical cylindrical Poisson–Boltzmann solution (Fuoss, Katchalsky & Lifson 1951; Deserno, Holm & May 2000) splits at the finite-cell threshold ``\xi_c = \frac{\ln(R/r_0)}{1 + \ln(R/r_0)} = 0.7340`` into two closed-form analytical branches solved to ``10^{-14}`` precision in `analyze.jl`:

- **Branch A (``\xi_{\text{eff}} > \xi_c``, trigonometric; Cases 1 & 2):** Solve the 1-parameter transcendental equation for ``\gamma > 0``:

  ```math
  \gamma \ln\!\left(\frac{R}{r_0}\right) = \arctan\!\left(\frac{\xi_{\text{eff}} - 1}{\gamma}\right) + \arctan\!\left(\frac{1}{\gamma}\right).
  ```

  Whenever ``\xi_{\text{eff}} > 1``, the Deserno–Holm–May inflection radius ``R_M \in (r_0, R)`` where ``\mathrm{d}^2 P_{\text{PB}} / \mathrm{d}(\ln r)^2 = 0`` is given by ``R_M = R \exp\!\left(-\frac{1}{\gamma}\arctan\frac{1}{\gamma}\right)``, and the integrated charge fraction and radial density take closed form:

  ```math
  P_{\text{PB}}(r) = 1 - \frac{1}{\xi_{\text{eff}}} + \frac{\gamma}{\xi_{\text{eff}}}\tan\!\left(\gamma \ln\frac{r}{R_M}\right), \qquad n_{\text{PB}}(r) = \frac{\gamma^2}{2\pi z^2 l_B r^2 \cos^2\!\left(\gamma\ln(r/R_M)\right)}.
  ```

  At ``r = R_M``, the tangent vanishes identically, yielding the Manning condensed fraction ``P_{\text{PB}}(R_M) = 1 - \frac{1}{z\xi} = f_{\text{Manning}}`` (``0.7619`` for ``z=+1``; ``0.8810`` for ``z=+2``).

- **Branch B (``\xi_{\text{eff}} < \xi_c``, hyperbolic; Case 3, ``\xi_{\text{eff}} = 0.50``):** Substituting ``\gamma = i\tilde{\gamma}`` with ``\tilde{\gamma} \in (0, 1 - \xi_{\text{eff}})`` solves:

  ```math
  \tilde{\gamma} \ln\!\left(\frac{R}{r_0}\right) = \operatorname{artanh}\!\left(\frac{\tilde{\gamma}}{1 - \xi_{\text{eff}}}\right) - \operatorname{artanh}(\tilde{\gamma}),
  ```

  yielding a strictly convex curve in ``\ln r`` (``\mathrm{d}^2 P_{\text{PB}} / \mathrm{d}(\ln r)^2 > 0`` everywhere, zero inflection point) that approaches the uniform ideal-gas distribution ``P_{\text{ideal}}(r) = (r^2 - r_0^2)/(R^2 - r_0^2)`` as ``\xi_{\text{eff}} \to 0``:

  ```math
  P_{\text{PB}}(r) = 1 - \frac{1}{\xi_{\text{eff}}} + \frac{\tilde{\gamma}}{\xi_{\text{eff}}\tanh\theta(r)}, \qquad \theta(r) = \operatorname{artanh}(\tilde{\gamma}) + \tilde{\gamma}\ln\!\left(\frac{R}{r}\right).
  ```

---

## 2. `ParticleDynamics` API Walkthrough

### Multi-Type WCA Excluded Volume (`PairTable`) + `ClusterPairList(:fixed64)`

Because adjacent rod beads are spaced by ``b = 0.25\,\sigma < \sigma`` and held rigidly fixed by `FreezeGroup`, zeroing ``\varepsilon_{\text{Rod,Rod}} = 0`` in `PairTable` eliminates rod–rod steric overlap and skips frozen–frozen pair evaluations while retaining WCA repulsion for all rod–ion and ion–ion pairs:

```julia
pt = PairTable(
    sigma=[1.0 1.0; 1.0 1.0],
    epsilon=[0.0 1.0; 1.0 1.0],          # zero rod-rod WCA work
    cutoff=[0.0 WCA_RC; WCA_RC WCA_RC],  # WCA_RC = 2^(1/6) * sigma
    type_names=[:Rod, :Ion],
)
wca = WCA(
    pair_table=pt,
    pairs=:neighborlist,
    neighborlist=ClusterPairList(buffer=0.5, force_accumulation=:fixed64),
)
```

With `precision=Float32`, `ClusterPairList(force_accumulation=:fixed64)` accumulates pair forces in 64-bit fixed point (`use_fixed64 == true`), ensuring associative, order-independent pair-force summation across launches.

### `ESP(continuity=:c2)` + `CompactFFT` & `net_charge=:background`

Long-range electrostatics uses the ``C^2``-continuous generalized prolate split (`ESP(continuity=:c2)`, backed by `B2ProlateWindow` in `v1.2.0`) with `real_cutoff = 6.0` (``2 r_c = 12 < L_x = 28``) and `tolerance = 1e-4`, which resolves stencil width `P = 6` and smooth FFT mesh `(24, 24, 32)`, activating the fused shared-memory `CompactFFT` pipeline (`compact_fft !== nothing`) across all four cells:

```julia
esp = ESP(
    coulomb_prefactor=c.l_B,
    real_cutoff=6.0,
    tolerance=1e-4,
    order=6,
    continuity=:c2,
    mesh=(24, 24, 32),
    net_charge=c.net_charge,   # :error (Cases 1-3) or :background (Case 4)
    boundary=:tin_foil,
)
```

On Case 4 (``Q_{\text{net}} = -80\,e``), `run.jl` first confirms that `ESP(..., net_charge=:error)` throws an `ArgumentError` refusing the non-neutral configuration, then switches to `net_charge=:background`, which inserts the explicit uniform neutralizing jellium background and contributes the analytical background energy correction:

```math
U_{\text{bg}} = -C\,\text{bgcoef}\,\frac{Q_{\text{net}}^2}{V} = -1.4723340\,\varepsilon \quad (\text{solver: } -1.4723340,\; |\Delta U_{\text{bg}}| = 7 \times 10^{-8}).
```

### `FreezeGroup(:hold)` + `BAOAB` + `TableWriter` / `InMemoryWriter`

Mobile counterions evolve under canonical `BAOAB` Langevin dynamics (``\Delta t = 0.004\,\tau``, ``\gamma = 0.5\,\tau^{-1}``, ``k_B T = 1.0``) while the charged rod remains pinned via `FreezeGroup(rod_grp; mode=:hold)`:

```julia
sim = Simulation(
    built.system;
    groups=Groups(all_grp, rod_grp, ion_grp),
    integrator=Integrator(
        dt=0.004,
        scheme=BAOAB(track_thermo=false),
        forces=[wca, esp],
        methods=[
            Langevin(ion_grp; gamma=0.5, kT=1.0),
            Langevin(rod_grp; gamma=0.5, kT=0.0),
        ],
        constraints=[FreezeGroup(rod_grp; mode=:hold)],
    ),
    observables=[thermo_ion, thermo_all],
    writers=[table_w, mem_w],   # TableWriter CSV + InMemoryWriter frames
    precision=Float32,
)
```

After GPU-batched `step_many!` equilibration (`60,000` steps = ``240\,\tau``), production runs for `320,000` steps (``1280\,\tau``) split into 8 equal blocks (`40,000` steps/block), recording thermodynamic traces with `TableWriter` and coordinate/force frames with `InMemoryWriter` (`every = 100`, 3,200 frames total).

---

## 3. Results & Visual Verification

### Manning Condensation Curves, Steric Crowding & Divalent Correlations

![Manning counterion condensation curves versus cylindrical Poisson-Boltzmann theory and divalent correlation excess](../assets/tutorials/t08_manning_condensation.png)

- **Monovalent rod (``z = +1, \xi = 4.20, \Xi = 4.41``; Panels a & b, Navy):** Across the full inscribed cell ``r \in [r_0, L_x/2]``, ``P_{\text{MD}}(r)`` follows the Branch A Poisson–Boltzmann curve closely (`RMSE = 0.0097 ± 0.0006`). At the Deserno–Holm–May inflection radius ``R_M = 5.20\,\sigma``, MD yields ``P_{\text{MD}}(R_M) = 0.7643 \pm 0.0009`` vs. Manning's ``f_{\text{Manning}} = 1 - 1/\xi = 0.7619`` (``\Delta = +0.0024 \pm 0.0009``, ``+2.7\sigma``). Panel **(b)** shows that near contact (``r \in [1.2, 3.0]\,\sigma``), monovalent ``\Delta P(r) = P_{\text{MD}}(r) - P_{\text{PB}}(r)`` is non-zero, averaging **`-0.0156 ± 0.0013` (`-12.0σ`)** and dipping to ``\Delta P \approx -0.055`` right outside ``r_0``. This ``-12\sigma`` under-condensation relative to point-ion PB is a genuine physical finite-size effect documented by **Deserno, Holm & May (2000)**: whereas analytical PB treats counterions as point particles against a hard cylinder at ``r = r_0``, the MD ions have finite WCA diameter ``\sigma = 1`` and interact with the rod through a soft repulsive WCA wall (whose effective distance of closest approach slightly exceeds ``r_0``) plus inter-ion steric crowding in the dense condensed sheath. Both effects deplete the immediate contact layer relative to the singular point-ion PB density profile before ``P_{\text{MD}}(r)`` catches up by ``r \approx R_M``.
- **Divalent rod (``z = +2, z\xi = 8.40, \Xi = 35.3 \gg 1``; Panels a & b, Crimson):** Strong electrostatic correlations overwhelm the WCA steric depletion and drive pronounced **over-condensation beyond mean-field PB** near the rod, reproducing the headline result of **Deserno, Holm & May (2000)**: ``P_{\text{MD}}(R_M) = 0.9219 \pm 0.0029`` vs. PB ``0.8810`` (``\Delta = +0.0409 \pm 0.0029``, ``+14.1\sigma``; and ``+0.1575 \pm 0.0030`` higher than monovalent). In the near-rod window ``r \in [1.2, 3.0]\,\sigma``, ``\Delta P(r)`` averages **`+0.1043 ± 0.0015` (`+69.5σ`)** with a sharp peak **`ΔP_max = +0.1455 ± 0.0013`** at ``r = 1.40\,\sigma``.
- **Sub-critical weak-charge control (``\xi = 0.50 < \xi_c = 0.734 < 1``; Panels a & b, Teal):** MD matches the hyperbolic Branch B PB curve to `RMSE = 0.0030 ± 0.0026`, remains strictly convex in ``\ln r`` (outer/inner log-slope ratio ``4.02 \pm 0.11``, zero inflection point), gives ``P_{\text{MD}}(5.20\,\sigma) = 0.2180 \pm 0.0052`` vs. PB ``0.2181`` (``\Delta = -0.0001 \pm 0.0052``, ``0.02\sigma``), and exhibits negligible near-rod steric deviation (``\langle\Delta P\rangle = -0.0020 \pm 0.0015``, ``-1.3\sigma``) because the ion density at contact is low.

### Local Counterion Density, Axial Correlation Hole & Uniform Jellium Background

![Radial counterion density profiles with condensed axial correlations and uniform neutralizing background comparison](../assets/tutorials/t08_correlations_and_background.png)

- **Radial density enrichment/depletion & condensed axial correlation hole (Panel a):** On a logarithmic scale, monovalent ``n_{\text{MD}}(r)`` (Navy) and sub-critical ``n_{\text{MD}}(r)`` (Teal) track analytical ``n_{\text{PB}}(r)`` (dashed) over more than three orders of magnitude outside the immediate WCA contact zone. By contrast, divalent ``n_{\text{MD}}(r)`` (Crimson) exceeds ``n_{\text{PB}}(r)`` in the immediate contact sheath (``r \lesssim 1.8\,\sigma``) and is depleted below PB by nearly a factor of ``2`` in the outer cell (``r \gtrsim 4\,\sigma``). The inset displays the 1D axial pair correlation function ``g_z(\Delta z)`` of condensed counterions (``r \le 2.25\,\sigma``): divalent ions carve a deeper and wider electrostatic correlation hole (``g_z(\Delta z \to 0) = 0.696`` vs. ``0.784`` for ``z = +1``, depressed out to ``\Delta z \approx 1.3\,\sigma``) followed by a liquid-like ordering peak (``g_z = 1.032`` at ``\Delta z \approx 1.7\text{–}1.9\,\sigma``), consistent with the lateral-correlation mechanism that lowers the chemical potential of the condensed layer below mean-field PB.
- **Explicit partial counterions in uniform jellium (`net_charge=:background`, Panel b):** When half of the monovalent counterions are replaced by a uniform neutralizing background (``N_{\text{ion}} = 80``, ``Q_{\text{net}} = -80\,e``), the explicit rod-neutralization curve ``P_{\text{rod}}(r)`` (Cobalt) rises steeply and saturates at ``0.50`` while the remaining ``50\%`` of charge is neutralized uniformly over the cell volume. Because the jellium encloses negligible charge near the rod (``\propto (r/R)^2``), even complete condensation of all explicit counterions leaves a super-critical residual charge ``\xi_{\text{rem}} = 2.1 > 1``; consequently, ``97.72\% \pm 0.18\%`` of the available explicit counterions condense within ``R_M = 5.20\,\sigma`` (Amber dashed curve), compared to ``76.43\%`` in the fully neutralized cell.

---

## 4. Quantitative Production Summary

Production parameters on NVIDIA V100 (`Float32`, `ClusterPairList(:fixed64)`, `C²-ESP` `P = 6`, `mesh = (24, 24, 32)`, `CompactFFT`): ``N_{\text{rod}} = 160``, ``b = 0.25\,\sigma``, ``L = (28.0, 28.0, 40.0)\,\sigma``, ``\Delta t = 0.004\,\tau``, ``\gamma = 0.5``, `60,000` equilibration + `320,000` production steps (``1280\,\tau``), 8-block standard errors (~15,000 steps/s warm GPU throughput, `25.2–25.9 s` per warm production cell).

| Case | ``z`` | ``\xi_{\text{eff}}`` | ``\Xi`` | PB Branch (``\gamma`` / ``\tilde{\gamma}``) | ``R_M`` (``\sigma``) | ``P_{\text{MD}}(R_M)`` | ``P_{\text{PB}}(R_M)`` | RMSE vs PB ``[r_0, L_x/2]`` | ``\langle\Delta P\rangle_{[1.2, 3.0]}`` | ``T^*_{\text{ion}}`` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mono_bdna` | ``+1`` | ``4.20`` | ``4.41`` | trig (``0.8038``) | ``5.20`` | ``0.7643 \pm 0.0009`` | ``0.7619`` | ``0.0097 \pm 0.0006`` | ``-0.0156 \pm 0.0013`` (``-12.0\sigma``) | ``0.9982 \pm 0.0021`` |
| `diva_bdna` | ``+2`` | ``8.40`` | ``35.28`` | trig (``0.8433``) | ``5.63`` | ``0.9219 \pm 0.0029`` | ``0.8810`` | ``0.0512 \pm 0.0015`` | ``+0.1043 \pm 0.0015`` (``+69.5\sigma``) | ``1.0099 \pm 0.0028`` |
| `subcrit_weak` | ``+1`` | ``0.50`` | ``0.12`` | hyp (``0.4747``) | none | ``0.2180 \pm 0.0052^{\dagger}`` | ``0.2181^{\dagger}`` | ``0.0030 \pm 0.0026`` | ``-0.0020 \pm 0.0015`` (``-1.3\sigma``) | ``0.9989 \pm 0.0047`` |
| `bg_partial` | ``+1`` | ``4.20`` | ``4.41`` | `:background` | ``5.20`` | ``0.4886 \pm 0.0009`` (``97.7\%`` avail.) | — | — | — | ``1.0010 \pm 0.0028`` |

``^{\dagger}`` Evaluated at ``r = R_M^{\text{mono}} = 5.20\,\sigma`` for comparison against the monovalent super-critical rod.

### Software/API Integrity Checks vs. Physical Validation

Software and API checks are reported separately from physical validation metrics:

| Category | Metric | Measured (`ParticleDynamics`) | Target / Reference |
|---|---|---|---|
| **Software check** | `C²-ESP` mobile-ion rel. force error vs `Float64` (``10^{-8}``) | ``3.30 \times 10^{-4}`` (`0.288 ms`/call) | ``\le 5.0 \times 10^{-4}`` |
| **Software check** | `CompactFFT` & `ClusterPairList(:fixed64)` active | `4 / 4` and `4 / 4` cells | `4 / 4` |
| **Software check** | Frozen rod displacement (`FreezeGroup(:hold)`) & NaN count | `0.0 σ`, `0` NaNs | `0.0 σ`, `0` NaNs |
| **Software check** | `net_charge=:error` guard & `:background` ``U_{\text{bg}}`` audit | Guard rejected ``-80\,e``; ``\lvert\Delta U_{\text{bg}}\rvert = 7 \times 10^{-8}`` | Analytical ``U_{\text{bg}} = -1.472334`` |
| **Diagnostic** | `BAOAB` mobile-ion temperature ``\max\lvert T^*_{\text{ion}} - 1\rvert`` | ``0.0099 \pm 0.0047`` | Target ``T^* = 1.0`` |
| **Diagnostic** | Monovalent contact steric depletion ``\langle\Delta P\rangle_{[1.2, 3.0]}`` | ``-0.0156 \pm 0.0013`` (``-12.0\sigma``; min ``\approx -0.055``) | Expected WCA finite-ion excluded volume (Deserno et al. 2000) |
| **Physics check** | Monovalent PB curve fidelity ``\text{RMSE}(P_{\text{MD}}, P_{\text{PB}})`` | ``0.0097 \pm 0.0006`` | ``< 0.04`` (Deserno, Holm & May 2000) |
| **Physics check** | Monovalent Manning fraction ``P_{\text{MD}}(R_M)`` | ``0.7643 \pm 0.0009`` (``\Delta = +0.0024 \pm 0.0009``, ``2.7\sigma``) | ``0.72\text{–}0.80`` (``1 - 1/\xi = 0.7619``, Manning 1969) |
| **Physics check** | Divalent Manning fraction ``P_{\text{MD}}(R_M)`` | ``0.9219 \pm 0.0029`` (``\Delta = +0.0409 \pm 0.0029`` vs. PB) | ``\ge 0.88`` (PB ``1 - 1/(2\xi) = 0.8810``) |
| **Physics check** | Divalent vs. monovalent condensation gap | ``+0.1575 \pm 0.0030`` | ``> +0.08`` |
| **Physics check** | Divalent correlation excess ``\langle\Delta P\rangle_{[1.2, 3.0]}`` | ``+0.1043 \pm 0.0015`` (``69.5\sigma``; peak ``+0.1455`` at ``1.40\,\sigma``) | ``> +0.02`` (Deserno, Holm & May 2000) |
| **Physics check** | Sub-critical Branch B PB fidelity ``\text{RMSE}(P_{\text{MD}}, P_{\text{PB}})`` | ``0.0030 \pm 0.0026`` | ``< 0.04`` |
| **Physics check** | Sub-critical no-condensation check ``P_{\text{MD}}(5.20\,\sigma)`` | ``0.2180 \pm 0.0052`` (``\Delta = -0.0001 \pm 0.0052``, ``0.02\sigma``) | Branch B PB ``0.2181``; convex slope ratio ``4.02 \pm 0.11`` |
| **Physics check** | Partial-neutralization available ion condensation at ``R_M`` | ``0.9772 \pm 0.0018`` | ``> 0.84`` (``\xi_{\text{rem}} = 2.1 > 1``) |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (~16 s warm GPU compute across all 4 cells)
TUTORIAL_FAST=1 julia --project tutorials/T08_dna_manning_condensation/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T08_dna_manning_condensation/analyze.jl

# Full production validation (320,000 steps / 1280 tau per cell + Float64 ESP audit)
julia --project tutorials/T08_dna_manning_condensation/run.jl
julia --project tutorials/T08_dna_manning_condensation/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T08_dna_manning_condensation/plot.py
```

---

## References

1. G. S. Manning, *"Limiting laws and counterion condensation in polyelectrolyte solutions I. Colligative properties,"* *J. Chem. Phys.* **51**, 924–933 (1969).
2. R. M. Fuoss, A. Katchalsky & S. Lifson, *"The potential of an infinite rod-like molecule and the distribution of the counter ions,"* *Proc. Natl. Acad. Sci. USA* **37**, 579–589 (1951).
3. M. Deserno, C. Holm & S. May, *"Fraction of condensed counterions around a charged rod: Comparison of Poisson–Boltzmann theory and computer simulations,"* *Macromolecules* **33**, 199–206 (2000).
4. R. R. Netz, *"Electrostatics of counter-ions at and between planar charged walls: From Poisson–Boltzmann to the strong-coupling theory,"* *Eur. Phys. J. E* **5**, 557–574 (2001).
