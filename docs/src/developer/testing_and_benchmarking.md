# Testing, Verification & Benchmarking

This guide documents the test suite architecture, first-principles physics verification protocols, chunked `compute-sanitizer` workflows, and reproducible GPU benchmarking practices for `ParticleDynamics`.

---

## 1. CPU vs GPU Test Architecture

The test entrypoint is `test/runtests.jl`, which sets `CUDA.allowscalar(false)` globally so any accidental scalar GPU indexing fails immediately.

### Host-Only (CPU) Tests (`.github/workflows/ci-cpu.yml`)
Without a CUDA device, `test/runtests.jl` validates `217,992` checks across 30 CPU test files covering host mathematics, `B2ProlateWindow` / `B4ProlateWindow` / Midtown / BCC / u-series quadrature, multipole & triclinic reciprocal algebra, `DF64` `:mixed` / `PIMD` / `AuxiliaryDOF` / `ClusterEdgeList` / `BondedOwnerTiles` invariants, configuration/API contracts, public exports, and static source audits:
- Core & runtime math: `test/test_neighbor_reference.jl`, `test/test_rigid_water_math.jl`, `test/test_periodic_displacement_math.jl`, `test/test_w1_recip_octant_math.jl`, `test/test_w1_runtime_cpu.jl`, `test/test_w2_autotune_dualrc_cpu.jl`, `test/test_w3_respa_cpu.jl`, `test/test_friction_rate_cpu.jl`, `test/test_public_exports_cpu.jl`, `test/test_static_hygiene_cpu.jl`, `test/test_coverage_gaps_cpu.jl`, `test/test_v105_quadrature_cpu.jl`, `test/test_pme_kernels_cpu.jl`
- Electrostatics, multipoles, FFT & triclinic math: `test/test_v13_multipole_rank2_cpu.jl`, `test/test_v13_fft_triclinic_cpu.jl`, `test/test_v13_mesh_tpa_cpu.jl`, `test/test_v14_bcc_mesh_cpu.jl`, `test/test_v14_useries_cpu.jl`, `test/test_v14_midtown_cpu.jl`, `test/test_v14_electrostatics_methods_cpu.jl`, `test/test_v15_mesh_multipole_fft_cpu.jl`
- Cluster pairs, bonded, mixed precision, barostats & PIMD: `test/test_v13_cluster_ext_cpu.jl`, `test/test_v13_bonded_aux_pimd_cpu.jl`, `test/test_v13_engine_ext_cpu.jl`, `test/test_v13_mixed_baro_interstep_cpu.jl`, `test/test_v13_c4_cluster_cpu.jl`, `test/test_v14_pairs_dualrc_tensor_cpu.jl`, `test/test_v14_bonded_mixed_fixes_cpu.jl`, `test/test_v15_pairs_fc32_edgelist_cpu.jl`, `test/test_v15_engine_mixed_bonded_cpu.jl`

When `gpu_required()` is false, the GPU `@testset` skips cleanly so hosted CPU CI validates package loading, host algebra, and documentation builds (`docs/make.jl`).

### Full GPU Suite (`.github/workflows/ci-gpu-selfhosted.yml`)
On a CUDA-capable machine, run:

```bash
julia --project --startup-file=no test/runtests.jl
```

Or run targeted subsystem test files directly during development:

```bash
julia --project --startup-file=no test/test_p1e2_direct_pairs_gpu.jl
julia --project --startup-file=no test/test_p1e2_scatter_prune_gpu.jl
julia --project --startup-file=no test/test_p1e2_general_constr_gpu.jl
```

The GPU suite combines:
1. **First-principles physics & analytic oracle checks**:
   - Independent Float64 CPU Ewald oracle (`test/ewald_reference.jl`) and dispersion Ewald oracle (`test/dispersion_reference.jl`) with finite-difference cell-strain virial checks.
   - Independent GPU all-pairs pair-force oracles (`test/gpu_force_reference.jl`, `test/pair_reference_gpu.jl`, `test/test_force_precision_gpu.jl`).
   - NVE energy drift, NVT kinetic temperature & equipartition, NPT target pressure & compressibility/density equilibrium, constraint bond-length drift (`< 1e-6` in Float32 `:df64`, `< 1e-13` in Float64), and Newton-3 momentum conservation (`||Σ F|| / ||F||`).
2. **External golden regression fixtures (`test/golden_fixtures.jl`, `test/README.md`)**:
   - Checksum-verified historical records (`SHA256SUMS`) for deterministic trajectories (`v1-20261009T122031`), engine regression states (`v3-engine-tests`), and 2D/3D equilibrium ensembles (`v2-eq-*`).
   - Controlled via environment variables:
     - `PD_GOLDEN_ROOT=/path/to/golden-staged` — root directory holding the 4 dataset folders (or per-dataset `PD_GOLDEN_DIR`, `PD_ENGINE_GOLDEN_DIR`, `PD_GOLDEN_EQ2D`, `PD_GOLDEN_EQ3D`).
     - `PD_REQUIRE_GOLDEN=1` — fail instead of skipping if any golden dataset is missing (required for release validation).
     - `PD_GOLDEN_DOWNLOAD=yes|no|ask` and `PD_GOLDEN_URL` — unattended download control.
3. **GPU residency & kernel-hygiene assertions**:
   - `test/test_gpu_residency.jl` confirms zero host copies for state/thermostat buffers.
   - Direct-pair, bonded, constraint, and fusion suites assert `CUDA.memory(k).local == 0` and absence of `.local` in PTX.

### Chunked `compute-sanitizer` Runs
Running `compute-sanitizer --tool memcheck --error-exitcode=99` slows GPU kernels by ~10-50x. Heavy verification suites expose subset environment variables so sanitizer checks stay fast and CI-friendly:

| Test File | Environment Variable | Example Values |
| :--- | :--- | :--- |
| `test/test_p1de_custom_potentials_gpu.jl` | `PD_P1DE_SAN_PART` | `all`, individual part selectors |
| `test/test_p1de_solute_dry_fuse_gpu.jl` | `P1DE_SAN_PART` | `all`, `2B`, `4`, etc. |
| `test/test_p1de_workflow_npt_gpu.jl` | `PD_P1DE_SUBSET` | `all`, subset selectors |

```bash
# Example: chunked memcheck pass with strict non-zero exit code on any hazard
P1DE_SAN_PART=2B compute-sanitizer --tool memcheck --error-exitcode=99 \
  julia --project --startup-file=no test/test_p1de_solute_dry_fuse_gpu.jl
```

---

## 2. Single-Frame Force Accuracy Parity Protocol

Whenever optimizing direct-space kernels (`ClusterPairs`), reciprocal-space meshes (`Electrostatics`), `CompactFFT`, or constraint/bonded force paths, validate **single-frame force accuracy** against a converged **`128^3 Float64` reference** (or exact CPU Ewald `test/ewald_reference.jl` for small boxes) on identical atomic coordinates before running throughput benchmarks:

1. **Freeze one representative condensed-phase frame** (e.g., solvated biomolecule, neat water box, or molten salt) in `Float64` coordinates `R_ref` and box `box_ref`.
2. **Compute the reference forces `F_ref`, energy `U_ref`, and virial `W_ref`**:
   - For small `N <= 1000`: direct CPU Ewald (`EwaldReference.ewald_reference` in `test/ewald_reference.jl`, `digits=16`) and `DispersionReference.dispersion_reference` (`test/dispersion_reference.jl`, `digits=15`).
   - For large production systems (`N >= 10^4`): evaluate the exact same coordinates in **`Float64` precision** with a converged **`128 x 128 x 128` smooth PME / `C²-ESP` mesh** (`order=6`, tight `real_space_tolerance=1e-7`, `force_accumulation=:float64`) via `evaluate_configuration!`.
3. **Evaluate the candidate Float32 / optimized configuration** on the exact same frozen coordinates (`evaluate_configuration!`, testing both `force_accumulation=:float32` and `:fixed64`, and both `energy=false` force-only and `energy=true` paths).
4. **Verify parity metrics**:
   - **Relative RMS force error**: `norm(F - F_ref) / norm(F_ref)` — must match the target splitting/mesh tolerance (typically `~1e-4` to `5e-4` for production Float32 `C²-ESP`/`PME`, `< 1e-5` for pure Float32 LJ, and `< 1e-11` for Float64).
   - **Net-force momentum neutrality**: `norm(sum(F; dims=2)) / norm(F_ref)` (`< 1e-6` for Float32, `< 1e-13` for Float64).
   - **Potential energy & virial agreement**: `|U - U_ref| / max(|U_ref|, 1)` and `norm(W - W_ref) / max(norm(W_ref), 1)`.
   - **Exact equivalence against unfused baseline**: When validating pure algorithmic optimizations (e.g., `SLJP2`, scatter-into-BAOAB fusion, `CompactFFT`, SMEM general constraints), compare Float32 candidate vs Float32 reference directly — expect ULP-level agreement (`0` to a few ULPs, or bitwise identical under `:fixed64`).

---

## 3. Reproducible GPU Benchmarking Protocol

### Standard Throughput Metric & Harness Rules
1. **Primary Metric**: Report wall-clock **`steps/s`** (`n_steps / elapsed_s`, and `ms/step = 1000 / steps_per_s`). Never report single-step timings or un-synchronized launch times.
2. **Mandatory Warm-Up**: Run at least **200-500 warm-up steps** before timing so that:
   - All CUDA kernels compile (`@cuda`),
   - `StateEngine` captures single-step, batch, and NPT super-batch graphs (`e.batches`),
   - `MeshTune` completes its 40-step warm-up + 64-step alternating priority calibration (`MESH_TUNE_WARM + 2 * MESH_TUNE_BLOCK * MESH_TUNE_ROUNDS = 104` fast launches), and
   - GPU clocks stabilize at steady-state boost frequency.
3. **Median of 3 Repeats**: Measure **3 independent timed windows** (e.g., `2,000-10,000` steps each via `step_many!` or `run!(sim, Stage(...))`) bracketed by `CUDA.synchronize()` before `time_ns()` start and stop. Report the **median** of the 3 repeats (and note min/max spread if `> 1%`).
4. **Equilibrium Sanity Gate**: Every benchmark configuration MUST also pass a short physics sanity check confirming it did not drift or explode:
   - Mean kinetic temperature `<T>` within statistical error of `T_target` (checking `kinetic_dof(st)` accounts for all `RigidWater` and `ConstraintClusters` DOF),
   - Mean volume `<V>` and mass density `<ρ>` stable under NPT (`DeviceCRescale` or `MonteCarloBarostatSpec`),
   - Maximum constraint bond-length error (`max |r_ij - d_ij|`) within tolerance,
   - Zero latched errors (`NL.device_neighbor_status(st.engine.run.neighbors).error == 0`) and zero unexpected `st.engine.recoveries` in steady state.

```julia
# Minimal reproducible timing skeleton
function benchmark_steps_per_sec(st, spec, dt; warmup=500, nsteps=5000, repeats=3)
    step_many!(st, spec, dt, warmup; compute_energy=false)
    CUDA.synchronize()
    rates = Float64[]
    for _ in 1:repeats
        CUDA.synchronize()
        t0 = time_ns()
        step_many!(st, spec, dt, nsteps; compute_energy=false)
        CUDA.synchronize()
        elapsed = (time_ns() - t0) * 1e-9
        push!(rates, nsteps / elapsed)
    end
    sort!(rates)
    return (median=rates[2], min=rates[1], max=rates[3])
end
```

### Nsight Systems Graph Profiling (`nsys`)
Because `DeviceEngine` executes inside captured CUDA graphs and super-batches, always pass `--cuda-graph-trace=node` to NVIDIA Nsight Systems so individual kernel nodes inside each graph appear in the timeline and summary stats (instead of a single opaque `cudaGraphLaunch` bar):

```bash
nsys profile \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
  --force-overwrite=true \
  -o pd_profile \
  julia --project --startup-file=no my_benchmark.jl

# Inspect per-kernel GPU time breakdown from the captured trace:
nsys stats --report cuda_gpu_kern_sum pd_profile.nsys-rep
```

Use NVTX ranges around the timed window (`CUDA.@profile` or `NVTX.@range "production"`) and set `DeviceEngine.with_engine_config(batch_graph=...)` to compare single-step vs K-step super-batch launch overhead directly in the timeline.

---

## 4. Verified `v1.3.0` Benchmarks & Numerical Accuracy (`NVIDIA GeForce RTX 3090`)

Measured on an isolated NVIDIA GeForce RTX 3090 (`Float32`, `:fixed64` force accumulation, `:df64` rigid-water and solute constraints, Julia 1.13.4, clock-locked warmup, median of 5 replicates, reported in `steps/s`):

| System | Atoms | Configuration | $P$ | Mesh | Throughput (steps/s) |
|---|---:|---|---:|---|---:|
| **DHFR** | 23,558 | PME `0.90 nm` `5e-4`, BAOAB / RESPA `M=2` (4 fs HMR) | 5 | `27³` | **9,746 / 10,261** |
| **DHFR** | 23,558 | PME `0.90 nm` `5e-4`, CSVR (4 fs HMR) | 5 | `27³` | **9,502** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `5e-4`, BAOAB / RESPA `M=2` (4 fs HMR) | 5 | `36³` | **9,980 / 10,681** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `1e-4`, BAOAB (4 fs HMR) | 5 | `48³` | **9,139** |
| **TYK2** | 48,940 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `42³` | **5,529 / 5,173 / 5,466 / 6,163** |
| **BACE** | 69,983 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `48³` | **4,038 / 3,756 / 3,952 / 4,474** |
| **ApoA1** | 92,224 | PME `0.90 nm` `5e-4`, BAOAB / CSVR / `M=2` (4 fs HMR) | 5 | `48³` | **2,971 / 2,963 / 3,131** |
| **ApoA1** | 92,224 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `60³` | **2,887 / 2,694 / 2,817 / 3,241** |
| **Water 100k** | 100,002 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `54³` | **3,330 / 3,037 / 3,282 / 3,769** |
| **SPC/E Water** | 30,000 | PME `0.90 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR (2 fs) | 5 | `28³` | **8,777 / 8,094 / 8,775** |

Rank-1 SVD Lorentz–Berthelot dispersion charges cut heterogeneous $C_6$ cross-term reciprocal error **15.6×** (`36.53%` → `2.35%`), `DF64` `:mixed` precision preserves full `Float64` NVE conservation on `Float32` ALUs, and `Float64` unwrapped coordinates hold displacement drift at $10^4\text{ nm}$ to `4.75e-8 nm`.

---

## 5. Cross-Engine Comparison (`v1.3.0` vs. `OPcuPO` & `GROMACS 2026.2`, `NVIDIA GeForce RTX 3090`)

All throughput results below were measured on an isolated NVIDIA GeForce RTX 3090 (`Float32`, deterministic `:fixed64` force accumulation, default `B2ProlateWindow` `P=5` electrostatics, default `:df64` `SETTLE` and `ConstraintClusters`, median of 5 repeats, `steps/s`, higher is faster) following the public `NVIDIA/cuPotential` (`nv-openmm-plugin 0.3.5`, denoted `OPcuPO`) biomolecular protocol (`4 fs` HMR `1.5 amu`, rigid TIP3P `SETTLE`, `HBonds` `ConstraintClusters`, AMBER 1–4 scaling, barostat `interval = 25`) and the general-purpose `2 fs` SPC/E water and `5 M NaCl` protocol (`298 K`).

### A. Truncated-LJ `PME 0.90 nm` — Biomolecular & `100k`-Water Suite (`M=1` Zero-MTS & `M=2` RESPA)

| System (Atoms, Mesh) | Mode | `ParticleDynamics v1.3.0` (steps/s) | `OPcuPO` (`M=1`, steps/s) | **Ratio vs `OPcuPO`** |
|---|---|---:|---:|---:|
| **`dhfr`** (`23,558`, `27³`) | NVT (`M=1`) / NPT-MC (`M=1`) / NPT-CR (`M=1`) | **`9,746`** / **`8,774`** / **`9,471`** | `9,219` / `8,346` / `8,346` *(MC)* | **`1.06×`** / **`1.05×`** / **`1.13×`** |
| | NVT (`M=2` RESPA) | **`10,261`** | `9,219` | **`1.11×`** |
| **`tyk2`** (`48,940`, `36³`) | NVT (`M=1`) / NPT-MC (`M=1`) / NPT-CR (`M=1`) | **`5,479`** / **`5,017`** / **`5,237`** | `5,502` / `4,800` / `4,800` *(MC)* | `1.00×` / **`1.05×`** / **`1.09×`** |
| | NVT (`M=2` RESPA) | **`5,689`** | `5,502` | **`1.03×`** |
| **`bace`** (`69,983`, `40³`) | NVT (`M=1`) / NPT-MC (`M=1`) / NPT-CR (`M=1`) | **`3,950`** / **`3,645`** / **`3,909`** | `4,143` / `3,677` / `3,677` *(MC)* | `0.95×` / `0.99×` / **`1.06×`** |
| | NVT (`M=2` RESPA) | **`4,141`** | `4,143` | `1.00×` |
| **`apoa1`** (`92,224`, `48³`) | NVT (`M=1`) / NPT-MC (`M=1`) / NPT-CR (`M=1`) | **`2,971`** / **`2,750`** / **`2,906`** | `2,878` / `2,607` / `2,607` *(MC)* | **`1.03×`** / **`1.05×`** / **`1.11×`** |
| | NVT (`M=2` RESPA) | **`3,131`** | `2,878` | **`1.09×`** |
| **`water_100k`** (`100,002`, `42³`) | NVT (`M=1`) / NPT-MC (`M=1`) / NPT-CR (`M=1`) | **`3,155`** / **`2,850`** / **`3,138`** | `3,219` / `2,837` / `2,837` *(MC)* | `0.98×` / **`1.00×`** / **`1.11×`** |
| | NVT (`M=2` RESPA) | **`3,340`** | `3,219` | **`1.04×`** |

### B. Full Lattice Dispersion `LJPME 0.70 nm` Suite (15 / 15 Faster than `OPcuPO`)

| System (Atoms, Mesh) | `PD v1.3.0` NVT (`M=1` / `M=2`, steps/s) | `PD v1.3.0` NPT-MC / NPT-CR (steps/s) | `OPcuPO` NVT / NPT-MC (steps/s) | **Speedup vs `OPcuPO` (`M=1` NVT / NPT-MC / NPT-CR)** |
|---|---:|---:|---:|---:|
| **`dhfr`** (`23,558`, `36³`) | **`9,980`** / **`10,681`** | **`8,871`** / **`9,490`** | `7,519` / `6,034` | **`1.33×`** / **`1.47×`** / **`1.57×`** (`1.42×` M2) |
| **`tyk2`** (`48,940`, `42³`) | **`5,529`** / **`6,163`** | **`5,173`** / **`5,466`** | `4,253` / `3,193` | **`1.30×`** / **`1.62×`** / **`1.71×`** (`1.45×` M2) |
| **`bace`** (`69,983`, `48³`) | **`4,038`** / **`4,474`** | **`3,756`** / **`3,952`** | `3,385` / `2,850` | **`1.19×`** / **`1.32×`** / **`1.39×`** (`1.32×` M2) |
| **`apoa1`** (`92,224`, `60³`) | **`2,887`** / **`3,241`** | **`2,694`** / **`2,817`** | `2,313` / `1,953` | **`1.25×`** / **`1.38×`** / **`1.44×`** (`1.40×` M2) |
| **`water_100k`** (`100,002`, `54³`) | **`3,330`** / **`3,769`** | **`3,037`** / **`3,282`** | `2,567` / `2,043` | **`1.30×`** / **`1.49×`** / **`1.61×`** (`1.47×` M2) |

### C. General-Purpose Liquids, Electrolytes & Pure LJ Suite (`M=1`, `steps/s`)

| System & Mode | `ParticleDynamics v1.3.0` | `OPcuPO` | `GROMACS 2026.2 GPU` | **Speedup vs `OPcuPO` / `GROMACS`** |
|---|---:|---:|---:|---:|
| **`spce_water` (`30k`, `0.90 nm`) NVT `BAOAB` / `CSVR`** | **`8,777`** / **`8,556`** | `9,134` / — | — / `5,080` | `0.96×` / **`1.68×`** |
| **`spce_water` (`30k`, `0.90 nm`) NPT-MC / NPT-CR** | **`8,094`** / **`8,775`** | `7,930` | — / `4,834` | **`1.02×`** (`1.11×` CR) / **`1.82×`** |
| **`spce_water` (`30k`, `1.00 nm`) NVT `BAOAB` / `CSVR`** | **`7,801`** / **`7,511`** | `6,549` / — | — / `4,754` | **`1.19×`** / **`1.58×`** |
| **`spce_water` (`30k`, `1.00 nm`) NPT-MC / NPT-CR** | **`6,875`** / **`7,689`** | `5,907` | — / `4,547` | **`1.16×`** (`1.30×` CR) / **`1.69×`** |
| **`nacl_5m` (`31.8k`, `0.90 nm`) NVT `BAOAB` / `CSVR`** | **`7,563`** / **`7,417`** | `8,841` / — | — / `4,617` | `0.86×` / **`1.61×`** |
| **`nacl_5m` (`31.8k`, `0.90 nm`) NPT-MC / NPT-CR** | **`6,942`** / **`7,453`** | `7,785` | — / `4,416` | `0.89×` (`0.96×` CR) / **`1.69×`** |
| **`nacl_5m` (`31.8k`, `1.00 nm`) NVT `BAOAB` / `CSVR`** | **`6,477`** / **`6,416`** | `6,393` / — | — / `4,353` | **`1.01×`** / **`1.47×`** |
| **`nacl_5m` (`31.8k`, `1.00 nm`) NPT-MC / NPT-CR** | **`5,915`** / **`6,389`** | `5,848` | — / `4,180` | **`1.01×`** (`1.09×` CR) / **`1.53×`** |
| **`argon_10k` NVE / NVT `CSVR`** (`:ell`) | **`46,302`** / **`35,012`** | `31,283` / — | `34,387` / `18,885` | **`1.48×`** / **`1.35–1.85×`** |
| **`argon_100k` NVE / NVT `CSVR`** (`:ell`) | **`8,149`** / **`7,323`** | `5,302` / — | `6,752` / `3,420` | **`1.54×`** / **`1.21–2.14×`** |

### D. Single-Frame Force Accuracy vs. Exact `128³ Float64` Ewald (`#1` on `6 / 6`)

| System | `ParticleDynamics v1.3.0` `rel_dF` | `rel_dE` | `OPcuPO` `rel_dF` | `GROMACS 2026.2` `rel_dF` | Rank |
|---|---:|---:|---:|---:|---|
| `argon_10k` | **`5.08e-6`** | `2.29e-8` | `1.22e-5` | `9.84e-6` | **#1** |
| `argon_100k` | **`1.34e-5`** | `5.78e-8` | `2.61e-5` | `2.31e-5` | **#1** |
| `spce_090` | **`1.99e-4`** | `1.69e-6` | `3.23e-4` | `6.08e-4` | **#1** |
| `spce_100` | **`1.53e-4`** | `1.87e-6` | `3.52e-4` | `4.17e-4` | **#1** |
| `nacl_090` | **`2.69e-4`** | `1.75e-6` | `4.38e-4` | `6.74e-4` | **#1** |
| `nacl_100` | **`2.03e-4`** | `5.36e-8` | `4.18e-4` | `4.91e-4` | **#1** |
