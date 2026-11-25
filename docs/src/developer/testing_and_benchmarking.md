# Testing, Verification & Benchmarking

This guide documents the test suite architecture, first-principles physics verification protocols, chunked `compute-sanitizer` workflows, and reproducible GPU benchmarking practices for `ParticleDynamics.jl`.

---

## 1. CPU vs GPU Test Architecture

The test entrypoint is `test/runtests.jl`, which sets `CUDA.allowscalar(false)` globally so any accidental scalar GPU indexing fails immediately.

### Host-Only (CPU) Tests (`.github/workflows/ci-cpu.yml`)
Without a CUDA device, `test/runtests.jl` still validates pure mathematics and reference algorithms:
- `test/test_neighbor_reference.jl` (against `test/neighbor_reference.jl`)
- `test/test_rigid_water_math.jl` (SETTLE/RATTLE algebra & double-float math)
- `test/test_periodic_displacement_math.jl` (minimum-image displacement identities)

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
1. **Primary Metric**: Report wall-clock **`steps/s`** (`n_steps / elapsed_s`, and `ns/day = steps_per_s * dt_ps * 86.4` when a physical timestep is defined). Never report single-step timings or un-synchronized launch times.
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
