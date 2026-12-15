# Changelog

All notable user-visible changes to this project will be documented in this file.

## 1.3.4 — 2026-12-15

### Test-suite compatibility

- **Cross-architecture FMA contraction tolerance (`test/test_v13_mesh_tpa_cpu.jl`):** Relaxed bit-exact `===` tuple comparison between scalar and pair-LUT piecewise stencil paths to `<= 2` ULPs so `Float32` quintic `muladd` contraction parity passes cleanly on Linux x86_64 Julia 1.11 (identical `src/` to `v1.3.3`).

## 1.3.3 — 2026-12-15

### Bug fixes & Julia 1.11 compatibility

- **`CUDA.jl 6.6` `cuFFT.execute!` compatibility (`Solver.jl`, `BccFFT.jl`):** Dispatched cuFFT plan execution via `CUDA.CUFFT.execute!` when defined (`CUDA.jl >= 6.6`) with fallback to `CUDA.CUFFT.unsafe_execute!` (`CUDA.jl <= 6.5`), restoring full cuFFT fallback compatibility for single-mesh and BCC virial/general-grid transforms on `CUDA.jl 6.6`.
- **Cancellation-free PSD solver for `MidtownQuadSWindow` (`MidtownWindows.jl`):** Replaced the `O(1) - O(1)` Parseval Gram subtraction in `_solve_quads` with the manifestly positive-semidefinite direct alias outer-product sum and converged IRLS (`<= 30` iterations, `dz < 1e-12`), eliminating x86_64/OpenBLAS catastrophic cancellation in `MidtownQuadSWindow(6)` and yielding 12-digit platform-independent coefficients across ARM64 and x86_64.
- **Julia 1.11 (LLVM 16 typed-pointer) GPU `Base.llvmcall` & closure-inference fixes:** Emitted LLVM 16 typed-pointer IR (`i8 addrspace(AS)*` + `bitcast`) on `VERSION < v"1.12-"` across all GPU pointer intrinsics (`RelaxedAtomics.jl`, `Primitives.jl`, `TensorPairPrune.jl`, `DenseNeighborCUDA.jl`, `DF64Math.jl`, `Common.jl`, `MeshHelpers.jl`, `SpreadP6.jl`, `B4Windows.jl`, `SIWindows.jl`, `SmallMeshPersistent.jl`) while keeping byte-for-byte identical opaque-pointer IR (`ptr addrspace(AS)`) and PTX on Julia 1.12+. Fixed Julia 1.11 `DataType` closure captures in `TriMeshGather.jl`, `BondedOwnerTiles.jl`, `BondedOwnerTilesV2.jl`, and `BondedGroupedKernels.jl`.

## 1.3.2 — 2026-12-15

### Compatibility & CI fixes

- **Host fallback for `_ext_rsqrt_approx_f32` (`ExternalPotential.jl`):** Added host `inv(sqrt(x))` fallback with `CUDA.CUDACore.@device_override` for the NVPTX intrinsic so `MorsePotential` host unit tests run cleanly on Julia 1.11/1.12 without triggering CPU LLVM intrinsic selection errors (identical PTX on GPU).
- **`CUDA.jl 6.6` test-suite compatibility (`test/`):** Updated CPU LLVM-IR tests to use the keyword `CUDACompilerParams(; sm, ptx)` constructor (compatible with both `CUDA.jl 6.5.x` and `6.6.x`), handle `CUDACore 6.6` `gpu_exception_site` / `--check-bounds=yes` runtime stubs under `libraries=false`, and accept both LLVM 18/19 and LLVM 20+ `<4 x float>` GEP syntax.

## 1.3.1 — 2026-12-14

### Bug fixes

- **High-order (`P >= 7`) dual-mesh / `TriMesh` & single-mesh direct `fc_out` gather guard (`ClusterSetup.jl`):** Added stencil-order and differentiation checks (`_solver_fc_ok`) to `_mesh_gather_fc_ok` so dual-mesh and `TriMesh` LJPME runs at high accuracy (`tol <= 1e-5`, `P >= 7`), single-mesh runs with `P > 8`, and `:ik` meshes fall back cleanly to standard gather instead of throwing `ArgumentError` in direct slot-force (`fc_out`) gather. Added CPU regression coverage in `test/test_v15_engine_mixed_bonded_cpu.jl`.

## 1.3.0 — 2026-12-14

### Electrostatics, BCC meshes, multipoles, triclinic boxes & FFTs

- **Exact `(mesh, r_c, P, tol)` grid inversion & `B4ProlateWindow` (`B4Windows.jl`, `AutoTune.jl`, `AutoTuneMethods.jl`):** Added exact error-model grid inversion for `C²-ESP` (`B2ProlateWindow` and `B4ProlateWindow`) and unified 7-method iso-tolerance benchmarking/selection (`compare_electrostatics_methods`) across `PME`, `PPPM`, `C²-ESP (B₂*g)`, `C²-ESP (B₄*g)`, `BCC`, `u-series`, and `Midtown`.
- **Two-coset Body-Centered Cubic (BCC) electrostatics (`BccSplit.jl`, `BccFFT.jl`, `BccSpreadGather.jl`):** Added `lattice = :bcc` support with two-coset `BccFFT`, exact BCC influence kernels, and fused BCC spread/gather kernels.
- **u-series & Midtown splines (`USeriesSplit.jl`, `USeriesSeparable.jl`, `MidtownWindows.jl`, `MidtownSpreadGather.jl`):** Implemented exact u-series radial splits (with optional separable-exponential tuning) and `QuadS` / non-separable `CubeS` Midtown interpolation windows.
- **Full `L = 0, 1, 2` `MultipoleMesh`, bare `FieldGather` & Rank-2 `TriMesh` dispersion (`MultipoleMesh.jl`, `MultipoleGather.jl`, `MultipoleEFT.jl`, `FieldGather.jl`, `DispersionRank2.jl`, `TriMeshP56.jl`, `TriMeshGather.jl`):** Added Cartesian multipole spreading/gathering up to quadrupoles with fused energy/force/torque evaluation, bare electric field/gradient/Hessian readout (`mesh_gather_field!`) for polarizable models, and 3-channel co-gridded `TriMesh` (Coulomb + Rank-2 `1/r⁶` dispersion).
- **Full `TriclinicBox3` mesh & pair geometry (`TriclinicGeometry.jl`, `TriclinicInfluence.jl`, `AnisotropicBarostat.jl`):** End-to-end sheared triclinic cell support across `ClusterPairs`, `Electrostatics`, `DispersionSolver`, and `:anisotropic` / `:triclinic` NPT barostats.
- **Concurrency-safe `SmallMeshFFT` (up to `64³`) & faster `SpreadGatherTPA` / `DualTwoTileP5` (`SmallMeshFFT.jl`, `SmallMeshPersistent.jl`, `SpreadGatherTPA.jl`, `DualTwoTileP5.jl`):** Added fused single-launch shared-memory 3D FFTs for grids up to `64³` (zero persistent-grid deadlock under concurrent CUDA streams/graphs), two-tile dual-mesh `P = 5` spread/gather, and multi-thread-per-atom (`TPA`) spread/gather kernels.

### Direct-space cluster pairs, edge lists & deterministic accumulation

- **Fused 1-pass `ListPruneFused` (`C_8` & `C_4`), `TensorPairPrune` & `C_4` clusters (`ListPruneFused.jl`, `ListPruneFusedC4.jl`, `ListClusterC4.jl`, `PairKernelsF32C4.jl`, `ListSplitBuffers.jl`, `TensorPairPrune.jl`):** Collapsed prune + compact + slow-tile split into a single SMEM-staged launch, added compact `C_4` cluster lists for short cutoffs, double-buffered alt working lists for MC trials, and optional Tensor Core pruning.
- **Opt-in 2-stage deterministic `:fixed32` force accumulator (`FixedForceAccum.jl`, `SlotPackScatter.jl`):** Added `force_accumulation = :fixed32` (`Int32` deterministic atomics with automatic Stage-1/Stage-2 overflow detection and transparent promotion to `:fixed64`), sharing a uniform accumulator interface across built-in pairs, custom functors, bonded terms, and multipole kernels.
- **Extensibility: `AbstractClusterPairFunctor`, non-uniform/warped cubic tables & multi-cutoff `ClusterEdgeList` (`CustomPairInterface.jl`, `PairKernelsCustom*.jl`, `PairTableNonUniform.jl`, `EdgeList.jl`, `EdgeListC4.jl`, `DualRCRoles.jl`):** Added zero-overhead GPU-isbits custom cluster-pair functors (`TypePairCubicTableF32`, `MultiChannelCubicTableF32`, `WarpedCubicTableF32`), multi-cutoff masked CSR `ClusterEdgeList` exports, and `DualRCRoles` role-sorted cluster lists.

### 53-bit `DF64` `:mixed` precision, `BondedOwnerTiles v2`, `AuxiliaryDOF` & `PIMD`

- **`DF64` (`FP32`-ALU) `:mixed` integrator & constraint kernels (`MixedDF64WaterKernels.jl`, `MixedDF64ClusterKernels.jl`, `MixedDF64ClusterVVKernels.jl`, `MixedDF64Helpers.jl`, `MixedDF64Launchers.jl`):** Executes `precision = :mixed` (`Float64` positions/velocities + `Float32` forces) using compensated `DF64` arithmetic on `Float32` ALUs across `BAOAB`, `CSVR`, `NVE`, `SETTLE`, and `ConstraintClusters`, eliminating the 1:64 `FP64` throughput bottleneck on consumer GPUs while preserving full `Float64` NVE energy conservation.
- **`BondedOwnerTiles v2` & open `AbstractBondedKind` (`BondedOwnerTiles.jl`, `BondedOwnerTilesV2.jl`, `BondedTermsCore.jl`, `BondedGeometry.jl`):** SMEM coordinate-cached owner-tile bonded evaluation supporting open user-defined `K = 2..6` bonded families (including 5-body CMAP/cross terms), fused `Static14`, and `Val(:vtrace)` virial trace.
- **Inter-step mega-fusion, NPT-MC prune elision & fused NPT-CR kernels (`MegaInterstepKernel.jl`, `MegaInterstepVVKernel.jl`, `BarostatFusedKernels.jl`, `BarostatCRescaleFusedKernels.jl`, `MCOutOfPlace.jl`):** Added opt-in single-launch mega-interstep fusion (`use_mega_interstep`), exact coverage-margin MC trial prune elision, flat predicated out-of-place MC trials, and 3-launch fused C-rescale virial/scale+`posq` updates.
- **Extended-Lagrangian `AuxiliaryDOFSpec` & batched `PIMD` (`src/simulation/AuxiliaryDOF.jl`, `src/engine/AuxiliaryDOF.jl`, `src/PIMD.jl`, `src/pimd/*.jl`):** Added CUDA-graph-capturable auxiliary degrees of freedom (`SumConstraint`, `HardWallConstraint`, NPT scaling, spatial-reorder sync) and batched multi-replica Path Integral MD (`PIMD` / `RPMD` / `TRPMD` with `O(P log P)` butterfly normal-mode FFTs and `RingPolymerContraction`).
- **Expanded `:replace_pairs` & `:additive` external potentials (`src/simulation/ExternalPotential.jl`, `src/engine/ExternalPotential.jl`, `src/engine/cluster/ClusterSchedule.jl`):** Concurrent CUDA-graph capture, slot-force accumulation, RESPA outer-level support, and capturable barostat integration.

### Verified RTX 3090 throughput & validation (`v1.3.0`)

- **40 / 40 biomolecular & `100k`-water configurations faster than `v1.2.0` (`+2.6%` to `+13.0%`, `0` regressions; RTX 3090, `Float32`, `:fixed64`, `:df64` constraints, 5-repeat median):**
  - **Truncated-LJ `PME 0.90 nm` (`M=1` / `M=2` RESPA):** DHFR `23.6k` `9,746` NVT (`+11.6%`, `1.06×` `OPcuPO`) / `8,774` NPT-MC (`1.05×`) / `9,471` NPT-CR (`1.13×`) / `10,261` M=2 (`1.11×`) / `9,502` CSVR; TYK2 `48.9k` `5,479` NVT (`+9.2%`, `1.00×`) / `5,017` NPT-MC (`1.05×`) / `5,237` NPT-CR (`1.09×`) / `5,689` M=2 (`1.03×`); BACE `70k` `3,950` NVT (`+5.5%`) / `3,645` NPT-MC / `3,909` NPT-CR (`1.06×`) / `4,141` M=2 (`1.00×`); ApoA1 `92.2k` `2,971` NVT (`+5.4%`, `1.03×`) / `2,750` NPT-MC (`1.05×`) / `2,906` NPT-CR (`1.11×`) / `3,131` M=2 (`1.09×`) / `2,963` CSVR; Water `100k` `3,155` NVT / `2,850` NPT-MC (`1.00×`) / `3,138` NPT-CR (`1.11×`) / `3,340` M=2 (`1.04×`).
  - **Full lattice dispersion `LJPME 0.70 nm` (`15 / 15` `M=1` & `20 / 20` incl. `M=2` faster than `OPcuPO`, `1.19×–1.71×`, and `3.01×–4.32×` faster than stock OpenMM):** DHFR `9,980` NVT (`+12.8%`) / `8,871` NPT-MC / `9,490` NPT-CR / `10,681` M=2 (`+11.8%`) / `9,139` at `tol = 1e-4` (`48³`, `P=5`, `+12.0%`); TYK2 `5,529` NVT / `5,173` NPT-MC / `5,466` NPT-CR (`1.71×` `OPcuPO`) / `6,163` M=2; BACE `4,038` NVT / `3,756` NPT-MC / `3,952` NPT-CR / `4,474` M=2; ApoA1 `2,887` NVT / `2,694` NPT-MC / `2,817` NPT-CR / `3,241` M=2; Water `100k` `3,330` NVT / `3,037` NPT-MC / `3,282` NPT-CR (`4.32×` stock OpenMM) / `3,769` M=2.
  - **General fluids & exact force accuracy (`#1` on `6 / 6` vs. `128³ Float64` Ewald):** Argon `10k` `46,302` NVE (`:ell`, `1.48×` `OPcuPO`, `1.35×` GROMACS), Argon `100k` `8,149` NVE (`1.54×` `OPcuPO`, `1.21×` GROMACS), SPC/E `30k` `0.90 nm` `8,777` NVT / `8,094` NPT-MC (`1.02×` `OPcuPO`) / `8,775` NPT-CR (`1.82×` GROMACS) and `1.00 nm` `7,801` NVT (`1.19×` `OPcuPO`) / `7,689` NPT-CR (`1.69×` GROMACS), `5 M NaCl` `31.8k` `1.00 nm` `6,477` NVT (`1.01×` `OPcuPO`) / `6,389` NPT-CR (`1.53×` GROMACS).
- **Full verification:** All 30 CPU test files (`217,977` assertions, `0` failures, `0` errors) and GPU feature/verification suites (including `26/26` hot `Float32` & `DF64` `:mixed` kernels at `0 B` PTX `.local` spill, `test_v15_gpu.jl` `183/183`, `test_w2_mc_oop_gpu.jl` `64/64`, `test_w2_npt_superbatch_gpu.jl` `252/252`) pass cleanly alongside CI static hygiene and strict `Documenter.jl` builds.

## 1.2.0 — 2026-12-04

### Reciprocal-space (`P >= 5`) & dual-mesh LJPME acceleration

- **Single-tile sequential SMEM dual-mesh spread & gather for `P ∈ {4, 5, 6}` (`DualSpreadP56.jl`, `DualGatherP56.jl`, `DualSpread.jl`, `DualGather.jl`):** Reuses one shared tile across Coulomb (`q`) and dispersion (`s6`) passes (halving SMEM footprint for 100% SMEM hit on `P = 5, 6`) and compacts dispersion-active heavy atoms (`s6 != 0`) via warp ballot + `POPC` prefix sum (`tpa2` split z-planes when `1 <= nd <= 32`) so hydrogens do zero dispersion work.
- **Single-mesh `P = 6` SMEM spread & `posq` / `bc` wiring (`SpreadP6.jl`, `SpreadSmem.jl`, `GatherSmem.jl`):** Added dedicated `P = 6` SMEM spread kernels and extended packed `posq`, `s6_slot`, and supercluster-center (`bc`) fast paths across `P = 5` and `P = 6`.
- **Expanded shared-memory 3D `CompactFFT` (`Plan.jl`):** Raised `_COMPACT_FFT_MAX_DIM` from `128` to `256` with mixed-radix support covering large cubic and elongated slab meshes.

### Direct-space tables, pure-LJ path & slab geometry

- **Uniform-`r²` piecewise cubic direct-space tables (`PairTableF32.jl`, `PairKernelsF32Eval.jl`):** Added `PiecewiseCubicTableF32` (`LDG.128` + 3 FMAs, with exact integrated energy table) for `Float32` Coulomb and dispersion splittings (`NF >= 7`), replacing high-degree Horner polynomial evaluation on hot direct-space kernels.
- **Pure-LJ `DIRECT_IR2` fast path & zero-spill enforcement (`PairKernelsF32.jl`, `PairKernelsF32Fast.jl`, `ListPrune.jl`):** Eliminated `rsqrt` on uncharged unshifted LJ pairs, hardened Warp 2 branchless shift-vector loading in `ListPrune.jl`, converted remaining `shfl_*_sync` offsets to `UInt32`, and routed per-warp `Float64` accumulators on `DISP && (E_SC || VT)` to SMEM so all hot `Float32` pair kernels maintain **`0 B` PTX + SASS local memory**.
- **Slab-aware cluster gridding (`ListCluster.jl`, `EngineBuild.jl`):** Improved cluster cell aspect ratios on elongated liquid–vapor slab boxes.

### Numerical accuracy & precision hardening

- **Default `DF64` precision for `ConstraintClusters` (`ConstraintClusters.jl`, `FloatFloat.jl`, `SoluteConstraintDF64.jl`, `WaterPolicy.jl`):** Upgraded `ConstraintClusters` (`ConstraintClusterSpec`, `HBondConstraints`) to `constraint_mode = :df64` by default on `Float32` states (`:f64` for `Float64` or `constraint_f64=true`, `:f32` opt-in), matching `RigidWaterConstraint(settle_mode = :df64)`.
- **Composition-weighted Rank-1 SVD Lorentz–Berthelot dispersion charges (`PairTableF32.jl`, `DispersionCoupling.jl`, `ClusterCoupling.jl`):** Computes optimal nonnegative mesh weights `s6_a >= 0` minimizing composition-weighted `(c6_ab - s6_a s6_b)²` for non-geometric LJ tables, cutting heterogeneous LB cross-term reciprocal error **15.6×** (`36.53%` → `2.35%`) and Frobenius error **4.3×** (`10.37%` → `2.40%`) at zero runtime cost.
- **Consistent `eps_mesh = eps / 8` dispersion mesh margin (`Dispersion.jl`):** Applied `eps / 8` consistently across both `c2_dispersion_order_for_tolerance` and `b2_window_for_precision`.
- **`Float64` unwrapped coordinates (`SimulationState.jl`, `CellUpdates.jl`, `Unwrap.jl`):** Upgraded `rx_unwrap`, `ry_unwrap`, and `rz_unwrap` to `Float64` even on `Float32` states, eliminating `Float32` displacement stagnation at large cumulative displacements (`1.000 nm` lost at $10^4\text{ nm}$ → `4.75e-8 nm` error).
- **`Float64` shadow box in `DeviceCRescale` (`CRescale.jl`, `BarostatTypes.jl`):** Prevents cumulative `Float32` box rounding drift during long NPT runs.
- **Periodic COM linear momentum removal (`COMRemover.jl`, `Thermostats.jl`, `Integrator.jl`):** Added `nstcomm` (default `100` in workflow `CSVR` and `NoseHooverChain`, subtracting $D$ translational DOF; `0` disables; automatically bypassed when `FreezeGroup` or `AbstractExternalPotential` is active; opt-in on low-level `SimulationState` via `set_com_removal!`).

### Engine, integrator, bonded & barostat throughput

- **Algebraic Leapfrog-SETTLE/SHAKE fused VV kernels (`WaterNveCsvrKernels.jl`, `SoluteVVWarpKernels.jl`):** Eliminates redundant intermediate RATTLE solves and `Float32` velocity rounding between steps on `CSVR` and `NVE` (`+40.9%` on DHFR CSVR, `+15.7%` on ApoA1 CSVR).
- **RESPA `M > 1` inner scatter fusion & NPT super-batches (`ClusterSchedule.jl`, `BatchCapture.jl`, `BatchScheduler.jl`, `BarostatGraphs.jl`):** Enabled inner-step `scatter = 1` fusion, dry+bonded `scatter = 1`, and full `BAOAB-RESPA` NPT-MC and NPT-CR super-batches (`+30.9%` on BACE NPT-MC `M=2`, `+15.3%` on BACE NPT-CR `M=2`).
- **Out-of-place MC scaling & `Val(:vtrace)` grouped bonded virial trace (`MCOutOfPlace.jl`, `MCScaleKernels.jl`, `PairKernelsF32MC.jl`, `BondedGroupedKernels.jl`, `Bonded.jl`):** Lowered MC barostat and C-rescale virial-trace overhead, and upgraded `MeshTune` to a 3-pair true median.

### Verified RTX 3090 throughput & validation (`v1.2.0` vs. `v1.1.0`)

- **21 / 21 benchmark configurations faster (`+3.5%` to `+40.9%`, 0 regressions):** DHFR `LJPME 0.70 nm` `P=5` M1 `8,886 steps/s` (`+12.8%`), `RESPA M=2` `9,640 steps/s` (`+8.3%`), `P=6 1e-4` `8,157 steps/s` (`+40.0%`), `ESP CSVR` `9,147 steps/s` (`+40.9%`); BACE `70k` NPT-MC `M=2` `3,872 steps/s` (`+30.9%`), NPT-CR `M=2` `3,997 steps/s` (`+15.3%`); ApoA1 `92k` `LJPME` `2,718 steps/s` (`+13.4%`), `CSVR` `2,842 steps/s` (`+15.7%`); Water `100k` `LJPME` `3,175 steps/s` (`+16.2%`); Planar Water Slab `2,700` `1e-4` `15,184 steps/s` (`+34.8%`).
- **Full verification:** All 145 test files (`54,947` CPU assertions + 132 GPU suites including `test_v12_accuracy_and_speed_gpu.jl` `106/106`) pass with `0` failures and `0` errors; all 4 NVIDIA `compute-sanitizer` tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`) pass with `0` errors; strict `Documenter.jl` build and static hygiene gates pass.

## 1.1.0 — 2026-12-02

### Fewest-PSWF $C^2$ radial splits & charge+dipole-conserving $B_2 * g$ windows

- **Fewest-PSWF $C^2$ radial splits (`Prolates.jl`, `Splits.jl`, `DispersionSplits.jl`, `Quadrature.jl`):** Added `FewestPSWFC2Split` (3 even PSWFs for $\nu = 1$ Coulomb via Theorem 3.3 of Jiang, Liang & Lu, [arXiv:2611.23737](https://arxiv.org/abs/2611.23737)) and `FewestPSWFC2DispersionSplit` (4 even PSWFs for $\nu = 6$ dispersion, calibrated directly to true $1/r^6$ truncation error via `fewest_pswf_c2_dispersion_shape` with cancellation-free Legendre series), achieving narrower reciprocal-space bandwidths with $C^2$ continuity at $r_c$.
- **Charge+dipole-conserving $B_2 * g$ spreading/interpolation windows (`SIKernelData.jl`, `SIWindows.jl`, `PiecewiseMeshOps.jl`, `si_kernels_even.bin`):** Embedded all 43 `flatironinstitute/pme_kernels` $\phi_P^* = B_2 * g$ kernels ($P = 4..10$, $\varepsilon = 10^{-2}..10^{-8}$, Apache-2.0) as `B2ProlateWindow` with GPU `ProlatePiecewiseStencil` evaluation via uniform sub-interval quintic $C^2$-Hermite LUTs (`6×T` in `CUDA.Const`, `M = 32` in `Float32`, `M = 128` in `Float64`; `0 B` extra PTX `.local` spill) and branchless half-kernel adapters across all single-mesh and dual-mesh SMEM/strided kernels.
- **Upgraded `ESP(continuity=:c2)` and `DispersionESP` defaults (`ElectrostaticsSpecs.jl`, `Dispersion.jl`, `AutoTune.jl`, `Forces.jl`, `Solver.jl`, `DispersionSolver.jl`, `ElectrostaticsGSD.jl`):** Promoted `kernel = :b2` as the default for `ESP(continuity=:c2)` and `DispersionESP` while keeping `kernel = :slepian` selectable for legacy workflows and preserving full GSD round-trip backward compatibility (new method codes `8/9` Coulomb and `5/6` Dispersion alongside legacy `6/7` and `3/4`).
- **Measured RTX 3090 gains (`Float32`):** On 24,000-atom rigid SPC/E liquid water (`tol = 1e-4`, `dt = 2 fs`), end-to-end throughput rises **+28.6%** (`7,383 → 9,494 steps/s`) while force error drops **2.66×** (`1.72e-4 → 6.46e-5`, using $P = 5$ instead of $P = 6$); co-gridded `ESP + DispersionESP` speeds up **+13.0%** (`5,200 → 5,876 steps/s`). Dipole conservation eliminates $O(L)$ large-box drift (**11.3×** lower error at $L = 20\text{ nm}$) and reduces 10,000-step rigid SPC/E NVE energy drift **60.7×** (`1.13e-4 → 1.86e-6`). On $1/r^6$ `DispersionESP` (`tol = 1e-4`), two-Argon 2.5 nm force error drops **9.5×** (`47.25% → 4.99%`) while interfacial slab MD throughput rises **+10.8%** (`6,481 → 7,184 steps/s`).

### Reciprocal influence-function accuracy & verification

- **Exact $n = +2$ alias row & relative Nyquist gating in `c2fast` (`Kernels.jl`):** Extended `_influence_alias_c2fast_kernel!` with the $n = +2$ alias row and relative Nyquist gating (`1.0f-11 * (u_0sq + u_msq)`), reloading `|n| = 2` entries from L1 after the 27-term core loop to preserve `<= 32 B` local memory while dropping `Float32` Coulomb `c2fast` error to `7.1e-8` (`< 1 ULP`).
- **Testing & sanitizer verification:** Added CPU (`test/test_pme_kernels_cpu.jl`, 12,856 assertions) and GPU (`test/test_pme_kernels_gpu.jl`, 52 assertions) suites registered in `test/runtests.jl`, verified at `0` errors under `compute-sanitizer --tool memcheck --error-exitcode=99`, alongside `test_static_hygiene_cpu.jl` (`11/11`) and `test_fast_npt_gpu.jl` (`76/76`).

## 1.0.5 — 2026-12-01

### Direct-space performance & small-box kernel optimizations

- **Small-box F32-shift path relaxation & exact per-tile safety check (`EngineTypes.jl`, `ListExclusions.jl`, `ListBuild.jl`):** Relaxed `_use_f32_shift_active` from the conservative `min(L) >= 3 * rlist` threshold to the true minimum-image regime (`min(L) > 2 * rlist` with `skin < 0.25 * min(L)`), enabling both the `F32-shift` tile-split pair kernels and fused SETTLE+`posq` packing / `use_posq_mesh` for compact boxes with large cutoffs (e.g., 4,096-water `4.967³ nm` at $r_c = 1.50\text{–}2.00\text{ nm}$). Replaced the overly conservative worst-case tile check `2*(hSx + hcx) + safe_pad < L` (`safe_pad ≈ 2.1*rlist + 1.1*prune_buffer`) with the exact per-tile center-separation bound `dcx + hSx + hcx + safe_pad < L` (`safe_pad = 1.1 * (rmax + skin + prune_buffer)`), preserving full NPT/MC box-compression safety while routing only genuine half-box straddling tiles to `sh_id == 27`.
- **Lean tile-split fast/slow kernels for `:force_switch` (`EngineLaunch.jl`, `PairKernelsF32Split.jl`, `PairKernelsF32Eval.jl`):** Added compile-time `VDWMOD == 1` (`:force_switch`, `!DISP`) support to `_cluster_pair_kernel_f32shift_fast_clean!` and `_cluster_pair_kernel_f32shift_slow_flat!` for both `LJ_UNIFORM` and `LJ_TABLE_SHARED` with zero overhead on `VDWMOD == 0` and **`0 B` PTX local-memory spills** at `maxregs=64` (`62–63` registers).

### Spectral quadrature accuracy & numerical stability

- **Dynamic high-$k$ prolate quadrature scaling (`Splits.jl`, `DispersionSplits.jl`, `DispersionSolver.jl`, `Refresh.jl`, `SpectralTables.jl`):** Added `_required_prolate_nquad` / `_dispersion_quadrature` / `_prolate_quadrature` so manually forced ultra-fine custom meshes reaching $k_{\max} r_c > 300$ automatically scale Gauss–Legendre quadrature order beyond the default `nquad = 128` (eliminating oscillatory aliasing above $k r_c \approx 400$ for both `C2ProlateDispersionSplit` and Coulomb `ProlateSplit` / `C2ProlateSplit`), while reusing default buffers with zero overhead on auto-tuned meshes. Added `nquad >= 16` constructor validation.
- **Small-$z$ cancellation fix in `_phi6_gauss_host` and `_pf6_gauss_host` (`DispersionSplits.jl`):** Extended the 29-term Taylor branch from `z < 1e-3` to `z < 0.5`, eliminating a `~2.6e-7` catastrophic-cancellation discontinuity at `z = 1e-3` in `1 - g_ess(z)` during `C2ProlateDispersionSplit` spectral quadrature construction.

### Testing & verification

- Added CPU high-$k$ spectral quadrature tests (`test/test_v105_quadrature_cpu.jl`, 47 assertions) and GPU optimization parity, NPT compression safety, rigid-water NVE stability, `0 B` PTX spill gates, and high-$k$ GPU solver tests (`test/test_v105_optimizations_gpu.jl`, 74 assertions), registered in `test/runtests.jl`.
- Updated `test/test_w3_direct_pairs_gpu.jl` to re-split `m8w_fast`/`slow_tiles` after manually forcing `sh_id == 27` in `cjw` now that compact boxes activate fast-shift tiles.

## 1.0.1 — 2026-11-30

### GPU kernel, memory, capacity & engine bug fixes

- **Closure-free GPU PBC wrapping (`Definitions.jl`):** Lifted `_wrap_pbc2_kernel!` and `_wrap_pbc3_kernel!` out of closures inside `wrap_pbc2!` and `wrap_pbc3!` to eliminate `Core.Box` captures that prevented GPU compilation, and added zero-`N` early returns and `DimensionMismatch` length guards.
- **Zero-initialized `ClusterPairList` buffers (`ListTypes.jl`):** Initialized displacement reference arrays (`rx0`–`pz0`) and ordering buffers (`slot_of`, `order`) to eliminate 3,328 `compute-sanitizer --tool initcheck` uninitialized VRAM reads before first build.
- **Split slow-tile capacity preservation & graph recapture (`ListTypes.jl`, `Engine.jl`):** Preserved `ClusterPairList.slow_cap` across outer-list reallocations in `_alloc_entries!` and added `slow_cap` to `engine_capacity_sig` so cached CUDA graphs recapture whenever `slow_tiles` grows during fallback or recovery.
- **Live `MeshTune` convergence on rotating-phase NPT super-batches (`EngineBuild.jl`):** Honored `MeshTune.brepeat` in `_tuned_batch_launch!` so batch tuning converges within ~150 steps on NPT super-batches with `K % nstlist != 0` instead of stalling across multiple LCM cycles.
- **Zero-`N` CUDA launch safety:** Guarded all unguarded `min(256, N)` / `cld(N, threads)` GPU launch sites (`SimulationCore`, `BondedGroupedKernels`, `CollisionAPI`, `EnergyAccumulation`, `Minimization`, `Virial`) against empty arrays.

### Runtime, API & static-analysis fixes

- **Cluster anchor hints for uniform bonds (`ClusterCoupling.jl`):** Fixed `_cluster_anchor_hints` reading `st.bonding.r0` instead of `st.bonding.params.r0` / `R0` (`FieldError` on `HarmonicBond` / `FENEBond`).
- **Ideal-gas small-box construction (`SimulationBuild.jl`):** Passed zero neighbor cutoff to `AllPairsNeighbors` when `nonbonded === :none`, `pair_potential === nothing`, and `neighbor_cutoff === nothing`.
- **Loose-tolerance `ESP` window shape (`ElectrostaticsSpecs.jl`):** Enforced `P <= Electrostatics.max_prolate_order(c)` in `esp_window_shape` (matching `c2_esp_window_shape`) so `ESP` with `tolerance > 3.5e-3` and `tune_electrostatics` succeed cleanly.
- **Input validation & fallbacks:** Enforced positive finite `dt` across all `validate_integrator_inputs!` methods (`SimulationCore.jl`), added the missing `effective_settle_mode(::Type{T})` fallback (`WaterConstants.jl`), rejected `Bool` masks in `ParticleGroups.Indices` with `ArgumentError`, and threw `ArgumentError` (instead of `TypeError`) on invalid `evaluate_bonded!` mode symbols (`BondedTermsCore.jl`).
- **Aqua & JET hygiene:** Eliminated all 10 method ambiguities (`FloatFloat.jl`, `BondedTermsCore.jl`), removed host `Core.Box` captures and type instabilities (`RigidWaterCoupling.jl`, `Minimization.jl`, `PairTableF32.jl`, `GSDFrameWrite.jl`, `Forces.jl`, `Barostats.jl`), and added `Printf` / `Random` stdlib `[compat]` entries in `Project.toml`.

### Testing, coverage & CI hardening

- Added zero-extra-dependency CPU static hygiene & export-coverage gates (`test_static_hygiene_cpu.jl`, `test_public_exports_cpu.jl`), GPU public-export and adversarial edge-case / 10k-step VRAM-stability suites (`test_public_exports_gpu.jl`, `test_adversarial_edge_cases_gpu.jl`), and targeted CPU/GPU coverage-gap suites (`test_coverage_gaps_cpu.jl`, `test_coverage_gaps_gpu.jl`).
- Added 4-tool NVIDIA `compute-sanitizer` smoke & direct-kernel scripts (`scripts/sanitizer_smoke.jl`, `scripts/sanitizer_direct_kernels.jl`) and a nightly self-hosted GPU sanitizer workflow (`.github/workflows/ci-gpu-nightly-sanitizers.yml`), verified at `0` errors across `memcheck`, `initcheck`, `synccheck`, and `racecheck`.

## 1.0.0 — 2026-11-28

### Architecture consolidation, code hygiene & modularity

- Decomposed all monolithic GPU modules into a strict acyclic include DAG with
  every file under `src/` at `≤ 695` lines across `222` `.jl` files (down from
  `> 3,500`-line files):
  - `src/engine/barostat/` (`8` files), `src/engine/water/` (`9` files),
    `src/engine/state/` (`5` files), `src/engine/cluster/` (`3` files),
    `src/engine/run/` (`3` files), `src/clusterpairs/` (`14` files),
    `src/electrostatics/` & `src/electrostatics/fft/` (`15` files),
    `src/constraints/` (`7` files), `src/neighbors/` (`6` files),
    `src/workflow/` (`15` files).
- Retired `~7,700` net lines of dead/legacy code (`CellMatrix*.jl`, legacy
  `Initialize.jl`, `Thermostats.jl`, broken `CSVWriter`/`XYZWriter`, unused
  scratch buffers and dead kernels) and collapsed `51` scattered global `Ref`
  configuration flags into a single typed `EngineConfig` (`DEFAULT_ENGINE_CONFIG`,
  `engine_config`, `with_engine_config`, including `mts_mesh_interval`) plus
  `StepCaptureOpts`.
- Enforced strict CUDA kernel hygiene across the entire `src/` tree: `0`
  non-comment `CUDA.@atomic` calls outside `src/gpu/RelaxedAtomics.jl`, `0`
  `@noinline` device annotations, `0` method ambiguities, and `0 B` PTX `.local`
  register spills on all hot `Float32` kernels.
- Converted `Workflow.Writer` and `Workflow.Observable` dispatch to open
  multiple-dispatch protocols (`WriterProtocol.jl`, `ObservableProtocol.jl`).

### Extensibility & high-level `Workflow` completeness

- **Native-Julia GPU external potentials (`AbstractExternalPotential`):**
  Added `:additive` composition mode (alongside `:replace`), optional virial
  reporting (`provides_virial`), energy-only queries (`external_energy`),
  CUDA-graph-capturable device kernels (`is_device_capturable` +
  `enqueue_external_forces!`, zero host callbacks per step), optional neighbor
  list requests (`needs_neighbor_list`), and direct `FIRE` minimization and
  NPT barostat (`DeviceCRescale` & `MonteCarloBarostat`) integration.
- **Zero-overhead custom 2D/3D GPU pair potentials (`AbstractPairPotential`):**
  New `MorsePotential` and `YukawaPotential` built-ins and user-extensible
  isbits pair models (`pair_cutoff`, `pair_data`, `pair_context`, `pair_eval`,
  `pair_self_energy`, `sorted_particle_arrays`) with full `spatial_reorder=true`
  support.
- **High-level `Workflow` feature parity & analytical auto-tuners:** Exposed
  GPU-resident `StochasticCellRescaling` and `MonteCarloBarostat` (`:isotropic`,
  `:semiisotropic`, `:z`; `:atoms` / `:molecules`), `PressureObservable`
  (including `surface_tension`), `BoxObservable`, `InMemoryWriter(observables=...)`,
  `ExternalPotentialForce`, `RigidWaterConstraint`, `ConstraintClusterSpec`,
  `HBondConstraints`, `FreezeGroup`, opt-in `CellList(spatial_reorder=...)`,
  uniform collision-rate Langevin coupling (`Langevin(...; friction_rate=...)` /
  `tau=...`, `Filters.set_friction_rate!`), Páll–Hess `verlet_buffer_skin` and
  `tune_pme_parameters` (`AutoTune.jl`), and opt-in symplectic reciprocal-space
  **`BAOAB-RESPA` / `r-RESPA`** (`mts_mesh_interval`, `RespaStabilityReport`,
  `check_respa_stability`, `respa_engine_config`).

### General-purpose performance & GPU engine advances

- **Flat CUDA graphs, super-batching & fusion:** Native flat CUDA graph capture
  (`CUDA.capture!` + `cuStreamBeginCaptureToGraph`), multi-cycle `K=40`/`K=50`
  batching with `CUDA.upload(exec)`, internal batch `:prune` fast-path
  (`prune_no_build`), symmetric warm-both-sides `MeshTune`, fused inter-step
  BAOAB + `FUSED_POSQ` + scatter-into-BAOAB execution (covering rigid water,
  solute `ConstraintClusters` with `stars` and `general.n > 0`, and dry
  `:cluster` systems), rigid-water `CSVR` & `NVE` inter-step fusion, 2D ELL
  control-kernel fusion (`+25%` on 2D WCA), 1-kernel FENE (`+23%`), and
  shared-memory zero-division general coupled constraints (`GeneralKernels.jl`,
  `2.00×–2.45×` faster, `0 B` spills).
- **Direct-space `ClusterPairs` engine:**
  - **Short-range molecule-anchored clustering (`ListCluster.jl`, `ClusterCoupling.jl`):**
    Anchors rigid waters, short `ConstraintClusters` stars, and terminal bonded
    leaves during column/octant assignment while storing exact real coordinates
    and AABBs, cutting off-diagonal exclusion tiles by **`43.6%–62.1%`** with
    zero overhead on unbonded systems.
  - **Tile-split `fast_clean` + bounded grid-stride `slow_flat` (`PairKernelsF32Split.jl`):**
    Splits exclusion-free and exclusion-bearing tiles in `compact_split` /
    `rebuild_split` with `CL_ERR_SLOW_CAPACITY` recovery, merges same-image
    self-`C₈` triangles into unified `sh_id == 28` circular 28-pair tiles, skips
    zero-LJ rows via `i_lj_bits` / SMEM `stb`, and uses direct-`r²` monomial
    evaluation conditioned strictly at `≤ 2.5e-7`.
  - **Deferred-check clamped `:fixed64` accumulation (`SlotPackScatter.jl`):**
    4-instruction clamped `_f32_to_i64_clamped_rni` (`±2⁶⁰`) + 3-instruction
    sticky NaN-preserving `_fmax_nan_abs_f32` checked once at CTA epilogue,
    with 0-ULP `Float32` readback and non-fatal `CL_ERR_FIXED64_OVERFLOW`
    handling.
  - **Prune, build & `DualRC`:** `P5_128t_nosph_notr` AABB-only F32 list prune
    (`0 B` spills), 1-kernel `L.order` compaction, `DualRC` fast path
    (`PairKernelsF32DualRC.jl`), fused intra-`C₈` zero-LJ segregation (`Val(SEG_ZLJ)`),
    and compacted Lorentz–Berthelot / OPLS-AA separable pair tables.
- **Electrostatics & `CompactFFT`:** Orthorhombic octant `G_oct`/`Vc_oct`,
  coalesced `posq` + slot `s6` mesh spread/gather, even-preferring smooth mesh
  snapping, `P = 5` Int32-SMEM spread (`SpreadSmem.jl`), `CompactPencilFFTPlan`
  up to `128³` with `0 B`-spill MC energy split (`PencilEnergyKernels.jl`), and
  symplectic `f_scale` RESPA gather kernels.
- **Out-of-place energy-only NPT-MC & 3-axis parallel Euler scaling:**
  Zero-restore out-of-place trial graphs (`MCOutOfPlace.jl`, `PairKernelsF32MC.jl`)
  paired with 3-axis parallel Euler-tour large-molecule COM scaling
  (`MCScaleKernels.jl`: `40 KB` `Int16` SMEM up to `10,241` atoms + unlimited
  zero-extra-VRAM global fallback, `0 B` spills).

### Correctness, unit invariance, tutorials & documentation

- Fixed exact Leimkuhler–Matthews constrained-BAOAB velocity projections
  (`B2+RATTLE+B1+RATTLE+O+RATTLE+A12+SHAKE`), `ConstraintClusters` `Float32`
  star-table & launch-config handling, exact `Float64` `sqrt` in harmonic bonds,
  and ~52 audited edge-case bugs across `NHC`, `Philox._open01`, `CSVR`, `Freeze`,
  adaptive power-of-two `:fixed64` scaling (SI-safe down to `1e-20`),
  `DeviceCRescale` grid re-centering, `DispersionESP`, and `Workflow`/`GSD` IO.
- Shipped **14 literature-backed GPU validation tutorials** (`tutorials/T01`–`T14`,
  `docs/src/tutorials/`) with block-averaged error bars, Fresnel studio
  snapshots, and live-observable dashboard movies, hosted on a `DocumenterVitepress`
  site with strict `checkdocs = :exports` (`0` errors, `0` warnings),
  `ARCHITECTURE.md`, and `5` developer guides under `docs/src/developer/`.
- Added self-contained synthetic biomolecular fixtures (`test/fixtures_biomolecular.jl`),
  `41,620` host CPU test checks, `583`-check generalization & unit-invariance GPU
  tests, `0`-error `compute-sanitizer --tool memcheck` passes, and verified `6/6`
  `#1` single-frame force accuracy parity (`0` NaNs) against an exact `128³ Float64`
  Ewald reference.

### Measured GPU throughput (RTX 3090, `Float32`, `:fixed64`, `steps/s`)

- **Truncated-LJ `PME 0.90 nm` biomolecular & `100k`-water (`4 fs` HMR, `M=1` zero-MTS & opt-in `M=2` RESPA):**
  - `dhfr` (`23.6k`): NVT **`9,916`** (`1.076×` `OPcuPO`), NPT-MC **`8,961`** (`1.074×`), NPT-CR **`9,308`** (`1.115×`), NVT `M=2` **`9,892`** (`1.073×`)
  - `tyk2` (`48.9k`): NVT **`5,494`** (`99.9%` `OPcuPO`), NPT-MC **`5,115`** (`1.066×`), NPT-CR **`5,423`** (`1.130×`), NVT `M=2` **`5,608`** (`1.019×`)
  - `bace` (`70.0k`): NVT **`4,078`** (`98.4%` `OPcuPO`), NPT-MC **`3,836`** (`1.043×`), NPT-CR **`4,093`** (`1.113×`), NVT `M=2` **`4,179`** (`1.009×`)
  - `apoa1` (`92.2k`): NVT **`3,012`** (`1.047×` `OPcuPO`), NPT-MC **`2,841`** (`1.090×`), NPT-CR **`2,943`** (`1.129×`), NVT `M=2` **`3,115`** (`1.082×`)
  - `water_100k` (`100k`): NVT **`3,279`** (`1.019×` `OPcuPO`), NPT-MC **`3,054`** (`1.077×`), NPT-CR **`3,278`** (`1.156×`), NVT `M=2` **`3,437`** (`1.068×`)
- **Full lattice dispersion `LJPME 0.70 nm` (`1.22×–1.30×` `OPcuPO` at `M=1`; `1.37×–1.48×` at `M=2` RESPA):**
  - `dhfr` (`23.6k`): NVT `M=1` **`9,772`** (`1.30×`) / `M=2` **`10,312`** (`1.37×`)
  - `apoa1` (`92.2k`): NVT `M=1` **`2,819`** (`1.22×`) / `M=2` **`3,168`** (`1.37×`)
  - `water_100k` (`100k`): NVT `M=1` **`3,233`** (`1.26×`) / `M=2` **`3,792`** (`1.48×`)
- **General-purpose suite (`0.90 nm` PME & pure LJ; `1.83×–1.89×` faster than `GROMACS 2026.2 GPU` on aqueous/electrolyte systems):**
  - SPC/E rigid water (`30k`, `0.90 nm`): NVT BAOAB **`9,420`** (`1.031×` `OPcuPO`), NPT-MC **`8,561`** (`1.080×` `OPcuPO`), NVT CSVR **`9,306`** (`1.83×` `GROMACS`), NPT-CR **`9,158`** (`1.155×` `OPcuPO`, `1.89×` `GROMACS`).
  - 5M NaCl (`31.8k`, `0.90 nm`): NVT BAOAB **`8,482`** (`95.9%` `OPcuPO`), NPT-MC **`7,771`** (`99.8%` `OPcuPO`), NVT CSVR **`8,439`** (`1.83×` `GROMACS`), NPT-CR **`8,361`** (`1.074×` `OPcuPO`, `1.89×` `GROMACS`).
  - Pure Argon (`:ell` fused): `10k` NVE **`44,905`** (`1.44×` `OPcuPO`, `1.31×` `GROMACS`), NVT CSVR **`34,534`** (`1.83×` `GROMACS`); `100k` NVE **`8,079`** (`1.52×` `OPcuPO`, `1.20×` `GROMACS`), NVT CSVR **`7,294`** (`2.13×` `GROMACS`), NVT BAOAB **`7,738`** (`1.34×` `OPcuPO`).

## 0.9.0 — 2026-11-22

### Long-range electrostatics and compact 3D FFT

- Exact `P = 4` degree-7 `C²(ℝ)` partition-of-unity assignment window (`W ≥ 0`,
  `Σ W ≡ 1`) for `ESP(continuity=:c2)` and `DispersionESP` at
  `tolerance > 2.5e-4` (`P = 5..16` unchanged for tighter tolerances), paired
  with specialized scaled-`Int32` hardware-atomic shared-memory spreading and
  56-register dual-mesh gathering (`Float32` force RMSE `2.70e-4 – 3.93e-4`
  across biomolecular and water benchmarks, `Float64` `< 1e-12`).
- Native 3-kernel shared-memory 3D FFT + fused spectral solve
  (`Electrostatics.CompactFFT`) for all 2–3–5–7 smooth meshes with
  `4 ≤ K₁, K₂, K₃ ≤ 64` on both single-field and fused dual-mesh `(q, √c6)`
  solvers, eliminating cuFFT launch overhead with zero register spills and
  round-off parity (`~1e-16` Float64 / `~1e-7` Float32) against cuFFT.

### Direct-space cluster-pair engine

- Packed `NTuple{4,Float32}` `(x, y, z, q)` slot layout and `Float32`-shift
  minimum-image evaluation in direct-space pair kernels (`64` registers, zero
  spills), 8-warp AABB `Float32` tile pruning, AoS `(3, nslot)` slot force
  accumulation, split rebuild-only vs. per-step slot packing (`_pack_static!` /
  `_pack_coords!`), tolerance-aware `Float32` pair polynomials (`11 → 9` Horner
  terms for `tolerance ≥ 1e-4`), branchless NVPTX `_to_fixed64`
  (`cvt.rni.s64.f32`), and bounded exception launches.

### Batched CUDA-graph execution, constraints, barostats, and pure-LJ pipeline

- New exported `step_many!(st, spec, dt, nsteps; compute_energy=false)` and
  automatic `K`-step unconditional batched CUDA graphs inside `Workflow.run!`
  across un-sampled intervals (splitting cleanly at barostat, observable,
  and host-hook boundaries with bit-exact parity relative to single-step
  `step!`).
- Precomputed rigid-water BAOAB/SETTLE constants with reduced-register
  (`56`-reg Float32 / `72`-reg Float64) closed-form SETTLE/RATTLE, fused
  single-launch analytical `ConstraintClusters` kernels (`X–H`, `X–H₂`,
  `X–H₃`, `X–H₄`) overlapping concurrently with `WaterFastPath` inside step
  CUDA graphs.
- Parallel O(1)-pass shared-memory Euler-tour molecular PBC coordinate scaling
  in `MonteCarloBarostat` (`scale=:molecules`, automatic level-BFS fallback for
  molecules with `> 4096` atoms) and low-overhead `mc_fast_graph` execution.
- Tightened `:ell` pure-LJ fused CSVR `K`-step batching with sibling device
  draws inside `K = 20` step graphs and a 46-register precomputed CSVR prefix
  kernel.

### Measured GPU throughput (RTX 3090, `Float32`, `steps/s`)

- **Pure Argon (`:ell` fused):** `10k` NVE `44,803` (`1.30×` GROMACS GPU,
  `1.43×` OpenMM + cuPotential), NVT CSVR `34,028` (`1.80×` GROMACS GPU);
  `100k` NVE `8,036` (`1.19×` GROMACS GPU, `1.52×` OpenMM + cuPotential),
  NVT CSVR `7,475` (`2.19×` GROMACS GPU), NVT BAOAB `5,954` (`1.03×` OpenMM +
  cuPotential).
- **SPC/E rigid water (`30k` atoms, `2 fs`, `298 K`, `rc = 0.90 / 1.00 nm`):**
  NVT CSVR `5,927 / 5,273` (`1.11–1.44×` GROMACS GPU), NPT C-rescale
  `5,310 / 4,773` (`1.05–1.33×` GROMACS GPU), NVT BAOAB `6,056 / 5,378`,
  NPT MC `4,825 / 4,330`.
- **5M aqueous NaCl (`31.8k` atoms, `2 fs`, `298 K`, `rc = 0.90 / 1.00 nm`):**
  NVT CSVR `5,432 / 4,879` (`1.12–1.26×` GROMACS GPU), NPT C-rescale
  `4,878 / 4,450` (`1.06–1.19×` GROMACS GPU), NVT BAOAB `5,542 / 4,974`,
  NPT MC `4,469 / 4,062`.
- **Biomolecular `4 fs` HMR & `100k` water (`ESP(continuity=:c2)` / dual-mesh
  `DispersionESP`):** `dhfr` `5,784` NVT / `5,579` LJPME `0.70 nm` (`74.2%` of
  OpenMM + cuPotential), `tyk2` `3,438` / `3,443` (`81.2%`), `bace`
  `2,709` / `2,607` (`79.8%`), `apoa1` `2,075` / `1,937` (`78.6%`), and
  `water_100k` `2,220` / `2,140` (`83.4%`).

### Fixed

- Guarded pending cluster neighbor-list builds against `:fast` and `:prune`
  steps after box updates or capacity tightening (`build_pending`), preventing
  stale row-offset reads on host-scheduled runs.
- Included runtime engine feature toggles in the CUDA-graph cache fingerprint
  so toggle changes always rebuild cleanly.

## 0.8.0 — 2026-11-22

### Long-range electrostatics and lattice dispersion

- `ESP` now accepts `continuity=:c2` (default `:c0`), using Slepian generalized
  prolates (`(1 − x²)² φ(x)` for the radial split, `(1 − y²)³ φ(y)` for the
  assignment window) so forces and force derivatives remain continuous across
  both the real-space cutoff and grid-plane crossings.
- New long-range `1/r⁶` lattice-dispersion solvers `DispersionESP` (C² prolate)
  and `DispersionPME` (Essmann/Wennberg Gaussian), including the mandatory
  `k = 0` energy and diagonal virial term, exclusion cancellation,
  Lorentz–Berthelot pair-table support (C²-switched residual), device-resident
  barostat refresh, GSD serialization (`dispersion_from_gsd`), and
  `tune_dispersion`.
- Co-gridded `ESP(continuity=:c2)` and `DispersionESP` automatically execute a
  fused dual-mesh `(q, √c6)` pipeline (single spread, batched 2-field cuFFT,
  single spectral solve, single gather) inside `DeviceEngine` CUDA graphs.
- `LennardJones` and `set_vdw_modifier!` now support C² cutoff switches
  `vdw_modifier=:force_switch` and `:potential_switch` (`switch_distance`) on
  both `:ell` and `:cluster` backends.
- Deterministic 64-bit fixed-point slot force accumulation on `Float32`
  cluster-pair runs (`ClusterPairList(force_accumulation=:fixed64)`,
  `set_force_accumulation!`), eliminating schedule-dependent atomic rounding.

### Biomolecular force-field and ensemble parity

- Per-pair 1–4 Lennard-Jones and Coulomb scaling on the `:cluster` backend via
  4-tuple `(i, j, coul_scale, lj_scale)` exceptions in `attach_electrostatics!`
  or `set_lj_exceptions!`, with exact `DispersionESP` out-of-list cancellation
  and GSD round-trip serialization.
- Closed-form Miyamoto–Kollman SETTLE/RATTLE for rigid three-site water
  (`attach_rigid_water!`) with exact center-of-mass linear impulse conservation
  in state precision (plus opt-in `Float64` promotion), integrated into the
  fused GPU rigid-water step for NVE, single-bath CSVR, and constrained BAOAB
  (Langevin Middle) in both pure water and mixed solute + water systems.
- General analytical holonomic solute constraints (`ConstraintClusters`,
  `attach_constraint_clusters!`) for `X–H`, `X–H₂`, `X–H₃`, and `X–H₄` clusters
  with iterative SHAKE/RATTLE fallback, plus `extract_hbond_constraints` and
  `apply_hmr` helpers for `4 fs` hydrogen mass repartitioning (HMR) runs.
- Non-neutral device-resident `StochasticCellRescaling` NPT barostat with
  dynamic GPU refresh of uniform-background energy `U_bg(V)` and diagonal virial
  `W_bg(V)` (zero CUDA graph recaptures), and device-resident
  `MonteCarloBarostat` (`:isotropic`, `:semiisotropic`, `:z`) with BFS
  molecular center-of-mass scaling (`scale=:molecules`) preserving rigid waters
  and `ConstraintClusters`.

### GPU performance (RTX 3090, `steps/s`)

- Super-cluster shared-memory mesh spreading and 1-thread/atom unrolled SMEM
  mesh gathering (with automatic mesh-density fallback to strided 16-lane
  kernels on sparse meshes).
- Fused mixed solute + rigid-water integration, single-pass grouped bonded
  forces, 1D shared-memory Lorentz–Berthelot pair tables (`ntypes > 16`),
  `Int32` periodic box-fraction slot coordinates with block-shared `inv(L)`,
  FTZ `rsqrt` + SMEM prefolding + unified cutoff select + even/odd Horner
  evaluation, warp-level cutoff tile skip with `maxregs=64` plain / `half4`
  `maxregs=96` sampled pair kernels, 256-thread 4-slice pruning + SMEM-cached
  bounding-box search, and unconditional `:prune`/`:build` CUDA graphs for
  host-scheduled intervals.
- Measured 5-pair speedups on an RTX 3090 (`steps/s`) over the initial
  C²/dispersion baseline (`249cc22`): `dhfr` `+55.3%` (`4,950.6 steps/s`,
  `0.90 nm`) / `+52.4%` (`5,009.0 steps/s`, `0.70 nm` LJPME), `tyk2` `+54.4%`
  (`2,655.6`) / `+45.5%` (`2,767.8`), `bace` `+52.0%` (`2,046.0`) / `+49.2%`
  (`2,116.5`), `apoa1` `+48.6%` (`1,500.7`) / `+48.6%` (`1,520.9`),
  `water_100k` `+31.6%` (`1,617.8`) / `+34.4%` (`1,757.6`), `spce_30k` `+21.2%`
  (`4,483.6`), `slab_15k` `+7.4%` (`6,273.0`), and `nacl_10k` `+0.5%`
  (`8,894.0`).

### Fixed

- Compatibility with `CUDA.jl` 6.5+: `CUDA.capture` now passes `mode=` (falling
  back to `flags=` on older 6.x releases), eliminating deprecation warnings in
  graph capture.
- Added `Dates`, `Statistics`, and `TOML` to `Project.toml` `[extras]` and
  `[targets] test` for clean sandboxed `Pkg.test()` on Julia 1.11/1.12.

## 0.7.0 — 2026-11-16

### Compatibility and documentation

- Julia 1.11 or later is required, matching the minimum supported by GSDFiles.
  The previous Julia 1.10 declaration could not resolve the package dependencies.
- The documentation displays the package logo on every page. The polymer-melt
  showcase appears on the examples page rather than the homepage.

### Workflow

- New `InMemoryWriter` (with `recorded_data` and `empty!`): a scheduled writer
  that keeps positions, unwrapped positions, velocities, forces, total
  energies and the virial tensor in host memory, per-particle data in
  particle-id order. Velocities are refused for Brownian dynamics.
- `LennardJones` takes `vdw_modifier` (`:none`, the default, or
  `:potential_shift`), the workflow form of the `build_simulation` keyword.
  It also applies to a state supplied with `state=`.

### Long-range electrostatics

- The prolate window of `ESP` is evaluated on the device with one polynomial
  per stencil node in Horner form; the force weights are the exact derivative
  of the same polynomial. This replaces the Chebyshev series, which stays as
  the reference evaluation in the tests. The window weights of a particle are
  now shared between the threads of a warp for every window width up to 16
  (before: up to 5). In complete NVE runs of molten NaCl with 10,648 ions on
  an RTX 3090, the steps per second relative to the previous evaluation at
  the same settings are 1.03 at window width 5, 1.17 at width 6 and 1.22 at
  width 8. Forces agree with the Chebyshev reference to round-off.

### Fixed

- Brownian dynamics with zero masses now runs, as the workflow's Brownian
  warning suggests. The engine accepts `mass ≥ 0`; the kinetic energy of
  zero-mass particles is 0. Inertial integrators still require `mass > 0`,
  and the error message no longer refers to Argon.
- `ESP` with a tight tolerance built a prolate window that the precision of
  the state does not resolve, and round-off entered the mesh forces: on
  Float32 states for `tolerance` below about 6e-6 and between 3.3e-5 and
  4.5e-5 (relative force error 7e-4 at `tolerance=1e-6`), on Float64 states
  below about 3e-9 (1.2e-9 at `tolerance=1e-10`). The default window shape
  now depends on the precision of the state (`electrostatics_spec(force, T)`),
  and the solver refuses an explicit window below the bound
  `0.02 eps(T)^(2/3)` on its squared transform at the mesh Nyquist frequency.
  Float32 `tolerance=1e-6` now gives 2.4e-6, Float64 `tolerance=1e-10` gives
  1.7e-10. Settings at the paper's table tolerances (1e-3 to 1e-5) are
  unchanged. The mesh search of `tune_electrostatics` on Float32 states used
  such an unresolved reference and is corrected by the same change.
- `ESP`: the mesh energy jumped whenever a particle moved into the next mesh
  cell. The prolate window was cut at the edge of its support at the value
  ψ(1), about 0.38 × `tolerance` of its peak. The window is now
  `ψ(2x/P) − ψ(1)`: the weights vanish at the edge, the energy is continuous
  (jump at a cell change at `tolerance=1e-3` in Float64: 3.9e-5 relative
  before, 1e-13 now), and the forces remain the exact gradient of the mesh
  energy. There is no run-time cost. In NVE runs of molten NaCl (10,648 ions)
  and SPC/E water (10,000 molecules) with exact pair lists at
  `tolerance=1e-3`, the 95% upper bound of the drift in excess of a converged
  PME run was up to 2.6e-5 k_BT per particle per ps (salt, 1 fs) and 1.9e-5
  per atom (water, 1 fs); it is now below 1e-6 at every timestep tested (0.5,
  1 and 2 fs), and the energy fluctuations are those of the PME run. Runs at
  `tolerance ≤ 1e-4` were at the PME level before and are unchanged. The
  force error at given settings changes: with `ESP(tolerance=ε)` it grows by
  1.5% to 14% on these two systems (most at `tolerance=1e-3`: 1.21e-3 to
  1.38e-3 on the salt); with explicit narrow windows on finer meshes (width
  4–5 on 45³–63³) it stays the same or drops by up to 6%.

### Removed

- `InMemoryLogger`, an exported stub that recorded step numbers only. Use
  `InMemoryWriter`.
- The deprecated, unexported `SimulationCore.step_bd!`. Use `step!` with a
  Brownian spec.
- The internal `LangevinIntegrators` and `BrownianIntegrators` modules. Their
  staged step kernels were no longer called (every step runs on the device
  engine). The parameter types `VVParams`, `BAOABParams`, `BrownianParams` and
  `EMParams` are unchanged and now live in `SimulationCore`.
- The internal switches `Electrostatics.MESH_LINES`,
  `Electrostatics.PROLATE_EVALUATOR` and `ClusterPairs.PRUNE_ONLY`, with the
  code paths that only their non-default values reached: the
  one-thread-per-particle and tiled charge spreading and the
  one-thread-per-particle analytic-differentiation gather (the mesh always
  uses 16 threads per particle), and the combined force-and-prune pass in
  engine steps (pruning is always the distance-only pass). `device_stencil`
  keeps its `evaluator` keyword for the Chebyshev reference.

### Repository layout

- Cross-engine benchmark harnesses and comparison drivers are no longer part
  of the package repository. Test-only helpers previously kept with them now
  live under `test/`.

## 0.6.10 — 2026-10-24

`Project.toml` and `CITATION.cff` share this version; dependency compatibility
bounds are unchanged apart from the new direct `LinearAlgebra` dependency.

### Bonded energies and force evaluation

- Fixed: harmonic bond energies were counted twice in `Epot` (each bond is
  visited from both endpoints of the symmetric bond list). Forces and virials
  were already correct; summed potential and total energies now contain each
  bond once, as FENE already did.
- Fixed: a workflow `Integrator` whose forces contain no pair term (bonds only)
  silently used the low-level default Lennard-Jones potential (ε = σ = 1,
  rc = 1). It now builds an explicit `nonbonded=:none` state, as does an empty
  force list (previously a zero-strength all-pairs WCA kernel).
- `EvaluationRequest`, `evaluate_configuration!`, `total_potential_energy`,
  `total_virial_trace` and `total_configurational_virial`: side-effect-free
  evaluation and Float64 whole-system reductions at the current coordinates.

### Typed bonded interactions

- `Topology` gained `angle_types`, `dihedral_types` and `improper_types`
  (appended fields; the 8-argument positional constructor still works and
  migrates the labels GSD imports used to store in `metadata`).
- New force descriptors on labelled topology sections: `HarmonicAngleForce`,
  `CosineSquaredAngleForce`, `UreyBradleyAngleForce`, `PeriodicDihedralForce`
  (multi-term Fourier), `OPLSDihedralForce`, `RyckaertBellemansDihedralForce`,
  `HarmonicImproperForce` and `PeriodicImproperForce`. Torsions use the IUPAC
  signed dihedral of the ordered quartet.
- Several bond types with their own harmonic/FENE parameters, and any number
  of bonded families at once. A single untyped bond force keeps the previous
  uniform kernel.
- GPU evaluation: one thread per unique interaction plus a per-particle gather
  (no atomics); invalid geometry raises `DomainError` with the topology index.
  `bonded_energy_components(st)` reports per-family energies.

### Energy minimization

- `minimize!(st or sim; method=FIRE(...) | SteepestDescent(...), force_tolerance,
  max_displacement, ...)` at fixed box, with pinned coordinates (`mobile=`),
  domain recovery, deterministic Float64 device reductions and a
  `MinimizationResult` that never reports an exhausted budget as convergence.

### Pressure control

- `set_cell_and_positions!`, `cell_volume`, `cell_supported`: scale the cell
  and all coordinates together. `set_box!` now keeps the dense neighbor
  storage and only recomputes the cell grid.
- `Integrator(...; barostat=StochasticCellRescaling(...))` and
  `MonteCarloBarostat(...)`: isotropic 3D NPT with BAOAB Langevin dynamics,
  `barostat_diagnostics`, `mechanical_pressure`, `total_kinetic_energy`, and
  GSD restart records (`barostat_state_record`, `restore_barostat!`).
- `write_gsd_frame!` accepts `logs=` (extra Float64 log chunks).
- Fixed: with exact (displacement-triggered) neighbor lists, a device-resident
  C-rescale contraction could bring a pair from outside the list radius inside
  the cutoff while no particle had moved more than half the skin, so that
  pair's force was missing until the next rebuild. Exact lists (dense rows and
  cluster lists without `list_intervals`) are now rebuilt after every cell
  change. Buffered cluster lists (`list_intervals`) keep their list across
  scaling, as GROMACS does.

### Long-range electrostatics

- New native GPU Coulomb solvers sharing one particle-mesh engine: `PME`
  (smooth PME, analytic differentiation), `PPPM` (P3M with optimal influence
  functions, `differentiation=:ad` or `:ik`) and `ESP` (Ewald summation with
  prolates). Real space, exceptions, spreading, cuFFT transforms, spectral
  solve and gathering all run on the device; the warmed force path performs no
  device allocations.
- `ParticleSystem(...; charges=...)`, `build_simulation(...; charges=...)`,
  `attach_electrostatics!`, `detach_electrostatics!`, `set_charges!`, `charges`,
  `electrostatic_energy` and `electrostatics_from_gsd`.
- Explicit unit contract (`coulomb_prefactor`, `relative_permittivity`); exact
  per-particle energy decomposition; full reciprocal virial tensor as the
  strain derivative of the discrete mesh energy, stored in the new global
  virial buffer and included in system totals. Subgroup virial requests are
  rejected while electrostatics is attached.
- Exceptions (excluded/scaled pairs), optional uniform neutralising
  background, charge permutation under spatial reordering, and GSD restart
  records for charges and solver settings.
- `build_simulation` accepts `nonbonded=:none` (no vdW term) and
  `neighbor_cutoff` (neighbor radius beyond the vdW cutoff).
- `SimulationState` gained `charge`, `electrostatics`, `virial_global` and
  `virial_global_accum`; `virial_tensor` gained `part=:reciprocal`.
- `tune_electrostatics(st, force; target)` selects the cheapest mesh (PME/PPPM)
  or prolate tolerance (ESP) whose measured force error, against a
  high-accuracy reference at the same cutoff, meets the target. It returns an
  explicit descriptor.
- ESP uses the optimal analytic-differentiation influence function with alias
  sums of the prolate window by default (`influence=:optimal`); the plain
  window deconvolution is available as `influence=:deconvolution`.
- `tune_electrostatics(...; objective=:time)` returns the fastest setting that
  meets the measured target. It searches order, Ewald α and mesh for
  PME/PPPM, and ε and window width for ESP, timing each candidate through the
  state's own force evaluation.
- Mesh spreading accumulates spatially compact blocks of particles in
  shared-memory tiles before writing to the grid (2× faster spreading for
  large systems). Inverse transforms skip cuFFT's defensive input copy.

### Cluster-pair nonbonded backend

- New `ClusterPairs` engine for 3D states, selected with
  `build_simulation(...; nonbonded_backend=:cluster)`,
  `set_nonbonded_backend!(st, :cluster)` or the workflow neighbor policy
  `ClusterPairList(buffer, prune_buffer)`.
- One fused kernel evaluates Lennard-Jones (uniform or pair table) and the
  real-space Coulomb term over a Newton-3 list of 8×8 particle tiles:
  - exclusions and scaled pairs are bit masks;
  - the Ewald or prolate correction is a fitted polynomial in r², with
    reaction field also supported in the pair functor;
  - Coulomb and vdW cutoffs are independent.
- The list is pruned to the interaction cutoff between rebuilds. With a mesh
  solver, the mesh and pair branches can overlap inside the step graph.
- 1,029,000-atom SPC/E water with LJ + PME at Δ = 1e-3 (RTX 3090, Float32):
  37.3 ms → 4.5 ms per force evaluation. Forces match the `:ell` backend to
  round-off.
- `SimulationState` gained `nonbonded_backend`, `cluster` and
  `cluster_config`. Uncharged states default to `:ell`. Attaching long-range
  electrostatics selects `:cluster` by default. The `:ell` backend also supports
  charged 3D states without Coulomb exceptions.
- The cluster backend also runs WCA (rc = 2^(1/6)σᵢⱼ, shifted by −εᵢⱼ),
  per-particle σ (σᵢⱼ = (σᵢ + σⱼ)/2), LJ bond exclusions and collision
  counting.
- Validated against an independent Ewald sum, GROMACS (double-precision PME)
  and LAMMPS (PPPM) snapshots.
- `LinearAlgebra` is now a direct dependency.
- Faster list builds: the outer-list search runs one warp per (super-cluster,
  neighbouring column) instead of one warp per super-cluster, which fills the
  GPU on small and medium systems. The resulting lists are bit-for-bit
  identical. 10k SPC/E water NPT (PME, RTX 3090): search 2.7× faster, whole
  build 760–860 → ~400 µs, complete step 0.433 → 0.393 ms (1.10×, 95% CI
  1.09–1.11, five paired runs).
- Faster force and mesh accumulation: the cluster-pair and PME/ESP mesh kernels
  accumulate forces, energies, virials and charge with relaxed atomic additions
  (as CUDA's `atomicAdd`) instead of sequentially consistent atomics, which
  emitted a memory fence and an L1 invalidation around every update. Results
  are unchanged up to floating-point summation order, which was already
  unspecified. RTX 3090, five paired runs: 10k SPC/E water NPT 1.11× faster
  (95% CI 1.105–1.113), 10.6k molten NaCl NVT with PME 1.24× faster (95% CI
  1.23–1.25); the energy/virial pass of the pair kernel is 2.35× faster.
- The pair and pruning kernels take the compensated periodic-image path only
  when a particle pair actually crosses half a box length (decided per warp),
  instead of computing it for every pair. Separation vectors are identical.
  10k SPC/E water NPT: 1.02× faster (95% CI 1.013–1.027).
- With fixed list intervals (`list_intervals`), steps no longer measure particle
  displacements against list references: the rebuild and prune decisions
  follow the step count, and the rigid-water drift only checks positions for
  non-finite values. 10k SPC/E water NPT with buffered lists: 1.01× faster
  (95% CI 1.002–1.018, five paired runs).
- Pruning computes distances only (a tile stays in the working list when any
  pair lies within the prune radius, widened by a rounding bound), and the
  plain force pass then runs on the new working list, instead of a force pass
  over the whole outer list. The working list contains every pair the fused
  pass kept. `ClusterPairs.PRUNE_ONLY[] = false` restores the fused pass for
  newly created engines. 10k SPC/E water NPT (PME, RTX 3090, five paired runs):
  1.03× faster with exact lists (95% CI 1.026–1.032), 1.02× with buffered
  lists (95% CI 1.021–1.027).
- Charged cluster-pair steps gather the mesh forces beside the pair pass
  instead of after it (the gather writes the force slots and the pair scatter
  adds to them). Forces are unchanged up to summation order. 10k SPC/E water
  NPT with buffered lists (PME, RTX 3090, five paired runs): 1.03× faster
  (95% CI 1.025–1.031).
- Rigid-water steps with a CSVR thermostat update the thermostat beside the
  list decision and force work instead of before it (only the final kick uses
  its velocity scale). 10k SPC/E water NPT with buffered lists: 1.02× faster
  (95% CI 1.016–1.024, five paired runs).
- With fixed list intervals (`list_intervals`, nstlist a multiple of
  nstprune), the host schedules the rebuild and prune steps: the steps between
  them launch a graph without list decisions or conditional nodes
  (`DeviceEngine.HOST_SCHEDULE[] = false` restores the device decision).
  The list schedule is unchanged. Buffered lists (skin 0.25 nm, prune buffer
  0.05 nm, intervals 80/20; RTX 3090, five paired runs): 10.6k molten NaCl NVE
  1.10× faster (95% CI 1.100–1.107), NVT with thermostat interval 10 1.10×
  (95% CI 1.089–1.103), 10k SPC/E water NPT 1.03× (95% CI 1.023–1.030).
- Cluster steps advance the device step counter in the final kick kernel
  instead of a separate one-thread launch, and steps between scheduled list
  steps skip the copy of the cluster order for the mesh, which only a list
  build changes (`DeviceEngine.FOLD_TAIL[] = false` restores both). Buffered
  lists (RTX 3090, five paired runs): 10.6k molten NaCl NVE 1.014× faster
  (95% CI 1.007–1.021), NVT with thermostat interval 10 1.012× (95% CI
  1.002–1.021).
- Dense-list (ELL) runs sort their storage in a host-scheduled sort step
  every `reorder_interval` steps (a forced list rebuild that sorts) instead
  of at the first displacement-triggered rebuild after the interval. The
  other steps' rebuilds never sort, so the mesh spread and the CSVR update
  no longer wait for the list check (`DeviceEngine.HOST_SORT[] = false`
  restores the device decision). Exact lists (RTX 3090, five paired runs):
  10.6k molten NaCl NVT 1.016× faster (95% CI 1.016–1.017), Argon 10k NVE
  1.024× (95% CI 1.011–1.037).
- Charged cluster-pair runs with fixed list intervals choose the stream
  priority of their long-range mesh branch: the first steps time the step
  graph with the mesh at high priority and at regular priority, and the run
  keeps the faster one. High priority pays when the mesh is the critical path
  (10.6k molten NaCl, five paired runs: NVE 1.078× faster, 95% CI
  1.074–1.083; NVT with thermostat interval 10 1.080×, 95% CI 1.074–1.086)
  and is not chosen when the pair force is (10k SPC/E water NPT: 1.000×,
  95% CI 0.995–1.005). `DeviceEngine.MESH_PRIORITY[] = true` forces high
  priority; `DeviceEngine.MESH_PRIORITY_TUNE[] = false` turns the choice off.
- Cluster-pair CSVR runs compute the full-step kinetic energy per bath only on
  steps that report energies and at host boundaries; other steps skip that
  reduction and its report kernel, and public observables refresh it on demand.
  The thermostat's half-step reductions, random draws and velocity scale are
  unchanged. This applies to cluster-pair CSVR states without a device barostat
  whose per-particle features are limited to masses and unwrapped coordinates;
  other states keep the previous path. The choice is fixed when a run is
  created (`DeviceEngine.CSVR_LAZY_REPORT[] = false` restores the previous path
  for new runs). 10.6k molten NaCl NVT with thermostat interval 10, buffered
  lists (RTX 3090, three paired runs): 1.029× faster (95% CI 1.015–1.042).

### Device-resident step engine

- Breaking: every `step!` and every public force evaluation runs on a
  device-resident CUDA-graph engine, and the staged step engine is removed.
  There is no fallback. A state the engine cannot run raises `ArgumentError`
  with the reason (`DeviceEngine.engine_unsupported_reason`).
  `step_graph!` is now the same as `step!`.
- The engine covers:
  - all integrators and thermostats;
  - pair models, bonded families, external potentials, freeze, collisions,
    rigid water, barostats and long-range electrostatics;
  - spatially sorted bonded states (topology follows particle ids);
  - small boxes (all-pairs rows up to 32 768 particles);
  - typed stencil lists.
- `evaluate_forces_into_f!(st, energy)` invalidates and re-evaluates on the
  engine. An untethered evaluation of a tethered state (`freeze_spring=false`)
  uses an evaluation engine with the tether off.
- Removed: `run_integrator_step!` and the staged stage protocol; the staged
  pair kernels of `NonBondedForces` (`lj_forces_soa*`, `wca_forces_soa*`,
  `harmonic_rep_forces_soa*`, pair-matrix, stencil and mixed variants); the
  `NonBondedInteractions` module.
- New `vdw_modifier = :potential_shift` (`build_simulation` keyword,
  `set_vdw_modifier!`, `vdw_modifier`). It shifts LJ to zero energy at the
  cutoff, as GROMACS `vdw-modifier = Potential-shift` does, and forces are
  unchanged. The default `:none` keeps plain truncation.
- Dense neighbor lists of dense systems (about 72 or more neighbors within the
  list radius) are built with 16 lanes per row over a cell grid subdivided
  twice per list radius. 10.6k molten NaCl NVT (PME, thermostat every 10
  steps, dense list, RTX 3090): 1.05× faster (95% CI 1.050–1.060, five paired
  runs).

### Correctness and maintenance

- Historical-reference tests use external fixtures configured with `PD_GOLDEN_ROOT`
  or per-dataset overrides. Missing datasets visibly skip their comparison testsets;
  `PD_REQUIRE_GOLDEN=1` requires the complete reference collection. Incomplete or
  corrupt supplied datasets fail. Fixture data is not bundled with the package.

- Mixed per-particle sigma LJ/WCA forces now honor bonded exclusions and support
  all-pairs traversal, including force-only, energy, and virial kernels.
- Stochastic stepping and temperature/OU setters reject timesteps different
  from the spec's cached timestep before changing physical state or coefficients.
  Construct a new spec with the intended `dt`; raw parameter constructors must
  also receive the correct timestep. All steps require finite, positive `dt`.
- FENE evaluations reject nonfinite or overstretched bonds with `DomainError`
  before accumulating bonded outputs. Removed the denominator clamp and improved
  energy accuracy near zero extension. The device engine latches domain errors
  and reports them at host boundaries. Finite nonnegative `k` and a
  finite positive representable `R0²` are required.

- Force evaluation checks neighbor displacement after motion and at temporary
  midpoint coordinates, regardless of the step-boundary check interval.
  Spatial reordering stays at safe step boundaries. Exact lists use device
  displacement checks; buffered lists with fixed intervals follow their schedule.
- Collision rebuilds reconstruct contact history from the last physical sample,
  so entries on rebuild steps are retained and midpoint probes are not counted.
- Cached force validity is independent of the step counter. Nonzero-step
  restarts initialize their first force correctly; `invalidate_forces!(st)` is
  available after manual state/model edits. Provider and freeze transitions and
  workflow state/force setup invalidate automatically. Failed steps invalidate
  the cache without rolling back the trajectory.
- Increased the independent ensembles in the Brownian MSD-slope and OU-decay
  regression tests using their correlated-sample uncertainty; accuracy
  thresholds are unchanged.
- Initial GSD frames requesting forces or virials evaluate them before writing.
  SimulationState gained internal cache flags and optional collision reference
  buffers; positional construction must use the new fields or the public builder.

- Dense and stencil neighbor rows use ELL storage; bond adjacency remains CSR.
  The old staged nonbonded kernels were removed with the staged engine.
- Collision readers and contact-history buffers now use the same shared
  slot-major ELL index as force kernels and neighbor builders.
- Neighbor builders count all required entries and throw
  `NeighborLists.NeighborCapacityError` on overflow. Failed or unbuilt lists
  cannot be consumed by force/collision entry points. Low-level list builders
  require sufficient capacity; the device step engine grows overflowing lists
  and resumes the interrupted step at a host boundary.
- Neighbor containers gained `valid` and `required_capacity` fields. Code
  using positional struct constructors must migrate to the neighbor builders
  or supply the new fields.
- Low-level state construction defers its first list build until coordinates
  are initialized, avoiding the quadratic scan of placeholder zero positions.
- Wide periodic stencils visit each cell at most once, preventing duplicate
  neighbors when the stencil spans an axis.
- Workflow replace-mode writers replace output once per simulation writer
  session and append across subsequent stages, including repeated preparation
  of the same writer. Initial-frame failures now restore stage overrides and
  close already-opened writers.
- Added host-only neighbor oracle tests plus GPU completeness, overflow,
  stencil, collision and writer-lifecycle regressions.
- Stabilized statistical validation through an equilibrated CSVR temperature
  average and a larger independent OU particle ensemble, rather than relaxing
  the existing OU accuracy thresholds.

### Features

- GSD output now writes particle masses automatically and infers covalent
  diameters for recognized chemical element type names (for example `"O"`
  and `"H"`). Scalar, per-type, and per-particle overrides are supported for
  diameter, mass, and charge; unknown type names retain the 1.0 fallback.
- **External potential providers (MLIP hook).** New opt-in seam that routes
  all force evaluation through a user-supplied provider:
  `AbstractExternalPotential`, `external_forces!`,
  `attach_external_potential!`, `detach_external_potential!` (exported from
  `SimulationCore` and re-exported at top level). While attached, the
  provider replaces every internal force term (nonbonded and bonded) for all
  integrators — NVE, NHC, CSVR, and the stochastic families — since they all
  evaluate forces through `evaluate_forces_into_f!`. Requires a bond-free
  state and `spatial_reorder=false`. External potentials do not provide a
  virial, so pressure observables are unsupported while attached.
- **MACE foundation-model support** (`examples/mace/`): a `MACEPotential`
  provider drives MACE-MP-0 / MACE-OFF potentials (mace-torch via
  PythonCall) with the engine's native integrators. Validated against the
  ASE reference implementation: forces match to ~1e-14 eV/Å (Si216), and a
  199-step NVE trajectory matches ASE velocity Verlet to 4.3e-5 Å. See
  `examples/mace/README.md` for setup, validation results, and a liquid-water
  (MACE-OFF) structure showcase.
- **Orb foundation-model support** (`examples/orb/`): an `OrbPotential`
  provider drives Orb-v3 potentials (orb-models via PythonCall) through the
  same external-potential interface as `MACEPotential`, covering the
  `conservative` (forces from an energy gradient) and `direct` (forces
  predicted independently, no conserved energy) families and the
  charge/spin-conditioned `omol` models. Forces through the engine path match
  an independent ASE call to 4.1e-15 eV/Å in float64. With two foundation
  models behind one interface, `examples/orb/` also carries a benzene-crystal
  head-to-head against experimental and CCSD(T) reference data: lattice
  energy, equilibrium volume from an energy–volume scan, bond geometry,
  vibrational spectrum, NVE energy conservation, and matched-precision
  throughput — plus a side-by-side Fresnel movie of a heating ramp with live
  throughput and accuracy readouts. `MACEPotential` gained a `dtype` keyword
  (default `"float64"`, existing behavior unchanged) so both providers can be
  timed at matched precision.

- **`build_simulation(...; exclude_bonded_pairs=false)`** lets bonded pairs
  feel the nonbonded potential, enabling canonical Kremer-Grest FENE+WCA
  bonds (the bare FENE bond has no repulsive core, so with the default
  exclusions polymer bonds would collapse). Default behavior is unchanged.

### Performance

- NVE half-kicks now run in the state's native precision and no longer
  maintain `Ekin`/`dU` per step; `st.Ekin` is refreshed lazily when
  observables are sampled. Reading `st.Ekin` directly after `step!` under NVE
  requires `Simulation._refresh_kinetic_buffer!(st)` first.
- `dq`/`dU` are no longer cleared every step for NVE/NHC/CSVR; they are
  cleared once when switching away from an integrator that populates them.
- Neighbor binning uses an O(N) counting sort (histogram + prefix scan +
  scatter) instead of a global `CUDA.sort!` of packed keys plus per-cell
  binary searches. Particle order within a cell is no longer deterministic,
  so Float32 force sums may differ bitwise between identical runs.
- Neighbor rows are stored slot-major (`t*N + i`, "transposed ELL") so force
  kernels read neighbor ids coalesced. `NeighborMatrix` and
  `StencilNeighborMatrix` lost the `packed_keys`/`cell_ids_sorted` fields and
  gained `cell_counts`.
- `build_simulation(...; spatial_reorder=true)` enables spatial sorting for
  memory locality. `st.tag[k]` maps a storage slot back to its build-time
  particle id; bonded topology follows those ids. GSD output and restart files
  preserve build-time particle order. Pass `spatial_reorder=false` if external
  code holds storage-slot indices into the state.
- Deterministic drift kernels use a single conditional wrap instead of
  floor-division wrapping.
- Measured on an RTX 3090 (N=10^6 LJ particles, rho=0.3, Float32, steady
  state): 52 -> ~660 steps/s.

### Changed

- Export `eulerheun` and `read_gsd_frame!` from the top-level `ParticleDynamics` API so the documented restart and Brownian-midpoint workflows use supported imports.
- Stop re-exporting the low-level `Simulation` helpers `zero_forces!`, `accumulate_energies!`, `run_integrator_step!`, `thermostatted_dof`, and `thermostatted_particle_mask`.
- `build_simulation` now accepts an explicit `backend` keyword with `:cuda` as the supported default and an early error for unsupported `:cpu` requests.

Migration notes:
- For retained low-level helpers, use `ParticleDynamics.Simulation.<name>`.
  `run_integrator_step!` has been removed; use the public `step!` API instead.
