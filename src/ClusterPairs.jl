"""
Cluster-pair GPU nonbonded engine.

`ClusterPairs` evaluates the short-range nonbonded forces (Lennard-Jones and
the real-space part of a Coulomb split) in one fused kernel over a
cluster-pair list:

* particles are grouped into spatially compact clusters of 8 and
  super-clusters of 64;
* the list stores, per super-cluster, the j-clusters within the list radius
  with one 8-bit interaction mask per j-cluster half (a warp), so each
  interacting pair appears once (Newton's third law);
* a thread block of 64 threads evaluates an 8×8 tile per i-cluster and
  j-cluster, keeps the i-atoms in shared memory, and reduces j-forces with
  warp shuffles;
* excluded and scaled pairs are bit masks in the tile, so the kernel computes
  their correction directly instead of in a separate pass;
* the Coulomb term is `C qᵢqⱼ (1/r + P(r²))` with a polynomial `P` fitted to
  the split (Ewald, prolate) or exact (reaction field), so no `erfc`/`exp`
  is evaluated per pair.

The pair physics (`ClusterPairs.pair_force`) is one device function shared
by every kernel variant.
"""
module ClusterPairs

using CUDA
import LinearAlgebra
using ..Definitions
using ..Definitions: periodic_delta, force_coordinate
using ..Electrostatics
const ES = Electrostatics

export ClusterPairEngine, list_c_size, sort_groups_by_slot!,
       CoulombPolynomial, coulomb_polynomial, coulomb_reaction_field,
       DispersionPolynomial, dispersion_polynomial,
       enqueue_pairs!, repack_weights!,
       # Public uniform, split, warped, type-pair & multi-channel Float32 cubic tables
       PiecewiseCubicTableF32, fit_piecewise_cubic_f32,
       eval_cubic_table, eval_cubic_table_energy, eval_cubic_table_fe, eval_cubic_table_val_deriv,
       AbstractRadialWarp, LinearR2Warp, SqrtRWarp, InvR2Warp, LogR2Warp,
       SplitCubicTableF32, fit_split_cubic_f32,
       WarpedCubicTableF32, fit_warped_cubic_f32,
       TypePairCubicTableF32, fit_type_pair_cubic_f32, symmetric_pair_index,
       MultiChannelCubicTableF32, fit_multichannel_cubic_f32,
       eval_multichannel_cubic, eval_multichannel_cubic_dr, upload_cubic_table,
       # Pluggable :cluster pair functor interface & per-channel exclusions
       AbstractClusterPairFunctor, BuiltinLJFunctor, PairPotentialClusterAdapter,
       cluster_pair_cutoff, cluster_pair_data, cluster_pair_step_data, cluster_pair_fingerprint,
       cluster_pair_slot_type, cluster_pair_pack_atom, cluster_pair_eval, cluster_pair_restore,
       cluster_pair_nchannels, cluster_pair_restore_channels,
       CustomChannelExclusions, channel_exclusion_rows, enqueue_custom_energy_only!,
       # Universal deterministic fixed-point slot force accumulators
       Fixed32ForceMatrix, Fixed64ForceMatrix, accum_slot_force!, accum_atom_force!,
       # Multi-cutoff masked device CSR edge lists
       ClusterEdgeList, attach_edge_list!, detach_edge_list!, get_edge_list,
       resize_edge_list!, enqueue_build_edges!, enqueue_build_all_edges!,
       # v1.4 Zero-LJ dual-cutoff roles, 5-FMA squared-cubic Coulomb & Tensor-Core pair screening
       lj_active_type_mask, DualRCRoleConfig, dual_rc_role_config,
       fast_coul_sq_cubic, register_coul_sqcubic!,
       TensorPruneRoleParams, prepare_tensor_prune_params, cpu_tensor_pair_screen

# Layer 1: Low-level GPU primitives, warp scans, pair physics, public tables & custom functor traits
include("clusterpairs/Primitives.jl")
include("clusterpairs/DeviceScan.jl")
include("clusterpairs/PairFunctor.jl")
include("clusterpairs/PairTableNonUniform.jl")
include("clusterpairs/CustomPairInterface.jl")

# Layer 2: List types, fixed-point accumulators, slot packing/scatter, outer build, prune & CSR edge lists
include("clusterpairs/ListTypes.jl")
include("clusterpairs/FixedForceAccum.jl")
include("clusterpairs/SlotPackScatter.jl")
include("clusterpairs/ListCluster.jl")
include("clusterpairs/DualRCRoles.jl")
include("clusterpairs/ListExclusions.jl")
include("clusterpairs/ListBuild.jl")
include("clusterpairs/ListPrune.jl")
include("clusterpairs/TensorPairPrune.jl")
include("clusterpairs/EdgeList.jl")
include("clusterpairs/ListClusterC4.jl")
include("clusterpairs/EdgeListC4.jl")
include("clusterpairs/ListSplitBuffers.jl")
include("clusterpairs/ListPruneFused.jl")
include("clusterpairs/ListPruneFusedC4.jl")

# Layer 3: Pair force & energy kernels (F32-shift, general unified, energy/scalar)
include("clusterpairs/PairKernelsF32Eval.jl")
include("clusterpairs/PairKernelsF32.jl")
include("clusterpairs/PairKernelsF32DualRC.jl")
include("clusterpairs/PairKernelsGeneral.jl")
include("clusterpairs/PairKernelsEnergy.jl")

# Layer 4: Engine types, custom pair kernels, kernel launch heuristics & top-level orchestration
include("clusterpairs/EngineTypes.jl")
include("clusterpairs/PairKernelsF32MC.jl")
include("clusterpairs/PairKernelsF32C4.jl")
include("clusterpairs/PairKernelsCustom.jl")
include("clusterpairs/PairKernelsCustomC4.jl")
include("clusterpairs/PairKernelsCustomSplit.jl")
include("clusterpairs/EngineLaunch.jl")
include("clusterpairs/Engine.jl")

end # module ClusterPairs
