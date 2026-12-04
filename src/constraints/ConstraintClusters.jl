"""
General-purpose holonomic bond-length `ConstraintClusters` (`SHAKE` / `RATTLE`).

Partitions an arbitrary set of distance constraints `[(i, j, d_ij), ...]` into
vertex-disjoint connected components:
  1. **Star clusters (`X–H`, `X–H₂`, `X–H₃`, `X–H₄`)**: 1 central atom `c` +
     `k ∈ {1, 2, 3, 4}` terminal atoms `h_1..h_k`. Stored in flat coalesced SoA
     arrays (sorted by `k_bonds` to eliminate warp divergence), 1 GPU thread per
     cluster, 100% register-resident in `Float64` arithmetic:
       - `k = 1`: exact analytical quadratic (`1 sqrt`, zero iterations).
       - `k = 2, 3, 4`: exact coupled `k×k` Newton-SHAKE and 1-shot exact `k×k`
         RATTLE and instantaneous constraint virial.
  2. **General connected clusters** (fallback for coupled heavy-atom chains,
     rings, or degree `≥ 5` hubs): BFS spanning-tree periodic unwrapping +
     iterative `Float64` Gauss-Seidel SHAKE, RATTLE, and constraint virial.

All constraint algebra runs in `Float64` even for `Float32` simulations.
"""
module ConstraintClusters

using CUDA
using StaticArrays
import ..Definitions
import ..RigidWaterConstraints: FloatFloat, two_diff, two_sum, ff_dot3, ff_mul_sub2, ff_mul_add2, shfl_ff, shfl_ff3

include("clusters/LinearSolvers.jl")
include("clusters/StarSolvers.jl")
include("clusters/TopologyPartition.jl")
include("clusters/Workspace.jl")
include("clusters/StarKernels.jl")
include("clusters/GeneralKernels.jl")

end # module ConstraintClusters
