module Collisions

using CUDA
using ..Definitions
using ..NeighborLists
using ..NeighborLists: _ell_index

export enable_collision_counting!, disable_collision_counting!,
       collisions_reset_counts!, collisions_read_counts!,
       set_collision_pair_cutoffs!,
       _collisions_reinit_on_rebuild!, _collisions_update_after_positions!, _collisions_snapshot!

include("collisions/CollisionKernels.jl")
include("collisions/CollisionAPI.jl")

end # module
