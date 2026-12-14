"""
Bonded interactions: the uniform harmonic and FENE bond kernels, and typed
bonded families (bonds, angles, dihedrals, impropers) with their interaction
tables.
"""
module BondedForces

using CUDA
using StaticArrays
using LinearAlgebra: dot, cross, norm
using ..Definitions

export BondList, build_bondlist,
       harmonic_forces_soa!, harmonic_forces_soa_noE!,
       fene_forces_soa!, fene_forces_soa_noE!,
       AbstractBondedKind, BondedPotential,
       bonded_arity, eval_bonded_term, bonded_can_fail, bonded_fast_coeffs,
       InteractionTable, build_interaction_table, BondedFamily, BondedTerms,
       evaluate_bonded!, bonded_status,
       BondedOwnerTileHostPlan, BondedOwnerTilePlan, OwnerStatic14Payload,
       owner_tile_fix_limit, plan_bonded_owner_tiles_host,
       build_bonded_owner_tile_plan, enqueue_bonded_owner_tiles!

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------

@inline function mic_fast(dx::T, halfL::T, L::T) where {T<:AbstractFloat}
    return abs(dx) > halfL ? dx - L * round(dx / L) : dx
end

# Bond rows are symmetric in the CSR list, so each physical bond is visited
# twice. Store half the dyadic contribution per row so the particle-summed
# virial matches the single-count configurational virial.
@inline function _half_virial2(dx::T, dy::T, fx::T, fy::T) where {T<:AbstractFloat}
    half = T(0.5)
    return half * dx * fx, half * dy * fy, half * dx * fy
end

@inline function _half_virial3(dx::T, dy::T, dz::T, fx::T, fy::T, fz::T) where {T<:AbstractFloat}
    half = T(0.5)
    return half * dx * fx, half * dy * fy, half * dz * fz,
           half * dx * fy, half * dx * fz, half * dy * fz
end

@inline _bond_threads(N::Int) = (N < 50_000) ? 64 : ((N < 200_000) ? 128 : 256)

include("bonded/BondTypes.jl")
include("bonded/HarmonicBondCUDA.jl")
include("bonded/FENEBondCUDA.jl")
include("bonded/BondedGeometry.jl")
include("bonded/InteractionTables.jl")
include("bonded/BondedTermsCore.jl")
include("bonded/BondedGroupedKernels.jl")
include("bonded/BondedOwnerTiles.jl")

end # module BondedForces
