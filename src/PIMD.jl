"""
System-agnostic and force-field-agnostic Ring-Polymer Molecular Dynamics
(`PIMD`, `RPMD`, `TRPMD`) with fused SMEM normal-mode propagation,
Markland-Manolopoulos ring-polymer contraction (`P -> P_c`), exact centroid
virial kinetic-energy & pressure estimators, and multi-replica batching.
"""
module PIMD

using CUDA
using ..Definitions

include("pimd/RingPolymerTypes.jl")
include("pimd/NormalModeKernels.jl")
include("pimd/PIMDRunner.jl")

export PIMD_MODES, PIMD_PROPAGATORS, PIMD_FAST_BEADS,
       RingPolymerSpec, RingPolymerState, PIMDObservables, BatchedReplicaState,
       pimd_kT, ring_polymer_omega_p, normal_mode_frequencies, normal_mode_matrix,
       normal_mode_propagator, normal_mode_thermostat_coeffs, contraction_matrix,
       n_atoms, n_beads, n_replicas, spatial_dim, update_propagator!,
       initialize_beads_from_positions!, initialize_ring_polymer_velocities!,
       pimd_kick_half!, pimd_normal_mode_step!,
       pimd_contract_positions!, pimd_project_forces!,
       centroid_virial_kinetic_energy, primitive_kinetic_energy,
       quantum_virial_pressure, ring_polymer_radius_of_gyration,
       evaluate_pimd_forces!, pimd_observables,
       step_pimd!, run_pimd!, step_replicas!

end # module PIMD
