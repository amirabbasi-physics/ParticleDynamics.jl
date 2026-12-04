# Feature: external force providers & native-Julia GPU potentials
# (SimulationCore `ExternalPotential.jl`).
#
# Supports two composition modes and two execution paths:
# - `mode === :replace`: internal pair kernels are disabled (`NoPairs()`); the
#   provider supplies the full conservative potential (e.g. native-Julia GPU MLIPs).
# - `mode === :additive`: internal forces (pairs, bonded, electrostatics,
#   dispersion, constraints) run normally and the provider adds on top.
# - `capturable === true` (`is_device_capturable(pot)`): `host_forces = false`;
#   `enqueue_external_forces!(pot, run, energy, virial)` captures directly inside
#   DeviceEngine CUDA graphs via `after_force!` with zero host syncs and full
#   `step_many!` batching.
# - `capturable === false`: `host_forces = true`; split-graph step calls
#   `host_force!` between graph segments (100% backward-compatible with legacy
#   3-arg `external_forces!(pot, st, compute_energy)` providers).

struct ExternalPotentialFeature{P,V} <: EngineFeature
    pot::P
    mode::Symbol
    capturable::Bool
    provides_virial::Bool
    needs_nb::Bool
    is_cluster::Bool
    has_mesh::Bool
    vglobal::V
    run_ref::Base.RefValue{Any}
end

function make_feature(::Type{ExternalPotentialFeature}, st, spec)
    pot = st.external_potential
    pot === nothing && return nothing
    mode = SC._validate_external_mode(pot)
    return ExternalPotentialFeature(
        pot,
        mode,
        SC.is_device_capturable(pot),
        SC.provides_virial(pot),
        SC.needs_neighbor_list(pot),
        st.nonbonded_backend === :cluster,
        st.electrostatics !== nothing || st.dispersion !== nothing,
        st.virial_global,
        Ref{Any}(nothing),
    )
end

function feature_signature(::Type{ExternalPotentialFeature}, st, spec)
    pot = st.external_potential
    pot === nothing && return nothing
    return (SC.external_fingerprint(pot), SC.external_force_mode(pot),
            SC.is_device_capturable(pot), SC.provides_virial(pot),
            SC.needs_neighbor_list(pot))
end

host_forces(f::ExternalPotentialFeature) = !f.capturable
needs_neighbors(f::ExternalPotentialFeature) =
    f.needs_nb || (!f.capturable && f.mode === :additive && !f.is_cluster)

_ext_feature(run) = (i = findfirst(f -> f isa ExternalPotentialFeature, run.features);
                     i === nothing ? nothing : run.features[i])

function _ext_zero_vglobal_kernel!(vg)
    i = threadIdx().x
    i <= length(vg) && (@inbounds vg[i] = zero(eltype(vg)))
    return nothing
end

function _ext_fold_vglobal_kernel!(virial, vg)
    c = threadIdx().x
    if c <= length(vg) && size(virial, 1) >= 1
        @inbounds begin
            virial[1, c] += vg[c]
            vg[c] = zero(eltype(vg))
        end
    end
    return nothing
end

function after_force!(run, f::ExternalPotentialFeature; energy::Bool, virial::Bool=energy, vtrace=nothing, launch::Bool=true)
    f.capturable || return nothing
    do_v = energy && virial && f.provides_virial
    fold_vg = do_v && !f.has_mesh
    if fold_vg
        s = run.neighbors.state
        nc = length(f.vglobal)
        kz = @cuda launch=false NL._device_if_valid!(s, _ext_zero_vglobal_kernel!, f.vglobal)
        launch && kz(s, _ext_zero_vglobal_kernel!, f.vglobal; threads=nc, blocks=1)
    end
    if launch
        SC.enqueue_external_forces!(f.pot, run, energy, do_v)
    end
    if fold_vg
        s = run.neighbors.state
        nc = length(f.vglobal)
        kf = @cuda launch=false NL._device_if_valid!(s, _ext_fold_vglobal_kernel!, run.virial, f.vglobal)
        launch && kf(s, _ext_fold_vglobal_kernel!, run.virial, f.vglobal; threads=nc, blocks=1)
    end
    return nothing
end

function host_force!(f::ExternalPotentialFeature, st, energy::Bool)
    virial = energy && f.provides_virial
    if f.mode === :additive
        run = f.run_ref[]
        if run !== nothing
            if run.cluster !== nothing
                cluster_forces!(run, run.cluster; energy)
            else
                _enqueue_pair_force!(run; energy)
                run.mesh === nothing || enqueue_ell_mesh!(run; energy)
            end
        end
        if virial && !f.has_mesh
            fill!(st.virial_global, zero(eltype(st.virial_global)))
        end
        SC.external_forces!(f.pot, st, energy, virial)
        if virial && !f.has_mesh
            SC._fold_vglobal_into_nonbonded!(st)
        end
    else
        if virial
            fill!(st.virial_nonbonded, zero(eltype(st.virial_nonbonded)))
            fill!(st.virial_global, zero(eltype(st.virial_global)))
        end
        SC.external_forces!(f.pot, st, energy, virial)
        if virial && !f.has_mesh
            SC._fold_vglobal_into_nonbonded!(st)
        end
    end
    return nothing
end

function after_step!(::Type{ExternalPotentialFeature}, st)
    pot = st.external_potential
    if pot !== nothing && st.energy_valid && !SC.is_device_capturable(pot) &&
       (SC.external_force_mode(pot) === :additive || SC.provides_virial(pot))
        SC._combine_virial!(st)
    end
    return nothing
end

"""`:replace`-mode provider states the engine runs. `:additive`-mode providers
flow through the standard `engine_supported` / `cluster_supported` checks."""
function external_supported(st, spec)
    pot = st.external_potential
    pot === nothing && return false
    capturable = SC.is_device_capturable(pot)
    rigid_ok = capturable ? _rigid_ok(st, spec) :
        (st.rigid_water === nothing && st.constraint_clusters === nothing)
    return (st.rz !== nothing ? st.box3 !== nothing : st.box2 !== nothing) &&
        st.tag === nothing &&
        st.bonds === nothing && st.bonded === nothing &&
        st.electrostatics === nothing && st.dispersion === nothing &&
        rigid_ok && st.cluster === nothing && st.nonbonded_backend === :ell &&
        (!st.coll_enabled || st.nbh isa NL.NeighborMatrix) &&
        _list_feasible(st)
end
external_supported(st) = external_supported(st, SC.nve(st))
