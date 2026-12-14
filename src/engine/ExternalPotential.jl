# Feature: external force providers & native-Julia GPU potentials
# (SimulationCore `ExternalPotential.jl`).
#
# Supports three composition modes and two execution paths:
# - `mode === :replace`: internal pair kernels are disabled (`NoPairs()`); the
#   provider supplies the full conservative potential (e.g. native-Julia GPU MLIPs).
# - `mode === :additive`: internal forces (pairs, bonded, electrostatics,
#   dispersion, constraints) run normally and the provider adds on top.
# - `mode === :replace_pairs`: replaces internal short-range pairs on `:cluster`
#   while composing with bonds, typed bonded terms, electrostatics/dispersion
#   reciprocal meshes, constraints, `RESPA` (`respa_level ∈ (:inner,:outer,:both)`),
#   and NPT barostats (executing concurrently with the reciprocal mesh).
# - `capturable === true` (`is_device_capturable(pot)`): `host_forces = false`;
#   `enqueue_external_forces!(pot, run, energy, virial; vtrace, accum_mode)` captures
#   directly inside DeviceEngine CUDA graphs with zero host syncs.
# - `capturable === false`: `host_forces = true`; split-graph step calls `host_force!`.

"""Return `true` if `pot` can accumulate directly into slot-ordered `fc_i32`/`fc_i64`
via `enqueue_external_slot_forces!(pot, run, fc_out, fc_scale; launch)`. Default: `false`."""
supports_slot_forces(::Any)::Bool = false
supports_slot_forces(pot::SC.AbstractExternalPotential)::Bool =
    (pots = SC._each_external_potential(pot); length(pots) > 1 ? all(supports_slot_forces, pots) : false)
function enqueue_external_slot_forces!(pot::SC.AbstractExternalPotential, run, fc_out, fc_scale; launch::Bool=true)
    throw(MethodError(enqueue_external_slot_forces!, (pot, run, fc_out, fc_scale)))
end

struct ExternalPotentialFeature{P,V} <: EngineFeature
    pot::P
    mode::Symbol
    capturable::Bool
    provides_virial::Bool
    provides_vtrace::Bool
    provides_scalar_energy::Bool
    has_host_hooks::Bool
    needs_nb::Bool
    is_cluster::Bool
    has_mesh::Bool
    has_pre_mesh::Bool
    has_post_mesh::Bool
    has_outer_respa::Bool
    replaces_sr_coul::Bool
    vglobal::V
    run_ref::Base.RefValue{Any}
    supports_slot_forces::Bool
end

ExternalPotentialFeature(pot, mode, capturable, provides_virial, provides_vtrace,
    provides_scalar_energy, has_host_hooks, needs_nb, is_cluster, has_mesh,
    has_pre_mesh, has_post_mesh, has_outer_respa, replaces_sr_coul, vglobal, run_ref) =
    ExternalPotentialFeature(pot, mode, capturable, provides_virial, provides_vtrace,
        provides_scalar_energy, has_host_hooks, needs_nb, is_cluster, has_mesh,
        has_pre_mesh, has_post_mesh, has_outer_respa, replaces_sr_coul, vglobal, run_ref,
        supports_slot_forces(pot))

supports_slot_forces(f::ExternalPotentialFeature)::Bool = f.supports_slot_forces

function make_feature(::Type{ExternalPotentialFeature}, st, spec)
    pot = st.external_potential
    pot === nothing && return nothing
    mode = SC._validate_external_mode(pot)
    pots = SC._each_external_potential(pot)
    has_outer = any(p -> SC.respa_level(p) in (:outer, :both), pots)
    return ExternalPotentialFeature(
        pot,
        mode,
        SC.is_device_capturable(pot),
        SC.provides_virial(pot),
        SC.provides_vtrace(pot),
        SC.provides_scalar_energy(pot),
        SC.has_host_step_hooks(pot),
        SC.needs_neighbor_list(pot),
        st.nonbonded_backend === :cluster,
        st.electrostatics !== nothing || st.dispersion !== nothing,
        SC.has_pre_mesh_hook(pot),
        SC.has_post_mesh_hook(pot),
        has_outer,
        mode === :replace_pairs && SC.replaces_short_range_coulomb(pot),
        st.virial_global,
        Ref{Any}(nothing),
        supports_slot_forces(pot),
    )
end

function feature_signature(::Type{ExternalPotentialFeature}, st, spec)
    pot = st.external_potential
    pot === nothing && return nothing
    return (SC.external_fingerprint(pot), SC.external_force_mode(pot),
            SC.respa_level(pot), SC.is_device_capturable(pot),
            SC.provides_virial(pot), SC.provides_vtrace(pot),
            SC.provides_scalar_energy(pot), SC.has_host_step_hooks(pot),
            SC.needs_neighbor_list(pot), SC.has_pre_mesh_hook(pot),
            SC.has_post_mesh_hook(pot), SC.replaces_short_range_coulomb(pot),
            supports_slot_forces(pot), SC._edge_specs_sig(st))
end

host_forces(f::ExternalPotentialFeature) = !f.capturable
needs_neighbors(f::ExternalPotentialFeature) =
    f.needs_nb || (!f.capturable && f.mode === :additive && !f.is_cluster)
has_pre_mesh_hook(f::ExternalPotentialFeature) = f.capturable && f.has_pre_mesh
has_post_mesh_hook(f::ExternalPotentialFeature) = f.capturable && f.has_post_mesh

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

function _run_with_f(run::R, f_buf) where {R}
    vals = ntuple(i -> fieldname(R, i) === :f ? f_buf : getfield(run, i), Val(fieldcount(R)))
    return R(vals...)
end

function pre_mesh!(run, f::ExternalPotentialFeature; launch::Bool=true)
    (f.capturable && f.has_pre_mesh) || return nothing
    SC.enqueue_external_pre_mesh!(f.pot, run; launch)
    return nothing
end

function post_mesh!(run, f::ExternalPotentialFeature; launch::Bool=true)
    (f.capturable && f.has_post_mesh) || return nothing
    SC.enqueue_external_post_mesh!(f.pot, run; launch)
    return nothing
end

function _invoke_ext_subset!(run, f::ExternalPotentialFeature, predicate;
                             energy::Bool, virial::Bool=energy, vtrace=nothing,
                             accum_mode::Symbol=:add, launch::Bool=true)
    f.capturable || return nothing
    pots = SC._each_external_potential(f.pot)
    any(predicate, pots) || return nothing
    do_v = energy && virial && f.provides_virial
    fold_vg = do_v && !f.has_mesh
    if fold_vg
        s = run.neighbors.state
        nc = length(f.vglobal)
        kz = @cuda launch=false NL._device_if_valid!(s, _ext_zero_vglobal_kernel!, f.vglobal)
        launch && kz(s, _ext_zero_vglobal_kernel!, f.vglobal; threads=nc, blocks=1)
    end
    if launch
        first_hit = true
        for p in pots
            predicate(p) || continue
            am = first_hit ? accum_mode : :add
            vt_arg = (vtrace !== nothing && SC.provides_vtrace(p)) ? vtrace : nothing
            SC._call_enqueue_external_forces!(p, run, energy, do_v; vtrace=vt_arg, accum_mode=am)
            first_hit = false
        end
    end
    if fold_vg
        s = run.neighbors.state
        nc = length(f.vglobal)
        kf = @cuda launch=false NL._device_if_valid!(s, _ext_fold_vglobal_kernel!, run.virial, f.vglobal)
        launch && kf(s, _ext_fold_vglobal_kernel!, run.virial, f.vglobal; threads=nc, blocks=1)
    end
    return nothing
end

function _pot_accepts_accum_mode(pot::SC.AbstractExternalPotential, run)
    m = which(SC.enqueue_external_forces!, Tuple{typeof(pot), typeof(run), Bool, Bool})
    kws = Base.kwarg_decl(m)
    return any(s -> endswith(String(s), "..."), kws) || (:accum_mode in kws)
end

function _first_ext_accepts_set(f::ExternalPotentialFeature, run, predicate)
    for p in SC._each_external_potential(f.pot)
        predicate(p) && return _pot_accepts_accum_mode(p, run)
    end
    return false
end

"""Invoke `:additive` potentials concurrently on their own CUDA graph branch: either directly
into `fc_out` when `supports_slot_forces(f)`, or into `run.f` with `accum_mode=:set` (zeroing
`run.f` first only if the first matching potential is a legacy 4-arg provider)."""
function enqueue_ext_additive_concurrent!(run, f::ExternalPotentialFeature;
                                          respa_active::Bool=false, fc_out=nothing,
                                          fc_scale::Real=0, launch::Bool=true)
    f.capturable || return nothing
    pred = p -> (SC.external_force_mode(p) === :additive) &&
                (!respa_active || SC.respa_level(p) !== :outer)
    pots = SC._each_external_potential(f.pot)
    any(pred, pots) || return nothing
    if fc_out !== nothing && f.supports_slot_forces
        for p in pots
            pred(p) || continue
            enqueue_external_slot_forces!(p, run, fc_out, fc_scale; launch)
        end
        return nothing
    end
    if !_first_ext_accepts_set(f, run, pred)
        _enqueue_respa_zero3!(run.neighbors, run.f; launch, guarded=true)
        return _invoke_ext_subset!(run, f, pred; energy=false, virial=false, accum_mode=:add, launch)
    end
    return _invoke_ext_subset!(run, f, pred; energy=false, virial=false, accum_mode=:set, launch)
end

"""Invoke `:replace_pairs` potentials on the cluster pair branch (concurrent with mesh)."""
function enqueue_ext_pairs!(run, f::ExternalPotentialFeature; energy::Bool, virial::Bool=energy,
                            vtrace=nothing, accum_mode::Symbol=:set, respa_active::Bool=false,
                            launch::Bool=true)
    pred = p -> (SC.external_force_mode(p) === :replace_pairs) &&
                (!respa_active || SC.respa_level(p) !== :outer)
    return _invoke_ext_subset!(run, f, pred; energy, virial, vtrace, accum_mode, launch)
end

"""Invoke `:outer` (or `:both`) RESPA external potentials into `target_run` (typically `_run_with_f(run, b.f_slow)`)."""
function enqueue_ext_outer!(target_run, f::ExternalPotentialFeature; energy::Bool, virial::Bool=energy,
                            vtrace=nothing, accum_mode::Symbol=:add, launch::Bool=true)
    pred = p -> SC.respa_level(p) in (:outer, :both)
    return _invoke_ext_subset!(target_run, f, pred; energy, virial, vtrace, accum_mode, launch)
end

function after_force!(run, f::ExternalPotentialFeature; energy::Bool, virial::Bool=energy,
                      vtrace=nothing, launch::Bool=true)
    f.capturable || return nothing
    respa_on = run.cluster !== nothing && _respa_active(run.cluster)
    if f.is_cluster && f.mode === :replace_pairs
        pred = p -> (SC.external_force_mode(p) === :additive) && (!respa_on || SC.respa_level(p) !== :outer)
        return _invoke_ext_subset!(run, f, pred; energy, virial, vtrace, accum_mode=:add, launch)
    elseif respa_on && f.has_outer_respa
        pred = p -> SC.respa_level(p) !== :outer
        return _invoke_ext_subset!(run, f, pred; energy, virial, vtrace, accum_mode=:add, launch)
    end
    am = f.mode === :replace ? :set : :add
    return _invoke_ext_subset!(run, f, _ -> true; energy, virial, vtrace, accum_mode=am, launch)
end

function host_force!(f::ExternalPotentialFeature, st, energy::Bool)
    virial = energy && f.provides_virial
    if f.mode === :additive || f.mode === :replace_pairs
        run = f.run_ref[]
        if run !== nothing
            if run.cluster !== nothing
                cluster_forces!(run, run.cluster; energy, skip_ext_pairs=true)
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
       (SC.external_force_mode(pot) in (:additive, :replace_pairs) || SC.provides_virial(pot))
        SC._combine_virial!(st)
    end
    return nothing
end

"""`:replace`-mode provider states the engine runs. `:additive` and `:replace_pairs`
providers flow through the standard `engine_supported` / `cluster_supported` checks."""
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
