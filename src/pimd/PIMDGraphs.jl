# ------------------------------------------------------------------
# CUDA Graph capture & cached replay for RingPolymerState (`step_pimd!`,
# `run_pimd!`) and BatchedReplicaState (`step_replicas!`, `run_replicas!`).
#
# Uses device-resident `step_dev::CuVector{UInt64}` read by Philox RNG
# kernels and incremented in-graph via `_pimd_advance_step_kernel!` so
# every graph replay draws fresh, statistically exact, race-free noise.
# ------------------------------------------------------------------

const _PIMD_CAPTURE_USES_MODE   = :mode in Base.kwarg_decl(first(methods(CUDA.capture)))
const _PIMD_CAPTURE_USES_STREAM = :stream in Base.kwarg_decl(first(methods(CUDA.capture)))
const _PIMD_GRAPH_CACHE_MAX     = 16

const PIMD_KICK_MODES = (:half_both, :half_in_defer, :fused_full, :fused_in_flush)

"""
    PIMDGraphPlan

Captured `CuGraphExec` plan for one GPU ring-polymer BAOAB step (with device-side
Philox step counter advance) and its cached capture parameters.
"""
struct PIMDGraphPlan
    exec::CUDA.CuGraphExec
    dt::Float64
    kick_mode::Symbol
    fast_rng::Bool
    batched::Bool
    slow_batched::Bool
end

"""
    ReplicaGraphPlan

Captured `CuGraphExec` plan for one GPU multi-replica Velocity-Verlet step
(`BatchedReplicaState`) and its cached capture parameters.
"""
struct ReplicaGraphPlan
    exec::CUDA.CuGraphExec
    dt::Float64
    kick_mode::Symbol
end

# Safe stream capture on a fresh non-blocking stream (prevents async finalizer invalidation).
function _pimd_capture_graph(f; attempts::Int=4)
    CC = CUDA.CUDACore
    for _ in 1:attempts
        s = CUDA.CuStream(; flags=CC.STREAM_NON_BLOCKING)
        g = if _PIMD_CAPTURE_USES_STREAM && _PIMD_CAPTURE_USES_MODE
            CUDA.capture(f; stream=s, mode=CC.STREAM_CAPTURE_MODE_RELAXED, throw_error=false)
        else
            CUDA.stream!(s) do
                if _PIMD_CAPTURE_USES_MODE
                    CUDA.capture(f; mode=CC.STREAM_CAPTURE_MODE_RELAXED, throw_error=false)
                else
                    CUDA.capture(f; flags=CC.STREAM_CAPTURE_MODE_RELAXED, throw_error=false)
                end
            end
        end
        g === nothing || return g
        CUDA.synchronize()
    end
    error("PIMD CUDA graph capture was invalidated $attempts times in a row.")
end

@inline function _pimd_sync_step_dev!(st)
    fill!(st.step_dev, UInt64(st.step))
    return st
end

"""
    clear_pimd_graphs!(state) -> state

Discard all cached CUDA Graph plans stored on a `RingPolymerState` or `BatchedReplicaState`.
"""
function clear_pimd_graphs!(st)
    empty!(st.graph_cache)
    return st
end

function _pimd_kick_mode_params(kick_mode::Symbol)
    if kick_mode === :half_both
        return 1.0, true
    elseif kick_mode === :half_in_defer
        return 1.0, false
    elseif kick_mode === :fused_full
        return 2.0, false
    elseif kick_mode === :fused_in_flush
        return 2.0, true
    end
    throw(ArgumentError("kick_mode must be one of $(PIMD_KICK_MODES); got :$kick_mode."))
end

"""
    capture_pimd_step(state::RingPolymerState, force_fn!, dt::Real;
                      slow_force_fn!=nothing, batched=false, slow_batched=batched,
                      fast_rng=state.fast_rng, kick_mode=:half_both) -> PIMDGraphPlan

Capture one GPU ring-polymer BAOAB step into a replayable CUDA Graph using
`state.step_dev` as the in-graph Philox step counter. `force_fn!` (and optional
`slow_force_fn!`) must enqueue only stream-capturable GPU kernels with no host
synchronization when `compute_energy=false, compute_virial=false`.

Supported `kick_mode` values:
- `:half_both` — leading `B(dt/2)` + AOA + forces + trailing `B(dt/2)` (full-step `v` in & out)
- `:half_in_defer` — leading `B(dt/2)` + AOA + forces (leaves `kick_pending = true`)
- `:fused_full` — leading fused `B(dt)` + AOA + forces (for interior steps with `kick_pending = true`)
- `:fused_in_flush` — leading fused `B(dt)` + AOA + forces + trailing `B(dt/2)` (flushes `kick_pending`)
"""
function capture_pimd_step(st::RingPolymerState{T,D,<:CUDA.CuMatrix}, force_fn!, dt::Real;
                           slow_force_fn! = nothing,
                           batched::Bool=false,
                           slow_batched::Bool=batched,
                           fast_rng::Bool=st.fast_rng,
                           kick_mode::Symbol=:half_both) where {T,D}
    kick_scale, do_trailing_kick = _pimd_kick_mode_params(kick_mode)
    dtf = Float64(dt)
    update_propagator!(st, dtf)
    _pimd_device_max_smem()
    g = _pimd_capture_graph() do
        pimd_normal_mode_step!(st, dtf; do_kick=true, kick_scale=kick_scale,
                               fast_rng=fast_rng, step_dev=st.step_dev)
        evaluate_pimd_forces!(st, force_fn!;
                              slow_force_fn! = slow_force_fn!,
                              batched=batched, slow_batched=slow_batched,
                              compute_energy=false, compute_virial=false)
        do_trailing_kick && pimd_kick_half!(st, dtf)
        @cuda threads=1 blocks=1 _pimd_advance_step_kernel!(st.step_dev)
    end
    exec = CUDA.instantiate(g)
    return PIMDGraphPlan(exec, dtf, kick_mode, fast_rng, batched, slow_batched)
end

function _get_pimd_graph_plan(st::RingPolymerState{T,D,<:CUDA.CuMatrix}, force_fn!, dt::Real;
                              slow_force_fn! = nothing,
                              batched::Bool=false,
                              slow_batched::Bool=batched,
                              fast_rng::Bool=st.fast_rng,
                              kick_mode::Symbol=:half_both) where {T,D}
    dtf = Float64(dt)
    update_propagator!(st, dtf)
    key = (:pimd, typeof(force_fn!), force_fn!, typeof(slow_force_fn!), slow_force_fn!,
           dtf, st.box, st.spec.mode, st.spec.n_contract, fast_rng, batched, slow_batched, kick_mode)
    cached = get(st.graph_cache, key, nothing)
    cached !== nothing && return cached::PIMDGraphPlan
    length(st.graph_cache) >= _PIMD_GRAPH_CACHE_MAX && empty!(st.graph_cache)
    plan = capture_pimd_step(st, force_fn!, dtf;
                             slow_force_fn! = slow_force_fn!,
                             batched=batched, slow_batched=slow_batched,
                             fast_rng=fast_rng, kick_mode=kick_mode)
    st.graph_cache[key] = plan
    return plan
end

"""
    launch_pimd_graph!(plan::PIMDGraphPlan, state::RingPolymerState;
                       nsteps=1, sync_step=true) -> state

Replay a captured [`PIMDGraphPlan`](@ref) `nsteps` times on GPU, synchronizing
`state.step_dev` once before the burst and updating `state.step` and
`state.kick_pending` on the host.
"""
function launch_pimd_graph!(plan::PIMDGraphPlan, st::RingPolymerState{T,D,<:CUDA.CuMatrix};
                            nsteps::Integer=1, sync_step::Bool=true) where {T,D}
    ns = Int(nsteps)
    ns >= 0 || throw(ArgumentError("nsteps must be >= 0; got $ns."))
    ns == 0 && return st
    if (plan.kick_mode === :fused_full || plan.kick_mode === :fused_in_flush) && !st.kick_pending
        throw(ArgumentError("Cannot launch :$(plan.kick_mode) PIMDGraphPlan when state.kick_pending == false."))
    end
    if (plan.kick_mode === :half_in_defer || plan.kick_mode === :fused_in_flush) && ns > 1
        throw(ArgumentError("Boundary kick_mode :$(plan.kick_mode) can only be launched with nsteps == 1; got $ns."))
    end
    update_propagator!(st, plan.dt)
    sync_step && _pimd_sync_step_dev!(st)
    for _ in 1:ns
        CUDA.launch(plan.exec)
    end
    st.step += ns
    if plan.kick_mode === :half_in_defer || plan.kick_mode === :fused_full
        st.kick_pending = true
        st.kick_dt = plan.dt
    else
        st.kick_pending = false
    end
    return st
end

"""
    capture_replicas_step(state::BatchedReplicaState, batched_force_fn!, dt::Real;
                          kick_mode=:half_both) -> ReplicaGraphPlan

Capture one GPU `BatchedReplicaState` Velocity-Verlet step into a replayable CUDA Graph.
"""
function capture_replicas_step(st::BatchedReplicaState{T,D,<:CUDA.CuMatrix}, batched_force_fn!, dt::Real;
                               kick_mode::Symbol=:half_both) where {T,D}
    kick_scale, do_trailing_kick = _pimd_kick_mode_params(kick_mode)
    dtf = Float64(dt)
    h_in = 0.5 * dtf * kick_scale
    h_out = 0.5 * dtf
    N = size(st.rx, 1); R = size(st.rx, 2)
    total = N * R
    total > 0 || throw(ArgumentError("Cannot capture ReplicaGraphPlan for empty BatchedReplicaState."))
    threads = min(256, total); blocks = cld(total, threads)
    g = _pimd_capture_graph() do
        @cuda threads=threads blocks=blocks _replica_vv_drift_kernel!(
            st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.fx, st.fy, st.fz,
            st.inv_mass, st.box, T(dtf), T(h_in), Int32(N), Int32(R), Val(D))
        _eval_beads!(st.fx, st.fy, st.fz, st.rx, st.ry, st.rz, st.box,
                     st.energies, st.virials, batched_force_fn!, Val(D);
                     batched=true, compute_energy=false, compute_virial=false)
        if do_trailing_kick
            @cuda threads=threads blocks=blocks _pimd_kick_half_kernel!(
                st.vx, st.vy, st.vz, st.fx, st.fy, st.fz, st.inv_mass,
                T(h_out), Int32(N), Int32(R), Val(D))
        end
        @cuda threads=1 blocks=1 _pimd_advance_step_kernel!(st.step_dev)
    end
    exec = CUDA.instantiate(g)
    return ReplicaGraphPlan(exec, dtf, kick_mode)
end

function _get_replicas_graph_plan(st::BatchedReplicaState{T,D,<:CUDA.CuMatrix}, batched_force_fn!, dt::Real;
                                  kick_mode::Symbol=:half_both) where {T,D}
    dtf = Float64(dt)
    key = (:replicas, typeof(batched_force_fn!), batched_force_fn!, dtf, st.box, kick_mode)
    cached = get(st.graph_cache, key, nothing)
    cached !== nothing && return cached::ReplicaGraphPlan
    length(st.graph_cache) >= _PIMD_GRAPH_CACHE_MAX && empty!(st.graph_cache)
    plan = capture_replicas_step(st, batched_force_fn!, dtf; kick_mode=kick_mode)
    st.graph_cache[key] = plan
    return plan
end

"""
    launch_replicas_graph!(plan::ReplicaGraphPlan, state::BatchedReplicaState;
                           nsteps=1, sync_step=true) -> state

Replay a captured [`ReplicaGraphPlan`](@ref) `nsteps` times on GPU.
"""
function launch_replicas_graph!(plan::ReplicaGraphPlan, st::BatchedReplicaState{T,D,<:CUDA.CuMatrix};
                                nsteps::Integer=1, sync_step::Bool=true) where {T,D}
    ns = Int(nsteps)
    ns >= 0 || throw(ArgumentError("nsteps must be >= 0; got $ns."))
    ns == 0 && return st
    if (plan.kick_mode === :fused_full || plan.kick_mode === :fused_in_flush) && !st.kick_pending
        throw(ArgumentError("Cannot launch :$(plan.kick_mode) ReplicaGraphPlan when state.kick_pending == false."))
    end
    if (plan.kick_mode === :half_in_defer || plan.kick_mode === :fused_in_flush) && ns > 1
        throw(ArgumentError("Boundary kick_mode :$(plan.kick_mode) can only be launched with nsteps == 1; got $ns."))
    end
    sync_step && _pimd_sync_step_dev!(st)
    for _ in 1:ns
        CUDA.launch(plan.exec)
    end
    st.step += ns
    if plan.kick_mode === :half_in_defer || plan.kick_mode === :fused_full
        st.kick_pending = true
        st.kick_dt = plan.dt
    else
        st.kick_pending = false
    end
    return st
end

function _run_pimd_graph!(st::RingPolymerState{T,D,<:CUDA.CuMatrix}, force_fn!, dtf::Float64,
                          ns::Int, se::Int, eq::Int, slow_force_fn!,
                          batched::Bool, slow_batched::Bool, callback,
                          fuse_kick::Bool, fast_rng::Bool) where {T,D}
    update_propagator!(st, dtf)
    samples = PIMDObservables[]
    s = 1
    while s <= ns
        do_obs = s > eq && ((s - eq) % se == 0)
        if do_obs
            obs = step_pimd!(st, force_fn!, dtf;
                             slow_force_fn! = slow_force_fn!,
                             batched=batched, slow_batched=slow_batched,
                             compute_observables=true, defer_kick=false,
                             fast_rng=fast_rng, use_graph=false)
            push!(samples, obs)
            callback !== nothing && callback(obs, st)
            s += 1
        else
            s_end = s
            while s_end < ns
                nxt = s_end + 1
                (nxt > eq && ((nxt - eq) % se == 0)) && break
                s_end = nxt
            end
            burst = s_end - s + 1
            if fuse_kick
                st.kick_pending && st.kick_dt != dtf && pimd_flush_kick!(st)
                need_sync = true
                rem = burst
                if !st.kick_pending
                    if rem == 1 && s_end == ns
                        p_both = _get_pimd_graph_plan(st, force_fn!, dtf;
                                                      slow_force_fn! = slow_force_fn!,
                                                      batched=batched, slow_batched=slow_batched,
                                                      fast_rng=fast_rng, kick_mode=:half_both)
                        launch_pimd_graph!(p_both, st; nsteps=1, sync_step=need_sync)
                        need_sync = false; rem = 0
                    else
                        p_in = _get_pimd_graph_plan(st, force_fn!, dtf;
                                                    slow_force_fn! = slow_force_fn!,
                                                    batched=batched, slow_batched=slow_batched,
                                                    fast_rng=fast_rng, kick_mode=:half_in_defer)
                        launch_pimd_graph!(p_in, st; nsteps=1, sync_step=need_sync)
                        need_sync = false; rem -= 1
                    end
                end
                if rem > 0
                    if s_end == ns
                        if rem > 1
                            p_full = _get_pimd_graph_plan(st, force_fn!, dtf;
                                                          slow_force_fn! = slow_force_fn!,
                                                          batched=batched, slow_batched=slow_batched,
                                                          fast_rng=fast_rng, kick_mode=:fused_full)
                            launch_pimd_graph!(p_full, st; nsteps=rem - 1, sync_step=need_sync)
                            need_sync = false
                        end
                        p_fl = _get_pimd_graph_plan(st, force_fn!, dtf;
                                                    slow_force_fn! = slow_force_fn!,
                                                    batched=batched, slow_batched=slow_batched,
                                                    fast_rng=fast_rng, kick_mode=:fused_in_flush)
                        launch_pimd_graph!(p_fl, st; nsteps=1, sync_step=need_sync)
                    else
                        p_full = _get_pimd_graph_plan(st, force_fn!, dtf;
                                                      slow_force_fn! = slow_force_fn!,
                                                      batched=batched, slow_batched=slow_batched,
                                                      fast_rng=fast_rng, kick_mode=:fused_full)
                        launch_pimd_graph!(p_full, st; nsteps=rem, sync_step=need_sync)
                    end
                end
            else
                pimd_flush_kick!(st)
                p_both = _get_pimd_graph_plan(st, force_fn!, dtf;
                                              slow_force_fn! = slow_force_fn!,
                                              batched=batched, slow_batched=slow_batched,
                                              fast_rng=fast_rng, kick_mode=:half_both)
                launch_pimd_graph!(p_both, st; nsteps=burst, sync_step=true)
            end
            s = s_end + 1
        end
    end
    pimd_flush_kick!(st)
    return samples
end

function _run_replicas_graph!(st::BatchedReplicaState{T,D,<:CUDA.CuMatrix}, batched_force_fn!,
                              dtf::Float64, ns::Int, se::Int, compute_energy::Bool,
                              compute_virial::Bool, callback, fuse_kick::Bool) where {T,D}
    s = 1
    while s <= ns
        do_samp = (se > 0 && (s % se == 0)) || (callback !== nothing && se == 0)
        if do_samp || compute_energy || compute_virial
            step_replicas!(st, batched_force_fn!, dtf;
                           compute_energy=compute_energy, compute_virial=compute_virial,
                           defer_kick=false, use_graph=false)
            callback !== nothing && callback(st)
            s += 1
        else
            s_end = s
            while s_end < ns
                nxt = s_end + 1
                (se > 0 && (nxt % se == 0)) && break
                s_end = nxt
            end
            burst = s_end - s + 1
            if fuse_kick
                st.kick_pending && st.kick_dt != dtf && flush_replicas_kick!(st)
                need_sync = true
                rem = burst
                if !st.kick_pending
                    if rem == 1 && s_end == ns
                        p_both = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:half_both)
                        launch_replicas_graph!(p_both, st; nsteps=1, sync_step=need_sync)
                        need_sync = false; rem = 0
                    else
                        p_in = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:half_in_defer)
                        launch_replicas_graph!(p_in, st; nsteps=1, sync_step=need_sync)
                        need_sync = false; rem -= 1
                    end
                end
                if rem > 0
                    if s_end == ns
                        if rem > 1
                            p_full = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:fused_full)
                            launch_replicas_graph!(p_full, st; nsteps=rem - 1, sync_step=need_sync)
                            need_sync = false
                        end
                        p_fl = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:fused_in_flush)
                        launch_replicas_graph!(p_fl, st; nsteps=1, sync_step=need_sync)
                    else
                        p_full = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:fused_full)
                        launch_replicas_graph!(p_full, st; nsteps=rem, sync_step=need_sync)
                    end
                end
            else
                flush_replicas_kick!(st)
                p_both = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=:half_both)
                launch_replicas_graph!(p_both, st; nsteps=burst, sync_step=true)
            end
            s = s_end + 1
        end
    end
    flush_replicas_kick!(st)
    return st
end
