# ------------------------------------------------------------------
# Force-field-agnostic PIMD / RPMD / TRPMD driver (`step_pimd!`,
# `run_pimd!`) with fused cross-step `B(dt)` kicks and CUDA Graph
# capture, Markland-Manolopoulos contracted slow-force split, and
# multi-replica batched execution (`BatchedReplicaState`).
# ------------------------------------------------------------------

"""
    PIMDObservables

Instantaneous quantum nuclear observables recorded during a PIMD run.
"""
struct PIMDObservables
    step::Int
    potential_energy::Float64
    slow_energy::Float64
    kinetic_energy_cv::Float64
    kinetic_energy_prim::Float64
    total_energy_cv::Float64
    virial_trace::Float64
    pressure_cv::Float64
    radius_of_gyration::Float64
end

"""
    initialize_beads_from_positions!(state::RingPolymerState, rx0, ry0[, rz0];
                                     spread_sigma=0.0, seed=state.spec.seed) -> state

Replicate classical coordinates `(rx0, ry0[, rz0])` across all `P` beads with an
optional Gaussian thermal spread `spread_sigma` around the initial geometry.
"""
function initialize_beads_from_positions!(st::RingPolymerState{T,D}, rx0, ry0, rz0=nothing;
                                          spread_sigma::Real=0.0, seed::Integer=st.spec.seed) where {T,D}
    N = n_atoms(st); P = n_beads(st)
    length(rx0) == N && length(ry0) == N || throw(DimensionMismatch("Initial position length != N ($N)."))
    D == 3 && (rz0 === nothing || length(rz0) != N) &&
        throw(DimensionMismatch("3D RingPolymerState requires rz0 of length $N."))
    rxh = Matrix{T}(undef, N, P); ryh = Matrix{T}(undef, N, P)
    rzh = D == 3 ? Matrix{T}(undef, N, P) : zeros(T, 0, 0)
    x0 = T.(Array(rx0)); y0 = T.(Array(ry0)); z0 = D == 3 ? T.(Array(rz0)) : T[]
    σ = Float64(spread_sigma)
    s_u64 = UInt64(seed)
    @inbounds for b in 1:P, i in 1:N
        dx = σ > 0.0 ? T(σ * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x10000 + b))) : zero(T)
        dy = σ > 0.0 ? T(σ * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x20000 + b))) : zero(T)
        Lx = st.box[1]; Ly = st.box[2]
        rxh[i, b] = _pimd_wrap(x0[i] + dx, Lx, isfinite(Lx) ? inv(Lx) : zero(T))
        ryh[i, b] = _pimd_wrap(y0[i] + dy, Ly, isfinite(Ly) ? inv(Ly) : zero(T))
        if D == 3
            dz = σ > 0.0 ? T(σ * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x30000 + b))) : zero(T)
            Lz = st.box[3]
            rzh[i, b] = _pimd_wrap(z0[i] + dz, Lz, isfinite(Lz) ? inv(Lz) : zero(T))
        end
    end
    copyto!(st.rx, rxh); copyto!(st.ry, ryh)
    D == 3 && copyto!(st.rz, rzh)
    st.kick_pending = false
    return st
end

"""
    initialize_ring_polymer_velocities!(state::RingPolymerState; seed=state.spec.seed) -> state

Draw exact bead velocities from the ring-polymer Maxwell-Boltzmann distribution
at effective bead temperature `P * kT` (`σ_i = sqrt(P * kT / m_i)`).
"""
function initialize_ring_polymer_velocities!(st::RingPolymerState{T,D}; seed::Integer=st.spec.seed) where {T,D}
    N = n_atoms(st); P = n_beads(st)
    kT_bead = Float64(P) * pimd_kT(st.spec)
    im_h = Array(st.inv_mass)
    vxh = Matrix{T}(undef, N, P); vyh = Matrix{T}(undef, N, P)
    vzh = D == 3 ? Matrix{T}(undef, N, P) : zeros(T, 0, 0)
    s_u64 = UInt64(seed)
    @inbounds for b in 1:P, i in 1:N
        sig = sqrt(kT_bead * Float64(im_h[i]))
        vxh[i, b] = T(sig * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x40000 + b)))
        vyh[i, b] = T(sig * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x50000 + b)))
        if D == 3
            vzh[i, b] = T(sig * _pimd_normal(Float64, s_u64, UInt64(0), Int32(i), UInt32(0x60000 + b)))
        end
    end
    copyto!(st.vx, vxh); copyto!(st.vy, vyh)
    D == 3 && copyto!(st.vz, vzh)
    st.kick_pending = false
    return st
end

function _eval_beads!(fx, fy, fz, rx, ry, rz, box, energies::Vector{Float64}, virials::Vector{Float64},
                      force_fn!, ::Val{D}; batched::Bool, compute_energy::Bool, compute_virial::Bool) where {D}
    P = size(rx, 2)
    fill!(energies, 0.0)
    fill!(virials, 0.0)
    if batched
        rz_v = D == 3 ? vec(rz) : nothing
        fz_v = D == 3 ? vec(fz) : nothing
        res = force_fn!(vec(fx), vec(fy), fz_v, vec(rx), vec(ry), rz_v, box, P;
                        compute_energy=compute_energy, compute_virial=compute_virial)
        if res isa Tuple && length(res) == 2
            e_res, w_res = res
            if e_res isa AbstractVector
                copyto!(energies, Float64.(e_res))
            elseif e_res isa Real
                energies[1] = Float64(e_res)
            end
            if w_res isa AbstractVector
                copyto!(virials, Float64.(w_res))
            elseif w_res isa Real
                virials[1] = Float64(w_res)
            end
        elseif res isa Real
            energies[1] = Float64(res)
        end
        return nothing
    end
    for b in 1:P
        rx_b = @view rx[:, b]; ry_b = @view ry[:, b]
        fx_b = @view fx[:, b]; fy_b = @view fy[:, b]
        rz_b = D == 3 ? (@view rz[:, b]) : nothing
        fz_b = D == 3 ? (@view fz[:, b]) : nothing
        res = force_fn!(fx_b, fy_b, fz_b, rx_b, ry_b, rz_b, box;
                        compute_energy=compute_energy, compute_virial=compute_virial)
        if res isa Tuple && length(res) == 2
            energies[b] = Float64(res[1])
            virials[b] = Float64(res[2])
        elseif res isa Real
            energies[b] = Float64(res)
        end
    end
    return nothing
end

"""
    evaluate_pimd_forces!(state::RingPolymerState, force_fn!;
                          slow_force_fn!=nothing, batched=false,
                          slow_batched=batched, compute_energy=false, compute_virial=false)

Evaluate full-bead forces via `force_fn!` and (when `state.spec.n_contract > 0`
and `slow_force_fn! !== nothing`) Markland-Manolopoulos contracted slow forces
on `P_c` beads, projecting them conservatively back onto all `P` beads.
"""
function evaluate_pimd_forces!(st::RingPolymerState{T,D}, force_fn!;
                               slow_force_fn! = nothing,
                               batched::Bool=false,
                               slow_batched::Bool=batched,
                               compute_energy::Bool=false,
                               compute_virial::Bool=false) where {T,D}
    _eval_beads!(st.fx, st.fy, st.fz, st.rx, st.ry, st.rz, st.box,
                 st.bead_energies, st.bead_virials, force_fn!, Val(D);
                 batched=batched, compute_energy=compute_energy, compute_virial=compute_virial)
    if st.spec.n_contract > 0 && slow_force_fn! !== nothing
        pimd_contract_positions!(st)
        _eval_beads!(st.fx_c, st.fy_c, st.fz_c, st.rx_c, st.ry_c, st.rz_c, st.box,
                     st.slow_energies, st.slow_virials, slow_force_fn!, Val(D);
                     batched=slow_batched, compute_energy=compute_energy, compute_virial=compute_virial)
        pimd_project_forces!(st)
    elseif !isempty(st.slow_energies)
        fill!(st.slow_energies, 0.0)
        fill!(st.slow_virials, 0.0)
    end
    return st
end

function _pimd_raw_estimators(st::RingPolymerState{T,D,<:CUDA.CuMatrix}) where {T,D}
    N = n_atoms(st); P = n_beads(st)
    N == 0 && return 0.0, 0.0, 0.0
    ωP = ring_polymer_omega_p(st.spec)
    fill!(st.scratch_f64, 0.0)
    threads = min(256, cld(N, 32) * 32); blocks = cld(N, threads)
    @cuda threads=threads blocks=blocks _pimd_estimators_kernel!(
        st.scratch_f64, st.rx, st.ry, st.rz, st.fx, st.fy, st.fz,
        st.mass, st.box, ωP * ωP, Int32(N), Int32(P), Val(D))
    h = Array(st.scratch_f64)
    return h[1], h[2], h[3]
end

function _pimd_raw_estimators(st::RingPolymerState{T,D,Matrix{T}}) where {T,D}
    N = n_atoms(st); P = n_beads(st)
    ωP2 = ring_polymer_omega_p(st.spec)^2
    invP = inv(Float64(P))
    cv = 0.0; spr = 0.0; rg2 = 0.0
    @inbounds for d in 1:D
        q_arr = d == 1 ? st.rx : (d == 2 ? st.ry : st.rz)
        f_arr = d == 1 ? st.fx : (d == 2 ? st.fy : st.fz)
        Ld = st.box[d]; invLd = isfinite(Ld) ? inv(Ld) : zero(T)
        for i in 1:N
            m_i = Float64(st.mass[i])
            qref = q_arr[i, 1]
            mean_dq = 0.0
            for b in 2:P
                mean_dq += Float64(_pimd_mic(q_arr[i, b] - qref, Ld, invLd))
            end
            mean_dq *= invP
            prev_dq = 0.0
            for b in 1:P
                dq = b == 1 ? 0.0 : Float64(_pimd_mic(q_arr[i, b] - qref, Ld, invLd))
                rel = dq - mean_dq
                cv -= rel * Float64(f_arr[i, b])
                rg2 += rel * rel
                if b > 1
                    dd = dq - prev_dq
                    spr += m_i * ωP2 * dd * dd
                end
                prev_dq = dq
            end
            if P > 1
                spr += m_i * ωP2 * prev_dq * prev_dq
            end
        end
    end
    return cv, spr, rg2
end

"""
    centroid_virial_kinetic_energy(state::RingPolymerState) -> Float64

Exact Herman-Bruskin-Berne / Cao-Berne centroid virial kinetic energy estimator:
`K_cv = (D*N/2) kT - (1/(2P)) ∑_{i,b} (q_{i,b} - q̄_i) ⋅ F_{i,b}`.
"""
function centroid_virial_kinetic_energy(st::RingPolymerState{T,D}) where {T,D}
    cv, _, _ = _pimd_raw_estimators(st)
    N = n_atoms(st); P = n_beads(st)
    return 0.5 * D * N * pimd_kT(st.spec) + cv / (2.0 * P)
end

"""
    primitive_kinetic_energy(state::RingPolymerState) -> Float64

Primitive ring-polymer kinetic energy estimator:
`K_prim = (D*N*P/2) kT - (1/(2P)) ∑_{i,b} m_i ω_P^2 |q_{i,b} - q_{i,b+1}|^2`.
"""
function primitive_kinetic_energy(st::RingPolymerState{T,D}) where {T,D}
    _, spr, _ = _pimd_raw_estimators(st)
    N = n_atoms(st); P = n_beads(st)
    return 0.5 * D * N * P * pimd_kT(st.spec) - spr / (2.0 * P)
end

"""
    quantum_virial_pressure(state::RingPolymerState, mean_virial_trace::Real; volume=nothing) -> Float64

Exact quantum centroid-virial pressure estimator:
`P_cv = (2 K_cv + W̄) / (D V)`, where `W̄ = (1/P) ∑_b W_b` uses ParticleDynamics'
configurational virial convention `W = ∑ r_ij ⋅ F_ij`.
"""
function quantum_virial_pressure(st::RingPolymerState{T,D}, mean_virial_trace::Real;
                                 volume::Union{Nothing,Real}=nothing) where {T,D}
    V = volume === nothing ? prod(Float64.(st.box)) : Float64(volume)
    isfinite(V) && V > 0.0 || return NaN
    Kcv = centroid_virial_kinetic_energy(st)
    return (2.0 * Kcv + Float64(mean_virial_trace)) / (D * V)
end

"""
    ring_polymer_radius_of_gyration(state::RingPolymerState) -> Float64

Root-mean-square ring-polymer radius of gyration across all atoms:
`r_g = √((1/(N P)) ∑_{i,b} |q_{i,b} - q̄_i|^2)`.
"""
function ring_polymer_radius_of_gyration(st::RingPolymerState)
    _, _, rg2 = _pimd_raw_estimators(st)
    return sqrt(rg2 / (n_atoms(st) * n_beads(st)))
end

"""
    pimd_observables(state::RingPolymerState; volume=nothing) -> PIMDObservables

Compute instantaneous bead-averaged potential energy, centroid-virial and
primitive kinetic energies, quantum virial pressure, and radius of gyration.
"""
function pimd_observables(st::RingPolymerState{T,D}; volume::Union{Nothing,Real}=nothing) where {T,D}
    P = n_beads(st)
    Pc = st.spec.n_contract
    u_fast = sum(st.bead_energies) / P
    u_slow = Pc > 0 ? (sum(st.slow_energies) / Pc) : 0.0
    u_tot = u_fast + u_slow
    w_fast = sum(st.bead_virials) / P
    w_slow = Pc > 0 ? (sum(st.slow_virials) / Pc) : 0.0
    w_tot = w_fast + w_slow
    cv, spr, rg2 = _pimd_raw_estimators(st)
    N = n_atoms(st)
    kT = pimd_kT(st.spec)
    k_cv = 0.5 * D * N * kT + cv / (2.0 * P)
    k_prim = 0.5 * D * N * P * kT - spr / (2.0 * P)
    V = volume === nothing ? prod(Float64.(st.box)) : Float64(volume)
    press = (isfinite(V) && V > 0.0) ? (2.0 * k_cv + w_tot) / (D * V) : NaN
    rg = sqrt(rg2 / (N * P))
    return PIMDObservables(st.step, u_tot, u_slow, k_cv, k_prim, u_tot + k_cv, w_tot, press, rg)
end

"""
    pimd_flush_kick!(state::RingPolymerState) -> state

Flush any deferred trailing half-kick `B(dt/2)` so `state.vx, vy[, vz]` hold
exact full-step velocities.
"""
function pimd_flush_kick!(st::RingPolymerState)
    st.kick_pending || return st
    pimd_kick_half!(st, st.kick_dt)
    st.kick_pending = false
    return st
end

"""
    step_pimd!(state::RingPolymerState, force_fn!, dt::Real;
               slow_force_fn!=nothing, batched=false, slow_batched=batched,
               compute_observables=false, defer_kick=false,
               fast_rng=state.fast_rng, use_graph=false) -> Union{Nothing,PIMDObservables}

Advance `state` by one force-field-agnostic BAOAB ring-polymer step. When a
previous step deferred its trailing `B(dt/2)` (`state.kick_pending == true`),
the leading kick is automatically fused into `B(dt)` inside the normal-mode
kernel. When `defer_kick=true` and `compute_observables=false`, the trailing
`B(dt/2)` is deferred for fusion into the next step. Set `use_graph=true` on
GPU with a stream-capturable force callback to replay a cached CUDA Graph.
"""
function step_pimd!(st::RingPolymerState, force_fn!, dt::Real;
                    slow_force_fn! = nothing,
                    batched::Bool=false,
                    slow_batched::Bool=batched,
                    compute_observables::Bool=false,
                    defer_kick::Bool=false,
                    fast_rng::Bool=st.fast_rng,
                    use_graph::Bool=false)
    dtf = Float64(dt)
    do_defer = defer_kick && !compute_observables
    if use_graph && !compute_observables && st.rx isa CUDA.CuMatrix &&
       (!st.kick_pending || st.kick_dt == dtf)
        kmode = st.kick_pending ? (do_defer ? :fused_full : :fused_in_flush) :
                                  (do_defer ? :half_in_defer : :half_both)
        plan = _get_pimd_graph_plan(st, force_fn!, dtf;
                                    slow_force_fn! = slow_force_fn!,
                                    batched=batched, slow_batched=slow_batched,
                                    fast_rng=fast_rng, kick_mode=kmode)
        launch_pimd_graph!(plan, st; nsteps=1, sync_step=true)
        return nothing
    end
    kick_scale = st.kick_pending ? (1.0 + st.kick_dt / dtf) : 1.0
    pimd_normal_mode_step!(st, dtf; do_kick=true, kick_scale=kick_scale, fast_rng=fast_rng)
    st.kick_pending = false
    evaluate_pimd_forces!(st, force_fn!;
                          slow_force_fn! = slow_force_fn!,
                          batched=batched, slow_batched=slow_batched,
                          compute_energy=compute_observables,
                          compute_virial=compute_observables)
    if do_defer
        st.kick_pending = true
        st.kick_dt = dtf
    else
        pimd_kick_half!(st, dtf)
    end
    st.step += 1
    return compute_observables ? pimd_observables(st) : nothing
end

"""
    run_pimd!(state::RingPolymerState, force_fn!, dt::Real, nsteps::Integer;
              slow_force_fn!=nothing, batched=false, slow_batched=batched,
              sample_every=1, equil_steps=0, eval_initial=true, callback=nothing,
              fuse_kick=true, fast_rng=state.fast_rng, use_graph=false)
        -> Vector{PIMDObservables}

Run `nsteps` ring-polymer MD steps and collect sampled [`PIMDObservables`](@ref)
every `sample_every` steps after `equil_steps`. When `fuse_kick=true` (default),
consecutive non-observable steps fuse trailing `B(dt/2)` + leading `B(dt/2)` into
a single `B(dt)` inside the normal-mode kernel and flush cleanly on every
observable step and at exit so `state.vx, vy[, vz]` are always exact full-step
velocities. Set `use_graph=true` on GPU to replay cached CUDA Graphs across
non-observable bursts.
"""
function run_pimd!(st::RingPolymerState, force_fn!, dt::Real, nsteps::Integer;
                   slow_force_fn! = nothing,
                   batched::Bool=false,
                   slow_batched::Bool=batched,
                   sample_every::Integer=1,
                   equil_steps::Integer=0,
                   eval_initial::Bool=true,
                   callback=nothing,
                   fuse_kick::Bool=true,
                   fast_rng::Bool=st.fast_rng,
                   use_graph::Bool=false)
    ns = Int(nsteps); se = Int(sample_every); eq = Int(equil_steps)
    ns >= 0 || throw(ArgumentError("nsteps must be >= 0; got $ns."))
    se >= 1 || throw(ArgumentError("sample_every must be >= 1; got $se."))
    eq >= 0 || throw(ArgumentError("equil_steps must be >= 0; got $eq."))
    dtf = Float64(dt)
    if eval_initial
        pimd_flush_kick!(st)
        evaluate_pimd_forces!(st, force_fn!; slow_force_fn! = slow_force_fn!,
                              batched=batched, slow_batched=slow_batched,
                              compute_energy=false, compute_virial=false)
    end
    ns == 0 && return PIMDObservables[]
    if use_graph && st.rx isa CUDA.CuMatrix
        return _run_pimd_graph!(st, force_fn!, dtf, ns, se, eq, slow_force_fn!,
                                batched, slow_batched, callback, fuse_kick, fast_rng)
    end
    samples = PIMDObservables[]
    for s in 1:ns
        do_obs = s > eq && ((s - eq) % se == 0)
        defer = fuse_kick && !do_obs && (s < ns)
        obs = step_pimd!(st, force_fn!, dtf;
                         slow_force_fn! = slow_force_fn!,
                         batched=batched, slow_batched=slow_batched,
                         compute_observables=do_obs,
                         defer_kick=defer,
                         fast_rng=fast_rng,
                         use_graph=false)
        if obs !== nothing
            push!(samples, obs)
            callback !== nothing && callback(obs, st)
        end
    end
    return samples
end

# ------------------ Multi-Replica Batched Execution ------------------

"""
    BatchedReplicaState{T,D,M,V,U}

Contiguous `(N, R)` multi-replica state packing `R` independent classical
replicas (or `R` bead slices) into a single batched layout for saturated GPU
execution with one batched force callback, optional fused `B(dt)` kicks,
and CUDA Graph capture.
"""
mutable struct BatchedReplicaState{T<:AbstractFloat,D,M<:AbstractMatrix{T},V<:AbstractVector{T},U<:AbstractVector{UInt64}}
    rx::M; ry::M; rz::M
    vx::M; vy::M; vz::M
    fx::M; fy::M; fz::M
    mass::V
    inv_mass::V
    box::NTuple{D,T}
    step::Int
    step_dev::U
    kick_pending::Bool
    kick_dt::Float64
    energies::Vector{Float64}
    virials::Vector{Float64}
    graph_cache::Dict{Any,Any}
end

function BatchedReplicaState(N::Integer, R::Integer, D::Integer, ::Type{T}=Float64;
                             mass=1.0, box=ntuple(_ -> T(Inf), Int(D)), device::Bool=false) where {T<:AbstractFloat}
    Ni = Int(N); Ri = Int(R); Di = Int(D)
    Ni >= 1 && Ri >= 1 || throw(ArgumentError("BatchedReplicaState requires N >= 1 and R >= 1."))
    Di in (2, 3) || throw(ArgumentError("BatchedReplicaState supports 2D or 3D; got D=$Di."))
    box_t = ntuple(d -> T(box[d]), Di)
    m_h, im_h = _pimd_mass_vectors(T, Ni, mass)
    arr_m(r, c) = device ? CUDA.zeros(T, r, c) : zeros(T, r, c)
    up_v(a) = device ? CUDA.CuArray(a) : a
    rz_r = Di == 3 ? Ni : 0; rz_c = Di == 3 ? Ri : 0
    step_dev = device ? CUDA.zeros(UInt64, 1) : zeros(UInt64, 1)
    return BatchedReplicaState(
        arr_m(Ni, Ri), arr_m(Ni, Ri), arr_m(rz_r, rz_c),
        arr_m(Ni, Ri), arr_m(Ni, Ri), arr_m(rz_r, rz_c),
        arr_m(Ni, Ri), arr_m(Ni, Ri), arr_m(rz_r, rz_c),
        up_v(m_h), up_v(im_h), box_t, 0, step_dev, false, 0.0,
        zeros(Float64, Ri), zeros(Float64, Ri), Dict{Any,Any}(),
    )
end

n_replicas(st::BatchedReplicaState) = size(st.rx, 2)

function _replica_vv_drift_kernel!(rx, ry, rz, vx, vy, vz, fx, fy, fz, inv_mass,
                                   box::NTuple{D,T}, dt::T, kick_dt::T,
                                   N::Int32, R::Int32, ::Val{D}) where {T,D}
    idx = (Int32(blockIdx().x) - Int32(1)) * Int32(blockDim().x) + Int32(threadIdx().x)
    idx > N * R && return nothing
    r = (idx - Int32(1)) ÷ N + Int32(1)
    i = idx - (r - Int32(1)) * N
    @inbounds begin
        h = kick_dt * inv_mass[i]
        vx1 = fma(h, fx[i, r], vx[i, r]); vy1 = fma(h, fy[i, r], vy[i, r])
        Lx = box[1]; Ly = box[2]
        rx[i, r] = _pimd_wrap(fma(dt, vx1, rx[i, r]), Lx, isfinite(Lx) ? inv(Lx) : zero(T))
        ry[i, r] = _pimd_wrap(fma(dt, vy1, ry[i, r]), Ly, isfinite(Ly) ? inv(Ly) : zero(T))
        vx[i, r] = vx1; vy[i, r] = vy1
        if D == 3
            vz1 = fma(h, fz[i, r], vz[i, r])
            Lz = box[3]
            rz[i, r] = _pimd_wrap(fma(dt, vz1, rz[i, r]), Lz, isfinite(Lz) ? inv(Lz) : zero(T))
            vz[i, r] = vz1
        end
    end
    return nothing
end

"""
    flush_replicas_kick!(state::BatchedReplicaState) -> state

Flush any deferred trailing half-kick `B(dt/2)` on `BatchedReplicaState`.
"""
function flush_replicas_kick!(st::BatchedReplicaState{T,D}) where {T,D}
    st.kick_pending || return st
    N = size(st.rx, 1); R = size(st.rx, 2)
    total = N * R
    h = 0.5 * st.kick_dt
    if total > 0
        if st.rx isa CUDA.CuMatrix
            threads = min(256, total); blocks = cld(total, threads)
            @cuda threads=threads blocks=blocks _pimd_kick_half_kernel!(
                st.vx, st.vy, st.vz, st.fx, st.fy, st.fz, st.inv_mass,
                T(h), Int32(N), Int32(R), Val(D))
        else
            @inbounds for r in 1:R, i in 1:N
                hi = h * Float64(st.inv_mass[i])
                st.vx[i, r] = T(Float64(st.vx[i, r]) + hi * Float64(st.fx[i, r]))
                st.vy[i, r] = T(Float64(st.vy[i, r]) + hi * Float64(st.fy[i, r]))
                D == 3 && (st.vz[i, r] = T(Float64(st.vz[i, r]) + hi * Float64(st.fz[i, r])))
            end
        end
    end
    st.kick_pending = false
    return st
end

"""
    step_replicas!(state::BatchedReplicaState, batched_force_fn!, dt::Real;
                   compute_energy=false, compute_virial=false,
                   defer_kick=false, use_graph=false) -> state

Advance all `R` replicas simultaneously by one Velocity-Verlet step using a
single batched force evaluation over contiguous `(N * R)` coordinate/force vectors.
Supports cross-step fused `B(dt)` kicks (`defer_kick=true`) and cached CUDA
Graph replay (`use_graph=true` on GPU when `compute_energy=false, compute_virial=false`).
"""
function step_replicas!(st::BatchedReplicaState{T,D}, batched_force_fn!, dt::Real;
                        compute_energy::Bool=false, compute_virial::Bool=false,
                        defer_kick::Bool=false, use_graph::Bool=false) where {T,D}
    N = size(st.rx, 1); R = size(st.rx, 2)
    total = N * R
    total == 0 && return st
    dtf = Float64(dt)
    if use_graph && !compute_energy && !compute_virial && st.rx isa CUDA.CuMatrix &&
       (!st.kick_pending || st.kick_dt == dtf)
        kmode = st.kick_pending ? (defer_kick ? :fused_full : :fused_in_flush) :
                                  (defer_kick ? :half_in_defer : :half_both)
        plan = _get_replicas_graph_plan(st, batched_force_fn!, dtf; kick_mode=kmode)
        launch_replicas_graph!(plan, st; nsteps=1, sync_step=true)
        return st
    end
    h_in = (st.kick_pending ? 0.5 * st.kick_dt : 0.0) + 0.5 * dtf
    h_out = 0.5 * dtf
    if st.rx isa CUDA.CuMatrix
        total > 0 || return st
        threads = min(256, total); blocks = cld(total, threads)
        @cuda threads=threads blocks=blocks _replica_vv_drift_kernel!(
            st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.fx, st.fy, st.fz,
            st.inv_mass, st.box, T(dtf), T(h_in), Int32(N), Int32(R), Val(D))
    else
        Lx = st.box[1]; Ly = st.box[2]; iLx = isfinite(Lx) ? inv(Lx) : zero(T); iLy = isfinite(Ly) ? inv(Ly) : zero(T)
        Lz = D == 3 ? st.box[3] : zero(T); iLz = (D == 3 && isfinite(Lz)) ? inv(Lz) : zero(T)
        @inbounds for r in 1:R, i in 1:N
            hi = h_in * Float64(st.inv_mass[i])
            vx1 = Float64(st.vx[i, r]) + hi * Float64(st.fx[i, r])
            vy1 = Float64(st.vy[i, r]) + hi * Float64(st.fy[i, r])
            st.rx[i, r] = _pimd_wrap(T(Float64(st.rx[i, r]) + dtf * vx1), Lx, iLx)
            st.ry[i, r] = _pimd_wrap(T(Float64(st.ry[i, r]) + dtf * vy1), Ly, iLy)
            st.vx[i, r] = T(vx1); st.vy[i, r] = T(vy1)
            if D == 3
                vz1 = Float64(st.vz[i, r]) + hi * Float64(st.fz[i, r])
                st.rz[i, r] = _pimd_wrap(T(Float64(st.rz[i, r]) + dtf * vz1), Lz, iLz)
                st.vz[i, r] = T(vz1)
            end
        end
    end
    st.kick_pending = false
    _eval_beads!(st.fx, st.fy, st.fz, st.rx, st.ry, st.rz, st.box,
                 st.energies, st.virials, batched_force_fn!, Val(D);
                 batched=true, compute_energy=compute_energy, compute_virial=compute_virial)
    if defer_kick
        st.kick_pending = true
        st.kick_dt = dtf
    elseif st.rx isa CUDA.CuMatrix
        total > 0 || return st
        threads = min(256, total); blocks = cld(total, threads)
        @cuda threads=threads blocks=blocks _pimd_kick_half_kernel!(
            st.vx, st.vy, st.vz, st.fx, st.fy, st.fz, st.inv_mass,
            T(h_out), Int32(N), Int32(R), Val(D))
    else
        @inbounds for r in 1:R, i in 1:N
            hi = h_out * Float64(st.inv_mass[i])
            st.vx[i, r] = T(Float64(st.vx[i, r]) + hi * Float64(st.fx[i, r]))
            st.vy[i, r] = T(Float64(st.vy[i, r]) + hi * Float64(st.fy[i, r]))
            D == 3 && (st.vz[i, r] = T(Float64(st.vz[i, r]) + hi * Float64(st.fz[i, r])))
        end
    end
    st.step += 1
    return st
end

"""
    run_replicas!(state::BatchedReplicaState, batched_force_fn!, dt::Real, nsteps::Integer;
                  eval_initial=false, fuse_kick=true, use_graph=false,
                  compute_energy=false, compute_virial=false,
                  sample_every=0, callback=nothing) -> state

Run `nsteps` Velocity-Verlet steps across all `R` replicas with optional fused
`B(dt)` cross-step kicks and cached CUDA Graph bursts. Always flushes velocities
on callback steps and at exit.
"""
function run_replicas!(st::BatchedReplicaState{T,D}, batched_force_fn!, dt::Real, nsteps::Integer;
                       eval_initial::Bool=false,
                       fuse_kick::Bool=true,
                       use_graph::Bool=false,
                       compute_energy::Bool=false,
                       compute_virial::Bool=false,
                       sample_every::Integer=0,
                       callback=nothing) where {T,D}
    ns = Int(nsteps); se = Int(sample_every)
    ns >= 0 || throw(ArgumentError("nsteps must be >= 0; got $ns."))
    se >= 0 || throw(ArgumentError("sample_every must be >= 0; got $se."))
    dtf = Float64(dt)
    if eval_initial
        flush_replicas_kick!(st)
        _eval_beads!(st.fx, st.fy, st.fz, st.rx, st.ry, st.rz, st.box,
                     st.energies, st.virials, batched_force_fn!, Val(D);
                     batched=true, compute_energy=compute_energy, compute_virial=compute_virial)
    end
    ns == 0 && return st
    if use_graph && st.rx isa CUDA.CuMatrix
        return _run_replicas_graph!(st, batched_force_fn!, dtf, ns, se,
                                    compute_energy, compute_virial, callback, fuse_kick)
    end
    for s in 1:ns
        do_cb = callback !== nothing && (se == 0 || (s % se == 0))
        defer = fuse_kick && !do_cb && (s < ns)
        step_replicas!(st, batched_force_fn!, dtf;
                       compute_energy=compute_energy, compute_virial=compute_virial,
                       defer_kick=defer, use_graph=false)
        do_cb && callback(st)
    end
    return st
end

include("PIMDGraphs.jl")
