function _nhc_active_bath_counts_kernel!(bath_counts::CuDeviceVector{Int32},
                                         particle_bath_id::CuDeviceVector{Int32})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(particle_bath_id)
        @inbounds begin
            b = Int(particle_bath_id[i])
            if 1 <= b <= length(bath_counts)
                Definitions.@red bath_counts[b] += Int32(1)
            end
        end
    end
    return nothing
end

function _nhc_active_bath_counts_with_freeze_kernel!(bath_counts::CuDeviceVector{Int32},
                                                     particle_bath_id::CuDeviceVector{Int32},
                                                     freeze_mask::CuDeviceVector{UInt8})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(particle_bath_id)
        @inbounds begin
            if freeze_mask[i] == UInt8(0)
                b = Int(particle_bath_id[i])
                if 1 <= b <= length(bath_counts)
                    Definitions.@red bath_counts[b] += Int32(1)
                end
            end
        end
    end
    return nothing
end

function _nhc_finalize_dof_kernel!(dof_per_bath::CuDeviceVector{T},
                                   dof_f64,
                                   bath_counts::CuDeviceVector{Int32},
                                   cdof,
                                   dim::Int32) where {T<:AbstractFloat}
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= length(dof_per_bath)
        @inbounds begin
            c = cdof === nothing ? Int32(0) : cdof[b]
            d64 = max(0.0, Float64(dim) * Float64(bath_counts[b]) - Float64(c))
            dof_per_bath[b] = T(d64)
            if dof_f64 !== nothing
                dof_f64[b] = d64
            end
        end
    end
    return nothing
end

function _add_com_dof_per_bath!(c::AbstractVector, st::SimulationState, ids::AbstractVector{Int32}, B::Int)
    _com_removal_active(st) || return c
    dim = _is_3d(st) ? 3 : 2
    counts = zeros(Int, B)
    @inbounds for id in ids
        b = Int(id)
        1 <= b <= B && (counts[b] += 1)
    end
    tot = sum(counts)
    tot > 1 || return c
    if B == 1
        max_sub = max(0, dim * counts[1] - Int(round(c[1])) - 1)
        c[1] += min(dim, max_sub)
        return c
    end
    rem = dim
    shares = zeros(Int, B)
    fracs = Vector{Float64}(undef, B)
    @inbounds for b in 1:B
        raw = dim * (counts[b] / tot)
        cap = max(0, dim * counts[b] - Int(round(c[b])) - 1)
        s = min(floor(Int, raw), cap)
        shares[b] = s
        fracs[b] = raw - s
        rem -= s
    end
    while rem > 0
        best_b = 0; best_f = -1.0
        @inbounds for b in 1:B
            cap = max(0, dim * counts[b] - Int(round(c[b])) - 1)
            if shares[b] < cap && fracs[b] > best_f
                best_f = fracs[b]; best_b = b
            end
        end
        best_b == 0 && break
        shares[best_b] += 1
        fracs[best_b] = -1.0
        rem -= 1
    end
    @inbounds for b in 1:B
        c[b] += shares[b]
    end
    return c
end

function _bath_constraint_dof(st::SimulationState,
                              particle_bath_id::CuArray{Int32,1},
                              B::Int)
    (st.rigid_water === nothing && st.constraint_clusters === nothing && !_com_removal_active(st)) && return nothing
    c = zeros(Int32, B)
    ids = Array(particle_bath_id)
    if st.rigid_water !== nothing
        for (o, h1, h2) in Array(st.rigid_water.workspace.atoms)
            b = Int(ids[o])
            (Int(ids[h1]) == b && Int(ids[h2]) == b) ||
                throw(ArgumentError("A rigid water's atoms must share one thermostat bath"))
            1 <= b <= B && (c[b] += Int32(3))
        end
    end
    if st.constraint_clusters !== nothing
        ws = st.constraint_clusters.workspace
        for sc in ConstraintClusters.star_cluster_members(ws)
            b = Int(ids[sc.c])
            for m in 1:Int(sc.k)
                Int(ids[sc.h[m]]) == b ||
                    throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1 <= b <= B && (c[b] += Int32(sc.k))
        end
        for gc in ConstraintClusters.general_cluster_members(ws)
            b = Int(ids[gc.atoms[1]])
            for a in gc.atoms
                Int(ids[a]) == b ||
                    throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1 <= b <= B && (c[b] += Int32(length(gc.e1)))
        end
    end
    _add_com_dof_per_bath!(c, st, ids, B)
    return CuArray(c)
end

function _update_bath_dof!(bath_counts::CuArray{Int32,1},
                           dof_per_bath::CuArray{T,1},
                           particle_bath_id::CuArray{Int32,1},
                           st::SimulationState{T};
                           dof_f64::Union{Nothing,CuArray{Float64,1}}=nothing) where {T<:AbstractFloat}
    fill!(bath_counts, Int32(0))
    fill!(dof_per_bath, zero(T))
    extra_f64 = (dof_f64 !== nothing && dof_f64 !== dof_per_bath) ? dof_f64 : nothing
    extra_f64 === nothing || fill!(extra_f64, 0.0)

    N = length(particle_bath_id)
    if N > 0
        threads = min(256, N)
        blocks = cld(N, threads)
        if st.freeze_mode == FREEZE_HOLD && st.freeze_mask !== nothing
            k = CUDA.@cuda launch=false _nhc_active_bath_counts_with_freeze_kernel!(bath_counts, particle_bath_id, st.freeze_mask::CuArray{UInt8,1})
            k(bath_counts, particle_bath_id, st.freeze_mask::CuArray{UInt8,1}; threads, blocks)
        else
            k = CUDA.@cuda launch=false _nhc_active_bath_counts_kernel!(bath_counts, particle_bath_id)
            k(bath_counts, particle_bath_id; threads, blocks)
        end
    end

    B = length(dof_per_bath)
    if B > 0
        cdof = _bath_constraint_dof(st, particle_bath_id, B)
        threads = min(256, B)
        blocks = cld(B, threads)
        dim = Int32(_is_3d(st) ? 3 : 2)
        k = CUDA.@cuda launch=false _nhc_finalize_dof_kernel!(dof_per_bath, extra_f64, bath_counts, cdof, dim)
        k(dof_per_bath, extra_f64, bath_counts, cdof, dim; threads, blocks)
    end
    return nothing
end

function _nhc_recompute_chain_masses_from_dof!(spec::NHCSpec{T}) where {T<:AbstractFloat}
    p = spec.params
    ws = spec.workspace
    dof_b = Array(ws.dof_per_bath_f64)
    M = p.chain_length
    B = length(p.target_temperature)
    q64 = Matrix{Float64}(undef, M, B)
    @inbounds for b in 1:B
        base = Float64(p.target_temperature[b]) * Float64(p.tau[b]) * Float64(p.tau[b])
        q64[1, b] = max(1.0, dof_b[b]) * base
        for j in 2:M
            q64[j, b] = base
        end
    end
    p.chain_masses = T.(q64)
    if size(ws.chain_masses) == (M, B)
        copyto!(ws.chain_masses, p.chain_masses)
        T === Float64 || copyto!(ws.chain_masses_f64, q64)
        ws.chain_masses_signature = _nhc_chain_masses_signature(p.chain_masses)
    else
        ws.chain_masses_signature = UInt64(0)
    end
    return spec
end

function _nhc_recompute_chain_masses!(spec::NHCSpec{T},
                                      st::SimulationState{T}) where {T<:AbstractFloat}
    ws = spec.workspace
    _update_bath_dof!(ws.bath_counts, ws.dof_per_bath, ws.particle_bath_id, st; dof_f64=ws.dof_per_bath_f64)
    ws.dof_dirty = false
    spec.params.auto_chain_masses && _nhc_recompute_chain_masses_from_dof!(spec)
    return spec
end

function _nhc_update_dof_per_bath!(spec::NHCSpec{T},
                                   st::SimulationState{T}) where {T<:AbstractFloat}
    ws = spec.workspace
    was_dirty = ws.dof_dirty
    _update_bath_dof!(ws.bath_counts, ws.dof_per_bath, ws.particle_bath_id, st; dof_f64=ws.dof_per_bath_f64)
    ws.dof_dirty = false
    if was_dirty && spec.params.auto_chain_masses
        _nhc_recompute_chain_masses_from_dof!(spec)
    end
    return nothing
end

function _nhc_reduce_kinetic_by_bath_kernel!(kinetic_total_per_bath::CuDeviceVector{KT},
                                             Ekin::CuDeviceVector{T},
                                             particle_bath_id::CuDeviceVector{Int32}) where {KT<:AbstractFloat,T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(Ekin)
        @inbounds begin
            b = Int(particle_bath_id[i])
            if 1 <= b <= length(kinetic_total_per_bath)
                Definitions.@red kinetic_total_per_bath[b] += KT(Ekin[i])
            end
        end
    end
    return nothing
end

function _nhc_reduce_kinetic_by_bath_with_freeze_kernel!(kinetic_total_per_bath::CuDeviceVector{KT},
                                                         Ekin::CuDeviceVector{T},
                                                         particle_bath_id::CuDeviceVector{Int32},
                                                         freeze_mask::CuDeviceVector{UInt8}) where {KT<:AbstractFloat,T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(Ekin)
        @inbounds begin
            if freeze_mask[i] == UInt8(0)
                b = Int(particle_bath_id[i])
                if 1 <= b <= length(kinetic_total_per_bath)
                    Definitions.@red kinetic_total_per_bath[b] += KT(Ekin[i])
                end
            end
        end
    end
    return nothing
end

function _nhc_reduce_kinetic_by_bath!(kinetic_total_per_bath::CuArray{KT,1},
                                      Ekin::CuArray{T,1},
                                      particle_bath_id::CuArray{Int32,1};
                                      freeze_mask::Union{Nothing,CuArray{UInt8,1}}=nothing) where {KT<:AbstractFloat,T<:AbstractFloat}
    fill!(kinetic_total_per_bath, zero(KT))
    N = length(Ekin)
    N == 0 && return nothing
    threads = min(256, N)
    blocks = cld(N, threads)
    if freeze_mask !== nothing
        k = CUDA.@cuda launch=false _nhc_reduce_kinetic_by_bath_with_freeze_kernel!(kinetic_total_per_bath, Ekin, particle_bath_id, freeze_mask)
        k(kinetic_total_per_bath, Ekin, particle_bath_id, freeze_mask; threads, blocks)
    else
        k = CUDA.@cuda launch=false _nhc_reduce_kinetic_by_bath_kernel!(kinetic_total_per_bath, Ekin, particle_bath_id)
        k(kinetic_total_per_bath, Ekin, particle_bath_id; threads, blocks)
    end
    return nothing
end

"""
    _ensure_nhc_kinetic_initialized!(spec, st)

Initialize per-bath kinetic totals and `st.Ekin` once before the first NHC
thermostat stage if no prior kick/thermostat stage has populated them.
"""
function _ensure_nhc_kinetic_initialized!(spec::NHCSpec{T},
                                          st::SimulationState{T}) where {T<:AbstractFloat}
    ws = spec.workspace
    if !ws.kinetic_initialized
        _refresh_kinetic_buffer!(st)
        fmask = (st.freeze_mode == FREEZE_HOLD && st.freeze_mask !== nothing) ? (st.freeze_mask::CuArray{UInt8,1}) : nothing
        _nhc_reduce_kinetic_by_bath!(ws.kinetic_total_f64, st.Ekin, ws.particle_bath_id; freeze_mask=fmask)
        if T !== Float64
            ws.kinetic_total_per_bath .= T.(ws.kinetic_total_f64)
        end
        ws.kinetic_initialized = true
    end
    return nothing
end

# Exact 4th-order 5-stage Suzuki-Yoshida composition weights:
#   4*w1 + w3 = 1,  4*w1^3 + w3^3 = 0  =>  w1 = 1 / (4 - 4^(1/3))
const _NHC_SY5_W1 = 1.0 / (4.0 - cbrt(4.0))
const _NHC_SY5_W3 = 1.0 - 4.0 * _NHC_SY5_W1

@inline function _nhc_gromacs_sy_weight(::Type{T}, idx::Int32) where {T<:AbstractFloat}
    if idx == Int32(3)
        return T(_NHC_SY5_W3)
    elseif idx >= Int32(1) && idx <= Int32(5)
        return T(_NHC_SY5_W1)
    end
    return zero(T)
end

@inline _nhc_sync_t!(::Nothing, xi, eta, K::Float64, therm_kin::Float64, therm_pot::Float64,
                     total_scale::Float64, M::Int, b::Int) = nothing
@inline function _nhc_sync_t!(out_t::Tuple, xi, eta, K::Float64, therm_kin::Float64, therm_pot::Float64,
                              total_scale::Float64, M::Int, b::Int)
    xi_t, eta_t, K_t, tk_t, tp_t, scale_t = out_t
    T = eltype(K_t)
    @inbounds begin
        for j in 1:M
            xi_t[j, b] = T(xi[j, b])
            eta_t[j, b] = T(eta[j, b])
        end
        K_t[b] = T(K)
        tk_t[b] = T(therm_kin)
        tp_t[b] = T(therm_pot)
        scale_t[b] = T(total_scale)
    end
    return nothing
end

function _nhc_chain_stage_legacy_kernel!(xi::CuDeviceMatrix{Float64},
                                         eta::CuDeviceMatrix{Float64},
                                         chain_force::CuDeviceMatrix{Float64},
                                         chain_masses::CuDeviceMatrix{Float64},
                                         kinetic_total_per_bath::CuDeviceVector{Float64},
                                         thermostat_kinetic_per_bath::CuDeviceVector{Float64},
                                         thermostat_potential_per_bath::CuDeviceVector{Float64},
                                         last_velocity_scale_per_bath::CuDeviceVector{Float64},
                                         dof_per_bath::CuDeviceVector{Float64},
                                         target_temperature::CuDeviceVector{Float64},
                                         stage_dt::Float64,
                                         substeps::Int32,
                                         out_t)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    nbaths = length(kinetic_total_per_bath)
    if b <= nbaths
        @inbounds begin
            M = size(xi, 1)
            dof = dof_per_bath[b]
            if dof <= 0.0
                kinetic_total_per_bath[b] = 0.0
                thermostat_kinetic_per_bath[b] = 0.0
                thermostat_potential_per_bath[b] = 0.0
                last_velocity_scale_per_bath[b] = 1.0
                _nhc_sync_t!(out_t, xi, eta, 0.0, 0.0, 0.0, 1.0, M, b)
                return nothing
            end

            ns = Int(substeps)
            h = stage_dt / Float64(ns)
            half_h = 0.5 * h
            Ttarget = target_temperature[b]
            K = kinetic_total_per_bath[b]
            total_scale = 1.0

            for _ in 1:ns
                if M == 1
                    g1 = (2.0 * K - dof * Ttarget) / chain_masses[1, b]
                    xi[1, b] += half_h * g1
                else
                    chain_force[1, b] = (2.0 * K - dof * Ttarget) / chain_masses[1, b] - xi[1, b] * xi[2, b]
                    for j in 2:(M - 1)
                        chain_force[j, b] = (chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b] - Ttarget) / chain_masses[j, b] - xi[j, b] * xi[j + 1, b]
                    end
                    chain_force[M, b] = (chain_masses[M - 1, b] * xi[M - 1, b] * xi[M - 1, b] - Ttarget) / chain_masses[M, b]
                    for j in 1:M
                        xi[j, b] += half_h * chain_force[j, b]
                    end
                end

                scale = exp(-h * xi[1, b])
                total_scale *= scale
                K *= scale * scale

                if M == 1
                    g1 = (2.0 * K - dof * Ttarget) / chain_masses[1, b]
                    xi[1, b] += half_h * g1
                else
                    chain_force[1, b] = (2.0 * K - dof * Ttarget) / chain_masses[1, b] - xi[1, b] * xi[2, b]
                    for j in 2:(M - 1)
                        chain_force[j, b] = (chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b] - Ttarget) / chain_masses[j, b] - xi[j, b] * xi[j + 1, b]
                    end
                    chain_force[M, b] = (chain_masses[M - 1, b] * xi[M - 1, b] * xi[M - 1, b] - Ttarget) / chain_masses[M, b]
                    for j in 1:M
                        xi[j, b] += half_h * chain_force[j, b]
                    end
                end

                for j in 1:M
                    eta[j, b] += h * xi[j, b]
                end
            end

            kinetic_total_per_bath[b] = K
            last_velocity_scale_per_bath[b] = total_scale

            therm_kin = 0.0
            for j in 1:M
                therm_kin += 0.5 * chain_masses[j, b] * xi[j, b] * xi[j, b]
            end
            thermostat_kinetic_per_bath[b] = therm_kin

            therm_pot = dof * Ttarget * eta[1, b]
            for j in 2:M
                therm_pot += Ttarget * eta[j, b]
            end
            thermostat_potential_per_bath[b] = therm_pot
            _nhc_sync_t!(out_t, xi, eta, K, therm_kin, therm_pot, total_scale, M, b)
        end
    end
    return nothing
end

function _nhc_chain_stage_gromacs_kernel!(xi::CuDeviceMatrix{Float64},
                                          eta::CuDeviceMatrix{Float64},
                                          chain_masses::CuDeviceMatrix{Float64},
                                          kinetic_total_per_bath::CuDeviceVector{Float64},
                                          thermostat_kinetic_per_bath::CuDeviceVector{Float64},
                                          thermostat_potential_per_bath::CuDeviceVector{Float64},
                                          last_velocity_scale_per_bath::CuDeviceVector{Float64},
                                          dof_per_bath::CuDeviceVector{Float64},
                                          target_temperature::CuDeviceVector{Float64},
                                          stage_dt::Float64,
                                          substeps::Int32,
                                          out_t)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    nbaths = length(kinetic_total_per_bath)
    if b <= nbaths
        @inbounds begin
            M = size(xi, 1)
            dof = dof_per_bath[b]
            if dof <= 0.0
                kinetic_total_per_bath[b] = 0.0
                thermostat_kinetic_per_bath[b] = 0.0
                thermostat_potential_per_bath[b] = 0.0
                last_velocity_scale_per_bath[b] = 1.0
                _nhc_sync_t!(out_t, xi, eta, 0.0, 0.0, 0.0, 1.0, M, b)
                return nothing
            end

            ns = Int(substeps)
            Ttarget = target_temperature[b]
            K = kinetic_total_per_bath[b]
            total_scale = 1.0

            for _ in 1:ns
                for sy_idx in Int32(1):Int32(5)
                    time_step = stage_dt * _nhc_gromacs_sy_weight(Float64, sy_idx) / Float64(ns)

                    for j in M:-1:1
                        kinetic2 = if j == 1
                            2.0 * K
                        else
                            chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b]
                        end
                        num_dof = j == 1 ? dof : 1.0
                        xi_accel = (kinetic2 - num_dof * Ttarget) / chain_masses[j, b]
                        local_scale = if j < M
                            exp(-0.25 * time_step * xi[j + 1, b])
                        else
                            1.0
                        end
                        xi[j, b] = local_scale * (xi[j, b] * local_scale + 0.5 * time_step * xi_accel)
                    end

                    system_scale = exp(-time_step * xi[1, b])
                    total_scale *= system_scale
                    K *= system_scale * system_scale

                    for j in 1:M
                        eta[j, b] += time_step * xi[j, b]

                        kinetic2 = if j == 1
                            2.0 * K
                        else
                            chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b]
                        end
                        num_dof = j == 1 ? dof : 1.0
                        xi_accel = (kinetic2 - num_dof * Ttarget) / chain_masses[j, b]
                        local_scale = if j < M
                            exp(-0.25 * time_step * xi[j + 1, b])
                        else
                            1.0
                        end
                        xi[j, b] = local_scale * (xi[j, b] * local_scale + 0.5 * time_step * xi_accel)
                    end
                end
            end

            kinetic_total_per_bath[b] = K
            last_velocity_scale_per_bath[b] = total_scale

            therm_kin = 0.0
            for j in 1:M
                therm_kin += 0.5 * chain_masses[j, b] * xi[j, b] * xi[j, b]
            end
            thermostat_kinetic_per_bath[b] = therm_kin

            therm_pot = dof * Ttarget * eta[1, b]
            for j in 2:M
                therm_pot += Ttarget * eta[j, b]
            end
            thermostat_potential_per_bath[b] = therm_pot
            _nhc_sync_t!(out_t, xi, eta, K, therm_kin, therm_pot, total_scale, M, b)
        end
    end
    return nothing
end

function _nhc_chain_stage_lammps_kernel!(xi::CuDeviceMatrix{Float64},
                                         eta::CuDeviceMatrix{Float64},
                                         chain_force::CuDeviceMatrix{Float64},
                                         chain_masses::CuDeviceMatrix{Float64},
                                         kinetic_total_per_bath::CuDeviceVector{Float64},
                                         thermostat_kinetic_per_bath::CuDeviceVector{Float64},
                                         thermostat_potential_per_bath::CuDeviceVector{Float64},
                                         last_velocity_scale_per_bath::CuDeviceVector{Float64},
                                         dof_per_bath::CuDeviceVector{Float64},
                                         target_temperature::CuDeviceVector{Float64},
                                         stage_dt::Float64,
                                         substeps::Int32,
                                         out_t)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    nbaths = length(kinetic_total_per_bath)
    if b <= nbaths
        @inbounds begin
            M = size(xi, 1)
            dof = dof_per_bath[b]
            if dof <= 0.0
                kinetic_total_per_bath[b] = 0.0
                thermostat_kinetic_per_bath[b] = 0.0
                thermostat_potential_per_bath[b] = 0.0
                last_velocity_scale_per_bath[b] = 1.0
                _nhc_sync_t!(out_t, xi, eta, 0.0, 0.0, 0.0, 1.0, M, b)
                return nothing
            end

            ns = Int(substeps)
            # Each call integrates one half-stage of duration `stage_dt = dt/2`
            # (split across `ns` reversible MTTK substeps of duration `h = stage_dt / ns`).
            h = stage_dt / Float64(ns)
            half_h = 0.5 * h
            quarter_h = 0.25 * h
            Ttarget = target_temperature[b]
            K = kinetic_total_per_bath[b]
            total_scale = 1.0

            for j in 2:M
                chain_force[j, b] = (chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b] - Ttarget) / chain_masses[j, b]
            end

            for _ in 1:ns
                accel1 = (2.0 * K - dof * Ttarget) / chain_masses[1, b]

                for j in M:-1:2
                    expfac = j < M ? exp(-quarter_h * xi[j + 1, b]) : 1.0
                    xi[j, b] *= expfac
                    xi[j, b] += chain_force[j, b] * half_h
                    xi[j, b] *= expfac
                end

                expfac1 = M > 1 ? exp(-quarter_h * xi[2, b]) : 1.0
                xi[1, b] *= expfac1
                xi[1, b] += accel1 * half_h
                xi[1, b] *= expfac1

                scale = exp(-h * xi[1, b])
                total_scale *= scale
                K *= scale * scale

                accel1 = (2.0 * K - dof * Ttarget) / chain_masses[1, b]

                for j in 1:M
                    eta[j, b] += h * xi[j, b]
                end

                xi[1, b] *= expfac1
                xi[1, b] += accel1 * half_h
                xi[1, b] *= expfac1

                for j in 2:M
                    expfac = j < M ? exp(-quarter_h * xi[j + 1, b]) : 1.0
                    xi[j, b] *= expfac
                    chain_force[j, b] = (chain_masses[j - 1, b] * xi[j - 1, b] * xi[j - 1, b] - Ttarget) / chain_masses[j, b]
                    xi[j, b] += chain_force[j, b] * half_h
                    xi[j, b] *= expfac
                end
            end

            kinetic_total_per_bath[b] = K
            last_velocity_scale_per_bath[b] = total_scale

            therm_kin = 0.0
            for j in 1:M
                therm_kin += 0.5 * chain_masses[j, b] * xi[j, b] * xi[j, b]
            end
            thermostat_kinetic_per_bath[b] = therm_kin

            therm_pot = dof * Ttarget * eta[1, b]
            for j in 2:M
                therm_pot += Ttarget * eta[j, b]
            end
            thermostat_potential_per_bath[b] = therm_pot
            _nhc_sync_t!(out_t, xi, eta, K, therm_kin, therm_pot, total_scale, M, b)
        end
    end
    return nothing
end
