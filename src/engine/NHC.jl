# Nosé–Hoover chains inside the captured graph.
# Step order: thermostat(dt/2) · kick1 · drift · [SHAKE] · force · kick2 · [RATTLE] · thermostat(dt/2).
# Internal chain propagation and per-bath kinetic/exchange accounting run in Float64
# (syncing to the state-precision workspace arrays every stage) so `H_nhc` stays
# conserved accurately in both Float32 and Float64 runs. The pre-stage reduces live
# per-bath K and active counts from `run.v` so manual velocity edits, minimization,
# and in-place bath edits take effect immediately.

struct NHCData{S,T,V<:CuArray{T,1},C<:Union{Nothing,CuVector{Int32}}}
    spec::S                       # NHCSpec (workspace arrays are captured by address)
    Ekin::V
    kacc::CuArray{Float64,1}
    nacc::CuArray{Int32,1}
    cdof::C                       # optional per-bath holonomic constraint counts
end
NHCData(spec::S, Ekin::V, kacc::CuArray{Float64,1}, nacc::CuArray{Int32,1};
        cdof::Union{Nothing,AbstractVector{<:Real}}=nothing) where {S,T,V<:CuArray{T,1}} =
    NHCData(spec, Ekin, kacc, nacc, cdof)
NHCData(spec::S, Ekin::V, kacc::CuArray{Float64,1}, nacc::CuArray{Int32,1},
        cdof::Nothing) where {S,T,V<:CuArray{T,1}} =
    NHCData{S,T,V,Nothing}(spec, Ekin, kacc, nacc, nothing)
NHCData(spec::S, Ekin::V, kacc::CuArray{Float64,1}, nacc::CuArray{Int32,1},
        cdof::CuVector{Int32}) where {S,T,V<:CuArray{T,1}} =
    NHCData{S,T,V,CuVector{Int32}}(spec, Ekin, kacc, nacc, cdof)
NHCData(spec::S, Ekin::V, kacc::CuArray{Float64,1}, nacc::CuArray{Int32,1},
        cdof::AbstractVector{<:Real}) where {S,T,V<:CuArray{T,1}} =
    NHCData{S,T,V,CuVector{Int32}}(spec, Ekin, kacc, nacc, CuArray(Int32.(round.(Int, Array(cdof)))))

nbaths(c::NHCData) = length(c.spec.workspace.kinetic_total_per_bath)

function _nhc_stage_start_kernel!(start64, startT, K64)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= length(K64)
        @inbounds begin
            kb = K64[b]
            start64[b] = kb
            if startT !== nothing
                startT[b] = eltype(startT)(kb)
            end
        end
    end
    return nothing
end

function _nhc_stage_end_kernel!(exchange64, exchangeT, start64, K64)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= length(K64)
        @inbounds begin
            val = exchange64[b] + (start64[b] - K64[b])
            exchange64[b] = val
            if exchangeT !== nothing
                exchangeT[b] = eltype(exchangeT)(val)
            end
        end
    end
    return nothing
end

function _nhc_kinetic_kernel!(K64, K_out, dof64, dof_out, kacc, nacc, cdof, dims::Int32)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= length(K64)
        @inbounds begin
            kb = kacc[b]
            c = cdof === nothing ? Int32(0) : cdof[b]
            db = max(0.0, Float64(dims) * Float64(nacc[b]) - Float64(c))
            K64[b] = kb
            dof64[b] = db
            if K_out !== nothing
                K_out[b] = eltype(K_out)(kb)
            end
            if dof_out !== nothing
                dof_out[b] = eltype(dof_out)(db)
            end
            kacc[b] = 0.0
            nacc[b] = Int32(0)
        end
    end
    return nothing
end

function _nhc_kick_only_kernel!(v::NTuple{D,<:CuDeviceVector{T}}, f::NTuple{D,<:CuDeviceVector{Tf}},
                                coef::T, mass::T, fx) where {D,T,Tf}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(v[1]) && return nothing
    @inbounds begin
        if counted(fx, i)
            c = thermo_kick_coef(fx, coef, mass, i)
            _put!(v, i, map((a, g) -> muladd(c, T(g), a), _get(v, i), _get(f, i)))
        else
            _put!(v, i, ntuple(_ -> zero(T), Val(D)))
        end
    end
    return nothing
end

function _nhc_chain_args(spec, stage_dt::Float64)
    p = spec.params
    ws = spec.workspace
    ns = Int32(p.substeps)
    T = eltype(ws.xi)
    out_t = T === Float64 ? nothing :
        (ws.xi, ws.eta, ws.kinetic_total_per_bath, ws.thermostat_kinetic_per_bath,
         ws.thermostat_potential_per_bath, ws.last_velocity_scale_per_bath)
    common = (ws.kinetic_total_f64, ws.thermostat_kinetic_f64, ws.thermostat_potential_f64,
              ws.last_velocity_scale_f64, ws.dof_per_bath_f64, ws.target_temperature_f64,
              stage_dt, ns, out_t)
    p.propagator == SC.NHC_PROPAGATOR_LEGACY &&
        return SC._nhc_chain_stage_legacy_kernel!, (ws.xi_f64, ws.eta_f64, ws.chain_force_f64, ws.chain_masses_f64, common...)
    p.propagator == SC.NHC_PROPAGATOR_GROMACS &&
        return SC._nhc_chain_stage_gromacs_kernel!, (ws.xi_f64, ws.eta_f64, ws.chain_masses_f64, common...)
    p.propagator == SC.NHC_PROPAGATOR_LAMMPS &&
        return SC._nhc_chain_stage_lammps_kernel!, (ws.xi_f64, ws.eta_f64, ws.chain_force_f64, ws.chain_masses_f64, common...)
    throw(ArgumentError("Unsupported NHC propagator id $(p.propagator)"))
end

"""One thermostat half-stage: optional live K/dof measurement, stage start, Float64 chain,
exchange accounting, and per-bath velocity/Ekin scaling."""
function _nhc_stage!(run, c::NHCData; launch::Bool=true, measure::Bool=true)
    T = eltype(run.r[1])
    s = run.neighbors.state
    w = c.spec.workspace
    N = length(run.r[1])
    D = length(run.r)
    B = nbaths(c)
    sync_t = T !== Float64
    if measure
        am = (run.v, w.particle_bath_id, c.kacc, c.nacc, run.mass, Val(B), run.fx, s, Int32(1))
        ak = (w.kinetic_total_f64, sync_t ? w.kinetic_total_per_bath : nothing,
              w.dof_per_bath_f64, sync_t ? w.dof_per_bath : nothing,
              c.kacc, c.nacc, c.cdof, Int32(D))
        km = @cuda launch=false NL._device_if_valid!(s, _csvr_half_kernel!, am...)
        kk = @cuda launch=false NL._device_if_valid!(s, _nhc_kinetic_kernel!, ak...)
        if launch
            km(s, _csvr_half_kernel!, am...; threads=256, blocks=cld(N, 256))
            kk(s, _nhc_kinetic_kernel!, ak...; threads=32, blocks=cld(B, 32))
        end
    end
    chain, cargs = _nhc_chain_args(c.spec, Float64(run.dt) * 0.5)
    start_args = (w.kinetic_stage_start_f64, sync_t ? w.kinetic_stage_start_per_bath : nothing, w.kinetic_total_f64)
    end_args = (w.cumulative_energy_exchange_f64, sync_t ? w.cumulative_energy_exchange_per_bath : nothing,
                w.kinetic_stage_start_f64, w.kinetic_total_f64)
    scale_args = (run.v, c.Ekin, w.particle_bath_id, w.last_velocity_scale_per_bath)
    k1 = @cuda launch=false NL._device_if_valid!(s, _nhc_stage_start_kernel!, start_args...)
    k2 = @cuda launch=false NL._device_if_valid!(s, chain, cargs...)
    k3 = @cuda launch=false NL._device_if_valid!(s, _nhc_stage_end_kernel!, end_args...)
    k4 = @cuda launch=false NL._device_if_valid!(s, _csvr_scale_kernel!, scale_args...)
    if launch
        k1(s, _nhc_stage_start_kernel!, start_args...; threads=32, blocks=cld(B, 32))
        k2(s, chain, cargs...; threads=32, blocks=cld(B, 32))
        k3(s, _nhc_stage_end_kernel!, end_args...; threads=32, blocks=cld(B, 32))
        k4(s, _csvr_scale_kernel!, scale_args...; threads=256, blocks=cld(N, 256))
    end
    return nothing
end

"""Kick2 with optional RATTLE velocity projection, per-bath K/count reduction, K/dof finalization,
and the post-stage."""
function _nhc_kick!(run, c::NHCData; launch::Bool=true)
    T = eltype(run.r[1])
    s = run.neighbors.state
    w = c.spec.workspace
    N = length(run.r[1])
    D = length(run.r)
    B = nbaths(c)
    coef = (run.dt / T(2)) / run.mass
    sync_t = T !== Float64
    constrained = any(constrains_velocities, run.features)
    a2 = (w.kinetic_total_f64, sync_t ? w.kinetic_total_per_bath : nothing,
          w.dof_per_bath_f64, sync_t ? w.dof_per_bath : nothing,
          c.kacc, c.nacc, c.cdof, Int32(D))
    k2 = @cuda launch=false NL._device_if_valid!(s, _nhc_kinetic_kernel!, a2...)
    if !constrained
        a1 = (run.v, run.f, c.Ekin, w.particle_bath_id, c.kacc, c.nacc, coef, run.mass, Val(B), run.fx)
        k1 = @cuda launch=false NL._device_if_valid!(s, _csvr_kick_kernel!, a1...)
        if launch
            k1(s, _csvr_kick_kernel!, a1...; threads=256, blocks=cld(N, 256))
            k2(s, _nhc_kinetic_kernel!, a2...; threads=32, blocks=cld(B, 32))
        end
    else
        a0 = (run.v, run.f, coef, run.mass, run.fx)
        a1 = (run.v, run.f, c.Ekin, w.particle_bath_id, w.last_velocity_scale_per_bath,
              c.kacc, c.nacc, coef, run.mass, Val(B), run.fx, Val(false), Val(true))
        k0 = @cuda launch=false NL._device_if_valid!(s, _nhc_kick_only_kernel!, a0...)
        k1 = @cuda launch=false NL._device_if_valid!(s, _csvr_kick_measure_kernel!, a1...)
        foreach(f -> constrain_velocities!(run, f; launch=false), run.features)
        if launch
            k0(s, _nhc_kick_only_kernel!, a0...; threads=256, blocks=cld(N, 256))
            foreach(f -> constrain_velocities!(run, f; launch=true), run.features)
            k1(s, _csvr_kick_measure_kernel!, a1...; threads=256, blocks=cld(N, 256))
            k2(s, _nhc_kinetic_kernel!, a2...; threads=32, blocks=cld(B, 32))
        end
    end
    # During compile_integration! (launch=false), also compile the pre-stage measurement path.
    _nhc_stage!(run, c; launch, measure=!launch)
    return nothing
end
