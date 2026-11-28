module P1DECustomPotentialsGPUChecks

using Test, CUDA, ParticleDynamics, Random, LinearAlgebra, Statistics

const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists
const Def = ParticleDynamics.Definitions
const BF = ParticleDynamics.BondedForces
const F = ParticleDynamics.Filters

@inline _host_mic(dx::Float64, L::Float64) = dx - L * round(dx / L)

function _cubic_lattice(D::Int, N::Int, spacing::Float64, ::Type{T}) where {T}
    m = ceil(Int, N^(1 / D)); L = m * spacing
    pos = [zeros(T, N) for _ in 1:D]
    rng = MersenneTwister(1234 + 17 * D + N); idx = 0
    for k in 0:(m^D - 1)
        idx >= N && break; idx += 1
        c0 = mod(k, m); c1 = mod(k ÷ m, m); c2 = k ÷ (m * m)
        coords = D == 3 ? (c0, c1, c2) : (c0, c1)
        for d in 1:D
            pos[d][idx] = T((coords[d] + 0.5) * spacing - L / 2 + 0.03 * spacing * (rand(rng) - 0.5))
        end
    end
    return pos, T(L)
end

function _place!(st::SC.SimulationState{T}, pos, vel=nothing) where {T}
    perm = st.tag === nothing ? nothing : Array(st.tag)
    put(v) = perm === nothing ? T.(v) : T.(v[perm])
    copyto!(st.rx, put(pos[1])); copyto!(st.ry, put(pos[2]))
    st.rz === nothing || copyto!(st.rz, put(pos[3]))
    if vel !== nothing
        copyto!(st.vx, put(vel[1])); copyto!(st.vy, put(vel[2]))
        st.vz === nothing || copyto!(st.vz, put(vel[3]))
    end
    SC.sync_unwrapped!(st); SC.invalidate_forces!(st)
    return st
end

function _ordered(st::SC.SimulationState, arr::CuVector)
    v = Array(arr); st.tag === nothing && return v
    out = similar(v); out[Array(st.tag)] = v; return out
end

# ---- 1. Additive GPU-capturable field: 1D harmonic optical trap + 9-3 Steele slit wall ----
struct OpticalTrapSteeleWall{T} <: SC.AbstractExternalPotential
    k_trap::T; x0::T; eps_w::T; sig_w::T; zc::T; u_shift::T
    calls::Base.RefValue{Int}; with_virial::Bool
end

function OpticalTrapSteeleWall(::Type{T}; k_trap::Real=1.5, x0::Real=0.0,
                               eps_w::Real=1.0, sig_w::Real=1.0, zc::Real=2.5,
                               with_virial::Bool=true) where {T}
    s3 = (Float64(sig_w) / Float64(zc))^3; s9 = s3 * s3 * s3
    ush = Float64(eps_w) * ((2.0 / 15.0) * s9 - s3)
    return OpticalTrapSteeleWall{T}(T(k_trap), T(x0), T(eps_w), T(sig_w), T(zc), T(ush), Ref(0), with_virial)
end

SC.external_force_mode(::OpticalTrapSteeleWall) = :additive
SC.is_device_capturable(::OpticalTrapSteeleWall) = true
SC.provides_virial(p::OpticalTrapSteeleWall) = p.with_virial
SC.external_fingerprint(p::OpticalTrapSteeleWall) =
    (typeof(p), p.k_trap, p.x0, p.eps_w, p.sig_w, p.zc, p.u_shift, p.with_virial)

@inline function _steele93_1wall(d::T, eps_w::T, sig_w::T, zc::T, u_shift::T) where {T}
    if d > zero(T) && d < zc
        s = sig_w / d; s3 = s * s * s; s9 = s3 * s3 * s3
        return (eps_w / d) * (T(1.2) * s9 - T(3) * s3), eps_w * (T(2.0 / 15.0) * s9 - s3) - u_shift
    end
    return zero(T), zero(T)
end

function _trap_wall_kernel!(r::NTuple{D}, f::NTuple{D}, energy, virial, geom,
                            k_trap::T, x0::T, eps_w::T, sig_w::T, zc::T, u_shift::T,
                            ::Val{E}, ::Val{V}) where {D,T,E,V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        L = Def.box_lengths(geom, Val(D))
        dx = r[1][i] - x0; dx -= L[1] * round(dx / L[1])
        fx_add = -k_trap * dx; f[1][i] += fx_add
        half_w = T(0.5) * L[D]; zw = r[D][i]
        d_lo = zw + half_w; d_hi = half_w - zw
        f_lo, u_lo = _steele93_1wall(d_lo, eps_w, sig_w, zc, u_shift)
        f_hi, u_hi = _steele93_1wall(d_hi, eps_w, sig_w, zc, u_shift)
        f[D][i] += f_lo - f_hi
        E && (energy[i] += T(0.5) * k_trap * dx * dx + u_lo + u_hi)
        if V
            virial[i, 1] += dx * fx_add
            virial[i, D] += d_lo * f_lo + d_hi * f_hi
        end
    end
    return nothing
end

function SC.enqueue_external_forces!(p::OpticalTrapSteeleWall{T}, run, energy::Bool, virial::Bool) where {T}
    p.calls[] += 1; N = length(run.r[1]); ws = run.neighbors
    @cuda threads=256 blocks=cld(N, 256) NL._device_if_valid!(
        ws.state, _trap_wall_kernel!, run.r, run.f, run.energy, run.virial, ws.geom,
        p.k_trap, p.x0, p.eps_w, p.sig_w, p.zc, p.u_shift,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    return nothing
end

function _oracle_trap_wall(pos, box, p::OpticalTrapSteeleWall)
    D = length(box); N = length(pos[1])
    Fext = [zeros(Float64, N) for _ in 1:D]; Eext = 0.0; Wext = zeros(Float64, D == 3 ? 6 : 3)
    Lx = Float64(box[1]); half_w = 0.5 * Float64(box[D])
    k = Float64(p.k_trap); x0 = Float64(p.x0)
    ew = Float64(p.eps_w); sw = Float64(p.sig_w); zc = Float64(p.zc); ush = Float64(p.u_shift)
    for i in 1:N
        dx = _host_mic(Float64(pos[1][i]) - x0, Lx); fx = -k * dx
        Fext[1][i] += fx; Eext += 0.5 * k * dx * dx; Wext[1] += dx * fx
        z = Float64(pos[D][i]); d_lo = z + half_w; d_hi = half_w - z
        f_lo, u_lo = _steele93_1wall(d_lo, ew, sw, zc, ush)
        f_hi, u_hi = _steele93_1wall(d_hi, ew, sw, zc, ush)
        Fext[D][i] += f_lo - f_hi; Eext += u_lo + u_hi; Wext[D] += d_lo * f_lo + d_hi * f_hi
    end
    return Fext, Eext, Wext
end

struct HostAdditiveTrap{T} <: SC.AbstractExternalPotential
    k::T; calls::Base.RefValue{Int}
end
SC.external_force_mode(::HostAdditiveTrap) = :additive
SC.is_device_capturable(::HostAdditiveTrap) = false
function SC.external_forces!(p::HostAdditiveTrap{T}, st::SC.SimulationState{T}, energy::Bool) where {T}
    p.calls[] += 1
    Lx = st.rz === nothing ? st.box2[1] : st.box3[1]
    dx = st.rx .- Lx .* round.(st.rx ./ Lx)
    st.fx .-= p.k .* dx
    energy && (st.Epot .+= T(0.5) .* p.k .* (dx .* dx))
    return nothing
end

# ---- 2. Native-Julia GPU mock MLIP (:replace, capturable, virial, neighbor_list) ----
struct NativeMockMLIP{T,GLOBAL_V} <: SC.AbstractExternalPotential
    epsilon::T; sigma::T; rcut::T; rc2::T; eshift::T; calls::Base.RefValue{Int}
end

function NativeMockMLIP(::Type{T}; epsilon::Real=1.0, sigma::Real=1.0, rcut::Real=2.5,
                        use_vglobal::Bool=false) where {T}
    s2 = (Float64(sigma) / Float64(rcut))^2; s6 = s2^3
    esh = 4.0 * Float64(epsilon) * (s6 * s6 - s6)
    return NativeMockMLIP{T,use_vglobal}(T(epsilon), T(sigma), T(rcut), T(Float64(rcut)^2), T(esh), Ref(0))
end

SC.external_force_mode(::NativeMockMLIP) = :replace
SC.is_device_capturable(::NativeMockMLIP) = true
SC.provides_virial(::NativeMockMLIP) = true
SC.needs_neighbor_list(::NativeMockMLIP) = true
SC.external_fingerprint(p::NativeMockMLIP{T,GV}) where {T,GV} =
    (NativeMockMLIP, T, GV, p.epsilon, p.sigma, p.rcut, p.eshift)

function _mock_mlip_kernel!(r::NTuple{3}, f::NTuple{3}, energy, virial, flat, counts, geom,
                            eps::T, sig::T, rc2::T, eshift::T, ::Val{E}, ::Val{V}) where {T,E,V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(r[1]); i > N && return nothing
    @inbounds begin
        Lx, Ly, Lz = Def.box_lengths(geom, Val(3))
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        xi = r[1][i]; yi = r[2][i]; zi = r[3][i]
        fx_i = zero(T); fy_i = zero(T); fz_i = zero(T); e_i = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T); w5 = zero(T); w6 = zero(T)
        sig2 = sig * sig; cnt = Int(counts[i])
        for slot in 0:(cnt - 1)
            j = flat[slot * N + i]
            dx = xi - r[1][j]; dx -= ifelse(dx >= hx, Lx, zero(T)); dx += ifelse(dx < -hx, Lx, zero(T))
            dy = yi - r[2][j]; dy -= ifelse(dy >= hy, Ly, zero(T)); dy += ifelse(dy < -hy, Ly, zero(T))
            dz = zi - r[3][j]; dz -= ifelse(dz >= hz, Lz, zero(T)); dz += ifelse(dz < -hz, Lz, zero(T))
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(T) && r2 < rc2
                invr2 = one(T) / r2; s2 = sig2 * invr2; s6 = s2 * s2 * s2; s12 = s6 * s6
                fr = T(24) * eps * (T(2) * s12 - s6) * invr2
                fxij = fr * dx; fyij = fr * dy; fzij = fr * dz
                fx_i += fxij; fy_i += fyij; fz_i += fzij
                E && (e_i += T(0.5) * (T(4) * eps * (s12 - s6) - eshift))
                if V
                    w1 += T(0.5) * dx * fxij; w2 += T(0.5) * dy * fyij; w3 += T(0.5) * dz * fzij
                    w4 += T(0.5) * dx * fyij; w5 += T(0.5) * dx * fzij; w6 += T(0.5) * dy * fzij
                end
            end
        end
        f[1][i] = fx_i; f[2][i] = fy_i; f[3][i] = fz_i
        E && (energy[i] = e_i)
        if V
            virial[i, 1] = w1; virial[i, 2] = w2; virial[i, 3] = w3
            virial[i, 4] = w4; virial[i, 5] = w5; virial[i, 6] = w6
        end
    end
    return nothing
end

# Atomic-free reduction of per-particle virial into `run.virial_global` (tests global virial folding)
function _move_virial_to_vglobal_kernel!(vglobal, virial)
    c = threadIdx().x
    if c <= size(virial, 2)
        T = eltype(vglobal); acc = 0.0
        @inbounds for i in 1:size(virial, 1)
            acc += Float64(virial[i, c]); virial[i, c] = zero(T)
        end
        @inbounds vglobal[c] = T(acc)
    end
    return nothing
end

function SC.enqueue_external_forces!(p::NativeMockMLIP{T,GV}, run, energy::Bool, virial::Bool) where {T,GV}
    p.calls[] += 1; N = length(run.r[1]); ws = run.neighbors; nb = ws.list
    @cuda threads=128 blocks=cld(N, 128) NL._device_if_valid!(
        ws.state, _mock_mlip_kernel!, run.r, run.f, run.energy, run.virial,
        nb.neighbors_flat, nb.counts, ws.geom, p.epsilon, p.sigma, p.rc2, p.eshift,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    if GV && virial && run.virial_global !== nothing
        @cuda threads=6 blocks=1 NL._device_if_valid!(
            ws.state, _move_virial_to_vglobal_kernel!, run.virial_global, run.virial)
    end
    return nothing
end

struct HostIdealLJProvider{T} <: SC.AbstractExternalPotential
    rc2::T; force_calls::Base.RefValue{Int}; energy_calls::Base.RefValue{Int}
end
function SC.external_forces!(p::HostIdealLJProvider{T}, st::SC.SimulationState{T}, energy::Bool) where {T}
    p.force_calls[] += 1
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    Lx, Ly, Lz = Float64.(st.box3); N = length(rx); rc2 = Float64(p.rc2)
    fx = zeros(N); fy = zeros(N); fz = zeros(N); ep = zeros(N)
    for i in 1:N, j in (i + 1):N
        dx = _host_mic(Float64(rx[i]) - Float64(rx[j]), Lx)
        dy = _host_mic(Float64(ry[i]) - Float64(ry[j]), Ly)
        dz = _host_mic(Float64(rz[i]) - Float64(rz[j]), Lz)
        r2 = dx * dx + dy * dy + dz * dz
        if 0.0 < r2 < rc2
            ir2 = 1.0 / r2; s6 = ir2^3; s12 = s6 * s6; fr = 24.0 * (2.0 * s12 - s6) * ir2
            fx[i] += fr * dx; fy[i] += fr * dy; fz[i] += fr * dz
            fx[j] -= fr * dx; fy[j] -= fr * dy; fz[j] -= fr * dz
            energy && (u = 4.0 * (s12 - s6); ep[i] += 0.5 * u; ep[j] += 0.5 * u)
        end
    end
    copyto!(st.fx, T.(fx)); copyto!(st.fy, T.(fy)); copyto!(st.fz, T.(fz))
    energy && (copyto!(st.Epot, T.(ep)); fill!(st.virial_nonbonded, zero(T)))
    return nothing
end
function SC.external_energy(p::HostIdealLJProvider{T}, st::SC.SimulationState{T}) where {T}
    p.energy_calls[] += 1
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    Lx, Ly, Lz = Float64.(st.box3); N = length(rx); rc2 = Float64(p.rc2); E = 0.0
    for i in 1:N, j in (i + 1):N
        dx = _host_mic(Float64(rx[i]) - Float64(rx[j]), Lx)
        dy = _host_mic(Float64(ry[i]) - Float64(ry[j]), Ly)
        dz = _host_mic(Float64(rz[i]) - Float64(rz[j]), Lz)
        r2 = dx * dx + dy * dy + dz * dz
        (0.0 < r2 < rc2) && (s6 = (1.0 / r2)^3; E += 4.0 * (s6 * s6 - s6))
    end
    return E
end

# ---- 3. User-defined AbstractPairPotential (Mie-(10,5)) & CPU brute-force oracle ----
struct Mie105Potential{T<:AbstractFloat} <: SC.AbstractPairPotential
    eps::T; sig::T; rcut::T; rc2::T; eshift::T
end
function Mie105Potential(::Type{T}=Float64; eps::Real=1.0, sig::Real=1.0, rcut::Real=2.5) where {T}
    s5c = (Float64(sig) / Float64(rcut))^5
    return Mie105Potential{T}(T(eps), T(sig), T(rcut), T(Float64(rcut)^2), T(4.0 * Float64(eps) * (s5c * s5c - s5c)))
end
SC.pair_cutoff(m::Mie105Potential) = m.rcut
@inline function SC.pair_eval(m::Mie105Potential, data, ctx, j, r2::T) where {T}
    rc2 = T(m.rc2)
    inside = (r2 > zero(T)) & (r2 < rc2)
    inside || return false, zero(T), zero(T)
    invr2 = one(T) / r2; s = T(m.sig) / sqrt(r2); s2 = s * s; s5 = s2 * s2 * s; s10 = s5 * s5
    eps = T(m.eps)
    return true, T(20) * eps * (T(2) * s10 - s5) * invr2, T(4) * eps * (s10 - s5) - T(m.eshift)
end

function _cpu_pair_oracle(pos, box, pair_fn, rc::Float64)
    D = length(box); N = length(pos[1])
    Fout = [zeros(Float64, N) for _ in 1:D]; Eout = 0.0; Wout = zeros(Float64, D == 3 ? 6 : 3)
    rc2 = rc * rc; L = Float64.(box)
    for i in 1:N, j in (i + 1):N
        dr = ntuple(d -> _host_mic(Float64(pos[d][i]) - Float64(pos[d][j]), L[d]), D)
        r2 = sum(d -> dr[d] * dr[d], 1:D)
        if 0.0 < r2 < rc2
            fr, u = pair_fn(i, j, r2)
            fij = ntuple(d -> fr * dr[d], D)
            for d in 1:D; Fout[d][i] += fij[d]; Fout[d][j] -= fij[d]; end
            Eout += u
            if D == 3
                Wout[1] += dr[1] * fij[1]; Wout[2] += dr[2] * fij[2]; Wout[3] += dr[3] * fij[3]
                Wout[4] += dr[1] * fij[2]; Wout[5] += dr[1] * fij[3]; Wout[6] += dr[2] * fij[3]
            else
                Wout[1] += dr[1] * fij[1]; Wout[2] += dr[2] * fij[2]; Wout[3] += dr[1] * fij[2]
            end
        end
    end
    return Fout, Eout, Wout
end

const _SAN_PART = get(ENV, "PD_P1DE_SAN_PART", "all")

@testset "Phase 1DE: Native-Julia GPU External Potentials & Custom Pair Potentials" begin

    if _SAN_PART in ("all", "ext")
    @testset "1. Additive GPU-capturable field (optical trap + 9-3 Steele slit wall, $(D)D)" for D in (3, 2)
        T = Float64; N = D == 3 ? 125 : 64
        pos, L_raw = _cubic_lattice(D, N, 1.35, T); L = max(L_raw, T(10.0))
        for i in 1:N; pos[D][i] = clamp(pos[D][i], T(-0.5 * L + 1.3), T(0.5 * L - 1.3)); end
        box = ntuple(_ -> L, D)

        st_base = SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.8), dt=T(0.002), precision=:f64,
            spatial_reorder=false, vdw_modifier=:potential_shift)
        st_ext = SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.8), dt=T(0.002), precision=:f64,
            spatial_reorder=true, vdw_modifier=:potential_shift)
        _place!(st_base, pos)
        _place!(st_ext, pos, (Array(st_base.vx), Array(st_base.vy), (D == 3 ? Array(st_base.vz) : nothing))[1:D])

        wall = OpticalTrapSteeleWall(T; k_trap=1.2, x0=0.0, eps_w=1.0, sig_w=0.9, zc=2.5, with_virial=true)
        SC.attach_external_potential!(st_ext, wall)
        @test SC.external_force_mode(wall) === :additive && SC.is_device_capturable(wall) && SC.provides_virial(wall)

        SC.evaluate_configuration!(st_base, SC.EvaluationRequest(forces=true, energy=true, virial=true))
        SC.evaluate_configuration!(st_ext, SC.EvaluationRequest(forces=true, energy=true, virial=true))
        Fext, Eext, Wext = _oracle_trap_wall(pos, box, wall)
        @test SC.total_potential_energy(st_ext) ≈ SC.total_potential_energy(st_base) + Eext rtol=1e-12
        for (d, fname) in enumerate((:fx, :fy, :fz)[1:D])
            @test Array(getfield(st_ext, fname)) ≈ Array(getfield(st_base, fname)) .+ Fext[d] atol=1e-11 rtol=1e-11
        end
        vb = SC.total_configurational_virial(st_base); ve = SC.total_configurational_virial(st_ext)
        for (c, key) in enumerate(SC.virial_components(st_ext))
            @test getproperty(ve, key) ≈ getproperty(vb, key) + Wext[c] atol=1e-11 rtol=1e-11
        end

        spec = SC.baoab(st_ext; gamma=T(1.0), temperature=T(0.8))
        @test DE.engine_supported(st_ext, spec)
        SC.step!(st_ext, spec, st_ext.dt; compute_energy=false)
        @test st_ext.engine isa DE.StateEngine && !(st_ext.engine.plain isa DE.SplitStep) && !DE._host_forces(st_ext.engine.run)
        SC.step_many!(st_ext, spec, st_ext.dt, 60; compute_energy=false)
        calls_before = wall.calls[]; x_before = copy(Array(st_ext.rx))
        SC.step_many!(st_ext, spec, st_ext.dt, 100; compute_energy=false)
        @test wall.calls[] == calls_before && Array(st_ext.rx) != x_before
        @test all(isfinite, Array(st_ext.rx)) && all(isfinite, Array(st_ext.fx))
        DE.synchronize_state!(st_ext); @test st_ext.step == 161

        res = SC.minimize!(st_ext; method=SC.FIRE(dt_initial=0.005, dt_max=0.05),
                           force_tolerance=1e-5, max_displacement=0.05, max_iterations=20_000, max_evaluations=40_000)
        @test res.converged && res.reason === :force_tolerance && res.final_energy < res.initial_energy && res.max_force <= 1e-5
    end

    @testset "1b. Additive external field on :cluster backend & host-synced :additive + bonds" begin
        T = Float64; N = 64
        pos, L = _cubic_lattice(3, N, 1.4, T); L = max(L, T(10.0))
        for i in 1:N; pos[3][i] = clamp(pos[3][i], T(-0.5 * L + 1.3), T(0.5 * L - 1.3)); end
        box = (L, L, L); bonds = Tuple{Int32,Int32}[(Int32(2k - 1), Int32(2k)) for k in 1:8]

        st_cl = _place!(SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.5), dt=T(0.001), precision=:f64,
            spatial_reorder=false, nonbonded_backend=:cluster, bonds=bonds,
            bonding=harmonic_bond(k=50.0, r0=1.4)), pos)
        SC.evaluate_configuration!(st_cl, SC.EvaluationRequest(energy=true))
        E_base = SC.total_potential_energy(st_cl); fx_base = Array(st_cl.fx)

        wall = OpticalTrapSteeleWall(T; k_trap=0.8, eps_w=0.5, sig_w=0.9, zc=2.5, with_virial=false)
        SC.attach_external_potential!(st_cl, wall)
        SC.evaluate_configuration!(st_cl, SC.EvaluationRequest(energy=true))
        Fext, Eext, _ = _oracle_trap_wall(pos, box, wall)
        @test SC.total_potential_energy(st_cl) ≈ E_base + Eext rtol=1e-11
        @test Array(st_cl.fx) ≈ fx_base .+ Fext[1] atol=1e-10
        spec = SC.nve(st_cl)
        SC.step!(st_cl, spec, st_cl.dt; compute_energy=false)
        SC.step_many!(st_cl, spec, st_cl.dt, 20; compute_energy=false)
        c0 = wall.calls[]
        SC.step_many!(st_cl, spec, st_cl.dt, 20; compute_energy=false)
        @test wall.calls[] == c0 && st_cl.step == 41

        st_ha = _place!(SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.5), dt=T(0.001), precision=:f64,
            spatial_reorder=false, vdw_modifier=:potential_shift), pos)
        terms = BF.BondedTerms((BF.BondedFamily(BF.HarmonicBondKind(),
            BF.build_interaction_table(N, bonds, fill(1, length(bonds))),
            (CuArray(T[40.0]), CuArray(T[1.4])), T, 3; name=:hb),), 3)
        SC.attach_bonded_terms!(st_ha, terms)
        SC.evaluate_configuration!(st_ha, SC.EvaluationRequest(energy=true))
        E_ha0 = SC.total_potential_energy(st_ha); fx_ha0 = Array(st_ha.fx)
        htrap = HostAdditiveTrap(T(1.5), Ref(0))
        SC.attach_external_potential!(st_ha, htrap)
        SC.evaluate_configuration!(st_ha, SC.EvaluationRequest(energy=true))
        dx_h = [_host_mic(Float64(x), Float64(L)) for x in pos[1]]
        @test SC.total_potential_energy(st_ha) ≈ E_ha0 + 0.5 * 1.5 * sum(abs2, dx_h) rtol=1e-11
        @test Array(st_ha.fx) ≈ fx_ha0 .- 1.5 .* dx_h atol=1e-10
        SC.step!(st_ha, SC.nve(st_ha), st_ha.dt; compute_energy=true)
        @test st_ha.engine.plain isa DE.SplitStep
        res_ha = SC.minimize!(st_ha; method=SC.FIRE(dt_initial=0.005, dt_max=0.05),
                              force_tolerance=1e-5, max_displacement=0.05, max_iterations=10_000, max_evaluations=20_000)
        @test res_ha.converged
    end
    end # ext

    if _SAN_PART in ("all", "mlip_pairs")
    @testset "2. Native-Julia GPU mock MLIP (run.neighbors + ws.geom): parity, NVE, NHC, NPT, FIRE, RigidWater" begin
        T = Float64; N = 125
        pos, L = _cubic_lattice(3, N, 1.35, T); L = max(L, T(9.5)); box = (L, L, L)
        rng = MersenneTwister(2026)
        vel = [T.(0.6 .* randn(rng, N)) for _ in 1:3]
        for d in 1:3; vel[d] .-= mean(vel[d]); end
        mk_state() = _place!(SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.0), dt=T(0.002), precision=:f64,
            spatial_reorder=false, vdw_modifier=:potential_shift), pos, vel)

        # 2a. Exact parity vs UniformLJ for BOTH run.virial AND run.virial_global paths
        st_lj = mk_state()
        SC.evaluate_configuration!(st_lj, SC.EvaluationRequest(forces=true, energy=true, virial=true))
        for use_vglobal in (false, true)
            st_ml = mk_state()
            SC.attach_external_potential!(st_ml, NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5, use_vglobal))
            SC.evaluate_configuration!(st_ml, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            @test st_ml.engine isa DE.StateEngine && st_ml.engine.run.model isa DE.NoPairs
            @test SC.total_potential_energy(st_ml) ≈ SC.total_potential_energy(st_lj) rtol=1e-12
            for fn in (:fx, :fy, :fz)
                @test Array(getfield(st_ml, fn)) ≈ Array(getfield(st_lj, fn)) atol=1e-11 rtol=1e-11
            end
            @test SC.total_virial_trace(st_ml) ≈ SC.total_virial_trace(st_lj) rtol=1e-12
            @test SC.mechanical_pressure(st_ml) ≈ SC.mechanical_pressure(st_lj) rtol=1e-12
            vt_lj = SC.virial_tensor(st_lj); vt_ml = SC.virial_tensor(st_ml)
            for k in SC.virial_components(st_lj)
                @test getproperty(vt_ml, k) ≈ getproperty(vt_lj, k) rtol=1e-11 atol=1e-11
            end
        end

        # 2b. NVE conservation + zero host callbacks in step_many!
        st_nve = mk_state(); mlip_nve = NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5)
        SC.attach_external_potential!(st_nve, mlip_nve); spec_nve = SC.nve(st_nve)
        SC.step!(st_nve, spec_nve, st_nve.dt; compute_energy=true)
        @test !(st_nve.engine.plain isa DE.SplitStep)
        E0 = SC.collect_step_observables(st_nve, spec_nve).Etot
        SC.step_many!(st_nve, spec_nve, st_nve.dt, 40; compute_energy=false)
        calls0 = mlip_nve.calls[]
        SC.step_many!(st_nve, spec_nve, st_nve.dt, 200; compute_energy=false)
        @test mlip_nve.calls[] == calls0
        E1 = SC.collect_step_observables(st_nve, spec_nve).Etot
        @test abs(E1 - E0) / max(abs(E0), 1.0) < 1e-4

        # 2c. NHC extended-Hamiltonian conservation + Freeze spring survival on :replace MLIP
        st_nhc = mk_state()
        SC.attach_external_potential!(st_nhc, NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5))
        F.freeze_particles!(st_nhc; filter=F.Indices(collect(1:25:N)), mode=:spring, k=5.0)
        spec_nhc = SC.nosehooverchain(st_nhc; temperature=T(0.9), tau=T(0.2))
        SC.step!(st_nhc, spec_nhc, st_nhc.dt; compute_energy=true)
        H0 = SC.collect_step_observables(st_nhc, spec_nhc).extended_hamiltonian
        SC.step_many!(st_nhc, spec_nhc, st_nhc.dt, 200; compute_energy=false)
        H1 = SC.collect_step_observables(st_nhc, spec_nhc).extended_hamiltonian
        @test isfinite(H1) && abs(H1 - H0) / max(abs(H0), 1.0) < 1e-3

        # 2d. DeviceCRescale NPT (dynamic ws.geom + virial_global folding)
        st_cr = mk_state()
        SC.attach_external_potential!(st_cr, NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5, use_vglobal=true))
        cr = SC.StochasticCellRescalingState(st_cr; pressure=0.5, kT=1.0, compressibility=0.1, tau=1.0, seed=0x771)
        SC.attach_pressure_control!(st_cr, cr; interval=5)
        spec_cr = SC.csvr(st_cr; temperature=T(1.0), tau=T(0.1))
        @test DE.engine_supported(st_cr, spec_cr); V0 = SC.cell_volume(st_cr)
        for _ in 1:50; SC.step!(st_cr, spec_cr, st_cr.dt; compute_energy=false); end
        DE.synchronize_state!(st_cr)
        @test st_cr.engine.event !== nothing && cr.events == 10 && SC.cell_volume(st_cr) != V0 && isfinite(cr.last_pressure)

        # 2e. MonteCarloBarostatSpec NPT on NativeMockMLIP
        st_mc = mk_state()
        SC.attach_external_potential!(st_mc, NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5))
        mc = SC.MonteCarloBarostatSpec(st_mc; pressure=0.5, kT=1.0, frequency=5,
                                       mode=:isotropic, scale=:atoms, max_dV_frac=0.02, seed=0x772)
        SC.attach_pressure_control!(st_mc, mc)
        spec_mc = SC.baoab(st_mc; gamma=T(1.0), temperature=T(1.0))
        @test DE.engine_supported(st_mc, spec_mc); V0_mc = SC.cell_volume(st_mc)
        for _ in 1:60; SC.step!(st_mc, spec_mc, st_mc.dt; compute_energy=false); end
        DE.synchronize_state!(st_mc)
        @test mc.attempts == 12 && mc.accepts > 0 && SC.cell_volume(st_mc) != V0_mc

        # 2f. FIRE minimization on NativeMockMLIP + SD & FIRE on legacy host provider
        st_min = mk_state()
        SC.attach_external_potential!(st_min, NativeMockMLIP(T; epsilon=1.0, sigma=1.0, rcut=2.5))
        res_ml = SC.minimize!(st_min; method=SC.FIRE(dt_initial=0.005, dt_max=0.05),
                              force_tolerance=1e-5, max_displacement=0.05, max_iterations=20_000, max_evaluations=40_000)
        @test res_ml.converged && res_ml.final_energy < res_ml.initial_energy && res_ml.max_force <= 1e-5

        for method in (SC.SteepestDescent(initial_step=0.1), SC.FIRE(dt_initial=0.02, dt_max=0.1))
            st_hm = _place!(SC.build_simulation(; N=8, box=(T(12.0), T(12.0), T(12.0)), cutoff=T(2.5),
                skin=T(0.3), cap=Int32(16), temperature=T(0.0), dt=T(0.002), precision=:f64,
                spatial_reorder=false, use_neighborlist=false), _cubic_lattice(3, 8, 1.5, T)[1])
            SC.attach_external_potential!(st_hm, HostIdealLJProvider(T(6.25), Ref(0), Ref(0)))
            res_hm = SC.minimize!(st_hm; method=method, force_tolerance=1e-5, max_displacement=0.05,
                                  max_iterations=5_000, max_evaluations=10_000)
            @test res_hm.converged && res_hm.final_energy < res_hm.initial_energy
        end

        # 2g. NativeMockMLIP (:replace, capturable) + RigidWater constraints
        nw = 8; Nw = 3 * nw; Lw = T(10.0); oh = 1.0; hh = 1.632993161855452; θw = 2 * asin(hh / (2 * oh))
        pos_w = [zeros(T, Nw) for _ in 1:3]; triples = NTuple{3,Int}[]
        for w in 0:(nw - 1)
            o = 3 * w + 1; ox = T(-2.5 + 3.5 * (w % 2)); oy = T(-2.5 + 3.5 * ((w ÷ 2) % 2)); oz = T(-2.5 + 3.5 * (w ÷ 4))
            pos_w[1][o] = ox; pos_w[2][o] = oy; pos_w[3][o] = oz
            pos_w[1][o + 1] = ox + T(oh); pos_w[2][o + 1] = oy; pos_w[3][o + 1] = oz
            pos_w[1][o + 2] = ox + T(oh * cos(θw)); pos_w[2][o + 2] = oy + T(oh * sin(θw)); pos_w[3][o + 2] = oz
            push!(triples, (o, o + 1, o + 2))
        end
        st_rw = _place!(SC.build_simulation(; N=Nw, box=(Lw, Lw, Lw), cutoff=T(2.5), skin=T(0.35), cap=Int32(64),
            mass=repeat(T[16.0, 1.0, 1.0], nw), temperature=T(0.2), dt=T(0.001), precision=:f64,
            spatial_reorder=false, nonbonded=:none), pos_w)
        SC.attach_rigid_water!(st_rw, triples; oh=oh, hh=hh)
        SC.attach_external_potential!(st_rw, NativeMockMLIP(T; epsilon=0.1, sigma=0.8, rcut=2.5))
        @test DE.engine_supported(st_rw, SC.nve(st_rw))
        SC.step_many!(st_rw, SC.nve(st_rw), st_rw.dt, 20; compute_energy=false)
        DE.synchronize_state!(st_rw); @test st_rw.step == 20 && all(isfinite, Array(st_rw.rx))

        # 2h. Host external_energy fast hook with MonteCarloVolumeMove & MonteCarloBarostatSpec
        st_he = _place!(SC.build_simulation(; N=16, box=(T(8.0), T(8.0), T(8.0)), cutoff=T(2.5),
            skin=T(0.3), cap=Int32(32), temperature=T(0.8), dt=T(0.002), precision=:f64,
            spatial_reorder=false, use_neighborlist=false), _cubic_lattice(3, 16, 1.5, T)[1])
        hprov = HostIdealLJProvider(T(6.25), Ref(0), Ref(0))
        SC.attach_external_potential!(st_he, hprov)
        mch = SC.MonteCarloVolumeMove(st_he; pressure=1e9, kT=1.0, log_volume_step=0.02, seed=19)
        SC.evaluate_configuration!(st_he, SC.EvaluationRequest(energy=true))
        fc0 = hprov.force_calls[]; ec0 = hprov.energy_calls[]
        acc = SC.monte_carlo_volume_move!(st_he, mch)
        @test acc isa Bool && mch.attempts == 1
        @test hprov.energy_calls[] == ec0 + 1 && hprov.force_calls[] == fc0
        mc_he = SC.MonteCarloBarostatSpec(st_he; pressure=0.5, kT=1.0, frequency=2,
                                          mode=:isotropic, scale=:atoms, max_dV_frac=0.02, seed=0x773)
        SC.attach_pressure_control!(st_he, mc_he)
        @test DE.engine_supported(st_he, SC.nve(st_he))
        for _ in 1:4; SC.step!(st_he, SC.nve(st_he), st_he.dt; compute_energy=false); end
        DE.synchronize_state!(st_he); @test mc_he.attempts == 2
    end

    @testset "3. Custom AbstractPairPotential: Morse ($(D)D, $T)" for D in (2, 3), T in (Float64, Float32)
        N = D == 3 ? 125 : 64
        pos, L = _cubic_lattice(D, N, 1.25, T); L = max(L, T(9.5)); box = ntuple(_ -> L, D)
        rng = MersenneTwister(3000 + 10 * D)
        vel = [T.(0.35 .* randn(rng, N)) for _ in 1:D]
        for d in 1:D; vel[d] .-= mean(vel[d]); end

        morse = SC.MorsePotential(D0=1.2, alpha=4.5, r0=1.1, rcut=2.5, shift=true, T=T)
        st = _place!(SC.build_simulation(; N, box, pair_potential=morse, skin=T(0.35), cap=Int32(128),
            temperature=T(0.0), dt=T(0.001), precision=(T === Float64 ? :f64 : :f32),
            spatial_reorder=true, reorder_interval=10), pos, vel)

        SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
        @test st.engine isa DE.StateEngine && st.engine.run.model isa DE.CustomPairModel
        xc_ref = exp(-4.5 * (2.5 - 1.1)); esh_ref = 1.2 * xc_ref * (xc_ref - 2.0)
        morse_fn = (i, j, r2) -> (r = sqrt(r2); x = exp(-4.5 * (r - 1.1));
                                  (2.0 * 4.5 * 1.2 * x * (x - 1.0) / r, 1.2 * x * (x - 2.0) - esh_ref))
        Fora, Eora, Wora = _cpu_pair_oracle(pos, box, morse_fn, 2.5)
        tol = T === Float64 ? 1e-11 : 5e-5
        @test SC.total_potential_energy(st) ≈ Eora rtol=tol atol=tol
        for (d, fn) in enumerate((:fx, :fy, :fz)[1:D])
            @test maximum(abs.(Array(getfield(st, fn)) .- Fora[d])) <= tol * max(1.0, maximum(abs, Fora[d]))
        end
        vt = SC.total_configurational_virial(st)
        for (c, k) in enumerate(SC.virial_components(st))
            @test getproperty(vt, k) ≈ Wora[c] rtol=tol atol=tol
        end

        spec = SC.nve(st); SC.step!(st, spec, st.dt; compute_energy=true)
        E0 = SC.collect_step_observables(st, spec).Etot
        SC.step_many!(st, spec, st.dt, 250; compute_energy=false)
        E1 = SC.collect_step_observables(st, spec).Etot
        @test abs(E1 - E0) / max(abs(E0), 1.0) < (T === Float64 ? 1e-4 : 5e-3)

        if D == 3 && T === Float64
            st_npt = _place!(SC.build_simulation(; N, box, pair_potential=morse, skin=T(0.35), cap=Int32(128),
                temperature=T(0.0), dt=T(0.001), precision=:f64, spatial_reorder=false), pos, vel)
            cr = SC.StochasticCellRescalingState(st_npt; pressure=0.4, kT=0.6, compressibility=0.1, tau=1.0, seed=0x881)
            SC.attach_pressure_control!(st_npt, cr; interval=5)
            spec_cr = SC.csvr(st_npt; temperature=T(0.6), tau=T(0.1)); V0 = SC.cell_volume(st_npt)
            for _ in 1:40; SC.step!(st_npt, spec_cr, st_npt.dt; compute_energy=false); end
            DE.synchronize_state!(st_npt)
            @test cr.events == 8 && SC.cell_volume(st_npt) != V0 && isfinite(cr.last_pressure)

            res_m = SC.minimize!(st; method=SC.FIRE(dt_initial=0.005, dt_max=0.05),
                                 force_tolerance=1e-5, max_displacement=0.05, max_iterations=20_000, max_evaluations=40_000)
            @test res_m.converged && res_m.final_energy < res_m.initial_energy
        end
    end

    @testset "3b. Custom AbstractPairPotential: Yukawa with per-particle charges under spatial_reorder=true!" begin
        T = Float64; N = 125
        pos, L = _cubic_lattice(3, N, 1.35, T); L = max(L, T(10.0)); box = (L, L, L)
        rng = MersenneTwister(4040)
        vel = [T.(0.5 .* randn(rng, N)) for _ in 1:3]
        for d in 1:3; vel[d] .-= mean(vel[d]); end
        qeff_orig = T[0.4 + 0.8 * (i / N) for i in 1:N]

        yuk_sorted = SC.YukawaPotential(A=1.5, kappa=1.2, rcut=2.5, charges=copy(qeff_orig), shift=true, T=T)
        yuk_fixed  = SC.YukawaPotential(A=1.5, kappa=1.2, rcut=2.5, charges=copy(qeff_orig), shift=true, T=T)
        st_s = _place!(SC.build_simulation(; N, box, pair_potential=yuk_sorted, skin=T(0.3), cap=Int32(128),
            temperature=T(0.0), dt=T(0.002), precision=:f64, spatial_reorder=true, reorder_interval=2), pos, vel)
        st_f = _place!(SC.build_simulation(; N, box, pair_potential=yuk_fixed, skin=T(0.3), cap=Int32(128),
            temperature=T(0.0), dt=T(0.002), precision=:f64, spatial_reorder=false), pos, vel)

        SC.evaluate_configuration!(st_s, SC.EvaluationRequest(forces=true, energy=true, virial=true))
        ush_y = exp(-1.2 * 2.5) / 2.5
        yuk_fn = (i, j, r2) -> (r = sqrt(r2); e = exp(-1.2 * r); c = 1.5 * qeff_orig[i] * qeff_orig[j];
                                (c * e * (1.0 + 1.2 * r) / (r * r2), c * (e / r - ush_y)))
        Fora, Eora, Wora = _cpu_pair_oracle(pos, box, yuk_fn, 2.5)
        @test SC.total_potential_energy(st_s) ≈ Eora rtol=1e-11
        @test Array(st_s.fx) ≈ Fora[1] atol=1e-11 rtol=1e-11
        @test SC.total_virial_trace(st_s) ≈ sum(Wora[1:3]) rtol=1e-11

        spec_s = SC.nve(st_s); spec_f = SC.nve(st_f)
        for step_i in 1:120
            ce = (step_i % 30 == 0)
            SC.step!(st_s, spec_s, st_s.dt; compute_energy=ce)
            SC.step!(st_f, spec_f, st_f.dt; compute_energy=ce)
        end
        DE.synchronize_state!(st_s); DE.synchronize_state!(st_f)
        @test DE.ordering_status(st_s.engine.run).count >= 1
        @test _ordered(st_s, yuk_sorted.charges) == qeff_orig
        for fn in (:rx, :ry, :rz, :fx)
            @test _ordered(st_s, getfield(st_s, fn)) ≈ Array(getfield(st_f, fn)) atol=1e-9 rtol=1e-9
        end
        @test SC.total_potential_energy(st_s) ≈ SC.total_potential_energy(st_f) rtol=1e-10
    end

    @testset "3c. User-defined Mie-(10,5), attach/detach round-trip, fingerprint recapture & exclusions" begin
        T = Float64; N = 64
        pos, L = _cubic_lattice(3, N, 1.35, T); L = max(L, T(9.5)); box = (L, L, L)
        bonds = Tuple{Int32,Int32}[(Int32(2k - 1), Int32(2k)) for k in 1:8]
        st = _place!(SC.build_simulation(; N, box, cutoff=T(2.5), skin=T(0.35), cap=Int32(128),
            epsilon=T(1.0), sigma=T(1.0), temperature=T(0.5), dt=T(0.001), precision=:f64,
            bonds=bonds, bonding=harmonic_bond(k=40.0, r0=1.35), exclude_bonded_pairs=true), pos)

        SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true))
        E_lj = SC.total_potential_energy(st)
        mie1 = Mie105Potential(T; eps=1.0, sig=1.0, rcut=2.5)
        mie2 = Mie105Potential(T; eps=1.5, sig=1.0, rcut=2.5)
        SC.attach_pair_potential!(st, mie1)
        @test st.pair_potential === mie1 && st.nb_kind == SC.NB_KIND_CUSTOM
        SC.step!(st, SC.nve(st), st.dt; compute_energy=true)
        e1 = st.engine; @test SC.total_potential_energy(st) != E_lj

        SC.attach_pair_potential!(st, mie2)
        SC.step!(st, SC.nve(st), st.dt; compute_energy=true)
        @test st.engine !== e1

        SC.detach_pair_potential!(st)
        @test st.pair_potential === nothing && st.nb_kind == SC.NB_KIND_LJ
        _place!(st, pos)
        SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true))
        @test SC.total_potential_energy(st) ≈ E_lj rtol=1e-12
    end
    end # mlip_pairs
end

end # module
