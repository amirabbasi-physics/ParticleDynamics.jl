#!/usr/bin/env julia
# ==============================================================================
# Tutorial T09: Confined Fluids in Slit Nanopores — Oscillatory Solvation
#               Layering & Anisotropic Diffusion
# ==============================================================================
#
# Reproduces confined-fluid phenomenology in reduced LJ units
# (sigma = 1, epsilon = 1, m = 1):
#   - Snook & Henderson (1978), J. Chem. Phys. 68, 2134–2139
#   - Snook & van Megen (1980), J. Chem. Phys. 72, 2907–2913
#   - Magda, Tirrell & Davis (1985), J. Chem. Phys. 83, 1888–1901
#
# Exercises ParticleDynamics v1.2.0 APIs:
#   1. Zero-sync GPU-capturable `:additive` AbstractExternalPotential
#      (9–3 Steele slit-pore wall with provides_virial=true, 0 host callbacks/step)
#   2. Explicit atomistic crystalline FCC(100) walls via FreezeGroup(mode=:hold)
#      and multi-type PairTable (zero wall–wall work, direct fluid-on-wall force)
#   3. FIRE energy minimization (`minimize!(sim; mobile=fluid_group, ...)`)
#   4. Two-stage BAOAB thermalization -> CSVR canonical production on the mobile
#      fluid group (preserving unperturbed lateral self-diffusion D_parallel)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T09_slit_nanopore_confinement/run.jl
#   julia --project tutorials/T09_slit_nanopore_confinement/run.jl
# ==============================================================================

using CUDA
using ParticleDynamics
using Random
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists

# ==============================================================================
# 1. GPU-capturable `:additive` 9–3 Steele slit-pore wall potential
# ==============================================================================
# Walls lie at z = -H/2 and z = +H/2 inside a larger periodic box Lz = H + 8*sigma
# so fluid atoms never interact with periodic images across the slit walls.
#
#   V_93(dz) = eps_w * [ (2/15)*(sig_w/dz)^9 - (sig_w/dz)^3 ] - V_93(z_c)
#   f_93(dz) = -dV/d(dz) = (eps_w / dz) * [ (6/5)*(sig_w/dz)^9 - 3*(sig_w/dz)^3 ]
#
# Local virial contribution W_zz^(wall) = d_lo * f_lo + d_hi * f_hi ensures the
# Clausius mechanical–virial identity:
#   P_zz^(wall) = <sum_i (f_lo + f_hi)> / (2 A) == <K_zz + W_zz^(ff) + W_zz^(wall)> / (A H).

struct Steele93SlitWall{T<:AbstractFloat} <: AbstractExternalPotential
    half_H::T
    eps_w::T
    sig_w::T
    zc::T
    u_shift::T
    calls::Base.RefValue{Int}
end

function Steele93SlitWall(::Type{T}=Float64; H::Real, eps_w::Real=3.5,
                          sig_w::Real=1.0, zc::Real=3.5) where {T<:AbstractFloat}
    s3 = (Float64(sig_w) / Float64(zc))^3
    s9 = s3 * s3 * s3
    ush = Float64(eps_w) * ((2.0 / 15.0) * s9 - s3)
    return Steele93SlitWall{T}(T(0.5 * Float64(H)), T(eps_w), T(sig_w), T(zc), T(ush), Ref(0))
end

SC.external_force_mode(::Steele93SlitWall) = :additive
SC.is_device_capturable(::Steele93SlitWall) = true
SC.provides_virial(::Steele93SlitWall) = true
SC.external_fingerprint(p::Steele93SlitWall) =
    (typeof(p), p.half_H, p.eps_w, p.sig_w, p.zc, p.u_shift)

@inline function steele93_1wall(d::T, eps_w::T, sig_w::T, zc::T, u_shift::T) where {T}
    if d > zero(T) && d < zc
        s = sig_w / d
        s3 = s * s * s
        s9 = s3 * s3 * s3
        f = (eps_w / d) * (T(1.2) * s9 - T(3) * s3)
        u = eps_w * (T(2.0 / 15.0) * s9 - s3) - u_shift
        return f, u
    end
    return zero(T), zero(T)
end

function _steele93_slit_kernel!(r::NTuple{3}, f::NTuple{3}, energy, virial,
                                half_H::T, eps_w::T, sig_w::T, zc::T, u_shift::T,
                                ::Val{E}, ::Val{V}) where {T,E,V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        z = r[3][i]
        d_lo = z + half_H
        d_hi = half_H - z
        f_lo, u_lo = steele93_1wall(d_lo, eps_w, sig_w, zc, u_shift)
        f_hi, u_hi = steele93_1wall(d_hi, eps_w, sig_w, zc, u_shift)
        f[3][i] += f_lo - f_hi
        E && (energy[i] += u_lo + u_hi)
        if V
            virial[i, 3] += d_lo * f_lo + d_hi * f_hi
        end
    end
    return nothing
end

function SC.enqueue_external_forces!(p::Steele93SlitWall{T}, run, energy::Bool, virial::Bool) where {T}
    p.calls[] += 1
    N = length(run.r[1])
    ws = run.neighbors
    @cuda threads=256 blocks=cld(N, 256) NL._device_if_valid!(
        ws.state, _steele93_slit_kernel!, run.r, run.f, run.energy, run.virial,
        p.half_H, p.eps_w, p.sig_w, p.zc, p.u_shift,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    return nothing
end

# ==============================================================================
# 2. Geometry, Observables & Statistical Helpers
# ==============================================================================

function wall_normal_pressure(z_host::AbstractVector{<:Real}, p::Steele93SlitWall, area::Float64)
    half_H = Float64(p.half_H); ew = Float64(p.eps_w); sw = Float64(p.sig_w)
    zc = Float64(p.zc); ush = Float64(p.u_shift)
    fsum = 0.0
    @inbounds for z in z_host
        zf = Float64(z)
        f_lo, _ = steele93_1wall(zf + half_H, ew, sw, zc, ush)
        f_hi, _ = steele93_1wall(half_H - zf, ew, sw, zc, ush)
        fsum += f_lo + f_hi
    end
    return fsum / (2.0 * area)
end

"""Place `N` fluid atoms on a non-overlapping layered grid inside `(-H/2 + margin, H/2 - margin)`."""
function place_slit_fluid(N::Int, Lx::Float64, Ly::Float64, H::Float64;
                          margin::Float64=0.82, seed::Int=42)
    rng = MersenneTwister(seed)
    span = max(0.0, H - 2.0 * margin)
    nz = max(1, round(Int, span / 0.88) + 1)
    nxy = ceil(Int, sqrt(N / nz))
    while nxy * nxy * nz < N
        nxy += 1
    end
    dx = Lx / nxy
    dy = Ly / nxy
    zs = nz == 1 ? [0.0] : collect(range(-0.5 * span, 0.5 * span; length=nz))
    pts = NTuple{3,Float64}[]
    sizehint!(pts, nxy * nxy * nz)
    for iz in 1:nz, ix in 0:(nxy - 1), iy in 0:(nxy - 1)
        x = (ix + 0.5 + 0.04 * (rand(rng) - 0.5)) * dx - 0.5 * Lx
        y = (iy + 0.5 + 0.04 * (rand(rng) - 0.5)) * dy - 0.5 * Ly
        z = zs[iz] + (nz > 1 ? 0.02 * (rand(rng) - 0.5) : 0.0)
        push!(pts, (x, y, z))
    end
    shuffle!(rng, pts)
    return pts[1:N]
end

"""Zero lateral center-of-mass velocity of the first `nfluid` particles (for smooth frictionless walls)."""
function zero_fluid_com_xy!(st::SC.SimulationState{T}, nfluid::Int) where {T}
    SC._engine_boundary!(st.engine, st)
    vx = Array(st.vx); vy = Array(st.vy)
    if st.tag === nothing
        vx[1:nfluid] .-= mean(@view vx[1:nfluid])
        vy[1:nfluid] .-= mean(@view vy[1:nfluid])
    else
        tag = Array(st.tag)
        slots = [k for k in eachindex(tag) if tag[k] <= nfluid]
        mx = mean(vx[slots]); my = mean(vy[slots])
        for k in slots
            vx[k] -= mx; vy[k] -= my
        end
    end
    copyto!(st.vx, vx); copyto!(st.vy, vy)
    return nothing
end

"""Build a 3-layer-per-side FCC(100) crystalline slit wall with innermost planes at `z = ±H/2`."""
function build_fcc100_slit_walls(nx::Int, ny::Int, H::Float64; rho_s::Float64=1.0, nlayers::Int=3)
    a = (4.0 / rho_s)^(1.0 / 3.0)
    d_layer = 0.5 * a
    Lx = nx * a
    Ly = ny * a
    pts = NTuple{3,Float64}[]
    n_bot = 0
    for side in (-1.0, 1.0)
        for lay in 0:(nlayers - 1)
            # Innermost atomic planes lie at z = ±H/2 (wall-plane separation = H)
            z_plane = side * (0.5 * H + lay * d_layer)
            shift = isodd(lay) ? 0.5 : 0.0
            for ix in 0:(nx - 1), iy in 0:(ny - 1)
                for (ox, oy) in ((0.0, 0.0), (0.5, 0.5))
                    x = mod((ix + ox + shift) * a, Lx) - 0.5 * Lx
                    y = mod((iy + oy) * a, Ly) - 0.5 * Ly
                    push!(pts, (x, y, z_plane))
                end
            end
        end
        side < 0 && (n_bot = length(pts))
    end
    wall_thickness = (nlayers - 1) * d_layer
    return pts, n_bot, Lx, Ly, a, d_layer, wall_thickness
end

"""Compute multiple-time-origin anisotropic MSD (`xy` and `z`) and block-averaged `D_parallel`."""
function analyze_anisotropic_msd(U_raw::Array{Float64,3}, dt_frame::Float64;
                                 nblocks::Int=8, max_lag_frac::Float64=0.45,
                                 sub_com_xy::Bool=true)
    N, _, nf = size(U_raw)
    Ux = copy(U_raw[:, 1, :]); Uy = copy(U_raw[:, 2, :]); Uz = copy(U_raw[:, 3, :])
    if sub_com_xy
        @inbounds for k in 1:nf
            mx = mean(@view Ux[:, k]); my = mean(@view Uy[:, k])
            for i in 1:N
                Ux[i, k] -= mx; Uy[i, k] -= my
            end
        end
    end

    # Block-averaged D_parallel from `nb` contiguous equal-length trajectory blocks
    nb = min(nblocks, max(2, nf ÷ 10))
    blen = nf ÷ nb
    ml_blk = max(4, min(floor(Int, blen * max_lag_frac), blen - 2))
    D_blk = zeros(Float64, nb)

    i1 = max(2, ml_blk ÷ 3)
    i2 = ml_blk
    ts_fit = collect(i1:i2) .* dt_frame
    tm = mean(ts_fit)
    denom = 4.0 * sum((ts_fit .- tm) .^ 2)

    for b in 1:nb
        k0 = (b - 1) * blen
        mxy_b = zeros(Float64, ml_blk)
        for lag in 1:ml_blk
            sxy = 0.0; cnt = blen - lag
            @inbounds for j in 1:cnt
                t1 = k0 + j; t2 = t1 + lag; acc_xy = 0.0
                for i in 1:N
                    dx = Ux[i, t2] - Ux[i, t1]
                    dy = Uy[i, t2] - Uy[i, t1]
                    acc_xy += dx * dx + dy * dy
                end
                sxy += acc_xy / N
            end
            mxy_b[lag] = sxy / cnt
        end
        ys = @view mxy_b[i1:i2]
        ym = mean(ys)
        D_blk[b] = sum((ts_fit .- tm) .* (ys .- ym)) / denom
    end

    D_mean = mean(D_blk)
    D_sem = nb > 1 ? std(D_blk) / sqrt(nb) : 0.0

    # Longer-lag MSD curves (4 blocks) to resolve transverse <dz^2(t)> saturation plateau cleanly
    nb_c = min(4, max(2, nf ÷ 10))
    blen_c = nf ÷ nb_c
    ml_c = max(4, min(floor(Int, blen_c * 0.55), blen_c - 2))
    msd_xy_c = zeros(Float64, ml_c, nb_c)
    msd_z_c = zeros(Float64, ml_c, nb_c)
    for b in 1:nb_c
        k0 = (b - 1) * blen_c
        for lag in 1:ml_c
            sxy = 0.0; sz = 0.0; cnt = blen_c - lag
            @inbounds for j in 1:cnt
                t1 = k0 + j; t2 = t1 + lag
                acc_xy = 0.0; acc_z = 0.0
                for i in 1:N
                    dx = Ux[i, t2] - Ux[i, t1]
                    dy = Uy[i, t2] - Uy[i, t1]
                    dz = Uz[i, t2] - Uz[i, t1]
                    acc_xy += dx * dx + dy * dy
                    acc_z += dz * dz
                end
                sxy += acc_xy / N
                sz += acc_z / N
            end
            msd_xy_c[lag, b] = sxy / cnt
            msd_z_c[lag, b] = sz / cnt
        end
    end

    lags_t = collect(1:ml_c) .* dt_frame
    msd_xy_mean = [mean(@view msd_xy_c[l, :]) for l in 1:ml_c]
    msd_xy_sem = [std(@view msd_xy_c[l, :]) / sqrt(nb_c) for l in 1:ml_c]
    msd_z_mean = [mean(@view msd_z_c[l, :]) for l in 1:ml_c]
    msd_z_sem = [std(@view msd_z_c[l, :]) / sqrt(nb_c) for l in 1:ml_c]

    # Long-time z-plateau: average over the last third of full-trajectory lags
    ml_full = min(max(ml_c, nf ÷ 3), nf - 2)
    msd_z_tail = Float64[]
    for lag in max(1, (2 * ml_full) ÷ 3):ml_full
        sz = 0.0; cnt = nf - lag
        @inbounds for t1 in 1:cnt
            t2 = t1 + lag; acc = 0.0
            for i in 1:N
                dz = Uz[i, t2] - Uz[i, t1]
                acc += dz * dz
            end
            sz += acc / N
        end
        push!(msd_z_tail, sz / cnt)
    end
    msd_z_plateau = mean(msd_z_tail)

    return (; lags_t, msd_xy_mean, msd_xy_sem, msd_z_mean, msd_z_sem,
            D_mean, D_sem, msd_z_plateau)
end

"""Compute symmetrized slab density profile `rho(z)` with block-averaged SEM and layer peak metrics."""
function analyze_density_profile(pos_frames::Array{Float64,3}, nfluid::Int,
                                 H::Float64, area::Float64, rho_eff::Float64;
                                 nblocks::Int=8, target_dz::Float64=0.05)
    _, _, nf = size(pos_frames)
    nbins = max(40, 2 * round(Int, H / (2.0 * target_dz)))  # even number of bins -> exact +/-z symmetry
    dz_bin = H / nbins
    nb = min(nblocks, max(2, nf ÷ 4))
    blen = nf ÷ nb
    rho_blk = zeros(Float64, nbins, nb)
    var_z_blk = zeros(Float64, nb)

    for b in 1:nb
        k1 = (b - 1) * blen + 1; k2 = b * blen
        hist = zeros(Float64, nbins)
        z2_sum = 0.0; z_sum = 0.0; cnt = 0
        @inbounds for k in k1:k2, i in 1:nfluid
            z = pos_frames[i, 3, k]
            bin = clamp(floor(Int, (z + 0.5 * H) / dz_bin) + 1, 1, nbins)
            hist[bin] += 1.0
            z_sum += z; z2_sum += z * z; cnt += 1
        end
        raw = hist ./ (blen * area * dz_bin)
        rho_blk[:, b] = 0.5 .* (raw .+ reverse(raw))
        zm = z_sum / cnt
        var_z_blk[b] = z2_sum / cnt - zm * zm
    end

    z_grid = [(-0.5 * H + (b - 0.5) * dz_bin) for b in 1:nbins]
    rho_mean = [mean(@view rho_blk[b, :]) for b in 1:nbins]
    rho_sem = [std(@view rho_blk[b, :]) / sqrt(nb) for b in 1:nbins]
    static_2var = 2.0 * mean(var_z_blk)

    # Identify distinct density peaks separated by >= 0.55 sigma
    raw_pks = [b for b in 2:(nbins - 1) if rho_mean[b] > rho_mean[b - 1] &&
               rho_mean[b] >= rho_mean[b + 1] && rho_mean[b] > 0.70 * rho_eff]
    pks = Int[]
    for b in raw_pks
        if isempty(pks) || (z_grid[b] - z_grid[pks[end]] >= 0.55)
            push!(pks, b)
        elseif rho_mean[b] > rho_mean[pks[end]]
            pks[end] = b
        end
    end
    spacings = length(pks) >= 2 ? diff(z_grid[pks]) : Float64[]
    layer_spacing = isempty(spacings) ? NaN : mean(spacings)
    rho_max_ratio = maximum(rho_mean) / rho_eff

    return (; z_grid, rho_mean, rho_sem, n_layers=length(pks),
            layer_spacing, rho_max_ratio, static_2var)
end

"""Widom test-particle chemical potential `mu` in a smooth 9–3 slit with block-averaged SEM."""
function widom_mu_slit(pos_frames::Array{Float64,3}, Lx::Float64, Ly::Float64, H::Float64,
                       wall::Steele93SlitWall, Tstar::Float64, rc::Float64;
                       ntrials::Int=2000, nframes_sample::Int=80, seed::Int=9001)
    N, _, nf = size(pos_frames)
    rc2 = rc * rc; s6c = (1.0 / rc)^6; ush_lj = 4.0 * (s6c * s6c - s6c)
    half_H = Float64(wall.half_H); ew = Float64(wall.eps_w); sw = Float64(wall.sig_w)
    zc = Float64(wall.zc); ush_w = Float64(wall.u_shift)
    z_pad = 0.60 * sw
    frac = max(0.0, (H - 2.0 * z_pad) / H)
    rng = MersenneTwister(seed)
    step_f = max(1, nf ÷ nframes_sample)
    bvals = Float64[]
    @inbounds for k in 1:step_f:nf
        acc = 0.0
        for _ in 1:ntrials
            xt = (rand(rng) - 0.5) * Lx
            yt = (rand(rng) - 0.5) * Ly
            zt = (rand(rng) - 0.5) * (H - 2.0 * z_pad)
            _, u_lo = steele93_1wall(zt + half_H, ew, sw, zc, ush_w)
            _, u_hi = steele93_1wall(half_H - zt, ew, sw, zc, ush_w)
            dU = u_lo + u_hi
            dU > 40.0 * Tstar && continue
            ov = false
            for i in 1:N
                dx = xt - pos_frames[i, 1, k]; dx -= Lx * round(dx / Lx)
                dy = yt - pos_frames[i, 2, k]; dy -= Ly * round(dy / Ly)
                dz = zt - pos_frames[i, 3, k]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < 0.36
                    ov = true; break
                elseif r2 < rc2
                    ir2 = 1.0 / r2; s6 = ir2 * ir2 * ir2
                    dU += 4.0 * (s6 * s6 - s6) - ush_lj
                end
            end
            ov && continue
            acc += exp(-dU / Tstar)
        end
        push!(bvals, frac * (acc / ntrials))
    end
    bs = block_stats(bvals; nblocks=8)
    rho_tot = N / (Lx * Ly * H)
    bmean = max(1e-30, bs.mean)
    mu_mean = Tstar * log(rho_tot / bmean)
    mu_sem = Tstar * (bs.sem / bmean)
    return (; mean=mu_mean, sem=mu_sem)
end

# ==============================================================================
# 3. Simulation Drivers (Bulk Reference, Smooth 9–3 Slit, Atomistic FCC Slit)
# ==============================================================================

function run_bulk_reference(; rho_b::Float64, Tstar::Float64, dt::Float64,
                            eq_steps::Int, prod_steps::Int, sample_every::Int,
                            N_b::Int, fast::Bool)
    L_b = (N_b / rho_b)^(1.0 / 3.0)
    nc = ceil(Int, N_b^(1.0 / 3.0))
    pos_b = NTuple{3,Float64}[]
    for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1)
        length(pos_b) >= N_b && break
        push!(pos_b, ((ix + 0.5) * L_b / nc - 0.5 * L_b,
                      (iy + 0.5) * L_b / nc - 0.5 * L_b,
                      (iz + 0.5) * L_b / nc - 0.5 * L_b))
    end
    sys_b = ParticleSystem(pos_b; box=PeriodicBox((L_b, L_b, L_b)),
                           types=[:F], typeids=fill(Int32(1), N_b), masses=Dict(:F => 1.0))
    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    press = PressureObservable(name=:press)
    msd_obs = MSDObservable(allp; name=:msd)
    forces = Force[
        LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, pairs=:neighborlist,
                     neighborlist=CellList(buffer=0.4, capacity=160, rebuild_interval=15),
                     vdw_modifier=:potential_shift),
    ]
    sim = Simulation(sys_b; groups=Groups(allp), observables=[thermo, press, msd_obs],
                     precision=Float64, seed=7001,
                     integrator=Integrator(dt=dt, scheme=BAOAB(track_thermo=false), forces=forces,
                                           methods=[Langevin(allp; gamma=1.0, kT=Tstar)]))
    minimize!(sim; method=FIRE(dt_initial=0.005, dt_max=0.05),
              force_tolerance=fast ? 2.0 : 0.5, max_displacement=0.05, max_iterations=500, mobile=allp)
    run!(sim, Stage(:equil, steps=eq_steps; progress=false))
    zero_fluid_com_xy!(state(sim), N_b)

    mem = InMemoryWriter(every=sample_every, fields=[:positions, :unwrapped_positions],
                         observables=[thermo => [:temperature], press => [:pressure]])
    sim.integrator = Integrator(dt=dt, scheme=VelocityVerlet(), forces=forces,
                                methods=[ConstantVolume(allp; thermostat=CSVR(kT=Tstar, tau=0.5))])
    push!(sim.writers, mem)
    prepare!(sim)
    run!(sim, Stage(:prod, steps=prod_steps; reset_step=0, reset_observables=true, progress=false))

    d = recorded_data(mem)
    nb = fast ? 4 : 8
    P_st = block_stats(d.press.pressure; nblocks=nb)
    T_st = block_stats(d.thermo.temperature; nblocks=nb)
    msd_res = analyze_anisotropic_msd(d.unwrapped_positions, sample_every * dt;
                                      nblocks=nb, sub_com_xy=true)
    # Widom chemical potential in bulk (higher trial count reduces statistical error on mu_bulk)
    rc = 2.5; rc2 = rc * rc; s6c = (1.0 / rc)^6; ush_lj = 4.0 * (s6c * s6c - s6c)
    rng_b = MersenneTwister(7777)
    nf = length(d.step); step_f = max(1, nf ÷ (fast ? 25 : 100))
    nt = fast ? 600 : 2500
    bvals = Float64[]
    @inbounds for k in 1:step_f:nf
        P = @view d.positions[:, :, k]
        acc = 0.0
        for _ in 1:nt
            xt = (rand(rng_b) - 0.5) * L_b
            yt = (rand(rng_b) - 0.5) * L_b
            zt = (rand(rng_b) - 0.5) * L_b
            dU = 0.0; ov = false
            for i in 1:N_b
                dx = xt - P[i, 1]; dx -= L_b * round(dx / L_b)
                dy = yt - P[i, 2]; dy -= L_b * round(dy / L_b)
                dz = zt - P[i, 3]; dz -= L_b * round(dz / L_b)
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < 0.36
                    ov = true; break
                elseif r2 < rc2
                    ir2 = 1.0 / r2; s6 = ir2 * ir2 * ir2
                    dU += 4.0 * (s6 * s6 - s6) - ush_lj
                end
            end
            ov && continue
            acc += exp(-dU / Tstar)
        end
        push!(bvals, acc / nt)
    end
    bs = block_stats(bvals; nblocks=nb)
    mu_mean = Tstar * log(rho_b / max(1e-30, bs.mean))
    mu_sem = Tstar * (bs.sem / max(1e-30, bs.mean))

    @printf("  [BULK] rho*=%.2f N=%d | T*=%.4f±%.4f | P_bulk=%.4f±%.4f | mu_bulk=%.3f±%.3f | D_bulk=%.4f±%.4f\n",
            rho_b, N_b, T_st.mean, T_st.sem, P_st.mean, P_st.sem,
            mu_mean, mu_sem, msd_res.D_mean, msd_res.D_sem)
    return (; P_mean=P_st.mean, P_sem=P_st.sem, mu_mean, mu_sem,
            D_mean=msd_res.D_mean, D_sem=msd_res.D_sem, T_mean=T_st.mean, T_sem=T_st.sem,
            msd=msd_res)
end

function run_smooth_slit(; H::Float64, gamma_area::Float64, Tstar::Float64,
                         eps_w::Float64, sig_w::Float64, zc::Float64,
                         Lx::Float64, Ly::Float64, dt::Float64,
                         eq_steps::Int, prod_steps::Int, sample_every::Int,
                         fast::Bool, check_graph_capture::Bool=false)
    area = Lx * Ly
    H_eff = H - 1.0
    N = round(Int, gamma_area * area)
    rho_eff = N / (area * H_eff)
    Lz = H + 8.0

    pos = place_slit_fluid(N, Lx, Ly, H; margin=0.82 * sig_w, seed=1000 + round(Int, 100 * H))
    sys = ParticleSystem(pos; box=PeriodicBox((Lx, Ly, Lz)),
                         types=[:F], typeids=fill(Int32(1), N), masses=Dict(:F => 1.0))
    fluid = Group(:fluid, AllSelection())
    wall = Steele93SlitWall(Float64; H=H, eps_w=eps_w, sig_w=sig_w, zc=zc)
    forces = Force[
        LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, pairs=:neighborlist,
                     neighborlist=CellList(buffer=0.4, capacity=192, rebuild_interval=15),
                     vdw_modifier=:potential_shift),
        ExternalPotentialForce(wall),
    ]
    thermo = ThermodynamicObservable(fluid; name=:thermo)
    press = PressureObservable(name=:press)
    msd_obs = MSDObservable(fluid; name=:msd)

    sim = Simulation(sys; groups=Groups(fluid), observables=[thermo, press, msd_obs],
                     precision=Float64, seed=2000 + round(Int, 100 * H),
                     integrator=Integrator(dt=dt, scheme=BAOAB(track_thermo=false), forces=forces,
                                           methods=[Langevin(fluid; gamma=1.0, kT=Tstar)]))

    # Stage 0: FIRE energy minimization on the mobile fluid group
    res_min = minimize!(sim; method=FIRE(dt_initial=0.005, dt_max=0.05),
                        force_tolerance=fast ? 2.0 : 0.5, max_displacement=0.05, max_iterations=1000,
                        mobile=fluid)

    # Stage 1: BAOAB canonical thermalization & structural layering relaxation
    run!(sim, Stage(:equil, steps=eq_steps; progress=false))
    zero_fluid_com_xy!(state(sim), N)

    # Stage 2: CSVR canonical production (preserves unperturbed lateral diffusion)
    mem = InMemoryWriter(every=sample_every, fields=[:positions, :unwrapped_positions],
                         observables=[thermo => [:temperature], press => [:pressure_tensor]])
    sim.integrator = Integrator(dt=dt, scheme=VelocityVerlet(), forces=forces,
                                methods=[ConstantVolume(fluid; thermostat=CSVR(kT=Tstar, tau=0.5))])
    push!(sim.writers, mem)
    prepare!(sim)

    # Verify zero host callbacks per step inside DeviceEngine's CUDA graph
    # (warm up both the single-step graph and the 20-step batch graph first)
    ext_calls_per_100 = -1
    if check_graph_capture
        st = state(sim); spec = sim.lowlevel_integrator
        SC.step!(st, spec, dt; compute_energy=false)
        SC.step_many!(st, spec, dt, 20; compute_energy=false)
        c0 = wall.calls[]
        SC.step_many!(st, spec, dt, 100; compute_energy=false)
        ext_calls_per_100 = wall.calls[] - c0
    end

    run!(sim, Stage(:prod, steps=prod_steps; reset_step=0, reset_observables=true, progress=false))
    data = recorded_data(mem)
    nf = length(data.step)
    nb = fast ? 4 : 8

    pzz_wall = [wall_normal_pressure(@view(data.positions[:, 3, k]), wall, area) for k in 1:nf]
    pzz_vir = [(Lz / H) * data.press.pressure_tensor[k].Pzz for k in 1:nf]
    T_series = Float64.(data.thermo.temperature)

    T_st = block_stats(T_series; nblocks=nb)
    Pw_st = block_stats(pzz_wall; nblocks=nb)
    Pv_st = block_stats(pzz_vir; nblocks=nb)
    prof = analyze_density_profile(data.positions, N, H, area, rho_eff; nblocks=nb)
    msd_res = analyze_anisotropic_msd(data.unwrapped_positions, sample_every * dt;
                                      nblocks=nb, sub_com_xy=true)
    mu_st = widom_mu_slit(data.positions, Lx, Ly, H, wall, Tstar, 2.5;
                          ntrials=fast ? 500 : 2000,
                          nframes_sample=fast ? 20 : 80,
                          seed=9000 + round(Int, 100 * H))

    @printf("  [SMOOTH H=%4.2f] N=%3d rho_eff=%.3f | T=%.3f | Pzz_w=%7.3f±%.3f Pzz_v=%7.3f±%.3f | mu=%6.3f±%.3f | npk=%d dz=%.3f rmax/r=%.2f | Dpar=%.4f±%.4f msdz=%.3f (2var=%.3f, sat=%.2f) | FIRE=%s(%d)\n",
            H, N, rho_eff, T_st.mean, Pw_st.mean, Pw_st.sem, Pv_st.mean, Pv_st.sem,
            mu_st.mean, mu_st.sem, prof.n_layers, prof.layer_spacing, prof.rho_max_ratio,
            msd_res.D_mean, msd_res.D_sem, msd_res.msd_z_plateau, prof.static_2var,
            msd_res.msd_z_plateau / max(prof.static_2var, 1e-12),
            string(res_min.reason), res_min.iterations)

    return (; kind="smooth", H, H_eff, Lx, Ly, Lz, N_fluid=N, N_wall=0, rho_eff,
            T_st, Pw_st, Pv_st, mu_st, prof, msd_res,
            fire_converged=res_min.converged, fire_iters=res_min.iterations,
            wall_max_disp=0.0, ext_calls_per_100,
            steps=data.step, times=data.step .* dt, T_series, pzz_wall, pzz_vir)
end

function run_atomistic_slit(; H::Float64, gamma_area::Float64, Tstar::Float64,
                            eps_wf::Float64, dt::Float64,
                            eq_steps::Int, prod_steps::Int, sample_every::Int,
                            nx_w::Int, ny_w::Int, fast::Bool)
    rho_s = 1.0
    wall_pts, n_bot, Lx, Ly, a, d_layer, wthick = build_fcc100_slit_walls(nx_w, ny_w, H; rho_s=rho_s, nlayers=3)
    n_wall = length(wall_pts)
    area = Lx * Ly
    H_eff = H - 1.0
    N_fl = round(Int, gamma_area * area)
    rho_eff = N_fl / (area * H_eff)
    Lz = H + 2.0 * wthick + 8.0

    fl_pts = place_slit_fluid(N_fl, Lx, Ly, H; margin=0.92, seed=5555)
    all_pts = vcat(fl_pts, wall_pts)
    typeids = vcat(fill(Int32(1), N_fl), fill(Int32(2), n_wall))

    sys = ParticleSystem(all_pts; box=PeriodicBox((Lx, Ly, Lz)),
                         types=[:F, :W], typeids=typeids,
                         masses=Dict(:F => 1.0, :W => 1.0))
    fluid_g = Group(:fluid, TypeSelection(:F))
    wall_g = Group(:wall, TypeSelection(:W))

    # Zero wall–wall LJ interaction (epsilon_WW = 0): skips frozen wall-wall pair work
    # and ensures `forces[wall]` equals the direct fluid-on-wall mechanical force.
    pt = PairTable(
        sigma=[1.0 1.0; 1.0 1.0],
        epsilon=[1.0 eps_wf; eps_wf 0.0],
        cutoff=[2.5 2.5; 2.5 0.0],
        type_names=[:F, :W],
    )
    forces = Force[
        LennardJones(pair_table=pt, pairs=:neighborlist,
                     neighborlist=CellList(buffer=0.4, capacity=224, rebuild_interval=15),
                     vdw_modifier=:potential_shift),
    ]
    thermo_fl = ThermodynamicObservable(fluid_g; name=:thermo_fl)
    msd_fl = MSDObservable(fluid_g; name=:msd_fl)

    sim = Simulation(sys; groups=Groups(fluid_g, wall_g), observables=[thermo_fl, msd_fl],
                     precision=Float64, seed=5555,
                     integrator=Integrator(
                         dt=dt, scheme=BAOAB(track_thermo=false), forces=forces,
                         methods=[Langevin(fluid_g; gamma=1.0, kT=Tstar),
                                  Langevin(wall_g; gamma=1.0, kT=0.0)],
                         constraints=[FreezeGroup(wall_g; mode=:hold)],
                     ))
    prepare!(sim)
    r_wall0 = hcat(Array(state(sim).rx)[(N_fl + 1):end],
                   Array(state(sim).ry)[(N_fl + 1):end],
                   Array(state(sim).rz)[(N_fl + 1):end])

    # Stage 0: FIRE minimization on mobile fluid group only (wall remains pinned)
    res_min = minimize!(sim; method=FIRE(dt_initial=0.005, dt_max=0.05),
                        force_tolerance=fast ? 2.0 : 0.5, max_displacement=0.05, max_iterations=1000,
                        mobile=fluid_g)

    # Stage 1: BAOAB thermalization with frozen FCC walls
    run!(sim, Stage(:equil, steps=eq_steps; progress=false))

    # Stage 2: CSVR canonical production on mobile fluid group only
    mem = InMemoryWriter(every=sample_every, fields=[:positions, :unwrapped_positions, :forces],
                         observables=[thermo_fl => [:temperature]])
    sim.integrator = Integrator(
        dt=dt, scheme=VelocityVerlet(), forces=forces,
        methods=[ConstantVolume(fluid_g; thermostat=CSVR(kT=Tstar, tau=0.5))],
        constraints=[FreezeGroup(wall_g; mode=:hold)],
    )
    push!(sim.writers, mem)
    prepare!(sim)
    run!(sim, Stage(:prod, steps=prod_steps; reset_step=0, reset_observables=true, progress=false))

    data = recorded_data(mem)
    nf = length(data.step)
    nb = fast ? 4 : 8

    # Verify immobility of frozen wall atoms across minimization + dynamics
    r_wall_end = data.positions[(N_fl + 1):end, :, end]
    wall_max_disp = maximum(abs.(r_wall_end .- r_wall0))

    # Direct mechanical normal pressure from fluid-on-wall z-forces
    pzz_wall = Float64[]
    sizehint!(pzz_wall, nf)
    for k in 1:nf
        Fz = @view data.forces[:, 3, k]
        f_bot = sum(@view Fz[(N_fl + 1):(N_fl + n_bot)])
        f_top = sum(@view Fz[(N_fl + n_bot + 1):end])
        push!(pzz_wall, (f_top - f_bot) / (2.0 * area))
    end
    T_series = Float64.(data.thermo_fl.temperature)
    T_st = block_stats(T_series; nblocks=nb)
    Pw_st = block_stats(pzz_wall; nblocks=nb)

    pos_fl = data.positions[1:N_fl, :, :]
    U_fl = data.unwrapped_positions[1:N_fl, :, :]
    prof = analyze_density_profile(pos_fl, N_fl, H, area, rho_eff; nblocks=nb)
    # No COM subtraction needed for atomistic walls (wall corrugation breaks lateral translation invariance)
    msd_res = analyze_anisotropic_msd(U_fl, sample_every * dt; nblocks=nb, sub_com_xy=false)

    @printf("  [ATOMISTIC FCC H=%4.2f] N_fl=%d N_w=%d Lx=%.2f eps_wf=%.3f | T=%.3f | Pzz_w=%7.3f±%.3f | wall_disp=%.1e | npk=%d dz=%.3f rmax/r=%.2f | Dpar=%.4f±%.4f msdz=%.3f | FIRE=%s(%d)\n",
            H, N_fl, n_wall, Lx, eps_wf, T_st.mean, Pw_st.mean, Pw_st.sem, wall_max_disp,
            prof.n_layers, prof.layer_spacing, prof.rho_max_ratio,
            msd_res.D_mean, msd_res.D_sem, msd_res.msd_z_plateau,
            string(res_min.reason), res_min.iterations)

    return (; kind="atomistic", H, H_eff, Lx, Ly, Lz, N_fluid=N_fl, N_wall=n_wall, rho_eff,
            T_st, Pw_st, Pv_st=(; mean=NaN, sem=NaN), mu_st=(; mean=NaN, sem=NaN),
            prof, msd_res,
            fire_converged=res_min.converged, fire_iters=res_min.iterations,
            wall_max_disp, ext_calls_per_100=-1,
            steps=data.step, times=data.step .* dt, T_series, pzz_wall,
            pzz_vir=fill(NaN, nf))
end

# ==============================================================================
# 4. Main Driver
# ==============================================================================

function main()
    t0 = time()
    fast = tutorial_fast()
    out_dir = tutorial_out_dir(@__DIR__)

    Tstar = 1.0
    rho_bulk = 0.72
    eps_w = 3.5
    sig_w = 1.0
    zc = 3.5
    dt = 0.004

    # Pre-tabulated approximate constant-chemical-potential areal loadings Gamma(H) = N / A
    # targeting the bulk LJ reservoir (rho_b* = 0.72, T* = 1.0, mu_bulk = -2.187 ± 0.121 in
    # reference production runs). Because these loadings are fixed rather than determined by
    # closed-loop GCMC or iterative Widom mu-matching, each slit's Widom mu(H) is measured
    # and compared explicitly against mu_bulk below (and in analyze.jl). For strict
    # grand-canonical calibration in fresh studies, iteratively adjust N(H) until
    # |mu(H) - mu_bulk| lies within combined Widom SEM (e.g., H = 8.0 at Gamma = 5.18 is
    # slightly underloaded relative to P_bulk = 0.693).
    smooth_spec = if fast
        [
            (3.00, 1.66),
            (3.50, 1.97),
            (4.00, 2.23),
            (4.50, 2.75),
            (5.00, 3.04),
            (6.00, 3.76),
            (8.00, 5.18),
        ]
    else
        [
            (2.65, 1.50),
            (3.00, 1.66),
            (3.25, 1.82),
            (3.50, 1.97),
            (3.75, 2.11),
            (4.00, 2.23),
            (4.25, 2.49),
            (4.50, 2.75),
            (5.00, 3.04),
            (5.40, 3.43),
            (6.00, 3.76),
            (8.00, 5.18),
        ]
    end

    Lx_smooth = fast ? 8.5 : 12.0
    Ly_smooth = Lx_smooth
    eq_steps = fast ? 1_200 : 10_000
    prod_steps = fast ? 2_400 : 40_000
    sample_every = fast ? 60 : 80
    N_bulk = fast ? 256 : 512
    nx_fcc = fast ? 6 : 8

    println("==============================================================================")
    println("Tutorial T09: Confined Fluids in Slit Nanopores (mode=", fast ? "FAST" : "PRODUCTION", ")")
    println("  T* = $Tstar, rho_b* = $rho_bulk, Steele 9-3 eps_w = $eps_w, sig_w = $sig_w, zc = $zc")
    println("  Lx = Ly = $Lx_smooth, eq_steps = $eq_steps, prod_steps = $prod_steps, out = $out_dir")
    println("==============================================================================")

    # 1. Bulk LJ reference
    bulk = run_bulk_reference(; rho_b=rho_bulk, Tstar=Tstar, dt=dt,
                              eq_steps=eq_steps, prod_steps=prod_steps,
                              sample_every=sample_every, N_b=N_bulk, fast=fast)

    # 2. Smooth 9–3 Steele slit-width sweep
    results = Any[]
    for (idx, (H, gam)) in enumerate(smooth_spec)
        r = run_smooth_slit(; H=H, gamma_area=gam, Tstar=Tstar,
                            eps_w=eps_w, sig_w=sig_w, zc=zc,
                            Lx=Lx_smooth, Ly=Ly_smooth, dt=dt,
                            eq_steps=eq_steps, prod_steps=prod_steps,
                            sample_every=sample_every, fast=fast,
                            check_graph_capture=(idx == 1))
        dmu = r.mu_st.mean - bulk.mu_mean
        dmu_sem = hypot(r.mu_st.sem, bulk.mu_sem)
        z_mu = dmu_sem > 0 ? dmu / dmu_sem : 0.0
        @printf("    -> Widom calibration check (H=%4.2f): mu(H) - mu_bulk = %+.3f ± %.3f (%+.2f sigma)\n",
                H, dmu, dmu_sem, z_mu)
        push!(results, r)
    end

    # 3. Explicit atomistic frozen FCC(100) wall comparison at H = 5.0
    # Note: the continuum 9–3 integral of a semi-infinite wall with rho_s = 1.0, sigma = 1.0
    # gives eps_w^(9-3) = (2*pi/3) * rho_s * sigma^3 * eps_wf. At default eps_wf = 1.2,
    # eps_w^(9-3) ≈ 2.513 (vs. smooth eps_w = 3.5; the 3-layer discrete FCC PMF minimum is
    # -3.72 vs. shifted smooth -3.61, while P_zz, L_x, and cutoff r_c also differ).
    # Set T09_MATCH_CONT_EPSW=1 to instead match the continuum 9–3 integral (eps_wf ≈ 1.671).
    match_cont_epsw = lowercase(strip(get(ENV, "T09_MATCH_CONT_EPSW", "0"))) in ("1", "true", "yes")
    atom_eps_wf = match_cont_epsw ? (eps_w / (2.0 * pi / 3.0)) : 1.2
    r_atom = run_atomistic_slit(; H=5.0, gamma_area=3.04, Tstar=Tstar,
                                eps_wf=atom_eps_wf, dt=dt,
                                eq_steps=eq_steps, prod_steps=prod_steps,
                                sample_every=sample_every,
                                nx_w=nx_fcc, ny_w=nx_fcc, fast=fast)
    push!(results, r_atom)

    # 4. Write structured CSV outputs
    summary_header = [
        "kind", "H", "H_eff", "Lx", "Ly", "Lz", "N_fluid", "N_wall", "rho_eff",
        "T_mean", "T_sem", "Pzz_wall_mean", "Pzz_wall_sem", "Pzz_vir_mean", "Pzz_vir_sem",
        "mu_mean", "mu_sem", "D_par_mean", "D_par_sem",
        "msd_z_plateau", "msd_z_bound", "msd_z_static_2var",
        "rho_max_ratio", "n_layers", "layer_spacing",
        "fire_converged", "fire_iters", "wall_max_disp", "ext_calls_per_100",
    ]
    summary_rows = [
        [
            r.kind, @sprintf("%.4f", r.H), @sprintf("%.4f", r.H_eff),
            @sprintf("%.4f", r.Lx), @sprintf("%.4f", r.Ly), @sprintf("%.4f", r.Lz),
            string(r.N_fluid), string(r.N_wall), @sprintf("%.6f", r.rho_eff),
            @sprintf("%.6f", r.T_st.mean), @sprintf("%.6f", r.T_st.sem),
            @sprintf("%.6f", r.Pw_st.mean), @sprintf("%.6f", r.Pw_st.sem),
            @sprintf("%.6f", r.Pv_st.mean), @sprintf("%.6f", r.Pv_st.sem),
            @sprintf("%.6f", r.mu_st.mean), @sprintf("%.6f", r.mu_st.sem),
            @sprintf("%.6f", r.msd_res.D_mean), @sprintf("%.6f", r.msd_res.D_sem),
            @sprintf("%.6f", r.msd_res.msd_z_plateau), @sprintf("%.6f", (r.H - 1.0)^2 / 6.0),
            @sprintf("%.6f", r.prof.static_2var),
            @sprintf("%.6f", r.prof.rho_max_ratio), string(r.prof.n_layers),
            @sprintf("%.6f", r.prof.layer_spacing),
            r.fire_converged ? "1" : "0", string(r.fire_iters),
            @sprintf("%.6e", r.wall_max_disp), string(r.ext_calls_per_100),
        ]
        for r in results
    ]
    write_csv(joinpath(out_dir, "summary_sweep.csv"), summary_header, summary_rows)

    dens_rows = Vector{Vector{String}}()
    for r in results
        for i in eachindex(r.prof.z_grid)
            push!(dens_rows, [
                r.kind, @sprintf("%.4f", r.H),
                @sprintf("%.6f", r.prof.z_grid[i]),
                @sprintf("%.6f", r.prof.z_grid[i] / (0.5 * r.H)),
                @sprintf("%.6f", r.prof.rho_mean[i]),
                @sprintf("%.6f", r.prof.rho_sem[i]),
            ])
        end
    end
    write_csv(joinpath(out_dir, "density_profiles.csv"),
              ["kind", "H", "z", "z_norm", "rho_z", "rho_z_sem"], dens_rows)

    msd_rows = Vector{Vector{String}}()
    for i in eachindex(bulk.msd.lags_t)
        push!(msd_rows, [
            "bulk", "Inf",
            @sprintf("%.6f", bulk.msd.lags_t[i]),
            @sprintf("%.6f", bulk.msd.msd_xy_mean[i]),
            @sprintf("%.6f", bulk.msd.msd_xy_sem[i]),
            @sprintf("%.6f", bulk.msd.msd_z_mean[i]),
            @sprintf("%.6f", bulk.msd.msd_z_sem[i]),
        ])
    end
    for r in results
        if r.kind == "atomistic" || r.H in (2.65, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0)
            for i in eachindex(r.msd_res.lags_t)
                push!(msd_rows, [
                    r.kind, @sprintf("%.4f", r.H),
                    @sprintf("%.6f", r.msd_res.lags_t[i]),
                    @sprintf("%.6f", r.msd_res.msd_xy_mean[i]),
                    @sprintf("%.6f", r.msd_res.msd_xy_sem[i]),
                    @sprintf("%.6f", r.msd_res.msd_z_mean[i]),
                    @sprintf("%.6f", r.msd_res.msd_z_sem[i]),
                ])
            end
        end
    end
    write_csv(joinpath(out_dir, "msd_curves.csv"),
              ["kind", "H", "lag_t", "msd_xy", "msd_xy_sem", "msd_z", "msd_z_sem"], msd_rows)

    ts_rows = Vector{Vector{String}}()
    for r in results
        for k in eachindex(r.steps)
            push!(ts_rows, [
                r.kind, @sprintf("%.4f", r.H), string(r.steps[k]),
                @sprintf("%.6f", r.times[k]), @sprintf("%.6f", r.T_series[k]),
                @sprintf("%.6f", r.pzz_wall[k]), @sprintf("%.6f", r.pzz_vir[k]),
            ])
        end
    end
    write_csv(joinpath(out_dir, "pressure_timeseries.csv"),
              ["kind", "H", "step", "time", "T", "Pzz_wall", "Pzz_vir"], ts_rows)

    elapsed = time() - t0
    meta_rows = [
        ["fast_mode", fast ? "1" : "0"],
        ["T_star", @sprintf("%.6f", Tstar)],
        ["rho_bulk", @sprintf("%.6f", rho_bulk)],
        ["eps_w", @sprintf("%.6f", eps_w)],
        ["atom_eps_wf", @sprintf("%.6f", atom_eps_wf)],
        ["sig_w", @sprintf("%.6f", sig_w)],
        ["zc", @sprintf("%.6f", zc)],
        ["dt", @sprintf("%.6f", dt)],
        ["eq_steps", string(eq_steps)],
        ["prod_steps", string(prod_steps)],
        ["sample_every", string(sample_every)],
        ["bulk_T_mean", @sprintf("%.6f", bulk.T_mean)],
        ["bulk_T_sem", @sprintf("%.6f", bulk.T_sem)],
        ["bulk_P_mean", @sprintf("%.6f", bulk.P_mean)],
        ["bulk_P_sem", @sprintf("%.6f", bulk.P_sem)],
        ["bulk_mu_mean", @sprintf("%.6f", bulk.mu_mean)],
        ["bulk_mu_sem", @sprintf("%.6f", bulk.mu_sem)],
        ["bulk_D_mean", @sprintf("%.6f", bulk.D_mean)],
        ["bulk_D_sem", @sprintf("%.6f", bulk.D_sem)],
        ["wall_time_s", @sprintf("%.3f", elapsed)],
    ]
    write_csv(joinpath(out_dir, "metadata.csv"), ["key", "value"], meta_rows)

    @printf("\nTutorial T09 run complete in %.2f s. Outputs written to %s\n", elapsed, out_dir)
end

main()
