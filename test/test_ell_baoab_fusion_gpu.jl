module ELLBaoabFusionGPUChecks
using Test, CUDA, ParticleDynamics, Random, Statistics
const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists
const ES = ParticleDynamics.Electrostatics
const F  = ParticleDynamics.Filters

const KB_KJ = 0.00831446261815324

function _ordered(st, x)
    h = Array(x)
    st.tag === nothing && return h
    p = sortperm(Array(st.tag))
    return h[p]
end

function _relclose(a, b, tol)
    return maximum(abs.(a .- b)) <= tol * max(maximum(abs.(b)), 1.0)
end

function _copy_list!(dst_run, src_run)
    for (b, a) in zip((dst_run.f..., dst_run.neighbors.list.rref_x, dst_run.neighbors.list.rref_y,
                       dst_run.neighbors.list.rref_z, dst_run.neighbors.list.neighbors_flat,
                       dst_run.neighbors.list.counts, dst_run.neighbors.state),
                      (src_run.f..., src_run.neighbors.list.rref_x, src_run.neighbors.list.rref_y,
                       src_run.neighbors.list.rref_z, src_run.neighbors.list.neighbors_flat,
                       src_run.neighbors.list.counts, src_run.neighbors.state))
        copyto!(b, a)
    end
    return nothing
end

function _snapshot_ell(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq))
    tag = st.tag === nothing ? nothing : Array(st.tag)
    nb_state = Array(run.neighbors.state)
    nb_list = Dict{Symbol,Any}(f => Array(getfield(run.neighbors.list, f))
                               for f in fieldnames(typeof(run.neighbors.list))
                               if getfield(run.neighbors.list, f) isa CuArray)
    ord_state = run.ordering === nothing ? nothing : Array(run.ordering.state)
    return (arrs=arrs, tag=tag, step=st.step, launched=e.launched, dstep0=e.device_step0,
            sort_due=e.sort_due, nb_state=nb_state, nb_list=nb_list, ord_state=ord_state)
end

function _restore_ell!(st, snap)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    for (f, v) in snap.arrs; copyto!(getfield(st, f), v); end
    snap.tag === nothing || copyto!(st.tag, snap.tag)
    st.step = snap.step; st.force_valid = true; st.energy_valid = false
    e.launched = snap.launched; e.device_step0 = snap.dstep0; e.sort_due = snap.sort_due
    empty!(e.flags); e.moved = false
    copyto!(run.neighbors.state, snap.nb_state)
    for (f, v) in snap.nb_list; copyto!(getfield(run.neighbors.list, f), v); end
    snap.ord_state === nothing || copyto!(run.ordering.state, snap.ord_state)
    CUDA.synchronize()
end

function _build_lj3d(::Type{T}; nx::Int=8, a::Float64=1.22, dt::Float64=0.002,
                     reorder::Bool=true, reorder_interval::Int=20, seed::Int=2026) where {T}
    rng = MersenneTwister(seed)
    N = nx^3
    L = nx * a
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    idx = 0
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        idx += 1
        rx[idx] = T((ix + 0.5) * a - 0.5 * L + 0.02 * a * sin(idx * 0.7))
        ry[idx] = T((iy + 0.5) * a - 0.5 * L + 0.02 * a * cos(idx * 0.9))
        rz[idx] = T((iz + 0.5) * a - 0.5 * L + 0.02 * a * sin(idx * 1.3))
    end
    vx = T.(randn(rng, N) .* 0.6)
    vy = T.(randn(rng, N) .* 0.6)
    vz = T.(randn(rng, N) .* 0.6)
    st = SC.build_simulation(;
        N=N, box=(T(L), T(L), T(L)), nonbonded=:lj,
        cutoff=T(2.5), skin=T(0.35), cap=Int32(160),
        epsilon=T(1.0), sigma=T(1.0), mass=T(1.0), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=reorder, reorder_interval=reorder_interval,
        nonbonded_backend=:ell, temperature=T(0),
    )
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
    return st
end

function _build_argon_liquid(N_side::Int=16; seed::Int=4242)
    T = Float32
    sig = 0.3405
    eps = 0.9960726216547582
    mass = 39.948
    rc = 0.85125 # 2.5 * sig
    dt = 0.0053908735
    rho_star = 0.80
    rho = rho_star / sig^3
    N = N_side^3
    L = (N / rho)^(1 / 3)
    a = L / N_side
    rng = MersenneTwister(seed)
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    k = 0
    for ix in 0:(N_side-1), iy in 0:(N_side-1), iz in 0:(N_side-1)
        k += 1
        rx[k] = T((ix + 0.5) * a - 0.5 * L + 0.01 * a * (rand(rng) - 0.5))
        ry[k] = T((iy + 0.5) * a - 0.5 * L + 0.01 * a * (rand(rng) - 0.5))
        rz[k] = T((iz + 0.5) * a - 0.5 * L + 0.01 * a * (rand(rng) - 0.5))
    end
    T_target = 101.83
    vstd = sqrt(KB_KJ * T_target / mass)
    vx = T.(randn(rng, N) .* vstd)
    vy = T.(randn(rng, N) .* vstd)
    vz = T.(randn(rng, N) .* vstd)
    vx .-= mean(vx); vy .-= mean(vy); vz .-= mean(vz)
    cap = Int32(ceil(1.5 * 4pi / 3 * (rc + 0.55 * sig)^3 * rho + 64))
    st = SC.build_simulation(;
        N=N, box=(T(L), T(L), T(L)), nonbonded=:lj,
        cutoff=T(rc), skin=T(0.55 * sig), cap=cap,
        epsilon=T(eps), sigma=T(sig), mass=T(mass), dt=T(dt),
        precision=:f32, spatial_reorder=true, reorder_interval=500,
        neigh_interval=20, vdw_modifier=:none, temperature=T(0),
    )
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
    return st, dt, mass, T_target
end

# Independent pure-CPU Float64 LJ force + T=0 BAOAB reference (no external archive needed).
function _cpu_lj_forces(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                        L::Float64, rc::Float64)
    N = length(rx)
    fx = zeros(Float64, N); fy = zeros(Float64, N); fz = zeros(Float64, N)
    rc2 = rc * rc
    @inbounds for i in 1:N-1
        xi, yi, zi = rx[i], ry[i], rz[i]
        for j in (i+1):N
            dx = xi - rx[j]; dx -= L * round(dx / L)
            dy = yi - ry[j]; dy -= L * round(dy / L)
            dz = zi - rz[j]; dz -= L * round(dz / L)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rc2
                inv2 = 1.0 / r2
                inv6 = inv2 * inv2 * inv2
                fac = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)
                fx[i] += fac * dx; fy[i] += fac * dy; fz[i] += fac * dz
                fx[j] -= fac * dx; fy[j] -= fac * dy; fz[j] -= fac * dz
            end
        end
    end
    return fx, fy, fz
end

function _cpu_baoab_t0(rx0, ry0, rz0, vx0, vy0, vz0, L::Float64, rc::Float64,
                       dt::Float64, mass::Float64, gamma::Float64, nsteps::Int)
    rx = copy(rx0); ry = copy(ry0); rz = copy(rz0)
    vx = copy(vx0); vy = copy(vy0); vz = copy(vz0)
    N = length(rx)
    dU = zeros(Float64, N); dq = zeros(Float64, N); Ekin = zeros(Float64, N)
    fx, fy, fz = _cpu_lj_forces(rx, ry, rz, L, rc)
    h = dt / (2.0 * mass)
    c = exp(-gamma * dt / mass)
    for _ in 1:nsteps
        @inbounds for i in 1:N
            v1x = vx[i] + h * fx[i]; v1y = vy[i] + h * fy[i]; v1z = vz[i] + h * fz[i]
            dU[i] += v1x * fx[i] + v1y * fy[i] + v1z * fz[i]
            v2x = c * v1x; v2y = c * v1y; v2z = c * v1z
            vbx = 0.5 * (v1x + v2x); vby = 0.5 * (v1y + v2y); vbz = 0.5 * (v1z + v2z)
            dq[i] += -gamma * (vbx * vbx + vby * vby + vbz * vbz)
            vx[i] = v2x; vy[i] = v2y; vz[i] = v2z
            x = rx[i] + dt * vbx; x -= (x >= 0.5 * L) * L; x += (x < -0.5 * L) * L; rx[i] = x
            y = ry[i] + dt * vby; y -= (y >= 0.5 * L) * L; y += (y < -0.5 * L) * L; ry[i] = y
            z = rz[i] + dt * vbz; z -= (z >= 0.5 * L) * L; z += (z < -0.5 * L) * L; rz[i] = z
        end
        fx, fy, fz = _cpu_lj_forces(rx, ry, rz, L, rc)
        @inbounds for i in 1:N
            vx[i] += h * fx[i]; vy[i] += h * fy[i]; vz[i] += h * fz[i]
            dU[i] += vx[i] * fx[i] + vy[i] * fy[i] + vz[i] * fz[i]
            Ekin[i] = 0.5 * mass * (vx[i]^2 + vy[i]^2 + vz[i]^2)
        end
    end
    return (; rx, ry, rz, vx, vy, vz, fx, fy, fz, Ekin, dU, dq)
end

@testset "Stream 5: Fused :ell BAOAB & baoab_fast + Precomputed (c, rr) + K=20 Batching" begin

    @testset "Activation, precomputed scalar (c, rr), and baoab vs baoab_fast trajectory parity" begin
        for T in (Float32, Float64), reorder in (false, true)
            A = _build_lj3d(T; nx=8, reorder=reorder, reorder_interval=15)
            B = _build_lj3d(T; nx=8, reorder=reorder, reorder_interval=15)
            sa = SC.baoab(A; gamma=T(1.2), temperature=T(1.0), dt=A.dt)
            sb = SC.baoab_fast(B; gamma=T(1.2), temperature=T(1.0), dt=B.dt)
            @test sa.params.track_thermo == true
            @test sb.params.track_thermo == false

            Random.seed!(777)
            SC.step!(A, sa, A.dt; compute_energy=false)
            Random.seed!(777)
            SC.step!(B, sb, B.dt; compute_energy=false)

            @test A.engine.settings.fused == true
            @test B.engine.settings.fused == true
            @test A.engine.run.fusion !== nothing
            @test B.engine.run.fusion !== nothing
            @test A.engine.run.thermostat.uniform_cr == true
            @test B.engine.run.thermostat.uniform_cr == true
            @test A.engine.run.thermostat.track_thermo == true
            @test B.engine.run.thermostat.track_thermo == false

            # On identical neighbor lists (no rebuild between steps), baoab and baoab_fast are bitwise identical
            if !reorder
                DE.synchronize_state!(A); DE.synchronize_state!(B)
                for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Ekin)
                    copyto!(getfield(B, f), getfield(A, f))
                end
                _copy_list!(B.engine.run, A.engine.run)
                SC.step!(A, sa, A.dt; compute_energy=false)
                SC.step!(B, sb, B.dt; compute_energy=false)
                DE.synchronize_state!(A); DE.synchronize_state!(B)
                for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Ekin)
                    @test Array(getfield(A, f)) == Array(getfield(B, f))
                end
            end

            # Over 45+ batched steps (crossing rebuilds and sort boundaries): agree up to atomic row-order noise
            SC.step_many!(A, sa, A.dt, 45; compute_energy=false)
            SC.step_many!(B, sb, B.dt, 45; compute_energy=false)
            SC.step!(A, sa, A.dt; compute_energy=true)
            SC.step!(B, sb, B.dt; compute_energy=true)
            DE.synchronize_state!(A); DE.synchronize_state!(B)

            @test !isempty(A.engine.batches)
            @test !isempty(B.engine.batches)
            tol = T === Float32 ? 2e-5 : 1e-11
            for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Epot, :Ekin)
                @test _relclose(_ordered(A, getfield(A, f)), _ordered(B, getfield(B, f)), tol)
            end
            # baoab_fast leaves dU and dq strictly 0; baoab accumulates finite nonzero values
            @test all(iszero, Array(B.dU))
            @test all(iszero, Array(B.dq))
            @test all(isfinite, Array(A.dU)) && any(!iszero, Array(A.dU))
            @test all(isfinite, Array(A.dq)) && any(!iszero, Array(A.dq))

            # Ekin stays consistent with 0.5 * m * |v|^2 even after plain batched steps
            SC.step_many!(B, sb, B.dt, 20; compute_energy=false)
            DE.synchronize_state!(B)
            expected_ek = T(0.5) .* B.mass .* (Array(B.vx).^2 .+ Array(B.vy).^2 .+ Array(B.vz).^2)
            @test isapprox(Array(B.Ekin), expected_ek; rtol=(T === Float32 ? 1e-5 : 1e-13), atol=1e-12)
        end
    end

    @testset "Deterministic T=0 fused BAOAB vs independent CPU Float64 reference (including dU/dq/Ekin)" begin
        for T in (Float32, Float64)
            st = _build_lj3d(T; nx=8, a=1.16, dt=0.002, reorder=true, reorder_interval=5)
            rx0 = Float64.(Array(st.rx)); ry0 = Float64.(Array(st.ry)); rz0 = Float64.(Array(st.rz))
            vx0 = Float64.(Array(st.vx)); vy0 = Float64.(Array(st.vy)); vz0 = Float64.(Array(st.vz))
            L = Float64(st.box3[1])
            spec = SC.baoab(st; gamma=T(0.7), temperature=T(0), dt=st.dt)
            SC.step_many!(st, spec, st.dt, 10; compute_energy=false)
            DE.synchronize_state!(st)
            @test st.engine.settings.fused == true

            ref = _cpu_baoab_t0(rx0, ry0, rz0, vx0, vy0, vz0, L, 2.5, Float64(st.dt), 1.0, Float64(T(0.7)), 10)
            tol = T === Float32 ? 1e-3 : 1e-12
            for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Ekin, :dU, :dq)
                @test _relclose(Float64.(_ordered(st, getfield(st, f))), getfield(ref, f), tol)
            end
        end
    end

    @testset "Fused vs unfused BAOAB agreement (Float32 & Float64, track_thermo=true & false)" begin
        for T in (Float32, Float64), track in (true, false)
            nx = 8; N = nx^3; a = 1.25; L = nx * a
            st = _build_lj3d(T; nx=nx, a=a, reorder=false)
            spec = SC.baoab(st; gamma=T(0.8), temperature=T(1.1), dt=st.dt, track_thermo=track)
            th_fused = DE._thermostat(st, spec, st.dt)
            th_unfused = DE.LangevinData(th_fused.scheme, th_fused.f0, copy(th_fused.gamma), copy(th_fused.noise),
                CUDA.zeros(T, N), CUDA.zeros(T, N), CUDA.zeros(T, N),
                th_fused.tags, th_fused.seed, copy(th_fused.c64), copy(th_fused.rr64),
                copy(th_fused.cT), copy(th_fused.rrT), th_fused.wconsts, track)
            run_u = DE.Run((st.rx, st.ry, st.rz), (st.vx, st.vy, st.vz), (T(L), T(L), T(L));
                cutoff=T(2.5), skin=T(0.35), cap=160, dt=st.dt, mass=st.mass,
                sigma=T(1.0), epsilon=T(1.0), force_lanes=8, build_lanes=8,
                rebuild_policy=:displacement, fused=false, thermostat=th_unfused)
            run_f = DE.Run((st.rx, st.ry, st.rz), (st.vx, st.vy, st.vz), (T(L), T(L), T(L));
                cutoff=T(2.5), skin=T(0.35), cap=160, dt=st.dt, mass=st.mass,
                sigma=T(1.0), epsilon=T(1.0), force_lanes=8, build_lanes=8,
                rebuild_policy=:displacement, fused=true, thermostat=th_fused)

            gu_p, gu_s = DE.capture_graphs(run_u)
            gf_p, gf_s = DE.capture_graphs(run_f)
            for k in 1:40
                CUDA.launch(k % 10 == 0 ? gu_s : gu_p)
                CUDA.launch(k % 10 == 0 ? gf_s : gf_p)
            end
            CUDA.synchronize()

            tol = T === Float32 ? 2e-5 : 1e-12
            for (au, af) in zip((run_u.r..., run_u.v..., run_u.f..., th_unfused.Ekin),
                                (run_f.r..., run_f.v..., run_f.f..., th_fused.Ekin))
                @test _relclose(Array(au), Array(af), tol)
            end
            if track
                for (au, af) in zip((th_unfused.dU, th_unfused.dq), (th_fused.dU, th_fused.dq))
                    @test _relclose(Array(au), Array(af), tol)
                end
            else
                @test all(iszero, Array(th_unfused.dU)) && all(iszero, Array(th_unfused.dq))
                @test all(iszero, Array(th_fused.dU)) && all(iszero, Array(th_fused.dq))
            end
        end
    end

    @testset "K=20 batched step_many! vs 1-step step! parity (snapshot-restored & sort boundary)" begin
        for T in (Float32, Float64), fast in (false, true), reorder in (false, true)
            st = _build_lj3d(T; nx=8, reorder=reorder, reorder_interval=25)
            mk = fast ? SC.baoab_fast : SC.baoab
            spec = mk(st; gamma=T(1.0), temperature=T(1.0), dt=st.dt)

            Random.seed!(9001)
            SC.step!(st, spec, st.dt; compute_energy=false)
            snap0 = _snapshot_ell(st)

            for _ in 1:65
                SC.step!(st, spec, st.dt; compute_energy=false)
            end
            DE.synchronize_state!(st)
            res1 = Dict(f => _ordered(st, getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            s1 = st.step

            _restore_ell!(st, snap0)
            SC.step_many!(st, spec, st.dt, 65; compute_energy=false)
            DE.synchronize_state!(st)
            res2 = Dict(f => _ordered(st, getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            s2 = st.step

            @test s1 == s2 == 66
            @test !isempty(st.engine.batches)
            tol = T === Float32 ? 2e-5 : 1e-11
            for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Ekin, :dU, :dq)
                if !reorder && NL.device_neighbor_status(st.engine.run.neighbors).builds <= 1
                    @test res1[f] == res2[f]
                else
                    @test _relclose(res1[f], res2[f], tol)
                end
            end
        end
    end

    @testset "Mid-run Filters.set_temperature! and non-uniform gamma on fused :ell BAOAB" begin
        # 1) Mid-run Filters.set_temperature! without recapture takes effect immediately
        T = Float32
        N = 1000
        m = 10; L = T(30)
        st = SC.build_simulation(; N=N, box=(L, L, L), cutoff=T(1.0), skin=T(0.3), cap=Int32(32),
            nonbonded=:soft_repulsive, epsilon=T(1e-20), sigma=T(1.0),
            temperature=T(0), dt=T(0.005), mass=T(1.0), precision=:f32, spatial_reorder=true)
        pos = [T[3 * mod((i - 1) ÷ m^(d - 1), m) - L / 2 + T(1.5) for i in 1:N] for d in 1:3]
        copyto!(st.rx, pos[1]); copyto!(st.ry, pos[2]); copyto!(st.rz, pos[3])
        fill!(st.vx, 0f0); fill!(st.vy, 0f0); fill!(st.vz, 0f0)

        spec = SC.baoab_fast(st; gamma=T(2.0), temperature=T(0.5), dt=st.dt)
        SC.step_many!(st, spec, st.dt, 400; compute_energy=false)
        @test st.engine.settings.fused == true
        eng_before_id = objectid(st.engine)

        # Mutate temperature in-place mid-run: param_version bumps, engine recaptures cleanly
        # with updated thermostat parameters and fused :ell BAOAB remains active.
        F.set_temperature!(spec, st.dt, T(2.5))
        SC.step_many!(st, spec, st.dt, 600; compute_energy=false)
        @test objectid(st.engine) != eng_before_id
        @test st.engine.settings.fused == true
        T_samples = Float64[]
        for _ in 1:30
            SC.step_many!(st, spec, st.dt, 50; compute_energy=false)
            obs = SC.collect_step_observables(st, spec)
            push!(T_samples, 2.0 * Float64(obs.Ekin_total) / (3 * N))
        end
        @test abs(mean(T_samples) - 2.5) < 0.12
        @test all(iszero, Array(st.dU)) && all(iszero, Array(st.dq))

        # 2) Non-uniform gamma with spatial_reorder=true vs spatial_reorder=false (Float64 exactness)
        A = _build_lj3d(Float64; nx=8, reorder=true, reorder_interval=5)
        B = _build_lj3d(Float64; nx=8, reorder=false)
        gvec = [0.5 + 1.5 * ((i % 5) / 4.0) for i in 1:length(A.rx)]
        sa = SC.baoab(A; gamma=gvec, temperature=1.0, dt=A.dt)
        sb = SC.baoab(B; gamma=gvec, temperature=1.0, dt=B.dt)
        Random.seed!(31415); SC.step!(A, sa, A.dt; compute_energy=false)
        Random.seed!(31415); SC.step!(B, sb, B.dt; compute_energy=false)
        @test A.engine.settings.fused == true && B.engine.settings.fused == true
        @test A.engine.run.thermostat.uniform_cr == false
        SC.step_many!(A, sa, A.dt, 35; compute_energy=false)
        SC.step_many!(B, sb, B.dt, 35; compute_energy=false)
        DE.synchronize_state!(A); DE.synchronize_state!(B)
        @test DE.ordering_status(A.engine.run).count >= 1
        for f in (:rx, :ry, :rz, :vx, :vy, :vz, :Ekin, :dU, :dq)
            @test _relclose(_ordered(A, getfield(A, f)), _ordered(B, getfield(B, f)), 1e-9)
        end
    end

    @testset "Charged ELL (SPME) fused BAOAB & baoab_fast with per-particle masses" begin
        T = Float32; n = 12; a = (1 / 32.07)^(1 / 3); L = n * a; N = n^3; rng = MersenneTwister(17)
        sites = [(i, j, k) for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]
        R = hcat([[(s[1] + 0.5) * a, (s[2] + 0.5) * a, (s[3] + 0.5) * a] .+ (0.01 .* randn(rng, 3) .- L / 2) for s in sites]...)
        q = [iseven(sum(s)) ? 1.0 : -1.0 for s in sites]
        ty = Int32[iseven(sum(s)) ? 1 : 2 for s in sites]
        masses = Float32[iseven(sum(s)) ? 22.99f0 : 35.45f0 for s in sites]
        V = randn(rng, 3, N) .* sqrt(KB_KJ * 1100 / 29.0)
        sig = Float32[0.33284 0.38647; 0.38647 0.440104]
        e12 = sqrt(0.0115897 * 0.4184)
        eps = Float32[0.0115897 e12; e12 0.4184]

        function make_salt()
            st = SC.build_simulation(; N=N, box=(T(L), T(L), T(L)), nonbonded=:lj, cutoff=T(1.0), skin=T(0.187),
                cap=Int32(600), epsilon=T(0.4184), sigma=T(0.440104), mass=masses, dt=T(0.002),
                precision=:f32, charges=q, spatial_reorder=false, neigh_interval=10_000)
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            copyto!(st.vx, T.(V[1, :])); copyto!(st.vy, T.(V[2, :])); copyto!(st.vz, T.(V[3, :]))
            copyto!(st.typeid, ty)
            st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(fill(T(1.0), 2, 2))
            espec = ES.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=1.0,
                split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(4), mesh=(32, 32, 32), influence=:spme)
            attach_electrostatics!(st, espec)
            set_nonbonded_backend!(st, :ell)
            return st
        end

        A = make_salt(); B = make_salt()
        sa = SC.baoab(A; gamma=masses, temperature=T(KB_KJ * 1100), dt=T(0.002))
        sb = SC.baoab_fast(B; gamma=masses, temperature=T(KB_KJ * 1100), dt=T(0.002))
        Random.seed!(2026); SC.step_many!(A, sa, A.dt, 20; compute_energy=false)
        Random.seed!(2026); SC.step_many!(B, sb, B.dt, 20; compute_energy=false)
        DE.synchronize_state!(A); DE.synchronize_state!(B)

        @test A.engine.run.fusion !== nothing && A.engine.run.mesh !== nothing
        @test B.engine.run.fusion !== nothing && B.engine.run.mesh !== nothing
        # SPME spread uses FP32 atomics, so independent runs agree to ~1e-5 relative tolerance
        for f in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz, :Ekin)
            @test _relclose(Array(getfield(A, f)), Array(getfield(B, f)), 1e-4)
        end
        @test all(iszero, Array(B.dU)) && all(iszero, Array(B.dq))
        @test all(isfinite, Array(A.dU)) && any(!iszero, Array(A.dU))
        @test all(isfinite, Array(A.dq)) && any(!iszero, Array(A.dq))

        # Force at end of fused step matches fresh evaluation
        Fs = vcat((Float64.(Array(x))' for x in (A.fx, A.fy, A.fz))...)
        SC.evaluate_forces_into_f!(A, false)
        Fe = vcat((Float64.(Array(x))' for x in (A.fx, A.fy, A.fz))...)
        @test all(isfinite, Fs)
        @test maximum(abs.(Fs .- Fe)) <= 1e-4 * maximum(abs.(Fe))
    end

    @testset "Equilibrium liquid Argon <T> = 101.83 +/- 0.5 K (baoab & baoab_fast, K=20 batched)" begin
        for fast in (false, true)
            st, dt, mass, T_target = _build_argon_liquid(16; seed=4242) # N = 4096
            N = length(st.rx)
            mk = fast ? SC.baoab_fast : SC.baoab
            spec = mk(st; gamma=Float32(mass * 1.0), temperature=Float32(KB_KJ * T_target), dt=Float32(dt))

            # Equilibrate with K=20 batched step_many!
            SC.step_many!(st, spec, Float32(dt), 4000; compute_energy=false)
            @test st.engine.settings.fused == true
            @test !isempty(st.engine.batches)

            temps = Float64[]
            for _ in 1:200
                SC.step_many!(st, spec, Float32(dt), 100; compute_energy=false)
                obs = SC.collect_step_observables(st, spec)
                push!(temps, 2.0 * Float64(obs.Ekin_total) / (3 * N * KB_KJ))
            end
            T_mean = mean(temps)
            @test abs(T_mean - T_target) <= 0.5
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx)) && all(isfinite, Array(st.fx))
            if fast
                @test all(iszero, Array(st.dU)) && all(iszero, Array(st.dq))
            else
                @test all(isfinite, Array(st.dU)) && any(!iszero, Array(st.dU))
                @test all(isfinite, Array(st.dq)) && any(!iszero, Array(st.dq))
            end
        end
    end
end

end # module
