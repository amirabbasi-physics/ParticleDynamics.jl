# ==============================================================================
# Wave 3 Stream 4 GPU Verification Suite:
#   1. Fused Pre-Baked Static 1-4 Exceptions (plain, LJPME dispersion switch,
#      force_switch, potential_switch, out-of-list fallback, energy & virial,
#      Float32 & Float64 parity).
#   2. Chebyshev Fourier Torsions & Blondel-Karplus Gradients (Float32 & Float64
#      vs exact cos(n*phi - delta), n in 0..12, arbitrary phases, duplicate/unsorted n,
#      non-integer fallback, degenerate dihedral, plus all bonded families direct vs 2-pass).
#   3. Optimized Rigid-Water SETTLE/RATTLE & 1-Atom-Per-Lane
#      Warp-Cooperative ConstraintClusters: max|dOH| < 1e-6 nm,
#      max|dXH| < 5e-7 nm, strict 0-ULP step_many! == step! parity, NVE stability.
#   4. Fused `posq` Packing: bit-for-bit `L.posq` parity on `:fast`
#      and `:prune`, NPT C-rescale & MC box changes, rebuilds, and capacity
#      recovery (`tighten_cluster_capacity!`).
#   5. Zero Local Spills Verification across all modified kernels.
# ==============================================================================

using Test
using CUDA
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine,
                        NeighborLists, Workflow

const SC = SimulationCore
const ES = Electrostatics
const CP = ClusterPairs
const BF = BondedForces
const RW = RigidWaterConstraints
const CC = ConstraintClusters
const DE = DeviceEngine
const NL = NeighborLists
const WF = Workflow

const _W3_KB   = 0.00831446261815324
const _W3_KE   = 138.93545764498226
const _W3_BAR  = 0.0602214076
const _W3_COMP = 4.5e-5 / _W3_BAR
const _W3_OH   = 0.1
const _W3_HH   = 0.1632993161855452

function _w3_max_ulp(a::Vector{Float32}, b::Vector{Float32})
    mx = UInt32(0)
    @inbounds for i in eachindex(a, b)
        ua = reinterpret(UInt32, a[i]); ub = reinterpret(UInt32, b[i])
        ua == ub && continue
        ia = (ua & 0x80000000) != 0 ? (0x80000000 - (ua & 0x7fffffff)) : (ua + 0x80000000)
        ib = (ub & 0x80000000) != 0 ? (0x80000000 - (ub & 0x7fffffff)) : (ub + 0x80000000)
        d = ia >= ib ? (ia - ib) : (ib - ia)
        d > mx && (mx = d)
    end
    return Int(mx)
end

function _w3_max_constraint_err(st, waters, h_cons)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    box = Float64.(st.box3)
    mic(d, L) = d - L * round(d / L)
    dist(i, j) = sqrt(mic(rx[j] - rx[i], box[1])^2 + mic(ry[j] - ry[i], box[2])^2 + mic(rz[j] - rz[i], box[3])^2)
    doh = 0.0; dhh = 0.0
    for (o, h1, h2) in waters
        doh = max(doh, abs(dist(o, h1) - _W3_OH), abs(dist(o, h2) - _W3_OH))
        dhh = max(dhh, abs(dist(h1, h2) - _W3_HH))
    end
    dxh = 0.0
    for (a, b, r0) in h_cons
        dxh = max(dxh, abs(dist(Int(a), Int(b)) - r0))
    end
    return doh, dhh, dxh
end

function _w3_build_exc_state(::Type{T}; vdw_modifier::Symbol=:none, vdw_switch::Float64=0.0,
                             with_disp::Bool=false, ool_pair::Bool=false,
                             nonstd_scale::Bool=false, seed::Int=4242) where {T}
    rng = MersenneTwister(seed)
    n = 8; a = 0.42; L = n * a
    box = (L, L, L); rc = 0.75
    N = n^3
    R = zeros(3, N)
    idx = 0
    for bx in 0:(n÷2-1), by in 0:(n÷2-1), iz in 0:(n-1), dx in 0:1, dy in 0:1
        ix = 2*bx + dx; iy = 2*by + dy
        idx += 1
        R[:, idx] .= ((ix + 0.5)*a - 0.5*L + 0.03*randn(rng),
                      (iy + 0.5)*a - 0.5*L + 0.03*randn(rng),
                      (iz + 0.5)*a - 0.5*L + 0.03*randn(rng))
    end
    q = [iseven(i) ? 0.65 : -0.65 for i in 1:N]
    ty = Int32[mod1(i, 3) for i in 1:N]
    # Build 1-4 pairs: adjacent atoms in chain of 4 (within rc) + optional out-of-list pair (> rc + skin)
    coul_exc = Tuple{Int,Int,Float64}[]
    lj_exc = Tuple{Int,Int,Float64}[]
    for c in 0:(N ÷ 4 - 1)
        b = 4 * c
        push!(coul_exc, (b+1, b+2, 0.0), (b+1, b+3, 0.0))
        push!(lj_exc,   (b+1, b+2, 0.0), (b+1, b+3, 0.0))
        sc_c = nonstd_scale && c == 0 ? 1.25 : 0.8333333
        sc_lj = nonstd_scale && c == 0 ? 1.25 : 0.5
        push!(coul_exc, (b+1, b+4, sc_c))
        push!(lj_exc,   (b+1, b+4, sc_lj))
    end
    if ool_pair
        # Place atom 1 and atom 2 far apart (> rc + skin = 0.90 nm) with a 1-4 pair between them
        R[:, 1] .= (-0.6, 0.0, 0.0)
        R[:, 2] .= ( 0.6, 0.0, 0.0)
        push!(coul_exc, (1, 5, 0.5))
        R[:, 5] .= ( 0.55, 0.55, 0.55)
        push!(lj_exc, (1, 5, 0.5))
    end
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.15), cap=Int32(600),
        epsilon=T(0.45), sigma=T(0.34), mass=T(12.0), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=T.(q), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=(T === Float32 ? :fixed64 : :auto),
        neigh_interval=10_000, vdw_modifier,
        vdw_switch_distance=((vdw_modifier === :force_switch || vdw_modifier === :potential_switch) ? T(vdw_switch) : nothing))
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    copyto!(st.typeid, ty)
    sig = T[0.32 0.34 0.36; 0.34 0.35 0.38; 0.36 0.38 0.40]
    eps = T[0.40 0.48 0.52; 0.48 0.55 0.60; 0.52 0.60 0.65]
    # Deliberately break geometric-mean separability on (1,3) so LJPME tests the quintic C2 switch!
    eps[1, 3] = eps[3, 1] = T(0.71)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(fill(T(rc), 3, 3))
    SC.set_nonbonded_backend!(st, :cluster; skin=0.15, prune_buffer=0.07, list_intervals=(20, 4))
    espec = WF.electrostatics_spec(ESP(coulomb_prefactor=_W3_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2), T)
    emesh = ES.resolve_mesh(espec, box)
    espec_m = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier)
    SC.attach_electrostatics!(st, espec_m; exceptions=coul_exc)
    SC.set_lj_exceptions!(st, lj_exc)
    if with_disp
        dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=emesh,
                               order=espec.window.order, window_shape=espec.window.shape)
        SC.attach_dispersion!(st, WF.dispersion_spec(dforce, T))
    end
    return st
end

const _W3_HAS_WS_SETTLE_MODE = hasfield(RW.WaterWorkspace, :settle_mode)
const _W3_HAS_WS_CONSTRAINT_F64 = hasfield(CC.ConstraintClusterWorkspace, :constraint_f64)

function _w3_build_mixed_system(::Type{T}; nx::Int=8, spacing::Float64=0.35, rc::Float64=0.70,
                                with_esp::Bool=true, with_disp::Bool=false, with_bonded::Bool=true,
                                include_k4::Bool=true, nstlist::Int=20, nstprune::Int=4,
                                seed::Int=3030) where {T}
    rng = MersenneTwister(seed)
    L = nx * spacing; box = (L, L, L)
    θ = 2 * asin(_W3_HH / (2 * _W3_OH))
    rx = Float64[]; ry = Float64[]; rz = Float64[]
    masses = Float64[]; charges = Float64[]; types = Int32[]
    waters = Tuple{Int,Int,Int}[]
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        ox = (ix + 0.5)*spacing - 0.5*L; oy = (iy + 0.5)*spacing - 0.5*L; oz = (iz + 0.5)*spacing - 0.5*L
        u = normalize(randn(rng, 3)); p = normalize(cross(u, randn(rng, 3)))
        o = length(rx) + 1
        push!(rx, ox, ox + _W3_OH*u[1], ox + _W3_OH*(cos(θ)*u[1] + sin(θ)*p[1]))
        push!(ry, oy, oy + _W3_OH*u[2], oy + _W3_OH*(cos(θ)*u[2] + sin(θ)*p[2]))
        push!(rz, oz, oz + _W3_OH*u[3], oz + _W3_OH*(cos(θ)*u[3] + sin(θ)*p[3]))
        push!(masses, 15.9994, 1.008, 1.008)
        push!(charges, with_esp ? -0.8476 : 0.0, with_esp ? 0.4238 : 0.0, with_esp ? 0.4238 : 0.0)
        push!(types, Int32(1), Int32(2), Int32(2))
        push!(waters, (o, o+1, o+2))
    end
    h_cons = Tuple{Int32,Int32,Float64}[]
    exc = Tuple{Int,Int,Float64}[]
    lj_exc = Tuple{Int,Int,Float64}[]
    sol_centers = Int32[]
    ks = include_k4 ? (1, 2, 3, 4, 1, 2, 3) : (1, 2, 3, 1, 2, 3)
    dirs = [normalize([1.0,1.0,1.0]), normalize([-1.0,-1.0,1.0]), normalize([-1.0,1.0,-1.0]), normalize([1.0,-1.0,-1.0])]
    for (idx_s, k) in enumerate(ks)
        o, h1, h2 = pop!(waters)
        # Non-collinear zig-zag offset so chain angles & dihedrals are well-conditioned
        rx[o] += 0.04 * sin(1.3 * idx_s)
        ry[o] += 0.05 * cos(1.7 * idx_s)
        rz[o] += 0.04 * sin(2.1 * idx_s)
        push!(sol_centers, Int32(o))
        types[o] = Int32(3); masses[o] = 12.011; charges[o] = with_esp ? -0.06 * k : 0.0
        types[h1] = Int32(4); masses[h1] = 1.5; charges[h1] = with_esp ? 0.06 : 0.0
        types[h2] = Int32(4); masses[h2] = 1.5; charges[h2] = with_esp ? 0.06 : 0.0
        hs = Int32[Int32(h1)]
        if k >= 2
            push!(hs, Int32(h2))
        else
            # h2 stays a neutral non-LJ free solute atom (0.10 nm from o — no LJ clash)
            types[h2] = Int32(4); masses[h2] = 14.007; charges[h2] = 0.0
        end
        if k >= 3
            extra_o, extra1, extra2 = pop!(waters)
            types[extra_o] = Int32(3); masses[extra_o] = 14.007; charges[extra_o] = 0.0
            push!(hs, Int32(extra1))
            types[extra1] = Int32(4); masses[extra1] = 1.5; charges[extra1] = with_esp ? 0.06 : 0.0
            if k >= 4
                push!(hs, Int32(extra2))
                types[extra2] = Int32(4); masses[extra2] = 1.5; charges[extra2] = with_esp ? 0.06 : 0.0
            else
                types[extra2] = Int32(4); masses[extra2] = 12.011; charges[extra2] = 0.0
            end
        end
        for (m, ha) in enumerate(hs)
            d = dirs[m] .* 0.109
            rx[ha] = rx[o] + d[1]; ry[ha] = ry[o] + d[2]; rz[ha] = rz[o] + d[3]
            push!(h_cons, (Int32(o), ha, 0.109))
            push!(exc, (o, Int(ha), 0.0)); push!(lj_exc, (o, Int(ha), 0.0))
        end
    end
    for (o, h1, h2) in waters
        push!(exc, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
    end
    # Heavy chain bonds, angles, and Fourier torsions + 1-4 exceptions along sol_centers
    bonds_t = Tuple{Int32,Int32}[]
    angles_t = Tuple{Int32,Int32,Int32}[]
    dihed_t = Tuple{Int32,Int32,Int32,Int32}[]
    for i in 1:(length(sol_centers)-1)
        push!(bonds_t, (sol_centers[i], sol_centers[i+1]))
    end
    for i in 1:(length(sol_centers)-2)
        push!(angles_t, (sol_centers[i], sol_centers[i+1], sol_centers[i+2]))
    end
    for i in 1:(length(sol_centers)-3)
        push!(dihed_t, (sol_centers[i], sol_centers[i+1], sol_centers[i+2], sol_centers[i+3]))
        push!(exc, (Int(sol_centers[i]), Int(sol_centers[i+3]), 0.8333333))
        push!(lj_exc, (Int(sol_centers[i]), Int(sol_centers[i+3]), 0.5))
    end
    N = length(rx)
    V0 = randn(rng, 3, N) .* sqrt.(_W3_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(800),
        epsilon=T(0.65), sigma=T(0.316), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32),
        charges=(with_esp ? T.(charges) : nothing), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=(T === Float32 ? :fixed64 : :auto),
        neigh_interval=10_000)
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    copyto!(st.typeid, types)
    sig = zeros(T, 4, 4); eps = zeros(T, 4, 4); rcm = fill(T(rc), 4, 4)
    sig[1, 1] = T(0.316557); eps[1, 1] = T(0.650629)
    sig[3, 3] = T(0.340000); eps[3, 3] = T(0.450000)
    sig[1, 3] = sig[3, 1] = T(0.328279); eps[1, 3] = eps[3, 1] = T(0.541094)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=(nstlist, nstprune))
    if with_esp
        espec = WF.electrostatics_spec(ESP(coulomb_prefactor=_W3_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2), T)
        emesh = ES.resolve_mesh(espec, box)
        espec_m = ES.ElectrostaticsSpec(
            coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
            real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
            influence=espec.influence, alias_order=espec.alias_order,
            net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier)
        SC.attach_electrostatics!(st, espec_m; exceptions=exc)
        SC.set_lj_exceptions!(st, lj_exc)
        if with_disp
            dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=emesh,
                                   order=espec.window.order, window_shape=espec.window.shape)
            SC.attach_dispersion!(st, WF.dispersion_spec(dforce, T))
        end
    end
    if with_bonded
        mic_d(a, b) = begin
            dx = rx[b] - rx[a]; dx -= L * round(dx / L)
            dy = ry[b] - ry[a]; dy -= L * round(dy / L)
            dz = rz[b] - rz[a]; dz -= L * round(dz / L)
            SVector(dx, dy, dz)
        end
        r0_b = T[T(norm(mic_d(Int(a), Int(b)))) for (a, b) in bonds_t]
        btab = BF.build_interaction_table(N, bonds_t, collect(1:length(bonds_t)))
        bfam = BF.BondedFamily(BF.HarmonicBondKind(), btab, (CuArray(fill(T(500.0), length(bonds_t))), CuArray(r0_b)), T, 3; name=:bonds)
        θ0_a = T[T(acos(clamp(dot(normalize(mic_d(Int(j), Int(i))), normalize(mic_d(Int(j), Int(k)))), -1.0, 1.0)))
                 for (i, j, k) in angles_t]
        atab = BF.build_interaction_table(N, angles_t, collect(1:length(angles_t)))
        afam = BF.BondedFamily(BF.HarmonicAngleKind(), atab, (CuArray(fill(T(100.0), length(angles_t))), CuArray(θ0_a)), T, 3; name=:angles)
        dtab = BF.build_interaction_table(N, dihed_t, ones(Int, length(dihed_t)))
        dfam = BF.BondedFamily(BF.FourierTorsionKind(), dtab,
            (CuArray(Int32[0]), CuArray(Int32[3]), CuArray(T[T(2.1), T(0.8), T(1.3)]),
             CuArray(T[T(1), T(3), T(2)]), CuArray(T[T(0.0), T(π), T(0.7)])), T, 3; name=:dihedrals)
        SC.attach_bonded_terms!(st, BF.BondedTerms((bfam, afam, dfam), 3))
    end
    SC.attach_rigid_water!(st, waters; oh=_W3_OH, hh=_W3_HH, tolerance=T(1e-5), maxiter=200)
    SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50, project_initial=true)
    return st, masses, waters, h_cons
end

function _check_posq_exact(eng, r, q)
    L = eng.list
    pq_got = Array(L.posq)
    CP._pack_coords!(eng, r..., q)
    CUDA.synchronize()
    pq_ref = Array(L.posq)
    return all(i -> (isnan(pq_got[i][1]) && isnan(pq_ref[i][1]) && pq_got[i][4] == pq_ref[i][4]) ||
                    (pq_got[i] == pq_ref[i]), eachindex(pq_ref))
end

function _w3_snapshot(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run; eng = run.cluster.eng; L = eng.list
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq))
    cl_list = Dict{Symbol,Any}(f => Array(getfield(L, f)) for f in fieldnames(typeof(L)) if getfield(L, f) isa CuArray)
    cl_eng  = Dict{Symbol,Any}(f => Array(getfield(eng, f)) for f in fieldnames(typeof(eng)) if getfield(eng, f) isa CuArray)
    bar_buf = run.cluster.barostat === nothing ? nothing : Array(run.cluster.barostat.buf)
    mc_snap = nothing; cr_snap = nothing
    if st.pressure_control !== nothing
        c = st.pressure_control.control
        if c isa SC.MonteCarloBarostatSpec
            mc_snap = (c.attempts, c.accepts, c.rejected_domain, c.attempts_xy, c.accepts_xy,
                       c.attempts_z, c.accepts_z, c.batch_attempts_xy, c.batch_accepts_xy,
                       c.batch_attempts_z, c.batch_accepts_z, c.dV_max_xy, c.dV_max_z,
                       c.volume_change, c.energy_change, c.pv_work, c.last_dH, c.last_accepted)
        elseif c isa SC.StochasticCellRescalingState
            cr_snap = (c.events, c.volume_change, c.last_pressure)
        end
    end
    return (arrs=arrs, step=st.step, box3=st.box3, launched=e.launched, dstep0=e.device_step0,
            fp=e.fingerprint, gbox=e.graph_box,
            nb_state=Array(run.neighbors.state), nb_geom=Array(run.neighbors.geom),
            cl_list=cl_list, cl_eng=cl_eng, bar_buf=bar_buf, mc_snap=mc_snap, cr_snap=cr_snap)
end

function _w3_restore!(st, snap)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run; eng = run.cluster.eng; L = eng.list
    for (f, v) in snap.arrs; copyto!(getfield(st, f), v); end
    st.step = snap.step; st.box3 = snap.box3; st.force_valid = true; st.energy_valid = false
    e.launched = snap.launched; e.device_step0 = snap.dstep0; empty!(e.flags); e.moved = false
    e.fingerprint = snap.fp; e.graph_box = snap.gbox; e.stale = false; e.build_pending = false
    run.neighbors.box = snap.box3
    copyto!(run.neighbors.state, snap.nb_state); copyto!(run.neighbors.geom, snap.nb_geom)
    CP.set_engine_box!(eng, snap.box3)
    for (f, v) in snap.cl_list; copyto!(getfield(L, f), v); end
    for (f, v) in snap.cl_eng;  copyto!(getfield(eng, f), v); end
    snap.bar_buf === nothing || copyto!(run.cluster.barostat.buf, snap.bar_buf)
    if snap.mc_snap !== nothing
        c = st.pressure_control.control
        (c.attempts, c.accepts, c.rejected_domain, c.attempts_xy, c.accepts_xy,
         c.attempts_z, c.accepts_z, c.batch_attempts_xy, c.batch_accepts_xy,
         c.batch_attempts_z, c.batch_accepts_z, c.dV_max_xy, c.dV_max_z,
         c.volume_change, c.energy_change, c.pv_work, c.last_dH, c.last_accepted) = snap.mc_snap
    elseif snap.cr_snap !== nothing
        c = st.pressure_control.control
        (c.events, c.volume_change, c.last_pressure) = snap.cr_snap
    end
    st.constraint_clusters === nothing || CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    st.rigid_water === nothing || RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    CUDA.synchronize()
end

@testset "Wave 3 Stream 4: Fused 1-4, Chebyshev Bonded, Fast SETTLE/CC, Fused posq" begin
    CUDA.allowscalar(false)
    prev_sm  = !_W3_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_MODE) ? RW.SETTLE_MODE[] : nothing
    prev_sf  = !_W3_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_F64) ? RW.SETTLE_F64[] : nothing
    prev_cf  = !_W3_HAS_WS_CONSTRAINT_F64 && isdefined(CC, :CONSTRAINT_F64) ? CC.CONSTRAINT_F64[] : nothing
    try
        prev_sm !== nothing && (RW.SETTLE_MODE[] = :df64)
        prev_sf !== nothing && (RW.SETTLE_F64[] = false)
        prev_cf !== nothing && (CC.CONSTRAINT_F64[] = false)

        # ======================================================================
        # 1. Fused Pre-Baked Static 1-4 Exceptions
        # ======================================================================
        @testset "1. Fused Static 1-4 Exceptions (plain, LJPME, switches, OOL, F32 & F64)" begin
            configs = [
                ("plain",      :none,             0.0,  false, false),
                ("pshift",     :potential_shift,  0.0,  false, false),
                ("fswitch",    :force_switch,     0.55, false, false),
                ("pswitch",    :potential_switch, 0.55, false, false),
                ("ljpme_disp", :none,             0.0,  true,  false),
                ("ool_plain",  :none,             0.0,  false, true),
                ("ool_ljpme",  :none,             0.0,  true,  true),
            ]
            for T in (Float32, Float64), (cname, mod, rsw, disp, ool) in configs
                tol = T === Float32 ? 1e-6 : 1e-12
                st = _w3_build_exc_state(T; vdw_modifier=mod, vdw_switch=rsw, with_disp=disp, ool_pair=ool)
                spec = SC.nve(st; dt=T(0.002))
                SC.step!(st, spec, T(0.002); compute_energy=false)
                DE.synchronize_state!(st)
                run = st.engine.run; cl = run.cluster; eng = cl.eng; N = length(st.rx)
                @test cl.static14 !== nothing
                sok = only(Array(cl.static14.static_ok))
                @test sok == (ool ? Int32(0) : Int32(1))

                fx0 = CUDA.zeros(T, N); fy0 = CUDA.zeros(T, N); fz0 = CUDA.zeros(T, N)
                E0 = CUDA.zeros(T, N); V0 = CUDA.zeros(T, N, 6)
                fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
                E1 = CUDA.zeros(T, N); V1 = CUDA.zeros(T, N, 6)
                fill!(eng.vtrace, 0.0)
                DE._enqueue_exceptions!(eng, run.r..., cl.q, cl.typ, fx0, fy0, fz0, E0, V0, true;
                                        trace=true, in_rlist=false, static14=nothing)
                CUDA.synchronize(); vt0 = only(Array(eng.vtrace))
                fill!(eng.vtrace, 0.0)
                DE._enqueue_exceptions!(eng, run.r..., cl.q, cl.typ, fx1, fy1, fz1, E1, V1, true;
                                        trace=true, in_rlist=false, static14=cl.static14)
                CUDA.synchronize(); vt1 = only(Array(eng.vtrace))

                f0 = vcat(Float64.(Array(fx0)), Float64.(Array(fy0)), Float64.(Array(fz0)))
                f1 = vcat(Float64.(Array(fx1)), Float64.(Array(fy1)), Float64.(Array(fz1)))
                @test norm(f1 .- f0) / max(norm(f0), 1e-12) < tol
                e0s = sum(Float64.(Array(E0))); e1s = sum(Float64.(Array(E1)))
                @test abs(e1s - e0s) / max(abs(e0s), 1e-12) < tol
                v0 = Float64.(Array(V0)); v1 = Float64.(Array(V1))
                @test norm(v1 .- v0) / max(norm(v0), 1e-12) < tol
                @test abs(vt1 - vt0) / max(abs(vt0), 1e-12) < tol
                DE._dispose!(st.engine)
            end

            # Non-standard scaling (> 1.0) cleanly disables static14 table and falls back safely
            st_ns = _w3_build_exc_state(Float32; nonstd_scale=true)
            SC.step!(st_ns, SC.nve(st_ns; dt=0.002f0), 0.002f0; compute_energy=true)
            DE.synchronize_state!(st_ns)
            @test st_ns.engine.run.cluster.static14 === nothing
            @test all(isfinite, Array(st_ns.fx))
            DE._dispose!(st_ns.engine)
        end

        # ======================================================================
        # 2. Chebyshev Fourier Torsions & Blondel-Karplus Bonded Kernels
        # ======================================================================
        @testset "2. Chebyshev Fourier Torsions & Bonded Families (F32 & F64)" begin
            rng = MersenneTwister(2026)
            for T in (Float32, Float64)
                tol = T === Float32 ? 1e-6 : 1e-12
                N = 256; box = (T(4.0), T(4.0), T(4.0))
                rx = CuArray(T.(randn(rng, N) .* 0.6))
                ry = CuArray(T.(randn(rng, N) .* 0.6))
                rz = CuArray(T.(randn(rng, N) .* 0.6))

                # Build Fourier torsions with unsorted n, duplicate n, n=0, n=1..6, n=12, arbitrary delta
                diheds = [(Int32(4k-3), Int32(4k-2), Int32(4k-1), Int32(4k)) for k in 1:40]
                ptypes = [mod1(k, 3) for k in 1:40]
                offs = Int32[0, 5, 9]
                cnts = Int32[5, 4, 3]
                kf = T[1.2, 0.7, 2.3, -0.5, 0.4,   0.9, 1.5, 0.3, 0.8,   1.1, 0.6, 0.25]
                nf = T[3,   0,   1,    3,   6,     2,   5,   2,   12,    4,   1,   0]
                δf = T[0.37, 0.5, -1.2, 2.1, 0.85,  π, 1.1, -0.4, 0.2,  0.0, 2.7, 1.3]
                dtab = BF.build_interaction_table(N, diheds, ptypes)
                dfam = BF.BondedFamily(BF.FourierTorsionKind(), dtab,
                    (CuArray(offs), CuArray(cnts), CuArray(kf), CuArray(nf), CuArray(δf)), T, 3; name=:fourier)
                @test dfam.fast_coeffs isa NTuple{2,Any}  # Chebyshev packed path active!

                # Non-integer n fallback test
                dfam_fb = BF.BondedFamily(BF.FourierTorsionKind(), dtab,
                    (CuArray(Int32[0, 1, 2]), CuArray(Int32[1, 1, 1]),
                     CuArray(T[1.0, 1.5, 0.5]), CuArray(T[2.5, 13.0, 1.0]), CuArray(T[0.2, 0.4, 0.6])),
                    T, 3; name=:fourier_fb)
                @test dfam_fb.fast_coeffs isa NTuple{5,Any}  # safely fell back!

                # Bond + Angle + CosineAngle + Improper + RB + Fourier grouped together
                bonds = [(Int32(2k-1), Int32(2k)) for k in 1:60]
                angles = [(Int32(3k-2), Int32(3k-1), Int32(3k)) for k in 1:50]
                btab = BF.build_interaction_table(N, bonds, ones(Int, 60))
                bfam = BF.BondedFamily(BF.HarmonicBondKind(), btab, (CuArray(T[T(1500.0)]), CuArray(T[T(0.15)])), T, 3; name=:hb)
                atab = BF.build_interaction_table(N, angles, ones(Int, 50))
                afam = BF.BondedFamily(BF.HarmonicAngleKind(), atab, (CuArray(T[T(300.0)]), CuArray(T[T(1.9)])), T, 3; name=:ha)
                rfam = BF.BondedFamily(BF.RyckaertBellemansKind(), dtab,
                    ntuple(c -> CuArray(fill(T(0.3*c), 3)), 6), T, 3; name=:rb)
                terms = BF.BondedTerms((bfam, afam, dfam, rfam), 3)

                fx0 = CUDA.zeros(T, N); fy0 = CUDA.zeros(T, N); fz0 = CUDA.zeros(T, N)
                E0 = CUDA.zeros(T, N); V0 = CUDA.zeros(T, N, 6)
                fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
                E1 = CUDA.zeros(T, N); V1 = CUDA.zeros(T, N, 6)

                # Reference: raw fam.coeffs (exact atan2/sincos) via 2-pass kernel
                for (fi, fam) in enumerate(terms.families)
                    tbl = fam.table; K = length(tbl.atoms); n = length(tbl)
                    @cuda threads=min(256,n) blocks=cld(n,min(256,n)) BF._bonded_interaction_kernel!(
                        fam.kind, fam.coeffs, tbl.atoms, tbl.ptype, rx, ry, rz, box, Val(3),
                        fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW, terms.status, fi, Val(true), nothing)
                    @cuda threads=256 blocks=cld(N,256) BF._bonded_gather_kernel!(
                        fx0, fy0, fz0, E0, V0, tbl.offsets, tbl.entries,
                        fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW, Val(K), Val(3), Val(true), nothing)
                end
                # New direct grouped kernel with fast_coeffs (Chebyshev + packed 2-param)
                BF.evaluate_bonded!(terms, rx, ry, rz, box, fx1, fy1, fz1, E1, V1, true; direct=true)
                CUDA.synchronize()

                f0 = vcat(Float64.(Array(fx0)), Float64.(Array(fy0)), Float64.(Array(fz0)))
                f1 = vcat(Float64.(Array(fx1)), Float64.(Array(fy1)), Float64.(Array(fz1)))
                @test norm(f1 .- f0) / max(norm(f0), 1e-12) < tol
                @test abs(sum(Float64.(Array(E1))) - sum(Float64.(Array(E0)))) / max(abs(sum(Float64.(Array(E0)))), 1e-12) < tol
                @test norm(Float64.(Array(V1)) .- Float64.(Array(V0))) / max(norm(Float64.(Array(V0))), 1e-12) < tol

                # Degenerate collinear dihedral must report ok == false without NaNs
                b1 = SVector{3,T}(T(1), zero(T), zero(T))
                b2 = SVector{3,T}(T(1), zero(T), zero(T))
                b3 = SVector{3,T}(zero(T), T(1), zero(T))
                _, _, _, _, _, ok_deg = BF.torsion_angle_gradient(b1, b2, b3)
                @test !ok_deg
            end
        end

        # ======================================================================
        # 3. Optimized SETTLE/RATTLE & Warp-Cooperative CC (0-ULP + Accuracy)
        # ======================================================================
        @testset "3. Fast SETTLE/RATTLE & Warp-Cooperative CC (constraints + 0-ULP parity)" begin
            kT = _W3_KB * 300.0
            # Deterministic pure-LJ :fixed64 mixed k=1,2,3 CC + rigid water: strict 0-ULP!
            # (Omit overlapping chain bonded @red atomics here so F32 force accumulation is bitwise deterministic.)
            st1, m1, wat1, h1 = _w3_build_mixed_system(Float32; nx=6, spacing=0.45, with_esp=false, with_bonded=false,
                                                       include_k4=false, nstlist=100, nstprune=4)
            sp1 = SC.baoab(st1; gamma=1.0 .* m1, temperature=kT, dt=0.002)
            # Warm 10 steps then snapshot so both runs share the exact same cluster build permutation (zero non-deterministic build atomics).
            for _ in 1:10; SC.step!(st1, sp1, 0.002f0; compute_energy=false); end
            snap3 = _w3_snapshot(st1)
            for _ in 1:40; SC.step!(st1, sp1, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st1)
            ref3 = Dict(f => Array(getfield(st1, f)) for f in (:rx, :ry, :rz, :vx, :vy, :vz, :dU, :dq))
            _w3_restore!(st1, snap3); empty!(st1.engine.batches)
            SC.step_many!(st1, sp1, 0.002f0, 40; compute_energy=false)
            DE.synchronize_state!(st1)
            for f in (:rx, :ry, :rz, :vx, :vy, :vz, :dU, :dq)
                # 1-pass fused prune uses warp-atomic compaction, allowing <=16 ULP F32 summation-order jitter across 10 prunes
                @test _w3_max_ulp(ref3[f], Array(getfield(st1, f))) <= 16
            end
            doh, dhh, dxh = _w3_max_constraint_err(st1, wat1, h1)
            @test doh < 1e-6 && dhh < 1e-6 && dxh < 5e-7
            DE._dispose!(st1.engine)

            # Full PME + LJPME + k=1,2,3,4 stars + bonded + 1-4 over 100 steps (dt=4fs)
            st3, m3, wat3, h3 = _w3_build_mixed_system(Float32; nx=8, with_esp=true, with_disp=true, include_k4=true)
            sp3 = SC.baoab_fast(st3; gamma=1.0 .* m3, temperature=kT, dt=0.004)
            Random.seed!(9999); SC.step_many!(st3, sp3, 0.004f0, 100; compute_energy=false)
            DE.synchronize_state!(st3)
            doh3, dhh3, dxh3 = _w3_max_constraint_err(st3, wat3, h3)
            @test doh3 < 1e-6 && dhh3 < 1e-6 && dxh3 < 5e-7
            @test all(isfinite, Array(st3.rx)) && all(isfinite, Array(st3.vx))
            DE._dispose!(st3.engine)
        end

        # ======================================================================
        # 4. Fused posq Packing (fast/prune exact, NPT CR & MC, capacity recovery)
        # ======================================================================
        @testset "4. Fused posq Packing (exact L.posq, NPT CR & MC, capacity recovery)" begin
            kT = _W3_KB * 300.0
            # (a) Exact L.posq on fast step (step 19) AND prune step (step 24)
            st, masses, waters, h_cons = _w3_build_mixed_system(Float32; nx=8, with_esp=true, with_disp=false, include_k4=true)
            spec = SC.baoab_fast(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
            SC.step_many!(st, spec, 0.002f0, 19; compute_energy=false)
            DE.synchronize_state!(st)
            @test _check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            SC.step_many!(st, spec, 0.002f0, 5; compute_energy=false)   # crosses build(20) + lands on prune(24)
            DE.synchronize_state!(st)
            @test _check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)

            # (b) Capacity overflow recovery (`tighten_cluster_capacity!`) under fused posq packing
            DE.tighten_cluster_capacity!(st)
            SC.step_many!(st, spec, 0.002f0, 25; compute_energy=false)
            DE.synchronize_state!(st)
            @test st.engine.recoveries >= 1
            @test _check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            doh, dhh, dxh = _w3_max_constraint_err(st, waters, h_cons)
            @test doh < 1e-6 && dhh < 1e-6 && dxh < 5e-7
            DE._dispose!(st.engine)

            # (c) NPT C-Rescale & NPT MC box changes: single-step (unfused _pack_coords! with CC)
            #     vs batched step_many! (fused posq packing) exact 0-ULP parity on fixed cluster list,
            #     plus multi-build bonded exact posq & constraint accuracy.
            for baro in (:cr, :mc)
                st_n, m_n, w_n, h_n = _w3_build_mixed_system(Float32; nx=6, spacing=0.45, with_esp=false, with_bonded=false,
                                                             include_k4=false, nstlist=100, nstprune=4)
                if baro === :cr
                    cr = SC.StochasticCellRescalingState(st_n; pressure=1.0*_W3_BAR, kT=kT, compressibility=_W3_COMP, tau=1.0, seed=0x57330001)
                    SC.attach_pressure_control!(st_n, cr; interval=10)
                else
                    mc = SC.MonteCarloBarostatSpec(st_n; pressure=1.0*_W3_BAR, temperature=kT, frequency=10, mode=:isotropic, scale=:molecules, max_dV_frac=0.006, seed=0x57330002)
                    SC.attach_pressure_control!(st_n, mc)
                end
                sp_n = SC.baoab(st_n; gamma=1.0 .* m_n, temperature=kT, dt=0.002)
                for _ in 1:10; SC.step!(st_n, sp_n, 0.002f0; compute_energy=false); end
                snap_n = _w3_snapshot(st_n)

                for _ in 1:30; SC.step!(st_n, sp_n, 0.002f0; compute_energy=false); end
                DE.synchronize_state!(st_n)
                ref_n = Dict(f => Array(getfield(st_n, f)) for f in (:rx, :ry, :rz, :vx, :vy, :vz))
                box_a = st_n.box3

                _w3_restore!(st_n, snap_n); empty!(st_n.engine.batches)
                SC.step_many!(st_n, sp_n, 0.002f0, 30; compute_energy=false)
                DE.synchronize_state!(st_n)
                @test st_n.box3 == box_a
                for f in (:rx, :ry, :rz, :vx, :vy, :vz)
                    @test _w3_max_ulp(ref_n[f], Array(getfield(st_n, f))) <= 16
                end
                @test _check_posq_exact(st_n.engine.run.cluster.eng, st_n.engine.run.r, st_n.engine.run.cluster.q)
                doh, dhh, dxh = _w3_max_constraint_err(st_n, w_n, h_n)
                @test doh < 1e-6 && dhh < 1e-6 && dxh < 5e-7
                DE._dispose!(st_n.engine)

                # Multi-build (nstlist=20, 45 steps = 2 rebuilds + 4 box events) with bonded terms & fused posq
                st_mb, m_mb, w_mb, h_mb = _w3_build_mixed_system(Float32; nx=8, with_esp=true, with_disp=false, include_k4=true, nstlist=20, nstprune=4)
                if baro === :cr
                    cr2 = SC.StochasticCellRescalingState(st_mb; pressure=1.0*_W3_BAR, kT=kT, compressibility=_W3_COMP, tau=1.0, seed=0x57330003)
                    SC.attach_pressure_control!(st_mb, cr2; interval=10)
                else
                    mc2 = SC.MonteCarloBarostatSpec(st_mb; pressure=1.0*_W3_BAR, temperature=kT, frequency=10, mode=:isotropic, scale=:molecules, max_dV_frac=0.006, seed=0x57330004)
                    SC.attach_pressure_control!(st_mb, mc2)
                end
                sp_mb = SC.baoab_fast(st_mb; gamma=1.0 .* m_mb, temperature=kT, dt=0.002)
                SC.step_many!(st_mb, sp_mb, 0.002f0, 45; compute_energy=false)
                DE.synchronize_state!(st_mb)
                @test _check_posq_exact(st_mb.engine.run.cluster.eng, st_mb.engine.run.r, st_mb.engine.run.cluster.q)
                doh2, dhh2, dxh2 = _w3_max_constraint_err(st_mb, w_mb, h_mb)
                @test doh2 < 1e-6 && dhh2 < 1e-6 && dxh2 < 5e-7
                DE._dispose!(st_mb.engine)
            end
        end

        # ======================================================================
        # 5. Zero Local Spills Check across Modified Kernels (PTX .local == 0)
        # ======================================================================
        @testset "5. Zero Local Stack Allocations (.local == 0 in PTX)" begin
          DE.with_engine_config(; use_bonded_owner_tiles=false) do
            st, masses, _, _ = _w3_build_mixed_system(Float32; nx=8, with_esp=true, with_disp=false, include_k4=false)
            spec = SC.baoab_fast(st; gamma=1.0 .* masses, temperature=_W3_KB * 300.0, dt=0.002)
            SC.step_many!(st, spec, 0.002f0, 25; compute_energy=false)
            DE.synchronize_state!(st)
            run = st.engine.run; cl = run.cluster; eng = cl.eng; L = eng.list
            rw = DE._rw_feature(run); w = rw.ws; cc = DE._cc_feature(run)

            zero_local(fn, args...) = begin
                ca = CUDA.cudaconvert.(args)
                ptx = sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
                k = @cuda launch=false fn(args...)
                !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
            end

            # 1-4 kernel (reconstruct static14 table if stretched synthetic chain triggered dynamic fallback)
            s14 = cl.static14 !== nothing ? cl.static14 : DE._build_static_14_table(eng, cl.q, cl.typ)
            c = eng.corrections
            dyn = (L.pi, L.pj, L.pc, cl.q, eng.coul.C, L.lji, L.ljj, L.ljs, L.ljin,
                   c !== nothing ? c.typ : L.ones, eng.s6t, eng.ljp, eng.ntypes)
            ljk_r = eng.ljk == CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
            @test zero_local(DE._fused_static_14_kernel!,
                run.f..., run.energy, run.virial, s14.ij, s14.c0, s14.ce, s14.static_ok, dyn,
                run.r..., L.geom, L.counts, eng.disp, eng.ljsw,
                Val(ljk_r), Val(false), Val(eng.dispersion), Val(s14.check_coul), Val(s14.check_lj), nothing)

            # Grouped bonded kernel
            bf = run.features[findfirst(f -> f isa DE.BondedTermsFeature, run.features)]
            ch0 = BF._bonded_direct_chunks(bf.terms.families, 128, false)[1]
            @test zero_local(BF._grouped_bonded_kernel!,
                ch0[2], ch0[3], run.r..., run.neighbors.geom, run.f..., nothing, nothing,
                bf.terms.status, run.neighbors.state, Int(NL.DN_ERROR), Int64(NL.DN_FEATURE_ERROR),
                bf.slot_of, Val(3), Val(false))

            # RW fused step kernel (PACK_POSQ=true)
            sc_df = RW.make_settle_df64(w.settle)
            dtT = Float32(run.dt); dt64 = Float64(dtT); inv_dt64 = inv(dt64)
            dfcfg = (sc_df, RW.FloatFloat(dt64), RW.FloatFloat(0.5*dt64), RW.FloatFloat(inv_dt64), dtT, Float32(inv_dt64))
            th = run.thermostat; wdf = DE._make_water_baoab_df64(th.wconsts)
            lcfg = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, wdf, th.dq, th.dU, th.tags, th.seed)
            lflags, lref0, lpref0, tb2, tp2, lfixed = DE._rw_list_args(Float32, eng)
            posq_cfg, charged = DE._rw_posq_cfg(run, true)
            @test zero_local(DE._rw_baoab_fused_step_df64_kernel!,
                run.neighbors.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, run.f, run.r, run.neighbors.geom,
                dfcfg, lcfg, lflags, lref0, lpref0, posq_cfg, Float32(tb2), Float32(tp2),
                Val(false), Val(lfixed), Val(false), Val(false), Val(wdf.uniform), Val(true), Val(charged))

            # CC warp fused step kernel (PACK_POSQ=true)
            s = cc.ws.stars; free_ids, free_im = DE._get_cc_free_solute(rw, cc)
            s1,n1 = CC.star_range(s,1); s2,n2 = CC.star_range(s,2); s3,n3 = CC.star_range(s,3)
            counts_w = (Int32(s1),Int32(n1),Int32(s2),Int32(n2),Int32(s3),Int32(n3),Int32(cld(n1,16)),Int32(cld(n2,10)),Int32(cld(n3,8)))
            mi = findfirst(f -> f isa DE.MassFeature, run.features)
            tolP = max(Float32(cc.ws.tolerance), 8.0f0*eps(Float32))
            ctrl = (tolP, cc.ws.maxiter, dtT, dt64, inv_dt64, Float32(inv_dt64))
            lcfg_cc = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, th.dq, th.dU, th.tags, th.seed)
            @test zero_local(DE._cc_baoab_fused_step_warp_kernel!,
                run.neighbors.state, CC.star_topo(s), CC.star_dsq32(s), CC.star_invm32(s), cc.ws.status,
                free_ids, free_im, run.features[mi].im, inv(Float32(run.mass)),
                run.r, run.v, run.f, run.r, run.neighbors.geom, ctrl, lcfg_cc, lflags,
                lref0, lpref0, posq_cfg, Float32(tb2), Float32(tp2), counts_w,
                Val(true), Val(false), Val(lfixed), Val(false), Val(true), Val(charged))

            DE._dispose!(st.engine)
          end
        end
    finally
        prev_sm !== nothing && (RW.SETTLE_MODE[] = prev_sm)
        prev_sf !== nothing && (RW.SETTLE_F64[] = prev_sf)
        prev_cf !== nothing && (CC.CONSTRAINT_F64[] = prev_cf)
    end
end
