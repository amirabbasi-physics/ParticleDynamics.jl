# ==============================================================================
# Phase 1E-Final GPU Verification Suite:
#   Scatter-Into-BAOAB Fusion, Fast Sphere+AABB Prune & Hoisted Conditional KCopy
# ==============================================================================
module P1E2ScatterPruneGPUChecks

using Test, CUDA, LinearAlgebra, Random, StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine,
                        NeighborLists, Workflow

const SC = SimulationCore; const ES = Electrostatics; const CP = ClusterPairs
const BF = BondedForces; const RW = RigidWaterConstraints; const CC = ConstraintClusters
const DE = DeviceEngine; const NL = NeighborLists; const WF = Workflow

CUDA.allowscalar(false)

const _KB = 0.00831446261815324; const _KE = 138.93545764498226
const _BAR = 0.0602214076; const _COMP = 4.5e-5 / _BAR
const _OH = 0.1; const _HH = 0.1632993161855452

function _max_ulp(a::Vector{Float32}, b::Vector{Float32})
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
function _max_ulp(a::Vector{Float64}, b::Vector{Float64})
    mx = UInt64(0)
    @inbounds for i in eachindex(a, b)
        ua = reinterpret(UInt64, a[i]); ub = reinterpret(UInt64, b[i])
        ua == ub && continue
        ia = (ua & 0x8000000000000000) != 0 ? (0x8000000000000000 - (ua & 0x7fffffffffffffff)) : (ua + 0x8000000000000000)
        ib = (ub & 0x8000000000000000) != 0 ? (0x8000000000000000 - (ub & 0x7fffffffffffffff)) : (ub + 0x8000000000000000)
        d = ia >= ib ? (ia - ib) : (ib - ia)
        d > mx && (mx = d)
    end
    return Int(mx)
end

function _zero_local(fn, args...)
    ca = CUDA.cudaconvert.(args)
    ptx = sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
    k = @cuda launch=false fn(args...)
    return !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
end

function _skip_mesh_tune!(st)
    t = st.engine.tune
    if t !== nothing && !t.decided
        t.decided = true; t.high = false; t.alt = nothing; empty!(t.samples)
    end
    return nothing
end

function _attach_esp!(st, ::Type{T}, box, rc; exceptions=nothing) where {T}
    espec = WF.electrostatics_spec(ESP(coulomb_prefactor=_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2), T)
    emesh = ES.resolve_mesh(espec, box)
    espec_m = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier)
    exceptions === nothing ? SC.attach_electrostatics!(st, espec_m) : SC.attach_electrostatics!(st, espec_m; exceptions)
end

function _attach_baro!(st, baro::Symbol, kT::Float64, seed::UInt64; interval::Int=10)
    if baro === :cr
        cr = SC.StochasticCellRescalingState(st; pressure=1.0*_BAR, kT=kT, compressibility=_COMP, tau=1.0, seed)
        SC.attach_pressure_control!(st, cr; interval)
    else
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0*_BAR, temperature=kT, frequency=interval,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed)
        SC.attach_pressure_control!(st, mc)
    end
end

function _snapshot(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run; eng = run.cluster.eng; L = eng.list
    fields = [:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq]
    st.rx_unwrap !== nothing && append!(fields, [:rx_unwrap,:ry_unwrap,:rz_unwrap])
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in fields)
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
            fp=e.fingerprint, gbox=e.graph_box, nb_state=Array(run.neighbors.state),
            nb_geom=Array(run.neighbors.geom), cl_list=cl_list, cl_eng=cl_eng,
            bar_buf=bar_buf, mc_snap=mc_snap, cr_snap=cr_snap,
            b_order=(run.cluster.order === nothing ? nothing : Array(run.cluster.order)),
            b_perm=(run.cluster.perm === nothing ? nothing : Array(run.cluster.perm)),
            b_nsup=(run.cluster.nsup === nothing ? nothing : Array(run.cluster.nsup)))
end

function _restore!(st, snap)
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
    snap.b_order === nothing || copyto!(run.cluster.order, snap.b_order)
    snap.b_perm  === nothing || copyto!(run.cluster.perm,  snap.b_perm)
    snap.b_nsup  === nothing || copyto!(run.cluster.nsup,  snap.b_nsup)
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

function _build_water(::Type{T}; nx::Int=7, spacing::Float64=0.40, rc::Float64=0.70,
                      with_esp::Bool=true, unwrap::Bool=true, intervals=(20, 4),
                      settle_mode::Symbol=:df64, seed::Int=4101) where {T}
    rng = MersenneTwister(seed); L = nx * spacing; box = (L, L, L)
    θw = 2 * asin(_HH / (2 * _OH))
    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    waters = NTuple{3,Int}[]; exc = Tuple{Int32,Int32,Float64,Float64}[]; lj_exc = Tuple{Int,Int,Float64}[]
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        op = SVector(-0.5*L + (ix + 0.5)*spacing, -0.5*L + (iy + 0.5)*spacing, -0.5*L + (iz + 0.5)*spacing)
        u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector(randn(rng), randn(rng), randn(rng))))
        o = length(pos) + 1
        push!(pos, op, op + _OH*u, op + _OH*(cos(θw)*u + sin(θw)*p))
        append!(masses, [15.9994, 1.008, 1.008]); append!(types, Int32[1, 2, 2])
        append!(charges, with_esp ? [-0.8476, 0.4238, 0.4238] : [0.0, 0.0, 0.0])
        push!(waters, (o, o+1, o+2))
        for (a, b) in ((o, o+1), (o, o+2), (o+1, o+2))
            push!(exc, (Int32(a), Int32(b), 0.0, 0.0)); push!(lj_exc, (a, b, 0.0))
        end
    end
    N = length(pos); V0 = randn(rng, 3, N) .* sqrt.(_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(800),
        epsilon=T(0.65), sigma=T(0.316), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto), neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T[p[1] for p in pos]); copyto!(st.ry, T[p[2] for p in pos]); copyto!(st.rz, T[p[3] for p in pos])
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && (copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz))
    copyto!(st.typeid, types)
    sig = zeros(T, 2, 2); eps = zeros(T, 2, 2); rcm = fill(T(rc), 2, 2)
    sig[1, 1] = T(0.316557); eps[1, 1] = T(0.650629)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    intervals === nothing ? SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08) :
                            SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=intervals)
    with_esp ? _attach_esp!(st, T, box, rc; exceptions=exc) : SC.set_lj_exceptions!(st, lj_exc)
    SC.attach_rigid_water!(st, waters; oh=_OH, hh=_HH, tolerance=T(1e-5), maxiter=200, settle_mode=settle_mode)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    return st, (; masses, waters, box)
end

function _build_protein_cc(::Type{T}; nx::Int=6, spacing::Float64=0.42, rc::Float64=0.70,
                           unwrap::Bool=true, intervals=(20, 4), seed::Int=5201) where {T}
    rng = MersenneTwister(seed); L = nx * spacing; box = (L, L, L)
    θw = 2 * asin(_HH / (2 * _OH))
    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    star_cons = Tuple{Int32,Int32,Float64}[]; gen_cons = Tuple{Int32,Int32,Float64}[]
    coul_exc = Tuple{Int,Int,Float64}[]; lj_exc = Tuple{Int,Int,Float64}[]
    bond_terms = Tuple{Int32,Int32,Float64,Float64}[]

    # General cluster: 3-ring + 4-chain (exercises general.n > 0 G1..G5!)
    cA = SVector(-0.6, -0.4, 0.0); a1 = length(pos) + 1
    push!(pos, cA, cA + SVector(0.14, 0.0, 0.0), cA + SVector(0.07, 0.121, 0.0))
    append!(masses, [12.011, 14.007, 15.999]); append!(types, Int32[3, 3, 3])
    append!(charges, [0.15, -0.30, 0.15])
    for (u, v) in ((a1, a1+1), (a1+1, a1+2), (a1+2, a1))
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0))
    end
    cB = SVector(0.5, -0.4, 0.2); b1 = length(pos) + 1
    push!(pos, cB, cB + SVector(0.13, 0.04, 0.0), cB + SVector(0.25, -0.02, 0.05), cB + SVector(0.37, 0.05, 0.02))
    append!(masses, [12.011, 12.011, 14.007, 1.5]); append!(types, Int32[3, 3, 3, 4])
    append!(charges, [-0.10, 0.10, -0.20, 0.20])
    for (u, v) in ((b1, b1+1), (b1+1, b1+2), (b1+2, b1+3))
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0))
    end
    push!(coul_exc, (b1, b1+2, 0.0), (b1+1, b1+3, 0.0), (b1, b1+3, 0.8333333))
    push!(lj_exc,   (b1, b1+2, 0.0), (b1+1, b1+3, 0.0), (b1, b1+3, 0.5))

    # Stars k=1..4 + free solute atoms + harmonic bonds (exercises warp k=1..3 + star4 + free!)
    dirs = (normalize(SVector(1.0,1.0,1.0)), normalize(SVector(-1.0,-1.0,1.0)),
            normalize(SVector(-1.0,1.0,-1.0)), normalize(SVector(1.0,-1.0,-1.0)))
    for k in 1:4
        cc_p = SVector(-0.7 + 0.45 * (k - 1), 0.25, 0.45); ic = length(pos) + 1
        push!(pos, cc_p); push!(masses, 12.011); push!(charges, -0.12*k); push!(types, Int32(3))
        h_ids = Int[]
        for m in 1:k
            ih = length(pos) + 1
            push!(pos, cc_p + 0.109 * dirs[m]); push!(masses, 1.5); push!(charges, 0.12); push!(types, Int32(4))
            push!(h_ids, ih); push!(star_cons, (Int32(ic), Int32(ih), 0.109))
            push!(coul_exc, (ic, ih, 0.0)); push!(lj_exc, (ic, ih, 0.0))
        end
        for u in 1:k, v in (u+1):k; push!(coul_exc, (h_ids[u], h_ids[v], 0.0)); push!(lj_exc, (h_ids[u], h_ids[v], 0.0)); end
        ifree = length(pos) + 1
        push!(pos, cc_p + SVector(0.0, 0.15, 0.0)); push!(masses, 15.999); push!(charges, 0.0); push!(types, Int32(3))
        push!(bond_terms, (Int32(ic), Int32(ifree), 12000.0, 0.15))
        push!(coul_exc, (ic, ifree, 0.0)); push!(lj_exc, (ic, ifree, 0.0))
        for ih in h_ids; push!(coul_exc, (ih, ifree, 0.0)); push!(lj_exc, (ih, ifree, 0.0)); end
    end
    n_sol = length(pos); waters = NTuple{3,Int}[]
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        op = SVector(-0.5*L + (ix + 0.5)*spacing, -0.5*L + (iy + 0.5)*spacing, -0.5*L + (iz + 0.5)*spacing)
        any(s -> (d = op - pos[s]; d = SVector(d[1]-L*round(d[1]/L), d[2]-L*round(d[2]/L), d[3]-L*round(d[3]/L)); dot(d, d) < 0.35^2), 1:n_sol) && continue
        u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector(randn(rng), randn(rng), randn(rng))))
        o = length(pos) + 1
        push!(pos, op, op + _OH*u, op + _OH*(cos(θw)*u + sin(θw)*p))
        append!(masses, [15.9994, 1.008, 1.008]); append!(types, Int32[1, 2, 2])
        append!(charges, [-0.8476, 0.4238, 0.4238])
        push!(waters, (o, o+1, o+2))
        for (a, b) in ((o, o+1), (o, o+2), (o+1, o+2))
            push!(coul_exc, (a, b, 0.0)); push!(lj_exc, (a, b, 0.0))
        end
    end
    N = length(pos); V0 = randn(rng, 3, N) .* sqrt.(_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(800),
        epsilon=T(0.65), sigma=T(0.316), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=T.(charges),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto), neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T[p[1] for p in pos]); copyto!(st.ry, T[p[2] for p in pos]); copyto!(st.rz, T[p[3] for p in pos])
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && (copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz))
    copyto!(st.typeid, types)
    sig = zeros(T, 4, 4); eps = zeros(T, 4, 4); rcm = fill(T(rc), 4, 4)
    sig[1, 1] = T(0.316557); eps[1, 1] = T(0.650629); sig[3, 3] = T(0.340000); eps[3, 3] = T(0.450000)
    sig[1, 3] = sig[3, 1] = T(0.328279); eps[1, 3] = eps[3, 1] = T(0.541094)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=intervals)
    exc4 = Tuple{Int32,Int32,Float64,Float64}[(Int32(coul_exc[k][1]), Int32(coul_exc[k][2]), coul_exc[k][3], lj_exc[k][3]) for k in eachindex(coul_exc)]
    _attach_esp!(st, T, box, rc; exceptions=exc4)
    bp = Tuple{Int32,Int32}[(b[1], b[2]) for b in bond_terms]
    bfam = BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bp, collect(1:length(bp))),
        (CuArray(T[T(b[3]) for b in bond_terms]), CuArray(T[T(b[4]) for b in bond_terms])), T, 3; name=:bonds)
    SC.attach_bonded_terms!(st, BF.BondedTerms((bfam,), 3))
    SC.attach_rigid_water!(st, waters; oh=_OH, hh=_HH, tolerance=T(1e-5), maxiter=200)
    SC.attach_constraint_clusters!(st, vcat(star_cons, gen_cons); tolerance=(T === Float32 ? 1e-7 : 1e-13), maxiter=100, project_initial=true)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    return st, (; masses, waters, star_cons, gen_cons, box)
end

function _build_dry_lj(::Type{T}; nx::Int=8, spacing::Float64=0.42, rc::Float64=0.70,
                       with_bonded::Bool=false, with_cc::Bool=false, unwrap::Bool=true,
                       intervals=(20, 4), seed::Int=6301) where {T}
    rng = MersenneTwister(seed); L = nx * spacing; box = (L, L, L); N = nx^3
    rx = Vector{Float64}(undef, N); ry = Vector{Float64}(undef, N); rz = Vector{Float64}(undef, N); idx = 0
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        idx += 1
        rx[idx] = -0.5*L + (ix + 0.5)*spacing + 0.02*randn(rng)
        ry[idx] = -0.5*L + (iy + 0.5)*spacing + 0.02*randn(rng)
        rz[idx] = -0.5*L + (iz + 0.5)*spacing + 0.02*randn(rng)
    end
    masses = [iseven(i) ? 14.0 : 12.0 for i in 1:N]
    V0 = randn(rng, 3, N) .* sqrt.(_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(600),
        epsilon=T(0.55), sigma=T(0.34), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto), neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && (copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz))
    SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=intervals)
    if with_bonded
        bp = Tuple{Int32,Int32}[]; br = T[]
        for c in 0:(N ÷ 4 - 1), k in 1:3
            a = 4*c + k; b = a + 1
            dx = rx[b]-rx[a]; dx -= L*round(dx/L); dy = ry[b]-ry[a]; dy -= L*round(dy/L); dz = rz[b]-rz[a]; dz -= L*round(dz/L)
            push!(bp, (Int32(a), Int32(b))); push!(br, T(sqrt(dx*dx + dy*dy + dz*dz)))
        end
        bfam = BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bp, collect(1:length(bp))),
                               (CuArray(fill(T(800.0), length(bp))), CuArray(br)), T, 3; name=:poly)
        SC.attach_bonded_terms!(st, BF.BondedTerms((bfam,), 3))
    end
    if with_cc
        # Build stars (k=1..4) and a non-collinear 3-ring general cluster on disjoint lattice sites (no exclusions -> SCATTER == 2!)
        cons = Tuple{Int32,Int32,Float64}[]
        gid(ix, iy, iz) = ix*nx*nx + iy*nx + iz + 1
        dist_p(a, b) = (dx = rx[b]-rx[a]; dx -= L*round(dx/L); dy = ry[b]-ry[a]; dy -= L*round(dy/L); dz = rz[b]-rz[a]; dz -= L*round(dz/L); sqrt(dx*dx+dy*dy+dz*dz))
        for (c, nbrs) in (
            ((1, 1, 1), ((2, 1, 1),)),
            ((1, 4, 1), ((2, 4, 1), (1, 5, 1))),
            ((4, 1, 1), ((5, 1, 1), (4, 2, 1), (4, 1, 2))),
            ((4, 4, 1), ((5, 4, 1), (3, 4, 1), (4, 5, 1), (4, 4, 2))),
        )
            ic = gid(c...)
            for nb in nbrs
                ih = gid(nb...)
                push!(cons, (Int32(ic), Int32(ih), dist_p(ic, ih)))
            end
        end
        # General 3-ring (right triangle at iz=4, completely disjoint from stars at iz=1,2)
        g1, g2, g3 = gid(1, 1, 4), gid(2, 1, 4), gid(1, 2, 4)
        push!(cons, (Int32(g1), Int32(g2), dist_p(g1, g2)),
                    (Int32(g2), Int32(g3), dist_p(g2, g3)),
                    (Int32(g3), Int32(g1), dist_p(g3, g1)))
        SC.attach_constraint_clusters!(st, cons; tolerance=(T === Float32 ? 1e-6 : 1e-12), maxiter=100, project_initial=true)
        CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
        CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    end
    return st, (; masses, box)
end

_max_pbc_diff(a, b, L) = maximum(abs, (d = Float64.(a) .- Float64.(b); d .- Float64(L) .* round.(d ./ Float64(L))))

function _check_fused_scatter_0ulp!(st, scatter_mode::Int; pack_pq::Bool=false)
    T = eltype(st.rx)
    run = st.engine.run; b = run.cluster; eng = b.eng; fc = CP._slot_forces(eng)
    fc_buf = fc isa CuArray ? fc : fc.data
    has_rw = DE.rw_fast_path(run); cc = DE._cc_feature(run)
    snap0 = _snapshot(st)
    @test all(iszero, Array(fc))
    # Populate deterministic non-zero `fc` via pair pass on current coordinates
    CP._pack!(eng, run.r..., b.q, b.typ)
    CP.enqueue_pairs!(eng, false, Val(false))
    CUDA.synchronize()
    @test !all(iszero, Array(fc))
    fc_saved = Array(fc_buf)
    snap = _snapshot(st)

    function _run_step!(sc::Int)
        if has_rw && cc !== nothing
            DE.enqueue_rw_baoab_fused_step!(run; solute=false, pack_posq=pack_pq, scatter=sc)
            DE.enqueue_cc_baoab_fused_step!(run, cc; pack_posq=pack_pq, scatter=sc)
        elseif has_rw
            DE.enqueue_rw_baoab_fused_step!(run; solute=true, pack_posq=pack_pq, scatter=sc)
        elseif cc !== nothing
            DE.enqueue_cc_baoab_fused_step!(run, cc; pack_posq=pack_pq, scatter=sc)
        else
            DE.enqueue_dry_baoab_fused_step!(run; pack_posq=pack_pq, scatter=sc)
        end
        CUDA.synchronize()
    end

    # Path A: Scatter fused directly into inter-step BAOAB kernel(s)
    _run_step!(scatter_mode)
    @test all(iszero, Array(fc))
    rb = (Array(st.rx), Array(st.ry), Array(st.rz))
    vb = (Array(st.vx), Array(st.vy), Array(st.vz))
    ub = st.rx_unwrap === nothing ? nothing : (Array(st.rx_unwrap), Array(st.ry_unwrap), Array(st.rz_unwrap))
    dUb = Array(st.dU); dqb = Array(st.dq)

    # Path B: Separate `_scatter_kernel!` + unfused `scatter=0` BAOAB kernel(s)
    _restore!(st, snap)
    copyto!(fc_buf, fc_saved); CUDA.synchronize()
    DE._enqueue_scatter_only!(eng, run.r..., b.q, run.f..., run.energy, run.virial, false; add=(scatter_mode == 1))
    _run_step!(0)
    rr = (Array(st.rx), Array(st.ry), Array(st.rz))
    vr = (Array(st.vx), Array(st.vy), Array(st.vz))
    ur = st.rx_unwrap === nothing ? nothing : (Array(st.rx_unwrap), Array(st.ry_unwrap), Array(st.rz_unwrap))
    dUr = Array(st.dU); dqr = Array(st.dq)

    if T === Float32
        @test maximum(_max_ulp(rb[d], rr[d]) for d in 1:3) == 0
        @test maximum(_max_ulp(vb[d], vr[d]) for d in 1:3) == 0
        @test _max_ulp(dUb, dUr) == 0
        @test _max_ulp(dqb, dqr) == 0
        ub !== nothing && @test maximum(_max_ulp(ub[d], ur[d]) for d in 1:3) == 0
    else
        @test all(d -> rb[d] == rr[d], 1:3)
        @test all(d -> vb[d] == vr[d], 1:3)
        @test dUb == dUr
        @test dqb == dqr
        ub !== nothing && @test all(d -> ub[d] == ur[d], 1:3)
    end
    _restore!(st, snap0)
    fill!(fc_buf, zero(eltype(fc_buf))); CUDA.synchronize()
    return nothing
end

function _check_parity!(st, spec, dt, nsteps::Int; expected_scatter::Int, is_npt::Bool=false)
    T = eltype(st.rx)
    SC.step!(st, spec, dt; compute_energy=false)
    _skip_mesh_tune!(st)
    DE.synchronize_state!(st)
    @test DE._cluster_scatter_fuse_mode(st.engine.run, st.engine.run.cluster) == expected_scatter
    if expected_scatter != 0 && !is_npt
        _check_fused_scatter_0ulp!(st, expected_scatter; pack_pq=DE._can_fuse_posq(st.engine.run, st.engine.run.cluster))
    end
    snap = _snapshot(st)

    # Batched (scatter-fused when expected_scatter != 0)
    SC.step_many!(st, spec, dt, nsteps; compute_energy=false)
    DE.synchronize_state!(st)
    fc_b = Array(CP._slot_forces(st.engine.run.cluster.eng))
    @test all(iszero, fc_b)
    rb = (Array(st.rx), Array(st.ry), Array(st.rz))
    vb = (Array(st.vx), Array(st.vy), Array(st.vz))
    ub = st.rx_unwrap === nothing ? nothing : (Array(st.rx_unwrap), Array(st.ry_unwrap), Array(st.rz_unwrap))
    step_b = st.step; box_b = st.box3

    # Unfused single-step reference
    _restore!(st, snap)
    for _ in 1:nsteps
        SC.step!(st, spec, dt; compute_energy=false)
    end
    DE.synchronize_state!(st)
    rr = (Array(st.rx), Array(st.ry), Array(st.rz))
    vr = (Array(st.vx), Array(st.vy), Array(st.vz))
    ur = st.rx_unwrap === nothing ? nothing : (Array(st.rx_unwrap), Array(st.ry_unwrap), Array(st.rz_unwrap))

    @test step_b == st.step
    has_mesh = DE._has_mesh(st.engine.run.cluster)
    tol_b = T === Float32 ? 2e-5 : 1e-11
    @test all(d -> abs(Float64(box_b[d]) - Float64(st.box3[d])) < tol_b, 1:3)
    tol_r = T === Float32 ? (is_npt ? 2e-3 : (has_mesh ? 2e-4 : 1e-5)) : 1e-11
    tol_v = T === Float32 ? (is_npt ? 5e-2 : (has_mesh ? 5e-3 : 5e-4)) : 1e-10
    @test all(d -> _max_pbc_diff(rb[d], rr[d], st.box3[d]) < tol_r, 1:3)
    @test all(d -> maximum(abs, Float64.(vb[d]) .- Float64.(vr[d])) < tol_v, 1:3)
    if ub !== nothing
        @test all(d -> maximum(abs, Float64.(ub[d]) .- Float64.(ur[d])) < tol_r, 1:3)
    end
    return nothing
end

@testset "Phase 1E-Final: Scatter-Into-BAOAB Fusion, Fast Sphere+AABB Prune & KCopy" begin
    kT = _KB * 300.0

    @testset "1. Fast Sphere+AABB Prune Exactness (0 missed pairs, <=0.5% extra tiles)" begin
        # 1a. Dense water + partial clusters + kp = 1, 2, 4 (all boxes >= 3*rlist so F32-shift active)
        for (label, builder) in (
            ("water", () -> _build_water(Float32; nx=6, spacing=0.45, rc=0.70, seed=101)[1]),
            ("protein_cc_exc", () -> _build_protein_cc(Float32; nx=6, spacing=0.45, rc=0.70, seed=102)[1]),
            ("partial_N507", () -> begin
                rng = MersenneTwister(103); N = 507; L = 3.2f0
                st = SC.build_simulation(; N, box=(L, L, L), nonbonded=:lj, cutoff=0.70f0, skin=0.18f0,
                    epsilon=0.5f0, sigma=0.34f0, mass=12.0f0, dt=0.002f0, precision=:f32,
                    spatial_reorder=false, nonbonded_backend=:cluster)
                copyto!(st.rx, Float32.(rand(rng, N) .* L .- 0.5*L))
                copyto!(st.ry, Float32.(rand(rng, N) .* L .- 0.5*L))
                copyto!(st.rz, Float32.(rand(rng, N) .* L .- 0.5*L))
                SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08)
                st
            end),
            ("tiny_N13", () -> begin
                rng = MersenneTwister(104); N = 13; L = 2.8f0
                st = SC.build_simulation(; N, box=(L, L, L), nonbonded=:lj, cutoff=0.70f0, skin=0.18f0,
                    epsilon=0.5f0, sigma=0.34f0, mass=12.0f0, dt=0.002f0, precision=:f32,
                    spatial_reorder=false, nonbonded_backend=:cluster)
                copyto!(st.rx, Float32.(rand(rng, N) .* L .- 0.5*L))
                copyto!(st.ry, Float32.(rand(rng, N) .* L .- 0.5*L))
                copyto!(st.rz, Float32.(rand(rng, N) .* L .- 0.5*L))
                SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08)
                st
            end),
        )
            st = builder()
            SC.evaluate_forces_into_f!(st, false); CUDA.synchronize()
            eng_s = st.engine.run.cluster.eng
            @test CP._use_f32_shift_active(eng_s)
            exc8 = eng_s.exo === nothing ? nothing :
                   (eng_s.exlj === nothing ? (eng_s.exo, eng_s.exj, eng_s.exs) :
                                             (eng_s.exo, eng_s.exj, eng_s.exs, eng_s.exlj))
            eng = CP.ClusterPairEngine(Float32, length(st.rx), st.box3;
                                       rmax=eng_s.rmax, skin=eng_s.skin, prune_buffer=eng_s.prune_buffer,
                                       exceptions=exc8, lj_excluded=eng_s.lj_excluded, c_size=8)
            CP.update_list!(eng, st.rx, st.ry, st.rz, st.engine.run.cluster.q, st.engine.run.cluster.typ, st.box3)
            CUDA.synchronize()
            L = eng.list
            @test CP._use_f32_shift_active(eng)
            ne_o = Int(Array(L.counts)[CP.CL_NE])
            rp = Float32(eng.rmax + eng.prune_buffer)
            k_ex = CP._split_factor_prune(L.NSmax)
            off_arg = L.ranged_outer ? L.sc_off : L.scio
            len_arg = L.ranged_outer ? L.sc_len : L.scio
            vr = Val(L.ranged_outer); vt = Val(L.triclinic)
            @cuda threads=4*CP.SUPER blocks=L.NSmax * Int(k_ex) CP._prune_only_kernel_fast!(
                L.m8o, L.xs, L.ys, L.zs, L.qs, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks,
                L.counts, L.geom, rp^2, k_ex, Val(4), Val(k_ex != Int32(1)), vr, vt)
            CUDA.synchronize()
            m8_ref = Array(L.m8o)[1:2*ne_o]
            tot_ref = sum(count_ones, m8_ref)

            th, bl = CP._launch1(L.nslot)
            for kp in (1, 2, 4)
                kp_sh = Int32(trailing_zeros(kp))
                @cuda threads=th blocks=bl CP._update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CP.CLUSTER * L.NSmax), Int32(L.NSmax))
                @cuda threads=4*CP.SUPER blocks=(L.NSmax, kp) CP._prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                    off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts, L.geom, rp, kp_sh, Val(false), vr, vt)
                CUDA.synchronize()
                m8_got = Array(L.m8o)[1:2*ne_o]
                missed = sum(i -> count_ones(m8_ref[i] & ~m8_got[i]), 1:2*ne_o)
                extra  = sum(i -> count_ones(m8_got[i] & ~m8_ref[i]), 1:2*ne_o)
                @test missed == 0
                @test extra <= ceil(Int, 0.005 * max(tot_ref, 1))
            end
            DE._dispose!(st.engine)
        end
    end

    @testset "2. Scatter-Fused BAOAB 0-ULP Parity & all(iszero, fc)" begin
        # 2a. Water :df64 (baoab track_thermo=true + unwrap=true, and baoab_fast) and :f64
        for (fast_flag, mode) in ((false, :df64), (true, :df64), (true, :f64))
            st, meta = _build_water(Float32; nx=6, spacing=0.45, rc=0.70, unwrap=!fast_flag,
                                    intervals=(8, 4), settle_mode=mode, seed=2100 + Int(fast_flag))
            spec = fast_flag ?
                SC.baoab_fast(st; gamma=Float32.(1.0 .* meta.masses), temperature=Float32(kT), dt=0.002f0) :
                SC.baoab(st; gamma=Float32.(1.0 .* meta.masses), temperature=Float32(kT), dt=0.002f0)
            _check_parity!(st, spec, 0.002f0, 10; expected_scatter=1)
            # Direct unit check: non-zero fc is completely zeroed by a single scatter=1 fused BAOAB launch
            run = st.engine.run; fc = CP._slot_forces(run.cluster.eng)
            CP.enqueue_pairs!(run.cluster.eng, false, Val(false))
            CUDA.synchronize()
            @test !all(iszero, Array(fc))
            DE.enqueue_rw_baoab_fused_step!(run; solute=true, pack_posq=DE._can_fuse_posq(run, run.cluster), scatter=1)
            CUDA.synchronize()
            @test all(iszero, Array(fc))
            DE._dispose!(st.engine)
        end

        # 2b. Solvated Protein + CC (stars k=1..4 + general.n > 0 + bonded + Static14Table, track_thermo + unwrap)
        st_p, meta_p = _build_protein_cc(Float32; nx=6, spacing=0.45, rc=0.70, unwrap=true, intervals=(8, 4), seed=2301)
        spec_p = SC.baoab(st_p; gamma=Float32.(1.0 .* meta_p.masses), temperature=Float32(kT), dt=0.002f0)
        _check_parity!(st_p, spec_p, 0.002f0, 10; expected_scatter=1)
        DE._dispose!(st_p.engine)

        # 2c. Dry :cluster pure-pair (SCATTER == 2 REPLACE mode): baoab_fast, dry+CC (stars+general), and dry+bonded (SCATTER == 1 ADD mode)
        for (with_b, with_cc, exp_sc) in (
            (false, false, 2),
            (false, true,  2),
            (true,  false, 1),
        )
            st_d, meta_d = _build_dry_lj(Float32; nx=7, spacing=0.42, rc=0.70, with_bonded=with_b, with_cc=with_cc,
                unwrap=false, intervals=(8, 4), seed=2400 + exp_sc + Int(with_cc))
            spec_d = SC.baoab_fast(st_d; gamma=Float32.(1.0 .* meta_d.masses), temperature=Float32(kT), dt=0.002f0)
            _check_parity!(st_d, spec_d, 0.002f0, 10; expected_scatter=exp_sc)
            DE._dispose!(st_d.engine)
        end

        # 2d. NPT Super-Batch: DeviceCRescale & MonteCarloBarostat (full super-batch crossing prune/build/baro events)
        for baro in (:cr, :mc)
            st_n, meta_n = _build_water(Float32; nx=6, spacing=0.45, rc=0.70, unwrap=false, intervals=(8, 4), seed=2501)
            _attach_baro!(st_n, baro, kT, UInt64(9901); interval=4)
            spec_n = SC.baoab_fast(st_n; gamma=Float32.(1.0 .* meta_n.masses), temperature=Float32(kT), dt=0.002f0)
            SC.step_many!(st_n, spec_n, 0.002f0, 10; compute_energy=false)
            DE.synchronize_state!(st_n)
            @test DE._cluster_scatter_fuse_mode(st_n.engine.run, st_n.engine.run.cluster) == 1
            @test st_n.step == 10
            @test all(iszero, Array(CP._slot_forces(st_n.engine.run.cluster.eng)))
            @test all(isfinite, Array(st_n.rx)) && all(isfinite, Array(st_n.vx))
            DE._dispose!(st_n.engine)
        end

        # 2e. mesh_parallel = false fallback (SCATTER == 0)
        DE.with_engine_config(; mesh_parallel=false) do
            st_np, meta_np = _build_water(Float32; nx=6, spacing=0.45, rc=0.70, unwrap=false, intervals=(8, 4), seed=2601)
            spec_np = SC.baoab_fast(st_np; gamma=Float32.(1.0 .* meta_np.masses), temperature=Float32(kT), dt=0.002f0)
            _check_parity!(st_np, spec_np, 0.002f0, 10; expected_scatter=0)
            DE._dispose!(st_np.engine)
        end
    end

    @testset "3. Fixed64 Non-Finite & Overflow Latching Under Scatter-Fused BAOAB" begin
        # 3a. Non-finite (r = 1e-4 -> Inf32 pair force -> CL_ERR_FIXED64_NONFINITE):
        # Fused BAOAB scatter MUST propagate NaN (NOT 0.0!), zero fc, and latch flags/error!
        st_nf, meta_nf = _build_dry_lj(Float32; nx=6, spacing=0.45, rc=0.70, with_bonded=false, unwrap=false, intervals=(20, 4), seed=3101)
        spec_nf = SC.baoab_fast(st_nf; gamma=Float32.(1.0 .* meta_nf.masses), temperature=Float32(kT), dt=0.002f0)
        SC.step!(st_nf, spec_nf, 0.002f0; compute_energy=false)
        DE.synchronize_state!(st_nf)
        run = st_nf.engine.run; eng = run.cluster.eng; L = eng.list
        # Place atom 2 within 1e-4 of atom 1 so (1/r)^12 overflows Float32 -> Inf -> CL_ERR_FIXED64_NONFINITE
        rx_h = Array(st_nf.rx); ry_h = Array(st_nf.ry); rz_h = Array(st_nf.rz)
        rx_h[2] = rx_h[1] + 1.0f-4; ry_h[2] = ry_h[1]; rz_h[2] = rz_h[1]
        copyto!(st_nf.rx, rx_h); copyto!(st_nf.ry, ry_h); copyto!(st_nf.rz, rz_h)
        CP._pack_coords!(eng, run.r..., nothing)
        CP.enqueue_pairs!(eng, false, Val(false))
        CUDA.synchronize()
        @test Array(L.counts)[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE
        fill!(L.flags, UInt32(0))
        DE.enqueue_dry_baoab_fused_step!(run; pack_posq=true, scatter=2)
        CUDA.synchronize()
        @test all(iszero, Array(CP._slot_forces(eng)))
        @test any(isnan, Array(st_nf.rx))
        @test !isfinite(reinterpret(Float32, Array(L.flags)[1]))
        @test !isfinite(reinterpret(Float32, Array(L.flags)[2]))
        DE._dispose!(st_nf.engine)

        # 3b. Finite overflow (r = 0.05 -> clamped Int64, CL_ERR_FIXED64_OVERFLOW):
        # Fused BAOAB keeps finite velocities/positions and zeroes fc cleanly!
        st_ov, meta_ov = _build_dry_lj(Float32; nx=6, spacing=0.45, rc=0.70, with_bonded=false, unwrap=false, intervals=(20, 4), seed=3102)
        spec_ov = SC.baoab_fast(st_ov; gamma=Float32.(1.0 .* meta_ov.masses), temperature=Float32(kT), dt=0.002f0)
        SC.step!(st_ov, spec_ov, 0.002f0; compute_energy=false)
        DE.synchronize_state!(st_ov)
        run_ov = st_ov.engine.run; eng_ov = run_ov.cluster.eng; L_ov = eng_ov.list
        rx_h = Array(st_ov.rx); ry_h = Array(st_ov.ry); rz_h = Array(st_ov.rz)
        rx_h[2] = rx_h[1] + 0.05f0; ry_h[2] = ry_h[1]; rz_h[2] = rz_h[1]
        copyto!(st_ov.rx, rx_h); copyto!(st_ov.ry, ry_h); copyto!(st_ov.rz, rz_h)
        CP._pack_coords!(eng_ov, run_ov.r..., nothing)
        CP.enqueue_pairs!(eng_ov, false, Val(false))
        CUDA.synchronize()
        @test Array(L_ov.counts)[CP.CL_ERR] == CP.CL_ERR_FIXED64_OVERFLOW
        DE.enqueue_dry_baoab_fused_step!(run_ov; pack_posq=true, scatter=2)
        CUDA.synchronize()
        @test all(iszero, Array(CP._slot_forces(eng_ov)))
        @test all(isfinite, Array(st_ov.rx))
        DE._dispose!(st_ov.engine)
    end

    @testset "4. Hoisted Conditional _kcopy_mesh_order_perm! on :prune Emergency Rebuild" begin
        st, meta = _build_water(Float32; nx=6, spacing=0.38, rc=0.70, unwrap=false, intervals=(20, 4), seed=4109)
        spec = SC.baoab_fast(st; gamma=Float32.(1.0 .* meta.masses), temperature=Float32(kT), dt=0.002f0)
        SC.step!(st, spec, 0.002f0; compute_energy=false)
        _skip_mesh_tune!(st)
        DE.synchronize_state!(st)
        e = st.engine; b = e.run.cluster; eng = b.eng; L = eng.list
        @test e.prune !== nothing
        # Perturb water molecules slightly & request emergency build right before launching `e.prune`
        rx_h = Array(st.rx); copyto!(st.rx, Float32.(mod.(rx_h .+ 0.35f0 .+ 0.5f0*st.box3[1], st.box3[1]) .- 0.5f0*st.box3[1]))
        CP.request_build!(L)
        CUDA.launch(e.prune)
        CUDA.synchronize()
        @test Array(L.counts)[CP.CL_BUILD] == Int32(1)
        @test Array(b.order) == Array(CP.mesh_order(eng))
        @test Array(b.perm)  == Array(CP.mesh_perm(eng))
        @test only(Array(b.nsup)) == Array(L.counts)[CP.mesh_nsup_src(eng)[2]]
        DE._dispose!(st.engine)
    end

    @testset "5. Zero PTX .local Spills Across All Modified Prune & Scatter-Fused BAOAB Kernels" begin
        st_p, meta_p = _build_protein_cc(Float32; nx=6, spacing=0.45, rc=0.70, unwrap=false, intervals=(20, 4), seed=5501)
        spec_p = SC.baoab_fast(st_p; gamma=Float32.(1.0 .* meta_p.masses), temperature=Float32(kT), dt=0.002f0)
        SC.step!(st_p, spec_p, 0.002f0; compute_energy=false)
        DE.synchronize_state!(st_p)
        rp = st_p.engine.run; eng = rp.cluster.eng; L = eng.list
        rw = DE._rw_feature(rp); w = rw.ws; cc = DE._cc_feature(rp); cws = cc.ws; s = cws.stars; g = cws.general
        th = rp.thermostat
        lflags, lref0, lpref0, tb2, tp2, lfixed = DE._rw_list_args(Float32, eng)
        pq_c, ch_c = DE._rw_posq_cfg(rp, true)
        dtT = Float32(rp.dt); dt64 = Float64(dtT); inv_dt64 = inv(dt64)
        sc_df = RW.make_settle_df64(w.settle)
        dfcfg = (sc_df, RW.FloatFloat(dt64), RW.FloatFloat(0.5*dt64), RW.FloatFloat(inv_dt64), dtT, Float32(inv_dt64))
        wdf = DE._make_water_baoab_df64(th.wconsts)
        lcfg = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, wdf, th.dq, th.dU, th.tags, th.seed)
        lcfg_cc = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, th.dq, th.dU, th.tags, th.seed)
        mi = findfirst(f -> f isa DE.MassFeature, rp.features)
        im_arr = rp.features[mi].im; scalar_im = inv(Float32(rp.mass))

        # Prune kernels (both C_8 & C_4)
        @test _zero_local(CP._update_bbox_f32_kernel!, L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CP.CLUSTER * L.NSmax), Int32(L.NSmax))
        @test _zero_local(CP._prune_aabb_f32_kernel!, L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                          L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks, L.counts, L.geom,
                          Float32(eng.rmax + eng.prune_buffer), Int32(0), Val(false), Val(true), Val(false))
        @test _zero_local(CP._prune_aabb_c4_kernel!, L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                          L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks16, L.counts, L.geom,
                          Float32(eng.rmax + eng.prune_buffer), Int32(0), Val(true), Val(false))

        # Scatter-fused BAOAB kernels (SCATTER = 0, 1, 2 at peak register pressure PACK_POSQ=true)
        s1,n1 = CC.star_range(s,1); s2,n2 = CC.star_range(s,2); s3,n3 = CC.star_range(s,3); s4,n4 = CC.star_range(s,4)
        counts_w = (Int32(s1),Int32(n1),Int32(s2),Int32(n2),Int32(s3),Int32(n3),Int32(cld(n1,16)),Int32(cld(n2,10)),Int32(cld(n3,8)))
        free_ids, free_im = DE._get_cc_free_solute(rw, cc)
        tolP = max(Float32(cws.tolerance), 8.0f0*eps(Float32))
        ctrl = (tolP, cws.maxiter, dtT, dt64, inv_dt64, Float32(inv_dt64))
        for sc_m in (0, 1, 2)
            f_arg = sc_m == 0 ? DE._rw_scatter_force_arg(rp, Val(0)) :
                    (sc_m == 1 ? DE._rw_scatter_force_arg(rp, Val(1)) : DE._rw_scatter_force_arg(rp, Val(2)))
            sc_m != 2 && @test _zero_local(DE._rw_baoab_fused_step_df64_kernel!,
                rp.neighbors.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, rp.r, rp.v, f_arg, rp.r, rp.neighbors.geom,
                dfcfg, lcfg, lflags, lref0, lpref0, pq_c, Float32(tb2), Float32(tp2),
                Val(false), Val(lfixed), Val(true), Val(false), Val(wdf.uniform), Val(true), Val(ch_c))
            @test _zero_local(DE._cc_baoab_fused_step_warp_kernel!,
                rp.neighbors.state, CC.star_topo(s), CC.star_dsq32(s), CC.star_invm32(s), cws.status,
                free_ids, free_im, im_arr, scalar_im, rp.r, rp.v, f_arg, rp.r, rp.neighbors.geom,
                ctrl, lcfg_cc, lflags, lref0, lpref0, pq_c, Float32(tb2), Float32(tp2), counts_w,
                Val(true), Val(false), Val(lfixed), Val(false), Val(true), Val(ch_c))
            @test _zero_local(DE._cc_baoab_fused_star4_kernel!,
                rp.neighbors.state, CC.star_topo(s), CC.star_dsq32(s), CC.star_invm32(s), cws.status,
                im_arr, scalar_im, rp.r, rp.v, f_arg, rp.r, rp.neighbors.geom,
                ctrl, lcfg_cc, lflags, lref0, lpref0, pq_c, Float32(tb2), Float32(tp2), Int32(s4), Int32(n4),
                Val(false), Val(false), Val(true), Val(false), Val(lfixed), Val(false), Val(true), Val(ch_c))
            @test _zero_local(DE._dry_baoab_fused_step_kernel!,
                rp.neighbors.state, im_arr, scalar_im, rp.r, rp.v, f_arg, rp.r, rp.neighbors.geom,
                dtT, inv(dtT), lcfg_cc, lflags, lref0, lpref0, pq_c, Float32(tb2), Float32(tp2),
                Val(true), Val(false), Val(lfixed), Val(false), Val(true), Val(ch_c))
            @test _zero_local(DE._cc_general_kick_save_kernel!,
                g.atoms, CC.gen_refs(g), im_arr, scalar_im, rp.r, rp.v, f_arg, dtT,
                Val(false), Val(true), Val(false))
        end
        DE._dispose!(st_p.engine)
    end
end

end # module
