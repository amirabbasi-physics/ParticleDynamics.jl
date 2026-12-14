# ==============================================================================
# Phase 1D+1E GPU Verification Suite:
#   Solute General-Constraint (`general.n > 0`) & Dry-System (`rw === nothing`)
#   Fused Inter-Step BAOAB + `FUSED_POSQ` Unlock
# ==============================================================================

using Test, CUDA, LinearAlgebra, Random, StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine,
                        NeighborLists, Workflow, Filters

const SC = SimulationCore; const ES = Electrostatics; const CP = ClusterPairs
const BF = BondedForces; const RW = RigidWaterConstraints; const CC = ConstraintClusters
const DE = DeviceEngine; const NL = NeighborLists; const WF = Workflow

const _P1_KB = 0.00831446261815324; const _P1_KE = 138.93545764498226
const _P1_BAR = 0.0602214076; const _P1_COMP = 4.5e-5 / _P1_BAR
const _P1_OH = 0.1; const _P1_HH = 0.1632993161855452

function _p1_max_ulp(a::Vector{Float32}, b::Vector{Float32})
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
function _p1_max_ulp(a::Vector{Float64}, b::Vector{Float64})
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

_p1_max_pbc_diff(a, b, L) = maximum(abs, (d = Float64.(a) .- Float64.(b); d .- Float64(L) .* round.(d ./ Float64(L))))

function _p1_skip_mesh_tune!(st)
    t = st.engine.tune
    if t !== nothing && !t.decided
        t.decided = true; t.high = false; t.alt = nothing; empty!(t.samples)
    end
    return nothing
end

function _p1_check_posq_exact(eng, r, q)
    L = eng.list
    sup = CP.list_c_size(eng) == 4 ? CP.SUPER_C4 : CP.SUPER
    n_live = min(length(L.posq), Int(Array(L.counts)[CP.CL_NS]) * sup)
    pq_got = Array(L.posq)
    CP._pack_coords!(eng, r..., q); CUDA.synchronize(); pq_ref = Array(L.posq)
    return all(i -> (isnan(pq_got[i][1]) && isnan(pq_ref[i][1]) && pq_got[i][4] == pq_ref[i][4]) ||
                    (pq_got[i] == pq_ref[i]), 1:n_live)
end

function _p1_max_constraint_err(st, waters, star_cons, gen_cons)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    box = Float64.(st.box3); mic(d, L) = d - L * round(d / L)
    dist(i, j) = sqrt(mic(rx[j] - rx[i], box[1])^2 + mic(ry[j] - ry[i], box[2])^2 + mic(rz[j] - rz[i], box[3])^2)
    doh = 0.0; dhh = 0.0; dstar = 0.0; dgen = 0.0
    for (o, h1, h2) in waters
        doh = max(doh, abs(dist(o, h1) - _P1_OH), abs(dist(o, h2) - _P1_OH))
        dhh = max(dhh, abs(dist(h1, h2) - _P1_HH))
    end
    for (a, b, r0) in star_cons; dstar = max(dstar, abs(dist(Int(a), Int(b)) - r0)); end
    for (a, b, r0) in gen_cons;  dgen  = max(dgen,  abs(dist(Int(a), Int(b)) - r0)); end
    return doh, dhh, dstar, dgen
end

function _p1_attach_esp!(st, ::Type{T}, box, rc; exceptions=nothing) where {T}
    espec = WF.electrostatics_spec(ESP(coulomb_prefactor=_P1_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2), T)
    emesh = ES.resolve_mesh(espec, box)
    espec_m = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier)
    exceptions === nothing ? SC.attach_electrostatics!(st, espec_m) : SC.attach_electrostatics!(st, espec_m; exceptions)
end

function _p1_attach_baro!(st, baro::Symbol, kT::Float64, seed::UInt64; interval::Int=10)
    if baro === :cr
        cr = SC.StochasticCellRescalingState(st; pressure=1.0*_P1_BAR, kT=kT, compressibility=_P1_COMP, tau=1.0, seed)
        SC.attach_pressure_control!(st, cr; interval)
    else
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0*_P1_BAR, temperature=kT, frequency=interval,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed)
        SC.attach_pressure_control!(st, mc)
    end
end

function _p1_snapshot(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run; eng = run.cluster.eng; L = eng.list
    fields = [:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq]
    st.rx_unwrap !== nothing && append!(fields, [:rx_unwrap,:ry_unwrap,:rz_unwrap])
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in fields)
    cb = run.cluster
    cl_list = Dict{Symbol,Any}(f => Array(getfield(L, f)) for f in fieldnames(typeof(L)) if getfield(L, f) isa CuArray)
    cl_eng  = Dict{Symbol,Any}(f => Array(getfield(eng, f)) for f in fieldnames(typeof(eng)) if getfield(eng, f) isa CuArray)
    cb_order = cb.order === nothing ? nothing : Array(cb.order)
    cb_perm  = cb.perm  === nothing ? nothing : Array(cb.perm)
    cb_nsup  = cb.nsup  === nothing ? nothing : Array(cb.nsup)
    bar_buf = cb.barostat === nothing ? nothing : Array(cb.barostat.buf)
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
            cb_order=cb_order, cb_perm=cb_perm, cb_nsup=cb_nsup,
            bar_buf=bar_buf, mc_snap=mc_snap, cr_snap=cr_snap)
end

function _p1_restore!(st, snap)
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
    cb = run.cluster
    snap.cb_order === nothing || copyto!(cb.order, snap.cb_order)
    snap.cb_perm  === nothing || copyto!(cb.perm,  snap.cb_perm)
    snap.cb_nsup  === nothing || copyto!(cb.nsup,  snap.cb_nsup)
    snap.bar_buf === nothing || copyto!(cb.barostat.buf, snap.bar_buf)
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

function _build_solvated_general_system(::Type{T}; nx::Int=7, spacing::Float64=0.42, rc::Float64=0.70,
                                        with_esp::Bool=true, with_bonded::Bool=true,
                                        include_stars::Bool=true, include_k4::Bool=true,
                                        unwrap::Bool=false, intervals=(20, 4), seed::Int=9101) where {T}
    rng = MersenneTwister(seed)
    L = nx * spacing; box = (L, L, L); θw = 2 * asin(_P1_HH / (2 * _P1_OH))
    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    star_cons = Tuple{Int32,Int32,Float64}[]; gen_cons = Tuple{Int32,Int32,Float64}[]
    coul_exc = Tuple{Int,Int,Float64}[]; lj_exc = Tuple{Int,Int,Float64}[]
    bond_terms = Tuple{Int32,Int32,Float64,Float64}[]; angle_terms = Tuple{Int32,Int32,Int32,Float64,Float64}[]

    # General cluster A: 3-atom rigid ring (cycle => general)
    cA = SVector(-0.7, -0.5, 0.0); r_tri = 0.14; a1 = length(pos) + 1
    push!(pos, cA, cA + SVector(r_tri, 0.0, 0.0), cA + SVector(0.5*r_tri, 0.5*sqrt(3.0)*r_tri, 0.0))
    append!(masses, [12.011, 14.007, 15.999]); append!(types, Int32[3, 3, 3])
    append!(charges, with_esp ? [0.15, -0.30, 0.15] : [0.0, 0.0, 0.0])
    for (u, v) in ((a1, a1+1), (a1+1, a1+2), (a1+2, a1))
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0))
    end
    # General cluster B: 4-atom coupled chain (non-star => general)
    cB = SVector(0.6, -0.5, 0.2); b1 = length(pos) + 1
    push!(pos, cB, cB + SVector(0.13, 0.04, 0.0), cB + SVector(0.25, -0.02, 0.05), cB + SVector(0.37, 0.05, 0.02))
    append!(masses, [12.011, 12.011, 14.007, 1.5]); append!(types, Int32[3, 3, 3, 4])
    append!(charges, with_esp ? [-0.10, 0.10, -0.20, 0.20] : [0.0, 0.0, 0.0, 0.0])
    for (u, v) in ((b1, b1+1), (b1+1, b1+2), (b1+2, b1+3))
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0))
    end
    push!(coul_exc, (b1, b1+2, 0.0), (b1+1, b1+3, 0.0), (b1, b1+3, 0.8333333))
    push!(lj_exc,   (b1, b1+2, 0.0), (b1+1, b1+3, 0.0), (b1, b1+3, 0.5))
    push!(angle_terms, (Int32(b1), Int32(b1+1), Int32(b1+2), 200.0,
        acos(clamp(dot(normalize(pos[b1]-pos[b1+1]), normalize(pos[b1+2]-pos[b1+1])), -1.0, 1.0))))
    # General cluster C: 4-atom ring + exocyclic H (5 atoms, 5 edges => general)
    cC = SVector(0.0, 0.65, -0.35); g1 = length(pos) + 1
    push!(pos, cC, cC + SVector(0.14, 0.0, 0.0), cC + SVector(0.14, 0.14, 0.02),
               cC + SVector(0.0, 0.14, 0.02), cC + SVector(-0.08, -0.07, 0.03))
    append!(masses, [12.011, 12.011, 12.011, 14.007, 1.5]); append!(types, Int32[3, 3, 3, 3, 4])
    append!(charges, with_esp ? [-0.15, 0.05, 0.05, -0.10, 0.15] : [0.0, 0.0, 0.0, 0.0, 0.0])
    for (u, v) in ((g1, g1+1), (g1+1, g1+2), (g1+2, g1+3), (g1+3, g1), (g1, g1+4))
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
    end
    for u in g1:(g1+4), v in (u+1):(g1+4); push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0)); end

    # Optional star clusters (k=1..4) + free solute atoms + bonds
    if include_stars
        dirs = (normalize(SVector(1.0,1.0,1.0)), normalize(SVector(-1.0,-1.0,1.0)),
                normalize(SVector(-1.0,1.0,-1.0)), normalize(SVector(1.0,-1.0,-1.0)))
        ks = include_k4 ? (1, 2, 3, 4) : (1, 2, 3); prev_c = 0
        for (idx_s, k) in enumerate(ks)
            cc_p = SVector(-0.8 + 0.50 * (idx_s - 1), 0.15, 0.55); ic = length(pos) + 1
            push!(pos, cc_p); push!(masses, 12.011); push!(charges, with_esp ? -0.12*k : 0.0); push!(types, Int32(3))
            h_ids = Int[]
            for m in 1:k
                ih = length(pos) + 1
                push!(pos, cc_p + 0.109 * dirs[m]); push!(masses, 1.5); push!(charges, with_esp ? 0.12 : 0.0); push!(types, Int32(4))
                push!(h_ids, ih); push!(star_cons, (Int32(ic), Int32(ih), 0.109))
                push!(coul_exc, (ic, ih, 0.0)); push!(lj_exc, (ic, ih, 0.0))
            end
            for u in 1:k, v in (u+1):k; push!(coul_exc, (h_ids[u], h_ids[v], 0.0)); push!(lj_exc, (h_ids[u], h_ids[v], 0.0)); end
            ifree = length(pos) + 1
            push!(pos, cc_p + SVector(0.0, 0.15, 0.0)); push!(masses, 15.999); push!(charges, 0.0); push!(types, Int32(3))
            push!(bond_terms, (Int32(ic), Int32(ifree), 15000.0, 0.15))
            push!(coul_exc, (ic, ifree, 0.0)); push!(lj_exc, (ic, ifree, 0.0))
            for ih in h_ids; push!(coul_exc, (ih, ifree, 0.0)); push!(lj_exc, (ih, ifree, 0.0)); end
            prev_c > 0 && push!(bond_terms, (Int32(prev_c), Int32(ic), 8000.0, norm(pos[ic] - pos[prev_c])))
            prev_c = ic
        end
    end
    n_solute = length(pos); waters = NTuple{3,Int}[]
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        op = SVector(-0.5*L + (ix + 0.5)*spacing, -0.5*L + (iy + 0.5)*spacing, -0.5*L + (iz + 0.5)*spacing)
        any(s -> (d = op - pos[s]; d = SVector(d[1]-L*round(d[1]/L), d[2]-L*round(d[2]/L), d[3]-L*round(d[3]/L)); dot(d, d) < 0.36^2), 1:n_solute) && continue
        u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector(randn(rng), randn(rng), randn(rng))))
        o = length(pos) + 1
        push!(pos, op, op + _P1_OH*u, op + _P1_OH*(cos(θw)*u + sin(θw)*p))
        append!(masses, [15.9994, 1.008, 1.008]); append!(types, Int32[1, 2, 2])
        append!(charges, with_esp ? [-0.8476, 0.4238, 0.4238] : [0.0, 0.0, 0.0])
        push!(waters, (o, o+1, o+2))
        push!(coul_exc, (o, o+1, 0.0), (o, o+2, 0.0), (o+1, o+2, 0.0))
        push!(lj_exc,   (o, o+1, 0.0), (o, o+2, 0.0), (o+1, o+2, 0.0))
    end

    N = length(pos); V0 = randn(rng, 3, N) .* sqrt.(_P1_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(800),
        epsilon=T(0.65), sigma=T(0.316), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=(with_esp ? T.(charges) : nothing),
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
    intervals === nothing ? SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08) :
                            SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=intervals)
    if with_esp
        exc4 = Tuple{Int32,Int32,Float64,Float64}[(Int32(coul_exc[k][1]), Int32(coul_exc[k][2]), coul_exc[k][3], lj_exc[k][3]) for k in eachindex(coul_exc)]
        _p1_attach_esp!(st, T, box, rc; exceptions=exc4)
    else
        SC.set_lj_exceptions!(st, lj_exc)
    end
    if with_bonded && (!isempty(bond_terms) || !isempty(angle_terms))
        fams = Any[]
        if !isempty(bond_terms)
            bp = Tuple{Int32,Int32}[(b[1], b[2]) for b in bond_terms]
            push!(fams, BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bp, collect(1:length(bp))),
                (CuArray(T[T(b[3]) for b in bond_terms]), CuArray(T[T(b[4]) for b in bond_terms])), T, 3; name=:bonds))
        end
        if !isempty(angle_terms)
            ap = Tuple{Int32,Int32,Int32}[(a[1], a[2], a[3]) for a in angle_terms]
            push!(fams, BF.BondedFamily(BF.HarmonicAngleKind(), BF.build_interaction_table(N, ap, collect(1:length(ap))),
                (CuArray(T[T(a[4]) for a in angle_terms]), CuArray(T[T(a[5]) for a in angle_terms])), T, 3; name=:angles))
        end
        SC.attach_bonded_terms!(st, BF.BondedTerms(Tuple(fams), 3))
    end
    SC.attach_rigid_water!(st, waters; oh=_P1_OH, hh=_P1_HH, tolerance=T(1e-5), maxiter=200)
    SC.attach_constraint_clusters!(st, vcat(star_cons, gen_cons); tolerance=(T === Float32 ? 1e-7 : 1e-13), maxiter=100, project_initial=true)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    return st, (; masses, waters, star_cons, gen_cons, box)
end

function _build_dry_unconstrained(::Type{T}; nx::Int=8, spacing::Float64=0.42, rc::Float64=0.70,
                                  per_mass::Bool=true, with_esp::Bool=false, with_bonded::Bool=true,
                                  unwrap::Bool=false, intervals=(20, 4), seed::Int=7301) where {T}
    rng = MersenneTwister(seed); L = nx * spacing; box = (L, L, L); N = nx^3
    rx = Vector{Float64}(undef, N); ry = Vector{Float64}(undef, N); rz = Vector{Float64}(undef, N); idx = 0
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        idx += 1
        rx[idx] = -0.5*L + (ix + 0.5)*spacing + 0.02*randn(rng)
        ry[idx] = -0.5*L + (iy + 0.5)*spacing + 0.02*randn(rng)
        rz[idx] = -0.5*L + (iz + 0.5)*spacing + 0.02*randn(rng)
    end
    masses = per_mass ? [iseven(i) ? 14.0 : 12.0 for i in 1:N] : fill(12.0, N)
    charges = with_esp ? [iseven(i) ? 0.35 : -0.35 for i in 1:N] : nothing
    V0 = randn(rng, 3, N) .* sqrt.(_P1_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(600),
        epsilon=T(0.55), sigma=T(0.34), mass=(per_mass ? T.(masses) : T(12.0)), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=(charges === nothing ? nothing : T.(charges)),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto), neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && (copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz))
    intervals === nothing ? SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08) :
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
    with_esp && _p1_attach_esp!(st, T, box, rc)
    return st, (; masses, box)
end

function _build_dry_constrained(::Type{T}; n_mol::Int=64, spacing::Float64=0.62, rc::Float64=0.70,
                                general_only::Bool=false, with_esp::Bool=false, unwrap::Bool=false,
                                intervals=(20, 4), seed::Int=8401) where {T}
    rng = MersenneTwister(seed); nx = ceil(Int, cbrt(n_mol)); L = max(nx * spacing, 3.2); box = (L, L, L)
    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    star_cons = Tuple{Int32,Int32,Float64}[]; gen_cons = Tuple{Int32,Int32,Float64}[]; exc = Tuple{Int,Int,Float64}[]
    dirs = (normalize(SVector(1.0,1.0,1.0)), normalize(SVector(-1.0,-1.0,1.0)),
            normalize(SVector(-1.0,1.0,-1.0)), normalize(SVector(1.0,-1.0,-1.0)))
    m_idx = 0
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        m_idx >= n_mol && break; m_idx += 1
        c = SVector(-0.5*L + (ix + 0.5)*(L/nx), -0.5*L + (iy + 0.5)*(L/nx), -0.5*L + (iz + 0.5)*(L/nx))
        kind = general_only ? (iseven(m_idx) ? :ring : :chain) :
               (:ring, :chain, :star1, :star2, :star3, :star4)[mod1(m_idx, 6)]
        if kind === :ring
            a1 = length(pos) + 1; r0 = 0.14
            push!(pos, c, c + SVector(r0, 0.0, 0.0), c + SVector(0.5*r0, 0.5*sqrt(3.0)*r0, 0.0))
            append!(masses, [12.011, 14.007, 15.999]); append!(types, Int32[1, 1, 1])
            append!(charges, with_esp ? [0.2, -0.4, 0.2] : [0.0, 0.0, 0.0])
            for (u, v) in ((a1, a1+1), (a1+1, a1+2), (a1+2, a1))
                push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v]))); push!(exc, (u, v, 0.0))
            end
        elseif kind === :chain
            a1 = length(pos) + 1
            push!(pos, c, c + SVector(0.13, 0.03, 0.0), c + SVector(0.25, -0.02, 0.04), c + SVector(0.36, 0.04, 0.01))
            append!(masses, [12.011, 12.011, 14.007, 1.5]); append!(types, Int32[1, 1, 1, 2])
            append!(charges, with_esp ? [-0.1, 0.1, -0.2, 0.2] : [0.0, 0.0, 0.0, 0.0])
            for (u, v) in ((a1, a1+1), (a1+1, a1+2), (a1+2, a1+3)); push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v]))); end
            for u in a1:(a1+3), v in (u+1):(a1+3); push!(exc, (u, v, 0.0)); end
        else
            k = kind === :star1 ? 1 : kind === :star2 ? 2 : kind === :star3 ? 3 : 4
            ic = length(pos) + 1
            push!(pos, c); push!(masses, 12.011); push!(charges, with_esp ? -0.1*k : 0.0); push!(types, Int32(1))
            hs = Int[]
            for m in 1:k
                ih = length(pos) + 1
                push!(pos, c + 0.109 * dirs[m]); push!(masses, 1.5); push!(charges, with_esp ? 0.1 : 0.0); push!(types, Int32(2))
                push!(hs, ih); push!(star_cons, (Int32(ic), Int32(ih), 0.109)); push!(exc, (ic, ih, 0.0))
            end
            for u in 1:k, v in (u+1):k; push!(exc, (hs[u], hs[v], 0.0)); end
            if m_idx % 12 == 3
                push!(pos, c + SVector(0.0, 0.28, 0.0)); push!(masses, 22.99); push!(charges, 0.0); push!(types, Int32(1))
            end
        end
    end
    N = length(pos); V0 = randn(rng, 3, N) .* sqrt.(_P1_KB * 300.0 ./ masses')
    st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(600),
        epsilon=T(0.50), sigma=T(0.32), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto), neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T[p[1] for p in pos]); copyto!(st.ry, T[p[2] for p in pos]); copyto!(st.rz, T[p[3] for p in pos])
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && (copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz))
    copyto!(st.typeid, types)
    sig = zeros(T, 2, 2); eps = zeros(T, 2, 2); rcm = fill(T(rc), 2, 2); sig[1, 1] = T(0.33); eps[1, 1] = T(0.50)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    intervals === nothing ? SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08) :
                            SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=intervals)
    if with_esp
        exc4 = Tuple{Int32,Int32,Float64,Float64}[(Int32(e[1]), Int32(e[2]), e[3], e[3]) for e in exc]
        _p1_attach_esp!(st, T, box, rc; exceptions=exc4)
    else
        SC.set_lj_exceptions!(st, exc)
    end
    SC.attach_constraint_clusters!(st, vcat(star_cons, gen_cons); tolerance=(T === Float32 ? 1e-7 : 1e-13), maxiter=100, project_initial=true)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    return st, (; masses, star_cons, gen_cons, box)
end

const _P1_PART = get(ENV, "P1DE_SAN_PART", "all")
_p1_want(tags::AbstractString...) = _P1_PART == "all" || (_P1_PART in tags)

@testset "Phase 1D+1E: Solute general.n > 0 & Dry-System Fused BAOAB + FUSED_POSQ" begin
    CUDA.allowscalar(false)
    kT = _P1_KB * 300.0

    _p1_want("1A") && @testset "1A. Solvated general.n > 0: 0-ULP parity, exact posq, unwrap, baoab_fast, CSVR, NVE, F64" begin
        for include_stars in (true, false)
            st, meta = _build_solvated_general_system(Float32; nx=6, spacing=0.46, rc=0.70,
                with_esp=false, with_bonded=false, include_stars, include_k4=false,
                unwrap=true, intervals=(100, 4), seed=9101 + Int(include_stars))
            cws = st.constraint_clusters.workspace
            @test cws.general.n == 3
            @test include_stars ? (cws.stars.n > 0) : (cws.stars.n == 0)
            sp = SC.baoab(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            for _ in 1:8; SC.step!(st, sp, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st); run = st.engine.run
            @test DE.rw_fast_path(run) && DE._baoab_interstep_fusable(run) && DE._can_fuse_posq(run, run.cluster)
            snap = _p1_snapshot(st)
            for _ in 1:32; SC.step!(st, sp, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st)
            ref = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:rx_unwrap,:ry_unwrap,:rz_unwrap,:Ekin,:dU,:dq))
            _p1_restore!(st, snap); empty!(st.engine.batches)
            SC.step_many!(st, sp, 0.002f0, 32; compute_energy=false); DE.synchronize_state!(st)
            @test !isempty(st.engine.batches)
            for f in (:rx,:ry,:rz,:vx,:vy,:vz,:rx_unwrap,:ry_unwrap,:rz_unwrap,:Ekin,:dU,:dq)
                @test _p1_max_ulp(ref[f], Array(getfield(st, f))) == 0
            end
            @test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            doh, dhh, ds, dg = _p1_max_constraint_err(st, meta.waters, meta.star_cons, meta.gen_cons)
            @test doh < 1e-6 && dhh < 1e-6 && ds < 1e-6 && dg < 1e-6
            DE._dispose!(st.engine)
        end

        st_f, meta_f = _build_solvated_general_system(Float32; nx=7, spacing=0.40, rc=0.70,
            with_esp=true, with_bonded=true, include_stars=true, include_k4=true, unwrap=true, intervals=(20, 4), seed=9202)
        sp_fast = SC.baoab_fast(st_f; gamma=1.0 .* meta_f.masses, temperature=kT, dt=0.002)
        SC.step!(st_f, sp_fast, 0.002f0; compute_energy=false); _p1_skip_mesh_tune!(st_f)
        SC.step_many!(st_f, sp_fast, 0.002f0, 18; compute_energy=false); DE.synchronize_state!(st_f)
        @test !isempty(st_f.engine.batches)
        @test DE._baoab_interstep_fusable(st_f.engine.run) && DE._can_fuse_posq(st_f.engine.run, st_f.engine.run.cluster)
        @test all(==(0.0f0), Array(st_f.dU)) && all(==(0.0f0), Array(st_f.dq))
        @test _p1_check_posq_exact(st_f.engine.run.cluster.eng, st_f.engine.run.r, st_f.engine.run.cluster.q)
        SC.step_many!(st_f, sp_fast, 0.002f0, 5; compute_energy=false); DE.synchronize_state!(st_f)
        @test _p1_check_posq_exact(st_f.engine.run.cluster.eng, st_f.engine.run.r, st_f.engine.run.cluster.q)
        DE.tighten_cluster_capacity!(st_f)
        SC.step_many!(st_f, sp_fast, 0.002f0, 25; compute_energy=false); DE.synchronize_state!(st_f)
        @test st_f.engine.recoveries >= 1
        @test _p1_check_posq_exact(st_f.engine.run.cluster.eng, st_f.engine.run.r, st_f.engine.run.cluster.q)
        doh, dhh, ds, dg = _p1_max_constraint_err(st_f, meta_f.waters, meta_f.star_cons, meta_f.gen_cons)
        @test doh < 1e-6 && dhh < 1e-6 && ds < 1e-6 && dg < 1e-6
        for spec_other in (SC.csvr(st_f; temperature=kT, tau=0.2), SC.nve(st_f))
            SC.step_many!(st_f, spec_other, 0.002f0, 12; compute_energy=false); DE.synchronize_state!(st_f)
            @test !DE._baoab_interstep_fusable(st_f.engine.run)
            doh2, dhh2, ds2, dg2 = _p1_max_constraint_err(st_f, meta_f.waters, meta_f.star_cons, meta_f.gen_cons)
            @test doh2 < 1e-6 && dhh2 < 1e-6 && ds2 < 1e-6 && dg2 < 1e-6
        end
        DE._dispose!(st_f.engine)

        st64, meta64 = _build_solvated_general_system(Float64; nx=6, spacing=0.45, rc=0.70,
            with_esp=false, with_bonded=true, include_stars=true, include_k4=true, unwrap=true, intervals=(20, 4), seed=9303)
        sp64 = SC.baoab(st64; gamma=1.0 .* meta64.masses, temperature=kT, dt=0.002)
        for _ in 1:4; SC.step!(st64, sp64, 0.002; compute_energy=false); end
        DE.synchronize_state!(st64)
        @test DE._baoab_interstep_fusable(st64.engine.run) && !DE._can_fuse_posq(st64.engine.run, st64.engine.run.cluster)
        snap64 = _p1_snapshot(st64)
        for _ in 1:16; SC.step!(st64, sp64, 0.002; compute_energy=false); end
        DE.synchronize_state!(st64)
        r64 = (Array(st64.rx), Array(st64.vx), Array(st64.dU), Array(st64.dq))
        _p1_restore!(st64, snap64); empty!(st64.engine.batches)
        SC.step_many!(st64, sp64, 0.002, 16; compute_energy=false); DE.synchronize_state!(st64)
        @test _p1_max_pbc_diff(r64[1], Array(st64.rx), meta64.box[1]) < 1e-12
        @test maximum(abs, r64[2] .- Array(st64.vx)) < 1e-11
        @test maximum(abs, r64[3] .- Array(st64.dU)) / max(maximum(abs, r64[3]), 1.0) < 1e-12
        @test maximum(abs, r64[4] .- Array(st64.dq)) / max(maximum(abs, r64[4]), 1.0) < 1e-12
        doh64, dhh64, ds64, dg64 = _p1_max_constraint_err(st64, meta64.waters, meta64.star_cons, meta64.gen_cons)
        @test doh64 < 1e-12 && dhh64 < 1e-12 && ds64 < 1e-12 && dg64 < 1e-12
        DE._dispose!(st64.engine)
    end

    _p1_want("1B", "1B_cr", "1B_mc") && @testset "1B. Solvated general.n > 0 NPT: DeviceCRescale & MonteCarloBarostatSpec" begin
        for (bi, baro) in enumerate((:cr, :mc))
            _p1_want("1B", "1B_$(baro)") || continue
            st, meta = _build_solvated_general_system(Float32; nx=6, spacing=0.46, rc=0.70,
                with_esp=false, with_bonded=false, include_stars=true, include_k4=false,
                unwrap=false, intervals=(100, 4), seed=9400 + bi)
            _p1_attach_baro!(st, baro, kT, UInt64(0x70310000 + bi); interval=10)
            sp = SC.baoab(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            for _ in 1:10; SC.step!(st, sp, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st)
            @test DE._baoab_interstep_fusable(st.engine.run) && DE._can_fuse_posq(st.engine.run, st.engine.run.cluster)
            snap = _p1_snapshot(st)
            for _ in 1:30; SC.step!(st, sp, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st)
            ref = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:Ekin)); box_ref = st.box3
            _p1_restore!(st, snap); empty!(st.engine.batches)
            SC.step_many!(st, sp, 0.002f0, 30; compute_energy=false); DE.synchronize_state!(st)
            @test st.box3 == box_ref
            for f in (:rx,:ry,:rz,:vx,:vy,:vz,:Ekin); @test _p1_max_ulp(ref[f], Array(getfield(st, f))) == 0; end
            @test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            doh, dhh, ds, dg = _p1_max_constraint_err(st, meta.waters, meta.star_cons, meta.gen_cons)
            @test doh < 1e-6 && dhh < 1e-6 && ds < 1e-6 && dg < 1e-6
            DE._dispose!(st.engine)

            st2, meta2 = _build_solvated_general_system(Float32; nx=7, spacing=0.40, rc=0.70,
                with_esp=true, with_bonded=true, include_stars=true, include_k4=true, unwrap=true, intervals=(20, 4), seed=9450 + bi)
            _p1_attach_baro!(st2, baro, kT, UInt64(0x70310010 + bi); interval=10)
            sp2 = SC.baoab_fast(st2; gamma=1.0 .* meta2.masses, temperature=kT, dt=0.002)
            SC.step!(st2, sp2, 0.002f0; compute_energy=false); _p1_skip_mesh_tune!(st2)
            SC.step_many!(st2, sp2, 0.002f0, 44; compute_energy=false); DE.synchronize_state!(st2)
            @test !isempty(st2.engine.batches)
            @test _p1_check_posq_exact(st2.engine.run.cluster.eng, st2.engine.run.r, st2.engine.run.cluster.q)
            doh2, dhh2, ds2, dg2 = _p1_max_constraint_err(st2, meta2.waters, meta2.star_cons, meta2.gen_cons)
            @test doh2 < 1e-6 && dhh2 < 1e-6 && ds2 < 1e-6 && dg2 < 1e-6
            DE._dispose!(st2.engine)
        end
    end

    _p1_want("2A", "2A_1", "2A_2") && @testset "2A. Dry unconstrained :cluster (BAOAB, baoab_fast, NPT, nstlist=0, F32/F64)" begin
        for (ci, (label, T, per_mass, with_esp, with_bnd, intervals, fast_mode)) in enumerate([
            ("dry_f32_permass_fixed",  Float32, true,  false, false, (100, 4), false),
            ("dry_f32_unifmass_fast",  Float32, false, false, true,  (20, 4),  true),
            ("dry_f32_pme_poly",       Float32, true,  true,  true,  (20, 4),  false),
            ("dry_f32_disp_triggered", Float32, true,  false, false, nothing,  false),
            ("dry_f64_permass",        Float64, true,  false, true,  (20, 4),  false),
        ])
            _p1_want("2A", ci <= 3 ? "2A_1" : "2A_2") || continue
            st, meta = _build_dry_unconstrained(T; nx=8, spacing=0.42, rc=0.70,
                per_mass, with_esp, with_bonded=with_bnd, unwrap=true, intervals, seed=7300 + length(label))
            sp = fast_mode ? SC.baoab_fast(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002) :
                             SC.baoab(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            for _ in 1:5; SC.step!(st, sp, T(0.002); compute_energy=false); end
            _p1_skip_mesh_tune!(st)
            DE.synchronize_state!(st); run = st.engine.run
            @test !DE.rw_fast_path(run) && DE._dry_cluster_baoab_ok(run) && DE._baoab_interstep_fusable(run)
            @test DE._can_fuse_posq(run, run.cluster) == (T === Float32)
            snap = _p1_snapshot(st)
            for _ in 1:24; SC.step!(st, sp, T(0.002); compute_energy=false); end
            DE.synchronize_state!(st)
            ref = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:rx_unwrap,:ry_unwrap,:rz_unwrap,:Ekin,:dU,:dq))
            _p1_restore!(st, snap); empty!(st.engine.batches)
            SC.step_many!(st, sp, T(0.002), 24; compute_energy=false); DE.synchronize_state!(st)
            @test !isempty(st.engine.batches)
            tol_r = T === Float32 ? (with_esp ? 2e-5 : 2e-6) : 1e-11
            tol_v = T === Float32 ? (with_esp ? 5e-4 : 2e-5) : 1e-10
            for (d, f) in enumerate((:rx, :ry, :rz)); @test _p1_max_pbc_diff(ref[f], Array(getfield(st, f)), meta.box[d]) < tol_r; end
            for f in (:rx_unwrap, :ry_unwrap, :rz_unwrap); @test maximum(abs, Float64.(ref[f]) .- Float64.(Array(getfield(st, f)))) < tol_r; end
            for f in (:vx, :vy, :vz); @test maximum(abs, Float64.(ref[f]) .- Float64.(Array(getfield(st, f)))) < tol_v; end
            if fast_mode
                @test all(==(zero(T)), Array(st.dU)) && all(==(zero(T)), Array(st.dq))
            else
                for f in (:dU, :dq)
                    a = Float64.(ref[f]); b = Float64.(Array(getfield(st, f)))
                    @test norm(a .- b) / max(norm(a), 1e-12) < (T === Float32 ? 2e-4 : 1e-11)
                end
            end
            T === Float32 && (@test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q))
            DE._dispose!(st.engine)
        end

        _p1_want("2A", "2A_2") && for (bi, baro) in enumerate((:cr, :mc))
            st, meta = _build_dry_unconstrained(Float32; nx=8, spacing=0.42, rc=0.70,
                per_mass=true, with_esp=false, with_bonded=true, unwrap=true, intervals=(20, 4), seed=7400 + bi)
            _p1_attach_baro!(st, baro, kT, UInt64(0x70320000 + bi); interval=10)
            sp = SC.baoab_fast(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            SC.step_many!(st, sp, 0.002f0, 35; compute_energy=false); DE.synchronize_state!(st)
            @test DE._baoab_interstep_fusable(st.engine.run) && DE._can_fuse_posq(st.engine.run, st.engine.run.cluster)
            @test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            DE.tighten_cluster_capacity!(st)
            SC.step_many!(st, sp, 0.002f0, 25; compute_energy=false); DE.synchronize_state!(st)
            @test st.engine.recoveries >= 1
            @test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            DE._dispose!(st.engine)
        end
    end

    _p1_want("2B", "2B_1", "2B_2") && @testset "2B. Dry constrained stars + general rings (BAOAB, baoab_fast, NPT, general-only, F32/F64)" begin
        for (ci, (label, T, gen_only, with_esp, fast_mode)) in enumerate([
            ("dry_cc_f32_mixed",    Float32, false, false, false),
            ("dry_cc_f32_genonly",  Float32, true,  false, true),
            ("dry_cc_f32_pme_fast", Float32, false, true,  true),
            ("dry_cc_f64_mixed",    Float64, false, false, false),
        ])
            _p1_want("2B", ci <= 3 ? "2B_1" : "2B_2") || continue
            st, meta = _build_dry_constrained(T; n_mol=64, spacing=0.62, rc=0.70,
                general_only=gen_only, with_esp, unwrap=true, intervals=(20, 4), seed=8400 + length(label))
            cws = st.constraint_clusters.workspace
            @test cws.general.n > 0 && (gen_only ? (cws.stars.n == 0) : (cws.stars.n > 0))
            sp = fast_mode ? SC.baoab_fast(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002) :
                             SC.baoab(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            for _ in 1:4; SC.step!(st, sp, T(0.002); compute_energy=false); end
            _p1_skip_mesh_tune!(st)
            DE.synchronize_state!(st); run = st.engine.run
            @test !DE.rw_fast_path(run) && DE._dry_cluster_baoab_ok(run) && DE._baoab_interstep_fusable(run)
            @test DE._can_fuse_posq(run, run.cluster) == (T === Float32)
            snap = _p1_snapshot(st)
            for _ in 1:24; SC.step!(st, sp, T(0.002); compute_energy=false); end
            DE.synchronize_state!(st)
            ref = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:rx_unwrap,:ry_unwrap,:rz_unwrap,:Ekin))
            _p1_restore!(st, snap); empty!(st.engine.batches)
            SC.step_many!(st, sp, T(0.002), 24; compute_energy=false); DE.synchronize_state!(st)
            @test !isempty(st.engine.batches)
            tol_r = T === Float32 ? (with_esp ? 2e-5 : 3e-6) : 1e-11
            tol_v = T === Float32 ? (with_esp ? 5e-4 : 1e-4) : 1e-10
            for (d, f) in enumerate((:rx, :ry, :rz)); @test _p1_max_pbc_diff(ref[f], Array(getfield(st, f)), meta.box[d]) < tol_r; end
            for f in (:vx, :vy, :vz); @test maximum(abs, Float64.(ref[f]) .- Float64.(Array(getfield(st, f)))) < tol_v; end
            T === Float32 && (@test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q))
            _, _, dstar, dgen = _p1_max_constraint_err(st, NTuple{3,Int}[], meta.star_cons, meta.gen_cons)
            ctol = T === Float32 ? 1e-6 : 1e-12
            @test dstar < ctol && dgen < ctol
            fast_mode && (@test all(==(zero(T)), Array(st.dU)) && all(==(zero(T)), Array(st.dq)))
            DE._dispose!(st.engine)
        end

        _p1_want("2B", "2B_2") && for (bi, baro) in enumerate((:cr, :mc))
            st, meta = _build_dry_constrained(Float32; n_mol=64, spacing=0.62, rc=0.70,
                general_only=false, with_esp=false, unwrap=true, intervals=(20, 4), seed=8500 + bi)
            _p1_attach_baro!(st, baro, kT, UInt64(0x70330000 + bi); interval=10)
            sp = SC.baoab_fast(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
            SC.step_many!(st, sp, 0.002f0, 45; compute_energy=false); DE.synchronize_state!(st)
            @test DE._baoab_interstep_fusable(st.engine.run) && DE._can_fuse_posq(st.engine.run, st.engine.run.cluster)
            @test _p1_check_posq_exact(st.engine.run.cluster.eng, st.engine.run.r, st.engine.run.cluster.q)
            _, _, dstar, dgen = _p1_max_constraint_err(st, NTuple{3,Int}[], meta.star_cons, meta.gen_cons)
            @test dstar < 1e-6 && dgen < 1e-6 && all(isfinite, Array(st.rx))
            DE._dispose!(st.engine)
        end
    end

    _p1_want("2B", "2B_2") && @testset "3. Negative eligibility guards (Freeze)" begin
        st, meta = _build_dry_unconstrained(Float32; nx=6, spacing=0.45, rc=0.70,
            per_mass=true, with_esp=false, with_bonded=false, intervals=(20, 4), seed=7601)
        Filters.freeze_particles!(st, CuArray(Int32[1, 2, 3, 4]); mode=:hold)
        sp = SC.baoab(st; gamma=1.0 .* meta.masses, temperature=kT, dt=0.002)
        SC.step_many!(st, sp, 0.002f0, 10; compute_energy=false); DE.synchronize_state!(st)
        @test !DE._dry_cluster_baoab_ok(st.engine.run) && !DE._baoab_interstep_fusable(st.engine.run)
        @test !DE._can_fuse_posq(st.engine.run, st.engine.run.cluster) && all(==(0.0f0), Array(st.vx)[1:4])
        DE._dispose!(st.engine)
    end

    _p1_want("2B", "4") && @testset "4. Zero Local Stack Allocations (.local == 0 in PTX)" begin
        zero_local(fn, args...) = begin
            ca = CUDA.cudaconvert.(args)
            ptx = sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
            k = @cuda launch=false fn(args...)
            !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
        end

        st_d, meta_d = _build_dry_unconstrained(Float32; nx=8, spacing=0.42, rc=0.70,
            per_mass=true, with_esp=true, with_bonded=false, unwrap=true, intervals=(20, 4), seed=7701)
        SC.step_many!(st_d, SC.baoab_fast(st_d; gamma=1.0 .* meta_d.masses, temperature=kT, dt=0.002), 0.002f0, 10; compute_energy=false)
        DE.synchronize_state!(st_d)
        rd = st_d.engine.run; thd = rd.thermostat; lflags_d, lref0_d, lpref0_d, tb2_d, tp2_d, _ = DE._rw_list_args(Float32, rd.cluster.eng)
        posq_d, ch_d = DE._rw_posq_cfg(rd, true); mi_d = findfirst(f -> f isa DE.MassFeature, rd.features)
        lcfg_d = (thd.gamma, thd.noise, thd.c64, thd.rr64, thd.cT, thd.rrT, thd.dq, thd.dU, thd.tags, thd.seed)
        dtT = Float32(rd.dt); inv_dtT = inv(dtT)
        for fixed_v in (true, false), track_v in (true, false)
            @test zero_local(DE._dry_baoab_fused_step_kernel!,
                rd.neighbors.state, rd.features[mi_d].im, inv(Float32(rd.mass)),
                rd.r, rd.v, rd.f, rd.r, rd.neighbors.geom, dtT, inv_dtT,
                lcfg_d, lflags_d, lref0_d, lpref0_d, posq_d, Float32(tb2_d), Float32(tp2_d),
                Val(true), Val(false), Val(fixed_v), Val(track_v), Val(true), Val(ch_d))
        end
        DE._dispose!(st_d.engine)

        st_g, meta_g = _build_solvated_general_system(Float32; nx=7, spacing=0.40, rc=0.70,
            with_esp=true, with_bonded=true, include_stars=true, include_k4=true, unwrap=true, intervals=(20, 4), seed=7702)
        SC.step_many!(st_g, SC.baoab_fast(st_g; gamma=1.0 .* meta_g.masses, temperature=kT, dt=0.002), 0.002f0, 10; compute_energy=false)
        DE.synchronize_state!(st_g)
        rg = st_g.engine.run; thg = rg.thermostat; ccg = DE._cc_feature(rg); cws = ccg.ws; g = cws.general; s = cws.stars
        lflags_g, lref0_g, lpref0_g, tb2_g, tp2_g, _ = DE._rw_list_args(Float32, rg.cluster.eng)
        posq_g, ch_g = DE._rw_posq_cfg(rg, true); mi_g = findfirst(f -> f isa DE.MassFeature, rg.features)
        lcfg_g = (thg.gamma, thg.noise, thg.c64, thg.rr64, thg.cT, thg.rrT, thg.dq, thg.dU, thg.tags, thg.seed)
        dtg = Float32(rg.dt); dt64 = Float64(dtg); inv_dt64 = inv(dt64)
        @test zero_local(DE._cc_general_kick_save_kernel!,
            g.atoms, CC.gen_refs(g), rg.features[mi_g].im, inv(Float32(rg.mass)),
            rg.r, rg.v, rg.f, dtg, Val(false), Val(true), Val(false))
        @test zero_local(DE._cc_general_baoab_drift_kernel!,
            rg.neighbors.state, cws.status, Int32(s.n), Int32(g.n), g.atoms,
            rg.features[mi_g].im, inv(Float32(rg.mass)),
            rg.r, rg.v, rg.f, rg.r, rg.neighbors.geom, dtg, dt64, inv_dt64, lcfg_g,
            Val(false), Val(true), Val(false), Val(false))
        @test zero_local(DE._cc_general_post_shake_kernel!,
            rg.neighbors.state, cws.status, Int32(s.n), Int32(g.n), g.atoms,
            rg.r, rg.neighbors.geom, lflags_g, lref0_g, lpref0_g, posq_g,
            Float32(tb2_g), Float32(tp2_g), Val(true), Val(true), Val(ch_g))
        DE._dispose!(st_g.engine)
    end
end
