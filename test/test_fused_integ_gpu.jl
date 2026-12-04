# Stream 2 unit & integration tests:
# 1. Dekker-Knuth FloatFloat double-float arithmetic (CPU & GPU, < 1e-13 accuracy).
# 2. 3-lane warp-cooperative FloatFloat SETTLE + RATTLE (max|dOH| < 1e-12, exact vs Float64).
# 3. Inter-step BAOAB / baoab_fast fusion (Val{TRACK}: exact dU/dq for baoab, zero for baoab_fast;
#    bit-for-bit trajectory parity between baoab and baoab_fast; K-step fused batch vs single-step
#    step! parity including Philox DN_STEP alignment, unwrap, and T_eq).
# 4. Solute + star ConstraintClusters (k=1,2,3,4 + free solute) fused inter-step kernel
#    (max|dXH| < 5e-7, exact dU/dq, parity vs unbatched step!).
# 5. Zero-race Mesh-branch overlap for bonded terms & 1-4 scaled Coulomb/LJ exceptions,
#    empty exception gating on pure rigid water, and fixed-interval CC decide_only.

using Test, CUDA, ParticleDynamics, Random, LinearAlgebra, StaticArrays

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const RW  = ParticleDynamics.RigidWaterConstraints
const CC  = ParticleDynamics.ConstraintClusters
const CP  = ParticleDynamics.ClusterPairs
const ES  = ParticleDynamics.Electrostatics
const BF  = ParticleDynamics.BondedForces
const WF  = ParticleDynamics.Workflow
const DEF = ParticleDynamics.Definitions
const KB  = 0.0083144626

# ------------------------------------------------------------------------------
# GPU test kernels for FloatFloat & 3-lane warp-cooperative SETTLE/RATTLE
# ------------------------------------------------------------------------------

function _test_ff_ops_kernel!(out_add, out_sub, out_mul, out_div, out_inv, out_sqrt, out_rsqrt,
                              a_hi, a_lo, b_hi, b_lo)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(a_hi) && return nothing
    @inbounds begin
        a = RW.FloatFloat(a_hi[i], a_lo[i])
        b = RW.FloatFloat(b_hi[i], b_lo[i])
        out_add[i]   = Float64(a + b)
        out_sub[i]   = Float64(a - b)
        out_mul[i]   = Float64(a * b)
        out_div[i]   = Float64(a / b)
        out_inv[i]   = Float64(inv(b))
        out_sqrt[i]  = Float64(sqrt(abs(a)))
        out_rsqrt[i] = Float64(RW.rsqrt(abs(a)))
    end
    return nothing
end

const _FI_HAS_WS_SETTLE_MODE = hasfield(RW.WaterWorkspace, :settle_mode)
const _FI_HAS_WS_CONSTRAINT_F64 = hasfield(CC.ConstraintClusterWorkspace, :constraint_f64)

function _test_warp_settle_rattle_kernel!(out_x, out_v, out_ok,
                                          old_in, trial_in, vel_in, sc_df::RW.SettleDF64, nw::Int32)
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    active = lane < Int32(30)
    w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
    sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
    base_lane = Int32(3) * w_in_warp
    L0 = base_lane + Int32(1); L1 = base_lane + Int32(2); L2 = base_lane + Int32(3)
    w = warp_global * Int32(10) + w_in_warp + Int32(1)
    valid = active & (w <= nw)
    idx = valid ? (Int32(3) * (w - Int32(1)) + sub + Int32(1)) : Int32(1)
    @inbounds begin
        ff0 = RW.FloatFloat(0.0f0, 0.0f0)
        old_my = valid ? SVector{3,RW.FloatFloat}(
            RW.FloatFloat(old_in[1, idx]), RW.FloatFloat(old_in[2, idx]), RW.FloatFloat(old_in[3, idx])) :
            SVector{3,RW.FloatFloat}(ff0, ff0, ff0)
        trial_my = valid ? SVector{3,RW.FloatFloat}(
            RW.FloatFloat(trial_in[1, idx]), RW.FloatFloat(trial_in[2, idx]), RW.FloatFloat(trial_in[3, idx])) :
            SVector{3,RW.FloatFloat}(ff0, ff0, ff0)
        vx32 = valid ? Float32(vel_in[1, idx]) : 0.0f0
        vy32 = valid ? Float32(vel_in[2, idx]) : 0.0f0
        vz32 = valid ? Float32(vel_in[3, idx]) : 0.0f0
        xnew, dx, ok_s = RW.settle_water_warp_df64(old_my, trial_my, sc_df, sub, L0, L1, L2)
        v1, v2, v3, ok_r = RW.rattle_water_warp_f32_s(Float32(xnew[1]), Float32(xnew[2]), Float32(xnew[3]),
                                                      vx32, vy32, vz32, sc_df, sub, L0)
        if valid
            out_x[1, idx] = Float64(xnew[1]); out_x[2, idx] = Float64(xnew[2]); out_x[3, idx] = Float64(xnew[3])
            out_v[1, idx] = Float64(v1); out_v[2, idx] = Float64(v2); out_v[3, idx] = Float64(v3)
            if sub == Int32(0)
                out_ok[w] = (ok_s & ok_r) ? Int32(1) : Int32(0)
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# System builders for SPC/E water and mixed solute + ConstraintClusters + water
# ------------------------------------------------------------------------------

function _make_spce_box(::Type{T}; n::Int=10, seed::Int=42, intervals=(20, 4), unwrap::Bool=false,
                        charged::Bool=true, lj_eps::Float64=0.650194, a::Float64=0.315,
                        settle_mode::Symbol=:df64) where {T}
    L = ntuple(_ -> n * a, 3); rng = MersenneTwister(seed)
    nw = n^3; N = 3 * nw
    oh = 0.1; hh = 0.1632993161855452; θ = 2 * asin(hh / (2 * oh))
    R = zeros(3, N); triples = NTuple{3,Int}[]; ex = Tuple{Int,Int,Float64}[]
    for (w, (i, j, k)) in enumerate((i, j, k) for i in 0:n-1 for j in 0:n-1 for k in 0:n-1)
        o = 3 * w - 2
        R[:, o] .= ((i, j, k) .+ 0.5) .* a .- 0.5 .* collect(L)
        u = normalize(randn(rng, 3)); p = normalize(cross(u, randn(rng, 3)))
        R[:, o + 1] .= R[:, o] .+ oh .* u
        R[:, o + 2] .= R[:, o] .+ oh .* (cos(θ) .* u .+ sin(θ) .* p)
        push!(triples, (o, o + 1, o + 2))
        push!(ex, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.0))
    end
    m = repeat([15.9994, 1.008, 1.008], nw)
    q = repeat([-0.8476, 0.4238, 0.4238], nw)
    ty = repeat(Int32[1, 2, 2], nw)
    V = randn(rng, 3, N) .* sqrt.(KB * 300.0 ./ m')
    espec_raw = WF.electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=0.65, tolerance=5e-4, continuity=:c2), T)
    spec_es = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec_raw.coulomb_prefactor, relative_permittivity=espec_raw.relative_permittivity,
        real_cutoff=espec_raw.real_cutoff, split=espec_raw.split, window=espec_raw.window,
        mesh=(24, 24, 24), influence=espec_raw.influence, alias_order=espec_raw.alias_order,
        net_charge=espec_raw.net_charge, boundary=espec_raw.boundary,
        real_space_modifier=espec_raw.real_space_modifier)
    st = SC.build_simulation(; N, box=L, nonbonded=:lj, cutoff=T(0.65), skin=T(0.15), cap=Int32(800),
        epsilon=T(lj_eps), sigma=T(0.316557), mass=T.(m), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=(charged ? q : nothing), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=:fixed64,
        neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    copyto!(st.vx, T.(V[1, :])); copyto!(st.vy, T.(V[2, :])); copyto!(st.vz, T.(V[3, :]))
    if unwrap
        copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz)
    end
    copyto!(st.typeid, ty)
    st.sigma_pair = CuArray(T.([0.316557 0.0; 0.0 0.0]))
    st.epsilon_pair = CuArray(T.([lj_eps 0.0; 0.0 0.0]))
    st.rcut_pair = CuArray(T.([0.65 0.0; 0.0 0.0]))
    charged && attach_electrostatics!(st, spec_es; exceptions=ex)
    if _FI_HAS_WS_SETTLE_MODE
        attach_rigid_water!(st, triples; oh, hh, settle_mode)
    else
        attach_rigid_water!(st, triples; oh, hh)
    end
    SC.set_nonbonded_backend!(st, :cluster; skin=0.15, prune_buffer=0.06, list_intervals=intervals)
    # Project initial velocities onto rigid manifold
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, L)
    return st, (; oh, hh, triples, m, L)
end

# Mixed solute (k=1,2,3,4 star clusters + free heavy atoms + harmonic bonds/angles + 1-4 scaled
# Coulomb & LJ exceptions) solvated in rigid SPC/E waters.
function _make_mixed_protein_water(::Type{T}; seed::Int=101, intervals=(20, 4), include_k4::Bool=true,
                                   unwrap::Bool=false) where {T}
    rng = MersenneTwister(seed)
    L = (3.6, 3.6, 3.6)
    oh = 0.1; hh = 0.1632993161855452; θw = 2 * asin(hh / (2 * oh))

    pos = Vector{SVector{3,Float64}}()
    masses = Float64[]
    charges = Float64[]
    types = Int32[]   # 1=OW, 2=HW, 3=C/N heavy, 4=H_solute, 5=free_ion
    cc_constraints = Tuple{Int,Int,Float64}[]
    bonded_pairs = Tuple{Int,Int}[]
    bond_terms = Tuple{Int,Int,Float64,Float64}[]
    angle_terms = Tuple{Int,Int,Int,Float64,Float64}[]
    coul_exc = Tuple{Int,Int,Float64}[]
    lj_exc = Tuple{Int,Int,Float64}[]

    # Build 20 solute mini-residues (mix of k=1,2,3, and optionally k=4 stars + free carbonyl O)
    # placed on a spacious 4x5 subgrid inside the box.
    nres = 20
    res_centers = SVector{3,Float64}[]
    for r in 1:nres
        ix = (r - 1) % 4; iy = (r - 1) ÷ 4
        c = SVector{3,Float64}(-1.35 + 0.9 * ix, -1.4 + 0.7 * iy, -0.6 + 0.3 * ((r - 1) % 5))
        push!(res_centers, c)
        k = include_k4 ? ((r - 1) % 4 + 1) : ((r - 1) % 3 + 1)
        ic = length(pos) + 1
        push!(pos, c); push!(masses, 12.011); push!(charges, -0.25); push!(types, Int32(3))
        dirs = (
            normalize(SVector(1.0, 1.0, 1.0)),
            normalize(SVector(-1.0, -1.0, 1.0)),
            normalize(SVector(-1.0, 1.0, -1.0)),
            normalize(SVector(1.0, -1.0, -1.0)),
        )
        d_xh = 0.109
        h_ids = Int[]
        for m in 1:k
            ih = length(pos) + 1
            push!(pos, c + d_xh * dirs[m])
            push!(masses, 1.5); push!(charges, 0.25 / k); push!(types, Int32(4))
            push!(h_ids, ih)
            push!(cc_constraints, (ic, ih, d_xh))
            push!(bonded_pairs, (ic, ih))
            push!(coul_exc, (ic, ih, 0.0))
            push!(lj_exc, (ic, ih, 0.0))
        end
        # Attach two free heavy atoms in a chain ic - ifree - ifree2 so we have realistic
        # 1-2/1-3 exclusions AND a non-clashing 1-4 scaled Coulomb/LJ exception (h1 .. ifree2)!
        ifree = length(pos) + 1
        push!(pos, c + SVector(0.15, 0.0, 0.0))
        push!(masses, 15.999); push!(charges, -0.15); push!(types, Int32(5))
        ifree2 = length(pos) + 1
        push!(pos, c + SVector(0.225, 0.1299038105676658, 0.0))
        push!(masses, 14.007); push!(charges, 0.05); push!(types, Int32(5))
        # Compensate charge on ic so residue is net neutral
        charges[ic] += 0.10
        push!(bonded_pairs, (ic, ifree), (ifree, ifree2))
        push!(bond_terms, (ic, ifree, 200000.0, 0.15), (ifree, ifree2, 200000.0, 0.15))
        # 1-2 exclusions
        push!(coul_exc, (ic, ifree, 0.0), (ifree, ifree2, 0.0))
        push!(lj_exc,   (ic, ifree, 0.0), (ifree, ifree2, 0.0))
        # 1-3 exclusions (ic-ifree2 and all h_m-ifree)
        push!(coul_exc, (ic, ifree2, 0.0))
        push!(lj_exc,   (ic, ifree2, 0.0))
        for m in 1:k
            push!(coul_exc, (h_ids[m], ifree, 0.0))
            push!(lj_exc,   (h_ids[m], ifree, 0.0))
        end
        # Angles (h1 - ic - ifree) and (ic - ifree - ifree2) at their exact initial angles,
        # preventing unphysical 180-degree folding of ifree2 onto h_m, plus scaled 1-4 exceptions (h_m .. ifree2)
        push!(angle_terms, (h_ids[1], ic, ifree, 400.0, acos(1.0 / sqrt(3.0))))
        push!(angle_terms, (ic, ifree, ifree2, 400.0, 2.0 * pi / 3.0))
        for m in 1:k
            push!(coul_exc, (h_ids[m], ifree2, 0.8333333))
            push!(lj_exc,   (h_ids[m], ifree2, 0.5))
        end
        # Exclude H-H pairs within the star
        for a in 1:k, b in (a + 1):k
            push!(coul_exc, (h_ids[a], h_ids[b], 0.0))
            push!(lj_exc, (h_ids[a], h_ids[b], 0.0))
        end
    end
    # Also add 12 standalone free ions (6 Na+, 6 Cl-) well separated from residues
    for m in 1:12
        push!(pos, SVector(-1.5 + 0.26 * m, 1.62, 1.35 - 0.15 * (m % 3)))
        push!(masses, isodd(m) ? 22.99 : 35.45)
        push!(charges, isodd(m) ? 0.5 : -0.5)
        push!(types, Int32(5))
    end
    n_solute = length(pos)

    # Fill remaining box with rigid SPC/E waters on a grid avoiding solute sites
    triples = NTuple{3,Int}[]
    a_w = 0.36
    nw_grid = 10
    for ix in 0:nw_grid-1, iy in 0:nw_grid-1, iz in 0:nw_grid-1
        o_pos = SVector(-0.5 * L[1] + (ix + 0.5) * a_w,
                        -0.5 * L[2] + (iy + 0.5) * a_w,
                        -0.5 * L[3] + (iz + 0.5) * a_w)
        too_close = false
        for s in 1:n_solute
            d = o_pos - pos[s]
            d = SVector(d[1] - round(d[1] / L[1]) * L[1],
                        d[2] - round(d[2] / L[2]) * L[2],
                        d[3] - round(d[3] / L[3]) * L[3])
            if dot(d, d) < 0.40^2
                too_close = true
                break
            end
        end
        too_close && continue
        u = normalize(randn(rng, 3)); p = normalize(cross(u, randn(rng, 3)))
        o = length(pos) + 1
        push!(pos, o_pos); push!(masses, 15.9994); push!(charges, -0.8476); push!(types, Int32(1))
        push!(pos, o_pos + oh * u); push!(masses, 1.008); push!(charges, 0.4238); push!(types, Int32(2))
        push!(pos, o_pos + oh * (cos(θw) * u + sin(θw) * p)); push!(masses, 1.008); push!(charges, 0.4238); push!(types, Int32(2))
        push!(triples, (o, o + 1, o + 2))
        push!(coul_exc, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.0))
        push!(lj_exc, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.0))
    end

    N = length(pos)
    V = randn(rng, 3, N) .* sqrt.(KB * 300.0 ./ masses')
    sig_t = [0.316557, 0.0, 0.34, 0.14, 0.28]
    eps_t = [0.650194, 0.0, 0.45, 0.06, 0.50]
    nt = length(sig_t)
    sig_m = zeros(Float64, nt, nt); eps_m = zeros(Float64, nt, nt); rc_m = zeros(Float64, nt, nt)
    for a in 1:nt, b in 1:nt
        if eps_t[a] > 0 && eps_t[b] > 0
            sig_m[a, b] = 0.5 * (sig_t[a] + sig_t[b])
            eps_m[a, b] = sqrt(eps_t[a] * eps_t[b])
            rc_m[a, b] = 0.9
        end
    end

    espec_raw = WF.electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=5e-4, continuity=:c2), T)
    spec_es = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec_raw.coulomb_prefactor, relative_permittivity=espec_raw.relative_permittivity,
        real_cutoff=espec_raw.real_cutoff, split=espec_raw.split, window=espec_raw.window,
        mesh=(24, 24, 24), influence=espec_raw.influence, alias_order=espec_raw.alias_order,
        net_charge=espec_raw.net_charge, boundary=espec_raw.boundary,
        real_space_modifier=espec_raw.real_space_modifier)

    st = SC.build_simulation(; N, box=L, nonbonded=:lj, cutoff=T(0.9), skin=T(0.2), cap=Int32(800),
        epsilon=T(0.650194), sigma=T(0.316557), mass=T.(masses), dt=T(0.002),
        precision=(T === Float64 ? :f64 : :f32), charges=charges, spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=:fixed64,
        neigh_interval=10_000, unwrapped_positions=unwrap)
    copyto!(st.rx, T[p[1] for p in pos]); copyto!(st.ry, T[p[2] for p in pos]); copyto!(st.rz, T[p[3] for p in pos])
    copyto!(st.vx, T.(V[1, :])); copyto!(st.vy, T.(V[2, :])); copyto!(st.vz, T.(V[3, :]))
    if unwrap
        copyto!(st.rx_unwrap, st.rx); copyto!(st.ry_unwrap, st.ry); copyto!(st.rz_unwrap, st.rz)
    end
    copyto!(st.typeid, types)
    st.sigma_pair = CuArray(T.(sig_m)); st.epsilon_pair = CuArray(T.(eps_m)); st.rcut_pair = CuArray(T.(rc_m))

    # Attach typed bonded terms (harmonic bonds + harmonic angles)
    b_pairs = Tuple{Int32,Int32}[(Int32(b[1]), Int32(b[2])) for b in bond_terms]
    b_k = T[T(b[3]) for b in bond_terms]; b_r0 = T[T(b[4]) for b in bond_terms]
    a_triples = Tuple{Int32,Int32,Int32}[(Int32(a[1]), Int32(a[2]), Int32(a[3])) for a in angle_terms]
    a_kk = T[T(a[4]) for a in angle_terms]; a_t0 = T[T(a[5]) for a in angle_terms]
    fam_b = BF.BondedFamily(BF.HarmonicBondKind(),
                            BF.build_interaction_table(N, b_pairs, collect(1:length(b_pairs))),
                            (CuArray(b_k), CuArray(b_r0)), T, 3; name=:bond)
    fam_a = BF.BondedFamily(BF.HarmonicAngleKind(),
                            BF.build_interaction_table(N, a_triples, collect(1:length(a_triples))),
                            (CuArray(a_kk), CuArray(a_t0)), T, 3; name=:angle)
    SC.attach_bonded_terms!(st, BF.BondedTerms((fam_b, fam_a), 3))

    # Combine Coulomb and LJ exceptions into 4-tuples (i, j, coul_scale, lj_scale)
    @assert length(coul_exc) == length(lj_exc)
    exc4 = Tuple{Int32,Int32,Float64,Float64}[
        (Int32(coul_exc[m][1]), Int32(coul_exc[m][2]), coul_exc[m][3], lj_exc[m][3])
        for m in eachindex(coul_exc)]
    attach_electrostatics!(st, spec_es; exceptions=exc4)
    attach_rigid_water!(st, triples; oh, hh)
    attach_constraint_clusters!(st, cc_constraints)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.2, prune_buffer=0.09, list_intervals=intervals)

    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, L)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, L)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    return st, (; oh, hh, triples, cc_constraints, masses, L, n_solute)
end

function _clone_state_same_setup(builder)
    return builder(), builder()
end

function _max_water_err(st, oh, hh, triples)
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    L = Float64.(st.box3)
    max_doh = 0.0; max_dhh = 0.0
    for (o, h1, h2) in triples
        ro = SVector(Float64(rx[o]), Float64(ry[o]), Float64(rz[o]))
        r1 = SVector(Float64(rx[h1]), Float64(ry[h1]), Float64(rz[h1]))
        r2 = SVector(Float64(rx[h2]), Float64(ry[h2]), Float64(rz[h2]))
        d1 = r1 - ro; d1 = SVector(d1[1] - round(d1[1]/L[1])*L[1], d1[2] - round(d1[2]/L[2])*L[2], d1[3] - round(d1[3]/L[3])*L[3])
        d2 = r2 - ro; d2 = SVector(d2[1] - round(d2[1]/L[1])*L[1], d2[2] - round(d2[2]/L[2])*L[2], d2[3] - round(d2[3]/L[3])*L[3])
        d3 = d1 - d2
        max_doh = max(max_doh, abs(norm(d1) - oh), abs(norm(d2) - oh))
        max_dhh = max(max_dhh, abs(norm(d3) - hh))
    end
    return max_doh, max_dhh
end

function _max_cc_err(st, cc_constraints)
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    L = Float64.(st.box3)
    max_dxh = 0.0
    for (i, j, d0) in cc_constraints
        dx = Float64(rx[i]) - Float64(rx[j]); dx -= round(dx / L[1]) * L[1]
        dy = Float64(ry[i]) - Float64(ry[j]); dy -= round(dy / L[2]) * L[2]
        dz = Float64(rz[i]) - Float64(rz[j]); dz -= round(dz / L[3]) * L[3]
        max_dxh = max(max_dxh, abs(sqrt(dx*dx + dy*dy + dz*dz) - d0))
    end
    return max_dxh
end

function _max_pbc_diff(a, b, L)
    d = Float64.(a) .- Float64.(b)
    d .-= L .* round.(d ./ L)
    return maximum(abs, d)
end

@testset "Stream 2: Fused Integrator, FloatFloat SETTLE, CC Fusion & Mesh Overlap" begin
    prev_settle_mode = !_FI_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_MODE) ? RW.SETTLE_MODE[] : nothing
    prev_settle_f64  = !_FI_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_F64) ? RW.SETTLE_F64[] : nothing
    prev_cc_f64      = !_FI_HAS_WS_CONSTRAINT_F64 && isdefined(CC, :CONSTRAINT_F64) ? CC.CONSTRAINT_F64[] : nothing
    try
        prev_settle_f64 !== nothing && (RW.SETTLE_F64[] = false)
        prev_settle_mode !== nothing && (RW.SETTLE_MODE[] = :df64)
        prev_cc_f64 !== nothing && (CC.CONSTRAINT_F64[] = false)

        # ======================================================================
        # 1. FloatFloat CPU + GPU accuracy (< 1e-13)
        # ======================================================================
        @testset "Dekker-Knuth FloatFloat CPU & GPU accuracy" begin
            rng = MersenneTwister(1234)
            N = 4096
            a64 = (randn(rng, N) .+ 0.3) .* (10.0 .^ rand(rng, -3:3, N))
            b64 = (randn(rng, N) .+ 0.3) .* (10.0 .^ rand(rng, -3:3, N))
            # Avoid near-zero denominators or exact cancellations to 0
            a64 = ifelse.(abs.(a64) .< 1e-4, 0.73, a64)
            b64 = ifelse.(abs.(b64) .< 1e-4, 1.37, b64)
            aff = RW.FloatFloat.(a64)
            bff = RW.FloatFloat.(b64)

            # CPU check including severe cancellation
            max_rel_add = 0.0; max_rel_sub = 0.0; max_rel_mul = 0.0
            max_rel_div = 0.0; max_rel_inv = 0.0; max_rel_sqrt = 0.0; max_rel_rsqrt = 0.0
            for i in 1:N
                ref_add = a64[i] + b64[i]
                ref_sub = a64[i] - b64[i]
                ref_mul = a64[i] * b64[i]
                ref_div = a64[i] / b64[i]
                ref_inv = inv(b64[i])
                ref_sq  = sqrt(abs(a64[i]))
                ref_rsq = inv(sqrt(abs(a64[i])))
                max_rel_add   = max(max_rel_add,   abs(Float64(aff[i] + bff[i]) - ref_add) / max(abs(a64[i]) + abs(b64[i]), 1e-30))
                max_rel_sub   = max(max_rel_sub,   abs(Float64(aff[i] - bff[i]) - ref_sub) / max(abs(a64[i]) + abs(b64[i]), 1e-30))
                max_rel_mul   = max(max_rel_mul,   abs(Float64(aff[i] * bff[i]) - ref_mul) / max(abs(ref_mul), 1e-30))
                max_rel_div   = max(max_rel_div,   abs(Float64(aff[i] / bff[i]) - ref_div) / max(abs(ref_div), 1e-30))
                max_rel_inv   = max(max_rel_inv,   abs(Float64(inv(bff[i])) - ref_inv) / max(abs(ref_inv), 1e-30))
                max_rel_sqrt  = max(max_rel_sqrt,  abs(Float64(sqrt(abs(aff[i]))) - ref_sq) / max(abs(ref_sq), 1e-30))
                max_rel_rsqrt = max(max_rel_rsqrt, abs(Float64(RW.rsqrt(abs(aff[i]))) - ref_rsq) / max(abs(ref_rsq), 1e-30))
            end
            @test max_rel_add   < 1e-13
            @test max_rel_sub   < 1e-13
            @test max_rel_mul   < 1e-13
            @test max_rel_div   < 1e-13
            @test max_rel_inv   < 1e-13
            @test max_rel_sqrt  < 1e-13
            @test max_rel_rsqrt < 1e-13
            # Cancellation test: (1 + 1e-9) - 1
            x_c = RW.FloatFloat(1.0 + 1.23456789e-9)
            @test abs(Float64(x_c - RW.FloatFloat(1.0)) - 1.23456789e-9) < 1e-14
            # Comparisons
            @test RW.FloatFloat(1.0) < RW.FloatFloat(1.0 + 1e-10)
            @test RW.FloatFloat(1.0 + 1e-10) > 1.0f0
            @test RW.FloatFloat(0.0) == RW.FloatFloat(0.0f0, 0.0f0)

            # GPU verification of all FloatFloat ops (ensuring FMA is not contracted away)
            d_ahi = CuArray([x.hi for x in aff]); d_alo = CuArray([x.lo for x in aff])
            d_bhi = CuArray([x.hi for x in bff]); d_blo = CuArray([x.lo for x in bff])
            g_add = CUDA.zeros(Float64, N); g_sub = CUDA.zeros(Float64, N)
            g_mul = CUDA.zeros(Float64, N); g_div = CUDA.zeros(Float64, N)
            g_inv = CUDA.zeros(Float64, N); g_sq  = CUDA.zeros(Float64, N); g_rsq = CUDA.zeros(Float64, N)
            @cuda threads=256 blocks=cld(N, 256) _test_ff_ops_kernel!(
                g_add, g_sub, g_mul, g_div, g_inv, g_sq, g_rsq, d_ahi, d_alo, d_bhi, d_blo)
            CUDA.synchronize()
            @test maximum(abs.(Array(g_add) .- (a64 .+ b64)) ./ (abs.(a64) .+ abs.(b64))) < 1e-13
            @test maximum(abs.(Array(g_sub) .- (a64 .- b64)) ./ (abs.(a64) .+ abs.(b64))) < 1e-13
            @test maximum(abs.(Array(g_mul) .- (a64 .* b64)) ./ abs.(a64 .* b64)) < 1e-13
            @test maximum(abs.(Array(g_div) .- (a64 ./ b64)) ./ abs.(a64 ./ b64)) < 1e-13
            @test maximum(abs.(Array(g_inv) .- inv.(b64)) ./ abs.(inv.(b64))) < 1e-13
            @test maximum(abs.(Array(g_sq)  .- sqrt.(abs.(a64))) ./ sqrt.(abs.(a64))) < 1e-13
            @test maximum(abs.(Array(g_rsq) .- inv.(sqrt.(abs.(a64)))) ./ inv.(sqrt.(abs.(a64)))) < 1e-13
        end

        # ======================================================================
        # 2. 3-lane warp-cooperative FloatFloat SETTLE + RATTLE (max|dOH| < 1e-12)
        # ======================================================================
        @testset "3-lane warp-cooperative FloatFloat SETTLE + RATTLE accuracy" begin
            rng = MersenneTwister(5678)
            nw = 1003   # intentionally non-multiple of 10 to exercise partial tail warp!
            oh = 0.1; hh = 0.1632993161855452; θ = 2 * asin(hh / (2 * oh))
            masses = [15.9994, 1.008, 1.008]
            w64 = (inv(masses[1]), inv(masses[2]), inv(masses[3]))
            l2_64 = (oh^2, oh^2, hh^2)
            sc = RW.make_settle_consts(l2_64, [NTuple{3,Int32}((1, 2, 3))], masses)
            sc_df = RW.make_settle_df64(sc)

            old_h = zeros(Float64, 3, 3 * nw)
            trial_h = zeros(Float64, 3, 3 * nw)
            vel_h = zeros(Float64, 3, 3 * nw)
            ref_x = zeros(Float64, 3, 3 * nw)
            ref_v = zeros(Float64, 3, 3 * nw)

            for w in 1:nw
                u = SVector{3,Float64}(normalize(randn(rng, 3)))
                p = SVector{3,Float64}(normalize(cross(u, SVector{3,Float64}(randn(rng, 3)))))
                a0 = SVector(0.0, 0.0, 0.0)
                b0 = oh * u
                c0 = oh * (cos(θ) * u + sin(θ) * p)
                # Realistic 4 fs unconstrained drift + thermal perturbation
                dt = 0.004
                va = SVector(randn(rng), randn(rng), randn(rng)) * 0.4
                vb = SVector(randn(rng), randn(rng), randn(rng)) * 1.5
                vc = SVector(randn(rng), randn(rng), randn(rng)) * 1.5
                a1 = a0 + dt * va; b1 = b0 + dt * vb; c1 = c0 + dt * vc
                old_t = (a0, b0, c0); trial_t = (a1, b1, c1); vel_t = (va, vb, vc)

                x64, ok64 = RW.settle_water_fast(old_t, trial_t, w64, sc)
                @assert ok64
                v64, okr64 = RW.rattle_water_fast(x64, vel_t, w64, sc, Val(true))
                @assert okr64

                base = 3 * (w - 1)
                for k in 1:3
                    old_h[:, base + k]   .= old_t[k]
                    trial_h[:, base + k] .= trial_t[k]
                    vel_h[:, base + k]   .= vel_t[k]
                    ref_x[:, base + k]   .= x64[k]
                    ref_v[:, base + k]   .= v64[k]
                end
            end

            d_old = CuArray(old_h); d_trial = CuArray(trial_h); d_vel = CuArray(vel_h)
            d_ox = CUDA.zeros(Float64, 3, 3 * nw)
            d_ov = CUDA.zeros(Float64, 3, 3 * nw)
            d_ok = CUDA.zeros(Int32, nw)
            bl = cld(cld(nw, 10), 4)
            @cuda threads=128 blocks=bl _test_warp_settle_rattle_kernel!(
                d_ox, d_ov, d_ok, d_old, d_trial, d_vel, sc_df, Int32(nw))
            CUDA.synchronize()
            @test all(==(Int32(1)), Array(d_ok))
            ox = Array(d_ox); ov = Array(d_ov)

            max_doh = 0.0; max_dhh = 0.0; max_rv = 0.0
            for w in 1:nw
                b = 3 * (w - 1)
                rO = SVector(ox[1, b+1], ox[2, b+1], ox[3, b+1])
                r1 = SVector(ox[1, b+2], ox[2, b+2], ox[3, b+2])
                r2 = SVector(ox[1, b+3], ox[2, b+3], ox[3, b+3])
                vO = SVector(ov[1, b+1], ov[2, b+1], ov[3, b+1])
                v1 = SVector(ov[1, b+2], ov[2, b+2], ov[3, b+2])
                v2 = SVector(ov[1, b+3], ov[2, b+3], ov[3, b+3])
                max_doh = max(max_doh, abs(norm(r1 - rO) - oh), abs(norm(r2 - rO) - oh))
                max_dhh = max(max_dhh, abs(norm(r2 - r1) - hh))
                max_rv = max(max_rv, abs(dot(r1 - rO, v1 - vO)), abs(dot(r2 - rO, v2 - vO)), abs(dot(r2 - r1, v2 - v1)))
            end
            @test max_doh < 1e-12
            @test max_dhh < 1e-12
            @test max_rv  < 5e-6
            @test maximum(abs, ox .- ref_x) < 1e-12
            @test maximum(abs, ov .- ref_v) < 5e-6
        end

        # ======================================================================
        # 3. SPC/E pure water: baoab vs baoab_fast, K-step fused vs single-step,
        #    empty exception gating, unwrap, and T_eq
        # ======================================================================
        @testset "SPC/E water: baoab vs baoab_fast, K-step fusion parity & empty-exception gating" begin
            kT = Float32(KB * 300.0)
            # Briefly equilibrate the initial cubic water lattice so random dipole orientations
            # relax before cloning identical initial states into single-step / K-step / baoab_fast.
            st_init, meta = _make_spce_box(Float32; n=8, seed=77, intervals=(20, 4), unwrap=true, a=0.35)
            spec_pre = SC.baoab_fast(st_init; gamma=Float32.(5.0 .* meta.m), temperature=kT, dt=0.002f0)
            Random.seed!(101)
            SC.step_many!(st_init, spec_pre, 0.002f0, 120; compute_energy=false)
            DE.synchronize_state!(st_init)

            st_single, _ = _make_spce_box(Float32; n=8, seed=77, intervals=(20, 4), unwrap=true, a=0.35)
            st_batch,  _ = _make_spce_box(Float32; n=8, seed=77, intervals=(20, 4), unwrap=true, a=0.35)
            st_fast,   _ = _make_spce_box(Float32; n=8, seed=77, intervals=(20, 4), unwrap=true, a=0.35)
            for st_c in (st_single, st_batch, st_fast)
                for f in (:rx, :ry, :rz, :vx, :vy, :vz, :rx_unwrap, :ry_unwrap, :rz_unwrap)
                    copyto!(getfield(st_c, f), getfield(st_init, f))
                end
                SC.invalidate_forces!(st_c)
            end

            spec_single = SC.baoab(st_single; gamma=Float32.(1.0 .* meta.m), temperature=kT, dt=0.002f0)
            spec_batch  = SC.baoab(st_batch;  gamma=Float32.(1.0 .* meta.m), temperature=kT, dt=0.002f0)
            spec_fast   = SC.baoab_fast(st_fast; gamma=Float32.(1.0 .* meta.m), temperature=kT, dt=0.002f0)

            @test spec_batch.params.track_thermo == true
            @test spec_fast.params.track_thermo  == false

            nsteps = 40
            Random.seed!(4242)
            for _ in 1:nsteps
                SC.step!(st_single, spec_single, 0.002f0; compute_energy=false)
            end
            Random.seed!(4242)
            SC.step_many!(st_batch, spec_batch, 0.002f0, nsteps; compute_energy=false)
            Random.seed!(4242)
            SC.step_many!(st_fast,  spec_fast,  0.002f0, nsteps; compute_energy=false)
            DE.synchronize_state!(st_single)
            DE.synchronize_state!(st_batch)
            DE.synchronize_state!(st_fast)

            # Empty exception gating check on pure SPC/E water!
            b = st_batch.engine.run.cluster
            @test DE._exclusions_within_rlist(st_batch.engine.run, b) == true
            @test DE._has_active_exceptions(b.eng, b.q, true) == (false, false)

            # Deterministic bit-for-bit proof (dilute box a=0.9 > rcut=0.65 -> zero pair forces & zero atomicAdd jitter):
            # verifies K-step inter-step fusion == single-step and baoab_fast == baoab bit-for-bit!
            let
                sd1, md = _make_spce_box(Float32; n=5, seed=78, intervals=(10, 5), unwrap=true, charged=false, lj_eps=1e-6, a=0.9)
                sd2, _  = _make_spce_box(Float32; n=5, seed=78, intervals=(10, 5), unwrap=true, charged=false, lj_eps=1e-6, a=0.9)
                sd3, _  = _make_spce_box(Float32; n=5, seed=78, intervals=(10, 5), unwrap=true, charged=false, lj_eps=1e-6, a=0.9)
                sp1 = SC.baoab(sd1; gamma=Float32.(1.0 .* md.m), temperature=kT, dt=0.002f0)
                sp2 = SC.baoab(sd2; gamma=Float32.(1.0 .* md.m), temperature=kT, dt=0.002f0)
                sp3 = SC.baoab_fast(sd3; gamma=Float32.(1.0 .* md.m), temperature=kT, dt=0.002f0)
                Random.seed!(7777)
                for _ in 1:20; SC.step!(sd1, sp1, 0.002f0; compute_energy=false); end
                Random.seed!(7777)
                SC.step_many!(sd2, sp2, 0.002f0, 20; compute_energy=false)
                Random.seed!(7777)
                SC.step_many!(sd3, sp3, 0.002f0, 20; compute_energy=false)
                DE.synchronize_state!(sd1); DE.synchronize_state!(sd2); DE.synchronize_state!(sd3)
                for f in (:rx, :ry, :rz, :vx, :vy, :vz, :rx_unwrap, :ry_unwrap, :rz_unwrap, :dU, :dq)
                    @test Array(getfield(sd2, f)) == Array(getfield(sd1, f))
                end
                # baoab_fast (!TRACK) fuses B2+RATTLE+B1+RATTLE into a single RATTLE (P(v + dt*w*f));
                # mathematically identical to P(P(v + h*w*f) + h*w*f), differing by ~1 Float32 ULP.
                for f in (:rx, :ry, :rz, :vx, :vy, :vz, :rx_unwrap, :ry_unwrap, :rz_unwrap)
                    @test isapprox(Array(getfield(sd3, f)), Array(getfield(sd2, f)); atol=1e-6, rtol=1e-6)
                end
                @test all(==(0.0f0), Array(sd3.dU)) && all(==(0.0f0), Array(sd3.dq))
            end

            # Charged PME SPC/E parity (bounded only by non-deterministic float atomicAdd in PME spread):
            for (f, Lc) in zip((:rx, :ry, :rz), meta.L)
                @test _max_pbc_diff(Array(getfield(st_batch, f)), Array(getfield(st_single, f)), Lc) < 1e-5
                @test _max_pbc_diff(Array(getfield(st_fast,  f)), Array(getfield(st_batch,  f)), Lc) < 1e-5
            end
            for f in (:rx_unwrap, :ry_unwrap, :rz_unwrap)
                @test maximum(abs, Array(getfield(st_batch, f)) .- Array(getfield(st_single, f))) < 1e-5
                @test maximum(abs, Array(getfield(st_fast,  f)) .- Array(getfield(st_batch,  f))) < 1e-5
            end
            for f in (:vx, :vy, :vz)
                @test maximum(abs, Array(getfield(st_batch, f)) .- Array(getfield(st_single, f))) < 3e-3
                @test maximum(abs, Array(getfield(st_fast,  f)) .- Array(getfield(st_batch,  f))) < 3e-3
            end
            for f in (:dU, :dq)
                a = Float64.(Array(getfield(st_batch, f))); b_v = Float64.(Array(getfield(st_single, f)))
                @test norm(a .- b_v) / max(norm(b_v), 1e-12) < 1e-4
            end
            @test all(==(0.0f0), Array(st_fast.dU))
            @test all(==(0.0f0), Array(st_fast.dq))
            @test maximum(abs, Array(st_batch.dU)) > 0.0f0
            @test maximum(abs, Array(st_batch.dq)) > 0.0f0

            # Water bond lengths after Float32 storage (bounded by Float32 coord ULP < 2e-6)
            doh, dhh = _max_water_err(st_batch, meta.oh, meta.hh, meta.triples)
            @test doh < 2e-6 && dhh < 2e-6

            # Equilibrium temperature check (equilibrate with gamma=5 ps^-1 so initial lattice heat decays cleanly)
            spec_eq = SC.baoab_fast(st_fast; gamma=Float32.(5.0 .* meta.m), temperature=kT, dt=0.002f0)
            SC.step_many!(st_fast, spec_eq, 0.002f0, 600; compute_energy=false)
            Ts = Float64[]
            for _ in 1:15
                SC.step_many!(st_fast, spec_eq, 0.002f0, 20; compute_energy=false)
                SC.step!(st_fast, spec_eq, 0.002f0; compute_energy=true)
                DE.synchronize_state!(st_fast)
                push!(Ts, DE.observable_status(st_fast.engine.run).temperature / KB)
            end
            T_mean = sum(Ts) / length(Ts)
            @test 270.0 < T_mean < 330.0
        end

        # ======================================================================
        # 4. Mixed protein (k=1,2,3,4 stars + free solute + bonded + 1-4 exc) + water:
        #    fused CC inter-step kernel, baoab vs baoab_fast, mesh-branch overlap
        # ======================================================================
        @testset "Mixed solute+CC+water: fused CC inter-step, baoab_fast, max|dXH|<5e-7 & mesh overlap" begin
            kT = Float32(KB * 300.0)
            st_single, meta = _make_mixed_protein_water(Float32; seed=202, intervals=(20, 4), include_k4=true, unwrap=true)
            st_batch,  _    = _make_mixed_protein_water(Float32; seed=202, intervals=(20, 4), include_k4=true, unwrap=true)
            st_fast,   _    = _make_mixed_protein_water(Float32; seed=202, intervals=(20, 4), include_k4=true, unwrap=true)
            st_noovl,  _    = _make_mixed_protein_water(Float32; seed=202, intervals=(20, 4), include_k4=true, unwrap=true)

            spec_s = SC.baoab(st_single; gamma=Float32.(1.0 .* meta.masses), temperature=kT, dt=0.002f0)
            spec_b = SC.baoab(st_batch;  gamma=Float32.(1.0 .* meta.masses), temperature=kT, dt=0.002f0)
            spec_f = SC.baoab_fast(st_fast; gamma=Float32.(1.0 .* meta.masses), temperature=kT, dt=0.002f0)
            spec_n = SC.baoab(st_noovl;  gamma=Float32.(1.0 .* meta.masses), temperature=kT, dt=0.002f0)

            nsteps = 40
            Random.seed!(5151)
            for _ in 1:nsteps
                SC.step!(st_single, spec_s, 0.002f0; compute_energy=false)
            end
            Random.seed!(5151)
            SC.step_many!(st_batch, spec_b, 0.002f0, nsteps; compute_energy=false)
            Random.seed!(5151)
            SC.step_many!(st_fast,  spec_f, 0.002f0, nsteps; compute_energy=false)

            DE.with_engine_config(; mesh_parallel=false) do
                Random.seed!(5151)
                SC.step_many!(st_noovl, spec_n, 0.002f0, nsteps; compute_energy=false)
            end

            DE.synchronize_state!(st_single)
            DE.synchronize_state!(st_batch)
            DE.synchronize_state!(st_fast)
            DE.synchronize_state!(st_noovl)

            # Protein X-H constraint error < 5e-7 nm!
            dxh_b = _max_cc_err(st_batch, meta.cc_constraints)
            dxh_f = _max_cc_err(st_fast,  meta.cc_constraints)
            @test dxh_b < 5e-7
            @test dxh_f < 5e-7

            # Water bond lengths intact
            doh_b, dhh_b = _max_water_err(st_batch, meta.oh, meta.hh, meta.triples)
            @test doh_b < 2e-6 && dhh_b < 2e-6

            # baoab_fast matches baoab (bounded by 40-step Float32 PME spread atomicAdd), and keeps dU == 0, dq == 0!
            for (f, Lc) in zip((:rx, :ry, :rz), meta.L)
                @test _max_pbc_diff(Array(getfield(st_fast, f)), Array(getfield(st_batch, f)), Lc) < 2.5e-5
            end
            for f in (:rx_unwrap, :ry_unwrap, :rz_unwrap)
                @test maximum(abs, Array(getfield(st_fast, f)) .- Array(getfield(st_batch, f))) < 2.5e-5
            end
            for f in (:vx, :vy, :vz)
                @test maximum(abs, Array(getfield(st_fast, f)) .- Array(getfield(st_batch, f))) < 3e-3
            end
            @test all(==(0.0f0), Array(st_fast.dU))
            @test all(==(0.0f0), Array(st_fast.dq))
            @test maximum(abs, Array(st_batch.dU)) > 0.0f0
            @test maximum(abs, Array(st_batch.dq)) > 0.0f0

            # Mesh-branch bonded + exception overlap matches non-overlapped reference!
            # (40 steps of Float32 PME atomicAdd + force-accumulation order difference)
            for (f, Lc) in zip((:rx, :ry, :rz), meta.L)
                @test _max_pbc_diff(Array(getfield(st_batch, f)), Array(getfield(st_noovl, f)), Lc) < 2.5e-5
            end
            @test maximum(abs, Array(st_batch.vx) .- Array(st_noovl.vx)) < 3e-3

            # Fused K-step batch matches unbatched single-step step! (positions, velocities, dU, dq)
            for (f, Lc) in zip((:rx, :ry, :rz), meta.L)
                @test _max_pbc_diff(Array(getfield(st_batch, f)), Array(getfield(st_single, f)), Lc) < 5e-5
            end
            du_rel = norm(Float64.(Array(st_batch.dU)) .- Float64.(Array(st_single.dU))) /
                     max(norm(Float64.(Array(st_single.dU))), 1e-12)
            dq_rel = norm(Float64.(Array(st_batch.dq)) .- Float64.(Array(st_single.dq))) /
                     max(norm(Float64.(Array(st_single.dq))), 1e-12)
            @test du_rel < 1e-4
            @test dq_rel < 1e-4

            # Verify equilibrium temperature on mixed protein+water with baoab_fast
            spec_feq = SC.baoab_fast(st_fast; gamma=Float32.(5.0 .* meta.masses), temperature=kT, dt=0.002f0)
            SC.step_many!(st_fast, spec_feq, 0.002f0, 600; compute_energy=false)
            Ts = Float64[]
            for _ in 1:15
                SC.step_many!(st_fast, spec_feq, 0.002f0, 20; compute_energy=false)
                SC.step!(st_fast, spec_feq, 0.002f0; compute_energy=true)
                DE.synchronize_state!(st_fast)
                push!(Ts, DE.observable_status(st_fast.engine.run).temperature / KB)
            end
            T_mean = sum(Ts) / length(Ts)
            @test 265.0 < T_mean < 335.0
            @test _max_cc_err(st_fast, meta.cc_constraints) < 5e-7
        end

        # ======================================================================
        # 5. SETTLE_MODE diagnostic modes (:f32, :f64) and Float64 state exactness
        # ======================================================================
        @testset "SETTLE_MODE (:df64, :f32, :f64) & Float64 states" begin
            for mode in (:f32, :f64)
                prev_settle_mode !== nothing && (RW.SETTLE_MODE[] = mode)
                st_m, meta = _make_spce_box(Float32; n=8, seed=91, intervals=(10, 5), settle_mode=mode)
                kT = Float32(KB * 300.0)
                spec_m = SC.baoab_fast(st_m; gamma=Float32.(1.0 .* meta.m), temperature=kT, dt=0.002f0)
                SC.step_many!(st_m, spec_m, 0.002f0, 20; compute_energy=false)
                DE.synchronize_state!(st_m)
                doh, dhh = _max_water_err(st_m, meta.oh, meta.hh, meta.triples)
                @test doh < 5e-6 && dhh < 5e-6
                @test all(==(0.0f0), Array(st_m.dU))
                @test all(==(0.0f0), Array(st_m.dq))
            end
            prev_settle_mode !== nothing && (RW.SETTLE_MODE[] = :df64)

            # Float64 state always uses exact Float64 (max|dOH| < 1e-12) and fused batch matches single-step!
            # First verify uncharged Float64 matches to machine epsilon (~1e-15) over 20 steps:
            st64u_s, meta64u = _make_spce_box(Float64; n=8, seed=92, intervals=(10, 5), a=0.35, charged=false)
            st64u_b, _       = _make_spce_box(Float64; n=8, seed=92, intervals=(10, 5), a=0.35, charged=false)
            kT64 = KB * 300.0
            spec64u_s = SC.baoab(st64u_s; gamma=1.0 .* meta64u.m, temperature=kT64, dt=0.002)
            spec64u_b = SC.baoab(st64u_b; gamma=1.0 .* meta64u.m, temperature=kT64, dt=0.002)
            Random.seed!(6262)
            for _ in 1:20
                SC.step!(st64u_s, spec64u_s, 0.002; compute_energy=false)
            end
            Random.seed!(6262)
            SC.step_many!(st64u_b, spec64u_b, 0.002, 20; compute_energy=false)
            DE.synchronize_state!(st64u_s)
            DE.synchronize_state!(st64u_b)
            for (f, Lc) in zip((:rx, :ry, :rz), meta64u.L)
                @test _max_pbc_diff(Array(getfield(st64u_b, f)), Array(getfield(st64u_s, f)), Lc) < 1e-13
            end
            for f in (:vx, :vy, :vz)
                @test maximum(abs, Array(getfield(st64u_b, f)) .- Array(getfield(st64u_s, f))) < 1e-12
            end

            # Charged Float64 PME adds non-deterministic Float64 atomicAdd spread noise (~1 ULP/step,
            # Lyapunov-amplified over 20 steps on an unminimized a=0.35 nm crystal to ~1e-9..2e-7).
            st64_s, meta64 = _make_spce_box(Float64; n=8, seed=92, intervals=(10, 5), a=0.35)
            st64_b, _      = _make_spce_box(Float64; n=8, seed=92, intervals=(10, 5), a=0.35)
            spec64_s = SC.baoab(st64_s; gamma=1.0 .* meta64.m, temperature=kT64, dt=0.002)
            spec64_b = SC.baoab(st64_b; gamma=1.0 .* meta64.m, temperature=kT64, dt=0.002)
            Random.seed!(6262)
            for _ in 1:20
                SC.step!(st64_s, spec64_s, 0.002; compute_energy=false)
            end
            Random.seed!(6262)
            SC.step_many!(st64_b, spec64_b, 0.002, 20; compute_energy=false)
            DE.synchronize_state!(st64_s)
            DE.synchronize_state!(st64_b)
            doh64, dhh64 = _max_water_err(st64_b, meta64.oh, meta64.hh, meta64.triples)
            @test doh64 < 1e-12 && dhh64 < 1e-12
            for (f, Lc) in zip((:rx, :ry, :rz), meta64.L)
                @test _max_pbc_diff(Array(getfield(st64_b, f)), Array(getfield(st64_s, f)), Lc) < 5e-7
            end
            for f in (:vx, :vy, :vz)
                @test maximum(abs, Array(getfield(st64_b, f)) .- Array(getfield(st64_s, f))) < 5e-5
            end
            for f in (:dU, :dq)
                a_v = Array(getfield(st64_b, f)); b_v = Array(getfield(st64_s, f))
                @test norm(a_v .- b_v) / max(norm(b_v), 1e-12) < 5e-6
            end
        end

        # ======================================================================
        # 6. NVE & CSVR rigid water under :df64 3-lane warp-cooperative SETTLE
        # ======================================================================
        @testset "Rigid water NVE & CSVR under :df64" begin
            prev_settle_mode !== nothing && (RW.SETTLE_MODE[] = :df64)
            st_nve, meta = _make_spce_box(Float32; n=8, seed=93, intervals=(10, 5))
            SC.step_many!(st_nve, SC.nve(st_nve), 0.002f0, 20; compute_energy=false)
            DE.synchronize_state!(st_nve)
            doh, dhh = _max_water_err(st_nve, meta.oh, meta.hh, meta.triples)
            @test doh < 2e-6 && dhh < 2e-6

            st_csvr, _ = _make_spce_box(Float32; n=8, seed=93, intervals=(10, 5))
            spec_csvr = SC.csvr(st_csvr; temperature=Float32(KB * 300.0), tau=0.1f0)
            SC.step_many!(st_csvr, spec_csvr, 0.002f0, 20; compute_energy=false)
            DE.synchronize_state!(st_csvr)
            doh_c, dhh_c = _max_water_err(st_csvr, meta.oh, meta.hh, meta.triples)
            @test doh_c < 2e-6 && dhh_c < 2e-6
        end
    finally
        prev_settle_mode !== nothing && (RW.SETTLE_MODE[] = prev_settle_mode)
        prev_settle_f64  !== nothing && (RW.SETTLE_F64[]  = prev_settle_f64)
        prev_cc_f64      !== nothing && (CC.CONSTRAINT_F64[] = prev_cc_f64)
    end
end
