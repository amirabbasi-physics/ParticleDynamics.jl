module CellMatrixGPUChecks

using Test
using CUDA
using LinearAlgebra
using Random
using ParticleDynamics

const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const WF = ParticleDynamics.Workflow

_relF(a, b) = norm(a .- b) / max(norm(b), 1e-30)
_relS(a, b) = abs(a - b) / max(abs(b), 1e-30)

# Build synthetic rigid-water box (SPC/E-like O, H1, H2) on a jittered lattice
function _make_water_system(n_side::Int; L_per_mol::Float64=0.312, jitter::Float64=0.04, seed::Int=42)
    rng = MersenneTwister(seed)
    nmol = n_side^3
    N = 3 * nmol
    L = n_side * L_per_mol
    box = (L, L, L)
    R = zeros(Float64, 3, N)
    q = zeros(Float64, N)
    typ = Vector{Int32}(undef, N)
    waters = Vector{NTuple{3,Int}}(undef, nmol)
    ex_pairs = Tuple{Int32,Int32,Float64}[]
    oh = 0.100
    ang = 109.47 * pi / 180
    idx = 0
    for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
        idx += 1
        o = 3 * idx - 2; h1 = o + 1; h2 = o + 2
        waters[idx] = (o, h1, h2)
        ox = (ix + 0.5) * L_per_mol - 0.5 * L + jitter * randn(rng)
        oy = (iy + 0.5) * L_per_mol - 0.5 * L + jitter * randn(rng)
        oz = (iz + 0.5) * L_per_mol - 0.5 * L + jitter * randn(rng)
        R[:, o] .= (ox, oy, oz)
        # Random orientation
        u = randn(rng, 3); u ./= norm(u)
        v = randn(rng, 3); v .-= dot(v, u) .* u; v ./= norm(v)
        d1 = oh .* u
        d2 = oh .* (cos(ang) .* u .+ sin(ang) .* v)
        R[:, h1] .= R[:, o] .+ d1
        R[:, h2] .= R[:, o] .+ d2
        q[o] = -0.8476; q[h1] = 0.4238; q[h2] = 0.4238
        typ[o] = Int32(1); typ[h1] = Int32(2); typ[h2] = Int32(2)
        push!(ex_pairs, (Int32(o), Int32(h1), 0.0), (Int32(o), Int32(h2), 0.0), (Int32(h1), Int32(h2), 0.0))
    end
    sig = [0.316557 0.0; 0.0 0.0]
    eps = [0.650629 0.0; 0.0 0.0]
    return (; N, box, R, q, typ, waters, ex_pairs, sig, eps)
end

# Build 5M NaCl in water (O, H, Na, Cl -> 4 types, 3 active LJ + 1 zero-LJ H)
function _make_nacl_system(n_side::Int; L_per_mol::Float64=0.335, seed::Int=77)
    rng = MersenneTwister(seed)
    nsites = n_side^3
    L = n_side * L_per_mol
    box = (L, L, L)
    # Place ions on well-separated checkerboard sublattice sites so Cl- (sigma=0.483 nm)
    # never sits directly adjacent to another Cl- on the initial lattice
    site_kind = fill(Int8(0), nsites)
    even_sites = Int[]; odd_sites = Int[]
    s0 = 0
    for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
        s0 += 1
        if iseven(ix + iy + iz) && iseven(ix) && iseven(iy)
            push!(even_sites, s0)
        elseif isodd(ix + iy + iz)
            push!(odd_sites, s0)
        end
    end
    shuffle!(rng, even_sites); shuffle!(rng, odd_sites)
    n_ion_pairs = min(max(1, nsites ÷ 10), length(even_sites), length(odd_sites))
    for k in 1:n_ion_pairs
        site_kind[odd_sites[k]]  = Int8(1) # Na
        site_kind[even_sites[k]] = Int8(2) # Cl (min Cl-Cl spacing >= 2*L_per_mol = 0.67 nm)
    end
    R_cols = Vector{NTuple{3,Float64}}()
    q = Float64[]
    typ = Int32[]
    waters = NTuple{3,Int}[]
    ex_pairs = Tuple{Int32,Int32,Float64}[]
    oh = 0.100; ang = 109.47 * pi / 180
    s = 0
    for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
        s += 1
        cx = (ix + 0.5) * L_per_mol - 0.5 * L + 0.02 * randn(rng)
        cy = (iy + 0.5) * L_per_mol - 0.5 * L + 0.02 * randn(rng)
        cz = (iz + 0.5) * L_per_mol - 0.5 * L + 0.02 * randn(rng)
        if site_kind[s] == Int8(0)
            o = length(q) + 1; h1 = o + 1; h2 = o + 2
            u = randn(rng, 3); u ./= norm(u)
            v = randn(rng, 3); v .-= dot(v, u) .* u; v ./= norm(v)
            push!(R_cols, (cx, cy, cz))
            push!(R_cols, (cx + oh * u[1], cy + oh * u[2], cz + oh * u[3]))
            push!(R_cols, (cx + oh * (cos(ang) * u[1] + sin(ang) * v[1]),
                           cy + oh * (cos(ang) * u[2] + sin(ang) * v[2]),
                           cz + oh * (cos(ang) * u[3] + sin(ang) * v[3])))
            append!(q, (-0.8476, 0.4238, 0.4238))
            append!(typ, (Int32(1), Int32(2), Int32(2)))
            push!(waters, (o, h1, h2))
            push!(ex_pairs, (Int32(o), Int32(h1), 0.0), (Int32(o), Int32(h2), 0.0), (Int32(h1), Int32(h2), 0.0))
        elseif site_kind[s] == Int8(1)
            push!(R_cols, (cx, cy, cz)); push!(q, 1.0); push!(typ, Int32(3))
        else
            push!(R_cols, (cx, cy, cz)); push!(q, -1.0); push!(typ, Int32(4))
        end
    end
    N = length(q)
    R = zeros(Float64, 3, N)
    for i in 1:N
        R[1, i], R[2, i], R[3, i] = R_cols[i]
    end
    tsig = [0.316557, 0.0, 0.215954, 0.483045]
    teps = [0.650629, 0.0, 1.47545, 0.0534924]
    sig = [teps[a] > 0 && teps[b] > 0 ? 0.5 * (tsig[a] + tsig[b]) : 0.0 for a in 1:4, b in 1:4]
    eps = [sqrt(teps[a] * teps[b]) for a in 1:4, b in 1:4]
    return (; N, box, R, q, typ, waters, ex_pairs, sig, eps)
end

# Build biomolecular solute + water system with:
#   - 18 LJ types (triggers LJ_LB_SHARED since 18*18 = 324 > 256), including zero-LJ H types
#   - 1-2 / 1-3 zero exclusions, 1-4 scaled Coulomb (0.8333) + scaled LJ (0.5)
#   - explicit long-range exclusions (`|j - i| > 31`) exercising `CM_HAS_LONG_BIT` + CSR overflow
#   - bonded LJ-excluded pair keeping full Coulomb (`coul_scale = 1.0`, exercises `coul_shift`)
function _make_bio_system(; seed::Int=101)
    rng = MersenneTwister(seed)
    L = 4.2
    box = (L, L, L)
    # 120-atom polymer chain (40 residues x 3 atoms: heavy1, heavy2, zero-LJ H) + 600 waters
    n_sol = 120
    n_wat = 600
    N = n_sol + 3 * n_wat
    R = zeros(Float64, 3, N)
    q = zeros(Float64, N)
    typ = Vector{Int32}(undef, N)
    # 18 types: types 1..15 heavy (active LJ), type 16 water O (active LJ), types 17..18 zero-LJ H
    tsig = [i <= 15 ? (0.28 + 0.01 * i) : (i == 16 ? 0.316557 : 0.0) for i in 1:18]
    teps = [i <= 15 ? (0.15 + 0.04 * i) : (i == 16 ? 0.650629 : 0.0) for i in 1:18]
    sig = [teps[a] > 0 && teps[b] > 0 ? 0.5 * (tsig[a] + tsig[b]) : 0.0 for a in 1:18, b in 1:18]
    eps = [sqrt(teps[a] * teps[b]) for a in 1:18, b in 1:18]

    # Place solute chain on a relaxed 3D helix inside [-1.5, 1.5]^3
    for i in 1:n_sol
        th = 0.45 * i
        R[1, i] = 0.85 * cos(th) + 0.02 * randn(rng)
        R[2, i] = 0.85 * sin(th) + 0.02 * randn(rng)
        R[3, i] = -1.5 + 3.0 * (i - 1) / (n_sol - 1) + 0.02 * randn(rng)
        if i % 3 == 0
            typ[i] = Int32(17) # zero-LJ solute H
            q[i] = 0.35
        elseif i % 3 == 1
            typ[i] = Int32(((i - 1) ÷ 3) % 15 + 1)
            q[i] = -0.45
        else
            typ[i] = Int32(((i - 1) ÷ 3 + 5) % 15 + 1)
            q[i] = 0.10
        end
    end

    bonded = Tuple{Int32,Int32}[]
    coul_exc = Tuple{Int32,Int32,Float64}[]
    lj_exc = Tuple{Int32,Int32,Float64}[]

    # 1-2 bonds, 1-3 angles, 1-4 torsions along the solute chain
    for i in 1:(n_sol - 1)
        push!(bonded, (Int32(i), Int32(i + 1)))
        if i % 10 != 0
            push!(coul_exc, (Int32(i), Int32(i + 1), 0.0))
        end
        # Note: when i % 10 == 0, pair is bonded (LJ-excluded) but NOT in coul_exc -> full Coulomb + coul_shift!
    end
    for i in 1:(n_sol - 2)
        push!(bonded, (Int32(i), Int32(i + 2)))
        push!(coul_exc, (Int32(i), Int32(i + 2), 0.0))
    end
    for i in 1:(n_sol - 3)
        push!(coul_exc, (Int32(i), Int32(i + 3), 5.0 / 6.0))
        push!(lj_exc, (Int32(i), Int32(i + 3), 0.5))
    end
    # Explicit long-range disulfide / ring exclusions (`|j - i| > 31`)
    for (a, b) in ((1, 45), (5, 70), (12, 95), (20, 118))
        push!(bonded, (Int32(a), Int32(b)))
        push!(coul_exc, (Int32(a), Int32(b), 0.0))
    end
    # Long-range 1-4 scaled pair (`|j - i| > 31`)
    push!(coul_exc, (Int32(2), Int32(46), 0.5))
    push!(lj_exc, (Int32(2), Int32(46), 0.5))

    # Place waters on a clean 10x10x10 grid skipping sites that clash with the solute helix
    waters = NTuple{3,Int}[]
    water_O = Vector{NTuple{3,Float64}}()
    for gz in 0:9, gy in 0:9, gx in 0:9
        length(water_O) >= n_wat && break
        ox = -0.5 * L + (gx + 0.5) * (L / 10) + 0.015 * randn(rng)
        oy = -0.5 * L + (gy + 0.5) * (L / 10) + 0.015 * randn(rng)
        oz = -0.5 * L + (gz + 0.5) * (L / 10) + 0.015 * randn(rng)
        clash = false
        for i in 1:n_sol
            dx = ox - R[1, i]; dy = oy - R[2, i]; dz = oz - R[3, i]
            if dx * dx + dy * dy + dz * dz < 0.12
                clash = true; break
            end
        end
        clash && continue
        push!(water_O, (ox, oy, oz))
    end
    n_wat = length(water_O)
    N = n_sol + 3 * n_wat
    R_full = zeros(Float64, 3, N); R_full[:, 1:n_sol] .= R[:, 1:n_sol]; R = R_full
    q_full = zeros(Float64, N); q_full[1:n_sol] .= q[1:n_sol]; q = q_full
    typ_full = Vector{Int32}(undef, N); typ_full[1:n_sol] .= typ[1:n_sol]; typ = typ_full
    oh = 0.09572; ang = 104.52 * pi / 180
    for w in 1:n_wat
        o = n_sol + 3 * (w - 1) + 1; h1 = o + 1; h2 = o + 2
        push!(waters, (o, h1, h2))
        ox, oy, oz = water_O[w]
        R[:, o] .= (ox, oy, oz)
        u = randn(rng, 3); u ./= norm(u)
        v = randn(rng, 3); v .-= dot(v, u) .* u; v ./= norm(v)
        R[:, h1] .= R[:, o] .+ oh .* u
        R[:, h2] .= R[:, o] .+ oh .* (cos(ang) .* u .+ sin(ang) .* v)
        q[o] = -0.834; q[h1] = 0.417; q[h2] = 0.417
        typ[o] = Int32(16); typ[h1] = Int32(18); typ[h2] = Int32(18)
        push!(coul_exc, (Int32(o), Int32(h1), 0.0), (Int32(o), Int32(h2), 0.0), (Int32(h1), Int32(h2), 0.0))
    end
    return (; N, box, R, q, typ, waters, bonded, coul_exc, lj_exc, sig, eps)
end

function _build_coul_only_csr(::Type{T}, N::Int, ex_pairs) where {T}
    counts = zeros(Int32, N)
    for (i, j, _) in ex_pairs
        counts[i] += 1; counts[j] += 1
    end
    exo = Vector{Int32}(undef, N + 1); exo[1] = 1
    for i in 1:N; exo[i + 1] = exo[i] + counts[i]; end
    cur = copy(exo[1:N])
    exj = Vector{Int32}(undef, exo[end] - 1)
    exs = Vector{T}(undef, exo[end] - 1)
    for (i, j, s) in ex_pairs
        exj[cur[i]] = j; exs[cur[i]] = T(s); cur[i] += 1
        exj[cur[j]] = i; exs[cur[j]] = T(s); cur[j] += 1
    end
    return (CuArray(exo), CuArray(exj), CuArray(exs))
end

# Build matched `ClusterPairEngine` and `CellMatrixEngine` and compare all modes
function _compare_engines(::Type{T}, sys; rc::Float64, disp::Bool=false,
                          vdw_mod::Symbol=:none, eshift::Float64=0.0,
                          lj_shift::Bool=false, use_lj_excl::Bool=false,
                          pass_waters::Bool=false, force_acc::Symbol=:fixed64,
                          cm_skin::Float64=0.04) where {T}
    N = sys.N; box = sys.box
    rx = CuArray(T.(sys.R[1, :])); ry = CuArray(T.(sys.R[2, :])); rz = CuArray(T.(sys.R[3, :]))
    q  = CuArray(T.(sys.q))
    typ = CuArray(sys.typ)

    nt = size(sys.sig, 1)
    rcm = [sys.eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
    lj = (table=CP.lj_type_table(sys.sig, sys.eps, rcm; T=T, shift=lj_shift),
          ntypes=nt, sigma=sys.sig, epsilon=sys.eps, rcut=rcm, shift=lj_shift, wca=false)

    c_sp = ES.C2ProlateSplit(rc, 5.0)
    coul = CP.coulomb_polynomial(c_sp, 138.93545764498226; T=T, cutoff=rc, eshift=eshift)
    selfc = ES.self_coefficient(c_sp)

    disp_sp = disp ? ES.C2ProlateDispersionSplit(rc, 5.0) : nothing
    disp_poly = disp ? CP.dispersion_polynomial(disp_sp; T=T, cutoff=rc) : nothing
    dselfc = disp ? ES.dispersion_self_coefficient(disp_sp) : 0.0

    ljsw = vdw_mod === :none ? CP.no_lj_switch(T) : CP.lj_cluster_switch(T, 0.8 * rc, rc, vdw_mod)

    if use_lj_excl
        bonded = haskey(sys, :bonded) ? sys.bonded : Tuple{Int32,Int32}[]
        lj_exc = haskey(sys, :lj_exc) ? sys.lj_exc : Tuple{Int32,Int32,Float64}[]
        coul_exc = haskey(sys, :coul_exc) ? sys.coul_exc : sys.ex_pairs
        ex, corr = CP.bond_exclusion_rows(T, N, bonded, coul_exc; coulomb=true, typ=typ, lj_exceptions=lj_exc)
        lj_excluded = true
    else
        coul_exc = haskey(sys, :coul_exc) ? sys.coul_exc : sys.ex_pairs
        ex = _build_coul_only_csr(T, N, coul_exc)
        corr = nothing
        lj_excluded = false
    end

    cp_eng = CP.ClusterPairEngine(T, N, box; lj=lj, coulomb=coul, selfc=selfc,
                                  rmax=rc, skin=0.15, prune_buffer=0.075,
                                  exceptions=ex, lj_excluded=lj_excluded, corrections=corr,
                                  dispersion=disp_poly, dselfc=dselfc, ljsw=ljsw,
                                  force_accumulation=force_acc)
    cm_eng = CP.CellMatrixEngine(T, N, box; lj=lj, coulomb=coul, selfc=selfc,
                                 rmax=rc, skin=cm_skin, exceptions=ex, lj_excluded=lj_excluded, corrections=corr,
                                 dispersion=disp_poly, dselfc=dselfc, ljsw=ljsw,
                                 typ=typ, waters=pass_waters ? sys.waters : nothing,
                                 force_accumulation=force_acc)

    # Buffers
    fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
    E1  = CUDA.zeros(T, N); V1  = CUDA.zeros(T, N, 6)
    fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N); fz2 = CUDA.zeros(T, N)
    E2  = CUDA.zeros(T, N); V2  = CUDA.zeros(T, N, 6)

    # --- 1. Val(:full) parity ---
    CP.compute!(cp_eng, rx, ry, rz, q, typ, fx1, fy1, fz1, E1, V1, box, true)
    CP.compute!(cm_eng, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, box, Val(:full))
    CUDA.synchronize()

    F_cp = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
    F_cm = vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))')
    E_cp = sum(Float64, Array(E1))
    E_cm = sum(Float64, Array(E2))
    V_cp = vec(sum(Float64.(Array(V1)); dims=1))
    V_cm = vec(sum(Float64.(Array(V2)); dims=1))

    # --- 2. Val(:none) + trace=true parity ---
    fill!(cp_eng.vtrace, 0.0); fill!(cm_eng.vtrace, 0.0)
    fill!(fx1, zero(T)); fill!(fy1, zero(T)); fill!(fz1, zero(T))
    fill!(fx2, zero(T)); fill!(fy2, zero(T)); fill!(fz2, zero(T))
    CP.enqueue_pairs!(cp_eng, Val(:none), Val(false); trace=true)
    CP.enqueue_scatter!(cp_eng, rx, ry, rz, q, fx1, fy1, fz1, E1, V1, Val(:none); trace=true)
    CP.compute_forces!(cm_eng, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, Val(:none); trace=true)
    CUDA.synchronize()
    F_cp_noE = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
    F_cm_noE = vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))')
    vt_cp = Array(cp_eng.vtrace)[1]
    vt_cm = Array(cm_eng.vtrace)[1]

    # --- 3. Val(:scalar) parity on BOTH ClusterPairEngine and CellMatrixEngine ---
    # Fill E1, V1, E2, V2 with sentinel values to verify Val(:scalar) NEVER touches Epot/V!
    sentinel = T(-12345.0)
    fill!(E1, sentinel); fill!(V1, sentinel)
    fill!(E2, sentinel); fill!(V2, sentinel)
    fill!(fx1, zero(T)); fill!(fy1, zero(T)); fill!(fz1, zero(T))
    fill!(fx2, zero(T)); fill!(fy2, zero(T)); fill!(fz2, zero(T))
    CP.enqueue_pairs!(cp_eng, Val(:scalar), Val(false))
    CP.enqueue_scatter!(cp_eng, rx, ry, rz, q, fx1, fy1, fz1, E1, V1, Val(:scalar))
    CP.compute_forces!(cm_eng, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, Val(:scalar))
    CUDA.synchronize()

    F_cp_sc = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
    F_cm_sc = vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))')
    Esc_cp = Array(cp_eng.E_scalar)[1]
    Esc_cm = Array(cm_eng.E_scalar)[1]
    untouched_cp = all(==(sentinel), Array(E1)) && all(==(sentinel), Array(V1))
    untouched_cm = all(==(sentinel), Array(E2)) && all(==(sentinel), Array(V2))

    return (;
        cp_eng, cm_eng, rx, ry, rz, q, typ,
        dF_full=_relF(F_cm, F_cp),
        dF_none=_relF(F_cm_noE, F_cp_noE),
        dF_sc_cm=_relF(F_cm_sc, F_cp),
        dF_sc_cp=_relF(F_cp_sc, F_cp),
        dE_full=_relS(E_cm, E_cp),
        dE_sc_pair=_relS(Esc_cm, Esc_cp),
        dE_cm_self=_relS(E_cm, Esc_cm),
        dE_sc_cm=_relS(Esc_cm, E_cp),
        dE_sc_cp=_relS(Esc_cp, E_cp),
        dV=_relF(V_cm, V_cp),
        dVT=_relS(vt_cm, vt_cp),
        untouched_cp, untouched_cm,
    )
end

@testset "CellMatrix GPU Suite" begin

@testset "CellMatrix: Pure Water (0.90, 1.00, LJPME 0.70)" begin
    sys = _make_water_system(11; L_per_mol=0.312, seed=42) # 1,331 waters = 3,993 atoms, L = 3.432 nm
    for (label, rc, disp) in (("rc=0.90", 0.90, false), ("rc=1.00", 1.00, false), ("LJPME rc=0.70", 0.70, true))
        for (T, tol) in ((Float64, 1e-12), (Float32, 1e-6))
            @testset "$label $T" begin
                r = _compare_engines(T, sys; rc, disp)
                @test r.cm_eng.n_waters == length(sys.waters)
                @test r.cm_eng.n_sol_excl == 0
                @test r.cm_eng.ljk == CP.LJ_UNIFORM
                @test r.dF_full < tol
                @test r.dF_none < tol
                @test r.dF_sc_cm < tol
                @test r.dF_sc_cp < tol
                @test r.dE_full < tol
                @test r.dE_sc_cm < tol
                @test r.dE_sc_cp < tol
                @test r.dV < (T === Float32 ? 2e-6 : tol)
                @test r.dVT < (T === Float32 ? 2e-6 : tol)
                @test r.untouched_cp
                @test r.untouched_cm
            end
        end
    end
end

@testset "CellMatrix: 5M NaCl in SPC/E Water" begin
    sys = _make_nacl_system(11; L_per_mol=0.335, seed=77)
    for (label, rc, disp) in (("rc=0.90", 0.90, false), ("LJPME rc=0.70", 0.70, true))
        for (T, tol) in ((Float64, 1e-12), (Float32, 1e-6))
            @testset "$label $T" begin
                r = _compare_engines(T, sys; rc, disp)
                @test r.cm_eng.n_waters == length(sys.waters)
                @test r.cm_eng.n_sol_excl == 0
                @test r.dF_full < tol
                @test r.dF_none < tol
                @test r.dF_sc_cm < tol
                @test r.dF_sc_cp < tol
                @test r.dE_full < tol
                @test r.dE_sc_cm < tol
                @test r.dE_sc_cp < tol
                @test r.dV < (T === Float32 ? 2e-6 : tol)
                @test r.dVT < (T === Float32 ? 2e-6 : tol)
                @test r.untouched_cp
                @test r.untouched_cm
            end
        end
    end
end

@testset "CellMatrix: Biomolecular Solute + Water (Exclusions, 1-4, Long Excl, Switches, LJPME)" begin
    sys = _make_bio_system(; seed=101)
    configs = (
        ("plain rc=0.90", 0.90, false, :none, 0.0, false),
        ("potential_shift + eshift", 0.90, false, :none, 0.05, true),
        ("force_switch rc=0.90", 0.90, false, :force_switch, 0.0, false),
        ("potential_switch rc=0.90", 0.90, false, :potential_switch, 0.0, false),
        ("LJPME rc=0.70", 0.70, true, :none, 0.0, false),
    )
    for (label, rc, disp, vdw_mod, eshift, lj_shift) in configs
        for (T, tol) in ((Float64, 1e-12), (Float32, 1e-6))
            @testset "$label $T" begin
                r = _compare_engines(T, sys; rc, disp, vdw_mod, eshift, lj_shift, use_lj_excl=true)
                @test r.cm_eng.has_long_excl
                @test r.cm_eng.n_waters == length(sys.waters)
                @test r.cm_eng.n_sol_excl > 0
                @test r.cm_eng.ljk == CP.LJ_LB_SHARED
                @test r.dF_full < tol
                @test r.dF_none < tol
                @test r.dF_sc_cm < tol
                @test r.dF_sc_cp < tol
                # Cross-engine Float32 energy parity uses 5e-6 on this cancelling solute+water box
                # (ClusterPairEngine :scalar accumulates tile energies in Float64 and sits ~1.3e-6
                # from Float64 vs ~3.7e-6 for CellMatrix FAST=true; Float64 stays < 1e-12).
                @test r.dE_sc_pair < (T === Float32 ? 5e-6 : tol)
                @test r.dE_cm_self < tol
                @test r.dE_full < (T === Float32 ? 5e-6 : tol)
                @test r.dE_sc_cm < (T === Float32 ? 5e-6 : tol)
                @test r.dE_sc_cp < (T === Float32 ? 5e-6 : tol)
                @test r.dV < (T === Float32 ? 2e-6 : tol)
                @test r.dVT < (T === Float32 ? 2e-6 : tol)
                @test r.untouched_cp
                @test r.untouched_cm
            end
        end
    end
end

@testset "CellMatrix: NPT Box Shrink (0.985x), Band-Cross, Capacity Recovery, Add Mode & Determinism" begin
    sys = _make_bio_system(; seed=202)
    T = Float32
    rc = 0.90
    r = _compare_engines(T, sys; rc, use_lj_excl=true)
    cm = r.cm_eng; cp = r.cp_eng
    N = sys.N

    # 1. NPT 0.985x shrink WITHOUT calling setup! (zero recapture!)
    s = 0.985
    box_s = sys.box .* s
    rx_s = CuArray(T.(sys.R[1, :] .* s))
    ry_s = CuArray(T.(sys.R[2, :] .* s))
    rz_s = CuArray(T.(sys.R[3, :] .* s))
    copyto!(cm.geom, T[T(box_s[1]), T(box_s[2]), T(box_s[3])])
    grid_before = (cm.nx, cm.ny, cm.nz)

    fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
    E1  = CUDA.zeros(T, N); V1  = CUDA.zeros(T, N, 6)
    fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N); fz2 = CUDA.zeros(T, N)
    E2  = CUDA.zeros(T, N); V2  = CUDA.zeros(T, N, 6)

    CP.compute!(cp, rx_s, ry_s, rz_s, r.q, r.typ, fx1, fy1, fz1, E1, V1, box_s, true)
    CP.enqueue_prepare!(cm, rx_s, ry_s, rz_s, r.q, r.typ)
    CP.compute_forces!(cm, rx_s, ry_s, rz_s, r.q, r.typ, fx2, fy2, fz2, E2, V2, Val(:full))
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == Int32(0)
    @test (cm.nx, cm.ny, cm.nz) == grid_before
    F1 = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
    F2 = vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))')
    @test _relF(F2, F1) < 1e-6
    @test _relS(sum(Float64, Array(E2)), sum(Float64, Array(E1))) < 1e-6

    # 2. Extreme box shrink (0.80x -> cell width < rmax) latches CL_ERR_BAND_CROSS and recovers cleanly
    s_bad = 0.80
    box_bad = sys.box .* s_bad
    rx_b = CuArray(T.(sys.R[1, :] .* s_bad))
    ry_b = CuArray(T.(sys.R[2, :] .* s_bad))
    rz_b = CuArray(T.(sys.R[3, :] .* s_bad))
    copyto!(cm.geom, T[T(box_bad[1]), T(box_bad[2]), T(box_bad[3])])
    CP.enqueue_prepare!(cm, rx_b, ry_b, rz_b, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == CP.CL_ERR_BAND_CROSS
    @test CP.ensure_capacity!(cm) == true
    @test Array(cm.counts)[CP.CL_ERR] == Int32(0)
    CP.enqueue_prepare!(cm, rx_b, ry_b, rz_b, r.q, r.typ)
    CP.compute_forces!(cm, rx_b, ry_b, rz_b, r.q, r.typ, fx2, fy2, fz2, E2, V2, Val(:full))
    CP.compute!(cp, rx_b, ry_b, rz_b, r.q, r.typ, fx1, fy1, fz1, E1, V1, box_bad, true)
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == Int32(0)
    @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < 1e-6

    # 3a. Column capacity overflow recovery (`CL_ERR_CAPACITY` via CM_REQ_COL)
    CP.setup!(cm, sys.box; cap_col=2)
    CP.enqueue_prepare!(cm, r.rx, r.ry, r.rz, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == CP.CL_ERR_CAPACITY
    @test CP.ensure_capacity!(cm) == true
    CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx2, fy2, fz2, E2, V2, sys.box, Val(:full))
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == Int32(0)

    # 3b. Tile capacity overflow recovery (`CL_ERR_CAPACITY` via CM_REQ_TILE)
    CP.setup!(cm, sys.box; cap_t=16)
    cm.cap_t = Int32(2)
    CP.enqueue_prepare!(cm, r.rx, r.ry, r.rz, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == CP.CL_ERR_CAPACITY
    @test CP.ensure_capacity!(cm) == true
    CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx2, fy2, fz2, E2, V2, sys.box, Val(:full))
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == Int32(0)

    # 3c. Small-skin in-place refresh (no rebuild on small displacement, auto-rebuild on large displacement)
    rng_m = MersenneTwister(303)
    dr_small = CuArray(T.(0.002 .* randn(rng_m, N)))
    rx_m = r.rx .+ dr_small; ry_m = r.ry; rz_m = r.rz
    @test Array(cm.need_rebuild)[1] == Int32(0)
    CP.enqueue_prepare!(cm, rx_m, ry_m, rz_m, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.need_rebuild)[1] == Int32(0)
    CP.compute_forces!(cm, rx_m, ry_m, rz_m, r.q, r.typ, fx2, fy2, fz2, E2, V2, Val(:full))
    CP.compute!(cp, rx_m, ry_m, rz_m, r.q, r.typ, fx1, fy1, fz1, E1, V1, sys.box, true)
    CUDA.synchronize()
    @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < 1e-6
    # Large displacement (> 0.375 * skin = 0.015 nm) triggers rebuild inside enqueue_prepare!
    rx_big = copy(r.rx)
    CUDA.@allowscalar rx_big[1] += T(0.03)
    CP.enqueue_prepare!(cm, rx_big, r.ry, r.rz, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.need_rebuild)[1] == Int32(1)
    CP.compute_forces!(cm, rx_big, r.ry, r.rz, r.q, r.typ, fx2, fy2, fz2, E2, V2, Val(:full))
    CP.compute!(cp, rx_big, r.ry, r.rz, r.q, r.typ, fx1, fy1, fz1, E1, V1, sys.box, true)
    CUDA.synchronize()
    @test Array(cm.need_rebuild)[1] == Int32(0)
    @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < 1e-6

    # 3d. Pure zero-skin mode (`skin = 0.0`) parity
    r0 = _compare_engines(Float32, sys; rc=0.90, use_lj_excl=true, cm_skin=0.0)
    @test r0.cm_eng.skin_eff == 0.0f0
    @test r0.dF_full < 1e-6 && r0.dF_sc_cm < 1e-6 && r0.dE_full < 5e-6 && r0.dE_sc_cm < 5e-6

    # 3e. Non-finite coordinate detection (`CL_ERR_NONFINITE`)
    rx_nan = copy(r.rx)
    CUDA.@allowscalar rx_nan[1] = T(NaN)
    CP.enqueue_prepare!(cm, rx_nan, r.ry, r.rz, r.q, r.typ)
    CUDA.synchronize()
    @test Array(cm.counts)[CP.CL_ERR] == CP.CL_ERR_NONFINITE
    @test_throws ArgumentError CP.ensure_capacity!(cm)
    fill!(cm.counts, Int32(0)); fill!(cm.need_rebuild, Int32(1))
    CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx2, fy2, fz2, E2, V2, sys.box, Val(:full))
    CUDA.synchronize()

    # 4. add=true scatter mode
    base_f = CuArray(T.(randn(MersenneTwister(9), N)))
    base_e = CuArray(T.(randn(MersenneTwister(10), N)))
    copyto!(fx1, base_f); copyto!(fy1, base_f); copyto!(fz1, base_f); copyto!(E1, base_e)
    CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx1, fy1, fz1, E1, V1, sys.box, Val(:full); add=true)
    CUDA.synchronize()
    @test isapprox(Array(fx1), Array(base_f) .+ Array(fx2); rtol=1e-6)
    @test isapprox(Array(E1), Array(base_e) .+ Array(E2); rtol=1e-6)

    # 5. Bitwise determinism across 5 repeated full runs
    CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx1, fy1, fz1, E1, V1, sys.box, Val(:full))
    CUDA.synchronize()
    ref_fx = Array(fx1); ref_fy = Array(fy1); ref_fz = Array(fz1); ref_E = Array(E1); ref_V = Array(V1)
    for _ in 1:5
        fill!(fx2, zero(T)); fill!(fy2, zero(T)); fill!(fz2, zero(T))
        fill!(E2, zero(T)); fill!(V2, zero(T))
        CP.compute!(cm, r.rx, r.ry, r.rz, r.q, r.typ, fx2, fy2, fz2, E2, V2, sys.box, Val(:full))
        CUDA.synchronize()
        @test Array(fx2) == ref_fx
        @test Array(fy2) == ref_fy
        @test Array(fz2) == ref_fz
        @test Array(E2) == ref_E
        @test Array(V2) == ref_V
    end
end

@testset "CellMatrix: LJ_SEPARABLE, LJ_MIXED, LJ_NONE & Pure LJ" begin
    rng = MersenneTwister(505)
    n_side = 8; N = n_side^3; L = 3.6; box = (L, L, L); rc = 0.90
    R = zeros(Float64, 3, N)
    idx = 0
    for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
        idx += 1
        R[1, idx] = (ix + 0.5) * (L / n_side) - 0.5 * L + 0.04 * randn(rng)
        R[2, idx] = (iy + 0.5) * (L / n_side) - 0.5 * L + 0.04 * randn(rng)
        R[3, idx] = (iz + 0.5) * (L / n_side) - 0.5 * L + 0.04 * randn(rng)
    end
    q_h = [isodd(i) ? 0.5 : -0.5 for i in 1:N]
    typ_h = Int32[(i % 3) + 1 for i in 1:N]

    for (T, tol) in ((Float64, 1e-12), (Float32, 1e-6))
        rx = CuArray(T.(R[1, :])); ry = CuArray(T.(R[2, :])); rz = CuArray(T.(R[3, :]))
        q = CuArray(T.(q_h)); typ = CuArray(typ_h)
        c_sp = ES.C2ProlateSplit(rc, 5.0)
        coul = CP.coulomb_polynomial(c_sp, 138.93545764498226; T=T, cutoff=rc, eshift=0.0)
        selfc = ES.self_coefficient(c_sp)
        fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N); E1 = CUDA.zeros(T, N); V1 = CUDA.zeros(T, N, 6)
        fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N); fz2 = CUDA.zeros(T, N); E2 = CUDA.zeros(T, N); V2 = CUDA.zeros(T, N, 6)

        # 1. LJ_SEPARABLE (geometric combination rule -> factorises c6 = s6_a*s6_b, c12 = s12_a*s12_b) + pure LJ (coulomb=nothing)
        @testset "LJ_SEPARABLE pure-LJ $T" begin
            tsig = [0.30, 0.36, 0.0]; teps = [0.50, 0.80, 0.0]
            sig = [teps[a] > 0 && teps[b] > 0 ? sqrt(tsig[a] * tsig[b]) : 0.0 for a in 1:3, b in 1:3]
            eps = [sqrt(teps[a] * teps[b]) for a in 1:3, b in 1:3]
            rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:3, b in 1:3]
            lj = (table=CP.lj_type_table(sig, eps, rcm; T=T, shift=true), ntypes=3)
            cp = CP.ClusterPairEngine(T, N, box; lj=lj, coulomb=nothing, rmax=rc, skin=0.15, prune_buffer=0.075, force_accumulation=:fixed64)
            cm = CP.CellMatrixEngine(T, N, box; lj=lj, coulomb=nothing, rmax=rc, typ=typ)
            @test cm.ljk == CP.LJ_SEPARABLE
            CP.compute!(cp, rx, ry, rz, nothing, typ, fx1, fy1, fz1, E1, V1, box, true)
            CP.compute!(cm, rx, ry, rz, nothing, typ, fx2, fy2, fz2, E2, V2, box, Val(:full))
            CUDA.synchronize()
            @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                        vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < tol
            @test _relS(sum(Float64, Array(E2)), sum(Float64, Array(E1))) < tol
            CP.compute_forces!(cm, rx, ry, rz, nothing, typ, fx2, fy2, fz2, E2, V2, Val(:scalar))
            CUDA.synchronize()
            @test _relS(Array(cm.E_scalar)[1], sum(Float64, Array(E1))) < tol
        end

        # 2. LJ_MIXED (per-particle sigma)
        @testset "LJ_MIXED $T" begin
            sig_p = CuArray(T.(0.28 .+ 0.06 .* rand(MersenneTwister(606), N)))
            lj = (mixed=(sigma=sig_p, epsilon=0.6, factor=2.5, energy_shift=0.0),)
            rmax_m = max(rc, 2.5 * 0.34)
            cp = CP.ClusterPairEngine(T, N, box; lj=lj, coulomb=coul, selfc=selfc, rmax=rmax_m, skin=0.15, prune_buffer=0.075, force_accumulation=:fixed64)
            cm = CP.CellMatrixEngine(T, N, box; lj=lj, coulomb=coul, selfc=selfc, rmax=rmax_m, typ=typ)
            @test cm.ljk == CP.LJ_MIXED
            CP.compute!(cp, rx, ry, rz, q, typ, fx1, fy1, fz1, E1, V1, box, true)
            CP.compute!(cm, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, box, Val(:full))
            CUDA.synchronize()
            @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                        vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < tol
            @test _relS(sum(Float64, Array(E2)), sum(Float64, Array(E1))) < tol
            CP.compute_forces!(cm, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, Val(:scalar))
            CUDA.synchronize()
            @test _relS(Array(cm.E_scalar)[1], sum(Float64, Array(E1))) < tol
        end

        # 3. LJ_NONE (pure Coulomb)
        @testset "LJ_NONE pure-Coulomb $T" begin
            cp = CP.ClusterPairEngine(T, N, box; lj=nothing, coulomb=coul, selfc=selfc, rmax=rc, skin=0.15, prune_buffer=0.075, force_accumulation=:fixed64)
            cm = CP.CellMatrixEngine(T, N, box; lj=nothing, coulomb=coul, selfc=selfc, rmax=rc, typ=typ)
            @test cm.ljk == CP.LJ_NONE
            CP.compute!(cp, rx, ry, rz, q, typ, fx1, fy1, fz1, E1, V1, box, true)
            CP.compute!(cm, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, box, Val(:full))
            CUDA.synchronize()
            @test _relF(vcat(Float64.(Array(fx2))', Float64.(Array(fy2))', Float64.(Array(fz2))'),
                        vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')) < tol
            @test _relS(sum(Float64, Array(E2)), sum(Float64, Array(E1))) < tol
            CP.compute_forces!(cm, rx, ry, rz, q, typ, fx2, fy2, fz2, E2, V2, Val(:scalar))
            CUDA.synchronize()
            @test _relS(Array(cm.E_scalar)[1], sum(Float64, Array(E1))) < tol
        end
    end
end

# Optional real DHFR parity test when official exported coordinates are available on the cluster
_DHFR_DIR = "/net/storage/abbaa90/pd-agent/cupo_bench/exported_official/dhfr"
if isdir(_DHFR_DIR)
    @testset "CellMatrix: Real DHFR (23,558 atoms, 16 types, 7,023 waters, 1-4 + LJPME)" begin
        read_bin(::Type{T}, p) where {T} = open(p, "r") do io
            v = Vector{T}(undef, filesize(p) ÷ sizeof(T)); read!(io, v); v
        end
        N = 23558
        box = (6.223, 6.223, 6.223)
        R = reshape(read_bin(Float64, joinpath(_DHFR_DIR, "coords_Nx3_f64.bin")), 3, N)
        q = read_bin(Float64, joinpath(_DHFR_DIR, "charges_f64.bin"))
        typ = read_bin(Int32, joinpath(_DHFR_DIR, "typeids_i32.bin"))
        tsig = read_bin(Float64, joinpath(_DHFR_DIR, "type_sigma_f64.bin"))
        teps = read_bin(Float64, joinpath(_DHFR_DIR, "type_epsilon_f64.bin"))
        wraw = reshape(read_bin(Int32, joinpath(_DHFR_DIR, "waters_Nw3_i32.bin")), 3, 7023)
        waters = [NTuple{3,Int}((Int(wraw[1, i]), Int(wraw[2, i]), Int(wraw[3, i]))) for i in 1:7023]
        eraw = reshape(read_bin(Int32, joinpath(_DHFR_DIR, "exc_zero_M2_i32.bin")), 2, 28153)
        exc_zero = [Tuple{Int32,Int32}((eraw[1, i], eraw[2, i])) for i in 1:28153]

        # Parse exc_14 from bonded.json lightly
        btxt = read(joinpath(_DHFR_DIR, "bonded.json"), String)
        m14 = match(r"\"exc_14\"\s*:\s*\[(.*?)\]\s*(?:,|\})"s, btxt)
        coul_exc = Tuple{Int32,Int32,Float64}[(i, j, 0.0) for (i, j) in exc_zero]
        lj_exc = Tuple{Int32,Int32,Float64}[]
        bonded = Tuple{Int32,Int32}[(i, j) for (i, j) in exc_zero if teps[typ[i]] > 0 && teps[typ[j]] > 0]
        if m14 !== nothing
            for mm in eachmatch(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9eE.+\-]+)\s*\]", m14.captures[1])
                i = parse(Int32, mm.captures[1]); j = parse(Int32, mm.captures[2]); sc = parse(Float64, mm.captures[3])
                push!(coul_exc, (i, j, sc))
                push!(lj_exc, (i, j, 0.5))
            end
        end
        nt = length(tsig)
        sig = [teps[a] > 0 && teps[b] > 0 ? 0.5 * (tsig[a] + tsig[b]) : 0.0 for a in 1:nt, b in 1:nt]
        eps = [sqrt(teps[a] * teps[b]) for a in 1:nt, b in 1:nt]
        sys = (; N, box, R, q, typ, waters, bonded, coul_exc, lj_exc, sig, eps)

        for (label, rc, disp) in (("DHFR rc=0.90", 0.90, false), ("DHFR LJPME rc=0.70", 0.70, true))
            for (T, tol) in ((Float64, 1e-12), (Float32, 1e-6))
                @testset "$label $T" begin
                    r = _compare_engines(T, sys; rc, disp, use_lj_excl=true)
                    @test r.cm_eng.n_waters == 7023
                    @test r.dF_full < tol
                    @test r.dF_none < tol
                    @test r.dF_sc_cm < tol
                    @test r.dF_sc_cp < tol
                    @test r.dE_full < tol
                    @test r.dE_sc_cm < tol
                    @test r.dE_sc_cp < tol
                    @test r.dV < (T === Float32 ? 2e-6 : tol)
                    @test r.dVT < (T === Float32 ? 2e-6 : tol)
                    @test r.untouched_cp
                    @test r.untouched_cm
                end
            end
        end
    end
end

@testset "CellMatrix: End-to-End SimulationCore & DeviceEngine (NVT, NPT-MC, NPT-CR, baoab_fast, Recovery)" begin
    old_cm = CP.CELL_MATRIX[]
    try
        CP.CELL_MATRIX[] = true
        sys = _make_water_system(10; L_per_mol=0.312, jitter=0.0, seed=2026) # 3,000 atoms, L = 3.12 nm > 3.06*0.70
        N = sys.N; box = sys.box; T = Float32
        kB = 0.00831446261815324; kT = kB * 300.0; bar = 0.0602214076; comp = 4.5e-5 / bar
        masses = Float64[sys.typ[i] == 1 ? 15.9994 : 1.008 for i in 1:N]
        sig_m = T.(sys.sig); eps_m = T.(sys.eps); rc_m = fill(T(0.70), 2, 2)
        exc_fp1 = Tuple{Int32,Int32,Float64,Float64}[(i, j, s, 0.0) for (i, j, s) in sys.ex_pairs]
        function make_st()
            st = SC.build_simulation(; N=N, box=box, nonbonded=:lj, cutoff=T(0.70), skin=T(0.12), cap=Int32(128),
                                     epsilon=T(0.650194), sigma=T(0.316557), mass=T.(masses), dt=T(0.002),
                                     precision=:f32, charges=T.(sys.q), spatial_reorder=false,
                                     nonbonded_backend=:cluster, force_accumulation=:fixed64)
            copyto!(st.rx, T.(sys.R[1, :])); copyto!(st.ry, T.(sys.R[2, :])); copyto!(st.rz, T.(sys.R[3, :]))
            copyto!(st.typeid, sys.typ)
            st.sigma_pair = CuArray(sig_m); st.epsilon_pair = CuArray(eps_m); st.rcut_pair = CuArray(rc_m)
            SC.set_nonbonded_backend!(st, :cluster; skin=0.12, prune_buffer=0.06, list_intervals=(20, 4))
            ef = ESP(coulomb_prefactor=138.93545764498226, real_cutoff=0.70, tolerance=5e-4, continuity=:c2)
            es = WF.electrostatics_spec(ef, T)
            em = ES.resolve_mesh(es, box)
            es_m = ES.ElectrostaticsSpec(coulomb_prefactor=es.coulomb_prefactor, relative_permittivity=es.relative_permittivity,
                                         real_cutoff=es.real_cutoff, split=es.split, window=es.window, mesh=em,
                                         influence=es.influence, alias_order=es.alias_order, net_charge=es.net_charge,
                                         boundary=es.boundary, real_space_modifier=es.real_space_modifier)
            SC.attach_electrostatics!(st, es_m; exceptions=exc_fp1)
            df = DispersionESP(real_cutoff=0.70, tolerance=1e-3, mesh=em, order=es.window.order, window_shape=es.window.shape)
            SC.attach_dispersion!(st, WF.dispersion_spec(df, T))
            SC.attach_rigid_water!(st, sys.waters; oh=0.100, hh=2*0.100*sin(109.47*pi/360), tolerance=T(1e-5), maxiter=200)
            return st
        end

        # 1. NVT baoab + baoab_fast + capacity recovery
        st = make_st()
        spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        SC.step_many!(st, spec, 0.002f0, 30; compute_energy=false)
        DE.synchronize_state!(st)
        @test st.cluster isa CP.CellMatrixEngine
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        DE.tighten_cluster_capacity!(st)
        SC.step_many!(st, spec, 0.002f0, 10; compute_energy=false)
        DE.synchronize_state!(st)
        @test st.engine.recoveries >= 1
        spec_f = SC.baoab_fast(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        SC.step_many!(st, spec_f, 0.002f0, 20; compute_energy=false)
        DE.synchronize_state!(st)
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        SC._drop_engine!(st.engine, st)

        # 2. NPT-MC async
        st_mc = make_st()
        mc = SC.MonteCarloBarostatSpec(st_mc; pressure=1.0*bar, temperature=kT, frequency=10,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed=0x1234)
        SC.attach_pressure_control!(st_mc, mc)
        spec_mc = SC.baoab(st_mc; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        SC.step_many!(st_mc, spec_mc, 0.002f0, 40; compute_energy=false)
        DE.synchronize_state!(st_mc)
        @test st_mc.cluster isa CP.CellMatrixEngine
        @test mc.attempts == 4
        @test all(isfinite, Array(st_mc.rx)) && all(isfinite, Array(st_mc.fx))
        SC._drop_engine!(st_mc.engine, st_mc)

        # 3. NPT-CRescale
        st_cr = make_st()
        cr = SC.StochasticCellRescalingState(st_cr; pressure=1.0*bar, kT=kT, compressibility=comp, tau=1.0, seed=0x5678)
        SC.attach_pressure_control!(st_cr, cr; interval=10)
        spec_cr = SC.baoab(st_cr; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        SC.step_many!(st_cr, spec_cr, 0.002f0, 30; compute_energy=false)
        DE.synchronize_state!(st_cr)
        @test st_cr.cluster isa CP.CellMatrixEngine
        @test cr.events == 3
        @test all(isfinite, Array(st_cr.rx)) && all(isfinite, Array(st_cr.fx))
        SC._drop_engine!(st_cr.engine, st_cr)
    finally
        CP.CELL_MATRIX[] = old_cm
    end
end

end # @testset "CellMatrix GPU Suite"

end # module CellMatrixGPUChecks
