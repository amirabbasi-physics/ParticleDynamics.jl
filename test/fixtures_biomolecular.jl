# ==============================================================================
# Reusable Synthetic Biomolecular, Polyelectrolyte, Slab & 2D Test Fixtures
# ==============================================================================
# Purely synthetic, deterministic, zero-external-download builders covering:
#   1. Unit-system scaling descriptors (Reduced LJ, GROMACS, AMBER, SI / weak-force)
#   2. Rigid water boxes (SPC/E geometry, arbitrary unit system, optional ESP + DispersionESP)
#   3. Aqueous electrolytes (water + explicit Na+/Cl- counterions, ESP + DispersionESP)
#   4. Solvated peptide + bicyclic ligand (bonded terms + star & general constraints + water)
#   5. Polyelectrolyte / nucleic-acid (high net negative charge, n_act = 40 LB types,
#      general ring+chain constraints, 4 fs HMR, background or explicit counterions)
#   6. Anisotropic 1:1:3 orthorhombic slab / membrane systems (molecular & monatomic)
#   7. 2D periodic fluids (low-level SimulationState & Workflow ParticleSystem)

module BiomolecularFixtures

using CUDA
using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine, Workflow

const SC  = SimulationCore
const ES  = Electrostatics
const CP  = ClusterPairs
const BF  = BondedForces
const RW  = RigidWaterConstraints
const CC  = ConstraintClusters
const DE  = DeviceEngine
const WF  = Workflow

# ------------------------------------------------------------------------------
# 1. Unit-System Descriptor & Dimensional Scaling
# ------------------------------------------------------------------------------

"""
    UnitSystem(name, L, E, M)

Consistent dimensional scaling relative to reduced Lennard-Jones units (`L=E=M=1`),
such that `F = m * a` holds identically in every unit system:
- length `L`, energy `E`, mass `M`
- derived time `t = L * sqrt(M / E)`, velocity `v = sqrt(E / M)`,
  force `F = E / L`, pressure `P = E / L^3`, compressibility `kappa = L^3 / E`,
  Coulomb prefactor `C = E * L` (dimensionless charges `q`), bond `k = E / L^2`,
  friction `gamma = M / t`.
"""
struct UnitSystem
    name::Symbol
    L::Float64
    E::Float64
    M::Float64
end

time_scale(u::UnitSystem)            = u.L * sqrt(u.M / u.E)
velocity_scale(u::UnitSystem)        = sqrt(u.E / u.M)
force_scale(u::UnitSystem)           = u.E / u.L
pressure_scale(u::UnitSystem)        = u.E / (u.L^3)
compressibility_scale(u::UnitSystem) = (u.L^3) / u.E
coulomb_scale(u::UnitSystem)         = u.E * u.L
bond_k_scale(u::UnitSystem)          = u.E / (u.L^2)
friction_scale(u::UnitSystem)        = u.M / time_scale(u)

# Physical constants (CODATA 2018)
const NA_MOL        = 6.02214076e23
const KB_GROMACS    = 0.00831446261815324   # kJ / (mol * K)
const KE_GROMACS    = 138.93545764498226    # kJ * nm / (mol * e^2)
const BAR_GROMACS   = 0.0602214076          # kJ / (mol * nm^3) per bar
const COMP_WATER_GM = 4.5e-5 / BAR_GROMACS  # nm^3 * mol / kJ
const KCAL_TO_KJ    = 4.184

# SPC/E water reference in GROMACS units (nm, kJ/mol, u, ps)
const SPCE_SIGMA_NM = 0.316557
const SPCE_EPS_KJ   = 0.650629
const SPCE_MO_U     = 15.9994
const SPCE_MH_U     = 1.008
const SPCE_OH_NM    = 0.1
const SPCE_HH_NM    = 0.1632993161855452

# Dimensionless SPC/E ratios relative to (SPCE_SIGMA_NM, SPCE_EPS_KJ, SPCE_MO_U)
const RED_OH    = SPCE_OH_NM / SPCE_SIGMA_NM
const RED_HH    = SPCE_HH_NM / SPCE_SIGMA_NM
const RED_MH    = SPCE_MH_U / SPCE_MO_U
const RED_KE    = KE_GROMACS / (SPCE_EPS_KJ * SPCE_SIGMA_NM)

# Four canonical unit systems for unit-invariance verification:
# 1. Reduced LJ (epsilon = sigma = m = 1)
const UNIT_REDUCED = UnitSystem(:reduced_lj, 1.0, 1.0, 1.0)

# 2. GROMACS (nm, kJ/mol, u, ps — exact: 1 u * (nm/ps)^2 = 1 kJ/mol)
const UNIT_GROMACS = UnitSystem(:gromacs, SPCE_SIGMA_NM, SPCE_EPS_KJ, SPCE_MO_U)

# 3. AMBER (Angstrom, kcal/mol, fs — mass scaled so time unit is literally fs:
#    1 kcal/mol = 4.184e-4 u * (A/fs)^2 => m_eff = m_u / 4.184e-4)
const AMBER_MASS_FACTOR = 1.0e4 / KCAL_TO_KJ
const UNIT_AMBER = UnitSystem(
    :amber_fs,
    10.0 * SPCE_SIGMA_NM,
    SPCE_EPS_KJ / KCAL_TO_KJ,
    SPCE_MO_U * AMBER_MASS_FACTOR,
)

# 4a. True literal SI (m, J, kg, s — force scale ~ 3.41e-12 N, for Float64)
const UNIT_SI_EXACT = UnitSystem(
    :si_exact,
    SPCE_SIGMA_NM * 1.0e-9,
    SPCE_EPS_KJ * 1.0e3 / NA_MOL,
    SPCE_MO_U * 1.0e-3 / NA_MOL,
)

# 4b. Weak-force SI scaling in [1e-20, 1e-12] force scale that stays strictly
#     normal in Float32 (no sigma^12 subnormal underflow and no inv_m^3 overflow
#     in Float32 RATTLE/SETTLE) while activating ClusterPairs adaptive :fixed64
#     scaling (`fixed_scale > 2^30`) and Fixed64ForceMatrix.
weak_force_units(f_scale::Float64=1.0e-16; name::Symbol=:si_weak_f32, L::Float64=1.0, M::Float64=1.0e-8) =
    UnitSystem(name, L, f_scale * L, M)

const UNIT_SI_WEAK_F32 = weak_force_units(1.0e-16; name=:si_weak_1e16)
const UNIT_SI_WEAK_1E18 = weak_force_units(1.0e-18; name=:si_weak_1e18)

# ------------------------------------------------------------------------------
# 2. Geometry, Constraint & Reference Helpers
# ------------------------------------------------------------------------------

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

function unpermuted(st::SC.SimulationState, arr::CuVector)
    h = Array(arr)
    st.tag === nothing && return h
    out = similar(h)
    out[Array(st.tag)] = h
    return out
end

function max_water_err(st::SC.SimulationState, waters, oh::Real, hh::Real)
    rx = Float64.(unpermuted(st, st.rx))
    ry = Float64.(unpermuted(st, st.ry))
    rz = Float64.(unpermuted(st, st.rz))
    box = Float64.(st.box3)
    doh = 0.0; dhh = 0.0
    oh64 = Float64(oh); hh64 = Float64(hh)
    for (o, h1, h2) in waters
        for (a, b, target, is_hh) in ((o, h1, oh64, false), (o, h2, oh64, false), (h1, h2, hh64, true))
            dx = mic(rx[b] - rx[a], box[1])
            dy = mic(ry[b] - ry[a], box[2])
            dz = mic(rz[b] - rz[a], box[3])
            err = abs(sqrt(dx * dx + dy * dy + dz * dz) - target)
            if is_hh
                dhh = max(dhh, err)
            else
                doh = max(doh, err)
            end
        end
    end
    return (; oh=doh, hh=dhh, rel=max(doh / oh64, dhh / hh64))
end

function max_rattle_water_err(st::SC.SimulationState, waters, oh::Real, hh::Real)
    rx = Float64.(unpermuted(st, st.rx)); ry = Float64.(unpermuted(st, st.ry)); rz = Float64.(unpermuted(st, st.rz))
    vx = Float64.(unpermuted(st, st.vx)); vy = Float64.(unpermuted(st, st.vy)); vz = Float64.(unpermuted(st, st.vz))
    box = Float64.(st.box3)
    vscale = max(maximum(sqrt(vx[i]^2 + vy[i]^2 + vz[i]^2) for i in eachindex(vx)), 1e-30)
    me = 0.0
    for (o, h1, h2) in waters
        for (a, b, target) in ((o, h1, Float64(oh)), (o, h2, Float64(oh)), (h1, h2, Float64(hh)))
            dx = mic(rx[b] - rx[a], box[1]); dy = mic(ry[b] - ry[a], box[2]); dz = mic(rz[b] - rz[a], box[3])
            dvx = vx[b] - vx[a]; dvy = vy[b] - vy[a]; dvz = vz[b] - vz[a]
            me = max(me, abs(dx * dvx + dy * dvy + dz * dvz) / (target * vscale))
        end
    end
    return me
end

function max_bond_err(st::SC.SimulationState, pairs)
    isempty(pairs) && return (; abs=0.0, rel=0.0)
    rx = Float64.(unpermuted(st, st.rx))
    ry = Float64.(unpermuted(st, st.ry))
    rz = Float64.(unpermuted(st, st.rz))
    box = Float64.(st.box3)
    mabs = 0.0; mrel = 0.0
    for (a, b, r0) in pairs
        r0f = Float64(r0)
        dx = mic(rx[Int(b)] - rx[Int(a)], box[1])
        dy = mic(ry[Int(b)] - ry[Int(a)], box[2])
        dz = mic(rz[Int(b)] - rz[Int(a)], box[3])
        err = abs(sqrt(dx * dx + dy * dy + dz * dz) - r0f)
        mabs = max(mabs, err)
        mrel = max(mrel, err / r0f)
    end
    return (; abs=mabs, rel=mrel)
end

function max_rattle_bond_err(st::SC.SimulationState, pairs)
    isempty(pairs) && return 0.0
    rx = Float64.(unpermuted(st, st.rx)); ry = Float64.(unpermuted(st, st.ry)); rz = Float64.(unpermuted(st, st.rz))
    vx = Float64.(unpermuted(st, st.vx)); vy = Float64.(unpermuted(st, st.vy)); vz = Float64.(unpermuted(st, st.vz))
    box = Float64.(st.box3)
    vscale = max(maximum(sqrt(vx[i]^2 + vy[i]^2 + vz[i]^2) for i in eachindex(vx)), 1e-30)
    me = 0.0
    for (a, b, r0) in pairs
        dx = mic(rx[Int(b)] - rx[Int(a)], box[1])
        dy = mic(ry[Int(b)] - ry[Int(a)], box[2])
        dz = mic(rz[Int(b)] - rz[Int(a)], box[3])
        dvx = vx[Int(b)] - vx[Int(a)]; dvy = vy[Int(b)] - vy[Int(a)]; dvz = vz[Int(b)] - vz[Int(a)]
        me = max(me, abs(dx * dvx + dy * dvy + dz * dvz) / (Float64(r0) * vscale))
    end
    return me
end

function cpu_pair_oracle(pos, box, pair_fn, rc::Float64)
    D = length(box)
    N = length(pos[1])
    Fout = [zeros(Float64, N) for _ in 1:D]
    Eout = 0.0
    Wout = zeros(Float64, D == 3 ? 6 : 3)
    rc2 = rc * rc
    L = Float64.(box)
    for i in 1:N, j in (i + 1):N
        dr = ntuple(d -> mic(Float64(pos[d][i]) - Float64(pos[d][j]), L[d]), D)
        r2 = sum(d -> dr[d] * dr[d], 1:D)
        if 0.0 < r2 < rc2
            fr, u = pair_fn(i, j, r2)
            fij = ntuple(d -> fr * dr[d], D)
            for d in 1:D
                Fout[d][i] += fij[d]
                Fout[d][j] -= fij[d]
            end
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

function cpu_lj_oracle(pos, box, eps::Float64, sig::Float64, rc::Float64; shift::Bool=false)
    s2 = sig * sig
    s2c = s2 / (rc * rc)
    s6c = s2c^3
    esh = shift ? 4.0 * eps * (s6c * s6c - s6c) : 0.0
    fn = (i, j, r2) -> begin
        ir2 = 1.0 / r2
        sr2 = s2 * ir2
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        (24.0 * eps * (2.0 * sr12 - sr6) * ir2, 4.0 * eps * (sr12 - sr6) - esh)
    end
    return cpu_pair_oracle(pos, box, fn, rc)
end

function attach_esp_box!(st::SC.SimulationState{T}, box::NTuple{3,Float64}, rc::Float64;
                         coulomb_prefactor::Float64=KE_GROMACS,
                         net_charge::Symbol=:error,
                         mesh::Union{Nothing,NTuple{3,Int}}=nothing,
                         tolerance::Float64=5e-4,
                         exceptions=nothing) where {T}
    eforce = WF.ESP(coulomb_prefactor=coulomb_prefactor, real_cutoff=rc,
                    tolerance=tolerance, continuity=:c2, net_charge=net_charge)
    espec = WF.electrostatics_spec(eforce, T)
    emesh = mesh === nothing ? ES.resolve_mesh(espec, box) : mesh
    espec_m = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec.coulomb_prefactor,
        relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary,
        real_space_modifier=espec.real_space_modifier)
    if exceptions === nothing
        SC.attach_electrostatics!(st, espec_m)
    else
        SC.attach_electrostatics!(st, espec_m; exceptions=exceptions)
    end
    return espec_m
end

function attach_disp_box!(st::SC.SimulationState{T}, box::NTuple{3,Float64}, rc::Float64;
                          mesh::Union{Nothing,NTuple{3,Int}}=nothing,
                          tolerance::Float64=5e-4) where {T}
    dforce = WF.DispersionESP(real_cutoff=rc, tolerance=tolerance)
    dspec = WF.dispersion_spec(dforce, T)
    dmesh = mesh === nothing ? ES.resolve_mesh(dspec, box) : mesh
    dspec_m = ES.DispersionSpec(
        real_cutoff=dspec.real_cutoff, split=dspec.split, window=dspec.window, mesh=dmesh,
        influence=dspec.influence, alias_order=dspec.alias_order,
        real_space_modifier=dspec.real_space_modifier,
        lb_switch_fraction=dspec.lb_switch_fraction)
    SC.attach_dispersion!(st, dspec_m)
    return dspec_m
end

# ------------------------------------------------------------------------------
# 3. Synthetic Water Box Builder (Arbitrary UnitSystem)
# ------------------------------------------------------------------------------

"""
    build_water_box(T=Float64; nw_side=4, spacing=1.35, rc_red=2.2, u=UNIT_REDUCED, ...)

Synthetic SPC/E-geometry rigid water box scaled consistently to `UnitSystem` `u`.
Dimensionless coordinates, velocities, forces, energies, virials, and constraint
residuals are identical across every `UnitSystem`.
"""
function build_water_box(::Type{T}=Float64;
                         nw_side::Int=4,
                         spacing_red::Float64=1.40,
                         rc_red::Float64=2.20,
                         skin_red::Float64=0.45,
                         dt_red::Float64=0.001,
                         kT_red::Float64=3.5,
                         u::UnitSystem=UNIT_REDUCED,
                         with_esp::Bool=true,
                         with_disp::Bool=false,
                         mesh::NTuple{3,Int}=(24, 24, 24),
                         force_accumulation::Symbol=:auto,
                         list_intervals::Union{Nothing,Tuple{Int,Int}}=nothing,
                         unwrap::Bool=false,
                         seed::Int=1001) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    sL = u.L; sE = u.E; sM = u.M
    sT = time_scale(u); sV = velocity_scale(u); sC = coulomb_scale(u)

    L_red = nw_side * spacing_red
    L = L_red * sL
    box = (L, L, L)
    oh = RED_OH * sL
    hh = RED_HH * sL
    θw = 2.0 * asin(RED_HH / (2.0 * RED_OH))

    pos_red = SVector{3,Float64}[]
    masses_red = Float64[]
    charges = Float64[]
    types = Int32[]
    waters = NTuple{3,Int}[]
    exc = Tuple{Int32,Int32,Float64,Float64}[]
    lj_exc = Tuple{Int,Int,Float64}[]

    for ix in 0:(nw_side - 1), iy in 0:(nw_side - 1), iz in 0:(nw_side - 1)
        op = SVector(
            -0.5 * L_red + (ix + 0.5) * spacing_red + 0.04 * spacing_red * sin(1.3 * ix + 2.1 * iy + 0.7 * iz),
            -0.5 * L_red + (iy + 0.5) * spacing_red + 0.04 * spacing_red * cos(0.9 * ix + 1.7 * iy + 2.3 * iz),
            -0.5 * L_red + (iz + 0.5) * spacing_red + 0.04 * spacing_red * sin(2.5 * ix + 0.5 * iy + 1.9 * iz),
        )
        uvec = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        pvec = normalize(cross(uvec, SVector(randn(rng), randn(rng), randn(rng))))
        o = length(pos_red) + 1
        push!(pos_red, op, op + RED_OH * uvec, op + RED_OH * (cos(θw) * uvec + sin(θw) * pvec))
        append!(masses_red, (1.0, RED_MH, RED_MH))
        append!(types, (Int32(1), Int32(2), Int32(2)))
        append!(charges, (-0.8476, 0.4238, 0.4238))
        push!(waters, (o, o + 1, o + 2))
        for (a, b) in ((o, o + 1), (o, o + 2), (o + 1, o + 2))
            push!(exc, (Int32(a), Int32(b), 0.0, 0.0))
            push!(lj_exc, (a, b, 0.0))
        end
    end

    N = length(pos_red)
    V_red = randn(rng, 3, N) .* sqrt.(kT_red ./ masses_red')
    for d in 1:3
        com = sum(masses_red[i] * V_red[d, i] for i in 1:N) / sum(masses_red)
        V_red[d, :] .-= com
    end

    rc = rc_red * sL
    skin = skin_red * sL
    dt = dt_red * sT
    masses = masses_red .* sM
    facc = force_accumulation === :auto ? (T === Float32 ? :fixed64 : :auto) : force_accumulation

    st = SC.build_simulation(;
        N=N, box=T.(box), nonbonded=:lj, cutoff=T(rc), skin=T(skin), cap=Int32(256),
        epsilon=T(sE), sigma=T(sL), mass=T.(masses), temperature=zero(T), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=facc, neigh_interval=20, unwrapped_positions=unwrap,
    )
    copyto!(st.rx, T[mic(p[1] * sL, L) for p in pos_red])
    copyto!(st.ry, T[mic(p[2] * sL, L) for p in pos_red])
    copyto!(st.rz, T[mic(p[3] * sL, L) for p in pos_red])
    copyto!(st.vx, T.(V_red[1, :] .* sV))
    copyto!(st.vy, T.(V_red[2, :] .* sV))
    copyto!(st.vz, T.(V_red[3, :] .* sV))
    unwrap && SC.sync_unwrapped!(st)
    copyto!(st.typeid, types)

    sig = zeros(T, 2, 2); eps = zeros(T, 2, 2); rcm = fill(T(rc), 2, 2)
    sig[1, 1] = T(sL); eps[1, 1] = T(sE)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)

    if list_intervals === nothing
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin)
    else
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin, list_intervals=list_intervals)
    end
    if with_esp
        attach_esp_box!(st, box, rc; coulomb_prefactor=RED_KE * sC, mesh=mesh, exceptions=exc)
    else
        SC.set_lj_exceptions!(st, lj_exc)
    end
    if with_disp
        attach_disp_box!(st, box, rc; mesh=mesh)
    end

    SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=(T === Float32 ? 1e-5 : 1e-12), maxiter=200)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    SC.invalidate_forces!(st)
    return st, (; waters, oh, hh, masses, charges, u, rc, skin, dt, box, kT=kT_red * sE)
end

# ------------------------------------------------------------------------------
# 4. Synthetic Aqueous Electrolyte Builder (Arbitrary UnitSystem)
# ------------------------------------------------------------------------------

"""
    build_electrolyte_box(T=Float64; n_side=4, n_ion_pairs=4, u=UNIT_REDUCED, ...)

Synthetic aqueous electrolyte (rigid waters + explicit Na+ / Cl- ions) scaled
consistently to `UnitSystem` `u`, with co-gridded `ESP` + `DispersionESP`.
"""
function build_electrolyte_box(::Type{T}=Float64;
                               n_side::Int=4,
                               spacing_red::Float64=1.50,
                               rc_red::Float64=2.20,
                               skin_red::Float64=0.40,
                               n_ion_pairs::Int=4,
                               dt_red::Float64=0.001,
                               kT_red::Float64=3.5,
                               u::UnitSystem=UNIT_REDUCED,
                               with_esp::Bool=true,
                               with_disp::Bool=true,
                               mesh::NTuple{3,Int}=(24, 24, 24),
                               force_accumulation::Symbol=:auto,
                               seed::Int=2001) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    sL = u.L; sE = u.E; sM = u.M
    sT = time_scale(u); sV = velocity_scale(u); sC = coulomb_scale(u)

    L_red = n_side * spacing_red
    L = L_red * sL
    box = (L, L, L)
    oh = RED_OH * sL
    hh = RED_HH * sL
    θw = 2.0 * asin(RED_HH / (2.0 * RED_OH))

    n_sites = n_side^3
    2 * n_ion_pairs < n_sites || throw(ArgumentError("n_ion_pairs too large for lattice"))
    ion_sites = Set(round.(Int, range(1, n_sites; length=2 * n_ion_pairs)))

    pos_red = SVector{3,Float64}[]
    masses_red = Float64[]
    charges = Float64[]
    types = Int32[]
    waters = NTuple{3,Int}[]
    exc = Tuple{Int32,Int32,Float64,Float64}[]

    site = 0; ion_cnt = 0
    for ix in 0:(n_side - 1), iy in 0:(n_side - 1), iz in 0:(n_side - 1)
        site += 1
        c = SVector(
            -0.5 * L_red + (ix + 0.5) * spacing_red + 0.03 * spacing_red * sin(1.1 * site),
            -0.5 * L_red + (iy + 0.5) * spacing_red + 0.03 * spacing_red * cos(1.7 * site),
            -0.5 * L_red + (iz + 0.5) * spacing_red + 0.03 * spacing_red * sin(2.3 * site),
        )
        if site in ion_sites
            ion_cnt += 1
            is_na = isodd(ion_cnt)
            push!(pos_red, c)
            push!(masses_red, is_na ? (22.98977 / SPCE_MO_U) : (35.453 / SPCE_MO_U))
            push!(types, is_na ? Int32(3) : Int32(4))
            push!(charges, is_na ? 1.0 : -1.0)
        else
            uvec = normalize(SVector(randn(rng), randn(rng), randn(rng)))
            pvec = normalize(cross(uvec, SVector(randn(rng), randn(rng), randn(rng))))
            o = length(pos_red) + 1
            push!(pos_red, c, c + RED_OH * uvec, c + RED_OH * (cos(θw) * uvec + sin(θw) * pvec))
            append!(masses_red, (1.0, RED_MH, RED_MH))
            append!(types, (Int32(1), Int32(2), Int32(2)))
            append!(charges, (-0.8476, 0.4238, 0.4238))
            push!(waters, (o, o + 1, o + 2))
            for (a, b) in ((o, o + 1), (o, o + 2), (o + 1, o + 2))
                push!(exc, (Int32(a), Int32(b), 0.0, 0.0))
            end
        end
    end

    N = length(pos_red)
    V_red = randn(rng, 3, N) .* sqrt.(kT_red ./ masses_red')
    for d in 1:3
        com = sum(masses_red[i] * V_red[d, i] for i in 1:N) / sum(masses_red)
        V_red[d, :] .-= com
    end

    rc = rc_red * sL; skin = skin_red * sL; dt = dt_red * sT
    masses = masses_red .* sM
    facc = force_accumulation === :auto ? (T === Float32 ? :fixed64 : :auto) : force_accumulation

    st = SC.build_simulation(;
        N=N, box=T.(box), nonbonded=:lj, cutoff=T(rc), skin=T(skin), cap=Int32(256),
        epsilon=T(sE), sigma=T(sL), mass=T.(masses), temperature=zero(T), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=facc, neigh_interval=20,
    )
    copyto!(st.rx, T[mic(p[1] * sL, L) for p in pos_red])
    copyto!(st.ry, T[mic(p[2] * sL, L) for p in pos_red])
    copyto!(st.rz, T[mic(p[3] * sL, L) for p in pos_red])
    copyto!(st.vx, T.(V_red[1, :] .* sV))
    copyto!(st.vy, T.(V_red[2, :] .* sV))
    copyto!(st.vz, T.(V_red[3, :] .* sV))
    copyto!(st.typeid, types)

    # Lorentz-Berthelot 4-type table: O(1), H(2, zero-LJ), Na(3), Cl(4)
    sig_d = [1.0, 0.0, 0.82, 1.35] .* sL
    eps_d = [1.0, 0.0, 0.25, 0.65] .* sE
    sig = T[(eps_d[a] > 0 && eps_d[b] > 0) ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:4, b in 1:4]
    eps = T[sqrt(eps_d[a] * eps_d[b]) for a in 1:4, b in 1:4]
    rcm = T[(eps_d[a] > 0 && eps_d[b] > 0) ? rc : 0.0 for a in 1:4, b in 1:4]
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin)

    with_esp && attach_esp_box!(st, box, rc; coulomb_prefactor=RED_KE * sC, mesh=mesh, exceptions=exc)
    with_disp && attach_disp_box!(st, box, rc; mesh=mesh)
    SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=(T === Float32 ? 1e-5 : 1e-12), maxiter=200)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    SC.invalidate_forces!(st)
    return st, (; waters, oh, hh, masses, charges, u, rc, skin, dt, box, kT=kT_red * sE)
end

# ------------------------------------------------------------------------------
# 5. Internal Molecular Fragment Builders (Rings, Purines, Chains, Stars)
# ------------------------------------------------------------------------------

function _add_purine_ring!(pos, masses, charges, types, gen_cons, coul_exc, lj_exc,
                           c::SVector{3,Float64}, t_heavy::AbstractVector{Int32}, t_h::Int32;
                           hmr::Bool=false, net_q::Float64=0.0)
    a0 = length(pos)
    R6 = 0.140
    # 6-ring vertices 1..6 in xy-plane
    for k in 0:5
        th = pi / 6 + k * pi / 3
        push!(pos, c + SVector(R6 * cos(th), R6 * sin(th), 0.0))
        push!(masses, iseven(k) ? 12.011 : 14.007)
        push!(types, t_heavy[mod(k, length(t_heavy)) + 1])
    end
    # Fused 5-ring atoms 7, 8, 9 along edge (1, 6)
    p1 = pos[a0 + 1]; p6 = pos[a0 + 6]; mid = 0.5 * (p1 + p6)
    push!(pos, p1 + SVector(0.135, 0.042, 0.0))
    push!(pos, mid + SVector(0.220, 0.0, 0.0))
    push!(pos, p6 + SVector(0.135, -0.042, 0.0))
    append!(masses, (14.007, 12.011, 14.007))
    for k in 1:3; push!(types, t_heavy[mod(6 + k - 1, length(t_heavy)) + 1]); end
    # Exocyclic H atoms 10..14 attached to 2, 3, 4, 5, 8
    h_hosts = ((2, SVector(0.0, 1.0, 0.0)), (3, SVector(-0.866, 0.5, 0.0)),
               (4, SVector(-0.866, -0.5, 0.0)), (5, SVector(0.0, -1.0, 0.0)),
               (8, SVector(1.0, 0.0, 0.0)))
    mh = hmr ? 3.024 : 1.008
    dm = mh - 1.008
    for (host, dir) in h_hosts
        push!(pos, pos[a0 + host] + 0.109 * normalize(dir))
        push!(masses, mh)
        masses[a0 + host] -= dm
        push!(types, t_h)
    end
    # Neutral base charges + optional net_q spread across ring nitrogens/carbons
    q_local = [0.10, -0.15, 0.10, -0.15, 0.10, -0.15, -0.15, 0.10, -0.20,
               0.08, 0.08, 0.08, 0.08, 0.08]
    q_local .+= (net_q - sum(q_local)) / length(q_local)
    append!(charges, q_local)

    edges = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
             (1, 7), (7, 8), (8, 9), (9, 6),
             (2, 10), (3, 11), (4, 12), (5, 13), (8, 14))
    for (u, v) in edges
        iu = a0 + u; iv = a0 + v
        push!(gen_cons, (Int32(iu), Int32(iv), norm(pos[iu] - pos[iv])))
    end
    # Exclude all intra-ring pairs (14 atoms, diameter <= 3 bonds) so rigid ring has zero internal clash
    for u in 1:14, v in (u + 1):14
        push!(coul_exc, (a0 + u, a0 + v, 0.0))
        push!(lj_exc, (a0 + u, a0 + v, 0.0))
    end
    return a0 + 1, a0 + 14
end

function _add_backbone_chain!(pos, masses, charges, types, gen_cons, star_cons,
                              bonds, angles, dihedrals, coul_exc, lj_exc,
                              c::SVector{3,Float64}, n_heavy::Int,
                              t_heavy::AbstractVector{Int32}, t_h::Int32;
                              hmr::Bool=false, net_q::Float64=-2.0)
    a0 = length(pos)
    r_cc = 0.153
    mh = hmr ? 3.024 : 1.008
    dm = mh - 1.008
    # Heavy backbone atoms (P-O-C-C-... anionic phosphate-like chain)
    for k in 0:(n_heavy - 1)
        p = c + SVector(k * r_cc * 0.84, (isodd(k) ? 0.54 : 0.0) * r_cc, 0.02 * sin(Float64(k)))
        push!(pos, p)
        push!(masses, iszero(k % 3) ? 30.974 : 15.999)
        push!(types, t_heavy[mod(k, length(t_heavy)) + 1])
        push!(charges, 0.0)
    end
    # Make first 4 backbone atoms a coupled general constraint chain; remaining heavy bonds harmonic
    n_gen_bb = min(n_heavy, 4)
    for k in 1:(n_gen_bb - 1)
        u = a0 + k; v = a0 + k + 1
        push!(gen_cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
    end
    for k in n_gen_bb:(n_heavy - 1)
        u = a0 + k; v = a0 + k + 1
        push!(bonds, (Int32(u), Int32(v), 25000.0, norm(pos[u] - pos[v])))
    end
    # Angles & dihedrals along the heavy chain
    for k in 1:(n_heavy - 2)
        u = a0 + k; v = a0 + k + 1; w = a0 + k + 2
        v1 = normalize(pos[u] - pos[v]); v2 = normalize(pos[w] - pos[v])
        th0 = acos(clamp(dot(v1, v2), -1.0, 1.0))
        push!(angles, (Int32(u), Int32(v), Int32(w), 400.0, th0))
    end
    for k in 1:(n_heavy - 3)
        push!(dihedrals, (Int32(a0 + k), Int32(a0 + k + 1), Int32(a0 + k + 2), Int32(a0 + k + 3), 2.5, 3, 0.0))
    end
    # Exocyclic H atoms: on atoms 1, 3 (part of general chain), and star hubs on atoms 5..n_heavy (k=1..3 H)
    dirs = (normalize(SVector(0.0, 0.0, 1.0)),
            normalize(SVector(0.0, 0.0, -1.0)),
            normalize(SVector(0.0, 1.0, 0.5)))
    for k in (1, 3)
        k <= n_gen_bb || continue
        ih = length(pos) + 1
        push!(pos, pos[a0 + k] + 0.109 * dirs[1])
        push!(masses, mh); masses[a0 + k] -= dm
        push!(types, t_h); push!(charges, 0.10)
        push!(gen_cons, (Int32(a0 + k), Int32(ih), 0.109))
    end
    for k in (n_gen_bb + 1):n_heavy
        n_h = min(3, 1 + mod(k, 3))
        for m in 1:n_h
            ih = length(pos) + 1
            push!(pos, pos[a0 + k] + 0.109 * dirs[m])
            push!(masses, mh); masses[a0 + k] -= dm
            push!(types, t_h); push!(charges, 0.08)
            push!(star_cons, (Int32(a0 + k), Int32(ih), 0.109))
        end
    end
    # Distribute remaining charge across heavy backbone atoms so total chain charge == net_q
    q_h_sum = sum(charges[(a0 + n_heavy + 1):end]; init=0.0)
    q_per_heavy = (net_q - q_h_sum) / n_heavy
    for k in 1:n_heavy
        charges[a0 + k] = q_per_heavy
    end
    # Exclude all intra-chain pairs within 3 hops (for short chains <= 18 atoms, exclude all internal pairs cleanly)
    a1 = length(pos)
    for u in (a0 + 1):a1, v in (u + 1):a1
        d = norm(pos[u] - pos[v])
        if d < 0.42
            push!(coul_exc, (u, v, 0.0)); push!(lj_exc, (u, v, 0.0))
        elseif d < 0.55
            push!(coul_exc, (u, v, 0.8333333)); push!(lj_exc, (u, v, 0.5))
        end
    end
    return a0 + 1, a1
end

function _build_bonded_terms(::Type{T}, N::Int, bonds, angles, dihedrals, impropers) where {T}
    fams = Any[]
    if !isempty(bonds)
        bp = Tuple{Int32,Int32}[(b[1], b[2]) for b in bonds]
        push!(fams, BF.BondedFamily(BF.HarmonicBondKind(),
            BF.build_interaction_table(N, bp, collect(1:length(bp))),
            (CuArray(T[T(b[3]) for b in bonds]), CuArray(T[T(b[4]) for b in bonds])),
            T, 3; name=:harmonic_bonds))
    end
    if !isempty(angles)
        ap = NTuple{3,Int32}[(a[1], a[2], a[3]) for a in angles]
        push!(fams, BF.BondedFamily(BF.HarmonicAngleKind(),
            BF.build_interaction_table(N, ap, collect(1:length(ap))),
            (CuArray(T[T(a[4]) for a in angles]), CuArray(T[T(a[5]) for a in angles])),
            T, 3; name=:harmonic_angles))
    end
    if !isempty(dihedrals)
        dp = NTuple{4,Int32}[(d[1], d[2], d[3], d[4]) for d in dihedrals]
        nd = length(dihedrals)
        push!(fams, BF.BondedFamily(BF.FourierTorsionKind(),
            BF.build_interaction_table(N, dp, collect(1:nd)),
            (CuArray(Int32.(0:(nd - 1))),
             CuArray(fill(Int32(1), nd)),
             CuArray(T[T(d[5]) for d in dihedrals]),
             CuArray(T[T(d[6]) for d in dihedrals]),
             CuArray(T[T(d[7]) for d in dihedrals])),
            T, 3; name=:fourier_dihedrals))
    end
    if !isempty(impropers)
        ip = NTuple{4,Int32}[(d[1], d[2], d[3], d[4]) for d in impropers]
        push!(fams, BF.BondedFamily(BF.HarmonicImproperKind(),
            BF.build_interaction_table(N, ip, collect(1:length(ip))),
            (CuArray(T[T(d[5]) for d in impropers]), CuArray(T[T(d[6]) for d in impropers])),
            T, 3; name=:harmonic_impropers))
    end
    isempty(fams) && return nothing
    return BF.BondedTerms(Tuple(fams), 3)
end

# ------------------------------------------------------------------------------
# 6. Synthetic Solvated Peptide + Bicyclic Ligand Builder
# ------------------------------------------------------------------------------

"""
    build_peptide_ligand_system(T=Float64; nw_side=5, spacing=0.45, ...)

Synthetic solvated peptide + bicyclic ligand with typed bonded terms (bonds,
angles, dihedrals, impropers), star & general (`general.n > 0`) constraints,
SPC/E rigid water (`RigidWater`), and `ESP` on `:cluster`.
"""
function build_peptide_ligand_system(::Type{T}=Float64;
                                     nw_side::Int=5,
                                     spacing::Float64=0.45,
                                     rc::Float64=0.72,
                                     skin::Float64=0.16,
                                     dt::Float64=0.002,
                                     temp_K::Float64=300.0,
                                     with_esp::Bool=true,
                                     with_disp::Bool=false,
                                     hmr::Bool=false,
                                     force_accumulation::Symbol=:auto,
                                     list_intervals::Union{Nothing,Tuple{Int,Int}}=(20, 4),
                                     unwrap::Bool=false,
                                     seed::Int=3001) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    L = nw_side * spacing
    box = (L, L, L)
    θw = 2.0 * asin(SPCE_HH_NM / (2.0 * SPCE_OH_NM))

    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    star_cons = Tuple{Int32,Int32,Float64}[]; gen_cons = Tuple{Int32,Int32,Float64}[]
    coul_exc = Tuple{Int,Int,Float64}[]; lj_exc = Tuple{Int,Int,Float64}[]
    bonds = Tuple{Int32,Int32,Float64,Float64}[]
    angles = Tuple{Int32,Int32,Int32,Float64,Float64}[]
    dihedrals = Tuple{Int32,Int32,Int32,Int32,Float64,Int,Float64}[]
    impropers = Tuple{Int32,Int32,Int32,Int32,Float64,Float64}[]

    # Bicyclic ligand (general ring constraint, neutral) + peptide chain (stars + general chain + bonded terms)
    _add_purine_ring!(pos, masses, charges, types, gen_cons, coul_exc, lj_exc,
                      SVector(-0.55, -0.45, -0.20), Int32[3, 4], Int32(5); hmr=hmr, net_q=0.0)
    b0, _ = _add_backbone_chain!(pos, masses, charges, types, gen_cons, star_cons,
                                 bonds, angles, dihedrals, coul_exc, lj_exc,
                                 SVector(-0.30, 0.45, 0.25), 7, Int32[3, 4], Int32(5);
                                 hmr=hmr, net_q=0.0)
    push!(impropers, (Int32(b0), Int32(b0 + 1), Int32(b0 + 2), Int32(b0 + 3), 25.0, 0.0))

    n_sol = length(pos)
    waters = NTuple{3,Int}[]
    for ix in 0:(nw_side - 1), iy in 0:(nw_side - 1), iz in 0:(nw_side - 1)
        op = SVector(-0.5 * L + (ix + 0.5) * spacing,
                     -0.5 * L + (iy + 0.5) * spacing,
                     -0.5 * L + (iz + 0.5) * spacing)
        too_close = any(1:n_sol) do s
            dx = mic(op[1] - pos[s][1], L)
            dy = mic(op[2] - pos[s][2], L)
            dz = mic(op[3] - pos[s][3], L)
            dx * dx + dy * dy + dz * dz < 0.36^2
        end
        too_close && continue
        uvec = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        pvec = normalize(cross(uvec, SVector(randn(rng), randn(rng), randn(rng))))
        o = length(pos) + 1
        push!(pos, op, op + SPCE_OH_NM * uvec, op + SPCE_OH_NM * (cos(θw) * uvec + sin(θw) * pvec))
        append!(masses, (SPCE_MO_U, SPCE_MH_U, SPCE_MH_U))
        append!(types, (Int32(1), Int32(2), Int32(2)))
        append!(charges, (-0.8476, 0.4238, 0.4238))
        push!(waters, (o, o + 1, o + 2))
        for (a, b) in ((o, o + 1), (o, o + 2), (o + 1, o + 2))
            push!(coul_exc, (a, b, 0.0)); push!(lj_exc, (a, b, 0.0))
        end
    end

    N = length(pos)
    kT = KB_GROMACS * temp_K
    V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
    for d in 1:3
        com = sum(masses[i] * V0[d, i] for i in 1:N) / sum(masses)
        V0[d, :] .-= com
    end

    facc = force_accumulation === :auto ? (T === Float32 ? :fixed64 : :auto) : force_accumulation
    st = SC.build_simulation(;
        N=N, box=T.(box), nonbonded=:lj, cutoff=T(rc), skin=T(skin), cap=Int32(512),
        epsilon=T(SPCE_EPS_KJ), sigma=T(SPCE_SIGMA_NM), mass=T.(masses),
        temperature=zero(T), dt=T(dt), precision=(T === Float64 ? :f64 : :f32),
        charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=facc, neigh_interval=20, unwrapped_positions=unwrap,
    )
    copyto!(st.rx, T[mic(p[1], L) for p in pos])
    copyto!(st.ry, T[mic(p[2], L) for p in pos])
    copyto!(st.rz, T[mic(p[3], L) for p in pos])
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && SC.sync_unwrapped!(st)
    copyto!(st.typeid, types)

    # 5-type Lorentz-Berthelot table: 1=OW, 2=HW(0), 3=C, 4=N/O, 5=H_sol(0)
    sig_d = [SPCE_SIGMA_NM, 0.0, 0.340, 0.325, 0.0]
    eps_d = [SPCE_EPS_KJ,   0.0, 0.458, 0.711, 0.0]
    sig = T[(eps_d[a] > 0 && eps_d[b] > 0) ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:5, b in 1:5]
    eps = T[sqrt(eps_d[a] * eps_d[b]) for a in 1:5, b in 1:5]
    rcm = T[(eps_d[a] > 0 && eps_d[b] > 0) ? rc : 0.0 for a in 1:5, b in 1:5]
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)

    if list_intervals === nothing
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin)
    else
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin, list_intervals=list_intervals)
    end

    exc4 = Tuple{Int32,Int32,Float64,Float64}[
        (Int32(coul_exc[k][1]), Int32(coul_exc[k][2]), coul_exc[k][3], lj_exc[k][3])
        for k in eachindex(coul_exc)
    ]
    if with_esp
        attach_esp_box!(st, box, rc; coulomb_prefactor=KE_GROMACS, exceptions=exc4)
    else
        SC.set_lj_exceptions!(st, lj_exc)
    end
    with_disp && attach_disp_box!(st, box, rc)

    bterms = _build_bonded_terms(T, N, bonds, angles, dihedrals, impropers)
    bterms === nothing || SC.attach_bonded_terms!(st, bterms)
    SC.attach_rigid_water!(st, waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM,
                           tolerance=(T === Float32 ? 1e-5 : 1e-12), maxiter=200)
    SC.attach_constraint_clusters!(st, vcat(star_cons, gen_cons);
                                   tolerance=(T === Float32 ? 1e-7 : 1e-12), maxiter=200,
                                   project_initial=true)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    SC.invalidate_forces!(st)
    return st, (; waters, oh=SPCE_OH_NM, hh=SPCE_HH_NM, star_cons, gen_cons,
                  masses, charges, kT, rc, dt, box)
end

# ------------------------------------------------------------------------------
# 7. Synthetic Nucleic-Acid / Polyelectrolyte Stress Fixture (n_act = 40, HMR 4 fs)
# ------------------------------------------------------------------------------

"""
    build_polyelectrolyte_system(T=Float32; n_act_target=40, net_charge_mode=:background, hmr=true, ...)

Synthetic unseen nucleic-acid / polyelectrolyte stress fixture in GROMACS units:
- High net negative charge (`-12 e` across anionic phosphate chains & purine rings),
  supporting `net_charge_mode = :background` OR `:counterions` (explicit Na+ ions).
- Exactly `n_act_target = 40` distinct active Lorentz–Berthelot LJ types (+ 8 zero-LJ
  H types => `ntypes = 48`), exercising ClusterPairs' compacted `LJ_LB_SHARED` path!
- Coupled `general.n > 0` bicyclic ring + chain constraints + `stars.n > 0` star
  constraints + typed bonded terms + explicit SPC/E rigid waters.
- 4 fs Hydrogen Mass Repartitioning (`hmr=true`, `dt=0.004` ps) ready for fused
  inter-step BAOAB + scatter fusion + NPT (`DeviceCRescale` & `MonteCarloBarostatSpec`).
"""
function build_polyelectrolyte_system(::Type{T}=Float32;
                                      n_act_target::Int=40,
                                      n_zero_types::Int=8,
                                      net_charge_mode::Symbol=:background,
                                      nw_side::Int=6,
                                      spacing::Float64=0.48,
                                      rc::Float64=0.75,
                                      skin::Float64=0.18,
                                      dt::Float64=0.004,
                                      temp_K::Float64=300.0,
                                      hmr::Bool=true,
                                      force_accumulation::Symbol=:auto,
                                      list_intervals::Union{Nothing,Tuple{Int,Int}}=(20, 4),
                                      unwrap::Bool=false,
                                      seed::Int=4001) where {T<:AbstractFloat}
    net_charge_mode in (:background, :counterions) ||
        throw(ArgumentError("net_charge_mode must be :background or :counterions"))
    rng = MersenneTwister(seed)
    L = nw_side * spacing
    box = (L, L, L)
    θw = 2.0 * asin(SPCE_HH_NM / (2.0 * SPCE_OH_NM))

    ntypes = n_act_target + n_zero_types
    # Type layout:
    #   1               : water O (active LJ)
    #   2 .. n_act-1    : nucleic-acid heavy atom types (38 distinct active LJ types)
    #   n_act           : Na+ counterion type (active LJ)
    #   n_act+1 .. nt   : zero-LJ hydrogen types (water H = n_act+1, solute H = n_act+2..nt)
    t_ow = Int32(1)
    t_na = Int32(n_act_target)
    t_hw = Int32(n_act_target + 1)
    sol_heavy_types = Int32.(2:(n_act_target - 1))
    sol_h_types = Int32.((n_act_target + 2):ntypes)

    pos = SVector{3,Float64}[]; masses = Float64[]; charges = Float64[]; types = Int32[]
    star_cons = Tuple{Int32,Int32,Float64}[]; gen_cons = Tuple{Int32,Int32,Float64}[]
    coul_exc = Tuple{Int,Int,Float64}[]; lj_exc = Tuple{Int,Int,Float64}[]
    bonds = Tuple{Int32,Int32,Float64,Float64}[]
    angles = Tuple{Int32,Int32,Int32,Float64,Float64}[]
    dihedrals = Tuple{Int32,Int32,Int32,Int32,Float64,Int,Float64}[]
    impropers = Tuple{Int32,Int32,Int32,Int32,Float64,Float64}[]

    # Place 3 anionic phosphate-like backbone chains (-3 e each) + 3 purine bicyclic bases (-1 e each)
    # Total solute charge = -12.0 e! Spread cleanly across the box with >= 0.7 nm separation.
    chain_centers = (
        SVector(-0.85, -0.75, -0.55),
        SVector(-0.85,  0.65,  0.10),
        SVector(-0.85, -0.05,  0.75),
    )
    ring_centers = (
        SVector( 0.65, -0.75, -0.55),
        SVector( 0.65,  0.65,  0.10),
        SVector( 0.65, -0.05,  0.75),
    )
    cursor = 0
    for (ci, cc) in enumerate(chain_centers)
        slice = Int32[sol_heavy_types[mod(cursor + k, length(sol_heavy_types)) + 1] for k in 0:6]
        cursor += 7
        th = sol_h_types[mod(ci - 1, length(sol_h_types)) + 1]
        b0, _ = _add_backbone_chain!(pos, masses, charges, types, gen_cons, star_cons,
                                     bonds, angles, dihedrals, coul_exc, lj_exc,
                                     cc, 7, slice, th; hmr=hmr, net_q=-3.0)
        push!(impropers, (Int32(b0), Int32(b0 + 1), Int32(b0 + 2), Int32(b0 + 3), 20.0, 0.0))
    end
    for (ri, rc_pos) in enumerate(ring_centers)
        slice = Int32[sol_heavy_types[mod(cursor + k, length(sol_heavy_types)) + 1] for k in 0:8]
        cursor += 9
        th = sol_h_types[mod(ri + 2, length(sol_h_types)) + 1]
        _add_purine_ring!(pos, masses, charges, types, gen_cons, coul_exc, lj_exc,
                          rc_pos, slice, th; hmr=hmr, net_q=-1.0)
    end
    # Ensure every single active solute type 2..(n_act_target-1) is actually used by at least one atom
    used_types = Set(types)
    for t in sol_heavy_types
        t in used_types && continue
        # Re-tag a solute heavy atom safely (preserving exact LJ table coverage)
        for idx in eachindex(types)
            if types[idx] in sol_heavy_types && count(==(types[idx]), types) > 1
                types[idx] = t
                push!(used_types, t)
                break
            end
        end
    end

    solute_net_q = round(sum(charges))
    n_counterions = net_charge_mode === :counterions ? Int(round(-solute_net_q)) : 0
    n_sol = length(pos)

    # Collect collision-free lattice sites for counterions & SPC/E waters
    free_sites = SVector{3,Float64}[]
    for ix in 0:(nw_side - 1), iy in 0:(nw_side - 1), iz in 0:(nw_side - 1)
        op = SVector(-0.5 * L + (ix + 0.5) * spacing,
                     -0.5 * L + (iy + 0.5) * spacing,
                     -0.5 * L + (iz + 0.5) * spacing)
        too_close = any(1:n_sol) do s
            dx = mic(op[1] - pos[s][1], L)
            dy = mic(op[2] - pos[s][2], L)
            dz = mic(op[3] - pos[s][3], L)
            dx * dx + dy * dy + dz * dz < 0.38^2
        end
        too_close || push!(free_sites, op)
    end
    length(free_sites) >= n_counterions + 20 || error("Not enough free solvent sites for polyelectrolyte box")

    # Place explicit neutralizing Na+ counterions evenly spaced among free_sites (when requested)
    ion_slot_set = n_counterions > 0 ?
        Set(round.(Int, range(1, length(free_sites); length=n_counterions))) : Set{Int}()
    ion_indices = Int[]
    waters = NTuple{3,Int}[]
    for (si, op) in enumerate(free_sites)
        if si in ion_slot_set
            push!(pos, op)
            push!(masses, 22.98977)
            push!(types, t_na)
            push!(charges, 1.0)
            push!(ion_indices, length(pos))
        else
            uvec = normalize(SVector(randn(rng), randn(rng), randn(rng)))
            pvec = normalize(cross(uvec, SVector(randn(rng), randn(rng), randn(rng))))
            o = length(pos) + 1
            push!(pos, op, op + SPCE_OH_NM * uvec, op + SPCE_OH_NM * (cos(θw) * uvec + sin(θw) * pvec))
            append!(masses, (SPCE_MO_U, SPCE_MH_U, SPCE_MH_U))
            append!(types, (t_ow, t_hw, t_hw))
            append!(charges, (-0.8476, 0.4238, 0.4238))
            push!(waters, (o, o + 1, o + 2))
            for (a, b) in ((o, o + 1), (o, o + 2), (o + 1, o + 2))
                push!(coul_exc, (a, b, 0.0)); push!(lj_exc, (a, b, 0.0))
            end
        end
    end

    # Exact charge neutralization in :counterions mode (correct floating rounding)
    if net_charge_mode === :counterions && !isempty(ion_indices)
        drift_q = sum(charges)
        charges[ion_indices[1]] -= drift_q
    end

    N = length(pos)
    kT = KB_GROMACS * temp_K
    V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
    for d in 1:3
        com = sum(masses[i] * V0[d, i] for i in 1:N) / sum(masses)
        V0[d, :] .-= com
    end

    facc = force_accumulation === :auto ? (T === Float32 ? :fixed64 : :auto) : force_accumulation
    st = SC.build_simulation(;
        N=N, box=T.(box), nonbonded=:lj, cutoff=T(rc), skin=T(skin), cap=Int32(600),
        epsilon=T(SPCE_EPS_KJ), sigma=T(SPCE_SIGMA_NM), mass=T.(masses),
        temperature=zero(T), dt=T(dt), precision=(T === Float64 ? :f64 : :f32),
        charges=T.(charges), spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=facc, neigh_interval=20, unwrapped_positions=unwrap,
    )
    copyto!(st.rx, T[mic(p[1], L) for p in pos])
    copyto!(st.ry, T[mic(p[2], L) for p in pos])
    copyto!(st.rz, T[mic(p[3], L) for p in pos])
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    unwrap && SC.sync_unwrapped!(st)
    copyto!(st.typeid, types)

    # Exact Lorentz-Berthelot pair table with `n_act_target` distinct active types + `n_zero_types` zero-LJ types
    sig_d = zeros(Float64, ntypes)
    eps_d = zeros(Float64, ntypes)
    sig_d[1] = SPCE_SIGMA_NM; eps_d[1] = SPCE_EPS_KJ
    for a in 2:n_act_target
        sig_d[a] = 0.255 + 0.0032 * (a - 1)   # strictly distinct in [0.258, 0.380] nm
        eps_d[a] = 0.160 + 0.0190 * (a - 1)   # strictly distinct in [0.179, 0.901] kJ/mol
    end
    sig = T[(eps_d[a] > 0 && eps_d[b] > 0) ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:ntypes, b in 1:ntypes]
    eps = T[sqrt(eps_d[a] * eps_d[b]) for a in 1:ntypes, b in 1:ntypes]
    rcm = T[(eps_d[a] > 0 && eps_d[b] > 0) ? rc : 0.0 for a in 1:ntypes, b in 1:ntypes]
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)

    if list_intervals === nothing
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin)
    else
        SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.5 * skin, list_intervals=list_intervals)
    end

    exc4 = Tuple{Int32,Int32,Float64,Float64}[
        (Int32(coul_exc[k][1]), Int32(coul_exc[k][2]), coul_exc[k][3], lj_exc[k][3])
        for k in eachindex(coul_exc)
    ]
    es_nc = net_charge_mode === :background ? :background : :error
    attach_esp_box!(st, box, rc; coulomb_prefactor=KE_GROMACS, net_charge=es_nc, exceptions=exc4)

    bterms = _build_bonded_terms(T, N, bonds, angles, dihedrals, impropers)
    bterms === nothing || SC.attach_bonded_terms!(st, bterms)
    SC.attach_rigid_water!(st, waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM,
                           tolerance=(T === Float32 ? 1e-5 : 1e-12), maxiter=200)
    SC.attach_constraint_clusters!(st, vcat(star_cons, gen_cons);
                                   tolerance=(T === Float32 ? 1e-7 : 1e-12), maxiter=200,
                                   project_initial=true)
    RW.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    SC.invalidate_forces!(st)
    return st, (; waters, oh=SPCE_OH_NM, hh=SPCE_HH_NM, star_cons, gen_cons,
                  masses, charges, total_charge=sum(charges), n_act_target, ntypes,
                  kT, rc, dt, box, n_sol, ion_indices)
end

# ------------------------------------------------------------------------------
# 8. Anisotropic 1:1:3 Orthorhombic Slab / Membrane Builder (Workflow ParticleSystem)
# ------------------------------------------------------------------------------

"""
    build_slab_system(; n_xy=5, n_z_slab=4, L_xy=7.0, L_z=21.0, molecular=true, ...)

Synthetic `1:1:3` orthorhombic slab (`L_xy × L_xy × 3*L_xy`) with a cohesive
liquid/amphiphile dimer slab centered at `z = 0` surrounded by vacuum/vapor along `z`.
Suitable for `Workflow.MonteCarloBarostat(mode=:semiisotropic, scale=:molecules)`,
`mode=:z`, `PressureObservable` surface tension, and severe `< 0.65×` compression.
"""
function build_slab_system(; n_xy::Int=5,
                           n_z_slab::Int=4,
                           L_xy::Float64=7.0,
                           L_z::Float64=3.0 * L_xy,
                           slab_z_span::Float64=0.35 * L_z,
                           bond_r0::Float64=0.95,
                           molecular::Bool=true,
                           with_charges::Bool=false,
                           kT::Float64=0.75,
                           seed::Int=5001)
    rng = MersenneTwister(seed)
    ax = L_xy / n_xy
    ay = L_xy / n_xy
    az = slab_z_span / n_z_slab
    pos = SVector{3,Float64}[]
    vel = SVector{3,Float64}[]
    typeids = Int32[]
    charges = Float64[]
    bonds = Tuple{Int32,Int32}[]

    idx = Int32(0)
    for ix in 0:(n_xy - 1), iy in 0:(n_xy - 1), iz in 0:(n_z_slab - 1)
        cx = (ix + 0.5) * ax - 0.5 * L_xy + 0.04 * ax * (rand(rng) - 0.5)
        cy = (iy + 0.5) * ay - 0.5 * L_xy + 0.04 * ay * (rand(rng) - 0.5)
        cz = (iz + 0.5) * az - 0.5 * slab_z_span + 0.04 * az * (rand(rng) - 0.5)
        if molecular
            # Orient dimer along z with slight tilt (amphiphilic bilayer/slab motif)
            dz = 0.5 * bond_r0 * 0.92
            dx = 0.5 * bond_r0 * sqrt(1.0 - 0.92^2) * (isodd(ix + iy) ? 1.0 : -1.0)
            p1 = SVector(mic(cx - dx, L_xy), mic(cy, L_xy), mic(cz - dz, L_z))
            p2 = SVector(mic(cx + dx, L_xy), mic(cy, L_xy), mic(cz + dz, L_z))
            push!(pos, p1, p2)
            push!(typeids, Int32(1), Int32(2))
            push!(charges, 0.35, -0.35)
            push!(bonds, (idx + Int32(1), idx + Int32(2)))
            idx += Int32(2)
        else
            push!(pos, SVector(mic(cx, L_xy), mic(cy, L_xy), mic(cz, L_z)))
            push!(typeids, Int32(1))
            push!(charges, isodd(ix + iy + iz) ? 0.35 : -0.35)
            idx += Int32(1)
        end
    end

    N = length(pos)
    vraw = randn(rng, 3, N) .* sqrt(kT)
    for d in 1:3; vraw[d, :] .-= mean(vraw[d, :]); end
    for i in 1:N
        push!(vel, SVector(vraw[1, i], vraw[2, i], vraw[3, i]))
    end
    if with_charges && !molecular && isodd(N)
        charges[end] = 0.0
    end

    sys = if molecular
        WF.ParticleSystem(
            pos;
            velocities=vel,
            box=WF.PeriodicBox((L_xy, L_xy, L_z)),
            types=[:Head, :Tail],
            typeids=typeids,
            masses=Dict(:Head => 1.0, :Tail => 1.0),
            charges=(with_charges ? charges : nothing),
            topology=WF.Topology(bonds=bonds, exclusions=bonds),
        )
    else
        WF.ParticleSystem(
            pos;
            velocities=vel,
            box=WF.PeriodicBox((L_xy, L_xy, L_z)),
            types=[:A],
            typeids=typeids,
            masses=Dict(:A => 1.0),
            charges=(with_charges ? charges : nothing),
        )
    end
    return sys, (; box=(L_xy, L_xy, L_z), bonds, bond_r0, N)
end

# ------------------------------------------------------------------------------
# 9. Synthetic 2D Fluid Builders (Low-Level SimulationState & Workflow ParticleSystem)
# ------------------------------------------------------------------------------

function build_fluid_2d_coords(; nx::Int=8, ny::Int=8, spacing::Float64=1.35,
                               kT::Float64=0.8, seed::Int=6001)
    rng = MersenneTwister(seed)
    N = nx * ny
    Lx = nx * spacing; Ly = ny * spacing
    rx = Vector{Float64}(undef, N); ry = Vector{Float64}(undef, N)
    idx = 0
    for ix in 0:(nx - 1), iy in 0:(ny - 1)
        idx += 1
        rx[idx] = mic((ix + 0.5) * spacing - 0.5 * Lx + 0.05 * spacing * (rand(rng) - 0.5), Lx)
        ry[idx] = mic((iy + 0.5) * spacing - 0.5 * Ly + 0.05 * spacing * (rand(rng) - 0.5), Ly)
    end
    vx = randn(rng, N) .* sqrt(kT); vy = randn(rng, N) .* sqrt(kT)
    vx .-= mean(vx); vy .-= mean(vy)
    return (rx, ry), (vx, vy), (Lx, Ly)
end

function build_fluid_2d_state(::Type{T}=Float64;
                              nx::Int=8, ny::Int=8, spacing::Float64=1.35,
                              nonbonded::Symbol=:wca, epsilon::Float64=1.0,
                              sigma::Float64=1.0, cutoff::Float64=2.5,
                              skin::Float64=0.35, dt::Float64=0.002,
                              kT::Float64=0.8, spatial_reorder::Bool=false,
                              reorder_interval::Int=10, unwrap::Bool=false,
                              seed::Int=6001) where {T<:AbstractFloat}
    pos, vel, box = build_fluid_2d_coords(; nx, ny, spacing, kT, seed)
    N = nx * ny
    rc = nonbonded === :wca ? 2.0^(1 / 6) * sigma : cutoff
    st = SC.build_simulation(;
        N=N, box=T.(box), cutoff=T(rc), skin=T(skin), cap=Int32(96), neigh_interval=10,
        nonbonded=nonbonded, epsilon=T(epsilon), sigma=T(sigma),
        mass=one(T), temperature=zero(T), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=spatial_reorder, reorder_interval=reorder_interval,
        unwrapped_positions=unwrap,
    )
    copyto!(st.rx, T.(pos[1])); copyto!(st.ry, T.(pos[2]))
    copyto!(st.vx, T.(vel[1])); copyto!(st.vy, T.(vel[2]))
    unwrap && SC.sync_unwrapped!(st)
    SC.invalidate_forces!(st)
    return st, (; pos, vel, box, N)
end

function build_fluid_2d_system(; nx::Int=8, ny::Int=8, spacing::Float64=1.35,
                               species::Int=2, kT::Float64=0.8, seed::Int=6001)
    pos, vel, box = build_fluid_2d_coords(; nx, ny, spacing, kT, seed)
    N = nx * ny
    pts = [SVector(pos[1][i], pos[2][i]) for i in 1:N]
    vels = [SVector(vel[1][i], vel[2][i]) for i in 1:N]
    tnames = [Symbol("T", s) for s in 1:species]
    tids = Int32[mod(i - 1, species) + 1 for i in 1:N]
    masses = Dict(tnames[s] => 1.0 + 0.25 * (s - 1) for s in 1:species)
    sys = WF.ParticleSystem(pts; velocities=vels, box=WF.PeriodicBox(box),
                            types=tnames, typeids=tids, masses=masses)
    return sys, (; pos, vel, box, N, types=tnames, typeids=tids)
end

end # module BiomolecularFixtures
