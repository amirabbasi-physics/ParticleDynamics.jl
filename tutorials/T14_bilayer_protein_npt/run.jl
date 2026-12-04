# Tutorial T14: Anisotropic Bilayer Membranes (`:semiisotropic` NPT + `LJPME`) &
#               Solvated Protein Stability (`4 fs` HMR + GSD Restarts)
# ==============================================================================
# Part 2 biomolecular membrane and protein validation tutorial (ParticleDynamics v1.2.0).
# 100% self-contained in GROMACS units (nm / kJ·mol⁻¹ / ps / u / e), Float32
# with deterministic `:fixed64` cluster force accumulation and zero external
# files or downloads.
#
# Part A — Hydrated United-Atom Phospholipid Bilayer (`UA-DMPC`, 46 UA beads/lipid:
#          Berger/OPLS zwitterionic PC + glycerol-ester headgroup & twin C₁₄ TraPPE-UA
#          acyl chains in explicit rigid SPC/E water):
#   - `MonteCarloBarostat(; mode=:semiisotropic, scale=:molecules, tune=true)`
#   - Truncated LJ (`rc = 0.90, 1.20 nm`) vs. fused dual-mesh `C²-ESP` +
#     `DispersionESP` (`LJPME`, `rc = 0.90, 1.10 nm`, `tune_dispersion`)
#   - Full `GSDWriter` -> `ParticleSystem.from_gsd` + `electrostatics_from_gsd`
#     + `dispersion_from_gsd` + `restore_barostat!` checkpoint restart audit
#   - Demonstrates Wennberg et al. (2013, 2015) & Yu et al. (2021) interfacial
#     dispersion shift on a self-contained Berger/OPLS/TraPPE UA-DMPC model
#
# Part B — Solvated All-Atom α-Helical Polypeptide (`Ace–Ala₁₂–Nme`, 132 atoms)
#          in Explicit Rigid TIP3P Water:
#   - Exact AMBER ff99SB* bonded & 1–4 `scaled_pairs` `(i, j, 1/1.2, 0.5)`
#   - `minimize!(sim; method=FIRE(...))` -> `StochasticCellRescaling` (`DeviceCRescale`)
#   - `ConstraintClusters.extract_hbond_constraints` + `ConstraintClusters.apply_hmr`
#   - `ConstraintClusterSpec` (`SHAKE`/`RATTLE`) + `RigidWaterConstraint(settle_mode=:df64)`
#   - `2 fs` standard vs. `4 fs` HMR (`m_H = 3.024 u`) parity & ~1.9–2.0× speedup,
#     with the `4 fs` HMR production split across a zero-drift GSD checkpoint restart
#   - Reproduces Hopkins et al. (2015) JCTC 11:1864 & Best & Hummer (2009) JPCB 113:9004
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T14_bilayer_protein_npt/run.jl
#   julia --project tutorials/T14_bilayer_protein_npt/run.jl

using ParticleDynamics
using CUDA
using LinearAlgebra
using Random
using Statistics
using Printf
using StaticArrays

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics
const WF = ParticleDynamics.Workflow
const CC = ParticleDynamics.ConstraintClusters
const RW = ParticleDynamics.RigidWaterConstraints

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------------------
# Physical Constants (CODATA 2018, GROMACS units: nm, kJ/mol, ps, u, e)
# ------------------------------------------------------------------------------
const NA_MOL        = 6.02214076e23
const KB_GROMACS    = 0.00831446261815324       # kJ / (mol * K)
const KE_GROMACS    = 138.93545764498226        # kJ * nm / (mol * e^2)
const BAR_TO_GM     = 0.0602214076              # kJ / (mol * nm^3) per bar
const P_1BAR_GM     = 1.0 * BAR_TO_GM           # 0.0602214076 kJ / (mol * nm^3)
const U_NM3_TO_KGM3 = 1.0e24 / NA_MOL           # 1 u/nm^3 = 1.6605390666 kg/m^3
const U_NM3_TO_GCM3 = 1.0e21 / NA_MOL           # 1 u/nm^3 = 1.6605390666e-3 g/cm^3
const KAPPA_WATER   = 4.5e-5 / BAR_TO_GM        # nm^3 * mol / kJ

# Water model parameters (SPC/E for Part A bilayer; TIP3P for Part B AMBER helix)
const MASS_O        = 15.9994
const MASS_H        = 1.0080

const SPCE_SIGMA    = 0.316557
const SPCE_EPS      = 0.650194
const SPCE_QO       = -0.8476
const SPCE_QH       =  0.4238
const SPCE_OH       = 0.1000
const SPCE_HH       = 0.1632980861840232        # 2 * 0.1 * sin(109.47 deg / 2)

const TIP3P_SIGMA   = 0.315061
const TIP3P_EPS     = 0.636386
const TIP3P_QO      = -0.8340
const TIP3P_QH      =  0.4170
const TIP3P_OH      = 0.09572
const TIP3P_HH      = 0.15139006545247014       # 2 * 0.09572 * sin(104.52 deg / 2)

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

# ------------------------------------------------------------------------------
# Shared Geometry, Host Readout, Water Snapping & Diagnostics Helpers
# ------------------------------------------------------------------------------
function read_unpermuted(st::SC.SimulationState, arr::CuVector)
    h = Float64.(Array(arr))
    st.tag === nothing && return h
    out = similar(h)
    out[Array(st.tag)] = h
    return out
end

function extract_state_snapshot(st::SC.SimulationState)
    SC._engine_boundary!(st.engine, st)
    rx = read_unpermuted(st, st.rx)
    ry = read_unpermuted(st, st.ry)
    rz = read_unpermuted(st, st.rz)
    vx = read_unpermuted(st, st.vx)
    vy = read_unpermuted(st, st.vy)
    vz = read_unpermuted(st, st.vz)
    box = (Float64(st.box3[1]), Float64(st.box3[2]), Float64(st.box3[3]))
    pos = [SVector{3,Float64}(rx[i], ry[i], rz[i]) for i in eachindex(rx)]
    vel = [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in eachindex(vx)]
    return (; pos, vel, rx, ry, rz, vx, vy, vz, box)
end

function count_nans(st::SC.SimulationState)
    n = 0
    for arr in (st.rx, st.ry, st.rz, st.vx, st.vy, st.vz)
        h = Array(arr)
        n += count(x -> !isfinite(x), h)
    end
    return n
end

function mesh_string(solver)
    solver === nothing && return "none"
    m = ES.solver_mesh(solver)
    return "$(m[1])x$(m[2])x$(m[3])"
end

function draw_maxwell_velocities(masses::Vector{Float64}, kT::Float64, rng::AbstractRNG)
    N = length(masses)
    vx = randn(rng, N) .* sqrt.(kT ./ masses)
    vy = randn(rng, N) .* sqrt.(kT ./ masses)
    vz = randn(rng, N) .* sqrt.(kT ./ masses)
    mtot = sum(masses)
    vx .-= sum(masses .* vx) / mtot
    vy .-= sum(masses .* vy) / mtot
    vz .-= sum(masses .* vz) / mtot
    return [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in 1:N]
end

"""Snap every water molecule onto exact `(oh, hh)` geometry around its oxygen and H–O–H plane."""
function snap_water_geometry!(pos::Vector{SVector{3,Float64}},
                              waters::Vector{NTuple{3,Int32}},
                              oh::Float64, hh::Float64,
                              box::NTuple{3,Float64})
    Lx, Ly, Lz = box
    half_th = asin(clamp(hh / (2.0 * oh), -1.0, 1.0))
    c_ht = cos(half_th)
    s_ht = sin(half_th)
    for (io, ih1, ih2) in waters
        ro = pos[io]
        d1 = SVector(mic(pos[ih1][1] - ro[1], Lx), mic(pos[ih1][2] - ro[2], Ly), mic(pos[ih1][3] - ro[3], Lz))
        d2 = SVector(mic(pos[ih2][1] - ro[1], Lx), mic(pos[ih2][2] - ro[2], Ly), mic(pos[ih2][3] - ro[3], Lz))
        u1 = norm(d1) > 1e-8 ? d1 / norm(d1) : SVector(1.0, 0.0, 0.0)
        u2 = norm(d2) > 1e-8 ? d2 / norm(d2) : SVector(0.0, 1.0, 0.0)
        bis = u1 + u2
        b_hat = norm(bis) > 1e-8 ? bis / norm(bis) : SVector(1.0, 0.0, 0.0)
        perp = (u1 - u2) - dot(u1 - u2, b_hat) * b_hat
        if norm(perp) < 1e-8
            ref = abs(b_hat[1]) < 0.9 ? SVector(1.0, 0.0, 0.0) : SVector(0.0, 1.0, 0.0)
            perp = cross(b_hat, ref)
        end
        p_hat = perp / norm(perp)
        r1 = ro + oh * (c_ht * b_hat + s_ht * p_hat)
        r2 = ro + oh * (c_ht * b_hat - s_ht * p_hat)
        pos[ih1] = SVector(mic(r1[1], Lx), mic(r1[2], Ly), mic(r1[3], Lz))
        pos[ih2] = SVector(mic(r2[1], Lx), mic(r2[2], Ly), mic(r2[3], Lz))
    end
    return pos
end

function check_water_errors(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                            waters::Vector{NTuple{3,Int32}}, oh::Float64, hh::Float64,
                            box::NTuple{3,Float64})
    Lx, Ly, Lz = box
    max_doh = 0.0
    max_dhh = 0.0
    @inbounds for (io, ih1, ih2) in waters
        dx1 = mic(rx[ih1] - rx[io], Lx); dy1 = mic(ry[ih1] - ry[io], Ly); dz1 = mic(rz[ih1] - rz[io], Lz)
        dx2 = mic(rx[ih2] - rx[io], Lx); dy2 = mic(ry[ih2] - ry[io], Ly); dz2 = mic(rz[ih2] - rz[io], Lz)
        dxh = mic(rx[ih2] - rx[ih1], Lx); dyh = mic(ry[ih2] - ry[ih1], Ly); dzh = mic(rz[ih2] - rz[ih1], Lz)
        max_doh = max(max_doh, abs(sqrt(dx1^2 + dy1^2 + dz1^2) - oh), abs(sqrt(dx2^2 + dy2^2 + dz2^2) - oh))
        max_dhh = max(max_dhh, abs(sqrt(dxh^2 + dyh^2 + dzh^2) - hh))
    end
    return (; max_doh, max_dhh)
end

function check_constraint_errors(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                                 pairs::Vector{Tuple{Int32,Int32,Float64}},
                                 box::NTuple{3,Float64})
    Lx, Ly, Lz = box
    max_err = 0.0
    @inbounds for (i, j, d0) in pairs
        dx = mic(rx[j] - rx[i], Lx)
        dy = mic(ry[j] - ry[i], Ly)
        dz = mic(rz[j] - rz[i], Lz)
        max_err = max(max_err, abs(sqrt(dx^2 + dy^2 + dz^2) - d0))
    end
    return max_err
end

"""Exact IUPAC signed dihedral φ ∈ (-π, π] of ordered quartet (a, b, c, d)."""
function compute_dihedral(pa::SVector{3,Float64}, pb::SVector{3,Float64},
                          pc::SVector{3,Float64}, pd::SVector{3,Float64})
    b1 = pb - pa
    b2 = pc - pb
    b3 = pd - pc
    n1 = cross(b1, b2)
    n2 = cross(b2, b3)
    b2n = norm(b2)
    x = dot(n1, n2)
    y = b2n * dot(n1, b3)
    return atan(y, x)
end

"""Place atom D from (A, B, C) with bond length r_CD, bond angle θ_BCD (rad), and IUPAC dihedral φ_ABCD (rad)."""
function nerf_place(pa::SVector{3,Float64}, pb::SVector{3,Float64}, pc::SVector{3,Float64},
                    r_cd::Real, theta_bcd::Real, phi_abcd::Real)
    r = Float64(r_cd); th = Float64(theta_bcd); ph = Float64(phi_abcd)
    e1 = normalize(pc - pb)
    n  = normalize(cross(pb - pa, e1))
    e2 = cross(n, e1)
    return pc + r * (-cos(th) * e1 + sin(th) * (cos(ph) * e2 + sin(ph) * n))
end

"""Circular-mean center of mass along periodic z in [-Lz/2, Lz/2)."""
function circular_z_com(rz::Vector{Float64}, indices::Vector{Int}, Lz::Float64)
    s = 0.0; c = 0.0
    twopi_invL = 2.0 * pi / Lz
    @inbounds for i in indices
        ang = rz[i] * twopi_invL
        s += sin(ang)
        c += cos(ang)
    end
    return atan(s, c) / twopi_invL
end

# ==============================================================================
# PART A: Hydrated United-Atom Phospholipid Bilayer (Berger/TraPPE UA-DMPC,
#         46 UA beads/lipid, 2×C₁₄ myristoyl chains + SPC/E water)
#         under `:semiisotropic` MC NPT: Truncated LJ vs. `DispersionESP`
# ==============================================================================

# 12 types: SPC/E water (1-2) + Berger/OPLS PC headgroup & glycerol-ester (3-10) + TraPPE-UA tails (11-12)
const BILAYER_TYPES = [:OW, :HW, :LC3, :LNL, :LC2, :LOS, :LP, :LOM, :LC, :LO, :LP2, :LP3]
const BILAYER_SIGMA = Float64[
    SPCE_SIGMA, 0.0,
    0.3960, 0.3250, 0.3960, 0.3150, 0.3742, 0.3150, 0.3750, 0.3150,
    0.3920, 0.3850,
]
const BILAYER_EPS = Float64[
    SPCE_EPS, 0.0,
    0.6067, 0.7113, 0.4937, 0.7113, 0.8368, 0.8786, 0.4393, 0.8786,
    0.4400, 0.7500,
]
const BILAYER_MASS = Dict{Symbol,Float64}(
    :OW => MASS_O, :HW => MASS_H,
    :LC3 => 15.035, :LNL => 14.0067, :LC2 => 14.027, :LOS => 15.9994,
    :LP => 30.9738, :LOM => 15.9994, :LC => 12.011, :LO => 15.9994,
    :LP2 => 14.027, :LP3 => 15.035,
)
const DMPC_TAIL_BEADS = 13                   # C2..C14 per myristoyl chain (C1 = ester carbonyl)
const LIPID_NATOMS    = 20 + 2 * DMPC_TAIL_BEADS  # 46 united atoms per DMPC (molar mass 677.95 u)
const DMPC_BOND_PARAMS = Dict{Symbol,Tuple{Float64,Float64}}(
    :b_cn  => (300_000.0, 0.147),
    :b_cc  => (259_408.0, 0.153),
    :b_co  => (320_000.0, 0.143),
    :b_pos => (250_000.0, 0.161),
    :b_pom => (400_000.0, 0.148),
    :b_ceo => (376_560.0, 0.136),
    :b_cdo => (476_976.0, 0.123),
)
const DMPC_ANGLE_PARAMS = Dict{Symbol,Tuple{Float64,Float64}}(
    :a_ccc   => (519.65, deg2rad(114.0)),
    :a_tet   => (520.00, deg2rad(109.5)),
    :a_ompom => (530.00, deg2rad(120.0)),
    :a_poc   => (530.00, deg2rad(120.0)),
    :a_oco   => (670.00, deg2rad(124.0)),
    :a_occ   => (670.00, deg2rad(121.0)),
    :a_coce  => (585.00, deg2rad(115.0)),
)

"""
    make_single_dmpc_local()

Build one idealized 46-atom Berger/OPLS-style united-atom DMPC molecule in a local frame
(P at origin, twin C₁₄ myristoyl tails extending down `-z`, zwitterionic PC headgroup
extending up `+z` with compact lateral radius <= 0.28 nm for clash-free lattice packing).
This self-contained hybrid demonstration model pairs Berger (1997) / OPLS-UA nonbonded
parameters and TraPPE-UA acyl torsions with scaled zwitterionic PC headgroup partial
charges summing strictly to `0.000000 e` (balanced for OPLS 1-4 = 0.5 and SPC/E hydration
without external topology downloads). Because Berger-style LJ parameters were fitted with
finite cutoffs rather than LJPME, adding full lattice dispersion compresses `A_L` below
experimental DMPC (Kučerka et al. 2005, 2011) unless refitted (Yu et al. 2021).
"""
function make_single_dmpc_local()
    # Local indices 1..46:
    #   1..3: CM1..CM3 (LC3, +0.40) | 4: N (LNL, -0.50) | 5: CA (LC2, +0.30) | 6: CB (LC2, +0.40)
    #   7: OS1 (LOS, -0.80) | 8: P (LP, +1.70) | 9,10: OM1,OM2 (LOM, -0.80) | 11: OS2 (LOS, -0.70)
    #   12: G3 (LC2, +0.40) | 13: G2 (LC2/CH, +0.30, m=13.019)
    #   14: OE2 (LOS, -0.70) | 15: CE2 (LC, +0.70) | 16: OC2 (LO, -0.70)
    #   17: G1 (LC2, +0.50) | 18: OE1 (LOS, -0.70) | 19: CE1 (LC, +0.80) | 20: OC1 (LO, -0.60)
    #   21..33: sn-1 acyl tail C2..C14 (12 LP2 + 1 LP3, q=0) bonded to CE1 (19)
    #   34..46: sn-2 acyl tail C2..C14 (12 LP2 + 1 LP3, q=0) bonded to CE2 (15)
    p = Vector{SVector{3,Float64}}(undef, LIPID_NATOMS)
    th_tet = deg2rad(109.5)
    half_tet = deg2rad(54.75)

    # Exact tetrahedral phosphate core around P(8) = (0,0,0), upright along z
    p[8]  = SVector(0.0, 0.0, 0.0)
    p[7]  = 0.161 * SVector(cos(half_tet), 0.0,  sin(half_tet))                       # OS1 (+z)
    p[11] = 0.161 * SVector(cos(half_tet), 0.0, -sin(half_tet))                       # OS2 (-z)
    p[9]  = 0.148 * SVector(-0.5,  sqrt(3.0) / 2.0, 0.0)                              # OM1 (120 deg)
    p[10] = 0.148 * SVector(-0.5, -sqrt(3.0) / 2.0, 0.0)                              # OM2

    # Compact upright choline zigzag along +z
    p[6]  = p[7] + SVector(-0.080, 0.000, 0.118)                                      # CB (r=0.143)
    p[5]  = p[6] + SVector( 0.075, 0.000, 0.133)                                      # CA (r=0.153)
    p[4]  = p[5] + SVector(-0.070, 0.000, 0.129)                                      # N  (r=0.147)
    p[1]  = nerf_place(p[6], p[5], p[4], 0.147, th_tet, deg2rad(60.0))                # CM1
    p[2]  = nerf_place(p[6], p[5], p[4], 0.147, th_tet, deg2rad(180.0))               # CM2
    p[3]  = nerf_place(p[6], p[5], p[4], 0.147, th_tet, deg2rad(-60.0))               # CM3

    # Compact glycerol descending -z, splitting symmetrically into sn-1 (-x) and sn-2 (+x)
    p[12] = p[11] + SVector(-0.078,  0.000, -0.120)                                   # G3  (r=0.143)
    p[13] = p[12] + SVector( 0.000,  0.000, -0.153)                                   # G2  (r=0.153)
    p[17] = p[13] + SVector(-0.125, -0.025, -0.085)                                   # G1  (r=0.153)
    p[18] = p[17] + SVector(-0.075, -0.015, -0.121)                                   # OE1 (r=0.143)
    p[19] = p[18] + SVector(-0.020,  0.000, -0.134)                                   # CE1 (r=0.136)
    p[20] = p[19] + SVector(-0.010,  0.112,  0.050)                                   # OC1 (r=0.123)

    p[14] = p[13] + SVector( 0.120,  0.025, -0.074)                                   # OE2 (r=0.143)
    p[15] = p[14] + SVector( 0.065,  0.010, -0.119)                                   # CE2 (r=0.136)
    p[16] = p[15] + SVector( 0.010, -0.112,  0.050)                                   # OC2 (r=0.123)

    # Twin C14 chains extending down -z with slight compact zigzag (~20 deg melt shortening -> z_min ~ -2.05 nm)
    dz_cc = 0.153 * sin(deg2rad(50.0))  # 0.1172 nm (compact near-fluid initial thickness, relaxes gently!)
    dy_cc = 0.153 * cos(deg2rad(50.0))  # 0.0983 nm
    p[21] = p[19] + SVector(0.000, -0.068, -0.137)                                    # sn-1 C2 (r=0.153)
    p[34] = p[15] + SVector(0.000,  0.068, -0.137)                                    # sn-2 C2 (r=0.153)
    for k in 2:DMPC_TAIL_BEADS
        dy = iseven(k) ? dy_cc : -dy_cc
        p[20 + k] = p[20 + k - 1] + SVector(0.0,  dy, -dz_cc)
        p[33 + k] = p[33 + k - 1] + SVector(0.0, -dy, -dz_cc)
    end

    # Center laterally on exact bounding midpoint (guarantees r_lat <= 0.23 nm for any random yaw!)
    cx_mid = 0.5 * (minimum(v[1] for v in p) + maximum(v[1] for v in p))
    cy_mid = 0.5 * (minimum(v[2] for v in p) + maximum(v[2] for v in p))
    p = [SVector(v[1] - cx_mid, v[2] - cy_mid, v[3]) for v in p]

    tids = Int32[
        3, 3, 3, 4, 5, 5,           # 1..6: CM1..CM3, N, CA, CB
        6, 7, 8, 8, 6,              # 7..11: OS1, P, OM1, OM2, OS2
        5, 5,                       # 12..13: G3, G2
        6, 9, 10,                   # 14..16: OE2, CE2, OC2
        5, 6, 9, 10,                # 17..20: G1, OE1, CE1, OC1
    ]
    append!(tids, fill(Int32(11), DMPC_TAIL_BEADS - 1)); push!(tids, Int32(12))       # 21..33: sn-1
    append!(tids, fill(Int32(11), DMPC_TAIL_BEADS - 1)); push!(tids, Int32(12))       # 34..46: sn-2

    # Scaled zwitterionic PC + glycerol-ester charges (net = 0.000000 e exact;
    # 0.70x Chiu/Berger headgroup dipoles balanced with OPLS 1-4 = 0.5 and SPC/E hydration)
    qs = Float64[
        0.28, 0.28, 0.28, -0.35, 0.21, 0.28,
       -0.56, 1.19, -0.56, -0.56, -0.49,
        0.28, 0.21,
       -0.49, 0.49, -0.49,
        0.35, -0.49, 0.56, -0.42,
    ]
    append!(qs, zeros(Float64, 2 * DMPC_TAIL_BEADS))
    @assert abs(sum(qs)) < 1e-12 "Single DMPC charge must be strictly 0; got $(sum(qs))"

    ms = [BILAYER_MASS[BILAYER_TYPES[t]] for t in tids]
    ms[13] = 13.019  # G2 is a CH united atom

    bonds = Tuple{Int,Int,Symbol}[
        (1, 4, :b_cn), (2, 4, :b_cn), (3, 4, :b_cn), (4, 5, :b_cn),
        (5, 6, :b_cc), (6, 7, :b_co), (7, 8, :b_pos),
        (8, 9, :b_pom), (8, 10, :b_pom), (8, 11, :b_pos),
        (11, 12, :b_co), (12, 13, :b_cc),
        (13, 14, :b_co), (14, 15, :b_ceo), (15, 16, :b_cdo), (15, 34, :b_cc),
        (13, 17, :b_cc), (17, 18, :b_co), (18, 19, :b_ceo), (19, 20, :b_cdo), (19, 21, :b_cc),
    ]
    for k in 21:(19 + DMPC_TAIL_BEADS); push!(bonds, (k, k + 1, :b_cc)); end
    for k in 34:(32 + DMPC_TAIL_BEADS); push!(bonds, (k, k + 1, :b_cc)); end

    # Planar ester carbonyl impropers around CE2(15) and CE1(19)
    impropers = Tuple{Int,Int,Int,Int,Symbol}[
        (15, 14, 34, 16, :imp_ester),
        (19, 18, 21, 20, :imp_ester),
    ]
    return (; pos=p, tids, qs, ms, bonds, impropers)
end

function _dmpc_angle_type(t1::Int32, tv::Int32, t3::Int32)
    s1, sv, s3 = BILAYER_TYPES[t1], BILAYER_TYPES[tv], BILAYER_TYPES[t3]
    a, c = s1 <= s3 ? (s1, s3) : (s3, s1)
    if sv === :LP
        return (a === :LOM && c === :LOM) ? :a_ompom : :a_tet
    elseif sv === :LOS
        return (a === :LC2 && c === :LP) ? :a_poc : :a_coce
    elseif sv === :LC
        (a === :LO && c === :LOS) && return :a_oco
        (a === :LO && (c === :LP2 || c === :LC2)) && return :a_occ
        return :a_coce
    elseif sv === :LP2
        return :a_ccc
    else
        return :a_tet
    end
end

"""Build hydrated Berger/TraPPE UA-DMPC bilayer (`n_side × n_side` per leaflet) in explicit rigid SPC/E water."""
function build_bilayer_system(n_side::Int, waters_per_lipid::Int;
                              a_init::Float64=0.680, Lz_init::Float64=6.40, seed::Int=1401)
    rng = MersenneTwister(seed)
    n_leaflet = n_side * n_side
    n_lipids = 2 * n_leaflet
    Lxy = sqrt(n_leaflet * a_init)
    cell = Lxy / n_side
    n_waters_target = waters_per_lipid * n_lipids

    lip = make_single_dmpc_local()
    z_min_loc = minimum(v[3] for v in lip.pos)
    z_max_loc = maximum(v[3] for v in lip.pos)
    # Place P plane at z_po_init so tail tips sit at z = ±0.16 nm (0.32 nm midplane clearance)
    # and water slab starts 0.18 nm above choline top at liquid density (~32 waters/nm^3).
    z_po_init = -z_min_loc + 0.16
    z_w_min   = z_po_init + z_max_loc + 0.18
    nw_x = max(10, floor(Int, Lxy / 0.312))
    nw_y = nw_x
    nw_z = max(4, ceil(Int, n_waters_target / (nw_x * nw_y)))
    w_span = max(Lz_init - 2.0 * z_w_min, nw_z * 0.312)
    Lz = 2.0 * z_w_min + w_span

    # Build adjacency to auto-derive all unique angles (1-3), dihedrals (1-4), and exclusions
    adj = [Int[] for _ in 1:LIPID_NATOMS]
    for (a, b, _) in lip.bonds
        push!(adj[a], b); push!(adj[b], a)
    end

    local_angles = Tuple{Int,Int,Int,Symbol}[]
    for j in 1:LIPID_NATOMS
        nbrs = sort(adj[j])
        for a in 1:(length(nbrs) - 1), b in (a + 1):length(nbrs)
            i, k = nbrs[a], nbrs[b]
            push!(local_angles, (i, j, k, _dmpc_angle_type(lip.tids[i], lip.tids[j], lip.tids[k])))
        end
    end

    local_dihedrals = Tuple{Int,Int,Int,Int,Symbol}[]
    seen_dih = Set{NTuple{4,Int}}()
    for (j, k, _) in lip.bonds
        for i in adj[j]
            i == k && continue
            for l in adj[k]
                (l == j || l == i) && continue
                key = (i, j, k, l) < (l, k, j, i) ? (i, j, k, l) : (l, k, j, i)
                key in seen_dih && continue
                push!(seen_dih, key)
                # Classify torsion: TraPPE-UA alkane tail, trans-planar ester O-C(=O)-C, or headgroup 3-fold
                is_alkane = all(idx -> (idx >= 21 || idx == 15 || idx == 19), key)
                is_ester_plan = ((key[2] == 14 && key[3] == 15) || (key[2] == 15 && key[3] == 14) ||
                                 (key[2] == 18 && key[3] == 19) || (key[2] == 19 && key[3] == 18))
                dtype = is_alkane ? :d_alkane : (is_ester_plan ? :d_ester : :d_head)
                push!(local_dihedrals, (key[1], key[2], key[3], key[4], dtype))
            end
        end
    end

    # Exact graph distances within a lipid: 1-2 & 1-3 excluded; head/ester 1-4 = 0.5; TraPPE alkane 1-4 = 0.0
    local_exc4 = Tuple{Int,Int,Float64,Float64}[]
    for i in 1:LIPID_NATOMS
        dist = fill(99, LIPID_NATOMS)
        dist[i] = 0
        q_bfs = Int[i]
        head = 1
        while head <= length(q_bfs)
            u = q_bfs[head]; head += 1
            dist[u] >= 3 && continue
            for v in adj[u]
                if dist[v] > dist[u] + 1
                    dist[v] = dist[u] + 1
                    push!(q_bfs, v)
                end
            end
        end
        for j in (i + 1):LIPID_NATOMS
            if dist[j] == 1 || dist[j] == 2
                push!(local_exc4, (i, j, 0.0, 0.0))
            elseif dist[j] == 3
                both_tail = (i >= 21 && j >= 21)
                sc = both_tail ? 0.0 : 0.5
                push!(local_exc4, (i, j, sc, sc))
            end
        end
    end

    pos = SVector{3,Float64}[]
    typeids = Int32[]
    masses = Float64[]
    charges = Float64[]
    bonds = Tuple{Int32,Int32}[]
    bond_types = Symbol[]
    angles = NTuple{3,Int32}[]
    angle_types = Symbol[]
    dihedrals = NTuple{4,Int32}[]
    dihedral_types = Symbol[]
    impropers = NTuple{4,Int32}[]
    improper_types = Symbol[]
    exc4 = Tuple{Int32,Int32,Float64,Float64}[]

    upper_po_ids = Int[]
    lower_po_ids = Int[]
    tail_atom_ids = Int[]
    lipid_offsets = Int[]
    lipid_leaflets = Int[]

    for leaflet in (1, -1)
        shift_xy = leaflet == 1 ? 0.0 : 0.5 * cell
        for ix in 0:(n_side - 1), iy in 0:(n_side - 1)
            base = length(pos)
            push!(lipid_offsets, base)
            push!(lipid_leaflets, leaflet)
            cx = -0.5 * Lxy + (ix + 0.5) * cell + shift_xy + 0.015 * cell * (rand(rng) - 0.5)
            cy = -0.5 * Lxy + (iy + 0.5) * cell + shift_xy + 0.015 * cell * (rand(rng) - 0.5)
            phi_rot = 2.0 * pi * rand(rng)
            cr = cos(phi_rot); sr = sin(phi_rot)
            for k in 1:LIPID_NATOMS
                pl = lip.pos[k]
                xr = cr * pl[1] - sr * pl[2]
                yr = sr * pl[1] + cr * pl[2]
                zr = leaflet == 1 ? (z_po_init + pl[3]) : (-z_po_init - pl[3])
                push!(pos, SVector(mic(cx + xr, Lxy), mic(cy + yr, Lxy), mic(zr, Lz)))
                push!(typeids, lip.tids[k])
                push!(masses, lip.ms[k])
                push!(charges, lip.qs[k])
            end
            if leaflet == 1
                push!(upper_po_ids, base + 8)   # P atom
            else
                push!(lower_po_ids, base + 8)
            end
            for k in 21:LIPID_NATOMS
                push!(tail_atom_ids, base + k)
            end
            for (a, b, bt) in lip.bonds
                push!(bonds, (Int32(base + a), Int32(base + b)))
                push!(bond_types, bt)
            end
            for (a, b, c, at) in local_angles
                push!(angles, (Int32(base + a), Int32(base + b), Int32(base + c)))
                push!(angle_types, at)
            end
            for (a, b, c, d, dt) in local_dihedrals
                push!(dihedrals, (Int32(base + a), Int32(base + b), Int32(base + c), Int32(base + d)))
                push!(dihedral_types, dt)
            end
            for (a, b, c, d, it) in lip.impropers
                push!(impropers, (Int32(base + a), Int32(base + b), Int32(base + c), Int32(base + d)))
                push!(improper_types, it)
            end
            for (a, b, qc, ql) in local_exc4
                push!(exc4, (Int32(base + a), Int32(base + b), qc, ql))
            end
        end
    end

    n_lipid_atoms = length(pos)

    # Place SPC/E water slab cleanly at liquid density outside choline headgroups (|z| >= z_w_min)
    candidates = SVector{3,Float64}[]
    dxw = Lxy / nw_x; dyw = Lxy / nw_y; dzw = w_span / nw_z
    for ix in 0:(nw_x - 1), iy in 0:(nw_y - 1), iz in 0:(nw_z - 1)
        wx = -0.5 * Lxy + (ix + 0.5) * dxw
        wy = -0.5 * Lxy + (iy + 0.5) * dyw
        wz_raw = z_w_min + (iz + 0.5) * dzw
        wz = wz_raw <= 0.5 * Lz ? wz_raw : wz_raw - Lz
        ok = true
        for s in 1:n_lipid_atoms
            dx = mic(wx - pos[s][1], Lxy)
            dy = mic(wy - pos[s][2], Lxy)
            dz = mic(wz - pos[s][3], Lz)
            if dx * dx + dy * dy + dz * dz < 0.29^2
                ok = false; break
            end
        end
        ok && push!(candidates, SVector(wx, wy, wz))
    end
    length(candidates) >= n_waters_target ||
        error("Only $(length(candidates)) free water sites for $(n_waters_target) target waters!")
    perm = randperm(rng, length(candidates))
    chosen = candidates[perm[1:n_waters_target]]

    th_w = 2.0 * asin(SPCE_HH / (2.0 * SPCE_OH))
    waters = Vector{NTuple{3,Int32}}(undef, n_waters_target)
    for (wi, op) in enumerate(chosen)
        u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector(randn(rng), randn(rng), randn(rng))))
        h1 = op + SPCE_OH * u
        h2 = op + SPCE_OH * (cos(th_w) * u + sin(th_w) * p)
        io = Int32(length(pos) + 1)
        push!(pos, SVector(mic(op[1], Lxy), mic(op[2], Lxy), mic(op[3], Lz)),
                   SVector(mic(h1[1], Lxy), mic(h1[2], Lxy), mic(h1[3], Lz)),
                   SVector(mic(h2[1], Lxy), mic(h2[2], Lxy), mic(h2[3], Lz)))
        append!(typeids, (Int32(1), Int32(2), Int32(2)))
        append!(masses, (MASS_O, MASS_H, MASS_H))
        append!(charges, (SPCE_QO, SPCE_QH, SPCE_QH))
        waters[wi] = (io, io + Int32(1), io + Int32(2))
        push!(exc4, (io, io + Int32(1), 0.0, 0.0),
                    (io, io + Int32(2), 0.0, 0.0),
                    (io + Int32(1), io + Int32(2), 0.0, 0.0))
    end

    @assert abs(sum(charges)) < 1e-10 "Bilayer system must be strictly neutral; got $(sum(charges))"

    topo = Topology(
        bonds=bonds, bond_types=bond_types,
        angles=angles, angle_types=angle_types,
        dihedrals=dihedrals, dihedral_types=dihedral_types,
        impropers=impropers, improper_types=improper_types,
    )
    box = (Lxy, Lxy, Lz)
    return (; pos, box, typeids, masses, charges, topo, exc4, waters,
              n_leaflet, n_lipids, n_lipid_atoms, n_waters=n_waters_target,
              upper_po_ids, lower_po_ids, tail_atom_ids, lipid_offsets, lipid_leaflets)
end

function make_bilayer_bonded_forces()
    # TraPPE-UA alkane dihedral (Martin & Siepmann 1998):
    # U(φ) = 2.9519(1+cosφ) + 0.5670(1+cos2φ) + 6.5794(1+cos3φ) [exact up to const]
    f = Force[]
    for (bt, (k, r0)) in DMPC_BOND_PARAMS
        push!(f, HarmonicBondForce(k=k, r0=r0, type=bt))
    end
    for (at, (k, th0)) in DMPC_ANGLE_PARAMS
        push!(f, HarmonicAngleForce(k=k, theta0=th0, type=at))
    end
    push!(f, PeriodicDihedralForce(k=[2.9519, 0.5670, 6.5794], n=[1, 2, 3], phase=[0.0, 0.0, 0.0], type=:d_alkane))
    push!(f, PeriodicDihedralForce(k=10.50, n=2, phase=pi, type=:d_ester))
    push!(f, PeriodicDihedralForce(k=2.00, n=3, phase=0.0, type=:d_head))
    push!(f, HarmonicImproperForce(k=167.36, chi0=0.0, type=:imp_ester))
    return f
end

function make_bilayer_forces(rc::Float64, skin::Float64, exc4::Vector{Tuple{Int32,Int32,Float64,Float64}};
                             use_ljpme::Bool, esp_tol::Float64, disp_tol::Float64=esp_tol,
                             esp_override=nothing, disp_override=nothing,
                             include_water_springs::Bool=false)
    sig_use = copy(BILAYER_SIGMA)
    eps_use = copy(BILAYER_EPS)
    if include_water_springs
        # During unconstrained FIRE minimization only, give zero-LJ water H a tiny 0.08 nm core
        # so flexible O-H springs cannot collapse onto anionic phosphate/ester oxygens.
        sig_use[2] = 0.080
        eps_use[2] = 0.200
    end
    pt = PairTable(
        sigma=sig_use,
        epsilon=eps_use,
        cutoff=fill(rc, length(BILAYER_TYPES)),
        type_names=BILAYER_TYPES,
    )
    # Use vdw_modifier=:none with DispersionESP (the C² prolate split already vanishes smoothly
    # at r_c with zero shift, avoiding any spurious +c6/r_c^6 shift in MC trial energies), and
    # vdw_modifier=:potential_shift for truncated LJ (exact GROMACS Potential-shift-Verlet).
    vdw_mod = use_ljpme ? :none : :potential_shift
    forces = Force[
        LennardJones(
            pair_table=pt,
            pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=vdw_mod,
        ),
        esp_override === nothing ?
            ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=esp_tol,
                continuity=:c2, exclusions=:none, scaled_pairs=exc4) :
            esp_override,
    ]
    if use_ljpme
        push!(forces, disp_override === nothing ?
            DispersionESP(real_cutoff=rc, tolerance=disp_tol) : disp_override)
    end
    append!(forces, make_bilayer_bonded_forces())
    if include_water_springs
        push!(forces, HarmonicBondForce(k=450_000.0, r0=SPCE_OH, type=:w_oh))
        push!(forces, HarmonicBondForce(k=450_000.0, r0=SPCE_HH, type=:w_hh))
    end
    return forces
end

"""Compute bilayer frame diagnostics: D_HH (P-to-P, nm), virtual-CH tail -S_CD(C2..C13), max lipid bond err."""
function measure_bilayer_frame(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                               box::NTuple{3,Float64}, built)
    Lx, Ly, Lz = box
    zcom = circular_z_com(rz, built.tail_atom_ids, Lz)

    # Headgroup-to-headgroup thickness D_HH between upper (z>0) and lower (z<0) phosphate P planes
    z_up = 0.0; n_up = 0; z_lo = 0.0; n_lo = 0
    @inbounds for id in built.upper_po_ids
        zc = mic(rz[id] - zcom, Lz)
        if zc >= 0.0; z_up += zc; n_up += 1; else; z_lo += zc; n_lo += 1; end
    end
    @inbounds for id in built.lower_po_ids
        zc = mic(rz[id] - zcom, Lz)
        if zc >= 0.0; z_up += zc; n_up += 1; else; z_lo += zc; n_lo += 1; end
    end
    D_HH = (n_up > 0 && n_lo > 0) ? (z_up / n_up - z_lo / n_lo) : 0.0

    # Virtual tetrahedral C-H deuterium order parameter -S_CD(k) for acyl CH2 carbons C2..C13 (12 carbons)
    # Egberts & Berendsen (1988): for CH2 carbon k with bonded neighbors (k-1, k+1),
    # construct the two exact tetrahedral C-H unit vectors and average 0.5*(1 - 3*u_z^2).
    cos_ht = cos(deg2rad(54.735610317))
    sin_ht = sin(deg2rad(54.735610317))
    n_scd = DMPC_TAIL_BEADS - 1   # 12 CH2 carbons: C2..C13
    scd = zeros(Float64, n_scd)
    cnt = zeros(Int, n_scd)
    @inbounds for base in built.lipid_offsets
        for (c1_idx, t_start) in ((19, 21), (15, 34))  # sn-1: CE1(19)->21..33; sn-2: CE2(15)->34..46
            for k in 1:n_scd
                im = (k == 1) ? (base + c1_idx) : (base + t_start + k - 2)
                ic = base + t_start + k - 1
                ip = base + t_start + k
                vm = SVector(mic(rx[im] - rx[ic], Lx), mic(ry[im] - ry[ic], Ly), mic(rz[im] - rz[ic], Lz))
                vp = SVector(mic(rx[ip] - rx[ic], Lx), mic(ry[ip] - ry[ic], Ly), mic(rz[ip] - rz[ic], Lz))
                nm = norm(vm); np = norm(vp)
                (nm > 1e-8 && np > 1e-8) || continue
                um = vm / nm; up = vp / np
                b_raw = -(um + up)
                n_raw = cross(um, up)
                nb = norm(b_raw); nn = norm(n_raw)
                (nb > 1e-8 && nn > 1e-8) || continue
                bz = b_raw[3] / nb
                nz = n_raw[3] / nn
                uz1 = cos_ht * bz + sin_ht * nz
                uz2 = cos_ht * bz - sin_ht * nz
                scd[k] += 0.5 * (0.5 * (1.0 - 3.0 * uz1 * uz1) + 0.5 * (1.0 - 3.0 * uz2 * uz2))
                cnt[k] += 1
            end
        end
    end
    for idx in 1:n_scd
        scd[idx] = cnt[idx] > 0 ? scd[idx] / cnt[idx] : 0.0
    end

    # Max intramolecular lipid bond length deviation (checks scale=:molecules zero bond strain)
    max_lbond_err = 0.0
    @inbounds for (idx, (a, b)) in enumerate(built.topo.bonds)
        r0 = DMPC_BOND_PARAMS[built.topo.bond_types[idx]][2]
        dx = mic(rx[b] - rx[a], Lx)
        dy = mic(ry[b] - ry[a], Ly)
        dz = mic(rz[b] - rz[a], Lz)
        max_lbond_err = max(max_lbond_err, abs(sqrt(dx^2 + dy^2 + dz^2) - r0))
    end
    return (; zcom, D_HH, scd, max_lbond_err)
end

function accumulate_bilayer_profiles!(prof_w::Vector{Float64}, prof_po::Vector{Float64},
                                      prof_nc::Vector{Float64}, prof_tail::Vector{Float64},
                                      rz::Vector{Float64}, typeids::Vector{Int32},
                                      zcom::Float64, box::NTuple{3,Float64}, z_max_bin::Float64)
    Lx, Ly, Lz = box
    nbins = length(prof_w)
    dz = (2.0 * z_max_bin) / nbins
    inv_vol = 1.0 / (Lx * Ly * dz)
    @inbounds for i in eachindex(rz)
        zc = mic(rz[i] - zcom, Lz)
        abs(zc) < z_max_bin || continue
        b = clamp(floor(Int, (zc + z_max_bin) / dz) + 1, 1, nbins)
        tid = typeids[i]
        if tid == Int32(1)          # OW
            prof_w[b] += inv_vol
        elseif tid == Int32(7)      # LP (phosphate P)
            prof_po[b] += inv_vol
        elseif tid == Int32(4)      # LNL (choline N)
            prof_nc[b] += inv_vol
        elseif tid == Int32(11) || tid == Int32(12)  # LP2, LP3 (myristoyl tails)
            prof_tail[b] += inv_vol
        end
    end
    return nothing
end

function run_part_a!(outdir::String, fast::Bool)
    println("\n========================================================================")
    println("Part A: Hydrated Berger/TraPPE UA-DMPC Bilayer under :semiisotropic MC NPT + LJPME")
    println("========================================================================")

    T_K = 323.0   # Exact Wennberg et al. (2013) fluid L_alpha bilayer benchmark temperature (50 °C)
    kT = KB_GROMACS * T_K
    dt = 0.002   # 2 fs
    nblocks = 8

    if fast
        n_side = 6                  # 36 lipids/leaflet = 72 total
        w_per_lip = 20              # 1,440 SPC/E waters -> 7,632 total atoms
        Lz_init = 6.60
        skin = 0.10
        fire_iters = 400
        shared_nvt = 500            # 1.0 ps gentle velocity relaxation
        shared_npt = 2_500          # 5.0 ps
        branch_eq  = 800            # 1.6 ps
        prod_steps = 1_200          # 2.4 ps (600 + 600 for checkpoint case)
        sample_every = 50           # 24 samples
        esp_tol = 1e-3
        tune_target = 1e-2
        tune_ref = 1e-3
    else
        n_side = 8                  # 64 lipids/leaflet = 128 total
        w_per_lip = 26              # 3,328 SPC/E waters (~2.5 nm bulk water slab, full hydration -> 15,872 atoms)
        Lz_init = 6.90
        skin = 0.12
        fire_iters = 600
        shared_nvt = 1_500          # 3.0 ps brief velocity thermalization (no vacuum cavitation!)
        shared_npt = 300_000        # 600 ps shared :semiisotropic MC NPT equilibration
        branch_eq  = 500_000        # 1.00 ns per-Hamiltonian :semiisotropic equilibration (1.60 ns total eq)
        prod_steps = 800_000        # 1.60 ns production per case (400k + 400k across GSD restart)
        sample_every = 1_000        # every 2.0 ps -> 800 samples (8 blocks x 100)
        esp_tol = 5e-4
        tune_target = 1e-4
        tune_ref = 1e-6
    end

    built = build_bilayer_system(n_side, w_per_lip; a_init=0.680, Lz_init=Lz_init, seed=1401)
    @printf("  Built UA-DMPC bilayer: %d lipids (%d/leaflet) + %d SPC/E waters = %d atoms | box = %.2f×%.2f×%.2f nm\n",
            built.n_lipids, built.n_leaflet, built.n_waters, length(built.pos),
            built.box[1], built.box[2], built.box[3])

    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    rw_constr = RigidWaterConstraint(built.waters; oh=SPCE_OH, hh=SPCE_HH, settle_mode=:df64)

    # Step A1: Unconstrained FIRE minimization (with temporary harmonic water O-H / H-H springs)
    println("  [A1] Running FIRE minimization on hydrated bilayer...")
    min_bonds = copy(built.topo.bonds)
    min_btypes = copy(built.topo.bond_types)
    for (io, ih1, ih2) in built.waters
        push!(min_bonds, (io, ih1), (io, ih2), (ih1, ih2))
        push!(min_btypes, :w_oh, :w_oh, :w_hh)
    end
    min_topo = Topology(
        bonds=min_bonds, bond_types=min_btypes,
        angles=built.topo.angles, angle_types=built.topo.angle_types,
        dihedrals=built.topo.dihedrals, dihedral_types=built.topo.dihedral_types,
        impropers=built.topo.impropers, improper_types=built.topo.improper_types,
    )
    sys_min = ParticleSystem(
        built.pos; box=PeriodicBox(built.box), types=BILAYER_TYPES,
        typeids=built.typeids, masses=built.masses, charges=built.charges, topology=min_topo,
    )
    sim_min = Simulation(
        sys_min; groups=Groups(allp), precision=:f32, seed=1402,
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(),
            forces=make_bilayer_forces(0.90, skin, built.exc4; use_ljpme=false, esp_tol=esp_tol, include_water_springs=true),
            methods=[Langevin(allp; friction_rate=1.0, kT=kT)],
        ),
    )
    min_res = minimize!(sim_min; method=FIRE(dt_initial=0.001, dt_max=0.005),
                        force_tolerance=200.0, max_displacement=0.01, max_iterations=fire_iters)
    snap_min = extract_state_snapshot(state(sim_min))
    min_pos = snap_min.pos
    snap_water_geometry!(min_pos, built.waters, SPCE_OH, SPCE_HH, built.box)
    @printf("       FIRE minimization done (%s, %d iters, E_final = %.1f kJ/mol)\n",
            string(min_res.reason), min_res.iterations, min_res.final_energy)
    sim_min = nothing; GC.gc(); CUDA.reclaim()

    # Step A2: Shared NVT + :semiisotropic MC NPT equilibration under LJPME (rc = 0.90 nm)
    println("  [A2] Equilibrating shared UA-DMPC bilayer (NVT + :semiisotropic MC NPT, LJPME 0.90 nm)...")
    rng_v = MersenneTwister(1403)
    vel0 = draw_maxwell_velocities(built.masses, kT, rng_v)
    sys_eq = ParticleSystem(
        min_pos; velocities=vel0, box=PeriodicBox(built.box), types=BILAYER_TYPES,
        typeids=built.typeids, masses=built.masses, charges=built.charges, topology=built.topo,
    )
    forces_eq = make_bilayer_forces(0.90, skin, built.exc4; use_ljpme=true, esp_tol=esp_tol)
    # Uniform Langevin collision rate ξ = γ_i / m_i (in ps^-1): couples every atom
    # (water O/H and united-atom lipid beads alike) with identical velocity relaxation time
    # τ = 1/ξ while commuting cleanly with rigid-water RATTLE velocity projections.
    xi_bilayer_eq   = 2.0
    xi_bilayer_prod = 1.0

    sim_eq = Simulation(
        sys_eq; groups=Groups(allp), observables=[thermo], precision=:f32, seed=1404,
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(), forces=forces_eq,
            methods=[Langevin(allp; friction_rate=xi_bilayer_eq, kT=kT)],
            constraints=[rw_constr],
        ),
    )
    prepare!(sim_eq)
    SC.step_many!(state(sim_eq), sim_eq.lowlevel_integrator, state(sim_eq).dt, shared_nvt; compute_energy=false)

    sim_eq.integrator = Integrator(
        dt=dt, scheme=BAOABFast(), forces=forces_eq,
        methods=[Langevin(allp; friction_rate=xi_bilayer_eq, kT=kT)],
        constraints=[rw_constr],
        barostat=MonteCarloBarostat(
            pressure=P_1BAR_GM, kT=kT, interval=25, log_volume_step=0.008,
            mode=:semiisotropic, scale=:molecules, tune=true, seed=UInt64(1405),
        ),
    )
    prepare!(sim_eq)
    @assert sim_eq.metadata[:barostat_context].device_attached "Expected GPU-resident :semiisotropic MC barostat"
    SC.step_many!(state(sim_eq), sim_eq.lowlevel_integrator, state(sim_eq).dt, shared_npt; compute_energy=false)
    eq_snap = extract_state_snapshot(state(sim_eq))
    eq_bdiag = barostat_diagnostics(sim_eq)
    eq_AL = eq_snap.box[1] * eq_snap.box[2] / built.n_leaflet
    @printf("       Shared bilayer ready: box = %.3f×%.3f×%.3f nm (A_L = %.4f nm²), MC acc = %.1f%%\n",
            eq_snap.box[1], eq_snap.box[2], eq_snap.box[3], eq_AL, 100.0 * eq_bdiag.acceptance)
    sim_eq = nothing; GC.gc(); CUDA.reclaim()

    # Step A3: Empirical `tune_dispersion` audit on equilibrated bilayer LJ state
    println("  [A3] Auditing `tune_dispersion` on equilibrated bilayer...")
    tune_rows = Vector{Vector{String}}()
    tune_rcs = fast ? (0.90,) : (0.90, 1.10)
    tuned_tol_map = Dict{Float64,Float64}()
    for rc_t in tune_rcs
        pt_t = PairTable(
            sigma=BILAYER_SIGMA, epsilon=BILAYER_EPS,
            cutoff=fill(rc_t, length(BILAYER_TYPES)), type_names=BILAYER_TYPES,
        )
        sys_t = ParticleSystem(
            eq_snap.pos; velocities=eq_snap.vel, box=PeriodicBox(eq_snap.box),
            types=BILAYER_TYPES, typeids=built.typeids, masses=built.masses,
        )
        sim_t = Simulation(
            sys_t; groups=Groups(allp), precision=:f32, seed=1410,
            integrator=Integrator(
                dt=dt, scheme=BAOABFast(),
                forces=[LennardJones(pair_table=pt_t, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                     vdw_modifier=:none)],
                methods=[Langevin(allp; friction_rate=1.0, kT=kT)],
            ),
        )
        prepare!(sim_t)
        tuned = tune_dispersion(state(sim_t), DispersionESP(real_cutoff=rc_t);
                                target=tune_target, reference_tolerance=tune_ref)
        tuned_tol_map[rc_t] = tuned.force.tolerance
        @printf("       tune_dispersion(bilayer, rc=%.2f nm): tol=%.1e, mesh=%s, rel_force_err=%.3e\n",
                rc_t, tuned.force.tolerance, string(tuned.mesh), tuned.relative_force_error)
        push!(tune_rows, [
            "UA_DMPC_bilayer", @sprintf("%.2f", rc_t), @sprintf("%.1e", tune_target),
            @sprintf("%.6g", tuned.force.tolerance),
            string(tuned.mesh[1]), string(tuned.mesh[2]), string(tuned.mesh[3]),
            @sprintf("%.6e", tuned.relative_force_error),
        ])
        sim_t = nothing; GC.gc(); CUDA.reclaim()
    end
    write_csv(
        joinpath(outdir, "bilayer_dispersion_tuning.csv"),
        ["system", "rc_nm", "target_err", "selected_tol", "mesh_x", "mesh_y", "mesh_z", "rel_force_err"],
        tune_rows,
    )

    # Step A4: Execute 4-case bilayer comparison (Truncated 0.90/1.20 vs Dual-mesh LJPME 0.90/1.10)
    #          with full GSD + dispersion_from_gsd + electrostatics_from_gsd restart on `ljpme_rc09`!
    cases = [
        (id="bilayer_trunc_rc09", label="Truncated LJ (rc=0.90 nm) + C²-ESP",        method="truncated", rc=0.90, use_ljpme=false, do_ckpt=false),
        (id="bilayer_trunc_rc12", label="Truncated LJ (rc=1.20 nm) + C²-ESP",        method="truncated", rc=1.20, use_ljpme=false, do_ckpt=false),
        (id="bilayer_ljpme_rc09", label="Dual-Mesh C²-ESP + DispersionESP (0.90 nm)", method="ljpme",    rc=0.90, use_ljpme=true,  do_ckpt=true),
        (id="bilayer_ljpme_rc11", label="Dual-Mesh C²-ESP + DispersionESP (1.10 nm)", method="ljpme",    rc=1.10, use_ljpme=true,  do_ckpt=false),
    ]

    manifest_rows = Vector{Vector{String}}()
    scd_rows = Vector{Vector{String}}()
    ckpt_audit_rows = Vector{Vector{String}}()
    warm_a_s = 0.0

    z_max_bin = 3.50
    nbins_prof = 140
    dz_prof = (2.0 * z_max_bin) / nbins_prof
    z_centers = [-z_max_bin + (b - 0.5) * dz_prof for b in 1:nbins_prof]

    for (ci, c) in enumerate(cases)
        @printf("\n  [A4-%d] Running %-20s (%s)...\n", ci, c.id, c.label)
        sys = ParticleSystem(
            eq_snap.pos; velocities=eq_snap.vel, box=PeriodicBox(eq_snap.box),
            types=BILAYER_TYPES, typeids=built.typeids, masses=built.masses,
            charges=built.charges, topology=built.topo,
        )
        disp_tol_use = c.use_ljpme ? min(esp_tol, get(tuned_tol_map, c.rc, esp_tol)) : esp_tol
        forces = make_bilayer_forces(c.rc, skin, built.exc4;
                                     use_ljpme=c.use_ljpme, esp_tol=esp_tol, disp_tol=disp_tol_use)
        baro_eq = MonteCarloBarostat(
            pressure=P_1BAR_GM, kT=kT, interval=25, log_volume_step=0.008,
            mode=:semiisotropic, scale=:molecules, tune=true, seed=UInt64(1500 + 10 * ci),
        )
        sim = Simulation(
            sys; groups=Groups(allp), observables=[thermo], precision=:f32, seed=1500 + ci,
            integrator=Integrator(
                dt=dt, scheme=BAOABFast(), forces=forces,
                methods=[Langevin(allp; friction_rate=xi_bilayer_prod, kT=kT)],
                constraints=[rw_constr],
                barostat=baro_eq,
            ),
        )
        prepare!(sim)
        st = state(sim)
        SC.evaluate_forces_into_f!(st, true)
        dual_active = c.use_ljpme ? (st.engine.run.cluster.dual !== nothing) : false
        cfft_active = (st.electrostatics !== nothing && st.electrostatics.ws.compact_fft !== nothing)
        if c.use_ljpme && !dual_active
            error("Expected fused dual-mesh (q, √c6) pipeline for $(c.id), but dual === nothing!")
        end

        # Per-Hamiltonian :semiisotropic NPT equilibration (with adaptive MC step tuning)
        SC.step_many!(st, sim.lowlevel_integrator, st.dt, branch_eq; compute_energy=false)
        bdiag_eq = barostat_diagnostics(sim)
        tuned_frac = clamp(bdiag_eq.log_volume_step, 5e-4, 0.04)

        baro_seed_prod = UInt64(1600 + 10 * ci)
        baro_prod = MonteCarloBarostat(
            pressure=P_1BAR_GM, kT=kT, interval=25, log_volume_step=tuned_frac,
            mode=:semiisotropic, scale=:molecules, tune=false, seed=baro_seed_prod,
        )
        sim.integrator = Integrator(
            dt=dt, scheme=BAOABFast(), forces=forces,
            methods=[Langevin(allp; friction_rate=xi_bilayer_prod, kT=kT)],
            constraints=[rw_constr],
            barostat=baro_prod,
        )
        prepare!(sim)
        st = state(sim)
        spec = sim.lowlevel_integrator
        dtT = st.dt
        @assert sim.metadata[:barostat_context].device_attached

        n_samples = prod_steps ÷ sample_every
        half_samples = c.do_ckpt ? (n_samples ÷ 2) : n_samples

        series_rows = Vector{Vector{String}}()
        sizehint!(series_rows, n_samples)
        AL_vec = Vector{Float64}(undef, n_samples)
        DHH_vec = Vector{Float64}(undef, n_samples)
        T_vec = Vector{Float64}(undef, n_samples)
        Lx_vec = Vector{Float64}(undef, n_samples)
        Lz_vec = Vector{Float64}(undef, n_samples)
        n_scd = DMPC_TAIL_BEADS - 1
        scd_accum = zeros(Float64, n_scd, nblocks)
        scd_blk_n = zeros(Int, nblocks)

        prof_w = zeros(Float64, nbins_prof)
        prof_po = zeros(Float64, nbins_prof)
        prof_nc = zeros(Float64, nbins_prof)
        prof_tail = zeros(Float64, nbins_prof)
        prof_frames = 0

        max_doh = 0.0
        max_dhh = 0.0
        max_lbond = 0.0
        max_lxy_diff = 0.0
        nans = 0

        # Warmup 1 full sample stride + observables so CUDA graph capture & host JIT are excluded from throughput
        SC.step_many!(st, spec, dtT, max(sample_every - 1, 1); compute_energy=false)
        SC.step!(st, spec, dtT; compute_energy=true)
        let snap_w = extract_state_snapshot(st)
            WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            check_water_errors(snap_w.rx, snap_w.ry, snap_w.rz, built.waters, SPCE_OH, SPCE_HH, snap_w.box)
            measure_bilayer_frame(snap_w.rx, snap_w.ry, snap_w.rz, snap_w.box, built)
        end
        CUDA.synchronize()
        t_prod_start = time()
        t_ckpt_overhead = 0.0

        for s in 1:n_samples
            stage_id = (c.do_ckpt && s > half_samples) ? 2 : 1
            if sample_every > 1
                SC.step_many!(st, spec, dtT, sample_every - 1; compute_energy=false)
            end
            SC.step!(st, spec, dtT; compute_energy=true)

            snap = extract_state_snapshot(st)
            ts = WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            Lx, Ly, Lz = snap.box
            AL = (Lx * Ly) / built.n_leaflet
            T_cur = ts.temperature / KB_GROMACS
            U_cur = ts.potential_energy
            werr = check_water_errors(snap.rx, snap.ry, snap.rz, built.waters, SPCE_OH, SPCE_HH, snap.box)
            bf = measure_bilayer_frame(snap.rx, snap.ry, snap.rz, snap.box, built)

            max_doh = max(max_doh, werr.max_doh)
            max_dhh = max(max_dhh, werr.max_dhh)
            max_lbond = max(max_lbond, bf.max_lbond_err)
            max_lxy_diff = max(max_lxy_diff, abs(Lx - Ly))
            if !(isfinite(AL) && isfinite(T_cur) && isfinite(U_cur) && isfinite(bf.D_HH))
                nans += 1
            end

            AL_vec[s] = AL
            DHH_vec[s] = bf.D_HH
            T_vec[s] = T_cur
            Lx_vec[s] = Lx
            Lz_vec[s] = Lz

            bidx = clamp(div((s - 1) * nblocks, n_samples) + 1, 1, nblocks)
            @inbounds for k in 1:n_scd
                scd_accum[k, bidx] += bf.scd[k]
            end
            scd_blk_n[bidx] += 1

            accumulate_bilayer_profiles!(prof_w, prof_po, prof_nc, prof_tail,
                                         snap.rz, built.typeids, bf.zcom, snap.box, z_max_bin)
            prof_frames += 1

            step_cur = s * sample_every
            push!(series_rows, [
                string(stage_id), string(step_cur), @sprintf("%.3f", step_cur * dt),
                @sprintf("%.3f", T_cur), @sprintf("%.6f", Lx), @sprintf("%.6f", Ly), @sprintf("%.6f", Lz),
                @sprintf("%.6f", AL), @sprintf("%.6f", bf.D_HH), @sprintf("%.5f", mean(bf.scd)),
                @sprintf("%.4f", U_cur), @sprintf("%.3e", werr.max_doh), @sprintf("%.3e", bf.max_lbond_err),
            ])

            # Midpoint GSD Checkpoint Restart Audit on `bilayer_ljpme_rc09`!
            if c.do_ckpt && s == half_samples
                CUDA.synchronize()
                t_ck0 = time()
                ckpt_path = joinpath(outdir, "bilayer_ljpme_ckpt.gsd")
                rm(ckpt_path; force=true)

                # Attach GSDWriter & prepare BEFORE snapshotting Stage 1 live GPU state so mesh matches identically
                st.step = step_cur
                w_ckpt = GSDWriter(ckpt_path; every=1, write_start=true, mode=:replace)
                sim.writers = Writer[w_ckpt]
                prepare!(sim)
                st = state(sim)
                SC.evaluate_forces_into_f!(st, true)
                U_s1_live = Float64(SC.total_potential_energy(st))
                snap_s1 = extract_state_snapshot(st)
                baro_rec_s1 = barostat_state_record(sim)
                disp_spec_s1 = st.dispersion.spec
                disp_mesh_s1 = ES.solver_mesh(st.dispersion)
                elec_spec_s1 = st.electrostatics.spec
                elec_mesh_s1 = ES.solver_mesh(st.electrostatics)

                run!(sim, Stage(:bilayer_ckpt, steps=0; progress=false))
                sim.writers = Writer[]

                # Reload cleanly via ParticleSystem.from_gsd + electrostatics_from_gsd + dispersion_from_gsd
                sys_gsd = ParticleSystem.from_gsd(ckpt_path; frame=-1)
                esp_gsd = electrostatics_from_gsd(ckpt_path; frame=-1)
                disp_gsd = dispersion_from_gsd(ckpt_path; frame=-1)
                baro_rec_gsd = read_gsd_log(ckpt_path, "log/barostat/state"; frame=-1)

                @assert esp_gsd isa ESP "electrostatics_from_gsd must return ESP"
                @assert disp_gsd isa DispersionESP "dispersion_from_gsd must return DispersionESP"
                @assert baro_rec_gsd !== nothing "GSD checkpoint missing log/barostat/state"

                # Audit exact recovery of coordinates, velocities, box, masses, charges, and solver settings
                max_dr = maximum(i -> maximum(abs.(Float64.(sys_gsd.positions[i]) .- Float64.(snap_s1.pos[i]))), eachindex(snap_s1.pos))
                max_dv = maximum(i -> maximum(abs.(Float64.(sys_gsd.velocities[i]) .- Float64.(snap_s1.vel[i]))), eachindex(snap_s1.vel))
                max_dbox = maximum(abs.(Float64.(Tuple(sys_gsd.box)) .- collect(snap_s1.box)))
                max_dm = maximum(abs.(Float64.(sys_gsd.masses) .- Float64.(Float32.(built.masses))))
                max_dq = maximum(abs.(Float64.(sys_gsd.charges) .- Float64.(Float32.(built.charges))))
                max_dbaro = maximum(abs.(Float64.(baro_rec_gsd) .- Float64.(baro_rec_s1)))

                disp_match = (disp_gsd.real_cutoff == disp_spec_s1.real_cutoff) &&
                             (disp_gsd.mesh == disp_mesh_s1) &&
                             (disp_gsd.order == disp_spec_s1.window.order) &&
                             isapprox(disp_gsd.split_shape, disp_spec_s1.split.shape; rtol=1e-12) &&
                             isapprox(disp_gsd.window_shape, disp_spec_s1.window.shape; rtol=1e-12) &&
                             isapprox(disp_gsd.lb_switch_fraction, disp_spec_s1.lb_switch_fraction; rtol=1e-12)
                elec_match = (esp_gsd.real_cutoff == elec_spec_s1.real_cutoff) &&
                             (esp_gsd.mesh == elec_mesh_s1) &&
                             (esp_gsd.order == elec_spec_s1.window.order) &&
                             (esp_gsd.continuity === :c2) &&
                             isapprox(esp_gsd.split_shape, elec_spec_s1.split.shape; rtol=1e-12) &&
                             isapprox(esp_gsd.window_shape, elec_spec_s1.window.shape; rtol=1e-12)
                topo_counts_match = (length(sys_gsd.topology.bonds) == length(built.topo.bonds)) &&
                                    (length(sys_gsd.topology.angles) == length(built.topo.angles)) &&
                                    (length(sys_gsd.topology.dihedrals) == length(built.topo.dihedrals)) &&
                                    (length(sys_gsd.topology.impropers) == length(built.topo.impropers))

                # Build fresh Stage 2 Simulation from reloaded ParticleSystem + esp_gsd + disp_gsd + baro_rec_gsd
                sys_s2 = ParticleSystem(
                    sys_gsd.positions;
                    velocities=sys_gsd.velocities,
                    box=sys_gsd.box,
                    types=sys_gsd.types,
                    typeids=sys_gsd.typeids,
                    masses=sys_gsd.masses,
                    charges=sys_gsd.charges,
                    topology=built.topo,
                )
                forces_s2 = make_bilayer_forces(c.rc, skin, built.exc4;
                                                use_ljpme=true, esp_tol=esp_tol,
                                                esp_override=esp_gsd, disp_override=disp_gsd)
                sim_s2 = Simulation(
                    sys_s2; groups=Groups(allp), observables=[thermo], precision=:f32, seed=1500 + ci + 77,
                    integrator=Integrator(
                        dt=dt, scheme=BAOABFast(), forces=forces_s2,
                        methods=[Langevin(allp; friction_rate=xi_bilayer_prod, kT=kT)],
                        constraints=[rw_constr],
                        barostat=baro_prod,
                    ),
                )
                prepare!(sim_s2)
                restore_barostat!(sim_s2, baro_rec_gsd)
                st2 = state(sim_s2)
                SC.evaluate_forces_into_f!(st2, true)
                U_s2_live = Float64(SC.total_potential_energy(st2))
                dual_s2 = (st2.engine.run.cluster.dual !== nothing)
                rel_dU_live = abs(U_s2_live - U_s1_live) / max(abs(U_s1_live), 1.0)

                @printf("       [GSD Restart Audit] dr=%.1e dv=%.1e dbox=%.1e | disp_exact=%s elec_exact=%s dual_s2=%s | rel|ΔU|=%.2e\n",
                        max_dr, max_dv, max_dbox, string(disp_match), string(elec_match), string(dual_s2), rel_dU_live)

                push!(ckpt_audit_rows, ["ckpt_step", string(step_cur)])
                push!(ckpt_audit_rows, ["ckpt_time_ps", @sprintf("%.3f", step_cur * dt)])
                push!(ckpt_audit_rows, ["max_dr_nm", @sprintf("%.6e", max_dr)])
                push!(ckpt_audit_rows, ["max_dv_nm_ps", @sprintf("%.6e", max_dv)])
                push!(ckpt_audit_rows, ["max_dbox_nm", @sprintf("%.6e", max_dbox)])
                push!(ckpt_audit_rows, ["max_dm_u", @sprintf("%.6e", max_dm)])
                push!(ckpt_audit_rows, ["max_dq_e", @sprintf("%.6e", max_dq)])
                push!(ckpt_audit_rows, ["max_dbaro", @sprintf("%.6e", max_dbaro)])
                push!(ckpt_audit_rows, ["disp_exact_match", string(disp_match)])
                push!(ckpt_audit_rows, ["elec_exact_match", string(elec_match)])
                push!(ckpt_audit_rows, ["topo_counts_match", string(topo_counts_match)])
                push!(ckpt_audit_rows, ["dual_mesh_restored", string(dual_s2)])
                push!(ckpt_audit_rows, ["U_stage1_live_kJ", @sprintf("%.6f", U_s1_live)])
                push!(ckpt_audit_rows, ["U_stage2_live_kJ", @sprintf("%.6f", U_s2_live)])
                push!(ckpt_audit_rows, ["rel_dU_live", @sprintf("%.6e", rel_dU_live)])

                # Swap active simulation to the reloaded Stage 2 simulation
                sim = sim_s2
                st = st2
                spec = sim.lowlevel_integrator
                dtT = st.dt
                CUDA.synchronize()
                t_ckpt_overhead += time() - t_ck0
            end
        end

        CUDA.synchronize()
        elapsed = max(time() - t_prod_start - t_ckpt_overhead, 1e-6)
        sps = prod_steps / elapsed
        ns_day = sps * dt * 86.4
        nans += count_nans(st)

        bdiag = barostat_diagnostics(sim)
        al_st = block_stats(AL_vec; nblocks=nblocks)
        dhh_st = block_stats(DHH_vec; nblocks=nblocks)
        t_st = block_stats(T_vec; nblocks=nblocks)
        lx_std = std(Lx_vec)
        lz_std = std(Lz_vec)

        write_csv(
            joinpath(outdir, "bilayer_series_$(c.id).csv"),
            ["stage", "step", "time_ps", "T_K", "Lx_nm", "Ly_nm", "Lz_nm", "A_L_nm2",
             "D_HH_nm", "S_CD_mean", "U_pot_kJ", "max_dOH_nm", "max_lbond_err_nm"],
            series_rows,
        )

        # Save component z-density profile
        inv_nf = 1.0 / max(prof_frames, 1)
        prof_rows = [
            [@sprintf("%.5f", z_centers[b]),
             @sprintf("%.6f", prof_w[b] * inv_nf),
             @sprintf("%.6f", prof_po[b] * inv_nf),
             @sprintf("%.6f", prof_nc[b] * inv_nf),
             @sprintf("%.6f", prof_tail[b] * inv_nf)]
            for b in 1:nbins_prof
        ]
        write_csv(
            joinpath(outdir, "bilayer_profile_$(c.id).csv"),
            ["z_nm", "rho_water_nm3", "rho_PO_nm3", "rho_NC_nm3", "rho_tail_nm3"],
            prof_rows,
        )

        # Accumulate per-carbon -S_CD(k=2..(TAIL_LEN-1)) block averages
        valid_blks = [b for b in 1:nblocks if scd_blk_n[b] > 0]
        scd_means = Float64[]
        for k in 1:n_scd
            bvals = [scd_accum[k, b] / scd_blk_n[b] for b in valid_blks]
            m = mean(bvals)
            se = length(bvals) > 1 ? std(bvals) / sqrt(length(bvals)) : 0.0
            push!(scd_means, m)
            push!(scd_rows, [c.id, string(k + 1), @sprintf("%.6f", m), @sprintf("%.6f", se)])
        end

        dmesh = mesh_string(st.dispersion)
        emesh = mesh_string(st.electrostatics)
        acc_xy = bdiag.attempts_xy > 0 ? bdiag.accepts_xy / bdiag.attempts_xy : NaN
        acc_z  = bdiag.attempts_z  > 0 ? bdiag.accepts_z  / bdiag.attempts_z  : NaN

        @printf("       %-20s | A_L=%.4f±%.4f nm² | D_HH=%.3f±%.3f nm | <-S_CD>=%.3f | T=%.2f K | MC(xy=%.0f%%, z=%.0f%%) | %.0f ns/d | dOH=%.1e | NaN=%d\n",
                c.id, al_st.mean, al_st.sem, dhh_st.mean, dhh_st.sem, mean(scd_means),
                t_st.mean, 100.0 * acc_xy, 100.0 * acc_z, ns_day, max_doh, nans)

        push!(manifest_rows, [
            c.id, c.label, c.method, @sprintf("%.2f", c.rc), dmesh, emesh,
            string(dual_active), string(cfft_active),
            string(built.n_lipids), string(built.n_leaflet), string(built.n_waters),
            string(prod_steps), @sprintf("%.4f", prod_steps * dt * 1e-3),
            @sprintf("%.6f", al_st.mean), @sprintf("%.6f", al_st.sem),
            @sprintf("%.6f", dhh_st.mean), @sprintf("%.6f", dhh_st.sem),
            @sprintf("%.6f", mean(scd_means)),
            @sprintf("%.3f", t_st.mean), @sprintf("%.3f", t_st.sem),
            @sprintf("%.6f", lx_std), @sprintf("%.6f", lz_std),
            @sprintf("%.3e", max_lxy_diff), @sprintf("%.3e", max_doh),
            @sprintf("%.3e", max_dhh), @sprintf("%.3e", max_lbond),
            @sprintf("%.4f", bdiag.acceptance), @sprintf("%.4f", acc_xy), @sprintf("%.4f", acc_z),
            @sprintf("%.1f", sps), @sprintf("%.2f", ns_day), string(nans),
        ])
        warm_a_s += elapsed

        sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "bilayer_manifest.csv"),
        ["run_id", "label", "method", "rc_nm", "disp_mesh", "elec_mesh", "dual_mesh", "compact_fft",
         "n_lipids", "n_leaflet", "n_waters", "prod_steps", "prod_ns",
         "A_L_mean", "A_L_sem", "D_HH_mean", "D_HH_sem", "S_CD_avg",
         "T_K_mean", "T_K_sem", "Lx_std", "Lz_std", "max_Lx_Ly_diff",
         "max_dOH_nm", "max_dHH_nm", "max_lbond_err_nm",
         "mc_acc", "mc_acc_xy", "mc_acc_z", "steps_per_s", "ns_per_day", "nan_count"],
        manifest_rows,
    )
    write_csv(
        joinpath(outdir, "bilayer_scd.csv"),
        ["run_id", "carbon_idx", "S_CD_mean", "S_CD_sem"],
        scd_rows,
    )
    write_csv(
        joinpath(outdir, "bilayer_checkpoint_audit.csv"),
        ["key", "value"],
        ckpt_audit_rows,
    )
    return warm_a_s
end

# ==============================================================================
# PART B: Solvated All-Atom α-Helix (`Ace–Ala₁₂–Nme`, 132 atoms) in TIP3P Water
#         AMBER ff99SB* + 4 fs HMR + `DeviceCRescale` NPT + GSD Restart
# ==============================================================================

# 9 AMBER protein atom types + 2 TIP3P water types = 11 types
const HELIX_TYPES = [:OW, :HW, :CT, :C, :O, :N, :H, :H1, :HC]
const HELIX_SIGMA = Float64[
    TIP3P_SIGMA, 0.0,
    0.339967, 0.339967, 0.295992, 0.325000, 0.106908, 0.247135, 0.264953,
]
const HELIX_EPS = Float64[
    TIP3P_EPS, 0.0,
    0.457730, 0.359824, 0.878640, 0.711280, 0.065689, 0.065689, 0.065689,
]
const HELIX_MASS_MAP = Dict{Symbol,Float64}(
    :OW => MASS_O, :HW => MASS_H,
    :CT => 12.011, :C => 12.011, :O => 15.9994, :N => 14.0067,
    :H => 1.0080, :H1 => 1.0080, :HC => 1.0080,
)
const HELIX_TID_MAP = Dict{Symbol,Int32}(s => Int32(i) for (i, s) in enumerate(HELIX_TYPES))

# Exact AMBER ff99SB equilibrium bond lengths (nm) and force constants (kJ/(mol*nm^2))
const AMBER_BONDS = Dict{Symbol,Tuple{Float64,Float64}}(
    :b_CN   => (410_032.0, 0.1335),
    :b_CO   => (476_976.0, 0.1229),
    :b_CCT  => (265_265.6, 0.1522),
    :b_NCT  => (282_001.6, 0.1449),
    :b_CTCT => (259_408.0, 0.1526),
    :b_NH   => (363_171.2, 0.1010),
    :b_CTH1 => (284_512.0, 0.1090),
    :b_CTHC => (284_512.0, 0.1090),
)

# Exact AMBER ff99SB harmonic angles (kJ/(mol*rad^2), rad)
const AMBER_ANGLES = Dict{Symbol,Tuple{Float64,Float64}}(
    :a_CTCO   => (669.440, deg2rad(120.4)),
    :a_CTCN   => (585.760, deg2rad(116.6)),
    :a_OCN    => (669.440, deg2rad(122.9)),
    :a_CNCT   => (418.400, deg2rad(121.9)),
    :a_CNH    => (418.400, deg2rad(120.0)),
    :a_CTNH   => (418.400, deg2rad(118.04)),
    :a_NCTC   => (527.184, deg2rad(110.1)),
    :a_NCT_CT => (669.440, deg2rad(109.7)),
    :a_CTCT_C => (527.184, deg2rad(111.1)),
    :a_NCTH1  => (418.400, deg2rad(109.5)),
    :a_CCTH1  => (418.400, deg2rad(109.5)),
    :a_CTCTH1 => (418.400, deg2rad(109.5)),
    :a_CTCTHC => (418.400, deg2rad(109.5)),
    :a_CCTHC  => (418.400, deg2rad(109.5)),
    :a_H1CTH1 => (292.880, deg2rad(109.5)),
    :a_HCCTHC => (292.880, deg2rad(109.5)),
)

function _amber_bond_type(s1::Symbol, s2::Symbol)
    p = s1 <= s2 ? (s1, s2) : (s2, s1)
    p == (:C, :N)   && return :b_CN
    p == (:C, :O)   && return :b_CO
    p == (:C, :CT)  && return :b_CCT
    p == (:CT, :N)  && return :b_NCT
    p == (:CT, :CT) && return :b_CTCT
    p == (:H, :N)   && return :b_NH
    p == (:CT, :H1) && return :b_CTH1
    p == (:CT, :HC) && return :b_CTHC
    error("Unexpected AMBER bond pair: $p")
end

function _amber_angle_type(s1::Symbol, sv::Symbol, s3::Symbol)
    a, c = s1 <= s3 ? (s1, s3) : (s3, s1)
    if sv === :C
        (a, c) == (:CT, :O) && return :a_CTCO
        (a, c) == (:CT, :N) && return :a_CTCN
        (a, c) == (:N, :O)  && return :a_OCN
    elseif sv === :N
        (a, c) == (:C, :CT) && return :a_CNCT
        (a, c) == (:C, :H)  && return :a_CNH
        (a, c) == (:CT, :H) && return :a_CTNH
    elseif sv === :CT
        (a, c) == (:C, :N)   && return :a_NCTC
        (a, c) == (:CT, :N)  && return :a_NCT_CT
        (a, c) == (:C, :CT)  && return :a_CTCT_C
        (a, c) == (:H1, :N)  && return :a_NCTH1
        (a, c) == (:C, :H1)  && return :a_CCTH1
        (a, c) == (:CT, :H1) && return :a_CTCTH1
        (a, c) == (:CT, :HC) && return :a_CTCTHC
        (a, c) == (:C, :HC)  && return :a_CCTHC
        (a, c) == (:H1, :H1) && return :a_H1CTH1
        (a, c) == (:HC, :HC) && return :a_HCCTHC
    end
    error("Unexpected AMBER angle triple: ($s1, $sv, $s3)")
end

"""
    build_ace_ala12_nme(; n_ala=12, phi_deg=-57.0, psi_deg=-47.0, omega_deg=180.0)

Programmatically construct an ideal all-atom right-handed L-alanine α-helix
`Ace–Ala₁₂–Nme` (`132` atoms) with exact AMBER ff99SB* topology, partial charges,
bonds, angles, dihedrals, planar peptide impropers, and 1–4 `scaled_pairs`.
"""
function build_ace_ala12_nme(; n_ala::Int=12, phi_deg::Float64=-57.0,
                             psi_deg::Float64=-47.0, omega_deg::Float64=180.0)
    phi0   = deg2rad(phi_deg)
    psi0   = deg2rad(psi_deg)
    omega0 = deg2rad(omega_deg)

    pos = SVector{3,Float64}[]
    asyms = Symbol[]
    charges = Float64[]
    raw_bonds = Tuple{Int32,Int32,Float64,Float64,Symbol}[]
    impropers = NTuple{4,Int32}[]
    improper_types = Symbol[]

    function add_atom!(p::SVector{3,Float64}, sym::Symbol, q::Float64)
        push!(pos, p)
        push!(asyms, sym)
        push!(charges, q)
        return Int32(length(pos))
    end
    function add_bond!(i::Int32, j::Int32)
        bt = _amber_bond_type(asyms[i], asyms[j])
        k, r0 = AMBER_BONDS[bt]
        push!(raw_bonds, (i, j, k, r0, bt))
    end

    # Track key backbone atoms for RMSD, H-bonds, and Ramachandran (phi, psi)
    # Residue 0 = Ace, 1..n_ala = Ala_r, n_ala+1 = Nme
    O_ids = Int32[]     # carbonyl O of Ace (index 1) and Ala_1..Ala_12 (indices 2..13)
    N_ids = Int32[]     # amide N of Ala_1..Ala_12 (1..12) and Nme (13)
    H_ids = Int32[]     # amide H of Ala_1..Ala_12 (1..12) and Nme (13)
    C_ids = Int32[]     # carbonyl C of Ace (1) and Ala_1..Ala_12 (2..13)
    CA_ids = Int32[]    # CA of Ala_1..Ala_12 (1..12)
    bb_heavy_ids = Int[] # N, CA, C, O of Ala_1..Ala_12 (48 atoms)

    # --- Residue 0: Ace (CH3 - C(=O) -) ---
    r_CCT  = AMBER_BONDS[:b_CCT][2]
    r_CO   = AMBER_BONDS[:b_CO][2]
    r_CN   = AMBER_BONDS[:b_CN][2]
    r_NCT  = AMBER_BONDS[:b_NCT][2]
    r_CTCT = AMBER_BONDS[:b_CTCT][2]
    r_NH   = AMBER_BONDS[:b_NH][2]
    r_CH   = AMBER_BONDS[:b_CTHC][2]

    th_CTCN = AMBER_ANGLES[:a_CTCN][2]
    th_CTCO = AMBER_ANGLES[:a_CTCO][2]
    th_CNCT = AMBER_ANGLES[:a_CNCT][2]
    th_CNH  = AMBER_ANGLES[:a_CNH][2]
    th_NCTC = AMBER_ANGLES[:a_NCTC][2]
    th_tet  = deg2rad(109.5)

    p_Cace = SVector(0.0, 0.0, 0.0)
    p_C0   = SVector(r_CCT, 0.0, 0.0)
    p_O0   = p_C0 + SVector(-r_CO * cos(th_CTCO), r_CO * sin(th_CTCO), 0.0)

    i_Cace = add_atom!(p_Cace, :CT, -0.3662)
    i_C0   = add_atom!(p_C0,   :C,   0.5972)
    i_O0   = add_atom!(p_O0,   :O,  -0.5679)
    add_bond!(i_Cace, i_C0)
    add_bond!(i_C0, i_O0)
    for m in 0:2
        p_h = nerf_place(p_O0, p_C0, p_Cace, r_CH, th_tet, deg2rad(60.0 + 120.0 * m))
        i_h = add_atom!(p_h, :HC, 0.1123)
        add_bond!(i_Cace, i_h)
    end
    push!(C_ids, i_C0)
    push!(O_ids, i_O0)

    prev_A = i_Cace   # atom before prev_C
    prev_C = i_C0
    prev_O = i_O0

    # --- Residues 1..n_ala: L-Alanine (-NH - CA(H)(CH3) - C(=O) -) ---
    for r in 1:n_ala
        # Place N in exact carbonyl plane trans to prev_O (dihedral O-C_prev-A_prev? No: place from (prev_O, prev_A, prev_C) -> dihedral(O, A, C, N) = pi)
        # Simpler: place N from (prev_O, prev_A, prev_C)? Wait: nerf_place(prev_O, prev_C, ...) needs 3 bonded atoms:
        # Use (prev_A, prev_O, prev_C)? Better: for r=1, prev_N doesn't exist; use prev_O as ref!
        # In plane of (prev_A, prev_C, prev_O), N is at angle th_CTCN from prev_A, opposite side from prev_O ->
        # dihedral(prev_O, prev_A, prev_C, N): let's place N directly in plane of (prev_A, prev_C, prev_O)!
        e1 = normalize(pos[prev_C] - pos[prev_A])
        vO = pos[prev_O] - pos[prev_C]
        e2 = normalize(vO - dot(vO, e1) * e1)   # points toward O
        # N lies on opposite side (-e2) of C-A bond!
        p_N = pos[prev_C] + r_CN * (-cos(th_CTCN) * e1 - sin(th_CTCN) * e2)
        i_N = add_atom!(p_N, :N, -0.4157)
        add_bond!(prev_C, i_N)
        # Planar carbonyl improper around prev_C: (prev_C, prev_A, i_N, prev_O) -> chi0 = 0!
        push!(impropers, (prev_C, prev_A, i_N, prev_O))
        push!(improper_types, :imp_C)

        # Place CA with exact peptide bond dihedral omega0 = 180 deg: (prev_A, prev_C, N, CA) = omega0
        p_CA = nerf_place(pos[prev_A], pos[prev_C], p_N, r_NCT, th_CNCT, omega0)
        i_CA = add_atom!(p_CA, :CT, 0.0337)
        add_bond!(i_N, i_CA)

        # Place amide H in exact peptide plane opposite CA (dihedral(prev_O, prev_C, N, H) = 180 deg -> trans to O!)
        p_H = nerf_place(pos[prev_O], pos[prev_C], p_N, r_NH, th_CNH, pi)
        i_H = add_atom!(p_H, :H, 0.2719)
        add_bond!(i_N, i_H)
        # Planar amide improper around i_N: (i_N, prev_C, i_CA, i_H) -> chi0 = 0!
        push!(impropers, (i_N, prev_C, i_CA, i_H))
        push!(improper_types, :imp_N)

        # Place carbonyl C with exact backbone dihedral phi0 = -57 deg: (prev_C, N, CA, C) = phi0
        p_C = nerf_place(pos[prev_C], p_N, p_CA, r_CCT, th_NCTC, phi0)
        i_C = add_atom!(p_C, :C, 0.5973)
        add_bond!(i_CA, i_C)

        # Place L-Alanine CB & HA around tetrahedral CA:
        # In right-handed IUPAC coordinates, looking down N -> CA, placing C at phi0,
        # L-amino acid puts CB at phi0 - 122.4 deg and HA at phi0 + 122.4 deg!
        p_CB = nerf_place(pos[prev_C], p_N, p_CA, r_CTCT, AMBER_ANGLES[:a_NCT_CT][2], phi0 - deg2rad(122.4))
        p_HA = nerf_place(pos[prev_C], p_N, p_CA, r_CH,   AMBER_ANGLES[:a_NCTH1][2],  phi0 + deg2rad(122.4))
        i_CB = add_atom!(p_CB, :CT, -0.1825)
        i_HA = add_atom!(p_HA, :H1,  0.0823)
        add_bond!(i_CA, i_CB)
        add_bond!(i_CA, i_HA)

        # Place staggered methyl hydrogens on CB
        for m in 0:2
            p_hb = nerf_place(p_N, p_CA, p_CB, r_CH, th_tet, deg2rad(60.0 + 120.0 * m))
            i_hb = add_atom!(p_hb, :HC, 0.0603)
            add_bond!(i_CB, i_hb)
        end

        # Place carbonyl O using psi0: in peptide plane O is trans to next N,
        # so dihedral(N, CA, C, O) = psi0 + pi!
        p_O = nerf_place(p_N, p_CA, p_C, r_CO, th_CTCO, psi0 + pi)
        i_O = add_atom!(p_O, :O, -0.5679)
        add_bond!(i_C, i_O)

        push!(N_ids, i_N); push!(H_ids, i_H); push!(CA_ids, i_CA)
        push!(C_ids, i_C); push!(O_ids, i_O)
        append!(bb_heavy_ids, (Int(i_N), Int(i_CA), Int(i_C), Int(i_O)))

        prev_A = i_CA
        prev_C = i_C
        prev_O = i_O
    end

    # --- Residue n_ala+1: Nme (-NH - CH3) ---
    e1 = normalize(pos[prev_C] - pos[prev_A])
    vO = pos[prev_O] - pos[prev_C]
    e2 = normalize(vO - dot(vO, e1) * e1)
    p_Nnme = pos[prev_C] + r_CN * (-cos(th_CTCN) * e1 - sin(th_CTCN) * e2)
    i_Nnme = add_atom!(p_Nnme, :N, -0.4157)
    add_bond!(prev_C, i_Nnme)
    push!(impropers, (prev_C, prev_A, i_Nnme, prev_O))
    push!(improper_types, :imp_C)

    p_Cnme = nerf_place(pos[prev_A], pos[prev_C], p_Nnme, r_NCT, th_CNCT, omega0)
    i_Cnme = add_atom!(p_Cnme, :CT, -0.1490)
    add_bond!(i_Nnme, i_Cnme)

    p_Hnme = nerf_place(pos[prev_O], pos[prev_C], p_Nnme, r_NH, th_CNH, pi)
    i_Hnme = add_atom!(p_Hnme, :H, 0.2719)
    add_bond!(i_Nnme, i_Hnme)
    push!(impropers, (i_Nnme, prev_C, i_Cnme, i_Hnme))
    push!(improper_types, :imp_N)

    for m in 0:2
        p_hm = nerf_place(pos[prev_C], p_Nnme, p_Cnme, r_CH, th_tet, deg2rad(60.0 + 120.0 * m))
        i_hm = add_atom!(p_hm, :H1, 0.0976)
        add_bond!(i_Cnme, i_hm)
    end
    push!(N_ids, i_Nnme)
    push!(H_ids, i_Hnme)

    n_prot = length(pos)
    @assert n_prot == 132 "Expected 132 atoms for Ace-Ala12-Nme, got $(n_prot)"
    @assert abs(sum(charges)) < 1e-12 "Protein net charge must be 0, got $(sum(charges))"

    # Center protein at origin
    com = mean(pos)
    pos = [p - com for p in pos]

    # Geometric assertions: exact (phi, psi, omega), L-Ala chirality, planar impropers, native H-bonds
    for r in 1:n_ala
        phi_r = rad2deg(compute_dihedral(pos[C_ids[r]], pos[N_ids[r]], pos[CA_ids[r]], pos[C_ids[r + 1]]))
        psi_r = rad2deg(compute_dihedral(pos[N_ids[r]], pos[CA_ids[r]], pos[C_ids[r + 1]], pos[N_ids[r + 1]]))
        @assert abs(phi_r - phi_deg) < 0.5 "Residue $r phi=$phi_r != $phi_deg"
        @assert abs(psi_r - psi_deg) < 0.5 "Residue $r psi=$psi_r != $psi_deg"
    end
    for (a, b, c, d) in impropers
        chi = abs(rad2deg(compute_dihedral(pos[a], pos[b], pos[c], pos[d])))
        @assert chi < 1.0 "Non-planar improper ($a,$b,$c,$d): chi=$chi deg"
    end
    # Native (i, i+4) α-helix H-bonds: O_k (k=1..10, i.e. Ace..Ala9) to N_{k+3} (Ala4..Nme)
    native_hbonds = NTuple{3,Int32}[]   # (O_donor_acc, N_donor, H_donor)
    for k in 1:(n_ala - 2)
        io = O_ids[k]          # Ace (k=1), Ala1 (k=2), ..., Ala9 (k=10)
        in_ = N_ids[k + 3]     # Ala4 (k=1), Ala5 (k=2), ..., Nme (k=10)
        ih  = H_ids[k + 3]
        push!(native_hbonds, (io, in_, ih))
        d_on = norm(pos[io] - pos[in_])
        @assert 0.25 < d_on < 0.34 "Unexpected ideal α-helix O..N distance $d_on nm for H-bond $k"
    end

    # Build adjacency graph to auto-generate all unique angles, dihedrals, and 1-2/1-3/1-4 exclusions
    adj = [Int[] for _ in 1:n_prot]
    for (i, j, _, _, _) in raw_bonds
        push!(adj[i], Int(j)); push!(adj[j], Int(i))
    end

    angles = NTuple{3,Int32}[]
    angle_types = Symbol[]
    for j in 1:n_prot
        nbrs = sort(adj[j])
        for a in 1:(length(nbrs) - 1), b in (a + 1):length(nbrs)
            i, k = nbrs[a], nbrs[b]
            push!(angles, (Int32(i), Int32(j), Int32(k)))
            push!(angle_types, _amber_angle_type(asyms[i], asyms[j], asyms[k]))
        end
    end

    dihedrals = NTuple{4,Int32}[]
    dihedral_types = Symbol[]
    seen_d = Set{NTuple{4,Int32}}()
    for (j0, k0, _, _, _) in raw_bonds
        j = Int(j0); k = Int(k0)
        for i in adj[j]
            i == k && continue
            for l in adj[k]
                (l == j || l == i) && continue
                q1 = (Int32(i), Int32(j), Int32(k), Int32(l))
                q2 = (Int32(l), Int32(k), Int32(j), Int32(i))
                q = q1 < q2 ? q1 : q2
                q in seen_d && continue
                push!(seen_d, q)
                s = (asyms[q[1]], asyms[q[2]], asyms[q[3]], asyms[q[4]])
                sr = (s[4], s[3], s[2], s[1])
                # Classify AMBER ff99SB* dihedral type
                dt_sym = if (s[2] === :C && s[3] === :N) || (s[2] === :N && s[3] === :C)
                    (s == (:O, :C, :N, :H) || sr == (:O, :C, :N, :H)) ? :d_pep_OH : :d_pep
                elseif s == (:C, :N, :CT, :C) || sr == (:C, :N, :CT, :C)
                    :d_phi
                elseif s == (:N, :CT, :C, :N) || sr == (:N, :CT, :C, :N)
                    :d_psi
                elseif s == (:CT, :CT, :N, :C) || sr == (:CT, :CT, :N, :C)
                    :d_phi_cb
                elseif s == (:CT, :CT, :C, :N) || sr == (:CT, :CT, :C, :N)
                    :d_psi_cb
                elseif (s[2] === :CT && s[3] === :CT)
                    :d_stagger
                elseif (s[1] in (:H1, :HC) && s[2] === :CT && s[3] in (:C, :N)) ||
                       (s[4] in (:H1, :HC) && s[3] === :CT && s[2] in (:C, :N))
                    :d_methyl
                else
                    nothing
                end
                if dt_sym !== nothing
                    push!(dihedrals, q)
                    push!(dihedral_types, dt_sym)
                end
            end
        end
    end

    # Graph distances 1, 2 -> (0.0, 0.0); distance 3 (AMBER 1-4) -> (1/1.2, 0.5)
    exc4 = Tuple{Int32,Int32,Float64,Float64}[]
    n_14_pairs = 0
    for i in 1:n_prot
        dist = fill(99, n_prot)
        dist[i] = 0
        q_bfs = Int[i]; head = 1
        while head <= length(q_bfs)
            u = q_bfs[head]; head += 1
            dist[u] >= 3 && continue
            for v in adj[u]
                if dist[v] > dist[u] + 1
                    dist[v] = dist[u] + 1
                    push!(q_bfs, v)
                end
            end
        end
        for j in (i + 1):n_prot
            if dist[j] == 1 || dist[j] == 2
                push!(exc4, (Int32(i), Int32(j), 0.0, 0.0))
            elseif dist[j] == 3
                push!(exc4, (Int32(i), Int32(j), 1.0 / 1.2, 0.5))
                n_14_pairs += 1
            end
        end
    end

    typeids = Int32[HELIX_TID_MAP[s] for s in asyms]
    masses  = Float64[HELIX_MASS_MAP[s] for s in asyms]

    return (; pos, typeids, asyms, masses, charges, raw_bonds,
              angles, angle_types, dihedrals, dihedral_types,
              impropers, improper_types, exc4, n_14_pairs,
              n_prot, n_ala, C_ids, N_ids, H_ids, CA_ids, O_ids,
              bb_heavy_ids, native_hbonds)
end

"""Solvate `Ace–Ala₁₂–Nme` in a cubic periodic TIP3P water box."""
function build_solvated_helix_system(L_box::Float64; seed::Int=2401)
    rng = MersenneTwister(seed)
    prot = build_ace_ala12_nme()
    pos = copy(prot.pos)
    typeids = copy(prot.typeids)
    masses = copy(prot.masses)
    charges = copy(prot.charges)
    exc4 = copy(prot.exc4)

    # Cubic lattice of TIP3P water sites at clean >= 0.318 nm spacing
    nw_side = max(7, floor(Int, L_box / 0.318))
    a = L_box / nw_side
    th_w = 2.0 * asin(TIP3P_HH / (2.0 * TIP3P_OH))
    waters = NTuple{3,Int32}[]

    for ix in 0:(nw_side - 1), iy in 0:(nw_side - 1), iz in 0:(nw_side - 1)
        op = SVector(
            -0.5 * L_box + (ix + 0.5) * a + 0.015 * a * (rand(rng) - 0.5),
            -0.5 * L_box + (iy + 0.5) * a + 0.015 * a * (rand(rng) - 0.5),
            -0.5 * L_box + (iz + 0.5) * a + 0.015 * a * (rand(rng) - 0.5),
        )
        clash = false
        for s in 1:prot.n_prot
            rcut_s = prot.masses[s] < 2.0 ? 0.24 : 0.30
            dx = mic(op[1] - prot.pos[s][1], L_box)
            dy = mic(op[2] - prot.pos[s][2], L_box)
            dz = mic(op[3] - prot.pos[s][3], L_box)
            if dx * dx + dy * dy + dz * dz < rcut_s^2
                clash = true; break
            end
        end
        clash && continue
        u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector(randn(rng), randn(rng), randn(rng))))
        h1 = op + TIP3P_OH * u
        h2 = op + TIP3P_OH * (cos(th_w) * u + sin(th_w) * p)
        io = Int32(length(pos) + 1)
        push!(pos, SVector(mic(op[1], L_box), mic(op[2], L_box), mic(op[3], L_box)),
                   SVector(mic(h1[1], L_box), mic(h1[2], L_box), mic(h1[3], L_box)),
                   SVector(mic(h2[1], L_box), mic(h2[2], L_box), mic(h2[3], L_box)))
        append!(typeids, (Int32(1), Int32(2), Int32(2)))
        append!(masses, (MASS_O, MASS_H, MASS_H))
        append!(charges, (TIP3P_QO, TIP3P_QH, TIP3P_QH))
        push!(waters, (io, io + Int32(1), io + Int32(2)))
        push!(exc4, (io, io + Int32(1), 0.0, 0.0),
                    (io, io + Int32(2), 0.0, 0.0),
                    (io + Int32(1), io + Int32(2), 0.0, 0.0))
    end

    # Use ParticleDynamics' built-in `extract_hbond_constraints` & `apply_hmr`!
    water_atom_ids = Int32.(collect((prot.n_prot + 1):length(pos)))
    h_cons, heavy_raw = CC.extract_hbond_constraints(prot.raw_bonds, masses;
                                                     h_mass_cutoff=2.0, exclude_atoms=water_atom_ids)
    masses_hmr = CC.apply_hmr(masses, h_cons;
                              hydrogen_mass=3.024, h_mass_cutoff=2.0, exclude_atoms=water_atom_ids)

    # Strict mass-conservation & water-mass invariance verification
    hmr_mass_err = abs(sum(masses_hmr) - sum(masses))
    water_mass_err = maximum(abs.(masses_hmr[water_atom_ids] .- masses[water_atom_ids]))
    @assert hmr_mass_err < 1e-11 "HMR violated total mass conservation: $(hmr_mass_err)"
    @assert water_mass_err == 0.0 "HMR must not alter rigid water masses!"
    @assert length(h_cons) == 67 "Expected 67 X-H constraints in Ace-Ala12-Nme (3 Ace + 60 Ala12 + 4 Nme), got $(length(h_cons))"

    # Topology for constrained MD (heavy bonds harmonic, X-H bonds constrained by ConstraintClusterSpec)
    md_bonds = Tuple{Int32,Int32}[(b[1], b[2]) for b in heavy_raw]
    md_btypes = Symbol[b[5] for b in heavy_raw]
    topo_md = Topology(
        bonds=md_bonds, bond_types=md_btypes,
        angles=prot.angles, angle_types=prot.angle_types,
        dihedrals=prot.dihedrals, dihedral_types=prot.dihedral_types,
        impropers=prot.impropers, improper_types=prot.improper_types,
    )

    # Topology for unconstrained FIRE minimization (all protein bonds + temporary water springs)
    min_bonds = Tuple{Int32,Int32}[(b[1], b[2]) for b in prot.raw_bonds]
    min_btypes = Symbol[b[5] for b in prot.raw_bonds]
    for (io, ih1, ih2) in waters
        push!(min_bonds, (io, ih1), (io, ih2), (ih1, ih2))
        push!(min_btypes, :w_oh, :w_oh, :w_hh)
    end
    topo_min = Topology(
        bonds=min_bonds, bond_types=min_btypes,
        angles=prot.angles, angle_types=prot.angle_types,
        dihedrals=prot.dihedrals, dihedral_types=prot.dihedral_types,
        impropers=prot.impropers, improper_types=prot.improper_types,
    )

    return (; pos, box=(L_box, L_box, L_box), typeids, masses, masses_hmr, charges,
              topo_md, topo_min, exc4, waters, h_cons, prot,
              n_waters=length(waters), n_atoms=length(pos), hmr_mass_err)
end

function make_helix_forces(rc::Float64, skin::Float64, exc4::Vector{Tuple{Int32,Int32,Float64,Float64}};
                           esp_tol::Float64, esp_override=nothing, for_minimization::Bool=false)
    pt = PairTable(
        sigma=HELIX_SIGMA, epsilon=HELIX_EPS,
        cutoff=fill(rc, length(HELIX_TYPES)), type_names=HELIX_TYPES,
    )
    forces = Force[
        LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:potential_shift,
        ),
        esp_override === nothing ?
            ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=esp_tol,
                continuity=:c2, exclusions=:none, scaled_pairs=exc4) :
            esp_override,
    ]
    # Heavy-atom bonds always active; X-H + water bonds only during unconstrained FIRE minimization
    bond_keys = for_minimization ? collect(keys(AMBER_BONDS)) : [:b_CN, :b_CO, :b_CCT, :b_NCT, :b_CTCT]
    for bk in bond_keys
        k, r0 = AMBER_BONDS[bk]
        push!(forces, HarmonicBondForce(k=k, r0=r0, type=bk))
    end
    if for_minimization
        push!(forces, HarmonicBondForce(k=450_000.0, r0=TIP3P_OH, type=:w_oh))
        push!(forces, HarmonicBondForce(k=450_000.0, r0=TIP3P_HH, type=:w_hh))
    end
    for (ak, (k, th0)) in AMBER_ANGLES
        push!(forces, HarmonicAngleForce(k=k, theta0=th0, type=ak))
    end
    # Exact AMBER ff99SB* (Hornak et al. 2006 + Best & Hummer 2009) backbone & sidechain dihedrals
    append!(forces, Force[
        PeriodicDihedralForce(k=10.460, n=2, phase=pi, type=:d_pep),
        PeriodicDihedralForce(k=[8.368, 10.460], n=[1, 2], phase=[0.0, pi], type=:d_pep_OH),
        PeriodicDihedralForce(k=[1.1297, 1.7573], n=[2, 3], phase=[0.0, 0.0], type=:d_phi),
        # AMBER ff99SB psi + Best & Hummer (2009) ff99SB* helix correction (+0.67 kJ/mol, n=1, phase=105 deg)
        PeriodicDihedralForce(k=[1.8828, 6.6107, 2.3012, 0.6700],
                              n=[1, 2, 3, 1],
                              phase=[pi, pi, pi, deg2rad(105.0)], type=:d_psi),
        PeriodicDihedralForce(k=[8.36800, 8.36800, 1.67360], n=[1, 2, 3], phase=[0.0, 0.0, 0.0], type=:d_phi_cb),
        PeriodicDihedralForce(k=[0.83680, 0.83680, 1.67360], n=[1, 2, 3], phase=[0.0, 0.0, 0.0], type=:d_psi_cb),
        PeriodicDihedralForce(k=0.6510, n=3, phase=0.0, type=:d_stagger),
        PeriodicDihedralForce(k=0.6510, n=3, phase=0.0, type=:d_methyl),
        # AMBER ff99SB planar amide impropers: k = 4*K_imp (10.5 & 1.1 kcal/mol -> 175.728 & 18.4096 kJ/mol/rad^2)
        # In (central, i, j, l) ordering used above, exact sp2 planarity sits at chi0 = 0.0.
        HarmonicImproperForce(k=175.728, chi0=0.0, type=:imp_C),
        HarmonicImproperForce(k=18.4096, chi0=0.0, type=:imp_N),
    ])
    return forces
end

"""Unwrap contiguous protein coordinates via MIC chain walk from atom 1."""
function unwrap_protein_coords(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                               n_prot::Int, box::NTuple{3,Float64})
    Lx, Ly, Lz = box
    out = Vector{SVector{3,Float64}}(undef, n_prot)
    out[1] = SVector(rx[1], ry[1], rz[1])
    # Walk from previous atom (atoms are strictly sequential along backbone & sidechain!)
    # Better: use center-of-mass anchor at atom 66 (middle of helix) since helix diameter < 2.0 nm < L/2!
    c0 = SVector(rx[n_prot ÷ 2], ry[n_prot ÷ 2], rz[n_prot ÷ 2])
    @inbounds for i in 1:n_prot
        out[i] = SVector(
            c0[1] + mic(rx[i] - c0[1], Lx),
            c0[2] + mic(ry[i] - c0[2], Ly),
            c0[3] + mic(rz[i] - c0[3], Lz),
        )
    end
    return out
end

"""Exact Kabsch optimal-superposition RMSD (nm) between two 3×M point sets."""
function kabsch_rmsd(P::Matrix{Float64}, Q::Matrix{Float64})
    M = size(P, 2)
    pc = P .- mean(P; dims=2)
    qc = Q .- mean(Q; dims=2)
    H = pc * qc'
    F = svd(H)
    d = det(F.V * F.U') < 0.0 ? -1.0 : 1.0
    Dmat = Diagonal(SVector(1.0, 1.0, d))
    R = F.V * Dmat * F.U'
    diff = R * pc .- qc
    return sqrt(sum(abs2, diff) / M)
end

function measure_helix_frame(rx::Vector{Float64}, ry::Vector{Float64}, rz::Vector{Float64},
                             box::NTuple{3,Float64}, built, ref_bb::Matrix{Float64})
    p = unwrap_protein_coords(rx, ry, rz, built.prot.n_prot, box)
    bb_ids = built.prot.bb_heavy_ids
    cur_bb = Matrix{Float64}(undef, 3, length(bb_ids))
    @inbounds for (k, id) in enumerate(bb_ids)
        cur_bb[1, k] = p[id][1]
        cur_bb[2, k] = p[id][2]
        cur_bb[3, k] = p[id][3]
    end
    rmsd_bb = kabsch_rmsd(cur_bb, ref_bb)

    # Native (i, i+4) α-helical H-bonds (10 pairs)
    nhb = length(built.prot.native_hbonds)
    hb_formed = zeros(Int, nhb)
    n_hb_count = 0
    for (k, (io, in_, ih)) in enumerate(built.prot.native_hbonds)
        d_on = norm(p[io] - p[in_])
        d_oh = norm(p[io] - p[ih])
        if d_on < 0.35 && d_oh < 0.26
            hb_formed[k] = 1
            n_hb_count += 1
        end
    end
    hb_frac = n_hb_count / nhb

    # Per-residue backbone (phi, psi) and α-helical fraction (Best & Hummer 2009 box)
    n_ala = built.prot.n_ala
    phis = Vector{Float64}(undef, n_ala)
    psis = Vector{Float64}(undef, n_ala)
    n_hel = 0
    for r in 1:n_ala
        ph = rad2deg(compute_dihedral(p[built.prot.C_ids[r]], p[built.prot.N_ids[r]],
                                      p[built.prot.CA_ids[r]], p[built.prot.C_ids[r + 1]]))
        ps = rad2deg(compute_dihedral(p[built.prot.N_ids[r]], p[built.prot.CA_ids[r]],
                                      p[built.prot.C_ids[r + 1]], p[built.prot.N_ids[r + 1]]))
        phis[r] = ph
        psis[r] = ps
        if (-105.0 <= ph <= -25.0) && (-80.0 <= ps <= 0.0)
            n_hel += 1
        end
    end
    hel_frac = n_hel / n_ala

    # End-to-end C_alpha distance (CA_1 to CA_12)
    ree = norm(p[built.prot.CA_ids[end]] - p[built.prot.CA_ids[1]])

    return (; rmsd_bb, hb_frac, hb_formed, hel_frac, phis, psis, ree)
end

function run_part_b!(outdir::String, fast::Bool)
    println("\n========================================================================")
    println("Part B: Solvated α-Helix (Ace–Ala₁₂–Nme in TIP3P) — 2 fs vs. 4 fs HMR")
    println("========================================================================")

    T_K = 300.0
    kT = KB_GROMACS * T_K
    nblocks = 8

    if fast
        L_box = 2.65                # ~460 TIP3P waters -> ~1,512 total atoms
        rc = 0.85
        skin = 0.10
        esp_tol = 1e-3
        fire_iters = 200
        shared_nvt = 500            # 1.0 ps
        shared_npt = 1_500          # 3.0 ps
        prod_ns    = 0.008          # 8 ps (4,000 steps @ 2 fs; 1,000+1,000 @ 4 fs)
        sample_ps  = 0.0004 * 1000  # every 0.4 ps (20 samples)
    else
        L_box = 3.55                # ~1,300 TIP3P waters -> ~4,030 total atoms
        rc = 1.00                   # standard 1.0 nm AMBER/TIP3P cutoff -> exact TIP3P density ~0.98 g/cm³
        skin = 0.22                 # generous skin amortizes 4 fs displacement list rebuilds (~1.8-1.9x speedup)
        esp_tol = 5e-4
        fire_iters = 600
        shared_nvt = 25_000         # 50 ps NVT thermalization
        shared_npt = 100_000        # 200 ps NPT equilibration (DeviceCRescale)
        prod_ns    = 4.000          # 4.0 ns production (2.0M @ 2 fs; 500k+500k @ 4 fs!)
        sample_ps  = 4.0            # every 4.0 ps (1,000 samples -> 1,000/2,000 steps per sync!)
    end

    built = build_solvated_helix_system(L_box; seed=2401)
    @printf("  Built Ace–Ala₁₂–Nme + TIP3P: %d protein + %d waters = %d atoms | L = %.2f nm | %d X–H constraints | HMR ΔM = %.1e u\n",
            built.prot.n_prot, built.n_waters, built.n_atoms, L_box, length(built.h_cons), built.hmr_mass_err)

    # Ideal α-helix reference backbone heavy-atom coordinates (3 × 48)
    bb_ids = built.prot.bb_heavy_ids
    ref_bb = Matrix{Float64}(undef, 3, length(bb_ids))
    for (k, id) in enumerate(bb_ids)
        ref_bb[1, k] = built.prot.pos[id][1]
        ref_bb[2, k] = built.prot.pos[id][2]
        ref_bb[3, k] = built.prot.pos[id][3]
    end

    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    rw_constr = RigidWaterConstraint(built.waters; oh=TIP3P_OH, hh=TIP3P_HH, settle_mode=:df64)
    cc_constr = ConstraintClusterSpec(built.h_cons; tolerance=1e-7, maxiter=100, project_initial=true)
    total_mass_u = sum(built.masses)

    # Step B1: FIRE energy minimization (all protein bonds + temporary water springs, unconstrained)
    println("  [B1] Running FIRE energy minimization on solvated α-helix...")
    sys_min = ParticleSystem(
        built.pos; box=PeriodicBox(built.box), types=HELIX_TYPES,
        typeids=built.typeids, masses=built.masses, charges=built.charges, topology=built.topo_min,
    )
    sim_min = Simulation(
        sys_min; groups=Groups(allp), precision=:f32, seed=2402,
        integrator=Integrator(
            dt=0.002, scheme=BAOABFast(),
            forces=make_helix_forces(rc, skin, built.exc4; esp_tol=esp_tol, for_minimization=true),
            methods=[Langevin(allp; friction_rate=1.0, kT=kT)],
        ),
    )
    min_res = minimize!(sim_min; method=FIRE(dt_initial=0.001, dt_max=0.005),
                        force_tolerance=200.0, max_displacement=0.01, max_iterations=fire_iters)
    snap_min = extract_state_snapshot(state(sim_min))
    min_pos = snap_min.pos
    snap_water_geometry!(min_pos, built.waters, TIP3P_OH, TIP3P_HH, built.box)
    @printf("       FIRE minimization done (%s, %d iters, E_final = %.1f kJ/mol)\n",
            string(min_res.reason), min_res.iterations, min_res.final_energy)
    sim_min = nothing; GC.gc(); CUDA.reclaim()

    # Uniform Langevin collision rate ξ = γ_i / m_i (ps^-1): identical velocity relaxation
    # timescale for both 2 fs standard and 4 fs HMR masses with RATTLE-projected constrained BAOAB.
    xi_helix_eq   = 2.0
    xi_helix_prod = 1.0

    # Step B2: Shared NVT + DeviceCRescale NPT equilibration (300 K, 1 bar, 2 fs)
    println("  [B2] Shared equilibration (NVT + StochasticCellRescaling DeviceCRescale NPT, 300 K, 1 bar)...")
    rng_v = MersenneTwister(2403)
    vel0 = draw_maxwell_velocities(built.masses, kT, rng_v)
    sys_eq = ParticleSystem(
        min_pos; velocities=vel0, box=PeriodicBox(built.box), types=HELIX_TYPES,
        typeids=built.typeids, masses=built.masses, charges=built.charges, topology=built.topo_md,
    )
    forces_md = make_helix_forces(rc, skin, built.exc4; esp_tol=esp_tol, for_minimization=false)
    sim_eq = Simulation(
        sys_eq; groups=Groups(allp), observables=[thermo], precision=:f32, seed=2404,
        integrator=Integrator(
            dt=0.002, scheme=BAOABFast(), forces=forces_md,
            methods=[Langevin(allp; friction_rate=xi_helix_eq, kT=kT)],
            constraints=[rw_constr, cc_constr],
        ),
    )
    prepare!(sim_eq)
    SC.step_many!(state(sim_eq), sim_eq.lowlevel_integrator, state(sim_eq).dt, shared_nvt; compute_energy=false)

    baro_eq = StochasticCellRescaling(
        pressure=P_1BAR_GM, kT=kT, compressibility=KAPPA_WATER, tau=1.0,
        interval=10, seed=UInt64(2405),
    )
    sim_eq.integrator = Integrator(
        dt=0.002, scheme=BAOABFast(), forces=forces_md,
        methods=[Langevin(allp; friction_rate=xi_helix_eq, kT=kT)],
        constraints=[rw_constr, cc_constr],
        barostat=baro_eq,
    )
    prepare!(sim_eq)
    @assert sim_eq.metadata[:barostat_context].device_attached "Expected GPU-resident DeviceCRescale"
    SC.step_many!(state(sim_eq), sim_eq.lowlevel_integrator, state(sim_eq).dt, shared_npt; compute_energy=false)
    eq_snap = extract_state_snapshot(state(sim_eq))
    rho_eq = total_mass_u * U_NM3_TO_GCM3 / prod(eq_snap.box)
    hf_eq = measure_helix_frame(eq_snap.rx, eq_snap.ry, eq_snap.rz, eq_snap.box, built, ref_bb)
    @printf("       Shared NPT ready: L = %.4f nm, rho = %.4f g/cm³, RMSD = %.4f nm, H-bonds = %.0f%%\n",
            eq_snap.box[1], rho_eq, hf_eq.rmsd_bb, 100.0 * hf_eq.hb_frac)
    sim_eq = nothing; GC.gc(); CUDA.reclaim()

    # Step B3: Compare `2 fs` Standard vs. `4 fs` HMR (with GSD Checkpoint Restart on `4 fs` HMR!)
    cases = [
        (id="helix_2fs_std", label="Standard Masses (2 fs)", dt=0.002, use_hmr=false, do_ckpt=false, seed=2501),
        (id="helix_4fs_hmr", label="HMR 3.024 u (4 fs + GSD restart)", dt=0.004, use_hmr=true, do_ckpt=true, seed=2502),
    ]

    manifest_rows = Vector{Vector{String}}()
    hbond_rows = Vector{Vector{String}}()
    ckpt_rows = Vector{Vector{String}}()
    warm_b_s = 0.0

    for c in cases
        prod_steps = round(Int, (prod_ns * 1000.0) / c.dt)
        sample_every = max(1, round(Int, sample_ps / c.dt))
        n_samples = prod_steps ÷ sample_every
        half_samples = c.do_ckpt ? (n_samples ÷ 2) : n_samples
        @printf("\n  [B3] Running %-15s (dt=%.3f ps, %.3f ns = %d steps, sample every %d steps)...\n",
                c.id, c.dt, prod_ns, prod_steps, sample_every)

        masses_use = c.use_hmr ? built.masses_hmr : built.masses
        # Draw fresh thermal velocities consistent with `masses_use` so HMR starts cleanly at exact 300 K
        vel_use = c.use_hmr ? draw_maxwell_velocities(masses_use, kT, MersenneTwister(c.seed + 100)) : eq_snap.vel

        sys = ParticleSystem(
            eq_snap.pos; velocities=vel_use, box=PeriodicBox(eq_snap.box),
            types=HELIX_TYPES, typeids=built.typeids, masses=masses_use,
            charges=built.charges, topology=built.topo_md,
        )
        baro_seed = UInt64(c.seed + 500)
        baro = StochasticCellRescaling(
            pressure=P_1BAR_GM, kT=kT, compressibility=KAPPA_WATER, tau=1.0,
            interval=10, seed=baro_seed,
        )
        sim = Simulation(
            sys; groups=Groups(allp), observables=[thermo], precision=:f32, seed=c.seed,
            integrator=Integrator(
                dt=c.dt, scheme=BAOABFast(), forces=forces_md,
                methods=[Langevin(allp; friction_rate=xi_helix_prod, kT=kT)],
                constraints=[rw_constr, cc_constr],
                barostat=baro,
            ),
        )
        prepare!(sim)
        @assert sim.metadata[:barostat_context].device_attached "Expected DeviceCRescale active"
        st = state(sim)
        spec = sim.lowlevel_integrator
        dtT = st.dt
        cfft_ok = (st.electrostatics !== nothing && st.electrostatics.ws.compact_fft !== nothing)

        # Brief 10 ps (or 1 ps fast) re-thermalization after velocity refresh for HMR
        warm_steps = fast ? 200 : round(Int, 10.0 / c.dt)
        SC.step_many!(st, spec, dtT, warm_steps; compute_energy=false)

        series_rows = Vector{Vector{String}}()
        sizehint!(series_rows, n_samples)
        rama_rows = Vector{Vector{String}}()

        rmsd_vec = Vector{Float64}(undef, n_samples)
        hb_vec   = Vector{Float64}(undef, n_samples)
        hel_vec  = Vector{Float64}(undef, n_samples)
        T_vec    = Vector{Float64}(undef, n_samples)
        rho_vec  = Vector{Float64}(undef, n_samples)
        hb_occ_blocks = zeros(Float64, length(built.prot.native_hbonds), nblocks)
        hb_blk_n = zeros(Int, nblocks)

        max_doh = 0.0; max_dhh = 0.0; max_dxh = 0.0
        nans = 0
        rama_stride = max(1, n_samples ÷ 250)

        # Warmup 1 full sample stride + observables so CUDA graph capture & host JIT are excluded from throughput
        SC.step_many!(st, spec, dtT, max(sample_every - 1, 1); compute_energy=false)
        SC.step!(st, spec, dtT; compute_energy=true)
        let snap_w = extract_state_snapshot(st)
            WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            check_water_errors(snap_w.rx, snap_w.ry, snap_w.rz, built.waters, TIP3P_OH, TIP3P_HH, snap_w.box)
            check_constraint_errors(snap_w.rx, snap_w.ry, snap_w.rz, built.h_cons, snap_w.box)
            measure_helix_frame(snap_w.rx, snap_w.ry, snap_w.rz, snap_w.box, built, ref_bb)
        end
        CUDA.synchronize()
        t_start = time()
        t_ckpt_overhead = 0.0

        for s in 1:n_samples
            stage_id = (c.do_ckpt && s > half_samples) ? 2 : 1
            if sample_every > 1
                SC.step_many!(st, spec, dtT, sample_every - 1; compute_energy=false)
            end
            SC.step!(st, spec, dtT; compute_energy=true)

            snap = extract_state_snapshot(st)
            ts = WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            T_cur = ts.temperature / KB_GROMACS
            U_cur = ts.potential_energy
            V_cur = prod(snap.box)
            rho_cur = total_mass_u * U_NM3_TO_GCM3 / V_cur
            werr = check_water_errors(snap.rx, snap.ry, snap.rz, built.waters, TIP3P_OH, TIP3P_HH, snap.box)
            dxh  = check_constraint_errors(snap.rx, snap.ry, snap.rz, built.h_cons, snap.box)
            hf   = measure_helix_frame(snap.rx, snap.ry, snap.rz, snap.box, built, ref_bb)

            max_doh = max(max_doh, werr.max_doh)
            max_dhh = max(max_dhh, werr.max_dhh)
            max_dxh = max(max_dxh, dxh)
            if !(isfinite(T_cur) && isfinite(U_cur) && isfinite(rho_cur) && isfinite(hf.rmsd_bb))
                nans += 1
            end

            rmsd_vec[s] = hf.rmsd_bb
            hb_vec[s]   = hf.hb_frac
            hel_vec[s]  = hf.hel_frac
            T_vec[s]    = T_cur
            rho_vec[s]  = rho_cur

            bidx = clamp(div((s - 1) * nblocks, n_samples) + 1, 1, nblocks)
            for k in eachindex(hf.hb_formed)
                hb_occ_blocks[k, bidx] += hf.hb_formed[k]
            end
            hb_blk_n[bidx] += 1

            step_cur = s * sample_every
            t_ps = step_cur * c.dt
            push!(series_rows, [
                string(stage_id), string(step_cur), @sprintf("%.3f", t_ps),
                @sprintf("%.3f", T_cur), @sprintf("%.6f", rho_cur), @sprintf("%.6f", snap.box[1]),
                @sprintf("%.6f", hf.rmsd_bb), @sprintf("%.4f", hf.hb_frac),
                @sprintf("%.4f", hf.hel_frac), @sprintf("%.5f", hf.ree),
                @sprintf("%.4f", U_cur),
                @sprintf("%.3e", werr.max_doh), @sprintf("%.3e", dxh),
            ])

            if s % rama_stride == 0
                for r in 1:built.prot.n_ala
                    push!(rama_rows, [string(stage_id), string(r), @sprintf("%.2f", hf.phis[r]), @sprintf("%.2f", hf.psis[r])])
                end
            end

            # Midpoint GSD Checkpoint Restart Audit on `helix_4fs_hmr`!
            if c.do_ckpt && s == half_samples
                CUDA.synchronize()
                t_ck0 = time()
                ckpt_path = joinpath(outdir, "helix_4fs_hmr_ckpt.gsd")
                rm(ckpt_path; force=true)

                # Attach GSDWriter & prepare BEFORE snapshotting Stage 1 live GPU state so mesh matches identically
                st.step = step_cur
                w_ckpt = GSDWriter(ckpt_path; every=1, write_start=true, mode=:replace)
                sim.writers = Writer[w_ckpt]
                prepare!(sim)
                st = state(sim)
                SC.evaluate_forces_into_f!(st, true)
                U_s1_live = Float64(SC.total_potential_energy(st))
                snap_s1 = extract_state_snapshot(st)
                baro_rec_s1 = barostat_state_record(sim)
                elec_spec_s1 = st.electrostatics.spec
                elec_mesh_s1 = ES.solver_mesh(st.electrostatics)

                run!(sim, Stage(:helix_ckpt, steps=0; progress=false))
                sim.writers = Writer[]

                sys_gsd = ParticleSystem.from_gsd(ckpt_path; frame=-1)
                esp_gsd = electrostatics_from_gsd(ckpt_path; frame=-1)
                baro_rec_gsd = read_gsd_log(ckpt_path, "log/barostat/state"; frame=-1)
                @assert esp_gsd isa ESP && baro_rec_gsd !== nothing

                max_dr   = maximum(i -> maximum(abs.(Float64.(sys_gsd.positions[i]) .- Float64.(snap_s1.pos[i]))), eachindex(snap_s1.pos))
                max_dv   = maximum(i -> maximum(abs.(Float64.(sys_gsd.velocities[i]) .- Float64.(snap_s1.vel[i]))), eachindex(snap_s1.vel))
                max_dbox = maximum(abs.(Float64.(Tuple(sys_gsd.box)) .- collect(snap_s1.box)))
                max_dm   = maximum(abs.(Float64.(sys_gsd.masses) .- Float64.(Float32.(masses_use))))
                max_dq   = maximum(abs.(Float64.(sys_gsd.charges) .- Float64.(Float32.(built.charges))))
                max_dbaro = maximum(abs.(Float64.(baro_rec_gsd) .- Float64.(baro_rec_s1)))

                elec_match = (esp_gsd.real_cutoff == elec_spec_s1.real_cutoff) &&
                             (esp_gsd.mesh == elec_mesh_s1) &&
                             (esp_gsd.order == elec_spec_s1.window.order) &&
                             (esp_gsd.continuity === :c2) &&
                             isapprox(esp_gsd.split_shape, elec_spec_s1.split.shape; rtol=1e-12) &&
                             isapprox(esp_gsd.window_shape, elec_spec_s1.window.shape; rtol=1e-12)

                sys_s2 = ParticleSystem(
                    sys_gsd.positions;
                    velocities=sys_gsd.velocities,
                    box=sys_gsd.box,
                    types=sys_gsd.types,
                    typeids=sys_gsd.typeids,
                    masses=sys_gsd.masses,
                    charges=sys_gsd.charges,
                    topology=built.topo_md,
                )
                forces_s2 = make_helix_forces(rc, skin, built.exc4; esp_tol=esp_tol,
                                              esp_override=esp_gsd, for_minimization=false)
                sim_s2 = Simulation(
                    sys_s2; groups=Groups(allp), observables=[thermo], precision=:f32, seed=c.seed + 77,
                    integrator=Integrator(
                        dt=c.dt, scheme=BAOABFast(), forces=forces_s2,
                        methods=[Langevin(allp; friction_rate=xi_helix_prod, kT=kT)],
                        constraints=[rw_constr, cc_constr],
                        barostat=baro,
                    ),
                )
                prepare!(sim_s2)
                restore_barostat!(sim_s2, baro_rec_gsd)
                st2 = state(sim_s2)
                SC.evaluate_forces_into_f!(st2, true)
                U_s2_live = Float64(SC.total_potential_energy(st2))
                rel_dU_live = abs(U_s2_live - U_s1_live) / max(abs(U_s1_live), 1.0)

                @printf("       [GSD Restart Audit] dr=%.1e dv=%.1e dbox=%.1e dm=%.1e | elec_exact=%s | rel|ΔU|=%.2e\n",
                        max_dr, max_dv, max_dbox, max_dm, string(elec_match), rel_dU_live)

                push!(ckpt_rows, ["ckpt_step", string(step_cur)])
                push!(ckpt_rows, ["ckpt_time_ps", @sprintf("%.3f", t_ps)])
                push!(ckpt_rows, ["max_dr_nm", @sprintf("%.6e", max_dr)])
                push!(ckpt_rows, ["max_dv_nm_ps", @sprintf("%.6e", max_dv)])
                push!(ckpt_rows, ["max_dbox_nm", @sprintf("%.6e", max_dbox)])
                push!(ckpt_rows, ["max_dm_u", @sprintf("%.6e", max_dm)])
                push!(ckpt_rows, ["max_dq_e", @sprintf("%.6e", max_dq)])
                push!(ckpt_rows, ["max_dbaro", @sprintf("%.6e", max_dbaro)])
                push!(ckpt_rows, ["elec_exact_match", string(elec_match)])
                push!(ckpt_rows, ["U_stage1_live_kJ", @sprintf("%.6f", U_s1_live)])
                push!(ckpt_rows, ["U_stage2_live_kJ", @sprintf("%.6f", U_s2_live)])
                push!(ckpt_rows, ["rel_dU_live", @sprintf("%.6e", rel_dU_live)])

                sim = sim_s2
                st = st2
                spec = sim.lowlevel_integrator
                dtT = st.dt
                CUDA.synchronize()
                t_ckpt_overhead += time() - t_ck0
            end
        end

        CUDA.synchronize()
        elapsed = max(time() - t_start - t_ckpt_overhead, 1e-6)
        sps = prod_steps / elapsed
        ns_day = sps * c.dt * 86.4
        nans += count_nans(st)

        rmsd_st = block_stats(rmsd_vec; nblocks=nblocks)
        hb_st   = block_stats(hb_vec; nblocks=nblocks)
        hel_st  = block_stats(hel_vec; nblocks=nblocks)
        t_st    = block_stats(T_vec; nblocks=nblocks)
        rho_st  = block_stats(rho_vec; nblocks=nblocks)

        write_csv(
            joinpath(outdir, "helix_series_$(c.id).csv"),
            ["stage", "step", "time_ps", "T_K", "rho_gcm3", "L_nm", "rmsd_bb_nm",
             "hbond_frac", "helix_frac", "ree_nm", "U_pot_kJ", "max_dOH_nm", "max_dXH_nm"],
            series_rows,
        )
        write_csv(
            joinpath(outdir, "helix_rama_$(c.id).csv"),
            ["stage", "residue", "phi_deg", "psi_deg"],
            rama_rows,
        )

        valid_blks = [b for b in 1:nblocks if hb_blk_n[b] > 0]
        for k in 1:length(built.prot.native_hbonds)
            bvals = [hb_occ_blocks[k, b] / hb_blk_n[b] for b in valid_blks]
            m = mean(bvals)
            se = length(bvals) > 1 ? std(bvals) / sqrt(length(bvals)) : 0.0
            push!(hbond_rows, [c.id, string(k), @sprintf("%.6f", m), @sprintf("%.6f", se)])
        end

        @printf("       %-15s | RMSD=%.4f±%.4f nm | H-bond=%.1f%% | f_α=%.1f%% | ρ=%.4f g/cm³ | T=%.2f K | %.0f ns/d | dOH=%.1e dXH=%.1e | NaN=%d\n",
                c.id, rmsd_st.mean, rmsd_st.sem, 100.0 * hb_st.mean, 100.0 * hel_st.mean,
                rho_st.mean, t_st.mean, ns_day, max_doh, max_dxh, nans)

        push!(manifest_rows, [
            c.id, c.label, @sprintf("%.4f", c.dt), string(c.use_hmr),
            string(built.prot.n_prot), string(built.n_waters), string(built.n_atoms),
            string(length(built.h_cons)), string(built.prot.n_14_pairs),
            @sprintf("%.3e", built.hmr_mass_err),
            mesh_string(st.electrostatics), string(cfft_ok),
            string(prod_steps), @sprintf("%.4f", prod_ns),
            @sprintf("%.6f", rmsd_st.mean), @sprintf("%.6f", rmsd_st.sem),
            @sprintf("%.6f", hb_st.mean), @sprintf("%.6f", hb_st.sem),
            @sprintf("%.6f", hel_st.mean), @sprintf("%.6f", hel_st.sem),
            @sprintf("%.6f", rho_st.mean), @sprintf("%.6f", rho_st.sem),
            @sprintf("%.3f", t_st.mean), @sprintf("%.3f", t_st.sem),
            @sprintf("%.3e", max_doh), @sprintf("%.3e", max_dhh), @sprintf("%.3e", max_dxh),
            @sprintf("%.1f", sps), @sprintf("%.2f", ns_day), string(nans),
        ])
        warm_b_s += elapsed

        sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "helix_manifest.csv"),
        ["run_id", "label", "dt_ps", "use_hmr", "n_prot", "n_waters", "n_atoms",
         "n_hbond_constraints", "n_14_pairs", "hmr_mass_err_u", "elec_mesh", "compact_fft",
         "prod_steps", "prod_ns", "rmsd_mean_nm", "rmsd_sem_nm",
         "hbond_mean", "hbond_sem", "helix_mean", "helix_sem",
         "rho_mean_gcm3", "rho_sem_gcm3", "T_K_mean", "T_K_sem",
         "max_dOH_nm", "max_dHH_nm", "max_dXH_nm",
         "steps_per_s", "ns_per_day", "nan_count"],
        manifest_rows,
    )
    write_csv(
        joinpath(outdir, "helix_hbonds.csv"),
        ["run_id", "hbond_idx", "occ_mean", "occ_sem"],
        hbond_rows,
    )
    write_csv(
        joinpath(outdir, "helix_checkpoint_audit.csv"),
        ["key", "value"],
        ckpt_rows,
    )
    return warm_b_s
end

# ------------------------------------------------------------------------------
# Main Entrypoint
# ------------------------------------------------------------------------------
function main()
    t0 = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("========================================================================")
    println("Tutorial T14: Anisotropic Bilayer NPT + LJPME & 4 fs HMR Protein Stability")
    @printf("  Mode      : %s\n", fast ? "TUTORIAL_FAST (smoke)" : "PRODUCTION")
    println("  Output dir: ", outdir)
    println("========================================================================")

    warm_a = run_part_a!(outdir, fast)
    warm_b = run_part_b!(outdir, fast)

    elapsed = time() - t0
    warm_total = warm_a + warm_b
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "elapsed_seconds", "warm_prod_seconds", "warm_part_a_s", "warm_part_b_s"],
        [[fast ? "fast" : "production", @sprintf("%.2f", elapsed), @sprintf("%.2f", warm_total),
          @sprintf("%.2f", warm_a), @sprintf("%.2f", warm_b)]],
    )
    @printf("\nTutorial T14 run.jl finished in %.2f s total (warm GPU prod = %.2f s: Part A %.2f s, Part B %.2f s).\n",
            elapsed, warm_total, warm_a, warm_b)
end

main()
