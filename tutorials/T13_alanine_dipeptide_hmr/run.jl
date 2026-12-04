# Tutorial T13: Biomolecular Force Fields & 4 fs HMR —
#               Alanine Dipeptide Ramachandran Free Energy Landscape
# ======================================================================
# Showcases the complete ParticleDynamics v1.2.0 all-atom biomolecular
# Workflow stack with ZERO external files or downloads:
#   - Self-contained all-atom AMBER ff99SB-ILDN Alanine Dipeptide
#     (Ace–Ala–Nme, 22 atoms, verified L-chirality) solvated in explicit
#     TIP3P water (~560 waters, ~1,700 atoms; ~275 waters in TUTORIAL_FAST=1)
#   - Full typed bonded stack:
#       HarmonicBondForce, HarmonicAngleForce, PeriodicDihedralForce
#       (multi-term AMBER ff99SB φ/ψ/φ'/ψ'/ω/χ₁ Fourier series),
#       HarmonicImproperForce (planar amide C=O and N–H impropers)
#   - Explicit 1–2 / 1–3 exclusions (`exclusions=:topology`) + AMBER 1–4
#     nonbonded scaling (`coul_scale = 1/1.2`, `lj_scale = 0.5`) via 4-tuple
#     `scaled_pairs` on `ESP(continuity=:c2)` + `ClusterPairList(:fixed64)`
#     + `CompactFFT` + `tune_electrostatics`
#   - `minimize!(sim; method=FIRE(...))` initial clash relaxation
#   - `ConstraintClusters.extract_hbond_constraints` + `apply_hmr(m_H=3.024 u)`
#     + `HBondConstraints` (2 fs) / `ConstraintClusterSpec` (4 fs HMR)
#     + `RigidWaterConstraint(settle_mode=:df64)`
#   - `StochasticCellRescaling` (`DeviceCRescale`, 300 K, 1 bar NPT) density
#     equilibration followed by long `BAOABFast` NVT production
#   - Three quantitative GPU benchmarks:
#       1. 2 fs Standard vs 4 fs HMR stability, NVE drift (vs 4 fs no-HMR),
#          constraint precision, and ~1.7-2x wall-clock speedup
#       2. Solvated Ramachandran F(φ, ψ) free-energy landscape & basin
#          consistency between 2 fs Standard and 4 fs HMR
#       3. Unit-system invariance audit: GROMACS (nm / kJ·mol⁻¹ / ps / u)
#          vs AMBER/AKMA (Å / kcal·mol⁻¹ / AKMA / u) for single-point energies,
#          forces (Float64 & Float32), and matched NVE trajectory
#
# Reference literature:
#   1. Hopkins, Le Grand, Walker & Roitberg (2015), JCTC 11, 1864–1874
#   2. Hornak et al. (2006), Proteins 65, 712–725 (AMBER ff99SB)
#   3. Prada-Gracia et al. (2009), PLoS Comput. Biol. 5, e1000415
#   4. Vymetal & Vondrasek (2010), J. Phys. Chem. B 114, 5632–5642
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T13_alanine_dipeptide_hmr/run.jl
#   julia --project tutorials/T13_alanine_dipeptide_hmr/run.jl

using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, RigidWaterConstraints, ConstraintClusters
using CUDA
using LinearAlgebra
using Random
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Physical constants & consistent unit-system conversion descriptors
# ------------------------------------------------------------------

const NA_MOL          = 6.02214076e23
const KCAL_TO_KJ      = 4.184
const KB_GROMACS      = 0.00831446261815324    # kJ / (mol * K)
const KE_GROMACS      = 138.93545764498226     # kJ * nm / (mol * e^2)
const BAR_TO_GM       = 0.0602214076           # kJ / (mol * nm^3) per bar
const RHO_CONST       = 602.214076             # N_A * 1e-21 cm^3 / nm^3
const TEMP_K          = 300.0                  # K
const KT_GROMACS      = KB_GROMACS * TEMP_K    # 2.49433879 kJ/mol
const P_1BAR_GM       = 1.0 * BAR_TO_GM        # 0.0602214076 kJ/(mol*nm^3)
const KAPPA_WATER_GM  = 4.5e-5 / BAR_TO_GM     # nm^3 * mol / kJ

# Consistent dimensional scaling from GROMACS base units (nm, kJ/mol, u, ps)
# such that Newton's law F = m * d^2r/dt^2 holds identically without hidden constants.
struct UnitDef
    name::String
    sL::Float64   # r_u = sL * r_gm
    sE::Float64   # E_u = sE * E_gm
    sM::Float64   # m_u = sM * m_gm
end

# Derived multipliers from GROMACS units:
#   t_u = sL * sqrt(sM / sE) * t_gm
#   v_u = sqrt(sE / sM) * v_gm
#   F_u = (sE / sL) * F_gm
#   k_bond_u = (sE / sL^2) * k_bond_gm
#   k_ang_u  = sE * k_ang_gm
#   k_e_u    = (sE * sL) * k_e_gm
#   k_B_u    = sE * k_B_gm
s_time(u::UnitDef)  = u.sL * sqrt(u.sM / u.sE)
s_vel(u::UnitDef)   = sqrt(u.sE / u.sM)
s_force(u::UnitDef) = u.sE / u.sL
s_kbond(u::UnitDef) = u.sE / (u.sL * u.sL)
s_ke(u::UnitDef)    = u.sE * u.sL
s_kB(u::UnitDef)    = u.sE

const UNITS_GROMACS = UnitDef("GROMACS (nm, kJ/mol, ps, u)", 1.0, 1.0, 1.0)
# AMBER / AKMA units: Å, kcal/mol, u => 1 AKMA = 48.88821290839616 fs = 0.04888821290839616 ps
const UNITS_AMBER   = UnitDef("AMBER/AKMA (A, kcal/mol, AKMA, u)", 10.0, 1.0 / KCAL_TO_KJ, 1.0)

# TIP3P water constants (Jorgensen et al. 1983) in GROMACS units
const TIP3P_SIGMA_O = 0.315061             # nm
const TIP3P_EPS_O   = 0.636386             # kJ/mol
const TIP3P_QO      = -0.8340              # e
const TIP3P_QH      = +0.4170              # e
const TIP3P_OH      = 0.09572              # nm
const TIP3P_HH      = 0.15139006545247014  # nm (2 * 0.09572 * sin(104.52 deg / 2))
const MASS_O        = 15.9994              # u
const MASS_H        = 1.008                # u
const MASS_C        = 12.011               # u
const MASS_N        = 14.007               # u
const MASS_H2O      = MASS_O + 2.0 * MASS_H

# AMBER 1-4 scaling factors (1/SCEE, 1/SCNB)
const AMBER_14_COUL = 1.0 / 1.2            # 0.8333333333333334
const AMBER_14_LJ   = 0.5

# ------------------------------------------------------------------
# Geometry helpers (MIC, IUPAC dihedral, NeRF internal-coord builder)
# ------------------------------------------------------------------

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

@inline function mic_vec(a::SVector{3,Float64}, b::SVector{3,Float64}, L::NTuple{3,Float64})
    return SVector{3,Float64}(mic(a[1] - b[1], L[1]), mic(a[2] - b[2], L[2]), mic(a[3] - b[3], L[3]))
end

"""IUPAC signed dihedral angle φ ∈ (-π, π] of ordered quartet (r1, r2, r3, r4)."""
@inline function dihedral_rad(r1::SVector{3,Float64}, r2::SVector{3,Float64},
                              r3::SVector{3,Float64}, r4::SVector{3,Float64})
    b1 = r2 - r1
    b2 = r3 - r2
    b3 = r4 - r3
    n1 = cross(b1, b2)
    n2 = cross(b2, b3)
    return atan(norm(b2) * dot(b1, n2), dot(n1, n2))
end

@inline function dihedral_mic_deg(r1::SVector{3,Float64}, r2::SVector{3,Float64},
                                  r3::SVector{3,Float64}, r4::SVector{3,Float64},
                                  L::NTuple{3,Float64})
    b1 = mic_vec(r2, r1, L)
    b2 = mic_vec(r3, r2, L)
    b3 = mic_vec(r4, r3, L)
    n1 = cross(b1, b2)
    n2 = cross(b2, b3)
    return rad2deg(atan(norm(b2) * dot(b1, n2), dot(n1, n2)))
end

"""NeRF placement: place atom D at bond length `r` from C, angle `θ_deg` = ∠(B,C,D), IUPAC dihedral `φ_deg` = (A,B,C,D)."""
function place_atom(A::SVector{3,Float64}, B::SVector{3,Float64}, C::SVector{3,Float64},
                    r::Float64, theta_deg::Float64, phi_deg::Float64)
    b2 = normalize(C - B)
    b1 = B - A
    n_hat = normalize(cross(b1, b2))
    m_hat = cross(n_hat, b2)
    th = deg2rad(theta_deg)
    ph = deg2rad(phi_deg)
    return C + r * (-cos(th) * b2 + sin(th) * cos(ph) * m_hat + sin(th) * sin(ph) * n_hat)
end

# ------------------------------------------------------------------
# AMBER ff99SB-ILDN Alanine Dipeptide (Ace–Ala–Nme, 22 atoms)
# ------------------------------------------------------------------
# Exact Cornell et al. (1995) / Wang et al. (2000) / Hornak et al. (2006)
# ff99SB parameters (identical to ff99SB-ILDN for Alanine).
# Atom indices (1..22):
#   ACE:  1=HH31(HC), 2=CH3(CT), 3=HH32(HC), 4=HH33(HC), 5=C(C), 6=O(O)
#   ALA:  7=N(N), 8=H(H), 9=CA(CT), 10=HA(H1), 11=CB(CT),
#         12=HB1(HC), 13=HB2(HC), 14=HB3(HC), 15=C(C), 16=O(O)
#   NME:  17=N(N), 18=H(H), 19=CH3(CT), 20=HH31(H1), 21=HH32(H1), 22=HH33(H1)

const ALAD_ATOM_TYPES = Symbol[
    :HC, :CT, :HC, :HC, :C, :O,                       # 1..6   ACE
    :N,  :H,  :CT, :H1, :CT, :HC, :HC, :HC, :C, :O,   # 7..16  ALA
    :N,  :H,  :CT, :H1, :H1, :H1,                     # 17..22 NME
]

const ALAD_CHARGES = Float64[
    +0.1123, -0.3662, +0.1123, +0.1123, +0.5972, -0.5679,
    -0.4157, +0.2719, +0.0337, +0.0823, -0.1825, +0.0603, +0.0603, +0.0603, +0.5973, -0.5679,
    -0.4157, +0.2719, -0.1490, +0.0976, +0.0976, +0.0976,
]

const ALAD_MASSES_STD = Float64[
    MASS_H, MASS_C, MASS_H, MASS_H, MASS_C, MASS_O,
    MASS_N, MASS_H, MASS_C, MASS_H, MASS_C, MASS_H, MASS_H, MASS_H, MASS_C, MASS_O,
    MASS_N, MASS_H, MASS_C, MASS_H, MASS_H, MASS_H,
]

# Backbone dihedral index quartets (1-based)
const PHI_ATOMS    = (5, 7, 9, 15)    # C(Ace) - N(Ala) - CA(Ala) - C(Ala)
const PSI_ATOMS    = (7, 9, 15, 17)   # N(Ala) - CA(Ala) - C(Ala) - N(Nme)
const OMEGA1_ATOMS = (2, 5, 7, 9)     # CH3(Ace) - C(Ace) - N(Ala) - CA(Ala)
const OMEGA2_ATOMS = (9, 15, 17, 19)  # CA(Ala) - C(Ala) - N(Nme) - CH3(Nme)

# 9 particle types: TIP3P water (OW, HW) + 7 AMBER atom types
const ALL_TYPE_NAMES = Symbol[:OW, :HW, :CT, :C, :O, :N, :H, :H1, :HC]
const TYPE_ID_MAP = Dict(s => Int32(i) for (i, s) in enumerate(ALL_TYPE_NAMES))

# AMBER parm99 + TIP3P Lennard-Jones parameters in GROMACS units (nm, kJ/mol)
# sigma(nm) = 2^(-1/6) * 2 * (Rmin/2 [A]) * 0.1; eps(kJ/mol) = eps(kcal/mol) * 4.184
const LJ_SIGMA_GM = Float64[
    TIP3P_SIGMA_O,  # OW
    0.0,            # HW
    0.339967,       # CT  (Rmin/2 = 1.9080 A)
    0.339967,       # C   (Rmin/2 = 1.9080 A)
    0.295992,       # O   (Rmin/2 = 1.6612 A)
    0.325000,       # N   (Rmin/2 = 1.8240 A)
    0.106908,       # H   (Rmin/2 = 0.6000 A)
    0.247135,       # H1  (Rmin/2 = 1.3870 A)
    0.264953,       # HC  (Rmin/2 = 1.4870 A)
]

const LJ_EPS_GM = Float64[
    TIP3P_EPS_O,    # OW
    0.0,            # HW
    0.457730,       # CT  (0.1094 kcal/mol)
    0.359824,       # C   (0.0860 kcal/mol)
    0.878640,       # O   (0.2100 kcal/mol)
    0.711280,       # N   (0.1700 kcal/mol)
    0.065689,       # H   (0.0157 kcal/mol)
    0.065689,       # H1  (0.0157 kcal/mol)
    0.065689,       # HC  (0.0157 kcal/mol)
]

# AMBER parm99 bond parameters in GROMACS units: U = 0.5 * k * (r - r0)^2
# k_gm = 2 * K_amber[kcal/mol/A^2] * 4.184 * 100
const BOND_PARAMS_GM = Dict{Symbol,Tuple{Float64,Float64}}(
    :CT_C  => (265265.6, 0.1522),   # 317.0 kcal/mol/A^2, 1.522 A
    :C_O   => (476976.0, 0.1229),   # 570.0 kcal/mol/A^2, 1.229 A
    :C_N   => (410032.0, 0.1335),   # 490.0 kcal/mol/A^2, 1.335 A
    :N_CT  => (282001.6, 0.1449),   # 337.0 kcal/mol/A^2, 1.449 A
    :CT_CT => (259408.0, 0.1526),   # 310.0 kcal/mol/A^2, 1.526 A
    :CT_HC => (284512.0, 0.1090),   # 340.0 kcal/mol/A^2, 1.090 A
    :CT_H1 => (284512.0, 0.1090),   # 340.0 kcal/mol/A^2, 1.090 A
    :N_H   => (363171.2, 0.1010),   # 434.0 kcal/mol/A^2, 1.010 A
    # Temporary stiff water bonds used ONLY during unconstrained FIRE minimization
    :OW_HW => (450000.0, TIP3P_OH),
    :HW_HW => (450000.0, TIP3P_HH),
)

# All 21 covalent bonds of Ace-Ala-Nme: (i, j, bond_type)
const ALAD_ALL_BONDS = Tuple{Int32,Int32,Symbol}[
    # 9 heavy-heavy bonds
    (Int32(2),  Int32(5),  :CT_C),
    (Int32(5),  Int32(6),  :C_O),
    (Int32(5),  Int32(7),  :C_N),
    (Int32(7),  Int32(9),  :N_CT),
    (Int32(9),  Int32(11), :CT_CT),
    (Int32(9),  Int32(15), :CT_C),
    (Int32(15), Int32(16), :C_O),
    (Int32(15), Int32(17), :C_N),
    (Int32(17), Int32(19), :N_CT),
    # 12 X-H bonds (3x CH3 methyl stars + 3x single X-H stars)
    (Int32(2),  Int32(1),  :CT_HC),
    (Int32(2),  Int32(3),  :CT_HC),
    (Int32(2),  Int32(4),  :CT_HC),
    (Int32(7),  Int32(8),  :N_H),
    (Int32(9),  Int32(10), :CT_H1),
    (Int32(11), Int32(12), :CT_HC),
    (Int32(11), Int32(13), :CT_HC),
    (Int32(11), Int32(14), :CT_HC),
    (Int32(17), Int32(18), :N_H),
    (Int32(19), Int32(20), :CT_H1),
    (Int32(19), Int32(21), :CT_H1),
    (Int32(19), Int32(22), :CT_H1),
]

# AMBER parm99 angle parameters in GROMACS units: U = 0.5 * k * (theta - theta0)^2
# k_gm = 2 * K_amber[kcal/mol/rad^2] * 4.184
const ANGLE_PARAMS_GM = Dict{Symbol,Tuple{Float64,Float64}}(
    :HC_CT_HC => (292.880, deg2rad(109.50)),
    :H1_CT_H1 => (292.880, deg2rad(109.50)),
    :HC_CT_C  => (418.400, deg2rad(109.50)),
    :H1_CT_C  => (418.400, deg2rad(109.50)),
    :HC_CT_CT => (418.400, deg2rad(109.50)),
    :H1_CT_CT => (418.400, deg2rad(109.50)),
    :H1_CT_N  => (418.400, deg2rad(109.50)),
    :CT_C_O   => (669.440, deg2rad(120.40)),
    :CT_C_N   => (585.760, deg2rad(116.60)),
    :O_C_N    => (669.440, deg2rad(122.90)),
    :C_N_H    => (418.400, deg2rad(120.00)),
    :C_N_CT   => (418.400, deg2rad(121.90)),
    :H_N_CT   => (418.400, deg2rad(118.04)),
    :N_CT_CT  => (669.440, deg2rad(109.70)),
    :N_CT_C   => (527.184, deg2rad(110.10)),
    :CT_CT_C  => (527.184, deg2rad(111.10)),
)

# AMBER ff99SB proper dihedral Fourier series in GROMACS units:
# U = sum_m k_m * [1 + cos(n_m * phi - phase_m)]
const DIHEDRAL_PARAMS_GM = Dict{Symbol,NamedTuple{(:k, :n, :phase),Tuple{Vector{Float64},Vector{Int},Vector{Float64}}}}(
    # ff99SB backbone phi (C-N-CT-C): 0.42 (n=3, 0 deg) + 0.27 (n=2, 0 deg) kcal/mol
    :phi        => (k=[1.75728, 1.12968],          n=[3, 2],    phase=[0.0, 0.0]),
    # ff99SB backbone psi (N-CT-C-N): 0.55 (n=3), 1.58 (n=2), 0.45 (n=1) all 180 deg kcal/mol
    :psi        => (k=[2.30120, 6.61072, 1.88280], n=[3, 2, 1], phase=[pi, pi, pi]),
    # ff99SB backbone phi' (CT-CT-N-C): 0.40 (n=3), 2.00 (n=2), 2.00 (n=1) all 0 deg kcal/mol
    :phi_p      => (k=[1.67360, 8.36800, 8.36800], n=[3, 2, 1], phase=[0.0, 0.0, 0.0]),
    # ff99SB backbone psi' (CT-CT-C-N): 0.40 (n=3), 0.20 (n=2), 0.20 (n=1) all 0 deg kcal/mol
    :psi_p      => (k=[1.67360, 0.83680, 0.83680], n=[3, 2, 1], phase=[0.0, 0.0, 0.0]),
    # Peptide amide H-N-C-O: 2.50 (n=2, 180 deg) + 2.00 (n=1, 0 deg) kcal/mol (favors trans!)
    :omega_hnco => (k=[10.46000, 8.36800],         n=[2, 1],    phase=[pi, 0.0]),
    # Remaining peptide X-C-N-X quartets: 10.0/4 = 2.50 (n=2, 180 deg) kcal/mol
    :omega_xcnx => (k=[10.46000],                  n=[2],       phase=[pi]),
    # Carbonyl-aliphatic H1/HC-CT-C-O: 0.80 (n=1, 0 deg) + 0.08 (n=3, 180 deg) kcal/mol
    :h_ct_c_o   => (k=[3.34720, 0.33472],          n=[1, 3],    phase=[0.0, pi]),
    # Side-chain methyl H1-CT-CT-HC: 0.15 (n=3, 0 deg) kcal/mol
    :chi1_h1    => (k=[0.62760],                   n=[3],       phase=[0.0]),
    # Side-chain methyl X-CT-CT-X: 1.40/9 = 0.155556 (n=3, 0 deg) kcal/mol
    :chi1_x     => (k=[0.6508444444444444],        n=[3],       phase=[0.0]),
)

# Planar amide HarmonicImproperForce parameters in GROMACS units:
# U = 0.5 * k * wrap(chi - pi)^2, matching AMBER K_imp*(1 - cos(2*chi)) ~ 2*K_imp*(chi - pi)^2 => k = 4*K_imp
# Order (i, j, central, l) has chi0 = pi at exact sp2 planarity.
const IMPROPER_PARAMS_GM = Dict{Symbol,Tuple{Float64,Float64}}(
    :imp_C => (4.0 * 10.5 * KCAL_TO_KJ, pi),   # 175.728 kJ/(mol*rad^2) on carbonyl C=O
    :imp_N => (4.0 *  1.1 * KCAL_TO_KJ, pi),   #  18.4096 kJ/(mol*rad^2) on amide N-H
)

const ALAD_IMPROPERS = Tuple{NTuple{4,Int32},Symbol}[
    ((Int32(2),  Int32(7),  Int32(5),  Int32(6)),  :imp_C),   # ACE C=O planarity (CH3, N_Ala, C_Ace, O_Ace)
    ((Int32(5),  Int32(9),  Int32(7),  Int32(8)),  :imp_N),   # ALA N-H planarity (C_Ace, CA_Ala, N_Ala, H_Ala)
    ((Int32(9),  Int32(17), Int32(15), Int32(16)), :imp_C),   # ALA C=O planarity (CA_Ala, N_Nme, C_Ala, O_Ala)
    ((Int32(15), Int32(19), Int32(17), Int32(18)), :imp_N),   # NME N-H planarity (C_Ala, CH3_Nme, N_Nme, H_Nme)
]

function _lookup_angle_type(ta::Symbol, tb::Symbol, tc::Symbol)
    k1 = Symbol(ta, :_, tb, :_, tc)
    haskey(ANGLE_PARAMS_GM, k1) && return k1
    k2 = Symbol(tc, :_, tb, :_, ta)
    haskey(ANGLE_PARAMS_GM, k2) && return k2
    error("Unknown AMBER angle type: $(ta)-$(tb)-$(tc)")
end

function _lookup_dihedral_type(ta::Symbol, tb::Symbol, tc::Symbol, td::Symbol)
    fwd = (ta, tb, tc, td)
    rev = (td, tc, tb, ta)
    if fwd == (:C, :N, :CT, :C) || rev == (:C, :N, :CT, :C)
        return :phi
    elseif fwd == (:N, :CT, :C, :N) || rev == (:N, :CT, :C, :N)
        return :psi
    elseif fwd == (:CT, :CT, :N, :C) || rev == (:CT, :CT, :N, :C)
        return :phi_p
    elseif fwd == (:CT, :CT, :C, :N) || rev == (:CT, :CT, :C, :N)
        return :psi_p
    elseif fwd == (:H, :N, :C, :O) || rev == (:H, :N, :C, :O)
        return :omega_hnco
    elseif (tb == :C && tc == :N) || (tb == :N && tc == :C)
        return :omega_xcnx
    elseif fwd == (:HC, :CT, :C, :O) || rev == (:HC, :CT, :C, :O) ||
           fwd == (:H1, :CT, :C, :O) || rev == (:H1, :CT, :C, :O)
        return :h_ct_c_o
    elseif fwd == (:H1, :CT, :CT, :HC) || rev == (:H1, :CT, :CT, :HC)
        return :chi1_h1
    elseif tb == :CT && tc == :CT
        return :chi1_x
    else
        return nothing   # zero barrier in AMBER ff99SB (X-C-CT-X, X-CT-N-X)
    end
end

"""Generate all valence angles, non-zero proper dihedrals, 1-2/1-3 exclusions, and 1-4 pairs from ALAD_ALL_BONDS."""
function build_alad_topology_tables()
    n = 22
    adj = [Int32[] for _ in 1:n]
    for (i, j, _) in ALAD_ALL_BONDS
        push!(adj[i], j)
        push!(adj[j], i)
    end
    for v in 1:n; sort!(adj[v]); end

    # All 36 unique valence angles (i < k around central vertex j)
    angles = NTuple{3,Int32}[]
    angle_types = Symbol[]
    for j in Int32(1):Int32(n)
        nbrs = adj[j]
        for a in 1:length(nbrs), b in (a + 1):length(nbrs)
            i = nbrs[a]; k = nbrs[b]
            push!(angles, (i, j, k))
            push!(angle_types, _lookup_angle_type(ALAD_ATOM_TYPES[i], ALAD_ATOM_TYPES[j], ALAD_ATOM_TYPES[k]))
        end
    end

    # All proper dihedrals along each central bond (j < k)
    dihedrals = NTuple{4,Int32}[]
    dihedral_types = Symbol[]
    for (j0, k0, _) in ALAD_ALL_BONDS
        j, k = j0 < k0 ? (j0, k0) : (k0, j0)
        for i in adj[j]
            i == k && continue
            for l in adj[k]
                (l == j || l == i) && continue
                dt = _lookup_dihedral_type(ALAD_ATOM_TYPES[i], ALAD_ATOM_TYPES[j],
                                           ALAD_ATOM_TYPES[k], ALAD_ATOM_TYPES[l])
                dt === nothing && continue
                push!(dihedrals, (i, j, k, l))
                push!(dihedral_types, dt)
            end
        end
    end

    # Exact covalent graph shortest-path distances (BFS) for 1-2, 1-3, 1-4 pairs
    pairs_12 = Tuple{Int32,Int32}[]
    pairs_13 = Tuple{Int32,Int32}[]
    pairs_14 = Tuple{Int32,Int32}[]
    for src in Int32(1):Int32(n)
        dist = fill(-1, n)
        dist[src] = 0
        q = Int32[src]
        head = 1
        while head <= length(q)
            u = q[head]; head += 1
            dist[u] >= 3 && continue
            for v in adj[u]
                if dist[v] < 0
                    dist[v] = dist[u] + 1
                    push!(q, v)
                end
            end
        end
        for dst in (src + Int32(1)):Int32(n)
            if dist[dst] == 1
                push!(pairs_12, (src, dst))
            elseif dist[dst] == 2
                push!(pairs_13, (src, dst))
            elseif dist[dst] == 3
                push!(pairs_14, (src, dst))
            end
        end
    end

    @assert length(pairs_12) == 21 "Expected 21 1-2 pairs, got $(length(pairs_12))"
    @assert length(angles)   == 36 "Expected 36 angles, got $(length(angles))"
    @assert length(pairs_13) == 36 "Expected 36 1-3 pairs, got $(length(pairs_13))"
    @assert length(pairs_14) == 41 "Expected 41 1-4 pairs, got $(length(pairs_14))"

    return (; angles, angle_types, dihedrals, dihedral_types, pairs_12, pairs_13, pairs_14)
end

"""Build exact 3D coordinates of L-Alanine Dipeptide (Ace–Ala–Nme, 22 atoms) in nm via NeRF."""
function build_alad_coords(; phi_deg::Float64=-75.0, psi_deg::Float64=145.0,
                           omega1_deg::Float64=180.0, omega2_deg::Float64=180.0)
    r = Vector{SVector{3,Float64}}(undef, 22)

    r_CC  = 0.1522; r_CO = 0.1229; r_CN = 0.1335; r_NCa = 0.1449
    r_CaCb = 0.1526; r_CH = 0.1090; r_NH = 0.1010

    # Anchor ACE backbone in xy-plane
    r[2] = SVector(0.0, 0.0, 0.0)                                      # CH3(Ace)
    r[5] = SVector(r_CC, 0.0, 0.0)                                     # C(Ace)
    th_ccn = deg2rad(116.60)
    r[7] = r[5] + SVector(-r_CN * cos(th_ccn), r_CN * sin(th_ccn), 0.0) # N(Ala)

    # O(Ace) trans to N(Ala) in plane (improper = 180 deg)
    r[6] = place_atom(r[7], r[2], r[5], r_CO, 120.40, 180.0)
    # Wait: place_atom(N, CH3, C, r_CO, 120.40, 180.0) puts O opposite to N across CH3-C!
    # Verify angle O-C-N ~ 123.0 deg and O-C-CH3 = 120.4 deg.

    # ACE methyl hydrogens staggered relative to O(Ace)
    r[1] = place_atom(r[6], r[5], r[2], r_CH, 109.50,  60.0)
    r[3] = place_atom(r[6], r[5], r[2], r_CH, 109.50, 180.0)
    r[4] = place_atom(r[6], r[5], r[2], r_CH, 109.50, -60.0)

    # ALA backbone: CA(9) via omega1 = (CH3, C, N, CA), H(8) planar opposite CA
    r[9] = place_atom(r[2], r[5], r[7], r_NCa, 121.90, omega1_deg)
    r[8] = place_atom(r[2], r[5], r[7], r_NH,  120.00, omega1_deg - 180.0)

    # C(Ala) via phi = (C_Ace, N_Ala, CA_Ala, C_Ala)
    r[15] = place_atom(r[5], r[7], r[9], r_CC, 110.10, phi_deg)

    # L-Alanine chirality: CB(11) at phi' = phi - 120 deg, HA(10) at phi + 120 deg
    r[11] = place_atom(r[5], r[7], r[9], r_CaCb, 109.70, phi_deg - 120.0)
    r[10] = place_atom(r[5], r[7], r[9], r_CH,   109.50, phi_deg + 120.0)

    # ALA CB methyl hydrogens (staggered relative to N_Ala)
    r[12] = place_atom(r[7], r[9], r[11], r_CH, 109.50,  60.0)
    r[13] = place_atom(r[7], r[9], r[11], r_CH, 109.50, 180.0)
    r[14] = place_atom(r[7], r[9], r[11], r_CH, 109.50, -60.0)

    # N(Nme) via psi = (N_Ala, CA_Ala, C_Ala, N_Nme); O(Ala) planar opposite N(Nme)
    r[17] = place_atom(r[7], r[9], r[15], r_CN, 116.60, psi_deg)
    r[16] = place_atom(r[7], r[9], r[15], r_CO, 120.40, psi_deg - 180.0)

    # CH3(Nme) via omega2 = (CA_Ala, C_Ala, N_Nme, CH3_Nme); H(Nme) planar opposite CH3(Nme)
    r[19] = place_atom(r[9], r[15], r[17], r_NCa, 121.90, omega2_deg)
    r[18] = place_atom(r[9], r[15], r[17], r_NH,  120.00, omega2_deg - 180.0)

    # NME methyl hydrogens (staggered relative to C_Ala)
    r[20] = place_atom(r[15], r[17], r[19], r_CH, 109.50,  60.0)
    r[21] = place_atom(r[15], r[17], r[19], r_CH, 109.50, 180.0)
    r[22] = place_atom(r[15], r[17], r[19], r_CH, 109.50, -60.0)

    # Center peptide COM at the origin
    mtot = sum(ALAD_MASSES_STD)
    com = sum(ALAD_MASSES_STD[i] * r[i] for i in 1:22) / mtot
    r = [p - com for p in r]

    # Strict geometric & stereochemical verification
    chiral = dot(r[11] - r[9], cross(r[7] - r[9], r[15] - r[9]))
    @assert chiral > 0.0 "Chirality error: expected L-Alanine (chiral > 0), got $(chiral)"
    phi_chk = rad2deg(dihedral_rad(r[PHI_ATOMS[1]], r[PHI_ATOMS[2]], r[PHI_ATOMS[3]], r[PHI_ATOMS[4]]))
    psi_chk = rad2deg(dihedral_rad(r[PSI_ATOMS[1]], r[PSI_ATOMS[2]], r[PSI_ATOMS[3]], r[PSI_ATOMS[4]]))
    om1_chk = rad2deg(dihedral_rad(r[OMEGA1_ATOMS[1]], r[OMEGA1_ATOMS[2]], r[OMEGA1_ATOMS[3]], r[OMEGA1_ATOMS[4]]))
    om2_chk = rad2deg(dihedral_rad(r[OMEGA2_ATOMS[1]], r[OMEGA2_ATOMS[2]], r[OMEGA2_ATOMS[3]], r[OMEGA2_ATOMS[4]]))
    @assert abs(mod(phi_chk - phi_deg + 180.0, 360.0) - 180.0) < 1e-6 "phi mismatch: $phi_chk"
    @assert abs(mod(psi_chk - psi_deg + 180.0, 360.0) - 180.0) < 1e-6 "psi mismatch: $psi_chk"
    @assert abs(abs(om1_chk) - 180.0) < 1e-6 "omega1 mismatch: $om1_chk"
    @assert abs(abs(om2_chk) - 180.0) < 1e-6 "omega2 mismatch: $om2_chk"
    for (i, j, bt) in ALAD_ALL_BONDS
        _, r0 = BOND_PARAMS_GM[bt]
        @assert abs(norm(r[j] - r[i]) - r0) < 1e-10 "Bond ($i,$j) length mismatch"
    end
    for ((a, b, c, d), _) in ALAD_IMPROPERS
        chi = rad2deg(dihedral_rad(r[a], r[b], r[c], r[d]))
        @assert abs(abs(chi) - 180.0) < 1.0 "Improper ($a,$b,$c,$d) non-planar: $chi deg"
    end
    return r
end

"""Re-project all TIP3P water molecules onto exact (oh, hh) geometry while keeping O position and orientation."""
function reproject_waters!(pos::Vector{SVector{3,Float64}}, triples::Vector{NTuple{3,Int32}},
                           L::NTuple{3,Float64}, oh::Float64, hh::Float64)
    half_th = asin(hh / (2.0 * oh))
    c_h = cos(half_th)
    s_h = sin(half_th)
    for (io, ih1, ih2) in triples
        ro = pos[io]
        v1 = mic_vec(pos[ih1], ro, L)
        v2 = mic_vec(pos[ih2], ro, L)
        bis = normalize(normalize(v1) + normalize(v2))
        perp = normalize(v1 - dot(v1, bis) * bis)
        h1 = ro + oh * (c_h * bis + s_h * perp)
        h2 = ro + oh * (c_h * bis - s_h * perp)
        pos[ih1] = SVector{3,Float64}(mic(h1[1], L[1]), mic(h1[2], L[2]), mic(h1[3], L[3]))
        pos[ih2] = SVector{3,Float64}(mic(h2[1], L[1]), mic(h2[2], L[2]), mic(h2[3], L[3]))
    end
    return pos
end

# ------------------------------------------------------------------
# Solvated System & Force-Field Assembly (Arbitrary Consistent Units)
# ------------------------------------------------------------------

"""Build initial solvated Ace–Ala–Nme + TIP3P coordinates in GROMACS units (nm)."""
function build_initial_solvated_coords(; grid_dims::NTuple{3,Int}=(8, 8, 9),
                                       L0::Float64=2.62,
                                       clash_cutoff::Float64=0.26,
                                       seed::UInt64=UInt64(1301))
    rng = MersenneTwister(seed)
    pep_pos = build_alad_coords(; phi_deg=-75.0, psi_deg=145.0)
    pos = copy(pep_pos)
    water_triples = NTuple{3,Int32}[]

    nx, ny, nz = grid_dims
    ax, ay, az = L0 / nx, L0 / ny, L0 / nz
    theta_w = 2.0 * asin(TIP3P_HH / (2.0 * TIP3P_OH))
    c_th = cos(theta_w); s_th = sin(theta_w)
    r2_cut = clash_cutoff * clash_cutoff

    for ix in 0:(nx - 1), iy in 0:(ny - 1), iz in 0:(nz - 1)
        ox = -0.5 * L0 + (ix + 0.5) * ax + 0.015 * ax * (2.0 * rand(rng) - 1.0)
        oy = -0.5 * L0 + (iy + 0.5) * ay + 0.015 * ay * (2.0 * rand(rng) - 1.0)
        oz = -0.5 * L0 + (iz + 0.5) * az + 0.015 * az * (2.0 * rand(rng) - 1.0)
        op = SVector{3,Float64}(ox, oy, oz)

        # Reject waters overlapping any peptide atom
        clash = false
        for s in 1:22
            d = mic_vec(op, pep_pos[s], (L0, L0, L0))
            if dot(d, d) < r2_cut
                clash = true
                break
            end
        end
        clash && continue

        u = normalize(SVector{3,Float64}(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector{3,Float64}(randn(rng), randn(rng), randn(rng))))
        h1 = op + TIP3P_OH * u
        h2 = op + TIP3P_OH * (c_th * u + s_th * p)

        io = Int32(length(pos) + 1)
        ih1 = io + Int32(1)
        ih2 = io + Int32(2)
        push!(pos, SVector(mic(op[1], L0), mic(op[2], L0), mic(op[3], L0)))
        push!(pos, SVector(mic(h1[1], L0), mic(h1[2], L0), mic(h1[3], L0)))
        push!(pos, SVector(mic(h2[1], L0), mic(h2[2], L0), mic(h2[3], L0)))
        push!(water_triples, (io, ih1, ih2))
    end

    return (; positions_gm=pos, box_gm=(L0, L0, L0), water_triples, n_mol=length(water_triples))
end

"""
Assemble complete `ParticleSystem`, force list, constraints, and metadata in ANY consistent `UnitDef`.
When `for_minimization=true`, all peptide X–H and water O–H/H–H bonds are included as stiff harmonic
bonds so unconstrained `FIRE` `minimize!` relaxes clashes cleanly before constraints are attached.
"""
function assemble_solvated_alad(positions_gm::Vector{SVector{3,Float64}},
                                box_gm::NTuple{3,Float64},
                                water_triples::Vector{NTuple{3,Int32}};
                                velocities_gm::Union{Nothing,Vector{SVector{3,Float64}}}=nothing,
                                u::UnitDef=UNITS_GROMACS,
                                hmr::Bool=false,
                                hmr_mass_u::Float64=3.024,
                                for_minimization::Bool=false,
                                keep_xh_in_topology::Bool=false,
                                rc_gm::Float64=0.90,
                                skin_gm::Float64=0.12,
                                esp_mesh::Union{Nothing,NTuple{3,Int}}=nothing,
                                esp_order::Union{Nothing,Int}=nothing,
                                esp_tolerance::Float64=5e-4,
                                esp_split_shape::Union{Nothing,Float64}=nothing,
                                esp_window_shape::Union{Nothing,Float64}=nothing,
                                force_accumulation::Symbol=:fixed64,
                                seed::UInt64=UInt64(42))
    n_mol = length(water_triples)
    N = 22 + 3 * n_mol
    @assert length(positions_gm) == N

    topo_tab = build_alad_topology_tables()

    # Per-atom types, charges, and standard masses (in u)
    typeids = Vector{Int32}(undef, N)
    charges = Vector{Float64}(undef, N)
    masses_std = Vector{Float64}(undef, N)
    for i in 1:22
        typeids[i] = TYPE_ID_MAP[ALAD_ATOM_TYPES[i]]
        charges[i] = ALAD_CHARGES[i]
        masses_std[i] = ALAD_MASSES_STD[i]
    end
    water_atom_ids = Int32[]
    sizehint!(water_atom_ids, 3 * n_mol)
    for (io, ih1, ih2) in water_triples
        typeids[io] = TYPE_ID_MAP[:OW]; charges[io] = TIP3P_QO; masses_std[io] = MASS_O
        typeids[ih1] = TYPE_ID_MAP[:HW]; charges[ih1] = TIP3P_QH; masses_std[ih1] = MASS_H
        typeids[ih2] = TYPE_ID_MAP[:HW]; charges[ih2] = TIP3P_QH; masses_std[ih2] = MASS_H
        push!(water_atom_ids, io, ih1, ih2)
    end
    @assert abs(sum(charges)) < 1e-12 "Net system charge must be zero, got $(sum(charges))"

    # Extract 12 peptide X-H constraints using ConstraintClusters.extract_hbond_constraints
    # Bond 4-tuple format expected by extract_hbond_constraints: (i, j, k_gm, r0_gm)
    all_pep_bonds_4 = [(b[1], b[2], BOND_PARAMS_GM[b[3]][1], BOND_PARAMS_GM[b[3]][2], b[3])
                       for b in ALAD_ALL_BONDS]
    h_constraints_gm, heavy_bonds_5 = ConstraintClusters.extract_hbond_constraints(
        all_pep_bonds_4, masses_std; h_mass_cutoff=2.0, exclude_atoms=water_atom_ids)
    @assert length(h_constraints_gm) == 12 "Expected 12 peptide X-H constraints, got $(length(h_constraints_gm))"
    @assert length(heavy_bonds_5) == 9 "Expected 9 heavy-heavy peptide bonds, got $(length(heavy_bonds_5))"

    # Apply Hydrogen Mass Repartitioning (solute hydrogens only; rigid waters excluded)
    masses_u = if hmr
        m_hmr = ConstraintClusters.apply_hmr(masses_std, h_constraints_gm;
                                             hydrogen_mass=hmr_mass_u,
                                             h_mass_cutoff=2.0,
                                             exclude_atoms=water_atom_ids)
        @assert isapprox(sum(m_hmr), sum(masses_std); rtol=1e-14) "HMR must conserve total mass!"
        @assert isapprox(sum(m_hmr[1:22]), sum(masses_std[1:22]); rtol=1e-14) "HMR must conserve peptide mass!"
        m_hmr
    else
        copy(masses_std)
    end

    # Convert positions, velocities, box, masses to target UnitDef
    sL = u.sL; sE = u.sE; sM = u.sM; sV = s_vel(u); sKb = s_kbond(u)
    positions_u = [SVector{3,Float64}(sL * p[1], sL * p[2], sL * p[3]) for p in positions_gm]
    box_u = (sL * box_gm[1], sL * box_gm[2], sL * box_gm[3])
    masses_out = masses_u .* sM

    velocities_u = if velocities_gm !== nothing
        [SVector{3,Float64}(sV * v[1], sV * v[2], sV * v[3]) for v in velocities_gm]
    else
        rng = MersenneTwister(seed)
        kT_u = (KB_GROMACS * s_kB(u)) * TEMP_K
        vx = randn(rng, N) .* sqrt.(kT_u ./ masses_out)
        vy = randn(rng, N) .* sqrt.(kT_u ./ masses_out)
        vz = randn(rng, N) .* sqrt.(kT_u ./ masses_out)
        mtot = sum(masses_out)
        vx .-= sum(masses_out .* vx) / mtot
        vy .-= sum(masses_out .* vy) / mtot
        vz .-= sum(masses_out .* vz) / mtot
        [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in 1:N]
    end

    # Topology bonds:
    #   - minimization: all 21 peptide bonds + 3*n_mol stiff water bonds
    #   - keep_xh_in_topology (for HBondConstraints auto-detection): all 21 peptide bonds
    #   - standard constrained dynamics: 9 heavy-heavy bonds (X-H handled by ConstraintClusterSpec)
    topo_bonds = Tuple{Int32,Int32}[]
    topo_bond_types = Symbol[]
    if for_minimization
        for (i, j, bt) in ALAD_ALL_BONDS
            push!(topo_bonds, (i, j)); push!(topo_bond_types, bt)
        end
        for (io, ih1, ih2) in water_triples
            push!(topo_bonds, (io, ih1)); push!(topo_bond_types, :OW_HW)
            push!(topo_bonds, (io, ih2)); push!(topo_bond_types, :OW_HW)
            push!(topo_bonds, (ih1, ih2)); push!(topo_bond_types, :HW_HW)
        end
    elseif keep_xh_in_topology
        for (i, j, bt) in ALAD_ALL_BONDS
            push!(topo_bonds, (i, j)); push!(topo_bond_types, bt)
        end
    else
        for b in heavy_bonds_5
            push!(topo_bonds, (b[1], b[2])); push!(topo_bond_types, b[5])
        end
    end

    # Exclusions & 1-4 scaled pairs:
    #   - topology.exclusions: all water intramolecular pairs + peptide 1-2 & 1-3 pairs
    #   - ESP scaled_pairs (4-tuples):
    #       peptide 1-2 & 1-3 -> (i, j, 0.0, 0.0) (zero BOTH Coulomb and LJ!)
    #       peptide 1-4       -> (i, j, 1/1.2, 0.5) (exact AMBER 1-4 Coulomb & LJ scaling!)
    exclusions = Tuple{Int32,Int32}[]
    sizehint!(exclusions, 3 * n_mol + length(topo_tab.pairs_12) + length(topo_tab.pairs_13))
    for (io, ih1, ih2) in water_triples
        push!(exclusions, (io, ih1), (io, ih2), (ih1, ih2))
    end
    for p in topo_tab.pairs_12; push!(exclusions, p); end
    for p in topo_tab.pairs_13; push!(exclusions, p); end

    scaled_pairs = Tuple{Int32,Int32,Float64,Float64}[]
    for (i, j) in topo_tab.pairs_12
        push!(scaled_pairs, (i, j, 0.0, 0.0))
    end
    for (i, j) in topo_tab.pairs_13
        push!(scaled_pairs, (i, j, 0.0, 0.0))
    end
    for (i, j) in topo_tab.pairs_14
        push!(scaled_pairs, (i, j, AMBER_14_COUL, AMBER_14_LJ))
    end

    molecules = Vector{Vector{Int32}}(undef, 1 + n_mol)
    molecules[1] = collect(Int32(1):Int32(22))
    for (m, (io, ih1, ih2)) in enumerate(water_triples)
        molecules[1 + m] = Int32[io, ih1, ih2]
    end

    impropers = [imp[1] for imp in ALAD_IMPROPERS]
    improper_types = [imp[2] for imp in ALAD_IMPROPERS]

    topology = Topology(
        bonds=topo_bonds,
        bond_types=topo_bond_types,
        angles=topo_tab.angles,
        angle_types=topo_tab.angle_types,
        dihedrals=topo_tab.dihedrals,
        dihedral_types=topo_tab.dihedral_types,
        impropers=impropers,
        improper_types=improper_types,
        exclusions=exclusions,
        molecules=molecules,
    )

    system = ParticleSystem(
        positions_u;
        box=PeriodicBox(box_u),
        types=ALL_TYPE_NAMES,
        typeids=typeids,
        masses=masses_out,
        charges=charges,
        velocities=velocities_u,
        topology=topology,
    )

    # Assemble Workflow forces in target UnitDef
    rc_u = rc_gm * sL
    skin_u = skin_gm * sL
    sig_u = LJ_SIGMA_GM .* sL
    eps_u = LJ_EPS_GM .* sE
    rc_vec_u = [LJ_EPS_GM[k] > 0.0 ? rc_u : 0.0 for k in eachindex(ALL_TYPE_NAMES)]

    pair_tbl = PairTable(sigma=sig_u, epsilon=eps_u, cutoff=rc_vec_u, type_names=ALL_TYPE_NAMES)
    lj_force = LennardJones(
        pair_table=pair_tbl,
        pairs=:neighborlist,
        vdw_modifier=:potential_shift,
        neighborlist=ClusterPairList(buffer=skin_u, force_accumulation=force_accumulation),
    )

    esp_force = ESP(
        coulomb_prefactor=KE_GROMACS * s_ke(u),
        real_cutoff=rc_u,
        tolerance=esp_tolerance,
        split_shape=esp_split_shape,
        window_shape=esp_window_shape,
        order=esp_order,
        continuity=:c2,
        mesh=esp_mesh,
        net_charge=:error,
        boundary=:tin_foil,
        exclusions=:topology,
        scaled_pairs=scaled_pairs,
    )

    forces = Force[lj_force, esp_force]
    for bt in unique(topo_bond_types)
        k_gm, r0_gm = BOND_PARAMS_GM[bt]
        push!(forces, HarmonicBondForce(k=k_gm * sKb, r0=r0_gm * sL, type=bt))
    end
    for at in unique(topo_tab.angle_types)
        k_gm, th0 = ANGLE_PARAMS_GM[at]
        push!(forces, HarmonicAngleForce(k=k_gm * sE, theta0=th0, type=at))
    end
    for dt_sym in unique(topo_tab.dihedral_types)
        dp = DIHEDRAL_PARAMS_GM[dt_sym]
        push!(forces, PeriodicDihedralForce(k=dp.k .* sE, n=dp.n, phase=dp.phase, type=dt_sym))
    end
    for it in unique(improper_types)
        k_gm, chi0 = IMPROPER_PARAMS_GM[it]
        push!(forces, HarmonicImproperForce(k=k_gm * sE, chi0=chi0, type=it))
    end

    h_constraints_u = Tuple{Int32,Int32,Float64}[(i, j, r0 * sL) for (i, j, r0) in h_constraints_gm]

    return (;
        system,
        forces,
        water_triples,
        h_constraints_gm,
        h_constraints_u,
        masses_u,
        masses_out,
        total_mass_u=sum(masses_u),
        N,
        n_mol,
        oh_u=TIP3P_OH * sL,
        hh_u=TIP3P_HH * sL,
        u,
    )
end

# ------------------------------------------------------------------
# Host coordinate / constraint / Ramachandran diagnostics
# ------------------------------------------------------------------

function extract_positions_gm(st::SimulationState, u::UnitDef=UNITS_GROMACS)
    rx = Float64.(Array(st.rx)) ./ u.sL
    ry = Float64.(Array(st.ry)) ./ u.sL
    rz = Float64.(Array(st.rz)) ./ u.sL
    box = (Float64(st.box3[1]) / u.sL, Float64(st.box3[2]) / u.sL, Float64(st.box3[3]) / u.sL)
    pos = [SVector{3,Float64}(rx[i], ry[i], rz[i]) for i in eachindex(rx)]
    return pos, box
end

function extract_velocities_gm(st::SimulationState, u::UnitDef=UNITS_GROMACS)
    sV = s_vel(u)
    vx = Float64.(Array(st.vx)) ./ sV
    vy = Float64.(Array(st.vy)) ./ sV
    vz = Float64.(Array(st.vz)) ./ sV
    return [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in eachindex(vx)]
end

function frame_peptide_dihedrals(pos_frame::AbstractMatrix{<:AbstractFloat}, L::NTuple{3,Float64})
    p(idx) = SVector{3,Float64}(Float64(pos_frame[idx, 1]), Float64(pos_frame[idx, 2]), Float64(pos_frame[idx, 3]))
    phi = dihedral_mic_deg(p(PHI_ATOMS[1]), p(PHI_ATOMS[2]), p(PHI_ATOMS[3]), p(PHI_ATOMS[4]), L)
    psi = dihedral_mic_deg(p(PSI_ATOMS[1]), p(PSI_ATOMS[2]), p(PSI_ATOMS[3]), p(PSI_ATOMS[4]), L)
    om1 = dihedral_mic_deg(p(OMEGA1_ATOMS[1]), p(OMEGA1_ATOMS[2]), p(OMEGA1_ATOMS[3]), p(OMEGA1_ATOMS[4]), L)
    om2 = dihedral_mic_deg(p(OMEGA2_ATOMS[1]), p(OMEGA2_ATOMS[2]), p(OMEGA2_ATOMS[3]), p(OMEGA2_ATOMS[4]), L)
    return phi, psi, om1, om2
end

function state_peptide_dihedrals(st::SimulationState, u::UnitDef=UNITS_GROMACS)
    pos, box = extract_positions_gm(st, u)
    phi = dihedral_mic_deg(pos[PHI_ATOMS[1]], pos[PHI_ATOMS[2]], pos[PHI_ATOMS[3]], pos[PHI_ATOMS[4]], box)
    psi = dihedral_mic_deg(pos[PSI_ATOMS[1]], pos[PSI_ATOMS[2]], pos[PSI_ATOMS[3]], pos[PSI_ATOMS[4]], box)
    om1 = dihedral_mic_deg(pos[OMEGA1_ATOMS[1]], pos[OMEGA1_ATOMS[2]], pos[OMEGA1_ATOMS[3]], pos[OMEGA1_ATOMS[4]], box)
    om2 = dihedral_mic_deg(pos[OMEGA2_ATOMS[1]], pos[OMEGA2_ATOMS[2]], pos[OMEGA2_ATOMS[3]], pos[OMEGA2_ATOMS[4]], box)
    return phi, psi, om1, om2
end

function check_all_constraints(pos_frame::AbstractMatrix{<:AbstractFloat},
                               water_triples::Vector{NTuple{3,Int32}},
                               h_constraints::Vector{Tuple{Int32,Int32,Float64}},
                               L::NTuple{3,Float64})
    max_doh = 0.0; max_dhh = 0.0; max_dxh = 0.0; n_nan = 0
    @inbounds for i in axes(pos_frame, 1), d in 1:3
        isfinite(pos_frame[i, d]) || (n_nan += 1)
    end
    n_nan > 0 && return (Inf, Inf, Inf, n_nan)
    @inbounds for (io, ih1, ih2) in water_triples
        ox = Float64(pos_frame[io, 1]);  oy = Float64(pos_frame[io, 2]);  oz = Float64(pos_frame[io, 3])
        x1 = Float64(pos_frame[ih1, 1]); y1 = Float64(pos_frame[ih1, 2]); z1 = Float64(pos_frame[ih1, 3])
        x2 = Float64(pos_frame[ih2, 1]); y2 = Float64(pos_frame[ih2, 2]); z2 = Float64(pos_frame[ih2, 3])
        d1 = sqrt(mic(x1 - ox, L[1])^2 + mic(y1 - oy, L[2])^2 + mic(z1 - oz, L[3])^2)
        d2 = sqrt(mic(x2 - ox, L[1])^2 + mic(y2 - oy, L[2])^2 + mic(z2 - oz, L[3])^2)
        dh = sqrt(mic(x2 - x1, L[1])^2 + mic(y2 - y1, L[2])^2 + mic(z2 - z1, L[3])^2)
        max_doh = max(max_doh, abs(d1 - TIP3P_OH), abs(d2 - TIP3P_OH))
        max_dhh = max(max_dhh, abs(dh - TIP3P_HH))
    end
    @inbounds for (i, j, r0) in h_constraints
        dx = mic(Float64(pos_frame[j, 1]) - Float64(pos_frame[i, 1]), L[1])
        dy = mic(Float64(pos_frame[j, 2]) - Float64(pos_frame[i, 2]), L[2])
        dz = mic(Float64(pos_frame[j, 3]) - Float64(pos_frame[i, 3]), L[3])
        max_dxh = max(max_dxh, abs(sqrt(dx * dx + dy * dy + dz * dz) - r0))
    end
    return (max_doh, max_dhh, max_dxh, n_nan)
end

function check_state_constraints(st::SimulationState,
                                 water_triples::Vector{NTuple{3,Int32}},
                                 h_constraints::Vector{Tuple{Int32,Int32,Float64}})
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    P = hcat(rx, ry, rz)
    L = (Float64(st.box3[1]), Float64(st.box3[2]), Float64(st.box3[3]))
    return check_all_constraints(P, water_triples, h_constraints, L)
end

# ------------------------------------------------------------------
# Phase 0: FIRE Energy Minimization (`minimize!`)
# ------------------------------------------------------------------

function run_fire_minimization(init_pos::Vector{SVector{3,Float64}},
                               init_box::NTuple{3,Float64},
                               water_triples::Vector{NTuple{3,Int32}},
                               rc::Float64, skin::Float64;
                               max_iters::Int=400,
                               outdir::String)
    asm = assemble_solvated_alad(
        init_pos, init_box, water_triples;
        for_minimization=true, rc_gm=rc, skin_gm=skin,
        esp_tolerance=5e-4, force_accumulation=:fixed64,
    )
    all_grp = Group(:all, AllSelection())
    sim_min = Simulation(
        asm.system;
        groups=Groups(all_grp),
        integrator=Integrator(dt=0.001, scheme=VelocityVerlet(), forces=asm.forces,
                              methods=[ConstantVolume(all_grp)]),
        precision=Float32,
        seed=UInt64(1300),
    )
    prepare!(sim_min)
    res = minimize!(
        sim_min;
        method=FIRE(dt_initial=0.001, dt_max=0.005, fictitious_mass=1.0),
        force_tolerance=250.0,
        max_displacement=0.01,
        max_iterations=max_iters,
        max_evaluations=max_iters * 2,
    )
    min_pos, min_box = extract_positions_gm(state(sim_min))
    # Restore exact rigid TIP3P geometry after unconstrained minimization
    reproject_waters!(min_pos, water_triples, min_box, TIP3P_OH, TIP3P_HH)

    @printf("      FIRE minimize!: %s (reason=:%s, iters=%d, U: %.1f -> %.1f kJ/mol, max|F|=%.1f kJ/(mol*nm), %.2f s)\n",
            res.converged ? "converged" : "relaxed", string(res.reason), res.iterations,
            res.initial_energy, res.final_energy, res.max_force, res.elapsed)
    @assert isfinite(res.final_energy) && res.final_energy < res.initial_energy "FIRE minimization failed to decrease energy!"

    write_csv(
        joinpath(outdir, "minimization.csv"),
        ["converged", "reason", "iterations", "evaluations", "initial_energy_kjmol",
         "final_energy_kjmol", "max_force_kjmolnm", "rms_force_kjmolnm", "elapsed_s"],
        [[
            string(res.converged), string(res.reason), string(res.iterations), string(res.evaluations),
            @sprintf("%.4f", res.initial_energy), @sprintf("%.4f", res.final_energy),
            @sprintf("%.4f", res.max_force), @sprintf("%.4f", res.rms_force), @sprintf("%.3f", res.elapsed),
        ]],
    )
    CUDA.reclaim()
    return min_pos, min_box
end

# ------------------------------------------------------------------
# Phase 1: Tune C²-ESP + CompactFFT & Verify HBondConstraints Parity
# ------------------------------------------------------------------

function tune_peptide_esp(min_pos::Vector{SVector{3,Float64}},
                          min_box::NTuple{3,Float64},
                          water_triples::Vector{NTuple{3,Int32}},
                          rc::Float64, skin::Float64;
                          target::Float64=5e-4, eq_steps::Int=500, orders=(4, 5), outdir::String)
    # Build with keep_xh_in_topology=true to also verify HBondConstraints auto-detection!
    asm = assemble_solvated_alad(
        min_pos, min_box, water_triples;
        hmr=false, keep_xh_in_topology=true, rc_gm=rc, skin_gm=skin,
        esp_tolerance=target, force_accumulation=:fixed64, seed=UInt64(1302),
    )
    all_grp = Group(:all, AllSelection())
    rw = RigidWaterConstraint(water_triples; oh=TIP3P_OH, hh=TIP3P_HH, settle_mode=:df64)
    hb = HBondConstraints(project_initial=true)

    sim = Simulation(
        asm.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=0.002,
            scheme=BAOABFast(),
            forces=asm.forces,
            methods=[Langevin(all_grp; friction_rate=2.0, kT=KT_GROMACS)],
            constraints=[rw, hb],
        ),
        precision=Float32,
        seed=UInt64(1302),
    )
    prepare!(sim)
    st = state(sim)
    @assert st.constraint_clusters !== nothing "HBondConstraints failed to attach!"
    @assert st.constraint_clusters.workspace.n_constraints == 12 "Expected 12 auto-detected H-bond constraints, got $(st.constraint_clusters.workspace.n_constraints)"
    # Verify HBondConstraints matches extract_hbond_constraints pair-for-pair
    auto_pairs = sort!(copy(st.constraint_clusters.workspace.constrained_pairs))
    ext_pairs = sort!(Tuple{Int32,Int32}[(min(i, j), max(i, j)) for (i, j, _) in asm.h_constraints_gm])
    @assert auto_pairs == ext_pairs "HBondConstraints pairs disagree with extract_hbond_constraints!"

    if eq_steps > 0
        step_many!(st, sim.lowlevel_integrator, 0.002, eq_steps; compute_energy=false)
        SimulationCore._engine_boundary!(st.engine, st)
    end

    esp_init = only(f for f in asm.forces if f isa ESP)
    tuned = tune_electrostatics(st, esp_init; target=target, objective=:time, orders=orders)
    spec_t = electrostatics_spec(
        ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tuned.force.tolerance,
            order=tuned.force.order, continuity=:c2, mesh=tuned.mesh),
        Float32,
    )
    cfft_active = Electrostatics.maybe_compact_fft_plan(Float32, tuned.mesh) !== nothing
    @assert cfft_active "CompactFFT expected active for mesh $(tuned.mesh)"

    @printf("      Tuned C²-ESP: mesh=%s, order=%d, rel_err=%.2e, force_time=%.3f ms, CompactFFT=%s\n",
            string(tuned.mesh), spec_t.window.order, tuned.error, tuned.time_ms, string(cfft_active))

    write_csv(
        joinpath(outdir, "esp_tuning.csv"),
        ["rc_nm", "target_err", "measured_err", "mesh_x", "mesh_y", "mesh_z", "order",
         "split_shape", "window_shape", "force_time_ms", "compact_fft_active", "n_hbond_auto"],
        [[
            @sprintf("%.4f", rc), @sprintf("%.2e", target), @sprintf("%.4e", tuned.error),
            string(tuned.mesh[1]), string(tuned.mesh[2]), string(tuned.mesh[3]),
            string(spec_t.window.order),
            @sprintf("%.8f", spec_t.split.shape), @sprintf("%.8f", spec_t.window.shape),
            @sprintf("%.4f", tuned.time_ms), string(cfft_active),
            string(st.constraint_clusters.workspace.n_constraints),
        ]],
    )
    CUDA.reclaim()
    return (;
        mesh=tuned.mesh,
        order=spec_t.window.order,
        tolerance=Float64(tuned.force.tolerance),
        split_shape=Float64(spec_t.split.shape),
        window_shape=Float64(spec_t.window.shape),
        rel_err=Float64(tuned.error),
        compact_fft_active=cfft_active,
    )
end

# ------------------------------------------------------------------
# Phase 2A: NVE Stability & Energy Drift Stress Test
#           (2 fs Standard vs 4 fs HMR vs 4 fs Standard NO-HMR)
# ------------------------------------------------------------------

function run_nve_stability_test(eq_pos::Vector{SVector{3,Float64}},
                                eq_vel::Vector{SVector{3,Float64}},
                                eq_box::NTuple{3,Float64},
                                water_triples::Vector{NTuple{3,Int32}},
                                esp_cfg, rc::Float64, skin::Float64;
                                duration_ps::Float64,
                                outdir::String)
    cases = [
        (id="nve_2fs_std",   label="2 fs Standard",       dt=0.002, hmr=false),
        (id="nve_4fs_hmr",   label="4 fs HMR (3.024 u)",  dt=0.004, hmr=true),
        (id="nve_4fs_nohmr", label="4 fs No-HMR (1.008 u)", dt=0.004, hmr=false),
    ]
    summary_rows = Vector{Vector{String}}()

    for c in cases
        nsteps = Int(round(duration_ps / c.dt))
        sample_dt_ps = duration_ps >= 40.0 ? 1.0 : 0.2
        sample_every = max(1, Int(round(sample_dt_ps / c.dt)))
        # Note: For HMR case, rescale velocities slightly so initial kinetic energy matches 300 K cleanly
        asm = assemble_solvated_alad(
            eq_pos, eq_box, water_triples;
            velocities_gm=(c.hmr ? nothing : eq_vel),
            hmr=c.hmr, rc_gm=rc, skin_gm=skin,
            esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
            esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
            force_accumulation=:fixed64, seed=UInt64(1399),
        )
        all_grp = Group(:all, AllSelection())
        rw = RigidWaterConstraint(water_triples; oh=TIP3P_OH, hh=TIP3P_HH, settle_mode=:df64)
        cc = ConstraintClusterSpec(asm.h_constraints_u; project_initial=true)

        # Brief 1 ps thermalization before NVE so both standard and HMR start cleanly on their manifold at 300 K
        sim = Simulation(
            asm.system;
            groups=Groups(all_grp),
            integrator=Integrator(
                dt=0.002,
                scheme=BAOABFast(),
                forces=asm.forces,
                methods=[Langevin(all_grp; friction_rate=2.0, kT=KT_GROMACS)],
                constraints=[rw, cc],
            ),
            precision=Float32,
            seed=UInt64(1350),
        )
        prepare!(sim)
        step_many!(state(sim), sim.lowlevel_integrator, 0.002, 500; compute_energy=false)
        SimulationCore._engine_boundary!(state(sim).engine, state(sim))

        # Switch to microcanonical NVE at target dt
        sim.integrator = Integrator(
            dt=c.dt,
            scheme=VelocityVerlet(),
            forces=asm.forces,
            methods=[ConstantVolume(all_grp)],
            constraints=[rw, cc],
        )
        prepare!(sim)
        st = state(sim)
        dof = kinetic_dof(st)

        t_vec = Float64[]; etot_vec = Float64[]; epot_vec = Float64[]; ekin_vec = Float64[]; T_vec = Float64[]
        blew_up = false
        completed_ps = 0.0
        max_doh = 0.0; max_dxh = 0.0

        evaluate_configuration!(st, EvaluationRequest(energy=true))
        ep0 = Float64(total_potential_energy(st))
        ek0 = Float64(total_kinetic_energy(st))
        et0 = ep0 + ek0
        T0  = (2.0 * ek0 / dof) / KB_GROMACS
        push!(t_vec, 0.0); push!(etot_vec, et0); push!(epot_vec, ep0); push!(ekin_vec, ek0); push!(T_vec, T0)

        nchunks = nsteps ÷ sample_every
        for ch in 1:nchunks
            try
                step_many!(st, sim.lowlevel_integrator, c.dt, sample_every; compute_energy=false)
                SimulationCore._engine_boundary!(st.engine, st)
                evaluate_configuration!(st, EvaluationRequest(energy=true))
                ep = Float64(total_potential_energy(st))
                ek = Float64(total_kinetic_energy(st))
                et = ep + ek
                Tk = (2.0 * ek / dof) / KB_GROMACS
                doh, dhh, dxh, nnan = check_state_constraints(st, water_triples, asm.h_constraints_gm)
                if !isfinite(et) || !isfinite(Tk) || nnan > 0 || Tk > 2000.0 || abs(et - et0) > 5000.0
                    blew_up = true
                    break
                end
                max_doh = max(max_doh, doh, dhh)
                max_dxh = max(max_dxh, dxh)
                completed_ps = ch * sample_every * c.dt
                push!(t_vec, completed_ps); push!(etot_vec, et); push!(epot_vec, ep); push!(ekin_vec, ek); push!(T_vec, Tk)
            catch
                blew_up = true
                break
            end
        end

        # Linear drift rate dE/dt per DOF (in kJ/mol/ns/DOF) and max |dE| per atom
        drift_kj_ns_dof = NaN
        max_dE_per_atom = NaN
        dE_std_per_atom = NaN
        if length(t_vec) >= 4
            tm = mean(t_vec); em = mean(etot_vec)
            slope_ps = sum((t_vec[k] - tm) * (etot_vec[k] - em) for k in eachindex(t_vec)) /
                       max(sum((t_vec[k] - tm)^2 for k in eachindex(t_vec)), 1e-30)
            drift_kj_ns_dof = (slope_ps * 1000.0) / dof
            dE_atom = (etot_vec .- etot_vec[1]) ./ asm.N
            max_dE_per_atom = maximum(abs, dE_atom)
            dE_std_per_atom = std(dE_atom)
        end

        trace_rows = [String[
            @sprintf("%.4f", t_vec[k]),
            @sprintf("%.6f", etot_vec[k]),
            @sprintf("%.6f", (etot_vec[k] - etot_vec[1]) / asm.N),
            @sprintf("%.4f", T_vec[k]),
        ] for k in eachindex(t_vec)]
        write_csv(joinpath(outdir, "nve_trace_$(c.id).csv"),
                  ["time_ps", "etot_kjmol", "dE_per_atom_kjmol", "T_K"], trace_rows)

        @printf("      NVE %-22s: completed=%.1f/%.1f ps, stable=%s, drift=%+.3e kJ/(mol*ns*DOF), max|dE|/N=%.4f kJ/mol\n",
                c.label, completed_ps, duration_ps, string(!blew_up),
                isfinite(drift_kj_ns_dof) ? drift_kj_ns_dof : NaN,
                isfinite(max_dE_per_atom) ? max_dE_per_atom : NaN)

        push!(summary_rows, String[
            c.id, c.label, @sprintf("%.4f", c.dt), string(c.hmr),
            @sprintf("%.3f", duration_ps), @sprintf("%.3f", completed_ps),
            string(!blew_up), string(dof),
            isfinite(drift_kj_ns_dof) ? @sprintf("%.6e", drift_kj_ns_dof) : "NaN",
            isfinite(max_dE_per_atom) ? @sprintf("%.6f", max_dE_per_atom) : "NaN",
            isfinite(dE_std_per_atom) ? @sprintf("%.6f", dE_std_per_atom) : "NaN",
            @sprintf("%.4e", max_doh), @sprintf("%.4e", max_dxh),
        ])
        CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "nve_stability.csv"),
        ["case_id", "label", "dt_ps", "hmr", "target_ps", "completed_ps", "stable", "dof",
         "drift_kjmol_ns_dof", "max_dE_per_atom", "std_dE_per_atom", "max_dWater_nm", "max_dXH_nm"],
        summary_rows,
    )
end

# ------------------------------------------------------------------
# Phase 2B & 3: NPT Equilibration + Pure Speed Benchmark + Long NVT
#               Production for Ramachandran Landscape (2 fs vs 4 fs HMR)
# ------------------------------------------------------------------

function run_ramachandran_protocol(;
    run_id::String,
    label::String,
    dt::Float64,
    hmr::Bool,
    use_hbond_auto::Bool,
    min_pos::Vector{SVector{3,Float64}},
    min_box::NTuple{3,Float64},
    water_triples::Vector{NTuple{3,Int32}},
    esp_cfg,
    rc::Float64,
    skin::Float64,
    nvt_heat_steps::Int,
    npt_eq_steps::Int,
    npt_sample_every::Int,
    bench_steps::Int,
    prod_ns::Float64,
    sample_ps::Float64,
    nblocks::Int,
    outdir::String,
    seed::UInt64,
)
    t_run0 = time()
    asm = assemble_solvated_alad(
        min_pos, min_box, water_triples;
        hmr=hmr, keep_xh_in_topology=use_hbond_auto,
        rc_gm=rc, skin_gm=skin,
        esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
        esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
        force_accumulation=:fixed64, seed=seed,
    )
    all_grp = Group(:all, AllSelection())
    rw = RigidWaterConstraint(water_triples; oh=TIP3P_OH, hh=TIP3P_HH, settle_mode=:df64)
    xh_constr = use_hbond_auto ? HBondConstraints(project_initial=true) :
                                 ConstraintClusterSpec(asm.h_constraints_u; project_initial=true)

    thermo_obs = ThermodynamicObservable(all_grp; name=:thermo)
    press_obs  = PressureObservable(name=:press)
    box_obs    = BoxObservable(name=:box)

    # Stage 1: Brief NVT thermalization at 300 K
    sim = Simulation(
        asm.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt,
            scheme=BAOABFast(),
            forces=asm.forces,
            methods=[Langevin(all_grp; friction_rate=2.0, kT=KT_GROMACS)],
            constraints=[rw, xh_constr],
        ),
        observables=[thermo_obs, press_obs, box_obs],
        writers=Writer[],
        precision=Float32,
        seed=seed,
    )
    prepare!(sim)
    @assert state(sim).electrostatics.ws.compact_fft !== nothing "CompactFFT must be active!"
    @assert state(sim).constraint_clusters.workspace.n_constraints == 12
    step_many!(state(sim), sim.lowlevel_integrator, dt, nvt_heat_steps; compute_energy=false)

    # Stage 2: NPT Density Equilibration with GPU-resident StochasticCellRescaling (300 K, 1 bar)
    baro = StochasticCellRescaling(
        pressure=P_1BAR_GM,
        kT=KT_GROMACS,
        compressibility=KAPPA_WATER_GM,
        tau=1.0,
        interval=10,
        seed=seed + UInt64(100),
    )
    npt_csv = joinpath(outdir, "npt_eq_$(run_id).csv")
    npt_writer = TableWriter(
        npt_csv;
        every=npt_sample_every,
        observables=[
            thermo_obs => [:temperature, :potential_energy],
            press_obs  => [:pressure, :volume],
            box_obs    => [:Lx, :Ly, :Lz],
        ],
        mode=:replace,
    )
    sim.integrator = Integrator(
        dt=dt,
        scheme=BAOABFast(),
        forces=asm.forces,
        methods=[Langevin(all_grp; friction_rate=1.0, kT=KT_GROMACS)],
        constraints=[rw, xh_constr],
        barostat=baro,
    )
    sim.writers = Writer[npt_writer]
    prepare!(sim)
    @assert sim.metadata[:barostat_context].device_attached "Expected GPU-resident DeviceCRescale!"
    reset_step!(sim, 0)
    reset_observables!(sim)
    run!(sim, Stage(:npt_equilibration, steps=npt_eq_steps; progress=false))

    # Extract equilibrated density & box length from second half of NPT equilibration
    npt_cols = read_csv_columns(npt_csv)
    V_npt = col_f64(npt_cols, "press.volume")
    T_npt = col_f64(npt_cols, "thermo.temperature") ./ KB_GROMACS
    n_half = max(1, length(V_npt) ÷ 2)
    V_eq_vals = V_npt[n_half:end]
    rho_npt_vals = (asm.total_mass_u / RHO_CONST) ./ V_eq_vals
    rho_npt_st = block_stats(rho_npt_vals; nblocks=4)
    T_npt_st = block_stats(T_npt[n_half:end]; nblocks=4)

    # Save equilibrated snapshot (positions, velocities, box) for NVE stability & Unit-Invariance audits
    SimulationCore._engine_boundary!(state(sim).engine, state(sim))
    eq_pos, eq_box = extract_positions_gm(state(sim))
    eq_vel = extract_velocities_gm(state(sim))

    # Stage 3: Switch to BAOABFast NVT (friction_rate = 1.0 ps^-1) at equilibrated volume
    sim.integrator = Integrator(
        dt=dt,
        scheme=BAOABFast(),
        forces=asm.forces,
        methods=[Langevin(all_grp; friction_rate=1.0, kT=KT_GROMACS)],
        constraints=[rw, xh_constr],
        barostat=nothing,
    )
    sim.writers = Writer[]
    prepare!(sim)

    # Dedicated pure-compute GPU throughput benchmark (`step_many!`, compute_energy=false)
    # Warm up graph engine once, then time `bench_steps`
    step_many!(state(sim), sim.lowlevel_integrator, dt, 200; compute_energy=false)
    CUDA.synchronize()
    t_b0 = time()
    step_many!(state(sim), sim.lowlevel_integrator, dt, bench_steps; compute_energy=false)
    CUDA.synchronize()
    t_bench = time() - t_b0
    peak_ns_day = (bench_steps * dt * 1e-3) / (t_bench / 86400.0)

    # Stage 4: Long NVT Production in `nblocks` blocks
    sample_every = Int(round(sample_ps / dt))
    total_samples_target = Int(round(prod_ns * 1000.0 / sample_ps))
    samples_per_block = max(4, total_samples_target ÷ nblocks)
    blk_steps = samples_per_block * sample_every
    prod_steps = blk_steps * nblocks
    actual_prod_ns = prod_steps * dt * 1e-3

    thermo_csv = joinpath(outdir, "thermo_$(run_id).csv")
    thermo_every = sample_every * max(1, samples_per_block ÷ 250)  # <= 2000 thermo rows total
    # Ensure blk_steps divisible by thermo_every for uniform block sampling
    while blk_steps % thermo_every != 0 && thermo_every > sample_every
        thermo_every -= sample_every
    end

    table_w = TableWriter(
        thermo_csv;
        every=thermo_every,
        observables=[
            thermo_obs => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
            box_obs    => [:Lx, :Ly, :Lz, :volume],
        ],
        mode=:replace,
    )
    mem_w = InMemoryWriter(
        every=sample_every,
        fields=[:positions],
        observables=[box_obs => [:Lx, :Ly, :Lz]],
        write_start=false,
    )
    sim.writers = Writer[table_w, mem_w]
    prepare!(sim)
    reset_step!(sim, 0)
    reset_observables!(sim)

    t_prod0 = time()
    dihed_rows = Vector{Vector{String}}()
    sizehint!(dihed_rows, samples_per_block * nblocks)
    max_doh = 0.0; max_dhh = 0.0; max_dxh = 0.0; total_nans = 0; frames_checked = 0
    chk_stride = max(1, samples_per_block ÷ 25)

    for b in 1:nblocks
        empty!(mem_w)
        run!(sim, Stage(Symbol("prod_$(run_id)_blk$(b)"), steps=blk_steps; progress=false))
        rec = recorded_data(mem_w)
        nfr = length(rec.step)
        pos_arr = rec.positions   # N x 3 x nfr (Float32)

        for f in 1:nfr
            pfr = @view pos_arr[:, :, f]
            Lf = (Float64(rec.box.Lx[f]), Float64(rec.box.Ly[f]), Float64(rec.box.Lz[f]))
            phi, psi, om1, om2 = frame_peptide_dihedrals(pfr, Lf)
            t_ns = rec.step[f] * dt * 1e-3
            push!(dihed_rows, String[
                string(rec.step[f]),
                @sprintf("%.5f", t_ns),
                @sprintf("%.3f", phi),
                @sprintf("%.3f", psi),
                @sprintf("%.3f", om1),
                @sprintf("%.3f", om2),
            ])
            if (f % chk_stride == 0) || (f == nfr)
                doh, dhh, dxh, nnan = check_all_constraints(pfr, water_triples, asm.h_constraints_gm, Lf)
                max_doh = max(max_doh, doh)
                max_dhh = max(max_dhh, dhh)
                max_dxh = max(max_dxh, dxh)
                total_nans += nnan
                frames_checked += 1
            end
        end
    end
    t_prod = time() - t_prod0
    eff_ns_day = actual_prod_ns / (t_prod / 86400.0)

    write_csv(
        joinpath(outdir, "dihedrals_$(run_id).csv"),
        ["step", "time_ns", "phi_deg", "psi_deg", "omega1_deg", "omega2_deg"],
        dihed_rows,
    )

    elapsed_total = time() - t_run0
    @printf("      Finished %-10s (%s): %.2f ns in %.1f s | peak=%.0f ns/day, eff=%.0f ns/day\n",
            run_id, label, actual_prod_ns, t_prod, peak_ns_day, eff_ns_day)
    @printf("        NPT eq: rho=%.5f±%.5f g/cm^3, T=%.2f±%.2f K | max|dOH|=%.2e, max|dHH|=%.2e, max|dXH|=%.2e nm, NaNs=%d\n",
            rho_npt_st.mean, rho_npt_st.sem, T_npt_st.mean, T_npt_st.sem,
            max_doh, max_dhh, max_dxh, total_nans)

    sim.writers = Writer[]
    CUDA.reclaim()

    return (;
        run_id, label, dt, hmr,
        N=asm.N, n_mol=asm.n_mol, total_mass_u=asm.total_mass_u,
        prod_steps, prod_ns=actual_prod_ns, n_dihed_frames=length(dihed_rows),
        rho_npt=rho_npt_st.mean, rho_npt_sem=rho_npt_st.sem,
        L_eq_nm=cbrt(mean(V_eq_vals)),
        peak_ns_day, eff_ns_day, t_prod, elapsed_total,
        max_doh, max_dhh, max_dxh, total_nans, frames_checked,
        eq_pos, eq_vel, eq_box,
    )
end

# ------------------------------------------------------------------
# Phase 4: Exact Unit-System Invariance Audit
#          GROMACS (nm / kJ·mol⁻¹ / ps / u) vs AMBER/AKMA (Å / kcal·mol⁻¹ / AKMA / u)
# ------------------------------------------------------------------

function run_unit_invariance_audit(eq_pos::Vector{SVector{3,Float64}},
                                   eq_vel::Vector{SVector{3,Float64}},
                                   eq_box::NTuple{3,Float64},
                                   water_triples::Vector{NTuple{3,Int32}},
                                   esp_cfg, rc::Float64, skin::Float64;
                                   traj_steps::Int=500,
                                   outdir::String)
    # Re-project Float32-equilibrated waters to exact Float64 (oh, hh) geometry (< 1e-15 nm)
    eq_pos64 = copy(eq_pos)
    reproject_waters!(eq_pos64, water_triples, eq_box, TIP3P_OH, TIP3P_HH)

    sp_rows = Vector{Vector{String}}()

    # Part 3A: Single-point energy & force component breakdown in BOTH Float64 and Float32
    for (prec_lbl, Tprec) in (("Float64", Float64), ("Float32", Float32))
        facc = Tprec === Float32 ? :fixed64 : :auto
        # Re-use exact dimensionless C²-ESP parameters (split_shape, window_shape, order, mesh)
        # Note: in Float64 vs Float32, specify split_shape & window_shape explicitly so both
        # unit systems share the IDENTICAL mathematical Ewald split!
        asm_gm = assemble_solvated_alad(
            eq_pos64, eq_box, water_triples;
            velocities_gm=eq_vel, u=UNITS_GROMACS, hmr=false, rc_gm=rc, skin_gm=skin,
            esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
            esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
            force_accumulation=facc,
        )
        asm_am = assemble_solvated_alad(
            eq_pos64, eq_box, water_triples;
            velocities_gm=eq_vel, u=UNITS_AMBER, hmr=false, rc_gm=rc, skin_gm=skin,
            esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
            esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
            force_accumulation=facc,
        )

        all_grp = Group(:all, AllSelection())
        function eval_one(asm, dt_ps)
            sim = Simulation(
                asm.system;
                groups=Groups(all_grp),
                integrator=Integrator(
                    dt=dt_ps * s_time(asm.u),
                    scheme=VelocityVerlet(),
                    forces=asm.forces,
                    methods=[ConstantVolume(all_grp)],
                ),
                precision=Tprec,
                seed=UInt64(1377),
            )
            prepare!(sim)
            st = state(sim)
            evaluate_configuration!(st, EvaluationRequest(energy=true, virial=true))
            Utot = Float64(total_potential_energy(st))
            bcomp = Dict(bonded_energy_components(st))
            U_bond = Float64(get(bcomp, :bonds_HarmonicBondKind, 0.0))
            U_ang  = Float64(get(bcomp, :angles_HarmonicAngleKind, 0.0))
            U_dih  = Float64(get(bcomp, :dihedrals_FourierTorsionKind, 0.0))
            U_imp  = Float64(get(bcomp, :impropers_HarmonicImproperKind, 0.0))
            U_elec = Float64(electrostatic_energy(st).total)
            U_lj   = Utot - (U_bond + U_ang + U_dih + U_imp) - U_elec
            Wtr    = Float64(total_virial_trace(st))
            Fmat   = hcat(Float64.(Array(st.fx)), Float64.(Array(st.fy)), Float64.(Array(st.fz)))
            return (; Utot, U_bond, U_ang, U_dih, U_imp, U_elec, U_lj, Wtr, Fmat)
        end

        rg = eval_one(asm_gm, 0.002)
        ra = eval_one(asm_am, 0.002)

        # Convert AMBER results back to GROMACS units: E * KCAL_TO_KJ, F * (KCAL_TO_KJ * 10)
        e_to_gm = KCAL_TO_KJ
        f_to_gm = KCAL_TO_KJ * 10.0

        terms = [
            ("total_potential",  rg.Utot,   ra.Utot   * e_to_gm),
            ("harmonic_bonds",   rg.U_bond, ra.U_bond * e_to_gm),
            ("harmonic_angles",  rg.U_ang,  ra.U_ang  * e_to_gm),
            ("fourier_dihedrals",rg.U_dih,  ra.U_dih  * e_to_gm),
            ("harmonic_impropers",rg.U_imp, ra.U_imp  * e_to_gm),
            ("c2_esp_coulomb",   rg.U_elec, ra.U_elec * e_to_gm),
            ("lennard_jones_14", rg.U_lj,   ra.U_lj   * e_to_gm),
            ("virial_trace",     rg.Wtr,    ra.Wtr    * e_to_gm),
        ]
        for (name, v_gm, v_am_conv) in terms
            rel = abs(v_am_conv - v_gm) / max(abs(v_gm), 1e-12)
            push!(sp_rows, String[
                prec_lbl, name, @sprintf("%.12e", v_gm), @sprintf("%.12e", v_am_conv / e_to_gm),
                @sprintf("%.12e", v_am_conv), @sprintf("%.4e", abs(v_am_conv - v_gm)), @sprintf("%.4e", rel),
            ])
        end

        Fa_conv = ra.Fmat .* f_to_gm
        dF = Fa_conv .- rg.Fmat
        f_rms_rel = sqrt(mean(abs2, dF)) / max(sqrt(mean(abs2, rg.Fmat)), 1e-12)
        f_max_rel = maximum(abs, dF) / max(maximum(abs, rg.Fmat), 1e-12)
        push!(sp_rows, String[
            prec_lbl, "forces_rms", @sprintf("%.12e", sqrt(mean(abs2, rg.Fmat))),
            @sprintf("%.12e", sqrt(mean(abs2, ra.Fmat))), @sprintf("%.12e", sqrt(mean(abs2, Fa_conv))),
            @sprintf("%.4e", sqrt(mean(abs2, dF))), @sprintf("%.4e", f_rms_rel),
        ])
        push!(sp_rows, String[
            prec_lbl, "forces_max", @sprintf("%.12e", maximum(abs, rg.Fmat)),
            @sprintf("%.12e", maximum(abs, ra.Fmat)), @sprintf("%.12e", maximum(abs, Fa_conv)),
            @sprintf("%.4e", maximum(abs, dF)), @sprintf("%.4e", f_max_rel),
        ])

        @printf("      Unit Audit Single-Point (%s): dU_tot/U = %.2e, dF_rms/F = %.2e, dF_max/F = %.2e\n",
                prec_lbl, abs(ra.Utot * e_to_gm - rg.Utot) / abs(rg.Utot), f_rms_rel, f_max_rel)
        CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "unit_invariance_sp.csv"),
        ["precision", "term", "gromacs_kjmol", "amber_native", "amber_in_kjmol", "abs_diff", "rel_err"],
        sp_rows,
    )

    # Part 3B: Matched Float64 NVE trajectory invariance (with SETTLE + ConstraintClusters!)
    asm_gm64 = assemble_solvated_alad(
        eq_pos64, eq_box, water_triples;
        velocities_gm=eq_vel, u=UNITS_GROMACS, hmr=false, rc_gm=rc, skin_gm=skin,
        esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
        esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
        force_accumulation=:auto,
    )
    asm_am64 = assemble_solvated_alad(
        eq_pos64, eq_box, water_triples;
        velocities_gm=eq_vel, u=UNITS_AMBER, hmr=false, rc_gm=rc, skin_gm=skin,
        esp_mesh=esp_cfg.mesh, esp_order=esp_cfg.order, esp_tolerance=esp_cfg.tolerance,
        esp_split_shape=esp_cfg.split_shape, esp_window_shape=esp_cfg.window_shape,
        force_accumulation=:auto,
    )

    all_grp = Group(:all, AllSelection())
    dt_gm = 0.002
    dt_am = dt_gm * s_time(UNITS_AMBER)

    sim_gm = Simulation(
        asm_gm64.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt_gm,
            scheme=VelocityVerlet(),
            forces=asm_gm64.forces,
            methods=[ConstantVolume(all_grp)],
            constraints=[
                RigidWaterConstraint(water_triples; oh=asm_gm64.oh_u, hh=asm_gm64.hh_u,
                                     tolerance=1e-12, settle_mode=:f64),
                ConstraintClusterSpec(asm_gm64.h_constraints_u; tolerance=1e-12,
                                      project_initial=true, constraint_f64=true),
            ],
        ),
        precision=Float64,
        seed=UInt64(1388),
    )
    sim_am = Simulation(
        asm_am64.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt_am,
            scheme=VelocityVerlet(),
            forces=asm_am64.forces,
            methods=[ConstantVolume(all_grp)],
            constraints=[
                RigidWaterConstraint(water_triples; oh=asm_am64.oh_u, hh=asm_am64.hh_u,
                                     tolerance=1e-12, settle_mode=:f64),
                ConstraintClusterSpec(asm_am64.h_constraints_u; tolerance=1e-12,
                                      project_initial=true, constraint_f64=true),
            ],
        ),
        precision=Float64,
        seed=UInt64(1388),
    )
    prepare!(sim_gm); prepare!(sim_am)
    stg = state(sim_gm); sta = state(sim_am)
    dof = kinetic_dof(stg)
    @assert dof == kinetic_dof(sta)
    kb_am = KB_GROMACS * s_kB(UNITS_AMBER)

    traj_rows = Vector{Vector{String}}()
    stride = 10
    nchunks = traj_steps ÷ stride
    max_rel_U = 0.0; max_dT = 0.0; max_dphi = 0.0; max_dpsi = 0.0

    for ch in 0:nchunks
        if ch > 0
            step_many!(stg, sim_gm.lowlevel_integrator, dt_gm, stride; compute_energy=false)
            step_many!(sta, sim_am.lowlevel_integrator, dt_am, stride; compute_energy=false)
            SimulationCore._engine_boundary!(stg.engine, stg)
            SimulationCore._engine_boundary!(sta.engine, sta)
        end
        evaluate_configuration!(stg, EvaluationRequest(energy=true))
        evaluate_configuration!(sta, EvaluationRequest(energy=true))

        Ug = Float64(total_potential_energy(stg))
        Ua = Float64(total_potential_energy(sta)) * KCAL_TO_KJ
        Kg = Float64(total_kinetic_energy(stg))
        Ka = Float64(total_kinetic_energy(sta)) * KCAL_TO_KJ
        Tg = (2.0 * Kg / dof) / KB_GROMACS
        Ta = (2.0 * Float64(total_kinetic_energy(sta)) / dof) / kb_am

        phi_g, psi_g, _, _ = state_peptide_dihedrals(stg, UNITS_GROMACS)
        phi_a, psi_a, _, _ = state_peptide_dihedrals(sta, UNITS_AMBER)
        dphi = abs(mod(phi_a - phi_g + 180.0, 360.0) - 180.0)
        dpsi = abs(mod(psi_a - psi_g + 180.0, 360.0) - 180.0)
        relU = abs(Ua - Ug) / max(abs(Ug), 1e-12)
        dT   = abs(Ta - Tg)

        max_rel_U = max(max_rel_U, relU)
        max_dT    = max(max_dT, dT)
        max_dphi  = max(max_dphi, dphi)
        max_dpsi  = max(max_dpsi, dpsi)

        push!(traj_rows, String[
            string(ch * stride),
            @sprintf("%.4f", ch * stride * dt_gm),
            @sprintf("%.10f", Ug), @sprintf("%.10f", Ua), @sprintf("%.4e", relU),
            @sprintf("%.8f", Tg), @sprintf("%.8f", Ta), @sprintf("%.4e", dT),
            @sprintf("%.8f", phi_g), @sprintf("%.8f", phi_a), @sprintf("%.4e", dphi),
            @sprintf("%.8f", psi_g), @sprintf("%.8f", psi_a), @sprintf("%.4e", dpsi),
        ])
    end

    write_csv(
        joinpath(outdir, "unit_invariance_traj.csv"),
        ["step", "time_ps", "U_gm_kjmol", "U_am_kjmol", "rel_dU",
         "T_gm_K", "T_am_K", "abs_dT_K",
         "phi_gm_deg", "phi_am_deg", "abs_dphi_deg",
         "psi_gm_deg", "psi_am_deg", "abs_dpsi_deg"],
        traj_rows,
    )
    @printf("      Unit Audit NVE Traj (%d steps, Float64): max|dU/U|=%.2e, max|dT|=%.2e K, max|dphi|=%.2e deg, max|dpsi|=%.2e deg\n",
            traj_steps, max_rel_U, max_dT, max_dphi, max_dpsi)
    CUDA.reclaim()
end

# ------------------------------------------------------------------
# Main Driver
# ------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    # System & horizon configuration
    grid_dims     = fast ? (6, 7, 7) : (8, 8, 9)
    L0            = fast ? 2.02 : 2.62
    rc            = fast ? 0.78 : 0.90
    skin          = fast ? 0.16 : 0.20
    esp_target    = 5e-4

    # Equilibration, benchmark & production horizons
    nvt_heat_2fs  = fast ? 500   : 2_500     # 1 ps (fast) / 5 ps (prod)
    npt_eq_ps     = fast ? 4.0   : 50.0      # 4 ps (fast) / 50 ps (prod)
    bench_steps   = fast ? 4_000 : 20_000    # pure GPU throughput benchmark
    nve_ps        = fast ? 4.0   : 100.0     # NVE stability test horizon
    prod_ns       = fast ? 0.12  : 10.0      # 0.12 ns (fast) / 10.0 ns (prod) EACH for 2 fs & 4 fs HMR
    sample_ps     = fast ? 0.20  : 0.50      # 600 frames (fast) / 20,000 frames (prod) per run
    nblocks       = 8
    unit_steps    = fast ? 150   : 500       # Float64 unit-invariance NVE trajectory steps

    init = build_initial_solvated_coords(; grid_dims=grid_dims, L0=L0, seed=UInt64(1301))

    println("==========================================================================")
    println("Tutorial T13: AMBER ff99SB-ILDN Alanine Dipeptide & 4 fs HMR (TIP3P Water)")
    @printf("  Mode      : %s (Ace-Ala-Nme [22] + %d TIP3P waters = %d atoms, L0 = %.2f nm)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", init.n_mol, 22 + 3 * init.n_mol, L0)
    @printf("  State     : T = %.1f K (kT = %.5f kJ/mol), P = 1.0 bar, rc = %.2f nm, skin = %.2f nm\n",
            TEMP_K, KT_GROMACS, rc, skin)
    @printf("  Horizons  : NPT eq = %.1f ps | NVE test = %.1f ps | NVT prod = %.2f ns each (2 fs & 4 fs HMR)\n",
            npt_eq_ps, nve_ps, prod_ns)
    println("  Output dir: ", outdir)
    println("==========================================================================")

    # Phase 0: FIRE Energy Minimization
    println("\n[Phase 0] Initial clash relaxation via FIRE minimize!...")
    min_pos, min_box = run_fire_minimization(
        init.positions_gm, init.box_gm, init.water_triples, rc, skin;
        max_iters=(fast ? 150 : 400), outdir=outdir,
    )

    # Phase 1: Tune C²-ESP + CompactFFT & verify HBondConstraints auto-detection
    println("\n[Phase 1] Tuning C²-ESP + CompactFFT and verifying HBondConstraints...")
    esp_cfg = tune_peptide_esp(
        min_pos, min_box, init.water_triples, rc, skin;
        target=esp_target, eq_steps=(fast ? 100 : 500),
        orders=(fast ? (4,) : (4, 5)), outdir=outdir,
    )

    # Phase 2 & 3: Side-by-side 2 fs Standard vs 4 fs HMR
    println("\n[Phase 2] Running 2 fs Standard (HBondConstraints + SETTLE)...")
    res_2fs = run_ramachandran_protocol(;
        run_id="2fs_std",
        label="2 fs Standard (m_H = 1.008 u)",
        dt=0.002,
        hmr=false,
        use_hbond_auto=true,
        min_pos=min_pos,
        min_box=min_box,
        water_triples=init.water_triples,
        esp_cfg=esp_cfg,
        rc=rc,
        skin=skin,
        nvt_heat_steps=nvt_heat_2fs,
        npt_eq_steps=Int(round(npt_eq_ps / 0.002)),
        npt_sample_every=max(10, Int(round(0.2 / 0.002))),
        bench_steps=bench_steps,
        prod_ns=prod_ns,
        sample_ps=sample_ps,
        nblocks=nblocks,
        outdir=outdir,
        seed=UInt64(1310),
    )

    println("\n[Phase 3] Running 4 fs HMR (apply_hmr m_H = 3.024 u + ConstraintClusterSpec + SETTLE)...")
    res_4fs = run_ramachandran_protocol(;
        run_id="4fs_hmr",
        label="4 fs HMR (m_H = 3.024 u)",
        dt=0.004,
        hmr=true,
        use_hbond_auto=false,
        min_pos=min_pos,
        min_box=min_box,
        water_triples=init.water_triples,
        esp_cfg=esp_cfg,
        rc=rc,
        skin=skin,
        nvt_heat_steps=max(250, nvt_heat_2fs ÷ 2),
        npt_eq_steps=Int(round(npt_eq_ps / 0.004)),
        npt_sample_every=max(10, Int(round(0.2 / 0.004))),
        bench_steps=bench_steps,
        prod_ns=prod_ns,
        sample_ps=sample_ps,
        nblocks=nblocks,
        outdir=outdir,
        seed=UInt64(1320),
    )

    # Save run manifest
    manifest_rows = Vector{Vector{String}}()
    for r in (res_2fs, res_4fs)
        push!(manifest_rows, String[
            r.run_id, r.label, @sprintf("%.4f", r.dt), string(r.hmr),
            string(r.n_mol), string(r.N), @sprintf("%.4f", r.total_mass_u),
            string(r.prod_steps), @sprintf("%.4f", r.prod_ns), string(r.n_dihed_frames),
            @sprintf("%.6f", r.rho_npt), @sprintf("%.6f", r.rho_npt_sem), @sprintf("%.6f", r.L_eq_nm),
            @sprintf("%.2f", r.peak_ns_day), @sprintf("%.2f", r.eff_ns_day),
            @sprintf("%.2f", r.t_prod), @sprintf("%.2f", r.elapsed_total),
            @sprintf("%.4e", r.max_doh), @sprintf("%.4e", r.max_dhh), @sprintf("%.4e", r.max_dxh),
            string(r.total_nans), string(r.frames_checked),
        ])
    end
    write_csv(
        joinpath(outdir, "run_manifest.csv"),
        ["run_id", "label", "dt_ps", "hmr", "n_mol", "N", "total_mass_u",
         "prod_steps", "prod_ns", "n_dihed_frames",
         "rho_npt_gcm3", "rho_npt_sem", "L_eq_nm",
         "peak_ns_day", "eff_ns_day", "prod_wall_s", "total_wall_s",
         "max_dOH_nm", "max_dHH_nm", "max_dXH_nm", "nan_count", "frames_checked"],
        manifest_rows,
    )

    # Phase 4: NVE Stability Comparison (2 fs Std vs 4 fs HMR vs 4 fs No-HMR)
    println("\n[Phase 4] NVE Stability Stress Test (2 fs Std vs 4 fs HMR vs 4 fs No-HMR)...")
    run_nve_stability_test(
        res_2fs.eq_pos, res_2fs.eq_vel, res_2fs.eq_box, init.water_triples,
        esp_cfg, rc, skin; duration_ps=nve_ps, outdir=outdir,
    )

    # Phase 5: Exact Unit-System Invariance Audit (GROMACS vs AMBER/AKMA)
    println("\n[Phase 5] Exact Unit-System Invariance Audit (GROMACS nm/kJ·mol⁻¹/ps vs AMBER Å/kcal·mol⁻¹/AKMA)...")
    run_unit_invariance_audit(
        res_2fs.eq_pos, res_2fs.eq_vel, res_2fs.eq_box, init.water_triples,
        esp_cfg, rc, skin; traj_steps=unit_steps, outdir=outdir,
    )

    elapsed = time() - t_start
    warm_prod_s = res_2fs.t_prod + res_4fs.t_prod
    speedup_peak = res_4fs.peak_ns_day / res_2fs.peak_ns_day
    speedup_eff  = res_4fs.eff_ns_day / res_2fs.eff_ns_day
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "n_mol", "N", "rc_nm", "prod_ns", "speedup_peak", "speedup_eff", "warm_prod_s", "elapsed_seconds"],
        [[
            fast ? "fast" : "production",
            string(init.n_mol), string(22 + 3 * init.n_mol), @sprintf("%.4f", rc),
            @sprintf("%.4f", res_2fs.prod_ns), @sprintf("%.4f", speedup_peak), @sprintf("%.4f", speedup_eff),
            @sprintf("%.2f", warm_prod_s), @sprintf("%.2f", elapsed),
        ]],
    )

    println("\n==========================================================================")
    @printf("Tutorial T13 run complete in %.2f s (warm NVT prod: %.2f s) | HMR Speedup: %.2fx peak (%.2fx eff)\n",
            elapsed, warm_prod_s, speedup_peak, speedup_eff)
    println("==========================================================================")
end

main()
