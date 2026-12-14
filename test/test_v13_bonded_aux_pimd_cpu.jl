# ==============================================================================
# ParticleDynamics v1.3.0 CPU Verification Suite:
#   1. Component 2: Open AbstractBondedKind (K=2..6 + 5-body CMAP + 12-family
#      multi-family chunking + Val(:vtrace) + Fixed64 conversion + Workflow traits).
#   2. Component 6B: Physics-agnostic AuxiliaryDOFSpec (NoAuxConstraint,
#      SumConstraint, HardWallConstraint, symplectic NVE, Langevin BAOAB).
#   3. Component 7D: Ring-Polymer MD (PIMD/RPMD/TRPMD, normal-mode orthogonality,
#      exact & Cayley propagators, Markland-Manolopoulos contraction FD parity,
#      exact quantum harmonic oscillator energy, quantum virial pressure,
#      batched execution & multi-replica BatchedReplicaState).
#   4. Component 11.2-11.3: FloatFloat single-SFU ff_sqrt/ff_rsqrt, quick_two_sum
#      positive sum-of-squares, and 3-lane-split DF64 cross-product parity.
# ==============================================================================

using Test
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: BondedForces, Workflow, RigidWaterConstraints, Definitions

const BF = BondedForces
const WF = Workflow
const RW = RigidWaterConstraints

# Load AuxiliaryDOF.jl and PIMD.jl via ParticleDynamics if already wired,
# or into isolated test host modules so this CPU suite passes both before
# and after top-level integration wiring.
const _AUX_MOD = if isdefined(ParticleDynamics.SimulationCore, :AuxiliaryDOFSpec)
    ParticleDynamics.SimulationCore
else
    @eval module _AuxDOFTestMod
        using CUDA
        include(joinpath(dirname(@__DIR__), "src", "simulation", "AuxiliaryDOF.jl"))
    end
end

const _PIMD_MOD = if isdefined(ParticleDynamics, :PIMD)
    ParticleDynamics.PIMD
else
    (@eval module _PIMDTestWrapper
        using CUDA
        using ParticleDynamics: Definitions
        include(joinpath(dirname(@__DIR__), "src", "PIMD.jl"))
    end).PIMD
end

# ---------------------- Custom open bonded kinds for tests ----------------------

# Custom 2-body quartic polynomial bond: U = k2*(r-r0)^2 + k3*(r-r0)^3 + k4*(r-r0)^4
struct QuarticBondTestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{QuarticBondTestKind}) = Val(2)
@inline function BF.eval_bonded_term(::QuarticBondTestKind, coeffs, ptype::Int32,
                                     pos::NTuple{2,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E}
    k2 = coeffs[1][ptype]; k3 = coeffs[2][ptype]; k4 = coeffs[3][ptype]; r0 = coeffs[4][ptype]
    d = pos[2] - pos[1]
    r2 = dot(d, d)
    r = sqrt(r2)
    dr = r - r0
    dUdr = dr * (T(2) * k2 + dr * (T(3) * k3 + T(4) * k4 * dr))
    F2 = (-dUdr / r) * d
    U = DO_E ? (dr * dr * (k2 + dr * (k3 + k4 * dr))) : zero(T)
    return (-F2, F2), U, isfinite(r) && r > zero(T)
end

# Custom 3-body bond-bond cross term: U = kbb * (r12 - r10) * (r23 - r20)
struct BondBondCrossTestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{BondBondCrossTestKind}) = Val(3)
@inline function BF.eval_bonded_term(::BondBondCrossTestKind, coeffs, ptype::Int32,
                                     pos::NTuple{3,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E}
    kbb = coeffs[1][ptype]; r10 = coeffs[2][ptype]; r20 = coeffs[3][ptype]
    d12 = pos[1] - pos[2]; d32 = pos[3] - pos[2]
    r12 = norm(d12); r23 = norm(d32)
    dr1 = r12 - r10; dr2 = r23 - r20
    F1 = (-kbb * dr2 / r12) * d12
    F3 = (-kbb * dr1 / r23) * d32
    F2 = -F1 - F3
    U = DO_E ? (kbb * dr1 * dr2) : zero(T)
    return (F1, F2, F3), U, (r12 > zero(T) && r23 > zero(T))
end

# Custom 4-body quadratic distance-cross term
struct QuadCrossTestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{QuadCrossTestKind}) = Val(4)
@inline function BF.eval_bonded_term(::QuadCrossTestKind, coeffs, ptype::Int32,
                                     pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d = pos[4] - pos[1]
    r = norm(d); dr = r - r0
    F4 = (-k * dr / r) * d
    z = zero(d)
    U = DO_E ? T(0.5) * k * dr * dr : zero(T)
    return (-F4, z, z, F4), U, r > zero(T)
end

# Custom 5-body CMAP-like coupled dihedral term:
# U(φ, ψ) = c1 * cos(φ - φ0) * cos(ψ - ψ0) + c2 * sin(φ) * sin(2ψ)
struct CMAP5TestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{CMAP5TestKind}) = Val(5)
@inline function BF.eval_bonded_term(::CMAP5TestKind, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    c1 = coeffs[1][ptype]; c2 = coeffs[2][ptype]; phi0 = coeffs[3][ptype]; psi0 = coeffs[4][ptype]
    b1 = pos[2] - pos[1]; b2 = pos[3] - pos[2]; b3 = pos[4] - pos[3]; b4 = pos[5] - pos[4]
    φ, gφ1, gφ2, gφ3, gφ4, ok1 = BF.torsion_angle_gradient(b1, b2, b3)
    ψ, gψ1, gψ2, gψ3, gψ4, ok2 = BF.torsion_angle_gradient(b2, b3, b4)
    if !(ok1 && ok2)
        z = zero(pos[1])
        return (z, z, z, z, z), zero(T), false
    end
    sφ0, cφ0 = sincos(φ - phi0); sψ0, cψ0 = sincos(ψ - psi0)
    sφ, cφ = sincos(φ); s2ψ, c2ψ = sincos(T(2) * ψ)
    U = DO_E ? (c1 * cφ0 * cψ0 + c2 * sφ * s2ψ) : zero(T)
    dUdφ = -c1 * sφ0 * cψ0 + c2 * cφ * s2ψ
    dUdψ = -c1 * cφ0 * sψ0 + T(2) * c2 * sφ * c2ψ
    F1 = -dUdφ * gφ1
    F2 = -dUdφ * gφ2 - dUdψ * gψ1
    F3 = -dUdφ * gφ3 - dUdψ * gψ2
    F4 = -dUdφ * gφ4 - dUdψ * gψ3
    F5 = -dUdψ * gψ4
    return (F1, F2, F3, F4, F5), U, true
end

# Custom 6-body generic chain spring to test generic Val{K} (K > 5) unrolling
struct HexChainTestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{HexChainTestKind}) = Val(6)
@inline function BF.eval_bonded_term(::HexChainTestKind, coeffs, ptype::Int32,
                                     pos::NTuple{6,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    k = coeffs[1][ptype]
    d = pos[6] - pos[1]
    F6 = -k * d
    z = zero(d)
    U = DO_E ? T(0.5) * k * dot(d, d) : zero(T)
    return (-F6, z, z, z, z, F6), U, true
end

# Custom Workflow AbstractBondedForceSpec for 5-body CMAP
struct CMAP5WorkflowForce <: WF.AbstractBondedForceSpec
    c1::Float64
    c2::Float64
    phi0::Float64
    psi0::Float64
    type::Symbol
end
CMAP5WorkflowForce(; c1, c2, phi0=0.0, psi0=0.0, type=:default) =
    CMAP5WorkflowForce(Float64(c1), Float64(c2), Float64(phi0), Float64(psi0), Symbol(type))
WF.bonded_section(::CMAP5WorkflowForce) = :cmaps
WF.bonded_kind(::CMAP5WorkflowForce) = CMAP5TestKind()
WF.bonded_coeff_row(f::CMAP5WorkflowForce) = (f.c1, f.c2, f.phi0, f.psi0)

# Custom Workflow force for quartic bonds
struct QuarticBondWorkflowForce <: WF.AbstractBondedForceSpec
    k2::Float64; k3::Float64; k4::Float64; r0::Float64; type::Symbol
end
QuarticBondWorkflowForce(; k2, k3, k4, r0, type=:default) =
    QuarticBondWorkflowForce(Float64(k2), Float64(k3), Float64(k4), Float64(r0), Symbol(type))
WF.bonded_section(::QuarticBondWorkflowForce) = :bonds
WF.bonded_kind(::QuarticBondWorkflowForce) = QuarticBondTestKind()
WF.bonded_coeff_row(f::QuarticBondWorkflowForce) = (f.k2, f.k3, f.k4, f.r0)

# Finite-difference helper for arbitrary K-body eval_bonded_term
function _fd_check_bonded(kind::BF.AbstractBondedKind, coeffs, ptype::Int32,
                          pos::NTuple{K,SVector{D,Float64}}; eps_fd::Float64=1e-6) where {K,D}
    F, U, ok = BF.eval_bonded_term(kind, coeffs, ptype, pos, Val(true))
    @test ok
    F_noE, _, ok2 = BF.eval_bonded_term(kind, coeffs, ptype, pos, Val(false))
    @test ok2
    for a in 1:K
        @test F[a] ≈ F_noE[a] rtol=1e-13 atol=1e-13
    end
    # Zero net force (translation invariance)
    @test norm(sum(F)) < 1e-10
    # Zero net torque in 3D (rotational invariance)
    if D == 3
        torque = sum(cross(pos[a], F[a]) for a in 1:K)
        @test norm(torque) < 1e-9
    end
    # Finite-difference gradient check
    max_err = 0.0
    for a in 1:K, d in 1:D
        δ = SVector{D,Float64}(ntuple(j -> j == d ? eps_fd : 0.0, D))
        pos_p = ntuple(j -> j == a ? pos[j] + δ : pos[j], K)
        pos_m = ntuple(j -> j == a ? pos[j] - δ : pos[j], K)
        _, Up, _ = BF.eval_bonded_term(kind, coeffs, ptype, pos_p, Val(true))
        _, Um, _ = BF.eval_bonded_term(kind, coeffs, ptype, pos_m, Val(true))
        f_fd = -(Up - Um) / (2.0 * eps_fd)
        max_err = max(max_err, abs(F[a][d] - f_fd))
    end
    @test max_err < 1e-7
    # Virial trace matches trace of full _local_virial tensor
    W = BF._local_virial(pos, F)
    w_tr = BF._chain_vtrace(pos, F)
    @test w_tr ≈ sum(W[1:D]) rtol=1e-12 atol=1e-12
    return F, U
end

# Fake host-only matrix emulating Fixed64ForceMatrix for CPU conversion/latch tests
struct _MockFixed64Matrix <: AbstractMatrix{Int64}
    data::Matrix{Int64}
    counts::Vector{Int32}
    scale::Float32
    inv_scale::Float64
end
Base.size(m::_MockFixed64Matrix) = size(m.data)
Base.getindex(m::_MockFixed64Matrix, i::Int, j::Int) = m.data[i, j]

struct _MockTbl{K}
    atoms::NTuple{K,Vector{Int32}}
    n::Int
end
Base.length(t::_MockTbl) = t.n

@testset "Component 2: Open AbstractBondedKind, K=2..6, Multi-Family & Workflow (CPU)" begin
    @test BF.BondedPotential === BF.AbstractBondedKind
    @test BF._BONDED_GROUP_MAX == 16
    @test BF._BONDED_GROUP_MAX >= 8

    # Trait checks
    @test BF.bonded_arity(BF.HarmonicBondKind()) === Val(2)
    @test BF.bonded_arity(BF.FENEBondKind) === Val(2)
    @test BF.bonded_arity(BF.HarmonicAngleKind()) === Val(3)
    @test BF.bonded_arity(BF.FourierTorsionKind()) === Val(4)
    @test BF.bonded_arity(CMAP5TestKind()) === Val(5)
    @test BF.bonded_arity(HexChainTestKind()) === Val(6)
    @test BF.bonded_can_fail(BF.FENEBondKind) === true
    @test BF.bonded_can_fail(BF.FENEBondKind()) === true
    @test BF.bonded_can_fail(BF.HarmonicBondKind) === false
    @test BF.bonded_can_fail(CMAP5TestKind()) === false

    # bonded_fast_coeffs duck-typed check
    fake_fam = (fast_coeffs=(Float64[10.0], Float64[1.0]), fast_ptype=Int32[1])
    @test BF.bonded_fast_coeffs(BF.HarmonicBondKind(), fake_fam) === (fake_fam.fast_coeffs, fake_fam.fast_ptype)
    @test BF.bonded_fast_coeffs(CMAP5TestKind(), fake_fam) === (fake_fam.fast_coeffs, fake_fam.fast_ptype)

    # Built-in kinds through open eval_bonded_term + FD verification
    rng = MersenneTwister(1301)
    p2 = (SVector(0.0, 0.0, 0.0), SVector(0.95, 0.42, -0.31))
    _fd_check_bonded(BF.HarmonicBondKind(), ([250.0], [1.0]), Int32(1), p2)
    _fd_check_bonded(BF.FENEBondKind(), ([30.0], [1.8]), Int32(1), p2)

    p3 = (SVector(0.0, 0.0, 0.0), SVector(0.8, 0.5, -0.2), SVector(1.5, 1.3, 0.4))
    _fd_check_bonded(BF.HarmonicAngleKind(), ([45.0], [1.95]), Int32(1), p3)
    _fd_check_bonded(BF.CosineSquaredAngleKind(), ([30.0], [cos(2.0)]), Int32(1), p3)
    _fd_check_bonded(BF.UreyBradleyKind(), ([40.0], [1.9], [25.0], [1.7]), Int32(1), p3)

    p4 = (SVector(0.0, 0.0, 0.0), SVector(0.9, 0.2, 0.1), SVector(1.5, 1.1, -0.3), SVector(2.3, 0.8, 0.7))
    _fd_check_bonded(BF.HarmonicImproperKind(), ([18.0], [0.25]), Int32(1), p4)
    _fd_check_bonded(BF.RyckaertBellemansKind(), ([9.28], [12.16], [-13.12], [-3.06], [26.24], [-31.5]), Int32(1), p4)
    _fd_check_bonded(BF.FourierTorsionKind(), (Int32[0], Int32[2], [1.5, -0.4], [1.0, 3.0], [0.2, 0.5]), Int32(1), p4)

    # Open custom K = 2, 3, 4, 5 (CMAP-like), 6 kinds via eval_bonded_term + FD verification
    _fd_check_bonded(QuarticBondTestKind(), ([120.0], [-40.0], [15.0], [1.05]), Int32(1), p2)
    _fd_check_bonded(BondBondCrossTestKind(), ([18.5], [1.0], [1.1]), Int32(1), p3)
    _fd_check_bonded(QuadCrossTestKind(), ([12.0], [2.2]), Int32(1), p4)

    p5 = (SVector(0.0, 0.0, 0.0), SVector(0.9, 0.1, 0.2), SVector(1.6, 1.0, -0.2),
          SVector(2.4, 0.7, 0.8), SVector(3.1, 1.5, 0.3))
    _fd_check_bonded(CMAP5TestKind(), ([3.2], [-1.7], [0.4], [-0.6]), Int32(1), p5)

    p6 = (p5..., SVector(3.9, 0.9, -0.5))
    _fd_check_bonded(HexChainTestKind(), ([7.5],), Int32(1), p6)

    # Generic @generated _chain_positions across periodic boundaries for K = 5 and K = 6
    L = (5.0, 5.0, 5.0); h = (2.5, 2.5, 2.5)
    r6_wrapped = ntuple(a -> SVector(mod(p6[a][1] + 2.2, 5.0) - 2.5,
                                     mod(p6[a][2] - 2.1, 5.0) - 2.5,
                                     mod(p6[a][3] + 2.3, 5.0) - 2.5), 6)
    pos6_unw = BF._chain_positions(r6_wrapped, L, h)
    for a in 1:6
        @test pos6_unw[a] ≈ p6[a] atol=1e-12
    end

    # 12-family single-launch grouping + 20-family multi-chunk fallback
    make_mock_fam2(kind, n) = begin
        K = BF._arity_int(BF.bonded_arity(kind))
        (kind=kind, table=_MockTbl{K}(ntuple(_ -> Int32.(1:n), K), n),
         fast_coeffs=(Float32[1.0],),
         packed_atoms=Vector{NTuple{4,VecElement{Int32}}}(undef, K <= 4 ? n : 0),
         fast_ptype=Int32.(ones(Int32, n)), lE=zeros(Float32, n))
    end
    multifam_kinds = (
        BF.HarmonicBondKind(), QuarticBondTestKind(), BF.FENEBondKind(),
        BF.HarmonicAngleKind(), BF.CosineSquaredAngleKind(), BF.UreyBradleyKind(), BondBondCrossTestKind(),
        BF.FourierTorsionKind(), BF.HarmonicImproperKind(), BF.RyckaertBellemansKind(), QuadCrossTestKind(),
        CMAP5TestKind(),
    )
    fams12 = Tuple(make_mock_fam2(k, 16) for k in multifam_kinds)
    chunks12 = BF._bonded_direct_chunks(fams12, 128, false)
    @test length(chunks12) == 1             # all 12 families in ONE launch!
    @test chunks12[1][1] === true
    @test length(chunks12[1][2]) == 12
    # 12th family is K=5 CMAP -> uses table.atoms (NTuple{5}), not packed_atoms!
    @test chunks12[1][2][12][3] isa NTuple{5,Vector{Int32}}
    @test BF._bonded_n_terms(chunks12[1][2][12][3], chunks12[1][2][12][4]) == 16

    fams20 = Tuple(make_mock_fam2(multifam_kinds[mod1(i, 12)], 10) for i in 1:20)
    chunks20 = BF._bonded_direct_chunks(fams20, 128, false)
    @test length(chunks20) == 2             # automatic multi-chunk fallback: 16 + 4
    @test length(chunks20[1][2]) == 16
    @test length(chunks20[2][2]) == 4

    # Fixed64 conversion & error latching (CPU check, SoA (nslot, 3) layout)
    mock_fc = _MockFixed64Matrix(zeros(Int64, 8, 3), zeros(Int32, 15), Float32(1 << 30), 2.0^-30)
    v_i64 = BF._bonded_to_fixed64(mock_fc, 1.5f0)
    @test v_i64 == Int64(round(1.5f0 * Float32(1 << 30)))
    @test mock_fc.counts[5] == Int32(0)
    # Overflow latching
    v_ov = BF._bonded_to_fixed64(mock_fc, 1.0f20)
    @test v_ov == BF._BONDED_FX64_CLAMP_I64
    @test mock_fc.counts[5] == Int32(4)
    # Nonfinite latching overrides overflow
    v_nan = BF._bonded_to_fixed64(mock_fc, NaN32)
    @test v_nan == Int64(0)
    @test mock_fc.counts[5] == Int32(5)

    # Workflow open AbstractBondedForceSpec + custom 5-body :cmaps section compilation (CPU-only!)
    @test WF.BondedSectionForce === WF.AbstractBondedForceSpec
    @test HarmonicBondForce(k=10.0, r0=1.0) isa WF.AbstractBondedForceSpec
    @test HarmonicAngleForce(k=10.0, theta0=1.9) isa WF.AbstractBondedForceSpec
    @test CMAP5WorkflowForce(c1=1.0, c2=0.5) isa WF.AbstractBondedForceSpec
    @test WF.bonded_section(CMAP5WorkflowForce(c1=1.0, c2=0.5)) === :cmaps
    @test WF.bonded_kind(CMAP5WorkflowForce(c1=1.0, c2=0.5)) isa CMAP5TestKind
    @test WF.bonded_coeff_row(CMAP5WorkflowForce(c1=1.0, c2=0.5, phi0=0.2, psi0=-0.3)) == (1.0, 0.5, 0.2, -0.3)
    @test isdefined(WF, :bonded_device_coeffs)

    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 1.0, 0.0), (2.5, 1.0, 0.5), (3.2, 1.8, 0.2)]
    topo = Topology(
        bonds=[(1, 2), (2, 3), (3, 4), (4, 5)],
        angles=[(1, 2, 3), (2, 3, 4), (3, 4, 5)],
        metadata=Dict{Symbol,Any}(:cmaps => [(1, 2, 3, 4, 5)]),
    )
    sys = ParticleSystem(pts; box=PeriodicBox((10.0, 10.0, 10.0)), topology=topo)
    cf = WF.compile_forces(sys, Force[
        QuarticBondWorkflowForce(k2=100.0, k3=-20.0, k4=5.0, r0=1.0),
        HarmonicAngleForce(k=30.0, theta0=1.9),
        CMAP5WorkflowForce(c1=2.0, c2=-1.0, phi0=0.1, psi0=-0.2),
    ]; precision=:f64)
    specs = cf.metadata[:bonded_families]
    @test length(specs) == 3
    @test any(s -> s.kind isa QuarticBondTestKind, specs)
    @test any(s -> s.kind isa CMAP5TestKind && length(first(s.tuples)) == 5, specs)
end

@testset "Component 6B: Physics-Agnostic AuxiliaryDOFSpec (CPU)" begin
    AX = _AUX_MOD
    # Constraints validation
    @test AX.NoAuxConstraint() isa AX.AbstractAuxConstraint
    @test AX.SumConstraint(0.0) isa AX.AbstractAuxConstraint
    @test AX.HardWallConstraint(-1.0, 1.0) isa AX.AbstractAuxConstraint
    @test AX.aux_constraint_dof(AX.NoAuxConstraint(), 8) == 8
    @test AX.aux_constraint_dof(AX.SumConstraint(0.0), 8) == 7
    @test AX.aux_constraint_dof(AX.HardWallConstraint(-1.0, 1.0), 8) == 8
    @test_throws ArgumentError AX.HardWallConstraint(2.0, 1.0)
    @test_throws ArgumentError AX.SumConstraint(NaN)

    # Host construction, fields, kinetic energy, temperature, frozen DOF
    s0 = [0.2, -0.5, 0.3, 0.0]
    vs0 = [1.0, -2.0, 1.0, 5.0]
    masses = [2.0, 0.5, 1.0, Inf]  # 4th DOF frozen (inv_mass == 0)
    spec = AX.AuxiliaryDOFSpec(;
        name=:aux_charges, s=s0, vs=vs0, mass=masses,
        thermostat=:nve, gamma=0.0, kT=0.5, seed=0x1234,
        constraint=AX.SumConstraint(0.0), couple_to_charge=true, mc_mode=:keep,
    )
    @test spec isa AX.AuxiliaryDOFSpec{Float64, AX.SumConstraint{Float64}}
    @test spec.name === :aux_charges
    @test spec.couple_to_charge === true
    @test spec.mc_mode === :keep
    @test spec.inv_mass[4] == 0.0
    @test length(spec) == 4
    @test AX.aux_dof(spec) == 2  # 3 active - 1 SumConstraint
    # Kinetic energy ignores frozen 4th DOF: 0.5*(2*1^2 + 0.5*(-2)^2 + 1*1^2) = 2.5
    @test AX.aux_kinetic_energy(spec) ≈ 2.5 rtol=1e-14
    @test AX.aux_temperature(spec) ≈ 2.5 rtol=1e-14
    @test AX.aux_fingerprint(spec) == AX.aux_fingerprint(spec)
    spec_copy = AX.to_host(spec)
    @test spec_copy.s == spec.s && spec_copy.inv_mass == spec.inv_mass

    # Symplectic NVE conservation with heterogeneous masses + SumConstraint(target = 1.25)
    rng = MersenneTwister(601)
    n = 12
    m_het = 0.5 .+ 1.5 .* rand(rng, n)
    s_init = randn(rng, n)
    v_init = randn(rng, n)
    spec_sum = AX.AuxiliaryDOFSpec(;
        name=:sum_nve, s=s_init, vs=v_init, mass=m_het,
        thermostat=:nve, constraint=AX.SumConstraint(1.25),
    )
    AX.apply_aux_constraint!(spec_sum.constraint, spec_sum.s, spec_sum.vs, spec_sum.inv_mass)
    @test sum(spec_sum.s) ≈ 1.25 atol=1e-13
    @test abs(sum(spec_sum.vs)) < 1e-13
    # Quadratic potential U(s) = ½ ∑ k_i (s_i - s0_i)^2
    k_aux = 1.0 .+ 2.0 .* rand(rng, n)
    s_eq = randn(rng, n)
    aux_force!(fs, s) = (@inbounds for i in eachindex(fs); fs[i] = -k_aux[i] * (s[i] - s_eq[i]); end)
    aux_pot(s) = 0.5 * sum(k_aux[i] * (s[i] - s_eq[i])^2 for i in eachindex(s))
    aux_force!(spec_sum.fs, spec_sum.s)
    E0 = AX.aux_kinetic_energy(spec_sum) + aux_pot(spec_sum.s)
    max_dE = 0.0; max_sum_err = 0.0; max_vsum_err = 0.0
    for step in 1:2000
        AX.aux_step_host!(spec_sum, 0.002; force_fn=aux_force!, step=step)
        E = AX.aux_kinetic_energy(spec_sum) + aux_pot(spec_sum.s)
        max_dE = max(max_dE, abs(E - E0))
        max_sum_err = max(max_sum_err, abs(sum(spec_sum.s) - 1.25))
        max_vsum_err = max(max_vsum_err, abs(sum(spec_sum.vs)))
    end
    @test max_sum_err < 1e-12
    @test max_vsum_err < 1e-12
    @test max_dE / abs(E0) < 1e-4

    # HardWallConstraint: strict bounds + elastic energy conservation in free box
    spec_hw = AX.AuxiliaryDOFSpec(;
        name=:lambda_wall, s=[0.1, 0.5, 0.9], vs=[-3.2, 2.7, 4.1], mass=1.0,
        thermostat=:nve, constraint=AX.HardWallConstraint(0.0, 1.0),
    )
    K0_hw = AX.aux_kinetic_energy(spec_hw)
    for step in 1:500
        AX.aux_step_host!(spec_hw, 0.01; step=step)
        @test all(x -> 0.0 <= x <= 1.0, spec_hw.s)
    end
    @test AX.aux_kinetic_energy(spec_hw) ≈ K0_hw rtol=1e-13

    # Langevin BAOAB equipartition & Philox reproducibility
    kT_target = 0.75
    spec_lan = AX.AuxiliaryDOFSpec(;
        name=:aux_baoab, s=zeros(32), vs=zeros(32), mass=1.0,
        thermostat=:langevin_baoab, gamma=2.0, kT=kT_target, seed=0xabcd,
        constraint=AX.SumConstraint(0.0),
    )
    spec_lan2 = AX.AuxiliaryDOFSpec(;
        name=:aux_baoab, s=zeros(32), vs=zeros(32), mass=1.0,
        thermostat=:langevin_baoab, gamma=2.0, kT=kT_target, seed=0xabcd,
        constraint=AX.SumConstraint(0.0),
    )
    f_harm!(fs, s) = (@inbounds for i in eachindex(fs); fs[i] = -4.0 * s[i]; end)
    T_acc = 0.0; n_samp = 0
    for step in 1:4000
        AX.aux_step_host!(spec_lan, 0.02; force_fn=f_harm!, step=step)
        if step <= 50
            AX.aux_step_host!(spec_lan2, 0.02; force_fn=f_harm!, step=step)
            step == 50 && (@test spec_lan.s == spec_lan2.s && spec_lan.vs == spec_lan2.vs)
        end
        if step > 500
            T_acc += AX.aux_temperature(spec_lan)
            n_samp += 1
        end
    end
    @test abs(T_acc / n_samp - kT_target) / kT_target < 0.06
    @test abs(sum(spec_lan.s)) < 1e-12
end

@testset "Component 7D: Ring-Polymer MD, Contraction & Multi-Replica (CPU)" begin
    PM = _PIMD_MOD

    # 1. Normal-mode orthogonality & exact spring diagonalization for all fast bead counts
    for P in (1, 2, 4, 6, 8, 12, 16, 24, 32, 64)
        spec = PM.RingPolymerSpec(; n_beads=P, temperature=0.5, hbar=1.0, kB=1.0)
        C = PM.normal_mode_matrix(P, Float64)
        @test C' * C ≈ I(P) atol=1e-12
        ω = PM.normal_mode_frequencies(spec)
        @test ω[1] == 0.0
        # Build explicit bead-space ring-polymer Hessian K_ring = ω_P^2 * (2I - shift_+ - shift_-)
        ωP = PM.ring_polymer_omega_p(spec)
        K_ring = zeros(Float64, P, P)
        if P > 1
            for j in 1:P
                jp = mod1(j + 1, P)
                K_ring[j, j] += 2.0 * ωP^2
                K_ring[j, jp] -= ωP^2
                K_ring[jp, j] -= ωP^2
            end
        end
        D_nm = C' * K_ring * C
        @test D_nm ≈ Diagonal(ω .^ 2) atol=1e-9 * max(1.0, ωP^2)

        # Symplecticity det(R_k) == 1 for both :exact and :cayley propagators
        for prop in (:exact, :cayley)
            sp = PM.RingPolymerSpec(; n_beads=P, temperature=0.5, propagator=prop)
            r11, r12, r21, r22 = PM.normal_mode_propagator(sp, 0.005, Float64)
            for k in 1:P
                @test r11[k] * r22[k] - r12[k] * r21[k] ≈ 1.0 atol=1e-13
            end
        end
    end

    # 2. Markland-Manolopoulos contraction identities + exact FD force parity across PBC
    rng = MersenneTwister(704)
    for (P, Pc) in ((16, 1), (12, 5), (32, 4), (32, 6), (64, 6))
        Tc, Tp = PM.contraction_matrix(P, Pc, Float64)
        @test size(Tc) == (Pc, P)
        @test size(Tp) == (P, Pc)
        @test all(x -> isapprox(x, 1.0; atol=1e-13), sum(Tc; dims=2))
        @test Tc * Tp ≈ I(Pc) atol=1e-12

        # Exact FD gradient check on nonlinear slow potential with PBC-straddling beads!
        L = 4.0
        sp = PM.RingPolymerSpec(; n_beads=P, temperature=0.5, n_contract=Pc)
        st = PM.RingPolymerState(sp, 3, 3, Float64; box=(L, L, L))
        # Place atom 1 right across the periodic boundary x = ±L/2
        for i in 1:3, b in 1:P
            base = i == 1 ? 1.98 : (0.5 * i)
            st.rx[i, b] = PM._pimd_wrap(base + 0.06 * randn(rng), L, inv(L))
            st.ry[i, b] = PM._pimd_wrap(-1.97 + 0.06 * randn(rng), L, inv(L))
            st.rz[i, b] = PM._pimd_wrap(0.3 + 0.06 * randn(rng), L, inv(L))
        end
        # Smooth periodic slow potential V_slow(x,y,z) = ∑_i [cos(2π x/L) + 0.7 sin(2π y/L) + 0.5 cos(2π (x-z)/L)]
        kL = 2π / L
        function slow_eval!(fx, fy, fz, rx, ry, rz, box; compute_energy=false, compute_virial=false)
            U = 0.0
            @inbounds for i in eachindex(rx)
                x = rx[i]; y = ry[i]; z = rz[i]
                U += cos(kL * x) + 0.7 * sin(kL * y) + 0.5 * cos(kL * (x - z))
                fx[i] = kL * sin(kL * x) + 0.5 * kL * sin(kL * (x - z))
                fy[i] = -0.7 * kL * cos(kL * y)
                fz[i] = -0.5 * kL * sin(kL * (x - z))
            end
            return U, 0.0
        end
        fill!(st.fx, 0.0); fill!(st.fy, 0.0); fill!(st.fz, 0.0)
        PM.pimd_contract_positions!(st)
        PM._eval_beads!(st.fx_c, st.fy_c, st.fz_c, st.rx_c, st.ry_c, st.rz_c, st.box,
                        st.slow_energies, st.slow_virials, slow_eval!, Val(3);
                        batched=false, compute_energy=true, compute_virial=false)
        PM.pimd_project_forces!(st)
        # Compare analytic projected force on atom 1 (straddling PBC!) against central FD of U_eff = (P/Pc)*∑_c V_slow(q_c)
        eps_fd = 1e-6
        function eval_Ueff()
            PM.pimd_contract_positions!(st)
            Usum = 0.0
            for c in 1:Pc
                for i in 1:3
                    x = st.rx_c[i, c]; y = st.ry_c[i, c]; z = st.rz_c[i, c]
                    Usum += cos(kL * x) + 0.7 * sin(kL * y) + 0.5 * cos(kL * (x - z))
                end
            end
            return (P / Pc) * Usum
        end
        for b in (1, 2, P)
            old_x = st.rx[1, b]
            st.rx[1, b] = PM._pimd_wrap(old_x + eps_fd, L, inv(L)); Up = eval_Ueff()
            st.rx[1, b] = PM._pimd_wrap(old_x - eps_fd, L, inv(L)); Um = eval_Ueff()
            st.rx[1, b] = old_x
            @test st.fx[1, b] ≈ -(Up - Um) / (2 * eps_fd) atol=1e-7 rtol=1e-7
        end
    end

    # 3. Microcanonical RPMD exact ring-polymer Hamiltonian conservation (:exact and :cayley)
    for prop in (:exact, :cayley)
        P = 8; Ω = 2.0; kT = 0.5
        sp = PM.RingPolymerSpec(; n_beads=P, temperature=kT, mode=:rpmd, propagator=prop)
        st = PM.RingPolymerState(sp, 4, 3, Float64; mass=1.0)
        PM.initialize_beads_from_positions!(st, [0.1, -0.2, 0.3, -0.1], [0.2, 0.1, -0.3, 0.2],
                                            [-0.1, 0.3, 0.2, -0.2]; spread_sigma=0.08)
        PM.initialize_ring_polymer_velocities!(st)
        function anharm_force!(fx, fy, fz, rx, ry, rz, box; compute_energy=false, compute_virial=false)
            U = 0.0; W = 0.0
            @inbounds for i in eachindex(rx)
                x = rx[i]; y = ry[i]; z = rz[i]
                r2 = x*x + y*y + z*z
                # V(r) = ½ Ω² r² + 0.25 r⁴
                U += 0.5 * Ω^2 * r2 + 0.25 * r2 * r2
                fac = -(Ω^2 + r2)
                fx[i] = fac * x; fy[i] = fac * y; fz[i] = fac * z
                W += x * fx[i] + y * fy[i] + z * fz[i]
            end
            return U, W
        end
        function rpmd_hamiltonian(state)
            ωP = PM.ring_polymer_omega_p(state.spec)
            K = 0.5 * sum(state.mass[i] * (state.vx[i, b]^2 + state.vy[i, b]^2 + state.vz[i, b]^2)
                          for i in 1:PM.n_atoms(state), b in 1:PM.n_beads(state))
            Vspr = 0.0
            for i in 1:PM.n_atoms(state), b in 1:PM.n_beads(state)
                bp = mod1(b + 1, PM.n_beads(state))
                dx = state.rx[i, b] - state.rx[i, bp]
                dy = state.ry[i, b] - state.ry[i, bp]
                dz = state.rz[i, b] - state.rz[i, bp]
                Vspr += 0.5 * state.mass[i] * ωP^2 * (dx*dx + dy*dy + dz*dz)
            end
            Vext = sum(state.bead_energies)
            return K + Vspr + Vext
        end
        PM.evaluate_pimd_forces!(st, anharm_force!; compute_energy=true, compute_virial=true)
        H0 = rpmd_hamiltonian(st)
        max_rel = 0.0
        for _ in 1:400
            PM.step_pimd!(st, anharm_force!, 0.002; compute_observables=true)
            max_rel = max(max_rel, abs(rpmd_hamiltonian(st) - H0) / abs(H0))
        end
        @test max_rel < 2e-4
    end

    # 4. TRPMD leaves free-particle centroid momentum strictly unperturbed
    sp_tr = PM.RingPolymerSpec(; n_beads=8, temperature=1.0, mode=:trpmd, trpmd_lambda=0.5)
    st_tr = PM.RingPolymerState(sp_tr, 2, 3, Float64; mass=1.0)
    PM.initialize_ring_polymer_velocities!(st_tr)
    vcent0 = [sum(st_tr.vx[i, :]) / 8 for i in 1:2]
    zero_f!(fx, fy, fz, rx, ry, rz, box; compute_energy=false, compute_virial=false) =
        (fill!(fx, 0.0); fill!(fy, 0.0); fill!(fz, 0.0); (0.0, 0.0))
    PM.run_pimd!(st_tr, zero_f!, 0.01, 50; sample_every=50)
    vcent1 = [sum(st_tr.vx[i, :]) / 8 for i in 1:2]
    @test vcent1 ≈ vcent0 atol=1e-12
    # Exact ideal-gas quantum virial pressure = N * kT / V
    st_id = PM.RingPolymerState(PM.RingPolymerSpec(; n_beads=8, temperature=1.2), 5, 3, Float64; box=(4.0, 4.0, 4.0))
    @test PM.quantum_virial_pressure(st_id, 0.0) ≈ (5 * 1.2) / 64.0 rtol=1e-14

    # 5. Exact Quantum Harmonic Oscillator energy (strong quantum regime βħΩ = 8!)
    # Compare finite-P exact analytical formula AND continuum ½ħΩ coth(βħΩ/2) under :pile_l and :pile_g!
    Ω = 4.0; kT = 0.5; hbar = 1.0; P = 16; N_osc = 64
    function harm3d_batched!(fx, fy, fz, rx, ry, rz, box, P_b; compute_energy=false, compute_virial=false)
        N_a = length(rx) ÷ P_b
        es = zeros(Float64, P_b); ws = zeros(Float64, P_b)
        k = Ω * Ω
        @inbounds for b in 1:P_b
            off = (b - 1) * N_a
            ub = 0.0; wb = 0.0
            for i in 1:N_a
                idx = off + i
                x = rx[idx]; y = ry[idx]; z = rz[idx]
                fx[idx] = -k * x; fy[idx] = -k * y; fz[idx] = -k * z
                if compute_energy
                    ub += 0.5 * k * (x*x + y*y + z*z)
                end
                if compute_virial
                    wb -= k * (x*x + y*y + z*z)
                end
            end
            es[b] = ub; ws[b] = wb
        end
        return es, ws
    end
    # Exact finite-P analytical energy per 1D oscillator: E_P = kT * ∑_{k=0}^{P-1} Ω^2 / (ω_k^2 + Ω^2)
    sp_qho = PM.RingPolymerSpec(; n_beads=P, temperature=kT, hbar=hbar, kB=1.0,
                                mode=:pile_l, tau_centroid=0.25, seed=0x7777)
    ω_qho = PM.normal_mode_frequencies(sp_qho)
    E_exact_P_1d = kT * sum(Ω^2 / (wk^2 + Ω^2) for wk in ω_qho)
    E_exact_cont_1d = 0.5 * hbar * Ω * coth(0.5 * hbar * Ω / kT)
    # O((βħΩ/P)^2) Trotter convergence: ~3% at P=16, < 0.25% at P=64
    @test abs(E_exact_P_1d - E_exact_cont_1d) / E_exact_cont_1d < 0.035
    ω_qho64 = PM.normal_mode_frequencies(PM.RingPolymerSpec(; n_beads=64, temperature=kT, hbar=hbar, kB=1.0))
    E_exact_P64_1d = kT * sum(Ω^2 / (wk^2 + Ω^2) for wk in ω_qho64)
    @test abs(E_exact_P64_1d - E_exact_cont_1d) / E_exact_cont_1d < 0.0025

    for mode in (:pile_l, :pile_g)
        sp_m = PM.RingPolymerSpec(; n_beads=P, temperature=kT, hbar=hbar, kB=1.0,
                                  mode=mode, tau_centroid=0.25, seed=0x7777)
        st_m = PM.RingPolymerState(sp_m, N_osc, 3, Float64; mass=1.0)
        PM.initialize_ring_polymer_velocities!(st_m)
        samples = PM.run_pimd!(st_m, harm3d_batched!, 0.02, 1200;
                               batched=true, equil_steps=300, sample_every=2)
        mean_V_1d = sum(s.potential_energy for s in samples) / (length(samples) * 3 * N_osc)
        mean_Kcv_1d = sum(s.kinetic_energy_cv for s in samples) / (length(samples) * 3 * N_osc)
        mean_Etot_1d = sum(s.total_energy_cv for s in samples) / (length(samples) * 3 * N_osc)
        mean_rg = sum(s.radius_of_gyration for s in samples) / length(samples)
        @test abs(mean_V_1d - 0.5 * E_exact_P_1d) / (0.5 * E_exact_P_1d) < 0.04
        @test abs(mean_Kcv_1d - 0.5 * E_exact_P_1d) / (0.5 * E_exact_P_1d) < 0.04
        @test abs(mean_Etot_1d - E_exact_cont_1d) / E_exact_cont_1d < 0.05
        @test mean_rg > 0.1  # significant quantum delocalization
    end

    # 6. Batched vs per-bead bit-exact parity + contraction on split harmonic oscillator
    sp_c = PM.RingPolymerSpec(; n_beads=16, temperature=0.5, mode=:pile_l, tau_centroid=0.5,
                              n_contract=4, seed=0x9999)
    st_b1 = PM.RingPolymerState(sp_c, 8, 3, Float64)
    st_b2 = PM.RingPolymerState(sp_c, 8, 3, Float64)
    PM.initialize_ring_polymer_velocities!(st_b1)
    PM.initialize_ring_polymer_velocities!(st_b2)
    function fast_per_bead!(fx, fy, fz, rx, ry, rz, box; compute_energy=false, compute_virial=false)
        U = 0.0
        @inbounds for i in eachindex(rx)
            fx[i] = -9.0 * rx[i]; fy[i] = -9.0 * ry[i]; fz[i] = -9.0 * rz[i]
            compute_energy && (U += 4.5 * (rx[i]^2 + ry[i]^2 + rz[i]^2))
        end
        return U, -2.0 * U
    end
    function fast_batched!(fx, fy, fz, rx, ry, rz, box, P_b; compute_energy=false, compute_virial=false)
        N_a = length(rx) ÷ P_b
        es = zeros(Float64, P_b); ws = zeros(Float64, P_b)
        @inbounds for b in 1:P_b
            off = (b - 1) * N_a; ub = 0.0
            for i in 1:N_a
                idx = off + i
                fx[idx] = -9.0 * rx[idx]; fy[idx] = -9.0 * ry[idx]; fz[idx] = -9.0 * rz[idx]
                compute_energy && (ub += 4.5 * (rx[idx]^2 + ry[idx]^2 + rz[idx]^2))
            end
            es[b] = ub; ws[b] = -2.0 * ub
        end
        return es, ws
    end
    function slow_per_bead!(fx, fy, fz, rx, ry, rz, box; compute_energy=false, compute_virial=false)
        U = 0.0
        @inbounds for i in eachindex(rx)
            fx[i] = -1.0 * rx[i]; fy[i] = -1.0 * ry[i]; fz[i] = -1.0 * rz[i]
            compute_energy && (U += 0.5 * (rx[i]^2 + ry[i]^2 + rz[i]^2))
        end
        return U, -2.0 * U
    end
    s1 = PM.run_pimd!(st_b1, fast_per_bead!, 0.01, 20; slow_force_fn! = slow_per_bead!, batched=false)
    s2 = PM.run_pimd!(st_b2, fast_batched!, 0.01, 20; slow_force_fn! = slow_per_bead!,
                      batched=true, slow_batched=false)
    @test st_b1.rx ≈ st_b2.rx atol=1e-13
    @test s1[end].total_energy_cv ≈ s2[end].total_energy_cv atol=1e-13

    # Batched scalar total-sum return contract matches per-bead vector return exactly
    st_b3 = PM.RingPolymerState(sp_c, 8, 3, Float64)
    PM.initialize_ring_polymer_velocities!(st_b3)
    function fast_batched_scalar!(fx, fy, fz, rx, ry, rz, box, P_b; compute_energy=false, compute_virial=false)
        es, ws = fast_batched!(fx, fy, fz, rx, ry, rz, box, P_b; compute_energy=compute_energy, compute_virial=compute_virial)
        return sum(es), sum(ws)
    end
    s3 = PM.run_pimd!(st_b3, fast_batched_scalar!, 0.01, 20; slow_force_fn! = slow_per_bead!,
                      batched=true, slow_batched=false)
    @test st_b3.rx ≈ st_b1.rx atol=1e-13
    @test s3[end].potential_energy ≈ s1[end].potential_energy atol=1e-13
    @test s3[end].virial_trace ≈ s1[end].virial_trace atol=1e-13
    @test s3[end].total_energy_cv ≈ s1[end].total_energy_cv atol=1e-13

    # SMEM launch config guard against 48 KiB device limit across bead counts & precisions
    for T_sm in (Float32, Float64), P_sm in (4, 8, 16, 32, 64, 96, 128)
        th0, sh0 = PM._pimd_smem_launch_config(T_sm, P_sm, 4; max_smem=49152)
        @test th0 >= 1 && sh0 <= 49152 && sh0 == 4 * th0 * P_sm * sizeof(T_sm)
    end
    for T_sm in (Float32, Float64), P_sm in (4, 8, 16, 32, 64)
        th1, sh1 = PM._pimd_smem_launch_config(T_sm, P_sm, 2; max_smem=49152)
        @test th1 >= 32 && (th1 % 32 == 0) && sh1 <= 49152
    end
    @test_throws ArgumentError PM._pimd_smem_launch_config(Float64, 2000, 4; max_smem=49152)
    @test_throws ArgumentError PM._pimd_smem_launch_config(Float64, 128, 2; max_smem=49152)
    @test isfinite(PM.primitive_kinetic_energy(st_b1))
    @test isfinite(PM.centroid_virial_kinetic_energy(st_b1))
    @test isfinite(PM.ring_polymer_radius_of_gyration(st_b1))
    @test PM.spatial_dim(st_b1) == 3

    # 7. Multi-replica BatchedReplicaState energy conservation across R = 8 replicas
    rep = PM.BatchedReplicaState(6, 8, 3, Float64; mass=1.5)
    @test PM.n_replicas(rep) == 8
    rep.rx .= randn(MersenneTwister(88), 6, 8)
    rep.ry .= randn(MersenneTwister(89), 6, 8)
    rep.rz .= randn(MersenneTwister(90), 6, 8)
    rep.vx .= 0.5 .* randn(MersenneTwister(91), 6, 8)
    rep.vy .= 0.5 .* randn(MersenneTwister(92), 6, 8)
    rep.vz .= 0.5 .* randn(MersenneTwister(93), 6, 8)
    PM._eval_beads!(rep.fx, rep.fy, rep.fz, rep.rx, rep.ry, rep.rz, rep.box,
                    rep.energies, rep.virials, fast_batched!, Val(3);
                    batched=true, compute_energy=true, compute_virial=false)
    E_rep0 = [rep.energies[r] + 0.5 * 1.5 * sum(rep.vx[i, r]^2 + rep.vy[i, r]^2 + rep.vz[i, r]^2 for i in 1:6) for r in 1:8]
    for _ in 1:200
        PM.step_replicas!(rep, fast_batched!, 0.002; compute_energy=true)
    end
    E_rep1 = [rep.energies[r] + 0.5 * 1.5 * sum(rep.vx[i, r]^2 + rep.vy[i, r]^2 + rep.vz[i, r]^2 for i in 1:6) for r in 1:8]
    @test maximum(abs.(E_rep1 .- E_rep0) ./ abs.(E_rep0)) < 1e-4
end

@testset "Component 11.2-11.3: FloatFloat SFU & 3-Lane Cross-Product Accuracy (CPU)" begin
    FF = RW.FloatFloat
    rng = MersenneTwister(1123)

    # ff_sqrt / sqrt and ff_rsqrt / rsqrt across wide dynamic range + subnormal + zero + negative
    test_vals = vcat(
        [1e-30, 1e-20, 1e-12, 1e-6, 0.01, 0.5, 1.0, 2.0, π, 100.0, 1e10, 1e24, 1e30],
        exp.(range(log(1e-25), log(1e25); length=100)) .* (1.0 .+ 1e-9 .* randn(rng, 100)),
    )
    max_sqrt_rel = 0.0
    max_rsqrt_rel = 0.0
    for v in test_vals
        x = FF(v)
        s = RW.ff_sqrt(x)
        rs = RW.ff_rsqrt(x)
        @test s == sqrt(x)
        @test rs == RW.rsqrt(x)
        max_sqrt_rel = max(max_sqrt_rel, abs(Float64(s) - sqrt(v)) / sqrt(v))
        max_rsqrt_rel = max(max_rsqrt_rel, abs(Float64(rs) - inv(sqrt(v))) / inv(sqrt(v)))
    end
    @test max_sqrt_rel < 5e-14
    @test max_rsqrt_rel < 5e-14

    # Positive subnormal guard & edge cases
    sub_x = FF(Float32(1e-41), 0.0f0)
    @test isfinite(RW.ff_sqrt(sub_x)) && isapprox(Float64(RW.ff_sqrt(sub_x)), sqrt(Float64(sub_x)); rtol=1e-6)
    @test isfinite(RW.ff_rsqrt(sub_x)) && isapprox(Float64(RW.ff_rsqrt(sub_x)), inv(sqrt(Float64(sub_x))); rtol=1e-6)
    @test RW.ff_sqrt(FF(0.0f0, 0.0f0)) == FF(0.0f0, 0.0f0)
    @test isnan(RW.ff_sqrt(FF(-1.0f0, 0.0f0)))
    @test isnan(RW.ff_rsqrt(FF(0.0f0, 0.0f0)))
    @test isnan(RW.ff_rsqrt(FF(-1.0f0, 0.0f0)))

    # Positive sum-of-squares helpers (quick_two_sum renormalization)
    max_norm_rel = 0.0
    max_sq2_rel = 0.0
    for _ in 1:200
        a = randn(rng) * 10.0^rand(rng, -5:5)
        b = randn(rng) * 10.0^rand(rng, -5:5)
        c = randn(rng) * 10.0^rand(rng, -5:5)
        n2_ff = RW.ff_norm2(FF(a), FF(b), FF(c))
        n2_ref = a*a + b*b + c*c
        max_norm_rel = max(max_norm_rel, abs(Float64(n2_ff) - n2_ref) / n2_ref)
        s2_ff = RW.ff_sum_sq2(FF(a), FF(b))
        s2_ref = a*a + b*b
        max_sq2_rel = max(max_sq2_rel, abs(Float64(s2_ff) - s2_ref) / s2_ref)
        @test Float64(RW.ff_sqr(FF(a))) ≈ a * a rtol=1e-13
    end
    @test max_norm_rel < 5e-14
    @test max_sq2_rel < 5e-14

    # 3-lane-split DF64 cross-product helper parity vs Float64 cross product
    max_cross_err = 0.0
    for _ in 1:100
        u = SVector{3,Float64}(randn(rng, 3))
        v = SVector{3,Float64}(randn(rng, 3))
        ref = cross(u, v)
        cx = RW._warp_ff_cross3_comp(FF(u[1]), FF(u[2]), FF(u[3]), FF(v[1]), FF(v[2]), FF(v[3]), Int32(0))
        cy = RW._warp_ff_cross3_comp(FF(u[1]), FF(u[2]), FF(u[3]), FF(v[1]), FF(v[2]), FF(v[3]), Int32(1))
        cz = RW._warp_ff_cross3_comp(FF(u[1]), FF(u[2]), FF(u[3]), FF(v[1]), FF(v[2]), FF(v[3]), Int32(2))
        got = SVector(Float64(cx), Float64(cy), Float64(cz))
        max_cross_err = max(max_cross_err, norm(got - ref) / max(norm(ref), 1e-12))
    end
    @test max_cross_err < 1e-12
end

@testset "Module Hygiene for AuxiliaryDOF & PIMD (CPU)" begin
    @test isempty(Test.detect_ambiguities(_AUX_MOD; recursive=true))
    @test isempty(Test.detect_ambiguities(_PIMD_MOD; recursive=true))
    # Every exported symbol of PIMD is defined and exercised
    for sym in names(_PIMD_MOD)
        @test isdefined(_PIMD_MOD, sym)
    end
    # Exercise remaining exported helpers for 100% export coverage
    sp = _PIMD_MOD.RingPolymerSpec(; n_beads=4, temperature=1.0)
    @test _PIMD_MOD.pimd_kT(sp) == 1.0
    @test _PIMD_MOD.PIMD_MODES == (:pile_l, :pile_g, :trpmd, :rpmd)
    @test _PIMD_MOD.PIMD_PROPAGATORS == (:exact, :cayley)
    @test 16 in _PIMD_MOD.PIMD_FAST_BEADS
    c1, c2, cc = _PIMD_MOD.normal_mode_thermostat_coeffs(sp, 0.01)
    @test length(c1) == 4 && length(c2) == 4 && cc == 1.0
    st = _PIMD_MOD.RingPolymerState(sp, 2, 2, Float64)
    _PIMD_MOD.update_propagator!(st, 0.005)
    @test st.dt_cached == 0.005
    _PIMD_MOD.pimd_kick_half!(st, 0.005)
    _PIMD_MOD.pimd_normal_mode_step!(st, 0.005)
    obs = _PIMD_MOD.pimd_observables(st)
    @test obs isa _PIMD_MOD.PIMDObservables
    @test isdefined(_AUX_MOD, :to_device)
    @test isdefined(_AUX_MOD, :project_aux_forces!)
end
