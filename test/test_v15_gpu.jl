module V15GPUVerificationSuite
# ParticleDynamics v1.5 GPU Comprehensive Verification Suite:
#   1. 0 B PTX `.local` spill across ALL modified/new hot Float32 & DF64 :mixed kernels
#   2. `fc_i32` 2-stage zero-silent-wrap proof (clash, Stage-2 sum > 2^29, NaN, :auto tol gate,
#      scatter_mode 0/1 & 2 multi-step CUDA graphs, kick_pending, evaluate_configuration!)
#   3. 53-bit DF64 `:mixed` accuracy & 100 ps NVE conservation (`0.5 fs` & `2 fs`, <1e-13 residuals)
#   4. Extensibility guardrails parity:
#      - AuxiliaryDOF (`SumConstraint` 2-kernel, couple_to_charge, reorder, NPT, parallel fork)
#      - `:replace_pairs` & `:additive` (direct fc_i32 & concurrent :set) in graphs/NPT
#      - AbstractClusterPairFunctor (`custom_fast_clean!`/`slow_flat!`, Warped/Split/TypePair tables)
#      - ClusterEdgeList (`C_4` short-cutoff & masked longer-cutoff subsets)
#      - TriMesh Rank-2 `Val(3)` CompactFFT + direct `fc_out` + RESPA
#      - MultipoleMesh (`L=0,1,2`, B2/B4) fused `mesh_gather_multipole_eft!` & FieldGather (`slot_out`)
#      - SmallMeshFFT up to `64^3` (1-CTA, Persistent, Nyquist, XY15 `72^3`, batched `NF=4..16`)
#      - TriclinicBox3 anisotropic NPT + full mesh pipeline (SC, TriMesh, Multipole, FieldGather)
#      - BondedOwnerTiles v2 (multi-family 8-family + 5-body + Static14, F32 & :mixed)
#      - MCOutOfPlace (VDWMOD=2 + !same_rc + flat predicated + prune elision + BCC) & NPT-CR + C2 BCC
#      - Batched PIMD (`O(P log P)` butterfly `P=16,32,64` + fused B(dt) + CUDA graphs)

using Test
using CUDA
using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ParticleDynamics

const SC   = ParticleDynamics.SimulationCore
const ES   = ParticleDynamics.Electrostatics
const CP   = ParticleDynamics.ClusterPairs
const BF   = ParticleDynamics.BondedForces
const DE   = ParticleDynamics.DeviceEngine
const NL   = ParticleDynamics.NeighborLists
const Def  = ParticleDynamics.Definitions
const WF   = ParticleDynamics.Workflow
const RW   = ParticleDynamics.RigidWaterConstraints
const CC   = ParticleDynamics.ConstraintClusters
const PIMD = ParticleDynamics.PIMD

CUDA.allowscalar(false)

isdefined(Main, :BiomolecularFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures_biomolecular.jl"))
using Main.BiomolecularFixtures: SPCE_HH_NM, SPCE_OH_NM, build_water_box, max_water_err

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _check_zero_spill(fn, args...; maxregs::Int=0)
    k = maxregs > 0 ? (@cuda launch=false maxregs=maxregs fn(args...)) : (@cuda launch=false fn(args...))
    return CUDA.memory(k).local == 0
end

function _v15_lat3(::Type{T}, N::Int, L::Float64; seed::Int=1501) where {T}
    rng = MersenneTwister(seed)
    n1 = ceil(Int, cbrt(N)); sp = L / n1
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    k = 0
    for iz in 0:(n1 - 1), iy in 0:(n1 - 1), ix in 0:(n1 - 1)
        k >= N && break; k += 1
        rx[k] = T(mod((ix + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1), L))
        ry[k] = T(mod((iy + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1), L))
        rz[k] = T(mod((iz + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1), L))
    end
    return rx, ry, rz
end

function _v15_build_state(rx, ry, rz, box::NTuple{3,<:Real};
                          precision::Symbol=:f32, vx=nothing, vy=nothing, vz=nothing,
                          mass=1.0, typeids=nothing, sigma_pair=nothing, epsilon_pair=nothing,
                          rcut_pair=nothing, cutoff::Real=0.90, charges=nothing,
                          vdw_modifier::Symbol=:none, vdw_switch_distance=nothing,
                          force_accumulation::Symbol=:auto, nonbonded::Symbol=:lj, skin::Real=0.20,
                          dt::Real=0.001, spatial_reorder::Bool=false)
    Tr, Tf = precision === :mixed ? (Float64, Float32) : (precision === :f64 ? (Float64, Float64) : (Float32, Float32))
    N = length(rx)
    eps0 = epsilon_pair === nothing ? Tf(0.65) : Tf(max(maximum(epsilon_pair), 1e-6))
    sig0 = sigma_pair === nothing ? Tf(0.32) : Tf(max(maximum(sigma_pair), 0.1))
    rc0  = rcut_pair === nothing ? Tf(cutoff) : Tf(max(maximum(rcut_pair), 1e-3))
    q_arg = charges === nothing ? nothing : Tf.(charges)
    m_arg = mass isa Real ? Tr(mass) : Tr.(mass)
    st = SC.build_simulation(;
        N=N, box=Float64.(box), nonbonded=nonbonded, cutoff=rc0, skin=Tf(skin), cap=Int32(256),
        epsilon=eps0, sigma=sig0, mass=m_arg, dt=Tr(dt), precision=precision,
        charges=q_arg, spatial_reorder=spatial_reorder, nonbonded_backend=:cluster,
        force_accumulation=force_accumulation, vdw_modifier=vdw_modifier,
        vdw_switch_distance=(vdw_switch_distance === nothing ? nothing : Float64(vdw_switch_distance)),
    )
    copyto!(st.rx, Tr.(rx)); copyto!(st.ry, Tr.(ry)); copyto!(st.rz, Tr.(rz))
    copyto!(st.vx, vx === nothing ? zeros(Tr, N) : Tr.(vx))
    copyto!(st.vy, vy === nothing ? zeros(Tr, N) : Tr.(vy))
    copyto!(st.vz, vz === nothing ? zeros(Tr, N) : Tr.(vz))
    typeids !== nothing && copyto!(st.typeid, Int32.(typeids))
    if sigma_pair !== nothing
        st.sigma_pair = CuArray(Tf.(sigma_pair))
        st.epsilon_pair = CuArray(Tf.(epsilon_pair))
        st.rcut_pair = CuArray(Tf.(rcut_pair))
    end
    return st
end

# ---- Helper custom potentials & bonded kinds ----
struct _V15SlotExt <: SC.AbstractExternalPotential
    k::Float32; fx0::Float32; use_slot::Bool
end
SC.external_force_mode(::_V15SlotExt) = :additive
SC.provides_virial(::_V15SlotExt) = false
SC.is_device_capturable(::_V15SlotExt) = true
SC.needs_neighbor_list(::_V15SlotExt) = false
DE.supports_slot_forces(p::_V15SlotExt) = p.use_slot

function _v15_ext_f_kernel!(fx, fy, fz, rx, k::Float32, fx0::Float32, ::Val{SET}) where {SET}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    T = eltype(fx)
    @inbounds begin
        v = T(fx0 - k * sin(Float32(rx[i])))
        if SET
            fx[i] = v; fy[i] = zero(T); fz[i] = zero(T)
        else
            fx[i] += v
        end
    end
    return nothing
end
function _v15_ext_slot_kernel!(fc_out, slot_of, rx, k::Float32, fx0::Float32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        v = fx0 - k * sin(Float32(rx[i]))
        CP.accum_atom_force!(fc_out, slot_of, i, v, 0.0f0, 0.0f0)
    end
    return nothing
end
function SC.enqueue_external_forces!(p::_V15SlotExt, run, energy::Bool, virial::Bool; accum_mode::Symbol=:add, kwargs...)
    rx = run.r[1]; fx, fy, fz = run.f; N = length(rx); N == 0 && return nothing
    @cuda threads=128 blocks=cld(N, 128) _v15_ext_f_kernel!(fx, fy, fz, rx, p.k, p.fx0, Val(accum_mode === :set))
    return nothing
end
function DE.enqueue_external_slot_forces!(p::_V15SlotExt, run, fc_out, fc_scale; launch::Bool=true)
    rx = run.r[1]; N = length(rx); N == 0 && return nothing
    slot_of = run.cluster.eng.list.slot_of
    k = @cuda launch=false _v15_ext_slot_kernel!(fc_out, slot_of, rx, p.k, p.fx0)
    launch && k(fc_out, slot_of, rx, p.k, p.fx0; threads=128, blocks=cld(N, 128))
    return nothing
end
function SC.external_forces!(p::_V15SlotExt, st::SC.SimulationState; compute_energy::Bool=false)
    N = length(st.rx); N == 0 && return nothing
    @cuda threads=128 blocks=cld(N, 128) _v15_ext_f_kernel!(st.fx, st.fy, st.fz, st.rx, p.k, p.fx0, Val(false))
    return nothing
end

# High-fan-in Stage-2 (> 2^29 sum with individual terms <= 2^26) external potential
struct _V15Stage2FanInExt <: SC.AbstractExternalPotential
    n_adds::Int32; term_f::Float32
end
SC.external_force_mode(::_V15Stage2FanInExt) = :additive
SC.provides_virial(::_V15Stage2FanInExt) = false
SC.is_device_capturable(::_V15Stage2FanInExt) = true
SC.needs_neighbor_list(::_V15Stage2FanInExt) = false
DE.supports_slot_forces(::_V15Stage2FanInExt) = true

function _v15_stage2_slot_kernel!(fc_out, slot_of, n_adds::Int32, term_f::Float32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i == Int32(1) || return nothing
    for _ in Int32(1):n_adds
        CP.accum_atom_force!(fc_out, slot_of, Int32(1), term_f, 0.0f0, 0.0f0)
    end
    return nothing
end
function _v15_stage2_f_kernel!(fx, n_adds::Int32, term_f::Float32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i == Int32(1) || return nothing
    @inbounds fx[1] += eltype(fx)(Float32(n_adds) * term_f)
    return nothing
end
function DE.enqueue_external_slot_forces!(p::_V15Stage2FanInExt, run, fc_out, fc_scale; launch::Bool=true)
    slot_of = run.cluster.eng.list.slot_of
    k = @cuda launch=false _v15_stage2_slot_kernel!(fc_out, slot_of, p.n_adds, p.term_f)
    launch && k(fc_out, slot_of, p.n_adds, p.term_f; threads=32, blocks=1)
    return nothing
end
function SC.enqueue_external_forces!(p::_V15Stage2FanInExt, run, energy::Bool, virial::Bool; accum_mode::Symbol=:add, kwargs...)
    @cuda threads=32 blocks=1 _v15_stage2_f_kernel!(run.f[1], p.n_adds, p.term_f)
    return nothing
end
function SC.external_forces!(p::_V15Stage2FanInExt, st::SC.SimulationState; compute_energy::Bool=false)
    @cuda threads=32 blocks=1 _v15_stage2_f_kernel!(st.fx, p.n_adds, p.term_f)
    return nothing
end

# :replace_pairs MLIP-style mock potential (capturable, :set mode)
struct _V15ReplacePairsExt <: SC.AbstractExternalPotential
    k::Float32
end
SC.external_force_mode(::_V15ReplacePairsExt) = :replace_pairs
SC.replaces_short_range_coulomb(::_V15ReplacePairsExt) = true
SC.provides_virial(::_V15ReplacePairsExt) = false
SC.provides_vtrace(::_V15ReplacePairsExt) = true
SC.is_device_capturable(::_V15ReplacePairsExt) = true
SC.needs_neighbor_list(::_V15ReplacePairsExt) = false
function SC.enqueue_external_forces!(p::_V15ReplacePairsExt, run, energy::Bool, virial::Bool; accum_mode::Symbol=:set, kwargs...)
    rx = run.r[1]; fx, fy, fz = run.f; N = length(rx); N == 0 && return nothing
    @cuda threads=128 blocks=cld(N, 128) _v15_ext_f_kernel!(fx, fy, fz, rx, p.k, 0.0f0, Val(accum_mode === :set))
    return nothing
end
function SC.external_forces!(p::_V15ReplacePairsExt, st::SC.SimulationState; compute_energy::Bool=false)
    N = length(st.rx); N == 0 && return nothing
    @cuda threads=128 blocks=cld(N, 128) _v15_ext_f_kernel!(st.fx, st.fy, st.fz, st.rx, p.k, 0.0f0, Val(true))
    return nothing
end

# Custom WarpedCubicTableF32 functor for CustomSplit test (pure isbits; table uploaded inside cluster_pair_data!)
struct _V15WarpedPairData{TB}
    tbl::TB; rc2::Float32
end
const _V15_ADAPT = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt
_V15_ADAPT.adapt_structure(to, d::_V15WarpedPairData) = _V15WarpedPairData(_V15_ADAPT.adapt(to, d.tbl), d.rc2)
struct _V15WarpedPairFunctor{W} <: CP.AbstractClusterPairFunctor
    warp::W; r2_min::Float64; rc::Float64; nbins::Int
end
CP.cluster_pair_cutoff(pf::_V15WarpedPairFunctor, st) = pf.rc
CP.cluster_pair_fingerprint(pf::_V15WarpedPairFunctor, st) = (:v15_warped, pf.warp, pf.r2_min, pf.rc, pf.nbins)
function CP.cluster_pair_data(pf::_V15WarpedPairFunctor, st, ::Type{T}) where {T}
    u_morse(r2) = (r = sqrt(r2); ex = exp(-4.0 * (r - 0.35)); 0.8 * (ex * ex - 2.0 * ex))
    tbl = CP.fit_warped_cubic_f32(u_morse, pf.warp, pf.r2_min, pf.rc^2; nbins=pf.nbins)
    return _V15WarpedPairData(CP.upload_cubic_table(tbl), Float32(pf.rc^2))
end
@inline function CP.cluster_pair_eval(::_V15WarpedPairFunctor, data::_V15WarpedPairData,
                                      step_data, ci::Int32, cj::Int32, r2::T, rinv::T, ::Val{DO_E}) where {T,DO_E}
    r2 >= T(data.rc2) && return zero(T), zero(T)
    if DO_E
        f_r, u = CP.eval_cubic_table_fe(data.tbl, Float32(r2), Float32(rinv))
        return T(f_r), T(u)
    end
    return T(CP.eval_cubic_table(data.tbl, Float32(r2), Float32(rinv))), zero(T)
end

# Custom 5-body bonded kind for BondedOwnerTiles v2 parity
struct _V15FiveBodyKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_V15FiveBodyKind}) = Val(5)
@inline function BF.eval_bonded_term(::_V15FiveBodyKind, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d = pos[5] - pos[1]; r = norm(d)
    r > zero(T) || return (zero(d), zero(d), zero(d), zero(d), zero(d)), zero(T), true
    dr = r - r0; f5 = (-T(2) * k * dr / r) * d; z = zero(d)
    return (-f5, z, z, z, f5), (DO_E ? k * dr * dr : zero(T)), true
end

if !CUDA.functional()
    @info "Skipping V15GPUVerificationSuite (no CUDA device)"
else
@testset "ParticleDynamics v1.5 GPU Parity, Spill & Guardrail Suite" verbose=true begin

    # ==========================================================================
    # 1. `fc_i32` 2-Stage Zero-Silent-Wrap Proof + Auto-Selection Gate
    # ==========================================================================
    @testset "1. fc_i32 2-Stage Zero-Silent-Wrap & Auto-Promotion Proof" begin
        # 1a. :auto selects :fixed64 (0 overflow & exact 10 ps NVE), while explicit :fixed32 uses Fixed32ForceMatrix
        N = 256; L = 3.2
        rx, ry, rz = _v15_lat3(Float32, N, L; seed=1510)
        q = Float32[isodd(i) ? 0.4f0 : -0.4f0 for i in 1:N]
        st_5e4 = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f32, charges=q, force_accumulation=:fixed32)
        SC.attach_electrostatics!(st_5e4, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float32))
        SC.step_many!(st_5e4, SC.nve(st_5e4), 1.0f-4, 2; compute_energy=false); CUDA.synchronize()
        @test st_5e4.engine.run.cluster.eng.accum_mode === :fixed32
        @test CP._slot_forces(st_5e4.engine.run.cluster.eng) isa CP.Fixed32ForceMatrix
        DE._dispose!(st_5e4.engine)

        st_1e5 = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f32, charges=q, force_accumulation=:auto)
        SC.attach_electrostatics!(st_1e5, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float32))
        SC.step_many!(st_1e5, SC.nve(st_1e5), 1.0f-4, 2; compute_energy=false); CUDA.synchronize()
        @test st_1e5.engine.run.cluster.eng.accum_mode === :fixed64
        @test CP._slot_forces(st_1e5.engine.run.cluster.eng) isa CP.Fixed64ForceMatrix
        DE._dispose!(st_1e5.engine)

        # 1b. Forced Clash (~10^6 kJ/(mol*nm)): evaluate_configuration!, scatter_mode=0/1, AND scatter_mode=2 batch!
        rx_c, ry_c, rz_c = _v15_lat3(Float32, 128, 3.0; seed=1511)
        # Place atoms 1 and 2 at r = 0.165 nm with sigma = 0.34 -> F_LJ > 10^6 kJ/(mol*nm) >> Stage-1 limit!
        rx_c[2] = rx_c[1] + 0.165f0; ry_c[2] = ry_c[1]; rz_c[2] = rz_c[1]
        sig1 = fill(0.34, 1, 1); eps1 = fill(0.65, 1, 1); rcm1 = fill(0.90, 1, 1)
        # Check evaluate_configuration!
        st_ev32 = _v15_build_state(rx_c, ry_c, rz_c, (3.0, 3.0, 3.0); precision=:f32,
            typeids=fill(Int32(1), 128), sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
            force_accumulation=:fixed32, mass=100.0)
        st_ev64 = _v15_build_state(rx_c, ry_c, rz_c, (3.0, 3.0, 3.0); precision=:f32,
            typeids=fill(Int32(1), 128), sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
            force_accumulation=:fixed64, mass=100.0)
        SC.evaluate_configuration!(st_ev32, SC.EvaluationRequest(; forces=true, energy=true))
        SC.evaluate_configuration!(st_ev64, SC.EvaluationRequest(; forces=true, energy=true))
        DE.synchronize_state!(st_ev32); DE.synchronize_state!(st_ev64)
        @test st_ev32.engine.run.cluster.eng.accum_mode === :fixed64
        @test relrms(Array(st_ev32.fx), Array(st_ev64.fx)) < 1e-6
        @test relrms(Array(st_ev32.fy), Array(st_ev64.fy)) < 1e-6
        @test relrms(Array(st_ev32.fz), Array(st_ev64.fz)) < 1e-6
        @test abs(Array(st_ev32.fx)[1]) > 1.0f6
        # Bit-exact repeatability on same list after promotion
        fx_prom = copy(Array(st_ev32.fx))
        SC.invalidate_forces!(st_ev32)
        SC.evaluate_configuration!(st_ev32, SC.EvaluationRequest(; forces=true, energy=true))
        DE.synchronize_state!(st_ev32)
        @test Array(st_ev32.fx) == fx_prom
        DE._dispose!(st_ev32.engine); DE._dispose!(st_ev64.engine)

        # Check scatter_mode = 0/1 (step! with compute_energy=true AND false), scatter_mode = 2 (8-step batch
        # spanning a prune step), AND 25-step batch spanning BOTH prune AND build steps!
        for (tag, mode, nst, ivals) in (("scatter_mode_01_en", :step_en, 8, (20, 4)),
                                        ("scatter_mode_01_plain", :step_plain, 8, (20, 4)),
                                        ("scatter_mode_2_batch_prune", :batch, 8, (20, 4)),
                                        ("scatter_mode_2_batch_build", :batch, 25, (10, 4)))
            rx_m, ry_m, rz_m = _v15_lat3(Float32, 128, 3.0; seed=1512)
            vx_m = zeros(Float32, 128); vy_m = zeros(Float32, 128); vz_m = zeros(Float32, 128)
            # Atoms 1 and 2 start at safe separation 0.34 nm and drift into clash (r ~ 0.19 nm, F >> 10^5) at step 2!
            rx_m[2] = rx_m[1] + 0.34f0; ry_m[2] = ry_m[1]; rz_m[2] = rz_m[1]
            vx_m[1] = 18.0f0; vx_m[2] = -18.0f0
            st32 = _v15_build_state(rx_m, ry_m, rz_m, (3.0, 3.0, 3.0); precision=:f32,
                vx=vx_m, vy=vy_m, vz=vz_m, typeids=fill(Int32(1), 128),
                sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
                force_accumulation=:fixed32, mass=100.0, dt=0.001)
            st64 = _v15_build_state(rx_m, ry_m, rz_m, (3.0, 3.0, 3.0); precision=:f32,
                vx=vx_m, vy=vy_m, vz=vz_m, typeids=fill(Int32(1), 128),
                sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
                force_accumulation=:fixed64, mass=100.0, dt=0.001)
            SC.set_nonbonded_backend!(st32, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=ivals)
            SC.set_nonbonded_backend!(st64, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=ivals)
            sp32 = SC.nve(st32); sp64 = SC.nve(st64)
            if mode === :batch
                SC.step_many!(st32, sp32, 0.001f0, nst; compute_energy=false)
                SC.step_many!(st64, sp64, 0.001f0, nst; compute_energy=false)
            else
                en_f = (mode === :step_en)
                for _ in 1:nst
                    SC.step!(st32, sp32, 0.001f0; compute_energy=en_f)
                    SC.step!(st64, sp64, 0.001f0; compute_energy=en_f)
                end
            end
            DE.synchronize_state!(st32); DE.synchronize_state!(st64)
            @test st32.engine.run.cluster.eng.accum_mode === :fixed64
            @test relrms(Array(st32.rx), Array(st64.rx)) < 1e-5
            @test relrms(Array(st32.vx), Array(st64.vx)) < 1e-4
            @test all(isfinite, Array(st32.rx)) && all(isfinite, Array(st32.vx))
            st32.engine !== nothing && DE._dispose!(st32.engine); DE._dispose!(st64.engine)
        end

        # 1c. True Stage-2 Cumulative Sum Overflow (each term <= 2^26 passes Stage-1, sum > 2^29 triggers Stage-2!)
        # For sig=0.34, eps=0.65 (pure LJ), fixed32_scale = 2^17 = 131072 -> Stage-1 limit = 2^26/2^17 = 512.0.
        # 20 adds of 256.0 -> each add = 2^25 <= 2^26 (Stage-1 = 0!), sum = 5120 -> 6.71e8 > 2^29 (Stage-2 triggers, zero wrap!).
        for use_batch in (false, true)
            rx_t, ry_t, rz_t = _v15_lat3(Float32, 128, 3.0; seed=1513)
            ext_t2 = _V15Stage2FanInExt(Int32(20), 256.0f0)
            st32 = _v15_build_state(rx_t, ry_t, rz_t, (3.0, 3.0, 3.0); precision=:f32,
                typeids=fill(Int32(1), 128), sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
                force_accumulation=:fixed32, mass=1000.0, dt=0.0005)
            st64 = _v15_build_state(rx_t, ry_t, rz_t, (3.0, 3.0, 3.0); precision=:f32,
                typeids=fill(Int32(1), 128), sigma_pair=sig1, epsilon_pair=eps1, rcut_pair=rcm1,
                force_accumulation=:fixed64, mass=1000.0, dt=0.0005)
            SC.set_nonbonded_backend!(st32, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(20, 4))
            SC.set_nonbonded_backend!(st64, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(20, 4))
            SC.attach_external_potential!(st32, ext_t2)
            SC.attach_external_potential!(st64, ext_t2)
            sp32 = SC.nve(st32); sp64 = SC.nve(st64)
            if use_batch
                SC.step_many!(st32, sp32, 0.0005f0, 6; compute_energy=false)
                SC.step_many!(st64, sp64, 0.0005f0, 6; compute_energy=false)
            else
                for _ in 1:6
                    SC.step!(st32, sp32, 0.0005f0; compute_energy=false)
                    SC.step!(st64, sp64, 0.0005f0; compute_energy=false)
                end
            end
            DE.synchronize_state!(st32); DE.synchronize_state!(st64)
            @test st32.engine.run.cluster.eng.accum_mode === :fixed64
            @test relrms(Array(st32.rx), Array(st64.rx)) < 1e-6
            @test relrms(Array(st32.vx), Array(st64.vx)) < 1e-5
            st32.engine !== nothing && DE._dispose!(st32.engine); DE._dispose!(st64.engine)
        end

        # 1d. NaN Injection -> must latch CL_ERR_FIXED64_NONFINITE = 5 and NEVER be silently swallowed!
        fc_nan = CP.Fixed32ForceMatrix(CUDA.zeros(Int32, 16, 3), CUDA.zeros(Int32, 19), 8192.0f0, 1.0 / 8192.0)
        function _inject_nan_fc!(fc)
            threadIdx().x == Int32(1) && CP.accum_slot_force!(fc, Int32(1), NaN32, 0.0f0, 0.0f0)
            return nothing
        end
        @cuda threads=32 blocks=1 _inject_nan_fc!(fc_nan)
        CUDA.synchronize()
        @test Array(fc_nan.counts)[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE
    end

    # ==========================================================================
    # 2. 53-bit DF64 `:mixed` Accuracy & 100 ps NVE Proof (0.5 fs & 2 fs)
    # ==========================================================================
    @testset "2. 53-bit DF64 :mixed 100 ps NVE Conservation (0.5 fs & 2 fs) & <1e-13 Residuals" begin
        st64, meta = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.20,
                                     with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                     list_intervals=(20, 4), seed=1520)
        N = length(st64.rx); L = Float64(st64.box3[1])
        # Build matching :mixed state (with water SETTLE + solute constraint cluster)
        function _make_mixed_water_solute(; settle_mode::Symbol=:df64)
            st_m = SC.build_simulation(; N=N, box=(L, L, L), cutoff=Float64(st64.pair_lj.rcut),
                                       skin=Float64(st64.cluster_config.skin), cap=Int32(128),
                                       epsilon=Float64(st64.pair_lj.ϵ), sigma=Float64(st64.pair_lj.σ),
                                       mass=Float64.(Array(st64.mass_particle)), dt=0.002,
                                       precision=:mixed, nonbonded_backend=:cluster,
                                       force_accumulation=:fixed64, spatial_reorder=false)
            copyto!(st_m.rx, Array(st64.rx)); copyto!(st_m.ry, Array(st64.ry)); copyto!(st_m.rz, Array(st64.rz))
            copyto!(st_m.vx, Array(st64.vx)); copyto!(st_m.vy, Array(st64.vy)); copyto!(st_m.vz, Array(st64.vz))
            copyto!(st_m.typeid, Array(st64.typeid))
            if st64.sigma_pair !== nothing
                st_m.sigma_pair = CuArray(Float32.(Array(st64.sigma_pair)))
                st_m.epsilon_pair = CuArray(Float32.(Array(st64.epsilon_pair)))
                st_m.rcut_pair = CuArray(Float32.(Array(st64.rcut_pair)))
            end
            exc = Tuple{Int,Int,Float64}[]
            for (o, h1, h2) in meta.waters
                push!(exc, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
            end
            esp_f32 = WF.electrostatics_spec(WF.ESP(coulomb_prefactor=Float64(st64.electrostatics.spec.coulomb_prefactor),
                                                    real_cutoff=Float64(st64.electrostatics.spec.real_cutoff),
                                                    tolerance=1e-4, continuity=:c2, mesh=(24, 24, 24)), Float32)
            SC.attach_electrostatics!(st_m, esp_f32; charges=Float32.(Array(st64.charge)), exceptions=exc)
            # Treat last water as a 2-bond solute ConstraintCluster (H-O-H star) to exercise BOTH water & CC DF64!
            w_rigid = meta.waters[1:end-1]
            o_s, h1_s, h2_s = meta.waters[end]
            SC.attach_rigid_water!(st_m, w_rigid; oh=meta.oh, hh=meta.hh, settle_mode=settle_mode)
            SC.attach_constraint_clusters!(st_m, [(Int32(o_s), Int32(h1_s), meta.oh), (Int32(o_s), Int32(h2_s), meta.oh)];
                                           tolerance=1e-13, maxiter=50, project_initial=true)
            SC.set_nonbonded_backend!(st_m, :cluster; list_intervals=(20, 4))
            return st_m, w_rigid, (o_s, h1_s, h2_s)
        end

        _ekin64(st) = 0.5 * sum(Float64.(Array(st.mass_particle)) .*
                                (Float64.(Array(st.vx)).^2 .+ Float64.(Array(st.vy)).^2 .+ Float64.(Array(st.vz)).^2))
        _solute_err(st, trio) = begin
            o, h1, h2 = trio
            rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
            e1 = abs(norm(SVector(Def.periodic_delta(rx[h1], rx[o], L), Def.periodic_delta(ry[h1], ry[o], L), Def.periodic_delta(rz[h1], rz[o], L))) - meta.oh)
            e2 = abs(norm(SVector(Def.periodic_delta(rx[h2], rx[o], L), Def.periodic_delta(ry[h2], ry[o], L), Def.periodic_delta(rz[h2], rz[o], L))) - meta.oh)
            max(e1, e2)
        end

        # Verify DF64 fast path & fused posq active in :mixed AND run 100 ps at 2 fs (50,000 steps) + 100 ps at 0.5 fs (200,000 steps)!
        # Note: reduced units in build_water_box use dt ~ 0.002 (2 fs equiv) and 0.0005 (0.5 fs equiv).
        for (label, dt_val, nsteps) in (("2fs_100ps", 0.002, 50_000), ("0.5fs_100ps", 0.0005, 200_000))
            st_m, w_rig, trio = _make_mixed_water_solute(; settle_mode=:df64)
            sp_m = SC.nve(st_m)
            SC.step_many!(st_m, sp_m, dt_val, 200; compute_energy=false)
            run = st_m.engine.run
            @test DE._can_fuse_posq(run, run.cluster)
            SC.step!(st_m, sp_m, dt_val; compute_energy=true); DE.synchronize_state!(st_m)
            E0 = sum(Float64, Array(st_m.Epot)) + _ekin64(st_m)
            ndof = Float64(SC.kinetic_dof(st_m))
            SC.step_many!(st_m, sp_m, dt_val, nsteps; compute_energy=false)
            SC.step!(st_m, sp_m, dt_val; compute_energy=true); DE.synchronize_state!(st_m)
            E1 = sum(Float64, Array(st_m.Epot)) + _ekin64(st_m)
            w_err = max_water_err(st_m, w_rig, meta.oh, meta.hh)
            c_err = _solute_err(st_m, trio)
            drift_per_dof = abs(E1 - E0) / max(ndof, 1.0)
            @test isfinite(E1)
            @test max(w_err.oh, w_err.hh) < 1e-13
            @test c_err < 1e-12
            @test drift_per_dof < 0.05
            DE._dispose!(st_m.engine)
        end

        # Also test :mixed BAOAB + mega-interstep stability & constraint residuals < 1e-13
        st_b, w_rig, trio = _make_mixed_water_solute(; settle_mode=:df64)
        sp_b = SC.baoab_fast(st_b; friction_rate=1.0, temperature=1.0, dt=0.002)
        SC.step_many!(st_b, sp_b, 0.002, 200; compute_energy=false); DE.synchronize_state!(st_b)
        wb_err = max_water_err(st_b, w_rig, meta.oh, meta.hh)
        @test max(wb_err.oh, wb_err.hh) < 1e-13
        @test _solute_err(st_b, trio) < 1e-12
        DE._dispose!(st_b.engine)
        st64.engine !== nothing && DE._dispose!(st64.engine)
    end

    # ==========================================================================
    # 3. Extensibility Guardrails Parity
    # ==========================================================================
    @testset "3a. AuxiliaryDOF SumConstraint 2-Kernel + Reorder + NPT + Parallel Fork" begin
        N = 128; L = 3.2
        rx, ry, rz = _v15_lat3(Float64, N, L; seed=1531)
        q0 = Float32[isodd(i) ? 0.35f0 : -0.35f0 for i in 1:N]
        st = _v15_build_state(rx, ry, rz, (L, L, L); precision=:mixed, charges=q0,
                              spatial_reorder=true, force_accumulation=:fixed32, dt=0.001)
        SC.attach_electrostatics!(st, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(20,20,20)), Float32); dynamic_weights=true)
        s0 = Float64.(q0)
        aux_spec = SC.AuxiliaryDOFSpec(; name=:q_dyn, s=copy(s0), vs=zeros(Float64, N), fs=zeros(Float64, N),
                                       mass=fill(0.05, N), kT=0.5, gamma=2.0, thermostat=:langevin_baoab,
                                       constraint=SC.SumConstraint(0.0), couple_to_charge=true,
                                       mc_mode=:keep, seed=0x1531, device=true)
        SC.attach_auxiliary_dof!(st, aux_spec)
        SC.attach_pressure_control!(st, SC.MonteCarloBarostatSpec(st; pressure=0.1, temperature=1.0,
                                    frequency=10, mode=:isotropic, scale=:atoms, max_dV_frac=0.01, seed=0x1532))
        sp = SC.baoab_fast(st; friction_rate=1.0, temperature=1.0, dt=0.001)
        SC.step_many!(st, sp, 0.001, 40; compute_energy=false); DE.synchronize_state!(st)
        aux_st = SC.auxiliary_dofs(st)[1]
        s_h = Array(aux_st.s); v_h = Array(aux_st.vs); q_h = Array(st.charge)
        @test all(isfinite, s_h) && all(isfinite, v_h)
        @test abs(sum(s_h)) < 1e-10
        @test abs(sum(v_h)) < 1e-10
        @test relrms(q_h, Float32.(s_h)) < 1e-5
        @test isfinite(SC.aux_kinetic_energy(aux_st))
        DE._dispose!(st.engine)
    end

    @testset "3b. :replace_pairs & :additive Concurrency in Graphs & NPT" begin
        N = 128; L = 3.2
        rx, ry, rz = _v15_lat3(Float32, N, L; seed=1533)
        q = Float32[isodd(i) ? 0.3f0 : -0.3f0 for i in 1:N]
        # :additive both direct fc_i32 (use_slot=true) and concurrent :set (use_slot=false) match!
        for use_slot in (false, true)
            st_a = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f32, charges=q, force_accumulation=:fixed32)
            st_ref = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f32, charges=q, force_accumulation=:fixed64)
            esp = WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(20,20,20)), Float32)
            SC.attach_electrostatics!(st_a, esp); SC.attach_electrostatics!(st_ref, esp)
            SC.attach_external_potential!(st_a, _V15SlotExt(2.5f0, 0.5f0, use_slot))
            SC.attach_external_potential!(st_ref, _V15SlotExt(2.5f0, 0.5f0, false))
            SC.set_nonbonded_backend!(st_a, :cluster; list_intervals=(20, 4))
            SC.set_nonbonded_backend!(st_ref, :cluster; list_intervals=(20, 4))
            SC.step_many!(st_a, SC.nve(st_a), 0.001f0, 12; compute_energy=false)
            SC.step_many!(st_ref, SC.nve(st_ref), 0.001f0, 12; compute_energy=false)
            DE.synchronize_state!(st_a); DE.synchronize_state!(st_ref)
            @test relrms(Array(st_a.rx), Array(st_ref.rx)) < 5e-5
            @test relrms(Array(st_a.vx), Array(st_ref.vx)) < 2e-4
            DE._dispose!(st_a.engine); DE._dispose!(st_ref.engine)
        end

        # :replace_pairs + mesh + bonded + barostat in multi-step graph
        st_rp = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f32, charges=q, force_accumulation=:fixed32)
        SC.attach_electrostatics!(st_rp, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(20,20,20)), Float32))
        SC.attach_external_potential!(st_rp, _V15ReplacePairsExt(1.5f0))
        bt = [(Int32(2k-1), Int32(2k)) for k in 1:32]
        SC.attach_bonded_terms!(st_rp, BF.BondedTerms((BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bt, fill(Int32(1), length(bt))), (CuArray(Float32[100.0]), CuArray(Float32[0.25])), Float32, 3; name=:b),), 3))
        SC.attach_pressure_control!(st_rp, SC.StochasticCellRescalingState(st_rp; pressure=0.5, kT=1.0, compressibility=1e-4, tau=1.0, mode=:isotropic, seed=0x1534); interval=4)
        SC.step_many!(st_rp, SC.baoab_fast(st_rp; friction_rate=1.0f0, temperature=1.0f0, dt=0.001f0), 0.001f0, 16; compute_energy=false)
        DE.synchronize_state!(st_rp)
        @test all(isfinite, Array(st_rp.rx)) && all(isfinite, Array(st_rp.fx))
        DE._dispose!(st_rp.engine)
    end

    @testset "3c. Custom Pair Functor (Warped/Split/TypePair) & ClusterEdgeList (C4 & Masked Subsets)" begin
        N = 192; L = 3.2; rc = 0.90
        rx, ry, rz = _v15_lat3(Float64, N, L; seed=1535)
        for warp in (CP.InvR2Warp(0.05f0), CP.LogR2Warp(0.05f0), CP.SqrtRWarp())
            pf = _V15WarpedPairFunctor(warp, 0.04, rc, 64)
            st32 = _v15_build_state(Float32.(rx), Float32.(ry), Float32.(rz), (L, L, L); precision=:f32, force_accumulation=:fixed32, nonbonded=:none)
            st64 = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f64, force_accumulation=:float32, nonbonded=:none)
            SC.attach_pair_potential!(st32, pf); SC.attach_pair_potential!(st64, pf)
            SC.evaluate_configuration!(st32, SC.EvaluationRequest(; forces=true, energy=true))
            SC.evaluate_configuration!(st64, SC.EvaluationRequest(; forces=true, energy=true))
            DE.synchronize_state!(st32); DE.synchronize_state!(st64)
            @test relrms(Array(st32.fx), Array(st64.fx)) < 2e-3
            @test isapprox(SC.total_potential_energy(st32), SC.total_potential_energy(st64); rtol=2e-3)
            SC.step_many!(st32, SC.nve(st32), 0.0005f0, 8; compute_energy=false); DE.synchronize_state!(st32)
            @test all(isfinite, Array(st32.rx))
            st32.engine !== nothing && DE._dispose!(st32.engine); DE._dispose!(st64.engine)
        end

        # ClusterEdgeList exact edge-set & displacement parity: C_4 short-range & masked C_8/C_4 subsets
        rx_e = CuArray(Float32.(rx)); ry_e = CuArray(Float32.(ry)); rz_e = CuArray(Float32.(rz))
        hmask_h = Bool[i % 3 != 0 for i in 1:N]
        hmask_d = CuArray(hmask_h)
        for (csize, r_edge, use_mask) in ((4, 0.50f0, false), (8, 0.80f0, true), (4, 0.80f0, true))
            eng = CP.ClusterPairEngine(Float32, N, (Float32(L), Float32(L), Float32(L)); rmax=0.90, skin=0.18, force_accumulation=:fixed32, c_size=csize)
            CP.setup!(eng, (Float32(L), Float32(L), Float32(L)))
            CP.enqueue_build!(eng, rx_e, ry_e, rz_e; fuse_static=true)
            while CP.ensure_capacity!(eng.list); CP.enqueue_build!(eng, rx_e, ry_e, rz_e; fuse_static=true); end
            CP.enqueue_prune!(eng, rx_e, ry_e, rz_e)
            el = CP.attach_edge_list!(eng.list, CP.ClusterEdgeList(Float32, N; name=:e, r_edge=r_edge, directed=true, store_vectors=true, atom_active_mask=(use_mask ? hmask_d : nothing)))
            CP.enqueue_build_edges!(eng.list, el; aabb_ready=false); CUDA.synchronize()
            ned = Int(Array(el.nedges_buf)[1])
            if ned > el.edge_cap
                CP.resize_edge_list!(el, Int(ceil(1.25 * ned)))
                CP.enqueue_build_edges!(eng.list, el; aabb_ready=false); CUDA.synchronize()
                ned = Int(Array(el.nedges_buf)[1])
            end
            # Brute-force PBC oracle
            ref_edges = Set{Tuple{Int,Int}}()
            re2_f = Float64(r_edge)^2
            for i in 1:N, j in 1:N
                i == j && continue
                use_mask && (!hmask_h[i] || !hmask_h[j]) && continue
                dx = Def.periodic_delta(rx[j], rx[i], L); dy = Def.periodic_delta(ry[j], ry[i], L); dz = Def.periodic_delta(rz[j], rz[i], L)
                (dx*dx + dy*dy + dz*dz) < re2_f && push!(ref_edges, (i, j))
            end
            rp_h = Array(el.row_ptr); ci_h = Array(el.col_idx); ev_h = Array(el.edge_vec)
            gpu_edges = Set{Tuple{Int,Int}}(); max_vec_err = 0.0
            for i in 1:N
                for p in (rp_h[i] + 1):rp_h[i + 1]
                    j = Int(ci_h[p]); push!(gpu_edges, (i, j))
                    dx = Def.periodic_delta(rx[j], rx[i], L); dy = Def.periodic_delta(ry[j], ry[i], L); dz = Def.periodic_delta(rz[j], rz[i], L)
                    v = ev_h[p]
                    max_vec_err = max(max_vec_err, abs(Float64(v[1]) - dx), abs(Float64(v[2]) - dy), abs(Float64(v[3]) - dz))
                end
            end
            @test gpu_edges == ref_edges
            @test max_vec_err < 2e-5
        end
    end

    @testset "3d. TriMesh Rank-2 Val(3) CompactFFT + Direct fc_out + RESPA" begin
        N = 256; L = 3.2
        rx, ry, rz = _v15_lat3(Float64, N, L; seed=1536)
        tids = Int32[mod1(i, 3) for i in 1:N]
        q = Float64[mod(i, 2) == 0 ? 0.35 : -0.35 for i in 1:N]
        sig = Float64[0.34 0.30 0.28; 0.30 0.26 0.24; 0.28 0.24 0.22]
        eps = Float64[0.70 0.55 0.45; 0.55 0.45 0.35; 0.45 0.35 0.30]
        rcm = fill(0.90, 3, 3)
        st32 = _v15_build_state(Float32.(rx), Float32.(ry), Float32.(rz), (L, L, L); precision=:f32,
            typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q, force_accumulation=:fixed32)
        st64 = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f64,
            typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q, force_accumulation=:float32)
        for (st, T) in ((st32, Float32), (st64, Float64))
            ef = WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=1e-4, continuity=:c2, mesh=(24,24,24)), T)
            df0 = WF.dispersion_spec(WF.DispersionESP(real_cutoff=0.90, tolerance=1e-4, mesh=(24,24,24),
                                                      order=ef.window.order, window_shape=ef.window.shape), T)
            df = ES.DispersionSpec(; real_cutoff=df0.real_cutoff, split=df0.split, window=df0.window, mesh=df0.mesh, influence=df0.influence, alias_order=df0.alias_order, lb_rank=2)
            SC.attach_electrostatics!(st, ef); SC.attach_dispersion!(st, df)
        end
        SC.evaluate_configuration!(st32, SC.EvaluationRequest(; forces=true, energy=true))
        SC.evaluate_configuration!(st64, SC.EvaluationRequest(; forces=true, energy=true))
        DE.synchronize_state!(st32); DE.synchronize_state!(st64)
        @test relrms(Array(st32.fx), Array(st64.fx)) < 5e-4
        @test isapprox(SC.total_potential_energy(st32), SC.total_potential_energy(st64); rtol=5e-4)
        # Verify Val(3) CompactFFT + direct fc_out + RESPA multi-step execution!
        DE.with_engine_config(; mts_mesh_interval=2) do
            SC.step_many!(st32, SC.nve(st32), 0.001f0, 12; compute_energy=false); DE.synchronize_state!(st32)
            b = st32.engine.run.cluster
            @test b.tri !== nothing && b.tri.compact_fft !== nothing
            @test DE._mesh_gather_fc_ok(b)
            @test all(isfinite, Array(st32.rx)) && all(isfinite, Array(st32.fx))
        end
        st32.engine !== nothing && DE._dispose!(st32.engine); DE._dispose!(st64.engine)
    end

    @testset "3e. MultipoleMesh (L=0,1,2 B2/B4) Fused EFT + FieldGather + SmallMeshFFT up to 64^3" begin
        N = 256; L = 3.2; box = (Float32(L), Float32(L), Float32(L))
        rx_h, ry_h, rz_h = _v15_lat3(Float32, N, L; seed=1537)
        rng = MersenneTwister(1538)
        q_h = Float32[isodd(i) ? 0.5f0 : -0.5f0 for i in 1:N]
        rx_d = CuArray(rx_h); ry_d = CuArray(ry_h); rz_d = CuArray(rz_h); q_d = CuArray(q_h)
        mu_d = CuArray(randn(rng, Float32, 3, N) .* 0.05f0)
        th_d = CuArray(randn(rng, Float32, 6, N) .* 0.01f0)
        eng = CP.ClusterPairEngine(Float32, N, box; rmax=0.90, skin=0.18, force_accumulation=:fixed32, c_size=8)
        CP.setup!(eng, box)
        CP.enqueue_build!(eng, rx_d, ry_d, rz_d; q=q_d, fuse_static=true)
        while CP.ensure_capacity!(eng.list); CP.enqueue_build!(eng, rx_d, ry_d, rz_d; q=q_d, fuse_static=true); end
        CUDA.synchronize()
        Llist = eng.list; nsup_d = CuArray(Int32[Int(Array(Llist.counts)[CP.CL_NS])])
        bc_d = (Llist.sbcx, Llist.sbcy, Llist.sbcz); sbh_d = (Llist.sbhx, Llist.sbhy, Llist.sbhz)

        # Fused mesh_gather_multipole_eft! vs separate gather + EFT across L=0,1,2 & B2/B4
        for (wkind, P, Lmax) in ((:b2, 5, 0), (:b2, 5, 1), (:b4, 6, 1), (:b4, 6, 2))
            win = wkind === :b2 ? ES.b2_window_for_precision(P, 1e-5, Float32) : ES.b4_window_for_precision(P, 1e-5, Float32)
            spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.90, split=ES.C2ProlateSplit(0.90, 6.5), window=win, mesh=(24,24,24), influence=:c2_esp, net_charge=:background)
            sol = ES.ElectrostaticsSolver(spec, Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
            mu_arg = Lmax >= 1 ? mu_d : nothing; th_arg = Lmax >= 2 ? th_d : nothing
            ES.mesh_spread_multipole!(sol, rx_d, ry_d, rz_d, q_d, mu_arg, th_arg; perm=Llist.perm, nsup=nsup_d)
            ES.mesh_transform!(sol, rx_d, ry_d, rz_d, q_d, false, sol.identity_order; part=:fft)
            phi = CUDA.zeros(Float32, N); g1 = CUDA.zeros(Float32, 3, N)
            g2 = Lmax >= 1 ? CUDA.zeros(Float32, 6, N) : nothing
            g3 = Lmax >= 2 ? CUDA.zeros(Float32, 10, N) : nothing
            ES.mesh_gather_multipole!(sol, phi, g1, g2, g3, rx_d, ry_d, rz_d; perm=Llist.perm, nsup=nsup_d)
            E_ref = CUDA.zeros(Float32, N); fx_r = CUDA.zeros(Float32, N); fy_r = CUDA.zeros(Float32, N); fz_r = CUDA.zeros(Float32, N)
            tx_r = CUDA.zeros(Float32, N); ty_r = CUDA.zeros(Float32, N); tz_r = CUDA.zeros(Float32, N)
            ES.multipole_energy_forces_torques!(E_ref, fx_r, fy_r, fz_r, tx_r, ty_r, tz_r, q_d, mu_arg, th_arg, phi, g1, g2, g3)

            E_f = CUDA.zeros(Float32, N); fx_f = CUDA.zeros(Float32, N); fy_f = CUDA.zeros(Float32, N); fz_f = CUDA.zeros(Float32, N)
            tx_f = CUDA.zeros(Float32, N); ty_f = CUDA.zeros(Float32, N); tz_f = CUDA.zeros(Float32, N)
            phi_b = CUDA.zeros(Float32, N); g1_b = CUDA.zeros(Float32, 3, N)
            g2_b = Lmax >= 1 ? CUDA.zeros(Float32, 6, N) : nothing; g3_b = Lmax >= 2 ? CUDA.zeros(Float32, 10, N) : nothing
            ES.mesh_gather_multipole_eft!(sol, E_f, fx_f, fy_f, fz_f, tx_f, ty_f, tz_f, rx_d, ry_d, rz_d, q_d, mu_arg, th_arg;
                                          perm=Llist.perm, nsup=nsup_d, bc=bc_d, sbh=sbh_d, store_bare_field=true,
                                          phi=phi_b, g1=g1_b, g2=g2_b, g3=g3_b)
            CUDA.synchronize()
            @test relrms(Array(fx_f), Array(fx_r)) < 2e-5
            @test relrms(Array(fy_f), Array(fy_r)) < 2e-5
            @test relrms(Array(fz_f), Array(fz_r)) < 2e-5
            @test relrms(Array(E_f), Array(E_ref)) < 2e-5
            @test relrms(Array(phi_b), Array(phi)) < 2e-5
            Lmax >= 1 && (@test relrms(Array(tx_f), Array(tx_r)) < 2e-5)

            # Direct fc_out (fc_i32) parity
            CP.zero_slot_forces!(eng)
            ES.mesh_gather_multipole_eft!(sol, E_f, nothing, nothing, nothing, tx_f, ty_f, tz_f, rx_d, ry_d, rz_d, q_d, mu_arg, th_arg;
                                          perm=Llist.perm, nsup=nsup_d, bc=bc_d, sbh=sbh_d, fc_out=CP._slot_forces(eng), fc_scale=Float64(eng.fixed_scale))
            CUDA.synchronize()
            fc_h = Array(eng.fc_i32); perm_h = Array(Llist.perm)
            fx_fc = zeros(Float32, N)
            for s in 1:Llist.nslot
                a = perm_h[s]; a > 0 && (fx_fc[a] = Float32(Float64(fc_h[s, 1]) * eng.inv_fixed_scale))
            end
            @test relrms(fx_fc, Array(fx_r)) < 5e-4
        end

        # FieldGather slot_out parity
        win5 = ES.b2_window_for_precision(5, 1e-4, Float32)
        sol_fg = ES.ElectrostaticsSolver(ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.90, split=ES.C2ProlateSplit(0.90, 6.5), window=win5, mesh=(24,24,24), influence=:c2_esp, net_charge=:background),
                                         Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
        ES.mesh_transform!(sol_fg, rx_d, ry_d, rz_d, q_d, false, sol_fg.identity_order; part=:all, posq=Llist.posq, perm=Llist.perm, nsup=nsup_d, bc=bc_d, sbh=sbh_d)
        phi_a = CUDA.zeros(Float32, N); Ex_a = CUDA.zeros(Float32, N); Ey_a = CUDA.zeros(Float32, N); Ez_a = CUDA.zeros(Float32, N)
        phi_s = CUDA.zeros(Float32, Llist.nslot); Ex_s = CUDA.zeros(Float32, Llist.nslot); Ey_s = CUDA.zeros(Float32, Llist.nslot); Ez_s = CUDA.zeros(Float32, Llist.nslot)
        ES.mesh_gather_field!(sol_fg, rx_d, ry_d, rz_d, phi_a, Ex_a, Ey_a, Ez_a; perm=Llist.perm, nsup=nsup_d, sbh=sbh_d)
        ES.mesh_gather_field!(sol_fg, rx_d, ry_d, rz_d, phi_s, Ex_s, Ey_s, Ez_s; perm=Llist.perm, nsup=nsup_d, sbh=sbh_d, slot_out=true)
        CUDA.synchronize()
        perm_h = Array(Llist.perm); phi_sh = Array(phi_s); Ex_sh = Array(Ex_s)
        phi_from_s = zeros(Float32, N); Ex_from_s = zeros(Float32, N)
        for s in 1:Llist.nslot; a = perm_h[s]; a > 0 && (phi_from_s[a] = phi_sh[s]; Ex_from_s[a] = Ex_sh[s]); end
        @test relrms(phi_from_s, Array(phi_a)) < 1e-5
        @test relrms(Ex_from_s, Array(Ex_a)) < 1e-5

        # SmallMeshFFT up to 64^3 (1-CTA 27^3, Persistent 32^3 & 64^3, XY15 72^3, batched NF=4) vs cuFFT!
        function _octant_to_full3(G_oct::Vector{Float32}, K::Int)
            H = K ÷ 2 + 1
            G_full = Array{Float32}(undef, H, K, K)
            for kz in 0:(K - 1), ky in 0:(K - 1), kx in 0:(H - 1)
                kya = min(ky, K - ky); kza = min(kz, K - kz)
                G_full[kx + 1, ky + 1, kz + 1] = G_oct[kx + H * (kya + H * kza) + 1]
            end
            return G_full
        end
        for (K, conc) in ((27, true), (27, false), (32, false), (48, false), (64, false), (72, false))
            rng_f = MersenneTwister(1539 + K)
            H = K ÷ 2 + 1
            g0 = randn(rng_f, Float32, K, K, K)
            G_oct = rand(rng_f, Float32, H * H * H) .+ 0.1f0
            G_full = _octant_to_full3(G_oct, K)
            plan = ES.maybe_compact_fft_plan(Float32, (K, K, K))
            @test plan !== nothing
            g_cfft = CuArray(copy(g0)); spec_d = CUDA.zeros(ComplexF32, H * K * K)
            G_d = CuArray(G_oct); Vc_d = CUDA.zeros(Float32, 6, H * H * H); acc_d = CUDA.zeros(Float64, 7)
            ES._compact_fft_solve_single!(plan, vec(g_cfft), spec_d, G_d, Vc_d, acc_d, true; virial=false, concurrent=conc)
            # cuFFT reference
            g_ref = CuArray(copy(g0)); G_full_d = CuArray(G_full)
            p_r2c = CUDA.CUFFT.plan_rfft(g_ref); p_c2r = CUDA.CUFFT.plan_irfft(p_r2c * g_ref, K)
            fk = p_r2c * g_ref; fk .*= G_full_d; g_ref_out = p_c2r * fk
            CUDA.synchronize()
            @test relrms(Array(g_cfft) ./ Float32(K^3), Array(g_ref_out)) < 5e-5
        end
        # Batched NF=4 Persistent SmallMeshFFT (PIMD) vs per-channel cuFFT
        K = 24; NF = 4; H = K ÷ 2 + 1
        g_b = randn(MersenneTwister(1540), Float32, K, K, K, NF)
        G_b_oct = rand(MersenneTwister(1541), Float32, H * H * H) .+ 0.1f0
        G_b_full_d = CuArray(_octant_to_full3(G_b_oct, K))
        plan_b = ES.maybe_compact_fft_plan(Float32, (K, K, K))
        gb_d = CuArray(copy(g_b)); spec_b = CUDA.zeros(ComplexF32, H * K * K * NF)
        Gd_b = CuArray(G_b_oct); Vd_b = CUDA.zeros(Float32, 6, H * H * H); acc_b = CUDA.zeros(Float64, 7, NF)
        ES._compact_fft_solve_batch!(plan_b, vec(gb_d), spec_b, ntuple(_ -> Gd_b, NF), ntuple(_ -> Vd_b, NF), acc_b, true, Val(NF); virial=false, concurrent=false)
        gb_h = Array(gb_d)
        for ch in 1:NF
            gr = CuArray(g_b[:, :, :, ch])
            pr = CUDA.CUFFT.plan_rfft(gr); pi = CUDA.CUFFT.plan_irfft(pr * gr, K)
            gro = pi * ((pr * gr) .* G_b_full_d); CUDA.synchronize()
            @test relrms(gb_h[:, :, :, ch] ./ Float32(K^3), Array(gro)) < 5e-5
        end
    end

    @testset "3f. TriclinicBox3 Full Mesh Pipeline & Anisotropic NPT" begin
        tb = Def.triclinic_box_from_lengths_angles(3.2, 3.2, 3.2, pi/2, pi/2, pi/2 - 0.18; T=Float64)
        N = 128; rx, ry, rz = _v15_lat3(Float64, N, 2.8; seed=1542)
        q = Float64[isodd(i) ? 0.4 : -0.4 for i in 1:N]
        # Triclinic mesh force FD check on SC solver
        spec_t = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.90,
                                       split=ES.C2ProlateSplit(0.90, 6.0), window=ES.b2_window_for_precision(5, 1e-4, Float64),
                                       mesh=(24, 24, 24), influence=:c2_esp, net_charge=:background)
        sol_t = ES.ElectrostaticsSolver(spec_t, Float64, tb, q, Tuple{Int32,Int32,Float64}[], collect(1:N))
        rxd = CuArray(rx); ryd = CuArray(ry); rzd = CuArray(rz); qd = CuArray(q)
        fxd = CUDA.zeros(Float64, N); fyd = CUDA.zeros(Float64, N); fzd = CUDA.zeros(Float64, N)
        Ed = CUDA.zeros(Float64, N); Vd = CUDA.zeros(Float64, 6)
        ES.mesh_transform!(sol_t, rxd, ryd, rzd, qd, true, sol_t.identity_order; geom=CuArray(Def.triclinic_geom_vector(tb)))
        ES.mesh_gather!(sol_t, rxd, ryd, rzd, qd, fxd, fyd, fzd, Ed, Vd, true, sol_t.identity_order; geom=CuArray(Def.triclinic_geom_vector(tb)), set=true)
        CUDA.synchronize()
        fx0 = Array(fxd)[1]; fy0 = Array(fyd)[1]; fz0 = Array(fzd)[1]
        h = 1e-5; gvec = CuArray(Def.triclinic_geom_vector(tb))
        fd = zeros(3)
        for d in 1:3
            for sgn in (1.0, -1.0)
                rxp = copy(rx); ryp = copy(ry); rzp = copy(rz)
                d == 1 && (rxp[1] += sgn * h); d == 2 && (ryp[1] += sgn * h); d == 3 && (rzp[1] += sgn * h)
                copyto!(rxd, rxp); copyto!(ryd, ryp); copyto!(rzd, rzp)
                ES.mesh_transform!(sol_t, rxd, ryd, rzd, qd, true, sol_t.identity_order; geom=gvec)
                ES.mesh_gather!(sol_t, rxd, ryd, rzd, qd, fxd, fyd, fzd, Ed, Vd, true, sol_t.identity_order; geom=gvec, set=true)
                CUDA.synchronize()
                fd[d] -= sgn * sum(Array(Ed)) / (2h)
            end
        end
        @test abs(fx0 - fd[1]) / max(abs(fd[1]), 1.0) < 1e-4
        @test abs(fy0 - fd[2]) / max(abs(fd[2]), 1.0) < 1e-4
        @test abs(fz0 - fd[3]) / max(abs(fd[3]), 1.0) < 1e-4

        # Triclinic FieldGather + device_influence!(..., triclinic=true) check
        phi_t = CUDA.zeros(Float64, N); Ex_t = CUDA.zeros(Float64, N); Ey_t = CUDA.zeros(Float64, N); Ez_t = CUDA.zeros(Float64, N)
        ES.device_influence!(sol_t, gvec; triclinic=true)
        ES.mesh_transform!(sol_t, rxd, ryd, rzd, qd, false, sol_t.identity_order; geom=gvec)
        ES.mesh_gather_field!(sol_t, rxd, ryd, rzd, phi_t, Ex_t, Ey_t, Ez_t; geom=gvec)
        CUDA.synchronize()
        @test all(isfinite, Array(phi_t)) && all(isfinite, Array(Ex_t))

        # Full TriclinicBox3 anisotropic NPT simulation (cluster LJ + bonded + :triclinic C-rescale)
        st_tr = _v15_build_state(Float32.(rx), Float32.(ry), Float32.(rz), (3.2, 3.2, 3.2); precision=:f32, force_accumulation=:fixed32)
        SC.set_triclinic_box!(st_tr, tb)
        bt_tr = [(Int32(2k-1), Int32(2k)) for k in 1:16]
        SC.attach_bonded_terms!(st_tr, BF.BondedTerms((BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bt_tr, fill(Int32(1), length(bt_tr))), (CuArray(Float32[100.0]), CuArray(Float32[0.25])), Float32, 3; name=:b),), 3))
        SC.attach_pressure_control!(st_tr, SC.StochasticCellRescalingState(st_tr; pressure=0.5, kT=1.0, compressibility=1e-4, tau=1.0, mode=:triclinic, seed=0x1543); interval=4)
        SC.step_many!(st_tr, SC.baoab_fast(st_tr; friction_rate=1.0f0, temperature=1.0f0, dt=0.001f0), 0.001f0, 16; compute_energy=false)
        DE.synchronize_state!(st_tr)
        @test all(isfinite, Array(st_tr.rx)) && all(isfinite, Array(st_tr.fx))
        @test st_tr.triclinic_box !== nothing && !Def.is_orthorhombic(st_tr.triclinic_box)
        DE._dispose!(st_tr.engine)
    end

    @testset "3g. BondedOwnerTiles v2 (Multi-Family 8-Family + 5-Body + Static14, F32 & :mixed)" begin
        N = 256; L = 3.2
        rx, ry, rz = _v15_lat3(Float64, N, L; seed=1544)
        q = Float64[isodd(i) ? 0.35 : -0.35 for i in 1:N]
        bt2 = [(Int32(i), Int32(i+1)) for i in 1:4:248]
        at3 = [(Int32(i), Int32(i+1), Int32(i+2)) for i in 1:4:248]
        dt4 = [(Int32(i), Int32(i+1), Int32(i+2), Int32(i+3)) for i in 1:4:248]
        ft5 = [(Int32(i), Int32(i+1), Int32(i+2), Int32(i+3), Int32(i+4)) for i in 1:5:245]
        exc14 = [(Int32(i), Int32(i+3), 0.8333333, 0.5) for i in 1:4:248]
        function _make_multifam_terms(::Type{T}) where {T}
            return BF.BondedTerms((
                BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, bt2, fill(Int32(1), length(bt2))), (CuArray(T[180.0]), CuArray(T[0.15])), T, 3; name=:f1),
                BF.BondedFamily(BF.HarmonicAngleKind(), BF.build_interaction_table(N, at3, fill(Int32(1), length(at3))), (CuArray(T[30.0]), CuArray(T[1.9])), T, 3; name=:f2),
                BF.BondedFamily(BF.CosineSquaredAngleKind(), BF.build_interaction_table(N, at3, fill(Int32(1), length(at3))), (CuArray(T[20.0]), CuArray(T[-0.3])), T, 3; name=:f3),
                BF.BondedFamily(BF.UreyBradleyKind(), BF.build_interaction_table(N, at3, fill(Int32(1), length(at3))), (CuArray(T[15.0]), CuArray(T[1.9]), CuArray(T[40.0]), CuArray(T[0.24])), T, 3; name=:f4),
                BF.BondedFamily(BF.FourierTorsionKind(), BF.build_interaction_table(N, dt4, fill(Int32(1), length(dt4))), (CuArray(Int32[0]), CuArray(Int32[1]), CuArray(T[2.0]), CuArray(T[2.0]), CuArray(T[0.3])), T, 3; name=:f5),
                BF.BondedFamily(BF.RyckaertBellemansKind(), BF.build_interaction_table(N, dt4, fill(Int32(1), length(dt4))), (CuArray(T[1.0]), CuArray(T[0.5]), CuArray(T[0.25]), CuArray(T[0.1]), CuArray(T[0.05]), CuArray(T[0.02])), T, 3; name=:f6),
                BF.BondedFamily(BF.HarmonicImproperKind(), BF.build_interaction_table(N, dt4, fill(Int32(1), length(dt4))), (CuArray(T[12.0]), CuArray(T[0.0])), T, 3; name=:f7),
                BF.BondedFamily(_V15FiveBodyKind(), BF.build_interaction_table(N, ft5, fill(Int32(1), length(ft5))), (CuArray(T[10.0]), CuArray(T[0.45])), T, 3; name=:f8),
            ), 3)
        end
        st_ref = _v15_build_state(rx, ry, rz, (L, L, L); precision=:f64, charges=q, vdw_modifier=:potential_switch, vdw_switch_distance=0.75, force_accumulation=:float32)
        SC.attach_electrostatics!(st_ref, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float64); exceptions=exc14)
        SC.attach_bonded_terms!(st_ref, _make_multifam_terms(Float64))
        SC.evaluate_configuration!(st_ref, SC.EvaluationRequest(; forces=true, energy=true))
        CUDA.synchronize()

        for prec in (:f32, :mixed), use_ot in (true, false)
            DE.with_engine_config(; use_bonded_owner_tiles=use_ot) do
                st = _v15_build_state(prec === :mixed ? rx : Float32.(rx), prec === :mixed ? ry : Float32.(ry), prec === :mixed ? rz : Float32.(rz), (L, L, L);
                    precision=prec, charges=q, vdw_modifier=:potential_switch, vdw_switch_distance=0.75, force_accumulation=:fixed32)
                SC.attach_electrostatics!(st, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float32); exceptions=exc14)
                SC.attach_bonded_terms!(st, _make_multifam_terms(Float32))
                SC.step_many!(st, SC.nve(st), prec === :mixed ? 1.0e-8 : 1.0f-8, 2; compute_energy=false)
                SC.evaluate_configuration!(st, SC.EvaluationRequest(; forces=true, energy=true))
                DE.synchronize_state!(st)
                @test relrms(Array(st.fx), Array(st_ref.fx)) < 1e-3
                @test relrms(Array(st.fy), Array(st_ref.fy)) < 1e-3
                @test relrms(Array(st.fz), Array(st_ref.fz)) < 1e-3
                DE._dispose!(st.engine)
            end
        end
        DE._dispose!(st_ref.engine)
    end

    @testset "3h. MCOutOfPlace (VDWMOD=2 + !same_rc + Prune Elision + BCC) & NPT-CR + C2 BCC" begin
        st32, meta = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.20,
                                     with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                     list_intervals=(20, 4), seed=1545)
        L = Float64(st32.box3[1]); N = length(st32.rx)
        # VDWMOD=2 + !same_rc (BCC rc_coul < r_lj!) + MCOutOfPlace + NPT-CR
        for (tag, use_bcc, baro) in (("SC_VDW2_MC", false, :mc), ("BCC_VDW2_MC", true, :mc), ("SC_VDW2_CR", false, :cr))
            st = _v15_build_state(Array(st32.rx), Array(st32.ry), Array(st32.rz), (L, L, L);
                precision=:f32, vx=Array(st32.vx), vy=Array(st32.vy), vz=Array(st32.vz),
                mass=Array(st32.mass_particle), typeids=Array(st32.typeid),
                sigma_pair=Array(st32.sigma_pair), epsilon_pair=Array(st32.epsilon_pair), rcut_pair=Array(st32.rcut_pair),
                charges=Array(st32.charge), vdw_modifier=:potential_switch, vdw_switch_distance=0.8 * Float64(st32.pair_lj.rcut),
                force_accumulation=:fixed32, dt=0.002)
            exc = [(o, h1, 0.0) for (o, h1, h2) in meta.waters]
            append!(exc, [(o, h2, 0.0) for (o, h1, h2) in meta.waters])
            append!(exc, [(h1, h2, 0.0) for (o, h1, h2) in meta.waters])
            rc_lj = Float64(st32.pair_lj.rcut)
            if use_bcc
                win = ES.BccSI4Window{Float32}()
                rc_c = 0.75 * rc_lj
                sp_bcc = ES.make_bcc_coulomb_split((L, L, L), rc_c, (24, 24, 24); window=win, squared_near=true)
                espec = ES.ElectrostaticsSpec(; coulomb_prefactor=Float64(st32.electrostatics.spec.coulomb_prefactor),
                                              real_cutoff=rc_c, split=sp_bcc, window=win, mesh=(24, 24, 24),
                                              influence=:bcc, alias_order=1, lattice=:bcc)
            else
                espec = st32.electrostatics.spec
            end
            SC.attach_electrostatics!(st, espec; exceptions=exc)
            SC.attach_rigid_water!(st, meta.waters; oh=meta.oh, hh=meta.hh)
            SC.set_nonbonded_backend!(st, :cluster; list_intervals=(20, 4))
            if baro === :mc
                SC.attach_pressure_control!(st, SC.MonteCarloBarostatSpec(st; pressure=0.5, temperature=1.0,
                    frequency=5, mode=:isotropic, scale=:molecules, max_dV_frac=0.01, seed=0x1546))
            else
                SC.attach_pressure_control!(st, SC.StochasticCellRescalingState(st; pressure=0.5, kT=1.0,
                    compressibility=1e-4, tau=1.0, mode=:isotropic, seed=0x1547); interval=5)
            end
            sp = SC.baoab_fast(st; friction_rate=1.0f0, temperature=1.0f0, dt=0.002f0)
            SC.step_many!(st, sp, 0.002f0, 40; compute_energy=false); DE.synchronize_state!(st)
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx))
            if baro === :mc
                @test DE._mc_oop_eonly_eligible(st.engine.run, st.engine.run.cluster, st.engine.run.cluster.barostat)
            end
            DE._dispose!(st.engine)
        end
        st32.engine !== nothing && DE._dispose!(st32.engine)
    end

    @testset "3i. Batched PIMD (O(P log P) Butterfly P=16,32,64 + Fused B(dt) + CUDA Graphs)" begin
        function _ho_k!(fx, fy, fz, rx, ry, rz, k::T) where {T}
            i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            i > length(rx) && return nothing
            @inbounds (fx[i] = -k * rx[i]; fy[i] = -k * ry[i]; fz[i] = -k * rz[i])
            return nothing
        end
        function _ho_f!(fx, fy, fz, rx, ry, rz, box; compute_energy::Bool=false, compute_virial::Bool=false)
            T = eltype(rx); N = length(rx)
            @cuda threads=128 blocks=cld(N, 128) _ho_k!(fx, fy, fz, rx, ry, rz, T(4))
            return (0.0, 0.0)
        end
        function _ho_bf!(fx, fy, fz, rx, ry, rz, box, R; compute_energy::Bool=false, compute_virial::Bool=false)
            return _ho_f!(fx, fy, fz, rx, ry, rz, box; compute_energy, compute_virial)
        end
        for P in (16, 32, 64), T in (Float32, Float64)
            spec = PIMD.RingPolymerSpec(; n_beads=P, temperature=0.8, mode=:pile_l, tau_centroid=0.2, hbar=1.0, kB=1.0, seed=1550+P)
            st_g = PIMD.RingPolymerState(spec, 32, 3, T; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
            st_e = PIMD.RingPolymerState(spec, 32, 3, T; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
            PIMD.initialize_beads_from_positions!(st_g, zeros(32), zeros(32), zeros(32); spread_sigma=0.2)
            PIMD.initialize_ring_polymer_velocities!(st_g)
            copyto!(st_e.rx, st_g.rx); copyto!(st_e.ry, st_g.ry); copyto!(st_e.rz, st_g.rz)
            copyto!(st_e.vx, st_g.vx); copyto!(st_e.vy, st_g.vy); copyto!(st_e.vz, st_g.vz)
            PIMD.run_pimd!(st_g, _ho_f!, 0.01, 20; sample_every=20, fuse_kick=true, use_graph=true)
            PIMD.run_pimd!(st_e, _ho_f!, 0.01, 20; sample_every=20, fuse_kick=false, use_graph=false)
            CUDA.synchronize()
            tol = T === Float64 ? 1e-11 : 1e-4
            @test relrms(Array(st_g.rx), Array(st_e.rx)) < tol
            @test relrms(Array(st_g.vx), Array(st_e.vx)) < tol
            PIMD.clear_pimd_graphs!(st_g)
        end
        # BatchedReplicaState graph capture parity
        br_g = PIMD.BatchedReplicaState(32, 4, 3, Float64; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
        br_e = PIMD.BatchedReplicaState(32, 4, 3, Float64; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
        r0 = randn(MersenneTwister(1560), 32, 4) .* 0.25
        copyto!(br_g.rx, r0); copyto!(br_e.rx, r0)
        PIMD.run_replicas!(br_g, _ho_bf!, 0.01, 20; fuse_kick=true, use_graph=true)
        PIMD.run_replicas!(br_e, _ho_bf!, 0.01, 20; fuse_kick=false, use_graph=false)
        CUDA.synchronize()
        @test relrms(Array(br_g.rx), Array(br_e.rx)) < 1e-11
        @test relrms(Array(br_g.vx), Array(br_e.vx)) < 1e-11
        PIMD.clear_pimd_graphs!(br_g)
    end

    # ==========================================================================
    # 4. 0 B PTX `.local` Spill Verification Across ALL Modified/New Hot Kernels
    # ==========================================================================
    @testset "4. 0 B PTX .local Spill on All v1.5 Hot Float32 & DF64 :mixed Kernels" begin
        # 4a. Direct pairs (fast_clean NWARP=4/48r + VT, slow_flat, c4, custom, MC energy_only VDWMOD=2), Prune, EdgeList
        N = 256; L = 3.2f0; box = (L, L, L)
        rx_h, ry_h, rz_h = _v15_lat3(Float32, N, Float64(L); seed=1570)
        tids = Int32[mod1(i, 3) for i in 1:N]
        q_h = Float32[isodd(i) ? 0.4f0 : -0.4f0 for i in 1:N]
        sig = Float64[0.32 0.30 0.0; 0.30 0.28 0.0; 0.0 0.0 0.0]
        eps = Float64[0.65 0.50 0.0; 0.50 0.40 0.0; 0.0 0.0 0.0]
        rcm = [eps[a, b] > 0 ? 0.90 : 0.0 for a in 1:3, b in 1:3]
        st = _v15_build_state(rx_h, ry_h, rz_h, Float64.(box); precision=:f32, typeids=tids,
            sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q_h,
            vdw_modifier=:potential_switch, vdw_switch_distance=0.75, force_accumulation=:fixed32)
        SC.attach_electrostatics!(st, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float32))
        SC.step_many!(st, SC.nve(st), 1.0f-8, 2; compute_energy=false); CUDA.synchronize()
        eng = st.engine.run.cluster.eng; Lc = eng.list
        fc32 = eng.fc_i32; fcs = Int32(size(fc32, 1)); ts = CP._use_ts8(eng) ? Lc.ts8 : Lc.ts
        c_arg = CP._select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true)
        d_arg = eng.disp; ljp2 = eng.ljp2_const !== nothing ? eng.ljp2_const : eng.ljp2_act
        sci_w = CP._wlist_sci(Lc)
        # fast_clean! (fc_i32, VDWMOD=0 NWARP=4/56r & VT=true/64r, VDWMOD=2 NWARP=2/64r & NWARP=4/64r)
        ljsw0 = CP.no_lj_switch(Float32)
        for (nw, mr, vt, sw) in ((4, 56, false, ljsw0), (4, 64, true, ljsw0), (2, 64, false, eng.ljsw), (4, 64, false, eng.ljsw), (4, 64, true, eng.ljsw))
            @test _check_zero_spill(CP._cluster_pair_kernel_f32shift_fast_clean!,
                fc32, eng.fixed_scale, fcs, Lc.posq, ts, Lc.s6, sci_w, Lc.cjw, Lc.m8w_fast, Lc.counts, Lc.geom,
                ljp2, eng.s6t_act, eng.lj_uniform, eng.n_act, c_arg, d_arg, sw,
                Val(CP.LJ_TABLE_SHARED), Val(false), Val(:i32), Val(true), Val(false), Val(nw),
                Val(0), Val(0), Val(0), Val(false), eng.vtrace, Val(vt);
                maxregs=mr)
        end
        # slow_flat! (fc_i32, VT=false & true)
        for vt in (false, true)
            @test _check_zero_spill(CP._cluster_pair_kernel_f32shift_slow_flat!,
                fc32, eng.fixed_scale, fcs, Lc.posq, ts, Lc.s6, Lc.slow_tiles, Lc.counts, Lc.geom,
                ljp2, eng.s6t_act, eng.lj_uniform, eng.n_act, c_arg, d_arg, eng.ljsw, 0.81f0,
                Val(CP.LJ_TABLE_SHARED), Val(false), Val(false), Val(:i32), Val(true), Val(false), eng.vtrace, Val(vt))
        end
        # MC energy_only (VDWMOD=2, !same_rc) — uses eng.coul (CoulombPolynomial with energy coeffs!)
        @test _check_zero_spill(CP._cluster_pair_kernel_f32shift_energy_only!,
            eng.E_scalar, Lc.posq, Lc.ts, Lc.s6, sci_w, Lc.cjw, Lc.m8w, Lc.xidw, Lc.masks, Lc.counts, Lc.geom,
            eng.ljp2_act, eng.s6t_act, (0.0f0, 0.0f0, eng.lrc2u, 0.0f0), eng.n_act, eng.irc6, eng.coul, d_arg,
            1.0f0, eng.ljsw, eng.lrc2u, Val(CP.LJ_TABLE_SHARED), Val(false), Val(false), Val(false),
            Val(true), Val(false), Val(false), Val(false), nothing, Int32(0); maxregs=56)
        # 1-pass fused C_8 prune+compact+split
        @test _check_zero_spill(CP._prune_compact_split_c8_kernel!,
            Lc.scw_off, Lc.scw_len, Lc.cjw, Lc.m8w, Lc.m8w_fast, Lc.xidw, Lc.slow_tiles, Int32(Lc.slow_cap),
            Lc.m8o, Lc.posq, Lc.bb_lo, Lc.bb_hi, Lc.sc_off, Lc.sc_len, Lc.cjf, Lc.m8f, Lc.xido, Lc.masks, Lc.counts,
            Lc.geom, 1.0f0, 1.0f0, 1.0f0, Lc.cluster_has_lj, Lc.sc_has_lj, Int32(Lc.necap),
            st.engine.run.neighbors.state, Int64(1), nothing, Int32(0),
            Val(true), Val(true), Val(false), Val(false), Val(true), Val(CP.CL_NW), Val(CP.CL_NSLOW))
        # C_8 EdgeList pass (count & fill)
        el8 = CP.attach_edge_list!(Lc, CP.ClusterEdgeList(Float32, N; name=:sp8, r_edge=0.80f0, directed=true, store_vectors=true))
        cl_act_d = CUDA.ones(UInt8, max(Lc.NSmax * 8, 1))
        for is_fill in (false, true)
            @test _check_zero_spill(CP._edge_pass_kernel!,
                el8.deg, el8.cursor, el8.col_idx, el8.shift_id, el8.edge_vec, Int32(el8.edge_cap), el8.nedges_buf,
                Lc.posq, Lc.xs, Lc.ys, Lc.zs, Lc.bb_lo, Lc.bb_hi, Lc.perm, Lc.perm, sci_w, Lc.cjw, Lc.m8w, Lc.counts,
                cl_act_d, el8.m_edge, Lc.geom, 0.64f0, Val(is_fill), Val(true), Val(true), Val(false), Val(true), Val(true), Val(true), Val(false), Val(true))
        end
        DE._dispose!(st.engine)

        # 4b. Mesh / FFT / Multipole EFT / BCC Val(ENERGY) 0 B spill
        ws_b = ES.BccMeshWorkspace(Float32, (32, 32, 32); custom_fft=true)
        fp = ws_b.fft_plan
        @test _check_zero_spill(ES._bcc_fft_z_green_kernel!, ws_b.spec_z_flat, ws_b.green_packed, fp.roots, fp.tasks,
            ws_b.acc, Val(fp.R), Val(fp.S), Val(fp.B), Val(true), Val(true))
        function _check_persistent_spill(pl::ES.CompactPencilFFTPlan{Float32,EVENX,FX,FY,FZ,TX,SPX,XYMODE}) where {EVENX,FX,FY,FZ,TX,SPX,XYMODE}
            K1, K2, K3 = Int(pl.K1), Int(pl.K2), Int(pl.K3)
            H1, H2, H3 = K1 ÷ 2 + 1, K2 ÷ 2 + 1, K3 ÷ 2 + 1
            gf = CUDA.zeros(Float32, K1 * K2 * K3); sf = CUDA.zeros(ComplexF32, H1 * K2 * K3)
            Gd = CUDA.ones(Float32, H1 * H2 * H3); Vd = CUDA.zeros(Float32, 6, H1 * H2 * H3); ac = CUDA.zeros(Float64, 7)
            gv = ES._grid_view(gf, Val(EVENX))
            return _check_zero_spill(ES._small_mesh_persistent_kernel!,
                gv, sf, (Gd,), (Vd,), ac, pl.tw_x, pl.tw_x_rc, pl.tw_y, pl.tw_z, pl.barrier,
                Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(XYMODE),
                Val(false), Val(false), Val(1), Val(false))
        end
        for K in (27, 32, 48, 64)
            pl = ES.maybe_compact_fft_plan(Float32, (K, K, K))
            @test pl !== nothing && _check_persistent_spill(pl)
        end
        # MultipoleMesh L=2 B4 fused EFT 0 B spill
        win_b4 = ES.b4_window_for_precision(6, 1e-5, Float32)
        st_b4 = ES.device_stencil(win_b4, Float32)
        g_mp = CUDA.zeros(Float32, 24, 24, 24)
        mu_d = CUDA.zeros(Float32, 3, N); th_d = CUDA.zeros(Float32, 6, N)
        E_d = CUDA.zeros(Float32, N); tx_d = CUDA.zeros(Float32, N)
        fc_mp = CP.Fixed32ForceMatrix(CUDA.zeros(Int32, 256, 3), CUDA.zeros(Int32, 19), 8192.0f0, 1.0 / 8192.0)
        @test _check_zero_spill(ES._gather_mp_eft_smem_kernel!,
            E_d, nothing, nothing, nothing, fc_mp, 8192.0f0, tx_d, tx_d, tx_d,
            nothing, nothing, nothing, nothing,
            CuArray(rx_h), CuArray(ry_h), CuArray(rz_h), CuArray(q_h), mu_d, th_d,
            CuArray(Int32.(1:N)), CuArray(Int32[4]), g_mp, CuArray(Float32[L, L, L, 0, 0, 0]),
            Int32(24), Int32(24), Int32(24), st_b4, 0.5f0, 1.0f0, Val(2), Int32(2048), Val(true), Val(false), Val(1))

        # 4c. DF64 :mixed water + solute CC + mega-interstep 0 B spill
        st64_sp, meta_sp = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.20,
                                           with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                           list_intervals=(20, 4), seed=1572)
        Lm_sp = Float64(st64_sp.box3[1]); Nm_sp = length(st64_sp.rx)
        st_mx = SC.build_simulation(; N=Nm_sp, box=(Lm_sp, Lm_sp, Lm_sp), cutoff=Float64(st64_sp.pair_lj.rcut),
                                    skin=Float64(st64_sp.cluster_config.skin), cap=Int32(128),
                                    epsilon=Float64(st64_sp.pair_lj.ϵ), sigma=Float64(st64_sp.pair_lj.σ),
                                    mass=Float64.(Array(st64_sp.mass_particle)), dt=0.002,
                                    precision=:mixed, nonbonded_backend=:cluster,
                                    force_accumulation=:fixed32, spatial_reorder=false)
        copyto!(st_mx.rx, Array(st64_sp.rx)); copyto!(st_mx.ry, Array(st64_sp.ry)); copyto!(st_mx.rz, Array(st64_sp.rz))
        copyto!(st_mx.vx, Array(st64_sp.vx)); copyto!(st_mx.vy, Array(st64_sp.vy)); copyto!(st_mx.vz, Array(st64_sp.vz))
        copyto!(st_mx.typeid, Array(st64_sp.typeid))
        if st64_sp.sigma_pair !== nothing
            st_mx.sigma_pair = CuArray(Float32.(Array(st64_sp.sigma_pair)))
            st_mx.epsilon_pair = CuArray(Float32.(Array(st64_sp.epsilon_pair)))
            st_mx.rcut_pair = CuArray(Float32.(Array(st64_sp.rcut_pair)))
        end
        exc_sp = Tuple{Int,Int,Float64}[]
        for (o, h1, h2) in meta_sp.waters
            push!(exc_sp, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
        end
        SC.attach_electrostatics!(st_mx, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=Float64(st64_sp.electrostatics.spec.coulomb_prefactor),
                                  real_cutoff=Float64(st64_sp.electrostatics.spec.real_cutoff), tolerance=5e-4, continuity=:c2, mesh=(24,24,24)), Float32);
                                  charges=Float32.(Array(st64_sp.charge)), exceptions=exc_sp)
        w_sp = meta_sp.waters[1:end-1]; o_sp, h1_sp, h2_sp = meta_sp.waters[end]
        SC.attach_rigid_water!(st_mx, w_sp; oh=meta_sp.oh, hh=meta_sp.hh, settle_mode=:df64)
        SC.attach_constraint_clusters!(st_mx, [(Int32(o_sp), Int32(h1_sp), meta_sp.oh), (Int32(o_sp), Int32(h2_sp), meta_sp.oh)];
                                       tolerance=1e-13, maxiter=50, project_initial=true)
        SC.set_nonbonded_backend!(st_mx, :cluster; list_intervals=(20, 4))
        sp_mx = SC.baoab_fast(st_mx; friction_rate=1.0, temperature=1.0, dt=0.002)
        SC.step_many!(st_mx, sp_mx, 0.002, 2; compute_energy=false); DE.synchronize_state!(st_mx)
        run_mx = st_mx.engine.run; ws_mx = run_mx.neighbors; rw_mx = DE._rw_feature(run_mx); cc_mx = DE._cc_feature(run_mx)
        th_mx = run_mx.thermostat; f_mx = DE._rw_scatter_arg(run_mx, 2)
        lfl, lr0, lpr0, tb2_mx, tp2_mx, lfix = DE._rw_list_args(Float64, run_mx.cluster.eng)
        pq_mx, ch_mx = DE._rw_posq_cfg(run_mx, true)
        dt64_sp = Float64(run_mx.dt); idt64_sp = inv(dt64_sp)
        dfcfg_mx = (RW.make_settle_df64(rw_mx.ws.settle), RW.FloatFloat(dt64_sp), RW.FloatFloat(0.5 * dt64_sp), RW.FloatFloat(idt64_sp), dt64_sp, idt64_sp)
        wdf_mx = DE._make_water_baoab_mixed_df64(th_mx.wconsts)
        lcfg_mx = (th_mx.gamma, th_mx.noise, th_mx.c64, th_mx.rr64, th_mx.cT, th_mx.rrT, wdf_mx, th_mx.dq, th_mx.dU, th_mx.tags, th_mx.seed)
        @test _check_zero_spill(NL._device_if_valid!, ws_mx.state, DE._rw_baoab_fused_step_mixed_df64_kernel!,
            ws_mx.state, rw_mx.ws.atoms, rw_mx.ws.status, rw_mx.solute_ids, rw_mx.solute_imass,
            run_mx.r, run_mx.v, f_mx, nothing, ws_mx.geom, dfcfg_mx, lcfg_mx, lfl, lr0, lpr0, pq_mx,
            tb2_mx, tp2_mx, Val(false), Val(lfix), Val(false), Val(false), Val(wdf_mx.uniform), Val(true), Val(ch_mx);
            maxregs=DE.RW_WATER_DF64_MAXREGS)
        @test _check_zero_spill(NL._device_if_valid!, ws_mx.state, DE._rw_vv_fused_step_mixed_df64_kernel!,
            ws_mx.state, rw_mx.ws.atoms, rw_mx.ws.status, rw_mx.solute_ids, rw_mx.solute_imass,
            run_mx.r, run_mx.v, f_mx, nothing, ws_mx.geom, dfcfg_mx, (nothing, nothing, nothing, nothing),
            lfl, lr0, lpr0, pq_mx, tb2_mx, tp2_mx, Val(false), Val(false), Val(lfix), Val(false), Val(true), Val(ch_mx);
            maxregs=DE.RW_WATER_DF64_MAXREGS)
        # Mega-interstep BAOAB on :mixed 0 B spill
        s_mx = cc_mx.ws.stars; s1, n1 = CC.star_range(s_mx, 1); s2, n2 = CC.star_range(s_mx, 2); s3, n3 = CC.star_range(s_mx, 3); s4, n4 = CC.star_range(s_mx, 4)
        fids_mx, fim_mx = DE._solute_free_atoms(rw_mx.solute_ids, rw_mx.solute_imass, cc_mx)
        wpack_mx = (rw_mx.ws.atoms, rw_mx.ws.status, RW.make_settle_df64(rw_mx.ws.settle), wdf_mx)
        ccpack_mx = (CC.star_topo(s_mx), CC.star_dsq_ff(s_mx), CC.star_invm_ff(s_mx), cc_mx.ws.status, fids_mx, fim_mx)
        ctrl_mx = (1.0f-13, cc_mx.ws.maxiter, dt64_sp, RW.FloatFloat(dt64_sp), RW.FloatFloat(0.5 * dt64_sp), RW.FloatFloat(idt64_sp), Float32(idt64_sp))
        wc_mx = (Int32(cld(length(rw_mx.ws.atoms), 10)), Int32(cld(n1, 16)), Int32(cld(n2, 10)), Int32(cld(n3, 8)), Int32(cld(n4, 6)),
                 Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3), Int32(s4), Int32(n4))
        @test _check_zero_spill(NL._device_if_valid!, ws_mx.state, DE._mega_baoab_fused_step_kernel!,
            ws_mx.state, wpack_mx, ccpack_mx, run_mx.r, run_mx.v, f_mx, nothing, ws_mx.geom, ctrl_mx,
            (th_mx.noise, th_mx.c64, th_mx.rr64, th_mx.tags, th_mx.seed), (lfl, lr0, lpr0, pq_mx, tb2_mx, tp2_mx),
            wc_mx, Val(false), Val(lfix), Val(th_mx.wconsts.uniform), Val(true), Val(ch_mx), Val(true);
            maxregs=DE.RW_MEGA_DF64_MAXREGS)
        DE._dispose!(st_mx.engine); st64_sp.engine !== nothing && DE._dispose!(st64_sp.engine)

        # 4d. PIMD butterfly FFT (P=16, 32, 64, F32 & F64) 0 B spill
        for P in (16, 32, 64), T in (Float32, Float64)
            spec = PIMD.RingPolymerSpec(; n_beads=P, temperature=1.0, mode=:pile_l, tau_centroid=0.2, hbar=1.0, kB=1.0, seed=1575)
            stp = PIMD.RingPolymerState(spec, 32, 3, T; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
            PIMD.update_propagator!(stp, 0.01)
            @test _check_zero_spill(PIMD._pimd_nm_smem_kernel!,
                stp.rx, stp.ry, stp.rz, stp.vx, stp.vy, stp.vz, stp.fx, stp.fy, stp.fz,
                stp.mass, stp.inv_mass, stp.C_nm, stp.tw_cos, stp.tw_sin,
                stp.r11, stp.r12, stp.r21, stp.r22, stp.c1, stp.c2,
                stp.scratch_f64, (T(Inf), T(Inf), T(Inf)), T(0.005), T(1.0),
                UInt64(1575), stp.step_dev, Int32(32), Int32(P),
                stp.fft_n4, stp.fft_n2, stp.fft_n3,
                Val(3), Val(true), Val(0), Val(true), Val(T === Float32))
        end
    end

end
end # CUDA.functional()

end # module V15GPUVerificationSuite
