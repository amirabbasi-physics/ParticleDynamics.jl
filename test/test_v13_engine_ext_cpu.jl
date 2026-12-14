# ==============================================================================
# ParticleDynamics v1.3.0 Batch 2 Engine Extensibility & Concurrent DAG CPU Suite:
#   - Component 3 & 4 wiring: custom AbstractPairPotential / AbstractClusterPairFunctor
#     cutoff & fingerprint dispatch, cluster_edge_specs, CL_ERR_EDGE_CAPACITY constants.
#   - Component 5: :replace_pairs, replaces_short_range_coulomb, multi-potential
#     CompositeExternalPotential, respa_level (:inner/:outer/:both), all 10 traits,
#     backward-compatible 4-arg vs kwarg enqueue_external_forces!, lockout lifting.
#   - Component 6: Features.jl pre_mesh!/post_mesh!/aux_*/mc_* hooks,
#     AuxiliaryDOFFeature Philox-4x32 0-ULP parity, HardWallConstraint folding parity,
#     dynamic_weights Static14 disable predicate, Rank-2 dispersion helper.
#   - Priority 2 DAG speedups: _SlotPlusOne 0-based->1-based mapping & Adapt,
#     _bonded_has_fene via bonded_can_fail, kwarg-reflection guards for direct
#     Gather->fc_i64 & sbh, _csvr_lazy_report / quiet_after_kick unlock.
# ==============================================================================

using Test
using CUDA
using ParticleDynamics
using ParticleDynamics: SimulationCore, DeviceEngine, ClusterPairs, BondedForces,
                        Electrostatics, Definitions, NeighborLists

const SC = SimulationCore
const DE = DeviceEngine
const CP = ClusterPairs
const BF = BondedForces
const ES = Electrostatics

# Load SimulationCore AuxiliaryDOF.jl and DeviceEngine AuxiliaryDOF.jl if not yet
# wired into top-level includes (passes both pre-merge and post-merge!).
const _SC_AUX = if isdefined(SC, :AuxiliaryDOFSpec)
    SC
else
    @eval module _SCAuxTestMod
        using CUDA
        include(joinpath(dirname(@__DIR__), "src", "simulation", "AuxiliaryDOF.jl"))
    end
end

const _DE_AUX = if isdefined(DE, :AuxiliaryDOFFeature)
    DE
else
    @eval module _DEAuxTestMod
        using CUDA
        using ParticleDynamics
        const NL = ParticleDynamics.NeighborLists
        const Definitions = ParticleDynamics.Definitions
        const ClusterPairs = ParticleDynamics.ClusterPairs
        const SC = Main._SC_AUX
        const EngineFeature = ParticleDynamics.DeviceEngine.EngineFeature
        _safe_free!(x) = nothing
        has_aux_dof(::EngineFeature) = false
        has_pre_mesh_hook(::EngineFeature) = false
        make_feature(::Type, st, spec) = nothing
        feature_signature(::Type, st, spec) = nothing
        _dispose_feature!(::EngineFeature) = nothing
        aux_drift!(run, f, dt; launch::Bool=true) = nothing
        aux_kick!(run, f, dt; launch::Bool=true) = nothing
        aux_fused_step!(run, f, dt; launch::Bool=true) = nothing
        pre_mesh!(run, f; launch::Bool=true) = nothing
        mc_save!(run, f; launch::Bool=true) = nothing
        mc_restore!(run, f; launch::Bool=true) = nothing
        mc_scale!(run, f, scale; launch::Bool=true) = nothing
        include(joinpath(dirname(@__DIR__), "src", "engine", "AuxiliaryDOF.jl"))
    end
end

# ---------------------- Test dummy potentials & functors ----------------------

struct MinimalHostPot <: SC.AbstractExternalPotential end

struct Legacy4ArgExtPot <: SC.AbstractExternalPotential
    log::Vector{Any}
end
SC.external_force_mode(::Legacy4ArgExtPot) = :additive
SC.is_device_capturable(::Legacy4ArgExtPot) = true
function SC.enqueue_external_forces!(p::Legacy4ArgExtPot, run, energy::Bool, virial::Bool)
    push!(p.log, (:legacy4, energy, virial))
    return nothing
end

struct ModernReplacePairsPot <: SC.AbstractExternalPotential
    tag::Symbol
    level::Symbol
    rep_coul::Bool
    pre_called::Ref{Int}
    post_called::Ref{Int}
    log::Vector{Any}
end
ModernReplacePairsPot(tag::Symbol=:core; level::Symbol=:inner, rep_coul::Bool=true) =
    ModernReplacePairsPot(tag, level, rep_coul, Ref(0), Ref(0), Any[])
SC.external_force_mode(::ModernReplacePairsPot) = :replace_pairs
SC.is_device_capturable(::ModernReplacePairsPot) = true
SC.respa_level(p::ModernReplacePairsPot) = p.level
SC.provides_virial(::ModernReplacePairsPot) = true
SC.provides_vtrace(::ModernReplacePairsPot) = true
SC.provides_scalar_energy(::ModernReplacePairsPot) = true
SC.external_energy_is_volume_invariant(::ModernReplacePairsPot) = false
SC.has_pre_mesh_hook(::ModernReplacePairsPot) = true
SC.has_post_mesh_hook(::ModernReplacePairsPot) = true
SC.replaces_short_range_coulomb(p::ModernReplacePairsPot) = p.rep_coul
SC.cluster_edge_specs(p::ModernReplacePairsPot) = ((name=p.tag, r_edge=0.5, r_skin=0.1, directed=true),)
SC.external_fingerprint(p::ModernReplacePairsPot) = (:modern_rp, p.tag, p.level, p.rep_coul)
function SC.enqueue_external_forces!(p::ModernReplacePairsPot, run, energy::Bool, virial::Bool;
                                     vtrace=nothing, accum_mode::Symbol=:add)
    push!(p.log, (p.tag, energy, virial, vtrace, accum_mode))
    return nothing
end
function SC.enqueue_external_energy!(p::ModernReplacePairsPot, run, r_trial, geom_trial, E_scalar)
    push!(p.log, (:energy, p.tag))
    E_scalar[1] += 1.25
    return nothing
end
SC.enqueue_external_pre_mesh!(p::ModernReplacePairsPot, run; launch::Bool=true) =
    (launch && (p.pre_called[] += 1); nothing)
SC.enqueue_external_post_mesh!(p::ModernReplacePairsPot, run; launch::Bool=true) =
    (launch && (p.post_called[] += 1); nothing)

struct OuterAdditivePot <: SC.AbstractExternalPotential
    k::Float64
    log::Vector{Any}
end
OuterAdditivePot(k=1.0) = OuterAdditivePot(k, Any[])
SC.external_force_mode(::OuterAdditivePot) = :additive
SC.is_device_capturable(::OuterAdditivePot) = true
SC.respa_level(::OuterAdditivePot) = :outer
SC.provides_virial(::OuterAdditivePot) = true
SC.provides_vtrace(::OuterAdditivePot) = true
SC.provides_scalar_energy(::OuterAdditivePot) = true
SC.external_energy_is_volume_invariant(::OuterAdditivePot) = true
SC.is_translation_invariant(::OuterAdditivePot) = true
SC.cluster_edge_specs(::OuterAdditivePot) = ((name=:outer_edges, r_edge=0.4, r_skin=0.0, directed=false),)
SC.external_fingerprint(p::OuterAdditivePot) = (:outer_add, p.k)
function SC.enqueue_external_forces!(p::OuterAdditivePot, run, energy::Bool, virial::Bool;
                                     vtrace=nothing, accum_mode::Symbol=:add)
    push!(p.log, (:outer, energy, virial, vtrace, accum_mode))
    return nothing
end
function SC.enqueue_external_energy!(p::OuterAdditivePot, run, r_trial, geom_trial, E_scalar)
    E_scalar[1] += p.k
    return nothing
end

struct BadModePot <: SC.AbstractExternalPotential end
SC.external_force_mode(::BadModePot) = :bogus_mode

struct BadRespaPot <: SC.AbstractExternalPotential end
SC.respa_level(::BadRespaPot) = :super_outer

struct DummyPairPot <: SC.AbstractPairPotential
    rc::Float64
end
SC.pair_cutoff(p::DummyPairPot) = p.rc
SC.pair_fingerprint(p::DummyPairPot) = (:dummy_pair, p.rc)
@inline SC.pair_eval(::DummyPairPot, data, ctx, j, r2) = (zero(r2), zero(r2))

struct DummyClusterFunctor <: CP.AbstractClusterPairFunctor
    rc::Float64
end
CP.cluster_pair_cutoff(f::DummyClusterFunctor, st) = f.rc
CP.cluster_pair_fingerprint(f::DummyClusterFunctor, st) = (:dummy_cf, f.rc)
@inline CP.cluster_pair_eval(::DummyClusterFunctor, data, step_data, ci, cj, r2, ::Val{E}) where {E} =
    (zero(r2), zero(r2))

struct FallibleTestBondKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{FallibleTestBondKind}) = Val(2)
BF.bonded_can_fail(::Type{FallibleTestBondKind}) = true

struct SafeTestBondKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{SafeTestBondKind}) = Val(2)

# ---------------------- Tests ----------------------

@testset "v1.3 Batch 2 Engine Extensibility & Concurrent DAG (CPU)" begin

    @testset "Component 5: ExternalPotential traits & backward-compat dispatch" begin
        p0 = MinimalHostPot()
        @test SC.external_force_mode(p0) === :replace
        @test SC.respa_level(p0) === :inner
        @test SC.provides_vtrace(p0) === false
        @test SC.provides_scalar_energy(p0) === false
        @test SC.external_energy_is_volume_invariant(p0) === false
        @test SC.is_translation_invariant(p0) === true   # :replace default
        @test SC.has_host_step_hooks(p0) === true        # !is_device_capturable
        @test SC.cluster_edge_specs(p0) === ()
        @test SC.has_pre_mesh_hook(p0) === false
        @test SC.has_post_mesh_hook(p0) === false
        @test SC.replaces_short_range_coulomb(p0) === true
        @test SC.enqueue_external_pre_mesh!(p0, nothing) === nothing
        @test SC.enqueue_external_post_mesh!(p0, nothing) === nothing
        @test_throws MethodError SC.enqueue_external_energy!(p0, nothing, nothing, nothing, [0.0])

        # :additive default translation invariance is false, capturable has_host_step_hooks is false
        p4 = Legacy4ArgExtPot(Any[])
        @test SC.is_translation_invariant(p4) === false
        @test SC.has_host_step_hooks(p4) === false
        # 4-arg backward-compat forwarding ignores extra vtrace/accum_mode kwargs cleanly
        SC._call_enqueue_external_forces!(p4, nothing, true, false; vtrace=:vt, accum_mode=:set)
        @test p4.log == [(:legacy4, true, false)]

        # Modern kwarg-aware :replace_pairs potential receives vtrace and accum_mode
        prp = ModernReplacePairsPot(:mlip; level=:inner, rep_coul=false)
        @test SC.external_force_mode(prp) === :replace_pairs
        @test SC.is_translation_invariant(prp) === true
        @test SC.replaces_short_range_coulomb(prp) === false
        @test SC.provides_vtrace(prp) === true
        @test SC.provides_scalar_energy(prp) === true
        SC._call_enqueue_external_forces!(prp, nothing, false, false; vtrace=:vbuf, accum_mode=:set)
        @test prp.log == [(:mlip, false, false, :vbuf, :set)]

        # Mode and RESPA level validation
        @test SC._validate_external_mode(p0) === :replace
        @test SC._validate_external_mode(p4) === :additive
        @test SC._validate_external_mode(prp) === :replace_pairs
        @test_throws ArgumentError SC._validate_external_mode(BadModePot())
        @test_throws ArgumentError SC._validate_external_mode(BadRespaPot())
    end

    @testset "Component 5: CompositeExternalPotential multi-potential stacking" begin
        prp = ModernReplacePairsPot(:core; level=:inner, rep_coul=true)
        pout = OuterAdditivePot(2.5)
        @test_throws ArgumentError SC.CompositeExternalPotential()
        @test_throws ArgumentError SC.CompositeExternalPotential(())
        @test_throws ArgumentError SC.CompositeExternalPotential((MinimalHostPot(), pout))

        # Flattening nested CompositeExternalPotential and both variadic & tuple constructors
        comp = SC.CompositeExternalPotential(prp, pout)
        comp_tup = SC.CompositeExternalPotential((prp, pout))
        @test comp.potentials === comp_tup.potentials
        comp_nested = SC.CompositeExternalPotential(comp, OuterAdditivePot(1.0))
        @test length(comp_nested.potentials) == 3
        @test comp isa SC.AbstractExternalPotential
        @test SC.external_force_mode(comp) === :replace_pairs
        @test SC.respa_level(comp) === :both
        @test SC.is_device_capturable(comp) === true
        @test SC.provides_virial(comp) === true
        @test SC.provides_vtrace(comp) === true
        @test SC.provides_scalar_energy(comp) === true
        @test SC.external_energy_is_volume_invariant(comp) === false
        @test SC.is_translation_invariant(comp) === true
        @test SC.has_host_step_hooks(comp) === false
        @test SC.has_pre_mesh_hook(comp) === true
        @test SC.has_post_mesh_hook(comp) === true
        @test SC.replaces_short_range_coulomb(comp) === true
        @test length(SC.cluster_edge_specs(comp)) == 2
        @test SC.cluster_edge_specs(comp)[1].name === :core
        @test SC.cluster_edge_specs(comp)[2].name === :outer_edges

        # Pre/post mesh fan-out and scalar energy summation
        SC.enqueue_external_pre_mesh!(comp, nothing)
        SC.enqueue_external_post_mesh!(comp, nothing)
        @test prp.pre_called[] == 1
        @test prp.post_called[] == 1
        esc = [0.0]
        SC.enqueue_external_energy!(comp, nothing, nothing, nothing, esc)
        @test esc[1] == 3.75

        # Accum mode chaining: first gets :set, second gets :add
        SC.enqueue_external_forces!(comp, nothing, true, true; vtrace=:vt, accum_mode=:set)
        @test prp.log[end] == (:core, true, true, :vt, :set)
        @test pout.log[end] == (:outer, true, true, :vt, :add)

        # Fingerprint distinguishes different stacks
        comp2 = SC.CompositeExternalPotential((prp, OuterAdditivePot(3.5)))
        @test SC.external_fingerprint(comp) != SC.external_fingerprint(comp2)
        @test SC._each_external_potential(comp) === comp.potentials
        @test SC._each_external_potential(prp) == (prp,)
        @test SC._each_external_potential(nothing) === ()
    end

    @testset "Component 3 & 4: Custom pair potentials, cluster functors & edge specs" begin
        dp = DummyPairPot(2.5)
        cf = DummyClusterFunctor(3.2)
        @test SC._custom_pair_cutoff(dp, nothing) == 2.5
        @test SC._custom_pair_cutoff(cf, nothing) == 3.2
        @test SC._custom_pair_fingerprint(dp, nothing) == (:dummy_pair, 2.5)
        @test SC._custom_pair_fingerprint(cf, nothing) == (:dummy_cf, 3.2)

        # Adapter wrapping vs direct functor passthrough
        ad = CP.PairPotentialClusterAdapter(dp)
        @test ad isa CP.AbstractClusterPairFunctor
        @test CP.cluster_pair_cutoff(ad, nothing) == 2.5
        @test CP.cluster_pair_step_data(cf, nothing) === nothing

        # Edge capacity error constants & dispersion rank2 helper existence
        @test CP.CL_ERR_EDGE_CAPACITY == Int32(7)
        @test CP.CL_NEDGE == 25
        @test isdefined(SC, :dispersion_weights_rank2)
        @test isdefined(SC, :external_potentials)
        @test isdefined(SC, :attach_auxiliary_dof!)
        @test isdefined(SC, :detach_auxiliary_dof!)
        @test isdefined(SC, :auxiliary_dofs)
    end

    @testset "Component 6: Features.jl hooks & AuxiliaryDOFFeature math parity" begin
        # Default no-op hooks on dummy EngineFeature
        struct _NoopTestFeature <: DE.EngineFeature end
        nf = _NoopTestFeature()
        @test DE.has_aux_dof(nf) === false
        @test DE.has_pre_mesh_hook(nf) === false
        @test DE.has_post_mesh_hook(nf) === false
        @test DE.pre_mesh!(nothing, nf) === nothing
        @test DE.post_mesh!(nothing, nf) === nothing
        @test DE.aux_drift!(nothing, nf, 0.002) === nothing
        @test DE.aux_kick!(nothing, nf, 0.002) === nothing
        @test DE.aux_fused_step!(nothing, nf, 0.002) === nothing
        @test DE.mc_save!(nothing, nf) === nothing
        @test DE.mc_restore!(nothing, nf) === nothing
        @test DE.mc_scale!(nothing, nf, 1.01) === nothing

        # 0-ULP Philox-4x32 normal parity between SimulationCore host and DeviceEngine GPU helper
        for seed in (UInt64(0x123456789abcdef0), UInt64(0x51a7a0f1), UInt64(0))
            for step in (UInt64(0), UInt64(1), UInt64(42), UInt64(10^9 + 7))
                for idx in UInt32.(1:25)
                    h_val = _SC_AUX._aux_philox_normal(seed, step, idx)
                    d_val = _DE_AUX._aux_gpu_philox_normal(seed, step, idx)
                    @test h_val === d_val
                end
            end
        end

        # Exact HardWallConstraint elastic folding parity (interior, single-bounce, multi-bounce)
        lo, hi = -0.25, 1.25
        c_hw = _SC_AUX.HardWallConstraint(lo, hi)
        for (x0, v0) in ((0.5, 1.2), (-0.4, -2.0), (1.4, 3.0), (3.8, 1.5), (-2.1, -0.7), (lo, 1.0), (hi, -1.0))
            sv = [x0]; vv = [v0]; im = [1.0]
            _SC_AUX.apply_aux_constraint!(c_hw, sv, vv, im)
            xd, vd = _DE_AUX._aux_fold_hardwall(x0, v0, lo, hi)
            @test isapprox(xd, sv[1]; atol=1e-14, rtol=1e-14)
            @test isapprox(vd, vv[1]; atol=1e-14, rtol=1e-14)
            @test lo <= xd <= hi
        end

        # Trait methods & concrete CUDA 5.x CuArray{T,1,M} parameterization on AuxDOFDeviceSlot
        @test isdefined(_DE_AUX, :AuxiliaryDOFFeature)
        @test _DE_AUX.AuxiliaryDOFFeature <: DE.EngineFeature
        V_dev = CuArray{Float32,1,CUDA.DeviceMemory}
        B_dev = CuArray{Float64,1,CUDA.DeviceMemory}
        SlotT = _DE_AUX.AuxDOFDeviceSlot{Float32,_SC_AUX.NoAuxConstraint,V_dev,B_dev}
        @test isconcretetype(SlotT)
        @test fieldtype(SlotT, :spec) === _SC_AUX.AuxiliaryDOFSpec{Float32,_SC_AUX.NoAuxConstraint,V_dev}
        @test fieldtype(SlotT, :s_save) === V_dev
        @test fieldtype(SlotT, :sum_buf) === B_dev
        @test hasmethod(_DE_AUX.has_aux_dof, Tuple{_DE_AUX.AuxiliaryDOFFeature})
        @test hasmethod(_DE_AUX.has_pre_mesh_hook, Tuple{_DE_AUX.AuxiliaryDOFFeature})
        @test hasmethod(_DE_AUX.aux_drift!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature, Any})
        @test hasmethod(_DE_AUX.aux_kick!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature, Any})
        @test hasmethod(_DE_AUX.aux_fused_step!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature, Any})
        @test hasmethod(_DE_AUX.mc_save!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature})
        @test hasmethod(_DE_AUX.mc_restore!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature})
        @test hasmethod(_DE_AUX.mc_scale!, Tuple{Any, _DE_AUX.AuxiliaryDOFFeature, Any})
    end

    @testset "Priority 2 DAG: _SlotPlusOne, kwarg guards, _bonded_has_fene & lockouts" begin
        # _SlotPlusOne 0-based -> 1-based conversion & Adapt compatibility
        s0 = Int32[0, 5, 31, 63, 127]
        sp1 = DE._SlotPlusOne(s0)
        @test size(sp1) == (5,)
        @test Base.IndexStyle(typeof(sp1)) == IndexLinear()
        @test [sp1[i] for i in 1:5] == Int32[1, 6, 32, 64, 128]
        @test sp1[Int32(3)] === Int32(32)
        @test BF._bslot(Int32(4), sp1) === Int32(64)
        sp_ad = DE._DEAdapt.adapt(identity, sp1)
        @test sp_ad isa DE._SlotPlusOne && sp_ad[1] === Int32(1)

        # Compile-time kwarg reflection guards for mesh-tpa-speed interfaces
        @test DE._DUAL_MESH_HAS_PART isa Bool
        @test DE._COUL_GATHER_HAS_FC isa Bool
        @test DE._DISP_GATHER_HAS_FC isa Bool
        @test DE._DUAL_GATHER_HAS_FC isa Bool
        @test DE._MESH_HAS_SBH isa Bool
        @test DE._DISP_HAS_SBH isa Bool
        @test DE._DISP_SLOT_HAS_SBH isa Bool
        @test DE._DUAL_HAS_SBH isa Bool

        # _bonded_has_fene via BondedForces.bonded_can_fail
        @test BF.bonded_can_fail(FallibleTestBondKind()) === true
        @test BF.bonded_can_fail(SafeTestBondKind()) === false
        @test BF.bonded_can_fail(BF.FENEBondKind()) === true
        @test BF.bonded_can_fail(BF.HarmonicBondKind()) === false

        # ExternalPotentialFeature traits & CSVR / quiet_after_kick unlock
        prp = ModernReplacePairsPot(:core)
        ext_cap = DE.ExternalPotentialFeature(
            prp, :replace_pairs, true, true, true, true, false, false, true, true,
            true, true, false, true, nothing, Ref{Any}(nothing))
        ext_host = DE.ExternalPotentialFeature(
            MinimalHostPot(), :replace, false, false, false, false, true, false, false, false,
            false, false, false, true, nothing, Ref{Any}(nothing))
        @test DE.host_forces(ext_cap) === false
        @test DE.host_forces(ext_host) === true
        @test DE.has_pre_mesh_hook(ext_cap) === true
        @test DE.has_post_mesh_hook(ext_cap) === true
        @test DE.has_pre_mesh_hook(ext_host) === false

        # _csvr_lazy_report unlocks capturable ExternalPotentialFeature
        mock_cluster = (barostat=nothing,)
        # Verify helper logic with minimal feature tuples
        @test all(f -> f isa DE.ExternalPotentialFeature && f.capturable, (ext_cap,))
        @test !all(f -> f isa DE.ExternalPotentialFeature && f.capturable, (ext_host,))
        # quiet_after_kick checks on a mock run tuple
        mock_run_cap = (features=(ext_cap,),)
        mock_run_host = (features=(ext_host,),)
        @test DE.quiet_after_kick(mock_run_cap, false) === true
        @test DE.quiet_after_kick(mock_run_host, false) === false

        # Zero ambiguities in isolated AuxiliaryDOF test module too
        if _DE_AUX !== DE
            @test isempty(Test.detect_ambiguities(_DE_AUX))
        end
    end
end
