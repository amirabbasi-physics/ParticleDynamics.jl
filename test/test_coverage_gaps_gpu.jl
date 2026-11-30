module CoverageGapsGPUChecks

using Test
using Random
using CUDA
using ParticleDynamics
using ParticleDynamics: Backends, SimulationCore, NeighborLists, BondedForces,
                        Electrostatics, Workflow, Definitions

const SC = SimulationCore
const NL = NeighborLists
const BF = BondedForces
const WF = Workflow
const CCUDA = NL.ConditionalCUDA

# Direct host external provider with virial support (for ForceEvaluation._provider_evaluate!)
struct _VirialHostTrap{T} <: AbstractExternalPotential
    k::T
end
SC.provides_virial(::_VirialHostTrap) = true
SC.is_device_capturable(::_VirialHostTrap) = false
SC.needs_neighbor_list(::_VirialHostTrap) = false
function SC.external_forces!(pot::_VirialHostTrap{T}, st::SimulationState{T},
                             compute_energy::Bool, compute_virial::Bool) where {T}
    st.fx .= .-pot.k .* st.rx
    st.fy .= .-pot.k .* st.ry
    if st.rz !== nothing
        st.fz .= .-pot.k .* st.rz
    end
    if compute_energy
        if st.rz !== nothing
            @. st.Epot = T(0.5) * pot.k * (st.rx * st.rx + st.ry * st.ry + st.rz * st.rz)
        else
            @. st.Epot = T(0.5) * pot.k * (st.rx * st.rx + st.ry * st.ry)
        end
    end
    if compute_virial
        fill!(st.virial_nonbonded, zero(T))
        vxx = -pot.k * sum(abs2, st.rx)
        vyy = -pot.k * sum(abs2, st.ry)
        if st.rz === nothing
            copyto!(st.virial_global, T[vxx, vyy, zero(T)])
        else
            vzz = -pot.k * sum(abs2, st.rz)
            copyto!(st.virial_global, T[vxx, vyy, vzz, zero(T), zero(T), zero(T)])
        end
    end
    return nothing
end

# Tiny helper kernels for DeviceConditionalGraph tests
function _cg_inc_kernel!(counters, idx::Int32)
    @inbounds counters[idx] += Int32(1)
    return
end

function _build_ion_box(::Type{T}; L=12.0) where {T}
    N = 32
    rx = T[]; ry = T[]; rz = T[]; q = T[]
    idx = 0
    for ix in 0:3, iy in 0:3, iz in 0:1
        idx += 1
        push!(rx, T(-4.0 + 2.5 * ix + 0.12 * ((idx % 3) - 1)))
        push!(ry, T(-4.0 + 2.5 * iy + 0.12 * (((idx + 1) % 3) - 1)))
        push!(rz, T(-2.5 + 5.0 * iz + 0.12 * (((idx + 2) % 3) - 1)))
        push!(q, isodd(ix + iy + iz) ? one(T) : -one(T))
    end
    st = build_simulation(; N=N, box=(T(L), T(L), T(L)), cutoff=T(3.5), skin=T(0.5),
                          cap=Int32(64), neigh_interval=1, use_neighborlist=true,
                          spatial_reorder=false, epsilon=T(0.1), sigma=T(1.0),
                          gamma=T(1.0), temperature=T(1.0), nonbonded=:lj,
                          precision=(T === Float32 ? :f32 : :f64), dt=T(0.002))
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    SC.set_charges!(st, q)
    SC.evaluate_forces_into_f!(st, false)
    return st
end

@testset "Coverage Gaps (GPU)" begin
    @testset "1. ElectrostaticsTuning: :mesh and :time objectives (F64 & F32)" begin
        # Validation errors: uncharged 3D, 2D charged, bad objective
        st_uncharged = build_simulation(; N=8, box=(10.0, 10.0, 10.0), cutoff=3.5, skin=0.5,
                                        cap=Int32(32), use_neighborlist=true, spatial_reorder=false,
                                        precision=:f64, dt=0.002)
        f_esp = ESP(coulomb_prefactor=1.0, real_cutoff=3.0, tolerance=1e-2)
        @test_throws ArgumentError tune_electrostatics(st_uncharged, f_esp; target=1e-2)

        st_2d = build_simulation(; N=8, box=(10.0, 10.0), cutoff=3.5, skin=0.5,
                                 cap=Int32(32), use_neighborlist=true, spatial_reorder=false,
                                 precision=:f64, dt=0.002)
        st_2d.charge = CuArray(Float64[isodd(i) ? 1.0 : -1.0 for i in 1:8])
        @test_throws ArgumentError tune_electrostatics(st_2d, f_esp; target=1e-2)

        st64 = _build_ion_box(Float64)
        @test_throws ArgumentError tune_electrostatics(st64, f_esp; target=1e-2, objective=:bogus)
        @test_throws ArgumentError tune_electrostatics(st64, f_esp; target=1e-4, max_mesh=4, objective=:mesh)
        @test_throws ArgumentError tune_electrostatics(st64, f_esp; target=1e-4, max_mesh=4, objective=:time)

        # objective=:mesh for ESP, PME (default spacings), PPPM (explicit spacings)
        r_esp_m = tune_electrostatics(st64, f_esp; target=2e-2, reference_tolerance=1e-5, max_mesh=64, objective=:mesh)
        @test r_esp_m.force isa ESP
        @test r_esp_m.error <= 2e-2 && r_esp_m.time_ms >= 0.0 && r_esp_m.reference_error_bound >= 0.0

        f_pme = PME(coulomb_prefactor=1.0, real_cutoff=3.0, real_space_tolerance=1e-4, order=4, mesh_spacing=1.0)
        r_pme_m = tune_electrostatics(st64, f_pme; target=2e-2, reference_tolerance=1e-5, max_mesh=64, objective=:mesh)
        @test r_pme_m.force isa PME && r_pme_m.error <= 2e-2

        f_pppm = PPPM(coulomb_prefactor=1.0, real_cutoff=3.0, real_space_tolerance=1e-4, order=5, mesh_spacing=1.0)
        r_pppm_m = tune_electrostatics(st64, f_pppm; target=2e-2, reference_tolerance=1e-5, max_mesh=64,
                                       spacings=[1.5, 1.0, 0.75, 0.5, 0.35], objective=:mesh)
        @test r_pppm_m.force isa PPPM && r_pppm_m.error <= 2e-2

        # objective=:time on Float64 (no prior electrostatics): ESP c0 (default orders), ESP c2, PME, PPPM
        r_esp_t = tune_electrostatics(st64, f_esp; target=2e-2, reference_tolerance=1e-5, max_mesh=64, objective=:time)
        @test r_esp_t.force isa ESP && r_esp_t.error <= 2e-2 && !isempty(r_esp_t.candidates)
        @test st64.electrostatics === nothing

        f_esp_c2 = ESP(coulomb_prefactor=1.0, real_cutoff=3.0, tolerance=1e-2, continuity=:c2)
        r_c2_t = tune_electrostatics(st64, f_esp_c2; target=2e-2, reference_tolerance=1e-5, max_mesh=64,
                                     orders=(4,), objective=:time)
        @test r_c2_t.force isa ESP && r_c2_t.force.continuity === :c2 && r_c2_t.error <= 2e-2

        r_pme_t = tune_electrostatics(st64, f_pme; target=2e-2, reference_tolerance=1e-5, max_mesh=64,
                                      orders=(4,), real_space_tolerances=(1e-4,), objective=:time)
        @test r_pme_t.force isa PME && r_pme_t.error <= 2e-2 && !isempty(r_pme_t.candidates)

        r_pppm_t = tune_electrostatics(st64, f_pppm; target=2e-2, reference_tolerance=1e-5, max_mesh=64,
                                       orders=(5,), real_space_tolerances=(1e-4,), objective=:time)
        @test r_pppm_t.force isa PPPM && r_pppm_t.error <= 2e-2

        # Save/restore of existing st.electrostatics + exceptions during objective=:time
        orig_spec = WF.electrostatics_spec(f_esp, Float64)
        SC.attach_electrostatics!(st64, orig_spec; exceptions=[(Int32(1), Int32(2), 0.5)])
        r_rest = tune_electrostatics(st64, f_pme; target=2e-2, reference_tolerance=1e-5, max_mesh=64,
                                     orders=(4,), real_space_tolerances=(1e-4,), objective=:time)
        @test r_rest.error <= 2e-2
        @test st64.electrostatics !== nothing
        @test st64.electrostatics.exceptions == [(Int32(1), Int32(2), 0.5)]

        # Float32 path (uses order-6 PME reference in _tune_for_time)
        st32 = _build_ion_box(Float32)
        r_f32 = tune_electrostatics(st32, f_esp; target=5e-2, max_mesh=64, orders=(3,), objective=:time)
        @test r_f32.force isa ESP && r_f32.error <= 5e-2 && st32.electrostatics === nothing
    end

    @testset "2. DeviceConditionalGraph: helpers, streams, flags & parallel/side/join" begin
        counters = CUDA.zeros(Int32, 6)
        flags = CUDA.zeros(Int32, 2)
        inc(idx) = () -> (@cuda threads=1 blocks=1 _cg_inc_kernel!(counters, Int32(idx)); nothing)
        noop = () -> nothing
        for i in 1:6; inc(i)(); end
        fill!(counters, Int32(0)); CUDA.synchronize()

        # _capture_into! with streams=nothing (normal & high), no-op empty frontier, do-block arg order
        g = CUDA.CuGraph()
        d0 = NL._capture_into!(g, inc(1), CCUDA.CUgraphNode[]; high=false, streams=nothing)
        d_noop = NL._capture_into!(g, noop, d0; high=true, streams=nothing)
        @test d_noop == d0
        d1 = NL._capture_into!(inc(2), g, d_noop; high=true, streams=nothing)

        # _dedup_nodes & _merge_nodes with duplicates, single CUgraphNode, and nothing
        dup = NL._dedup_nodes(vcat(d0, d1, d0, d1))
        @test length(dup) == length(d0) + length(d1)
        merged = NL._merge_nodes(nothing, d0[1], d1, d0[1])
        @test length(merged) == length(dup)

        # _add_child_graph! & _add_conditional_graph! (single dependency wrapper)
        child = NL.capture_graph(inc(3); high=true)
        cn = NL._add_child_graph!(g, child, merged)
        handle = Ref{CCUDA.CUgraphConditionalHandle}()
        CCUDA.cuGraphConditionalHandleCreate(handle, g, g.ctx, UInt32(0), CCUDA.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false NL._device_set_flag_condition_kernel!(handle[], flags, Int32(1))
        CUDA.synchronize()
        dset = NL._capture_into!(g, CCUDA.CUgraphNode[cn]) do
            CUDA.@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(handle[], flags, Int32(1))
        end
        cnode, cbody = NL._add_conditional_graph!(g, handle[], dset[1])
        NL._add_child_graph!(cbody, NL.capture_graph(inc(4)), CCUDA.CUgraphNode[])
        ex = CUDA.instantiate(g)
        copyto!(flags, Int32[0, 0])
        CUDA.launch(ex); CUDA.synchronize()
        @test Array(counters)[1:4] == Int32[1, 1, 1, 0]
        copyto!(flags, Int32[1, 0])
        CUDA.launch(ex); CUDA.synchronize()
        @test Array(counters)[1:4] == Int32[2, 2, 2, 1]

        # flag_conditional_graph with body===nothing, flags===nothing, flags!==nothing,
        # parallel (parallel_after=0 and >0, parallel_high=true), side, join, suffix===nothing
        fill!(counters, Int32(0)); copyto!(flags, Int32[1, 0])
        fg1 = NL.flag_conditional_graph(
            [(inc(1), nothing, 0, nothing),
             (inc(2), nothing, 0, inc(3)),
             (noop, flags, 1, inc(4))],
            nothing;
            parallel=inc(5), parallel_after=1, parallel_high=true, side=inc(6), join=noop)
        ex1 = CUDA.instantiate(fg1)
        CUDA.launch(ex1); CUDA.synchronize()
        @test Array(counters) == Int32[1, 1, 1, 1, 1, 1]

        fill!(counters, Int32(0)); copyto!(flags, Int32[0, 0])
        fg2 = NL.flag_conditional_graph(
            [(inc(1), flags, 1, inc(2))],
            inc(3);
            parallel=inc(4), parallel_after=0, parallel_high=false, side=inc(5), join=inc(6))
        ex2 = CUDA.instantiate(fg2)
        CUDA.launch(ex2); CUDA.synchronize()
        @test Array(counters) == Int32[1, 0, 1, 1, 1, 1]
    end

    @testset "3. ForceEvaluation: direct host provider (2D/3D, virial, freeze_spring) & refusal" begin
        for D in (2, 3)
            box = D == 3 ? (10.0, 10.0, 10.0) : (10.0, 10.0)
            st = build_simulation(; N=4, box=box, cutoff=2.5, skin=0.3, cap=Int32(8),
                                  use_neighborlist=false, spatial_reorder=false,
                                  nonbonded=:none, precision=:f64, dt=0.001)
            copyto!(st.rx, Float64[0.5, -0.4, 0.2, -0.3])
            copyto!(st.ry, Float64[-0.2, 0.3, -0.5, 0.1])
            D == 3 && copyto!(st.rz, Float64[0.1, -0.2, 0.3, -0.4])
            st.freeze_mode = SC.FREEZE_SPRING
            st.freeze_mask = CuArray(UInt8[1, 0, 0, 0])
            st.freeze_rx = CUDA.zeros(Float64, 4)
            st.freeze_ry = CUDA.zeros(Float64, 4)
            st.freeze_rz = D == 3 ? CUDA.zeros(Float64, 4) : nothing
            st.freeze_k = 10.0
            st.freeze_include_energy = true
            SC.attach_external_potential!(st, _VirialHostTrap(2.0))

            # Direct provider with compute_energy=true, provides_virial=true, freeze_spring=true
            SC.evaluate_forces_into_f!(st, true; freeze_spring=true)
            @test st.force_valid && st.energy_valid && st.force_freeze_spring
            @test sum(Array(st.Epot)) > 0.0
            @test sum(Array(st.virial)) < 0.0

            # ensure_energies! early return vs refresh
            @test SC.ensure_energies!(st) === st
            st.energy_valid = false
            @test SC.ensure_energies!(st) === st
            @test st.energy_valid
        end

        # Engine drop & re-dispatch path (L95-102) + refusal when create=false (L103)
        st_eng = build_simulation(; N=8, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                                  use_neighborlist=true, spatial_reorder=false, nonbonded=:lj,
                                  precision=:f64, dt=0.001)
        @test_throws ArgumentError SC.evaluate_current_configuration!(st_eng, false; create=false)
        # Create an engine via stepping, then force drop-and-recreate by requesting incompatible freeze_spring
        SC.step!(st_eng, SC.nve(st_eng), 0.001)
        @test st_eng.engine !== nothing
        SC.evaluate_current_configuration!(st_eng, true; freeze_spring=false, moved=false, create=true)
        @test st_eng.energy_valid
        # Attach direct host provider after engine exists -> drops old engine & evaluates via _provider_evaluate!
        st_drop = build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8),
                                   use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                   precision=:f64, dt=0.001)
        SC.step!(st_drop, SC.nve(st_drop), 0.001)
        @test st_drop.engine !== nothing
        st_drop.external_potential = _VirialHostTrap(1.5)
        SC.invalidate_forces!(st_drop)
        SC.evaluate_current_configuration!(st_drop, true; freeze_spring=false, moved=false, create=true)
        @test st_drop.engine === nothing && st_drop.force_valid && st_drop.energy_valid
    end

    @testset "4. Backends: GPU allocation & runtime helpers" begin
        b = Backends.CUDABackend()
        @test Backends.ensure_available(b) === nothing
        vi = Backends.allocate_vector(b, Int32, 6)
        @test vi isa CuVector{Int32} && length(vi) == 6
        mi = Backends.allocate_matrix(b, Int32, 2, 3)
        @test mi isa CuMatrix{Int32} && size(mi) == (2, 3)
        mf = Backends.allocate_matrix(b, Float32, 2, 3)
        @test mf isa CuMatrix{Float32} && size(mf) == (2, 3)
        zv = Backends.zeros_vector(b, Float32, 4)
        @test Array(zv) == zeros(Float32, 4)
        zm = Backends.zeros_matrix(b, Float64, 2, 2)
        @test Array(zm) == zeros(Float64, 2, 2)
        @test Backends.storage_backend(zv) === b
        @test Backends.sum_elements(b, Backends.fill_vector(b, 2.0f0, 5)) == 10.0f0
        withenv("NEQSIMGPU_CUDA_COMPAT" => "off") do
            @test Backends.initialize_backend_runtime!() === nothing
        end
        withenv("NEQSIMGPU_CUDA_COMPAT" => "auto", "NEQSIMGPU_CUDA_LEGACY_VERSION" => "bad") do
            @test Backends.initialize_backend_runtime!() === nothing
        end
    end

    @testset "5. ConstraintClusterCoupling: guards, filtering, initial checks & virials" begin
        # 2D rejection
        st2 = build_simulation(; N=4, box=(10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8),
                               use_neighborlist=false, spatial_reorder=false, nonbonded=:none, precision=:f64, dt=0.001)
        @test_throws ArgumentError SC.attach_constraint_clusters!(st2, [(1, 2, 1.0)]; project_initial=true)

        # Freeze / collision rejection
        st_frz = build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8),
                                  use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                  precision=:f64, dt=0.001)
        st_frz.freeze_mode = SC.FREEZE_HOLD
        st_frz.freeze_mask = CuArray(UInt8[1, 0, 0, 0])
        @test_throws ArgumentError SC.attach_constraint_clusters!(st_frz, [(1, 2, 1.0)]; project_initial=true)

        # step > 0 rejection
        st_stepped = build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8),
                                      use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                      precision=:f64, dt=0.001)
        SC.step!(st_stepped, SC.nve(st_stepped), 0.001)
        @test_throws ArgumentError SC.attach_constraint_clusters!(st_stepped, [(1, 2, 1.0)]; project_initial=true)

        # Rigid-water overlap rejection
        st_rw = build_simulation(; N=6, box=(12.0, 12.0, 12.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                                 use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                 precision=:f64, dt=0.001)
        oh = 1.0; hh = sqrt(2.0)
        copyto!(st_rw.rx, Float64[0.0, 1.0, 0.0, 4.0, 5.0, 4.0])
        copyto!(st_rw.ry, Float64[0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        copyto!(st_rw.rz, zeros(6))
        SC.attach_rigid_water!(st_rw, [(1, 2, 3)]; oh=oh, hh=hh)
        @test_throws ArgumentError SC.attach_constraint_clusters!(st_rw, [(1, 4, 4.0)]; project_initial=true)

        # Uniform bonding overlap rejection vs non-overlap acceptance
        st_ub = build_simulation(; N=6, box=(12.0, 12.0, 12.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                                 use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                 bonds=[(Int32(1), Int32(2))], bonding=harmonic_bond(k=100.0, r0=1.0),
                                 precision=:f64, dt=0.001)
        copyto!(st_ub.rx, Float64[0.0, 1.0, 3.0, 4.0, 6.0, 7.0])
        copyto!(st_ub.ry, zeros(6)); copyto!(st_ub.rz, zeros(6))
        @test_throws ArgumentError SC.attach_constraint_clusters!(st_ub, [(1, 2, 1.0)]; project_initial=true)
        SC.attach_constraint_clusters!(st_ub, [(3, 4, 1.0)]; project_initial=true)
        @test st_ub.constraint_clusters !== nothing
        @test_throws ArgumentError SC.attach_constraint_clusters!(st_ub, [(5, 6, 1.0)]; project_initial=true)

        # Unattached helpers return 0 / nothing cleanly
        st_clean = build_simulation(; N=8, box=(14.0, 14.0, 14.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                                    use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                    precision=:f64, dt=0.001)
        @test SC._save_cluster_reference!(st_clean) === nothing
        @test SC._cluster_virial_trace(st_clean) == 0.0
        @test SC._cluster_virial_components(st_clean) == ntuple(_ -> 0.0, 6)
        @test SC._cluster_intramolecular_virial_trace(st_clean) == 0.0

        # project_initial=false: violated star, violated general chain, then exact star + general chain + _filter_bonded_terms
        # Star: (1, 2) d=1.0; General 4-atom chain: (3,4), (4,5), (5,6) d=1.0
        copyto!(st_clean.rx, Float64[0.0, 1.5,  3.0, 4.0, 5.0, 6.0,  -3.0, -2.0])
        copyto!(st_clean.ry, Float64[0.0, 0.0,  0.0, 0.0, 0.0, 0.0,   0.0,  0.0])
        copyto!(st_clean.rz, zeros(8))
        @test_throws ArgumentError SC.attach_constraint_clusters!(
            st_clean, [(1, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 1.0)]; project_initial=false)

        copyto!(st_clean.rx, Float64[0.0, 1.0,  3.0, 4.0, 5.5, 6.5,  -3.0, -2.0])
        @test_throws ArgumentError SC.attach_constraint_clusters!(
            st_clean, [(1, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 1.0)]; project_initial=false)

        # Valid exact geometry + typed bonded terms covering: untouched bond fam, partial strip, angle fam kept
        copyto!(st_clean.rx, Float64[0.0, 1.0,  3.0, 4.0, 5.0, 6.0,  -3.0, -2.0])
        copyto!(st_clean.ry, Float64[0.0, 0.0,  0.0, 0.0, 0.0, 0.0,   0.0,  0.0])
        copyto!(st_clean.rz, zeros(8))
        t_keep = BF.build_interaction_table(8, [(Int32(7), Int32(8))], Int32[1])
        f_keep = BF.BondedFamily(BF.HarmonicBondKind(), t_keep, (CuArray([100.0]), CuArray([1.0])), Float64, 3; name=:keep)
        t_part = BF.build_interaction_table(8, [(Int32(1), Int32(2)), (Int32(6), Int32(7))], Int32[1, 1])
        f_part = BF.BondedFamily(BF.HarmonicBondKind(), t_part, (CuArray([100.0]), CuArray([1.0])), Float64, 3; name=:part)
        t_ang = BF.build_interaction_table(8, [(Int32(3), Int32(4), Int32(5))], Int32[1])
        f_ang = BF.BondedFamily(BF.HarmonicAngleKind(), t_ang, (CuArray([50.0]), CuArray([Float64(π)])), Float64, 3; name=:ang)
        terms_mix = BF.BondedTerms((f_keep, f_part, f_ang), 3)
        @test SC._filter_bonded_terms(terms_mix, Set{Tuple{Int32,Int32}}(), 8) === terms_mix
        @test SC._filter_bonded_terms(BF.BondedTerms((f_keep,), 3), Set([(Int32(1), Int32(2))]), 8) isa BF.BondedTerms
        # Full strip of only family -> nothing
        t_all = BF.build_interaction_table(8, [(Int32(1), Int32(2))], Int32[1])
        f_all = BF.BondedFamily(BF.HarmonicBondKind(), t_all, (CuArray([100.0]), CuArray([1.0])), Float64, 3; name=:all)
        @test SC._filter_bonded_terms(BF.BondedTerms((f_all,), 3), Set([(Int32(1), Int32(2))]), 8) === nothing

        SC.attach_bonded_terms!(st_clean, terms_mix)
        SC.attach_constraint_clusters!(
            st_clean, [(1, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 1.0)]; project_initial=false)
        @test st_clean.constraint_clusters !== nothing
        @test length(st_clean.bonded.families) == 3  # keep (1), part (1 remaining), ang (1)
        @test SC._save_cluster_reference!(st_clean) === nothing
        @test isfinite(SC._cluster_virial_trace(st_clean; accumulated=false))
        @test isfinite(SC._cluster_virial_trace(st_clean; accumulated=true))
        vc = SC._cluster_virial_components(st_clean; accumulated=false)
        @test length(vc) == 6 && all(isfinite, vc)
        @test isfinite(SC._cluster_intramolecular_virial_trace(st_clean))
    end

    @testset "6. TableWriter: GPU end-to-end :log & :csv append with collisions, virial, MSD" begin
        mktempdir() do tmp
            cfg = hex_random_2d(8, 1.0, 0.30; T=Float64)
            typeids = Int32[isodd(i) ? 1 : 2 for i in 1:8]
            sys = ParticleSystem(cfg; types=[:A, :B], typeids=typeids, masses=Dict(:A => 1.0, :B => 1.0))
            gA = Group(:A, TypeSelection(:A))
            gAll = Group(:all, AllSelection())
            groups = Groups(gA, gAll)
            th = ThermodynamicObservable(gA; name=:thA)
            vir = VirialObservable(gAll; name=:vir)
            bath = BathExchangeObservable(name=:bath)
            col = CollisionObservable(name=:col)
            msd = MSDObservable(gAll; name=:msd)

            # Empty observables error
            w_empty = TableWriter(joinpath(tmp, "empty.csv"); every=1)
            sim_empty = Simulation(sys; groups=groups, observables=Observable[], writers=[w_empty],
                                   integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0)],
                                                         methods=[Langevin(gAll; gamma=1.0, kT=0.5)]),
                                   precision=Float64)
            @test_throws ArgumentError prepare!(sim_empty)

            # Full :log writer covering pair_counts, pair_rates, virial, bath, thermo, msd + :csv plain append
            logpath = joinpath(tmp, "run.log")
            csvpath = joinpath(tmp, "run.csv")
            w_log = TableWriter(logpath; every=1, style=:auto,
                                observables=[th => [:temperature, :kinetic_energy],
                                             vir => [:virial],
                                             bath => [:heat],
                                             col => [:counts, :pair_counts, :pair_rates],
                                             msd => [:msd]])
            w_csv = TableWriter(csvpath; every=1, format=:plain, mode=:append,
                                observables=[th => [:temperature], col => [:pair_counts]])
            sim = Simulation(sys; groups=groups, observables=Observable[th, vir, bath, col, msd],
                             writers=[w_log, w_csv],
                             integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist)],
                                                   methods=[Langevin(gAll; gamma=1.0, kT=0.5)]),
                             precision=Float64)
            run!(sim, 2)
            log_lines = readlines(logpath)
            @test length(log_lines) >= 2
            @test occursin("Temperature (A)", log_lines[1])
            @test occursin("collision counts", log_lines[1])
            @test occursin("collision rate", log_lines[1])
            csv_lines = readlines(csvpath)
            @test length(csv_lines) >= 2 && occursin("thA.temperature", csv_lines[1])
        end
    end

    @testset "7. SimulationCore: OU buffers, init_vel, mass/dt/NHC/CSVR guards & F32 sync" begin
        # _device_particle_buffer valid vector + length mismatch
        @test Array(SC._device_particle_buffer(Backends.CUDABackend(), Float64, 2, [1.0, 2.0], "gamma")) == [1.0, 2.0]
        @test_throws ArgumentError SC._device_particle_buffer(Backends.CUDABackend(), Float64, 4, [1.0, 2.0], "gamma")

        # _ensure_workspace_buffers! with OU in 2D and 3D + _initialize_ou_state! guards
        st2 = build_simulation(; N=6, box=(10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                               use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                               precision=:f64, dt=0.001, mass=Float64[1, 2, 1, 2, 1, 2])
        st3 = build_simulation(; N=6, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                               use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                               precision=:f64, dt=0.001, mass=Float64[1, 2, 1, 2, 1, 2])
        ou = Definitions.OUSpectrum{Float64}(0.001, CuArray(Int32.(1:6)),
                                             CUDA.fill(0.1, 6, 1), CUDA.fill(0.5, 6, 1),
                                             CUDA.fill(0.99, 6, 1), CUDA.fill(0.1, 6, 1))
        ws = SC.StochasticWorkspace{Float64}(nothing, nothing, nothing)
        SC._ensure_workspace_buffers!(ws, st2; ou=ou)
        @test ws.ou_x !== nothing && ws.ou_y !== nothing && ws.ou_z === nothing
        SC._ensure_workspace_buffers!(ws, st3; ou=ou)
        @test ws.ou_z !== nothing
        SC._ensure_workspace_buffers!(ws, st3; ou=nothing)
        @test ws.ou_x === nothing && ws.ou_z === nothing
        @test_throws ArgumentError SC._initialize_ou_state!(CUDA.zeros(Float64, 2, 1), CUDA.zeros(Float64, 3, 1))
        z0 = CUDA.zeros(Float64, 0, 1)
        @test SC._initialize_ou_state!(z0, CUDA.zeros(Float64, 0, 1)) === z0

        # _init_vel2! & _init_vel3! (per-particle inv_mass_vec and mass==0 scalar)
        tvec = CUDA.fill(1.0, 6)
        invm = CUDA.fill(0.5, 6)
        SC._init_vel2!(st2.vx, st2.vy, tvec, invm)
        SC._init_vel2!(st2.vx, st2.vy, tvec, 0.0)
        @test all(==(0.0), Array(st2.vx))
        SC._init_vel3!(st3.vx, st3.vy, st3.vz, tvec, invm)
        SC._init_vel3!(st3.vx, st3.vy, st3.vz, tvec, 0.0)
        @test all(==(0.0), Array(st3.vz))

        # _refresh_kinetic_buffer! 2D/3D × per-particle / uniform mass
        fill!(st2.vx, 2.0); fill!(st2.vy, 0.0)
        SC._refresh_kinetic_buffer!(st2)
        @test Array(st2.Ekin)[1] ≈ 2.0 && Array(st2.Ekin)[2] ≈ 4.0
        SC._refresh_kinetic_buffer!(st2, 1.0)
        @test all(≈(2.0), Array(st2.Ekin))
        fill!(st3.vx, 2.0); fill!(st3.vy, 0.0); fill!(st3.vz, 0.0)
        SC._refresh_kinetic_buffer!(st3)
        @test Array(st3.Ekin)[1] ≈ 2.0 && Array(st3.Ekin)[2] ≈ 4.0
        SC._refresh_kinetic_buffer!(st3, 1.0)
        @test all(≈(2.0), Array(st3.Ekin))

        # _require_positive_inertial_mass! guards & uniform-mass _refresh_kinetic_buffer!
        st_m0 = build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8),
                                 use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                 precision=:f64, dt=0.001)
        fill!(st_m0.vx, 2.0); fill!(st_m0.vy, 0.0); fill!(st_m0.vz, 0.0)
        SC._refresh_kinetic_buffer!(st_m0)
        @test all(≈(2.0), Array(st_m0.Ekin))
        st_m0.mass = 0.0
        @test_throws ArgumentError SC._require_positive_inertial_mass!(st_m0, "NVE")
        st_m0.mass = 1.0
        st_m0.mass_particle = CuArray(Float64[1.0, 0.0, 1.0, 1.0])
        @test_throws ArgumentError SC._require_positive_inertial_mass!(st_m0, "NVE")

        # validate_integrator_inputs! across VV, BAOAB, BAOA, GSM, Brownian, EM, NHC (all checks), CSVR (all checks)
        @test SC.validate_integrator_inputs!(SC.velocityverlet(st3; gamma=1.0, temperature=1.0, dt=0.001), st3, 0.001) === nothing
        @test SC.validate_integrator_inputs!(SC.baoa(st3; gamma=1.0, temperature=1.0, dt=0.001), st3, 0.001) === nothing
        @test SC.validate_integrator_inputs!(SC.gsm(st3; gamma=1.0, temperature=1.0, dt=0.001), st3, 0.001) === nothing
        @test SC.validate_integrator_inputs!(SC.eulerheun(st3; gamma=1.0, temperature=1.0, dt=0.001), st3, 0.001) === nothing
        @test SC.validate_integrator_inputs!(SC.eulermaruyama(st3; gamma=1.0, temperature=1.0, dt=0.001), st3, 0.001) === nothing
        @test SC.ensure_integrator_workspace!(SC.velocityverlet(st3; gamma=1.0, temperature=1.0, dt=0.001), st3) === nothing
        @test SC.ensure_integrator_workspace!(SC.eulerheun(st3; gamma=1.0, temperature=1.0, dt=0.001), st3) === nothing

        nhc = SC.nosehooverchain(st3; temperature=1.0, tau=0.1, chain_length=2)
        @test SC.validate_integrator_inputs!(nhc, st3, 0.001) === nothing
        nhc.params.substeps = 0; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.substeps = 1
        nhc.params.chain_length = 0; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.chain_length = 2
        nhc.params.propagator = UInt8(99); @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.propagator = SC.NHC_PROPAGATOR_GROMACS
        nhc.params.target_temperature = Float64[]; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.target_temperature = [1.0]
        nhc.params.tau = [0.1, 0.2]; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.tau = [0.1]
        nhc.params.chain_masses = ones(1, 1); @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001)
        nhc.params.chain_masses = ones(2, 2); @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001)
        nhc.params.chain_masses = ones(2, 1)
        nhc.params.target_temperature = [-1.0]; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.target_temperature = [1.0]
        nhc.params.tau = [0.0]; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.tau = [0.1]
        nhc.params.chain_masses[2, 1] = 0.0; @test_throws ArgumentError SC.validate_integrator_inputs!(nhc, st3, 0.001); nhc.params.chain_masses[2, 1] = 1.0

        csvr_s = SC.csvr(st3; temperature=1.0, tau=0.1)
        @test SC.validate_integrator_inputs!(csvr_s, st3, 0.001) === nothing
        csvr_s.params.target_temperature = Float64[]; @test_throws ArgumentError SC.validate_integrator_inputs!(csvr_s, st3, 0.001); csvr_s.params.target_temperature = [1.0]
        csvr_s.params.tau = [0.1, 0.2]; @test_throws ArgumentError SC.validate_integrator_inputs!(csvr_s, st3, 0.001); csvr_s.params.tau = [0.1]
        csvr_s.params.target_temperature = [0.0]; @test_throws ArgumentError SC.validate_integrator_inputs!(csvr_s, st3, 0.001); csvr_s.params.target_temperature = [1.0]
        csvr_s.params.tau = [-0.1]; @test_throws ArgumentError SC.validate_integrator_inputs!(csvr_s, st3, 0.001); csvr_s.params.tau = [0.1]
        SC.ensure_integrator_workspace!(csvr_s, st3)
        @test length(csvr_s.workspace.particle_bath_id) == 6
        # Fresh/mismatched CSVR workspace allocation branches
        cws = csvr_s.workspace
        cws.target_temperature = CUDA.zeros(Float64, 0)
        cws.tau = CUDA.zeros(Float64, 0)
        cws.particle_bath_id = CUDA.zeros(Int32, 0)
        cws.bath_counts = CUDA.zeros(Int32, 0)
        cws.dof_per_bath = CUDA.zeros(Float64, 0)
        cws.kinetic_total_per_bath = CUDA.zeros(Float64, 0)
        cws.cumulative_energy_exchange_per_bath = CUDA.zeros(Float64, 0)
        cws.last_velocity_scale_per_bath = CUDA.zeros(Float64, 0)
        SC.ensure_integrator_workspace!(csvr_s, st3)
        @test length(cws.particle_bath_id) == 6 && length(cws.last_velocity_scale_per_bath) == 1

        # Fresh/mismatched NHC{Float64} workspace allocation branches
        nws64 = nhc.workspace
        nws64.xi = CUDA.zeros(Float64, 0, 0)
        nws64.target_temperature = CUDA.zeros(Float64, 0)
        nws64.particle_bath_id = CUDA.zeros(Int32, 0)
        nws64.bath_counts = CUDA.zeros(Int32, 0)
        nws64.dof_per_bath = CUDA.zeros(Float64, 0)
        nws64.kinetic_total_per_bath = CUDA.zeros(Float64, 0)
        nws64.kinetic_stage_start_per_bath = CUDA.zeros(Float64, 0)
        nws64.cumulative_energy_exchange_per_bath = CUDA.zeros(Float64, 0)
        nws64.thermostat_kinetic_per_bath = CUDA.zeros(Float64, 0)
        nws64.thermostat_potential_per_bath = CUDA.zeros(Float64, 0)
        nws64.last_velocity_scale_per_bath = CUDA.zeros(Float64, 0)
        SC.ensure_integrator_workspace!(nhc, st3)
        @test size(nws64.xi) == (2, 1) && nws64.xi_f64 === nws64.xi

        # NHCSpec{Float32}: fresh alloc + Float32->Float64 sync + every f64 recovery branch + chain_masses signature
        st32 = build_simulation(; N=6, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(16),
                                use_neighborlist=false, spatial_reorder=false, nonbonded=:none,
                                precision=:f32, dt=0.001f0)
        nhc32 = SC.nosehooverchain(st32; temperature=1.0f0, tau=0.1f0, chain_length=2)
        nws = nhc32.workspace
        nws.xi = CUDA.zeros(Float32, 0, 0)
        SC.ensure_integrator_workspace!(nhc32, st32)
        @test size(nws.xi_f64) == (2, 1)
        # External modification of T-precision buffers triggers _sync_nhc_t_to_f64_if_modified!
        copyto!(nws.xi, Float32[0.25f0; -0.5f0;;])
        nws.kinetic_initialized = false
        SC.ensure_integrator_workspace!(nhc32, st32)
        @test Array(nws.xi_f64)[1, 1] ≈ 0.25 && Array(nws.xi_f64)[2, 1] ≈ -0.5
        # Simulate mismatched f64 shadow buffers to cover all elseif T !== Float64 recovery branches
        nws.xi_f64 = CUDA.zeros(Float64, 0, 0)
        nws.target_temperature_f64 = CUDA.zeros(Float64, 0)
        nws.dof_per_bath_f64 = CUDA.zeros(Float64, 0)
        nws.kinetic_total_f64 = CUDA.zeros(Float64, 0)
        nws.kinetic_stage_start_f64 = CUDA.zeros(Float64, 0)
        nws.cumulative_energy_exchange_f64 = CUDA.zeros(Float64, 0)
        nws.thermostat_kinetic_f64 = CUDA.zeros(Float64, 0)
        nws.thermostat_potential_f64 = CUDA.zeros(Float64, 0)
        nws.last_velocity_scale_f64 = CUDA.zeros(Float64, 0)
        nhc32.params.chain_masses[1, 1] += 0.5f0
        SC.ensure_integrator_workspace!(nhc32, st32)
        @test size(nws.xi_f64) == (2, 1) && length(nws.last_velocity_scale_f64) == 1
        @test Array(nws.xi_f64)[1, 1] ≈ 0.25
        # _param_version & _bump_param_version! on NVE & versioned specs
        @test SC._param_version(SC.nve(st32)) == UInt64(0)
        v0 = SC._param_version(nhc32)
        SC._bump_param_version!(nhc32)
        @test SC._param_version(nhc32) == v0 + UInt64(1)
    end
end

end # module
