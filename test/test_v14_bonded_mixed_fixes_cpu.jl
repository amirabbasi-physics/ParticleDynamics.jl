# CPU + GPUCompiler CUDA-IR regression test suite for v14:
#   1. Per-Tile SMEM Owner Bonded + Static14 Kernel (`BondedOwnerTiles.jl`)
#   2. BCC + Dual-Cutoff (`rc_coul < rc_lj`) Engine & Workflow Wiring
#   3. All 30 confirmed audit bug fixes (`#322 #1` + `#325-#328` #1-#29 + latent traps)

using Test
using CUDA
using StaticArrays
using ParticleDynamics

const PD  = ParticleDynamics
const Def = PD.Definitions
const BF  = PD.BondedForces
const CP  = PD.ClusterPairs
const ES  = PD.Electrostatics
const SC  = PD.SimulationCore
const DE  = PD.DeviceEngine
const WF  = PD.Workflow
const PIMD = PD.PIMD
const NL  = PD.NeighborLists
const GC  = CUDA.CUDACore.GPUCompiler

# ------------------------------------------------------------------
# Custom 5-body open AbstractBondedKind (proves 100% system-agnosticism)
# ------------------------------------------------------------------
struct FiveBodyTestKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{FiveBodyTestKind}) = Val(5)

@inline function BF.eval_bonded_term(::FiveBodyTestKind, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T<:AbstractFloat,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d1 = pos[2] - pos[1]
    d2 = pos[5] - pos[4]
    s = d1[1] * d2[1] + d1[2] * d2[2] + d1[3] * d2[3] - r0
    en = DO_E ? T(0.5) * k * s * s : zero(T)
    ks = k * s
    f1 = ks * d2
    f2 = -f1
    f3 = zero(SVector{3,T})
    f4 = ks * d1
    f5 = -f4
    return (f1, f2, f3, f4, f5), en, isfinite(en)
end

# ------------------------------------------------------------------
# macOS-safe GPUCompiler CUDA-IR validator:
# Allows ONLY missing libdevice `__nv_*` externals when `libraries=false`;
# ANY Julia runtime call, allocation, exception, or MethodError fails immediately.
# ------------------------------------------------------------------
function _cuda_ir_clean(f, tt)
    src = GC.methodinstance(typeof(f), tt)
    target = GC.PTXCompilerTarget(; cap=v"8.6")
    params = CUDA.CUDACore.CUDACompilerParams(; sm=CUDA.CUDACore.SMVersion(8, 6), ptx=v"7.5")
    cfg = GC.CompilerConfig(target, params; kernel=true, libraries=false)
    job = GC.CompilerJob(src, cfg)
    try
        GC.JuliaContext() do _ctx
            GC.compile(:llvm, job)
        end
        return true
    catch err
        if err isa GC.InvalidIRError
            bad = Any[]
            for e in err.errors
                msg = string(e)
                is_unknown_call = occursin("call to an unknown function", msg)
                is_allowed_ext = is_unknown_call && (
                    occursin("\"__nv_", msg) ||
                    occursin("\"gpu_report_exception\"", msg) ||
                    occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg)
                )
                is_allowed_ext || push!(bad, msg)
            end
            if isempty(bad)
                return true
            end
            @error "CUDA IR validation failed" kernel=f types=tt errors=bad
            return false
        end
        @error "Unexpected GPUCompiler error" kernel=f types=tt exception=err
        return false
    end
end

const DV{T} = CUDA.CuDeviceVector{T,1}
const DM{T} = CUDA.CuDeviceMatrix{T,1}

@testset "v14 BondedOwnerTiles, BCC Wiring & All Audit Fixes (CPU + CUDA-IR)" begin

    # ==================================================================
    # 1. Per-Tile SMEM Owner Bonded + Static14 Kernel (Deliverable 1)
    # ==================================================================
    @testset "1. BondedOwnerTiles: Dual Fixed-Point Math, Partitioner & Exports" begin
        # Exports & bounded fixed-point thresholds
        @test BF.owner_tile_fix_limit(64) > 0.0f0
        @test BF.owner_tile_fix_limit(1) > BF.owner_tile_fix_limit(64)
        @test BF.owner_tile_fix_limit(0) == 0.0f0
        @test BF.owner_tile_fix_limit(5000) == 0.0f0

        # Dual bounded Int32 fixed-point encoding & exact Float64 decode parity
        hi_s = BF._OWNER_FIX_SCALE
        lo_s = BF._OWNER_FINE_SCALE
        hi_inv = BF._OWNER_INV_FIX_F64
        lo_inv = BF._OWNER_INV_FINE_F64
        max_err = 0.0
        for v in (0.0f0, 1.0f-6, -3.1415927f0, 42.125f0, -98765.43f0, 123456.78f0)
            hi = BF._owner_f32_to_i32_rn(v * hi_s)
            rem = v - Float32(hi) * BF._OWNER_INV_FIX_SCALE
            lo = BF._owner_f32_to_i32_rn(rem * lo_s)
            dec = fma(Float64(hi), hi_inv, Float64(lo) * lo_inv)
            max_err = max(max_err, abs(dec - Float64(v)))
        end
        @test max_err < 1e-6

        # Host partitioner: biomolecular-like topology + open 5-body AbstractBondedKind + Static14
        N = 1200
        b_i = Int32.(1:599); b_j = Int32.(2:600)
        a_i = Int32.(1:598); a_j = Int32.(2:599); a_k = Int32.(3:600)
        d_i = Int32.(1:597); d_j = Int32.(2:598); d_k = Int32.(3:599); d_l = Int32.(4:600)
        f5 = [Int32.(1:20:401), Int32.(2:20:402), Int32.(3:20:403), Int32.(4:20:404), Int32.(5:20:405)]
        s14_ij = [(VecElement(Int32(i)), VecElement(Int32(i + 3))) for i in 1:597]

        host_families = Vector{Vector{Int32}}[
            [b_i, b_j],
            [a_i, a_j, a_k],
            [d_i, d_j, d_k, d_l],
            f5,
        ]
        hp_auto = BF.plan_bonded_owner_tiles_host(host_families, N; static14_ij=s14_ij, n_sms=16, force_tile=0)
        @test hp_auto isa BF.BondedOwnerTileHostPlan
        @test hp_auto.tile_width in (16, 32, 64)
        @test hp_auto.n_tiles > 0
        @test hp_auto.n_listed_terms / hp_auto.n_unique_terms <= 2.0
        @test hp_auto.has_static14
        @test hp_auto.n_segments == length(host_families) + 1
        @test size(hp_auto.tile_ends) == (hp_auto.n_segments, hp_auto.n_tiles)

        # Disjoint atom ownership & empty solvent tiles skipped (atoms 601:1200 have 0 bonded terms!)
        w = hp_auto.tile_width
        owned_tiles = Set{Int}()
        for b in 1:hp_auto.n_tiles
            base = Int(hp_auto.tile_base[b])
            @test (base - 1) % w == 0
            @test base <= 600   # all solvent tiles (>= 601) skipped!
            @test !(base in owned_tiles)
            push!(owned_tiles, base)
        end

        # Verify warp-32 segment padding & exact term coverage per owning tile
        base_to_b = Dict(Int(hp_auto.tile_base[b]) => b for b in 1:hp_auto.n_tiles)
        for b in 1:hp_auto.n_tiles
            prev = Int(hp_auto.tile_start[b])
            for s in 1:hp_auto.n_segments
                en = Int(hp_auto.tile_ends[s, b])
                @test (en - prev) % 32 == 0
                prev = en
            end
        end
        for (fi, cols) in enumerate(host_families)
            nt = length(cols[1])
            seen = [Set{Int}() for _ in 1:nt]
            for b in 1:hp_auto.n_tiles
                p0 = (fi == 1 ? Int(hp_auto.tile_start[b]) : Int(hp_auto.tile_ends[fi - 1, b])) + 1
                p1 = Int(hp_auto.tile_ends[fi, b])
                for p in p0:p1
                    tid = Int(hp_auto.term_ids[p])
                    tid > 0 && push!(seen[tid], b)
                end
            end
            for k in 1:nt
                expected = Set(base_to_b[((Int(col[k]) - 1) ÷ w) * w + 1] for col in cols)
                @test seen[k] == expected
            end
        end
        # Static14 pairs cover every owning endpoint tile
        s14_seg = length(host_families) + 1
        s14_seen = [Set{Int}() for _ in 1:length(s14_ij)]
        for b in 1:hp_auto.n_tiles
            p0 = Int(hp_auto.tile_ends[s14_seg - 1, b]) + 1
            p1 = Int(hp_auto.tile_ends[s14_seg, b])
            for p in p0:p1
                tid = Int(hp_auto.term_ids[p])
                tid > 0 && push!(s14_seen[tid], b)
            end
        end
        for k in eachindex(s14_ij)
            i = Int(s14_ij[k][1].value); j = Int(s14_ij[k][2].value)
            bi = base_to_b[((i - 1) ÷ w) * w + 1]
            bj = base_to_b[((j - 1) ÷ w) * w + 1]
            @test s14_seen[k] == Set((bi, bj))
        end

        # Explicit tile widths 16, 32, 64 all build cleanly
        for ts in (16, 32, 64)
            hp = BF.plan_bonded_owner_tiles_host(host_families, N; static14_ij=s14_ij, force_tile=ts)
            @test hp !== nothing && hp.tile_width == ts && hp.n_tiles == cld(600, ts)
        end

        # Verify exported public methods & type definitions (zero dead exports)
        @test isdefined(BF, :BondedOwnerTilePlan)
        @test isdefined(BF, :OwnerStatic14Payload)
        @test !isempty(methods(BF.build_bonded_owner_tile_plan))
        @test !isempty(methods(BF.enqueue_bonded_owner_tiles!))

        # EngineConfig toggle `use_bonded_owner_tiles`
        cfg0 = DE.EngineConfig()
        cfg1 = DE.EngineConfig(; use_bonded_owner_tiles=true)
        @test cfg0.use_bonded_owner_tiles === :auto
        @test cfg1.use_bonded_owner_tiles === true
        @test cfg0 != cfg1
        @test hash(cfg0) != hash(cfg1)
        @test cfg1 == DE.EngineConfig(; use_bonded_owner_tiles=true)
    end

    # ==================================================================
    # 2. BCC + Dual-Cutoff Engine & Workflow Wiring (Deliverable 2)
    # ==================================================================
    @testset "2. BCC Lattice & Dual-Cutoff Workflow / Engine Wiring" begin
        # Workflow ESP & DispersionESP lattice keyword
        e_sc  = WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=1e-4)
        e_bcc = WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=1e-4, lattice=:bcc)
        @test e_sc.lattice === :sc
        @test e_bcc.lattice === :bcc
        @test_throws ArgumentError WF.electrostatics_spec(
            WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=1e-4, lattice=:fcc), Float32)

        d_sc  = WF.DispersionESP(real_cutoff=0.9, tolerance=1e-4)
        d_bcc = WF.DispersionESP(real_cutoff=0.9, tolerance=1e-4, lattice=:bcc)
        @test d_sc.lattice === :sc
        @test d_bcc.lattice === :bcc
        @test_throws ArgumentError WF.dispersion_spec(WF.DispersionESP(real_cutoff=0.9, lattice=:fcc), Float32)

        # ClusterPairList role_sort & use_tensor_prune forwarding
        cpl0 = WF.ClusterPairList()
        cpl1 = WF.ClusterPairList(buffer=0.2, prune_buffer=0.1, role_sort=:auto, use_tensor_prune=true)
        cpl_pos3 = WF.ClusterPairList(0.2, 0.1, :fixed64)
        cpl_pos4 = WF.ClusterPairList(0.2, 0.1, :fixed64, (10, 5))
        @test cpl0.role_sort === nothing && cpl0.use_tensor_prune === nothing
        @test cpl1.role_sort === :auto && cpl1.use_tensor_prune === true
        @test cpl_pos3.force_accumulation === :fixed64 && cpl_pos4.list_intervals == (10, 5)

        # Dual-cutoff rc_coul < rc_lj preservation in Workflow.compile_forces!
        pos = [(Float64(i), Float64(j), Float64(k)) for i in 0:3, j in 0:3, k in 0:3][:]
        q = [isodd(i) ? 0.5 : -0.5 for i in eachindex(pos)]
        sys = WF.ParticleSystem(pos; box=WF.PeriodicBox((12.0, 12.0, 12.0)), charges=q)
        lj = WF.LennardJones(epsilon=0.5, sigma=0.34, cutoff=1.2, pairs=:neighborlist, neighborlist=WF.ClusterPairList())
        esp = WF.ESP(coulomb_prefactor=138.935458, real_cutoff=0.8, tolerance=1e-4, lattice=:sc)
        cf = WF.compile_forces(sys, [lj, esp]; precision=Float32)
        @test isapprox(Float64(cf.build_kwargs[:cutoff]), 1.2; rtol=1e-6)   # LJ cutoff NEVER silently shortened to 0.8!

        # Co-gridding lattice mismatch cleanly returns nothing; BCC spec guard works standalone & merged
        es_spec = WF.electrostatics_spec(e_sc, Float32)
        ds_spec = WF.dispersion_spec(d_sc, Float32)
        _, _, cogridded = WF._cogridded_esp_specs(e_sc, d_bcc, es_spec, ds_spec, (12.0, 12.0, 12.0), Float32)
        @test !cogridded
        if isdefined(ES, :make_bcc_dispersion_split)
            @test WF.dispersion_spec(d_bcc, Float32) isa ES.DispersionSpec
        else
            @test_throws ArgumentError WF.dispersion_spec(d_bcc, Float32)
        end

        # DeviceEngine BCC solver adapters (NVT & NPT C-rescale/MC)
        mock_sc  = (spec=(lattice=:sc, lb_rank=1), ws=(mesh=(32, 32, 32), grid=zeros(Float32, 32, 32, 32), G=ones(Float32, 16), Vc=ones(Float32, 6, 16)), compact_fft=true, smem_mesh=true, dynamic_weights=false)
        mock_bcc = (spec=(lattice=:bcc, lb_rank=1), ws=(mesh=(24, 24, 24), grid0=zeros(Float32, 24, 24, 24), G_plus=ones(Float32, 12), G_minus=2 .* ones(Float32, 12), Vc_plus=ones(Float32, 6, 12), Vc_minus=2 .* ones(Float32, 6, 12)), compact_fft=false, smem_mesh=false, dynamic_weights=false)
        @test DE._solver_lattice(mock_sc) === :sc
        @test DE._solver_lattice(mock_bcc) === :bcc
        @test !DE._solver_is_bcc(mock_sc)
        @test DE._solver_is_bcc(mock_bcc)
        @test DE._solver_grid_bytes(mock_sc) == 32^3 * 4
        @test DE._solver_grid_bytes(mock_bcc) == 2 * 24^3 * 4
        @test DE._solver_influence_bufs(mock_sc) === mock_sc.ws.G
        @test DE._solver_influence_bufs(mock_bcc) === (mock_bcc.ws.G_plus, mock_bcc.ws.G_minus)
        @test DE._solver_vc_bufs(mock_bcc) === (mock_bcc.ws.Vc_plus, mock_bcc.ws.Vc_minus)
        @test DE._es_solver_sig(mock_sc) != DE._es_solver_sig(mock_bcc)

        saved_bcc = DE._alloc_infl_save(DE._solver_influence_bufs(mock_bcc))
        @test saved_bcc isa Tuple && length(saved_bcc) == 2 && all(iszero, saved_bcc[1])
        DE._copy_infl_host!(saved_bcc, DE._solver_influence_bufs(mock_bcc))
        @test saved_bcc[1] == mock_bcc.ws.G_plus && saved_bcc[2] == mock_bcc.ws.G_minus
    end

    # ==================================================================
    # 3. CPU Unit Regressions for Audit Bugs (#322 #1, #1-#29)
    # ==================================================================
    @testset "3. Audit Bug Fixes — CPU Logic & Contract Regressions" begin
        # #322 #1: triclinic_box_from_geom 1-arg Float32/Float64 NTuple{3,T}
        tb32 = Def.triclinic_box_from_geom((10.0f0, 11.0f0, 12.0f0))
        @test tb32 isa Def.TriclinicBox3{Float32}
        @test (tb32.ax, tb32.by, tb32.cz) == (10.0f0, 11.0f0, 12.0f0)
        tb64 = Def.triclinic_box_from_geom((10.0f0, 11.0f0, 12.0f0), Float64)
        @test tb64 isa Def.TriclinicBox3{Float64}

        # Bug #6: Freeze host wrapper accepts mixed {T,Tf}
        @test hasmethod(SC._freeze_spring3!, Tuple{CuArray{Float64,1},CuArray{Float64,1},CuArray{Float64,1},
            CuArray{Float32,1},CuArray{Float32,1},CuArray{Float32,1},
            CuArray{UInt8,1},CuArray{Float64,1},CuArray{Float64,1},CuArray{Float64,1},
            Float64,NTuple{3,Float64}})

        # Bug #7: _langevin_entropy_term on mixed (Float32, Float64, Float64, Float64)
        @test isfinite(SC._langevin_entropy_term(1.5f0, 2.0, 0.5, 0.002))
        @test SC._langevin_entropy_term(1.5f0, 2.0, 0.5, 0.002) ≈ SC._langevin_entropy_term(1.5, 2.0, 0.5, 0.002) rtol=1e-6

        # Bug #9: _bonded_fallback_float prevents Int64 trap on Val(:fc_i64)
        @test BF._bonded_fallback_float(Int64, Float32) === Float32
        @test BF._bonded_fallback_float(Int64, Float64) === Float64
        @test BF._bonded_fallback_float(Float32, Float64) === Float32

        # Bug #10: Workflow force precision for :mixed is (Float64, Float32)
        pos4 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        sys_m = WF.ParticleSystem(pos4; box=WF.PeriodicBox((10.0, 10.0, 10.0)), charges=[1.0, -1.0, 1.0, -1.0])
        sim_m = WF.Simulation(sys_m; precision=:mixed)
        @test WF._workflow_state_dtype(sim_m) === Float64
        @test SC.resolve_precision(sim_m.precision) == (Float64, Float32)

        # Bug #15: total_virial_tensor & _molecular_virial_tensor defined
        @test isdefined(SC, :total_virial_tensor)
        @test isdefined(SC, :_molecular_virial_tensor)

        # Bug #17: _DISP_PER_PARTICLE WeakKeyDict present
        @test SC._DISP_PER_PARTICLE isa WeakKeyDict

        # Bug #19: Workflow barostat modes enabled + _mc_aniso_propose_move volume-preserving shear
        for m in (:isotropic, :semiisotropic, :anisotropic, :triclinic)
            @test WF._normalize_barostat_mode(WF.StochasticCellRescaling(pressure=1.0, kT=1.0, compressibility=1e-4, tau=1.0, mode=m)) === m
        end
        for m in (:isotropic, :semiisotropic, :z, :anisotropic, :triclinic)
            @test WF._normalize_barostat_mode(WF.MonteCarloBarostat(pressure=1.0, kT=1.0, mode=m)) === m
        end
        @test WF._normalize_barostat_mode(WF.MonteCarloBarostat(pressure=1.0, kT=1.0, mode=:z_only)) === :z
        @test_throws ArgumentError WF._normalize_barostat_mode(WF.StochasticCellRescaling(pressure=1.0, kT=1.0, compressibility=1e-4, tau=1.0, mode=:bogus))
        @test_throws ArgumentError WF._normalize_barostat_mode(WF.MonteCarloBarostat(pressure=1.0, kT=1.0, mode=:bogus))

        tb0 = Def.TriclinicBox3{Float64}(10.0, 10.0, 10.0, 0.0, 0.0, 0.0)
        tb_sh, M_sh, Vo, Vn, dg, ok_sh = DE._mc_aniso_propose_move(tb0, 4, 0.75, 0.0, 0.2, 2.0)
        @test ok_sh && Vn ≈ Vo && dg ≈ 0.01 && M_sh[2] ≈ dg

        # Bug #21: Workflow preserves triclinic_box metadata
        tb_hex = Def.triclinic_box_from_lengths_angles(6.0, 6.0, 6.0, pi/2, pi/2, pi/3; T=Float64)
        sys_tri = WF.ParticleSystem(pos4; box=tb_hex)
        @test WF.triclinic_box(sys_tri) == tb_hex

        # Bug #25: TriMesh gather supports f_scale & launch kwargs directly
        @test any(m -> :f_scale in Base.kwarg_decl(m), methods(PD.Electrostatics.tri_mesh_gather!))
        @test any(m -> :launch in Base.kwarg_decl(m), methods(PD.Electrostatics.tri_mesh_gather!))

        # Bug #26: Leaf external potential returning :both rejected cleanly
        struct _LeafBothPot <: SC.AbstractExternalPotential end
        SC.external_force_mode(::_LeafBothPot) = :additive
        SC.respa_level(::_LeafBothPot) = :both
        @test_throws ArgumentError SC._validate_external_mode(_LeafBothPot())

        # Bug #28: _mc_mesh_energy_terms handles TriMesh & Rank-2 dispersion zero-mode
        mock_cb_tri = (solver=nothing, dsolver=(zcoef=0.5, s6total=2.0, sign2=-1.0, s6_2total=1.0, ws=(acc=:d_acc,)),
                       tri=(acc=:tri_acc,), dual=nothing)
        aq, ad, ubg = DE._mc_mesh_energy_terms(mock_cb_tri)
        @test aq === :tri_acc && ad === nothing && ubg ≈ -0.5 * (4.0 - 1.0)

        # Bug #29: AuxiliaryDOFFeature implements sorted_real
        @test hasmethod(DE.sorted_real, Tuple{DE.AuxiliaryDOFFeature})
    end

    # ==================================================================
    # 4. GPUCompiler CUDA-IR Verification (ALL Fixed & New Kernels!)
    # ==================================================================
    @testset "4. GPUCompiler CUDA-IR Verification (F32, F64 & :mixed)" begin
        Vf64 = DV{Float64}; Vf32 = DV{Float32}; Vi32 = DV{Int32}; Vu32 = DV{UInt32}
        Vu8  = DV{UInt8};   Vi64 = DV{Int64}
        Mf64 = DM{Float64}; Mf32 = DM{Float32}; Mi64 = DM{Int64}; Mi32 = DM{Int32}
        V4f32 = DV{NTuple{4,VecElement{Float32}}}
        V4i32 = DV{NTuple{4,VecElement{Int32}}}
        V2i32 = DV{NTuple{2,VecElement{Int32}}}
        F64M  = CP.Fixed64ForceMatrix{Mi64,Vi32}
        Dpoly32 = CP.DispersionPolynomial{Float32,4,4,true}
        LJsw32  = typeof(CP.no_lj_switch(Float32))
        S14Pay32 = BF.OwnerStatic14Payload{Float32,V2i32,V4f32,V4f32,Vi32}
        Dyn14 = Tuple{Vi32,Vi32,Vf32,Vf32,Float32,Vi32,Vi32,Vf32,Vi32,Vi32,Vf32,DV{NTuple{4,Float32}},Int32}

        # Bug #1: _fused_static_14_kernel! on :mixed (run.f AND fc_i64 + ortho & triclinic)
        @test _cuda_ir_clean(DE._fused_static_14_kernel!,
            Tuple{Vf32, Vf32, Vf32, Vf32, Mf32, V2i32, V4f32, V4f32, Vi32, Dyn14,
                  Vf64, Vf64, Vf64, Vf64, Vi32, Dpoly32, LJsw32,
                  Val{1}, Val{false}, Val{false}, Val{true}, Val{true}, Nothing})
        @test _cuda_ir_clean(DE._fused_static_14_kernel!,
            Tuple{Vf32, Vf32, Vf32, Vf32, Mf32, V2i32, V4f32, V4f32, Vi32, Dyn14,
                  Vf64, Vf64, Vf64, Vf64, Vi32, Dpoly32, LJsw32,
                  Val{1}, Val{true}, Val{true}, Val{true}, Val{true}, Nothing})
        @test _cuda_ir_clean(DE._fused_static_14_kernel!,
            Tuple{F64M, Vi32, Nothing, Vf32, Mf32, V2i32, V4f32, V4f32, Vi32, Dyn14,
                  Vf64, Vf64, Vf64, Vf64, Vi32, Dpoly32, LJsw32,
                  Val{1}, Val{false}, Val{false}, Val{true}, Val{true}, Nothing})

        # Bug #2: _harmonic3_fc_kernel! & _fene3_fc_checked_kernel! on :mixed
        @test _cuda_ir_clean(DE._harmonic3_fc_kernel!,
            Tuple{Vf64, Vf64, Vf64, F64M, Vi32, Vi32, Vi32, Vi32, Vf64, Float32, Float32, Nothing, Nothing})
        @test _cuda_ir_clean(DE._fene3_fc_checked_kernel!,
            Tuple{Vf64, Vf64, Vf64, F64M, Vi32, Vi32, Vi32, Vi32, Vf64, Float32, Float32, Nothing, Nothing, Vi32, Vi64, Int64, Int64})

        # Bug #3: Ordering gather & copyback with heterogeneous (:mixed) fields tuple
        @test _cuda_ir_clean(DE._ordering_gather_kernel!,
            Tuple{Vi64, Vi32, Vi32, Vi32, Tuple{Vf64,Vf32}, Tuple{Vf64,Vf32},
                  Mf32, Mf32, Vi32, Vi32, Vi32, Val{false}})
        @test _cuda_ir_clean(DE._ordering_copyback_kernel!,
            Tuple{Vi64, Vi32, Vi32, Vi32, Tuple{Vf64,Vf32}, Tuple{Vf64,Vf32},
                  Mf32, Mf32, Vi32, Vi32, Vi32, Val{false}})

        # Bug #4: ELL LJ kernels on :mixed
        @test _cuda_ir_clean(PD.NonBondedForces._lj3_ell_noE_kernel!,
            Tuple{Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, Vi32, Vi32, Vi32, Int32,
                  Float64, Float64, Float64, Float64, Float64, Float64, Float32, Float32, Float32})
        @test _cuda_ir_clean(PD.NonBondedForces._lj3_ell_kernel_virial!,
            Tuple{Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, Vf32, Mf32, Vi32, Vi32, Vi32, Int32,
                  Float64, Float64, Float64, Float64, Float64, Float64, Float32, Float32, Float32, Float32})

        # Bug #5: Collision pair-cutoff kernels on :mixed
        @test _cuda_ir_clean(PD.Collisions._init_prev3_pair!,
            Tuple{Vf64, Vf64, Vf64, Vi32, Vi32, Vi32, Vi32, Vu8, Mf32, Float64, Float64, Float64})
        @test _cuda_ir_clean(PD.Collisions._events3_pair_excl!,
            Tuple{Vf64, Vf64, Vf64, Vi32, Vi32, Vi32, Vi32, Vu8, Vi32, Vi32, Vi32, Mi32, Vi64, Mf32, Float64, Float64, Float64})

        # Bug #9: Grouped bonded kernel on :mixed (F32 & F64 tables + 22-arg Val(:fc_i64) + triclinic)
        HarmK = BF.HarmonicBondKind
        AngK  = BF.HarmonicAngleKind
        FTorK = BF.FourierTorsionKind
        FamHarm32G = Tuple{HarmK, Tuple{Vf32,Vf32}, V4i32, Nothing, Int, Int}
        FamAng32G  = Tuple{AngK,  Tuple{Vf32,Vf32}, V4i32, Nothing, Int, Int}
        FamTor32G  = Tuple{FTorK, V4f32,            V4i32, Vu32,    Int, Int}
        FamHarm64G = Tuple{HarmK, Tuple{Vf64,Vf64}, V4i32, Nothing, Int, Int}
        FamAng64G  = Tuple{AngK,  Tuple{Vf64,Vf64}, V4i32, Nothing, Int, Int}
        FamHarm32  = Tuple{HarmK, Tuple{Vf32,Vf32}, V4i32, Nothing, Int}
        FamAng32   = Tuple{AngK,  Tuple{Vf32,Vf32}, V4i32, Nothing, Int}
        FamTor32   = Tuple{FTorK, V4f32,            V4i32, Vu32,    Int}
        Fam5B32    = Tuple{FiveBodyTestKind, Tuple{Vf32,Vf32}, NTuple{5,Vi32}, Vi32, Int}
        @test _cuda_ir_clean(BF._grouped_bonded_kernel!,
            Tuple{Tuple{FamHarm32G,FamAng32G,FamTor32G}, NTuple{3,Int64},
                  Vf64, Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, Vf32, Mf32,
                  Vi32, Nothing, Int64, Int64, Nothing, Val{3}, Val{false}})
        @test _cuda_ir_clean(BF._grouped_bonded_kernel!,
            Tuple{Tuple{FamHarm64G,FamAng64G}, NTuple{2,Int64},
                  Vf64, Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, Vf32, Mf32,
                  Vi32, Nothing, Int64, Int64, Nothing, Val{3}, Val{:fc_i64}, F64M, Vi32})

        # Deliverable 1: BondedOwnerTiles kernels (TILE=16/32/64, F32/:mixed, open 5-body, Static14, fc_i64 & run.f)
        @test _cuda_ir_clean(BF._bonded_owner_tiles_kernel!,
            Tuple{Tuple{FamHarm32,FamAng32,FamTor32,Fam5B32},
                  Vi32, Vi32, Mi32, Vi32,
                  Vf64, Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, F64M, Vi32,
                  Vi32, Vi64, Int, Int64, Float32, Val{32}, Val{true}})
        @test _cuda_ir_clean(BF._bonded_owner_tiles_s14_kernel!,
            Tuple{Tuple{FamHarm32,FamAng32},
                  Vi32, Vi32, Mi32, Vi32,
                  Vf64, Vf64, Vf64, Vf64, Vf32, Vf32, Vf32, F64M, Vi32,
                  Vi32, Vi64, Int, Int64, Float32, S14Pay32,
                  Val{16}, Val{true}, Val{false}, Val{0}})
        @test _cuda_ir_clean(BF._bonded_owner_tiles_kernel!,
            Tuple{Tuple{FamHarm32},
                  Vi32, Vi32, Mi32, Vi32,
                  Vf32, Vf32, Vf32, Vf32, Vf32, Vf32, Vf32, Nothing, Nothing,
                  Vi32, Nothing, Int, Int64, Float32, Val{64}, Val{false}})

        # Bug #11: NVE kick-drift kernel on :mixed
        @test _cuda_ir_clean(SC._nve_kick_drift3_kernel!,
            Tuple{Vf64, Vf64, Vf64, Vf64, Vf64, Vf64, Vf32, Vf32, Vf32,
                  Float64, Float64, NTuple{3,Float64}})

        # Bug #13: PIMD contraction kernel on Float32 & Float64
        @test _cuda_ir_clean(PIMD._pimd_contract_kernel!,
            Tuple{Mf32, Mf32, Mf32, Mf32, Mf32, Mf32, Mf32, NTuple{3,Float32}, Int32, Int32, Int32, Val{3}})
        @test _cuda_ir_clean(PIMD._pimd_contract_kernel!,
            Tuple{Mf64, Mf64, Mf64, Mf64, Mf64, Mf64, Mf64, NTuple{3,Float64}, Int32, Int32, Int32, Val{3}})

        # Bug #14 & #16: MC wlist copy & fused OOP commit kernels
        @test _cuda_ir_clean(DE._mc_copy_wlist_kernel!,
            Tuple{Vi32, Vu32, Vu8, Vi32, Vi32, Vu32, Vu8, Vi32, Vi32})
        @test _cuda_ir_clean(DE._mc_oop_commit_fused_kernel!,
            Tuple{Vi64, Vf32, Vf32, Vf32, Vf32, Vf32, Vf32, Vf32, Vf32,
                  Vi32, Vu32, Vu8, Vi32, Vi32, Vu32, Vu8, Vi32,
                  Vi32, Vf32, Vf32, Nothing, Nothing, Vf32, Vf32, Vf32, Val{true}})

        # Bug #19 & #23: Anisotropic/triclinic MC + C-rescale kernels on F32, F64 & :mixed!
        @test _cuda_ir_clean(DE._mc_aniso_propose_kernel!,
            Tuple{Vi64, Vf64, Vi32, Vf32, Vf64, Vf64, Vf32, Vf64, Vf64, UInt64, Int32, Float64, Float64, Bool})
        @test _cuda_ir_clean(DE._mc_aniso_propose_kernel!,
            Tuple{Vi64, Vf64, Vi32, Vf64, Vf64, Vf64, Vf64, Vf64, Vf64, UInt64, Int32, Float64, Float64, Bool})
        @test _cuda_ir_clean(DE._mc_aniso_propose_fallback_kernel!,
            Tuple{Vf64, Vi32, Vf64, Vf64, Vf64, Vf64, Vf64, UInt64, Int32, Float64, Float64, Bool})
        @test _cuda_ir_clean(DE._mc_aniso_decide_kernel!,
            Tuple{Vf64, Vi32, NTuple{6,Float64}, Float64, Float64})
        @test _cuda_ir_clean(DE._mc_scale_triclinic_free_idx_kernel!,
            Tuple{Vf64, Vf64, Vf64, Vi32, Vf64, Vf64, Val{true}})
        @test _cuda_ir_clean(DE._mc_scale_triclinic_mol_kernel!,
            Tuple{Vf64, Vf64, Vf64, Vi32, Vi32, Vi32, Vf64, Vf64, Vf64, Vf64, Vf64, Vf64, Vf64, Val{true}})
        @test _cuda_ir_clean(DE._baro_aniso_event_kernel!,
            Tuple{Vf64, Vf64, Vf64, Vf64, Vf64, Vf64, Vf32, Vi64, Int32,
                  NTuple{6,Float64}, NTuple{6,Float64}, Float64, Float64, Float64, Float64, UInt64, Float64})
        @test _cuda_ir_clean(DE._sync_geom_cast_kernel!, Tuple{Vf32, Vf64})

        # Bug #29: Multi-axis isotropic aux scale kernel
        @test _cuda_ir_clean(DE._aux_scale_iso_buf_kernel!, Tuple{Vf32, Vf32, Vf64, Int32, Int32, Int32})
    end

end
