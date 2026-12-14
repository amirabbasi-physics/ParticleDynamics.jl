using Test
using Random
using LinearAlgebra
using StaticArrays
using CUDA
using ParticleDynamics

const SC   = ParticleDynamics.SimulationCore
const ES   = ParticleDynamics.Electrostatics
const CP   = ParticleDynamics.ClusterPairs
const BF   = ParticleDynamics.BondedForces
const DE   = ParticleDynamics.DeviceEngine
const NL   = ParticleDynamics.NeighborLists
const Def  = ParticleDynamics.Definitions
const WF   = ParticleDynamics.Workflow
const PIMD = ParticleDynamics.PIMD

CUDA.allowscalar(false)

function _v14_lat3(::Type{T}, N::Int, L::Float64; seed::Int=404) where {T}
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

function _v14_build_state(rx, ry, rz, box::NTuple{3,<:Real};
                          precision::Symbol=:f32, vx=nothing, vy=nothing, vz=nothing,
                          mass=1.0, typeids=nothing, sigma_pair=nothing, epsilon_pair=nothing,
                          rcut_pair=nothing, cutoff::Real=0.90, charges=nothing,
                          vdw_modifier::Symbol=:none, vdw_switch_distance=nothing,
                          nonbonded::Symbol=:lj, skin::Real=0.20)
    Tr, Tf = precision === :mixed ? (Float64, Float32) : (precision === :f64 ? (Float64, Float64) : (Float32, Float32))
    N = length(rx)
    eps0 = epsilon_pair === nothing ? Tf(1.0) : Tf(max(maximum(epsilon_pair), 1e-6))
    sig0 = sigma_pair === nothing ? Tf(0.32) : Tf(max(maximum(sigma_pair), 0.1))
    rc0  = rcut_pair === nothing ? Tf(cutoff) : Tf(max(maximum(rcut_pair), 1e-3))
    q_arg = charges === nothing ? nothing : Tf.(charges)
    m_arg = mass isa Real ? Tr(mass) : Tr.(mass)
    st = SC.build_simulation(;
        N=N, box=Float64.(box), nonbonded=nonbonded, cutoff=rc0, skin=Tf(skin), cap=Int32(256),
        epsilon=eps0, sigma=sig0, mass=m_arg, dt=Tr(0.001), precision=precision,
        charges=q_arg, spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=:fixed64, vdw_modifier=vdw_modifier,
        vdw_switch_distance=(vdw_switch_distance === nothing ? nothing : Float64(vdw_switch_distance)),
    )
    copyto!(st.rx, Tr.(rx)); copyto!(st.ry, Tr.(ry)); copyto!(st.rz, Tr.(rz))
    copyto!(st.vx, vx === nothing ? zeros(Tr, N) : Tr.(vx))
    copyto!(st.vy, vy === nothing ? zeros(Tr, N) : Tr.(vy))
    copyto!(st.vz, vz === nothing ? zeros(Tr, N) : Tr.(vz))
    if typeids !== nothing
        copyto!(st.typeid, Int32.(typeids))
    end
    if sigma_pair !== nothing
        st.sigma_pair = CuArray(Tf.(sigma_pair))
        st.epsilon_pair = CuArray(Tf.(epsilon_pair))
        st.rcut_pair = CuArray(Tf.(rcut_pair))
    end
    return st
end

struct _V14FiveBodyKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_V14FiveBodyKind}) = Val(5)
@inline function BF.eval_bonded_term(::_V14FiveBodyKind, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d = pos[5] - pos[1]; r = norm(d)
    r > zero(T) || return (zero(d), zero(d), zero(d), zero(d), zero(d)), zero(T), true
    dr = r - r0; f5 = (-T(2) * k * dr / r) * d; z = zero(d)
    return (-f5, z, z, z, f5), (DO_E ? k * dr * dr : zero(T)), true
end

struct _V14HarmonicExt <: SC.AbstractExternalPotential
    k::Float64; cx::Float64; cy::Float64; cz::Float64
end
SC.external_force_mode(::_V14HarmonicExt) = :additive
SC.provides_virial(::_V14HarmonicExt) = false
SC.is_device_capturable(::_V14HarmonicExt) = true
SC.needs_neighbor_list(::_V14HarmonicExt) = false
function _v14_harm_ext_kernel!(fx, fy, fz, rx, ry, rz, k::Float64, cx::Float64, cy::Float64, cz::Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    T = eltype(fx)
    @inbounds begin
        fx[i] += T(-k * (Float64(rx[i]) - cx))
        fy[i] += T(-k * (Float64(ry[i]) - cy))
        fz[i] += T(-k * (Float64(rz[i]) - cz))
    end
    return nothing
end
function SC.enqueue_external_forces!(p::_V14HarmonicExt, run, energy::Bool, virial::Bool; kwargs...)
    rx, ry, rz = run.r; fx, fy, fz = run.f
    N = length(rx); N == 0 && return nothing
    @cuda threads=256 blocks=cld(N, 256) _v14_harm_ext_kernel!(fx, fy, fz, rx, ry, rz, p.k, p.cx, p.cy, p.cz)
    return nothing
end
function SC.external_forces!(p::_V14HarmonicExt, st::SC.SimulationState; compute_energy::Bool=false)
    N = length(st.rx); N == 0 && return nothing
    @cuda threads=256 blocks=cld(N, 256) _v14_harm_ext_kernel!(st.fx, st.fy, st.fz, st.rx, st.ry, st.rz, p.k, p.cx, p.cy, p.cz)
    return nothing
end

@testset "ParticleDynamics v1.4 GPU Parity, 0 B Spill & Audit Regressions" begin

    # ==========================================================================
    # 1. Fast SWM == 2 (:potential_switch) & SWM == 1 (:force_switch) on sljp2
    # ==========================================================================
    @testset "1. Fast SWM=2/1 on sljp2: F32 vs F64 Force/Energy Parity" begin
        N = 512; L = 3.2; rc = 0.90; rsw = 0.75
        rx64, ry64, rz64 = _v14_lat3(Float64, N, L; seed=11)
        tids = Int32[mod1(i, 4) for i in 1:N]
        q64 = [i % 2 == 0 ? 0.4 : -0.4 for i in 1:N]
        sig = Float64[0.32 0.30 0.34 0.0;
                      0.30 0.28 0.31 0.0;
                      0.34 0.31 0.36 0.0;
                      0.0  0.0  0.0  0.0]
        eps = Float64[0.65 0.50 0.70 0.0;
                      0.50 0.40 0.55 0.0;
                      0.70 0.55 0.80 0.0;
                      0.0  0.0  0.0  0.0]
        rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:4, b in 1:4]
        for sw in (:potential_switch, :force_switch)
            st64 = _v14_build_state(rx64, ry64, rz64, (L, L, L);
                precision=:f64, typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm,
                charges=q64, vdw_modifier=sw, vdw_switch_distance=rsw)
            SC.set_nonbonded_backend!(st64, :cluster; skin=0.20, prune_buffer=0.09)
            SC.attach_electrostatics!(st64, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.9354576, real_cutoff=rc, tolerance=1e-4, continuity=:c2), Float64))
            SC.evaluate_configuration!(st64, SC.EvaluationRequest(energy=true))

            st32 = _v14_build_state(Float32.(rx64), Float32.(ry64), Float32.(rz64), (L, L, L);
                precision=:f32, typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm,
                charges=q64, vdw_modifier=sw, vdw_switch_distance=rsw)
            SC.set_nonbonded_backend!(st32, :cluster; skin=0.20, prune_buffer=0.09)
            SC.attach_electrostatics!(st32, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.9354576, real_cutoff=rc, tolerance=1e-4, continuity=:c2), Float32))
            SC.evaluate_configuration!(st32, SC.EvaluationRequest(energy=true))
            f64 = vcat(Array(st64.fx)', Array(st64.fy)', Array(st64.fz)')
            f32_e = vcat(Float64.(Array(st32.fx))', Float64.(Array(st32.fy))', Float64.(Array(st32.fz))')
            @test norm(f32_e - f64) / norm(f64) < 5e-4
            @test isapprox(SC.total_potential_energy(st32), SC.total_potential_energy(st64); rtol=5e-4)

            SC.step_many!(st32, SC.nve(st32), 1.0f-8, 2; compute_energy=false)
            CUDA.synchronize()
            f32_noE = vcat(Float64.(Array(st32.fx))', Float64.(Array(st32.fy))', Float64.(Array(st32.fz))')
            @test norm(f32_noE - f32_e) / norm(f32_e) < 5e-5
        end
    end

    # ==========================================================================
    # 2. BCC Two-Coset Mesh (Coulomb + LJPME Dispersion + Custom FFT + cp.async + NPT)
    # ==========================================================================
    @testset "2. BCC Mesh: Custom FFT Parity, Dual LJPME, cp.async, Mixed, GPU NPT" begin
        for Nmesh in (16, 24, 32, 40, 48)
            box = (4.0, 4.0, 4.0); mesh = (Nmesh, Nmesh, Nmesh)
            win = ES.BccSI4Window{Float32}()
            sp = ES.make_bcc_coulomb_split(box, 0.85, mesh; window=win, squared_near=true)
            Gp, Gm, Vp, Vm, _ = ES.bcc_coulomb_influence(sp, box, 138.9354576; virial=true)
            ws_fast = ES.BccMeshWorkspace(Float32, mesh; custom_fft=true)
            ws_ref  = ES.BccMeshWorkspace(Float32, mesh; custom_fft=false)
            ES.upload_bcc_influence!(ws_fast, Gp, Gm, Vp, Vm)
            ES.upload_bcc_influence!(ws_ref,  Gp, Gm, Vp, Vm)
            g0 = randn(MersenneTwister(100 + Nmesh), Float32, Nmesh, Nmesh, Nmesh, 2)
            copyto!(ws_fast.grid, g0); copyto!(ws_ref.grid, g0)
            ES.bcc_fft_convolve!(ws_fast, false; virial=false)
            ES.bcc_fft_convolve!(ws_ref,  false; virial=false)
            CUDA.synchronize()
            gf = Array(ws_fast.grid); gr = Array(ws_ref.grid)
            @test norm(gf - gr) / max(norm(gr), 1.0f-12) < 5e-5
        end

        N = 512; L = 3.2
        rx64, ry64, rz64 = _v14_lat3(Float64, N, L; seed=21)
        q64 = [i % 2 == 0 ? 0.5 : -0.5 for i in 1:N]
        tids = Int32[mod1(i, 2) for i in 1:N]
        sig = Float64[0.32 0.0; 0.0 0.0]; eps = Float64[0.65 0.0; 0.0 0.0]; rcm = Float64[0.90 0.0; 0.0 0.0]

        st_ref = _v14_build_state(rx64, ry64, rz64, (L, L, L);
            precision=:f64, typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q64)
        SC.set_nonbonded_backend!(st_ref, :cluster; skin=0.20, prune_buffer=0.09)
        SC.attach_electrostatics!(st_ref, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.9354576, real_cutoff=0.90, tolerance=1e-6, continuity=:c2), Float64))
        SC.evaluate_configuration!(st_ref, SC.EvaluationRequest(energy=true))
        F_ref = vcat(Array(st_ref.fx)', Array(st_ref.fy)', Array(st_ref.fz)')
        E_ref = SC.total_potential_energy(st_ref)

        for prec in (:f32, :mixed)
            Tr, Tf = prec === :mixed ? (Float64, Float32) : (Float32, Float32)
            st_b = _v14_build_state(rx64, ry64, rz64, (L, L, L);
                precision=prec, typeids=tids, sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q64)
            SC.set_nonbonded_backend!(st_b, :cluster; skin=0.20, prune_buffer=0.09, role_sort=true)
            win = ES.BccSI4Window{Tf}()
            sp = ES.make_bcc_coulomb_split((L, L, L), 0.65, (24, 24, 24); window=win, squared_near=true)
            espec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.9354576, real_cutoff=0.65,
                split=sp, window=win, mesh=(24, 24, 24), influence=:bcc, alias_order=1, lattice=:bcc)
            SC.attach_electrostatics!(st_b, espec)
            SC.evaluate_configuration!(st_b, SC.EvaluationRequest(energy=true))
            F_b = vcat(Float64.(Array(st_b.fx))', Float64.(Array(st_b.fy))', Float64.(Array(st_b.fz))')
            @test norm(F_b - F_ref) / norm(F_ref) < 2e-3
            @test isapprox(SC.total_potential_energy(st_b), E_ref; rtol=2e-3)
            SC.step_many!(st_b, SC.nve(st_b), Tr(1e-8), 2; compute_energy=false)
            CUDA.synchronize()
            F_b_noE = vcat(Float64.(Array(st_b.fx))', Float64.(Array(st_b.fy))', Float64.(Array(st_b.fz))')
            @test norm(F_b_noE - F_b) / norm(F_b) < 2e-4
        end

        for baro_kind in (:mc, :cr)
            st_npt = _v14_build_state(rx64, ry64, rz64, (L, L, L);
                precision=:f32, mass=18.0, typeids=tids,
                vx=0.1 .* randn(MersenneTwister(33), N), vy=0.1 .* randn(MersenneTwister(34), N), vz=0.1 .* randn(MersenneTwister(35), N),
                sigma_pair=sig, epsilon_pair=eps, rcut_pair=Float64[0.70 0.0; 0.0 0.0], charges=q64)
            SC.set_nonbonded_backend!(st_npt, :cluster; skin=0.20, prune_buffer=0.09)
            win = ES.BccSI4Window{Float32}()
            spq = ES.make_bcc_coulomb_split((L, L, L), 0.70, (24, 24, 24); window=win, squared_near=true)
            SC.attach_electrostatics!(st_npt, ES.ElectrostaticsSpec(; coulomb_prefactor=138.9354576, real_cutoff=0.70,
                split=spq, window=win, mesh=(24, 24, 24), influence=:bcc, alias_order=1, lattice=:bcc))
            base_d = ES.FewestPSWFC2DispersionSplit(0.70, ES.fewest_pswf_c2_dispersion_shape(5e-4))
            spd = ES.make_bcc_dispersion_split((L, L, L), 0.70, (24, 24, 24); base_split=base_d, window=win, alias_order=1)
            SC.attach_dispersion!(st_npt, ES.DispersionSpec(; real_cutoff=0.70, split=spd, window=win, mesh=(24, 24, 24),
                influence=:bcc, alias_order=1, lattice=:bcc))
            if baro_kind === :mc
                SC.attach_pressure_control!(st_npt, SC.MonteCarloBarostatSpec(st_npt; pressure=0.06, temperature=2.5,
                    frequency=5, mode=:isotropic, scale=:atoms, max_dV_frac=0.02, seed=0x1234))
            else
                SC.attach_pressure_control!(st_npt, SC.StochasticCellRescalingState(st_npt; pressure=0.06, kT=2.5, compressibility=5e-4, tau=0.5, mode=:isotropic, seed=0x5678); interval=5)
            end
            SC.step_many!(st_npt, SC.baoab(st_npt; friction_rate=1.0f0, temperature=2.5f0, dt=0.001f0), 0.001f0, 30; compute_energy=false)
            CUDA.synchronize()
            @test all(isfinite, Array(st_npt.rx)) && all(isfinite, Array(st_npt.fx))
            box_now = Float64.(st_npt.box3)
            ES.device_influence!(st_npt.electrostatics, Float32.(box_now); virial_mode=:full)
            CUDA.synchronize()
            gp_dev = Array(st_npt.electrostatics.ws.G_plus)
            Gp_h, _, _, _, _ = ES.bcc_coulomb_influence(st_npt.electrostatics.spec.split, box_now, Float64(st_npt.electrostatics.C); virial=true)
            @test norm(gp_dev .- Float32.(vec(Gp_h))) / norm(Float32.(vec(Gp_h))) < 5e-4
        end
    end

    # ==========================================================================
    # 3. Tensor-Core FP16 m16n8k8 Prune: 0 Missed Pairs vs Scalar Oracle
    # ==========================================================================
    @testset "3. Tensor-Core m16n8k8 Prune: 0 Missed Pairs & Force Parity" begin
        N = 768; L = 3.5
        rx, ry, rz = _v14_lat3(Float32, N, L; seed=55)
        tids = Int32[mod1(i, 2) for i in 1:N]
        q = Float32[i % 2 == 0 ? 0.4f0 : -0.4f0 for i in 1:N]
        sig = Float64[0.32 0.0; 0.0 0.0]; eps = Float64[0.65 0.0; 0.0 0.0]

        for (lbl, r_c, r_l, rs) in (("uniform", 0.90, 0.90, false), ("dualrc_roles", 0.60, 0.90, true))
            rcm = Float64[r_l 0.0; 0.0 0.0]
            win = ES.BccSI4Window{Float32}()
            sp = ES.make_bcc_coulomb_split((L, L, L), r_c, (24, 24, 24); window=win, squared_near=true)
            espec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.9354576, real_cutoff=r_c,
                split=sp, window=win, mesh=(24, 24, 24), influence=:bcc, alias_order=1, lattice=:bcc)

            st_sc = _v14_build_state(rx, ry, rz, (L, L, L); precision=:f32, typeids=tids,
                sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q)
            SC.set_nonbonded_backend!(st_sc, :cluster; skin=0.20, prune_buffer=0.09, role_sort=rs, use_tensor_prune=false)
            SC.attach_electrostatics!(st_sc, espec)
            SC.step_many!(st_sc, SC.nve(st_sc), 1.0f-8, 2; compute_energy=false)
            CUDA.synchronize()

            st_tc = _v14_build_state(rx, ry, rz, (L, L, L); precision=:f32, typeids=tids,
                sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q)
            SC.set_nonbonded_backend!(st_tc, :cluster; skin=0.20, prune_buffer=0.09, role_sort=rs, use_tensor_prune=true)
            SC.attach_electrostatics!(st_tc, espec)
            SC.step_many!(st_tc, SC.nve(st_tc), 1.0f-8, 2; compute_energy=false)
            CUDA.synchronize()

            F_sc = vcat(Float64.(Array(st_sc.fx))', Float64.(Array(st_sc.fy))', Float64.(Array(st_sc.fz))')
            F_tc = vcat(Float64.(Array(st_tc.fx))', Float64.(Array(st_tc.fy))', Float64.(Array(st_tc.fz))')
            @test norm(F_tc - F_sc) / norm(F_sc) < 2e-5

            eng_tc = st_tc.engine.run.cluster.eng; L_tc = eng_tc.list
            m8_tc = reinterpret(UInt16, copy(Array(L_tc.m8o)))
            eng_tc.use_tensor_prune = false
            CP._enqueue_f32_prune_dispatch!(eng_tc, L_tc.geom, Float32(eng_tc.rmax + eng_tc.prune_buffer),
                prevpow(2, Int(CP._split_factor_prune(L_tc.NSmax))), L_tc.slow_cap > 0)
            CUDA.synchronize()
            m8_sc = reinterpret(UInt16, Array(L_tc.m8o))
            if !rs
                missed = sum(count_ones(m8_sc[k] & ~m8_tc[k]) for k in eachindex(m8_sc))
                @test missed == 0
            else
                # Per-atom slot_role tensor prune can be strictly tighter than cluster-level scalar AABB on mixed clusters;
                # verify ZERO true interacting pairs (r < role_pair_prune_r(dr, ri, rj)) are ever missed.
                posq_h = Array(L_tc.posq); sr_h = Array(L_tc.slot_role); cjf_h = Array(L_tc.cjf)
                sc_off_h = Array(L_tc.sc_off); sc_len_h = Array(L_tc.sc_len); dr_h = eng_tc.dual_roles
                ns_h = Int(Array(L_tc.counts)[CP.CL_NS]); real_missed = 0
                for S in 0:(ns_h - 1)
                    e0 = Int(sc_off_h[S + 1]); ne = Int(sc_len_h[S + 1])
                    for e in (e0 + 1):(e0 + ne)
                        diff = m8_sc[e] & ~m8_tc[e]; diff == 0 && continue
                        ent = cjf_h[e]; cj = Int(ent >> 6); sh = Int((ent >> 1) & 0x1f)
                        iz = sh >= 18 ? 1 : (sh >= 9 ? 0 : -1); r0 = sh - (iz + 1) * 9
                        iy = r0 >= 6 ? 1 : (r0 >= 3 ? 0 : -1); ix = r0 - (iy + 1) * 3 - 1
                        sx = Float32(ix * L); sy = Float32(iy * L); sz = Float32(iz * L)
                        for h in 0:1, c in 0:7
                            ((diff >> (8 * h + c)) & 1) == 0 && continue
                            for ti in 0:7, tj in 0:3
                                ii = S * 64 + c * 8 + ti + 1; jj = cj * 8 + h * 4 + tj + 1
                                pi = posq_h[ii]; pj = posq_h[jj]
                                (isnan(pi[1]) || isnan(pj[1])) && continue
                                dx = pi[1] - (pj[1] + sx); dy = pi[2] - (pj[2] + sy); dz = pi[3] - (pj[3] + sz)
                                if sh >= 27
                                    dx -= round(dx / Float32(L)) * Float32(L)
                                    dy -= round(dy / Float32(L)) * Float32(L)
                                    dz -= round(dz / Float32(L)) * Float32(L)
                                end
                                r = sqrt(dx * dx + dy * dy + dz * dz)
                                rp_p = Float64(CP.role_pair_prune_r(dr_h, Int32(sr_h[ii]), Int32(sr_h[jj])))
                                r < rp_p && (real_missed += 1)
                            end
                        end
                    end
                end
                @test real_missed == 0
            end
        end
    end

    # ==========================================================================
    # 4. Per-Tile SMEM Owner Bonded + Static14 Kernel (F32, :mixed, 5-body, SWM=2)
    # ==========================================================================
    @testset "4. BondedOwnerTiles + Static14 GPU Parity (F32, :mixed, 5-body, SWM=2)" begin
        N = 320; L = 3.2
        rx64, ry64, rz64 = _v14_lat3(Float64, N, L; seed=71)
        btups = NTuple{2,Int32}[]; atups = NTuple{3,Int32}[]; dtups = NTuple{4,Int32}[]; ftups = NTuple{5,Int32}[]
        exc_all = Tuple{Int32,Int32,Float64,Float64}[]
        for c in 0:39
            b = 5 * c
            for u in 1:4; push!(btups, (Int32(b+u), Int32(b+u+1))); push!(exc_all, (Int32(b+u), Int32(b+u+1), 0.0, 0.0)); end
            for u in 1:3; push!(atups, (Int32(b+u), Int32(b+u+1), Int32(b+u+2))); push!(exc_all, (Int32(b+u), Int32(b+u+2), 0.0, 0.0)); end
            for u in 1:2; push!(dtups, (Int32(b+u), Int32(b+u+1), Int32(b+u+2), Int32(b+u+3))); push!(exc_all, (Int32(b+u), Int32(b+u+3), 0.8333333333, 0.5)); end
            push!(ftups, (Int32(b+1), Int32(b+2), Int32(b+3), Int32(b+4), Int32(b+5)))
        end
        q = [i % 2 == 0 ? 0.35 : -0.35 for i in 1:N]
        tids = fill(Int32(1), N); sig = fill(0.32, 1, 1); eps = fill(0.65, 1, 1); rcm = fill(0.90, 1, 1)

        for prec in (:f32, :mixed)
            Tr, Tf = prec === :mixed ? (Float64, Float32) : (Float32, Float32)
            function _mk_st(use_ot::Bool)
                DE.with_engine_config(; use_bonded_owner_tiles=use_ot) do
                    st = _v14_build_state(rx64, ry64, rz64, (L, L, L); precision=prec, typeids=tids,
                        sigma_pair=sig, epsilon_pair=eps, rcut_pair=rcm, charges=q,
                        vdw_modifier=:potential_switch, vdw_switch_distance=0.75)
                    SC.set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.09)
                    SC.attach_electrostatics!(st, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.9354576, real_cutoff=0.90, tolerance=5e-4, continuity=:c2), Tf); exceptions=exc_all)
                    fams = (
                        BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(N, btups, fill(Int32(1), length(btups))),
                            (CuArray(Tf[250.0]), CuArray(Tf[0.15])), Tf, 3; name=:b),
                        BF.BondedFamily(BF.HarmonicAngleKind(), BF.build_interaction_table(N, atups, fill(Int32(1), length(atups))),
                            (CuArray(Tf[40.0]), CuArray(Tf[1.9])), Tf, 3; name=:a),
                        BF.BondedFamily(BF.FourierTorsionKind(), BF.build_interaction_table(N, dtups, fill(Int32(1), length(dtups))),
                            (CuArray(Int32[0]), CuArray(Int32[1]), CuArray(Tf[2.5]), CuArray(Tf[2.0]), CuArray(Tf[0.3])), Tf, 3; name=:d),
                        BF.BondedFamily(_V14FiveBodyKind(), BF.build_interaction_table(N, ftups, fill(Int32(1), length(ftups))),
                            (CuArray(Tf[15.0]), CuArray(Tf[0.45])), Tf, 3; name=:f5),
                    )
                    SC.attach_bonded_terms!(st, BF.BondedTerms(fams, 3))
                    SC.step_many!(st, SC.nve(st), Tr(1e-8), 2; compute_energy=false)
                    CUDA.synchronize()
                    return vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
                end
            end
            F_grp = _mk_st(false)
            F_own = _mk_st(true)
            @test all(isfinite, F_own)
            @test norm(F_own - F_grp) / norm(F_grp) < 5e-5
        end
    end

    # ==========================================================================
    # 5. Critical Audit Regression Tests on Real GPU (#320, #321, #325-#328)
    # ==========================================================================
    @testset "5. Audit Bug GPU Regressions (C4, :mixed, :additive, PIMD, Triclinic)" begin
        # 5a. Bug #12: Capturable :additive external potential on dry cluster step_many!
        N = 128; L = 3.0
        rx, ry, rz = _v14_lat3(Float32, N, L; seed=81)
        st_ext = _v14_build_state(rx, ry, rz, (L, L, L); precision=:f32, mass=1.0, cutoff=0.70)
        SC.set_nonbonded_backend!(st_ext, :cluster; skin=0.20, prune_buffer=0.09)
        SC.attach_external_potential!(st_ext, _V14HarmonicExt(10.0, 1.5, 1.5, 1.5))
        SC.step_many!(st_ext, SC.nve(st_ext), 0.001f0, 10; compute_energy=false)
        CUDA.synchronize()
        @test maximum(abs, Array(st_ext.fx)) > 0.1f0
        @test all(isfinite, Array(st_ext.fx))

        # 5b. Bug #13: PIMD Float32 RingPolymerContraction
        rp_spec = PIMD.RingPolymerSpec(; n_beads=4, temperature=2.5, hbar=1.0, n_contract=2)
        rp_st = PIMD.RingPolymerState(rp_spec, N, 3, Float32; mass=1.0, box=(L, L, L), dt=0.001, device=true)
        zfn! = (fx, fy, fz, rx_, ry_, rz_, b; compute_energy=false, compute_virial=false) -> (fill!(fx, 0.0f0); fill!(fy, 0.0f0); fill!(fz, 0.0f0); 0.0)
        PIMD.step_pimd!(rp_st, zfn!, 0.001f0; slow_force_fn! = zfn!)
        CUDA.synchronize()
        @test all(isfinite, Array(rp_st.rx))

        # 5c. Bug #320 #1 & #2 & #7 & #326 #14: C_4 EdgeList active mask (N%32!=0) + C_4 MC barostat
        Nc4 = 100
        rx4, ry4, rz4 = _v14_lat3(Float32, Nc4, 2.5; seed=82)
        tids4 = Int32[mod1(i, 3) for i in 1:Nc4]
        sig4 = Float64[0.20 0.22 0.24; 0.22 0.24 0.26; 0.24 0.26 0.28]
        eps4 = Float64[0.5 0.6 0.7; 0.6 0.7 0.8; 0.7 0.8 0.9]
        rcm4 = fill(0.50, 3, 3)
        st_c4 = _v14_build_state(rx4, ry4, rz4, (2.5, 2.5, 2.5); precision=:f32, mass=1.0,
            typeids=tids4, sigma_pair=sig4, epsilon_pair=eps4, rcut_pair=rcm4, skin=0.10)
        SC.set_nonbonded_backend!(st_c4, :cluster; skin=0.10, prune_buffer=0.05)
        SC.attach_pressure_control!(st_c4, SC.MonteCarloBarostatSpec(st_c4; pressure=0.1, temperature=1.0,
            frequency=2, mode=:isotropic, scale=:atoms, max_dV_frac=0.02, seed=0x9999))
        SC.step_many!(st_c4, SC.baoab(st_c4; friction_rate=1.0f0, temperature=1.0f0, dt=0.001f0), 0.001f0, 10; compute_energy=false)
        CUDA.synchronize()
        @test all(isfinite, Array(st_c4.fx))
        eng_c4 = st_c4.engine.run.cluster.eng
        @test CP.list_c_size(eng_c4) == 4
        amask = CuArray(Bool[isodd(i) for i in 1:Nc4])
        el1 = CP.attach_edge_list!(eng_c4.list, CP.ClusterEdgeList(Float32, Nc4; name=:e1, r_edge=0.45f0, atom_active_mask=amask))
        el2 = CP.attach_edge_list!(eng_c4.list, CP.ClusterEdgeList(Float32, Nc4; name=:e2, r_edge=0.40f0, atom_active_mask=amask))
        CP.enqueue_build_all_edges!(eng_c4.list)
        CUDA.synchronize()
        @test Int(Array(el1.nedges_buf)[1]) >= 0 && Int(Array(el2.nedges_buf)[1]) >= 0

        # 5d. Bug #19-#23 & #320 #5: TriclinicBox3 + Triclinic MC + total_virial_tensor
        tb = Def.triclinic_box_from_lengths_angles(3.0, 3.0, 3.0, pi/2, pi/2, pi/2 - 0.12; T=Float64)
        rxt, ryt, rzt = _v14_lat3(Float64, 128, 2.6; seed=83)
        st_tri = _v14_build_state(rxt, ryt, rzt, (3.0, 3.0, 3.0); precision=:f64, mass=1.0, cutoff=0.70)
        SC.set_triclinic_box!(st_tri, tb)
        SC.set_nonbonded_backend!(st_tri, :cluster; skin=0.20, prune_buffer=0.09)
        SC.attach_pressure_control!(st_tri, SC.MonteCarloBarostatSpec(st_tri; pressure=0.1, temperature=1.0,
            frequency=2, mode=:triclinic, scale=:atoms, max_dV_frac=0.02, seed=0x7777))
        SC.step_many!(st_tri, SC.baoab(st_tri; friction_rate=1.0, temperature=1.0, dt=0.001), 0.001, 10; compute_energy=false)
        CUDA.synchronize()
        @test all(isfinite, Array(st_tri.fx))
        vt = SC.total_virial_tensor(st_tri)
        @test length(vt) == 6 && all(isfinite, vt)

        # 5e. Bug #7: Langevin entropy observables on :mixed
        st_mx = _v14_build_state(rxt, ryt, rzt, (3.0, 3.0, 3.0); precision=:mixed, mass=1.0, cutoff=0.70,
            vx=0.1 .* randn(MersenneTwister(90), 128), vy=0.1 .* randn(MersenneTwister(91), 128), vz=0.1 .* randn(MersenneTwister(92), 128))
        sp_mx = SC.baoab(st_mx; friction_rate=1.0, temperature=1.0, dt=0.002)
        SC.step_many!(st_mx, sp_mx, 0.002, 5; compute_energy=true)
        obs = SC.collect_step_observables(st_mx, sp_mx)
        @test isfinite(obs.Epot_total) && isfinite(obs.Ekin_total) && isfinite(obs.Etot)
    end

    # ==========================================================================
    # 6. 0 B PTX `.local` Spill Verification Across ALL New v1.4 Hot F32 Kernels
    # ==========================================================================
    @testset "6. 0 B PTX .local Spill on All New v1.4 Float32 Kernels" begin
        for Nmesh in (24, 32, 48)
            ws = ES.BccMeshWorkspace(Float32, (Nmesh, Nmesh, Nmesh); custom_fft=true)
            fp = ws.fft_plan
            k_xy = @cuda launch=false ES._bcc_fft_xy_kernel!(ws.grid_flat, ws.spec_z_flat, fp.roots,
                Val(fp.R), Val(fp.S), Val(fp.BS_xy), Val(fp.DUP), Val(false))
            k_z  = @cuda launch=false ES._bcc_fft_z_green_kernel!(ws.spec_z_flat, ws.green_packed, fp.roots, fp.tasks,
                Val(fp.R), Val(fp.S), Val(fp.B))
            @test CUDA.memory(k_xy).local == 0
            @test CUDA.memory(k_z).local == 0
        end

        N = 128; L = 3.2f0; ns = 2
        ws_q = ES.BccMeshWorkspace(Float32, (24, 24, 24); custom_fft=true)
        ws_d = ES.BccMeshWorkspace(Float32, (24, 24, 24); custom_fft=true)
        posq = CUDA.fill((0.0f0, 0.0f0, 0.0f0, 0.0f0), 128); s6s = CUDA.zeros(Float32, 128)
        nsup = CuArray(Int32[ns]); geom = CuArray(Float32[L, L, L, 0, 0, 0])
        fc64 = CP.Fixed64ForceMatrix(CUDA.zeros(Int64, 128, 3), CUDA.zeros(Int32, 16), 1024.0f0, 1.0 / 1024.0)
        st_b = ES.device_stencil(ES.BccSI4Window{Float32}(), Float32)
        k_bsp = @cuda launch=false ES._bcc_spread_posq_smem_kernel!(ws_q.grid_flat, ws_d.grid_flat, posq, s6s, nsup, geom,
            Int32(24), Int32(24), Int32(24), st_b, Val(1024), Val(true))
        k_bga = @cuda launch=false ES._bcc_gather_posq_smem_kernel!(nothing, nothing, nothing, fc64, 1024.0f0, nothing,
            posq, s6s, nothing, nsup, ws_q.grid_flat, ws_d.grid_flat, geom, Int32(24), Int32(24), Int32(24), st_b,
            0.0, 0.0, Val(1024), Val(false), Val(false), Val(true), Val(true), nothing)
        @test CUDA.memory(k_bsp).local == 0
        @test CUDA.memory(k_bga).local == 0

        rx, ry, rz = _v14_lat3(Float32, 256, 3.2; seed=99)
        tids = Int32[mod1(i, 2) for i in 1:256]
        q = Float32[i % 2 == 0 ? 0.4f0 : -0.4f0 for i in 1:256]
        st_d = _v14_build_state(rx, ry, rz, (3.2, 3.2, 3.2); precision=:f32, typeids=tids,
            sigma_pair=Float64[0.32 0.0; 0.0 0.0], epsilon_pair=Float64[0.65 0.0; 0.0 0.0],
            rcut_pair=Float64[0.90 0.0; 0.0 0.0], charges=q,
            vdw_modifier=:potential_switch, vdw_switch_distance=0.75)
        SC.set_nonbonded_backend!(st_d, :cluster; skin=0.20, prune_buffer=0.09, role_sort=true, use_tensor_prune=true)
        win = ES.BccSI4Window{Float32}()
        sp = ES.make_bcc_coulomb_split((3.2, 3.2, 3.2), 0.60, (24, 24, 24); window=win, squared_near=true)
        SC.attach_electrostatics!(st_d, ES.ElectrostaticsSpec(; coulomb_prefactor=138.9354576, real_cutoff=0.60,
            split=sp, window=win, mesh=(24, 24, 24), influence=:bcc, alias_order=1, lattice=:bcc))
        SC.step_many!(st_d, SC.nve(st_d), 1.0f-8, 1; compute_energy=false)
        CUDA.synchronize()
        eng = st_d.engine.run.cluster.eng; Lc = eng.list
        tp = CP.prepare_tensor_prune_params(Float32(eng.rmax + eng.prune_buffer); dual_roles=eng.dual_roles)
        k_tp = @cuda launch=false CP._prune_tensor_f32_kernel!(
            Lc.m8o, Lc.cntc, Lc.posq, Lc.bb_lo, Lc.bb_hi, Lc.sc_off, Lc.sc_len, Lc.cjf, Lc.m8f, Lc.xido, Lc.masks, Lc.counts,
            Lc.geom, Lc.cluster_has_lj, Lc.sc_has_lj, Lc.slot_role, tp,
            Float32(eng.dual_roles.rp_L), Float32(eng.dual_roles.rp_E), Float32(eng.dual_roles.rp_M),
            Int32(0), Val(true), Val(true), Val(false), Val(true))
        @test CUDA.memory(k_tp).local == 0

        c_fast = CP._select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq)
        @test c_fast isa CP._FastCoulSqCubic
        fc_data = eng.fc_i64; fc_stride = Int32(size(fc_data, 1))
        ts_arg = CP._use_ts8(eng) ? Lc.ts8 : Lc.ts
        ljp2_arg = eng.ljp2_const !== nothing ? eng.ljp2_const : eng.ljp2_act
        k_drc = @cuda launch=false maxregs=72 CP._cluster_pair_kernel_f32shift_dualrc_clean!(
            fc_data, eng.fixed_scale, fc_stride, Lc.posq, ts_arg, Lc.s6, Lc.sciw, Lc.cjw, Lc.m8w_fast, Lc.counts, Lc.geom,
            ljp2_arg, eng.s6t_act, eng.lj_uniform, eng.n_act, 0.81f0, c_fast, eng.disp, eng.ljsw,
            Val(CP.LJ_TABLE_SHARED), Val(false), Val(true), Val(true), Val(false), Val(0))
        k_drs = @cuda launch=false CP._cluster_pair_kernel_f32shift_dualrc_slow_flat!(
            fc_data, eng.fixed_scale, fc_stride, Lc.posq, ts_arg, Lc.s6, Lc.slow_tiles, Lc.counts, Lc.geom,
            ljp2_arg, eng.s6t_act, eng.lj_uniform, eng.n_act, 0.81f0, c_fast, eng.disp, eng.ljsw,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(true), Val(true), Val(false))
        @test CUDA.memory(k_drc).local == 0
        @test CUDA.memory(k_drs).local == 0

        # BondedOwnerTiles (plain + fused Static14 SWM=2) 0 B .local spill
        bt2 = [(Int32(i), Int32(i + 1)) for i in 1:2:255]
        at3 = [(Int32(i), Int32(i + 1), Int32(i + 2)) for i in 1:4:252]
        dt4 = [(Int32(i), Int32(i + 1), Int32(i + 2), Int32(i + 3)) for i in 1:4:252]
        exc_ot = [(Int32(i), Int32(i + 3), 0.8333333, 0.5) for i in 1:4:252]
        DE.with_engine_config(; use_bonded_owner_tiles=true) do
            st_ot = _v14_build_state(rx, ry, rz, (3.2, 3.2, 3.2); precision=:f32, typeids=fill(Int32(1), 256),
                sigma_pair=fill(0.32, 1, 1), epsilon_pair=fill(0.65, 1, 1), rcut_pair=fill(0.90, 1, 1),
                charges=q, vdw_modifier=:potential_switch, vdw_switch_distance=0.75)
            SC.set_nonbonded_backend!(st_ot, :cluster; skin=0.20, prune_buffer=0.09)
            SC.attach_electrostatics!(st_ot, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=138.9354576, real_cutoff=0.90, tolerance=5e-4, continuity=:c2, mesh=(24, 24, 24)), Float32); exceptions=exc_ot)
            fams_ot = (
                BF.BondedFamily(BF.HarmonicBondKind(), BF.build_interaction_table(256, bt2, fill(Int32(1), length(bt2))), (CuArray(Float32[200.0]), CuArray(Float32[0.15])), Float32, 3; name=:b),
                BF.BondedFamily(BF.HarmonicAngleKind(), BF.build_interaction_table(256, at3, fill(Int32(1), length(at3))), (CuArray(Float32[30.0]), CuArray(Float32[1.9])), Float32, 3; name=:a),
                BF.BondedFamily(BF.FourierTorsionKind(), BF.build_interaction_table(256, dt4, fill(Int32(1), length(dt4))), (CuArray(Int32[0]), CuArray(Int32[1]), CuArray(Float32[2.0]), CuArray(Float32[2.0]), CuArray(Float32[0.3])), Float32, 3; name=:d),
            )
            SC.attach_bonded_terms!(st_ot, BF.BondedTerms(fams_ot, 3))
            SC.step_many!(st_ot, SC.nve(st_ot), 1.0f-8, 1; compute_energy=false)
            CUDA.synchronize()
            bplan = st_ot.engine.run.cluster.owner_s14_plan
            @test bplan !== nothing
            fams_t = BF._owner_active_families_tuple(st_ot.bonded)
            vt = bplan.plan.tile_width == 64 ? Val(64) : (bplan.plan.tile_width == 32 ? Val(32) : Val(16))
            k_ot = @cuda launch=false BF._bonded_owner_tiles_kernel!(
                fams_t, bplan.plan.tile_base, bplan.plan.tile_start, bplan.plan.tile_ends, bplan.plan.term_ids,
                st_ot.rx, st_ot.ry, st_ot.rz, st_ot.engine.run.neighbors.geom, st_ot.fx, st_ot.fy, st_ot.fz,
                nothing, nothing, st_ot.bonded.status, nothing, 0, Int64(0), bplan.plan.fix_limit, vt, Val(true))
            k_ots14 = @cuda launch=false BF._bonded_owner_tiles_s14_kernel!(
                fams_t, bplan.plan.tile_base, bplan.plan.tile_start, bplan.plan.tile_ends, bplan.plan.term_ids,
                st_ot.rx, st_ot.ry, st_ot.rz, st_ot.engine.run.neighbors.geom, st_ot.fx, st_ot.fy, st_ot.fz,
                nothing, nothing, st_ot.bonded.status, nothing, 0, Int64(0), bplan.plan.fix_limit, bplan.payload,
                vt, Val(true), Val(false), Val(2))
            @test CUDA.memory(k_ot).local == 0
            @test CUDA.memory(k_ots14).local == 0
        end
    end
end
