module W2MCOOPGPUChecks
# GPU verification for Wave 2 Out-of-Place Zero-Restore Energy-Only NPT-MC:
#   1. `_cluster_pair_kernel_f32shift_energy_only!` & `_cluster_pair_kernel_f32shift_fast_scalar!`
#      exact scalar energy & force parity vs `f32shift_v3!` (`< 2e-6`) + strict 0 B PTX `.local` spill
#   2. End-to-end NPT-MC out-of-place zero-restore trajectory & force/energy consistency (PME & LJPME)
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics
const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const WF = ParticleDynamics.Workflow

if !CUDA.functional()
    @info "Skipping W2MCOOPGPUChecks (no CUDA device)"
else

function _make_charged_box(m::Int, a::Float64; seed::Int=404, ntypes::Int=1)
    rng = MersenneTwister(seed)
    N = m^3
    L = m * a
    R = Matrix{Float64}(undef, 3, N)
    idx = 0
    for iz in 0:(m - 1), iy in 0:(m - 1), ix in 0:(m - 1)
        idx += 1
        R[1, idx] = mod((ix + 0.5 + 0.14 * (rand(rng) - 0.5)) * a, L)
        R[2, idx] = mod((iy + 0.5 + 0.14 * (rand(rng) - 0.5)) * a, L)
        R[3, idx] = mod((iz + 0.5 + 0.14 * (rand(rng) - 0.5)) * a, L)
    end
    q = [isodd(i) ? 0.5 : -0.5 for i in 1:N]
    q .-= sum(q) / N
    typ = Int32[((i - 1) % ntypes) + 1 for i in 1:N]
    return R, q, typ, (L, L, L)
end

function _make_water_mc_state(; nx::Int=10, spacing::Float64=0.312, rc::Float64=0.70,
                              with_disp::Bool=false, seed::Int=20261127)
    rng = MersenneTwister(seed)
    L = nx * spacing
    box = (L, L, L)
    oh = 0.1; hh = 0.16330
    θ = 2 * asin(hh / (2 * oh))
    rx = Float64[]; ry = Float64[]; rz = Float64[]
    masses = Float64[]; charges = Float64[]; types = Int32[]
    waters = Tuple{Int,Int,Int}[]
    exc = Tuple{Int,Int,Float64}[]
    for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
        ox = (ix + 0.5) * spacing - 0.5 * L
        oy = (iy + 0.5) * spacing - 0.5 * L
        oz = (iz + 0.5) * spacing - 0.5 * L
        u = normalize(randn(rng, 3))
        p = normalize(cross(u, randn(rng, 3)))
        o = length(rx) + 1
        h1 = (ox + oh * u[1], oy + oh * u[2], oz + oh * u[3])
        h2 = (ox + oh * (cos(θ) * u[1] + sin(θ) * p[1]),
              oy + oh * (cos(θ) * u[2] + sin(θ) * p[2]),
              oz + oh * (cos(θ) * u[3] + sin(θ) * p[3]))
        push!(rx, ox, h1[1], h2[1])
        push!(ry, oy, h1[2], h2[2])
        push!(rz, oz, h1[3], h2[3])
        push!(masses, 15.9994, 1.008, 1.008)
        push!(charges, -0.8476, 0.4238, 0.4238)
        push!(types, Int32(1), Int32(2), Int32(2))
        push!(waters, (o, o + 1, o + 2))
        push!(exc, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.0))
    end
    N = length(rx)
    kT = 0.00831446261815324 * 300.0
    V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
    st = SC.build_simulation(;
        N=N, box=box, nonbonded=:lj, cutoff=Float32(rc), skin=0.20f0, cap=Int32(256),
        epsilon=0.650629f0, sigma=0.316557f0, mass=Float32.(masses), dt=0.002f0,
        precision=:f32, charges=Float32.(charges), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=:float32)
    copyto!(st.rx, Float32.(rx)); copyto!(st.ry, Float32.(ry)); copyto!(st.rz, Float32.(rz))
    copyto!(st.vx, Float32.(V0[1, :])); copyto!(st.vy, Float32.(V0[2, :])); copyto!(st.vz, Float32.(V0[3, :]))
    copyto!(st.typeid, types)
    sig = zeros(Float32, 2, 2); eps = zeros(Float32, 2, 2); rcm = fill(Float32(rc), 2, 2)
    sig[1, 1] = 0.316557f0; eps[1, 1] = 0.650629f0
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.08, list_intervals=(20, 4))
    eforce = ESP(coulomb_prefactor=138.93545764498226, real_cutoff=rc, tolerance=5e-4, continuity=:c2)
    espec = WF.electrostatics_spec(eforce, Float32)
    emesh = ES.resolve_mesh(espec, box)
    espec_m = ES.ElectrostaticsSpec(;
        coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier)
    SC.attach_electrostatics!(st, espec_m; exceptions=exc)
    if with_disp
        dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=emesh,
                               order=espec.window.order, window_shape=espec.window.shape)
        SC.attach_dispersion!(st, WF.dispersion_spec(dforce, Float32))
    end
    SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=1f-5, maxiter=200)
    return st, masses, waters, kT
end

@testset "Wave 2 NPT-MC Energy-Only & Fast-Scalar Kernels + Out-of-Place MC (GPU)" verbose=true begin
    @testset "1. Parity & 0 B PTX Spill for f32shift_energy_only! & f32shift_fast_scalar!" begin
        for (ntypes, disp_on, shift_on) in ((1, false, false), (1, false, true), (1, true, false),
                                            (4, false, false), (4, false, true), (4, true, false))
            R, q, typ, Lbox = _make_charged_box(10, 0.36; seed=500 + ntypes * 10 + Int(disp_on) * 3 + Int(shift_on), ntypes)
            N = size(R, 2)
            rc = 0.90
            es0 = WF.electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=rc, tolerance=5e-4, continuity=:c2), Float32)
            coul_spec = ES.ElectrostaticsSpec(; coulomb_prefactor=es0.coulomb_prefactor,
                                              relative_permittivity=es0.relative_permittivity,
                                              real_cutoff=es0.real_cutoff, split=es0.split,
                                              window=es0.window, mesh=(36, 36, 36),
                                              influence=es0.influence, alias_order=es0.alias_order,
                                              net_charge=es0.net_charge, boundary=es0.boundary,
                                              real_space_modifier=es0.real_space_modifier)
            disp_spec = disp_on ? WF.dispersion_spec(
                DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=(36, 36, 36),
                              order=es0.window.order, window_shape=es0.window.shape), Float32) : nothing
            sig = [0.30 + 0.02 * (t - 1) for t in 1:ntypes]
            eps = [0.40 + 0.15 * (t - 1) for t in 1:ntypes]
            if ntypes == 4
                eps[4] = 0.0 # include zero-LJ type
            end
            sm = [0.5 * (sig[i] + sig[j]) for i in 1:ntypes, j in 1:ntypes]
            em = [sqrt(eps[i] * eps[j]) for i in 1:ntypes, j in 1:ntypes]
            rcm = fill(rc, ntypes, ntypes)
            vdw_mod = shift_on ? :potential_shift : :none

            st = SC.build_simulation(; N=N, precision=:f32, box=Lbox, nonbonded=:lj,
                                     epsilon=0.5f0, sigma=0.31f0, cutoff=Float32(rc),
                                     skin=0.2f0, charges=Float32.(q),
                                     spatial_reorder=false, nonbonded_backend=:cluster)
            st.vdw_modifier = vdw_mod
            copyto!(st.rx, Float32.(R[1, :])); copyto!(st.ry, Float32.(R[2, :])); copyto!(st.rz, Float32.(R[3, :]))
            if ntypes > 1
                copyto!(st.typeid, typ)
                st.sigma_pair = CuArray(Float32.(sm))
                st.epsilon_pair = CuArray(Float32.(em))
                st.rcut_pair = CuArray(Float32.(rcm))
            end
            SC.attach_electrostatics!(st, coul_spec)
            disp_on && SC.attach_dispersion!(st, disp_spec)
            SC.set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.05, list_intervals=(20, 4))

            # Build cluster engine via one tiny NVE step (default C_4 at rc=0.90)
            SC.step!(st, SC.nve(st), 1f-5; compute_energy=false)
            CUDA.synchronize()
            eng_c4 = st.engine.run.cluster.eng
            L4 = eng_c4.list
            @test CP._can_f32shift_mc_fast(eng_c4)
            # Verify C_4 OOP energy_only! parity vs scalar pairs
            fill!(eng_c4.fc, 0.0f0); eng_c4.use_fixed64 && fill!(eng_c4.fc_i64, Int64(0))
            fill!(eng_c4.E_scalar, 0.0)
            CP.enqueue_pairs!(eng_c4, Val(:scalar), Val(false))
            CUDA.synchronize()
            e_c4_ref = Array(eng_c4.E_scalar)[1]
            CP.enqueue_pairs_energy_only!(eng_c4, 0.0; lst=(CP._wlist_sci(L4), L4.cjw, L4.m8w, L4.xidw), geom=L4.geom)
            CUDA.synchronize()
            @test abs(Array(eng_c4.E_scalar)[1] - e_c4_ref) / max(abs(e_c4_ref), 1.0) < 2e-6

            # Explicit C_8 engine for C_8-internal f32shift_energy_only! & f32shift_fast_scalar! parity & 0 B spill checks
            lj_c8 = ntypes == 1 ?
                (table=CP.lj_type_table(fill(0.31, 1, 1), fill(0.5, 1, 1), fill(rc, 1, 1); T=Float32, shift=shift_on), ntypes=1) :
                (table=CP.lj_type_table(sm, em, rcm; T=Float32, shift=shift_on), ntypes=ntypes)
            eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=lj_c8, coulomb=eng_c4.coul, selfc=eng_c4.selfc,
                                       dispersion=(disp_on ? eng_c4.disp : nothing), dselfc=eng_c4.dselfc,
                                       rmax=rc, skin=0.20, prune_buffer=0.05,
                                       force_accumulation=st.force_accumulation, typ=st.typeid, c_size=8)
            CP.update_list!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid, Lbox)
            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            eng.list.prune_pending = false
            CUDA.synchronize()
            L = eng.list
            @test CP._can_f32shift_mc_fast(eng)

            # Reference via f32shift_v3! (Val(:scalar_sljp2) or Val(:scalar))
            lst = (CP._wlist_sci(L), L.cjw, L.m8w, L.xidw)
            rp2 = Float32((eng.rmax + eng.prune_buffer)^2)
            mr = CP._f32shift_maxregs()
            ks = Int(CP._split_factor_128(L.NSmax)); ks_sh = Int32(trailing_zeros(ks))
            ljk_use = eng.ljk_act
            em_v3 = (ljk_use == CP.LJ_TABLE_SHARED && eng.sljp2_scalar_ok) ? Val(:scalar_sljp2) : Val(:scalar)

            fill!(eng.fc, 0.0f0); eng.use_fixed64 && fill!(eng.fc_i64, Int64(0))
            fill!(eng.E_scalar, 0.0)
            f32_args = (CP._slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12, lst..., L.masks, L.counts,
                        L.geom, eng.ljp_act, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.lrc2u, eng.irc6,
                        eng.coul, eng.disp, eng.ljsw, ks_sh, rp2,
                        Val(ljk_use), Val(eng.lj_excluded), Val(true), Val(eng.irc6 != 0.0f0),
                        eng.vtrace, Val(false), Val(disp_on), Val(true), em_v3)
            CP._launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(256), false)
            CUDA.synchronize()
            e_v3 = Array(eng.E_scalar)[1]
            f_v3 = copy(Array(eng.fc))

            # Test f32shift_fast_scalar!
            fill!(eng.fc, 0.0f0); eng.use_fixed64 && fill!(eng.fc_i64, Int64(0))
            fill!(eng.E_scalar, 0.0)
            CP._launch_f32shift_fast_scalar!(eng, lst, rp2, mr, ljk_use, eng.n_act)
            CUDA.synchronize()
            e_fs = Array(eng.E_scalar)[1]
            f_fs = copy(Array(eng.fc))
            @test abs(e_fs - e_v3) / max(abs(e_v3), 1.0) < 2e-6
            @test norm(Float64.(f_fs .- f_v3)) / max(norm(Float64.(f_v3)), 1.0) < 2e-6

            # Test f32shift_energy_only! (with E_self = 0.0 to compare pair energy directly)
            CP.enqueue_pairs_energy_only!(eng, 0.0; lst=lst, geom=L.geom)
            CUDA.synchronize()
            e_eo = Array(eng.E_scalar)[1]
            @test abs(e_eo - e_v3) / max(abs(e_v3), 1.0) < 2e-6

            # Strict 0 B PTX `.local` spill check on BOTH kernels
            sciw, cjw, m8w, xidw = lst
            sh = eng.irc6 != 0.0f0
            k_eo = @cuda launch=false maxregs=48 CP._cluster_pair_kernel_f32shift_energy_only!(
                eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.irc6, eng.coul, eng.disp, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(disp_on), Val(sh))
            mr_fs = mr > 0 ? mr : 72
            k_fs = @cuda launch=false maxregs=mr_fs CP._cluster_pair_kernel_f32shift_fast_scalar!(
                CP._slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.irc6, eng.coul, eng.disp, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(disp_on), Val(sh))
            @test CUDA.memory(k_eo).local == 0
            @test CUDA.memory(k_fs).local == 0

            # Verify `_mc_self_energy_const` matches `_scatter_scalar_kernel!` self energy
            e_self_host = DE._mc_self_energy_const(eng, st.charge)
            fill!(eng.E_scalar, 0.0)
            fill!(eng.fc, 0.0f0); eng.use_fixed64 && fill!(eng.fc_i64, Int64(0))
            th, bl = CP._launch1(L.nslot)
            @cuda threads=th blocks=bl CP._scatter_scalar_kernel!(
                st.fx, st.fy, st.fz, eng.E_scalar, CP._slot_forces(eng), L.perm,
                st.charge, Float32(0.5) * eng.coul.C * eng.selfc,
                Val(true), Val(false), L.s6, Float32(0.5) * eng.dselfc, Val(disp_on), L.counts)
            CUDA.synchronize()
            e_self_gpu = Array(eng.E_scalar)[1]
            @test abs(e_self_host - e_self_gpu) / max(abs(e_self_gpu), 1.0) < 1e-12
        end
    end

    @testset "2. End-to-End Out-of-Place Zero-Restore NPT-MC (PME & LJPME)" begin
        for with_disp in (false, true)
            st, masses, waters, kT = _make_water_mc_state(; with_disp, seed=with_disp ? 777 : 776)
            bar_spec = SC.MonteCarloBarostatSpec(st; pressure=0.0602214076, temperature=kT,
                                                 frequency=10, mode=:isotropic, scale=:molecules,
                                                 max_dV_frac=0.01, seed=0x57324d43)
            SC.attach_pressure_control!(st, bar_spec)
            spec = SC.baoab(st; gamma=fill(1.0f0, length(masses)), temperature=kT, dt=0.002)
            SC.step_many!(st, spec, 0.002f0, 300; compute_energy=false)
            # Flush any latched async recovery (e.g., DN_MC_FALLBACK on box shrinkage past GEOMETRY_SHRINK)
            # before inspecting device barostat counters and end-of-step forces.
            SC._engine_boundary!(st.engine, st)
            CUDA.synchronize()

            run = st.engine.run
            cb = run.cluster
            bar = cb.barostat
            @test DE._mc_oop_eonly_eligible(run, cb, bar)

            # Ensure both accept and reject paths executed
            buf = Array(bar.buf)
            n_att = Int(round(buf[DE._MC_ATTEMPTS]))
            n_acc = Int(round(buf[DE._MC_ACCEPTS]))
            @test n_att >= 25
            @test n_acc > 0 && n_acc < n_att

            # Check end-of-step forces agree with a fresh full evaluation at exact current coordinates & box
            f_end = (Array(st.fx), Array(st.fy), Array(st.fz))
            @test all(isfinite, f_end[1]) && all(isfinite, f_end[2]) && all(isfinite, f_end[3])
            SC._engine_evaluate!(st.engine, st, true, false)
            CUDA.synchronize()
            f_ref = (Array(st.fx), Array(st.fy), Array(st.fz))
            rel_f = sqrt(sum(sum((Float64.(f_end[d]) .- Float64.(f_ref[d])).^2) for d in 1:3)) /
                    max(sqrt(sum(sum(Float64.(f_ref[d]).^2) for d in 1:3)), 1e-12)
            @test rel_f < 2e-5
        end
    end
end

end # CUDA.functional()
end # module W2MCOOPGPUChecks
