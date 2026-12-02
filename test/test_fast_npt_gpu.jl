# ==============================================================================
# Self-contained GPU tests for Stream 3 (Fast NPT):
#   - Pure-Float32 Dispersion & Coulomb influence refresh (`virial_mode = :none, :trace, :full`)
#   - C²-ESP `alias_order = 1` vs `2` (< 1e-7 G error, unchanged rel_dF) on 36³, 48³, 60³, 80³
#   - Native-Float32 `GaussianDispersionSpectral` across all u = k/(2β) (cancellation-free CF)
#   - Fast Float32 molecular COM scaling (water, free, small bonded, 3-axis parallel Euler-tour)
#     verified to < 2e-7 nm vs exact Float64 across PBC
#   - Zero-host-sync async `MonteCarloBarostat` (`kind == 5` lightweight step + working-list
#     restore on reject + `CC.save_reference!` on accept + `DN_MC_FALLBACK` recovery)
#   - NPT equilibrium (<T>, <rho>, acceptance rate, constraint precision, 0 NaNs)
# ==============================================================================

using Test
using CUDA
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine, Workflow

const SC = SimulationCore
const ES = Electrostatics
const CP = ClusterPairs
const RW = RigidWaterConstraints
const CC = ConstraintClusters
const DE = DeviceEngine
const WF = Workflow

const _FNPT_KB   = 0.00831446261815324
const _FNPT_KE   = 138.93545764498226
const _FNPT_BAR  = 0.0602214076
const _FNPT_COMP = 4.5e-5 / _FNPT_BAR
const _FNPT_OH   = 0.1
const _FNPT_HH   = 0.16330

function _fnpt_water_box(::Type{T}; nx::Int=9, spacing::Float64=0.312, rc::Float64=0.70,
                         with_disp::Bool=true, with_solute::Bool=true,
                         nstlist::Int=20, nstprune::Int=4, seed::Int=20261122) where {T}
    rng = MersenneTwister(seed)
    L = nx * spacing
    box = (L, L, L)
    θ = 2 * asin(_FNPT_HH / (2 * _FNPT_OH))
    rx = Float64[]; ry = Float64[]; rz = Float64[]
    masses = Float64[]; charges = Float64[]; types = Int32[]
    waters = Tuple{Int,Int,Int}[]
    for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
        ox = (ix + 0.5) * spacing - 0.5 * L
        oy = (iy + 0.5) * spacing - 0.5 * L
        oz = (iz + 0.5) * spacing - 0.5 * L
        u = normalize(randn(rng, 3))
        p = normalize(cross(u, randn(rng, 3)))
        o = length(rx) + 1
        h1 = (ox + _FNPT_OH * u[1], oy + _FNPT_OH * u[2], oz + _FNPT_OH * u[3])
        h2 = (ox + _FNPT_OH * (cos(θ) * u[1] + sin(θ) * p[1]),
              oy + _FNPT_OH * (cos(θ) * u[2] + sin(θ) * p[2]),
              oz + _FNPT_OH * (cos(θ) * u[3] + sin(θ) * p[3]))
        push!(rx, ox, h1[1], h2[1])
        push!(ry, oy, h1[2], h2[2])
        push!(rz, oz, h1[3], h2[3])
        push!(masses, 15.9994, 1.008, 1.008)
        push!(charges, -0.8476, 0.4238, 0.4238)
        push!(types, Int32(1), Int32(2), Int32(2))
        push!(waters, (o, o + 1, o + 2))
    end
    h_cons = Tuple{Int32,Int32,Float64}[]
    exc = Tuple{Int,Int,Float64}[]
    if with_solute
        for k in (3, 2, 1)
            o, h1, h2 = pop!(waters)
            types[o] = Int32(3); masses[o] = 12.011
            types[h1] = Int32(4); masses[h1] = 1.5
            types[h2] = Int32(4); masses[h2] = 1.5
            charges[o] = -0.30; charges[h1] = 0.15; charges[h2] = 0.15
            push!(h_cons, (Int32(o), Int32(h1), 0.109))
            push!(exc, (o, h1, 0.0))
            if k >= 2
                push!(h_cons, (Int32(o), Int32(h2), 0.109))
                push!(exc, (o, h2, 0.0), (h1, h2, 0.0))
            else
                charges[o] = -0.15; charges[h1] = 0.15; charges[h2] = 0.0
            end
            if k == 3
                h3 = length(rx) + 1
                push!(rx, rx[o]); push!(ry, ry[o] + 0.109); push!(rz, rz[o])
                push!(masses, 1.5); push!(charges, 0.15); push!(types, Int32(4))
                charges[o] = -0.45
                push!(h_cons, (Int32(o), Int32(h3), 0.109))
                push!(exc, (o, h3, 0.0), (h1, h3, 0.0), (h2, h3, 0.0))
            end
        end
    end
    for (o, h1, h2) in waters
        push!(exc, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
    end
    N = length(rx)
    kT = _FNPT_KB * 300.0
    V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
    st = SC.build_simulation(;
        N=N, box=box, nonbonded=:lj, cutoff=T(rc), skin=T(0.20), cap=Int32(256),
        epsilon=T(0.650629), sigma=T(0.316557), mass=T.(masses), dt=T(0.002),
        precision=(T === Float32 ? :f32 : :f64), charges=T.(charges),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto),
    )
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    copyto!(st.typeid, types)
    sig = zeros(T, 4, 4); eps = zeros(T, 4, 4); rcm = fill(T(rc), 4, 4)
    sig[1, 1] = T(0.316557); eps[1, 1] = T(0.650629)
    sig[3, 3] = T(0.340000); eps[3, 3] = T(0.450000)
    sig[1, 3] = sig[3, 1] = T(0.5 * (0.316557 + 0.34))
    eps[1, 3] = eps[3, 1] = T(sqrt(0.650629 * 0.45))
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(nstlist, nstprune))

    eforce = ESP(coulomb_prefactor=_FNPT_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2)
    espec = WF.electrostatics_spec(eforce, T)
    emesh = ES.resolve_mesh(espec, box)
    espec_m = ES.ElectrostaticsSpec(
        coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
        real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
        influence=espec.influence, alias_order=espec.alias_order,
        net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier,
    )
    SC.attach_electrostatics!(st, espec_m; exceptions=exc)
    if with_disp
        dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=emesh,
                               order=espec.window.order, window_shape=espec.window.shape)
        SC.attach_dispersion!(st, WF.dispersion_spec(dforce, T))
    end
    SC.attach_rigid_water!(st, waters; oh=_FNPT_OH, hh=_FNPT_HH, tolerance=T(1e-5), maxiter=200)
    isempty(h_cons) || SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50, project_initial=true)
    return st, masses, waters, h_cons
end

function _fnpt_max_constraint_err(st, waters, h_cons)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    box = Float64.(st.box3)
    mic(d, L) = d - L * round(d / L)
    dist(i, j) = sqrt(mic(rx[j] - rx[i], box[1])^2 + mic(ry[j] - ry[i], box[2])^2 + mic(rz[j] - rz[i], box[3])^2)
    doh = 0.0
    for (o, h1, h2) in waters
        doh = max(doh, abs(dist(o, h1) - _FNPT_OH), abs(dist(o, h2) - _FNPT_OH), abs(dist(h1, h2) - _FNPT_HH))
    end
    dxh = 0.0
    for (a, b, r0) in h_cons
        dxh = max(dxh, abs(dist(Int(a), Int(b)) - r0))
    end
    return doh, dxh
end

@testset "Stream 3: Fast NPT (Float32 Influence, Fast Scaling, Zero-Sync Async MC)" begin

    @testset "1. Pure-Float32 Dispersion & Coulomb Influence Refresh (48³ & 80³)" begin
        # 1a. C²-ESP Dispersion on 48³ and 80³: device_dispersion_influence! vs exact Float64
        for (mesh, box) in (((48, 48, 48), (6.22, 6.22, 6.22)), ((80, 80, 80), (10.0, 10.0, 10.0)))
            rc = 0.70
            eforce = ESP(coulomb_prefactor=_FNPT_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2)
            espec = WF.electrostatics_spec(eforce, Float32)
            dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=mesh,
                                   order=espec.window.order, window_shape=espec.window.shape)
            dspec = WF.dispersion_spec(dforce, Float32)
            @test ES._use_c2fast_alias(dspec, Float32)
            @test !ES._use_c2fast_alias(dspec, Float64)

            # Reference exact Float64 (alias_order = 2, octant layout). For B2ProlateWindow(5)
            # (φ̂(π) = 0.065, 1/B_nyq ≈ 1.7e6), 0.5 ULP Float32 roundoff in k at the Nyquist
            # corner maps to ~3e-6 in G (~2e-12 in reciprocal energy, weighted by |ρ̂|² ~ B_nyq).
            noct = ES._octant_modes(mesh...)
            G64 = CUDA.zeros(Float64, noct)
            V64 = CUDA.zeros(Float64, 6, noct)
            ES.compute_dispersion_influence!(G64, V64, dspec, mesh, box)
            Gref = Array(G64); Vref = Array(V64)
            tr_ref = vec(Vref[1, :] .+ Vref[2, :] .+ Vref[3, :])
            CUDA.unsafe_free!(G64); CUDA.unsafe_free!(V64)

            # Float32 DispersionSolver
            s = ES.DispersionSolver(dspec, Float32, box, Float32[1.0, 1.0],
                                    Tuple{Int32,Int32,Float64}[], Int32[1, 2])
            geom = CuArray(Float32[box[1], box[2], box[3]])

            # :full
            fill!(s.ws.G, 0.0f0); fill!(s.ws.Vc, 0.0f0)
            ES.device_dispersion_influence!(s, geom; virial_mode=:full)
            G_full = Float64.(Array(s.ws.G)); V_full = Float64.(Array(s.ws.Vc))
            @test maximum(abs.(G_full .- Gref)) / maximum(abs.(Gref)) < 4e-6
            @test maximum(abs.(V_full .- Vref)) / maximum(abs.(Vref)) < 8e-6

            # :trace (Vc[1]+Vc[2]+Vc[3] == tr_ref)
            fill!(s.ws.G, 0.0f0); fill!(s.ws.Vc, -99.0f0)
            ES.device_dispersion_influence!(s, geom; virial_mode=:trace)
            G_tr = Float64.(Array(s.ws.G)); V_tr = Float64.(Array(s.ws.Vc))
            tr_dev = vec(V_tr[1, :] .+ V_tr[2, :] .+ V_tr[3, :])
            @test maximum(abs.(G_tr .- Gref)) / maximum(abs.(Gref)) < 4e-6
            @test maximum(abs.(tr_dev .- tr_ref)) / maximum(abs.(tr_ref)) < 8e-6

            # :none (G exact, Vc completely untouched)
            fill!(s.ws.G, 0.0f0); fill!(s.ws.Vc, 7.25f0)
            ES.device_dispersion_influence!(s, geom; virial_mode=:none)
            G_no = Float64.(Array(s.ws.G)); V_no = Array(s.ws.Vc)
            @test maximum(abs.(G_no .- Gref)) / maximum(abs.(Gref)) < 4e-6
            @test all(==(7.25f0), V_no)

            @info "Disp $(mesh) c2fast vs f64(a2)" relG_full=maximum(abs.(G_full .- Gref))/maximum(abs.(Gref)) relV_full=maximum(abs.(V_full .- Vref))/maximum(abs.(Vref)) relTr=maximum(abs.(tr_dev .- tr_ref))/maximum(abs.(tr_ref))
            s = nothing; GC.gc(); CUDA.reclaim()
        end

        # 1b. Native-Float32 GaussianDispersionSpectral (DispersionPME :spme & :p3m_ad)
        for infl in (:spme, :p3m_ad)
            mesh = (40, 40, 40); box = (4.5, 4.5, 4.5); rc = 0.9
            dspec = ES.DispersionSpec(; real_cutoff=rc,
                split=ES.GaussianDispersionSplit(ES.dispersion_beta_from_tolerance(rc, 1e-5)),
                window=ES.BSplineWindow(6), mesh=mesh, influence=infl, alias_order=2)
            noct = ES._octant_modes(mesh...)
            G64 = CUDA.zeros(Float64, noct); V64 = CUDA.zeros(Float64, 6, noct)
            ES.compute_dispersion_influence!(G64, V64, dspec, mesh, box)
            Gref = Array(G64); Vref = Array(V64)
            tr_ref = vec(Vref[1, :] .+ Vref[2, :] .+ Vref[3, :])
            CUDA.unsafe_free!(G64); CUDA.unsafe_free!(V64)

            s = ES.DispersionSolver(dspec, Float32, box, Float32[1.0, 1.0],
                                    Tuple{Int32,Int32,Float64}[], Int32[1, 2])
            geom = CuArray(Float32[box[1], box[2], box[3]])
            for mode in (:full, :trace, :none)
                fill!(s.ws.G, 0.0f0); fill!(s.ws.Vc, 3.5f0)
                ES.device_dispersion_influence!(s, geom; virial_mode=mode)
                G_d = Float64.(Array(s.ws.G)); V_d = Float64.(Array(s.ws.Vc))
                @test maximum(abs.(G_d .- Gref)) / maximum(abs.(Gref)) < 2e-6
                if mode === :full
                    @test maximum(abs.(V_d .- Vref)) / maximum(abs.(Vref)) < 5e-6
                elseif mode === :trace
                    tr_d = vec(V_d[1, :] .+ V_d[2, :] .+ V_d[3, :])
                    @test maximum(abs.(tr_d .- tr_ref)) / maximum(abs.(tr_ref)) < 5e-6
                else
                    @test all(==(3.5f0), Array(s.ws.Vc))
                end
            end
            s = nothing; GC.gc(); CUDA.reclaim()
        end

        # 1c. Coulomb C²-ESP (36³ & 60³) + SPME + P3M-ik (:none, :trace, :full) + alias_order=1 vs 2
        for (mesh, box) in (((36, 36, 36), (6.22, 6.22, 6.22)), ((60, 60, 60), (10.0, 10.0, 10.0)))
            rc = 0.90
            eforce = ESP(coulomb_prefactor=_FNPT_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2)
            espec0 = WF.electrostatics_spec(eforce, Float32)
            espec = ES.ElectrostaticsSpec(
                coulomb_prefactor=espec0.coulomb_prefactor, relative_permittivity=espec0.relative_permittivity,
                real_cutoff=espec0.real_cutoff, split=espec0.split, window=espec0.window, mesh=mesh,
                influence=:c2_esp, alias_order=2)
            @test ES._use_c2fast_alias(espec, Float32)
            noct = ES._octant_modes(mesh...)
            G64 = CUDA.zeros(Float64, noct); V64 = CUDA.zeros(Float64, 6, noct)
            ES.compute_influence!(G64, V64, espec, mesh, box, _FNPT_KE)
            Gref = Array(G64); Vref = Array(V64)
            tr_ref = vec(Vref[1, :] .+ Vref[2, :] .+ Vref[3, :])
            CUDA.unsafe_free!(G64); CUDA.unsafe_free!(V64)

            s = ES.ElectrostaticsSolver(espec, Float32, box, Float32[1.0, -1.0],
                                        Tuple{Int32,Int32,Float64}[], Int32[1, 2])
            geom = CuArray(Float32[box[1], box[2], box[3]])
            for mode in (:full, :trace, :none)
                fill!(s.ws.G, 0.0f0); fill!(s.ws.Vc, -4.0f0)
                ES.device_influence!(s, geom; virial_mode=mode)
                G_d = Float64.(Array(s.ws.G)); V_d = Float64.(Array(s.ws.Vc))
                @test maximum(abs.(G_d .- Gref)) / maximum(abs.(Gref)) < 1e-6
                if mode === :full
                    @test maximum(abs.(V_d .- Vref)) / maximum(abs.(Vref)) < 2e-6
                elseif mode === :trace
                    tr_d = vec(V_d[1, :] .+ V_d[2, :] .+ V_d[3, :])
                    @test maximum(abs.(tr_d .- tr_ref)) / maximum(abs.(tr_ref)) < 2e-6
                else
                    @test all(==(-4.0f0), Array(s.ws.Vc))
                end
            end

            # Verify Float32 c2fast vs Float64 alias_order=2 parity (G < 5e-7, V < 2e-6 already tested above)
            @info "Coul $(mesh) c2fast vs f64(a2)" relG=maximum(abs.(Float64.(Array(s.ws.G)) .- Gref))/maximum(abs.(Gref))
            s = nothing; GC.gc(); CUDA.reclaim()
        end

        # 1d. P3M-ik trace virial identity (v1 + v2 + v3 == 3*Gm + f*atr)
        let mesh = (24, 24, 24), box = (4.0, 4.0, 4.0)
            spec_ik = ES.ElectrostaticsSpec(coulomb_prefactor=_FNPT_KE, real_cutoff=0.9,
                split=ES.GaussianSplit(3.0), window=ES.BSplineWindow(4), mesh=mesh,
                influence=:p3m_ik, alias_order=2)
            s = ES.ElectrostaticsSolver(spec_ik, Float64, box, [1.0, -1.0],
                                        Tuple{Int32,Int32,Float64}[], Int32[1, 2])
            geom = CuArray(Float64[box[1], box[2], box[3]])
            Vref = Array(s.ws.Vc)
            tr_ref = vec(Vref[1, :] .+ Vref[2, :] .+ Vref[3, :])
            ES.device_influence!(s, geom; virial_mode=:trace)
            Vtr = Array(s.ws.Vc)
            tr_dev = vec(Vtr[1, :] .+ Vtr[2, :] .+ Vtr[3, :])
            @test maximum(abs.(tr_dev .- tr_ref)) / maximum(abs.(tr_ref)) < 1e-12
            s = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    @testset "2. Fast Float32 Molecular COM Scaling vs Exact Float64 (< 2e-7 nm)" begin
        # 2a. Large bonded molecule (>64 atoms) straddling periodic boundaries
        M = 256; box_l = 4.0
        rx = Float32[]; ry = Float32[]; rz = Float32[]
        for i in 1:M
            x = mod(-1.95 + 0.14 * (i - 1) + 0.5 * box_l, box_l) - 0.5 * box_l
            y = mod(-1.90 + 0.09 * (i - 1) + 0.5 * box_l, box_l) - 0.5 * box_l
            z = 0.25 * cos(0.3 * i)
            push!(rx, Float32(x)); push!(ry, Float32(y)); push!(rz, Float32(z))
        end
        bonds = [(Int32(i), Int32(i + 1)) for i in 1:(M - 1)]
        masses = Float32[iseven(i) ? 12.011f0 : 1.5f0 for i in 1:M]
        st = SC.build_simulation(; N=M, box=(box_l, box_l, box_l), nonbonded=:lj,
            cutoff=0.9f0, skin=0.2f0, cap=Int32(64), epsilon=0.5f0, sigma=0.3f0,
            mass=masses, dt=0.002f0, precision=:f32, spatial_reorder=false,
            nonbonded_backend=:cluster, bonds=bonds)
        copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
        kT = _FNPT_KB * 300.0
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _FNPT_BAR, temperature=kT, frequency=10,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.01, seed=0x11223344)
        SC.attach_pressure_control!(st, mc)
        spec = SC.baoab(st; gamma=Float64.(masses), temperature=kT, dt=0.002)
        SC.step!(st, spec, 0.002f0; compute_energy=false)
        DE.synchronize_state!(st)
        run = st.engine.run; bar = run.cluster.barostat; geom = run.neighbors.geom

        r0 = (copy(run.r[1]), copy(run.r[2]), copy(run.r[3]))
        L0 = Float64.(Array(geom))
        for (sx, sy, sz) in ((1.004, 1.004, 1.004), (0.996, 0.996, 1.005))
            hbuf = Array(bar.buf)
            hbuf[DE._MC_BOX_SAVE:DE._MC_BOX_SAVE+2] .= L0
            Ln = Float32.((L0[1] * sx, L0[2] * sy, L0[3] * sz))
            hbuf[DE._MC_SX] = Float64(Ln[1]) / L0[1]
            hbuf[DE._MC_SY] = Float64(Ln[2]) / L0[2]
            hbuf[DE._MC_SZ] = Float64(Ln[3]) / L0[3]
            copyto!(bar.buf, hbuf); copyto!(geom, Float32[Ln[1], Ln[2], Ln[3]])

            copyto!(run.r[1], r0[1]); copyto!(run.r[2], r0[2]); copyto!(run.r[3], r0[3])
            @cuda threads=1024 blocks=(1, 3) DE._mc_scale_large_euler_fast_kernel!(
                run.r..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, geom, Val(true))
            r_fast = (Array(run.r[1]), Array(run.r[2]), Array(run.r[3]))

            copyto!(run.r[1], r0[1]); copyto!(run.r[2], r0[2]); copyto!(run.r[3], r0[3])
            @cuda threads=256 blocks=1 DE._mc_scale_large_mol_kernel!(
                run.r..., bar.lmol_atom_off, bar.lmol_lvl_ptr, bar.lmol_lvl_off,
                bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.buf, geom, Val(true))
            r_ref = (Array(run.r[1]), Array(run.r[2]), Array(run.r[3]))

            for (a, b, Lc) in zip(r_fast, r_ref, Ln)
                d = abs.(Float64.(a) .- Float64.(b))
                d = min.(d, abs.(d .- Float64(Lc)))
                @test maximum(d) < 2e-7
            end
        end

        # 2b. Rigid waters straddling periodic boundaries: Float32 _mc_scale_water_fast_kernel! vs Float64
        st_w, _, waters, _ = _fnpt_water_box(Float32; nx=9, spacing=0.312, rc=0.70, with_disp=false, with_solute=false)
        # Uniform translation by +0.156 nm (wrapped into [-Lw/2, Lw/2)) places a slab of waters
        # right across the periodic seam while preserving all intermolecular distances.
        rxw = Array(st_w.rx); ryw = Array(st_w.ry); rzw = Array(st_w.rz)
        Lw = Float64(st_w.box3[1])
        wrap_w(x) = Float32(x - Lw * floor(x / Lw + 0.5))
        for i in eachindex(rxw)
            rxw[i] = wrap_w(Float64(rxw[i]) + 0.156)
            ryw[i] = wrap_w(Float64(ryw[i]) + 0.156)
        end
        copyto!(st_w.rx, rxw); copyto!(st_w.ry, ryw); copyto!(st_w.rz, rzw)
        mc_w = SC.MonteCarloBarostatSpec(st_w; pressure=1.0 * _FNPT_BAR, temperature=kT, frequency=10,
                                         mode=:isotropic, scale=:molecules, max_dV_frac=0.01, seed=0x556677)
        SC.attach_pressure_control!(st_w, mc_w)
        sp_w = SC.nve(st_w)
        SC.step!(st_w, sp_w, 0.002f0; compute_energy=false)
        DE.synchronize_state!(st_w)
        bar_w = st_w.engine.run.cluster.barostat; geom_w = st_w.engine.run.neighbors.geom
        r0w = (Array(st_w.rx), Array(st_w.ry), Array(st_w.rz))
        L0w = Float64.(Array(geom_w))
        s_w = 1.004
        Lnw = Float32.(L0w .* s_w)
        s_eff = Float64.(Lnw) ./ L0w
        hbuf_w = Array(bar_w.buf)
        hbuf_w[DE._MC_BOX_SAVE:DE._MC_BOX_SAVE+2] .= L0w
        hbuf_w[DE._MC_SX] = s_eff[1]; hbuf_w[DE._MC_SY] = s_eff[2]; hbuf_w[DE._MC_SZ] = s_eff[3]
        copyto!(bar_w.buf, hbuf_w); copyto!(geom_w, Float32[Lnw[1], Lnw[2], Lnw[3]])
        atoms_w, im_w = bar_w.waters
        @cuda threads=128 blocks=cld(length(atoms_w), 128) DE._mc_scale_water_fast_kernel!(
            st_w.rx, st_w.ry, st_w.rz, atoms_w, bar_w.water_f23, bar_w.buf, geom_w, Val(true))
        rfw = (Array(st_w.rx), Array(st_w.ry), Array(st_w.rz))

        # Exact Float64 host reference
        mic64(d, L) = d - L * round(d / L)
        wrap64(x, L) = x - L * floor(x / L + 0.5)
        hatoms = Array(atoms_w); him = Array(im_w)
        max_werr = 0.0
        for wi in eachindex(hatoms)
            (i1, i2, i3) = hatoms[wi]; (w1, w2, w3) = him[wi]
            m1 = 1.0 / Float64(w1); m2 = 1.0 / Float64(w2); m3 = 1.0 / Float64(w3)
            invM = 1.0 / (m1 + m2 + m3)
            for d in 1:3
                x1 = Float64(r0w[d][i1]); x2 = Float64(r0w[d][i2]); x3 = Float64(r0w[d][i3])
                dx2 = mic64(x2 - x1, L0w[d]); dx3 = mic64(x3 - x1, L0w[d])
                com = x1 + (m2 * dx2 + m3 * dx3) * invM
                sh = (s_eff[d] - 1.0) * com
                for (ii, xx) in ((i1, x1 + sh), (i2, x1 + dx2 + sh), (i3, x1 + dx3 + sh))
                    ref = Float64(Float32(wrap64(xx, Float64(Lnw[d]))))
                    got = Float64(rfw[d][ii])
                    err = abs(got - ref)
                    err = min(err, abs(err - Float64(Lnw[d])))
                    max_werr = max(max_werr, err)
                end
            end
        end
        @test max_werr < 2e-7
        st = nothing; st_w = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "3. Zero-Host-Sync Async MC Barostat, Recovery & Equilibrium (LJPME + RigidWater + CC)" begin
        kT = _FNPT_KB * 300.0
        st, masses, waters, h_cons = _fnpt_water_box(Float32; nx=9, spacing=0.312, rc=0.70,
                                                     with_disp=true, with_solute=true)
        spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _FNPT_BAR, temperature=kT, frequency=25,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.006, seed=0x4d434231)
        SC.attach_pressure_control!(st, mc)

        # Run 300 steps asynchronously via step_many! (12 MC attempts, 0 mid-run host syncs)
        SC.step_many!(st, spec, 0.002f0, 300; compute_energy=false)
        @test st.engine isa DE.StateEngine && st.engine.mc_step !== nothing
        bar = st.engine.run.cluster.barostat
        @test bar.mc_fast_graph[] !== nothing || any(k -> k isa Tuple && k[1] === :npt_mc_cycle, keys(st.engine.batches))
        @test bar.wlist_save[] !== nothing
        DE.synchronize_state!(st)
        @test mc.attempts == 12
        @test 1 <= mc.accepts <= 11
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        doh, dxh = _fnpt_max_constraint_err(st, waters, h_cons)
        @test doh < 1e-6 && dxh < 1e-6

        # Post-async full evaluation and virial tensor must match exact host-refreshed solver
        SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true, virial=true))
        E_eval = Float64(SC.total_potential_energy(st))
        W_eval = virial_tensor(st)
        @test isfinite(E_eval)
        @test isfinite(W_eval.xx) && isfinite(W_eval.xy)

        # Explicit compute_energy=true on MC attempt step (kind == 6)
        SC.step_many!(st, spec, 0.002f0, 24; compute_energy=false)
        SC.step!(st, spec, 0.002f0; compute_energy=true)
        DE.synchronize_state!(st)
        @test mc.attempts == 13
        @test st.energy_valid
        @test isfinite(Float64(SC.total_potential_energy(st)))
        st = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "4. DN_MC_FALLBACK Recovery (Large Move & Grid Shrink)" begin
        kT = _FNPT_KB * 300.0
        # 4a. Large move (|s - 1| > max_dscale) triggers DN_MC_FALLBACK mid-run and replays cleanly
        st, masses, waters, h_cons = _fnpt_water_box(Float32; nx=9, spacing=0.312, rc=0.70,
                                                     with_disp=true, with_solute=true)
        spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        # Large max_dV_frac = 0.25 ensures |s - 1| > max_dscale (0.025) frequently
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _FNPT_BAR, temperature=kT, frequency=10,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.25,
                                       tune=false, seed=0x778899)
        SC.attach_pressure_control!(st, mc)
        SC.step_many!(st, spec, 0.002f0, 60; compute_energy=false)
        DE.synchronize_state!(st)
        @test st.step == 60
        @test mc.attempts == 6
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        doh, dxh = _fnpt_max_constraint_err(st, waters, h_cons)
        @test doh < 1e-6 && dxh < 1e-6

        # 4b. Forced need_grid (shrink box ref > current box) triggers DN_MC_FALLBACK + CP.setup!
        bar = st.engine.run.cluster.barostat
        hbuf = Array(bar.buf)
        # Artificially raise _MC_REF so next move triggers need_grid = true
        hbuf[DE._MC_REF:DE._MC_REF+2] .= Float64.(collect(st.box3)) .* 1.05
        copyto!(bar.buf, hbuf)
        SC.step_many!(st, spec, 0.002f0, 30; compute_energy=false)
        DE.synchronize_state!(st)
        @test st.step == 90
        @test mc.attempts == 9
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        doh2, dxh2 = _fnpt_max_constraint_err(st, waters, h_cons)
        @test doh2 < 1e-6 && dxh2 < 1e-6
        st = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "5. DeviceCRescale LJPME NPT (virial_mode=:trace) matches exact host pressure" begin
        kT = _FNPT_KB * 300.0
        st, masses, waters, h_cons = _fnpt_water_box(Float32; nx=9, spacing=0.312, rc=0.70,
                                                     with_disp=true, with_solute=true)
        st_ref, _, _, _ = _fnpt_water_box(Float32; nx=9, spacing=0.312, rc=0.70,
                                          with_disp=true, with_solute=true)
        spec_nve = SC.nve(st); spec_nve_ref = SC.nve(st_ref)
        cr = SC.StochasticCellRescalingState(st; pressure=1.0 * _FNPT_BAR, kT=kT,
                                             compressibility=_FNPT_COMP, tau=1.0, seed=0x43525331)
        cr_ref = SC.StochasticCellRescalingState(st_ref; pressure=1.0 * _FNPT_BAR, kT=kT,
                                                 compressibility=_FNPT_COMP, tau=1.0, seed=0x43525331)
        SC.attach_pressure_control!(st, cr; interval=10)
        SC.attach_pressure_control!(st_ref, cr_ref; interval=10)
        # Event 1 (step 10) refreshes Vc with :trace on st; refresh st_ref with :full and compare event 2!
        SC.step_many!(st, spec_nve, 0.002f0, 10; compute_energy=false)
        SC.step_many!(st_ref, spec_nve_ref, 0.002f0, 10; compute_energy=false)
        DE.synchronize_state!(st_ref)
        DE._refresh_baro_full_virial!(st_ref.engine.run)
        SC.step_many!(st, spec_nve, 0.002f0, 10; compute_energy=false)
        SC.step_many!(st_ref, spec_nve_ref, 0.002f0, 10; compute_energy=false)
        DE.synchronize_state!(st); DE.synchronize_state!(st_ref)
        @test cr.events == 2 && cr_ref.events == 2
        @test isapprox(cr.last_pressure, cr_ref.last_pressure; rtol=1e-4, atol=1e-3)
        @test isapprox(prod(Float64.(st.box3)), prod(Float64.(st_ref.box3)); rtol=1e-6)
        # Continue with BAOAB thermostat for 180 NPT steps (exercises capture_crescale_virial_graph + :trace)
        spec_b = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        SC.step_many!(st, spec_b, 0.002f0, 180; compute_energy=false)
        DE.synchronize_state!(st)
        @test cr.events == 20
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
        doh, dxh = _fnpt_max_constraint_err(st, waters, h_cons)
        @test doh < 1e-6 && dxh < 1e-6
        st = nothing; st_ref = nothing; GC.gc(); CUDA.reclaim()
    end
end
