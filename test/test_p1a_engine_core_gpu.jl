module P1AEngineCoreGPUChecks

using Test
using CUDA
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, DeviceEngine, BondedForces, NeighborLists,
                        Electrostatics, Filters, Collisions, Definitions, Workflow

const SC = SimulationCore
const DE = DeviceEngine
const BF = BondedForces
const NL = NeighborLists
const ES = Electrostatics
const F  = Filters
const WF = Workflow

# Minimal external force provider (zero force / zero energy) for guard tests
struct ZeroExternalProvider <: SC.AbstractExternalPotential end
function SC.external_forces!(::ZeroExternalProvider, st::SC.SimulationState{T}, energy::Bool) where {T}
    fill!(st.fx, zero(T)); fill!(st.fy, zero(T))
    st.fz === nothing || fill!(st.fz, zero(T))
    if energy
        fill!(st.Epot, zero(T))
        fill!(st.virial_nonbonded, zero(T))
    end
    return nothing
end

function _lattice_coords(D::Int, N::Int, spacing::Real, ::Type{T}) where {T}
    m = ceil(Int, N^(1 / D))
    L = T(max(m * spacing, 10.0))
    pos = [Vector{T}(undef, N) for _ in 1:D]
    for i in 1:N
        c = i - 1
        for d in 1:D
            idx = mod(c ÷ m^(d - 1), m)
            pos[d][i] = T((idx + 0.5) * (Float64(L) / m) - 0.5 * Float64(L))
        end
    end
    return pos, L
end

function _place!(st, pos, vel)
    copyto!(st.rx, pos[1]); copyto!(st.ry, pos[2])
    length(pos) == 3 && copyto!(st.rz, pos[3])
    copyto!(st.vx, vel[1]); copyto!(st.vy, vel[2])
    length(vel) == 3 && copyto!(st.vz, vel[3])
    SC.invalidate_forces!(st)
    return st
end

function _simple_lj_state(::Type{T}=Float64; D::Int=3, N::Int=64, L=nothing, cutoff=T(2.5),
                          skin=T(0.3), dt=T(0.002), spatial_reorder::Bool=false,
                          reorder_interval::Int=1, nonbonded_backend::Symbol=:ell,
                          bonds=nothing, bonding=nothing, exclude_bonded_pairs::Bool=true,
                          charges=nothing, neighbor_cutoff=nothing, mass=T(1),
                          unwrapped_positions::Bool=false, seed::Int=101) where {T}
    rng = MersenneTwister(seed)
    pos, Ldef = _lattice_coords(D, N, 1.35, T)
    Luse = L === nothing ? Ldef : T(L)
    if L !== nothing
        s = Float64(Luse) / Float64(Ldef)
        for d in 1:D
            pos[d] .= T.(Float64.(pos[d]) .* s)
        end
    end
    vel = [T.(0.3 .* randn(rng, N)) for _ in 1:D]
    st = SC.build_simulation(; N, box=ntuple(_ -> Luse, D), cutoff=T(cutoff), skin=T(skin),
        cap=Int32(128), neigh_interval=5, epsilon=T(1), sigma=T(1), temperature=T(0),
        dt=T(dt), mass, precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder, reorder_interval, nonbonded_backend,
        bonds, bonding, exclude_bonded_pairs, charges, neighbor_cutoff,
        unwrapped_positions)
    return _place!(st, pos, vel)
end

function _rigid_water_state(::Type{T}=Float32; nw::Int=27, nsol::Int=0,
                            solute_masses=nothing, seed::Int=202) where {T}
    rng = MersenneTwister(seed)
    m = ceil(Int, (nw + nsol)^(1/3))
    a = 0.45
    L = T(max(m * a, 2.8))
    N = 3 * nw + nsol
    rx = zeros(T, N); ry = zeros(T, N); rz = zeros(T, N)
    vx = zeros(T, N); vy = zeros(T, N); vz = zeros(T, N)
    q  = zeros(T, N)
    ms = zeros(T, N)
    ty = fill(Int32(3), N)
    waters = NTuple{3,Int32}[]
    dOH = 0.1
    dHH = 0.1632993161855452
    hx = dOH * sqrt(1 - (dHH / (2 * dOH))^2)
    hy = 0.5 * dHH
    idx = 0
    for w in 1:nw
        ix = mod(w - 1, m); iy = mod((w - 1) ÷ m, m); iz = (w - 1) ÷ (m * m)
        ox = (ix + 0.5) * (Float64(L) / m) - 0.5 * Float64(L)
        oy = (iy + 0.5) * (Float64(L) / m) - 0.5 * Float64(L)
        oz = (iz + 0.5) * (Float64(L) / m) - 0.5 * Float64(L)
        o = idx + 1; h1 = idx + 2; h2 = idx + 3; idx += 3
        rx[o] = T(ox);      ry[o] = T(oy);      rz[o] = T(oz)
        rx[h1] = T(ox + hx); ry[h1] = T(oy + hy); rz[h1] = T(oz)
        rx[h2] = T(ox + hx); ry[h2] = T(oy - hy); rz[h2] = T(oz)
        q[o] = T(-0.8476); q[h1] = T(0.4238); q[h2] = T(0.4238)
        ms[o] = T(15.9994); ms[h1] = T(1.008); ms[h2] = T(1.008)
        ty[o] = Int32(1); ty[h1] = Int32(2); ty[h2] = Int32(2)
        v0 = 0.15 .* randn(rng, 3)
        for k in (o, h1, h2)
            vx[k] = T(v0[1]); vy[k] = T(v0[2]); vz[k] = T(v0[3])
        end
        push!(waters, (Int32(o), Int32(h1), Int32(h2)))
    end
    for s in 1:nsol
        k = idx + s
        c = nw + s - 1
        ix = mod(c, m); iy = mod(c ÷ m, m); iz = c ÷ (m * m)
        rx[k] = T((ix + 0.5) * (Float64(L) / m) - 0.5 * Float64(L))
        ry[k] = T((iy + 0.5) * (Float64(L) / m) - 0.5 * Float64(L))
        rz[k] = T((iz + 0.5) * (Float64(L) / m) - 0.5 * Float64(L))
        vx[k] = T(0.1 * randn(rng)); vy[k] = T(0.1 * randn(rng)); vz[k] = T(0.1 * randn(rng))
        q[k] = zero(T)
        ms[k] = solute_masses === nothing ? T(12.0) : T(solute_masses[s])
        ty[k] = Int32(3)
    end
    st = SC.build_simulation(; N, box=(L, L, L), cutoff=T(0.75), skin=T(0.15), cap=Int32(256),
        neigh_interval=10, epsilon=T(0.65), sigma=T(0.316), mass=ms, dt=T(0.001),
        precision=(T === Float64 ? :f64 : :f32), charges=q, spatial_reorder=false,
        nonbonded_backend=:cluster)
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
    copyto!(st.typeid, ty)
    # Type 1 = O (LJ), Type 2 = H (no LJ, avoids O-H 0.1 nm overlap), Type 3 = solute (LJ)
    sig = T[0.316 0.316 0.316; 0.316 0.316 0.316; 0.316 0.316 0.316]
    eps = T[0.65  0.0   0.55 ; 0.0   0.0   0.0  ; 0.55  0.0   0.50 ]
    rcm = fill(T(0.75), 3, 3)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.attach_rigid_water!(st, waters; oh=T(dOH), hh=T(dHH))
    SC.invalidate_forces!(st)
    return st, waters
end

function _simple_espec(rc::Float64=2.5; net_charge::Symbol=:error)
    return ES.ElectrostaticsSpec(
        coulomb_prefactor=1.0,
        real_cutoff=rc,
        split=ES.GaussianSplit(0.8),
        window=ES.BSplineWindow(4),
        mesh=(8, 8, 8),
        influence=:spme,
        net_charge=net_charge)
end

@testset "Phase 1A Engine Core GPU Fixes" begin

    @testset "1. step_many! with active Freeze & exact freeze_until expiry" begin
        for mode in (:hold, :spring)
            A = _simple_lj_state(Float64; N=64, seed=11)
            B = _simple_lj_state(Float64; N=64, seed=11)
            frozen = collect(1:4:64)
            kval = mode === :spring ? 25.0 : 0.0
            F.freeze_particles!(A; filter=F.Indices(frozen), mode, k=kval, steps=5)
            F.freeze_particles!(B; filter=F.Indices(frozen), mode, k=kval, steps=5)
            anchors = (Array(A.rx)[frozen], Array(A.ry)[frozen], Array(A.rz)[frozen])

            sa = SC.nve(A); sb = SC.nve(B)
            SC.step_many!(A, sa, A.dt, 5; compute_energy=false)
            for _ in 1:5
                SC.step!(B, sb, B.dt; compute_energy=false)
            end
            DE.synchronize_state!(A); DE.synchronize_state!(B)
            @test A.step == 5 && B.step == 5
            if mode === :hold
                @test Array(A.rx)[frozen] == anchors[1]
                @test Array(A.ry)[frozen] == anchors[2]
                @test Array(A.rz)[frozen] == anchors[3]
            end
            @test Array(A.rx) == Array(B.rx)
            @test Array(A.vx) == Array(B.vx)

            # Run across expiry boundary (steps 0 -> 12) in one step_many! call
            A2 = _simple_lj_state(Float64; N=64, seed=12)
            B2 = _simple_lj_state(Float64; N=64, seed=12)
            F.freeze_particles!(A2; filter=F.Indices(frozen), mode, k=kval, steps=5)
            F.freeze_particles!(B2; filter=F.Indices(frozen), mode, k=kval, steps=5)
            sa2 = SC.nve(A2); sb2 = SC.nve(B2)
            SC.step_many!(A2, sa2, A2.dt, 12; compute_energy=false)
            for _ in 1:12
                SC.step!(B2, sb2, B2.dt; compute_energy=false)
            end
            DE.synchronize_state!(A2); DE.synchronize_state!(B2)
            @test A2.step == 12
            @test A2.freeze_mode == SC.FREEZE_NONE && A2.freeze_until == -1
            @test !DE.has_feature(A2.engine.run, DE.FreezeFeature)
            @test Array(A2.rx) == Array(B2.rx)
            @test Array(A2.ry) == Array(B2.ry)
            @test Array(A2.rz) == Array(B2.rz)
            @test Array(A2.vx) == Array(B2.vx)
        end
    end

    @testset "2. unfreeze_particles! unlocks NPT barostats (:ell and :cluster)" begin
        for backend in (:ell, :cluster)
            st = _simple_lj_state(Float64; N=64, nonbonded_backend=backend, seed=21)
            F.freeze_particles!(st; filter=F.Indices([1, 2, 3]), mode=:hold)
            spec = SC.csvr(st; temperature=1.0, tau=0.2)
            SC.step!(st, spec, st.dt; compute_energy=false)
            F.unfreeze_particles!(st)
            @test st.freeze_mode == SC.FREEZE_NONE
            @test st.freeze_mask !== nothing  # mask array retained after unfreeze

            cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=1.0,
                compressibility=0.05, tau=1.0, seed=0x201)
            SC.attach_pressure_control!(st, cr; interval=2)
            @test DE.engine_supported(st, spec)
            for _ in 1:4
                SC.step!(st, spec, st.dt; compute_energy=false)
            end
            DE.synchronize_state!(st)
            @test st.step == 5
            @test all(isfinite, st.box3)

            SC.detach_pressure_control!(st)
            mc = SC.MonteCarloBarostatSpec(st; pressure=1.0, temperature=1.0,
                frequency=2, mode=:isotropic, scale=:atoms, max_dV_frac=0.01, seed=0x202)
            SC.attach_pressure_control!(st, mc)
            @test DE.engine_supported(st, spec)
            for _ in 1:4
                SC.step!(st, spec, st.dt; compute_energy=false)
            end
            DE.synchronize_state!(st)
            @test st.step == 9
            @test all(isfinite, st.box3)
        end
    end

    @testset "3. :cluster + Freeze + DeviceCRescale rejected cleanly" begin
        st = _simple_lj_state(Float64; N=64, nonbonded_backend=:cluster, seed=31)
        cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=1.0,
            compressibility=0.05, tau=1.0, seed=0x301)
        SC.attach_pressure_control!(st, cr; interval=2)
        F.freeze_particles!(st; filter=F.Indices([1, 2]), mode=:hold)
        spec = SC.csvr(st; temperature=1.0, tau=0.2)
        @test !DE.engine_supported(st, spec)
        r = DE.engine_unsupported_reason(st, spec)
        @test r !== nothing && occursin("freeze", lowercase(r))
        @test_throws ArgumentError SC.step!(st, spec, st.dt; compute_energy=false)
    end

    @testset "4. ExternalPotential + barostat rejection & attach guards" begin
        # ExternalPotential + DeviceCRescale must reject cleanly (no crash in Run.jl)
        st = _simple_lj_state(Float64; N=64, nonbonded_backend=:ell, seed=41)
        cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=1.0,
            compressibility=0.05, tau=1.0, seed=0x401)
        SC.attach_pressure_control!(st, cr; interval=2)
        SC.attach_external_potential!(st, ZeroExternalProvider())
        spec = SC.nve(st)
        @test !DE.engine_supported(st, spec)
        r = DE.engine_unsupported_reason(st, spec)
        @test r !== nothing && occursin("external", lowercase(r))
        @test_throws ArgumentError SC.step!(st, spec, st.dt; compute_energy=false)

        # ExternalPotential + MonteCarloBarostat must also reject cleanly
        SC.detach_external_potential!(st)
        SC.detach_pressure_control!(st)
        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0, temperature=1.0,
            frequency=2, mode=:isotropic, scale=:atoms, max_dV_frac=0.01, seed=0x402)
        SC.attach_pressure_control!(st, mc)
        SC.attach_external_potential!(st, ZeroExternalProvider())
        @test !DE.engine_supported(st, spec)
        @test_throws ArgumentError SC.step!(st, spec, st.dt; compute_energy=false)

        # attach_external_potential! rejects :cluster backend
        st_cl = _simple_lj_state(Float64; N=64, nonbonded_backend=:cluster, seed=42)
        @test_throws ErrorException SC.attach_external_potential!(st_cl, ZeroExternalProvider())

        # attach_external_potential! rejects rigid_water
        st_rw, _ = _rigid_water_state(Float32; nw=8, seed=43)
        SC.set_nonbonded_backend!(st_rw, :ell)
        @test_throws ErrorException SC.attach_external_potential!(st_rw, ZeroExternalProvider())

        # attach_external_potential! rejects constraint_clusters
        st_cc = _simple_lj_state(Float64; N=32, nonbonded_backend=:ell, seed=44)
        SC.attach_constraint_clusters!(st_cc, [(Int32(1), Int32(2), 1.0)]; project_initial=true)
        @test_throws ErrorException SC.attach_external_potential!(st_cc, ZeroExternalProvider())

        # attach_external_potential! rejects dispersion
        st_disp = _simple_lj_state(Float64; N=64, nonbonded_backend=:cluster, seed=45)
        dspec = WF.dispersion_spec(DispersionESP(real_cutoff=2.5, tolerance=1e-3, mesh=(8, 8, 8)), Float64)
        SC.attach_dispersion!(st_disp, dspec)
        @test_throws ErrorException SC.attach_external_potential!(st_disp, ZeroExternalProvider())
    end

    @testset "5. allpairs && DeviceCRescale rejected consistently in engine_supported" begin
        # L = 7.65, cutoff = 2.5, skin = 0.04 -> cell grid too tight, _ell_list_mode selects allpairs=true
        st = _simple_lj_state(Float64; N=32, L=7.65, cutoff=2.5, skin=0.04, nonbonded_backend=:ell, seed=51)
        @test first(DE._ell_list_mode(st)) == true
        cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=1.0,
            compressibility=0.05, tau=1.0, seed=0x501)
        SC.attach_pressure_control!(st, cr; interval=2)
        spec = SC.csvr(st; temperature=1.0, tau=0.2)
        @test !DE.engine_supported(st, spec)
        r = DE.engine_unsupported_reason(st, spec)
        @test r !== nothing && occursin("cell grid", lowercase(r))
        @test_throws ArgumentError SC.step!(st, spec, st.dt; compute_energy=false)
    end

    @testset "6. _dispose! cleans all owned GPU buffers across repeated capture/dispose cycles" begin
        # 6a. Ordering + BondFeature + NVE/BAOAB/CSVR/NHC cycles
        bonds = Tuple{Int32,Int32}[(Int32(2i - 1), Int32(2i)) for i in 1:16]
        st = _simple_lj_state(Float64; N=64, spatial_reorder=true, reorder_interval=1,
            bonds, bonding=harmonic_bond(k=50.0, r0=1.2), exclude_bonded_pairs=true, seed=61)
        specs = [
            SC.nve(st),
            SC.baoab(st; gamma=1.0, temperature=1.0),
            SC.csvr(st; temperature=1.0, tau=0.2),
            SC.nosehooverchain(st; temperature=1.0, tau=0.2),
        ]
        for cycle in 1:3
            for sp in specs
                SC.step!(st, sp, st.dt; compute_energy=(cycle == 1))
            end
            GC.gc(false)
        end
        DE.synchronize_state!(st)
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx))
        @test length(Array(st.tag)) == 64

        # 6b. ELL PME mesh (run.mesh.{order, sorder, xq}) capture/dispose cycles
        q = [isodd(i) ? 0.5 : -0.5 for i in 1:64]
        st_q = _simple_lj_state(Float64; N=64, charges=q, nonbonded_backend=:ell, seed=62)
        SC.attach_electrostatics!(st_q, _simple_espec(2.5))
        SC.set_nonbonded_backend!(st_q, :ell)
        for cycle in 1:3
            sp = isodd(cycle) ? SC.nve(st_q) : SC.baoab(st_q; gamma=1.0, temperature=1.0)
            SC.step!(st_q, sp, st_q.dt; compute_energy=true)
            GC.gc(false)
        end
        DE.synchronize_state!(st_q)
        @test all(isfinite, Array(st_q.rx))

        # 6c. OU noise feature capture/dispose cycles
        st_ou = _simple_lj_state(Float64; N=64, seed=63)
        sp_ou1 = SC.velocityverlet(st_ou; gamma=1.0, temperature=1.0, noise_corr_time=0.15, ou_scales=0.4, dt=st_ou.dt)
        sp_ou2 = SC.nve(st_ou)
        for _ in 1:3
            SC.step!(st_ou, sp_ou1, st_ou.dt; compute_energy=false)
            @test DE.has_feature(st_ou.engine.run, DE.OUFeature)
            SC.step!(st_ou, sp_ou2, st_ou.dt; compute_energy=false)
            GC.gc(false)
        end
        DE.synchronize_state!(st_ou)
        @test all(isfinite, Array(st_ou.rx))

        # 6d. Rigid water + constraint clusters + DeviceCRescale & DeviceMonteCarloBarostat cycles
        st_rw, _ = _rigid_water_state(Float32; nw=16, nsol=4, seed=64)
        # Place solute dimer (49, 50) at r0 = 0.35 > sigma = 0.316 with no steric overlap
        rx_rw = Array(st_rw.rx); ry_rw = Array(st_rw.ry); rz_rw = Array(st_rw.rz)
        rx_rw[49] = -0.2f0; ry_rw[49] = 1.25f0; rz_rw[49] = 1.25f0
        rx_rw[50] =  0.15f0; ry_rw[50] = 1.25f0; rz_rw[50] = 1.25f0
        copyto!(st_rw.rx, rx_rw); copyto!(st_rw.ry, ry_rw); copyto!(st_rw.rz, rz_rw)
        SC.attach_constraint_clusters!(st_rw, [(Int32(49), Int32(50), 0.35f0)]; project_initial=true)
        in_w_before = copy(Array(st_rw.rigid_water.in_water))
        in_c_before = copy(Array(st_rw.constraint_clusters.in_cluster))
        sp_baoab = SC.baoab(st_rw; gamma=1.0f0, temperature=1.0f0)
        for cycle in 1:3
            cr = SC.StochasticCellRescalingState(st_rw; pressure=0.05, kT=1.0,
                compressibility=0.01, tau=1.0, seed=UInt64(0x600 + cycle))
            SC.attach_pressure_control!(st_rw, cr; interval=2)
            for _ in 1:3; SC.step!(st_rw, sp_baoab, st_rw.dt; compute_energy=false); end
            SC.detach_pressure_control!(st_rw)
            mc = SC.MonteCarloBarostatSpec(st_rw; pressure=0.05, temperature=1.0,
                frequency=2, mode=:isotropic, scale=:molecules, max_dV_frac=0.01, seed=UInt64(0x610 + cycle))
            SC.attach_pressure_control!(st_rw, mc)
            for _ in 1:3; SC.step!(st_rw, sp_baoab, st_rw.dt; compute_energy=false); end
            SC.detach_pressure_control!(st_rw)
            GC.gc(false)
        end
        DE.synchronize_state!(st_rw)
        # State-owned masks must NEVER have been freed by _dispose!
        @test Array(st_rw.rigid_water.in_water) == in_w_before
        @test Array(st_rw.constraint_clusters.in_cluster) == in_c_before
        @test all(isfinite, Array(st_rw.rx))
    end

    @testset "7. _fingerprint & _spec_signature completeness + NHC rigid gate" begin
        q = [isodd(i) ? 0.5 : -0.5 for i in 1:64]
        st = _simple_lj_state(Float64; N=64, charges=q, nonbonded_backend=:cluster, seed=71)
        SC.attach_electrostatics!(st, _simple_espec(2.5; net_charge=:background))
        sp_c1 = SC.csvr(st; temperature=1.0, tau=0.2, interval=1)
        sp_c4 = SC.csvr(st; temperature=1.0, tau=0.2, interval=4)
        @test DE._fingerprint(st, st.dt, sp_c1) != DE._fingerprint(st, st.dt, sp_c4)

        fp1 = DE._fingerprint(st, st.dt, sp_c1)
        q2 = copy(q); q2[1] = 0.75
        SC.set_charges!(st, q2)
        fp2 = DE._fingerprint(st, st.dt, sp_c1)
        @test fp1 != fp2

        # NHC rigid gate matches hasfield(NHCData, :cdof)
        st_rw, _ = _rigid_water_state(Float32; nw=8, seed=72)
        sp_nhc = SC.nosehooverchain(st_rw; temperature=1.0f0, tau=0.2f0)
        @test DE._rigid_ok(st_rw, sp_nhc) == hasfield(DE.NHCData, :cdof)
    end

    @testset "8. _ell_charged_ok rejects exclude_bonded on charged bonded :ell" begin
        bonds = Tuple{Int32,Int32}[(Int32(2i - 1), Int32(2i)) for i in 1:16]
        q = [isodd(i) ? 0.5 : -0.5 for i in 1:64]
        st = _simple_lj_state(Float64; N=64, bonds, bonding=harmonic_bond(k=50.0, r0=1.2),
            exclude_bonded_pairs=true, charges=q, nonbonded_backend=:ell, seed=81)
        SC.attach_electrostatics!(st, _simple_espec(2.5))
        SC.set_nonbonded_backend!(st, :ell)
        spec = SC.nve(st)
        @test !DE._ell_charged_ok(st)
        @test !DE.engine_supported(st, spec)
        r = DE.engine_unsupported_reason(st, spec)
        @test r !== nothing && occursin("excluded bonds", lowercase(r))
        @test_throws ArgumentError SC.step!(st, spec, st.dt; compute_energy=false)

        # Without exclude_bonded, charged bonded :ell remains allowed
        st2 = _simple_lj_state(Float64; N=64, bonds, bonding=harmonic_bond(k=50.0, r0=1.2),
            exclude_bonded_pairs=false, charges=q, nonbonded_backend=:ell, seed=82)
        SC.attach_electrostatics!(st2, _simple_espec(2.5))
        SC.set_nonbonded_backend!(st2, :ell)
        @test DE._ell_charged_ok(st2)
        @test DE.engine_supported(st2, SC.nve(st2))
    end

    @testset "9. Unit-safe skin, SI-scale MC min_box_cutoff, and initial ELL wrap" begin
        # 9a. SI-scale (L = 1e-5 << additive 1e-4): multiplicative MC barostat min_box_cutoff
        L_si = 1.0e-5; rc_si = 2.0e-6; sk_si = 2.0e-7
        st_si = _simple_lj_state(Float64; N=32, L=L_si, cutoff=rc_si, skin=sk_si,
            dt=1e-12, nonbonded_backend=:cluster, seed=91)
        mc_si = SC.MonteCarloBarostatSpec(st_si; pressure=1e5, temperature=300.0,
            frequency=2, mode=:isotropic, scale=:atoms, max_dV_frac=0.01, seed=0x901)
        SC.attach_pressure_control!(st_si, mc_si)
        spec_si = SC.nve(st_si)
        SC.step!(st_si, spec_si, st_si.dt; compute_energy=false)
        DE.synchronize_state!(st_si)
        bar_si = st_si.engine.run.cluster.barostat
        @test bar_si isa DE.DeviceMonteCarloBarostat
        @test bar_si.min_box_cutoff < L_si
        @test bar_si.min_box_cutoff > 2.0 * rc_si

        # 9b. Custom wider user st.nbh.skin is respected (not shrunk to policy_skin)
        st_sk = _simple_lj_state(Float64; N=512, L=12.0, cutoff=2.5, skin=0.85,
            nonbonded_backend=:ell, seed=92)
        SC.step!(st_sk, SC.nve(st_sk), st_sk.dt; compute_energy=false)
        DE.synchronize_state!(st_sk)
        @test Float64(st_sk.engine.run.neighbors.list.skin) ≈ 0.85 atol=1e-6

        # 9c. Initial ELL wrap prevents 1-ulp < -L/2 DN_COORDINATE_ERROR
        st_w = _simple_lj_state(Float32; N=64, L=12.0f0, nonbonded_backend=:ell, seed=93)
        copyto!(view(st_w.rx, 1:1), Float32[prevfloat(-6.0f0)])
        SC.invalidate_forces!(st_w)
        SC.step!(st_w, SC.nve(st_w), st_w.dt; compute_energy=true)
        DE.synchronize_state!(st_w)
        @test all(isfinite, Array(st_w.rx))
        @test all(x -> -6.0f0 <= x <= 6.0f0, Array(st_w.rx))
    end

    @testset "10. Run.jl _enqueue_pair_force! uses run.model.rc2 (not nb.cutoff^2)" begin
        # Direct Run with nb.cutoff = 2.5 > sqrt(model.rc2) = 1.5, 2 particles at r = 2.0
        # Hits _lj3_ell_kernel_virial! (energy=true) and _lj3_ell_noE_kernel! (energy=false)
        r = (CuArray([-1.0, 1.0]), CuArray([0.0, 0.0]), CuArray([0.0, 0.0]))
        v = (CUDA.zeros(Float64, 2), CUDA.zeros(Float64, 2), CUDA.zeros(Float64, 2))
        box = (12.0, 12.0, 12.0)
        model = DE.UniformLJ{Float64}(1.0, 1.0, 1.5^2, 0.0)
        run = DE.Run(r, v, box; cutoff=2.5, skin=0.3, cap=32, dt=0.001, force_lanes=1, model)
        @test run.model isa DE.UniformLJ
        @test run.neighbors.list.cutoff == 2.5
        @test run.model.rc2 == 1.5^2
        # energy = true path (_lj3_ell_kernel_virial!)
        fill!(run.f[1], 99.0); fill!(run.energy, 99.0)
        DE._enqueue_pair_force!(run; energy=true)
        CUDA.synchronize()
        @test all(iszero, Array(run.f[1])) && all(iszero, Array(run.energy))
        # energy = false path (_lj3_ell_noE_kernel!)
        fill!(run.f[1], 99.0)
        DE._enqueue_pair_force!(run; energy=false)
        CUDA.synchronize()
        @test all(iszero, Array(run.f[1]))
    end

    @testset "11. Ordering.jl updates st.last_reorder_step" begin
        st = _simple_lj_state(Float64; N=128, spatial_reorder=true, reorder_interval=1, seed=111)
        @test st.last_reorder_step == -1
        spec = SC.nve(st)
        for _ in 1:10
            SC.step!(st, spec, st.dt; compute_energy=false)
        end
        DE.synchronize_state!(st)
        @test DE.ordering_status(st.engine.run).count >= 1
        @test st.last_reorder_step >= 0
    end

    @testset "12. BondFeature dynamic NPT box & Float32 periodic_delta precision" begin
        # 12a. Legacy Harmonic & FENE BondFeature read dynamic run.neighbors.geom (not frozen host box)
        for kind in (:harmonic, :fene)
            L0 = 10.0; L1 = 9.2
            bonds = Tuple{Int32,Int32}[(Int32(1), Int32(2))]
            bonding = kind === :harmonic ? harmonic_bond(k=40.0, r0=1.0) : fene_bond(k=30.0, r0=2.5)
            st = SC.build_simulation(; N=2, box=(L0, L0, L0), cutoff=1.0, skin=0.3, cap=Int32(16),
                neigh_interval=100, nonbonded=:none, temperature=0.0, dt=1e-9, mass=1.0,
                precision=:f64, spatial_reorder=false, bonds, bonding, exclude_bonded_pairs=true)
            copyto!(st.rx, [-4.2, 4.2]); copyto!(st.ry, [0.0, 0.0]); copyto!(st.rz, [0.0, 0.0])
            copyto!(st.vx, [0.0, 0.0]); copyto!(st.vy, [0.0, 0.0]); copyto!(st.vz, [0.0, 0.0])
            SC.invalidate_forces!(st)
            spec = SC.nve(st)
            SC.step!(st, spec, st.dt; compute_energy=true)
            DE.synchronize_state!(st)
            run = st.engine.run
            # Update device geom in-place (as DeviceCRescale does inside a captured graph)
            copyto!(run.neighbors.geom, [L1, L1, L1])
            fill!(run.f[1], 0.0); fill!(run.f[2], 0.0); fill!(run.f[3], 0.0); fill!(run.energy, 0.0)
            bf = run.features[findfirst(f -> f isa DE.BondFeature, run.features)]
            DE.after_force!(run, bf; energy=true, launch=true)
            CUDA.synchronize()
            dx_expected = -4.2 - 4.2 + L1  # +0.8
            r_expected = abs(dx_expected)
            if kind === :harmonic
                fx1_expected = -40.0 * (r_expected - 1.0) / r_expected * dx_expected
                E_expected = 0.5 * 40.0 * (r_expected - 1.0)^2
            else
                R02 = 2.5^2
                denom = (R02 - r_expected^2) / R02
                fx1_expected = -30.0 / denom * dx_expected
                E_expected = -0.5 * 30.0 * R02 * log(denom)
            end
            @test isapprox(Array(run.f[1])[1], fx1_expected; rtol=1e-12)
            @test isapprox(sum(Array(run.energy)), E_expected; rtol=1e-12)
        end

        # 12b. Float32 periodic_delta precision across ±L/2 for legacy & typed bonds
        L32 = 100.0f0; half32 = 50.0f0
        x1 = Float32(-half32 + 0.00123f0)
        x2 = Float32( half32 - 0.00177f0)
        dx_exact = (Float64(x1) - Float64(x2)) + Float64(L32)
        rx = CuArray(Float32[x1, x2]); ry = CuArray(Float32[0.0f0, 0.0f0]); rz = CuArray(Float32[0.0f0, 0.0f0])
        fx = CUDA.zeros(Float32, 2); fy = CUDA.zeros(Float32, 2); fz = CUDA.zeros(Float32, 2)
        E  = CUDA.zeros(Float32, 2)
        bl = BF.build_bondlist(2, [(Int32(1), Int32(2))])
        hp = Definitions.HarmonicBondParams{Float32}(100.0f0, 0.002f0)
        BF.harmonic_forces_soa!(rx, ry, rz, fx, fy, fz, E, bl, (L32, L32, L32), hp)
        f1_ref = -100.0 * (abs(dx_exact) - 0.002) / abs(dx_exact) * dx_exact
        @test isapprox(Float64(Array(fx)[1]), f1_ref; rtol=1e-4)

        # Typed bonded family (direct=true and direct=false) across ±L/2
        tbl = BF.build_interaction_table(2, [(Int32(1), Int32(2))], [1])
        fam = BF.BondedFamily(BF.HarmonicBondKind(), tbl,
            (CuArray(Float32[100.0f0]), CuArray(Float32[0.002f0])), Float32, 3; name=:hb)
        terms = BF.BondedTerms((fam,), 3)
        for direct in (true, false)
            fill!(fx, 0f0); fill!(fy, 0f0); fill!(fz, 0f0); fill!(E, 0f0)
            V = CUDA.zeros(Float32, 2, 6)
            BF.evaluate_bonded!(terms, rx, ry, rz, (L32, L32, L32), fx, fy, fz, E, V, true; direct)
            @test isapprox(Float64(Array(fx)[1]), f1_ref; rtol=1e-4)
        end
    end

    @testset "13. CollisionCounting excludes bonded pairs (2D/3D, uniform/pair, sorted/unsorted)" begin
        for D in (2, 3), pair_cutoffs in (false, true), spatial_reorder in (false, true), excl in (true, false)
            bonds = Tuple{Int32,Int32}[(Int32(1), Int32(2))]
            st = SC.build_simulation(; N=4, box=ntuple(_ -> 16.0, D), cutoff=1.2, skin=0.6,
                cap=Int32(16), neigh_interval=1, epsilon=0.0, sigma=1.0, nonbonded=:lj,
                temperature=0.0, dt=0.05, mass=1.0, precision=:f64,
                spatial_reorder, reorder_interval=1,
                bonds, bonding=harmonic_bond(k=0.0, r0=1.0), exclude_bonded_pairs=excl)
            copyto!(st.typeid, Int32[1, 1, 1, 1])
            rx = [-4.0, -2.4, 2.0, 3.6]
            ry = [0.0, 0.0, 0.0, 0.0]
            vx = [0.8, -0.8, 0.8, -0.8]
            vy = [0.0, 0.0, 0.0, 0.0]
            copyto!(st.rx, rx); copyto!(st.ry, ry)
            copyto!(st.vx, vx); copyto!(st.vy, vy)
            if D == 3
                copyto!(st.rz, zeros(4)); copyto!(st.vz, zeros(4))
            end
            SC.invalidate_forces!(st)
            coords = D == 3 ? (st.rx, st.ry, st.rz) : (st.rx, st.ry)
            box = D == 3 ? st.box3 : st.box2
            NL.update_neighbors_inplace!(st.nbh, coords...; box=box, step=0)
            ParticleDynamics.enable_collision_counting!(st; ntypes=1)
            pair_cutoffs && ParticleDynamics.set_collision_pair_cutoffs!(st, fill(1.2, 1, 1))
            spec = SC.nve(st)
            for _ in 1:10
                SC.step!(st, spec, st.dt; compute_energy=false)
            end
            DE.synchronize_state!(st)
            cnt = Int(ParticleDynamics.collisions_read_counts!(st)[1, 1])
            expected = excl ? 1 : 2
            @test cnt == expected
        end
    end

    @testset "14. WaterFastPath: guarded CSVR side-bath recovery & zero-mass virtual solute" begin
        # 14a. Guarded enqueue_rw_bath! under multi-step batch capacity overflow recovery
        st, _ = _rigid_water_state(Float32; nw=27, nsol=0, seed=141)
        spec = SC.csvr(st; temperature=1.0f0, tau=0.1f0)
        SC.step!(st, spec, st.dt; compute_energy=true)
        DE.synchronize_state!(st)
        @test DE.rw_fast_path(st.engine.run)
        DE.tighten_cluster_capacity!(st)
        SC.step_many!(st, spec, st.dt, 8; compute_energy=false)
        DE.synchronize_state!(st)
        @test st.engine.recoveries >= 1
        @test Int(only(Array(st.engine.run.thermostat.nacc))) == 0
        sc_val = only(Array(st.engine.run.thermostat.scale))
        @test isfinite(sc_val) && sc_val > 0
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx))

        # 14b. Zero-mass virtual/dummy solute site (solute_imass == 0) produces Ekin = 0 (never NaN)
        for T in (Float32, Float64), kind in (:csvr, :baoab)
            st_v, _ = _rigid_water_state(T; nw=16, nsol=2, solute_masses=[12.0, 1.0], seed=142)
            spec_v = kind === :csvr ? SC.csvr(st_v; temperature=T(1.0), tau=T(0.2)) :
                                      SC.baoab(st_v; gamma=T(1.0), temperature=T(1.0))
            SC.step!(st_v, spec_v, st_v.dt; compute_energy=true)
            DE.synchronize_state!(st_v)
            run_v = st_v.engine.run
            @test DE.rw_fast_path(run_v)
            # Zero out solute_imass on the dummy solute site (atom 50 = solute index 2) and
            # step via the captured graphs / fast-path kernels directly (no NaN from 0.5/imj).
            rw_f = DE._rw_feature(run_v)
            copyto!(view(rw_f.solute_imass, 2:2), T[zero(T)])
            # Give atom 50 a nonzero velocity so 0.5/0 * v^2 would produce Inf/NaN without the fix
            copyto!(view(st_v.vx, 50:50), T[T(1.5)])
            DE.enqueue_rw_drift!(run_v; bath=true)
            DE.enqueue_rw_kick!(run_v; write_ekin=true)
            CUDA.synchronize()
            ek = Array(st_v.Ekin)
            @test all(isfinite, ek)
            @test ek[50] == zero(T)
            if kind === :csvr
                @test isfinite(only(Array(run_v.thermostat.kfull)))
            end
        end
    end

end # testset

end # module
