# Multi-subsystem GPU smoke driver for NVIDIA `compute-sanitizer`
# (`memcheck`, `racecheck`, `synccheck`, `initcheck`).
# Exercises: PBC wrap, 2D/3D ELL + spatial sorting + collisions + freeze,
# 3D ClusterPairs + Fixed64 + force_switch, typed bonded families,
# rigid water (SETTLE :df64/:f64 + RATTLE) + MonteCarloBarostat,
# general constraint clusters, dual-mesh ESP + DispersionESP (compact FFT),
# StochasticCellRescaling barostat, FIRE minimization, custom pair potential,
# and InMemoryWriter / GSDWriter.

using Random
using StaticArrays
using CUDA
using ParticleDynamics
using ParticleDynamics: SimulationCore, Definitions, BondedForces, Filters,
                        Electrostatics, Workflow

CUDA.allowscalar(false)

const SC = SimulationCore
const BF = BondedForces

function _lat3(N::Int, a::Float64)
    n = ceil(Int, cbrt(N))
    L = max(a * n, 6.0)
    pos = Matrix{Float64}(undef, N, 3)
    k = 0
    for iz in 0:(n - 1), iy in 0:(n - 1), ix in 0:(n - 1)
        k == N && break
        k += 1
        pos[k, 1] = -0.5 * L + (ix + 0.5) * (L / n)
        pos[k, 2] = -0.5 * L + (iy + 0.5) * (L / n)
        pos[k, 3] = -0.5 * L + (iz + 0.5) * (L / n)
    end
    return pos, (L, L, L)
end

function _want(k::Int)
    sel = strip(get(ENV, "PD_SAN_SEC", ""))
    isempty(sel) && return true
    return string(k) in split(sel, ",")
end

function run_sanitizer_smoke()
if _want(1)
println("[1/8] PBC wrap + 2D ELL + freeze + collisions + Brownian/NVE/BAOAB/CSVR/NHC"); flush(stdout)
begin
    rx = CuArray(Float32[-12.3, 0.5, 19.7, 5.0])
    ry = CuArray(Float32[11.2, -7.8, 0.0, -5.0])
    rz = CuArray(Float32[8.4, -9.1, 3.3, 4.0])
    Definitions.wrap_pbc2!(rx, ry, (10.0f0, 10.0f0))
    Definitions.wrap_pbc3!(rx, ry, rz, (10.0f0, 10.0f0, 8.0f0))

    st2 = build_simulation(; N=64, box=(12.0f0, 12.0f0), cutoff=2.4f0, skin=0.35f0,
                           cap=Int32(64), temperature=0.8f0, dt=0.002f0, precision=:f32,
                           spatial_reorder=true, reorder_interval=4, unwrapped_positions=true)
    hx2 = Float32[-6.0 + (ix + 0.5) * 1.5 for iy in 0:7 for ix in 0:7]
    hy2 = Float32[-6.0 + (iy + 0.5) * 1.5 for iy in 0:7 for ix in 0:7]
    copyto!(st2.rx, hx2); copyto!(st2.ry, hy2)
    copyto!(st2.rx_unwrap, hx2); copyto!(st2.ry_unwrap, hy2)
    copyto!(st2.typeid, Int32[1 + (i % 2) for i in 1:64])
    SC.NeighborLists.update_neighbors_inplace!(st2.nbh, st2.rx, st2.ry; box=st2.box2, step=st2.step)
    ParticleDynamics.enable_collision_counting!(st2; ntypes=2)
    Filters.freeze_particles!(st2; filter=Filters.Indices([1, 2, 3]), mode=:hold)
    sp2 = SC.baoab(st2; gamma=1.0f0, temperature=0.8f0, dt=st2.dt)
    SC.step_many!(st2, sp2, st2.dt, 8; compute_energy=false)
    SC.step!(st2, sp2, st2.dt; compute_energy=true)
    @assert all(isfinite, Array(st2.rx))
end
end

if _want(2)
println("[2/8] 3D ClusterPairs + Fixed64 + force_switch + typed bonded families + FIRE"); flush(stdout)
begin
    N = 64
    pos, box = _lat3(N, 1.45)
    # Give each 4-bead chain a non-collinear zigzag geometry so angles & dihedrals are well-conditioned
    for c in 0:7
        i0 = 4c + 1
        pos[i0 + 1, 2] += 0.35
        pos[i0 + 2, 3] += 0.35
        pos[i0 + 3, 2] -= 0.30
        pos[i0 + 3, 3] -= 0.25
    end
    st = build_simulation(; N, box=Float32.(box), cutoff=2.4f0, skin=0.35f0, cap=Int32(128),
                          epsilon=1.0f0, sigma=1.0f0, temperature=0.8f0, dt=0.002f0,
                          precision=:f32, nonbonded_backend=:cluster, force_accumulation=:fixed64,
                          vdw_modifier=:force_switch, vdw_switch_distance=2.0f0, spatial_reorder=false)
    copyto!(st.rx, Float32.(pos[:, 1])); copyto!(st.ry, Float32.(pos[:, 2])); copyto!(st.rz, Float32.(pos[:, 3]))
    invalidate_forces!(st)

    # 8 4-bead chains -> bonds, angles, dihedrals
    b_pairs = Tuple{Int,Int}[]; a_triples = NTuple{3,Int}[]; d_quads = NTuple{4,Int}[]
    for c in 0:7
        i0 = 4c + 1
        push!(b_pairs, (i0, i0 + 1), (i0 + 1, i0 + 2), (i0 + 2, i0 + 3))
        push!(a_triples, (i0, i0 + 1, i0 + 2), (i0 + 1, i0 + 2, i0 + 3))
        push!(d_quads, (i0, i0 + 1, i0 + 2, i0 + 3))
    end
    fb = BF.BondedFamily(BF.HarmonicBondKind(),
        BF.build_interaction_table(N, b_pairs, fill(1, length(b_pairs))),
        (CuArray(Float32[40.0]), CuArray(Float32[1.45])), Float32, 3; name=:hb)
    fa = BF.BondedFamily(BF.HarmonicAngleKind(),
        BF.build_interaction_table(N, a_triples, fill(1, length(a_triples))),
        (CuArray(Float32[15.0]), CuArray(Float32[2.0])), Float32, 3; name=:ha)
    fd = BF.BondedFamily(BF.RyckaertBellemansKind(),
        BF.build_interaction_table(N, d_quads, fill(1, length(d_quads))),
        ntuple(k -> CuArray(Float32[k == 1 ? 1.0 : 0.2]), 6), Float32, 3; name=:rb)
    SC.attach_bonded_terms!(st, BF.BondedTerms((fb, fa, fd), 3))

    res = SC.minimize!(st; method=SC.FIRE(dt_initial=0.002, dt_max=0.02),
                       force_tolerance=1e-2, max_displacement=0.05, max_iterations=10, max_evaluations=20)
    @assert isfinite(res.final_energy)
    sp = SC.baoab(st; gamma=1.0f0, temperature=0.8f0, dt=st.dt)
    SC.step_many!(st, sp, st.dt, 10; compute_energy=false)
    SC.step!(st, sp, st.dt; compute_energy=true)
    @assert all(isfinite, Array(st.rx))
end
end

if _want(3)
println("[3/8] Rigid water (SETTLE :df64 + RATTLE) + ClusterPairs + MonteCarloBarostat"); flush(stdout)
begin
    oh = 0.1; hh = 0.163298; n = 4; L = 2.2
    pos_w = Matrix{Float64}(undef, 3 * n^3, 3)
    types_w = Vector{Int32}(undef, 3 * n^3)
    triples = NTuple{3,Int}[]
    a = L / n
    half_hh = 0.5 * hh
    h_dy = sqrt(oh^2 - half_hh^2)
    idx = 0
    for iz in 0:(n - 1), iy in 0:(n - 1), ix in 0:(n - 1)
        ox = -0.5 * L + (ix + 0.5) * a
        oy = -0.5 * L + (iy + 0.5) * a
        oz = -0.5 * L + (iz + 0.5) * a
        o_i = idx + 1; h1_i = idx + 2; h2_i = idx + 3
        pos_w[o_i, :] = [ox, oy, oz]
        pos_w[h1_i, :] = [ox + half_hh, oy + h_dy, oz]
        pos_w[h2_i, :] = [ox - half_hh, oy + h_dy, oz]
        types_w[o_i] = 1; types_w[h1_i] = 2; types_w[h2_i] = 2
        push!(triples, (o_i, h1_i, h2_i))
        idx += 3
    end
    sys_w = ParticleSystem(pos_w; box=PeriodicBox((L, L, L)), types=[:O, :H],
                           typeids=types_w, masses=Dict(:O => 15.9994, :H => 1.008))
    allp = Group(:all, AllSelection())
    tbl_w = PairTable(sigma=[0.3166, 0.0], epsilon=[0.65, 0.0], cutoff=[0.75, 0.0], type_names=[:O, :H])
    sim_w = Simulation(sys_w; groups=Groups(allp), precision=Float32, seed=42,
        integrator=Integrator(
            dt=0.001, scheme=BAOABFast(),
            forces=[LennardJones(pair_table=tbl_w, pairs=:neighborlist,
                                 neighborlist=ClusterPairList(buffer=0.15))],
            methods=[Langevin(allp; gamma=1.0, kT=2.5)],
            constraints=[RigidWaterConstraint(triples; oh=oh, hh=hh)],
            barostat=MonteCarloBarostat(pressure=1.0, kT=2.5, interval=5,
                                        log_volume_step=0.015, seed=7, mode=:isotropic, scale=:molecules),
        ))
    run!(sim_w, Stage(:water_npt, steps=15; progress=false))
    @assert all(isfinite, Array(state(sim_w).rx))
end
end

if _want(4)
println("[4/8] General constraint clusters (SHAKE/RATTLE SMEM) + ClusterPairs"); flush(stdout)
begin
    rng = MersenneTwister(17)
    box = (4.8f0, 4.8f0, 4.8f0)
    pos_c = SVector{3,Float64}[]
    masses_c = Float64[]
    cons = Tuple{Int,Int,Float64}[]
    for m in 0:7
        cx = -1.8 + (m % 4) * 1.2
        cy = -0.8 + (m ÷ 4) * 1.6
        iC = length(pos_c) + 1
        push!(pos_c, SVector(cx, cy, 0.0)); push!(masses_c, 12.0)
        for (dx, dy, dz) in ((0.109, 0.0, 0.0), (-0.036, 0.103, 0.0), (-0.036, -0.051, 0.089))
            iH = length(pos_c) + 1
            push!(pos_c, SVector(cx + dx, cy + dy, dz)); push!(masses_c, 1.008)
            push!(cons, (iC, iH, sqrt(dx^2 + dy^2 + dz^2)))
        end
    end
    N = length(pos_c)
    st_c = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=0.75f0, skin=0.15f0, cap=Int32(128),
        epsilon=0.4f0, sigma=0.30f0, mass=Float32.(masses_c), dt=0.002f0, precision=:f32,
        spatial_reorder=false, nonbonded_backend=:cluster, force_accumulation=:fixed64)
    copyto!(st_c.rx, Float32[p[1] for p in pos_c])
    copyto!(st_c.ry, Float32[p[2] for p in pos_c])
    copyto!(st_c.rz, Float32[p[3] for p in pos_c])
    SC.attach_constraint_clusters!(st_c, cons; tolerance=1e-6, maxiter=80, project_initial=true)
    sp_c = SC.baoab(st_c; gamma=Float32.(masses_c), temperature=2.5f0, dt=0.002f0)
    SC.step_many!(st_c, sp_c, 0.002f0, 12; compute_energy=false)
    SC.step!(st_c, sp_c, 0.002f0; compute_energy=true)
    @assert all(isfinite, Array(st_c.rx))
end
end

if _want(5)
println("[5/8] Dual-mesh ESP + DispersionESP (compact FFT + SMEM gather/spread + virial)"); flush(stdout)
begin
    N = 128
    pos_e, box_e = _lat3(N, 0.55)
    rc = 0.9
    q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
    P = 6
    c1 = Workflow.c2_esp_window_shape(1e-4, P, Float32)
    mesh = (32, 32, 32)
    st_e = build_simulation(; N, box=Float32.(box_e), nonbonded=:lj, epsilon=0.65f0, sigma=0.3166f0,
                            cutoff=Float32(rc), skin=0.12f0, cap=Int32(128), precision=:f32,
                            spatial_reorder=false, nonbonded_backend=:cluster, charges=q, dt=0.002f0)
    copyto!(st_e.rx, Float32.(pos_e[:, 1]))
    copyto!(st_e.ry, Float32.(pos_e[:, 2]))
    copyto!(st_e.rz, Float32.(pos_e[:, 3]))
    sp_q = electrostatics_spec(ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=1e-4,
                                   continuity=:c2, order=P, window_shape=c1, mesh=mesh), Float32)
    sp_d = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4,
                                         order=P, window_shape=c1, mesh=mesh), Float32)
    attach_electrostatics!(st_e, sp_q)
    attach_dispersion!(st_e, sp_d)
    sp_int = SC.baoab(st_e; gamma=1.0f0, temperature=2.5f0, dt=0.002f0)
    SC.step_many!(st_e, sp_int, 0.002f0, 8; compute_energy=false)
    SC.step!(st_e, sp_int, 0.002f0; compute_energy=true)
    @assert isfinite(total_potential_energy(st_e))
    @assert isfinite(total_virial_trace(st_e))
end
end

if _want(6)
println("[6/8] PME (B-spline) + StochasticCellRescaling device barostat"); flush(stdout)
begin
    N = 128
    pos_p, box_p = _lat3(N, 0.55)
    q = [isodd(i) ? 0.35 : -0.35 for i in 1:N]
    allp = Group(:all, AllSelection())
    sys_p = ParticleSystem(pos_p; box=PeriodicBox(box_p), types=[:A], typeids=fill(Int32(1), N), charges=q)
    sim_p = Simulation(sys_p; groups=Groups(allp), precision=Float32, seed=99,
        integrator=Integrator(
            dt=0.001,
            forces=[
                LennardJones(sigma=0.31, epsilon=0.5, cutoff=0.9, pairs=:neighborlist,
                             neighborlist=ClusterPairList(buffer=0.15)),
                PME(coulomb_prefactor=138.935, real_cutoff=0.9, real_space_tolerance=1e-4, order=4, mesh=(24, 24, 24)),
            ],
            methods=[Langevin(allp; gamma=1.0, kT=2.0)],
            barostat=StochasticCellRescaling(pressure=1.0, kT=2.0, compressibility=0.1, tau=0.5, interval=5, seed=13),
        ))
    run!(sim_p, Stage(:pme_cr, steps=15; progress=false))
    @assert all(isfinite, Array(state(sim_p).rx))
end
end

if _want(7)
println("[7/8] Custom YukawaPotential + spatial reordering + InMemoryWriter + GSDWriter"); flush(stdout)
begin
    mktempdir() do tmp
        N = 64
        pos_y, box_y = _lat3(N, 1.5)
        st_y = build_simulation(; N, box=Float64.(box_y), cutoff=2.4, skin=0.3, cap=Int32(64),
                                temperature=0.8, dt=0.002, precision=:f64, nonbonded=:none,
                                spatial_reorder=true, reorder_interval=4, unwrapped_positions=true)
        copyto!(st_y.rx, pos_y[:, 1]); copyto!(st_y.ry, pos_y[:, 2]); copyto!(st_y.rz, pos_y[:, 3])
        q_y = [isodd(i) ? 1.0 : -1.0 for i in 1:N]
        attach_pair_potential!(st_y, YukawaPotential(; A=1.0, kappa=0.5, rcut=2.4, charges=q_y, T=Float64))
        allp = Group(:all, AllSelection())
        sys_y = ParticleSystem(pos_y; box=PeriodicBox(box_y), types=[:A], typeids=fill(Int32(1), N))
        imw = InMemoryWriter(every=4, fields=[:positions, :unwrapped_positions, :velocities, :forces, :energy, :virial])
        gsd = GSDWriter(joinpath(tmp, "san.gsd"); every=8, write_start=true, write_forces=true)
        sim_y = Simulation(sys_y; groups=Groups(allp), state=st_y, precision=Float64,
            integrator=Integrator(dt=0.002, methods=[ConstantVolume(allp)]),
            writers=[imw, gsd])
        run!(sim_y, 8)
        d = recorded_data(imw)
        @assert length(d.step) == 2 && all(isfinite, d.positions) && all(isfinite, d.virial)
    end
end
end

if _want(8)
println("[8/8] CSVR + NoseHooverChain + Brownian 3D"); flush(stdout)
begin
    N = 64
    pos_t, box_t = _lat3(N, 1.5)
    allp = Group(:all, AllSelection())
    lj = [LennardJones(sigma=1.0, epsilon=1.0, cutoff=2.2)]
    for m in (ConstantVolume(allp; thermostat=CSVR(kT=0.8, tau=0.1)),
              ConstantVolume(allp; thermostat=NoseHooverChain(kT=0.8, tau=0.2)),
              Brownian(allp; gamma=2.0, kT=0.8))
        sys_t = ParticleSystem(pos_t; box=PeriodicBox(box_t), types=[:A], typeids=fill(Int32(1), N))
        sim_t = Simulation(sys_t; groups=Groups(allp), precision=Float32,
                           integrator=Integrator(dt=0.001, forces=lj, methods=[m]))
        run!(sim_t, 6)
        @assert all(isfinite, Array(state(sim_t).rx))
    end
end
end

CUDA.synchronize()
println("ALL 8 SANITIZER SMOKE SUBSYSTEMS COMPLETED CLEANLY.")
return nothing
end

run_sanitizer_smoke()
