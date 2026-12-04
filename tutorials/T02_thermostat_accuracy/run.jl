# Tutorial T02: Canonical Thermostat Accuracy (Configurational Timestep Bias & Effective Energy)
#
# Evaluates:
#   1. Leimkuhler & Matthews (2013), Appl. Math. Res. Express 2013:34 & J. Chem. Phys. 138:174102
#      — Configurational vs. kinetic timestep-bias sweep across BAOAB, BAOABFast, BAOA,
#        VelocityVerlet (GJF), half-step CSVR, and full-step NoseHooverChain on a dense 3D
#        anharmonic Lennard-Jones liquid (N = 512, rho* = 0.8, T* = 1.0, Float64), plus
#        independent Einstein frequency omega_E from <|F|^2> / (3 N m kT), BAOAB vs. BAOABFast
#        trajectory parity, on-the-fly dU/dq first-law balance, and high-friction stability audit.
#   2. Bussi, Donadio & Parrinello (2007), J. Chem. Phys. 126:014101
#      — Canonical kinetic energy distribution (mean and variance against Gamma(d/2, kT)
#        with d = kinetic_dof = 3N) and drift of effective energy H_tilde = E_tot + Q_to_bath
#        via BathExchangeObservable for CSVR and NoseHooverChain (:gromacs SY5 and :lammps MTTK),
#        benchmarked against a matched-dt microcanonical NVE baseline.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T02_thermostat_accuracy/run.jl
#   julia --project tutorials/T02_thermostat_accuracy/run.jl

using CUDA
using Printf
using Random
using Statistics
using ParticleDynamics

include(joinpath(@__DIR__, "..", "_common.jl"))

const FAST = tutorial_fast()
const OUT_DIR = tutorial_out_dir(@__DIR__)

const N_SIDE = 8
const N_PARTICLES = N_SIDE^3
const RHO_STAR = 0.8
const KT_TARGET = 1.0
const GAMMA_LJ = 1.0
const TAU_THERM = 0.5
const RCUT = 2.5
const RSWITCH = 2.0

function make_initial_lj_system(; n_side::Int=N_SIDE, rho::Float64=RHO_STAR,
                                kT::Float64=KT_TARGET, seed::Int=2026)
    N = n_side^3
    L = cbrt(N / rho)
    a = L / n_side
    rng = MersenneTwister(seed)
    pos = Vector{NTuple{3,Float64}}(undef, N)
    vel = Vector{NTuple{3,Float64}}(undef, N)
    idx = 0
    for ix in 0:(n_side - 1), iy in 0:(n_side - 1), iz in 0:(n_side - 1)
        idx += 1
        pos[idx] = (
            (ix + 0.5) * a - 0.5 * L,
            (iy + 0.5) * a - 0.5 * L,
            (iz + 0.5) * a - 0.5 * L,
        )
        vel[idx] = (randn(rng), randn(rng), randn(rng))
    end
    vx_m = mean(v[1] for v in vel)
    vy_m = mean(v[2] for v in vel)
    vz_m = mean(v[3] for v in vel)
    vel = [(v[1] - vx_m, v[2] - vy_m, v[3] - vz_m) for v in vel]
    ke = 0.5 * sum(v[1]^2 + v[2]^2 + v[3]^2 for v in vel)
    scale = sqrt((1.5 * N * kT) / ke)
    vel = [(v[1] * scale, v[2] * scale, v[3] * scale) for v in vel]
    return ParticleSystem(pos; box=PeriodicBox((L, L, L)), velocities=vel, masses=1.0)
end

function snapshot_system(sim)
    st = state(sim)
    ParticleDynamics.SimulationCore._engine_boundary!(st.engine, st)
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    vx = Array(st.vx); vy = Array(st.vy); vz = Array(st.vz)
    pos = [(rx[i], ry[i], rz[i]) for i in eachindex(rx)]
    vel = [(vx[i], vy[i], vz[i]) for i in eachindex(vx)]
    return ParticleSystem(pos; box=PeriodicBox(Tuple(st.box3)), velocities=vel, masses=1.0)
end

lj_force() = LennardJones(
    epsilon=1.0,
    sigma=1.0,
    cutoff=RCUT,
    vdw_modifier=:force_switch,
    switch_distance=RSWITCH,
    pairs=:neighborlist,
    neighborlist=CellList(buffer=0.4, capacity=128, rebuild_interval=10),
)

function build_integrator_for(sname::String, dt::Float64, allp::Group)
    if sname == "BAOAB"
        return Integrator(dt=dt, scheme=BAOAB(), forces=[lj_force()],
                          methods=[Langevin(allp; gamma=GAMMA_LJ, kT=KT_TARGET)])
    elseif sname == "BAOABFast"
        return Integrator(dt=dt, scheme=BAOABFast(), forces=[lj_force()],
                          methods=[Langevin(allp; gamma=GAMMA_LJ, kT=KT_TARGET)])
    elseif sname == "BAOA"
        return Integrator(dt=dt, scheme=BAOA(), forces=[lj_force()],
                          methods=[Langevin(allp; gamma=GAMMA_LJ, kT=KT_TARGET)])
    elseif sname == "VV_GJF"
        return Integrator(dt=dt, scheme=VelocityVerlet(), forces=[lj_force()],
                          methods=[Langevin(allp; gamma=GAMMA_LJ, kT=KT_TARGET)])
    elseif sname == "CSVR"
        return Integrator(dt=dt, forces=[lj_force()],
                          methods=[ConstantVolume(allp; thermostat=CSVR(kT=KT_TARGET, tau=TAU_THERM, interval=1, nstcomm=0))])
    elseif sname == "NHC_gromacs"
        return Integrator(dt=dt, forces=[lj_force()],
                          methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=KT_TARGET, tau=TAU_THERM,
                                                                                   chain_length=5, substeps=5,
                                                                                   propagator=:gromacs, nstcomm=0))])
    elseif sname == "NHC_lammps"
        return Integrator(dt=dt, forces=[lj_force()],
                          methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=KT_TARGET, tau=TAU_THERM,
                                                                                   chain_length=5, substeps=5,
                                                                                   propagator=:lammps, nstcomm=0))])
    else
        error("Unknown scheme name: $sname")
    end
end

function run_t02()
    t_wall0 = time()
    println("========================================================================")
    @printf("Tutorial T02: Canonical Thermostat Accuracy (FAST=%s, N=%d, rho*=%.2f, T*=%.2f)\n",
            string(FAST), N_PARTICLES, RHO_STAR, KT_TARGET)
    @printf("Output directory: %s\n", OUT_DIR)
    println("========================================================================")

    allp = Group(:all, AllSelection())

    # -------------------------------------------------------------------------
    # Stage 0: Melt & equilibrate common dense 3D LJ liquid starting state
    # -------------------------------------------------------------------------
    t0 = time()
    sys0 = make_initial_lj_system()
    melt_steps = FAST ? 500 : 8_000
    sim_eq = Simulation(
        sys0;
        groups=Groups(allp),
        precision=Float64,
        seed=1001,
        integrator=Integrator(
            dt=0.002,
            scheme=BAOAB(),
            forces=[lj_force()],
            methods=[Langevin(allp; gamma=2.0, kT=KT_TARGET)],
        ),
    )
    run!(sim_eq, Stage(:melt, steps=melt_steps; progress=false))
    sys_eq = snapshot_system(sim_eq)
    t_after_jit = time()
    @printf("[Stage 0] Equilibrated N=%d LJ liquid (%d steps) in %.2f s (includes JIT)\n",
            N_PARTICLES, melt_steps, t_after_jit - t0)

    # -------------------------------------------------------------------------
    # Experiment 1: BAOAB vs. BAOABFast Trajectory Parity & First-Law dU/dq Audit
    # -------------------------------------------------------------------------
    t1 = time()
    dt_par = 0.004
    n_par = 200
    every_par = 10

    function run_baoab_variant(scheme; steps::Int, every::Int, with_writer::Bool)
        thermo = ThermodynamicObservable(allp; name=:thermo)
        bath = BathExchangeObservable(name=:bath)
        writers = with_writer ? Writer[InMemoryWriter(
            every=every,
            write_start=false,
            observables=[
                thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
                bath => [:heat, :entropy],
            ],
        )] : Writer[]
        sim = Simulation(
            sys_eq;
            groups=Groups(allp),
            observables=[thermo, bath],
            writers=writers,
            precision=Float64,
            seed=7777,
            integrator=Integrator(
                dt=dt_par,
                scheme=scheme,
                forces=[lj_force()],
                methods=[Langevin(allp; gamma=GAMMA_LJ, kT=KT_TARGET)],
            ),
        )
        run!(sim, Stage(:parity, steps=steps; progress=false))
        st = state(sim)
        ParticleDynamics.SimulationCore._engine_boundary!(st.engine, st)
        data = with_writer ? recorded_data(writers[1]) : nothing
        return (
            data=data,
            rx=Array(st.rx), ry=Array(st.ry), rz=Array(st.rz),
            vx=Array(st.vx), vy=Array(st.vy), vz=Array(st.vz),
            dq=Array(st.dq), dU=Array(st.dU),
        )
    end

    # Raw un-flushed check (no writer flushing st.dq/st.dU) verifies direct GPU dU/dq tracking
    raw_baoab = run_baoab_variant(BAOAB(); steps=50, every=10, with_writer=false)
    raw_fast  = run_baoab_variant(BAOABFast(); steps=50, every=10, with_writer=false)

    # Paired trajectory + 1st-law check with InMemoryWriter
    n_firstlaw = FAST ? 200 : 2_000
    res_baoab = run_baoab_variant(BAOAB(); steps=n_par, every=every_par, with_writer=true)
    res_fast  = run_baoab_variant(BAOABFast(); steps=n_par, every=every_par, with_writer=true)
    max_dr = max(maximum(abs.(res_baoab.rx .- res_fast.rx)),
                 maximum(abs.(res_baoab.ry .- res_fast.ry)),
                 maximum(abs.(res_baoab.rz .- res_fast.rz)))
    max_dv = max(maximum(abs.(res_baoab.vx .- res_fast.vx)),
                 maximum(abs.(res_baoab.vy .- res_fast.vy)),
                 maximum(abs.(res_baoab.vz .- res_fast.vz)))

    res_fl = n_firstlaw == n_par ? res_baoab :
             run_baoab_variant(BAOAB(); steps=n_firstlaw, every=every_par, with_writer=true)
    d_fl = res_fl.data
    t_fl = d_fl.step .* dt_par
    etot_fl = d_fl.thermo.total_energy
    # Measure cumulative bath heat relative to frame 1 (t_1 = every_par * dt_par) so
    # Etot(t_k) - Etot(t_1) + Q_cum(t_1 -> t_k) = 0 by the stochastic first law.
    qcum_fl = cumsum(d_fl.bath.heat) .- d_fl.bath.heat[1]
    fl_bal = etot_fl .+ qcum_fl
    std_etot_fl = std(etot_fl)
    std_fl_bal = std(fl_bal)
    fl_ratio = std_etot_fl / max(std_fl_bal, 1e-15)

    write_csv(
        joinpath(OUT_DIR, "baoab_fast_parity.csv"),
        ["metric", "value"],
        [
            ["dt", @sprintf("%.6f", dt_par)],
            ["parity_steps", string(n_par)],
            ["max_dr", @sprintf("%.6e", max_dr)],
            ["max_dv", @sprintf("%.6e", max_dv)],
            ["baoab_raw_sum_abs_dq", @sprintf("%.6e", sum(abs, raw_baoab.dq))],
            ["baoab_raw_sum_abs_dU", @sprintf("%.6e", sum(abs, raw_baoab.dU))],
            ["fast_raw_sum_abs_dq", @sprintf("%.6e", sum(abs, raw_fast.dq))],
            ["fast_raw_sum_abs_dU", @sprintf("%.6e", sum(abs, raw_fast.dU))],
            ["baoab_writer_sum_abs_heat", @sprintf("%.6e", sum(abs, res_baoab.data.bath.heat))],
            ["fast_writer_sum_abs_heat", @sprintf("%.6e", sum(abs, res_fast.data.bath.heat))],
            ["firstlaw_steps", string(n_firstlaw)],
            ["firstlaw_std_Etot", @sprintf("%.8f", std_etot_fl)],
            ["firstlaw_std_Etot_plus_Q", @sprintf("%.8f", std_fl_bal)],
            ["firstlaw_suppression_ratio", @sprintf("%.4f", fl_ratio)],
            ["firstlaw_drift_per_N", @sprintf("%.6e", abs(fl_bal[end] - fl_bal[1]) / N_PARTICLES)],
        ],
    )
    write_csv(
        joinpath(OUT_DIR, "baoab_firstlaw_trace.csv"),
        ["step", "time", "total_energy", "heat_interval", "heat_cumulative", "etot_plus_qcum"],
        [
            [
                string(d_fl.step[k]),
                @sprintf("%.6f", t_fl[k]),
                @sprintf("%.8f", etot_fl[k]),
                @sprintf("%.8f", d_fl.bath.heat[k]),
                @sprintf("%.8f", qcum_fl[k]),
                @sprintf("%.8f", fl_bal[k]),
            ]
            for k in eachindex(d_fl.step)
        ],
    )
    @printf("[Exp 1] BAOAB vs BAOABFast parity: max|dr|=%.2e, max|dv|=%.2e, 1st-law ratio=%.1fx (%.2f s)\n",
            max_dr, max_dv, fl_ratio, time() - t1)

    # -------------------------------------------------------------------------
    # Experiment 2: Leimkuhler & Matthews (2013) Timestep-Bias Sweep
    # -------------------------------------------------------------------------
    t2 = time()
    dts_sweep = FAST ? [0.002, 0.010, 0.020] : [0.002, 0.006, 0.010, 0.014, 0.018, 0.020]
    schemes_sweep = ["BAOAB", "BAOABFast", "BAOA", "VV_GJF", "CSVR", "NHC_gromacs"]
    T_eq_sweep = FAST ? 1.0 : 12.0
    T_prod_sweep = FAST ? 4.0 : 240.0
    dt_samp_sweep = FAST ? 0.08 : 0.40

    sweep_rows = Vector{Vector{String}}()

    # Tight-timestep canonical reference (BAOAB at dt = 0.001) + independent Einstein frequency
    # omega_E^2 = <|F|^2> / (3 N m kT) from recorded forces (no circular fit to T_kin).
    begin
        dt_ref = 0.001
        n_eq_ref = FAST ? 400 : 12_000
        n_prod_ref = FAST ? 1_600 : 240_000
        every_ref = FAST ? 40 : 400
        thermo = ThermodynamicObservable(allp; name=:thermo)
        press = PressureObservable(name=:press)
        mem = InMemoryWriter(
            every=every_ref,
            fields=[:forces],
            observables=[
                thermo => [:temperature, :potential_energy, :virial],
                press => [:pressure, :volume],
            ],
        )
        sim_ref = Simulation(
            sys_eq;
            groups=Groups(allp),
            observables=[thermo, press],
            writers=[mem],
            precision=Float64,
            seed=2999,
            integrator=build_integrator_for("BAOAB", dt_ref, allp),
        )
        run!(sim_ref, Stage(:eq, steps=n_eq_ref; progress=false))
        empty!(mem)
        run!(sim_ref, Stage(:prod, steps=n_prod_ref; reset_observables=true, reset_step=0, progress=false))
        d = recorded_data(mem)
        V = d.press.volume[1]
        u_s = block_stats(d.thermo.potential_energy ./ N_PARTICLES; nblocks=8)
        w_s = block_stats(d.thermo.virial ./ (3.0 * V); nblocks=8)
        p_s = block_stats(d.press.pressure; nblocks=8)
        t_s = block_stats(d.thermo.temperature; nblocks=8)

        # Independent Einstein frequency via canonical force-variance / Hessian identity:
        #   omega_E^2 = <sum_i |F_i|^2> / (3 N m k_B T)   (with m = 1)
        Farr = d.forces   # N x 3 x nframes
        nf_ref = size(Farr, 3)
        w2_series = [sum(abs2, @view Farr[:, :, k]) / (3.0 * N_PARTICLES * KT_TARGET) for k in 1:nf_ref]
        w2_s = block_stats(w2_series; nblocks=8)
        omega_E_val = sqrt(max(w2_s.mean, 0.0))
        omega_E_sem = omega_E_val > 0.0 ? w2_s.sem / (2.0 * omega_E_val) : 0.0
        write_csv(
            joinpath(OUT_DIR, "einstein_frequency.csv"),
            ["metric", "value", "sem"],
            [
                ["omega_E_sq", @sprintf("%.8f", w2_s.mean), @sprintf("%.8f", w2_s.sem)],
                ["omega_E",    @sprintf("%.8f", omega_E_val), @sprintf("%.8f", omega_E_sem)],
            ],
        )

        push!(sweep_rows, [
            "REF_BAOAB", @sprintf("%.4f", dt_ref), string(length(d.step)),
            @sprintf("%.8f", u_s.mean), @sprintf("%.8f", u_s.sem),
            @sprintf("%.8f", w_s.mean), @sprintf("%.8f", w_s.sem),
            @sprintf("%.8f", p_s.mean), @sprintf("%.8f", p_s.sem),
            @sprintf("%.8f", t_s.mean), @sprintf("%.8f", t_s.sem),
        ])
        @printf("  REF_BAOAB   dt=%.4f | U/N=%10.6f ± %.6f | W/(3V)=%9.5f ± %.5f | P*=%9.5f ± %.5f | T=%.5f | omega_E=%.3f ± %.3f\n",
                dt_ref, u_s.mean, u_s.sem, w_s.mean, w_s.sem, p_s.mean, p_s.sem, t_s.mean, omega_E_val, omega_E_sem)
    end

    for (si, sname) in enumerate(schemes_sweep)
        for dt in dts_sweep
            n_eq = max(100, round(Int, T_eq_sweep / dt))
            n_prod = max(400, round(Int, T_prod_sweep / dt))
            every = max(1, round(Int, dt_samp_sweep / dt))
            thermo = ThermodynamicObservable(allp; name=:thermo)
            press = PressureObservable(name=:press)
            mem = InMemoryWriter(every=every, observables=[
                thermo => [:temperature, :potential_energy, :virial],
                press => [:pressure, :volume],
            ])
            sim = Simulation(
                sys_eq;
                groups=Groups(allp),
                observables=[thermo, press],
                writers=[mem],
                precision=Float64,
                seed=3000 + 100 * si + round(Int, 1000 * dt),
                integrator=build_integrator_for(sname, dt, allp),
            )
            run!(sim, Stage(:eq, steps=n_eq; progress=false))
            empty!(mem)
            run!(sim, Stage(:prod, steps=n_prod; reset_observables=true, reset_step=0, progress=false))
            d = recorded_data(mem)
            V = d.press.volume[1]
            u_s = block_stats(d.thermo.potential_energy ./ N_PARTICLES; nblocks=8)
            w_s = block_stats(d.thermo.virial ./ (3.0 * V); nblocks=8)
            p_s = block_stats(d.press.pressure; nblocks=8)
            t_s = block_stats(d.thermo.temperature; nblocks=8)
            push!(sweep_rows, [
                sname, @sprintf("%.4f", dt), string(length(d.step)),
                @sprintf("%.8f", u_s.mean), @sprintf("%.8f", u_s.sem),
                @sprintf("%.8f", w_s.mean), @sprintf("%.8f", w_s.sem),
                @sprintf("%.8f", p_s.mean), @sprintf("%.8f", p_s.sem),
                @sprintf("%.8f", t_s.mean), @sprintf("%.8f", t_s.sem),
            ])
            @printf("  %-11s dt=%.4f | U/N=%10.6f ± %.6f | W/(3V)=%9.5f ± %.5f | P*=%9.5f ± %.5f | T=%.5f\n",
                    sname, dt, u_s.mean, u_s.sem, w_s.mean, w_s.sem, p_s.mean, p_s.sem, t_s.mean)
        end
    end
    write_csv(
        joinpath(OUT_DIR, "dt_sweep.csv"),
        ["scheme", "dt", "nframes", "U_per_N", "U_per_N_sem",
         "W_per_3V", "W_per_3V_sem", "P_star", "P_star_sem", "T_kin", "T_kin_sem"],
        sweep_rows,
    )
    @printf("[Exp 2] Timestep sweep (%d runs) completed in %.2f s\n", length(sweep_rows), time() - t2)

    # -------------------------------------------------------------------------
    # Experiment 2B: High-Friction Overdamped Velocity-Damping Audit (BAOAB vs VV_GJF)
    # -------------------------------------------------------------------------
    t2b = time()
    hf_rows = Vector{Vector{String}}()
    dt_hf = 0.020
    n_hf_eq = FAST ? 100 : 500
    n_hf_frames = FAST ? 40 : 120
    for gamma_hf in (1.0, 150.0)
        for (sname, scheme) in (("BAOAB", BAOAB()), ("VV_GJF", VelocityVerlet()))
            mem_v = InMemoryWriter(every=1, fields=[:velocities])
            sim = Simulation(
                sys_eq;
                groups=Groups(allp),
                writers=[mem_v],
                precision=Float64,
                seed=8800 + round(Int, gamma_hf),
                integrator=Integrator(
                    dt=dt_hf,
                    scheme=scheme,
                    forces=[lj_force()],
                    methods=[Langevin(allp; gamma=gamma_hf, kT=KT_TARGET)],
                ),
            )
            run!(sim, Stage(:eq, steps=n_hf_eq; progress=false))
            empty!(mem_v)
            run!(sim, Stage(:prod, steps=n_hf_frames; progress=false))
            Varr = recorded_data(mem_v).velocities  # N x 3 x nframes
            nf = size(Varr, 3)
            c0 = mean(sum(Varr[:, :, k].^2) / N_PARTICLES for k in 1:nf)
            c1 = mean(sum(Varr[:, :, k] .* Varr[:, :, k + 1]) / N_PARTICLES for k in 1:(nf - 1))
            cv1 = c1 / c0
            q_hf = 0.5 * gamma_hf * dt_hf
            theory_damp = sname == "BAOAB" ? exp(-gamma_hf * dt_hf) : (1.0 - q_hf) / (1.0 + q_hf)
            push!(hf_rows, [
                sname, @sprintf("%.2f", gamma_hf), @sprintf("%.4f", dt_hf),
                @sprintf("%.6f", theory_damp), @sprintf("%.6f", cv1),
            ])
            @printf("  [High-Friction] %-7s gamma=%5.1f dt=%.3f | theory_damp=%+.4f | C_v(dt)/C_v(0)=%+.4f\n",
                    sname, gamma_hf, dt_hf, theory_damp, cv1)
        end
    end
    write_csv(
        joinpath(OUT_DIR, "high_friction_audit.csv"),
        ["scheme", "gamma", "dt", "theory_damping", "cv1_ratio"],
        hf_rows,
    )
    @printf("[Exp 2B] High-friction damping audit completed in %.2f s\n", time() - t2b)

    # -------------------------------------------------------------------------
    # Experiment 3: Bussi et al. (2007) — CSVR & NHC Canonical K Distribution & H_eff
    # -------------------------------------------------------------------------
    t3 = time()
    dt_can = 0.002
    n_eq_can = FAST ? 400 : 10_000
    n_prod_can = FAST ? 2_000 : 200_000
    every_can = FAST ? 20 : 100

    for (idx, (tname, fname)) in enumerate([
        ("CSVR", "trace_csvr.csv"),
        ("NHC_gromacs", "trace_nhc_gromacs.csv"),
        ("NHC_lammps", "trace_nhc_lammps.csv"),
    ])
        tc0 = time()
        thermo = ThermodynamicObservable(allp; name=:thermo)
        bath = BathExchangeObservable(name=:bath)
        press = PressureObservable(name=:press)
        mem = InMemoryWriter(
            every=every_can,
            observables=[
                thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy, :virial],
                bath => [:heat, :temperature_error, :extended_hamiltonian],
                press => [:pressure, :volume],
            ],
        )
        sim = Simulation(
            sys_eq;
            groups=Groups(allp),
            observables=[thermo, bath, press],
            writers=[mem],
            precision=Float64,
            seed=5000 + idx,
            integrator=build_integrator_for(tname, dt_can, allp),
        )
        run!(sim, Stage(:eq, steps=n_eq_can; progress=false))
        empty!(mem)
        run!(sim, Stage(:prod, steps=n_prod_can; reset_observables=true, reset_step=0, progress=false))
        d = recorded_data(mem)
        dof = kinetic_dof(state(sim))
        t_arr = d.step .* dt_can
        rows = [
            [
                string(d.step[k]),
                @sprintf("%.6f", t_arr[k]),
                @sprintf("%.8f", d.thermo.temperature[k]),
                @sprintf("%.8f", d.thermo.kinetic_energy[k]),
                @sprintf("%.8f", d.thermo.potential_energy[k]),
                @sprintf("%.8f", d.thermo.total_energy[k]),
                @sprintf("%.8f", d.press.pressure[k]),
                @sprintf("%.8f", d.bath.heat[k]),
                @sprintf("%.8f", d.bath.extended_hamiltonian[k]),
                string(dof),
            ]
            for k in eachindex(d.step)
        ]
        write_csv(
            joinpath(OUT_DIR, fname),
            ["step", "time", "temperature", "kinetic_energy", "potential_energy",
             "total_energy", "pressure", "heat", "extended_hamiltonian", "dof"],
            rows,
        )
        K = d.thermo.kinetic_energy
        k_ratio = mean(K) / (0.5 * dof * KT_TARGET)
        v_ratio = var(K) / (0.5 * dof * KT_TARGET^2)
        h_ratio = std(d.thermo.total_energy) / max(std(d.bath.extended_hamiltonian), 1e-15)
        @printf("  %-12s (%.2fs, %d frames, dof=%d) | <K>/K_can=%.5f | var(K)/var_can=%.4f | std(Etot)/std(Heff)=%.1fx\n",
                tname, time() - tc0, length(d.step), dof, k_ratio, v_ratio, h_ratio)
    end

    # Matched-dt NVE baseline (dt = 0.002) for benchmarking |dH_tilde/dt|/N drift directly
    begin
        tn0 = time()
        thermo = ThermodynamicObservable(allp; name=:thermo)
        mem_nve = InMemoryWriter(
            every=every_can,
            observables=[thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy]],
        )
        sim_nve = Simulation(
            sys_eq;
            groups=Groups(allp),
            observables=[thermo],
            writers=[mem_nve],
            precision=Float64,
            seed=5099,
            integrator=Integrator(dt=dt_can, scheme=VelocityVerlet(), forces=[lj_force()],
                                  methods=[ConstantVolume(allp)]),
        )
        run!(sim_nve, Stage(:eq_nve, steps=n_eq_can; progress=false))
        empty!(mem_nve)
        run!(sim_nve, Stage(:prod_nve, steps=n_prod_can; reset_observables=true, reset_step=0, progress=false))
        dn = recorded_data(mem_nve)
        t_nve = dn.step .* dt_can
        write_csv(
            joinpath(OUT_DIR, "trace_nve.csv"),
            ["step", "time", "temperature", "kinetic_energy", "potential_energy", "total_energy"],
            [
                [
                    string(dn.step[k]),
                    @sprintf("%.6f", t_nve[k]),
                    @sprintf("%.8f", dn.thermo.temperature[k]),
                    @sprintf("%.8f", dn.thermo.kinetic_energy[k]),
                    @sprintf("%.8f", dn.thermo.potential_energy[k]),
                    @sprintf("%.8f", dn.thermo.total_energy[k]),
                ]
                for k in eachindex(dn.step)
            ],
        )
        @printf("  %-12s (%.2fs, %d frames) | std(Etot)=%.6f (matched-dt NVE drift baseline)\n",
                "NVE_baseline", time() - tn0, length(dn.step), std(dn.thermo.total_energy))
    end
    @printf("[Exp 3] Canonical CSVR/NHC + NVE audit completed in %.2f s\n", time() - t3)

    total_wall = time() - t_wall0
    post_jit_wall = time() - t_after_jit
    println("========================================================================")
    @printf("T02 run.jl finished: total_wall=%.2f s (post-JIT compute=%.2f s)\n",
            total_wall, post_jit_wall)
    println("========================================================================")
end

run_t02()
