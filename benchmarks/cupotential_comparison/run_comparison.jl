# ==============================================================================
# Head-to-head: v0.7.0-style solvers vs the native C² solvers of feat/cupotential-native
#
#   legacy:  PME / C⁰ ESP (rc = 1.0, 0.7 nm) + truncated, potential-shifted LJ
#   new:     C² ESP + C² DispersionESP (rc = 0.70, 0.65 nm), Int64 fixed-point slot forces,
#            optionally a fused (q, √c6) mesh
#
# Every configuration is scored against one Float64 ground truth per workload: C⁰ ESP at
# tolerance 1e-9 plus DispersionESP at 1e-8 with rc = 1.2 nm (full periodic Coulomb and full
# periodic 1/r⁶ dispersion, LJ repulsion shifted at 1.2 nm).
#
# Usage (idle RTX 3090):
#   julia --project --startup-file=no benchmarks/cupotential_comparison/run_comparison.jl
#   PD_BENCH_QUICK=1 PD_BENCH_SUITES=spce_30k,nacl_10k julia --project ... run_comparison.jl
# ==============================================================================
using CUDA
using Printf
using LinearAlgebra
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics

CUDA.functional(true) || error("CUDA GPU required.")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "bench_common.jl"))
include(joinpath(@__DIR__, "workloads.jl"))
using .BenchCommon
using .BenchWorkloads

const ES = Electrostatics
const QUICK = get(ENV, "PD_BENCH_QUICK", "0") == "1"
const BENCH_STEPS = QUICK ? 400 : 2_000
const DRIFT_STEPS = QUICK ? 5_000 : 50_000
const SKIP_DRIFT = get(ENV, "PD_BENCH_SKIP_DRIFT", "0") == "1"
const BENCH_SKIN = parse(Float64, get(ENV, "PD_BENCH_SKIN", "0.20"))
const BENCH_INTERVALS = let s = strip(get(ENV, "PD_BENCH_INTERVALS", ""))
    isempty(s) ? nothing : Tuple(parse.(Int, split(s, ",")))
end
const OUT_DIR = joinpath(@__DIR__, "results")
mkpath(OUT_DIR)
const DT = 0.002

device_name = CUDA.name(CUDA.device())
println("=== ParticleDynamics comparison: legacy vs native C² solvers ===")
println("GPU: $(device_name) | Quick: $(QUICK) | skin=$(BENCH_SKIN) nm | list_intervals=$(BENCH_INTERVALS)")

coul(f) = ESP(; coulomb_prefactor=COULOMB_NM_KJMOL, f...)

function reference(maker; rc_ref=1.2)
    T = Float64
    es = electrostatics_spec(coul((real_cutoff=rc_ref, tolerance=1e-9)), T)
    ds = dispersion_spec(DispersionESP(real_cutoff=rc_ref, tolerance=1e-8), T)
    st, meta = maker(T; cutoff=rc_ref, electrostatics_spec=es, dispersion_spec=ds, vdw_modifier=:none)
    if !haskey(meta, :triples)
        minimize!(st; method=FIRE(dt_initial=1e-4, dt_max=1e-3),
                  max_iterations=QUICK ? 80 : 250, force_tolerance=50.0, max_displacement=0.01)
    else
        cs = csvr(st; temperature=meta.kBT, tau=0.05)
        for _ in 1:(QUICK ? 300 : 1_500)
            step!(st, cs, 0.001; compute_energy=false)
        end
    end
    E, F, W = BenchCommon.evaluate_snapshot(st)
    snap = (E=E, F=F, W=W, coords=(Array(st.rx), Array(st.ry), Array(st.rz)),
            vels=(Array(st.vx), Array(st.vy), Array(st.vz)), meta=meta)
    st = nothing; GC.gc(); CUDA.reclaim()
    return snap
end

function load_snapshot!(st::SimulationState{T}, snap) where {T}
    rx, ry, rz = snap.coords; vx, vy, vz = snap.vels
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(vx)); copyto!(st.vy, T.(vy)); copyto!(st.vz, T.(vz))
    if st.rigid_water !== nothing
        RW = ParticleDynamics.RigidWaterConstraints
        ws = st.rigid_water.workspace
        RW.constrain_velocities!(ws, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, RW._water_box(ws, st.box3))
    end
    SimulationCore.invalidate_forces!(st)
    return st
end

# (label, rc, builder(T, box) -> NamedTuple of maker keywords)
function configurations()
    legacy(es; rc) = (T, box) -> (cutoff=rc, vdw_modifier=:potential_shift, electrostatics_spec=electrostatics_spec(es, T))
    # tol: Coulomb tolerance; dtol: dispersion tolerance (its forces are ~1/50 of the Coulomb
    # forces in these systems, so a looser relative tolerance gives a comparable absolute error).
    # fused=:dispersion puts both on the finer dispersion mesh; fused=:coulomb puts the dispersion
    # on the Coulomb mesh and window (one mesh of the legacy size).
    function native(rc, tol; dtol=tol, fixed=true, fused=:none)
        return (T, box) -> begin
            d = DispersionESP(real_cutoff=rc, tolerance=dtol)
            e = coul((real_cutoff=rc, tolerance=tol, continuity=:c2))
            if fused === :dispersion
                mesh = ES.resolve_mesh(dispersion_spec(d, T), Float64.(box))
                d = DispersionESP(real_cutoff=rc, tolerance=dtol, mesh=mesh)
                e = coul((real_cutoff=rc, tolerance=tol, continuity=:c2, mesh=mesh))
            elseif fused === :coulomb
                es = electrostatics_spec(e, T)
                mesh = ES.resolve_mesh(es, Float64.(box))
                e = coul((real_cutoff=rc, tolerance=tol, continuity=:c2, mesh=mesh))
                d = DispersionESP(real_cutoff=rc, tolerance=dtol, mesh=mesh, order=es.window.order,
                                  window_shape=es.window.shape)
            end
            (cutoff=rc, vdw_modifier=:none, electrostatics_spec=electrostatics_spec(e, T),
             dispersion_spec=dispersion_spec(d, T), force_accumulation=fixed ? :fixed64 : :float32)
        end
    end
    return [
        ("legacy_PME_rc1.0", 1.0, legacy(PME(coulomb_prefactor=COULOMB_NM_KJMOL, real_cutoff=1.0,
                                             real_space_tolerance=1e-4, mesh_spacing=0.10, order=5); rc=1.0)),
        ("legacy_ESP_rc1.0", 1.0, legacy(coul((real_cutoff=1.0, tolerance=1e-4)); rc=1.0)),
        ("legacy_ESP_rc0.7", 0.7, legacy(coul((real_cutoff=0.7, tolerance=1e-4)); rc=0.7)),
        ("C2_ESP+DispESP_rc0.70_f32acc", 0.70, native(0.70, 1e-4; fixed=false)),
        ("C2_ESP+DispESP_rc0.70_fixed64", 0.70, native(0.70, 1e-4)),
        ("C2_ESP+DispESP_rc0.70_fused", 0.70, native(0.70, 1e-4; fused=:dispersion)),
        ("C2_ESP+DispESP_rc0.65_fixed64", 0.65, native(0.65, 1e-4)),
        ("C2_ESP+DispESP1e-3_rc0.70_coulmesh", 0.70, native(0.70, 1e-4; dtol=1e-3, fused=:coulomb)),
        ("C2_ESP+DispESP1e-3_rc0.65_coulmesh", 0.65, native(0.65, 1e-4; dtol=1e-3, fused=:coulomb)),
        ("C2_ESP+DispESP1e-3_rc0.60_coulmesh", 0.60, native(0.60, 1e-4; dtol=1e-3, fused=:coulomb)),
        ("C2_ESP3e-4+DispESP1e-3_rc0.65_coulmesh", 0.65, native(0.65, 3e-4; dtol=1e-3, fused=:coulomb)),
    ]
end
const CONFIG_FILTER = get(ENV, "PD_BENCH_CONFIGS", "")
selected_configs() = isempty(CONFIG_FILTER) ? configurations() :
    filter(c -> any(p -> occursin(p, c[1]), split(CONFIG_FILTER, ",")), configurations())

const ALL_SUITES = [
    (name="nacl_10k",    maker=(T; kw...) -> make_nacl_melt(T; ncell=11, skin=BENCH_SKIN, kw...)),
    (name="nacl_64k",    maker=(T; kw...) -> make_nacl_melt(T; ncell=20, skin=BENCH_SKIN, kw...)),
    (name="spce_30k",    maker=(T; kw...) -> make_spce_water(T; nx=22, ny=22, nz=21, skin=BENCH_SKIN, kw...)),
    (name="slab_15k",    maker=(T; kw...) -> make_spce_slab(T; nx=16, ny=16, nz_film=20, skin=BENCH_SKIN, kw...)),
    (name="spce_96k",    maker=(T; kw...) -> make_spce_water(T; nx=32, ny=32, nz=32, skin=BENCH_SKIN, kw...)),
    (name="polymer_32k", maker=(T; kw...) -> make_charged_polymer_melt(T; skin=BENCH_SKIN, kw...)),
]
selected = split(get(ENV, "PD_BENCH_SUITES", "nacl_10k,spce_30k,slab_15k"), ",")
suites = filter(s -> s.name in selected, ALL_SUITES)
precisions = get(ENV, "PD_BENCH_F64", "0") == "1" ? (Float32, Float64) : (Float32,)

tension(W, box) = box[3] * ((-W[3, 3] + 0.5 * (W[1, 1] + W[2, 2])) / (box[1] * box[2]))

results = NamedTuple[]
for suite in suites
    println("\n--- Float64 ground truth for $(suite.name) (C⁰ ESP 1e-9 + DispersionESP 1e-8, rc = 1.2 nm) ---")
    snap = reference(suite.maker)
    box = snap.meta.box
    for (label, rc, kwfn) in selected_configs(), T in precisions
        local st, meta
        try
            st, meta = suite.maker(T; kwfn(T, box)...)
            if BENCH_INTERVALS !== nothing
                set_nonbonded_backend!(st, :cluster; skin=BENCH_SKIN, prune_buffer=0.5 * BENCH_SKIN,
                                       list_intervals=BENCH_INTERVALS)
            end
        catch err
            @warn "configuration failed to build" suite.name label exception=(err, catch_backtrace())
            continue
        end
        load_snapshot!(st, snap)
        E, F, W = BenchCommon.evaluate_snapshot(st)
        ferr = relative_rms_error(F, snap.F)
        werr = relative_rms_error(W, snap.W)
        perr = abs(tr(W) - tr(snap.W)) / (3 * prod(box))       # configurational pressure error (kJ/mol/nm³)
        eerr = abs(E - snap.E) / length(snap.coords[1])           # energy error per particle (kJ/mol)
        dgam = abs(tension(W, box) - tension(snap.W, box))
        perf = measure_step_throughput(st, nve(st; dt=T(DT)), T(DT); warmup=QUICK ? 40 : 200,
                                       steps=BENCH_STEPS, dt_ps=DT)
        drift = (abs_drift_kBT_dof_ns=NaN, abs_drift_ci95_kBT_dof_ns=NaN)
        if !SKIP_DRIFT
            load_snapshot!(st, snap)
            drift = measure_nve_drift(st, T(DT); equil_steps=QUICK ? 200 : 1_000, prod_steps=DRIFT_STEPS,
                                      sample_every=QUICK ? 50 : 100, kBT=snap.meta.kBT, time_unit_ns=1e-3)
        end
        dmesh = st.dispersion === nothing ? "-" : join(ES.solver_mesh(st.dispersion), "x")
        row = (workload=suite.name, config=label, precision=string(T), cutoff_nm=rc,
               mesh=join(ES.solver_mesh(st.electrostatics), "x"), dispersion_mesh=dmesh,
               ms_per_step=perf.ms_per_step, ns_per_day=perf.ns_per_day,
               force_rel_rms=ferr, virial_rel_rms=werr, pressure_err=perr, energy_err_per_particle=eerr,
               slab_tension_err=dgam, abs_drift_kBT_dof_ns=drift.abs_drift_kBT_dof_ns,
               drift_ci95_kBT_dof_ns=drift.abs_drift_ci95_kBT_dof_ns)
        push!(results, row)
        @printf("  %-32s %-7s | %6.3f ms/step (%6.1f ns/d) | dF=%.2e dW=%.2e dP=%.2e dγ=%.2e | |drift|=%.2e\n",
                label, string(T), row.ms_per_step, row.ns_per_day, ferr, werr, perr, dgam,
                row.abs_drift_kBT_dof_ns)
        st = nothing; GC.gc(); CUDA.reclaim()
    end
    # incremental save
    write_csv_summary(joinpath(OUT_DIR, "comparison.csv"), results)
end

json_path = write_json(joinpath(OUT_DIR, "comparison.json"),
                       (gpu=device_name, version=string(pkgversion(ParticleDynamics)), quick=QUICK, rows=results))
csv_path = write_csv_summary(joinpath(OUT_DIR, "comparison.csv"), results)
println("\nSaved:\n  $(json_path)\n  $(csv_path)")
