# Kernel-time breakdown of one configuration (CUPTI via CUDA.@profile).
#   PD_PROFILE_CONFIG=legacy|native  julia --project benchmarks/cupotential_comparison/profile_step.jl
using CUDA, ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics
include(joinpath(@__DIR__, "bench_common.jl"))
include(joinpath(@__DIR__, "workloads.jl"))
using .BenchWorkloads
const ES = Electrostatics
T = Float32
which = get(ENV, "PD_PROFILE_CONFIG", "native")
coul(f) = ESP(; coulomb_prefactor=COULOMB_NM_KJMOL, f...)
box = (22 * 0.3104, 22 * 0.3104, 21 * 0.3104)
kw = if which == "legacy"
    (cutoff=1.0, vdw_modifier=:potential_shift,
     electrostatics_spec=electrostatics_spec(PME(coulomb_prefactor=COULOMB_NM_KJMOL, real_cutoff=1.0,
                                                 real_space_tolerance=1e-4, mesh_spacing=0.10, order=5), T))
elseif which == "legacy_esp07"
    (cutoff=0.7, vdw_modifier=:potential_shift, electrostatics_spec=electrostatics_spec(coul((real_cutoff=0.7, tolerance=1e-4)), T))
else
    rc = 0.7
    es = electrostatics_spec(coul((real_cutoff=rc, tolerance=1e-4, continuity=:c2)), T)
    mesh = ES.resolve_mesh(es, Float64.(box))
    es = electrostatics_spec(coul((real_cutoff=rc, tolerance=1e-4, continuity=:c2, mesh=mesh)), T)
    ds = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=mesh, order=es.window.order,
                                       window_shape=es.window.shape), T)
    (cutoff=rc, vdw_modifier=:none, electrostatics_spec=es, dispersion_spec=ds, force_accumulation=:fixed64)
end
st, meta = make_spce_water(T; nx=22, ny=22, nz=21, kw...)
spec = nve(st; dt=T(0.002))
for _ in 1:300; step!(st, spec, T(0.002); compute_energy=false); end
CUDA.synchronize()
println("config = $which, mesh = ", ES.solver_mesh(st.electrostatics),
        st.dispersion === nothing ? "" : " dispersion mesh = $(ES.solver_mesh(st.dispersion))")
t = CUDA.@elapsed for _ in 1:500; step!(st, spec, T(0.002); compute_energy=false); end
println("ms/step = ", 1000t / 500)
show(stdout, CUDA.@profile(trace=false, for _ in 1:200; step!(st, spec, T(0.002); compute_energy=false); end))
println()
