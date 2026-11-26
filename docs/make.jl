using Documenter
using ParticleDynamics

DocMeta.setdocmeta!(ParticleDynamics, :DocTestSetup, :(using ParticleDynamics); recursive=true)

makedocs(
    modules=[ParticleDynamics],
    sitename="ParticleDynamics",
    format=Documenter.HTML(prettyurls=get(ENV, "CI", nothing) == "true", edit_link=nothing,
                           repolink="https://github.com/amirabbasi-physics/ParticleDynamics.jl",
                           assets=["assets/site.css"], collapselevel=1,
                           search_size_threshold_warn=1_000_000),
    checkdocs=:exports,
    doctest=false,
    remotes=nothing,
    pages=[
        "Home" => "index.md",
        "Start here" => [
            "Your first simulation" => "quickstart.md",
            "Workflow overview" => "manual/workflow.md",
            "Examples" => "examples.md",
        ],
        "Tutorials" => [
            "Overview" => "tutorials/index.md",
            "T01: Lennard-Jones EOS & Transport" => "tutorials/T01_lj_eos_transport.md",
            "T02: Canonical Thermostat Accuracy" => "tutorials/T02_thermostat_accuracy.md",
            "T03: Jarzynski Free Energy & PMF" => "tutorials/T03_jarzynski_free_energy.md",
            "T04: Rigid Water (SPC/E vs TIP3P)" => "tutorials/T04_rigid_water_spce_tip3p.md",
            "T05: Yeh–Hummer 1/L Water Diffusion" => "tutorials/T05_yeh_hummer_diffusion.md",
            "T06: LJPME Liquid–Vapor Surface Tension" => "tutorials/T06_ljpme_surface_tension.md",
            "T07: Aqueous NaCl Electrolytes" => "tutorials/T07_nacl_electrolytes.md",
            "T08: DNA Manning Condensation" => "tutorials/T08_dna_manning_condensation.md",
            "T09: Slit Nanopore Confinement" => "tutorials/T09_slit_nanopore_confinement.md",
            "T10: 2D Melting & Hexatic Transition" => "tutorials/T10_2d_melting_hexatic.md",
            "T11: Active Matter & Two-T Mixtures" => "tutorials/T11_active_matter_twot.md",
            "T12: Entangled Polymer Melts" => "tutorials/T12_kremer_grest_polymers.md",
            "T13: Alanine Dipeptide 4 fs HMR" => "tutorials/T13_alanine_dipeptide_hmr.md",
            "T14: Bilayer LJPME & Solvated Helix" => "tutorials/T14_bilayer_protein_npt.md",
        ],
        "Build your simulation" => [
            "Initial configurations" => "manual/initialization.md",
            "Interactions" => "manual/forces.md",
            "Dynamics" => "manual/integrators.md",
            "Temperature control" => "manual/thermostats.md",
            "Particle groups" => "manual/groups_filters.md",
            "Electrostatics" => "manual/electrostatics.md",
            "Bonds, minimization & pressure" => "manual/bonded_minimization_npt.md",
        ],
        "Measure and save" => [
            "Observables" => "manual/observables.md",
            "Trajectories and tables" => "manual/io.md",
            "Continue a simulation" => "manual/restarts.md",
        ],
        "API Reference" => [
            "Workflow API" => "reference/workflow_api.md",
            "SimulationCore & Low-Level API" => "reference/simulation_core.md",
            "Potentials, MLIPs & Bonded Terms" => "reference/potentials_and_mlip.md",
            "Electrostatics, Dispersion & Pair Lists" => "reference/electrostatics_and_pairs.md",
            "Constraints, Minimization & Barostats" => "reference/constraints_and_barostats.md",
            "I/O & Initial Configurations" => "reference/io_and_init.md",
        ],
        "Developer Guide" => [
            "Architecture" => "developer/architecture.md",
            "Where to Touch" => "developer/where_to_touch.md",
            "CUDA Hygiene" => "developer/cuda_hygiene.md",
            "Testing & Benchmarking" => "developer/testing_and_benchmarking.md",
            "2D Parity Roadmap" => "developer/2d_roadmap.md",
        ],
    ],
)

# Local documentation validation only builds. CI retains the existing
# Documenter deployment policy (including its own branch/PR checks).
if get(ENV, "CI", "false") == "true"
    deploydocs(
        repo="github.com/amirabbasi-physics/ParticleDynamics.jl",
        devbranch="main",
    )
end
