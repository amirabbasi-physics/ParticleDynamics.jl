using Documenter
using ParticleDynamics

DocMeta.setdocmeta!(ParticleDynamics, :DocTestSetup, :(using ParticleDynamics); recursive=true)

makedocs(
    modules=[ParticleDynamics],
    sitename="ParticleDynamics",
    format=Documenter.HTML(prettyurls=get(ENV, "CI", nothing) == "true", edit_link=nothing,
                           repolink="https://github.com/amirabbasi-physics/ParticleDynamics.jl",
                           assets=["assets/site.css"], collapselevel=1),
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
