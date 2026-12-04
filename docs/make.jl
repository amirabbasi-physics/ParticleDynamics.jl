using Documenter
using DocumenterVitepress
using ParticleDynamics

DocMeta.setdocmeta!(ParticleDynamics, :DocTestSetup, :(using ParticleDynamics); recursive=true)

const DOCS_REPO = "github.com/amirabbasi-physics/ParticleDynamics.jl"
const IS_CI = get(ENV, "CI", "false") == "true"
const IS_PR = get(ENV, "GITHUB_EVENT_NAME", "") == "pull_request"

# Single-version root deployment at https://amirabbasi-physics.github.io/ParticleDynamics.jl/
# (no /dev subpath on main pushes or v* tags; PR previews still build under previews/PR<N>/).
root_deploy_decision = if IS_CI && !IS_PR
    Documenter.DeployDecision(;
        all_ok=true,
        branch="gh-pages",
        is_preview=false,
        repo=DOCS_REPO,
        subfolder="",
    )
else
    nothing
end

makedocs(
    modules=[ParticleDynamics],
    authors="Amir Abbasi",
    sitename="ParticleDynamics",
    format=DocumenterVitepress.MarkdownVitepress(
        repo=DOCS_REPO,
        devbranch="main",
        devurl="",
        deploy_decision=root_deploy_decision,
        description="GPU-native molecular dynamics in pure Julia: atomic fluids, soft and active matter, interfacial LJPME slabs, 4 fs HMR biomolecules, and GPU MLIPs.",
        sidebar_drawer=true,
    ),
    checkdocs=:exports,
    doctest=false,
    remotes=nothing,
    pages=[
        "Start Here" => [
            "Your first simulation" => "quickstart.md",
            "Workflow overview" => "manual/workflow.md",
            "Examples" => "examples.md",
        ],
        "Tutorials" => [
            "Visual Gallery & Curriculum" => "tutorials/index.md",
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
        "Manual" => [
            "Initial configurations" => "manual/initialization.md",
            "Interactions" => "manual/forces.md",
            "Dynamics" => "manual/integrators.md",
            "Temperature control" => "manual/thermostats.md",
            "Particle groups" => "manual/groups_filters.md",
            "Electrostatics" => "manual/electrostatics.md",
            "Bonds, minimization & pressure" => "manual/bonded_minimization_npt.md",
            "Observables" => "manual/observables.md",
            "Trajectories and tables" => "manual/io.md",
            "Continue a simulation" => "manual/restarts.md",
        ],
        "API" => [
            "Workflow API" => "reference/workflow_api.md",
            "SimulationCore & Low-Level API" => "reference/simulation_core.md",
            "Potentials, MLIPs & Bonded Terms" => "reference/potentials_and_mlip.md",
            "Electrostatics, Dispersion & Pair Lists" => "reference/electrostatics_and_pairs.md",
            "Constraints, Minimization & Barostats" => "reference/constraints_and_barostats.md",
            "I/O & Initial Configurations" => "reference/io_and_init.md",
        ],
        "Developer" => [
            "Architecture" => "developer/architecture.md",
            "Where to Touch" => "developer/where_to_touch.md",
            "CUDA Hygiene" => "developer/cuda_hygiene.md",
            "Testing & Benchmarking" => "developer/testing_and_benchmarking.md",
            "2D Parity Roadmap" => "developer/2d_roadmap.md",
        ],
    ],
)

if IS_CI
    site_dir = joinpath(@__DIR__, "build", "1")
    isdir(site_dir) && touch(joinpath(site_dir, ".nojekyll"))
    Documenter.deploydocs(;
        repo=DOCS_REPO,
        target="build/1",
        branch="gh-pages",
        devbranch="main",
        devurl="",
        versions=nothing,
        push_preview=true,
    )
end
