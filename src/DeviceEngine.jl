"""
    DeviceEngine

Device-resident, graph-replayed MD engine that replaced the staged step engine.
It holds the GPU neighbor control, spatial sorting, persistent global observables,
cooperative traversal and row construction, displacement-only maintenance, and
control-kernel fusion.

Organized as a strict 6-layer acyclic include DAG:
  Layer 1 — Core primitives (ordering, observables, traversal, pair models, builder, fusion, RNG)
  Layer 2 — Engine features & thermostats (`ENGINE_FEATURES` registry)
  Layer 3 — Water & decoupled solute/constraint fast paths (`engine/water/`)
  Layer 4 — Cluster-pair backend, 1-4 exceptions & force scheduling (`engine/cluster/`)
  Layer 5 — Run control, graph capture & device barostats (`engine/run/`, `engine/barostat/`)
  Layer 6 — StateEngine lifecycle, boundary recovery & batch scheduler (`engine/state/`)
"""
module DeviceEngine
using CUDA
import ..NeighborLists
import ..NonBondedForces
import ..SimulationCore
import ..Collisions
import ..BondedForces
import ..Definitions
import ..ClusterPairs
import ..RigidWaterConstraints
import ..ConstraintClusters
import ..Electrostatics
const NL = NeighborLists
const NB = NonBondedForces
const SC = SimulationCore

# ------------------------------------------------------------------------------
# Layer 1: Core Primitives (Ordering, Observables, Traversal, Pair Models, Fusion, RNG)
# ------------------------------------------------------------------------------
include("engine/Ordering.jl")
include("engine/Observables.jl")
include("engine/Traversal.jl")
include("engine/PairModels.jl")
include("engine/PairTraversal.jl")
include("engine/Builder.jl")
include("engine/Policy.jl")
include("engine/Fusion.jl")
include("engine/Philox.jl")

# ------------------------------------------------------------------------------
# Layer 2: Engine Features & Thermostats
# ------------------------------------------------------------------------------
include("engine/Features.jl")
include("engine/Unwrap.jl")
include("engine/Masses.jl")
include("engine/Bonded.jl")
include("engine/Freeze.jl")
include("engine/OUNoise.jl")
include("engine/CollisionCounting.jl")
include("engine/ExternalPotential.jl")
include("engine/RigidWater.jl")
include("engine/ConstraintClustersFeature.jl")
include("engine/COMRemover.jl")
include("engine/AuxiliaryDOF.jl")
include("engine/Langevin.jl")
include("engine/CSVR.jl")
include("engine/NHC.jl")
include("engine/Brownian.jl")
# Registered engine features (Features.jl). Adding a feature: its file + one entry.
# Order matters where hooks of several features run at the same point: after-force
# launches follow the staged force order (bonds, typed bonded terms, freeze spring).
const ENGINE_FEATURES=(UnwrapFeature,MassFeature,BondExclusionFeature,BondFeature,BondedTermsFeature,
    FreezeFeature,OUFeature,CollisionFeature,ExternalPotentialFeature,RigidWaterFeature,ConstraintClustersFeature,
    COMRemoverFeature,AuxiliaryDOFFeature)

# ------------------------------------------------------------------------------
# Layer 3: Water & Decoupled Solute/Constraint Fast Paths
# ------------------------------------------------------------------------------
include("engine/water/WaterPolicy.jl")
include("engine/water/DF64Math.jl")
include("engine/water/WaterDriftKickKernels.jl")
include("engine/water/WaterDF64Kernels.jl")
include("engine/water/SoluteConstraintKernels.jl")
include("engine/water/SoluteConstraintStar4Kernel.jl")
include("engine/water/SoluteConstraintDF64.jl")
include("engine/water/SoluteConstraintWarpKernels.jl")
include("engine/water/InterstepFusedKernels.jl")
include("engine/water/SoluteVVWarpKernels.jl")
include("engine/water/WaterLaunchers.jl")

# ------------------------------------------------------------------------------
# Layer 4: Cluster-Pair Backend & Force Scheduling
# ------------------------------------------------------------------------------
include("engine/cluster/ClusterSetup.jl")
include("engine/cluster/ClusterForceKernels.jl")
include("engine/cluster/ClusterSchedule.jl")

# ------------------------------------------------------------------------------
# Layer 5: Run Control, Unified Graph Capture & Device Barostats
# ------------------------------------------------------------------------------
include("engine/run/RunTypes.jl")
include("engine/run/GraphCapture.jl")
include("engine/barostat/BarostatTypes.jl")
include("engine/barostat/VirialKernels.jl")
include("engine/barostat/CRescale.jl")
include("engine/barostat/MCKernels.jl")
include("engine/barostat/MCScaleKernels.jl")
include("engine/barostat/BarostatGraphs.jl")
include("engine/barostat/MCOutOfPlace.jl")
include("engine/barostat/MCFallback.jl")
include("engine/run/BatchCapture.jl")

# ------------------------------------------------------------------------------
# Layer 6: StateEngine Lifecycle, Boundary Recovery & Batch Scheduler
# ------------------------------------------------------------------------------
include("engine/state/EngineSupport.jl")
include("engine/state/Fingerprint.jl")
include("engine/state/EngineBuild.jl")
include("engine/state/BoundaryRecovery.jl")
include("engine/state/BatchScheduler.jl")

end
