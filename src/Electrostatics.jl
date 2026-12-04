"""
Native GPU long-range electrostatics.

`Electrostatics` implements particle-mesh Coulomb solvers that share one mesh
engine: smooth particle-mesh Ewald (SPME, analytic differentiation), P3M with
optimal influence functions (AD or ik differentiation), and Ewald summation
with prolates (ESP, Liang et al. 2026). The radial split, the assignment
window and the influence function are separate policy types, but only the
validated combinations listed in [`ElectrostaticsSpec`](@ref) can be built.

Production force evaluation runs entirely on the GPU: Julia CUDA kernels for
real space, exceptions, spreading, the spectral solve and gathering, plus
cuFFT R2C/C2R transforms with preallocated plans. Host code only validates
input, generates coefficients (prolate functions, window corrections) and
plans transforms at setup. The convention sheet (units, normalisation, signs)
is in the electrostatics manual page.
"""
module Electrostatics

using CUDA
using LinearAlgebra
using ..Definitions
using ..NeighborLists

export ElectrostaticsSpec, GaussianSplit, ProlateSplit, C2ProlateSplit, FewestPSWFC2Split,
       BSplineWindow, ProlateWindow, C2ProlateWindow, B2ProlateWindow,
       ElectrostaticsSolver, ProlateFunction, GeneralizedProlateFunction,
       prolate_shape_for_tolerance, generalized_prolate_shape_for_tolerance,
       fewest_pswf_c2_coulomb_shape, fewest_pswf_c2_dispersion_shape,
       DispersionSpec, GaussianDispersionSplit, C2ProlateDispersionSplit, FewestPSWFC2DispersionSplit,
       DispersionSolver, dispersion_beta_from_tolerance

include("electrostatics/Quadrature.jl")
include("electrostatics/Prolates.jl")
include("electrostatics/Splits.jl")
include("electrostatics/DispersionSplits.jl")

include("electrostatics/windows/BSplineWindows.jl")
include("electrostatics/windows/KaiserESWindows.jl")
include("electrostatics/windows/SIKernelData.jl")
include("electrostatics/windows/SIWindows.jl")

include("electrostatics/Spec.jl")

include("electrostatics/influence/SpectralTables.jl")
include("electrostatics/influence/Kernels.jl")
include("electrostatics/influence/Refresh.jl")

include("electrostatics/RealSpace.jl")

include("electrostatics/mesh/Common.jl")
include("electrostatics/mesh/LineKernels.jl")
include("electrostatics/mesh/SpreadSmem.jl")
include("electrostatics/mesh/GatherSmem.jl")
include("electrostatics/mesh/PiecewiseMeshOps.jl")
include("electrostatics/mesh/SpreadP6.jl")

include("electrostatics/fft/Radices.jl")
include("electrostatics/fft/Plan.jl")
include("electrostatics/fft/PencilKernels.jl")
include("electrostatics/fft/PencilEnergyKernels.jl")
include("electrostatics/fft/XYEvenKernels.jl")
include("electrostatics/fft/XYOddKernels.jl")
include("electrostatics/fft/Dispatch.jl")

include("electrostatics/Solver.jl")
include("electrostatics/DispersionSolver.jl")

include("electrostatics/dual/DualWorkspace.jl")
include("electrostatics/dual/DualSpread.jl")
include("electrostatics/dual/DualSpreadP56.jl")
include("electrostatics/dual/DualGather.jl")
include("electrostatics/dual/DualGatherP56.jl")

end # module Electrostatics
