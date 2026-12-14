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
       BSplineWindow, ProlateWindow, C2ProlateWindow, B2ProlateWindow, B4ProlateWindow,
       ElectrostaticsSolver, ProlateFunction, GeneralizedProlateFunction,
       prolate_shape_for_tolerance, generalized_prolate_shape_for_tolerance,
       fewest_pswf_c2_coulomb_shape, fewest_pswf_c2_dispersion_shape,
       DispersionSpec, GaussianDispersionSplit, C2ProlateDispersionSplit, FewestPSWFC2DispersionSplit,
       DispersionSolver, dispersion_beta_from_tolerance,
       set_dynamic_weights!,
       mesh_gather_field!, reciprocal_field!,
       mesh_gather_slot!, reciprocal_forces!,
       mesh_spread_multipole!, mesh_gather_multipole!, mesh_gather_multipole_eft!,
       multipole_energy_forces_torques!, multipole_site_eft,
       Rank2DispersionDecomposition, dispersion_rank2_decomposition,
       dispersion_rank2_from_lj, dispersion_rank2_reconstruct,
       MultiMeshWorkspace, DualMeshWorkspace, TriMeshWorkspace,
       tri_mesh_transform!, tri_mesh_gather!,
       BccSI4Window, BccSI4Stencil, BccCoulombSplit, BccDispersionSplit,
       BccMeshWorkspace, BccFFTPlan, DEFAULT_BCC_SI4_COEFFS,
       bcc_si4_weights, bcc_si4_stencil, bcc_si4_spectrum,
       make_bcc_coulomb_split, make_bcc_dispersion_split, select_bcc_grid,
       bcc_squared_near_params, bcc_periodic_regular,
       bcc_coulomb_influence, bcc_dispersion_influence,
       prepare_bcc_blend, prepare_bcc_green, bcc_fft_convolve!,
       bcc_dual_spread!, bcc_dual_gather!, is_bcc,
       c2_b2_params_for_grid, solve_c2_b2_for_grid, solve_c2_b2_dispersion_for_grid,
       USERIES_TABLE1_C2, USERIES_TABLE2_B2,
       USeriesSplit, USeriesSpectral, FastUSeriesSpectral32, useries_spectral,
       USeriesDispersionSplit, USeriesDispersionSpectral, useries_dispersion_spectral,
       useries_bsa_bound, useries_num_terms, useries_solve_params, solve_useries_c2_branch,
       useries_for_tolerance, useries_error_estimate, useries_dispersion_for_tolerance,
       coulomb_near_coefficients, split_short_potential, split_short_force,
       split_fourier, split_fourier_derivative, split_self_energy, split_background, split_cutoff,
       USeriesFactoredPlan, refresh_useries_factored_plan!,
       useries_factored_kspace_mul!, useries_factored_fft_convolve!,
       USeriesSeparablePlan, refresh_useries_separable_plan!,
       useries_separable_realspace_convolve!,
       MidtownQuadSWindow, quads_eval, MidtownCubeSWindow,
       midtown_support, midtown_cubes_weights, midtown_cubes_stencil,
       midtown_cubes_ft, midtown_cubes_alias_tables, midtown_error_estimate,
       is_midtown, is_midtown_cubes,
       AbstractMidtownCubeSStencil, MidtownCubeS32Stencil, MidtownCubeS56Stencil, MidtownCubeS88Stencil,
       MidtownInfluenceCache, build_midtown_influence_cache,
       midtown_device_influence!, midtown_optimal_influence!,
       midtown_spread!, midtown_gather!, midtown_gather_ik!,
       midtown_dual_spread!, midtown_dual_gather!

include("electrostatics/Quadrature.jl")
include("electrostatics/Prolates.jl")
include("electrostatics/Splits.jl")
include("electrostatics/DispersionSplits.jl")
include("electrostatics/useries/USeriesSplit.jl")
include("electrostatics/dispersion/DispersionRank2.jl")

include("electrostatics/windows/BSplineWindows.jl")
include("electrostatics/windows/KaiserESWindows.jl")
include("electrostatics/windows/SIKernelData.jl")
include("electrostatics/windows/SIWindows.jl")
include("electrostatics/windows/B4Windows.jl")
include("electrostatics/windows/MidtownWindows.jl")
include("electrostatics/bcc/BccSplit.jl")

include("electrostatics/Spec.jl")

include("electrostatics/influence/SpectralTables.jl")
include("electrostatics/influence/Kernels.jl")
include("electrostatics/influence/Refresh.jl")
include("electrostatics/influence/TriclinicInfluence.jl")

include("electrostatics/RealSpace.jl")

include("electrostatics/mesh/Common.jl")
include("electrostatics/mesh/MeshHelpers.jl")
include("electrostatics/mesh/LineKernels.jl")
include("electrostatics/mesh/SpreadSmem.jl")
include("electrostatics/mesh/GatherSmem.jl")
include("electrostatics/mesh/PiecewiseMeshOps.jl")
include("electrostatics/mesh/SpreadP6.jl")
include("electrostatics/mesh/SpreadGatherTPA.jl")

include("electrostatics/fft/Radices.jl")
include("electrostatics/fft/Plan.jl")
include("electrostatics/fft/PencilKernels.jl")
include("electrostatics/fft/PencilEnergyKernels.jl")
include("electrostatics/fft/XYEvenKernels.jl")
include("electrostatics/fft/XYOddKernels.jl")
include("electrostatics/fft/SmallMeshFFT.jl")
include("electrostatics/fft/SmallMeshPersistent.jl")
include("electrostatics/fft/Dispatch.jl")
include("electrostatics/useries/USeriesSeparable.jl")
include("electrostatics/bcc/BccFFT.jl")

include("electrostatics/Solver.jl")
include("electrostatics/mesh/FieldGather.jl")
include("electrostatics/mesh/MultipoleMesh.jl")
include("electrostatics/mesh/MultipoleGather.jl")
include("electrostatics/mesh/MultipoleEFT.jl")
include("electrostatics/DispersionSolver.jl")

include("electrostatics/dual/DualWorkspace.jl")
include("electrostatics/dual/DualSpread.jl")
include("electrostatics/dual/DualSpreadP56.jl")
include("electrostatics/dual/DualGather.jl")
include("electrostatics/dual/DualGatherP56.jl")
include("electrostatics/dual/DualTwoTileP5.jl")
include("electrostatics/dual/TriMeshP56.jl")
include("electrostatics/dual/TriMeshGather.jl")
include("electrostatics/bcc/BccSpreadGather.jl")
include("electrostatics/mesh/MidtownSpreadGather.jl")
include("electrostatics/SolverExtensions.jl")

end # module Electrostatics
