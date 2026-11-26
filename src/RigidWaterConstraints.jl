"""
Low-level three-site rigid-water constraint primitives.

These kernels support the low-level fixed-cell constrained NVE path through
`SimulationCore.attach_rigid_water!`. They are not an NPT integrator:
thermostats, molecular volume moves and restart serialization remain pending.
All distances and masses use the caller's consistent unit convention.
"""
module RigidWaterConstraints

using CUDA, StaticArrays
import ..Definitions
using LinearAlgebra: dot, cross

include("constraints/FloatFloat.jl")
include("constraints/water/WaterConstants.jl")
include("constraints/water/WaterShakeRattle.jl")
include("constraints/water/WaterSettleScalar.jl")
include("constraints/water/WaterSettleWarp.jl")
include("constraints/water/WaterCUDA.jl")

end
