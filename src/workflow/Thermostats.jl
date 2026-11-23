"""
    Thermostat

Abstract workflow thermostat descriptor.
"""
abstract type Thermostat end

"""
    CSVR(; kT, tau, interval=1)

Canonical stochastic velocity-rescaling thermostat. `interval` sets the coupling
period in steps (`nsttcouple`; default `1`).
"""
@kwdef struct CSVR <: Thermostat
    kT
    tau
    interval::Int = 1
end

"""
    NoseHooverChain(; kT, tau, chain_length=5, substeps=5, propagator=:gromacs, chain_masses=nothing)

Nose-Hoover chain thermostat descriptor for the workflow API.
`propagator` selects `:gromacs` (default), `:lammps`, or `:legacy`.
"""
@kwdef struct NoseHooverChain <: Thermostat
    kT
    tau
    chain_length::Int = 5
    substeps::Int = 5
    propagator::Symbol = :gromacs
    chain_masses = nothing
end
