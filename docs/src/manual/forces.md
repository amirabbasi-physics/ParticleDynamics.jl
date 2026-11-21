# Interactions

Describe interactions with force objects and pass them to `Integrator(...; forces=...)`.
All parameters use the same consistent units as your particle configuration.

## Pair interactions

| Force | Model | Example |
|:--|:--|:--|
| `LennardJones` | Attraction and short-range repulsion | `LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5)` |
| `WCA` | Purely repulsive Lennard-Jones interaction | `WCA(epsilon=1.0, sigma=1.0)` |
| `SoftRepulsive` | Soft repulsive particles | See the [workflow reference](workflow.md#Nonbonded-forces) for parameters |
| `PME`, `PPPM`, `ESP` | Long-range Coulomb interactions | See [electrostatics](electrostatics.md) |
| `DispersionESP`, `DispersionPME` | Long-range `1/r⁶` lattice dispersion | See [electrostatics](electrostatics.md#Lattice-dispersion) |

```julia
force = LennardJones(
    epsilon=1.0, sigma=1.0, cutoff=2.5,
    pairs=:neighborlist,
    neighborlist=CellList(buffer=0.5, capacity=256, rebuild_interval=10),
)
```

For small examples, `pairs=:all` avoids a neighbor-list setup. Its cost grows
quadratically with particle count; use neighbor lists for larger systems.

## Choose a neighbor list

`CellList` is a useful starting point for short-range fluids. Charged systems
use the cluster-pair backend automatically. To choose it explicitly, pass
`neighborlist=ClusterPairList(buffer=0.1)` on a force. Cluster pairs support
3D LJ and WCA systems; use the default cell-list route for 2D and soft repulsion.

The buffer extends the list beyond the interaction cutoff. Choose list
capacity for the densest configuration you expect, especially under pressure
control. Overflow stops the simulation instead of silently dropping neighbors.

```@docs
ParticleDynamics.ClusterPairList
```

## Lennard-Jones energy at the cutoff

Choose the cutoff treatment explicitly when comparing models or engines:

- `vdw_modifier=:none` (default) truncates the potential and force at the cutoff.
- `vdw_modifier=:potential_shift` subtracts the value at the cutoff from each
  interacting pair's energy (forces inside the cutoff are unchanged).
- `vdw_modifier=:force_switch` applies the Steinbach–Brooks / GROMACS C² force
  switch between `switch_distance` (default `0.85 * cutoff`) and `cutoff`.
- `vdw_modifier=:potential_switch` multiplies the pair potential by a quintic
  Hermite C² taper on `[switch_distance, cutoff]`.

```julia
LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5,
             vdw_modifier=:force_switch, switch_distance=2.1)
```

All four modifiers work on both `:ell` and `:cluster` backends. To include the
full periodic `−c6/r⁶` tail without truncating at a short cutoff, pair
`LennardJones` with [`DispersionESP`](@ref) or [`DispersionPME`](@ref).

## Deterministic Float32 force accumulation

On the `:cluster` backend, pass `ClusterPairList(buffer=0.2, force_accumulation=:fixed64)`
(or call `set_force_accumulation!(st, :fixed64)`) to accumulate nonbonded pair
forces in 64-bit signed fixed point (`2⁻³⁰` resolution, clamped at `±2⁶⁰` per
atomic update) before converting back to `Float32`. Integer addition is strictly
associative, eliminating schedule-dependent rounding noise across launches.

## Per-pair 1–4 LJ and Coulomb scaling

Biomolecular force fields (AMBER, CHARMM, OPLS) exclude 1–2 and 1–3 nonbonded
pairs and scale 1–4 Lennard-Jones and Coulomb interactions independently. On the
`:cluster` backend, supply 4-tuples `(i, j, coul_scale, lj_scale)` to
`attach_electrostatics!` (or call `set_lj_exceptions!(st, pairs)` for uncharged
systems):

```julia
# Exclude 1-2/1-3 pairs and apply AMBER 1-4 scaling (1/1.2 Coulomb, 0.5 LJ)
exceptions = [
    (Int32(1), Int32(2), 0.0, 0.0),
    (Int32(1), Int32(4), 1.0 / 1.2, 0.5),
]
attach_electrostatics!(st, espec; exceptions=exceptions)
```

All four `vdw_modifier` modes (`:none`, `:potential_shift`, `:force_switch`,
`:potential_switch`), `DispersionESP` out-of-list cancellation, and GSD
round-trip serialization preserve exact per-pair `lj_scale` factors.

## Bonded models and mixtures

Use `Topology` to supply connectivity and combine pair forces with
`HarmonicBondForce`, `FENEBondForce`, angle, dihedral or improper descriptors.
The [bonded guide](bonded_minimization_npt.md) covers parameters and labeling.
For type-dependent pair parameters, use `PairTable`; its constructor is in
the [workflow reference](workflow.md#Nonbonded-forces).

## FENE domain

FENE requires finite `k ≥ 0`, positive finite `R0` with a representable positive
finite square, and finite minimum-image bond lengths strictly below `R0`.
Evaluation throws `DomainError` identifying an incident particle if a bond
reaches or exceeds the limit. The potential and force are not clamped or
continued beyond the physical domain. Near the limit they diverge; choose the
timestep and initial configuration accordingly.

## Physical helpers

These helpers convert between common particle properties and characteristic
times. Keep their inputs consistent with the units of your model.

```@docs
ParticleDynamics.StokesFrictionCoefficient
ParticleDynamics.SphereMass
ParticleDynamics.InertialTime
ParticleDynamics.DiffusiveTime
```

Try the [fluid and polymer examples](../examples.md) for complete scripts.
