# I/O & Initial Configurations

API reference for workflow writers, standalone CSV/XYZ/GSD file helpers, restart
frame containers, and host-side 2D/3D lattice configuration generators. See
[Trajectories and tables](../manual/io.md),
[Continue a simulation](../manual/restarts.md), and
[Initial configurations](../manual/initialization.md) for usage guides.

## Workflow writers

```@docs
ParticleDynamics.Writer
ParticleDynamics.TableWriter
ParticleDynamics.GSDWriter
ParticleDynamics.InMemoryWriter
ParticleDynamics.recorded_data
```

## Low-level file and GSD restart helpers

```@docs
ParticleDynamics.write_observables_csv!
ParticleDynamics.write_xyz!
ParticleDynamics.gsd_open
ParticleDynamics.gsd_close
ParticleDynamics.write_gsd_frame!
ParticleDynamics.read_gsd_frame!
ParticleDynamics.read_gsd_log
ParticleDynamics.Writers.GSDFrameData
ParticleDynamics.Writers.GSDTopology
```

## Initial configuration generators

```@docs
ParticleDynamics.InitGenerators
ParticleDynamics.box_from_phi_2d
ParticleDynamics.box_from_phi_3d
ParticleDynamics.hex_sites_in_box_2d
ParticleDynamics.hex_random_2d
ParticleDynamics.hex_circle_2d
ParticleDynamics.hex_circle_in_box_2d
ParticleDynamics.hex_circle_plus_random_2d
ParticleDynamics.hex_slab_coexistence_2d
ParticleDynamics.fcc_sites_in_box_3d
ParticleDynamics.fcc_random_3d
ParticleDynamics.fcc_slab_coexistence_3d
```
