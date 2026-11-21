# Feature: general holonomic bond-length ConstraintClusters (X-H, X-H2, X-H3,
# X-H4 star clusters + general chains/rings fallback; kernels in `ConstraintClusters`).
# Runs inside captured CUDA graphs with zero host syncs, standalone or alongside
# `RigidWaterFeature`:
#   after_position! — SHAKE against saved reference, v += dx/dt, unwrapped update;
#   after_kick!     — RATTLE velocity projection, save reference for next drift,
#                     and on sampled steps (`energy=true`) write per-cluster
#                     constraint virial rows onto each cluster's central atom slot
#                     in `f.vclust`.

const CC = ConstraintClusters

struct ConstraintClustersFeature{W,U,V} <: EngineFeature
    ws::W        # ConstraintClusters.ConstraintClusterWorkspace (state-owned)
    unwrap::U    # unwrapped coordinates (state-owned) or nothing
    vclust::V    # N×6 constraint virial rows (central atom of each cluster), engine-owned
end

function make_feature(::Type{ConstraintClustersFeature}, st::SC.SimulationState{T}, spec) where {T}
    st.constraint_clusters === nothing && return nothing
    ws = st.constraint_clusters.workspace
    CC.save_reference!(ws, st.rx, st.ry, st.rz)
    unwrap = st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap)
    return ConstraintClustersFeature(ws, unwrap, CUDA.zeros(T, length(st.rx), 6))
end

function feature_signature(::Type{ConstraintClustersFeature}, st, spec)
    st.constraint_clusters === nothing && return nothing
    ws = st.constraint_clusters.workspace
    return (pointer(ws.status), ws.stars.n, ws.general.n, ws.tolerance, ws.maxiter)
end

device_part(f::ConstraintClustersFeature) = (vclust=f.vclust,)
constrained_dof(f::ConstraintClustersFeature) = f.ws.n_constraints
constrains_velocities(::ConstraintClustersFeature) = true

function after_position!(run, f::ConstraintClustersFeature; midpoint::Bool=false, launch::Bool=true)
    midpoint && return nothing
    ws = f.ws
    u = f.unwrap === nothing ? run.r : f.unwrap
    box = _box3(run)
    ctrl = (ws.tolerance, ws.maxiter, Float64(run.dt))
    unw = Val(f.unwrap !== nothing)
    s = ws.stars
    if s.n > 0
        args = (CC.star_topo(s), CC.star_dsq(s), CC.star_invm(s), CC.star_refs(s), ws.status,
                run.r, run.v, u, box, ctrl, Val(true), unw)
        _feature_launch!(run, CC._shake_star_kernel!, args, s.n; launch, threads=128)
    end
    g = ws.general
    if g.n > 0
        args = (CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(s.n),
                run.r, run.v, u, box, ctrl, Val(true), unw)
        _feature_launch!(run, CC._shake_general_kernel!, args, g.n; launch, threads=128)
    end
    _latch_status!(run, f; launch)
    return nothing
end

function constrain_velocities!(run, f::ConstraintClustersFeature; launch::Bool=true)
    ws = f.ws
    box = _box3(run)
    s = ws.stars
    if s.n > 0
        args = (CC.star_topo(s), CC.star_invm(s), ws.status, run.r, run.v, box)
        _feature_launch!(run, CC._rattle_star_kernel!, args, s.n; launch, threads=128)
    end
    g = ws.general
    if g.n > 0
        args = (CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(s.n),
                run.r, run.v, box, ws.tolerance, ws.maxiter)
        _feature_launch!(run, CC._rattle_general_kernel!, args, g.n; launch, threads=128)
    end
    _latch_status!(run, f; launch)
    return nothing
end

function after_kick!(run, f::ConstraintClustersFeature; energy::Bool, launch::Bool=true)
    ws = f.ws
    box = _box3(run)
    constrain_velocities!(run, f; launch)
    s = ws.stars
    if s.n > 0
        _feature_launch!(run, CC._save_star_kernel!,
            (CC.star_refs(s), CC.star_topo(s), run.r), s.n; launch, threads=128)
    end
    g = ws.general
    if g.n > 0
        _feature_launch!(run, CC._save_general_kernel!,
            (CC.gen_refs(g), g.atoms, run.r), g.total_atoms; launch, threads=128)
    end
    if energy
        if s.n > 0
            args = (f.vclust, CC.star_topo(s), CC.star_invm(s), ws.status,
                    run.r, run.v, run.f, box, Val(true))
            _feature_launch!(run, CC._virial_star_kernel!, args, s.n; launch, threads=128)
        end
        if g.n > 0
            args = (f.vclust, Int32(s.n), CC.gen_topo(g), CC.gen_bufs(g),
                    ws.status, Int32(s.n),
                    run.r, run.v, run.f, box, ws.tolerance, ws.maxiter, Val(true))
            _feature_launch!(run, CC._virial_general_kernel!, args, g.n; launch, threads=128)
        end
        _latch_status!(run, f; launch)
    end
    return nothing
end

function at_boundary!(f::ConstraintClustersFeature)
    maximum(f.ws.status) == 0 ||
        throw(DomainError(:constraint_clusters, "Bond-length constraints failed; configuration is not valid"))
    return nothing
end
