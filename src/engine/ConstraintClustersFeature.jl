# Feature: general holonomic bond-length ConstraintClusters (X-H, X-H2, X-H3,
# X-H4 star clusters + general chains/rings fallback; kernels in `ConstraintClusters`).
# Runs inside captured CUDA graphs with zero host syncs, standalone or alongside
# `RigidWaterFeature`:
#   after_position! — single-launch k∈{1,2,3} (+ optional k=4) SHAKE against saved
#                     reference, v += dx/dt, unwrapped update, inline device error latch;
#   after_kick!     — single-launch k∈{1,2,3} (+ optional k=4) RATTLE velocity projection
#                     with fused reference save & inline error latch, and on sampled steps
#                     (`energy=true`) per-cluster constraint virial rows onto each
#                     cluster's central atom slot in `f.vclust`.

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
    return (pointer(ws.status), ws.stars.n, ws.general.n, ws.tolerance, ws.maxiter, CC.effective_constraint_mode(ws))
end

device_part(f::ConstraintClustersFeature) = (vclust=f.vclust,)
constrained_dof(f::ConstraintClustersFeature) = f.ws.n_constraints
constrains_velocities(::ConstraintClustersFeature) = true

@inline _cc_latch_cfg(run) = (run.neighbors.state, Int(NL.DN_ERROR), Int64(NL.DN_FEATURE_ERROR))

function _launch_shake_stars!(run, s::CC.StarClusterData, dsqs, invm, status, u, box, ctrl, lcfg,
                              f64::Val, unw::Val, launch::Bool)
    topo = CC.star_topo(s)
    refs = CC.star_refs(s)
    n123 = s.k_offsets[4] - 1
    if n123 > 0
        args = (topo, dsqs, invm, refs, status, run.r, run.v, u, box, ctrl, lcfg,
                Int32(n123), f64, Val(true), unw, Val(true))
        _feature_launch!(run, CC._shake_star123_kernel!, args, n123; launch, threads=CC.STAR_THREADS)
    end
    s4, n4 = CC.star_range(s, 4)
    if n4 > 0
        args = (topo, dsqs, invm, refs, status, run.r, run.v, u, box, ctrl, lcfg,
                Int32(s4), Int32(n4), f64, Val(true), unw, Val(true))
        _feature_launch!(run, CC._shake_star4_kernel!, args, n4; launch, threads=CC.STAR_THREADS)
    end
    return nothing
end

function _launch_rattle_stars!(run, s::CC.StarClusterData, invm, status, box, lcfg,
                               f64::Val, sref::Val, launch::Bool)
    topo = CC.star_topo(s)
    refs = CC.star_refs(s)
    n123 = s.k_offsets[4] - 1
    if n123 > 0
        args = (topo, invm, refs, status, run.r, run.v, box, lcfg,
                Int32(n123), f64, sref, Val(true))
        _feature_launch!(run, CC._rattle_star123_kernel!, args, n123; launch, threads=CC.STAR_THREADS)
    end
    s4, n4 = CC.star_range(s, 4)
    if n4 > 0
        args = (topo, invm, refs, status, run.r, run.v, box, lcfg,
                Int32(s4), Int32(n4), f64, sref, Val(true))
        _feature_launch!(run, CC._rattle_star4_kernel!, args, n4; launch, threads=CC.STAR_THREADS)
    end
    return nothing
end

function after_position!(run, f::ConstraintClustersFeature; midpoint::Bool=false, launch::Bool=true)
    midpoint && return nothing
    ws = f.ws
    u = f.unwrap === nothing ? run.r : f.unwrap
    box = _box3(run)
    ctrl = (ws.tolerance, ws.maxiter, Float64(run.dt))
    unw = f.unwrap !== nothing ? Val(true) : Val(false)
    use_f64 = CC.use_high_precision(ws)
    lcfg = _cc_latch_cfg(run)
    s = ws.stars
    if s.n > 0
        if use_f64
            _launch_shake_stars!(run, s, CC.star_dsq(s), CC.star_invm(s), ws.status, u, box, ctrl, lcfg, Val(true), unw, launch)
        else
            _launch_shake_stars!(run, s, CC.star_dsq32(s), CC.star_invm32(s), ws.status, u, box, ctrl, lcfg, Val(false), unw, launch)
        end
    end
    g = ws.general
    if g.n > 0
        thr_g, _ = CC.gen_launch_cfg(g)
        args = (CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(s.n),
                run.r, run.v, u, box, ctrl, Val(true), unw)
        _feature_launch!(run, CC._shake_general_kernel!, args, g.n; launch, threads=thr_g)
        _latch_status!(run, f; launch)
    end
    return nothing
end

function _launch_rattle_stars_df64!(run, s::CC.StarClusterData, status, box, lcfg, sref::Val, launch::Bool)
    topo = CC.star_topo(s)
    refs = CC.star_refs(s)
    s1, n1 = CC.star_range(s, 1); s2, n2 = CC.star_range(s, 2); s3, n3 = CC.star_range(s, 3)
    w1 = cld(n1, 16); w2 = cld(n2, 10); w3 = cld(n3, 8)
    tw = w1 + w2 + w3
    if tw > 0
        counts_w = (Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3), Int32(w1), Int32(w2), Int32(w3))
        args = (topo, CC.star_invm_ff(s), refs, status, run.r, run.v, run.neighbors.geom, lcfg, counts_w, sref, Val(true))
        rk = eltype(run.r[1]) === Float64 ? _cc_rattle_warp_mixed_df64_kernel! : _cc_rattle_warp_df64_kernel!
        k = @cuda launch=false NL._device_if_valid!(run.neighbors.state, rk, args...)
        if launch
            thr, bl = _cc_warp_launch_cfg(k, tw)
            k(run.neighbors.state, rk, args...; threads=thr, blocks=bl)
        end
    end
    s4, n4 = CC.star_range(s, 4)
    if n4 > 0
        args4 = (topo, CC.star_invm(s), refs, status, run.r, run.v, box, lcfg,
                 Int32(s4), Int32(n4), Val(true), sref, Val(true))
        _feature_launch!(run, CC._rattle_star4_kernel!, args4, n4; launch, threads=CC.STAR_THREADS)
    end
    return nothing
end

function _rattle_clusters!(run, f::ConstraintClustersFeature; save_ref::Bool, launch::Bool=true)
    ws = f.ws
    box = _box3(run)
    lcfg = _cc_latch_cfg(run)
    T = eltype(run.r[1]); Tf = force_eltype(run)
    mode = applicable(CC.effective_constraint_mode, ws, Tf) ? CC.effective_constraint_mode(ws, Tf) : CC.effective_constraint_mode(ws)
    s = ws.stars
    if s.n > 0
        sref = save_ref ? Val(true) : Val(false)
        if (T === Float32 || Tf === Float32) && mode === :df64
            _launch_rattle_stars_df64!(run, s, ws.status, box, lcfg, sref, launch)
        elseif CC.use_high_precision(ws)
            _launch_rattle_stars!(run, s, CC.star_invm(s), ws.status, box, lcfg, Val(true), sref, launch)
        else
            _launch_rattle_stars!(run, s, CC.star_invm32(s), ws.status, box, lcfg, Val(false), sref, launch)
        end
    end
    g = ws.general
    if g.n > 0
        thr_g, _ = CC.gen_launch_cfg(g)
        args = (CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(s.n),
                run.r, run.v, box, ws.tolerance, ws.maxiter)
        _feature_launch!(run, CC._rattle_general_kernel!, args, g.n; launch, threads=thr_g)
        _latch_status!(run, f; launch)
        if save_ref
            _feature_launch!(run, CC._save_general_kernel!,
                (CC.gen_refs(g), g.atoms, run.r), g.total_atoms; launch, threads=128)
        end
    end
    return nothing
end

function constrain_velocities!(run, f::ConstraintClustersFeature; launch::Bool=true)
    return _rattle_clusters!(run, f; save_ref=(run.thermostat isa CSVRData), launch)
end

function after_kick!(run, f::ConstraintClustersFeature; energy::Bool, launch::Bool=true)
    ws = f.ws
    box = _box3(run)
    !(run.thermostat isa CSVRData) && _rattle_clusters!(run, f; save_ref=true, launch)
    if energy
        s = ws.stars; g = ws.general
        if s.n > 0
            args = (f.vclust, CC.star_topo(s), CC.star_invm(s), ws.status,
                    run.r, run.v, run.f, box, Val(true))
            _feature_launch!(run, CC._virial_star_kernel!, args, s.n; launch, threads=128)
        end
        if g.n > 0
            thr_g, _ = CC.gen_launch_cfg(g)
            args = (f.vclust, Int32(s.n), CC.gen_topo(g), CC.gen_bufs(g),
                    ws.status, Int32(s.n),
                    run.r, run.v, run.f, box, ws.tolerance, ws.maxiter, Val(true))
            _feature_launch!(run, CC._virial_general_kernel!, args, g.n; launch, threads=thr_g)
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
