# Included in ParticleDynamics.DeviceEngine (from VirialKernels.jl).
# Phase-2 NPT-MC & NPT-CR gap-closure kernels:
#   1. Exact device-checked coverage-margin MC trial prune elision (`_mc_trial_needs_prune`,
#      `_mc_mark_prune_box_kernel!`, `_mc_disp_pass1_kernel!`, `_mc_check_prune_margin_kernel!`).
#   2. Flat predicated MCOutOfPlace trial & alt-wlist accept commit kernels (eliminates
#      `cond_trial` conditional child graph & `rebuild_split_from_wlist!`).
#   3. Fused block-partitioned NPT-CR virial & scale+posq kernels (orthorhombic & `TriclinicBox3`,
#      collapsing 10 serial launches down to 3!).

# ---- Compile-time capability flags for peer ClusterPairs ranged/predicated MC APIs ----
const _CP_HAS_ALT_WLIST = isdefined(CP, :ensure_mc_alt_buffers!) &&
                          isdefined(CP, :enqueue_commit_alt_wlist!) &&
                          isdefined(CP, :enqueue_save_live_wlist_to_alt!) &&
                          isdefined(CP, :enqueue_restore_alt_wlist_to_live!)
const _CP_PRUNE_HAS_COND = _method_has_kwarg(CP.enqueue_prune!, :cond_flag, CP.ClusterPairEngine)
const _CP_EONLY_HAS_COND = isdefined(CP, :enqueue_pairs_energy_only!) &&
                           _method_has_kwarg(CP.enqueue_pairs_energy_only!, :cond_flag, CP.ClusterPairEngine)

@inline function _aux_any_scales_in_mc(run)::Bool
    for f in run.features
        if _is_aux_dof_feature(f)
            for sl in f.slots
                sl.spec.mc_mode !== :none && return true
            end
        end
    end
    return false
end

@inline function _crescale_can_pack_posq(bar::DeviceCRescale)::Bool
    bar.mode == _CR_MODE_ISO || return false
    (bar.waters !== nothing && bar.water_f23 === nothing) && return false
    (bar.clusters !== nothing && bar.clusters.general.n > 0) && return false
    return true
end

# ---- 1. Exact Coverage-Margin MC Trial Prune Elision Theorem --------------------------
"""
    _mc_trial_needs_prune(sx, sy, sz, rmax, prune_buffer, max_disp_since_prune) -> Bool

Exact pair-coverage theorem for molecular/affine NPT-MC trial prune elision:
Let `L_p` be the box and `r^{(p)}` be the coordinates when the live working list `wlist`
was built/pruned at radius `rmax + prune_buffer`, and let `L' = diag(sx, sy, sz) * L_p`
with trial coordinates `r'`. Setting `u_i = S^{-1} r'_i` in `L_p` and
`d_max = max_i d_{L_p}(u_i, r_i^{(p)})`:
For EVERY pair `(i, j)` with `d_{L'}(r'_i, r'_j) <= rmax`,
    `d_{L_p}(r_i^{(p)}, r_j^{(p)}) <= rmax / min(sx, sy, sz) + 2 * d_max`.
Hence `wlist` mathematically contains 100% of trial pairs within `rmax` whenever
`rem = prune_buffer - 2 * d_max > 0` AND `min(sx, sy, sz) >= rmax / (rmax + rem)`.
Returns `false` ONLY when that exact bound holds (with `1e-6` FP slack); returns `true`
otherwise so trial prune runs conservatively.
"""
@inline function _mc_trial_needs_prune(sx::Float64, sy::Float64, sz::Float64,
                                       rmax::Float64, prune_buffer::Float64,
                                       max_disp_since_prune::Float64)::Bool
    (isfinite(sx) && isfinite(sy) && isfinite(sz) && isfinite(max_disp_since_prune)) || return true
    (prune_buffer > 0.0 && rmax >= 0.0 && max_disp_since_prune >= 0.0) || return true
    smin = min(sx, min(sy, sz))
    smin > 0.0 || return true
    rem = prune_buffer - 2.0 * max_disp_since_prune
    rem > 0.0 || return true
    req = (rmax / (rmax + rem)) * (1.0 + 1e-6)
    return !(smin >= req)
end

@inline function _block_max_f64(x::Float64)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    wid  = (tid - Int32(1)) >> Int32(5)
    x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(16)))
    x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(8)))
    x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(4)))
    x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(2)))
    x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(1)))
    sh = CuStaticSharedArray(Float64, 32)
    lane == Int32(0) && (@inbounds sh[wid + Int32(1)] = x)
    sync_threads()
    nw = (blockDim().x + Int32(31)) >> Int32(5)
    x = (tid <= nw) ? (@inbounds sh[tid]) : 0.0
    if wid == Int32(0)
        x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(16)))
        x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(8)))
        x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(4)))
        x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(2)))
        x = max(x, CUDA.shfl_down_sync(0xffffffff, x, UInt32(1)))
    end
    return x
end

function _mc_mark_prune_box_kernel!(buf, geom)
    @inbounds begin
        L = Definitions.box_lengths(geom, Val(3))
        buf[_MC_PRUNE_BOX] = Float64(L[1])
        buf[_MC_PRUNE_BOX + Int32(1)] = Float64(L[2])
        buf[_MC_PRUNE_BOX + Int32(2)] = Float64(L[3])
    end
    return nothing
end

function _mc_disp_pass1_kernel!(scratch, mc_flags, rx, ry, rz, px0, py0, pz0, buf, geom_trial)
    @inbounds if mc_flags[Int32(1)] == Int32(0)
        threadIdx().x == Int32(1) && (scratch[blockIdx().x] = Inf)
        return nothing
    end
    sc = CuStaticSharedArray(Float64, 9)
    @inbounds if threadIdx().x == Int32(1)
        Lpx = buf[_MC_PRUNE_BOX]; Lpy = buf[_MC_PRUNE_BOX + Int32(1)]; Lpz = buf[_MC_PRUNE_BOX + Int32(2)]
        valid = Lpx > 0.0 && Lpy > 0.0 && Lpz > 0.0
        L = Definitions.box_lengths(geom_trial, Val(3))
        Ltx = Float64(L[1]); Lty = Float64(L[2]); Ltz = Float64(L[3])
        sc[1] = valid ? Lpx : 0.0; sc[2] = valid ? Lpy : 0.0; sc[3] = valid ? Lpz : 0.0
        sc[4] = valid ? inv(Lpx) : 0.0; sc[5] = valid ? inv(Lpy) : 0.0; sc[6] = valid ? inv(Lpz) : 0.0
        sc[7] = (valid && Ltx > 0.0) ? (Lpx / Ltx) : 0.0
        sc[8] = (valid && Lty > 0.0) ? (Lpy / Lty) : 0.0
        sc[9] = (valid && Ltz > 0.0) ? (Lpz / Ltz) : 0.0
    end
    sync_threads()
    @inbounds begin
        Lpx = sc[1]
        if Lpx <= 0.0
            threadIdx().x == Int32(1) && (scratch[blockIdx().x] = Inf)
            return nothing
        end
        Lpy = sc[2]; Lpz = sc[3]
        iLpx = sc[4]; iLpy = sc[5]; iLpz = sc[6]
        isx = sc[7]; isy = sc[8]; isz = sc[9]
        i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
        d2 = 0.0
        if i <= length(rx) % Int32
            ux = Float64(rx[i]) * isx; uy = Float64(ry[i]) * isy; uz = Float64(rz[i]) * isz
            dx = _mc_min_image_inv(ux - Float64(px0[i]), Lpx, iLpx)
            dy = _mc_min_image_inv(uy - Float64(py0[i]), Lpy, iLpy)
            dz = _mc_min_image_inv(uz - Float64(pz0[i]), Lpz, iLpz)
            d2 = fma(dx, dx, fma(dy, dy, dz * dz))
            isfinite(d2) || (d2 = Inf)
        end
        m = _block_max_f64(d2)
        threadIdx().x == Int32(1) && (scratch[blockIdx().x] = m)
    end
    return nothing
end

function _mc_check_prune_margin_kernel!(buf, mc_flags, scratch, nblk::Int32, geom_trial,
                                        rmax::Float64, prune_buffer::Float64)
    tid = threadIdx().x
    @inbounds if mc_flags[Int32(1)] == Int32(0)
        if tid == Int32(1)
            mc_flags[Int32(4)] = Int32(0)
            mc_flags[Int32(5)] = Int32(0)
        end
        return nothing
    end
    m = 0.0
    k = tid
    @inbounds while k <= nblk
        v = scratch[k]
        m = isfinite(v) ? max(m, v) : Inf
        k += blockDim().x
    end
    m = _block_max_f64(m)
    @inbounds if tid == Int32(1)
        Lpx = buf[_MC_PRUNE_BOX]; Lpy = buf[_MC_PRUNE_BOX + Int32(1)]; Lpz = buf[_MC_PRUNE_BOX + Int32(2)]
        need = true
        dmax = Inf
        if Lpx > 0.0 && Lpy > 0.0 && Lpz > 0.0 && isfinite(m)
            dmax = sqrt(max(m, 0.0))
            L = Definitions.box_lengths(geom_trial, Val(3))
            sx = Float64(L[1]) / Lpx; sy = Float64(L[2]) / Lpy; sz = Float64(L[3]) / Lpz
            need = _mc_trial_needs_prune(sx, sy, sz, rmax, prune_buffer, dmax)
        end
        buf[_MC_DMAX] = dmax
        mc_flags[Int32(4)] = need ? Int32(1) : Int32(0)
        mc_flags[Int32(5)] = need ? Int32(0) : Int32(1)
    end
    return nothing
end

# ---- 2. Flat Predicated MCOutOfPlace Trial & Alt-Wlist Accept Commit Kernels ----------
function _mc_propose_oop_v2_kernel!(state, buf, mc_flags, geom, geom_trial, seed::UInt64, mode::Int32,
                                    min_box::Float64, shrink::Float64, check_grid::Bool,
                                    max_dscale::Float64)
    T = eltype(geom)
    @inbounds begin
        mc_flags[Int32(2)] = Int32(0); mc_flags[Int32(3)] = Int32(0)
        mc_flags[Int32(4)] = Int32(0); mc_flags[Int32(5)] = Int32(0); mc_flags[Int32(6)] = Int32(0)
        if state[NL.DN_ERROR] != Int64(0)
            mc_flags[Int32(1)] = Int32(0)
            return nothing
        end
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        Vold, Vnew, T1, T2, T3, L1n, L2n, L3n, u_acc, axis, ok, need_grid =
            _mc_propose_trial(T, L1, L2, L3, buf, seed, mode, min_box, shrink, check_grid)
        s1 = ok ? (L1n / L1) : 1.0
        s2 = ok ? (L2n / L2) : 1.0
        s3 = ok ? (L3n / L3) : 1.0
        small_move = ok && !need_grid && max_dscale > 0.0 &&
                     abs(s1 - 1.0) <= max_dscale &&
                     abs(s2 - 1.0) <= max_dscale &&
                     abs(s3 - 1.0) <= max_dscale
        if small_move
            buf[_MC_BOX_SAVE] = L1; buf[_MC_BOX_SAVE + Int32(1)] = L2; buf[_MC_BOX_SAVE + Int32(2)] = L3
            buf[_MC_VOLD] = Vold
            geom_trial[1] = T1; geom_trial[2] = T2; geom_trial[3] = T3
            buf[_MC_SX] = s1; buf[_MC_SY] = s2; buf[_MC_SZ] = s3
            buf[_MC_VNEW] = Vnew; buf[_MC_UACC] = u_acc; buf[_MC_AXIS] = Float64(axis)
            buf[_MC_PROPOSED_OK] = 1.0; buf[_MC_NEED_GRID] = 0.0
            mc_flags[Int32(1)] = Int32(1)
        else
            state[NL.DN_ERROR] = DN_MC_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            mc_flags[Int32(1)] = Int32(0)
        end
    end
    return nothing
end

function _mc_decide_oop_pred_kernel!(buf, mc_flags, P_xy::Float64, P_z::Float64, kT::Float64,
                                     n_mol::Float64, V0::Float64, tune::Bool)
    @inbounds begin
        mc_flags[Int32(1)] == Int32(0) && return nothing
        axis = unsafe_trunc(Int32, buf[_MC_AXIS])
        Vold = buf[_MC_VOLD]; Vnew = buf[_MC_VNEW]
        P_ext = axis == Int32(2) ? P_z : P_xy
        Uold = buf[_MC_UOLD]; Unew = buf[_MC_UNEW]; u_acc = buf[_MC_UACC]
        dU = Unew - Uold; dV = Vnew - Vold
        dH = dU + P_ext * dV - n_mol * kT * log(Vnew / Vold)
        accept = isfinite(dH) && (dH <= 0.0 || u_acc < exp(-dH / kT))
        isfinite(Unew) || (buf[_MC_REJECTED_DOM] += 1.0)
        buf[_MC_ATTEMPTS] += 1.0; buf[_MC_LAST_DH] = dH; buf[_MC_ACCEPTED] = accept ? 1.0 : 0.0
        mc_flags[Int32(2)] = accept ? Int32(0) : Int32(1)
        mc_flags[Int32(3)] = accept ? Int32(1) : Int32(0)
        mc_flags[Int32(6)] = (accept && mc_flags[Int32(4)] != Int32(0)) ? Int32(1) : Int32(0)
        if accept
            buf[_MC_ACCEPTS] += 1.0; buf[_MC_DV_CUM] += dV
            buf[_MC_DU_CUM] += dU; buf[_MC_PV_CUM] += P_ext * dV
        end
        _mc_update_adaptive_dv!(buf, axis, accept, accept ? Vnew : Vold, V0, tune)
    end
    return nothing
end

function _mc_scale_free_oop_pred_kernel!(mc_flags, drx, dry, drz, srx, sry, srz, free_idx, buf, geom,
                                         posq_cfg, vw::Val{WRAP}, vp::Val{PACK_POSQ}, vc::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    (@inbounds mc_flags[Int32(1)] == Int32(0)) && return nothing
    return _mc_scale_free_body!(drx, dry, drz, srx, sry, srz, free_idx, buf, geom, posq_cfg, vw, vp, vc)
end

function _mc_scale_water_oop_pred_kernel!(mc_flags, drx, dry, drz, srx, sry, srz, atoms, water_f23, buf, geom,
                                          posq_cfg, ::Val{WRAP}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    (@inbounds mc_flags[Int32(1)] == Int32(0)) && return nothing
    T = eltype(drx)
    sc = CuStaticSharedArray(T, 18)
    _mc_load_water_scale_consts!(sc, buf, geom, T)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ids = atoms[i]; f2r, f3r = water_f23[i]
        _mc_scale_water_body!(drx, dry, drz, srx, sry, srz, ids[1], ids[2], ids[3], T(f2r), T(f3r), sc,
                              posq_cfg, Val(WRAP), Val(PACK_POSQ), Val(CHARGED))
    end
    return nothing
end

function _mc_scale_bonded_mol_oop_pred_kernel!(mc_flags, drx, dry, drz, srx, sry, srz,
                                               mol_off, mol_atoms, mol_parent, mol_mass,
                                               wx, wy, wz, buf, geom, posq_cfg,
                                               vw::Val{WRAP}, vp::Val{PACK_POSQ}, vc::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    (@inbounds mc_flags[Int32(1)] == Int32(0)) && return nothing
    return _mc_scale_bonded_mol_body!(drx, dry, drz, srx, sry, srz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, posq_cfg, vw, vp, vc)
end

function _mc_pack_lmol_posq_pred_kernel!(mc_flags, posq_cfg, rx, ry, rz, lmol_atoms, geom, ::Val{CHARGED}) where {CHARGED}
    (@inbounds mc_flags[Int32(1)] == Int32(0)) && return nothing
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    k > length(lmol_atoms) && return nothing
    @inbounds begin
        i = lmol_atoms[k]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = Float32(L[1]); Ly = Float32(L[2]); Lz = Float32(L[3])
        _rw_pack_posq!(posq_cfg, i, Float32(rx[i]), Float32(ry[i]), Float32(rz[i]),
                       Lx, Ly, Lz, inv(Lx), inv(Ly), inv(Lz), Val(true), Val(CHARGED))
    end
    return nothing
end

# Fused accept-commit kernel for ranged/alt-wlist MCOutOfPlace (commits geom, r, G, dG,
# error latch, optional zero-f, and invalidates `_MC_PRUNE_BOX` iff `mc_flags[6] != 0`;
# wlist alt->live commit is handled by `CP.enqueue_commit_alt_wlist!`).
function _mc_oop_commit_alt_kernel!(state, buf, mc_flags, geom, geom_trial,
                                    drx, dry, drz, srx, sry, srz,
                                    counts, G_live, G_save, dG_live, dG_save,
                                    fx, fy, fz, ::Val{ZERO_F}) where {ZERO_F}
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds begin
        if tid == Int32(1)
            geom[1] = geom_trial[1]; geom[2] = geom_trial[2]; geom[3] = geom_trial[3]
            if length(geom) >= 6 && length(geom_trial) >= 6
                geom[4] = geom_trial[4]; geom[5] = geom_trial[5]; geom[6] = geom_trial[6]
            end
            if mc_flags[Int32(6)] != Int32(0)
                buf[_MC_PRUNE_BOX] = 0.0
                buf[_MC_PRUNE_BOX + Int32(1)] = 0.0
                buf[_MC_PRUNE_BOX + Int32(2)] = 0.0
            end
            err = counts[CP.CL_ERR]
            if err != Int32(0) && state[NL.DN_ERROR] == Int64(0)
                if err == CP.CL_ERR_CAPACITY || err == CP.CL_ERR_SLOW_CAPACITY || err == CP.CL_ERR_EDGE_CAPACITY ||
                   err == Int32(8) || err == Int32(9)
                    state[NL.DN_ERROR] = NL.DN_CAPACITY_ERROR; state[NL.DN_VALID] = Int64(0)
                    req = err == CP.CL_ERR_SLOW_CAPACITY ? max(counts[CP.CL_REQ], counts[CP.CL_NSLOW]) :
                          (err == CP.CL_ERR_EDGE_CAPACITY ? max(counts[CP.CL_REQ], counts[CP.CL_NEDGE]) : counts[CP.CL_REQ])
                    state[NL.DN_REQUIRED] = Int64(req); state[NL.DN_SECTION] = Int64(1)
                elseif err != CP.CL_ERR_FIXED64_OVERFLOW
                    state[NL.DN_ERROR] = NL.DN_COORDINATE_ERROR; state[NL.DN_VALID] = Int64(0)
                end
            end
        end
        N = length(drx) % Int32; i = tid
        while i <= N
            drx[i] = srx[i]; dry[i] = sry[i]; drz[i] = srz[i]
            if ZERO_F
                Tf = eltype(fx); fx[i] = zero(Tf); fy[i] = zero(Tf); fz[i] = zero(Tf)
            end
            i += stride
        end
        if G_live !== nothing && G_save !== nothing
            nG = length(G_live) % Int32; g = tid
            while g <= nG; G_live[g] = G_save[g]; g += stride; end
        end
        if dG_live !== nothing && dG_save !== nothing
            ndG = length(dG_live) % Int32; g = tid
            while g <= ndG; dG_live[g] = dG_save[g]; g += stride; end
        end
    end
    return nothing
end


include("BarostatCRescaleFusedKernels.jl")
