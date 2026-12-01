# =========================
#   ClusterPairEngine Kernel Launch Wrappers, Heuristics & Device-Decided Enqueue
# =========================

# ---------- slot packing launchers ----------

function _pack!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    use_f32s = _use_f32_shift_active(eng)
    @cuda threads=th blocks=bl _pack_lj_compact_kernel!(L.xs, L.ys, L.zs, L.posq, L.bcx_f, L.bcy_f, L.bcz_f,
                                                        L.qs, L.ts, L.s6, L.s12, L.perm,
                                                        rx, ry, rz, qq, typ, eng.s6t, eng.s12t, eng.typ_map,
                                                        L.geom, L.counts, Val(charged), Val(eng.ljk == LJ_SEPARABLE),
                                                        Val(false), Val(eng.ljk == LJ_MIXED), Val(disptab),
                                                        Val(use_f32s), Val(mask_zlj))
    return nothing
end

# Static per-slot parameters (qs, ts, s6, s12): runs only when `perm` changes on list rebuilds.
function _pack_static!(eng::ClusterPairEngine{T}, q, typ) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    write_qs = !_use_f32_shift_active(eng)
    @cuda threads=th blocks=bl _pack_static_compact_kernel!(L.qs, L.ts, L.s6, L.s12, L.perm, qq, typ, eng.s6t, eng.s12t,
                                                            eng.typ_map, L.counts, Val(charged),
                                                            Val(eng.ljk == LJ_SEPARABLE), Val(eng.ljk == LJ_MIXED),
                                                            Val(disptab), Val(mask_zlj), Val(write_qs))
    return nothing
end

# Fast coordinates-only pack for graph steps (avoids rewriting immutable ts/s6/s12 every step).
function _pack_coords!(eng::ClusterPairEngine{T}, rx, ry, rz, q; geom=eng.list.geom) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    if _use_f32_shift_active(eng)
        @cuda threads=th blocks=bl _pack_posq_f32_kernel!(L.posq, L.bcx_f, L.bcy_f, L.bcz_f, L.perm,
                                                          rx, ry, rz, qq, geom, L.counts, Val(charged))
    else
        @cuda threads=th blocks=bl _pack_coords_only_kernel!(L.xs, L.ys, L.zs, L.qs, L.perm,
                                                             rx, ry, rz, qq, geom, L.counts, Val(charged))
    end
    return nothing
end

# ---------- launch heuristics & F32-shift / general pair launchers ----------

# Consistent compacted LJ arguments for fallback (`Val(:full)`, `PRUNE=true`, `Float64`, non-f32shift)
# pair kernels whose `sljp` static shared table has capacity `MAX_SHARED_TABLE` (256).
function _fallback_lj_args(eng::ClusterPairEngine{T}) where {T}
    if eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_LB_SHARED || eng.ljk == LJ_TABLE_GLOBAL
        na = Int(eng.n_act)
        if na > 0 && na * na <= MAX_SHARED_TABLE
            return LJ_TABLE_SHARED, eng.ljp_act, eng.n_act
        elseif eng.ljk == LJ_LB_SHARED
            return LJ_LB_SHARED, eng.lb_ljp_act, eng.n_act
        else
            return LJ_TABLE_GLOBAL, eng.ljp_act, eng.n_act
        end
    end
    return eng.ljk, eng.ljp, eng.ntypes
end

# Blocks per super-cluster: enough blocks for about two full waves of
# 64-thread blocks (at most 16 per SM), never more than 32 per super-cluster.
function _split_factor(NS::Integer)
    nsm = _device_caps()[1]
    return Int32(clamp(cld(32 * nsm, max(NS, 1)), 1, 32))
end

function _split_factor_prune(NS::Integer)
    nsm = _device_caps()[1]
    return Int32(clamp(cld(8 * nsm, max(NS, 1)), 1, 16))
end

# Hardware-agnostic split factor for 128-thread (4-warp) direct-space CTAs: sizes total CTAs
# from dynamic SM count and register-limited CTA residency per SM (`CUDA.attribute`) so small
# systems fill the GPU, medium systems (10k–30k atoms) avoid over-splitting into 16 CTAs/S,
# and large systems stay at full wave occupancy.
function _split_factor_128(NS::Integer)
    nsm, rblk, _, _, rsm, bsm = _device_caps()
    mr = min(72, rblk ÷ (2 * SUPER))
    cta_per_sm = max(1, min(bsm, rsm ÷ (mr * 2 * SUPER)))
    ns = max(Int(NS), 1)
    max_ks = ns >= nsm ? 8 : 16
    target_ctas = 4 * cta_per_sm * nsm
    return Int32(prevpow(2, clamp(cld(target_ctas, ns), 1, max_ks)))
end

# Hardware-agnostic split factors for interleaved direct-space CTAs:
# interleaved striding supports arbitrary integer split counts (no power-of-two rounding),
# targeting ~4 full GPU waves of register-limited CTAs/SM.
function _split_factor_64(NS::Integer, mr::Integer)
    nsm, rblk, _, _, rsm, bsm = _device_caps()
    mr_eff = mr > 0 ? min(Int(mr), rblk ÷ SUPER) : min(72, rblk ÷ SUPER)
    cta_per_sm = max(1, min(bsm, rsm ÷ (mr_eff * SUPER)))
    ns = max(Int(NS), 1)
    max_ks = ns >= nsm ? 8 : 16
    target_ctas = 4 * cta_per_sm * nsm
    return Int32(clamp(cld(target_ctas, ns), 2, max_ks))
end

function _split_factor_128_interleaved(NS::Integer, mr::Integer)
    nsm, rblk, _, _, rsm, bsm = _device_caps()
    mr_eff = mr > 0 ? min(Int(mr), rblk ÷ (2 * SUPER)) : min(72, rblk ÷ (2 * SUPER))
    cta_per_sm = max(1, min(bsm, rsm ÷ (mr_eff * 2 * SUPER)))
    ns = max(Int(NS), 1)
    max_ks = ns >= nsm ? 8 : 16
    target_ctas = (15 * cta_per_sm * nsm) ÷ 4
    return Int32(clamp(cld(target_ctas, ns), 1, max_ks))
end

function _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                  ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                  ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                  vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                  vcap::Val{CAP}) where {LJK,LJEXCL,DISP,CAP}
    th = (LJK == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    if high_carve
        kobj = mr == 64 ? (@cuda launch=false maxregs=64 _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)) :
               mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)) :
               mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)) :
                          (@cuda launch=false _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap))
        _configure_f32shift_carveout!(kobj)
        kobj(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
             ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap;
             threads=th, blocks=(ks, ns))
    elseif mr == 64
        @cuda threads=th blocks=(ks, ns) maxregs=64 _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    elseif mr == 72
        @cuda threads=th blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    elseif mr > 0
        @cuda threads=th blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    else
        @cuda threads=th blocks=(ks, ns) _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    end
    return nothing
end

function _launch_f32shift_fast_disp!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                     vlj::Val{LJK}, ljx::Bool, is_disp::Bool, vcap::Val{CAP}) where {LJK,CAP}
    if ljx
        if is_disp
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(true), Val(true), vcap)
        else
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(true), Val(false), vcap)
        end
    else
        if is_disp
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(false), Val(true), vcap)
        else
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(false), Val(false), vcap)
        end
    end
    return nothing
end

function _launch_f32shift_v3_cap!(args, ns::Int, ks::Int, mr::Int, ::Val{CAP}, high_carve::Bool) where {CAP}
    if high_carve
        kobj = mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))) :
               mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))) :
                          (@cuda launch=false _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP)))
        _configure_f32shift_carveout!(kobj)
        kobj(args..., Val(CAP); threads=2*SUPER, blocks=(ks, ns))
    elseif mr == 72
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    elseif mr > 0
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    else
        @cuda threads=2*SUPER blocks=(ks, ns) _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    end
    return nothing
end

function _launch_f32shift_split!(eng::ClusterPairEngine{Float32}, rp2::Float32, mr::Int,
                                 ljk_use::Int, n_arg::Int32)
    L = eng.list
    fc_data = eng.use_fixed64 ? eng.fc_i64 : eng.fc
    fc_scale = eng.fixed_scale
    fc_stride = Int32(size(fc_data, 1))
    c_r2 = _fast_coul_r2_arg(eng.coul)
    d_r2 = eng.dispersion ? _fast_disp_r2_arg(eng.disp) : eng.disp
    mr_clean = if mr <= 0
        0
    elseif eng.dispersion && ljk_use == LJ_TABLE_SHARED
        min(72, mr)
    else
        min(64, mr)
    end
    ks_clean = Int(_split_factor_64(L.NSmax, mr_clean))
    bl_slow = min(max(1, cld(L.slow_cap, 4)), 12 * Int(_device_caps()[1]))
    vlj = ljk_use == LJ_UNIFORM ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    vljx = eng.lj_excluded ? Val(true) : Val(false)
    vd = eng.dispersion ? Val(true) : Val(false)
    vf64 = eng.use_fixed64 ? Val(true) : Val(false)
    _launch_f32shift_split_k!(fc_data, fc_scale, fc_stride,
                              L.posq, L.ts, L.s6, L.sciw, L.cjw, L.m8w_fast, L.slow_tiles, L.counts, L.geom,
                              eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_r2, d_r2, eng.ljsw, rp2,
                              L.NSmax, ks_clean, mr_clean, bl_slow, vlj, vljx, vd, vf64)
    return nothing
end

function _launch_f32shift_pairs!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                 trace::Bool, same_rc::Bool, ::Val{EM}) where {EM}
    L = eng.list
    L.NSmax == 0 && return nothing
    ks = Int(_split_factor_128(L.NSmax))
    ks_sh = Int32(trailing_zeros(ks))
    is_mono = (!eng.coulomb || _is_mono_poly(eng.coul)) && (!eng.dispersion || _is_mono_poly(eng.disp))
    mr = is_mono ? _f32shift_maxregs() : 0

    ljk_use = eng.ljk_act
    ljp_arg = eng.ljp_act
    n_arg = eng.n_act
    cap = 256
    high_carve = false
    sljp2_on = false
    if ljk_use == LJ_TABLE_SHARED
        sljp2_on = (EM === :none || (EM === :scalar && eng.sljp2_scalar_ok)) &&
                   same_rc && eng.coulomb && (_lj_switch_mode(eng.ljsw) != 2)
        if sljp2_on
            # SLJP2 reads `ljp2` directly via `LDG.64` from L1/RO cache (zero `sljp4` SMEM)
            cap = 256
            high_carve = false
        else
            nn = Int(eng.n_act) * Int(eng.n_act)
            cap = nn <= 256 ? 256 : (nn <= 400 ? 400 : (nn <= 576 ? 576 : 1024))
            est_smem = max(3072, 2128 + cap * 16)
            _, _, max_smem_blk, max_smem_opt, rsm, bsm = _device_caps()
            cta_per_sm = max(1, min(bsm, rsm ÷ (max(mr, 64) * 2 * SUPER)))
            if est_smem <= max_smem_blk
                high_carve = (max_smem_opt > max_smem_blk) && (cta_per_sm * est_smem > (max_smem_opt ÷ 2))
            else
                if eng.ljk == LJ_SEPARABLE
                    ljk_use = LJ_SEPARABLE
                    ljp_arg = eng.ljp
                    n_arg = eng.ntypes
                elseif eng.ljk == LJ_LB_SHARED
                    ljk_use = LJ_LB_SHARED
                    ljp_arg = eng.lb_ljp_act
                else
                    ljk_use = LJ_TABLE_GLOBAL
                    ljp_arg = eng.ljp_act
                end
                cap = 256
            end
        end
    elseif ljk_use == LJ_LB_SHARED
        ljp_arg = eng.lb_ljp_act
    elseif ljk_use == LJ_TABLE_GLOBAL
        ljp_arg = eng.ljp_act
    else
        ljp_arg = eng.ljp
        n_arg = eng.ntypes
    end

    # Ultra-lean dedicated production force path (`EM === :none`, `trace=false`, `same_rc`,
    # `SWM=0` or `:force_switch` `SWM=1` without lattice dispersion):
    # Tile-split clean fast kernel (`NWARP=2, maxregs=64`, `0 B` spill) + flat 1-warp/tile slow kernel
    # when running on the live working list (`m8w === L.m8w`); falls back to unified `f32shift_fast!`
    # for scratch working lists (`SWM=0`) or `v3!` (`SWM=1`).
    swm = _lj_switch_mode(eng.ljsw)
    if EM === :none && !trace && same_rc && eng.coulomb &&
       (swm == 0 || (swm == 1 && !eng.dispersion)) &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED)
        sciw, cjw, m8w, xidw = lst
        if m8w === L.m8w && L.slow_cap > 0 && !(eng.dispersion && ljk_use == LJ_TABLE_SHARED)
            _launch_f32shift_split!(eng, rp2, mr, ljk_use, n_arg)
            return nothing
        end
        if swm == 0
            fc = _slot_forces(eng)
            c_fast = _fast_coul_arg(eng.coul)
            d_fast = eng.dispersion ? _fast_disp_arg(eng.disp) : eng.disp
            if ljk_use == LJ_UNIFORM
                mr_fast = mr > 0 ? min(64, mr) : 0
                ks_fast = Int(_split_factor_64(L.NSmax, mr_fast))
                _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_fast, d_fast,
                                            Int32(0), rp2, L.NSmax, ks_fast, mr_fast, false,
                                            Val(LJ_UNIFORM), eng.lj_excluded, eng.dispersion, Val(256))
            else
                ks_fast = Int(_split_factor_128_interleaved(L.NSmax, mr))
                _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_fast, d_fast,
                                            Int32(0), rp2, L.NSmax, ks_fast, mr, false,
                                            Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(256))
            end
            return nothing
        end
    end

    if EM === :none && !trace && !same_rc && eng.coulomb && _lj_switch_mode(eng.ljsw) == 0 &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED)
        _launch_f32shift_dualrc_disp!(eng, lst, rp2, mr, ljk_use, n_arg) && return nothing
    end

    if EM === :scalar && !trace && same_rc && eng.coulomb && _lj_switch_mode(eng.ljsw) == 0 &&
       (ljk_use == LJ_UNIFORM || (ljk_use == LJ_TABLE_SHARED && sljp2_on))
        _launch_f32shift_fast_scalar!(eng, lst, rp2, mr, ljk_use, n_arg)
        return nothing
    end

    c_v3 = (EM === :none && eng.coulomb) ? _fast_coul_arg(eng.coul) : eng.coul
    d_v3 = (EM === :none && eng.dispersion) ? _fast_disp_arg(eng.disp) : eng.disp
    em_v3 = (EM === :scalar && ljk_use == LJ_TABLE_SHARED && sljp2_on) ? Val(:scalar_sljp2) : Val(EM)
    f32_args = (_slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12, lst..., L.masks, L.counts,
                L.geom, ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
                c_v3, d_v3, eng.ljsw, ks_sh, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
                eng.vtrace, Val(trace), Val(eng.dispersion), Val(same_rc), em_v3)
    if cap == 256
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(256), high_carve)
    elseif cap == 400
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(400), high_carve)
    elseif cap == 576
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(576), high_carve)
    else
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(1024), high_carve)
    end
    return nothing
end

function _launch_cluster_kernel!(args, m8out, rp2::T, vlj::Val{LJK}, vljx, vc, ve::Val{E}, vs, vp::Val{PRUNE},
                                 NS, vtr, vt, vd::Val{DISP}, vsame) where {T,LJK,E,PRUNE,DISP}
    NS == 0 && return nothing
    if !PRUNE
        if E
            k = max(Int32(1), _split_factor(NS) ÷ Int32(2))
            if T === Float32
                if k == 1
                    @cuda threads=2*SUPER blocks=NS maxregs=96 _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
                else
                    @cuda threads=2*SUPER blocks=NS * k maxregs=96 _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
                end
            else
                if k == 1
                    @cuda threads=2*SUPER blocks=NS _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
                else
                    @cuda threads=2*SUPER blocks=NS * k _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
                end
            end
        else
            k = _split_factor(NS)
            if T === Float32 && !(DISP && LJK == LJ_TABLE_SHARED)
                if k == 1
                    @cuda threads=SUPER blocks=NS maxregs=64 _cluster_pair_kernel!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, Val(false), vtr, vt, vd, vsame)
                else
                    @cuda threads=SUPER blocks=NS * k maxregs=64 _cluster_pair_kernel!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, Val(false), vtr, vt, vd, vsame)
                end
            else
                if k == 1
                    @cuda threads=SUPER blocks=NS _cluster_pair_kernel!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, Val(false), vtr, vt, vd, vsame)
                else
                    @cuda threads=SUPER blocks=NS * k _cluster_pair_kernel!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, Val(false), vtr, vt, vd, vsame)
                end
            end
        end
        return nothing
    end
    k = _split_factor(NS)
    if k == 1
        @cuda threads=SUPER blocks=NS _cluster_pair_kernel!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vp, vtr, vt, vd, vsame)
    else
        @cuda threads=SUPER blocks=NS * k _cluster_pair_kernel!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vp, vtr, vt, vd, vsame)
    end
    return nothing
end

# ---------- enqueue_pairs! & enqueue_scatter! ----------

function enqueue_pairs!(eng::ClusterPairEngine{T}, compute_energy::Bool, ::Val{PRUNE};
                        trace::Bool=false) where {T,PRUNE}
    L = eng.list
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (L.sciw, L.cjw, L.m8w, L.xidw)
    same_rc = eng.same_rc
    use_f32s = _use_f32_shift_active(eng)
    if use_f32s && !PRUNE && !compute_energy
        _launch_f32shift_pairs!(eng, lst, rp2, trace, same_rc, Val(:none))
        return nothing
    end
    ljk_fb, ljp_fb, n_fb = _fallback_lj_args(eng)
    cx, cy, cz = use_f32s ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    args = (_slot_forces(eng), eng.Ec, eng.Vc, cx, cy, cz, L.qs, L.ts, L.s6, L.s12, lst..., L.masks,
            L.counts, L.geom, ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw)
    _launch_cluster_kernel!(args, L.m8o, rp2, Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
                            Val(compute_energy), Val(eng.irc6 != zero(T)), Val(PRUNE), L.NSmax, eng.vtrace, Val(trace),
                            Val(eng.dispersion), Val(same_rc))
    return nothing
end

# Unified `Val{EM}` (`:none`, `:scalar`, `:full`) dispatch on `ClusterPairEngine`
function enqueue_pairs!(eng::ClusterPairEngine{T}, ::Val{EM}, vp::Val{PRUNE}=Val(false);
                        trace::Bool=false) where {T,EM,PRUNE}
    EM === :none && return enqueue_pairs!(eng, false, vp; trace)
    EM === :full && return enqueue_pairs!(eng, true, vp; trace)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    @cuda threads=1 blocks=1 _zero_f64_kernel!(eng.E_scalar)
    L.NSmax == 0 && return nothing
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (L.sciw, L.cjw, L.m8w, L.xidw)
    same_rc = eng.same_rc
    use_f32s = _use_f32_shift_active(eng)
    if use_f32s && !PRUNE
        _launch_f32shift_pairs!(eng, lst, rp2, trace, same_rc, Val(:scalar))
        return nothing
    end
    ljk_fb, ljp_fb, n_fb = _fallback_lj_args(eng)
    cx, cy, cz = use_f32s ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    k = _split_factor(L.NSmax)
    args = (_slot_forces(eng), eng.E_scalar, cx, cy, cz, L.qs, L.ts, L.s6, L.s12, lst..., L.masks,
            L.counts, L.geom, ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw,
            k, L.m8o, rp2, Val(k != Int32(1)), Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
            Val(eng.irc6 != zero(T)), vp, eng.vtrace, Val(trace), Val(eng.dispersion), Val(same_rc))
    @cuda threads=SUPER blocks=(L.NSmax * Int(k)) _cluster_pair_kernel_scalar!(args...)
    return nothing
end

# Slot buffers → storage order (overwriting the force slot), self energy, the
# scaled/out-of-list exception pairs and the bond-exclusion corrections.
function enqueue_scatter!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy::Bool;
                          trace::Bool=false, add::Bool=false) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    @cuda threads=th blocks=bl _scatter_kernel!(fx, fy, fz, Epot, V, _slot_forces(eng), eng.Ec, eng.Vc, L.perm,
                                                charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                Val(compute_energy), Val(charged), Val(add),
                                                L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_kernel!(fx, fy, fz, Epot, V, L.pi, L.pj, L.pc, rx, ry, rz, q,
                                                         eng.coul.C, L.geom, L.counts, Val(compute_energy),
                                                         trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_lj_nz), 256)))
        typ_arr = c !== nothing ? c.typ : L.ones
        ljk_restore = eng.ljk == LJ_LB_SHARED ? LJ_TABLE_GLOBAL : eng.ljk
        @cuda threads=th blocks=bl _lj_restore_kernel!(fx, fy, fz, Epot, V,
                                                       L.lji, L.ljj, L.ljs, L.ljin, rx, ry, rz,
                                                       typ_arr, eng.s6t, eng.ljp, eng.ntypes, L.geom, L.counts,
                                                       eng.disp, eng.ljsw, Val(ljk_restore), Val(compute_energy),
                                                       Val(eng.dispersion), trace ? eng.vtrace : nothing)
    end
    if c !== nothing && compute_energy && charged && c.coul_shift !== nothing && eng.coul.eshift != zero(T)
        th, bl = _launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl _coulomb_shift_kernel!(Epot, c.coul_shift..., rx, ry, rz, q, eng.coul.C,
                                                          eng.coul.rc2, eng.coul.eshift, L.geom, L.counts)
    end
    return nothing
end

function enqueue_scatter!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V, ::Val{EM};
                          trace::Bool=false, add::Bool=false) where {T,EM}
    EM === :none && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, false; trace, add)
    EM === :full && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, true; trace, add)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    @cuda threads=th blocks=bl _scatter_scalar_kernel!(fx, fy, fz, eng.E_scalar, _slot_forces(eng), L.perm,
                                                       charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                       Val(charged), Val(add),
                                                       L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_scalar_kernel!(fx, fy, fz, eng.E_scalar, L.pi, L.pj, L.pc,
                                                                rx, ry, rz, q, eng.coul.C, L.geom, L.counts,
                                                                trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_lj_nz), 256)))
        typ_arr = c !== nothing ? c.typ : L.ones
        ljk_restore = eng.ljk == LJ_LB_SHARED ? LJ_TABLE_GLOBAL : eng.ljk
        @cuda threads=th blocks=bl _lj_restore_scalar_kernel!(fx, fy, fz, eng.E_scalar,
                                                              L.lji, L.ljj, L.ljs, L.ljin, rx, ry, rz,
                                                              typ_arr, eng.s6t, eng.ljp, eng.ntypes, L.geom, L.counts,
                                                              eng.disp, eng.ljsw, Val(ljk_restore), Val(eng.dispersion),
                                                              trace ? eng.vtrace : nothing)
    end
    if c !== nothing && charged && c.coul_shift !== nothing && eng.coul.eshift != zero(T)
        th, bl = _launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl _coulomb_shift_scalar_kernel!(eng.E_scalar, c.coul_shift..., rx, ry, rz, q,
                                                                 eng.coul.C, eng.coul.rc2, eng.coul.eshift,
                                                                 L.geom, L.counts)
    end
    return nothing
end

# ---------- device-decided list maintenance (decide / build / prune) ----------
# One step = decide → [rebuild] → pack → [pruning pass + compaction] → plain
# pass (skipped after a pruning pass) → scatter, with the bracketed parts as
# conditional graph nodes on `counts[CL_BUILD]` / `counts[CL_PRUNE]`
# (`NeighborLists.flag_conditional_graph`). Same decisions as `update_list!`:
# rebuild when a particle moved more than skin/2 since the build (or on
# request), prune when one moved more than prune_buffer/2 since the last prune
# or after a rebuild.

function _decide_kernel!(counts, flags, nstlist::Int32, nstprune::Int32, steps, sidx::Int32)
    @inbounds begin
        anyr = reinterpret(Float32, flags[1]); br = reinterpret(Float32, flags[2])
        if nstlist > Int32(0)
            # fixed intervals (statistical buffer, GROMACS-style): rebuild every nstlist and prune every
            # nstprune decisions; requests (setup, box changes) and non-finite motion still rebuild.
            # With `steps`, the schedule follows that step counter (host-scheduled steps: the host
            # launches graphs without a decision between scheduled steps).
            k = counts[CL_DSTEP]; counts[CL_DSTEP] = k + Int32(1)
            if steps !== nothing
                period = nstprune > Int32(0) ? Int64(nstlist) * Int64(nstprune) : Int64(nstlist)
                k = Int32(steps[sidx] % period)
            end
            build = (k % nstlist == Int32(0)) | (counts[CL_REQUEST] != Int32(0)) | !isfinite(br)
            prune = build | (nstprune > Int32(0) && k % nstprune == Int32(0))
        else
            build = (br > 1.0f0) | (counts[CL_REQUEST] != Int32(0))
            prune = build | (anyr > 1.0f0)
        end
        counts[CL_BUILD] = Int32(build); counts[CL_PRUNE] = Int32(prune)
        counts[CL_REQUEST] = Int32(0)
        counts[CL_NBUILD] += Int32(build); counts[CL_NPRUNE] += Int32(prune)
        flags[1] = UInt32(0); flags[2] = UInt32(0)        # ready for the next step's atomic max
    end
    return
end

_steps(::Nothing) = (nothing, Int32(0))
_steps(step::Tuple) = (step[1], Int32(step[2]))

"""Device rebuild/prune decision at the current coordinates (no host read). `fixed=false`: the
displacement triggers even with fixed list intervals (evaluations outside the step schedule)."""
function enqueue_decide!(eng::ClusterPairEngine{T}, rx, ry, rz; fixed::Bool=true, step=nothing) where {T}
    L = eng.list
    th, bl = _launch1(L.N)
    @cuda threads=th blocks=bl _displacement_kernel!(L.flags, rx, ry, rz, L.rx0, L.ry0, L.rz0, L.px0, L.py0, L.pz0,
                                                     L.geom, T(eng.skin / 2)^2, T(eng.prune_buffer / 2)^2)
    @cuda threads=1 blocks=1 _decide_kernel!(L.counts, L.flags, fixed ? L.nstlist : Int32(0), L.nstprune, _steps(step)...)
    return nothing
end

"""Device rebuild/prune decision from displacement maxima a fused integration kernel
already reduced into `flags` (the rigid-water fast path)."""
function enqueue_decide_only!(eng::ClusterPairEngine; step=nothing)
    L = eng.list
    @cuda threads=1 blocks=1 _decide_kernel!(L.counts, L.flags, L.nstlist, L.nstprune, _steps(step)...)
    return nothing
end

@inline function _seg_typ_arg(eng::ClusterPairEngine)
    c = eng.corrections
    if c !== nothing && hasproperty(c, :typ) && c.typ isa CuVector{Int32} && length(c.typ) == eng.list.N
        return c.typ
    end
    src = eng.source
    if src isa Tuple && length(src) >= 12
        t = src[12]
        if t isa CuVector{Int32} && length(t) == eng.list.N
            return t
        end
    end
    return nothing
end

"""Rebuild body (conditional on `counts[CL_BUILD]`)."""
function enqueue_build!(eng::ClusterPairEngine, rx, ry, rz; typ=_seg_typ_arg(eng))
    # Intra-C8 zero-LJ segregation yields 43–49% zero-LJ J4 halves (skipping dispersion
    # polynomials, LB/global LJ lookups, and enabling warp-uniform `has_d` in LJPME mesh
    # spread/gather), while trading ~4% wider per-J4 z-extents in `_prune_aabb_f32_kernel!`.
    # Auto-enable where per-pair LJ/dispersion cost exceeds that AABB trade-off (LJPME
    # multi-type dispersion or heavy LB/global LJ tables); keep z-bisected J4 halves for
    # lightweight plain truncated-LJ tables and uniform LJ.
    heavy_lj = eng.dispersion || (eng.ljk_act == LJ_LB_SHARED) || (eng.ljk_act == LJ_TABLE_GLOBAL)
    seg = eng.has_zero_lj && heavy_lj && (eng.ljk_act != LJ_UNIFORM) && typ !== nothing
    build!(eng.list, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj,
           disp=eng.dispersion, coul=eng.coulomb, safe_pad=_safe_pad(eng),
           typ=typ, has_lj_t=eng.has_lj_t, seg_zlj=seg)
    return nothing
end

"""Pruning body (conditional on `counts[CL_PRUNE]`): prune reference, distance-only pruning pass
over the outer list, compaction. The pass computes no forces: the caller
enqueues the plain pair pass on the new working list before scattering."""
function enqueue_prune!(eng::ClusterPairEngine{T}, rx, ry, rz;
                        mark::Union{Nothing,Bool}=nothing,
                        geom=eng.list.geom,
                        dst_wlist=nothing) where {T}
    L = eng.list
    sciw, cjw, m8w, xidw = dst_wlist === nothing ? (L.sciw, L.cjw, L.m8w, L.xidw) : dst_wlist
    # Fixed list intervals decide by schedule, so graph steps skip the prune references.
    # Evaluations outside the schedule decide by displacement from them (`enqueue_decide!(…;
    # fixed=false)`) and pass `mark=true`.
    (mark === nothing ? L.nstlist == 0 : mark) && mark_pruned!(L, rx, ry, rz)
    NS = L.NSmax
    if _use_f32_shift_active(eng)
        th, bl = _launch1(L.nslot)
        @cuda threads=th blocks=bl _update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq,
                                                            Int32(CLUSTER * NS), Int32(NS))
        kp = prevpow(2, Int(_split_factor_prune(NS)))
        kp_sh = Int32(trailing_zeros(kp))
        if dst_wlist === nothing && L.slow_cap > 0
            @cuda threads=2*SUPER blocks=(NS, kp) _prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                                                                          L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                          L.counts, geom, T(eng.rmax + eng.prune_buffer), kp_sh,
                                                                          Val(true))
        else
            @cuda threads=2*SUPER blocks=(NS, kp) _prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                                                                          L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                          L.counts, geom, T(eng.rmax + eng.prune_buffer), kp_sh,
                                                                          Val(false))
        end
        if NS <= 16384
            @cuda threads=256 blocks=1 _scan_sciw_1block_kernel!(sciw, L.cntc, Int32(NS))
        else
            incl = scan!(L.scan_sc, L.cntc)
            t, b = _launch1(NS)
            @cuda threads=t blocks=b _offsets_kernel!(sciw, incl)
        end
        if dst_wlist === nothing && L.slow_cap > 0
            @cuda threads=128 blocks=cld(NS, 4) _compact_from_cjf_split_kernel!(
                cjw, m8w, L.m8w_fast, xidw, L.slow_tiles, Int32(L.slow_cap), sciw,
                L.counts, L.cjf, L.m8o, L.xido, L.masks, L.scio)
        else
            @cuda threads=128 blocks=cld(NS, 4) _compact_from_cjf_kernel!(L.cntc, cjw, m8w, xidw, sciw,
                                                                          L.counts, L.cjf, L.m8o, L.xido, L.scio, Val(true))
        end
        return nothing
    end
    cx, cy, cz = (L.xs, L.ys, L.zs)
    k = _split_factor_prune(NS)
    if k == 1
        @cuda threads=4*SUPER blocks=NS _prune_only_kernel_fast!(L.m8o, cx, cy, cz, L.qs, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                 L.counts, geom, T(eng.rmax + eng.prune_buffer)^2, Int32(1), Val(4), Val(false))
    else
        @cuda threads=4*SUPER blocks=NS * k _prune_only_kernel_fast!(L.m8o, cx, cy, cz, L.qs, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                     L.counts, geom, T(eng.rmax + eng.prune_buffer)^2, k, Val(4), Val(true))
    end
    compact!(L, L.m8o, sciw, cjw, m8w, xidw)
    return nothing
end
