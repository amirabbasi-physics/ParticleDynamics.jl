# =========================
#   ClusterPairEngine Kernel Launch Wrappers, Heuristics & Device-Decided Enqueue
# =========================

# ---------- slot packing launchers ----------

@inline _use_ts8(eng::ClusterPairEngine) =
    Int(eng.n_act) <= 255 && eng.ljk != LJ_MIXED && eng.ljk != LJ_TABLE_GLOBAL

function _pack!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ) where {T}
    L = eng.list; th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs; typ_arg = typ === nothing ? L.ones : typ
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    use_f32s = _use_f32_shift_active(eng)
    @cuda threads=th blocks=bl _pack_lj_compact_kernel!(L.xs, L.ys, L.zs, L.posq, L.bcx_f, L.bcy_f, L.bcz_f,
                                                        L.qs, L.ts, L.ts8, L.s6, L.s12, L.perm,
                                                        rx, ry, rz, qq, typ_arg, eng.s6t, eng.s12t, eng.typ_map,
                                                        L.geom, L.counts, Val(charged), Val(eng.ljk == LJ_SEPARABLE),
                                                        Val(false), Val(eng.ljk == LJ_MIXED), Val(disptab),
                                                        Val(use_f32s), Val(mask_zlj), Val(_use_ts8(eng)), Val(L.triclinic))
    _is_custom_pair(eng) && _pack_custom_slot_ctx!(eng, typ_arg)
    return nothing
end

function _pack_static!(eng::ClusterPairEngine{T}, q, typ) where {T}
    L = eng.list; th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs; typ_arg = typ === nothing ? L.ones : typ
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    write_qs = !_use_f32_shift_active(eng)
    @cuda threads=th blocks=bl _pack_static_compact_kernel!(L.qs, L.ts, L.ts8, L.s6, L.s12, L.perm, qq, typ_arg, eng.s6t, eng.s12t,
                                                            eng.typ_map, L.counts, Val(charged),
                                                            Val(eng.ljk == LJ_SEPARABLE), Val(eng.ljk == LJ_MIXED),
                                                            Val(disptab), Val(mask_zlj), Val(write_qs), Val(_use_ts8(eng)))
    _is_custom_pair(eng) && _pack_custom_slot_ctx!(eng, typ_arg)
    return nothing
end

function _pack_coords!(eng::ClusterPairEngine{T}, rx, ry, rz, q; geom=eng.list.geom, aabb::Bool=false) where {T}
    L = eng.list; th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing; qq = charged ? q : L.qs
    if _use_f32_shift_active(eng)
        if aabb
            @cuda threads=th blocks=bl _pack_posq_aabb_f32_kernel!(L.posq, L.bb_lo, L.bb_hi, L.cntc,
                                                                   L.bcx_f, L.bcy_f, L.bcz_f, L.perm,
                                                                   rx, ry, rz, qq, geom, L.counts, Int32(L.NSmax),
                                                                   Val(charged), Val(L.triclinic))
        else
            @cuda threads=th blocks=bl _pack_posq_f32_kernel!(L.posq, L.bcx_f, L.bcy_f, L.bcz_f, L.perm,
                                                              rx, ry, rz, qq, geom, L.counts, Val(charged), Val(L.triclinic))
        end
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
                                  vcap::Val{CAP}, vh::Val{HAS_DC6}=Val(true);
                                  triclinic::Bool=false) where {LJK,LJEXCL,DISP,CAP,HAS_DC6}
    th = (LJK == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    vtri = triclinic ? Val(true) : Val(false)
    a = (fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom, ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap, vh, vtri)
    kobj = mr == 64 ? (@cuda launch=false maxregs=64 _cluster_pair_kernel_f32shift_fast!(a...)) :
           mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_fast!(a...)) :
           mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_fast!(a...)) :
                      (@cuda launch=false _cluster_pair_kernel_f32shift_fast!(a...))
    high_carve && _configure_f32shift_carveout!(kobj)
    kobj(a...; threads=th, blocks=(ks, ns))
    return nothing
end

function _launch_f32shift_fast_disp!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                     vlj::Val{LJK}, ljx::Bool, is_disp::Bool, vcap::Val{CAP},
                                     has_dc6::Bool=true; triclinic::Bool=false) where {LJK,CAP}
    _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                             ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                             ns, ks, mr, high_carve, vlj, Val(ljx), Val(is_disp), vcap, Val(is_disp && has_dc6);
                             triclinic=triclinic)
    return nothing
end

function _launch_f32shift_v3_cap!(args, ns::Int, ks::Int, mr::Int, ::Val{CAP}, high_carve::Bool; triclinic::Bool=false) where {CAP}
    vtri = triclinic ? Val(true) : Val(false)
    kobj = mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP), vtri)) :
           mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP), vtri)) :
                      (@cuda launch=false _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP), vtri))
    high_carve && _configure_f32shift_carveout!(kobj)
    kobj(args..., Val(CAP), vtri; threads=2*SUPER, blocks=(ks, ns))
    return nothing
end

function _launch_f32shift_split!(eng::ClusterPairEngine{Float32}, rp2::Float32, mr::Int,
                                 ljk_use::Int, n_arg::Int32; trace::Bool=false)
    L = eng.list; _ensure_slow_stream!(eng)
    fc_data = _slot_fc_data(eng); fc_scale = _slot_force_scale(eng); fc_stride = Int32(size(fc_data, 1))
    c_r2 = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq) : eng.coul
    d_r2 = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    lj_u_arg = ljk_use == LJ_UNIFORM ? eng.lj_uniform : (0.0f0, 0.0f0, eng.lrc2u, 0.0f0)
    use_4w, mr_clean, ctab_cap, dtab_cap, ljp2_cap, share_ku, ljp2_arg =
        _select_split_launch_cfg(eng, c_r2, d_r2, ljk_use, mr)
    ks_clean = use_4w ? Int(_split_factor_128_interleaved(L.NSmax, mr_clean)) : Int(_split_factor_64(L.NSmax, mr_clean))
    bl_slow = min(max(1, cld(L.slow_cap, 4)), 12 * Int(_device_caps()[1]))
    vlj = ljk_use == LJ_UNIFORM ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    vljx = Val(eng.lj_excluded); vd = Val(eng.dispersion); vacc = _slot_accum_val(eng)
    vc = Val(eng.coulomb); vh = Val(eng.dispersion && eng.has_dc6)
    vnw = use_4w ? Val(4) : Val(2)
    vct = ctab_cap == 32 ? Val(32) : (ctab_cap == 64 ? Val(64) : Val(0))
    vdt = dtab_cap == 32 ? Val(32) : (dtab_cap == 64 ? Val(64) : Val(0))
    vlp = ljp2_cap == 100 ? Val(100) : (ljp2_cap == 256 ? Val(256) : (ljp2_cap == 400 ? Val(400) : Val(0)))
    vsku = Val(share_ku); ts_arg = _use_ts8(eng) ? L.ts8 : L.ts; sci_arg = _wlist_sci(L)
    _launch_f32shift_split_k!(fc_data, fc_scale, fc_stride,
                              L.posq, ts_arg, L.s6, sci_arg, L.cjw, L.m8w_fast, L.slow_tiles, L.counts, L.geom,
                              ljp2_arg, eng.s6t_act, lj_u_arg, n_arg, c_r2, d_r2, eng.ljsw, rp2,
                              L.NSmax, ks_clean, mr_clean, bl_slow, vlj, vljx, vd, vacc, vc, vh,
                              vnw, vct, vdt, vlp, vsku, eng.vtrace, Val(trace);
                              slow_stream=eng.slow_stream, slow_ev_start=eng.slow_ev_start, slow_ev_done=eng.slow_ev_done)
    return nothing
end

function _launch_f32shift_pairs!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                 trace::Bool, same_rc::Bool, ::Val{EM}) where {EM}
    L = eng.list
    L.NSmax == 0 && return nothing
    ks = Int(_split_factor_128(L.NSmax))
    ks_sh = Int32(trailing_zeros(ks))
    is_mono = (!eng.coulomb || _is_mono_poly(eng.coul) || eng.coul_tab !== nothing) &&
              (!eng.dispersion || _is_mono_poly(eng.disp) || eng.disp_tab !== nothing)
    mr = is_mono ? _f32shift_maxregs() : 0

    ljk_use = eng.ljk_act
    ljp_arg = eng.ljp_act
    n_arg = eng.n_act
    cap = 256
    high_carve = false
    sljp2_on = false
    swm = _lj_switch_mode(eng.ljsw)
    if ljk_use == LJ_TABLE_SHARED
        sljp2_on = (EM === :none || (EM === :scalar && eng.sljp2_scalar_ok)) && same_rc
        if sljp2_on
            # SLJP2 reads `ljp2` directly via `LDG.64` from L1/RO cache (zero `sljp4` SMEM),
            # including branchless `:potential_switch` (`SWM == 2`) in `fast_clean!`/`slow_flat!`/`dualrc!`.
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
    # `SWM ∈ {0,1,2}` without dispersion or `SWM == 0` with lattice dispersion, charged or uncharged):
    # Tile-split clean fast kernel (`NWARP=2, 0 B` spill) + flat 1-warp/tile slow kernel
    # when running on the live working list (`m8w === L.m8w`).
    if EM === :none && same_rc &&
       (swm == 0 || ((swm == 1 || swm == 2) && !eng.dispersion)) &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED)
        sciw, cjw, m8w, xidw = lst
        if m8w === L.m8w && L.slow_cap > 0
            _launch_f32shift_split!(eng, rp2, mr, ljk_use, n_arg; trace)
            return nothing
        end
        if !trace && swm == 0 && eng.coulomb
            fc = _slot_forces(eng)
            c_fast = _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq)
            d_fast = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
            if ljk_use == LJ_UNIFORM
                mr_fast = mr > 0 ? (L.triclinic ? mr : min(64, mr)) : 0
                ks_fast = Int(_split_factor_64(L.NSmax, mr_fast))
                _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_fast, d_fast,
                                            Int32(0), rp2, L.NSmax, ks_fast, mr_fast, false,
                                            Val(LJ_UNIFORM), eng.lj_excluded, eng.dispersion, Val(256), eng.has_dc6;
                                            triclinic=L.triclinic)
            else
                ks_fast = Int(_split_factor_128_interleaved(L.NSmax, mr))
                _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_fast, d_fast,
                                            Int32(0), rp2, L.NSmax, ks_fast, mr, false,
                                            Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(256), eng.has_dc6;
                                            triclinic=L.triclinic)
            end
            return nothing
        end
    end

    if EM === :none && !same_rc && eng.coulomb &&
       (swm == 0 || ((swm == 1 || swm == 2) && !eng.dispersion)) &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED)
        _launch_f32shift_dualrc_disp!(eng, lst, rp2, mr, ljk_use, n_arg; trace) && return nothing
    end

    if EM === :scalar && !trace &&
       (swm == 0 || ((swm == 1 || swm == 2) && !eng.dispersion)) &&
       (ljk_use == LJ_UNIFORM || (ljk_use == LJ_TABLE_SHARED && eng.sljp2_scalar_ok)) &&
       (same_rc || (ljk_use == LJ_UNIFORM ? (eng.lj_uniform[3] > 0.0f0) : (eng.lrc2u > 0.0f0)))
        _launch_f32shift_fast_scalar!(eng, lst, rp2, mr, ljk_use, n_arg)
        return nothing
    end

    c_v3 = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, EM === :none) : eng.coul
    d_v3 = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, EM === :none) : eng.disp
    em_v3 = (EM === :scalar && ljk_use == LJ_TABLE_SHARED && sljp2_on) ? Val(:scalar_sljp2) : Val(EM)
    f32_args = (_slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12, lst..., L.masks, L.counts,
                L.geom, ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
                c_v3, d_v3, eng.ljsw, ks_sh, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
                eng.vtrace, Val(trace), Val(eng.dispersion), Val(same_rc), em_v3)
    if cap == 256
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(256), high_carve; triclinic=L.triclinic)
    elseif cap == 400
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(400), high_carve; triclinic=L.triclinic)
    elseif cap == 576
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(576), high_carve; triclinic=L.triclinic)
    else
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(1024), high_carve; triclinic=L.triclinic)
    end
    return nothing
end

function _launch_cluster_kernel!(args, m8out, rp2::T, vlj::Val{LJK}, vljx, vc, ve::Val{E}, vs, vp::Val{PRUNE},
                                 NS, vtr, vt, vd::Val{DISP}, vsame) where {T,LJK,E,PRUNE,DISP}
    NS == 0 && return nothing
    k = (!PRUNE && E) ? max(Int32(1), _split_factor(NS) ÷ Int32(2)) : _split_factor(NS)
    blk = k == 1 ? NS : NS * k
    vsp = k == 1 ? Val(false) : Val(true)
    if !PRUNE && E
        if T === Float32
            @cuda threads=2*SUPER blocks=blk maxregs=96 _cluster_pair_kernel_half4!(args..., k, m8out, rp2, vsp, vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
        else
            @cuda threads=2*SUPER blocks=blk _cluster_pair_kernel_half4!(args..., k, m8out, rp2, vsp, vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame)
        end
    elseif !PRUNE && T === Float32 && !(DISP && LJK == LJ_TABLE_SHARED)
        @cuda threads=SUPER blocks=blk maxregs=64 _cluster_pair_kernel!(args..., k, m8out, rp2, vsp, vlj, vljx, vc, ve, vs, Val(false), vtr, vt, vd, vsame)
    else
        @cuda threads=SUPER blocks=blk _cluster_pair_kernel!(args..., k, m8out, rp2, vsp, vlj, vljx, vc, ve, vs, vp, vtr, vt, vd, vsame)
    end
    return nothing
end

# ---------- enqueue_pairs! & enqueue_scatter! ----------

function _prune_ranged_c8_into_wlist!(eng::ClusterPairEngine{T}) where {T}
    L = eng.list; NS = L.NSmax; NS == 0 && return nothing
    rp = T(eng.rmax + eng.prune_buffer)
    if _use_f32_shift_active(eng) && L.ranged_work && !(eng.use_tensor_prune && _tensor_mma_supported()) && _fused_c8_prune_ok(eng)
        _enqueue_fused_prune_c8!(eng, L.px0, L.py0, L.pz0, L.geom, Float32(rp),
                                 L.scw_off, L.scw_len, L.cjw, L.m8w, L.m8w_fast, L.xidw, L.slow_tiles,
                                 false, false, _prune_split_active(eng), L.counts, Int64(0), false, nothing, Int32(0),
                                 Val(CL_NW), Val(CL_NSLOW))
        !isempty(L.edge_lists) && enqueue_build_all_edges!(L; geom=L.geom, aabb_ready=true)
        L.prune_pending = false; L.nprune += 1
        return nothing
    elseif _use_f32_shift_active(eng)
        th, bl = _launch1(L.nslot)
        @cuda threads=th blocks=bl _update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CLUSTER * NS), Int32(NS))
        kp = prevpow(2, Int(_split_factor_prune(NS)))
        _enqueue_f32_prune_dispatch!(eng, L.geom, Float32(rp), kp, L.slow_cap > 0)
    else
        k = _split_factor_prune(NS)
        @cuda threads=4*SUPER blocks=(k == 1 ? NS : NS * k) _prune_only_kernel_fast!(
            L.m8o, L.xs, L.ys, L.zs, L.qs, L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks,
            L.counts, L.geom, rp^2, k, Val(4), Val(k != Int32(1)), Val(true), Val(L.triclinic))
    end
    compact!(L, L.m8o, L.sciw, L.cjw, L.m8w, L.xidw)
    return nothing
end

function enqueue_pairs!(eng::ClusterPairEngine{T}, compute_energy::Bool, ::Val{PRUNE};
                        trace::Bool=false, step_data=nothing) where {T,PRUNE}
    L = eng.list
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (_wlist_sci(L), L.cjw, L.m8w, L.xidw)
    if _is_custom_pair(eng)
        _launch_custom_pairs!(eng, lst, rp2, trace, compute_energy ? Val(:full) : Val(:none), Val(PRUNE); step_data)
        return nothing
    end
    if T === Float32 && L.c_size == Int32(4)
        _launch_c4_pairs!(eng, lst, Float32(rp2), trace, eng.same_rc, compute_energy ? Val(:full) : Val(:none), Val(PRUNE))
        return nothing
    end
    if PRUNE && L.ranged_outer
        _prune_ranged_c8_into_wlist!(eng)
        return enqueue_pairs!(eng, compute_energy, Val(false); trace, step_data)
    end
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

function enqueue_pairs!(eng::ClusterPairEngine{T}, ::Val{EM}, vp::Val{PRUNE}=Val(false);
                        trace::Bool=false, step_data=nothing) where {T,EM,PRUNE}
    EM === :none && return enqueue_pairs!(eng, false, vp; trace, step_data)
    EM === :full && return enqueue_pairs!(eng, true, vp; trace, step_data)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    @cuda threads=1 blocks=1 _zero_f64_kernel!(eng.E_scalar)
    L.NSmax == 0 && return nothing
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (_wlist_sci(L), L.cjw, L.m8w, L.xidw)
    if _is_custom_pair(eng)
        _launch_custom_pairs!(eng, lst, rp2, trace, Val(:scalar), vp; step_data)
        return nothing
    end
    if T === Float32 && L.c_size == Int32(4)
        _launch_c4_pairs!(eng, lst, Float32(rp2), trace, eng.same_rc, Val(:scalar), vp)
        return nothing
    end
    if PRUNE && L.ranged_outer
        _prune_ranged_c8_into_wlist!(eng)
        return enqueue_pairs!(eng, Val(:scalar), Val(false); trace, step_data)
    end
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
                          trace::Bool=false, add::Bool=false, step_data=nothing,
                          err_state=nothing, err_sec::Int64=Int64(0)) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    if err_state !== nothing
        @cuda threads=th blocks=bl _scatter_kernel!(fx, fy, fz, Epot, V, _slot_forces(eng), eng.Ec, eng.Vc, L.perm,
                                                    charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                    Val(compute_energy), Val(charged), Val(add),
                                                    L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts,
                                                    err_state, err_sec)
    else
        @cuda threads=th blocks=bl _scatter_kernel!(fx, fy, fz, Epot, V, _slot_forces(eng), eng.Ec, eng.Vc, L.perm,
                                                    charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                    Val(compute_energy), Val(charged), Val(add),
                                                    L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
    end
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_kernel!(fx, fy, fz, Epot, V, L.pi, L.pj, L.pc, rx, ry, rz, q,
                                                         eng.coul.C, L.geom, L.counts, Val(compute_energy),
                                                         trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if _is_custom_pair(eng)
        _enqueue_custom_restore!(eng, rx, ry, rz, fx, fy, fz, Epot, V,
                                 compute_energy ? Val(:full) : Val(:none); trace, step_data)
    elseif eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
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
                          trace::Bool=false, add::Bool=false, step_data=nothing,
                          err_state=nothing, err_sec::Int64=Int64(0)) where {T,EM}
    EM === :none && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, false; trace, add, step_data, err_state, err_sec)
    EM === :full && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, true; trace, add, step_data, err_state, err_sec)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    if err_state !== nothing
        @cuda threads=th blocks=bl _scatter_scalar_kernel!(fx, fy, fz, eng.E_scalar, _slot_forces(eng), L.perm,
                                                           charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                           Val(charged), Val(add),
                                                           L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts,
                                                           err_state, err_sec)
    else
        @cuda threads=th blocks=bl _scatter_scalar_kernel!(fx, fy, fz, eng.E_scalar, _slot_forces(eng), L.perm,
                                                           charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                           Val(charged), Val(add),
                                                           L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
    end
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_scalar_kernel!(fx, fy, fz, eng.E_scalar, L.pi, L.pj, L.pc,
                                                                rx, ry, rz, q, eng.coul.C, L.geom, L.counts,
                                                                trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if _is_custom_pair(eng)
        _enqueue_custom_restore!(eng, rx, ry, rz, fx, fy, fz, Epot, V, Val(:scalar); trace, step_data)
    elseif eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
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
        _cas_cl_err!(counts, CL_ERR_FIXED32_PROMOTE, CL_ERR_FIXED32_OVERFLOW)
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
    _enqueue_decide_disp!(eng, rx, ry, rz)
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

"""Rebuild body (conditional on `counts[CL_BUILD]`). Supports fused static/posq pack, `static_ok`, and error latch."""
function enqueue_build!(eng::ClusterPairEngine, rx, ry, rz; typ=_seg_typ_arg(eng),
                        save_ref::Bool=true,
                        q=nothing, fuse_static::Bool=false,
                        static_ok=nothing, err_state=nothing, err_sec::Int64=Int64(0))
    heavy_lj = eng.dispersion || (eng.ljk_act == LJ_LB_SHARED) || (eng.ljk_act == LJ_TABLE_GLOBAL)
    seg = eng.has_zero_lj && heavy_lj && (eng.ljk_act != LJ_UNIFORM) && typ !== nothing
    charged = eng.coulomb && q !== nothing
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    build!(eng.list, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj,
           disp=eng.dispersion, coul=eng.coulomb, safe_pad=_safe_pad(eng),
           typ=typ, has_lj_t=eng.has_lj_t, seg_zlj=seg, save_ref=save_ref,
           fuse_static=fuse_static, q=q, s6t=eng.s6t, s12t=eng.s12t, typ_map=eng.typ_map,
           charged=charged, sep=(eng.ljk == LJ_SEPARABLE), mix=(eng.ljk == LJ_MIXED),
           disptab=disptab, mask_zlj=mask_zlj, write_ts8=_use_ts8(eng),
           role_sort=eng.role_sort, dual_roles=eng.dual_roles, role_of_type=eng.role_of_type,
           static_ok=static_ok, err_state=err_state, err_sec=err_sec)
    fuse_static && _is_custom_pair(eng) && _pack_custom_slot_ctx!(eng, typ === nothing ? eng.list.ones : typ)
    return nothing
end
