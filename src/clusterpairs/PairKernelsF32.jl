# =========================
#   Lean 0-Spill F32 Direct-Space Pair Kernel (`f32shift_v3!`)
# =========================
# Uses packed `posq::CuVector{NTuple{4,Float32}}` (centered `[-L/2, L/2)` coordinates with
# NaN padding) and the 5-bit periodic image shift `sh ∈ 0..26` encoded in `cjw` (with sentinel
# `sh == 27` for periodic wrap on sparse/vapor clusters). `ssh[28]` holds `(0,0,0,0)` for
# branchless shift lookup and `ssh[29]` holds `(Lx, Ly, Lz, 0)` so zero box registers stay live.
# 128-thread (`4`-warp) CTAs stride `e += 2` across two `J_4` warp pairs sharing `S`,
# separate exact per-tile `fast_mask` vs `slow_mask` inline (cutting slow tiles 4.5-5.1x),
# snap 1-ULP diagonal `dc6` rounding noise in LJPME, and combine `i`-forces via `s_fx/y/z[64,4]`
# with one `sync_threads()` and `!= 0.0f0` coalesced SoA `fc` atomics (`r=72, local_bytes == 0`).

# Wave 3 tiered direct-space pair kernel (`T128_v3`):
# - LPT grid ordering `blocks=(ks, NS)` (`S = blockIdx().y - 1`, `part = blockIdx().x - 1`)
# - 16-byte aligned `LDG.128` (`_ldg_v4f32`) for `posq` + `LDS.128`/`STS.128` for `sxq`/`ssh`
# - Direct 8-byte `LDG.64` (`_ldg_v2f32`) reads from L1/RO-cached pre-folded `ljp2` on `SLJP2`
#   (for BOTH `EM === :none` AND `EM === :scalar_sljp2` uniform/unshifted/LJPME scalar energies!)
# - Compact 8-byte `LDG.64` `lb_ljp_act` -> `slb` -> SMEM-populated `sli` on `LJ_LB_SHARED` (no `stb`)
# - Register-packed `i_lj_bits::UInt32` on `LJ_UNIFORM` and `NEED_STB` (skips `stb` on zero-LJ pairs!)
# - Alternating `wj = wj ⊻ 1` every `e += 2` step (balances LJ vs zero-LJ work across all 4 warps)
# Compact 30-slot SMEM shift/cell table for hot F32 pair kernels (`ssh[1..27]` shifts,
# `ssh[28]=(0,0,0,0)`, `ssh[29]=(ax,by,cz,0)`, `ssh[30]=(bx,cx,cy,0)`).
# Keeps `box` dead in the inner loop with zero divisions in the prologue and performs exact
# lower-triangular MIC back-substitution (exact for every interacting pair r < 0.5*min(h_d)).
@inline function _ssh_box_slot(::Type{T}, k_sh::Int32, box::NTuple{3,<:Real}) where {T}
    ax, by, cz = T(box[1]), T(box[2]), T(box[3])
    s1 = zero(T); s2 = zero(T); s3 = zero(T); s4 = zero(T)
    if k_sh < Int32(27)
        s1, s2, s3, s4 = _shift_vec(k_sh, ax, by, cz)
    elseif k_sh == Int32(28)
        s1 = ax; s2 = by; s3 = cz
    end
    return (s1, s2, s3, s4)
end
@inline function _ssh_box_slot(::Type{T}, k_sh::Int32, box::TriclinicBox3) where {T}
    s1 = zero(T); s2 = zero(T); s3 = zero(T); s4 = zero(T)
    if k_sh < Int32(27)
        s1, s2, s3, s4 = _shift_vec_box(T, k_sh, box)
    elseif k_sh == Int32(28)
        s1 = T(box.ax); s2 = T(box.by); s3 = T(box.cz)
    elseif k_sh == Int32(29)
        s1 = T(box.bx); s2 = T(box.cx); s3 = T(box.cy)
    end
    return (s1, s2, s3, s4)
end
@inline function _ssh_box_slot(::Type{T}, k_sh::Int32, box::AbstractVector) where {T}
    s1 = zero(T); s2 = zero(T); s3 = zero(T); s4 = zero(T)
    @inbounds begin
        if k_sh < Int32(27)
            s1, s2, s3, s4 = _shift_vec_box(T, k_sh, box)
        elseif k_sh == Int32(28)
            s1 = T(box[1]); s2 = T(box[2]); s3 = T(box[3])
        elseif k_sh == Int32(29)
            if length(box) >= 6
                s1 = T(box[4]); s2 = T(box[5]); s3 = T(box[6])
            end
        end
    end
    return (s1, s2, s3, s4)
end

@inline function _mic_from_ssh(dx::Float32, dy::Float32, dz::Float32, ssh)
    p = reinterpret(Core.LLVMPtr{Float32,CUDA.AS.Shared}, pointer(ssh))
    cz = unsafe_load(p, Int32(28 * 4 + 3))
    nz = round(dz / cz)
    dz = muladd(-nz, cz, dz)
    dx = muladd(-nz, unsafe_load(p, Int32(29 * 4 + 2)), dx)
    dy = muladd(-nz, unsafe_load(p, Int32(29 * 4 + 3)), dy)
    by = unsafe_load(p, Int32(28 * 4 + 2))
    ny = round(dy / by)
    dy = muladd(-ny, by, dy)
    dx = muladd(-ny, unsafe_load(p, Int32(29 * 4 + 1)), dx)
    ax = unsafe_load(p, Int32(28 * 4 + 1))
    nx = round(dx / ax)
    dx = muladd(-nx, ax, dx)
    return dx, dy, dz
end

@inline function _mic_ortho_from_ssh(dx::Float32, dy::Float32, dz::Float32, ssh)
    ax, by, cz, _ = _lds_v4f32(ssh, Int32(29))
    return muladd(-ax, round(dx / ax), dx), muladd(-by, round(dy / by), dy), muladd(-cz, round(dz / cz), dz)
end

# Lean lower-triangular MIC for flat slow-tile kernels without an SMEM `ssh` table.
# Zero TriclinicBox3 struct / zero 27-neighbor loop; exact for all interacting pairs r < 0.5*min(h_d).
@inline _mic_vec_box_fast(::Type{T}, dx::T, dy::T, dz::T, box::NTuple{3,<:Real}) where {T} =
    (_mic(dx, T(box[1])), _mic(dy, T(box[2])), _mic(dz, T(box[3])))
@inline function _mic_vec_box_fast(::Type{T}, dx::T, dy::T, dz::T, box::TriclinicBox3) where {T}
    nz = round(dz * T(box.inv_cz))
    dx = muladd(-nz, T(box.cx), dx); dy = muladd(-nz, T(box.cy), dy); dz = muladd(-nz, T(box.cz), dz)
    ny = round(dy * T(box.inv_by))
    dx = muladd(-ny, T(box.bx), dx); dy = muladd(-ny, T(box.by), dy)
    nx = round(dx * T(box.inv_ax))
    return muladd(-nx, T(box.ax), dx), dy, dz
end
@inline function _mic_vec_box_fast(::Type{T}, dx::T, dy::T, dz::T, box::AbstractVector) where {T}
    @inbounds begin
        has6 = length(box) >= 6
        cz = T(box[3])
        nz = round(dz / cz)
        dz = muladd(-nz, cz, dz)
        if has6
            dx = muladd(-nz, T(box[5]), dx); dy = muladd(-nz, T(box[6]), dy)
        end
        by = T(box[2])
        ny = round(dy / by)
        dy = muladd(-ny, by, dy)
        has6 && (dx = muladd(-ny, T(box[4]), dx))
        ax = T(box[1])
        nx = round(dx / ax)
        dx = muladd(-nx, ax, dx)
        return dx, dy, dz
    end
end

@inline function _f32shift_v3_body!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                    box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                    ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32,
                                    coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32,
                                    vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT},
                                    vtr, ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                    ::Val{EM}, ::Val{SLJP_CAP}, ::Val{TRI}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,EM,SLJP_CAP,TRI}
    E_SC = (EM === :scalar) || (EM === :scalar_sljp2)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = COUL
    PREFOLD_LJ6 = !E_SC && !DISP && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = !E_SC && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    SLJP2 = (!E_SC || EM === :scalar_sljp2) && SAME_RC && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_TAB = DISP && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_GLB = DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED)
    NEED_SAB = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED)
    NEED_TYJ = (LJK != LJ_NONE && LJK != LJ_MIXED)
    NEED_STB = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_SEPARABLE)
    NEED_ILJ = (LJK == LJ_UNIFORM || NEED_STB)
    LB_HOIST = (LJK == LJ_LB_SHARED) && !(DISP && (E_SC || VT))
    SHARE_CX = SAME_RC && COUL && _has_coul_x(coul)

    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, e1_sc = _sci_range(sci, S + Int32(1))
        ne = e1_sc - e0
    end
    ea = e0 + ((ne * part) >> nsplit_shift)
    eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
    ea >= eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7)
    wj = wid & Int32(1)

    OFF_SXQ   = 0
    OFF_SSH   = 16 * SUPER
    OFF_SLJP4 = OFF_SSH + 16 * 30
    OFF_SLB   = OFF_SLJP4 + ((LJK == LJ_TABLE_SHARED && !SLJP2) ? 16 * SLJP_CAP : 0)
    OFF_SLI   = OFF_SLB + (LJK == LJ_LB_SHARED ? 8 * MAX_LB_TYPES : 0)
    OFF_SAB   = OFF_SLI + (LJK == LJ_LB_SHARED ? 8 * SUPER : 0)
    OFF_STB   = OFF_SAB + (NEED_SAB ? 8 * SUPER : 0)
    OFF_SS6   = OFF_STB + (NEED_STB ? 4 * SUPER : 0)
    OFF_SS6T  = OFF_SS6 + ((NEED_SS6_TAB || NEED_SS6_GLB) ? 4 * SUPER : 0)
    E_SMEM    = DISP && E_SC
    WT_SMEM   = DISP && VT
    OFF_SE    = OFF_SS6T + (NEED_SS6_TAB ? 4 * 32 : 0)
    OFF_SWT   = OFF_SE + (E_SMEM ? 8 * 4 : 0)
    OFF_SEB   = OFF_SWT + (WT_SMEM ? 8 * 4 : 0)
    PAIR_BYTES = OFF_SEB + (((E_SC || VT) && DISP) ? 4 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * 4 * SUPER * 4), 16)

    smem  = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq   = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh   = _smem_vec(smem, UInt128, OFF_SSH, 30)
    sljp4 = _smem_vec(smem, NTuple{4,Float32}, (LJK == LJ_TABLE_SHARED && !SLJP2) ? OFF_SLJP4 : 0,
                      (LJK == LJ_TABLE_SHARED && !SLJP2) ? SLJP_CAP : 1)
    slb   = _smem_vec(smem, UInt64, LJK == LJ_LB_SHARED ? OFF_SLB : 0, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli   = _smem_vec(smem, UInt64, LJK == LJ_LB_SHARED ? OFF_SLI : 0, LJK == LJ_LB_SHARED ? SUPER : 1)
    sab   = _smem_vec(smem, NTuple{2,Float32}, NEED_SAB ? OFF_SAB : 0, NEED_SAB ? SUPER : 1)
    stb   = _smem_vec(smem, Int32, NEED_STB ? OFF_STB : 0, NEED_STB ? SUPER : 1)
    ss6   = _smem_vec(smem, Float32, (NEED_SS6_TAB || NEED_SS6_GLB) ? OFF_SS6 : 0,
                      (NEED_SS6_TAB || NEED_SS6_GLB) ? SUPER : 1)
    ss6t  = _smem_vec(smem, Float32, NEED_SS6_TAB ? OFF_SS6T : 0, NEED_SS6_TAB ? 32 : 1)
    s_e   = _smem_vec(smem, Float64, E_SMEM ? OFF_SE : 0, E_SMEM ? 4 : 1)
    s_wt  = _smem_vec(smem, Float64, WT_SMEM ? OFF_SWT : 0, WT_SMEM ? 4 : 1)
    s_eb  = _smem_vec(smem, Int32, ((E_SC || VT) && DISP) ? OFF_SEB : 0, 1)

    # Note: `posq`, `ljp2`, and `lb_ljp_act` (`LJK == LJ_LB_SHARED`) are loaded via
    # `_ldg_v4f32`/`_ldg_v2f32` (!invariant.load) and must not be wrapped in `CUDA.Const`.
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12)
    ljp = (LJK == LJ_LB_SHARED) ? ljp : CUDA.Const(ljp)
    s6t = CUDA.Const(s6t); cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8)
    masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    ty_a_lb = Int32(0)
    @inbounds begin
        if tid < Int32(SUPER)
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4]))
            if NEED_STB
                ty_a = ts[a]
                if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                    stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                else
                    stb[a_loc] = ty_a != Int32(0) ? Int32(0) : Int32(-1)
                end
            elseif LJK == LJ_LB_SHARED
                ty_a_lb = ts[a]
            end
            if LJK == LJ_SEPARABLE
                sab[a_loc] = (PREFOLD_LJ6 ? 6.0f0 * s6[a] : s6[a], PREFOLD_LJ12 ? 12.0f0 * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[a_loc] = (s6[a], s12[a])
            end
            (NEED_SS6_TAB || NEED_SS6_GLB) && (ss6[a_loc] = s6[a])
        elseif tid < Int32(SUPER + 30)
            k_sh = tid - Int32(SUPER)
            _sts_v4f32!(ssh, k_sh + Int32(1), _ssh_box_slot(Float32, k_sh, box))
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        if LJK == LJ_TABLE_SHARED
            if !SLJP2
                k = tid + Int32(1)
                nn = ntypes * ntypes
                while k <= nn
                    if PREFOLD_LJ6 || PREFOLD_LJ12
                        c6e, c12e, rc2e, eshe = ljp[k]
                        sljp4[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e, rc2e, eshe)
                    else
                        sljp4[k] = ljp[k]
                    end
                    k += Int32(2 * SUPER)
                end
            end
            if NEED_SS6_TAB && tid < ntypes
                ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                _sts_v2f32!(slb, k, _ldg_v2f32(ljp, k))
                k += Int32(2 * SUPER)
            end
        end
        if E_SMEM && tid < Int32(4)
            s_e[tid + Int32(1)] = 0.0
        end
        if WT_SMEM && tid < Int32(4)
            s_wt[tid + Int32(1)] = 0.0
        end
        if (E_SC || VT) && DISP && tid == Int32(0)
            s_eb[1] = eb
        end
    end
    sync_threads()
    if NEED_STB
        @inbounds Base.Cartesian.@nexprs 8 c -> begin
            if stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0)
                i_lj_bits |= (UInt32(1) << Int32(c - 1))
            end
        end
    elseif LJK == LJ_LB_SHARED
        @inbounds if tid < Int32(SUPER)
            v_i = ty_a_lb != Int32(0) ? _lds_v2f32(slb, ty_a_lb) : (0.0f0, 0.0f0)
            _sts_v2f32!(sli, tid + Int32(1), v_i)
        end
        sync_threads()
    end

    c6_u = PREFOLD_LJ6 ? 6.0f0 * lj_u[1] : lj_u[1]
    c12_u = PREFOLD_LJ12 ? 12.0f0 * lj_u[2] : lj_u[2]
    c6m_u = lj_u[1]
    rp2_fast = SAME_RC ? (COUL ? coul.rc2 : lrc2u) : rp2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    e_acc = 0.0; wt_acc = 0.0

    @inbounds begin
        e = ea + Int32(1) + (((threadIdx().x - Int32(1)) >> Int32(6)))
        while e <= (((E_SC || VT) && DISP) ? s_eb[1] : eb)
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                lane_t = (threadIdx().x - Int32(1)) & Int32(31)
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + (lane_t >> Int32(3))) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = NEED_TYJ ? ts[js] : Int32(0)
                ij_lj = NEED_ILJ ? ((tyj != Int32(0)) ? i_lj_bits : UInt32(0)) : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, blockIdx().y - Int32(1), wj,
                                            lane_t, e, xid, masks)
                fsm = (imask & (~sm)) | (sm << Int32(8)) | (ij_lj << Int32(16))

                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                a6j = ((NEED_SAB || (NEED_SS6_GLB && !(LJK == LJ_LB_SHARED && !LB_HOIST))) && (!NEED_TYJ || tyj != Int32(0))) ? s6[js] : 0.0f0
                a12j = (LJK == LJ_SEPARABLE && tyj != Int32(0)) ? s12[js] : 0.0f0
                hsj, e4j = (LB_HOIST && tyj != Int32(0)) ? _lds_v2f32(slb, tyj) : (0.0f0, 0.0f0)
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0
                e_tile = 0.0f0
                wt_tile = 0.0f0

                if (fsm & UInt32(0xff)) != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fsm >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rp2_fast)
                                DIRECT_IR2 = !COUL && (SWM == 0) && !DISP
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                ir2 = DIRECT_IR2 ? _rcp_ftz(r2) : (rinv * rinv)
                                f = 0.0f0; en = 0.0f0; x_c = 0.0f0
                                if COUL && (SAME_RC || r2 < coul.rc2)
                                    x_c = _f32_coul_x(coul, r2)
                                    cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
                                    if E_SC
                                        pf, pe = _f32_eval_coul_fe(coul, r2, x_c, Val(false))
                                        f = cq * muladd(rinv, ir2, -pf)
                                        en = cq * (rinv + pe - coul.eshift)
                                    else
                                        pf = _f32_eval_coul_pf(coul, r2, x_c, Val(!VT))
                                        f = cq * muladd(rinv, ir2, -pf)
                                    end
                                end
                                if LJK != LJ_NONE
                                    if LJK == LJ_UNIFORM
                                        if ((fsm >> Int32(16 + c - 1)) & UInt32(1)) != UInt32(0)
                                            if !E_SC && SWM == 0 && (SAME_RC || !COUL)
                                                if SAME_RC || (r2 < lj_u[3])
                                                    ir6 = ir2 * ir2 * ir2
                                                    if DISP
                                                        ir8 = ir6 * ir2
                                                        pf6 = _f32_eval_disp_pf(disp, r2, x_c, Val(SHARE_CX), Val(true))
                                                        f = muladd(c12_u * ir6, ir8, muladd(-c6m_u, muladd(6.0f0, ir8, -pf6), f))
                                                    else
                                                        f = muladd(muladd(c12_u, ir6, -c6_u), ir6 * ir2, f)
                                                    end
                                                end
                                            else
                                                x_d = (DISP && SAME_RC && COUL && !SHARE_CX) ? _disp_x6(disp, r2, 0.0f0, Val(false)) : x_c
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_d, c6_u, c12_u, lj_u[3], lj_u[4],
                                                                               vlj, vc, disp, vd, c6m_u, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, Val(E_SC))
                                                f += flj
                                                E_SC && (en += elj)
                                            end
                                        end
                                    elseif LJK == LJ_LB_SHARED
                                        if tyj != Int32(0)
                                            hsi, e4i = _lds_v2f32(sli, ii)
                                            if e4i != 0.0f0
                                                hsj_u, e4j_u = LB_HOIST ? (hsj, e4j) : _lds_v2f32(slb, tyj)
                                                if !E_SC && !DISP && SWM == 0 && (SAME_RC || (r2 < lrc2u))
                                                    sij = hsi + hsj_u
                                                    sr2 = (sij * sij) * ir2
                                                    sr6 = sr2 * sr2 * sr2
                                                    f = muladd((e4i * e4j_u) * sr6 * muladd(12.0f0, sr6, -6.0f0), ir2, f)
                                                else
                                                    sij = hsi + hsj_u; s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = (e4i * e4j_u) * s6v; c12 = c6 * s6v
                                                    c6m = DISP ? (ss6[ii] * (LB_HOIST ? a6j : s6[js])) : c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                    x_d = (DISP && SAME_RC && COUL && !SHARE_CX) ? _disp_x6(disp, r2, 0.0f0, Val(false)) : x_c
                                                    flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_d, c6, c12, lrc2u, esh,
                                                                                   vlj, vc, disp, vd, c6m, ljsw,
                                                                                   Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                                   vsame, Val(E_SC))
                                                    f += flj
                                                    E_SC && (en += elj)
                                                end
                                            end
                                        end
                                    else
                                        if (LJK == LJ_MIXED) || (((fsm >> Int32(16 + c - 1)) & UInt32(1)) != UInt32(0))
                                            ti_off = NEED_STB ? stb[ii] : Int32(0)
                                            if SLJP2 && SWM == 0
                                                p6, p12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                                ir6 = ir2 * ir2 * ir2
                                                if DISP
                                                    c6m = ss6[ii] * ss6t[tyj]
                                                    ir8 = ir6 * ir2
                                                    if E_SC
                                                        x_d = _has_disp_x(disp) ? (SHARE_CX ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                                                        pf6, pe6 = _f32_eval_disp_fe(disp, r2, x_d, Val(false))
                                                        c12_raw = p12 * (1.0f0 / 12.0f0)
                                                        f = muladd(p12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                        en += (c12_raw * ir6 * ir6 - c12_raw * irc6 * irc6) - c6m * (ir6 - pe6)
                                                    else
                                                        pf6 = _f32_eval_disp_pf(disp, r2, x_c, Val(SHARE_CX), Val(!VT))
                                                        f = muladd(p12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                    end
                                                    dc6 = p6 - c6m
                                                    if abs(dc6) > 5.0f-7 * c6m
                                                        if E_SC
                                                            df_dc, de_dc = _dc6_switch_fe(dc6, r2, rinv, ir6, ir8, disp)
                                                            f += df_dc; en += de_dc
                                                        else
                                                            f += _dc6_switch_f(dc6, r2, rinv, ir6, ir8, disp)
                                                        end
                                                    end
                                                else
                                                    f = muladd(muladd(p12, ir6, -p6), ir6 * ir2, f)
                                                    if E_SC
                                                        c6_raw = p6 * (1.0f0 / 6.0f0)
                                                        c12_raw = p12 * (1.0f0 / 12.0f0)
                                                        esh_s = SHIFT ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
                                                        en += muladd(c12_raw, ir6, -c6_raw) * ir6 - esh_s
                                                    end
                                                end
                                            else
                                                c6 = 0.0f0; c12 = 0.0f0; lrc2 = lrc2u; esh = 0.0f0; c6m = 0.0f0
                                                if LJK == LJ_TABLE_SHARED
                                                    if SLJP2
                                                        p6, p12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                                        c6 = (E_SC && !DISP) ? (p6 * (1.0f0 / 6.0f0)) : p6
                                                        c12 = E_SC ? (p12 * (1.0f0 / 12.0f0)) : p12
                                                        esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? muladd(c12, irc6, -c6) * irc6 : 0.0f0)) : 0.0f0
                                                    else
                                                        c6, c12, lrc2, esh = sljp4[ti_off + tyj]
                                                    end
                                                    c6m = DISP ? (ss6[ii] * ss6t[tyj]) : c6
                                                elseif LJK == LJ_TABLE_GLOBAL
                                                    c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                                    c6m = DISP ? (ss6[ii] * a6j) : c6
                                                elseif LJK == LJ_SEPARABLE
                                                    a6i, a12i = sab[ii]
                                                    c6 = a6i * a6j; c12 = a12i * a12j; c6m = c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                else
                                                    sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                                                end
                                                x_d = (DISP && SAME_RC && COUL && !SHARE_CX) ? _disp_x6(disp, r2, 0.0f0, Val(false)) : x_c
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_d, c6, c12, lrc2, esh,
                                                                               vlj, vc, disp, vd, c6m, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, Val(E_SC))
                                                f += flj
                                                E_SC && (en += elj)
                                            end
                                        end
                                    end
                                end
                                E_SC && (e_tile += en)
                                VT && (wt_tile = muladd(f, r2, wt_tile))
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
                            end
                        end
                    end
                end

                sm_u = (fsm >> Int32(8)) & UInt32(0xff)
                if sm_u != UInt32(0)
                    ij_lj_s = fsm >> Int32(16)
                    ent2 = cjl[e]
                    xb = (ent2 & UInt32(1)) != UInt32(0) ? (xid[e] - Int32(1)) * Int32(8) : Int32(-1)
                    tj_s = (wj << Int32(2)) + (((threadIdx().x - Int32(1)) & Int32(31)) >> Int32(3))
                    tyj_s = NEED_TYJ ? ts[js] : Int32(0)
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u))
                        sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if Int32((ent2 >> Int32(1)) & UInt32(31)) == Int32(27)
                            dx, dy, dz = TRI ? _mic_from_ssh(dx, dy, dz, ssh) : _mic_ortho_from_ssh(dx, dy, dz, ssh)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = xb >= Int32(0) ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((Int32(ent2 >> Int32(6)) != (blockIdx().y - Int32(1)) * Int32(8) + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                            ti_off = LJK == LJ_UNIFORM ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (LJK == LJ_LB_SHARED ? Int32(0) : ((NEED_STB && (((ij_lj_s >> c0) & UInt32(1)) != UInt32(0))) ? stb[ii] : Int32(-1)))
                            hsj_s, e4j_s = (LJK == LJ_LB_SHARED && !LB_HOIST && tyj_s != Int32(0)) ? _lds_v2f32(slb, tyj_s) : (hsj, e4j)
                            a6j_s = (LJK == LJ_LB_SHARED && !LB_HOIST && DISP) ? s6[js] : a6j
                            f, en = _f32_eval_slow(r2, rinv, qi, qj, excluded, ii, ti_off, tyj_s,
                                                   c6_u, c12_u, lj_u, a6j_s, a12j, hsj_s, e4j_s,
                                                   mix4e, mixf2, mixsh, lrc2u, irc6,
                                                   ljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                                   coul, disp, ljsw, vlj, vljx, vc, vd, vsh,
                                                   Val(SLJP2), Val(PREFOLD_C), Val(PREFOLD_LJ6),
                                                   Val(PREFOLD_LJ12), vsame, Val(E_SC))
                            E_SC && (e_tile += en)
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                if E_SMEM
                    e64_t = _warp_sum_f64(Float64(e_tile))
                    tid_w = threadIdx().x - Int32(1)
                    (tid_w & Int32(31)) == Int32(0) && (s_e[(tid_w >> Int32(5)) + Int32(1)] += e64_t)
                elseif E_SC
                    e_acc += Float64(e_tile)
                end
                if WT_SMEM
                    w64_t = _warp_sum_f64(Float64(wt_tile))
                    tid_w = threadIdx().x - Int32(1)
                    (tid_w & Int32(31)) == Int32(0) && (s_wt[(tid_w >> Int32(5)) + Int32(1)] += w64_t)
                elseif VT
                    wt_acc += Float64(wt_tile)
                end
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += Int32(2)
            wj = wj ⊻ Int32(1)
        end

        tid_e = threadIdx().x - Int32(1)
        lane_e = tid_e & Int32(31)
        wid_e = tid_e >> Int32(5)
        if E_SMEM
            if lane_e == Int32(0)
                e64 = s_e[wid_e + Int32(1)]
                e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
            end
        elseif E_SC
            e64 = _warp_sum_f64(e_acc)
            lane_e == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        end
        if WT_SMEM
            if lane_e == Int32(0)
                w64 = s_wt[wid_e + Int32(1)]
                w64 != 0.0 && (Definitions.@red vtr[1] += w64)
            end
        elseif VT
            w64 = _warp_sum_f64(wt_acc)
            lane_e == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        # Alias epilogue force reduction over the dead pair-loop SMEM slab (sync ensures all
        # warps finished reading pair-loop tables before reusing SMEM). Layout `(12, SUPER)`
        # packs the 4 warp partial sums of `(fx, fy, fz)` contiguously per atom (`48 B` stride),
        # enabling 3 conflict-free `LDS.128` loads and avoiding prologue `4 * tid` CSE spills.
        sync_threads()
        s_f = _smem_mat(smem, Float32, 0, 12, SUPER)
        if lane_e < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane_e + Int32(1)
                s_f[wid_e + Int32(1), ii] = fxi_c
                s_f[wid_e + Int32(5), ii] = fyi_c
                s_f[wid_e + Int32(9), ii] = fzi_c
            end
        end
        sync_threads()
        if tid_e < Int32(SUPER)
            s_fv4 = _smem_vec(smem, UInt128, 0, 3 * SUPER)
            b3 = Int32(3) * tid_e
            ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1)
            vx = _lds_v4f32(s_fv4, b3 + Int32(1))
            vy = _lds_v4f32(s_fv4, b3 + Int32(2))
            vz = _lds_v4f32(s_fv4, b3 + Int32(3))
            fx_t = (vx[1] + vx[2]) + (vx[3] + vx[4])
            fy_t = (vy[1] + vy[2]) + (vy[3] + vy[4])
            fz_t = (vz[1] + vz[2]) + (vz[3] + vz[4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

function _cluster_pair_kernel_f32shift_v3!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32, coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT}, vtr, vvt::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}, vem::Val{EM}, vcap::Val{SLJP_CAP}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,EM,SLJP_CAP}
    _f32shift_v3_body!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts, box, ljp, ljp2, s6t, lj_u, ntypes, lrc2u, irc6, coul, disp, ljsw, nsplit_shift, rp2, vlj, vljx, vc, vsh, vtr, vvt, vd, vsame, vem, vcap, Val(false)); return
end
function _cluster_pair_kernel_f32shift_v3!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32, coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT}, vtr, vvt::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}, vem::Val{EM}, vcap::Val{SLJP_CAP}, vtri::Val{TRI}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,EM,SLJP_CAP,TRI}
    _f32shift_v3_body!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts, box, ljp, ljp2, s6t, lj_u, ntypes, lrc2u, irc6, coul, disp, ljsw, nsplit_shift, rp2, vlj, vljx, vc, vsh, vtr, vvt, vd, vsame, vem, vcap, vtri); return
end

include("PairKernelsF32Fast.jl")
include("PairKernelsF32Split.jl")
