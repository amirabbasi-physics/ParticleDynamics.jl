# =========================
#   C_4 Multi-Cutoff Masked Device CSR Edge Lists (Dual-Octant 32-Lane + Warp-Aggregated Fill)
# =========================
# Eliminates C_4's 50% idle lanes via dual-octant 32-lane mapping (two 4×4 tiles per warp),
# SMEM-caches i-supercluster posq/uid/AABB/shifts, pre-culls masked clusters via `cl_active`,
# writes Pass-1 surviving-tile masks `m_edge` to skip empty tiles & AABB in Pass 2, and uses
# warp-aggregated `cursor` claims + `ks` supercluster splitting (`blocks = (ks, NSmax)`).

# 1-byte-per-C_4 active-slot bitset (bits 0..3) for masked subset edge builds.
function _build_cl_active_c4_kernel!(cl_active, perm, active_mask, counts, nslot::Int32)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    @inbounds begin
        ns_live = min(nslot, counts[CL_NS] * Int32(32))
        act = false
        if tid <= ns_live
            p = perm[tid]
            act = (p != Int32(0)) && active_mask[p]
        end
        b = (vote_ballot_sync(0xffffffff, act) >> (lane & ~Int32(3))) & UInt32(0x0f)
        c = ((tid - Int32(1)) >> Int32(2)) + Int32(1)
        if ((lane & Int32(3)) == Int32(0)) && (c <= (nslot >> Int32(2)))
            cl_active[c] = unsafe_trunc(UInt8, b)
        end
    end
    return
end

@inline function _edge_c4_pass_body!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf,
                                     posq, perm_c, sci, cjw_c, m8w_c, bb_lo, bb_hi, mask_c,
                                     counts_c, cl_active, m_edge, box, re2::Float32,
                                     S::Int32, part::Int32, stride_blk::Int32,
                                     ::Val{FILL}, ::Val{DIRECTED}, ::Val{HAS_MASK}, ::Val{ATOM_IDX},
                                     ::Val{STORE_SH}, ::Val{STORE_VEC}, ::Val{USE_AABB}, vt::Val{TRI},
                                     ::Val{USE_CL_ACT}, ::Val{USE_MEDGE}) where {FILL,DIRECTED,HAS_MASK,ATOM_IDX,STORE_SH,STORE_VEC,USE_AABB,TRI,USE_CL_ACT,USE_MEDGE}
    @inbounds begin
        (S >= counts_c[CL_NS] || _list_invalid(counts_c)) && return
        FILL && (nedges_buf[2] != Int32(0)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    nw = blockDim().x >> Int32(5)
    e = e0 + Int32(1) + part * nw + wid
    (e0 + Int32(1) + part * nw) > eb && return

    s_posq = CuStaticSharedArray(NTuple{4,Float32}, 32)
    s_uid  = CuStaticSharedArray(Int32, 32)
    need_aabb = (!FILL || !USE_MEDGE) && USE_AABB
    s_ilo  = CuStaticSharedArray(NTuple{4,Float32}, need_aabb ? 8 : 1)
    s_ihi  = CuStaticSharedArray(NTuple{4,Float32}, need_aabb ? 8 : 1)
    s_sh   = CuStaticSharedArray(NTuple{4,Float32}, 27)
    s_am   = CuStaticSharedArray(UInt8, 8)

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    re2_rej = re2 + eps(Float32) * (64.0f0 * re2 + 64.0f0 * max(Lx, Ly, Lz) * Base.sqrt_llvm(re2))

    @inbounds if tid < Int32(32)
        a_loc = tid + Int32(1)
        a = S * Int32(32) + a_loc
        p_id = perm_c[a]
        act = (p_id != Int32(0)) && (!HAS_MASK || mask_c[p_id])
        s_uid[a_loc] = act ? (ATOM_IDX ? p_id : a) : Int32(0)
        pq = _ldg_v4f32(posq, a)
        px = act ? pq[1] : NaN32; py = act ? pq[2] : NaN32; pz = act ? pq[3] : NaN32
        s_posq[a_loc] = (px, py, pz, 0.0f0)
        if need_aabb
            lx = act ? px : Inf32; ux = act ? px : -Inf32
            ly = act ? py : Inf32; uy = act ? py : -Inf32
            lz = act ? pz : Inf32; uz = act ? pz : -Inf32
            for off in (UInt32(1), UInt32(2))
                lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off))
                ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
                ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off))
                uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
                lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off))
                uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
            end
            if (lane & Int32(3)) == Int32(0)
                c_id = (lane >> Int32(2)) + Int32(1)
                s_ilo[c_id] = (lx, ly, lz, 0.0f0)
                s_ihi[c_id] = (ux, uy, uz, 0.0f0)
            end
        end
        ab = (vote_ballot_sync(0xffffffff, act) >> (lane & ~Int32(3))) & UInt32(0x0f)
        (lane & Int32(3)) == Int32(0) && (s_am[(lane >> Int32(2)) + Int32(1)] = unsafe_trunc(UInt8, ab))
        tid < Int32(27) && (s_sh[tid + Int32(1)] = _shift_vec_tri_or_ortho(tid, Lx, Ly, Lz, box, vt))
    end
    sync_threads()

    act_c4_mask = UInt32(0)
    @inbounds Base.Cartesian.@nexprs 8 c -> begin
        s_am[c] != UInt8(0) && (act_c4_mask |= UInt32(1) << Int32(c - 1))
    end
    act_c4_mask == UInt32(0) && return

    ihalf = lane >> Int32(4)
    ti = lane & Int32(3)
    tj = (lane >> Int32(2)) & Int32(3)
    row_lane_mask = (UInt32(0x00001111) << (ihalf << Int32(4))) << ti
    col_lane_mask = UInt32(0x000f000f) << (tj << Int32(2))
    lower_lanes = (UInt32(1) << lane) - UInt32(1)
    e_step = stride_blk * nw

    @inbounds while e <= eb
        imask = (FILL && USE_MEDGE) ? UInt32(m_edge[e]) : (UInt32(m8w_c[e]) & act_c4_mask)
        surv_e = UInt8(0)
        if imask != UInt32(0)
            ent = cjw_c[e]
            cj = Int32(ent >> Int32(6))
            sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            use_sh = sh_id < Int32(27)
            if !FILL && USE_CL_ACT
                cl_active[cj + Int32(1)] == UInt8(0) && (imask = UInt32(0))
            end
            if need_aabb && use_sh && (imask != UInt32(0))
                sv = s_sh[sh_id + Int32(1)]
                jlo = _ldg_v4f32(bb_lo, cj + Int32(1)); jhi = _ldg_v4f32(bb_hi, cj + Int32(1))
                jlx = jlo[1] + sv[1]; jly = jlo[2] + sv[2]; jlz = jlo[3] + sv[3]
                jux = jhi[1] + sv[1]; juy = jhi[2] + sv[2]; juz = jhi[3] + sv[3]
                if isnan(jlx)
                    imask = UInt32(0)
                else
                    surv = UInt32(0); mc = imask
                    while mc != UInt32(0)
                        kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                        ilo = s_ilo[kk + Int32(1)]; ihi = s_ihi[kk + Int32(1)]
                        dxl = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1]))
                        dyl = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2]))
                        dzl = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                        muladd(dxl, dxl, muladd(dyl, dyl, dzl * dzl)) < re2_rej && (surv |= UInt32(1) << kk)
                    end
                    imask = surv
                end
            end
            if imask != UInt32(0)
                sj_slot = cj * Int32(4) + tj + Int32(1)
                aj = perm_c[sj_slot]
                j_ok = (aj != Int32(0)) && (!HAS_MASK || mask_c[aj])
                if vote_any_sync(0xffffffff, j_ok)
                    uj = j_ok ? (ATOM_IDX ? aj : sj_slot) : Int32(0)
                    jp = _ldg_v4f32(posq, sj_slot)
                    sv = use_sh ? s_sh[sh_id + Int32(1)] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
                    xj = jp[1] + sv[1]; yj = jp[2] + sv[2]; zj = jp[3] + sv[3]
                    deg_j = Int32(0)
                    sh_fwd = STORE_SH ? unsafe_trunc(UInt8, sh_id) : UInt8(0)
                    sh_rev = STORE_SH ? unsafe_trunc(UInt8, use_sh ? (Int32(26) - sh_id) : Int32(27)) : UInt8(0)
                    mc = imask
                    while mc != UInt32(0)
                        k0 = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                        has1 = mc != UInt32(0)
                        k1 = has1 ? unsafe_trunc(Int32, trailing_zeros(mc)) : k0
                        has1 && (mc &= mc - UInt32(1))
                        kk = ihalf == Int32(0) ? k0 : k1
                        half_ok = (ihalf == Int32(0)) | has1
                        ci = (S << Int32(3)) + kk
                        ii = kk * Int32(4) + ti + Int32(1)
                        ui = s_uid[ii]
                        hit = false
                        dx = 0.0f0; dy = 0.0f0; dz = 0.0f0; r2 = 0.0f0
                        if half_ok & j_ok & (ui != Int32(0)) & ((cj != ci) | (tj > ti))
                            ip = s_posq[ii]
                            dx = xj - ip[1]; dy = yj - ip[2]; dz = zj - ip[3]
                            !use_sh && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, vt))
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            hit = (r2 > 0.0f0) & (r2 < re2)
                        end
                        ballot = vote_ballot_sync(0xffffffff, hit)
                        if ballot != UInt32(0)
                            if !FILL
                                di_c = unsafe_trunc(Int32, count_ones(ballot & row_lane_mask))
                                (tj == Int32(0)) & (di_c != Int32(0)) && (Definitions.@red deg[ui] += di_c)
                                DIRECTED && (ihalf == Int32(0)) && (ti == Int32(0)) &&
                                    (deg_j += unsafe_trunc(Int32, count_ones(ballot & col_lane_mask)))
                                if USE_MEDGE
                                    (ballot & UInt32(0x0000ffff)) != UInt32(0) && (surv_e |= UInt8(1) << k0)
                                    has1 && ((ballot & UInt32(0xffff0000)) != UInt32(0)) && (surv_e |= UInt8(1) << k1)
                                end
                            else
                                r_mask = ballot & row_lane_mask
                                r_lead = r_mask != UInt32(0) ? unsafe_trunc(Int32, trailing_zeros(r_mask)) : Int32(0)
                                base_i = (hit & (lane == r_lead)) ? _fetch_add!(pointer(cursor, ui), unsafe_trunc(Int32, count_ones(r_mask))) : Int32(0)
                                base_i = shfl_sync(0xffffffff, base_i, r_lead + Int32(1))
                                if hit
                                    p_i = base_i + unsafe_trunc(Int32, count_ones(r_mask & lower_lanes)) + Int32(1)
                                    if p_i <= edge_cap
                                        col_idx[p_i] = uj
                                        STORE_SH && (shift_id[p_i] = sh_fwd)
                                        STORE_VEC && _stg_v4f32!(edge_vec, p_i, (dx, dy, dz, r2))
                                    end
                                end
                                if DIRECTED
                                    c_mask = ballot & col_lane_mask
                                    c_lead = c_mask != UInt32(0) ? unsafe_trunc(Int32, trailing_zeros(c_mask)) : Int32(0)
                                    base_j = (hit & (lane == c_lead)) ? _fetch_add!(pointer(cursor, uj), unsafe_trunc(Int32, count_ones(c_mask))) : Int32(0)
                                    base_j = shfl_sync(0xffffffff, base_j, c_lead + Int32(1))
                                    if hit
                                        p_j = base_j + unsafe_trunc(Int32, count_ones(c_mask & lower_lanes)) + Int32(1)
                                        if p_j <= edge_cap
                                            col_idx[p_j] = ui
                                            STORE_SH && (shift_id[p_j] = sh_rev)
                                            STORE_VEC && _stg_v4f32!(edge_vec, p_j, (-dx, -dy, -dz, r2))
                                        end
                                    end
                                end
                            end
                        end
                    end
                    !FILL && DIRECTED && (ihalf == Int32(0)) && (ti == Int32(0)) && (deg_j != Int32(0)) &&
                        (Definitions.@red deg[uj] += deg_j)
                end
            end
        end
        !FILL && USE_MEDGE && (lane == Int32(0)) && (m_edge[e] = surv_e)
        e += e_step
    end
    return
end

function _edge_c4_pass_kernel!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf,
                               posq, perm, sci, cjw, m8w, bb_lo, bb_hi, mask, counts, cl_active, m_edge,
                               box, re2::Float32, vf::Val{FILL}, vd::Val{DIRECTED}, vm::Val{HAS_MASK},
                               va::Val{ATOM_IDX}, vs::Val{STORE_SH}, vv::Val{STORE_VEC}, vbb::Val{USE_AABB},
                               vt::Val{TRI}, vc::Val{USE_CL_ACT}, vme::Val{USE_MEDGE}) where {FILL,DIRECTED,HAS_MASK,ATOM_IDX,STORE_SH,STORE_VEC,USE_AABB,TRI,USE_CL_ACT,USE_MEDGE}
    _edge_c4_pass_body!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap, nedges_buf,
                        posq, CUDA.Const(perm), _const_sci(sci), CUDA.Const(cjw), CUDA.Const(m8w),
                        bb_lo, bb_hi, HAS_MASK ? CUDA.Const(mask) : mask, CUDA.Const(counts),
                        USE_CL_ACT ? CUDA.Const(cl_active) : cl_active, m_edge, box, re2,
                        blockIdx().y - Int32(1), blockIdx().x - Int32(1), gridDim().x,
                        vf, vd, vm, va, vs, vv, vbb, vt, vc, vme)
    return
end

# Legacy 18-arg / 24-arg C_4 edge wrappers (backward compatibility for tests compiling `_edge_c4_count_kernel!`).
function _edge_c4_count_kernel!(deg, nedges_buf, posq, perm, sciw, cjw, m8w, bb_lo, bb_hi, mask, counts, box, re2::Float32,
                                vd::Val{DIRECTED}, vm::Val{HAS_MASK}, va::Val{ATOM_IDX}, vbb::Val{USE_AABB}, vt::Val{TRI}) where {DIRECTED,HAS_MASK,ATOM_IDX,USE_AABB,TRI}
    _edge_c4_pass_body!(deg, deg, deg, m8w, posq, Int32(0), nedges_buf, posq, CUDA.Const(perm), CUDA.Const(sciw),
                        CUDA.Const(cjw), CUDA.Const(m8w), bb_lo, bb_hi, HAS_MASK ? CUDA.Const(mask) : mask,
                        CUDA.Const(counts), m8w, m8w, box, re2, blockIdx().x - Int32(1), Int32(0), Int32(1),
                        Val(false), vd, vm, va, Val(false), Val(false), vbb, vt, Val(false), Val(false))
    return
end

function _edge_c4_fill_kernel!(cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf, posq, perm, sciw, cjw, m8w, bb_lo, bb_hi, mask,
                               counts, box, re2::Float32, vd::Val{DIRECTED}, vm::Val{HAS_MASK}, va::Val{ATOM_IDX},
                               vs::Val{STORE_SH}, vv::Val{STORE_VEC}, vbb::Val{USE_AABB}, vt::Val{TRI}) where {DIRECTED,HAS_MASK,ATOM_IDX,STORE_SH,STORE_VEC,USE_AABB,TRI}
    _edge_c4_pass_body!(cursor, cursor, col_idx, shift_id, edge_vec, edge_cap, nedges_buf, posq, CUDA.Const(perm), CUDA.Const(sciw),
                        CUDA.Const(cjw), CUDA.Const(m8w), bb_lo, bb_hi, HAS_MASK ? CUDA.Const(mask) : mask,
                        CUDA.Const(counts), m8w, m8w, box, re2, blockIdx().x - Int32(1), Int32(0), Int32(1),
                        Val(true), vd, vm, va, vs, vv, vbb, vt, Val(false), Val(false))
    return
end

function _enqueue_build_edges_c4!(L::ClusterPairList{Float32}, el::ClusterEdgeList{Float32};
                                  geom=L.geom, aabb_ready::Bool=false,
                                  err_state=nothing, err_sec::Int64=Int64(0))
    L.NSmax == 0 && return nothing
    use_aabb = (length(L.posq) == L.nslot) && (length(L.bb_lo) >= CLUSTER * L.NSmax)
    if use_aabb && !aabb_ready
        th_b, bl_b = _launch1(L.nslot)
        @cuda threads=th_b blocks=bl_b _update_bbox_f32_kernel!(
            L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(L.nslot >> 3), Int32(L.NSmax))
    end
    nr = el.n_rows; th_r, bl_r = _launch1(nr)
    @cuda threads=th_r blocks=bl_r _zero_edge_deg_kernel!(el.deg, el.nedges_buf, L.counts)
    re2 = Float32((el.r_edge + el.r_skin)^2)
    has_mask = el.atom_active_mask !== nothing
    mask_arg = has_mask ? el.atom_active_mask : L.ones
    use_cl_act = has_mask && (length(L.cl_active) >= CLUSTER * L.NSmax)
    if use_cl_act
        @cuda threads=256 blocks=cld(L.nslot, 256) _build_cl_active_c4_kernel!(
            L.cl_active, L.perm, el.atom_active_mask, L.counts, Int32(L.nslot))
    end
    cl_act_arg = use_cl_act ? L.cl_active : L.m8w
    m_edge = _ensure_edge_mask!(el, L.necap)
    ks = Int(clamp(cld(16 * max(_device_caps()[1], 1), max(L.NSmax, 1)), 1, 8))
    sci_arg = _wlist_sci(L)
    vtri = L.triclinic ? Val(true) : Val(false)
    has_err = err_state !== nothing; err_arg = has_err ? err_state : L.counts
    common = (el.deg, el.cursor, el.col_idx, el.shift_id, el.edge_vec, Int32(el.edge_cap), el.nedges_buf,
              L.posq, L.perm, sci_arg, L.cjw, L.m8w, L.bb_lo, L.bb_hi, mask_arg, L.counts, cl_act_arg, m_edge,
              geom, re2)
    flags = (Val(el.directed), Val(has_mask), Val(el.atom_indexed), Val(el.store_shifts),
             Val(el.store_vectors), Val(use_aabb), vtri, Val(use_cl_act), Val(true))
    @cuda threads=64 blocks=(ks, L.NSmax) _edge_c4_pass_kernel!(common..., Val(false), flags...)
    if nr <= 65536
        @cuda threads=256 blocks=1 _edge_scan_1block_kernel!(
            el.row_ptr, el.cursor, el.deg, el.nedges_buf, L.counts, Int32(nr), Int32(el.edge_cap),
            err_arg, err_sec, Val(has_err))
    else
        incl = scan!(el.scan_tmp, el.deg)
        @cuda threads=th_r blocks=bl_r _edge_offsets_kernel!(
            el.row_ptr, el.cursor, incl, el.deg, el.nedges_buf, L.counts, Int32(nr), Int32(el.edge_cap),
            err_arg, err_sec, Val(has_err))
    end
    @cuda threads=64 blocks=(ks, L.NSmax) _edge_c4_pass_kernel!(common..., Val(true), flags...)
    return nothing
end

function _enqueue_build_all_edges_c4!(L::ClusterPairList; only_exact::Bool=false,
                                      geom=L.geom, aabb_ready::Bool=false,
                                      err_state=nothing, err_sec::Int64=Int64(0))
    isempty(L.edge_lists) && return nothing
    ready = aabb_ready
    for el in L.edge_lists
        only_exact && el.r_skin > zero(el.r_skin) && continue
        _enqueue_build_edges_c4!(L, el; geom=geom, aabb_ready=ready, err_state=err_state, err_sec=err_sec)
        ready = true
    end
    return nothing
end
