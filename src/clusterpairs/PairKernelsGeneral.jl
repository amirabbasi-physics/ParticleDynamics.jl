# =========================
#   General F32/F64 Cluster-Pair Kernel (Unified with Warp Skip via Val{PRUNE})
#   and 1–4 Restore / Scaled / Coulomb-Shift Exception Kernels
# =========================
# Block = 64 threads = one super-cluster. Thread (ti, tj) = (tid & 7, tid >> 3):
# i-atom ti of each of the 8 i-clusters against j-atom tj of the current
# j-cluster; warp w holds tj ∈ {4w, …, 4w+3} (one j half) and skips the
# i-clusters cleared in its 8-bit mask. i-forces accumulate in registers and
# are reduced once per block; j-forces are reduced over the 8 ti lanes after
# every j-cluster and added with one atomic per component.

@inline function _lookup_lj_general(ii::Int32, tyj::Int32, lj_u::NTuple{4,T}, lrc2u::T, irc6::T,
                                    hsj::T, e4j::T, a6j::T, a12j::T,
                                    mix4e::T, mixf2::T, mixsh::T,
                                    stb, sljp, ljp, sli, sab,
                                    ::Val{LJK}, ::Val{E}, ::Val{SHIFT}, ::Val{DISP},
                                    ::Val{PREFOLD_LJ6}, ::Val{PREFOLD_LJ12}) where {T,LJK,E,SHIFT,DISP,PREFOLD_LJ6,PREFOLD_LJ12}
    @inbounds if LJK == LJ_UNIFORM
        if (stb[ii] != Int32(0)) & (tyj != Int32(0))
            c6 = PREFOLD_LJ6 ? T(6) * lj_u[1] : lj_u[1]
            c12 = PREFOLD_LJ12 ? T(12) * lj_u[2] : lj_u[2]
            return c6, c12, lj_u[3], lj_u[4], lj_u[1]
        end
    elseif LJK == LJ_TABLE_SHARED
        ti_off = stb[ii]
        if (ti_off >= Int32(0)) & (tyj != Int32(0))
            c6, c12, lrc2, esh = sljp[ti_off + tyj]
            c6m = DISP ? sab[ii][1] * a6j : c6
            return c6, c12, lrc2, esh, c6m
        end
    elseif LJK == LJ_TABLE_GLOBAL
        ti_off = stb[ii]
        if (ti_off >= Int32(0)) & (tyj != Int32(0))
            c6, c12, lrc2, esh = ljp[ti_off + tyj]
            c6m = DISP ? sab[ii][1] * a6j : c6
            return c6, c12, lrc2, esh, c6m
        end
    elseif LJK == LJ_LB_SHARED
        hsi, e4i = sli[ii]
        sij = hsi + hsj
        s2 = sij * sij; s6v = s2 * s2 * s2
        c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
        c6m = DISP ? sab[ii][1] * a6j : c6
        esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
        return c6, c12, lrc2u, esh, c6m
    elseif LJK == LJ_SEPARABLE
        a6i, a12i = sab[ii]
        c6 = a6i * a6j; c12 = a12i * a12j
        # with lattice dispersion only the repulsion is shifted (the c6 part is C² at r_c)
        esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
        return c6, c12, lrc2u, esh, c6
    elseif LJK == LJ_MIXED
        sij = T(0.5) * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
        c6 = mix4e * s6v; c12 = c6 * s6v
        return c6, c12, mixf2 * s2, mixsh, c6
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T)
end

# General F32/F64 cluster-pair kernel unified with warp tile-cutoff skip via `Val{PRUNE}`:
# when `PRUNE == true`, writes surviving 8-bit tile masks into `m8out` while skipping
# empty tiles; when `PRUNE == false`, skips out-of-cutoff tiles with zero mask writes.
function _cluster_pair_kernel!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                               qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                               box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                               disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                               vc::Val{COUL}, ve::Val{E}, vsh::Val{SHIFT}, ::Val{PRUNE}, vtr,
                               ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,PRUNE,VT,DISP,SAME_RC}
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = COUL
    # Prefold 6/12 into SMEM for LJ_SEPARABLE and LJ_TABLE_SHARED when !E && SWM != 2
    # (LJ_LB_SHARED computes c6/c12 dynamically from (hs_i + hs_j)^6 * e4_i * e4_j).
    PREFOLD_LJ6 = !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    PREFOLD_LJ12 = !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    # `nsplit` blocks share one super-cluster, each taking a contiguous part
    # of its entries (small systems: enough blocks to fill the device)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    # launched at the super-cluster bound; blocks beyond the device count and
    # every block after an outer-list overflow do nothing (uniform per block)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sxq = CuStaticSharedArray(NTuple{4,T}, SUPER)
    sab = CuStaticSharedArray(NTuple{2,T}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? SUPER : 1)
    stb = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_UNIFORM) ? SUPER : 1)
    sljp = CuStaticSharedArray(NTuple{4,T}, LJK == LJ_TABLE_SHARED ? MAX_SHARED_TABLE : 1)
    slb = CuStaticSharedArray(NTuple{2,T}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli = CuStaticSharedArray(NTuple{2,T}, LJK == LJ_LB_SHARED ? SUPER : 1)
    ssh = CuStaticSharedArray(NTuple{4,T}, F32S ? 27 : 1)
    xs = CUDA.Const(xs); ys = CUDA.Const(ys); zs = CUDA.Const(zs); qs = CUDA.Const(qs); ts = CUDA.Const(ts)
    s6 = CUDA.Const(s6); s12 = CUDA.Const(s12); ljp = CUDA.Const(ljp)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)
    @inbounds begin
        a = S * Int32(SUPER) + tid + Int32(1)
        if F32S
            pq = xs[a]
            sxq[tid + 1] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
            tid < Int32(27) && (ssh[tid + 1] = _shift_vec(tid, Lx, Ly, Lz))
        else
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], q_smem)
        end
        if LJK == LJ_SEPARABLE
            sab[tid + 1] = (PREFOLD_LJ6 ? T(6) * s6[a] : s6[a], PREFOLD_LJ12 ? T(12) * s12[a] : s12[a])
        elseif LJK == LJ_MIXED
            sab[tid + 1] = (s6[a], s12[a])
        elseif DISP && LJK != LJ_UNIFORM
            sab[tid + 1] = (s6[a], zero(T))
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (zero(T), zero(T), zero(T), zero(T))
        if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
            ty_a = ts[a]
            stb[tid + 1] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
        elseif LJK == LJ_UNIFORM
            stb[tid + 1] = ts[a] != Int32(0) ? Int32(1) : Int32(0)
        end
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            while k <= ntypes * ntypes
                if PREFOLD_LJ6 || PREFOLD_LJ12
                    c6e, c12e, rc2e, eshe = ljp[k]
                    sljp[k] = (PREFOLD_LJ6 ? T(6) * c6e : c6e, PREFOLD_LJ12 ? T(12) * c12e : c12e, rc2e, eshe)
                else
                    sljp[k] = ljp[k]
                end
                k += Int32(SUPER)
            end
        elseif LJK == LJ_LB_SHARED
            ty_a = ts[a]
            if ty_a != Int32(0)
                lia = ljp[ty_a]
                sli[tid + 1] = (T(0.5) * lia[1], lia[2])
            else
                sli[tid + 1] = (zero(T), zero(T))
            end
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (T(0.5) * lk[1], lk[2])
                k += Int32(SUPER)
            end
        end
        sync_threads()
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        Base.Cartesian.@nexprs 8 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        wt = zero(T)   # VT: this thread's Σ f·r² (virial trace of its pairs)
        if E
            Base.Cartesian.@nexprs 8 c -> (ei_c = zero(T); w1i_c = zero(T); w2i_c = zero(T); w3i_c = zero(T);
                                           w4i_c = zero(T); w5i_c = zero(T); w6i_c = zero(T))
        end
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            e0 = sci[S + 1]; ne = sci[S + 2] - e0
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea = sci[S + 1]; eb = sci[S + 2]
        end
        for e in (ea + Int32(1)):eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + w])
            if imask == UInt32(0)
                (PRUNE && (tid & Int32(31)) == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(0))
                continue
            end
            pm = UInt32(0)
            ent = cjl[e]
            cj = Int32(ent >> 6)
            hasx = (ent & UInt32(1)) != UInt32(0)
            xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
            js = cj * Int32(CLUSTER) + tj + Int32(1)
            sh_id = F32S ? Int32((ent >> Int32(1)) & UInt32(31)) : Int32(27)
            use_shift = F32S && (sh_id < Int32(27)) && !hasx
            if F32S
                jpq = xs[js]
                sh = use_shift ? ssh[sh_id + Int32(1)] : (zero(T), zero(T), zero(T), zero(T))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                xjr = jpq[1]; yjr = jpq[2]; zjr = jpq[3]
            else
                xj = xs[js]; yj = ys[js]; zj = zs[js]; qj = qs[js]
                xjr = xj; yjr = yj; zjr = zj
            end
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED || LJK == LJ_UNIFORM) ? ts[js] : Int32(0)
            hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? s6[js] : zero(T)
            a12j = LJK == LJ_SEPARABLE ? s12[js] : zero(T)
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            ej = zero(T); vj1 = zero(T); vj2 = zero(T); vj3 = zero(T); vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)
            Base.Cartesian.@nexprs 8 c -> begin
                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                    ii = Int32((c - 1) * 8) + ti + Int32(1)
                    xi, yi, zi, qi = sxq[ii]
                    if F32S
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    else
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = periodic_delta(xi, xj, hx, T(2) * hx)
                            dy = periodic_delta(yi, yj, hy, T(2) * hy)
                            dz = periodic_delta(zi, zj, hz, T(2) * hz)
                        end
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    qq = COUL ? qi * qj : zero(T)
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                    if PRUNE
                        # keep the tile if any pair is inside the prune radius or excluded
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                    if keep
                        rinv = r2 > zero(T) ? (T === Float32 ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                        c6, c12, lrc2, esh, c6m = _lookup_lj_general(ii, tyj, lj_u, lrc2u, irc6,
                                                                     hsj, e4j, a6j, a12j, mix4e, mixf2, mixsh,
                                                                     stb, sljp, ljp, sli, sab,
                                                                     vlj, ve, vsh, vd, Val(PREFOLD_LJ6), Val(PREFOLD_LJ12))
                        f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                                           disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                           vsame)
                        # padding (NaN coordinates) and the lower triangle of the
                        # diagonal tile contribute exact zeros
                        f = ifelse(ok, f, zero(T))
                        dx = ifelse(ok, dx, zero(T)); dy = ifelse(ok, dy, zero(T)); dz = ifelse(ok, dz, zero(T))
                        VT && (wt = muladd(f, ifelse(ok, r2, zero(T)), wt))
                        fxp = f * dx; fyp = f * dy; fzp = f * dz
                        fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                        fjx -= fxp; fjy -= fyp; fjz -= fzp
                        if E
                            en = ifelse(ok, T(0.5) * en, zero(T))
                            w1 = T(0.5) * fxp * dx; w2 = T(0.5) * fyp * dy; w3 = T(0.5) * fzp * dz
                            w4 = T(0.5) * fxp * dy; w5 = T(0.5) * fxp * dz; w6 = T(0.5) * fyp * dz
                            ei_c += en; w1i_c += w1; w2i_c += w2; w3i_c += w3; w4i_c += w4; w5i_c += w5; w6i_c += w6
                            ej += en; vj1 += w1; vj2 += w2; vj3 += w3; vj4 += w4; vj5 += w5; vj6 += w6
                        end
                    end
                end
            end
            (PRUNE && (tid & Int32(31)) == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(pm))
            r = _reduce3(fjx, fjy, fjz, ti)
            (ti < Int32(3)) & (r != zero(T)) && (Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r))
            if E
                rv1 = _reduce3(vj1, vj2, vj3, ti)
                rv2 = _reduce3(vj4, vj5, vj6, ti)
                ej = _sum8(ej)
                ti < Int32(3) && rv1 != zero(T) && (Definitions.@red Vc[js, ti + Int32(1)] += rv1)
                ti < Int32(3) && rv2 != zero(T) && (Definitions.@red Vc[js, ti + Int32(4)] += rv2)
                ti == Int32(0) && ej != zero(T) && (Definitions.@red Ec[js] += ej)
            end
        end
        lane = tid & Int32(31)
        if VT   # one Float64 atomic per warp
            w64 = _warp_sum_f64(Float64(wt))
            lane == Int32(0) && w64 != 0.0 && Definitions.@red vtr[1] += w64
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
            if E
                ei_c = _reduce_i(ei_c); w1i_c = _reduce_i(w1i_c); w2i_c = _reduce_i(w2i_c); w3i_c = _reduce_i(w3i_c)
                w4i_c = _reduce_i(w4i_c); w5i_c = _reduce_i(w5i_c); w6i_c = _reduce_i(w6i_c)
            end
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                fxi_c != zero(T) && (Definitions.@red fc[ai, 1] += _acc_force(fc, fxi_c))
                fyi_c != zero(T) && (Definitions.@red fc[ai, 2] += _acc_force(fc, fyi_c))
                fzi_c != zero(T) && (Definitions.@red fc[ai, 3] += _acc_force(fc, fzi_c))
                if E
                    ei_c != zero(T) && (Definitions.@red Ec[ai] += ei_c)
                    w1i_c != zero(T) && (Definitions.@red Vc[ai, 1] += w1i_c)
                    w2i_c != zero(T) && (Definitions.@red Vc[ai, 2] += w2i_c)
                    w3i_c != zero(T) && (Definitions.@red Vc[ai, 3] += w3i_c)
                    w4i_c != zero(T) && (Definitions.@red Vc[ai, 4] += w4i_c)
                    w5i_c != zero(T) && (Definitions.@red Vc[ai, 5] += w5i_c)
                    w6i_c != zero(T) && (Definitions.@red Vc[ai, 6] += w6i_c)
                end
            end
        end
    end
    return
end

# Symbol-preserving wrapper for callers targeting `_cluster_pair_kernel_skip!` directly.
function _cluster_pair_kernel_skip!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                    qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                    disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, vspl::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                    vc::Val{COUL}, ve::Val{E}, vsh::Val{SHIFT}, vtr,
                                    vt::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC}
    @inline _cluster_pair_kernel!(fc, Ec, Vc, xs, ys, zs, qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                  box, ljp, lj_u, ntypes, lrc2u, irc6, coul, disp, ljsw, nsplit, m8out, rp2,
                                  vspl, vlj, vljx, vc, ve, vsh, Val(false), vtr, vt, vd, vsame)
    return
end

# ---------- 1–4 restore, scaled-pair & Coulomb-shift exception kernels ----------

@inline function _eval_lj_restore_pair(r2::T, c6::T, c12::T, lrc2::T, esh::T, c6m::T, sc::T, inl::Bool,
                                       disp::DPL, ljsw::LJClusterSwitch{T,VDWMOD},
                                       ::Val{LJK}, ::Val{E}, ::Val{DISP}) where {T,DPL,VDWMOD,LJK,E,DISP}
    f = zero(T)
    u = zero(T)
    if DISP
        rinv2 = one(T) / r2
        ir6 = rinv2 * rinv2 * rinv2
        if inl
            if r2 < lrc2
                f = (T(12) * c12 * ir6 - T(6) * c6m) * ir6 * rinv2
                E && (u = (c12 * ir6 * ir6 - esh) - c6m * ir6)
                if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM
                    dc6 = c6 - c6m
                    rinv = one(T) / sqrt(r2)
                    t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                    t2 = t * t
                    sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                    om = one(T) - t
                    dsw = T(-30) * t2 * om * om * disp.inv_dw
                    u0_dc = -dc6 * ir6
                    f0_dc = -T(6) * dc6 * ir6 * rinv2
                    f += sw * f0_dc - (dsw * rinv) * u0_dc
                    E && (u += sw * u0_dc)
                end
            else
                f = -T(6) * c6m * ir6 * rinv2
                E && (u = -c6m * ir6)
            end
            f *= sc
            E && (u *= sc)
        else
            d = one(T) - sc
            f = T(6) * d * c6m * ir6 * rinv2
            E && (u = d * c6m * ir6)
        end
        return true, f, u
    end
    (inl && r2 < lrc2) || return false, zero(T), zero(T)
    rinv2 = one(T) / r2
    ir6 = rinv2 * rinv2 * rinv2
    if VDWMOD == 1
        rinv = one(T) / sqrt(r2)
        r = r2 * rinv
        xs = max(r - ljsw.rsw, zero(T))
        xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
        f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
        df = c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
        f = sc * (f0 - df * rinv)
        if E
            u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
            du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                 c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
            u = sc * (u0 + du)
        end
    elseif VDWMOD == 2
        rinv = one(T) / sqrt(r2)
        t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
        t2 = t * t
        sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
        om = one(T) - t
        dsw = T(-30) * t2 * om * om * ljsw.inv_d
        f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
        u0 = (c12 * ir6 - c6) * ir6
        f = sc * (sw * f0 - (dsw * rinv) * u0)
        E && (u = sc * (sw * u0))
    else
        f = sc * ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
        E && (u = sc * ((c12 * ir6 - c6) * ir6 - esh))
    end
    return true, f, u
end

# Scaled/restored Lennard-Jones exception pairs (see `bond_exclusion_rows`):
# evaluates `ls[k]` times the pair's exact LJ interaction (including cutoff modifier
# `ljsw` or lattice dispersion `disp` + Lorentz–Berthelot residual) for masked in-list
# pairs (`lin[k] == 1`), and `(1 − ls[k]) · c6m / r⁶` for out-of-list dispersion pairs
# (`lin[k] == 0`, cancelling the mesh's `−c6m / r⁶` to leave `−ls[k] · c6m / r⁶`).
function _lj_restore_kernel!(fx, fy, fz, Epot, V, li, lj, ls, lin, rx, ry, rz, typ, s6t, ljp, ntypes::Int32,
                             box::Union{NTuple{3,T},AbstractVector{T}}, counts, disp::DPL,
                             ljsw::LJClusterSwitch{T,VDWMOD}, vlj::Val{LJK}, ve::Val{E}, vd::Val{DISP},
                             vtr) where {T,DPL,VDWMOD,LJK,E,DISP}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    @inbounds _list_invalid(counts) && return
    n_lj = @inbounds counts[CL_NLJ]
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while k <= n_lj
        @inbounds begin
            i = li[k]; j = lj[k]; sc = ls[k]; inl = lin[k] != UInt8(0)
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(T)
                if LJK == LJ_MIXED   # `s6t` holds σ by particle; ljp[1] = (4ε, –, factor², shift)
                    m4e, _, mf2, esh = ljp[1]
                    sij = T(0.5) * (s6t[i] + s6t[j]); s2 = sij * sij; s6v = s2 * s2 * s2
                    c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; c6m = c6
                else
                    ti = typ[i]; tj = typ[j]
                    c6, c12, lrc2, esh = ljp[(ti - Int32(1)) * ntypes + tj]
                    c6m = DISP ? (s6t[ti] * s6t[tj]) : c6
                end
                active, f, u = _eval_lj_restore_pair(r2, c6, c12, lrc2, esh, c6m, sc, inl, disp, ljsw, vlj, ve, vd)
                if active
                    Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
                    Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
                    vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
                    if E
                        h = T(0.5) * u
                        Definitions.@red Epot[i] += h
                        Definitions.@red Epot[j] += h
                        w1 = T(0.5) * f * dx * dx; w2 = T(0.5) * f * dy * dy; w3 = T(0.5) * f * dz * dz
                        w4 = T(0.5) * f * dx * dy; w5 = T(0.5) * f * dx * dz; w6 = T(0.5) * f * dy * dz
                        Definitions.@red V[i, 1] += w1; Definitions.@red V[j, 1] += w1
                        Definitions.@red V[i, 2] += w2; Definitions.@red V[j, 2] += w2
                        Definitions.@red V[i, 3] += w3; Definitions.@red V[j, 3] += w3
                        Definitions.@red V[i, 4] += w4; Definitions.@red V[j, 4] += w4
                        Definitions.@red V[i, 5] += w5; Definitions.@red V[j, 5] += w5
                        Definitions.@red V[i, 6] += w6; Definitions.@red V[j, 6] += w6
                    end
                end
            end
        end
        k += stride
    end
    return
end

function _lj_restore_scalar_kernel!(fx, fy, fz, E_scalar, li, lj, ls, lin, rx, ry, rz, typ, s6t, ljp, ntypes::Int32,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, counts, disp::DPL,
                                    ljsw::LJClusterSwitch{T,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP},
                                    vtr) where {T,DPL,VDWMOD,LJK,DISP}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    n_lj = @inbounds counts[CL_NLJ]
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    e_acc = 0.0
    while k <= n_lj
        @inbounds begin
            i = li[k]; j = lj[k]; sc = ls[k]; inl = lin[k] != UInt8(0)
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(T)
                if LJK == LJ_MIXED
                    m4e, _, mf2, esh = ljp[1]
                    sij = T(0.5) * (s6t[i] + s6t[j]); s2 = sij * sij; s6v = s2 * s2 * s2
                    c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; c6m = c6
                else
                    ti = typ[i]; tj = typ[j]
                    c6, c12, lrc2, esh = ljp[(ti - Int32(1)) * ntypes + tj]
                    c6m = DISP ? (s6t[ti] * s6t[tj]) : c6
                end
                active, f, u = _eval_lj_restore_pair(r2, c6, c12, lrc2, esh, c6m, sc, inl, disp, ljsw, vlj, Val(true), vd)
                if active && (f != zero(T) || u != zero(T))
                    Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
                    Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
                    vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
                    e_acc += Float64(u)
                end
            end
        end
        k += stride
    end
    e64 = _warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end

# Bonded pairs restored to full Coulomb with scale 1 (no shift, as exception pairs):
# the potential shift an ordinary pair inside the cutoff carries (energy only).
function _coulomb_shift_kernel!(Epot, ci, cj, rx, ry, rz, q, C::T, rc2::T, eshift::T,
                                box::Union{NTuple{3,T},AbstractVector{T}}, counts) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds (k > length(ci) || _list_invalid(counts)) && return
    @inbounds begin
        i = ci[k]; j = cj[k]
        dx = periodic_delta(rx[i], rx[j], Lx)
        dy = periodic_delta(ry[i], ry[j], Ly)
        dz = periodic_delta(rz[i], rz[j], Lz)
        r2 = dx * dx + dy * dy + dz * dz
        r2 < rc2 || return
        h = -T(0.5) * C * q[i] * q[j] * eshift
        Definitions.@red Epot[i] += h
        Definitions.@red Epot[j] += h
    end
    return
end

function _coulomb_shift_scalar_kernel!(E_scalar, ci, cj, rx, ry, rz, q, C::T, rc2::T, eshift::T,
                                       box::Union{NTuple{3,T},AbstractVector{T}}, counts) where {T}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e_acc = 0.0
    @inbounds if k <= length(ci)
        i = ci[k]; j = cj[k]
        dx = periodic_delta(rx[i], rx[j], Lx)
        dy = periodic_delta(ry[i], ry[j], Ly)
        dz = periodic_delta(rz[i], rz[j], Lz)
        r2 = dx * dx + dy * dy + dz * dz
        if r2 < rc2
            e_acc = -Float64(C * q[i] * q[j] * eshift)
        end
    end
    e64 = _warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end

# coef · C qᵢqⱼ / r for scaled pairs inside the list and exception pairs outside it.
function _scaled_pairs_kernel!(fx, fy, fz, Epot, V, pi, pj, pc, rx, ry, rz, q, C::T,
                               box::Union{NTuple{3,T},AbstractVector{T}}, counts, ::Val{E}, vtr) where {T,E}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    @inbounds _list_invalid(counts) && return
    n_sp = @inbounds counts[CL_NP]
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while k <= n_sp
        @inbounds begin
            i = pi[k]; j = pj[k]
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > zero(T)
                rinv = one(T) / sqrt(r2)
                s = pc[k] * C * q[i] * q[j]
                f = s * rinv * rinv * rinv
                Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
                Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
                vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
                if E
                    h = T(0.5) * s * rinv
                    Definitions.@red Epot[i] += h
                    Definitions.@red Epot[j] += h
                    w1 = T(0.5) * f * dx * dx; w2 = T(0.5) * f * dy * dy; w3 = T(0.5) * f * dz * dz
                    w4 = T(0.5) * f * dx * dy; w5 = T(0.5) * f * dx * dz; w6 = T(0.5) * f * dy * dz
                    Definitions.@red V[i, 1] += w1; Definitions.@red V[j, 1] += w1
                    Definitions.@red V[i, 2] += w2; Definitions.@red V[j, 2] += w2
                    Definitions.@red V[i, 3] += w3; Definitions.@red V[j, 3] += w3
                    Definitions.@red V[i, 4] += w4; Definitions.@red V[j, 4] += w4
                    Definitions.@red V[i, 5] += w5; Definitions.@red V[j, 5] += w5
                    Definitions.@red V[i, 6] += w6; Definitions.@red V[j, 6] += w6
                end
            end
        end
        k += stride
    end
    return
end

function _scaled_pairs_scalar_kernel!(fx, fy, fz, E_scalar, pi, pj, pc, rx, ry, rz, q, C::T,
                                      box::Union{NTuple{3,T},AbstractVector{T}}, counts, vtr) where {T}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    n_sp = @inbounds counts[CL_NP]
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    e_acc = 0.0
    while k <= n_sp
        @inbounds begin
            i = pi[k]; j = pj[k]
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > zero(T)
                rinv = one(T) / sqrt(r2)
                s = pc[k] * C * q[i] * q[j]
                f = s * rinv * rinv * rinv
                Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
                Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
                vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
                e_acc += Float64(s * rinv)
            end
        end
        k += stride
    end
    e64 = _warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end
