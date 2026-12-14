# =========================
#   General Energy-Mode Cluster-Pair Kernels (`half4!` for Val(:full) & `scalar!` for Val(:scalar))
# =========================
# - `_cluster_pair_kernel_half4!`: 128-thread (2-half) kernel for full per-particle
#   energy + virial tensor (`E=true`, `maxregs=96` on Float32), halving register pressure
#   per thread by splitting the 8 i-clusters across two 64-thread halves.
# - `_cluster_pair_kernel_scalar!`: zero-virial scalar-energy fallback kernel for
#   Float64 / non-F32-shift / pruning-pass `Val(:scalar)` evaluations (accumulates total
#   pair energy in +1 register per thread and warp-reduces into `E_scalar[1]`).

function _cluster_pair_kernel_half4!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                     qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                     box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                     disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                     vc::Val{COUL}, ve::Val{E}, vsh::Val{SHIFT}, vtr,
                                     ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC}
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = COUL
    PREFOLD_LJ6 = !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    PREFOLD_LJ12 = !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    half = tid >> Int32(6)
    ltid = tid & Int32(63)
    ti = ltid & Int32(7); tj = ltid >> Int32(3); w = ltid >> Int32(5); lane = tid & Int32(31)
    cbase = half * Int32(4)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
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
        if F32S && tid >= Int32(64) && tid < Int32(64 + 27)
            k_sh = tid - Int32(64)
            ssh[k_sh + 1] = _shift_vec_box(T, k_sh, box)
        end
        ty_a_lb = Int32(0)
        if half == Int32(0)
            a_loc = ltid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            if F32S
                pq = xs[a]
                sxq[a_loc] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
            else
                q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
                sxq[a_loc] = (xs[a], ys[a], zs[a], q_smem)
            end
            if LJK == LJ_SEPARABLE
                sab[a_loc] = (PREFOLD_LJ6 ? T(6) * s6[a] : s6[a], PREFOLD_LJ12 ? T(12) * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[a_loc] = (s6[a], s12[a])
            elseif DISP && LJK != LJ_UNIFORM
                sab[a_loc] = (s6[a], zero(T))
            end
            if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                ty_a = ts[a]
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
            elseif LJK == LJ_UNIFORM
                stb[a_loc] = ts[a] != Int32(0) ? Int32(1) : Int32(0)
            elseif LJK == LJ_LB_SHARED
                ty_a_lb = ts[a]
            end
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (zero(T), zero(T), zero(T), zero(T))
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            while k <= ntypes * ntypes
                if PREFOLD_LJ6 || PREFOLD_LJ12
                    c6e, c12e, rc2e, eshe = ljp[k]
                    sljp[k] = (PREFOLD_LJ6 ? T(6) * c6e : c6e, PREFOLD_LJ12 ? T(12) * c12e : c12e, rc2e, eshe)
                else
                    sljp[k] = ljp[k]
                end
                k += Int32(2 * SUPER)
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                slb[k] = ljp[k]
                k += Int32(2 * SUPER)
            end
        end
        sync_threads()
        if LJK == LJ_LB_SHARED
            if half == Int32(0)
                sli[ltid + Int32(1)] = ty_a_lb != Int32(0) ? slb[ty_a_lb] : (zero(T), zero(T))
            end
            sync_threads()
        end
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        Base.Cartesian.@nexprs 4 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        wt = zero(T)
        if E
            Base.Cartesian.@nexprs 4 c -> (ei_c = zero(T); w1i_c = zero(T); w2i_c = zero(T); w3i_c = zero(T);
                                           w4i_c = zero(T); w5i_c = zero(T); w6i_c = zero(T))
        end
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            e0, e1_sc = _sci_range(sci, S + Int32(1)); ne = e1_sc - e0
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea, eb = _sci_range(sci, S + Int32(1))
        end
        for e in (ea + Int32(1)):eb
            imask4 = (UInt32(m8[Int32(2) * e - Int32(1) + w]) >> cbase) & UInt32(0x0f)
            imask4 == UInt32(0) && continue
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
            Base.Cartesian.@nexprs 4 c -> begin
                if (imask4 >> (c - 1)) & UInt32(1) != UInt32(0)
                    c0 = cbase + Int32(c - 1)
                    ii = c0 * Int32(8) + ti + Int32(1)
                    xi, yi, zi, qi = sxq[ii]
                    if F32S
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        elseif _is_triclinic_box(box)
                            dx, dy, dz = _mic_vec_box(T, xi - xjr, yi - yjr, zi - zjr, box)
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif _is_triclinic_box(box)
                        dx, dy, dz = _mic_vec_box(T, xi - xj, yi - yj, zi - zj, box)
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
                    excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    ok = ((cj != S * Int32(8) + c0) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    if vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        rinv = ((COUL || SWM != 0 || DISP) && r2 > zero(T)) ? (T === Float32 ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                        c6, c12, lrc2, esh, c6m = _lookup_lj_general(ii, tyj, lj_u, lrc2u, irc6,
                                                                     hsj, e4j, a6j, a12j, mix4e, mixf2, mixsh,
                                                                     stb, sljp, ljp, sli, sab,
                                                                     vlj, ve, vsh, vd, Val(PREFOLD_LJ6), Val(PREFOLD_LJ12))
                        f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                                           disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                           vsame)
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
        if VT
            w64 = _warp_sum_f64(Float64(wt))
            lane == Int32(0) && w64 != 0.0 && Definitions.@red vtr[1] += w64
        end
        Base.Cartesian.@nexprs 4 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
            if E
                ei_c = _reduce_i(ei_c); w1i_c = _reduce_i(w1i_c); w2i_c = _reduce_i(w2i_c); w3i_c = _reduce_i(w3i_c)
                w4i_c = _reduce_i(w4i_c); w5i_c = _reduce_i(w5i_c); w6i_c = _reduce_i(w6i_c)
            end
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 4 c -> begin
                ai = S * Int32(SUPER) + (cbase + Int32(c - 1)) * Int32(8) + lane + Int32(1)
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

function _cluster_pair_kernel_scalar!(fc, E_scalar, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                      qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                      box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                      disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                      vc::Val{COUL}, vsh::Val{SHIFT}, ::Val{PRUNE}, vtr,
                                      ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,SHIFT,PRUNE,VT,DISP,SAME_RC}
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = COUL
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5); lane = tid & Int32(31)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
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
            tid < Int32(27) && (ssh[tid + 1] = _shift_vec_box(T, tid, box))
        else
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], q_smem)
        end
        if LJK == LJ_SEPARABLE || LJK == LJ_MIXED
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
        ty_a_lb = Int32(0)
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            while k <= ntypes * ntypes
                sljp[k] = ljp[k]
                k += Int32(SUPER)
            end
        elseif LJK == LJ_LB_SHARED
            ty_a_lb = ts[a]
            k = tid + Int32(1)
            while k <= ntypes
                slb[k] = ljp[k]
                k += Int32(SUPER)
            end
        end
        sync_threads()
        if LJK == LJ_LB_SHARED
            sli[tid + Int32(1)] = ty_a_lb != Int32(0) ? slb[ty_a_lb] : (zero(T), zero(T))
            sync_threads()
        end
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        Base.Cartesian.@nexprs 8 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        e_acc = 0.0
        wt = zero(T)
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            e0, e1_sc = _sci_range(sci, S + Int32(1)); ne = e1_sc - e0
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea, eb = _sci_range(sci, S + Int32(1))
        end
        for e in (ea + Int32(1)):eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + w])
            if imask == UInt32(0)
                (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(0))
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
            Base.Cartesian.@nexprs 8 c -> begin
                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                    ii = Int32((c - 1) * 8) + ti + Int32(1)
                    xi, yi, zi, qi = sxq[ii]
                    if F32S
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        elseif _is_triclinic_box(box)
                            dx, dy, dz = _mic_vec_box(T, xi - xjr, yi - yjr, zi - zjr, box)
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif _is_triclinic_box(box)
                        dx, dy, dz = _mic_vec_box(T, xi - xj, yi - yj, zi - zj, box)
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
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                    if keep
                        rinv = ((COUL || SWM != 0 || DISP) && r2 > zero(T)) ? (T === Float32 ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                        c6, c12, lrc2, esh, c6m = _lookup_lj_general(ii, tyj, lj_u, lrc2u, irc6,
                                                                     hsj, e4j, a6j, a12j, mix4e, mixf2, mixsh,
                                                                     stb, sljp, ljp, sli, sab,
                                                                     vlj, Val(true), vsh, vd, Val(false), Val(false))
                        f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, Val(true),
                                           disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(false), Val(false),
                                           vsame)
                        f = ifelse(ok, f, zero(T))
                        dx = ifelse(ok, dx, zero(T)); dy = ifelse(ok, dy, zero(T)); dz = ifelse(ok, dz, zero(T))
                        ok && (e_acc += Float64(en))
                        VT && (wt = muladd(f, ifelse(ok, r2, zero(T)), wt))
                        fxp = f * dx; fyp = f * dy; fzp = f * dz
                        fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                        fjx -= fxp; fjy -= fyp; fjz -= fzp
                    end
                end
            end
            (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(pm))
            r = _reduce3(fjx, fjy, fjz, ti)
            (ti < Int32(3)) & (r != zero(T)) && (Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r))
        end
        e64 = _warp_sum_f64(e_acc)
        lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        if VT
            w64 = _warp_sum_f64(Float64(wt))
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                fxi_c != zero(T) && (Definitions.@red fc[ai, 1] += _acc_force(fc, fxi_c))
                fyi_c != zero(T) && (Definitions.@red fc[ai, 2] += _acc_force(fc, fyi_c))
                fzi_c != zero(T) && (Definitions.@red fc[ai, 3] += _acc_force(fc, fzi_c))
            end
        end
    end
    return
end
