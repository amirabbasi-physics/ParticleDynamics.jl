# =========================
#   Fused cluster-pair kernel, scatter, scaled pairs
# =========================
# Block = 64 threads = one super-cluster. Thread (ti, tj) = (tid & 7, tid >> 3):
# i-atom ti of each of the 8 i-clusters against j-atom tj of the current
# j-cluster; warp w holds tj ∈ {4w, …, 4w+3} (one j half) and skips the
# i-clusters cleared in its 8-bit mask. i-forces accumulate in registers and
# are reduced once per block; j-forces are reduced over the 8 ti lanes after
# every j-cluster and added with one atomic per component.

@inline function _sum8(v)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
    return v
end

# (x, y, z) summed over the 8 lanes of a ti group; lanes ti = 0, 1, 2 return
# the x, y, z totals.
@inline function _reduce3(fx::T, fy::T, fz::T, ti::Int32) where {T}
    fx += shfl_down_sync(0xffffffff, fx, 1)
    fy += shfl_up_sync(0xffffffff, fy, 1)
    fz += shfl_down_sync(0xffffffff, fz, 1)
    fx = ifelse((ti & Int32(1)) != Int32(0), fy, fx)
    fx += shfl_down_sync(0xffffffff, fx, 2)
    fz += shfl_up_sync(0xffffffff, fz, 2)
    fx = ifelse((ti & Int32(2)) != Int32(0), fz, fx)
    fx += shfl_down_sync(0xffffffff, fx, 4)
    return fx
end

@inline function _reduce_i(v)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    return v
end

# 64-bit deterministic fixed-point slot force accumulation (`force_accumulation = :fixed64`):
# power-of-two scale `2^30` (`≈ 1.07e9`) gives `~9.3e-10` force resolution with `±2^60` clamp
# per atomic add (`8×` headroom below `typemax(Int64)`), making slot accumulation associative
# and bit-identical across warp schedules.
const FIXED64_SCALE = Float32(1 << 30)
const FIXED64_INV_SCALE = Float32(2.0^-30)
const FIXED64_CLAMP = Float32(2.0^60)

# Branchless NVPTX fixed-point conversion (`s = f * 2^30`, finite clamped to `±2^60`,
# non-finite mapped to 0, rounded to nearest-even via `cvt.rni.s64.f32`).
# Hex IEEE-754 Float32 literals: `0f4E800000` = 2^30, `0f5D800000` = +2^60, `0fDD800000` = -2^60.
@inline function _to_fixed64(f::Float32)
    return Base.llvmcall(("""
    define i64 @entry(float %f) #0 {
        %r = call i64 asm "
            {
            .reg .f32 %s, %c;
            .reg .pred %p;
            mul.f32 %s, \$1, 0f4E800000;
            testp.finite.f32 %p, %s;
            max.f32 %c, %s, 0fDD800000;
            min.f32 %c, %c, 0f5D800000;
            selp.f32 %c, %c, 0f00000000, %p;
            cvt.rni.s64.f32 \$0, %c;
            }
        ", "=l,f"(float %f)
        ret i64 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int64, Tuple{Float32}, f)
end

@inline _acc_force(::AbstractMatrix{T}, v::T) where {T<:AbstractFloat} = v
@inline _acc_force(::AbstractMatrix{Int64}, v::Float32) = _to_fixed64(v)

@inline _read_force(fc::AbstractMatrix{T}, s, d::Integer, ::Type{T}) where {T<:AbstractFloat} = @inbounds fc[d, s]
@inline _read_force(fc::AbstractMatrix{Int64}, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc[d, s])) * FIXED64_INV_SCALE

# Flush-to-zero Float32 reciprocal square root (`X1`): lowers to a single `MUFU.RSQ`
# instruction on NVPTX instead of the 5-instruction subnormal-safe wrapper of `CUDA.rsqrt`.
# Identical for every normal `r² ≥ 1.18e-38`; Float64 continues to use `CUDA.rsqrt`.
@inline _rsqrt_ftz(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline _rsqrt_ftz(x::Float64) = CUDA.rsqrt(x)

# Division-free periodic shift decode for 0..26 (avoids integer ÷/% DivideError stack frames).
@inline function _shift_vec(k::Int32, Lx::T, Ly::T, Lz::T) where {T}
    iz = k >= Int32(18) ? Int32(1) : (k >= Int32(9) ? Int32(0) : Int32(-1))
    rem = k - (iz + Int32(1)) * Int32(9)
    iy = rem >= Int32(6) ? Int32(1) : (rem >= Int32(3) ? Int32(0) : Int32(-1))
    ix = rem - (iy + Int32(1)) * Int32(3) - Int32(1)
    return (T(ix) * Lx, T(iy) * Ly, T(iz) * Lz, zero(T))
end

function _cluster_pair_kernel!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                               qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                               box::Union{NTuple{3,T},AbstractVector{T}}, ljp, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                               disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                               vc::Val{COUL}, ve::Val{E}, ::Val{SHIFT}, ::Val{PRUNE}, vtr,
                               ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                               vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,PRUNE,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    # Prefold 6/12 into SMEM for LJ_SEPARABLE and LJ_TABLE_SHARED when !E && SWM != 2
    # (LJ_LB_SHARED computes c6/c12 dynamically from (hs_i + hs_j)^6 * e4_i * e4_j).
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    # `nsplit` blocks share one super-cluster, each taking a contiguous part
    # of its entries (small systems: enough blocks to fill the device)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    # launched at the super-cluster bound; blocks beyond the device count and
    # every block after an outer-list overflow do nothing (uniform per block)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
    sab = CuStaticSharedArray(NTuple{2,T}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? SUPER : 1)
    stb = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) ? SUPER : 1)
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
        elseif I32
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], reinterpret(Int32, q_smem))
        else
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], q_smem)
        end
        if LJK == LJ_SEPARABLE
            sab[tid + 1] = (PREFOLD_LJ6 ? T(6) * s6[a] : s6[a], PREFOLD_LJ12 ? T(12) * s12[a] : s12[a])
        elseif LJK == LJ_MIXED
            sab[tid + 1] = (s6[a], s12[a])
        elseif DISP
            sab[tid + 1] = (s6[a], zero(T))
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (zero(T), zero(T), zero(T), zero(T))
        (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) && (stb[tid + 1] = (ts[a] - Int32(1)) * ntypes)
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
            lia = ljp[ts[a]]
            sli[tid + 1] = (T(0.5) * lia[1], lia[2])
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (T(0.5) * lk[1], lk[2])
                k += Int32(SUPER)
            end
        end
        sync_threads()
        if I32
            hx = Lx * _INV_2P32_F32; hy = Ly * _INV_2P32_F32; hz = Lz * _INV_2P32_F32
        else
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        end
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
            live_j = (I32 && !COUL) ? !isnan(qj) : true
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED) ? ts[js] : Int32(0)
            hsj, e4j = LJK == LJ_LB_SHARED ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? s6[js] : zero(T)
            a12j = LJK == LJ_SEPARABLE ? s12[js] : zero(T)
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            ej = zero(T); vj1 = zero(T); vj2 = zero(T); vj3 = zero(T); vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)
            Base.Cartesian.@nexprs 8 c -> begin
                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                    ii = (c - 1) * 8 + ti + 1
                    if F32S
                        xi, yi, zi, qi = sxq[ii]
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif I32
                        xi, yi, zi, qib = sxq[ii]
                        qi = reinterpret(Float32, qib)
                        dx = Float32(xi - xj) * hx
                        dy = Float32(yi - yj) * hy
                        dz = Float32(zi - zj) * hz
                    else
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = periodic_delta(xi, xj, hx, Lx)
                            dy = periodic_delta(yi, yj, hy, Ly)
                            dz = periodic_delta(zi, zj, hz, Lz)
                        end
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    qq = COUL ? qi * qj : zero(T)
                    if I32
                        # Padding and non-finite slots carry NaN in qs; reuse `qq` when COUL=true.
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j))
                    else
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf))
                    end
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if PRUNE
                        # keep the tile if any pair is inside the prune radius or excluded
                        keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                    rinv = (FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                    if LJK == LJ_TABLE_SHARED
                        c6, c12, lrc2, esh = sljp[stb[ii] + tyj]
                        c6m = DISP ? sab[ii][1] * a6j : c6
                    elseif LJK == LJ_TABLE_GLOBAL
                        c6, c12, lrc2, esh = ljp[stb[ii] + tyj]
                        c6m = DISP ? sab[ii][1] * a6j : c6
                    elseif LJK == LJ_LB_SHARED
                        hsi, e4i = sli[ii]
                        sij = hsi + hsj
                        s2 = sij * sij; s6v = s2 * s2 * s2
                        e4 = e4i * e4j
                        c6 = e4 * s6v; c12 = c6 * s6v
                        lrc2 = lrc2u
                        c6m = DISP ? sab[ii][1] * a6j : c6
                        esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
                    elseif LJK == LJ_SEPARABLE
                        a6i, a12i = sab[ii]
                        c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; c6m = c6
                        # with lattice dispersion only the repulsion is shifted (the c6 part is C² at r_c)
                        esh = E ? (DISP ? c12 * irc6 * irc6 : (c12 * irc6 - c6) * irc6) : zero(T)
                    elseif LJK == LJ_MIXED
                        sij = T(0.5) * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                        c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                    else
                        c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                    end
                    f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                                       disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                       vsame, vfast)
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
            (PRUNE && (tid & Int32(31)) == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(pm))
            r = _reduce3(fjx, fjy, fjz, ti)
            ti < Int32(3) && (Definitions.@red fc[ti + Int32(1), js] += _acc_force(fc, r))
            if E
                rv1 = _reduce3(vj1, vj2, vj3, ti)
                rv2 = _reduce3(vj4, vj5, vj6, ti)
                ej = _sum8(ej)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(1)] += rv1)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(4)] += rv2)
                ti == Int32(0) && (Definitions.@red Ec[js] += ej)
            end
        end
        lane = tid & Int32(31)
        if VT   # one Float64 atomic per warp
            w64 = Float64(wt)
            for off in (16, 8, 4, 2, 1)
                w64 += shfl_down_sync(0xffffffff, w64, off)
            end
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
                Definitions.@red fc[1, ai] += _acc_force(fc, fxi_c)
                Definitions.@red fc[2, ai] += _acc_force(fc, fyi_c)
                Definitions.@red fc[3, ai] += _acc_force(fc, fzi_c)
                if E
                    Definitions.@red Ec[ai] += ei_c
                    Definitions.@red Vc[ai, 1] += w1i_c; Definitions.@red Vc[ai, 2] += w2i_c; Definitions.@red Vc[ai, 3] += w3i_c
                    Definitions.@red Vc[ai, 4] += w4i_c; Definitions.@red Vc[ai, 5] += w5i_c; Definitions.@red Vc[ai, 6] += w6i_c
                end
            end
        end
    end
    return
end

# Slot buffers → storage order (overwriting the force slot), self energy, and
# zeroing of the slot buffers for the next evaluation.
# ADD: the slots already hold the mesh force and energy (a gather in set mode ran first).
function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ::Val{E}, ::Val{CHARGED}, ::Val{ADD}=Val(false),
                          s6s=nothing, halfdself=zero(T), ::Val{DISP}=Val(false)) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    Z = eltype(fc)
    @inbounds begin
        i = perm[s]
        if i != Int32(0)
            fxs = _read_force(fc, s, 1, T)
            fys = _read_force(fc, s, 2, T)
            fzs = _read_force(fc, s, 3, T)
            if ADD
                fx[i] += fxs; fy[i] += fys; fz[i] += fzs
            else
                fx[i] = fxs; fy[i] = fys; fz[i] = fzs
            end
            if E
                ei = Ec[s]
                if CHARGED
                    qi = q[i]
                    ei -= halfCself * qi * qi
                end
                if DISP   # the mesh's dispersion self-interaction −½ Φ₆(0) s6ᵢ² is removed here
                    s6i = s6s[s]
                    ei += T(halfdself) * s6i * s6i
                end
                Epot[i] = ADD ? Epot[i] + ei : ei
                for k in 1:6
                    V[i, k] = Vc[s, k]
                end
            end
        end
        fc[1, s] = zero(Z); fc[2, s] = zero(Z); fc[3, s] = zero(Z)
        if E
            Ec[s] = zero(T)
            for k in 1:6
                Vc[s, k] = zero(T)
            end
        end
    end
    return
end

# Scaled/restored Lennard-Jones exception pairs (see `bond_exclusion_rows`):
# evaluates `ls[k]` times the pair's exact LJ interaction (including cutoff modifier
# `ljsw` or lattice dispersion `disp` + Lorentz–Berthelot residual) for masked in-list
# pairs (`lin[k] == 1`), and `(1 − ls[k]) · c6m / r⁶` for out-of-list dispersion pairs
# (`lin[k] == 0`, cancelling the mesh's `−c6m / r⁶` to leave `−ls[k] · c6m / r⁶`).
function _lj_restore_kernel!(fx, fy, fz, Epot, V, li, lj, ls, lin, rx, ry, rz, typ, s6t, ljp, ntypes::Int32,
                             box::Union{NTuple{3,T},AbstractVector{T}}, counts, disp::DPL,
                             ljsw::LJClusterSwitch{T,VDWMOD}, ::Val{LJK}, ::Val{E}, ::Val{DISP},
                             vtr) where {T,DPL,VDWMOD,LJK,E,DISP}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    @inbounds counts[CL_ERR] != Int32(0) && return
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
        if LJK == LJ_MIXED   # `s6t` holds σ by particle; ljp[1] = (4ε, –, factor², shift)
            m4e, _, mf2, esh = ljp[1]
            sij = T(0.5) * (s6t[i] + s6t[j]); s2 = sij * sij; s6v = s2 * s2 * s2
            c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; c6m = c6
        else
            ti = typ[i]; tj = typ[j]
            c6, c12, lrc2, esh = ljp[(ti - Int32(1)) * ntypes + tj]
            c6m = DISP ? (s6t[ti] * s6t[tj]) : c6
        end
        f = zero(T)
        u = zero(T)
        if DISP
            rinv2 = one(T) / r2
            ir6 = rinv2 * rinv2 * rinv2
            if inl
                if r2 < lrc2
                    f = (T(12) * c12 * ir6 - T(6) * c6m) * ir6 * rinv2
                    E && (u = (c12 * ir6 * ir6 - esh) - c6m * ir6)
                    if LJK != LJ_SEPARABLE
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
        else
            if !(inl && r2 < lrc2)
                k += stride
                continue
            end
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
        end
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
    k += stride
    end
    return
end

# Bonded pairs restored to full Coulomb with scale 1 (no shift, as exception pairs):
# the potential shift an ordinary pair inside the cutoff carries (energy only).
function _coulomb_shift_kernel!(Epot, ci, cj, rx, ry, rz, q, C::T, rc2::T, eshift::T,
                                box::Union{NTuple{3,T},AbstractVector{T}}, counts) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds (k > length(ci) || counts[CL_ERR] != Int32(0)) && return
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

# coef · C qᵢqⱼ / r for scaled pairs inside the list and exception pairs outside it.
function _scaled_pairs_kernel!(fx, fy, fz, Epot, V, pi, pj, pc, rx, ry, rz, q, C::T,
                               box::Union{NTuple{3,T},AbstractVector{T}}, counts, ::Val{E}, vtr=nothing) where {T,E}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    @inbounds counts[CL_ERR] != Int32(0) && return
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
    k += stride
    end
    return
end


# Distance-only pruning pass (15 Oct 2026): the outer list's tiles at the current coordinates,
# kept when any pair lies inside the prune radius or is excluded, without forces; the plain pass
# then runs on the compacted working list.
# Block (64 threads: 8 i-atoms × 8 j-atoms) per super-cluster, or `nsplit` blocks sharing one.
# The keep test needs no correctly rounded separation: a branch-free nearest image and a radius
# widened by its rounding bound keep every tile the exact criterion keeps (a superset; extra
# tiles lie beyond the cutoff and add exact zeros).
@inline _prune_shmem_type(::Type{Int32}, ::Type{Float32}) = NTuple{4,Int32}
@inline _prune_shmem_type(::Type{T}, ::Type{T}) where {T} = NTuple{3,T}

function _prune_only_kernel!(m8o, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT}, qs,
                             scio, cjf, m8f, xid, masks, counts,
                             box::Union{NTuple{3,T},AbstractVector{T}}, rp2::T, nsplit::Int32) where {T,CT}
    I32 = (CT === Int32) && (T === Float32)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    S = (blockIdx().x - Int32(1)) ÷ nsplit
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    sx = CuStaticSharedArray(_prune_shmem_type(CT, T), SUPER)
    @inbounds begin
        a = S * Int32(SUPER) + tid + Int32(1)
        if I32
            sx[tid + 1] = (xs[a], ys[a], zs[a], ifelse(isnan(qs[a]), Int32(0), Int32(1)))
        else
            sx[tid + 1] = (xs[a], ys[a], zs[a])
        end
        sync_threads()
        if I32
            iLx = Lx * _INV_2P32_F32; iLy = Ly * _INV_2P32_F32; iLz = Lz * _INV_2P32_F32
        else
            iLx = one(T) / Lx; iLy = one(T) / Ly; iLz = one(T) / Lz
        end
        # |error| of each component ≤ eps·L (difference, then the fused shift), of r² ≤ eps·(6 r L + 3 r²)
        # (Int32 box fractions have |error| ≤ 2^-32·L + eps·|dx| ≪ eps·L, so the same widening is conservative)
        rp2 = rp2 + eps(T) * (T(16) * sqrt(rp2) * max(Lx, Ly, Lz) + T(16) * rp2)
        part = (blockIdx().x - Int32(1)) % nsplit
        e0 = scio[S + 1]; ne = scio[S + 2] - e0
        ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        for e in (ea + Int32(1)):eb
            imask = UInt32(m8f[Int32(2) * e - Int32(1) + w])
            pm = UInt32(0)
            if imask != UInt32(0)   # uniform per warp
                ent = cjf[e]
                cj = Int32(ent >> 6)
                hasx = (ent & UInt32(1)) != UInt32(0)
                xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                xj = xs[js]; yj = ys[js]; zj = zs[js]
                live_j = I32 ? !isnan(qs[js]) : true
                Base.Cartesian.@nexprs 8 c -> begin
                    if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                        if I32
                            xi, yi, zi, li = sx[(c - 1) * 8 + ti + 1]
                            dx = Float32(xi - xj) * iLx
                            dy = Float32(yi - yj) * iLy
                            dz = Float32(zi - zj) * iLz
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (li != Int32(0)) & live_j
                        else
                            xi, yi, zi = sx[(c - 1) * 8 + ti + 1]
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            dx = muladd(-Lx, round(dx * iLx), dx); dy = muladd(-Ly, round(dy * iLy), dy); dz = muladd(-Lz, round(dz * iLz), dz)
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf))
                        end
                        excluded = hasx ? (((masks[xb + Int32(c)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                end
            end
            (tid & Int32(31)) == Int32(0) && (m8o[Int32(2) * e - Int32(1) + w] = UInt8(pm))
        end
    end
    return
end


# =========================
#   CP4e: Warp tile cutoff skip (E=false, maxregs=64) & Half4 128-thread kernel (E=true, maxregs=96)
# =========================
# Composed with CP4a (LJ_LB_SHARED), CP4c (Int32 slots), CP4c2 (FAST_PAIR_BODY), and FP1 (1-4 LJ).
const CP4E_OPT = Ref(true)

function _cluster_pair_kernel_skip!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                    qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, ljp, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                    disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                    vc::Val{COUL}, ve::Val{E}, ::Val{SHIFT}, vtr,
                                    ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                    vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
    sab = CuStaticSharedArray(NTuple{2,T}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? SUPER : 1)
    stb = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) ? SUPER : 1)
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
        elseif I32
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], reinterpret(Int32, q_smem))
        else
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], q_smem)
        end
        if LJK == LJ_SEPARABLE
            sab[tid + 1] = (PREFOLD_LJ6 ? T(6) * s6[a] : s6[a], PREFOLD_LJ12 ? T(12) * s12[a] : s12[a])
        elseif LJK == LJ_MIXED
            sab[tid + 1] = (s6[a], s12[a])
        elseif DISP
            sab[tid + 1] = (s6[a], zero(T))
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (zero(T), zero(T), zero(T), zero(T))
        (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) && (stb[tid + 1] = (ts[a] - Int32(1)) * ntypes)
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
            lia = ljp[ts[a]]
            sli[tid + 1] = (T(0.5) * lia[1], lia[2])
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (T(0.5) * lk[1], lk[2])
                k += Int32(SUPER)
            end
        end
        sync_threads()
        if I32
            hx = Lx * _INV_2P32_F32; hy = Ly * _INV_2P32_F32; hz = Lz * _INV_2P32_F32
        else
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        end
        Base.Cartesian.@nexprs 8 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        wt = zero(T)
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
            imask == UInt32(0) && continue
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
            live_j = (I32 && !COUL) ? !isnan(qj) : true
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED) ? ts[js] : Int32(0)
            hsj, e4j = LJK == LJ_LB_SHARED ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? s6[js] : zero(T)
            a12j = LJK == LJ_SEPARABLE ? s12[js] : zero(T)
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            ej = zero(T); vj1 = zero(T); vj2 = zero(T); vj3 = zero(T); vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)
            Base.Cartesian.@nexprs 8 c -> begin
                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                    ii = (c - 1) * 8 + ti + 1
                    if F32S
                        xi, yi, zi, qi = sxq[ii]
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif I32
                        xi, yi, zi, qib = sxq[ii]
                        qi = reinterpret(Float32, qib)
                        dx = Float32(xi - xj) * hx
                        dy = Float32(yi - yj) * hy
                        dz = Float32(zi - zj) * hz
                    else
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = periodic_delta(xi, xj, hx, T(2) * hx)
                            dy = periodic_delta(yi, yj, hy, T(2) * hy)
                            dz = periodic_delta(zi, zj, hz, T(2) * hz)
                        end
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    qq = COUL ? qi * qj : zero(T)
                    if I32
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j))
                    else
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf))
                    end
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        rinv = (FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                        if LJK == LJ_TABLE_SHARED
                            c6, c12, lrc2, esh = sljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_TABLE_GLOBAL
                            c6, c12, lrc2, esh = ljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_LB_SHARED
                            hsi, e4i = sli[ii]
                            sij = hsi + hsj
                            s2 = sij * sij; s6v = s2 * s2 * s2
                            e4 = e4i * e4j
                            c6 = e4 * s6v; c12 = c6 * s6v
                            lrc2 = lrc2u
                            c6m = DISP ? sab[ii][1] * a6j : c6
                            esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
                        elseif LJK == LJ_SEPARABLE
                            a6i, a12i = sab[ii]
                            c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; c6m = c6
                            esh = E ? (DISP ? c12 * irc6 * irc6 : (c12 * irc6 - c6) * irc6) : zero(T)
                        elseif LJK == LJ_MIXED
                            sij = T(0.5) * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                        f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                                           disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                           vsame, vfast)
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
            ti < Int32(3) && (Definitions.@red fc[ti + Int32(1), js] += _acc_force(fc, r))
            if E
                rv1 = _reduce3(vj1, vj2, vj3, ti)
                rv2 = _reduce3(vj4, vj5, vj6, ti)
                ej = _sum8(ej)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(1)] += rv1)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(4)] += rv2)
                ti == Int32(0) && (Definitions.@red Ec[js] += ej)
            end
        end
        lane = tid & Int32(31)
        if VT
            w64 = Float64(wt)
            for off in (16, 8, 4, 2, 1)
                w64 += shfl_down_sync(0xffffffff, w64, off)
            end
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
                Definitions.@red fc[1, ai] += _acc_force(fc, fxi_c)
                Definitions.@red fc[2, ai] += _acc_force(fc, fyi_c)
                Definitions.@red fc[3, ai] += _acc_force(fc, fzi_c)
                if E
                    Definitions.@red Ec[ai] += ei_c
                    Definitions.@red Vc[ai, 1] += w1i_c; Definitions.@red Vc[ai, 2] += w2i_c; Definitions.@red Vc[ai, 3] += w3i_c
                    Definitions.@red Vc[ai, 4] += w4i_c; Definitions.@red Vc[ai, 5] += w5i_c; Definitions.@red Vc[ai, 6] += w6i_c
                end
            end
        end
    end
    return
end

function _cluster_pair_kernel_half4!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                     qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                     box::Union{NTuple{3,T},AbstractVector{T}}, ljp, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                     disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                     vc::Val{COUL}, ve::Val{E}, ::Val{SHIFT}, vtr,
                                     ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                     vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    half = tid >> Int32(6)
    ltid = tid & Int32(63)
    ti = ltid & Int32(7); tj = ltid >> Int32(3); w = ltid >> Int32(5); lane = tid & Int32(31)
    cbase = half * Int32(4)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
    sab = CuStaticSharedArray(NTuple{2,T}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? SUPER : 1)
    stb = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) ? SUPER : 1)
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
            ssh[k_sh + 1] = _shift_vec(k_sh, Lx, Ly, Lz)
        end
        if half == Int32(0)
            a_loc = ltid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            if F32S
                pq = xs[a]
                sxq[a_loc] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
            elseif I32
                q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
                sxq[a_loc] = (xs[a], ys[a], zs[a], reinterpret(Int32, q_smem))
            else
                q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
                sxq[a_loc] = (xs[a], ys[a], zs[a], q_smem)
            end
            if LJK == LJ_SEPARABLE
                sab[a_loc] = (PREFOLD_LJ6 ? T(6) * s6[a] : s6[a], PREFOLD_LJ12 ? T(12) * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[a_loc] = (s6[a], s12[a])
            elseif DISP
                sab[a_loc] = (s6[a], zero(T))
            end
            (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) && (stb[a_loc] = (ts[a] - Int32(1)) * ntypes)
            if LJK == LJ_LB_SHARED
                lia = ljp[ts[a]]
                sli[a_loc] = (T(0.5) * lia[1], lia[2])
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
                lk = ljp[k]
                slb[k] = (T(0.5) * lk[1], lk[2])
                k += Int32(2 * SUPER)
            end
        end
        sync_threads()
        if I32
            hx = Lx * _INV_2P32_F32; hy = Ly * _INV_2P32_F32; hz = Lz * _INV_2P32_F32
        else
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        end
        Base.Cartesian.@nexprs 4 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        wt = zero(T)
        if E
            Base.Cartesian.@nexprs 4 c -> (ei_c = zero(T); w1i_c = zero(T); w2i_c = zero(T); w3i_c = zero(T);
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
            live_j = (I32 && !COUL) ? !isnan(qj) : true
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED) ? ts[js] : Int32(0)
            hsj, e4j = LJK == LJ_LB_SHARED ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? s6[js] : zero(T)
            a12j = LJK == LJ_SEPARABLE ? s12[js] : zero(T)
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            ej = zero(T); vj1 = zero(T); vj2 = zero(T); vj3 = zero(T); vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)
            Base.Cartesian.@nexprs 4 c -> begin
                if (imask4 >> (c - 1)) & UInt32(1) != UInt32(0)
                    c0 = cbase + Int32(c - 1)
                    ii = c0 * Int32(8) + ti + Int32(1)
                    if F32S
                        xi, yi, zi, qi = sxq[ii]
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif I32
                        xi, yi, zi, qib = sxq[ii]
                        qi = reinterpret(Float32, qib)
                        dx = Float32(xi - xj) * hx
                        dy = Float32(yi - yj) * hy
                        dz = Float32(zi - zj) * hz
                    else
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = periodic_delta(xi, xj, hx, T(2) * hx)
                            dy = periodic_delta(yi, yj, hy, T(2) * hy)
                            dz = periodic_delta(zi, zj, hz, T(2) * hz)
                        end
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    qq = COUL ? qi * qj : zero(T)
                    if I32
                        ok = ((cj != S * Int32(8) + c0) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j))
                    else
                        ok = ((cj != S * Int32(8) + c0) | (tj > ti)) & (r2 < T(Inf))
                    end
                    excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        rinv = (FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                        if LJK == LJ_TABLE_SHARED
                            c6, c12, lrc2, esh = sljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_TABLE_GLOBAL
                            c6, c12, lrc2, esh = ljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_LB_SHARED
                            hsi, e4i = sli[ii]
                            sij = hsi + hsj
                            s2 = sij * sij; s6v = s2 * s2 * s2
                            e4 = e4i * e4j
                            c6 = e4 * s6v; c12 = c6 * s6v
                            lrc2 = lrc2u
                            c6m = DISP ? sab[ii][1] * a6j : c6
                            esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
                        elseif LJK == LJ_SEPARABLE
                            a6i, a12i = sab[ii]
                            c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; c6m = c6
                            esh = E ? (DISP ? c12 * irc6 * irc6 : (c12 * irc6 - c6) * irc6) : zero(T)
                        elseif LJK == LJ_MIXED
                            sij = T(0.5) * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                        f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                                           disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                           vsame, vfast)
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
            ti < Int32(3) && (Definitions.@red fc[ti + Int32(1), js] += _acc_force(fc, r))
            if E
                rv1 = _reduce3(vj1, vj2, vj3, ti)
                rv2 = _reduce3(vj4, vj5, vj6, ti)
                ej = _sum8(ej)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(1)] += rv1)
                ti < Int32(3) && (Definitions.@red Vc[js, ti + Int32(4)] += rv2)
                ti == Int32(0) && (Definitions.@red Ec[js] += ej)
            end
        end
        if VT
            w64 = Float64(wt)
            for off in (16, 8, 4, 2, 1)
                w64 += shfl_down_sync(0xffffffff, w64, off)
            end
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
                Definitions.@red fc[1, ai] += _acc_force(fc, fxi_c)
                Definitions.@red fc[2, ai] += _acc_force(fc, fyi_c)
                Definitions.@red fc[3, ai] += _acc_force(fc, fzi_c)
                if E
                    Definitions.@red Ec[ai] += ei_c
                    Definitions.@red Vc[ai, 1] += w1i_c; Definitions.@red Vc[ai, 2] += w2i_c; Definitions.@red Vc[ai, 3] += w3i_c
                    Definitions.@red Vc[ai, 4] += w4i_c; Definitions.@red Vc[ai, 5] += w5i_c; Definitions.@red Vc[ai, 6] += w6i_c
                end
            end
        end
    end
    return
end


# =========================
#   CP4f: Fast distance-only pruning kernel (256-thread 4-slice, LDS.128 sx, I32 + F32/F64 bbox PBC hoist)
# =========================
const FAST_PRUNE = Ref(true)

function _prune_only_kernel_fast!(m8o, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT}, qs,
                                  scio, cjf, m8f, xid, masks, counts,
                                  box::Union{NTuple{3,T},AbstractVector{T}}, rp2::T, nsplit::Int32,
                                  ::Val{NSLICE}, ::Val{SPLIT}) where {T,CT,NSLICE,SPLIT}
    I32 = (CT === Int32) && (T === Float32)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    slice = NSLICE == 1 ? Int32(0) : (tid >> Int32(6))
    ltid = NSLICE == 1 ? tid : (tid & Int32(63))
    ti = ltid & Int32(7); tj = ltid >> Int32(3); w = ltid >> Int32(5); lane = ltid & Int32(31)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    sx = CuStaticSharedArray(NTuple{4,CT}, SUPER)
    sbb = CuStaticSharedArray(T, I32 ? 1 : 12)
    xs = CUDA.Const(xs); ys = CUDA.Const(ys); zs = CUDA.Const(zs); qs = CUDA.Const(qs)
    scio = CUDA.Const(scio); cjf = CUDA.Const(cjf); m8f = CUDA.Const(m8f)
    xid = CUDA.Const(xid); masks = CUDA.Const(masks)
    @inbounds begin
        if slice == Int32(0)
            a = S * Int32(SUPER) + ltid + Int32(1)
            xi0 = xs[a]; yi0 = ys[a]; zi0 = zs[a]
            if I32
                sx[ltid + Int32(1)] = (xi0, yi0, zi0, ifelse(isnan(qs[a]), Int32(0), Int32(1)))
            else
                sx[ltid + Int32(1)] = (xi0, yi0, zi0, zero(T))
                lx = isnan(xi0) ? T(Inf) : xi0; ux = isnan(xi0) ? T(-Inf) : xi0
                ly = isnan(yi0) ? T(Inf) : yi0; uy = isnan(yi0) ? T(-Inf) : yi0
                lz = isnan(zi0) ? T(Inf) : zi0; uz = isnan(zi0) ? T(-Inf) : zi0
                for off in (16, 8, 4, 2, 1)
                    lx = min(lx, shfl_down_sync(0xffffffff, lx, off))
                    ux = max(ux, shfl_down_sync(0xffffffff, ux, off))
                    ly = min(ly, shfl_down_sync(0xffffffff, ly, off))
                    uy = max(uy, shfl_down_sync(0xffffffff, uy, off))
                    lz = min(lz, shfl_down_sync(0xffffffff, lz, off))
                    uz = max(uz, shfl_down_sync(0xffffffff, uz, off))
                end
                if lane == Int32(0)
                    b = w * Int32(6)
                    sbb[b + Int32(1)] = lx; sbb[b + Int32(2)] = ux
                    sbb[b + Int32(3)] = ly; sbb[b + Int32(4)] = uy
                    sbb[b + Int32(5)] = lz; sbb[b + Int32(6)] = uz
                end
            end
        end
        sync_threads()
        if !I32
            if tid == Int32(0)
                hx0 = T(0.5) * Lx; hy0 = T(0.5) * Ly; hz0 = T(0.5) * Lz
                minx = min(sbb[1], sbb[7]);  maxx = max(sbb[2], sbb[8])
                miny = min(sbb[3], sbb[9]);  maxy = max(sbb[4], sbb[10])
                minz = min(sbb[5], sbb[11]); maxz = max(sbb[6], sbb[12])
                shx0 = T(0.5) * (maxx - minx) + eps(T) * T(8) * max(Lx, max(abs(minx), abs(maxx)))
                shy0 = T(0.5) * (maxy - miny) + eps(T) * T(8) * max(Ly, max(abs(miny), abs(maxy)))
                shz0 = T(0.5) * (maxz - minz) + eps(T) * T(8) * max(Lz, max(abs(minz), abs(maxz)))
                sbb[1] = T(0.5) * (minx + maxx); sbb[2] = T(0.5) * (miny + maxy); sbb[3] = T(0.5) * (minz + maxz)
                sbb[4] = hx0 - shx0; sbb[5] = hy0 - shy0; sbb[6] = hz0 - shz0
                sbb[7] = hx0; sbb[8] = hy0; sbb[9] = hz0
                sbb[10] = one(T) / Lx; sbb[11] = one(T) / Ly; sbb[12] = one(T) / Lz
            end
            sync_threads()
        end
        iLx_s = I32 ? Lx * _INV_2P32_F32 : zero(T)
        iLy_s = I32 ? Ly * _INV_2P32_F32 : zero(T)
        iLz_s = I32 ? Lz * _INV_2P32_F32 : zero(T)
        scx = I32 ? zero(T) : sbb[1]; scy = I32 ? zero(T) : sbb[2]; scz = I32 ? zero(T) : sbb[3]
        limx = I32 ? zero(T) : sbb[4]; limy = I32 ? zero(T) : sbb[5]; limz = I32 ? zero(T) : sbb[6]
        rp2 = rp2 + eps(T) * (T(16) * sqrt(rp2) * max(Lx, Ly, Lz) + T(16) * rp2)
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            e0 = scio[S + 1]; ne = scio[S + 2] - e0
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea = scio[S + 1]; eb = scio[S + 2]
        end
        S8 = S * Int32(8)
        for e in (ea + Int32(1) + slice):Int32(NSLICE):eb
            imask = UInt32(m8f[Int32(2) * e - Int32(1) + w])
            pm = UInt32(0)
            if imask != UInt32(0)
                ent = cjf[e]
                cj = Int32(ent >> 6)
                hasx = (ent & UInt32(1)) != UInt32(0)
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                xj = xs[js]; yj = ys[js]; zj = zs[js]
                live_j = I32 ? !isnan(qs[js]) : true
                offdiag = (cj >> Int32(3)) != S
                if I32
                    if !hasx && offdiag
                        Base.Cartesian.@nexprs 8 c -> begin
                            if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                                xi, yi, zi, li = sx[(c - 1) * 8 + ti + 1]
                                dx = Float32(xi - xj) * iLx_s
                                dy = Float32(yi - yj) * iLy_s
                                dz = Float32(zi - zj) * iLz_s
                                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                                keep = vote_any_sync(0xffffffff, (li != Int32(0)) & live_j & (r2 < rp2))
                                pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                            end
                        end
                    else
                        xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                        while imask != UInt32(0)
                            c0 = Int32(trailing_zeros(imask))
                            imask &= imask - UInt32(1)
                            xi, yi, zi, li = sx[c0 * Int32(8) + ti + Int32(1)]
                            dx = Float32(xi - xj) * iLx_s
                            dy = Float32(yi - yj) * iLy_s
                            dz = Float32(zi - zj) * iLz_s
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj != S8 + c0) | (tj > ti)) & (li != Int32(0)) & live_j
                            excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                            keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                            pm |= ifelse(keep, UInt32(1) << c0, UInt32(0))
                        end
                    end
                else
                    if !hasx && offdiag
                        need_pbc = vote_any_sync(0xffffffff, (abs(scx - xj) > limx) | (abs(scy - yj) > limy) | (abs(scz - zj) > limz))
                        if !need_pbc
                            Base.Cartesian.@nexprs 8 c -> begin
                                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                                    xi, yi, zi, _ = sx[(c - 1) * 8 + ti + 1]
                                    dx = xi - xj; dy = yi - yj; dz = zi - zj
                                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                                    keep = vote_any_sync(0xffffffff, r2 < rp2)
                                    pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                                end
                            end
                        else
                            hx = sbb[7]; hy = sbb[8]; hz = sbb[9]
                            Lx2 = T(2) * hx; Ly2 = T(2) * hy; Lz2 = T(2) * hz
                            iLx = sbb[10]; iLy = sbb[11]; iLz = sbb[12]
                            while imask != UInt32(0)
                                c0 = Int32(trailing_zeros(imask))
                                imask &= imask - UInt32(1)
                                xi, yi, zi, _ = sx[c0 * Int32(8) + ti + Int32(1)]
                                dx = xi - xj; dy = yi - yj; dz = zi - zj
                                if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                                    dx = muladd(-Lx2, round(dx * iLx), dx)
                                    dy = muladd(-Ly2, round(dy * iLy), dy)
                                    dz = muladd(-Lz2, round(dz * iLz), dz)
                                end
                                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                                keep = vote_any_sync(0xffffffff, r2 < rp2)
                                pm |= ifelse(keep, UInt32(1) << c0, UInt32(0))
                            end
                        end
                    else
                        hx = sbb[7]; hy = sbb[8]; hz = sbb[9]
                        Lx2 = T(2) * hx; Ly2 = T(2) * hy; Lz2 = T(2) * hz
                        iLx = sbb[10]; iLy = sbb[11]; iLz = sbb[12]
                        xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                        while imask != UInt32(0)
                            c0 = Int32(trailing_zeros(imask))
                            imask &= imask - UInt32(1)
                            xi, yi, zi, _ = sx[c0 * Int32(8) + ti + Int32(1)]
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                                dx = muladd(-Lx2, round(dx * iLx), dx)
                                dy = muladd(-Ly2, round(dy * iLy), dy)
                                dz = muladd(-Lz2, round(dz * iLz), dz)
                            end
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj != S8 + c0) | (tj > ti)) & (r2 < T(Inf))
                            excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                            keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                            pm |= ifelse(keep, UInt32(1) << c0, UInt32(0))
                        end
                    end
                end
            end
            lane == Int32(0) && (m8o[Int32(2) * e - Int32(1) + w] = UInt8(pm))
        end
    end
    return
end


# =========================
#   v0.9 Stage 2: F32-Shift Razor Direct-Space Pair Kernel & AABB-Guarded 8-Warp Prune
# =========================
# Uses packed `posq::CuVector{NTuple{4,Float32}}` (centered `[-L/2, L/2)` coordinates with
# NaN padding) and the 5-bit periodic image shift `sh ∈ 0..26` already encoded in `cjw`
# (with sentinel `sh == 27` for periodic wrap on sparse/vapor clusters).
# Box lengths `(Lx, Ly, Lz)` are stashed in `ssh[28]` so zero box registers stay live across
# the hot inner loop (`r <= 64, local_bytes == 0` across all LJ models and LJPME dispersion).
function _cluster_pair_kernel_f32shift!(fc, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                        box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                        ljp, ntypes::Int32, lrc2u::Float32, irc6::Float32,
                                        coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32,
                                        vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, ::Val{SHIFT},
                                        vtr, ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                        vfast::Val{FAST}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,FAST}
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    S = blockIdx().x - Int32(1)
    part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5); lane = tid & Int32(31)

    sxq  = CuStaticSharedArray(NTuple{4,Float32}, SUPER)
    sab  = CuStaticSharedArray(NTuple{2,Float32}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? SUPER : 1)
    stb  = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) ? SUPER : 1)
    sljp = CuStaticSharedArray(NTuple{4,Float32}, LJK == LJ_TABLE_SHARED ? MAX_SHARED_TABLE : 1)
    slb  = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli  = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? SUPER : 1)
    ssh  = CuStaticSharedArray(NTuple{4,Float32}, 28)
    posq = CUDA.Const(posq); ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12)
    ljp = CUDA.Const(ljp); cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    @inbounds begin
        if tid < Int32(28)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            ssh[tid + Int32(1)] = tid < Int32(27) ? _shift_vec(tid, Lx, Ly, Lz) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        end
        a = S * Int32(SUPER) + tid + Int32(1)
        pq = posq[a]
        sxq[tid + Int32(1)] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
        if LJK == LJ_SEPARABLE
            sab[tid + Int32(1)] = (PREFOLD_LJ6 ? 6.0f0 * s6[a] : s6[a], PREFOLD_LJ12 ? 12.0f0 * s12[a] : s12[a])
        elseif LJK == LJ_MIXED
            sab[tid + Int32(1)] = (s6[a], s12[a])
        elseif DISP
            sab[tid + Int32(1)] = (s6[a], 0.0f0)
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL) && (stb[tid + Int32(1)] = (ts[a] - Int32(1)) * ntypes)
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            while k <= ntypes * ntypes
                if PREFOLD_LJ6 || PREFOLD_LJ12
                    c6e, c12e, rc2e, eshe = ljp[k]
                    sljp[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e, rc2e, eshe)
                else
                    sljp[k] = ljp[k]
                end
                k += Int32(SUPER)
            end
        elseif LJK == LJ_LB_SHARED
            lia = ljp[ts[a]]
            sli[tid + Int32(1)] = (0.5f0 * lia[1], lia[2])
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (0.5f0 * lk[1], lk[2])
                k += Int32(SUPER)
            end
        end
        sync_threads()

        Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
        wt = 0.0f0
        e0 = sci[S + Int32(1)]; ne = sci[S + Int32(2)] - e0
        ea = e0 + ((ne * part) >> nsplit_shift)
        eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
        S8 = S * Int32(8)
        rp2_fast = SAME_RC ? coul.rc2 : rp2
        for e in (ea + Int32(1)):eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + w])
            imask == UInt32(0) && continue
            ent = cjl[e]
            cj = Int32(ent >> Int32(6))
            sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            hasx = (ent & UInt32(1)) != UInt32(0)
            offdiag = (cj >> Int32(3)) != S
            sh = ssh[sh_id + Int32(1)]
            js = cj * Int32(CLUSTER) + tj + Int32(1)
            jpq = posq[js]
            xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED) ? ts[js] : Int32(0)
            hsj, e4j = LJK == LJ_LB_SHARED ? slb[tyj] : (0.0f0, 0.0f0)
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || DISP) ? s6[js] : 0.0f0
            a12j = LJK == LJ_SEPARABLE ? s12[js] : 0.0f0
            fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0

            if !hasx && offdiag && (sh_id < Int32(27))
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((imask >> (c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if r2 < rp2_fast
                            rinv = FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                            if LJK == LJ_TABLE_SHARED
                                c6, c12, lrc2, _ = sljp[stb[ii] + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            elseif LJK == LJ_TABLE_GLOBAL
                                c6, c12, lrc2, _ = ljp[stb[ii] + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            elseif LJK == LJ_LB_SHARED
                                hsi, e4i = sli[ii]
                                sij = hsi + hsj
                                s2 = sij * sij; s6v = s2 * s2 * s2
                                e4 = e4i * e4j
                                c6 = e4 * s6v; c12 = c6 * s6v
                                lrc2 = lrc2u
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            elseif LJK == LJ_SEPARABLE
                                a6i, a12i = sab[ii]
                                c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; c6m = c6
                            elseif LJK == LJ_MIXED
                                sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                                c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; c6m = c6
                            else
                                c6 = 0.0f0; c12 = 0.0f0; lrc2 = 0.0f0; c6m = 0.0f0
                            end
                            f = pair_force_plain(r2, rinv, qi, qj, c6, c12, lrc2, coul, vlj, vc, disp, vd,
                                                 c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                 vsame, vfast)
                            VT && (wt = muladd(f, r2, wt))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end
            else
                xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                while imask != UInt32(0)
                    c0 = unsafe_trunc(Int32, trailing_zeros(imask))
                    imask &= imask - UInt32(1)
                    ii = c0 * Int32(8) + ti + Int32(1)
                    xi, yi, zi, qi = sxq[ii]
                    dx = xi - xj; dy = yi - yj; dz = zi - zj
                    if sh_id == Int32(27)
                        bx, by, bz = Definitions.box_lengths(box, Val(3))
                        dx -= ifelse(dx > 0.5f0 * bx, bx, ifelse(dx < -0.5f0 * bx, -bx, 0.0f0))
                        dy -= ifelse(dy > 0.5f0 * by, by, ifelse(dy < -0.5f0 * by, -by, 0.0f0))
                        dz -= ifelse(dz > 0.5f0 * bz, bz, ifelse(dz < -0.5f0 * bz, -bz, 0.0f0))
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    ok = ((cj != S8 + c0) | (tj > ti)) & (r2 < Inf32)
                    excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if ok & ((r2 < rp2) | excluded)
                        rinv = FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                        qq = COUL ? qi * qj : 0.0f0
                        if LJK == LJ_TABLE_SHARED
                            c6, c12, lrc2, esh = sljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_TABLE_GLOBAL
                            c6, c12, lrc2, esh = ljp[stb[ii] + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_LB_SHARED
                            hsi, e4i = sli[ii]
                            sij = hsi + hsj
                            s2 = sij * sij; s6v = s2 * s2 * s2
                            e4 = e4i * e4j
                            c6 = e4 * s6v; c12 = c6 * s6v
                            lrc2 = lrc2u; esh = 0.0f0
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        elseif LJK == LJ_SEPARABLE
                            a6i, a12i = sab[ii]
                            c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; esh = 0.0f0; c6m = c6
                        elseif LJK == LJ_MIXED
                            sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                        else
                            c6 = 0.0f0; c12 = 0.0f0; lrc2 = 0.0f0; esh = 0.0f0; c6m = 0.0f0
                        end
                        f, _ = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, Val(false),
                                          disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                          vsame, vfast)
                        VT && (wt = muladd(f, r2, wt))
                        fxp = f * dx; fyp = f * dy; fzp = f * dz
                        Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                        fjx -= fxp; fjy -= fyp; fjz -= fzp
                    end
                end
            end
            r = _reduce3(fjx, fjy, fjz, ti)
            ti < Int32(3) && (Definitions.@red fc[ti + Int32(1), js] += _acc_force(fc, r))
        end
        if VT
            w64 = Float64(wt)
            for off in (16, 8, 4, 2, 1)
                w64 += shfl_down_sync(0xffffffff, w64, off)
            end
            lane == Int32(0) && w64 != 0.0 && Definitions.@red vtr[1] += w64
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                Definitions.@red fc[1, ai] += _acc_force(fc, fxi_c)
                Definitions.@red fc[2, ai] += _acc_force(fc, fyi_c)
                Definitions.@red fc[3, ai] += _acc_force(fc, fzi_c)
            end
        end
    end
    return
end

# 8-warp (256-thread) AABB-guarded F32-shift distance-only pruning pass with fused `cntc` count.
# Stashes `(Lx, Ly, Lz, rp2_s)` in `ssh[28]` (zero `sqrt`, zero `inv(L)`, zero live box regs ->
# ~48 registers and `local_bytes == 0`).
function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, scio, cjf, m8f, xid, masks, counts,
                                 box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                 rp::Float32, nsplit_shift::Int32)
    S = blockIdx().x - Int32(1)
    part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj4 = lane >> Int32(3)

    si_posq = CuStaticSharedArray(NTuple{4,Float32}, SUPER)
    si_lo   = CuStaticSharedArray(NTuple{4,Float32}, CLUSTER)
    si_hi   = CuStaticSharedArray(NTuple{4,Float32}, CLUSTER)
    ssh     = CuStaticSharedArray(NTuple{4,Float32}, 28)
    swcnt   = CuStaticSharedArray(Int32, 8)
    g_base = S * Int32(SUPER); ci0 = S * Int32(CLUSTER)
    @inbounds begin
        tid < Int32(SUPER) && (si_posq[tid + Int32(1)] = posq[g_base + tid + Int32(1)])
        if tid < Int32(CLUSTER)
            si_lo[tid + Int32(1)] = bb_lo[ci0 + tid + Int32(1)]
            si_hi[tid + Int32(1)] = bb_hi[ci0 + tid + Int32(1)]
        end
        if tid < Int32(28)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            if tid < Int32(27)
                ssh[tid + Int32(1)] = _shift_vec(tid, Lx, Ly, Lz)
            else
                rp2 = rp * rp
                rp2_w = rp2 + eps(Float32) * (32.0f0 * rp * max(Lx, Ly, Lz) + 32.0f0 * rp2)
                ssh[28] = (Lx, Ly, Lz, rp2_w)
            end
        end
    end
    sync_threads()

    wlive = Int32(0)
    @inbounds begin
        rp2_s = ssh[28][4]
        e0 = scio[S + Int32(1)]; ne = scio[S + Int32(2)] - e0
        ea = e0 + ((ne * part) >> nsplit_shift)
        eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
        e = ea + Int32(1) + wid
        while e <= eb
            m_in0 = UInt32(m8f[Int32(2) * e - Int32(1)])
            m_in1 = UInt32(m8f[Int32(2) * e])
            m_in = m_in0 | m_in1
            mw0 = UInt32(0); mw1 = UInt32(0)
            if m_in != UInt32(0)
                ent = cjf[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                hasx = (ent & UInt32(1)) != UInt32(0)
                offdiag = (cj >> Int32(3)) != S
                use_shift = (sh_id < Int32(27))

                sure = false; maybe = false
                if use_shift
                    sh = ssh[sh_id + Int32(1)]
                    jlo = bb_lo[cj + Int32(1)]; jhi = bb_hi[cj + Int32(1)]
                    jx0 = jlo[1] + sh[1]; jy0 = jlo[2] + sh[2]; jz0 = jlo[3] + sh[3]
                    jx1 = jhi[1] + sh[1]; jy1 = jhi[2] + sh[2]; jz1 = jhi[3] + sh[3]
                    j_both = jlo[4] > 0.5f0
                    if lane < Int32(8) && (((m_in >> lane) & UInt32(1)) != UInt32(0)) && (jlo[1] < 5.0f8)
                        ilo = si_lo[lane + Int32(1)]; ihi = si_hi[lane + Int32(1)]
                        if ilo[1] < 5.0f8
                            dx = max(0.0f0, max(ilo[1] - jx1, jx0 - ihi[1]))
                            dy = max(0.0f0, max(ilo[2] - jy1, jy0 - ihi[2]))
                            dz = max(0.0f0, max(ilo[3] - jz1, jz0 - ihi[3]))
                            if muladd(dx, dx, muladd(dy, dy, dz * dz)) < rp2_s
                                if !hasx && offdiag && j_both
                                    px = max(abs(ihi[1] - jx0), abs(jx1 - ilo[1]))
                                    py = max(abs(ihi[2] - jy0), abs(jy1 - ilo[2]))
                                    pz = max(abs(ihi[3] - jz0), abs(jz1 - ilo[3]))
                                    if muladd(px, px, muladd(py, py, pz * pz)) < rp2_s
                                        sure = true
                                    else
                                        maybe = true
                                    end
                                else
                                    maybe = true
                                end
                            elseif hasx
                                maybe = true
                            end
                        end
                    end
                    bsure = vote_ballot_sync(0xffffffff, sure) & UInt32(0xff)
                    mc = vote_ballot_sync(0xffffffff, maybe) & UInt32(0xff)
                    mw0 = bsure & m_in0
                    mw1 = bsure & m_in1
                else
                    mc = m_in
                end
                if mc != UInt32(0)
                    j_base = cj * Int32(8) + tj4 + Int32(1)
                    jp0 = posq[j_base]
                    jp1 = posq[j_base + Int32(4)]
                    if use_shift && !hasx && offdiag
                        sh = ssh[sh_id + Int32(1)]
                        xj0 = jp0[1] + sh[1]; yj0 = jp0[2] + sh[2]; zj0 = jp0[3] + sh[3]
                        xj1 = jp1[1] + sh[1]; yj1 = jp1[2] + sh[2]; zj1 = jp1[3] + sh[3]
                        while mc != UInt32(0)
                            k = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ip = si_posq[k * Int32(8) + ti + Int32(1)]
                            dx0 = ip[1] - xj0; dy0 = ip[2] - yj0; dz0 = ip[3] - zj0
                            vote_any_sync(0xffffffff, muladd(dx0, dx0, muladd(dy0, dy0, dz0 * dz0)) < rp2_s) && (mw0 |= (UInt32(1) << k))
                            dx1 = ip[1] - xj1; dy1 = ip[2] - yj1; dz1 = ip[3] - zj1
                            vote_any_sync(0xffffffff, muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1)) < rp2_s) && (mw1 |= (UInt32(1) << k))
                        end
                    else
                        xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                        sh = use_shift ? ssh[sh_id + Int32(1)] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
                        xj0 = jp0[1] + sh[1]; yj0 = jp0[2] + sh[2]; zj0 = jp0[3] + sh[3]
                        xj1 = jp1[1] + sh[1]; yj1 = jp1[2] + sh[2]; zj1 = jp1[3] + sh[3]
                        tj_hi = tj4 + Int32(4)
                        while mc != UInt32(0)
                            k = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ip = si_posq[k * Int32(8) + ti + Int32(1)]
                            ebits = hasx ? masks[xb + k + Int32(1)] : UInt64(0)
                            dx0 = ip[1] - xj0; dy0 = ip[2] - yj0; dz0 = ip[3] - zj0
                            dx1 = ip[1] - xj1; dy1 = ip[2] - yj1; dz1 = ip[3] - zj1
                            if !use_shift
                                bx, by, bz, _ = ssh[28]
                                dx0 -= ifelse(dx0 > 0.5f0 * bx, bx, ifelse(dx0 < -0.5f0 * bx, -bx, 0.0f0))
                                dy0 -= ifelse(dy0 > 0.5f0 * by, by, ifelse(dy0 < -0.5f0 * by, -by, 0.0f0))
                                dz0 -= ifelse(dz0 > 0.5f0 * bz, bz, ifelse(dz0 < -0.5f0 * bz, -bz, 0.0f0))
                                dx1 -= ifelse(dx1 > 0.5f0 * bx, bx, ifelse(dx1 < -0.5f0 * bx, -bx, 0.0f0))
                                dy1 -= ifelse(dy1 > 0.5f0 * by, by, ifelse(dy1 < -0.5f0 * by, -by, 0.0f0))
                                dz1 -= ifelse(dz1 > 0.5f0 * bz, bz, ifelse(dz1 < -0.5f0 * bz, -bz, 0.0f0))
                            end
                            r2_0 = muladd(dx0, dx0, muladd(dy0, dy0, dz0 * dz0))
                            ok0 = ((cj != ci0 + k) | (tj4 > ti)) & (r2_0 < Inf32)
                            ex0 = hasx ? (((ebits >> (ti * Int32(8) + tj4)) & UInt64(1)) != UInt64(0)) : false
                            vote_any_sync(0xffffffff, ok0 & ((r2_0 < rp2_s) | ex0)) && (mw0 |= (UInt32(1) << k))
                            r2_1 = muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1))
                            ok1 = ((cj != ci0 + k) | (tj_hi > ti)) & (r2_1 < Inf32)
                            ex1 = hasx ? (((ebits >> (ti * Int32(8) + tj_hi)) & UInt64(1)) != UInt64(0)) : false
                            vote_any_sync(0xffffffff, ok1 & ((r2_1 < rp2_s) | ex1)) && (mw1 |= (UInt32(1) << k))
                        end
                    end
                    mw0 &= m_in0; mw1 &= m_in1
                end
            end
            if lane == Int32(0)
                m8o[Int32(2) * e - Int32(1)] = unsafe_trunc(UInt8, mw0)
                m8o[Int32(2) * e] = unsafe_trunc(UInt8, mw1)
                wlive += ((mw0 | mw1) != UInt32(0)) ? Int32(1) : Int32(0)
            end
            e += Int32(8)
        end
        lane == Int32(0) && (swcnt[wid + Int32(1)] = wlive)
    end
    sync_threads()
    if tid == Int32(0)
        @inbounds begin
            tot = swcnt[1] + swcnt[2] + swcnt[3] + swcnt[4] + swcnt[5] + swcnt[6] + swcnt[7] + swcnt[8]
            if tot != Int32(0)
                if nsplit_shift == Int32(0)
                    cntc[S + Int32(1)] = tot
                else
                    CUDA.atomic_add!(pointer(cntc, S + Int32(1)), tot)
                end
            end
        end
    end
    return
end
