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
# default power-of-two scale `2^30` (`≈ 1.07e9`) gives `~9.3e-10` force resolution for
# standard nm/Å/reduced systems; per-engine adaptive power-of-two scales handle SI or
# ultra-stiff units automatically while latching `CL_ERR_FIXED64_OVERFLOW` on non-finite
# or overflowing forces instead of silently zeroing them.
const FIXED64_SCALE = Float32(1 << 30)
const FIXED64_INV_SCALE = Float32(2.0^-30)
const FIXED64_CLAMP = Float32(2.0^60)
const FIXED64_CLAMP_I64 = Int64(1) << 60
const FIXED64_OVERFLOW_LIMIT = 9.0f18
const CL_ERR_FIXED64_OVERFLOW = Int32(4)
const CL_ERR_FIXED64_NONFINITE = Int32(5)

const _CPAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

struct Fixed64ForceMatrix{A<:AbstractMatrix{Int64},C<:AbstractVector{Int32}} <: AbstractMatrix{Int64}
    data::A
    counts::C
    scale::Float32
    inv_scale::Float64
end

_CPAdapt.adapt_structure(to, m::Fixed64ForceMatrix) =
    Fixed64ForceMatrix(_CPAdapt.adapt(to, m.data), _CPAdapt.adapt(to, m.counts), m.scale, m.inv_scale)
Base.size(m::Fixed64ForceMatrix) = size(m.data)
Base.size(m::Fixed64ForceMatrix, d::Integer) = size(m.data, d)
Base.IndexStyle(::Type{<:Fixed64ForceMatrix}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(m::Fixed64ForceMatrix, i::Int) = m.data[i]
Base.@propagate_inbounds Base.getindex(m::Fixed64ForceMatrix, i::Int, j::Int) = m.data[i, j]
Base.@propagate_inbounds Base.setindex!(m::Fixed64ForceMatrix, v, i::Int) = (m.data[i] = v)
Base.@propagate_inbounds Base.setindex!(m::Fixed64ForceMatrix, v, i::Int, j::Int) = (m.data[i, j] = v)
Base.Array(m::Fixed64ForceMatrix) = Array(m.data)
@inline Base.pointer(m::Fixed64ForceMatrix) = pointer(m.data)
@inline Base.pointer(m::Fixed64ForceMatrix, i::Integer) = pointer(m.data, i)

@inline function _f32_to_i64_rni(s::Float32)
    return Base.llvmcall(("""
    define i64 @entry(float %s) #0 {
        %r = call i64 asm "cvt.rni.s64.f32 \$0, \$1;", "=l,f"(float %s)
        ret i64 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int64, Tuple{Float32}, s)
end

# Branchless NVPTX fixed-point conversion kept for CellMatrix callers (raw CuMatrix{Int64}).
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

@inline function _to_fixed64_checked(f::Float32, scale::Float32, counts)
    if !isfinite(f)
        @inbounds counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        return Int64(0)
    end
    s = f * scale
    if !(abs(s) <= FIXED64_OVERFLOW_LIMIT)
        @inbounds counts[CL_ERR] == Int32(0) && (counts[CL_ERR] = CL_ERR_FIXED64_OVERFLOW)
        return f >= 0.0f0 ? FIXED64_CLAMP_I64 : -FIXED64_CLAMP_I64
    end
    sc = clamp(s, -FIXED64_CLAMP, FIXED64_CLAMP)
    return _f32_to_i64_rni(sc)
end

@inline _acc_force(::AbstractMatrix{T}, v::T) where {T<:AbstractFloat} = v
@inline _acc_force(::AbstractMatrix{Int64}, v::Float32) = _to_fixed64(v)
@inline _acc_force(fc::Fixed64ForceMatrix, v::Float32) = _to_fixed64_checked(v, fc.scale, fc.counts)

@inline _read_force(fc::AbstractMatrix{T}, s, d::Integer, ::Type{T}) where {T<:AbstractFloat} = @inbounds fc[s, d]
@inline _read_force(fc::AbstractMatrix{Int64}, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc[s, d])) * FIXED64_INV_SCALE
@inline _read_force(fc::Fixed64ForceMatrix, s, d::Integer, ::Type{Float32}) =
    Float32((@inbounds Float64(fc.data[s, d])) * fc.inv_scale)

@inline _fixed64_error(::AbstractMatrix) = false
@inline _fixed64_error(fc::Fixed64ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED64_NONFINITE)
@inline function _list_invalid(counts)
    err = @inbounds counts[CL_ERR]
    return err != Int32(0) && err != CL_ERR_FIXED64_OVERFLOW
end

@inline function _warp_sum_f64(v::Float64)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
    return v
end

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
                               box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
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
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    # `nsplit` blocks share one super-cluster, each taking a contiguous part
    # of its entries (small systems: enough blocks to fill the device)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    # launched at the super-cluster bound; blocks beyond the device count and
    # every block after an outer-list overflow do nothing (uniform per block)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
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
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED || LJK == LJ_UNIFORM) ? ts[js] : Int32(0)
            hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? s6[js] : zero(T)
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
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if I32
                        # Padding and non-finite slots carry NaN in qs; reuse `qq` when COUL=true.
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j)) & ((r2 > zero(T)) | excluded)
                    else
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    end
                    if PRUNE
                        # keep the tile if any pair is inside the prune radius or excluded
                        keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                    rinv = r2 > zero(T) ? ((FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                    if LJK == LJ_UNIFORM
                        if (stb[ii] != Int32(0)) & (tyj != Int32(0))
                            c6 = PREFOLD_LJ6 ? T(6) * lj_u[1] : lj_u[1]
                            c12 = PREFOLD_LJ12 ? T(12) * lj_u[2] : lj_u[2]
                            lrc2 = lj_u[3]; esh = lj_u[4]; c6m = lj_u[1]
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                    elseif LJK == LJ_TABLE_SHARED
                        ti_off = stb[ii]
                        if (ti_off >= Int32(0)) & (tyj != Int32(0))
                            c6, c12, lrc2, esh = sljp[ti_off + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                    elseif LJK == LJ_TABLE_GLOBAL
                        ti_off = stb[ii]
                        if (ti_off >= Int32(0)) & (tyj != Int32(0))
                            c6, c12, lrc2, esh = ljp[ti_off + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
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

# Slot buffers → storage order (overwriting the force slot), self energy, and
# zeroing of the slot buffers for the next evaluation.
# ADD: the slots already hold the mesh force and energy (a gather in set mode ran first).
function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ::Val{E}, ::Val{CHARGED}, ::Val{ADD}=Val(false),
                          s6s=nothing, halfdself=zero(T), ::Val{DISP}=Val(false)) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Z = eltype(fc)
    @inbounds begin
        i = perm[s]
        if i != Int32(0)
            if _fixed64_error(fc)
                fxs = T(NaN); fys = T(NaN); fzs = T(NaN)
            else
                fxs = _read_force(fc, s, 1, T)
                fys = _read_force(fc, s, 2, T)
                fzs = _read_force(fc, s, 3, T)
            end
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
        fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z)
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
        if !(r2 > zero(T))
            k += stride
            continue
        end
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

# coef · C qᵢqⱼ / r for scaled pairs inside the list and exception pairs outside it.
function _scaled_pairs_kernel!(fx, fy, fz, Epot, V, pi, pj, pc, rx, ry, rz, q, C::T,
                               box::Union{NTuple{3,T},AbstractVector{T}}, counts, ::Val{E}, vtr=nothing) where {T,E}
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
        if !(r2 > zero(T))
            k += stride
            continue
        end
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
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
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
                                    box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                    disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                    vc::Val{COUL}, ve::Val{E}, ::Val{SHIFT}, vtr,
                                    ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                    vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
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
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED || LJK == LJ_UNIFORM) ? ts[js] : Int32(0)
            hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? s6[js] : zero(T)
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
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if I32
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j)) & ((r2 > zero(T)) | excluded)
                    else
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    end
                    if vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        rinv = r2 > zero(T) ? ((FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                        if LJK == LJ_UNIFORM
                            if (stb[ii] != Int32(0)) & (tyj != Int32(0))
                                c6 = PREFOLD_LJ6 ? T(6) * lj_u[1] : lj_u[1]
                                c12 = PREFOLD_LJ12 ? T(12) * lj_u[2] : lj_u[2]
                                lrc2 = lj_u[3]; esh = lj_u[4]; c6m = lj_u[1]
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
                        elseif LJK == LJ_TABLE_SHARED
                            ti_off = stb[ii]
                            if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                c6, c12, lrc2, esh = sljp[ti_off + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
                        elseif LJK == LJ_TABLE_GLOBAL
                            ti_off = stb[ii]
                            if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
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
        if VT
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

function _cluster_pair_kernel_half4!(fc, Ec, Vc, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                     qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                     box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                     disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                     vc::Val{COUL}, ve::Val{E}, ::Val{SHIFT}, vtr,
                                     ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                     vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,E,SHIFT,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E && !DISP && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    PREFOLD_LJ12 = FAST && !E && (SWM != 2) && (LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED || LJK == LJ_UNIFORM)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    half = tid >> Int32(6)
    ltid = tid & Int32(63)
    ti = ltid & Int32(7); tj = ltid >> Int32(3); w = ltid >> Int32(5); lane = tid & Int32(31)
    cbase = half * Int32(4)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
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
            elseif DISP && LJK != LJ_UNIFORM
                sab[a_loc] = (s6[a], zero(T))
            end
            if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                ty_a = ts[a]
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
            elseif LJK == LJ_UNIFORM
                stb[a_loc] = ts[a] != Int32(0) ? Int32(1) : Int32(0)
            end
            if LJK == LJ_LB_SHARED
                ty_a = ts[a]
                if ty_a != Int32(0)
                    lia = ljp[ty_a]
                    sli[a_loc] = (T(0.5) * lia[1], lia[2])
                else
                    sli[a_loc] = (zero(T), zero(T))
                end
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
                    excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if I32
                        ok = ((cj != S * Int32(8) + c0) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j)) & ((r2 > zero(T)) | excluded)
                    else
                        ok = ((cj != S * Int32(8) + c0) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    end
                    if vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        rinv = r2 > zero(T) ? ((FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                        if LJK == LJ_UNIFORM
                            if (stb[ii] != Int32(0)) & (tyj != Int32(0))
                                c6 = PREFOLD_LJ6 ? T(6) * lj_u[1] : lj_u[1]
                                c12 = PREFOLD_LJ12 ? T(12) * lj_u[2] : lj_u[2]
                                lrc2 = lj_u[3]; esh = lj_u[4]; c6m = lj_u[1]
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
                        elseif LJK == LJ_TABLE_SHARED
                            ti_off = stb[ii]
                            if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                c6, c12, lrc2, esh = sljp[ti_off + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
                        elseif LJK == LJ_TABLE_GLOBAL
                            ti_off = stb[ii]
                            if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                c6m = DISP ? sab[ii][1] * a6j : c6
                            else
                                c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                            end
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
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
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
#   v0.10 Direct-Space Pair Kernel (`T128_reg` 4-Warp + Exact `fast_mask`/`slow_mask` + `LJ_UNIFORM`)
# =========================
# Uses packed `posq::CuVector{NTuple{4,Float32}}` (centered `[-L/2, L/2)` coordinates with
# NaN padding) and the 5-bit periodic image shift `sh ∈ 0..26` encoded in `cjw` (with sentinel
# `sh == 27` for periodic wrap on sparse/vapor clusters). `ssh[28]` holds `(0,0,0,0)` for
# branchless shift lookup and `ssh[29]` holds `(Lx, Ly, Lz, 0)` so zero box registers stay live.
# 128-thread (`4`-warp) CTAs stride `e += 2` across two `J_4` warp pairs sharing `S`,
# separate exact per-tile `fast_mask` vs `slow_mask` inline (cutting slow tiles 4.5-5.1x),
# skip LJ/Disp for warp-uniform zero-LJ `J_4` halves enabled by intra-`C_8` segregation,
# snap 1-ULP diagonal `dc6` rounding noise in LJPME, and combine `i`-forces via `s_fx/y/z[64,4]`
# with one `sync_threads()` and `!= 0.0f0` coalesced SoA `fc` atomics (`r=72, local_bytes == 0`).

# 16-byte / 8-byte aligned NVPTX vector load/store primitives for direct-space kernels
# (eliminates 4×32-bit LDG splits on `NTuple{4,Float32}` `posq` and accelerates `SLJP2` copy).
@inline function _dp_ldg_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <4 x float>, ptr addrspace(1) %p, align 16, !invariant.load !0
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, p)
end

@inline function _dp_ldg_v2f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [2 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <2 x float>, ptr addrspace(1) %p, align 8, !invariant.load !0
        %x = extractelement <2 x float> %v, i32 0
        %y = extractelement <2 x float> %v, i32 1
        %r0 = insertvalue [2 x float] undef, float %x, 0
        %r1 = insertvalue [2 x float] %r0, float %y, 1
        ret [2 x float] %r1
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{2,Float32}, Tuple{Core.LLVMPtr{NTuple{2,Float32},1}}, p)
end

@inline function _dp_lds_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(3) %p) #0 {
        %v = load <4 x float>, ptr addrspace(3) %p, align 16
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{UInt128,3}}, p)
end

@inline function _dp_sts_v4f32!(a, idx::Int32, v::NTuple{4,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(3) %p, [4 x float] %s) #0 {
        %x = extractvalue [4 x float] %s, 0
        %y = extractvalue [4 x float] %s, 1
        %z = extractvalue [4 x float] %s, 2
        %w = extractvalue [4 x float] %s, 3
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(3) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt128,3},NTuple{4,Float32}}, p, v)
    return nothing
end

@inline function _dp_lds_v2f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [2 x float] @entry(ptr addrspace(3) %p) #0 {
        %v = load <2 x float>, ptr addrspace(3) %p, align 8
        %x = extractelement <2 x float> %v, i32 0
        %y = extractelement <2 x float> %v, i32 1
        %r0 = insertvalue [2 x float] undef, float %x, 0
        %r1 = insertvalue [2 x float] %r0, float %y, 1
        ret [2 x float] %r1
    }
    attributes #0 = { alwaysinline nounwind readonly }
    """, "entry"), NTuple{2,Float32}, Tuple{Core.LLVMPtr{UInt64,3}}, p)
end

@inline function _dp_sts_v2f32!(a, idx::Int32, v::NTuple{2,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(3) %p, [2 x float] %s) #0 {
        %x = extractvalue [2 x float] %s, 0
        %y = extractvalue [2 x float] %s, 1
        %v0 = insertelement <2 x float> undef, float %x, i32 0
        %v1 = insertelement <2 x float> %v0, float %y, i32 1
        store <2 x float> %v1, ptr addrspace(3) %p, align 8
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt64,3},NTuple{2,Float32}}, p, v)
    return nothing
end

@inline _dp_read_sljp2(sljp2::CuDeviceVector{NTuple{2,Float32}}, idx::Int32) = @inbounds sljp2[idx]
@inline _dp_read_sljp2(sljp2::CuDeviceVector{UInt64}, idx::Int32) = _dp_lds_v2f32(sljp2, idx)

# Active-LJ-compacted slot packing kernels: map raw atom types `1..ntypes` through `typ_map`
# (`0` for zero-LJ/padding, `1..n_act` for deduplicated active LJ types) into `ts`, while keeping
# raw `ty` for `s6t`/`s12t` lookups.
function _pack_static_compact_kernel!(qs, ts, s6s, s12s, perm, q, typ, s6t, s12t, typ_map,
                                      ::Val{CHARGED}, ::Val{SEP}, ::Val{MIX}, ::Val{DISPTAB},
                                      ::Val{MASK_ZLJ}) where {CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map)
    T = eltype(qs)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            qs[s] = zero(T)
            ts[s] = MASK_ZLJ ? Int32(0) : Int32(1)
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            ty = typ[i]
            qs[s] = CHARGED ? q[i] : zero(T)
            ts[s] = MASK_ZLJ ? typ_map[ty] : ty
            if SEP
                s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
            elseif DISPTAB
                s6s[s] = s6t[ty]
            elseif MIX
                s6s[s] = s6t[i]
            end
        end
    end
    return
end

function _pack_lj_compact_kernel!(xs, ys, zs, posq, bcx_f, bcy_f, bcz_f, qs, ts, s6s, s12s, perm, rx, ry, rz,
                                  q, typ, s6t, s12t, typ_map, box::Union{NTuple{3,T},AbstractVector{T}},
                                  ::Val{CHARGED}, ::Val{SEP}, ::Val{BUILD}, ::Val{MIX}, ::Val{DISPTAB},
                                  ::Val{F32S}, ::Val{MASK_ZLJ}) where {T,CHARGED,SEP,BUILD,MIX,DISPTAB,F32S,MASK_ZLJ}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    iLx = F32S && !BUILD ? inv(Lx) : zero(T)
    iLy = F32S && !BUILD ? inv(Ly) : zero(T)
    iLz = F32S && !BUILD ? inv(Lz) : zero(T)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            if F32S && !BUILD
                posq[s] = (T(NaN), T(NaN), T(NaN), zero(T))
            end
            qs[s] = zero(T)
            ts[s] = MASK_ZLJ ? Int32(0) : Int32(1)
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            x = rx[i]; y = ry[i]; z = rz[i]
            if BUILD
                xs[s] = _build_wrap(x, Lx)
                ys[s] = _build_wrap(y, Ly)
                zs[s] = _build_wrap(z, Lz)
            else
                xs[s] = force_coordinate(x, Lx)
                ys[s] = force_coordinate(y, Ly)
                zs[s] = force_coordinate(z, Lz)
            end
            qi = CHARGED ? q[i] : zero(T)
            if F32S && !BUILD
                c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
                kx = round((x - bcx_f[c] * Lx) * iLx)
                ky = round((y - bcy_f[c] * Ly) * iLy)
                kz = round((z - bcz_f[c] * Lz) * iLz)
                posq[s] = (muladd(-kx, Lx, x), muladd(-ky, Ly, y), muladd(-kz, Lz, z), qi)
            end
            ty = typ[i]
            qs[s] = qi
            ts[s] = MASK_ZLJ ? typ_map[ty] : ty
            if SEP
                s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
            elseif DISPTAB
                s6s[s] = s6t[ty]
            elseif MIX
                s6s[s] = s6t[i]
            end
        end
    end
    return
end

@inline function _compute_slow_mask_f32(imask::UInt32, ent::UInt32, cj::Int32, sh_id::Int32,
                                        S::Int32, wj::Int32, lane::Int32, e::Int32,
                                        xid, masks)
    hasx = (ent & UInt32(1)) != UInt32(0)
    offdiag = (cj >> Int32(3)) != S
    if !hasx && offdiag && (sh_id < Int32(27))
        return UInt32(0)
    end
    sh_id == Int32(27) && return imask
    sm = offdiag ? UInt32(0) : (UInt32(1) << (cj & Int32(7)))
    if hasx
        @inbounds xb = (xid[e] - Int32(1)) * Int32(8)
        wmask64 = (wj == Int32(0)) ? UInt64(0x0f0f0f0f0f0f0f0f) : UInt64(0xf0f0f0f0f0f0f0f0)
        has_ex = (lane < Int32(8)) ? ((@inbounds masks[xb + lane + Int32(1)] & wmask64) != UInt64(0)) : false
        sm |= vote_ballot_sync(0xffffffff, has_ex) & UInt32(0xff)
    end
    return imask & sm
end

# Coulomb-first lean slow-path evaluator (1-register Horner, supports all 7 `LJK` modes,
# exclusions, `DISP`, `VDWMOD ∈ {0,1,2}`, `SAME_RC`, `FAST`, and `E_SC` scalar energy).
@inline function _f32_eval_slow(r2::Float32, rinv::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                ii::Int32, ti_off::Int32, tyj::Int32,
                                c6_u::Float32, c12_u::Float32, lj_u::NTuple{4,Float32},
                                a6j::Float32, a12j::Float32, hsj::Float32, e4j::Float32,
                                mix4e::Float32, mixf2::Float32, mixsh::Float32,
                                lrc2u::Float32, irc6::Float32,
                                sljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                coul::CP, disp::DPL, ljsw::LJSW,
                                vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vd::Val{DISP},
                                vsh::Val{SHIFT}, vsljp2::Val{SLJP2}, vpc::Val{PREFOLD_C},
                                vp6::Val{PREFOLD_LJ6}, vp12::Val{PREFOLD_LJ12},
                                vsame::Val{SAME_RC}, vfast::Val{FAST},
                                vesc::Val{E_SC}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,DISP,SHIFT,SLJP2,PREFOLD_C,PREFOLD_LJ6,PREFOLD_LJ12,SAME_RC,FAST,E_SC}
    pos = r2 > 0.0f0
    ir2 = rinv * rinv
    f = 0.0f0
    en = 0.0f0
    inr_c = COUL ? (r2 < coul.rc2) : false
    inr_c_pos = pos & inr_c
    x_c = 0.0f0
    if COUL
        x_c = muladd(r2, coul.sx, -1.0f0)
        pf = poly_eval(coul, coul.pf, x_c, Val(false))
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                    ifelse(inr_c_pos, r3 - pf, 0.0f0))
        cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
        f = cq * fx
        if E_SC
            pe = poly_eval(coul, coul.pe, x_c, Val(false))
            ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                        ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
            en = cq * ex
        end
    end
    if LJK != LJ_NONE
        if (LJK == LJ_MIXED) || ((ti_off >= Int32(0)) & (tyj != Int32(0)))
            exl = LJEXCL & excluded
            if DISP
                @inbounds begin
                    if LJK == LJ_UNIFORM
                        c6 = lj_u[1]; c12 = c12_u; lrc2 = lj_u[3]; esh = lj_u[4]; c6m = lj_u[1]
                    elseif LJK == LJ_TABLE_SHARED
                        idx = ti_off + tyj
                        if SLJP2
                            c6, c12 = _dp_read_sljp2(sljp2, idx); lrc2 = lrc2u; esh = 0.0f0
                        else
                            c6, c12, lrc2, esh = sljp4[idx]
                        end
                        c6m = ss6[ii] * ss6t[tyj]
                    elseif LJK == LJ_TABLE_GLOBAL
                        c6, c12, lrc2, esh = ljp[ti_off + tyj]
                        c6m = ss6[ii] * a6j
                    elseif LJK == LJ_LB_SHARED
                        hsi, e4i = sli[ii]
                        sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                        c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
                        c6m = ss6[ii] * a6j; lrc2 = lrc2u
                        esh = E_SC ? (c12 * irc6 * irc6) : 0.0f0
                    else
                        a6i, a12i = sab[ii]
                        c6 = a6i * a6j; c12 = a12i * a12j
                        c6m = c6; lrc2 = lrc2u
                        esh = E_SC ? (c12 * irc6 * irc6) : 0.0f0
                    end
                end
                inr6 = (SAME_RC && COUL) ? inr_c : (r2 < disp.rc2)
                inr6_pos = pos & inr6
                use = pos & ((SAME_RC && COUL) ? inr_c : (r2 < lrc2)) & !exl
                if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                    ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                    x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -1.0f0)
                    pf6 = poly_eval(disp, disp.pf, x6, Val(false))
                    f12 = PREFOLD_LJ12 ? (c12 * ir6 * ir8) : (12.0f0 * c12 * ir6 * ir8)
                    f += ifelse(use, f12, 0.0f0)
                    f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                                ifelse(inr6_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                    if E_SC
                        pe6 = poly_eval(disp, disp.pe, x6, Val(false))
                        en += ifelse(use, c12 * ir6 * ir6 - esh, 0.0f0)
                        en += ifelse(exl, ifelse(inr6, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                                     ifelse(inr6_pos, -c6m * (ir6 - pe6), 0.0f0))
                    end
                    if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM && (use & inr6_pos)
                        dc6 = c6 - c6m
                        if abs(dc6) > 5.0f-7 * c6m
                            t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                            t2 = t * t; om = 1.0f0 - t
                            sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                            dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                            f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                            E_SC && (en += sw * (-dc6 * ir6))
                        end
                    end
                end
            elseif !exl && pos
                if !(SAME_RC && COUL) || inr_c
                    @inbounds begin
                        if LJK == LJ_UNIFORM
                            c6 = c6_u; c12 = c12_u; lrc2 = lj_u[3]; esh = lj_u[4]
                        elseif LJK == LJ_TABLE_SHARED
                            idx = ti_off + tyj
                            if SLJP2
                                c6, c12 = _dp_read_sljp2(sljp2, idx); lrc2 = lrc2u; esh = 0.0f0
                            else
                                c6, c12, lrc2, esh = sljp4[idx]
                            end
                        elseif LJK == LJ_TABLE_GLOBAL
                            c6, c12, lrc2, esh = ljp[ti_off + tyj]
                        elseif LJK == LJ_LB_SHARED
                            hsi, e4i = sli[ii]
                            sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = (e4i * e4j) * s6v; c12 = c6 * s6v; lrc2 = lrc2u
                            esh = E_SC ? (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0) : 0.0f0
                        elseif LJK == LJ_SEPARABLE
                            a6i, a12i = sab[ii]
                            c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u
                            esh = E_SC ? (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0) : 0.0f0
                        else
                            sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh
                        end
                    end
                    if (SAME_RC && COUL) || (r2 < lrc2)
                        SWM = _lj_switch_mode(ljsw)
                        if SWM == 0
                            ir6 = ir2 * ir2 * ir2
                            f = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                                muladd(muladd(c12, ir6, -c6), ir6 * ir2, f) :
                                muladd(muladd(12.0f0 * c12, ir6, -6.0f0 * c6), ir6 * ir2, f)
                            E_SC && (en += muladd(c12, ir6, -c6) * ir6 - esh)
                        else
                            flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2, esh,
                                                           vlj, vc, disp, Val(false), c6, ljsw,
                                                           vp6, vp12, vsame, vfast, vesc)
                            f += flj
                            E_SC && (en += elj)
                        end
                    end
                end
            end
        end
    end
    return f, en
end

function _cluster_pair_kernel_f32shift!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                        box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                        ljp, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32,
                                        coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32,
                                        vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT},
                                        vtr, ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                        vfast::Val{FAST}, ::Val{EM}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,FAST,EM}
    E_SC = (EM === :scalar)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E_SC && !DISP && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && !E_SC && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    SLJP2 = FAST && !E_SC && SAME_RC && COUL && (SWM != 2) && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_TAB = DISP && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_GLB = DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED)
    NEED_SAB = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED)
    NEED_TYJ = (LJK != LJ_NONE && LJK != LJ_MIXED)
    NEED_STB = NEED_TYJ

    S = blockIdx().x - Int32(1)
    part = blockIdx().y - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        ne = sci[S + Int32(2)] - e0
    end
    ea = e0 + ((ne * part) >> nsplit_shift)
    eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
    ea >= eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = wid >> Int32(1); wj = wid & Int32(1)
    tj = (wj << Int32(2)) + tj_loc

    sxq   = CuStaticSharedArray(NTuple{4,Float32}, SUPER)
    sab   = CuStaticSharedArray(NTuple{2,Float32}, NEED_SAB ? SUPER : 1)
    ss6   = CuStaticSharedArray(Float32, (NEED_SS6_TAB || NEED_SS6_GLB) ? SUPER : 1)
    ss6t  = CuStaticSharedArray(Float32, NEED_SS6_TAB ? 16 : 1)
    stb   = CuStaticSharedArray(Int32, NEED_STB ? SUPER : 1)
    sljp2 = CuStaticSharedArray(NTuple{2,Float32}, SLJP2 ? MAX_SHARED_TABLE : 1)
    sljp4 = CuStaticSharedArray(NTuple{4,Float32}, (LJK == LJ_TABLE_SHARED && !SLJP2) ? MAX_SHARED_TABLE : 1)
    slb   = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli   = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? SUPER : 1)
    ssh   = CuStaticSharedArray(NTuple{4,Float32}, 29)
    s_fx  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fy  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fz  = CuStaticSharedArray(Float32, (SUPER, 4))

    posq = CUDA.Const(posq); ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12)
    ljp = CUDA.Const(ljp); s6t = CUDA.Const(s6t); cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8)
    masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    @inbounds begin
        if tid < Int32(29)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            ssh[tid + Int32(1)] = tid < Int32(27) ? _shift_vec(tid, Lx, Ly, Lz) :
                                  (tid == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
        end
        if tid < Int32(SUPER)
            a = S * Int32(SUPER) + tid + Int32(1)
            pq = posq[a]
            sxq[tid + Int32(1)] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
            if NEED_STB
                ty_a = ts[a]
                if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                    stb[tid + Int32(1)] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                else
                    stb[tid + Int32(1)] = ty_a != Int32(0) ? Int32(0) : Int32(-1)
                end
            end
            if LJK == LJ_SEPARABLE
                sab[tid + Int32(1)] = (PREFOLD_LJ6 ? 6.0f0 * s6[a] : s6[a], PREFOLD_LJ12 ? 12.0f0 * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[tid + Int32(1)] = (s6[a], s12[a])
            end
            (NEED_SS6_TAB || NEED_SS6_GLB) && (ss6[tid + Int32(1)] = s6[a])
            if LJK == LJ_LB_SHARED
                ty_a = ts[a]
                if ty_a != Int32(0)
                    lia = ljp[ty_a]
                    sli[tid + Int32(1)] = (0.5f0 * lia[1], lia[2])
                else
                    sli[tid + Int32(1)] = (0.0f0, 0.0f0)
                end
            end
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            nn = ntypes * ntypes
            while k <= nn
                c6e, c12e, rc2e, eshe = ljp[k]
                if SLJP2
                    sljp2[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e)
                elseif PREFOLD_LJ6 || PREFOLD_LJ12
                    sljp4[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e, rc2e, eshe)
                else
                    sljp4[k] = (c6e, c12e, rc2e, eshe)
                end
                k += Int32(2 * SUPER)
            end
            if NEED_SS6_TAB && tid < ntypes
                ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (0.5f0 * lk[1], lk[2])
                k += Int32(2 * SUPER)
            end
        end
    end
    sync_threads()

    c6_u = PREFOLD_LJ6 ? 6.0f0 * lj_u[1] : lj_u[1]
    c12_u = PREFOLD_LJ12 ? 12.0f0 * lj_u[2] : lj_u[2]
    c6m_u = lj_u[1]
    rp2_fast = (SAME_RC && COUL) ? coul.rc2 : rp2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    e_acc = 0.0
    wt_acc = 0.0

    @inbounds begin
        e = ea + Int32(1) + wp
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                jpq = posq[js]
                sh = ssh[sh_id + Int32(1)]
                tyj = NEED_TYJ ? ts[js] : Int32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)

                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                a6j = (NEED_SAB || NEED_SS6_GLB) ? s6[js] : 0.0f0
                a12j = (LJK == LJ_SEPARABLE) ? s12[js] : 0.0f0
                hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (0.0f0, 0.0f0)
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0
                e_tile = 0.0f0
                wt_tile = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> (c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = sxq[ii]
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rp2_fast)
                                rinv = FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                                ir2 = rinv * rinv
                                f = 0.0f0; en = 0.0f0; x_c = 0.0f0
                                if COUL && (SAME_RC || r2 < coul.rc2)
                                    x_c = muladd(r2, coul.sx, -1.0f0)
                                    pf = poly_eval(coul, coul.pf, x_c, Val(FAST))
                                    cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
                                    f = cq * muladd(rinv, ir2, -pf)
                                    if E_SC
                                        pe = poly_eval(coul, coul.pe, x_c, Val(FAST))
                                        en = cq * (rinv + pe - coul.eshift)
                                    end
                                end
                                if LJK != LJ_NONE
                                    ti_off = NEED_STB ? stb[ii] : Int32(0)
                                    if (LJK == LJ_MIXED) || ((ti_off >= Int32(0)) & (tyj != Int32(0)))
                                        if !E_SC && LJK == LJ_UNIFORM && SWM == 0 && ((SAME_RC && COUL) || !COUL)
                                            if (SAME_RC && COUL) || (r2 < lj_u[3])
                                                ir6 = ir2 * ir2 * ir2
                                                if DISP
                                                    ir8 = ir6 * ir2
                                                    x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -1.0f0)
                                                    pf6 = poly_eval(disp, disp.pf, x6, Val(FAST))
                                                    f = muladd(c12_u * ir6, ir8, muladd(-c6m_u, muladd(6.0f0, ir8, -pf6), f))
                                                else
                                                    f = muladd(muladd(c12_u, ir6, -c6_u), ir6 * ir2, f)
                                                end
                                            end
                                        elseif !E_SC && SLJP2 && SWM == 0
                                            c6, c12 = sljp2[ti_off + tyj]
                                            ir6 = ir2 * ir2 * ir2
                                            if DISP
                                                c6m = ss6[ii] * ss6t[tyj]
                                                ir8 = ir6 * ir2
                                                pf6 = poly_eval(disp, disp.pf, x_c, Val(FAST))
                                                f = muladd(c12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                dc6 = c6 - c6m
                                                if abs(dc6) > 5.0f-7 * c6m
                                                    t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                                                    t2 = t * t; om = 1.0f0 - t
                                                    sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                                                    dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                                                    f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                                                end
                                            else
                                                f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
                                            end
                                        else
                                            c6 = 0.0f0; c12 = 0.0f0; lrc2 = lrc2u; esh = 0.0f0; c6m = 0.0f0
                                            if LJK == LJ_UNIFORM
                                                c6 = c6_u; c12 = c12_u; lrc2 = lj_u[3]; esh = lj_u[4]; c6m = c6m_u
                                            elseif LJK == LJ_TABLE_SHARED
                                                if SLJP2
                                                    c6, c12 = sljp2[ti_off + tyj]
                                                else
                                                    c6, c12, lrc2, esh = sljp4[ti_off + tyj]
                                                end
                                                c6m = DISP ? (ss6[ii] * ss6t[tyj]) : c6
                                            elseif LJK == LJ_TABLE_GLOBAL
                                                c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                                c6m = DISP ? (ss6[ii] * a6j) : c6
                                            elseif LJK == LJ_LB_SHARED
                                                hsi, e4i = sli[ii]
                                                sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                                                c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
                                                c6m = DISP ? (ss6[ii] * a6j) : c6
                                                esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                            elseif LJK == LJ_SEPARABLE
                                                a6i, a12i = sab[ii]
                                                c6 = a6i * a6j; c12 = a12i * a12j; c6m = c6
                                                esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                            else
                                                sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                                                c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                                            end
                                            flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2, esh,
                                                                           vlj, vc, disp, vd, c6m, ljsw,
                                                                           Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                           vsame, vfast, Val(E_SC))
                                            f += flj
                                            E_SC && (en += elj)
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

                if sm != UInt32(0)
                    # Reload `ent` from L1 so zero extra registers stay live across `fmask`.
                    ent2 = cjl[e]
                    cj2 = Int32(ent2 >> Int32(6))
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    hasx2 = (ent2 & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    while sm != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm))
                        sm &= sm - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh2 == Int32(27)
                            bx, by, bz, _ = ssh[29]
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj2 != S8 + c0) | (tj > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            rinv = r2 > 0.0f0 ? (FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : 0.0f0
                            ti_off = NEED_STB ? stb[ii] : Int32(-1)
                            f, en = _f32_eval_slow(r2, rinv, qi, qj, excluded, ii, ti_off, tyj,
                                                   c6_u, c12_u, lj_u, a6j, a12j, hsj, e4j,
                                                   mix4e, mixf2, mixsh, lrc2u, irc6,
                                                   sljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                                   coul, disp, ljsw, vlj, vljx, vc, vd, vsh,
                                                   Val(SLJP2), Val(PREFOLD_C), Val(PREFOLD_LJ6),
                                                   Val(PREFOLD_LJ12), vsame, vfast, Val(E_SC))
                            E_SC && (e_tile += en)
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                E_SC && (e_acc += Float64(e_tile))
                VT && (wt_acc += Float64(wt_tile))
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += Int32(2)
        end

        if E_SC
            e64 = _warp_sum_f64(e_acc)
            lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        end
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane + Int32(1)
                s_fx[ii, wid + Int32(1)] = fxi_c
                s_fy[ii, wid + Int32(1)] = fyi_c
                s_fz[ii, wid + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        if tid < Int32(SUPER)
            ai = S * Int32(SUPER) + tid + Int32(1)
            fx_t = (s_fx[tid + Int32(1), 1] + s_fx[tid + Int32(1), 2]) + (s_fx[tid + Int32(1), 3] + s_fx[tid + Int32(1), 4])
            fy_t = (s_fy[tid + Int32(1), 1] + s_fy[tid + Int32(1), 2]) + (s_fy[tid + Int32(1), 3] + s_fy[tid + Int32(1), 4])
            fz_t = (s_fz[tid + Int32(1), 1] + s_fz[tid + Int32(1), 2]) + (s_fz[tid + Int32(1), 3] + s_fz[tid + Int32(1), 4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

# Wave 3 tiered direct-space pair kernel (`T128_v3`):
# - LPT grid ordering `blocks=(ks, NS)` (`S = blockIdx().y - 1`, `part = blockIdx().x - 1`) so
#   heavy low-`S` half-list blocks launch first and light tail blocks fill the final wave
# - 16-byte aligned `LDG.128` (`_dp_ldg_v4f32`) for `posq` + `LDS.128`/`STS.128` for `sxq`/`ssh`
# - 8-byte aligned `LDG.64` -> `STS.64` pre-folded `ljp2` copy into tiered static `sljp2[SLJP_CAP]`
#   (`SLJP_CAP ∈ {256, 400, 576, 1024}` covering up to 32 deduplicated active LJ types, `0 B` spill)
# - Register-packed `i_lj_bits::UInt32` on `LJ_UNIFORM` (eliminates `stb` SMEM loads)
# - Alternating `wj = wj ⊻ 1` every `e += 2` step (balances LJ vs zero-LJ work across all 4 warps)
function _cluster_pair_kernel_f32shift_v3!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                           box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                           ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32,
                                           coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32,
                                           vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT},
                                           vtr, ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                           vfast::Val{FAST}, ::Val{EM}, ::Val{SLJP_CAP}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,FAST,EM,SLJP_CAP}
    E_SC = (EM === :scalar)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = FAST && COUL
    PREFOLD_LJ6 = FAST && !E_SC && !DISP && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = FAST && !E_SC && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    SLJP2 = FAST && !E_SC && SAME_RC && COUL && (SWM != 2) && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_TAB = DISP && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_GLB = DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED)
    NEED_SAB = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED)
    NEED_TYJ = (LJK != LJ_NONE && LJK != LJ_MIXED)
    NEED_STB = NEED_TYJ && (LJK != LJ_UNIFORM)

    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        ne = sci[S + Int32(2)] - e0
    end
    ea = e0 + ((ne * part) >> nsplit_shift)
    eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
    ea >= eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = wid >> Int32(1); wj = wid & Int32(1)

    sxq   = CuStaticSharedArray(UInt128, SUPER)
    sab   = CuStaticSharedArray(NTuple{2,Float32}, NEED_SAB ? SUPER : 1)
    ss6   = CuStaticSharedArray(Float32, (NEED_SS6_TAB || NEED_SS6_GLB) ? SUPER : 1)
    ss6t  = CuStaticSharedArray(Float32, NEED_SS6_TAB ? 32 : 1)
    stb   = CuStaticSharedArray(Int32, NEED_STB ? SUPER : 1)
    sljp2 = CuStaticSharedArray(UInt64, SLJP2 ? SLJP_CAP : 1)
    sljp4 = CuStaticSharedArray(NTuple{4,Float32}, (LJK == LJ_TABLE_SHARED && !SLJP2) ? SLJP_CAP : 1)
    slb   = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli   = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? SUPER : 1)
    ssh   = CuStaticSharedArray(UInt128, 29)
    s_fx  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fy  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fz  = CuStaticSharedArray(Float32, (SUPER, 4))

    # Note: `posq` and `ljp2` are loaded via `_dp_ldg_v4f32`/`_dp_ldg_v2f32` (!invariant.load)
    # and therefore must not be wrapped in `CUDA.Const`.
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12)
    ljp = CUDA.Const(ljp); s6t = CUDA.Const(s6t); cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8)
    masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if tid < Int32(SUPER)
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _dp_ldg_v4f32(posq, a)
            _dp_sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4]))
            if NEED_STB
                ty_a = ts[a]
                if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                    stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                else
                    stb[a_loc] = ty_a != Int32(0) ? Int32(0) : Int32(-1)
                end
            end
            if LJK == LJ_SEPARABLE
                sab[a_loc] = (PREFOLD_LJ6 ? 6.0f0 * s6[a] : s6[a], PREFOLD_LJ12 ? 12.0f0 * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[a_loc] = (s6[a], s12[a])
            end
            (NEED_SS6_TAB || NEED_SS6_GLB) && (ss6[a_loc] = s6[a])
            if LJK == LJ_LB_SHARED
                ty_a = ts[a]
                if ty_a != Int32(0)
                    lia = ljp[ty_a]
                    sli[a_loc] = (0.5f0 * lia[1], lia[2])
                else
                    sli[a_loc] = (0.0f0, 0.0f0)
                end
            end
        elseif tid < Int32(SUPER + 29)
            k_sh = tid - Int32(SUPER)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = k_sh < Int32(27) ? _shift_vec(k_sh, Lx, Ly, Lz) :
                 (k_sh == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _dp_sts_v4f32!(ssh, k_sh + Int32(1), sv)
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
            k = tid + Int32(1)
            nn = ntypes * ntypes
            while k <= nn
                if SLJP2
                    _dp_sts_v2f32!(sljp2, k, _dp_ldg_v2f32(ljp2, k))
                elseif PREFOLD_LJ6 || PREFOLD_LJ12
                    c6e, c12e, rc2e, eshe = ljp[k]
                    sljp4[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e, rc2e, eshe)
                else
                    sljp4[k] = ljp[k]
                end
                k += Int32(2 * SUPER)
            end
            if NEED_SS6_TAB && tid < ntypes
                ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (0.5f0 * lk[1], lk[2])
                k += Int32(2 * SUPER)
            end
        end
    end
    sync_threads()

    c6_u = PREFOLD_LJ6 ? 6.0f0 * lj_u[1] : lj_u[1]
    c12_u = PREFOLD_LJ12 ? 12.0f0 * lj_u[2] : lj_u[2]
    c6m_u = lj_u[1]
    rp2_fast = (SAME_RC && COUL) ? coul.rc2 : rp2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    e_acc = 0.0
    wt_acc = 0.0

    @inbounds begin
        e = ea + Int32(1) + wp
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                jpq = _dp_ldg_v4f32(posq, js)
                tyj = NEED_TYJ ? ts[js] : Int32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)

                sh = _dp_lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                a6j = (NEED_SAB || NEED_SS6_GLB) ? s6[js] : 0.0f0
                a12j = (LJK == LJ_SEPARABLE) ? s12[js] : 0.0f0
                hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (0.0f0, 0.0f0)
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0
                e_tile = 0.0f0
                wt_tile = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _dp_lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rp2_fast)
                                rinv = FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)
                                ir2 = rinv * rinv
                                f = 0.0f0; en = 0.0f0; x_c = 0.0f0
                                if COUL && (SAME_RC || r2 < coul.rc2)
                                    x_c = muladd(r2, coul.sx, -1.0f0)
                                    pf = poly_eval(coul, coul.pf, x_c, Val(FAST))
                                    cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
                                    f = cq * muladd(rinv, ir2, -pf)
                                    if E_SC
                                        pe = poly_eval(coul, coul.pe, x_c, Val(FAST))
                                        en = cq * (rinv + pe - coul.eshift)
                                    end
                                end
                                if LJK != LJ_NONE
                                    if LJK == LJ_UNIFORM
                                        if (((i_lj_bits >> Int32(c - 1)) & UInt32(1)) != UInt32(0)) & (tyj != Int32(0))
                                            if !E_SC && SWM == 0 && ((SAME_RC && COUL) || !COUL)
                                                if (SAME_RC && COUL) || (r2 < lj_u[3])
                                                    ir6 = ir2 * ir2 * ir2
                                                    if DISP
                                                        ir8 = ir6 * ir2
                                                        x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -1.0f0)
                                                        pf6 = poly_eval(disp, disp.pf, x6, Val(FAST))
                                                        f = muladd(c12_u * ir6, ir8, muladd(-c6m_u, muladd(6.0f0, ir8, -pf6), f))
                                                    else
                                                        f = muladd(muladd(c12_u, ir6, -c6_u), ir6 * ir2, f)
                                                    end
                                                end
                                            else
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6_u, c12_u, lj_u[3], lj_u[4],
                                                                               vlj, vc, disp, vd, c6m_u, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, vfast, Val(E_SC))
                                                f += flj
                                                E_SC && (en += elj)
                                            end
                                        end
                                    else
                                        ti_off = NEED_STB ? stb[ii] : Int32(0)
                                        if (LJK == LJ_MIXED) || ((ti_off >= Int32(0)) & (tyj != Int32(0)))
                                            if !E_SC && SLJP2 && SWM == 0
                                                c6, c12 = _dp_lds_v2f32(sljp2, ti_off + tyj)
                                                ir6 = ir2 * ir2 * ir2
                                                if DISP
                                                    c6m = ss6[ii] * ss6t[tyj]
                                                    ir8 = ir6 * ir2
                                                    pf6 = poly_eval(disp, disp.pf, x_c, Val(FAST))
                                                    f = muladd(c12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                    dc6 = c6 - c6m
                                                    if abs(dc6) > 5.0f-7 * c6m
                                                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                                                        t2 = t * t; om = 1.0f0 - t
                                                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                                                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                                                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                                                    end
                                                else
                                                    f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
                                                end
                                            else
                                                c6 = 0.0f0; c12 = 0.0f0; lrc2 = lrc2u; esh = 0.0f0; c6m = 0.0f0
                                                if LJK == LJ_TABLE_SHARED
                                                    if SLJP2
                                                        c6, c12 = _dp_lds_v2f32(sljp2, ti_off + tyj)
                                                    else
                                                        c6, c12, lrc2, esh = sljp4[ti_off + tyj]
                                                    end
                                                    c6m = DISP ? (ss6[ii] * ss6t[tyj]) : c6
                                                elseif LJK == LJ_TABLE_GLOBAL
                                                    c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                                    c6m = DISP ? (ss6[ii] * a6j) : c6
                                                elseif LJK == LJ_LB_SHARED
                                                    hsi, e4i = sli[ii]
                                                    sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
                                                    c6m = DISP ? (ss6[ii] * a6j) : c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                elseif LJK == LJ_SEPARABLE
                                                    a6i, a12i = sab[ii]
                                                    c6 = a6i * a6j; c12 = a12i * a12j; c6m = c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                else
                                                    sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                                                end
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2, esh,
                                                                               vlj, vc, disp, vd, c6m, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, vfast, Val(E_SC))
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

                if sm != UInt32(0)
                    ent2 = cjl[e]
                    cj2 = Int32(ent2 >> Int32(6))
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    hasx2 = (ent2 & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    while sm != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm))
                        sm &= sm - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _dp_lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh2 == Int32(27)
                            bx, by, bz, _ = _dp_lds_v4f32(ssh, Int32(29))
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj2 != S8 + c0) | (tj > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            rinv = r2 > 0.0f0 ? (FAST ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : 0.0f0
                            ti_off = LJK == LJ_UNIFORM ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (NEED_STB ? stb[ii] : Int32(-1))
                            f, en = _f32_eval_slow(r2, rinv, qi, qj, excluded, ii, ti_off, tyj,
                                                   c6_u, c12_u, lj_u, a6j, a12j, hsj, e4j,
                                                   mix4e, mixf2, mixsh, lrc2u, irc6,
                                                   sljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                                   coul, disp, ljsw, vlj, vljx, vc, vd, vsh,
                                                   Val(SLJP2), Val(PREFOLD_C), Val(PREFOLD_LJ6),
                                                   Val(PREFOLD_LJ12), vsame, vfast, Val(E_SC))
                            E_SC && (e_tile += en)
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                E_SC && (e_acc += Float64(e_tile))
                VT && (wt_acc += Float64(wt_tile))
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += Int32(2)
            wj = wj ⊻ Int32(1)
        end

        if E_SC
            e64 = _warp_sum_f64(e_acc)
            lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        end
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane + Int32(1)
                s_fx[ii, wid + Int32(1)] = fxi_c
                s_fy[ii, wid + Int32(1)] = fyi_c
                s_fz[ii, wid + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        if tid < Int32(SUPER)
            ai = S * Int32(SUPER) + tid + Int32(1)
            fx_t = (s_fx[tid + Int32(1), 1] + s_fx[tid + Int32(1), 2]) + (s_fx[tid + Int32(1), 3] + s_fx[tid + Int32(1), 4])
            fy_t = (s_fy[tid + Int32(1), 1] + s_fy[tid + Int32(1), 2]) + (s_fy[tid + Int32(1), 3] + s_fy[tid + Int32(1), 4])
            fz_t = (s_fz[tid + Int32(1), 1] + s_fz[tid + Int32(1), 2]) + (s_fz[tid + Int32(1), 3] + s_fz[tid + Int32(1), 4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

# Lean fast-path pair evaluators and dedicated 23-arg production force kernel
# (`EM === :none`, `VT=false`, `FAST=true`, `COUL=true`, `SAME_RC=true`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}`): zero dead parameters or fallback branches,
# `r=72`, `local_bytes == 0`.
@inline function _f32_eval_fast_coul(r2::Float32, qi::Float32, qj::Float32, coul::CP) where {CP}
    rinv = _rsqrt_ftz(r2)
    ir2 = rinv * rinv
    x_c = muladd(r2, coul.sx, -1.0f0)
    pf = poly_eval(coul, coul.pf, x_c, Val(true))
    f = (qi * qj) * muladd(rinv, ir2, -pf)
    return f, rinv, ir2, x_c
end

@inline function _f32_eval_fast_lj(r2::Float32, rinv::Float32, ir2::Float32, x_c::Float32,
                                   ti_off::Int32, tyj::Int32, s6i::Float32,
                                   c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                   sljp2, ss6t, disp::DPL,
                                   ::Val{LJK}, ::Val{DISP}) where {DPL,LJK,DISP}
    ir6 = ir2 * ir2 * ir2
    if LJK == LJ_UNIFORM
        if DISP
            ir8 = ir6 * ir2
            pf6 = poly_eval(disp, disp.pf, x_c, Val(true))
            return muladd(c12_u * ir6, ir8, -c6m_u * muladd(6.0f0, ir8, -pf6))
        else
            return muladd(c12_u, ir6, -c6_u) * (ir6 * ir2)
        end
    else
        c6, c12 = _dp_lds_v2f32(sljp2, ti_off + tyj)
        if DISP
            c6m = s6i * (@inbounds ss6t[tyj])
            ir8 = ir6 * ir2
            pf6 = poly_eval(disp, disp.pf, x_c, Val(true))
            flj = muladd(c12 * ir6, ir8, -c6m * muladd(6.0f0, ir8, -pf6))
            dc6 = c6 - c6m
            if abs(dc6) > 5.0f-7 * c6m
                t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                t2 = t * t; om = 1.0f0 - t
                sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                flj += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
            end
            return flj
        else
            return muladd(c12, ir6, -c6) * (ir6 * ir2)
        end
    end
end

@inline function _f32_eval_fast_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                     ti_off::Int32, tyj::Int32, s6i::Float32,
                                     c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                     sljp2, ss6t, coul::CP, disp::DPL,
                                     ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}) where {CP,DPL,LJK,LJEXCL,DISP}
    pos = r2 > 0.0f0
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = rinv * rinv
    inr_c = r2 < coul.rc2
    inr_c_pos = pos & inr_c
    x_c = muladd(r2, coul.sx, -1.0f0)
    pf = poly_eval(coul, coul.pf, x_c, Val(false))
    r3 = rinv * ir2
    fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                ifelse(inr_c_pos, r3 - pf, 0.0f0))
    f = (qi * qj) * fx
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12 = c12_u; c6m = c6m_u
            else
                c6, c12 = _dp_lds_v2f32(sljp2, ti_off + tyj)
                c6m = s6i * (@inbounds ss6t[tyj])
            end
            use = inr_c_pos & !exl
            if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = poly_eval(disp, disp.pf, x_c, Val(false))
                f += ifelse(use, c12 * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr_c, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(inr_c_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                if LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                        t2 = t * t; om = 1.0f0 - t
                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                    end
                end
            end
        elseif !exl && inr_c_pos
            if LJK == LJ_UNIFORM
                c6 = c6_u; c12 = c12_u
            else
                c6, c12 = _dp_lds_v2f32(sljp2, ti_off + tyj)
            end
            ir6 = ir2 * ir2 * ir2
            f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
        end
    end
    return f
end

function _cluster_pair_kernel_f32shift_fast!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                             box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                             ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                             coul::CP, disp::DPL, nsplit_shift::Int32, rp2::Float32,
                                             ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                             ::Val{SLJP_CAP}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP}
    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        ne = sci[S + Int32(2)] - e0
    end
    ea = e0 + ((ne * part) >> nsplit_shift)
    eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
    ea >= eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = wid >> Int32(1); wj = wid & Int32(1)

    sxq   = CuStaticSharedArray(UInt128, SUPER)
    stb   = CuStaticSharedArray(Int32, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6   = CuStaticSharedArray(Float32, (DISP && LJK == LJ_TABLE_SHARED) ? SUPER : 1)
    ss6t  = CuStaticSharedArray(Float32, (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)
    sljp2 = CuStaticSharedArray(UInt64, LJK == LJ_TABLE_SHARED ? SLJP_CAP : 1)
    ssh   = CuStaticSharedArray(UInt128, 29)
    s_fx  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fy  = CuStaticSharedArray(Float32, (SUPER, 4))
    s_fz  = CuStaticSharedArray(Float32, (SUPER, 4))

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if tid < Int32(SUPER)
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _dp_ldg_v4f32(posq, a)
            _dp_sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], coul.C * pq[4]))
            if LJK != LJ_UNIFORM
                ty_a = ts[a]
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                if DISP
                    ss6[a_loc] = s6[a]
                end
            end
        elseif tid < Int32(SUPER + 29)
            k_sh = tid - Int32(SUPER)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = k_sh < Int32(27) ? _shift_vec(k_sh, Lx, Ly, Lz) :
                 (k_sh == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _dp_sts_v4f32!(ssh, k_sh + Int32(1), sv)
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        end
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            nn = ntypes * ntypes
            while k <= nn
                _dp_sts_v2f32!(sljp2, k, _dp_ldg_v2f32(ljp2, k))
                k += Int32(2 * SUPER)
            end
            if DISP && tid < ntypes
                ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
            end
        end
    end
    sync_threads()

    c6_u = 6.0f0 * lj_u[1]; c12_u = 12.0f0 * lj_u[2]; c6m_u = lj_u[1]
    rc2 = coul.rc2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        e = ea + Int32(1) + wp
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                jpq = _dp_ldg_v4f32(posq, js)
                tyj = ts[js]
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)

                sh = _dp_lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _dp_lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rc2)
                                f, rinv, ir2, x_c = _f32_eval_fast_coul(r2, qi, qj, coul)
                                if LJK == LJ_UNIFORM
                                    if (((i_lj_bits >> Int32(c - 1)) & UInt32(1)) != UInt32(0)) & (tyj != Int32(0))
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, Int32(0), tyj, 0.0f0,
                                                               c6_u, c12_u, c6m_u, sljp2, ss6t, disp,
                                                               Val(LJK), Val(DISP))
                                    end
                                else
                                    ti_off = stb[ii]
                                    if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                        s6i = DISP ? ss6[ii] : 0.0f0
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                                               c6_u, c12_u, c6m_u, sljp2, ss6t, disp,
                                                               Val(LJK), Val(DISP))
                                    end
                                end
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
                            end
                        end
                    end
                end

                if sm != UInt32(0)
                    ent2 = cjl[e]
                    cj2 = Int32(ent2 >> Int32(6))
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    hasx2 = (ent2 & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    while sm != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm))
                        sm &= sm - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _dp_lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh2 == Int32(27)
                            bx, by, bz, _ = _dp_lds_v4f32(ssh, Int32(29))
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj2 != S8 + c0) | (tj > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = LJK == LJ_UNIFORM ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) : stb[ii]
                            s6i = (DISP && LJK == LJ_TABLE_SHARED) ? ss6[ii] : 0.0f0
                            f = _f32_eval_fast_slow(r2, qi, qj, excluded, ti_off, tyj, s6i,
                                                    c6_u, c12_u, c6m_u, sljp2, ss6t, coul, disp,
                                                    Val(LJK), Val(LJEXCL), Val(DISP))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += Int32(2)
            wj = wj ⊻ Int32(1)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane + Int32(1)
                s_fx[ii, wid + Int32(1)] = fxi_c
                s_fy[ii, wid + Int32(1)] = fyi_c
                s_fz[ii, wid + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        if tid < Int32(SUPER)
            ai = S * Int32(SUPER) + tid + Int32(1)
            fx_t = (s_fx[tid + Int32(1), 1] + s_fx[tid + Int32(1), 2]) + (s_fx[tid + Int32(1), 3] + s_fx[tid + Int32(1), 4])
            fy_t = (s_fy[tid + Int32(1), 1] + s_fy[tid + Int32(1), 2]) + (s_fy[tid + Int32(1), 3] + s_fy[tid + Int32(1), 4])
            fz_t = (s_fz[tid + Int32(1), 1] + s_fz[tid + Int32(1), 2]) + (s_fz[tid + Int32(1), 3] + s_fz[tid + Int32(1), 4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

# `_prune_aabb_f32_kernel!` is implemented in `FastPrune.jl`.
