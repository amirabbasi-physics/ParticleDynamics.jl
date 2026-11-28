# =========================
#   Slot Coordinate/Static Packing, Fixed64 Accumulation, and Force Scatter Kernels
# =========================

# ---------- 64-bit deterministic fixed-point slot force accumulation ----------
# Default power-of-two scale `2^30` (`≈ 1.07e9`) gives `~9.3e-10` force resolution for
# standard nm/Å/reduced systems; per-engine adaptive power-of-two scales handle SI or
# ultra-stiff units automatically while latching `CL_ERR_FIXED64_OVERFLOW` on non-finite
# or overflowing forces instead of silently zeroing them.

const FIXED64_SCALE = Float32(1 << 30)
const FIXED64_INV_SCALE = Float32(2.0^-30)
const FIXED64_CLAMP = Float32(2.0^60)
const FIXED64_CLAMP_I64 = Int64(1) << 60
const FIXED64_OVERFLOW_LIMIT = 9.0f18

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

# Branchless NVPTX fixed-point conversion (default 2^30 scale).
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
    s = f * scale
    if abs(s) <= FIXED64_CLAMP
        return _f32_to_i64_rni(s)
    end
    if !isfinite(f)
        @inbounds counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        return Int64(0)
    end
    if !(abs(s) <= FIXED64_OVERFLOW_LIMIT)
        @inbounds counts[CL_ERR] == Int32(0) && (counts[CL_ERR] = CL_ERR_FIXED64_OVERFLOW)
    end
    return f >= 0.0f0 ? FIXED64_CLAMP_I64 : -FIXED64_CLAMP_I64
end

@inline function _to_fixed64_code(f::Float32, scale::Float32)
    return Base.llvmcall(("""
    define { i64, i32 } @entry(float %f, float %sc) #0 {
        %res = call { i64, i32 } asm "
            {
            .reg .f32 %s, %as, %c;
            .reg .pred %pfin, %pbig;
            .reg .u32 %c1, %c2;
            mul.f32 %s, \$2, \$3;
            testp.finite.f32 %pfin, \$2;
            abs.f32 %as, %s;
            setp.gtu.f32 %pbig, %as, 0f5EFA677B;
            selp.u32 %c1, 1, 0, %pbig;
            selp.u32 %c2, 0, 2, %pfin;
            or.b32 \$1, %c1, %c2;
            max.f32 %c, %s, 0fDD800000;
            min.f32 %c, %c, 0f5D800000;
            selp.f32 %c, %c, 0f00000000, %pfin;
            cvt.rni.s64.f32 \$0, %c;
            }
        ", "=l,=r,f,f"(float %f, float %sc)
        ret { i64, i32 } %res
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Tuple{Int64,UInt32}, Tuple{Float32,Float32}, f, scale)
end

@inline function _red_force_code!(fc_data::CuDeviceMatrix{Int64}, idx::Int32, r::Float32, scale::Float32)
    v, code = _to_fixed64_code(r, scale)
    Definitions.red_add!(pointer(fc_data, idx), v)
    return code
end
@inline function _red_force_code!(fc_data::CuDeviceMatrix{Float32}, idx::Int32, r::Float32, ::Float32)
    Definitions.red_add!(pointer(fc_data, idx), r)
    return UInt32(0)
end

# Clamped 4-instruction fixed64 conversion (`±FIXED64_CLAMP = ±2^60`) + sticky NaN-preserving
# `max(r_chk, |r|)` — 100% semantically equivalent to `_to_fixed64_code` with deferred epilogue check.
@inline function _f32_to_i64_clamped_rni(f::Float32, scale::Float32)
    return Base.llvmcall(("""
    define i64 @entry(float %f, float %sc) #0 {
        %r = call i64 asm "
            {
            .reg .f32 %s;
            mul.f32 %s, \$1, \$2;
            max.f32 %s, %s, 0fDD800000;
            min.f32 %s, %s, 0f5D800000;
            cvt.rni.s64.f32 \$0, %s;
            }
        ", "=l,f,f"(float %f, float %sc)
        ret i64 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int64, Tuple{Float32,Float32}, f, scale)
end

@inline function _fmax_nan_abs_f32(r_chk::Float32, r::Float32)
    return Base.llvmcall(("""
    define float @entry(float %a, float %b) #0 {
        %res = call float asm "
            {
            .reg .f32 %ar, %mx;
            .reg .pred %p;
            abs.f32 %ar, \$2;
            max.f32 %mx, \$1, %ar;
            setp.nan.f32 %p, \$1, \$2;
            selp.f32 \$0, 0f7FC00000, %mx, %p;
            }
        ", "=f,f,f"(float %a, float %b)
        ret float %res
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Float32, Tuple{Float32,Float32}, r_chk, r)
end

@inline function _red_force_rchk!(fc_data::CuDeviceMatrix{Int64}, idx::Int32, r::Float32, scale::Float32, r_chk::Float32)
    Definitions.red_add!(pointer(fc_data, idx), _f32_to_i64_clamped_rni(r, scale))
    return _fmax_nan_abs_f32(r_chk, r)
end
@inline function _red_force_rchk!(fc_data::CuDeviceMatrix{Float32}, idx::Int32, r::Float32, ::Float32, r_chk::Float32)
    Definitions.red_add!(pointer(fc_data, idx), r)
    return r_chk
end

@inline function _latch_fixed64_rchk!(counts, r_chk::Float32, scale::Float32)
    if !(r_chk <= FIXED64_OVERFLOW_LIMIT / scale)
        @inbounds if !isfinite(r_chk)
            counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        elseif counts[CL_ERR] == Int32(0)
            counts[CL_ERR] = CL_ERR_FIXED64_OVERFLOW
        end
    end
    return nothing
end

@inline function _latch_fixed64_err!(counts, err_flags::UInt32)
    if err_flags != UInt32(0)
        @inbounds if (err_flags & UInt32(2)) != UInt32(0)
            counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        elseif counts[CL_ERR] == Int32(0)
            counts[CL_ERR] = CL_ERR_FIXED64_OVERFLOW
        end
    end
    return nothing
end

@inline _acc_force(::AbstractMatrix{T}, v::T) where {T<:AbstractFloat} = v
@inline _acc_force(::AbstractMatrix{Int64}, v::Float32) = _to_fixed64(v)
@inline _acc_force(fc::Fixed64ForceMatrix, v::Float32) = _to_fixed64_checked(v, fc.scale, fc.counts)

@inline _read_force(fc::AbstractMatrix{T}, s, d::Integer, ::Type{T}) where {T<:AbstractFloat} = @inbounds fc[s, d]
@inline _read_force(fc::AbstractMatrix{Int64}, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc[s, d])) * FIXED64_INV_SCALE
@inline _read_force(fc::Fixed64ForceMatrix, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc.data[s, d])) * Float32(fc.inv_scale)

@inline _fixed64_error(::AbstractMatrix) = false
@inline _fixed64_error(fc::Fixed64ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED64_NONFINITE)
@inline _scatter_limit(fc::Fixed64ForceMatrix, nmax::Int32) = min(nmax, (@inbounds fc.counts[CL_NS]) * Int32(SUPER))
@inline _scatter_limit(::AbstractMatrix, nmax::Int32) = nmax
@inline function _list_invalid(counts)
    err = @inbounds counts[CL_ERR]
    return err != Int32(0) && err != CL_ERR_FIXED64_OVERFLOW
end

# ---------- slot coordinate & static parameter packing ----------

@inline function _pack_posq_f32_body!(s::Int32, n_live::Int32, posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                      box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                      ::Val{CHARGED}) where {CHARGED}
    s > n_live && return
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    iLx = inv(Lx); iLy = inv(Ly); iLz = inv(Lz)
    perm = CUDA.Const(perm)
    bcx_f = CUDA.Const(bcx_f); bcy_f = CUDA.Const(bcy_f); bcz_f = CUDA.Const(bcz_f)
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz)
    CHARGED && (q = CUDA.Const(q))
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
        else
            c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
            x = rx[i]; y = ry[i]; z = rz[i]
            kx = round((x - bcx_f[c] * Lx) * iLx)
            ky = round((y - bcy_f[c] * Ly) * iLy)
            kz = round((z - bcz_f[c] * Lz) * iLz)
            _stg_v4f32!(posq, s, (muladd(-kx, Lx, x), muladd(-ky, Ly, y), muladd(-kz, Lz, z),
                                  CHARGED ? q[i] : 0.0f0))
        end
    end
    return
end

# Fast coordinates-only pack into packed `NTuple{4,Float32}` `posq` for non-build steps.
# Co-scales cluster reference centers with the current device box (NPT-safe) and pads
# empty slots with NaN so IEEE-754 `r² < rc²` naturally skips padding without extra branches.
function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                vc::Val{CHARGED}) where {CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    _pack_posq_f32_body!(s, unsafe_trunc(Int32, length(perm)), posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box, vc)
    return
end

function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                counts, vc::Val{CHARGED}) where {CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    _pack_posq_f32_body!(s, n_live, posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box, vc)
    return
end

# Coordinates-only pack for Float64 / non-F32-shift steps (capped to live super-clusters).
function _pack_coords_only_kernel!(xs, ys, zs, qs, perm, rx, ry, rz, q,
                                   box::Union{NTuple{3,T},AbstractVector{T}},
                                   counts, ::Val{CHARGED}) where {T,CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    s > n_live && return
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    perm = CUDA.Const(perm)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            qs[s] = zero(T)
        else
            xs[s] = force_coordinate(rx[i], Lx)
            ys[s] = force_coordinate(ry[i], Ly)
            zs[s] = force_coordinate(rz[i], Lz)
            qs[s] = CHARGED ? q[i] : zero(T)
        end
    end
    return
end

# Active-LJ-compacted slot packing kernels: map raw atom types `1..ntypes` through `typ_map`
# (`0` for zero-LJ/padding, `1..n_act` for deduplicated active LJ types) into `ts`, while keeping
# raw `ty` for `s6t`/`s12t` lookups.
function _pack_static_compact_kernel!(qs, ts, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                                      ::Val{CHARGED}, ::Val{SEP}, ::Val{MIX}, ::Val{DISPTAB},
                                      ::Val{MASK_ZLJ}, ::Val{WRITE_QS}) where {CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_QS}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    s > n_live && return
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map); typ = CUDA.Const(typ)
    T = eltype(qs)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            WRITE_QS && (qs[s] = zero(T))
            ts[s] = MASK_ZLJ ? Int32(0) : Int32(1)
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            ty = typ[i]
            WRITE_QS && (qs[s] = CHARGED ? q[i] : zero(T))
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
                                  q, typ, s6t, s12t, typ_map, box::Union{NTuple{3,T},AbstractVector{T}}, counts,
                                  ::Val{CHARGED}, ::Val{SEP}, ::Val{BUILD}, ::Val{MIX}, ::Val{DISPTAB},
                                  ::Val{F32S}, ::Val{MASK_ZLJ}) where {T,CHARGED,SEP,BUILD,MIX,DISPTAB,F32S,MASK_ZLJ}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    s > n_live && return
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    iLx = F32S && !BUILD ? inv(Lx) : zero(T)
    iLy = F32S && !BUILD ? inv(Ly) : zero(T)
    iLz = F32S && !BUILD ? inv(Lz) : zero(T)
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map); typ = CUDA.Const(typ)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            if F32S && !BUILD
                _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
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
                _stg_v4f32!(posq, s, (muladd(-kx, Lx, x), muladd(-ky, Ly, y), muladd(-kz, Lz, z), qi))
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

# ---------- slot force/energy/virial scatter & zeroing ----------

# Slot buffers → storage order (overwriting or adding to the force slot), self energy, and
# zeroing of occupied slot buffers for the next evaluation. Capped to `counts[CL_NS] * SUPER`
# and skips `i == 0` padding slots (pair kernels never accumulate into padding or dead slots).
@inline function _scatter_body!(s::Int32, n_live::Int32, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q,
                                halfCself::T, ::Val{E}, ::Val{CHARGED}, ::Val{ADD},
                                s6s, halfdself::T, ::Val{DISP}) where {T,E,CHARGED,ADD,DISP}
    s > n_live && return
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Z = eltype(fc)
    @inbounds begin
        i = perm[s]
        i == Int32(0) && return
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
        fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z)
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
            Ec[s] = zero(T)
            for k in 1:6
                V[i, k] = Vc[s, k]
                Vc[s, k] = zero(T)
            end
        end
    end
    return
end

function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ve::Val{E}, vc::Val{CHARGED}, va::Val{ADD},
                          s6s, halfdself::T, vd::Val{DISP}) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _scatter_limit(fc, unsafe_trunc(Int32, length(perm)))
    _scatter_body!(s, n_live, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself, ve, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ve::Val{E}, vc::Val{CHARGED}, va::Val{ADD},
                          s6s, halfdself::T, vd::Val{DISP}, counts) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    _scatter_body!(s, n_live, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself, ve, vc, va, s6s, halfdself, vd)
    return
end

@inline function _scatter_scalar_body!(n_live::Int32, fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                       ::Val{CHARGED}, ::Val{ADD},
                                       s6s, halfdself::T, ::Val{DISP}) where {T,CHARGED,ADD,DISP}
    blk_base = (blockIdx().x - Int32(1)) * blockDim().x
    blk_base >= n_live && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    s = blk_base + threadIdx().x
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Z = eltype(fc)
    self_acc = 0.0
    @inbounds if s <= n_live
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
            fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z)
            if CHARGED
                qi = Float64(q[i])
                self_acc -= Float64(halfCself) * qi * qi
            end
            if DISP
                s6i = Float64(s6s[s])
                self_acc += Float64(halfdself) * s6i * s6i
            end
        end
    end
    if CHARGED || DISP
        s64 = _warp_sum_f64(self_acc)
        lane == Int32(0) && s64 != 0.0 && (Definitions.@red E_scalar[1] += s64)
    end
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 vc::Val{CHARGED}, va::Val{ADD},
                                 s6s, halfdself::T, vd::Val{DISP}) where {T,CHARGED,ADD,DISP}
    n_live = _scatter_limit(fc, unsafe_trunc(Int32, length(perm)))
    _scatter_scalar_body!(n_live, fx, fy, fz, E_scalar, fc, perm, q, halfCself, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 vc::Val{CHARGED}, va::Val{ADD},
                                 s6s, halfdself::T, vd::Val{DISP}, counts) where {T,CHARGED,ADD,DISP}
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    _scatter_scalar_body!(n_live, fx, fy, fz, E_scalar, fc, perm, q, halfCself, vc, va, s6s, halfdself, vd)
    return
end
