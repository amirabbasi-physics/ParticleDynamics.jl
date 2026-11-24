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

# ---------- slot coordinate & static parameter packing ----------

function _pack_kernel!(xs, ys, zs, posq, bcx_f, bcy_f, bcz_f, qs, ts, s6s, s12s, perm, rx, ry, rz, q, typ, s6t, s12t,
                       box::Union{NTuple{3,T},AbstractVector{T}}, ::Val{CHARGED}, ::Val{SEP}, ::Val{BUILD},
                       ::Val{MIX}, ::Val{DISPTAB}, ::Val{F32S}) where {T,CHARGED,SEP,BUILD,MIX,DISPTAB,F32S}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    iLx = F32S && !BUILD ? inv(Lx) : zero(T)
    iLy = F32S && !BUILD ? inv(Ly) : zero(T)
    iLz = F32S && !BUILD ? inv(Lz) : zero(T)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            if F32S && !BUILD
                posq[s] = (T(NaN), T(NaN), T(NaN), zero(T))
            end
            qs[s] = zero(T)
            ts[s] = Int32(1)
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            x = rx[i]; y = ry[i]; z = rz[i]
            # Build-time Float32 images are centered in [-L/2, L/2) so `posq` stays Sterbenz-exact;
            # Float64 builds keep [0, L) for bit-exact clustering parity with v0.8.0.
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
            ts[s] = ty
            if SEP
                s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
            elseif DISPTAB
                s6s[s] = s6t[ty]
            elseif MIX   # per-particle σ (s6t holds σ by particle)
                s6s[s] = s6t[i]
            end
        end
    end
    return
end

# Fast coordinates-only pack into packed `NTuple{4,Float32}` `posq` for non-build steps.
# Co-scales cluster reference centers with the current device box (NPT-safe) and pads
# empty slots with NaN so IEEE-754 `r² < rc²` naturally skips padding without extra branches.
function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                ::Val{CHARGED}) where {CHARGED}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    iLx = inv(Lx); iLy = inv(Ly); iLz = inv(Lz)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            posq[s] = (NaN32, NaN32, NaN32, 0.0f0)
        else
            c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
            x = rx[i]; y = ry[i]; z = rz[i]
            kx = round((x - bcx_f[c] * Lx) * iLx)
            ky = round((y - bcy_f[c] * Ly) * iLy)
            kz = round((z - bcz_f[c] * Lz) * iLz)
            posq[s] = (muladd(-kx, Lx, x), muladd(-ky, Ly, y), muladd(-kz, Lz, z),
                       CHARGED ? q[i] : 0.0f0)
        end
    end
    return
end

# Coordinates-only pack for Float64 / non-F32-shift steps.
function _pack_coords_only_kernel!(xs, ys, zs, qs, perm, rx, ry, rz, q,
                                   box::Union{NTuple{3,T},AbstractVector{T}}, ::Val{CHARGED}) where {T,CHARGED}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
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

# ---------- slot force/energy/virial scatter & zeroing ----------

# Slot buffers → storage order (overwriting the force slot), self energy, and
# zeroing of the slot buffers for the next evaluation.
# ADD: the slots already hold the mesh force and energy (a gather in set mode ran first).
function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ::Val{E}, ::Val{CHARGED}, ::Val{ADD},
                          s6s, halfdself::T, ::Val{DISP}) where {T,E,CHARGED,ADD,DISP}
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

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 ::Val{CHARGED}, ::Val{ADD},
                                 s6s, halfdself::T, ::Val{DISP}) where {T,CHARGED,ADD,DISP}
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Z = eltype(fc)
    self_acc = 0.0
    @inbounds if s <= length(perm)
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
            if CHARGED
                qi = Float64(q[i])
                self_acc -= Float64(halfCself) * qi * qi
            end
            if DISP
                s6i = Float64(s6s[s])
                self_acc += Float64(halfdself) * s6i * s6i
            end
        end
        fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z)
    end
    if CHARGED || DISP
        s64 = _warp_sum_f64(self_acc)
        lane == Int32(0) && s64 != 0.0 && (Definitions.@red E_scalar[1] += s64)
    end
    return
end
