# =========================
#   Universal Deterministic Fixed-Point Force Accumulators (`Fixed32ForceMatrix` & `Fixed64ForceMatrix`)
# =========================
# Provides ONE shared SoA `(nslot, 3)` deterministic force accumulation contract across:
# - Built-in & Custom cluster-pair kernels (deferred `r_chk` 3-ALU-insn hot path)
# - Reciprocal mesh (`GatherSmem`, `DualGather`, `TriMesh`, `MultipoleMesh` fused EFT, `BccSpreadGather`)
# - Bonded (`BondedGroupedKernels`, `BondedOwnerTiles`, `BondFeature`, `Static14`)
# - External potentials (`:additive` and `:replace_pairs`)
# with a provably zero-silent-wrap 2-stage overflow guard + automatic `:fixed64` fallback.

const FIXED64_SCALE = Float32(1 << 30)
const FIXED64_INV_SCALE = Float32(2.0^-30)
const FIXED64_CLAMP = Float32(2.0^60)
const FIXED64_CLAMP_I64 = Int64(1) << 60
const FIXED64_OVERFLOW_LIMIT = 9.0f18

const FIXED32_SINGLE_LIMIT = Float32(1 << 26)   # 67,108,864 (32× below 2^31 wrap)
const FIXED32_SUM_BIAS = Int32(0x2000_0000)     # 2^29 cumulative Stage-2 threshold
const FIXED32_SUM_MASK = UInt32(0xc000_0000)    # non-zero iff sum < -2^29 or sum >= 2^29
const FIXED32_DEFAULT_SCALE = Float32(1 << 13)  # 8,192 (bio kJ/(mol·nm) fallback)
const FIXED32_DEFAULT_INV_SCALE = ldexp(1.0, -13)

const _CPAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

"""
    Fixed64ForceMatrix{A<:AbstractMatrix{Int64},C<:AbstractVector{Int32}} <: AbstractMatrix{Int64}

Deterministic SoA `(nslot, 3)` `Int64` fixed-point slot force accumulator carrying per-engine
power-of-two `scale` / `inv_scale` and device `counts` error latch.
"""
struct Fixed64ForceMatrix{A<:AbstractMatrix{Int64},C<:AbstractVector{Int32}} <: AbstractMatrix{Int64}
    data::A; counts::C; scale::Float32; inv_scale::Float64
end

"""
    Fixed32ForceMatrix{A<:AbstractMatrix{Int32},C<:AbstractVector{Int32}} <: AbstractMatrix{Int32}

Deterministic SoA `(nslot, 3)` `Int32` fixed-point slot force accumulator (halves L2 atomic
sector traffic vs `Fixed64ForceMatrix` while guaranteeing zero silent wrap via a 2-stage
overflow guard: Stage-1 per-contribution `|f*scale| <= 2^26` and Stage-2 cumulative `|sum| < 2^29`).
"""
struct Fixed32ForceMatrix{A<:AbstractMatrix{Int32},C<:AbstractVector{Int32}} <: AbstractMatrix{Int32}
    data::A; counts::C; scale::Float32; inv_scale::Float64
end

for M in (:Fixed64ForceMatrix, :Fixed32ForceMatrix)
    @eval begin
        _CPAdapt.adapt_structure(to, m::$M) =
            $M(_CPAdapt.adapt(to, m.data), _CPAdapt.adapt(to, m.counts), m.scale, m.inv_scale)
        Base.size(m::$M) = size(m.data)
        Base.size(m::$M, d::Integer) = size(m.data, d)
        Base.IndexStyle(::Type{<:$M}) = IndexLinear()
        Base.@propagate_inbounds Base.getindex(m::$M, i::Int) = m.data[i]
        Base.@propagate_inbounds Base.getindex(m::$M, i::Int, j::Int) = m.data[i, j]
        Base.@propagate_inbounds Base.setindex!(m::$M, v, i::Int) = (m.data[i] = v)
        Base.@propagate_inbounds Base.setindex!(m::$M, v, i::Int, j::Int) = (m.data[i, j] = v)
        Base.Array(m::$M) = Array(m.data)
        @inline Base.pointer(m::$M) = pointer(m.data)
        @inline Base.pointer(m::$M, i::Integer) = pointer(m.data, i)
        Base.show(io::IO, m::$M) = print(io, $(string(M)), size(m.data), "(scale=", m.scale, ")")
        Base.show(io::IO, ::MIME"text/plain", m::$M) = show(io, m)
    end
end

# ---------- Device/CPU Fixed-Point Conversion & NaN-Sticky Max Primitives ----------

@inline function _f32_to_i32_rni(f::Float32, scale::Float32)
    s = f * scale
    isfinite(s) || return Int32(0)
    r = round(Float64(s))
    r >= Float64(typemax(Int32)) && return typemax(Int32)
    r <= Float64(typemin(Int32)) && return typemin(Int32)
    return unsafe_trunc(Int32, r)
end
CUDA.CUDACore.@device_override @inline function _f32_to_i32_rni(f::Float32, scale::Float32)
    return Base.llvmcall(("""
    define i32 @entry(float %f, float %sc) #0 {
        %s = fmul float %f, %sc
        %r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %s)
        ret i32 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int32, Tuple{Float32,Float32}, f, scale)
end

@inline _f32_to_i64_rni(s::Float32) = round(Int64, Float64(s))
CUDA.CUDACore.@device_override @inline function _f32_to_i64_rni(s::Float32)
    return Base.llvmcall(("""
    define i64 @entry(float %s) #0 {
        %r = call i64 asm "cvt.rni.s64.f32 \$0, \$1;", "=l,f"(float %s)
        ret i64 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int64, Tuple{Float32}, s)
end

@inline function _to_fixed64(f::Float32)
    s = f * FIXED64_SCALE
    isfinite(s) || return Int64(0)
    return round(Int64, Float64(clamp(s, -FIXED64_CLAMP, FIXED64_CLAMP)))
end
CUDA.CUDACore.@device_override @inline function _to_fixed64(f::Float32)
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

@inline function _f32_to_i64_clamped_rni(f::Float32, scale::Float32)
    s = f * scale
    isfinite(s) || return Int64(0)
    return round(Int64, Float64(clamp(s, -FIXED64_CLAMP, FIXED64_CLAMP)))
end
CUDA.CUDACore.@device_override @inline function _f32_to_i64_clamped_rni(f::Float32, scale::Float32)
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

# NaN-sticky max(r_chk, |r|): lowers to single-instruction `max.NaN.f32` (`FMNMX.NAN` with
# free `|r|` source modifier) on `sm >= 80`, and safe fallback on `sm < 80` & CPU.
@inline _fmax_nan_abs_f32(r_chk::Float32, r::Float32) =
    (isnan(r_chk) | isnan(r)) ? NaN32 : max(r_chk, abs(r))
CUDA.CUDACore.@device_override @inline _fmax_nan_abs_f32(r_chk::Float32, r::Float32) =
    ccall("llvm.maximum.f32", llvmcall, Float32, (Float32, Float32), r_chk, abs(r))

# ---------- CAS / Relaxed Add Helpers (CPU + GPU) ----------

@inline _cas_cl_err!(counts::CuDeviceVector{Int32}, cmp::Int32, val::Int32) =
    _atomic_cas_i32!(pointer(counts, CL_ERR), cmp, val)
@inline function _cas_cl_err!(counts::AbstractVector{Int32}, cmp::Int32, val::Int32)
    @inbounds begin
        old = counts[CL_ERR]
        old == cmp && (counts[CL_ERR] = val)
        return old
    end
end

@inline _red_mat_lin!(A::CuDeviceMatrix{E}, idx::Int32, v::E) where {E} =
    Definitions.red_add!(pointer(A, idx), v)
@inline _red_mat_lin!(A::AbstractMatrix{E}, idx::Int32, v::E) where {E} =
    (@inbounds A[idx] += v; nothing)

@inline function _to_fixed32_checked(f::Float32, scale::Float32, counts)
    if !(abs(f) <= FIXED32_SINGLE_LIMIT / scale)
        if !isfinite(f)
            @inbounds counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
            return Int32(0)
        end
        _cas_cl_err!(counts, Int32(0), CL_ERR_FIXED32_OVERFLOW)
    end
    return _f32_to_i32_rni(f, scale)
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
        _cas_cl_err!(counts, Int32(0), CL_ERR_FIXED64_OVERFLOW)
    end
    return f >= 0.0f0 ? FIXED64_CLAMP_I64 : -FIXED64_CLAMP_I64
end

# ---------- Deferred `r_chk` Accumulation (Hot Split Pair Kernels) ----------

@inline function _red_force_rchk!(fc_data::AbstractMatrix{Int32}, idx::Int32, r::Float32, scale::Float32, r_chk::Float32)
    _red_mat_lin!(fc_data, idx, _f32_to_i32_rni(r, scale))
    return _fmax_nan_abs_f32(r_chk, r)
end
@inline function _red_force_rchk!(fc_data::AbstractMatrix{Int64}, idx::Int32, r::Float32, scale::Float32, r_chk::Float32)
    _red_mat_lin!(fc_data, idx, _f32_to_i64_clamped_rni(r, scale))
    return _fmax_nan_abs_f32(r_chk, r)
end
@inline function _red_force_rchk!(fc_data::AbstractMatrix{Float32}, idx::Int32, r::Float32, ::Float32, r_chk::Float32)
    _red_mat_lin!(fc_data, idx, r)
    return r_chk
end

@inline function _latch_fixed32_rchk!(counts, r_chk::Float32, scale::Float32)
    if !(r_chk <= FIXED32_SINGLE_LIMIT / scale)
        if !isfinite(r_chk)
            @inbounds counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        else
            _cas_cl_err!(counts, Int32(0), CL_ERR_FIXED32_OVERFLOW)
        end
    end
    return nothing
end

@inline function _latch_fixed64_rchk!(counts, r_chk::Float32, scale::Float32)
    if !(r_chk <= FIXED64_OVERFLOW_LIMIT / scale)
        if !isfinite(r_chk)
            @inbounds counts[CL_ERR] = CL_ERR_FIXED64_NONFINITE
        else
            _cas_cl_err!(counts, Int32(0), CL_ERR_FIXED64_OVERFLOW)
        end
    end
    return nothing
end

@inline _latch_fixed_rchk!(counts, r_chk::Float32, scale::Float32, ::Val{:i32}) =
    _latch_fixed32_rchk!(counts, r_chk, scale)
@inline _latch_fixed_rchk!(counts, r_chk::Float32, scale::Float32, ::Val{:i64}) =
    _latch_fixed64_rchk!(counts, r_chk, scale)
@inline _latch_fixed_rchk!(counts, ::Float32, ::Float32, ::Val{:f32}) = nothing
@inline _latch_fixed_rchk!(counts, r_chk::Float32, scale::Float32, ::Val{true}) =
    _latch_fixed64_rchk!(counts, r_chk, scale)
@inline _latch_fixed_rchk!(counts, ::Float32, ::Float32, ::Val{false}) = nothing

# ---------- Universal Public Slot & Atom Force Accumulation API ----------

"""
    accum_slot_force!(fc, slot, fx, fy, fz)

Device/CPU universal force accumulation into SoA `(nslot, 3)` slot accumulator `fc`
(`Fixed32ForceMatrix`, `Fixed64ForceMatrix`, or floating/integer `AbstractMatrix`).
Uses relaxed `Definitions.red_add!` on GPU and performs Stage-1 overflow/NaN latching.
"""
@inline function accum_slot_force!(fc::Fixed32ForceMatrix, slot::Integer, fx::Real, fy::Real, fz::Real)
    s = Int32(slot); stride = unsafe_trunc(Int32, size(fc.data, 1)); sc = fc.scale
    fx32 = Float32(fx); fy32 = Float32(fy); fz32 = Float32(fz)
    r_chk = _fmax_nan_abs_f32(_fmax_nan_abs_f32(_fmax_nan_abs_f32(0.0f0, fx32), fy32), fz32)
    fx32 != 0.0f0 && _red_mat_lin!(fc.data, s, _f32_to_i32_rni(fx32, sc))
    fy32 != 0.0f0 && _red_mat_lin!(fc.data, s + stride, _f32_to_i32_rni(fy32, sc))
    fz32 != 0.0f0 && _red_mat_lin!(fc.data, s + stride + stride, _f32_to_i32_rni(fz32, sc))
    _latch_fixed32_rchk!(fc.counts, r_chk, sc)
    return nothing
end

@inline function accum_slot_force!(fc::Fixed64ForceMatrix, slot::Integer, fx::Real, fy::Real, fz::Real)
    s = Int32(slot); stride = unsafe_trunc(Int32, size(fc.data, 1)); sc = fc.scale
    fx32 = Float32(fx); fy32 = Float32(fy); fz32 = Float32(fz)
    r_chk = _fmax_nan_abs_f32(_fmax_nan_abs_f32(_fmax_nan_abs_f32(0.0f0, fx32), fy32), fz32)
    fx32 != 0.0f0 && _red_mat_lin!(fc.data, s, _f32_to_i64_clamped_rni(fx32, sc))
    fy32 != 0.0f0 && _red_mat_lin!(fc.data, s + stride, _f32_to_i64_clamped_rni(fy32, sc))
    fz32 != 0.0f0 && _red_mat_lin!(fc.data, s + stride + stride, _f32_to_i64_clamped_rni(fz32, sc))
    _latch_fixed64_rchk!(fc.counts, r_chk, sc)
    return nothing
end

@inline function accum_slot_force!(fc::AbstractMatrix{Int32}, slot::Integer, fx::Real, fy::Real, fz::Real)
    s = Int32(slot); stride = unsafe_trunc(Int32, size(fc, 1))
    fx32 = Float32(fx); fy32 = Float32(fy); fz32 = Float32(fz)
    fx32 != 0.0f0 && _red_mat_lin!(fc, s, _f32_to_i32_rni(fx32, FIXED32_DEFAULT_SCALE))
    fy32 != 0.0f0 && _red_mat_lin!(fc, s + stride, _f32_to_i32_rni(fy32, FIXED32_DEFAULT_SCALE))
    fz32 != 0.0f0 && _red_mat_lin!(fc, s + stride + stride, _f32_to_i32_rni(fz32, FIXED32_DEFAULT_SCALE))
    return nothing
end

@inline function accum_slot_force!(fc::AbstractMatrix{Int64}, slot::Integer, fx::Real, fy::Real, fz::Real)
    s = Int32(slot); stride = unsafe_trunc(Int32, size(fc, 1))
    fx32 = Float32(fx); fy32 = Float32(fy); fz32 = Float32(fz)
    fx32 != 0.0f0 && _red_mat_lin!(fc, s, _to_fixed64(fx32))
    fy32 != 0.0f0 && _red_mat_lin!(fc, s + stride, _to_fixed64(fy32))
    fz32 != 0.0f0 && _red_mat_lin!(fc, s + stride + stride, _to_fixed64(fz32))
    return nothing
end

@inline function accum_slot_force!(fc::AbstractMatrix{T}, slot::Integer, fx::Real, fy::Real, fz::Real) where {T<:AbstractFloat}
    s = Int32(slot); stride = unsafe_trunc(Int32, size(fc, 1))
    fxT = T(fx); fyT = T(fy); fzT = T(fz)
    fxT != zero(T) && _red_mat_lin!(fc, s, fxT)
    fyT != zero(T) && _red_mat_lin!(fc, s + stride, fyT)
    fzT != zero(T) && _red_mat_lin!(fc, s + stride + stride, fzT)
    return nothing
end

"""
    accum_atom_force!(fc, slot_of, atom, fx, fy, fz)

Accumulate force `(fx, fy, fz)` for storage-ordered particle `atom` (`1..N`) into `fc` via
0-based `slot_of[atom] + 1`.
"""
@inline function accum_atom_force!(fc, slot_of, atom::Integer, fx::Real, fy::Real, fz::Real)
    slot = (@inbounds slot_of[atom]) + Int32(1)
    return accum_slot_force!(fc, slot, fx, fy, fz)
end

# ---------- Scalar Acc / Read / Stage-2 Cumulative Check / Zeroing ----------

@inline _acc_force(::AbstractMatrix{T}, v::T) where {T<:AbstractFloat} = v
@inline _acc_force(::AbstractMatrix{Int32}, v::Float32) = _f32_to_i32_rni(v, FIXED32_DEFAULT_SCALE)
@inline _acc_force(::AbstractMatrix{Int64}, v::Float32) = _to_fixed64(v)
@inline _acc_force(fc::Fixed32ForceMatrix, v::Float32) = _to_fixed32_checked(v, fc.scale, fc.counts)
@inline _acc_force(fc::Fixed64ForceMatrix, v::Float32) = _to_fixed64_checked(v, fc.scale, fc.counts)

# UB-free Stage-2 cumulative sum check: true iff sum < -2^29 or sum >= 2^29 (4× below 2^31 wrap).
@inline _check_fc_i32_sum_overflow(ix::Int32) =
    (reinterpret(UInt32, ix + FIXED32_SUM_BIAS) & FIXED32_SUM_MASK) != UInt32(0)
@inline _check_fc_i32_sum_overflow(ix::Int32, iy::Int32, iz::Int32) =
    ((reinterpret(UInt32, ix + FIXED32_SUM_BIAS) |
      reinterpret(UInt32, iy + FIXED32_SUM_BIAS) |
      reinterpret(UInt32, iz + FIXED32_SUM_BIAS)) & FIXED32_SUM_MASK) != UInt32(0)

@inline _read_force(fc::AbstractMatrix{T}, s, d::Integer, ::Type{T}) where {T<:AbstractFloat} = @inbounds fc[s, d]
@inline _read_force(fc::AbstractMatrix{Float32}, s, d::Integer, ::Type{Float64}) = @inbounds Float64(fc[s, d])
@inline _read_force(fc::AbstractMatrix{Int32}, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc[s, d])) * Float32(FIXED32_DEFAULT_INV_SCALE)
@inline _read_force(fc::AbstractMatrix{Int32}, s, d::Integer, ::Type{Float64}) =
    (@inbounds Float64(fc[s, d])) * FIXED32_DEFAULT_INV_SCALE
@inline _read_force(fc::Fixed32ForceMatrix, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc.data[s, d])) * Float32(fc.inv_scale)
@inline _read_force(fc::Fixed32ForceMatrix, s, d::Integer, ::Type{Float64}) =
    (@inbounds Float64(fc.data[s, d])) * fc.inv_scale
@inline _read_force(fc::AbstractMatrix{Int64}, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc[s, d])) * FIXED64_INV_SCALE
@inline _read_force(fc::AbstractMatrix{Int64}, s, d::Integer, ::Type{Float64}) =
    (@inbounds Float64(fc[s, d])) * Float64(FIXED64_INV_SCALE)
@inline _read_force(fc::Fixed64ForceMatrix, s, d::Integer, ::Type{Float32}) =
    (@inbounds Float32(fc.data[s, d])) * Float32(fc.inv_scale)
@inline _read_force(fc::Fixed64ForceMatrix, s, d::Integer, ::Type{Float64}) =
    (@inbounds Float64(fc.data[s, d])) * fc.inv_scale

# Read all 3 components of slot `s` + Stage-2 cumulative overflow flag (for WaterPolicy & SlotPackScatter).
@inline function _read_fc_slot(fc::Fixed32ForceMatrix, s::Integer, ::Type{T}) where {T}
    @inbounds begin
        ix = fc.data[s, 1]; iy = fc.data[s, 2]; iz = fc.data[s, 3]
    end
    ovf = _check_fc_i32_sum_overflow(ix, iy, iz)
    if T === Float32
        is = Float32(fc.inv_scale)
        return Float32(ix) * is, Float32(iy) * is, Float32(iz) * is, ovf
    end
    is = fc.inv_scale
    return T(Float64(ix) * is), T(Float64(iy) * is), T(Float64(iz) * is), ovf
end
@inline function _read_fc_slot(fc::Fixed64ForceMatrix, s::Integer, ::Type{T}) where {T}
    return _read_force(fc, s, 1, T), _read_force(fc, s, 2, T), _read_force(fc, s, 3, T), false
end
@inline function _read_fc_slot(fc::AbstractMatrix, s::Integer, ::Type{T}) where {T}
    return _read_force(fc, s, 1, T), _read_force(fc, s, 2, T), _read_force(fc, s, 3, T), false
end

@inline function _zero_force_slot!(fc::Fixed32ForceMatrix, s::Integer)
    @inbounds (fc.data[s, 1] = Int32(0); fc.data[s, 2] = Int32(0); fc.data[s, 3] = Int32(0))
    return nothing
end
@inline function _zero_force_slot!(fc::Fixed64ForceMatrix, s::Integer)
    @inbounds (fc.data[s, 1] = Int64(0); fc.data[s, 2] = Int64(0); fc.data[s, 3] = Int64(0))
    return nothing
end
@inline function _zero_force_slot!(fc::AbstractMatrix, s::Integer)
    Z = eltype(fc)
    @inbounds (fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z))
    return nothing
end

@inline _fixed64_error(::AbstractMatrix) = false
@inline _fixed64_error(fc::Fixed64ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED64_NONFINITE)
@inline _fixed64_error(fc::Fixed32ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED64_NONFINITE)

@inline _fixed32_stage1_error(::AbstractMatrix) = false
@inline _fixed32_stage1_error(fc::Fixed32ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED32_OVERFLOW)

@inline _fixed_abort_error(::AbstractMatrix) = false
@inline _fixed_abort_error(fc::Fixed64ForceMatrix) = (@inbounds fc.counts[CL_ERR] == CL_ERR_FIXED64_NONFINITE)
@inline function _fixed_abort_error(fc::Fixed32ForceMatrix)
    e = @inbounds fc.counts[CL_ERR]
    return (e == CL_ERR_FIXED32_OVERFLOW) | (e == CL_ERR_FIXED64_NONFINITE)
end

@inline _latch_fixed32_overflow!(::AbstractMatrix) = nothing
@inline _latch_fixed32_overflow!(fc::Fixed32ForceMatrix) =
    (_cas_cl_err!(fc.counts, Int32(0), CL_ERR_FIXED32_OVERFLOW); nothing)

@inline _latch_fixed32_promote!(::AbstractMatrix) = nothing
@inline _latch_fixed32_promote!(fc::Fixed32ForceMatrix) =
    (_cas_cl_err!(fc.counts, Int32(0), CL_ERR_FIXED32_PROMOTE); nothing)

@inline _scatter_limit(fc::Fixed32ForceMatrix, nmax::Int32) = _live_slots(fc.counts, nmax)
@inline _scatter_limit(fc::Fixed64ForceMatrix, nmax::Int32) = _live_slots(fc.counts, nmax)
@inline _scatter_limit(::AbstractMatrix, nmax::Int32) = nmax

@inline function _list_invalid(counts)
    err = @inbounds counts[CL_ERR]
    return err != Int32(0) && err != CL_ERR_FIXED64_OVERFLOW && err != CL_ERR_FIXED32_PROMOTE
end

# Entry guard for post-`fuse_in` kernels: promotes deferred Stage-2 (`CL_ERR_FIXED32_PROMOTE = 9`)
# to Stage-1 (`CL_ERR_FIXED32_OVERFLOW = 8`) so step `k+1` aborts cleanly across concurrent streams.
@inline function _list_invalid_or_promote!(counts)
    err = @inbounds counts[CL_ERR]
    err == Int32(0) && return false
    err == CL_ERR_FIXED64_OVERFLOW && return false
    err == CL_ERR_FIXED32_PROMOTE && _cas_cl_err!(counts, CL_ERR_FIXED32_PROMOTE, CL_ERR_FIXED32_OVERFLOW)
    return true
end

# ---------- Unit-Invariant Fixed32 & Fixed64 Scale Selection ----------

function _compute_f_char(lj, coulomb)
    f_lj = 0.0
    f_coul = 0.0
    if lj !== nothing
        if haskey(lj, :mixed)
            m = lj.mixed
            e = abs(Float64(m.epsilon))
            if e > 0.0
                sig_h = Array(m.sigma)
                s_min = Inf
                for s in sig_h
                    sf = Float64(s)
                    (sf > 0.0 && sf < s_min) && (s_min = sf)
                end
                isfinite(s_min) && (f_lj = max(f_lj, e / s_min))
            end
        elseif haskey(lj, :sigma) && haskey(lj, :epsilon)
            sig = lj.sigma; eps = lj.epsilon
            for k in eachindex(sig, eps)
                s = Float64(sig[k]); e = abs(Float64(eps[k]))
                (s > 0.0 && e > 0.0) && (f_lj = max(f_lj, e / s))
            end
        elseif haskey(lj, :table)
            for entry in lj.table
                c6 = abs(Float64(entry[1])); c12 = abs(Float64(entry[2])); rc2 = Float64(entry[3])
                if c6 > 0.0 && c12 > 0.0
                    s = (c12 / c6)^(1.0 / 6.0)
                    e = (c6 * c6) / (4.0 * c12)
                    (isfinite(s) && s > 0.0 && isfinite(e)) && (f_lj = max(f_lj, e / s))
                elseif c12 > 0.0 && rc2 > 0.0
                    f_lj = max(f_lj, c12 / (rc2^6 * sqrt(rc2)))
                elseif c6 > 0.0 && rc2 > 0.0
                    f_lj = max(f_lj, c6 / (rc2^3 * sqrt(rc2)))
                end
            end
        end
    end
    if coulomb !== nothing
        C = abs(Float64(coulomb.C))
        rc2 = Float64(coulomb.rc2)
        if C > 0.0 && rc2 > 0.0
            f_coul = max(f_coul, C / rc2)
        end
    end
    return f_lj, f_coul
end

function _compute_fixed64_scale(lj, coulomb)
    f_lj, f_coul = _compute_f_char(lj, coulomb)
    f_char = max(f_lj, f_coul)
    if !isfinite(f_char) || f_char <= 0.0 || (1e-3 <= f_char <= 1e5)
        return FIXED64_SCALE, ldexp(1.0, -30)
    end
    p = clamp(round(Int, 30.0 - log2(f_char)), -120, 120)
    return ldexp(1.0f0, p), ldexp(1.0, -p)
end

function _compute_fixed32_scale(f_char::Real)
    fc = Float64(f_char)
    if !isfinite(fc) || fc <= 0.0
        return FIXED32_DEFAULT_SCALE, FIXED32_DEFAULT_INV_SCALE
    end
    p = clamp(round(Int, 22.5 - log2(fc)), -100, 100)
    return ldexp(1.0f0, p), ldexp(1.0, -p)
end

function _compute_fixed32_scale(lj, coulomb)
    f_lj, f_coul = _compute_f_char(lj, coulomb)
    return _compute_fixed32_scale(max(24.0 * f_lj, 4.0 * f_coul))
end

@inline function _select_accum_mode(::Type{T}, force_accumulation::Symbol, tol_est::Real) where {T}
    T !== Float32 && return :float32
    # Empirical RTX 3090 adoption gate: :fixed64 preserves 10 ps NVE conservation without 300 K
    # Stage-1 overflow replays on biomolecules while matching/beating :fixed32 throughput.
    # Explicit `force_accumulation=:fixed32` remains supported as an opt-in mode.
    force_accumulation === :auto && return :fixed64
    return force_accumulation
end
@inline _select_accum_mode(force_accumulation::Symbol, tol_est::Real) =
    _select_accum_mode(Float32, force_accumulation, tol_est)
