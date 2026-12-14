# Dekker-Knuth double-float (`FloatFloat`) arithmetic on native FP32 pipes.
# Represents x ≈ hi + lo with |lo| <= 0.5 * ulp(hi), providing ~48-bit (~1e-14)
# significand precision using 100%-rate FP32 FMA instructions on CPU and GPU.

struct FloatFloat <: AbstractFloat
    hi::Float32
    lo::Float32
    @inline FloatFloat(hi::Float32, lo::Float32) = new(hi, lo)
end

@inline FloatFloat(x::FloatFloat) = x
@inline FloatFloat(x::Float32) = FloatFloat(x, 0.0f0)
@inline function FloatFloat(x::Float64)
    hi = Float32(x)
    lo = isfinite(hi) ? Float32(x - Float64(hi)) : 0.0f0
    return FloatFloat(hi, lo)
end
@inline FloatFloat(x::Integer) = FloatFloat(Float64(x))
@inline FloatFloat(x::Rational{S}) where {S} = FloatFloat(Float64(x))
@inline FloatFloat(x::Real) = FloatFloat(Float64(x))

@inline Base.Float32(x::FloatFloat) = x.hi + x.lo
@inline Base.Float64(x::FloatFloat) = Float64(x.hi) + Float64(x.lo)

@inline Base.zero(::Type{FloatFloat}) = FloatFloat(0.0f0, 0.0f0)
@inline Base.zero(::FloatFloat) = FloatFloat(0.0f0, 0.0f0)
@inline Base.one(::Type{FloatFloat}) = FloatFloat(1.0f0, 0.0f0)
@inline Base.one(::FloatFloat) = FloatFloat(1.0f0, 0.0f0)
@inline Base.eps(::Type{FloatFloat}) = FloatFloat(ldexp(1.0f0, -47), 0.0f0)
@inline Base.isfinite(x::FloatFloat) = isfinite(x.hi) & isfinite(x.lo)
@inline Base.isnan(x::FloatFloat) = isnan(x.hi) | isnan(x.lo)
@inline Base.signbit(x::FloatFloat) = signbit(x.hi)
@inline Base.:-(x::FloatFloat) = FloatFloat(-x.hi, -x.lo)
@inline Base.abs(x::FloatFloat) = signbit(x.hi) ? -x : x

Base.promote_rule(::Type{FloatFloat}, ::Type{Float32}) = FloatFloat
Base.promote_rule(::Type{FloatFloat}, ::Type{Int32}) = FloatFloat
Base.promote_rule(::Type{FloatFloat}, ::Type{Int64}) = FloatFloat
Base.promote_rule(::Type{FloatFloat}, ::Type{Float64}) = Float64

# Error-free transformations (Dekker 1971, Knuth 1969).
@inline function quick_two_sum(a::Float32, b::Float32)
    s = a + b
    e = b - (s - a)
    return FloatFloat(s, e)
end

@inline function two_sum(a::Float32, b::Float32)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return FloatFloat(s, e)
end

@inline function two_diff(a::Float32, b::Float32)
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return FloatFloat(s, e)
end

@inline function two_prod(a::Float32, b::Float32)
    p = a * b
    e = fma(a, b, -p)
    return FloatFloat(p, e)
end

# Dekker-Knuth double-float addition (11 FP32 ops, <= 3*2^-48 ~ 1e-14 rel error).
@inline function Base.:+(a::FloatFloat, b::FloatFloat)
    s = two_sum(a.hi, b.hi)
    return quick_two_sum(s.hi, s.lo + (a.lo + b.lo))
end

@inline function Base.:+(a::FloatFloat, b::Float32)
    s = two_sum(a.hi, b)
    return quick_two_sum(s.hi, s.lo + a.lo)
end
@inline Base.:+(a::Float32, b::FloatFloat) = b + a

@inline Base.:-(a::FloatFloat, b::FloatFloat) = a + (-b)
@inline Base.:-(a::FloatFloat, b::Float32) = a + (-b)
@inline Base.:-(a::Float32, b::FloatFloat) = (-b) + a

# FMA-accelerated double-float multiplication (Joldes-Muller-Popescu 2017, Alg. 12).
@inline function Base.:*(a::FloatFloat, b::FloatFloat)
    p = two_prod(a.hi, b.hi)
    c = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo))
    return quick_two_sum(p.hi, c)
end

@inline function Base.:*(a::FloatFloat, b::Float32)
    p = two_prod(a.hi, b)
    return quick_two_sum(p.hi, fma(a.lo, b, p.lo))
end
@inline Base.:*(a::Float32, b::FloatFloat) = b * a

@inline function Base.inv(b::FloatFloat)
    y0 = inv(b.hi)
    e = fma(-b.hi, y0, 1.0f0)
    r = fma(-b.lo, y0, e)
    return quick_two_sum(y0, r * y0)
end

@inline function Base.:/(a::FloatFloat, b::FloatFloat)
    inv_b = inv(b.hi)
    q1 = a.hi * inv_b
    e = fma(-b.hi, q1, a.hi)
    r = fma(-b.lo, q1, e + a.lo)
    return quick_two_sum(q1, r * inv_b)
end

@inline function Base.:/(a::FloatFloat, b::Float32)
    inv_b = inv(b)
    q1 = a.hi * inv_b
    r = fma(-b, q1, a.hi) + a.lo
    return quick_two_sum(q1, r * inv_b)
end

# Single-SFU hardware approximate rsqrt seed on GPU (`MUFU.RSQ`, ~23-bit); IEEE on CPU.
@inline _ff_rsqrt_approx_f32(x::Float32) = inv(sqrt(x))
CUDA.CUDACore.@device_override @inline _ff_rsqrt_approx_f32(x::Float32) =
    ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)

const _FF_POW2_48  = Float32(2.0^48)
const _FF_POW2_24  = Float32(2.0^24)
const _FF_POW2_N24 = Float32(2.0^-24)

@inline function ff_sqrt(x::FloatFloat)
    x.hi <= 0.0f0 && return x.hi == 0.0f0 ? FloatFloat(0.0f0, 0.0f0) : FloatFloat(NaN32, NaN32)
    if x.hi < floatmin(Float32)
        xs = x * _FF_POW2_48
        inv_s0 = _ff_rsqrt_approx_f32(xs.hi)
        s0 = xs.hi * inv_s0
        r = fma(-s0, s0, xs.hi) + xs.lo
        return quick_two_sum(s0, r * (0.5f0 * inv_s0)) * _FF_POW2_N24
    end
    inv_s0 = _ff_rsqrt_approx_f32(x.hi)
    s0 = x.hi * inv_s0
    r = fma(-s0, s0, x.hi) + x.lo
    return quick_two_sum(s0, r * (0.5f0 * inv_s0))
end

@inline Base.sqrt(x::FloatFloat) = ff_sqrt(x)

@inline function ff_rsqrt(x::FloatFloat)
    x.hi <= 0.0f0 && return FloatFloat(NaN32, NaN32)
    if x.hi < floatmin(Float32)
        xs = x * _FF_POW2_48
        y0 = _ff_rsqrt_approx_f32(xs.hi)
        y2 = two_prod(y0, y0)
        e1 = fma(-xs.hi, y2.hi, 1.0f0)
        r = fma(-xs.hi, y2.lo, fma(-xs.lo, y2.hi, e1))
        return quick_two_sum(y0, (0.5f0 * y0) * r) * _FF_POW2_24
    end
    y0 = _ff_rsqrt_approx_f32(x.hi)
    y2 = two_prod(y0, y0)
    e1 = fma(-x.hi, y2.hi, 1.0f0)
    r = fma(-x.hi, y2.lo, fma(-x.lo, y2.hi, e1))
    return quick_two_sum(y0, (0.5f0 * y0) * r)
end

@inline rsqrt(x::FloatFloat) = ff_rsqrt(x)

@inline Base.:(==)(a::FloatFloat, b::FloatFloat) = (a.hi == b.hi) & (a.lo == b.lo)
@inline Base.:<(a::FloatFloat, b::FloatFloat) = (a.hi < b.hi) | ((a.hi == b.hi) & (a.lo < b.lo))
@inline Base.:<=(a::FloatFloat, b::FloatFloat) = (a.hi < b.hi) | ((a.hi == b.hi) & (a.lo <= b.lo))
@inline Base.:<(a::FloatFloat, b::Float32) = (a.hi < b) | ((a.hi == b) & (a.lo < 0.0f0))
@inline Base.:>(a::FloatFloat, b::Float32) = (a.hi > b) | ((a.hi == b) & (a.lo > 0.0f0))
@inline Base.:<=(a::FloatFloat, b::Float32) = (a.hi < b) | ((a.hi == b) & (a.lo <= 0.0f0))
@inline Base.:>=(a::FloatFloat, b::Float32) = (a.hi > b) | ((a.hi == b) & (a.lo >= 0.0f0))

# Scalar-component 3D algebra helpers for FloatFloat (avoids SVector{3,FloatFloat} .local spills
# and fuses product-sum reductions without redundant intermediate normalizations).
@inline function _ff_mul_raw(a::FloatFloat, b::FloatFloat)
    p = a.hi * b.hi
    c = fma(a.hi, b.lo, fma(a.lo, b.hi, fma(a.hi, b.hi, -p)))
    return p, c
end

@inline function _ff_sqr_raw(a::FloatFloat)
    p = a.hi * a.hi
    c = fma(2.0f0 * a.hi, a.lo, fma(a.hi, a.hi, -p))
    return p, c
end

@inline function ff_sqr(a::FloatFloat)
    p, c = _ff_sqr_raw(a)
    return quick_two_sum(p, c)
end

# Strictly non-negative sum-of-squares helpers: same-sign summands prevent
# cancellation, guaranteeing |s.hi| >= |err| so 3-op `quick_two_sum` is exact.
@inline function ff_sum_sq2(a::FloatFloat, b::FloatFloat)
    p1, e1 = _ff_sqr_raw(a)
    p2, e2 = _ff_sqr_raw(b)
    s = two_sum(p1, p2)
    return quick_two_sum(s.hi, s.lo + (e1 + e2))
end

@inline function ff_norm2(ax::FloatFloat, ay::FloatFloat, az::FloatFloat)
    p1, e1 = _ff_sqr_raw(ax)
    p2, e2 = _ff_sqr_raw(ay)
    p3, e3 = _ff_sqr_raw(az)
    s1 = two_sum(p1, p2)
    s2 = two_sum(s1.hi, p3)
    return quick_two_sum(s2.hi, ((s1.lo + s2.lo) + (e1 + e2)) + e3)
end

@inline function ff_sum3(a::FloatFloat, b::FloatFloat, c::FloatFloat)
    s1 = two_sum(a.hi, b.hi)
    s2 = two_sum(s1.hi, c.hi)
    return two_sum(s2.hi, ((s1.lo + s2.lo) + (a.lo + b.lo)) + c.lo)
end

@inline function ff_mul_add2(a::FloatFloat, b::FloatFloat, c::FloatFloat, d::FloatFloat)
    p1, e1 = _ff_mul_raw(a, b)
    p2, e2 = _ff_mul_raw(c, d)
    s = two_sum(p1, p2)
    return two_sum(s.hi, s.lo + (e1 + e2))
end

@inline function ff_mul_sub2(a::FloatFloat, b::FloatFloat, c::FloatFloat, d::FloatFloat)
    p1, e1 = _ff_mul_raw(a, b)
    p2, e2 = _ff_mul_raw(c, d)
    s = two_diff(p1, p2)
    return two_sum(s.hi, s.lo + (e1 - e2))
end

@inline function ff_dot3(ax::FloatFloat, ay::FloatFloat, az::FloatFloat,
                         bx::FloatFloat, by::FloatFloat, bz::FloatFloat)
    p1, e1 = _ff_mul_raw(ax, bx)
    p2, e2 = _ff_mul_raw(ay, by)
    p3, e3 = _ff_mul_raw(az, bz)
    s1 = two_sum(p1, p2)
    s2 = two_sum(s1.hi, p3)
    return two_sum(s2.hi, ((s1.lo + s2.lo) + (e1 + e2)) + e3)
end

@inline function ff_add_dot3(d0::FloatFloat,
                             ax::FloatFloat, ay::FloatFloat, az::FloatFloat,
                             bx::FloatFloat, by::FloatFloat, bz::FloatFloat)
    p1, e1 = _ff_mul_raw(ax, bx)
    p2, e2 = _ff_mul_raw(ay, by)
    p3, e3 = _ff_mul_raw(az, bz)
    s1 = two_sum(d0.hi, p1)
    s2 = two_sum(s1.hi, p2)
    s3 = two_sum(s2.hi, p3)
    return two_sum(s3.hi, (((s1.lo + s2.lo) + s3.lo) + (d0.lo + e1)) + (e2 + e3))
end

@inline function ff_cross3(ax::FloatFloat, ay::FloatFloat, az::FloatFloat,
                           bx::FloatFloat, by::FloatFloat, bz::FloatFloat)
    return (ff_mul_sub2(ay, bz, az, by),
            ff_mul_sub2(az, bx, ax, bz),
            ff_mul_sub2(ax, by, ay, bx))
end

# Warp-level shuffle helpers for CUDA device kernels (src is 1-based lane index 1..32).
@inline function shfl_ff(x::FloatFloat, src::Int32)
    u = src % UInt32
    return FloatFloat(CUDA.shfl_sync(0xffffffff, x.hi, u),
                      CUDA.shfl_sync(0xffffffff, x.lo, u))
end

@inline function shfl_ff3(x::FloatFloat, y::FloatFloat, z::FloatFloat, src::Int32)
    return (shfl_ff(x, src), shfl_ff(y, src), shfl_ff(z, src))
end

# Exact 64-bit warp shuffle for Float64 base coordinates in `:mixed` DF64 kernels.
@inline function shfl_f64(x::Float64, src::Int32)
    u = src % UInt32
    bits = reinterpret(UInt64, x)
    lo = CUDA.shfl_sync(0xffffffff, bits % UInt32, u)
    hi = CUDA.shfl_sync(0xffffffff, (bits >> 32) % UInt32, u)
    return reinterpret(Float64, (UInt64(hi) << 32) | UInt64(lo))
end

# Relative MIC vector from 53-bit Float64 coordinates into 48-bit FloatFloat local frame
# (branch-skips FP64 multiply+round for ~98%+ non-PBC-straddling bonds).
@inline function mic_f64_to_ff(r::Float64, o::Float64, L::Float64, invL::Float64)
    d = r - o
    if abs(d) > 0.499 * L
        d = fma(-L, round(d * invL), d)
    end
    return FloatFloat(d)
end

# Exact 53-bit Float64 coordinate reconstruction from Float64 base + FloatFloat local offset.
@inline ff_add_f64(o::Float64, dx::FloatFloat) = o + (Float64(dx.hi) + Float64(dx.lo))
