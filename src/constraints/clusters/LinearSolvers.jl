# Allocation-free local algebra and small dense linear solvers (2×2, 3×3, 4×4)
# in parametric precision P ∈ {Float32, Float64} for CPU and CUDA kernels.

@inline function _fma3(a::P, b::SVector{3,P}, c::SVector{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(fma(a, b[1], c[1]), fma(a, b[2], c[2]), fma(a, b[3], c[3]))
end

@inline function _dot3(a::SVector{3,P}, b::SVector{3,P}) where {P<:AbstractFloat}
    return fma(a[1], b[1], fma(a[2], b[2], a[3] * b[3]))
end

@inline function _cross3(a::SVector{3,P}, b::SVector{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(
        fma(a[2], b[3], -(a[3] * b[2])),
        fma(a[3], b[1], -(a[1] * b[3])),
        fma(a[1], b[2], -(a[2] * b[1])),
    )
end

@inline function _mic64(dx::Float64, L::Float64)
    return dx - round(dx / L) * L
end

@inline function _wrap_coord64(x::Float64, L::Float64)
    return x - round(x / L) * L
end

@inline function _mic_inv(dx::P, L::P, invL::P) where {P<:AbstractFloat}
    return fma(-round(dx * invL), L, dx)
end

@inline function _mic3(v::SVector{3,Float64}, box::NTuple{3,Float64})
    return SVector{3,Float64}(
        _mic64(v[1], box[1]),
        _mic64(v[2], box[2]),
        _mic64(v[3], box[3]),
    )
end

@inline function _mic3_inv(v::SVector{3,P}, box::NTuple{3,P}, inv_box::NTuple{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(
        _mic_inv(v[1], box[1], inv_box[1]),
        _mic_inv(v[2], box[2], inv_box[2]),
        _mic_inv(v[3], box[3], inv_box[3]),
    )
end

@inline function _load_inv_box(L::NTuple{3,P}) where {P<:AbstractFloat}
    sinv = CuStaticSharedArray(P, 3)
    tid = threadIdx().x
    @inbounds if blockDim().x >= Int32(3)
        tid == Int32(1) && (sinv[1] = inv(L[1]))
        tid == Int32(2) && (sinv[2] = inv(L[2]))
        tid == Int32(3) && (sinv[3] = inv(L[3]))
    elseif tid == Int32(1)
        sinv[1] = inv(L[1]); sinv[2] = inv(L[2]); sinv[3] = inv(L[3])
    end
    sync_threads()
    return @inbounds (sinv[1], sinv[2], sinv[3])
end

@inline function _cc_latch!(latch_cfg)
    state, err_idx, err_code = latch_cfg
    @inbounds state[err_idx] == Int64(0) && (state[err_idx] = err_code)
    return nothing
end

@inline function _load3(rx::AbstractVector{T}, ry::AbstractVector{T}, rz::AbstractVector{T}, j::Int32) where {T}
    return SVector{3,Float64}(Float64(rx[j]), Float64(ry[j]), Float64(rz[j]))
end

@inline function _load3p(::Type{P}, rx::AbstractVector{T}, ry::AbstractVector{T}, rz::AbstractVector{T}, j::Int32) where {P<:AbstractFloat,T}
    return SVector{3,P}(P(rx[j]), P(ry[j]), P(rz[j]))
end

@inline function _det_well_conditioned(det::Float64, scale2::Float64)
    return isfinite(det) && isfinite(scale2) && scale2 >= 0.0 &&
           ((scale2 > 1e-250 && scale2 < 1e250) ? (det * det > 1e-28 * scale2) : (abs(det) > 1e-14 * Base.sqrt_llvm(scale2 >= 0.0 ? scale2 : 0.0)))
end

@inline function _det_well_conditioned(det::Float32, scale2::Float32)
    return isfinite(det) && isfinite(scale2) && scale2 >= 0.0f0 &&
           ((scale2 > 1f-30 && scale2 < 1f30) ? (det * det > 1f-12 * scale2) : (abs(det) > 1f-6 * Base.sqrt_llvm(scale2 >= 0.0f0 ? scale2 : 0.0f0)))
end

@inline function _solve2(a11::P, a12::P, a21::P, a22::P,
                         r1::P, r2::P) where {P<:AbstractFloat}
    det = fma(a11, a22, -(a12 * a21))
    scale2 = fma(a11, a11, a12 * a12) * fma(a21, a21, a22 * a22)
    ok = _det_well_conditioned(det, scale2)
    ok || return zero(P), zero(P), false
    invdet = inv(det)
    x1 = fma(a22, r1, -(a12 * r2)) * invdet
    x2 = fma(a11, r2, -(a21 * r1)) * invdet
    return x1, x2, isfinite(x1) && isfinite(x2)
end

@inline function _solve3(r1::SVector{3,P}, r2::SVector{3,P},
                         r3::SVector{3,P}, rhs::SVector{3,P}) where {P<:AbstractFloat}
    c1 = SVector{3,P}(r1[1], r2[1], r3[1])
    c2 = SVector{3,P}(r1[2], r2[2], r3[2])
    c3 = SVector{3,P}(r1[3], r2[3], r3[3])
    c23 = _cross3(c2, c3)
    det = _dot3(c1, c23)
    scale2 = _dot3(r1, r1) * _dot3(r2, r2) * _dot3(r3, r3)
    ok = _det_well_conditioned(det, scale2)
    ok || return SVector{3,P}(zero(P), zero(P), zero(P)), false
    invdet = inv(det)
    x1 = _dot3(rhs, c23) * invdet
    x2 = _dot3(rhs, _cross3(c3, c1)) * invdet
    x3 = _dot3(rhs, _cross3(c1, c2)) * invdet
    return SVector{3,P}(x1, x2, x3), isfinite(x1) && isfinite(x2) && isfinite(x3)
end

@inline function _solve4(r1::SVector{4,P}, r2::SVector{4,P},
                         r3::SVector{4,P}, r4::SVector{4,P},
                         rhs::SVector{4,P}) where {P<:AbstractFloat}
    s0 = r1[1] * r2[2] - r2[1] * r1[2]
    s1 = r1[1] * r2[3] - r2[1] * r1[3]
    s2 = r1[1] * r2[4] - r2[1] * r1[4]
    s3 = r1[2] * r2[3] - r2[2] * r1[3]
    s4 = r1[2] * r2[4] - r2[2] * r1[4]
    s5 = r1[3] * r2[4] - r2[3] * r1[4]

    c5 = r3[3] * r4[4] - r4[3] * r3[4]
    c4 = r3[2] * r4[4] - r4[2] * r3[4]
    c3 = r3[2] * r4[3] - r4[2] * r3[3]
    c2 = r3[1] * r4[4] - r4[1] * r3[4]
    c1 = r3[1] * r4[3] - r4[1] * r3[3]
    c0 = r3[1] * r4[2] - r4[1] * r3[2]

    det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    n1 = r1[1]*r1[1] + r1[2]*r1[2] + r1[3]*r1[3] + r1[4]*r1[4]
    n2 = r2[1]*r2[1] + r2[2]*r2[2] + r2[3]*r2[3] + r2[4]*r2[4]
    n3 = r3[1]*r3[1] + r3[2]*r3[2] + r3[3]*r3[3] + r3[4]*r3[4]
    n4 = r4[1]*r4[1] + r4[2]*r4[2] + r4[3]*r4[3] + r4[4]*r4[4]
    scale2 = n1 * n2 * n3 * n4
    ok = _det_well_conditioned(det, scale2)
    ok || return SVector{4,P}(zero(P), zero(P), zero(P), zero(P)), false

    invdet = inv(det)
    x1 = (( r2[2]*c5 - r2[3]*c4 + r2[4]*c3) * rhs[1] +
          (-r1[2]*c5 + r1[3]*c4 - r1[4]*c3) * rhs[2] +
          ( r4[2]*s5 - r4[3]*s4 + r4[4]*s3) * rhs[3] +
          (-r3[2]*s5 + r3[3]*s4 - r3[4]*s3) * rhs[4]) * invdet
    x2 = ((-r2[1]*c5 + r2[3]*c2 - r2[4]*c1) * rhs[1] +
          ( r1[1]*c5 - r1[3]*c2 + r1[4]*c1) * rhs[2] +
          (-r4[1]*s5 + r4[3]*s2 - r4[4]*s1) * rhs[3] +
          ( r3[1]*s5 - r3[3]*s2 + r3[4]*s1) * rhs[4]) * invdet
    x3 = (( r2[1]*c4 - r2[2]*c2 + r2[4]*c0) * rhs[1] +
          (-r1[1]*c4 + r1[2]*c2 - r1[4]*c0) * rhs[2] +
          ( r4[1]*s4 - r4[2]*s2 + r4[4]*s0) * rhs[3] +
          (-r3[1]*s4 + r3[2]*s2 - r3[4]*s0) * rhs[4]) * invdet
    x4 = ((-r2[1]*c3 + r2[2]*c1 - r2[3]*c0) * rhs[1] +
          ( r1[1]*c3 - r1[2]*c1 + r1[3]*c0) * rhs[2] +
          (-r4[1]*s3 + r4[2]*s1 - r4[3]*s0) * rhs[3] +
          ( r3[1]*s3 - r3[2]*s1 + r3[3]*s0) * rhs[4]) * invdet
    return SVector{4,P}(x1, x2, x3, x4),
           isfinite(x1) && isfinite(x2) && isfinite(x3) && isfinite(x4)
end
