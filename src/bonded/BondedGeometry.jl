# ------------------------------------------------------------------
# Bonded potential kinds and allocation-free local geometry
# ------------------------------------------------------------------
#
# Every function here takes locally unwrapped coordinates (SVector) and is
# callable on the host and inside CUDA kernels. Each returns the forces on
# the tuple's atoms, the interaction energy, and a validity flag; invalid
# geometry is reported, never clamped.

"""
    AbstractBondedKind

Open abstract supertype for K-body bonded potential kinds (`K >= 2`).
External force fields may subtype `AbstractBondedKind` and specialize
[`bonded_arity`](@ref) and [`eval_bonded_term`](@ref) (and optionally
[`bonded_can_fail`](@ref) and [`bonded_fast_coeffs`](@ref)) to participate
directly in the single-pass grouped GPU bonded kernels.
"""
abstract type AbstractBondedKind end

"""
    BondedPotential

Backward-compatible alias for [`AbstractBondedKind`](@ref).
"""
const BondedPotential = AbstractBondedKind

struct HarmonicBondKind <: AbstractBondedKind end        # (k, r0)
struct FENEBondKind <: AbstractBondedKind end            # (k, R0)
struct HarmonicAngleKind <: AbstractBondedKind end       # (k, θ0)
struct CosineSquaredAngleKind <: AbstractBondedKind end  # (k, cosθ0)
struct UreyBradleyKind <: AbstractBondedKind end         # (kθ, θ0, kr, r13_0)
struct FourierTorsionKind <: AbstractBondedKind end      # (offset, count) into (k_m, n_m, δ_m)
struct HarmonicImproperKind <: AbstractBondedKind end    # (k, χ0)
struct RyckaertBellemansKind <: AbstractBondedKind end   # (C0..C5), ψ = φ - π

arity(::HarmonicBondKind) = 2
arity(::FENEBondKind) = 2
arity(::HarmonicAngleKind) = 3
arity(::CosineSquaredAngleKind) = 3
arity(::UreyBradleyKind) = 3
arity(::FourierTorsionKind) = 4
arity(::HarmonicImproperKind) = 4
arity(::RyckaertBellemansKind) = 4

"""
    bonded_arity(::Type{K}) -> Val{A}
    bonded_arity(kind::AbstractBondedKind) -> Val{A}

Compile-time arity `Val(A)` (`A >= 2`) of bonded potential kind `kind`.
Custom kinds may specialize `bonded_arity(::Type{MyKind}) = Val(A)` or `arity(::MyKind) = A`.
"""
@inline bonded_arity(::Type{HarmonicBondKind}) = Val(2)
@inline bonded_arity(::Type{FENEBondKind}) = Val(2)
@inline bonded_arity(::Type{HarmonicAngleKind}) = Val(3)
@inline bonded_arity(::Type{CosineSquaredAngleKind}) = Val(3)
@inline bonded_arity(::Type{UreyBradleyKind}) = Val(3)
@inline bonded_arity(::Type{FourierTorsionKind}) = Val(4)
@inline bonded_arity(::Type{HarmonicImproperKind}) = Val(4)
@inline bonded_arity(::Type{RyckaertBellemansKind}) = Val(4)
@inline bonded_arity(::Type{K}) where {K<:AbstractBondedKind} = Val(arity(K()))
@inline bonded_arity(k::AbstractBondedKind) = bonded_arity(typeof(k))

@inline _arity_int(::Val{K}) where {K} = K

"""
    bonded_can_fail(::Type{K}) -> Bool
    bonded_can_fail(kind::AbstractBondedKind) -> Bool

Return `true` if `kind` can report domain/stretch failures during regular MD
(default `false`; `true` for `FENEBondKind`).
"""
@inline bonded_can_fail(::Type{<:AbstractBondedKind}) = false
@inline bonded_can_fail(::Type{FENEBondKind}) = true
@inline bonded_can_fail(k::AbstractBondedKind) = bonded_can_fail(typeof(k))

"""
    bonded_fast_coeffs(kind::AbstractBondedKind, table) -> (coeffs, ptype)

Return the device coefficient storage and parameter-index array passed to
[`eval_bonded_term`](@ref) inside direct and grouped bonded kernels.
"""
@inline bonded_fast_coeffs(::AbstractBondedKind, table) = (table.fast_coeffs, table.fast_ptype)
@inline function bonded_fast_coeffs(::FourierTorsionKind, table)
    c_arg = table.fast_ptype isa CuVector{UInt32} ? table.fast_coeffs[2] : table.fast_coeffs
    return (c_arg, table.fast_ptype)
end

"""
    eval_bonded_term(kind::AbstractBondedKind, coeffs, ptype::Int32,
                     pos::NTuple{K,SVector{D,T}}, ::Val{DO_E}) -> (F, U, ok)

Evaluate one `K`-body bonded interaction on locally unwrapped coordinates `pos`
whose pairwise differences `pos[b] - pos[a]` are minimum-image displacements.
Returns `(F::NTuple{K,SVector{D,T}}, U::T, ok::Bool)` where `F` satisfies
`sum(F) == 0` and `U` is only required when `DO_E == true`.
"""
function eval_bonded_term end

# Portable inverse-square-root helper: IEEE on CPU, NVVM SFU rsqrt+NR inside CUDA kernels.
@inline _bonded_rsqrt(x::Float32) = inv(sqrt(x))
@inline _bonded_rsqrt(x::Float64) = inv(sqrt(x))
@inline _bonded_rsqrt(x::T) where {T<:AbstractFloat} = inv(sqrt(x))
CUDA.CUDACore.@device_override @inline _bonded_rsqrt(x::Float32) = _gpu_rsqrt(x)
CUDA.CUDACore.@device_override @inline _bonded_rsqrt(x::Float64) = _gpu_rsqrt(x)

@inline _ldg(x::CUDA.CuDeviceArray) = CUDA.Const(x)
@inline _ldg(x) = x

# Relative degeneracy threshold for sines of bond/plane angles.
@inline _degenerate_tol(::Type{T}) where {T<:AbstractFloat} = T(16) * eps(T)

@inline function _cross3(a::SVector{3,T}, b::SVector{3,T}) where {T}
    return SVector{3,T}(
        fma(a[2], b[3], -a[3] * b[2]),
        fma(a[3], b[1], -a[1] * b[3]),
        fma(a[1], b[2], -a[2] * b[1]),
    )
end
@inline _cross_norm(u::SVector{2,T}, v::SVector{2,T}) where {T} = abs(u[1] * v[2] - u[2] * v[1])
@inline _cross_norm(u::SVector{3,T}, v::SVector{3,T}) where {T} = norm(_cross3(u, v))

# Portable inverse-square-root helper (overridden with NVVM rsqrt+NR inside GPU kernels).
@inline _cpu_rsqrt(x::T) where {T<:AbstractFloat} = inv(sqrt(x))

# ---------------------------- pairs ----------------------------------

"""
    pair_forces(kind, c, d) -> (F1, F2, U, ok)

`d = r2 - r1` in the local image; `c` holds this interaction's coefficients.
"""
@inline function _harmonic_pair_forces(c::NTuple{2,T}, d::SVector{D,T}, rsqrt_fn) where {D,T}
    k, r0 = c
    r2 = dot(d, d)
    if !(r2 > zero(T))
        # Zero length: the direction is undefined unless r0 == 0.
        ok = r0 == zero(T)
        z = zero(d)
        return z, z, (ok ? zero(T) : T(NaN)), ok
    end
    if T === Float64
        r = sqrt(r2)
        diff = r - r0
        F2 = (-k * diff / r) * d
        return -F2, F2, T(0.5) * k * diff * diff, isfinite(r)
    end
    inv_r = rsqrt_fn(r2)
    r = r2 * inv_r
    diff = r - r0
    F2 = (-k * diff * inv_r) * d
    return -F2, F2, T(0.5) * k * diff * diff, isfinite(r)
end

@inline pair_forces(::HarmonicBondKind, c::NTuple{2,T}, d::SVector{D,T}) where {D,T} =
    _harmonic_pair_forces(c, d, _cpu_rsqrt)

@inline function _fene_pair_forces(c::NTuple{2,T}, d::SVector{D,T}, ::Val{DO_E}) where {D,T,DO_E}
    k, R0 = c
    R02 = R0 * R0
    r2 = dot(d, d)
    diff = R02 - r2
    if !(r2 < R02) || !(diff > zero(T))
        z = zero(d)
        return z, z, T(NaN), false
    end
    kR02 = -k * R02
    F2 = (kR02 / diff) * d
    U = if DO_E
        inv_R02 = inv(R02)
        lg = r2 < T(0.5) * R02 ? log1p(-r2 * inv_R02) : log(diff * inv_R02)
        T(0.5) * kR02 * lg
    else
        zero(T)
    end
    return -F2, F2, U, true
end

@inline pair_forces(::FENEBondKind, c::NTuple{2,T}, d::SVector{D,T}) where {D,T} =
    _fene_pair_forces(c, d, Val(true))

# ---------------------------- angles ---------------------------------

# Shared cosine geometry: a = ri - rj, b = rk - rj.
@inline function _angle_frame_rsqrt(a::SVector{2,T}, b::SVector{2,T}, rsqrt_fn) where {T}
    a2 = dot(a, a); b2 = dot(b, b)
    ok = a2 > zero(T) && b2 > zero(T) && isfinite(a2) && isfinite(b2)
    Ainv = ok ? rsqrt_fn(a2) : zero(T)
    Binv = ok ? rsqrt_fn(b2) : zero(T)
    u = a * Ainv; v = b * Binv
    c = clamp(dot(u, v), -one(T), one(T))
    s = abs(u[1] * v[2] - u[2] * v[1])
    inv_s = s > _degenerate_tol(T) ? inv(s) : zero(T)
    return u, v, Ainv, Binv, c, s, inv_s, ok
end

@inline function _angle_frame_rsqrt(a::SVector{3,T}, b::SVector{3,T}, rsqrt_fn) where {T}
    a2 = dot(a, a); b2 = dot(b, b)
    ok = a2 > zero(T) && b2 > zero(T) && isfinite(a2) && isfinite(b2)
    Ainv = ok ? rsqrt_fn(a2) : zero(T)
    Binv = ok ? rsqrt_fn(b2) : zero(T)
    u = a * Ainv; v = b * Binv
    c = clamp(dot(u, v), -one(T), one(T))
    w = _cross3(u, v)
    s2 = dot(w, w)
    tol = _degenerate_tol(T)
    if s2 > tol * tol
        inv_s = rsqrt_fn(s2)
        s = s2 * inv_s
    else
        s = Base.sqrt_llvm(s2)
        inv_s = zero(T)
    end
    return u, v, Ainv, Binv, c, s, inv_s, ok
end

@inline function _angle_frame(a::SVector{D,T}, b::SVector{D,T}) where {D,T}
    u, v, Ainv, Binv, c, s, _, ok = _angle_frame_rsqrt(a, b, _cpu_rsqrt)
    return u, v, Ainv, Binv, c, s, ok
end

# Forces from dU/dθ through (dU/dθ)/sinθ = g.
@inline function _angle_forces_from_g(g::T, u, v, Ainv::T, Binv::T, c::T) where {T}
    Fi = (g * Ainv) * (v - c * u)
    Fk = (g * Binv) * (u - c * v)
    return Fi, -Fi - Fk, Fk
end

# Forces from dU/dc (no division by sinθ).
@inline function _angle_forces_from_dUdc(dUdc::T, u, v, Ainv::T, Binv::T, c::T) where {T}
    Fi = (-dUdc * Ainv) * (v - c * u)
    Fk = (-dUdc * Binv) * (u - c * v)
    return Fi, -Fi - Fk, Fk
end

# x / sin(x) for small |x|, reusing already-computed `inv_s = 1/sin(θ) = 1/sin(π-θ)` for |x| >= 1e-4
# (eliminates libdevice `sin` and its 28-byte `.local` trig-reduction slowpath from GPU kernels).
@inline _x_over_sin_invs(x::T, inv_s::T) where {T} =
    abs(x) < T(1e-4) ? fma(x * x, inv(T(6)), one(T)) : x * inv_s

# (dU/dθ)/sinθ for k(θ-θ0)²/2. θ0 exactly π (linear chains) or 0 has a finite
# limit at the collinear geometry; any other θ0 is singular there.
@inline function _harmonic_angle_g(k::T, θ0::T, θ::T, s::T, inv_s::T) where {T}
    if θ0 == T(π)
        return -k * _x_over_sin_invs(T(π) - θ, inv_s), true
    elseif θ0 == zero(T)
        return k * _x_over_sin_invs(θ, inv_s), true
    end
    ok = s > _degenerate_tol(T)
    return (ok ? k * (θ - θ0) * inv_s : T(NaN)), ok
end

@inline function _harmonic_angle_forces_rsqrt(c::NTuple{2,T}, a::SVector{D,T}, b::SVector{D,T}, rsqrt_fn) where {D,T}
    k, θ0 = c
    u, v, Ainv, Binv, cθ, s, inv_s, ok = _angle_frame_rsqrt(a, b, rsqrt_fn)
    θ = atan(s, cθ)
    g, okg = _harmonic_angle_g(k, θ0, θ, s, inv_s)
    Fi, Fj, Fk = _angle_forces_from_g(g, u, v, Ainv, Binv, cθ)
    dθ = θ - θ0
    return Fi, Fj, Fk, T(0.5) * k * dθ * dθ, ok & okg
end

"""
    angle_forces(kind, c, a, b) -> (Fi, Fj, Fk, U, ok)

`a = ri - rj`, `b = rk - rj` (vertex j) in the local image.
"""
@inline angle_forces(::HarmonicAngleKind, c::NTuple{2,T}, a::SVector{D,T}, b::SVector{D,T}) where {D,T} =
    _harmonic_angle_forces_rsqrt(c, a, b, _cpu_rsqrt)

@inline function _cosine_angle_forces_rsqrt(c::NTuple{2,T}, a::SVector{D,T}, b::SVector{D,T}, rsqrt_fn) where {D,T}
    k, c0 = c
    u, v, Ainv, Binv, cθ, _, _, ok = _angle_frame_rsqrt(a, b, rsqrt_fn)
    dc = cθ - c0
    Fi, Fj, Fk = _angle_forces_from_dUdc(k * dc, u, v, Ainv, Binv, cθ)
    return Fi, Fj, Fk, T(0.5) * k * dc * dc, ok
end

@inline angle_forces(::CosineSquaredAngleKind, c::NTuple{2,T}, a::SVector{D,T}, b::SVector{D,T}) where {D,T} =
    _cosine_angle_forces_rsqrt(c, a, b, _cpu_rsqrt)

@inline function _urey_bradley_forces_rsqrt(c::NTuple{4,T}, a::SVector{D,T}, b::SVector{D,T}, rsqrt_fn) where {D,T}
    kθ, θ0, kr, r130 = c
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt((kθ, θ0), a, b, rsqrt_fn)
    # 1–3 distance term on i and k: d = rk - ri = b - a.
    Fa, Fb, Ur, okr = _harmonic_pair_forces((kr, r130), b - a, rsqrt_fn)
    return Fi + Fa, Fj, Fk + Fb, U + Ur, ok & okr
end

@inline angle_forces(::UreyBradleyKind, c::NTuple{4,T}, a::SVector{D,T}, b::SVector{D,T}) where {D,T} =
    _urey_bradley_forces_rsqrt(c, a, b, _cpu_rsqrt)

# ---------------------------- torsions --------------------------------

# Blondel & Karplus (1996) 2-cross-product dihedral geometry.
# Computes n1 = b1×b2, n2 = b2×b3, |b2|, 1/|b2|², 1/|n1|, 1/|n2|, x = n1·n2, y = |b2|(n1·b3).
@inline function _torsion_bk_geom(b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}, rsqrt_fn) where {T}
    n1 = _cross3(b1, b2)
    n2 = _cross3(b2, b3)
    b2sq = dot(b2, b2)
    n1sq = dot(n1, n1)
    n2sq = dot(n2, n2)
    tol = _degenerate_tol(T)^2
    ok = b2sq > zero(T) &&
         n1sq > tol * dot(b1, b1) * b2sq &&
         n2sq > tol * dot(b3, b3) * b2sq &&
         isfinite(n1sq) && isfinite(n2sq)
    if !ok
        z = zero(b1)
        return n1, n2, zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), false
    end
    inv_b2n = rsqrt_fn(b2sq)
    b2n = b2sq * inv_b2n
    inv_b2sq = inv_b2n * inv_b2n
    inv_n1 = rsqrt_fn(n1sq)
    inv_n2 = rsqrt_fn(n2sq)
    x = dot(n1, n2)
    y = b2n * dot(n1, b3)
    return n1, n2, b2n, inv_b2sq, inv_n1, inv_n2, x, y, true
end

# Blondel-Karplus atomic forces from scalar torque s = -dU/dφ using pre-inverted |n1|⁻², |n2|⁻².
@inline function _torsion_bk_forces_invsq(s::T, b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T},
                                          n1::SVector{3,T}, n2::SVector{3,T},
                                          b2n::T, inv_b2sq::T, inv_n1sq::T, inv_n2sq::T) where {T}
    F1 = ((-s * b2n) * inv_n1sq) * n1
    F4 = (( s * b2n) * inv_n2sq) * n2
    p1 = dot(b1, b2) * inv_b2sq
    p3 = dot(b3, b2) * inv_b2sq
    dF = p1 * F1 - p3 * F4
    F2 = -F1 - dF
    F3 = -F4 + dF
    return F1, F2, F3, F4
end

@inline function _torsion_bk_forces(s::T, b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T},
                                    n1::SVector{3,T}, n2::SVector{3,T},
                                    b2n::T, inv_b2sq::T, inv_n1::T, inv_n2::T) where {T}
    return _torsion_bk_forces_invsq(s, b1, b2, b3, n1, n2, b2n, inv_b2sq, inv_n1 * inv_n1, inv_n2 * inv_n2)
end

# Blondel-Karplus geometry variant for `HarmonicImproperKind`: computes inv(n1sq), inv(n2sq) directly
# (skipping two unnecessary rsqrt calls) and rotates (x, y) by precomputed (cos χ0, sin χ0) for a single atan2.
@inline function _improper_forces_cs_rsqrt(k::T, c0::T, s0::T,
                                           b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T},
                                           rsqrt_fn) where {T}
    n1 = _cross3(b1, b2)
    n2 = _cross3(b2, b3)
    b2sq = dot(b2, b2)
    n1sq = dot(n1, n1)
    n2sq = dot(n2, n2)
    tol = _degenerate_tol(T)^2
    ok = b2sq > zero(T) &&
         n1sq > tol * dot(b1, b1) * b2sq &&
         n2sq > tol * dot(b3, b3) * b2sq &&
         isfinite(n1sq) && isfinite(n2sq)
    if !ok
        z = zero(b1)
        return z, z, z, z, zero(T), false
    end
    inv_b2n = rsqrt_fn(b2sq)
    b2n = b2sq * inv_b2n
    inv_b2sq = inv_b2n * inv_b2n
    x = dot(n1, n2)
    y = b2n * dot(n1, b3)
    xp = fma(x, c0, y * s0)
    yp = fma(y, c0, -(x * s0))
    d = atan(yp, xp)
    U = T(0.5) * k * d * d
    F1, F2, F3, F4 = _torsion_bk_forces_invsq(-(k * d), b1, b2, b3, n1, n2, b2n, inv_b2sq, inv(n1sq), inv(n2sq))
    return F1, F2, F3, F4, U, true
end

"""
    torsion_angle_gradient(b1, b2, b3) -> (φ, G1, G2, G3, G4, ok)

Signed dihedral `φ = atan2(h·(n1×n2), n1·n2)` with `n1 = b1×b2`,
`n2 = b2×b3`, `h = b2/|b2|`, and its gradients `∂φ/∂r_a`.
"""
@inline function torsion_angle_gradient(b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}) where {T}
    n1, n2, b2n, inv_b2sq, inv_n1, inv_n2, x, y, ok = _torsion_bk_geom(b1, b2, b3, _cpu_rsqrt)
    if !ok
        z = zero(b1)
        return zero(T), z, z, z, z, false
    end
    φ = atan(y, x)
    G1, G2, G3, G4 = _torsion_bk_forces(one(T), b1, b2, b3, n1, n2, b2n, inv_b2sq, inv_n1, inv_n2)
    return φ, G1, G2, G3, G4, true
end

# dU/dφ and U for each torsion-style kind.
@inline function _torsion_energy(::HarmonicImproperKind, c::NTuple{2,T}, φ::T) where {T}
    k, χ0 = c
    d = atan(sin(φ - χ0), cos(φ - χ0))
    return T(0.5) * k * d * d, k * d
end

@inline function _rb_energy_cs(c::NTuple{6,T}, c1::T, s1::T) where {T}
    # U = Σ Cn cos(ψ)^n with ψ = φ - π, so cosψ = -cosφ = -c1, dcosψ/dφ = sinφ = s1.
    cψ = -c1
    U = c[6]; dUdc = zero(T)
    for n in 5:-1:1
        dUdc = muladd(dUdc, cψ, U)
        U = muladd(U, cψ, c[n])
    end
    return U, dUdc * s1
end

@inline function _torsion_energy(::RyckaertBellemansKind, c::NTuple{6,T}, φ::T) where {T}
    return _rb_energy_cs(c, cos(φ), sin(φ))
end

@inline function _torsion_forces_rsqrt(::HarmonicImproperKind, c::NTuple{2,T},
                                       b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}, rsqrt_fn) where {T}
    s0, c0 = sincos(c[2])
    return _improper_forces_cs_rsqrt(c[1], c0, s0, b1, b2, b3, rsqrt_fn)
end

@inline function _torsion_forces_rsqrt(::RyckaertBellemansKind, c::NTuple{6,T},
                                       b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}, rsqrt_fn) where {T}
    n1, n2, b2n, inv_b2sq, inv_n1, inv_n2, x, y, ok = _torsion_bk_geom(b1, b2, b3, rsqrt_fn)
    if !ok
        z = zero(b1)
        return z, z, z, z, zero(T), false
    end
    invR = inv_n1 * inv_n2
    c1 = clamp(x * invR, -one(T), one(T))
    s1 = clamp(y * invR, -one(T), one(T))
    U, dUdφ = _rb_energy_cs(c, c1, s1)
    F1, F2, F3, F4 = _torsion_bk_forces(-dUdφ, b1, b2, b3, n1, n2, b2n, inv_b2sq, inv_n1, inv_n2)
    return F1, F2, F3, F4, U, true
end

"""
    torsion_forces(kind, c, b1, b2, b3) -> (F1, F2, F3, F4, U, ok)
"""
@inline torsion_forces(kind::Union{HarmonicImproperKind,RyckaertBellemansKind}, c,
                       b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}) where {T} =
    _torsion_forces_rsqrt(kind, c, b1, b2, b3, _cpu_rsqrt)

# Fourier sum over this interaction's terms; `kf, nf, δf` are indexable (general fallback).
@inline function _fourier_torsion_forces_rsqrt(kf, nf, δf, first::Int, count::Int,
                                               b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}, rsqrt_fn) where {T}
    n1, n2, b2n, inv_b2sq, inv_n1, inv_n2, x, y, ok = _torsion_bk_geom(b1, b2, b3, rsqrt_fn)
    if !ok
        z = zero(b1)
        return z, z, z, z, zero(T), false
    end
    φ = atan(y, x)
    U = zero(T); dUdφ = zero(T)
    @inbounds for m in first:(first + count - 1)
        km = kf[m]; nm = nf[m]; δm = δf[m]
        arg = nm * φ - δm
        sn, cn = sincos(arg)
        U += km * (one(T) + cn)
        dUdφ -= km * nm * sn
    end
    F1, F2, F3, F4 = _torsion_bk_forces(-dUdφ, b1, b2, b3, n1, n2, b2n, inv_b2sq, inv_n1, inv_n2)
    return F1, F2, F3, F4, U, true
end

@inline fourier_torsion_forces(kf, nf, δf, first::Int, count::Int,
                               b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T}) where {T} =
    _fourier_torsion_forces_rsqrt(kf, nf, δf, first, count, b1, b2, b3, _cpu_rsqrt)

# Exact Chebyshev Fourier torsion evaluation: zero `atan2`, zero `sin`, zero `cos`.
# `terms[m]` holds `(k*cos(δ), k*sin(δ), k, T(n))` sorted ascending by integer `n >= 0`.
@inline function fourier_torsion_chebyshev_forces(terms, first::Int, count::Int,
                                                  b1::SVector{3,T}, b2::SVector{3,T}, b3::SVector{3,T},
                                                  rsqrt_fn) where {T}
    n1, n2, b2n, inv_b2sq, inv_n1, inv_n2, x, y, ok = _torsion_bk_geom(b1, b2, b3, rsqrt_fn)
    if !ok
        z = zero(b1)
        return z, z, z, z, zero(T), false
    end
    invR = inv_n1 * inv_n2
    c1 = clamp(x * invR, -one(T), one(T))
    s1 = clamp(y * invR, -one(T), one(T))
    two_c1 = T(2) * c1
    c_prev = one(T); c_cur = c1
    s_prev = zero(T); s_cur = s1
    cur_n = Int32(1)
    U = zero(T); s_neg_dU = zero(T)
    @inbounds for m in first:(first + count - 1)
        t4 = terms[m]
        kc = t4[1].value; ks = t4[2].value; km = t4[3].value; nm_f = t4[4].value
        nm = unsafe_trunc(Int32, nm_f)
        if nm == Int32(0)
            U += km + kc
        else
            while cur_n < nm
                cn_next = fma(two_c1, c_cur, -c_prev)
                sn_next = fma(two_c1, s_cur, -s_prev)
                c_prev = c_cur; c_cur = cn_next
                s_prev = s_cur; s_cur = sn_next
                cur_n += Int32(1)
            end
            U += km + fma(kc, c_cur, ks * s_cur)
            s_neg_dU = fma(nm_f, fma(kc, s_cur, -ks * c_cur), s_neg_dU)
        end
    end
    F1, F2, F3, F4 = _torsion_bk_forces(s_neg_dU, b1, b2, b3, n1, n2, b2n, inv_b2sq, inv_n1, inv_n2)
    return F1, F2, F3, F4, U, true
end
