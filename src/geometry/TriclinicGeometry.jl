# ==============================================================================
#   Triclinic Periodic Cell Geometry (Lower-Triangular Minkowski-Reduced Frame)
# ==============================================================================
# Convention (GROMACS / OpenMM / LAMMPS standard lower-triangular row matrix):
#   a = (ax, 0,  0 )
#   b = (bx, by, 0 )
#   c = (cx, cy, cz)
#   H = [ ax  0   0  ;
#         bx  by  0  ;
#         cx  cy  cz ]
# with ax, by, cz > 0, volume V = ax * by * cz, and Minkowski shear bounds
#   |bx| <= ax/2,  |cx| <= ax/2,  |cy| <= by/2.
#
# Cartesian <-> fractional mapping (`r = s1*a + s2*b + s3*c = H^T * s`):
#   rx = ax*s1 + bx*s2 + cx*s3
#   ry =         by*s2 + cy*s3
#   rz =                 cz*s3
#   s  = H^{-T} * r
#
# Reciprocal lattice (`k · r = 2π (m · s)`):
#   k = 2π H^{-1} m = 2π [ inv_ax  0      0      ;
#                          u21     inv_by 0      ;
#                          u31     u32    inv_cz ] * m
# where:
#   u21 = -bx * inv_ax * inv_by
#   u32 = -cy * inv_by * inv_cz
#   u31 = (bx * cy - cx * by) * inv_ax * inv_by * inv_cz
#
# Device 12-element `geom_triclinic` buffer layout (100% compatible with orthorhombic `geom[1:3]`):
#   [ax, by, cz, bx, cx, cy, inv_ax, inv_by, inv_cz, u21, u31, u32]

"""
    TriclinicBox3{T<:AbstractFloat}

Lower-triangular triclinic periodic cell `H = [ax 0 0; bx by 0; cx cy cz]` with
lattice vectors `a = (ax, 0, 0)`, `b = (bx, by, 0)`, `c = (cx, cy, cz)` and
precomputed inverse-lattice entries `(inv_ax, inv_by, inv_cz, u21, u31, u32)`.
Compatible with orthorhombic `geom[1:3]` layout via the 12-element device buffer
`[ax, by, cz, bx, cx, cy, inv_ax, inv_by, inv_cz, u21, u31, u32]`.
"""
struct TriclinicBox3{T<:AbstractFloat}
    ax::T
    by::T
    cz::T
    bx::T
    cx::T
    cy::T
    inv_ax::T
    inv_by::T
    inv_cz::T
    u21::T
    u31::T
    u32::T
end

function _triclinic_inverses(::Type{T}, ax::Float64, by::Float64, cz::Float64,
                             bx::Float64, cx::Float64, cy::Float64) where {T<:AbstractFloat}
    (isfinite(ax) && isfinite(by) && isfinite(cz) && ax > 0.0 && by > 0.0 && cz > 0.0) ||
        throw(ArgumentError("TriclinicBox3 diagonal lengths (ax, by, cz) must be finite and positive; got ($ax, $by, $cz)."))
    (isfinite(bx) && isfinite(cx) && isfinite(cy)) ||
        throw(ArgumentError("TriclinicBox3 off-diagonal tilts (bx, cx, cy) must be finite; got ($bx, $cx, $cy)."))
    inv_ax = 1.0 / ax
    inv_by = 1.0 / by
    inv_cz = 1.0 / cz
    u21 = -bx * inv_ax * inv_by
    u32 = -cy * inv_by * inv_cz
    u31 = (bx * cy - cx * by) * inv_ax * inv_by * inv_cz
    return TriclinicBox3{T}(T(ax), T(by), T(cz), T(bx), T(cx), T(cy),
                            T(inv_ax), T(inv_by), T(inv_cz), T(u21), T(u31), T(u32))
end

@inline function _triclinic_from_raw(::Type{T}, ax::T, by::T, cz::T,
                                     bx::T, cx::T, cy::T) where {T<:AbstractFloat}
    inv_ax = one(T) / ax
    inv_by = one(T) / by
    inv_cz = one(T) / cz
    u21 = -bx * inv_ax * inv_by
    u32 = -cy * inv_by * inv_cz
    u31 = (bx * cy - cx * by) * inv_ax * inv_by * inv_cz
    return TriclinicBox3{T}(ax, by, cz, bx, cx, cy, inv_ax, inv_by, inv_cz, u21, u31, u32)
end

TriclinicBox3{T}(ax::Real, by::Real, cz::Real, bx::Real=0, cx::Real=0, cy::Real=0) where {T<:AbstractFloat} =
    _triclinic_inverses(T, Float64(ax), Float64(by), Float64(cz), Float64(bx), Float64(cx), Float64(cy))

function TriclinicBox3(ax::Real, by::Real, cz::Real, bx::Real=0, cx::Real=0, cy::Real=0)
    T = float(promote_type(typeof(ax), typeof(by), typeof(cz), typeof(bx), typeof(cx), typeof(cy)))
    return TriclinicBox3{T}(ax, by, cz, bx, cx, cy)
end

TriclinicBox3(box::Box3{T}) where {T<:AbstractFloat} =
    TriclinicBox3{T}(box[1], box[2], box[3], zero(T), zero(T), zero(T))

function TriclinicBox3(H::AbstractMatrix{<:Real})
    size(H) == (3, 3) || throw(DimensionMismatch("TriclinicBox3 expects a 3×3 lower-triangular matrix; got $(size(H))."))
    T = float(eltype(H))
    scale = max(abs(Float64(H[1, 1])), abs(Float64(H[2, 2])), abs(Float64(H[3, 3])), 1.0)
    tol = 1e-12 * scale
    (abs(Float64(H[1, 2])) <= tol && abs(Float64(H[1, 3])) <= tol && abs(Float64(H[2, 3])) <= tol) ||
        throw(ArgumentError("TriclinicBox3 matrix must be lower-triangular [ax 0 0; bx by 0; cx cy cz]; call minkowski_reduce(H) first for general orientations."))
    return TriclinicBox3{T}(H[1, 1], H[2, 2], H[3, 3], H[2, 1], H[3, 1], H[3, 2])
end

"""
    triclinic_box_from_lengths_angles(a, b, c, alpha, beta, gamma; T=Float64) -> TriclinicBox3{T}

Construct a lower-triangular `TriclinicBox3{T}` from edge lengths `(a, b, c)` and
inter-vector angles `(alpha, beta, gamma)` in radians (`alpha = ∠(b, c)`, `beta = ∠(a, c)`, `gamma = ∠(a, b)`).
"""
function triclinic_box_from_lengths_angles(a::Real, b::Real, c::Real,
                                           alpha::Real, beta::Real, gamma::Real;
                                           T::Type{TF}=Float64) where {TF<:AbstractFloat}
    af, bf, cf = Float64(a), Float64(b), Float64(c)
    (af > 0.0 && bf > 0.0 && cf > 0.0) || throw(ArgumentError("Box lengths must be positive."))
    ca, cb, cg = cos(Float64(alpha)), cos(Float64(beta)), cos(Float64(gamma))
    sg = sin(Float64(gamma))
    sg > 0.0 || throw(ArgumentError("Angle gamma must lie in (0, π)."))
    ax = af
    bx = bf * cg
    by = bf * sg
    cx = cf * cb
    cy = cf * (ca - cb * cg) / sg
    cz2 = cf * cf - cx * cx - cy * cy
    cz2 > 0.0 || throw(ArgumentError("Angles ($alpha, $beta, $gamma) do not form a non-degenerate 3D cell."))
    return TriclinicBox3{TF}(ax, by, sqrt(cz2), bx, cx, cy)
end

@inline triclinic_matrix(b::TriclinicBox3{T}) where {T} =
    SMatrix{3,3,T,9}(b.ax, b.bx, b.cx, zero(T), b.by, b.cy, zero(T), zero(T), b.cz)

@inline triclinic_geom_tuple(b::TriclinicBox3{T}) where {T} =
    (b.ax, b.by, b.cz, b.bx, b.cx, b.cy, b.inv_ax, b.inv_by, b.inv_cz, b.u21, b.u31, b.u32)

triclinic_geom_vector(b::TriclinicBox3{T}) where {T} =
    T[b.ax, b.by, b.cz, b.bx, b.cx, b.cy, b.inv_ax, b.inv_by, b.inv_cz, b.u21, b.u31, b.u32]

@inline is_orthorhombic(b::TriclinicBox3) = iszero(b.bx) & iszero(b.cx) & iszero(b.cy)
@inline is_orthorhombic(::Box3) = true

"""
    is_minkowski_reduced(box::TriclinicBox3; atol=1e-12) -> Bool

Check that `ax, by, cz > 0` and `|bx| <= ax/2`, `|cx| <= ax/2`, `|cy| <= by/2`.
"""
@inline function is_minkowski_reduced(b::TriclinicBox3{T}; atol::Real=T(1e-12)) where {T}
    a = T(atol)
    return (b.ax > zero(T)) & (b.by > zero(T)) & (b.cz > zero(T)) &
           (abs(b.bx) <= T(0.5) * b.ax + a) &
           (abs(b.cx) <= T(0.5) * b.ax + a) &
           (abs(b.cy) <= T(0.5) * b.by + a)
end

"""
    triclinic_box_from_geom(geom, R=...) -> TriclinicBox3{R}

Device- and host-safe loader turning a `TriclinicBox3`, a 3-tuple orthorhombic box,
or a 12-element device `geom_triclinic` buffer (or 3-element orthorhombic `geom`)
into a `TriclinicBox3{R}`.
"""
@inline function triclinic_box_from_geom(b::TriclinicBox3{T}, ::Type{R}=T) where {T<:AbstractFloat,R<:AbstractFloat}
    T === R && return b
    return TriclinicBox3{R}(R(b.ax), R(b.by), R(b.cz), R(b.bx), R(b.cx), R(b.cy),
                            R(b.inv_ax), R(b.inv_by), R(b.inv_cz), R(b.u21), R(b.u31), R(b.u32))
end

@inline function triclinic_box_from_geom(b::NTuple{3,T}, ::Type{R}=T) where {T<:AbstractFloat,R<:AbstractFloat}
    ax, by, cz = R(b[1]), R(b[2]), R(b[3])
    z = zero(R)
    return TriclinicBox3{R}(ax, by, cz, z, z, z, one(R) / ax, one(R) / by, one(R) / cz, z, z, z)
end

@inline function triclinic_box_from_geom(b::NTuple{3,<:Real}, ::Type{R}=Float64) where {R<:AbstractFloat}
    ax, by, cz = R(b[1]), R(b[2]), R(b[3])
    z = zero(R)
    return TriclinicBox3{R}(ax, by, cz, z, z, z, one(R) / ax, one(R) / by, one(R) / cz, z, z, z)
end

@inline function triclinic_box_from_geom(g::AbstractVector, ::Type{R}=eltype(g)) where {R<:AbstractFloat}
    @inbounds if length(g) >= 12
        return TriclinicBox3{R}(R(g[1]), R(g[2]), R(g[3]), R(g[4]), R(g[5]), R(g[6]),
                                R(g[7]), R(g[8]), R(g[9]), R(g[10]), R(g[11]), R(g[12]))
    elseif length(g) >= 6
        return _triclinic_from_raw(R, R(g[1]), R(g[2]), R(g[3]), R(g[4]), R(g[5]), R(g[6]))
    else
        ax, by, cz = R(g[1]), R(g[2]), R(g[3])
        z = zero(R)
        return TriclinicBox3{R}(ax, by, cz, z, z, z, one(R) / ax, one(R) / by, one(R) / cz, z, z, z)
    end
end

# ---------------- Volume & perpendicular heights ----------------

@inline triclinic_volume(b::TriclinicBox3) = b.ax * b.by * b.cz
@inline triclinic_volume(b::Box3) = b[1] * b[2] * b[3]

function triclinic_volume(H::AbstractMatrix{<:Real})
    size(H) == (3, 3) || throw(DimensionMismatch("Expected 3×3 cell matrix; got $(size(H))."))
    a1, a2, a3 = H[1, 1], H[1, 2], H[1, 3]
    b1, b2, b3 = H[2, 1], H[2, 2], H[2, 3]
    c1, c2, c3 = H[3, 1], H[3, 2], H[3, 3]
    detH = a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1)
    return abs(detH)
end

"""
    triclinic_perp_heights(box) -> (h1, h2, h3)

Perpendicular distances between opposite parallel faces of the triclinic cell
(`h_d = 1 / ||b_d|| = V / ||e_j × e_k||`). Half the minimum height `0.5 * min(h1, h2, h3)`
is the inscribed-slab cutoff limit (`2 * r_cut < min(h1, h2, h3)`).
"""
@inline function triclinic_perp_heights(b::TriclinicBox3{T}) where {T}
    h1 = one(T) / sqrt(muladd(b.inv_ax, b.inv_ax, muladd(b.u21, b.u21, b.u31 * b.u31)))
    h2 = one(T) / sqrt(muladd(b.inv_by, b.inv_by, b.u32 * b.u32))
    h3 = b.cz
    return (h1, h2, h3)
end

@inline triclinic_perp_heights(b::Box3) = b

function triclinic_perp_heights(H::AbstractMatrix{<:Real})
    size(H) == (3, 3) || throw(DimensionMismatch("Expected 3×3 cell matrix; got $(size(H))."))
    a = SVector{3}(float(H[1, 1]), float(H[1, 2]), float(H[1, 3]))
    b = SVector{3}(float(H[2, 1]), float(H[2, 2]), float(H[2, 3]))
    c = SVector{3}(float(H[3, 1]), float(H[3, 2]), float(H[3, 3]))
    bc = SVector(b[2]*c[3] - b[3]*c[2], b[3]*c[1] - b[1]*c[3], b[1]*c[2] - b[2]*c[1])
    ca = SVector(c[2]*a[3] - c[3]*a[2], c[3]*a[1] - c[1]*a[3], c[1]*a[2] - c[2]*a[1])
    ab = SVector(a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])
    V = abs(a[1]*bc[1] + a[2]*bc[2] + a[3]*bc[3])
    return (V / sqrt(bc[1]^2 + bc[2]^2 + bc[3]^2),
            V / sqrt(ca[1]^2 + ca[2]^2 + ca[3]^2),
            V / sqrt(ab[1]^2 + ab[2]^2 + ab[3]^2))
end

# ---------------- Coordinate transforms ----------------

"""
    cart_to_frac(box::TriclinicBox3, x, y, z) -> (s1, s2, s3)

Convert Cartesian coordinates `(x, y, z)` to fractional lattice coordinates `s = H^{-T} r`.
"""
@inline function cart_to_frac(b::TriclinicBox3{T}, x::T, y::T, z::T) where {T<:AbstractFloat}
    s1 = muladd(b.inv_ax, x, muladd(b.u21, y, b.u31 * z))
    s2 = muladd(b.inv_by, y, b.u32 * z)
    s3 = b.inv_cz * z
    return (s1, s2, s3)
end

@inline cart_to_frac(b::TriclinicBox3{T}, x::Real, y::Real, z::Real) where {T<:AbstractFloat} =
    cart_to_frac(b, T(x), T(y), T(z))
@inline cart_to_frac(b::TriclinicBox3{T}, r::NTuple{3,<:Real}) where {T<:AbstractFloat} =
    cart_to_frac(b, T(r[1]), T(r[2]), T(r[3]))
@inline cart_to_frac(b::TriclinicBox3{T}, r::SVector{3,<:Real}) where {T<:AbstractFloat} =
    SVector{3,T}(cart_to_frac(b, T(r[1]), T(r[2]), T(r[3])))

"""
    frac_to_cart(box::TriclinicBox3, s1, s2, s3) -> (x, y, z)

Convert fractional coordinates `(s1, s2, s3)` to Cartesian coordinates `r = s1*a + s2*b + s3*c`.
"""
@inline function frac_to_cart(b::TriclinicBox3{T}, s1::T, s2::T, s3::T) where {T<:AbstractFloat}
    x = muladd(b.ax, s1, muladd(b.bx, s2, b.cx * s3))
    y = muladd(b.by, s2, b.cy * s3)
    z = b.cz * s3
    return (x, y, z)
end

@inline frac_to_cart(b::TriclinicBox3{T}, s1::Real, s2::Real, s3::Real) where {T<:AbstractFloat} =
    frac_to_cart(b, T(s1), T(s2), T(s3))
@inline frac_to_cart(b::TriclinicBox3{T}, s::NTuple{3,<:Real}) where {T<:AbstractFloat} =
    frac_to_cart(b, T(s[1]), T(s[2]), T(s[3]))
@inline frac_to_cart(b::TriclinicBox3{T}, s::SVector{3,<:Real}) where {T<:AbstractFloat} =
    SVector{3,T}(frac_to_cart(b, T(s[1]), T(s[2]), T(s[3])))

# ---------------- Wrapping & exact minimum-image displacement ----------------

"""
    triclinic_wrap(box::TriclinicBox3, x, y, z) -> (xw, yw, zw)

Wrap `(x, y, z)` into the centered fundamental parallelepiped `s ∈ [-0.5, 0.5)^3`
by subtracting integer lattice vectors `n1*a + n2*b + n3*c`. Coordinates already
inside `[-0.5, 0.5)^3` are returned unchanged.
"""
@inline function triclinic_wrap(b::TriclinicBox3{T}, x::T, y::T, z::T) where {T<:AbstractFloat}
    s1, s2, s3 = cart_to_frac(b, x, y, z)
    n1 = floor(s1 + T(0.5))
    n2 = floor(s2 + T(0.5))
    n3 = floor(s3 + T(0.5))
    # Guard half-open boundary [-0.5, 0.5) against Float32 rounding at ±0.5
    s1w = s1 - n1; n1 = ifelse(s1w >= T(0.5), n1 + one(T), ifelse(s1w < T(-0.5), n1 - one(T), n1))
    s2w = s2 - n2; n2 = ifelse(s2w >= T(0.5), n2 + one(T), ifelse(s2w < T(-0.5), n2 - one(T), n2))
    s3w = s3 - n3; n3 = ifelse(s3w >= T(0.5), n3 + one(T), ifelse(s3w < T(-0.5), n3 - one(T), n3))
    xw = x - muladd(b.ax, n1, muladd(b.bx, n2, b.cx * n3))
    yw = y - muladd(b.by, n2, b.cy * n3)
    zw = z - b.cz * n3
    return (xw, yw, zw)
end

@inline triclinic_wrap(b::TriclinicBox3{T}, x::Real, y::Real, z::Real) where {T<:AbstractFloat} =
    triclinic_wrap(b, T(x), T(y), T(z))
@inline triclinic_wrap(b::TriclinicBox3{T}, r::NTuple{3,<:Real}) where {T<:AbstractFloat} =
    triclinic_wrap(b, T(r[1]), T(r[2]), T(r[3]))
@inline triclinic_wrap(b::TriclinicBox3{T}, r::SVector{3,<:Real}) where {T<:AbstractFloat} =
    SVector{3,T}(triclinic_wrap(b, T(r[1]), T(r[2]), T(r[3])))

@inline function _triclinic_delta_core(b::TriclinicBox3{T},
                                       dx::T, dy::T, dz::T,
                                       rx::T, ry::T, rz::T) where {T<:AbstractFloat}
    # Step 1: exact sequential back-substitution (100% exact inside r < 0.5 * min(h1, h2, h3)).
    nz = round(dz * b.inv_cz)
    dx -= nz * b.cx
    dy -= nz * b.cy
    dz -= nz * b.cz
    ny = round(dy * b.inv_by)
    dx -= ny * b.bx
    dy -= ny * b.by
    nx = round(dx * b.inv_ax)
    dx -= nx * b.ax
    dx += rx; dy += ry; dz += rz

    if !is_orthorhombic(b)
        d2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        h1, h2, h3 = triclinic_perp_heights(b)
        hmin = min(h1, min(h2, h3))
        if d2 > T(0.25) * hmin * hmin
            # Corner shell outside inscribed sphere: exact 26-neighbor Voronoi refinement.
            bx0, by0, bz0 = dx, dy, dz
            best2 = d2
            bestx, besty, bestz = dx, dy, dz
            for k3 in Int32(-1):Int32(1)
                t3 = T(k3)
                sx3 = t3 * b.cx; sy3 = t3 * b.cy; sz3 = t3 * b.cz
                for k2 in Int32(-1):Int32(1)
                    t2 = T(k2)
                    sx23 = muladd(t2, b.bx, sx3)
                    sy23 = muladd(t2, b.by, sy3)
                    for k1 in Int32(-1):Int32(1)
                        (k1 == Int32(0) && k2 == Int32(0) && k3 == Int32(0)) && continue
                        cx_ = bx0 + muladd(T(k1), b.ax, sx23)
                        cy_ = by0 + sy23
                        cz_ = bz0 + sz3
                        c2 = muladd(cx_, cx_, muladd(cy_, cy_, cz_ * cz_))
                        if c2 < best2
                            best2 = c2; bestx = cx_; besty = cy_; bestz = cz_
                        end
                    end
                end
            end
            dx, dy, dz = bestx, besty, bestz
        end
    end
    return (dx, dy, dz)
end

"""
    triclinic_delta(box::TriclinicBox3, xi, yi, zi, xj, yj, zj) -> (dx, dy, dz)
    triclinic_delta(box::TriclinicBox3, dx, dy, dz) -> (dx, dy, dz)

Minimum-image periodic displacement `r_i - r_j` in a Minkowski-reduced triclinic cell.
Uses error-free `TwoDiff` to preserve low Float32 bits across periodic boundaries,
fast O(1) sequential back-substitution inside the inscribed sphere `r <= 0.5 * min(h_d)`,
and exact Voronoi 27-shift refinement in the outer corner shell.
"""
@inline function triclinic_delta(b::TriclinicBox3{T}, xi::T, yi::T, zi::T,
                                 xj::T, yj::T, zj::T) where {T<:AbstractFloat}
    dx, rx = _two_diff(xi, xj)
    dy, ry = _two_diff(yi, yj)
    dz, rz = _two_diff(zi, zj)
    return _triclinic_delta_core(b, dx, dy, dz, rx, ry, rz)
end

@inline function triclinic_delta(b::TriclinicBox3{T}, dx::T, dy::T, dz::T) where {T<:AbstractFloat}
    z = zero(T)
    return _triclinic_delta_core(b, dx, dy, dz, z, z, z)
end

@inline triclinic_delta(b::TriclinicBox3{T}, xi::Real, yi::Real, zi::Real,
                        xj::Real, yj::Real, zj::Real) where {T<:AbstractFloat} =
    triclinic_delta(b, T(xi), T(yi), T(zi), T(xj), T(yj), T(zj))
@inline triclinic_delta(b::TriclinicBox3{T}, dx::Real, dy::Real, dz::Real) where {T<:AbstractFloat} =
    triclinic_delta(b, T(dx), T(dy), T(dz))
@inline triclinic_delta(b::TriclinicBox3{T}, ri::NTuple{3,<:Real}, rj::NTuple{3,<:Real}) where {T<:AbstractFloat} =
    triclinic_delta(b, T(ri[1]), T(ri[2]), T(ri[3]), T(rj[1]), T(rj[2]), T(rj[3]))
@inline triclinic_delta(b::TriclinicBox3{T}, ri::SVector{3,<:Real}, rj::SVector{3,<:Real}) where {T<:AbstractFloat} =
    SVector{3,T}(triclinic_delta(b, T(ri[1]), T(ri[2]), T(ri[3]), T(rj[1]), T(rj[2]), T(rj[3])))

# ---------------- Minkowski / lower-triangular shear reduction ----------------

"""
    minkowski_reduce_transform(box::TriclinicBox3) -> (box_red, U)

Unimodular lower-triangular shear reduction of `box` (`det(U) == 1`) satisfying
`|bx| <= ax/2`, `|cx| <= ax/2`, `|cy| <= by/2` while preserving `ax, by, cz`, volume,
Cartesian orientation, and exact Bravais lattice (`triclinic_matrix(box_red) ≈ U * triclinic_matrix(box)`).
"""
function minkowski_reduce_transform(b::TriclinicBox3{T}) where {T<:AbstractFloat}
    ax, by, cz = Float64(b.ax), Float64(b.by), Float64(b.cz)
    bx, cx, cy = Float64(b.bx), Float64(b.cx), Float64(b.cy)
    k_cb = round(Int, cy / by)
    cx -= k_cb * bx
    cy -= k_cb * by
    k_ca = round(Int, cx / ax)
    cx -= k_ca * ax
    k_ba = round(Int, bx / ax)
    bx -= k_ba * ax
    U = SMatrix{3,3,Int,9}(1, -k_ba, -k_ca, 0, 1, -k_cb, 0, 0, 1)
    return TriclinicBox3{T}(ax, by, cz, bx, cx, cy), U
end

"""
    minkowski_reduce(H)

Reduce a `TriclinicBox3` or arbitrary 3×3 cell matrix `H` (rows = lattice vectors `a, b, c`)
into lower-triangular Minkowski-reduced form (`ax, by, cz > 0`, `|bx| <= ax/2`, `|cx| <= ax/2`,
`|cy| <= by/2`) preserving cell volume and the exact Bravais lattice.
"""
minkowski_reduce(b::TriclinicBox3) = first(minkowski_reduce_transform(b))

function minkowski_reduce(H::AbstractMatrix{<:Real})
    size(H) == (3, 3) || throw(DimensionMismatch("minkowski_reduce expects a 3×3 matrix; got $(size(H))."))
    T = float(eltype(H))
    # Rotate rows (a, b, c) into right-handed lower-triangular positive-diagonal frame via LQ:
    a = SVector{3,Float64}(Float64(H[1, 1]), Float64(H[1, 2]), Float64(H[1, 3]))
    b = SVector{3,Float64}(Float64(H[2, 1]), Float64(H[2, 2]), Float64(H[2, 3]))
    c = SVector{3,Float64}(Float64(H[3, 1]), Float64(H[3, 2]), Float64(H[3, 3]))
    ax = sqrt(a[1]^2 + a[2]^2 + a[3]^2)
    ax > 0.0 || throw(ArgumentError("Cell vector a has zero length."))
    e1 = a / ax
    bx = b[1]*e1[1] + b[2]*e1[2] + b[3]*e1[3]
    b_perp = b - bx * e1
    by = sqrt(b_perp[1]^2 + b_perp[2]^2 + b_perp[3]^2)
    by > 0.0 || throw(ArgumentError("Cell vectors a and b are collinear."))
    e2 = b_perp / by
    e3 = SVector{3,Float64}(e1[2]*e2[3] - e1[3]*e2[2],
                            e1[3]*e2[1] - e1[1]*e2[3],
                            e1[1]*e2[2] - e1[2]*e2[1])
    cx = c[1]*e1[1] + c[2]*e1[2] + c[3]*e1[3]
    cy = c[1]*e2[1] + c[2]*e2[2] + c[3]*e2[3]
    cz = c[1]*e3[1] + c[2]*e3[2] + c[3]*e3[3]
    if cz < 0.0
        # Reflect e3 to keep positive diagonal (right-handed volume)
        cz = -cz
    end
    cz > 0.0 || throw(ArgumentError("Cell matrix H is singular (zero volume)."))
    red = minkowski_reduce(TriclinicBox3{T}(ax, by, cz, bx, cx, cy))
    return triclinic_matrix(red)
end

# ---------------- 27 triclinic shift vectors ----------------

"""
    triclinic_shift_vec(box::TriclinicBox3, k::Int32) -> (sx, sy, sz)

Division-free device decode of shift index `k ∈ 0..26` (`k = (ix + 1) + 3*(iy + 1) + 9*(iz + 1)`,
matching `ClusterPairs` convention, `k = 13` -> `(0, 0, 0)`) into `ix*a + iy*b + iz*c`.
"""
@inline function triclinic_shift_vec(b::TriclinicBox3{T}, k::Int32) where {T<:AbstractFloat}
    iz = k >= Int32(18) ? Int32(1) : (k >= Int32(9) ? Int32(0) : Int32(-1))
    rem = k - (iz + Int32(1)) * Int32(9)
    iy = rem >= Int32(6) ? Int32(1) : (rem >= Int32(3) ? Int32(0) : Int32(-1))
    ix = rem - (iy + Int32(1)) * Int32(3) - Int32(1)
    fx, fy, fz = T(ix), T(iy), T(iz)
    return (muladd(fx, b.ax, muladd(fy, b.bx, fz * b.cx)),
            muladd(fy, b.by, fz * b.cy),
            fz * b.cz)
end

"""
    triclinic_shift_vectors(box) -> NTuple{27,NTuple{3,T}}

Return all 27 periodic lattice shifts `n1*a + n2*b + n3*c` for `(n1, n2, n3) ∈ {-1, 0, +1}^3`,
ordered with `n1` fastest (`index = (n1 + 1) + 3*(n2 + 1) + 9*(n3 + 1) + 1`, index `14` is `(0, 0, 0)`).
"""
@inline function triclinic_shift_vectors(b::TriclinicBox3{T}) where {T<:AbstractFloat}
    return ntuple(k -> triclinic_shift_vec(b, Int32(k - 1)), Val(27))
end

triclinic_shift_vectors(H::AbstractMatrix{<:Real}) = triclinic_shift_vectors(TriclinicBox3(H))
triclinic_shift_vectors(b::Box3{T}) where {T<:AbstractFloat} = triclinic_shift_vectors(TriclinicBox3(b))

# ---------------- GPU SoA triclinic wrap kernel ----------------

function _wrap_pbc3_triclinic_kernel!(rx, ry, rz, box::TriclinicBox3{T}) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    @inbounds begin
        xw, yw, zw = triclinic_wrap(box, rx[i], ry[i], rz[i])
        rx[i] = xw; ry[i] = yw; rz[i] = zw
    end
    return
end

function wrap_pbc3!(rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1}, box::TriclinicBox3{T}) where {T<:AbstractFloat}
    N = length(rx)
    (length(ry) == N && length(rz) == N) || throw(DimensionMismatch("wrap_pbc3! requires length(rx) == length(ry) == length(rz)"))
    N == 0 && return nothing
    threads = min(256, N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _wrap_pbc3_triclinic_kernel!(rx, ry, rz, box)
    CUDA.@sync k(rx, ry, rz, box; threads, blocks)
    return nothing
end
