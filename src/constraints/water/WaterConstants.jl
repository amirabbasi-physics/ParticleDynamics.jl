# Geometry/mass constants, local PBC frames, scale-invariant SETTLE thresholds,
# and workspace settle-mode dispatch helpers for three-site rigid waters.
# Atom order is (O, H1, H2); edge order is (O-H1, O-H2, H1-H2).

abstract type AbstractWaterWorkspace{T} end

@inline effective_settle_mode(ws::AbstractWaterWorkspace{T}) where {T} = T === Float64 ? :f64 : ws.settle_mode
@inline function effective_settle_mode(ws::AbstractWaterWorkspace{T}, ::Type{Tf}) where {T,Tf}
    if T === Float64
        Tf === Float64 && return :f64
        return ws.settle_mode === :f64 ? :f64 : :df64
    end
    return ws.settle_mode
end
@inline effective_settle_mode(::Type{T}) where {T} = T === Float64 ? :f64 : :df64
@inline effective_settle_mode(::Type{T}, ::Type{Tf}) where {T,Tf} = (T === Float64 && Tf === Float64) ? :f64 : :df64
@inline use_settle_f64(ws::AbstractWaterWorkspace) = ws.settle_mode === :f64

@inline _edges(x::NTuple{3,SVector{3,T}}) where {T} =
    (x[1] - x[2], x[1] - x[3], x[2] - x[3])

@inline _dot3(a::SVector{3,T}, b::SVector{3,T}) where {T} =
    a[1]*b[1] + a[2]*b[2] + a[3]*b[3]

# StaticArrays.cross includes a dynamic size-error path that GPUCompiler
# cannot lower in a device kernel. These operands are always SVector{3}.
@inline function _cross3(a::SVector{3,T}, b::SVector{3,T}) where {T}
    return SVector{3,T}(a[2]*b[3] - a[3]*b[2],
                        a[3]*b[1] - a[1]*b[3],
                        a[1]*b[2] - a[2]*b[1])
end

@inline _image(v::SVector{3,T}, box::NTuple{3,T}) where {T} =
    SVector{3,T}(v[1] - round(v[1] / box[1]) * box[1],
                 v[2] - round(v[2] / box[2]) * box[2],
                 v[3] - round(v[3] / box[3]) * box[3])

# Relative coordinates near the oxygen avoid subtracting two large absolute
# coordinates during iteration and handle molecules split across the PBC.
@inline _image_inv(v::SVector{3,T}, box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T} =
    SVector{3,T}(v[1] - round(v[1] * inv_box[1]) * box[1],
                 v[2] - round(v[2] * inv_box[2]) * box[2],
                 v[3] - round(v[3] * inv_box[3]) * box[3])

@inline function local_water(x::NTuple{3,SVector{3,T}}, origin::SVector{3,T},
                             box::NTuple{3,T}) where {T}
    return (_image(x[1] - origin, box), _image(x[2] - origin, box),
            _image(x[3] - origin, box))
end

@inline function local_water_inv(x::NTuple{3,SVector{3,T}}, origin::SVector{3,T},
                                 box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T}
    return (_image_inv(x[1] - origin, box, inv_box),
            _image_inv(x[2] - origin, box, inv_box),
            _image_inv(x[3] - origin, box, inv_box))
end

@inline function local_water_origin1_inv(x::NTuple{3,SVector{3,T}},
                                         box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T}
    o = x[1]
    return (SVector{3,T}(zero(T), zero(T), zero(T)),
            _image_inv(x[2] - o, box, inv_box),
            _image_inv(x[3] - o, box, inv_box))
end

@inline _sv64(v::SVector{3,T}) where {T} = SVector{3,Float64}(Float64(v[1]), Float64(v[2]), Float64(v[3]))
@inline _w3_64(x::NTuple{3,SVector{3,T}}) where {T} = (_sv64(x[1]), _sv64(x[2]), _sv64(x[3]))
@inline _t3_64(t::NTuple{3,T}) where {T} = (Float64(t[1]), Float64(t[2]), Float64(t[3]))

# Exact 53-bit IEEE Float64 rsqrt and inv seeded from Float32 hardware SFU + 2 Newton steps.
# Pure Julia (identical on CPU and GPU); avoids ~30-op software FP64 div/sqrt on SM 86.
@inline function _fast_rsqrt64(x::Float64)
    if !(1e-35 < x < 1e35)
        return inv(sqrt(x))
    end
    y = Float64(inv(sqrt(Float32(x))))
    h = 0.5 * x
    y = y * muladd(-h, y * y, 1.5)
    y = y * muladd(-h, y * y, 1.5)
    return y
end

@inline function _fast_inv64(x::Float64)
    ax = abs(x)
    if !(1e-35 < ax < 1e35)
        return inv(x)
    end
    y = Float64(inv(Float32(x)))
    y = y * muladd(-x, y, 2.0)
    y = y * muladd(-x, y, 2.0)
    return y
end

# Fast 24-bit IEEE Float32 inverse square root via hardware SFU rsqrt.approx + 1 Newton step.
@inline _rsqrt_approx_f32(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline function _rsqrt_f32_nr(x::Float32)
    y = _rsqrt_approx_f32(x)
    return y * fma(-0.5f0 * x, y * y, 1.5f0)
end

struct SettleConsts
    rc::Float64
    inv_2rc::Float64
    h::Float64
    symmetric_geom::Bool
    uniform_mass::Bool
    fA::Float64
    fB::Float64
    ra::Float64
    inv_ra::Float64
    rb::Float64
    half_mA::Float64
    half_mB::Float64
    # Exact symmetric 3×3 RATTLE mass-metric inverse M = A⁻¹ for uniform rigid waters:
    # λ1 = rm11*r1 + rm12*r2 + rm13*r3, λ2 = rm12*r1 + rm11*r2 + rm13*r3,
    # λ3 = rm13*(r1 + r2) + rm33*r3.
    rm11::Float64
    rm12::Float64
    rm13::Float64
    rm33::Float64
end

function make_settle_consts(lengths2_f64::NTuple{3,Float64}, atoms::AbstractVector{NTuple{3,Int32}}, masses)
    rc = 0.5 * sqrt(lengths2_f64[3])
    h2 = lengths2_f64[1] - rc * rc
    sym_geom = (abs(lengths2_f64[1] - lengths2_f64[2]) <= 1e-12 * max(lengths2_f64[1], lengths2_f64[2])) &&
               (h2 > 0.0) && (rc > 0.0)
    h = sym_geom ? sqrt(h2) : 0.0
    inv_2rc = sym_geom ? inv(2.0 * rc) : 0.0
    if sym_geom && !isempty(atoms)
        mO0 = Float64(masses[atoms[1][1]])
        mH0 = Float64(masses[atoms[1][2]])
        mH1 = Float64(masses[atoms[1][3]])
        unif = (abs(mH1 - mH0) <= 1e-12 * max(mH0, mH1)) && (mO0 > 0.0) && (mH0 > 0.0)
        if unif
            for t in atoms
                if Float64(masses[t[1]]) != mO0 || Float64(masses[t[2]]) != mH0 || Float64(masses[t[3]]) != mH0
                    unif = false
                    break
                end
            end
        end
        if unif
            invM = inv(mO0 + 2.0 * mH0)
            fA = mO0 * invM
            fB = mH0 * invM
            ra = 2.0 * fB * h
            inv_ra = inv(ra)
            rb = fA * h
            wO = inv(mO0); wH = inv(mH0)
            Loh2 = lengths2_f64[1]; Lhh2 = lengths2_f64[3]
            p_r = (wO + wH) * Loh2
            q_r = wO * (Loh2 - 0.5 * Lhh2)
            s_r = 0.5 * wH * Lhh2
            t_r = 2.0 * wH * Lhh2
            Dsym = (p_r + q_r) * t_r - 2.0 * s_r * s_r
            rm11 = 0.5 * (t_r / Dsym + inv(p_r - q_r))
            rm12 = 0.5 * (t_r / Dsym - inv(p_r - q_r))
            rm13 = -s_r / Dsym
            rm33 = (p_r + q_r) / Dsym
            return SettleConsts(rc, inv_2rc, h, true, true, fA, fB, ra, inv_ra, rb, 0.5 * mO0, 0.5 * mH0,
                                rm11, rm12, rm13, rm33)
        end
    end
    return SettleConsts(rc, inv_2rc, h, sym_geom, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0)
end

struct SettleDF64
    rc::FloatFloat
    inv_2rc::FloatFloat
    fA::FloatFloat
    fB::FloatFloat
    ra::FloatFloat
    inv_ra::FloatFloat
    rb::FloatFloat
    rm11::FloatFloat
    rm12::FloatFloat
    rm13::FloatFloat
    rm33::FloatFloat
    wO::FloatFloat
    wH::FloatFloat
    half_mO::Float32
    half_mH::Float32
end

function make_settle_df64(sc::SettleConsts)
    wO = sc.uniform_mass ? inv(2.0 * sc.half_mA) : 0.0
    wH = sc.uniform_mass ? inv(2.0 * sc.half_mB) : 0.0
    return SettleDF64(
        FloatFloat(sc.rc), FloatFloat(sc.inv_2rc),
        FloatFloat(sc.fA), FloatFloat(sc.fB),
        FloatFloat(sc.ra), FloatFloat(sc.inv_ra), FloatFloat(sc.rb),
        FloatFloat(sc.rm11), FloatFloat(sc.rm12), FloatFloat(sc.rm13), FloatFloat(sc.rm33),
        FloatFloat(wO), FloatFloat(wH),
        Float32(sc.half_mA), Float32(sc.half_mB),
    )
end

@inline function _mic_ff(a::Float32, b::Float32, L::Float32, invL::Float32)
    d = two_diff(a, b)
    k = round(d.hi * invL)
    return d - two_prod(k, L)
end

@inline function _sv_ff(v::SVector{3,Float32})
    return SVector{3,FloatFloat}(FloatFloat(v[1], 0.0f0), FloatFloat(v[2], 0.0f0), FloatFloat(v[3], 0.0f0))
end

@inline function _sv_ff(v::SVector{3,Float64})
    return SVector{3,FloatFloat}(FloatFloat(v[1]), FloatFloat(v[2]), FloatFloat(v[3]))
end

@inline function _sv_f64(v::SVector{3,FloatFloat})
    return SVector{3,Float64}(Float64(v[1]), Float64(v[2]), Float64(v[3]))
end

@inline function _sv_f32(v::SVector{3,FloatFloat})
    return SVector{3,Float32}(Float32(v[1]), Float32(v[2]), Float32(v[3]))
end

# Scale-invariant degeneracy thresholds for scalar SETTLE (Float64 / Float32).
@inline function _settle_thresholds(::Type{T}, rc::T, h::T, ra::T) where {T<:AbstractFloat}
    oh2 = rc * rc + h * h
    oh4 = oh2 * oh2
    rel = T === Float64 ? T(1e-24) : T(1f-12)
    fmin = floatmin(T)
    zn2_min = max(rel * oh4, fmin)
    xn2_min = max(rel * ra * ra, fmin)
    D_min = zn2_min
    cos2_min = T === Float64 ? T(1e-12) : T(1f-6)
    return oh4, zn2_min, xn2_min, D_min, cos2_min
end

# Scale-invariant degeneracy thresholds for warp-cooperative SETTLE (`df64` / `f32`).
@inline function _settle_warp_thresholds(sc_df::SettleDF64, ::Val{DF64}) where {DF64}
    h_hi = sc_df.ra.hi + sc_df.rb.hi
    oh2_hi = sc_df.rc.hi * sc_df.rc.hi + h_hi * h_hi
    oh4_hi = oh2_hi * oh2_hi
    rel = DF64 ? 1.0f-24 : 1.0f-12
    zn2_min = max(rel * oh4_hi, floatmin(Float32))
    xn2_min = max(rel * (sc_df.ra.hi * sc_df.ra.hi), floatmin(Float32))
    return zn2_min, xn2_min
end
