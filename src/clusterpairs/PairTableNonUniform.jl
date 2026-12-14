# =========================
#   Public Non-Uniform, Type-Pair & Multi-Channel Piecewise Cubic Tables (Float32)
# =========================
# Provides GPU-ready `LDG.128` / `LDS.128` radial lookup tables for custom & external
# short-range pair potentials and local radial basis expansions:
# - `SplitCubicTableF32`: two-zone uniform-`r²` table (fine inner core + coarse outer tail,
#   zero SFU, 1 branch, exact analytical force-energy antiderivative).
# - `WarpedCubicTableF32`: monotone coordinate warp (`LinearR2Warp`, `SqrtRWarp`,
#   `InvR2Warp(a)`, `LogR2Warp(a)`) storing `C¹` Hermite potential cubics so energy and exact
#   conservative force `f/r = -(1/r) dU/dr` come from a single 16-byte `LDG.128`.
# - `TypePairCubicTableF32`: symmetric triangular `(ti, tj)` 2D table over any radial warp.
# - `MultiChannelCubicTableF32`: evaluates `K` radial basis channels and their derivatives
#   simultaneously from one bin lookup `(k, u)` with bin-major cache-line locality.

# ---------- Monotone Radial Coordinate Warps ----------

"""Abstract monotone coordinate warp mapping `s = r²` into uniform table coordinate `w(r²)`."""
abstract type AbstractRadialWarp end

"""Uniform `r²` warp: `w(r²) = r²`, `dw/d(r²) = 1`."""
struct LinearR2Warp <: AbstractRadialWarp end

"""Uniform `r` warp: `w(r²) = √(r²) = r`, `dw/d(r²) = 1 / (2r)`."""
struct SqrtRWarp <: AbstractRadialWarp end

"""Inverse shifted `r²` warp: `w(r²) = -1 / (r² + a)` (strictly increasing on `r² > -a`), concentrating bins in steep short-range cores."""
struct InvR2Warp <: AbstractRadialWarp
    a::Float32
end
InvR2Warp(a::Real=0.0f0) = InvR2Warp(Float32(a))

"""Logarithmic shifted `r²` warp: `w(r²) = log2(r² + a)` (strictly increasing on `r² > -a`), concentrating bins logarithmically toward small `r` via single-cycle `MUFU.LG2`."""
struct LogR2Warp <: AbstractRadialWarp
    a::Float32
end
LogR2Warp(a::Real=1.0f-4) = LogR2Warp(Float32(a))

const _INV_LN2_F32 = Float32(1.0 / log(2.0))
const _INV_LN2_F64 = 1.0 / log(2.0)

# Device-inline forward warp, derivative & fused `(w, dw/dr²)` / `(w, dw/dr)` (`Float32`, single SFU)
@inline _warp_fwd(::LinearR2Warp, r2::Float32) = r2
@inline _warp_fwd(::LinearR2Warp, r2::Float32, ::Float32) = r2
@inline _warp_dw_dr2(::LinearR2Warp, ::Float32) = 1.0f0
@inline _warp_dw_dr2(::LinearR2Warp, ::Float32, ::Float32) = 1.0f0
@inline _warp_dw_dr(::LinearR2Warp, r2::Float32, rinv::Float32) = 2.0f0 * (r2 * rinv)
@inline _warp_fwd_dw_dr2(::LinearR2Warp, r2::Float32) = (r2, 1.0f0)
@inline _warp_fwd_dw_dr2(::LinearR2Warp, r2::Float32, ::Float32) = (r2, 1.0f0)
@inline _warp_fwd_dw_dr(::LinearR2Warp, r2::Float32, rinv::Float32) = (r2, 2.0f0 * (r2 * rinv))

@inline _warp_fwd(::SqrtRWarp, r2::Float32) = r2 > 0.0f0 ? r2 * _rsqrt_ftz(r2) : 0.0f0
@inline _warp_fwd(::SqrtRWarp, r2::Float32, rinv::Float32) = r2 * rinv
@inline _warp_dw_dr2(::SqrtRWarp, r2::Float32) = 0.5f0 * _rsqrt_ftz(max(r2, floatmin(Float32)))
@inline _warp_dw_dr2(::SqrtRWarp, ::Float32, rinv::Float32) = 0.5f0 * rinv
@inline _warp_dw_dr(::SqrtRWarp, ::Float32, ::Float32) = 1.0f0
@inline _warp_fwd_dw_dr2(::SqrtRWarp, r2::Float32) = (rinv = _rsqrt_ftz(max(r2, floatmin(Float32))); (r2 * rinv, 0.5f0 * rinv))
@inline _warp_fwd_dw_dr2(::SqrtRWarp, r2::Float32, rinv::Float32) = (r2 * rinv, 0.5f0 * rinv)
@inline _warp_fwd_dw_dr(::SqrtRWarp, r2::Float32, rinv::Float32) = (r2 * rinv, 1.0f0)

@inline _warp_fwd(w::InvR2Warp, r2::Float32) = -_rcp_ftz(r2 + w.a)
@inline _warp_fwd(w::InvR2Warp, r2::Float32, ::Float32) = -_rcp_ftz(r2 + w.a)
@inline _warp_dw_dr2(w::InvR2Warp, r2::Float32) = (iv = _rcp_ftz(r2 + w.a); iv * iv)
@inline _warp_dw_dr2(w::InvR2Warp, r2::Float32, ::Float32) = _warp_dw_dr2(w, r2)
@inline _warp_dw_dr(w::InvR2Warp, r2::Float32, rinv::Float32) = 2.0f0 * (r2 * rinv) * _warp_dw_dr2(w, r2)
@inline _warp_fwd_dw_dr2(w::InvR2Warp, r2::Float32) = (iv = _rcp_ftz(r2 + w.a); (-iv, iv * iv))
@inline _warp_fwd_dw_dr2(w::InvR2Warp, r2::Float32, ::Float32) = _warp_fwd_dw_dr2(w, r2)
@inline _warp_fwd_dw_dr(w::InvR2Warp, r2::Float32, rinv::Float32) = (iv = _rcp_ftz(r2 + w.a); (-iv, (2.0f0 * (r2 * rinv)) * (iv * iv)))

@inline _warp_fwd(w::LogR2Warp, r2::Float32) = _log2_ftz(r2 + w.a)
@inline _warp_fwd(w::LogR2Warp, r2::Float32, ::Float32) = _log2_ftz(r2 + w.a)
@inline _warp_dw_dr2(w::LogR2Warp, r2::Float32) = _INV_LN2_F32 * _rcp_ftz(r2 + w.a)
@inline _warp_dw_dr2(w::LogR2Warp, r2::Float32, ::Float32) = _INV_LN2_F32 * _rcp_ftz(r2 + w.a)
@inline _warp_dw_dr(w::LogR2Warp, r2::Float32, rinv::Float32) = (2.0f0 * _INV_LN2_F32) * (r2 * rinv) * _rcp_ftz(r2 + w.a)
@inline _warp_fwd_dw_dr2(w::LogR2Warp, r2::Float32) = (s = r2 + w.a; (_log2_ftz(s), _INV_LN2_F32 * _rcp_ftz(s)))
@inline _warp_fwd_dw_dr2(w::LogR2Warp, r2::Float32, ::Float32) = _warp_fwd_dw_dr2(w, r2)
@inline _warp_fwd_dw_dr(w::LogR2Warp, r2::Float32, rinv::Float32) = (s = r2 + w.a; (_log2_ftz(s), (2.0f0 * _INV_LN2_F32) * (r2 * rinv) * _rcp_ftz(s)))

# Host Float64 warp forward, inverse & derivative for high-accuracy table fitting
_warp_fwd64(::LinearR2Warp, s::Float64) = s
_warp_inv64(::LinearR2Warp, w::Float64) = w
_warp_dw_ds64(::LinearR2Warp, ::Float64) = 1.0

_warp_fwd64(::SqrtRWarp, s::Float64) = sqrt(s)
_warp_inv64(::SqrtRWarp, w::Float64) = w * w
_warp_dw_ds64(::SqrtRWarp, s::Float64) = 0.5 / sqrt(s)

_warp_fwd64(wp::InvR2Warp, s::Float64) = -1.0 / (s + Float64(wp.a))
_warp_inv64(wp::InvR2Warp, w::Float64) = -1.0 / w - Float64(wp.a)
_warp_dw_ds64(wp::InvR2Warp, s::Float64) = 1.0 / (s + Float64(wp.a))^2

_warp_fwd64(wp::LogR2Warp, s::Float64) = log2(s + Float64(wp.a))
_warp_inv64(wp::LogR2Warp, w::Float64) = exp2(w) - Float64(wp.a)
_warp_dw_ds64(wp::LogR2Warp, s::Float64) = _INV_LN2_F64 / (s + Float64(wp.a))

# Fit one C¹ Hermite cubic on bin `[w0, w1]` in local `u ∈ [0, 1]` from exact values & slopes.
@inline function _hermite_cubic_coeffs(y0::Float64, y1::Float64, m0::Float64, m1::Float64)
    c0 = y0
    c1 = m0
    c2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1
    c3 = 2.0 * (y0 - y1) + m0 + m1
    return (Float32(c0), Float32(c1), Float32(c2), Float32(c3))
end

# 4th-order central finite-difference derivative `df/ds` in Float64 (for fitting when only `U` is supplied).
function _fd_deriv_s(f, s::Float64, s_min::Float64, s_max::Float64)
    h = max(1e-6 * max(abs(s), s_max - s_min), 1e-11)
    if s - 2h >= s_min && s + 2h <= s_max
        return (-Float64(f(s + 2h)) + 8.0 * Float64(f(s + h)) -
                8.0 * Float64(f(s - h)) + Float64(f(s - 2h))) / (12.0 * h)
    elseif s - h >= s_min && s + h <= s_max
        return (Float64(f(s + h)) - Float64(f(s - h))) / (2.0 * h)
    elseif s + 2h <= s_max
        return (-3.0 * Float64(f(s)) + 4.0 * Float64(f(s + h)) - Float64(f(s + 2h))) / (2.0 * h)
    else
        return (3.0 * Float64(f(s)) - 4.0 * Float64(f(s - h)) + Float64(f(s - 2h))) / (2.0 * h)
    end
end

# 8-node Chebyshev projection of `f(s)` on `[s0, s1]` into local `u ∈ [0, 1]` cubic coefficients.
function _cheb_cubic_bin(f, s0::Float64, s1::Float64)
    mid = 0.5 * (s0 + s1)
    half = 0.5 * (s1 - s0)
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0
    @inbounds for j in 1:8
        th = pi * (2 * (j - 1) + 1) / 16.0
        z = cos(th)
        fv = Float64(f(mid + half * z))
        a0 += fv
        a1 += fv * z
        a2 += fv * cos(2.0 * th)
        a3 += fv * cos(3.0 * th)
    end
    a0 *= 0.125; a1 *= 0.25; a2 *= 0.25; a3 *= 0.25
    d0 = a0 - a2
    d1 = a1 - 3.0 * a3
    d2 = 2.0 * a2
    d3 = 4.0 * a3
    c0 = d0 - d1 + d2 - d3
    c1 = 2.0 * d1 - 4.0 * d2 + 6.0 * d3
    c2 = 4.0 * d2 - 12.0 * d3
    c3 = 8.0 * d3
    return (Float32(c0), Float32(c1), Float32(c2), Float32(c3))
end

# ---------- Two-Zone Split Uniform-r² Cubic Table (Zero SFU, 1 Branch) ----------

"""
    SplitCubicTableF32{A,B}

Two-zone uniform-`r²` piecewise cubic table partitioning `[r2_min, r2_max]` at `r2_split`
into a fine inner core (`n_inner` bins) and a coarse outer tail (`n_outer` bins).
Evaluates with zero SFU instructions and one branch (`LDG.128` / `LDS.128`), with exact
piecewise-integrated energy offsets `e0` matching `dU/d(r²) = energy_sign * 0.5 * f_over_r`.
"""
struct SplitCubicTableF32{A<:AbstractVector{NTuple{4,Float32}},B<:AbstractVector{Float32}}
    r2_min::Float32
    r2_split::Float32
    r2_max::Float32
    n_inner::Int32
    n_outer::Int32
    inv_h_in::Float32
    inv_h_out::Float32
    half_h_in::Float32
    half_h_out::Float32
    tab::A
    e0::B
end

_PTAdapt.adapt_structure(to, t::SplitCubicTableF32) =
    SplitCubicTableF32(t.r2_min, t.r2_split, t.r2_max, t.n_inner, t.n_outer,
                       t.inv_h_in, t.inv_h_out, t.half_h_in, t.half_h_out,
                       _PTAdapt.adapt(to, t.tab), _PTAdapt.adapt(to, t.e0))

@inline function _split_bin_ku(t::SplitCubicTableF32, r2::Float32)
    in_lo = r2 < t.r2_split
    r0 = ifelse(in_lo, t.r2_min, t.r2_split)
    invh = ifelse(in_lo, t.inv_h_in, t.inv_h_out)
    nlim = ifelse(in_lo, t.n_inner, t.n_outer) - Int32(1)
    koff = ifelse(in_lo, Int32(0), t.n_inner)
    hh = ifelse(in_lo, t.half_h_in, t.half_h_out)
    x = max(r2 - r0, 0.0f0) * invh
    kl = min(unsafe_trunc(Int32, x), nlim)
    return koff + kl, x - Float32(kl), hh
end

@inline _read_tab4(tab::CuDeviceVector{NTuple{4,Float32}}, idx::Int32) = _ldg_v4f32(tab, idx)
@inline _read_tab4(tab::CuDeviceVector{UInt128,CUDA.AS.Shared}, idx::Int32) = _lds_v4f32(tab, idx)
@inline _read_tab4(tab::AbstractVector{NTuple{4,Float32}}, idx::Int32) = (@inbounds tab[idx])
@inline _read_e0(e0::CuDeviceVector{Float32}, idx::Int32) = (@inbounds CUDA.Const(e0)[idx])
@inline _read_e0(e0::AbstractVector{Float32}, idx::Int32) = (@inbounds e0[idx])

@inline function eval_cubic_table(t::SplitCubicTableF32, r2::Float32)
    k, u, _ = _split_bin_ku(t, r2)
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function eval_cubic_table_energy(t::SplitCubicTableF32, r2::Float32)
    k, u, hh = _split_bin_ku(t, r2)
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return muladd(hh * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                  _read_e0(t.e0, k + Int32(1)))
end

@inline function eval_cubic_table_fe(t::SplitCubicTableF32, r2::Float32)
    k, u, hh = _split_bin_ku(t, r2)
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    pf = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    pe = muladd(hh * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                _read_e0(t.e0, k + Int32(1)))
    return pf, pe
end

"""
    fit_split_cubic_f32(f, r2_min, r2_split, r2_max; n_inner=32, n_outer=32,
                        pe_rc2=0.0, energy_sign=-1.0) -> SplitCubicTableF32

Fit a two-zone uniform-`r²` piecewise cubic table to `f(r²)` (e.g. `f_over_r = -(1/r) dU/dr`)
on `[r2_min, r2_split]` (`n_inner` bins) and `[r2_split, r2_max]` (`n_outer` bins), integrating
`e0` analytically backwards from `pe_rc2` so `dU/d(r²) = energy_sign * 0.5 * f` holds across every
bin boundary including `r2_split`.
"""
function fit_split_cubic_f32(f, r2_min::Real, r2_split::Real, r2_max::Real;
                             n_inner::Integer=32, n_outer::Integer=32,
                             pe_rc2::Real=0.0, energy_sign::Real=-1.0)
    smin = Float64(r2_min); sspl = Float64(r2_split); smax = Float64(r2_max)
    ni = Int(n_inner); no = Int(n_outer)
    (smin < sspl < smax && ni >= 1 && no >= 1) ||
        throw(ArgumentError("SplitCubicTableF32 requires r2_min < r2_split < r2_max and n_inner, n_outer >= 1."))
    inv_in = Float32(ni / (sspl - smin))
    Float64(inv_in) > ni / (sspl - smin) && (inv_in = prevfloat(inv_in))
    inv_out = Float32(no / (smax - sspl))
    Float64(inv_out) > no / (smax - sspl) && (inv_out = prevfloat(inv_out))
    h_in = 1.0 / Float64(inv_in)
    h_out = 1.0 / Float64(inv_out)
    M = ni + no
    tab = Vector{NTuple{4,Float32}}(undef, M)
    @inbounds for k in 0:(ni - 1)
        s0 = smin + k * h_in
        s1 = min(smin + (k + 1) * h_in, sspl)
        tab[k + 1] = _cheb_cubic_bin(f, s0, s1)
    end
    @inbounds for k in 0:(no - 1)
        s0 = sspl + k * h_out
        s1 = min(sspl + (k + 1) * h_out, smax)
        tab[ni + k + 1] = _cheb_cubic_bin(f, s0, s1)
    end
    es = Float64(energy_sign)
    e0 = zeros(Float32, M)
    if es != 0.0
        u_top = clamp((smax - sspl) * Float64(inv_out) - (no - 1), 0.0, 1.0)
        @inbounds begin
            c0, c1, c2, c3 = Float64.(tab[M])
            I_top = u_top * (c0 + u_top * (0.5 * c1 + u_top * (c2 / 3.0 + 0.25 * u_top * c3)))
            e_left = Float64(pe_rc2) - es * 0.5 * h_out * I_top
            e0[M] = Float32(e_left)
            for k in (no - 1):-1:1
                c0, c1, c2, c3 = Float64.(tab[ni + k])
                Ik = c0 + 0.5 * c1 + c2 / 3.0 + 0.25 * c3
                e_left -= es * 0.5 * h_out * Ik
                e0[ni + k] = Float32(e_left)
            end
            u_in_top = clamp((sspl - smin) * Float64(inv_in) - (ni - 1), 0.0, 1.0)
            c0, c1, c2, c3 = Float64.(tab[ni])
            I_in = u_in_top * (c0 + u_in_top * (0.5 * c1 + u_in_top * (c2 / 3.0 + 0.25 * u_in_top * c3)))
            e_left -= es * 0.5 * h_in * I_in
            e0[ni] = Float32(e_left)
            for k in (ni - 1):-1:1
                c0, c1, c2, c3 = Float64.(tab[k])
                Ik = c0 + 0.5 * c1 + c2 / 3.0 + 0.25 * c3
                e_left -= es * 0.5 * h_in * Ik
                e0[k] = Float32(e_left)
            end
        end
    end
    return SplitCubicTableF32(Float32(smin), Float32(sspl), Float32(smax),
                              Int32(ni), Int32(no), inv_in, inv_out,
                              Float32(es * 0.5 * h_in), Float32(es * 0.5 * h_out),
                              tab, e0)
end

# ---------- Warped C¹ Hermite Cubic Table ----------

"""
    WarpedCubicTableF32{W<:AbstractRadialWarp,A}

Uniform-in-`w(r²)` `C¹` Hermite cubic potential table over monotone radial warp `W`
(`LinearR2Warp`, `SqrtRWarp`, `InvR2Warp`, `LogR2Warp`). Stores `(c0, c1, c2, c3)` for `U(w)`
so energy `U` and conservative force factor `f/r = -(1/r) dU/dr = -2 (dU/dw)(dw/dr²)` are
evaluated from one `LDG.128` load with exact analytical conservation.
"""
struct WarpedCubicTableF32{W<:AbstractRadialWarp,A<:AbstractVector{NTuple{4,Float32}}}
    warp::W
    nbins::Int32
    w_min::Float32
    inv_hw::Float32
    r2_min::Float32
    r2_max::Float32
    tab::A
end

_PTAdapt.adapt_structure(to, t::WarpedCubicTableF32) =
    WarpedCubicTableF32(t.warp, t.nbins, t.w_min, t.inv_hw, t.r2_min, t.r2_max,
                        _PTAdapt.adapt(to, t.tab))

@inline function _warped_bin_ku(t::WarpedCubicTableF32, wval::Float32)
    x = max(wval - t.w_min, 0.0f0) * t.inv_hw
    k = min(unsafe_trunc(Int32, x), t.nbins - Int32(1))
    return k, x - Float32(k)
end

@inline function eval_cubic_table_val_deriv(t::WarpedCubicTableF32, r2::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2)
    k, u = _warped_bin_ku(t, wval)
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    val = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    dval_dw = muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * t.inv_hw
    return val, dval_dw * dw
end

@inline function eval_cubic_table_val_deriv(t::WarpedCubicTableF32, r2::Float32, rinv::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2, rinv)
    k, u = _warped_bin_ku(t, wval)
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    val = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    dval_dw = muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * t.inv_hw
    return val, dval_dw * dw
end

@inline function eval_cubic_table_energy(t::WarpedCubicTableF32, r2::Float32)
    k, u = _warped_bin_ku(t, _warp_fwd(t.warp, r2))
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function eval_cubic_table_energy(t::WarpedCubicTableF32, r2::Float32, rinv::Float32)
    k, u = _warped_bin_ku(t, _warp_fwd(t.warp, r2, rinv))
    c0, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function eval_cubic_table(t::WarpedCubicTableF32, r2::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2)
    k, u = _warped_bin_ku(t, wval)
    _, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return (-2.0f0 * t.inv_hw) * muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * dw
end

@inline function eval_cubic_table(t::WarpedCubicTableF32, r2::Float32, rinv::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2, rinv)
    k, u = _warped_bin_ku(t, wval)
    _, c1, c2, c3 = _read_tab4(t.tab, k + Int32(1))
    return (-2.0f0 * t.inv_hw) * muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * dw
end

@inline function eval_cubic_table_fe(t::WarpedCubicTableF32, r2::Float32)
    uval, du_dr2 = eval_cubic_table_val_deriv(t, r2)
    return -2.0f0 * du_dr2, uval
end

@inline function eval_cubic_table_fe(t::WarpedCubicTableF32, r2::Float32, rinv::Float32)
    uval, du_dr2 = eval_cubic_table_val_deriv(t, r2, rinv)
    return -2.0f0 * du_dr2, uval
end

function _fit_warped_hermite_bins(U_fn, f_fn, warp::AbstractRadialWarp,
                                  smin::Float64, smax::Float64, nbins::Int)
    wmin = _warp_fwd64(warp, smin)
    wmax = _warp_fwd64(warp, smax)
    (isfinite(wmin) && isfinite(wmax) && wmax > wmin) ||
        throw(ArgumentError("Invalid warp domain [$smin, $smax] for $(typeof(warp))."))
    inv_hw = Float32(nbins / (wmax - wmin))
    Float64(inv_hw) > nbins / (wmax - wmin) && (inv_hw = prevfloat(inv_hw))
    hw = 1.0 / Float64(inv_hw)
    vals = Vector{Float64}(undef, nbins + 1)
    slopes = Vector{Float64}(undef, nbins + 1)
    @inbounds for k in 0:nbins
        wk = min(wmin + k * hw, wmax)
        sk = clamp(_warp_inv64(warp, wk), smin, smax)
        vals[k + 1] = Float64(U_fn(sk))
        du_ds = f_fn === nothing ? _fd_deriv_s(U_fn, sk, smin, smax) : (-0.5 * Float64(f_fn(sk)))
        slopes[k + 1] = (du_ds / _warp_dw_ds64(warp, sk)) * hw
    end
    tab = Vector{NTuple{4,Float32}}(undef, nbins)
    @inbounds for k in 1:nbins
        tab[k] = _hermite_cubic_coeffs(vals[k], vals[k + 1], slopes[k], slopes[k + 1])
    end
    return Float32(wmin), inv_hw, tab
end

"""
    fit_warped_cubic_f32(U_fn, warp::AbstractRadialWarp, r2_min, r2_max; nbins=64, f_fn=nothing)
        -> WarpedCubicTableF32

Fit a `C¹` Hermite cubic table to potential `U_fn(r²)` over warp `warp` on `[r2_min, r2_max]`.
If `f_fn(r²) = -(1/r) dU/dr` is provided, exact analytical endpoint slopes are used; otherwise
4th-order Float64 finite differences compute slopes automatically.
"""
function fit_warped_cubic_f32(U_fn, warp::AbstractRadialWarp, r2_min::Real, r2_max::Real;
                              nbins::Integer=64, f_fn=nothing)
    smin = Float64(r2_min); smax = Float64(r2_max); M = Int(nbins)
    (smin < smax && M >= 1) || throw(ArgumentError("WarpedCubicTableF32 requires r2_min < r2_max and nbins >= 1."))
    wmin, inv_hw, tab = _fit_warped_hermite_bins(U_fn, f_fn, warp, smin, smax, M)
    return WarpedCubicTableF32(warp, Int32(M), wmin, inv_hw, Float32(smin), Float32(smax), tab)
end

# ---------- Symmetric Triangular Type-Pair Cubic Table ----------

"""Symmetric 1-based triangular index in `1..ntypes*(ntypes+1)÷2` for type pair `(ti, tj)`."""
@inline function symmetric_pair_index(ti::Integer, tj::Integer)
    a = min(Int32(ti), Int32(tj))
    b = max(Int32(ti), Int32(tj))
    return (((b - Int32(1)) * b) >> Int32(1)) + a
end

"""
    TypePairCubicTableF32{W<:AbstractRadialWarp,A}

2D `(n_pair_types, nbins)` symmetric species-pair cubic table stored flat in pair-major order
and indexed by `symmetric_pair_index(ti, tj)` over monotone coordinate warp `W`.
"""
struct TypePairCubicTableF32{W<:AbstractRadialWarp,A<:AbstractVector{NTuple{4,Float32}}}
    warp::W
    ntypes::Int32
    n_pair_types::Int32
    nbins::Int32
    w_min::Float32
    inv_hw::Float32
    r2_min::Float32
    r2_max::Float32
    tab::A
end

_PTAdapt.adapt_structure(to, t::TypePairCubicTableF32) =
    TypePairCubicTableF32(t.warp, t.ntypes, t.n_pair_types, t.nbins,
                         t.w_min, t.inv_hw, t.r2_min, t.r2_max, _PTAdapt.adapt(to, t.tab))

@inline function _tp_bin_idx(t::TypePairCubicTableF32, ti::Int32, tj::Int32, wval::Float32)
    x = max(wval - t.w_min, 0.0f0) * t.inv_hw
    k = min(unsafe_trunc(Int32, x), t.nbins - Int32(1))
    pid = symmetric_pair_index(ti, tj)
    return (pid - Int32(1)) * t.nbins + k + Int32(1), x - Float32(k)
end

@inline function eval_cubic_table_fe(t::TypePairCubicTableF32, ti::Integer, tj::Integer,
                                     r2::Float32, rinv::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2, rinv)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), wval)
    c0, c1, c2, c3 = _read_tab4(t.tab, idx)
    uval = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    du_dw = muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * t.inv_hw
    return -2.0f0 * du_dw * dw, uval
end

@inline function eval_cubic_table_fe(t::TypePairCubicTableF32, ti::Integer, tj::Integer, r2::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), wval)
    c0, c1, c2, c3 = _read_tab4(t.tab, idx)
    uval = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    du_dw = muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * t.inv_hw
    return -2.0f0 * du_dw * dw, uval
end

@inline function eval_cubic_table(t::TypePairCubicTableF32, ti::Integer, tj::Integer, r2::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), wval)
    _, c1, c2, c3 = _read_tab4(t.tab, idx)
    return (-2.0f0 * t.inv_hw) * muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * dw
end

@inline function eval_cubic_table(t::TypePairCubicTableF32, ti::Integer, tj::Integer, r2::Float32, rinv::Float32)
    wval, dw = _warp_fwd_dw_dr2(t.warp, r2, rinv)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), wval)
    _, c1, c2, c3 = _read_tab4(t.tab, idx)
    return (-2.0f0 * t.inv_hw) * muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * dw
end

@inline function eval_cubic_table_energy(t::TypePairCubicTableF32, ti::Integer, tj::Integer, r2::Float32)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), _warp_fwd(t.warp, r2))
    c0, c1, c2, c3 = _read_tab4(t.tab, idx)
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function eval_cubic_table_energy(t::TypePairCubicTableF32, ti::Integer, tj::Integer,
                                         r2::Float32, rinv::Float32)
    idx, u = _tp_bin_idx(t, Int32(ti), Int32(tj), _warp_fwd(t.warp, r2, rinv))
    c0, c1, c2, c3 = _read_tab4(t.tab, idx)
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

"""
    fit_type_pair_cubic_f32(U_pair, ntypes, warp, r2_min, r2_max; nbins=64, f_pair=nothing)
        -> TypePairCubicTableF32

Fit a symmetric `TypePairCubicTableF32` for `ntypes` species (`n_pair_types = ntypes*(ntypes+1)÷2`)
from `U_pair(ti, tj, r²)` (and optional `f_pair(ti, tj, r²) = -(1/r) dU/dr`).
"""
function fit_type_pair_cubic_f32(U_pair, ntypes::Integer, warp::AbstractRadialWarp,
                                 r2_min::Real, r2_max::Real; nbins::Integer=64, f_pair=nothing)
    nt = Int(ntypes); M = Int(nbins)
    smin = Float64(r2_min); smax = Float64(r2_max)
    (nt >= 1 && M >= 1 && smin < smax) ||
        throw(ArgumentError("TypePairCubicTableF32 requires ntypes >= 1, nbins >= 1, r2_min < r2_max."))
    np = (nt * (nt + 1)) ÷ 2
    tab = Vector{NTuple{4,Float32}}(undef, np * M)
    wmin_f = 0.0f0; inv_hw_f = 0.0f0
    for b in 1:nt, a in 1:b
        pid = Int(symmetric_pair_index(a, b))
        u_fn = s -> U_pair(a, b, s)
        f_fn = f_pair === nothing ? nothing : (s -> f_pair(a, b, s))
        wmin_f, inv_hw_f, sub = _fit_warped_hermite_bins(u_fn, f_fn, warp, smin, smax, M)
        @inbounds copyto!(tab, (pid - 1) * M + 1, sub, 1, M)
    end
    return TypePairCubicTableF32(warp, Int32(nt), Int32(np), Int32(M),
                                 wmin_f, inv_hw_f, Float32(smin), Float32(smax), tab)
end

# ---------- Multi-Channel Radial Basis Cubic Table (1 Bin Lookup -> K Channels + Derivatives) ----------

"""
    MultiChannelCubicTableF32{K,W<:AbstractRadialWarp,A}

Bin-major `K`-channel `C¹` Hermite cubic radial basis table over warp `W`. Evaluates all `K`
channels and their derivatives simultaneously from one bin lookup `(k, u)` with contiguous
`16 * K`-byte cache-line locality per bin.
"""
struct MultiChannelCubicTableF32{K,W<:AbstractRadialWarp,A<:AbstractVector{NTuple{4,Float32}}}
    warp::W
    nbins::Int32
    w_min::Float32
    inv_hw::Float32
    r2_min::Float32
    r2_max::Float32
    tab::A
end

_PTAdapt.adapt_structure(to, t::MultiChannelCubicTableF32{K}) where {K} =
    MultiChannelCubicTableF32{K,typeof(t.warp),typeof(_PTAdapt.adapt(to, t.tab))}(
        t.warp, t.nbins, t.w_min, t.inv_hw, t.r2_min, t.r2_max, _PTAdapt.adapt(to, t.tab))

@inline function _eval_mc_body(t::MultiChannelCubicTableF32{K}, wval::Float32, jac::Float32) where {K}
    x = max(wval - t.w_min, 0.0f0) * t.inv_hw
    k = min(unsafe_trunc(Int32, x), t.nbins - Int32(1))
    u = x - Float32(k)
    base = k * Int32(K)
    pairs = ntuple(Val(K)) do ch
        c0, c1, c2, c3 = _read_tab4(t.tab, base + Int32(ch))
        v = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
        dv = muladd(muladd(3.0f0 * c3, u, 2.0f0 * c2), u, c1) * jac
        (v, dv)
    end
    return ntuple(ch -> (@inbounds pairs[ch][1]), Val(K)),
           ntuple(ch -> (@inbounds pairs[ch][2]), Val(K))
end

"""
    eval_multichannel_cubic(t::MultiChannelCubicTableF32{K}, r2::Float32[, rinv::Float32])
        -> (vals::NTuple{K,Float32}, dvals_dr2::NTuple{K,Float32})

Evaluate all `K` channels and `d(val)/d(r²)` from a single bin lookup `(k, u)`.
"""
@inline eval_multichannel_cubic(t::MultiChannelCubicTableF32, r2::Float32) =
    ((w, dw) = _warp_fwd_dw_dr2(t.warp, r2); _eval_mc_body(t, w, t.inv_hw * dw))
@inline eval_multichannel_cubic(t::MultiChannelCubicTableF32, r2::Float32, rinv::Float32) =
    ((w, dw) = _warp_fwd_dw_dr2(t.warp, r2, rinv); _eval_mc_body(t, w, t.inv_hw * dw))

"""Evaluate all `K` channels and radial derivatives `d(val)/dr` from a single bin lookup `(k, u)`."""
@inline eval_multichannel_cubic_dr(t::MultiChannelCubicTableF32, r2::Float32, rinv::Float32) =
    ((w, dw) = _warp_fwd_dw_dr(t.warp, r2, rinv); _eval_mc_body(t, w, t.inv_hw * dw))

"""
    fit_multichannel_cubic_f32(fns::NTuple{K,Any}, warp::AbstractRadialWarp, r2_min, r2_max;
                               nbins=64, dfns_dr2=nothing) -> MultiChannelCubicTableF32{K}

Fit `K` radial basis functions `fns[ch](r²)` (with optional `dfns_dr2[ch](r²) = d(fn)/d(r²)`)
into a bin-major `MultiChannelCubicTableF32{K}`.
"""
function fit_multichannel_cubic_f32(fns::NTuple{K,Any}, warp::AbstractRadialWarp,
                                    r2_min::Real, r2_max::Real; nbins::Integer=64, dfns_dr2=nothing) where {K}
    M = Int(nbins)
    smin = Float64(r2_min); smax = Float64(r2_max)
    (K >= 1 && M >= 1 && smin < smax) ||
        throw(ArgumentError("MultiChannelCubicTableF32 requires K >= 1, nbins >= 1, r2_min < r2_max."))
    tab = Vector{NTuple{4,Float32}}(undef, K * M)
    wmin_f = 0.0f0; inv_hw_f = 0.0f0
    for ch in 1:K
        df_fn = dfns_dr2 === nothing ? nothing : (s -> -2.0 * Float64(dfns_dr2[ch](s)))
        wmin_f, inv_hw_f, sub = _fit_warped_hermite_bins(fns[ch], df_fn, warp, smin, smax, M)
        @inbounds for k in 0:(M - 1)
            tab[k * K + ch] = sub[k + 1]
        end
    end
    return MultiChannelCubicTableF32{K,typeof(warp),Vector{NTuple{4,Float32}}}(
        warp, Int32(M), wmin_f, inv_hw_f, Float32(smin), Float32(smax), tab)
end

# ---------- GPU Upload Helper ----------

"""Upload any CPU cubic table (`PiecewiseCubicTableF32`, `SplitCubicTableF32`, `WarpedCubicTableF32`,
`TypePairCubicTableF32`, `MultiChannelCubicTableF32`) to `CuVector` device storage."""
upload_cubic_table(t::PiecewiseCubicTableF32) = _upload_cubic_tab(t)
upload_cubic_table(t::SplitCubicTableF32) =
    SplitCubicTableF32(t.r2_min, t.r2_split, t.r2_max, t.n_inner, t.n_outer,
                       t.inv_h_in, t.inv_h_out, t.half_h_in, t.half_h_out,
                       CuVector{NTuple{4,Float32}}(t.tab), CuVector{Float32}(t.e0))
upload_cubic_table(t::WarpedCubicTableF32) =
    WarpedCubicTableF32(t.warp, t.nbins, t.w_min, t.inv_hw, t.r2_min, t.r2_max,
                        CuVector{NTuple{4,Float32}}(t.tab))
upload_cubic_table(t::TypePairCubicTableF32) =
    TypePairCubicTableF32(t.warp, t.ntypes, t.n_pair_types, t.nbins,
                         t.w_min, t.inv_hw, t.r2_min, t.r2_max, CuVector{NTuple{4,Float32}}(t.tab))
upload_cubic_table(t::MultiChannelCubicTableF32{K}) where {K} =
    MultiChannelCubicTableF32{K,typeof(t.warp),CuVector{NTuple{4,Float32}}}(
        t.warp, t.nbins, t.w_min, t.inv_hw, t.r2_min, t.r2_max, CuVector{NTuple{4,Float32}}(t.tab))

# ---------- Direct-r² Monomial Force-Only Descriptors (shared with PairKernelsF32Eval) ----------

struct _FastCoulR2{NF}
    C::Float32
    rc2::Float32
    has_mesh::Bool
    pf::NTuple{NF,Float32}
end

struct _FastDispR2{NF}
    rc2::Float32
    rsw::Float32
    rsw2::Float32
    inv_dw::Float32
    active::Bool
    pf::NTuple{NF,Float32}
end

const _COUL_R2_CACHE = Dict{Any,Any}()
const _DISP_R2_CACHE = Dict{Any,Any}()

function _eval_poly_sx64(pf64::NTuple{NF,Float64}, sx64::Float64, s::Float64) where {NF}
    x = muladd(s, sx64, -1.0)
    acc = pf64[NF]
    @inbounds for k in (NF - 1):-1:1
        acc = muladd(acc, x, pf64[k])
    end
    return acc
end

function _fast_coul_r2_arg(coul::CoulombPolynomial{Float32,NE,NF,true}) where {NE,NF}
    NF <= 10 || return _fast_coul_arg(coul)
    cached = lock(_CUBIC_CACHE_LOCK) do
        get(_COUL_R2_CACHE, coul, missing)
    end
    cached !== missing && return cached
    pf64 = Float64.(coul.pf); sx64 = Float64(coul.sx)
    mt = _fit_r2_monomial_f32(s -> _eval_poly_sx64(pf64, sx64, s), Float64(coul.rc2), NF - 1, 2.5e-7)
    res = mt === nothing ? _fast_coul_arg(coul) : _FastCoulR2{NF}(coul.C, coul.rc2, coul.has_mesh, mt)
    lock(_CUBIC_CACHE_LOCK) do
        length(_COUL_R2_CACHE) >= 64 && empty!(_COUL_R2_CACHE)
        _COUL_R2_CACHE[coul] = res
    end
    return res
end
@inline _fast_coul_r2_arg(coul) = _fast_coul_arg(coul)

function _fast_disp_r2_arg(disp::DispersionPolynomial{Float32,NE,NF,true}) where {NE,NF}
    (disp.active && NF <= 10) || return _fast_disp_arg(disp)
    cached = lock(_CUBIC_CACHE_LOCK) do
        get(_DISP_R2_CACHE, disp, missing)
    end
    cached !== missing && return cached
    pf64 = Float64.(disp.pf); sx64 = Float64(disp.sx)
    mt = _fit_r2_monomial_f32(s -> _eval_poly_sx64(pf64, sx64, s), Float64(disp.rc2), NF - 1, 2.5e-7)
    res = mt === nothing ? _fast_disp_arg(disp) :
          _FastDispR2{NF}(disp.rc2, disp.rsw, disp.rsw * disp.rsw, disp.inv_dw, disp.active, mt)
    lock(_CUBIC_CACHE_LOCK) do
        length(_DISP_R2_CACHE) >= 64 && empty!(_DISP_R2_CACHE)
        _DISP_R2_CACHE[disp] = res
    end
    return res
end
@inline _fast_disp_r2_arg(disp) = _fast_disp_arg(disp)
