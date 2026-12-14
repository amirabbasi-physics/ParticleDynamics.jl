# =========================
#   Spectral tables & host-side influence table construction / caching
# =========================
# Native Float32 Coulomb/dispersion spectral evaluators and cubic Hermite tables
# for fast device refreshes (no Float64 quadrature fallback compiled into PTX;
# tables are sized down to a shrink margin of the initial box).

struct FastGaussianSpectral32
    inv_4a2::Float32
    inv_2a2::Float32
end

@inline function spectral_g_only(s::FastGaussianSpectral32, k::Float32)
    k2 = k * k
    return Float32(4.0 * pi) * exp(-k2 * s.inv_4a2) / k2
end

@inline function spectral_g(s::FastGaussianSpectral32, k::Float32)
    k2 = k * k
    inv_k2 = 1.0f0 / k2
    g = Float32(4.0 * pi) * exp(-k2 * s.inv_4a2) * inv_k2
    return g, g * muladd(-2.0f0, inv_k2, -s.inv_2a2)
end

struct FastTabulatedSpectral32{V}
    rc::Float32
    inv_du::Float32
    rc_inv_du::Float32
    cd::V
end

@inline function _eval_hermite_f32(tbl, t::Float32)
    !(t >= 0.0f0) && return 0.0f0, 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(tbl) - 1)) && return 0.0f0, 0.0f0
    θ = t - Float32(j)
    tbl_c = _const_ro(tbl)
    @inbounds begin
        p0 = tbl_c[j + Int32(1)]
        p1 = tbl_c[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    v = muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
    dv = muladd(θ, muladd(3.0f0 * θ, a3, 2.0f0 * a2), d0)
    return v, dv
end

@inline function _eval_hermite_val_f32(tbl, t::Float32)
    !(t >= 0.0f0) && return 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(tbl) - 1)) && return 0.0f0
    θ = t - Float32(j)
    tbl_c = _const_ro(tbl)
    @inbounds begin
        p0 = tbl_c[j + Int32(1)]
        p1 = tbl_c[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    return muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
end

@inline function spectral_g_only(s::FastTabulatedSpectral32, k::Float32)
    c = _eval_hermite_val_f32(s.cd, k * s.rc_inv_du)
    return Float32(4.0 * pi) * c / (k * k)
end

@inline function spectral_g(s::FastTabulatedSpectral32, k::Float32)
    c, dc_dθ = _eval_hermite_f32(s.cd, k * s.rc_inv_du)
    inv_k2 = 1.0f0 / (k * k)
    fourpi_invk2 = Float32(4.0 * pi) * inv_k2
    g = fourpi_invk2 * c
    gpk = fourpi_invk2 * ((dc_dθ * s.rc_inv_du) / k - 2.0f0 * c * inv_k2)
    return g, gpk
end

function _prolate_table_f32_kernel!(cd, xq, wchi, du::Float64)
    j = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j > length(cd) && return
    u = Float64(j - Int32(1)) * du
    a = 0.0; b = 0.0
    @inbounds for q in 1:length(xq)
        x = xq[q]; w = wchi[q]
        sn, cs = sincos(u * x)
        a += w * cs
        b -= w * x * sn
    end
    @inbounds cd[j] = (Float32(a), Float32(b * du))
    return
end

# Division-free AD spectral evaluators given q² = |k|² > 0:
#   spectral_ad_none(s, q2)  -> g(k)·k²
#   spectral_ad_trace(s, q2) -> (g(k)·k², g′(k)/k · k⁴)
#   spectral_ad_full(s, q2)  -> (g(k)·k², g′(k)/k · k² + 2·g(k))
@inline function spectral_ad_none(s::FastGaussianSpectral32, q2::Float32)
    return Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
end
@inline function spectral_ad_trace(s::FastGaussianSpectral32, q2::Float32)
    gk2 = Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
    return gk2, muladd(-s.inv_2a2, q2, -2.0f0) * gk2
end
@inline function spectral_ad_full(s::FastGaussianSpectral32, q2::Float32)
    gk2 = Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
    return gk2, -s.inv_2a2 * gk2
end

@inline function spectral_ad_none(s::FastTabulatedSpectral32, q2::Float32)
    c = _eval_hermite_val_f32(s.cd, sqrt(q2) * s.rc_inv_du)
    return Float32(4.0 * pi) * c
end
@inline function spectral_ad_trace(s::FastTabulatedSpectral32, q2::Float32)
    k = sqrt(q2)
    c, dc_dθ = _eval_hermite_f32(s.cd, k * s.rc_inv_du)
    fp = Float32(4.0 * pi)
    return fp * c, fp * muladd(k * s.rc_inv_du, dc_dθ, -2.0f0 * c)
end
@inline function spectral_ad_full(s::FastTabulatedSpectral32, q2::Float32)
    k = sqrt(q2)
    c, dc_dθ = _eval_hermite_f32(s.cd, k * s.rc_inv_du)
    fp = Float32(4.0 * pi)
    return fp * c, fp * (dc_dθ * s.rc_inv_du) / k
end

@inline function spectral_ad_none(s::FastTabulatedDispersionSpectral32, q2::Float32)
    g = _eval_hermite_val_f32(s.gd, sqrt(q2) * s.rc_inv_du)
    return g * q2
end
@inline function spectral_ad_trace(s::FastTabulatedDispersionSpectral32, q2::Float32)
    k = sqrt(q2)
    g, dg_dθ = _eval_hermite_f32(s.gd, k * s.rc_inv_du)
    return g * q2, (dg_dθ * s.rc_inv_du) * (k * q2)
end
@inline function spectral_ad_full(s::FastTabulatedDispersionSpectral32, q2::Float32)
    k = sqrt(q2)
    g, dg_dθ = _eval_hermite_f32(s.gd, k * s.rc_inv_du)
    return g * q2, muladd(k * s.rc_inv_du, dg_dθ, 2.0f0 * g)
end

@inline function spectral_ad_none(s, q2::R) where {R}
    return spectral_g_only(s, sqrt(q2)) * q2
end
@inline function spectral_ad_trace(s, q2::R) where {R}
    g, gpk = spectral_g(s, sqrt(q2))
    return g * q2, (gpk * q2) * q2
end
@inline function spectral_ad_full(s, q2::R) where {R}
    g, gpk = spectral_g(s, sqrt(q2))
    return g * q2, muladd(gpk, q2, R(2) * g)
end

# For C²-ESP prolate windows (P ≥ 4) in Float32, use the specialized 27-core + gated 12-partner
# symmetric alias kernel (matches exact Float64 alias_order = 2 to < 5e-7 in G and < 5e-6 in Vc).
@inline function _use_c2fast_alias(spec, ::Type{R}) where {R}
    return R === Float32 && spec.influence === :c2_esp &&
           (spec.window isa C2ProlateWindow || spec.window isa B2ProlateWindow) &&
           spec.window.order >= 4 && spec.alias_order >= 2
end

@inline function _spectral_kmax_for_box(mesh::NTuple{3,Int}, nmax::Int, box::NTuple{3,Float64})
    return 2pi * sqrt(sum(((mesh[d] ÷ 2 + nmax * mesh[d]) / box[d])^2 for d in 1:3))
end

function _build_influence_entry(s, box_ref::NTuple{3,Float64}, shrink_margin::Float64)
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    T = eltype(s.ws.G)
    if spec.window isa MidtownCubeSWindow
        mode = spec.influence === :midtown_ik ? :ik : spec.window.mode
        return build_midtown_influence_cache(spec.split, spec.window, s.ws.mesh, box_ref, T;
                                             alias_order=spec.alias_order, mode=mode,
                                             shrink_margin=shrink_margin, on_gpu=true)
    end
    ewald = spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution,
                               :useries_deconvolution, :useries_factored, :useries_separable)
    c2fast = !ewald && _use_c2fast_alias(spec, T)
    nmax = ewald ? 0 : (c2fast ? 2 : spec.alias_order)
    keep = Any[]
    kmax_table = Inf
    spectral = if spec.split isa GaussianSplit
        if T === Float32
            a = spec.split.alpha
            FastGaussianSpectral32(Float32(1.0 / (4.0 * a * a)), Float32(1.0 / (2.0 * a * a)))
        else
            GaussianSpectral(spec.split.alpha)
        end
    elseif spec.split isa USeriesSplit
        useries_spectral(spec.split, T)
    else
        sp = spec.split::AnyProlateSplit
        lmin = ntuple(d -> min(box_ref[d], max(2.0 * sp.cutoff, shrink_margin * box_ref[d])), 3)
        kmax = _spectral_kmax_for_box(s.ws.mesh, nmax, lmin)
        xq_h, wchi_h = _prolate_quadrature(sp, kmax)
        xq = CuArray(xq_h); wchi = CuArray(wchi_h)
        if T === Float32
            du = 0.05
            n = ceil(Int, sp.cutoff * kmax / du) + 4
            cd = CuVector{NTuple{2,Float32}}(undef, n); push!(keep, cd)
            @cuda threads=128 blocks=cld(n, 128) _prolate_table_f32_kernel!(cd, xq, wchi, du)
            CUDA.synchronize()
            CUDA.unsafe_free!(xq); CUDA.unsafe_free!(wchi)
            kmax_table = (n - 2) * du / sp.cutoff
            FastTabulatedSpectral32(Float32(sp.cutoff), Float32(1.0 / du),
                                    Float32(sp.cutoff / du), cudaconvert(cd))
        else
            # Float64: exact quadrature preserves full ~1e-15 accuracy across arbitrary NPT box changes.
            push!(keep, xq, wchi)
            ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
        end
    end
    tables = if ewald
        (CuArray(T.(window_deconvolution(spec.window, K1))),
         CuArray(T.(window_deconvolution(spec.window, K2))),
         CuArray(T.(window_deconvolution(spec.window, K3))))
    else
        (CuArray(T.(window_alias_table(spec.window, K1, nmax))),
         CuArray(T.(window_alias_table(spec.window, K2, nmax))),
         CuArray(T.(window_alias_table(spec.window, K3, nmax))))
    end
    return (spectral=spectral, tables=tables, nmax=Int32(nmax), c2fast=c2fast, kmax_table=kmax_table, keep=keep)
end

function _influence_tables(s)
    c = s.influence_cache
    if c === nothing
        c = _build_influence_entry(s, s.box, 0.45)
        s.influence_cache = c
    end
    return c
end
