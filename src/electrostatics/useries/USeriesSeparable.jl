# ==============================================================================
#   Separable 1D-Factored GPU Convolutions for u-Series Electrostatics
# ==============================================================================
# Exploits the rank-K separable Gaussian structure of the u-series k-space kernel
# (Predescu et al., JCP 152, 084113 (2020), Eqs. 31–33; K = useries_num_terms):
#   (A) `USeriesFactoredPlan` + `useries_factored_kspace_mul!` +
#       `useries_factored_fft_convolve!` (1D L1-cached factors, zero 3D G/Vc DRAM).
#   (B) `USeriesSeparablePlan` + `useries_separable_realspace_convolve!`
#       (direct 1D-X -> 1D-Y -> 1D-Z SMEM circular convolution, zero 3D FFT!).
# Zero-spill (0 B `.local`), F32 & F64, zero `@noinline`, zero raw `CUDA.@atomic`.

const _USERIES_SEP_MAX_DIM = 48

# ------------------------------------------------------------------------------
# Shared 1D Term & Factor Builders (Coulomb & Dispersion)
# ------------------------------------------------------------------------------

function _useries_kspace_terms(sp::Union{USeriesSplit,USeriesDispersionSplit}, Lmax::Float64, tol::Float64)
    is_coul = sp isa USeriesSplit
    K = useries_num_terms(sp.b, sp.sigma, Lmax, tol; alpha=is_coul ? 1 : 6)
    s2 = sp.sigma * sp.sigma
    pref = is_coul ? (4.0 * pi * log(sp.b) * s2) : ((2.0 * pi)^1.5 * log(sp.b) / (8.0 * sp.sigma^3))
    a2 = Vector{Float64}(undef, K); cj = Vector{Float64}(undef, K)
    a2[1] = (sp.sigma * sp.s0)^2; cj[1] = pref * sp.w0 * (sp.s0^3)
    b2 = sp.b * sp.b; cstep = is_coul ? b2 : (1.0 / (sp.b^3)); b2j = 1.0; cmul = 1.0
    @inbounds for j in 2:K
        b2j *= b2; cmul *= cstep; a2[j] = b2j * s2; cj[j] = pref * cmul
    end
    return a2, cj
end

function _build_factored_1d(::Type{T}, a2::Vector{Float64}, cj::Vector{Float64},
                            D1::Vector{Float64}, D2::Vector{Float64}, D3::Vector{Float64},
                            mesh::NTuple{3,Int}, box::NTuple{3,Float64}, C::Float64) where {T<:AbstractFloat}
    K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1; K = length(a2)
    CoverV = C / (box[1] * box[2] * box[3])
    kx64 = Float64[(2.0 * pi / box[1]) * m for m in 0:(K1h - 1)]
    ky64 = Float64[(2.0 * pi / box[2]) * _signed_mode(m, K2) for m in 0:(K2 - 1)]
    kz64 = Float64[(2.0 * pi / box[3]) * _signed_mode(m, K3) for m in 0:(K3 - 1)]
    Ex = Matrix{T}(undef, K1h, K); Ey = Matrix{T}(undef, K2, K); Ez = Matrix{T}(undef, K3, K)
    @inbounds for j in 1:K
        ha2 = -0.5 * a2[j]; sc = CoverV * cj[j]
        for m in 1:K1h; Ex[m, j] = T(sc * D1[m] * exp(ha2 * kx64[m]^2)); end
        for m in 1:K2;  Ey[m, j] = T(D2[m] * exp(ha2 * ky64[m]^2)); end
        for m in 1:K3;  Ez[m, j] = T(D3[m] * exp(ha2 * kz64[m]^2)); end
    end
    return Ex, Ey, Ez, T.(-a2), T.(kx64), T.(ky64), T.(kz64)
end

function _build_sep_axis_kernels(::Type{T}, N::Int, L::Float64, D::Vector{Float64},
                                 a2::Vector{Float64}, scales::Vector{Float64}) where {T<:AbstractFloat}
    K = length(a2); H = N ÷ 2; ev = iseven(N); step = 2.0 * pi / L
    h0 = Matrix{T}(undef, N, K); h1 = Matrix{T}(undef, N, K); h2 = Matrix{T}(undef, N, K)
    cs = Matrix{Float64}(undef, N, N); sn = Matrix{Float64}(undef, N, N)
    @inbounds for d in 0:(N - 1), m in 0:(N - 1)
        s, c = sincos((2.0 * pi * m * d) / Float64(N)); cs[m + 1, d + 1] = c; sn[m + 1, d + 1] = s
    end
    kv = Float64[step * Float64(_signed_mode(m, N)) for m in 0:(N - 1)]
    kt = Float64[(ev && m == H) ? 0.0 : kv[m + 1] for m in 0:(N - 1)]
    em = Vector{Float64}(undef, N)
    @inbounds for j in 1:K
        ha2 = -0.5 * a2[j]; sc = scales[j]
        for m in 1:N; em[m] = sc * D[m] * exp(ha2 * kv[m] * kv[m]); end
        for d in 1:N
            a0 = 0.0; a1 = 0.0; a2v = 0.0
            for m in 1:N; v = em[m]; a0 += v * cs[m, d]; a1 -= v * kt[m] * sn[m, d]; a2v += v * (kv[m] * kv[m]) * cs[m, d]; end
            h0[d, j] = T(a0); h1[d, j] = T(a1); h2[d, j] = T(a2v)
        end
    end
    return h0, h1, h2
end

@inline _to_arr(x, dev::Bool) = dev ? CuArray(x) : x

# ------------------------------------------------------------------------------
# (A) `USeriesFactoredPlan` — 1D L1-Cached Factored k-Space Multiply & Fused FFT
# ------------------------------------------------------------------------------

"""
    USeriesFactoredPlan{T,V1,V2}

Separable 1D-factored k-space plan for `USeriesSplit` / `USeriesDispersionSplit`
with window deconvolution `1/|Ŵ_d|²` folded per axis into `Ex[K1h,K]`, `Ey[K2,K]`,
`Ez[K3,K]` (~1–3 KiB total, 100% L1-resident; zero 3D `G`/`Vc` DRAM reads).
"""
mutable struct USeriesFactoredPlan{T<:AbstractFloat,V1<:AbstractVector{T},V2<:AbstractMatrix{T}}
    mesh::NTuple{3,Int}; box::NTuple{3,Float64}; C::Float64; tol::Float64; nterms::Int
    a2::Vector{Float64}; cj::Vector{Float64}; D1::Vector{Float64}; D2::Vector{Float64}; D3::Vector{Float64}
    Ex::V2; Ey::V2; Ez::V2; neg_a2::V1; kx::V1; ky::V1; kz::V1
end

function USeriesFactoredPlan(split::Union{USeriesSplit,USeriesDispersionSplit},
                             window::AbstractWindow, mesh::NTuple{3,Int},
                             box::NTuple{3,<:Real}, C::Real=(split isa USeriesDispersionSplit ? -1.0 : 1.0);
                             T::Type{<:AbstractFloat}=Float32, tol::Real=1e-12, device::Bool=CUDA.functional())
    K1, K2, K3 = mesh; boxF = ntuple(d -> Float64(box[d]), Val(3))
    D1 = window_deconvolution(window, K1); D2 = window_deconvolution(window, K2); D3 = window_deconvolution(window, K3)
    a2, cj = _useries_kspace_terms(split, maximum(boxF), Float64(tol))
    Ex, Ey, Ez, neg_a2, kx, ky, kz = _build_factored_1d(T, a2, cj, D1, D2, D3, mesh, boxF, Float64(C))
    return USeriesFactoredPlan(mesh, boxF, Float64(C), Float64(tol), length(a2), a2, cj, D1, D2, D3,
                               _to_arr(Ex, device), _to_arr(Ey, device), _to_arr(Ez, device),
                               _to_arr(neg_a2, device), _to_arr(kx, device), _to_arr(ky, device), _to_arr(kz, device))
end

"""
    refresh_useries_factored_plan!(plan::USeriesFactoredPlan, box)

Update the 1D factor arrays `(Ex, Ey, Ez, kx, ky, kz)` for a new orthorhombic `box`.
"""
function refresh_useries_factored_plan!(plan::USeriesFactoredPlan{T}, box::NTuple{3,<:Real}) where {T}
    boxF = ntuple(d -> Float64(box[d]), Val(3)); plan.box = boxF
    Ex, Ey, Ez, neg_a2, kx, ky, kz = _build_factored_1d(T, plan.a2, plan.cj, plan.D1, plan.D2, plan.D3, plan.mesh, boxF, plan.C)
    copyto!(plan.Ex, Ex); copyto!(plan.Ey, Ey); copyto!(plan.Ez, Ez)
    copyto!(plan.neg_a2, neg_a2); copyto!(plan.kx, kx); copyto!(plan.ky, ky); copyto!(plan.kz, kz)
    return plan
end

# Shared branch-minimal 1D-factored mode evaluator (reused by standalone & fused Z-pencil kernels)
@inline function _useries_mode_eval(z::Complex{T}, Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v,
                                    m1::Int32, m2::Int32, m3::Int32, K1::Int32, K2::Int32, K3::Int32,
                                    nterms::Int32, ::Val{ENERGY}, ::Val{VIRIAL}) where {T,ENERGY,VIRIAL}
    if (m1 == Int32(0)) & (m2 == Int32(0)) & (m3 == Int32(0))
        return zero(Complex{T}), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end
    i1 = m1 + Int32(1); i2 = m2 + Int32(1); i3 = m3 + Int32(1)
    Gm = zero(T); hm = zero(T)
    @inbounds for j in Int32(1):nterms
        pr = (Ex[i1, j] * Ey[i2, j]) * Ez[i3, j]
        Gm += pr
        VIRIAL && (hm = muladd(neg_a2[j], pr, hm))
    end
    zout = z * Gm
    ENERGY || return zout, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
    a = w * Float64(abs2(z)); e = a * Float64(Gm)
    VIRIAL || return zout, (e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    @inbounds (kx = kx_v[i1]; ky = ky_v[i2]; kz = kz_v[i3])
    ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
    return zout, (e, a * Float64(muladd(hm, kx * kx, Gm)), a * Float64(muladd(hm, ky * ky, Gm)),
                  a * Float64(muladd(hm, kz * kz, Gm)),
                  (ny1 | ny2) ? 0.0 : a * Float64(hm * kx * ky),
                  (ny1 | ny3) ? 0.0 : a * Float64(hm * kx * kz),
                  (ny2 | ny3) ? 0.0 : a * Float64(hm * ky * kz))
end

function _useries_factored_kspace_mul_kernel!(spec::CuDeviceVector{Complex{T}},
                                              Ex::CuDeviceMatrix{T}, Ey::CuDeviceMatrix{T}, Ez::CuDeviceMatrix{T},
                                              neg_a2::CuDeviceVector{T},
                                              kx_v::CuDeviceVector{T}, ky_v::CuDeviceVector{T}, kz_v::CuDeviceVector{T},
                                              acc::CuDeviceVector{Float64},
                                              K1::Int32, K2::Int32, K3::Int32, nterms::Int32,
                                              ::Val{ENERGY}, ::Val{VIRIAL}) where {T,ENERGY,VIRIAL}
    Ex = _const_ro(Ex); Ey = _const_ro(Ey); Ez = _const_ro(Ez); neg_a2 = _const_ro(neg_a2)
    kx_v = _const_ro(kx_v); ky_v = _const_ro(ky_v); kz_v = _const_ro(kz_v)
    K1h = (K1 >> Int32(1)) + Int32(1); nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    vals = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if idx <= nmodes
        z0 = idx - Int32(1)
        rest = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, z0), reinterpret(UInt32, K1h)))
        m1 = z0 - rest * K1h
        m3 = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, rest), reinterpret(UInt32, K2)))
        m2 = rest - m3 * K2
        zout, vals = _useries_mode_eval((@inbounds spec[idx]), Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v,
                                        m1, m2, m3, K1, K2, K3, nterms, Val(ENERGY), Val(VIRIAL))
        @inbounds spec[idx] = zout
    end
    ENERGY && (VIRIAL ? _block_accumulate7!(acc, vals) : _block_accumulate1!(acc, vals[1]))
    return
end

function _useries_factored_kspace_mul_cpu!(spec::AbstractVector{Complex{T}}, plan::USeriesFactoredPlan{T},
                                           acc::AbstractVector{Float64}, compute_energy::Bool, virial::Bool) where {T}
    K1, K2, K3 = Int32.(plan.mesh); K1h = (K1 >> Int32(1)) + Int32(1); K = Int32(plan.nterms)
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    ve = Val(compute_energy); vv = Val(virial)
    @inbounds for m3 in Int32(0):(K3 - Int32(1)), m2 in Int32(0):(K2 - Int32(1)), m1 in Int32(0):(K1h - Int32(1))
        idx = Int(m1 + K1h * (m2 + K2 * m3) + Int32(1))
        zout, vals = _useries_mode_eval(spec[idx], plan.Ex, plan.Ey, plan.Ez, plan.neg_a2,
                                        plan.kx, plan.ky, plan.kz, m1, m2, m3, K1, K2, K3, K, ve, vv)
        spec[idx] = zout
        if compute_energy
            e += vals[1]; v1 += vals[2]; v2 += vals[3]; v3 += vals[4]; v4 += vals[5]; v5 += vals[6]; v6 += vals[7]
        end
    end
    compute_energy && (acc[1] = e; acc[2] = v1; acc[3] = v2; acc[4] = v3; acc[5] = v4; acc[6] = v5; acc[7] = v6)
    return spec
end

"""
    useries_factored_kspace_mul!(spec, plan::USeriesFactoredPlan, acc; compute_energy=false, virial=false)

Multiply R2C spectrum `spec` in place by the 1D-factored u-series influence kernel
(`0` 3D `G`/`Vc` reads), optionally reducing energy (`acc[1]`) and 6-virial (`acc[2:7]`).
"""
function useries_factored_kspace_mul!(spec::CuArray{Complex{T}}, plan::USeriesFactoredPlan{T},
                                      acc::CuArray{Float64,1};
                                      compute_energy::Bool=false, virial::Bool=false) where {T}
    K1, K2, K3 = Int32.(plan.mesh); nmodes = Int((K1 >> Int32(1) + Int32(1)) * K2 * K3)
    do_vir = compute_energy && virial; compute_energy && fill!(acc, 0.0)
    @cuda threads=256 blocks=cld(nmodes, 256) _useries_factored_kspace_mul_kernel!(
        reshape(spec, :), plan.Ex, plan.Ey, plan.Ez, plan.neg_a2, plan.kx, plan.ky, plan.kz,
        acc, K1, K2, K3, Int32(plan.nterms), Val(compute_energy), Val(do_vir))
    return spec
end
useries_factored_kspace_mul!(spec::AbstractArray{Complex{T}}, plan::USeriesFactoredPlan{T},
                             acc::AbstractVector{Float64}; compute_energy::Bool=false, virial::Bool=false) where {T} =
    _useries_factored_kspace_mul_cpu!(reshape(spec, :), plan, acc, compute_energy, compute_energy && virial)

# Fused CompactFFT Z-pencil forward + 1D-factored u-series solve + Z-pencil backward (0 B spill)
@inline function _useries_z_smem_solve!(sbuf::CuDeviceVector{Complex{T}},
                                        Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v,
                                        kx_start::Int32, chunk_len::Int32, y::Int32,
                                        K1::Int32, K2::Int32, nterms::Int32,
                                        ::Val{TX}, ::Val{K3V}, ::Val{ENERGY}, ::Val{VIRIAL}) where {T,TX,K3V,ENERGY,VIRIAL}
    tid = threadIdx().x - Int32(1); nt = blockDim().x
    mask_x = Int32(TX - 1); shift_x = Int32(trailing_zeros(TX)); K3 = Int32(K3V)
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    total = Int32(TX * K3V); idx = tid
    @inbounds while idx < total
        lx = idx & mask_x
        if lx < chunk_len
            kz = idx >> shift_x; p_pos = (kz << shift_x) + lx + Int32(1)
            zout, vals = _useries_mode_eval(sbuf[p_pos], Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v,
                                            kx_start + lx, y, kz, K1, K2, K3, nterms, Val(ENERGY), Val(VIRIAL))
            sbuf[p_pos] = zout
            if ENERGY
                e += vals[1]; v1 += vals[2]; v2 += vals[3]; v3 += vals[4]; v4 += vals[5]; v5 += vals[6]; v6 += vals[7]
            end
        end
        idx += nt
    end
    sync_threads()
    return (e, v1, v2, v3, v4, v5, v6)
end

@generated function _useries_pencil_z_run!(spec::CuDeviceVector{Complex{T}}, g_base::Int32, g_stride::Int32,
                                           kx_start::Int32, chunk_len::Int32, y::Int32,
                                           K1::Int32, K2::Int32, nterms::Int32,
                                           Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v, tw,
                                           ::Val{TX}, ::Val{N}, ::Val{F},
                                           ::Val{ENERGY}, ::Val{VIRIAL}) where {T,TX,N,F,ENERGY,VIRIAL}
    ns = length(F); bufsz = TX * N
    exs = Expr[
        :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)),
        :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))),
        :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[1])), Val(-1))),
    ]
    m = F[1]; ping = true
    for k in 2:ns
        R = F[k]; q = N ÷ (R * m); dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
        push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val(-1))))
        m *= R; ping = !ping
    end
    sbuf = ping ? :buf0 : :buf1
    push!(exs, :(vals = _useries_z_smem_solve!($sbuf, Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v,
                                               kx_start, chunk_len, y, K1, K2, nterms,
                                               Val($TX), Val($N), Val($ENERGY), Val($VIRIAL))))
    mb = 1
    for k in 1:(ns - 1)
        R = F[k]; q = N ÷ (R * mb); dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
        push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($mb), Val($q), Val($R), Val(1))))
        mb *= R; ping = !ping
    end
    push!(exs, :(_pencil_stage_s2g!(spec, $(ping ? :buf0 : :buf1), g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[ns])), Val(1))))
    push!(exs, :(return vals))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

function _useries_pencil_z_solve_kernel!(spec::CuDeviceVector{Complex{T}},
                                         Ex::CuDeviceMatrix{T}, Ey::CuDeviceMatrix{T}, Ez::CuDeviceMatrix{T},
                                         neg_a2::CuDeviceVector{T},
                                         kx_v::CuDeviceVector{T}, ky_v::CuDeviceVector{T}, kz_v::CuDeviceVector{T},
                                         acc::CuDeviceVector{Float64}, tw_z::CuDeviceVector{Complex{T}},
                                         nterms::Int32,
                                         ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                         ::Val{ENERGY}, ::Val{VIRIAL}) where {T,EVENX,FX,FY,FZ,TX,ENERGY,VIRIAL}
    vK1, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _useries_pencil_z_body!(spec, Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v, acc, tw_z, nterms,
                            vK1, vK1h, vK2, vK3, vNTX, Val(FZ), Val(TX), Val(ENERGY), Val(VIRIAL))
    return nothing
end

@inline function _useries_pencil_z_body!(spec::CuDeviceVector{Complex{T}},
                                         Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v, acc, tw_z, nterms::Int32,
                                         ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                         ::Val{FZ}, ::Val{TX}, ::Val{ENERGY}, ::Val{VIRIAL}) where {T,K1V,K1hV,K2V,K3V,NTXV,FZ,TX,ENERGY,VIRIAL}
    Ex = _const_ro(Ex); Ey = _const_ro(Ey); Ez = _const_ro(Ez); neg_a2 = _const_ro(neg_a2)
    kx_v = _const_ro(kx_v); ky_v = _const_ro(ky_v); kz_v = _const_ro(kz_v); tw_z = _const_ro(tw_z)
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V)
    bid = blockIdx().x - Int32(1); y = bid ÷ Int32(NTXV); cx = bid - y * Int32(NTXV)
    kx_start = cx * Int32(TX); chunk_len = min(Int32(TX), K1h - kx_start)
    vals = _useries_pencil_z_run!(spec, y * K1h + kx_start, K1h * K2, kx_start, chunk_len, y, K1, K2, nterms,
                                  Ex, Ey, Ez, neg_a2, kx_v, ky_v, kz_v, tw_z,
                                  Val(TX), Val(K3V), Val(FZ), Val(ENERGY), Val(VIRIAL))
    ENERGY && (VIRIAL ? _block_accumulate7!(acc, vals) : _block_accumulate1!(acc, vals[1]))
    return nothing
end

"""
    useries_factored_fft_convolve!(fft_plan::CompactPencilFFTPlan, plan::USeriesFactoredPlan,
                                   grid_flat, spec_flat, acc, compute_energy; virial=compute_energy)

End-to-end 3D u-series convolution fusing the 1D-factored k-space solve into the
CompactFFT Z-pencil kernel (zero 3D `G`/`Vc` DRAM reads, 3 kernel launches).
"""
function useries_factored_fft_convolve!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                        plan::USeriesFactoredPlan{T},
                                        grid_flat::CuArray{T,1}, spec_flat::CuArray{Complex{T},1},
                                        acc::CuArray{Float64,1}, compute_energy::Bool;
                                        virial::Bool=compute_energy) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE}
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(1))
    bz = cld(Int(p.K1) ÷ 2 + 1, TX) * Int(p.K2); do_vir = compute_energy && virial
    tz = do_vir ? p.threads_z_vir : p.threads_z; smem_z = 2 * TX * Int(p.K3) * sizeof(Complex{T})
    compute_energy && fill!(acc, 0.0)
    k = @cuda launch=false _useries_pencil_z_solve_kernel!(
        spec_flat, plan.Ex, plan.Ey, plan.Ez, plan.neg_a2, plan.kx, plan.ky, plan.kz,
        acc, p.tw_z, Int32(plan.nterms), Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
        Val(compute_energy), Val(do_vir))
    _configure_compact_smem!(k, smem_z)
    k(spec_flat, plan.Ex, plan.Ey, plan.Ez, plan.neg_a2, plan.kx, plan.ky, plan.kz,
      acc, p.tw_z, Int32(plan.nterms), Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
      Val(compute_energy), Val(do_vir); threads=tz, blocks=bz, shmem=smem_z)
    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, Val(1))
    return nothing
end

# ------------------------------------------------------------------------------
# (B) `USeriesSeparablePlan` — Direct 1D-X -> 1D-Y -> 1D-Z Real-Space Convolution
# ------------------------------------------------------------------------------

"""
    USeriesSeparablePlan{T,V1,V2,V4,VF}

Direct real-space separable circular convolution plan (Eqs. 31–32, zero 3D FFT!) for
small grids (`max(mesh) <= 48`) storing per-term 1D kernels `hx, hy, hz` (and 1st/2nd
moment derivative kernels for exact 6-component virial).
"""
mutable struct USeriesSeparablePlan{T<:AbstractFloat,V1<:AbstractVector{T},V2<:AbstractMatrix{T},
                                    V4<:AbstractArray{T,4},VF<:AbstractVector{Float64}}
    mesh::NTuple{3,Int}; box::NTuple{3,Float64}; C::Float64; tol::Float64; nterms::Int
    a2::Vector{Float64}; cj::Vector{Float64}; D1::Vector{Float64}; D2::Vector{Float64}; D3::Vector{Float64}
    hx::V2; hy::V2; hz::V2; hx1::V2; hy1::V2; hz1::V2; hx2::V2; hy2::V2; hz2::V2
    neg_a2::V1; tmp_xy::V4; qsum::VF
end

function _build_all_sep_kernels(::Type{T}, a2::Vector{Float64}, cj::Vector{Float64},
                                D1::Vector{Float64}, D2::Vector{Float64}, D3::Vector{Float64},
                                mesh::NTuple{3,Int}, box::NTuple{3,Float64}, C::Float64) where {T<:AbstractFloat}
    K1, K2, K3 = mesh; K = length(a2); CoverV = C / (box[1] * box[2] * box[3])
    hx, hx1, hx2 = _build_sep_axis_kernels(T, K1, box[1], D1, a2, Float64[CoverV * cj[j] for j in 1:K])
    hy, hy1, hy2 = _build_sep_axis_kernels(T, K2, box[2], D2, a2, ones(Float64, K))
    hz, hz1, hz2 = _build_sep_axis_kernels(T, K3, box[3], D3, a2, ones(Float64, K))
    return hx, hy, hz, hx1, hy1, hz1, hx2, hy2, hz2, T.(-a2)
end

function USeriesSeparablePlan(split::Union{USeriesSplit,USeriesDispersionSplit},
                              window::AbstractWindow, mesh::NTuple{3,Int},
                              box::NTuple{3,<:Real}, C::Real=(split isa USeriesDispersionSplit ? -1.0 : 1.0);
                              T::Type{<:AbstractFloat}=Float32, tol::Real=1e-12, device::Bool=CUDA.functional())
    K1, K2, K3 = mesh
    all(k -> 2 <= k <= _USERIES_SEP_MAX_DIM, mesh) ||
        throw(ArgumentError("USeriesSeparablePlan requires 2 <= K <= $(_USERIES_SEP_MAX_DIM); got $(mesh)."))
    boxF = ntuple(d -> Float64(box[d]), Val(3))
    D1 = window_deconvolution(window, K1); D2 = window_deconvolution(window, K2); D3 = window_deconvolution(window, K3)
    a2, cj = _useries_kspace_terms(split, maximum(boxF), Float64(tol))
    hx, hy, hz, hx1, hy1, hz1, hx2, hy2, hz2, neg_a2 = _build_all_sep_kernels(T, a2, cj, D1, D2, D3, mesh, boxF, Float64(C))
    K = length(a2)
    return USeriesSeparablePlan(mesh, boxF, Float64(C), Float64(tol), K, a2, cj, D1, D2, D3,
                                _to_arr(hx, device), _to_arr(hy, device), _to_arr(hz, device),
                                _to_arr(hx1, device), _to_arr(hy1, device), _to_arr(hz1, device),
                                _to_arr(hx2, device), _to_arr(hy2, device), _to_arr(hz2, device),
                                _to_arr(neg_a2, device),
                                device ? CUDA.zeros(T, K1, K2, K3, K) : zeros(T, K1, K2, K3, K),
                                device ? CUDA.zeros(Float64, 1) : zeros(Float64, 1))
end

"""
    refresh_useries_separable_plan!(plan::USeriesSeparablePlan, box)

Recompute 1D real-space Gaussian convolution kernels for a new orthorhombic `box`.
"""
function refresh_useries_separable_plan!(plan::USeriesSeparablePlan{T}, box::NTuple{3,<:Real}) where {T}
    boxF = ntuple(d -> Float64(box[d]), Val(3)); plan.box = boxF
    hx, hy, hz, hx1, hy1, hz1, hx2, hy2, hz2, neg_a2 =
        _build_all_sep_kernels(T, plan.a2, plan.cj, plan.D1, plan.D2, plan.D3, plan.mesh, boxF, plan.C)
    copyto!(plan.hx, hx); copyto!(plan.hy, hy); copyto!(plan.hz, hz)
    copyto!(plan.hx1, hx1); copyto!(plan.hy1, hy1); copyto!(plan.hz1, hz1)
    copyto!(plan.hx2, hx2); copyto!(plan.hy2, hy2); copyto!(plan.hz2, hz2); copyto!(plan.neg_a2, neg_a2)
    return plan
end

# GPU Kernel B0: total grid charge reduction into qsum[1] (exact k = 0 removal)
function _useries_sep_sum_kernel!(qsum::CuDeviceVector{Float64}, grid::CuDeviceVector{T}, n3::Int32) where {T}
    grid = _const_ro(grid); idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s = 0.0; stride = blockDim().x * gridDim().x
    @inbounds while idx <= n3; s += Float64(grid[idx]); idx += stride; end
    _block_accumulate1!(qsum, s); return
end

# GPU Kernel B1: fused 1D-X -> 1D-Y circular SMEM convolution across K terms (blocks = K3)
function _useries_sep_xy_kernel!(tmp_xy::CuDeviceVector{T}, grid::CuDeviceVector{T},
                                 hx::CuDeviceMatrix{T}, hy::CuDeviceMatrix{T}, qsum::CuDeviceVector{Float64},
                                 K1::Int32, K2::Int32, K3::Int32, nterms::Int32, ::Val{NEUTRAL}) where {T,NEUTRAL}
    grid = _const_ro(grid); hx = _const_ro(hx); hy = _const_ro(hy); qsum = _const_ro(qsum)
    k12 = K1 * K2; n3 = k12 * K3
    s_in = @inbounds CuDynamicSharedArray(T, Int(k12), 0)
    s_tmp = @inbounds CuDynamicSharedArray(T, Int(k12), Int(k12) * sizeof(T))
    s_kx = @inbounds CuDynamicSharedArray(T, Int(K1), Int(2 * k12) * sizeof(T))
    s_ky = @inbounds CuDynamicSharedArray(T, Int(K2), Int(2 * k12 + K1) * sizeof(T))
    z = blockIdx().x - Int32(1); tid = threadIdx().x - Int32(1); nt = blockDim().x
    mean_v = NEUTRAL ? zero(T) : T((@inbounds qsum[1]) / Float64(n3))
    z_off = z * k12; idx = tid
    @inbounds while idx < k12; s_in[idx + Int32(1)] = grid[z_off + idx + Int32(1)] - mean_v; idx += nt; end
    sync_threads()
    @inbounds for j in Int32(1):nterms
        i = tid; while i < K1; s_kx[i + Int32(1)] = hx[i + Int32(1), j]; i += nt; end
        i = tid; while i < K2; s_ky[i + Int32(1)] = hy[i + Int32(1), j]; i += nt; end
        sync_threads()
        idx = tid
        while idx < k12
            y = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx), reinterpret(UInt32, K1)))
            x = idx - y * K1; row = y * K1; acc = zero(T)
            for l in Int32(0):(K1 - Int32(1))
                d = x - l; d = ifelse(d < Int32(0), d + K1, d)
                acc = muladd(s_in[row + l + Int32(1)], s_kx[d + Int32(1)], acc)
            end
            s_tmp[idx + Int32(1)] = acc; idx += nt
        end
        sync_threads()
        j_off = (j - Int32(1)) * n3 + z_off; idx = tid
        while idx < k12
            y = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx), reinterpret(UInt32, K1)))
            x = idx - y * K1; acc = zero(T)
            for l in Int32(0):(K2 - Int32(1))
                d = y - l; d = ifelse(d < Int32(0), d + K2, d)
                acc = muladd(s_tmp[l * K1 + x + Int32(1)], s_ky[d + Int32(1)], acc)
            end
            tmp_xy[j_off + idx + Int32(1)] = acc; idx += nt
        end
        j < nterms && sync_threads()
    end
    return
end

@inline function _sep_z_load!(s_col, s_kz, tmp_xy, hz, j::Int32, j_off::Int32, k12::Int32,
                              K3::Int32, tile::Int32, xlen::Int32, tid::Int32, nt::Int32,
                              mask_x::Int32, shift_x::Int32)
    T = eltype(s_col)
    i = tid; @inbounds while i < K3; s_kz[i + Int32(1)] = hz[i + Int32(1), j]; i += nt; end
    idx = tid
    @inbounds while idx < tile
        lx = idx & mask_x; z = idx >> shift_x
        s_col[idx + Int32(1)] = lx < xlen ? tmp_xy[j_off + z * k12 + lx + Int32(1)] : zero(T)
        idx += nt
    end
    sync_threads()
    return nothing
end

# GPU Kernel B2: 1D-Z circular SMEM convolution + term accumulation -> grid (+ optional energy)
function _useries_sep_z_accum_kernel!(grid::CuDeviceVector{T}, tmp_xy::CuDeviceVector{T},
                                      hz::CuDeviceMatrix{T}, acc_out::CuDeviceVector{Float64},
                                      K1::Int32, K2::Int32, K3::Int32, nterms::Int32,
                                      ::Val{TX}, ::Val{ENERGY}) where {T,TX,ENERGY}
    tmp_xy = _const_ro(tmp_xy); hz = _const_ro(hz); k12 = K1 * K2; n3 = k12 * K3
    mask_x = Int32(TX - 1); shift_x = Int32(trailing_zeros(TX))
    ntx = (K1 + mask_x) >> shift_x; bid = blockIdx().x - Int32(1)
    y = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, bid), reinterpret(UInt32, ntx)))
    cx = bid - y * ntx; x0 = cx * Int32(TX); xlen = min(Int32(TX), K1 - x0)
    tile = Int32(TX) * K3; tid = threadIdx().x - Int32(1); nt = blockDim().x
    s_col = @inbounds CuDynamicSharedArray(T, Int(tile), 0)
    s_acc = @inbounds CuDynamicSharedArray(T, Int(tile), Int(tile) * sizeof(T))
    s_kz = @inbounds CuDynamicSharedArray(T, Int(K3), Int(2 * tile) * sizeof(T))
    idx = tid; @inbounds while idx < tile; s_acc[idx + Int32(1)] = zero(T); idx += nt; end
    sync_threads()
    base_g = y * K1 + x0
    @inbounds for j in Int32(1):nterms
        _sep_z_load!(s_col, s_kz, tmp_xy, hz, j, (j - Int32(1)) * n3 + base_g, k12, K3, tile, xlen, tid, nt, mask_x, shift_x)
        idx = tid
        while idx < tile
            lx = idx & mask_x
            if lx < xlen
                z = idx >> shift_x; v = s_acc[idx + Int32(1)]
                for l in Int32(0):(K3 - Int32(1))
                    d = z - l; d = ifelse(d < Int32(0), d + K3, d)
                    v = muladd(s_col[(l << shift_x) + lx + Int32(1)], s_kz[d + Int32(1)], v)
                end
                s_acc[idx + Int32(1)] = v
            end
            idx += nt
        end
        j < nterms && sync_threads()
    end
    sync_threads()
    e_loc = 0.0; idx = tid
    @inbounds while idx < tile
        lx = idx & mask_x
        if lx < xlen
            z = idx >> shift_x; gidx = base_g + z * k12 + lx + Int32(1); phi = s_acc[idx + Int32(1)]
            ENERGY && (e_loc = muladd(0.5 * Float64(grid[gidx]), Float64(phi), e_loc))
            grid[gidx] = phi
        end
        idx += nt
    end
    ENERGY && _block_accumulate1!(acc_out, e_loc)
    return
end

# GPU Kernel B3: 1D-Z circular convolution + dot with original rho for exact virial component `comp`
function _useries_sep_z_dot_kernel!(acc_out::CuDeviceVector{Float64}, grid::CuDeviceVector{T},
                                    tmp_xy::CuDeviceVector{T}, hz::CuDeviceMatrix{T},
                                    neg_a2::CuDeviceVector{T}, scale_sgn::Float64, comp::Int32,
                                    K1::Int32, K2::Int32, K3::Int32, nterms::Int32, ::Val{TX}) where {T,TX}
    grid = _const_ro(grid); tmp_xy = _const_ro(tmp_xy); hz = _const_ro(hz); neg_a2 = _const_ro(neg_a2)
    k12 = K1 * K2; n3 = k12 * K3; mask_x = Int32(TX - 1); shift_x = Int32(trailing_zeros(TX))
    ntx = (K1 + mask_x) >> shift_x; bid = blockIdx().x - Int32(1)
    y = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, bid), reinterpret(UInt32, ntx)))
    cx = bid - y * ntx; x0 = cx * Int32(TX); xlen = min(Int32(TX), K1 - x0); tile = Int32(TX) * K3
    s_col = @inbounds CuDynamicSharedArray(T, Int(tile), 0)
    s_kz = @inbounds CuDynamicSharedArray(T, Int(K3), Int(tile) * sizeof(T))
    tid = threadIdx().x - Int32(1); nt = blockDim().x
    base_g = y * K1 + x0; v_loc = 0.0
    @inbounds for j in Int32(1):nterms
        _sep_z_load!(s_col, s_kz, tmp_xy, hz, j, (j - Int32(1)) * n3 + base_g, k12, K3, tile, xlen, tid, nt, mask_x, shift_x)
        wj = scale_sgn * Float64(neg_a2[j]); idx = tid
        while idx < tile
            lx = idx & mask_x
            if lx < xlen
                z = idx >> shift_x; v = zero(T)
                for l in Int32(0):(K3 - Int32(1))
                    d = z - l; d = ifelse(d < Int32(0), d + K3, d)
                    v = muladd(s_col[(l << shift_x) + lx + Int32(1)], s_kz[d + Int32(1)], v)
                end
                v_loc = muladd(wj * Float64(grid[base_g + z * k12 + lx + Int32(1)]), Float64(v), v_loc)
            end
            idx += nt
        end
        j < nterms && sync_threads()
    end
    shared = CuStaticSharedArray(Float64, 32)
    lane = (tid & Int32(31)) + Int32(1); warp = (tid >> Int32(5)) + Int32(1); nwarps = (nt + Int32(31)) >> Int32(5)
    s = _warp_sum(v_loc); lane == Int32(1) && (@inbounds shared[warp] = s); sync_threads()
    if warp == Int32(1)
        t = _warp_sum(lane <= nwarps ? (@inbounds shared[lane]) : 0.0)
        lane == Int32(1) && (Definitions.@red acc_out[comp] += t)
    end
    return
end

function _useries_sep_add_diag_e_kernel!(acc::CuDeviceVector{Float64})
    threadIdx().x == Int32(1) && (@inbounds (e = acc[1]; acc[2] += e; acc[3] += e; acc[4] += e))
    return
end

function _sep_convolve_term_cpu(rho::Array{T,3}, hx::AbstractVector{T}, hy::AbstractVector{T}, hz::AbstractVector{T}) where {T}
    K1, K2, K3 = size(rho)
    t1 = Array{T,3}(undef, K1, K2, K3); t2 = Array{T,3}(undef, K1, K2, K3); out = Array{T,3}(undef, K1, K2, K3)
    @inbounds for z in 1:K3, y in 1:K2, x in 1:K1
        a = zero(T); for l in 1:K1; d = x - l; d < 0 && (d += K1); a = muladd(rho[l, y, z], hx[d + 1], a); end; t1[x, y, z] = a
    end
    @inbounds for z in 1:K3, y in 1:K2, x in 1:K1
        a = zero(T); for l in 1:K2; d = y - l; d < 0 && (d += K2); a = muladd(t1[x, l, z], hy[d + 1], a); end; t2[x, y, z] = a
    end
    @inbounds for z in 1:K3, y in 1:K2, x in 1:K1
        a = zero(T); for l in 1:K3; d = z - l; d < 0 && (d += K3); a = muladd(t2[x, y, l], hz[d + 1], a); end; out[x, y, z] = a
    end
    return out
end

function _useries_sep_realspace_cpu!(grid::Array{T,3}, plan::USeriesSeparablePlan{T}, acc::AbstractVector{Float64},
                                     compute_energy::Bool, virial::Bool, neutral::Bool) where {T}
    K1, K2, K3 = plan.mesh; K = plan.nterms; rho_orig = copy(grid)
    rho = neutral ? rho_orig : (rho_orig .- T(sum(Float64, rho_orig) / Float64(K1 * K2 * K3)))
    phi = zeros(T, K1, K2, K3); v = zeros(Float64, 6)
    dot64(a, b) = sum(Float64(a[i]) * Float64(b[i]) for i in eachindex(a))
    @inbounds for j in 1:K
        hxj = view(plan.hx, :, j); hyj = view(plan.hy, :, j); hzj = view(plan.hz, :, j)
        phi .+= _sep_convolve_term_cpu(rho, hxj, hyj, hzj)
        if compute_energy && virial
            na2 = 0.5 * Float64(plan.neg_a2[j])
            v[1] += na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, view(plan.hx2, :, j), hyj, hzj))
            v[2] += na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, hxj, view(plan.hy2, :, j), hzj))
            v[3] += na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, hxj, hyj, view(plan.hz2, :, j)))
            v[4] -= na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, view(plan.hx1, :, j), view(plan.hy1, :, j), hzj))
            v[5] -= na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, view(plan.hx1, :, j), hyj, view(plan.hz1, :, j)))
            v[6] -= na2 * dot64(rho_orig, _sep_convolve_term_cpu(rho, hxj, view(plan.hy1, :, j), view(plan.hz1, :, j)))
        end
    end
    if compute_energy
        e = 0.5 * dot64(rho_orig, phi); acc[1] = e
        if virial; acc[2] = e + v[1]; acc[3] = e + v[2]; acc[4] = e + v[3]; acc[5] = v[4]; acc[6] = v[5]; acc[7] = v[6]
        else; acc[2:7] .= 0.0; end
    end
    copyto!(grid, phi); return grid
end

"""
    useries_separable_realspace_convolve!(grid, plan::USeriesSeparablePlan, acc;
                                          compute_energy=false, virial=false, neutral=false)

Direct 1D-X -> 1D-Y -> 1D-Z real-space circular Gaussian convolution (zero 3D FFT!),
overwriting `grid` with the convolved potential. Matches 3D FFT u-series deconvolution
to machine precision in potential, energy (`acc[1]`), and 6-virial (`acc[2:7]`).
"""
function useries_separable_realspace_convolve!(grid::CuArray{T,3}, plan::USeriesSeparablePlan{T},
                                               acc::CuArray{Float64,1}; compute_energy::Bool=false,
                                               virial::Bool=false, neutral::Bool=false) where {T}
    K1, K2, K3 = Int32.(plan.mesh); K = Int32(plan.nterms); gf = reshape(grid, :); tf = reshape(plan.tmp_xy, :)
    n3 = K1 * K2 * K3; k12 = K1 * K2; do_vir = compute_energy && virial
    compute_energy && fill!(acc, 0.0)
    if !neutral
        fill!(plan.qsum, 0.0)
        @cuda threads=256 blocks=min(64, cld(Int(n3), 256)) _useries_sep_sum_kernel!(plan.qsum, gf, n3)
    end
    thr_xy = min(256, max(64, cld(Int(k12), 32) * 32)); smem_xy = (2 * Int(k12) + Int(K1) + Int(K2)) * sizeof(T)
    TX = 16; bz = cld(Int(K1), TX) * Int(K2); thr_z = min(256, max(64, cld(TX * Int(K3), 32) * 32))
    smem_z = (2 * TX * Int(K3) + Int(K3)) * sizeof(T); smem_zd = (TX * Int(K3) + Int(K3)) * sizeof(T)
    if do_vir
        for (hx_op, hy_op, hz_op, sgn, comp) in ((plan.hx2, plan.hy, plan.hz, 0.5, Int32(2)),
                                                 (plan.hx, plan.hy2, plan.hz, 0.5, Int32(3)),
                                                 (plan.hx1, plan.hy1, plan.hz, -0.5, Int32(5)),
                                                 (plan.hx1, plan.hy, plan.hz1, -0.5, Int32(6)),
                                                 (plan.hx, plan.hy1, plan.hz1, -0.5, Int32(7)))
            @cuda threads=thr_xy blocks=Int(K3) shmem=smem_xy _useries_sep_xy_kernel!(tf, gf, hx_op, hy_op, plan.qsum, K1, K2, K3, K, Val(neutral))
            @cuda threads=thr_z blocks=bz shmem=smem_zd _useries_sep_z_dot_kernel!(acc, gf, tf, hz_op, plan.neg_a2, sgn, comp, K1, K2, K3, K, Val(TX))
        end
    end
    @cuda threads=thr_xy blocks=Int(K3) shmem=smem_xy _useries_sep_xy_kernel!(tf, gf, plan.hx, plan.hy, plan.qsum, K1, K2, K3, K, Val(neutral))
    do_vir && (@cuda threads=thr_z blocks=bz shmem=smem_zd _useries_sep_z_dot_kernel!(acc, gf, tf, plan.hz2, plan.neg_a2, 0.5, Int32(4), K1, K2, K3, K, Val(TX)))
    @cuda threads=thr_z blocks=bz shmem=smem_z _useries_sep_z_accum_kernel!(gf, tf, plan.hz, acc, K1, K2, K3, K, Val(TX), Val(compute_energy))
    do_vir && (@cuda threads=1 blocks=1 _useries_sep_add_diag_e_kernel!(acc))
    return grid
end
useries_separable_realspace_convolve!(grid::Array{T,3}, plan::USeriesSeparablePlan{T}, acc::AbstractVector{Float64};
                                      compute_energy::Bool=false, virial::Bool=false, neutral::Bool=false) where {T} =
    _useries_sep_realspace_cpu!(grid, plan, acc, compute_energy, compute_energy && virial, neutral)
