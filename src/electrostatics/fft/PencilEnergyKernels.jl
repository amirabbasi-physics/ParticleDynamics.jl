# ==============================================================================
#   SMEM Stockham MC Split Forward-Energy & Backward-From-Spec Pencil Kernels
# ==============================================================================
# General SMEM Stockham counterparts to `PencilWarpKernels` covering ALL smooth
# dimensions 4..128 (including small N <= 10, odd meshes, Float64, and SWAPYZ
# fallbacks):
#   1. `_pencil_z_fwd_energy_kernel!`: Fwd Z/Y FFT -> writes UNSCALED forward 3D
#      spectrum back to `spec` AND reduces octant energy (and optional virials).
#   2. `_pencil_z_bwd_from_spec_kernel!`: multiplies precomputed unscaled `spec`
#      by `G_oct` on load + backward Z/Y IFFT in-place.
#   3. `_pencil_z_swapyz_solve_bwd_kernel!`: SMEM fused solve+bwd along Y when
#      `SWAPYZ == true` falls back from warp mode (e.g. Float64 / large virial).

@inline function _pencil_smem_axis_geom(::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                        ::Val{TX}, ::Val{DUAL}, ::Val{SWAPYZ}) where {K1hV,K2V,K3V,NTXV,TX,DUAL,SWAPYZ}
    K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    bid = blockIdx().x - Int32(1)
    n_out = SWAPYZ ? K3 : K2
    out_tiles = n_out * Int32(NTXV)
    ch = DUAL ? (bid ÷ out_tiles) : Int32(0)
    rem_b = DUAL ? (bid - ch * out_tiles) : bid
    outer = rem_b ÷ Int32(NTXV)
    cx = rem_b - outer * Int32(NTXV)
    kx_start = cx * Int32(TX)
    chunk_len = min(Int32(TX), K1h - kx_start)
    K2h = (K2 >> Int32(1)) + Int32(1)
    if SWAPYZ
        neg_out = outer > (K3 >> Int32(1))
        kz_o = neg_out ? (K3 - outer) : outer
        g_stride = K1h
        g_base = (ch * K3 + outer) * K2 * K1h + kx_start
        g_stride_oct = K1h
        m_base_oct = kz_o * K1h * K2h + kx_start
    else
        neg_out = outer > (K2 >> Int32(1))
        ky_o = neg_out ? (K2 - outer) : outer
        g_stride = K1h * K2
        g_base = ch * g_stride * K3 + outer * K1h + kx_start
        g_stride_oct = K1h * K2h
        m_base_oct = ky_o * K1h + kx_start
    end
    return ch, neg_out, kx_start, chunk_len, g_base, g_stride, m_base_oct, g_stride_oct
end

# Store UNSCALED forward spectrum tuple `y` directly to global `spec` while accumulating
# octant energy `et` (never touches Vc).
function _gen_unscaled_energy_store_expr(R::Int, N::Int, M::Int, DUAL::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    rh = R ÷ 2; nh = N >> 1
    for r in 0:(R - 1)
        if r < rh
            push!(ex.args, :(kz_o = j + Int32($(r * M))))
        elseif iseven(R) || r > rh
            push!(ex.args, :(kz_o = Int32($(N - r * M)) - j))
        else
            push!(ex.args, :(kz_r = j + Int32($(r * M))), :(kz_o = kz_r > Int32($nh) ? (Int32($N) - kz_r) : kz_r))
        end
        push!(ex.args, :(mr = m_lx + kz_o * g_stride_oct), :(yr = y[$(r + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        push!(ex.args, :(et = muladd(abs2(yr), Gm, et)))
        push!(ex.args, :(@inbounds spec[out0 + Int32($r) * ostep] = yr))
    end
    push!(ex.args, :(return et))
    return ex
end

@generated _unscaled_energy_store_tuple!(spec, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}},
                                         m_lx::Int32, g_stride_oct::Int32, j::Int32,
                                         Gq, Gd, ch::Int32, et::T,
                                         ::Val{N}, ::Val{M}, ::Val{DUAL}) where {R,T,N,M,DUAL} =
    _gen_unscaled_energy_store_expr(R, N, M, DUAL)

# Fused final forward stage (Q == 1): SMEM -> global unscaled `spec` + scalar energy (0 extra barriers).
@inline function _pencil_stage_fwd_energy_s2g!(spec::CuDeviceVector{Complex{T}}, src,
                                               g_base::Int32, g_stride::Int32,
                                               m_base_oct::Int32, g_stride_oct::Int32,
                                               kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool,
                                               ch::Int32, Gq, Gd, tw,
                                               ::Val{TX}, ::Val{N}, ::Val{M}, ::Val{R},
                                               ::Val{DUAL}) where {T,TX,N,M,R,DUAL}
    total = Int32(TX * M)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = Int32(M * TX)
    ostep = Int32(M) * g_stride
    et = zero(T)
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            j = b >> shift_x
            in0 = j * Int32(TX) + lx + Int32(1)
            out0 = g_base + j * g_stride + lx + Int32(1)
            m_lx = m_base_oct + lx + Int32(1)
            y = _bf_eval(src, in0, istep, j, tw, Val(R), Val(M), Val(-1))
            et = _unscaled_energy_store_tuple!(spec, out0, ostep, y, m_lx, g_stride_oct, j,
                                               Gq, Gd, ch, et, Val(N), Val(M), Val(DUAL))
        end
        b += nthreads
    end
    lx0 = tid & mask_x
    kx = kx_start + lx0
    w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
    return (lx0 < chunk_len) ? (w * Float64(et)) : 0.0
end

# Flat SMEM conjugate-paired pass for ENERGY && VIRIAL (handles both SWAPYZ and unscaled/scaled output).
@inline function _pencil_z_virial_axis_pass!(spec_or_sbuf::CuDeviceVector{Complex{T}},
                                             sbuf::CuDeviceVector{Complex{T}},
                                             g_base::Int32, g_stride::Int32,
                                             m_base_oct::Int32, g_stride_oct::Int32,
                                             neg_out::Bool, lx_s::Int32, tid_s::Int32,
                                             kx_start::Int32, k1half::Int32, even1::Bool,
                                             G, Vc, ::Val{TX}, ::Val{N},
                                             ::Val{WRITE_SPEC_UNSCALED}, ::Val{SWAPYZ}) where {T,TX,N,WRITE_SPEC_UNSCALED,SWAPYZ}
    shift_x = Int32(trailing_zeros(TX))
    Kh = Int32((N >> 1) + 1)
    et = zero(T); vt1 = zero(T); vt2 = zero(T); vt3 = zero(T); vt4 = zero(T); vt5 = zero(T); vt6 = zero(T)
    kp = tid_s >> shift_x
    kp_step = blockDim().x >> shift_x
    @inbounds while kp < Kh
        m_idx = m_base_oct + kp * g_stride_oct + lx_s + Int32(1)
        p_pos = (kp << shift_x) + lx_s + Int32(1)
        Gm = G[m_idx]
        v_pos = sbuf[p_pos]
        if WRITE_SPEC_UNSCALED
            spec_or_sbuf[g_base + kp * g_stride + lx_s + Int32(1)] = v_pos
        else
            sbuf[p_pos] = v_pos * Gm
        end
        a_sum = abs2(v_pos)
        a_dif = a_sum
        kp_c = Int32(N) - kp
        if (kp > Int32(0)) & (kp_c != kp)
            p_neg = (kp_c << shift_x) + lx_s + Int32(1)
            v_neg = sbuf[p_neg]
            if WRITE_SPEC_UNSCALED
                spec_or_sbuf[g_base + kp_c * g_stride + lx_s + Int32(1)] = v_neg
            else
                sbuf[p_neg] = v_neg * Gm
            end
            a_neg = abs2(v_neg)
            a_sum += a_neg
            a_dif -= a_neg
        end
        et = muladd(a_sum, Gm, et)
        vt1 = muladd(a_sum, Vc[1, m_idx], vt1); vt2 = muladd(a_sum, Vc[2, m_idx], vt2); vt3 = muladd(a_sum, Vc[3, m_idx], vt3)
        if SWAPYZ
            vt4 = muladd(a_dif, Vc[4, m_idx], vt4); vt5 = muladd(a_sum, Vc[5, m_idx], vt5); vt6 = muladd(a_dif, Vc[6, m_idx], vt6)
        else
            vt4 = muladd(a_sum, Vc[4, m_idx], vt4); vt5 = muladd(a_dif, Vc[5, m_idx], vt5); vt6 = muladd(a_dif, Vc[6, m_idx], vt6)
        end
        kp += kp_step
    end
    kx = kx_start + lx_s
    w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
    ws = neg_out ? -w : w
    if SWAPYZ
        return (w * Float64(et), w * Float64(vt1), w * Float64(vt2), w * Float64(vt3),
                w * Float64(vt4), ws * Float64(vt5), ws * Float64(vt6))
    else
        return (w * Float64(et), w * Float64(vt1), w * Float64(vt2), w * Float64(vt3),
                ws * Float64(vt4), w * Float64(vt5), ws * Float64(vt6))
    end
end

# Single-stage (N == R <= 10) energy/virial accumulation from unscaled tuple `y`.
function _gen_unscaled_reg_ev_expr(R::Int, VIRIAL::Bool, DUAL::Bool, SWAPYZ::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    function emit_single(r::Int)
        mr_ex = r == 0 ? :m0 : :(m0 + Int32($r) * g_stride_oct)
        push!(ex.args, :(mr = $mr_ex), :(yr = y[$(r + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        push!(ex.args, :(a = abs2(yr)), :(et = muladd(a, Gm, et)))
        if VIRIAL
            if DUAL
                push!(ex.args, :(@inbounds if ch == Int32(1)
                    vt1 = muladd(a, Vcd[1, mr], vt1); vt2 = muladd(a, Vcd[2, mr], vt2); vt3 = muladd(a, Vcd[3, mr], vt3)
                    vt4 = muladd(a, Vcd[4, mr], vt4); vt5 = muladd(a, Vcd[5, mr], vt5); vt6 = muladd(a, Vcd[6, mr], vt6)
                else
                    vt1 = muladd(a, Vcq[1, mr], vt1); vt2 = muladd(a, Vcq[2, mr], vt2); vt3 = muladd(a, Vcq[3, mr], vt3)
                    vt4 = muladd(a, Vcq[4, mr], vt4); vt5 = muladd(a, Vcq[5, mr], vt5); vt6 = muladd(a, Vcq[6, mr], vt6)
                end))
            else
                push!(ex.args, :(@inbounds begin
                    vt1 = muladd(a, Vcq[1, mr], vt1); vt2 = muladd(a, Vcq[2, mr], vt2); vt3 = muladd(a, Vcq[3, mr], vt3)
                    vt4 = muladd(a, Vcq[4, mr], vt4); vt5 = muladd(a, Vcq[5, mr], vt5); vt6 = muladd(a, Vcq[6, mr], vt6)
                end))
            end
        end
    end
    emit_single(0)
    for r in 1:((R - 1) ÷ 2)
        rc = R - r
        push!(ex.args, :(mr = m0 + Int32($r) * g_stride_oct), :(yp = y[$(r + 1)]), :(yn = y[$(rc + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        push!(ex.args, :(ap = abs2(yp)), :(an = abs2(yn)), :(asum = ap + an), :(et = muladd(asum, Gm, et)))
        if VIRIAL
            a4, a5 = SWAPYZ ? (:adif, :asum) : (:asum, :adif)
            push!(ex.args, :(adif = ap - an))
            if DUAL
                push!(ex.args, :(@inbounds if ch == Int32(1)
                    vt1 = muladd(asum, Vcd[1, mr], vt1); vt2 = muladd(asum, Vcd[2, mr], vt2); vt3 = muladd(asum, Vcd[3, mr], vt3)
                    vt4 = muladd($a4, Vcd[4, mr], vt4); vt5 = muladd($a5, Vcd[5, mr], vt5); vt6 = muladd(adif, Vcd[6, mr], vt6)
                else
                    vt1 = muladd(asum, Vcq[1, mr], vt1); vt2 = muladd(asum, Vcq[2, mr], vt2); vt3 = muladd(asum, Vcq[3, mr], vt3)
                    vt4 = muladd($a4, Vcq[4, mr], vt4); vt5 = muladd($a5, Vcq[5, mr], vt5); vt6 = muladd(adif, Vcq[6, mr], vt6)
                end))
            else
                push!(ex.args, :(@inbounds begin
                    vt1 = muladd(asum, Vcq[1, mr], vt1); vt2 = muladd(asum, Vcq[2, mr], vt2); vt3 = muladd(asum, Vcq[3, mr], vt3)
                    vt4 = muladd($a4, Vcq[4, mr], vt4); vt5 = muladd($a5, Vcq[5, mr], vt5); vt6 = muladd(adif, Vcq[6, mr], vt6)
                end))
            end
        end
    end
    iseven(R) && emit_single(R ÷ 2)
    push!(ex.args, :(return et, vt1, vt2, vt3, vt4, vt5, vt6))
    return ex
end

@generated _unscaled_ev_reg(y::NTuple{R,Complex{T}}, m0::Int32, g_stride_oct::Int32,
                            Gq, Vcq, Gd, Vcd, ch::Int32,
                            et::T, vt1::T, vt2::T, vt3::T, vt4::T, vt5::T, vt6::T,
                            ::Val{VIRIAL}, ::Val{DUAL}, ::Val{SWAPYZ}) where {R,T,VIRIAL,DUAL,SWAPYZ} =
    _gen_unscaled_reg_ev_expr(R, VIRIAL, DUAL, SWAPYZ)

@generated function _pencil_z_fwd_energy_run!(spec::CuDeviceVector{Complex{T}},
                                              g_base::Int32, g_stride::Int32,
                                              m_base_oct::Int32, g_stride_oct::Int32, neg_out::Bool,
                                              kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool,
                                              ch::Int32, Gq, Vcq, Gd, Vcd, acc, tw,
                                              ::Val{TX}, ::Val{N}, ::Val{F},
                                              ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL},
                                              ::Val{SWAPYZ}) where {T,TX,N,F,ENERGY,VIRIAL,DUAL,SWAPYZ}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        R1 = F[1]
        push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
        push!(exs, :(tid = threadIdx().x - Int32(1)))
        push!(exs, :(if tid < chunk_len
            in0 = g_base + tid + Int32(1)
            y = _bf_eval(spec, in0, g_stride, Int32(0), tw, Val($R1), Val(1), Val(-1))
            _store_tuple!(spec, in0, g_stride, y)
            if $ENERGY
                m0 = m_base_oct + tid + Int32(1)
                et = zero($T); vt1 = zero($T); vt2 = zero($T); vt3 = zero($T); vt4 = zero($T); vt5 = zero($T); vt6 = zero($T)
                et, vt1, vt2, vt3, vt4, vt5, vt6 = _unscaled_ev_reg(
                    y, m0, g_stride_oct, Gq, Vcq, Gd, Vcd, ch,
                    et, vt1, vt2, vt3, vt4, vt5, vt6, Val($VIRIAL), Val($DUAL), Val($SWAPYZ))
                kx = kx_start + tid
                w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                e = w * Float64(et)
                if $VIRIAL
                    ws = neg_out ? -w : w
                    v1 = w * Float64(vt1); v2 = w * Float64(vt2); v3 = w * Float64(vt3)
                    v4 = $SWAPYZ ? (w * Float64(vt4)) : (ws * Float64(vt4))
                    v5 = $SWAPYZ ? (ws * Float64(vt5)) : (w * Float64(vt5))
                    v6 = ws * Float64(vt6)
                end
            end
        end))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        if ns > 2 || (ENERGY && VIRIAL)
            push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
        end
        R1 = F[1]
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R1), Val(-1))))
        m = R1; ping = true
        for k in 2:(ns - 1)
            R = F[k]; q = N ÷ (R * m)
            dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
            push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val(-1))))
            m *= R; ping = !ping
        end
        Rs = F[ns]
        src_sym = ping ? :buf0 : :buf1
        if ENERGY && VIRIAL
            dst_sym = ping ? :buf1 : :buf0
            push!(exs, :(_pencil_stockham_stage!($dst_sym, $src_sym, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val(1), Val($Rs), Val(-1))))
            mask_x_v = Int32(TX - 1)
            push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
            push!(exs, :(tid_s = threadIdx().x - Int32(1); lx_s = tid_s & $mask_x_v))
            if DUAL
                push!(exs, :(if lx_s < chunk_len
                    if ch == Int32(1)
                        e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_axis_pass!(
                            spec, $dst_sym, g_base, g_stride, m_base_oct, g_stride_oct, neg_out, lx_s, tid_s,
                            kx_start, k1half, even1, Gd, Vcd, Val($TX), Val($N), Val(true), Val($SWAPYZ))
                    else
                        e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_axis_pass!(
                            spec, $dst_sym, g_base, g_stride, m_base_oct, g_stride_oct, neg_out, lx_s, tid_s,
                            kx_start, k1half, even1, Gq, Vcq, Val($TX), Val($N), Val(true), Val($SWAPYZ))
                    end
                end))
            else
                push!(exs, :(if lx_s < chunk_len
                    e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_axis_pass!(
                        spec, $dst_sym, g_base, g_stride, m_base_oct, g_stride_oct, neg_out, lx_s, tid_s,
                        kx_start, k1half, even1, Gq, Vcq, Val($TX), Val($N), Val(true), Val($SWAPYZ))
                end))
            end
        elseif ENERGY
            push!(exs, :(e = _pencil_stage_fwd_energy_s2g!(
                spec, $src_sym, g_base, g_stride, m_base_oct, g_stride_oct,
                kx_start, chunk_len, k1half, even1, ch, Gq, Gd, tw,
                Val($TX), Val($N), Val($m), Val($Rs), Val($DUAL))))
        else
            push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($Rs), Val(-1))))
        end
    end
    if ENERGY
        push!(exs, VIRIAL ? :(_block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))) : :(_block_accumulate1!(acc, e)))
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

function _pencil_z_fwd_energy_kernel!(spec::CuDeviceVector{Complex{T}},
                                      Gq::CuDeviceVector{T}, Vcq::CuDeviceMatrix{T},
                                      Gd::CuDeviceVector{T}, Vcd::CuDeviceMatrix{T},
                                      acc::CuDeviceVector{Float64},
                                      tw_pen::CuDeviceVector{Complex{T}},
                                      ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                      ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL},
                                      ::Val{SWAPYZ}) where {T,EVENX,FX,FY,FZ,TX,ENERGY,VIRIAL,DUAL,SWAPYZ}
    vK1, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_z_fwd_energy_body!(spec, Gq, Vcq, Gd, Vcd, acc, tw_pen,
                               vK1, vK1h, vK2, vK3, vNTX,
                               SWAPYZ ? Val(FY) : Val(FZ), Val(TX),
                               Val(ENERGY), Val(VIRIAL), Val(DUAL), Val(SWAPYZ))
    return nothing
end

@inline function _pencil_z_fwd_energy_body!(spec::CuDeviceVector{Complex{T}},
                                            Gq, Vcq, Gd, Vcd, acc, tw_pen,
                                            ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                            ::Val{FPEN}, ::Val{TX}, ::Val{ENERGY}, ::Val{VIRIAL},
                                            ::Val{DUAL}, ::Val{SWAPYZ}) where {T,K1V,K1hV,K2V,K3V,NTXV,FPEN,TX,ENERGY,VIRIAL,DUAL,SWAPYZ}
    Gq = CUDA.Const(Gq); Vcq = CUDA.Const(Vcq)
    Gd = CUDA.Const(Gd); Vcd = CUDA.Const(Vcd)
    tw_pen = CUDA.Const(tw_pen)
    ch, neg_out, kx_start, chunk_len, g_base, g_stride, m_base_oct, g_stride_oct =
        _pencil_smem_axis_geom(Val(K1hV), Val(K2V), Val(K3V), Val(NTXV), Val(TX), Val(DUAL), Val(SWAPYZ))
    k1half = Int32(K1V ÷ 2)
    even1 = iseven(K1V)
    _pencil_z_fwd_energy_run!(spec, g_base, g_stride, m_base_oct, g_stride_oct, neg_out,
                              kx_start, chunk_len, k1half, even1, ch, Gq, Vcq, Gd, Vcd, acc, tw_pen,
                              Val(TX), SWAPYZ ? Val(K2V) : Val(K3V), Val(FPEN),
                              Val(ENERGY), Val(VIRIAL), Val(DUAL), Val(SWAPYZ))
    return nothing
end

# ------------------------------------------------------------------------------
# SMEM Stage-1 Load with Octant G Scaling + Backward Pencil IFFT (bwd_from_spec)
# ------------------------------------------------------------------------------
@generated function _bf_eval_scaled_g(spec::CuDeviceVector{Complex{T}}, g_base::Int32, g_stride::Int32,
                                      m_lx::Int32, g_stride_oct::Int32, l::Int32, lx::Int32,
                                      ch::Int32, Gq, Gd,
                                      ::Val{N}, ::Val{R}, ::Val{DUAL}) where {T,N,R,DUAL}
    Q = N ÷ R
    nh = N >> 1
    exs = Expr[]
    syms = Symbol[]
    for k in 0:(R - 1)
        sym = Symbol(:a, k)
        push!(syms, sym)
        kp_ex = k == 0 ? :l : :(l + Int32($(k * Q)))
        gm_ex = DUAL ? :(@inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(@inbounds Gq[mr])
        push!(exs, :(kp = $kp_ex),
                   :(ko = kp > Int32($nh) ? (Int32($N) - kp) : kp),
                   :(mr = m_lx + ko * g_stride_oct),
                   :($sym = (@inbounds spec[g_base + kp * g_stride + lx + Int32(1)]) * ($gm_ex)))
    end
    bf_call = R == 2 ? :(_butterfly2($(syms...))) :
              Expr(:call, Symbol(:_butterfly, R), syms..., :(Val(1)))
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(exs...); return $bf_call end))
end

@inline function _pencil_stage_scaled_g2s!(dst, spec, g_base::Int32, g_stride::Int32,
                                           m_base_oct::Int32, g_stride_oct::Int32,
                                           chunk_len::Int32, ch::Int32, Gq, Gd,
                                           ::Val{TX}, ::Val{N}, ::Val{R}, ::Val{DUAL}) where {TX,N,R,DUAL}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            l = b >> shift_x
            m_lx = m_base_oct + lx + Int32(1)
            y = _bf_eval_scaled_g(spec, g_base, g_stride, m_lx, g_stride_oct, l, lx, ch, Gq, Gd,
                                  Val(N), Val(R), Val(DUAL))
            out0 = (Int32(R) * l) * Int32(TX) + lx + Int32(1)
            _store_tuple!(dst, out0, Int32(TX), y)
        end
        b += nthreads
    end
    sync_threads()
    return nothing
end

@generated function _pencil_z_bwd_from_spec_run!(spec::CuDeviceVector{Complex{T}},
                                                 g_base::Int32, g_stride::Int32,
                                                 m_base_oct::Int32, g_stride_oct::Int32,
                                                 chunk_len::Int32, ch::Int32, Gq, Gd, tw,
                                                 ::Val{TX}, ::Val{N}, ::Val{F},
                                                 ::Val{DUAL}) where {T,TX,N,F,DUAL}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        R1 = F[1]
        push!(exs, :(tid = threadIdx().x - Int32(1)))
        push!(exs, :(if tid < chunk_len
            m_lx = m_base_oct + tid + Int32(1)
            y = _bf_eval_scaled_g(spec, g_base, g_stride, m_lx, g_stride_oct, Int32(0), tid, ch, Gq, Gd,
                                  Val($N), Val($R1), Val($DUAL))
            _store_tuple!(spec, g_base + tid + Int32(1), g_stride, y)
        end))
    elseif ns == 2
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(_pencil_stage_scaled_g2s!(buf0, spec, g_base, g_stride, m_base_oct, g_stride_oct,
                                               chunk_len, ch, Gq, Gd, Val($TX), Val($N), Val($(F[1])), Val($DUAL))))
        push!(exs, :(_pencil_stage_s2g!(spec, buf0, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[2])), Val(1))))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
        R1 = F[1]
        push!(exs, :(_pencil_stage_scaled_g2s!(buf0, spec, g_base, g_stride, m_base_oct, g_stride_oct,
                                               chunk_len, ch, Gq, Gd, Val($TX), Val($N), Val($R1), Val($DUAL))))
        m = R1; ping = true
        for k in 2:(ns - 1)
            R = F[k]; q = N ÷ (R * m)
            dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
            push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val(1))))
            m *= R; ping = !ping
        end
        src_sym = ping ? :buf0 : :buf1
        push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[ns])), Val(1))))
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

function _pencil_z_bwd_from_spec_kernel!(spec::CuDeviceVector{Complex{T}},
                                         Gq::CuDeviceVector{T}, Gd::CuDeviceVector{T},
                                         tw_pen::CuDeviceVector{Complex{T}},
                                         ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                         ::Val{DUAL}, ::Val{SWAPYZ}) where {T,EVENX,FX,FY,FZ,TX,DUAL,SWAPYZ}
    _, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_z_bwd_from_spec_body!(spec, Gq, Gd, tw_pen, vK1h, vK2, vK3, vNTX,
                                  SWAPYZ ? Val(FY) : Val(FZ), Val(TX), Val(DUAL), Val(SWAPYZ))
    return nothing
end

@inline function _pencil_z_bwd_from_spec_body!(spec::CuDeviceVector{Complex{T}},
                                               Gq, Gd, tw_pen,
                                               ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                               ::Val{FPEN}, ::Val{TX}, ::Val{DUAL},
                                               ::Val{SWAPYZ}) where {T,K1hV,K2V,K3V,NTXV,FPEN,TX,DUAL,SWAPYZ}
    Gq = CUDA.Const(Gq); Gd = CUDA.Const(Gd); tw_pen = CUDA.Const(tw_pen)
    ch, _, _, chunk_len, g_base, g_stride, m_base_oct, g_stride_oct =
        _pencil_smem_axis_geom(Val(K1hV), Val(K2V), Val(K3V), Val(NTXV), Val(TX), Val(DUAL), Val(SWAPYZ))
    _pencil_z_bwd_from_spec_run!(spec, g_base, g_stride, m_base_oct, g_stride_oct, chunk_len,
                                 ch, Gq, Gd, tw_pen, Val(TX), SWAPYZ ? Val(K2V) : Val(K3V),
                                 Val(FPEN), Val(DUAL))
    return nothing
end

