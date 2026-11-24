# ==============================================================================
#   Odd-K1 2-Row Real-Packed Bank-Conflict-Free Fused 2D XY Kernels (XYMODE == 4)
# ==============================================================================
# Pairs adjacent real rows (y = 2m, 2m+1) into Complex(r_{2m}, r_{2m+1}) along X,
# halving both X-FFT butterfly count and SMEM footprint (e.g. 63^3: 63.5 -> 33.3 KiB,
# 45^3: 32.4 -> 16.6 KiB, 35^3: 19.6 -> 10.6 KiB) with zero R2C/C2R twiddle multiplies,
# zero SMEM bank conflicts, and only 3 barriers per kernel for 2-stage X & Y.

@generated function _xy2bcf_odd_layout(::Val{FX}, ::Val{FY}) where {FX,FY}
    k1 = prod(FX)
    k1h = k1 ÷ 2 + 1
    k2 = prod(FY)
    h2 = cld(k2, 2)
    sy_b = iseven(h2) ? h2 + 1 : h2
    sx_y = iseven(k1h) ? k1h + 1 : k1h
    bufsz = max(k1 * sy_b, k2 * sx_y)
    return :((Val($k1), Val($k1h), Val($k2), Val($h2), Val($sy_b), Val($sx_y), Val($bufsz)))
end

@inline function _xy2bcf_odd_x_g2s!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32,
                                    grid::CuDeviceVector{T}, g_off::Int32,
                                    ::Val{K1V}, ::Val{K2V}, ::Val{H2V}, ::Val{SYBV}, ::Val{R},
                                    ::Val{DO_SYNC}) where {T,K1V,K2V,H2V,SYBV,R,DO_SYNC}
    grid_c = CUDA.Const(grid)
    Q = K1V ÷ R
    total = Int32(H2V * Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            m = b; l = Int32(0)
        else
            m = b ÷ Int32(Q)
            l = b - m * Int32(Q)
        end
        y0 = m << Int32(1)
        y1 = y0 + Int32(1)
        has_y1 = y1 < Int32(K2V)
        p0 = g_off + y0 * Int32(K1V) + l + Int32(1)
        p1 = g_off + y1 * Int32(K1V) + l + Int32(1)
        vals = _bf_eval_odd2row(grid_c, p0, p1, has_y1, Int32(Q), Val(R), Val(-1))
        out0 = dst_off + (Int32(R) * l) * Int32(SYBV) + m + Int32(1)
        _store_tuple!(buf, out0, Int32(SYBV), vals)
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy2bcf_odd_x_g2s_first!(buf, dst_off::Int32, grid, g_off::Int32,
                                             ::Val{K1V}, ::Val{K2V}, ::Val{H2V}, ::Val{SYBV},
                                             ::Val{FX}, ::Val{DO_SYNC}) where {K1V,K2V,H2V,SYBV,FX,DO_SYNC}
    return Expr(:block, Expr(:meta, :inline),
                :(_xy2bcf_odd_x_g2s!(buf, dst_off, grid, g_off, Val($K1V), Val($K2V), Val($H2V), Val($SYBV), Val($(FX[1])), Val($DO_SYNC))))
end

@generated function _odd_r2c_y_load_tuple(buf::CuDeviceVector{Complex{T}}, x_src::Int32,
                                          kx::Int32, l::Int32,
                                          ::Val{K1V}, ::Val{SYBV}, ::Val{Q}, ::Val{R}) where {T,K1V,SYBV,Q,R}
    k1 = Int32(K1V); syb = Int32(SYBV)
    ex_zero = Expr(:tuple); ex_gen = Expr(:tuple)
    for r in 0:(R - 1)
        y_expr = r == 0 ? :l : :(l + Int32($(r * Q)))
        push!(ex_zero.args, :(begin
            y_r = $y_expr
            z = @inbounds buf[x_src + (y_r >> Int32(1)) + Int32(1)]
            ((y_r & Int32(1)) == Int32(0)) ? Complex{$T}(real(z), zero($T)) : Complex{$T}(imag(z), zero($T))
        end))
        push!(ex_gen.args, :(begin
            y_r = $y_expr
            m_r = y_r >> Int32(1)
            zk = @inbounds buf[x_src + kx_sy + m_r + Int32(1)]
            zm = @inbounds buf[x_src + mkx_sy + m_r + Int32(1)]
            if (y_r & Int32(1)) == Int32(0)
                Complex{$T}($T(0.5) * (real(zk) + real(zm)), $T(0.5) * (imag(zk) - imag(zm)))
            else
                Complex{$T}($T(0.5) * (imag(zk) + imag(zm)), $T(0.5) * (real(zm) - real(zk)))
            end
        end))
    end
    return quote
        $(Expr(:meta, :inline))
        if kx == Int32(0)
            return $ex_zero
        else
            kx_sy = kx * $syb
            mkx_sy = ($k1 - kx) * $syb
            return $ex_gen
        end
    end
end

@inline function _xy2bcf_odd_r2c_y_stage1!(dst, dst_off::Int32, buf::CuDeviceVector{Complex{T}}, x_src::Int32,
                                           ::Val{K1V}, ::Val{K1hV}, ::Val{SYBV}, ::Val{DST_SP},
                                           ::Val{K2V}, ::Val{R}, ::Val{DO_SYNC}) where {T,K1V,K1hV,SYBV,DST_SP,K2V,R,DO_SYNC}
    Q = K2V ÷ R
    total = Int32(K1hV * Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            l = Int32(0); kx = b
        else
            l = b ÷ Int32(K1hV)
            kx = b - l * Int32(K1hV)
        end
        a = _odd_r2c_y_load_tuple(buf, x_src, kx, l, Val(K1V), Val(SYBV), Val(Q), Val(R))
        y = _butterfly_tuple(a, Val(-1))
        out0 = dst_off + (Int32(R) * l) * Int32(DST_SP) + kx + Int32(1)
        _store_tuple!(dst, out0, Int32(DST_SP), y)
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy2bcf_odd_r2c_y_fwd!(spec, buf, y_dst::Int32, x_src::Int32, s_base::Int32, tw_y,
                                           ::Val{K1V}, ::Val{K1hV}, ::Val{SYBV}, ::Val{SXYV},
                                           ::Val{K2V}, ::Val{FY}) where {K1V,K1hV,SYBV,SXYV,K2V,FY}
    R1 = FY[1]
    if length(FY) == 1
        return Expr(:block, Expr(:meta, :inline),
                    :(_xy2bcf_odd_r2c_y_stage1!(spec, s_base, buf, x_src, Val($K1V), Val($K1hV), Val($SYBV), Val($K1hV), Val($K2V), Val($R1), Val(false))),
                    :(return nothing))
    end
    return Expr(:block, Expr(:meta, :inline),
                :(_xy2bcf_odd_r2c_y_stage1!(buf, y_dst, buf, x_src, Val($K1V), Val($K1hV), Val($SYBV), Val($SXYV), Val($K2V), Val($R1), Val(true))),
                :(_xy2bcf_y_fwd_rest!(spec, buf, y_dst, x_src, s_base, tw_y, Val($K1hV), Val($SXYV), Val($K2V), Val($FY))),
                :(return nothing))
end

function _compact_fft_xy2bcf_odd_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{T},
                                             tw_x::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                             ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,FX,FY,K3V}
    vK1, vK1h, vK2, vH2, vSYB, vSXY, vBUF = _xy2bcf_odd_layout(Val(FX), Val(FY))
    _xy2bcf_odd_fwd_body!(spec, grid, tw_x, tw_y, vK1, vK1h, vK2, vH2, vSYB, vSXY, vBUF,
                          Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_odd_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{T},
                                       tw_x, tw_y,
                                       ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V},
                                       ::Val{SYBV}, ::Val{SXYV}, ::Val{BUFV},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,K1V,K1hV,K2V,H2V,SYBV,SXYV,BUFV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V); H2 = Int32(H2V)
    off1 = Int32(BUFV)
    g_base, _, s_base = _xy_slice_bases(K1, K1h, K1, K2, K3)

    fx_fwd = _reverse_val(Val(FX))
    _xy2bcf_odd_x_g2s_first!(buf, Int32(0), grid, g_base, Val(K1V), Val(K2V), Val(H2V), Val(SYBV), fx_fwd, Val(true))
    res_x = _xy15_x_fwd_rest!(buf, Int32(0), off1, H2, tw_x, Val(H2V), Val(SYBV), Val(K1V), fx_fwd, Val(-1))
    x_src = (res_x === Val(true)) ? Int32(0) : off1
    y_dst = (res_x === Val(true)) ? off1 : Int32(0)

    _xy2bcf_odd_r2c_y_fwd!(spec, buf, y_dst, x_src, s_base, tw_y,
                           Val(K1V), Val(K1hV), Val(SYBV), Val(SXYV), Val(K2V), Val(FY))
    return nothing
end

@inline function _odd_c2r_pack_elem(buf::CuDeviceVector{Complex{T}}, row0::Int32, row1::Int32,
                                    has_y1::Bool, xr::Int32, k1::Int32, k1h::Int32) where {T}
    if xr < k1h
        A = @inbounds buf[row0 + xr + Int32(1)]
        B = has_y1 ? (@inbounds buf[row1 + xr + Int32(1)]) : zero(Complex{T})
        return Complex{T}(real(A) - imag(B), imag(A) + real(B))
    else
        mx = k1 - xr
        A = @inbounds buf[row0 + mx + Int32(1)]
        B = has_y1 ? (@inbounds buf[row1 + mx + Int32(1)]) : zero(Complex{T})
        return Complex{T}(real(A) + imag(B), real(B) - imag(A))
    end
end

@generated function _odd_c2r_x_load_tuple(buf::CuDeviceVector{Complex{T}}, row0::Int32, row1::Int32,
                                          has_y1::Bool, l::Int32,
                                          ::Val{K1V}, ::Val{K1hV}, ::Val{Q}, ::Val{R}) where {T,K1V,K1hV,Q,R}
    k1 = Int32(K1V); k1h = Int32(K1hV)
    exs = Expr[]
    for r in 0:(R - 1)
        if r == 0
            push!(exs, :(if l == Int32(0)
                r0 = real(@inbounds buf[row0 + Int32(1)])
                r1 = has_y1 ? real(@inbounds buf[row1 + Int32(1)]) : zero($T)
                Complex{$T}(r0, r1)
            else
                _odd_c2r_pack_elem(buf, row0, row1, has_y1, l, $k1, $k1h)
            end))
        else
            push!(exs, :(_odd_c2r_pack_elem(buf, row0, row1, has_y1, l + Int32($(r * Q)), $k1, $k1h)))
        end
    end
    return Expr(:block, Expr(:meta, :inline), Expr(:return, Expr(:tuple, exs...)))
end

@inline function _xy2bcf_odd_c2r_x_stage1!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32, y_off::Int32,
                                           ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V},
                                           ::Val{SXYV}, ::Val{SYBV}, ::Val{R}, ::Val{DO_SYNC}) where {T,K1V,K1hV,K2V,H2V,SXYV,SYBV,R,DO_SYNC}
    Q = K1V ÷ R
    total = Int32(H2V * Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            l = Int32(0); m = b
        else
            l = b ÷ Int32(H2V)
            m = b - l * Int32(H2V)
        end
        y0 = m << Int32(1)
        y1 = y0 + Int32(1)
        has_y1 = y1 < Int32(K2V)
        row0 = y_off + y0 * Int32(SXYV)
        row1 = y_off + y1 * Int32(SXYV)
        a = _odd_c2r_x_load_tuple(buf, row0, row1, has_y1, l, Val(K1V), Val(K1hV), Val(Q), Val(R))
        y = _butterfly_tuple(a, Val(1))
        out0 = dst_off + (Int32(R) * l) * Int32(SYBV) + m + Int32(1)
        _store_tuple!(buf, out0, Int32(SYBV), y)
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@inline function _xy2bcf_odd_c2r_x_s2g1!(grid::CuDeviceVector{T}, g_off::Int32,
                                         buf::CuDeviceVector{Complex{T}}, y_off::Int32,
                                         ::Val{SXYV}, ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V}, ::Val{R}) where {T,SXYV,K1V,K1hV,K2V,H2V,R}
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    m = tid
    @inbounds while m < Int32(H2V)
        y0 = m << Int32(1)
        y1 = y0 + Int32(1)
        has_y1 = y1 < Int32(K2V)
        row0 = y_off + y0 * Int32(SXYV)
        row1 = y_off + y1 * Int32(SXYV)
        a = _odd_c2r_x_load_tuple(buf, row0, row1, has_y1, Int32(0), Val(K1V), Val(K1hV), Val(1), Val(R))
        vals = _butterfly_tuple(a, Val(1))
        _bf_store_odd2row!(grid, g_off + y0 * Int32(K1V) + Int32(1), g_off + y1 * Int32(K1V) + Int32(1), has_y1, vals)
        m += nthreads
    end
    return nothing
end

@inline function _xy2bcf_odd_store_grid!(grid::CuDeviceVector{T}, g_off::Int32,
                                         buf::CuDeviceVector{Complex{T}}, src_off::Int32,
                                         ::Val{K1V}, ::Val{K2V}, ::Val{SYBV}) where {T,K1V,K2V,SYBV}
    K1 = Int32(K1V); syb = Int32(SYBV)
    total = Int32(K1V * K2V)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    idx = tid
    @inbounds while idx < total
        y = idx ÷ K1
        x = idx - y * K1
        v = buf[src_off + x * syb + (y >> Int32(1)) + Int32(1)]
        grid[g_off + idx + Int32(1)] = ((y & Int32(1)) == Int32(0)) ? real(v) : imag(v)
        idx += nthreads
    end
    return nothing
end

@generated function _xy2bcf_odd_c2r_x_bwd!(grid, g_off::Int32, buf, dst1::Int32, oth1::Int32, y_off::Int32,
                                           tw_x, ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V},
                                           ::Val{SXYV}, ::Val{SYBV}, ::Val{FX}) where {K1V,K1hV,K2V,H2V,SXYV,SYBV,FX}
    if length(FX) == 1
        return Expr(:block, Expr(:meta, :inline),
                    :(_xy2bcf_odd_c2r_x_s2g1!(grid, g_off, buf, y_off, Val($SXYV), Val($K1V), Val($K1hV), Val($K2V), Val($H2V), Val($(FX[1])))),
                    :(return nothing))
    end
    fx_rev = reverse(FX)
    return Expr(:block, Expr(:meta, :inline),
                :(_xy2bcf_odd_c2r_x_stage1!(buf, dst1, y_off, Val($K1V), Val($K1hV), Val($K2V), Val($H2V), Val($SXYV), Val($SYBV), Val($(fx_rev[1])), Val(true))),
                :(res = _xy15_x_fwd_rest!(buf, dst1, oth1, Int32($H2V), tw_x, Val($H2V), Val($SYBV), Val($K1V), Val($fx_rev), Val(1))),
                :(src = (res === Val(true)) ? dst1 : oth1),
                :(_xy2bcf_odd_store_grid!(grid, g_off, buf, src, Val($K1V), Val($K2V), Val($SYBV))),
                :(return nothing))
end

function _compact_fft_xy2bcf_odd_bwd_kernel!(grid::CuDeviceVector{T}, spec::CuDeviceVector{Complex{T}},
                                             tw_x::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                             ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,FX,FY,K3V}
    vK1, vK1h, vK2, vH2, vSYB, vSXY, vBUF = _xy2bcf_odd_layout(Val(FX), Val(FY))
    _xy2bcf_odd_bwd_body!(grid, spec, tw_x, tw_y, vK1, vK1h, vK2, vH2, vSYB, vSXY, vBUF,
                          Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_odd_bwd_body!(grid::CuDeviceVector{T}, spec::CuDeviceVector{Complex{T}},
                                       tw_x, tw_y,
                                       ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V},
                                       ::Val{SYBV}, ::Val{SXYV}, ::Val{BUFV},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,K1V,K1hV,K2V,H2V,SYBV,SXYV,BUFV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    off1 = Int32(BUFV)
    g_base, _, s_base = _xy_slice_bases(K1, K1h, K1, K2, K3)

    _xy15_y_bwd_chunk!(buf, spec, Int32(0), off1, s_base, Int32(0), K1h, tw_y,
                       Val(K1hV), Val(SXYV), Val(SXYV), Val(K1hV), Val(K2V), Val(FY), Val(true))
    _xy2bcf_odd_c2r_x_bwd!(grid, g_base, buf, off1, Int32(0), Int32(0), tw_x,
                           Val(K1V), Val(K1hV), Val(K2V), Val(H2V), Val(SXYV), Val(SYBV), Val(FX))
    return nothing
end
