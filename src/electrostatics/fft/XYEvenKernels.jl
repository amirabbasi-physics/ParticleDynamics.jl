# ==============================================================================
#   Even-K1 Fused 2D XY Kernels (XY15 1.5-Buffer & XY2BCF 2-Buffer)
# ==============================================================================
# Shared 2D Stockham stage helpers (also reused by XYOddKernels) plus even-K1
# fused R2C/C2R XY transforms with zero SMEM bank conflicts and uniform twiddles.

@generated function _xy15_layout(::Val{FX}, ::Val{FY}) where {FX,FY}
    k1f = prod(FX); k1 = 2 * k1f; k1h = k1f + 1; k2 = prod(FY)
    h2 = cld(k2, 2); hx = cld(k1h, 2)
    sy_b = iseven(h2) ? h2 + 1 : h2
    sx_y = iseven(k1h) ? k1h + 1 : k1h
    sx_c = iseven(hx) ? hx + 1 : hx
    off_y1 = h2 * sx_y
    off_scr = max(k2 * sx_y, off_y1 + k1f * sy_b)
    scr_sz = max(k1f * sy_b, k2 * sx_c)
    tot = off_scr + scr_sz
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($h2), Val($hx),
              Val($sy_b), Val($sx_y), Val($sx_c), Val($off_y1), Val($off_scr), Val($tot)))
end

@generated function _xy2bcf_layout(::Val{FX}, ::Val{FY}) where {FX,FY}
    k1f = prod(FX); k1 = 2 * k1f; k1h = k1f + 1; k2 = prod(FY)
    sy = iseven(k2) ? k2 + 1 : k2
    sx_y = iseven(k1h) ? k1h + 1 : k1h
    bufsz = max(k1f * sy, k2 * sx_y)
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($sy), Val($sx_y), Val($bufsz)))
end

@inline function _xy_slice_bases(K1::Int32, K1h::Int32, K1f::Int32, K2::Int32, K3::Int32)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    cz = (ch * K3 + z) * K2
    return cz * K1, cz * K1f, cz * K1h
end

# Shared even-K1 R2C conjugate-pair unpack & C2R pack element formulas.
@inline function _r2c_pair_combine(zk::Complex{T}, zm::Complex{T}, hw::Complex{T}) where {T}
    zr = T(0.5) * (real(zk) + real(zm))
    zi = T(0.5) * (imag(zk) - imag(zm))
    dr = imag(zk) + imag(zm)
    di = real(zm) - real(zk)
    wr = muladd(real(hw), dr, -imag(hw) * di)
    wi = muladd(real(hw), di,  imag(hw) * dr)
    return Complex{T}(zr + wr, zi + wi), Complex{T}(zr - wr, wi - zi)
end

@inline function _c2r_pack_elem(buf::CuDeviceVector{Complex{T}}, row_off::Int32,
                                xr::Int32, k1f::Int32, tw_x_rc) where {T}
    @inbounds begin
        Xk = buf[row_off + xr + Int32(1)]
        Xm = buf[row_off + (k1f - xr) + Int32(1)]
        tw = tw_x_rc[xr + Int32(1)]
    end
    Xe_re = real(Xk) + real(Xm); Xe_im = imag(Xk) - imag(Xm)
    Xd_re = real(Xk) - real(Xm); Xd_im = imag(Xk) + imag(Xm)
    Xo_re = muladd(real(tw), Xd_re,  imag(tw) * Xd_im)
    Xo_im = muladd(real(tw), Xd_im, -imag(tw) * Xd_re)
    return Complex{T}(Xe_re - Xo_im, Xe_im + Xo_re)
end

# -------------------------
# Shared 2D SMEM Stockham stage & Y-chunk helpers (reused by XYOddKernels)
# -------------------------
@inline function _xy15_stage!(buf, dst_off::Int32, src_off::Int32, nlines::Int32, tw,
                              ::Val{NPAD}, ::Val{DST_SP}, ::Val{SRC_SP},
                              ::Val{N}, ::Val{M}, ::Val{Q}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {NPAD,DST_SP,SRC_SP,N,M,Q,R,SIGN,DO_SYNC}
    nbf = Int32(N ÷ R)
    total = Int32(NPAD) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        bf = b ÷ Int32(NPAD)
        lx = b - bf * Int32(NPAD)
        if lx < nlines
            if M == 1
                l = bf; j = Int32(0)
            elseif Q == 1
                l = Int32(0); j = bf
            else
                l = bf ÷ Int32(M)
                j = bf - l * Int32(M)
            end
            in0 = src_off + (j + Int32(M) * l) * Int32(SRC_SP) + lx + Int32(1)
            istep = Int32(M * Q * SRC_SP)
            out0 = dst_off + (j + Int32(M * R) * l) * Int32(DST_SP) + lx + Int32(1)
            ostep = Int32(M * DST_SP)
            _bf_step!(buf, buf, in0, istep, out0, ostep, j * Int32(Q), tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@inline function _xy15_x_g2s!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32,
                              grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                              nlines::Int32, tw,
                              ::Val{SY}, ::Val{K1fV}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {T,GT,SY,K1fV,R,SIGN,DO_SYNC}
    grid_c = CUDA.Const(grid)
    Q = K1fV ÷ R
    total = nlines * Int32(Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            dy = b; l = Int32(0)
        else
            dy = b ÷ Int32(Q)
            l = b - dy * Int32(Q)
        end
        out0 = dst_off + (Int32(R) * l) * Int32(SY) + dy + Int32(1)
        if GT === Complex{T}
            in0 = g_off_c + dy * Int32(K1fV) + l + Int32(1)
            _bf_step!(buf, grid_c, in0, Int32(Q), out0, Int32(SY), Int32(0), tw, Val(R), Val(1), Val(SIGN))
        else
            p0 = g_off + dy * Int32(2 * K1fV) + Int32(2) * l + Int32(1)
            vals = _bf_eval_realpair(grid_c, p0, Int32(2 * Q), Val(R), Val(SIGN))
            _store_tuple!(buf, out0, Int32(SY), vals)
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy15_x_g2s_first!(buf, dst_off::Int32, grid, g_off_c::Int32, g_off::Int32,
                                       nlines::Int32, tw, ::Val{SY}, ::Val{K1fV}, ::Val{FX},
                                       ::Val{SIGN}, ::Val{DO_SYNC}) where {SY,K1fV,FX,SIGN,DO_SYNC}
    return Expr(:block, Expr(:meta, :inline),
                :(_xy15_x_g2s!(buf, dst_off, grid, g_off_c, g_off, nlines, tw, Val($SY), Val($K1fV), Val($(FX[1])), Val($SIGN), Val($DO_SYNC))))
end

@generated function _xy15_x_fwd_rest!(buf, first_dst::Int32, other::Int32, nlines::Int32, tw,
                                      ::Val{NPAD}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {NPAD,SP,N,F,SIGN}
    exs = Expr[]
    m = F[1]; ping = true
    for k in 2:length(F)
        R = F[k]; q = N ÷ (R * m)
        dst, src = ping ? (:other, :first_dst) : (:first_dst, :other)
        push!(exs, :(_xy15_stage!(buf, $dst, $src, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        m *= R; ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@inline function _xy15_y_s2g!(spec, buf, src_off::Int32, s_base::Int32, kx0::Int32, clen::Int32, tw,
                              ::Val{NPAD}, ::Val{SRC_SP}, ::Val{K1hV}, ::Val{K2V}, ::Val{R}, ::Val{SIGN}) where {NPAD,SRC_SP,K1hV,K2V,R,SIGN}
    M = K2V ÷ R
    total = Int32(NPAD * M)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    istep = Int32(M * SRC_SP)
    ostep = Int32(M * K1hV)
    b = tid
    @inbounds while b < total
        j = b ÷ Int32(NPAD)
        lx = b - j * Int32(NPAD)
        if lx < clen
            in0 = src_off + j * Int32(SRC_SP) + lx + Int32(1)
            out0 = s_base + j * Int32(K1hV) + kx0 + lx + Int32(1)
            _bf_step!(spec, buf, in0, istep, out0, ostep, j, tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    return nothing
end

@inline function _xy15_y_g2s!(buf, dst_off::Int32, spec, s_base::Int32, kx0::Int32, clen::Int32, tw,
                              ::Val{NPAD}, ::Val{DST_SP}, ::Val{K1hV}, ::Val{K2V}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {NPAD,DST_SP,K1hV,K2V,R,SIGN,DO_SYNC}
    spec_c = CUDA.Const(spec)
    Q = K2V ÷ R
    total = Int32(NPAD * Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    istep = Int32(Q * K1hV)
    ostep = Int32(DST_SP)
    b = tid
    @inbounds while b < total
        l = b ÷ Int32(NPAD)
        lx = b - l * Int32(NPAD)
        if lx < clen
            in0 = s_base + l * Int32(K1hV) + kx0 + lx + Int32(1)
            out0 = dst_off + (Int32(R) * l) * Int32(DST_SP) + lx + Int32(1)
            _bf_step!(buf, spec_c, in0, istep, out0, ostep, Int32(0), tw, Val(R), Val(1), Val(SIGN))
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy15_y_fwd_chunk!(spec, buf, y_col_off::Int32, scr_off::Int32,
                                       s_base::Int32, kx0::Int32, clen::Int32, tw,
                                       ::Val{HX}, ::Val{SXY}, ::Val{SXC}, ::Val{K1hV}, ::Val{K2V}, ::Val{FY}) where {HX,SXY,SXC,K1hV,K2V,FY}
    ns = length(FY)
    exs = Expr[]
    if ns == 1
        push!(exs, :(_xy15_y_s2g!(spec, buf, y_col_off, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($(FY[1])), Val(-1))))
        push!(exs, :(return Val(false)))
    else
        R1 = FY[1]; q1 = K2V ÷ R1
        push!(exs, :(_xy15_stage!(buf, scr_off, y_col_off, clen, tw, Val($HX), Val($SXC), Val($SXY), Val($K2V), Val(1), Val($q1), Val($R1), Val(-1), Val(true))))
        m = R1; ping = false
        for k in 2:(ns - 1)
            R = FY[k]; q = K2V ÷ (R * m)
            dst, src, dsp, ssp = ping ? (:scr_off, :y_col_off, SXC, SXY) : (:y_col_off, :scr_off, SXY, SXC)
            push!(exs, :(_xy15_stage!(buf, $dst, $src, clen, tw, Val($HX), Val($dsp), Val($ssp), Val($K2V), Val($m), Val($q), Val($R), Val(-1), Val(true))))
            m *= R; ping = !ping
        end
        src_sym, ssp = ping ? (:y_col_off, SXY) : (:scr_off, SXC)
        push!(exs, :(_xy15_y_s2g!(spec, buf, $src_sym, s_base, kx0, clen, tw, Val($HX), Val($ssp), Val($K1hV), Val($K2V), Val($(FY[ns])), Val(-1))))
        push!(exs, :(return Val($(!ping))))
    end
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _xy15_y_bwd_chunk!(buf, spec, y_col_off::Int32, scr_off::Int32,
                                       s_base::Int32, kx0::Int32, clen::Int32, tw,
                                       ::Val{HX}, ::Val{SXY}, ::Val{SXC}, ::Val{K1hV}, ::Val{K2V}, ::Val{FY},
                                       ::Val{SYNC_LAST}) where {HX,SXY,SXC,K1hV,K2V,FY,SYNC_LAST}
    ns = length(FY)
    exs = Expr[]
    R1 = FY[1]
    if ns == 1
        push!(exs, :(_xy15_y_g2s!(buf, y_col_off, spec, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($R1), Val(1), Val($SYNC_LAST))))
    else
        # Choose Stage 1 destination parity so Stage ns always lands in y_col_off (stride SXY).
        ping = isodd(ns)
        dst1, dsp1 = ping ? (:y_col_off, SXY) : (:scr_off, SXC)
        push!(exs, :(_xy15_y_g2s!(buf, $dst1, spec, s_base, kx0, clen, tw, Val($HX), Val($dsp1), Val($K1hV), Val($K2V), Val($R1), Val(1), Val(true))))
        m = R1
        for k in 2:ns
            R = FY[k]; q = K2V ÷ (R * m)
            dsync = (k == ns) ? SYNC_LAST : true
            dst, src, dsp, ssp = ping ? (:scr_off, :y_col_off, SXC, SXY) : (:y_col_off, :scr_off, SXY, SXC)
            push!(exs, :(_xy15_stage!(buf, $dst, $src, clen, tw, Val($HX), Val($dsp), Val($ssp), Val($K2V), Val($m), Val($q), Val($R), Val(1), Val($dsync))))
            m *= R; ping = !ping
        end
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

# Remaining Y stages (2..ns) + fused Y S2G shared by both even and odd XY2BCF forward kernels.
@generated function _xy2bcf_y_fwd_rest!(spec, buf, y_dst::Int32, x_src::Int32, s_base::Int32, tw_y,
                                        ::Val{K1hV}, ::Val{SXYV}, ::Val{K2V}, ::Val{FY}) where {K1hV,SXYV,K2V,FY}
    ns = length(FY)
    exs = Expr[]
    m = FY[1]; ping = true
    for k in 2:(ns - 1)
        R = FY[k]; q = K2V ÷ (R * m)
        dst, src = ping ? (:x_src, :y_dst) : (:y_dst, :x_src)
        push!(exs, :(_xy15_stage!(buf, $dst, $src, Int32($K1hV), tw_y, Val($K1hV), Val($SXYV), Val($SXYV), Val($K2V), Val($m), Val($q), Val($R), Val(-1), Val(true))))
        m *= R; ping = !ping
    end
    src_sym = ping ? :y_dst : :x_src
    push!(exs, :(_xy15_y_s2g!(spec, buf, $src_sym, s_base, Int32(0), Int32($K1hV), tw_y, Val($K1hV), Val($SXYV), Val($K1hV), Val($K2V), Val($(FY[ns])), Val(-1))))
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

# -------------------------
# Even-K1 R2C unpack & C2R pack fused stages
# -------------------------
# Conjugate-pair R2C unpack for XY15: computes (kx, K1f - kx) together from 1 SMEM read pair & 1 complex mul.
@inline function _xy15_r2c_unpack!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32, src_off::Int32,
                                   nlines::Int32, tw_x_rc,
                                   ::Val{K1fV}, ::Val{SYBV}, ::Val{SXYV}) where {T,K1fV,SYBV,SXYV}
    K1_fft = Int32(K1fV); sy_b = Int32(SYBV); sx_y = Int32(SXYV)
    np = Int32(K1fV ÷ 2 + 1); half_k1 = Int32(K1fV ÷ 2); even_k1f = iseven(K1fV)
    total = nlines * np
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    idx = tid
    @inbounds while idx < total
        dy = idx ÷ np
        kx = idx - dy * np
        row = dst_off + dy * sx_y
        if kx == Int32(0)
            z0 = buf[src_off + dy + Int32(1)]
            buf[row + Int32(1)] = Complex{T}(real(z0) + imag(z0), zero(T))
            buf[row + K1_fft + Int32(1)] = Complex{T}(real(z0) - imag(z0), zero(T))
        elseif even_k1f && kx == half_k1
            buf[row + kx + Int32(1)] = conj(buf[src_off + kx * sy_b + dy + Int32(1)])
        else
            zk = buf[src_off + kx * sy_b + dy + Int32(1)]
            zm = buf[src_off + (K1_fft - kx) * sy_b + dy + Int32(1)]
            vk, vm = _r2c_pair_combine(zk, zm, T(0.5) * tw_x_rc[kx + Int32(1)])
            buf[row + kx + Int32(1)] = vk
            buf[row + (K1_fft - kx) + Int32(1)] = vm
        end
        idx += nthreads
    end
    return nothing
end

# Fused R2C unpack + Y Stage 1 (M == 1, twiddle-free) directly from X-transposed SMEM.
@generated function _r2c_y_load_tuple(buf::CuDeviceVector{Complex{T}}, x_src::Int32,
                                      kx::Int32, l::Int32, hw::Complex{T},
                                      ::Val{K1fV}, ::Val{SYV}, ::Val{Q}, ::Val{R}) where {T,K1fV,SYV,Q,R}
    k1f = Int32(K1fV); sy = Int32(SYV)
    ex_zero = Expr(:tuple); ex_nyq = Expr(:tuple); ex_gen = Expr(:tuple)
    for r in 0:(R - 1)
        y_expr = r == 0 ? :l : :(l + Int32($(r * Q)))
        push!(ex_zero.args, :(begin
            z = @inbounds buf[x_src + $y_expr + Int32(1)]
            Complex{$T}(real(z) + imag(z), zero($T))
        end))
        push!(ex_nyq.args, :(begin
            z = @inbounds buf[x_src + $y_expr + Int32(1)]
            Complex{$T}(real(z) - imag(z), zero($T))
        end))
        push!(ex_gen.args, :(begin
            y_r = $y_expr
            zk = @inbounds buf[x_src + kx_sy + y_r + Int32(1)]
            zm = @inbounds buf[x_src + mkx_sy + y_r + Int32(1)]
            first(_r2c_pair_combine(zk, zm, hw))
        end))
    end
    return quote
        $(Expr(:meta, :inline))
        if kx == Int32(0)
            return $ex_zero
        elseif kx == $k1f
            return $ex_nyq
        else
            kx_sy = kx * $sy
            mkx_sy = ($k1f - kx) * $sy
            return $ex_gen
        end
    end
end

@inline function _xy2bcf_r2c_y_stage1!(dst, dst_off::Int32, buf::CuDeviceVector{Complex{T}}, x_src::Int32,
                                       tw_x_rc,
                                       ::Val{K1fV}, ::Val{K1hV}, ::Val{SYV}, ::Val{DST_SP},
                                       ::Val{K2V}, ::Val{R}, ::Val{DO_SYNC}) where {T,K1fV,K1hV,SYV,DST_SP,K2V,R,DO_SYNC}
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
        hw = (kx == Int32(0) || kx == Int32(K1fV)) ? zero(Complex{T}) : T(0.5) * tw_x_rc[kx + Int32(1)]
        a = _r2c_y_load_tuple(buf, x_src, kx, l, hw, Val(K1fV), Val(SYV), Val(Q), Val(R))
        y = _butterfly_tuple(a, Val(-1))
        out0 = dst_off + (Int32(R) * l) * Int32(DST_SP) + kx + Int32(1)
        _store_tuple!(dst, out0, Int32(DST_SP), y)
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy2bcf_r2c_y_fwd!(spec, buf, y_dst::Int32, x_src::Int32, s_base::Int32,
                                       tw_x_rc, tw_y,
                                       ::Val{K1fV}, ::Val{K1hV}, ::Val{SYV}, ::Val{SXYV},
                                       ::Val{K2V}, ::Val{FY}) where {K1fV,K1hV,SYV,SXYV,K2V,FY}
    R1 = FY[1]
    if length(FY) == 1
        return Expr(:block, Expr(:meta, :inline),
                    :(_xy2bcf_r2c_y_stage1!(spec, s_base, buf, x_src, tw_x_rc, Val($K1fV), Val($K1hV), Val($SYV), Val($K1hV), Val($K2V), Val($R1), Val(false))),
                    :(return nothing))
    end
    return Expr(:block, Expr(:meta, :inline),
                :(_xy2bcf_r2c_y_stage1!(buf, y_dst, buf, x_src, tw_x_rc, Val($K1fV), Val($K1hV), Val($SYV), Val($SXYV), Val($K2V), Val($R1), Val(true))),
                :(_xy2bcf_y_fwd_rest!(spec, buf, y_dst, x_src, s_base, tw_y, Val($K1hV), Val($SXYV), Val($K2V), Val($FY))),
                :(return nothing))
end

# Fused C2R pack + X Stage 1 (M == 1, twiddle-free) directly from Y-major SMEM.
@generated function _c2r_x_load_tuple(buf::CuDeviceVector{Complex{T}}, row_off::Int32,
                                      l::Int32, tw_x_rc,
                                      ::Val{K1fV}, ::Val{Q}, ::Val{R}) where {T,K1fV,Q,R}
    k1f = Int32(K1fV)
    exs = Expr[]
    for r in 0:(R - 1)
        if r == 0
            push!(exs, :(if l == Int32(0)
                r0 = real(@inbounds buf[row_off + Int32(1)])
                rH = real(@inbounds buf[row_off + $k1f + Int32(1)])
                Complex{$T}(r0 + rH, r0 - rH)
            else
                _c2r_pack_elem(buf, row_off, l, $k1f, tw_x_rc)
            end))
        else
            push!(exs, :(_c2r_pack_elem(buf, row_off, l + Int32($(r * Q)), $k1f, tw_x_rc)))
        end
    end
    return Expr(:block, Expr(:meta, :inline), Expr(:return, Expr(:tuple, exs...)))
end

@inline function _xy2bcf_c2r_x_stage1!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32, y_off::Int32,
                                       nlines::Int32, tw_x_rc,
                                       ::Val{NPAD}, ::Val{SXYV}, ::Val{SYV},
                                       ::Val{K1fV}, ::Val{R}, ::Val{DO_SYNC}) where {T,NPAD,SXYV,SYV,K1fV,R,DO_SYNC}
    Q = K1fV ÷ R
    total = Int32(NPAD * Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            l = Int32(0); dy = b
        else
            l = b ÷ Int32(NPAD)
            dy = b - l * Int32(NPAD)
        end
        if dy < nlines
            row_off = y_off + dy * Int32(SXYV)
            a = _c2r_x_load_tuple(buf, row_off, l, tw_x_rc, Val(K1fV), Val(Q), Val(R))
            y = _butterfly_tuple(a, Val(1))
            out0 = dst_off + (Int32(R) * l) * Int32(SYV) + dy + Int32(1)
            _store_tuple!(buf, out0, Int32(SYV), y)
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@inline function _xy2bcf_c2r_x_s2g1!(grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                                     buf::CuDeviceVector{Complex{T}}, y_off::Int32,
                                     nlines::Int32, tw_x_rc,
                                     ::Val{SXYV}, ::Val{K1fV}, ::Val{R}) where {T,GT,SXYV,K1fV,R}
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    dy = tid
    @inbounds while dy < nlines
        row_off = y_off + dy * Int32(SXYV)
        a = _c2r_x_load_tuple(buf, row_off, Int32(0), tw_x_rc, Val(K1fV), Val(1), Val(R))
        vals = _butterfly_tuple(a, Val(1))
        if GT === Complex{T}
            _store_tuple!(grid, g_off_c + dy * Int32(K1fV) + Int32(1), Int32(1), vals)
        else
            _bf_store_realpair!(grid, g_off + dy * Int32(2 * K1fV) + Int32(1), Int32(2), vals)
        end
        dy += nthreads
    end
    return nothing
end

@inline function _xy2bcf_store_grid!(grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                                     buf::CuDeviceVector{Complex{T}}, src_off::Int32,
                                     nlines::Int32, ::Val{SYV}, ::Val{K1fV}) where {T,GT,SYV,K1fV}
    K1f = Int32(K1fV); sy = Int32(SYV); K1 = Int32(2 * K1fV)
    total = nlines * K1f
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    idx = tid
    @inbounds while idx < total
        dy = idx ÷ K1f
        x = idx - dy * K1f
        v = buf[src_off + x * sy + dy + Int32(1)]
        if GT === Complex{T}
            grid[g_off_c + idx + Int32(1)] = v
        else
            p = g_off + dy * K1 + Int32(2) * x + Int32(1)
            grid[p] = real(v); grid[p + Int32(1)] = imag(v)
        end
        idx += nthreads
    end
    return nothing
end

# Full fused C2R pack + X backward IFFT -> contiguous coalesced global grid store.
# Uses smallest radix first (reverse(FX)) for maximum C2R+Stage1 parallelism & lowest register pressure.
@generated function _xy2bcf_c2r_x_bwd!(grid, g_off_c::Int32, g_off::Int32,
                                       buf, dst1::Int32, oth1::Int32, y_off::Int32,
                                       nlines::Int32, tw_x, tw_x_rc,
                                       ::Val{NPAD}, ::Val{SXYV}, ::Val{SYV},
                                       ::Val{K1fV}, ::Val{FX}) where {NPAD,SXYV,SYV,K1fV,FX}
    if length(FX) == 1
        return Expr(:block, Expr(:meta, :inline),
                    :(_xy2bcf_c2r_x_s2g1!(grid, g_off_c, g_off, buf, y_off, nlines, tw_x_rc, Val($SXYV), Val($K1fV), Val($(FX[1])))),
                    :(return Val(false)))
    end
    fx_rev = reverse(FX)
    return Expr(:block, Expr(:meta, :inline),
                :(_xy2bcf_c2r_x_stage1!(buf, dst1, y_off, nlines, tw_x_rc, Val($NPAD), Val($SXYV), Val($SYV), Val($K1fV), Val($(fx_rev[1])), Val(true))),
                :(res = _xy15_x_fwd_rest!(buf, dst1, oth1, nlines, tw_x, Val($NPAD), Val($SYV), Val($K1fV), Val($fx_rev), Val(1))),
                :(src = (res === Val(true)) ? dst1 : oth1),
                :(_xy2bcf_store_grid!(grid, g_off_c, g_off, buf, src, nlines, Val($SYV), Val($K1fV))),
                :(return res))
end

@generated function _xy15_y_fwd_2chunks!(spec, buf, off_scr::Int32, s_base::Int32,
                                         tw_y, ::Val{HXV}, ::Val{SXYV}, ::Val{SXCV},
                                         ::Val{K1hV}, ::Val{K2V}, ::Val{FY}) where {HXV,SXYV,SXCV,K1hV,K2V,FY}
    if length(FY) == 2
        R1, R2 = FY[1], FY[2]
        q1 = K2V ÷ R1
        rem_x = K1hV - HXV
        return quote
            $(Expr(:meta, :inline))
            HX = Int32($HXV)
            _xy15_stage!(buf, off_scr, Int32(0), HX, tw_y, Val($HXV), Val($SXCV), Val($SXYV), Val($K2V), Val(1), Val($q1), Val($R1), Val(-1), Val(true))
            _xy15_y_s2g!(spec, buf, off_scr, s_base, Int32(0), HX, tw_y, Val($HXV), Val($SXCV), Val($K1hV), Val($K2V), Val($R2), Val(-1))
            _xy15_stage!(buf, Int32(0), HX, Int32($rem_x), tw_y, Val($HXV), Val($SXYV), Val($SXYV), Val($K2V), Val(1), Val($q1), Val($R1), Val(-1), Val(true))
            _xy15_y_s2g!(spec, buf, Int32(0), s_base, HX, Int32($rem_x), tw_y, Val($HXV), Val($SXYV), Val($K1hV), Val($K2V), Val($R2), Val(-1))
            return nothing
        end
    else
        return quote
            $(Expr(:meta, :inline))
            HX = Int32($HXV)
            need_sync = _xy15_y_fwd_chunk!(spec, buf, Int32(0), off_scr, s_base, Int32(0), HX, tw_y,
                                           Val($HXV), Val($SXYV), Val($SXCV), Val($K1hV), Val($K2V), Val($FY))
            need_sync === Val(true) && sync_threads()
            _xy15_y_fwd_chunk!(spec, buf, HX, off_scr, s_base, HX, Int32($(K1hV - HXV)), tw_y,
                               Val($HXV), Val($SXYV), Val($SXCV), Val($K1hV), Val($K2V), Val($FY))
            return nothing
        end
    end
end

# -------------------------
# Even-K1 1.5-buffer & 2-buffer fused 2D XY kernels
# -------------------------
function _compact_fft_xy15_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                       tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                       tw_y::CuDeviceVector{Complex{T}},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT = _xy15_layout(Val(FX), Val(FY))
    _xy15_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y,
                    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT,
                    Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy15_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                 tw_x, tw_x_rc, tw_y,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{H2V}, ::Val{HXV},
                                 ::Val{SYBV}, ::Val{SXYV}, ::Val{SXCV}, ::Val{OFFY1V}, ::Val{OFFSCRV}, ::Val{TOTV},
                                 ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,H2V,HXV,SYBV,SXYV,SXCV,OFFY1V,OFFSCRV,TOTV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, TOTV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    H2 = Int32(H2V); off_y1 = Int32(OFFY1V); off_scr = Int32(OFFSCRV)
    g_base, g_base_c, s_base = _xy_slice_bases(K1, K1h, K1_fft, K2, K3)

    fx_fwd = _reverse_val(Val(FX))
    even_fx = _is_even_len(Val(FX))
    dst1 = (even_fx === Val(true)) ? off_y1 : off_scr
    oth1 = (even_fx === Val(true)) ? off_scr : off_y1
    _xy15_x_g2s_first!(buf, dst1, grid, g_base_c, g_base, H2, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    _xy15_x_fwd_rest!(buf, dst1, oth1, H2, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))
    _xy15_r2c_unpack!(buf, Int32(0), off_scr, H2, tw_x_rc, Val(K1fV), Val(SYBV), Val(SXYV))

    nb1 = K2 - H2
    g_off1_c = g_base_c + H2 * K1_fft; g_off1 = g_base + H2 * K1
    if even_fx === Val(true)
        _xy15_x_g2s_first!(buf, off_y1, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    else
        sync_threads()
        _xy15_x_g2s_first!(buf, off_scr, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    end
    _xy15_x_fwd_rest!(buf, dst1, oth1, nb1, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))
    _xy15_r2c_unpack!(buf, off_y1, off_scr, nb1, tw_x_rc, Val(K1fV), Val(SYBV), Val(SXYV))
    sync_threads()

    _xy15_y_fwd_2chunks!(spec, buf, off_scr, s_base, tw_y,
                         Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY))
    return nothing
end

function _compact_fft_xy15_bwd_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                       tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                       tw_y::CuDeviceVector{Complex{T}},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT = _xy15_layout(Val(FX), Val(FY))
    _xy15_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y,
                    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT,
                    Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy15_bwd_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                 tw_x, tw_x_rc, tw_y,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{H2V}, ::Val{HXV},
                                 ::Val{SYBV}, ::Val{SXYV}, ::Val{SXCV}, ::Val{OFFY1V}, ::Val{OFFSCRV}, ::Val{TOTV},
                                 ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,H2V,HXV,SYBV,SXYV,SXCV,OFFY1V,OFFSCRV,TOTV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, TOTV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    H2 = Int32(H2V); HX = Int32(HXV); off_y1 = Int32(OFFY1V); off_scr = Int32(OFFSCRV)
    g_base, g_base_c, s_base = _xy_slice_bases(K1, K1h, K1_fft, K2, K3)

    sync_y0 = _is_even_len(Val(FY))
    _xy15_y_bwd_chunk!(buf, spec, Int32(0), off_scr, s_base, Int32(0), HX, tw_y,
                       Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), sync_y0)
    _xy15_y_bwd_chunk!(buf, spec, HX, off_scr, s_base, HX, K1h - HX, tw_y,
                       Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), Val(true))

    nb1 = K2 - H2
    res1 = _xy2bcf_c2r_x_bwd!(grid, g_base_c + H2 * K1_fft, g_base + H2 * K1, buf, off_scr, off_y1, off_y1,
                              nb1, tw_x, tw_x_rc, Val(H2V), Val(SXYV), Val(SYBV), Val(K1fV), Val(FX))
    d0 = (res1 === Val(true)) ? off_y1 : off_scr
    o0 = (res1 === Val(true)) ? off_scr : off_y1
    _xy2bcf_c2r_x_bwd!(grid, g_base_c, g_base, buf, d0, o0, Int32(0),
                       H2, tw_x, tw_x_rc, Val(H2V), Val(SXYV), Val(SYBV), Val(K1fV), Val(FX))
    return nothing
end

function _compact_fft_xy2bcf_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                         tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                         tw_y::CuDeviceVector{Complex{T}},
                                         ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF = _xy2bcf_layout(Val(FX), Val(FY))
    _xy2bcf_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF,
                      Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                   tw_x, tw_x_rc, tw_y,
                                   ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                                   ::Val{SYV}, ::Val{SXYV}, ::Val{BUFV},
                                   ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,SYV,SXYV,BUFV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    off1 = Int32(BUFV)
    g_base, g_base_c, s_base = _xy_slice_bases(K1, K1h, K1_fft, K2, K3)

    fx_fwd = _reverse_val(Val(FX))
    _xy15_x_g2s_first!(buf, Int32(0), grid, g_base_c, g_base, K2, tw_x, Val(SYV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    res_x = _xy15_x_fwd_rest!(buf, Int32(0), off1, K2, tw_x, Val(K2V), Val(SYV), Val(K1fV), fx_fwd, Val(-1))
    x_src = (res_x === Val(true)) ? Int32(0) : off1
    y_dst = (res_x === Val(true)) ? off1 : Int32(0)

    _xy2bcf_r2c_y_fwd!(spec, buf, y_dst, x_src, s_base, tw_x_rc, tw_y,
                       Val(K1fV), Val(K1hV), Val(SYV), Val(SXYV), Val(K2V), Val(FY))
    return nothing
end

function _compact_fft_xy2bcf_bwd_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                         tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                         tw_y::CuDeviceVector{Complex{T}},
                                         ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF = _xy2bcf_layout(Val(FX), Val(FY))
    _xy2bcf_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF,
                      Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_bwd_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                   tw_x, tw_x_rc, tw_y,
                                   ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                                   ::Val{SYV}, ::Val{SXYV}, ::Val{BUFV},
                                   ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,SYV,SXYV,BUFV,FX,FY,K3V}
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y)
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    off1 = Int32(BUFV)
    g_base, g_base_c, s_base = _xy_slice_bases(K1, K1h, K1_fft, K2, K3)

    _xy15_y_bwd_chunk!(buf, spec, Int32(0), off1, s_base, Int32(0), K1h, tw_y,
                       Val(K1hV), Val(SXYV), Val(SXYV), Val(K1hV), Val(K2V), Val(FY), Val(true))
    _xy2bcf_c2r_x_bwd!(grid, g_base_c, g_base, buf, off1, Int32(0), Int32(0),
                       K2, tw_x, tw_x_rc, Val(K2V), Val(SXYV), Val(SYV), Val(K1fV), Val(FX))
    return nothing
end
