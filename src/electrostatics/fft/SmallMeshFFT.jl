# ==============================================================================
#   1-Launch Small-Mesh 3D FFT + Solve + iFFT (1-CTA All-in-SMEM & Persistent)
# ==============================================================================
# Eliminates multi-launch overhead and global `spec` traffic on compact meshes
# with 100% dynamic hardware-general gating (zero GPU-SKU hardcoding):
#   1. 1-CTA All-in-SMEM (`max(K1, K2, K3) <= 27`, e.g. 20³, 24³, 27³; NF = 1 or 2
#      when fitting opt-in SMEM): entire 3D R2C -> Solve -> 3D C2R executes inside
#      ONE CTA using in-place 1-stage / 2-stage DIT/DIF SMEM transforms (0 global
#      `spec` R/W, 0 grid barriers, 0 static SMEM, 1 CUDA graph node, freeing all
#      remaining SMs for concurrent direct pairs).
#   2. Single-Launch Persistent Grid (`max(K1, K2, K3) <= 36`, single or batched):
#      dynamically gated via `CUDA.active_blocks` (`bxy = K3 * NF <= nsm * bps`);
#      runs coherent Forward XY -> grid barrier -> Z+Solve+iZ -> grid barrier ->
#      Backward XY on L2-resident `spec` with a self-resetting flip-bit device
#      barrier (1 launch, CUDA-graph-replay safe, zero `CUDA.@atomic`).

const _SMALL_FFT_1CTA_MAX_DIM = 27
const _SMALL_FFT_1CTA_AUTO_ELEMS = 1728                # <= 12^3 auto-dispatches 1-CTA (1 SM) when uncontended
const _SMALL_FFT_PERS_MAX_DIM = 64                     # generalized up to 64^3 (grid-stride XY + XY15 + Nyquist Z)
const _SMALL_FFT_PERS_AUTO_MAX_DIM = 64
const _SMALL_FFT_PERS_ALWAYS_DIM = 27
const _SMALL_FFT_PERS_MAX_NF = 32                      # batched PIMD (NF = 4..32) + TriMesh (NF = 3)
const _SMALL_FFT_RED_BYTES = 7 * 32 * sizeof(Float64)  # dynamic SMEM tail (0 B static SMEM)

# ---------------- Sizing & digit-reversal index maps (CPU-testable) ----------------

@generated function _dit2_freq(slot::Int32, ::Val{F}) where {F}
    length(F) == 1 && return Expr(:block, Expr(:meta, :inline), :(return slot))
    R1 = Int32(F[1]); R2 = Int32(F[2])
    return Expr(:block, Expr(:meta, :inline), :(k2 = slot ÷ $R1; k1 = slot - k2 * $R1; return k2 + $R2 * k1))
end

@generated function _dit2_slot(k::Int32, ::Val{F}) where {F}
    length(F) == 1 && return Expr(:block, Expr(:meta, :inline), :(return k))
    R1 = Int32(F[1]); R2 = Int32(F[2])
    return Expr(:block, Expr(:meta, :inline), :(k1 = k ÷ $R2; k2 = k - k1 * $R2; return k1 + $R1 * k2))
end

function _small_fft_1cta_layout(::Type{T}, K1::Int, K2::Int, K3::Int,
                                even_x::Bool, fx::Tuple, fy::Tuple, fz::Tuple,
                                NF::Int, max_bytes::Int;
                                max_thr_blk::Int=1024) where {T<:AbstractFloat}
    max(K1, K2, K3) <= _SMALL_FFT_1CTA_MAX_DIM || return nothing
    (length(fx) <= 2 && length(fy) <= 2 && length(fz) <= 2 && NF >= 1) || return nothing
    K1h = K1 ÷ 2 + 1
    spec_elems = NF * K1h * K2 * K3
    spec_bytes = spec_elems * sizeof(Complex{T})
    rem_bytes = max_bytes - spec_bytes - _SMALL_FFT_RED_BYTES
    rem_bytes >= 0 || return nothing
    bz = 0; sp_x = 0; xscr_elems = 0
    if length(fx) == 2
        K1_fft = even_x ? (K1 ÷ 2) : K1
        nlines_slice = even_x ? K2 : cld(K2, 2)
        for cand in (NF * K3):-1:1
            sp = _fft_pad(cand * nlines_slice)
            if K1_fft * sp * sizeof(Complex{T}) <= rem_bytes
                bz = cand; sp_x = sp; xscr_elems = K1_fft * sp_x; break
            end
        end
        bz > 0 || return nothing
    end
    smem_bytes = spec_bytes + xscr_elems * sizeof(Complex{T}) + _SMALL_FFT_RED_BYTES
    cap = (min(T === Float64 ? 256 : 512, max_thr_blk)) & ~31
    cap >= 64 || return nothing
    threads = clamp(cld(max(cld(spec_elems, 12), K2 * K3 * NF), 32) * 32, min(128, cap), cap)
    return (smem_bytes=smem_bytes, spec_elems=spec_elems, bz=bz, sp_x=sp_x, xscr_elems=xscr_elems, threads=threads)
end

# ---------------- In-place 1-stage & 2-stage DIT/DIF SMEM primitives ----------------

@generated function _load_tuple(src, base::Int32, step::Int32, ::Val{R}) where {R}
    args = [k == 0 ? :(src[base]) : (k == 1 ? :(src[base + step]) : :(src[base + Int32($k) * step])) for k in 0:(R - 1)]
    return Expr(:block, Expr(:meta, :inline), :(@inbounds return $(Expr(:tuple, args...))))
end

@generated function _store_tw_tuple!(dst, base::Int32, step::Int32, tmul::Int32, tw,
                                     u::NTuple{R,Complex{T}}, ::Val{SIGN}) where {R,T,SIGN}
    ex = Expr(:block, Expr(:meta, :inline), :(@inbounds dst[base] = u[1]))
    for k in 1:(R - 1)
        idx = k == 1 ? :(base + step) : :(base + Int32($k) * step)
        twi = k == 1 ? :(tmul + Int32(1)) : :(tmul * Int32($k) + Int32(1))
        twv = SIGN == -1 ? :(tw[$twi]) : :(conj(tw[$twi]))
        push!(ex.args, :(@inbounds dst[$idx] = u[$(k + 1)] * $twv))
    end
    push!(ex.args, :(return nothing))
    return ex
end

@inline _smem_line_base(line::Int32, off::Int32, ::Int32, ::Int32, ::Val{:x}) = off + line + Int32(1)
@inline function _smem_line_base(line::Int32, off::Int32, K1h::Int32, K1hK2::Int32, ::Val{:y})
    sl = line ÷ K1h; return off + sl * K1hK2 + (line - sl * K1h) + Int32(1)
end
@inline function _smem_line_base(line::Int32, off::Int32, K1hK2::Int32, K1hK2K3::Int32, ::Val{:z})
    ch = line ÷ K1hK2; return off + ch * K1hK2K3 + (line - ch * K1hK2) + Int32(1)
end

# SIGN == -1: in-place DIT forward (natural -> digit-reversed k1 + R1*k2).
# SIGN == +1: in-place DIF backward (digit-reversed k1 + R1*k2 -> natural).
@generated function _smem_axis_inplace!(buf, off::Int32, n_lines::Int32, stride::Int32,
                                        p1::Int32, p2::Int32, tw,
                                        ::Val{F}, ::Val{AXIS}, ::Val{SIGN}) where {F,AXIS,SIGN}
    if length(F) == 1
        R = F[1]
        return quote
            $(Expr(:meta, :inline))
            tid = threadIdx().x - Int32(1); nt = blockDim().x; b = tid
            @inbounds while b < n_lines
                base = _smem_line_base(b, off, p1, p2, Val($(QuoteNode(AXIS))))
                _store_tuple!(buf, base, stride, _butterfly_tuple(_load_tuple(buf, base, stride, Val($R)), Val($SIGN)))
                b += nt
            end
            sync_threads(); return nothing
        end
    end
    R1 = F[1]; R2 = F[2]
    if SIGN == -1
        return quote
            $(Expr(:meta, :inline))
            tid = threadIdx().x - Int32(1); nt = blockDim().x; sR1 = Int32($R1) * stride
            tot1 = n_lines * Int32($R1); b = tid
            @inbounds while b < tot1
                line = b ÷ Int32($R1); n1 = b - line * Int32($R1)
                base = _smem_line_base(line, off, p1, p2, Val($(QuoteNode(AXIS)))) + n1 * stride
                u = _butterfly_tuple(_load_tuple(buf, base, sR1, Val($R2)), Val(-1))
                _store_tw_tuple!(buf, base, sR1, n1, tw, u, Val(-1))
                b += nt
            end
            sync_threads()
            tot2 = n_lines * Int32($R2); b = tid
            @inbounds while b < tot2
                line = b ÷ Int32($R2); k2 = b - line * Int32($R2)
                base = _smem_line_base(line, off, p1, p2, Val($(QuoteNode(AXIS)))) + k2 * sR1
                _store_tuple!(buf, base, stride, _butterfly_tuple(_load_tuple(buf, base, stride, Val($R1)), Val(-1)))
                b += nt
            end
            sync_threads(); return nothing
        end
    else
        return quote
            $(Expr(:meta, :inline))
            tid = threadIdx().x - Int32(1); nt = blockDim().x; sR1 = Int32($R1) * stride
            tot1 = n_lines * Int32($R2); b = tid
            @inbounds while b < tot1
                line = b ÷ Int32($R2); k2 = b - line * Int32($R2)
                base = _smem_line_base(line, off, p1, p2, Val($(QuoteNode(AXIS)))) + k2 * sR1
                u = _butterfly_tuple(_load_tuple(buf, base, stride, Val($R1)), Val(1))
                _store_tw_tuple!(buf, base, stride, k2, tw, u, Val(1))
                b += nt
            end
            sync_threads()
            tot2 = n_lines * Int32($R1); b = tid
            @inbounds while b < tot2
                line = b ÷ Int32($R1); n1 = b - line * Int32($R1)
                base = _smem_line_base(line, off, p1, p2, Val($(QuoteNode(AXIS)))) + n1 * stride
                _store_tuple!(buf, base, sR1, _butterfly_tuple(_load_tuple(buf, base, sR1, Val($R2)), Val(1)))
                b += nt
            end
            sync_threads(); return nothing
        end
    end
end

# ---------------- 1-CTA X-Axis R2C / C2R (1-stage in-reg & 2-stage chunked) ----------------

@generated function _r2c_even_reg_store!(spec, row::Int32, z::NTuple{K1f,Complex{T}}, tw_x_rc) where {K1f,T}
    ex = Expr(:block, Expr(:meta, :inline), :(z0 = z[1]),
              :(@inbounds spec[row + Int32(1)] = Complex{$T}(real(z0) + imag(z0), zero($T))),
              :(@inbounds spec[row + Int32($(K1f + 1))] = Complex{$T}(real(z0) - imag(z0), zero($T))))
    for kx in 1:(K1f ÷ 2)
        if iseven(K1f) && kx == K1f ÷ 2
            push!(ex.args, :(@inbounds spec[row + Int32($(kx + 1))] = conj(z[$(kx + 1)])))
        else
            mk = K1f - kx
            push!(ex.args, :((vk, vm) = _r2c_pair_combine(z[$(kx + 1)], z[$(mk + 1)], $T(0.5) * (@inbounds tw_x_rc[Int32($(kx + 1))]))),
                           :(@inbounds spec[row + Int32($(kx + 1))] = vk), :(@inbounds spec[row + Int32($(mk + 1))] = vm))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _r2c_odd_reg_store!(spec, row0::Int32, row1::Int32, has_y1::Bool, z::NTuple{K1,Complex{T}}) where {K1,T}
    ex = Expr(:block, Expr(:meta, :inline), :(z0 = z[1]),
              :(@inbounds spec[row0 + Int32(1)] = Complex{$T}(real(z0), zero($T))),
              :(has_y1 && (@inbounds spec[row1 + Int32(1)] = Complex{$T}(imag(z0), zero($T)))))
    for kx in 1:(K1 ÷ 2)
        mk = K1 - kx
        push!(ex.args, :(zk = z[$(kx + 1)]), :(zm = z[$(mk + 1)]),
                       :(@inbounds spec[row0 + Int32($(kx + 1))] = Complex{$T}($T(0.5) * (real(zk) + real(zm)), $T(0.5) * (imag(zk) - imag(zm)))),
                       :(has_y1 && (@inbounds spec[row1 + Int32($(kx + 1))] = Complex{$T}($T(0.5) * (imag(zk) + imag(zm)), $T(0.5) * (real(zm) - real(zk))))))
    end
    push!(ex.args, :(return nothing))
    return ex
end

@inline function _cta1_x_fwd!(spec::CuDeviceVector{Complex{T}}, xscr_off::Int32,
                              grid::CuDeviceVector{GT}, tw_x, tw_x_rc, bz::Int32, sp_x::Int32,
                              ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{K3V},
                              ::Val{EVENX}, ::Val{FX}, ::Val{NF}) where {T,GT,K1V,K1hV,K1fV,K2V,K3V,EVENX,FX,NF}
    tid = threadIdx().x - Int32(1); nt = blockDim().x; nslices = Int32(K3V * NF)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1f = Int32(K1fV); K2 = Int32(K2V); H2 = Int32(cld(K2V, 2))
    if length(FX) == 1
        if EVENX
            tot = K2 * nslices; l = tid
            @inbounds while l < tot
                z = GT === Complex{T} ? _butterfly_tuple(_load_tuple(grid, l * K1f + Int32(1), Int32(1), Val(K1fV)), Val(-1)) :
                                        _bf_eval_realpair(grid, l * K1 + Int32(1), Int32(2), Val(K1fV), Val(-1))
                _r2c_even_reg_store!(spec, l * K1h, z, tw_x_rc); l += nt
            end
        else
            tot = H2 * nslices; p = tid
            @inbounds while p < tot
                sl = p ÷ H2; m = p - sl * H2; y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < K2
                g_sl = sl * K2 * K1; s_sl = sl * K2 * K1h
                z = _bf_eval_odd2row(grid, g_sl + y0 * K1 + Int32(1), g_sl + y1 * K1 + Int32(1), has_y1, Int32(1), Val(K1V), Val(-1))
                _r2c_odd_reg_store!(spec, s_sl + y0 * K1h, s_sl + y1 * K1h, has_y1, z); p += nt
            end
        end
        sync_threads(); return nothing
    end
    sl0 = Int32(0)
    @inbounds while sl0 < nslices
        bz_cur = min(bz, nslices - sl0)
        if EVENX
            nlines = bz_cur * K2; tot_in = nlines * K1f; idx = tid
            while idx < tot_in
                line = idx ÷ K1f; x = idx - line * K1f; gl = sl0 * K2 + line
                v = GT === Complex{T} ? grid[gl * K1f + x + Int32(1)] :
                    Complex{T}(grid[gl * K1 + (x << Int32(1)) + Int32(1)], grid[gl * K1 + (x << Int32(1)) + Int32(2)])
                spec[xscr_off + x * sp_x + line + Int32(1)] = v; idx += nt
            end
            sync_threads()
            _smem_axis_inplace!(spec, xscr_off, nlines, sp_x, Int32(0), Int32(0), tw_x, Val(FX), Val(:x), Val(-1))
            np = Int32(K1fV ÷ 2 + 1); half_k = Int32(K1fV ÷ 2); ev_f = iseven(K1fV); idx = tid
            while idx < nlines * np
                line = idx ÷ np; kx = idx - line * np; row = (sl0 * K2 + line) * K1h
                if kx == Int32(0)
                    z0 = spec[xscr_off + line + Int32(1)]
                    spec[row + Int32(1)] = Complex{T}(real(z0) + imag(z0), zero(T))
                    spec[row + K1f + Int32(1)] = Complex{T}(real(z0) - imag(z0), zero(T))
                elseif ev_f && kx == half_k
                    spec[row + kx + Int32(1)] = conj(spec[xscr_off + _dit2_slot(kx, Val(FX)) * sp_x + line + Int32(1)])
                else
                    zk = spec[xscr_off + _dit2_slot(kx, Val(FX)) * sp_x + line + Int32(1)]
                    zm = spec[xscr_off + _dit2_slot(K1f - kx, Val(FX)) * sp_x + line + Int32(1)]
                    vk, vm = _r2c_pair_combine(zk, zm, T(0.5) * tw_x_rc[kx + Int32(1)])
                    spec[row + kx + Int32(1)] = vk; spec[row + (K1f - kx) + Int32(1)] = vm
                end
                idx += nt
            end
        else
            nlines = bz_cur * H2; idx = tid
            while idx < nlines * K1
                line = idx ÷ K1; x = idx - line * K1; dsl = line ÷ H2; m = line - dsl * H2
                y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < K2; g_sl = (sl0 + dsl) * K2 * K1
                spec[xscr_off + x * sp_x + line + Int32(1)] = Complex{T}(grid[g_sl + y0 * K1 + x + Int32(1)],
                                                                         has_y1 ? grid[g_sl + y1 * K1 + x + Int32(1)] : zero(T))
                idx += nt
            end
            sync_threads()
            _smem_axis_inplace!(spec, xscr_off, nlines, sp_x, Int32(0), Int32(0), tw_x, Val(FX), Val(:x), Val(-1))
            idx = tid
            while idx < nlines * K1h
                line = idx ÷ K1h; kx = idx - line * K1h; dsl = line ÷ H2; m = line - dsl * H2
                y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < K2
                s_sl = (sl0 + dsl) * K2 * K1h; row0 = s_sl + y0 * K1h; row1 = s_sl + y1 * K1h
                if kx == Int32(0)
                    z0 = spec[xscr_off + line + Int32(1)]
                    spec[row0 + Int32(1)] = Complex{T}(real(z0), zero(T))
                    has_y1 && (spec[row1 + Int32(1)] = Complex{T}(imag(z0), zero(T)))
                else
                    zk = spec[xscr_off + _dit2_slot(kx, Val(FX)) * sp_x + line + Int32(1)]
                    zm = spec[xscr_off + _dit2_slot(K1 - kx, Val(FX)) * sp_x + line + Int32(1)]
                    spec[row0 + kx + Int32(1)] = Complex{T}(T(0.5) * (real(zk) + real(zm)), T(0.5) * (imag(zk) - imag(zm)))
                    has_y1 && (spec[row1 + kx + Int32(1)] = Complex{T}(T(0.5) * (imag(zk) + imag(zm)), T(0.5) * (real(zm) - real(zk))))
                end
                idx += nt
            end
        end
        sync_threads(); sl0 += bz
    end
    return nothing
end

@inline function _cta1_x_bwd!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                              xscr_off::Int32, tw_x, tw_x_rc, bz::Int32, sp_x::Int32,
                              ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{K3V},
                              ::Val{EVENX}, ::Val{FX}, ::Val{NF}) where {T,GT,K1V,K1hV,K1fV,K2V,K3V,EVENX,FX,NF}
    tid = threadIdx().x - Int32(1); nt = blockDim().x; nslices = Int32(K3V * NF)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1f = Int32(K1fV); K2 = Int32(K2V); H2 = Int32(cld(K2V, 2))
    if length(FX) == 1
        if EVENX
            tot = K2 * nslices; l = tid
            @inbounds while l < tot
                vals = _butterfly_tuple(_c2r_x_load_tuple(spec, l * K1h, Int32(0), tw_x_rc, Val(K1fV), Val(1), Val(K1fV)), Val(1))
                GT === Complex{T} ? _store_tuple!(grid, l * K1f + Int32(1), Int32(1), vals) :
                                    _bf_store_realpair!(grid, l * K1 + Int32(1), Int32(2), vals)
                l += nt
            end
        else
            tot = H2 * nslices; p = tid
            @inbounds while p < tot
                sl = p ÷ H2; m = p - sl * H2; y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < K2
                s_sl = sl * K2 * K1h; g_sl = sl * K2 * K1
                vals = _butterfly_tuple(_odd_c2r_x_load_tuple(spec, s_sl + y0 * K1h, s_sl + y1 * K1h, has_y1,
                                                              Int32(0), Val(K1V), Val(K1hV), Val(1), Val(K1V)), Val(1))
                _bf_store_odd2row!(grid, g_sl + y0 * K1 + Int32(1), g_sl + y1 * K1 + Int32(1), has_y1, vals); p += nt
            end
        end
        return nothing
    end
    sl0 = Int32(0)
    @inbounds while sl0 < nslices
        bz_cur = min(bz, nslices - sl0)
        if EVENX
            nlines = bz_cur * K2; tot_p = nlines * K1f; idx = tid
            while idx < tot_p
                line = idx ÷ K1f; xr = idx - line * K1f; row = (sl0 * K2 + line) * K1h
                v = xr == Int32(0) ? (r0 = real(spec[row + Int32(1)]); rH = real(spec[row + K1f + Int32(1)]); Complex{T}(r0 + rH, r0 - rH)) :
                                     _c2r_pack_elem(spec, row, xr, K1f, tw_x_rc)
                spec[xscr_off + _dit2_slot(xr, Val(FX)) * sp_x + line + Int32(1)] = v; idx += nt
            end
            sync_threads()
            _smem_axis_inplace!(spec, xscr_off, nlines, sp_x, Int32(0), Int32(0), tw_x, Val(FX), Val(:x), Val(1))
            idx = tid
            while idx < tot_p
                line = idx ÷ K1f; x = idx - line * K1f; gl = sl0 * K2 + line
                v = spec[xscr_off + x * sp_x + line + Int32(1)]
                if GT === Complex{T}
                    grid[gl * K1f + x + Int32(1)] = v
                else
                    gp = gl * K1 + (x << Int32(1)) + Int32(1); grid[gp] = real(v); grid[gp + Int32(1)] = imag(v)
                end
                idx += nt
            end
        else
            nlines = bz_cur * H2; idx = tid
            while idx < nlines * K1
                line = idx ÷ K1; xr = idx - line * K1; dsl = line ÷ H2; m = line - dsl * H2
                y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < K2
                s_sl = (sl0 + dsl) * K2 * K1h; row0 = s_sl + y0 * K1h; row1 = s_sl + y1 * K1h
                v = xr == Int32(0) ? Complex{T}(real(spec[row0 + Int32(1)]), has_y1 ? real(spec[row1 + Int32(1)]) : zero(T)) :
                                     _odd_c2r_pack_elem(spec, row0, row1, has_y1, xr, K1, K1h)
                spec[xscr_off + _dit2_slot(xr, Val(FX)) * sp_x + line + Int32(1)] = v; idx += nt
            end
            sync_threads()
            _smem_axis_inplace!(spec, xscr_off, nlines, sp_x, Int32(0), Int32(0), tw_x, Val(FX), Val(:x), Val(1))
            idx = tid
            while idx < bz_cur * K2 * K1
                row_i = idx ÷ K1; x = idx - row_i * K1; dsl = row_i ÷ K2; y = row_i - dsl * K2
                v = spec[xscr_off + x * sp_x + (dsl * H2 + (y >> Int32(1))) + Int32(1)]
                grid[(sl0 * K2 + row_i) * K1 + x + Int32(1)] = ((y & Int32(1)) == Int32(0)) ? real(v) : imag(v)
                idx += nt
            end
        end
        sl0 + bz < nslices && sync_threads(); sl0 += bz
    end
    return nothing
end

# ---------------- 1-CTA All-in-SMEM Kernel (Zero static SMEM, 1 launch, 1 SM) ----------------

@inline function _cta1_reduce_write!(acc::CuDeviceVector{Float64}, red::CuDeviceVector{Float64},
                                     vals::NTuple{7,Float64}, ::Val{VIRIAL}) where {VIRIAL}
    tid0 = threadIdx().x - Int32(1); lane = (tid0 & Int32(31)) + Int32(1)
    warp = (tid0 >> Int32(5)) + Int32(1); nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    if VIRIAL
        s1 = _warp_sum(vals[1]); s2 = _warp_sum(vals[2]); s3 = _warp_sum(vals[3]); s4 = _warp_sum(vals[4])
        s5 = _warp_sum(vals[5]); s6 = _warp_sum(vals[6]); s7 = _warp_sum(vals[7])
        lane == Int32(1) && (o = (warp - Int32(1)) * Int32(7); @inbounds (red[o+1]=s1; red[o+2]=s2; red[o+3]=s3; red[o+4]=s4; red[o+5]=s5; red[o+6]=s6; red[o+7]=s7))
        sync_threads()
        if warp == Int32(1)
            ok = lane <= nwarps; o = (lane - Int32(1)) * Int32(7)
            @inbounds (t1=_warp_sum(ok ? red[o+1] : 0.0); t2=_warp_sum(ok ? red[o+2] : 0.0); t3=_warp_sum(ok ? red[o+3] : 0.0); t4=_warp_sum(ok ? red[o+4] : 0.0); t5=_warp_sum(ok ? red[o+5] : 0.0); t6=_warp_sum(ok ? red[o+6] : 0.0); t7=_warp_sum(ok ? red[o+7] : 0.0))
            lane == Int32(1) && (@inbounds (acc[1]=t1; acc[2]=t2; acc[3]=t3; acc[4]=t4; acc[5]=t5; acc[6]=t6; acc[7]=t7))
        end
    else
        s = _warp_sum(vals[1]); lane == Int32(1) && (@inbounds red[warp] = s)
        sync_threads()
        if warp == Int32(1)
            t = _warp_sum(lane <= nwarps ? (@inbounds red[lane]) : 0.0)
            lane == Int32(1) && (@inbounds (acc[1]=t; acc[2]=0.0; acc[3]=0.0; acc[4]=0.0; acc[5]=0.0; acc[6]=0.0; acc[7]=0.0))
        end
    end
    return nothing
end

function _small_mesh_1cta_kernel!(grid::CuDeviceVector{GT}, Gs, Vcs, acc::CuDeviceVector{Float64},
                                  tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                  tw_y::CuDeviceVector{Complex{T}}, tw_z::CuDeviceVector{Complex{T}},
                                  bz::Int32, sp_x::Int32, xscr_elems::Int32,
                                  ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                  ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{NF},
                                  ::Val{TRICLINIC}) where {T,GT,EVENX,FX,FY,FZ,ENERGY,VIRIAL,NF,TRICLINIC}
    vK1, vK1h, vK1f, vK2, vK3, _ = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(8))
    _small_mesh_1cta_body!(grid, Gs, Vcs, acc, tw_x, tw_x_rc, tw_y, tw_z, bz, sp_x, xscr_elems,
                           vK1, vK1h, vK1f, vK2, vK3, Val(EVENX), Val(FX), Val(FY), Val(FZ),
                           Val(ENERGY), Val(VIRIAL), Val(NF), Val(TRICLINIC))
    return nothing
end

@inline function _small_mesh_1cta_body!(grid::CuDeviceVector{GT}, Gs, Vcs, acc::CuDeviceVector{Float64},
                                        tw_x::CuDeviceVector{Complex{T}}, tw_x_rc, tw_y, tw_z,
                                        bz::Int32, sp_x::Int32, xscr_elems::Int32,
                                        ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{K3V},
                                        ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                        ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{NF},
                                        ::Val{TRICLINIC}) where {T,GT,K1V,K1hV,K1fV,K2V,K3V,EVENX,FX,FY,FZ,ENERGY,VIRIAL,NF,TRICLINIC}
    Gs = _const_ch(Gs); Vcs = _const_ch(Vcs)
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y); tw_z = CUDA.Const(tw_z)
    spec_elems = Int32(NF * K1hV * K2V * K3V)
    spec = @inbounds CuDynamicSharedArray(Complex{T}, Int(spec_elems + xscr_elems), 0)
    red = @inbounds CuDynamicSharedArray(Float64, 7 * 32, Int(spec_elems + xscr_elems) * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    K1hK2 = K1h * K2; K1hK2K3 = K1hK2 * K3

    _cta1_x_fwd!(spec, spec_elems, grid, tw_x, tw_x_rc, bz, sp_x,
                 Val(K1V), Val(K1hV), Val(K1fV), Val(K2V), Val(K3V), Val(EVENX), Val(FX), Val(NF))
    _smem_axis_inplace!(spec, Int32(0), K1h * K3 * Int32(NF), K1h, K1h, K1hK2, tw_y, Val(FY), Val(:y), Val(-1))
    _smem_axis_inplace!(spec, Int32(0), K1hK2 * Int32(NF), K1hK2, K1hK2, K1hK2K3, tw_z, Val(FZ), Val(:z), Val(-1))

    tid = threadIdx().x - Int32(1); nt = blockDim().x
    K2h = (K2 >> Int32(1)) + Int32(1); k1half = K1 >> Int32(1); even1 = iseven(K1V)
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    idx = tid
    @inbounds while idx < spec_elems
        rem = idx ÷ K1h; kx = idx - rem * K1h
        rem2 = rem ÷ K2; y_slot = rem - rem2 * K2
        ch = NF > 1 ? (rem2 ÷ K3) : Int32(0)
        z_slot = NF > 1 ? (rem2 - ch * K3) : rem2
        ky = _dit2_freq(y_slot, Val(FY)); kz = _dit2_freq(z_slot, Val(FZ))
        neg2 = !TRICLINIC && (ky > (K2 >> Int32(1)))
        neg3 = !TRICLINIC && (kz > (K3 >> Int32(1)))
        mr = TRICLINIC ? (kx + K1h * (ky + K2 * kz) + Int32(1)) :
                         (kx + K1h * ((neg2 ? (K2 - ky) : ky) + K2h * (neg3 ? (K3 - kz) : kz)) + Int32(1))
        zval = spec[idx + Int32(1)]; Gm = _ch_g(Gs, ch, mr)
        spec[idx + Int32(1)] = zval * Gm
        if ENERGY
            w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
            a = w * Float64(abs2(zval))
            e = muladd(a, Float64(Gm), e)
            if VIRIAL
                a2 = neg2 ? -a : a; a3 = neg3 ? -a : a; a23 = (neg2 != neg3) ? -a : a
                v1 = muladd(a, Float64(_ch_vc(Vcs, Int32(1), ch, mr)), v1); v2 = muladd(a, Float64(_ch_vc(Vcs, Int32(2), ch, mr)), v2)
                v3 = muladd(a, Float64(_ch_vc(Vcs, Int32(3), ch, mr)), v3); v4 = muladd(a2, Float64(_ch_vc(Vcs, Int32(4), ch, mr)), v4)
                v5 = muladd(a3, Float64(_ch_vc(Vcs, Int32(5), ch, mr)), v5); v6 = muladd(a23, Float64(_ch_vc(Vcs, Int32(6), ch, mr)), v6)
            end
        end
        idx += nt
    end
    sync_threads()
    ENERGY && _cta1_reduce_write!(acc, red, (e, v1, v2, v3, v4, v5, v6), Val(VIRIAL))

    _smem_axis_inplace!(spec, Int32(0), K1hK2 * Int32(NF), K1hK2, K1hK2, K1hK2K3, tw_z, Val(FZ), Val(:z), Val(1))
    _smem_axis_inplace!(spec, Int32(0), K1h * K3 * Int32(NF), K1h, K1h, K1hK2, tw_y, Val(FY), Val(:y), Val(1))
    _cta1_x_bwd!(grid, spec, spec_elems, tw_x, tw_x_rc, bz, sp_x,
                 Val(K1V), Val(K1hV), Val(K1fV), Val(K2V), Val(K3V), Val(EVENX), Val(FX), Val(NF))
    return nothing
end
