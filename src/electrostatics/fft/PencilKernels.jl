# ==============================================================================
#   1D-Pencil 3-Axis Compact FFT & Fused Z-Solve Kernels
# ==============================================================================
# Five high-occupancy batched-pencil kernels using contiguous TX-wide tiles
# (TX = 16 for Float32, 8 for Float64 -> 128-byte coalesced global lines and
# zero SMEM bank conflicts across every Stockham radix). Y and Z fuse Stage 1
# directly from global memory and the final stage directly back to global memory;
# Z additionally fuses the spectral G/Vc multiply (+ energy/virial) into its
# final forward stage (or a flat SMEM pass with virials) so the spectrum is
# read/written only once across Z.

function _emit_vc_acc!(ex::Expr, DUAL::Bool, asym::Symbol, as3sym::Symbol)
    if DUAL
        push!(ex.args, :(@inbounds if ch == Int32(1)
            vt1 = muladd($asym, Vcd[1, mr], vt1); vt2 = muladd($asym, Vcd[2, mr], vt2); vt3 = muladd($asym, Vcd[3, mr], vt3)
            vt4 = muladd($asym, Vcd[4, mr], vt4); vt5 = muladd($as3sym, Vcd[5, mr], vt5); vt6 = muladd($as3sym, Vcd[6, mr], vt6)
        else
            vt1 = muladd($asym, Vcq[1, mr], vt1); vt2 = muladd($asym, Vcq[2, mr], vt2); vt3 = muladd($asym, Vcq[3, mr], vt3)
            vt4 = muladd($asym, Vcq[4, mr], vt4); vt5 = muladd($as3sym, Vcq[5, mr], vt5); vt6 = muladd($as3sym, Vcq[6, mr], vt6)
        end))
    else
        push!(ex.args, :(@inbounds begin
            vt1 = muladd($asym, Vcq[1, mr], vt1); vt2 = muladd($asym, Vcq[2, mr], vt2); vt3 = muladd($asym, Vcq[3, mr], vt3)
            vt4 = muladd($asym, Vcq[4, mr], vt4); vt5 = muladd($as3sym, Vcq[5, mr], vt5); vt6 = muladd($as3sym, Vcq[6, mr], vt6)
        end))
    end
end

function _gen_solve_store_expr(R::Int, N::Int, M::Int, ENERGY::Bool, VIRIAL::Bool, DUAL::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    rh = R ÷ 2; nh = N >> 1
    for r in 0:(R - 1)
        if r < rh
            push!(ex.args, :(kz_o = j + Int32($(r * M))))
            neg_expr = false
        elseif iseven(R) || r > rh
            push!(ex.args, :(kz_o = Int32($(N - r * M)) - j))
            neg_expr = (iseven(R) && r == rh) ? :(j != Int32(0)) : true
        else
            push!(ex.args, :(kz_r = j + Int32($(r * M))), :(neg_zr = kz_r > Int32($nh)), :(kz_o = neg_zr ? (Int32($N) - kz_r) : kz_r))
            neg_expr = :neg_zr
        end
        push!(ex.args, :(mr = m_lx + kz_o * g_stride_oct), :(yr = y[$(r + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        if ENERGY
            push!(ex.args, :(a = abs2(yr)), :(et = muladd(a, Gm, et)))
            if VIRIAL
                as3_ex = neg_expr === false ? :a : (neg_expr === true ? :(-a) : :($neg_expr ? -a : a))
                push!(ex.args, :(as3 = $as3_ex))
                _emit_vc_acc!(ex, DUAL, :a, :as3)
            end
        end
        push!(ex.args, :(@inbounds dst[out0 + Int32($r) * ostep] = yr * Gm))
    end
    push!(ex.args, :(return et, vt1, vt2, vt3, vt4, vt5, vt6))
    return ex
end

# Single-stage Z (N == R): pairs conjugate modes (r, R - r) so G_oct and Vc_oct are loaded ONCE per pair.
function _gen_solve_reg_pair_expr(R::Int, ENERGY::Bool, VIRIAL::Bool, DUAL::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    outs = Vector{Symbol}(undef, R)
    function emit_single(r::Int)
        mr_ex = r == 0 ? :m0 : :(m0 + Int32($r) * g_stride_oct)
        sym = Symbol(:ys_, r); outs[r + 1] = sym
        push!(ex.args, :(mr = $mr_ex), :(yr = y[$(r + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        push!(ex.args, :($sym = yr * Gm))
        if ENERGY
            push!(ex.args, :(a = abs2(yr)), :(et = muladd(a, Gm, et)))
            VIRIAL && _emit_vc_acc!(ex, DUAL, :a, :a)
        end
    end
    emit_single(0)
    for r in 1:((R - 1) ÷ 2)
        rc = R - r
        sr = Symbol(:ys_, r); src = Symbol(:ys_, rc)
        outs[r + 1] = sr; outs[rc + 1] = src
        push!(ex.args, :(mr = m0 + Int32($r) * g_stride_oct), :(yp = y[$(r + 1)]), :(yn = y[$(rc + 1)]))
        push!(ex.args, DUAL ? :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])) : :(Gm = @inbounds Gq[mr]))
        push!(ex.args, :($sr = yp * Gm), :($src = yn * Gm))
        if ENERGY
            push!(ex.args, :(ap = abs2(yp)), :(an = abs2(yn)), :(asum = ap + an), :(et = muladd(asum, Gm, et)))
            if VIRIAL
                push!(ex.args, :(adif = ap - an))
                _emit_vc_acc!(ex, DUAL, :asum, :adif)
            end
        end
    end
    iseven(R) && emit_single(R ÷ 2)
    push!(ex.args, :(return $(Expr(:tuple, outs...)), et, vt1, vt2, vt3, vt4, vt5, vt6))
    return ex
end

@generated _solve_store_tuple!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}},
                               m_lx::Int32, g_stride_oct::Int32, j::Int32,
                               Gq, Vcq, Gd, Vcd, ch::Int32,
                               et::T, vt1::T, vt2::T, vt3::T, vt4::T, vt5::T, vt6::T,
                               ::Val{N}, ::Val{M}, ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {R,T,N,M,ENERGY,VIRIAL,DUAL} =
    _gen_solve_store_expr(R, N, M, ENERGY, VIRIAL, DUAL)

@generated _solve_tuple_reg(y::NTuple{R,Complex{T}}, m0::Int32, g_stride_oct::Int32, Gq, Vcq, Gd, Vcd, ch::Int32,
                            et::T, vt1::T, vt2::T, vt3::T, vt4::T, vt5::T, vt6::T,
                            ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {R,T,ENERGY,VIRIAL,DUAL} =
    _gen_solve_reg_pair_expr(R, ENERGY, VIRIAL, DUAL)

@generated function _pencil_dims(::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX}) where {EVENX,FX,FY,FZ,TX}
    k1f = prod(FX)
    k1 = EVENX ? 2 * k1f : k1f
    k1h = k1 ÷ 2 + 1
    k2 = prod(FY)
    k3 = prod(FZ)
    ntx = cld(k1h, TX)
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($k3), Val($ntx)))
end

# Transposed-in-SMEM Stockham stage: buf[k * SP + lx + 1], lx fastest (0..TX-1).
# Keeping a single loop induction variable `b` keeps register count <= 40 across radix-10 butterflies.
@inline function _pencil_stockham_stage!(dst, src, active_lines::Int32, tw,
                                         ::Val{TX}, ::Val{SP}, ::Val{N},
                                         ::Val{M}, ::Val{Q}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,M,Q,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < active_lines
            bf = b >> shift_x
            if M == 1
                l = bf; j = Int32(0)
            elseif Q == 1
                l = Int32(0); j = bf
            else
                l = bf ÷ Int32(M)
                j = bf - l * Int32(M)
            end
            in0 = (j + Int32(M) * l) * Int32(SP) + lx + Int32(1)
            istep = Int32(M * Q * SP)
            out0 = (j + Int32(M * R) * l) * Int32(SP) + lx + Int32(1)
            ostep = Int32(M * SP)
            _bf_step!(dst, src, in0, istep, out0, ostep, j * Int32(Q), tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    sync_threads()
    return nothing
end

# Fused Stage 1 (M == 1, twiddle-free): coalesced global read -> SMEM write.
@inline function _pencil_stage_g2s!(dst, spec, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = nbf * g_stride
    ostep = Int32(SP)
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            l = b >> shift_x
            in0 = g_base + l * g_stride + lx + Int32(1)
            out0 = (Int32(R) * l) * Int32(SP) + lx + Int32(1)
            _bf_step!(dst, spec, in0, istep, out0, ostep, Int32(0), tw, Val(R), Val(1), Val(SIGN))
        end
        b += nthreads
    end
    sync_threads()
    return nothing
end

# Fused final stage (Q == 1): SMEM read -> coalesced global write.
@inline function _pencil_stage_s2g!(spec, src, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = Int32((N ÷ R) * SP)
    ostep = nbf * g_stride
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            j = b >> shift_x
            in0 = j * Int32(SP) + lx + Int32(1)
            out0 = g_base + j * g_stride + lx + Int32(1)
            _bf_step!(spec, src, in0, istep, out0, ostep, j, tw, Val(R), Val(N ÷ R), Val(SIGN))
        end
        b += nthreads
    end
    return nothing
end

# Single-stage (N == R <= 10) in-register global -> global butterfly.
@inline function _pencil_stage_g2g!(spec, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{R}, ::Val{SIGN}) where {R,SIGN}
    tid = threadIdx().x - Int32(1)
    if tid < chunk_len
        in0 = g_base + tid + Int32(1)
        _bf_step!(spec, spec, in0, g_stride, in0, g_stride, Int32(0), tw, Val(R), Val(1), Val(SIGN))
    end
    return nothing
end

# Fused forward final Z stage (Q == 1) + octant G/Vc spectral solve -> SMEM write.
@inline function _pencil_stage_solve!(dst::CuDeviceVector{Complex{T}}, src, m_base_oct::Int32, g_stride_oct::Int32,
                                      neg_y::Bool, kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool,
                                      ch::Int32, Gq, Vcq, Gd, Vcd, tw,
                                      ::Val{TX}, ::Val{N}, ::Val{M}, ::Val{R},
                                      ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,TX,N,M,R,ENERGY,VIRIAL,DUAL}
    nbf = Int32(M)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = Int32(M * TX)
    ostep = Int32(M * TX)
    et = zero(T); vt1 = zero(T); vt2 = zero(T); vt3 = zero(T); vt4 = zero(T); vt5 = zero(T); vt6 = zero(T)
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            j = b >> shift_x
            in0 = j * Int32(TX) + lx + Int32(1)
            m_lx = m_base_oct + lx + Int32(1)
            y = _bf_eval(src, in0, istep, j, tw, Val(R), Val(M), Val(-1))
            et, vt1, vt2, vt3, vt4, vt5, vt6 = _solve_store_tuple!(
                dst, in0, ostep, y, m_lx, g_stride_oct, j, Gq, Vcq, Gd, Vcd, ch,
                et, vt1, vt2, vt3, vt4, vt5, vt6, Val(N), Val(M), Val(ENERGY), Val(VIRIAL), Val(DUAL))
        end
        b += nthreads
    end
    sync_threads()
    if ENERGY
        # blockDim().x is always a multiple of 32 (>= TX), so every iteration had the same lx = tid & mask_x.
        lx0 = tid & mask_x
        kx = kx_start + lx0
        w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
        e = w * Float64(et)
        if VIRIAL
            ws2 = neg_y ? -w : w
            return e, w * Float64(vt1), w * Float64(vt2), w * Float64(vt3), ws2 * Float64(vt4), w * Float64(vt5), ws2 * Float64(vt6)
        end
        return e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
end

# Flat SMEM octant G/Vc solve pass for ENERGY && VIRIAL: pairs conjugate modes (kz, N - kz)
# to halve G and Vc loads, applies exact sign parity (sgn2, sgn3, sgn2*sgn3) on Vc[4:6] (0 B spill).
@inline function _pencil_z_virial_pass!(sbuf::CuDeviceVector{Complex{T}}, m_base_oct::Int32, g_stride_oct::Int32,
                                        neg_y::Bool, lx_s::Int32, tid_s::Int32, kx_start::Int32, k1half::Int32, even1::Bool,
                                        G, Vc, ::Val{TX}, ::Val{N}) where {T,TX,N}
    shift_x = Int32(trailing_zeros(TX))
    K3h = Int32((N >> 1) + 1)
    et = zero(T); vt1 = zero(T); vt2 = zero(T); vt3 = zero(T); vt4 = zero(T); vt5 = zero(T); vt6 = zero(T)
    kz = tid_s >> shift_x
    kz_step = blockDim().x >> shift_x
    @inbounds while kz < K3h
        m_idx = m_base_oct + kz * g_stride_oct + lx_s + Int32(1)
        p_pos = (kz << shift_x) + lx_s + Int32(1)
        Gm = G[m_idx]
        v_pos = sbuf[p_pos]
        sbuf[p_pos] = v_pos * Gm
        a_sum = abs2(v_pos)
        a_dif = a_sum
        kz_c = Int32(N) - kz
        if (kz > Int32(0)) & (kz_c != kz)
            p_neg = (kz_c << shift_x) + lx_s + Int32(1)
            v_neg = sbuf[p_neg]
            sbuf[p_neg] = v_neg * Gm
            a_neg = abs2(v_neg)
            a_sum += a_neg
            a_dif -= a_neg
        end
        et = muladd(a_sum, Gm, et)
        vt1 = muladd(a_sum, Vc[1, m_idx], vt1); vt2 = muladd(a_sum, Vc[2, m_idx], vt2); vt3 = muladd(a_sum, Vc[3, m_idx], vt3)
        vt4 = muladd(a_sum, Vc[4, m_idx], vt4); vt5 = muladd(a_dif, Vc[5, m_idx], vt5); vt6 = muladd(a_dif, Vc[6, m_idx], vt6)
        kz += kz_step
    end
    kx = kx_start + lx_s
    w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
    ws2 = neg_y ? -w : w
    return (w * Float64(et),
            w * Float64(vt1), w * Float64(vt2), w * Float64(vt3),
            ws2 * Float64(vt4), w * Float64(vt5), ws2 * Float64(vt6))
end

@generated function _pencil_stockham_smem_run!(buf0, buf1, active_lines::Int32, tw,
                                               ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {TX,SP,N,F,SIGN}
    exs = Expr[]
    m = 1; ping = true
    for R in F
        q = N ÷ (R * m)
        dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
        push!(exs, :(_pencil_stockham_stage!($dst, $src, active_lines, tw, Val($TX), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
        m *= R; ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pencil_y_run!(spec::CuDeviceVector{Complex{T}}, g_base::Int32, g_stride::Int32,
                                   chunk_len::Int32, tw,
                                   ::Val{TX}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {T,TX,N,F,SIGN}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        push!(exs, :(_pencil_stage_g2g!(spec, g_base, g_stride, chunk_len, tw, Val($(F[1])), Val($SIGN))))
    elseif ns == 2
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[1])), Val($SIGN))))
        push!(exs, :(_pencil_stage_s2g!(spec, buf0, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[2])), Val($SIGN))))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
        R1 = F[1]
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R1), Val($SIGN))))
        m = R1; ping = true
        for k in 2:(ns - 1)
            R = F[k]; q = N ÷ (R * m)
            dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
            push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
            m *= R; ping = !ping
        end
        src_sym = ping ? :buf0 : :buf1
        push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($(F[ns])), Val($SIGN))))
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pencil_z_run!(spec::CuDeviceVector{Complex{T}}, g_base::Int32, g_stride::Int32,
                                   m_base_oct::Int32, g_stride_oct::Int32, neg_y::Bool,
                                   kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool, ch::Int32,
                                   Gq, Vcq, Gd, Vcd, acc, tw,
                                   ::Val{TX}, ::Val{N}, ::Val{F},
                                   ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,TX,N,F,ENERGY,VIRIAL,DUAL}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        R1 = F[1]
        push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
        push!(exs, :(tid = threadIdx().x - Int32(1)))
        push!(exs, :(if tid < chunk_len
            in0 = g_base + tid + Int32(1)
            m0 = m_base_oct + tid + Int32(1)
            y = _bf_eval(spec, in0, g_stride, Int32(0), tw, Val($R1), Val(1), Val(-1))
            et = zero($T); vt1 = zero($T); vt2 = zero($T); vt3 = zero($T); vt4 = zero($T); vt5 = zero($T); vt6 = zero($T)
            (ys, et, vt1, vt2, vt3, vt4, vt5, vt6) = _solve_tuple_reg(
                y, m0, g_stride_oct, Gq, Vcq, Gd, Vcd, ch,
                et, vt1, vt2, vt3, vt4, vt5, vt6, Val($ENERGY), Val($VIRIAL), Val($DUAL))
            if $ENERGY
                kx = kx_start + tid
                w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                e = w * Float64(et)
                if $VIRIAL
                    ws2 = neg_y ? -w : w
                    v1 = w * Float64(vt1); v2 = w * Float64(vt2); v3 = w * Float64(vt3)
                    v4 = ws2 * Float64(vt4); v5 = w * Float64(vt5); v6 = ws2 * Float64(vt6)
                end
            end
            yb = _butterfly_tuple(ys, Val(1))
            _store_tuple!(spec, in0, g_stride, yb)
        end))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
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
        dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
        if ENERGY && VIRIAL
            push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val(1), Val($Rs), Val(-1))))
            ping = !ping
            sbuf = ping ? :buf0 : :buf1
            mask_x_v = Int32(TX - 1)
            push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
            push!(exs, :(tid_s = threadIdx().x - Int32(1); lx_s = tid_s & $mask_x_v))
            if DUAL
                push!(exs, :(if lx_s < chunk_len
                    if ch == Int32(1)
                        e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_pass!($sbuf, m_base_oct, g_stride_oct, neg_y, lx_s, tid_s, kx_start, k1half, even1, Gd, Vcd, Val($TX), Val($N))
                    else
                        e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_pass!($sbuf, m_base_oct, g_stride_oct, neg_y, lx_s, tid_s, kx_start, k1half, even1, Gq, Vcq, Val($TX), Val($N))
                    end
                end))
            else
                push!(exs, :(if lx_s < chunk_len
                    e, v1, v2, v3, v4, v5, v6 = _pencil_z_virial_pass!($sbuf, m_base_oct, g_stride_oct, neg_y, lx_s, tid_s, kx_start, k1half, even1, Gq, Vcq, Val($TX), Val($N))
                end))
            end
            push!(exs, :(sync_threads()))
        else
            push!(exs, :((e, v1, v2, v3, v4, v5, v6) = _pencil_stage_solve!(
                $dst, $src, m_base_oct, g_stride_oct, neg_y, kx_start, chunk_len, k1half, even1, ch,
                Gq, Vcq, Gd, Vcd, tw, Val($TX), Val($N), Val($m), Val($Rs), Val($ENERGY), Val($VIRIAL), Val($DUAL))))
            ping = !ping
        end
        mb = 1
        for k in 1:(ns - 1)
            R = F[k]; q = N ÷ (R * mb)
            dst, src = ping ? (:buf1, :buf0) : (:buf0, :buf1)
            push!(exs, :(_pencil_stockham_stage!($dst, $src, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($mb), Val($q), Val($R), Val(1))))
            mb *= R; ping = !ping
        end
        src_sym = ping ? :buf0 : :buf1
        push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($Rs), Val(1))))
    end
    if ENERGY
        push!(exs, VIRIAL ? :(_block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))) : :(_block_accumulate1!(acc, e)))
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@inline function _pencil_x_r2c_store!(spec::CuDeviceVector{Complex{T}}, src, tw_x_rc,
                                      s_base::Int32, total_out::Int32, K1h::Int32, K1_fft::Int32,
                                      ::Val{EVENX}, ::Val{SPX}) where {T,EVENX,SPX}
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    idx = tid
    @inbounds while idx < total_out
        line = idx ÷ K1h
        kx = idx - line * K1h
        if EVENX
            if kx == Int32(0)
                z0 = src[line + Int32(1)]
                v = Complex{T}(real(z0) + imag(z0), zero(T))
            elseif kx == K1_fft
                z0 = src[line + Int32(1)]
                v = Complex{T}(real(z0) - imag(z0), zero(T))
            else
                zk = src[kx * Int32(SPX) + line + Int32(1)]
                zc = conj(src[(K1_fft - kx) * Int32(SPX) + line + Int32(1)])
                ze = T(0.5) * (zk + zc)
                zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
                v = ze + tw_x_rc[kx + Int32(1)] * zo
            end
        else
            v = src[kx * Int32(SPX) + line + Int32(1)]
        end
        spec[s_base + idx + Int32(1)] = v
        idx += nthreads
    end
    return nothing
end

# Pencil Kernel 1: Coalesced batched R2C along X (blocks = cld(K2 * K3 * B, TX))
function _pencil_x_r2c_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                               tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                               n_pencils::Int32,
                               ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,EVENX,FX,TX,SPX}
    vK1, vK1h, vK1f, _, _, _ = _pencil_dims(Val(EVENX), Val(FX), Val((2,)), Val((2,)), Val(TX))
    _pencil_x_r2c_body!(spec, grid, tw_x, tw_x_rc, n_pencils, vK1, vK1h, vK1f, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    return nothing
end

@inline function _pencil_x_r2c_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                     tw_x, tw_x_rc, n_pencils::Int32,
                                     ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,K1V,K1hV,K1fV,EVENX,FX,TX,SPX}
    grid = CUDA.Const(grid)
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc)
    bufsz = SPX * K1fV
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, bufsz * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV)
    bid = blockIdx().x - Int32(1)
    p0 = bid * Int32(TX)
    nb = min(Int32(TX), n_pencils - p0)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    g_base = p0 * K1; g_base_c = p0 * K1_fft; s_base = p0 * K1h
    total_in = nb * K1_fft; total_out = nb * K1h

    idx = tid
    @inbounds while idx < total_in
        line = idx ÷ K1_fft
        x = idx - line * K1_fft
        if EVENX && GT === Complex{T}
            buf0[x * Int32(SPX) + line + Int32(1)] = grid[g_base_c + idx + Int32(1)]
        elseif EVENX
            p = g_base + line * K1 + Int32(2) * x + Int32(1)
            buf0[x * Int32(SPX) + line + Int32(1)] = Complex{T}(grid[p], grid[p + Int32(1)])
        else
            buf0[x * Int32(SPX) + line + Int32(1)] = Complex{T}(grid[g_base + idx + Int32(1)], zero(T))
        end
        idx += nthreads
    end
    sync_threads()

    res_x = _pencil_stockham_smem_run!(buf0, buf1, nb, tw_x, Val(TX), Val(SPX), Val(K1fV), Val(FX), Val(-1))
    src_buf = (res_x === Val(true)) ? buf0 : buf1
    _pencil_x_r2c_store!(spec, src_buf, tw_x_rc, s_base, total_out, K1h, K1_fft, Val(EVENX), Val(SPX))
    return nothing
end

@inline function _pencil_y_body!(spec::CuDeviceVector{Complex{T}}, tw_y,
                                 ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                 ::Val{FY}, ::Val{TX}, ::Val{SIGN}, ::Val{DUAL}) where {T,K1hV,K2V,K3V,NTXV,FY,TX,SIGN,DUAL}
    tw_y = CUDA.Const(tw_y)
    K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    bid = blockIdx().x - Int32(1)
    z_tiles = K3 * Int32(NTXV)
    ch = DUAL ? (bid ÷ z_tiles) : Int32(0)
    rem_b = DUAL ? (bid - ch * z_tiles) : bid
    z = rem_b ÷ Int32(NTXV)
    cx = rem_b - z * Int32(NTXV)
    kx_start = cx * Int32(TX)
    chunk_len = min(Int32(TX), K1h - kx_start)
    g_base = (ch * K3 + z) * K2 * K1h + kx_start
    _pencil_y_run!(spec, g_base, K1h, chunk_len, tw_y, Val(TX), Val(K2V), Val(FY), Val(SIGN))
    return nothing
end

# Pencil Kernel 2: Coalesced tiled forward C2C along Y (blocks = cld(K1h, TX) * K3 * B)
function _pencil_y_c2c_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                   ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                   ::Val{TX}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,DUAL}
    _, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_y_body!(spec, tw_y, vK1h, vK2, vK3, vNTX, Val(FY), Val(TX), Val(-1), Val(DUAL))
    return nothing
end

# Pencil Kernel 3: Fused forward Z C2C + G/Vc spectral solve + backward Z C2C (blocks = cld(K1h, TX) * K2 * B)
function _pencil_z_solve_bwd_kernel!(spec::CuDeviceVector{Complex{T}},
                                     Gq::CuDeviceVector{T}, Vcq::CuDeviceMatrix{T},
                                     Gd::CuDeviceVector{T}, Vcd::CuDeviceMatrix{T},
                                     acc::CuDeviceVector{Float64},
                                     tw_z::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                     ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,ENERGY,VIRIAL,DUAL}
    vK1, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_z_body!(spec, Gq, Vcq, Gd, Vcd, acc, tw_z, vK1, vK1h, vK2, vK3, vNTX,
                    Val(FZ), Val(TX), Val(ENERGY), Val(VIRIAL), Val(DUAL))
    return nothing
end

@inline function _pencil_z_body!(spec::CuDeviceVector{Complex{T}},
                                 Gq, Vcq, Gd, Vcd, acc, tw_z,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                 ::Val{FZ}, ::Val{TX}, ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,K1V,K1hV,K2V,K3V,NTXV,FZ,TX,ENERGY,VIRIAL,DUAL}
    Gq = CUDA.Const(Gq); Vcq = CUDA.Const(Vcq)
    Gd = CUDA.Const(Gd); Vcd = CUDA.Const(Vcd)
    tw_z = CUDA.Const(tw_z)
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    bid = blockIdx().x - Int32(1)
    y_tiles = K2 * Int32(NTXV)
    ch = DUAL ? (bid ÷ y_tiles) : Int32(0)
    rem_b = DUAL ? (bid - ch * y_tiles) : bid
    y = rem_b ÷ Int32(NTXV)
    cx = rem_b - y * Int32(NTXV)
    kx_start = cx * Int32(TX)
    chunk_len = min(Int32(TX), K1h - kx_start)
    K2h = (K2 >> Int32(1)) + Int32(1)
    neg_y = y > (K2 >> Int32(1))
    ky_o = neg_y ? (K2 - y) : y
    g_stride = K1h * K2
    g_base = ch * g_stride * K3 + y * K1h + kx_start
    g_stride_oct = K1h * K2h
    m_base_oct = ky_o * K1h + kx_start
    k1half = K1 ÷ Int32(2)
    even1 = iseven(K1)
    _pencil_z_run!(spec, g_base, g_stride, m_base_oct, g_stride_oct, neg_y, kx_start, chunk_len, k1half, even1, ch,
                   Gq, Vcq, Gd, Vcd, acc, tw_z, Val(TX), Val(K3V), Val(FZ),
                   Val(ENERGY), Val(VIRIAL), Val(DUAL))
    return nothing
end

# Pencil Kernel 4: Coalesced tiled backward C2C along Y (blocks = cld(K1h, TX) * K3 * B)
function _pencil_y_c2c_bwd_kernel!(spec::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                   ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                   ::Val{TX}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,DUAL}
    _, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_y_body!(spec, tw_y, vK1h, vK2, vK3, vNTX, Val(FY), Val(TX), Val(1), Val(DUAL))
    return nothing
end

@inline function _pencil_x_c2r_store!(grid::CuDeviceVector{GT}, src::CuDeviceVector{Complex{T}},
                                      g_base::Int32, g_base_c::Int32, total_x::Int32,
                                      K1::Int32, K1_fft::Int32, ::Val{EVENX}, ::Val{SPX}) where {T,GT,EVENX,SPX}
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    idx = tid
    @inbounds while idx < total_x
        line = idx ÷ K1_fft
        x = idx - line * K1_fft
        v = src[x * Int32(SPX) + line + Int32(1)]
        if EVENX && GT === Complex{T}
            grid[g_base_c + idx + Int32(1)] = v
        elseif EVENX
            p = g_base + line * K1 + Int32(2) * x + Int32(1)
            grid[p] = real(v); grid[p + Int32(1)] = imag(v)
        else
            grid[g_base + idx + Int32(1)] = real(v)
        end
        idx += nthreads
    end
    return nothing
end

# Pencil Kernel 5: Coalesced batched C2R along X (blocks = cld(K2 * K3 * B, TX))
function _pencil_x_c2r_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                               tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                               n_pencils::Int32,
                               ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,EVENX,FX,TX,SPX}
    vK1, vK1h, vK1f, _, _, _ = _pencil_dims(Val(EVENX), Val(FX), Val((2,)), Val((2,)), Val(TX))
    _pencil_x_c2r_body!(grid, spec, tw_x, tw_x_rc, n_pencils, vK1, vK1h, vK1f, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    return nothing
end

@inline function _pencil_x_c2r_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                     tw_x, tw_x_rc, n_pencils::Int32,
                                     ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,K1V,K1hV,K1fV,EVENX,FX,TX,SPX}
    spec = CUDA.Const(spec)
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc)
    bufsz = SPX * K1fV
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, bufsz * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV)
    bid = blockIdx().x - Int32(1)
    p0 = bid * Int32(TX)
    nb = min(Int32(TX), n_pencils - p0)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    s_base = p0 * K1h; g_base = p0 * K1; g_base_c = p0 * K1_fft
    total_x = nb * K1_fft

    idx = tid
    @inbounds while idx < total_x
        line = idx ÷ K1_fft
        x = idx - line * K1_fft
        sp = s_base + line * K1h
        if EVENX
            if x == Int32(0)
                r0 = real(spec[sp + Int32(1)])
                rH = real(spec[sp + K1_fft + Int32(1)])
                v = Complex{T}(r0 + rH, r0 - rH)
            else
                Xk = spec[sp + x + Int32(1)]
                Xc = conj(spec[sp + (K1_fft - x) + Int32(1)])
                Xe = Xk + Xc
                Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
                v = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
            end
        else
            v = x < K1h ? spec[sp + x + Int32(1)] : conj(spec[sp + (K1 - x) + Int32(1)])
        end
        buf0[x * Int32(SPX) + line + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()

    res_x = _pencil_stockham_smem_run!(buf0, buf1, nb, tw_x, Val(TX), Val(SPX), Val(K1fV), Val(FX), Val(1))
    src_buf = (res_x === Val(true)) ? buf0 : buf1
    _pencil_x_c2r_store!(grid, src_buf, g_base, g_base_c, total_x, K1, K1_fft, Val(EVENX), Val(SPX))
    return nothing
end
