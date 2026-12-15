# ==============================================================================
#   Single-Launch Persistent Grid 3D FFT + Solve + iFFT (up to 64³ & Batched PIMD)
# ==============================================================================
# Generalized single-launch cooperative persistent FFT kernel supporting:
#   - Meshes up to `64³` (`XYMODE ∈ {2 (XY15), 3 (XY2BCF), 4 (XYOdd)}`).
#   - Grid-stride XY loops in Phase 1 & Phase 3 (`nblocks = min(max(bxy, total_z), nsm * bps)`),
#     enabling batched Rank-2 `TriMesh` (`NF = 3`) and batched `PIMD` (`NF = 4..32`)
#     without ever exceeding resident CTA capacity at the cooperative grid barrier.
#   - Nyquist `kx = K1/2` tail-packed Z-solve in Phase 2 (`_z_tiles_per_ch`).
#   - Self-resetting flip-bit device barrier (zero `CUDA.@atomic`, CUDA-graph safe).
#   - NEVER launched under concurrent saturating Pairs (`concurrent=true` routes to
#     1-CTA All-in-SMEM `<= 27³` or 3-launch `CompactFFT` in `Dispatch.jl`).

let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p") :
        ("i8 addrspace(1)* %p", "%q = bitcast i8 addrspace(1)* %p to i32 addrspace(1)*\n        ", "i32 addrspace(1)* %q")
    ir_fa = """
    define i32 @entry($sig, i32 %v) #0 {
        $(cast)%old = atomicrmw add $ptr, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """
    ir_ld = """
    define i32 @entry($sig) #0 {
        $(cast)%v = load volatile i32, $ptr, align 4
        ret i32 %v
    }
    attributes #0 = { alwaysinline }
    """
    @eval @inline _fetch_add_u32_dev!(p::Core.LLVMPtr{UInt32,1}, v::UInt32) =
        Base.llvmcall(($ir_fa, "entry"), UInt32, Tuple{Core.LLVMPtr{UInt32,1},UInt32}, p, v)
    @eval @inline _ld_volatile_u32(p::Core.LLVMPtr{UInt32,1}) =
        Base.llvmcall(($ir_ld, "entry"), UInt32, Tuple{Core.LLVMPtr{UInt32,1}}, p)
end

@inline function _grid_barrier_sync!(bar::CuDeviceVector{UInt32}, nblocks::UInt32)
    sync_threads()
    if threadIdx().x == Int32(1)
        CUDA.threadfence()
        nb = blockIdx().x == Int32(1) ? (UInt32(0x80000000) - (nblocks - UInt32(1))) : UInt32(1)
        p = pointer(bar, 1)
        old_arr = _fetch_add_u32_dev!(p, nb)
        while ((_ld_volatile_u32(p) ⊻ old_arr) & UInt32(0x80000000)) == UInt32(0)
        end
        CUDA.threadfence()
    end
    sync_threads()
    return nothing
end

@inline function _xy_slice_bases_id(xy_id::Int32, K1::Int32, K1h::Int32, K1f::Int32, K2::Int32, K3::Int32)
    ch = xy_id ÷ K3
    z = xy_id - ch * K3
    cz = (ch * K3 + z) * K2
    return cz * K1, cz * K1f, cz * K1h
end

# Coherent (non-CUDA.Const) global->SMEM loaders for persistent Phase 1 & Phase 3.
@inline function _pers_x_g2s!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32,
                              grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                              nlines::Int32, tw, ::Val{SY}, ::Val{K1fV}, ::Val{R}) where {T,GT,SY,K1fV,R}
    Q = K1fV ÷ R; total = nlines * Int32(Q); b = threadIdx().x - Int32(1); nt = blockDim().x
    @inbounds while b < total
        dy = Q == 1 ? b : (b ÷ Int32(Q)); l = Q == 1 ? Int32(0) : (b - dy * Int32(Q))
        out0 = dst_off + (Int32(R) * l) * Int32(SY) + dy + Int32(1)
        if GT === Complex{T}
            _bf_step!(buf, grid, g_off_c + dy * Int32(K1fV) + l + Int32(1), Int32(Q), out0, Int32(SY), Int32(0), tw, Val(R), Val(1), Val(-1))
        else
            _store_tuple!(buf, out0, Int32(SY), _bf_eval_realpair(grid, g_off + dy * Int32(2 * K1fV) + Int32(2) * l + Int32(1), Int32(2 * Q), Val(R), Val(-1)))
        end
        b += nt
    end
    sync_threads(); return nothing
end

@inline function _pers_odd_x_g2s!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32,
                                  grid::CuDeviceVector{T}, g_off::Int32,
                                  ::Val{K1V}, ::Val{K2V}, ::Val{H2V}, ::Val{SYBV}, ::Val{R}) where {T,K1V,K2V,H2V,SYBV,R}
    Q = K1V ÷ R; total = Int32(H2V * Q); b = threadIdx().x - Int32(1); nt = blockDim().x
    @inbounds while b < total
        m = Q == 1 ? b : (b ÷ Int32(Q)); l = Q == 1 ? Int32(0) : (b - m * Int32(Q))
        y0 = m << Int32(1); y1 = y0 + Int32(1); has_y1 = y1 < Int32(K2V)
        vals = _bf_eval_odd2row(grid, g_off + y0 * Int32(K1V) + l + Int32(1), g_off + y1 * Int32(K1V) + l + Int32(1), has_y1, Int32(Q), Val(R), Val(-1))
        _store_tuple!(buf, dst_off + (Int32(R) * l) * Int32(SYBV) + m + Int32(1), Int32(SYBV), vals)
        b += nt
    end
    sync_threads(); return nothing
end

@inline function _pers_y_g2s!(buf, dst_off::Int32, spec, s_base::Int32, tw,
                              ::Val{K1hV}, ::Val{DST_SP}, ::Val{K2V}, ::Val{R}) where {K1hV,DST_SP,K2V,R}
    Q = K2V ÷ R; total = Int32(K1hV * Q); b = threadIdx().x - Int32(1); nt = blockDim().x
    @inbounds while b < total
        l = b ÷ Int32(K1hV); lx = b - l * Int32(K1hV)
        _bf_step!(buf, spec, s_base + l * Int32(K1hV) + lx + Int32(1), Int32(Q * K1hV),
                  dst_off + (Int32(R) * l) * Int32(DST_SP) + lx + Int32(1), Int32(DST_SP), Int32(0), tw, Val(R), Val(1), Val(1))
        b += nt
    end
    sync_threads(); return nothing
end

@inline function _pers_xy15_y_g2s!(buf, dst_off::Int32, spec, s_base::Int32, kx0::Int32, clen::Int32, tw,
                                   ::Val{NPAD}, ::Val{DST_SP}, ::Val{K1hV}, ::Val{K2V}, ::Val{R},
                                   ::Val{DO_SYNC}) where {NPAD,DST_SP,K1hV,K2V,R,DO_SYNC}
    Q = K2V ÷ R; total = Int32(NPAD * Q); b = threadIdx().x - Int32(1); nt = blockDim().x
    istep = Int32(Q * K1hV); ostep = Int32(DST_SP)
    @inbounds while b < total
        l = b ÷ Int32(NPAD); lx = b - l * Int32(NPAD)
        if lx < clen
            in0 = s_base + l * Int32(K1hV) + kx0 + lx + Int32(1)
            out0 = dst_off + (Int32(R) * l) * Int32(DST_SP) + lx + Int32(1)
            _bf_step!(buf, spec, in0, istep, out0, ostep, Int32(0), tw, Val(R), Val(1), Val(1))
        end
        b += nt
    end
    DO_SYNC && sync_threads(); return nothing
end

@generated function _pers_xy15_y_bwd_chunk!(buf, spec, y_col_off::Int32, scr_off::Int32,
                                            s_base::Int32, kx0::Int32, clen::Int32, tw,
                                            ::Val{HX}, ::Val{SXY}, ::Val{SXC}, ::Val{K1hV}, ::Val{K2V}, ::Val{FY},
                                            ::Val{SYNC_LAST}) where {HX,SXY,SXC,K1hV,K2V,FY,SYNC_LAST}
    ns = length(FY); R1 = FY[1]; exs = Expr[]
    if ns == 1
        push!(exs, :(_pers_xy15_y_g2s!(buf, y_col_off, spec, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($R1), Val($SYNC_LAST))))
    else
        ping = isodd(ns); dst1, dsp1 = ping ? (:y_col_off, SXY) : (:scr_off, SXC)
        push!(exs, :(_pers_xy15_y_g2s!(buf, $dst1, spec, s_base, kx0, clen, tw, Val($HX), Val($dsp1), Val($K1hV), Val($K2V), Val($R1), Val(true))))
        m = R1
        for k in 2:ns
            R = FY[k]; q = K2V ÷ (R * m); dsync = (k == ns) ? SYNC_LAST : true
            dst, src, dsp, ssp = ping ? (:scr_off, :y_col_off, SXC, SXY) : (:y_col_off, :scr_off, SXY, SXC)
            push!(exs, :(_xy15_stage!(buf, $dst, $src, clen, tw, Val($HX), Val($dsp), Val($ssp), Val($K2V), Val($m), Val($q), Val($R), Val(1), Val($dsync))))
            m *= R; ping = !ping
        end
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pers_y_bwd!(buf, spec, y_off::Int32, scr_off::Int32, s_base::Int32, tw_y,
                                 ::Val{K1hV}, ::Val{SXYV}, ::Val{K2V}, ::Val{FY}) where {K1hV,SXYV,K2V,FY}
    ns = length(FY); R1 = FY[1]; exs = Expr[]
    if ns == 1
        push!(exs, :(_pers_y_g2s!(buf, y_off, spec, s_base, tw_y, Val($K1hV), Val($SXYV), Val($K2V), Val($R1))))
    else
        ping = isodd(ns); dst1 = ping ? :y_off : :scr_off
        push!(exs, :(_pers_y_g2s!(buf, $dst1, spec, s_base, tw_y, Val($K1hV), Val($SXYV), Val($K2V), Val($R1))))
        m = R1
        for k in 2:ns
            R = FY[k]; q = K2V ÷ (R * m)
            dst, src = ping ? (:scr_off, :y_off) : (:y_off, :scr_off)
            push!(exs, :(_xy15_stage!(buf, $dst, $src, Int32($K1hV), tw_y, Val($K1hV), Val($SXYV), Val($SXYV), Val($K2V), Val($m), Val($q), Val($R), Val(1), Val(true))))
            m *= R; ping = !ping
        end
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pers_x_g2s_first!(buf, dst_off::Int32, grid, g_off_c::Int32, g_off::Int32, nlines::Int32,
                                       tw, ::Val{SY}, ::Val{K1fV}, ::Val{FX}) where {SY,K1fV,FX}
    return Expr(:block, Expr(:meta, :inline),
                :(_pers_x_g2s!(buf, dst_off, grid, g_off_c, g_off, nlines, tw, Val($SY), Val($K1fV), Val($(FX[1])))))
end

@generated function _pers_odd_x_g2s_first!(buf, dst_off::Int32, grid, g_off::Int32,
                                           ::Val{K1V}, ::Val{K2V}, ::Val{H2V}, ::Val{SYBV}, ::Val{FX}) where {K1V,K2V,H2V,SYBV,FX}
    return Expr(:block, Expr(:meta, :inline),
                :(_pers_odd_x_g2s!(buf, dst_off, grid, g_off, Val($K1V), Val($K2V), Val($H2V), Val($SYBV), Val($(FX[1])))))
end

@inline function _pers_xy_even_slice!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}}, xy_id::Int32,
                                      tw_x, tw_x_rc, tw_y,
                                      ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{SYV}, ::Val{SXYV}, ::Val{BUFV},
                                      ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{FWD}) where {T,GT,K1V,K1hV,K1fV,K2V,SYV,SXYV,BUFV,FX,FY,K3V,FWD}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    off1 = Int32(BUFV); g_base, g_base_c, s_base = _xy_slice_bases_id(xy_id, Int32(K1V), Int32(K1hV), Int32(K1fV), Int32(K2V), Int32(K3V))
    if FWD
        fx_fwd = _reverse_val(Val(FX))
        _pers_x_g2s_first!(buf, Int32(0), grid, g_base_c, g_base, Int32(K2V), tw_x, Val(SYV), Val(K1fV), fx_fwd)
        res_x = _xy15_x_fwd_rest!(buf, Int32(0), off1, Int32(K2V), tw_x, Val(K2V), Val(SYV), Val(K1fV), fx_fwd, Val(-1))
        x_src = (res_x === Val(true)) ? Int32(0) : off1; y_dst = (res_x === Val(true)) ? off1 : Int32(0)
        _xy2bcf_r2c_y_fwd!(spec, buf, y_dst, x_src, s_base, tw_x_rc, tw_y, Val(K1fV), Val(K1hV), Val(SYV), Val(SXYV), Val(K2V), Val(FY))
    else
        _pers_y_bwd!(buf, spec, Int32(0), off1, s_base, tw_y, Val(K1hV), Val(SXYV), Val(K2V), Val(FY))
        _xy2bcf_c2r_x_bwd!(grid, g_base_c, g_base, buf, off1, Int32(0), Int32(0), Int32(K2V), tw_x, tw_x_rc, Val(K2V), Val(SXYV), Val(SYV), Val(K1fV), Val(FX))
    end
    return nothing
end

@inline function _pers_xy_odd_slice!(grid::CuDeviceVector{T}, spec::CuDeviceVector{Complex{T}}, xy_id::Int32,
                                     tw_x, tw_y,
                                     ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{H2V}, ::Val{SYBV}, ::Val{SXYV}, ::Val{BUFV},
                                     ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{FWD}) where {T,K1V,K1hV,K2V,H2V,SYBV,SXYV,BUFV,FX,FY,K3V,FWD}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    off1 = Int32(BUFV); g_base, _, s_base = _xy_slice_bases_id(xy_id, Int32(K1V), Int32(K1hV), Int32(K1V), Int32(K2V), Int32(K3V))
    if FWD
        fx_fwd = _reverse_val(Val(FX))
        _pers_odd_x_g2s_first!(buf, Int32(0), grid, g_base, Val(K1V), Val(K2V), Val(H2V), Val(SYBV), fx_fwd)
        res_x = _xy15_x_fwd_rest!(buf, Int32(0), off1, Int32(H2V), tw_x, Val(H2V), Val(SYBV), Val(K1V), fx_fwd, Val(-1))
        x_src = (res_x === Val(true)) ? Int32(0) : off1; y_dst = (res_x === Val(true)) ? off1 : Int32(0)
        _xy2bcf_odd_r2c_y_fwd!(spec, buf, y_dst, x_src, s_base, tw_y, Val(K1V), Val(K1hV), Val(SYBV), Val(SXYV), Val(K2V), Val(FY))
    else
        _pers_y_bwd!(buf, spec, Int32(0), off1, s_base, tw_y, Val(K1hV), Val(SXYV), Val(K2V), Val(FY))
        _xy2bcf_odd_c2r_x_bwd!(grid, g_base, buf, off1, Int32(0), Int32(0), tw_x, Val(K1V), Val(K1hV), Val(K2V), Val(H2V), Val(SXYV), Val(SYBV), Val(FX))
    end
    return nothing
end

# Coherent XY15 (1.5-buffer) persistent slice for `XYMODE == 2` (unlocks 64³ & 3 blk/SM persistent!).
@inline function _pers_xy15_slice!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}}, xy_id::Int32,
                                   tw_x, tw_x_rc, tw_y,
                                   ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{H2V}, ::Val{HXV},
                                   ::Val{SYBV}, ::Val{SXYV}, ::Val{SXCV}, ::Val{OFFY1V}, ::Val{OFFSCRV}, ::Val{TOTV},
                                   ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{FWD}) where {T,GT,K1V,K1hV,K1fV,K2V,H2V,HXV,SYBV,SXYV,SXCV,OFFY1V,OFFSCRV,TOTV,FX,FY,K3V,FWD}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, TOTV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    H2 = Int32(H2V); HX = Int32(HXV); off_y1 = Int32(OFFY1V); off_scr = Int32(OFFSCRV)
    g_base, g_base_c, s_base = _xy_slice_bases_id(xy_id, K1, K1h, K1_fft, K2, K3)
    if FWD
        fx_fwd = _reverse_val(Val(FX))
        even_fx = _is_even_len(Val(FX))
        dst1 = (even_fx === Val(true)) ? off_y1 : off_scr
        oth1 = (even_fx === Val(true)) ? off_scr : off_y1
        _pers_x_g2s_first!(buf, dst1, grid, g_base_c, g_base, H2, tw_x, Val(SYBV), Val(K1fV), fx_fwd)
        _xy15_x_fwd_rest!(buf, dst1, oth1, H2, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))
        _xy15_r2c_unpack!(buf, Int32(0), off_scr, H2, tw_x_rc, Val(K1fV), Val(SYBV), Val(SXYV))
        nb1 = K2 - H2
        g_off1_c = g_base_c + H2 * K1_fft; g_off1 = g_base + H2 * K1
        if even_fx === Val(true)
            _pers_x_g2s_first!(buf, off_y1, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd)
        else
            sync_threads()
            _pers_x_g2s_first!(buf, off_scr, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd)
        end
        _xy15_x_fwd_rest!(buf, dst1, oth1, nb1, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))
        _xy15_r2c_unpack!(buf, off_y1, off_scr, nb1, tw_x_rc, Val(K1fV), Val(SYBV), Val(SXYV))
        sync_threads()
        _xy15_y_fwd_2chunks!(spec, buf, off_scr, s_base, tw_y, Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY))
    else
        sync_y0 = _is_even_len(Val(FY))
        _pers_xy15_y_bwd_chunk!(buf, spec, Int32(0), off_scr, s_base, Int32(0), HX, tw_y,
                                Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), sync_y0)
        _pers_xy15_y_bwd_chunk!(buf, spec, HX, off_scr, s_base, HX, K1h - HX, tw_y,
                                Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), Val(true))
        nb1 = K2 - H2
        res1 = _xy2bcf_c2r_x_bwd!(grid, g_base_c + H2 * K1_fft, g_base + H2 * K1, buf, off_scr, off_y1, off_y1,
                                  nb1, tw_x, tw_x_rc, Val(H2V), Val(SXYV), Val(SYBV), Val(K1fV), Val(FX))
        d0 = (res1 === Val(true)) ? off_y1 : off_scr
        o0 = (res1 === Val(true)) ? off_scr : off_y1
        _xy2bcf_c2r_x_bwd!(grid, g_base_c, g_base, buf, d0, o0, Int32(0),
                           H2, tw_x, tw_x_rc, Val(H2V), Val(SXYV), Val(SYBV), Val(K1fV), Val(FX))
    end
    return nothing
end

function _small_mesh_persistent_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                        Gs, Vcs, acc,
                                        tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                        tw_y::CuDeviceVector{Complex{T}}, tw_z::CuDeviceVector{Complex{T}},
                                        barrier::CuDeviceVector{UInt32},
                                        ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                        ::Val{XYMODE}, ::Val{ENERGY}, ::Val{VIRIAL},
                                        ::Val{NF}, ::Val{TRICLINIC}) where {T,GT,EVENX,FX,FY,FZ,TX,XYMODE,ENERGY,VIRIAL,NF,TRICLINIC}
    vK1, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _small_mesh_persistent_body!(grid, spec, Gs, Vcs, acc, tw_x, tw_x_rc, tw_y, tw_z, barrier,
                                 vK1, vK1h, vK2, vK3, vNTX,
                                 Val(FX), Val(FY), Val(FZ), Val(TX), Val(XYMODE),
                                 Val(ENERGY), Val(VIRIAL), Val(NF), Val(TRICLINIC))
    return nothing
end

@inline function _small_mesh_persistent_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                              Gs, Vcs, acc, tw_x, tw_x_rc, tw_y, tw_z,
                                              barrier::CuDeviceVector{UInt32},
                                              ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                              ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX}, ::Val{XYMODE},
                                              ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{NF},
                                              ::Val{TRICLINIC}) where {T,GT,K1V,K1hV,K2V,K3V,NTXV,FX,FY,FZ,TX,XYMODE,ENERGY,VIRIAL,NF,TRICLINIC}
    tw_x = CUDA.Const(tw_x); tw_x_rc = CUDA.Const(tw_x_rc); tw_y = CUDA.Const(tw_y)
    if ENERGY && blockIdx().x == Int32(1)
        idx = threadIdx().x
        nacc = unsafe_trunc(Int32, length(acc))
        @inbounds while idx <= nacc
            acc[idx] = 0.0; idx += blockDim().x
        end
    end
    bxy_tot = Int32(K3V * NF); nblk = Int32(gridDim().x)

    # Phase 1: Grid-stride Coherent Forward 2D XY -> L2-resident `spec`
    xy_id = blockIdx().x - Int32(1)
    while xy_id < bxy_tot
        if XYMODE == 4
            oK1, oK1h, oK2, oH2, oSYB, oSXY, oBUF = _xy2bcf_odd_layout(Val(FX), Val(FY))
            _pers_xy_odd_slice!(grid, spec, xy_id, tw_x, tw_y, oK1, oK1h, oK2, oH2, oSYB, oSXY, oBUF, Val(FX), Val(FY), Val(K3V), Val(true))
        elseif XYMODE == 2
            xK1, xK1h, xK1f, xK2, xH2, xHX, xSYB, xSXY, xSXC, xOY1, xOSCR, xTOT = _xy15_layout(Val(FX), Val(FY))
            _pers_xy15_slice!(grid, spec, xy_id, tw_x, tw_x_rc, tw_y,
                              xK1, xK1h, xK1f, xK2, xH2, xHX, xSYB, xSXY, xSXC, xOY1, xOSCR, xTOT,
                              Val(FX), Val(FY), Val(K3V), Val(true))
        else
            eK1, eK1h, eK1f, eK2, eSY, eSXY, eBUF = _xy2bcf_layout(Val(FX), Val(FY))
            _pers_xy_even_slice!(grid, spec, xy_id, tw_x, tw_x_rc, tw_y, eK1, eK1h, eK1f, eK2, eSY, eSXY, eBUF, Val(FX), Val(FY), Val(K3V), Val(true))
        end
        xy_id += nblk
        xy_id < bxy_tot && sync_threads()
    end
    _grid_barrier_sync!(barrier, UInt32(gridDim().x))

    # Phase 2: Grid-stride Nyquist-packed Z forward + Solve + Z backward on L2-resident `spec`
    Gs_c = _const_ch(Gs); Vcs_c = _const_ch(Vcs); tw_zc = CUDA.Const(tw_z)
    total_z = Int32(_z_tiles_per_ch(K1hV, K2V, TX) * NF)
    e_a = 0.0; v1_a = 0.0; v2_a = 0.0; v3_a = 0.0; v4_a = 0.0; v5_a = 0.0; v6_a = 0.0
    z_tile = blockIdx().x - Int32(1)
    while z_tile < total_z
        ch, vals = _pencil_z_tile_eval!(spec, z_tile, Gs_c, Vcs_c, tw_zc,
                                        Val(K1V), Val(K1hV), Val(K2V), Val(K3V), Val(NTXV),
                                        Val(FZ), Val(TX), Val(ENERGY), Val(VIRIAL), Val(NF), Val(TRICLINIC))
        if ENERGY
            if acc isa AbstractMatrix
                VIRIAL ? _block_accumulate_ch7!(acc, ch, vals) : _block_accumulate_ch1!(acc, ch, vals[1])
            else
                e_a += vals[1]; v1_a += vals[2]; v2_a += vals[3]; v3_a += vals[4]
                v4_a += vals[5]; v5_a += vals[6]; v6_a += vals[7]
            end
        end
        z_tile += nblk
        z_tile < total_z && sync_threads()
    end
    if ENERGY && !(acc isa AbstractMatrix)
        VIRIAL ? _block_accumulate7!(acc, (e_a, v1_a, v2_a, v3_a, v4_a, v5_a, v6_a)) : _block_accumulate1!(acc, e_a)
    end
    _grid_barrier_sync!(barrier, UInt32(gridDim().x))

    # Phase 3: Grid-stride Coherent Backward 2D XY from L2-resident `spec` -> `grid`
    xy_id = blockIdx().x - Int32(1)
    while xy_id < bxy_tot
        if XYMODE == 4
            oK1, oK1h, oK2, oH2, oSYB, oSXY, oBUF = _xy2bcf_odd_layout(Val(FX), Val(FY))
            _pers_xy_odd_slice!(grid, spec, xy_id, tw_x, tw_y, oK1, oK1h, oK2, oH2, oSYB, oSXY, oBUF, Val(FX), Val(FY), Val(K3V), Val(false))
        elseif XYMODE == 2
            xK1, xK1h, xK1f, xK2, xH2, xHX, xSYB, xSXY, xSXC, xOY1, xOSCR, xTOT = _xy15_layout(Val(FX), Val(FY))
            _pers_xy15_slice!(grid, spec, xy_id, tw_x, tw_x_rc, tw_y,
                              xK1, xK1h, xK1f, xK2, xH2, xHX, xSYB, xSXY, xSXC, xOY1, xOSCR, xTOT,
                              Val(FX), Val(FY), Val(K3V), Val(false))
        else
            eK1, eK1h, eK1f, eK2, eSY, eSXY, eBUF = _xy2bcf_layout(Val(FX), Val(FY))
            _pers_xy_even_slice!(grid, spec, xy_id, tw_x, tw_x_rc, tw_y, eK1, eK1h, eK1f, eK2, eSY, eSXY, eBUF, Val(FX), Val(FY), Val(K3V), Val(false))
        end
        xy_id += nblk
        xy_id < bxy_tot && sync_threads()
    end
    return nothing
end
