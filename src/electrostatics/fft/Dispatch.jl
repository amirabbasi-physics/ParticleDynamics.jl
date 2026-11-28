# ==============================================================================
#   Top-Level Compact FFT Dispatch (Single & Dual Mesh)
# ==============================================================================

@inline function _launch_compact_xy!(f::F, maxregs_xy::Int, smem::Int, threads::Int, blocks::Int, args...) where {F}
    k = maxregs_xy > 0 ?
        (@cuda launch=false maxregs=64 f(args...)) :
        (@cuda launch=false f(args...))
    _configure_compact_smem!(k, smem)
    k(args...; threads=threads, blocks=blocks, shmem=smem)
    return nothing
end

@inline function _launch_compact_z!(spec_flat, Gq, Vcq, Gd, Vcd, acc, tw_z,
                                    ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                    compute_energy::Bool, do_virial::Bool, ::Val{DUAL},
                                    tz::Int, bz::Int, smem_z::Int) where {EVENX,FX,FY,FZ,TX,DUAL}
    k = @cuda launch=false _pencil_z_solve_bwd_kernel!(
        spec_flat, Gq, Vcq, Gd, Vcd, acc, tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL))
    _configure_compact_smem!(k, smem_z)
    k(spec_flat, Gq, Vcq, Gd, Vcd, acc, tw_z,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL);
      threads=tz, blocks=bz, shmem=smem_z)
    return nothing
end

function _launch_pencil_fwd!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                             grid_flat, spec_flat, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,DUAL}
    B = DUAL ? 2 : 1
    gv = _grid_view(grid_flat, Val(EVENX))
    if XYMODE != 0
        vK3 = _val_k3(Val(FZ))
        bxy = Int(p.K3) * B
        if XYMODE == 4
            _launch_compact_xy!(_compact_fft_xy2bcf_odd_fwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                spec_flat, gv, p.tw_x, p.tw_y, Val(FX), Val(FY), vK3)
        elseif XYMODE == 3
            _launch_compact_xy!(_compact_fft_xy2bcf_fwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        else
            _launch_compact_xy!(_compact_fft_xy15_fwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        end
        return nothing
    end
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    n_pencils = Int32(Int(p.K2) * Int(p.K3) * B)
    bx = cld(Int(n_pencils), TX)
    by = ntx * Int(p.K3) * B

    k1 = @cuda launch=false _pencil_x_r2c_kernel!(
        spec_flat, gv, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    _configure_compact_smem!(k1, p.smem_x)
    k1(spec_flat, gv, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX);
       threads=p.threads_x, blocks=bx, shmem=p.smem_x)

    k2 = @cuda launch=false _pencil_y_c2c_fwd_kernel!(
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL))
    _configure_compact_smem!(k2, p.smem_y)
    k2(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL);
       threads=p.threads_y, blocks=by, shmem=p.smem_y)
    return nothing
end

function _launch_pencil_bwd_xy!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                grid_flat, spec_flat, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,DUAL}
    B = DUAL ? 2 : 1
    gv = _grid_view(grid_flat, Val(EVENX))
    if XYMODE != 0
        vK3 = _val_k3(Val(FZ))
        bxy = Int(p.K3) * B
        if XYMODE == 4
            _launch_compact_xy!(_compact_fft_xy2bcf_odd_bwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                gv, spec_flat, p.tw_x, p.tw_y, Val(FX), Val(FY), vK3)
        elseif XYMODE == 3
            _launch_compact_xy!(_compact_fft_xy2bcf_bwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        else
            _launch_compact_xy!(_compact_fft_xy15_bwd_kernel!, p.maxregs_xy, p.smem_xy, p.threads_xy, bxy,
                                gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        end
        return nothing
    end
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    n_pencils = Int32(Int(p.K2) * Int(p.K3) * B)
    bx = cld(Int(n_pencils), TX)
    by = ntx * Int(p.K3) * B

    k4 = @cuda launch=false _pencil_y_c2c_bwd_kernel!(
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL))
    _configure_compact_smem!(k4, p.smem_y)
    k4(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL);
       threads=p.threads_y, blocks=by, shmem=p.smem_y)

    k5 = @cuda launch=false _pencil_x_c2r_kernel!(
        gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    _configure_compact_smem!(k5, p.smem_x)
    k5(gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX);
       threads=p.threads_x, blocks=bx, shmem=p.smem_x)
    return nothing
end

function _launch_pencil_solve_bwd!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                   grid_flat, spec_flat, Gq, Vcq, Gd, Vcd, acc,
                                   compute_energy::Bool, virial::Bool, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,DUAL}
    B = DUAL ? 2 : 1
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    bz = ntx * Int(p.K2) * B
    do_virial = compute_energy && virial
    tz = do_virial ? p.threads_z_vir : p.threads_z
    compute_energy && fill!(acc, 0.0)

    _launch_compact_z!(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
                       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
                       compute_energy, do_virial, Val(DUAL), tz, bz, p.smem_z)

    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, Val(DUAL))
    return nothing
end

function _launch_pencil_z_fwd_energy!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                      spec_flat, Gq, Vcq, Gd, Vcd, acc,
                                      compute_energy::Bool, virial::Bool, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,DUAL}
    B = DUAL ? 2 : 1
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    bz = ntx * Int(p.K2) * B
    do_virial = compute_energy && virial
    tz = do_virial ? p.threads_z_vir : p.threads_z
    compute_energy && fill!(acc, 0.0)

    k = @cuda launch=false _pencil_z_fwd_energy_kernel!(
        spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
        Val(compute_energy), Val(do_virial), Val(DUAL), Val(false))
    _configure_compact_smem!(k, p.smem_z)
    k(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
      Val(compute_energy), Val(do_virial), Val(DUAL), Val(false);
      threads=tz, blocks=bz, shmem=p.smem_z)
    return nothing
end

function _launch_pencil_bwd_from_spec!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                       grid_flat, spec_flat, Gq, Gd, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,DUAL}
    B = DUAL ? 2 : 1
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    bz = ntx * Int(p.K2) * B

    k = @cuda launch=false _pencil_z_bwd_from_spec_kernel!(
        spec_flat, Gq, Gd, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL), Val(false))
    _configure_compact_smem!(k, p.smem_z)
    k(spec_flat, Gq, Gd, p.tw_z,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL), Val(false);
      threads=p.threads_z, blocks=bz, shmem=p.smem_z)

    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, Val(DUAL))
    return nothing
end

function _launch_pencil_solve!(p::CompactPencilFFTPlan, grid_flat, spec_flat, Gq, Vcq, Gd, Vcd, acc,
                               compute_energy::Bool, virial::Bool, ::Val{DUAL}) where {DUAL}
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(DUAL))
    _launch_pencil_solve_bwd!(p, grid_flat, spec_flat, Gq, Vcq, Gd, Vcd, acc,
                              compute_energy, virial, Val(DUAL))
    return nothing
end

_compact_fft_fwd_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat) =
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(false))

function _compact_fft_solve_bwd_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                        G, Vc, acc, compute_energy::Bool;
                                        virial::Bool=compute_energy)
    return _launch_pencil_solve_bwd!(p, grid_flat, spec_flat, G, Vc, G, Vc, acc,
                                     compute_energy, virial, Val(false))
end

_compact_fft_fwd_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat) =
    _launch_pencil_fwd!(p, grid2_flat, spec2_flat, Val(true))

function _compact_fft_solve_bwd_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                      Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                      virial::Bool=compute_energy)
    return _launch_pencil_solve_bwd!(p, grid2_flat, spec2_flat, Gq, Vcq, Gd, Vcd, acc,
                                     compute_energy, virial, Val(true))
end

function _compact_fft_solve_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                    G, Vc, acc, compute_energy::Bool;
                                    virial::Bool=compute_energy)
    return _launch_pencil_solve!(p, grid_flat, spec_flat, G, Vc, G, Vc, acc,
                                 compute_energy, virial, Val(false))
end

function _compact_fft_solve_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                  Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                  virial::Bool=compute_energy)
    return _launch_pencil_solve!(p, grid2_flat, spec2_flat, Gq, Vcq, Gd, Vcd, acc,
                                 compute_energy, virial, Val(true))
end

# Split MC Energy-Only Forward+Solve & Backward-Reuse Hooks
function _compact_fft_z_fwd_energy!(p::CompactPencilFFTPlan, spec_flat, G, Vc, acc,
                                    compute_energy::Bool; virial::Bool=false)
    return _launch_pencil_z_fwd_energy!(p, spec_flat, G, Vc, G, Vc, acc,
                                        compute_energy, virial, Val(false))
end

function _compact_fft_z_fwd_energy_dual!(p::CompactPencilFFTPlan, spec2_flat,
                                         Gq, Vcq, Gd, Vcd, acc,
                                         compute_energy::Bool; virial::Bool=false)
    return _launch_pencil_z_fwd_energy!(p, spec2_flat, Gq, Vcq, Gd, Vcd, acc,
                                        compute_energy, virial, Val(true))
end

function _compact_fft_fwd_solve_energy!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                        G, Vc, acc, compute_energy::Bool;
                                        virial::Bool=false)
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(false))
    _launch_pencil_z_fwd_energy!(p, spec_flat, G, Vc, G, Vc, acc,
                                 compute_energy, virial, Val(false))
    return nothing
end

function _compact_fft_fwd_solve_energy_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                             Gq, Vcq, Gd, Vcd, acc,
                                             compute_energy::Bool; virial::Bool=false)
    _launch_pencil_fwd!(p, grid2_flat, spec2_flat, Val(true))
    _launch_pencil_z_fwd_energy!(p, spec2_flat, Gq, Vcq, Gd, Vcd, acc,
                                 compute_energy, virial, Val(true))
    return nothing
end

function _compact_fft_bwd_from_spec!(p::CompactPencilFFTPlan, grid_flat, spec_flat, G)
    return _launch_pencil_bwd_from_spec!(p, grid_flat, spec_flat, G, G, Val(false))
end

function _compact_fft_bwd_from_spec_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat, Gq, Gd)
    return _launch_pencil_bwd_from_spec!(p, grid2_flat, spec2_flat, Gq, Gd, Val(true))
end
