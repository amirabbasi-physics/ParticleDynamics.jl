# ==============================================================================
#   Top-Level Concurrency-Aware Compact FFT Dispatch (Single, Dual, Val(NF) & SmallMesh)
# ==============================================================================

const _SMALL_FFT_OCC_CACHE = Dict{Tuple{UInt,Int,Int},Int}()

function _cached_active_blocks(k, threads::Int, smem::Int)
    key = (UInt(k.fun.handle), threads, smem)
    return get!(_SMALL_FFT_OCC_CACHE, key) do
        Int(CUDA.active_blocks(k.fun, threads; shmem=smem))
    end
end

# Pure CPU-testable concurrency-safe CompactFFT tier selector:
#   - `concurrent == true` (concurrent saturating Pairs): NEVER launches a grid-barrier
#     persistent kernel! Uses 1-CTA All-in-SMEM only on <= _SMALL_FFT_1CTA_AUTO_ELEMS (<= 12³)
#     and 3-launch CompactFFT on larger meshes (16³..64³, 0 spin-wait, ~3.5x faster than 1-CTA on 27³).
#   - `concurrent == false` (uncontended / TriMesh / PIMD / :replace_pairs): uses
#     1-CTA on <= 12³, generalized Persistent up to 64³ & NF <= 32, else 3-launch.
@inline function _select_compact_fft_tier(K1::Integer, K2::Integer, K3::Integer, NF::Integer,
                                          has_1cta::Bool, can_pers::Bool, concurrent::Bool)
    elems = Int(K1) * Int(K2) * Int(K3) * Int(NF)
    if concurrent
        (has_1cta && elems <= _SMALL_FFT_1CTA_AUTO_ELEMS) && return :one_cta
        return :three_launch
    end
    (has_1cta && elems <= _SMALL_FFT_1CTA_AUTO_ELEMS) && return :one_cta
    can_pers && return :persistent
    return :three_launch
end

function _try_launch_small_mesh_1cta!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                      grid_flat, Gs, Vcs, acc,
                                      compute_energy::Bool, do_virial::Bool,
                                      ::Val{NF}, ::Val{TRICLINIC};
                                      auto_only::Bool=false,
                                      concurrent::Bool=false) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,NF,TRICLINIC}
    isdefined(@__MODULE__, :_small_mesh_1cta_kernel!) || return false
    acc isa AbstractVector || return false
    if auto_only
        Int(p.K1) * Int(p.K2) * Int(p.K3) * NF > _SMALL_FFT_1CTA_AUTO_ELEMS && return false
    end
    lay = _small_fft_1cta_layout(T, Int(p.K1), Int(p.K2), Int(p.K3), EVENX, FX, FY, FZ,
                                 NF, p.max_smem_bytes; max_thr_blk=_device_max_threads_per_block())
    lay === nothing && return false
    gv = _grid_view(grid_flat, Val(EVENX))
    bz32 = Int32(lay.bz); sp32 = Int32(lay.sp_x); xel32 = Int32(lay.xscr_elems)
    k = @cuda launch=false _small_mesh_1cta_kernel!(
        gv, Gs, Vcs, acc, p.tw_x, p.tw_x_rc, p.tw_y, p.tw_z, bz32, sp32, xel32,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(compute_energy), Val(do_virial), Val(NF), Val(TRICLINIC))
    _configure_compact_smem!(k, lay.smem_bytes)
    th = min(lay.threads, Int(CUDA.maxthreads(k))) & ~31
    while th >= 64 && _cached_active_blocks(k, th, lay.smem_bytes) < 1
        th = (th >> 1) & ~31
    end
    th >= 64 || return false
    k(gv, Gs, Vcs, acc, p.tw_x, p.tw_x_rc, p.tw_y, p.tw_z, bz32, sp32, xel32,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(compute_energy), Val(do_virial), Val(NF), Val(TRICLINIC);
      threads=th, blocks=1, shmem=lay.smem_bytes)
    return true
end

function _try_launch_small_mesh_persistent!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                            grid_flat, spec_flat, Gs, Vcs, acc,
                                            compute_energy::Bool, do_virial::Bool,
                                            ::Val{NF}, ::Val{TRICLINIC};
                                            auto_only::Bool=false,
                                            concurrent::Bool=false) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,NF,TRICLINIC}
    concurrent && return false
    isdefined(@__MODULE__, :_small_mesh_persistent_kernel!) || return false
    (XYMODE == 2 || XYMODE == 3 || XYMODE == 4) || return false
    max_dim = max(Int(p.K1), Int(p.K2), Int(p.K3))
    max_dim <= (auto_only ? _SMALL_FFT_PERS_AUTO_MAX_DIM : _SMALL_FFT_PERS_MAX_DIM) || return false
    NF <= _SMALL_FFT_PERS_MAX_NF || return false
    bxy = Int(p.K3) * NF
    total_z = _z_tiles_per_ch(Int(p.K1) ÷ 2 + 1, Int(p.K2), TX) * NF
    nsm = _device_caps()[1]
    smem = max(p.smem_xy, p.smem_z)
    gv = _grid_view(grid_flat, Val(EVENX))
    k = do_virial ?
        (@cuda launch=false maxregs=64 _small_mesh_persistent_kernel!(
            gv, spec_flat, Gs, Vcs, acc, p.tw_x, p.tw_x_rc, p.tw_y, p.tw_z, p.barrier,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(XYMODE),
            Val(compute_energy), Val(do_virial), Val(NF), Val(TRICLINIC))) :
        (@cuda launch=false _small_mesh_persistent_kernel!(
            gv, spec_flat, Gs, Vcs, acc, p.tw_x, p.tw_x_rc, p.tw_y, p.tw_z, p.barrier,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(XYMODE),
            Val(compute_energy), Val(do_virial), Val(NF), Val(TRICLINIC)))
    _configure_compact_smem!(k, smem)
    th = max(128, min(p.threads_xy, 256))
    bps = _cached_active_blocks(k, th, smem)
    if bps <= 0
        th = 128
        bps = _cached_active_blocks(k, th, smem)
        bps > 0 || return false
    end
    max_res = nsm * bps
    nblocks = (max_dim <= _SMALL_FFT_PERS_ALWAYS_DIM && NF == 1 && bxy <= max_res) ?
              bxy : min(max(bxy, total_z), max_res)
    nblocks >= 1 || return false
    k(gv, spec_flat, Gs, Vcs, acc, p.tw_x, p.tw_x_rc, p.tw_y, p.tw_z, p.barrier,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(XYMODE),
      Val(compute_energy), Val(do_virial), Val(NF), Val(TRICLINIC);
      threads=th, blocks=nblocks, shmem=smem)
    return true
end

@inline function _launch_compact_xy!(f::F, maxregs_xy::Int, smem::Int, threads::Int, blocks::Int, args...) where {F}
    k = maxregs_xy > 0 ?
        (@cuda launch=false maxregs=64 f(args...)) :
        (@cuda launch=false f(args...))
    _configure_compact_smem!(k, smem)
    k(args...; threads=threads, blocks=blocks, shmem=smem)
    return nothing
end

@inline function _launch_compact_z_batch!(spec_flat, Gs, Vcs, acc, tw_z,
                                          ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                          compute_energy::Bool, do_virial::Bool,
                                          ::Val{NF}, ::Val{TRICLINIC},
                                          tz::Int, bz::Int, smem_z::Int) where {EVENX,FX,FY,FZ,TX,NF,TRICLINIC}
    vNF = _nf_val(Val(NF))
    k = do_virial ?
        (@cuda launch=false maxregs=64 _pencil_z_solve_batch_kernel!(
            spec_flat, Gs, Vcs, acc, tw_z,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
            Val(compute_energy), Val(do_virial), vNF, Val(TRICLINIC))) :
        (@cuda launch=false _pencil_z_solve_batch_kernel!(
            spec_flat, Gs, Vcs, acc, tw_z,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
            Val(compute_energy), Val(do_virial), vNF, Val(TRICLINIC)))
    _configure_compact_smem!(k, smem_z)
    k(spec_flat, Gs, Vcs, acc, tw_z,
      Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
      Val(compute_energy), Val(do_virial), vNF, Val(TRICLINIC);
      threads=tz, blocks=bz, shmem=smem_z)
    return nothing
end

@inline function _launch_compact_z!(spec_flat, Gq, Vcq, Gd, Vcd, acc, tw_z,
                                    ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                    compute_energy::Bool, do_virial::Bool, ::Val{DUAL},
                                    tz::Int, bz::Int, smem_z::Int) where {EVENX,FX,FY,FZ,TX,DUAL}
    Gs = DUAL ? (Gq, Gd) : Gq
    Vcs = DUAL ? (Vcq, Vcd) : Vcq
    return _launch_compact_z_batch!(spec_flat, Gs, Vcs, acc, tw_z,
                                    Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
                                    compute_energy, do_virial, _nf_val(Val(DUAL)), Val(false),
                                    tz, bz, smem_z)
end

function _launch_pencil_fwd!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                             grid_flat, spec_flat, ::Val{NF}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,NF}
    B = _nf_count(Val(NF))
    vNF = _nf_val(Val(NF))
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
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), vNF)
    _configure_compact_smem!(k2, p.smem_y)
    k2(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), vNF;
       threads=p.threads_y, blocks=by, shmem=p.smem_y)
    return nothing
end

function _launch_pencil_bwd_xy!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                grid_flat, spec_flat, ::Val{NF}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,NF}
    B = _nf_count(Val(NF))
    vNF = _nf_val(Val(NF))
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
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), vNF)
    _configure_compact_smem!(k4, p.smem_y)
    k4(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), vNF;
       threads=p.threads_y, blocks=by, shmem=p.smem_y)

    k5 = @cuda launch=false _pencil_x_c2r_kernel!(
        gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    _configure_compact_smem!(k5, p.smem_x)
    k5(gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX);
       threads=p.threads_x, blocks=bx, shmem=p.smem_x)
    return nothing
end

function _launch_pencil_solve_bwd_batch!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                         grid_flat, spec_flat, Gs, Vcs, acc,
                                         compute_energy::Bool, virial::Bool,
                                         ::Val{NF}, ::Val{TRICLINIC}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,NF,TRICLINIC}
    B = _nf_count(Val(NF))
    vNF = _nf_val(Val(NF))
    K1h = Int(p.K1) ÷ 2 + 1
    bz = _z_tiles_per_ch(K1h, Int(p.K2), TX) * B
    do_virial = compute_energy && virial
    tz = do_virial ? p.threads_z_vir : p.threads_z
    compute_energy && fill!(acc, 0.0)

    _launch_compact_z_batch!(spec_flat, Gs, Vcs, acc, p.tw_z,
                             Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
                             compute_energy, do_virial, vNF, Val(TRICLINIC), tz, bz, p.smem_z)

    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, vNF)
    return nothing
end

function _launch_pencil_solve_bwd!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                   Gq, Vcq, Gd, Vcd, acc,
                                   compute_energy::Bool, virial::Bool, ::Val{DUAL};
                                   triclinic::Bool=false) where {DUAL}
    Gs = DUAL ? (Gq, Gd) : Gq
    Vcs = DUAL ? (Vcq, Vcd) : Vcq
    return _launch_pencil_solve_bwd_batch!(p, grid_flat, spec_flat, Gs, Vcs, acc,
                                           compute_energy, virial, _nf_val(Val(DUAL)), Val(triclinic))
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

    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, _nf_val(Val(DUAL)))
    return nothing
end

function _launch_pencil_solve_batch!(p::CompactPencilFFTPlan, grid_flat, spec_flat, Gs, Vcs, acc,
                                     compute_energy::Bool, virial::Bool,
                                     ::Val{NF}, ::Val{TRICLINIC};
                                     concurrent::Bool=false) where {NF,TRICLINIC}
    vNF = _nf_val(Val(NF))
    do_virial = compute_energy && virial
    if _try_launch_small_mesh_1cta!(p, grid_flat, Gs, Vcs, acc, compute_energy, do_virial, vNF, Val(TRICLINIC); auto_only=true, concurrent)
        return nothing
    end
    if !concurrent && _try_launch_small_mesh_persistent!(p, grid_flat, spec_flat, Gs, Vcs, acc, compute_energy, do_virial, vNF, Val(TRICLINIC); auto_only=true, concurrent=false)
        return nothing
    end
    _launch_pencil_fwd!(p, grid_flat, spec_flat, vNF)
    _launch_pencil_solve_bwd_batch!(p, grid_flat, spec_flat, Gs, Vcs, acc,
                                    compute_energy, virial, vNF, Val(TRICLINIC))
    return nothing
end

function _launch_pencil_solve!(p::CompactPencilFFTPlan, grid_flat, spec_flat, Gq, Vcq, Gd, Vcd, acc,
                               compute_energy::Bool, virial::Bool, ::Val{DUAL};
                               triclinic::Bool=false, concurrent::Bool=false) where {DUAL}
    Gs = DUAL ? (Gq, Gd) : Gq
    Vcs = DUAL ? (Vcq, Vcd) : Vcq
    return _launch_pencil_solve_batch!(p, grid_flat, spec_flat, Gs, Vcs, acc,
                                       compute_energy, virial, _nf_val(Val(DUAL)), Val(triclinic); concurrent)
end

# ---------------- General Val(NF) Batch Entrypoints (NF = 1, 2, 3, ..., P) ----------------

_compact_fft_fwd_batch!(p::CompactPencilFFTPlan, grid_flat, spec_flat, ::Val{NF}) where {NF} =
    _launch_pencil_fwd!(p, grid_flat, spec_flat, _nf_val(Val(NF)))

function _compact_fft_solve_bwd_batch!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                       Gs, Vcs, acc, compute_energy::Bool, ::Val{NF};
                                       virial::Bool=compute_energy,
                                       triclinic::Bool=false) where {NF}
    return _launch_pencil_solve_bwd_batch!(p, grid_flat, spec_flat, Gs, Vcs, acc,
                                           compute_energy, virial, _nf_val(Val(NF)), Val(triclinic))
end

function _compact_fft_solve_batch!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                   Gs, Vcs, acc, compute_energy::Bool, ::Val{NF};
                                   virial::Bool=compute_energy,
                                   triclinic::Bool=false,
                                   concurrent::Bool=false) where {NF}
    return _launch_pencil_solve_batch!(p, grid_flat, spec_flat, Gs, Vcs, acc,
                                       compute_energy, virial, _nf_val(Val(NF)), Val(triclinic); concurrent)
end

# ---------------- Backward-Compatible Single & Dual Entrypoints ----------------

_compact_fft_fwd_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat) =
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(1))

function _compact_fft_solve_bwd_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                        G, Vc, acc, compute_energy::Bool;
                                        virial::Bool=compute_energy,
                                        triclinic::Bool=false)
    return _launch_pencil_solve_bwd_batch!(p, grid_flat, spec_flat, G, Vc, acc,
                                           compute_energy, virial, Val(1), Val(triclinic))
end

_compact_fft_fwd_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat) =
    _launch_pencil_fwd!(p, grid2_flat, spec2_flat, Val(2))

function _compact_fft_solve_bwd_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                      Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                      virial::Bool=compute_energy,
                                      triclinic::Bool=false)
    return _launch_pencil_solve_bwd_batch!(p, grid2_flat, spec2_flat, (Gq, Gd), (Vcq, Vcd), acc,
                                           compute_energy, virial, Val(2), Val(triclinic))
end

function _compact_fft_solve_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                    G, Vc, acc, compute_energy::Bool;
                                    virial::Bool=compute_energy,
                                    triclinic::Bool=false,
                                    concurrent::Bool=false)
    return _launch_pencil_solve_batch!(p, grid_flat, spec_flat, G, Vc, acc,
                                       compute_energy, virial, Val(1), Val(triclinic); concurrent)
end

function _compact_fft_solve_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                  Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                  virial::Bool=compute_energy,
                                  triclinic::Bool=false,
                                  concurrent::Bool=false)
    return _launch_pencil_solve_batch!(p, grid2_flat, spec2_flat, (Gq, Gd), (Vcq, Vcd), acc,
                                       compute_energy, virial, Val(2), Val(triclinic); concurrent)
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
    _launch_pencil_fwd!(p, grid_flat, spec_flat, Val(1))
    _launch_pencil_z_fwd_energy!(p, spec_flat, G, Vc, G, Vc, acc,
                                 compute_energy, virial, Val(false))
    return nothing
end

function _compact_fft_fwd_solve_energy_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                             Gq, Vcq, Gd, Vcd, acc,
                                             compute_energy::Bool; virial::Bool=false)
    _launch_pencil_fwd!(p, grid2_flat, spec2_flat, Val(2))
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
