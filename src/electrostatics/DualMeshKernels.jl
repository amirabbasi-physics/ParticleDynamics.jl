# ==============================================================================
#   Fused Dual-Mesh (q, √c6) Pipeline for Co-Grid Electrostatics + Dispersion
# ==============================================================================
# When Coulomb (1/r) and Dispersion (1/r⁶) share the same 3D mesh `(K₁, K₂, K₃)`
# and window stencil `S`, one particle traversal evaluates the 3P window weights
# once per particle, spreads `(qᵢ, s6ᵢ)` into a batched `(K₁, K₂, K₃, 2)` grid,
# runs a single batched 2-field cuFFT R2C/C2R pair, solves both spectra in one
# pass, and gathers `−qᵢ ∇φ_q − s6ᵢ ∇φ_d` in one pass.

mutable struct DualMeshWorkspace{T,G,S,PF,PB}
    mesh::NTuple{3,Int}
    grid2::CuArray{T,4}               # (K1, K2, K3, 2)
    grid_q_flat::G                    # contiguous 1D views of the two fields
    grid_d_flat::G
    spec2::CuArray{Complex{T},4}      # (K1÷2+1, K2, K3, 2)
    spec_q_flat::S
    spec_d_flat::S
    plan_fwd::PF
    plan_bwd::PB
    acc::CuArray{Float64,1}           # 7-element combined energy + 6 virial accumulator
    grid2_flat::CuArray{T,1}
    spec2_flat::CuArray{Complex{T},1}
    compact_fft::Union{Nothing,CompactFFTPlan}
end

function DualMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}) where {T<:AbstractFloat}
    K1, K2, K3 = mesh
    K1h = K1 ÷ 2 + 1
    nnodes = K1 * K2 * K3
    nmodes = K1h * K2 * K3
    grid2 = CUDA.zeros(T, K1, K2, K3, 2)
    spec2 = CUDA.zeros(Complex{T}, K1h, K2, K3, 2)
    gflat = reshape(grid2, :)
    sflat = reshape(spec2, :)
    gq = view(gflat, 1:nnodes)
    gd = view(gflat, (nnodes + 1):(2 * nnodes))
    sq = view(sflat, 1:nmodes)
    sd = view(sflat, (nmodes + 1):(2 * nmodes))
    plan_fwd = CUDA.CUFFT.plan_rfft(grid2, (1, 2, 3))
    plan_bwd = CUDA.CUFFT.plan_brfft(spec2, K1, (1, 2, 3))
    acc = CUDA.zeros(Float64, 7)
    compact_fft = maybe_compact_fft_plan(T, mesh)
    return DualMeshWorkspace(mesh, grid2, gq, gd, spec2, sq, sd, plan_fwd, plan_bwd, acc,
                             gflat, sflat, compact_fft)
end

const _DUAL_WS_CACHE = WeakKeyDict{Any,Any}()

function dual_mesh_compatible(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    !is_ik(sq) && sq.ws.mesh == sd.ws.mesh && typeof(sq.stencil) === typeof(sd.stencil) &&
        sq.stencil == sd.stencil
end

function get_dual_workspace(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    w = get!(_DUAL_WS_CACHE, sq) do
        DualMeshWorkspace(T, sq.ws.mesh)
    end
    if w.mesh != sq.ws.mesh
        w = DualMeshWorkspace(T, sq.ws.mesh)
        _DUAL_WS_CACHE[sq] = w
    end
    return w::DualMeshWorkspace{T}
end

@inline _zoffsets(stride::Int32, k3::Int32, K3::Int32, ::Val{P}) where {P} =
    ntuple(j -> stride * _wrap_node(k3 + Int32(j - 1), K3), Val(P))

@inline _zspread_off!(grid, base, zoff::NTuple{P,Int32}, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red grid[base + zoff[j]] += q12 * w3[j]; nothing), Val(P)); nothing)

@inline function _zgather_off(grid, base, zoff::NTuple{P,Int32}, w3::NTuple{P,T}, d3::NTuple{P,T}) where {P,T}
    c = ntuple(j -> (@inbounds grid[base + zoff[j]]), Val(P))
    return sum(ntuple(j -> w3[j] * c[j], Val(P))), sum(ntuple(j -> d3[j] * c[j], Val(P)))
end

function _spread_dual_lines_kernel!(grid_q, grid_d, rx, ry, rz, q, s6, order,
                                    box, K1::Int32, K2::Int32, K3::Int32, stencil::S) where {S}
    T = eltype(rx)
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        s6i = active ? s6[i] : zero(T)
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        u1 = _grid_coordinate(xi, Lx, K1); u2 = _grid_coordinate(yi, Ly, K2); u3 = _grid_coordinate(zi, Lz, K3)
        wl, _, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        stride = K1 * K2
        zoff = ntuple(j -> stride * _wrap_node(k3 + Int32(j - 1), K3), Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = l % Int32(P); j2 = min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1))
            if active && l < Int32(P * P)
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                wxy = wx * wy
                qi != zero(T) && _zspread_off!(grid_q, base, zoff, qi * wxy, w3)
                s6i != zero(T) && _zspread_off!(grid_d, base, zoff, s6i * wxy, w3)
            end
        end
    end
    return
end

function _spread_dual_supercluster_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                           perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                           box, K1::Int32, K2::Int32, K3::Int32,
                                           stencil::S, ::Val{CAP}) where {S,CAP}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(2)
    sub = tid0 & Int32(3)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile_q = CuStaticSharedArray(T, CAP)
    tile_d = CuStaticSharedArray(T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 8))
    sbb = CuStaticSharedArray(Int32, (6, 8))

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    active = (i != Int32(0)) & ((qi != zero(T)) | (s6i != zero(T)))

    u1 = active ? _grid_coordinate(xi, Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate(yi, Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate(zi, Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    mask = vote_ballot_sync(0xffffffff, active & (sub == Int32(0)))
    first_lane = Int32(trailing_zeros(mask))
    src = ifelse(mask != UInt32(0), first_lane + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    ref1 = Int32(-1); ref2 = Int32(0); ref3 = Int32(0)
    @inbounds for w in Int32(1):Int32(8)
        r1 = sref[1, w]
        if (ref1 < Int32(0)) & (r1 >= Int32(0))
            ref1 = r1; ref2 = sref[2, w]; ref3 = sref[3, w]
        end
    end
    ref1 < Int32(0) && return

    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    for off in (Int32(16), Int32(8), Int32(4))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = sbb[1, 1]; dmax1 = sbb[2, 1]
        dmin2 = sbb[3, 1]; dmax2 = sbb[4, 1]
        dmin3 = sbb[5, 1]; dmax3 = sbb[6, 1]
        for w in Int32(2):Int32(8)
            dmin1 = min(dmin1, sbb[1, w]); dmax1 = max(dmax1, sbb[2, w])
            dmin2 = min(dmin2, sbb[3, w]); dmax2 = max(dmax2, sbb[4, w])
            dmin3 = min(dmin3, sbb[5, w]); dmax3 = max(dmax3, sbb[6, w])
        end
    end

    nx = (dmax1 - dmin1) + Int32(P)
    ny = (dmax2 - dmin2) + Int32(P)
    nz = (dmax3 - dmin3) + Int32(P)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))

    if use_smem
        nvox = Int32(nvox64)
        idx = tid0 + Int32(1)
        while idx <= nvox
            @inbounds begin
                tile_q[idx] = zero(T)
                tile_d[idx] = zero(T)
            end
            idx += Int32(SPREAD_SMEM_THREADS)
        end
    end

    w1, w2, w3 = _spread_weights4(stencil, u1, u2, u3, sub)

    if use_smem
        sync_threads()
        nvox = Int32(nvox64)
        nxy = nx * ny
        lx = d1 - dmin1
        ly = d2 - dmin2
        lz = d3 - dmin3
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                wxy = _tsel(w1, j1) * _tsel(w2, j2)
                base = (lx + j1) + nx * ((ly + j2) + ny * lz) + Int32(1)
                qi != zero(T) && _zspread_smem!(tile_q, base, nxy, qi * wxy, w3)
                s6i != zero(T) && _zspread_smem!(tile_d, base, nxy, s6i * wxy, w3)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2_f = K1 * K2
        idx0 = tid0
        while idx0 < nvox
            @inbounds begin
                vq = tile_q[idx0 + Int32(1)]
                vd = tile_d[idx0 + Int32(1)]
            end
            if (vq != zero(T)) | (vd != zero(T))
                dz = idx0 ÷ nxy
                rem = idx0 - dz * nxy
                dy = rem ÷ nx
                dx = rem - dy * nx
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                gidx = gx + K1 * gy + k1k2_f * gz + Int32(1)
                vq != zero(T) && (Definitions.@red grid_q[gidx] += vq)
                vd != zero(T) && (Definitions.@red grid_d[gidx] += vd)
            end
            idx0 += Int32(SPREAD_SMEM_THREADS)
        end
    else
        k1k2_g = K1 * K2
        zoff = _zoffsets(k1k2_g, b3, K3, Val(P))
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                n1 = _wrap_node(b1 + j1, K1)
                n2 = _wrap_node(b2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                wxy = _tsel(w1, j1) * _tsel(w2, j2)
                qi != zero(T) && _zspread_off!(grid_q, base, zoff, qi * wxy, w3)
                s6i != zero(T) && _zspread_off!(grid_d, base, zoff, s6i * wxy, w3)
            end
        end
    end
    return
end

function _solve_dual_kernel!(spec_q, spec_d, G_q, Vc_q, G_d, Vc_d, acc::CuDeviceVector{Float64},
                             K1::Int32, K1h::Int32, nmodes::Int32, ::Val{ENERGY}) where {ENERGY}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            zq = spec_q[idx]; Gmq = G_q[idx]
            zd = spec_d[idx]; Gmd = G_d[idx]
            if ENERGY
                m1 = (idx - Int32(1)) % K1h
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == K1 ÷ Int32(2))) ? 0.5 : 1.0
                aq = w * Float64(abs2(zq))
                ad = w * Float64(abs2(zd))
                e = aq * Float64(Gmq) + ad * Float64(Gmd)
                v1 = aq * Float64(Vc_q[1, idx]) + ad * Float64(Vc_d[1, idx])
                v2 = aq * Float64(Vc_q[2, idx]) + ad * Float64(Vc_d[2, idx])
                v3 = aq * Float64(Vc_q[3, idx]) + ad * Float64(Vc_d[3, idx])
                v4 = aq * Float64(Vc_q[4, idx]) + ad * Float64(Vc_d[4, idx])
                v5 = aq * Float64(Vc_q[5, idx]) + ad * Float64(Vc_d[5, idx])
                v6 = aq * Float64(Vc_q[6, idx]) + ad * Float64(Vc_d[6, idx])
            end
            spec_q[idx] = zq * Gmq
            spec_d[idx] = zd * Gmd
        end
    end
    ENERGY && _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
    return
end

function _gather_ad_dual_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order,
                                       grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bgq_v::Float64, bgd_v::Float64,
                                       ::Val{ENERGY}, ::Val{SET}=Val(false)) where {S,ENERGY,SET}
    T = eltype(rx)
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    phiq = zero(T); gqx = zero(T); gqy = zero(T); gqz = zero(T)
    phid = zero(T); gdx = zero(T); gdy = zero(T); gdz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        s6i = active ? s6[i] : zero(T)
        u1 = _grid_coordinate(rx[i], Lx, K1); u2 = _grid_coordinate(ry[i], Ly, K2); u3 = _grid_coordinate(rz[i], Lz, K3)
        wl, dl, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        d3 = ntuple(k -> _lane_shfl(dl[3], o[3] + Int32(k)), Val(P))
        stride = K1 * K2
        zoff = ntuple(j -> stride * _wrap_node(k3 + Int32(j - 1), K3), Val(P))
        has_any = active && ((qi != zero(T)) | (s6i != zero(T)))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = l % Int32(P); j2 = min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if has_any && l < Int32(P * P)
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                w12 = wx * wy; dxwy = dx * wy; wxdy = wx * dy
                if qi != zero(T)
                    sq0, sqz = _zgather_off(grid_q, base, zoff, w3, d3)
                    ENERGY && (phiq = muladd(w12, sq0, phiq))
                    gqz = muladd(w12, sqz, gqz)
                    gqx = muladd(dxwy, sq0, gqx); gqy = muladd(wxdy, sq0, gqy)
                end
                if s6i != zero(T)
                    sd0, sdz = _zgather_off(grid_d, base, zoff, w3, d3)
                    ENERGY && (phid = muladd(w12, sd0, phid))
                    gdz = muladd(w12, sdz, gdz)
                    gdx = muladd(dxwy, sd0, gdx); gdy = muladd(wxdy, sd0, gdy)
                end
            end
        end
        gqx = _sum16(gqx); gqy = _sum16(gqy); gqz = _sum16(gqz)
        gdx = _sum16(gdx); gdy = _sum16(gdy); gdz = _sum16(gdz)
        if ENERGY
            phiq = _sum16(phiq); phid = _sum16(phid)
        end
        if lane == Int32(0) && active
            fmx = -(qi * gqx + s6i * gdx) * (T(K1) / Lx)
            fmy = -(qi * gqy + s6i * gdy) * (T(K2) / Ly)
            fmz = -(qi * gqz + s6i * gdz) * (T(K3) / Lz)
            if SET
                fx[i] = fmx; fy[i] = fmy; fz[i] = fmz
            elseif (qi != zero(T)) | (s6i != zero(T))
                fx[i] += fmx; fy[i] += fmy; fz[i] += fmz
            end
            if ENERGY && (SET || (qi != zero(T)) | (s6i != zero(T)))
                invV = 1.0 / (Float64(Lx) * Float64(Ly) * Float64(Lz))
                em = T(0.5) * (qi * phiq + s6i * phid) + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
                Epot[i] = SET ? em : (Epot[i] + em)
            end
        end
    end
    return
end

function _gather_dual_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bgq_v::Float64, bgd_v::Float64,
                                            ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile_q = CuStaticSharedArray(T, CAP)
    tile_d = CuStaticSharedArray(T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 2))
    sbb = CuStaticSharedArray(Int32, (6, 2))

    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    active = (i != Int32(0)) & ((qi != zero(T)) | (s6i != zero(T)))

    u1 = active ? _grid_coordinate(xi, Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate(yi, Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate(zi, Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    mask = vote_ballot_sync(0xffffffff, active)
    first_lane = Int32(trailing_zeros(mask))
    src = ifelse(mask != UInt32(0), first_lane + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    @inbounds begin
        r10 = sref[1, 1]
        use0 = r10 >= Int32(0)
        ref1 = ifelse(use0, r10, sref[1, 2])
        ref2 = ifelse(use0, sref[2, 1], sref[2, 2])
        ref3 = ifelse(use0, sref[3, 1], sref[3, 2])
    end
    if ref1 < Int32(0)
        if SET && i != Int32(0)
            @inbounds begin
                fx[i] = zero(T); fy[i] = zero(T); fz[i] = zero(T)
                ENERGY && (Epot[i] = zero(T))
            end
        end
        return
    end

    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    for off in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = min(sbb[1, 1], sbb[1, 2]); dmax1 = max(sbb[2, 1], sbb[2, 2])
        dmin2 = min(sbb[3, 1], sbb[3, 2]); dmax2 = max(sbb[4, 1], sbb[4, 2])
        dmin3 = min(sbb[5, 1], sbb[5, 2]); dmax3 = max(sbb[6, 1], sbb[6, 2])
    end

    nx = (dmax1 - dmin1) + Int32(P)
    ny = (dmax2 - dmin2) + Int32(P)
    nz = (dmax3 - dmin3) + Int32(P)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nxy = nx * ny
    k1k2 = K1 * K2

    if use_smem
        nvox = Int32(nvox64)
        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        idx0 = tid0
        while idx0 < nvox
            tz = idx0 ÷ nxy
            rem = idx0 - tz * nxy
            ty = rem ÷ nx
            tx = rem - ty * nx
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
            iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
            iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            gidx = ix + K1 * iy + k1k2 * iz + Int32(1)
            @inbounds begin
                tile_q[idx0 + Int32(1)] = grid_q[gidx]
                tile_d[idx0 + Int32(1)] = grid_d[gidx]
            end
            idx0 += Int32(GATHER_SMEM_THREADS)
        end
    end

    _, w1, dw1 = window_stencil(stencil, u1)
    _, w2, dw2 = window_stencil(stencil, u2)
    _, w3, dw3 = window_stencil(stencil, u3)

    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)

    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            if qi != zero(T)
                pq, gx, gy, gz = _gather3d_smem(tile_q, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                fx_acc = muladd(qi, gx, fx_acc)
                fy_acc = muladd(qi, gy, fy_acc)
                fz_acc = muladd(qi, gz, fz_acc)
                ENERGY && (em_acc = muladd(qi, pq, em_acc))
            end
            if s6i != zero(T)
                pd, gx, gy, gz = _gather3d_smem(tile_d, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                fx_acc = muladd(s6i, gx, fx_acc)
                fy_acc = muladd(s6i, gy, fy_acc)
                fz_acc = muladd(s6i, gz, fz_acc)
                ENERGY && (em_acc = muladd(s6i, pd, em_acc))
            end
        end
    else
        if active
            xoff = _gather_offsets(Int32(1), b1, K1, Val(P))
            yoff = _gather_offsets(K1, b2, K2, Val(P))
            zoff = _gather_offsets(k1k2, b3, K3, Val(P))
            if qi != zero(T)
                pq, gx, gy, gz = _gather3d_glob(grid_q, xoff, yoff, zoff, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                fx_acc = muladd(qi, gx, fx_acc)
                fy_acc = muladd(qi, gy, fy_acc)
                fz_acc = muladd(qi, gz, fz_acc)
                ENERGY && (em_acc = muladd(qi, pq, em_acc))
            end
            if s6i != zero(T)
                pd, gx, gy, gz = _gather3d_glob(grid_d, xoff, yoff, zoff, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                fx_acc = muladd(s6i, gx, fx_acc)
                fy_acc = muladd(s6i, gy, fy_acc)
                fz_acc = muladd(s6i, gz, fz_acc)
                ENERGY && (em_acc = muladd(s6i, pd, em_acc))
            end
        end
    end

    @inbounds if i != Int32(0)
        fmx = -fx_acc * (T(K1) / Lx)
        fmy = -fy_acc * (T(K2) / Ly)
        fmz = -fz_acc * (T(K3) / Lz)
        if SET
            fx[i] = fmx; fy[i] = fmy; fz[i] = fmz
        elseif active
            fx[i] += fmx; fy[i] += fmy; fz[i] += fmz
        end
        if ENERGY && (SET || active)
            invV = 1.0 / (Float64(Lx) * Float64(Ly) * Float64(Lz))
            em = T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
            Epot[i] = SET ? em : (Epot[i] + em)
        end
    end
    return
end

function _store_dual_global_virial_kernel!(Vg, acc, geom, ubg_v::Float64)
    i = threadIdx().x
    if i <= 6
        L1, L2, L3 = map(Float64, Definitions.box_lengths(geom, Val(3)))
        ubg = ubg_v / (L1 * L2 * L3)
        @inbounds Vg[i] = eltype(Vg)(acc[i + 1] + (i <= 3 ? ubg : 0.0))
    end
    return
end

function dual_mesh_transform!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                              rx, ry, rz, q, s6, compute_energy::Bool, order;
                              geom=nothing, perm=nothing, nsup=nothing) where {T}
    K1, K2, K3 = Int32.(dw.mesh)
    Lb = geom === nothing ? T.(sq.box) : geom
    N = length(rx)
    fill!(dw.grid2, zero(T))
    if SPREAD_SMEM[] && perm !== nothing && nsup !== nothing && _smem_mesh_dense(N, K1, K2, K3, _stencil_order(sq.stencil), _spread_dual_tile_cap_int(T))
        nsmax = length(perm) ÷ 64
        if nsmax > 0
            @cuda threads=SPREAD_SMEM_THREADS blocks=nsmax _spread_dual_supercluster_kernel!(
                dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                Lb, K1, K2, K3, sq.stencil, _spread_dual_tile_cap(T))
        end
    else
        @cuda threads=128 blocks=cld(N * MESH_LANES, 128) _spread_dual_lines_kernel!(
            dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, order, Lb, K1, K2, K3, sq.stencil)
    end
    if COMPACT_FFT[] && dw.compact_fft !== nothing
        _compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                 sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc, dw.acc, compute_energy)
        return nothing
    end
    mul!(dw.spec2, dw.plan_fwd, dw.grid2)
    nmodes = Int32(length(sq.ws.G))
    compute_energy && fill!(dw.acc, 0.0)
    mthreads, mblocks = _launch1d(nmodes, 256)
    @cuda threads=mthreads blocks=mblocks _solve_dual_kernel!(
        dw.spec_q_flat, dw.spec_d_flat, sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc,
        dw.acc, K1, K1 ÷ Int32(2) + Int32(1), nmodes, Val(compute_energy))
    _c2r!(dw.grid2, dw.plan_bwd, dw.spec2)
    return nothing
end

function _store_dual_global_virial!(Vglobal, dw::DualMeshWorkspace, sq::ElectrostaticsSolver,
                                    sd::DispersionSolver, geom)
    Lb = geom === nothing ? sq.box : geom
    ubg_q_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * (sq.qtotal^2)) : 0.0
    ubg_d_v = -sd.zcoef * (sd.s6total^2)
    @cuda threads=6 blocks=1 _store_dual_global_virial_kernel!(Vglobal, dw.acc, Lb, ubg_q_v + ubg_d_v)
    return nothing
end

function dual_mesh_gather!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                           rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal,
                           compute_energy::Bool, order; geom=nothing, set::Bool=false,
                           perm=nothing, nsup=nothing) where {T}
    K1, K2, K3 = Int32.(dw.mesh)
    Lb = geom === nothing ? T.(sq.box) : geom
    bgq_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * sq.qtotal) : 0.0
    bgd_v = -sd.zcoef * sd.s6total
    if GATHER_SMEM[] && perm !== nothing && nsup !== nothing && _stencil_order(sq.stencil) <= 8 && _smem_mesh_dense(length(rx), K1, K2, K3, _stencil_order(sq.stencil), _gather_dual_tile_cap_int(T))
        nsmax = length(perm) ÷ 64
        if nsmax > 0
            @cuda threads=GATHER_SMEM_THREADS blocks=nsmax _gather_dual_ad_lines_smem_kernel!(
                fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat,
                Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v,
                _gather_dual_tile_cap(T), Val(compute_energy), Val(set))
        end
    else
        @cuda threads=128 blocks=cld(length(rx) * MESH_LANES, 128) _gather_ad_dual_lines_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, order, dw.grid_q_flat, dw.grid_d_flat,
            Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, Val(compute_energy), Val(set))
    end
    compute_energy && _store_dual_global_virial!(Vglobal, dw, sq, sd, geom)
    return nothing
end
