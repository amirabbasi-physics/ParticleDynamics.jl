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

@inline function _zgather_dual_off(grid_q, grid_d, base::Int32, zoff::NTuple{P,Int32},
                                   qi::T, s6i::T, has_q::Bool, has_d::Bool,
                                   w3::NTuple{P,T}, d3::NTuple{P,T}) where {P,T}
    c = ntuple(Val(P)) do j
        l = base + zoff[j]
        v = has_q ? qi * (@inbounds grid_q[l]) : zero(T)
        has_d ? muladd(s6i, (@inbounds grid_d[l]), v) : v
    end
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
        wl, o = _lane_weights_val(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        stride = K1 * K2
        zoff = ntuple(j -> stride * _wrap_node(k3 + Int32(j - 1), K3), Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1))
            if active && (P == 4 || l < Int32(P * P))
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
        nvox = unsafe_trunc(Int32, nvox64)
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
        nvox = unsafe_trunc(Int32, nvox64)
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
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        idx0 = tid0
        while idx0 < nvox
            @inbounds begin
                vq = tile_q[idx0 + Int32(1)]
                vd = tile_d[idx0 + Int32(1)]
            end
            if (vq != zero(T)) | (vd != zero(T))
                dz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
                dy, dx = _fast_divmod_small(rem, nx, inv_nx)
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

@generated function _spread_dual_p4_tile!(tile_q, tile_d, base_a::Int32, dx_ab::Int32,
                                          has_q::Bool, qa::T, qb::T, has_d::Bool, da::T, db::T,
                                          w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                          w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(if has_q
                        Definitions.@red tile_q[b23] += qa * w23
                        Definitions.@red tile_q[b23 + dx_ab] += qb * w23
                    end),
                  :(if has_d
                        Definitions.@red tile_d[b23] += da * w23
                        Definitions.@red tile_d[b23 + dx_ab] += db * w23
                    end))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _spread_dual_p4_tile_i32!(tile_q, tile_d, base_a::Int32, dx_ab::Int32,
                                              has_q::Bool, qa::Float32, qb::Float32,
                                              has_d::Bool, da::Float32, db::Float32,
                                              w2::NTuple{4,Float32}, yoff::NTuple{4,Int32},
                                              w3::NTuple{4,Float32}, zoff::NTuple{4,Int32})
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(if has_q
                        Definitions.@red tile_q[b23] += _f32_to_i32_rn(qa * w23)
                        Definitions.@red tile_q[b23 + dx_ab] += _f32_to_i32_rn(qb * w23)
                    end),
                  :(if has_d
                        Definitions.@red tile_d[b23] += _f32_to_i32_rn(da * w23)
                        Definitions.@red tile_d[b23 + dx_ab] += _f32_to_i32_rn(db * w23)
                    end))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _spread_dual_p4_glob!(grid_q, grid_d, base_a::Int32, base_b::Int32,
                                          has_q::Bool, qa::T, qb::T, has_d::Bool, da::T, db::T,
                                          w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                          w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(zk = zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(yz = zk + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(if has_q
                        Definitions.@red grid_q[base_a + yz] += qa * w23
                        Definitions.@red grid_q[base_b + yz] += qb * w23
                    end),
                  :(if has_d
                        Definitions.@red grid_d[base_a + yz] += da * w23
                        Definitions.@red grid_d[base_b + yz] += db * w23
                    end))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

# Specialized P = 4 dual-mesh super-cluster SMEM spread (128 threads/block = tpa2,
# 32-way collision-free warp rotation across (sub, y_rot, z_rot)).
function _spread_dual_p4_supercluster_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{CAP}) where {S,CAP}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1)
    sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)
    atom_w = lane >> Int32(1)

    tile_q = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    tile_d = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 4))
    sbb = CuStaticSharedArray(Int32, (6, 4))
    sqm = CuStaticSharedArray(Float32, (2, 4))

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d = (i != Int32(0)) & (s6i != zero(T))
    active = has_q | has_d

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
    @inbounds for w in Int32(1):Int32(4)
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
    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
    for off in (Int32(16), Int32(8), Int32(4), Int32(2))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
        if T === Float32
            qm = max(qm, shfl_down_sync(0xffffffff, qm, off))
            dm = max(dm, shfl_down_sync(0xffffffff, dm, off))
        end
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
            if T === Float32
                sqm[1, warp_id + Int32(1)] = qm
                sqm[2, warp_id + Int32(1)] = dm
            end
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4]))
        dmax1 = max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4]))
        dmin2 = min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4]))
        dmax2 = max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4]))
        dmin3 = min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4]))
        dmax3 = max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4]))
        qmax = T === Float32 ? max(max(sqm[1, 1], sqm[1, 2]), max(sqm[1, 3], sqm[1, 4])) : 1.0f0
        dmax = T === Float32 ? max(max(sqm[2, 1], sqm[2, 2]), max(sqm[2, 3], sqm[2, 4])) : 1.0f0
    end

    nx = (dmax1 - dmin1) + Int32(4)
    ny = (dmax2 - dmin2) + Int32(4)
    nz = (dmax3 - dmin3) + Int32(4)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    q_ok = (qmax == 0.0f0) | ((qmax > 1.0f-20) & (qmax < 1.0f20))
    d_ok = (dmax == 0.0f0) | ((dmax > 1.0f-20) & (dmax < 1.0f20))
    scale_ok = T === Float32 ? (q_ok & d_ok) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        idx = tid0 + Int32(1)
        z_tile = T === Float32 ? Int32(0) : zero(T)
        while idx <= nvox
            @inbounds begin
                tile_q[idx] = z_tile
                tile_d[idx] = z_tile
            end
            idx += Int32(SPREAD_P4_SMEM_THREADS)
        end
    end

    wx_a, wx_b, w2, w3 = _spread_weights2(stencil, u1, u2, u3, sub)
    y_rot = atom_w & Int32(3)
    z_rot = (atom_w >> Int32(2)) & Int32(3)
    w2_r = _rot4(w2, y_rot)
    w3_r = _rot4(w3, z_rot)
    j1a = sub
    j1b = Int32(3) - sub

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            lx = d1 - dmin1
            ly = d2 - dmin2
            lz = d3 - dmin3
            base_a = (lx + j1a) + nx * (ly + ny * lz) + Int32(1)
            dx_ab = j1b - j1a
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if T === Float32
                scale_q = qmax > 0.0f0 ? (16777216.0f0 / qmax) : 0.0f0
                scale_d = dmax > 0.0f0 ? (16777216.0f0 / dmax) : 0.0f0
                _spread_dual_p4_tile_i32!(tile_q, tile_d, base_a, dx_ab,
                    has_q, (qi * scale_q) * wx_a, (qi * scale_q) * wx_b,
                    has_d, (s6i * scale_d) * wx_a, (s6i * scale_d) * wx_b,
                    w2_r, yoff, w3_r, zoff)
            else
                _spread_dual_p4_tile!(tile_q, tile_d, base_a, dx_ab,
                    has_q, qi * wx_a, qi * wx_b,
                    has_d, s6i * wx_a, s6i * wx_b,
                    w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2_f = K1 * K2
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        inv_scale_d = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
        z_tile = T === Float32 ? Int32(0) : zero(T)
        idx0 = tid0
        while idx0 < nvox
            @inbounds begin
                rq = tile_q[idx0 + Int32(1)]
                rd = tile_d[idx0 + Int32(1)]
            end
            if (rq != z_tile) | (rd != z_tile)
                dz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
                dy, dx = _fast_divmod_small(rem, nx, inv_nx)
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                gidx = gx + K1 * gy + k1k2_f * gz + Int32(1)
                if rq != z_tile
                    vq = T === Float32 ? (Float32(rq) * inv_scale_q) : rq
                    Definitions.@red grid_q[gidx] += vq
                end
                if rd != z_tile
                    vd = T === Float32 ? (Float32(rd) * inv_scale_d) : rd
                    Definitions.@red grid_d[gidx] += vd
                end
            end
            idx0 += Int32(SPREAD_P4_SMEM_THREADS)
        end
    else
        if active
            k1k2_g = K1 * K2
            base_a = _wrap_node(b1 + j1a, K1) + Int32(1)
            base_b = _wrap_node(b1 + j1b, K1) + Int32(1)
            yoff = _rot4(_gather_offsets(K1, b2, K2, Val(4)), y_rot)
            zoff = _rot4(_gather_offsets(k1k2_g, b3, K3, Val(4)), z_rot)
            _spread_dual_p4_glob!(grid_q, grid_d, base_a, base_b,
                has_q, qi * wx_a, qi * wx_b, has_d, s6i * wx_a, s6i * wx_b,
                w2_r, yoff, w3_r, zoff)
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
    em_acc = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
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
        has_q = qi != zero(T)
        has_d = s6i != zero(T)
        has_any = active && (has_q | has_d)
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if has_any && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                s0, sz = _zgather_dual_off(grid_q, grid_d, base, zoff, qi, s6i, has_q, has_d, w3, d3)
                w12 = wx * wy
                ENERGY && (em_acc = muladd(w12, s0, em_acc))
                gz = muladd(w12, sz, gz)
                gx = muladd(dx * wy, s0, gx); gy = muladd(wx * dy, s0, gy)
            end
        end
        gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz)
        ENERGY && (em_acc = _sum16(em_acc))
        if lane == Int32(0) && active
            fmx = -gx * (T(K1) / Lx)
            fmy = -gy * (T(K2) / Ly)
            fmz = -gz * (T(K3) / Lz)
            if SET
                fx[i] = fmx; fy[i] = fmy; fz[i] = fmz
            elseif has_q | has_d
                fx[i] += fmx; fy[i] += fmy; fz[i] += fmz
            end
            if ENERGY && (SET || has_q | has_d)
                invV = 1.0 / (Float64(Lx) * Float64(Ly) * Float64(Lz))
                em = T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
                Epot[i] = SET ? em : (Epot[i] + em)
            end
        end
    end
    return
end

# Linearity-fused branchless 3D dual gather: forms c = q_i * tile_q[l] + s6_i * tile_d[l]
# per voxel and loops over j3 so only one xy-plane is live in registers at a time (<= 64 regs,
# 0 B local spill, 2-4x higher occupancy on SM86).
@generated function _xgather_dual_smem(tile_q, tile_d, base::Int32, qi::T, s6i::T,
                                       w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sx0 = zero(T)), :(sxx = zero(T)))
    for j in 1:P
        push!(ex.args,
              :(l = base + Int32($(j - 1))),
              :(c = muladd(s6i, (@inbounds tile_d[l]), qi * (@inbounds tile_q[l]))),
              :(sx0 = muladd(w1[$j], c, sx0)),
              :(sxx = muladd(d1[$j], c, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xgather_dual_glob(grid_q, grid_d, yzbase::Int32, xoff::NTuple{P,Int32},
                                       qi::T, s6i::T, w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sx0 = zero(T)), :(sxx = zero(T)))
    for j in 1:P
        push!(ex.args,
              :(l = yzbase + xoff[$j]),
              :(c = muladd(s6i, (@inbounds grid_d[l]), qi * (@inbounds grid_q[l]))),
              :(sx0 = muladd(w1[$j], c, sx0)),
              :(sxx = muladd(d1[$j], c, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xygather_dual_smem(tile_q, tile_d, bz::Int32, nx::Int32, qi::T, s6i::T,
                                        w1::NTuple{P,T}, dw1::NTuple{P,T},
                                        w2::NTuple{P,T}, dw2::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:P
        push!(ex.args,
              :((sx0, sxx) = _xgather_dual_smem(tile_q, tile_d, bz + Int32($(j2 - 1)) * nx, qi, s6i, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end

@inline function _gather3d_dual_smem(tile_q, tile_d, base0::Int32, nx::Int32, nxy::Int32,
                                     qi::T, s6i::T,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T},
                                     w3::NTuple{P,T}, dw3::NTuple{P,T},
                                     ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0
    for j3 in Int32(0):Int32(P - 1)
        sy0, syx, syy = _xygather_dual_smem(tile_q, tile_d, bz, nx, qi, s6i, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
        bz += nxy
    end
    return phi, gx, gy, gz
end

@inline function _gather3d_dual_glob(grid_q, grid_d, xoff::NTuple{P,Int32}, yoff::NTuple{P,Int32}, zoff::NTuple{P,Int32},
                                     qi::T, s6i::T,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T},
                                     w3::NTuple{P,T}, dw3::NTuple{P,T},
                                     ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = _tsel(zoff, j3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            sx0, sxx = _xgather_dual_glob(grid_q, grid_d, zj + _tsel(yoff, j2), xoff, qi, s6i, w1, dw1)
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            sy0 = muladd(w2j, sx0, sy0)
            syx = muladd(w2j, sxx, syx)
            syy = muladd(dw2j, sx0, syy)
        end
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
    end
    return phi, gx, gy, gz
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
        nvox = unsafe_trunc(Int32, nvox64)
        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        idx0 = tid0
        while idx0 < nvox
            tz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
            ty, tx = _fast_divmod_small(rem, nx, inv_nx)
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
            em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_smem(
                tile_q, tile_d, base0, nx, nxy, qi, s6i,
                w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    else
        if active
            xoff = _gather_offsets(Int32(1), b1, K1, Val(P))
            yoff = _gather_offsets(K1, b2, K2, Val(P))
            zoff = _gather_offsets(k1k2, b3, K3, Val(P))
            em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_glob(
                grid_q, grid_d, xoff, yoff, zoff, qi, s6i,
                w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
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

# Interleaved (q, d) 64-bit SMEM reads (LDS.64) for P = 4 tpa2 dual gather:
# halves LSU instruction count (32 LDS.64/thread vs 128 LDS.32/thread) and doubles
# SMEM bandwidth while 128 threads/block doubles occupancy to 66.7% on SM86.
@generated function _xgather_dual_smem_pair(tile, base::Int32, qi::T, s6i::T,
                                            w1::NTuple{4,T}, d1::NTuple{4,T}) where {T}
    ex = Expr(:block, Expr(:meta, :inline), :(sx0 = zero(T)), :(sxx = zero(T)))
    for j in 1:4
        push!(ex.args,
              :((qv, dv) = @inbounds tile[base + Int32($(j - 1))]),
              :(c = muladd(s6i, dv, qi * qv)),
              :(sx0 = muladd(w1[$j], c, sx0)),
              :(sxx = muladd(d1[$j], c, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xygather_dual_smem_pair(tile, bz::Int32, nx::Int32, qi::T, s6i::T,
                                             w1::NTuple{4,T}, dw1::NTuple{4,T},
                                             w2::NTuple{4,T}, dw2::NTuple{4,T}) where {T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:4
        push!(ex.args,
              :((sx0, sxx) = _xgather_dual_smem_pair(tile, bz + Int32($(j2 - 1)) * nx, qi, s6i, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end

@inline function _xygather_dual_glob_p4(grid_q, grid_d, zj::Int32, yoff::NTuple{4,Int32}, xoff::NTuple{4,Int32},
                                        qi::T, s6i::T, w1::NTuple{4,T}, dw1::NTuple{4,T},
                                        w2::NTuple{4,T}, dw2::NTuple{4,T}) where {T}
    sy0 = zero(T); syx = zero(T); syy = zero(T)
    for j2 in Int32(0):Int32(3)
        sx0, sxx = _xgather_dual_glob(grid_q, grid_d, zj + _tsel(yoff, j2), xoff, qi, s6i, w1, dw1)
        w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
        sy0 = muladd(w2j, sx0, sy0)
        syx = muladd(w2j, sxx, syx)
        syy = muladd(dw2j, sx0, syy)
    end
    return sy0, syx, syy
end

function _gather_dual_p4_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bgq_v::Float64, bgd_v::Float64,
                                               ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1)
    sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile = CuStaticSharedArray(NTuple{2,T}, CAP)
    sref = CuStaticSharedArray(Int32, (3, 4))
    sbb = CuStaticSharedArray(Int32, (6, 4))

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
    @inbounds for w in Int32(1):Int32(4)
        r1 = sref[1, w]
        if (ref1 < Int32(0)) & (r1 >= Int32(0))
            ref1 = r1; ref2 = sref[2, w]; ref3 = sref[3, w]
        end
    end
    if ref1 < Int32(0)
        if SET && sub == Int32(0) && i != Int32(0)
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
    for off in (Int32(16), Int32(8), Int32(4), Int32(2))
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
        dmin1 = min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4]))
        dmax1 = max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4]))
        dmin2 = min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4]))
        dmax2 = max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4]))
        dmin3 = min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4]))
        dmax3 = max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4]))
    end

    nx = (dmax1 - dmin1) + Int32(4)
    ny = (dmax2 - dmin2) + Int32(4)
    nz = (dmax3 - dmin3) + Int32(4)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nxy = nx * ny
    k1k2 = K1 * K2

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        idx0 = tid0
        while idx0 < nvox
            tz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
            ty, tx = _fast_divmod_small(rem, nx, inv_nx)
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
            iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
            iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            gidx = ix + K1 * iy + k1k2 * iz + Int32(1)
            @inbounds tile[idx0 + Int32(1)] = (grid_q[gidx], grid_d[gidx])
            idx0 += Int32(GATHER_P4_SMEM_THREADS)
        end
    end

    w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi = _gather_weights2(stencil, u1, u2, u3, sub)

    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)
    zshift = sub << Int32(1)

    if use_smem
        sync_threads()
        if active
            bz0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * ((d3 - dmin3) + zshift)) + Int32(1)
            s0, sx, sy = _xygather_dual_smem_pair(tile, bz0, nx, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = w3_lo * s0)
            fx_acc = w3_lo * sx; fy_acc = w3_lo * sy; fz_acc = dw3_lo * s0
            s0, sx, sy = _xygather_dual_smem_pair(tile, bz0 + nxy, nx, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = muladd(w3_hi, s0, em_acc))
            fx_acc = muladd(w3_hi, sx, fx_acc); fy_acc = muladd(w3_hi, sy, fy_acc); fz_acc = muladd(dw3_hi, s0, fz_acc)
        end
    else
        if active
            xoff = _gather_offsets(Int32(1), b1, K1, Val(4))
            yoff = _gather_offsets(K1, b2, K2, Val(4))
            z_lo = k1k2 * _wrap_node(b3 + zshift, K3) + Int32(1)
            z_hi = k1k2 * _wrap_node(b3 + zshift + Int32(1), K3) + Int32(1)
            s0, sx, sy = _xygather_dual_glob_p4(grid_q, grid_d, z_lo, yoff, xoff, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = w3_lo * s0)
            fx_acc = w3_lo * sx; fy_acc = w3_lo * sy; fz_acc = dw3_lo * s0
            s0, sx, sy = _xygather_dual_glob_p4(grid_q, grid_d, z_hi, yoff, xoff, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = muladd(w3_hi, s0, em_acc))
            fx_acc = muladd(w3_hi, sx, fx_acc); fy_acc = muladd(w3_hi, sy, fy_acc); fz_acc = muladd(dw3_hi, s0, fz_acc)
        end
    end

    fx_acc += shfl_xor_sync(0xffffffff, fx_acc, Int32(1))
    fy_acc += shfl_xor_sync(0xffffffff, fy_acc, Int32(1))
    fz_acc += shfl_xor_sync(0xffffffff, fz_acc, Int32(1))
    ENERGY && (em_acc += shfl_xor_sync(0xffffffff, em_acc, Int32(1)))

    @inbounds if sub == Int32(0) && i != Int32(0)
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
    P = _stencil_order(sq.stencil)
    if SPREAD_SMEM[] && perm !== nothing && nsup !== nothing && _smem_mesh_dense(N, K1, K2, K3, P, _spread_dual_tile_cap_int(T, P))
        nsmax = length(perm) ÷ 64
        if nsmax > 0
            if P == 4
                @cuda threads=SPREAD_P4_SMEM_THREADS blocks=nsmax _spread_dual_p4_supercluster_kernel!(
                    dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                    Lb, K1, K2, K3, sq.stencil, _spread_dual_tile_cap(T, Val(4)))
            else
                @cuda threads=SPREAD_SMEM_THREADS blocks=nsmax _spread_dual_supercluster_kernel!(
                    dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                    Lb, K1, K2, K3, sq.stencil, _spread_dual_tile_cap(T))
            end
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
    P = _stencil_order(sq.stencil)
    if GATHER_SMEM[] && perm !== nothing && nsup !== nothing && P <= 8 && _smem_mesh_dense(length(rx), K1, K2, K3, P, _gather_dual_tile_cap_int(T, P))
        nsmax = length(perm) ÷ 64
        if nsmax > 0
            if P == 4
                @cuda threads=GATHER_P4_SMEM_THREADS blocks=nsmax _gather_dual_p4_ad_lines_smem_kernel!(
                    fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat,
                    Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v,
                    _gather_dual_tile_cap(T, Val(4)), Val(compute_energy), Val(set))
            else
                @cuda threads=GATHER_SMEM_THREADS blocks=nsmax _gather_dual_ad_lines_smem_kernel!(
                    fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat,
                    Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v,
                    _gather_dual_tile_cap(T), Val(compute_energy), Val(set))
            end
        end
    else
        @cuda threads=128 blocks=cld(length(rx) * MESH_LANES, 128) _gather_ad_dual_lines_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, order, dw.grid_q_flat, dw.grid_d_flat,
            Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, Val(compute_energy), Val(set))
    end
    compute_energy && _store_dual_global_virial!(Vglobal, dw, sq, sd, geom)
    return nothing
end
