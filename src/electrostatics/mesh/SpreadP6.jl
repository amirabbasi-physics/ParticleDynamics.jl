# ==============================================================================
#   Specialized P = 6 Single-Mesh Super-Cluster Int32-SMEM Spread Kernels
# ==============================================================================
# Kept in a dedicated file (included right after PiecewiseMeshOps.jl) so
# SpreadSmem.jl stays strictly <= 700 LOC while giving P = 6 (`DispersionESP(1e-4)`
# / `ESP(1e-5)`) the exact same 64-thread tpa1 Int32-SMEM + posq/s6_slot + bc +
# warp-rotated fast path as P = 4 and P = 5.

@generated _spread_p6_tpa1_tile_i32!(tile, base0::Int32,
                                     q1::Float32, q2::Float32, q3::Float32, q4::Float32, q5::Float32, q6::Float32,
                                     xoff::NTuple{6,Int32}, w2::NTuple{6,Float32}, yoff::NTuple{6,Int32},
                                     w3::NTuple{6,Float32}, zoff::NTuple{6,Int32}) = _gen_spread_tpa1(6, true)

@generated _spread_p6_tpa1_tile!(tile, base0::Int32,
                                 q1::T, q2::T, q3::T, q4::T, q5::T, q6::T,
                                 xoff::NTuple{6,Int32}, w2::NTuple{6,T}, yoff::NTuple{6,Int32},
                                 w3::NTuple{6,T}, zoff::NTuple{6,Int32}) where {T} = _gen_spread_tpa1(6, false)

@inline function _spread_p6_tpa1_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                       q1::T, q2::T, q3::T, q4::T, q5::T, q6::T,
                                       w2::NTuple{6,T}, w3::NTuple{6,T}) where {T}
    x1 = _wrap_node(b1, K1) + Int32(1)
    x2 = _wrap_node(b1 + Int32(1), K1) + Int32(1)
    x3 = _wrap_node(b1 + Int32(2), K1) + Int32(1)
    x4 = _wrap_node(b1 + Int32(3), K1) + Int32(1)
    x5 = _wrap_node(b1 + Int32(4), K1) + Int32(1)
    x6 = _wrap_node(b1 + Int32(5), K1) + Int32(1)
    for k3 in Int32(0):Int32(5)
        zk = k1k2 * _wrap_node(b3 + k3, K3)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(5)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w23 = _tsel(w2, k2) * w3k
            Definitions.@red grid[yz + x1] += q1 * w23
            Definitions.@red grid[yz + x2] += q2 * w23
            Definitions.@red grid[yz + x3] += q3 * w23
            Definitions.@red grid[yz + x4] += q4 * w23
            Definitions.@red grid[yz + x5] += q5 * w23
            Definitions.@red grid[yz + x6] += q6 * w23
        end
    end
    return nothing
end

# Shared P = 6 single-mesh super-cluster SMEM spread body (64 threads/block, Int32-SMEM for F32).
@inline function _spread_p6_tpa1_body!(grid, xi::Tr, yi::Tr, zi::Tr, qi::T, active::Bool,
                                       box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                       inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                       bc, cap) where {Tr,T,S}
    tile = _mesh_smem_tile(T === Float32 ? Int32 : T, cap)
    cap_i32 = _cap_i32(cap)

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && active) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(6), lane, warp_id,
        qm, qmn, Val(2), Val(1), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return nothing

    scale_ok = T === Float32 ? _smem_i32_scale_ok(qmax, qmin) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    end

    w1 = _weights_p6_tpa1(stencil, t1)
    w2 = _weights_p6_tpa1(stencil, t2)
    w3 = _weights_p6_tpa1(stencil, t3)

    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            q6 = (lane * Int32(11)) >> Int32(6)
            x_rot = lane - Int32(6) * q6
            y_rot = q6
            z_rot = (lane >> Int32(4)) * Int32(3)
            w1_r = _rot6(w1, x_rot); w2_r = _rot6(w2, y_rot); w3_r = _rot6(w3, z_rot)
            xoff = _rot6((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4), Int32(5)), x_rot)
            yoff = _rot6((Int32(0), nx_s, nx_s + nx_s, Int32(3) * nx_s, Int32(4) * nx_s, Int32(5) * nx_s), y_rot)
            zoff = _rot6((Int32(0), nxy_s, nxy_s + nxy_s, Int32(3) * nxy_s, Int32(4) * nxy_s, Int32(5) * nxy_s), z_rot)
            if T === Float32
                qs = qi * scale_q
                _spread_p6_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3],
                                          qs * w1_r[4], qs * w1_r[5], qs * w1_r[6],
                                          xoff, w2_r, yoff, w3_r, zoff)
            else
                _spread_p6_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3],
                                      qi * w1_r[4], qi * w1_r[5], qi * w1_r[6],
                                      xoff, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
    elseif active
        _spread_p6_tpa1_glob!(grid, b1, b2, b3, K1, K2, K3, K1 * K2,
                              qi * w1[1], qi * w1[2], qi * w1[3], qi * w1[4], qi * w1[5], qi * w1[6], w2, w3)
    end
    return nothing
end

function _spread_p6_supercluster_kernel!(grid, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         box, K1::Int32, K2::Int32, K3::Int32, stencil::S, cap) where {S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i])
        end
    end
    _spread_p6_tpa1_body!(grid, xi, yi, zi, qi, (i != Int32(0)) & (qi != zero(T)),
                          box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, cap)
    return
end

function _spread_p6_posq_supercluster_kernel!(grid, posq, nsup::CuDeviceVector{Int32}, box,
                                              K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    xi, yi, zi, qi = _ldg_posq(posq, (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1))
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_p6_tpa1_body!(grid, xi, yi, zi, qi, isfinite(xi) & (qi != zero(T)),
                          box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap)
    return
end

function _spread_p6_posq_s6_supercluster_kernel!(grid, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                                 K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds wi = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_p6_tpa1_body!(grid, xi, yi, zi, wi, isfinite(xi) & (wi != zero(T)),
                          box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap)
    return
end

@inline function _p6_single_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 5.0
    v = side * side * side
    v <= 1350.0 && return 1
    v <= 1650.0 && return 2
    return 3
end

function _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                                K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, cap::Integer;
                                posq=nothing, s6_slot=nothing, bc=nothing)
    T = eltype(grid)
    ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap)
    shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p6_posq_s6_supercluster_kernel!(
            grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p6_posq_supercluster_kernel!(
            grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_p6_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                       K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{CAP};
                       posq=nothing, s6_slot=nothing, bc=nothing) where {CAP} =
    _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, CAP;
                           posq, s6_slot, bc)

function _launch_spread_p6_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                         K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int;
                                         posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing)
    T = eltype(grid)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = _mesh_dyn_cap(6, T, N, K1, K2, K3, nvox_act)
    tpa = _select_mesh_tpa_v15_dev(6, cld(N, 64), cap, T)
    if tpa == 1
        _launch_spread_tpa1_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(6), cap; posq, s6_slot, bc)
    else
        _launch_spread_tpa_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(6), cap, tpa; posq, s6_slot, bc)
    end
    return nothing
end

# ==============================================================================
#   Shared TPA / Mixed-Precision / Fixed64 `fc_out` / Actual-BBox `sbh` Helpers
# ==============================================================================

const MESH_TINY_TILE_CAP_F32 = 1024       # 4.0 KiB Float32 (tier 0: max SM occupancy)
const SPREAD_TPA2_THREADS = 128           # 4 warps/block, 2 threads/atom
const SPREAD_TPA4_THREADS = 256           # 8 warps/block, 4 threads/atom
const GATHER_TPA2_THREADS = 128
const GATHER_TPA4_THREADS = 256

const _MESH_FX64_DEFAULT_SCALE = Float32(1 << 30)
const _MESH_FX64_CLAMP = Float32(2.0^60)
const _MESH_FX64_CLAMP_I64 = Int64(1) << 60
const _MESH_FX64_OVERFLOW_LIMIT = 9.0f18
const _MESH_FX32_DEFAULT_SCALE = Float32(1 << 14)
const _MESH_FX32_SINGLE_LIMIT = Float32(1 << 26)
const _MESH_CL_ERR_IDX = Int32(5)
const _MESH_CL_ERR_OVERFLOW = Int32(4)
const _MESH_CL_ERR_NONFINITE = Int32(5)
const _MESH_CL_ERR_FX32_OVERFLOW = Int32(8)

# Mixed-precision Tr -> T fractional coordinate wrapping (zero-cost when Tr === T).
@inline function _grid_coord_mixed(x::Tr, inv_L::Tr, K::Int32, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    s = x * inv_L
    s -= floor(s)
    u = T(s) * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

@inline function _grid_cell_mixed(s::Union{ProlatePiecewiseStencil{P,T},ProlatePolyStencil{P,T}},
                                  x::Tr, inv_L::Tr, K::Int32, ::Type{T}) where {P,T,Tr}
    Tr === T && return _grid_cell_tpa1(s, x, inv_L, K)
    u = _grid_coord_mixed(x, inv_L, K, T)
    if iseven(P)
        fl = floor(u)
        return _wrap_node(unsafe_trunc(Int32, fl) - Int32(P ÷ 2 - 1), K), (u - fl) - T(0.5)
    else
        fl = floor(u + T(0.5))
        return _wrap_node(unsafe_trunc(Int32, fl) - Int32((P - 1) ÷ 2), K), u - fl
    end
end
@inline function _grid_cell_mixed(s, x::Tr, inv_L::Tr, K::Int32, ::Type{T}) where {Tr,T}
    Tr === T && return _grid_cell_tpa1(s, x, inv_L, K)
    u = _grid_coord_mixed(x, inv_L, K, T)
    return _wrap_node(_window_base(s, u), K), u
end

@inline function _wrap_atom_coord(::Type{T}, x::Tr, L_r::Tr, inv_L_r::Tr) where {T<:AbstractFloat,Tr<:AbstractFloat}
    Tr === T && return x
    s = x * inv_L_r
    return T((s - floor(s)) * L_r)
end

@inline function _mesh_box_inv(box, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    inv_Lx_r = one(Tr) / Tr(Lx_b); inv_Ly_r = one(Tr) / Tr(Ly_b); inv_Lz_r = one(Tr) / Tr(Lz_b)
    return inv_Lx_r, inv_Ly_r, inv_Lz_r, T(inv_Lx_r), T(inv_Ly_r), T(inv_Lz_r)
end

struct _CastBoxVec{T<:AbstractFloat,A<:AbstractVector} <: AbstractVector{T}
    a::A
end
_SIAdapt.adapt_structure(to, v::_CastBoxVec{T}) where {T} =
    _CastBoxVec{T,typeof(_SIAdapt.adapt(to, v.a))}(_SIAdapt.adapt(to, v.a))
Base.size(v::_CastBoxVec) = size(v.a)
Base.IndexStyle(::Type{<:_CastBoxVec}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::_CastBoxVec{T}, i::Integer) where {T} = T(v.a[i])

struct _WrappedCoordVec{T<:AbstractFloat,DIM,A<:AbstractVector,B} <: AbstractVector{T}
    x::A
    box::B
end
_SIAdapt.adapt_structure(to, v::_WrappedCoordVec{T,DIM}) where {T,DIM} =
    _WrappedCoordVec{T,DIM,typeof(_SIAdapt.adapt(to, v.x)),typeof(_SIAdapt.adapt(to, v.box))}(
        _SIAdapt.adapt(to, v.x), _SIAdapt.adapt(to, v.box))
Base.size(v::_WrappedCoordVec) = size(v.x)
Base.IndexStyle(::Type{<:_WrappedCoordVec}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(v::_WrappedCoordVec{T,DIM}, i::Integer) where {T,DIM}
    xi = v.x[i]
    Tr = typeof(xi)
    if v.box isa _OrthoBoxInv
        L = DIM == 1 ? Tr(v.box.Lx) : (DIM == 2 ? Tr(v.box.Ly) : Tr(v.box.Lz))
        inv_L = DIM == 1 ? Tr(v.box.inv_Lx_r) : (DIM == 2 ? Tr(v.box.inv_Ly_r) : Tr(v.box.inv_Lz_r))
        s = xi * inv_L
        return T((s - floor(s)) * L)
    end
    L = Tr(Definitions.box_lengths(v.box, Val(3))[DIM])
    s = xi / L
    return T((s - floor(s)) * L)
end

@inline _adapt_line_box(::Type{T}, box::NTuple{3,T}) where {T<:AbstractFloat} = box
@inline _adapt_line_box(::Type{T}, box::NTuple{3,<:Real}) where {T<:AbstractFloat} = ntuple(d -> T(box[d]), 3)
@inline _adapt_line_box(::Type{T}, box::Definitions.TriclinicBox3) where {T<:AbstractFloat} =
    Definitions.triclinic_box_from_geom(box, T)
@inline _adapt_line_box(::Type{T}, box::_TriclinicGeomVec) where {T<:AbstractFloat} = box
@inline _adapt_line_box(::Type{T}, box::AbstractVector{T}) where {T<:AbstractFloat} =
    length(box) >= 12 ? _TriclinicGeomVec(box) : box
@inline _adapt_line_box(::Type{T}, box::AbstractVector) where {T<:AbstractFloat} =
    length(box) >= 12 ? _TriclinicGeomVec(box) : _CastBoxVec{T,typeof(box)}(box)
@inline _adapt_line_box(::Type{T}, box) where {T<:AbstractFloat} =
    ntuple(d -> T(Definitions.box_lengths(box, Val(3))[d]), 3)

@inline function _adapt_line_coords(::Type{T}, rx, ry, rz, box) where {T<:AbstractFloat}
    (eltype(rx) === T || _is_triclinic_mesh_box(box)) && return rx, ry, rz
    b = box isa NTuple{3,<:Real} ? _prep_mesh_box(box, eltype(rx), T) : box
    return (_WrappedCoordVec{T,1,typeof(rx),typeof(b)}(rx, b),
            _WrappedCoordVec{T,2,typeof(ry),typeof(b)}(ry, b),
            _WrappedCoordVec{T,3,typeof(rz),typeof(b)}(rz, b))
end

@inline function _split_coord_matrix(r::AbstractMatrix)
    size(r, 2) == 3 || throw(DimensionMismatch("Coordinate matrix r must have size (N, 3); got $(size(r))."))
    return view(r, :, 1), view(r, :, 2), view(r, :, 3)
end

# Fixed64 slot force accumulation into SoA `(nslot, 3)` `fc_out`.
@generated _fc_has_counts(::Type{M}) where {M} = Expr(:block, Expr(:meta, :inline), hasfield(M, :counts))
@generated _fc_has_scale(::Type{M}) where {M} = Expr(:block, Expr(:meta, :inline), hasfield(M, :scale))

@inline function _resolve_fc_scale(fc_out, fc_scale::Real)
    fs = Float32(fc_scale)
    fs > 0.0f0 && return fs
    _fc_has_scale(typeof(fc_out)) && return Float32(getfield(fc_out, :scale))
    return fc_out isa AbstractMatrix{Int32} ? _MESH_FX32_DEFAULT_SCALE : _MESH_FX64_DEFAULT_SCALE
end

@inline function _mesh_cas_i32!(counts::AbstractVector{Int32}, idx::Int32, cmp::Int32, val::Int32)
    @inbounds old = counts[idx]
    old == cmp && (@inbounds counts[idx] = val)
    return old
end
let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p") :
        ("i8 addrspace(1)* %p", "%q = bitcast i8 addrspace(1)* %p to i32 addrspace(1)*\n        ", "i32 addrspace(1)* %q")
    ir = """
    define i32 @entry($sig, i32 %cmp, i32 %val) #0 {
        $(cast)%res = cmpxchg $ptr, i32 %cmp, i32 %val syncscope("device") monotonic monotonic
        %old = extractvalue { i32, i1 } %res, 0
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """
    @eval CUDA.CUDACore.@device_override @inline function _mesh_cas_i32!(counts::CuDeviceVector{Int32,1},
                                                                         idx::Int32, cmp::Int32, val::Int32)
        return Base.llvmcall(($ir, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32,Int32}, pointer(counts, idx), cmp, val)
    end
end

@inline _mesh_f32_to_i32_rni(s::Float32) = round(Int32, s)
CUDA.CUDACore.@device_override @inline function _mesh_f32_to_i32_rni(s::Float32)
    return Base.llvmcall(("""
    define i32 @entry(float %s) #0 { %r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %s)
        ret i32 %r }
    attributes #0 = { alwaysinline nounwind readnone }""", "entry"), Int32, Tuple{Float32}, s)
end
@inline _mesh_f64_to_i32_rni(s::Float64) = round(Int32, s)
CUDA.CUDACore.@device_override @inline function _mesh_f64_to_i32_rni(s::Float64)
    return Base.llvmcall(("""
    define i32 @entry(double %s) #0 { %r = call i32 asm "cvt.rni.s32.f64 \$0, \$1;", "=r,d"(double %s)
        ret i32 %r }
    attributes #0 = { alwaysinline nounwind readnone }""", "entry"), Int32, Tuple{Float64}, s)
end

@inline function _mesh_to_fixed32(fc_out::AbstractMatrix{Int32}, v::T, scale::Float32) where {T<:AbstractFloat}
    s = T === Float64 ? (v * Float64(scale)) : (Float32(v) * scale)
    lim = T === Float64 ? Float64(_MESH_FX32_SINGLE_LIMIT) : _MESH_FX32_SINGLE_LIMIT
    abs(s) <= lim && return T === Float64 ? _mesh_f64_to_i32_rni(s) : _mesh_f32_to_i32_rni(s)
    if !isfinite(v)
        _fc_has_counts(typeof(fc_out)) && (@inbounds fc_out.counts[_MESH_CL_ERR_IDX] = _MESH_CL_ERR_NONFINITE)
        return Int32(0)
    end
    _fc_has_counts(typeof(fc_out)) && _mesh_cas_i32!(fc_out.counts, _MESH_CL_ERR_IDX, Int32(0), _MESH_CL_ERR_FX32_OVERFLOW)
    return Int32(0)
end

@inline function _accum_fc_slot!(fc_out::AbstractMatrix{Int32}, slot::Int32,
                                 fmx::T, fmy::T, fmz::T, fc_scale::Float32) where {T}
    s = Int(slot)
    @inbounds begin
        Definitions.@red fc_out[s, 1] += _mesh_to_fixed32(fc_out, fmx, fc_scale)
        Definitions.@red fc_out[s, 2] += _mesh_to_fixed32(fc_out, fmy, fc_scale)
        Definitions.@red fc_out[s, 3] += _mesh_to_fixed32(fc_out, fmz, fc_scale)
    end
    return nothing
end

@inline _mesh_f32_to_i64_rni(s::Float32) = round(Int64, s)
CUDA.CUDACore.@device_override @inline function _mesh_f32_to_i64_rni(s::Float32)
    return Base.llvmcall(("""
    define i64 @entry(float %s) #0 { %r = call i64 asm "cvt.rni.s64.f32 \$0, \$1;", "=l,f"(float %s)
        ret i64 %r }
    attributes #0 = { alwaysinline nounwind readnone }""", "entry"), Int64, Tuple{Float32}, s)
end
@inline _mesh_f64_to_i64_rni(s::Float64) = round(Int64, s)
CUDA.CUDACore.@device_override @inline function _mesh_f64_to_i64_rni(s::Float64)
    return Base.llvmcall(("""
    define i64 @entry(double %s) #0 { %r = call i64 asm "cvt.rni.s64.f64 \$0, \$1;", "=l,d"(double %s)
        ret i64 %r }
    attributes #0 = { alwaysinline nounwind readnone }""", "entry"), Int64, Tuple{Float64}, s)
end

@inline function _mesh_to_fixed64(fc_out::AbstractMatrix{Int64}, v::T, scale::Float32) where {T<:AbstractFloat}
    s = T === Float64 ? (v * Float64(scale)) : (Float32(v) * scale)
    abs(s) <= (T === Float64 ? Float64(_MESH_FX64_CLAMP) : _MESH_FX64_CLAMP) &&
        return T === Float64 ? _mesh_f64_to_i64_rni(s) : _mesh_f32_to_i64_rni(s)
    if !isfinite(v)
        _fc_has_counts(typeof(fc_out)) && (@inbounds fc_out.counts[_MESH_CL_ERR_IDX] = _MESH_CL_ERR_NONFINITE)
        return Int64(0)
    end
    if !(abs(s) <= (T === Float64 ? Float64(_MESH_FX64_OVERFLOW_LIMIT) : _MESH_FX64_OVERFLOW_LIMIT)) &&
       _fc_has_counts(typeof(fc_out))
        @inbounds fc_out.counts[_MESH_CL_ERR_IDX] == Int32(0) &&
            (fc_out.counts[_MESH_CL_ERR_IDX] = _MESH_CL_ERR_OVERFLOW)
    end
    return v >= zero(T) ? _MESH_FX64_CLAMP_I64 : -_MESH_FX64_CLAMP_I64
end

@inline function _accum_fc_slot!(fc_out::AbstractMatrix{Int64}, slot::Int32,
                                 fmx::T, fmy::T, fmz::T, fc_scale::Float32) where {T}
    s = Int(slot)
    @inbounds begin
        Definitions.@red fc_out[s, 1] += _mesh_to_fixed64(fc_out, fmx, fc_scale)
        Definitions.@red fc_out[s, 2] += _mesh_to_fixed64(fc_out, fmy, fc_scale)
        Definitions.@red fc_out[s, 3] += _mesh_to_fixed64(fc_out, fmz, fc_scale)
    end
    return nothing
end

@inline function _accum_fc_slot!(fc_out::AbstractMatrix{Tf}, slot::Int32,
                                 fmx::T, fmy::T, fmz::T, ::Float32) where {Tf<:AbstractFloat,T}
    s = Int(slot)
    @inbounds begin
        Definitions.@red fc_out[s, 1] += Tf(fmx)
        Definitions.@red fc_out[s, 2] += Tf(fmy)
        Definitions.@red fc_out[s, 3] += Tf(fmz)
    end
    return nothing
end

# Hardware-general dynamic TPA/tier selection (actual-bbox `sbh` helpers live in `GatherSmem.jl`).
@inline function _single_mesh_cap_f32(P::Integer, N::Integer, K1::Integer, K2::Integer, K3::Integer,
                                      nvox_act::Union{Nothing,Float64}=nothing)
    max_cap = P == 4 ? SPREAD_P4_LARGE_TILE_CAP_F32 : (P == 5 ? SPREAD_TILE_CAP_F32 : SPREAD_P6_TILE_CAP_F32)
    if nvox_act !== nothing
        nvox_act <= 870.0 && return MESH_TINY_TILE_CAP_F32
        nvox_act <= 1088.0 && return SPREAD_P4_SMALL_TILE_CAP_F32
        nvox_act <= 1305.0 && return SPREAD_P4_TILE_CAP_F32
        nvox_act <= 1523.0 && return SPREAD_P4_LARGE_TILE_CAP_F32
        (P >= 5 && nvox_act <= 1867.0) && return SPREAD_TILE_CAP_F32
        return max_cap
    end
    side = cbrt(64.0 * Float64(K1) * Float64(K2) * Float64(K3) / Float64(max(N, 1))) + Float64(P - 1)
    v = side * side * side
    v <= 500.0 && return MESH_TINY_TILE_CAP_F32
    v <= 630.0 && return SPREAD_P4_SMALL_TILE_CAP_F32
    v <= 760.0 && return SPREAD_P4_TILE_CAP_F32
    (P == 4 || v <= 890.0) && return SPREAD_P4_LARGE_TILE_CAP_F32
    (P == 5 || v <= 960.0) && return SPREAD_TILE_CAP_F32
    return max_cap
end

@inline function _select_single_mesh_tpa(P::Integer, ns_est::Integer, cap::Integer, elem_bytes::Integer,
                                         nsm::Integer, max_thr_sm::Integer, regs_sm::Integer, per_sm_smem::Integer)
    (elem_bytes > 4 || ns_est <= 0 || ns_est > 2 * Int(nsm)) && return 1
    if P == 4 && ns_est <= Int(nsm)
        smem_blk = Int(elem_bytes) * Int(cap) + 512
        max_b4 = min(Int(max_thr_sm) ÷ 256, Int(regs_sm) ÷ (256 * 48), max(1, Int(per_sm_smem) ÷ smem_blk))
        max_b4 >= 2 && return 4
    end
    return 2
end
@inline _select_single_mesh_tpa(ns_est::Integer, cap::Integer, elem_bytes::Integer, nsm::Integer,
                                max_thr_sm::Integer, regs_sm::Integer, per_sm_smem::Integer) =
    _select_single_mesh_tpa(5, ns_est, cap, elem_bytes, nsm, max_thr_sm, regs_sm, per_sm_smem)

@inline function _select_single_mesh_tpa_dev(P::Integer, ns_est::Integer, cap::Integer, ::Type{T}) where {T}
    T === Float32 || return 1
    nsm, _, two_blk_cap, max_thr_sm, regs_sm, _ = _device_caps()
    return _select_single_mesh_tpa(P, ns_est, cap, sizeof(T), nsm, max_thr_sm, regs_sm,
                                   2 * (two_blk_cap + _COMPACT_FFT_STATIC_HEADROOM))
end
@inline _select_single_mesh_tpa_dev(ns_est::Integer, cap::Integer, ::Type{T}) where {T} =
    _select_single_mesh_tpa_dev(5, ns_est, cap, T)

# Shared `ProlatePiecewiseStencil` LDG.128 LUT evaluators via `shfl_xor_sync(..., 1)`.
@inline function _shfl_pair_recon(a::T, b::T, is0::Bool) where {T}
    pa = shfl_xor_sync(0xffffffff, a, Int32(1))
    pb = shfl_xor_sync(0xffffffff, b, Int32(1))
    return ifelse(is0, a, pa), ifelse(is0, pa, a), ifelse(is0, pb, b), ifelse(is0, b, pb)
end

@inline function _pw_pair_val(tab, tau::T, off::Int32, ::Val{M}) where {T,M}
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    return _pw_eval_val(tab, off + b, v), _pw_eval_val(tab, off + br, vr)
end

@inline function _pw_pair_both(tab, tau::T, off::Int32, ::Val{M}) where {T,M}
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    wa, da = _pw_eval_both(tab, off + b, v, Val(M))
    wb, db = _pw_eval_both(tab, off + br, vr, Val(M))
    return wa, da, wb, -db
end

@inline function _pw_center_val(tab, tau::T, ::Val{M}) where {T,M}
    Mh = Int32(M ÷ 2)
    b, v, _, vr = _pw_sub_bin(tau, Val(M))
    neg = b < Mh
    return _pw_eval_val(tab, ifelse(neg, Mh - b, b - (Mh - Int32(1))), ifelse(neg, vr, v))
end

@inline function _pw_center_both(tab, tau::T, ::Val{M}) where {T,M}
    Mh = Int32(M ÷ 2)
    b, v, _, vr = _pw_sub_bin(tau, Val(M))
    neg = b < Mh
    wc, dc = _pw_eval_both(tab, ifelse(neg, Mh - b, b - (Mh - Int32(1))), ifelse(neg, vr, v), Val(M))
    return wc, ifelse(neg, -dc, dc)
end

@inline function _tpa_weights(s::ProlatePiecewiseStencil{4,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    off = ifelse(is0, Int32(M + 1), Int32(1))
    xa, xb = _pw_pair_val(s.tab, t1, off, Val(M))
    ya, yb = _pw_pair_val(s.tab, t2, off, Val(M))
    za, zb = _pw_pair_val(s.tab, t3, off, Val(M))
    return _shfl_pair_recon(xa, xb, is0), _shfl_pair_recon(ya, yb, is0), _shfl_pair_recon(za, zb, is0)
end

@inline function _tpa_weights(s::ProlatePiecewiseStencil{5,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    Mh = Int32(M ÷ 2)
    off = ifelse(is0, Int32(3) * Mh + Int32(1), Mh + Int32(1))
    xa, xb = _pw_pair_val(s.tab, t1, off, Val(M))
    ya, yb = _pw_pair_val(s.tab, t2, off, Val(M))
    za, zb = _pw_pair_val(s.tab, t3, off, Val(M))
    c_xy = _pw_center_val(s.tab, ifelse(is0, t1, t2), Val(M))
    z2_0 = is0 ? _pw_center_val(s.tab, t3, Val(M)) : zero(T)
    x0, x1, x3, x4 = _shfl_pair_recon(xa, xb, is0)
    y0, y1, y3, y4 = _shfl_pair_recon(ya, yb, is0)
    z0, z1, z3, z4 = _shfl_pair_recon(za, zb, is0)
    c_p = shfl_xor_sync(0xffffffff, c_xy, Int32(1))
    z2_p = shfl_xor_sync(0xffffffff, z2_0, Int32(1))
    return (x0, x1, ifelse(is0, c_xy, c_p), x3, x4),
           (y0, y1, ifelse(is0, c_p, c_xy), y3, y4),
           (z0, z1, ifelse(is0, z2_0, z2_p), z3, z4)
end

@inline function _tpa_weights(s::ProlatePiecewiseStencil{6,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    off01 = ifelse(is0, Int32(2 * M + 1), Int32(M + 1))
    off02 = ifelse(is0, Int32(2 * M + 1), Int32(1))
    xa, xb = _pw_pair_val(s.tab, t1, off01, Val(M))
    ya, yb = _pw_pair_val(s.tab, t2, off01, Val(M))
    ca, cb = _pw_pair_val(s.tab, ifelse(is0, t1, t2), Int32(1), Val(M))
    za, zb = _pw_pair_val(s.tab, t3, off02, Val(M))
    bz, vz, brz, vrz = _pw_sub_bin(t3, Val(M))
    z14 = _pw_eval_val(s.tab, Int32(M + 1) + ifelse(is0, bz, brz), ifelse(is0, vz, vrz))
    x0, x1, x4, x5 = _shfl_pair_recon(xa, xb, is0)
    y0, y1, y4, y5 = _shfl_pair_recon(ya, yb, is0)
    z0, z2, z3, z5 = _shfl_pair_recon(za, zb, is0)
    cpa = shfl_xor_sync(0xffffffff, ca, Int32(1)); cpb = shfl_xor_sync(0xffffffff, cb, Int32(1))
    z14p = shfl_xor_sync(0xffffffff, z14, Int32(1))
    return (x0, x1, ifelse(is0, ca, cpa), ifelse(is0, cb, cpb), x4, x5),
           (y0, y1, ifelse(is0, cpa, ca), ifelse(is0, cpb, cb), y4, y5),
           (z0, ifelse(is0, z14, z14p), z2, z3, ifelse(is0, z14p, z14), z5)
end

@inline function _tpa_weights(s::ProlatePolyStencil{4,T,D,2}, t1::T, t2::T, t3::T, sub::Int32) where {T,D}
    is0 = (sub & Int32(1)) == Int32(0)
    xa, xb = _node_poly_val2_pair(s.c, t1, is0)
    ya, yb = _node_poly_val2_pair(s.c, t2, is0)
    za, zb = _node_poly_val2_pair(s.c, t3, is0)
    return _shfl_pair_recon(xa, xb, is0), _shfl_pair_recon(ya, yb, is0), _shfl_pair_recon(za, zb, is0)
end
@inline _tpa_weights(s, t1::T, t2::T, t3::T, ::Int32) where {T} =
    (_weights_tpa1(s, t1), _weights_tpa1(s, t2), _weights_tpa1(s, t3))

@inline function _tpa_stencil(s::ProlatePiecewiseStencil{4,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    off = ifelse(is0, Int32(M + 1), Int32(1))
    xa, dxa, xb, dxb = _pw_pair_both(s.tab, t1, off, Val(M))
    ya, dya, yb, dyb = _pw_pair_both(s.tab, t2, off, Val(M))
    za, dza, zb, dzb = _pw_pair_both(s.tab, t3, off, Val(M))
    return _shfl_pair_recon(xa, xb, is0), _shfl_pair_recon(dxa, dxb, is0),
           _shfl_pair_recon(ya, yb, is0), _shfl_pair_recon(dya, dyb, is0),
           _shfl_pair_recon(za, zb, is0), _shfl_pair_recon(dza, dzb, is0)
end

@inline function _tpa_stencil(s::ProlatePiecewiseStencil{5,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    Mh = Int32(M ÷ 2)
    off = ifelse(is0, Int32(3) * Mh + Int32(1), Mh + Int32(1))
    xa, dxa, xb, dxb = _pw_pair_both(s.tab, t1, off, Val(M))
    ya, dya, yb, dyb = _pw_pair_both(s.tab, t2, off, Val(M))
    za, dza, zb, dzb = _pw_pair_both(s.tab, t3, off, Val(M))
    c_xy, dc_xy = _pw_center_both(s.tab, ifelse(is0, t1, t2), Val(M))
    z2_0, dz2_0 = is0 ? _pw_center_both(s.tab, t3, Val(M)) : (zero(T), zero(T))
    x0, x1, x3, x4 = _shfl_pair_recon(xa, xb, is0); dx0, dx1, dx3, dx4 = _shfl_pair_recon(dxa, dxb, is0)
    y0, y1, y3, y4 = _shfl_pair_recon(ya, yb, is0); dy0, dy1, dy3, dy4 = _shfl_pair_recon(dya, dyb, is0)
    z0, z1, z3, z4 = _shfl_pair_recon(za, zb, is0); dz0, dz1, dz3, dz4 = _shfl_pair_recon(dza, dzb, is0)
    c_p = shfl_xor_sync(0xffffffff, c_xy, Int32(1)); dc_p = shfl_xor_sync(0xffffffff, dc_xy, Int32(1))
    z2_p = shfl_xor_sync(0xffffffff, z2_0, Int32(1)); dz2_p = shfl_xor_sync(0xffffffff, dz2_0, Int32(1))
    return (x0, x1, ifelse(is0, c_xy, c_p), x3, x4), (dx0, dx1, ifelse(is0, dc_xy, dc_p), dx3, dx4),
           (y0, y1, ifelse(is0, c_p, c_xy), y3, y4), (dy0, dy1, ifelse(is0, dc_p, dc_xy), dy3, dy4),
           (z0, z1, ifelse(is0, z2_0, z2_p), z3, z4), (dz0, dz1, ifelse(is0, dz2_0, dz2_p), dz3, dz4)
end

@inline function _tpa_stencil(s::ProlatePiecewiseStencil{6,T,M}, t1::T, t2::T, t3::T, sub::Int32) where {T,M}
    is0 = (sub & Int32(1)) == Int32(0)
    off01 = ifelse(is0, Int32(2 * M + 1), Int32(M + 1))
    off02 = ifelse(is0, Int32(2 * M + 1), Int32(1))
    xa, dxa, xb, dxb = _pw_pair_both(s.tab, t1, off01, Val(M))
    ya, dya, yb, dyb = _pw_pair_both(s.tab, t2, off01, Val(M))
    ca, dca, cb, dcb = _pw_pair_both(s.tab, ifelse(is0, t1, t2), Int32(1), Val(M))
    za, dza, zb, dzb = _pw_pair_both(s.tab, t3, off02, Val(M))
    bz, vz, brz, vrz = _pw_sub_bin(t3, Val(M))
    z14, dz14_r = _pw_eval_both(s.tab, Int32(M + 1) + ifelse(is0, bz, brz), ifelse(is0, vz, vrz), Val(M))
    dz14 = ifelse(is0, dz14_r, -dz14_r)
    x0, x1, x4, x5 = _shfl_pair_recon(xa, xb, is0); dx0, dx1, dx4, dx5 = _shfl_pair_recon(dxa, dxb, is0)
    y0, y1, y4, y5 = _shfl_pair_recon(ya, yb, is0); dy0, dy1, dy4, dy5 = _shfl_pair_recon(dya, dyb, is0)
    z0, z2, z3, z5 = _shfl_pair_recon(za, zb, is0); dz0, dz2, dz3, dz5 = _shfl_pair_recon(dza, dzb, is0)
    cpa = shfl_xor_sync(0xffffffff, ca, Int32(1)); dcpa = shfl_xor_sync(0xffffffff, dca, Int32(1))
    cpb = shfl_xor_sync(0xffffffff, cb, Int32(1)); dcpb = shfl_xor_sync(0xffffffff, dcb, Int32(1))
    z14p = shfl_xor_sync(0xffffffff, z14, Int32(1)); dz14p = shfl_xor_sync(0xffffffff, dz14, Int32(1))
    return (x0, x1, ifelse(is0, ca, cpa), ifelse(is0, cb, cpb), x4, x5),
           (dx0, dx1, ifelse(is0, dca, dcpa), ifelse(is0, dcb, dcpb), dx4, dx5),
           (y0, y1, ifelse(is0, cpa, ca), ifelse(is0, cpb, cb), y4, y5),
           (dy0, dy1, ifelse(is0, dcpa, dca), ifelse(is0, dcpb, dcb), dy4, dy5),
           (z0, ifelse(is0, z14, z14p), z2, z3, ifelse(is0, z14p, z14), z5),
           (dz0, ifelse(is0, dz14, dz14p), dz2, dz3, ifelse(is0, dz14p, dz14), dz5)
end

@inline function _tpa_stencil(s::ProlatePolyStencil{4,T,D,2}, t1::T, t2::T, t3::T, sub::Int32) where {T,D}
    is0 = (sub & Int32(1)) == Int32(0)
    xa, dxa, xb, dxb = _node_poly_pair2(s.c, t1, is0)
    ya, dya, yb, dyb = _node_poly_pair2(s.c, t2, is0)
    za, dza, zb, dzb = _node_poly_pair2(s.c, t3, is0)
    return _shfl_pair_recon(xa, xb, is0), _shfl_pair_recon(dxa, dxb, is0),
           _shfl_pair_recon(ya, yb, is0), _shfl_pair_recon(dya, dyb, is0),
           _shfl_pair_recon(za, zb, is0), _shfl_pair_recon(dza, dzb, is0)
end
@inline function _tpa_stencil(s, t1::T, t2::T, t3::T, ::Int32) where {T}
    w1, dw1 = _stencil_tpa1(s, t1); w2, dw2 = _stencil_tpa1(s, t2); w3, dw3 = _stencil_tpa1(s, t3)
    return w1, dw1, w2, dw2, w3, dw3
end
