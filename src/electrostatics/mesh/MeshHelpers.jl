# ==============================================================================
#   v1.5 Mesh Helpers: Dynamic SMEM, Bank-Conflict Padding, cp.async.8B,
#   TriclinicBox3 Mesh Transforms, inv_L Hoist, & Zero-VRAM NegatedTable
# ==============================================================================
# Included right after `Common.jl` so every single-mesh, dual-mesh, TriMesh,
# MultipoleMesh, FieldGather, and BCC spread/gather file shares one zero-overhead
# implementation while staying strictly <= 700 LOC per file.

# -------------------------
# Zero-VRAM NegatedTable{A} wrapper (unlocks Rank-2 TriMesh Val(3) CompactFFT)
# -------------------------
struct NegatedTable{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    a::A
end
Base.size(n::NegatedTable) = size(n.a)
Base.IndexStyle(::Type{NegatedTable{T,N,A}}) where {T,N,A} = Base.IndexStyle(A)
Base.@propagate_inbounds Base.getindex(n::NegatedTable, i::Int) = -n.a[i]
Base.@propagate_inbounds Base.getindex(n::NegatedTable, i::Int32) = -n.a[i]
Base.@propagate_inbounds Base.getindex(n::NegatedTable{T,2}, i::Int, j::Int) where {T} = -n.a[i, j]
Base.@propagate_inbounds Base.getindex(n::NegatedTable{T,2}, i::Int32, j::Int32) where {T} = -n.a[i, j]
_SIAdapt.adapt_structure(to, n::NegatedTable) = NegatedTable(_SIAdapt.adapt(to, n.a))
@inline _const_ro(n::NegatedTable) = NegatedTable(_const_ro(n.a))

# -------------------------
# Dynamic SMEM Tiering (up to 4096 F32 / 2048 F64 = 16 KiB) & Widened TPA2 Gate
# -------------------------
const MESH_DYN_MIN_CAP_F32 = 1024       # 4.0 KiB Float32 (zero occupancy loss, avoids small-mesh SMEM fallback)
const MESH_DYN_MIN_CAP_F64 = 512        # 4.0 KiB Float64
const MESH_DYN_MAX_CAP_F32 = 4096       # 16.0 KiB Float32 (up to 16³ voxels; kills 64³ Spread cliff)
const MESH_DYN_MAX_CAP_F64 = 2048       # 16.0 KiB Float64
const MESH_DYN_DUAL2_MAX_CAP_F32 = 2048 # 2 × 8 KiB = 16 KiB for 2-tile Dual / TriMesh
const MESH_DYN_DUAL2_MAX_CAP_F64 = 1024 # 2 × 8 KiB = 16 KiB for 2-tile Dual F64

# Runtime A/B toggle for the widened hardware-general TPA2 wave-underfill gate
# (reverted to false after empirical RTX 3090 A/B gate showed -9.5% on concurrent DHFR).
const _MESH_WIDENED_TPA2 = Ref(false)

@inline _cap_i32(::Val{CAP}) where {CAP} = Int32(CAP)
@inline _cap_i32(cap::Int32) = cap

@inline _align_cap_elems(::Type{T}, cap::Integer) where {T} =
    sizeof(T) == 4 ? ((Int(cap) + 3) & ~3) : ((Int(cap) + 1) & ~1)

@inline _mesh_tile_shmem_bytes(::Type{T}, cap::Integer, ntiles::Integer=1) where {T} =
    Int(ntiles) * _align_cap_elems(T, cap) * sizeof(T)

@inline _mesh_max_dyn_cap_int(::Type{Float32}, ::Integer=5) = MESH_DYN_MAX_CAP_F32
@inline _mesh_max_dyn_cap_int(::Type{Float64}, ::Integer=5) = MESH_DYN_MAX_CAP_F64

# Continuous 64-element-quantized dynamic SMEM tile capacity (100% hardware-general).
@inline function _mesh_dyn_cap(P::Integer, ::Type{T}, N::Integer,
                               K1::Integer, K2::Integer, K3::Integer,
                               nvox_act::Union{Nothing,Float64}=nothing;
                               max_cap::Integer=_mesh_max_dyn_cap_int(T, P)) where {T<:AbstractFloat}
    min_cap = T === Float32 ? MESH_DYN_MIN_CAP_F32 : MESH_DYN_MIN_CAP_F64
    raw = if nvox_act !== nothing
        # 1.22x headroom covers 95th-percentile -> max tail plus odd/cp.async stride padding.
        ceil(Int, 1.22 * nvox_act)
    else
        side = cbrt(64.0 * Float64(K1) * Float64(K2) * Float64(K3) / Float64(max(N, 1))) + Float64(P - 1)
        ceil(Int, 1.85 * side * side * side)
    end
    q = ((raw + 63) & ~63)
    return clamp(q, min_cap, Int(max_cap))
end

# Widened hardware-general TPA2/TPA4 selector: promotes 64-thr -> 128-thr TPA2 whenever
# 64-thr launch underfills half the chip (`ns_est * 64 < nsm * (max_thr_sm ÷ 2)`) AND
# TPA2 sustains >= 2 active blocks/SM (registers + SMEM).
@inline function _select_mesh_tpa_v15(P::Integer, ns_est::Integer, cap::Integer, elem_bytes::Integer,
                                      nsm::Integer, max_thr_sm::Integer, regs_sm::Integer,
                                      per_sm_smem::Integer;
                                      widened::Bool=_MESH_WIDENED_TPA2[],
                                      ntiles::Integer=1)
    (elem_bytes > 4 || ns_est <= 0) && return 1
    smem_blk = Int(ntiles) * Int(elem_bytes) * Int(cap) + 512
    if P == 4 && ntiles == 1 && ns_est <= Int(nsm)
        max_b4 = min(Int(max_thr_sm) ÷ 256, Int(regs_sm) ÷ (256 * 48), max(1, Int(per_sm_smem) ÷ smem_blk))
        max_b4 >= 2 && return 4
    end
    if !widened
        return ns_est <= 2 * Int(nsm) ? 2 : 1
    end
    bps_tpa2 = min(Int(max_thr_sm) ÷ 128, Int(regs_sm) ÷ (128 * 64), Int(per_sm_smem) ÷ smem_blk)
    (ns_est <= 2 * Int(nsm) && bps_tpa2 >= 1) && return 2
    if Int(ns_est) * 64 < Int(nsm) * (Int(max_thr_sm) ÷ 2) && bps_tpa2 >= 2
        return 2
    end
    return 1
end

@inline function _select_mesh_tpa_v15_dev(P::Integer, ns_est::Integer, cap::Integer, ::Type{T};
                                          ntiles::Integer=1) where {T}
    T === Float32 || return 1
    nsm, _, two_blk_cap, max_thr_sm, regs_sm, _ = _device_caps()
    per_sm = 2 * (two_blk_cap + _COMPACT_FFT_STATIC_HEADROOM)
    return _select_mesh_tpa_v15(P, ns_est, cap, sizeof(T), nsm, max_thr_sm, regs_sm, per_sm; ntiles)
end

# Dynamic 2-tile vs sequential SMEM selector for Dual-Mesh and Rank-2 TriMesh.
@inline function _dual_mode_cap_v15(P::Integer, ::Type{T}, N::Integer,
                                    K1::Integer, K2::Integer, K3::Integer,
                                    nvox_act::Union{Nothing,Float64}=nothing,
                                    two_blk_cap_bytes::Integer=48 * 1024;
                                    allow_two_tile::Bool=(P == 4 || P == 5)) where {T<:AbstractFloat}
    cap = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
    max2 = T === Float32 ? MESH_DYN_DUAL2_MAX_CAP_F32 : MESH_DYN_DUAL2_MAX_CAP_F64
    if allow_two_tile && cap <= max2 && (_mesh_tile_shmem_bytes(T, cap, 2) + 512 <= Int(two_blk_cap_bytes))
        return :two_tile, cap
    end
    return :seq_tpa2, cap
end

@inline function _dual_mode_cap_v15_dev(P::Integer, ::Type{T}, N::Integer,
                                        K1::Integer, K2::Integer, K3::Integer,
                                        nvox_act::Union{Nothing,Float64}=nothing;
                                        allow_two_tile::Bool=(P == 4 || P == 5)) where {T<:AbstractFloat}
    _, _, two_blk_cap, _, _, _ = _device_caps()
    return _dual_mode_cap_v15(P, T, N, K1, K2, K3, nvox_act, two_blk_cap; allow_two_tile)
end

# Polymorphic SMEM tile allocators:
# - `cap::Int32` -> 16B-aligned `CuDynamicSharedArray` (1 JIT specialization, scales up to 16 KiB)
# - `cap::Val{CAP}` -> legacy `CuStaticSharedArray` (keeps direct `@cuda` tests 100% compatible)
@inline _mesh_smem_tile(::Type{ElemT}, cap::Int32) where {ElemT} =
    @inbounds CuDynamicSharedArray(ElemT, Int(cap), 0)
@inline _mesh_smem_tile(::Type{ElemT}, ::Val{CAP}) where {ElemT,CAP} =
    CuStaticSharedArray(ElemT, CAP)

@inline function _mesh_smem_2tiles(::Type{ElemT}, cap::Int32) where {ElemT}
    stride_b = _align_cap_elems(ElemT, cap) * sizeof(ElemT)
    return (@inbounds CuDynamicSharedArray(ElemT, Int(cap), 0)),
           (@inbounds CuDynamicSharedArray(ElemT, Int(cap), stride_b))
end
@inline _mesh_smem_2tiles(::Type{ElemT}, ::Val{CAP}) where {ElemT,CAP} =
    (CuStaticSharedArray(ElemT, CAP), CuStaticSharedArray(ElemT, CAP))

const _MESH_DYN_SMEM_OPTIN = Dict{Tuple{UInt,Int},Bool}()
@inline function _configure_mesh_smem!(k, shmem::Int)
    _configure_mesh_smem!(k)
    if shmem > 48_000
        key = (UInt(k.fun.handle), shmem)
        if !haskey(_MESH_DYN_SMEM_OPTIN, key)
            CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
            _MESH_DYN_SMEM_OPTIN[key] = true
        end
    end
    return nothing
end

# Spread SMEM bank-conflict stride padding (`nx_s = nx | 1` when fitting cap & K1):
# odd x-stride breaks 4/8/16-way bank conflicts during SMEM atomic writes; padding column
# stays zero and is skipped automatically by `raw != z_tile` during `_smem_flush_tile!`.
@inline function _spread_pad_x(nx::Int32, ny::Int32, nz::Int32, K1::Int32, cap::Int32)
    nx_odd = nx | Int32(1)
    pad = (nx_odd != nx) & (nx_odd <= K1) & (Int64(nx_odd) * Int64(ny) * Int64(nz) <= Int64(cap))
    nx_s = ifelse(pad, nx_odd, nx)
    nxy_s = nx_s * ny
    return nx_s, nxy_s, nxy_s * nz
end

# -------------------------
# `cp.async.ca.shared.global` 8B Gather Tile Preload (with bank-conflict stride padding)
# -------------------------
const _CPASYNC_CAPS_CACHE = Dict{Int,Bool}()
function _device_supports_cpasync()
    CUDA.functional() || return false
    dev = CUDA.device()
    return get!(_CPASYNC_CAPS_CACHE, Int(CUDA.deviceid(dev))) do; CUDA.capability(dev) >= v"8.0"; end
end

struct CpAsyncGrid{V}; g::V; end
Base.eltype(::Type{CpAsyncGrid{V}}) where {V} = eltype(V)
Base.eltype(x::CpAsyncGrid) = eltype(x.g)
_SIAdapt.adapt_structure(to, x::CpAsyncGrid) = CpAsyncGrid(_SIAdapt.adapt(to, x.g))
@inline _const_ro(x::CpAsyncGrid) = x
@inline _unwrap_grid_raw(x::CpAsyncGrid) = x.g
@inline _unwrap_grid_raw(x) = x
@inline _grid_cpasync_val(::CpAsyncGrid) = Val(true)
@inline _grid_cpasync_val(::Any) = Val(false)
@inline _maybe_cpasync_grid(grid, K1::Integer) =
    (eltype(grid) === Float32 && iseven(Int(K1)) && _device_supports_cpasync()) ? CpAsyncGrid(grid) : grid

let (p3, p1) = VERSION >= v"1.12-" ? ("ptr addrspace(3)", "ptr addrspace(1)") : ("i8 addrspace(3)*", "i8 addrspace(1)*")
    ir = """
    define void @entry($p3 %dst, $p1 %src) #0 {
        %sh = ptrtoint $p3 %dst to i32
        %gl = ptrtoint $p1 %src to i64
        call void asm sideeffect "cp.async.ca.shared.global [\$0], [\$1], 8;", "r,l,~{memory}"(i32 %sh, i64 %gl)
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """
    @eval @inline function _cp_async_8b!(dst::Core.LLVMPtr{Float32,3}, src::Core.LLVMPtr{Float32,1})
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Core.LLVMPtr{Float32,3},Core.LLVMPtr{Float32,1}}, dst, src)
        return nothing
    end
end

@inline function _cp_async_wait_all!()
    Base.llvmcall(("""
    define void @entry() #0 {
        call void asm sideeffect "cp.async.wait_all;", "~{memory}"()
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{})
    return nothing
end

@inline _bcc_smem_f32_view(raw::CuDeviceVector{UInt64,3}, byte_off::Int, len::Int) =
    CUDA.CuDeviceArray{Float32,1,3}(reinterpret(Core.LLVMPtr{Float32,3}, pointer(raw) + byte_off), (len,))

@inline _gather_smem_tile_alloc(::Type{T}, cap::Int32, ::Val{CPASYNC}) where {T,CPASYNC} =
    @inbounds CuDynamicSharedArray(T, Int(cap), 0)
@inline _gather_smem_tile_alloc(::Type{Float32}, ::Val{CAP}, ::Val{true}) where {CAP} =
    _bcc_smem_f32_view(CuStaticSharedArray(UInt64, cld(CAP, 2)), 0, CAP)
@inline _gather_smem_tile_alloc(::Type{T}, ::Val{CAP}, ::Val{CPASYNC}) where {T,CAP,CPASYNC} =
    CuStaticSharedArray(T, CAP)

@inline function _bcc_alloc_2tiles(::Type{T}, cap::Int32, ::Val{CPASYNC}) where {T,CPASYNC}
    stride_b = _align_cap_elems(T, cap) * sizeof(T)
    return (@inbounds CuDynamicSharedArray(T, Int(cap), 0)),
           (@inbounds CuDynamicSharedArray(T, Int(cap), stride_b))
end
@inline function _bcc_alloc_2tiles(::Type{Float32}, ::Val{CAP}, ::Val{true}) where {CAP}
    half_u64 = cld(CAP, 2); raw = CuStaticSharedArray(UInt64, half_u64 * 2)
    return _bcc_smem_f32_view(raw, 0, CAP), _bcc_smem_f32_view(raw, half_u64 * 8, CAP)
end
@inline _bcc_alloc_2tiles(::Type{T}, ::Val{CAP}, ::Val{CPASYNC}) where {T,CAP,CPASYNC} =
    (CuStaticSharedArray(T, CAP), CuStaticSharedArray(T, CAP))

# 8B async tile loader supporting optional bank-conflict-breaking row stride `nxp_s >= nxp`
# (`nx_s = 2 * nxp_s ≡ 2 (mod 4)` keeps 8B alignment while breaking 4/8/16-way conflicts).
@inline function _smem_load_tile_cpasync!(tile::CuDeviceVector{Float32,3}, grid_raw::CuDeviceVector{Float32,1},
                                          grid_off::Int32, ox_even::Int32, oy::Int32, oz::Int32,
                                          nxp::Int32, nxp_s::Int32, ny::Int32, nz::Int32,
                                          K1::Int32, K2::Int32, K3::Int32,
                                          k1k2::Int32, tid0::Int32, ::Val{THREADS}) where {THREADS}
    nxpy = nxp * ny; npairs = nxpy * nz; step = Int32(THREADS)
    px, ty, tz, spx, sty, stz = _init_tile_cursor(tid0, step, nxp, nxpy)
    k = tid0
    while k < npairs
        ix = ox_even + (px << Int32(1)); ix = ifelse(ix >= K1, ix - K1, ix)
        iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
        iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
        dst_pair = px + nxp_s * (ty + ny * tz)
        _cp_async_8b!(pointer(tile, (dst_pair << Int32(1)) + Int32(1)),
                      pointer(grid_raw, grid_off + ix + K1 * iy + k1k2 * iz + Int32(1)))
        k += step; px, ty, tz = _step_tile_cursor(px, ty, tz, spx, sty, stz, nxp, ny)
    end
    return nothing
end
@inline _smem_load_tile_cpasync!(tile::CuDeviceVector{Float32,3}, grid_raw::CuDeviceVector{Float32,1},
                                 grid_off::Int32, ox_even::Int32, oy::Int32, oz::Int32,
                                 nxp::Int32, ny::Int32, nz::Int32, K1::Int32, K2::Int32, K3::Int32,
                                 k1k2::Int32, tid0::Int32, ::Val{THREADS}) where {THREADS} =
    _smem_load_tile_cpasync!(tile, grid_raw, grid_off, ox_even, oy, oz, nxp, nxp, ny, nz,
                             K1, K2, K3, k1k2, tid0, Val(THREADS))

# Pure geometry helper for `cp.async.8B` gather tile padding (unit-testable on CPU).
@inline function _cpasync_gather_dims(nx::Int32, ny::Int32, nz::Int32, ox::Int32, K1::Int32, cap::Int32)
    x_odd = ox & Int32(1)
    ox_even = ox - x_odd
    nxp = (nx + x_odd + Int32(1)) >> Int32(1)
    nx_al = nxp << Int32(1)
    fits_base = (nx_al <= K1) & (Int64(nx_al) * Int64(ny) * Int64(nz) <= Int64(cap))
    # Pad `nx_al` by +2 (`nxp_s = nxp + 1`) when `nx_al ≡ 0 (mod 4)` and padded tile fits cap.
    want_pad = fits_base & ((nx_al & Int32(2)) == Int32(0)) &
               (Int64(nx_al + Int32(2)) * Int64(ny) * Int64(nz) <= Int64(cap))
    nxp_s = ifelse(want_pad, nxp + Int32(1), nxp)
    nx_s = nxp_s << Int32(1)
    return fits_base, x_odd, ox_even, nxp, nxp_s, nx_s
end

# Shared SMEM gather tile preloader (polymorphic `cap::Int32` or `Val{CAP}`) with `cp.async.8B`
# bank-conflict stride padding.
@inline function _smem_preload_gather_tile!(tile, grid_raw, grid_ro, ref1::Int32, ref2::Int32, ref3::Int32,
                                            dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                            nx::Int32, ny::Int32, nz::Int32, nvox64::Int64,
                                            K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                            tid0::Int32, ::Val{THREADS}, cap, ::Val{CPASYNC}) where {THREADS,CPASYNC}
    cap_i32 = _cap_i32(cap)
    if CPASYNC && (eltype(tile) === Float32) && ((K1 & Int32(1)) == Int32(0)) && (grid_raw isa CuDeviceVector{Float32,1})
        ox = _wrap_node(ref1 + dmin1, K1)
        fits_cp, x_odd, ox_even, nxp, nxp_s, nx_s = _cpasync_gather_dims(nx, ny, nz, ox, K1, cap_i32)
        if fits_cp & (ny <= K2) & (nz <= K3)
            _smem_load_tile_cpasync!(tile, grid_raw, Int32(0), ox_even, _wrap_node(ref2 + dmin2, K2),
                                     _wrap_node(ref3 + dmin3, K3), nxp, nxp_s, ny, nz,
                                     K1, K2, K3, k1k2, tid0, Val(THREADS))
            return true, true, x_odd, nx_s, nx_s * ny
        end
    end
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)); nxy = nx * ny
    use_smem && _smem_load_tile!(tile, grid_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                                 nx, ny, nz, nxy, unsafe_trunc(Int32, nvox64), K1, K2, K3, k1k2, tid0, Val(THREADS))
    return use_smem, false, Int32(0), nx, nxy
end

# -------------------------
# Box Geometry Abstraction: Host-Hoisted `_OrthoBoxInv`, Warp-Hoisted `inv_L`, & `TriclinicBox3`
# -------------------------
# Eliminates all per-thread FP64 divisions on `:mixed` fallback coord paths and adds
# zero-overhead `TriclinicBox3` + 12-element device `geom_triclinic` mesh support.
struct _OrthoBoxInv{Tr<:AbstractFloat,T<:AbstractFloat}
    Lx::Tr; Ly::Tr; Lz::Tr
    inv_Lx_r::Tr; inv_Ly_r::Tr; inv_Lz_r::Tr
    inv_Lx::T; inv_Ly::T; inv_Lz::T
end

struct _TriclinicGeomVec{A<:AbstractVector}
    g::A
end
_SIAdapt.adapt_structure(to, v::_TriclinicGeomVec) = _TriclinicGeomVec(_SIAdapt.adapt(to, v.g))
@inline _const_ro(v::_TriclinicGeomVec) = _TriclinicGeomVec(_const_ro(v.g))
@inline Base.length(v::_TriclinicGeomVec) = length(v.g)

@inline _is_triclinic_mesh_box(::Definitions.TriclinicBox3) = true
@inline _is_triclinic_mesh_box(::_TriclinicGeomVec) = true
@inline _is_triclinic_mesh_box(v::AbstractVector) = length(v) >= 12
@inline _is_triclinic_mesh_box(::Any) = false

# Host-side box preparation before `@cuda`:
# - Orthorhombic tuple -> `_OrthoBoxInv{Tr,T}` (precomputed inverses, 0 GPU divisions)
# - `TriclinicBox3` -> `TriclinicBox3{Tr}` (precomputed inverses, 0 GPU divisions)
# - 12-elem device `geom` -> `_TriclinicGeomVec` (compile-time triclinic dispatch, 0 GPU divisions)
# - 3-elem device `geom` -> passed directly (100% orthorhombic codegen, warp-lane-0 inv_L hoist)
@inline function _prep_mesh_box(box::NTuple{3,<:Real}, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    Lx = Tr(box[1]); Ly = Tr(box[2]); Lz = Tr(box[3])
    ix = one(Tr) / Lx; iy = one(Tr) / Ly; iz = one(Tr) / Lz
    return _OrthoBoxInv{Tr,T}(Lx, Ly, Lz, ix, iy, iz, T(ix), T(iy), T(iz))
end
@inline _prep_mesh_box(b::_OrthoBoxInv{Tr,T}, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat} = b
@inline _prep_mesh_box(b::_OrthoBoxInv, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat} =
    _prep_mesh_box((b.Lx, b.Ly, b.Lz), Tr, T)
@inline _prep_mesh_box(b::Definitions.TriclinicBox3, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat} =
    Definitions.triclinic_box_from_geom(b, Tr)
@inline _prep_mesh_box(v::_TriclinicGeomVec, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat} = v
@inline function _prep_mesh_box(g::AbstractVector, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    return length(g) >= 12 ? _TriclinicGeomVec(g) : g
end

@inline _mesh_box_lengths(b::_OrthoBoxInv) = (b.Lx, b.Ly, b.Lz)
@inline _mesh_box_lengths(b::Definitions.TriclinicBox3) = (b.ax, b.by, b.cz)
@inline _mesh_box_lengths(v::_TriclinicGeomVec) = (@inbounds (v.g[1], v.g[2], v.g[3]))
@inline _mesh_box_lengths(box) = Definitions.box_lengths(box, Val(3))

@inline _load_triclinic_mesh_box(b::Definitions.TriclinicBox3, ::Type{R}) where {R<:AbstractFloat} =
    Definitions.triclinic_box_from_geom(b, R)
@inline _load_triclinic_mesh_box(v::_TriclinicGeomVec, ::Type{R}) where {R<:AbstractFloat} =
    Definitions.triclinic_box_from_geom(v.g, R)

# Fast box-inverse loader:
# - `_OrthoBoxInv` / `TriclinicBox3` / `_TriclinicGeomVec`: 0 divisions!
# - Dynamic 3-element `CuDeviceVector` in `:mixed` (`Tr === Float64`): lane-0 computes 3 divisions
#   and broadcasts via `shfl_sync` (32× fewer FP64 divisions per warp).
@inline function _mesh_box_inv(b::_OrthoBoxInv{Tr,T}, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    return b.inv_Lx_r, b.inv_Ly_r, b.inv_Lz_r, b.inv_Lx, b.inv_Ly, b.inv_Lz
end
@inline function _mesh_box_inv(b::_OrthoBoxInv, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    ix = Tr(b.inv_Lx_r); iy = Tr(b.inv_Ly_r); iz = Tr(b.inv_Lz_r)
    return ix, iy, iz, T(ix), T(iy), T(iz)
end
@inline function _mesh_box_inv(b::Definitions.TriclinicBox3, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    ix = Tr(b.inv_ax); iy = Tr(b.inv_by); iz = Tr(b.inv_cz)
    return ix, iy, iz, T(ix), T(iy), T(iz)
end
@inline function _mesh_box_inv(v::_TriclinicGeomVec, ::Type{Tr}, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    @inbounds begin
        ix = Tr(v.g[7]); iy = Tr(v.g[8]); iz = Tr(v.g[9])
    end
    return ix, iy, iz, T(ix), T(iy), T(iz)
end

@inline function _mesh_box_inv_warp(box, ::Type{Tr}, ::Type{T}, lane::Int32) where {Tr<:AbstractFloat,T<:AbstractFloat}
    if box isa _OrthoBoxInv || box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
        return _mesh_box_inv(box, Tr, T)
    end
    if Tr === Float64 && box isa CuDeviceVector
        ix = 0.0; iy = 0.0; iz = 0.0
        if lane == Int32(0)
            @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
            ix = 1.0 / Float64(Lx_b); iy = 1.0 / Float64(Ly_b); iz = 1.0 / Float64(Lz_b)
        end
        ix = shfl_sync(0xffffffff, ix, Int32(1))
        iy = shfl_sync(0xffffffff, iy, Int32(1))
        iz = shfl_sync(0xffffffff, iz, Int32(1))
        return ix, iy, iz, T(ix), T(iy), T(iz)
    end
    return _mesh_box_inv(box, Tr, T)
end

# Fractional coordinate -> `(base_node, local_offset)` for any stencil type.
@inline function _frac_to_cell(s::Union{ProlatePiecewiseStencil{P,T},ProlatePolyStencil{P,T}},
                               fr::Tr, K::Int32, ::Type{T}) where {P,T,Tr}
    fr -= floor(fr)
    u = Tr === T ? (fr * T(K)) : (T(fr) * T(K))
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    if iseven(P)
        fl = floor(u)
        return _wrap_node(unsafe_trunc(Int32, fl) - Int32(P ÷ 2 - 1), K), (u - fl) - T(0.5)
    else
        fl = floor(u + T(0.5))
        return _wrap_node(unsafe_trunc(Int32, fl) - Int32((P - 1) ÷ 2), K), u - fl
    end
end
@inline function _frac_to_cell(s, fr::Tr, K::Int32, ::Type{T}) where {Tr,T}
    fr -= floor(fr)
    u = Tr === T ? (fr * T(K)) : (T(fr) * T(K))
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    return _wrap_node(_window_base(s, u), K), u
end

# Unified 3-axis Cartesian -> grid cell helper:
# - Orthorhombic: zero overhead vs `_grid_cell_mixed`
# - Triclinic (`TriclinicBox3` or `_TriclinicGeomVec`): exact `s = H^{-T} r` in precision `Tr`
@inline function _mesh_xyz_cells(stencil, xi::Tr, yi::Tr, zi::Tr,
                                 box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                 K1::Int32, K2::Int32, K3::Int32, ::Type{T}) where {Tr,T}
    if box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
        tb = _load_triclinic_mesh_box(box, Tr)
        s1, s2, s3 = Definitions.cart_to_frac(tb, xi, yi, zi)
        b1, t1 = _frac_to_cell(stencil, s1, K1, T)
        b2, t2 = _frac_to_cell(stencil, s2, K2, T)
        b3, t3 = _frac_to_cell(stencil, s3, K3, T)
        return b1, t1, b2, t2, b3, t3
    end
    b1, t1 = _grid_cell_mixed(stencil, xi, inv_Lx_r, K1, T)
    b2, t2 = _grid_cell_mixed(stencil, yi, inv_Ly_r, K2, T)
    b3, t3 = _grid_cell_mixed(stencil, zi, inv_Lz_r, K3, T)
    return b1, t1, b2, t2, b3, t3
end

# Unified 3-axis Cartesian -> grid coordinate `u ∈ [0, K)` for global line kernels.
@inline function _mesh_xyz_grid_u(xi::Tr, yi::Tr, zi::Tr,
                                  box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                  K1::Int32, K2::Int32, K3::Int32, ::Type{T}) where {Tr,T}
    if box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
        tb = _load_triclinic_mesh_box(box, Tr)
        s1, s2, s3 = Definitions.cart_to_frac(tb, xi, yi, zi)
        s1 -= floor(s1); s2 -= floor(s2); s3 -= floor(s3)
        u1 = Tr === T ? (s1 * T(K1)) : (T(s1) * T(K1))
        u2 = Tr === T ? (s2 * T(K2)) : (T(s2) * T(K2))
        u3 = Tr === T ? (s3 * T(K3)) : (T(s3) * T(K3))
        u1 = isfinite(u1) ? (u1 >= T(K1) ? u1 - T(K1) : u1) : zero(T)
        u2 = isfinite(u2) ? (u2 >= T(K2) ? u2 - T(K2) : u2) : zero(T)
        u3 = isfinite(u3) ? (u3 >= T(K3) ? u3 - T(K3) : u3) : zero(T)
        return u1, u2, u3
    end
    return _grid_coord_mixed(xi, inv_Lx_r, K1, T),
           _grid_coord_mixed(yi, inv_Ly_r, K2, T),
           _grid_coord_mixed(zi, inv_Lz_r, K3, T)
end

# Transform fractional grid gradient `(gx, gy, gz)` (where `g_d = ∂/∂u_d`, scaled by any scalar)
# to Cartesian components via `H^{-1} (K .* g)` (exact transpose of `s = H^{-T} r`):
# - Orthorhombic: `(K1 * inv_Lx * gx, K2 * inv_Ly * gy, K3 * inv_Lz * gz)` (zero overhead!)
# - Triclinic: `cx = inv_ax * gs1; cy = u21 * gs1 + inv_by * gs2; cz = u31 * gs1 + u32 * gs2 + inv_cz * gs3`
@inline function _mesh_grad_to_cart(gx::T, gy::T, gz::T, K1::Int32, K2::Int32, K3::Int32,
                                    box, inv_Lx::T, inv_Ly::T, inv_Lz::T) where {T}
    gs1 = T(K1) * gx
    gs2 = T(K2) * gy
    gs3 = T(K3) * gz
    if box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
        tb = _load_triclinic_mesh_box(box, T)
        cx = tb.inv_ax * gs1
        cy = muladd(tb.u21, gs1, tb.inv_by * gs2)
        cz = muladd(tb.u31, gs1, muladd(tb.u32, gs2, tb.inv_cz * gs3))
        return cx, cy, cz
    end
    return inv_Lx * gs1, inv_Ly * gs2, inv_Lz * gs3
end

# Triclinic-aware centroid reference picker (falls back to orthorhombic `_smem_ref_or_pick`).
@inline function _smem_ref_or_pick_box(bc::Nothing, b1::Int32, b2::Int32, b3::Int32,
                                       pred::Bool, box, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil, S_id::Int32,
                                       lane::Int32, warp_id::Int32, ::Val{NWARPS}) where {T,NWARPS}
    return _smem_pick_ref(b1, b2, b3, pred, lane, warp_id, Val(NWARPS))
end

@inline function _smem_ref_or_pick_box(bc::Tuple, b1::Int32, b2::Int32, b3::Int32,
                                       pred::Bool, box, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil, S_id::Int32,
                                       lane::Int32, warp_id::Int32, ::Val{NWARPS}) where {T,NWARPS}
    if box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
        bc1 = _const_ro(bc[1]); bc2 = _const_ro(bc[2]); bc3 = _const_ro(bc[3])
        @inbounds begin
            cx = T(bc1[S_id]); cy = T(bc2[S_id]); cz = T(bc3[S_id])
        end
        isfinite(cx) || return Int32(-1), Int32(-1), Int32(-1)
        ref1, _, ref2, _, ref3, _ = _mesh_xyz_cells(stencil, cx, cy, cz, box, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, T)
        return ref1, ref2, ref3
    end
    return _smem_ref_or_pick(bc, b1, b2, b3, pred, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, lane, warp_id, Val(NWARPS))
end

# Host-side box tuple / triclinic conversion for `_resolve_actual_nvox`.
@inline _host_box_lengths(b::NTuple{3,<:Real}) = (Float64(b[1]), Float64(b[2]), Float64(b[3]))
@inline _host_box_lengths(b::Definitions.TriclinicBox3) = (Float64(b.ax), Float64(b.by), Float64(b.cz))
@inline _host_box_lengths(b::AbstractVector) = (Float64(b[1]), Float64(b[2]), Float64(b[3]))
