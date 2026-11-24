# =========================
#   Device-Resident ELL Workspace: Types, Constants, Setup & Boundary Queries
# =========================
# Experimental fixed-cell ELL pipeline. Owns its list and scratch; the ordinary
# SimulationState path is unchanged until the graph/trajectory validation gate.
# Only device_neighbor_status performs a device-to-host transfer.

const DN_REQUEST = 1
const DN_VALID = 2
const DN_ERROR = 3
const DN_STEP = 4
const DN_LAST_BUILD = 5
const DN_INTERVAL = 6
const DN_CHECKS = 7
const DN_BUILDS = 8
const DN_REQUIRED = 9
const DN_REASON = 10 # bit mask for the currently requested build
const DN_ATTEMPTS = 11
const DN_DISPLACEMENT_BUILDS = 12
const DN_AGE_BUILDS = 13
const DN_INVALID_BUILDS = 14
const DN_SORT_BUILDS = 15 # overlapping subset, not a new policy trigger
const DN_OVERLAP_BUILDS = 16 # displacement and age were both satisfied
const DN_LAST_CANDIDATES = 17
const DN_TOTAL_CANDIDATES = 18
const DN_LAST_ACCEPTED = 19
const DN_TOTAL_ACCEPTED = 20
const DN_MAX_ROW = 21
const DN_DIAGNOSTICS = 22
const DN_SECTION = 23 # step section whose rebuild ran last (steps with several list checks; capacity recovery)
const DN_REASON_INVALID = 1
const DN_REASON_DISPLACEMENT = 2
const DN_REASON_AGE = 4
const DN_REASON_SORT = 8
const DN_CAPACITY_ERROR = 1
const DN_COORDINATE_ERROR = 2
const DN_FEATURE_ERROR = 3 # a device-engine feature check (e.g. FENE domain); the feature's boundary hook throws the details

mutable struct DeviceNeighborWorkspace{T,D}   # mutable: the box and cell-scan scratch follow box changes
    list::NeighborMatrix{T}
    box::NTuple{D,T}            # host copy of the box (decisions at host boundaries)
    geom::CuArray{T,1}          # device box lengths, read by captured kernels
    state::CuArray{Int64,1}
    displacement::CuArray{T,1}
    capacity::CuArray{Int32,1}
    scan_values::Vector{CuArray{Int32,1}}
    scan_totals::Vector{CuArray{Int32,1}}
    candidates::CuArray{Int64,1}
    statistics_partial::CuArray{Int64,2}
    row_threads::Int
    diagnostics::Bool
    allpairs::Bool     # small boxes: rows from all pairs, no cells (no sorting)
end

"""
    DeviceNeighborWorkspace(T, N, box; cutoff, skin, cap, step=0, interval=20)

Internal experimental GPU-owned dense ELL list, for a fixed 2D or 3D box and
centered coordinates. All storage is allocated here. Updates reuse it without
scalar readbacks or allocations. Rebuild decisions retain the existing strict
`max_displacement² > skin²/4` and adaptive-interval policy.

The list's host `valid` flag deliberately remains false: ordinary force entry
points must not consume it. Device consumers must use `_device_if_valid!`.
Errors latch until the workspace is discarded; no later rebuild clears them.
Read `device_neighbor_status` only at an explicit execution boundary.
"""
function DeviceNeighborWorkspace(::Type{T}, N::Integer, box::NTuple{D,T};
                                  cutoff, skin, cap::Integer, step::Integer=0,
                                  interval::Integer=20, row_threads::Integer=256,
                                  diagnostics::Bool=true, allpairs::Bool=false, margin::Real=1.0,
                                  sub::Integer=1) where {T<:AbstractFloat,D}
    D in (2,3) || throw(ArgumentError("Device ELL supports 2D/3D boxes"))
    row_threads in (64,128,256) || throw(ArgumentError("Row threads must be 64, 128 or 256"))
    0 <= step < typemax(Int64) || throw(ArgumentError("Invalid initial step"))
    1 <= interval <= 100 || throw(ArgumentError("Rebuild interval must be between 1 and 100"))
    0 < cap <= typemax(Int32) || throw(ArgumentError("Invalid ELL capacity"))
    isfinite(cutoff) && cutoff > 0 || throw(ArgumentError("Cutoff must be positive and finite"))
    nb = _alloc_neighbor_matrix(T, Int(N), D, box, cutoff, skin, Int32(cap); allpairs, margin, sub=D == 3 ? sub : 1)
    state = CuArray(vcat(Int64[0,0,0,step,step,interval,0,0,0],zeros(Int64,12),Int64(diagnostics),Int64(0)))
    values, totals = _scan_workspace(length(nb.cell_counts))
    return DeviceNeighborWorkspace{T,D}(nb, box, CuArray{T}(collect(box)), state,
        CuArray{T}(undef, cld(N,256)), CuArray{Int32}(undef, cld(N,256)), values, totals,
        CUDA.zeros(Int64,diagnostics ? N : 0),CUDA.zeros(Int64,diagnostics ? cld(N,256) : 0,2),
        Int(row_threads),diagnostics,allpairs)
end

# Multi-level scan scratch over n cells (one level per 256-fold reduction).
function _scan_workspace(n::Integer)
    values = CuArray{Int32,1}[]
    totals = CuArray{Int32,1}[]
    while true
        push!(values, CuArray{Int32}(undef, n))
        blocks = cld(n,256)
        push!(totals, CuArray{Int32}(undef, blocks))
        blocks == 1 && break
        n = blocks
    end
    return values, totals
end

"""
    set_device_box!(ws, box, coords) -> Bool

Change the periodic box (barostat events). The cell grid follows the box (new
cell storage only when the cell counts change) and the next coverage check rebuilds
the list for the new geometry ([`request_device_rebuild!`](@ref)); until then the list
stays valid, so validity-guarded kernels such as the drift still run. The caller
scales the coordinates. Returns whether storage was reallocated: graphs that
captured it must be re-instantiated.
"""
function set_device_box!(ws::DeviceNeighborWorkspace{T,D}, box::NTuple{D,T}, coords) where {T,D}
    nb = ws.list
    if ws.allpairs
        _validate_allpairs_radius(box, nb.cell_size)
        ws.box = box; copyto!(ws.geom, collect(box))
        request_device_rebuild!(ws, coords)
        return false
    end
    nx, ny, nz = _choose_grid(box, nb.cell_size, D)
    _validate_neighbor_grid(box, nb.cell_size, nx, ny, nz, D, "Device cell-list neighbor builder")
    # subdivided cells (width rlist/S) need 2S+1 cells per dimension
    S = round(Int, Float64(nb.cutoff + nb.skin) / Float64(nb.cell_size))
    S > 1 && any(n -> n < 2S + 1, (nx, ny, nz)[1:D]) && throw(ArgumentError(
        "The box became too small for the subdivided device cell grid ($(S) cells per list radius)"))
    realloc = (nx, ny, nz) != (nb.nx, nb.ny, nb.nz)
    if realloc
        ncell = Int(nx)*Int(ny)*Int(nz)
        nb.cell_offsets = CUDA.fill(Int32(1), ncell + 1)
        nb.cell_counts = CUDA.zeros(Int32, ncell)
        nb.nx, nb.ny, nb.nz = nx, ny, nz
        ws.scan_values, ws.scan_totals = _scan_workspace(ncell)
    end
    ws.box = box; copyto!(ws.geom, collect(box))
    request_device_rebuild!(ws, coords)
    return realloc
end

"""Make the next coverage check request a rebuild: the x references are set a
quarter box away from the current coordinates, so the measured displacement is
L/4 > skin/2 (also after later in-place coordinate changes smaller than that,
such as restoring a trial's coordinates); the rebuild stores fresh references.
Host, outside graph replay."""
request_device_rebuild!(ws::DeviceNeighborWorkspace, coords) = (ws.list.rref_x .= coords[1] .+ ws.box[1]/4; nothing)

@inline _device_rebuild_requested(s) = (@inbounds s[DN_REQUEST] != 0 && s[DN_ERROR] == 0)
@inline _device_list_valid(s) = (@inbounds s[DN_VALID] != 0 && s[DN_ERROR] == 0)

# Box lengths from a host tuple or the device geometry vector (kernels of graphs that a
# device barostat event may follow read the current box).
@inline _boxlen(b::Tuple, ::Val{D}) where {D} = b
@inline _boxlen(g::AbstractVector, ::Val{D}) where {D} = ntuple(i -> @inbounds(g[i]), Val(D))

# Cells per list radius at allocation (1: the 27-cell stencil kernels).
_cell_sub(nb) = round(Int, Float64(nb.cutoff + nb.skin) / Float64(nb.cell_size))

# Cell-row stencil helpers for the device row kernels (15 Oct 2026). Cells have width h ≥ rlist/S
# per dimension (`sub` = S at allocation; S from the current box, ⌈rlist/h⌉, capped at n÷2,
# with `_stencil_range` visiting each periodic cell at most once including the opposite cell
# on even-n grids). For each (y, z) cell offset whose nearest distance lies within rlist,
# the x cells within reach are one contiguous range of the cell-sorted particles (two at the
# periodic seam), visited in increasing x offset.
@inline _stencil_reach(rl::T, L::T, n::Int32) where {T} = n < Int32(2) ? Int32(0) :
    min(max(Int32(1), unsafe_trunc(Int32, ceil(rl * T(n) / L))), n ÷ Int32(2))
@inline _stencil_range(S::Int32, n::Int32) = -min(S, (n - Int32(1)) ÷ Int32(2)):min(S, n ÷ Int32(2))
@inline _stencil_gap(o::Int32, h::T) where {T} = T(max(abs(o) - Int32(1), Int32(0))) * h
@inline _wrap_cell(c::Int32, n::Int32) = (c -= (c >= n) * n; c += (c < Int32(0)) * n; c)

# x reach of row (oy, oz) and its one or two cell ranges [a, b] (an empty second range: a > b)
@inline function _row_ranges(cx::Int32, gyz2::T, rl2::T, hx::T, Sx::Int32, nx::Int32) where {T}
    ax = min(Sx, Int32(1) + unsafe_trunc(Int32, sqrt(max(rl2 - gyz2, zero(T))) / hx))
    if Int32(2) * ax + Int32(1) >= nx
        return (Int32(0), nx - Int32(1)), (Int32(1), Int32(0))
    end
    lo = cx - ax; hi = cx + ax
    lo < Int32(0) && return (lo + nx, nx - Int32(1)), (Int32(0), hi)
    hi >= nx && return (lo, nx - Int32(1)), (Int32(0), hi - nx)
    return (lo, hi), (Int32(1), Int32(0))
end

"""Replace the list storage by one with capacity `cap` (rows are rebuilt by the next
rebuild; kernels and graphs that captured the old storage must be recaptured)."""
function resize_capacity!(ws::DeviceNeighborWorkspace, cap::Integer)
    nb = ws.list; N = Int(nb.N)
    0 < cap <= typemax(Int32) || throw(ArgumentError("Invalid ELL capacity"))
    nb.neighbors_flat = CUDA.fill(Int32(-1), N * Int(cap))
    nb.neighbors_index = CuArray(Int32[(i - 1) * Int(cap) for i in 1:N])
    nb.cap = Int32(cap)
    return nothing
end

section_of(ws::DeviceNeighborWorkspace) = max(1, Int(only(Array(view(ws.state, DN_SECTION:DN_SECTION)))))

"""Explicit batch-boundary synchronization. Throws on latched device errors."""
function device_neighbor_status(ws::DeviceNeighborWorkspace; check::Bool=true)
    s = Array(ws.state)
    if check
        s[DN_ERROR] == DN_CAPACITY_ERROR && throw(NeighborCapacityError(Int(ws.list.cap), Int(s[DN_REQUIRED])))
        s[DN_ERROR] == DN_COORDINATE_ERROR && throw(ArgumentError("Device ELL requires finite, centered coordinates; execution stopped before rebuilding/forces"))
        s[DN_ERROR] == DN_FEATURE_ERROR && error("Device engine stopped by a feature check (e.g. FENE bond domain or bonded geometry); the engine boundary reports the details")
        s[DN_ERROR] == 0 || error("Device engine stopped with unknown error code $(s[DN_ERROR])")
        s[DN_VALID] != 0 || throw(ArgumentError("Device ELL has no valid list"))
    end
    return (valid=s[DN_VALID]!=0, error=s[DN_ERROR], requested=s[DN_REQUEST]!=0,
        step=s[DN_STEP], last_build=s[DN_LAST_BUILD], interval=s[DN_INTERVAL],
        checks=s[DN_CHECKS], builds=s[DN_BUILDS], required=s[DN_REQUIRED])
end

"""Boundary-only diagnostic readback. Causes are successful builds: invalid
first, then displacement, then age (exclusive precedence); sorting and joint
displacement/age are overlapping subsets. Attempt totals include a failed
capacity build and count directed distance tests/pairs before truncation.
Sorting never independently requests a build. No policy changes are made.
"""
function device_neighbor_diagnostics(ws::DeviceNeighborWorkspace; check::Bool=true)
    status = device_neighbor_status(ws; check)
    s = Array(ws.state)
    return (enabled=ws.diagnostics, builds=status.builds, attempts=s[DN_ATTEMPTS],
        displacement_builds=s[DN_DISPLACEMENT_BUILDS], age_builds=s[DN_AGE_BUILDS],
        invalid_builds=s[DN_INVALID_BUILDS], sorting_builds=s[DN_SORT_BUILDS],
        displacement_age_builds=s[DN_OVERLAP_BUILDS], last_candidates=s[DN_LAST_CANDIDATES],
        total_candidates=s[DN_TOTAL_CANDIDATES], last_accepted=s[DN_LAST_ACCEPTED],
        total_accepted=s[DN_TOTAL_ACCEPTED], last_max_row=status.required,
        max_row=s[DN_MAX_ROW], row_threads=ws.row_threads)
end
