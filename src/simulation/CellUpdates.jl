# =========================
#   Dynamic cell: scaling, geometry and trial transactions
# =========================
#
# `set_cell_and_positions!` is the supported dynamic-cell mutation: it scales
# every coordinate representation with the box and then refreshes geometry
# through `set_box!` (neighbor grid, electrostatic mesh coefficients),
# invalidating forces, energies and virials.

_current_box(st::SimulationState{T}) where {T} =
    _is_3d(st) ? (st.box3::Definitions.Box3{T}) : (st.box2::Definitions.Box2{T})

_current_triclinic(st::SimulationState{T}) where {T} =
    st.triclinic_box !== nothing ? (st.triclinic_box::Definitions.TriclinicBox3{T}) :
    Definitions.TriclinicBox3(st.box3::Definitions.Box3{T})

"""
    cell_volume(st) -> Float64

Box volume (area in 2D; `ax * by * cz` for 3D orthorhombic or triclinic cells).
"""
function cell_volume(st::SimulationState)
    st.triclinic_box !== nothing && return Float64(Definitions.triclinic_volume(st.triclinic_box))
    return prod(Float64, _current_box(st))
end

# Largest pair cutoff of the short-range term (all-pairs traversal relies on
# the minimum-image convention, which needs rc ≤ L/2).
function _max_pair_cutoff(st::SimulationState{T}) where {T}
    st.nb_kind == NB_KIND_NONE && return zero(T)
    st.rcut_pair !== nothing && return T(maximum(st.rcut_pair))
    st.sigma_particle !== nothing && return T(st.rcut_factor * maximum(st.sigma_particle))
    st.nb_kind == NB_KIND_SOFTREP && return T(st.softrep.σ)
    return T(st.pair_lj.rcut)
end

# In-place neighbor geometry refresh: the ELL rows, counts and references do
# not depend on the box; only the cell grid does. Reallocate the (small) cell
# arrays when the grid changes and force a rebuild at the next evaluation.
function _refresh_neighbor_grid!(nbh::NeighborLists.NeighborMatrix{T}, newbox) where {T}
    D = Int(nbh.D)
    nx, ny, nz = NeighborLists._choose_grid(newbox, nbh.cell_size, D)
    NeighborLists._validate_neighbor_grid(newbox, nbh.cell_size, nx, ny, nz, D, "Dense cell-list neighbor builder")
    if (nx, ny, nz) != (nbh.nx, nbh.ny, nbh.nz)
        ncell = Int(nx) * Int(ny) * Int(nz)
        nbh.cell_offsets = CUDA.fill(Int32(1), ncell + 1)
        nbh.cell_counts = CUDA.zeros(Int32, ncell)
        nbh.nx, nbh.ny, nbh.nz = nx, ny, nz
    end
    nbh.valid = false
    return nbh
end

"""
    cell_supported(st, box) -> Union{Nothing,String}

`nothing` when `box` is a valid periodic cell for the state's neighbor
traversal and cutoffs, otherwise the reason it is not. Never mutates `st`.
"""
function cell_supported(st::SimulationState{T}, box) where {T}
    D = _is_3d(st) ? 3 : 2
    length(box) == D || return "expected $(D) box lengths"
    newbox = ntuple(d -> T(box[d]), D)
    all(L -> isfinite(L) && L > zero(T), newbox) || return "box lengths must be finite and positive"
    nbh = st.nbh
    if nbh isa NeighborLists.StencilNeighborMatrix
        return "typed stencil neighbor lists cannot follow a changing box"
    elseif nbh isa NeighborLists.NeighborMatrix
        nx, ny, nz = NeighborLists._choose_grid(newbox, nbh.cell_size, D)
        (nx >= 3 && ny >= 3 && (D == 2 || nz >= 3)) ||
            return "box $(newbox) leaves fewer than 3 neighbor cells (cutoff+skin = $(nbh.cell_size))"
    else
        rc = _max_pair_cutoff(st)
        2 * rc <= minimum(newbox) || return "pair cutoff $(rc) exceeds half the box $(newbox)"
    end
    if st.electrostatics !== nothing
        2 * st.electrostatics.spec.real_cutoff <= minimum(newbox) ||
            return "real-space Coulomb cutoff exceeds half the box $(newbox)"
    end
    if st.dispersion !== nothing
        2 * st.dispersion.spec.real_cutoff <= minimum(newbox) ||
            return "real-space dispersion cutoff exceeds half the box $(newbox)"
    end
    return nothing
end

function cell_supported(st::SimulationState{T}, tb::Definitions.TriclinicBox3) where {T}
    _is_3d(st) || return "triclinic cells are supported in 3D only"
    tbT = Definitions.TriclinicBox3{T}(T(tb.ax), T(tb.by), T(tb.cz), T(tb.bx), T(tb.cx), T(tb.cy))
    (isfinite(tbT.ax) && isfinite(tbT.by) && isfinite(tbT.cz) &&
     tbT.ax > zero(T) && tbT.by > zero(T) && tbT.cz > zero(T)) ||
        return "triclinic box diagonal lengths must be finite and positive"
    (isfinite(tbT.bx) && isfinite(tbT.cx) && isfinite(tbT.cy)) ||
        return "triclinic box shear components must be finite"
    heights = Definitions.triclinic_perp_heights(tbT)
    hmin = min(heights[1], min(heights[2], heights[3]))
    nbh = st.nbh
    if nbh isa NeighborLists.StencilNeighborMatrix
        return "typed stencil neighbor lists cannot follow a changing box"
    elseif nbh isa NeighborLists.NeighborMatrix
        nx, ny, nz = NeighborLists._choose_grid(heights, nbh.cell_size, 3)
        (nx >= 3 && ny >= 3 && nz >= 3) ||
            return "triclinic box heights $(heights) leave fewer than 3 neighbor cells (cutoff+skin = $(nbh.cell_size))"
    else
        rc = _max_pair_cutoff(st)
        2 * rc <= hmin || return "pair cutoff $(rc) exceeds half the minimum triclinic height $(hmin)"
    end
    if st.electrostatics !== nothing
        2 * st.electrostatics.spec.real_cutoff <= hmin ||
            return "real-space Coulomb cutoff exceeds half the minimum triclinic height $(hmin)"
    end
    if st.dispersion !== nothing
        2 * st.dispersion.spec.real_cutoff <= hmin ||
            return "real-space dispersion cutoff exceeds half the minimum triclinic height $(hmin)"
    end
    return nothing
end

# Exact upper-triangular affine map M = h_new * h_old^{-1} preserving fractional coordinates s = H^{-T} r.
@inline function _triclinic_affine_map(oldb::Definitions.TriclinicBox3{T},
                                       newb::Definitions.TriclinicBox3{T}) where {T}
    m11 = newb.ax * oldb.inv_ax
    m12 = muladd(newb.ax, oldb.u21, newb.bx * oldb.inv_by)
    m13 = muladd(newb.ax, oldb.u31, muladd(newb.bx, oldb.u32, newb.cx * oldb.inv_cz))
    m22 = newb.by * oldb.inv_by
    m23 = muladd(newb.by, oldb.u32, newb.cy * oldb.inv_cz)
    m33 = newb.cz * oldb.inv_cz
    return (m11, m12, m13, m22, m23, m33)
end

function _scale_triclinic_coords_kernel!(rx, ry, rz, m::NTuple{6,T},
                                         newb::Definitions.TriclinicBox3{T}, ::Val{WRAP}) where {T,WRAP}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    TU = eltype(rx)
    @inbounds begin
        x0 = rx[i]; y0 = ry[i]; z0 = rz[i]
        x = muladd(TU(m[1]), x0, muladd(TU(m[2]), y0, TU(m[3]) * z0))
        y = muladd(TU(m[4]), y0, TU(m[5]) * z0)
        z = TU(m[6]) * z0
        if WRAP
            bU = Definitions.triclinic_box_from_geom(newb, TU)
            x, y, z = Definitions.triclinic_wrap(bU, x, y, z)
        end
        rx[i] = x; ry[i] = y; rz[i] = z
    end
    return
end

function _scale_triclinic_coords!(st::SimulationState{T}, x, y, z, m::NTuple{6,T},
                                  newb::Definitions.TriclinicBox3{T}, wrap::Bool) where {T}
    x === nothing && return nothing
    threads, blocks = _launch1d(length(x))
    CUDA.@cuda threads=threads blocks=blocks _scale_triclinic_coords_kernel!(x, y, z, m, newb, Val(wrap))
    return nothing
end

function set_cell_and_positions!(st::SimulationState{T}, tb::Definitions.TriclinicBox3) where {T<:AbstractFloat}
    (st.rigid_water === nothing && st.constraint_clusters === nothing) ||
        throw(ArgumentError("Atom-wise scaling would stretch holonomic constraints; use set_cell_and_molecules!"))
    reason = cell_supported(st, tb)
    reason === nothing || throw(DomainError(tb, reason))
    _engine_boundary!(st.engine, st)
    oldb = _current_triclinic(st)
    newb = Definitions.minkowski_reduce(
        Definitions.TriclinicBox3{T}(T(tb.ax), T(tb.by), T(tb.cz), T(tb.bx), T(tb.cx), T(tb.cy)))
    m = _triclinic_affine_map(oldb, newb)
    _scale_triclinic_coords!(st, st.rx, st.ry, st.rz, m, newb, true)
    _scale_triclinic_coords!(st, st.rx_unwrap, st.ry_unwrap, st.rz_unwrap, m, newb, false)
    st.freeze_rx === nothing || _scale_triclinic_coords!(st, st.freeze_rx, st.freeze_ry, st.freeze_rz, m, newb, true)
    st.triclinic_box = newb
    set_box!(st, (newb.ax, newb.by, newb.cz))
    _collisions_snapshot!(st)
    return st
end

function _scale_coords_kernel!(rx, ry, rz, s::NTuple{D,T}, L::NTuple{D,T}, ::Val{WRAP}) where {D,T,WRAP}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(rx) && return
    TU = eltype(rx)
    @inbounds begin
        x = rx[i] * TU(s[1]); y = ry[i] * TU(s[2])
        rx[i] = WRAP ? _wrap_coord(x, TU(L[1])) : x
        ry[i] = WRAP ? _wrap_coord(y, TU(L[2])) : y
        if D == 3
            z = rz[i] * TU(s[D])
            rz[i] = WRAP ? _wrap_coord(z, TU(L[D])) : z
        end
    end
    return
end

function _scale_coords!(st::SimulationState{T}, x, y, z, s, L, wrap::Bool) where {T}
    x === nothing && return nothing
    threads, blocks = _launch1d(length(x))
    zz = z === nothing ? x : z
    CUDA.@cuda threads=threads blocks=blocks _scale_coords_kernel!(x, y, zz, s, L, Val(wrap))
    return nothing
end

"""
    set_cell_and_positions!(st, box) -> st

Change the periodic box to `box` and scale every particle coordinate with it
(fractional coordinates are preserved; velocities are unchanged). Wrapped,
unwrapped and freeze-anchor coordinates are scaled consistently; neighbor
geometry and an attached electrostatics solver are refreshed through
[`set_box!`](@ref); forces, energies and virials are invalidated. An
unsupported cell throws before anything is modified.
"""
function set_cell_and_positions!(st::SimulationState{T}, box) where {T<:AbstractFloat}
    (st.rigid_water === nothing && st.constraint_clusters === nothing) ||
        throw(ArgumentError("Atom-wise scaling would stretch holonomic constraints; use set_cell_and_molecules!"))
    reason = cell_supported(st, box)
    reason === nothing || throw(DomainError(box, reason))
    _engine_boundary!(st.engine, st)   # device engine: earlier steps settle in the old cell first
    D = _is_3d(st) ? 3 : 2
    old = _current_box(st)
    newbox = ntuple(d -> T(box[d]), D)
    s = ntuple(d -> newbox[d] / old[d], D)
    _scale_coords!(st, st.rx, st.ry, st.rz, s, newbox, true)
    _scale_coords!(st, st.rx_unwrap, st.ry_unwrap, st.rz_unwrap, s, newbox, false)
    st.freeze_rx === nothing || _scale_coords!(st, st.freeze_rx, st.freeze_ry, st.freeze_rz, s, newbox, true)
    set_box!(st, newbox)
    _collisions_snapshot!(st)   # the engine re-initializes contact flags at the rebuild the cell change requests
    return st
end

# Molecular scaling (rigid water): particles outside rigid waters are scaled
# atom-wise; each water's centre of mass is scaled and the molecule translated
# rigidly, so bond lengths, angles and (constrained) velocities are unchanged.
function _scale_free_kernel!(rx, ry, rz, in_water, s::NTuple{3,T}, L::NTuple{3,T}, ::Val{WRAP}) where {T,WRAP}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    (i > length(rx) || @inbounds(in_water[i])) && return
    TU = eltype(rx)
    @inbounds begin
        x = rx[i] * TU(s[1]); y = ry[i] * TU(s[2]); z = rz[i] * TU(s[3])
        rx[i] = WRAP ? _wrap_coord(x, TU(L[1])) : x
        ry[i] = WRAP ? _wrap_coord(y, TU(L[2])) : y
        rz[i] = WRAP ? _wrap_coord(z, TU(L[3])) : z
    end
    return
end

function _scale_water_kernel!(rx, ry, rz, atoms, inverse_masses, s::NTuple{3,T}, Lold::NTuple{3,T},
                              L::NTuple{3,T}, ::Val{WRAP}) where {T,WRAP}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(atoms) && return
    TU = eltype(rx)
    @inbounds begin
        ids = atoms[i]; w = inverse_masses[i]
        raw = RigidWaterConstraints._load_water(rx, ry, rz, ids)
        LoldU = (TU(Lold[1]), TU(Lold[2]), TU(Lold[3]))
        LU = (TU(L[1]), TU(L[2]), TU(L[3]))
        # wrapped coordinates: the molecule made whole around its oxygen (minimum image);
        # unwrapped ones are whole already
        x = WRAP ? RigidWaterConstraints.local_water(raw, raw[1], LoldU) : (raw[1] - raw[1], raw[2] - raw[1], raw[3] - raw[1])
        m1 = one(TU) / TU(w[1]); m2 = one(TU) / TU(w[2]); m3 = one(TU) / TU(w[3])
        com = raw[1] + (m1 * x[1] + m2 * x[2] + m3 * x[3]) / (m1 + m2 + m3)
        d = (TU(s[1]) - one(TU)) * com[1], (TU(s[2]) - one(TU)) * com[2], (TU(s[3]) - one(TU)) * com[3]
        for k in 1:3
            j = ids[k]; p = raw[1] + x[k]
            rx[j] = WRAP ? _wrap_coord(p[1] + d[1], LU[1]) : p[1] + d[1]
            ry[j] = WRAP ? _wrap_coord(p[2] + d[2], LU[2]) : p[2] + d[2]
            rz[j] = WRAP ? _wrap_coord(p[3] + d[3], LU[3]) : p[3] + d[3]
        end
    end
    return
end

function _scale_molecules!(st, x, y, z, s, Lold, L, wrap::Bool)
    x === nothing && return nothing
    rw = st.rigid_water; cc = st.constraint_clusters
    in_mol = (rw !== nothing && cc !== nothing) ? (rw.in_water .| cc.in_cluster) :
             (rw !== nothing ? rw.in_water : cc.in_cluster)
    threads, blocks = _launch1d(length(x))
    CUDA.@cuda threads=threads blocks=blocks _scale_free_kernel!(x, y, z, in_mol, s, L, Val(wrap))
    if rw !== nothing
        ws = rw.workspace; n = length(ws.atoms)
        CUDA.@cuda threads=128 blocks=cld(n, 128) _scale_water_kernel!(x, y, z, ws.atoms, ws.inverse_masses, s, Lold, L, Val(wrap))
    end
    if cc !== nothing
        ConstraintClusters.scale_clusters!(cc.workspace, x, y, z, s, Lold, L, wrap)
    end
    return nothing
end

"""
    set_cell_and_molecules!(st, box) -> st

Molecular counterpart of [`set_cell_and_positions!`](@ref) for states with rigid
water: each water's centre of mass is scaled with the cell and the molecule is
translated rigidly (bond lengths, angles and velocities unchanged); every other
particle is scaled atom-wise. Wrapped and unwrapped coordinates are scaled
consistently, the constraint reference is re-saved, geometry is refreshed
through [`set_box!`](@ref) and forces, energies and virials are invalidated.
Without rigid water this is `set_cell_and_positions!`. An unsupported cell
throws before anything is modified.
"""
function _scale_triclinic_water_kernel!(rx, ry, rz, atoms, inverse_masses, m::NTuple{6,T},
                                        oldb::Definitions.TriclinicBox3{T}, newb::Definitions.TriclinicBox3{T},
                                        ::Val{WRAP}) where {T,WRAP}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return
    TU = eltype(rx)
    @inbounds begin
        ids = atoms[i]; w = inverse_masses[i]
        raw = RigidWaterConstraints._load_water(rx, ry, rz, ids)
        oU = Definitions.triclinic_box_from_geom(oldb, TU)
        nU = Definitions.triclinic_box_from_geom(newb, TU)
        if WRAP
            d2 = Definitions.triclinic_delta(oU, raw[2][1] - raw[1][1], raw[2][2] - raw[1][2], raw[2][3] - raw[1][3])
            d3 = Definitions.triclinic_delta(oU, raw[3][1] - raw[1][1], raw[3][2] - raw[1][2], raw[3][3] - raw[1][3])
        else
            d2 = (raw[2][1] - raw[1][1], raw[2][2] - raw[1][2], raw[2][3] - raw[1][3])
            d3 = (raw[3][1] - raw[1][1], raw[3][2] - raw[1][2], raw[3][3] - raw[1][3])
        end
        m1 = one(TU) / TU(w[1]); m2 = one(TU) / TU(w[2]); m3 = one(TU) / TU(w[3])
        invm = one(TU) / (m1 + m2 + m3)
        cx = raw[1][1] + (m2 * d2[1] + m3 * d3[1]) * invm
        cy = raw[1][2] + (m2 * d2[2] + m3 * d3[2]) * invm
        cz = raw[1][3] + (m2 * d2[3] + m3 * d3[3]) * invm
        nx = muladd(TU(m[1]), cx, muladd(TU(m[2]), cy, TU(m[3]) * cz))
        ny = muladd(TU(m[4]), cy, TU(m[5]) * cz)
        nz = TU(m[6]) * cz
        dx = nx - cx; dy = ny - cy; dz = nz - cz
        p1 = (raw[1][1] + dx, raw[1][2] + dy, raw[1][3] + dz)
        p2 = (raw[1][1] + d2[1] + dx, raw[1][2] + d2[2] + dy, raw[1][3] + d2[3] + dz)
        p3 = (raw[1][1] + d3[1] + dx, raw[1][2] + d3[2] + dy, raw[1][3] + d3[3] + dz)
        pts = (p1, p2, p3)
        for k in 1:3
            j = ids[k]; px, py, pz = pts[k]
            if WRAP
                px, py, pz = Definitions.triclinic_wrap(nU, px, py, pz)
            end
            rx[j] = px; ry[j] = py; rz[j] = pz
        end
    end
    return
end

function _scale_triclinic_free_kernel!(rx, ry, rz, in_mol, m::NTuple{6,T},
                                       newb::Definitions.TriclinicBox3{T}, ::Val{WRAP}) where {T,WRAP}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    (i > length(rx) || @inbounds(in_mol[i])) && return
    TU = eltype(rx)
    @inbounds begin
        x0 = rx[i]; y0 = ry[i]; z0 = rz[i]
        x = muladd(TU(m[1]), x0, muladd(TU(m[2]), y0, TU(m[3]) * z0))
        y = muladd(TU(m[4]), y0, TU(m[5]) * z0)
        z = TU(m[6]) * z0
        if WRAP
            bU = Definitions.triclinic_box_from_geom(newb, TU)
            x, y, z = Definitions.triclinic_wrap(bU, x, y, z)
        end
        rx[i] = x; ry[i] = y; rz[i] = z
    end
    return
end

"""
    set_cell_and_molecules!(st, box) -> st

Molecular counterpart of [`set_cell_and_positions!`](@ref) for states with rigid
water or constraint clusters (supporting orthorhombic boxes and
`Definitions.TriclinicBox3`): each molecule's centre of mass is mapped with the
cell and the molecule is translated rigidly (bond lengths, angles and velocities
unchanged); every other particle is scaled atom-wise. Wrapped and unwrapped
coordinates are scaled consistently, constraint references are re-saved, geometry
is refreshed through [`set_box!`](@ref), and forces/energies/virials are
invalidated. Without rigid water or constraint clusters this delegates to
`set_cell_and_positions!`. An unsupported cell throws before anything is modified.
"""
function set_cell_and_molecules!(st::SimulationState{T}, tb::Definitions.TriclinicBox3) where {T<:AbstractFloat}
    (st.rigid_water === nothing && st.constraint_clusters === nothing) && return set_cell_and_positions!(st, tb)
    st.constraint_clusters === nothing ||
        throw(ArgumentError("Host triclinic molecular scaling for ConstraintClusters uses DeviceEngine AnisotropicBarostat"))
    reason = cell_supported(st, tb)
    reason === nothing || throw(DomainError(tb, reason))
    _engine_boundary!(st.engine, st)
    oldb = _current_triclinic(st)
    newb = Definitions.minkowski_reduce(
        Definitions.TriclinicBox3{T}(T(tb.ax), T(tb.by), T(tb.cz), T(tb.bx), T(tb.cx), T(tb.cy)))
    m = _triclinic_affine_map(oldb, newb)
    rw = st.rigid_water; ws = rw.workspace; nw = length(ws.atoms)
    for (x, y, z, wrap) in ((st.rx, st.ry, st.rz, true), (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap, false))
        x === nothing && continue
        threads, blocks = _launch1d(length(x))
        CUDA.@cuda threads=threads blocks=blocks _scale_triclinic_free_kernel!(x, y, z, rw.in_water, m, newb, Val(wrap))
        CUDA.@cuda threads=128 blocks=cld(nw, 128) _scale_triclinic_water_kernel!(
            x, y, z, ws.atoms, ws.inverse_masses, m, oldb, newb, Val(wrap))
    end
    st.triclinic_box = newb
    set_box!(st, (newb.ax, newb.by, newb.cz))
    _save_rigid_reference!(st)
    return st
end

function set_cell_and_molecules!(st::SimulationState{T}, box) where {T<:AbstractFloat}
    (st.rigid_water === nothing && st.constraint_clusters === nothing) && return set_cell_and_positions!(st, box)
    reason = cell_supported(st, box)
    reason === nothing || throw(DomainError(box, reason))
    _engine_boundary!(st.engine, st)   # device engine: earlier steps settle in the old cell first
    old = _current_box(st)
    newbox = ntuple(d -> T(box[d]), 3)
    s = ntuple(d -> newbox[d] / old[d], 3)
    _scale_molecules!(st, st.rx, st.ry, st.rz, s, old, newbox, true)
    _scale_molecules!(st, st.rx_unwrap, st.ry_unwrap, st.rz_unwrap, s, old, newbox, false)
    set_box!(st, newbox)
    _save_rigid_reference!(st)         # SHAKE reference at the new cell
    return st
end

# Cell change of a barostat event: molecular with rigid water, atom-wise otherwise.
_set_cell_scaled!(st, box) = (st.rigid_water === nothing && st.constraint_clusters === nothing) ? set_cell_and_positions!(st, box) : set_cell_and_molecules!(st, box)
"""Number of independently scaled units: particles, with each rigid water and constraint cluster counted once."""
scaled_units(st) = length(st.rx) -
    (st.rigid_water === nothing ? 0 : 2length(st.rigid_water.workspace.atoms)) -
    (st.constraint_clusters === nothing ? 0 : st.constraint_clusters.workspace.n_reduced_units)

# ---------------------------- trial transactions ----------------------------

"""
    TrialWorkspace

Preallocated copy of the committed configuration (cell, coordinates, force
slot, energy/virial buffers and their validity) used to restore the exact
state after a rejected trial.
"""
mutable struct TrialWorkspace{T<:AbstractFloat,Tf<:AbstractFloat}
    pos::Vector{CuVector{T}}
    unwrap::Vector{CuVector{Float64}}
    force::Vector{CuVector{Tf}}
    Epot::CuVector{Tf}
    virial::CuVector{Tf}
    virial_nonbonded::CuMatrix{Tf}
    virial_bonded::CuMatrix{Tf}
    virial_tensor::CuMatrix{Tf}
    virial_global::CuVector{Tf}
    box::Any
    triclinic_box::Union{Nothing,Definitions.TriclinicBox3{T}}
    force_valid::Bool
    energy_valid::Bool
    force_freeze_spring::Bool
end

function TrialWorkspace(st::SimulationState{T,Tf}) where {T<:AbstractFloat,Tf<:AbstractFloat}
    st.freeze_rx === nothing ||
        throw(ArgumentError("trial transactions do not support freeze anchors"))
    # Sorted states are fine: save, trial and restore happen at one step boundary, where
    # nothing sorts (evaluations never permute storage).
    d3 = _is_3d(st)
    N = length(st.rx)
    vp() = CuVector{T}(undef, N)
    vf() = CuVector{Tf}(undef, N)
    vu() = CuVector{Float64}(undef, N)
    pos = d3 ? [vp(), vp(), vp()] : [vp(), vp()]
    unwrap = st.rx_unwrap === nothing ? CuVector{Float64}[] : (d3 ? [vu(), vu(), vu()] : [vu(), vu()])
    force = d3 ? [vf(), vf(), vf()] : [vf(), vf()]
    return TrialWorkspace{T,Tf}(pos, unwrap, force, vf(), vf(), similar(st.virial_nonbonded), similar(st.virial_bonded),
                                similar(st.virial_tensor), similar(st.virial_global), _current_box(st),
                                st.triclinic_box, false, false, false)
end

_state_pos(st) = _is_3d(st) ? (st.rx, st.ry, st.rz) : (st.rx, st.ry)
_state_unwrap(st) = _is_3d(st) ? (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap) : (st.rx_unwrap, st.ry_unwrap)
_state_force(st) = _is_3d(st) ? (st.fx, st.fy, st.fz) : (st.fx, st.fy)

"""
    save_trial_state!(ws, st)

Copy the committed configuration and its outputs into `ws`.
"""
function save_trial_state!(ws::TrialWorkspace, st::SimulationState)
    foreach(copyto!, ws.pos, _state_pos(st))
    isempty(ws.unwrap) || foreach(copyto!, ws.unwrap, _state_unwrap(st))
    foreach(copyto!, ws.force, _state_force(st))
    copyto!(ws.Epot, st.Epot); copyto!(ws.virial, st.virial)
    copyto!(ws.virial_nonbonded, st.virial_nonbonded); copyto!(ws.virial_bonded, st.virial_bonded)
    copyto!(ws.virial_tensor, st.virial_tensor); copyto!(ws.virial_global, st.virial_global)
    ws.box = _current_box(st)
    ws.triclinic_box = st.triclinic_box
    ws.force_valid, ws.energy_valid, ws.force_freeze_spring = st.force_valid, st.energy_valid, st.force_freeze_spring
    return ws
end

"""
    restore_trial_state!(ws, st)

Restore exactly the configuration saved by [`save_trial_state!`](@ref): cell
geometry, coordinates, force slot, energy/virial buffers and validity flags.
"""
function restore_trial_state!(ws::TrialWorkspace, st::SimulationState)
    need_box = _current_box(st) != ws.box || st.triclinic_box != ws.triclinic_box
    st.triclinic_box = ws.triclinic_box
    need_box && set_box!(st, ws.box)
    foreach(copyto!, _state_pos(st), ws.pos)
    isempty(ws.unwrap) || foreach(copyto!, _state_unwrap(st), ws.unwrap)
    foreach(copyto!, _state_force(st), ws.force)
    copyto!(st.Epot, ws.Epot); copyto!(st.virial, ws.virial)
    copyto!(st.virial_nonbonded, ws.virial_nonbonded); copyto!(st.virial_bonded, ws.virial_bonded)
    copyto!(st.virial_tensor, ws.virial_tensor); copyto!(st.virial_global, ws.virial_global)
    st.force_valid, st.energy_valid, st.force_freeze_spring = ws.force_valid, ws.energy_valid, ws.force_freeze_spring
    _collisions_snapshot!(st)   # the engine re-initializes contact flags at the rebuild the cell change requests
    _save_rigid_reference!(st)   # rigid water: the trial re-saved the SHAKE reference
    return st
end
