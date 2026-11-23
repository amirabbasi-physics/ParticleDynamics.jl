# =========================
#   Cell-Matrix Direct-Space Nonbonded Engine (`CM5` 5-Column Full-64 Super-Cluster)
# =========================
# Orthorhombic 2D-XY column grid (`h >= rlist` down to `0.98 * L_ref`) feeding
# full 64-atom super-clusters with per-super-cluster 18-bit 3D-Morton ordering,
# 5-column exact atom-pair pruned AABB tile lists, inline `UInt64` exclusion
# bitmasks, and CUDA-graph-safe device-decided small-skin coordinate refresh
# (supporting both `skin = 0.0` pure zero-skin and small-skin `skin > 0`).
#
# Full rebuild pipeline (zero global prefix scans, zero host sync):
#   1. `_cm_bin_kernel!`          : checks `CL_ERR_BAND_CROSS` & `CL_ERR_NONFINITE`,
#      saves reference coords/box, bins atoms into `nx × ny` XY columns.
#   2. `_cm_col_zsort_kernel!`    : 1 CTA/column in-SMEM bitonic Z-sort into
#      packed 64-atom super-clusters (`sup_ids`, `sup_meta`, `col_sbase/nsup`).
#   3. `_cm_submorton_pack_kernel!`: 1 CTA/super-cluster (`64` threads), 18-bit
#      3D-Morton sort inside tight super-cluster AABB; writes coalesced `posq`,
#      `orig`, `excl`, `typ_s` (`0` for zero-LJ atoms), `ljp_s`, and `bb4/bb8/sbb`.
#   4. `_cm_aabb_exact_kernel!`   : 1 CTA/super-cluster (`160` threads = 5 warps,
#      1 warp per half-shell XY column) with exact atom-pair pruning and exact
#      per-(I_8, J_4) exclusion screening into `(tile_ent, tile_im16, tile_sl16, tile_cnt)`.
#
# Non-rebuild steps (when `skin > 0`):
#   `_cm_refresh_check_kernel!` refreshes `posq` in place (`~3–6 µs`) and checks
#   triangle-inequality displacement/box guard; Kernels 1–4 early-exit in `< 1 µs`.

"""Enable the `CellMatrixEngine` for direct-space nonbonded evaluation."""
const CELL_MATRIX = Ref(false)

"""Additional `CL_ERR` code latched when NPT box shrinkage drops a column width below `rlist`."""
const CL_ERR_BAND_CROSS = Int32(3)

# Extra counter slots appended after `CL_LEN` so `counts[CL_ERR]` and `counts[CL_REQ]`
# stay layout-compatible with `ClusterPairList.counts`.
const CM_REQ_COL  = CL_LEN + 1
const CM_REQ_TILE = CL_LEN + 2
const CM_LEN      = CL_LEN + 2

# Internal LJ kind when all active `has_lj` types share identical `(c6, c12, rc2, esh)`
# (e.g., pure water models and uniform LJ): avoids per-atom LJ parameter loads/stores.
const LJ_UNIFORM = 6

# Inline exclusion bitmask layout (`UInt64`):
#   bits 0..62 : local offset `d = orig_j - orig_i ∈ [-31, +31]` mapped to bit `d + 31`
#                (bit 31 = `d == 0` is ALWAYS set so self-interaction is skipped inline)
#   bit 63     : `CM_HAS_LONG_BIT` — atom has at least one exclusion with `|orig_j - orig_i| > 31`
const CM_SELF_BIT     = UInt64(1) << 31
const CM_HAS_LONG_BIT = UInt64(1) << 63

# Relaxed (monotonic) Int32 fetch-add and atomic-max in global / shared memory.
@inline function _cm_fetch_add!(p::Core.LLVMPtr{Int32,1}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

@inline function _cm_atomic_max!(p::Core.LLVMPtr{Int32,1}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw max ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

@inline function _cm_smem_fetch_add!(p::Core.LLVMPtr{Int32,3}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(3) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(3) %p, i32 %v syncscope("block") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,3},Int32}, p, v)
end

@inline function _cm_nextpow2_i32(n::Int32)
    n <= Int32(32) && return Int32(32)
    u = reinterpret(UInt32, n - Int32(1))
    return Int32(1) << (Int32(32) - unsafe_trunc(Int32, leading_zeros(u)))
end

@inline function _cm_part1by2_6(n::UInt32)
    n &= UInt32(0x3f)
    n = (n | (n << UInt32(8))) & UInt32(0x0000f00f)
    n = (n | (n << UInt32(4))) & UInt32(0x000c30c3)
    n = (n | (n << UInt32(2))) & UInt32(0x00249249)
    return n
end

"""
    CellMatrixEngine{T,CP,DP,SW}

5-column full-64 super-cluster exact-pruned direct-space nonbonded engine with
zero-LJ atom marking, inline `UInt64` exclusion bitmasks, deterministic fixed-point
accumulation, and CUDA-graph-safe device-decided coordinate refresh.
"""
mutable struct CellMatrixEngine{T,CP,DP,SW}
    N::Int
    box::NTuple{3,T}
    geom::CuVector{T}
    nx::Int32
    ny::Int32
    nz::Int32
    ncols::Int
    cap_col::Int32
    smem_cap::Int
    max_sup::Int
    max_slots::Int
    cap_t::Int32
    n_lj_total::Int
    n_nolj_total::Int
    has_any_lj::Bool
    has_any_nolj::Bool
    counts::CuVector{Int32}
    alloc_cnt::CuVector{Int32}
    need_rebuild::CuVector{Int32}
    # 2D-XY column binning & Z-sorted super-cluster buffers
    raw_cnt::CuVector{Int32}
    col_ids::CuMatrix{Int32}
    col_sbase::CuVector{Int32}
    col_nsup::CuVector{Int32}
    sup_ids::CuVector{Int32}
    sup_meta::CuVector{UInt32}
    # 3D-Morton packed super-cluster atom & AABB buffers (flat length `max_slots`)
    posq::CuVector{NTuple{4,T}}
    orig::CuVector{Int32}
    excl::CuVector{UInt64}
    typ_s::CuVector{Int32}
    ljp_s::CuVector{NTuple{2,T}}
    bb8_c::CuVector{NTuple{4,T}}
    bb8_r::CuVector{NTuple{4,T}}
    bb4_c::CuVector{NTuple{4,T}}
    bb4_r::CuVector{NTuple{4,T}}
    sbb_c::CuVector{NTuple{4,T}}
    sbb_r::CuVector{NTuple{4,T}}
    c8_flags::CuVector{UInt8}
    # Exact-pruned half-shell tile list (`(cap_t, max_sup)`) with per-subtile slow mask
    tile_ent::CuMatrix{UInt32}
    tile_im16::CuMatrix{UInt16}
    tile_sl16::CuMatrix{UInt16}
    tile_cnt::CuVector{Int32}
    # Coalesced SoA slot force / energy / virial accumulators (`(max_slots, 3/6)`)
    use_fixed64::Bool
    fc::CuMatrix{T}
    fc_i64::CuMatrix{Int64}
    Ec::CuVector{T}
    Ec_i64::CuVector{Int64}
    Vc::CuMatrix{T}
    Vc_i64::CuMatrix{Int64}
    # Small-skin refresh reference coordinates & box
    skin::T
    skin_eff::T
    rlist::T
    ref_x::CuVector{T}
    ref_y::CuVector{T}
    ref_z::CuVector{T}
    ref_box::CuVector{T}
    # Static per-type / per-atom descriptors
    has_lj_type::CuVector{UInt8}
    atom_is_sol::CuVector{UInt8}
    excl_mask::CuVector{UInt64}
    has_long_excl::Bool
    long_exo::CuVector{Int32}
    long_exj::CuVector{Int32}
    # Physics parameters
    ljk::Int
    lj_excluded::Bool
    ljp::CuVector{NTuple{4,T}}
    lb_ljp::CuVector{NTuple{4,T}}
    lj_uniform::NTuple{4,T}
    s6_uniform::T
    ntypes::Int32
    s6t::CuVector{T}
    s12t::CuVector{T}
    lrc2u::T
    irc6::T
    coulomb::Bool
    coul::CP
    selfc::T
    dispersion::Bool
    disp::DP
    dselfc::T
    ljsw::SW
    rmax::T
    same_rc::Bool
    # Partitioned exclusions: disjoint zero-LJ rigid-water triangles + per-atom solute CSR
    n_waters::Int
    water_o::CuVector{Int32}
    water_h1::CuVector{Int32}
    water_h2::CuVector{Int32}
    n_sol_atoms::Int
    n_sol_excl::Int
    sol_atoms::CuVector{Int32}
    sol_off::CuVector{Int32}
    sol_j::CuVector{Int32}
    sol_sc::CuVector{T}
    sol_slj::CuVector{T}
    sol_flags::CuVector{UInt8}
    # Scalar energy & virial trace accumulators (Float64 device 1-vectors)
    E_scalar::CuVector{Float64}
    vtrace::CuVector{Float64}
    # Host-scheduled list intervals, non-SMEM mesh order, and WaterFastPath scratch flags
    nstlist::Int32
    nstprune::Int32
    order::CuVector{Int32}
    rw_flags::CuVector{UInt32}
    source::Any
end

# Inspect an LJ table to determine which atom types carry any nonzero LJ or dispersion term,
# and whether all active LJ types share a single identical `(c6, c12, rc2, esh)` interaction.
function _analyze_lj_types(table, ntypes::Int, has_disp::Bool)
    has_lj = fill(UInt8(0), ntypes)
    @inbounds for a in 1:ntypes
        active = false
        for b in 1:ntypes
            c6, c12, _, _ = table[(a - 1) * ntypes + b]
            c6b, c12b, _, _ = table[(b - 1) * ntypes + a]
            if c6 != 0 || c12 != 0 || c6b != 0 || c12b != 0
                active = true
                break
            end
        end
        has_lj[a] = active ? UInt8(1) : UInt8(0)
    end
    active_types = findall(==(UInt8(1)), has_lj)
    if isempty(active_types)
        return has_lj, false, (0.0, 0.0, 0.0, 0.0), 0.0
    end
    a0 = active_types[1]
    ref = table[(a0 - 1) * ntypes + a0]
    uniform = true
    @inbounds for a in active_types, b in active_types
        e = table[(a - 1) * ntypes + b]
        if e != ref
            uniform = false
            break
        end
    end
    s6_u = (uniform && has_disp && Float64(ref[1]) >= 0.0) ? sqrt(Float64(ref[1])) : 0.0
    return has_lj, uniform, (Float64(ref[1]), Float64(ref[2]), Float64(ref[3]), Float64(ref[4])), s6_u
end

# Build inline 64-bit exclusion masks, optional long-range CSR overflow rows,
# disjoint zero-LJ water triangles, and general solute exception arrays.
function _build_cm_exclusions(::Type{T}, N::Int, exceptions, corrections, lj_excluded::Bool,
                              coulomb::Bool, has_lj_type_h::Vector{UInt8}, typ_h::Union{Nothing,Vector{Int32}},
                              ljk::Int, ljp_h::Vector{NTuple{4,T}}, ntypes::Int,
                              has_disp::Bool, s6t_h::Vector{T}, waters) where {T}
    masks = fill(CM_SELF_BIT, N)
    long_adj = [Int32[] for _ in 1:N]

    pair_map = Dict{Tuple{Int32,Int32},Tuple{Float64,Float64,UInt8}}()
    coul_shift_set = Set{Tuple{Int32,Int32}}()
    if corrections !== nothing && haskey(corrections, :coul_shift) && corrections.coul_shift !== nothing
        ci = Array(corrections.coul_shift[1])
        cj = Array(corrections.coul_shift[2])
        for k in eachindex(ci)
            a, b = Int32(ci[k]), Int32(cj[k])
            a == b && continue
            push!(coul_shift_set, a < b ? (a, b) : (b, a))
        end
    end

    if exceptions !== nothing
        exo_h = Array(exceptions[1])
        exj_h = Array(exceptions[2])
        exs_h = Array(exceptions[3])
        exlj_h = length(exceptions) >= 4 && exceptions[4] !== nothing ? Array(exceptions[4]) : nothing
        @inbounds for i in 1:N
            for p in exo_h[i]:(exo_h[i + 1] - Int32(1))
                j = Int(exj_h[p])
                i < j || continue
                sc = coulomb ? Float64(exs_h[p]) : 0.0
                slj = if !lj_excluded || ljk == LJ_NONE
                    1.0
                elseif exlj_h !== nothing
                    Float64(exlj_h[p])
                else
                    0.0
                end
                k = (Int32(i), Int32(j))
                flg = (k in coul_shift_set) ? UInt8(1) : UInt8(0)
                pair_map[k] = (sc, slj, flg)
            end
        end
    end

    function pair_has_zero_lj(i::Int32, j::Int32)
        ljk == LJ_NONE && return true
        ljk == LJ_MIXED && return false
        typ_h === nothing && return false
        ti = Int(typ_h[i]); tj = Int(typ_h[j])
        if has_lj_type_h[ti] == UInt8(0) || has_lj_type_h[tj] == UInt8(0)
            return true
        end
        c6, c12, _, _ = ljp_h[(ti - 1) * ntypes + tj]
        if c6 != zero(T) || c12 != zero(T)
            return false
        end
        if has_disp && length(s6t_h) >= max(ti, tj)
            (s6t_h[ti] * s6t_h[tj] != zero(T)) && return false
        end
        return true
    end

    has_long = false
    adj = [Int32[] for _ in 1:N]
    for ((i, j), _) in pair_map
        push!(adj[i], j)
        push!(adj[j], i)
        d = Int(j) - Int(i)
        if d <= 31
            masks[i] |= UInt64(1) << (d + 31)
            masks[j] |= UInt64(1) << (-d + 31)
        else
            has_long = true
            masks[i] |= CM_HAS_LONG_BIT
            masks[j] |= CM_HAS_LONG_BIT
            push!(long_adj[i], j)
            push!(long_adj[j], i)
        end
    end

    water_o = Int32[]; water_h1 = Int32[]; water_h2 = Int32[]
    water_pairs = Set{Tuple{Int32,Int32}}()
    used_atom = falses(N)

    function try_add_water(a::Int32, b::Int32, c::Int32)
        (used_atom[a] || used_atom[b] || used_atom[c]) && return false
        (a == b || b == c || a == c) && return false
        k1 = a < b ? (a, b) : (b, a)
        k2 = a < c ? (a, c) : (c, a)
        k3 = b < c ? (b, c) : (c, b)
        (haskey(pair_map, k1) && haskey(pair_map, k2) && haskey(pair_map, k3)) || return false
        v1 = pair_map[k1]; v2 = pair_map[k2]; v3 = pair_map[k3]
        (v1[1] == 0.0 && v2[1] == 0.0 && v3[1] == 0.0) || return false
        (v1[3] == UInt8(0) && v2[3] == UInt8(0) && v3[3] == UInt8(0)) || return false
        (pair_has_zero_lj(a, b) && pair_has_zero_lj(a, c) && pair_has_zero_lj(b, c)) || return false
        used_atom[a] = true; used_atom[b] = true; used_atom[c] = true
        push!(water_o, a); push!(water_h1, b); push!(water_h2, c)
        push!(water_pairs, k1); push!(water_pairs, k2); push!(water_pairs, k3)
        return true
    end

    if waters !== nothing
        for w in waters
            try_add_water(Int32(w[1]), Int32(w[2]), Int32(w[3]))
        end
    else
        @inbounds for i in 1:N
            used_atom[i] && continue
            nb = adj[i]
            length(nb) == 2 || continue
            b, c = nb[1], nb[2]
            (i < b && i < c) || continue
            (length(adj[b]) == 2 && length(adj[c]) == 2) || continue
            try_add_water(Int32(i), b, c)
        end
    end

    sol_keys = sort!(Tuple{Int32,Int32}[k for k in keys(pair_map) if !(k in water_pairs)])
    nsol = length(sol_keys)
    sol_adj = Dict{Int32,Vector{Tuple{Int32,T,T,UInt8}}}()
    for k in sol_keys
        sc, slj, flg = pair_map[k]
        i, j = k[1], k[2]
        push!(get!(sol_adj, i, Tuple{Int32,T,T,UInt8}[]), (j, T(sc), T(slj), flg))
        push!(get!(sol_adj, j, Tuple{Int32,T,T,UInt8}[]), (i, T(sc), T(slj), flg))
    end
    sol_atoms = sort!(collect(keys(sol_adj)))
    n_sol_atoms = length(sol_atoms)
    atom_is_sol = zeros(UInt8, max(N, 1))
    @inbounds for a in sol_atoms
        atom_is_sol[a] = UInt8(1)
    end
    sol_off = Vector{Int32}(undef, n_sol_atoms + 1)
    sol_off[1] = Int32(1)
    sol_j = Vector{Int32}(undef, 2 * nsol)
    sol_sc = Vector{T}(undef, 2 * nsol)
    sol_slj = Vector{T}(undef, 2 * nsol)
    sol_flags = Vector{UInt8}(undef, 2 * nsol)
    pos = 1
    for (idx, a) in enumerate(sol_atoms)
        row = sort!(sol_adj[a]; by=first)
        for (jb, sc, slj, flg) in row
            sol_j[pos] = jb
            sol_sc[pos] = sc
            sol_slj[pos] = slj
            sol_flags[pos] = flg
            pos += 1
        end
        sol_off[idx + 1] = Int32(pos)
    end

    if has_long
        long_exo = Vector{Int32}(undef, N + 1)
        long_exo[1] = Int32(1)
        tot = 0
        for i in 1:N
            sort!(long_adj[i])
            tot += length(long_adj[i])
            long_exo[i + 1] = Int32(tot + 1)
        end
        long_exj = Vector{Int32}(undef, max(tot, 1))
        pos = 1
        for i in 1:N
            for j in long_adj[i]
                long_exj[pos] = j
                pos += 1
            end
        end
    else
        long_exo = Int32[1]
        long_exj = Int32[1]
    end

    return (
        masks=CuArray(masks),
        atom_is_sol=CuArray(atom_is_sol),
        has_long=has_long,
        long_exo=CuArray(long_exo),
        long_exj=CuArray(long_exj),
        n_waters=length(water_o),
        water_o=CuArray(isempty(water_o) ? Int32[1] : water_o),
        water_h1=CuArray(isempty(water_h1) ? Int32[1] : water_h1),
        water_h2=CuArray(isempty(water_h2) ? Int32[1] : water_h2),
        n_sol_atoms=n_sol_atoms,
        n_sol_excl=nsol,
        sol_atoms=CuArray(isempty(sol_atoms) ? Int32[1] : sol_atoms),
        sol_off=CuArray(n_sol_atoms == 0 ? Int32[1, 1] : sol_off),
        sol_j=CuArray(isempty(sol_j) ? Int32[1] : sol_j),
        sol_sc=CuArray(isempty(sol_sc) ? T[zero(T)] : sol_sc),
        sol_slj=CuArray(isempty(sol_slj) ? T[zero(T)] : sol_slj),
        sol_flags=CuArray(isempty(sol_flags) ? UInt8[0] : sol_flags),
    )
end

"""
    CellMatrixEngine(T, N, box; lj=nothing, coulomb=nothing, selfc=0.0, rmax,
                     skin=0.04, exceptions=nothing, lj_excluded=false,
                     corrections=nothing, source=nothing, dispersion=nothing,
                     dselfc=0.0, ljsw=no_lj_switch(T), typ=nothing, waters=nothing,
                     force_accumulation=:fixed64)

Construct a 5-column full-64 super-cluster `CellMatrixEngine` matching the
physics configuration of [`ClusterPairEngine`](@ref). Setting `skin=0.0` runs in
pure zero-skin mode (rebuilding every step); `skin > 0` (default `0.04`) enables
CUDA-graph-safe device-decided coordinate refresh with automatic rebuild on
displacement or box change.
"""
function CellMatrixEngine(::Type{T}, N::Integer, box::NTuple{3,<:Real}; lj=nothing, coulomb=nothing,
                          selfc::Real=0.0, rmax::Real, skin::Real=0.04,
                          exceptions=nothing, lj_excluded::Bool=false,
                          corrections=nothing, source=nothing, dispersion=nothing, dselfc::Real=0.0,
                          ljsw=no_lj_switch(T), typ=nothing, waters=nothing,
                          force_accumulation::Symbol=:fixed64) where {T}
    skin >= 0 || throw(ArgumentError("CellMatrixEngine requires skin >= 0."))
    force_accumulation in (:float32, :fixed64, :auto) ||
        throw(ArgumentError("force_accumulation must be :float32, :fixed64 or :auto."))
    Ni = Int(N)
    ljk = LJ_NONE
    ljp_h = NTuple{4,T}[(zero(T), zero(T), zero(T), zero(T))]
    lb_ljp_h = NTuple{4,T}[(zero(T), zero(T), zero(T), zero(T))]
    lj_uniform = (zero(T), zero(T), zero(T), zero(T))
    s6_uniform = zero(T)
    ntypes = Int32(1)
    s6t = CUDA.zeros(T, 1)
    s12t = CUDA.zeros(T, 1)
    s6t_h = T[zero(T)]
    lrc2u = zero(T)
    irc6 = zero(T)
    has_lj_type_h = UInt8[0]
    has_disp = dispersion !== nothing

    if lj !== nothing && haskey(lj, :mixed)
        m = lj.mixed
        ljk = LJ_MIXED
        s6t = m.sigma
        s6t_h = Array(m.sigma)
        f = Float64(m.factor); e = Float64(m.epsilon)
        esh = Float64(m.energy_shift)
        ljp_h = NTuple{4,T}[(T(4e), zero(T), T(f^2), T(esh))]
        has_lj_type_h = UInt8[e != 0.0 ? UInt8(1) : UInt8(0)]
    elseif lj !== nothing
        table = lj.table
        n = Int(lj.ntypes)
        ntypes = Int32(n)
        ljp_h = NTuple{4,T}.(table)
        has_lj_type_h, is_uniform, ref_u, s6_u = _analyze_lj_types(table, n, has_disp)
        if !any(==(UInt8(1)), has_lj_type_h)
            ljk = LJ_NONE
        elseif is_uniform
            ljk = LJ_UNIFORM
            lj_uniform = NTuple{4,T}(ref_u)
            lrc2u = lj_uniform[3]
            s6_uniform = T(s6_u)
            s6t_h = [has_lj_type_h[a] == UInt8(1) ? s6_uniform : zero(T) for a in 1:n]
            s6t = CuVector{T}(s6t_h)
            irc6 = (Float64(lrc2u) > 0.0 && (lj_uniform[4] != zero(T) || has_disp)) ? T(1.0 / Float64(lrc2u)^3) : zero(T)
        else
            sep = _separable(table, n)
            if sep !== nothing
                ljk = LJ_SEPARABLE
                s6t_h = T.(sep[1])
                s6t = CuVector{T}(s6t_h)
                s12t = CuVector{T}(T.(sep[2]))
                lrc2u = T(sep[3])
                irc6 = (sep[3] > 0 && any(x -> x[4] != 0, table)) ? T(1 / sep[3]^3) : zero(T)
            elseif n * n <= MAX_SHARED_TABLE
                ljk = LJ_TABLE_SHARED
            else
                wca = haskey(lj, :wca) && lj.wca
                lb = nothing
                lb_shift = false
                if LB_SHARED[] && !wca && n <= MAX_LB_TYPES
                    if haskey(lj, :sigma) && haskey(lj, :epsilon) && haskey(lj, :rcut)
                        lb = detect_lb_table(lj.sigma, lj.epsilon, lj.rcut; T=T)
                        lb_shift = haskey(lj, :shift) ? Bool(lj.shift) : any(x -> x[4] != 0, table)
                    else
                        lb3 = _detect_lb_from_table(table, n; T=T)
                        if lb3 !== nothing
                            lb = (lb3[1], lb3[2])
                            lb_shift = lb3[3]
                        end
                    end
                end
                if lb !== nothing
                    ljk = LJ_LB_SHARED
                    lb_params, lrc2u = lb
                    irc6 = (lrc2u > zero(T) && lb_shift) ? T(1 / Float64(lrc2u)^3) : zero(T)
                    lb_ljp_h = [(T(0.5) * p[1], p[2], zero(T), zero(T)) for p in lb_params]
                else
                    ljk = LJ_TABLE_GLOBAL
                end
            end
        end
    end

    coul = coulomb === nothing ?
           CoulombPolynomial{T,1,1,true}(zero(T), zero(T), one(T), zero(T), false, (zero(T),), (zero(T),)) :
           coulomb
    disp = dispersion === nothing ? no_dispersion(T) : dispersion

    if has_disp && ljk != LJ_NONE
        if ljk == LJ_UNIFORM
            isapprox(Float64(lrc2u), Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(Float64(lrc2u)))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            rc2_tab = Float64(lrc2u)
            irc6 = T(1.0 / rc2_tab^3)
            esh_u = (Float64(lj_uniform[1]) != 0.0 || Float64(lj_uniform[2]) != 0.0) ? T(Float64(lj_uniform[2]) / rc2_tab^6) : zero(T)
            lj_uniform = (lj_uniform[1], lj_uniform[2], lj_uniform[3], esh_u)
            ljp_h = [let (c6, c12, rc2, _) = entry
                         esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                         (c6, c12, rc2, esh)
                     end for entry in ljp_h]
        elseif ljk == LJ_SEPARABLE
            isapprox(Float64(lrc2u), Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(Float64(lrc2u)))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            rc2_tab = Float64(lrc2u)
            irc6 = T(1.0 / rc2_tab^3)
            ljp_h = [let (c6, c12, rc2, _) = entry
                         esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                         (c6, c12, rc2, esh)
                     end for entry in ljp_h]
        elseif ljk == LJ_TABLE_SHARED || ljk == LJ_TABLE_GLOBAL || ljk == LJ_LB_SHARED
            s6_diag, rc2_tab = _table_dispersion_weights(lj.table, Int(ntypes))
            isapprox(rc2_tab, Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(rc2_tab))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            s6t_h = T.(s6_diag)
            s6t = CuVector{T}(s6t_h)
            lrc2u = T(rc2_tab)
            irc6 = T(1.0 / rc2_tab^3)
            if ljk == LJ_LB_SHARED
                lb_ljp_h = [(lb_ljp_h[a][1], lb_ljp_h[a][2], s6t_h[a], zero(T)) for a in 1:Int(ntypes)]
            end
            ljp_h = [let (c6, c12, rc2, _) = entry
                         esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                         (c6, c12, rc2, esh)
                     end for entry in ljp_h]
        else
            throw(ArgumentError("Lattice dispersion requires uniform or pair-table Lennard-Jones with a single cutoff."))
        end
    end

    same_rc = false
    if coulomb !== nothing
        rc_rtol = T === Float32 ? 1e-6 : 1e-12
        rc_match(rc2) = isapprox(Float64(rc2), Float64(coul.rc2); rtol=rc_rtol, atol=0.0)
        rc_ok = !has_disp || (rc_match(disp.rc2) && disp.sx == coul.sx)
        if rc_ok && (ljk == LJ_UNIFORM || ljk == LJ_SEPARABLE || ljk == LJ_LB_SHARED)
            same_rc = rc_match(lrc2u)
        elseif rc_ok && (ljk == LJ_TABLE_SHARED || ljk == LJ_TABLE_GLOBAL) && lj !== nothing
            n = Int(ntypes)
            tab = lj.table
            if !has_disp
                same_rc = all(entry -> rc_match(entry[3]) ||
                                       (entry[1] == 0 && entry[2] == 0 && entry[4] == 0), tab)
            else
                s6d = [Float64(tab[(a - 1) * n + a][1]) for a in 1:n]
                same_rc = all(begin
                    e = tab[(a - 1) * n + b]
                    rc_match(e[3]) || (e[1] == 0 && e[2] == 0 && e[4] == 0 && (s6d[a] == 0.0 || s6d[b] == 0.0))
                end for a in 1:n, b in 1:n)
            end
        end
    end

    typ_h = typ === nothing ? (corrections !== nothing && haskey(corrections, :typ) ? Int32.(Array(corrections.typ)) : nothing) :
                              Int32.(Array(typ))
    if ljk == LJ_NONE
        n_lj_total = 0; n_nolj_total = Ni; has_any_lj = false; has_any_nolj = Ni > 0
    elseif ljk == LJ_MIXED
        n_lj_total = Ni; n_nolj_total = 0; has_any_lj = Ni > 0; has_any_nolj = false
    elseif typ_h !== nothing
        nl = 0
        @inbounds for i in 1:Ni
            t = Int(typ_h[i])
            if 1 <= t <= length(has_lj_type_h) && has_lj_type_h[t] != UInt8(0)
                nl += 1
            end
        end
        n_lj_total = nl; n_nolj_total = Ni - nl; has_any_lj = nl > 0; has_any_nolj = (Ni - nl) > 0
    else
        has_any_lj = any(==(UInt8(1)), has_lj_type_h)
        has_any_nolj = any(==(UInt8(0)), has_lj_type_h)
        n_lj_total = has_any_lj ? Ni : 0
        n_nolj_total = has_any_nolj ? Ni : 0
    end

    ex = _build_cm_exclusions(T, Ni, exceptions, corrections, lj_excluded, coulomb !== nothing,
                              has_lj_type_h, typ_h, ljk, ljp_h, Int(ntypes), has_disp, s6t_h, waters)

    use_fixed64 = (T === Float32) && (force_accumulation in (:fixed64, :auto))
    boxT = T.(box)
    cm = CellMatrixEngine{T,typeof(coul),typeof(disp),typeof(ljsw)}(
        Ni, boxT, CuVector{T}([boxT[1], boxT[2], boxT[3]]),
        Int32(0), Int32(0), Int32(0), 0, Int32(0), 64, 0, 0, Int32(0),
        n_lj_total, n_nolj_total, has_any_lj, has_any_nolj,
        CUDA.zeros(Int32, CM_LEN), CUDA.zeros(Int32, 2), CuVector{Int32}(Int32[1]),
        CUDA.zeros(Int32, 1), CuMatrix{Int32}(undef, 1, 1),
        CUDA.zeros(Int32, 1), CUDA.zeros(Int32, 1),
        CuVector{Int32}(undef, 1), CuVector{UInt32}(undef, 1),
        CuVector{NTuple{4,T}}(undef, 1), CUDA.zeros(Int32, 1),
        CuVector{UInt64}(undef, 1), CUDA.zeros(Int32, 1),
        CuVector{NTuple{2,T}}(undef, 1),
        CuVector{NTuple{4,T}}(undef, 1), CuVector{NTuple{4,T}}(undef, 1),
        CuVector{NTuple{4,T}}(undef, 1), CuVector{NTuple{4,T}}(undef, 1),
        CuVector{NTuple{4,T}}(undef, 1), CuVector{NTuple{4,T}}(undef, 1),
        CuVector{UInt8}(undef, 1),
        CuMatrix{UInt32}(undef, 1, 1), CuMatrix{UInt16}(undef, 1, 1), CuMatrix{UInt16}(undef, 1, 1), CUDA.zeros(Int32, 1),
        use_fixed64,
        CUDA.zeros(T, 1, 3), CUDA.zeros(Int64, 1, 3),
        CUDA.zeros(T, 1), CUDA.zeros(Int64, 1),
        CUDA.zeros(T, 1, 6), CUDA.zeros(Int64, 1, 6),
        T(skin), T(skin), T(rmax) + T(skin),
        CUDA.zeros(T, max(Ni, 1)), CUDA.zeros(T, max(Ni, 1)), CUDA.zeros(T, max(Ni, 1)),
        CuVector{T}([boxT[1], boxT[2], boxT[3]]),
        CuVector{UInt8}(has_lj_type_h), ex.atom_is_sol, ex.masks, ex.has_long, ex.long_exo, ex.long_exj,
        ljk, lj_excluded, CuVector{NTuple{4,T}}(ljp_h), CuVector{NTuple{4,T}}(lb_ljp_h),
        lj_uniform, s6_uniform, ntypes, s6t, s12t, lrc2u, irc6,
        coulomb !== nothing, coul, T(selfc), has_disp, disp, T(dselfc), ljsw, T(rmax), same_rc,
        ex.n_waters, ex.water_o, ex.water_h1, ex.water_h2,
        ex.n_sol_atoms, ex.n_sol_excl, ex.sol_atoms, ex.sol_off, ex.sol_j, ex.sol_sc, ex.sol_slj, ex.sol_flags,
        CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1),
        Int32(0), Int32(0), CuVector{Int32}(Int32.(1:Ni)), CUDA.zeros(UInt32, 2), source,
    )
    setup!(cm, box)
    return cm
end

@inline _cm_needs_ljp(cm::CellMatrixEngine) = cm.ljk == LJ_SEPARABLE || cm.ljk == LJ_MIXED

@inline function _cm_max_smem_cap(::Type{T}) where {T}
    smem_max = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    per_elem = sizeof(T) + sizeof(Int32)
    cap = 64
    while cap * 2 * per_elem <= smem_max - 1024 && cap < 4096
        cap *= 2
    end
    return cap
end

"""
    setup!(cm::CellMatrixEngine, box; cap_col=0, cap_t=0) -> Bool

Size or resize the 2D-XY column grid (`nx = max(3, floor(0.98 * Lx / rlist))`)
and persistent super-cluster / tile buffers. Returns `true` if buffers were reallocated.
"""
function setup!(cm::CellMatrixEngine{T}, box::NTuple{3,<:Real};
                cap_col::Int=0, cap_t::Int=0) where {T}
    Lx, Ly, Lz = Float64(box[1]), Float64(box[2]), Float64(box[3])
    rc = Float64(cm.rmax)
    rc > 0.0 || throw(ArgumentError("CellMatrixEngine requires rmax > 0."))
    Lmin = min(Lx, Ly, Lz)
    # Clamp effective skin automatically if box is very close to 3 * rmax
    skin_eff = min(Float64(cm.skin), max(0.0, Lmin / 3.06 - rc))
    rlist = rc + skin_eff
    nx = Int32(max(3, floor(Int, GEOMETRY_SHRINK * Lx / rlist)))
    ny = Int32(max(3, floor(Int, GEOMETRY_SHRINK * Ly / rlist)))
    nz = Int32(max(3, floor(Int, GEOMETRY_SHRINK * Lz / rlist)))
    ncols = Int(nx) * Int(ny)

    max_sc = _cm_max_smem_cap(T)
    avg_c = cm.N / max(ncols, 1)
    raw_col = cap_col > 0 ? cap_col : ceil(Int, max(1.40 * avg_c + 48.0, avg_c + 64.0))
    smem_cap = nextpow(2, clamp(raw_col, 64, max_sc))
    req_col = cap_col > 0 ? min(cap_col, max_sc) : smem_cap
    req_col <= max_sc || throw(ArgumentError(
        "CellMatrix: column occupancy ($req_col) exceeds device shared-memory bitonic limit ($max_sc)."))

    max_sup = max(1, cld(cm.N, 64) + ncols)
    max_slots = max_sup * 64
    max_c8 = max_sup * 8

    # Estimate tiles per super-cluster from local number density (minimum 256)
    rho = cm.N / max(Lx * Ly * Lz, 1e-9)
    est_t = ceil(Int, 1.8 * (4.0 / 3.0) * pi * (rlist + 0.45)^3 * rho / 16.0 + 96.0)
    req_t = cap_t > 0 ? max(cap_t, 1) : max(256, min(2048, cld(est_t, 32) * 32))

    cm.box = (T(Lx), T(Ly), T(Lz))
    copyto!(cm.geom, T[T(Lx), T(Ly), T(Lz)])
    cm.skin_eff = T(skin_eff)
    cm.rlist = T(rlist)

    same_grid = (cm.nx == nx && cm.ny == ny && cm.ncols == ncols &&
                 (cap_col > 0 ? Int(cm.cap_col) == req_col : Int(cm.cap_col) >= req_col) &&
                 cm.smem_cap >= smem_cap && cm.max_sup >= max_sup &&
                 (cap_t > 0 ? Int(cm.cap_t) == req_t : Int(cm.cap_t) >= req_t) &&
                 length(cm.raw_cnt) == ncols)
    if same_grid
        fill!(cm.raw_cnt, Int32(0))
        fill!(cm.counts, Int32(0))
        fill!(cm.need_rebuild, Int32(1))
        return false
    end

    cm.nx = nx; cm.ny = ny; cm.nz = nz; cm.ncols = ncols
    cm.cap_col = Int32(req_col)
    cm.smem_cap = smem_cap
    cm.max_sup = max_sup
    cm.max_slots = max_slots
    cm.cap_t = Int32(req_t)

    cm.raw_cnt   = CUDA.zeros(Int32, ncols)
    cm.col_ids   = CuMatrix{Int32}(undef, req_col, ncols)
    cm.col_sbase = CUDA.zeros(Int32, ncols)
    cm.col_nsup  = CUDA.zeros(Int32, ncols)
    cm.sup_ids   = CuVector{Int32}(undef, max_slots)
    cm.sup_meta  = CuVector{UInt32}(undef, max_sup)
    cm.posq      = CuVector{NTuple{4,T}}(undef, max_slots)
    cm.orig      = CUDA.zeros(Int32, max_slots)
    cm.excl      = CuVector{UInt64}(undef, max_slots)
    cm.typ_s     = CUDA.zeros(Int32, max_slots)
    cm.ljp_s     = _cm_needs_ljp(cm) ? CuVector{NTuple{2,T}}(undef, max_slots) : CuVector{NTuple{2,T}}(undef, 1)
    cm.bb8_c     = CuVector{NTuple{4,T}}(undef, max_c8)
    cm.bb8_r     = CuVector{NTuple{4,T}}(undef, max_c8)
    cm.bb4_c     = CuVector{NTuple{4,T}}(undef, 2 * max_c8)
    cm.bb4_r     = CuVector{NTuple{4,T}}(undef, 2 * max_c8)
    cm.sbb_c     = CuVector{NTuple{4,T}}(undef, max_sup)
    cm.sbb_r     = CuVector{NTuple{4,T}}(undef, max_sup)
    cm.c8_flags  = CuVector{UInt8}(undef, max_c8)
    cm.tile_ent  = CuMatrix{UInt32}(undef, req_t, max_sup)
    cm.tile_im16 = CuMatrix{UInt16}(undef, req_t, max_sup)
    cm.tile_sl16 = CuMatrix{UInt16}(undef, req_t, max_sup)
    cm.tile_cnt  = CUDA.zeros(Int32, max_sup)

    if cm.use_fixed64
        cm.fc_i64 = CUDA.zeros(Int64, max_slots, 3)
        cm.Ec_i64 = CUDA.zeros(Int64, max_slots)
        cm.Vc_i64 = CUDA.zeros(Int64, max_slots, 6)
        cm.fc     = CUDA.zeros(T, 1, 3)
        cm.Ec     = CUDA.zeros(T, 1)
        cm.Vc     = CUDA.zeros(T, 1, 6)
    else
        cm.fc     = CUDA.zeros(T, max_slots, 3)
        cm.Ec     = CUDA.zeros(T, max_slots)
        cm.Vc     = CUDA.zeros(T, max_slots, 6)
        cm.fc_i64 = CUDA.zeros(Int64, 1, 3)
        cm.Ec_i64 = CUDA.zeros(Int64, 1)
        cm.Vc_i64 = CUDA.zeros(Int64, 1, 6)
    end
    fill!(cm.counts, Int32(0))
    fill!(cm.need_rebuild, Int32(1))
    return true
end

"""
    ensure_capacity!(cm::CellMatrixEngine) -> Bool

Check device error flags (`CL_ERR_CAPACITY`, `CL_ERR_BAND_CROSS`, `CL_ERR_NONFINITE`).
Resizes column/tile capacities or grid dimensions and returns `true` when a replay is needed.
"""
function ensure_capacity!(cm::CellMatrixEngine{T}) where {T}
    c = Array(cm.counts)
    err = c[CL_ERR]
    err == Int32(0) && return false
    err == CL_ERR_NONFINITE && throw(ArgumentError("CellMatrix: non-finite coordinates"))
    if err == CL_ERR_BAND_CROSS
        g = Array(cm.geom)
        setup!(cm, (g[1], g[2], g[3]))
        return true
    elseif err == CL_ERR_CAPACITY
        req_col = Int(c[CM_REQ_COL])
        req_t   = Int(c[CM_REQ_TILE])
        max_sc  = _cm_max_smem_cap(T)
        new_col = req_col > Int(cm.cap_col) ? ceil(Int, 1.35 * req_col + 32) : Int(cm.cap_col)
        new_t   = req_t > Int(cm.cap_t) ? ceil(Int, 1.35 * req_t + 32) : Int(cm.cap_t)
        new_col > max_sc && throw(ArgumentError(
            "CellMatrix: column occupancy ($req_col) exceeds device shared-memory limit ($max_sc)."))
        g = Array(cm.geom)
        setup!(cm, (g[1], g[2], g[3]); cap_col=new_col, cap_t=new_t)
        return true
    end
    throw(ArgumentError("CellMatrix: unknown device error code $err"))
end

# =========================
#   Prepare Kernel 0: Small-Skin In-Place Coordinate Refresh & Displacement/Box Check
# =========================
function _cm_refresh_check_kernel!(posq, need_rebuild, counts,
                                   orig, ref_x, ref_y, ref_z, ref_box, alloc_cnt,
                                   rx, ry, rz, q, box::Union{NTuple{3,T},AbstractVector{T}},
                                   nx::Int32, ny::Int32, rlist::T, skin::T,
                                   ::Val{CHARGED}) where {T,CHARGED}
    @inbounds begin
        counts[CL_ERR] != Int32(0) && return
        Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            if (Lx < T(nx) * rlist) | (Ly < T(ny) * rlist) | (Lz < T(3) * rlist)
                counts[CL_ERR] = CL_ERR_BAND_CROSS
                need_rebuild[1] = Int32(1)
            elseif need_rebuild[1] == Int32(0)
                dL = abs(Lx - ref_box[1]) + abs(Ly - ref_box[2]) + abs(Lz - ref_box[3])
                if dL > T(0.25) * skin
                    need_rebuild[1] = Int32(1)
                end
            end
        end
        need_rebuild[1] != Int32(0) && return
        n_live = alloc_cnt[1] << Int32(6)
    end
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > n_live && return
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz); q = CUDA.Const(q)
    orig = CUDA.Const(orig); ref_x = CUDA.Const(ref_x); ref_y = CUDA.Const(ref_y); ref_z = CUDA.Const(ref_z)
    @inbounds begin
        a = orig[s]
        if a != Int32(0)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
            xn = force_coordinate(rx[a], Lx)
            yn = force_coordinate(ry[a], Ly)
            zn = force_coordinate(rz[a], Lz)
            if !(isfinite(xn) & isfinite(yn) & isfinite(zn))
                counts[CL_ERR] = CL_ERR_NONFINITE
                need_rebuild[1] = Int32(1)
                return
            end
            drx = periodic_delta(xn, ref_x[a], hx, Lx)
            dry = periodic_delta(yn, ref_y[a], hy, Ly)
            drz = periodic_delta(zn, ref_z[a], hz, Lz)
            max_d = T(0.375) * skin
            if muladd(drx, drx, muladd(dry, dry, drz * drz)) > max_d * max_d
                need_rebuild[1] = Int32(1)
                return
            end
            old = posq[s]
            x = old[1] + periodic_delta(xn, old[1], hx, Lx)
            y = old[2] + periodic_delta(yn, old[2], hy, Ly)
            z = old[3] + periodic_delta(zn, old[3], hz, Lz)
            posq[s] = (x, y, z, CHARGED ? q[a] : zero(T))
        end
    end
    return
end

# =========================
#   Prepare Kernel 0b: Fast In-Place `posq` Refresh (Host-Scheduled / MC Fast Trial)
# =========================
function _cm_refresh_posq_only_kernel!(posq, counts, orig, alloc_cnt,
                                       rx, ry, rz, q, box::Union{NTuple{3,T},AbstractVector{T}},
                                       ::Val{CHARGED}) where {T,CHARGED}
    @inbounds begin
        counts[CL_ERR] != Int32(0) && return
        n_live = alloc_cnt[1] << Int32(6)
    end
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > n_live && return
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz); q = CUDA.Const(q); orig = CUDA.Const(orig)
    @inbounds begin
        a = orig[s]
        if a != Int32(0)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
            xn = force_coordinate(rx[a], Lx)
            yn = force_coordinate(ry[a], Ly)
            zn = force_coordinate(rz[a], Lz)
            if !(isfinite(xn) & isfinite(yn) & isfinite(zn))
                counts[CL_ERR] = CL_ERR_NONFINITE
                return
            end
            old = posq[s]
            x = old[1] + periodic_delta(xn, old[1], hx, Lx)
            y = old[2] + periodic_delta(yn, old[2], hy, Ly)
            z = old[3] + periodic_delta(zn, old[3], hz, Lz)
            posq[s] = (x, y, z, CHARGED ? q[a] : zero(T))
        end
    end
    return
end

function _cm_request_rebuild_kernel!(need_rebuild)
    @inbounds need_rebuild[1] = Int32(1)
    return
end

# =========================
#   Prepare Kernel 1: 2D-XY Column Binning (`nx × ny`, `h >= rlist`)
# =========================
function _cm_bin_kernel!(raw_cnt, col_ids, counts, alloc_cnt, ref_x, ref_y, ref_z, ref_box, need_rebuild,
                         rx, ry, rz, box::Union{NTuple{3,T},AbstractVector{T}},
                         nx::Int32, ny::Int32, cap_col::Int32, rlist::T,
                         ::Val{SAVE_REF}, ::Val{CHECK_REB}) where {T,SAVE_REF,CHECK_REB}
    @inbounds begin
        if CHECK_REB && need_rebuild[1] == Int32(0)
            return
        end
        Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            alloc_cnt[1] = Int32(0)
            if SAVE_REF
                ref_box[1] = Lx; ref_box[2] = Ly; ref_box[3] = Lz
            end
            if (Lx < T(nx) * rlist) | (Ly < T(ny) * rlist) | (Lz < T(3) * rlist)
                counts[CL_ERR] = CL_ERR_BAND_CROSS
            end
        end
        counts[CL_ERR] != Int32(0) && return
    end
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz)
    @inbounds begin
        Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
        x = force_coordinate(rx[i], Lx)
        y = force_coordinate(ry[i], Ly)
        z = force_coordinate(rz[i], Lz)
        if !(isfinite(x) & isfinite(y) & isfinite(z))
            counts[CL_ERR] = CL_ERR_NONFINITE
            return
        end
        if SAVE_REF
            ref_x[i] = x; ref_y[i] = y; ref_z[i] = z
        end
        cx = clamp(unsafe_trunc(Int32, floor((x + T(0.5) * Lx) * (T(nx) / Lx))), Int32(0), nx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, floor((y + T(0.5) * Ly) * (T(ny) / Ly))), Int32(0), ny - Int32(1))
        col = cx * ny + cy + Int32(1)
        slot = _cm_fetch_add!(pointer(raw_cnt, col), Int32(1)) + Int32(1)
        if slot <= cap_col
            col_ids[slot, col] = i
        else
            _cm_atomic_max!(pointer(counts, CM_REQ_COL), slot)
            _cm_atomic_max!(pointer(counts, CL_REQ), slot)
            counts[CL_ERR] = CL_ERR_CAPACITY
        end
    end
    return
end

# =========================
#   Prepare Kernel 2: 1 CTA / Column In-SMEM Bitonic Z-Sort into 64-Atom Super-Clusters
# =========================
@inline function _cm_warp_bitonic_merge(zv::T, iv::Int32, lane::Int32, asc_k::Bool, j_start::Int32) where {T}
    j = j_start
    while j > Int32(0)
        zp = shfl_xor_sync(0xffffffff, zv, j)
        ip = shfl_xor_sync(0xffffffff, iv, j)
        hi_half = (lane & j) != Int32(0)
        want_min = asc_k != hi_half
        partner_less = (zp < zv) | ((zp == zv) & (ip < iv))
        partner_greater = (zp > zv) | ((zp == zv) & (ip > iv))
        take_p = want_min ? partner_less : partner_greater
        zv = ifelse(take_p, zp, zv)
        iv = ifelse(take_p, ip, iv)
        j >>= Int32(1)
    end
    return zv, iv
end

@inline function _cm_bitonic_sort!(sz, si, m::Int32, tid::Int32, nt::Int32)
    lane = tid & Int32(31)
    @inbounds begin
        base = tid
        while base < m
            zv = sz[base + Int32(1)]
            iv = si[base + Int32(1)]
            k = Int32(2)
            while k <= Int32(32)
                asc_k = ((base & k) == Int32(0))
                zv, iv = _cm_warp_bitonic_merge(zv, iv, lane, asc_k, k >> Int32(1))
                k <<= Int32(1)
            end
            sz[base + Int32(1)] = zv
            si[base + Int32(1)] = iv
            base += nt
        end
    end
    sync_threads()

    k = Int32(64)
    @inbounds while k <= m
        j = k >> Int32(1)
        while j >= Int32(32)
            i = tid
            while i < m
                ixj = i ⊻ j
                if ixj > i
                    asc = (i & k) == Int32(0)
                    za = sz[i + Int32(1)]; zb = sz[ixj + Int32(1)]
                    ia = si[i + Int32(1)]; ib = si[ixj + Int32(1)]
                    gt = (za > zb) | ((za == zb) & (ia > ib))
                    lt = (za < zb) | ((za == zb) & (ia < ib))
                    if (asc && gt) || (!asc && lt)
                        sz[i + Int32(1)] = zb; sz[ixj + Int32(1)] = za
                        si[i + Int32(1)] = ib; si[ixj + Int32(1)] = ia
                    end
                end
                i += nt
            end
            sync_threads()
            j >>= Int32(1)
        end
        base = tid
        while base < m
            zv = sz[base + Int32(1)]
            iv = si[base + Int32(1)]
            asc_k = ((base & k) == Int32(0))
            zv, iv = _cm_warp_bitonic_merge(zv, iv, lane, asc_k, Int32(16))
            sz[base + Int32(1)] = zv
            si[base + Int32(1)] = iv
            base += nt
        end
        sync_threads()
        k <<= Int32(1)
    end
    return
end

@inline function _cm_bitonic_sort_u32!(keys, vals, m::Int32, tid::Int32, nt::Int32)
    k = Int32(2)
    @inbounds while k <= m
        j = k >> Int32(1)
        while j > Int32(0)
            i = tid
            while i < m
                ixj = i ⊻ j
                if ixj > i
                    asc = (i & k) == Int32(0)
                    ka = keys[i + Int32(1)]; kb = keys[ixj + Int32(1)]
                    va = vals[i + Int32(1)]; vb = vals[ixj + Int32(1)]
                    gt = (ka > kb) | ((ka == kb) & (va > vb))
                    lt = (ka < kb) | ((ka == kb) & (va < vb))
                    if (asc && gt) || (!asc && lt)
                        keys[i + Int32(1)] = kb; keys[ixj + Int32(1)] = ka
                        vals[i + Int32(1)] = vb; vals[ixj + Int32(1)] = va
                    end
                end
                i += nt
            end
            sync_threads()
            j >>= Int32(1)
        end
        k <<= Int32(1)
    end
    return
end

function _cm_col_zsort_kernel!(sup_ids, sup_meta, col_sbase, col_nsup, alloc_cnt,
                               raw_cnt, col_ids, counts, need_rebuild,
                               rz, box::Union{NTuple{3,T},AbstractVector{T}},
                               ny::Int32, cap_col::Int32,
                               ::Val{SMEM_CAP}, ::Val{CHECK_REB}) where {T,SMEM_CAP,CHECK_REB}
    @inbounds if CHECK_REB && need_rebuild[1] == Int32(0)
        return
    end
    cx = blockIdx().x - Int32(1); cy = blockIdx().y - Int32(1)
    col = cx * ny + cy + Int32(1)
    tid = threadIdx().x - Int32(1); nt = blockDim().x

    scnt = CuStaticSharedArray(Int32, 3)
    if tid == Int32(0)
        @inbounds begin
            err = counts[CL_ERR]
            n = min(raw_cnt[col], cap_col); raw_cnt[col] = Int32(0)
            ns = (n + Int32(63)) >> Int32(6)
            sb = (err == Int32(0) && ns > Int32(0)) ? _cm_fetch_add!(pointer(alloc_cnt, 1), ns) : Int32(0)
            col_sbase[col] = sb; col_nsup[col] = ns
            scnt[1] = n; scnt[2] = err; scnt[3] = sb
        end
    end
    sync_threads()
    @inbounds begin; scnt[2] != Int32(0) && return; n = scnt[1]; sb = scnt[3]; end
    n <= Int32(0) && return

    @inbounds _, _, Lz = Definitions.box_lengths(box, Val(3))
    rz = CUDA.Const(rz); col_ids = CUDA.Const(col_ids)
    sz = CuStaticSharedArray(T, SMEM_CAP)
    si = CuStaticSharedArray(Int32, SMEM_CAP)

    m = _cm_nextpow2_i32(n)
    k = tid + Int32(1)
    @inbounds while k <= m
        if k <= n
            id = col_ids[k, col]; si[k] = id; sz[k] = force_coordinate(rz[id], Lz)
        else
            si[k] = Int32(0); sz[k] = T(Inf)
        end
        k += nt
    end
    sync_threads()
    _cm_bitonic_sort!(sz, si, m, tid, nt)

    ns = (n + Int32(63)) >> Int32(6)
    npad = ns << Int32(6)
    a0 = sb << Int32(6)
    k = tid + Int32(1)
    @inbounds while k <= npad
        sup_ids[a0 + k] = k <= n ? si[k] : Int32(0)
        k += nt
    end
    xy_p = (UInt32(cx) << Int32(20)) | (UInt32(cy) << Int32(10))
    if tid < ns
        @inbounds sup_meta[sb + tid + Int32(1)] = xy_p | UInt32(tid)
    end
    return
end

# =========================
#   Prepare Kernel 3: 1 CTA / Super-Cluster 64-Element 18-Bit 3D-Morton Sort & Coalesced Pack
# =========================
function _cm_submorton_pack_kernel!(posq, orig, excl, typ_out, ljp_out,
                                    bb8_c, bb8_r, bb4_c, bb4_r, sbb_c, sbb_r, c8_flags,
                                    sup_ids, alloc_cnt, counts, need_rebuild,
                                    rx, ry, rz, q, typ_in, has_lj_type, s6t, s12t,
                                    excl_mask, atom_is_sol,
                                    box::Union{NTuple{3,T},AbstractVector{T}},
                                    ::Val{LJK}, ::Val{CHARGED}, ::Val{CHECK_REB}) where {T,LJK,CHARGED,CHECK_REB}
    @inbounds begin
        if CHECK_REB && need_rebuild[1] == Int32(0)
            return
        end
        counts[CL_ERR] != Int32(0) && return
        S = blockIdx().x
        S > alloc_cnt[1] && return
    end
    tid = threadIdx().x - Int32(1) # 0..63

    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz); q = CUDA.Const(q)
    typ_in = CUDA.Const(typ_in); has_lj_type = CUDA.Const(has_lj_type)
    s6t = CUDA.Const(s6t); s12t = CUDA.Const(s12t)
    excl_mask = CUDA.Const(excl_mask); atom_is_sol = CUDA.Const(atom_is_sol); sup_ids = CUDA.Const(sup_ids)

    sk   = CuStaticSharedArray(UInt32, 64)
    si   = CuStaticSharedArray(Int32,  64)
    sx   = CuStaticSharedArray(T, 64)
    sy   = CuStaticSharedArray(T, 64)
    sz   = CuStaticSharedArray(T, 64)
    sbox = CuStaticSharedArray(T, 6)

    big_c = T(1e6); big_b = T(1e9)
    a0 = (S - Int32(1)) << Int32(6)
    @inbounds id = sup_ids[a0 + tid + Int32(1)]
    if id != Int32(0)
        @inbounds begin
            x = force_coordinate(rx[id], Lx)
            y = force_coordinate(ry[id], Ly)
            z = force_coordinate(rz[id], Lz)
        end
        x0 = x; x1 = x; y0 = y; y1 = y; z0 = z; z1 = z
    else
        x = big_c; y = big_c; z = big_c
        x0 = big_b; x1 = -big_b; y0 = big_b; y1 = -big_b; z0 = big_b; z1 = -big_b
    end
    @inbounds begin; sx[tid + Int32(1)] = x; sy[tid + Int32(1)] = y; sz[tid + Int32(1)] = z; end

    for off in (1, 2, 4, 8, 16)
        x0 = min(x0, shfl_xor_sync(0xffffffff, x0, off)); x1 = max(x1, shfl_xor_sync(0xffffffff, x1, off))
        y0 = min(y0, shfl_xor_sync(0xffffffff, y0, off)); y1 = max(y1, shfl_xor_sync(0xffffffff, y1, off))
        z0 = min(z0, shfl_xor_sync(0xffffffff, z0, off)); z1 = max(z1, shfl_xor_sync(0xffffffff, z1, off))
    end
    if tid == Int32(0)
        @inbounds begin; sbox[1] = x0; sbox[2] = x1; sbox[3] = y0; sbox[4] = y1; sbox[5] = z0; sbox[6] = z1; end
    end
    sync_threads()
    if tid == Int32(32)
        @inbounds begin
            sbox[1] = min(sbox[1], x0); sbox[2] = max(sbox[2], x1)
            sbox[3] = min(sbox[3], y0); sbox[4] = max(sbox[4], y1)
            sbox[5] = min(sbox[5], z0); sbox[6] = max(sbox[6], z1)
        end
    end
    sync_threads()

    @inbounds begin
        bx0 = sbox[1]; bx1 = sbox[2]; by0 = sbox[3]; by1 = sbox[4]; bz0 = sbox[5]; bz1 = sbox[6]
    end
    if tid == Int32(0)
        @inbounds begin
            sbb_c[S] = (T(0.5) * (bx0 + bx1), T(0.5) * (by0 + by1), T(0.5) * (bz0 + bz1), zero(T))
            sbb_r[S] = (T(0.5) * (bx1 - bx0), T(0.5) * (by1 - by0), T(0.5) * (bz1 - bz0), zero(T))
        end
    end

    invx = T(64) / max(bx1 - bx0, T(1e-5))
    invy = T(64) / max(by1 - by0, T(1e-5))
    invz = T(64) / max(bz1 - bz0, T(1e-5))
    @inbounds if id != Int32(0)
        ux = UInt32(clamp(unsafe_trunc(Int32, floor((x - bx0) * invx)), Int32(0), Int32(63)))
        uy = UInt32(clamp(unsafe_trunc(Int32, floor((y - by0) * invy)), Int32(0), Int32(63)))
        uz = UInt32(clamp(unsafe_trunc(Int32, floor((z - bz0) * invz)), Int32(0), Int32(63)))
        sk[tid + Int32(1)] = (_cm_part1by2_6(ux) << UInt32(2)) | (_cm_part1by2_6(uy) << UInt32(1)) | _cm_part1by2_6(uz)
        si[tid + Int32(1)] = tid + Int32(1)
    else
        sk[tid + Int32(1)] = typemax(UInt32)
        si[tid + Int32(1)] = Int32(0)
    end
    sync_threads()
    _cm_bitonic_sort_u32!(sk, si, Int32(64), tid, Int32(64))

    aslot = a0 + tid + Int32(1)
    @inbounds loc = si[tid + Int32(1)]
    x0 = big_b; x1 = -big_b; y0 = big_b; y1 = -big_b; z0 = big_b; z1 = -big_b
    flg = Int32(0)
    @inbounds if loc != Int32(0)
        aid = sup_ids[a0 + loc]
        px = sx[loc]; py = sy[loc]; pz = sz[loc]
        ex = excl_mask[aid]
        posq[aslot] = (px, py, pz, CHARGED ? q[aid] : zero(T))
        orig[aslot] = aid
        excl[aslot] = ex
        if LJK == LJ_NONE
            typ_out[aslot] = Int32(0)
        elseif LJK == LJ_MIXED
            typ_out[aslot] = Int32(1)
            ljp_out[aslot] = (s6t[aid], zero(T))
        else
            t = typ_in[aid]
            is_lj = has_lj_type[t] != UInt8(0)
            typ_out[aslot] = is_lj ? t : Int32(0)
            if LJK == LJ_SEPARABLE
                ljp_out[aslot] = is_lj ? (s6t[t], s12t[t]) : (zero(T), zero(T))
            end
        end
        x0 = px; x1 = px; y0 = py; y1 = py; z0 = pz; z1 = pz
        flg = Int32(atom_is_sol[aid]) | ((ex & CM_HAS_LONG_BIT) != UInt64(0) ? Int32(2) : Int32(0))
    else
        posq[aslot] = (big_c, big_c, big_c, zero(T))
        orig[aslot] = Int32(0)
        excl[aslot] = CM_SELF_BIT
        typ_out[aslot] = Int32(0)
        if LJK == LJ_SEPARABLE || LJK == LJ_MIXED
            ljp_out[aslot] = (zero(T), zero(T))
        end
    end

    for off in (1, 2)
        x0 = min(x0, shfl_xor_sync(0xffffffff, x0, off)); x1 = max(x1, shfl_xor_sync(0xffffffff, x1, off))
        y0 = min(y0, shfl_xor_sync(0xffffffff, y0, off)); y1 = max(y1, shfl_xor_sync(0xffffffff, y1, off))
        z0 = min(z0, shfl_xor_sync(0xffffffff, z0, off)); z1 = max(z1, shfl_xor_sync(0xffffffff, z1, off))
        flg |= shfl_xor_sync(0xffffffff, flg, off)
    end
    if (tid & Int32(3)) == Int32(0)
        c4_g = ((S - Int32(1)) << Int32(4)) + (tid >> Int32(2)) + Int32(1)
        @inbounds begin
            bb4_c[c4_g] = x0 < T(1e8) ? (T(0.5) * (x0 + x1), T(0.5) * (y0 + y1), T(0.5) * (z0 + z1), zero(T)) : (big_c, big_c, big_c, zero(T))
            bb4_r[c4_g] = x0 < T(1e8) ? (T(0.5) * (x1 - x0), T(0.5) * (y1 - y0), T(0.5) * (z1 - z0), zero(T)) : (zero(T), zero(T), zero(T), zero(T))
        end
    end
    x0 = min(x0, shfl_xor_sync(0xffffffff, x0, 4)); x1 = max(x1, shfl_xor_sync(0xffffffff, x1, 4))
    y0 = min(y0, shfl_xor_sync(0xffffffff, y0, 4)); y1 = max(y1, shfl_xor_sync(0xffffffff, y1, 4))
    z0 = min(z0, shfl_xor_sync(0xffffffff, z0, 4)); z1 = max(z1, shfl_xor_sync(0xffffffff, z1, 4))
    flg |= shfl_xor_sync(0xffffffff, flg, 4)
    if (tid & Int32(7)) == Int32(0)
        c8_g = ((S - Int32(1)) << Int32(3)) + (tid >> Int32(3)) + Int32(1)
        @inbounds begin
            bb8_c[c8_g] = x0 < T(1e8) ? (T(0.5) * (x0 + x1), T(0.5) * (y0 + y1), T(0.5) * (z0 + z1), zero(T)) : (big_c, big_c, big_c, zero(T))
            bb8_r[c8_g] = x0 < T(1e8) ? (T(0.5) * (x1 - x0), T(0.5) * (y1 - y0), T(0.5) * (z1 - z0), zero(T)) : (zero(T), zero(T), zero(T), zero(T))
            c8_flags[c8_g] = UInt8(flg)
        end
    end
    return
end

# Dispatch column Z-sort on compile-time `Val(smem_cap)` to avoid dynamic SMEM overhead.
function _launch_cm_col_zsort!(cm::CellMatrixEngine{T}, rz, check_reb::Val{CR}) where {T,CR}
    sc = cm.smem_cap
    th = sc <= 512 ? 128 : 256
    bl = (Int(cm.nx), Int(cm.ny))
    args = (cm.sup_ids, cm.sup_meta, cm.col_sbase, cm.col_nsup, cm.alloc_cnt,
            cm.raw_cnt, cm.col_ids, cm.counts, cm.need_rebuild,
            rz, cm.geom, cm.ny, cm.cap_col)
    if sc == 64
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(64), check_reb)
    elseif sc == 128
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(128), check_reb)
    elseif sc == 256
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(256), check_reb)
    elseif sc == 512
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(512), check_reb)
    elseif sc == 1024
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(1024), check_reb)
    elseif sc == 2048
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(2048), check_reb)
    else
        @cuda threads=th blocks=bl _cm_col_zsort_kernel!(args..., Val(4096), check_reb)
    end
    return nothing
end

"""
    enqueue_refresh_posq!(cm::CellMatrixEngine, rx, ry, rz, q)

Fast in-place `posq` coordinate refresh without displacement checks or rebuilds
(for host-scheduled fast steps and small-move MC trial/reject steps).
"""
function enqueue_refresh_posq!(cm::CellMatrixEngine{T}, rx, ry, rz, q) where {T}
    cm.N == 0 && return nothing
    charged = cm.coulomb && q !== nothing
    qq = charged ? q : cm.s6t
    th_r, bl_r = _launch1(cm.max_slots)
    @cuda threads=th_r blocks=bl_r _cm_refresh_posq_only_kernel!(
        cm.posq, cm.counts, cm.orig, cm.alloc_cnt,
        rx, ry, rz, qq, cm.geom, Val(charged),
    )
    return nothing
end

"""
    enqueue_refresh_check!(cm::CellMatrixEngine, rx, ry, rz, q)

Refresh `posq` in place when `cm.skin_eff > 0` and latch `cm.need_rebuild[1] = 1`
if any atom exceeded the triangle-inequality displacement / box-drift threshold.
When `cm.skin_eff == 0`, unconditionally latches `cm.need_rebuild[1] = 1`.
"""
function enqueue_refresh_check!(cm::CellMatrixEngine{T}, rx, ry, rz, q) where {T}
    cm.N == 0 && return nothing
    if cm.skin_eff > zero(T)
        charged = cm.coulomb && q !== nothing
        qq = charged ? q : cm.s6t
        th_r, bl_r = _launch1(cm.max_slots)
        @cuda threads=th_r blocks=bl_r _cm_refresh_check_kernel!(
            cm.posq, cm.need_rebuild, cm.counts,
            cm.orig, cm.ref_x, cm.ref_y, cm.ref_z, cm.ref_box, cm.alloc_cnt,
            rx, ry, rz, qq, cm.geom, cm.nx, cm.ny, cm.rlist, cm.skin_eff,
            Val(charged),
        )
    else
        @cuda threads=1 blocks=1 _cm_request_rebuild_kernel!(cm.need_rebuild)
    end
    return nothing
end

"""
    enqueue_request_rebuild!(cm::CellMatrixEngine)

Device-side 1-thread kernel setting `cm.need_rebuild[1] = 1` (CUDA-graph safe).
"""
function enqueue_request_rebuild!(cm::CellMatrixEngine)
    @cuda threads=1 blocks=1 _cm_request_rebuild_kernel!(cm.need_rebuild)
    return nothing
end

"""
    enqueue_build_only!(cm::CellMatrixEngine, rx, ry, rz, q, typ; save_ref=(cm.skin_eff > 0))

Run the 4-stage `CellMatrix` rebuild unconditionally (inside a conditional graph body
or a host-scheduled `:build` step), skipping per-kernel `need_rebuild` guards.
"""
function enqueue_build_only!(cm::CellMatrixEngine{T}, rx, ry, rz, q, typ;
                             save_ref::Bool=(cm.skin_eff > zero(T))) where {T}
    cm.N == 0 && return nothing
    charged = cm.coulomb && q !== nothing
    qq = charged ? q : cm.s6t
    tt = typ === nothing ? cm.orig : typ

    th_b, bl_b = _launch1(cm.N)
    @cuda threads=th_b blocks=bl_b _cm_bin_kernel!(
        cm.raw_cnt, cm.col_ids, cm.counts, cm.alloc_cnt,
        cm.ref_x, cm.ref_y, cm.ref_z, cm.ref_box, cm.need_rebuild,
        rx, ry, rz, cm.geom, cm.nx, cm.ny, cm.cap_col, cm.rlist,
        Val(save_ref), Val(false),
    )

    _launch_cm_col_zsort!(cm, rz, Val(false))

    @cuda threads=64 blocks=cm.max_sup _cm_submorton_pack_kernel!(
        cm.posq, cm.orig, cm.excl, cm.typ_s, cm.ljp_s,
        cm.bb8_c, cm.bb8_r, cm.bb4_c, cm.bb4_r, cm.sbb_c, cm.sbb_r, cm.c8_flags,
        cm.sup_ids, cm.alloc_cnt, cm.counts, cm.need_rebuild,
        rx, ry, rz, qq, tt, cm.has_lj_type, cm.s6t, cm.s12t,
        cm.excl_mask, cm.atom_is_sol, cm.geom,
        Val(cm.ljk), Val(charged), Val(false),
    )

    @cuda threads=160 blocks=cm.max_sup _cm_aabb_exact_kernel!(
        cm.tile_ent, cm.tile_im16, cm.tile_sl16, cm.tile_cnt, cm.counts, cm.need_rebuild,
        cm.posq, cm.bb8_c, cm.bb8_r, cm.bb4_c, cm.bb4_r, cm.sbb_c, cm.sbb_r, cm.c8_flags,
        cm.orig, cm.excl, cm.long_exo, cm.long_exj,
        cm.col_sbase, cm.col_nsup, cm.sup_meta, cm.alloc_cnt, cm.geom,
        cm.nx, cm.ny, cm.cap_t, cm.rlist,
        Val(cm.has_long_excl), Val(false),
    )
    return nothing
end

"""
    enqueue_prepare!(cm::CellMatrixEngine, rx, ry, rz, q, typ)

Enqueue the GPU-side prepare pipeline (zero host synchronization, CUDA-graph safe).
When `cm.skin_eff > 0`, non-rebuild steps refresh `posq` in place and skip rebuilding;
when `cm.skin_eff == 0` (or displacement / box guard triggers), runs the full 2D-column
bin, Z-sort, 3D-Morton pack, and 5-column exact-pruned AABB tile build.
"""
function enqueue_prepare!(cm::CellMatrixEngine{T}, rx, ry, rz, q, typ) where {T}
    cm.N == 0 && return nothing
    charged = cm.coulomb && q !== nothing
    qq = charged ? q : cm.s6t
    tt = typ === nothing ? cm.orig : typ
    use_skin = cm.skin_eff > zero(T)

    if use_skin
        th_r, bl_r = _launch1(cm.max_slots)
        @cuda threads=th_r blocks=bl_r _cm_refresh_check_kernel!(
            cm.posq, cm.need_rebuild, cm.counts,
            cm.orig, cm.ref_x, cm.ref_y, cm.ref_z, cm.ref_box, cm.alloc_cnt,
            rx, ry, rz, qq, cm.geom, cm.nx, cm.ny, cm.rlist, cm.skin_eff,
            Val(charged),
        )
    end

    th_b, bl_b = _launch1(cm.N)
    @cuda threads=th_b blocks=bl_b _cm_bin_kernel!(
        cm.raw_cnt, cm.col_ids, cm.counts, cm.alloc_cnt,
        cm.ref_x, cm.ref_y, cm.ref_z, cm.ref_box, cm.need_rebuild,
        rx, ry, rz, cm.geom, cm.nx, cm.ny, cm.cap_col, cm.rlist,
        Val(use_skin), Val(use_skin),
    )

    _launch_cm_col_zsort!(cm, rz, Val(use_skin))

    @cuda threads=64 blocks=cm.max_sup _cm_submorton_pack_kernel!(
        cm.posq, cm.orig, cm.excl, cm.typ_s, cm.ljp_s,
        cm.bb8_c, cm.bb8_r, cm.bb4_c, cm.bb4_r, cm.sbb_c, cm.sbb_r, cm.c8_flags,
        cm.sup_ids, cm.alloc_cnt, cm.counts, cm.need_rebuild,
        rx, ry, rz, qq, tt, cm.has_lj_type, cm.s6t, cm.s12t,
        cm.excl_mask, cm.atom_is_sol, cm.geom,
        Val(cm.ljk), Val(charged), Val(use_skin),
    )

    @cuda threads=160 blocks=cm.max_sup _cm_aabb_exact_kernel!(
        cm.tile_ent, cm.tile_im16, cm.tile_sl16, cm.tile_cnt, cm.counts, cm.need_rebuild,
        cm.posq, cm.bb8_c, cm.bb8_r, cm.bb4_c, cm.bb4_r, cm.sbb_c, cm.sbb_r, cm.c8_flags,
        cm.orig, cm.excl, cm.long_exo, cm.long_exj,
        cm.col_sbase, cm.col_nsup, cm.sup_meta, cm.alloc_cnt, cm.geom,
        cm.nx, cm.ny, cm.cap_t, cm.rlist,
        Val(cm.has_long_excl), Val(use_skin),
    )
    return nothing
end
