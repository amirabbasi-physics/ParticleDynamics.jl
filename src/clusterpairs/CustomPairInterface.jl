# =========================
#   Pluggable `:cluster` Short-Range Pair Functor Interface & Per-Channel Exclusions
# =========================
# Defines the open device-inlined trait contract (`AbstractClusterPairFunctor`) allowing any
# custom or external short-range pair potential (exponential exchange, damped C6/C8, Buckingham,
# Mie, Yukawa, coarse-grained splines, tabulated multi-species potentials) to execute natively
# inside ClusterPairs's warp-shuffle, SoA `fc_i64`, `posq`, RESPA, and NPT super-batch engine.
# Built-in Lennard-Jones uses the zero-byte singleton `BuiltinLJFunctor` (compile-time dead branch).

"""
    AbstractClusterPairFunctor

Supertype for pluggable short-range pair potentials executed directly inside `:cluster`
GPU kernels with full warp-shuffle reduction, SoA `fc_i64`, `posq`, and exclusion masking.

Required methods:
- [`cluster_pair_cutoff`](@ref)`(pf, st) -> Real`
- `@inline `[`cluster_pair_eval`](@ref)`(pf, data, step_data, ci, cj, r2::T, rinv::T, ::Val{DO_E}) -> (f_over_r::T, e::T)`

Optional methods:
- [`cluster_pair_data`](@ref)`(pf, st, ::Type{T}) -> Any` (default `nothing`)
- [`cluster_pair_step_data`](@ref)`(pf, run) -> Any` (default `nothing`)
- [`cluster_pair_fingerprint`](@ref)`(pf, st) -> Any`
- [`cluster_pair_slot_type`](@ref)`(pf, ::Type{T}) -> DataType` (default `Int32`)
- `@inline `[`cluster_pair_pack_atom`](@ref)`(pf, data, atom_idx::Int32, typeid::Int32, ::Type{T})` (default `typeid`)
- `@inline `[`cluster_pair_restore`](@ref)`(pf, data, step_data, ci, cj, r2::T, rinv::T, scale::T, ::Val{DO_E}) -> (f_over_r::T, e::T)`
- [`cluster_pair_nchannels`](@ref)`(pf) -> Int` (default `1`) and
  `@inline `[`cluster_pair_restore_channels`](@ref)`(pf, data, step_data, ci, cj, r2::T, rinv::T, scales::NTuple{K,T}, ::Val{DO_E})`
"""
abstract type AbstractClusterPairFunctor end

"""Zero-byte sentinel functor selecting ClusterPairs's built-in Lennard-Jones kernels."""
struct BuiltinLJFunctor <: AbstractClusterPairFunctor end

"""Maximum short-range pair cutoff `r_c > 0` for `pf`."""
function cluster_pair_cutoff end
cluster_pair_cutoff(pf::AbstractClusterPairFunctor) = cluster_pair_cutoff(pf, nothing)
cluster_pair_cutoff(::BuiltinLJFunctor, st) = 0.0

"""Host-constructed, GPU-adaptable static parameter payload for `pf` (default `nothing`)."""
cluster_pair_data(::AbstractClusterPairFunctor, st, ::Type{T}) where {T} = nothing

"""Optional live per-step device views (e.g. dynamic `q(t)/μ(t)/s6(t)/α(t)`) forwarded to `cluster_pair_eval`."""
cluster_pair_step_data(::AbstractClusterPairFunctor, run) = nothing

"""Host fingerprint value hashed into `StateEngine` to detect functor parameter changes."""
cluster_pair_fingerprint(pf::AbstractClusterPairFunctor, st) =
    isbitstype(typeof(pf)) ? (typeof(pf), pf) : (typeof(pf), objectid(pf))

"""Element type stored per cluster slot in `eng.pf_slot_ctx` (default `Int32`)."""
cluster_pair_slot_type(::AbstractClusterPairFunctor, ::Type{T}) where {T} = Int32

"""Pack per-atom metadata into a cluster slot during list build/pack (default: `typeid`)."""
@inline cluster_pair_pack_atom(::AbstractClusterPairFunctor, data, atom_idx::Int32,
                               typeid::Int32, ::Type{T}) where {T} = typeid

"""Device-inlined pair evaluator returning `(f_over_r::T, e::T)` where `F_i = f_over_r * (r_i - r_j)`."""
function cluster_pair_eval end

"""Device-inlined scaled pair evaluator for 1-2/1-3/1-4 restoration (default: `scale * cluster_pair_eval`)."""
@inline function cluster_pair_restore(pf::AbstractClusterPairFunctor, data, step_data,
                                      ci, cj, r2::T, rinv::T, scale::T,
                                      ve::Val{DO_E}) where {T,DO_E}
    scale == zero(T) && return zero(T), zero(T)
    f, e = cluster_pair_eval(pf, data, step_data, ci, cj, r2, rinv, ve)
    return scale * f, scale * e
end

"""Number of independent 1-2/1-3/1-4 exclusion scaling channels supported by `pf` (default `1`)."""
cluster_pair_nchannels(::AbstractClusterPairFunctor) = 1

"""Device-inlined multi-channel exclusion restore accepting per-channel `scales::NTuple{K,T}`."""
@inline function cluster_pair_restore_channels(pf::AbstractClusterPairFunctor, data, step_data,
                                               ci, cj, r2::T, rinv::T, scales::NTuple{1,T},
                                               ve::Val{DO_E}) where {T,DO_E}
    return cluster_pair_restore(pf, data, step_data, ci, cj, r2, rinv, scales[1], ve)
end

# ---------- Per-Channel 1-2 / 1-3 / 1-4 Exclusion Table ----------

"""
    CustomChannelExclusions{K,T,VI,VS}

Device-resident list of masked bonded/1-3/1-4 atom pairs `(pi[k], pj[k])` carrying an
independent `K`-channel scaling tuple `scales[k]::NTuple{K,T}` (e.g., separate exchange,
dispersion, and short-range induction scaling) aligned with ClusterPairs's shared tile mask.
"""
struct CustomChannelExclusions{K,T,VI<:AbstractVector{Int32},VS<:AbstractVector{NTuple{K,T}}}
    pi::VI
    pj::VI
    scales::VS
end

_PTAdapt.adapt_structure(to, ex::CustomChannelExclusions{K,T}) where {K,T} =
    CustomChannelExclusions{K,T,typeof(_PTAdapt.adapt(to, ex.pi)),typeof(_PTAdapt.adapt(to, ex.scales))}(
        _PTAdapt.adapt(to, ex.pi), _PTAdapt.adapt(to, ex.pj), _PTAdapt.adapt(to, ex.scales))

"""
    channel_exclusion_rows(T, N, bonded, exceptions; coulomb=false, typ=nothing, channel_scales=())
        -> (exceptions_csr, corrections, channel_ex)

Build ClusterPairs's shared tile-mask CSR `(exo, exj, exs, exlj)` AND an aligned
[`CustomChannelExclusions`](@ref) table for multi-channel 1-2/1-3/1-4 scaling (`channel_scales`
is a collection of `(i, j, scales::NTuple{K,<:Real})`). Every pair in `bonded`, `exceptions`,
or `channel_scales` is masked in the cluster tile, and every pair with any nonzero channel
scale is stored in `channel_ex` for restoration via [`cluster_pair_restore_channels`](@ref).
"""
function channel_exclusion_rows(::Type{T}, N::Integer, bonded, exceptions;
                                coulomb::Bool=false, typ=nothing, channel_scales=()) where {T}
    key(i, j) = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
    B = Set{Tuple{Int32,Int32}}(key(i, j) for (i, j) in bonded)
    C = Dict{Tuple{Int32,Int32},Float64}(key(i, j) => Float64(s) for (i, j, s) in exceptions)
    K = isempty(channel_scales) ? 1 : length(first(channel_scales)[3])
    CH = Dict{Tuple{Int32,Int32},NTuple{K,T}}()
    for (i, j, sc) in channel_scales
        length(sc) == K || throw(ArgumentError("All channel_scales tuples must have length K=$K."))
        CH[key(i, j)] = NTuple{K,T}(T.(sc))
    end
    allkeys = sort!(collect(union(B, keys(C), keys(CH))))
    pairs = Vector{Tuple{Int32,Int32,Float64,Float64}}(undef, length(allkeys))
    restore = Tuple{Int32,Int32}[]
    ch_i = Int32[]; ch_j = Int32[]; ch_s = NTuple{K,T}[]
    z_tup = ntuple(_ -> zero(T), Val(K))
    one_tup = ntuple(_ -> one(T), Val(K))
    for (idx, k) in enumerate(allkeys)
        hasc = haskey(C, k)
        sc = hasc ? C[k] : (coulomb ? 1.0 : 0.0)
        (!hasc && coulomb) && push!(restore, k)
        s_tup = haskey(CH, k) ? CH[k] : (k in B ? z_tup : one_tup)
        any_nz = any(!iszero, s_tup)
        if any_nz
            push!(ch_i, k[1]); push!(ch_j, k[2]); push!(ch_s, s_tup)
        end
        pairs[idx] = (k[1], k[2], sc, any_nz ? 1.0 : 0.0)
    end
    rows(v) = isempty(v) ? nothing : (CuVector{Int32}(first.(v)), CuVector{Int32}(last.(v)))
    exo, exj, exs, exlj = _exception_rows_lj(T, Int(N), pairs)
    ch_ex = isempty(ch_i) ? nothing :
            CustomChannelExclusions{K,T,CuVector{Int32},CuVector{NTuple{K,T}}}(
                CuVector{Int32}(ch_i), CuVector{Int32}(ch_j), CuVector{NTuple{K,T}}(ch_s))
    return (exo, exj, exs, exlj), (coul_shift=rows(restore), typ=typ), ch_ex
end

# ---------- Adapter Bridging Existing `AbstractPairPotential` onto `:cluster` ----------

struct _AdaptedPairData{D,FC,FE}
    inner::D
    ctx_fn::FC
    eval_fn::FE
end

_PTAdapt.adapt_structure(to, d::_AdaptedPairData) =
    _AdaptedPairData(_PTAdapt.adapt(to, d.inner), d.ctx_fn, d.eval_fn)

"""
    PairPotentialClusterAdapter{P} <: AbstractClusterPairFunctor

Zero-overhead adapter bridging any existing `SimulationCore.AbstractPairPotential` (`MorsePotential`,
`YukawaPotential`, or user-defined pair potentials) onto ClusterPairs's `:cluster` GPU kernels.
"""
struct PairPotentialClusterAdapter{P} <: AbstractClusterPairFunctor
    pot::P
end

function _simcore_mod()
    pm = parentmodule(@__MODULE__)
    return getfield(pm, :SimulationCore)
end

cluster_pair_cutoff(a::PairPotentialClusterAdapter, st) = _simcore_mod().pair_cutoff(a.pot)

function cluster_pair_data(a::PairPotentialClusterAdapter, st, ::Type{T}) where {T}
    sc = _simcore_mod()
    return _AdaptedPairData(sc.pair_data(a.pot, st), sc.pair_context, sc.pair_eval)
end

cluster_pair_fingerprint(a::PairPotentialClusterAdapter, st) = _simcore_mod().pair_fingerprint(a.pot)
cluster_pair_slot_type(::PairPotentialClusterAdapter, ::Type{T}) where {T} = Int32

@inline cluster_pair_pack_atom(::PairPotentialClusterAdapter, data, atom_idx::Int32,
                               typeid::Int32, ::Type{T}) where {T} = atom_idx

@inline function cluster_pair_eval(a::PairPotentialClusterAdapter, data::_AdaptedPairData,
                                   step_data, ci::Int32, cj::Int32, r2::T, rinv::T,
                                   ::Val{DO_E}) where {T,DO_E}
    ctx = data.ctx_fn(a.pot, data.inner, ci)
    inside, f, u = data.eval_fn(a.pot, data.inner, ctx, cj, r2)
    return ifelse(inside, f, zero(T)), ifelse(inside, u, zero(T))
end

# ---------- Engine Setup Helpers (Anchor Grouping & Constant Small-Table Tuple) ----------

function _build_cluster_anchor(N::Int, exo, exj, anchor_hint)
    has_ex = exo !== nothing && exj !== nothing && !isempty(exj)
    (N <= 0 || (anchor_hint === nothing && !has_ex)) && return nothing
    anc = Int32[Int32(i) for i in 1:N]
    is_parent = falses(N)
    if anchor_hint !== nothing
        @inbounds for (ch, pa) in anchor_hint
            c = Int(ch); p = Int(pa)
            if 1 <= c <= N && 1 <= p <= N && c != p && anc[c] == c && anc[p] == p && !is_parent[c]
                anc[c] = Int32(p)
                is_parent[p] = true
            end
        end
    end
    if has_ex
        exo_h = Array(exo); exj_h = Array(exj)
        if length(exo_h) == N + 1
            vis = falses(N)
            q = Int[]
            @inbounds for i in 1:N
                (vis[i] || exo_h[i + 1] <= exo_h[i]) && continue
                empty!(q); push!(q, i); vis[i] = true; head = 1
                while head <= length(q)
                    u = q[head]; head += 1
                    for k in Int(exo_h[u]):(Int(exo_h[u + 1]) - 1)
                        v = Int(exj_h[k])
                        if 1 <= v <= N && !vis[v]
                            vis[v] = true; push!(q, v)
                        end
                    end
                end
                if 2 <= length(q) <= 4
                    root = Int32(0); ok = true
                    for v in q
                        av = Int(anc[v])
                        if av != v
                            (av in q) || (ok = false; break)
                            root == Int32(0) ? (root = Int32(av)) : (root == Int32(av) || (ok = false; break))
                        elseif is_parent[v]
                            root == Int32(0) ? (root = Int32(v)) : (root == Int32(v) || (ok = false; break))
                        end
                    end
                    if ok
                        r = root != Int32(0) ? root : Int32(q[1])
                        for v in q; anc[v] = r; end
                        is_parent[Int(r)] = true
                    end
                end
            end
        end
    end
    return any(i -> anc[i] != Int32(i), 1:N) ? anc : nothing
end

function _make_ljp2_const_tuple(ljp2_h::Vector{NTuple{2,Float32}}, n_act::Int)
    (1 <= n_act <= 4) || return nothing
    nn = n_act * n_act
    length(ljp2_h) >= nn || return nothing
    if nn <= 4
        return ntuple(k -> k <= nn ? (@inbounds ljp2_h[k]) : (0.0f0, 0.0f0), Val(4))
    else
        return ntuple(k -> k <= nn ? (@inbounds ljp2_h[k]) : (0.0f0, 0.0f0), Val(16))
    end
end

# Zero-initialized device vector for arbitrary isbits element type `E` (including structs without `zero(E)`),
# ensuring padding slots never trigger `compute-sanitizer --tool initcheck` uninitialized-read errors.
function _alloc_zero_cuvec(::Type{E}, n::Int) where {E}
    v = CuVector{E}(undef, n)
    nb = sizeof(v)
    if nb > 0
        GC.@preserve v CUDA.memset(convert(CUDA.CuPtr{UInt8}, pointer(v)), UInt8(0), nb)
    end
    return v
end

function _separable(table, n::Int)
    Ttab = eltype(eltype(table))
    rtol = Ttab === Float64 ? 1e-6 : 2e-5
    c6 = [Float64(table[(a - 1) * n + b][1]) for a in 1:n, b in 1:n]
    c12 = [Float64(table[(a - 1) * n + b][2]) for a in 1:n, b in 1:n]
    rc2 = [Float64(table[(a - 1) * n + b][3]) for a in 1:n, b in 1:n]
    esh = [Float64(table[(a - 1) * n + b][4]) for a in 1:n, b in 1:n]
    any(<(0), [c6[a, a] for a in 1:n]) && return nothing
    any(<(0), [c12[a, a] for a in 1:n]) && return nothing
    s6 = sqrt.([c6[a, a] for a in 1:n]); s12 = sqrt.([c12[a, a] for a in 1:n])
    rcs = unique(rc2[a, b] for a in 1:n, b in 1:n if c6[a, b] != 0 || c12[a, b] != 0)
    length(rcs) <= 1 || return nothing
    for a in 1:n, b in 1:n
        isapprox(c6[a, b], s6[a] * s6[b]; rtol=rtol, atol=0.0) || return nothing
        isapprox(c12[a, b], s12[a] * s12[b]; rtol=rtol, atol=0.0) || return nothing
    end
    rc2_u = isempty(rcs) ? 0.0 : rcs[1]
    if any(!iszero, esh)
        rc2_u > 0.0 || return nothing
        irc6_u = 1.0 / rc2_u^3
        for a in 1:n, b in 1:n
            if c6[a, b] == 0.0 && c12[a, b] == 0.0
                esh[a, b] == 0.0 || return nothing
            else
                esh_exp = (c12[a, b] * irc6_u - c6[a, b]) * irc6_u
                e_mag = max(abs(c12[a, b] * irc6_u * irc6_u), abs(c6[a, b] * irc6_u), abs(esh_exp))
                abs(esh[a, b] - esh_exp) <= 1e-5 * e_mag || return nothing
            end
        end
    end
    return s6, s12, rc2_u
end
