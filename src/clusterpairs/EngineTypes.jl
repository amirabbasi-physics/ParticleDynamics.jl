# =========================
#   ClusterPairEngine: Struct, Active LJ Compaction, Device Capability Cache & Setup
# =========================

"""
    ClusterPairEngine

Cluster-pair nonbonded engine for one 3D state: the list, the LJ
description (kind, type table or per-type separable factors) and the Coulomb
polynomial. The list is rebuilt when a particle moved more than half the skin
since the build and re-pruned when it moved more than half the prune buffer
since the last prune. `rmax` is the largest interaction cutoff; the list
radius is `rmax + skin` and the prune radius `rmax + prune_buffer`.
"""
mutable struct ClusterPairEngine{T,CP,DP,SW}
    list::ClusterPairList{T}
    ljk::Int
    lj_excluded::Bool
    ljp::CuVector{NTuple{4,T}}
    lb_ljp::CuVector{NTuple{4,T}}
    ntypes::Int32
    s6t::CuVector{T}
    s12t::CuVector{T}
    lrc2u::T
    irc6::T
    coulomb::Bool
    coul::CP
    selfc::T
    rmax::T
    skin::T
    prune_buffer::T
    exo::Union{Nothing,CuVector{Int32}}
    exj::Union{Nothing,CuVector{Int32}}
    exs::Union{Nothing,CuVector{T}}
    exlj::Union{Nothing,CuVector{T}}
    fc::CuMatrix{T}
    fc_i64::CuMatrix{Int64}
    use_fixed64::Bool
    fixed_scale::Float32
    inv_fixed_scale::Float64
    Ec::CuVector{T}
    Vc::CuMatrix{T}
    source::Any            # identity of the objects the engine was built from
    corrections::Any       # nothing or bond-exclusion corrections (see `bond_exclusion_rows`)
    vtrace::CuVector{Float64}   # virial-trace accumulator Σ r·f of trace passes (barostat sampling)
    E_scalar::CuVector{Float64} # total direct-space potential energy accumulator (`Val(:scalar)` mode)
    dispersion::Bool            # lattice dispersion: the c6 term is split, the mesh carries its long range
    disp::DP                    # DispersionPolynomial (inert when `dispersion == false`)
    dselfc::T                   # Φ₆(0): self energy +½ Φ₆(0) s6ᵢ² per particle
    ljsw::SW                    # C² short-range LJ switch (`LJClusterSwitch`, inert when MODE == 0)
    same_rc::Bool               # true when active LJ (and dispersion) cutoff matches coul.rc2
    n_coul_nz::Int32            # count of exception pairs with nonzero Coulomb scale (launch bound)
    n_lj_nz::Int32              # count of exception pairs with nonzero LJ scale (launch bound)
    lj_uniform::NTuple{4,T}     # uniform (c6, c12, rc2, esh) when ljk == LJ_UNIFORM
    has_lj_t::CuVector{UInt8}   # per-type 1/0 flag: 1 iff type has any nonzero LJ/esh entry
    has_zero_lj::Bool           # true iff system mixes LJ-active and zero-LJ types
    typ_map::CuVector{Int32}    # raw type 1..ntypes -> 0 (zero-LJ) or 1..n_act (deduplicated active LJ)
    n_act::Int32                # count of distinct active LJ types
    ljk_act::Int                # effective LJ kind after active compaction (promotes n_act<=32 to LJ_TABLE_SHARED)
    ljp_act::CuVector{NTuple{4,T}}        # compacted n_act×n_act LJ pair table
    ljp2_act::CuVector{NTuple{2,Float32}} # pre-folded (6*c6 or c6, 12*c12) for LDG.64 SLJP2 copy
    lb_ljp_act::CuVector{NTuple{2,T}}     # compacted n_act LB (0.5*σ, √(4ε)) table (8B LDG.64 on F32)
    s6t_act::CuVector{T}                  # compacted n_act √c6_aa dispersion weights
    sljp2_scalar_ok::Bool                 # true iff Val(:scalar) can reconstruct (c6, c12, esh) from ljp2_act
    coul_tab::Union{Nothing,PiecewiseCubicTableF32{<:CuVector{NTuple{4,Float32}}}}
    disp_tab::Union{Nothing,PiecewiseCubicTableF32{<:CuVector{NTuple{4,Float32}}}}
end

# ---------- LJ table analysis, active compaction & fixed64 scaling ----------

function _analyze_lj_types_cp(table, ntypes::Int, has_disp::Bool)
    has_lj = fill(UInt8(0), ntypes)
    @inbounds for a in 1:ntypes
        active = false
        for b in 1:ntypes
            c6, c12, _, esh = table[(a - 1) * ntypes + b]
            c6b, c12b, _, eshb = table[(b - 1) * ntypes + a]
            if c6 != 0 || c12 != 0 || esh != 0 || c6b != 0 || c12b != 0 || eshb != 0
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
        if table[(a - 1) * ntypes + b] != ref
            uniform = false
            break
        end
    end
    s6_u = (uniform && has_disp && Float64(ref[1]) >= 0.0) ? sqrt(Float64(ref[1])) : 0.0
    return has_lj, uniform, (Float64(ref[1]), Float64(ref[2]), Float64(ref[3]), Float64(ref[4])), s6_u
end

function _find_active_lj_types(ljp_host, n::Int, has_lj_h::Vector{UInt8},
                               s6_host::AbstractVector, has_disp::Bool)
    tmap_h = zeros(Int32, max(n, 1))
    act = Int[]
    @inbounds for a in 1:n
        has_lj_h[a] == UInt8(1) || continue
        dup = 0
        for (k, b) in enumerate(act)
            same = true
            if has_disp && length(s6_host) >= n && s6_host[a] != s6_host[b]
                same = false
            end
            if same
                for c in 1:n
                    if ljp_host[(a - 1) * n + c] != ljp_host[(b - 1) * n + c] ||
                       ljp_host[(c - 1) * n + a] != ljp_host[(c - 1) * n + b]
                        same = false
                        break
                    end
                end
            end
            if same
                dup = k
                break
            end
        end
        if dup > 0
            tmap_h[a] = Int32(dup)
        else
            push!(act, a)
            tmap_h[a] = Int32(length(act))
        end
    end
    return tmap_h, act
end

function _compute_fixed64_scale(lj, coulomb)
    f_char = 0.0
    if lj !== nothing
        if haskey(lj, :mixed)
            m = lj.mixed
            e = abs(Float64(m.epsilon))
            if e > 0.0
                sig_h = Array(m.sigma)
                s_min = Inf
                for s in sig_h
                    sf = Float64(s)
                    (sf > 0.0 && sf < s_min) && (s_min = sf)
                end
                isfinite(s_min) && (f_char = max(f_char, e / s_min))
            end
        elseif haskey(lj, :sigma) && haskey(lj, :epsilon)
            sig = lj.sigma; eps = lj.epsilon
            for k in eachindex(sig, eps)
                s = Float64(sig[k]); e = abs(Float64(eps[k]))
                (s > 0.0 && e > 0.0) && (f_char = max(f_char, e / s))
            end
        elseif haskey(lj, :table)
            for entry in lj.table
                c6 = abs(Float64(entry[1])); c12 = abs(Float64(entry[2])); rc2 = Float64(entry[3])
                if c6 > 0.0 && c12 > 0.0
                    s = (c12 / c6)^(1.0 / 6.0)
                    e = (c6 * c6) / (4.0 * c12)
                    (isfinite(s) && s > 0.0 && isfinite(e)) && (f_char = max(f_char, e / s))
                elseif c12 > 0.0 && rc2 > 0.0
                    f_char = max(f_char, c12 / (rc2^6 * sqrt(rc2)))
                elseif c6 > 0.0 && rc2 > 0.0
                    f_char = max(f_char, c6 / (rc2^3 * sqrt(rc2)))
                end
            end
        end
    end
    if coulomb !== nothing
        C = abs(Float64(coulomb.C))
        rc2 = Float64(coulomb.rc2)
        if C > 0.0 && rc2 > 0.0
            f_char = max(f_char, C / rc2)
        end
    end
    if !isfinite(f_char) || f_char <= 0.0 || (1e-3 <= f_char <= 1e5)
        return FIXED64_SCALE, ldexp(1.0, -30)
    end
    p = clamp(round(Int, 30.0 - log2(f_char)), -120, 120)
    return ldexp(1.0f0, p), ldexp(1.0, -p)
end

# Compact active LJ types (`has_lj_h[a] == 1`) into `1..n_act` in first-seen order with bit-exact
# identical-row deduplication, mapping all zero-LJ types directly to `Int32(0)`.
function _compact_lj_types_cp(::Type{T}, ljp_host::Vector{NTuple{4,T}}, n::Int,
                              has_lj_h::Vector{UInt8}, s6_host::Vector{T},
                              lb_host::Vector{NTuple{4,T}}, ljk::Int, has_disp::Bool) where {T}
    if ljk == LJ_NONE || ljk == LJ_MIXED || isempty(ljp_host)
        tmap_h = Int32[Int32(a) for a in 1:max(n, 1)]
        n_act = ljk == LJ_NONE ? Int32(0) : Int32(n)
        lb_empty = isempty(lb_host) ? [NTuple{2,T}((0, 0))] :
                   NTuple{2,T}[(T(0.5) * e[1], e[2]) for e in lb_host]
        return CuVector{Int32}(tmap_h), n_act, ljk,
               CuVector{NTuple{4,T}}(isempty(ljp_host) ? [NTuple{4,T}((0, 0, 0, 0))] : ljp_host),
               CuVector{NTuple{2,Float32}}([(0.0f0, 0.0f0)]),
               CuVector{NTuple{2,T}}(lb_empty),
               CuVector{T}(isempty(s6_host) ? [zero(T)] : s6_host)
    end
    tmap_h, act = _find_active_lj_types(ljp_host, n, has_lj_h, s6_host, has_disp)
    na = length(act)
    n_act = Int32(na)
    ljp_act_h = Vector{NTuple{4,T}}(undef, max(na * na, 1))
    ljp2_act_h = Vector{NTuple{2,Float32}}(undef, max(na * na, 1))
    if na > 0
        @inbounds for ia in 1:na, ib in 1:na
            e = ljp_host[(act[ia] - 1) * n + act[ib]]
            idx = (ia - 1) * na + ib
            ljp_act_h[idx] = e
            c6f = Float32(e[1]); c12f = Float32(e[2])
            ljp2_act_h[idx] = (has_disp ? c6f : 6.0f0 * c6f, 12.0f0 * c12f)
        end
    else
        ljp_act_h[1] = NTuple{4,T}((0, 0, 0, 0))
        ljp2_act_h[1] = (0.0f0, 0.0f0)
    end
    s6t_act_h = if na > 0 && length(s6_host) >= n
        T[s6_host[act[ia]] for ia in 1:na]
    else
        T[zero(T)]
    end
    lb_act_h = if na > 0 && length(lb_host) >= n
        NTuple{2,T}[(T(0.5) * lb_host[act[ia]][1], lb_host[act[ia]][2]) for ia in 1:na]
    else
        NTuple{2,T}[NTuple{2,T}((0, 0))]
    end
    ljk_act = if (ljk == LJ_TABLE_SHARED || ljk == LJ_LB_SHARED || ljk == LJ_TABLE_GLOBAL || ljk == LJ_SEPARABLE) &&
                 na > 0 && (na * na <= MAX_SHARED_TABLE_ACT)
        LJ_TABLE_SHARED
    else
        ljk
    end
    return CuVector{Int32}(tmap_h), n_act, ljk_act,
           CuVector{NTuple{4,T}}(ljp_act_h), CuVector{NTuple{2,Float32}}(ljp2_act_h),
           CuVector{NTuple{2,T}}(lb_act_h), CuVector{T}(s6t_act_h)
end

# Diagonal √c6_aa and single cutoff² for arbitrary (e.g. Lorentz–Berthelot) LJ pair tables.
function _table_dispersion_weights(table, n::Int)
    c6_diag = [Float64(table[(a - 1) * n + a][1]) for a in 1:n]
    any(<(0), c6_diag) && throw(ArgumentError("Lattice dispersion requires nonnegative diagonal c6 coefficients."))
    rcs = unique(Float64(table[(a - 1) * n + b][3]) for a in 1:n, b in 1:n
                 if table[(a - 1) * n + b][1] != 0 || table[(a - 1) * n + b][2] != 0)
    length(rcs) <= 1 || throw(ArgumentError("Lattice dispersion requires a single cutoff across all active LJ pairs."))
    return sqrt.(c6_diag), isempty(rcs) ? 0.0 : rcs[1]
end

# (√c6, √c12, cutoff²) per type when the table factorises with one cutoff for
# all pairs that interact (and any nonzero energy shifts equal `u(r_c)` so WCA
# tables with custom cutoffs keep their `-ε` shift via table lookup); `nothing` otherwise.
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

"""
    ClusterPairEngine(T, N, box; lj, coulomb, selfc, rmax, skin, prune_buffer, exceptions, lj_excluded, corrections, source)

`lj` is `nothing` or a named tuple `(table=Vector{NTuple{4}}, ntypes)` built by
[`lj_type_table`](@ref); a table that factorises as `c6_ab = s6_a s6_b`,
`c12_ab = s12_a s12_b` with one cutoff runs the separable kernel. `coulomb`
is `nothing` or a [`CoulombPolynomial`](@ref). `exceptions` is `nothing` or
the `(exo, exj, exs)` CSR rows in storage indices. `lj_excluded` drops the
Lennard-Jones term of every pair in those rows; `corrections` (from
`bond_exclusion_rows`) then restores what the shared tile mask removes
beyond the bonded pairs.
"""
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

function ClusterPairEngine(::Type{T}, N::Integer, box::NTuple{3,<:Real}; lj=nothing, coulomb=nothing,
                           selfc::Real=0.0, rmax::Real, skin::Real, prune_buffer::Real=0.5 * skin,
                           exceptions=nothing, lj_excluded::Bool=false, corrections=nothing,
                           source=nothing, dispersion=nothing, dselfc::Real=0.0,
                           ljsw=no_lj_switch(T), force_accumulation::Symbol=:float32,
                           typ=nothing, anchor=nothing) where {T}
    skin >= 0 && prune_buffer >= 0 && prune_buffer <= skin ||
        throw(ArgumentError("cluster pairs need 0 ≤ prune_buffer ≤ skin."))
    force_accumulation in (:float32, :fixed64, :auto) ||
        throw(ArgumentError("force_accumulation must be :float32, :fixed64 or :auto."))
    ljk = LJ_NONE
    ljp = CuVector{NTuple{4,T}}(undef, 1)
    lb_ljp = CuVector{NTuple{4,T}}(undef, 1)
    ljp_host = NTuple{4,T}[]
    lb_host = NTuple{4,T}[]
    s6_host = T[]
    lj_uniform = (zero(T), zero(T), zero(T), zero(T))
    ntypes = Int32(1)
    s6t = CUDA.zeros(T, 1); s12t = CUDA.zeros(T, 1)
    lrc2u = zero(T); irc6 = zero(T)
    has_lj_h = UInt8[0]
    has_disp = dispersion !== nothing
    if lj !== nothing && haskey(lj, :mixed)
        # per-particle σ: s6t holds σ by particle; one entry (4ε, –, factor², shift)
        m = lj.mixed
        ljk = LJ_MIXED
        s6t = m.sigma
        f = Float64(m.factor); e = Float64(m.epsilon)
        esh = Float64(m.energy_shift)   # potential shift, −ε for WCA, or 0
        ljp_host = [NTuple{4,T}((4e, 0.0, f^2, esh))]
        ljp = CuVector{NTuple{4,T}}(ljp_host)
        has_lj_h = UInt8[e != 0.0 ? UInt8(1) : UInt8(0)]
    elseif lj !== nothing
        table = lj.table
        n = Int(lj.ntypes)
        ntypes = Int32(n)
        has_lj_h, is_uniform, ref_u, s6_u = _analyze_lj_types_cp(table, n, has_disp)
        if !any(==(UInt8(1)), has_lj_h)
            ljk = LJ_NONE
        elseif is_uniform
            ljk = LJ_UNIFORM
            lj_uniform = NTuple{4,T}(ref_u)
            lrc2u = lj_uniform[3]
            s6_host = T[has_lj_h[a] == UInt8(1) ? T(s6_u) : zero(T) for a in 1:n]
            s6t = CuVector{T}(s6_host)
            irc6 = (Float64(lrc2u) > 0.0 && (lj_uniform[4] != zero(T) || has_disp)) ? T(1.0 / Float64(lrc2u)^3) : zero(T)
        else
            sep = _separable(table, n)
            if sep !== nothing
                ljk = LJ_SEPARABLE
                s6_host = T.(sep[1])
                s6t = CuVector{T}(s6_host); s12t = CuVector{T}(sep[2])
                lrc2u = T(sep[3])
                # energy shift only when the table carries one (potential-shift modifier)
                irc6 = (sep[3] > 0 && any(x -> x[4] != 0, table)) ? T(1 / sep[3]^3) : zero(T)
            elseif n * n <= MAX_SHARED_TABLE
                ljk = LJ_TABLE_SHARED
            else
                wca = haskey(lj, :wca) && lj.wca
                lb = nothing
                lb_shift = false
                tmap_lb, act_lb = _find_active_lj_types(table, n, has_lj_h, T[], false)
                na_lb = length(act_lb)
                if !wca && na_lb > 0 && na_lb <= MAX_LB_TYPES
                    if haskey(lj, :sigma) && haskey(lj, :epsilon) && haskey(lj, :rcut)
                        lb = detect_lb_table(lj.sigma[act_lb, act_lb], lj.epsilon[act_lb, act_lb],
                                             lj.rcut[act_lb, act_lb]; T=T)
                        lb_shift = haskey(lj, :shift) ? Bool(lj.shift) : any(x -> x[4] != 0, table)
                    else
                        sub_table = NTuple{4,T}[NTuple{4,T}(table[(act_lb[ia] - 1) * n + act_lb[ib]])
                                                for ia in 1:na_lb, ib in 1:na_lb]
                        # row-major layout matching `lj_type_table`
                        sub_flat = Vector{NTuple{4,T}}(undef, na_lb * na_lb)
                        for ia in 1:na_lb, ib in 1:na_lb
                            sub_flat[(ia - 1) * na_lb + ib] = sub_table[ia, ib]
                        end
                        lb3 = _detect_lb_from_table(sub_flat, na_lb; T=T)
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
                    lb_host = Vector{NTuple{4,T}}(undef, n)
                    @inbounds for a in 1:n
                        k = Int(tmap_lb[a])
                        lb_host[a] = k == 0 ? (zero(T), zero(T), zero(T), zero(T)) :
                                              (lb_params[k][1], lb_params[k][2], zero(T), zero(T))
                    end
                    lb_ljp = CuVector{NTuple{4,T}}(lb_host)
                else
                    ljk = LJ_TABLE_GLOBAL
                end
            end
        end
        ljp_host = NTuple{4,T}.(table)
        ljp = CuVector{NTuple{4,T}}(ljp_host)
    end
    coul = coulomb === nothing ? CoulombPolynomial{T,1,1,true}(zero(T), zero(T), one(T), zero(T), false, (zero(T),), (zero(T),)) :
           coulomb
    if exceptions === nothing
        exo, exj, exs, exlj = nothing, nothing, nothing, nothing
    elseif length(exceptions) == 3
        exo, exj, exs = exceptions
        exlj = nothing
    else
        exo, exj, exs, exlj = exceptions
    end
    disp = dispersion === nothing ? no_dispersion(T) : dispersion
    if dispersion !== nothing
        if ljk == LJ_UNIFORM
            isapprox(Float64(lrc2u), Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(Float64(lrc2u)))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            rc2_tab = Float64(lrc2u)
            irc6 = T(1 / rc2_tab^3)
            esh_u = (Float64(lj_uniform[1]) != 0.0 || Float64(lj_uniform[2]) != 0.0) ? T(Float64(lj_uniform[2]) / rc2_tab^6) : zero(T)
            lj_uniform = (lj_uniform[1], lj_uniform[2], lj_uniform[3], esh_u)
            shifted = NTuple{4,T}[let (c6, c12, rc2, _) = entry
                                      esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                                      (T(c6), T(c12), T(rc2), esh)
                                  end for entry in lj.table]
            ljp_host = shifted
            ljp = CuVector{NTuple{4,T}}(shifted)
        elseif ljk == LJ_SEPARABLE
            isapprox(Float64(lrc2u), Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(Float64(lrc2u)))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            rc2_tab = Float64(lrc2u)
            irc6 = T(1 / rc2_tab^3)               # the repulsion shift c12/r_c¹² is always applied
            shifted = NTuple{4,T}[let (c6, c12, rc2, _) = entry
                                      esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                                      (T(c6), T(c12), T(rc2), esh)
                                  end for entry in lj.table]
            ljp_host = shifted
            ljp = CuVector{NTuple{4,T}}(shifted)
        elseif ljk == LJ_TABLE_SHARED || ljk == LJ_TABLE_GLOBAL || ljk == LJ_LB_SHARED
            s6_diag, rc2_tab = _table_dispersion_weights(lj.table, Int(ntypes))
            isapprox(rc2_tab, Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(rc2_tab))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            s6_host = T.(s6_diag)
            s6t = CuVector{T}(s6_host)
            lrc2u = T(rc2_tab)
            irc6 = T(1 / rc2_tab^3)
            shifted = NTuple{4,T}[let (c6, c12, rc2, _) = entry
                                      esh = (rc2 > zero(T) && (c6 != zero(T) || c12 != zero(T))) ? T(Float64(c12) / rc2_tab^6) : zero(T)
                                      (T(c6), T(c12), T(rc2), esh)
                                  end for entry in lj.table]
            ljp_host = shifted
            ljp = CuVector{NTuple{4,T}}(shifted)
        else
            throw(ArgumentError("Lattice dispersion requires uniform or pair-table Lennard-Jones with a single cutoff."))
        end
    end
    same_rc = false
    if coulomb !== nothing
        # Float32 `rcut_pair` stores T(rc), so `Float64(T(rc))^2` can differ from `Float64(rc)^2`
        # by 1 ULP (~1.4e-7); match with the same tolerance used for dispersion cutoff validation.
        rc_rtol = T === Float32 ? 1e-6 : 1e-12
        rc_match(rc2) = isapprox(Float64(rc2), Float64(coul.rc2); rtol=rc_rtol, atol=0.0)
        rc_ok = dispersion === nothing || (rc_match(disp.rc2) && disp.sx == coul.sx)
        if rc_ok && (ljk == LJ_UNIFORM || ljk == LJ_SEPARABLE || ljk == LJ_LB_SHARED)
            same_rc = rc_match(lrc2u)
        elseif rc_ok && (ljk == LJ_TABLE_SHARED || ljk == LJ_TABLE_GLOBAL) && lj !== nothing
            n = Int(ntypes)
            tab = lj.table
            if dispersion === nothing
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
    use_fixed64 = (T === Float32) && (force_accumulation in (:fixed64, :auto))
    fixed_scale, inv_fixed_scale = _compute_fixed64_scale(lj, coulomb)
    n_coul_nz = exs === nothing ? Int32(0) : Int32(count(!iszero, Array(exs)) ÷ 2)
    n_lj_nz = exlj === nothing ? Int32(0) : Int32(count(!iszero, Array(exlj)) ÷ 2)
    has_lj_t = CuVector{UInt8}(has_lj_h)
    has_zero_lj = (ljk != LJ_NONE && ljk != LJ_MIXED) && any(==(UInt8(1)), has_lj_h) && any(==(UInt8(0)), has_lj_h)
    typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act =
        _compact_lj_types_cp(T, ljp_host, Int(ntypes), has_lj_h, s6_host, lb_host, ljk, has_disp)
    # Determine whether Val(:scalar) on LJ_TABLE_SHARED can safely read LDG.64 `ljp2_act`
    # (reconstructing c6, c12, esh in registers) vs falling back to `sljp4` for non-uniform `esh`.
    swm_eng = _lj_switch_mode(ljsw)
    sljp2_scalar_ok = false
    if ljk_act == LJ_TABLE_SHARED && same_rc && coulomb !== nothing && swm_eng != 2
        lrc2u == zero(T) && (lrc2u = coul.rc2)
        if has_disp || swm_eng == 1
            sljp2_scalar_ok = true
        else
            any_esh = any(e -> e[4] != zero(T), ljp_host)
            if !any_esh
                sljp2_scalar_ok = true
            elseif Float64(coul.rc2) > 0.0
                irc6_cand = 1.0 / Float64(coul.rc2)^3
                unif_shift = true
                @inbounds for e in ljp_host
                    c6f = Float64(e[1]); c12f = Float64(e[2]); eshf = Float64(e[4])
                    if c6f == 0.0 && c12f == 0.0
                        eshf == 0.0 || (unif_shift = false; break)
                    else
                        exp_esh = (c12f * irc6_cand - c6f) * irc6_cand
                        emag = max(abs(c12f * irc6_cand * irc6_cand), abs(c6f * irc6_cand), abs(eshf), 1e-30)
                        abs(eshf - exp_esh) <= 2e-5 * emag || (unif_shift = false; break)
                    end
                end
                if unif_shift
                    sljp2_scalar_ok = true
                    irc6 == zero(T) && (irc6 = T(irc6_cand))
                end
            end
        end
    end
    coul_tab = nothing
    disp_tab = nothing
    if T === Float32
        if coulomb !== nothing
            ct_h = _get_or_fit_coul_cubic_f32(coul)
            if ct_h !== nothing
                coul_tab = PiecewiseCubicTableF32(ct_h.nbins, ct_h.inv_h, CuVector{NTuple{4,Float32}}(ct_h.tab))
            end
        end
        if dispersion !== nothing
            dt_h = _get_or_fit_disp_cubic_f32(disp)
            if dt_h !== nothing
                disp_tab = PiecewiseCubicTableF32(dt_h.nbins, dt_h.inv_h, CuVector{NTuple{4,Float32}}(dt_h.tab))
            end
        end
    end
    list = ClusterPairList(N, box, T)
    anc_h = _build_cluster_anchor(Int(N), exo, exj, anchor)
    anc_h !== nothing && (list.anchor = CuVector{Int32}(anc_h))
    return ClusterPairEngine{T,typeof(coul),typeof(disp),typeof(ljsw)}(
        list, ljk, lj_excluded, ljp, lb_ljp, ntypes, s6t, s12t, lrc2u, irc6,
        coulomb !== nothing, coul, T(selfc), T(rmax), T(skin), T(prune_buffer),
        exo, exj, exs, exlj, CuMatrix{T}(undef, 0, 3), CuMatrix{Int64}(undef, 0, 3), use_fixed64,
        fixed_scale, inv_fixed_scale,
        CuVector{T}(undef, 0), CuMatrix{T}(undef, 0, 6), source, corrections,
        CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1), dispersion !== nothing, disp, T(dselfc), ljsw, same_rc, n_coul_nz, n_lj_nz,
        lj_uniform, has_lj_t, has_zero_lj,
        typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act,
        sljp2_scalar_ok, coul_tab, disp_tab)
end

# ---------- setup, capability cache & low-level engine helpers ----------

# Geometry and storage for this box (host boundary, allocates when it changes).
function setup!(eng::ClusterPairEngine{T}, box) where {T}
    L = eng.list
    changed = setup!(L, box, Float64(eng.rmax + eng.skin), eng.exj === nothing ? 0 : length(eng.exj))
    if size(eng.fc, 1) != L.nslot
        eng.fc = CUDA.zeros(T, L.nslot, 3)
        eng.Ec = CUDA.zeros(T, L.nslot)
        eng.Vc = CUDA.zeros(T, L.nslot, 6)
    end
    if eng.use_fixed64 && size(eng.fc_i64, 1) != L.nslot
        eng.fc_i64 = CUDA.zeros(Int64, L.nslot, 3)
    end
    return changed
end

@inline function _use_f32_shift_active(eng::ClusterPairEngine{T}) where {T}
    (T === Float32) || return false
    L = eng.list
    rl = L.rlist
    rl > zero(T) || return false
    Lx, Ly, Lz = L.box
    lmin = min(Lx, Ly, Lz)
    return (lmin > T(2) * rl) && (eng.skin < T(0.25) * lmin) && (max(Lx, Ly, Lz) <= T(40) * rl)
end

@inline _safe_pad(eng::ClusterPairEngine{T}) where {T} =
    T(1.1) * (eng.rmax + eng.skin + eng.prune_buffer)

"""Slot force accumulator of the pair kernel: Float32/Float64 `fc`, or the deterministic Int64
fixed-point `fc_i64` wrapped with per-engine scale and error status (`force_accumulation = :fixed64`)."""
_slot_forces(eng::ClusterPairEngine) = eng.use_fixed64 ?
    Fixed64ForceMatrix(eng.fc_i64, eng.list.counts, eng.fixed_scale, eng.inv_fixed_scale) : eng.fc

@inline _is_mono_poly(::CoulombPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M
@inline _is_mono_poly(::DispersionPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M
@inline _is_mono_poly(::_FastCoulTab) = true
@inline _is_mono_poly(::_FastDispTab) = true

# Per-device hardware capability cache
# `(nsm, max_regs_per_block, max_smem_per_block, max_smem_optin, max_regs_per_sm, max_blocks_per_sm)`
# so direct-space launch helpers are 100% hardware-general without per-step CUDA attribute queries.
const _DEV_CAPS_ID = Ref{Int}(-1)
const _DEV_CAPS_VAL = Ref{NTuple{6,Int}}((0, 0, 0, 0, 0, 0))
const _DEV_CAPS_MAP = Dict{Int,NTuple{6,Int}}()

@inline function _device_caps()
    dev = CUDA.device()
    did = Int(CUDA.deviceid(dev))
    if did == _DEV_CAPS_ID[]
        return _DEV_CAPS_VAL[]
    end
    return _device_caps_slow(dev, did)
end

function _device_caps_slow(dev, did::Int)
    caps = get!(_DEV_CAPS_MAP, did) do
        nsm = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        rblk = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK)
        max_blk = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
        max_opt = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        rsm = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
        bsm = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
        (Int(nsm), Int(rblk), Int(max_blk), Int(max_opt), Int(rsm), Int(bsm))
    end
    _DEV_CAPS_ID[] = did
    _DEV_CAPS_VAL[] = caps
    return caps
end

# Dynamic hardware-general register cap for 128-thread (`4`-warp) direct-space CTAs:
# targets 72 regs/thread (0 B local spill across all LJ/LJPME/Coulomb paths, 7 CTAs/SM
# on 65536-reg/SM GPUs), clamped to `max_regs_per_block ÷ 128` on smaller register files.
function _f32shift_maxregs()
    rblk = _device_caps()[2]
    return min(72, rblk ÷ (2 * SUPER))
end

const _F32SHIFT_CARVEOUT_DONE = Set{Any}()

function _configure_f32shift_carveout!(kobj)
    f = kobj.fun
    f in _F32SHIFT_CARVEOUT_DONE && return nothing
    _, _, max_blk, max_opt, _, _ = _device_caps()
    if max_opt > max_blk
        CUDA.attributes(f)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    end
    push!(_F32SHIFT_CARVEOUT_DONE, f)
    return nothing
end
