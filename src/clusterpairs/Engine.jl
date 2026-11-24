# =========================
#   Engine: list maintenance and one force evaluation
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
    typ_ref::Union{Nothing,CuVector{Int32}}  # device type vector for zero-LJ segregation in build!
    typ_map::CuVector{Int32}    # raw type 1..ntypes -> 0 (zero-LJ) or 1..n_act (deduplicated active LJ)
    n_act::Int32                # count of distinct active LJ types
    ljk_act::Int                # effective LJ kind after active compaction (promotes n_act<=32 to LJ_TABLE_SHARED)
    ljp_act::CuVector{NTuple{4,T}}        # compacted n_act×n_act LJ pair table
    ljp2_act::CuVector{NTuple{2,Float32}} # pre-folded (6*c6 or c6, 12*c12) for LDG.64 SLJP2 copy
    lb_ljp_act::CuVector{NTuple{4,T}}     # compacted n_act LB (σ, 4ε, 0, 0) table
    s6t_act::CuVector{T}                  # compacted n_act √c6_aa dispersion weights
end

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
        return CuVector{Int32}(tmap_h), n_act, ljk,
               CuVector{NTuple{4,T}}(isempty(ljp_host) ? [NTuple{4,T}((0, 0, 0, 0))] : ljp_host),
               CuVector{NTuple{2,Float32}}([(0.0f0, 0.0f0)]),
               CuVector{NTuple{4,T}}(isempty(lb_host) ? [NTuple{4,T}((0, 0, 0, 0))] : lb_host),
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
        NTuple{4,T}[lb_host[act[ia]] for ia in 1:na]
    else
        NTuple{4,T}[NTuple{4,T}((0, 0, 0, 0))]
    end
    ljk_act = if (ljk == LJ_TABLE_SHARED || ljk == LJ_LB_SHARED || ljk == LJ_TABLE_GLOBAL) &&
                 na > 0 && (na * na <= MAX_SHARED_TABLE_ACT)
        LJ_TABLE_SHARED
    else
        ljk
    end
    return CuVector{Int32}(tmap_h), n_act, ljk_act,
           CuVector{NTuple{4,T}}(ljp_act_h), CuVector{NTuple{2,Float32}}(ljp2_act_h),
           CuVector{NTuple{4,T}}(lb_act_h), CuVector{T}(s6t_act_h)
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
function ClusterPairEngine(::Type{T}, N::Integer, box::NTuple{3,<:Real}; lj=nothing, coulomb=nothing,
                           selfc::Real=0.0, rmax::Real, skin::Real, prune_buffer::Real=0.5 * skin,
                           exceptions=nothing, lj_excluded::Bool=false, corrections=nothing,
                           source=nothing, dispersion=nothing, dselfc::Real=0.0,
                           ljsw=no_lj_switch(T), force_accumulation::Symbol=:float32,
                           typ=nothing) where {T}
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
                if LB_SHARED[] && !wca && na_lb > 0 && na_lb <= MAX_LB_TYPES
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
    typ_ref = if typ isa CuVector{Int32}
        typ
    elseif corrections !== nothing && hasproperty(corrections, :typ) && corrections.typ isa CuVector{Int32}
        corrections.typ
    elseif source isa Tuple && length(source) >= 12 && source[12] isa CuVector{Int32} && length(source[12]) == Int(N)
        source[12]
    else
        nothing
    end
    typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act =
        _compact_lj_types_cp(T, ljp_host, Int(ntypes), has_lj_h, s6_host, lb_host, ljk, has_disp)
    list = ClusterPairList(N, box, T)
    return ClusterPairEngine{T,typeof(coul),typeof(disp),typeof(ljsw)}(
        list, ljk, lj_excluded, ljp, lb_ljp, ntypes, s6t, s12t, lrc2u, irc6,
        coulomb !== nothing, coul, T(selfc), T(rmax), T(skin), T(prune_buffer),
        exo, exj, exs, exlj, CuMatrix{T}(undef, 0, 3), CuMatrix{Int64}(undef, 0, 3), use_fixed64,
        fixed_scale, inv_fixed_scale,
        CuVector{T}(undef, 0), CuMatrix{T}(undef, 0, 6), source, corrections,
        CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1), dispersion !== nothing, disp, T(dselfc), ljsw, same_rc, n_coul_nz, n_lj_nz,
        lj_uniform, has_lj_t, has_zero_lj, typ_ref,
        typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act)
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
        isapprox(c6[a, b], s6[a] * s6[b]; rtol=1e-6, atol=0.0) || return nothing
        isapprox(c12[a, b], s12[a] * s12[b]; rtol=1e-6, atol=0.0) || return nothing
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

@inline function _use_f32_shift_active(eng::ClusterPairEngine{T}) where {T}
    _use_f32_shift(T) && FAST_PRUNE[] || return false
    L = eng.list
    rl = L.rlist
    rl > zero(T) || return false
    Lx, Ly, Lz = L.box
    return (min(Lx, Ly, Lz) >= T(3) * rl) && (max(Lx, Ly, Lz) <= T(40) * rl)
end
@inline _safe_pad(eng::ClusterPairEngine{T}) where {T} =
    (eng.rmax + eng.skin) + T(1.1) * (eng.skin + eng.rmax + eng.prune_buffer)

function _pack!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    typ isa CuVector{Int32} && (eng.typ_ref = typ)
    use_f32s = _use_f32_shift_active(eng)
    @cuda threads=th blocks=bl _pack_lj_compact_kernel!(L.xs, L.ys, L.zs, L.posq, L.bcx_f, L.bcy_f, L.bcz_f,
                                                        L.qs, L.ts, L.s6, L.s12, L.perm,
                                                        rx, ry, rz, qq, typ, eng.s6t, eng.s12t, eng.typ_map,
                                                        L.geom, Val(charged), Val(eng.ljk == LJ_SEPARABLE), Val(false),
                                                        Val(eng.ljk == LJ_MIXED), Val(disptab), Val(use_f32s), Val(mask_zlj))
    return nothing
end

# Static per-slot parameters (qs, ts, s6, s12): runs only when `perm` changes on list rebuilds.
function _pack_static!(eng::ClusterPairEngine{T}, q, typ) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    disptab = eng.dispersion && (eng.ljk == LJ_UNIFORM || eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_TABLE_GLOBAL || eng.ljk == LJ_LB_SHARED)
    mask_zlj = eng.ljk != LJ_NONE && eng.ljk != LJ_MIXED
    typ isa CuVector{Int32} && (eng.typ_ref = typ)
    @cuda threads=th blocks=bl _pack_static_compact_kernel!(L.qs, L.ts, L.s6, L.s12, L.perm, qq, typ, eng.s6t, eng.s12t,
                                                            eng.typ_map, Val(charged), Val(eng.ljk == LJ_SEPARABLE),
                                                            Val(eng.ljk == LJ_MIXED), Val(disptab), Val(mask_zlj))
    return nothing
end

# Fast coordinates-only pack for graph steps (avoids rewriting immutable ts/s6/s12 every step).
function _pack_coords!(eng::ClusterPairEngine{T}, rx, ry, rz, q) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot)
    charged = eng.coulomb && q !== nothing
    qq = charged ? q : L.qs
    if _use_f32_shift_active(eng)
        @cuda threads=th blocks=bl _pack_posq_f32_kernel!(L.posq, L.bcx_f, L.bcy_f, L.bcz_f, L.perm,
                                                          rx, ry, rz, qq, L.geom, Val(charged))
    else
        @cuda threads=th blocks=bl _pack_coords_only_kernel!(L.xs, L.ys, L.zs, L.qs, L.perm,
                                                             rx, ry, rz, qq, L.geom, Val(charged))
    end
    return nothing
end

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

function _rebuild!(eng::ClusterPairEngine{T}, rx, ry, rz, box) where {T}
    L = eng.list
    setup!(eng, box)
    n = L.nbuild
    spad = _safe_pad(eng)
    seg = eng.has_zero_lj ? ZERO_LJ_SEG[] : 0
    build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
           safe_pad=spad, typ=eng.typ_ref, has_lj_t=eng.has_lj_t, seg_mode=seg)
    # staged path: boundary check of the outer-list capacity after every build
    while ensure_capacity!(L)
        build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
               safe_pad=spad, typ=eng.typ_ref, has_lj_t=eng.has_lj_t, seg_mode=seg)
    end
    L.nbuild = n + 1                   # one logical build, however often it was resized
    return nothing
end

"""
    update_list!(eng, rx, ry, rz, q, typ, box) -> Symbol

Keep the list valid for the current coordinates and pack them in cluster
order. Returns `:built`, `:pruned` or `:kept`.
"""
function update_list!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ, box) where {T}
    L = eng.list
    typ isa CuVector{Int32} && (eng.typ_ref = typ)
    action = :kept
    if L.nbuild == 0 || L.box != T.(box)
        _rebuild!(eng, rx, ry, rz, box)
        action = :built
    else
        action = list_action(L, rx, ry, rz, eng.skin / 2, eng.prune_buffer / 2)
        action === :built && _rebuild!(eng, rx, ry, rz, box)
    end
    _pack!(eng, rx, ry, rz, q, typ)
    if action !== :kept
        request_prune!(L)              # the next force pass prunes the full list
        mark_pruned!(L, rx, ry, rz)
    end
    return action
end

"""
    compute!(eng, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box, compute_energy)

Overwrite the force slot (and, with energies, `Epot` and the per-particle
virial rows) with the short-range nonbonded forces: Lennard-Jones, real-space
Coulomb including exclusion corrections and the Coulomb self energy.
"""
function compute!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box,
                  compute_energy::Bool) where {T}
    update_list!(eng, rx, ry, rz, q, typ, box)
    compute_forces!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)
    return nothing
end

"""
    compute_forces!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)

The force part of [`compute!`](@ref) for a list already updated and packed by
[`update_list!`](@ref) at the current coordinates.
"""
function compute_forces!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V,
                         compute_energy::Bool) where {T}
    L = eng.list
    if L.prune_pending
        enqueue_pairs!(eng, compute_energy, Val(true))     # whole list, writing the pruned tile masks
        finish_prune!(L)                                   # then compact
    else
        enqueue_pairs!(eng, compute_energy, Val(false))
    end
    enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)
    return nothing
end

# Pair pass over the working list (`Val(false)`) or the whole outer list with
# pruning (`Val(true)`, the eager `compute_forces!` after `update_list!`).
@inline _is_mono_poly(::CoulombPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M
@inline _is_mono_poly(::DispersionPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M

# Per-device hardware capability cache `(nsm, max_regs_per_block, max_smem_per_block, max_smem_optin)`
# so direct-space launch helpers are 100% hardware-general without per-step CUDA attribute queries.
const _DEV_CAPS_ID = Ref{Int}(-1)
const _DEV_CAPS_VAL = Ref{NTuple{4,Int}}((0, 0, 0, 0))
const _DEV_CAPS_MAP = Dict{Int,NTuple{4,Int}}()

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
        (Int(nsm), Int(rblk), Int(max_blk), Int(max_opt))
    end
    _DEV_CAPS_ID[] = did
    _DEV_CAPS_VAL[] = caps
    return caps
end

function _split_factor_128(NS::Integer)
    nsm = _device_caps()[1]
    return Int32(prevpow(2, clamp(cld(32 * nsm, max(Int(NS), 1)), 1, 16)))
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
    _, _, max_blk, max_opt = _device_caps()
    if max_opt > max_blk
        CUDA.attributes(f)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    end
    push!(_F32SHIFT_CARVEOUT_DONE, f)
    return nothing
end

# Consistent compacted LJ arguments for fallback (`Val(:full)`, `PRUNE=true`, `Float64`, non-f32shift)
# pair kernels whose `sljp` static shared table has capacity `MAX_SHARED_TABLE` (256).
function _fallback_lj_args(eng::ClusterPairEngine{T}) where {T}
    if eng.ljk == LJ_TABLE_SHARED || eng.ljk == LJ_LB_SHARED || eng.ljk == LJ_TABLE_GLOBAL
        na = Int(eng.n_act)
        if na > 0 && na * na <= MAX_SHARED_TABLE
            return LJ_TABLE_SHARED, eng.ljp_act, eng.n_act
        elseif eng.ljk == LJ_LB_SHARED
            return LJ_LB_SHARED, eng.lb_ljp_act, eng.n_act
        else
            return LJ_TABLE_GLOBAL, eng.ljp_act, eng.n_act
        end
    end
    return eng.ljk, eng.ljp, eng.ntypes
end

function _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                  ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                  ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                  vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                  vcap::Val{CAP}) where {LJK,LJEXCL,DISP,CAP}
    if high_carve
        kobj = mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)) :
               mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)) :
                          (@cuda launch=false _cluster_pair_kernel_f32shift_fast!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap))
        _configure_f32shift_carveout!(kobj)
        kobj(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
             ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap;
             threads=2*SUPER, blocks=(ks, ns))
    elseif mr == 72
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    elseif mr > 0
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    else
        @cuda threads=2*SUPER blocks=(ks, ns) _cluster_pair_kernel_f32shift_fast!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2, vlj, vljx, vd, vcap)
    end
    return nothing
end

function _launch_f32shift_fast_disp!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                     vlj::Val{LJK}, ljx::Bool, is_disp::Bool, vcap::Val{CAP}) where {LJK,CAP}
    if ljx
        if is_disp
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(true), Val(true), vcap)
        else
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(true), Val(false), vcap)
        end
    else
        if is_disp
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(false), Val(true), vcap)
        else
            _launch_f32shift_fast_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                     ljp2, s6t, lj_u, n_arg, coul, disp, ks_sh, rp2,
                                     ns, ks, mr, high_carve, vlj, Val(false), Val(false), vcap)
        end
    end
    return nothing
end

function _launch_f32shift_v3_cap!(args, ns::Int, ks::Int, mr::Int, ::Val{CAP}, high_carve::Bool) where {CAP}
    if high_carve
        kobj = mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))) :
               mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))) :
                          (@cuda launch=false _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP)))
        _configure_f32shift_carveout!(kobj)
        kobj(args..., Val(CAP); threads=2*SUPER, blocks=(ks, ns))
    elseif mr == 72
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    elseif mr > 0
        @cuda threads=2*SUPER blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    else
        @cuda threads=2*SUPER blocks=(ks, ns) _cluster_pair_kernel_f32shift_v3!(args..., Val(CAP))
    end
    return nothing
end

function _launch_f32shift_pairs!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                 trace::Bool, same_rc::Bool, fast::Bool, ::Val{EM}) where {EM}
    L = eng.list
    L.NSmax == 0 && return nothing
    ks = Int(_split_factor_128(L.NSmax))
    ks_sh = Int32(trailing_zeros(ks))
    is_mono = (!eng.coulomb || _is_mono_poly(eng.coul)) && (!eng.dispersion || _is_mono_poly(eng.disp))
    mr = is_mono ? _f32shift_maxregs() : 0

    ljk_use = eng.ljk_act
    ljp_arg = eng.ljp_act
    n_arg = eng.n_act
    cap = 256
    high_carve = false
    if ljk_use == LJ_TABLE_SHARED
        nn = Int(eng.n_act) * Int(eng.n_act)
        cap = nn <= 256 ? 256 : (nn <= 400 ? 400 : (nn <= 576 ? 576 : 1024))
        sljp2_on = fast && (EM === :none) && same_rc && eng.coulomb && (_lj_switch_mode(eng.ljsw) != 2)
        est_smem = 5200 + cap * (sljp2_on ? 8 : 16)
        max_smem_blk = _device_caps()[3]
        if est_smem <= max_smem_blk
            high_carve = (cap >= 576)
        else
            ljk_use = eng.ljk == LJ_LB_SHARED ? LJ_LB_SHARED : LJ_TABLE_GLOBAL
            ljp_arg = eng.ljk == LJ_LB_SHARED ? eng.lb_ljp_act : eng.ljp_act
            cap = 256
        end
    elseif ljk_use == LJ_LB_SHARED
        ljp_arg = eng.lb_ljp_act
    elseif ljk_use == LJ_TABLE_GLOBAL
        ljp_arg = eng.ljp_act
    else
        ljp_arg = eng.ljp
        n_arg = eng.ntypes
    end

    # Ultra-lean dedicated production force path (zero dead args, zero dynamic dispatch, r=72, 0 B spill)
    if EM === :none && !trace && fast && same_rc && eng.coulomb && _lj_switch_mode(eng.ljsw) == 0 &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED)
        fc = _slot_forces(eng)
        sciw, cjw, m8w, xidw = lst
        if ljk_use == LJ_UNIFORM
            _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                                        ks_sh, rp2, L.NSmax, ks, mr, false,
                                        Val(LJ_UNIFORM), eng.lj_excluded, eng.dispersion, Val(256))
        elseif cap == 256
            _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                                        ks_sh, rp2, L.NSmax, ks, mr, false,
                                        Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(256))
        elseif cap == 400
            _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                                        ks_sh, rp2, L.NSmax, ks, mr, false,
                                        Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(400))
        elseif cap == 576
            _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                                        ks_sh, rp2, L.NSmax, ks, mr, high_carve,
                                        Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(576))
        else
            _launch_f32shift_fast_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                                        ks_sh, rp2, L.NSmax, ks, mr, high_carve,
                                        Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(1024))
        end
        return nothing
    end

    f32_args = (_slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12, lst..., L.masks, L.counts,
                L.geom, ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
                eng.coul, eng.disp, eng.ljsw, ks_sh, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
                eng.vtrace, Val(trace), Val(eng.dispersion), Val(same_rc), Val(fast), Val(EM))
    if cap == 256
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(256), high_carve)
    elseif cap == 400
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(400), high_carve)
    elseif cap == 576
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(576), high_carve)
    else
        _launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(1024), high_carve)
    end
    return nothing
end

function enqueue_pairs!(eng::ClusterPairEngine{T}, compute_energy::Bool, ::Val{PRUNE};
                        trace::Bool=false) where {T,PRUNE}
    L = eng.list
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (L.sciw, L.cjw, L.m8w, L.xidw)
    fast = FAST_PAIR_BODY[]
    same_rc = fast && eng.same_rc
    use_f32s = _use_f32_shift_active(eng)
    if use_f32s && CP4E_OPT[] && !PRUNE && !compute_energy
        _launch_f32shift_pairs!(eng, lst, rp2, trace, same_rc, fast, Val(:none))
        return nothing
    end
    ljk_fb, ljp_fb, n_fb = _fallback_lj_args(eng)
    cx, cy, cz = use_f32s ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    args = (_slot_forces(eng), eng.Ec, eng.Vc, cx, cy, cz, L.qs, L.ts, L.s6, L.s12, lst..., L.masks,
            L.counts, L.geom, ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw)
    _launch_cluster_kernel!(args, L.m8o, rp2, Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
                            Val(compute_energy), Val(eng.irc6 != zero(T)), Val(PRUNE), L.NSmax, eng.vtrace, Val(trace),
                            Val(eng.dispersion), Val(same_rc), Val(fast))
    return nothing
end

"""Slot force accumulator of the pair kernel: Float32/Float64 `fc`, or the deterministic Int64
fixed-point `fc_i64` wrapped with per-engine scale and error status (`force_accumulation = :fixed64`)."""
_slot_forces(eng::ClusterPairEngine) = eng.use_fixed64 ?
    Fixed64ForceMatrix(eng.fc_i64, eng.list.counts, eng.fixed_scale, eng.inv_fixed_scale) : eng.fc

# Slot buffers → storage order (overwrites the force slot), self energy, the
# scaled/out-of-list exception pairs and the bond-exclusion corrections.
function enqueue_scatter!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy::Bool;
                          trace::Bool=false, add::Bool=false) where {T}
    L = eng.list
    th, bl = _launch1(L.nslot, 128)
    charged = eng.coulomb && q !== nothing
    @cuda threads=th blocks=bl _scatter_kernel!(fx, fy, fz, Epot, V, _slot_forces(eng), eng.Ec, eng.Vc, L.perm,
                                                charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                Val(compute_energy), Val(charged), Val(add),
                                                L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion))
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_kernel!(fx, fy, fz, Epot, V, L.pi, L.pj, L.pc, rx, ry, rz, q,
                                                         eng.coul.C, L.geom, L.counts, Val(compute_energy),
                                                         trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_lj_nz), 256)))
        typ_arr = c !== nothing ? c.typ : L.ones
        ljk_restore = eng.ljk == LJ_LB_SHARED ? LJ_TABLE_GLOBAL : eng.ljk
        @cuda threads=th blocks=bl _lj_restore_kernel!(fx, fy, fz, Epot, V,
                                                       L.lji, L.ljj, L.ljs, L.ljin, rx, ry, rz,
                                                       typ_arr, eng.s6t, eng.ljp, eng.ntypes, L.geom, L.counts,
                                                       eng.disp, eng.ljsw, Val(ljk_restore), Val(compute_energy),
                                                       Val(eng.dispersion), trace ? eng.vtrace : nothing)
    end
    if c !== nothing && compute_energy && charged && c.coul_shift !== nothing && eng.coul.eshift != zero(T)
        th, bl = _launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl _coulomb_shift_kernel!(Epot, c.coul_shift..., rx, ry, rz, q, eng.coul.C,
                                                          eng.coul.rc2, eng.coul.eshift, L.geom, L.counts)
    end
    return nothing
end

function _exception_rows_lj(::Type{T}, N::Int, pairs_slots) where {T}
    counts = zeros(Int32, N)
    for (i, j, _, _) in pairs_slots
        counts[i] += 1
        counts[j] += 1
    end
    offsets = Vector{Int32}(undef, N + 1)
    offsets[1] = 1
    for i in 1:N
        offsets[i + 1] = offsets[i] + counts[i]
    end
    cursor = copy(offsets[1:N])
    js = Vector{Int32}(undef, offsets[end] - 1)
    sc = Vector{T}(undef, offsets[end] - 1)
    slj = Vector{T}(undef, offsets[end] - 1)
    for (i, j, c, l) in pairs_slots
        js[cursor[i]] = j; sc[cursor[i]] = T(c); slj[cursor[i]] = T(l); cursor[i] += 1
        js[cursor[j]] = i; sc[cursor[j]] = T(c); slj[cursor[j]] = T(l); cursor[j] += 1
    end
    return CuArray(offsets), CuArray(js), CuArray(sc), CuArray(slj)
end

"""
    bond_exclusion_rows(T, N, bonded, exceptions; coulomb, typ, lj_exceptions=()) -> (exceptions, corrections)

Exclusion rows and corrections for Lennard-Jones exclusions and per-pair LJ scaling
on one tile mask shared with the Coulomb exceptions. `bonded` are `(i, j)` pairs whose
LJ term is excluded (`lj_scale = 0`, storage indices), `exceptions` are Coulomb
`(i, j, coul_scale)` pairs, and `lj_exceptions` are explicit `(i, j, lj_scale)` pairs
(overriding `bonded` if both list a pair). The mask covers the union `M`; with
`lj_excluded = true` the cluster kernel drops direct-space LJ (and cancels minimum-image
dispersion mesh if `DISP = true`) for every masked pair, and:

- each pair in `M` carries both its Coulomb scale `exs` and its LJ scale `exlj` in the
  symmetric CSR rows `(exo, exj, exs, exlj)`;
- `_lj_restore_kernel!` evaluates `lj_scale` times the pair's LJ interaction (zero pairs
  are skipped in-list; out-of-list dispersion pairs with `lj_scale ≠ 1` are corrected);
- a masked pair that is not a Coulomb exception keeps its full Coulomb term: scale 1
  (exact forces) plus the potential shift it would carry as an ordinary pair
  (`corrections.coul_shift`, energy only). Without `coulomb` its Coulomb scale is 0.
"""
function bond_exclusion_rows(::Type{T}, N::Integer, bonded, exceptions; coulomb::Bool, typ,
                             lj_exceptions=()) where {T}
    key(i, j) = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
    B = Set{Tuple{Int32,Int32}}(key(i, j) for (i, j) in bonded)
    C = Dict{Tuple{Int32,Int32},Float64}(key(i, j) => Float64(s) for (i, j, s) in exceptions)
    L = Dict{Tuple{Int32,Int32},Float64}(key(i, j) => Float64(s) for (i, j, s) in lj_exceptions)
    allkeys = sort!(collect(union(B, keys(C), keys(L))))
    pairs = Vector{Tuple{Int32,Int32,Float64,Float64}}(undef, length(allkeys))
    restore = Tuple{Int32,Int32}[]
    for (idx, k) in enumerate(allkeys)
        hasc = haskey(C, k)
        sc = hasc ? C[k] : (coulomb ? 1.0 : 0.0)
        (!hasc && coulomb) && push!(restore, k)
        slj = haskey(L, k) ? L[k] : (k in B ? 0.0 : 1.0)
        pairs[idx] = (k[1], k[2], sc, slj)
    end
    rows(v) = isempty(v) ? nothing : (CuVector{Int32}(first.(v)), CuVector{Int32}(last.(v)))
    exo, exj, exs, exlj = _exception_rows_lj(T, Int(N), pairs)
    return (exo, exj, exs, exlj), (coul_shift=rows(restore), typ=typ)
end

# ---------- device-decided list maintenance ----------
# One step = decide → [rebuild] → pack → [pruning pass + compaction] → plain
# pass (skipped after a pruning pass) → scatter, with the bracketed parts as
# conditional graph nodes on `counts[CL_BUILD]` / `counts[CL_PRUNE]`
# (`NeighborLists.flag_conditional_graph`). Same decisions as `update_list!`:
# rebuild when a particle moved more than skin/2 since the build (or on
# request), prune when one moved more than prune_buffer/2 since the last prune
# or after a rebuild.

function _decide_kernel!(counts, flags, nstlist::Int32=Int32(0), nstprune::Int32=Int32(0), steps=nothing,
                        sidx::Int32=Int32(0))
    @inbounds begin
        anyr = reinterpret(Float32, flags[1]); br = reinterpret(Float32, flags[2])
        if nstlist > Int32(0)
            # fixed intervals (statistical buffer, GROMACS-style): rebuild every nstlist and prune every
            # nstprune decisions; requests (setup, box changes) and non-finite motion still rebuild.
            # With `steps`, the schedule follows that step counter (host-scheduled steps: the host
            # launches graphs without a decision between scheduled steps).
            k = counts[CL_DSTEP]; counts[CL_DSTEP] = k + Int32(1)
            if steps !== nothing
                period = nstprune > Int32(0) ? Int64(nstlist) * Int64(nstprune) : Int64(nstlist)
                k = Int32(steps[sidx] % period)
            end
            build = (k % nstlist == Int32(0)) | (counts[CL_REQUEST] != Int32(0)) | !isfinite(br)
            prune = build | (nstprune > Int32(0) && k % nstprune == Int32(0))
        else
            build = (br > 1.0f0) | (counts[CL_REQUEST] != Int32(0))
            prune = build | (anyr > 1.0f0)
        end
        counts[CL_BUILD] = Int32(build); counts[CL_PRUNE] = Int32(prune)
        counts[CL_REQUEST] = Int32(0)
        counts[CL_NBUILD] += Int32(build); counts[CL_NPRUNE] += Int32(prune)
        flags[1] = UInt32(0); flags[2] = UInt32(0)        # ready for the next step's atomic max
    end
    return
end

"""Device rebuild/prune decision at the current coordinates (no host read). `fixed=false`: the
displacement triggers even with fixed list intervals (evaluations outside the step schedule)."""
function enqueue_decide!(eng::ClusterPairEngine{T}, rx, ry, rz; fixed::Bool=true, step=nothing) where {T}
    L = eng.list
    th, bl = _launch1(L.N)
    @cuda threads=th blocks=bl _displacement_kernel!(L.flags, rx, ry, rz, L.rx0, L.ry0, L.rz0, L.px0, L.py0, L.pz0,
                                                     L.geom, T(eng.skin / 2)^2, T(eng.prune_buffer / 2)^2)
    @cuda threads=1 blocks=1 _decide_kernel!(L.counts, L.flags, fixed ? L.nstlist : Int32(0), L.nstprune, _steps(step)...)
    return nothing
end
_steps(::Nothing) = (nothing, Int32(0))
_steps(step::Tuple) = (step[1], Int32(step[2]))

"""Device rebuild/prune decision from displacement maxima a fused integration kernel
already reduced into `flags` (the rigid-water fast path)."""
function enqueue_decide_only!(eng::ClusterPairEngine; step=nothing)
    L = eng.list
    @cuda threads=1 blocks=1 _decide_kernel!(L.counts, L.flags, L.nstlist, L.nstprune, _steps(step)...)
    return nothing
end

"""Rebuild body (conditional on `counts[CL_BUILD]`)."""
enqueue_build!(eng::ClusterPairEngine, rx, ry, rz) =
    (build!(eng.list, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj,
            disp=eng.dispersion, coul=eng.coulomb, safe_pad=_safe_pad(eng),
            typ=eng.typ_ref, has_lj_t=eng.has_lj_t,
            seg_mode=(eng.has_zero_lj ? ZERO_LJ_SEG[] : 0)); nothing)

"""Pruning body (conditional on `counts[CL_PRUNE]`): prune reference, distance-only pruning pass
over the outer list, compaction. The pass computes no forces: the caller
enqueues the plain pair pass on the new working list before scattering."""
function enqueue_prune!(eng::ClusterPairEngine{T}, rx, ry, rz; mark::Union{Nothing,Bool}=nothing) where {T}
    L = eng.list
    # Fixed list intervals decide by schedule, so graph steps skip the prune references.
    # Evaluations outside the schedule decide by displacement from them (`enqueue_decide!(…;
    # fixed=false)`) and pass `mark=true`.
    (mark === nothing ? L.nstlist == 0 : mark) && mark_pruned!(L, rx, ry, rz)
    NS = L.NSmax
    if _use_f32_shift_active(eng)
        th, bl = _launch1(L.nslot)
        @cuda threads=th blocks=bl _update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq,
                                                            Int32(CLUSTER * NS), Int32(NS))
        kp = prevpow(2, Int(_split_factor_prune(NS)))
        kp_sh = Int32(trailing_zeros(kp))
        @cuda threads=4*SUPER blocks=(NS, kp) _prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                                                                      L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                      L.counts, L.geom, T(eng.rmax + eng.prune_buffer), kp_sh)
        if NS <= 16384
            @cuda threads=256 blocks=1 _scan_sciw_1block_kernel!(L.sciw, L.cntc, Int32(NS))
        else
            incl = scan!(L.scan_sc, L.cntc)
            t, b = _launch1(NS)
            @cuda threads=t blocks=b _offsets_kernel!(L.sciw, incl)
        end
        @cuda threads=128 blocks=cld(NS, 4) _compact_from_cjf_kernel!(L.cntc, L.cjw, L.m8w, L.xidw, L.sciw,
                                                                      L.counts, L.cjf, L.m8o, L.xido, L.scio, Val(true))
        return nothing
    end
    cx, cy, cz = (L.xs, L.ys, L.zs)
    if FAST_PRUNE[]
        k = _split_factor_prune(NS)
        if k == 1
            @cuda threads=4*SUPER blocks=NS _prune_only_kernel_fast!(L.m8o, cx, cy, cz, L.qs, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                     L.counts, L.geom, T(eng.rmax + eng.prune_buffer)^2, Int32(1), Val(4), Val(false))
        else
            @cuda threads=4*SUPER blocks=NS * k _prune_only_kernel_fast!(L.m8o, cx, cy, cz, L.qs, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                                         L.counts, L.geom, T(eng.rmax + eng.prune_buffer)^2, k, Val(4), Val(true))
        end
    else
        k = _split_factor(NS)
        @cuda threads=SUPER blocks=NS * k _prune_only_kernel!(L.m8o, cx, cy, cz, L.qs, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                                                              L.counts, L.geom, T(eng.rmax + eng.prune_buffer)^2, Int32(k))
    end
    compact!(L, L.m8o, L.sciw, L.cjw, L.m8w, L.xidw)
    return nothing
end

const _SM_COUNT = Ref(0)

# Blocks per super-cluster: enough blocks for about two full waves of
# 64-thread blocks (at most 16 per SM), never more than 32 per super-cluster.
function _split_factor(NS::Integer)
    if _SM_COUNT[] == 0
        _SM_COUNT[] = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    end
    return Int32(clamp(cld(32 * _SM_COUNT[], max(NS, 1)), 1, 32))
end

function _split_factor_prune(NS::Integer)
    if _SM_COUNT[] == 0
        _SM_COUNT[] = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    end
    return Int32(clamp(cld(8 * _SM_COUNT[], max(NS, 1)), 1, 16))
end

function _launch_cluster_kernel!(args, m8out, rp2::T, vlj::Val{LJK}, vljx, vc, ve::Val{E}, vs, vp::Val{PRUNE},
                                 NS, vtr, vt, vd::Val{DISP}, vsame, vfast) where {T,LJK,E,PRUNE,DISP}
    NS == 0 && return nothing
    if CP4E_OPT[] && !PRUNE
        if E
            k = max(Int32(1), _split_factor(NS) ÷ Int32(2))
            if T === Float32
                if k == 1
                    @cuda threads=2*SUPER blocks=NS maxregs=96 _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                else
                    @cuda threads=2*SUPER blocks=NS * k maxregs=96 _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                end
            else
                if k == 1
                    @cuda threads=2*SUPER blocks=NS _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                else
                    @cuda threads=2*SUPER blocks=NS * k _cluster_pair_kernel_half4!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                end
            end
        else
            k = _split_factor(NS)
            if T === Float32 && !(DISP && LJK == LJ_TABLE_SHARED)
                if k == 1
                    @cuda threads=SUPER blocks=NS maxregs=64 _cluster_pair_kernel_skip!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                else
                    @cuda threads=SUPER blocks=NS * k maxregs=64 _cluster_pair_kernel_skip!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                end
            else
                if k == 1
                    @cuda threads=SUPER blocks=NS _cluster_pair_kernel_skip!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                else
                    @cuda threads=SUPER blocks=NS * k _cluster_pair_kernel_skip!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vtr, vt, vd, vsame, vfast)
                end
            end
        end
        return nothing
    end
    k = _split_factor(NS)
    if k == 1
        @cuda threads=SUPER blocks=NS _cluster_pair_kernel!(args..., k, m8out, rp2, Val(false), vlj, vljx, vc, ve, vs, vp, vtr, vt, vd, vsame, vfast)
    else
        @cuda threads=SUPER blocks=NS * k _cluster_pair_kernel!(args..., k, m8out, rp2, Val(true), vlj, vljx, vc, ve, vs, vp, vtr, vt, vd, vsame, vfast)
    end
    return nothing
end

"""
    mesh_order(eng) -> CuVector{Int32}

Particles in cluster order, a spatially sorted traversal for mesh spreading
and gathering.
"""
mesh_order(eng::ClusterPairEngine) = eng.list.order

"""
    statistics(eng) -> NamedTuple

Super-clusters, outer and working list entries, and pair evaluations per
particle of the working list.
"""
function statistics(eng::ClusterPairEngine)
    L = eng.list
    c = Array(L.counts); sw = Array(L.sciw)
    nw = Int(sw[Int(c[CL_NS]) + 1])
    bits = sum(count_ones, Array(L.m8w)[1:2nw]; init=0)
    return (superclusters=Int(c[CL_NS]), outer_entries=Int(c[CL_NE]), entries=nw,
            # staged (host) plus device-decided (graph engine) totals
            pairs_per_particle=32 * bits / max(L.N, 1), builds=L.nbuild + Int(c[CL_NBUILD]),
            prunes=L.nprune + Int(c[CL_NPRUNE]),
            scaled_pairs=Int(c[CL_NP]), lj_scaled_pairs=Int(c[CL_NLJ]), outer_capacity=L.necap)
end

# =========================
#   E_SCALAR (`Val(:scalar)`) Support on `ClusterPairEngine`
# =========================
# Zero-virial scalar-energy kernels for MC barostat and lightweight energy sampling:
# accumulates total pair energy in +1 register per thread and warp-reduces into
# `eng.E_scalar[1]` via `Definitions.@red` with zero `Ec`/`Vc`/`Epot`/`V` writes.
# (Float32 shift path uses `_cluster_pair_kernel_f32shift!(..., Val(:scalar))` directly.)

function _cluster_pair_kernel_scalar!(fc, E_scalar, xs::AbstractVector{CT}, ys::AbstractVector{CT}, zs::AbstractVector{CT},
                                      qs, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                      box::Union{NTuple{3,T},AbstractVector{T}}, ljp, lj_u::NTuple{4,T}, ntypes::Int32, lrc2u::T, irc6::T, coul::CP,
                                      disp::DPL, ljsw::LJSW, nsplit::Int32, m8out, rp2::T, ::Val{SPLIT}, vlj::Val{LJK}, vljx::Val{LJEXCL},
                                      vc::Val{COUL}, ::Val{SHIFT}, ::Val{PRUNE}, vtr,
                                      ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                      vfast::Val{FAST}) where {T,CT,CP,DPL,LJSW,SPLIT,LJK,LJEXCL,COUL,SHIFT,PRUNE,VT,DISP,SAME_RC,FAST}
    I32 = (CT === Int32) && (T === Float32)
    F32S = (CT === NTuple{4,Float32}) && (T === Float32)
    PREFOLD_C = FAST && COUL
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = threadIdx().x - Int32(1)
    ti = tid & Int32(7); tj = tid >> Int32(3); w = tid >> Int32(5); lane = tid & Int32(31)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sxq = CuStaticSharedArray(F32S ? NTuple{4,T} : NTuple{4,CT}, SUPER)
    sab = CuStaticSharedArray(NTuple{2,T}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? SUPER : 1)
    stb = CuStaticSharedArray(Int32, (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_UNIFORM) ? SUPER : 1)
    sljp = CuStaticSharedArray(NTuple{4,T}, LJK == LJ_TABLE_SHARED ? MAX_SHARED_TABLE : 1)
    slb = CuStaticSharedArray(NTuple{2,T}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli = CuStaticSharedArray(NTuple{2,T}, LJK == LJ_LB_SHARED ? SUPER : 1)
    ssh = CuStaticSharedArray(NTuple{4,T}, F32S ? 27 : 1)
    xs = CUDA.Const(xs); ys = CUDA.Const(ys); zs = CUDA.Const(zs); qs = CUDA.Const(qs); ts = CUDA.Const(ts)
    s6 = CUDA.Const(s6); s12 = CUDA.Const(s12); ljp = CUDA.Const(ljp)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)
    @inbounds begin
        a = S * Int32(SUPER) + tid + Int32(1)
        if F32S
            pq = xs[a]
            sxq[tid + 1] = (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4])
            tid < Int32(27) && (ssh[tid + 1] = _shift_vec(tid, Lx, Ly, Lz))
        elseif I32
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], reinterpret(Int32, q_smem))
        else
            q_smem = PREFOLD_C ? (coul.C * qs[a]) : qs[a]
            sxq[tid + 1] = (xs[a], ys[a], zs[a], q_smem)
        end
        if LJK == LJ_SEPARABLE || LJK == LJ_MIXED
            sab[tid + 1] = (s6[a], s12[a])
        elseif DISP && LJK != LJ_UNIFORM
            sab[tid + 1] = (s6[a], zero(T))
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (zero(T), zero(T), zero(T), zero(T))
        if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
            ty_a = ts[a]
            stb[tid + 1] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
        elseif LJK == LJ_UNIFORM
            stb[tid + 1] = ts[a] != Int32(0) ? Int32(1) : Int32(0)
        end
        if LJK == LJ_TABLE_SHARED
            k = tid + Int32(1)
            while k <= ntypes * ntypes
                sljp[k] = ljp[k]
                k += Int32(SUPER)
            end
        elseif LJK == LJ_LB_SHARED
            ty_a = ts[a]
            if ty_a != Int32(0)
                lia = ljp[ty_a]
                sli[tid + 1] = (T(0.5) * lia[1], lia[2])
            else
                sli[tid + 1] = (zero(T), zero(T))
            end
            k = tid + Int32(1)
            while k <= ntypes
                lk = ljp[k]
                slb[k] = (T(0.5) * lk[1], lk[2])
                k += Int32(SUPER)
            end
        end
        sync_threads()
        if I32
            hx = Lx * _INV_2P32_F32; hy = Ly * _INV_2P32_F32; hz = Lz * _INV_2P32_F32
        else
            hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        end
        Base.Cartesian.@nexprs 8 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
        e_acc = 0.0
        wt = zero(T)
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            e0 = sci[S + 1]; ne = sci[S + 2] - e0
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea = sci[S + 1]; eb = sci[S + 2]
        end
        for e in (ea + Int32(1)):eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + w])
            if imask == UInt32(0)
                (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(0))
                continue
            end
            pm = UInt32(0)
            ent = cjl[e]
            cj = Int32(ent >> 6)
            hasx = (ent & UInt32(1)) != UInt32(0)
            xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
            js = cj * Int32(CLUSTER) + tj + Int32(1)
            sh_id = F32S ? Int32((ent >> Int32(1)) & UInt32(31)) : Int32(27)
            use_shift = F32S && (sh_id < Int32(27)) && !hasx
            if F32S
                jpq = xs[js]
                sh = use_shift ? ssh[sh_id + Int32(1)] : (zero(T), zero(T), zero(T), zero(T))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                xjr = jpq[1]; yjr = jpq[2]; zjr = jpq[3]
            else
                xj = xs[js]; yj = ys[js]; zj = zs[js]; qj = qs[js]
                xjr = xj; yjr = yj; zjr = zj
            end
            live_j = (I32 && !COUL) ? !isnan(qj) : true
            tyj = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED || LJK == LJ_UNIFORM) ? ts[js] : Int32(0)
            hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? slb[tyj] : (zero(T), zero(T))
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && LJK != LJ_UNIFORM)) ? s6[js] : zero(T)
            a12j = LJK == LJ_SEPARABLE ? s12[js] : zero(T)
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            Base.Cartesian.@nexprs 8 c -> begin
                if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                    ii = (c - 1) * 8 + ti + 1
                    if F32S
                        xi, yi, zi, qi = sxq[ii]
                        if use_shift
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                        else
                            dx = periodic_delta(force_coordinate(xi, Lx), force_coordinate(xjr, Lx), hx, Lx)
                            dy = periodic_delta(force_coordinate(yi, Ly), force_coordinate(yjr, Ly), hy, Ly)
                            dz = periodic_delta(force_coordinate(zi, Lz), force_coordinate(zjr, Lz), hz, Lz)
                        end
                    elseif I32
                        xi, yi, zi, qib = sxq[ii]
                        qi = reinterpret(Float32, qib)
                        dx = Float32(xi - xj) * hx
                        dy = Float32(yi - yj) * hy
                        dz = Float32(zi - zj) * hz
                    else
                        xi, yi, zi, qi = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = periodic_delta(xi, xj, hx, Lx)
                            dy = periodic_delta(yi, yj, hy, Ly)
                            dz = periodic_delta(zi, zj, hz, Lz)
                        end
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    qq = COUL ? qi * qj : zero(T)
                    excluded = hasx ? (((masks[xb + c] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                    if I32
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (COUL ? !isnan(qq) : (!isnan(qi) & live_j)) & ((r2 > zero(T)) | excluded)
                    else
                        ok = ((cj != S * Int32(8) + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                    end
                    if PRUNE
                        keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                        pm |= ifelse(keep, UInt32(1) << (c - 1), UInt32(0))
                    end
                    rinv = r2 > zero(T) ? ((FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)) : zero(T)
                    if LJK == LJ_UNIFORM
                        if (stb[ii] != Int32(0)) & (tyj != Int32(0))
                            c6 = lj_u[1]; c12 = lj_u[2]; lrc2 = lj_u[3]; esh = lj_u[4]; c6m = c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                    elseif LJK == LJ_TABLE_SHARED
                        ti_off = stb[ii]
                        if (ti_off >= Int32(0)) & (tyj != Int32(0))
                            c6, c12, lrc2, esh = sljp[ti_off + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                    elseif LJK == LJ_TABLE_GLOBAL
                        ti_off = stb[ii]
                        if (ti_off >= Int32(0)) & (tyj != Int32(0))
                            c6, c12, lrc2, esh = ljp[ti_off + tyj]
                            c6m = DISP ? sab[ii][1] * a6j : c6
                        else
                            c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                        end
                    elseif LJK == LJ_LB_SHARED
                        hsi, e4i = sli[ii]
                        sij = hsi + hsj
                        s2 = sij * sij; s6v = s2 * s2 * s2
                        c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
                        lrc2 = lrc2u
                        c6m = DISP ? sab[ii][1] * a6j : c6
                        esh = DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))
                    elseif LJK == LJ_SEPARABLE
                        a6i, a12i = sab[ii]
                        c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u; c6m = c6
                        esh = DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))
                    elseif LJK == LJ_MIXED
                        sij = T(0.5) * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                        c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                    else
                        c6 = zero(T); c12 = zero(T); lrc2 = zero(T); esh = zero(T); c6m = zero(T)
                    end
                    f, en = pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, Val(true),
                                       disp, vd, c6m, ljsw, Val(PREFOLD_C), Val(false), Val(false),
                                       vsame, vfast)
                    f = ifelse(ok, f, zero(T))
                    dx = ifelse(ok, dx, zero(T)); dy = ifelse(ok, dy, zero(T)); dz = ifelse(ok, dz, zero(T))
                    ok && (e_acc += Float64(en))
                    VT && (wt = muladd(f, ifelse(ok, r2, zero(T)), wt))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                    fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                    fjx -= fxp; fjy -= fyp; fjz -= fzp
                end
            end
            (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + w] = UInt8(pm))
            r = _reduce3(fjx, fjy, fjz, ti)
            (ti < Int32(3)) & (r != zero(T)) && (Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r))
        end
        e64 = _warp_sum_f64(e_acc)
        lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        if VT
            w64 = _warp_sum_f64(Float64(wt))
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                fxi_c != zero(T) && (Definitions.@red fc[ai, 1] += _acc_force(fc, fxi_c))
                fyi_c != zero(T) && (Definitions.@red fc[ai, 2] += _acc_force(fc, fyi_c))
                fzi_c != zero(T) && (Definitions.@red fc[ai, 3] += _acc_force(fc, fzi_c))
            end
        end
    end
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 ::Val{CHARGED}, ::Val{ADD},
                                 s6s, halfdself::T, ::Val{DISP}) where {T,CHARGED,ADD,DISP}
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Z = eltype(fc)
    self_acc = 0.0
    @inbounds if s <= length(perm)
        i = perm[s]
        if i != Int32(0)
            if _fixed64_error(fc)
                fxs = T(NaN); fys = T(NaN); fzs = T(NaN)
            else
                fxs = _read_force(fc, s, 1, T)
                fys = _read_force(fc, s, 2, T)
                fzs = _read_force(fc, s, 3, T)
            end
            if ADD
                fx[i] += fxs; fy[i] += fys; fz[i] += fzs
            else
                fx[i] = fxs; fy[i] = fys; fz[i] = fzs
            end
            if CHARGED
                qi = Float64(q[i])
                self_acc -= Float64(halfCself) * qi * qi
            end
            if DISP
                s6i = Float64(s6s[s])
                self_acc += Float64(halfdself) * s6i * s6i
            end
        end
        fc[s, 1] = zero(Z); fc[s, 2] = zero(Z); fc[s, 3] = zero(Z)
    end
    if CHARGED || DISP
        s64 = _warp_sum_f64(self_acc)
        lane == Int32(0) && s64 != 0.0 && (Definitions.@red E_scalar[1] += s64)
    end
    return
end

function _scaled_pairs_scalar_kernel!(fx, fy, fz, E_scalar, pi, pj, pc, rx, ry, rz, q, C::T,
                                      box::Union{NTuple{3,T},AbstractVector{T}}, counts, vtr) where {T}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    n_sp = @inbounds counts[CL_NP]
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    e_acc = 0.0
    while k <= n_sp
        @inbounds begin
            i = pi[k]; j = pj[k]
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = dx * dx + dy * dy + dz * dz
            if !(r2 > zero(T))
                k += stride
                continue
            end
            rinv = one(T) / sqrt(r2)
            s = pc[k] * C * q[i] * q[j]
            f = s * rinv * rinv * rinv
            Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
            Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
            vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
            e_acc += Float64(s * rinv)
        end
        k += stride
    end
    e64 = _cm_warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end

function _lj_restore_scalar_kernel!(fx, fy, fz, E_scalar, li, lj, ls, lin, rx, ry, rz, typ, s6t, ljp, ntypes::Int32,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, counts, disp::DPL,
                                    ljsw::LJClusterSwitch{T,VDWMOD}, ::Val{LJK}, ::Val{DISP},
                                    vtr) where {T,DPL,VDWMOD,LJK,DISP}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    n_lj = @inbounds counts[CL_NLJ]
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    e_acc = 0.0
    while k <= n_lj
        @inbounds begin
            i = li[k]; j = lj[k]; sc = ls[k]; inl = lin[k] != UInt8(0)
            dx = periodic_delta(rx[i], rx[j], Lx)
            dy = periodic_delta(ry[i], ry[j], Ly)
            dz = periodic_delta(rz[i], rz[j], Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if !(r2 > zero(T))
                k += stride
                continue
            end
            if LJK == LJ_MIXED
                m4e, _, mf2, esh = ljp[1]
                sij = T(0.5) * (s6t[i] + s6t[j]); s2 = sij * sij; s6v = s2 * s2 * s2
                c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; c6m = c6
            else
                ti = typ[i]; tj = typ[j]
                c6, c12, lrc2, esh = ljp[(ti - Int32(1)) * ntypes + tj]
                c6m = DISP ? (s6t[ti] * s6t[tj]) : c6
            end
            f = zero(T)
            u = zero(T)
            if DISP
                rinv2 = one(T) / r2
                ir6 = rinv2 * rinv2 * rinv2
                if inl
                    if r2 < lrc2
                        f = (T(12) * c12 * ir6 - T(6) * c6m) * ir6 * rinv2
                        u = (c12 * ir6 * ir6 - esh) - c6m * ir6
                        if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM
                            dc6 = c6 - c6m
                            rinv = one(T) / sqrt(r2)
                            t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                            t2 = t * t
                            sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                            om = one(T) - t
                            dsw = T(-30) * t2 * om * om * disp.inv_dw
                            u0_dc = -dc6 * ir6
                            f0_dc = -T(6) * dc6 * ir6 * rinv2
                            f += sw * f0_dc - (dsw * rinv) * u0_dc
                            u += sw * u0_dc
                        end
                    else
                        f = -T(6) * c6m * ir6 * rinv2
                        u = -c6m * ir6
                    end
                    f *= sc; u *= sc
                else
                    d = one(T) - sc
                    f = T(6) * d * c6m * ir6 * rinv2
                    u = d * c6m * ir6
                end
            elseif inl && (r2 < lrc2)
                rinv2 = one(T) / r2
                ir6 = rinv2 * rinv2 * rinv2
                if VDWMOD == 1
                    rinv = one(T) / sqrt(r2)
                    r = r2 * rinv
                    xs = max(r - ljsw.rsw, zero(T))
                    xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
                    f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                    df = c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
                    f = sc * (f0 - df * rinv)
                    u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
                    du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                         c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
                    u = sc * (u0 + du)
                elseif VDWMOD == 2
                    rinv = one(T) / sqrt(r2)
                    t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
                    t2 = t * t
                    sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                    om = one(T) - t
                    dsw = T(-30) * t2 * om * om * ljsw.inv_d
                    f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                    u0 = (c12 * ir6 - c6) * ir6
                    f = sc * (sw * f0 - (dsw * rinv) * u0)
                    u = sc * (sw * u0)
                else
                    f = sc * ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
                    u = sc * ((c12 * ir6 - c6) * ir6 - esh)
                end
            end
            if f != zero(T) || u != zero(T)
                Definitions.@red fx[i] += f * dx; Definitions.@red fy[i] += f * dy; Definitions.@red fz[i] += f * dz
                Definitions.@red fx[j] -= f * dx; Definitions.@red fy[j] -= f * dy; Definitions.@red fz[j] -= f * dz
                vtr === nothing || Definitions.@red vtr[1] += Float64(f * r2)
                e_acc += Float64(u)
            end
        end
        k += stride
    end
    e64 = _cm_warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end

function _coulomb_shift_scalar_kernel!(E_scalar, ci, cj, rx, ry, rz, q, C::T, rc2::T, eshift::T,
                                       box::Union{NTuple{3,T},AbstractVector{T}}, counts) where {T}
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds _list_invalid(counts) && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e_acc = 0.0
    @inbounds if k <= length(ci)
        i = ci[k]; j = cj[k]
        dx = periodic_delta(rx[i], rx[j], Lx)
        dy = periodic_delta(ry[i], ry[j], Ly)
        dz = periodic_delta(rz[i], rz[j], Lz)
        r2 = dx * dx + dy * dy + dz * dz
        if r2 < rc2
            e_acc = -Float64(C * q[i] * q[j] * eshift)
        end
    end
    e64 = _cm_warp_sum_f64(e_acc)
    lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    return
end

# Unified `Val{EM}` (`:none`, `:scalar`, `:full`) dispatch on `ClusterPairEngine`
function enqueue_pairs!(eng::ClusterPairEngine{T}, ::Val{EM}, vp::Val{PRUNE}=Val(false);
                        trace::Bool=false) where {T,EM,PRUNE}
    EM === :none && return enqueue_pairs!(eng, false, vp; trace)
    EM === :full && return enqueue_pairs!(eng, true, vp; trace)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    @cuda threads=1 blocks=1 _cm_zero_f64_kernel!(eng.E_scalar)
    L.NSmax == 0 && return nothing
    rp2 = PRUNE ? (eng.rmax + eng.prune_buffer)^2 :
          nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lst = PRUNE ? (L.scio, L.cjf, L.m8f, L.xido) : (L.sciw, L.cjw, L.m8w, L.xidw)
    fast = FAST_PAIR_BODY[]
    same_rc = fast && eng.same_rc
    use_f32s = _use_f32_shift_active(eng)
    if use_f32s && CP4E_OPT[] && !PRUNE
        _launch_f32shift_pairs!(eng, lst, rp2, trace, same_rc, fast, Val(:scalar))
        return nothing
    end
    ljk_fb, ljp_fb, n_fb = _fallback_lj_args(eng)
    cx, cy, cz = use_f32s ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    k = _split_factor(L.NSmax)
    args = (_slot_forces(eng), eng.E_scalar, cx, cy, cz, L.qs, L.ts, L.s6, L.s12, lst..., L.masks,
            L.counts, L.geom, ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw,
            k, L.m8o, rp2, Val(k != Int32(1)), Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
            Val(eng.irc6 != zero(T)), vp, eng.vtrace, Val(trace), Val(eng.dispersion), Val(same_rc), Val(fast))
    @cuda threads=SUPER blocks=(L.NSmax * Int(k)) _cluster_pair_kernel_scalar!(args...)
    return nothing
end

function enqueue_scatter!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V, ::Val{EM};
                          trace::Bool=false, add::Bool=false) where {T,EM}
    EM === :none && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, false; trace, add)
    EM === :full && return enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, true; trace, add)
    EM === :scalar || throw(ArgumentError("ClusterPairEngine energy mode must be :none, :scalar or :full (got :$EM)."))
    L = eng.list
    th, bl = _launch1(L.nslot, 128)
    charged = eng.coulomb && q !== nothing
    @cuda threads=th blocks=bl _scatter_scalar_kernel!(fx, fy, fz, eng.E_scalar, _slot_forces(eng), L.perm,
                                                       charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                                                       Val(charged), Val(add),
                                                       L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion))
    if charged && L.npmax > 0
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_coul_nz), 256)))
        @cuda threads=th blocks=bl _scaled_pairs_scalar_kernel!(fx, fy, fz, eng.E_scalar, L.pi, L.pj, L.pc,
                                                                rx, ry, rz, q, eng.coul.C, L.geom, L.counts,
                                                                trace ? eng.vtrace : nothing)
    end
    c = eng.corrections
    if eng.lj_excluded && eng.ljk != LJ_NONE && L.npmax > 0 && (eng.n_lj_nz > Int32(0) || eng.dispersion)
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_lj_nz), 256)))
        typ_arr = c !== nothing ? c.typ : L.ones
        ljk_restore = eng.ljk == LJ_LB_SHARED ? LJ_TABLE_GLOBAL : eng.ljk
        @cuda threads=th blocks=bl _lj_restore_scalar_kernel!(fx, fy, fz, eng.E_scalar,
                                                              L.lji, L.ljj, L.ljs, L.ljin, rx, ry, rz,
                                                              typ_arr, eng.s6t, eng.ljp, eng.ntypes, L.geom, L.counts,
                                                              eng.disp, eng.ljsw, Val(ljk_restore), Val(eng.dispersion),
                                                              trace ? eng.vtrace : nothing)
    end
    if c !== nothing && charged && c.coul_shift !== nothing && eng.coul.eshift != zero(T)
        th, bl = _launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl _coulomb_shift_scalar_kernel!(eng.E_scalar, c.coul_shift..., rx, ry, rz, q,
                                                                 eng.coul.C, eng.coul.rc2, eng.coul.eshift,
                                                                 L.geom, L.counts)
    end
    return nothing
end

# =========================
#   Polymorphic Accessors (`ClusterPairEngine` / `CellMatrixEngine`)
# =========================
@inline mesh_order(cm::CellMatrixEngine) = cm.order
@inline mesh_perm(eng::ClusterPairEngine) = eng.list.perm
@inline mesh_perm(cm::CellMatrixEngine) = cm.orig
@inline mesh_nsup_src(eng::ClusterPairEngine) = (eng.list.counts, CL_NS)
@inline mesh_nsup_src(cm::CellMatrixEngine) = (cm.alloc_cnt, 1)
@inline engine_geom(eng::ClusterPairEngine) = eng.list.geom
@inline engine_geom(cm::CellMatrixEngine) = cm.geom
@inline set_engine_geom!(eng::ClusterPairEngine, g) = (eng.list.geom = g)
@inline set_engine_geom!(cm::CellMatrixEngine, g) = (cm.geom = g)
@inline set_engine_box!(eng::ClusterPairEngine, box) = (eng.list.box = box)
@inline set_engine_box!(cm::CellMatrixEngine, box) = (cm.box = box)
@inline engine_rlist(eng::ClusterPairEngine) = eng.list.rlist
@inline engine_rlist(cm::CellMatrixEngine) = cm.rlist
@inline engine_nstlist(eng::ClusterPairEngine) = eng.list.nstlist
@inline engine_nstlist(cm::CellMatrixEngine) = cm.nstlist
@inline engine_nstprune(eng::ClusterPairEngine) = eng.list.nstprune
@inline engine_nstprune(cm::CellMatrixEngine) = cm.nstprune
@inline set_intervals!(eng::ClusterPairEngine, nl::Integer, np::Integer) =
    (eng.list.nstlist = Int32(nl); eng.list.nstprune = Int32(np); nothing)
@inline set_intervals!(cm::CellMatrixEngine, nl::Integer, np::Integer) =
    (cm.nstlist = Int32(nl); cm.nstprune = Int32(np); nothing)
@inline request_rebuild!(eng::ClusterPairEngine) = request_build!(eng.list)
@inline request_rebuild!(cm::CellMatrixEngine) = (fill!(cm.need_rebuild, Int32(1)); nothing)
@inline engine_counts(eng::ClusterPairEngine) = eng.list.counts
@inline engine_counts(cm::CellMatrixEngine) = cm.counts
@inline engine_capacity_sig(eng::ClusterPairEngine) = (eng.list.necap, 0, 0, 0)
@inline engine_capacity_sig(cm::CellMatrixEngine) = (Int(cm.cap_col), Int(cm.cap_t), cm.max_sup, cm.ncols)

# =========================
#   `CellMatrixEngine` Top-Level Dispatch Interface
# =========================
"""Return `true` when `box` is wide enough for a `>= 3x3x3` zero-skin cell grid at `rmax`."""
@inline cell_matrix_eligible(box::NTuple{3,<:Real}, rmax::Real) =
    min(Float64(box[1]), Float64(box[2]), Float64(box[3])) >= 3.0 * Float64(rmax)

"""Return `true` when `CellMatrixEngine` can host `N` particles in `box` at `(rmax, skin)`
within the current device's shared-memory column bitonic-sort limit and `>= 3×3×3` grid."""
function cell_matrix_eligible(::Type{T}, N::Integer, box::NTuple{3,<:Real}, rmax::Real, skin::Real) where {T}
    CELL_MATRIX[] || return false
    rc = Float64(rmax)
    rc > 0.0 || return false
    Lx, Ly, Lz = Float64(box[1]), Float64(box[2]), Float64(box[3])
    Lmin = min(Lx, Ly, Lz)
    Lmin >= 3.06 * rc || return false
    skin_eff = min(Float64(skin), max(0.0, Lmin / 3.06 - rc))
    rlist = rc + skin_eff
    nx = max(3, floor(Int, GEOMETRY_SHRINK * Lx / rlist))
    ny = max(3, floor(Int, GEOMETRY_SHRINK * Ly / rlist))
    avg_c = Int(N) / max(nx * ny, 1)
    raw_col = ceil(Int, max(1.40 * avg_c + 48.0, avg_c + 64.0))
    return raw_col <= _cm_max_smem_cap(T)
end

"""
    compute_forces!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, em;
                    trace=false, add=false)

Run pair evaluation, coalesced unsort scatter, and water/solute exclusions on
cell buffers already populated by [`enqueue_prepare!`](@ref). `em` is a `Bool`
or `Val(:none)` / `Val(:scalar)` / `Val(:full)`.
"""
function compute_forces!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                         em::Val{EM}; trace::Bool=false, add::Bool=false) where {EM}
    enqueue_pairs!(cm, em; trace)
    enqueue_unsort_scatter!(cm, rx, ry, rz, q, fx, fy, fz, Epot, V, em; add)
    enqueue_exclusions!(cm, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, em; trace)
    return nothing
end

compute_forces!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                compute_energy::Bool; trace::Bool=false, add::Bool=false) =
    compute_forces!(cm, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                    compute_energy ? Val(:full) : Val(:none); trace, add)

"""
    compute!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box, em;
             trace=false, add=false)

Eager host-level evaluation: updates the device box, runs `enqueue_prepare!`
with automatic capacity / band-cross recovery, then evaluates forces/energies.
"""
function compute!(cm::CellMatrixEngine{T}, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                  box::NTuple{3,<:Real}, em::Val{EM}; trace::Bool=false, add::Bool=false) where {T,EM}
    copyto!(cm.geom, T[T(box[1]), T(box[2]), T(box[3])])
    enqueue_prepare!(cm, rx, ry, rz, q, typ)
    while ensure_capacity!(cm)
        enqueue_prepare!(cm, rx, ry, rz, q, typ)
    end
    compute_forces!(cm, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, em; trace, add)
    return nothing
end

compute!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
         box::NTuple{3,<:Real}, compute_energy::Bool; trace::Bool=false, add::Bool=false) =
    compute!(cm, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box,
             compute_energy ? Val(:full) : Val(:none); trace, add)

"""
    statistics(cm::CellMatrixEngine) -> NamedTuple

Grid dimensions, capacities, live LJ / zero-LJ cell occupancies, and exclusion counts.
"""
function statistics(cm::CellMatrixEngine)
    ns = Int(Array(cm.alloc_cnt)[1])
    tc = ns > 0 ? Array(cm.tile_cnt)[1:ns] : Int32[]
    return (grid=(Int(cm.nx), Int(cm.ny), Int(cm.nz)), ncols=cm.ncols,
            nsup=ns, max_sup=cm.max_sup,
            cap_col=Int(cm.cap_col), cap_t=Int(cm.cap_t),
            tiles=sum(Int, tc), max_tiles=isempty(tc) ? 0 : Int(maximum(tc)),
            n_lj_total=cm.n_lj_total, n_nolj_total=cm.n_nolj_total,
            n_waters=cm.n_waters, n_sol_excl=cm.n_sol_excl,
            skin_eff=Float64(cm.skin_eff), ljk=cm.ljk)
end
