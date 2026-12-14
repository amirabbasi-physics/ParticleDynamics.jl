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
mutable struct ClusterPairEngine{T,CP,DP,SW,PF<:AbstractClusterPairFunctor}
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
    fc_i32::CuMatrix{Int32}
    fc_i64::CuMatrix{Int64}
    accum_mode::Symbol
    use_fixed64::Bool
    fixed_scale::Float32
    inv_fixed_scale::Float64
    fixed32_scale::Float32
    inv_fixed32_scale::Float64
    fixed64_scale::Float32
    inv_fixed64_scale::Float64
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
    has_dc6::Bool                         # true iff any active dispersion pair has c6 != s6_a * s6_b
    ljp2_const::Any                       # constant NTuple{4|16,NTuple{2,Float32}} for n_act <= 4, else nothing
    pf::PF                                # short-range pair functor (`BuiltinLJFunctor` = built-in LJ)
    pf_data::Any                          # host-prepared GPU-adaptable static payload for custom `pf`
    pf_rc2::T                             # squared cutoff specific to `pf` (may be < `rmax²` when coul/disp > pf)
    pf_slot_ctx::Any                      # `nothing` for built-in LJ, else `CuVector{CTX}(nslot)`
    pf_channel_ex::Any                    # `nothing` or `CustomChannelExclusions` for multi-channel 1-2/1-3/1-4
    slow_stream::Union{Nothing,CuStream}  # reusable non-blocking stream for concurrent `slow_flat!`
    slow_ev_start::Union{Nothing,CuEvent}
    slow_ev_done::Union{Nothing,CuEvent}
    # v1.4 5-FMA squared-cubic near Coulomb, zero-LJ dual-cutoff roles & Tensor-Core prune toggle
    coul_sq::Union{Nothing,_FastCoulSqCubic}
    role_sort::Bool
    dual_roles::Any
    role_of_type::CuVector{UInt8}
    use_tensor_prune::Bool
    use_4w_split::Bool
end

# ---------- LJ active compaction (helpers `_analyze_lj_types_cp`, `_find_active_lj_types` in PairTableF32.jl,
#            `_compute_fixed64_scale`, `_make_ljp2_const_tuple` in CustomPairInterface.jl) ----------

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

# (`_separable` and `_build_cluster_anchor` live in CustomPairInterface.jl)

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
function _infer_engine_tol(tol::Union{Nothing,Real}, source)
    tol !== nothing && return Float64(tol)
    t_est = Inf
    if source isa Tuple && !isempty(source)
        s1 = source[1]
        if s1 isa ES.ElectrostaticsSolver
            t_est = min(t_est, _split_tolerance(s1.spec.split, s1.kernel, Float64(s1.spec.real_cutoff)))
        end
        if length(source) >= 2 && source[2] isa ES.DispersionSolver
            s2 = source[2]
            t_est = min(t_est, _dispersion_split_tolerance(s2.spec.split, Float64(s2.spec.real_cutoff)))
        end
    end
    return t_est
end

function _resolve_pair_cutoff2(::Type{T}, pair_functor::AbstractClusterPairFunctor,
                               pair_cutoff::Union{Nothing,Real}, rmax::Real) where {T}
    if pair_cutoff !== nothing
        rc = Float64(pair_cutoff)
    elseif pair_functor isa BuiltinLJFunctor
        rc = Float64(rmax)
    else
        rc_f = Float64(cluster_pair_cutoff(pair_functor))
        rc = rc_f > 0.0 ? rc_f : Float64(rmax)
    end
    (isfinite(rc) && rc >= 0.0) || throw(ArgumentError("pair_cutoff must be finite and >= 0."))
    return T(rc * rc)
end

function _resolve_c_size(::Type{T}, box::Union{NTuple{3,<:Real},TriclinicBox3},
                         rmax::Real, skin::Real, c_size::Union{Symbol,Integer}) where {T}
    if c_size isa Integer
        cs = Int(c_size)
        (cs == 4 || cs == 8) || throw(ArgumentError("c_size must be :auto, 4, or 8 (got $cs)."))
        (cs == 4 && T !== Float32) && throw(ArgumentError("c_size=4 requires Float32 force precision."))
        return Int32(cs)
    end
    c_size === :auto || throw(ArgumentError("c_size must be :auto, 4, or 8 (got :$c_size)."))
    T === Float32 || return Int32(8)
    # Standard cutoffs (`rc >= 0.70`) run faster on `C_8` (`~2.5x` fewer tiles/atomics than `C_4`);
    # `:auto` selects `C_4` only for ultra-short cutoffs (`rmax <= 0.55`), while `c_size=4` remains explicit.
    Float64(rmax) <= 0.55 || return Int32(8)
    bt = box isa TriclinicBox3 ? Definitions.triclinic_box_from_geom(box, Float64) :
         Definitions.TriclinicBox3{Float64}(box[1], box[2], box[3])
    h1, h2, h3 = Definitions.triclinic_perp_heights(bt)
    lmin = min(h1, h2, h3)
    lmax = max(bt.ax, bt.by, bt.cz)
    rl = Float64(rmax) + Float64(skin)
    compat = (rl > 0.0) && (lmin > 2.0 * rl) && (Float64(skin) < 0.25 * lmin) && (lmax <= 40.0 * rl)
    return compat ? Int32(4) : Int32(8)
end

function ClusterPairEngine(::Type{T}, N::Integer, box::Union{NTuple{3,<:Real},TriclinicBox3}; lj=nothing, coulomb=nothing,
                           selfc::Real=0.0, rmax::Real, skin::Real, prune_buffer::Real=0.5 * skin,
                           exceptions=nothing, lj_excluded::Bool=false, corrections=nothing,
                           source=nothing, dispersion=nothing, dselfc::Real=0.0,
                           ljsw=no_lj_switch(T), force_accumulation::Symbol=:float32,
                           typ=nothing, anchor=nothing, s6_weights=nothing,
                           pair_functor::PF=BuiltinLJFunctor(), pair_data=nothing,
                           pair_cutoff::Union{Nothing,Real}=nothing,
                           pair_channel_ex=nothing,
                           c_size::Union{Symbol,Integer}=:auto,
                           coul_sq::Union{Nothing,_FastCoulSqCubic}=nothing,
                           role_sort::Union{Symbol,Bool}=:auto,
                           dual_roles=nothing, role2_types=nothing,
                           use_tensor_prune::Bool=false,
                           tol::Union{Nothing,Real}=nothing,
                           use_4w_split::Bool=false) where {T,PF<:AbstractClusterPairFunctor}
    skin >= 0 && prune_buffer >= 0 && prune_buffer <= skin ||
        throw(ArgumentError("cluster pairs need 0 ≤ prune_buffer ≤ skin."))
    force_accumulation in (:float32, :fixed32, :fixed64, :auto) ||
        throw(ArgumentError("force_accumulation must be :float32, :fixed32, :fixed64 or :auto."))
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
            s6_def, rc2_tab = _table_dispersion_weights(lj.table, Int(ntypes))
            isapprox(rc2_tab, Float64(disp.rc2); rtol=1e-6) || throw(ArgumentError(
                "The Lennard-Jones cutoff ($(sqrt(rc2_tab))) must equal the dispersion real_cutoff ($(sqrt(Float64(disp.rc2))))."))
            s6_use = (s6_weights !== nothing && length(s6_weights) == Int(ntypes)) ? Float64.(s6_weights) : s6_def
            s6_host = T.(s6_use)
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
    elseif ljk == LJ_UNIFORM || ljk == LJ_SEPARABLE || ljk == LJ_LB_SHARED
        same_rc = lrc2u > zero(T)
    elseif (ljk == LJ_TABLE_SHARED || ljk == LJ_TABLE_GLOBAL) && lj !== nothing
        rc2_ref = _uniform_active_rc2(lj.table, Int(ntypes))
        if rc2_ref > 0.0 && (dispersion === nothing || isapprox(rc2_ref, Float64(disp.rc2); rtol=(T === Float32 ? 1e-6 : 1e-12)))
            same_rc = true
            lrc2u == zero(T) && (lrc2u = T(rc2_ref))
        end
    end
    tol_est = _infer_engine_tol(tol, source)
    accum_mode = _select_accum_mode(T, force_accumulation, tol_est)
    use_fixed64 = (accum_mode === :fixed64)
    fixed64_scale, inv_fixed64_scale = _compute_fixed64_scale(lj, coulomb)
    fixed32_scale, inv_fixed32_scale = _compute_fixed32_scale(lj, coulomb)
    fixed_scale = accum_mode === :fixed32 ? fixed32_scale : fixed64_scale
    inv_fixed_scale = accum_mode === :fixed32 ? inv_fixed32_scale : inv_fixed64_scale
    n_coul_nz = exs === nothing ? Int32(0) : Int32(count(!iszero, Array(exs)) ÷ 2)
    n_lj_nz = exlj === nothing ? Int32(0) : Int32(count(!iszero, Array(exlj)) ÷ 2)
    has_lj_t = CuVector{UInt8}(has_lj_h)
    has_zero_lj = (ljk != LJ_NONE && ljk != LJ_MIXED) && any(==(UInt8(1)), has_lj_h) && any(==(UInt8(0)), has_lj_h)
    typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act =
        _compact_lj_types_cp(T, ljp_host, Int(ntypes), has_lj_h, s6_host, lb_host, ljk, has_disp)
    has_dc6 = _detect_has_dc6(ljp_host, s6_host, Int(ntypes), has_disp)
    swm_eng = _lj_switch_mode(ljsw)
    sljp2_scalar_ok = false
    lrc2_unif = lrc2u > zero(T) ? lrc2u : (ljk == LJ_UNIFORM ? lj_uniform[3] : _uniform_active_rc2(T, ljp_host))
    rc2_sc = same_rc ? (coulomb !== nothing ? coul.rc2 : lrc2_unif) : lrc2_unif
    if ljk_act == LJ_TABLE_SHARED && rc2_sc > zero(T)
        lrc2u == zero(T) && (lrc2u = rc2_sc)
        if has_disp || swm_eng == 1 || swm_eng == 2
            sljp2_scalar_ok = true
        else
            any_esh = any(e -> e[4] != zero(T), ljp_host)
            if !any_esh
                sljp2_scalar_ok = true
            elseif Float64(rc2_sc) > 0.0
                irc6_cand = 1.0 / Float64(rc2_sc)^3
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
    coul_tab = (T === Float32 && coulomb !== nothing) ? _upload_cubic_tab(_get_or_fit_coul_cubic_f32(coul)) : nothing
    coul_sq_eff = (T === Float32 && coulomb !== nothing) ? (coul_sq !== nothing ? coul_sq : _lookup_coul_sqcubic(coul)) : nothing
    disp_tab = (T === Float32 && dispersion !== nothing) ? _upload_cubic_tab(_get_or_fit_disp_cubic_f32(disp)) : nothing
    ljp2_const = (T === Float32 && ljk_act == LJ_TABLE_SHARED && 1 <= Int(n_act) <= 4) ?
                 _make_ljp2_const_tuple(Array(ljp2_act), Int(n_act)) : nothing
    lrc2_dr = lrc2u > zero(T) ? lrc2u : (ljk == LJ_UNIFORM ? lj_uniform[3] : _uniform_active_rc2(T, ljp_host))
    dr_eff, role_of_type, rsort_eff = _init_dual_roles(
        T, has_zero_lj, same_rc, coulomb !== nothing, coul.rc2, lrc2_dr, skin, prune_buffer,
        has_lj_h, dual_roles, role_sort, role2_types)
    c_eff = _resolve_c_size(T, box, rmax, skin, c_size)
    list = ClusterPairList(N, box, T; c_size=c_eff)
    anc_h = _build_cluster_anchor(Int(N), exo, exj, anchor)
    anc_h !== nothing && (list.anchor = CuVector{Int32}(anc_h))
    pf_rc2 = _resolve_pair_cutoff2(T, pair_functor, pair_cutoff, rmax)
    return ClusterPairEngine{T,typeof(coul),typeof(disp),typeof(ljsw),PF}(
        list, ljk, lj_excluded, ljp, lb_ljp, ntypes, s6t, s12t, lrc2u, irc6,
        coulomb !== nothing, coul, T(selfc), T(rmax), T(skin), T(prune_buffer),
        exo, exj, exs, exlj, CuMatrix{T}(undef, 0, 3), CuMatrix{Int32}(undef, 0, 3),
        CuMatrix{Int64}(undef, 0, 3), accum_mode, use_fixed64,
        fixed_scale, inv_fixed_scale, fixed32_scale, inv_fixed32_scale, fixed64_scale, inv_fixed64_scale,
        CuVector{T}(undef, 0), CuMatrix{T}(undef, 0, 6), source, corrections,
        CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1), dispersion !== nothing, disp, T(dselfc), ljsw, same_rc, n_coul_nz, n_lj_nz,
        lj_uniform, has_lj_t, has_zero_lj,
        typ_map, n_act, ljk_act, ljp_act, ljp2_act, lb_ljp_act, s6t_act,
        sljp2_scalar_ok, coul_tab, disp_tab, has_dc6, ljp2_const,
        pair_functor, pair_data, pf_rc2, nothing, pair_channel_ex, nothing, nothing, nothing,
        coul_sq_eff, rsort_eff, dr_eff, role_of_type, use_tensor_prune, use_4w_split)
end

@inline list_c_size(eng::ClusterPairEngine)::Int = Int(eng.list.c_size)

@inline _is_custom_pair(::ClusterPairEngine{T,CP,DP,SW,BuiltinLJFunctor}) where {T,CP,DP,SW} = false
@inline _is_custom_pair(::ClusterPairEngine) = true

function _ensure_slow_stream!(eng::ClusterPairEngine)
    if eng.slow_stream === nothing && !ES._stream_is_capturing()
        eng.slow_stream = CUDA.CuStream(; flags=CUDA.CUDACore.STREAM_NON_BLOCKING)
        eng.slow_ev_start = CUDA.CuEvent(CUDA.CUDACore.EVENT_DISABLE_TIMING)
        eng.slow_ev_done = CUDA.CuEvent(CUDA.CUDACore.EVENT_DISABLE_TIMING)
    end
    return nothing
end

# ---------- setup, capability cache & low-level engine helpers ----------

# Geometry and storage for this box (host boundary, allocates when it changes).
function setup!(eng::ClusterPairEngine{T}, box; rz=nothing) where {T}
    L = eng.list
    bx, by, bz = _box_lengths_T(Float64, box)
    z_ext = (rz !== nothing && bz > 1.5 * max(bx, by)) ? _estimate_z_extent(rz, bz) : nothing
    rl_eff = (eng.dual_roles !== nothing && eng.dual_roles.active) ?
             max(Float64(eng.rmax + eng.skin), sqrt(Float64(eng.dual_roles.rl2_L))) : Float64(eng.rmax + eng.skin)
    changed = setup!(L, box, rl_eff, eng.exj === nothing ? 0 : length(eng.exj); z_extent=z_ext)
    if size(eng.fc, 1) != L.nslot
        eng.fc = CUDA.zeros(T, L.nslot, 3)
        eng.Ec = CUDA.zeros(T, L.nslot)
        eng.Vc = CUDA.zeros(T, L.nslot, 6)
    end
    if eng.accum_mode === :fixed32 && size(eng.fc_i32, 1) != L.nslot
        eng.fc_i32 = CUDA.zeros(Int32, L.nslot, 3)
    end
    if eng.accum_mode === :fixed64 && size(eng.fc_i64, 1) != L.nslot
        eng.fc_i64 = CUDA.zeros(Int64, L.nslot, 3)
    end
    if _is_custom_pair(eng)
        CTX = cluster_pair_slot_type(eng.pf, T)
        if !(eng.pf_slot_ctx isa CuVector{CTX}) || length(eng.pf_slot_ctx) != L.nslot
            eng.pf_slot_ctx = _alloc_zero_cuvec(CTX, L.nslot)
        end
    end
    T === Float32 && _ensure_slow_stream!(eng)
    _ensure_undirected_exclusions!(L, eng.exo, eng.exj, eng.exs, eng.exlj)
    return changed
end

@inline function _use_f32_shift_active(eng::ClusterPairEngine{T}) where {T}
    (T === Float32) || return false
    L = eng.list
    rl = L.rlist
    rl > zero(T) || return false
    if L.triclinic
        h1, h2, h3 = Definitions.triclinic_perp_heights(L.box_tri)
        lmin = min(h1, h2, h3)
        lmax = max(L.box_tri.ax, L.box_tri.by, L.box_tri.cz)
    else
        Lx, Ly, Lz = L.box
        lmin = min(Lx, Ly, Lz)
        lmax = max(Lx, Ly, Lz)
    end
    return (lmin > T(2) * rl) && (eng.skin < T(0.25) * lmin) && (lmax <= T(40) * rl)
end

@inline _safe_pad(eng::ClusterPairEngine{T}) where {T} =
    T(1.1) * (eng.rmax + eng.skin + eng.prune_buffer)

"""Slot force accumulator of the pair kernel: `Fixed32ForceMatrix` (`:fixed32`),
`Fixed64ForceMatrix` (`:fixed64`), or floating-point `fc` (`:float32` / `Float64`)."""
function _slot_forces(eng::ClusterPairEngine)
    eng.accum_mode === :fixed32 &&
        return Fixed32ForceMatrix(eng.fc_i32, eng.list.counts, eng.fixed32_scale, eng.inv_fixed32_scale)
    eng.accum_mode === :fixed64 &&
        return Fixed64ForceMatrix(eng.fc_i64, eng.list.counts, eng.fixed64_scale, eng.inv_fixed64_scale)
    return eng.fc
end
@inline _slot_force_scale(eng::ClusterPairEngine) = eng.fixed_scale
@inline _slot_fc_data(eng::ClusterPairEngine) =
    eng.accum_mode === :fixed32 ? eng.fc_i32 : (eng.accum_mode === :fixed64 ? eng.fc_i64 : eng.fc)
@inline _slot_accum_val(eng::ClusterPairEngine) =
    eng.accum_mode === :fixed32 ? Val(:i32) : (eng.accum_mode === :fixed64 ? Val(:i64) : Val(:f32))

function zero_slot_forces!(eng::ClusterPairEngine)
    size(eng.fc_i32, 1) > 0 && fill!(eng.fc_i32, Int32(0))
    size(eng.fc_i64, 1) > 0 && fill!(eng.fc_i64, Int64(0))
    size(eng.fc, 1) > 0 && fill!(eng.fc, zero(eltype(eng.fc)))
    return nothing
end

"""Promote `eng` from `:fixed32` to `:fixed64` after Stage-1/Stage-2 overflow, allocating/zeroing
`fc_i64`, clearing `CL_ERR`, and synchronizing `eng.fixed_scale` / `eng.use_fixed64`."""
function promote_fixed64!(eng::ClusterPairEngine{T}) where {T}
    T === Float32 || return eng
    L = eng.list
    eng.accum_mode = :fixed64
    eng.use_fixed64 = true
    eng.fixed_scale = eng.fixed64_scale
    eng.inv_fixed_scale = eng.inv_fixed64_scale
    if size(eng.fc_i64, 1) != L.nslot
        eng.fc_i64 = CUDA.zeros(Int64, L.nslot, 3)
    else
        fill!(eng.fc_i64, Int64(0))
    end
    size(eng.fc_i32, 1) > 0 && fill!(eng.fc_i32, Int32(0))
    copyto!(view(L.counts, CL_ERR:CL_ERR), Int32[0])
    return eng
end

@inline _is_mono_poly(::CoulombPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M
@inline _is_mono_poly(::DispersionPolynomial{T,NE,NF,M}) where {T,NE,NF,M} = M
@inline _is_mono_poly(::_FastCoulTab) = true
@inline _is_mono_poly(::_FastDispTab) = true
@inline _is_mono_poly(::_FastCoulSqCubic) = true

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

# Hardware-general occupancy & SMEM staging selector for `fast_clean!` split launches.
# 2-warp (`threads=64, maxregs=64`, 0 B spill) preserves full `ks` parallelism, 16 CTAs/SM
# occupancy, and maximum concurrent overlap with `slow_stream`. SMEM-staging `ctab` (32 bins =
# 512 B) fits strictly within the 2 KiB/CTA tier on `LJ_UNIFORM` (`1968 B <= 2048 B`), while
# `LJ_TABLE_SHARED` keeps L1/RO `LDG` + `__constant__` `ljp2_const` at 16 CTAs/SM.
function _select_split_launch_cfg(eng::ClusterPairEngine{Float32}, c_r2, d_r2, ljk_use::Int, mr::Int)
    use_4w = eng.use_4w_split && (eng.accum_mode === :fixed32)
    mr_clean = use_4w ? (mr <= 0 ? 0 : min(48, mr)) : (mr <= 0 ? 0 : min(64, mr))
    ctab_cap = (ljk_use == LJ_UNIFORM && eng.coulomb && (c_r2 isa _FastCoulTab) &&
                c_r2.nbins <= Int32(32)) ? 32 : 0
    dtab_cap = 0
    ljp2_arg = (ljk_use == LJ_TABLE_SHARED && eng.ljp2_const !== nothing) ? eng.ljp2_const : eng.ljp2_act
    ljp2_cap = 0
    share_ku = eng.coulomb && eng.dispersion && (c_r2 isa _FastCoulTab) && (d_r2 isa _FastDispTab) &&
               (c_r2.nbins == d_r2.nbins) && (c_r2.inv_h == d_r2.inv_h)
    return use_4w, mr_clean, ctab_cap, dtab_cap, ljp2_cap, share_ku, ljp2_arg
end
