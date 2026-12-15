# Included in ParticleDynamics.BondedForces (from BondedOwnerTiles.jl).
# Per-Tile SMEM Owner Bonded + Static14 Kernel v2:
#   - SMEM owned-atom coordinate cache (`s_rx, s_ry, s_rz`) preloaded once per CTA
#   - `+1` bank padding (`STRIDE = TILE + 1`) eliminating 3-way SMEM bank conflicts
#   - 3 `Int32` SMEM atomics at scale 2^16 matching `fc_i32` (half the atomic traffic
#     of v1's 6-atomic dual fixed-point, with exact floating-point overflow fallback)
#   - Compact SMEM segment boundary LUT + half-warp (16) / exact (1) segment packing
#     for multi-family valence + Static14 (kills 50-65% warp-32 padding waste)
#   - Analytical tile-width cost model (`w=64` ApoA1/BACE, `w=32` DHFR/TYK2, 128 thr/CTA)
#   - Transparent `static_ok[1] == 0` recovery latch (kills serialized dyn-guard launch)
#   - Static14 fused as family `NF+1` in `_grouped_bonded_s14_kernel!` fallback.

const _OWNER_V2_I32_SCALE     = Float32(1 << 16)
const _OWNER_V2_INV_I32_F64   = 1.0 / 65536.0
const _OWNER_V2_MAX_FANIN     = 4096
const _OWNER_V2_DIRECT_LIMIT  = Int32(1 << 29)

@inline function owner_tile_v2_fix_limit(max_fan_in::Int)::Float32
    (0 < max_fan_in <= _OWNER_V2_MAX_FANIN) || return 0.0f0
    return prevfloat(Float32((Int(1) << 29) ÷ max_fan_in)) * Float32(_OWNER_V2_INV_I32_F64)
end

struct BondedOwnerTileV2Plan{VI<:AbstractVector{Int32},MI<:AbstractMatrix{Int32}}
    tile_width::Int; pack_width::Int; n_atoms::Int; n_tiles::Int; n_families::Int
    has_static14::Bool; n_segments::Int; n_unique_terms::Int; n_listed_terms::Int
    n_padded_slots::Int; max_fan_in::Int; fix_limit::Float32; use_fix::Bool
    tile_base::VI; tile_start::VI; tile_ends::MI; term_ids::VI
end

const BondedOwnerTileV2HostPlan = BondedOwnerTileV2Plan{Vector{Int32},Matrix{Int32}}

function _owner_v2_try_width(family_atoms::Vector{Vector{Vector{Int32}}}, s14_pairs,
                             N::Int, width::Int, max_fan_in::Int, fix_limit::Float32,
                             use_fix::Bool, n_unique::Int, max_duplication::Float64,
                             req_pack_width::Int)
    nf = length(family_atoms)
    has_s14 = s14_pairs !== nothing && !isempty(s14_pairs)
    n_segs = nf + (has_s14 ? 1 : 0)
    n_all = cld(N, width)
    bins = [Vector{Vector{Int32}}([Int32[] for _ in 1:n_segs]) for _ in 1:n_all]
    work = 0; covered = Int[]; sizehint!(covered, 8)
    @inbounds for f in 1:nf
        cols = family_atoms[f]; isempty(cols) && continue
        K = length(cols); nt = length(cols[1])
        for t in 1:nt
            empty!(covered)
            for c in 1:K
                a = Int(cols[c][t]); (1 <= a <= N) || continue
                tile = (a - 1) ÷ width + 1
                if !(tile in covered)
                    push!(covered, tile); push!(bins[tile][f], Int32(t)); work += 1
                end
            end
        end
    end
    if has_s14
        s_seg = nf + 1
        @inbounds for t in eachindex(s14_pairs)
            p = s14_pairs[t]
            i = Int(p[1] isa VecElement ? p[1].value : p[1])
            j = Int(p[2] isa VecElement ? p[2].value : p[2])
            ti = (1 <= i <= N) ? ((i - 1) ÷ width + 1) : 0
            tj = (1 <= j <= N) ? ((j - 1) ÷ width + 1) : 0
            ti > 0 && (push!(bins[ti][s_seg], Int32(t)); work += 1)
            (tj > 0 && tj != ti) && (push!(bins[tj][s_seg], Int32(t)); work += 1)
        end
    end
    Float64(work) > max_duplication * Float64(n_unique) && return nothing
    populated = count(tile -> any(!isempty, bins[tile]), 1:n_all)
    populated == 0 && return nothing
    # Compact half-warp (16) packing for 1..5 families; exact (1) packing for 6+ segments (0% padding waste!).
    pw = req_pack_width > 0 ? req_pack_width : (n_segs >= 6 ? 1 : 16)
    tile_base = Vector{Int32}(undef, populated)
    tile_start = Vector{Int32}(undef, populated)
    tile_ends = Matrix{Int32}(undef, n_segs, populated)
    term_ids = Int32[]; sizehint!(term_ids, work + populated * n_segs * min(pw, 8))
    b = 0
    @inbounds for tile in 1:n_all
        segs = bins[tile]; any(!isempty, segs) || continue
        b += 1
        tile_base[b] = Int32((tile - 1) * width + 1)
        tile_start[b] = Int32(length(term_ids))
        for s in 1:n_segs
            lst = segs[s]; n_s = length(lst)
            if n_s > 0
                append!(term_ids, lst)
                if pw > 1
                    pad = cld(n_s, pw) * pw - n_s
                    for _ in 1:pad; push!(term_ids, Int32(0)); end
                end
            end
            tile_ends[s, b] = Int32(length(term_ids))
        end
    end
    n_padded = length(term_ids)
    n_padded > typemax(Int32) - 256 && return nothing
    return BondedOwnerTileV2HostPlan(width, pw, N, populated, nf, has_s14, n_segs,
                                     n_unique, work, n_padded, max_fan_in, fix_limit, use_fix,
                                     tile_base, tile_start, tile_ends, term_ids)
end

@inline function owner_tile_v2_cost(n_padded_slots::Int, populated::Int, n_sms::Int)::Float64
    return Float64(n_padded_slots) * max(1.0, 0.5 * Float64(max(n_sms, 1)) / Float64(max(populated, 1)))
end

"""
    plan_bonded_owner_tiles_v2_host(family_atoms, N; static14_ij=nothing, n_sms=80,
                                    max_duplication=1.45, force_tile=0, pack_width=0,
                                    auto_mode=true, use_fixed=true)
        -> Union{Nothing,BondedOwnerTileV2HostPlan}

Analytical cost-model owner-tile v2 planner minimizing
`padded_slots(w) * max(1, 0.5 * n_sms / populated(w))` subject to `duplication <= max_duplication`
(`w=64` on ApoA1/BACE, `w=32` on DHFR/TYK2, compact half-warp/exact segment packing for 6+ segments).
"""
function plan_bonded_owner_tiles_v2_host(family_atoms::Vector{Vector{Vector{Int32}}}, N::Int;
                                         static14_ij=nothing, n_sms::Int=80,
                                         max_duplication::Float64=1.45, force_tile::Int=0,
                                         pack_width::Int=0, auto_mode::Bool=true, use_fixed::Bool=true)
    nf = length(family_atoms)
    (N <= 0 || nf == 0 || nf > _BONDED_GROUP_MAX) && return nothing
    n_s14 = static14_ij === nothing ? 0 : length(static14_ij)
    n_unique = n_s14
    fan_in = zeros(Int, N)
    @inbounds for f in 1:nf
        cols = family_atoms[f]; isempty(cols) && continue
        nt = length(cols[1]); n_unique += nt
        for col in cols, t in 1:nt
            a = Int(col[t]); (1 <= a <= N) && (fan_in[a] += 1)
        end
    end
    if n_s14 > 0
        @inbounds for t in 1:n_s14
            p = static14_ij[t]
            i = Int(p[1] isa VecElement ? p[1].value : p[1])
            j = Int(p[2] isa VecElement ? p[2].value : p[2])
            (1 <= i <= N) && (fan_in[i] += 1)
            (1 <= j <= N) && (fan_in[j] += 1)
        end
    end
    (n_unique == 0 || (auto_mode && force_tile == 0 && n_unique < 128)) && return nothing
    max_fan_in = maximum(fan_in)
    flim = use_fixed ? owner_tile_v2_fix_limit(max_fan_in) : 0.0f0
    fix_on = use_fixed && flim > 0.0f0
    if force_tile != 0
        force_tile in (16, 32, 64) ||
            throw(ArgumentError("force_tile must be 0, 16, 32, or 64; got $(force_tile)."))
        return _owner_v2_try_width(family_atoms, static14_ij, N, force_tile,
                                   max_fan_in, flim, fix_on, n_unique, max(max_duplication, 2.0), pack_width)
    end
    dup_cap = auto_mode ? max_duplication : max(max_duplication, 2.0)
    best = nothing
    best_cost = Inf
    for w in (64, 32, 16)
        p = _owner_v2_try_width(family_atoms, static14_ij, N, w,
                                max_fan_in, flim, fix_on, n_unique, dup_cap, pack_width)
        p === nothing && continue
        c = owner_tile_v2_cost(p.n_padded_slots, p.n_tiles, n_sms)
        if c < best_cost
            best_cost = c; best = p
        end
    end
    (best === nothing || (auto_mode && best.n_tiles < 4)) && return nothing
    return best
end

function build_bonded_owner_tile_v2_plan(terms::BondedTerms, N::Int;
                                         static14_ij=nothing, n_sms::Int=0,
                                         max_duplication::Float64=1.45, force_tile::Int=0,
                                         pack_width::Int=0, auto_mode::Bool=true,
                                         force_eltype::Type{<:AbstractFloat}=Float32)
    (terms.dim == 3 && !isempty(terms)) || return nothing
    active_cols = Vector{Vector{Int32}}[]
    for fam in terms.families
        length(fam.table) == 0 && continue
        push!(active_cols, Vector{Int32}[Array(col) for col in fam.table.atoms])
    end
    (isempty(active_cols) || length(active_cols) > _BONDED_GROUP_MAX) && return nothing
    s14_h = static14_ij === nothing ? nothing : (static14_ij isa CuArray ? Array(static14_ij) : static14_ij)
    sms = n_sms > 0 ? n_sms : _owner_device_sms()
    hp = plan_bonded_owner_tiles_v2_host(active_cols, N;
        static14_ij=s14_h, n_sms=sms, max_duplication, force_tile, pack_width,
        auto_mode, use_fixed=(force_eltype === Float32))
    hp === nothing && return nothing
    return BondedOwnerTileV2Plan(
        hp.tile_width, hp.pack_width, hp.n_atoms, hp.n_tiles, hp.n_families,
        hp.has_static14, hp.n_segments, hp.n_unique_terms, hp.n_listed_terms,
        hp.n_padded_slots, hp.max_fan_in, hp.fix_limit, hp.use_fix,
        CuArray(hp.tile_base), CuArray(hp.tile_start), CuArray(hp.tile_ends), CuArray(hp.term_ids))
end

# ---------------------------- v2 SMEM Coord Cache + 3-Atomic Bank-Padded Accum ----------------------------

@inline function _owner_v2_coord(a::Int32, base_u::UInt32, s_rx, s_ry, s_rz,
                                 rx_c, ry_c, rz_c, ::Val{TILE}) where {TILE}
    Tr = eltype(s_rx)
    u = (a % UInt32) - base_u
    @inbounds if u < UInt32(TILE)
        idx = Int(u) + 1
        return SVector{3,Tr}(s_rx[idx], s_ry[idx], s_rz[idx])
    end
    @inbounds return SVector{3,Tr}(rx_c[a], ry_c[a], rz_c[a])
end

@inline function _owner_v2_smem_add3!(s_f, s_i, lane0::UInt32, fx::Tf, fy::Tf, fz::Tf,
                                      fix_limit::Float32, ::Val{STRIDE}, ::Val{USE_FIX}) where {Tf<:AbstractFloat,STRIDE,USE_FIX}
    i1 = Int(lane0) + 1; i2 = i1 + STRIDE; i3 = i2 + STRIDE
    @inbounds begin
        if USE_FIX && Tf === Float32 && abs(fx) < fix_limit && abs(fy) < fix_limit && abs(fz) < fix_limit
            Definitions.@red s_i[i1] += _owner_f32_to_i32_rn(fx * _OWNER_V2_I32_SCALE)
            Definitions.@red s_i[i2] += _owner_f32_to_i32_rn(fy * _OWNER_V2_I32_SCALE)
            Definitions.@red s_i[i3] += _owner_f32_to_i32_rn(fz * _OWNER_V2_I32_SCALE)
            return nothing
        end
        Ts = eltype(s_f)
        Definitions.@red s_f[i1] += Ts(fx); Definitions.@red s_f[i2] += Ts(fy); Definitions.@red s_f[i3] += Ts(fz)
    end
    return nothing
end

@generated function _owner_v2_accum_owned!(s_f, s_i, base_u::UInt32, atoms::NTuple{K,Int32}, F::NTuple{K},
                                           fix_limit::Float32, ::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {K,TILE,STRIDE,USE_FIX}
    stmts = Expr[quote
        u = (atoms[$a] % UInt32) - base_u
        if u < UInt32($TILE)
            Fa = F[$a]; Ts = eltype(s_f)
            _owner_v2_smem_add3!(s_f, s_i, u, Ts(Fa[1]), Ts(Fa[2]), Ts(Fa[3]), fix_limit, vs, vf)
        end
    end for a in 1:K]
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return nothing))
end

@inline function _eval_owner_v2_arity!(::Val{2}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                       s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                       s_f, s_i, base_u::UInt32, fix_limit::Float32,
                                       status, state, err_idx::Int, err_code::Int64,
                                       t::Int, fam_idx::Int, vt::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {Tr,TILE,STRIDE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(2))
        r1 = _owner_v2_coord(slots[1], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        r2 = _owner_v2_coord(slots[2], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        d12 = _mic_delta_box_tc(Tc, r2, r1, box, L, h)
        F, _, ok = eval_bonded_term(kind, coeffs, p, (zero(d12), d12), Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_v2_accum_owned!(s_f, s_i, base_u, slots, F, fix_limit, vt, vs, vf)
    end
    return nothing
end

@inline function _eval_owner_v2_arity!(::Val{3}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                       s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                       s_f, s_i, base_u::UInt32, fix_limit::Float32,
                                       status, state, err_idx::Int, err_code::Int64,
                                       t::Int, fam_idx::Int, vt::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {Tr,TILE,STRIDE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(3))
        r2 = _owner_v2_coord(slots[2], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        r1 = _owner_v2_coord(slots[1], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        a = _mic_delta_box_tc(Tc, r1, r2, box, L, h)
        r3 = _owner_v2_coord(slots[3], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        b = _mic_delta_box_tc(Tc, r3, r2, box, L, h)
        F, _, ok = eval_bonded_term(kind, coeffs, p, (a, zero(a), b), Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_v2_accum_owned!(s_f, s_i, base_u, slots, F, fix_limit, vt, vs, vf)
    end
    return nothing
end

@inline function _eval_owner_v2_arity!(::Val{4}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                       s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                       s_f, s_i, base_u::UInt32, fix_limit::Float32,
                                       status, state, err_idx::Int, err_code::Int64,
                                       t::Int, fam_idx::Int, vt::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {Tr,TILE,STRIDE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(4))
        r1 = _owner_v2_coord(slots[1], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        r2 = _owner_v2_coord(slots[2], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        b1 = _mic_delta_box_tc(Tc, r2, r1, box, L, h)
        r3 = _owner_v2_coord(slots[3], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        b2 = _mic_delta_box_tc(Tc, r3, r2, box, L, h)
        r4 = _owner_v2_coord(slots[4], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        b3 = _mic_delta_box_tc(Tc, r4, r3, box, L, h)
        F, _, ok = kind isa _BuiltinTorsionKind ? _local_forces_vecs(kind, coeffs, p, b1, b2, b3) :
            begin; p3 = b1 + b2; eval_bonded_term(kind, coeffs, p, (zero(b1), b1, p3, p3 + b3), Val(false)); end
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_v2_accum_owned!(s_f, s_i, base_u, slots, F, fix_limit, vt, vs, vf)
    end
    return nothing
end

@generated function _owner_v2_coords(slots::NTuple{K,Int32}, base_u::UInt32,
                                     s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt::Val{TILE}) where {K,TILE}
    exprs = [:( _owner_v2_coord(slots[$a], base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt) ) for a in 1:K]
    return Expr(:block, Expr(:meta, :inline), :(return ($(exprs...),)))
end

@inline function _eval_owner_v2_arity!(::Val{K}, kind, coeffs, atoms::NTuple{K,<:Any}, ptype,
                                       s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                       s_f, s_i, base_u::UInt32, fix_limit::Float32,
                                       status, state, err_idx::Int, err_code::Int64,
                                       t::Int, fam_idx::Int, vt::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {K,Tr,TILE,STRIDE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots = _load_slots(atoms, t, nothing); p = _ldg(ptype)[t]
        r = _owner_v2_coords(slots, base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
        pos_t = _chain_positions_box(r, box, L, h)
        pos = Tc === Tr ? pos_t : map(SVector{3,Tc}, pos_t)
        F, _, ok = eval_bonded_term(kind, coeffs, p, pos, Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_v2_accum_owned!(s_f, s_i, base_u, slots, F, fix_limit, vt, vs, vf)
    end
    return nothing
end

@inline function _eval_owner_v2_s14_force(p::OwnerStatic14Payload{T}, ri::SVector{3,Tr}, rj::SVector{3,Tr},
                                          box, L::NTuple{3,Tr}, h::NTuple{3,Tr}, t::Int,
                                          ::Val{DISP}, ::Val{VDWMOD}) where {T,Tr,DISP,VDWMOD}
    @inbounds begin
        v4 = _ldg(p.c0)[t]; qq = v4[1].value; c6_6 = v4[2].value; c12_12 = v4[3].value; lrc2 = v4[4].value
        d = _mic_delta_box_tc(T, ri, rj, box, L, h)
        dx, dy, dz = d[1], d[2], d[3]
        r2 = fma(dx, dx, fma(dy, dy, dz * dz))
        rinv = _owner_rsqrt(r2); rinv2 = rinv * rinv; f = qq * rinv2 * rinv
        if DISP
            e4 = _ldg(p.ce)[t]; c6_s = e4[1].value; c12_s = e4[2].value; c6m_s = e4[3].value; esh_s = e4[4].value
            if c6_s != zero(T) || c12_s != zero(T) || c6m_s != zero(T) || esh_s != zero(T)
                ir6 = rinv2 * rinv2 * rinv2
                if r2 < lrc2
                    flj = fma(c12_12, ir6, -T(6) * c6m_s) * ir6 * rinv2
                    if p.disp_dc6 && (dc6_s = c6_s - c6m_s) != zero(T)
                        sw, dsw = _owner_quintic_sw(clamp((r2 * rinv - p.disp_rsw) * p.disp_inv_dw, zero(T), one(T)), p.disp_inv_dw)
                        flj += sw * (-T(6) * dc6_s * ir6 * rinv2) - (dsw * rinv) * (-dc6_s * ir6)
                    end
                    f += flj
                else
                    f += -T(6) * c6m_s * ir6 * rinv2
                end
            end
        elseif r2 < lrc2
            ir6 = rinv2 * rinv2 * rinv2
            if VDWMOD == 1
                xs = max(r2 * rinv - p.ljsw_rsw, zero(T)); xs2 = xs * xs; xs3 = xs2 * xs
                df = c12_12 * muladd(p.ljsw_B12, xs3, p.ljsw_A12 * xs2) - c6_6 * muladd(p.ljsw_B6, xs3, p.ljsw_A6 * xs2)
                f += fma(c12_12, ir6, -c6_6) * ir6 * rinv2 - df * rinv
            elseif VDWMOD == 2
                sw, dsw = _owner_quintic_sw(clamp((r2 * rinv - p.ljsw_rsw) * p.ljsw_inv_d, zero(T), one(T)), p.ljsw_inv_d)
                e4 = _ldg(p.ce)[t]; c6_s = e4[1].value; c12_s = e4[2].value
                f += sw * (fma(c12_12, ir6, -c6_6) * ir6 * rinv2) - (dsw * rinv) * (fma(c12_s, ir6, -c6_s) * ir6)
            else
                f = fma(fma(c12_12, ir6, -c6_6), ir6 * rinv2, f)
            end
        end
        return f * dx, f * dy, f * dz
    end
end

@generated function _eval_owner_v2_fams!(fams::NTuple{NF,Any}, s_ends, t_start::Int, pos::Int, t::Int,
                                         s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L, h, s_f, s_i, base_u::UInt32,
                                         fix_limit::Float32, status, state, err_idx::Int, err_code::Int64,
                                         vt::Val{TILE}, vs::Val{STRIDE}, vf::Val{USE_FIX}) where {NF,TILE,STRIDE,USE_FIX}
    stmts = Expr[:(prev_e = t_start)]
    for k in 1:NF
        push!(stmts, quote
            cur_e = Int(@inbounds s_ends[$k])
            if pos > prev_e && pos <= cur_e
                fk = fams[$k]
                _eval_owner_v2_arity!(bonded_arity(fk[1]), fk[1], fk[2], fk[3], fk[4],
                                      s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L, h, s_f, s_i, base_u,
                                      fix_limit, status, state, err_idx, err_code, t, fk[5], vt, vs, vf)
                return cur_e
            end
            prev_e = cur_e
        end)
    end
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return prev_e))
end

@inline function _owner_v2_write_fc!(fc_out::AbstractMatrix{Int32}, slot::Int,
                                     s_i_x::Int32, s_i_y::Int32, s_i_z::Int32,
                                     f_x::Tf, f_y::Tf, f_z::Tf, ::Val{USE_FIX}) where {Tf,USE_FIX}
    if USE_FIX && f_x == zero(Tf) && f_y == zero(Tf) && f_z == zero(Tf) &&
       hasfield(typeof(fc_out), :scale) && fc_out.scale == _OWNER_V2_I32_SCALE &&
       abs(s_i_x) < _OWNER_V2_DIRECT_LIMIT && abs(s_i_y) < _OWNER_V2_DIRECT_LIMIT && abs(s_i_z) < _OWNER_V2_DIRECT_LIMIT
        @inbounds begin
            Definitions.@red fc_out[slot, 1] += s_i_x
            Definitions.@red fc_out[slot, 2] += s_i_y
            Definitions.@red fc_out[slot, 3] += s_i_z
        end
        return nothing
    end
    fx64 = USE_FIX ? fma(Float64(s_i_x), _OWNER_V2_INV_I32_F64, Float64(f_x)) : Float64(f_x)
    fy64 = USE_FIX ? fma(Float64(s_i_y), _OWNER_V2_INV_I32_F64, Float64(f_y)) : Float64(f_y)
    fz64 = USE_FIX ? fma(Float64(s_i_z), _OWNER_V2_INV_I32_F64, Float64(f_z)) : Float64(f_z)
    _add_force_fc!(fc_out, slot, SVector{3,Float64}(fx64, fy64, fz64))
    return nothing
end
@inline function _owner_v2_write_fc!(fc_out, slot::Int, s_i_x::Int32, s_i_y::Int32, s_i_z::Int32,
                                     f_x::Tf, f_y::Tf, f_z::Tf, ::Val{USE_FIX}) where {Tf,USE_FIX}
    fx64 = USE_FIX ? fma(Float64(s_i_x), _OWNER_V2_INV_I32_F64, Float64(f_x)) : Float64(f_x)
    fy64 = USE_FIX ? fma(Float64(s_i_y), _OWNER_V2_INV_I32_F64, Float64(f_y)) : Float64(f_y)
    fz64 = USE_FIX ? fma(Float64(s_i_z), _OWNER_V2_INV_I32_F64, Float64(f_z)) : Float64(f_z)
    _add_force_fc!(fc_out, slot, SVector{3,Float64}(fx64, fy64, fz64))
    return nothing
end

@inline function _bonded_owner_tiles_v2_body!(fams::NTuple{NF,Any},
                                              tile_base, tile_start, tile_ends, term_ids,
                                              rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                              status, state, err_idx::Int, err_code::Int64, s14_err_code::Int64,
                                              fix_limit::Float32, s14,
                                              vt::Val{TILE}, vf::Val{USE_FIX}, ::Val{HAS_S14},
                                              vd::Val{DISP}, vm::Val{VDWMOD}) where {NF,TILE,USE_FIX,HAS_S14,DISP,VDWMOD}
    STRIDE = TILE + 1
    vs = Val(STRIDE)
    Tf = eltype(fx); Tr = eltype(rx); N = length(rx)
    bx = Int(blockIdx().x); tx = Int(threadIdx().x); bdim = Int(blockDim().x)
    s_rx = CuStaticSharedArray(Tr, TILE)
    s_ry = CuStaticSharedArray(Tr, TILE)
    s_rz = CuStaticSharedArray(Tr, TILE)
    s_f  = CuStaticSharedArray(Tf, 3 * STRIDE)
    s_i  = CuStaticSharedArray(Int32, USE_FIX ? 3 * STRIDE : 1)
    n_segs = HAS_S14 ? (NF + 1) : NF
    s_ends = CuStaticSharedArray(Int32, _BONDED_GROUP_MAX + 2)

    tb_c = _ldg(tile_base); ts_c = _ldg(tile_start)
    te_c = _ldg(tile_ends); ti_c = _ldg(term_ids)
    rx_c = _ldg(rx); ry_c = _ldg(ry); rz_c = _ldg(rz)
    base_i = @inbounds tb_c[bx]; base_u = base_i % UInt32
    @inbounds begin
        if tx <= TILE
            atom = Int(base_i) + tx - 1
            if atom <= N
                s_rx[tx] = rx_c[atom]; s_ry[tx] = ry_c[atom]; s_rz[tx] = rz_c[atom]
            else
                s_rx[tx] = zero(Tr); s_ry[tx] = zero(Tr); s_rz[tx] = zero(Tr)
            end
            z = zero(Tf)
            s_f[tx] = z; s_f[tx + STRIDE] = z; s_f[tx + 2 * STRIDE] = z
            if USE_FIX
                s_i[tx] = Int32(0); s_i[tx + STRIDE] = Int32(0); s_i[tx + 2 * STRIDE] = Int32(0)
            end
        end
        if tx <= n_segs
            s_ends[tx] = te_c[tx, bx]
        end
    end
    sync_threads()

    t_start = Int(@inbounds ts_c[bx])
    total_end = Int(@inbounds s_ends[n_segs])
    L = map(Tr, @inbounds Definitions.box_lengths(box, Val(3)))
    half = Tr(0.5); h = (half * L[1], half * L[2], half * L[3])
    s14_active = HAS_S14 ? ((@inbounds s14.static_ok[1]) == Int32(1)) : false
    if HAS_S14 && !s14_active && bx == 1 && tx == 1 && state !== nothing && s14_err_code != Int64(0)
        @inbounds if state[err_idx] == Int64(0)
            state[1] = Int64(0)
            state[err_idx] = s14_err_code
        end
    end

    pos = t_start + tx
    @inbounds while pos <= total_end
        t = Int(ti_c[pos])
        if t > 0
            last_e = _eval_owner_v2_fams!(fams, s_ends, t_start, pos, t,
                                          s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, box, L, h, s_f, s_i, base_u,
                                          fix_limit, status, state, err_idx, err_code, vt, vs, vf)
            if HAS_S14 && pos > last_e && s14_active
                pij = _ldg(s14.ij)[t]; i = pij[1].value; j = pij[2].value
                ri = _owner_v2_coord(i, base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
                rj = _owner_v2_coord(j, base_u, s_rx, s_ry, s_rz, rx_c, ry_c, rz_c, vt)
                fxij, fyij, fzij = _eval_owner_v2_s14_force(s14, ri, rj, box, L, h, t, vd, vm)
                if fxij != zero(fxij) || fyij != zero(fyij) || fzij != zero(fzij)
                    ui = (i % UInt32) - base_u; uj = (j % UInt32) - base_u
                    ui < UInt32(TILE) && _owner_v2_smem_add3!(s_f, s_i, ui, Tf(fxij), Tf(fyij), Tf(fzij), fix_limit, vs, vf)
                    uj < UInt32(TILE) && _owner_v2_smem_add3!(s_f, s_i, uj, Tf(-fxij), Tf(-fyij), Tf(-fzij), fix_limit, vs, vf)
                end
            end
        end
        pos += bdim
    end
    sync_threads()

    @inbounds if tx <= TILE
        atom = Int(base_i) + tx - 1
        if atom <= N
            f_x = s_f[tx]; f_y = s_f[tx + STRIDE]; f_z = s_f[tx + 2 * STRIDE]
            ix = USE_FIX ? s_i[tx] : Int32(0)
            iy = USE_FIX ? s_i[tx + STRIDE] : Int32(0)
            iz = USE_FIX ? s_i[tx + 2 * STRIDE] : Int32(0)
            if ix != Int32(0) || iy != Int32(0) || iz != Int32(0) || f_x != zero(Tf) || f_y != zero(Tf) || f_z != zero(Tf)
                if fc_out !== nothing
                    _owner_v2_write_fc!(fc_out, Int(_bslot(atom % Int32, _const_arr(fc_slot_of))),
                                        ix, iy, iz, f_x, f_y, f_z, vf)
                else
                    fx[atom] += USE_FIX ? Tf(fma(Float64(ix), _OWNER_V2_INV_I32_F64, Float64(f_x))) : f_x
                    fy[atom] += USE_FIX ? Tf(fma(Float64(iy), _OWNER_V2_INV_I32_F64, Float64(f_y))) : f_y
                    fz[atom] += USE_FIX ? Tf(fma(Float64(iz), _OWNER_V2_INV_I32_F64, Float64(f_z))) : f_z
                end
            end
        end
    end
    return nothing
end

function _bonded_owner_tiles_v2_kernel!(fams::NTuple{NF,Any}, tile_base, tile_start, tile_ends, term_ids,
                                        rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                        status, state, err_idx::Int, err_code::Int64,
                                        fix_limit::Float32, vt::Val{TILE}, vf::Val{USE_FIX}) where {NF,TILE,USE_FIX}
    return _bonded_owner_tiles_v2_body!(fams, tile_base, tile_start, tile_ends, term_ids,
                                        rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                        status, state, err_idx, err_code, Int64(0), fix_limit, nothing,
                                        vt, vf, Val(false), Val(false), Val(0))
end

function _bonded_owner_tiles_v2_s14_kernel!(fams::NTuple{NF,Any}, tile_base, tile_start, tile_ends, term_ids,
                                            rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                            status, state, err_idx::Int, err_code::Int64, s14_err_code::Int64,
                                            fix_limit::Float32, s14, vt::Val{TILE}, vf::Val{USE_FIX},
                                            vd::Val{DISP}, vm::Val{VDWMOD}) where {NF,TILE,USE_FIX,DISP,VDWMOD}
    return _bonded_owner_tiles_v2_body!(fams, tile_base, tile_start, tile_ends, term_ids,
                                        rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                        status, state, err_idx, err_code, s14_err_code, fix_limit, s14,
                                        vt, vf, Val(true), vd, vm)
end

function enqueue_bonded_owner_tiles!(plan::BondedOwnerTileV2Plan, terms::BondedTerms,
                                     rx, ry, rz, box, fx, fy, fz;
                                     fc_out=nothing, fc_slot_of=nothing,
                                     state=nothing, err_idx::Int=0, err_code::Int64=Int64(0),
                                     s14_err_code::Int64=Int64(0),
                                     s14=nothing, disp::Bool=false, vdwmod::Int=0,
                                     guard_fn=nothing, launch::Bool=true)
    plan.n_tiles == 0 && return nothing
    fams_t = _owner_active_families_tuple(terms)
    threads = _owner_tile_threads(plan.tile_width); blocks = plan.n_tiles
    vt = plan.tile_width == 64 ? Val(64) : (plan.tile_width == 32 ? Val(32) : Val(16))
    vf = (plan.use_fix && eltype(fx) === Float32) ? Val(true) : Val(false)
    if s14 !== nothing && plan.has_static14
        vd = disp ? Val(true) : Val(false)
        vm = vdwmod == 1 ? Val(1) : (vdwmod == 2 ? Val(2) : Val(0))
        args = (fams_t, plan.tile_base, plan.tile_start, plan.tile_ends, plan.term_ids,
                rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                terms.status, state, err_idx, err_code, s14_err_code, plan.fix_limit, s14, vt, vf, vd, vm)
        _owner_launch!(_bonded_owner_tiles_v2_s14_kernel!, args, threads, blocks, state, guard_fn, launch)
    else
        args = (fams_t, plan.tile_base, plan.tile_start, plan.tile_ends, plan.term_ids,
                rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                terms.status, state, err_idx, err_code, plan.fix_limit, vt, vf)
        _owner_launch!(_bonded_owner_tiles_v2_kernel!, args, threads, blocks, state, guard_fn, launch)
    end
    return nothing
end

# ---------------------------- Grouped-Bonded + Fused Static14 Fallback Kernel ----------------------------

function _grouped_bonded_s14_kernel!(fams::NTuple{NF,Any}, ends::NTuple{NF,Int},
                                     rx, ry, rz, box, fx, fy, fz,
                                     status, state, err_idx::Int, err_code::Int64, s14_err_code::Int64,
                                     slot_of, fc_out, fc_slot_of,
                                     s14::OwnerStatic14Payload{Ts},
                                     vd::Val{DISP}, vm::Val{VDWMOD}) where {NF,Ts,DISP,VDWMOD}
    bx = Int(blockIdx().x); tx = Int(threadIdx().x); bdim = Int(blockDim().x)
    Tr = eltype(rx)
    L = map(Tr, @inbounds Definitions.box_lengths(box, Val(3)))
    half = Tr(0.5); h = (half * L[1], half * L[2], half * L[3])
    rx_c = _ldg(rx); ry_c = _ldg(ry); rz_c = _ldg(rz)
    slot_c = _const_arr(slot_of); fc_slot_c = _const_arr(fc_slot_of)
    ev = fc_out === nothing ? Val(false) : Val(:fc_i64)
    @inbounds Base.Cartesian.@nexprs 16 k -> begin
        if k <= NF
            c_end = ends[k]
            prev_end = k == 1 ? 0 : ends[k - 1]
            if bx > prev_end && bx <= c_end
                fam_k = fams[k]
                t = (bx - prev_end - 1) * bdim + tx
                _eval_family_direct!(fam_k[1], fam_k[2], fam_k[3], fam_k[4], fam_k[5],
                                     rx_c, ry_c, rz_c, box, L, h,
                                     fx, fy, fz, fc_out, fc_slot_c, nothing, nothing, status, state,
                                     err_idx, err_code, slot_c, t, fam_k[6], ev)
                return nothing
            end
        end
    end
    # Family NF+1: Static14 pairs
    s14_start = ends[NF]
    @inbounds if bx > s14_start
        s14_active = s14.static_ok[1] == Int32(1)
        if !s14_active
            if bx == s14_start + 1 && tx == 1 && state !== nothing && s14_err_code != Int64(0)
                if state[err_idx] == Int64(0)
                    state[1] = Int64(0); state[err_idx] = s14_err_code
                end
            end
            return nothing
        end
        t = (bx - s14_start - 1) * bdim + tx
        t <= length(s14.ij) || return nothing
        pij = _ldg(s14.ij)[t]; i = pij[1].value; j = pij[2].value
        si = _bslot(i, slot_c); sj = _bslot(j, slot_c)
        ri = SVector{3,Tr}(rx_c[si], ry_c[si], rz_c[si])
        rj = SVector{3,Tr}(rx_c[sj], ry_c[sj], rz_c[sj])
        fxij, fyij, fzij = _eval_owner_v2_s14_force(s14, ri, rj, box, L, h, t, vd, vm)
        if fxij != zero(fxij) || fyij != zero(fyij) || fzij != zero(fzij)
            Tf = eltype(fx)
            fv = SVector{3,Tf}(Tf(fxij), Tf(fyij), Tf(fzij))
            if fc_out !== nothing
                _add_force_fc!(fc_out, Int(_bslot(si, fc_slot_c)), fv)
                _add_force_fc!(fc_out, Int(_bslot(sj, fc_slot_c)), -fv)
            else
                _add_force3!(fx, fy, fz, Int(si), fv)
                _add_force3!(fx, fy, fz, Int(sj), -fv)
            end
        end
    end
    return nothing
end
