# ------------------------------------------------------------------
# Per-Tile SMEM Owner Bonded + Optional Static14 Kernel
# ------------------------------------------------------------------
# Each CTA owns a disjoint tile of TILE ∈ {16, 32, 64} destination atoms.
# Every bonded term (open `AbstractBondedKind`, arbitrary arity K >= 2) and
# optional Static14 pair touching an owned atom is listed once in that tile's
# warp-32-padded segment list (one force law per warp, zero intra-warp
# divergence). Owned-atom forces accumulate in shared memory via dual bounded
# Int32 fixed-point sums (coarse 2^12 + fine 2^24, overflow-free for fan-in
# <= 4096) with floating-point fallback — ZERO global atomics during term
# evaluation! Each owned atom writes its total force ONCE to `run.f` (0 global
# atomics) or `fc_out[slot_of[a], 1:3]` (1 atomic). System-agnostic &
# hardware-general across Ampere, Ada, Hopper, and Blackwell.

const _OWNER_FIX_SCALE      = 4096.0f0
const _OWNER_INV_FIX_SCALE  = Float32(1.0 / 4096.0)
const _OWNER_FINE_SCALE     = 16777216.0f0
const _OWNER_INV_FIX_F64    = 1.0 / 4096.0
const _OWNER_INV_FINE_F64   = 1.0 / 16777216.0
const _OWNER_MAX_FANIN      = 4096

"""
    owner_tile_fix_limit(max_fan_in::Int) -> Float32

Per-component threshold for dual bounded `Int32` SMEM fixed-point accumulation
(`0.0f0` when `max_fan_in <= 0` or `> 4096`).
"""
@inline function owner_tile_fix_limit(max_fan_in::Int)::Float32
    (0 < max_fan_in <= _OWNER_MAX_FANIN) || return 0.0f0
    return prevfloat(Float32((Int(1) << 28) ÷ max_fan_in)) * _OWNER_INV_FIX_SCALE
end

@inline _owner_f32_to_i32_rn(s::Float32) = round(Int32, s)
CUDA.CUDACore.@device_override @inline function _owner_f32_to_i32_rn(s::Float32)
    Base.llvmcall(("""define i32 @entry(float %s) #0 {
        %r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %s)
        ret i32 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }""", "entry"), Int32, Tuple{Float32}, s)
end

@inline _owner_rsqrt(x::Float32) = inv(sqrt(x))
@inline _owner_rsqrt(x::Float64) = _bonded_rsqrt(x)
CUDA.CUDACore.@device_override @inline function _owner_rsqrt(x::Float32)
    y = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
    return y * fma(-0.5f0 * x, y * y, 1.5f0)
end

@inline function _owner_smem_add3!(s_f, s_q, s_z, lane0::UInt32, fx::Tf, fy::Tf, fz::Tf,
                                   fix_limit::Float32, ::Val{TILE}, ::Val{USE_FIX}) where {Tf<:AbstractFloat,TILE,USE_FIX}
    i1 = Int(lane0) + 1; i2 = i1 + TILE; i3 = i2 + TILE
    @inbounds begin
        if USE_FIX && Tf === Float32 && abs(fx) < fix_limit && abs(fy) < fix_limit && abs(fz) < fix_limit
            qx = _owner_f32_to_i32_rn(fx * _OWNER_FIX_SCALE)
            qy = _owner_f32_to_i32_rn(fy * _OWNER_FIX_SCALE)
            qz = _owner_f32_to_i32_rn(fz * _OWNER_FIX_SCALE)
            Definitions.@red s_q[i1] += qx; Definitions.@red s_q[i2] += qy; Definitions.@red s_q[i3] += qz
            rx = _owner_f32_to_i32_rn(fma(Float32(qx), -_OWNER_INV_FIX_SCALE, fx) * _OWNER_FINE_SCALE)
            ry = _owner_f32_to_i32_rn(fma(Float32(qy), -_OWNER_INV_FIX_SCALE, fy) * _OWNER_FINE_SCALE)
            rz = _owner_f32_to_i32_rn(fma(Float32(qz), -_OWNER_INV_FIX_SCALE, fz) * _OWNER_FINE_SCALE)
            Definitions.@red s_z[i1] += rx; Definitions.@red s_z[i2] += ry; Definitions.@red s_z[i3] += rz
            return nothing
        end
        Ts = eltype(s_f)
        Definitions.@red s_f[i1] += Ts(fx); Definitions.@red s_f[i2] += Ts(fy); Definitions.@red s_f[i3] += Ts(fz)
    end
    return nothing
end

@generated function _owner_accum_owned!(s_f, s_q, s_z, base_u::UInt32, atoms::NTuple{K,Int32}, F::NTuple{K},
                                        fix_limit::Float32, vt::Val{TILE}, vf::Val{USE_FIX}) where {K,TILE,USE_FIX}
    stmts = Expr[quote
        u = (atoms[$a] % UInt32) - base_u
        if u < UInt32($TILE)
            Fa = F[$a]; Ts = eltype(s_f)
            _owner_smem_add3!(s_f, s_q, s_z, u, Ts(Fa[1]), Ts(Fa[2]), Ts(Fa[3]), fix_limit, vt, vf)
        end
    end for a in 1:K]
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return nothing))
end

# ---------------------------- Static14 payload (decoupled from ClusterPairs) ----------------------------

"""Lightweight GPU-adaptable Static14 pair payload fused into `BondedOwnerTiles`."""
struct OwnerStatic14Payload{T<:AbstractFloat,IJ,C0,CE,OK}
    ij::IJ; c0::C0; ce::CE; static_ok::OK
    disp_rsw::T; disp_inv_dw::T; disp_dc6::Bool
    ljsw_rsw::T; ljsw_inv_d::T; ljsw_A6::T; ljsw_B6::T; ljsw_A12::T; ljsw_B12::T
end

const _OwnerAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt
function _OwnerAdapt.adapt_structure(to, p::OwnerStatic14Payload{T}) where {T}
    ij = _OwnerAdapt.adapt(to, p.ij); c0 = _OwnerAdapt.adapt(to, p.c0)
    ce = _OwnerAdapt.adapt(to, p.ce); ok = _OwnerAdapt.adapt(to, p.static_ok)
    OwnerStatic14Payload{T,typeof(ij),typeof(c0),typeof(ce),typeof(ok)}(
        ij, c0, ce, ok, p.disp_rsw, p.disp_inv_dw, p.disp_dc6,
        p.ljsw_rsw, p.ljsw_inv_d, p.ljsw_A6, p.ljsw_B6, p.ljsw_A12, p.ljsw_B12)
end

@inline function _owner_s14_mic(::Type{T}, rx_i::Tr, ry_i::Tr, rz_i::Tr, rx_j::Tr, ry_j::Tr, rz_j::Tr,
                                box, L::NTuple{3,Tr}, h::NTuple{3,Tr}, is_tri::Bool) where {T,Tr}
    if is_tri
        dx, dy, dz = Definitions.triclinic_delta(
            Definitions.triclinic_box_from_geom(box, Tr), rx_i - rx_j, ry_i - ry_j, rz_i - rz_j)
        return T(dx), T(dy), T(dz)
    end
    return T(Definitions.periodic_delta(rx_i, rx_j, h[1], L[1])),
           T(Definitions.periodic_delta(ry_i, ry_j, h[2], L[2])),
           T(Definitions.periodic_delta(rz_i, rz_j, h[3], L[3]))
end

@inline function _owner_quintic_sw(u::T, inv_d::T) where {T}
    t2 = u * u; om = one(T) - u
    return one(T) + (t2 * u) * muladd(u, muladd(T(-6), u, T(15)), T(-10)), T(-30) * t2 * om * om * inv_d
end

@inline function _eval_owner_s14!(p::OwnerStatic14Payload{T}, rx, ry, rz, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                  is_tri::Bool, s_f, s_q, s_z, base_u::UInt32, fix_limit::Float32, t::Int,
                                  vt::Val{TILE}, vf::Val{USE_FIX}, ::Val{DISP}, ::Val{VDWMOD}) where {T,Tr,TILE,USE_FIX,DISP,VDWMOD}
    @inbounds begin
        pij = _ldg(p.ij)[t]; i = pij[1].value; j = pij[2].value
        v4 = _ldg(p.c0)[t]; qq = v4[1].value; c6_6 = v4[2].value; c12_12 = v4[3].value; lrc2 = v4[4].value
        dx, dy, dz = _owner_s14_mic(T, rx[i], ry[i], rz[i], rx[j], ry[j], rz[j], box, L, h, is_tri)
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
        if f != zero(T)
            Ts = eltype(s_f); fxij = Ts(f * dx); fyij = Ts(f * dy); fzij = Ts(f * dz)
            ui = (i % UInt32) - base_u; uj = (j % UInt32) - base_u
            ui < UInt32(TILE) && _owner_smem_add3!(s_f, s_q, s_z, ui, fxij, fyij, fzij, fix_limit, vt, vf)
            uj < UInt32(TILE) && _owner_smem_add3!(s_f, s_q, s_z, uj, -fxij, -fyij, -fzij, fix_limit, vt, vf)
        end
    end
    return nothing
end

# ---------------------------- Host topology-driven tile partitioner ----------------------------

"""
    BondedOwnerTilePlan{VI,MI}

Topology-driven owner-tile partition (`tile_width ∈ {16, 32, 64}`) on host
(`BondedOwnerTileHostPlan`) or GPU (`BondedOwnerTilePlan{CuVector{Int32},CuMatrix{Int32}}`).
"""
struct BondedOwnerTilePlan{VI<:AbstractVector{Int32},MI<:AbstractMatrix{Int32}}
    tile_width::Int; n_atoms::Int; n_tiles::Int; n_families::Int
    has_static14::Bool; n_segments::Int; n_unique_terms::Int; n_listed_terms::Int
    max_fan_in::Int; fix_limit::Float32; use_fix::Bool
    tile_base::VI; tile_start::VI; tile_ends::MI; term_ids::VI
end

const BondedOwnerTileHostPlan = BondedOwnerTilePlan{Vector{Int32},Matrix{Int32}}

function _owner_try_width(family_atoms::Vector{Vector{Vector{Int32}}}, s14_pairs,
                          N::Int, width::Int, max_fan_in::Int, fix_limit::Float32,
                          use_fix::Bool, n_unique::Int, max_duplication::Float64, min_tiles::Int)
    nf = length(family_atoms)
    has_s14 = s14_pairs !== nothing && !isempty(s14_pairs)
    n_segs = nf + (has_s14 ? 1 : 0)
    n_all = cld(N, width)
    n_all < min_tiles && return nothing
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
    (populated == 0 || populated < min_tiles) && return nothing

    tile_base = Vector{Int32}(undef, populated)
    tile_start = Vector{Int32}(undef, populated)
    tile_ends = Matrix{Int32}(undef, n_segs, populated)
    term_ids = Int32[]; sizehint!(term_ids, work + populated * n_segs * 16)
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
                pad = cld(n_s, 32) * 32 - n_s
                for _ in 1:pad; push!(term_ids, Int32(0)); end
            end
            tile_ends[s, b] = Int32(length(term_ids))
        end
    end
    length(term_ids) > typemax(Int32) - 256 && return nothing
    return BondedOwnerTileHostPlan(width, N, populated, nf, has_s14, n_segs,
                                   n_unique, work, max_fan_in, fix_limit, use_fix,
                                   tile_base, tile_start, tile_ends, term_ids)
end

"""
    plan_bonded_owner_tiles_host(family_atoms, N; static14_ij=nothing, n_sms=80,
                                 max_duplication=2.0, force_tile=0,
                                 allow_undersaturated=true, use_fixed=true)
        -> Union{Nothing,BondedOwnerTileHostPlan}

Auto-select tile width `64`, `32`, or `16` so populated tiles saturate `n_sms`
while keeping term duplication `<= max_duplication`.
"""
function plan_bonded_owner_tiles_host(family_atoms::Vector{Vector{Vector{Int32}}}, N::Int;
                                      static14_ij=nothing, n_sms::Int=80,
                                      max_duplication::Float64=2.0, force_tile::Int=0,
                                      allow_undersaturated::Bool=true, use_fixed::Bool=true)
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
    n_unique == 0 && return nothing
    max_fan_in = maximum(fan_in)
    flim = use_fixed ? owner_tile_fix_limit(max_fan_in) : 0.0f0
    fix_on = use_fixed && flim > 0.0f0
    if force_tile != 0
        force_tile in (16, 32, 64) ||
            throw(ArgumentError("force_tile must be 0, 16, 32, or 64; got $(force_tile)."))
        return _owner_try_width(family_atoms, static14_ij, N, force_tile,
                                max_fan_in, flim, fix_on, n_unique, max_duplication, 1)
    end
    for w in (64, 32, 16)
        p = _owner_try_width(family_atoms, static14_ij, N, w,
                             max_fan_in, flim, fix_on, n_unique, max_duplication, max(n_sms, 1))
        p !== nothing && return p
    end
    if allow_undersaturated
        for w in (16, 32, 64)
            p = _owner_try_width(family_atoms, static14_ij, N, w,
                                 max_fan_in, flim, fix_on, n_unique, max_duplication, 1)
            p !== nothing && return p
        end
    end
    return nothing
end

_owner_device_sms()::Int =
    CUDA.functional() ? Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)) : 80

"""
    build_bonded_owner_tile_plan(terms::BondedTerms, N; static14_ij=nothing, ...) -> Union{Nothing,BondedOwnerTilePlan}

Upload a GPU-resident owner-tile plan for 3D `terms` and optional `static14_ij`.
"""
function build_bonded_owner_tile_plan(terms::BondedTerms, N::Int;
                                      static14_ij=nothing, n_sms::Int=0,
                                      max_duplication::Float64=2.0, force_tile::Int=0,
                                      allow_undersaturated::Bool=true,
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
    hp = plan_bonded_owner_tiles_host(active_cols, N;
        static14_ij=s14_h, n_sms=sms, max_duplication=max_duplication,
        force_tile=force_tile, allow_undersaturated=allow_undersaturated,
        use_fixed=(force_eltype === Float32))
    hp === nothing && return nothing
    return BondedOwnerTilePlan(
        hp.tile_width, hp.n_atoms, hp.n_tiles, hp.n_families,
        hp.has_static14, hp.n_segments, hp.n_unique_terms, hp.n_listed_terms,
        hp.max_fan_in, hp.fix_limit, hp.use_fix,
        CuArray(hp.tile_base), CuArray(hp.tile_start), CuArray(hp.tile_ends), CuArray(hp.term_ids))
end

# ---------------------------- Owner-tile bonded evaluators ----------------------------

@inline function _eval_owner_arity!(::Val{2}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                    rx, ry, rz, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                    s_f, s_q, s_z, base_u::UInt32, fix_limit::Float32,
                                    status, state, err_idx::Int, err_code::Int64,
                                    t::Int, fam_idx::Int, vt::Val{TILE}, vf::Val{USE_FIX}) where {Tr,TILE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(2))
        r = _load_coords(rx, ry, rz, slots, Val(3))
        d12 = _bonded_cast_vec(Tc, _mic_delta_box(r[2], r[1], box, L, h))
        F, _, ok = eval_bonded_term(kind, coeffs, p, (zero(d12), d12), Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_accum_owned!(s_f, s_q, s_z, base_u, slots, F, fix_limit, vt, vf)
    end
    return nothing
end

@inline function _eval_owner_arity!(::Val{3}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                    rx, ry, rz, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                    s_f, s_q, s_z, base_u::UInt32, fix_limit::Float32,
                                    status, state, err_idx::Int, err_code::Int64,
                                    t::Int, fam_idx::Int, vt::Val{TILE}, vf::Val{USE_FIX}) where {Tr,TILE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(3))
        r = _load_coords(rx, ry, rz, slots, Val(3))
        a = _bonded_cast_vec(Tc, _mic_delta_box(r[1], r[2], box, L, h))
        b = _bonded_cast_vec(Tc, _mic_delta_box(r[3], r[2], box, L, h))
        F, _, ok = eval_bonded_term(kind, coeffs, p, (a, zero(a), b), Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_accum_owned!(s_f, s_q, s_z, base_u, slots, F, fix_limit, vt, vf)
    end
    return nothing
end

@inline function _eval_owner_arity!(::Val{4}, kind, coeffs, packed_atoms::AbstractVector, ptype,
                                    rx, ry, rz, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                    s_f, s_q, s_z, base_u::UInt32, fix_limit::Float32,
                                    status, state, err_idx::Int, err_code::Int64,
                                    t::Int, fam_idx::Int, vt::Val{TILE}, vf::Val{USE_FIX}) where {Tr,TILE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, nothing, Val(4))
        r = _load_coords(rx, ry, rz, slots, Val(3))
        b1 = _bonded_cast_vec(Tc, _mic_delta_box(r[2], r[1], box, L, h))
        b2 = _bonded_cast_vec(Tc, _mic_delta_box(r[3], r[2], box, L, h))
        b3 = _bonded_cast_vec(Tc, _mic_delta_box(r[4], r[3], box, L, h))
        F, _, ok = kind isa _BuiltinTorsionKind ? _local_forces_vecs(kind, coeffs, p, b1, b2, b3) :
            begin; p3 = b1 + b2; eval_bonded_term(kind, coeffs, p, (zero(b1), b1, p3, p3 + b3), Val(false)); end
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_accum_owned!(s_f, s_q, s_z, base_u, slots, F, fix_limit, vt, vf)
    end
    return nothing
end

@inline function _eval_owner_arity!(::Val{K}, kind, coeffs, atoms::NTuple{K,<:Any}, ptype,
                                    rx, ry, rz, box, L::NTuple{3,Tr}, h::NTuple{3,Tr},
                                    s_f, s_q, s_z, base_u::UInt32, fix_limit::Float32,
                                    status, state, err_idx::Int, err_code::Int64,
                                    t::Int, fam_idx::Int, vt::Val{TILE}, vf::Val{USE_FIX}) where {K,Tr,TILE,USE_FIX}
    Tc = _bonded_coeff_eltype(coeffs, eltype(s_f))
    @inbounds begin
        slots = _load_slots(atoms, t, nothing); p = _ldg(ptype)[t]
        r = _load_coords(rx, ry, rz, slots, Val(3))
        pos_t = _chain_positions_box(r, box, L, h)
        pos = Tc === Tr ? pos_t : map(SVector{3,Tc}, pos_t)
        F, _, ok = eval_bonded_term(kind, coeffs, p, pos, Val(false))
        ok || (_record_bonded_error!(status, state, err_idx, err_code, fam_idx, t); return nothing)
        _owner_accum_owned!(s_f, s_q, s_z, base_u, slots, F, fix_limit, vt, vf)
    end
    return nothing
end

@generated function _eval_owner_fams!(fams::NTuple{NF,Any}, te_c, bx::Int, t_start::Int, pos::Int, t::Int,
                                      rx_c, ry_c, rz_c, box, L, h, s_f, s_q, s_z, base_u::UInt32,
                                      fix_limit::Float32, status, state, err_idx::Int, err_code::Int64,
                                      vt::Val{TILE}, vf::Val{USE_FIX}) where {NF,TILE,USE_FIX}
    stmts = Expr[:(prev_e = t_start)]
    for k in 1:NF
        push!(stmts, quote
            cur_e = Int(@inbounds te_c[$k, bx])
            if pos > prev_e && pos <= cur_e
                fk = fams[$k]
                _eval_owner_arity!(bonded_arity(fk[1]), fk[1], fk[2], fk[3], fk[4],
                                   rx_c, ry_c, rz_c, box, L, h, s_f, s_q, s_z, base_u,
                                   fix_limit, status, state, err_idx, err_code, t, fk[5], vt, vf)
                return cur_e
            end
            prev_e = cur_e
        end)
    end
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return prev_e))
end

# ---------------------------- Unified Per-Tile SMEM Owner GPU Kernels ----------------------------

@inline function _bonded_owner_tiles_body!(fams::NTuple{NF,Any},
                                           tile_base, tile_start, tile_ends, term_ids,
                                           rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                           status, state, err_idx::Int, err_code::Int64,
                                           fix_limit::Float32, s14,
                                           vt::Val{TILE}, vf::Val{USE_FIX}, ::Val{HAS_S14},
                                           vd::Val{DISP}, vm::Val{VDWMOD}) where {NF,TILE,USE_FIX,HAS_S14,DISP,VDWMOD}
    Tf = eltype(fx); Tr = eltype(rx)
    bx = Int(blockIdx().x); tx = Int(threadIdx().x); bdim = Int(blockDim().x)
    s_f = CuStaticSharedArray(Tf, 3 * TILE)
    s_q = CuStaticSharedArray(Int32, USE_FIX ? 3 * TILE : 1)
    s_z = CuStaticSharedArray(Int32, USE_FIX ? 3 * TILE : 1)
    @inbounds if tx <= TILE
        z = zero(Tf); s_f[tx] = z; s_f[tx + TILE] = z; s_f[tx + 2 * TILE] = z
        if USE_FIX
            s_q[tx] = Int32(0); s_q[tx + TILE] = Int32(0); s_q[tx + 2 * TILE] = Int32(0)
            s_z[tx] = Int32(0); s_z[tx + TILE] = Int32(0); s_z[tx + 2 * TILE] = Int32(0)
        end
    end
    sync_threads()

    tb_c = _ldg(tile_base); ts_c = _ldg(tile_start)
    te_c = _ldg(tile_ends); ti_c = _ldg(term_ids)
    rx_c = _ldg(rx); ry_c = _ldg(ry); rz_c = _ldg(rz)
    base_i = @inbounds tb_c[bx]; base_u = base_i % UInt32
    t_start = Int(@inbounds ts_c[bx])
    total_end = Int(@inbounds te_c[HAS_S14 ? (NF + 1) : NF, bx])
    L = map(Tr, @inbounds Definitions.box_lengths(box, Val(3)))
    half = Tr(0.5); h = (half * L[1], half * L[2], half * L[3])
    is_tri = (box isa AbstractVector) && (length(box) >= 12)
    s14_active = HAS_S14 ? ((@inbounds s14.static_ok[1]) == Int32(1)) : false

    pos = t_start + tx
    @inbounds while pos <= total_end
        t = Int(ti_c[pos])
        if t > 0
            last_e = _eval_owner_fams!(fams, te_c, bx, t_start, pos, t,
                                       rx_c, ry_c, rz_c, box, L, h, s_f, s_q, s_z, base_u,
                                       fix_limit, status, state, err_idx, err_code, vt, vf)
            if HAS_S14 && pos > last_e && s14_active
                _eval_owner_s14!(s14, rx_c, ry_c, rz_c, box, L, h, is_tri,
                                 s_f, s_q, s_z, base_u, fix_limit, t, vt, vf, vd, vm)
            end
        end
        pos += bdim
    end
    sync_threads()

    @inbounds if tx <= TILE
        atom = Int(base_i) + tx - 1
        if atom <= length(rx)
            fx_t = s_f[tx]; fy_t = s_f[tx + TILE]; fz_t = s_f[tx + 2 * TILE]
            if USE_FIX && Tf === Float32
                fx_t = Float32(fma(Float64(s_q[tx]), _OWNER_INV_FIX_F64, fma(Float64(s_z[tx]), _OWNER_INV_FINE_F64, Float64(fx_t))))
                fy_t = Float32(fma(Float64(s_q[tx + TILE]), _OWNER_INV_FIX_F64, fma(Float64(s_z[tx + TILE]), _OWNER_INV_FINE_F64, Float64(fy_t))))
                fz_t = Float32(fma(Float64(s_q[tx + 2 * TILE]), _OWNER_INV_FIX_F64, fma(Float64(s_z[tx + 2 * TILE]), _OWNER_INV_FINE_F64, Float64(fz_t))))
            end
            if fx_t != zero(Tf) || fy_t != zero(Tf) || fz_t != zero(Tf)
                if fc_out !== nothing
                    _add_force_fc!(fc_out, Int(_bslot(atom % Int32, _const_arr(fc_slot_of))), SVector{3,Tf}(fx_t, fy_t, fz_t))
                else
                    fx[atom] += fx_t; fy[atom] += fy_t; fz[atom] += fz_t
                end
            end
        end
    end
    return nothing
end

function _bonded_owner_tiles_kernel!(fams::NTuple{NF,Any}, tile_base, tile_start, tile_ends, term_ids,
                                     rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                     status, state, err_idx::Int, err_code::Int64,
                                     fix_limit::Float32, vt::Val{TILE}, vf::Val{USE_FIX}) where {NF,TILE,USE_FIX}
    return _bonded_owner_tiles_body!(fams, tile_base, tile_start, tile_ends, term_ids,
                                     rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                     status, state, err_idx, err_code, fix_limit, nothing,
                                     vt, vf, Val(false), Val(false), Val(0))
end

function _bonded_owner_tiles_s14_kernel!(fams::NTuple{NF,Any}, tile_base, tile_start, tile_ends, term_ids,
                                         rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                         status, state, err_idx::Int, err_code::Int64,
                                         fix_limit::Float32, s14, vt::Val{TILE}, vf::Val{USE_FIX},
                                         vd::Val{DISP}, vm::Val{VDWMOD}) where {NF,TILE,USE_FIX,DISP,VDWMOD}
    return _bonded_owner_tiles_body!(fams, tile_base, tile_start, tile_ends, term_ids,
                                     rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                                     status, state, err_idx, err_code, fix_limit, s14,
                                     vt, vf, Val(true), vd, vm)
end

function _owner_active_families_tuple(terms::BondedTerms)
    out = Any[]
    for (idx, fam) in enumerate(terms.families)
        length(fam.table) == 0 && continue
        c_arg, p_arg = bonded_fast_coeffs(fam.kind, fam)
        atoms_arg = _arity_int(bonded_arity(fam.kind)) <= 4 ? fam.packed_atoms : fam.table.atoms
        push!(out, (fam.kind, c_arg, atoms_arg, p_arg, idx))
    end
    return Tuple(out)
end

@inline _owner_tile_threads(tile_width::Int)::Int = tile_width == 16 ? 64 : 128

function _owner_launch!(kern, args, threads::Int, blocks::Int, state, guard_fn, launch::Bool)
    if guard_fn !== nothing
        k = CUDA.@cuda launch=false guard_fn(state, kern, args...)
        launch && k(state, kern, args...; threads, blocks)
    else
        k = CUDA.@cuda launch=false kern(args...)
        launch && k(args...; threads, blocks)
    end
    return nothing
end

"""
    enqueue_bonded_owner_tiles!(plan, terms, rx, ry, rz, box, fx, fy, fz;
                                fc_out=nothing, fc_slot_of=nothing,
                                state=nothing, err_idx=0, err_code=Int64(0),
                                s14=nothing, disp=false, vdwmod=0,
                                guard_fn=nothing, launch=true)

Launch (or compile-only with `launch=false`) the Per-Tile SMEM Owner Bonded
kernel (with optional fused Static14 payload `s14`).
"""
function enqueue_bonded_owner_tiles!(plan::BondedOwnerTilePlan, terms::BondedTerms,
                                     rx, ry, rz, box, fx, fy, fz;
                                     fc_out=nothing, fc_slot_of=nothing,
                                     state=nothing, err_idx::Int=0, err_code::Int64=Int64(0),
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
                terms.status, state, err_idx, err_code, plan.fix_limit, s14, vt, vf, vd, vm)
        _owner_launch!(_bonded_owner_tiles_s14_kernel!, args, threads, blocks, state, guard_fn, launch)
    else
        args = (fams_t, plan.tile_base, plan.tile_start, plan.tile_ends, plan.term_ids,
                rx, ry, rz, box, fx, fy, fz, fc_out, fc_slot_of,
                terms.status, state, err_idx, err_code, plan.fix_limit, vt, vf)
        _owner_launch!(_bonded_owner_tiles_kernel!, args, threads, blocks, state, guard_fn, launch)
    end
    return nothing
end

include("BondedOwnerTilesV2.jl")
