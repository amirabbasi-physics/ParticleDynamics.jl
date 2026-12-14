# ------------------------------------------------------------------
# Generic typed bonded terms: structs, table/coeff packing, local
# geometry/force dispatch, evaluation entrypoints, and status checks.
# ------------------------------------------------------------------

"""
    BondedFamily

One concrete potential kind with its interaction table, coefficient arrays
(a tuple of device vectors indexed by parameter id) and preallocated scratch.
"""
struct BondedFamily{P<:AbstractBondedKind,K,C,T,FC,FP}
    kind::P
    table::InteractionTable{K}
    coeffs::C
    fast_coeffs::FC
    packed_atoms::CuVector{NTuple{4,VecElement{Int32}}}
    fast_ptype::FP
    lfx::CuVector{T}
    lfy::CuVector{T}
    lfz::CuVector{T}
    lE::CuVector{T}
    lW::CuMatrix{T}
    name::Symbol
    source_index::Vector{Int}   # topology index of each interaction (messages)
end

function _build_fast_coeffs(::FourierTorsionKind, coeffs::Tuple, ::Type{T}) where {T<:AbstractFloat}
    offset_d, count_d, kf_d, nf_d, δf_d = coeffs
    offset_h = Array(offset_d)
    count_h = Array(count_d)
    kf_h = Array(kf_d)
    nf_h = Array(nf_d)
    δf_h = Array(δf_d)
    for n in nf_h
        nf64 = Float64(n)
        if !isfinite(nf64) || nf64 < 0.0 || nf64 > 12.0 || nf64 != floor(nf64)
            return coeffs
        end
    end
    np = length(offset_h)
    oc_h = Vector{NTuple{2,VecElement{Int32}}}(undef, np)
    terms_h = NTuple{4,VecElement{T}}[]
    sizehint!(terms_h, length(kf_h))
    @inbounds for p in 1:np
        first_src = Int(offset_h[p]) + 1
        cnt_src = Int(count_h[p])
        # Collect, sort ascending by integer n, and merge duplicate n terms in Float64
        buf = Vector{Tuple{Int32,Float64,Float64,Float64}}()
        for m in first_src:(first_src + cnt_src - 1)
            km = Float64(kf_h[m])
            nm = Int32(round(Float64(nf_h[m])))
            δm = Float64(δf_h[m])
            sδ, cδ = sincos(δm)
            push!(buf, (nm, km * cδ, km * sδ, km))
        end
        sort!(buf, by = x -> x[1])
        first_dst = Int32(length(terms_h) + 1)
        written = Int32(0)
        idx = 1
        nb = length(buf)
        while idx <= nb
            nm = buf[idx][1]
            kc = buf[idx][2]; ks = buf[idx][3]; km = buf[idx][4]
            idx += 1
            while idx <= nb && buf[idx][1] == nm
                kc += buf[idx][2]; ks += buf[idx][3]; km += buf[idx][4]
                idx += 1
            end
            if km != 0.0 || kc != 0.0 || ks != 0.0
                push!(terms_h, (VecElement(T(kc)), VecElement(T(ks)), VecElement(T(km)), VecElement(T(nm))))
                written += Int32(1)
            end
        end
        oc_h[p] = (VecElement(first_dst), VecElement(written))
    end
    return (CuArray(oc_h), CuArray(terms_h))
end

function _build_fast_coeffs(::Union{HarmonicBondKind,HarmonicAngleKind,CosineSquaredAngleKind},
                            coeffs::NTuple{2,Any}, ::Type{T}) where {T<:AbstractFloat}
    c1_h = Array(coeffs[1]); c2_h = Array(coeffs[2])
    packed = Vector{NTuple{2,VecElement{T}}}(undef, length(c1_h))
    @inbounds for i in eachindex(c1_h)
        packed[i] = (VecElement(T(c1_h[i])), VecElement(T(c2_h[i])))
    end
    return CuArray(packed)
end

function _build_fast_coeffs(::HarmonicImproperKind, coeffs::NTuple{2,Any}, ::Type{T}) where {T<:AbstractFloat}
    k_h = Array(coeffs[1]); chi_h = Array(coeffs[2])
    packed = Vector{NTuple{4,VecElement{T}}}(undef, length(k_h))
    @inbounds for i in eachindex(k_h)
        s0, c0 = sincos(Float64(chi_h[i]))
        packed[i] = (VecElement(T(k_h[i])), VecElement(T(c0)), VecElement(T(s0)), VecElement(zero(T)))
    end
    return CuArray(packed)
end

_build_fast_coeffs(::AbstractBondedKind, coeffs, ::Type{T}) where {T<:AbstractFloat} = coeffs

function _build_packed_topology(kind::AbstractBondedKind, table::InteractionTable{K}, fast_coeffs) where {K}
    n = length(table)
    pa_h = Vector{NTuple{4,VecElement{Int32}}}(undef, n)
    pt_h = Array(table.ptype)
    if K == 2
        a1 = Array(table.atoms[1]); a2 = Array(table.atoms[2])
        @inbounds for t in 1:n
            pa_h[t] = (VecElement(a1[t]), VecElement(a2[t]), VecElement(pt_h[t]), VecElement(Int32(0)))
        end
        return CuArray(pa_h), nothing
    elseif K == 3
        a1 = Array(table.atoms[1]); a2 = Array(table.atoms[2]); a3 = Array(table.atoms[3])
        @inbounds for t in 1:n
            pa_h[t] = (VecElement(a1[t]), VecElement(a2[t]), VecElement(a3[t]), VecElement(pt_h[t]))
        end
        return CuArray(pa_h), nothing
    elseif K == 4
        a1 = Array(table.atoms[1]); a2 = Array(table.atoms[2])
        a3 = Array(table.atoms[3]); a4 = Array(table.atoms[4])
        @inbounds for t in 1:n
            pa_h[t] = (VecElement(a1[t]), VecElement(a2[t]), VecElement(a3[t]), VecElement(a4[t]))
        end
        if kind isa FourierTorsionKind && fast_coeffs isa NTuple{2,Any}
            oc_h = Array(fast_coeffs[1])
            ok_pack = true
            for oc in oc_h
                f = Int(oc[1].value); c = Int(oc[2].value)
                if f < 0 || f > 0x00ffffff || c < 0 || c > 0xff
                    ok_pack = false; break
                end
            end
            if ok_pack
                fc_h = Vector{UInt32}(undef, n)
                @inbounds for t in 1:n
                    oc = oc_h[pt_h[t]]
                    fc_h[t] = (UInt32(oc[1].value) << UInt32(8)) | UInt32(oc[2].value)
                end
                return CuArray(pa_h), CuArray(fc_h)
            end
        end
        return CuArray(pa_h), table.ptype
    else
        # Higher-arity terms (e.g. future 5-body CMAP) read directly from `table.atoms`.
        return CuVector{NTuple{4,VecElement{Int32}}}(undef, 0), table.ptype
    end
end

function BondedFamily(kind::AbstractBondedKind, table::InteractionTable{K}, coeffs::Tuple,
                      ::Type{T}, D::Integer; name::Symbol, source_index=collect(1:length(table))) where {K,T<:AbstractFloat}
    K == _arity_int(bonded_arity(kind)) || throw(ArgumentError("$(name): table arity $(K) does not match $(typeof(kind))"))
    D in (2, 3) || throw(ArgumentError("bonded families support 2D or 3D"))
    K >= 4 && D != 3 && throw(ArgumentError("$(name): torsions and impropers require 3D"))
    n = length(table)
    lfz = D == 3 ? CUDA.zeros(T, n * K) : CUDA.zeros(T, 0)
    fc = _build_fast_coeffs(kind, coeffs, T)
    pa, fp = _build_packed_topology(kind, table, fc)
    return BondedFamily{typeof(kind),K,typeof(coeffs),T,typeof(fc),typeof(fp)}(kind, table, coeffs, fc, pa, fp,
        CUDA.zeros(T, n * K), CUDA.zeros(T, n * K), lfz,
        CUDA.zeros(T, n), CUDA.zeros(T, n, D == 3 ? 6 : 3), name, collect(Int, source_index))
end

"""
    BondedTerms

All typed bonded families of a simulation plus a reusable device status
vector (first invalid interaction per family).
"""
struct BondedTerms{F<:Tuple}
    families::F
    status::CuVector{Int32}
    status_host::Vector{Int32}
    dim::Int
end

function BondedTerms(families::Tuple, D::Integer)
    nf = length(families)
    return BondedTerms{typeof(families)}(families, CUDA.fill(typemax(Int32), max(nf, 1)),
                                         fill(typemax(Int32), max(nf, 1)), Int(D))
end

Base.isempty(terms::BondedTerms) = isempty(terms.families)

# ---------------------------- device helpers ----------------------------

@inline _load(rx, ry, rz, i, ::Val{2}) = @inbounds SVector(rx[i], ry[i])
@inline _load(rx, ry, rz, i, ::Val{3}) = @inbounds SVector(rx[i], ry[i], rz[i])

@inline _mic_vec(d::SVector{2,T}, L::NTuple{2,T}, h::NTuple{2,T}) where {T} =
    SVector(mic_fast(d[1], h[1], L[1]), mic_fast(d[2], h[2], L[2]))
@inline _mic_vec(d::SVector{3,T}, L::NTuple{3,T}, h::NTuple{3,T}) where {T} =
    SVector(mic_fast(d[1], h[1], L[1]), mic_fast(d[2], h[2], L[2]), mic_fast(d[3], h[3], L[3]))

@inline _mic_delta(a::SVector{2,T}, b::SVector{2,T}, L::NTuple{2,T}, h::NTuple{2,T}) where {T} =
    SVector(Definitions.periodic_delta(a[1], b[1], h[1], L[1]),
            Definitions.periodic_delta(a[2], b[2], h[2], L[2]))
@inline _mic_delta(a::SVector{3,T}, b::SVector{3,T}, L::NTuple{3,T}, h::NTuple{3,T}) where {T} =
    SVector(Definitions.periodic_delta(a[1], b[1], h[1], L[1]),
            Definitions.periodic_delta(a[2], b[2], h[2], L[2]),
            Definitions.periodic_delta(a[3], b[3], h[3], L[3]))

@inline _mic_delta_box(a::SVector{2,T}, b::SVector{2,T}, box, L::NTuple{2,T}, h::NTuple{2,T}) where {T} =
    _mic_delta(a, b, L, h)
@inline function _mic_delta_box(a::SVector{3,T}, b::SVector{3,T}, box, L::NTuple{3,T}, h::NTuple{3,T}) where {T}
    if box isa AbstractVector && length(box) >= 12
        dx, dy, dz = Definitions.triclinic_delta(
            Definitions.triclinic_box_from_geom(box, T), a[1] - b[1], a[2] - b[2], a[3] - b[3])
        return SVector{3,T}(dx, dy, dz)
    end
    return _mic_delta(a, b, L, h)
end

# F32-MIC specialization for `:mixed` (`Tr = Float64`, `Tc = Float32`): avoids FP64 `_two_diff`
# bloat and cuts live register pressure (`96 -> ~55` regs in `grouped_bonded`), while staying
# 0-ULP accurate across PBC via 1 exact Float64 subtraction when straddling a box boundary.
@inline function _mic_f32_from_f64(a::Float64, b::Float64, hf::Float32, L::Float64)
    d64 = a - b
    d = Float32(d64)
    abs(d) > hf && return Float32(d64 - copysign(L, d64))
    return d
end
@inline _mic_delta_box_tc(::Type{Tc}, a::SVector{D,Tc}, b::SVector{D,Tc}, box, L::NTuple{D,Tc}, h::NTuple{D,Tc}) where {D,Tc} =
    _mic_delta_box(a, b, box, L, h)
@inline function _mic_delta_box_tc(::Type{Float32}, a::SVector{2,Float64}, b::SVector{2,Float64},
                                   box, L::NTuple{2,Float64}, h::NTuple{2,Float64})
    return SVector{2,Float32}(_mic_f32_from_f64(a[1], b[1], Float32(h[1]), L[1]),
                              _mic_f32_from_f64(a[2], b[2], Float32(h[2]), L[2]))
end
@inline function _mic_delta_box_tc(::Type{Float32}, a::SVector{3,Float64}, b::SVector{3,Float64},
                                   box, L::NTuple{3,Float64}, h::NTuple{3,Float64})
    if box isa AbstractVector && length(box) >= 12
        dx, dy, dz = Definitions.triclinic_delta(
            Definitions.triclinic_box_from_geom(box, Float32),
            Float32(a[1] - b[1]), Float32(a[2] - b[2]), Float32(a[3] - b[3]))
        return SVector{3,Float32}(dx, dy, dz)
    end
    return SVector{3,Float32}(_mic_f32_from_f64(a[1], b[1], Float32(h[1]), L[1]),
                              _mic_f32_from_f64(a[2], b[2], Float32(h[2]), L[2]),
                              _mic_f32_from_f64(a[3], b[3], Float32(h[3]), L[3]))
end
@inline _mic_delta_box_tc(::Type{Tc}, a::SVector{D,T}, b::SVector{D,T}, box, L::NTuple{D,T}, h::NTuple{D,T}) where {D,T,Tc} =
    SVector{D,Tc}(_mic_delta_box(a, b, box, L, h))

# Universal `Fixed32ForceMatrix` (`AbstractMatrix{Int32}`) fixed-point conversion & Stage-1 overflow latch.
const _BONDED_FX32_DEFAULT_SCALE = Float32(1 << 16)
const _BONDED_FX32_SINGLE_LIMIT = Float32(1 << 26)
const _BONDED_CL_ERR_FIXED32_OVERFLOW = Int32(8)

@inline _bonded_f32_to_i32_rni(s::Float32) = round(Int32, s)
CUDA.CUDACore.@device_override @inline function _bonded_f32_to_i32_rni(s::Float32)
    return Base.llvmcall(("""
    define i32 @entry(float %s) #0 {
        %r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %s)
        ret i32 %r
    }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Int32, Tuple{Float32}, s)
end

@inline function _bonded_to_fixed32(fc_out::AbstractMatrix{Int32}, v::T) where {T<:AbstractFloat}
    f = Float32(v)
    scale = hasfield(typeof(fc_out), :scale) ? fc_out.scale : _BONDED_FX32_DEFAULT_SCALE
    s = f * scale
    if abs(s) < _BONDED_FX32_SINGLE_LIMIT
        return _bonded_f32_to_i32_rni(s)
    end
    if hasfield(typeof(fc_out), :counts)
        if !isfinite(f)
            @inbounds fc_out.counts[Int32(5)] = Int32(5)
        else
            CUDA.atomic_cas!(pointer(fc_out.counts, Int32(5)), Int32(0), _BONDED_CL_ERR_FIXED32_OVERFLOW)
        end
    end
    return Int32(0)
end

@inline function _add_force_fc!(fc_out::AbstractMatrix{Int32}, s::Int, f::SVector{2,T}) where {T}
    @inbounds begin
        Definitions.@red fc_out[s, 1] += _bonded_to_fixed32(fc_out, f[1])
        Definitions.@red fc_out[s, 2] += _bonded_to_fixed32(fc_out, f[2])
    end
    return nothing
end
@inline function _add_force_fc!(fc_out::AbstractMatrix{Int32}, s::Int, f::SVector{3,T}) where {T}
    @inbounds begin
        Definitions.@red fc_out[s, 1] += _bonded_to_fixed32(fc_out, f[1])
        Definitions.@red fc_out[s, 2] += _bonded_to_fixed32(fc_out, f[2])
        Definitions.@red fc_out[s, 3] += _bonded_to_fixed32(fc_out, f[3])
    end
    return nothing
end

@inline _vec_float_eltype(::Type{<:AbstractVector{<:NTuple{N,VecElement{Tc}}}}) where {N,Tc<:AbstractFloat} = Tc
@inline _vec_float_eltype(::Type{<:AbstractVector{Tc}}) where {Tc<:AbstractFloat} = Tc
@inline _vec_float_eltype(::Type{T}) where {T} = nothing

@generated function _bonded_coeff_eltype(::Type{C}, ::Type{Fallback}) where {C,Fallback}
    if C <: AbstractVector
        Tc = _vec_float_eltype(C)
        Tc !== nothing && return Expr(:block, Expr(:meta, :inline), :($Tc))
    elseif C <: Tuple
        for P in C.parameters
            Tc = _vec_float_eltype(P)
            Tc !== nothing && return Expr(:block, Expr(:meta, :inline), :($Tc))
        end
    end
    return Expr(:block, Expr(:meta, :inline), :($Fallback))
end
@inline _bonded_coeff_eltype(coeffs, ::Type{Fallback}) where {Fallback} =
    _bonded_coeff_eltype(typeof(coeffs), Fallback)

@inline _coeffs_at(coeffs::NTuple{2,Any}, p) = @inbounds (_ldg(coeffs[1])[p], _ldg(coeffs[2])[p])
@inline _coeffs_at(coeffs::NTuple{4,Any}, p) = @inbounds (_ldg(coeffs[1])[p], _ldg(coeffs[2])[p], _ldg(coeffs[3])[p], _ldg(coeffs[4])[p])
@inline _coeffs_at(coeffs::NTuple{6,Any}, p) = @inbounds (_ldg(coeffs[1])[p], _ldg(coeffs[2])[p], _ldg(coeffs[3])[p], _ldg(coeffs[4])[p], _ldg(coeffs[5])[p], _ldg(coeffs[6])[p])
@inline _coeffs_at(coeffs::Tuple, p) = map(c -> @inbounds(_ldg(c)[p]), coeffs)
@inline function _coeffs_at_packed(coeffs, p)
    c = @inbounds _ldg(coeffs)[p]
    return (c[1].value, c[2].value)
end

@inline _const_arr(x::Nothing) = nothing
@inline _const_arr(x) = _ldg(x)

@inline function _load_slots(atoms::NTuple{2,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(_ldg(atoms[1])[t], slot_of),
                      _bslot(_ldg(atoms[2])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{3,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(_ldg(atoms[1])[t], slot_of),
                      _bslot(_ldg(atoms[2])[t], slot_of),
                      _bslot(_ldg(atoms[3])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{4,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(_ldg(atoms[1])[t], slot_of),
                      _bslot(_ldg(atoms[2])[t], slot_of),
                      _bslot(_ldg(atoms[3])[t], slot_of),
                      _bslot(_ldg(atoms[4])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{K,<:Any}, t::Int, slot_of) where {K}
    return ntuple(a -> @inbounds(_bslot(_ldg(atoms[a])[t], slot_of)), Val(K))
end

@inline function _load_coords(rx, ry, rz, slots::NTuple{2}, ::Val{D}) where {D}
    return (_load(rx, ry, rz, slots[1], Val(D)), _load(rx, ry, rz, slots[2], Val(D)))
end
@inline function _load_coords(rx, ry, rz, slots::NTuple{3}, ::Val{D}) where {D}
    return (_load(rx, ry, rz, slots[1], Val(D)), _load(rx, ry, rz, slots[2], Val(D)),
            _load(rx, ry, rz, slots[3], Val(D)))
end
@inline function _load_coords(rx, ry, rz, slots::NTuple{4}, ::Val{D}) where {D}
    return (_load(rx, ry, rz, slots[1], Val(D)), _load(rx, ry, rz, slots[2], Val(D)),
            _load(rx, ry, rz, slots[3], Val(D)), _load(rx, ry, rz, slots[4], Val(D)))
end
@inline function _load_coords(rx, ry, rz, slots::NTuple{K}, ::Val{D}) where {K,D}
    return ntuple(a -> _load(rx, ry, rz, slots[a], Val(D)), Val(K))
end

# Locally unwrapped chain: p1 = 0, p(a+1) = p(a) + periodic_delta(r(a+1), r(a)), unrolled for any K >= 2.
@generated function _chain_positions(r::NTuple{K,SVector{D,T}}, L, h) where {K,D,T}
    stmts = Expr[:(p_1 = zero(r[1]))]
    for a in 2:K
        prev = Symbol(:p_, a - 1)
        cur = Symbol(:p_, a)
        push!(stmts, :($cur = $prev + _mic_delta(r[$a], r[$(a - 1)], L, h)))
    end
    tup = Expr(:tuple, [Symbol(:p_, a) for a in 1:K]...)
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return $tup))
end
@generated function _chain_positions_box(r::NTuple{K,SVector{D,T}}, box, L, h) where {K,D,T}
    stmts = Expr[:(p_1 = zero(r[1]))]
    for a in 2:K
        prev = Symbol(:p_, a - 1)
        cur = Symbol(:p_, a)
        push!(stmts, :($cur = $prev + _mic_delta_box(r[$a], r[$(a - 1)], box, L, h)))
    end
    tup = Expr(:tuple, [Symbol(:p_, a) for a in 1:K]...)
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return $tup))
end

@inline function _local_forces_vecs(::HarmonicBondKind, coeffs::Tuple, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at(coeffs, p), d12, _bonded_rsqrt)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(::HarmonicBondKind, coeffs, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at_packed(coeffs, p), d12, _bonded_rsqrt)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(::FENEBondKind, coeffs, p, d12, ::Val{DO_E}) where {DO_E}
    F1, F2, U, ok = _fene_pair_forces(_coeffs_at(coeffs, p), d12, Val(DO_E))
    return (F1, F2), U, ok
end
@inline _local_forces_vecs(kind::FENEBondKind, coeffs, p, d12) =
    _local_forces_vecs(kind, coeffs, p, d12, Val(true))
@inline _local_forces_vecs(kind, coeffs, p, d12, ::Val{DO_E}) where {DO_E} =
    _local_forces_vecs(kind, coeffs, p, d12)
@inline function _local_forces_vecs(::HarmonicAngleKind, coeffs::Tuple, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _bonded_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicAngleKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _bonded_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs::Tuple, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _bonded_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _bonded_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::UreyBradleyKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _urey_bradley_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _bonded_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs::Tuple, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(HarmonicImproperKind(), _coeffs_at(coeffs, p), b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs, p, b1, b2, b3)
    v4 = @inbounds _ldg(coeffs)[p]
    F1, F2, F3, F4, U, ok = _improper_forces_cs_rsqrt(v4[1].value, v4[2].value, v4[3].value, b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::RyckaertBellemansKind, coeffs, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(RyckaertBellemansKind(), _coeffs_at(coeffs, p), b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, terms::AbstractVector, fc::UInt32, b1, b2, b3)
    first = Int(fc >> UInt32(8))
    cnt = Int(fc & UInt32(0xff))
    F1, F2, F3, F4, U, ok = fourier_torsion_chebyshev_forces(_ldg(terms), first, cnt, b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, coeffs::NTuple{2,Any}, p, b1, b2, b3)
    oc_c = _ldg(coeffs[1])
    terms_c = _ldg(coeffs[2])
    pair_oc = @inbounds oc_c[p]
    first = Int(pair_oc[1].value)
    cnt = Int(pair_oc[2].value)
    F1, F2, F3, F4, U, ok = fourier_torsion_chebyshev_forces(terms_c, first, cnt, b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, coeffs::NTuple{5,Any}, p, b1, b2, b3)
    first = Int(@inbounds _ldg(coeffs[1])[p]) + 1
    cnt = Int(@inbounds _ldg(coeffs[2])[p])
    F1, F2, F3, F4, U, ok = _fourier_torsion_forces_rsqrt(_ldg(coeffs[3]), _ldg(coeffs[4]), _ldg(coeffs[5]),
                                                          first, cnt, b1, b2, b3, _bonded_rsqrt)
    return (F1, F2, F3, F4), U, ok
end

# Bridge all built-in bonded kinds to the open `eval_bonded_term` protocol (zero IR overhead).
@inline eval_bonded_term(kind::HarmonicBondKind, coeffs, ptype::Int32, pos::NTuple{2,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], Val(DO_E))
@inline eval_bonded_term(kind::FENEBondKind, coeffs, ptype::Int32, pos::NTuple{2,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], Val(DO_E))
@inline eval_bonded_term(kind::HarmonicAngleKind, coeffs, ptype::Int32, pos::NTuple{3,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[1] - pos[2], pos[3] - pos[2])
@inline eval_bonded_term(kind::CosineSquaredAngleKind, coeffs, ptype::Int32, pos::NTuple{3,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[1] - pos[2], pos[3] - pos[2])
@inline eval_bonded_term(kind::UreyBradleyKind, coeffs, ptype::Int32, pos::NTuple{3,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[1] - pos[2], pos[3] - pos[2])
@inline eval_bonded_term(kind::HarmonicImproperKind, coeffs, ptype::Int32, pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])
@inline eval_bonded_term(kind::RyckaertBellemansKind, coeffs, ptype::Int32, pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])
@inline eval_bonded_term(kind::FourierTorsionKind, coeffs, ptype::Int32, pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])
@inline eval_bonded_term(kind::FourierTorsionKind, coeffs, ptype::UInt32, pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E} =
    _local_forces_vecs(kind, coeffs, ptype, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])

@inline _local_forces(kind::AbstractBondedKind, coeffs, p, pos::NTuple{K,SVector{D,T}}, ::Val{DO_E}) where {K,D,T,DO_E} =
    eval_bonded_term(kind, coeffs, p, pos, Val(DO_E))
@inline _local_forces(kind::AbstractBondedKind, coeffs, p, pos::NTuple{K,SVector{D,T}}) where {K,D,T} =
    eval_bonded_term(kind, coeffs, p, pos, Val(true))

# Full tensor W = Σ_a p_a ⊗ F_a in virial_components order (statically unrolled for arbitrary K).
@inline _local_virial(::Tuple{}, ::Tuple{}) = ()
@generated function _local_virial(pos::NTuple{K,SVector{2,T}}, F::NTuple{K,SVector{2,T}}) where {K,T}
    stmts = Expr[:(xx = zero(T); yy = zero(T); xy = zero(T))]
    for a in 1:K
        push!(stmts, quote
            pa = pos[$a]; Fa = F[$a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); xy = fma(pa[1], Fa[2], xy)
        end)
    end
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return (xx, yy, xy)))
end
@generated function _local_virial(pos::NTuple{K,SVector{3,T}}, F::NTuple{K,SVector{3,T}}) where {K,T}
    stmts = Expr[:(xx = zero(T); yy = zero(T); zz = zero(T); xy = zero(T); xz = zero(T); yz = zero(T))]
    for a in 1:K
        push!(stmts, quote
            pa = pos[$a]; Fa = F[$a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); zz = fma(pa[3], Fa[3], zz)
            xy = fma(pa[1], Fa[2], xy); xz = fma(pa[1], Fa[3], xz); yz = fma(pa[2], Fa[3], yz)
        end)
    end
    return Expr(:block, Expr(:meta, :inline), stmts..., :(return (xx, yy, zz, xy, xz, yz)))
end

@generated function _store_local_forces!(lfx, lfy, lfz, base::Int, F::NTuple{K}, ::Val{D}) where {K,D}
    stmts = Expr[]
    for a in 1:K
        push!(stmts, :(lfx[base + $a] = F[$a][1]))
        push!(stmts, :(lfy[base + $a] = F[$a][2]))
        if D == 3
            push!(stmts, :(lfz[base + $a] = F[$a][3]))
        end
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(stmts...) end), :(return nothing))
end
@inline function _store_local_virial!(lW, t::Int, W::NTuple{3,T}) where {T}
    @inbounds begin lW[t, 1] = W[1]; lW[t, 2] = W[2]; lW[t, 3] = W[3] end
    return nothing
end
@inline function _store_local_virial!(lW, t::Int, W::NTuple{6,T}) where {T}
    @inbounds begin
        lW[t, 1] = W[1]; lW[t, 2] = W[2]; lW[t, 3] = W[3]
        lW[t, 4] = W[4]; lW[t, 5] = W[5]; lW[t, 6] = W[6]
    end
    return nothing
end

@inline _bonded_box_lengths(L::NTuple{D,T}, ::Val{D}) where {D,T} = L
@inline _bonded_box_lengths(g::AbstractVector{T}, ::Val{D}) where {D,T} = ntuple(d -> @inbounds(g[d]), Val(D))

# ---------------------------- public host dispatch & diagnostics ----------------------------

"""
    evaluate_bonded!(terms, rx, ry, rz, box, fx, fy, fz, E, V, compute_ev; check=true)

Add all typed bonded families onto the force buffers (and, with
`compute_ev`, onto the per-particle energy and virial buffers). In 2D pass
`rz`/`fz` as any same-typed placeholder. With `check=true` an invalid
geometry raises `DomainError` naming the family and topology index.
"""
function evaluate_bonded!(terms::BondedTerms, rx::CuVector{T}, ry::CuVector{T}, rz::CuVector{T},
                          box::NTuple{D,T}, fx::CuVector{Tf}, fy::CuVector{Tf}, fz::CuVector{Tf},
                          E::CuVector{Tf}, V::CuMatrix{Tf}, compute_ev::Union{Bool,Symbol};
                          check::Bool=true, direct::Bool=false) where {T<:AbstractFloat,Tf<:AbstractFloat,D}
    isempty(terms) && return nothing
    fill!(terms.status, typemax(Int32))
    ev = if compute_ev === :energy
        Val(:energy)
    elseif compute_ev === true
        Val(true)
    elseif compute_ev === false
        Val(false)
    else
        throw(ArgumentError("compute_ev must be Bool or :energy; got $(repr(compute_ev))"))
    end
    if direct
        _evaluate_families_direct!(terms, rx, ry, rz, box, fx, fy, fz, E, V, ev)
    else
        _evaluate_families!(terms.families, terms.status, 1, rx, ry, rz, box, fx, fy, fz, E, V, ev)
    end
    check && check_bonded_status(terms)
    return nothing
end

"""
    bonded_status(terms) -> Union{Nothing,Tuple{Symbol,Int}}

First invalid interaction of the last evaluation as `(family, topology index)`.
"""
function bonded_status(terms::BondedTerms)
    copyto!(terms.status_host, terms.status)
    for (f, fam) in enumerate(terms.families)
        t = terms.status_host[f]
        t == typemax(Int32) && continue
        return (fam.name, fam.source_index[Int(t)])
    end
    return nothing
end

function check_bonded_status(terms::BondedTerms)
    bad = bonded_status(terms)
    bad === nothing && return nothing
    name, index = bad
    throw(DomainError(index, "$(name) interaction $(index) has invalid geometry (zero length, collinear or out-of-domain); forces are not clamped."))
end

"""
    family_energies(terms) -> Vector{Pair{Symbol,Float64}}

Total energy of each family from its interaction-local scratch. Valid only
after an evaluation with energies requested.
"""
family_energies(terms::BondedTerms) =
    [fam.name => (length(fam.table) == 0 ? 0.0 : CUDA.mapreduce(Float64, +, fam.lE)) for fam in terms.families]
