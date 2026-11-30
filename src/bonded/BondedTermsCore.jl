# ------------------------------------------------------------------
# Generic typed bonded terms: structs, table/coeff packing, local
# geometry/force dispatch, evaluation entrypoints, and status checks.
# ------------------------------------------------------------------

"""
    BondedFamily

One concrete potential kind with its interaction table, coefficient arrays
(a tuple of device vectors indexed by parameter id) and preallocated scratch.
"""
struct BondedFamily{P<:BondedPotential,K,C,T,FC,FP}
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

_build_fast_coeffs(::BondedPotential, coeffs, ::Type{T}) where {T<:AbstractFloat} = coeffs

function _build_packed_topology(kind::BondedPotential, table::InteractionTable{K}, fast_coeffs) where {K}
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

function BondedFamily(kind::BondedPotential, table::InteractionTable{K}, coeffs::Tuple,
                      ::Type{T}, D::Integer; name::Symbol, source_index=collect(1:length(table))) where {K,T<:AbstractFloat}
    K == arity(kind) || throw(ArgumentError("$(name): table arity $(K) does not match $(typeof(kind))"))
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

@inline _coeffs_at(coeffs::NTuple{2,Any}, p) = @inbounds (CUDA.Const(coeffs[1])[p], CUDA.Const(coeffs[2])[p])
@inline _coeffs_at(coeffs::NTuple{4,Any}, p) = @inbounds (CUDA.Const(coeffs[1])[p], CUDA.Const(coeffs[2])[p], CUDA.Const(coeffs[3])[p], CUDA.Const(coeffs[4])[p])
@inline _coeffs_at(coeffs::NTuple{6,Any}, p) = @inbounds (CUDA.Const(coeffs[1])[p], CUDA.Const(coeffs[2])[p], CUDA.Const(coeffs[3])[p], CUDA.Const(coeffs[4])[p], CUDA.Const(coeffs[5])[p], CUDA.Const(coeffs[6])[p])
@inline _coeffs_at(coeffs::Tuple, p) = map(c -> @inbounds(CUDA.Const(c)[p]), coeffs)
@inline function _coeffs_at_packed(coeffs, p)
    c = @inbounds CUDA.Const(coeffs)[p]
    return (c[1].value, c[2].value)
end

@inline _const_arr(x::Nothing) = nothing
@inline _const_arr(x) = CUDA.Const(x)

@inline function _load_slots(atoms::NTuple{2,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(CUDA.Const(atoms[1])[t], slot_of),
                      _bslot(CUDA.Const(atoms[2])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{3,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(CUDA.Const(atoms[1])[t], slot_of),
                      _bslot(CUDA.Const(atoms[2])[t], slot_of),
                      _bslot(CUDA.Const(atoms[3])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{4,<:Any}, t::Int, slot_of)
    @inbounds return (_bslot(CUDA.Const(atoms[1])[t], slot_of),
                      _bslot(CUDA.Const(atoms[2])[t], slot_of),
                      _bslot(CUDA.Const(atoms[3])[t], slot_of),
                      _bslot(CUDA.Const(atoms[4])[t], slot_of))
end
@inline function _load_slots(atoms::NTuple{K,<:Any}, t::Int, slot_of) where {K}
    return ntuple(a -> @inbounds(_bslot(CUDA.Const(atoms[a])[t], slot_of)), Val(K))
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

# Locally unwrapped chain: p1 = 0, p(a+1) = p(a) + periodic_delta(r(a+1), r(a)).
@inline function _chain_positions(r::NTuple{2}, L, h)
    p1 = zero(r[1]); p2 = _mic_delta(r[2], r[1], L, h)
    return (p1, p2)
end
@inline function _chain_positions(r::NTuple{3}, L, h)
    p1 = zero(r[1]); p2 = _mic_delta(r[2], r[1], L, h); p3 = p2 + _mic_delta(r[3], r[2], L, h)
    return (p1, p2, p3)
end
@inline function _chain_positions(r::NTuple{4}, L, h)
    p1 = zero(r[1]); p2 = _mic_delta(r[2], r[1], L, h)
    p3 = p2 + _mic_delta(r[3], r[2], L, h); p4 = p3 + _mic_delta(r[4], r[3], L, h)
    return (p1, p2, p3, p4)
end
@inline function _chain_positions(r::NTuple{5}, L, h)
    p1 = zero(r[1]); p2 = _mic_delta(r[2], r[1], L, h)
    p3 = p2 + _mic_delta(r[3], r[2], L, h); p4 = p3 + _mic_delta(r[4], r[3], L, h)
    p5 = p4 + _mic_delta(r[5], r[4], L, h)
    return (p1, p2, p3, p4, p5)
end

@inline function _local_forces_vecs(::HarmonicBondKind, coeffs::Tuple, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at(coeffs, p), d12, _gpu_rsqrt)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(::HarmonicBondKind, coeffs, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at_packed(coeffs, p), d12, _gpu_rsqrt)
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
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicAngleKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs::Tuple, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::UreyBradleyKind, coeffs, p, a, b::SVector)
    Fi, Fj, Fk, U, ok = _urey_bradley_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs::Tuple, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(HarmonicImproperKind(), _coeffs_at(coeffs, p), b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs, p, b1, b2, b3)
    v4 = @inbounds CUDA.Const(coeffs)[p]
    F1, F2, F3, F4, U, ok = _improper_forces_cs_rsqrt(v4[1].value, v4[2].value, v4[3].value, b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::RyckaertBellemansKind, coeffs, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(RyckaertBellemansKind(), _coeffs_at(coeffs, p), b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, terms::AbstractVector, fc::UInt32, b1, b2, b3)
    first = Int(fc >> UInt32(8))
    cnt = Int(fc & UInt32(0xff))
    F1, F2, F3, F4, U, ok = fourier_torsion_chebyshev_forces(CUDA.Const(terms), first, cnt, b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, coeffs::NTuple{2,Any}, p, b1, b2, b3)
    oc_c = CUDA.Const(coeffs[1])
    terms_c = CUDA.Const(coeffs[2])
    pair_oc = @inbounds oc_c[p]
    first = Int(pair_oc[1].value)
    cnt = Int(pair_oc[2].value)
    F1, F2, F3, F4, U, ok = fourier_torsion_chebyshev_forces(terms_c, first, cnt, b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, coeffs::NTuple{5,Any}, p, b1, b2, b3)
    first = Int(@inbounds CUDA.Const(coeffs[1])[p]) + 1
    cnt = Int(@inbounds CUDA.Const(coeffs[2])[p])
    F1, F2, F3, F4, U, ok = _fourier_torsion_forces_rsqrt(CUDA.Const(coeffs[3]), CUDA.Const(coeffs[4]), CUDA.Const(coeffs[5]),
                                                          first, cnt, b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end

@inline _local_forces(kind, coeffs, p, pos::NTuple{2}, ::Val{DO_E}) where {DO_E} =
    _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1], Val(DO_E))
@inline _local_forces(kind, coeffs, p, pos::NTuple{2}) = _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1], Val(true))
@inline _local_forces(kind, coeffs, p, pos::NTuple{3}, ::Val{DO_E}) where {DO_E} =
    _local_forces_vecs(kind, coeffs, p, pos[1] - pos[2], pos[3] - pos[2])
@inline _local_forces(kind, coeffs, p, pos::NTuple{3}) = _local_forces_vecs(kind, coeffs, p, pos[1] - pos[2], pos[3] - pos[2])
@inline _local_forces(kind, coeffs, p, pos::NTuple{4}, ::Val{DO_E}) where {DO_E} =
    _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])
@inline _local_forces(kind, coeffs, p, pos::NTuple{4}) = _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])

# Full tensor W = Σ_a p_a ⊗ F_a in virial_components order (statically unrolled up to K = 5).
@inline _local_virial(::Tuple{}, ::Tuple{}) = ()
@inline function _local_virial(pos::NTuple{K,SVector{2,T}}, F::NTuple{K,SVector{2,T}}) where {K,T}
    xx = zero(T); yy = zero(T); xy = zero(T)
    Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            pa = pos[a]; Fa = F[a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); xy = fma(pa[1], Fa[2], xy)
        end
    end
    return (xx, yy, xy)
end
@inline function _local_virial(pos::NTuple{K,SVector{3,T}}, F::NTuple{K,SVector{3,T}}) where {K,T}
    xx = zero(T); yy = zero(T); zz = zero(T); xy = zero(T); xz = zero(T); yz = zero(T)
    Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            pa = pos[a]; Fa = F[a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); zz = fma(pa[3], Fa[3], zz)
            xy = fma(pa[1], Fa[2], xy); xz = fma(pa[1], Fa[3], xz); yz = fma(pa[2], Fa[3], yz)
        end
    end
    return (xx, yy, zz, xy, xz, yz)
end

@inline function _store_local_forces!(lfx, lfy, lfz, base::Int, F::NTuple{K}, ::Val{D}) where {K,D}
    @inbounds Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            lfx[base + a] = F[a][1]
            lfy[base + a] = F[a][2]
            D == 3 && (lfz[base + a] = F[a][D])
        end
    end
    return nothing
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
                          box::NTuple{D,T}, fx::CuVector{T}, fy::CuVector{T}, fz::CuVector{T},
                          E::CuVector{T}, V::CuMatrix{T}, compute_ev::Union{Bool,Symbol};
                          check::Bool=true, direct::Bool=false) where {T<:AbstractFloat,D}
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
