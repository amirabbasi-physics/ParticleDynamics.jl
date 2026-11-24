# ------------------------------------------------------------------
# Typed bonded families: per-interaction kernels and particle gather
# ------------------------------------------------------------------
#
# Pass 1 (one thread per unique interaction) computes the local forces once
# and stores them, with the interaction energy and full virial tensor, in
# interaction-local scratch. Pass 2 (one thread per particle) gathers them
# through the CSR incidence list and adds onto the force/energy/virial
# buffers; each participant receives U/K and W/K, so particle sums contain
# every interaction exactly once. No atomics, no competing writes.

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

function _build_fast_coeffs(::Union{HarmonicBondKind,HarmonicAngleKind,CosineSquaredAngleKind,HarmonicImproperKind},
                            coeffs::NTuple{2,Any}, ::Type{T}) where {T<:AbstractFloat}
    c1_h = Array(coeffs[1]); c2_h = Array(coeffs[2])
    packed = Vector{NTuple{2,VecElement{T}}}(undef, length(c1_h))
    @inbounds for i in eachindex(c1_h)
        packed[i] = (VecElement(T(c1_h[i])), VecElement(T(c2_h[i])))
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
    else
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
    end
end

function BondedFamily(kind::BondedPotential, table::InteractionTable{K}, coeffs::Tuple,
                      ::Type{T}, D::Integer; name::Symbol, source_index=collect(1:length(table))) where {K,T<:AbstractFloat}
    K == arity(kind) || throw(ArgumentError("$(name): table arity $(K) does not match $(typeof(kind))"))
    D in (2, 3) || throw(ArgumentError("bonded families support 2D or 3D"))
    K == 4 && D != 3 && throw(ArgumentError("$(name): torsions and impropers require 3D"))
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

@inline _rsqrt_approx_f32(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline function _gpu_rsqrt(x::Float32)
    y = _rsqrt_approx_f32(x)
    return y * fma(-0.5f0 * x, y * y, 1.5f0)
end
@inline _gpu_rsqrt(x::Float64) = CUDA.rsqrt(x)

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

@inline function _local_forces_vecs(::HarmonicBondKind, coeffs::Tuple, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at(coeffs, p), d12, _gpu_rsqrt)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(::HarmonicBondKind, coeffs, p, d12)
    F1, F2, U, ok = _harmonic_pair_forces(_coeffs_at_packed(coeffs, p), d12, _gpu_rsqrt)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(kind::FENEBondKind, coeffs, p, d12)
    F1, F2, U, ok = pair_forces(kind, _coeffs_at(coeffs, p), d12)
    return (F1, F2), U, ok
end
@inline function _local_forces_vecs(::HarmonicAngleKind, coeffs::Tuple, p, a, b)
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicAngleKind, coeffs, p, a, b)
    Fi, Fj, Fk, U, ok = _harmonic_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs::Tuple, p, a, b)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::CosineSquaredAngleKind, coeffs, p, a, b)
    Fi, Fj, Fk, U, ok = _cosine_angle_forces_rsqrt(_coeffs_at_packed(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::UreyBradleyKind, coeffs, p, a, b)
    Fi, Fj, Fk, U, ok = _urey_bradley_forces_rsqrt(_coeffs_at(coeffs, p), a, b, _gpu_rsqrt)
    return (Fi, Fj, Fk), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs::Tuple, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(HarmonicImproperKind(), _coeffs_at(coeffs, p), b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::HarmonicImproperKind, coeffs, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(HarmonicImproperKind(), _coeffs_at_packed(coeffs, p), b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::RyckaertBellemansKind, coeffs, p, b1, b2, b3)
    F1, F2, F3, F4, U, ok = _torsion_forces_rsqrt(RyckaertBellemansKind(), _coeffs_at(coeffs, p), b1, b2, b3, _gpu_rsqrt)
    return (F1, F2, F3, F4), U, ok
end
@inline function _local_forces_vecs(::FourierTorsionKind, terms, fc::UInt32, b1, b2, b3)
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

@inline _local_forces(kind, coeffs, p, pos::NTuple{2}) = _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1])
@inline _local_forces(kind, coeffs, p, pos::NTuple{3}) = _local_forces_vecs(kind, coeffs, p, pos[1] - pos[2], pos[3] - pos[2])
@inline _local_forces(kind, coeffs, p, pos::NTuple{4}) = _local_forces_vecs(kind, coeffs, p, pos[2] - pos[1], pos[3] - pos[2], pos[4] - pos[3])

# Full tensor W = Σ_a p_a ⊗ F_a in virial_components order (statically unrolled, zero tuple alloca).
@inline function _local_virial(pos::NTuple{K,SVector{2,T}}, F::NTuple{K,SVector{2,T}}) where {K,T}
    xx = zero(T); yy = zero(T); xy = zero(T)
    Base.Cartesian.@nexprs 4 a -> begin
        if a <= K
            pa = pos[a]; Fa = F[a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); xy = fma(pa[1], Fa[2], xy)
        end
    end
    return (xx, yy, xy)
end
@inline function _local_virial(pos::NTuple{K,SVector{3,T}}, F::NTuple{K,SVector{3,T}}) where {K,T}
    xx = zero(T); yy = zero(T); zz = zero(T); xy = zero(T); xz = zero(T); yz = zero(T)
    Base.Cartesian.@nexprs 4 a -> begin
        if a <= K
            pa = pos[a]; Fa = F[a]
            xx = fma(pa[1], Fa[1], xx); yy = fma(pa[2], Fa[2], yy); zz = fma(pa[3], Fa[3], zz)
            xy = fma(pa[1], Fa[2], xy); xz = fma(pa[1], Fa[3], xz); yz = fma(pa[2], Fa[3], yz)
        end
    end
    return (xx, yy, zz, xy, xz, yz)
end

@inline function _store_local_forces!(lfx, lfy, lfz, base::Int, F::NTuple{K}, ::Val{D}) where {K,D}
    @inbounds Base.Cartesian.@nexprs 4 a -> begin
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

function _bonded_interaction_kernel!(kind, coeffs, atoms::NTuple{K,<:Any}, ptype,
                                     rx, ry, rz, box::Union{NTuple{D,T},AbstractVector{T}}, ::Val{D},
                                     lfx, lfy, lfz, lE, lW, status, fam::Int,
                                     ::Val{EV}, slot_of) where {K,D,T,EV}
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    t > length(ptype) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    ptype_c = CUDA.Const(ptype); slot_c = _const_arr(slot_of)
    @inbounds begin
        L = _bonded_box_lengths(box, Val(D))
        h = map(x -> T(0.5) * x, L)
        p = ptype_c[t]
        slots = _load_slots(atoms, t, slot_c)
        r = _load_coords(rx_c, ry_c, rz_c, slots, Val(D))
        pos = _chain_positions(r, L, h)
        F, U, ok = _local_forces(kind, coeffs, p, pos)
        ok || CUDA.atomic_min!(pointer(status, fam), t % Int32)
        base = (t - 1) * K
        _store_local_forces!(lfx, lfy, lfz, base, F, Val(D))
        if EV
            lE[t] = U
            _store_local_virial!(lW, t, _local_virial(pos, F))
        end
    end
    return
end

function _bonded_gather_kernel!(fx, fy, fz, E, V, offsets, entries,
                                lfx, lfy, lfz, lE, lW, ::Val{K}, ::Val{D}, ::Val{EV}, tag) where {K,D,EV}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(offsets) - 1 && return
    T = eltype(fx)
    @inbounds begin
        ax = zero(T); ay = zero(T); az = zero(T); e_acc = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T); w5 = zero(T); w6 = zero(T)
        row = _brow(i, tag)
        for idx in (offsets[row] + 1):offsets[row + 1]
            e = entries[idx]
            ax += lfx[e]; ay += lfy[e]
            D == 3 && (az += lfz[e])
            if EV
                t = (e - Int32(1)) ÷ Int32(K) + Int32(1)
                e_acc += lE[t]
                w1 += lW[t, 1]; w2 += lW[t, 2]; w3 += lW[t, 3]
                if D == 3
                    w4 += lW[t, 4]; w5 += lW[t, 5]; w6 += lW[t, 6]
                end
            end
        end
        fx[i] += ax; fy[i] += ay
        D == 3 && (fz[i] += az)
        if EV
            invK = inv(T(K))
            E[i] += e_acc * invK
            V[i, 1] += w1 * invK; V[i, 2] += w2 * invK; V[i, 3] += w3 * invK
            if D == 3
                V[i, 4] += w4 * invK; V[i, 5] += w5 * invK; V[i, 6] += w6 * invK
            end
        end
    end
    return
end

# -------------------- direct single-pass & grouped kernels --------------------

const _BONDED_DIRECT_THREADS = 128
const _BONDED_GROUP_MAX = 4

@inline function _add_force_direct!(fx, fy, fz, s::Int, f::SVector{2,T}) where {T}
    @inbounds begin
        Definitions.@red fx[s] += f[1]
        Definitions.@red fy[s] += f[2]
    end
    return nothing
end
@inline function _add_force_direct!(fx, fy, fz, s::Int, f::SVector{3,T}) where {T}
    @inbounds begin
        Definitions.@red fx[s] += f[1]
        Definitions.@red fy[s] += f[2]
        Definitions.@red fz[s] += f[3]
    end
    return nothing
end

@inline function _add_virial_direct!(V, s::Int, W::NTuple{3,T}) where {T}
    @inbounds begin
        Definitions.@red V[s, 1] += W[1]
        Definitions.@red V[s, 2] += W[2]
        Definitions.@red V[s, 3] += W[3]
    end
    return nothing
end
@inline function _add_virial_direct!(V, s::Int, W::NTuple{6,T}) where {T}
    @inbounds begin
        Definitions.@red V[s, 1] += W[1]
        Definitions.@red V[s, 2] += W[2]
        Definitions.@red V[s, 3] += W[3]
        Definitions.@red V[s, 4] += W[4]
        Definitions.@red V[s, 5] += W[5]
        Definitions.@red V[s, 6] += W[6]
    end
    return nothing
end

@inline function _scatter_forces_direct!(fx, fy, fz, slots::NTuple{K}, F::NTuple{K}) where {K}
    @inbounds Base.Cartesian.@nexprs 4 a -> begin
        if a <= K
            _add_force_direct!(fx, fy, fz, Int(slots[a]), F[a])
        end
    end
    return nothing
end

@inline function _scatter_ev_direct!(E, V, slots::NTuple{K}, u_share, W) where {K}
    @inbounds Base.Cartesian.@nexprs 4 a -> begin
        if a <= K
            s = Int(slots[a])
            Definitions.@red E[s] += u_share
            _add_virial_direct!(V, s, W)
        end
    end
    return nothing
end

@inline function _load_packed_slots_p(packed_atoms, ptype, t::Int, slot_of, ::Val{2})
    @inbounds v4 = CUDA.Const(packed_atoms)[t]
    return (_bslot(v4[1].value, slot_of), _bslot(v4[2].value, slot_of)), Int(v4[3].value)
end
@inline function _load_packed_slots_p(packed_atoms, ptype, t::Int, slot_of, ::Val{3})
    @inbounds v4 = CUDA.Const(packed_atoms)[t]
    return (_bslot(v4[1].value, slot_of), _bslot(v4[2].value, slot_of), _bslot(v4[3].value, slot_of)), Int(v4[4].value)
end
@inline function _load_packed_slots_p(packed_atoms, ptype, t::Int, slot_of, ::Val{4})
    @inbounds begin
        v4 = CUDA.Const(packed_atoms)[t]
        p = CUDA.Const(ptype)[t]
    end
    return (_bslot(v4[1].value, slot_of), _bslot(v4[2].value, slot_of),
            _bslot(v4[3].value, slot_of), _bslot(v4[4].value, slot_of)), p
end

@inline _arity_val(::Union{HarmonicBondKind,FENEBondKind}) = Val(2)
@inline _arity_val(::Union{HarmonicAngleKind,CosineSquaredAngleKind,UreyBradleyKind}) = Val(3)
@inline _arity_val(::Union{FourierTorsionKind,HarmonicImproperKind,RyckaertBellemansKind}) = Val(4)

@inline function _eval_arity_direct!(::Val{2}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(2))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        d12 = _mic_delta(r[2], r[1], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, d12)
        if !ok
            CUDA.atomic_min!(pointer(status, fam_idx), t % Int32)
            if state !== nothing
                state[err_idx] == Int64(0) && (state[err_idx] = err_code)
            end
            return nothing
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if EV
            lE !== nothing && (lE[t] = U)
            invK = inv(T(2))
            pos = (zero(d12), d12)
            W = map(w -> w * invK, _local_virial(pos, F))
            _scatter_ev_direct!(E, V, slots, U * invK, W)
        end
    end
    return nothing
end

@inline function _eval_arity_direct!(::Val{3}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(3))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        a = _mic_delta(r[1], r[2], L, h)
        b = _mic_delta(r[3], r[2], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, a, b)
        if !ok
            CUDA.atomic_min!(pointer(status, fam_idx), t % Int32)
            if state !== nothing
                state[err_idx] == Int64(0) && (state[err_idx] = err_code)
            end
            return nothing
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if EV
            lE !== nothing && (lE[t] = U)
            invK = inv(T(3))
            pos = (a, zero(a), b)
            W = map(w -> w * invK, _local_virial(pos, F))
            _scatter_ev_direct!(E, V, slots, U * invK, W)
        end
    end
    return nothing
end

@inline function _eval_arity_direct!(::Val{4}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(4))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        b1 = _mic_delta(r[2], r[1], L, h)
        b2 = _mic_delta(r[3], r[2], L, h)
        b3 = _mic_delta(r[4], r[3], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, b1, b2, b3)
        if !ok
            CUDA.atomic_min!(pointer(status, fam_idx), t % Int32)
            if state !== nothing
                state[err_idx] == Int64(0) && (state[err_idx] = err_code)
            end
            return nothing
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if EV
            lE !== nothing && (lE[t] = U)
            invK = inv(T(4))
            p3 = b1 + b2
            pos = (zero(b1), b1, p3, p3 + b3)
            W = map(w -> w * invK, _local_virial(pos, F))
            _scatter_ev_direct!(E, V, slots, U * invK, W)
        end
    end
    return nothing
end

@inline function _eval_family_direct!(kind, coeffs, packed_atoms, ptype, lE,
                                      rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                      fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                      slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    t > length(packed_atoms) && return nothing
    return _eval_arity_direct!(_arity_val(kind), kind, coeffs, packed_atoms, ptype, lE,
                               rx, ry, rz, L, h, fx, fy, fz, E, V, status, state,
                               err_idx, err_code, slot_of, t, fam_idx, Val(EV))
end

function _bonded_direct_kernel!(kind, coeffs, packed_atoms, ptype, lE,
                                rx, ry, rz, box, fx, fy, fz, E, V,
                                status, state, err_idx::Int, err_code::Int64,
                                fam_idx::Int, slot_of, ::Val{D}, ::Val{EV}) where {D,EV}
    t = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    t > length(packed_atoms) && return nothing
    T = eltype(rx)
    L = @inbounds Definitions.box_lengths(box, Val(D))
    h = map(x -> T(0.5) * x, L)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    slot_c = _const_arr(slot_of)
    _eval_family_direct!(kind, coeffs, packed_atoms, ptype, lE, rx_c, ry_c, rz_c, L, h,
                         fx, fy, fz, E, V, status, state, err_idx, err_code,
                         slot_c, t, fam_idx, Val(EV))
    return nothing
end

function _grouped_bonded_kernel!(fams::NTuple{NF,Any}, ends::NTuple{NF,Int},
                                 rx, ry, rz, box, fx, fy, fz, E, V,
                                 status, state, err_idx::Int, err_code::Int64,
                                 slot_of, ::Val{D}, ::Val{EV}) where {NF,D,EV}
    T = eltype(rx)
    L = @inbounds Definitions.box_lengths(box, Val(D))
    h = map(x -> T(0.5) * x, L)
    bx = Int(blockIdx().x)
    tx = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    slot_c = _const_arr(slot_of)
    @inbounds Base.Cartesian.@nexprs 4 k -> begin
        if k <= NF
            c_end = ends[k]
            prev_end = k == 1 ? 0 : ends[k - 1]
            if bx > prev_end && bx <= c_end
                fam_k = fams[k]
                t = (bx - prev_end - 1) * bdim + tx
                _eval_family_direct!(fam_k[1], fam_k[2], fam_k[3], fam_k[4], fam_k[5],
                                     rx_c, ry_c, rz_c, L, h,
                                     fx, fy, fz, E, V, status, state, err_idx, err_code,
                                     slot_c, t, fam_k[6], Val(EV))
                return nothing
            end
        end
    end
    return nothing
end

function _bonded_direct_chunks(families::Tuple, threads::Int, ev_flag::Bool)
    active = Any[]
    for (idx, fam) in enumerate(families)
        n = length(fam.table)
        n == 0 && continue
        c_arg = (fam.kind isa FourierTorsionKind && fam.fast_ptype isa CuVector{UInt32}) ? fam.fast_coeffs[2] : fam.fast_coeffs
        payload = (fam.kind, c_arg, fam.packed_atoms, fam.fast_ptype, ev_flag ? fam.lE : nothing, idx)
        push!(active, (payload, n, cld(n, threads)))
    end
    chunks = Any[]
    i = 1
    m = length(active)
    while i <= m
        j = min(i + _BONDED_GROUP_MAX - 1, m)
        if i == j
            payload, n, nb = active[i]
            push!(chunks, (false, payload, n, nb))
        else
            fams_t = Tuple(active[k][1] for k in i:j)
            acc = 0
            ends_v = Int[]
            for k in i:j
                acc += active[k][3]
                push!(ends_v, acc)
            end
            push!(chunks, (true, fams_t, Tuple(ends_v), acc))
        end
        i = j + 1
    end
    return chunks
end

function _evaluate_families_direct!(terms::BondedTerms, rx, ry, rz, box::NTuple{D,T},
                                    fx, fy, fz, E, V, ev::Val{EV}) where {D,T,EV}
    threads = _BONDED_DIRECT_THREADS
    E_arg = EV ? E : nothing
    V_arg = EV ? V : nothing
    for chunk in _bonded_direct_chunks(terms.families, threads, EV)
        if chunk[1]
            fams_t, ends_t, total_blocks = chunk[2], chunk[3], chunk[4]
            k = CUDA.@cuda launch=false _grouped_bonded_kernel!(fams_t, ends_t,
                rx, ry, rz, box, fx, fy, fz, E_arg, V_arg,
                terms.status, nothing, 0, Int64(0), nothing, Val(D), ev)
            k(fams_t, ends_t, rx, ry, rz, box, fx, fy, fz, E_arg, V_arg,
              terms.status, nothing, 0, Int64(0), nothing, Val(D), ev; threads, blocks=total_blocks)
        else
            payload, n = chunk[2], chunk[3]
            kind, coeffs, atoms, ptype, lE, fam_idx = payload
            k = CUDA.@cuda launch=false _bonded_direct_kernel!(kind, coeffs, atoms, ptype, lE,
                rx, ry, rz, box, fx, fy, fz, E_arg, V_arg,
                terms.status, nothing, 0, Int64(0), fam_idx, nothing, Val(D), ev)
            t_launch = min(threads, n)
            k(kind, coeffs, atoms, ptype, lE, rx, ry, rz, box, fx, fy, fz, E_arg, V_arg,
              terms.status, nothing, 0, Int64(0), fam_idx, nothing, Val(D), ev;
              threads=t_launch, blocks=cld(n, t_launch))
        end
    end
    return nothing
end

function _evaluate_family!(fam::BondedFamily{P,K,C,T,FC,FP}, status, idx::Int,
                           rx, ry, rz, L::NTuple{D,T}, fx, fy, fz, E, V, ev::Val) where {P,K,C,T,FC,FP,D}
    n = length(fam.table)
    n == 0 && return nothing
    tbl = fam.table
    k1 = CUDA.@cuda launch=false _bonded_interaction_kernel!(fam.kind, fam.fast_coeffs, tbl.atoms, tbl.ptype,
        rx, ry, rz, L, Val(D), fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW, status, idx, ev, nothing)
    threads = min(256, n)
    k1(fam.kind, fam.fast_coeffs, tbl.atoms, tbl.ptype, rx, ry, rz, L, Val(D),
       fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW, status, idx, ev, nothing; threads, blocks=cld(n, threads))
    N = length(rx)
    k2 = CUDA.@cuda launch=false _bonded_gather_kernel!(fx, fy, fz, E, V, tbl.offsets, tbl.entries,
        fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW, Val(K), Val(D), ev, nothing)
    threads2 = min(256, N)
    k2(fx, fy, fz, E, V, tbl.offsets, tbl.entries, fam.lfx, fam.lfy, fam.lfz, fam.lE, fam.lW,
       Val(K), Val(D), ev, nothing; threads=threads2, blocks=cld(N, threads2))
    return nothing
end

_evaluate_families!(::Tuple{}, status, idx, args...) = nothing
function _evaluate_families!(fams::Tuple, status, idx, args...)
    _evaluate_family!(first(fams), status, idx, args...)
    return _evaluate_families!(Base.tail(fams), status, idx + 1, args...)
end

"""
    evaluate_bonded!(terms, rx, ry, rz, box, fx, fy, fz, E, V, compute_ev; check=true)

Add all typed bonded families onto the force buffers (and, with
`compute_ev`, onto the per-particle energy and virial buffers). In 2D pass
`rz`/`fz` as any same-typed placeholder. With `check=true` an invalid
geometry raises `DomainError` naming the family and topology index.
"""
function evaluate_bonded!(terms::BondedTerms, rx::CuVector{T}, ry::CuVector{T}, rz::CuVector{T},
                          box::NTuple{D,T}, fx::CuVector{T}, fy::CuVector{T}, fz::CuVector{T},
                          E::CuVector{T}, V::CuMatrix{T}, compute_ev::Bool;
                          check::Bool=true, direct::Bool=false) where {T<:AbstractFloat,D}
    isempty(terms) && return nothing
    fill!(terms.status, typemax(Int32))
    ev = compute_ev ? Val(true) : Val(false)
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
