# ------------------------------------------------------------------
# Typed bonded GPU kernels: two-pass gather, direct single-pass, and
# grouped multi-family launchers (clean Val{K} arity dispatch for K = 2..4
# and extensible to future 5-body CMAP terms).
# ------------------------------------------------------------------
#
# Two-pass mode:
#   Pass 1 (one thread per unique interaction) computes local forces once and
#   stores them, with interaction energy and virial tensor, in scratch.
#   Pass 2 (one thread per particle) gathers them through the CSR incidence
#   list; each participant receives U/K and W/K.
#
# Direct / grouped mode:
#   Each thread evaluates one interaction and reduces forces (and U/K, W/K)
#   directly onto participant buffers using `Definitions.@red`.

# Compile-time EV mode helpers:
#   Val(false)   -> forces only
#   Val(:energy) -> forces + scalar energy (no virial compute/zero/atomics)
#   Val(:vtrace) -> forces + warp-reduced scalar virial trace Σ r·f into V[1] (no energy, no per-atom virial)
#   Val(true)    -> forces + energy + virial (backward-compatible default)
@inline _bonded_do_e(::Val{EV}) where {EV} = (EV === true) || (EV === :energy)
@inline _bonded_do_v(::Val{EV}) where {EV} = (EV === true)
@inline _bonded_do_vtr(::Val{EV}) where {EV} = (EV === :vtrace)

@inline _vtr_dot(p::SVector{2,T}, f::SVector{2,T}) where {T} =
    Float64(p[1]) * Float64(f[1]) + Float64(p[2]) * Float64(f[2])
@inline _vtr_dot(p::SVector{3,T}, f::SVector{3,T}) where {T} =
    muladd(Float64(p[1]), Float64(f[1]), muladd(Float64(p[2]), Float64(f[2]), Float64(p[3]) * Float64(f[3])))

@inline function _bonded_reduce_vtrace!(V, w::Float64, ::Val{EV}) where {EV}
    if _bonded_do_vtr(Val(EV))
        w += CUDA.shfl_down_sync(0xffffffff, w, UInt32(16))
        w += CUDA.shfl_down_sync(0xffffffff, w, UInt32(8))
        w += CUDA.shfl_down_sync(0xffffffff, w, UInt32(4))
        w += CUDA.shfl_down_sync(0xffffffff, w, UInt32(2))
        w += CUDA.shfl_down_sync(0xffffffff, w, UInt32(1))
        lane = (Int32(threadIdx().x) - Int32(1)) & Int32(31)
        lane == Int32(0) && w != 0.0 && (@inbounds Definitions.@red V[1] += w)
    end
    return nothing
end

function _bonded_interaction_kernel!(kind, coeffs, atoms::NTuple{K,<:Any}, ptype,
                                     rx, ry, rz, box::Union{NTuple{D,T},AbstractVector{T}}, ::Val{D},
                                     lfx, lfy, lfz, lE, lW, status, fam::Int,
                                     ::Val{EV}, slot_of) where {K,D,T,EV}
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    t > length(ptype) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    ptype_c = CUDA.Const(ptype); slot_c = _const_arr(slot_of)
    do_e = _bonded_do_e(Val(EV))
    do_v = _bonded_do_v(Val(EV))
    @inbounds begin
        L = _bonded_box_lengths(box, Val(D))
        h = map(x -> T(0.5) * x, L)
        p = ptype_c[t]
        slots = _load_slots(atoms, t, slot_c)
        r = _load_coords(rx_c, ry_c, rz_c, slots, Val(D))
        pos = _chain_positions(r, L, h)
        F, U, ok = _local_forces(kind, coeffs, p, pos, Val(do_e))
        ok || CUDA.atomic_min!(pointer(status, fam), t % Int32)
        base = (t - 1) * K
        _store_local_forces!(lfx, lfy, lfz, base, F, Val(D))
        if do_e
            lE[t] = U
        end
        if do_v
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
    do_e = _bonded_do_e(Val(EV))
    do_v = _bonded_do_v(Val(EV))
    @inbounds begin
        ax = zero(T); ay = zero(T); az = zero(T); e_acc = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T); w5 = zero(T); w6 = zero(T)
        row = _brow(i, tag)
        for idx in (offsets[row] + 1):offsets[row + 1]
            e = entries[idx]
            ax += lfx[e]; ay += lfy[e]
            D == 3 && (az += lfz[e])
            if do_e
                t = (e - Int32(1)) ÷ Int32(K) + Int32(1)
                e_acc += lE[t]
                if do_v
                    w1 += lW[t, 1]; w2 += lW[t, 2]; w3 += lW[t, 3]
                    if D == 3
                        w4 += lW[t, 4]; w5 += lW[t, 5]; w6 += lW[t, 6]
                    end
                end
            end
        end
        fx[i] += ax; fy[i] += ay
        D == 3 && (fz[i] += az)
        if do_e
            invK = inv(T(K))
            E[i] += e_acc * invK
            if do_v
                V[i, 1] += w1 * invK; V[i, 2] += w2 * invK; V[i, 3] += w3 * invK
                if D == 3
                    V[i, 4] += w4 * invK; V[i, 5] += w5 * invK; V[i, 6] += w6 * invK
                end
            end
        end
    end
    return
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
    N == 0 && return nothing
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

# -------------------- direct single-pass & grouped kernels --------------------

const _BONDED_DIRECT_THREADS = 128
const _BONDED_GROUP_MAX = 8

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
    @inbounds Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            _add_force_direct!(fx, fy, fz, Int(slots[a]), F[a])
        end
    end
    return nothing
end

@inline function _scatter_e_direct!(E, slots::NTuple{K}, u_share) where {K}
    @inbounds Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            Definitions.@red E[Int(slots[a])] += u_share
        end
    end
    return nothing
end

@inline function _scatter_ev_direct!(E, V, slots::NTuple{K}, u_share, W) where {K}
    @inbounds Base.Cartesian.@nexprs 5 a -> begin
        if a <= K
            s = Int(slots[a])
            Definitions.@red E[s] += u_share
            _add_virial_direct!(V, s, W)
        end
    end
    return nothing
end

@inline function _record_bonded_error!(status, state, err_idx::Int, err_code::Int64, fam_idx::Int, t::Int)
    CUDA.atomic_min!(pointer(status, fam_idx), t % Int32)
    if state !== nothing
        @inbounds state[err_idx] == Int64(0) && (state[err_idx] = err_code)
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
@inline _arity_val(kind::BondedPotential) = Val(arity(kind))

@inline function _eval_arity_direct!(::Val{2}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    do_e = _bonded_do_e(Val(EV))
    do_v = _bonded_do_v(Val(EV))
    do_vtr = _bonded_do_vtr(Val(EV))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(2))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        d12 = _mic_delta(r[2], r[1], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, d12, Val(do_e))
        if !ok
            _record_bonded_error!(status, state, err_idx, err_code, fam_idx, t)
            return 0.0
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if do_vtr
            return _vtr_dot(d12, F[2])
        elseif do_e
            lE !== nothing && (lE[t] = U)
            invK = inv(T(2))
            if do_v
                pos = (zero(d12), d12)
                W = map(w -> w * invK, _local_virial(pos, F))
                _scatter_ev_direct!(E, V, slots, U * invK, W)
            else
                _scatter_e_direct!(E, slots, U * invK)
            end
        end
    end
    return 0.0
end

@inline function _eval_arity_direct!(::Val{3}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    do_e = _bonded_do_e(Val(EV))
    do_v = _bonded_do_v(Val(EV))
    do_vtr = _bonded_do_vtr(Val(EV))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(3))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        a = _mic_delta(r[1], r[2], L, h)
        b = _mic_delta(r[3], r[2], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, a, b)
        if !ok
            _record_bonded_error!(status, state, err_idx, err_code, fam_idx, t)
            return 0.0
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if do_vtr
            return _vtr_dot(a, F[1]) + _vtr_dot(b, F[3])
        elseif do_e
            lE !== nothing && (lE[t] = U)
            invK = inv(T(3))
            if do_v
                pos = (a, zero(a), b)
                W = map(w -> w * invK, _local_virial(pos, F))
                _scatter_ev_direct!(E, V, slots, U * invK, W)
            else
                _scatter_e_direct!(E, slots, U * invK)
            end
        end
    end
    return 0.0
end

@inline function _eval_arity_direct!(::Val{4}, kind, coeffs, packed_atoms, ptype, lE,
                                     rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                     fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                     slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    do_e = _bonded_do_e(Val(EV))
    do_v = _bonded_do_v(Val(EV))
    do_vtr = _bonded_do_vtr(Val(EV))
    @inbounds begin
        slots, p = _load_packed_slots_p(packed_atoms, ptype, t, slot_of, Val(4))
        r = _load_coords(rx, ry, rz, slots, Val(D))
        b1 = _mic_delta(r[2], r[1], L, h)
        b2 = _mic_delta(r[3], r[2], L, h)
        b3 = _mic_delta(r[4], r[3], L, h)
        F, U, ok = _local_forces_vecs(kind, coeffs, p, b1, b2, b3)
        if !ok
            _record_bonded_error!(status, state, err_idx, err_code, fam_idx, t)
            return 0.0
        end
        _scatter_forces_direct!(fx, fy, fz, slots, F)
        if do_vtr
            p3 = b1 + b2
            return _vtr_dot(b1, F[2]) + _vtr_dot(p3, F[3]) + _vtr_dot(p3 + b3, F[4])
        elseif do_e
            lE !== nothing && (lE[t] = U)
            invK = inv(T(4))
            if do_v
                p3 = b1 + b2
                pos = (zero(b1), b1, p3, p3 + b3)
                W = map(w -> w * invK, _local_virial(pos, F))
                _scatter_ev_direct!(E, V, slots, U * invK, W)
            else
                _scatter_e_direct!(E, slots, U * invK)
            end
        end
    end
    return 0.0
end

@inline function _eval_family_direct!(kind, coeffs, packed_atoms, ptype, lE,
                                      rx, ry, rz, L::NTuple{D,T}, h::NTuple{D,T},
                                      fx, fy, fz, E, V, status, state, err_idx::Int, err_code::Int64,
                                      slot_of, t::Int, fam_idx::Int, ::Val{EV}) where {D,T,EV}
    t > length(packed_atoms) && return 0.0
    return _eval_arity_direct!(_arity_val(kind), kind, coeffs, packed_atoms, ptype, lE,
                               rx, ry, rz, L, h, fx, fy, fz, E, V, status, state,
                               err_idx, err_code, slot_of, t, fam_idx, Val(EV))
end

function _bonded_direct_kernel!(kind, coeffs, packed_atoms, ptype, lE,
                                rx, ry, rz, box, fx, fy, fz, E, V,
                                status, state, err_idx::Int, err_code::Int64,
                                fam_idx::Int, slot_of, ::Val{D}, ::Val{EV}) where {D,EV}
    t = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    if !_bonded_do_vtr(Val(EV)) && t > length(packed_atoms)
        return nothing
    end
    T = eltype(rx)
    L = @inbounds Definitions.box_lengths(box, Val(D))
    h = map(x -> T(0.5) * x, L)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    slot_c = _const_arr(slot_of)
    w = _eval_family_direct!(kind, coeffs, packed_atoms, ptype, lE, rx_c, ry_c, rz_c, L, h,
                             fx, fy, fz, E, V, status, state, err_idx, err_code,
                             slot_c, t, fam_idx, Val(EV))
    _bonded_reduce_vtrace!(V, w, Val(EV))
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
    @inbounds Base.Cartesian.@nexprs 8 k -> begin
        if k <= NF
            c_end = ends[k]
            prev_end = k == 1 ? 0 : ends[k - 1]
            if bx > prev_end && bx <= c_end
                fam_k = fams[k]
                t = (bx - prev_end - 1) * bdim + tx
                w = _eval_family_direct!(fam_k[1], fam_k[2], fam_k[3], fam_k[4], fam_k[5],
                                         rx_c, ry_c, rz_c, L, h,
                                         fx, fy, fz, E, V, status, state, err_idx, err_code,
                                         slot_c, t, fam_k[6], Val(EV))
                _bonded_reduce_vtrace!(V, w, Val(EV))
                return nothing
            end
        end
    end
    return nothing
end

function _bonded_direct_chunks(families::Tuple, threads::Int, ev_flag::Union{Bool,Symbol})
    do_e = ev_flag === true || ev_flag === :energy
    active = Any[]
    for (idx, fam) in enumerate(families)
        n = length(fam.table)
        n == 0 && continue
        c_arg = (fam.kind isa FourierTorsionKind && fam.fast_ptype isa CuVector{UInt32}) ? fam.fast_coeffs[2] : fam.fast_coeffs
        payload = (fam.kind, c_arg, fam.packed_atoms, fam.fast_ptype, do_e ? fam.lE : nothing, idx)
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
    do_e = _bonded_do_e(ev)
    do_v = _bonded_do_v(ev)
    do_vtr = _bonded_do_vtr(ev)
    E_arg = do_e ? E : nothing
    V_arg = (do_v || do_vtr) ? V : nothing
    for chunk in _bonded_direct_chunks(terms.families, threads, do_e)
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
            t_launch = do_vtr ? threads : min(threads, n)
            k(kind, coeffs, atoms, ptype, lE, rx, ry, rz, box, fx, fy, fz, E_arg, V_arg,
              terms.status, nothing, 0, Int64(0), fam_idx, nothing, Val(D), ev;
              threads=t_launch, blocks=cld(n, t_launch))
        end
    end
    return nothing
end
