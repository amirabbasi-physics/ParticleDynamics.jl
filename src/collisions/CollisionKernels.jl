# -----------------------------------------------------------------------------
# Device helpers and CUDA kernels for collision contact-entry counting.
# -----------------------------------------------------------------------------

@inline function _mic_fast(dx::T, halfL::T, L::T) where {T<:AbstractFloat}
    dx -= (dx >  halfL) * L
    dx += (dx < -halfL) * L
    return dx
end

@inline function _bond_cache(i::Int32,
                             bindex::CuDeviceVector{Int32},
                             bflat::CuDeviceVector{Int32},
                             bcounts::CuDeviceVector{Int32})
    base = bindex[i]
    nb = bcounts[i]
    b1 = Int32(0)
    b2 = Int32(0)
    @inbounds begin
        if nb >= 1
            b1 = bflat[base + 1]
        end
        if nb >= 2
            b2 = bflat[base + 2]
        end
    end
    return base, nb, b1, b2
end

@inline function _is_bonded_cached(j::Int32,
                                   base::Int32, nb::Int32, b1::Int32, b2::Int32,
                                   bflat::CuDeviceVector{Int32})
    @inbounds begin
        if nb == 0
            return false
        elseif nb == 1
            return b1 == j
        elseif nb == 2
            return (b1 == j) | (b2 == j)
        end
        for t in 0:Int(nb - 1)
            if bflat[base + t + 1] == j
                return true
            end
        end
    end
    return false
end

@inline function _init_prev_body!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz, typeid,
    neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    cutoff_arg, Lx::T, Ly::T, Lz,
    ::Val{D}, ::Val{PAIR}) where {T<:AbstractFloat,D,PAIR}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = D == 3 ? T(0.5) * Lz : zero(T)
    n = counts[i]
    ti = PAIR ? typeid[i] : Int32(0)
    @inbounds for t in 0:Int(n - 1)
        slot = _ell_index(i, t, N)
        j = neighbors_flat[slot]
        cutoff2 = if PAIR
            rc = T(cutoff_arg[ti, typeid[j]])
            rc * rc
        else
            cutoff_arg
        end
        dx = _mic_fast(rx[i] - rx[j], halfLx, Lx)
        dy = _mic_fast(ry[i] - ry[j], halfLy, Ly)
        r2 = if D == 3
            dz = _mic_fast(rz[i] - rz[j], halfLz, Lz)
            muladd(dx, dx, muladd(dy, dy, dz * dz))
        else
            muladd(dx, dx, dy * dy)
        end
        contact_prev[slot] = (r2 > zero(T)) & (r2 < cutoff2)
    end
    return nothing
end

@inline function _events_body!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz, typeid::CuDeviceVector{Int32},
    neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bindex, bflat, bcounts,
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    cutoff_arg, Lx::T, Ly::T, Lz,
    ::Val{D}, ::Val{PAIR}, ::Val{EXCL}) where {T<:AbstractFloat,D,PAIR,EXCL}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    ti = typeid[i]
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = D == 3 ? T(0.5) * Lz : zero(T)
    n = counts[i]
    bbase, bnb, b1, b2 = EXCL ? _bond_cache(Int32(i), bindex, bflat, bcounts) : (Int32(0), Int32(0), Int32(0), Int32(0))
    @inbounds for t in 0:Int(n - 1)
        slot = _ell_index(i, t, N)
        j = neighbors_flat[slot]
        if i < j
            if EXCL && _is_bonded_cached(j, bbase, bnb, b1, b2, bflat)
                continue
            end
            tj = PAIR ? typeid[j] : Int32(0)
            cutoff2 = if PAIR
                rc = T(cutoff_arg[ti, tj])
                rc * rc
            else
                cutoff_arg
            end
            dx = _mic_fast(rx[i] - rx[j], halfLx, Lx)
            dy = _mic_fast(ry[i] - ry[j], halfLy, Ly)
            r2 = if D == 3
                dz = _mic_fast(rz[i] - rz[j], halfLz, Lz)
                muladd(dx, dx, muladd(dy, dy, dz * dz))
            else
                muladd(dx, dx, dy * dy)
            end
            cur = (r2 > zero(T)) & (r2 < cutoff2)
            prev = contact_prev[slot] != 0
            if (!prev) & cur
                tj_bin = PAIR ? tj : typeid[j]
                b = bin_lut[ti, tj_bin]
                if b >= 0
                    Definitions.@red counts_bins[Int32(b + 1)] += Int64(1)  # 1-based device indexing
                end
            end
            contact_prev[slot] = cur
        end
    end
    return nothing
end

# Contact initialization kernels ---------------------------------------------

function _init_prev2!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    cutoff2::T, Lx::T, Ly::T) where {T<:AbstractFloat}
    _init_prev_body!(rx, ry, nothing, nothing, neighbors_flat, counts, contact_prev, cutoff2, Lx, Ly, nothing, Val(2), Val(false))
    return
end

function _init_prev2_pair!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8}, rcut2_pair::CuDeviceMatrix{Tf},
    Lx::T, Ly::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _init_prev_body!(rx, ry, nothing, typeid, neighbors_flat, counts, contact_prev, rcut2_pair, Lx, Ly, nothing, Val(2), Val(true))
    return
end

function _init_prev3!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    cutoff2::T, Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat}
    _init_prev_body!(rx, ry, rz, nothing, neighbors_flat, counts, contact_prev, cutoff2, Lx, Ly, Lz, Val(3), Val(false))
    return
end

function _init_prev3_pair!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8}, rcut2_pair::CuDeviceMatrix{Tf},
    Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _init_prev_body!(rx, ry, rz, typeid, neighbors_flat, counts, contact_prev, rcut2_pair, Lx, Ly, Lz, Val(3), Val(true))
    return
end

# Contact event counting kernels ---------------------------------------------

function _events2!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    cutoff2::T, Lx::T, Ly::T) where {T<:AbstractFloat}
    _events_body!(rx, ry, nothing, typeid, neighbors_flat, counts, contact_prev,
                  nothing, nothing, nothing, bin_lut, counts_bins, cutoff2, Lx, Ly, nothing, Val(2), Val(false), Val(false))
    return
end

function _events2_excl!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bindex::CuDeviceVector{Int32}, bflat::CuDeviceVector{Int32}, bcounts::CuDeviceVector{Int32},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    cutoff2::T, Lx::T, Ly::T) where {T<:AbstractFloat}
    _events_body!(rx, ry, nothing, typeid, neighbors_flat, counts, contact_prev,
                  bindex, bflat, bcounts, bin_lut, counts_bins, cutoff2, Lx, Ly, nothing, Val(2), Val(false), Val(true))
    return
end

function _events2_pair!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    rcut2_pair::CuDeviceMatrix{Tf}, Lx::T, Ly::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _events_body!(rx, ry, nothing, typeid, neighbors_flat, counts, contact_prev,
                  nothing, nothing, nothing, bin_lut, counts_bins, rcut2_pair, Lx, Ly, nothing, Val(2), Val(true), Val(false))
    return
end

function _events2_pair_excl!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bindex::CuDeviceVector{Int32}, bflat::CuDeviceVector{Int32}, bcounts::CuDeviceVector{Int32},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    rcut2_pair::CuDeviceMatrix{Tf}, Lx::T, Ly::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _events_body!(rx, ry, nothing, typeid, neighbors_flat, counts, contact_prev,
                  bindex, bflat, bcounts, bin_lut, counts_bins, rcut2_pair, Lx, Ly, nothing, Val(2), Val(true), Val(true))
    return
end

function _events3!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    cutoff2::T, Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat}
    _events_body!(rx, ry, rz, typeid, neighbors_flat, counts, contact_prev,
                  nothing, nothing, nothing, bin_lut, counts_bins, cutoff2, Lx, Ly, Lz, Val(3), Val(false), Val(false))
    return
end

function _events3_excl!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bindex::CuDeviceVector{Int32}, bflat::CuDeviceVector{Int32}, bcounts::CuDeviceVector{Int32},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    cutoff2::T, Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat}
    _events_body!(rx, ry, rz, typeid, neighbors_flat, counts, contact_prev,
                  bindex, bflat, bcounts, bin_lut, counts_bins, cutoff2, Lx, Ly, Lz, Val(3), Val(false), Val(true))
    return
end

function _events3_pair!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    rcut2_pair::CuDeviceMatrix{Tf}, Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _events_body!(rx, ry, rz, typeid, neighbors_flat, counts, contact_prev,
                  nothing, nothing, nothing, bin_lut, counts_bins, rcut2_pair, Lx, Ly, Lz, Val(3), Val(true), Val(false))
    return
end

function _events3_pair_excl!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, typeid::CuDeviceVector{Int32},
    neighbors_index::CuDeviceVector{Int32}, neighbors_flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    contact_prev::CuDeviceVector{UInt8},
    bindex::CuDeviceVector{Int32}, bflat::CuDeviceVector{Int32}, bcounts::CuDeviceVector{Int32},
    bin_lut::CuDeviceMatrix{Int32}, counts_bins::CuDeviceVector{Int64},
    rcut2_pair::CuDeviceMatrix{Tf}, Lx::T, Ly::T, Lz::T) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _events_body!(rx, ry, rz, typeid, neighbors_flat, counts, contact_prev,
                  bindex, bflat, bcounts, bin_lut, counts_bins, rcut2_pair, Lx, Ly, Lz, Val(3), Val(true), Val(true))
    return
end
