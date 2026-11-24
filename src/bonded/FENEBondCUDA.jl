# Check the domain before any force/energy output is accumulated. A host-side
# error avoids a device assertion (which would poison the CUDA context).
@inline function _fene_r2(coords::NTuple{2}, i, j, box::NTuple{2,T}) where {T<:AbstractFloat}
    dx = Definitions.periodic_delta(coords[1][i], coords[1][j], T(0.5) * box[1], box[1])
    dy = Definitions.periodic_delta(coords[2][i], coords[2][j], T(0.5) * box[2], box[2])
    return muladd(dx, dx, dy * dy)
end
@inline function _fene_r2(coords::NTuple{3}, i, j, box::NTuple{3,T}) where {T<:AbstractFloat}
    dx = Definitions.periodic_delta(coords[1][i], coords[1][j], T(0.5) * box[1], box[1])
    dy = Definitions.periodic_delta(coords[2][i], coords[2][j], T(0.5) * box[2], box[2])
    dz = Definitions.periodic_delta(coords[3][i], coords[3][j], T(0.5) * box[3], box[3])
    return muladd(dx, dx, muladd(dy, dy, dz * dz))
end
function _fene_domain_kernel!(invalid, coords::NTuple{D}, index, flat, counts, box, R02, tag, slot_of) where {D}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(index) && return
    L = @inbounds Definitions.box_lengths(box, Val(D))
    row = _brow(i, tag)
    @inbounds for t in 0:Int(counts[row]-1)
        j = _bslot(flat[index[row]+t+1], slot_of)
        r2 = _fene_r2(coords, i, j, L)
        if !(isfinite(r2) && r2 < R02)
            CUDA.atomic_min!(pointer(invalid, 1), Int32(row))   # the particle id
        end
    end
    return
end
function _require_fene_domain!(coords, bonds, box, params)
    R02 = params.R0 * params.R0
    isfinite(params.k) && params.k >= 0 || throw(ArgumentError("FENE k must be finite and nonnegative"))
    isfinite(params.R0) && params.R0 > 0 && isfinite(R02) && R02 > 0 ||
        throw(ArgumentError("FENE R0 and its square must be finite and positive"))
    isempty(bonds.flat) && return nothing
    N = length(coords[1])
    invalid = CUDA.fill(typemax(Int32), 1)
    threads = min(256, N)
    CUDA.@cuda threads=threads blocks=cld(N, threads) _fene_domain_kernel!(
        invalid, coords, bonds.index, bonds.flat, bonds.counts, box, R02, nothing, nothing)
    first_invalid = only(Array(invalid))
    first_invalid == typemax(Int32) || throw(DomainError(first_invalid,
        "FENE bond incident on particle $first_invalid has nonfinite length or r >= R0=$(params.R0). Reduce the timestep or correct the configuration; forces are not clamped."))
    return nothing
end

# Subtraction before division retains valid near-limit extensions; log1p
# avoids loss of the small energy for bonds close to zero length.
@inline _fene_denom(r2, R02) = (R02 - r2) / R02
@inline _fene_log(r2, R02, denom) = r2 < R02/2 ? log1p(-r2/R02) : log(denom)

# ------------------------------------------------------------------
# FENE kernels
# ------------------------------------------------------------------

function _fene2_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly = @inbounds Definitions.box_lengths(box, Val(2))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    xi = rx[i]
    yi = ry[i]
    accx = zero(T)
    accy = zero(T)
    eacc = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            accx += f_over_r * dx
            accy += f_over_r * dy
            eacc += T(0.5) * (-T(0.5) * k * (R0 * R0) * _fene_log(r2, R02, denom))
        end
    end
    fx[i] += accx
    fy[i] += accy
    E[i] += eacc
    return
end

function _fene2_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly = @inbounds Definitions.box_lengths(box, Val(2))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    xi = rx[i]
    yi = ry[i]
    accx = zero(T)
    accy = zero(T)
    eacc = zero(T)
    vxx = zero(T)
    vyy = zero(T)
    vxy = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            fxij = f_over_r * dx
            fyij = f_over_r * dy
            accx += fxij
            accy += fyij
            eacc += T(0.5) * (-T(0.5) * k * (R0 * R0) * _fene_log(r2, R02, denom))
            dvxx, dvyy, dvxy = _half_virial2(dx, dy, fxij, fyij)
            vxx += dvxx
            vyy += dvyy
            vxy += dvxy
        end
    end
    fx[i] += accx
    fy[i] += accy
    E[i] += eacc
    V[i, 1] = vxx
    V[i, 2] = vyy
    V[i, 3] = vxy
    return
end

function _fene3_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly, Lz = @inbounds Definitions.box_lengths(box, Val(3))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = T(0.5) * Lz
    xi = rx[i]
    yi = ry[i]
    zi = rz[i]
    accx = zero(T)
    accy = zero(T)
    accz = zero(T)
    eacc = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            accx += f_over_r * dx
            accy += f_over_r * dy
            accz += f_over_r * dz
            eacc += T(0.5) * (-T(0.5) * k * (R0 * R0) * _fene_log(r2, R02, denom))
        end
    end
    fx[i] += accx
    fy[i] += accy
    fz[i] += accz
    E[i] += eacc
    return
end

function _fene3_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly, Lz = @inbounds Definitions.box_lengths(box, Val(3))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = T(0.5) * Lz
    xi = rx[i]
    yi = ry[i]
    zi = rz[i]
    accx = zero(T)
    accy = zero(T)
    accz = zero(T)
    eacc = zero(T)
    vxx = zero(T)
    vyy = zero(T)
    vzz = zero(T)
    vxy = zero(T)
    vxz = zero(T)
    vyz = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            fxij = f_over_r * dx
            fyij = f_over_r * dy
            fzij = f_over_r * dz
            accx += fxij
            accy += fyij
            accz += fzij
            eacc += T(0.5) * (-T(0.5) * k * (R0 * R0) * _fene_log(r2, R02, denom))
            dvxx, dvyy, dvzz, dvxy, dvxz, dvyz = _half_virial3(dx, dy, dz, fxij, fyij, fzij)
            vxx += dvxx
            vyy += dvyy
            vzz += dvzz
            vxy += dvxy
            vxz += dvxz
            vyz += dvyz
        end
    end
    fx[i] += accx
    fy[i] += accy
    fz[i] += accz
    E[i] += eacc
    V[i, 1] = vxx
    V[i, 2] = vyy
    V[i, 3] = vzz
    V[i, 4] = vxy
    V[i, 5] = vxz
    V[i, 6] = vyz
    return
end

function _fene2_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly = @inbounds Definitions.box_lengths(box, Val(2))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    xi = rx[i]
    yi = ry[i]
    accx = zero(T)
    accy = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            accx += f_over_r * dx
            accy += f_over_r * dy
        end
    end
    fx[i] += accx
    fy[i] += accy
    return
end

function _fene3_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, R0::T, tag, slot_of) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    if i > N
        return
    end
    Lx, Ly, Lz = @inbounds Definitions.box_lengths(box, Val(3))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = T(0.5) * Lz
    xi = rx[i]
    yi = ry[i]
    zi = rz[i]
    accx = zero(T)
    accy = zero(T)
    accz = zero(T)
    row = _brow(i, tag)
    base = index[row]
    nb = counts[row]
    R02 = R0*R0
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            denom = _fene_denom(r2, R02)
            f_over_r = -k / denom
            accx += f_over_r * dx
            accy += f_over_r * dy
            accz += f_over_r * dz
        end
    end
    fx[i] += accx
    fy[i] += accy
    fz[i] += accz
    return
end

# ------------------------------------------------------------------
# Public wrappers
# ------------------------------------------------------------------

"""
    fene_forces_soa!(rx, ry[, rz], fx, fy[, fz], E, bonds, box, params)

Finite extensible nonlinear elastic bonds, e.g. the `fene_bond(k=300, r0=1.5)`
configuration.
"""
function fene_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, E::CuArray{T,1},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene2_E!(
        rx, ry, fx, fy, E,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, fx, fy, E,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end

function fene_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene2_EV!(
        rx, ry, fx, fy, E, V,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, fx, fy, E, V,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end

"""
    fene_forces_soa_noE!(rx, ry[, rz], fx, fy[, fz], bonds, box, params)

FENE bonds without per-particle energy accumulation.
"""
function fene_forces_soa_noE!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene2_noE!(
        rx, ry, fx, fy,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, fx, fy,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end

function fene_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry, rz), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene3_E!(
        rx, ry, rz, fx, fy, fz, E,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end

function fene_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry, rz), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene3_EV!(
        rx, ry, rz, fx, fy, fz, E, V,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E, V,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end

function fene_forces_soa_noE!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.FENEParams{T}) where {T<:AbstractFloat}
    _require_fene_domain!((rx, ry, rz), bonds, box, params)
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _fene3_noE!(
        rx, ry, rz, fx, fy, fz,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.R0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.R0, nothing, nothing; threads, blocks)
    return nothing
end
