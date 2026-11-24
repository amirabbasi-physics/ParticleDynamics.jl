# ------------------------------------------------------------------
# Harmonic kernels
# ------------------------------------------------------------------

# Each bond appears in both endpoint rows of the symmetric BondList, so every
# visit stores half of the pair energy (as the FENE kernels do).

function _harmonic2_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            r = sqrt(r2)
            diff = r - r0
            f_over_r = -k * diff / r
            accx += f_over_r * dx
            accy += f_over_r * dy
            eacc += T(0.5) * (T(0.5) * k * diff * diff)
        end
    end
    fx[i] += accx
    fy[i] += accy
    E[i] += eacc
    return
end

function _harmonic2_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            r = sqrt(r2)
            diff = r - r0
            f_over_r = -k * diff / r
            fxij = f_over_r * dx
            fyij = f_over_r * dy
            accx += fxij
            accy += fyij
            eacc += T(0.5) * (T(0.5) * k * diff * diff)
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

function _harmonic3_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            r = sqrt(r2)
            diff = r - r0
            f_over_r = -k * diff / r
            accx += f_over_r * dx
            accy += f_over_r * dy
            accz += f_over_r * dz
            eacc += T(0.5) * (T(0.5) * k * diff * diff)
        end
    end
    fx[i] += accx
    fy[i] += accy
    fz[i] += accz
    E[i] += eacc
    return
end

function _harmonic3_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            r = sqrt(r2)
            diff = r - r0
            f_over_r = -k * diff / r
            fxij = f_over_r * dx
            fyij = f_over_r * dy
            fzij = f_over_r * dz
            accx += fxij
            accy += fyij
            accz += fzij
            eacc += T(0.5) * (T(0.5) * k * diff * diff)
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

function _harmonic2_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        r2 = muladd(dx, dx, dy * dy)
        if r2 > zero(T)
            r = sqrt(r2)
            f_over_r = -k + k * (r0 / r)
            accx += f_over_r * dx
            accy += f_over_r * dy
        end
    end
    fx[i] += accx
    fy[i] += accy
    return
end

function _harmonic3_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box,
    k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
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
    @inbounds for t in 0:Int(nb - 1)
        j = _bslot(flat[base + t + 1], slot_of)
        dx = Definitions.periodic_delta(xi, rx[j], halfLx, Lx)
        dy = Definitions.periodic_delta(yi, ry[j], halfLy, Ly)
        dz = Definitions.periodic_delta(zi, rz[j], halfLz, Lz)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        if r2 > zero(T)
            r = sqrt(r2)
            f_over_r = -k + k * (r0 / r)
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
    harmonic_forces_soa!(rx, ry[, rz], fx, fy[, fz], E, bonds, box, params)

Evaluate harmonic bond forces and per-particle energies for a bond list from
`build_bondlist`.
"""
function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, E::CuArray{T,1},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_E!(
        rx, ry, fx, fy, E,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy, E,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_EV!(
        rx, ry, fx, fy, E, V,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy, E, V,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

"""
    harmonic_forces_soa_noE!(rx, ry[, rz], fx, fy[, fz], bonds, box, params)

Force-only harmonic bonds. Handy for warmup segments when energies are not
recorded.
"""
function harmonic_forces_soa_noE!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_noE!(
        rx, ry, fx, fy,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_E!(
        rx, ry, rz, fx, fy, fz, E,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_EV!(
        rx, ry, rz, fx, fy, fz, E, V,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E, V,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa_noE!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    threads = min(_bond_threads(N), N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_noE!(
        rx, ry, rz, fx, fy, fz,
        bonds.index, bonds.flat, bonds.counts,
        box,
        params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz,
      bonds.index, bonds.flat, bonds.counts,
      box,
      params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end
