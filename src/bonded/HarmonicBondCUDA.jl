# ------------------------------------------------------------------
# Harmonic kernels
# ------------------------------------------------------------------

# Each bond appears in both endpoint rows of the symmetric BondList, so every
# visit stores half of the pair energy (as the FENE kernels do).

@inline function _harmonic2_body!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E, V,
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of, ::Val{DO_E}, ::Val{DO_V}) where {T<:AbstractFloat,DO_E,DO_V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    Lx, Ly = @inbounds Definitions.box_lengths(box, Val(2))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    kr0 = k * r0
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry)
    idx_c = CUDA.Const(index); flat_c = CUDA.Const(flat); cnt_c = CUDA.Const(counts)
    @inbounds begin
        xi = rx_c[i]; yi = ry_c[i]
        accx = zero(T); accy = zero(T)
        eacc = zero(T)
        vxx = zero(T); vyy = zero(T); vxy = zero(T)
        row = _brow(i, tag)
        base = idx_c[row]
        nb = cnt_c[row]
        for t in 0:Int(nb - 1)
            j = _bslot(flat_c[base + t + 1], slot_of)
            dx = Definitions.periodic_delta(xi, rx_c[j], halfLx, Lx)
            dy = Definitions.periodic_delta(yi, ry_c[j], halfLy, Ly)
            r2 = muladd(dx, dx, dy * dy)
            if r2 > zero(T)
                if T === Float64
                    r = sqrt(r2)
                    diff = r - r0
                    f_over_r = -k * diff / r
                    if DO_E
                        eacc += T(0.25) * k * diff * diff
                    end
                else
                    inv_r = _gpu_rsqrt(r2)
                    if DO_E
                        r = r2 * inv_r
                        diff = r - r0
                        f_over_r = -k * diff * inv_r
                        eacc += T(0.25) * k * diff * diff
                    else
                        f_over_r = muladd(kr0, inv_r, -k)
                    end
                end
                fxij = f_over_r * dx
                fyij = f_over_r * dy
                accx += fxij
                accy += fyij
                if DO_V
                    dvxx, dvyy, dvxy = _half_virial2(dx, dy, fxij, fyij)
                    vxx += dvxx; vyy += dvyy; vxy += dvxy
                end
            end
        end
        fx[i] += accx; fy[i] += accy
        DO_E && (E[i] += eacc)
        if DO_V
            V[i, 1] = vxx; V[i, 2] = vyy; V[i, 3] = vxy
        end
    end
    return nothing
end

@inline function _harmonic3_body!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E, V,
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of, ::Val{DO_E}, ::Val{DO_V}) where {T<:AbstractFloat,DO_E,DO_V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    Lx, Ly, Lz = @inbounds Definitions.box_lengths(box, Val(3))
    halfLx = T(0.5) * Lx
    halfLy = T(0.5) * Ly
    halfLz = T(0.5) * Lz
    kr0 = k * r0
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    idx_c = CUDA.Const(index); flat_c = CUDA.Const(flat); cnt_c = CUDA.Const(counts)
    @inbounds begin
        xi = rx_c[i]; yi = ry_c[i]; zi = rz_c[i]
        accx = zero(T); accy = zero(T); accz = zero(T)
        eacc = zero(T)
        vxx = zero(T); vyy = zero(T); vzz = zero(T)
        vxy = zero(T); vxz = zero(T); vyz = zero(T)
        row = _brow(i, tag)
        base = idx_c[row]
        nb = cnt_c[row]
        for t in 0:Int(nb - 1)
            j = _bslot(flat_c[base + t + 1], slot_of)
            dx = Definitions.periodic_delta(xi, rx_c[j], halfLx, Lx)
            dy = Definitions.periodic_delta(yi, ry_c[j], halfLy, Ly)
            dz = Definitions.periodic_delta(zi, rz_c[j], halfLz, Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(T)
                if T === Float64
                    r = sqrt(r2)
                    diff = r - r0
                    f_over_r = -k * diff / r
                    if DO_E
                        eacc += T(0.25) * k * diff * diff
                    end
                else
                    inv_r = _gpu_rsqrt(r2)
                    if DO_E
                        r = r2 * inv_r
                        diff = r - r0
                        f_over_r = -k * diff * inv_r
                        eacc += T(0.25) * k * diff * diff
                    else
                        f_over_r = muladd(kr0, inv_r, -k)
                    end
                end
                fxij = f_over_r * dx
                fyij = f_over_r * dy
                fzij = f_over_r * dz
                accx += fxij; accy += fyij; accz += fzij
                if DO_V
                    dvxx, dvyy, dvzz, dvxy, dvxz, dvyz = _half_virial3(dx, dy, dz, fxij, fyij, fzij)
                    vxx += dvxx; vyy += dvyy; vzz += dvzz
                    vxy += dvxy; vxz += dvxz; vyz += dvyz
                end
            end
        end
        fx[i] += accx; fy[i] += accy; fz[i] += accz
        DO_E && (E[i] += eacc)
        if DO_V
            V[i, 1] = vxx; V[i, 2] = vyy; V[i, 3] = vzz
            V[i, 4] = vxy; V[i, 5] = vxz; V[i, 6] = vyz
        end
    end
    return nothing
end

function _harmonic2_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic2_body!(rx, ry, fx, fy, E, nothing, index, flat, counts, box, k, r0, tag, slot_of, Val(true), Val(false))
    return
end

function _harmonic2_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic2_body!(rx, ry, fx, fy, E, V, index, flat, counts, box, k, r0, tag, slot_of, Val(true), Val(true))
    return
end

function _harmonic2_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic2_body!(rx, ry, fx, fy, nothing, nothing, index, flat, counts, box, k, r0, tag, slot_of, Val(false), Val(false))
    return
end

function _harmonic3_E!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic3_body!(rx, ry, rz, fx, fy, fz, E, nothing, index, flat, counts, box, k, r0, tag, slot_of, Val(true), Val(false))
    return
end

function _harmonic3_EV!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T}, E::CuDeviceVector{T}, V::CuDeviceMatrix{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic3_body!(rx, ry, rz, fx, fy, fz, E, V, index, flat, counts, box, k, r0, tag, slot_of, Val(true), Val(true))
    return
end

function _harmonic3_noE!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T},
    index::CuDeviceVector{Int32}, flat::CuDeviceVector{Int32}, counts::CuDeviceVector{Int32},
    box, k::T, r0::T, tag, slot_of) where {T<:AbstractFloat}
    _harmonic3_body!(rx, ry, rz, fx, fy, fz, nothing, nothing, index, flat, counts, box, k, r0, tag, slot_of, Val(false), Val(false))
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
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_E!(rx, ry, fx, fy, E, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy, E, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box2{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_EV!(rx, ry, fx, fy, E, V, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy, E, V, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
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
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic2_noE!(rx, ry, fx, fy, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, fx, fy, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_E!(rx, ry, rz, fx, fy, fz, E, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}, E::CuArray{T,1}, V::CuArray{T,2},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_EV!(rx, ry, rz, fx, fy, fz, E, V, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, E, V, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end

function harmonic_forces_soa_noE!(
    rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
    fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1},
    bonds::BondList, box::Definitions.Box3{T},
    params::Definitions.HarmonicBondParams{T}) where {T<:AbstractFloat}
    N = length(rx); N == 0 && return nothing
    threads = min(_bond_threads(N), N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _harmonic3_noE!(rx, ry, rz, fx, fy, fz, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing)
    k(rx, ry, rz, fx, fy, fz, bonds.index, bonds.flat, bonds.counts, box, params.k, params.r0, nothing, nothing; threads, blocks)
    return nothing
end
