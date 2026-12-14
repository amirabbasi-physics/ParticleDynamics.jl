# Included in ParticleDynamics.DeviceEngine. Device barostat shared primitives
# (wrap/min-image helpers, warp/block sums), molecular virial accumulation
# kernels, and isotropic C-rescale molecular/COM coordinate scaling kernels.

# ---- Shared wrap / min-image / block-sum helpers (no defaulted trailing args) --------
@inline function _mc_wrap(x::Float64, L::Float64)
    return x - L * floor(x / L + 0.5)
end

@inline function _mc_wrap_T(::Type{T}, x::Float64, L::T) where {T}
    Lf = Float64(L)
    w = T(x - Lf * floor(x / Lf + 0.5))
    h = T(0.5) * L
    w >= h && (w -= L)
    w < -h && (w += L)
    return clamp(w, -h, h)
end

@inline function _mc_min_image(dx::Float64, L::Float64)
    return dx - L * round(dx / L)
end

@inline function _mc_wrap_T_inv(::Type{T}, x::Float64, L::T, invLf::Float64) where {T}
    Lf = Float64(L)
    w = T(x - Lf * floor(x * invLf + 0.5))
    h = T(0.5) * L
    w >= h && (w -= L)
    w < -h && (w += L)
    return clamp(w, -h, h)
end

@inline function _mc_min_image_inv(dx::Float64, L::Float64, invL::Float64)
    return dx - L * round(dx * invL)
end

@inline function _mc_min_image_T(dx::T, L::T, invL::T) where {T}
    return dx - L * round(dx * invL)
end

@inline function _mc_wrap_T_fast(x::T, L::T, invL::T) where {T}
    w = x - L * floor(muladd(x, invL, T(0.5)))
    h = T(0.5) * L
    w = ifelse(w >= h, w - L, w)
    w = ifelse(w < -h, w + L, w)
    return clamp(w, -h, h)
end

# Block sum of one Float64 per thread (blockDim ≤ 1024, multiple of 32).
@inline function _block_sum(x::Float64)
    lane = (threadIdx().x - Int32(1)) & Int32(31); wid = (threadIdx().x - Int32(1)) >> Int32(5)
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    sh = CuStaticSharedArray(Float64, 32)
    lane == Int32(0) && (@inbounds sh[wid + Int32(1)] = x)
    sync_threads()
    nw = (blockDim().x + Int32(31)) >> Int32(5)
    x = (threadIdx().x <= nw) ? (@inbounds sh[threadIdx().x]) : 0.0
    if wid == Int32(0)
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    end
    return x
end

@inline _block_sum_T(x::Float64) = _block_sum(x)
@inline function _block_sum_T(x::Float32)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    wid = (threadIdx().x - Int32(1)) >> Int32(5)
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    sh = CuStaticSharedArray(Float32, 32)
    lane == Int32(0) && (@inbounds sh[wid + Int32(1)] = x)
    sync_threads()
    nw = (blockDim().x + Int32(31)) >> Int32(5)
    x = (threadIdx().x <= nw) ? (@inbounds sh[threadIdx().x]) : 0.0f0
    if wid == Int32(0)
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
        x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    end
    return x
end

@inline function _warp_sum(x::Float64)
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    return x
end

# Race-free single-barrier block sum of 6 Float64s per thread (blockDim <= 1024, multiple of 32).
@inline function _block_sum6(x1::Float64, x2::Float64, x3::Float64,
                             x4::Float64, x5::Float64, x6::Float64)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    wid  = (tid - Int32(1)) >> Int32(5)
    x1 = _warp_sum(x1); x2 = _warp_sum(x2); x3 = _warp_sum(x3)
    x4 = _warp_sum(x4); x5 = _warp_sum(x5); x6 = _warp_sum(x6)
    sh = CuStaticSharedArray(Float64, (32, 6))
    if lane == Int32(0)
        @inbounds begin
            w = wid + Int32(1)
            sh[w, 1] = x1; sh[w, 2] = x2; sh[w, 3] = x3
            sh[w, 4] = x4; sh[w, 5] = x5; sh[w, 6] = x6
        end
    end
    sync_threads()
    nw = (blockDim().x + Int32(31)) >> Int32(5)
    in_nw = tid <= nw
    x1 = in_nw ? (@inbounds sh[tid, 1]) : 0.0; x2 = in_nw ? (@inbounds sh[tid, 2]) : 0.0
    x3 = in_nw ? (@inbounds sh[tid, 3]) : 0.0; x4 = in_nw ? (@inbounds sh[tid, 4]) : 0.0
    x5 = in_nw ? (@inbounds sh[tid, 5]) : 0.0; x6 = in_nw ? (@inbounds sh[tid, 6]) : 0.0
    if wid == Int32(0)
        x1 = _warp_sum(x1); x2 = _warp_sum(x2); x3 = _warp_sum(x3)
        x4 = _warp_sum(x4); x5 = _warp_sum(x5); x6 = _warp_sum(x6)
    end
    return (x1, x2, x3, x4, x5, x6)
end

# ---- 1. molecular virial kernels -----------------------------------------------------
function _baro_zero_kernel!(buf)
    @inbounds buf[_BARO_W] = 0.0
    return nothing
end

function _baro_rows_kernel!(buf, virial, fx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    w = 0.0
    if i <= size(virial, 1)
        @inbounds begin
            vb = _find(fx, Val(:vbond))   # bonded rows (feature), never the constraint rows
            w = _obs_virial(vb, virial, i, 1) + _obs_virial(vb, virial, i, 2) + _obs_virial(vb, virial, i, 3)
        end
    end
    w = _block_sum(w)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] += w
    return nothing
end

function _baro_water_kernel!(buf, rx, ry, rz, fx, fy, fz, atoms, inverse_masses, geom)
    T = eltype(rx)
    box = @inbounds Definitions.box_lengths(geom, Val(3))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(atoms)
        @inbounds begin
            ids = atoms[i]; w = inverse_masses[i]
            raw = RWC._load_water(rx, ry, rz, ids)
            x = RWC.local_water(raw, raw[1], box)
            m1 = one(T) / w[1]; m2 = one(T) / w[2]; m3 = one(T) / w[3]
            c = (m1 * x[1] + m2 * x[2] + m3 * x[3]) / (m1 + m2 + m3)
            for k in 1:3
                j = ids[k]; d = x[k] - c
                acc += Float64(d[1]) * Float64(fx[j]) + Float64(d[2]) * Float64(fy[j]) + Float64(d[3]) * Float64(fz[j])
            end
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_water_fast_kernel!(buf, rx, ry, rz, fx, fy, fz, atoms, water_f23, geom)
    T = eltype(rx)
    sbox = CuStaticSharedArray(T, 6)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        b = Definitions.box_lengths(geom, Val(3))
        L = tid == Int32(0) ? b[1] : (tid == Int32(1) ? b[2] : b[3])
        sbox[tid + Int32(1)] = L
        sbox[tid + Int32(4)] = inv(L)
    end
    sync_threads()
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(atoms)
        @inbounds begin
            ids = atoms[i]; f2r, f3r = water_f23[i]; f2 = T(f2r); f3 = T(f3r)
            i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
            Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]
            ix = sbox[4]; iy = sbox[5]; iz = sbox[6]
            x1 = rx[i1]; dx2 = rx[i2] - x1; dx2 -= Lx * round(dx2 * ix); dx3 = rx[i3] - x1; dx3 -= Lx * round(dx3 * ix)
            cx = muladd(f2, dx2, f3 * dx3)
            y1 = ry[i1]; dy2 = ry[i2] - y1; dy2 -= Ly * round(dy2 * iy); dy3 = ry[i3] - y1; dy3 -= Ly * round(dy3 * iy)
            cy = muladd(f2, dy2, f3 * dy3)
            z1 = rz[i1]; dz2 = rz[i2] - z1; dz2 -= Lz * round(dz2 * iz); dz3 = rz[i3] - z1; dz3 -= Lz * round(dz3 * iz)
            cz = muladd(f2, dz2, f3 * dz3)
            acc = Float64(-cx) * Float64(fx[i1]) + Float64(-cy) * Float64(fy[i1]) + Float64(-cz) * Float64(fz[i1]) +
                  Float64(dx2 - cx) * Float64(fx[i2]) + Float64(dy2 - cy) * Float64(fy[i2]) + Float64(dz2 - cz) * Float64(fz[i2]) +
                  Float64(dx3 - cx) * Float64(fx[i3]) + Float64(dy3 - cy) * Float64(fy[i3]) + Float64(dz3 - cz) * Float64(fz[i3])
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_star_cluster_kernel!(buf, r, f, topo, invm, geom)
    rx, ry, rz = r; fx, fy, fz = f
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    sL = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        L = Definitions.box_lengths(geom, Val(3))
        Ld = tid == Int32(0) ? Float64(L[1]) : (tid == Int32(1) ? Float64(L[2]) : Float64(L[3]))
        sL[tid + Int32(1)] = Ld
        sL[tid + Int32(4)] = inv(Ld)
    end
    sync_threads()
    @inbounds begin
        L64 = (sL[1], sL[2], sL[3])
        invL64 = (sL[4], sL[5], sL[6])
    end
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(c_idx)
        @inbounds begin
            ic = c_idx[i]; k = k_bonds[i]
            mc = 1.0 / inv_mc[i]
            rc = CC._load3(rx, ry, rz, ic)
            fc = CC._load3(fx, fy, fz, ic)
            mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

            j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
            x1 = CC._mic3_inv(CC._load3(rx, ry, rz, j1) - rc, L64, invL64)
            mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

            j2 = ic; x2 = x1
            if k >= Int32(2)
                j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
                x2 = CC._mic3_inv(CC._load3(rx, ry, rz, j2) - rc, L64, invL64)
                mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
            end
            j3 = ic; x3 = x1
            if k >= Int32(3)
                j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
                x3 = CC._mic3_inv(CC._load3(rx, ry, rz, j3) - rc, L64, invL64)
                mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
            end
            j4 = ic; x4 = x1
            if k >= Int32(4)
                j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
                x4 = CC._mic3_inv(CC._load3(rx, ry, rz, j4) - rc, L64, invL64)
                mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
            end
            inv_mtot = inv(mtot)
            com = CC.SVector{3,Float64}(cx * inv_mtot, cy * inv_mtot, cz * inv_mtot)
            acc = CC._dot3(-com, fc) + CC._dot3(x1 - com, CC._load3(fx, fy, fz, j1))
            k >= Int32(2) && (acc += CC._dot3(x2 - com, CC._load3(fx, fy, fz, j2)))
            k >= Int32(3) && (acc += CC._dot3(x3 - com, CC._load3(fx, fy, fz, j3)))
            k >= Int32(4) && (acc += CC._dot3(x4 - com, CC._load3(fx, fy, fz, j4)))
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_general_cluster_kernel!(buf, r, f, gtopo, gbufs, geom)
    rx, ry, rz = r; fx, fy, fz = f
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    L = @inbounds Definitions.box_lengths(geom, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if g <= length(atom_off)
        @inbounds begin
            a0 = Int(atom_off[g]); na = Int(atom_len[g])
            ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
            mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
            for k in 2:na
                p = Int(parent[a0 + k])
                jk = atoms[a0 + k]; jp = atoms[a0 + p]
                xk = ox[a0 + p] + CC._mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
                yk = oy[a0 + p] + CC._mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
                zk = oz[a0 + p] + CC._mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
                ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
                mk = 1.0 / inv_mass[a0 + k]
                mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
            end
            cx /= mtot; cy /= mtot; cz /= mtot
            for k in 1:na
                j = atoms[a0 + k]
                acc += (ox[a0 + k] - cx) * Float64(fx[j]) +
                       (oy[a0 + k] - cy) * Float64(fy[j]) +
                       (oz[a0 + k] - cz) * Float64(fz[j])
            end
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_trace_kernel!(buf, vtr)
    @inbounds begin buf[_BARO_W] = vtr[1]; vtr[1] = 0.0 end
    return nothing
end

function _baro_zero_vtr_kernel!(vtr)
    @inbounds vtr[1] = 0.0
    return nothing
end

function _baro_vbond_rows_kernel!(buf, fx, N::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w = 0.0
    @inbounds begin
        vb = _find(fx, Val(:vbond))
        if vb !== nothing && i <= N
            w = Float64(vb.vbond[i, 1]) + Float64(vb.vbond[i, 2]) + Float64(vb.vbond[i, 3])
        end
    end
    w = _block_sum(w)
    threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] += w
    return nothing
end

# ---- 2. isotropic C-rescale molecular scaling & reference invalidation kernels -------
function _baro_scale_free_kernel!(rx, ry, rz, in_water, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        (in_water !== nothing && in_water[i]) && return nothing
        sx64 = buf[_BARO_SX]; sy64 = buf[_BARO_SY]; sz64 = buf[_BARO_SZ]
        (sx64 == 1.0 && sy64 == 1.0 && sz64 == 1.0) && return nothing
        L = Definitions.box_lengths(geom, Val(3))
        x = rx[i] * T(sx64); y = ry[i] * T(sy64); z = rz[i] * T(sz64)
        rx[i] = WRAP ? _wrap(x, L[1]) : x
        ry[i] = WRAP ? _wrap(y, L[2]) : y
        rz[i] = WRAP ? _wrap(z, L[3]) : z
    end
    return nothing
end

function _baro_scale_water_kernel!(rx, ry, rz, atoms, water_f23, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    sc = CuStaticSharedArray(T, 18)
    @inbounds if threadIdx().x == Int32(1)
        sx64 = buf[_BARO_SX]; sy64 = buf[_BARO_SY]; sz64 = buf[_BARO_SZ]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = T(L[1]); Ly = T(L[2]); Lz = T(L[3])
        Lox64 = buf[_BARO_LOLD]; Loy64 = buf[_BARO_LOLD + 1]; Loz64 = buf[_BARO_LOLD + 2]
        Lox = T(Lox64); Loy = T(Loy64); Loz = T(Loz64)
        sc[1] = T(sx64 - 1.0); sc[2] = T(sy64 - 1.0); sc[3] = T(sz64 - 1.0)
        sc[4] = Lox; sc[5] = Loy; sc[6] = Loz
        sc[7] = Lx;  sc[8] = Ly;  sc[9] = Lz
        sc[10] = T(Float64(Lx) - Lox64); sc[11] = T(Float64(Ly) - Loy64); sc[12] = T(Float64(Lz) - Loz64)
        sc[13] = one(T) / Lox; sc[14] = one(T) / Loy; sc[15] = one(T) / Loz
        sc[16] = one(T) / Lx;  sc[17] = one(T) / Ly;  sc[18] = one(T) / Lz
    end
    sync_threads()
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        dsx = sc[1]; dsy = sc[2]; dsz = sc[3]
        (dsx == zero(T) && dsy == zero(T) && dsz == zero(T)) && return nothing
        ids = atoms[i]; f2r, f3r = water_f23[i]; f2 = T(f2r); f3 = T(f3r)
        i1 = ids[1]; i2 = ids[2]; i3 = ids[3]

        # X
        x1 = rx[i1]; x2 = rx[i2]; x3 = rx[i3]
        if WRAP
            Lold = sc[4]; Ln = sc[7]; dL = sc[10]; inv_o = sc[13]; inv_n = sc[16]
            img2 = round((x1 - x2) * inv_o); img3 = round((x1 - x3) * inv_o)
            dx2 = muladd(img2, Lold, x2 - x1); dx3 = muladd(img3, Lold, x3 - x1)
            sh = dsx * muladd(f2, dx2, muladd(f3, dx3, x1))
            rx[i1] = _mc_wrap_T_fast(x1 + sh, Ln, inv_n)
            rx[i2] = _mc_wrap_T_fast(x2 + muladd(-img2, dL, sh), Ln, inv_n)
            rx[i3] = _mc_wrap_T_fast(x3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = dsx * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            rx[i1] = x1 + sh; rx[i2] = x2 + sh; rx[i3] = x3 + sh
        end

        # Y
        y1 = ry[i1]; y2 = ry[i2]; y3 = ry[i3]
        if WRAP
            Lold = sc[5]; Ln = sc[8]; dL = sc[11]; inv_o = sc[14]; inv_n = sc[17]
            img2 = round((y1 - y2) * inv_o); img3 = round((y1 - y3) * inv_o)
            dy2 = muladd(img2, Lold, y2 - y1); dy3 = muladd(img3, Lold, y3 - y1)
            sh = dsy * muladd(f2, dy2, muladd(f3, dy3, y1))
            ry[i1] = _mc_wrap_T_fast(y1 + sh, Ln, inv_n)
            ry[i2] = _mc_wrap_T_fast(y2 + muladd(-img2, dL, sh), Ln, inv_n)
            ry[i3] = _mc_wrap_T_fast(y3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = dsy * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            ry[i1] = y1 + sh; ry[i2] = y2 + sh; ry[i3] = y3 + sh
        end

        # Z
        z1 = rz[i1]; z2 = rz[i2]; z3 = rz[i3]
        if WRAP
            Lold = sc[6]; Ln = sc[9]; dL = sc[12]; inv_o = sc[15]; inv_n = sc[18]
            img2 = round((z1 - z2) * inv_o); img3 = round((z1 - z3) * inv_o)
            dz2 = muladd(img2, Lold, z2 - z1); dz3 = muladd(img3, Lold, z3 - z1)
            sh = dsz * muladd(f2, dz2, muladd(f3, dz3, z1))
            rz[i1] = _mc_wrap_T_fast(z1 + sh, Ln, inv_n)
            rz[i2] = _mc_wrap_T_fast(z2 + muladd(-img2, dL, sh), Ln, inv_n)
            rz[i3] = _mc_wrap_T_fast(z3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = dsz * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            rz[i1] = z1 + sh; rz[i2] = z2 + sh; rz[i3] = z3 + sh
        end
    end
    return nothing
end

function _baro_scale_star_cluster_kernel!(r, topo, invm, buf, geom, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    T = eltype(rx)
    sL = CuStaticSharedArray(Float64, 15)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        L = Definitions.box_lengths(geom, Val(3))
        Ln = tid == Int32(0) ? Float64(L[1]) : (tid == Int32(1) ? Float64(L[2]) : Float64(L[3]))
        Lo = buf[_BARO_LOLD + tid]
        sd = buf[_BARO_SX + tid]
        sL[tid + Int32(1)] = Ln
        sL[tid + Int32(4)] = inv(Ln)
        sL[tid + Int32(7)] = Lo
        sL[tid + Int32(10)] = inv(Lo)
        sL[tid + Int32(13)] = sd - 1.0
    end
    sync_threads()
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        dsx = sL[13]; dsy = sL[14]; dsz = sL[15]
        (dsx == 0.0 && dsy == 0.0 && dsz == 0.0) && return nothing
        Lnew = (sL[1], sL[2], sL[3])
        invLn = (sL[4], sL[5], sL[6])
        Lold = (sL[7], sL[8], sL[9])
        invLo = (sL[10], sL[11], sL[12])
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = CC._load3(rx, ry, rz, ic)
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        r1 = CC._load3(rx, ry, rz, j1)
        x1 = WRAP ? CC._mic3_inv(r1 - rc, Lold, invLo) : (r1 - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

        j2 = ic; x2 = x1
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            r2 = CC._load3(rx, ry, rz, j2)
            x2 = WRAP ? CC._mic3_inv(r2 - rc, Lold, invLo) : (r2 - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        j3 = ic; x3 = x1
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            r3 = CC._load3(rx, ry, rz, j3)
            x3 = WRAP ? CC._mic3_inv(r3 - rc, Lold, invLo) : (r3 - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        j4 = ic; x4 = x1
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            r4 = CC._load3(rx, ry, rz, j4)
            x4 = WRAP ? CC._mic3_inv(r4 - rc, Lold, invLo) : (r4 - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end

        inv_mtot = inv(mtot)
        com = rc + CC.SVector{3,Float64}(cx * inv_mtot, cy * inv_mtot, cz * inv_mtot)
        d = CC.SVector{3,Float64}(dsx * com[1], dsy * com[2], dsz * com[3])
        pc = WRAP ? CC._mic3_inv(rc + d, Lnew, invLn) : (rc + d)
        rx[ic] = T(pc[1]); ry[ic] = T(pc[2]); rz[ic] = T(pc[3])
        p1 = WRAP ? CC._mic3_inv(rc + x1 + d, Lnew, invLn) : (rc + x1 + d)
        rx[j1] = T(p1[1]); ry[j1] = T(p1[2]); rz[j1] = T(p1[3])
        if k >= Int32(2)
            p2 = WRAP ? CC._mic3_inv(rc + x2 + d, Lnew, invLn) : (rc + x2 + d)
            rx[j2] = T(p2[1]); ry[j2] = T(p2[2]); rz[j2] = T(p2[3])
        end
        if k >= Int32(3)
            p3 = WRAP ? CC._mic3_inv(rc + x3 + d, Lnew, invLn) : (rc + x3 + d)
            rx[j3] = T(p3[1]); ry[j3] = T(p3[2]); rz[j3] = T(p3[3])
        end
        if k >= Int32(4)
            p4 = WRAP ? CC._mic3_inv(rc + x4 + d, Lnew, invLn) : (rc + x4 + d)
            rx[j4] = T(p4[1]); ry[j4] = T(p4[2]); rz[j4] = T(p4[3])
        end
    end
    return nothing
end

function _baro_scale_general_cluster_kernel!(r, gtopo, gbufs, buf, geom, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    T = eltype(rx)
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        sx = buf[_BARO_SX]; sy = buf[_BARO_SY]; sz = buf[_BARO_SZ]
        (sx == 1.0 && sy == 1.0 && sz == 1.0) && return nothing
        L = Definitions.box_lengths(geom, Val(3))
        Lnew = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
        Lold = (buf[_BARO_LOLD], buf[_BARO_LOLD + 1], buf[_BARO_LOLD + 2])
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0 = CC._load3(rx, ry, rz, j0)
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp])
            dy = Float64(ry[jk]) - Float64(ry[jp])
            dz = Float64(rz[jk]) - Float64(rz[jp])
            xk = ox[a0 + p] + (WRAP ? CC._mic64(dx, Lold[1]) : dx)
            yk = oy[a0 + p] + (WRAP ? CC._mic64(dy, Lold[2]) : dy)
            zk = oz[a0 + p] + (WRAP ? CC._mic64(dz, Lold[3]) : dz)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        com_x = r0[1] + cx / mtot; com_y = r0[2] + cy / mtot; com_z = r0[3] + cz / mtot
        dx_s = (sx - 1.0) * com_x; dy_s = (sy - 1.0) * com_y; dz_s = (sz - 1.0) * com_z
        for k in 1:na
            j = atoms[a0 + k]
            px = r0[1] + ox[a0 + k] + dx_s
            py = r0[2] + oy[a0 + k] + dy_s
            pz = r0[3] + oz[a0 + k] + dz_s
            rx[j] = T(WRAP ? CC._wrap_coord64(px, Lnew[1]) : px)
            ry[j] = T(WRAP ? CC._wrap_coord64(py, Lnew[2]) : py)
            rz[j] = T(WRAP ? CC._wrap_coord64(pz, Lnew[3]) : pz)
        end
    end
    return nothing
end

# After a cell change (any realized axis scale ≠ 1): references a quarter box from the scaled positions,
# so the next displacement check exceeds any half skin (list radius < L/2) and requests a rebuild.
function _baro_invalidate_refs_kernel!(refs, r, buf, geom)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        (buf[_BARO_SX] == 1.0 && buf[_BARO_SY] == 1.0 && buf[_BARO_SZ] == 1.0) && return nothing
        L = Definitions.box_lengths(geom, Val(3)); T = eltype(r[1])
        refs[1][i] = r[1][i] + T(0.25) * L[1]
        refs[2][i] = r[2][i] + T(0.25) * L[2]
        refs[3][i] = r[3][i] + T(0.25) * L[3]
    end
    return nothing
end

include("BarostatFusedKernels.jl")
