# Included in ParticleDynamics.DeviceEngine. Device Monte Carlo barostat
# molecular COM coordinate scaling kernels: free atoms, rigid waters, small
# bonded molecules (<=64 atoms), large molecules (>64 atoms) via parallel
# 3-axis native-T Euler-tour SMEM scan (<=4096 atoms) and level-synchronous
# BFS fallback (>4096 atoms).

# Molecular COM scaling kernels (native-T with full-precision delta ds = T(s - 1.0) and dL = T(Lnew - Lold))
function _mc_scale_free_kernel!(rx, ry, rz, free_idx, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(free_idx) && return nothing
    @inbounds begin
        i = free_idx[t]
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        L = Definitions.box_lengths(geom, Val(3))
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        x = muladd(xi, dsx, xi); y = muladd(yi, dsy, yi); z = muladd(zi, dsz, zi)
        if WRAP
            rx[i] = _mc_wrap_T_fast(x, L[1], one(T) / L[1])
            ry[i] = _mc_wrap_T_fast(y, L[2], one(T) / L[2])
            rz[i] = _mc_wrap_T_fast(z, L[3], one(T) / L[3])
        else
            rx[i] = x; ry[i] = y; rz[i] = z
        end
    end
    return nothing
end

@inline function _mc_load_water_scale_consts!(sc, buf, geom, ::Type{T}) where {T}
    @inbounds if threadIdx().x == Int32(1)
        sc[1] = T(buf[_MC_SX] - 1.0); sc[2] = T(buf[_MC_SY] - 1.0); sc[3] = T(buf[_MC_SZ] - 1.0)
        Lox64 = buf[_MC_BOX_SAVE]; Loy64 = buf[_MC_BOX_SAVE + Int32(1)]; Loz64 = buf[_MC_BOX_SAVE + Int32(2)]
        Lox = T(Lox64); Loy = T(Loy64); Loz = T(Loz64)
        L = Definitions.box_lengths(geom, Val(3))
        Lx = L[1]; Ly = L[2]; Lz = L[3]
        sc[4] = Lox; sc[5] = Loy; sc[6] = Loz
        sc[7] = Lx;  sc[8] = Ly;  sc[9] = Lz
        sc[10] = T(Float64(Lx) - Lox64); sc[11] = T(Float64(Ly) - Loy64); sc[12] = T(Float64(Lz) - Loz64)
        sc[13] = one(T) / Lox; sc[14] = one(T) / Loy; sc[15] = one(T) / Loz
        sc[16] = one(T) / Lx;  sc[17] = one(T) / Ly;  sc[18] = one(T) / Lz
    end
    sync_threads()
    return nothing
end

@inline function _mc_scale_water_body!(rx, ry, rz, i1::Int32, i2::Int32, i3::Int32,
                                       f2::T, f3::T, sc, ::Val{WRAP}) where {T,WRAP}
    @inbounds begin
        # X
        x1 = rx[i1]; x2 = rx[i2]; x3 = rx[i3]
        if WRAP
            ds = sc[1]; Lold = sc[4]; Ln = sc[7]; dL = sc[10]; inv_o = sc[13]; inv_n = sc[16]
            img2 = round((x1 - x2) * inv_o); img3 = round((x1 - x3) * inv_o)
            dx2 = muladd(img2, Lold, x2 - x1); dx3 = muladd(img3, Lold, x3 - x1)
            sh = ds * muladd(f2, dx2, muladd(f3, dx3, x1))
            rx[i1] = _mc_wrap_T_fast(x1 + sh, Ln, inv_n)
            rx[i2] = _mc_wrap_T_fast(x2 + muladd(-img2, dL, sh), Ln, inv_n)
            rx[i3] = _mc_wrap_T_fast(x3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[1] * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            rx[i1] = x1 + sh; rx[i2] = x2 + sh; rx[i3] = x3 + sh
        end
        # Y
        y1 = ry[i1]; y2 = ry[i2]; y3 = ry[i3]
        if WRAP
            ds = sc[2]; Lold = sc[5]; Ln = sc[8]; dL = sc[11]; inv_o = sc[14]; inv_n = sc[17]
            img2 = round((y1 - y2) * inv_o); img3 = round((y1 - y3) * inv_o)
            dy2 = muladd(img2, Lold, y2 - y1); dy3 = muladd(img3, Lold, y3 - y1)
            sh = ds * muladd(f2, dy2, muladd(f3, dy3, y1))
            ry[i1] = _mc_wrap_T_fast(y1 + sh, Ln, inv_n)
            ry[i2] = _mc_wrap_T_fast(y2 + muladd(-img2, dL, sh), Ln, inv_n)
            ry[i3] = _mc_wrap_T_fast(y3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[2] * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            ry[i1] = y1 + sh; ry[i2] = y2 + sh; ry[i3] = y3 + sh
        end
        # Z
        z1 = rz[i1]; z2 = rz[i2]; z3 = rz[i3]
        if WRAP
            ds = sc[3]; Lold = sc[6]; Ln = sc[9]; dL = sc[12]; inv_o = sc[15]; inv_n = sc[18]
            img2 = round((z1 - z2) * inv_o); img3 = round((z1 - z3) * inv_o)
            dz2 = muladd(img2, Lold, z2 - z1); dz3 = muladd(img3, Lold, z3 - z1)
            sh = ds * muladd(f2, dz2, muladd(f3, dz3, z1))
            rz[i1] = _mc_wrap_T_fast(z1 + sh, Ln, inv_n)
            rz[i2] = _mc_wrap_T_fast(z2 + muladd(-img2, dL, sh), Ln, inv_n)
            rz[i3] = _mc_wrap_T_fast(z3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[3] * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            rz[i1] = z1 + sh; rz[i2] = z2 + sh; rz[i3] = z3 + sh
        end
    end
    return nothing
end

function _mc_scale_water_fast_kernel!(rx, ry, rz, atoms, water_f23, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    sc = CuStaticSharedArray(T, 18)
    _mc_load_water_scale_consts!(sc, buf, geom, T)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ids = atoms[i]; f2, f3 = water_f23[i]
        _mc_scale_water_body!(rx, ry, rz, ids[1], ids[2], ids[3], f2, f3, sc, Val(WRAP))
    end
    return nothing
end

function _mc_scale_bonded_mol_kernel!(rx, ry, rz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    nmol = length(mol_off) - Int32(1)
    m > nmol && return nothing
    @inbounds begin
        s0 = mol_off[m]; s1 = mol_off[m + Int32(1)] - Int32(1)
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        Lold_x = T(buf[_MC_BOX_SAVE]); Lold_y = T(buf[_MC_BOX_SAVE + Int32(1)]); Lold_z = T(buf[_MC_BOX_SAVE + Int32(2)])
        L = Definitions.box_lengths(geom, Val(3))
        inv_ox = one(T) / Lold_x; inv_oy = one(T) / Lold_y; inv_oz = one(T) / Lold_z
        inv_nx = one(T) / L[1];   inv_ny = one(T) / L[2];   inv_nz = one(T) / L[3]

        # Pass 1: BFS unwrap along spanning tree in Lold and accumulate mass-weighted COM in T
        M = zero(T); cx = zero(T); cy = zero(T); cz = zero(T)
        for k in s0:s1
            idx = mol_atoms[k]
            p = mol_parent[k]
            xk = rx[idx]; yk = ry[idx]; zk = rz[idx]
            if WRAP && p > Int32(0)
                px = wx[p]; py = wy[p]; pz = wz[p]
                xk = px + _mc_min_image_T(xk - px, Lold_x, inv_ox)
                yk = py + _mc_min_image_T(yk - py, Lold_y, inv_oy)
                zk = pz + _mc_min_image_T(zk - pz, Lold_z, inv_oz)
            end
            wx[k] = xk; wy[k] = yk; wz[k] = zk
            mk = mol_mass[k]
            M += mk; cx = muladd(mk, xk, cx); cy = muladd(mk, yk, cy); cz = muladd(mk, zk, cz)
        end
        invM = one(T) / M
        shx = dsx * (cx * invM)
        shy = dsy * (cy * invM)
        shz = dsz * (cz * invM)

        # Pass 2: rigid translation of every atom in molecule, then wrap into Lnew
        for k in s0:s1
            idx = mol_atoms[k]
            px = wx[k] + shx; py = wy[k] + shy; pz = wz[k] + shz
            if WRAP
                rx[idx] = _mc_wrap_T_fast(px, L[1], inv_nx)
                ry[idx] = _mc_wrap_T_fast(py, L[2], inv_ny)
                rz[idx] = _mc_wrap_T_fast(pz, L[3], inv_nz)
            else
                rx[idx] = px; ry[idx] = py; rz[idx] = pz
            end
        end
    end
    return nothing
end

# Parallel level-synchronous BFS molecular scaling (1 block of 256 threads per large molecule)
function _mc_scale_large_mol_kernel!(rx, ry, rz, lmol_atom_off, lmol_lvl_ptr, lmol_lvl_off,
                                     lmol_atoms, lmol_parent, lmol_mass,
                                     wx, wy, wz, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = blockIdx().x
    tid = threadIdx().x
    s_inv = CuStaticSharedArray(Float64, 6)
    s_sh  = CuStaticSharedArray(Float64, 3)
    L = @inbounds Definitions.box_lengths(geom, Val(3))
    @inbounds begin
        Lold_x = buf[_MC_BOX_SAVE]; Lold_y = buf[_MC_BOX_SAVE + Int32(1)]; Lold_z = buf[_MC_BOX_SAVE + Int32(2)]
        if tid == Int32(1)
            s_inv[1] = inv(Lold_x)
        elseif tid == Int32(2)
            s_inv[2] = inv(Lold_y)
        elseif tid == Int32(3)
            s_inv[3] = inv(Lold_z)
        elseif tid == Int32(4)
            s_inv[4] = inv(Float64(L[1]))
        elseif tid == Int32(5)
            s_inv[5] = inv(Float64(L[2]))
        elseif tid == Int32(6)
            s_inv[6] = inv(Float64(L[3]))
        end
        sync_threads()
        inv_ox = s_inv[1]; inv_oy = s_inv[2]; inv_oz = s_inv[3]
        inv_nx = s_inv[4]; inv_ny = s_inv[5]; inv_nz = s_inv[6]

        l0 = lmol_lvl_ptr[m]; l1 = lmol_lvl_ptr[m + Int32(1)] - Int32(1)
        M_acc = 0.0; cx_acc = 0.0; cy_acc = 0.0; cz_acc = 0.0
        for lvl in l0:(l1 - Int32(1))
            a0 = lmol_lvl_off[lvl]; a1 = lmol_lvl_off[lvl + Int32(1)] - Int32(1)
            k = a0 + tid - Int32(1)
            while k <= a1
                idx = lmol_atoms[k]
                p = lmol_parent[k]
                xk = Float64(rx[idx]); yk = Float64(ry[idx]); zk = Float64(rz[idx])
                if WRAP && p > Int32(0)
                    px = wx[p]; py = wy[p]; pz = wz[p]
                    xk = px + _mc_min_image_inv(xk - px, Lold_x, inv_ox)
                    yk = py + _mc_min_image_inv(yk - py, Lold_y, inv_oy)
                    zk = pz + _mc_min_image_inv(zk - pz, Lold_z, inv_oz)
                end
                wx[k] = xk; wy[k] = yk; wz[k] = zk
                mk = lmol_mass[k]
                M_acc += mk; cx_acc += mk * xk; cy_acc += mk * yk; cz_acc += mk * zk
                k += blockDim().x
            end
            sync_threads()
        end
        M_tot  = _block_sum(M_acc)
        cx_tot = _block_sum(cx_acc)
        cy_tot = _block_sum(cy_acc)
        cz_tot = _block_sum(cz_acc)
        if tid == Int32(1)
            invM = inv(M_tot)
            s_sh[1] = (buf[_MC_SX] - 1.0) * (cx_tot * invM)
            s_sh[2] = (buf[_MC_SY] - 1.0) * (cy_tot * invM)
            s_sh[3] = (buf[_MC_SZ] - 1.0) * (cz_tot * invM)
        end
        sync_threads()
        shx = s_sh[1]; shy = s_sh[2]; shz = s_sh[3]

        s0 = lmol_atom_off[m]; s1 = lmol_atom_off[m + Int32(1)] - Int32(1)
        k = s0 + tid - Int32(1)
        while k <= s1
            idx = lmol_atoms[k]
            px = wx[k] + shx; py = wy[k] + shy; pz = wz[k] + shz
            if WRAP
                rx[idx] = _mc_wrap_T_inv(T, px, L[1], inv_nx)
                ry[idx] = _mc_wrap_T_inv(T, py, L[2], inv_ny)
                rz[idx] = _mc_wrap_T_inv(T, pz, L[3], inv_nz)
            else
                rx[idx] = T(px); ry[idx] = T(py); rz[idx] = T(pz)
            end
            k += blockDim().x
        end
    end
    return nothing
end

const _MC_EULER_SMEM_CAP = 20480  # handles molecules up to 10,241 atoms in 40 KB Int16 SMEM (fits 48 KB on all GPUs)

@inline function _mc_euler_scale_body!(rx, ry, rz, tptr, tbase::Int32,
                                       lmol_atom_off, lmol_atoms, lmol_patom,
                                       lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                       buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = blockIdx().x
    ax = blockIdx().y
    tid = threadIdx().x
    lane = ((tid - Int32(1)) & Int32(31)) + Int32(1)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    s_warp  = CuStaticSharedArray(Int32, 32)
    s_c     = CuStaticSharedArray(T, 6)
    s_sh    = CuStaticSharedArray(T, 1)
    s_cross = CuStaticSharedArray(Int32, 1)
    @inbounds begin
        cptr = ax == Int32(1) ? pointer(rx) : (ax == Int32(2) ? pointer(ry) : pointer(rz))
        if tid == Int32(1)
            L = Definitions.box_lengths(geom, Val(3))
            L_new = ax == Int32(1) ? L[1] : (ax == Int32(2) ? L[2] : L[3])
            L_old64 = ax == Int32(1) ? buf[_MC_BOX_SAVE] :
                      (ax == Int32(2) ? buf[_MC_BOX_SAVE + Int32(1)] : buf[_MC_BOX_SAVE + Int32(2)])
            scale64 = ax == Int32(1) ? buf[_MC_SX] : (ax == Int32(2) ? buf[_MC_SY] : buf[_MC_SZ])
            L_old = T(L_old64)
            s_c[1] = L_old
            s_c[2] = one(T) / L_old
            s_c[3] = L_new
            s_c[4] = one(T) / L_new
            s_c[5] = T(scale64 - 1.0)
            s_c[6] = T(Float64(L_new) - L_old64)
            s_cross[1] = Int32(0)
        end
        sync_threads()
        L_old = s_c[1]; inv_old = s_c[2]; L_new = s_c[3]; inv_new = s_c[4]; ds = s_c[5]; dL = s_c[6]

        s0 = lmol_atom_off[m]; s1 = lmol_atom_off[m + Int32(1)] - Int32(1)
        tour_len = lmol_tour_len[m]
        r_root = unsafe_load(cptr, lmol_atoms[s0])

        any_cross = false
        if WRAP && tour_len > Int32(0)
            local_cross = false
            k = s0 + tid - Int32(1)
            while k <= s1
                pa = lmol_patom[k]
                if pa > Int32(0)
                    a = lmol_atoms[k]
                    e = unsafe_trunc(Int16, round((unsafe_load(cptr, pa) - unsafe_load(cptr, a)) * inv_old))
                    unsafe_store!(tptr, e, tbase + lmol_in[k])
                    unsafe_store!(tptr, -e, tbase + lmol_out[k])
                    local_cross |= (e != Int16(0))
                end
                k += blockDim().x
            end
            local_cross && (s_cross[1] = Int32(1))
            sync_threads()
            any_cross = s_cross[1] != Int32(0)

            if any_cross
                bd = blockDim().x
                chunk = (tour_len + bd - Int32(1)) >> unsafe_trunc(Int32, trailing_zeros(bd))
                c0 = (tid - Int32(1)) * chunk + Int32(1)
                c1 = min(tid * chunk, tour_len)
                acc = Int32(0)
                p = c0
                while p <= c1
                    acc += Int32(unsafe_load(tptr, tbase + p))
                    unsafe_store!(tptr, acc % Int16, tbase + p)
                    p += Int32(1)
                end
                val = acc
                for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                    up = CUDA.shfl_up_sync(0xffffffff, val, d)
                    lane > d && (val += up)
                end
                lane == Int32(32) && (s_warp[warp] = val)
                sync_threads()
                nwarps = (blockDim().x + Int32(31)) >> Int32(5)
                if warp == Int32(1)
                    wval = lane <= nwarps ? s_warp[lane] : Int32(0)
                    for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                        up = CUDA.shfl_up_sync(0xffffffff, wval, d)
                        lane > d && (wval += up)
                    end
                    lane <= nwarps && (s_warp[lane] = wval)
                end
                sync_threads()
                wpref = warp > Int32(1) ? s_warp[warp - Int32(1)] : Int32(0)
                pref = wpref + (val - acc)
                if pref != Int32(0)
                    p = c0
                    while p <= c1
                        unsafe_store!(tptr, (Int32(unsafe_load(tptr, tbase + p)) + pref) % Int16, tbase + p)
                        p += Int32(1)
                    end
                end
                sync_threads()
            end
        end

        c_acc = zero(T)
        k = s0 + tid - Int32(1)
        if any_cross
            while k <= s1
                a = lmol_atoms[k]
                img = lmol_in[k] > Int32(0) ? Int32(unsafe_load(tptr, tbase + lmol_in[k])) : Int32(0)
                uk_rel = muladd(L_old, T(img), unsafe_load(cptr, a)) - r_root
                c_acc = muladd(lmol_mass_T[k], uk_rel, c_acc)
                k += blockDim().x
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                c_acc = muladd(lmol_mass_T[k], unsafe_load(cptr, a) - r_root, c_acc)
                k += blockDim().x
            end
        end
        c_tot = _block_sum_T(c_acc)
        if tid == Int32(1)
            s_sh[1] = ds * muladd(c_tot, lmol_invM[m], r_root)
        end
        sync_threads()
        sh = s_sh[1]

        k = s0 + tid - Int32(1)
        if WRAP
            if any_cross
                while k <= s1
                    a = lmol_atoms[k]
                    img = lmol_in[k] > Int32(0) ? Int32(unsafe_load(tptr, tbase + lmol_in[k])) : Int32(0)
                    pk = unsafe_load(cptr, a) + muladd(-T(img), dL, sh)
                    unsafe_store!(cptr, _mc_wrap_T_fast(pk, L_new, inv_new), a)
                    k += blockDim().x
                end
            else
                while k <= s1
                    a = lmol_atoms[k]
                    unsafe_store!(cptr, _mc_wrap_T_fast(unsafe_load(cptr, a) + sh, L_new, inv_new), a)
                    k += blockDim().x
                end
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                unsafe_store!(cptr, unsafe_load(cptr, a) + sh, a)
                k += blockDim().x
            end
        end
    end
    return nothing
end

# Fast 3-axis parallel native-T Euler-tour molecular COM scaling (SMEM <= 10,241 atoms).
function _mc_scale_large_euler_fast_kernel!(rx, ry, rz, lmol_atom_off, lmol_atoms, lmol_patom,
                                            lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                            buf, geom, ::Val{WRAP}) where {WRAP}
    s_tour = CuStaticSharedArray(Int16, _MC_EULER_SMEM_CAP)
    return _mc_euler_scale_body!(rx, ry, rz, pointer(s_tour), Int32(0),
                                 lmol_atom_off, lmol_atoms, lmol_patom,
                                 lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                 buf, geom, Val(WRAP))
end

# Unlimited-size 3-axis parallel Euler-tour fallback (>10,241 atoms), reusing `lwhole_x/y/z`
# reinterpreted as `Int16` (`4 * total_large_atoms >= 2 * total_large_atoms`, zero extra VRAM).
function _mc_scale_large_euler_global_kernel!(rx, ry, rz, lmol_atom_off, lmol_atoms, lmol_patom,
                                              lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                              tour_x, tour_y, tour_z, buf, geom, ::Val{WRAP}) where {WRAP}
    ax = blockIdx().y
    tptr = ax == Int32(1) ? pointer(tour_x) : (ax == Int32(2) ? pointer(tour_y) : pointer(tour_z))
    tbase = @inbounds (lmol_atom_off[blockIdx().x] - Int32(1)) << Int32(1)
    return _mc_euler_scale_body!(rx, ry, rz, tptr, tbase,
                                 lmol_atom_off, lmol_atoms, lmol_patom,
                                 lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                 buf, geom, Val(WRAP))
end

function _launch_mc_scale_large!(coords, bar::DeviceMonteCarloBarostat, gbox, wrap; launch::Bool=true)
    nlarge = length(bar.lmol_atom_off) - 1
    nlarge > 0 || return nothing
    if bar.lmol_max_tour <= _MC_EULER_SMEM_CAP
        if launch
            @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_fast_kernel!(
                coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, gbox, wrap)
        else
            @cuda launch=false _mc_scale_large_euler_fast_kernel!(
                coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, gbox, wrap)
        end
    else
        tx = reinterpret(Int16, bar.lwhole_x)
        ty = reinterpret(Int16, bar.lwhole_y)
        tz = reinterpret(Int16, bar.lwhole_z)
        if launch
            @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_global_kernel!(
                coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                tx, ty, tz, bar.buf, gbox, wrap)
        else
            @cuda launch=false _mc_scale_large_euler_global_kernel!(
                coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                tx, ty, tz, bar.buf, gbox, wrap)
        end
    end
    return nothing
end

function _mc_scale_all!(run, bar::DeviceMonteCarloBarostat, geom)
    nfree = length(bar.free_idx)
    nbmol = length(bar.mol_off) - 1
    nlarge = length(bar.lmol_atom_off) - 1
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        if nfree > 0
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(
                coords..., bar.free_idx, bar.buf, geom, wrap)
        end
        if bar.waters !== nothing
            atoms = bar.waters[1]
            nw = length(atoms)
            nw > 0 && @cuda threads=128 blocks=cld(nw, 128) _mc_scale_water_fast_kernel!(
                coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
        end
        if nbmol > 0
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap)
        end
        nlarge > 0 && _launch_mc_scale_large!(coords, bar, geom, wrap; launch=true)
    end
    return nothing
end
