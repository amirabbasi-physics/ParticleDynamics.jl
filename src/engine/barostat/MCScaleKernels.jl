# Included in ParticleDynamics.DeviceEngine. Device Monte Carlo barostat
# molecular COM coordinate scaling kernels: free atoms, rigid waters, small
# bonded molecules (<=64 atoms), large molecules (>64 atoms) via parallel
# 3-axis native-T Euler-tour SMEM scan (<=4096 atoms) and level-synchronous
# BFS fallback (>4096 atoms).

# Molecular COM scaling kernels (native-T with full-precision delta ds = T(s - 1.0) and dL = T(Lnew - Lold))
@inline function _mc_scale_free_body!(drx, dry, drz, srx, sry, srz, free_idx, buf, geom,
                                      posq_cfg, ::Val{WRAP}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    T = eltype(drx)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(free_idx) && return nothing
    @inbounds begin
        i = free_idx[t]
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        L = Definitions.box_lengths(geom, Val(3))
        Lx = T(L[1]); Ly = T(L[2]); Lz = T(L[3])
        iLx = one(T) / Lx; iLy = one(T) / Ly; iLz = one(T) / Lz
        xi = srx[i]; yi = sry[i]; zi = srz[i]
        x = muladd(xi, dsx, xi); y = muladd(yi, dsy, yi); z = muladd(zi, dsz, zi)
        xn = WRAP ? _mc_wrap_T_fast(x, Lx, iLx) : x
        yn = WRAP ? _mc_wrap_T_fast(y, Ly, iLy) : y
        zn = WRAP ? _mc_wrap_T_fast(z, Lz, iLz) : z
        drx[i] = xn; dry[i] = yn; drz[i] = zn
        if PACK_POSQ
            _rw_pack_posq!(posq_cfg, i, Float32(xn), Float32(yn), Float32(zn),
                           Float32(Lx), Float32(Ly), Float32(Lz),
                           Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
        end
    end
    return nothing
end

function _mc_scale_free_kernel!(rx, ry, rz, free_idx, buf, geom, vw::Val{WRAP}) where {WRAP}
    return _mc_scale_free_body!(rx, ry, rz, rx, ry, rz, free_idx, buf, geom, nothing, vw, Val(false), Val(false))
end

function _mc_scale_free_oop_pack_kernel!(drx, dry, drz, srx, sry, srz, free_idx, buf, geom,
                                         posq_cfg, vw::Val{WRAP}, vp::Val{PACK_POSQ}, vc::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    return _mc_scale_free_body!(drx, dry, drz, srx, sry, srz, free_idx, buf, geom, posq_cfg, vw, vp, vc)
end

@inline function _mc_load_water_scale_consts!(sc, buf, geom, ::Type{T}) where {T}
    @inbounds if threadIdx().x == Int32(1)
        sc[1] = T(buf[_MC_SX] - 1.0); sc[2] = T(buf[_MC_SY] - 1.0); sc[3] = T(buf[_MC_SZ] - 1.0)
        Lox64 = buf[_MC_BOX_SAVE]; Loy64 = buf[_MC_BOX_SAVE + Int32(1)]; Loz64 = buf[_MC_BOX_SAVE + Int32(2)]
        Lox = T(Lox64); Loy = T(Loy64); Loz = T(Loz64)
        L = Definitions.box_lengths(geom, Val(3))
        Lx = T(L[1]); Ly = T(L[2]); Lz = T(L[3])
        sc[4] = Lox; sc[5] = Loy; sc[6] = Loz
        sc[7] = Lx;  sc[8] = Ly;  sc[9] = Lz
        sc[10] = T(Float64(Lx) - Lox64); sc[11] = T(Float64(Ly) - Loy64); sc[12] = T(Float64(Lz) - Loz64)
        sc[13] = one(T) / Lox; sc[14] = one(T) / Loy; sc[15] = one(T) / Loz
        sc[16] = one(T) / Lx;  sc[17] = one(T) / Ly;  sc[18] = one(T) / Lz
    end
    sync_threads()
    return nothing
end

@inline function _mc_scale_water_body!(drx, dry, drz, srx, sry, srz, i1::Int32, i2::Int32, i3::Int32,
                                       f2::T, f3::T, sc, posq_cfg, ::Val{WRAP},
                                       ::Val{PACK_POSQ}, ::Val{CHARGED}) where {T,WRAP,PACK_POSQ,CHARGED}
    @inbounds begin
        # X
        x1 = srx[i1]; x2 = srx[i2]; x3 = srx[i3]
        if WRAP
            ds = sc[1]; Lold = sc[4]; Ln = sc[7]; dL = sc[10]; inv_o = sc[13]; inv_n = sc[16]
            img2 = round((x1 - x2) * inv_o); img3 = round((x1 - x3) * inv_o)
            dx2 = muladd(img2, Lold, x2 - x1); dx3 = muladd(img3, Lold, x3 - x1)
            sh = ds * muladd(f2, dx2, muladd(f3, dx3, x1))
            x1n = _mc_wrap_T_fast(x1 + sh, Ln, inv_n)
            x2n = _mc_wrap_T_fast(x2 + muladd(-img2, dL, sh), Ln, inv_n)
            x3n = _mc_wrap_T_fast(x3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[1] * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            x1n = x1 + sh; x2n = x2 + sh; x3n = x3 + sh
        end
        drx[i1] = x1n; drx[i2] = x2n; drx[i3] = x3n
        # Y
        y1 = sry[i1]; y2 = sry[i2]; y3 = sry[i3]
        if WRAP
            ds = sc[2]; Lold = sc[5]; Ln = sc[8]; dL = sc[11]; inv_o = sc[14]; inv_n = sc[17]
            img2 = round((y1 - y2) * inv_o); img3 = round((y1 - y3) * inv_o)
            dy2 = muladd(img2, Lold, y2 - y1); dy3 = muladd(img3, Lold, y3 - y1)
            sh = ds * muladd(f2, dy2, muladd(f3, dy3, y1))
            y1n = _mc_wrap_T_fast(y1 + sh, Ln, inv_n)
            y2n = _mc_wrap_T_fast(y2 + muladd(-img2, dL, sh), Ln, inv_n)
            y3n = _mc_wrap_T_fast(y3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[2] * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            y1n = y1 + sh; y2n = y2 + sh; y3n = y3 + sh
        end
        dry[i1] = y1n; dry[i2] = y2n; dry[i3] = y3n
        # Z
        z1 = srz[i1]; z2 = srz[i2]; z3 = srz[i3]
        if WRAP
            ds = sc[3]; Lold = sc[6]; Ln = sc[9]; dL = sc[12]; inv_o = sc[15]; inv_n = sc[18]
            img2 = round((z1 - z2) * inv_o); img3 = round((z1 - z3) * inv_o)
            dz2 = muladd(img2, Lold, z2 - z1); dz3 = muladd(img3, Lold, z3 - z1)
            sh = ds * muladd(f2, dz2, muladd(f3, dz3, z1))
            z1n = _mc_wrap_T_fast(z1 + sh, Ln, inv_n)
            z2n = _mc_wrap_T_fast(z2 + muladd(-img2, dL, sh), Ln, inv_n)
            z3n = _mc_wrap_T_fast(z3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[3] * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            z1n = z1 + sh; z2n = z2 + sh; z3n = z3 + sh
        end
        drz[i1] = z1n; drz[i2] = z2n; drz[i3] = z3n
        if PACK_POSQ
            Lx = Float32(sc[7]); Ly = Float32(sc[8]); Lz = Float32(sc[9])
            iLx = Float32(sc[16]); iLy = Float32(sc[17]); iLz = Float32(sc[18])
            _rw_pack_posq!(posq_cfg, i1, Float32(x1n), Float32(y1n), Float32(z1n), Lx, Ly, Lz, iLx, iLy, iLz, Val(true), Val(CHARGED))
            _rw_pack_posq!(posq_cfg, i2, Float32(x2n), Float32(y2n), Float32(z2n), Lx, Ly, Lz, iLx, iLy, iLz, Val(true), Val(CHARGED))
            _rw_pack_posq!(posq_cfg, i3, Float32(x3n), Float32(y3n), Float32(z3n), Lx, Ly, Lz, iLx, iLy, iLz, Val(true), Val(CHARGED))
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
        ids = atoms[i]; f2r, f3r = water_f23[i]
        _mc_scale_water_body!(rx, ry, rz, rx, ry, rz, ids[1], ids[2], ids[3], T(f2r), T(f3r), sc,
                              nothing, Val(WRAP), Val(false), Val(false))
    end
    return nothing
end

function _mc_scale_water_oop_pack_kernel!(drx, dry, drz, srx, sry, srz, atoms, water_f23, buf, geom,
                                          posq_cfg, ::Val{WRAP}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    T = eltype(drx)
    sc = CuStaticSharedArray(T, 18)
    _mc_load_water_scale_consts!(sc, buf, geom, T)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ids = atoms[i]; f2r, f3r = water_f23[i]
        _mc_scale_water_body!(drx, dry, drz, srx, sry, srz, ids[1], ids[2], ids[3], T(f2r), T(f3r), sc,
                              posq_cfg, Val(WRAP), Val(PACK_POSQ), Val(CHARGED))
    end
    return nothing
end

@inline function _mc_scale_bonded_mol_body!(drx, dry, drz, srx, sry, srz, mol_off, mol_atoms, mol_parent, mol_mass,
                                            wx, wy, wz, buf, geom, posq_cfg,
                                            ::Val{WRAP}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    T = eltype(drx)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    nmol = length(mol_off) - Int32(1)
    m > nmol && return nothing
    @inbounds begin
        s0 = mol_off[m]; s1 = mol_off[m + Int32(1)] - Int32(1)
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        Lold_x = T(buf[_MC_BOX_SAVE]); Lold_y = T(buf[_MC_BOX_SAVE + Int32(1)]); Lold_z = T(buf[_MC_BOX_SAVE + Int32(2)])
        L = Definitions.box_lengths(geom, Val(3))
        Ln1 = T(L[1]); Ln2 = T(L[2]); Ln3 = T(L[3])
        inv_ox = one(T) / Lold_x; inv_oy = one(T) / Lold_y; inv_oz = one(T) / Lold_z
        inv_nx = one(T) / Ln1;    inv_ny = one(T) / Ln2;    inv_nz = one(T) / Ln3

        # Pass 1: BFS unwrap along spanning tree in Lold (when WRAP) and accumulate mass-weighted COM in T
        M = zero(T); cx = zero(T); cy = zero(T); cz = zero(T)
        for k in s0:s1
            idx = mol_atoms[k]
            xk = srx[idx]; yk = sry[idx]; zk = srz[idx]
            if WRAP
                p = mol_parent[k]
                if p > Int32(0)
                    px = T(wx[p]); py = T(wy[p]); pz = T(wz[p])
                    xk = px + _mc_min_image_T(xk - px, Lold_x, inv_ox)
                    yk = py + _mc_min_image_T(yk - py, Lold_y, inv_oy)
                    zk = pz + _mc_min_image_T(zk - pz, Lold_z, inv_oz)
                end
                wx[k] = xk; wy[k] = yk; wz[k] = zk
            end
            mk = T(mol_mass[k])
            M += mk; cx = muladd(mk, xk, cx); cy = muladd(mk, yk, cy); cz = muladd(mk, zk, cz)
        end
        invM = one(T) / M
        shx = dsx * (cx * invM)
        shy = dsy * (cy * invM)
        shz = dsz * (cz * invM)

        # Pass 2: rigid translation of every atom in molecule, wrap into Lnew, and optional inline posq pack
        for k in s0:s1
            idx = mol_atoms[k]
            xn = WRAP ? _mc_wrap_T_fast(T(wx[k]) + shx, Ln1, inv_nx) : (srx[idx] + shx)
            yn = WRAP ? _mc_wrap_T_fast(T(wy[k]) + shy, Ln2, inv_ny) : (sry[idx] + shy)
            zn = WRAP ? _mc_wrap_T_fast(T(wz[k]) + shz, Ln3, inv_nz) : (srz[idx] + shz)
            drx[idx] = xn; dry[idx] = yn; drz[idx] = zn
            if PACK_POSQ
                _rw_pack_posq!(posq_cfg, idx, Float32(xn), Float32(yn), Float32(zn),
                               Float32(Ln1), Float32(Ln2), Float32(Ln3),
                               Float32(inv_nx), Float32(inv_ny), Float32(inv_nz), Val(true), Val(CHARGED))
            end
        end
    end
    return nothing
end

function _mc_scale_bonded_mol_kernel!(rx, ry, rz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, vw::Val{WRAP}) where {WRAP}
    return _mc_scale_bonded_mol_body!(rx, ry, rz, rx, ry, rz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, nothing, vw, Val(false), Val(false))
end

function _mc_scale_bonded_mol_oop_pack_kernel!(drx, dry, drz, srx, sry, srz, mol_off, mol_atoms, mol_parent, mol_mass,
                                               wx, wy, wz, buf, geom, posq_cfg,
                                               vw::Val{WRAP}, vp::Val{PACK_POSQ}, vc::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    return _mc_scale_bonded_mol_body!(drx, dry, drz, srx, sry, srz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, posq_cfg, vw, vp, vc)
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

@inline function _mc_warp_scan_up(val::Int32, lane::Int32)
    up = CUDA.shfl_up_sync(0xffffffff, val, UInt32(1));  lane > Int32(1)  && (val += up)
    up = CUDA.shfl_up_sync(0xffffffff, val, UInt32(2));  lane > Int32(2)  && (val += up)
    up = CUDA.shfl_up_sync(0xffffffff, val, UInt32(4));  lane > Int32(4)  && (val += up)
    up = CUDA.shfl_up_sync(0xffffffff, val, UInt32(8));  lane > Int32(8)  && (val += up)
    up = CUDA.shfl_up_sync(0xffffffff, val, UInt32(16)); lane > Int32(16) && (val += up)
    return val
end

@inline function _mc_euler_scale_body!(drx, dry, drz, srx, sry, srz, tptr, tbase::Int32,
                                       lmol_atom_off, lmol_atoms, lmol_patom,
                                       lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                       buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(drx)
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
        sptr = ax == Int32(1) ? pointer(srx) : (ax == Int32(2) ? pointer(sry) : pointer(srz))
        dptr = ax == Int32(1) ? pointer(drx) : (ax == Int32(2) ? pointer(dry) : pointer(drz))
        if tid == Int32(1)
            L = Definitions.box_lengths(geom, Val(3))
            L_new = T(ax == Int32(1) ? L[1] : (ax == Int32(2) ? L[2] : L[3]))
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
        r_root = unsafe_load(sptr, lmol_atoms[s0])

        any_cross = false
        if WRAP && tour_len > Int32(0)
            local_cross = false
            k = s0 + tid - Int32(1)
            while k <= s1
                pa = lmol_patom[k]
                if pa > Int32(0)
                    a = lmol_atoms[k]
                    e = unsafe_trunc(Int16, round((unsafe_load(sptr, pa) - unsafe_load(sptr, a)) * inv_old))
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
                val = _mc_warp_scan_up(acc, lane)
                lane == Int32(32) && (s_warp[warp] = val)
                sync_threads()
                nwarps = (blockDim().x + Int32(31)) >> Int32(5)
                if warp == Int32(1)
                    wval = lane <= nwarps ? s_warp[lane] : Int32(0)
                    wval = _mc_warp_scan_up(wval, lane)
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
                uk_rel = muladd(L_old, T(img), unsafe_load(sptr, a)) - r_root
                c_acc = muladd(T(lmol_mass_T[k]), uk_rel, c_acc)
                k += blockDim().x
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                c_acc = muladd(T(lmol_mass_T[k]), unsafe_load(sptr, a) - r_root, c_acc)
                k += blockDim().x
            end
        end
        c_tot = _block_sum_T(c_acc)
        if tid == Int32(1)
            s_sh[1] = ds * muladd(c_tot, T(lmol_invM[m]), r_root)
        end
        sync_threads()
        sh = s_sh[1]

        k = s0 + tid - Int32(1)
        if WRAP
            if any_cross
                while k <= s1
                    a = lmol_atoms[k]
                    img = lmol_in[k] > Int32(0) ? Int32(unsafe_load(tptr, tbase + lmol_in[k])) : Int32(0)
                    pk = unsafe_load(sptr, a) + muladd(-T(img), dL, sh)
                    unsafe_store!(dptr, _mc_wrap_T_fast(pk, L_new, inv_new), a)
                    k += blockDim().x
                end
            else
                while k <= s1
                    a = lmol_atoms[k]
                    unsafe_store!(dptr, _mc_wrap_T_fast(unsafe_load(sptr, a) + sh, L_new, inv_new), a)
                    k += blockDim().x
                end
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                unsafe_store!(dptr, unsafe_load(sptr, a) + sh, a)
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
    return _mc_euler_scale_body!(rx, ry, rz, rx, ry, rz, pointer(s_tour), Int32(0),
                                 lmol_atom_off, lmol_atoms, lmol_patom,
                                 lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                 buf, geom, Val(WRAP))
end

function _mc_scale_large_euler_fast_oop_kernel!(drx, dry, drz, srx, sry, srz,
                                                lmol_atom_off, lmol_atoms, lmol_patom,
                                                lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                                buf, geom, ::Val{WRAP}) where {WRAP}
    s_tour = CuStaticSharedArray(Int16, _MC_EULER_SMEM_CAP)
    return _mc_euler_scale_body!(drx, dry, drz, srx, sry, srz, pointer(s_tour), Int32(0),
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
    return _mc_euler_scale_body!(rx, ry, rz, rx, ry, rz, tptr, tbase,
                                 lmol_atom_off, lmol_atoms, lmol_patom,
                                 lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                 buf, geom, Val(WRAP))
end

function _mc_scale_large_euler_global_oop_kernel!(drx, dry, drz, srx, sry, srz,
                                                  lmol_atom_off, lmol_atoms, lmol_patom,
                                                  lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                                  tour_x, tour_y, tour_z, buf, geom, ::Val{WRAP}) where {WRAP}
    ax = blockIdx().y
    tptr = ax == Int32(1) ? pointer(tour_x) : (ax == Int32(2) ? pointer(tour_y) : pointer(tour_z))
    tbase = @inbounds (lmol_atom_off[blockIdx().x] - Int32(1)) << Int32(1)
    return _mc_euler_scale_body!(drx, dry, drz, srx, sry, srz, tptr, tbase,
                                 lmol_atom_off, lmol_atoms, lmol_patom,
                                 lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                 buf, geom, Val(WRAP))
end

function _mc_pack_lmol_posq_kernel!(posq_cfg, rx, ry, rz, lmol_atoms, geom, ::Val{CHARGED}) where {CHARGED}
    sbox = CuStaticSharedArray(Float32, 6)
    _rw_load_sbox_f32!(sbox, geom, threadIdx().x - Int32(1))
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(lmol_atoms) && return nothing
    @inbounds begin
        j = lmol_atoms[t]
        _rw_pack_posq!(posq_cfg, j, Float32(rx[j]), Float32(ry[j]), Float32(rz[j]),
                       sbox[1], sbox[2], sbox[3], sbox[4], sbox[5], sbox[6], Val(true), Val(CHARGED))
    end
    return nothing
end

function _launch_mc_scale_large_oop!(dst, src, bar::DeviceMonteCarloBarostat, gbox, wrap; launch::Bool=true)
    nlarge = length(bar.lmol_atom_off) - 1
    nlarge > 0 || return nothing
    if bar.lmol_max_tour <= _MC_EULER_SMEM_CAP
        if launch
            @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_fast_oop_kernel!(
                dst..., src..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, gbox, wrap)
        else
            @cuda launch=false _mc_scale_large_euler_fast_oop_kernel!(
                dst..., src..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, gbox, wrap)
        end
    else
        tx = reinterpret(Int16, bar.lwhole_x)
        ty = reinterpret(Int16, bar.lwhole_y)
        tz = reinterpret(Int16, bar.lwhole_z)
        if launch
            @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_global_oop_kernel!(
                dst..., src..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                tx, ty, tz, bar.buf, gbox, wrap)
        else
            @cuda launch=false _mc_scale_large_euler_global_oop_kernel!(
                dst..., src..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                tx, ty, tz, bar.buf, gbox, wrap)
        end
    end
    return nothing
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
