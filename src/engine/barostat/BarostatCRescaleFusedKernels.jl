# Included in ParticleDynamics.DeviceEngine (from BarostatFusedKernels.jl).
# ---- 3. Fused Block-Partitioned Orthorhombic NPT-CR Virial & Scale+Posq Kernels -------
# Single launch combining:
#   - optional per-atom virial rows (`ROW_MODE = :full` or `:vbond`)
#   - rigid waters (`water_f23`, fast F32-relative MIC when `F32_REL`, exact F64 otherwise)
#   - constraint star clusters (`k = 1..4`, F32-relative MIC when `F32_REL`, exact F64 otherwise)
@inline function _baro_load_f23(wf::CUDA.CuDeviceVector{NTuple{2,E},A}, w::Integer) where {E,A}
    p = reinterpret(Core.LLVMPtr{E,A}, pointer(wf, w))
    return unsafe_load(p, 1), unsafe_load(p, 2)
end
@inline function _baro_load_f23(wf::AbstractVector{NTuple{2,E}}, w::Integer) where {E}
    t = @inbounds wf[w]
    return t[1], t[2]
end

function _baro_fused_virial_body_kernel!(buf, virial, fx_ext, r, f, atoms, water_f23,
                                         s_topo, s_invm, geom, N::Int32, nb_row::Int32, nb_w::Int32,
                                         ::Val{ROW_MODE}, ::Val{HAS_W}, ::Val{HAS_S}, ::Val{F32_REL}) where {ROW_MODE,HAS_W,HAS_S,F32_REL}
    bid = blockIdx().x - Int32(1)
    tid = threadIdx().x - Int32(1)
    if ROW_MODE !== :none && bid < nb_row
        i = bid * blockDim().x + threadIdx().x
        w = 0.0
        if i <= N
            @inbounds if ROW_MODE === :full
                vb = _find(fx_ext, Val(:vbond))
                w = _obs_virial(vb, virial, i, 1) + _obs_virial(vb, virial, i, 2) + _obs_virial(vb, virial, i, 3)
            else
                vb = _find(fx_ext, Val(:vbond))
                if vb !== nothing
                    w = Float64(vb.vbond[i, 1]) + Float64(vb.vbond[i, 2]) + Float64(vb.vbond[i, 3])
                end
            end
        end
        w = _block_sum(w)
        threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] += w
        return nothing
    end
    rx, ry, rz = r; fx, fy, fz = f
    Tc = F32_REL ? Float32 : Float64
    sbox = CuStaticSharedArray(Tc, 6)
    @inbounds if tid < Int32(3)
        b = Definitions.box_lengths(geom, Val(3))
        Lt = Tc(tid == Int32(0) ? b[1] : (tid == Int32(1) ? b[2] : b[3]))
        sbox[tid + Int32(1)] = Lt; sbox[tid + Int32(4)] = inv(Lt)
    end
    sync_threads()
    @inbounds begin Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6] end
    acc = 0.0
    if HAS_W && bid < nb_row + nb_w
        w = (bid - nb_row) * blockDim().x + threadIdx().x
        if w <= length(atoms) % Int32
            @inbounds begin
                ids = atoms[w]; f2r, f3r = _baro_load_f23(water_f23, w); f2 = Tc(f2r); f3 = Tc(f3r)
                i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
                x1 = rx[i1]; dx2 = Tc(rx[i2] - x1); dx2 -= Lx * round(dx2 * iLx); dx3 = Tc(rx[i3] - x1); dx3 -= Lx * round(dx3 * iLx)
                cx = muladd(f2, dx2, f3 * dx3)
                y1 = ry[i1]; dy2 = Tc(ry[i2] - y1); dy2 -= Ly * round(dy2 * iLy); dy3 = Tc(ry[i3] - y1); dy3 -= Ly * round(dy3 * iLy)
                cy = muladd(f2, dy2, f3 * dy3)
                z1 = rz[i1]; dz2 = Tc(rz[i2] - z1); dz2 -= Lz * round(dz2 * iLz); dz3 = Tc(rz[i3] - z1); dz3 -= Lz * round(dz3 * iLz)
                cz = muladd(f2, dz2, f3 * dz3)
                acc = Float64(-cx) * Float64(fx[i1]) + Float64(-cy) * Float64(fy[i1]) + Float64(-cz) * Float64(fz[i1]) +
                      Float64(dx2 - cx) * Float64(fx[i2]) + Float64(dy2 - cy) * Float64(fy[i2]) + Float64(dz2 - cz) * Float64(fz[i2]) +
                      Float64(dx3 - cx) * Float64(fx[i3]) + Float64(dy3 - cy) * Float64(fy[i3]) + Float64(dz3 - cz) * Float64(fz[i3])
            end
        end
    elseif HAS_S
        s = (bid - nb_row - nb_w) * blockDim().x + threadIdx().x
        c_idx, h1, h2, h3, h4, k_bonds = s_topo
        inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = s_invm
        if s <= length(c_idx) % Int32
            @inbounds begin
                ic = c_idx[s]; k = k_bonds[s]
                rcx = rx[ic]; rcy = ry[ic]; rcz = rz[ic]
                mc = one(Tc) / Tc(inv_mc[s]); mtot = mc; cx = zero(Tc); cy = zero(Tc); cz = zero(Tc)
                j1 = h1[s]; m1 = one(Tc) / Tc(inv_mh1[s])
                x1 = Tc(rx[j1] - rcx); x1 -= Lx * round(x1 * iLx)
                y1 = Tc(ry[j1] - rcy); y1 -= Ly * round(y1 * iLy)
                z1 = Tc(rz[j1] - rcz); z1 -= Lz * round(z1 * iLz)
                mtot += m1; cx = muladd(m1, x1, cx); cy = muladd(m1, y1, cy); cz = muladd(m1, z1, cz)
                j2 = ic; x2 = zero(Tc); y2 = zero(Tc); z2 = zero(Tc)
                if k >= Int32(2)
                    j2 = h2[s]; m2 = one(Tc) / Tc(inv_mh2[s])
                    x2 = Tc(rx[j2] - rcx); x2 -= Lx * round(x2 * iLx)
                    y2 = Tc(ry[j2] - rcy); y2 -= Ly * round(y2 * iLy)
                    z2 = Tc(rz[j2] - rcz); z2 -= Lz * round(z2 * iLz)
                    mtot += m2; cx = muladd(m2, x2, cx); cy = muladd(m2, y2, cy); cz = muladd(m2, z2, cz)
                end
                j3 = ic; x3 = zero(Tc); y3 = zero(Tc); z3 = zero(Tc)
                if k >= Int32(3)
                    j3 = h3[s]; m3 = one(Tc) / Tc(inv_mh3[s])
                    x3 = Tc(rx[j3] - rcx); x3 -= Lx * round(x3 * iLx)
                    y3 = Tc(ry[j3] - rcy); y3 -= Ly * round(y3 * iLy)
                    z3 = Tc(rz[j3] - rcz); z3 -= Lz * round(z3 * iLz)
                    mtot += m3; cx = muladd(m3, x3, cx); cy = muladd(m3, y3, cy); cz = muladd(m3, z3, cz)
                end
                j4 = ic; x4 = zero(Tc); y4 = zero(Tc); z4 = zero(Tc)
                if k >= Int32(4)
                    j4 = h4[s]; m4 = one(Tc) / Tc(inv_mh4[s])
                    x4 = Tc(rx[j4] - rcx); x4 -= Lx * round(x4 * iLx)
                    y4 = Tc(ry[j4] - rcy); y4 -= Ly * round(y4 * iLy)
                    z4 = Tc(rz[j4] - rcz); z4 -= Lz * round(z4 * iLz)
                    mtot += m4; cx = muladd(m4, x4, cx); cy = muladd(m4, y4, cy); cz = muladd(m4, z4, cz)
                end
                invM = inv(mtot); cx *= invM; cy *= invM; cz *= invM
                acc = Float64(-cx) * Float64(fx[ic]) + Float64(-cy) * Float64(fy[ic]) + Float64(-cz) * Float64(fz[ic]) +
                      Float64(x1 - cx) * Float64(fx[j1]) + Float64(y1 - cy) * Float64(fy[j1]) + Float64(z1 - cz) * Float64(fz[j1])
                if k >= Int32(2)
                    acc += Float64(x2 - cx) * Float64(fx[j2]) + Float64(y2 - cy) * Float64(fy[j2]) + Float64(z2 - cz) * Float64(fz[j2])
                end
                if k >= Int32(3)
                    acc += Float64(x3 - cx) * Float64(fx[j3]) + Float64(y3 - cy) * Float64(fy[j3]) + Float64(z3 - cz) * Float64(fz[j3])
                end
                if k >= Int32(4)
                    acc += Float64(x4 - cx) * Float64(fx[j4]) + Float64(y4 - cy) * Float64(fy[j4]) + Float64(z4 - cz) * Float64(fz[j4])
                end
            end
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

@inline function _baro_scale_water_pair!(rx, ry, rz, i1::Int32, i2::Int32, i3::Int32, f2::T, f3::T,
                                         sc, ::Val{WRAP}) where {T,WRAP}
    @inbounds begin
        x1 = rx[i1]; x2 = rx[i2]; x3 = rx[i3]
        if WRAP
            lo = T(sc[4]); ln = T(sc[7]); dl = T(sc[10]); io = T(sc[13]); in_ = T(sc[16])
            img2 = round((x1 - x2) * io); img3 = round((x1 - x3) * io)
            dx2 = muladd(img2, lo, x2 - x1); dx3 = muladd(img3, lo, x3 - x1)
            sh = T(sc[1]) * muladd(f2, dx2, muladd(f3, dx3, x1))
            x1n = _mc_wrap_T_fast(x1 + sh, ln, in_)
            x2n = _mc_wrap_T_fast(x2 + muladd(-img2, dl, sh), ln, in_)
            x3n = _mc_wrap_T_fast(x3 + muladd(-img3, dl, sh), ln, in_)
        else
            sh = T(sc[1]) * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            x1n = x1 + sh; x2n = x2 + sh; x3n = x3 + sh
        end
        rx[i1] = x1n; rx[i2] = x2n; rx[i3] = x3n
        y1 = ry[i1]; y2 = ry[i2]; y3 = ry[i3]
        if WRAP
            lo = T(sc[5]); ln = T(sc[8]); dl = T(sc[11]); io = T(sc[14]); in_ = T(sc[17])
            img2 = round((y1 - y2) * io); img3 = round((y1 - y3) * io)
            dy2 = muladd(img2, lo, y2 - y1); dy3 = muladd(img3, lo, y3 - y1)
            sh = T(sc[2]) * muladd(f2, dy2, muladd(f3, dy3, y1))
            y1n = _mc_wrap_T_fast(y1 + sh, ln, in_)
            y2n = _mc_wrap_T_fast(y2 + muladd(-img2, dl, sh), ln, in_)
            y3n = _mc_wrap_T_fast(y3 + muladd(-img3, dl, sh), ln, in_)
        else
            sh = T(sc[2]) * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            y1n = y1 + sh; y2n = y2 + sh; y3n = y3 + sh
        end
        ry[i1] = y1n; ry[i2] = y2n; ry[i3] = y3n
        z1 = rz[i1]; z2 = rz[i2]; z3 = rz[i3]
        if WRAP
            lo = T(sc[6]); ln = T(sc[9]); dl = T(sc[12]); io = T(sc[15]); in_ = T(sc[18])
            img2 = round((z1 - z2) * io); img3 = round((z1 - z3) * io)
            dz2 = muladd(img2, lo, z2 - z1); dz3 = muladd(img3, lo, z3 - z1)
            sh = T(sc[3]) * muladd(f2, dz2, muladd(f3, dz3, z1))
            z1n = _mc_wrap_T_fast(z1 + sh, ln, in_)
            z2n = _mc_wrap_T_fast(z2 + muladd(-img2, dl, sh), ln, in_)
            z3n = _mc_wrap_T_fast(z3 + muladd(-img3, dl, sh), ln, in_)
        else
            sh = T(sc[3]) * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            z1n = z1 + sh; z2n = z2 + sh; z3n = z3 + sh
        end
        rz[i1] = z1n; rz[i2] = z2n; rz[i3] = z3n
        return (x1n, y1n, z1n, x2n, y2n, z2n, x3n, y3n, z3n)
    end
end

@inline function _baro_scale_star_one!(rx, ry, rz, ic::Int32, k::Int32, j1::Int32, j2::Int32, j3::Int32, j4::Int32,
                                       im_c::Float64, im1::Float64, im2::Float64, im3::Float64, im4::Float64,
                                       dsx::Float64, dsy::Float64, dsz::Float64,
                                       Lold, invLo, Lnew, invLn, posq_cfg,
                                       ::Val{WRAP}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {WRAP,PACK_POSQ,CHARGED}
    T = eltype(rx)
    @inbounds begin
        rc = CC._load3(rx, ry, rz, ic)
        mtot = 1.0 / im_c; cx = 0.0; cy = 0.0; cz = 0.0
        m1 = 1.0 / im1; x1 = WRAP ? CC._mic3_inv(CC._load3(rx, ry, rz, j1) - rc, Lold, invLo) : (CC._load3(rx, ry, rz, j1) - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]
        x2 = x1; x3 = x1; x4 = x1
        if k >= Int32(2)
            m2 = 1.0 / im2; x2 = WRAP ? CC._mic3_inv(CC._load3(rx, ry, rz, j2) - rc, Lold, invLo) : (CC._load3(rx, ry, rz, j2) - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        if k >= Int32(3)
            m3 = 1.0 / im3; x3 = WRAP ? CC._mic3_inv(CC._load3(rx, ry, rz, j3) - rc, Lold, invLo) : (CC._load3(rx, ry, rz, j3) - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        if k >= Int32(4)
            m4 = 1.0 / im4; x4 = WRAP ? CC._mic3_inv(CC._load3(rx, ry, rz, j4) - rc, Lold, invLo) : (CC._load3(rx, ry, rz, j4) - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end
        invM = inv(mtot)
        com = rc + CC.SVector{3,Float64}(cx * invM, cy * invM, cz * invM)
        d = CC.SVector{3,Float64}(dsx * com[1], dsy * com[2], dsz * com[3])
        Lx32 = Float32(Lnew[1]); Ly32 = Float32(Lnew[2]); Lz32 = Float32(Lnew[3])
        iLx32 = Float32(invLn[1]); iLy32 = Float32(invLn[2]); iLz32 = Float32(invLn[3])
        pc = WRAP ? CC._mic3_inv(rc + d, Lnew, invLn) : (rc + d)
        rx[ic] = T(pc[1]); ry[ic] = T(pc[2]); rz[ic] = T(pc[3])
        PACK_POSQ && _rw_pack_posq!(posq_cfg, ic, Float32(pc[1]), Float32(pc[2]), Float32(pc[3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        p1 = WRAP ? CC._mic3_inv(rc + x1 + d, Lnew, invLn) : (rc + x1 + d)
        rx[j1] = T(p1[1]); ry[j1] = T(p1[2]); rz[j1] = T(p1[3])
        PACK_POSQ && _rw_pack_posq!(posq_cfg, j1, Float32(p1[1]), Float32(p1[2]), Float32(p1[3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        if k >= Int32(2)
            p2 = WRAP ? CC._mic3_inv(rc + x2 + d, Lnew, invLn) : (rc + x2 + d)
            rx[j2] = T(p2[1]); ry[j2] = T(p2[2]); rz[j2] = T(p2[3])
            PACK_POSQ && _rw_pack_posq!(posq_cfg, j2, Float32(p2[1]), Float32(p2[2]), Float32(p2[3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        end
        if k >= Int32(3)
            p3 = WRAP ? CC._mic3_inv(rc + x3 + d, Lnew, invLn) : (rc + x3 + d)
            rx[j3] = T(p3[1]); ry[j3] = T(p3[2]); rz[j3] = T(p3[3])
            PACK_POSQ && _rw_pack_posq!(posq_cfg, j3, Float32(p3[1]), Float32(p3[2]), Float32(p3[3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        end
        if k >= Int32(4)
            p4 = WRAP ? CC._mic3_inv(rc + x4 + d, Lnew, invLn) : (rc + x4 + d)
            rx[j4] = T(p4[1]); ry[j4] = T(p4[2]); rz[j4] = T(p4[3])
            PACK_POSQ && _rw_pack_posq!(posq_cfg, j4, Float32(p4[1]), Float32(p4[2]), Float32(p4[3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        end
    end
    return nothing
end

# Single-launch block-partitioned isotropic/anisotropic-orthorhombic C-rescale scaling
# covering free atoms + rigid waters + star clusters + optional `unwrap` + optional inline `posq` pack!
function _baro_fused_scale_kernel!(r, un, in_water, atoms, water_f23, s_topo, s_invm,
                                   buf, geom, posq_cfg, nb_free::Int32, nb_w::Int32,
                                   ::Val{HAS_FREE}, ::Val{HAS_W}, ::Val{HAS_S},
                                   ::Val{HAS_UNW}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {HAS_FREE,HAS_W,HAS_S,HAS_UNW,PACK_POSQ,CHARGED}
    rx, ry, rz = r
    T = eltype(rx)
    sc = CuStaticSharedArray(Float64, 18)
    @inbounds if threadIdx().x == Int32(1)
        sx64 = buf[_BARO_SX]; sy64 = buf[_BARO_SY]; sz64 = buf[_BARO_SZ]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = Float64(L[1]); Ly = Float64(L[2]); Lz = Float64(L[3])
        Lox = buf[_BARO_LOLD]; Loy = buf[_BARO_LOLD + Int32(1)]; Loz = buf[_BARO_LOLD + Int32(2)]
        sc[1] = sx64 - 1.0; sc[2] = sy64 - 1.0; sc[3] = sz64 - 1.0
        sc[4] = Lox; sc[5] = Loy; sc[6] = Loz
        sc[7] = Lx;  sc[8] = Ly;  sc[9] = Lz
        sc[10] = Lx - Lox; sc[11] = Ly - Loy; sc[12] = Lz - Loz
        sc[13] = inv(Lox); sc[14] = inv(Loy); sc[15] = inv(Loz)
        sc[16] = inv(Lx);  sc[17] = inv(Ly);  sc[18] = inv(Lz)
    end
    sync_threads()
    @inbounds begin
        dsx = sc[1]; dsy = sc[2]; dsz = sc[3]
        noop = (dsx == 0.0 && dsy == 0.0 && dsz == 0.0)
        (noop && !PACK_POSQ) && return nothing
        bid = blockIdx().x - Int32(1)
        Lx32 = Float32(sc[7]); Ly32 = Float32(sc[8]); Lz32 = Float32(sc[9])
        iLx32 = Float32(sc[16]); iLy32 = Float32(sc[17]); iLz32 = Float32(sc[18])
        if HAS_FREE && bid < nb_free
            i = bid * blockDim().x + threadIdx().x
            i > length(rx) % Int32 && return nothing
            (in_water !== nothing && in_water[i]) && return nothing
            if noop
                xn = rx[i]; yn = ry[i]; zn = rz[i]
            else
                sx = T(dsx + 1.0); sy = T(dsy + 1.0); sz = T(dsz + 1.0)
                xn = _mc_wrap_T_fast(rx[i] * sx, T(sc[7]), T(sc[16]))
                yn = _mc_wrap_T_fast(ry[i] * sy, T(sc[8]), T(sc[17]))
                zn = _mc_wrap_T_fast(rz[i] * sz, T(sc[9]), T(sc[18]))
                rx[i] = xn; ry[i] = yn; rz[i] = zn
                if HAS_UNW
                    ux, uy, uz = un; TU = eltype(ux)
                    ux[i] = ux[i] * TU(dsx + 1.0); uy[i] = uy[i] * TU(dsy + 1.0); uz[i] = uz[i] * TU(dsz + 1.0)
                end
            end
            PACK_POSQ && _rw_pack_posq!(posq_cfg, i, Float32(xn), Float32(yn), Float32(zn), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
        elseif HAS_W && bid < nb_free + nb_w
            w = (bid - nb_free) * blockDim().x + threadIdx().x
            w > length(atoms) % Int32 && return nothing
            ids = atoms[w]; i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
            if noop
                x1n = rx[i1]; y1n = ry[i1]; z1n = rz[i1]
                x2n = rx[i2]; y2n = ry[i2]; z2n = rz[i2]
                x3n = rx[i3]; y3n = ry[i3]; z3n = rz[i3]
            else
                f2r, f3r = _baro_load_f23(water_f23, w)
                x1n, y1n, z1n, x2n, y2n, z2n, x3n, y3n, z3n =
                    _baro_scale_water_pair!(rx, ry, rz, i1, i2, i3, T(f2r), T(f3r), sc, Val(true))
                if HAS_UNW
                    ux, uy, uz = un; TU = eltype(ux)
                    _baro_scale_water_pair!(ux, uy, uz, i1, i2, i3, TU(f2r), TU(f3r), sc, Val(false))
                end
            end
            if PACK_POSQ
                _rw_pack_posq!(posq_cfg, i1, Float32(x1n), Float32(y1n), Float32(z1n), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                _rw_pack_posq!(posq_cfg, i2, Float32(x2n), Float32(y2n), Float32(z2n), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                _rw_pack_posq!(posq_cfg, i3, Float32(x3n), Float32(y3n), Float32(z3n), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
            end
        elseif HAS_S
            s = (bid - nb_free - nb_w) * blockDim().x + threadIdx().x
            c_idx, h1, h2, h3, h4, k_bonds = s_topo
            s > length(c_idx) % Int32 && return nothing
            inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = s_invm
            ic = c_idx[s]; k = k_bonds[s]
            j1 = h1[s]; j2 = k >= Int32(2) ? h2[s] : ic; j3 = k >= Int32(3) ? h3[s] : ic; j4 = k >= Int32(4) ? h4[s] : ic
            if noop
                if PACK_POSQ
                    _rw_pack_posq!(posq_cfg, ic, Float32(rx[ic]), Float32(ry[ic]), Float32(rz[ic]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                    _rw_pack_posq!(posq_cfg, j1, Float32(rx[j1]), Float32(ry[j1]), Float32(rz[j1]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                    k >= Int32(2) && _rw_pack_posq!(posq_cfg, j2, Float32(rx[j2]), Float32(ry[j2]), Float32(rz[j2]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                    k >= Int32(3) && _rw_pack_posq!(posq_cfg, j3, Float32(rx[j3]), Float32(ry[j3]), Float32(rz[j3]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                    k >= Int32(4) && _rw_pack_posq!(posq_cfg, j4, Float32(rx[j4]), Float32(ry[j4]), Float32(rz[j4]), Lx32, Ly32, Lz32, iLx32, iLy32, iLz32, Val(true), Val(CHARGED))
                end
            else
                im_c = Float64(inv_mc[s]); im1 = Float64(inv_mh1[s])
                im2 = k >= Int32(2) ? Float64(inv_mh2[s]) : 1.0
                im3 = k >= Int32(3) ? Float64(inv_mh3[s]) : 1.0
                im4 = k >= Int32(4) ? Float64(inv_mh4[s]) : 1.0
                Lold = (sc[4], sc[5], sc[6]); invLo = (sc[13], sc[14], sc[15])
                Lnew = (sc[7], sc[8], sc[9]); invLn = (sc[16], sc[17], sc[18])
                _baro_scale_star_one!(rx, ry, rz, ic, k, j1, j2, j3, j4, im_c, im1, im2, im3, im4,
                                      dsx, dsy, dsz, Lold, invLo, Lnew, invLn, posq_cfg,
                                      Val(true), Val(PACK_POSQ), Val(CHARGED))
                if HAS_UNW
                    ux, uy, uz = un
                    _baro_scale_star_one!(ux, uy, uz, ic, k, j1, j2, j3, j4, im_c, im1, im2, im3, im4,
                                          dsx, dsy, dsz, Lold, invLo, Lnew, invLn, nothing,
                                          Val(false), Val(false), Val(false))
                end
            end
        end
    end
    return nothing
end

# ---- 4. Fused Block-Partitioned TriclinicBox3 Virial Tensor & Scale Kernels -----------
function _baro_fused_tensor_virial_body_kernel!(wt, virial, fx_ext, r, f, atoms, water_f23,
                                                s_topo, s_invm, geom_tri, N::Int32, nb_row::Int32, nb_w::Int32,
                                                ::Val{HAS_W}, ::Val{HAS_S}) where {HAS_W,HAS_S}
    bid = blockIdx().x - Int32(1)
    w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if bid < nb_row
        i = bid * blockDim().x + threadIdx().x
        if i <= N
            @inbounds begin
                vb = _find(fx_ext, Val(:vbond))
                w1 = _obs_virial(vb, virial, i, 1); w2 = _obs_virial(vb, virial, i, 2); w3 = _obs_virial(vb, virial, i, 3)
                w4 = _obs_virial(vb, virial, i, 4); w5 = _obs_virial(vb, virial, i, 5); w6 = _obs_virial(vb, virial, i, 6)
            end
        end
        w1, w2, w3, w4, w5, w6 = _block_sum6(w1, w2, w3, w4, w5, w6)
        if threadIdx().x == Int32(1)
            Definitions.@red wt[1] += w1; Definitions.@red wt[2] += w2; Definitions.@red wt[3] += w3
            Definitions.@red wt[4] += w4; Definitions.@red wt[5] += w5; Definitions.@red wt[6] += w6
        end
        return nothing
    end
    rx, ry, rz = r; fx, fy, fz = f
    tb = @inbounds Definitions.triclinic_box_from_geom(geom_tri, Float64)
    if HAS_W && bid < nb_row + nb_w
        w = (bid - nb_row) * blockDim().x + threadIdx().x
        if w <= length(atoms) % Int32
            @inbounds begin
                ids = atoms[w]; f2r, f3r = _baro_load_f23(water_f23, w); f2 = Float64(f2r); f3 = Float64(f3r)
                i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
                x1 = Float64(rx[i1]); y1 = Float64(ry[i1]); z1 = Float64(rz[i1])
                d2 = Definitions.triclinic_delta(tb, Float64(rx[i2]) - x1, Float64(ry[i2]) - y1, Float64(rz[i2]) - z1)
                d3 = Definitions.triclinic_delta(tb, Float64(rx[i3]) - x1, Float64(ry[i3]) - y1, Float64(rz[i3]) - z1)
                cx = f2 * d2[1] + f3 * d3[1]; cy = f2 * d2[2] + f3 * d3[2]; cz = f2 * d2[3] + f3 * d3[3]
                r1x = -cx; r1y = -cy; r1z = -cz
                r2x = d2[1] - cx; r2y = d2[2] - cy; r2z = d2[3] - cz
                r3x = d3[1] - cx; r3y = d3[2] - cy; r3z = d3[3] - cz
                f1x = Float64(fx[i1]); f1y = Float64(fy[i1]); f1z = Float64(fz[i1])
                f2x = Float64(fx[i2]); f2y = Float64(fy[i2]); f2z = Float64(fz[i2])
                f3x = Float64(fx[i3]); f3y = Float64(fy[i3]); f3z = Float64(fz[i3])
                w1 = r1x * f1x + r2x * f2x + r3x * f3x
                w2 = r1y * f1y + r2y * f2y + r3y * f3y
                w3 = r1z * f1z + r2z * f2z + r3z * f3z
                w4 = 0.5 * (r1x * f1y + r1y * f1x + r2x * f2y + r2y * f2x + r3x * f3y + r3y * f3x)
                w5 = 0.5 * (r1x * f1z + r1z * f1x + r2x * f2z + r2z * f2x + r3x * f3z + r3z * f3x)
                w6 = 0.5 * (r1y * f1z + r1z * f1y + r2y * f2z + r2z * f2y + r3y * f3z + r3z * f3y)
            end
        end
    elseif HAS_S
        s = (bid - nb_row - nb_w) * blockDim().x + threadIdx().x
        c_idx, h1, h2, h3, h4, k_bonds = s_topo
        inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = s_invm
        if s <= length(c_idx) % Int32
            @inbounds begin
                ic = c_idx[s]; k = k_bonds[s]
                mc = 1.0 / inv_mc[s]; rcx = Float64(rx[ic]); rcy = Float64(ry[ic]); rcz = Float64(rz[ic])
                mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0
                j1 = h1[s]; m1 = 1.0 / inv_mh1[s]
                x1 = Definitions.triclinic_delta(tb, Float64(rx[j1]) - rcx, Float64(ry[j1]) - rcy, Float64(rz[j1]) - rcz)
                mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]
                j2 = ic; x2 = x1; j3 = ic; x3 = x1; j4 = ic; x4 = x1
                if k >= Int32(2)
                    j2 = h2[s]; m2 = 1.0 / inv_mh2[s]
                    x2 = Definitions.triclinic_delta(tb, Float64(rx[j2]) - rcx, Float64(ry[j2]) - rcy, Float64(rz[j2]) - rcz)
                    mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
                end
                if k >= Int32(3)
                    j3 = h3[s]; m3 = 1.0 / inv_mh3[s]
                    x3 = Definitions.triclinic_delta(tb, Float64(rx[j3]) - rcx, Float64(ry[j3]) - rcy, Float64(rz[j3]) - rcz)
                    mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
                end
                if k >= Int32(4)
                    j4 = h4[s]; m4 = 1.0 / inv_mh4[s]
                    x4 = Definitions.triclinic_delta(tb, Float64(rx[j4]) - rcx, Float64(ry[j4]) - rcy, Float64(rz[j4]) - rcz)
                    mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
                end
                invM = inv(mtot); cx *= invM; cy *= invM; cz *= invM
                fx0 = Float64(fx[ic]); fy0 = Float64(fy[ic]); fz0 = Float64(fz[ic])
                w1 += -cx * fx0; w2 += -cy * fy0; w3 += -cz * fz0
                w4 += -0.5 * (cx * fy0 + cy * fx0); w5 += -0.5 * (cx * fz0 + cz * fx0); w6 += -0.5 * (cy * fz0 + cz * fy0)
                dx = x1[1] - cx; dy = x1[2] - cy; dz = x1[3] - cz
                fxm = Float64(fx[j1]); fym = Float64(fy[j1]); fzm = Float64(fz[j1])
                w1 += dx * fxm; w2 += dy * fym; w3 += dz * fzm
                w4 += 0.5 * (dx * fym + dy * fxm); w5 += 0.5 * (dx * fzm + dz * fxm); w6 += 0.5 * (dy * fzm + dz * fym)
                if k >= Int32(2)
                    dx = x2[1] - cx; dy = x2[2] - cy; dz = x2[3] - cz
                    fxm = Float64(fx[j2]); fym = Float64(fy[j2]); fzm = Float64(fz[j2])
                    w1 += dx * fxm; w2 += dy * fym; w3 += dz * fzm
                    w4 += 0.5 * (dx * fym + dy * fxm); w5 += 0.5 * (dx * fzm + dz * fxm); w6 += 0.5 * (dy * fzm + dz * fym)
                end
                if k >= Int32(3)
                    dx = x3[1] - cx; dy = x3[2] - cy; dz = x3[3] - cz
                    fxm = Float64(fx[j3]); fym = Float64(fy[j3]); fzm = Float64(fz[j3])
                    w1 += dx * fxm; w2 += dy * fym; w3 += dz * fzm
                    w4 += 0.5 * (dx * fym + dy * fxm); w5 += 0.5 * (dx * fzm + dz * fxm); w6 += 0.5 * (dy * fzm + dz * fym)
                end
                if k >= Int32(4)
                    dx = x4[1] - cx; dy = x4[2] - cy; dz = x4[3] - cz
                    fxm = Float64(fx[j4]); fym = Float64(fy[j4]); fzm = Float64(fz[j4])
                    w1 += dx * fxm; w2 += dy * fym; w3 += dz * fzm
                    w4 += 0.5 * (dx * fym + dy * fxm); w5 += 0.5 * (dx * fzm + dz * fxm); w6 += 0.5 * (dy * fzm + dz * fym)
                end
            end
        end
    end
    w1, w2, w3, w4, w5, w6 = _block_sum6(w1, w2, w3, w4, w5, w6)
    if threadIdx().x == Int32(1)
        Definitions.@red wt[1] -= w1; Definitions.@red wt[2] -= w2; Definitions.@red wt[3] -= w3
        Definitions.@red wt[4] -= w4; Definitions.@red wt[5] -= w5; Definitions.@red wt[6] -= w6
    end
    return nothing
end

@inline function _baro_tri_scale_water_one!(rx, ry, rz, i1::Int32, i2::Int32, i3::Int32,
                                            f2::Float64, f3::Float64, m11::Float64, m12::Float64, m13::Float64,
                                            m22::Float64, m23::Float64, m33::Float64, tb_old, tb_new, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    @inbounds begin
        x1 = Float64(rx[i1]); y1 = Float64(ry[i1]); z1 = Float64(rz[i1])
        dx2 = Float64(rx[i2]) - x1; dy2 = Float64(ry[i2]) - y1; dz2 = Float64(rz[i2]) - z1
        dx3 = Float64(rx[i3]) - x1; dy3 = Float64(ry[i3]) - y1; dz3 = Float64(rz[i3]) - z1
        d2 = WRAP ? Definitions.triclinic_delta(tb_old, dx2, dy2, dz2) : (dx2, dy2, dz2)
        d3 = WRAP ? Definitions.triclinic_delta(tb_old, dx3, dy3, dz3) : (dx3, dy3, dz3)
        cx = x1 + muladd(f2, d2[1], f3 * d3[1]); cy = y1 + muladd(f2, d2[2], f3 * d3[2]); cz = z1 + muladd(f2, d2[3], f3 * d3[3])
        dx = (m11 - 1.0) * cx + m12 * cy + m13 * cz; dy = (m22 - 1.0) * cy + m23 * cz; dz = (m33 - 1.0) * cz
        p1x = x1 + dx; p1y = y1 + dy; p1z = z1 + dz
        p2x = x1 + d2[1] + dx; p2y = y1 + d2[2] + dy; p2z = z1 + d2[3] + dz
        p3x = x1 + d3[1] + dx; p3y = y1 + d3[2] + dy; p3z = z1 + d3[3] + dz
        if WRAP
            p1x, p1y, p1z = Definitions.triclinic_wrap(tb_new, p1x, p1y, p1z)
            p2x, p2y, p2z = Definitions.triclinic_wrap(tb_new, p2x, p2y, p2z)
            p3x, p3y, p3z = Definitions.triclinic_wrap(tb_new, p3x, p3y, p3z)
        end
        rx[i1] = T(p1x); ry[i1] = T(p1y); rz[i1] = T(p1z)
        rx[i2] = T(p2x); ry[i2] = T(p2y); rz[i2] = T(p2z)
        rx[i3] = T(p3x); ry[i3] = T(p3y); rz[i3] = T(p3z)
    end
    return nothing
end

@inline function _baro_tri_scale_star_one!(rx, ry, rz, ic::Int32, k::Int32, j1::Int32, j2::Int32, j3::Int32, j4::Int32,
                                           im_c::Float64, im1::Float64, im2::Float64, im3::Float64, im4::Float64,
                                           m11::Float64, m12::Float64, m13::Float64, m22::Float64, m23::Float64, m33::Float64,
                                           tb_old, tb_new, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    @inbounds begin
        rcx = Float64(rx[ic]); rcy = Float64(ry[ic]); rcz = Float64(rz[ic])
        mtot = 1.0 / im_c; cx = 0.0; cy = 0.0; cz = 0.0
        m1 = 1.0 / im1
        d1 = WRAP ? Definitions.triclinic_delta(tb_old, Float64(rx[j1]) - rcx, Float64(ry[j1]) - rcy, Float64(rz[j1]) - rcz) :
                    (Float64(rx[j1]) - rcx, Float64(ry[j1]) - rcy, Float64(rz[j1]) - rcz)
        mtot += m1; cx += m1 * d1[1]; cy += m1 * d1[2]; cz += m1 * d1[3]
        d2 = d1; d3 = d1; d4 = d1
        if k >= Int32(2)
            m2 = 1.0 / im2
            d2 = WRAP ? Definitions.triclinic_delta(tb_old, Float64(rx[j2]) - rcx, Float64(ry[j2]) - rcy, Float64(rz[j2]) - rcz) :
                        (Float64(rx[j2]) - rcx, Float64(ry[j2]) - rcy, Float64(rz[j2]) - rcz)
            mtot += m2; cx += m2 * d2[1]; cy += m2 * d2[2]; cz += m2 * d2[3]
        end
        if k >= Int32(3)
            m3 = 1.0 / im3
            d3 = WRAP ? Definitions.triclinic_delta(tb_old, Float64(rx[j3]) - rcx, Float64(ry[j3]) - rcy, Float64(rz[j3]) - rcz) :
                        (Float64(rx[j3]) - rcx, Float64(ry[j3]) - rcy, Float64(rz[j3]) - rcz)
            mtot += m3; cx += m3 * d3[1]; cy += m3 * d3[2]; cz += m3 * d3[3]
        end
        if k >= Int32(4)
            m4 = 1.0 / im4
            d4 = WRAP ? Definitions.triclinic_delta(tb_old, Float64(rx[j4]) - rcx, Float64(ry[j4]) - rcy, Float64(rz[j4]) - rcz) :
                        (Float64(rx[j4]) - rcx, Float64(ry[j4]) - rcy, Float64(rz[j4]) - rcz)
            mtot += m4; cx += m4 * d4[1]; cy += m4 * d4[2]; cz += m4 * d4[3]
        end
        invM = inv(mtot); comx = rcx + cx * invM; comy = rcy + cy * invM; comz = rcz + cz * invM
        shx = (m11 - 1.0) * comx + m12 * comy + m13 * comz
        shy = (m22 - 1.0) * comy + m23 * comz; shz = (m33 - 1.0) * comz
        pcx = rcx + shx; pcy = rcy + shy; pcz = rcz + shz
        WRAP && ((pcx, pcy, pcz) = Definitions.triclinic_wrap(tb_new, pcx, pcy, pcz))
        rx[ic] = T(pcx); ry[ic] = T(pcy); rz[ic] = T(pcz)
        p1x = rcx + d1[1] + shx; p1y = rcy + d1[2] + shy; p1z = rcz + d1[3] + shz
        WRAP && ((p1x, p1y, p1z) = Definitions.triclinic_wrap(tb_new, p1x, p1y, p1z))
        rx[j1] = T(p1x); ry[j1] = T(p1y); rz[j1] = T(p1z)
        if k >= Int32(2)
            p2x = rcx + d2[1] + shx; p2y = rcy + d2[2] + shy; p2z = rcz + d2[3] + shz
            WRAP && ((p2x, p2y, p2z) = Definitions.triclinic_wrap(tb_new, p2x, p2y, p2z))
            rx[j2] = T(p2x); ry[j2] = T(p2y); rz[j2] = T(p2z)
        end
        if k >= Int32(3)
            p3x = rcx + d3[1] + shx; p3y = rcy + d3[2] + shy; p3z = rcz + d3[3] + shz
            WRAP && ((p3x, p3y, p3z) = Definitions.triclinic_wrap(tb_new, p3x, p3y, p3z))
            rx[j3] = T(p3x); ry[j3] = T(p3y); rz[j3] = T(p3z)
        end
        if k >= Int32(4)
            p4x = rcx + d4[1] + shx; p4y = rcy + d4[2] + shy; p4z = rcz + d4[3] + shz
            WRAP && ((p4x, p4y, p4z) = Definitions.triclinic_wrap(tb_new, p4x, p4y, p4z))
            rx[j4] = T(p4x); ry[j4] = T(p4y); rz[j4] = T(p4z)
        end
    end
    return nothing
end

function _baro_fused_triclinic_scale_kernel!(r, un, in_water, atoms, water_f23, s_topo, s_invm,
                                             m_aff, geom_tri_old, geom_tri, nb_free::Int32, nb_w::Int32,
                                             ::Val{HAS_FREE}, ::Val{HAS_W}, ::Val{HAS_S}, ::Val{HAS_UNW}) where {HAS_FREE,HAS_W,HAS_S,HAS_UNW}
    rx, ry, rz = r; T = eltype(rx)
    @inbounds begin
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]; m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        (m11 == 1.0 && m12 == 0.0 && m13 == 0.0 && m22 == 1.0 && m23 == 0.0 && m33 == 1.0) && return nothing
        tb_old = Definitions.triclinic_box_from_geom(geom_tri_old, Float64)
        tb_new = Definitions.triclinic_box_from_geom(geom_tri, Float64)
        bid = blockIdx().x - Int32(1)
        if HAS_FREE && bid < nb_free
            i = bid * blockDim().x + threadIdx().x
            i > length(rx) % Int32 && return nothing
            (in_water !== nothing && in_water[i]) && return nothing
            x0 = Float64(rx[i]); y0 = Float64(ry[i]); z0 = Float64(rz[i])
            x, y, z = Definitions.triclinic_wrap(tb_new, muladd(m11, x0, muladd(m12, y0, m13 * z0)), muladd(m22, y0, m23 * z0), m33 * z0)
            rx[i] = T(x); ry[i] = T(y); rz[i] = T(z)
            if HAS_UNW
                ux, uy, uz = un; TU = eltype(ux)
                u0x = Float64(ux[i]); u0y = Float64(uy[i]); u0z = Float64(uz[i])
                ux[i] = TU(muladd(m11, u0x, muladd(m12, u0y, m13 * u0z)))
                uy[i] = TU(muladd(m22, u0y, m23 * u0z)); uz[i] = TU(m33 * u0z)
            end
        elseif HAS_W && bid < nb_free + nb_w
            w = (bid - nb_free) * blockDim().x + threadIdx().x
            w > length(atoms) % Int32 && return nothing
            ids = atoms[w]; f2r, f3r = _baro_load_f23(water_f23, w); f2 = Float64(f2r); f3 = Float64(f3r)
            _baro_tri_scale_water_one!(rx, ry, rz, ids[1], ids[2], ids[3], f2, f3, m11, m12, m13, m22, m23, m33, tb_old, tb_new, Val(true))
            if HAS_UNW
                ux, uy, uz = un
                _baro_tri_scale_water_one!(ux, uy, uz, ids[1], ids[2], ids[3], f2, f3, m11, m12, m13, m22, m23, m33, tb_old, tb_new, Val(false))
            end
        elseif HAS_S
            s = (bid - nb_free - nb_w) * blockDim().x + threadIdx().x
            c_idx, h1, h2, h3, h4, k_bonds = s_topo
            s > length(c_idx) % Int32 && return nothing
            inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = s_invm
            ic = c_idx[s]; k = k_bonds[s]
            j1 = h1[s]; j2 = k >= Int32(2) ? h2[s] : ic; j3 = k >= Int32(3) ? h3[s] : ic; j4 = k >= Int32(4) ? h4[s] : ic
            im_c = Float64(inv_mc[s]); im1 = Float64(inv_mh1[s])
            im2 = k >= Int32(2) ? Float64(inv_mh2[s]) : 1.0
            im3 = k >= Int32(3) ? Float64(inv_mh3[s]) : 1.0
            im4 = k >= Int32(4) ? Float64(inv_mh4[s]) : 1.0
            _baro_tri_scale_star_one!(rx, ry, rz, ic, k, j1, j2, j3, j4, im_c, im1, im2, im3, im4,
                                      m11, m12, m13, m22, m23, m33, tb_old, tb_new, Val(true))
            if HAS_UNW
                ux, uy, uz = un
                _baro_tri_scale_star_one!(ux, uy, uz, ic, k, j1, j2, j3, j4, im_c, im1, im2, im3, im4,
                                          m11, m12, m13, m22, m23, m33, tb_old, tb_new, Val(false))
            end
        end
    end
    return nothing
end
