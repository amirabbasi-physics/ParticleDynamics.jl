# Constraint virial, auxiliary general-cluster kernels (save reference, intramolecular
# virial, molecular scaling), and top-level host launch wrappers covering both star and
# general constraint clusters.

@inline function _virial_edge_dv2_rn(s_dv2, s_rn, eb::Int, e::Int,
                                     a0::Int, u::Int, v::Int, atoms, vx, vy, vz,
                                     dx::Float64, dy::Float64, dz::Float64,
                                     ::Val{HAS_EDGE_BUF}) where {HAS_EDGE_BUF}
    @inbounds if HAS_EDGE_BUF
        return s_dv2[eb + e], s_rn[eb + e]
    else
        gu = atoms[a0 + u]; gv = atoms[a0 + v]
        dvx = Float64(vx[gu]) - Float64(vx[gv])
        dvy = Float64(vy[gu]) - Float64(vy[gv])
        dvz = Float64(vz[gu]) - Float64(vz[gv])
        return fma(dvx, dvx, fma(dvy, dvy, dvz * dvz)), _gen_sqrt64(fma(dx, dx, fma(dy, dy, dz * dz)))
    end
end

@inline function _virial_general_solve!(ox, oy, oz, lx, ly, lz, sb::Int,
                                        s_id, s_dv2, s_rn, eb::Int, ::Val{HAS_EDGE_BUF},
                                        a0::Int, na::Int, e0::Int, ne::Int,
                                        atoms, parent, inv_mass, e1, e2, inv_wsum,
                                        rx, ry, rz, vx, vy, vz, fx, fy, fz,
                                        L64::NTuple{3,Float64}, invL::NTuple{3,Float64},
                                        tol::Float64, maxiter::Int32) where {HAS_EDGE_BUF}
    @inbounds begin
        _unwrap_general_current_inv!(ox, oy, oz, sb, atoms, parent, rx, ry, rz, a0, na, L64, invL)
        for k in 1:na
            j = atoms[a0 + k]; w = inv_mass[a0 + k]
            lx[sb + k] = w * Float64(fx[j])
            ly[sb + k] = w * Float64(fy[j])
            lz[sb + k] = w * Float64(fz[j])
        end
        cluster_sc = 0.0
        for e in 1:ne
            u = Int(e1[e0 + e]); v = Int(e2[e0 + e])
            su = sb + u; sv = sb + v
            gu = atoms[a0 + u]; gv = atoms[a0 + v]
            dx = ox[su] - ox[sv]; dy = oy[su] - oy[sv]; dz = oz[su] - oz[sv]
            dax = lx[su] - lx[sv]; day = ly[su] - ly[sv]; daz = lz[su] - lz[sv]
            dvx = Float64(vx[gu]) - Float64(vx[gv])
            dvy = Float64(vy[gu]) - Float64(vy[gv])
            dvz = Float64(vz[gu]) - Float64(vz[gv])
            r2 = fma(dx, dx, fma(dy, dy, dz * dz))
            da2 = fma(dax, dax, fma(day, day, daz * daz))
            dv2 = fma(dvx, dvx, fma(dvy, dvy, dvz * dvz))
            rn = _gen_sqrt64(r2)
            sc_e = fma(rn, _gen_sqrt64(da2), dv2)
            sc_e > cluster_sc && (cluster_sc = sc_e)
            if HAS_EDGE_BUF
                s_rn[eb + e] = rn
                s_dv2[eb + e] = dv2
                s_id[eb + e] = (isfinite(r2) && r2 > 0.0) ? (inv_wsum[e0 + e] * _gen_inv64(r2)) : 0.0
            end
        end

        ok = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                u = Int(e1[e0 + e]); v = Int(e2[e0 + e])
                su = sb + u; sv = sb + v
                dx = ox[su] - ox[sv]; dy = oy[su] - oy[sv]; dz = oz[su] - oz[sv]
                axu = lx[su]; ayu = ly[su]; azu = lz[su]
                axv = lx[sv]; ayv = ly[sv]; azv = lz[sv]
                dax = axu - axv; day = ayu - ayv; daz = azu - azv
                dv2, rn = _virial_edge_dv2_rn(s_dv2, s_rn, eb, e, a0, u, v, atoms, vx, vy, vz, dx, dy, dz, Val(HAS_EDGE_BUF))
                res = -(fma(dx, dax, fma(dy, day, dz * daz)) + dv2)
                da2 = fma(dax, dax, fma(day, day, daz * daz))
                sc = max(fma(rn, _gen_sqrt64(da2), dv2), cluster_sc)
                if !(isfinite(res) && isfinite(sc))
                    step_ok = false; all_ok = false; break
                end
                need = sc > 0.0 ? (abs(res) > tol * sc) : (res != 0.0)
                if need
                    all_ok = false
                    id = if HAS_EDGE_BUF
                        s_id[eb + e]
                    else
                        r2 = fma(dx, dx, fma(dy, dy, dz * dz))
                        (isfinite(r2) && r2 > 0.0) ? (inv_wsum[e0 + e] * _gen_inv64(r2)) : 0.0
                    end
                    if !(isfinite(id) && id > 0.0)
                        step_ok = false; break
                    end
                    dlam = res * id
                    wul = inv_mass[a0 + u] * dlam; wvl = inv_mass[a0 + v] * dlam
                    lx[su] = fma(wul, dx, axu); ly[su] = fma(wul, dy, ayu); lz[su] = fma(wul, dz, azu)
                    lx[sv] = fma(-wvl, dx, axv); ly[sv] = fma(-wvl, dy, ayv); lz[sv] = fma(-wvl, dz, azv)
                end
            end
            step_ok || break
            if all_ok
                ok = true; break
            end
        end
        if !ok && step_ok
            all_ok = true
            for e in 1:ne
                u = Int(e1[e0 + e]); v = Int(e2[e0 + e])
                su = sb + u; sv = sb + v
                dx = ox[su] - ox[sv]; dy = oy[su] - oy[sv]; dz = oz[su] - oz[sv]
                dax = lx[su] - lx[sv]; day = ly[su] - ly[sv]; daz = lz[su] - lz[sv]
                dv2, rn = _virial_edge_dv2_rn(s_dv2, s_rn, eb, e, a0, u, v, atoms, vx, vy, vz, dx, dy, dz, Val(HAS_EDGE_BUF))
                res = -(fma(dx, dax, fma(dy, day, dz * daz)) + dv2)
                da2 = fma(dax, dax, fma(day, day, daz * daz))
                sc = max(fma(rn, _gen_sqrt64(da2), dv2), cluster_sc)
                good = isfinite(res) && isfinite(sc) && (sc > 0.0 ? (abs(res) <= tol * sc) : (res == 0.0))
                if !good
                    all_ok = false; break
                end
            end
            ok = all_ok
        end
        wxx = 0.0; wyy = 0.0; wzz = 0.0; wxy = 0.0; wxz = 0.0; wyz = 0.0
        if ok
            for k in 2:na
                j = atoms[a0 + k]
                mk = _gen_inv64(inv_mass[a0 + k])
                fcx = fma(lx[sb + k], mk, -Float64(fx[j]))
                fcy = fma(ly[sb + k], mk, -Float64(fy[j]))
                fcz = fma(lz[sb + k], mk, -Float64(fz[j]))
                rxk = ox[sb + k]; ryk = oy[sb + k]; rzk = oz[sb + k]
                wxx = fma(rxk, fcx, wxx); wyy = fma(ryk, fcy, wyy); wzz = fma(rzk, fcz, wzz)
                wxy = fma(rxk, fcy, wxy); wxz = fma(rxk, fcz, wxz); wyz = fma(ryk, fcz, wyz)
            end
        end
        return (wxx, wyy, wzz, wxy, wxz, wyz), ok
    end
end

function _virial_general_kernel!(out, out_offset::Int32, gtopo, gbufs,
                                 status, status_offset::Int32, r, v, f, box,
                                 tol::Float64, maxiter::Int32, ::Val{BY_ATOM}) where {BY_ATOM}
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, _, _, inv_wsum = gtopo
    _, _, _, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v; fx, fy, fz = f
    T = eltype(out)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))

    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    active = g <= length(atom_off)
    na = active ? @inbounds(Int(atom_len[g])) : 0
    ne = active ? @inbounds(Int(edge_len[g])) : 0
    eligible = active && na <= GEN_MAX_SMEM_ATOMS && ne <= GEN_MAX_SMEM_EDGES
    want_a = eligible ? Int32(na) : Int32(0)
    want_e = eligible ? Int32(ne) : Int32(0)
    invL, excl_a, excl_e = _block_box_and_scan2(L64, want_a, want_e)

    s_ox  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_oy  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_oz  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_lx  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_ly  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_lz  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_ATOMS)
    s_id  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_EDGES)
    s_dv2 = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_EDGES)
    s_rn  = CuStaticSharedArray(Float64, GEN_VIRIAL_SMEM_EDGES)

    active || return nothing
    use_smem = eligible && (excl_a + want_a <= Int32(GEN_VIRIAL_SMEM_ATOMS)) &&
               (excl_e + want_e <= Int32(GEN_VIRIAL_SMEM_EDGES))
    a0 = @inbounds Int(atom_off[g]); e0 = @inbounds Int(edge_off[g])
    atoms_c = CUDA.Const(atoms); parent_c = CUDA.Const(parent)
    invm_c = CUDA.Const(inv_mass); e1_c = CUDA.Const(e1); e2_c = CUDA.Const(e2)
    invw_c = CUDA.Const(inv_wsum)

    w, ok = if use_smem
        _virial_general_solve!(s_ox, s_oy, s_oz, s_lx, s_ly, s_lz, Int(excl_a),
                               s_id, s_dv2, s_rn, Int(excl_e), Val(true),
                               a0, na, e0, ne, atoms_c, parent_c, invm_c, e1_c, e2_c, invw_c,
                               rx, ry, rz, vx, vy, vz, fx, fy, fz, L64, invL, tol, maxiter)
    else
        _virial_general_solve!(ox, oy, oz, lx, ly, lz, a0,
                               s_id, s_dv2, s_rn, 0, Val(false),
                               a0, na, e0, ne, atoms_c, parent_c, invm_c, e1_c, e2_c, invw_c,
                               rx, ry, rz, vx, vy, vz, fx, fy, fz, L64, invL, tol, maxiter)
    end
    @inbounds begin
        status[Int(status_offset) + Int(g)] = ok ? Int32(0) : Int32(3)
        row = BY_ATOM ? Int(atoms_c[a0 + 1]) : (Int(out_offset) + Int(g))
        out[row, 1] = T(w[1]); out[row, 2] = T(w[2]); out[row, 3] = T(w[3])
        out[row, 4] = T(w[4]); out[row, 5] = T(w[5]); out[row, 6] = T(w[6])
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Reference save, intramolecular virial, and molecular scaling kernels
# ------------------------------------------------------------------------------

function _save_general_kernel!(refs, atoms, r)
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    k > length(atoms) && return nothing
    @inbounds begin
        j = atoms[k]
        ref_x[k] = Float64(rx[j]); ref_y[k] = Float64(ry[j]); ref_z[k] = Float64(rz[j])
    end
    return nothing
end

function _intramolecular_general_kernel!(out, out_offset::Int32, gtopo, gbufs, r, f, box)
    atom_off, atom_len, _, _, atoms, parent, inv_mass = gtopo
    _, _, _, ox, oy, oz = gbufs
    rx, ry, rz = r; fx, fy, fz = f
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    invL = _load_inv_box(L64)
    L1, L2, L3 = L64; iL1, iL2, iL3 = invL
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = _gen_inv64(inv_mass[a0 + 1])
        cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            xk = ox[a0 + p] + _mic_inv(Float64(rx[jk]) - Float64(rx[jp]), L1, iL1)
            yk = oy[a0 + p] + _mic_inv(Float64(ry[jk]) - Float64(ry[jp]), L2, iL2)
            zk = oz[a0 + p] + _mic_inv(Float64(rz[jk]) - Float64(rz[jp]), L3, iL3)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = _gen_inv64(inv_mass[a0 + k])
            mtot += mk; cx = fma(mk, xk, cx); cy = fma(mk, yk, cy); cz = fma(mk, zk, cz)
        end
        inv_mtot = _gen_inv64(mtot)
        cx *= inv_mtot; cy *= inv_mtot; cz *= inv_mtot
        acc = 0.0
        for k in 1:na
            j = atoms[a0 + k]
            acc = fma(ox[a0 + k] - cx, Float64(fx[j]),
                  fma(oy[a0 + k] - cy, Float64(fy[j]),
                  fma(oz[a0 + k] - cz, Float64(fz[j]), acc)))
        end
        out[Int(out_offset) + Int(g)] = acc
    end
    return nothing
end

function _scale_general_kernel!(r, gtopo, gbufs,
                                s::NTuple{3,Float64}, Lold::NTuple{3,Float64},
                                Lnew::NTuple{3,Float64}, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass = gtopo
    _, _, _, ox, oy, oz = gbufs
    T = eltype(rx)
    sinv = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x
    @inbounds if blockDim().x >= Int32(6)
        tid == Int32(1) && (sinv[1] = inv(Lold[1]))
        tid == Int32(2) && (sinv[2] = inv(Lold[2]))
        tid == Int32(3) && (sinv[3] = inv(Lold[3]))
        tid == Int32(4) && (sinv[4] = inv(Lnew[1]))
        tid == Int32(5) && (sinv[5] = inv(Lnew[2]))
        tid == Int32(6) && (sinv[6] = inv(Lnew[3]))
    elseif tid == Int32(1)
        sinv[1] = inv(Lold[1]); sinv[2] = inv(Lold[2]); sinv[3] = inv(Lold[3])
        sinv[4] = inv(Lnew[1]); sinv[5] = inv(Lnew[2]); sinv[6] = inv(Lnew[3])
    end
    sync_threads()
    @inbounds begin
        iLo1 = sinv[1]; iLo2 = sinv[2]; iLo3 = sinv[3]
        iLn1 = sinv[4]; iLn2 = sinv[5]; iLn3 = sinv[6]
    end
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0x = Float64(rx[j0]); r0y = Float64(ry[j0]); r0z = Float64(rz[j0])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = _gen_inv64(inv_mass[a0 + 1]); cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp])
            dy = Float64(ry[jk]) - Float64(ry[jp])
            dz = Float64(rz[jk]) - Float64(rz[jp])
            xk = ox[a0 + p] + (WRAP ? _mic_inv(dx, Lold[1], iLo1) : dx)
            yk = oy[a0 + p] + (WRAP ? _mic_inv(dy, Lold[2], iLo2) : dy)
            zk = oz[a0 + p] + (WRAP ? _mic_inv(dz, Lold[3], iLo3) : dz)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = _gen_inv64(inv_mass[a0 + k])
            mtot += mk; cx = fma(mk, xk, cx); cy = fma(mk, yk, cy); cz = fma(mk, zk, cz)
        end
        inv_mtot = _gen_inv64(mtot)
        com_x = fma(cx, inv_mtot, r0x); com_y = fma(cy, inv_mtot, r0y); com_z = fma(cz, inv_mtot, r0z)
        dx_s = (s[1] - 1.0) * com_x; dy_s = (s[2] - 1.0) * com_y; dz_s = (s[3] - 1.0) * com_z
        for k in 1:na
            j = atoms[a0 + k]
            px = r0x + ox[a0 + k] + dx_s
            py = r0y + oy[a0 + k] + dy_s
            pz = r0z + oz[a0 + k] + dz_s
            rx[j] = T(WRAP ? _mic_inv(px, Lnew[1], iLn1) : px)
            ry[j] = T(WRAP ? _mic_inv(py, Lnew[2], iLn2) : py)
            rz[j] = T(WRAP ? _mic_inv(pz, Lnew[3], iLn3) : pz)
        end
    end
    return nothing
end

# ==============================================================================
# Top-level host launch wrappers
# ==============================================================================

function save_reference!(ws::ConstraintClusterWorkspace, rx, ry, rz)
    _validate_buffers(ws, (rx, ry, rz))
    r = (rx, ry, rz)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _save_star_kernel!(star_refs(s), star_topo(s), r)
    end
    g = ws.general
    if g.n > 0
        thr_a = g.total_atoms <= 32 ? 32 : (g.total_atoms <= 64 ? 64 : 128)
        @cuda threads=thr_a blocks=cld(g.total_atoms, thr_a) _save_general_kernel!(gen_refs(g), g.atoms, r)
    end
    ws.reference_ready = true
    return ws
end

function _launch_shake_stars_direct!(s::StarClusterData, dsqs, invm, status, r, v, u, L, ctrl,
                                     f64::Val, ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    topo = star_topo(s)
    refs = star_refs(s)
    n123 = s.k_offsets[4] - 1
    if n123 > 0
        @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _shake_star123_kernel!(
            topo, dsqs, invm, refs, status, r, v, u, L, ctrl, nothing,
            Int32(n123), f64, Val(UPDATE_V), Val(UNWRAP), Val(false))
    end
    s4, n4 = star_range(s, 4)
    if n4 > 0
        @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _shake_star4_kernel!(
            topo, dsqs, invm, refs, status, r, v, u, L, ctrl, nothing,
            Int32(s4), Int32(n4), f64, Val(UPDATE_V), Val(UNWRAP), Val(false))
    end
    return nothing
end

function _launch_rattle_stars_direct!(s::StarClusterData, invm, status, r, v, L, f64::Val)
    topo = star_topo(s)
    refs = star_refs(s)
    n123 = s.k_offsets[4] - 1
    if n123 > 0
        @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _rattle_star123_kernel!(
            topo, invm, refs, status, r, v, L, nothing,
            Int32(n123), f64, Val(false), Val(false))
    end
    s4, n4 = star_range(s, 4)
    if n4 > 0
        @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _rattle_star4_kernel!(
            topo, invm, refs, status, r, v, L, nothing,
            Int32(s4), Int32(n4), f64, Val(false), Val(false))
    end
    return nothing
end

function _launch_shake_clusters!(ws::ConstraintClusterWorkspace, r, v, u, L,
                                 ctrl::Tuple{Float64,Int32,Float64},
                                 ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    s = ws.stars
    if s.n > 0
        if use_high_precision(ws)
            _launch_shake_stars_direct!(s, star_dsq(s), star_invm(s), ws.status, r, v, u, L, ctrl,
                                        Val(true), Val(UPDATE_V), Val(UNWRAP))
        else
            _launch_shake_stars_direct!(s, star_dsq32(s), star_invm32(s), ws.status, r, v, u, L, ctrl,
                                        Val(false), Val(UPDATE_V), Val(UNWRAP))
        end
    end
    g = ws.general
    if g.n > 0
        thr, bl = gen_launch_cfg(g)
        @cuda threads=thr blocks=bl _shake_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, u, L, ctrl, Val(UPDATE_V), Val(UNWRAP))
    end
    ws.reference_ready = false
    check_status(ws)
    return nothing
end

function project_positions!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, box;
                            unwrapped=nothing) where {T}
    _validate_buffers(ws, (rx, ry, rz))
    L = _cluster_box(ws, box)
    u = unwrapped === nothing ? (rx, ry, rz) : unwrapped
    length(u) == 3 || throw(ArgumentError("Expected three unwrapped coordinate buffers"))
    _validate_unwrap_buffers(ws, u)
    save_reference!(ws, rx, ry, rz)
    r = (rx, ry, rz)
    ctrl = (ws.tolerance, ws.maxiter, 1.0)
    return _launch_shake_clusters!(ws, r, r, u, L, ctrl, Val(false), Val(unwrapped !== nothing))
end

function constrain_positions!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, vx, vy, vz, box, h;
                              unwrapped=nothing) where {T}
    h64 = Float64(h)
    (h64 > 0.0 && isfinite(h64)) || throw(ArgumentError("Constraint drift interval must be positive and finite"))
    ws.reference_ready || throw(ArgumentError("Save constraint reference coordinates before each drift"))
    _validate_buffers(ws, (rx, ry, rz, vx, vy, vz))
    L = _cluster_box(ws, box)
    u = unwrapped === nothing ? (rx, ry, rz) : unwrapped
    length(u) == 3 || throw(ArgumentError("Expected three unwrapped coordinate buffers"))
    _validate_unwrap_buffers(ws, u)
    r = (rx, ry, rz); v = (vx, vy, vz)
    ctrl = (ws.tolerance, ws.maxiter, h64)
    return _launch_shake_clusters!(ws, r, v, u, L, ctrl, Val(true), Val(unwrapped !== nothing))
end

function constrain_velocities!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, vx, vy, vz, box) where {T}
    _validate_buffers(ws, (rx, ry, rz, vx, vy, vz))
    L = _cluster_box(ws, box)
    r = (rx, ry, rz); v = (vx, vy, vz)
    s = ws.stars
    if s.n > 0
        if use_high_precision(ws)
            _launch_rattle_stars_direct!(s, star_invm(s), ws.status, r, v, L, Val(true))
        else
            _launch_rattle_stars_direct!(s, star_invm32(s), ws.status, r, v, L, Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        thr, bl = gen_launch_cfg(g)
        @cuda threads=thr blocks=bl _rattle_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, L, ws.tolerance, ws.maxiter)
    end
    check_status(ws)
    return nothing
end

function _validate_force_buffers(ws::ConstraintClusterWorkspace{T}, arrays) where {T}
    all(a -> length(a) == ws.nparticles && (eltype(a) === T || (T === Float64 && eltype(a) === Float32)), arrays) ||
        throw(ArgumentError("Constraint force buffers must match the workspace particle count and use state or Float32 precision"))
    return nothing
end

function constraint_virial!(out, ws::ConstraintClusterWorkspace, r, v, f, box)
    _validate_buffers(ws, (r..., v...))
    _validate_force_buffers(ws, f)
    size(out) == (ws.n_clusters, 6) || throw(ArgumentError("Invalid constraint virial buffer"))
    L = _cluster_box(ws, box)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _virial_star_kernel!(
            out, star_topo(s), star_invm(s), ws.status, r, v, f, L, Val(false))
    end
    g = ws.general
    if g.n > 0
        thr, bl = gen_launch_cfg(g)
        @cuda threads=thr blocks=bl _virial_general_kernel!(
            out, Int32(s.n), gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, f, L, ws.tolerance, ws.maxiter, Val(false))
    end
    check_status(ws)
    return out
end

function intramolecular_virial_trace(ws::ConstraintClusterWorkspace, r, f, box)
    _validate_buffers(ws, r)
    _validate_force_buffers(ws, f)
    L = _cluster_box(ws, box)
    out = CUDA.zeros(Float64, ws.n_clusters)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _intramolecular_star_kernel!(
            out, star_topo(s), star_invm(s), r, f, L)
    end
    g = ws.general
    if g.n > 0
        thr, bl = gen_launch_cfg(g)
        @cuda threads=thr blocks=bl _intramolecular_general_kernel!(
            out, Int32(s.n), gen_topo(g), gen_bufs(g), r, f, L)
    end
    return Base.sum(out)
end

function scale_clusters!(ws::ConstraintClusterWorkspace, x, y, z, s_scale, Lold, Lnew, wrap::Bool)
    s64 = (Float64(s_scale[1]), Float64(s_scale[2]), Float64(s_scale[3]))
    Lo64 = (Float64(Lold[1]), Float64(Lold[2]), Float64(Lold[3]))
    Ln64 = (Float64(Lnew[1]), Float64(Lnew[2]), Float64(Lnew[3]))
    r = (x, y, z)
    st = ws.stars
    if st.n > 0
        @cuda threads=128 blocks=cld(st.n, 128) _scale_star_kernel!(
            r, star_topo(st), star_invm(st), s64, Lo64, Ln64, Val(wrap))
    end
    g = ws.general
    if g.n > 0
        thr, bl = gen_launch_cfg(g)
        @cuda threads=thr blocks=bl _scale_general_kernel!(
            r, gen_topo(g), gen_bufs(g), s64, Lo64, Ln64, Val(wrap))
    end
    return nothing
end

# Generic `slot_of`-coalesced star-cluster ordering (Component 11.3):
# sorts each k-degree range `k_offsets[k]:(k_offsets[k+1]-1)` by `slot_of[c_idx[i]]`
# while preserving `k_offsets` strictly invariant for warp-cooperative `k=1..4` kernels.
function _slot_order_star_perm(c_idx_h::AbstractVector{Int32},
                               k_offsets::NTuple{5,Int},
                               slot_of_h::AbstractVector{Int32})
    n = length(c_idx_h)
    perm = Vector{Int32}(undef, n)
    @inbounds for k in 1:4
        lo = k_offsets[k]; hi = k_offsets[k + 1] - 1
        lo <= hi || continue
        m = hi - lo + 1
        keys = Vector{Int32}(undef, m)
        for t in 1:m
            keys[t] = slot_of_h[Int(c_idx_h[lo + t - 1])]
        end
        sp = sortperm(keys)
        for t in 1:m
            perm[lo + t - 1] = Int32(lo + sp[t] - 1)
        end
    end
    return perm
end

function _cc_gather_vec_kernel!(dst, src, perm)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(perm) && (@inbounds dst[i] = src[perm[i]])
    return nothing
end

function _cc_gather_mat5_kernel!(dst, src, perm)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= length(perm)
        @inbounds begin
            p = perm[i]
            for c in 1:size(dst, 2)
                dst[i, c] = src[p, c]
            end
        end
    end
    return nothing
end

function _cc_apply_perm_vec!(v::CuVector, perm::CuVector{Int32})
    n = length(perm); n == 0 && return v
    tmp = similar(v)
    @cuda threads=256 blocks=cld(n, 256) _cc_gather_vec_kernel!(tmp, v, perm)
    copyto!(v, tmp)
    CUDA.unsafe_free!(tmp)
    return v
end

function _cc_apply_perm_mat!(m::CuMatrix, perm::CuVector{Int32})
    n = length(perm); n == 0 && return m
    tmp = similar(m)
    @cuda threads=256 blocks=cld(n, 256) _cc_gather_mat5_kernel!(tmp, m, perm)
    copyto!(m, tmp)
    CUDA.unsafe_free!(tmp)
    return m
end

"""
    reorder_clusters_by_slot!(ws::ConstraintClusterWorkspace, slot_of) -> ws

Spatially order star clusters within each `k ∈ 1..4` degree slice by
`slot_of[center]` (preserving `ws.stars.k_offsets`) for coalesced `fc_i64` and
`posq` memory accesses on cluster rebuilds.
"""
function reorder_clusters_by_slot!(ws::ConstraintClusterWorkspace, slot_of)
    s = ws.stars
    (slot_of === nothing || s.n <= 1) && return ws
    perm_h = _slot_order_star_perm(Array(s.c_idx), s.k_offsets, Array(slot_of))
    is_id = true
    @inbounds for i in eachindex(perm_h)
        if perm_h[i] != Int32(i)
            is_id = false; break
        end
    end
    is_id && return ws
    perm_d = CuArray(perm_h)
    for arr in (s.c_idx, s.h1, s.h2, s.h3, s.h4, s.k_bonds,
                s.d1_sq, s.d2_sq, s.d3_sq, s.d4_sq,
                s.inv_mc, s.inv_mh1, s.inv_mh2, s.inv_mh3, s.inv_mh4,
                s.d1_sq32, s.d2_sq32, s.d3_sq32, s.d4_sq32,
                s.inv_mc32, s.inv_mh1_32, s.inv_mh2_32, s.inv_mh3_32, s.inv_mh4_32,
                s.d1_sq_ff, s.d2_sq_ff, s.d3_sq_ff, s.d4_sq_ff,
                s.inv_mc_ff, s.inv_mh1_ff, s.inv_mh2_ff, s.inv_mh3_ff, s.inv_mh4_ff)
        _cc_apply_perm_vec!(arr, perm_d)
    end
    _cc_apply_perm_mat!(s.ref_x, perm_d)
    _cc_apply_perm_mat!(s.ref_y, perm_d)
    _cc_apply_perm_mat!(s.ref_z, perm_d)
    CUDA.unsafe_free!(perm_d)
    return ws
end
