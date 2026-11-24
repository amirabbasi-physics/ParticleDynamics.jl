# CUDA kernels for general connected constraint clusters (chains, rings, degree >= 5)
# and top-level host launch wrappers covering both star and general clusters.

@inline function _unwrap_general_current!(ox, oy, oz, atoms, parent, rx, ry, rz,
                                          a0::Int, na::Int, L64::NTuple{3,Float64})
    @inbounds begin
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            ox[a0 + k] = ox[a0 + p] + _mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
            oy[a0 + k] = oy[a0 + p] + _mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
            oz[a0 + k] = oz[a0 + p] + _mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
        end
    end
    return nothing
end

function _save_general_kernel!(refs, atoms, r)
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k > length(atoms) && return nothing
    @inbounds begin
        j = atoms[k]
        ref_x[k] = Float64(rx[j]); ref_y[k] = Float64(ry[j]); ref_z[k] = Float64(rz[j])
    end
    return nothing
end

function _shake_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                r, v, u, box, ctrl::Tuple{Float64,Int32,Float64},
                                ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, d_sq = gtopo
    ref_x, ref_y, ref_z, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    tol, maxiter, h = ctrl
    T = eltype(rx)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    inv_h = UPDATE_V ? (1.0 / h) : 0.0
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        r0x = ref_x[a0 + 1]; r0y = ref_y[a0 + 1]; r0z = ref_z[a0 + 1]
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            ox[a0 + k] = ox[a0 + p] + _mic64(ref_x[a0 + k] - ref_x[a0 + p], L64[1])
            oy[a0 + k] = oy[a0 + p] + _mic64(ref_y[a0 + k] - ref_y[a0 + p], L64[2])
            oz[a0 + k] = oz[a0 + p] + _mic64(ref_z[a0 + k] - ref_z[a0 + p], L64[3])
        end
        for k in 1:na
            j = atoms[a0 + k]
            lx[a0 + k] = ox[a0 + k] + _mic64(Float64(rx[j]) - ref_x[a0 + k], L64[1])
            ly[a0 + k] = oy[a0 + k] + _mic64(Float64(ry[j]) - ref_y[a0 + k], L64[2])
            lz[a0 + k] = oz[a0 + k] + _mic64(Float64(rz[j]) - ref_z[a0 + k], L64[3])
        end
        ok = false
        for it in Int32(0):maxiter
            max_err = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = lx[uu] - lx[vv]; dy = ly[uu] - ly[vv]; dz = lz[uu] - lz[vv]
                r2 = dx * dx + dy * dy + dz * dz
                err = abs(r2 / d_sq[e0 + e] - 1.0)
                if !isfinite(err)
                    max_err = Inf
                    break
                end
                err > max_err && (max_err = err)
            end
            isfinite(max_err) || break
            if max_err <= tol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = lx[uu] - lx[vv]; dy = ly[uu] - ly[vv]; dz = lz[uu] - lz[vv]
                bx = ox[uu] - ox[vv]; by = oy[uu] - oy[vv]; bz = oz[uu] - oz[vv]
                dsq = d_sq[e0 + e]
                diff = dsq - (dx * dx + dy * dy + dz * dz)
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = 2.0 * (wu + wv) * (dx * bx + dy * by + dz * bz)
                if !(isfinite(denom) && abs(denom) > 1e-14 * dsq * (wu + wv))
                    step_ok = false
                    break
                end
                lam = diff / denom
                lx[uu] += (wu * lam) * bx; ly[uu] += (wu * lam) * by; lz[uu] += (wu * lam) * bz
                lx[vv] -= (wv * lam) * bx; ly[vv] -= (wv * lam) * by; lz[vv] -= (wv * lam) * bz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(1)
        ok || return nothing
        for k in 1:na
            j = atoms[a0 + k]
            tx = ox[a0 + k] + _mic64(Float64(rx[j]) - ref_x[a0 + k], L64[1])
            ty = oy[a0 + k] + _mic64(Float64(ry[j]) - ref_y[a0 + k], L64[2])
            tz = oz[a0 + k] + _mic64(Float64(rz[j]) - ref_z[a0 + k], L64[3])
            ddx = lx[a0 + k] - tx; ddy = ly[a0 + k] - ty; ddz = lz[a0 + k] - tz
            rx[j] = T(_mic64(r0x + lx[a0 + k], L64[1]))
            ry[j] = T(_mic64(r0y + ly[a0 + k], L64[2]))
            rz[j] = T(_mic64(r0z + lz[a0 + k], L64[3]))
            if UPDATE_V
                vx[j] = T(Float64(vx[j]) + ddx * inv_h)
                vy[j] = T(Float64(vy[j]) + ddy * inv_h)
                vz[j] = T(Float64(vz[j]) + ddz * inv_h)
            end
            if UNWRAP
                rxu[j] = T(Float64(rxu[j]) + ddx)
                ryu[j] = T(Float64(ryu[j]) + ddy)
                rzu[j] = T(Float64(rzu[j]) + ddz)
            end
        end
    end
    return nothing
end

function _rattle_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                 r, v, box, tol::Float64, maxiter::Int32)
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, d_sq = gtopo
    _, _, _, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        _unwrap_general_current!(ox, oy, oz, atoms, parent, rx, ry, rz, a0, na, L64)
        vmax = 0.0
        for k in 1:na
            j = atoms[a0 + k]
            vxk = Float64(vx[j]); vyk = Float64(vy[j]); vzk = Float64(vz[j])
            lx[a0 + k] = vxk; ly[a0 + k] = vyk; lz[a0 + k] = vzk
            vm = sqrt(vxk * vxk + vyk * vyk + vzk * vzk)
            vm > vmax && (vmax = vm)
        end
        vtol = tol * vmax
        ok = false
        for it in Int32(0):maxiter
            max_err = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dvx = lx[uu] - lx[vv]; dvy = ly[uu] - ly[vv]; dvz = lz[uu] - lz[vv]
                dot_rv = dx * dvx + dy * dvy + dz * dvz
                err = abs(dot_rv) / sqrt(d_sq[e0 + e])
                if !isfinite(err)
                    max_err = Inf
                    break
                end
                err > max_err && (max_err = err)
            end
            isfinite(max_err) || break
            if max_err <= vtol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dvx = lx[uu] - lx[vv]; dvy = ly[uu] - ly[vv]; dvz = lz[uu] - lz[vv]
                r2 = dx * dx + dy * dy + dz * dz
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = (wu + wv) * r2
                if !(isfinite(denom) && denom > 0.0)
                    step_ok = false
                    break
                end
                mu = -(dx * dvx + dy * dvy + dz * dvz) / denom
                lx[uu] += (wu * mu) * dx; ly[uu] += (wu * mu) * dy; lz[uu] += (wu * mu) * dz
                lx[vv] -= (wv * mu) * dx; ly[vv] -= (wv * mu) * dy; lz[vv] -= (wv * mu) * dz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(2)
        ok || return nothing
        for k in 1:na
            j = atoms[a0 + k]
            vx[j] = T(lx[a0 + k]); vy[j] = T(ly[a0 + k]); vz[j] = T(lz[a0 + k])
        end
    end
    return nothing
end

function _virial_general_kernel!(out, out_offset::Int32, gtopo, gbufs,
                                 status, status_offset::Int32, r, v, f, box,
                                 tol::Float64, maxiter::Int32, ::Val{BY_ATOM}) where {BY_ATOM}
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, _ = gtopo
    _, _, _, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v; fx, fy, fz = f
    T = eltype(out)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        _unwrap_general_current!(ox, oy, oz, atoms, parent, rx, ry, rz, a0, na, L64)
        for k in 1:na
            j = atoms[a0 + k]; w = inv_mass[a0 + k]
            lx[a0 + k] = w * Float64(fx[j])
            ly[a0 + k] = w * Float64(fy[j])
            lz[a0 + k] = w * Float64(fz[j])
        end
        cluster_sc = 0.0
        for e in 1:ne
            uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
            gu = atoms[uu]; gv = atoms[vv]
            dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
            dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
            dvx = Float64(vx[gu]) - Float64(vx[gv])
            dvy = Float64(vy[gu]) - Float64(vy[gv])
            dvz = Float64(vz[gu]) - Float64(vz[gv])
            r_norm = sqrt(dx * dx + dy * dy + dz * dz)
            da_norm = sqrt(dax * dax + day * day + daz * daz)
            sc_e = r_norm * da_norm + (dvx * dvx + dvy * dvy + dvz * dvz)
            sc_e > cluster_sc && (cluster_sc = sc_e)
        end
        ok = false
        for it in Int32(0):maxiter
            max_rel = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                gu = atoms[uu]; gv = atoms[vv]
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
                dvx = Float64(vx[gu]) - Float64(vx[gv])
                dvy = Float64(vy[gu]) - Float64(vy[gv])
                dvz = Float64(vz[gu]) - Float64(vz[gv])
                res = -(dx * dax + dy * day + dz * daz + dvx * dvx + dvy * dvy + dvz * dvz)
                sc = max(sqrt(dx * dx + dy * dy + dz * dz) * sqrt(dax * dax + day * day + daz * daz) +
                         (dvx * dvx + dvy * dvy + dvz * dvz), cluster_sc)
                rel = sc > 0.0 ? (abs(res) / sc) : (res == 0.0 ? 0.0 : Inf)
                if !isfinite(rel)
                    max_rel = Inf
                    break
                end
                rel > max_rel && (max_rel = rel)
            end
            isfinite(max_rel) || break
            if max_rel <= tol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                gu = atoms[uu]; gv = atoms[vv]
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
                dvx = Float64(vx[gu]) - Float64(vx[gv])
                dvy = Float64(vy[gu]) - Float64(vy[gv])
                dvz = Float64(vz[gu]) - Float64(vz[gv])
                r2 = dx * dx + dy * dy + dz * dz
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = (wu + wv) * r2
                if !(isfinite(denom) && denom > 0.0)
                    step_ok = false
                    break
                end
                dlam = -(dx * dax + dy * day + dz * daz + dvx * dvx + dvy * dvy + dvz * dvz) / denom
                lx[uu] += (wu * dlam) * dx; ly[uu] += (wu * dlam) * dy; lz[uu] += (wu * dlam) * dz
                lx[vv] -= (wv * dlam) * dx; ly[vv] -= (wv * dlam) * dy; lz[vv] -= (wv * dlam) * dz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(3)
        wxx = 0.0; wyy = 0.0; wzz = 0.0; wxy = 0.0; wxz = 0.0; wyz = 0.0
        if ok
            for k in 2:na
                j = atoms[a0 + k]; w = inv_mass[a0 + k]
                fcx = lx[a0 + k] / w - Float64(fx[j])
                fcy = ly[a0 + k] / w - Float64(fy[j])
                fcz = lz[a0 + k] / w - Float64(fz[j])
                rxk = ox[a0 + k]; ryk = oy[a0 + k]; rzk = oz[a0 + k]
                wxx += rxk * fcx; wyy += ryk * fcy; wzz += rzk * fcz
                wxy += rxk * fcy; wxz += rxk * fcz; wyz += ryk * fcz
            end
        end
        row = BY_ATOM ? Int(atoms[a0 + 1]) : (Int(out_offset) + g)
        out[row, 1] = T(wxx); out[row, 2] = T(wyy); out[row, 3] = T(wzz)
        out[row, 4] = T(wxy); out[row, 5] = T(wxz); out[row, 6] = T(wyz)
    end
    return nothing
end

function _intramolecular_general_kernel!(out, out_offset::Int32, gtopo, gbufs, r, f, box)
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    rx, ry, rz = r; fx, fy, fz = f
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]
        cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            xk = ox[a0 + p] + _mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
            yk = oy[a0 + p] + _mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
            zk = oz[a0 + p] + _mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        cx /= mtot; cy /= mtot; cz /= mtot
        acc = 0.0
        for k in 1:na
            j = atoms[a0 + k]
            acc += (ox[a0 + k] - cx) * Float64(fx[j]) +
                   (oy[a0 + k] - cy) * Float64(fy[j]) +
                   (oz[a0 + k] - cz) * Float64(fz[j])
        end
        out[Int(out_offset) + g] = acc
    end
    return nothing
end

function _scale_general_kernel!(r, gtopo, gbufs,
                                s::NTuple{3,Float64}, Lold::NTuple{3,Float64},
                                Lnew::NTuple{3,Float64}, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    T = eltype(rx)
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0 = _load3(rx, ry, rz, j0)
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp])
            dy = Float64(ry[jk]) - Float64(ry[jp])
            dz = Float64(rz[jk]) - Float64(rz[jp])
            xk = ox[a0 + p] + (WRAP ? _mic64(dx, Lold[1]) : dx)
            yk = oy[a0 + p] + (WRAP ? _mic64(dy, Lold[2]) : dy)
            zk = oz[a0 + p] + (WRAP ? _mic64(dz, Lold[3]) : dz)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        com_x = r0[1] + cx / mtot; com_y = r0[2] + cy / mtot; com_z = r0[3] + cz / mtot
        dx_s = (s[1] - 1.0) * com_x; dy_s = (s[2] - 1.0) * com_y; dz_s = (s[3] - 1.0) * com_z
        for k in 1:na
            j = atoms[a0 + k]
            px = r0[1] + ox[a0 + k] + dx_s
            py = r0[2] + oy[a0 + k] + dy_s
            pz = r0[3] + oz[a0 + k] + dz_s
            rx[j] = T(WRAP ? _wrap_coord64(px, Lnew[1]) : px)
            ry[j] = T(WRAP ? _wrap_coord64(py, Lnew[2]) : py)
            rz[j] = T(WRAP ? _wrap_coord64(pz, Lnew[3]) : pz)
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
        @cuda threads=128 blocks=cld(g.total_atoms, 128) _save_general_kernel!(gen_refs(g), g.atoms, r)
    end
    ws.reference_ready = true
    return ws
end

function _launch_shake_clusters!(ws::ConstraintClusterWorkspace, r, v, u, L,
                                 ctrl::Tuple{Float64,Int32,Float64},
                                 ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    s = ws.stars
    if s.n > 0
        topo = star_topo(s); dsqs = star_dsq(s); invm = star_invm(s); refs = star_refs(s)
        f64 = Val(use_constraint_f64(ws))
        n123 = s.k_offsets[4] - 1
        if n123 > 0
            @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _shake_star123_kernel!(
                topo, dsqs, invm, refs, ws.status, r, v, u, L, ctrl, nothing,
                Int32(n123), f64, Val(UPDATE_V), Val(UNWRAP), Val(false))
        end
        s4, n4 = star_range(s, 4)
        if n4 > 0
            @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _shake_star4_kernel!(
                topo, dsqs, invm, refs, ws.status, r, v, u, L, ctrl, nothing,
                Int32(s4), Int32(n4), f64, Val(UPDATE_V), Val(UNWRAP), Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _shake_general_kernel!(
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
    _validate_buffers(ws, u)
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
    _validate_buffers(ws, u)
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
        topo = star_topo(s); invm = star_invm(s); refs = star_refs(s)
        f64 = Val(use_constraint_f64(ws))
        n123 = s.k_offsets[4] - 1
        if n123 > 0
            @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _rattle_star123_kernel!(
                topo, invm, refs, ws.status, r, v, L, nothing,
                Int32(n123), f64, Val(false), Val(false))
        end
        s4, n4 = star_range(s, 4)
        if n4 > 0
            @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _rattle_star4_kernel!(
                topo, invm, refs, ws.status, r, v, L, nothing,
                Int32(s4), Int32(n4), f64, Val(false), Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _rattle_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, L, ws.tolerance, ws.maxiter)
    end
    check_status(ws)
    return nothing
end

function constraint_virial!(out, ws::ConstraintClusterWorkspace, r, v, f, box)
    _validate_buffers(ws, (r..., v..., f...))
    size(out) == (ws.n_clusters, 6) || throw(ArgumentError("Invalid constraint virial buffer"))
    L = _cluster_box(ws, box)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _virial_star_kernel!(
            out, star_topo(s), star_invm(s), ws.status, r, v, f, L, Val(false))
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _virial_general_kernel!(
            out, Int32(s.n), gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, f, L, ws.tolerance, ws.maxiter, Val(false))
    end
    check_status(ws)
    return out
end

function intramolecular_virial_trace(ws::ConstraintClusterWorkspace, r, f, box)
    _validate_buffers(ws, (r..., f...))
    L = _cluster_box(ws, box)
    out = CUDA.zeros(Float64, ws.n_clusters)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _intramolecular_star_kernel!(
            out, star_topo(s), star_invm(s), r, f, L)
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _intramolecular_general_kernel!(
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
        @cuda threads=128 blocks=cld(g.n, 128) _scale_general_kernel!(
            r, gen_topo(g), gen_bufs(g), s64, Lo64, Ln64, Val(wrap))
    end
    return nothing
end
