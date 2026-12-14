# Included in ParticleDynamics.DeviceEngine (from MCOutOfPlace.jl).
# Anisotropic & triclinic NPT barostats + Component 5 external/aux-DOF traits +
# Component 11.4 MCOutOfPlace fused accept-commit kernel:
#   - Full 6-component molecular virial tensor reduction (`enqueue_virial_tensor_sample!`)
#   - GPU Bernetti–Bussi matrix C-rescale (`:semiisotropic`, `:anisotropic`, `:triclinic`)
#     using exact upper-triangular `exp(Δε)` + Minkowski reduction (`enqueue_aniso_crescale!`)
#   - GPU anisotropic + constant-volume Minkowski-reduced shear MC barostat moves
#   - Guarded traits for `provides_vtrace`, `provides_scalar_energy`,
#     `external_energy_is_volume_invariant`, `enqueue_external_energy!`, `AuxiliaryDOFFeature`
#   - Single-launch `_mc_oop_commit_fused_kernel!` fusing geom/r/wlist/G/dG/error commit.

# ---- Guarded cross-module traits (seamless standalone & merged with engine-wiring) ----
@inline _ext_provides_vtrace(pot) =
    isdefined(SC, :provides_vtrace) ? SC.provides_vtrace(pot) : false
@inline _ext_provides_scalar_energy(pot) =
    isdefined(SC, :provides_scalar_energy) ? SC.provides_scalar_energy(pot) : false
@inline _ext_volume_invariant(pot) =
    isdefined(SC, :external_energy_is_volume_invariant) ? SC.external_energy_is_volume_invariant(pot) : false
@inline _is_aux_dof_feature(f) =
    isdefined(@__MODULE__, :AuxiliaryDOFFeature) && (f isa getfield(@__MODULE__, :AuxiliaryDOFFeature))

@inline function _mc_ext_oop_ok(f)
    f isa ExternalPotentialFeature || return false
    return f.capturable && (_ext_volume_invariant(f.pot) || _ext_provides_scalar_energy(f.pot))
end

@inline function _mc_ext_needs_scalar_trial(run)
    for f in run.features
        if f isa ExternalPotentialFeature && f.capturable &&
           !_ext_volume_invariant(f.pot) && _ext_provides_scalar_energy(f.pot)
            return f
        end
    end
    return nothing
end

function _enqueue_ext_scalar_energy!(f::ExternalPotentialFeature, run, r_trial, geom_trial, E_scalar; launch::Bool=true)
    isdefined(SC, :enqueue_external_energy!) || return nothing
    launch && SC.enqueue_external_energy!(f.pot, run, r_trial, geom_trial, E_scalar)
    return nothing
end

function _aux_mc_save!(run, bar; launch::Bool=true)
    isdefined(@__MODULE__, :mc_save!) || return nothing
    fn = getfield(@__MODULE__, :mc_save!)
    for f in run.features; _is_aux_dof_feature(f) && fn(run, f; launch); end
    return nothing
end
function _aux_mc_restore!(run, bar; launch::Bool=true)
    isdefined(@__MODULE__, :mc_restore!) || return nothing
    fn = getfield(@__MODULE__, :mc_restore!)
    for f in run.features; _is_aux_dof_feature(f) && fn(run, f; launch); end
    return nothing
end
function _aux_mc_scale!(run, bar, geom; launch::Bool=true)
    isdefined(@__MODULE__, :mc_scale!) || return nothing
    fn = getfield(@__MODULE__, :mc_scale!)
    scale = (bar.buf, _MC_SX)
    bar.mode != _MC_MODE_ISO && (scale = (bar.buf, _MC_SX, _MC_SY, _MC_SZ))
    for f in run.features; _is_aux_dof_feature(f) && fn(run, f, scale; launch); end
    return nothing
end

# ---- Device-safe upper-triangular exp(Δε) & Minkowski reduction -----------------------
@inline function _dev_store_geom_tri!(g, ax::Float64, by::Float64, cz::Float64,
                                      bx::Float64, cx::Float64, cy::Float64)
    inv_ax = 1.0 / ax; inv_by = 1.0 / by; inv_cz = 1.0 / cz
    u21 = -bx * inv_ax * inv_by
    u32 = -cy * inv_by * inv_cz
    u31 = (bx * cy - cx * by) * inv_ax * inv_by * inv_cz
    @inbounds begin
        g[1] = ax; g[2] = by; g[3] = cz; g[4] = bx; g[5] = cx; g[6] = cy
        g[7] = inv_ax; g[8] = inv_by; g[9] = inv_cz; g[10] = u21; g[11] = u31; g[12] = u32
    end
    return nothing
end

@inline function _dev_minkowski_reduce_raw(ax::Float64, by::Float64, cz::Float64,
                                           bx::Float64, cx::Float64, cy::Float64)
    k_cb = round(cy / by)
    cx -= k_cb * bx; cy -= k_cb * by
    k_ca = round(cx / ax)
    cx -= k_ca * ax
    k_ba = round(bx / ax)
    bx -= k_ba * ax
    return (ax, by, cz, bx, cx, cy)
end

# ---- Full 6-component molecular virial tensor reduction kernels -----------------------
function _baro_tensor_zero_kernel!(wt, buf)
    t = threadIdx().x
    @inbounds begin
        t <= Int32(6) && (wt[t] = 0.0)
        t == Int32(1) && (buf[_BARO_W] = 0.0)
    end
    return nothing
end

function _baro_tensor_rows_kernel!(wt, virial, fx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if i <= size(virial, 1)
        @inbounds begin
            vb = _find(fx, Val(:vbond))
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

function _baro_tensor_water_kernel!(wt, rx, ry, rz, fx, fy, fz, atoms, water_f23, geom_tri)
    tb = @inbounds Definitions.triclinic_box_from_geom(geom_tri, Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if i <= length(atoms)
        @inbounds begin
            ids = atoms[i]; f2r, f3r = water_f23[i]; f2 = Float64(f2r); f3 = Float64(f3r)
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
    w1, w2, w3, w4, w5, w6 = _block_sum6(w1, w2, w3, w4, w5, w6)
    if threadIdx().x == Int32(1)
        Definitions.@red wt[1] -= w1; Definitions.@red wt[2] -= w2; Definitions.@red wt[3] -= w3
        Definitions.@red wt[4] -= w4; Definitions.@red wt[5] -= w5; Definitions.@red wt[6] -= w6
    end
    return nothing
end

function _baro_tensor_star_cluster_kernel!(wt, r, f, topo, invm, geom_tri)
    rx, ry, rz = r; fx, fy, fz = f
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    tb = @inbounds Definitions.triclinic_box_from_geom(geom_tri, Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if i <= length(c_idx)
        @inbounds begin
            ic = c_idx[i]; k = k_bonds[i]
            mc = 1.0 / inv_mc[i]
            rcx = Float64(rx[ic]); rcy = Float64(ry[ic]); rcz = Float64(rz[ic])
            mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0
            j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
            x1 = Definitions.triclinic_delta(tb, Float64(rx[j1]) - rcx, Float64(ry[j1]) - rcy, Float64(rz[j1]) - rcz)
            mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]
            j2 = ic; x2 = x1; j3 = ic; x3 = x1; j4 = ic; x4 = x1
            if k >= Int32(2)
                j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
                x2 = Definitions.triclinic_delta(tb, Float64(rx[j2]) - rcx, Float64(ry[j2]) - rcy, Float64(rz[j2]) - rcz)
                mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
            end
            if k >= Int32(3)
                j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
                x3 = Definitions.triclinic_delta(tb, Float64(rx[j3]) - rcx, Float64(ry[j3]) - rcy, Float64(rz[j3]) - rcz)
                mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
            end
            if k >= Int32(4)
                j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
                x4 = Definitions.triclinic_delta(tb, Float64(rx[j4]) - rcx, Float64(ry[j4]) - rcy, Float64(rz[j4]) - rcz)
                mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
            end
            invM = inv(mtot); cx *= invM; cy *= invM; cz *= invM
            # Center atom
            fx0 = Float64(fx[ic]); fy0 = Float64(fy[ic]); fz0 = Float64(fz[ic])
            w1 += -cx * fx0; w2 += -cy * fy0; w3 += -cz * fz0
            w4 += -0.5 * (cx * fy0 + cy * fx0); w5 += -0.5 * (cx * fz0 + cz * fx0); w6 += -0.5 * (cy * fz0 + cz * fy0)
            # Neighbors 1..k
            for m in Int32(1):k
                jm = m == Int32(1) ? j1 : (m == Int32(2) ? j2 : (m == Int32(3) ? j3 : j4))
                xm = m == Int32(1) ? x1 : (m == Int32(2) ? x2 : (m == Int32(3) ? x3 : x4))
                dx = xm[1] - cx; dy = xm[2] - cy; dz = xm[3] - cz
                fxm = Float64(fx[jm]); fym = Float64(fy[jm]); fzm = Float64(fz[jm])
                w1 += dx * fxm; w2 += dy * fym; w3 += dz * fzm
                w4 += 0.5 * (dx * fym + dy * fxm); w5 += 0.5 * (dx * fzm + dz * fxm); w6 += 0.5 * (dy * fzm + dz * fym)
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

function enqueue_virial_tensor_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; N = length(run.r[1]); state = ws.state
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_tensor_zero_kernel!, bar.w_tensor, bar.buf)
    launch && k0(state, _baro_tensor_zero_kernel!, bar.w_tensor, bar.buf; threads=32, blocks=1)
    has_w = bar.waters !== nothing && bar.water_f23 !== nothing && length(bar.waters[1]) > 0
    cs = bar.clusters === nothing ? nothing : bar.clusters.stars
    cg = bar.clusters === nothing ? nothing : bar.clusters.general
    has_s = cs !== nothing && cs.n > 0
    nb_row = Int32(cld(max(N, 1), 256))
    nb_w = has_w ? Int32(cld(length(bar.waters[1]), 256)) : Int32(0)
    nb_s = has_s ? Int32(cld(cs.n, 256)) : Int32(0)
    af = (state, _baro_fused_tensor_virial_body_kernel!, bar.w_tensor, run.virial, run.fx, run.r, run.f,
          has_w ? bar.waters[1] : nothing, has_w ? bar.water_f23 : nothing,
          has_s ? CC.star_topo(cs) : nothing, has_s ? CC.star_invm(cs) : nothing,
          bar.geom_triclinic, Int32(N), nb_row, nb_w, Val(has_w), Val(has_s))
    kf = @cuda launch=false NL._device_if_valid!(af...)
    launch && kf(af...; threads=256, blocks=Int(nb_row + nb_w + nb_s))
    if cg !== nothing && cg.n > 0
        a2g = (state, _baro_tensor_general_cluster_kernel!, bar.w_tensor, run.r, run.f,
               CC.gen_topo(cg), CC.gen_bufs(cg), bar.geom_triclinic)
        k2g = @cuda launch=false NL._device_if_valid!(a2g...)
        launch && k2g(a2g...; threads=256, blocks=cld(cg.n, 256))
    end
    return nothing
end

# ---- GPU Bernetti–Bussi matrix C-rescale event & triclinic affine scaling -------------
function _baro_aniso_event_kernel!(buf, wt, geom, geom_tri, geom_tri_old, m_aff, vglobal, state,
                                   mode::Int32, P0::NTuple{6,Float64}, kappa::NTuple{6,Float64},
                                   kT::Float64, tau::Float64, h::Float64, units::Float64,
                                   seed::UInt64, shrink::Float64)
    T = eltype(geom)
    @inbounds begin
        W1 = wt[1]; W2 = wt[2]; W3 = wt[3]; W4 = wt[4]; W5 = wt[5]; W6 = wt[6]
        if vglobal !== nothing
            W1 += Float64(vglobal[1]); W2 += Float64(vglobal[2]); W3 += Float64(vglobal[3])
            if length(vglobal) >= 6
                W4 += Float64(vglobal[4]); W5 += Float64(vglobal[5]); W6 += Float64(vglobal[6])
            end
        end
        ax = geom_tri[1]; by = geom_tri[2]; cz = geom_tri[3]
        bx = geom_tri[4]; cx = geom_tri[5]; cy = geom_tri[6]
        V = ax * by * cz; invV = 1.0 / V
        P1 = (units * kT + W1) * invV; P2 = (units * kT + W2) * invV; P3 = (units * kT + W3) * invV
        P4 = W4 * invV; P5 = W5 * invV; P6 = W6 * invV
        k = unsafe_trunc(UInt64, buf[_BARO_EVENTS])
        w0, w1, w2, w3 = _philox_words(seed, k, 0, _BARO_STREAM)
        R1, R2 = _box_muller(_open01(Float64, w0, w1), _open01(Float64, w2, w3))
        u0, u1, u2, u3 = _philox_words(seed, k, 1, _BARO_STREAM)
        R3, R4 = _box_muller(_open01(Float64, u0, u1), _open01(Float64, u2, u3))
        v0, v1, v2, v3 = _philox_words(seed, k, 2, _BARO_STREAM)
        R5, R6 = _box_muller(_open01(Float64, v0, v1), _open01(Float64, v2, v3))
        e11 = 0.0; e22 = 0.0; e33 = 0.0; e12 = 0.0; e13 = 0.0; e23 = 0.0
        c_fac = h / (3.0 * tau); n_fac = 2.0 * kT * h / (3.0 * V * tau)
        if mode == _CR_MODE_SEMI
            Pxy = 0.5 * (P1 + P2); P0xy = 0.5 * (P0[1] + P0[2]); kxy = 0.5 * (kappa[1] + kappa[2])
            dxy = kxy > 0.0 ? (kxy * c_fac * (Pxy - P0xy) + sqrt(kxy * kT * h / (3.0 * V * tau)) * R1) : 0.0
            dz  = kappa[3] > 0.0 ? (kappa[3] * c_fac * (P3 - P0[3]) + sqrt(kappa[3] * n_fac) * R3) : 0.0
            e11 = dxy; e22 = dxy; e33 = dz
        else
            e11 = kappa[1] > 0.0 ? (kappa[1] * c_fac * (P1 - P0[1]) + sqrt(kappa[1] * n_fac) * R1) : 0.0
            e22 = kappa[2] > 0.0 ? (kappa[2] * c_fac * (P2 - P0[2]) + sqrt(kappa[2] * n_fac) * R2) : 0.0
            e33 = kappa[3] > 0.0 ? (kappa[3] * c_fac * (P3 - P0[3]) + sqrt(kappa[3] * n_fac) * R3) : 0.0
            if mode == _CR_MODE_TRI
                e12 = kappa[4] > 0.0 ? (kappa[4] * c_fac * (P4 - P0[4]) + sqrt(kappa[4] * n_fac) * R4) : 0.0
                e13 = kappa[5] > 0.0 ? (kappa[5] * c_fac * (P5 - P0[5]) + sqrt(kappa[5] * n_fac) * R5) : 0.0
                e23 = kappa[6] > 0.0 ? (kappa[6] * c_fac * (P6 - P0[6]) + sqrt(kappa[6] * n_fac) * R6) : 0.0
            end
        end
        m11, m12, m13, m22, m23, m33 = SC._upper_tri_expm6(e11, e12, e13, e22, e23, e33)
        axn = m11 * ax; bxn = m11 * bx + m12 * by; byn = m22 * by
        cxn = m11 * cx + m12 * cy + m13 * cz; cyn = m22 * cy + m23 * cz; czn = m33 * cz
        if mode == _CR_MODE_TRI
            axn, byn, czn, bxn, cxn, cyn = _dev_minkowski_reduce_raw(axn, byn, czn, bxn, cxn, cyn)
        end
        valid = isfinite(axn) && isfinite(byn) && isfinite(czn) && axn > 0.0 && byn > 0.0 && czn > 0.0 &&
                isfinite(bxn) && isfinite(cxn) && isfinite(cyn)
        if !valid
            if state[NL.DN_ERROR] == Int64(0)
                state[NL.DN_ERROR] = DN_BAROSTAT_ERROR; state[NL.DN_VALID] = Int64(0)
            end
            m_aff[1] = 1.0; m_aff[2] = 0.0; m_aff[3] = 0.0; m_aff[4] = 1.0; m_aff[5] = 0.0; m_aff[6] = 1.0
            buf[_BARO_SX] = 1.0; buf[_BARO_SY] = 1.0; buf[_BARO_SZ] = 1.0; buf[_BARO_NEED_GRID] = 0.0
            return nothing
        end
        buf[_BARO_LOLD] = Float64(geom[1]); buf[_BARO_LOLD + 1] = Float64(geom[2]); buf[_BARO_LOLD + 2] = Float64(geom[3])
        buf[_BARO_L64] = axn; buf[_BARO_L64 + 1] = byn; buf[_BARO_L64 + 2] = czn
        T1 = T(axn); T2 = T(byn); T3 = T(czn); geom[1] = T1; geom[2] = T2; geom[3] = T3
        for j in 1:12; geom_tri_old[j] = geom_tri[j]; end
        _dev_store_geom_tri!(geom_tri, axn, byn, czn, bxn, cxn, cyn)
        m_aff[1] = m11; m_aff[2] = m12; m_aff[3] = m13; m_aff[4] = m22; m_aff[5] = m23; m_aff[6] = m33
        buf[_BARO_SX] = Float64(T1) / buf[_BARO_LOLD]; buf[_BARO_SY] = Float64(T2) / buf[_BARO_LOLD + 1]; buf[_BARO_SZ] = Float64(T3) / buf[_BARO_LOLD + 2]
        buf[_BARO_S] = cbrt((axn * byn * czn) / V); buf[_BARO_P] = (P1 + P2 + P3) / 3.0
        buf[_BARO_DV] += axn * byn * czn - V; buf[_BARO_EVENTS] += 1.0
        if mode == _CR_MODE_TRI
            h1, h2, h3 = Definitions.triclinic_perp_heights(Definitions._triclinic_from_raw(Float64, axn, byn, czn, bxn, cxn, cyn))
            need_grid = (h1 < shrink * buf[_BARO_REF]) || (h2 < shrink * buf[_BARO_REF + 1]) || (h3 < shrink * buf[_BARO_REF + 2])
        else
            need_grid = (Float64(T1) < shrink * buf[_BARO_REF]) || (Float64(T2) < shrink * buf[_BARO_REF + 1]) || (Float64(T3) < shrink * buf[_BARO_REF + 2])
        end
        buf[_BARO_NEED_GRID] = need_grid ? 1.0 : 0.0
    end
    return nothing
end

function _baro_scale_triclinic_free_kernel!(rx, ry, rz, in_water, m_aff, geom_tri, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        (in_water !== nothing && in_water[i]) && return nothing
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]; m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        (m11 == 1.0 && m12 == 0.0 && m13 == 0.0 && m22 == 1.0 && m23 == 0.0 && m33 == 1.0) && return nothing
        x0 = Float64(rx[i]); y0 = Float64(ry[i]); z0 = Float64(rz[i])
        x = muladd(m11, x0, muladd(m12, y0, m13 * z0)); y = muladd(m22, y0, m23 * z0); z = m33 * z0
        if WRAP
            tb = Definitions.triclinic_box_from_geom(geom_tri, Float64)
            x, y, z = Definitions.triclinic_wrap(tb, x, y, z)
        end
        rx[i] = T(x); ry[i] = T(y); rz[i] = T(z)
    end
    return nothing
end

function _baro_scale_triclinic_water_kernel!(rx, ry, rz, atoms, water_f23, m_aff, geom_tri_old, geom_tri, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]; m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        (m11 == 1.0 && m12 == 0.0 && m13 == 0.0 && m22 == 1.0 && m23 == 0.0 && m33 == 1.0) && return nothing
        ids = atoms[i]; f2r, f3r = water_f23[i]; f2 = Float64(f2r); f3 = Float64(f3r)
        i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
        tb_old = Definitions.triclinic_box_from_geom(geom_tri_old, Float64)
        tb_new = Definitions.triclinic_box_from_geom(geom_tri, Float64)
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

function enqueue_aniso_crescale!(run, b; launch::Bool=true, influence::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    vg = b.Vglobal
    a_ev = (state, _baro_aniso_event_kernel!, bar.buf, bar.w_tensor, geom, bar.geom_triclinic,
            bar.geom_triclinic_old, bar.m_affine, vg, state, bar.mode, bar.pressure_tensor,
            bar.compressibility_tensor, bar.kT, bar.tau, bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK)
    kev = @cuda launch=false NL._device_if_valid!(a_ev...)
    launch && kev(a_ev...; threads=1, blocks=1)
    use_tri = bar.mode == _CR_MODE_TRI
    if use_tri
        has_w = bar.waters !== nothing && bar.water_f23 !== nothing && length(bar.waters[1]) > 0
        cs = bar.clusters === nothing ? nothing : bar.clusters.stars
        cg = bar.clusters === nothing ? nothing : bar.clusters.general
        has_s = cs !== nothing && cs.n > 0
        has_unw = bar.unwrap !== nothing
        nb_free = bar.has_free ? Int32(cld(max(N, 1), 256)) : Int32(0)
        nb_w = has_w ? Int32(cld(length(bar.waters[1]), 256)) : Int32(0)
        nb_s = has_s ? Int32(cld(cs.n, 256)) : Int32(0)
        nb_tot = nb_free + nb_w + nb_s
        if nb_tot > Int32(0) && (bar.waters === nothing || bar.water_f23 !== nothing)
            at = (state, _baro_fused_triclinic_scale_kernel!, run.r, has_unw ? bar.unwrap : nothing,
                  bar.in_water, has_w ? bar.waters[1] : nothing, has_w ? bar.water_f23 : nothing,
                  has_s ? CC.star_topo(cs) : nothing, has_s ? CC.star_invm(cs) : nothing,
                  bar.m_affine, bar.geom_triclinic_old, bar.geom_triclinic, nb_free, nb_w,
                  Val(bar.has_free), Val(has_w), Val(has_s), Val(has_unw))
            kt = @cuda launch=false NL._device_if_valid!(at...)
            launch && kt(at...; threads=256, blocks=Int(nb_tot))
        elseif has_s
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                a5s = (state, _baro_scale_triclinic_star_cluster_kernel!, coords, CC.star_topo(cs), CC.star_invm(cs), bar.m_affine, bar.geom_triclinic_old, bar.geom_triclinic, wrap)
                k5s = @cuda launch=false NL._device_if_valid!(a5s...); launch && k5s(a5s...; threads=256, blocks=cld(cs.n, 256))
            end
        end
        if cg !== nothing && cg.n > 0
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                a5g = (state, _baro_scale_triclinic_general_cluster_kernel!, coords, CC.gen_topo(cg), CC.gen_bufs(cg), bar.m_affine, bar.geom_triclinic_old, bar.geom_triclinic, wrap)
                k5g = @cuda launch=false NL._device_if_valid!(a5g...); launch && k5g(a5g...; threads=256, blocks=cld(cg.n, 256))
            end
        end
    else
        _enqueue_fused_ortho_scale!(run, bar, geom; launch, pack_posq=false)
    end
    for refs in _exact_list_refs(run, b)
        if use_tri
            k6 = @cuda launch=false NL._device_if_valid!(state, _baro_invalidate_triclinic_refs_kernel!, refs, run.r, bar.m_affine, geom)
            launch && k6(state, _baro_invalidate_triclinic_refs_kernel!, refs, run.r, bar.m_affine, geom; threads=256, blocks=cld(max(N, 1), 256))
        else
            k6 = @cuda launch=false NL._device_if_valid!(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom)
            launch && k6(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom; threads=256, blocks=cld(max(N, 1), 256))
        end
    end
    cnts = b.eng === nothing ? nothing : CP.engine_counts(b.eng)
    k7 = @cuda launch=false NL._device_if_valid!(state, _baro_check_grid_kernel!, bar.buf, state, cnts)
    launch && k7(state, _baro_check_grid_kernel!, bar.buf, state, cnts; threads=1, blocks=1)
    _enqueue_sync_cluster_geom!(b.eng, use_tri ? bar.geom_triclinic : geom; state, launch)
    influence && _enqueue_crescale_influence!(b, geom; launch)
    return nothing
end

# ---- Anisotropic & Constant-Volume Minkowski-Reduced Shear MC Proposals ---------------
"""
    _mc_aniso_propose_move(box::TriclinicBox3, mode::Symbol, axis::Int,
                           u_move::Float64, dV_max::Float64, dS_max::Float64,
                           min_height::Float64) -> (new_box, M, V_old, V_new, d_gamma, ok)

Pure CPU/device-matched anisotropic & triclinic MC trial proposal:
- `axis ∈ 1..3` (diagonal length/volume moves): `V' = V + dV` along axis `axis`,
  `s_axis = V' / V`, preserving all other edge lengths and shear angles.
- `axis ∈ 4..6` (`:triclinic` constant-volume shear moves on `bx`, `cx`, `cy`):
  `V' == V`, `det(M) == 1`, periodic-torus Minkowski wrap keeping `|bx|<=ax/2, |cx|<=ax/2, |cy|<=by/2`,
  returning shear strain increment `d_gamma` (`Δbx/by`, `Δcx/cz`, or `Δcy/cz`).
"""
@inline function _mc_aniso_propose_move(box::Definitions.TriclinicBox3{T}, axis::Int,
                                        u_move::Float64, dV_max::Float64, dS_max::Float64,
                                        min_height::Float64) where {T<:AbstractFloat}
    ax = Float64(box.ax); by = Float64(box.by); cz = Float64(box.cz)
    bx = Float64(box.bx); cx = Float64(box.cx); cy = Float64(box.cy)
    V_old = ax * by * cz
    m11 = 1.0; m12 = 0.0; m13 = 0.0; m22 = 1.0; m23 = 0.0; m33 = 1.0
    d_gamma = 0.0
    axn, byn, czn, bxn, cxn, cyn = ax, by, cz, bx, cx, cy
    if axis <= 3
        dV = dV_max * (2.0 * u_move - 1.0)
        V_new = V_old + dV
        V_new > 0.0 || return (box, (1.0, 0.0, 0.0, 1.0, 0.0, 1.0), V_old, V_old, 0.0, false)
        s = V_new / V_old
        if axis == 1
            m11 = s; axn = s * ax; bxn = s * bx; cxn = s * cx
        elseif axis == 2
            m22 = s; byn = s * by; cyn = s * cy
        else
            m33 = s; czn = s * cz
        end
    else
        V_new = V_old
        dS = dS_max * (2.0 * u_move - 1.0)
        if axis == 4
            # bx' = bx + dS; shear M[1,2] = dS / by
            bxn = bx + dS; d_gamma = dS / by; m12 = d_gamma
        elseif axis == 5
            # cx' = cx + dS; shear M[1,3] = dS / cz
            cxn = cx + dS; d_gamma = dS / cz; m13 = d_gamma
        else
            # cy' = cy + dS; shear M[2,3] = dS / cz
            cyn = cy + dS; d_gamma = dS / cz; m23 = d_gamma
        end
    end
    axn, byn, czn, bxn, cxn, cyn = _dev_minkowski_reduce_raw(axn, byn, czn, bxn, cxn, cyn)
    if !(isfinite(axn) && isfinite(byn) && isfinite(czn) && axn > 0.0 && byn > 0.0 && czn > 0.0)
        return (box, (1.0, 0.0, 0.0, 1.0, 0.0, 1.0), V_old, V_old, 0.0, false)
    end
    new_box = Definitions._triclinic_from_raw(T, T(axn), T(byn), T(czn), T(bxn), T(cxn), T(cyn))
    h1, h2, h3 = Definitions.triclinic_perp_heights(new_box)
    ok = min(Float64(h1), min(Float64(h2), Float64(h3))) > min_height
    return (new_box, (m11, m12, m13, m22, m23, m33), V_old, Float64(Definitions.triclinic_volume(new_box)), d_gamma, ok)
end

"""
    _mc_aniso_metropolis(dU, V_old, V_new, d_gamma, axis, P_tensor, kT, n_mol) -> (dH, p_acc)

Exact NPT/NσT Metropolis work and acceptance probability:
- Diagonal axis `1..3`: `dH = dU + P_tensor[axis] * (V_new - V_old) - n_mol * kT * log(V_new / V_old)`
- Constant-volume shear axis `4..6`: `dH = dU + V_old * P_tensor[axis] * d_gamma` (`V_new == V_old`).
"""
@inline function _mc_aniso_metropolis(dU::Float64, V_old::Float64, V_new::Float64, d_gamma::Float64,
                                      axis::Int, P_tensor::NTuple{6,Float64}, kT::Float64, n_mol::Float64)
    dH = if axis <= 3
        dU + P_tensor[axis] * (V_new - V_old) - n_mol * kT * log(V_new / V_old)
    else
        dU + V_old * P_tensor[axis] * d_gamma
    end
    p_acc = !isfinite(dH) ? 0.0 : (dH <= 0.0 ? 1.0 : exp(-dH / kT))
    return (dH, p_acc)
end

# GPU 1-thread proposal & Metropolis kernels for `:anisotropic` & `:triclinic` MC
function _mc_aniso_propose_kernel!(state, buf, mc_flags, geom, geom_tri, geom_tri_trial,
                                   geom_trial, m_aff, dV_axes, seed::UInt64, mode::Int32,
                                   min_height::Float64, shrink::Float64, check_grid::Bool)
    T = eltype(geom)
    @inbounds begin
        mc_flags[Int32(2)] = Int32(0); mc_flags[Int32(3)] = Int32(0)
        if state[NL.DN_ERROR] != Int64(0)
            mc_flags[Int32(1)] = Int32(0)
            return nothing
        end
        k = unsafe_trunc(UInt64, buf[_MC_ATTEMPTS])
        w0, w1, w2, w3 = _philox_words(seed, k, 0, _MC_STREAM)
        u_move = _open01(Float64, w0, w1)
        u_acc = _open01(Float64, w2, w3)
        n_axes = mode == _MC_MODE_TRICLINIC ? 6 : 3
        axis = Int(k % UInt64(n_axes)) + 1
        tb = Definitions.triclinic_box_from_geom(geom_tri, Float64)
        dVm = axis <= 3 ? dV_axes[axis] : 0.0
        dSm = axis > 3 ? dV_axes[axis] : 0.0
        new_tb, M, V_old, V_new, d_gamma, ok =
            _mc_aniso_propose_move(tb, axis, u_move, dVm, dSm, min_height)
        h1, h2, h3 = mode == _MC_MODE_TRICLINIC ? Definitions.triclinic_perp_heights(new_tb) :
                     (Float64(new_tb.ax), Float64(new_tb.by), Float64(new_tb.cz))
        need_grid = check_grid && (
            h1 < shrink * buf[_MC_REF] ||
            h2 < shrink * buf[_MC_REF + Int32(1)] ||
            h3 < shrink * buf[_MC_REF + Int32(2)])
        if ok && !need_grid
            buf[_MC_BOX_SAVE] = Float64(tb.ax); buf[_MC_BOX_SAVE + Int32(1)] = Float64(tb.by); buf[_MC_BOX_SAVE + Int32(2)] = Float64(tb.cz)
            buf[_MC_VOLD] = V_old; buf[_MC_VNEW] = V_new
            buf[_MC_SX] = M[1]; buf[_MC_SY] = M[4]; buf[_MC_SZ] = M[6]
            buf[_MC_UACC] = u_acc
            buf[_MC_AXIS] = Float64(axis)
            buf[_MC_PROPOSED_OK] = d_gamma   # store d_gamma for shear Metropolis
            buf[_MC_NEED_GRID] = 0.0
            geom_trial[1] = T(new_tb.ax); geom_trial[2] = T(new_tb.by); geom_trial[3] = T(new_tb.cz)
            _dev_store_geom_tri!(geom_tri_trial, Float64(new_tb.ax), Float64(new_tb.by), Float64(new_tb.cz),
                                 Float64(new_tb.bx), Float64(new_tb.cx), Float64(new_tb.cy))
            m_aff[1] = M[1]; m_aff[2] = M[2]; m_aff[3] = M[3]
            m_aff[4] = M[4]; m_aff[5] = M[5]; m_aff[6] = M[6]
            mc_flags[Int32(1)] = Int32(1)
        else
            state[NL.DN_ERROR] = DN_MC_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            mc_flags[Int32(1)] = Int32(0)
        end
    end
    return nothing
end

function _mc_aniso_decide_kernel!(buf, mc_flags, P_tensor::NTuple{6,Float64},
                                  kT::Float64, n_mol::Float64)
    @inbounds begin
        axis = unsafe_trunc(Int32, buf[_MC_AXIS])
        Vold = buf[_MC_VOLD]; Vnew = buf[_MC_VNEW]
        dU = buf[_MC_UNEW] - buf[_MC_UOLD]
        d_gamma = buf[_MC_PROPOSED_OK]
        u_acc = buf[_MC_UACC]
        dH, p_acc = _mc_aniso_metropolis(dU, Vold, Vnew, d_gamma, Int(axis), P_tensor, kT, n_mol)
        accept = isfinite(dH) && (u_acc < p_acc)
        isfinite(buf[_MC_UNEW]) || (buf[_MC_REJECTED_DOM] += 1.0)
        buf[_MC_ATTEMPTS] += 1.0; buf[_MC_LAST_DH] = dH; buf[_MC_ACCEPTED] = accept ? 1.0 : 0.0
        mc_flags[Int32(2)] = accept ? Int32(0) : Int32(1); mc_flags[Int32(3)] = accept ? Int32(1) : Int32(0)
        if accept
            buf[_MC_ACCEPTS] += 1.0; buf[_MC_DV_CUM] += Vnew - Vold; buf[_MC_DU_CUM] += dU
            buf[_MC_PV_CUM] += axis <= Int32(3) ? P_tensor[axis] * (Vnew - Vold) : Vold * P_tensor[axis] * d_gamma
        end
    end
    return nothing
end

_mc_zero_ext_scalar_kernel!(E_ext) = (@inbounds E_ext[1] = 0.0; nothing)
_mc_add_ext_scalar_kernel!(buf, slot::Int32, E_ext) = (@inbounds (buf[slot] += E_ext[1]; E_ext[1] = 0.0); nothing)

# ---- Component 11.4: Fused Single-Launch MCOutOfPlace Accept Commit Kernel ------------
function _mc_oop_commit_fused_kernel!(state, geom, geom_trial,
                                      drx, dry, drz, srx, sry, srz,
                                      w_sciw, w_cjw, w_m8w, w_xidw,
                                      s_sciw, s_cjw, s_m8w, s_xidw,
                                      counts, G_live, G_save, dG_live, dG_save,
                                      fx, fy, fz, ::Val{ZERO_F}) where {ZERO_F}
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds begin
        if tid == Int32(1)
            geom[1] = geom_trial[1]; geom[2] = geom_trial[2]; geom[3] = geom_trial[3]
            if length(geom) >= 6 && length(geom_trial) >= 6
                geom[4] = geom_trial[4]; geom[5] = geom_trial[5]; geom[6] = geom_trial[6]
            end
            err = counts[CP.CL_ERR]
            if err != Int32(0) && state[NL.DN_ERROR] == Int64(0)
                if err == CP.CL_ERR_CAPACITY || err == CP.CL_ERR_SLOW_CAPACITY || err == CP.CL_ERR_EDGE_CAPACITY
                    state[NL.DN_ERROR] = NL.DN_CAPACITY_ERROR; state[NL.DN_VALID] = Int64(0)
                    req = err == CP.CL_ERR_SLOW_CAPACITY ? max(counts[CP.CL_REQ], counts[CP.CL_NSLOW]) :
                          (err == CP.CL_ERR_EDGE_CAPACITY ? max(counts[CP.CL_REQ], counts[CP.CL_NEDGE]) : counts[CP.CL_REQ])
                    state[NL.DN_REQUIRED] = Int64(req); state[NL.DN_SECTION] = Int64(1)
                elseif err != CP.CL_ERR_FIXED64_OVERFLOW
                    state[NL.DN_ERROR] = NL.DN_COORDINATE_ERROR; state[NL.DN_VALID] = Int64(0)
                end
            end
        end
        N = length(drx) % Int32; i = tid
        while i <= N
            drx[i] = srx[i]; dry[i] = sry[i]; drz[i] = srz[i]
            if ZERO_F
                Tf = eltype(fx); fx[i] = zero(Tf); fy[i] = zero(Tf); fz[i] = zero(Tf)
            end
            i += stride
        end
        ns = counts[CP.CL_NS]; ns_p1 = min(ns + Int32(1), Int32(length(s_sciw))); k = tid
        while k <= ns_p1; w_sciw[k] = s_sciw[k]; k += stride; end
        nw = ns_p1 > Int32(0) ? min(s_sciw[ns_p1], Int32(length(s_cjw))) : Int32(0)
        two_m8 = length(s_m8w) == 2 * length(s_cjw); j = tid
        while j <= nw
            cj_j = s_cjw[j]; w_cjw[j] = cj_j
            (cj_j & UInt32(1)) != UInt32(0) && (w_xidw[j] = s_xidw[j])
            if two_m8
                j2 = j + j; w_m8w[j2 - Int32(1)] = s_m8w[j2 - Int32(1)]; w_m8w[j2] = s_m8w[j2]
            else
                w_m8w[j] = s_m8w[j]
            end
            j += stride
        end
        if G_live !== nothing && G_save !== nothing
            nG = length(G_live) % Int32; g = tid
            while g <= nG; G_live[g] = G_save[g]; g += stride; end
        end
        if dG_live !== nothing && dG_save !== nothing
            ndG = length(dG_live) % Int32; g = tid
            while g <= ndG; dG_live[g] = dG_save[g]; g += stride; end
        end
    end
    return nothing
end

# Whether an accepted OOP MC move can defer force scatter into the next step's
# fused inter-step integrator (saving `-15 to -25 us` per accepted MC move).
# MUST require add-scatter (`sm == 1 || sm == 3`), never replace-scatter (`sm == 2`),
# because on REJECT forces stay in `run.f` with `fc_i64 == 0` while on ACCEPT pair
# forces sit in `fc_i64` and non-pair forces sit in `run.f`.
function _mc_oop_can_defer_scatter(run, cb::ClusterBackend)
    (_baoab_interstep_fusable(run) || _vv_interstep_fusable(run)) || return false
    _respa_active(cb) && return false
    sm = _cluster_scatter_fuse_mode(run, cb)
    return sm == 1 || sm == 3
end

function _mc_fast_baro_ok(run)
    cb = run.cluster
    cb === nothing && return false
    bar = cb.barostat
    bar isa DeviceMonteCarloBarostat || return false
    (bar.mode == _MC_MODE_ANISO || bar.mode == _MC_MODE_TRICLINIC) && return false
    (cb.replace_pairs || cb.tri !== nothing || cb.dw2 !== nothing || cb.eng.list.triclinic) && return false
    return true
end
