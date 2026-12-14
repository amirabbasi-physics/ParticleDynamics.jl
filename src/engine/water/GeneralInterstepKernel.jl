# Included in ParticleDynamics.DeviceEngine (from InterstepFusedKernels.jl).
# 1-kernel SMEM-resident general-cluster (rings/chains/deg>=5) constrained-BAOAB
# kernels for clusters with `na <= GEN_MAX_SMEM_ATOMS (32)` and `ne <= GEN_MAX_SMEM_EDGES (48)`:
# fuses [B2+RATTLE when DO_B2] + B1+RATTLE + O+RATTLE + A1+A2+SHAKE + post-shake
# posq pack + displacement check into a single SMEM-resident launch. Giant clusters
# (`na > 32 || ne > 48`) fall back cleanly to the projected multi-kernel path below.

const _GEN_FUSED_F32_ATOMS = 512   # 512 * 10 * 4 B = 20.0 KB
const _GEN_FUSED_F32_EDGES = 512   # 512 * (8*4 + 4) B = 18.0 KB (total ~38 KB)
const _GEN_FUSED_F64_ATOMS = 256   # 256 * 10 * 8 B = 20.0 KB
const _GEN_FUSED_F64_EDGES = 256   # 256 * (8*8 + 4) B = 17.0 KB (total ~37 KB)

@inline function _cc_gen_fused_smem_ok(g::CC.GeneralClusterData)
    return g.n > 0 && g.max_atoms <= CC.GEN_MAX_SMEM_ATOMS && g.max_edges <= CC.GEN_MAX_SMEM_EDGES
end

@inline function _cc_gen_fused_launch_cfg(g::CC.GeneralClusterData, use_f64::Bool)
    acap = use_f64 ? _GEN_FUSED_F64_ATOMS : _GEN_FUSED_F32_ATOMS
    ecap = use_f64 ? _GEN_FUSED_F64_EDGES : _GEN_FUSED_F32_EDGES
    ma = max(g.max_atoms, 1)
    me = max(g.max_edges, 1)
    max_cpb = min(acap ÷ ma, ecap ÷ me, 128)
    cpb = max_cpb >= 128 ? 128 : (max_cpb >= 64 ? 64 : (max_cpb >= 32 ? 32 : max(max_cpb, 1)))
    if g.n <= 32 && cpb > 32
        cpb = 32
    elseif g.n <= 64 && cpb > 64
        cpb = 64
    end
    threads = cpb <= 32 ? 32 : cpb
    blocks = cld(g.n, cpb)
    return threads, blocks, Int32(cpb)
end

@inline function _cc_gen_smem_rattle!(
    smem, s_uv, eb::Int, na::Int, ne::Int,
    o_vx::Int, o_vy::Int, o_vz::Int, o_w::Int,
    o_bx::Int, o_by::Int, o_bz::Int, o_e1::Int, o_e2::Int,
    tolP::P, maxiter::Int32
) where {P<:AbstractFloat}
    @inbounds begin
        vmax_sq = zero(P)
        for k in 1:na
            vxk = smem[o_vx + k]; vyk = smem[o_vy + k]; vzk = smem[o_vz + k]
            vm2 = fma(vxk, vxk, fma(vyk, vyk, vzk * vzk))
            isfinite(vm2) || return false
            vm2 > vmax_sq && (vmax_sq = vm2)
        end
        vtol = tolP * CC._gen_sqrt(vmax_sq)
        ok_r = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dx = smem[o_bx + e]; dy = smem[o_by + e]; dz = smem[o_bz + e]
                vxu = smem[o_vx + u]; vyu = smem[o_vy + u]; vzu = smem[o_vz + u]
                vxv = smem[o_vx + v]; vyv = smem[o_vy + v]; vzv = smem[o_vz + v]
                dot_rv = fma(dx, vxu - vxv, fma(dy, vyu - vyv, dz * (vzu - vzv)))
                if !isfinite(dot_rv)
                    step_ok = false; all_ok = false; break
                end
                if abs(dot_rv) > vtol * smem[o_e2 + e]
                    all_ok = false
                    id = smem[o_e1 + e]
                    if !(isfinite(id) && id > zero(P))
                        step_ok = false; break
                    end
                    mu = -dot_rv * id
                    wum = smem[o_w + u] * mu; wvm = smem[o_w + v] * mu
                    smem[o_vx + u] = fma(wum, dx, vxu); smem[o_vy + u] = fma(wum, dy, vyu); smem[o_vz + u] = fma(wum, dz, vzu)
                    smem[o_vx + v] = fma(-wvm, dx, vxv); smem[o_vy + v] = fma(-wvm, dy, vyv); smem[o_vz + v] = fma(-wvm, dz, vzv)
                end
            end
            step_ok || break
            if all_ok
                ok_r = true; break
            end
        end
        if !ok_r && step_ok
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dot_rv = fma(smem[o_bx + e], smem[o_vx + u] - smem[o_vx + v],
                         fma(smem[o_by + e], smem[o_vy + u] - smem[o_vy + v],
                             smem[o_bz + e] * (smem[o_vz + u] - smem[o_vz + v])))
                if !(isfinite(dot_rv) && abs(dot_rv) <= vtol * smem[o_e2 + e])
                    all_ok = false; break
                end
            end
            ok_r = all_ok
        end
        return ok_r
    end
end

@inline function _cc_gen_fused_smem_body!(
    smem, s_uv, ::Val{ACAP}, ::Val{ECAP}, sb::Int, eb::Int,
    a0::Int, na::Int, e0::Int, ne::Int,
    atoms_c, invmP, e1_c, e2_c, dsqP, dlenP, invwP,
    im_c, scalar_im::T, rx, ry, rz, vx, vy, vz, f_ro, unwrap,
    LP::NTuple{3,P}, invLP::NTuple{3,P}, tolP::P, maxiter::Int32,
    dtT::T, dt64::Float64, inv_dt64::Float64, lcfg_cc, step::UInt64,
    ref0, pref0, posq_cfg, tb2::T, tp2::T,
    ::Val{DO_B2}, ::Val{SOL_F64}, ::Val{PER_MASS}, ::Val{UNWRAP}, ::Val{FIXED},
    ::Val{TRACK}, ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {T,P<:AbstractFloat,ACAP,ECAP,DO_B2,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    L1, L2, L3 = LP; iL1, iL2, iL3 = invLP
    LxT = T(L1); LyT = T(L2); LzT = T(L3)
    iLxT = T(iL1); iLyT = T(iL2); iLzT = T(iL3)
    gamma, noise, c64_arr, rr64_arr, cT_arr, rrT_arr, dq, dU, tags, seed = lcfg_cc
    gamma_c = CUDA.Const(gamma); noise_c = CUDA.Const(noise)
    c64_c = CUDA.Const(c64_arr); rr64_c = CUDA.Const(rr64_arr)
    cT_c = CUDA.Const(cT_arr); rrT_c = CUDA.Const(rrT_arr)
    o_ox = sb;            o_oy = sb + ACAP;     o_oz = sb + 2 * ACAP
    o_vx = sb + 3 * ACAP; o_vy = sb + 4 * ACAP; o_vz = sb + 5 * ACAP
    o_fx = sb + 6 * ACAP; o_fy = sb + 7 * ACAP; o_fz = sb + 8 * ACAP
    o_w  = sb + 9 * ACAP
    eb0  = 10 * ACAP + eb
    o_bx = eb0;            o_by = eb0 + ECAP;     o_bz = eb0 + 2 * ECAP
    o_tx = eb0 + 3 * ECAP; o_ty = eb0 + 4 * ECAP; o_tz = eb0 + 5 * ECAP
    o_e1 = eb0 + 6 * ECAP; o_e2 = eb0 + 7 * ECAP
    rb = 0.0f0; rp = 0.0f0; bad = false
    @inbounds begin
        # Phase 1: load (r, v, f), optionally apply B2(t-1) (or fused B2+B1 when !TRACK), build reference bonds & RATTLE edge data
        h64 = 0.5 * dt64
        hT = dtT * T(0.5)
        FUSE_B21 = DO_B2 && !TRACK
        for k in 1:na
            j = atoms_c[a0 + k]
            rxk = rx[j]; ryk = ry[j]; rzk = rz[j]
            fxk, fyk, fzk = _rw_load_force!(T, f_ro, j, Val(false))
            if DO_B2
                imj = PER_MASS ? CUDA.Const(im_c)[j] : scalar_im
                if SOL_F64
                    im64 = Float64(imj)
                    hm = (FUSE_B21 ? dt64 : h64) * im64
                    u1 = T(Float64(vx[j]) + hm * Float64(fxk))
                    u2 = T(Float64(vy[j]) + hm * Float64(fyk))
                    u3 = T(Float64(vz[j]) + hm * Float64(fzk))
                else
                    ci = (FUSE_B21 ? dtT : hT) * imj
                    u1 = fma(ci, fxk, vx[j]); u2 = fma(ci, fyk, vy[j]); u3 = fma(ci, fzk, vz[j])
                end
            else
                u1 = vx[j]; u2 = vy[j]; u3 = vz[j]
            end
            smem[o_ox + k] = P(rxk); smem[o_oy + k] = P(ryk); smem[o_oz + k] = P(rzk)
            smem[o_vx + k] = P(u1);  smem[o_vy + k] = P(u2);  smem[o_vz + k] = P(u3)
            smem[o_fx + k] = P(fxk); smem[o_fy + k] = P(fyk); smem[o_fz + k] = P(fzk)
            smem[o_w + k] = invmP[a0 + k]
        end

        for e in 1:ne
            u32 = e1_c[e0 + e]; v32 = e2_c[e0 + e]
            u = Int(u32); v = Int(v32)
            bx = CC._mic_inv(smem[o_ox + u] - smem[o_ox + v], L1, iL1)
            by = CC._mic_inv(smem[o_oy + u] - smem[o_oy + v], L2, iL2)
            bz = CC._mic_inv(smem[o_oz + u] - smem[o_oz + v], L3, iL3)
            r2 = fma(bx, bx, fma(by, by, bz * bz))
            smem[o_bx + e] = bx; smem[o_by + e] = by; smem[o_bz + e] = bz
            smem[o_e1 + e] = (isfinite(r2) && r2 > zero(P)) ? (invwP[e0 + e] * CC._gen_inv(r2)) : zero(P)
            smem[o_e2 + e] = dlenP[e0 + e]
            s_uv[eb + e] = (u32 % UInt32) | ((v32 % UInt32) << UInt32(16))
        end

        if DO_B2
            _cc_gen_smem_rattle!(smem, s_uv, eb, na, ne, o_vx, o_vy, o_vz, o_w,
                o_bx, o_by, o_bz, o_e1, o_e2, tolP, maxiter) || return Int32(2), rb, rp, bad
        end

        # Phase 2a: post-RATTLE B2 dU (when DO_B2 && TRACK) + B1(t) + SMEM RATTLE(r_n)
        if !FUSE_B21
            for k in 1:na
                j = atoms_c[a0 + k]
                imj = PER_MASS ? CUDA.Const(im_c)[j] : scalar_im
                ux = smem[o_vx + k]; uy = smem[o_vy + k]; uz = smem[o_vz + k]
                fxk = smem[o_fx + k]; fyk = smem[o_fy + k]; fzk = smem[o_fz + k]
                if DO_B2 && TRACK
                    dU[j] += fma(T(ux), T(fxk), fma(T(uy), T(fyk), T(uz) * T(fzk)))
                end
                if SOL_F64
                    im64 = Float64(imj)
                    smem[o_vx + k] = P(Float64(ux) + (h64 * im64) * Float64(fxk))
                    smem[o_vy + k] = P(Float64(uy) + (h64 * im64) * Float64(fyk))
                    smem[o_vz + k] = P(Float64(uz) + (h64 * im64) * Float64(fzk))
                else
                    ci = hT * imj
                    smem[o_vx + k] = P(fma(ci, T(fxk), T(ux)))
                    smem[o_vy + k] = P(fma(ci, T(fyk), T(uy)))
                    smem[o_vz + k] = P(fma(ci, T(fzk), T(uz)))
                end
            end
            _cc_gen_smem_rattle!(smem, s_uv, eb, na, ne, o_vx, o_vy, o_vz, o_w,
                o_bx, o_by, o_bz, o_e1, o_e2, tolP, maxiter) || return Int32(2), rb, rp, bad
        end

        # Phase 2b: save projected v1 into (o_fx..o_fz), apply O(t, DN_STEP), then SMEM RATTLE(r_n)
        for k in 1:na
            j = atoms_c[a0 + k]
            v1x = smem[o_vx + k]; v1y = smem[o_vy + k]; v1z = smem[o_vz + k]
            if TRACK
                dU[j] += fma(T(v1x), T(smem[o_fx + k]), fma(T(v1y), T(smem[o_fy + k]), T(v1z) * T(smem[o_fz + k])))
            end
            smem[o_fx + k] = v1x; smem[o_fy + k] = v1y; smem[o_fz + k] = v1z
            xi = philox_normals_fast(T, Val(3), seed, step, _noise_id(tags, j), UInt32(0), eltype(f_ro[1]))
            s_j = noise_c[j]
            bt1 = s_j * xi[1]; bt2 = s_j * xi[2]; bt3 = s_j * xi[3]
            if SOL_F64
                c64 = c64_c[j]; rr64 = rr64_c[j]
                smem[o_vx + k] = P(c64 * Float64(v1x) + rr64 * Float64(bt1))
                smem[o_vy + k] = P(c64 * Float64(v1y) + rr64 * Float64(bt2))
                smem[o_vz + k] = P(c64 * Float64(v1z) + rr64 * Float64(bt3))
            else
                c_j = cT_c[j]; rr_j = rrT_c[j]
                smem[o_vx + k] = P(fma(c_j, T(v1x), rr_j * bt1))
                smem[o_vy + k] = P(fma(c_j, T(v1y), rr_j * bt2))
                smem[o_vz + k] = P(fma(c_j, T(v1z), rr_j * bt3))
            end
        end
        _cc_gen_smem_rattle!(smem, s_uv, eb, na, ne, o_vx, o_vy, o_vz, o_w,
            o_bx, o_by, o_bz, o_e1, o_e2, tolP, maxiter) || return Int32(2), rb, rp, bad

        # Phase 2c: dq (with projected v1, v2) + A1(t) + A2(t) per atom in SMEM
        inv_dtT = T(inv_dt64)
        for k in 1:na
            j = atoms_c[a0 + k]
            rkx = smem[o_ox + k]; rky = smem[o_oy + k]; rkz = smem[o_oz + k]
            v1x = smem[o_fx + k]; v1y = smem[o_fy + k]; v1z = smem[o_fz + k]
            v2x = smem[o_vx + k]; v2y = smem[o_vy + k]; v2z = smem[o_vz + k]
            if TRACK
                xi = philox_normals_fast(T, Val(3), seed, step, _noise_id(tags, j), UInt32(0), eltype(f_ro[1]))
                s_j = noise_c[j]
                bt1 = s_j * xi[1]; bt2 = s_j * xi[2]; bt3 = s_j * xi[3]
                vb1 = T(0.5) * (T(v1x) + T(v2x)); vb2 = T(0.5) * (T(v1y) + T(v2y)); vb3 = T(0.5) * (T(v1z) + T(v2z))
                vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
                vbb = fma(vb1, bt1, fma(vb2, bt2, vb3 * bt3))
                dq[j] += fma(-gamma_c[j], vb2n, vbb * inv_dtT)
            end
            if SOL_F64
                tx64 = (Float64(rkx) + h64 * Float64(v1x)) + h64 * Float64(v2x)
                ty64 = (Float64(rky) + h64 * Float64(v1y)) + h64 * Float64(v2y)
                tz64 = (Float64(rkz) + h64 * Float64(v1z)) + h64 * Float64(v2z)
                p0x = _rw_wrap_box(T(tx64), LxT, iLxT)
                p0y = _rw_wrap_box(T(ty64), LyT, iLyT)
                p0z = _rw_wrap_box(T(tz64), LzT, iLzT)
                v2x = P(T(v2x)); v2y = P(T(v2y)); v2z = P(T(v2z))
                if UNWRAP
                    TU = eltype(unwrap[1])
                    unwrap[1][j] += TU(tx64 - Float64(rkx))
                    unwrap[2][j] += TU(ty64 - Float64(rky))
                    unwrap[3][j] += TU(tz64 - Float64(rkz))
                end
            else
                rxT = T(rkx); ryT = T(rky); rzT = T(rkz)
                tx = fma(hT, T(v2x), fma(hT, T(v1x), rxT))
                ty = fma(hT, T(v2y), fma(hT, T(v1y), ryT))
                tz = fma(hT, T(v2z), fma(hT, T(v1z), rzT))
                p0x = _rw_wrap_box(tx, LxT, iLxT)
                p0y = _rw_wrap_box(ty, LyT, iLyT)
                p0z = _rw_wrap_box(tz, LzT, iLzT)
                if UNWRAP
                    unwrap[1][j] += tx - rxT; unwrap[2][j] += ty - ryT; unwrap[3][j] += tz - rzT
                end
            end
            p0xP = P(p0x); p0yP = P(p0y); p0zP = P(p0z)
            smem[o_fx + k] = CC._mic_inv(p0xP - rkx, L1, iL1)
            smem[o_fy + k] = CC._mic_inv(p0yP - rky, L2, iL2)
            smem[o_fz + k] = CC._mic_inv(p0zP - rkz, L3, iL3)
            smem[o_ox + k] = p0xP; smem[o_oy + k] = p0yP; smem[o_oz + k] = p0zP
            smem[o_vx + k] = v2x;  smem[o_vy + k] = v2y;  smem[o_vz + k] = v2z
        end

        # Phase 3: SMEM SHAKE(t) in displacement-delta coordinates
        for e in 1:ne
            uv = s_uv[eb + e]
            u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
            smem[o_tx + e] = smem[o_bx + e] + (smem[o_fx + u] - smem[o_fx + v])
            smem[o_ty + e] = smem[o_by + e] + (smem[o_fy + u] - smem[o_fy + v])
            smem[o_tz + e] = smem[o_bz + e] + (smem[o_fz + u] - smem[o_fz + v])
            smem[o_e1 + e] = dsqP[e0 + e]
            smem[o_e2 + e] = P(0.5) * invwP[e0 + e]
        end
        for k in 1:na
            smem[o_fx + k] = zero(P); smem[o_fy + k] = zero(P); smem[o_fz + k] = zero(P)
        end

        db_eps = CC._gen_db_eps(P)
        ok_s = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dxu = smem[o_fx + u]; dyu = smem[o_fy + u]; dzu = smem[o_fz + u]
                dxv = smem[o_fx + v]; dyv = smem[o_fy + v]; dzv = smem[o_fz + v]
                dx = smem[o_tx + e] + (dxu - dxv)
                dy = smem[o_ty + e] + (dyu - dyv)
                dz = smem[o_tz + e] + (dzu - dzv)
                r2 = fma(dx, dx, fma(dy, dy, dz * dz))
                dsq = smem[o_e1 + e]
                diff = dsq - r2
                if !isfinite(diff)
                    step_ok = false; all_ok = false; break
                end
                if abs(diff) > tolP * dsq
                    all_ok = false
                    bx = smem[o_bx + e]; by = smem[o_by + e]; bz = smem[o_bz + e]
                    db = fma(dx, bx, fma(dy, by, dz * bz))
                    if !(isfinite(db) && P(2.0) * abs(db) > db_eps * dsq)
                        step_ok = false; break
                    end
                    lam = (diff * smem[o_e2 + e]) * CC._gen_inv(db)
                    wul = smem[o_w + u] * lam; wvl = smem[o_w + v] * lam
                    smem[o_fx + u] = fma(wul, bx, dxu); smem[o_fy + u] = fma(wul, by, dyu); smem[o_fz + u] = fma(wul, bz, dzu)
                    smem[o_fx + v] = fma(-wvl, bx, dxv); smem[o_fy + v] = fma(-wvl, by, dyv); smem[o_fz + v] = fma(-wvl, bz, dzv)
                end
            end
            step_ok || break
            if all_ok
                ok_s = true; break
            end
        end
        if !ok_s && step_ok
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dx = smem[o_tx + e] + (smem[o_fx + u] - smem[o_fx + v])
                dy = smem[o_ty + e] + (smem[o_fy + u] - smem[o_fy + v])
                dz = smem[o_tz + e] + (smem[o_fz + u] - smem[o_fz + v])
                dsq = smem[o_e1 + e]
                diff = dsq - fma(dx, dx, fma(dy, dy, dz * dz))
                if !(isfinite(diff) && abs(diff) <= tolP * dsq)
                    all_ok = false; break
                end
            end
            ok_s = all_ok
        end
        ok_s || return Int32(1), rb, rp, bad

        # Phase 4: store (r, v), optional Float32 posq pack, unwrap, and displacement tracking
        inv_dtP = P(inv_dt64)
        rx0, ry0, rz0 = ref0; px0, py0, pz0 = pref0
        for k in 1:na
            j = atoms_c[a0 + k]
            ddx = smem[o_fx + k]; ddy = smem[o_fy + k]; ddz = smem[o_fz + k]
            p1 = T(CC._mic_inv(smem[o_ox + k] + ddx, L1, iL1))
            p2 = T(CC._mic_inv(smem[o_oy + k] + ddy, L2, iL2))
            p3 = T(CC._mic_inv(smem[o_oz + k] + ddz, L3, iL3))
            rx[j] = p1; ry[j] = p2; rz[j] = p3
            vx[j] = T(fma(ddx, inv_dtP, smem[o_vx + k]))
            vy[j] = T(fma(ddy, inv_dtP, smem[o_vy + k]))
            vz[j] = T(fma(ddz, inv_dtP, smem[o_vz + k]))
            if PACK_POSQ
                _rw_pack_posq!(posq_cfg, j, Float32(p1), Float32(p2), Float32(p3),
                               Float32(LxT), Float32(LyT), Float32(LzT),
                               Float32(iLxT), Float32(iLyT), Float32(iLzT), Val(true), Val(CHARGED))
            end
            if UNWRAP
                TU = eltype(unwrap[1])
                unwrap[1][j] += TU(ddx)
                unwrap[2][j] += TU(ddy)
                unwrap[3][j] += TU(ddz)
            end
            if FIXED
                bad |= !(isfinite(p1) & isfinite(p2) & isfinite(p3))
            else
                d1 = ClusterPairs._mic(p1 - rx0[j], LxT); d2 = ClusterPairs._mic(p2 - ry0[j], LyT); d3 = ClusterPairs._mic(p3 - rz0[j], LzT)
                rt = ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                d1 = ClusterPairs._mic(p1 - px0[j], LxT); d2 = ClusterPairs._mic(p2 - py0[j], LyT); d3 = ClusterPairs._mic(p3 - pz0[j], LzT)
                rp = max(rp, Float32(ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tp2)))
            end
        end
        return Int32(0), rb, rp, bad
    end
end

@inline function _cc_general_baoab_smem_entry!(
    state, gtopo, status, s_offset::Int32, cpb::Int32,
    mcfg, r, v, f, unwrap, geom, gctrl, lcfg_cc, list_cfg,
    ::Val{DO_B2}, ::Val{F64}, ::Val{SOL_F64}, ::Val{PER_MASS}, ::Val{UNWRAP},
    ::Val{FIXED}, ::Val{TRACK}, ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {DO_B2,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state, f) && return nothing
    atom_off = gtopo[1]; atom_len = gtopo[2]; edge_off = gtopo[3]; edge_len = gtopo[4]
    rx, ry, rz = r; vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    im_arr, scalar_im = mcfg
    tol64, maxiter, dtT, dt64, inv_dt64 = gctrl
    flags, ref0, pref0, posq_cfg, tb2, tp2 = list_cfg
    T = eltype(rx)
    P = F64 ? Float64 : T
    ACAP = P === Float32 ? _GEN_FUSED_F32_ATOMS : _GEN_FUSED_F64_ATOMS
    ECAP = P === Float32 ? _GEN_FUSED_F32_EDGES : _GEN_FUSED_F64_EDGES
    L = @inbounds Definitions.box_lengths(geom, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))

    tid0 = threadIdx().x - Int32(1)
    lane = tid0 & Int32(31)
    g = (blockIdx().x - Int32(1)) * cpb + threadIdx().x
    active = (tid0 < cpb) & (g <= length(atom_off) % Int32)
    want_a = active ? @inbounds(atom_len[g]) : Int32(0)
    want_e = active ? @inbounds(edge_len[g]) : Int32(0)
    invLP, excl_a, excl_e = CC._block_box_and_scan2(LP, want_a, want_e)

    smem = CuStaticSharedArray(P, 10 * ACAP + 8 * ECAP)
    s_uv = CuStaticSharedArray(UInt32, ECAP)

    rb = 0.0f0; rp = 0.0f0; bad = false
    if active
        @inbounds begin
            a0 = Int(atom_off[g]); e0 = Int(edge_off[g])
            na = Int(want_a); ne = Int(want_e)
            atoms_c = CUDA.Const(gtopo[5]); e1_c = CUDA.Const(gtopo[8]); e2_c = CUDA.Const(gtopo[9])
            invmP = P === Float32 ? CUDA.Const(gtopo[14]) : CUDA.Const(gtopo[7])
            dsqP  = P === Float32 ? CUDA.Const(gtopo[15]) : CUDA.Const(gtopo[10])
            dlenP = P === Float32 ? CUDA.Const(gtopo[16]) : CUDA.Const(gtopo[11])
            invwP = P === Float32 ? CUDA.Const(gtopo[17]) : CUDA.Const(gtopo[12])
            tolP = CC._gen_tol(P, tol64)
            step = state[NL.DN_STEP] % UInt64
            st_code, rb, rp, bad = _cc_gen_fused_smem_body!(
                smem, s_uv, Val(ACAP), Val(ECAP), Int(excl_a), Int(excl_e),
                a0, na, e0, ne, atoms_c, invmP, e1_c, e2_c, dsqP, dlenP, invwP,
                im_arr, scalar_im, rx, ry, rz, vx, vy, vz, f_ro, unwrap,
                LP, invLP, tolP, maxiter, dtT, dt64, inv_dt64, lcfg_cc, step,
                ref0, pref0, posq_cfg, tb2, tp2,
                Val(DO_B2), Val(SOL_F64), Val(PER_MASS), Val(UNWRAP), Val(FIXED),
                Val(TRACK), Val(PACK_POSQ), Val(CHARGED))
            status[Int(s_offset) + Int(g)] = st_code
            st_code != Int32(0) && _rw_latch!(state)
        end
    end
    _reduce_flags_T!(state, flags, rb, rp, bad, lane, Val(FIXED))
    return nothing
end

function _cc_general_baoab_fused_step_kernel!(
    state, gtopo, status, s_offset::Int32, cpb::Int32,
    mcfg, r, v, f, unwrap, geom, gctrl, lcfg_cc, list_cfg,
    ::Val{F64}, ::Val{SOL_F64}, ::Val{PER_MASS}, ::Val{UNWRAP},
    ::Val{FIXED}, ::Val{TRACK}, ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_general_baoab_smem_entry!(
        state, gtopo, status, s_offset, cpb, mcfg, r, v, f, unwrap, geom, gctrl, lcfg_cc, list_cfg,
        Val(true), Val(F64), Val(SOL_F64), Val(PER_MASS), Val(UNWRAP), Val(FIXED), Val(TRACK), Val(PACK_POSQ), Val(CHARGED))
end

function _cc_general_baoab_drift_step_kernel!(
    state, gtopo, status, s_offset::Int32, cpb::Int32,
    mcfg, r, v, f, unwrap, geom, gctrl, lcfg_cc, list_cfg,
    ::Val{F64}, ::Val{SOL_F64}, ::Val{PER_MASS}, ::Val{UNWRAP},
    ::Val{FIXED}, ::Val{TRACK}, ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_general_baoab_smem_entry!(
        state, gtopo, status, s_offset, cpb, mcfg, r, v, f, unwrap, geom, gctrl, lcfg_cc, list_cfg,
        Val(false), Val(F64), Val(SOL_F64), Val(PER_MASS), Val(UNWRAP), Val(FIXED), Val(TRACK), Val(PACK_POSQ), Val(CHARGED))
end

# Giant general-cluster (`na > 32 || ne > 48`) constrained-BAOAB helper kernels
# reusing `CC._rattle_general_kernel!`, `CC._shake_general_kernel!`, and `th.v1_buf`.
function _cc_general_save_ref_kernel!(g_atoms, g_refs, r)
    g_atoms = CUDA.Const(g_atoms)
    rx, ry, rz = r; ref_x, ref_y, ref_z = g_refs
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > length(g_atoms) % Int32 && return nothing
    @inbounds begin
        j = g_atoms[idx]
        ref_x[idx] = Float64(rx[j]); ref_y[idx] = Float64(ry[j]); ref_z[idx] = Float64(rz[j])
    end
    return nothing
end

function _cc_general_b1_kernel!(state, status, s_offset::Int32, gn::Int32, g_atoms, im_arr, scalar_im::T,
                                v, f, dtT::T, dU, ::Val{SOL_F64}, ::Val{PER_MASS}, ::Val{TRACK_B2}) where {T,SOL_F64,PER_MASS,TRACK_B2}
    g_atoms = CUDA.Const(g_atoms)
    vx, vy, vz = v; fx_c = CUDA.Const(f[1]); fy_c = CUDA.Const(f[2]); fz_c = CUDA.Const(f[3])
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if idx <= gn && status[s_offset + idx] != Int32(0)
        _rw_latch!(state)
    end
    idx > length(g_atoms) % Int32 && return nothing
    @inbounds begin
        j = g_atoms[idx]
        imj = PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
        ux = vx[j]; uy = vy[j]; uz = vz[j]
        fxj = fx_c[j]; fyj = fy_c[j]; fzj = fz_c[j]
        if TRACK_B2
            dU[j] += fma(ux, fxj, fma(uy, fyj, uz * fzj))
        end
        if SOL_F64
            h64 = 0.5 * Float64(dtT); im64 = Float64(imj)
            vx[j] = T(Float64(ux) + (h64 * im64) * Float64(fxj))
            vy[j] = T(Float64(uy) + (h64 * im64) * Float64(fyj))
            vz[j] = T(Float64(uz) + (h64 * im64) * Float64(fzj))
        else
            ci = (dtT * T(0.5)) * imj
            vx[j] = fma(ci, fxj, ux); vy[j] = fma(ci, fyj, uy); vz[j] = fma(ci, fzj, uz)
        end
    end
    return nothing
end

function _cc_general_o_save_v1_kernel!(state, status, s_offset::Int32, gn::Int32, g_atoms, v1_buf,
                                       v, f, lcfg_cc, ::Val{SOL_F64}, ::Val{TRACK}) where {SOL_F64,TRACK}
    g_atoms = CUDA.Const(g_atoms)
    vx, vy, vz = v; v1x_b, v1y_b, v1z_b = v1_buf
    fx_c = CUDA.Const(f[1]); fy_c = CUDA.Const(f[2]); fz_c = CUDA.Const(f[3])
    _, noise, c64_arr, rr64_arr, cT_arr, rrT_arr, _, dU, tags, seed = lcfg_cc
    noise_c = CUDA.Const(noise); c64_c = CUDA.Const(c64_arr); rr64_c = CUDA.Const(rr64_arr)
    cT_c = CUDA.Const(cT_arr); rrT_c = CUDA.Const(rrT_arr)
    T = eltype(vx)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if idx <= gn && status[s_offset + idx] != Int32(0)
        _rw_latch!(state)
    end
    idx > length(g_atoms) % Int32 && return nothing
    @inbounds begin
        j = g_atoms[idx]
        step = state[NL.DN_STEP] % UInt64
        v1x = vx[j]; v1y = vy[j]; v1z = vz[j]
        v1x_b[j] = v1x; v1y_b[j] = v1y; v1z_b[j] = v1z
        if TRACK
            dU[j] += fma(v1x, fx_c[j], fma(v1y, fy_c[j], v1z * fz_c[j]))
        end
        xi = philox_normals_fast(T, Val(3), seed, step, _noise_id(tags, j), UInt32(0), eltype(fx_c))
        s_j = noise_c[j]
        bt1 = s_j * xi[1]; bt2 = s_j * xi[2]; bt3 = s_j * xi[3]
        if SOL_F64
            c64 = c64_c[j]; rr64 = rr64_c[j]
            vx[j] = T(c64 * Float64(v1x) + rr64 * Float64(bt1))
            vy[j] = T(c64 * Float64(v1y) + rr64 * Float64(bt2))
            vz[j] = T(c64 * Float64(v1z) + rr64 * Float64(bt3))
        else
            c_j = cT_c[j]; rr_j = rrT_c[j]
            vx[j] = fma(c_j, v1x, rr_j * bt1)
            vy[j] = fma(c_j, v1y, rr_j * bt2)
            vz[j] = fma(c_j, v1z, rr_j * bt3)
        end
    end
    return nothing
end

function _cc_general_a12_kernel!(state, status, s_offset::Int32, gn::Int32, g_atoms, v1_buf,
                                 r, v, unwrap, geom, dtT::T, dt64::Float64, inv_dt64::Float64, lcfg_cc,
                                 ::Val{SOL_F64}, ::Val{UNWRAP}, ::Val{TRACK}) where {T,SOL_F64,UNWRAP,TRACK}
    g_atoms = CUDA.Const(g_atoms)
    rx, ry, rz = r; vx, vy, vz = v; v1x_c = CUDA.Const(v1_buf[1]); v1y_c = CUDA.Const(v1_buf[2]); v1z_c = CUDA.Const(v1_buf[3])
    gamma, noise, _, _, _, _, dq, _, tags, seed = lcfg_cc
    gamma_c = CUDA.Const(gamma); noise_c = CUDA.Const(noise)
    sbox = CuStaticSharedArray(T, 6)
    tid = threadIdx().x - Int32(1)
    _load_sbox_T!(sbox, geom, tid)
    @inbounds begin Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6] end
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if idx <= gn && status[s_offset + idx] != Int32(0)
        _rw_latch!(state)
    end
    idx > length(g_atoms) % Int32 && return nothing
    @inbounds begin
        j = g_atoms[idx]
        v1x = v1x_c[j]; v1y = v1y_c[j]; v1z = v1z_c[j]
        v2x = vx[j]; v2y = vy[j]; v2z = vz[j]
        if TRACK
            step = state[NL.DN_STEP] % UInt64
            xi = philox_normals_fast(T, Val(3), seed, step, _noise_id(tags, j), UInt32(0), eltype(dq))
            s_j = noise_c[j]
            bt1 = s_j * xi[1]; bt2 = s_j * xi[2]; bt3 = s_j * xi[3]
            vb1 = T(0.5) * (v1x + v2x); vb2 = T(0.5) * (v1y + v2y); vb3 = T(0.5) * (v1z + v2z)
            vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
            vbb = fma(vb1, bt1, fma(vb2, bt2, vb3 * bt3))
            dq[j] += fma(-gamma_c[j], vb2n, vbb * T(inv_dt64))
        end
        if SOL_F64
            h64 = 0.5 * dt64
            ox = Float64(rx[j]); oy = Float64(ry[j]); oz = Float64(rz[j])
            tx = (ox + h64 * Float64(v1x)) + h64 * Float64(v2x)
            ty = (oy + h64 * Float64(v1y)) + h64 * Float64(v2y)
            tz = (oz + h64 * Float64(v1z)) + h64 * Float64(v2z)
            rx[j] = _rw_wrap_box(T(tx), Lx, iLx); ry[j] = _rw_wrap_box(T(ty), Ly, iLy); rz[j] = _rw_wrap_box(T(tz), Lz, iLz)
            if UNWRAP
                TU = eltype(unwrap[1])
                unwrap[1][j] += TU(tx - ox)
                unwrap[2][j] += TU(ty - oy)
                unwrap[3][j] += TU(tz - oz)
            end
        else
            hT = dtT * T(0.5)
            ox = rx[j]; oy = ry[j]; oz = rz[j]
            tx = fma(hT, v2x, fma(hT, v1x, ox))
            ty = fma(hT, v2y, fma(hT, v1y, oy))
            tz = fma(hT, v2z, fma(hT, v1z, oz))
            rx[j] = _rw_wrap_box(tx, Lx, iLx); ry[j] = _rw_wrap_box(ty, Ly, iLy); rz[j] = _rw_wrap_box(tz, Lz, iLz)
            if UNWRAP
                unwrap[1][j] += tx - ox; unwrap[2][j] += ty - oy; unwrap[3][j] += tz - oz
            end
        end
    end
    return nothing
end
