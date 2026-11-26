# CUDA kernels for general connected constraint clusters (chains, rings, degree >= 5).
# Small/medium clusters (na <= GEN_MAX_SMEM_ATOMS && ne <= GEN_MAX_SMEM_EDGES) run 100%
# inside a single flat per-block static shared-memory pool in native Float32 (when !use_f64,
# using displacement-delta coordinates for full 24-bit bond accuracy on long chains/rings) or
# exact Float64 (when use_f64), with zero global memory traffic inside iterations, zero
# div.rn.f64 on the hot path, single-pass convergence+update, and zero .local spills.
# Arbitrarily large clusters fall back seamlessly to Float64 global-memory buffers.

@inline _gen_inv(x::Float32) = inv(x)
@inline function _gen_inv(x::Float64)
    ax = abs(x)
    if !(1e-35 < ax < 1e35)
        return inv(x)
    end
    y = Float64(inv(Float32(x)))
    y = y * fma(-x, y, 2.0)
    y = y * fma(-x, y, 2.0)
    return y
end

@inline _gen_inv64(x::Float64) = _gen_inv(x)
@inline _gen_sqrt(x::Float32) = Base.sqrt_llvm(x >= 0.0f0 ? x : 0.0f0)
@inline _gen_sqrt(x::Float64) = Base.sqrt_llvm(x >= 0.0 ? x : 0.0)
@inline _gen_sqrt64(x::Float64) = _gen_sqrt(x)
@inline _gen_tol(::Type{Float32}, tol64::Float64) = max(Float32(tol64), 8.0f0 * eps(Float32))
@inline _gen_tol(::Type{Float64}, tol64::Float64) = tol64
@inline _gen_db_eps(::Type{Float32}) = 1.0f-6
@inline _gen_db_eps(::Type{Float64}) = 1e-14

@inline function _warp_mask_i32(wid::Int32, bdim::Int32)
    rem = bdim - ((wid - Int32(1)) << Int32(5))
    return rem >= Int32(32) ? 0xffffffff : ((UInt32(1) << (rem % UInt32)) - UInt32(1))
end

@inline function _warp_incl_scan_i32(val::Int32, lane::Int32, mask::UInt32)
    x = val
    v1 = shfl_up_sync(mask, x, Int32(1));   lane >= Int32(1)  && (x += v1)
    v2 = shfl_up_sync(mask, x, Int32(2));   lane >= Int32(2)  && (x += v2)
    v4 = shfl_up_sync(mask, x, Int32(4));   lane >= Int32(4)  && (x += v4)
    v8 = shfl_up_sync(mask, x, Int32(8));   lane >= Int32(8)  && (x += v8)
    v16 = shfl_up_sync(mask, x, Int32(16)); lane >= Int32(16) && (x += v16)
    return x
end

@inline function _write_sinv3!(sinv, LP::NTuple{3,P}, tid::Int32, bdim::Int32) where {P<:AbstractFloat}
    @inbounds if bdim >= Int32(3)
        tid == Int32(1) && (sinv[1] = inv(LP[1]))
        tid == Int32(2) && (sinv[2] = inv(LP[2]))
        tid == Int32(3) && (sinv[3] = inv(LP[3]))
    elseif tid == Int32(1)
        sinv[1] = inv(LP[1]); sinv[2] = inv(LP[2]); sinv[3] = inv(LP[3])
    end
    return nothing
end

# Single-sync block setup: inverse box lengths (in precision P) + exclusive SMEM (atom, edge) offsets.
@inline function _block_box_and_scan2(LP::NTuple{3,P}, want_a::Int32, want_e::Int32) where {P<:AbstractFloat}
    sinv = CuStaticSharedArray(P, 3)
    s_wa = CuStaticSharedArray(Int32, 32)
    s_we = CuStaticSharedArray(Int32, 32)
    tid = threadIdx().x; bdim = blockDim().x
    _write_sinv3!(sinv, LP, tid, bdim)
    lane = (tid - Int32(1)) & Int32(31)
    wid = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    mask = _warp_mask_i32(wid, bdim)
    xa = _warp_incl_scan_i32(want_a, lane, mask)
    xe = _warp_incl_scan_i32(want_e, lane, mask)
    @inbounds if lane == Int32(31) || tid == bdim
        s_wa[wid] = xa
        s_we[wid] = xe
    end
    sync_threads()
    base_a = Int32(0); base_e = Int32(0)
    @inbounds for w in Int32(1):(wid - Int32(1))
        base_a += s_wa[w]
        base_e += s_we[w]
    end
    return @inbounds((sinv[1], sinv[2], sinv[3])), base_a + xa - want_a, base_e + xe - want_e
end

@inline function _unwrap_general_current_inv!(ox, oy, oz, sb::Int, atoms, parent, rx, ry, rz,
                                              a0::Int, na::Int,
                                              L64::NTuple{3,Float64}, invL::NTuple{3,Float64})
    L1, L2, L3 = L64; iL1, iL2, iL3 = invL
    @inbounds begin
        ox[sb + 1] = 0.0; oy[sb + 1] = 0.0; oz[sb + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            ox[sb + k] = ox[sb + p] + _mic_inv(Float64(rx[jk]) - Float64(rx[jp]), L1, iL1)
            oy[sb + k] = oy[sb + p] + _mic_inv(Float64(ry[jk]) - Float64(ry[jp]), L2, iL2)
            oz[sb + k] = oz[sb + p] + _mic_inv(Float64(rz[jk]) - Float64(rz[jp]), L3, iL3)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# SHAKE SMEM fast path (single flat SMEM pool, displacement-delta coordinates)
# Flat layout in `smem` (1 base pointer -> minimal register pressure):
#   Atom slots [0..4*ACAP):   dx(0), dy(ACAP), dz(2*ACAP), w(3*ACAP)
#   Edge slots [4*ACAP..):    tx(+0), ty(+ECAP), tz(+2*ECAP),
#                             bx(+3*ECAP), by(+4*ECAP), bz(+5*ECAP),
#                             dsq(+6*ECAP), iw(+7*ECAP)
# ------------------------------------------------------------------------------

@inline function _shake_general_smem!(smem, s_uv, ::Val{ACAP}, ::Val{ECAP},
                                      sb::Int, eb::Int, a0::Int, na::Int, e0::Int, ne::Int,
                                      atoms, inv_massP, e1, e2, d_sqP, inv_wsumP,
                                      ref_x, ref_y, ref_z,
                                      rx, ry, rz, vx, vy, vz, rxu, ryu, rzu,
                                      LP::NTuple{3,P}, invLP::NTuple{3,P},
                                      tol::P, maxiter::Int32, inv_h::P,
                                      ::Val{UPDATE_V}, ::Val{UNWRAP}) where {P<:AbstractFloat,ACAP,ECAP,UPDATE_V,UNWRAP}
    T = eltype(rx)
    L1, L2, L3 = LP; iL1, iL2, iL3 = invLP
    db_eps = _gen_db_eps(P)
    o_dx = sb; o_dy = sb + ACAP; o_dz = sb + 2 * ACAP; o_w = sb + 3 * ACAP
    eb0  = 4 * ACAP + eb
    o_tx = eb0;            o_ty = eb0 + ECAP;     o_tz = eb0 + 2 * ECAP
    o_bx = eb0 + 3 * ECAP; o_by = eb0 + 4 * ECAP; o_bz = eb0 + 5 * ECAP
    o_dq = eb0 + 6 * ECAP; o_iw = eb0 + 7 * ECAP
    @inbounds begin
        # Load atom drift dr into (dx,dy,dz) and reference coords once into temp (tx,ty,tz)
        for k in 1:na
            j = atoms[a0 + k]
            rkx = P(ref_x[a0 + k]); rky = P(ref_y[a0 + k]); rkz = P(ref_z[a0 + k])
            smem[o_tx + k] = rkx; smem[o_ty + k] = rky; smem[o_tz + k] = rkz
            smem[o_dx + k] = _mic_inv(P(rx[j]) - rkx, L1, iL1)
            smem[o_dy + k] = _mic_inv(P(ry[j]) - rky, L2, iL2)
            smem[o_dz + k] = _mic_inv(P(rz[j]) - rkz, L3, iL3)
            smem[o_w + k]  = inv_massP[a0 + k]
        end
        # Build reference bond vectors bx,by,bz from SMEM ref coords (no redundant FP64 ref reads!)
        for e in 1:ne
            u32 = e1[e0 + e]; v32 = e2[e0 + e]
            u = Int(u32); v = Int(v32)
            smem[o_bx + e] = _mic_inv(smem[o_tx + u] - smem[o_tx + v], L1, iL1)
            smem[o_by + e] = _mic_inv(smem[o_ty + u] - smem[o_ty + v], L2, iL2)
            smem[o_bz + e] = _mic_inv(smem[o_tz + u] - smem[o_tz + v], L3, iL3)
            smem[o_dq + e] = d_sqP[e0 + e]
            smem[o_iw + e] = P(0.5) * inv_wsumP[e0 + e]
            s_uv[eb + e]   = (u32 % UInt32) | ((v32 % UInt32) << UInt32(16))
        end
        # Now overwrite (tx,ty,tz) with trial bond vectors tx = bx + (dr_u - dr_v)
        for e in 1:ne
            uv = s_uv[eb + e]
            u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
            smem[o_tx + e] = smem[o_bx + e] + (smem[o_dx + u] - smem[o_dx + v])
            smem[o_ty + e] = smem[o_by + e] + (smem[o_dy + u] - smem[o_dy + v])
            smem[o_tz + e] = smem[o_bz + e] + (smem[o_dz + u] - smem[o_dz + v])
        end
        # Zero displacement-delta accumulators (dx,dy,dz)
        for k in 1:na
            smem[o_dx + k] = zero(P); smem[o_dy + k] = zero(P); smem[o_dz + k] = zero(P)
        end

        ok = false
        step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dxu = smem[o_dx + u]; dyu = smem[o_dy + u]; dzu = smem[o_dz + u]
                dxv = smem[o_dx + v]; dyv = smem[o_dy + v]; dzv = smem[o_dz + v]
                dx = smem[o_tx + e] + (dxu - dxv)
                dy = smem[o_ty + e] + (dyu - dyv)
                dz = smem[o_tz + e] + (dzu - dzv)
                r2 = fma(dx, dx, fma(dy, dy, dz * dz))
                dsq = smem[o_dq + e]
                diff = dsq - r2
                if !isfinite(diff)
                    step_ok = false; all_ok = false; break
                end
                if abs(diff) > tol * dsq
                    all_ok = false
                    bx = smem[o_bx + e]; by = smem[o_by + e]; bz = smem[o_bz + e]
                    db = fma(dx, bx, fma(dy, by, dz * bz))
                    if !(isfinite(db) && P(2.0) * abs(db) > db_eps * dsq)
                        step_ok = false; break
                    end
                    lam = (diff * smem[o_iw + e]) * _gen_inv(db)
                    wul = smem[o_w + u] * lam; wvl = smem[o_w + v] * lam
                    smem[o_dx + u] = fma(wul, bx, dxu); smem[o_dy + u] = fma(wul, by, dyu); smem[o_dz + u] = fma(wul, bz, dzu)
                    smem[o_dx + v] = fma(-wvl, bx, dxv); smem[o_dy + v] = fma(-wvl, by, dyv); smem[o_dz + v] = fma(-wvl, bz, dzv)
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
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dx = smem[o_tx + e] + (smem[o_dx + u] - smem[o_dx + v])
                dy = smem[o_ty + e] + (smem[o_dy + u] - smem[o_dy + v])
                dz = smem[o_tz + e] + (smem[o_dz + u] - smem[o_dz + v])
                dsq = smem[o_dq + e]
                diff = dsq - fma(dx, dx, fma(dy, dy, dz * dz))
                if !(isfinite(diff) && abs(diff) <= tol * dsq)
                    all_ok = false; break
                end
            end
            ok = all_ok
        end
        ok || return false

        for k in 1:na
            j = atoms[a0 + k]
            ddx = smem[o_dx + k]; ddy = smem[o_dy + k]; ddz = smem[o_dz + k]
            rx[j] = T(_mic_inv(P(rx[j]) + ddx, L1, iL1))
            ry[j] = T(_mic_inv(P(ry[j]) + ddy, L2, iL2))
            rz[j] = T(_mic_inv(P(rz[j]) + ddz, L3, iL3))
            if UPDATE_V
                vx[j] = T(fma(ddx, inv_h, P(vx[j])))
                vy[j] = T(fma(ddy, inv_h, P(vy[j])))
                vz[j] = T(fma(ddz, inv_h, P(vz[j])))
            end
            if UNWRAP
                rxu[j] = T(P(rxu[j]) + ddx)
                ryu[j] = T(P(ryu[j]) + ddy)
                rzu[j] = T(P(rzu[j]) + ddz)
            end
        end
        return true
    end
end

# Global-memory Float64 fallback for huge general clusters (> GEN_MAX_SMEM_ATOMS or > GEN_MAX_SMEM_EDGES).
@inline function _shake_general_global!(ox, oy, oz, lx, ly, lz,
                                        a0::Int, na::Int, e0::Int, ne::Int,
                                        atoms, parent, inv_mass, e1, e2, d_sq, inv_wsum,
                                        ref_x, ref_y, ref_z,
                                        rx, ry, rz, vx, vy, vz, rxu, ryu, rzu,
                                        L64::NTuple{3,Float64}, invL::NTuple{3,Float64},
                                        tol::Float64, maxiter::Int32, inv_h::Float64,
                                        ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    T = eltype(rx)
    L1, L2, L3 = L64; iL1, iL2, iL3 = invL
    @inbounds begin
        r0x = ref_x[a0 + 1]; r0y = ref_y[a0 + 1]; r0z = ref_z[a0 + 1]
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        j1 = atoms[a0 + 1]
        lx[a0 + 1] = _mic_inv(Float64(rx[j1]) - r0x, L1, iL1)
        ly[a0 + 1] = _mic_inv(Float64(ry[j1]) - r0y, L2, iL2)
        lz[a0 + 1] = _mic_inv(Float64(rz[j1]) - r0z, L3, iL3)
        for k in 2:na
            p = Int(parent[a0 + k])
            rkx = ref_x[a0 + k]; rky = ref_y[a0 + k]; rkz = ref_z[a0 + k]
            oxk = ox[a0 + p] + _mic_inv(rkx - ref_x[a0 + p], L1, iL1)
            oyk = oy[a0 + p] + _mic_inv(rky - ref_y[a0 + p], L2, iL2)
            ozk = oz[a0 + p] + _mic_inv(rkz - ref_z[a0 + p], L3, iL3)
            ox[a0 + k] = oxk; oy[a0 + k] = oyk; oz[a0 + k] = ozk
            j = atoms[a0 + k]
            lx[a0 + k] = oxk + _mic_inv(Float64(rx[j]) - rkx, L1, iL1)
            ly[a0 + k] = oyk + _mic_inv(Float64(ry[j]) - rky, L2, iL2)
            lz[a0 + k] = ozk + _mic_inv(Float64(rz[j]) - rkz, L3, iL3)
        end
        ok = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                su = a0 + Int(e1[e0 + e]); sv = a0 + Int(e2[e0 + e])
                lxu = lx[su]; lyu = ly[su]; lzu = lz[su]
                lxv = lx[sv]; lyv = ly[sv]; lzv = lz[sv]
                dx = lxu - lxv; dy = lyu - lyv; dz = lzu - lzv
                dsq = d_sq[e0 + e]
                diff = dsq - fma(dx, dx, fma(dy, dy, dz * dz))
                if !isfinite(diff)
                    step_ok = false; all_ok = false; break
                end
                if abs(diff) > tol * dsq
                    all_ok = false
                    bx = ox[su] - ox[sv]; by = oy[su] - oy[sv]; bz = oz[su] - oz[sv]
                    db = fma(dx, bx, fma(dy, by, dz * bz))
                    if !(isfinite(db) && 2.0 * abs(db) > 1e-14 * dsq)
                        step_ok = false; break
                    end
                    lam = (0.5 * diff * inv_wsum[e0 + e]) * _gen_inv64(db)
                    wul = inv_mass[su] * lam; wvl = inv_mass[sv] * lam
                    lx[su] = fma(wul, bx, lxu); ly[su] = fma(wul, by, lyu); lz[su] = fma(wul, bz, lzu)
                    lx[sv] = fma(-wvl, bx, lxv); ly[sv] = fma(-wvl, by, lyv); lz[sv] = fma(-wvl, bz, lzv)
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
                su = a0 + Int(e1[e0 + e]); sv = a0 + Int(e2[e0 + e])
                dx = lx[su] - lx[sv]; dy = ly[su] - ly[sv]; dz = lz[su] - lz[sv]
                dsq = d_sq[e0 + e]; diff = dsq - fma(dx, dx, fma(dy, dy, dz * dz))
                if !(isfinite(diff) && abs(diff) <= tol * dsq)
                    all_ok = false; break
                end
            end
            ok = all_ok
        end
        ok || return false
        for k in 1:na
            j = atoms[a0 + k]
            lxk = lx[a0 + k]; lyk = ly[a0 + k]; lzk = lz[a0 + k]
            if UPDATE_V || UNWRAP
                tx = ox[a0 + k] + _mic_inv(Float64(rx[j]) - ref_x[a0 + k], L1, iL1)
                ty = oy[a0 + k] + _mic_inv(Float64(ry[j]) - ref_y[a0 + k], L2, iL2)
                tz = oz[a0 + k] + _mic_inv(Float64(rz[j]) - ref_z[a0 + k], L3, iL3)
                ddx = lxk - tx; ddy = lyk - ty; ddz = lzk - tz
                if UPDATE_V
                    vx[j] = T(fma(ddx, inv_h, Float64(vx[j])))
                    vy[j] = T(fma(ddy, inv_h, Float64(vy[j])))
                    vz[j] = T(fma(ddz, inv_h, Float64(vz[j])))
                end
                if UNWRAP
                    rxu[j] = T(Float64(rxu[j]) + ddx)
                    ryu[j] = T(Float64(ryu[j]) + ddy)
                    rzu[j] = T(Float64(rzu[j]) + ddz)
                end
            end
            rx[j] = T(_mic_inv(r0x + lxk, L1, iL1))
            ry[j] = T(_mic_inv(r0y + lyk, L2, iL2))
            rz[j] = T(_mic_inv(r0z + lzk, L3, iL3))
        end
        return true
    end
end

@inline function _shake_general_dispatch!(::Val{F64}, gtopo, gbufs, status, status_offset::Int32,
                                          r, v, u, box, ctrl::Tuple{Float64,Int32,Float64},
                                          ::Val{UPDATE_V}, ::Val{UNWRAP}) where {F64,UPDATE_V,UNWRAP}
    atom_off = gtopo[1]; atom_len = gtopo[2]; edge_off = gtopo[3]; edge_len = gtopo[4]
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    tol64, maxiter, h64 = ctrl
    P = F64 ? Float64 : eltype(rx)
    ACAP = P === Float32 ? GEN_SHAKE_F32_SMEM_ATOMS : GEN_SHAKE_F64_SMEM_ATOMS
    ECAP = P === Float32 ? GEN_SHAKE_F32_SMEM_EDGES : GEN_SHAKE_F64_SMEM_EDGES
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))

    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    active = g <= length(atom_off)
    na32 = active ? @inbounds(atom_len[g]) : Int32(0)
    ne32 = active ? @inbounds(edge_len[g]) : Int32(0)
    eligible = active && na32 <= Int32(GEN_MAX_SMEM_ATOMS) && ne32 <= Int32(GEN_MAX_SMEM_EDGES)
    want_a = eligible ? na32 : Int32(0)
    want_e = eligible ? (na32 > ne32 ? na32 : ne32) : Int32(0)
    invLP, excl_a, excl_e = _block_box_and_scan2(LP, want_a, want_e)

    smem = CuStaticSharedArray(P, 4 * ACAP + 8 * ECAP)
    s_uv = CuStaticSharedArray(UInt32, ECAP)

    active || return nothing
    na = Int(na32); ne = Int(ne32)
    use_smem = eligible && (excl_a + want_a <= Int32(ACAP)) && (excl_e + want_e <= Int32(ECAP))
    a0 = @inbounds Int(atom_off[g]); e0 = @inbounds Int(edge_off[g])
    atoms_c = CUDA.Const(gtopo[5]); e1_c = CUDA.Const(gtopo[8]); e2_c = CUDA.Const(gtopo[9])
    refx_c = CUDA.Const(gbufs[1]); refy_c = CUDA.Const(gbufs[2]); refz_c = CUDA.Const(gbufs[3])

    ok = if use_smem
        invmP = P === Float32 ? CUDA.Const(gtopo[14]) : CUDA.Const(gtopo[7])
        dsqP  = P === Float32 ? CUDA.Const(gtopo[15]) : CUDA.Const(gtopo[10])
        invwP = P === Float32 ? CUDA.Const(gtopo[17]) : CUDA.Const(gtopo[12])
        tolP = _gen_tol(P, tol64)
        inv_hP = UPDATE_V ? inv(P(h64)) : zero(P)
        _shake_general_smem!(smem, s_uv, Val(ACAP), Val(ECAP),
                             Int(excl_a), Int(excl_e), a0, na, e0, ne,
                             atoms_c, invmP, e1_c, e2_c, dsqP, invwP, refx_c, refy_c, refz_c,
                             rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, LP, invLP, tolP, maxiter, inv_hP,
                             Val(UPDATE_V), Val(UNWRAP))
    else
        L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
        invL64 = P === Float64 ? invLP : (inv(L64[1]), inv(L64[2]), inv(L64[3]))
        inv_h64 = UPDATE_V ? inv(h64) : 0.0
        _shake_general_global!(gbufs[4], gbufs[5], gbufs[6], gbufs[7], gbufs[8], gbufs[9],
                               a0, na, e0, ne,
                               atoms_c, CUDA.Const(gtopo[6]), CUDA.Const(gtopo[7]), e1_c, e2_c,
                               CUDA.Const(gtopo[10]), CUDA.Const(gtopo[12]), refx_c, refy_c, refz_c,
                               rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, L64, invL64, tol64, maxiter, inv_h64,
                               Val(UPDATE_V), Val(UNWRAP))
    end
    @inbounds status[Int(status_offset) + Int(g)] = ok ? Int32(0) : Int32(1)
    return nothing
end

function _shake_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                r, v, u, box, ctrl::Tuple{Float64,Int32,Float64},
                                ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    return _shake_general_dispatch!(gtopo[13], gtopo, gbufs, status, status_offset,
                                    r, v, u, box, ctrl, Val(UPDATE_V), Val(UNWRAP))
end

# ------------------------------------------------------------------------------
# RATTLE SMEM fast path (single flat SMEM pool, single-read r/v setup, zero div/sqrt)
# Flat layout in `smem` (1 base pointer):
#   Atom slots [0..4*ACAP):   vx(0), vy(ACAP), vz(2*ACAP), w(3*ACAP)
#   Edge slots [4*ACAP..):    dx(+0), dy(+ECAP), dz(+2*ECAP), id(+3*ECAP), dl(+4*ECAP)
# ------------------------------------------------------------------------------

@inline function _rattle_general_smem!(smem, s_uv, ::Val{ACAP}, ::Val{ECAP},
                                       sb::Int, eb::Int, a0::Int, na::Int, e0::Int, ne::Int,
                                       atoms, inv_massP, e1, e2, d_lenP, inv_wsumP,
                                       rx, ry, rz, vx, vy, vz,
                                       LP::NTuple{3,P}, invLP::NTuple{3,P},
                                       tol::P, maxiter::Int32) where {P<:AbstractFloat,ACAP,ECAP}
    T = eltype(vx)
    L1, L2, L3 = LP; iL1, iL2, iL3 = invLP
    o_vx = sb; o_vy = sb + ACAP; o_vz = sb + 2 * ACAP; o_w = sb + 3 * ACAP
    eb0  = 4 * ACAP + eb
    o_dx = eb0;            o_dy = eb0 + ECAP;     o_dz = eb0 + 2 * ECAP
    o_id = eb0 + 3 * ECAP; o_dl = eb0 + 4 * ECAP
    @inbounds begin
        # Pass 1: stage atom positions once into temp (vx,vy,vz) and load inv_mass
        for k in 1:na
            j = atoms[a0 + k]
            smem[o_vx + k] = P(rx[j]); smem[o_vy + k] = P(ry[j]); smem[o_vz + k] = P(rz[j])
            smem[o_w + k]  = inv_massP[a0 + k]
        end
        # Pass 2: build edge bond vectors & precomputed inv_denom purely from SMEM coords
        for e in 1:ne
            u32 = e1[e0 + e]; v32 = e2[e0 + e]
            u = Int(u32); v = Int(v32)
            dx = _mic_inv(smem[o_vx + u] - smem[o_vx + v], L1, iL1)
            dy = _mic_inv(smem[o_vy + u] - smem[o_vy + v], L2, iL2)
            dz = _mic_inv(smem[o_vz + u] - smem[o_vz + v], L3, iL3)
            r2 = fma(dx, dx, fma(dy, dy, dz * dz))
            smem[o_dx + e] = dx; smem[o_dy + e] = dy; smem[o_dz + e] = dz
            smem[o_id + e] = (isfinite(r2) && r2 > zero(P)) ? (inv_wsumP[e0 + e] * _gen_inv(r2)) : zero(P)
            smem[o_dl + e] = d_lenP[e0 + e]
            s_uv[eb + e]   = (u32 % UInt32) | ((v32 % UInt32) << UInt32(16))
        end
        # Pass 3: load velocities into (vx,vy,vz) and compute vmax
        vmax_sq = zero(P)
        v_finite = true
        for k in 1:na
            j = atoms[a0 + k]
            vxk = P(vx[j]); vyk = P(vy[j]); vzk = P(vz[j])
            smem[o_vx + k] = vxk; smem[o_vy + k] = vyk; smem[o_vz + k] = vzk
            vm2 = fma(vxk, vxk, fma(vyk, vyk, vzk * vzk))
            if !isfinite(vm2)
                v_finite = false; break
            end
            vm2 > vmax_sq && (vmax_sq = vm2)
        end
        v_finite || return false
        vtol = tol * _gen_sqrt(vmax_sq)

        ok = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dx = smem[o_dx + e]; dy = smem[o_dy + e]; dz = smem[o_dz + e]
                vxu = smem[o_vx + u]; vyu = smem[o_vy + u]; vzu = smem[o_vz + u]
                vxv = smem[o_vx + v]; vyv = smem[o_vy + v]; vzv = smem[o_vz + v]
                dot_rv = fma(dx, vxu - vxv, fma(dy, vyu - vyv, dz * (vzu - vzv)))
                if !isfinite(dot_rv)
                    step_ok = false; all_ok = false; break
                end
                if abs(dot_rv) > vtol * smem[o_dl + e]
                    all_ok = false
                    id = smem[o_id + e]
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
                ok = true; break
            end
        end
        if !ok && step_ok
            all_ok = true
            for e in 1:ne
                uv = s_uv[eb + e]
                u = Int(uv & UInt32(0xffff)); v = Int(uv >> UInt32(16))
                dot_rv = fma(smem[o_dx + e], smem[o_vx + u] - smem[o_vx + v],
                         fma(smem[o_dy + e], smem[o_vy + u] - smem[o_vy + v],
                             smem[o_dz + e] * (smem[o_vz + u] - smem[o_vz + v])))
                if !(isfinite(dot_rv) && abs(dot_rv) <= vtol * smem[o_dl + e])
                    all_ok = false; break
                end
            end
            ok = all_ok
        end
        ok || return false

        for k in 1:na
            j = atoms[a0 + k]
            vx[j] = T(smem[o_vx + k]); vy[j] = T(smem[o_vy + k]); vz[j] = T(smem[o_vz + k])
        end
        return true
    end
end

@inline function _rattle_general_global!(ox, oy, oz, vlx, vly, vlz,
                                         a0::Int, na::Int, e0::Int, ne::Int,
                                         atoms, parent, inv_mass, e1, e2, d_len, inv_wsum,
                                         rx, ry, rz, vx, vy, vz,
                                         L64::NTuple{3,Float64}, invL::NTuple{3,Float64},
                                         tol::Float64, maxiter::Int32)
    T = eltype(vx)
    @inbounds begin
        _unwrap_general_current_inv!(ox, oy, oz, a0, atoms, parent, rx, ry, rz, a0, na, L64, invL)
        vmax_sq = 0.0; v_finite = true
        for k in 1:na
            j = atoms[a0 + k]
            vxk = Float64(vx[j]); vyk = Float64(vy[j]); vzk = Float64(vz[j])
            vlx[a0 + k] = vxk; vly[a0 + k] = vyk; vlz[a0 + k] = vzk
            vm2 = fma(vxk, vxk, fma(vyk, vyk, vzk * vzk))
            if !isfinite(vm2)
                v_finite = false; break
            end
            vm2 > vmax_sq && (vmax_sq = vm2)
        end
        v_finite || return false
        vtol = tol * _gen_sqrt64(vmax_sq)

        ok = false; step_ok = true
        for _ in Int32(1):maxiter
            all_ok = true
            for e in 1:ne
                su = a0 + Int(e1[e0 + e]); sv = a0 + Int(e2[e0 + e])
                dx = ox[su] - ox[sv]; dy = oy[su] - oy[sv]; dz = oz[su] - oz[sv]
                vxu = vlx[su]; vyu = vly[su]; vzu = vlz[su]
                vxv = vlx[sv]; vyv = vly[sv]; vzv = vlz[sv]
                dot_rv = fma(dx, vxu - vxv, fma(dy, vyu - vyv, dz * (vzu - vzv)))
                if !isfinite(dot_rv)
                    step_ok = false; all_ok = false; break
                end
                if abs(dot_rv) > vtol * d_len[e0 + e]
                    all_ok = false
                    r2 = fma(dx, dx, fma(dy, dy, dz * dz))
                    id = (isfinite(r2) && r2 > 0.0) ? (inv_wsum[e0 + e] * _gen_inv64(r2)) : 0.0
                    if !(isfinite(id) && id > 0.0)
                        step_ok = false; break
                    end
                    mu = -dot_rv * id
                    wum = inv_mass[su] * mu; wvm = inv_mass[sv] * mu
                    vlx[su] = fma(wum, dx, vxu); vly[su] = fma(wum, dy, vyu); vlz[su] = fma(wum, dz, vzu)
                    vlx[sv] = fma(-wvm, dx, vxv); vly[sv] = fma(-wvm, dy, vyv); vlz[sv] = fma(-wvm, dz, vzv)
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
                su = a0 + Int(e1[e0 + e]); sv = a0 + Int(e2[e0 + e])
                dx = ox[su] - ox[sv]; dy = oy[su] - oy[sv]; dz = oz[su] - oz[sv]
                dot_rv = fma(dx, vlx[su] - vlx[sv], fma(dy, vly[su] - vly[sv], dz * (vlz[su] - vlz[sv])))
                if !(isfinite(dot_rv) && abs(dot_rv) <= vtol * d_len[e0 + e])
                    all_ok = false; break
                end
            end
            ok = all_ok
        end
        ok || return false
        for k in 1:na
            j = atoms[a0 + k]
            vx[j] = T(vlx[a0 + k]); vy[j] = T(vly[a0 + k]); vz[j] = T(vlz[a0 + k])
        end
        return true
    end
end

@inline function _rattle_general_dispatch!(::Val{F64}, gtopo, gbufs, status, status_offset::Int32,
                                           r, v, box, tol64::Float64, maxiter::Int32) where {F64}
    atom_off = gtopo[1]; atom_len = gtopo[2]; edge_off = gtopo[3]; edge_len = gtopo[4]
    rx, ry, rz = r; vx, vy, vz = v
    P = F64 ? Float64 : eltype(vx)
    ACAP = P === Float32 ? GEN_RATTLE_F32_SMEM_ATOMS : GEN_RATTLE_F64_SMEM_ATOMS
    ECAP = P === Float32 ? GEN_RATTLE_F32_SMEM_EDGES : GEN_RATTLE_F64_SMEM_EDGES
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))

    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    active = g <= length(atom_off)
    na32 = active ? @inbounds(atom_len[g]) : Int32(0)
    ne32 = active ? @inbounds(edge_len[g]) : Int32(0)
    eligible = active && na32 <= Int32(GEN_MAX_SMEM_ATOMS) && ne32 <= Int32(GEN_MAX_SMEM_EDGES)
    want_a = eligible ? na32 : Int32(0)
    want_e = eligible ? ne32 : Int32(0)
    invLP, excl_a, excl_e = _block_box_and_scan2(LP, want_a, want_e)

    smem = CuStaticSharedArray(P, 4 * ACAP + 5 * ECAP)
    s_uv = CuStaticSharedArray(UInt32, ECAP)

    active || return nothing
    na = Int(na32); ne = Int(ne32)
    use_smem = eligible && (excl_a + want_a <= Int32(ACAP)) && (excl_e + want_e <= Int32(ECAP))
    a0 = @inbounds Int(atom_off[g]); e0 = @inbounds Int(edge_off[g])
    atoms_c = CUDA.Const(gtopo[5]); e1_c = CUDA.Const(gtopo[8]); e2_c = CUDA.Const(gtopo[9])

    ok = if use_smem
        invmP = P === Float32 ? CUDA.Const(gtopo[14]) : CUDA.Const(gtopo[7])
        dlenP = P === Float32 ? CUDA.Const(gtopo[16]) : CUDA.Const(gtopo[11])
        invwP = P === Float32 ? CUDA.Const(gtopo[17]) : CUDA.Const(gtopo[12])
        tolP = _gen_tol(P, tol64)
        _rattle_general_smem!(smem, s_uv, Val(ACAP), Val(ECAP),
                              Int(excl_a), Int(excl_e), a0, na, e0, ne,
                              atoms_c, invmP, e1_c, e2_c, dlenP, invwP,
                              rx, ry, rz, vx, vy, vz, LP, invLP, tolP, maxiter)
    else
        L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
        invL64 = P === Float64 ? invLP : (inv(L64[1]), inv(L64[2]), inv(L64[3]))
        _rattle_general_global!(gbufs[4], gbufs[5], gbufs[6], gbufs[7], gbufs[8], gbufs[9],
                                a0, na, e0, ne,
                                atoms_c, CUDA.Const(gtopo[6]), CUDA.Const(gtopo[7]), e1_c, e2_c,
                                CUDA.Const(gtopo[11]), CUDA.Const(gtopo[12]),
                                rx, ry, rz, vx, vy, vz, L64, invL64, tol64, maxiter)
    end
    @inbounds status[Int(status_offset) + Int(g)] = ok ? Int32(0) : Int32(2)
    return nothing
end

function _rattle_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                 r, v, box, tol::Float64, maxiter::Int32)
    return _rattle_general_dispatch!(gtopo[13], gtopo, gbufs, status, status_offset,
                                     r, v, box, tol, maxiter)
end

include("Launch.jl")
