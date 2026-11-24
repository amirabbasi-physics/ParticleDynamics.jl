# CUDA kernels for star clusters (k = 1..4): reference save, SHAKE, RATTLE,
# instantaneous constraint virial, intramolecular virial, and molecular scaling.

function _save_star_kernel!(refs, topo, r)
    ref_x, ref_y, ref_z = refs
    c_idx, h1, h2, h3, h4, k_bonds = topo
    rx, ry, rz = r
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        ref_x[i, 1] = Float64(rx[ic]); ref_y[i, 1] = Float64(ry[ic]); ref_z[i, 1] = Float64(rz[ic])
        j1 = h1[i]
        ref_x[i, 2] = Float64(rx[j1]); ref_y[i, 2] = Float64(ry[j1]); ref_z[i, 2] = Float64(rz[j1])
        if k >= Int32(2)
            j2 = h2[i]
            ref_x[i, 3] = Float64(rx[j2]); ref_y[i, 3] = Float64(ry[j2]); ref_z[i, 3] = Float64(rz[j2])
        end
        if k >= Int32(3)
            j3 = h3[i]
            ref_x[i, 4] = Float64(rx[j3]); ref_y[i, 4] = Float64(ry[j3]); ref_z[i, 4] = Float64(rz[j3])
        end
        if k >= Int32(4)
            j4 = h4[i]
            ref_x[i, 5] = Float64(rx[j4]); ref_y[i, 5] = Float64(ry[j4]); ref_z[i, 5] = Float64(rz[j4])
        end
    end
    return nothing
end

@inline function _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu,
                                       j::Int32, oc::SVector{3,P},
                                       xnew::SVector{3,P}, trial::SVector{3,P},
                                       LP::NTuple{3,P}, invLP::NTuple{3,P}, inv_h::P,
                                       ::Val{UPDATE_V}, ::Val{UNWRAP}) where {P<:AbstractFloat,UPDATE_V,UNWRAP}
    T = eltype(rx)
    dx = xnew - trial
    p = _mic3_inv(oc + xnew, LP, invLP)
    @inbounds begin
        rx[j] = T(p[1]); ry[j] = T(p[2]); rz[j] = T(p[3])
        if UPDATE_V
            vx[j] = T(fma(dx[1], inv_h, P(vx[j])))
            vy[j] = T(fma(dx[2], inv_h, P(vy[j])))
            vz[j] = T(fma(dx[3], inv_h, P(vz[j])))
        end
        if UNWRAP
            rxu[j] = T(P(rxu[j]) + dx[1])
            ryu[j] = T(P(ryu[j]) + dx[2])
            rzu[j] = T(P(rzu[j]) + dx[3])
        end
    end
    return nothing
end

@inline function _write_star_scaled_atom!(rx, ry, rz, j::Int32, p::SVector{3,Float64},
                                          Lnew::NTuple{3,Float64}, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    @inbounds begin
        rx[j] = T(WRAP ? _wrap_coord64(p[1], Lnew[1]) : p[1])
        ry[j] = T(WRAP ? _wrap_coord64(p[2], Lnew[2]) : p[2])
        rz[j] = T(WRAP ? _wrap_coord64(p[3], Lnew[3]) : p[3])
    end
    return nothing
end

# Single-launch SHAKE kernel for sorted k ∈ {1, 2, 3} star clusters (zero k=4 register
# overhead, near-100% warp homogeneity since stars are sorted by k, block-shared invL,
# native precision P = F64 ? Float64 : eltype(rx), inline device error latch).
function _shake_star123_kernel!(topo, dsqs, invm, refs, status, r, v, u, box,
                                ctrl::Tuple{Float64,Int32,Float64}, latch_cfg,
                                count::Int32,
                                ::Val{F64}, ::Val{UPDATE_V}, ::Val{UNWRAP}, ::Val{LATCH}) where {F64,UPDATE_V,UNWRAP,LATCH}
    c_idx, h1, h2, h3, _, k_bonds = topo
    d1_sq, d2_sq, d3_sq, _ = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, _ = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    P = F64 ? Float64 : eltype(rx)
    tol64, maxiter, h64 = ctrl
    tol = P === Float32 ? max(Float32(tol64), 8.0f0 * eps(Float32)) : P(tol64)
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > count && return nothing
    inv_h = UPDATE_V ? P(1.0 / h64) : zero(P)
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = P(inv_mc[i])
        oc = SVector{3,P}(P(ref_x[i, 1]), P(ref_y[i, 1]), P(ref_z[i, 1]))
        tc = _mic3_inv(_load3p(P, rx, ry, rz, ic) - oc, LP, invLP)
        if k == Int32(1)
            j1 = h1[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            xc, xh1, ok = shake_star1(-oh1, tc, th1, wc, P(inv_mh1[i]), P(d1_sq[i]))
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
            xc, xh1, xh2, ok = shake_star2(-oh1, -oh2, tc, th1, th2,
                                           wc, P(inv_mh1[i]), P(inv_mh2[i]), P(d1_sq[i]), P(d2_sq[i]), tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
            r3_old = SVector{3,P}(P(ref_x[i, 4]), P(ref_y[i, 4]), P(ref_z[i, 4]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP); oh3 = _mic3_inv(r3_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
            th3 = oh3 + _mic3_inv(_load3p(P, rx, ry, rz, j3) - r3_old, LP, invLP)
            xc, xh1, xh2, xh3, ok = shake_star3(-oh1, -oh2, -oh3, tc, th1, th2, th3,
                                                wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]),
                                                P(d1_sq[i]), P(d2_sq[i]), P(d3_sq[i]), tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        end
    end
    return nothing
end

# Dedicated k = 4 SHAKE kernel (launched only when k = 4 clusters exist).
function _shake_star4_kernel!(topo, dsqs, invm, refs, status, r, v, u, box,
                              ctrl::Tuple{Float64,Int32,Float64}, latch_cfg,
                              start_idx::Int32, count::Int32,
                              ::Val{F64}, ::Val{UPDATE_V}, ::Val{UNWRAP}, ::Val{LATCH}) where {F64,UPDATE_V,UNWRAP,LATCH}
    c_idx, h1, h2, h3, h4, _ = topo
    d1_sq, d2_sq, d3_sq, d4_sq = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    P = F64 ? Float64 : eltype(rx)
    tol64, maxiter, h64 = ctrl
    tol = P === Float32 ? max(Float32(tol64), 8.0f0 * eps(Float32)) : P(tol64)
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > count && return nothing
    i = start_idx + t - Int32(1)
    inv_h = UPDATE_V ? P(1.0 / h64) : zero(P)
    @inbounds begin
        ic = c_idx[i]; wc = P(inv_mc[i])
        oc = SVector{3,P}(P(ref_x[i, 1]), P(ref_y[i, 1]), P(ref_z[i, 1]))
        tc = _mic3_inv(_load3p(P, rx, ry, rz, ic) - oc, LP, invLP)
        j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
        r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
        r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
        r3_old = SVector{3,P}(P(ref_x[i, 4]), P(ref_y[i, 4]), P(ref_z[i, 4]))
        r4_old = SVector{3,P}(P(ref_x[i, 5]), P(ref_y[i, 5]), P(ref_z[i, 5]))
        oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP)
        oh3 = _mic3_inv(r3_old - oc, LP, invLP); oh4 = _mic3_inv(r4_old - oc, LP, invLP)
        th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
        th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
        th3 = oh3 + _mic3_inv(_load3p(P, rx, ry, rz, j3) - r3_old, LP, invLP)
        th4 = oh4 + _mic3_inv(_load3p(P, rx, ry, rz, j4) - r4_old, LP, invLP)
        xc, xh1, xh2, xh3, xh4, ok = shake_star4(-oh1, -oh2, -oh3, -oh4, tc, th1, th2, th3, th4,
                                                 wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]), P(inv_mh4[i]),
                                                 P(d1_sq[i]), P(d2_sq[i]), P(d3_sq[i]), P(d4_sq[i]), tol, maxiter)
        status[i] = ok ? Int32(0) : Int32(1)
        if !ok
            LATCH && _cc_latch!(latch_cfg)
            return nothing
        end
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j4, oc, xh4, th4, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
    end
    return nothing
end

# Single-launch RATTLE kernel for sorted k ∈ {1, 2, 3} with fused reference save & inline latch.
function _rattle_star123_kernel!(topo, invm, refs, status, r, v, box, latch_cfg,
                                 count::Int32,
                                 ::Val{F64}, ::Val{SAVE_REF}, ::Val{LATCH}) where {F64,SAVE_REF,LATCH}
    c_idx, h1, h2, h3, _, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, _ = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    P = F64 ? Float64 : T
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > count && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = P(inv_mc[i])
        rc = _load3p(P, rx, ry, rz, ic)
        vc = _load3p(P, vx, vy, vz, ic)
        if SAVE_REF
            ref_x[i, 1] = Float64(rc[1]); ref_y[i, 1] = Float64(rc[2]); ref_z[i, 1] = Float64(rc[3])
        end
        if k == Int32(1)
            j1 = h1[i]
            r1 = _load3p(P, rx, ry, rz, j1)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1)
            vc_n, vh1_n, ok = rattle_star1(d1, vc, vh1, wc, P(inv_mh1[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
                ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            d2 = _mic3_inv(rc - r2, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2)
            vc_n, vh1_n, vh2_n, ok = rattle_star2(d1, d2, vc, vh1, vh2, wc, P(inv_mh1[i]), P(inv_mh2[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2); r3 = _load3p(P, rx, ry, rz, j3)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
                ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
                ref_x[i, 4] = Float64(r3[1]); ref_y[i, 4] = Float64(r3[2]); ref_z[i, 4] = Float64(r3[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            d2 = _mic3_inv(rc - r2, LP, invLP)
            d3 = _mic3_inv(rc - r3, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2); vh3 = _load3p(P, vx, vy, vz, j3)
            vc_n, vh1_n, vh2_n, vh3_n, ok = rattle_star3(d1, d2, d3, vc, vh1, vh2, vh3,
                                                         wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
            vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
        end
    end
    return nothing
end

# Dedicated k = 4 RATTLE kernel (launched only when k = 4 clusters exist).
function _rattle_star4_kernel!(topo, invm, refs, status, r, v, box, latch_cfg,
                               start_idx::Int32, count::Int32,
                               ::Val{F64}, ::Val{SAVE_REF}, ::Val{LATCH}) where {F64,SAVE_REF,LATCH}
    c_idx, h1, h2, h3, h4, _ = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    P = F64 ? Float64 : T
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > count && return nothing
    i = start_idx + t - Int32(1)
    @inbounds begin
        ic = c_idx[i]; wc = P(inv_mc[i])
        rc = _load3p(P, rx, ry, rz, ic)
        vc = _load3p(P, vx, vy, vz, ic)
        j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
        r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2)
        r3 = _load3p(P, rx, ry, rz, j3); r4 = _load3p(P, rx, ry, rz, j4)
        if SAVE_REF
            ref_x[i, 1] = Float64(rc[1]); ref_y[i, 1] = Float64(rc[2]); ref_z[i, 1] = Float64(rc[3])
            ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
            ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
            ref_x[i, 4] = Float64(r3[1]); ref_y[i, 4] = Float64(r3[2]); ref_z[i, 4] = Float64(r3[3])
            ref_x[i, 5] = Float64(r4[1]); ref_y[i, 5] = Float64(r4[2]); ref_z[i, 5] = Float64(r4[3])
        end
        d1 = _mic3_inv(rc - r1, LP, invLP); d2 = _mic3_inv(rc - r2, LP, invLP)
        d3 = _mic3_inv(rc - r3, LP, invLP); d4 = _mic3_inv(rc - r4, LP, invLP)
        vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2)
        vh3 = _load3p(P, vx, vy, vz, j3); vh4 = _load3p(P, vx, vy, vz, j4)
        vc_n, vh1_n, vh2_n, vh3_n, vh4_n, ok = rattle_star4(d1, d2, d3, d4, vc, vh1, vh2, vh3, vh4,
                                                            wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]), P(inv_mh4[i]))
        status[i] = ok ? Int32(0) : Int32(2)
        if !ok
            LATCH && _cc_latch!(latch_cfg)
            return nothing
        end
        vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
        vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
        vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
        vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
        vx[j4] = T(vh4_n[1]); vy[j4] = T(vh4_n[2]); vz[j4] = T(vh4_n[3])
    end
    return nothing
end

@inline function _eval_star_virial(i, c_idx, h1, h2, h3, h4, k_bonds,
                                   inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4,
                                   rx, ry, rz, vx, vy, vz, fx, fy, fz, L64)
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        vc = _load3(vx, vy, vz, ic)
        fc = _load3(fx, fy, fz, ic)
        if k == Int32(1)
            j1 = h1[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            return constraint_virial_star1(d1, vc, _load3(vx, vy, vz, j1), fc, _load3(fx, fy, fz, j1), wc, inv_mh1[i])
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            return constraint_virial_star2(d1, d2, vc, _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2),
                                           fc, _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2),
                                           wc, inv_mh1[i], inv_mh2[i])
        elseif k == Int32(3)
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            return constraint_virial_star3(d1, d2, d3, vc,
                                           _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2), _load3(vx, vy, vz, j3),
                                           fc,
                                           _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2), _load3(fx, fy, fz, j3),
                                           wc, inv_mh1[i], inv_mh2[i], inv_mh3[i])
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            d4 = _mic3(rc - _load3(rx, ry, rz, j4), L64)
            return constraint_virial_star4(d1, d2, d3, d4, vc,
                                           _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2),
                                           _load3(vx, vy, vz, j3), _load3(vx, vy, vz, j4),
                                           fc,
                                           _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2),
                                           _load3(fx, fy, fz, j3), _load3(fx, fy, fz, j4),
                                           wc, inv_mh1[i], inv_mh2[i], inv_mh3[i], inv_mh4[i])
        end
    end
end

function _virial_star_kernel!(out, topo, invm, status, r, v, f, box, ::Val{BY_ATOM}) where {BY_ATOM}
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    rx, ry, rz = r; vx, vy, vz = v; fx, fy, fz = f
    T = eltype(out)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        w, ok = _eval_star_virial(i, c_idx, h1, h2, h3, h4, k_bonds,
                                  inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4,
                                  rx, ry, rz, vx, vy, vz, fx, fy, fz, L64)
        status[i] = ok ? Int32(0) : Int32(3)
        row = BY_ATOM ? Int(c_idx[i]) : i
        out[row, 1] = T(w[1]); out[row, 2] = T(w[2]); out[row, 3] = T(w[3])
        out[row, 4] = T(w[4]); out[row, 5] = T(w[5]); out[row, 6] = T(w[6])
    end
    return nothing
end

function _intramolecular_star_kernel!(out, topo, invm, r, f, box)
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    rx, ry, rz = r; fx, fy, fz = f
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        fc = _load3(fx, fy, fz, ic)
        mtot = mc; com_x = 0.0; com_y = 0.0; com_z = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        x1 = _mic3(_load3(rx, ry, rz, j1) - rc, L64)
        mtot += m1; com_x += m1 * x1[1]; com_y += m1 * x1[2]; com_z += m1 * x1[3]

        j2 = ic; x2 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            x2 = _mic3(_load3(rx, ry, rz, j2) - rc, L64)
            mtot += m2; com_x += m2 * x2[1]; com_y += m2 * x2[2]; com_z += m2 * x2[3]
        end
        j3 = ic; x3 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            x3 = _mic3(_load3(rx, ry, rz, j3) - rc, L64)
            mtot += m3; com_x += m3 * x3[1]; com_y += m3 * x3[2]; com_z += m3 * x3[3]
        end
        j4 = ic; x4 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            x4 = _mic3(_load3(rx, ry, rz, j4) - rc, L64)
            mtot += m4; com_x += m4 * x4[1]; com_y += m4 * x4[2]; com_z += m4 * x4[3]
        end

        com = SVector{3,Float64}(com_x / mtot, com_y / mtot, com_z / mtot)
        acc = _dot3(-com, fc) + _dot3(x1 - com, _load3(fx, fy, fz, j1))
        k >= Int32(2) && (acc += _dot3(x2 - com, _load3(fx, fy, fz, j2)))
        k >= Int32(3) && (acc += _dot3(x3 - com, _load3(fx, fy, fz, j3)))
        k >= Int32(4) && (acc += _dot3(x4 - com, _load3(fx, fy, fz, j4)))
        out[i] = acc
    end
    return nothing
end

function _scale_star_kernel!(r, topo, invm,
                             s::NTuple{3,Float64}, Lold::NTuple{3,Float64}, Lnew::NTuple{3,Float64},
                             ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        r1 = _load3(rx, ry, rz, j1)
        x1 = WRAP ? _mic3(r1 - rc, Lold) : (r1 - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

        j2 = ic; x2 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            r2 = _load3(rx, ry, rz, j2)
            x2 = WRAP ? _mic3(r2 - rc, Lold) : (r2 - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        j3 = ic; x3 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            r3 = _load3(rx, ry, rz, j3)
            x3 = WRAP ? _mic3(r3 - rc, Lold) : (r3 - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        j4 = ic; x4 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            r4 = _load3(rx, ry, rz, j4)
            x4 = WRAP ? _mic3(r4 - rc, Lold) : (r4 - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end

        com = rc + SVector{3,Float64}(cx / mtot, cy / mtot, cz / mtot)
        d = SVector{3,Float64}((s[1] - 1.0) * com[1], (s[2] - 1.0) * com[2], (s[3] - 1.0) * com[3])
        _write_star_scaled_atom!(rx, ry, rz, ic, rc + d, Lnew, Val(WRAP))
        _write_star_scaled_atom!(rx, ry, rz, j1, rc + x1 + d, Lnew, Val(WRAP))
        k >= Int32(2) && _write_star_scaled_atom!(rx, ry, rz, j2, rc + x2 + d, Lnew, Val(WRAP))
        k >= Int32(3) && _write_star_scaled_atom!(rx, ry, rz, j3, rc + x3 + d, Lnew, Val(WRAP))
        k >= Int32(4) && _write_star_scaled_atom!(rx, ry, rz, j4, rc + x4 + d, Lnew, Val(WRAP))
    end
    return nothing
end
