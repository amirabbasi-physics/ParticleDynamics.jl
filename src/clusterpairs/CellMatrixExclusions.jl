# =========================
#   CellMatrix Unsort Scatter & Atomic-Free Water / Solute Exclusions
# =========================
# 1. `_cm_unsort_scatter_kernel!`: coalesced flat-slot unsort of AoS `fc` (and
#    `Ec`/`Vc` in `:full`, or self-energies in `:scalar`) into storage order
#    (`set`/`add`), zeroing slot accumulators in the same pass.
# 2. `_cm_water_excl_kernel!`: 1 thread per rigid water `(O, H1, H2)`, evaluates
#    smooth reciprocal subtraction `-C q_a q_b P_f(r²)` (and `P_e` when energy
#    requested) with ZERO atomics (disjoint molecules!).
# 3. `_cm_solute_excl_kernel!`: 1 thread per solute atom over its sorted CSR
#    exception row — ZERO force atomics (100% bitwise deterministic!), handles
#    1-2/1-3 exclusions, 1-4 scaled Coulomb/LJ, LJPME dispersion cancellation,
#    and `LJClusterSwitch` (`:force_switch` / `:potential_switch`).

@inline _cm_read_slot(v::AbstractVector{T}, s, ::Type{T}) where {T<:AbstractFloat} = @inbounds v[s]
@inline _cm_read_slot(v::AbstractVector{Int64}, s, ::Type{Float32}) = (@inbounds Float32(v[s])) * FIXED64_INV_SCALE
@inline _cm_read_slot(m::AbstractMatrix{T}, d::Integer, s, ::Type{T}) where {T<:AbstractFloat} = @inbounds m[d, s]
@inline _cm_read_slot(m::AbstractMatrix{Int64}, d::Integer, s, ::Type{Float32}) = (@inbounds Float32(m[d, s])) * FIXED64_INV_SCALE

# =========================
#   1. Coalesced Flat-Slot Unsort Scatter
# =========================
function _cm_unsort_scatter_kernel!(fx, fy, fz, Epot, V, E_scalar,
                                    fc, Ec, Vc, orig, typ_s, ljp_s, alloc_cnt,
                                    q, s6t, s6_u::T, counts,
                                    halfCself::T, halfdself::T,
                                    ::Val{LJK}, ::Val{CHARGED}, ::Val{DISP},
                                    ::Val{EM}, ::Val{ADD}) where {T,LJK,CHARGED,DISP,EM,ADD}
    @inbounds begin
        counts[CL_ERR] != Int32(0) && return
        n_live = alloc_cnt[1] << Int32(6)
    end
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    orig = CUDA.Const(orig); typ_s = CUDA.Const(typ_s); ljp_s = CUDA.Const(ljp_s)
    q = CUDA.Const(q); s6t = CUDA.Const(s6t)

    self_acc = 0.0
    Z = eltype(fc)
    @inbounds if s <= n_live
        i = orig[s]
        if i != Int32(0)
            fxs = _read_force(fc, s, 1, T)
            fys = _read_force(fc, s, 2, T)
            fzs = _read_force(fc, s, 3, T)
            if ADD
                fx[i] += fxs; fy[i] += fys; fz[i] += fzs
            else
                fx[i] = fxs; fy[i] = fys; fz[i] = fzs
            end
            if EM === :full
                ei = _cm_read_slot(Ec, s, T)
                if CHARGED
                    qi = q[i]
                    ei -= halfCself * qi * qi
                end
                if DISP
                    tt = typ_s[s]
                    s6i = if tt == Int32(0)
                        zero(T)
                    elseif LJK == LJ_UNIFORM
                        s6_u
                    elseif LJK == LJ_SEPARABLE
                        ljp_s[s][1]
                    else
                        s6t[tt]
                    end
                    ei += halfdself * s6i * s6i
                end
                Epot[i] = ADD ? (Epot[i] + ei) : ei
                V[i, 1] = _cm_read_slot(Vc, 1, s, T)
                V[i, 2] = _cm_read_slot(Vc, 2, s, T)
                V[i, 3] = _cm_read_slot(Vc, 3, s, T)
                V[i, 4] = _cm_read_slot(Vc, 4, s, T)
                V[i, 5] = _cm_read_slot(Vc, 5, s, T)
                V[i, 6] = _cm_read_slot(Vc, 6, s, T)
            elseif EM === :scalar
                if CHARGED
                    qi = Float64(q[i])
                    self_acc -= Float64(halfCself) * qi * qi
                end
                if DISP
                    tt = typ_s[s]
                    s6i = if tt == Int32(0)
                        0.0
                    elseif LJK == LJ_UNIFORM
                        Float64(s6_u)
                    elseif LJK == LJ_SEPARABLE
                        Float64(ljp_s[s][1])
                    else
                        Float64(s6t[tt])
                    end
                    self_acc += Float64(halfdself) * s6i * s6i
                end
            end
        end
        fc[1, s] = zero(Z); fc[2, s] = zero(Z); fc[3, s] = zero(Z)
        if EM === :full
            Ec[s] = zero(Z)
            Vc[1, s] = zero(Z); Vc[2, s] = zero(Z); Vc[3, s] = zero(Z)
            Vc[4, s] = zero(Z); Vc[5, s] = zero(Z); Vc[6, s] = zero(Z)
        end
    end

    if EM === :scalar && (CHARGED || DISP)
        s64 = _cm_warp_sum_f64(self_acc)
        lane == Int32(0) && s64 != 0.0 && (Definitions.@red E_scalar[1] += s64)
    end
    return
end

# =========================
#   2. Rigid-Water Smooth Reciprocal Subtraction (0 force atomics!)
# =========================
@inline _cm_excl_rsqrt(r2::T, ::Val{FAST}) where {T,FAST} =
    (FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)

@inline function _cm_water_pair_eval(dx::T, dy::T, dz::T, cq::T, coul::CP,
                                     ::Val{EM}, ::Val{FAST}) where {T,CP,EM,FAST}
    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
    if r2 < coul.rc2
        x = muladd(r2, coul.sx, -one(T))
        pf = poly_eval(coul, coul.pf, x, Val(FAST))
        f = -cq * pf
        if EM !== :none
            pe = poly_eval(coul, coul.pe, x, Val(FAST))
            u = cq * pe
            return f, u, r2
        end
        return f, zero(T), r2
    elseif coul.has_mesh
        rinv = _cm_excl_rsqrt(r2, Val(FAST))
        f = -cq * rinv * rinv * rinv
        u = EM !== :none ? (-cq * rinv) : zero(T)
        return f, u, r2
    else
        return zero(T), zero(T), r2
    end
end

function _cm_water_excl_kernel!(fx, fy, fz, Epot, V, E_scalar, vtrace,
                                water_o, water_h1, water_h2, n_waters::Int32,
                                rx, ry, rz, q, box::Union{NTuple{3,T},AbstractVector{T}},
                                counts, coul::CP,
                                ::Val{EM}, ::Val{VT}, ::Val{FAST}) where {T,CP,EM,VT,FAST}
    @inbounds counts[CL_ERR] != Int32(0) && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    w = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz

    water_o = CUDA.Const(water_o); water_h1 = CUDA.Const(water_h1); water_h2 = CUDA.Const(water_h2)
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz); q = CUDA.Const(q)

    e_tot = 0.0
    wt_tot = 0.0
    @inbounds if w <= n_waters
        o = water_o[w]; h1 = water_h1[w]; h2 = water_h2[w]
        xo = rx[o]; yo = ry[o]; zo = rz[o]; qo = coul.C * q[o]
        x1 = rx[h1]; y1 = ry[h1]; z1 = rz[h1]; q1 = q[h1]
        x2 = rx[h2]; y2 = ry[h2]; z2 = rz[h2]; q2 = q[h2]

        # Pair 1: O - H1
        dx1 = periodic_delta(xo, x1, hx, Lx)
        dy1 = periodic_delta(yo, y1, hy, Ly)
        dz1 = periodic_delta(zo, z1, hz, Lz)
        f1, u1, r2_1 = _cm_water_pair_eval(dx1, dy1, dz1, qo * q1, coul, Val(EM), Val(FAST))

        # Pair 2: O - H2
        dx2 = periodic_delta(xo, x2, hx, Lx)
        dy2 = periodic_delta(yo, y2, hy, Ly)
        dz2 = periodic_delta(zo, z2, hz, Lz)
        f2, u2, r2_2 = _cm_water_pair_eval(dx2, dy2, dz2, qo * q2, coul, Val(EM), Val(FAST))

        # Pair 3: H1 - H2
        dx3 = periodic_delta(x1, x2, hx, Lx)
        dy3 = periodic_delta(y1, y2, hy, Ly)
        dz3 = periodic_delta(z1, z2, hz, Lz)
        f3, u3, r2_3 = _cm_water_pair_eval(dx3, dy3, dz3, coul.C * q1 * q2, coul, Val(EM), Val(FAST))

        f1x = f1 * dx1; f1y = f1 * dy1; f1z = f1 * dz1
        f2x = f2 * dx2; f2y = f2 * dy2; f2z = f2 * dz2
        f3x = f3 * dx3; f3y = f3 * dy3; f3z = f3 * dz3

        fx[o]  += f1x + f2x; fy[o]  += f1y + f2y; fz[o]  += f1z + f2z
        fx[h1] += -f1x + f3x; fy[h1] += -f1y + f3y; fz[h1] += -f1z + f3z
        fx[h2] += -f2x - f3x; fy[h2] += -f2y - f3y; fz[h2] += -f2z - f3z

        if VT
            wt_tot = Float64(f1 * r2_1) + Float64(f2 * r2_2) + Float64(f3 * r2_3)
        end
        if EM === :scalar
            e_tot = Float64(u1) + Float64(u2) + Float64(u3)
        elseif EM === :full
            hu1 = T(0.5) * u1; hu2 = T(0.5) * u2; hu3 = T(0.5) * u3
            Epot[o]  += hu1 + hu2
            Epot[h1] += hu1 + hu3
            Epot[h2] += hu2 + hu3

            v1_1 = T(0.5) * f1x * dx1; v1_2 = T(0.5) * f1y * dy1; v1_3 = T(0.5) * f1z * dz1
            v1_4 = T(0.5) * f1x * dy1; v1_5 = T(0.5) * f1x * dz1; v1_6 = T(0.5) * f1y * dz1
            v2_1 = T(0.5) * f2x * dx2; v2_2 = T(0.5) * f2y * dy2; v2_3 = T(0.5) * f2z * dz2
            v2_4 = T(0.5) * f2x * dy2; v2_5 = T(0.5) * f2x * dz2; v2_6 = T(0.5) * f2y * dz2
            v3_1 = T(0.5) * f3x * dx3; v3_2 = T(0.5) * f3y * dy3; v3_3 = T(0.5) * f3z * dz3
            v3_4 = T(0.5) * f3x * dy3; v3_5 = T(0.5) * f3x * dz3; v3_6 = T(0.5) * f3y * dz3

            V[o, 1]  += v1_1 + v2_1; V[o, 2]  += v1_2 + v2_2; V[o, 3]  += v1_3 + v2_3
            V[o, 4]  += v1_4 + v2_4; V[o, 5]  += v1_5 + v2_5; V[o, 6]  += v1_6 + v2_6
            V[h1, 1] += v1_1 + v3_1; V[h1, 2] += v1_2 + v3_2; V[h1, 3] += v1_3 + v3_3
            V[h1, 4] += v1_4 + v3_4; V[h1, 5] += v1_5 + v3_5; V[h1, 6] += v1_6 + v3_6
            V[h2, 1] += v2_1 + v3_1; V[h2, 2] += v2_2 + v3_2; V[h2, 3] += v2_3 + v3_3
            V[h2, 4] += v2_4 + v3_4; V[h2, 5] += v2_5 + v3_5; V[h2, 6] += v2_6 + v3_6
        end
    end

    if EM === :scalar
        e64 = _cm_warp_sum_f64(e_tot)
        lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    end
    if VT
        w64 = _cm_warp_sum_f64(wt_tot)
        lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtrace[1] += w64)
    end
    return
end

# =========================
#   3. General Solute Exclusions & 1-4 Scaled Pairs (Per-Atom CSR, 0 force atomics!)
# =========================
@inline function _cm_solute_pair_eval(r2::T, qi_c::T, qj::T, sc::T, slj::T, flg::UInt8,
                                      ti::Int32, s6i::T, j::Int32, typ, s6t, ljp, ntypes::Int32,
                                      coul::CP, disp::DPL, ljsw::LJClusterSwitch{T,VDWMOD},
                                      ::Val{LJK}, ::Val{COUL}, ::Val{EM}, ::Val{DISP},
                                      ::Val{FAST}) where {T,CP,DPL,VDWMOD,LJK,COUL,EM,DISP,FAST}
    E = EM !== :none
    f = zero(T)
    u = zero(T)
    rinv = zero(T)
    have_rinv = false

    # --- Coulomb part ---
    if COUL
        cq = qi_c * qj
        if cq != zero(T)
            if r2 < coul.rc2
                x = muladd(r2, coul.sx, -one(T))
                pf = poly_eval(coul, coul.pf, x, Val(FAST))
                if sc != zero(T)
                    rinv = _cm_excl_rsqrt(r2, Val(FAST))
                    have_rinv = true
                    f += cq * (sc * rinv * rinv * rinv - pf)
                    if E
                        pe = poly_eval(coul, coul.pe, x, Val(FAST))
                        esh_c = (flg != UInt8(0)) ? coul.eshift : zero(T)
                        u += cq * (sc * rinv + pe - esh_c)
                    end
                else
                    f -= cq * pf
                    if E
                        pe = poly_eval(coul, coul.pe, x, Val(FAST))
                        u += cq * pe
                    end
                end
            elseif coul.has_mesh
                dsc = sc - one(T)
                if dsc != zero(T)
                    rinv = _cm_excl_rsqrt(r2, Val(FAST))
                    have_rinv = true
                    f += dsc * cq * rinv * rinv * rinv
                    E && (u += dsc * cq * rinv)
                end
            elseif sc != zero(T)
                rinv = _cm_excl_rsqrt(r2, Val(FAST))
                have_rinv = true
                f += sc * cq * rinv * rinv * rinv
                E && (u += sc * cq * rinv)
            end
        end
    end

    # --- LJ + Lattice Dispersion part ---
    if LJK != LJ_NONE && (DISP || slj != zero(T))
        @inbounds if LJK == LJ_MIXED
            m4e, _, mf2, esh = ljp[1]
            sij = T(0.5) * (s6i + s6t[j]); s2 = sij * sij; s6v = s2 * s2 * s2
            c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; c6m = c6
        else
            tj = typ[j]
            c6, c12, lrc2, esh = ljp[(ti - Int32(1)) * ntypes + tj]
            c6m = DISP ? (s6i * s6t[tj]) : c6
        end

        if DISP
            if (c6m != zero(T)) | (c12 != zero(T)) | (c6 != zero(T))
                rinv2 = one(T) / r2
                ir6 = rinv2 * rinv2 * rinv2
                if r2 < disp.rc2
                    x6 = muladd(r2, disp.sx, -one(T))
                    pf6 = poly_eval(disp, disp.pf, x6, Val(FAST))
                    f += c6m * pf6
                    if E
                        pe6 = poly_eval(disp, disp.pe, x6, Val(FAST))
                        u += c6m * pe6
                    end
                    if slj != zero(T)
                        fl = (T(12) * c12 * ir6 - T(6) * c6m) * ir6 * rinv2
                        ul = E ? ((c12 * ir6 * ir6 - esh) - c6m * ir6) : zero(T)
                        if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM
                            dc6 = c6 - c6m
                            if dc6 != zero(T)
                                if !have_rinv
                                    rinv = _cm_excl_rsqrt(r2, Val(FAST))
                                    have_rinv = true
                                end
                                t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                                t2 = t * t
                                sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                                om = one(T) - t
                                dsw = T(-30) * t2 * om * om * disp.inv_dw
                                u0_dc = -dc6 * ir6
                                f0_dc = -T(6) * dc6 * ir6 * rinv2
                                fl += sw * f0_dc - (dsw * rinv) * u0_dc
                                E && (ul += sw * u0_dc)
                            end
                        end
                        f += slj * fl
                        E && (u += slj * ul)
                    end
                else
                    d = one(T) - slj
                    if d != zero(T)
                        f += T(6) * d * c6m * ir6 * rinv2
                        E && (u += d * c6m * ir6)
                    end
                end
            end
        elseif slj != zero(T) && (r2 < lrc2) && ((c6 != zero(T)) | (c12 != zero(T)))
            rinv2 = one(T) / r2
            ir6 = rinv2 * rinv2 * rinv2
            if VDWMOD == 1
                if !have_rinv
                    rinv = _cm_excl_rsqrt(r2, Val(FAST))
                    have_rinv = true
                end
                r = r2 * rinv
                xs = max(r - ljsw.rsw, zero(T))
                xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
                f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                df = c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) -
                     c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
                f += slj * (f0 - df * rinv)
                if E
                    u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
                    du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                         c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
                    u += slj * (u0 + du)
                end
            elseif VDWMOD == 2
                if !have_rinv
                    rinv = _cm_excl_rsqrt(r2, Val(FAST))
                    have_rinv = true
                end
                t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
                t2 = t * t
                sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                om = one(T) - t
                dsw = T(-30) * t2 * om * om * ljsw.inv_d
                f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                u0 = (c12 * ir6 - c6) * ir6
                f += slj * (sw * f0 - (dsw * rinv) * u0)
                E && (u += slj * (sw * u0))
            else
                f += slj * ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
                E && (u += slj * ((c12 * ir6 - c6) * ir6 - esh))
            end
        end
    end
    return f, u
end

function _cm_solute_excl_kernel!(fx, fy, fz, Epot, V, E_scalar, vtrace,
                                 sol_atoms, sol_off, sol_j, sol_sc, sol_slj, sol_flags, n_sol_atoms::Int32,
                                 rx, ry, rz, q, typ, s6t, ljp, ntypes::Int32,
                                 box::Union{NTuple{3,T},AbstractVector{T}}, counts,
                                 coul::CP, disp::DPL, ljsw::LJSW,
                                 ::Val{LJK}, ::Val{COUL}, ::Val{EM}, ::Val{VT},
                                 ::Val{DISP}, ::Val{FAST}) where {T,CP,DPL,LJSW,LJK,COUL,EM,VT,DISP,FAST}
    @inbounds counts[CL_ERR] != Int32(0) && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz

    sol_atoms = CUDA.Const(sol_atoms); sol_off = CUDA.Const(sol_off); sol_j = CUDA.Const(sol_j)
    sol_sc = CUDA.Const(sol_sc); sol_slj = CUDA.Const(sol_slj); sol_flags = CUDA.Const(sol_flags)
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz)
    q = CUDA.Const(q); typ = CUDA.Const(typ); s6t = CUDA.Const(s6t); ljp = CUDA.Const(ljp)

    e_acc = 0.0
    wt_acc = 0.0
    @inbounds if idx <= n_sol_atoms
        i = sol_atoms[idx]
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        qi_c = COUL ? (coul.C * q[i]) : zero(T)
        ti = (LJK != LJ_NONE && LJK != LJ_MIXED) ? typ[i] : Int32(1)
        s6i = if LJK == LJ_MIXED
            s6t[i]
        elseif LJK != LJ_NONE && DISP
            s6t[ti]
        else
            zero(T)
        end
        fxi = zero(T); fyi = zero(T); fzi = zero(T)
        ei = zero(T)
        v1 = zero(T); v2 = zero(T); v3 = zero(T)
        v4 = zero(T); v5 = zero(T); v6 = zero(T)
        p0 = sol_off[idx]
        p1 = sol_off[idx + Int32(1)] - Int32(1)
        for p in p0:p1
            j = sol_j[p]
            dx = periodic_delta(xi, rx[j], hx, Lx)
            dy = periodic_delta(yi, ry[j], hy, Ly)
            dz = periodic_delta(zi, rz[j], hz, Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            qj = COUL ? q[j] : zero(T)
            f, u = _cm_solute_pair_eval(r2, qi_c, qj, sol_sc[p], sol_slj[p], sol_flags[p],
                                        ti, s6i, j, typ, s6t, ljp, ntypes, coul, disp, ljsw,
                                        Val(LJK), Val(COUL), Val(EM), Val(DISP), Val(FAST))
            fxp = f * dx; fyp = f * dy; fzp = f * dz
            fxi += fxp; fyi += fyp; fzi += fzp
            VT && (wt_acc += 0.5 * Float64(f * r2))
            if EM === :scalar
                e_acc += 0.5 * Float64(u)
            elseif EM === :full
                ei += T(0.5) * u
                v1 += T(0.5) * fxp * dx; v2 += T(0.5) * fyp * dy; v3 += T(0.5) * fzp * dz
                v4 += T(0.5) * fxp * dy; v5 += T(0.5) * fxp * dz; v6 += T(0.5) * fyp * dz
            end
        end
        fx[i] += fxi; fy[i] += fyi; fz[i] += fzi
        if EM === :full
            Epot[i] += ei
            V[i, 1] += v1; V[i, 2] += v2; V[i, 3] += v3
            V[i, 4] += v4; V[i, 5] += v5; V[i, 6] += v6
        end
    end

    if EM === :scalar
        e64 = _cm_warp_sum_f64(e_acc)
        lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    end
    if VT
        w64 = _cm_warp_sum_f64(wt_acc)
        lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtrace[1] += w64)
    end
    return
end

# =========================
#   Host Enqueue Interface
# =========================
"""
    enqueue_unsort_scatter!(cm::CellMatrixEngine, rx, ry, rz, q, fx, fy, fz, Epot, V,
                            ::Val{EM}=Val(:none); add=false)

Unsort super-cluster slot forces (and energies/virials in `:full`, or self-energies
in `:scalar`) into storage order and zero the slot buffers. `add=false` overwrites
`fx, fy, fz` (and `Epot`); `add=true` adds into them (for mesh-gather-first overlap).
"""
function enqueue_unsort_scatter!(cm::CellMatrixEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V,
                                 ::Val{EM}=Val(:none); add::Bool=false) where {T,EM}
    (EM === :none || EM === :scalar || EM === :full) ||
        throw(ArgumentError("CellMatrix energy mode must be :none, :scalar or :full (got :$EM)."))
    cm.N == 0 && return nothing
    charged = cm.coulomb && q !== nothing
    qq = charged ? q : cm.s6t
    ep = Epot === nothing ? cm.s6t : Epot
    vv = V === nothing ? cm.Vc : V
    fc_buf = cm.use_fixed64 ? cm.fc_i64 : cm.fc
    Ec_buf = cm.use_fixed64 ? cm.Ec_i64 : cm.Ec
    Vc_buf = cm.use_fixed64 ? cm.Vc_i64 : cm.Vc
    th, bl = _launch1(cm.max_slots)
    @cuda threads=th blocks=bl _cm_unsort_scatter_kernel!(
        fx, fy, fz, ep, vv, cm.E_scalar,
        fc_buf, Ec_buf, Vc_buf, cm.orig, cm.typ_s, cm.ljp_s, cm.alloc_cnt,
        qq, cm.s6t, cm.s6_uniform, cm.counts,
        T(0.5) * cm.coul.C * cm.selfc, T(0.5) * cm.dselfc,
        Val(cm.ljk), Val(charged), Val(cm.dispersion), Val(EM), Val(add),
    )
    return nothing
end

"""
    enqueue_exclusions!(cm::CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                        ::Val{EM}=Val(:none); trace=false)

Enqueue the rigid-water smooth reciprocal subtraction kernel (when `n_waters > 0`)
and the general solute exclusion / 1-4 kernel (when `n_sol_atoms > 0`). Skips
empty kernels completely (zero wasted launches on pure water / salt).
"""
function enqueue_exclusions!(cm::CellMatrixEngine{T}, rx, ry, rz, q, typ, fx, fy, fz, Epot, V,
                             ::Val{EM}=Val(:none); trace::Bool=false) where {T,EM}
    (EM === :none || EM === :scalar || EM === :full) ||
        throw(ArgumentError("CellMatrix energy mode must be :none, :scalar or :full (got :$EM)."))
    cm.N == 0 && return nothing
    fast = FAST_PAIR_BODY[]
    charged = cm.coulomb && q !== nothing
    qq = charged ? q : cm.s6t
    tt = typ === nothing ? cm.orig : typ
    ep = Epot === nothing ? cm.s6t : Epot
    vv = V === nothing ? cm.Vc : V

    if charged && cm.n_waters > 0
        th_w = cm.n_waters <= 8192 ? 128 : 256
        th, bl = _launch1(cm.n_waters, th_w)
        @cuda threads=th blocks=bl _cm_water_excl_kernel!(
            fx, fy, fz, ep, vv, cm.E_scalar, cm.vtrace,
            cm.water_o, cm.water_h1, cm.water_h2, Int32(cm.n_waters),
            rx, ry, rz, qq, cm.geom, cm.counts, cm.coul,
            Val(EM), Val(trace), Val(fast),
        )
    end
    if cm.n_sol_atoms > 0
        th_s = cm.n_sol_atoms <= 4096 ? 32 : (cm.n_sol_atoms <= 16384 ? 64 : 128)
        th, bl = _launch1(cm.n_sol_atoms, th_s)
        @cuda threads=th blocks=bl _cm_solute_excl_kernel!(
            fx, fy, fz, ep, vv, cm.E_scalar, cm.vtrace,
            cm.sol_atoms, cm.sol_off, cm.sol_j, cm.sol_sc, cm.sol_slj, cm.sol_flags, Int32(cm.n_sol_atoms),
            rx, ry, rz, qq, tt, cm.s6t, cm.ljp, cm.ntypes,
            cm.geom, cm.counts, cm.coul, cm.disp, cm.ljsw,
            Val(cm.ljk), Val(charged), Val(EM), Val(trace), Val(cm.dispersion), Val(fast),
        )
    end
    return nothing
end
