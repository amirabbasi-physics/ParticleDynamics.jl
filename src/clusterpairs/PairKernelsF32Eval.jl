# =========================
#   F32-Shift Direct-Space Inline Pair Evaluators
# =========================
# Shared inline evaluators for `_cluster_pair_kernel_f32shift_v3!` and
# `_cluster_pair_kernel_f32shift_fast!`: exact per-tile `slow_mask` classifier,
# general slow-path evaluator (`_f32_eval_slow`), and lean fast-path evaluators
# (`_f32_eval_fast_coul`, `_f32_eval_fast_lj`, `_f32_eval_fast_slow`).

@inline _read_sljp2(sljp2::CuDeviceVector{NTuple{2,Float32}}, idx::Int32) = _ldg_v2f32(sljp2, idx)
@inline _read_sljp2(sljp2::CuDeviceVector{UInt64}, idx::Int32) = _lds_v2f32(sljp2, idx)

@inline function _compute_slow_mask_f32(imask::UInt32, ent::UInt32, cj::Int32, sh_id::Int32,
                                        S::Int32, wj::Int32, lane::Int32, e::Int32,
                                        xid, masks)
    hasx = (ent & UInt32(1)) != UInt32(0)
    offdiag = (cj >> Int32(3)) != S
    if !hasx && offdiag && (sh_id < Int32(27))
        return UInt32(0)
    end
    sh_id == Int32(27) && return imask
    sm = offdiag ? UInt32(0) : (UInt32(1) << (cj & Int32(7)))
    if hasx
        @inbounds xb = (xid[e] - Int32(1)) * Int32(8)
        wmask64 = (wj == Int32(0)) ? UInt64(0x0f0f0f0f0f0f0f0f) : UInt64(0xf0f0f0f0f0f0f0f0)
        has_ex = (lane < Int32(8)) ? ((@inbounds masks[xb + lane + Int32(1)] & wmask64) != UInt64(0)) : false
        sm |= vote_ballot_sync(0xffffffff, has_ex) & UInt32(0xff)
    end
    return imask & sm
end

# Coulomb-first lean slow-path evaluator (1-register Horner, supports all 7 `LJK` modes,
# exclusions, `DISP`, `VDWMOD ∈ {0,1,2}`, `SAME_RC`, and `E_SC` scalar energy).
@inline function _f32_eval_slow(r2::Float32, rinv::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                ii::Int32, ti_off::Int32, tyj::Int32,
                                c6_u::Float32, c12_u::Float32, lj_u::NTuple{4,Float32},
                                a6j::Float32, a12j::Float32, hsj::Float32, e4j::Float32,
                                mix4e::Float32, mixf2::Float32, mixsh::Float32,
                                lrc2u::Float32, irc6::Float32,
                                sljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                coul::CP, disp::DPL, ljsw::LJSW,
                                vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vd::Val{DISP},
                                vsh::Val{SHIFT}, vsljp2::Val{SLJP2}, vpc::Val{PREFOLD_C},
                                vp6::Val{PREFOLD_LJ6}, vp12::Val{PREFOLD_LJ12},
                                vsame::Val{SAME_RC},
                                vesc::Val{E_SC}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,DISP,SHIFT,SLJP2,PREFOLD_C,PREFOLD_LJ6,PREFOLD_LJ12,SAME_RC,E_SC}
    pos = r2 > 0.0f0
    ir2 = rinv * rinv
    f = 0.0f0
    en = 0.0f0
    inr_c = COUL ? (r2 < coul.rc2) : false
    inr_c_pos = pos & inr_c
    x_c = 0.0f0
    if COUL
        x_c = muladd(r2, coul.sx, -1.0f0)
        pf = poly_eval(coul, coul.pf, x_c, Val(false))
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                    ifelse(inr_c_pos, r3 - pf, 0.0f0))
        cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
        f = cq * fx
        if E_SC
            pe = poly_eval(coul, coul.pe, x_c, Val(false))
            ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                        ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
            en = cq * ex
        end
    end
    if LJK != LJ_NONE
        if (LJK == LJ_MIXED) || ((ti_off >= Int32(0)) & (tyj != Int32(0)))
            exl = LJEXCL & excluded
            if DISP
                @inbounds begin
                    if LJK == LJ_UNIFORM
                        c6 = lj_u[1]; c12 = c12_u; lrc2 = lj_u[3]; esh = lj_u[4]; c6m = lj_u[1]
                    elseif LJK == LJ_TABLE_SHARED
                        idx = ti_off + tyj
                        if SLJP2
                            c6, c12 = _read_sljp2(sljp2, idx); lrc2 = lrc2u; esh = 0.0f0
                        else
                            c6, c12, lrc2, esh = sljp4[idx]
                        end
                        c6m = ss6[ii] * ss6t[tyj]
                    elseif LJK == LJ_TABLE_GLOBAL
                        c6, c12, lrc2, esh = ljp[ti_off + tyj]
                        c6m = ss6[ii] * a6j
                    elseif LJK == LJ_LB_SHARED
                        hsi, e4i = _read_sljp2(sli, ii)
                        if e4i != 0.0f0
                            sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = (e4i * e4j) * s6v; c12 = c6 * s6v
                            c6m = ss6[ii] * a6j; lrc2 = lrc2u
                            esh = E_SC ? (c12 * irc6 * irc6) : 0.0f0
                        else
                            c6 = 0.0f0; c12 = 0.0f0; c6m = 0.0f0; lrc2 = lrc2u; esh = 0.0f0
                        end
                    else
                        a6i, a12i = sab[ii]
                        c6 = a6i * a6j; c12 = a12i * a12j
                        c6m = c6; lrc2 = lrc2u
                        esh = E_SC ? (c12 * irc6 * irc6) : 0.0f0
                    end
                end
                inr6 = (SAME_RC && COUL) ? inr_c : (r2 < disp.rc2)
                inr6_pos = pos & inr6
                use = pos & ((SAME_RC && COUL) ? inr_c : (r2 < lrc2)) & !exl
                if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                    ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                    x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -1.0f0)
                    pf6 = poly_eval(disp, disp.pf, x6, Val(false))
                    f12 = PREFOLD_LJ12 ? (c12 * ir6 * ir8) : (12.0f0 * c12 * ir6 * ir8)
                    f += ifelse(use, f12, 0.0f0)
                    f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                                ifelse(inr6_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                    if E_SC
                        pe6 = poly_eval(disp, disp.pe, x6, Val(false))
                        en += ifelse(use, c12 * ir6 * ir6 - esh, 0.0f0)
                        en += ifelse(exl, ifelse(inr6, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                                     ifelse(inr6_pos, -c6m * (ir6 - pe6), 0.0f0))
                    end
                    if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM && (use & inr6_pos)
                        dc6 = c6 - c6m
                        if abs(dc6) > 5.0f-7 * c6m
                            t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                            t2 = t * t; om = 1.0f0 - t
                            sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                            dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                            f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                            E_SC && (en += sw * (-dc6 * ir6))
                        end
                    end
                end
            elseif !exl && pos
                if !(SAME_RC && COUL) || inr_c
                    @inbounds begin
                        if LJK == LJ_UNIFORM
                            c6 = c6_u; c12 = c12_u; lrc2 = lj_u[3]; esh = lj_u[4]
                        elseif LJK == LJ_TABLE_SHARED
                            idx = ti_off + tyj
                            if SLJP2
                                c6, c12 = _read_sljp2(sljp2, idx); lrc2 = lrc2u; esh = 0.0f0
                            else
                                c6, c12, lrc2, esh = sljp4[idx]
                            end
                        elseif LJK == LJ_TABLE_GLOBAL
                            c6, c12, lrc2, esh = ljp[ti_off + tyj]
                        elseif LJK == LJ_LB_SHARED
                            hsi, e4i = _read_sljp2(sli, ii)
                            if e4i != 0.0f0
                                sij = hsi + hsj; s2 = sij * sij; s6v = s2 * s2 * s2
                                c6 = (e4i * e4j) * s6v; c12 = c6 * s6v; lrc2 = lrc2u
                                esh = E_SC ? (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0) : 0.0f0
                            else
                                c6 = 0.0f0; c12 = 0.0f0; lrc2 = 0.0f0; esh = 0.0f0
                            end
                        elseif LJK == LJ_SEPARABLE
                            a6i, a12i = sab[ii]
                            c6 = a6i * a6j; c12 = a12i * a12j; lrc2 = lrc2u
                            esh = E_SC ? (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0) : 0.0f0
                        else
                            sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                            c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh
                        end
                    end
                    if (SAME_RC && COUL) || (r2 < lrc2)
                        SWM = _lj_switch_mode(ljsw)
                        if SWM == 0
                            ir6 = ir2 * ir2 * ir2
                            f = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                                muladd(muladd(c12, ir6, -c6), ir6 * ir2, f) :
                                muladd(muladd(12.0f0 * c12, ir6, -6.0f0 * c6), ir6 * ir2, f)
                            E_SC && (en += muladd(c12, ir6, -c6) * ir6 - esh)
                        else
                            flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2, esh,
                                                           vlj, vc, disp, Val(false), c6, ljsw,
                                                           vp6, vp12, vsame, vesc)
                            f += flj
                            E_SC && (en += elj)
                        end
                    end
                end
            end
        end
    end
    return f, en
end

# Compact force-only Float32 polynomial descriptors for `_cluster_pair_kernel_f32shift_fast!`
# (`EM === :none`). Drops unused `pe`/`eshift` parameters (44–68 B kernel param savings) with
# zero allocation and zero dynamic dispatch, while keeping exact centered `x = muladd(r2, sx, -1.0f0)`
# conditioning (`rel_err ~ 1e-7`, 100% unit-invariant across nm/Å/SI/reduced units).
struct _FastCoul{NF,MONO}
    C::Float32
    rc2::Float32
    sx::Float32
    has_mesh::Bool
    pf::NTuple{NF,Float32}
end

struct _FastDisp{NF,MONO}
    rc2::Float32
    sx::Float32
    rsw::Float32
    inv_dw::Float32
    active::Bool
    pf::NTuple{NF,Float32}
end

@inline _fast_coul_arg(coul::CoulombPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO} =
    _FastCoul{NF,MONO}(coul.C, coul.rc2, coul.sx, coul.has_mesh, coul.pf)
@inline _fast_coul_arg(coul) = coul

@inline _fast_disp_arg(disp::DispersionPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO} =
    _FastDisp{NF,MONO}(disp.rc2, disp.sx, disp.rsw, disp.inv_dw, disp.active, disp.pf)
@inline _fast_disp_arg(disp) = disp

@inline _f32_eval_poly(::Val{true}, pf::NTuple, x::Float32, ::Val{true}) = horner_evenodd(pf, x)
@inline _f32_eval_poly(::Val{true}, pf::NTuple, x::Float32, ::Val{false}) = horner(pf, x)
@inline _f32_eval_poly(::Val{false}, pf::NTuple, x::Float32, ::Val{F}) where {F} = ES.clenshaw(pf, x)
@inline _f32_eval_coul_x(coul::_FastCoul{NF,MONO}, x::Float32, vf::Val{F}) where {NF,MONO,F} = _f32_eval_poly(Val(MONO), coul.pf, x, vf)
@inline _f32_eval_coul_x(coul::CoulombPolynomial{Float32}, x::Float32, vf::Val{F}) where {F} = poly_eval(coul, coul.pf, x, vf)
@inline _f32_eval_disp_x(disp::_FastDisp{NF,MONO}, x::Float32, vf::Val{F}) where {NF,MONO,F} = _f32_eval_poly(Val(MONO), disp.pf, x, vf)
@inline _f32_eval_disp_x(disp::DispersionPolynomial{Float32}, x::Float32, vf::Val{F}) where {F} = poly_eval(disp, disp.pf, x, vf)

# Lean fast-path pair evaluators for dedicated 23-arg production force kernel
# (`EM === :none`, `VT=false`, `COUL=true`, `SAME_RC=true`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}`).
@inline function _f32_eval_fast_coul(r2::Float32, qi::Float32, qj::Float32, coul::CP,
                                     veo::Val{USE_EO}) where {CP,USE_EO}
    rinv = _rsqrt_ftz(r2)
    ir2 = rinv * rinv
    x_c = muladd(r2, coul.sx, -1.0f0)
    pf = _f32_eval_coul_x(coul, x_c, veo)
    f = (qi * qj) * muladd(rinv, ir2, -pf)
    return f, rinv, ir2, x_c
end

@inline function _f32_eval_fast_lj(r2::Float32, rinv::Float32, ir2::Float32, x_c::Float32,
                                   ti_off::Int32, tyj::Int32, s6i::Float32,
                                   c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                   sljp2, ss6t, disp::DPL,
                                   ::Val{LJK}, ::Val{DISP}, veo::Val{USE_EO}) where {DPL,LJK,DISP,USE_EO}
    ir6 = ir2 * ir2 * ir2
    if LJK == LJ_UNIFORM
        if DISP
            ir8 = ir6 * ir2
            pf6 = _f32_eval_disp_x(disp, x_c, veo)
            return muladd(c12_u * ir6, ir8, -c6m_u * muladd(6.0f0, ir8, -pf6))
        else
            return muladd(c12_u, ir6, -c6_u) * (ir6 * ir2)
        end
    else
        c6, c12 = _read_sljp2(sljp2, ti_off + tyj)
        if DISP
            c6m = s6i * (@inbounds ss6t[tyj])
            ir8 = ir6 * ir2
            pf6 = _f32_eval_disp_x(disp, x_c, veo)
            flj = muladd(c12 * ir6, ir8, -c6m * muladd(6.0f0, ir8, -pf6))
            dc6 = c6 - c6m
            if abs(dc6) > 5.0f-7 * c6m
                t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                t2 = t * t; om = 1.0f0 - t
                sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                flj += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
            end
            return flj
        else
            return muladd(c12, ir6, -c6) * (ir6 * ir2)
        end
    end
end

@inline function _f32_eval_fast_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                     ti_off::Int32, tyj::Int32, s6i::Float32,
                                     c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                     sljp2, ss6t, coul::CP, disp::DPL,
                                     ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}) where {CP,DPL,LJK,LJEXCL,DISP}
    pos = r2 > 0.0f0
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = rinv * rinv
    inr_c = r2 < coul.rc2
    inr_c_pos = pos & inr_c
    x_c = muladd(r2, coul.sx, -1.0f0)
    pf = _f32_eval_coul_x(coul, x_c, Val(false))
    r3 = rinv * ir2
    fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                ifelse(inr_c_pos, r3 - pf, 0.0f0))
    f = (qi * qj) * fx
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12 = c12_u; c6m = c6m_u
            else
                c6, c12 = _read_sljp2(sljp2, ti_off + tyj)
                c6m = s6i * (@inbounds ss6t[tyj])
            end
            use = inr_c_pos & !exl
            if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = _f32_eval_disp_x(disp, x_c, Val(false))
                f += ifelse(use, c12 * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr_c, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(inr_c_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                if LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                        t2 = t * t; om = 1.0f0 - t
                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                    end
                end
            end
        elseif !exl && inr_c_pos
            if LJK == LJ_UNIFORM
                c6 = c6_u; c12 = c12_u
            else
                c6, c12 = _read_sljp2(sljp2, ti_off + tyj)
            end
            ir6 = ir2 * ir2 * ir2
            f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
        end
    end
    return f
end
