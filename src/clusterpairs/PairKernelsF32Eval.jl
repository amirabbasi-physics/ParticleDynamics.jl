# =========================
#   F32-Shift Direct-Space Inline Pair Evaluators
# =========================
# Shared inline evaluators for `_cluster_pair_kernel_f32shift_v3!` and
# `_cluster_pair_kernel_f32shift_fast!`: exact per-tile `slow_mask` classifier,
# compact polynomial & uniform-r² piecewise cubic descriptors (`_FastCoul`, `_FastCoulTab`,
# `_FastDisp`, `_FastDispTab`), general slow-path evaluator (`_f32_eval_slow`), and lean
# fast-path evaluators (`_f32_eval_fast_coul`, `_f32_eval_fast_lj`,
# `_f32_eval_fast_excl_inrc`, `_f32_eval_fast_slow`).

@inline _read_sljp2(sljp2::CuDeviceVector{NTuple{2,Float32},CUDA.AS.Global}, idx::Int32) = _ldg_v2f32(sljp2, idx)
@inline _read_sljp2(sljp2::CuDeviceVector{UInt64,CUDA.AS.Shared}, idx::Int32) = _lds_v2f32(sljp2, idx)
@inline _read_sljp2(sljp2::AbstractVector{NTuple{2,Float32}}, idx::Int32) = @inbounds sljp2[idx]
@inline function _read_sljp2(tup::NTuple{4,NTuple{2,Float32}}, idx::Int32)
    p1 = ifelse(idx == Int32(2), tup[2], tup[1])
    p2 = ifelse(idx == Int32(4), tup[4], tup[3])
    return ifelse(idx > Int32(2), p2, p1)
end
@inline function _read_sljp2(tup::NTuple{16,NTuple{2,Float32}}, idx::Int32)
    Base.Cartesian.@nif 16 k -> (idx == Int32(k)) k -> tup[k]
end

# Compact force-only Float32 polynomial and uniform-r² piecewise cubic descriptors.
# `_FastCoul`/`_FastDisp` keep exact centered `x = muladd(r2, sx, -1.0f0)` conditioning for
# `deg <= 5`; `_FastCoulTab`/`_FastDispTab` evaluate 16/32/64-bin cubics via 3 FMAs + 1 `LDG.128`.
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
    rsw2::Float32
    inv_dw::Float32
    active::Bool
    pf::NTuple{NF,Float32}
end

struct _FastCoulTab{A<:AbstractVector{NTuple{4,Float32}},B<:AbstractVector{Float32}}
    C::Float32
    rc2::Float32
    eshift::Float32
    has_mesh::Bool
    nbins::Int32
    inv_h::Float32
    half_h::Float32
    tab::A
    e0::B
end

struct _FastDispTab{A<:AbstractVector{NTuple{4,Float32}},B<:AbstractVector{Float32}}
    rc2::Float32
    rsw::Float32
    rsw2::Float32
    inv_dw::Float32
    active::Bool
    nbins::Int32
    inv_h::Float32
    half_h::Float32
    tab::A
    e0::B
end

# Direct-`r²` monomial descriptors (`_FastCoulR2`, `_FastDispR2`, `_fast_coul_r2_arg`, `_fast_disp_r2_arg`)
# are defined in `PairTableNonUniform.jl`.

_PTAdapt.adapt_structure(to, c::_FastCoulTab) =
    _FastCoulTab(c.C, c.rc2, c.eshift, c.has_mesh, c.nbins, c.inv_h, c.half_h,
                 _PTAdapt.adapt(to, c.tab), _PTAdapt.adapt(to, c.e0))
_PTAdapt.adapt_structure(to, d::_FastDispTab) =
    _FastDispTab(d.rc2, d.rsw, d.rsw2, d.inv_dw, d.active, d.nbins, d.inv_h, d.half_h,
                 _PTAdapt.adapt(to, d.tab), _PTAdapt.adapt(to, d.e0))

@inline _fast_coul_arg(coul::CoulombPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO} =
    _FastCoul{NF,MONO}(coul.C, coul.rc2, coul.sx, coul.has_mesh, coul.pf)
@inline _fast_coul_arg(coul) = coul
@inline _fast_coul_arg(coul, ::Nothing) = _fast_coul_arg(coul)
@inline _fast_coul_arg(coul::CoulombPolynomial{Float32}, t::PiecewiseCubicTableF32) =
    _FastCoulTab(coul.C, coul.rc2, coul.eshift, coul.has_mesh, t.nbins, t.inv_h, t.half_h, t.tab, t.e0)

@inline _fast_disp_arg(disp::DispersionPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO} =
    _FastDisp{NF,MONO}(disp.rc2, disp.sx, disp.rsw, disp.rsw * disp.rsw, disp.inv_dw, disp.active, disp.pf)
@inline _fast_disp_arg(disp) = disp
@inline _fast_disp_arg(disp, ::Nothing) = _fast_disp_arg(disp)
@inline _fast_disp_arg(disp::DispersionPolynomial{Float32}, t::PiecewiseCubicTableF32) =
    _FastDispTab(disp.rc2, disp.rsw, disp.rsw * disp.rsw, disp.inv_dw, disp.active, t.nbins, t.inv_h, t.half_h, t.tab, t.e0)

# Launch-time descriptor selectors: keep 0-LDG `r²` monomials for short fits (`NF <= 9`,
# matching `eng.coul` to `< 2.5e-7`), and wire `PiecewiseCubicTableF32` (with SMEM staging
# on `LJ_UNIFORM` `<= 32` bins) for high-degree Coulomb (`NF >= 10` or Clenshaw) and all
# active dispersion splits (3 FMAs + 1 `LDS.128`/`LDG.128`).
@inline function _select_f32_coul(coul::CoulombPolynomial{Float32,NE,NF,MONO}, tab, ::Bool,
                                  force_only::Bool) where {NE,NF,MONO}
    if tab !== nothing && (NF >= 10 || !MONO)
        return _fast_coul_arg(coul, tab)
    end
    return force_only ? _fast_coul_r2_arg(coul) : coul
end
@inline _select_f32_coul(coul, ::Any, ::Bool, force_only::Bool) = force_only ? _fast_coul_r2_arg(coul) : coul
@inline function _select_f32_coul(coul, tab, has_disp::Bool, force_only::Bool,
                                  sq::Union{Nothing,_FastCoulSqCubic})
    (force_only && sq !== nothing) && return sq
    return _select_f32_coul(coul, tab, has_disp, force_only)
end

@inline function _select_f32_disp(disp::DispersionPolynomial{Float32}, tab, force_only::Bool)
    disp.active || return disp
    tab !== nothing && return _fast_disp_arg(disp, tab)
    return force_only ? _fast_disp_r2_arg(disp) : disp
end
@inline _select_f32_disp(disp, ::Any, force_only::Bool) = force_only ? _fast_disp_r2_arg(disp) : disp

@inline _f32_disp_has_rsw2(::Union{_FastDisp,_FastDispTab,_FastDispR2}) = true
@inline _f32_disp_has_rsw2(::Any) = false
@inline _f32_disp_rsw2(d::Union{_FastDisp,_FastDispTab,_FastDispR2}) = d.rsw2
@inline _f32_disp_rsw2(::Any) = 0.0f0

@inline _f32_eval_coul_pe(coul::_FastCoulTab, r2::Float32, ::Float32) =
    _eval_cubic_tab_e(coul.tab, coul.e0, coul.nbins, coul.inv_h, coul.half_h, r2)
@inline _f32_eval_coul_pe(coul::CoulombPolynomial{Float32}, ::Float32, x::Float32) =
    poly_eval(coul, coul.pe, x, Val(false))
@inline _f32_eval_coul_fe(coul::_FastCoulTab, r2::Float32, ::Float32, ::Val{F}) where {F} =
    _eval_cubic_tab_fe(coul.tab, coul.e0, coul.nbins, coul.inv_h, coul.half_h, r2)
@inline _f32_eval_coul_fe(coul::CoulombPolynomial{Float32}, ::Float32, x::Float32, vf::Val{F}) where {F} =
    poly_eval(coul, coul.pf, x, vf), poly_eval(coul, coul.pe, x, Val(false))

@inline _f32_eval_disp_pe(disp::_FastDispTab, r2::Float32, ::Float32) =
    _eval_cubic_tab_e(disp.tab, disp.e0, disp.nbins, disp.inv_h, disp.half_h, r2)
@inline _f32_eval_disp_pe(disp::DispersionPolynomial{Float32}, ::Float32, x::Float32) =
    poly_eval(disp, disp.pe, x, Val(false))
@inline _f32_eval_disp_fe(disp::_FastDispTab, r2::Float32, ::Float32, ::Val{F}) where {F} =
    _eval_cubic_tab_fe(disp.tab, disp.e0, disp.nbins, disp.inv_h, disp.half_h, r2)
@inline _f32_eval_disp_fe(disp::DispersionPolynomial{Float32}, ::Float32, x::Float32, vf::Val{F}) where {F} =
    poly_eval(disp, disp.pf, x, vf), poly_eval(disp, disp.pe, x, Val(false))
@inline _f32_coul_use_eo(::_FastCoulTab) = false
@inline _f32_coul_use_eo(::_FastCoulR2{NF}) where {NF} = NF >= 8
@inline _f32_coul_use_eo(::_FastCoul{NF,MONO}) where {NF,MONO} = MONO && (NF >= 8)
@inline _f32_coul_use_eo(::CoulombPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO} = MONO && (NF >= 8)
@inline _f32_coul_use_eo(::Any) = false

@inline _has_coul_x(::_FastCoulTab) = false
@inline _has_coul_x(::_FastCoulR2) = false
@inline _has_coul_x(::_FastCoulSqCubic) = false
@inline _has_coul_x(::Any) = true
@inline _has_disp_x(::_FastDispTab) = false
@inline _has_disp_x(::_FastDispR2) = false
@inline _has_disp_x(::Any) = true
@inline _f32_coul_x(::_FastCoulTab, ::Float32) = 0.0f0
@inline _f32_coul_x(::_FastCoulR2, ::Float32) = 0.0f0
@inline _f32_coul_x(::_FastCoulSqCubic, ::Float32) = 0.0f0
@inline _f32_coul_x(coul::_FastCoul, r2::Float32) = muladd(r2, coul.sx, -1.0f0)
@inline _f32_coul_x(coul::CoulombPolynomial{Float32}, r2::Float32) = muladd(r2, coul.sx, -1.0f0)

@inline _f32_eval_poly(::Val{true}, pf::NTuple, x::Float32, ::Val{true}) = horner_evenodd(pf, x)
@inline _f32_eval_poly(::Val{true}, pf::NTuple, x::Float32, ::Val{false}) = horner(pf, x)
@inline _f32_eval_poly(::Val{false}, pf::NTuple, x::Float32, ::Val{F}) where {F} = ES.clenshaw(pf, x)

@inline _f32_eval_coul_x(coul::_FastCoul{NF,MONO}, x::Float32, vf::Val{F}) where {NF,MONO,F} =
    _f32_eval_poly(Val(MONO), coul.pf, x, vf)
@inline _f32_eval_coul_x(coul::CoulombPolynomial{Float32}, x::Float32, vf::Val{F}) where {F} =
    poly_eval(coul, coul.pf, x, vf)
@inline _f32_eval_disp_x(disp::_FastDisp{NF,MONO}, x::Float32, vf::Val{F}) where {NF,MONO,F} =
    _f32_eval_poly(Val(MONO), disp.pf, x, vf)
@inline _f32_eval_disp_x(disp::DispersionPolynomial{Float32}, x::Float32, vf::Val{F}) where {F} =
    poly_eval(disp, disp.pf, x, vf)

@inline function _f32_eval_coul_sq_fx(coul::_FastCoulSqCubic, r2::Float32, rinv::Float32, ir2::Float32)
    v = muladd(r2, muladd(r2, muladd(r2, coul.p3, coul.p2), coul.p1), coul.p0)
    return muladd(-v, v, muladd(rinv, ir2, coul.c0))
end

@inline function _f32_eval_coul_pf(coul::_FastCoulSqCubic, r2::Float32, ::Float32, ::Val{F}) where {F}
    v = muladd(r2, muladd(r2, muladd(r2, coul.p3, coul.p2), coul.p1), coul.p0)
    return muladd(v, v, -coul.c0)
end
@inline _f32_eval_coul_pf(coul::_FastCoulTab, r2::Float32, ::Float32, ::Val{F}) where {F} =
    _eval_cubic_tab(coul.tab, coul.nbins, coul.inv_h, r2)
@inline _f32_eval_coul_pf(coul::_FastCoulR2, r2::Float32, ::Float32, vf::Val{F}) where {F} =
    _f32_eval_poly(Val(true), coul.pf, r2, vf)
@inline _f32_eval_coul_pf(coul::_FastCoul{NF,MONO}, ::Float32, x::Float32, vf::Val{F}) where {NF,MONO,F} =
    _f32_eval_poly(Val(MONO), coul.pf, x, vf)
@inline _f32_eval_coul_pf(coul::CoulombPolynomial{Float32}, ::Float32, x::Float32, vf::Val{F}) where {F} =
    poly_eval(coul, coul.pf, x, vf)

@inline _f32_eval_disp_pf(disp::_FastDispTab, r2::Float32, ::Float32, ::Val{SHARE_X}, ::Val{F}) where {SHARE_X,F} =
    _eval_cubic_tab(disp.tab, disp.nbins, disp.inv_h, r2)
@inline _f32_eval_disp_pf(disp::_FastDispR2, r2::Float32, ::Float32, ::Val{SHARE_X}, vf::Val{F}) where {SHARE_X,F} =
    _f32_eval_poly(Val(true), disp.pf, r2, vf)
@inline _f32_eval_disp_pf(disp::_FastDisp{NF,MONO}, r2::Float32, x_c::Float32, ::Val{SHARE_X}, vf::Val{F}) where {NF,MONO,SHARE_X,F} =
    _f32_eval_poly(Val(MONO), disp.pf, SHARE_X ? x_c : muladd(r2, disp.sx, -1.0f0), vf)
@inline _f32_eval_disp_pf(disp::DispersionPolynomial{Float32}, r2::Float32, x_c::Float32, ::Val{SHARE_X}, vf::Val{F}) where {SHARE_X,F} =
    poly_eval(disp, disp.pf, SHARE_X ? x_c : muladd(r2, disp.sx, -1.0f0), vf)

@inline _disp_x6(::_FastDispTab, ::Float32, ::Float32, ::Val{SHARE_X}) where {SHARE_X} = 0.0f0
@inline _disp_x6(::_FastDispR2, ::Float32, ::Float32, ::Val{SHARE_X}) where {SHARE_X} = 0.0f0
@inline _disp_x6(disp::_FastDisp, r2::Float32, x_c::Float32, ::Val{SHARE_X}) where {SHARE_X} =
    SHARE_X ? x_c : muladd(r2, disp.sx, -1.0f0)
@inline _disp_pf_eval(disp::_FastDispTab, r2::Float32, ::Float32, ::Val{F}) where {F} =
    _eval_cubic_tab(disp.tab, disp.nbins, disp.inv_h, r2)
@inline _disp_pe_eval(disp::_FastDispTab, r2::Float32, ::Float32) =
    _eval_cubic_tab_e(disp.tab, disp.e0, disp.nbins, disp.inv_h, disp.half_h, r2)
@inline _disp_pf_eval(disp::_FastDispR2, r2::Float32, ::Float32, vf::Val{F}) where {F} =
    _f32_eval_poly(Val(true), disp.pf, r2, vf)
@inline _disp_pf_eval(disp::_FastDisp{NF,MONO}, ::Float32, x6::Float32, vf::Val{F}) where {NF,MONO,F} =
    _f32_eval_poly(Val(MONO), disp.pf, x6, vf)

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

# Coulomb-first lean slow-path evaluator (1-register Horner or piecewise cubic, supports all
# 7 `LJK` modes, exclusions, `DISP`, `VDWMOD ∈ {0,1,2}`, `SAME_RC`, `SLJP2` with `E_SC`, and `E_SC`).
@inline function _dc6_switch_outer_f(dc6::Float32, r2::Float32, rinv::Float32, ir6::Float32, ir8::Float32, disp)
    t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
    t2 = t * t; om = 1.0f0 - t
    sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
    dsw = -30.0f0 * t2 * om * om * disp.inv_dw
    return sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
end

@inline function _dc6_switch_f(dc6::Float32, r2::Float32, rinv::Float32, ir6::Float32, ir8::Float32, disp)
    _f32_disp_has_rsw2(disp) && (r2 <= _f32_disp_rsw2(disp)) && return -6.0f0 * dc6 * ir8
    return _dc6_switch_outer_f(dc6, r2, rinv, ir6, ir8, disp)
end

@inline function _dc6_switch_fe(dc6::Float32, r2::Float32, rinv::Float32, ir6::Float32, ir8::Float32, disp)
    _f32_disp_has_rsw2(disp) && (r2 <= _f32_disp_rsw2(disp)) && return -6.0f0 * dc6 * ir8, -dc6 * ir6
    t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
    t2 = t * t; om = 1.0f0 - t
    sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
    dsw = -30.0f0 * t2 * om * om * disp.inv_dw
    return sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6), sw * (-dc6 * ir6)
end

@inline function _dc6_switch_e(dc6::Float32, r2::Float32, rinv::Float32, ir6::Float32, disp)
    _f32_disp_has_rsw2(disp) && (r2 <= _f32_disp_rsw2(disp)) && return -dc6 * ir6
    t = clamp(muladd(r2, rinv, -disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
    t2 = t * t
    sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
    return sw * (-dc6 * ir6)
end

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
        if _has_coul_x(coul) || inr_c
            x_c = _f32_coul_x(coul, r2)
            if E_SC
                pf, pe = _f32_eval_coul_fe(coul, r2, x_c, Val(false))
            else
                pf = _f32_eval_coul_pf(coul, r2, x_c, Val(false))
                pe = 0.0f0
            end
        else
            pf = 0.0f0; pe = 0.0f0
        end
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                    ifelse(inr_c_pos, r3 - pf, 0.0f0))
        cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
        f = cq * fx
        if E_SC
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
                            p6, p12 = _read_sljp2(sljp2, idx)
                            c6 = p6
                            c12 = E_SC ? (p12 * (1.0f0 / 12.0f0)) : p12
                            lrc2 = lrc2u
                            esh = E_SC ? (c12 * irc6 * irc6) : 0.0f0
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
                    if E_SC
                        x6 = (_has_disp_x(disp) && SAME_RC && COUL && _has_coul_x(coul)) ? x_c :
                             (_has_disp_x(disp) ? muladd(r2, disp.sx, -1.0f0) : 0.0f0)
                        pf6, pe6 = (_has_disp_x(disp) || inr6) ? _f32_eval_disp_fe(disp, r2, x6, Val(false)) : (0.0f0, 0.0f0)
                    else
                        pf6 = (_has_disp_x(disp) || inr6) ? _f32_eval_disp_pf(disp, r2, x_c, Val(SAME_RC && COUL && _has_coul_x(coul)), Val(false)) : 0.0f0
                        pe6 = 0.0f0
                    end
                    f12 = PREFOLD_LJ12 ? (c12 * ir6 * ir8) : (12.0f0 * c12 * ir6 * ir8)
                    f += ifelse(use, f12, 0.0f0)
                    f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                                ifelse(inr6_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                    if E_SC
                        en += ifelse(use, c12 * ir6 * ir6 - esh, 0.0f0)
                        en += ifelse(exl, ifelse(inr6, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                                     ifelse(inr6_pos, -c6m * (ir6 - pe6), 0.0f0))
                    end
                    if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM && (use & inr6_pos)
                        dc6 = c6 - c6m
                        if abs(dc6) > 5.0f-7 * c6m
                            if E_SC
                                df_dc, de_dc = _dc6_switch_fe(dc6, r2, rinv, ir6, ir8, disp)
                                f += df_dc; en += de_dc
                            else
                                f += _dc6_switch_f(dc6, r2, rinv, ir6, ir8, disp)
                            end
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
                                p6, p12 = _read_sljp2(sljp2, idx)
                                c6 = E_SC ? (p6 * (1.0f0 / 6.0f0)) : p6
                                c12 = E_SC ? (p12 * (1.0f0 / 12.0f0)) : p12
                                lrc2 = lrc2u
                                esh = (E_SC && SHIFT) ? muladd(c12, irc6, -c6) * irc6 : 0.0f0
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

# Lean fast-path pair evaluators (supports SMEM-staged cubic tables, shared LJPME `(k, u)`,
# general non-geometric inner-sphere `dc6` algebraic fold, and loop-hoisted `ljsw_rsw2`).
@inline function _f32_eval_coul_fx(coul::CP, r2::Float32, rinv::Float32, ir2::Float32,
                                   veo::Val{USE_EO}) where {CP,USE_EO}
    if coul isa _FastCoulSqCubic
        return _f32_eval_coul_sq_fx(coul, r2, rinv, ir2), 0.0f0
    end
    x_c = _f32_coul_x(coul, r2)
    pf = _f32_eval_coul_pf(coul, r2, x_c, veo)
    return muladd(rinv, ir2, -pf), x_c
end

@inline function _f32_eval_fast_coul(r2::Float32, qi::Float32, qj::Float32, coul::CP,
                                     veo::Val{USE_EO}) where {CP,USE_EO}
    rinv = _rsqrt_ftz(r2)
    ir2 = rinv * rinv
    fx, x_c = _f32_eval_coul_fx(coul, r2, rinv, ir2, veo)
    return (qi * qj) * fx, rinv, ir2, x_c
end

@inline function _f32_eval_fast_coul_smem(r2::Float32, qi::Float32, qj::Float32, coul::CP, ctab_s,
                                          veo::Val{USE_EO}, ::Val{SMEM_C}, ::Val{SHARE_KU}) where {CP,USE_EO,SMEM_C,SHARE_KU}
    rinv = _rsqrt_ftz(r2)
    ir2 = rinv * rinv
    if coul isa _FastCoulSqCubic
        return (qi * qj) * _f32_eval_coul_sq_fx(coul, r2, rinv, ir2), rinv, ir2, 0.0f0, Int32(0), 0.0f0
    elseif coul isa _FastCoulTab
        k, u = _cubic_bin_ku(coul.nbins, coul.inv_h, r2)
        pf = SMEM_C ? _eval_cubic_tab_ku(ctab_s, k, u) : _eval_cubic_tab_ku(coul.tab, k, u)
        return (qi * qj) * muladd(rinv, ir2, -pf), rinv, ir2, 0.0f0, k, u
    end
    x_c = _f32_coul_x(coul, r2)
    pf = _f32_eval_coul_pf(coul, r2, x_c, veo)
    return (qi * qj) * muladd(rinv, ir2, -pf), rinv, ir2, x_c, Int32(0), 0.0f0
end

@inline function _f32_apply_ljsw(flj::Float32, r2::Float32, rinv::Float32, ir6::Float32,
                                 c6::Float32, c12::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                 ::Float32=0.0f0) where {VDWMOD}
    if VDWMOD == 1
        # Branchless GROMACS C² force switch on prefolded (6*c6, 12*c12):
        # for r <= rsw, xs == 0 => df == 0 => returns `flj` bit-exact with zero warp divergence.
        xs = _fmax(muladd(r2, rinv, -ljsw.rsw), 0.0f0)
        xs2 = xs * xs
        df = muladd(c12, muladd(ljsw.B12, xs, ljsw.A12), -c6 * muladd(ljsw.B6, xs, ljsw.A6)) * xs2
        return muladd(-df, rinv, flj)
    elseif VDWMOD == 2
        # Branchless OpenMM quintic potential switch S(x) on prefolded (6*c6, 12*c12) from `sljp2`:
        # u12 = 12*u0 = (12*c12*ir6 - 2*(6*c6))*ir6; -S'(x)/12 = x²*(2.5x² - 5x + 2.5) (exact binary constants).
        # For r <= rsw, x == 0 => sw == 1, neg_dsw12 == 0 => returns `flj` bit-exact with zero warp divergence.
        x = _fmin(_fmax(muladd(r2, rinv, -ljsw.rsw) * ljsw.inv_d, 0.0f0), 1.0f0)
        x2 = x * x
        sw = muladd(x2 * x, muladd(x, muladd(-6.0f0, x, 15.0f0), -10.0f0), 1.0f0)
        neg_dsw12 = (x2 * muladd(x, muladd(2.5f0, x, -5.0f0), 2.5f0)) * ljsw.inv_d
        u12 = muladd(c12, ir6, -(c6 + c6)) * ir6
        return muladd(sw, flj, (neg_dsw12 * rinv) * u12)
    end
    return flj
end

@inline function _f32_eval_fast_lj_ex(r2::Float32, rinv::Float32, ir2::Float32, x_c::Float32,
                                      k_sh::Int32, u_sh::Float32,
                                      ti_off::Int32, tyj::Int32, s6i::Float32,
                                      c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                      sljp2, ss6t, disp::DPL, dtab_s, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                      ljsw_rsw2::Float32,
                                      ::Val{LJK}, ::Val{DISP}, veo::Val{USE_EO},
                                      vcx::Val{SHARE_X}, ::Val{HAS_DC6},
                                      ::Val{SMEM_D}, ::Val{SHARE_KU}) where {DPL,VDWMOD,LJK,DISP,USE_EO,SHARE_X,HAS_DC6,SMEM_D,SHARE_KU}
    ir6 = ir2 * ir2 * ir2
    if DISP
        ir8 = ir6 * ir2
        pf6 = if disp isa _FastDispTab
            if SHARE_KU
                SMEM_D ? _eval_cubic_tab_ku(dtab_s, k_sh, u_sh) : _eval_cubic_tab_ku(disp.tab, k_sh, u_sh)
            else
                SMEM_D ? _eval_cubic_tab(dtab_s, disp.nbins, disp.inv_h, r2) : _eval_cubic_tab(disp.tab, disp.nbins, disp.inv_h, r2)
            end
        else
            _f32_eval_disp_pf(disp, r2, x_c, vcx, veo)
        end
        if LJK == LJ_UNIFORM
            return muladd(c12_u * ir6, ir8, -c6m_u * muladd(6.0f0, ir8, -pf6))
        end
        c6, c12 = _read_sljp2(sljp2, ti_off + tyj)
        if HAS_DC6
            c6m = s6i * (@inbounds ss6t[tyj])
            if _f32_disp_has_rsw2(disp) && (r2 <= _f32_disp_rsw2(disp))
                return muladd(muladd(c12, ir6, -6.0f0 * c6), ir8, c6m * pf6)
            end
            flj = muladd(c12 * ir6, ir8, -c6m * muladd(6.0f0, ir8, -pf6))
            dc6 = c6 - c6m
            abs(dc6) > 5.0f-7 * c6m && (flj += _dc6_switch_outer_f(dc6, r2, rinv, ir6, ir8, disp))
            return flj
        end
        return muladd(c12 * ir6, ir8, -c6 * muladd(6.0f0, ir8, -pf6))
    else
        c6, c12 = (LJK == LJ_UNIFORM) ? (c6_u, c12_u) : _read_sljp2(sljp2, ti_off + tyj)
        flj = muladd(c12, ir6, -c6) * (ir6 * ir2)
        return VDWMOD == 0 ? flj : _f32_apply_ljsw(flj, r2, rinv, ir6, c6, c12, ljsw, ljsw_rsw2)
    end
end

@inline function _f32_eval_fast_lj(r2::Float32, rinv::Float32, ir2::Float32, x_c::Float32,
                                   ti_off::Int32, tyj::Int32, s6i::Float32,
                                   c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                   sljp2, ss6t, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                   vlj::Val{LJK}, vd::Val{DISP}, veo::Val{USE_EO},
                                   vcx::Val{SHARE_X}, vh::Val{HAS_DC6}=Val(true)) where {DPL,VDWMOD,LJK,DISP,USE_EO,SHARE_X,HAS_DC6}
    return _f32_eval_fast_lj_ex(r2, rinv, ir2, x_c, Int32(0), 0.0f0, ti_off, tyj, s6i,
                                c6_u, c12_u, c6m_u, sljp2, ss6t, disp, nothing, ljsw, ljsw.rsw * ljsw.rsw,
                                vlj, vd, veo, vcx, vh, Val(false), Val(false))
end

@inline function _f32_eval_fast_lj(r2::Float32, rinv::Float32, ir2::Float32, x_c::Float32,
                                   ti_off::Int32, tyj::Int32, s6i::Float32,
                                   c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                   sljp2, ss6t, disp::DPL,
                                   vlj::Val{LJK}, vd::Val{DISP}, veo::Val{USE_EO},
                                   vcx::Val{SHARE_X}, vh::Val{HAS_DC6}=Val(true)) where {DPL,LJK,DISP,USE_EO,SHARE_X,HAS_DC6}
    return _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                             c6_u, c12_u, c6m_u, sljp2, ss6t, disp, no_lj_switch(Float32),
                             vlj, vd, veo, vcx, vh)
end

# Inline fast-path pair evaluator for excluded / self-cluster tiles with `sh_id < 27` and
# `r2 < rc2`: masks Coulomb `1/r³` via `rinv_c = excluded ? 0.0f0 : rinv`, skips LJ when
# `LJEXCL && excluded` (cancelling dispersion mesh `+c6m * pf6` when `DISP`), and guards `r2 == 0`.
@inline function _f32_eval_fast_excl_inrc(r2::Float32, pos::Bool, qi::Float32, qj::Float32,
                                          excluded::Bool, lj_on::Bool,
                                          ti_off::Int32, tyj::Int32, s6i::Float32,
                                          c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                          sljp2, ss6t, coul::CP, disp::DPL,
                                          ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                          veo::Val{USE_EO}, vcx::Val{SHARE_X}) where {CP,DPL,LJK,LJEXCL,DISP,USE_EO,SHARE_X}
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    rinv_c = excluded ? 0.0f0 : rinv
    ir2 = rinv * rinv
    x_c = _f32_coul_x(coul, r2)
    pf = _f32_eval_coul_pf(coul, r2, x_c, veo)
    f = (qi * qj) * muladd(rinv_c, ir2, -pf)
    if lj_on
        exl = LJEXCL & excluded
        if DISP
            if exl
                c6m = (LJK == LJ_UNIFORM) ? c6m_u : (s6i * (@inbounds ss6t[tyj]))
                if c6m != 0.0f0
                    pf6 = _f32_eval_disp_pf(disp, r2, x_c, vcx, veo)
                    f = muladd(c6m, pf6, f)
                end
            elseif pos
                f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                       c6_u, c12_u, c6m_u, sljp2, ss6t, disp,
                                       Val(LJK), Val(true), veo, vcx)
            end
        elseif !exl && pos
            f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                   c6_u, c12_u, c6m_u, sljp2, ss6t, disp,
                                   Val(LJK), Val(false), veo, vcx)
        end
    end
    return f
end

@inline function _f32_eval_fast_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                     ti_off::Int32, tyj::Int32, s6i::Float32,
                                     c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                     sljp2, ss6t, coul::CP, disp::DPL,
                                     ljsw::LJClusterSwitch{Float32,VDWMOD}, rc2::Float32,
                                     ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                     ::Val{COUL}=Val(true), ::Val{HAS_DC6}=Val(true)) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,COUL,HAS_DC6}
    pos = r2 > 0.0f0
    need_rinv = COUL || VDWMOD != 0 || (DISP && HAS_DC6)
    rinv = (need_rinv && pos) ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = need_rinv ? (rinv * rinv) : (pos ? _rcp_ftz(r2) : 0.0f0)
    inr_c = r2 < rc2
    inr_c_pos = pos & inr_c
    x_c = 0.0f0
    f = 0.0f0
    if COUL
        x_c = (_has_coul_x(coul) || inr_c) ? _f32_coul_x(coul, r2) : 0.0f0
        pf = (_has_coul_x(coul) || inr_c) ? _f32_eval_coul_pf(coul, r2, x_c, Val(false)) : 0.0f0
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                    ifelse(inr_c_pos, r3 - pf, 0.0f0))
        f = (qi * qj) * fx
    end
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12 = c12_u; c6m = c6m_u
            else
                c6, c12 = _read_sljp2(sljp2, ti_off + tyj)
                c6m = HAS_DC6 ? (s6i * (@inbounds ss6t[tyj])) : c6
            end
            use = inr_c_pos & !exl
            if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = (_has_disp_x(disp) || inr_c) ? _f32_eval_disp_pf(disp, r2, x_c, Val(COUL && _has_coul_x(coul)), Val(false)) : 0.0f0
                if HAS_DC6 && LJK != LJ_UNIFORM && use && _f32_disp_has_rsw2(disp) && (r2 <= _f32_disp_rsw2(disp))
                    f += muladd(muladd(c12, ir6, -6.0f0 * c6), ir8, c6m * pf6)
                else
                    f += ifelse(use, c12 * ir6 * ir8, 0.0f0)
                    f += ifelse(exl, ifelse(inr_c, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                                ifelse(inr_c_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                    if HAS_DC6 && LJK != LJ_UNIFORM && use
                        dc6 = c6 - c6m
                        abs(dc6) > 5.0f-7 * c6m && (f += _dc6_switch_f(dc6, r2, rinv, ir6, ir8, disp))
                    end
                end
            end
        elseif !exl && inr_c_pos
            f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                   c6_u, c12_u, c6m_u, sljp2, ss6t, disp, ljsw,
                                   Val(LJK), Val(false), Val(false), Val(false), Val(false))
        end
    end
    return f
end

@inline function _f32_eval_fast_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                     ti_off::Int32, tyj::Int32, s6i::Float32,
                                     c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                     sljp2, ss6t, coul::CP, disp::DPL,
                                     ljsw::LJClusterSwitch{Float32,VDWMOD},
                                     vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP}
    return _f32_eval_fast_slow(r2, qi, qj, excluded, ti_off, tyj, s6i,
                               c6_u, c12_u, c6m_u, sljp2, ss6t, coul, disp, ljsw, coul.rc2,
                               vlj, vljx, vd, Val(true), Val(true))
end

@inline function _f32_eval_fast_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                     ti_off::Int32, tyj::Int32, s6i::Float32,
                                     c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                     sljp2, ss6t, coul::CP, disp::DPL,
                                     vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                     vh::Val{HAS_DC6}=Val(true)) where {CP,DPL,LJK,LJEXCL,DISP,HAS_DC6}
    return _f32_eval_fast_slow(r2, qi, qj, excluded, ti_off, tyj, s6i,
                               c6_u, c12_u, c6m_u, sljp2, ss6t, coul, disp, no_lj_switch(Float32), coul.rc2,
                               vlj, vljx, vd, Val(true), vh)
end
