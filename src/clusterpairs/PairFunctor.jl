# =========================
#   Pair physics shared by all cluster-pair kernels
# =========================
# Coulomb: e = C qᵢqⱼ (1/r + P_e(r²)), f/r = C qᵢqⱼ (1/r³ − P_f(r²)) inside the
# cutoff, with the polynomials evaluated by Horner in x = r²·sx − 1 ∈ [−1, 1].
#   Ewald / prolate split: P_e = −corr, P_f = fcorr (long-range correction)
#   reaction field:        P_e = k r² − c, P_f = 2k
# An excluded pair drops the 1/r term and keeps P (the mesh, or the
# reaction-field medium, still sees it); beyond the cutoff it contributes
# −1/r when a mesh carries the full 1/r, otherwise nothing.
#
# Lennard-Jones: e = c12/r¹² − c6/r⁶ − shift, plain truncation at r_cut.

"""
    CoulombPolynomial{T,NE,NF}

Device description of the short-range Coulomb kernel: prefactor `C`, cutoff
`rc2`, energy shift `eshift`, whether a mesh carries the full `1/r`
(`has_mesh`), and monomial coefficients of the energy and force polynomials.
"""
struct CoulombPolynomial{T,NE,NF,MONO}
    C::T
    rc2::T
    sx::T
    eshift::T
    has_mesh::Bool
    pe::NTuple{NE,T}
    pf::NTuple{NF,T}
end

# MONO: monomial coefficients evaluated by Horner (Float32, low degree);
# otherwise Chebyshev coefficients evaluated by Clenshaw (Float64 accuracy).
@inline poly_eval(c::CoulombPolynomial{T,NE,NF,true}, p::NTuple, x::T) where {T,NE,NF} = horner(p, x)
@inline poly_eval(c::CoulombPolynomial{T,NE,NF,false}, p::NTuple, x::T) where {T,NE,NF} = ES.clenshaw(p, x)
@inline poly_eval(c::CoulombPolynomial{T,NE,NF,true}, p::NTuple, x::T, ::Val{true}) where {T,NE,NF} = horner_evenodd(p, x)
@inline poly_eval(c::CoulombPolynomial{T,NE,NF,true}, p::NTuple, x::T, ::Val{false}) where {T,NE,NF} = horner(p, x)
@inline poly_eval(c::CoulombPolynomial{T,NE,NF,false}, p::NTuple, x::T, ::Val{F}) where {T,NE,NF,F} = ES.clenshaw(p, x)

"""
    coulomb_polynomial(split, C; T=Float32, cutoff=nothing, eshift=0, tol=nothing, energy_tol=nothing)

Fit the long-range correction of an Ewald or prolate `split` on
`[0, cutoff²]` (the split's own cutoff for prolates). Tolerances are relative
to the largest value of each function. The Float32 force polynomial uses tolerance-aware fitting
`clamp(split_tol / 500, 1e-7, 1e-6)` (keeping polynomial error ≥ 500× finer
than the splitting error and pair forces within ~1–2e-6), while the energy
polynomial uses `1e-8`; Float64 uses `1e-13` (Gaussian) and `1e-11` (prolate).
"""
function coulomb_polynomial(split::ES.AbstractSplit, C::Real; T::Type=Float32, cutoff=nothing,
                            eshift::Real=0.0, tol=nothing, energy_tol=nothing, sq_near=nothing)
    # Float64: 1e-13 for the Gaussian split; the prolate correction is
    # evaluated by quadrature to ~1e-12, so its fit stops at 1e-11
    is_prolate = split isa ES.AnyProlateSplit
    f64tol = is_prolate ? 1e-11 : 1e-13
    rc = cutoff === nothing ? ((is_prolate || split isa ES.USeriesSplit) ? split.cutoff : throw(ArgumentError("cutoff required"))) :
         Float64(cutoff)
    rc2 = rc^2
    s_of(x) = (x + 1.0) * rc2 / 2
    src = is_prolate ? ES.ProlateCorrection(split) : split
    ftol = tol === nothing ? (T === Float64 ? f64tol : _float32_poly_tol(_split_tolerance(split, src, rc))) :
           Float64(tol)
    etol = energy_tol === nothing ? (T === Float64 ? f64tol : 1e-8) : Float64(energy_tol)
    fe(x) = -ES.long_range_correction(src, s_of(x))[1]
    ff(x) = ES.long_range_correction(src, s_of(x))[2]
    pe_rc2 = -ES.long_range_correction(src, rc2)[1]
    cp = if T === Float32
        mf = _fit_float32_monomial(ff, ftol)
        me = mf !== nothing ? _integrate_monomial_pe_f32(mf, rc2, pe_rc2, 1.0, fe, etol) : nothing
        me === nothing && (me = _fit_float32_monomial(fe, etol))
        if me !== nothing && mf !== nothing
            CoulombPolynomial{Float32,length(me),length(mf),true}(
                Float32(C), Float32(rc2), Float32(2 / rc2), Float32(eshift), true,
                Tuple(Float32.(me)), Tuple(Float32.(mf)))
        else
            nothing
        end
    else
        nothing
    end
    if cp === nothing
        ce = ES.chebyshev_fit_adaptive(fe; tol=etol)
        cf = ES.chebyshev_fit_adaptive(ff; tol=ftol)
        mono = T === Float32 && max(length(ce), length(cf)) <= 20
        pe = mono ? _chebyshev_to_monomial(ce) : ce
        pf = mono ? _chebyshev_to_monomial(cf) : cf
        cp = CoulombPolynomial{T,length(pe),length(pf),mono}(T(C), T(rc2), T(2 / rc2), T(eshift), true,
                                                             Tuple(T.(pe)), Tuple(T.(pf)))
    end
    if T === Float32 && length(cp.pf) >= CUBIC_TABLE_MIN_COEFFS
        tbl = fit_piecewise_cubic_f32(s -> ES.long_range_correction(src, s)[2], rc2, min(ftol, 2e-7);
                                      pe_rc2=pe_rc2, energy_sign=1.0)
        tbl !== nothing && _register_cubic_cache!(_COUL_CUBIC_CACHE, cp, tbl)
    end
    if T === Float32
        sq_desc = if sq_near isa _FastCoulSqCubic
            sq_near
        elseif sq_near !== nothing
            coeffs_s, c0_s, rc2_s = sq_near
            _FastCoulSqCubic(C, rc2_s, c0_s, coeffs_s; has_mesh=true)
        else
            fast_coul_sq_cubic(split, C; has_mesh=true)
        end
        sq_desc !== nothing && register_coul_sqcubic!(cp, sq_desc)
    end
    return cp
end

"""
    coulomb_reaction_field(C, cutoff; eps_r=1, eps_rf=Inf, T=Float32)

Reaction-field Coulomb (`eps_rf = Inf` or `0` is the conducting medium) with
the energy shifted to zero at the cutoff:
`e = C qᵢqⱼ/εᵣ (1/r + k r² − c)`, `k = (ε_rf − εᵣ)/((2ε_rf + εᵣ) r_c³)`,
`c = 1/r_c + k r_c²`.
"""
function coulomb_reaction_field(C::Real, cutoff::Real; eps_r::Real=1.0, eps_rf::Real=Inf, T::Type=Float32)
    rc = Float64(cutoff)
    k = (isinf(eps_rf) || eps_rf == 0) ? 1 / (2rc^3) : (eps_rf - eps_r) / ((2eps_rf + eps_r) * rc^3)
    c = 1 / rc + k * rc^2
    rc2 = rc^2
    pe = (k * rc2 / 2 - c, k * rc2 / 2)     # k s − c with s = (x + 1) rc²/2
    pf = (2k,)
    return CoulombPolynomial{T,2,1,true}(T(C / eps_r), T(rc2), T(2 / rc2), zero(T), false, T.(pe), T.(pf))
end

@inline function horner(c::NTuple{N,T}, x::T) where {N,T}
    acc = c[N]
    @inbounds for k in (N - 1):-1:1
        acc = muladd(acc, x, c[k])
    end
    return acc
end

# Even/odd dual-chain Horner (`X7`): evaluates P_even(x²) + x·P_odd(x²) with
# interleaved independent FMA chains and compile-time literal tuple indexing
# (zero risk of dynamic tuple spill on GPU), halving FMA dependency latency.
@generated function horner_evenodd(c::NTuple{N,T}, x::T) where {N,T}
    N <= 3 && return :(horner(c, x))
    ne = isodd(N) ? N : N - 1
    no = isodd(N) ? N - 1 : N
    exs = Expr[
        :(x2 = x * x),
        :(pe = @inbounds c[$ne]),
        :(po = @inbounds c[$no]),
    ]
    if isodd(N)
        push!(exs, :(pe = muladd(pe, x2, @inbounds c[$(ne - 2)])))
        for k in (ne - 4):-2:1
            push!(exs, :(po = muladd(po, x2, @inbounds c[$(k + 1)])))
            push!(exs, :(pe = muladd(pe, x2, @inbounds c[$k])))
        end
    else
        for k in (ne - 2):-2:1
            push!(exs, :(pe = muladd(pe, x2, @inbounds c[$k])))
            push!(exs, :(po = muladd(po, x2, @inbounds c[$(k + 1)])))
        end
    end
    push!(exs, :(return muladd(po, x, pe)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

"""
    DispersionPolynomial{T,NE,NF,MONO}

Device description of the smooth long-range part `Φ₆(r)` of a `1/r⁶` lattice-dispersion split
(`Electrostatics.AbstractDispersionSplit`) inside its cutoff: energy polynomial `pe ≈ Φ₆` and
force polynomial `pf ≈ −(1/r) dΦ₆/dr`, both in `x = r²·sx − 1 ∈ [−1, 1]`. The pair kernel then
evaluates `−c6 (1/r⁶ − Φ₆)` inside `r_c` (C² to zero at `r_c` for the prolate split), while the
mesh carries `−s6ᵢ s6ⱼ Φ₆` for every periodic pair. `active=false` is the inert placeholder.
"""
struct DispersionPolynomial{T,NE,NF,MONO}
    rc2::T
    sx::T
    rsw::T
    inv_dw::T
    active::Bool
    pe::NTuple{NE,T}
    pf::NTuple{NF,T}
end

no_dispersion(::Type{T}) where {T} =
    DispersionPolynomial{T,1,1,true}(zero(T), one(T), zero(T), one(T), false, (zero(T),), (zero(T),))

@inline poly_eval(c::DispersionPolynomial{T,NE,NF,true}, p::NTuple, x::T) where {T,NE,NF} = horner(p, x)
@inline poly_eval(c::DispersionPolynomial{T,NE,NF,false}, p::NTuple, x::T) where {T,NE,NF} = ES.clenshaw(p, x)
@inline poly_eval(c::DispersionPolynomial{T,NE,NF,true}, p::NTuple, x::T, ::Val{true}) where {T,NE,NF} = horner_evenodd(p, x)
@inline poly_eval(c::DispersionPolynomial{T,NE,NF,true}, p::NTuple, x::T, ::Val{false}) where {T,NE,NF} = horner(p, x)
@inline poly_eval(c::DispersionPolynomial{T,NE,NF,false}, p::NTuple, x::T, ::Val{F}) where {T,NE,NF,F} = ES.clenshaw(p, x)

"""
    dispersion_polynomial(split; T=Float32, cutoff=nothing, lb_switch_fraction=0.85, tol=nothing, energy_tol=nothing)

Fit `Φ₆` and `−(1/r)dΦ₆/dr` of a dispersion split on `[0, r_c²]` (relative tolerances as
[`coulomb_polynomial`](@ref): tolerance-aware `clamp(split_tol / 500, 1e-7, 1e-6)` for
forces and `1e-8` for energies in Float32, `1e-11` in Float64). Non-geometric
(Lorentz–Berthelot) residual `−(c6 − s6ᵢs6ⱼ)/r⁶` is C²-switched to zero on `[r_sw, r_c]`.
"""
function dispersion_polynomial(split::ES.AbstractDispersionSplit; T::Type=Float32, cutoff=nothing,
                               lb_switch_fraction::Real=0.85, tol=nothing, energy_tol=nothing)
    rc = cutoff === nothing ? ((split isa ES.AnyProlateDispersionSplit || split isa ES.USeriesDispersionSplit) ? split.cutoff :
                               throw(ArgumentError("cutoff required for a Gaussian dispersion split"))) : Float64(cutoff)
    ftol = tol === nothing ? (T === Float64 ? 1e-11 : _float32_poly_tol(_dispersion_split_tolerance(split, rc))) :
           Float64(tol)
    etol = energy_tol === nothing ? (T === Float64 ? 1e-11 : 1e-8) : Float64(energy_tol)
    rc2 = rc^2
    rsw = Float64(lb_switch_fraction) * rc
    inv_dw = 1.0 / max(rc - rsw, 1e-12 * max(rc, floatmin(Float64)))
    s_of(x) = (x + 1.0) * rc2 / 2
    fe(x) = ES.dispersion_long_range_correction(split, s_of(x))[1]
    ff(x) = _exact_disp_pf(split, s_of(x))
    pe_rc2 = ES.dispersion_long_range_correction(split, rc2)[1]
    dp = if T === Float32
        mf = _fit_float32_monomial(ff, ftol)
        me = mf !== nothing ? _integrate_monomial_pe_f32(mf, rc2, pe_rc2, -1.0, fe, etol) : nothing
        me === nothing && (me = _fit_float32_monomial(fe, etol))
        if me !== nothing && mf !== nothing
            DispersionPolynomial{Float32,length(me),length(mf),true}(
                Float32(rc2), Float32(2 / rc2), Float32(rsw), Float32(inv_dw), true,
                Tuple(Float32.(me)), Tuple(Float32.(mf)))
        else
            nothing
        end
    else
        nothing
    end
    if dp === nothing
        ce = ES.chebyshev_fit_adaptive(fe; tol=etol)
        cf = ES.chebyshev_fit_adaptive(ff; tol=ftol)
        mono = T === Float32 && max(length(ce), length(cf)) <= 20
        pe = mono ? _chebyshev_to_monomial(ce) : ce
        pf = mono ? _chebyshev_to_monomial(cf) : cf
        dp = DispersionPolynomial{T,length(pe),length(pf),mono}(T(rc2), T(2 / rc2), T(rsw), T(inv_dw), true,
                                                                Tuple(T.(pe)), Tuple(T.(pf)))
    end
    if T === Float32 && length(dp.pf) >= CUBIC_TABLE_MIN_COEFFS
        tbl = fit_piecewise_cubic_f32(s -> _exact_disp_pf(split, s), rc2, min(ftol, 2e-7);
                                      pe_rc2=pe_rc2, energy_sign=-1.0)
        tbl !== nothing && _register_cubic_cache!(_DISP_CUBIC_CACHE, dp, tbl)
    end
    return dp
end

include("PairTableF32.jl")

# C² short-range LJ switch for ClusterPairs (`MODE`: 0 = unmodified, 1 = :force_switch, 2 = :potential_switch)
struct LJClusterSwitch{T,MODE}
    rsw::T
    inv_d::T
    A6::T; B6::T; C6::T
    A12::T; B12::T; C12::T
end

@inline _lj_switch_mode(::LJClusterSwitch{T,MODE}) where {T,MODE} = MODE

no_lj_switch(::Type{T}) where {T} =
    LJClusterSwitch{T,0}(zero(T), one(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

function _cluster_fswitch_abc(p::Int, rsw::Float64, rc::Float64)
    d = rc - rsw
    rcp2 = rc^(p + 2)
    A = ((p + 4) * rc - (p + 1) * rsw) / (rcp2 * d^2)
    B = -((p + 3) * rc - (p + 1) * rsw) / (rcp2 * d^3)
    C = rc^(-p) + p * (A * d^3 / 3.0 + B * d^4 / 4.0)
    return A, B, C
end

function lj_cluster_switch(::Type{T}, rsw::Real, rc::Real, modifier::Symbol) where {T}
    rswf = Float64(rsw); rcf = Float64(rc)
    inv_d = 1.0 / (rcf - rswf)
    if modifier === :force_switch
        A6, B6, C6 = _cluster_fswitch_abc(6, rswf, rcf)
        A12, B12, C12 = _cluster_fswitch_abc(12, rswf, rcf)
        return LJClusterSwitch{T,1}(T(rswf), T(inv_d), T(A6), T(B6), T(C6), T(A12), T(B12), T(C12))
    elseif modifier === :potential_switch
        return LJClusterSwitch{T,2}(T(rswf), T(inv_d), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    end
    return no_lj_switch(T)
end

# LJ kinds: 0 none, 1 type table in shared memory, 2 separable (per-atom
# √c6, √c12, one cutoff), 3 type table read through the read-only cache,
# 4 per-particle mixed σ, 5 1D Lorentz–Berthelot type table in shared memory,
# 6 uniform LJ across all active types.
const LJ_NONE = 0
const LJ_TABLE_SHARED = 1
const LJ_SEPARABLE = 2
const LJ_TABLE_GLOBAL = 3
const LJ_MIXED = 4   # per-particle σ: σij = (σi + σj)/2, rc = factor·σij, one ε
const LJ_LB_SHARED = 5
const LJ_UNIFORM = 6
const MAX_SHARED_TABLE = 256
const MAX_SHARED_TABLE_ACT = 1024
const SMALL_SMEM_NACT = 8
const SMALL_SMEM_CAP = 64
const MAX_LB_TYPES = 256

"""
    pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, Val(LJK), Val(LJEXCL), Val(COUL), Val(E)[, disp, Val(DISP), c6m, ljsw])
        -> (f, e)

Scalar force factor `f` (force on i = `f · (rᵢ − rⱼ)`) and pair energy `e`.

With lattice dispersion (`DISP`), the attractive `−c6/r⁶` term is split: the mesh carries
`−c6m Φ₆(r)` (`c6m = s6ᵢ s6ⱼ`), inside the dispersion cutoff the pair carries
`−c6m (1/r⁶ − Φ₆(r))` plus (for Lorentz–Berthelot tables where `c6 ≠ c6m`) a C²-switched
`−(c6 − c6m)/r⁶` residual, and an LJ-excluded pair cancels what the mesh added for it.
"""
@inline function pair_force(r2::T, rinv::T, qq::T, c6::T, c12::T, lrc2::T, esh::T, excluded::Bool,
                            coul::CoulombPolynomial{T}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL},
                            ve::Val{E}) where {T,LJK,LJEXCL,COUL,E}
    return pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                      no_dispersion(T), Val(false), c6, no_lj_switch(T))
end

@inline function pair_force(r2::T, rinv::T, qq::T, c6::T, c12::T, lrc2::T, esh::T, excluded::Bool,
                            coul::CoulombPolynomial{T}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL},
                            ve::Val{E}, disp::DispersionPolynomial{T}, vd::Val{DISP}) where {T,LJK,LJEXCL,COUL,E,DISP}
    return pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                      disp, vd, c6, no_lj_switch(T))
end

@inline function pair_force(r2::T, rinv::T, qq::T, c6::T, c12::T, lrc2::T, esh::T, excluded::Bool,
                            coul::CoulombPolynomial{T}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL},
                            ve::Val{E}, disp::DispersionPolynomial{T}, vd::Val{DISP},
                            c6m::T, ljsw::LJClusterSwitch{T,VDWMOD}) where {T,LJK,LJEXCL,COUL,E,DISP,VDWMOD}
    return pair_force(r2, rinv, qq, c6, c12, lrc2, esh, excluded, coul, vlj, vljx, vc, ve,
                      disp, vd, c6m, ljsw, Val(false), Val(false), Val(false), Val(false))
end

@inline function pair_force(r2::T, rinv::T, qq::T, c6::T, c12::T, lrc2::T, esh::T, excluded::Bool,
                            coul::CoulombPolynomial{T}, ::Val{LJK}, ::Val{LJEXCL}, ::Val{COUL},
                            ::Val{E}, disp::DispersionPolynomial{T}, ::Val{DISP},
                            c6m::T, ljsw::LJClusterSwitch{T,VDWMOD},
                            ::Val{PREFOLD_C}, ::Val{PREFOLD_LJ6}, ::Val{PREFOLD_LJ12},
                            ::Val{SAME_RC}) where {T,LJK,LJEXCL,COUL,E,DISP,VDWMOD,PREFOLD_C,PREFOLD_LJ6,PREFOLD_LJ12,SAME_RC}
    f = zero(T)
    e = zero(T)
    pos = r2 > zero(T)
    rinv2 = (!COUL && VDWMOD == 0 && !DISP) ? (pos ? (one(T) / r2) : zero(T)) : (rinv * rinv)
    # Share rinv3 = rinv * rinv2 across LJ (ir6 = rinv3²) and Coulomb (saves 1 FMUL when both active)
    rinv3 = (COUL && LJK != LJ_NONE) ? (rinv * rinv2) : zero(T)
    inr_c = (COUL && SAME_RC) ? (pos & (r2 < coul.rc2)) : false
    x_shared = zero(T)
    if LJK != LJ_NONE
        exl = LJEXCL & excluded
        use = pos & ((COUL && SAME_RC) ? inr_c : (r2 < lrc2)) & !exl
        ir6 = COUL ? (rinv3 * rinv3) : (rinv2 * rinv2 * rinv2)
        if DISP
            inr6 = (COUL && SAME_RC) ? (r2 < coul.rc2) : (r2 < disp.rc2)
            inr6_pos = pos & inr6
            x6 = (COUL && SAME_RC) ? muladd(r2, coul.sx, -one(T)) : muladd(r2, disp.sx, -one(T))
            x_shared = x6
            if (c6m != zero(T)) | (c12 != zero(T)) | (c6 != zero(T))
                pf6 = poly_eval(disp, disp.pf, x6, Val(true))
                ir8 = ir6 * rinv2
                f12 = PREFOLD_LJ12 ? (c12 * ir6 * ir8) : (T(12) * c12 * ir6 * ir8)
                f += ifelse(use, f12, zero(T))
                f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, T(6) * c6m * ir8, zero(T))),
                            ifelse(inr6_pos, -c6m * (T(6) * ir8 - pf6), zero(T)))
                if E
                    pe6 = poly_eval(disp, disp.pe, x6, Val(true))
                    e += ifelse(use, c12 * ir6 * ir6 - esh, zero(T))
                    e += ifelse(exl, ifelse(inr6, c6m * pe6, ifelse(pos, c6m * ir6, zero(T))),
                                ifelse(inr6_pos, -c6m * (ir6 - pe6), zero(T)))
                end
                if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM
                    dc6 = c6 - c6m
                    if dc6 != zero(T)
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                        t2 = t * t
                        sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                        om = one(T) - t
                        dsw = T(-30) * t2 * om * om * disp.inv_dw
                        u0_dc = -dc6 * ir6
                        f0_dc = -T(6) * dc6 * ir8
                        f += ifelse(use & inr6_pos, sw * f0_dc - (dsw * rinv) * u0_dc, zero(T))
                        E && (e += ifelse(use & inr6_pos, sw * u0_dc, zero(T)))
                    end
                end
            end
        elseif VDWMOD == 1
            r = r2 * rinv
            xs = max(r - ljsw.rsw, zero(T))
            xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
            f0 = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                 (muladd(c12, ir6, -c6) * ir6 * rinv2) :
                 ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
            df = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                 (c12 * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)) :
                 (c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2))
            f += ifelse(use, f0 - df * rinv, zero(T))
            if E
                u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
                du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                     c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
                e += ifelse(use, u0 + du, zero(T))
            end
        elseif VDWMOD == 2
            t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
            t2 = t * t
            sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
            if PREFOLD_LJ6 && PREFOLD_LJ12
                neg_dsw12 = (t2 * muladd(t, muladd(T(2.5), t, T(-5)), T(2.5))) * ljsw.inv_d
                f0 = muladd(c12, ir6, -c6) * ir6 * rinv2
                u12 = muladd(c12, ir6, -(c6 + c6)) * ir6
                f += ifelse(use, muladd(sw, f0, (neg_dsw12 * rinv) * u12), zero(T))
                E && (e += ifelse(use, sw * (u12 * (one(T) / T(12))), zero(T)))
            else
                om = one(T) - t
                dsw = T(-30) * t2 * om * om * ljsw.inv_d
                f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                u0 = (c12 * ir6 - c6) * ir6
                f += ifelse(use, sw * f0 - (dsw * rinv) * u0, zero(T))
                E && (e += ifelse(use, sw * u0, zero(T)))
            end
        else
            flj = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                  (muladd(c12, ir6, -c6) * ir6 * rinv2) :
                  ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
            f += ifelse(use, flj, zero(T))
            E && (e += ifelse(use, (c12 * ir6 - c6) * ir6 - esh, zero(T)))
        end
    end
    if COUL
        inr = r2 < coul.rc2
        inr_pos = pos & inr
        x = (DISP && SAME_RC && LJK != LJ_NONE) ? x_shared : muladd(r2, coul.sx, -one(T))
        pf = poly_eval(coul, coul.pf, x, Val(true))
        r3 = (LJK != LJ_NONE) ? rinv3 : (rinv * rinv2)
        fx = ifelse(excluded, ifelse(inr, -pf, ifelse(coul.has_mesh & pos, -r3, zero(T))),
                    ifelse(inr_pos, r3 - pf, zero(T)))
        cq = PREFOLD_C ? qq : (coul.C * qq)
        f = muladd(cq, fx, f)
        if E
            pe = poly_eval(coul, coul.pe, x, Val(true))
            ex = ifelse(excluded, ifelse(inr, pe, ifelse(coul.has_mesh & pos, -rinv, zero(T))),
                        ifelse(inr_pos, rinv + pe - coul.eshift, zero(T)))
            e = muladd(cq, ex, e)
        end
    end
    return f, e
end

@inline _disp_x6(disp::DispersionPolynomial{T}, r2::T, x_c::T, ::Val{SHARE_X}) where {T,SHARE_X} =
    SHARE_X ? x_c : muladd(r2, disp.sx, -one(T))
@inline _disp_pf_eval(disp::DispersionPolynomial{T}, ::T, x6::T, vf::Val{F}) where {T,F} =
    poly_eval(disp, disp.pf, x6, vf)
@inline _disp_pe_eval(disp::DispersionPolynomial{T}, ::T, x6::T) where {T} =
    poly_eval(disp, disp.pe, x6, Val(false))

# LJ/dispersion-only force (and optional scalar energy) for non-excluded active LJ pairs,
# sharing `rinv`, `rinv2`, and (when `SAME_RC && COUL`) `x_c` already computed for Coulomb.
@inline function pair_force_lj_plain(r2::T, rinv::T, rinv2::T, x_c::T, c6::T, c12::T, lrc2::T, esh::T,
                                     ::Val{LJK}, ::Val{COUL}, disp::DPL, ::Val{DISP},
                                     c6m::T, ljsw::LJClusterSwitch{T,VDWMOD},
                                     ::Val{PREFOLD_LJ6}, ::Val{PREFOLD_LJ12},
                                     ::Val{SAME_RC}, ::Val{E}) where {T,DPL,LJK,COUL,DISP,VDWMOD,PREFOLD_LJ6,PREFOLD_LJ12,SAME_RC,E}
    r2 > zero(T) || return zero(T), zero(T)
    f = zero(T)
    en = zero(T)
    if DISP
        in_lj = (SAME_RC && COUL) ? true : (r2 < lrc2)
        in_d = (SAME_RC && COUL) ? true : (r2 < disp.rc2)
        if (in_lj | in_d) && ((c6m != zero(T)) | (c12 != zero(T)) | (c6 != zero(T)))
            ir6 = rinv2 * rinv2 * rinv2
            ir8 = ir6 * rinv2
            x6 = _disp_x6(disp, r2, x_c, Val(SAME_RC && COUL))
            if in_lj
                f12 = PREFOLD_LJ12 ? (c12 * ir6 * ir8) : (T(12) * c12 * ir6 * ir8)
                f += f12
                E && (en += c12 * ir6 * ir6 - esh)
            end
            if in_d
                pf6 = _disp_pf_eval(disp, r2, x6, Val(!E))
                f = muladd(-c6m, muladd(T(6), ir8, -pf6), f)
                if E
                    pe6 = _disp_pe_eval(disp, r2, x6)
                    en += -c6m * (ir6 - pe6)
                end
            end
            if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM && (in_lj & in_d)
                dc6 = c6 - c6m
                if dc6 != zero(T)
                    t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                    t2 = t * t
                    sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                    om = one(T) - t
                    dsw = T(-30) * t2 * om * om * disp.inv_dw
                    u0_dc = -dc6 * ir6
                    f0_dc = -T(6) * dc6 * ir8
                    f += sw * f0_dc - (dsw * rinv) * u0_dc
                    E && (en += sw * u0_dc)
                end
            end
        end
    elseif (SAME_RC && COUL) || (r2 < lrc2)
        ir6 = rinv2 * rinv2 * rinv2
        if VDWMOD == 1
            r = r2 * rinv
            xs = max(r - ljsw.rsw, zero(T))
            xs2 = xs * xs; xs3 = xs2 * xs
            f0 = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                 (muladd(c12, ir6, -c6) * ir6 * rinv2) :
                 ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
            df = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                 (c12 * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)) :
                 (c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2))
            f = f0 - df * rinv
            if E
                xs4 = xs2 * xs2
                u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
                du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                     c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
                en = u0 + du
            end
        elseif VDWMOD == 2
            t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
            t2 = t * t
            sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
            if PREFOLD_LJ6 && PREFOLD_LJ12
                neg_dsw12 = (t2 * muladd(t, muladd(T(2.5), t, T(-5)), T(2.5))) * ljsw.inv_d
                f0 = muladd(c12, ir6, -c6) * ir6 * rinv2
                u12 = muladd(c12, ir6, -(c6 + c6)) * ir6
                f = muladd(sw, f0, (neg_dsw12 * rinv) * u12)
                E && (en = sw * (u12 * (one(T) / T(12))))
            else
                om = one(T) - t
                dsw = T(-30) * t2 * om * om * ljsw.inv_d
                f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2
                u0 = (c12 * ir6 - c6) * ir6
                f = sw * f0 - (dsw * rinv) * u0
                E && (en = sw * u0)
            end
        else
            f = (PREFOLD_LJ6 && PREFOLD_LJ12) ?
                (muladd(c12, ir6, -c6) * ir6 * rinv2) :
                ((T(12) * c12 * ir6 - T(6) * c6) * ir6 * rinv2)
            E && (en = (c12 * ir6 - c6) * ir6 - esh)
        end
    end
    return f, en
end

"""
    lj_type_table(sigma, epsilon, rcut; T=Float32, shift=false) -> Vector{NTuple{4,T}}

Row-major `(c6, c12, r_cut², e_shift)` entries per type pair from `ntypes×ntypes`
σ, ε and cutoff matrices (`c6 = 4εσ⁶`, `c12 = 4εσ¹²`); `e_shift` is the pair
energy at the cutoff with `shift` (potential-shift modifier), −ε with `wca`
(WCA: LJ shifted by +ε, cut at its minimum), otherwise 0.
"""
function lj_type_table(sigma::AbstractMatrix, epsilon::AbstractMatrix, rcut::AbstractMatrix; T::Type=Float32,
                       shift::Bool=false, wca::Bool=false)
    n = size(sigma, 1)
    v = Vector{NTuple{4,T}}(undef, n * n)
    for a in 1:n, b in 1:n
        s6 = Float64(sigma[a, b])^6
        e = Float64(epsilon[a, b])
        rc = Float64(rcut[a, b])
        # potential shift: the pair energy at the cutoff, c12/rc¹² − c6/rc⁶
        esh = wca ? -e : (shift && rc > 0) ? 4e * s6 * (s6 / rc^12 - 1 / rc^6) : 0.0   # WCA: u + ε
        v[(a - 1) * n + b] = (T(4e * s6), T(4e * s6^2), T(rc^2), T(esh))
    end
    return v
end

"""
    detect_lb_table(sigma, epsilon, rcut; T=Float32, rtol=1e-6) -> Union{Nothing,Tuple{Vector{NTuple{2,T}},T}}

Check whether an `ntypes × ntypes` Lennard-Jones pair matrix (`ntypes ≤ MAX_LB_TYPES`)
obeys exact Lorentz–Berthelot mixing (`σ_ab = (σ_aa + σ_bb)/2`, `ε_ab = √(ε_aa ε_bb)`)
with a single uniform cutoff `r_c` across all interacting (`ε_ab > 0`) pairs.

Returns `(params, T(rc²))` where `params[a] = (T(σ_aa), T(√(4 ε_aa)))` (or `(0, 0)` when
`ε_aa == 0`), or `nothing` if the matrices do not match exact Lorentz–Berthelot mixing.
"""
function detect_lb_table(sigma::AbstractMatrix, epsilon::AbstractMatrix, rcut::AbstractMatrix;
                         T::Type=Float32, rtol::Real=1e-6)
    n = size(sigma, 1)
    (n > 0 && n <= MAX_LB_TYPES && size(sigma) == (n, n) && size(epsilon) == (n, n) && size(rcut) == (n, n)) ||
        return nothing
    sig_d = Vector{Float64}(undef, n)
    eps_d = Vector{Float64}(undef, n)
    @inbounds for a in 1:n
        sa = Float64(sigma[a, a])
        ea = Float64(epsilon[a, a])
        (isfinite(sa) && isfinite(ea) && sa >= 0.0 && ea >= 0.0) || return nothing
        sig_d[a] = sa
        eps_d[a] = ea
    end
    eps_max = maximum(eps_d; init=0.0)
    sig_max = maximum(sig_d; init=0.0)
    eps_atol = 1e-12 * eps_max
    sig_atol = 1e-12 * sig_max
    rc_u = -1.0
    @inbounds for a in 1:n, b in 1:n
        eab = Float64(epsilon[a, b])
        sab = Float64(sigma[a, b])
        rab = Float64(rcut[a, b])
        (isfinite(eab) && isfinite(sab) && isfinite(rab) && eab >= 0.0 && rab >= 0.0) || return nothing
        if eps_d[a] == 0.0 || eps_d[b] == 0.0
            eab == 0.0 || return nothing
        else
            e_exp = sqrt(eps_d[a] * eps_d[b])
            s_exp = 0.5 * (sig_d[a] + sig_d[b])
            isapprox(eab, e_exp; rtol=rtol, atol=eps_atol) || return nothing
            isapprox(sab, s_exp; rtol=rtol, atol=sig_atol) || return nothing
            if rc_u < 0.0
                rc_u = rab
            else
                isapprox(rab, rc_u; rtol=rtol, atol=1e-12 * rc_u) || return nothing
            end
        end
    end
    rc_final = rc_u < 0.0 ? 0.0 : rc_u
    params = Vector{NTuple{2,T}}(undef, n)
    @inbounds for a in 1:n
        params[a] = eps_d[a] == 0.0 ? (zero(T), zero(T)) : (T(sig_d[a]), T(sqrt(4.0 * eps_d[a])))
    end
    return params, T(rc_final^2)
end

# Fallback LB detection directly from a flat (c6, c12, rc², esh) table when raw (σ, ε, rc) matrices are absent.
function _detect_lb_from_table(table, n::Int; T::Type=Float32, rtol::Real=(T === Float64 ? 1e-6 : 1e-4))
    (n > 0 && n <= MAX_LB_TYPES && length(table) == n * n) || return nothing
    sig_d = Vector{Float64}(undef, n)
    eps_d = Vector{Float64}(undef, n)
    c6_max = 0.0
    c12_max = 0.0
    @inbounds for a in 1:n
        c6a, c12a, _, _ = table[(a - 1) * n + a]
        c6f = Float64(c6a); c12f = Float64(c12a)
        (isfinite(c6f) && isfinite(c12f) && c6f >= 0.0 && c12f >= 0.0) || return nothing
        c6f > c6_max && (c6_max = c6f)
        c12f > c12_max && (c12_max = c12f)
        if c6f == 0.0 && c12f == 0.0
            sig_d[a] = 0.0
            eps_d[a] = 0.0
        elseif c6f > 0.0 && c12f > 0.0
            sig_d[a] = (c12f / c6f)^(1.0 / 6.0)
            eps_d[a] = (c6f * c6f) / (4.0 * c12f)
        else
            return nothing
        end
    end
    c6_atol = 1e-12 * c6_max
    c12_atol = 1e-12 * c12_max
    rc2_u = -1.0
    any_shift = false
    @inbounds for a in 1:n, b in 1:n
        c6, c12, rc2, esh = table[(a - 1) * n + b]
        c6f = Float64(c6); c12f = Float64(c12); rc2f = Float64(rc2); eshf = Float64(esh)
        (isfinite(c6f) && isfinite(c12f) && isfinite(rc2f) && isfinite(eshf) && rc2f >= 0.0) || return nothing
        if eps_d[a] == 0.0 || eps_d[b] == 0.0
            (c6f == 0.0 && c12f == 0.0 && eshf == 0.0) || return nothing
        else
            sij = 0.5 * (sig_d[a] + sig_d[b])
            s6 = sij^6
            e4 = 4.0 * sqrt(eps_d[a] * eps_d[b])
            c6_exp = e4 * s6
            c12_exp = c6_exp * s6
            isapprox(c6f, c6_exp; rtol=rtol, atol=c6_atol) || return nothing
            isapprox(c12f, c12_exp; rtol=rtol, atol=c12_atol) || return nothing
            if rc2_u < 0.0
                rc2_u = rc2f
            else
                isapprox(rc2f, rc2_u; rtol=rtol, atol=1e-12 * rc2_u) || return nothing
            end
            eshf != 0.0 && (any_shift = true)
        end
    end
    rc2_final = rc2_u < 0.0 ? 0.0 : rc2_u
    if any_shift
        rc2_final > 0.0 || return nothing
        irc6_f = 1.0 / rc2_final^3
        esh_max = max(c12_max * irc6_f * irc6_f, c6_max * irc6_f)
        esh_atol = 1e-12 * esh_max
        @inbounds for a in 1:n, b in 1:n
            c6, c12, _, esh = table[(a - 1) * n + b]
            esh_exp = (Float64(c12) * irc6_f - Float64(c6)) * irc6_f
            isapprox(Float64(esh), esh_exp; rtol=rtol, atol=esh_atol) || return nothing
        end
    end
    params = Vector{NTuple{2,T}}(undef, n)
    @inbounds for a in 1:n
        params[a] = eps_d[a] == 0.0 ? (zero(T), zero(T)) : (T(sig_d[a]), T(sqrt(4.0 * eps_d[a])))
    end
    return params, T(rc2_final), any_shift
end
