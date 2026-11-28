# Included in ParticleDynamics.DeviceEngine.
# Device pair models for the cooperative traversal. Each model is isbits; per-type
# or per-particle coefficient arrays travel separately in a `data` tuple so CUDA.jl
# converts them to device arrays without Adapt rules. Formulas copy the staged
# kernels exactly (src/nonbonded/*), so the staged golden records stay valid:
#   LJ   f/r = 24ε(2s¹² − s⁶)/r², u = 4ε(s¹² − s⁶) − u_c   (u_c = u(r_c) with the
#        potential-shift modifier, 0 otherwise; forces never change)
#   WCA  same force, u = 4ε(s¹² − s⁶) + ε, rc² = 2^(1/3)·σ²
#   SR   f/r = (ε/σ)(1 − r/σ)/r, u = ½ε(1 − r/σ)², rc = σ     (harmonic repulsion)
# Mixed σ: σij = (σi + σj)/2, rc = factor·σij. Pair matrix: σ, ε, rc by typeid.

abstract type PairModel end
struct UniformLJ{T} <: PairModel; ε::T; σ::T; rc2::T; eshift::T; end
struct UniformWCA{T} <: PairModel; ε::T; σ::T; rc2::T; end
struct UniformSoftRepulsive{T} <: PairModel; ε::T; σ::T; rc2::T; end
struct MixedSigmaLJ{T} <: PairModel; ε::T; rcut_factor::T; eshift::T; end   # σ/rc is constant: one shift
struct MixedSigmaWCA{T} <: PairModel; ε::T; rcut_factor::T; end
struct PairMatrixLJ{SHIFT} <: PairModel end   # SHIFT: u(rc) per pair from the σ, ε, rc matrices
struct PairMatrixWCA <: PairModel end
struct NoPairs <: PairModel end   # no short-range term (bonded-only systems): pair forces are zero

# C²-smooth short-range LJ switch models (:force_switch = 1, :potential_switch = 2)
struct UniformSwitchedLJ{T,MODE} <: PairModel
    c6::T; c12::T; rsw::T; rsw2::T; rc2::T; inv_d::T
    A6::T; B6::T; C6::T; A12::T; B12::T; C12::T
end
struct SwitchedPairCoeffs{T<:AbstractFloat}
    c6::T; c12::T; rc2::T; inv_d::T
    A6::T; B6::T; C6::T; A12::T; B12::T; C12::T
end
struct PairMatrixSwitchedLJ{T,MODE} <: PairModel
    rsw::T; rsw2::T
end

@inline function _fswitch_ab_c6(rsw::Float64, rc::Float64)
    d = rc - rsw; d2 = d * d; d3 = d2 * d; d4 = d2 * d2
    rc2 = rc * rc; rc4 = rc2 * rc2; rc6 = rc4 * rc2; rc8 = rc4 * rc4
    A = (10.0 * rc - 7.0 * rsw) / (rc8 * d2)
    B = -(9.0 * rc - 7.0 * rsw) / (rc8 * d3)
    C = 1.0 / rc6 + 6.0 * (A * d3 / 3.0 + B * d4 / 4.0)
    return A, B, C
end

@inline function _fswitch_ab_c12(rsw::Float64, rc::Float64)
    d = rc - rsw; d2 = d * d; d3 = d2 * d; d4 = d2 * d2
    rc2 = rc * rc; rc4 = rc2 * rc2; rc6 = rc4 * rc2; rc8 = rc4 * rc4
    rc12 = rc6 * rc6; rc14 = rc8 * rc6
    A = (16.0 * rc - 13.0 * rsw) / (rc14 * d2)
    B = -(15.0 * rc - 13.0 * rsw) / (rc14 * d3)
    C = 1.0 / rc12 + 12.0 * (A * d3 / 3.0 + B * d4 / 4.0)
    return A, B, C
end

function _fswitch_ab_c(p::Int, rsw::Float64, rc::Float64)
    p == 6 && return _fswitch_ab_c6(rsw, rc)
    p == 12 && return _fswitch_ab_c12(rsw, rc)
    d = rc - rsw
    rcp2 = rc^(p + 2)
    A = ((p + 4) * rc - (p + 1) * rsw) / (rcp2 * d^2)
    B = -((p + 3) * rc - (p + 1) * rsw) / (rcp2 * d^3)
    C = rc^(-p) + p * (A * d^3 / 3.0 + B * d^4 / 4.0)
    return A, B, C
end

function build_switched_pair_table(::Type{T}, sigma_pair::AbstractMatrix, epsilon_pair::AbstractMatrix,
                                   rcut_pair::AbstractMatrix, rsw::Real, modifier::Symbol) where {T<:AbstractFloat}
    rswf = Float64(rsw)
    isfinite(rswf) && rswf >= 0.0 ||
        throw(ArgumentError("vdw_switch_distance must be finite and nonnegative; got $(rsw)."))
    sig = Array(sigma_pair); eps = Array(epsilon_pair); rcm = Array(rcut_pair)
    size(sig) == size(eps) == size(rcm) ||
        throw(DimensionMismatch("sigma_pair, epsilon_pair, and rcut_pair must have equal dimensions."))
    nt1, nt2 = size(sig)
    tbl = Matrix{SwitchedPairCoeffs{T}}(undef, nt1, nt2)
    is_fswitch = modifier === :force_switch
    z = zero(T)
    for j in 1:nt2, i in 1:nt1
        s = Float64(sig[i, j]); e = Float64(eps[i, j]); rc = Float64(rcm[i, j])
        if e <= 0.0 || rc <= 0.0
            tbl[i, j] = SwitchedPairCoeffs{T}(z, z, z, z, z, z, z, z, z, z)
            continue
        end
        isfinite(rc) && rc > rswf || throw(ArgumentError(
            "vdw_modifier=:$(modifier) requires rcut > vdw_switch_distance for every active pair; got rcut=$(rc) <= rsw=$(rswf) for pair ($(i), $(j))."))
        s6 = s^6
        c6 = 4.0 * e * s6
        c12 = c6 * s6
        inv_d = 1.0 / (rc - rswf)
        if is_fswitch
            A6, B6, C6 = _fswitch_ab_c6(rswf, rc)
            A12, B12, C12 = _fswitch_ab_c12(rswf, rc)
            tbl[i, j] = SwitchedPairCoeffs{T}(T(c6), T(c12), T(rc * rc), T(inv_d),
                                              T(A6), T(B6), T(C6), T(A12), T(B12), T(C12))
        else
            tbl[i, j] = SwitchedPairCoeffs{T}(T(c6), T(c12), T(rc * rc), T(inv_d),
                                              z, z, z, z, z, z)
        end
    end
    return CuArray(tbl)
end

function pair_matrix_switched_lj(::Type{T}, typeid, sigma_pair, epsilon_pair, rcut_pair,
                                 rsw::Real, modifier::Symbol) where {T<:AbstractFloat}
    mode = modifier === :force_switch ? 1 : 2
    rswT = T(rsw)
    tbl = build_switched_pair_table(T, sigma_pair, epsilon_pair, rcut_pair, rsw, modifier)
    return PairMatrixSwitchedLJ{T,mode}(rswT, rswT * rswT), (typeid, tbl)
end

function UniformSwitchedLJ(::Type{T}, ε::Real, σ::Real, rsw::Real, rc::Real, modifier::Symbol) where {T}
    rswf = Float64(rsw); rcf = Float64(rc)
    isfinite(rswf) && rswf >= 0.0 ||
        throw(ArgumentError("vdw_switch_distance must be finite and nonnegative; got $(rsw)."))
    isfinite(rcf) && rcf > rswf ||
        throw(ArgumentError("vdw_modifier=:$(modifier) requires cutoff > vdw_switch_distance; got cutoff=$(rc) <= rsw=$(rsw)."))
    s6 = Float64(σ)^6
    c6 = 4.0 * Float64(ε) * s6
    c12 = c6 * s6
    if modifier === :force_switch
        A6, B6, C6 = _fswitch_ab_c6(rswf, rcf)
        A12, B12, C12 = _fswitch_ab_c12(rswf, rcf)
        return UniformSwitchedLJ{T,1}(T(c6), T(c12), T(rswf), T(rswf^2), T(rcf^2), T(1.0 / (rcf - rswf)),
                                      T(A6), T(B6), T(C6), T(A12), T(B12), T(C12))
    else
        return UniformSwitchedLJ{T,2}(T(c6), T(c12), T(rswf), T(rswf^2), T(rcf^2), T(1.0 / (rcf - rswf)),
                                      zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    end
end

UniformWCA(ε::T,σ::T) where {T}=UniformWCA{T}(ε,σ,cbrt(T(2))*(σ*σ))
UniformLJ{T}(ε,σ,rc2) where {T}=UniformLJ{T}(ε,σ,rc2,zero(T))
MixedSigmaLJ{T}(ε,rcut_factor) where {T}=MixedSigmaLJ{T}(ε,rcut_factor,zero(T))
PairMatrixLJ()=PairMatrixLJ{false}()
"""Pair energy at the cutoff, 4ε((σ/rc)¹² − (σ/rc)⁶) (potential-shift modifier)."""
@inline function lj_cutoff_energy(σ::T,ε::T,rc::T) where {T}
    rc>zero(T) || return zero(T)
    s2=(σ*σ)/(rc*rc); s6=s2*s2*s2
    return T(4)*ε*(s6*s6-s6)
end
UniformSoftRepulsive(ε::T,σ::T) where {T}=UniformSoftRepulsive{T}(ε,σ,σ*σ)

# Per-atom context hoisted out of the neighbor loop.
@inline pair_context(::Union{UniformLJ,UniformSwitchedLJ,UniformWCA,UniformSoftRepulsive,NoPairs},data,i)=nothing
@inline pair_context(::Union{MixedSigmaLJ,MixedSigmaWCA},data,i)=(@inbounds data[1][i])
@inline pair_context(::Union{PairMatrixLJ,PairMatrixSwitchedLJ,PairMatrixWCA},data,i)=(@inbounds data[1][i])

@inline function _lj_terms(r2::T,σ::T,ε::T) where {T}
    invr2=one(T)/r2; s2=(σ*σ)*invr2; s6=s2*s2*s2; s12=s6*s6
    return T(24)*ε*(T(2)*s12-s6)*invr2, T(4)*ε*(s12-s6)
end

# Returns (inside cutoff, force/r, pair energy).
# Branchless `ifelse` on uniform/mixed-sigma LJ/WCA avoids a warp-divergent control-flow
# barrier inside `PairTraversal.jl`'s 2-neighbor software-pipelined dual-load loop (G <= 4)
# while returning exact `(false, 0, 0)` without division by zero for `r2 == 0` or skin pairs.
@inline pair_eval(::NoPairs,data,ctx,j,r2::T) where {T} = (false,zero(T),zero(T))
@inline function pair_eval(m::UniformLJ{T},data,ctx,j,r2::T) where {T}
    inside=(r2>zero(T)) & (r2<m.rc2)
    f,u=_lj_terms(ifelse(inside,r2,one(T)),m.σ,m.ε)
    return inside,ifelse(inside,f,zero(T)),ifelse(inside,u-m.eshift,zero(T))
end
@inline function pair_eval(m::UniformWCA{T},data,ctx,j,r2::T) where {T}
    inside=(r2>zero(T)) & (r2<m.rc2)
    f,u=_lj_terms(ifelse(inside,r2,one(T)),m.σ,m.ε)
    return inside,ifelse(inside,f,zero(T)),ifelse(inside,u+m.ε,zero(T))
end
@inline function pair_eval(m::UniformSoftRepulsive{T},data,ctx,j,r2::T) where {T}
    inside=(r2>zero(T)) & (r2<m.rc2)
    inside || return false,zero(T),zero(T)
    inv_r=BondedForces._gpu_rsqrt(r2)
    inv_σ=inv(m.σ)
    x=muladd(-(r2*inv_r),inv_σ,one(T))
    return true,(m.ε*inv_σ)*x*inv_r,T(0.5)*m.ε*x*x
end
@inline function pair_eval(m::MixedSigmaLJ{T},data,σi,j,r2::T) where {T}
    σij=T(0.5)*(σi+(@inbounds data[1][j])); rc=m.rcut_factor*σij
    inside=(r2>zero(T)) & (r2<rc*rc)
    f,u=_lj_terms(ifelse(inside,r2,one(T)),σij,m.ε)
    return inside,ifelse(inside,f,zero(T)),ifelse(inside,u-m.eshift,zero(T))
end
@inline function pair_eval(m::MixedSigmaWCA{T},data,σi,j,r2::T) where {T}
    σij=T(0.5)*(σi+(@inbounds data[1][j])); rc=m.rcut_factor*σij # staged: factor, not 2^(1/6)
    inside=(r2>zero(T)) & (r2<rc*rc)
    f,u=_lj_terms(ifelse(inside,r2,one(T)),σij,m.ε)
    return inside,ifelse(inside,f,zero(T)),ifelse(inside,u+m.ε,zero(T))
end
@inline function pair_eval(::PairMatrixLJ{SHIFT},data,ti,j,r2::T) where {SHIFT,T}
    @inbounds begin
        tj=data[1][j]; rc=data[4][ti,tj]
    end
    inside=(r2>zero(T)) & (r2<rc*rc)
    inside || return false,zero(T),zero(T)
    @inbounds begin
        σij=data[2][ti,tj]; εij=data[3][ti,tj]
    end
    f,u=_lj_terms(r2,σij,εij)
    SHIFT && (u-=lj_cutoff_energy(σij,εij,rc))
    return true,f,u
end
@inline function pair_eval(::PairMatrixWCA,data,ti,j,r2::T) where {T}
    @inbounds begin
        tj=data[1][j]; rc=data[4][ti,tj]
    end
    inside=(r2>zero(T)) & (r2<rc*rc)
    inside || return false,zero(T),zero(T)
    @inbounds begin
        σij=data[2][ti,tj]; εij=data[3][ti,tj]
    end
    f,u=_lj_terms(r2,σij,εij)
    return true,f,u+εij
end

@inline function _lj_fswitch_eval(r2::T, c6::T, c12::T, rsw::T, rsw2::T, A6::T, B6::T, C6::T, A12::T, B12::T, C12::T) where {T}
    invr2 = one(T) / r2
    ir6 = invr2 * invr2 * invr2
    f = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * invr2
    u = c12 * (ir6 * ir6 - C12) - c6 * (ir6 - C6)
    if r2 > rsw2
        r = sqrt(r2)
        x = r - rsw
        x2 = x * x; x3 = x2 * x; x4 = x2 * x2
        df = c12 * T(12) * muladd(B12, x3, A12 * x2) - c6 * T(6) * muladd(B6, x3, A6 * x2)
        f -= df / r
        u += c12 * T(12) * muladd(B12 / T(4), x4, (A12 / T(3)) * x3) - c6 * T(6) * muladd(B6 / T(4), x4, (A6 / T(3)) * x3)
    end
    return f, u
end

@inline function _lj_pswitch_eval(r2::T, c6::T, c12::T, rsw::T, rsw2::T, inv_d::T) where {T}
    invr2 = one(T) / r2
    ir6 = invr2 * invr2 * invr2
    f0 = (T(12) * c12 * ir6 - T(6) * c6) * ir6 * invr2
    u0 = (c12 * ir6 - c6) * ir6
    if r2 > rsw2
        r = sqrt(r2)
        t = (r - rsw) * inv_d
        t2 = t * t; t3 = t2 * t
        sw = one(T) + t3 * muladd(t, muladd(T(-6), t, T(15)), T(-10))
        om = one(T) - t
        dsw = T(-30) * t2 * om * om * inv_d
        return sw * f0 - (dsw / r) * u0, sw * u0
    end
    return f0, u0
end

@inline function pair_eval(m::UniformSwitchedLJ{T,1},data,ctx,j,r2::T) where {T}
    inside=(r2>zero(T)) & (r2<m.rc2)
    inside || return false,zero(T),zero(T)
    f,u=_lj_fswitch_eval(r2,m.c6,m.c12,m.rsw,m.rsw2,m.A6,m.B6,m.C6,m.A12,m.B12,m.C12)
    return true,f,u
end
@inline function pair_eval(m::UniformSwitchedLJ{T,2},data,ctx,j,r2::T) where {T}
    inside=(r2>zero(T)) & (r2<m.rc2)
    inside || return false,zero(T),zero(T)
    f,u=_lj_pswitch_eval(r2,m.c6,m.c12,m.rsw,m.rsw2,m.inv_d)
    return true,f,u
end
@inline function _eval_switched_matrix(m::PairMatrixSwitchedLJ{T,MODE}, tbl::AbstractMatrix{SwitchedPairCoeffs{T}},
                                       data, ti, tj, r2::T) where {T,MODE}
    c = @inbounds tbl[ti, tj]
    inside = (r2 > zero(T)) & (r2 < c.rc2)
    inside || return false, zero(T), zero(T)
    if MODE == 1
        f, u = _lj_fswitch_eval(r2, c.c6, c.c12, m.rsw, m.rsw2, c.A6, c.B6, c.C6, c.A12, c.B12, c.C12)
        return true, f, u
    else
        f, u = _lj_pswitch_eval(r2, c.c6, c.c12, m.rsw, m.rsw2, c.inv_d)
        return true, f, u
    end
end
@inline function _eval_switched_matrix(m::PairMatrixSwitchedLJ{T,MODE}, ::AbstractMatrix{T},
                                       data, ti, tj, r2::T) where {T,MODE}
    @inbounds begin
        σij = data[2][ti, tj]; εij = data[3][ti, tj]; rc = data[4][ti, tj]
    end
    rc2 = rc * rc
    inside = (r2 > zero(T)) & (r2 < rc2) & (εij > zero(T)) & (rc > m.rsw)
    inside || return false, zero(T), zero(T)
    sf = Float64(σij); ef = Float64(εij); rcf = Float64(rc); rswf = Float64(m.rsw)
    s2 = sf * sf; s6 = s2 * s2 * s2; c6 = T(4.0 * ef * s6); c12 = T(4.0 * ef * s6 * s6)
    if MODE == 1
        A6, B6, C6 = _fswitch_ab_c6(rswf, rcf)
        A12, B12, C12 = _fswitch_ab_c12(rswf, rcf)
        f, u = _lj_fswitch_eval(r2, c6, c12, m.rsw, m.rsw2,
                                T(A6), T(B6), T(C6), T(A12), T(B12), T(C12))
        return true, f, u
    else
        f, u = _lj_pswitch_eval(r2, c6, c12, m.rsw, m.rsw2, T(1.0 / (rcf - rswf)))
        return true, f, u
    end
end
@inline function pair_eval(m::PairMatrixSwitchedLJ{T,MODE},data,ti,j,r2::T) where {T,MODE}
    tj = @inbounds data[1][j]
    return _eval_switched_matrix(m, data[2], data, ti, tj, r2)
end

# Lennard-Jones (any model above) plus real-space Coulomb (charged systems on the dense list,
# 15 Oct 2026): the cluster backend's Ewald/prolate correction polynomial, so forces and
# energies equal the cluster path's. data = (LJ data..., charges); ctx = (LJ ctx, qᵢ).
# No Coulomb exceptions (excluded pairs run on the cluster backend).
struct ChargedPairs{M<:PairModel,CPL,T} <: PairModel
    lj::M
    coul::CPL
    halfself::T     # ½ C·self coefficient: the self energy −halfself·qᵢ² per particle
end
@inline pair_context(m::ChargedPairs,data,i)=(pair_context(m.lj,data,i),@inbounds data[end][i])
@inline pair_eval(m::ChargedPairs,data,ctx,j,r2)=(qj=@inbounds data[end][j]; _charged_eval(m,data,ctx,j,r2,qj))
# With packed coordinates (x, y, z, w): w is the charge qⱼ (`_pair_cooperative_kernel!`)
@inline pair_eval_w(m::ChargedPairs,data,ctx,j,r2,w)=_charged_eval(m,data,ctx,j,r2,w)
@inline function _charged_eval(m::ChargedPairs,data,ctx,j,r2::T,qj) where {T}
    ins,f,u=pair_eval(m.lj,data,ctx[1],j,r2)
    c=m.coul
    inr=(r2>zero(T)) & (r2<c.rc2)
    if inr
        cq=c.C*ctx[2]*qj
        x=muladd(r2,c.sx,-one(T))
        rinv=CUDA.rsqrt(r2); rinv3=rinv*rinv*rinv
        fc=cq*(rinv3-ClusterPairs.poly_eval(c,c.pf,x))
        uc=cq*(rinv+ClusterPairs.poly_eval(c,c.pe,x)-c.eshift)
        f+=fc; u+=uc
    end
    return ins | inr,f,u
end
# Packed coordinates' 4th component: unused by the uncharged models.
@inline pair_eval_w(m::PairModel,data,ctx,j,r2,w)=pair_eval(m,data,ctx,j,r2)
# Energy added once per particle (Coulomb self term); zero for every other model.
@inline pair_self_energy(m::PairModel,data,i,::Type{T}) where {T}=zero(T)
@inline pair_self_energy(m::ChargedPairs,data,i,::Type{T}) where {T}=
    pair_self_energy(m.lj,data,i,T)+(q=@inbounds data[end][i]; -m.halfself*q*q)

# User-defined short-range pair potential (`SimulationCore.AbstractPairPotential`)
# bridged into the 2D & 3D cooperative warp traversal and fused kernels.
const _PM_ADAPT = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt
struct CustomPairModel{P} <: PairModel
    pot::P
end
_PM_ADAPT.adapt_structure(to, m::CustomPairModel) = CustomPairModel(_PM_ADAPT.adapt(to, m.pot))

@inline pair_context(m::CustomPairModel, data, i) = SC.pair_context(m.pot, data, i)
@inline function pair_eval(m::CustomPairModel, data, ctx, j, r2::T) where {T}
    inside, fr, u = SC.pair_eval(m.pot, data, ctx, j, r2)
    return Bool(inside), T(fr), T(u)
end
@inline pair_self_energy(m::CustomPairModel, data, i, ::Type{T}) where {T} =
    T(SC.pair_self_energy(m.pot, data, i, T))
