# ==============================================================================
#   Iso-Tolerance Cross-Method Electrostatics Auto-Tuner & Cost Model
# ==============================================================================
# Calibrated analytical direct + reciprocal RMS force error estimators and a
# hardware-general, unit-system-invariant GPU cost model across ALL 7 long-range
# electrostatics methods:
#   :c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown
# plus single-knob `method = :auto` selection and `compare_electrostatics_methods`.

const _ALL_ELECTROSTATICS_METHODS = (:c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown)
const _TUNE_METHODS = (:auto, :c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown)
const _BCC_AUTOTUNE_N = (16, 20, 24, 27, 30, 32, 36, 40, 48, 64, 80, 96, 128)

# Universal dimensionless BCC pair-force RMS master curve:
#   Φ_BCC(h / r_c) = pair_force_rms * √(V · r_c)
# calibrated directly against exact `Electrostatics.make_bcc_coulomb_split`
# (`BccSI4Window`, P = 4 C¹ squared-cubic split) across N ∈ 16..80 and rc/h ∈ 1.8..9.6.
const _BCC_PHI_TABLE = NTuple{2,Float64}[
    (0.0625, 3.020e-5),
    (0.0781, 4.411e-5),
    (0.1042, 7.570e-5),
    (0.1389, 1.276e-4),
    (0.2083, 2.620e-4),
    (0.2500, 3.390e-4),
    (0.3125, 4.660e-4),
    (0.3750, 8.580e-4),
    (0.4167, 1.355e-3),
    (0.5000, 4.480e-3),
    (0.5357, 7.030e-3),
]

function _bcc_phi_curve(h_over_rc::Float64)
    t = _BCC_PHI_TABLE
    if h_over_rc <= t[1][1]
        return t[1][2] * (h_over_rc / t[1][1])^1.79
    elseif h_over_rc >= t[end][1]
        return t[end][2] * (h_over_rc / t[end][1])^5.5
    end
    lx = log(h_over_rc)
    @inbounds for i in 1:(length(t) - 1)
        x1, y1 = t[i]; x2, y2 = t[i + 1]
        if x1 <= h_over_rc <= x2
            w = (lx - log(x1)) / (log(x2) - log(x1))
            return exp((1.0 - w) * log(y1) + w * log(y2))
        end
    end
    return t[end][2]
end

function _bcc_rel_error(rc::Float64, mesh::NTuple{3,Int}, box::NTuple{3,Float64},
                        a_chg::Float64; c2_split::Bool=false)
    acc = Base.sum(d -> _bcc_phi_curve((box[d] / Float64(mesh[d])) / rc)^2, 1:3)
    return (c2_split ? 1.848 : 2.2) * sqrt(a_chg / rc) * sqrt(acc / 3.0)
end

@inline _bcc_disp_max_h_over_rc(tol::Float64) =
    clamp(0.45 * 10.0^(-0.21 * (clamp(-log10(tol), 2.0, 6.0) - 3.0)), 0.08, 0.55)

# Predescu et al. (2020) Table 1 C² u-series (b, r0, w0) and exact Eq. (14) BSA bound.
const _USERIES_C2_TABLE = NTuple{3,Float64}[
    (1.62976708826776469, 2.75200266680234223, 1.00780697934380681),
    (1.32070036405934420, 4.39145547116383425, 1.00188914114811980),
    (1.21812525709410644, 5.63552881512711037, 1.00090146156033341),
]

@inline function _useries_bsa_fallback(b::Float64)
    lb = log(b)
    x = (pi * pi) / lb
    return x > 600.0 ? 0.0 : (2.0 / sqrt(cosh(x)))
end

@inline function _useries_force_bsa_fallback(b::Float64)
    lb = log(b)
    return 0.5 * sqrt(1.0 + (2.0 * pi / lb)^2) * _useries_bsa_fallback(b)
end

function _useries_r0_fallback(b::Float64, continuity::Symbol)
    if continuity === :c2
        t = _USERIES_C2_TABLE
        if b >= t[1][1]
            return t[1][2] * (log(t[1][1]) / log(b))
        elseif b <= t[end][1]
            return t[end][2] * (log(t[end][1]) / log(b))
        end
        lb = log(b)
        for i in 1:(length(t) - 1)
            b1, r1, _ = t[i]; b2, r2, _ = t[i + 1]
            if b1 >= b >= b2
                w = (1.0 / lb - 1.0 / log(b1)) / (1.0 / log(b2) - 1.0 / log(b1))
                return (1.0 - w) * r1 + w * r2
            end
        end
        return t[end][2]
    end
    # C¹/C⁰ scaling: at b=2, r0 ≈ 2.662; scales smoothly as ~1.18 / ln(b) + 0.96.
    return 1.18 / log(b) + 0.96
end

function _useries_select_params(rc::Float64, tol_dir::Float64, continuity::Symbol)
    if isdefined(Electrostatics, :useries_for_tolerance)
        sp = Electrostatics.useries_for_tolerance(rc, tol_dir; continuity=continuity)
        return (b=Float64(sp.b), sigma=Float64(sp.sigma), r0=Float64(sp.r0),
                w0=Float64(sp.w0), s0=Float64(sp.s0), continuity=sp.continuity)
    end
    # Solve _useries_force_bsa_fallback(b) <= tol_dir via bisection on b ∈ [1.08, 2.0].
    lo = 1.08; hi = 2.0
    if _useries_force_bsa_fallback(hi) <= tol_dir
        b = continuity === :c2 ? _USERIES_C2_TABLE[1][1] : 2.0
    else
        for _ in 1:48
            mid = 0.5 * (lo + hi)
            _useries_force_bsa_fallback(mid) <= tol_dir ? (lo = mid) : (hi = mid)
        end
        b = lo
    end
    r0 = _useries_r0_fallback(b, continuity)
    return (b=b, sigma=rc / r0, r0=r0, w0=1.0, s0=1.0, continuity=continuity)
end

function _useries_eval_errors(rc::Float64, par, mesh::NTuple{3,Int}, box::NTuple{3,Float64},
                              a_chg::Float64, P::Int, win_sym::Symbol, influence::Symbol)
    h_max = max(box[1] / mesh[1], box[2] / mesh[2], box[3] / mesh[3])
    if isdefined(Electrostatics, :useries_error_estimate) && (win_sym === :bspline || win_sym === :default)
        est = Electrostatics.useries_error_estimate(rc, par.b, par.sigma, h_max, P;
                                                    continuity=par.continuity, influence=influence,
                                                    a_chg=a_chg, s0=par.s0, w0=par.w0)
        return Float64(est.direct), Float64(est.reciprocal), Float64(est.total)
    end
    e_dir = _useries_force_bsa_fallback(par.b)
    alpha_eq = 1.0 / (sqrt(2.0) * par.sigma * par.s0)
    meth_ref = influence === :optimal ? :pppm : :pme
    e_rec_bs = _pme_recip_rel_error(alpha_eq, mesh, box, a_chg, P, meth_ref)
    win_fac = win_sym === :b2 ? 0.62 : (_is_midtown_window(win_sym) ? _midtown_alias_factor(win_sym) : 1.0)
    e_rec = e_rec_bs * win_fac
    return e_dir, e_rec, hypot(e_dir, e_rec)
end

function _useries_k_terms(b::Float64, sigma::Float64, Lmax::Float64, tol::Float64)
    if isdefined(Electrostatics, :useries_num_terms)
        return Int(Electrostatics.useries_num_terms(b, sigma, Lmax, tol))
    end
    # Eq. (33): b^K * sigma >= Lmax * sqrt(2 * log(1/tol)) / pi => K ≈ log_b(Lmax / sigma) + 2
    ratio = max(Lmax / max(sigma, 1e-12), 1.5)
    return clamp(ceil(Int, log(ratio) / log(b)) + 2, 3, 14)
end

# Midtown spline calibrated alias factors & effective orders (aligned with #366
# MidtownWindows.jl exact moment-order theorem & periodic F64 Ewald calibration):
#   quad4 (C² AD, 64 nodes):  ~2.2x better than B-spline P=4 AD
#   quad6 (C² AD, 216 nodes): ~8x better than B-spline P=6 AD
#   midtown_32 (C¹ AD, 32 nodes): exact 2nd order (2.6e-3 @ ah=0.30, 3.6e-3 @ ah=0.40)
#   midtown_32 (C⁰ IK, 32 nodes): exact 4th order (1.3e-4 @ ah=0.30, 3.2e-4 @ ah=0.40)
#   midtown_56 (C¹ AD, 56 nodes): exact 3rd order (5.4e-4 @ ah=0.30, 1.4e-3 @ ah=0.40)
#   midtown_88 (C¹ AD, 88 nodes): exact 4th order (3.6e-5 @ ah=0.30, 9.2e-5 @ ah=0.40)
#   midtown_88 (C⁰ IK, 88 nodes): exact 6th order (5.8e-6 @ ah=0.30, 2.6e-5 @ ah=0.40)
@inline function _midtown_alias_factor(w::Symbol, mode::Symbol=:ad)
    w === :midtown_quad4 && return 0.60
    w === :midtown_quad6 && return 0.18
    w === :midtown_56 && return 0.58
    if w === :midtown_32
        return mode === :ik ? 0.55 : 1.35
    elseif w === :midtown_88
        return mode === :ik ? 0.25 : 0.85
    end
    return 1.0
end

function _midtown_recip_error(w_sym::Symbol, alpha::Float64, K::NTuple{3,Int},
                              box::NTuple{3,Float64}, a_chg::Float64, mode::Symbol)
    P_eff = _midtown_window_order(w_sym)
    afac = _midtown_alias_factor(w_sym, mode)
    base = afac * _pme_recip_rel_error(alpha, K, box, a_chg, P_eff, :pppm)
    if w_sym === :midtown_32 && mode === :ad
        # C¹ AD on 32 nodes has exact 2nd-order asymptotic convergence (re-entrant edge obstruction).
        ah = alpha * max(box[1] / K[1], box[2] / K[2], box[3] / K[3])
        return max(base, 2.6e-3 * (ah / 0.30)^2)
    end
    return base
end

# ------------------------------------------------------------------------------
# Hardware-General GPU Cost Model (All 7 Methods, DualRC & FFT Tier Aware)
# ------------------------------------------------------------------------------

@inline function _stencil_point_count(method::Symbol, window::Symbol, P::Int)
    method === :bcc && return 128
    _is_midtown_window(window) && return _midtown_node_count(window)
    return P * P * P
end

function _analytical_method_cost(N::Int, box::NTuple{3,Float64}, rc::Float64,
                                 mesh::NTuple{3,Int}, P::Int, dispersion::Bool;
                                 method::Symbol=:c2_esp,
                                 window::Symbol=:default,
                                 lj_cutoff::Union{Nothing,Float64}=nothing,
                                 zero_lj_fraction::Float64=0.0,
                                 convolution::Symbol=:fft,
                                 useries_terms::Int=5,
                                 squared_near::Bool=false,
                                 is_ik::Bool=false)
    V = box[1] * box[2] * box[3]
    rho = Float64(N) / V
    a = cbrt(1.0 / max(rho, 1e-30))
    # 1. Direct-space pair work (Newton-3 cluster-padded cutoff sphere + DualRC / QRows discount).
    r_eff = rc + 0.5 * a
    n_pairs = 0.5 * Float64(N) * rho * (4.0 * pi / 3.0) * (r_eff^3)
    ops_pair = dispersion ? (squared_near ? 36.0 : 40.5) : (squared_near ? 25.5 : 30.0)
    direct_cost = n_pairs * ops_pair
    if lj_cutoff !== nothing && lj_cutoff > rc
        r_lj_eff = lj_cutoff + 0.5 * a
        n_pairs_lj = 0.5 * Float64(N) * rho * (4.0 * pi / 3.0) * (r_lj_eff^3)
        f_lj_active = (1.0 - clamp(zero_lj_fraction, 0.0, 0.99))^2
        direct_cost += max(0.0, n_pairs_lj - n_pairs) * (16.0 * f_lj_active)
    end
    # 2. Spread/Gather stencil cost (exact node count N_pts + SMEM occupancy + BCC/Midtown inline bonus).
    mesh_mult = dispersion ? 1.45 : 1.0
    n_pts = _stencil_point_count(method, window, P)
    P_box = method === :bcc ? 4 : (_is_midtown_window(window) ? _midtown_window_order(window) : P)
    smem_cap = dispersion ? Electrostatics._gather_dual_tile_cap_int(Float32, P_box) :
                            Electrostatics._gather_tile_cap_int(Float32, P_box)
    in_smem = (4 <= P_box <= 6) && Electrostatics._smem_mesh_dense(N, mesh[1], mesh[2], mesh[3], P_box, smem_cap)
    smem_bonus = in_smem ? 0.65 : ((4 <= P_box <= 6) ? 0.90 : 2.40)
    win_factor = if method === :bcc
        0.78
    elseif window === :midtown_88
        2.45
    elseif window === :midtown_56
        2.05
    elseif window === :midtown_32
        1.85
    else
        1.0
    end
    sg_cost = Float64(N) * (2.0 * Float64(n_pts)) * smem_bonus * win_factor * mesh_mult
    # 3. 3D FFT / separable convolution cost (CompactFFT / SmallMeshFFT vs BccFFT vs CUFFT).
    M = Float64(mesh[1]) * Float64(mesh[2]) * Float64(mesh[3])
    kmax = maximum(mesh)
    fft_cost = if method === :bcc
        if Electrostatics._bcc_has_custom_fft(mesh)
            M * (5.0 * log2(max(M, 2.0)) + 10.0) * 3.5 * 0.90 * mesh_mult
        else
            M_eff = max(M, 24_000.0)
            M_eff * (5.0 * log2(max(M_eff, 2.0)) + 10.0) * 8.0 * 2.8 * mesh_mult
        end
    elseif convolution === :separable && kmax <= 32
        Float64(useries_terms) * M * Float64(mesh[1] + mesh[2] + mesh[3]) * 3.2 * mesh_mult
    else
        fft_pen = kmax <= 128 ? 3.5 : (kmax <= Electrostatics._COMPACT_FFT_MAX_DIM ? 6.0 : 8.5)
        conv_fac = convolution === :factored ? 1.45 : 1.0
        ik_fac = is_ik ? 2.6 : 1.0
        M * (5.0 * log2(max(M, 2.0)) + 10.0) * fft_pen * conv_fac * ik_fac * mesh_mult
    end
    return direct_cost + sg_cost + fft_cost
end

@inline function _make_tune_cand(method::Symbol, rc::Float64, order::Int, window::Symbol,
                                 mesh::NTuple{3,Int}, box::NTuple{3,Float64};
                                 alpha=nothing, split_shape=nothing, window_shape=nothing,
                                 e_tot::Float64, e_dir::Float64, e_rec::Float64,
                                 cost::Float64, force, disp_force=nothing, disp_param=nothing)
    h_max = max(box[1] / Float64(mesh[1]), box[2] / Float64(mesh[2]), box[3] / Float64(mesh[3]))
    return (method=method, rc=rc, order=order, window=window, mesh=mesh, mesh_spacing=h_max,
            alpha=alpha, split_shape=split_shape, window_shape=window_shape,
            estimated_error=e_tot, direct_error=e_dir, reciprocal_error=e_rec,
            estimated_cost=cost, time_ms=nothing,
            force=force, dispersion_force=disp_force, dispersion_param=disp_param)
end

# ------------------------------------------------------------------------------
# Per-Method Candidate Evaluators (:pme, :pppm, :esp, :c2_esp, :bcc, :useries, :midtown)
# ------------------------------------------------------------------------------

function _eval_pme_pppm_candidate(method::Symbol, rc::Float64, P::Int, tol::Float64,
                                  box::NTuple{3,Float64}, N::Int, a_chg::Float64,
                                  pref::Float64, epsr::Float64, dispersion::Bool,
                                  max_mesh::Int, lj_cutoff::Union{Nothing,Float64},
                                  zero_lj_fraction::Float64)
    (3 <= P <= 12) || throw(ArgumentError("B-spline order must lie in 3..12 for :$(method); got $(P)."))
    cP = _pme_ad_alias_coeff(P)
    opt_scale = method === :pppm ? 0.75 : 1.0
    best_local = nothing
    for f_dir in (0.25, 0.45, 0.65)
        eps_dir = f_dir * tol
        eps_rec = sqrt(max(1.0 - f_dir * f_dir, 1e-6)) * tol
        ratio = max(2.0 * sqrt(a_chg / rc) / eps_dir, 1.0001)
        alpha = sqrt(max(log(ratio), 1.0)) / rc
        rhs = (eps_rec / opt_scale)^2 / (3.0 * alpha * a_chg * cP)
        rhs > 0.0 || continue
        h_req = (2.0 * pi / alpha) * rhs^(1.0 / (2 * P - 2))
        K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_req - 1e-9), P), 3)
        disp_force = nothing; disp_param = nothing
        if dispersion
            beta = Electrostatics.dispersion_beta_from_tolerance(rc, min(tol, 0.5))
            h_disp = pi / (2.6 * beta)
            Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_disp - 1e-9), P), 3)
            K = max.(K, Kd); disp_param = beta
        end
        maximum(K) <= max_mesh || continue
        e_dir = _pme_direct_rel_error(alpha, rc, a_chg)
        e_rec = _pme_recip_rel_error(alpha, K, box, a_chg, P, method)
        e_tot = hypot(e_dir, e_rec)
        if e_tot > tol
            h_tight = 0.92 * minimum(d -> box[d] / Float64(K[d]), 1:3)
            K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_tight - 1e-9), P), 3)
            maximum(K) <= max_mesh || continue
            e_rec = _pme_recip_rel_error(alpha, K, box, a_chg, P, method)
            e_tot = hypot(e_dir, e_rec)
            e_tot <= tol || continue
        end
        force = method === :pme ?
            PME(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc, alpha=alpha, mesh=K, order=P) :
            PPPM(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc, alpha=alpha, mesh=K, order=P)
        if dispersion
            disp_force = DispersionPME(; real_cutoff=rc, beta=disp_param, real_space_tolerance=nothing, mesh=K, order=P)
        end
        cost = _analytical_method_cost(N, box, rc, K, P, dispersion; method=method,
                                       lj_cutoff=lj_cutoff, zero_lj_fraction=zero_lj_fraction)
        cand = _make_tune_cand(method, rc, P, :bspline, K, box; alpha=alpha,
                               e_tot=e_tot, e_dir=e_dir, e_rec=e_rec, cost=cost,
                               force=force, disp_force=disp_force, disp_param=disp_param)
        (best_local === nothing || cand.estimated_cost < best_local.estimated_cost) && (best_local = cand)
    end
    return best_local
end

function _eval_esp_candidate(method::Symbol, rc::Float64, P::Int, tol::Float64,
                             box::NTuple{3,Float64}, N::Int,
                             pref::Float64, epsr::Float64, dispersion::Bool,
                             ::Type{T}, max_mesh::Int, lj_cutoff::Union{Nothing,Float64},
                             zero_lj_fraction::Float64) where {T<:AbstractFloat}
    is_c2 = method === :c2_esp
    (3 <= P <= 16) || throw(ArgumentError("Prolate window order must lie in 3..16 for :$(method); got $(P)."))
    c_split, c_win, u_mesh, c_disp, c_win_d, u_disp_eff = _cached_esp_tune_params(method, P, tol, T, dispersion)
    h_elec = pi * rc / u_mesh
    K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_elec - 1e-9), P), 3)
    disp_force = nothing; disp_param = nothing; c_win_use = c_win
    if dispersion
        h_disp = pi * rc / u_disp_eff
        Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_disp - 1e-9), P), 3)
        K = max.(K, Kd)
        c_win_use = is_c2 ? max(c_win, c_win_d) : c_win
        disp_param = c_disp
    end
    maximum(K) <= max_mesh || return nothing
    e_dir = 0.0; e_rec = tol; e_tot = tol
    c_split_use = c_split
    if is_c2 && 4 <= P <= 10
        inv = Electrostatics.c2_b2_params_for_grid(K, box, rc, P, tol, T; dispersion=false)
        if inv.meets_tol
            c_split_use = inv.c_split
            c_win_use = dispersion ? max(inv.window_shape, c_win_d) : inv.window_shape
            e_dir = inv.est_direct_err; e_rec = inv.est_recip_err; e_tot = inv.est_total_err
        else
            s_rms = sqrt((1.0 / 3.0) * Base.sum(((pi * rc * Float64(K[d]) / box[d]) / u_mesh)^(-2 * P) for d in 1:3))
            e_rec = tol * min(1.0, s_rms); e_tot = e_rec
        end
    else
        s_rms = sqrt((1.0 / 3.0) * Base.sum(((pi * rc * Float64(K[d]) / box[d]) / u_mesh)^(-2 * P) for d in 1:3))
        e_rec = tol * min(1.0, s_rms); e_tot = e_rec
    end
    force = ESP(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc,
                tolerance=nothing, split_shape=c_split_use, window_shape=c_win_use,
                order=P, continuity=is_c2 ? :c2 : :c0, mesh=K)
    if dispersion
        disp_force = DispersionESP(; real_cutoff=rc, tolerance=nothing, split_shape=disp_param,
                                     window_shape=is_c2 ? c_win_use : c_win_d, order=P, mesh=K)
    end
    cost = _analytical_method_cost(N, box, rc, K, P, dispersion; method=method,
                                   lj_cutoff=lj_cutoff, zero_lj_fraction=zero_lj_fraction)
    return _make_tune_cand(method, rc, P, (is_c2 && 4 <= P <= 10 ? :b2 : :default), K, box;
                           split_shape=c_split_use, window_shape=c_win_use,
                           e_tot=e_tot, e_dir=e_dir, e_rec=e_rec, cost=cost,
                           force=force, disp_force=disp_force, disp_param=disp_param)
end

function _bcc_snap_dim(target::Float64, lim::Int)
    for n in _BCC_AUTOTUNE_N
        n <= lim || break
        n >= ceil(Int, target - 1e-9) && return n
    end
    return nothing
end

function _eval_bcc_candidate(rc::Float64, tol::Float64, box::NTuple{3,Float64},
                             N::Int, a_chg::Float64, pref::Float64, epsr::Float64,
                             dispersion::Bool, max_mesh::Int,
                             lj_cutoff::Union{Nothing,Float64}, zero_lj_fraction::Float64)
    lim = min(max_mesh, 128)
    Lmin = min(box[1], box[2], box[3]); Lmax = max(box[1], box[2], box[3])
    aspect = Lmax / Lmin
    mesh_cands = NTuple{3,Int}[]
    if aspect <= 1.45
        for n in _BCC_AUTOTUNE_N
            n <= lim && push!(mesh_cands, (n, n, n))
        end
    else
        for n_max in _BCC_AUTOTUNE_N
            n_max <= lim || break
            h_t = Lmax / Float64(n_max)
            m1 = _bcc_snap_dim(box[1] / h_t, lim)
            m2 = _bcc_snap_dim(box[2] / h_t, lim)
            m3 = _bcc_snap_dim(box[3] / h_t, lim)
            (m1 === nothing || m2 === nothing || m3 === nothing) && continue
            m = (m1, m2, m3)
            m in mesh_cands || push!(mesh_cands, m)
        end
    end
    h_disp_lim = dispersion ? rc * _bcc_disp_max_h_over_rc(tol) : Inf
    c2_split = tol < 1.2e-4
    best_local = nothing
    for K in mesh_cands
        h_max = max(box[1] / K[1], box[2] / K[2], box[3] / K[3])
        h_max <= h_disp_lim || continue
        e_tot = _bcc_rel_error(rc, K, box, a_chg; c2_split=c2_split)
        e_tot <= tol || continue
        sq_near = !c2_split
        cost = _analytical_method_cost(N, box, rc, K, 4, dispersion; method=:bcc,
                                       lj_cutoff=lj_cutoff, zero_lj_fraction=zero_lj_fraction,
                                       squared_near=sq_near)
        force = ESP(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc,
                    tolerance=tol, order=4, continuity=:c2, lattice=:bcc, mesh=K)
        disp_force = dispersion ? DispersionESP(; real_cutoff=rc, tolerance=tol, order=4,
                                                lattice=:bcc, mesh=K) : nothing
        disp_param = dispersion ? Electrostatics.fewest_pswf_c2_dispersion_shape(tol) : nothing
        cand = _make_tune_cand(:bcc, rc, 4, :bcc_si4, K, box;
                               e_tot=e_tot, e_dir=0.0, e_rec=e_tot, cost=cost,
                               force=force, disp_force=disp_force, disp_param=disp_param)
        (best_local === nothing || cand.estimated_cost < best_local.estimated_cost) && (best_local = cand)
    end
    return best_local
end

function _eval_useries_candidate(rc::Float64, P::Int, tol::Float64, box::NTuple{3,Float64},
                                 N::Int, a_chg::Float64, pref::Float64, epsr::Float64,
                                 dispersion::Bool, max_mesh::Int,
                                 lj_cutoff::Union{Nothing,Float64}, zero_lj_fraction::Float64)
    (3 <= P <= 10) || throw(ArgumentError("u-series window order must lie in 3..10; got $(P)."))
    Lmax = max(box[1], box[2], box[3])
    best_local = nothing
    conts = tol >= 8e-4 ? (:c1, :c2) : (:c2,)
    win_opts = (4 <= P <= 8) ? (:bspline, :b2) : (:bspline,)
    for cont in conts
        par = _useries_select_params(rc, 0.45 * tol, cont)
        alpha_eq = 1.0 / (sqrt(2.0) * par.sigma * par.s0)
        cP = _pme_ad_alias_coeff(P)
        k_terms = _useries_k_terms(par.b, par.sigma, Lmax, min(tol * 1e-2, 1e-8))
        for win_sym in win_opts
            win_fac = win_sym === :b2 ? 0.62 : 1.0
            for (conv, infl) in ((:fft, :optimal), (:factored, :deconvolution), (:separable, :deconvolution))
                opt_scale = infl === :optimal ? 0.75 : 1.0
                eps_rec_t = sqrt(max(tol * tol - _useries_force_bsa_fallback(par.b)^2, 0.25 * tol * tol))
                rhs = (eps_rec_t / (opt_scale * win_fac))^2 / (3.0 * alpha_eq * a_chg * cP)
                rhs > 0.0 || continue
                h_req = (2.0 * pi / alpha_eq) * rhs^(1.0 / (2 * P - 2))
                K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_req - 1e-9), P), 3)
                if dispersion
                    h_disp = 0.85 * par.sigma
                    Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_disp - 1e-9), P), 3)
                    K = max.(K, Kd)
                end
                maximum(K) <= max_mesh || continue
                (conv === :separable && maximum(K) > 32) && continue
                e_dir, e_rec, e_tot = _useries_eval_errors(rc, par, K, box, a_chg, P, win_sym, infl)
                if e_tot > tol
                    h_tight = 0.90 * minimum(d -> box[d] / Float64(K[d]), 1:3)
                    K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_tight - 1e-9), P), 3)
                    maximum(K) <= max_mesh || continue
                    (conv === :separable && maximum(K) > 32) && continue
                    e_dir, e_rec, e_tot = _useries_eval_errors(rc, par, K, box, a_chg, P, win_sym, infl)
                    e_tot <= tol || continue
                end
                cost = _analytical_method_cost(N, box, rc, K, P, dispersion; method=:useries,
                                               window=win_sym, lj_cutoff=lj_cutoff,
                                               zero_lj_fraction=zero_lj_fraction,
                                               convolution=conv, useries_terms=k_terms)
                force = USeries(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc,
                                tolerance=tol, base=par.b, continuity=cont, order=P, window=win_sym,
                                influence=infl, convolution=conv, mesh=K)
                disp_force = dispersion ? DispersionUSeries(; real_cutoff=rc, tolerance=tol, base=par.b,
                                                            continuity=cont, order=P, window=win_sym,
                                                            influence=infl, mesh=K) : nothing
                cand = _make_tune_cand(:useries, rc, P, win_sym, K, box;
                                       alpha=alpha_eq, split_shape=par.b,
                                       e_tot=e_tot, e_dir=e_dir, e_rec=e_rec, cost=cost,
                                       force=force, disp_force=disp_force,
                                       disp_param=dispersion ? par.b : nothing)
                (best_local === nothing || cand.estimated_cost < best_local.estimated_cost) && (best_local = cand)
            end
        end
    end
    return best_local
end

function _eval_midtown_candidate(rc::Float64, P_filter::Union{Nothing,Int}, tol::Float64,
                                 box::NTuple{3,Float64}, N::Int, a_chg::Float64,
                                 pref::Float64, epsr::Float64, dispersion::Bool,
                                 max_mesh::Int, lj_cutoff::Union{Nothing,Float64},
                                 zero_lj_fraction::Float64)
    variants = P_filter === nothing ? (:midtown_32, :midtown_56, :midtown_88, :midtown_quad4, :midtown_quad6) :
               (P_filter == 4 ? (:midtown_32, :midtown_56, :midtown_quad4) :
                (P_filter == 6 ? (:midtown_88, :midtown_quad6) : return nothing))
    best_local = nothing
    for w_sym in variants
        P_eff = _midtown_window_order(w_sym)
        cP = _pme_ad_alias_coeff(P_eff)
        modes = (w_sym === :midtown_32 || w_sym === :midtown_88) ? (:ad, :ik) : (:ad,)
        # Try Gaussian PPPM + Midtown (AD and IK for 32/88) AND C²-ESP + Midtown; keep lowest cost.
        for mode in modes
            afac = _midtown_alias_factor(w_sym, mode)
            for f_dir in (0.30, 0.55)
                eps_dir = f_dir * tol
                eps_rec = sqrt(max(1.0 - f_dir * f_dir, 1e-6)) * tol
                ratio = max(2.0 * sqrt(a_chg / rc) / eps_dir, 1.0001)
                alpha = sqrt(max(log(ratio), 1.0)) / rc
                rhs = (eps_rec / (0.75 * afac))^2 / (3.0 * alpha * a_chg * cP)
                rhs > 0.0 || continue
                h_req = (2.0 * pi / alpha) * rhs^(1.0 / (2 * P_eff - 2))
                if w_sym === :midtown_32 && mode === :ad
                    h_req = min(h_req, (0.30 / alpha) * sqrt(eps_rec / 2.6e-3))
                end
                K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_req - 1e-9), P_eff), 3)
                disp_force = nothing; disp_param = nothing
                if dispersion
                    beta = Electrostatics.dispersion_beta_from_tolerance(rc, min(tol, 0.5))
                    Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / (pi / (2.6 * beta)) - 1e-9), P_eff), 3)
                    K = max.(K, Kd); disp_param = beta
                end
                maximum(K) <= max_mesh || continue
                e_dir = _pme_direct_rel_error(alpha, rc, a_chg)
                e_rec = _midtown_recip_error(w_sym, alpha, K, box, a_chg, mode)
                e_tot = hypot(e_dir, e_rec)
                if e_tot > tol
                    h_tight = 0.92 * minimum(d -> box[d] / Float64(K[d]), 1:3)
                    K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_tight - 1e-9), P_eff), 3)
                    maximum(K) <= max_mesh || continue
                    e_rec = _midtown_recip_error(w_sym, alpha, K, box, a_chg, mode)
                    e_tot = hypot(e_dir, e_rec)
                    e_tot <= tol || continue
                end
                cost = _analytical_method_cost(N, box, rc, K, P_eff, dispersion; method=:midtown,
                                               window=w_sym, lj_cutoff=lj_cutoff,
                                               zero_lj_fraction=zero_lj_fraction, is_ik=(mode === :ik))
                force = PPPM(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc,
                             alpha=alpha, mesh=K, order=P_eff, window=w_sym, differentiation=mode)
                disp_force = dispersion ? DispersionPME(; real_cutoff=rc, beta=disp_param,
                                                        real_space_tolerance=nothing, mesh=K, order=P_eff) : nothing
                cand = _make_tune_cand(:midtown, rc, P_eff, w_sym, K, box; alpha=alpha,
                                       e_tot=e_tot, e_dir=e_dir, e_rec=e_rec, cost=cost,
                                       force=force, disp_force=disp_force, disp_param=disp_param)
                (best_local === nothing || cand.estimated_cost < best_local.estimated_cost) && (best_local = cand)
            end
        end
        # Also evaluate compact C² fewest-PSWF split + AD Midtown window (skip C¹ 32-node when tol < 1e-3).
        # Respect true AD moment order (CubeS-56 C¹ = 3rd order, CubeS-88 C¹ = 4th order) and never
        # under-resolve below the prolate split Nyquist band-limit u_Nyq >= c_s * s_req (s_req >= 1.20).
        (w_sym === :midtown_32 && tol < 1e-3) && continue
        c_s = Electrostatics.fewest_pswf_c2_coulomb_shape(tol)
        P_ad = w_sym === :midtown_56 ? 3 : (w_sym === :midtown_88 ? 4 : P_eff)
        s_base = Electrostatics._si_s_star(max(P_ad, 4), tol)
        s_mult = w_sym === :midtown_56 ? 1.35 : (w_sym === :midtown_88 ? 1.12 : (w_sym === :midtown_quad6 ? 1.15 : 1.10))
        s_req = max(1.20, s_base * s_mult)
        h_c2 = pi * rc / (c_s * s_req)
        K2 = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_c2 - 1e-9), P_eff), 3)
        disp_force2 = nothing; disp_param2 = nothing
        if dispersion
            c_d = Electrostatics.fewest_pswf_c2_dispersion_shape(tol)
            Kd2 = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / (pi * rc / (c_d * s_req)) - 1e-9), P_eff), 3)
            K2 = max.(K2, Kd2); disp_param2 = c_d
        end
        if maximum(K2) <= max_mesh
            s_rms = sqrt((1.0 / 3.0) * Base.sum(((pi * rc * Float64(K2[d]) / box[d]) / (c_s * s_req))^(-2 * P_ad) for d in 1:3))
            e_rec2 = tol * min(1.0, s_rms)
            cost2 = _analytical_method_cost(N, box, rc, K2, P_eff, dispersion; method=:midtown,
                                            window=w_sym, lj_cutoff=lj_cutoff,
                                            zero_lj_fraction=zero_lj_fraction)
            force2 = ESP(; coulomb_prefactor=pref, relative_permittivity=epsr, real_cutoff=rc,
                         tolerance=tol, split_shape=c_s, order=P_eff, continuity=:c2,
                         kernel=:b2, window=w_sym, mesh=K2)
            disp_force2 = dispersion ? DispersionESP(; real_cutoff=rc, tolerance=tol,
                                                     split_shape=disp_param2, order=P_eff, mesh=K2) : nothing
            cand2 = _make_tune_cand(:midtown, rc, P_eff, w_sym, K2, box; split_shape=c_s,
                                    e_tot=e_rec2, e_dir=0.0, e_rec=e_rec2, cost=cost2,
                                    force=force2, disp_force=disp_force2, disp_param=disp_param2)
            (best_local === nothing || cand2.estimated_cost < best_local.estimated_cost) && (best_local = cand2)
        end
    end
    return best_local
end

function _default_orders_for_method(method::Symbol, tol::Float64, dispersion::Bool)
    if method === :c2_esp
        P0 = c2_esp_order_for_tolerance(tol)
        return (tol >= 4e-4 && P0 == 5) ? (4, 5) : ((dispersion && P0 < 10) ? (P0, P0 + 1) : (P0,))
    end
    method === :esp && return (esp_order_for_tolerance(tol),)
    method === :pppm && return (5,)
    (method === :pme || method === :bcc) && return (4,)
    method === :useries && return tol <= 1e-4 ? (4, 5, 6) : (4, 5)
    method === :midtown && return (4, 6)
    throw(ArgumentError("Unsupported method :$(method)."))
end

function _sweep_single_method(method::Symbol, rcs::Vector{Float64}, order_arg, tol::Float64,
                              box::NTuple{3,Float64}, N::Int, a_chg::Float64,
                              pref::Float64, epsr::Float64, dispersion::Bool,
                              ::Type{T}, max_mesh::Int,
                              lj_cutoff::Union{Nothing,Float64},
                              zero_lj_fraction::Float64) where {T<:AbstractFloat}
    Lmin = min(box[1], box[2], box[3])
    cands = NamedTuple[]
    valid_rcs = Float64[rc for rc in rcs if isfinite(rc) && rc > 0.0 && 2.0 * rc < Lmin]
    if method === :bcc
        for rc in valid_rcs
            c = _eval_bcc_candidate(rc, tol, box, N, a_chg, pref, epsr, dispersion, max_mesh, lj_cutoff, zero_lj_fraction)
            c === nothing || push!(cands, c)
        end
        return cands
    elseif method === :midtown
        p_list = order_arg === nothing ? (nothing,) : (order_arg isa Integer ? (Int(order_arg),) : Tuple(Int.(collect(order_arg))))
        for rc in valid_rcs, pf in p_list
            c = _eval_midtown_candidate(rc, pf, tol, box, N, a_chg, pref, epsr, dispersion, max_mesh, lj_cutoff, zero_lj_fraction)
            c === nothing || push!(cands, c)
        end
        return cands
    end
    orders = order_arg === nothing ? _default_orders_for_method(method, tol, dispersion) :
             (order_arg isa Integer ? (Int(order_arg),) : Tuple(Int.(collect(order_arg))))
    isempty(orders) && throw(ArgumentError("order must contain at least one assignment order."))
    for rc in valid_rcs, P in orders
        c = if method === :pme || method === :pppm
            _eval_pme_pppm_candidate(method, rc, P, tol, box, N, a_chg, pref, epsr, dispersion, max_mesh, lj_cutoff, zero_lj_fraction)
        elseif method === :c2_esp || method === :esp
            _eval_esp_candidate(method, rc, P, tol, box, N, pref, epsr, dispersion, T, max_mesh, lj_cutoff, zero_lj_fraction)
        else
            _eval_useries_candidate(rc, P, tol, box, N, a_chg, pref, epsr, dispersion, max_mesh, lj_cutoff, zero_lj_fraction)
        end
        c === nothing || push!(cands, c)
    end
    return cands
end

"""
    compare_electrostatics_methods(box, N, charges; methods=_ALL_ELECTROSTATICS_METHODS,
                                   rc_candidates=(0.75, 0.85, 0.90, 1.00, 1.10, 1.20),
                                   tol=5e-4, dispersion=false, ...) -> Vector{NamedTuple}

Evaluate and rank all requested long-range electrostatics methods at the single
iso-tolerance target `tol`, returning one summary row per method sorted by live GPU
`time_ms` (when `state !== nothing && CUDA.functional()`) or analytical `estimated_cost`.
"""
function compare_electrostatics_methods(box, N::Integer, charges;
                                        methods=_ALL_ELECTROSTATICS_METHODS,
                                        rc_candidates=(0.75, 0.85, 0.90, 1.00, 1.10, 1.20),
                                        tol::Real=5e-4, dispersion::Bool=false,
                                        coulomb_prefactor::Real=1.0, relative_permittivity::Real=1.0,
                                        precision::Type{<:AbstractFloat}=Float32, max_mesh::Integer=512,
                                        lj_cutoff::Union{Nothing,Real}=nothing, zero_lj_fraction::Real=0.0,
                                        state::Union{Nothing,SimulationState}=nothing, benchmark_reps::Integer=7)
    rows = NamedTuple[]
    for m in methods
        msym = Symbol(m)
        msym in _ALL_ELECTROSTATICS_METHODS ||
            throw(ArgumentError("Unsupported method :$(msym) in compare_electrostatics_methods."))
        try
            r = tune_pme_parameters(box, N, charges; rc_candidates, tol, method=msym, dispersion,
                                    coulomb_prefactor, relative_permittivity, precision, max_mesh,
                                    lj_cutoff, zero_lj_fraction, state, benchmark_reps)
            push!(rows, (method=msym, feasible=true, rc=r.rc, order=r.order, window=r.window,
                         mesh=r.mesh, mesh_spacing=r.mesh_spacing, estimated_error=r.estimated_error,
                         direct_error=r.direct_error, reciprocal_error=r.reciprocal_error,
                         estimated_cost=r.estimated_cost, time_ms=r.time_ms,
                         force=r.force, dispersion_force=r.dispersion_force))
        catch err
            err isa ArgumentError || rethrow()
            push!(rows, (method=msym, feasible=false, rc=NaN, order=0, window=:none, mesh=(0, 0, 0),
                         mesh_spacing=NaN, estimated_error=Inf, direct_error=Inf, reciprocal_error=Inf,
                         estimated_cost=Inf, time_ms=nothing, force=nothing, dispersion_force=nothing))
        end
    end
    sort!(rows; by=r -> r.feasible ? (r.time_ms === nothing ? r.estimated_cost : r.time_ms) : Inf)
    return rows
end
