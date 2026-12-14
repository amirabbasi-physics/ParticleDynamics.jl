# =========================
#   Hardware-General Physics-Grounded Auto-Tuning Utilities
# =========================
# Unit-system agnostic, zero-SKU-hardcoding setup optimizers for neighbor-list
# Verlet buffers (Páll & Hess 2013) and joint direct/reciprocal electrostatics
# & lattice-dispersion parameters (`C²-ESP`, `ESP`, `PME`, `PPPM`).

# -------------------------
# Páll & Hess (2013) Gaussian pair-displacement Verlet buffer calculator
# -------------------------

# Exact standard normal survival integral:
#   I₂(z) = ∫_z^∞ (t − z) Φ̄(t) dt = ½ [(1 + z²) Φ̄(z) − z φ(z)]
#         = (e^{−z²/2} / (2√(2π))) ∫_0^∞ t² e^{−z t − t²/2} dt.
# Evaluated in log-space for z > 4 via 48-point Gauss-Legendre quadrature over
# strictly positive integrands to eliminate catastrophic cancellation up to z = 35.
const _GL48_X, _GL48_W = Electrostatics.gauss_legendre(48; a=0.0, b=1.0)

function _log_gaussian_i2(z::Float64)
    if z <= 4.0
        phi = exp(-0.5 * z * z) / sqrt(2.0 * pi)
        surv = 0.5 * Electrostatics._host_erfc(z / sqrt(2.0))
        val = 0.5 * ((1.0 + z * z) * surv - z * phi)
        return log(max(val, 1e-300))
    end
    # Change of variables t = s / z on s ∈ [0, 36]: e^{−36} < 2.4e-16
    smax = 36.0
    inv_z = 1.0 / z
    inv_2z2 = 0.5 * inv_z * inv_z
    acc = 0.0
    @inbounds for k in eachindex(_GL48_X)
        s = smax * _GL48_X[k]
        acc += _GL48_W[k] * (s * s) * exp(-s - s * s * inv_2z2)
    end
    integral = smax * acc * (inv_z * inv_z * inv_z)
    return -0.5 * z * z - log(2.0 * sqrt(2.0 * pi)) + log(max(integral, 1e-300))
end

# Dimensionless dense-fluid cutoff-shell neighbor factor C_shell(d) = ½ ρ* S_d (r_c*)^{d−1}
# (ρ* = 0.85, r_c* = 2.8) times conservative dimensionless gradient scale G* = 10.0.
function _verlet_shell_prefactor(ndim::Int)
    sd = ndim == 1 ? 2.0 : (ndim == 2 ? 2.0 * pi : 4.0 * pi)
    rho_star = 0.85
    rc_star = 2.8
    g_star = 10.0
    return sqrt(2.0) * 0.5 * rho_star * sd * (rc_star^(ndim - 1)) * g_star
end

function _solve_verlet_z(tol::Float64, pref::Float64)
    # Solve pref * I₂(z) = tol with z ≥ 1.0 (strictly positive safe floor).
    target_log = log(tol) - log(pref)
    _log_gaussian_i2(1.0) <= target_log && return 1.0
    lo = 1.0
    hi = 8.0
    while _log_gaussian_i2(hi) > target_log && hi < 35.0
        lo = hi
        hi = min(hi * 1.5, 35.0)
    end
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if _log_gaussian_i2(mid) > target_log
            lo = mid
        else
            hi = mid
        end
        hi - lo < 1e-12 * max(1.0, hi) && break
    end
    return 0.5 * (lo + hi)
end

# Exact Ornstein-Uhlenbeck velocity-autocorrelation crossover factor:
#   phi_OU(u) = 2 (u - 1 + exp(-u)) / u^2   with u = Δt / tau_v.
# Smoothly bridges ballistic motion (phi_OU -> 1 as u -> 0) and diffusive caging
# (phi_OU -> 2/u => sigma_1D ~ sqrt(2 D Δt) with D = (kT/m)*tau_v as u -> ∞).
@inline function _ou_cage_factor(u::Float64)
    u <= 0.0 && return 1.0
    if u < 1e-2
        return muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, -1.0 / 2520.0, 1.0 / 360.0), -1.0 / 60.0), 1.0 / 12.0), -1.0 / 3.0), 1.0)
    end
    return 2.0 * (u + expm1(-u)) / (u * u)
end

# First-principles Enskog dense-fluid velocity autocorrelation time tau_v in caller's units
# (unit-system invariant across nm, Å, and reduced LJ units), scaled by a conservative 1.5x
# cage-persistence factor so diffusive crossover never underestimates Páll-Hess drift.
function _estimate_tau_v(kT::Float64, mass::Float64, ndim::Int,
                         density::Union{Nothing,Float64},
                         max_sigma::Union{Nothing,Float64})
    if density === nothing
        max_sigma === nothing && throw(ArgumentError("tau_v=:auto requires max_sigma or density."))
        sig = max_sigma; rho = 0.85 / (sig^ndim)
    else
        rho = density; sig = max_sigma === nothing ? (0.85 / rho)^(1.0 / ndim) : max_sigma
    end
    vth = sqrt(kT / mass)
    tau_enskog = if ndim == 3
        eta = clamp((pi / 6.0) * rho * sig^3, 1e-6, 0.50)
        g_sig = (1.0 - 0.5 * eta) / ((1.0 - eta)^3)
        1.5 / ((4.0 / sqrt(pi)) * rho * (sig * sig) * g_sig * vth)
    elseif ndim == 2
        eta = clamp((pi / 4.0) * rho * sig^2, 1e-6, 0.60)
        g_sig = (1.0 - (7.0 / 16.0) * eta) / ((1.0 - eta)^2)
        1.0 / (sqrt(pi) * rho * sig * g_sig * vth)
    else
        eta = clamp(rho * sig, 1e-6, 0.70)
        0.5 / ((2.0 / sqrt(pi)) * rho * (1.0 / (1.0 - eta)) * vth)
    end
    return 1.5 * tau_enskog
end

@inline function _resolve_tau_v(tau_v::Union{Nothing,Symbol,Real}, kT::Float64, mass::Float64,
                                ndim::Int, density::Union{Nothing,Float64},
                                max_sigma::Union{Nothing,Float64})
    if tau_v === nothing
        density === nothing && return nothing
        return _estimate_tau_v(kT, mass, ndim, density, max_sigma)
    elseif tau_v === :auto
        return _estimate_tau_v(kT, mass, ndim, density, max_sigma)
    elseif tau_v isa Symbol
        throw(ArgumentError("Unsupported tau_v symbol :$(tau_v). Use :auto, nothing, or a positive Real."))
    else
        tv = Float64(tau_v)
        (isfinite(tv) && tv > 0.0) || throw(ArgumentError("tau_v must be finite and positive; got $(tau_v)."))
        return tv
    end
end

# Single-atom translational 1D std + bounded holonomic libration 1D std over interval Δt.
@inline function _species_disp_stats(kT::Float64, T::Float64, atom_mass::Float64,
                                     group_mass::Float64, r_lib::Float64, ndim::Int,
                                     tau_v::Union{Nothing,Float64})
    cage = tau_v === nothing ? 1.0 : sqrt(_ou_cage_factor(T / tau_v))
    sig_com = sqrt(kT / group_mass) * T * cage
    if r_lib <= 0.0
        return sig_com, 0.0, cage
    end
    inv_m_rot = group_mass > atom_mass ? (1.0 / atom_mass - 1.0 / group_mass) : (1.0 / atom_mass)
    sig_rot_bal = sqrt(kT * inv_m_rot) * T
    sig_rot_max = sqrt(2.0 / Float64(ndim)) * r_lib
    u2 = (sig_rot_bal / sig_rot_max)^2
    sig_rot = sig_rot_max * sqrt(-expm1(-u2))
    return sig_com, sig_rot, cage
end

function _pair_species_skin(kT::Float64, T::Float64, tol::Float64,
                            max_sigma::Union{Nothing,Float64}, ndim::Int,
                            m_a::Float64, mg_a::Float64, r_a::Float64, tv_a::Union{Nothing,Float64},
                            m_b::Float64, mg_b::Float64, r_b::Float64, tv_b::Union{Nothing,Float64})
    scom_a, srot_a, cage_a = _species_disp_stats(kT, T, m_a, mg_a, r_a, ndim, tv_a)
    scom_b, srot_b, cage_b = _species_disp_stats(kT, T, m_b, mg_b, r_b, ndim, tv_b)
    sig_com_pair = hypot(scom_a, scom_b)
    sig_rot_pair = hypot(srot_a, srot_b)
    sig_pair = hypot(sig_com_pair, sig_rot_pair)
    eta = max_sigma === nothing ? 1.0 : (sig_pair / max_sigma)
    z = _solve_verlet_z(tol, _verlet_shell_prefactor(ndim) * eta)
    skin_gauss = z * sig_pair
    if r_a <= 0.0 && r_b <= 0.0
        return skin_gauss, sig_pair, z, 0.5 * (cage_a + cage_b), 0.0
    end
    eta_com = max_sigma === nothing ? 1.0 : (max(sig_com_pair, 1e-30) / max_sigma)
    z_com = _solve_verlet_z(tol, _verlet_shell_prefactor(ndim) * eta_com)
    hard_lib = 2.0 * (r_a + r_b)
    skin_env = z_com * sig_com_pair + hard_lib
    if skin_env < skin_gauss
        return skin_env, sig_pair, z_com, 0.5 * (cage_a + cage_b), hard_lib
    end
    return skin_gauss, sig_pair, z, 0.5 * (cage_a + cage_b), max(0.0, skin_gauss - z_com * sig_com_pair)
end

function _normalize_constrained_groups(groups)
    out = NTuple{3,Float64}[]
    for g in groups
        if g isa NamedTuple
            am = Float64(g.atom_mass)
            gm = Float64(g.group_mass)
            rl = Float64(g.libration_radius)
        elseif g isa Tuple && length(g) == 3
            am, gm, rl = Float64(g[1]), Float64(g[2]), Float64(g[3])
        else
            throw(ArgumentError("Each constrained_groups entry must be (atom_mass, group_mass, libration_radius); got $(typeof(g))."))
        end
        (isfinite(am) && am > 0.0) || throw(ArgumentError("constrained_groups atom_mass must be finite and positive; got $(am)."))
        (isfinite(gm) && gm >= am) || throw(ArgumentError("constrained_groups group_mass ($(gm)) must be >= atom_mass ($(am))."))
        (isfinite(rl) && rl >= 0.0) || throw(ArgumentError("constrained_groups libration_radius must be finite and >= 0; got $(rl)."))
        push!(out, (am, gm, rl))
    end
    isempty(out) && throw(ArgumentError("constrained_groups must not be empty when supplied."))
    return out
end

function _verlet_skin_core(kT::Float64, dt::Float64, min_mass::Float64,
                           nstlist::Int, tol::Float64,
                           max_sigma::Union{Nothing,Float64}, ndim::Int;
                           tau_v::Union{Nothing,Symbol,Real}=nothing,
                           density::Union{Nothing,Float64}=nothing,
                           group_mass::Union{Nothing,Float64}=nothing,
                           libration_radius::Union{Nothing,Float64}=nothing,
                           constrained_groups=nothing)
    T = dt * Float64(nstlist)
    if constrained_groups === nothing
        mg = group_mass === nothing ? min_mass : group_mass
        rl = libration_radius === nothing ? 0.0 : libration_radius
        tv = _resolve_tau_v(tau_v, kT, mg, ndim, density, max_sigma)
        skin, sig_pair, z, cage, lib = _pair_species_skin(
            kT, T, tol, max_sigma, ndim,
            min_mass, mg, rl, tv,
            min_mass, mg, rl, tv)
        return skin, sig_pair, z, tv, cage, lib
    end
    specs = _normalize_constrained_groups(constrained_groups)
    tvs = Union{Nothing,Float64}[_resolve_tau_v(tau_v, kT, s[2], ndim, density, max_sigma) for s in specs]
    best = (-1.0, 0.0, 1.0, tvs[1], 1.0, 0.0)
    ng = length(specs)
    @inbounds for a in 1:ng
        ma, mga, ra = specs[a]; tva = tvs[a]
        for b in a:ng
            mb, mgb, rb = specs[b]; tvb = tvs[b]
            sk, sp, z, cg, lb = _pair_species_skin(kT, T, tol, max_sigma, ndim, ma, mga, ra, tva, mb, mgb, rb, tvb)
            if sk > best[1]
                tv_rep = (tva === nothing || tvb === nothing) ? nothing : 0.5 * (tva + tvb)
                best = (sk, sp, z, tv_rep, cg, lb)
            end
        end
    end
    return best
end

@inline function _opt_real_gt(name::String, x::Union{Nothing,Real}, lo::Float64, strict::Bool)
    x === nothing && return nothing
    v = Float64(x)
    ok = isfinite(v) && (strict ? v > lo : v >= lo)
    ok || throw(ArgumentError("$(name) must be finite and $(strict ? ">" : ">=") $(lo); got $(x)."))
    return v
end

"""
    verlet_buffer_skin(; kT, dt, min_mass, nstlist, tol=5e-3, max_sigma=nothing,
                         ndim=3, nstprune=nothing, tau_v=nothing, density=nothing,
                         group_mass=nothing, libration_radius=nothing,
                         constrained_groups=nothing, details=false) -> Float64

Compute the minimal safe neighbor-list Verlet buffer `skin` for a rebuild interval
`nstlist` steps using the Páll & Hess (2013) Gaussian pair-displacement drift bound
for target dimensionless energy-drift tolerance `tol`, with general physics extensions:

1. **Diffusive cage crossover (`tau_v` / `density`):** When velocity autocorrelation time
   `tau_v` (a positive `Real` or `:auto` via first-principles Enskog collision rate from
   `density` / `max_sigma`) is supplied, single-particle translational RMS follows the exact
   Ornstein–Uhlenbeck crossover `σ_1D(Δt) = √(kT/M) · Δt · √(2(u - 1 + e^-u)/u²)` (`u = Δt/τ_v`),
   smoothly bridging short-time ballistic motion and long-time diffusive caging (`√(2 D Δt)`)
   for any unconstrained liquid, melt, solid, alloy, or reactive system.
2. **Holonomically constrained groups (`group_mass`, `libration_radius`, `constrained_groups`):**
   For any holonomically constrained molecule or cluster (water, `CH_n`/`NH_n`/`OH`, rigid
   organics, etc.), translational drift scales with the constrained group's COM mass `group_mass`
   while internal motion is bounded by the atom's distance `libration_radius` to the group COM
   (capped by both the smooth spherical saturation `√(2/d) R_lib` and the deterministic hard
   envelope `2 (R_a + R_b)`), reducing `skin` and `prune_buffer` by 25–40% at identical drift.

Fully unit-system agnostic: scaling lengths by `λ`, energies by `α`, and masses by `β`
scales `skin` by `λ` identically across nm, Å, and reduced Lennard-Jones units.

Set `details=true` to return a `NamedTuple`
`(skin, prune_buffer, nstprune, sigma_pair, z_factor, tau_v, cage_factor, libration_margin)`.
"""
function verlet_buffer_skin(; kT::Real,
                            dt::Real,
                            min_mass::Real,
                            nstlist::Integer,
                            tol::Real=5e-3,
                            max_sigma::Union{Nothing,Real}=nothing,
                            ndim::Integer=3,
                            nstprune::Union{Nothing,Integer}=nothing,
                            tau_v::Union{Nothing,Symbol,Real}=nothing,
                            density::Union{Nothing,Real}=nothing,
                            group_mass::Union{Nothing,Real}=nothing,
                            libration_radius::Union{Nothing,Real}=nothing,
                            constrained_groups=nothing,
                            details::Bool=false)
    kTf = Float64(kT); dtf = Float64(dt); mf = Float64(min_mass)
    nl = Int(nstlist); tolf = Float64(tol); d = Int(ndim)
    (isfinite(kTf) && kTf > 0.0) || throw(ArgumentError("kT must be finite and positive; got $(kT)."))
    (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and positive; got $(dt)."))
    (isfinite(mf) && mf > 0.0) || throw(ArgumentError("min_mass must be finite and positive; got $(min_mass)."))
    nl >= 1 || throw(ArgumentError("nstlist must be at least 1; got $(nstlist)."))
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    d in (1, 2, 3) || throw(ArgumentError("ndim must be 1, 2, or 3; got $(ndim)."))
    ms = _opt_real_gt("max_sigma", max_sigma, 0.0, true)
    dens = _opt_real_gt("density", density, 0.0, true)
    gm = _opt_real_gt("group_mass", group_mass, mf, false)
    rl = _opt_real_gt("libration_radius", libration_radius, 0.0, false)

    skin, sigma_pair, z, tv_eff, cage, lib_margin = _verlet_skin_core(
        kTf, dtf, mf, nl, tolf, ms, d;
        tau_v=tau_v, density=dens, group_mass=gm, libration_radius=rl,
        constrained_groups=constrained_groups)
    details || return skin

    nstp = if nstprune === nothing
        nl >= 5 ? max(1, round(Int, nl / 5)) : max(1, nl ÷ 2)
    else
        np = Int(nstprune)
        1 <= np <= nl || throw(ArgumentError("nstprune must satisfy 1 ≤ nstprune ≤ nstlist ($(nl)); got $(nstprune)."))
        np
    end
    pb_raw, _, _, _, _, _ = _verlet_skin_core(
        kTf, dtf, mf, nstp, tolf, ms, d;
        tau_v=tau_v, density=dens, group_mass=gm, libration_radius=rl,
        constrained_groups=constrained_groups)
    prune_buffer = min(skin, pb_raw)
    return (skin=skin, prune_buffer=prune_buffer, nstprune=nstp,
            sigma_pair=sigma_pair, z_factor=z,
            tau_v=tv_eff, cage_factor=cage, libration_margin=lib_margin)
end

# -------------------------
# Joint Direct/Reciprocal Electrostatics & Dispersion Auto-Tuner
# -------------------------

function _normalize_box3(box)
    if box isa PeriodicBox
        length(box) == 3 || throw(ArgumentError("tune_pme_parameters requires a 3D box; got $(length(box))D."))
        L = ntuple(d -> Float64(box.lengths[d]), 3)
    elseif box isa Definitions.TriclinicBox3
        L = ntuple(d -> Float64(Definitions.triclinic_perp_heights(box)[d]), 3)
    elseif box isa Real
        v = Float64(box)
        L = (v, v, v)
    elseif box isa Tuple || box isa AbstractVector
        length(box) == 3 || throw(ArgumentError("box must have 3 lengths; got length $(length(box))."))
        L = (Float64(box[1]), Float64(box[2]), Float64(box[3]))
    else
        throw(ArgumentError("Unsupported box type $(typeof(box)). Pass a 3-tuple, 3-vector, PeriodicBox, or scalar."))
    end
    all(x -> isfinite(x) && x > 0.0, L) || throw(ArgumentError("All box lengths must be finite and positive; got $(L)."))
    return L
end

# Overflow-free Ballenegger–Cerdà–Holm (2012) AD B-spline alias prefactor:
#   c_P = (16 / (2P − 1)) · ((2P − 3)!! / √2) · √π
function _pme_ad_alias_coeff(P::Int)
    odd_df = 1.0
    for k in 1:2:(2 * P - 3)
        odd_df *= Float64(k)
    end
    return (16.0 / (2 * P - 1)) * (odd_df / sqrt(2.0)) * sqrt(pi)
end

@inline function _pme_direct_rel_error(alpha::Float64, rc::Float64, a_chg::Float64)
    return 2.0 * sqrt(a_chg / rc) * exp(-(alpha * rc)^2)
end

function _pme_recip_rel_error(alpha::Float64, mesh::NTuple{3,Int}, box::NTuple{3,Float64},
                              a_chg::Float64, P::Int, method::Symbol)
    cP = _pme_ad_alias_coeff(P)
    # Optimal P3M-AD influence function reduces alias RMS variance vs plain SPME deconvolution.
    opt_scale = method === :pppm ? 0.75 : 1.0
    acc = 0.0
    @inbounds for d in 1:3
        hd = box[d] / Float64(mesh[d])
        acc += (alpha * hd / (2.0 * pi))^(2 * P - 2)
    end
    return opt_scale * sqrt(alpha * a_chg * cP * acc)
end

# Hardware-general analytical step-cost model (backward-compatible wrapper around AutoTuneMethods).
_analytical_pme_cost(N::Int, box::NTuple{3,Float64}, rc::Float64,
                     mesh::NTuple{3,Int}, P::Int, dispersion::Bool) =
    _analytical_method_cost(N, box, rc, mesh, P, dispersion)

# Host memoization for rc-independent prolate split/window parameters during rc sweeps.
const _ESP_TUNE_PARAM_CACHE = Dict{Tuple{Symbol,Int,Float64,DataType,Bool},NTuple{6,Float64}}()

function _cached_esp_tune_params(method::Symbol, P::Int, tol::Float64, ::Type{T}, dispersion::Bool) where {T<:AbstractFloat}
    key = (method, P, tol, T, dispersion)
    return get!(_ESP_TUNE_PARAM_CACHE, key) do
        is_c2 = method === :c2_esp
        if is_c2
            c_split = Electrostatics.fewest_pswf_c2_coulomb_shape(tol)
            if 4 <= P <= 10
                c_win = c2_esp_window_shape(tol, P, T)
                u_mesh = c_split * Electrostatics._si_s_star(P, tol)
            else
                c_win = _slepian_c2_window_shape(tol, P, T)
                u_mesh = c_split
            end
        else
            c_split = Electrostatics.prolate_shape_for_tolerance(tol)
            c_win = max(esp_window_shape(tol, P, T), 0.5 * pi * (Float64(P) + 0.55))
            u_mesh = c_split
        end
        c_disp = 0.0
        c_win_d = c_win
        u_disp_eff = 0.0
        if dispersion
            c_disp = Electrostatics.fewest_pswf_c2_dispersion_shape(tol)
            tol_d = clamp(tol / 8.0, 1e-10, 0.5)
            if 4 <= P <= 10
                c_win_d = c2_esp_window_shape(tol, P, T)
                u_disp_eff = c_disp * max(Electrostatics._si_s_star(P, tol), Electrostatics._si_s_star(P, tol_d))
            else
                c_win_d = _slepian_c2_window_shape(tol, P, T)
                u_disp_eff = c_disp / 0.78
            end
        end
        (c_split, c_win, u_mesh, c_disp, c_win_d, u_disp_eff)
    end
end

include("AutoTuneMethods.jl")

function _time_pme_candidate_gpu(st::SimulationState{T,Tf}, cand, dispersion::Bool, reps::Int) where {T,Tf}
    s0 = st.electrostatics
    d0 = st.dispersion
    nb0 = st.nonbonded_backend
    exc = s0 === nothing ? Tuple{Int32,Int32,Float64}[] : copy(s0.exceptions)
    try
        espec = electrostatics_spec(cand.force, Tf; box=st.box3, n_atoms=length(st.rx))
        SimulationCore.attach_electrostatics!(st, espec; exceptions=exc)
        if dispersion && cand.dispersion_force !== nothing
            dspec = (cand.dispersion_force isa DispersionESP || cand.dispersion_force isa DispersionUSeries) ?
                    dispersion_spec(cand.dispersion_force, Tf; box=st.box3) :
                    dispersion_spec(cand.dispersion_force, Tf)
            SimulationCore.attach_dispersion!(st, dspec)
        end
        return _state_time_ms(st; reps=reps)
    finally
        if d0 === nothing
            st.dispersion === nothing || SimulationCore.detach_dispersion!(st)
        else
            SimulationCore.attach_dispersion!(st, d0.spec)
        end
        if s0 === nothing
            st.electrostatics === nothing || SimulationCore.detach_electrostatics!(st)
        else
            SimulationCore.attach_electrostatics!(st, s0.spec; exceptions=exc)
        end
        nb0 === :ell && st.nonbonded_backend !== :ell && SimulationCore.set_nonbonded_backend!(st, :ell)
    end
end

"""
    tune_pme_parameters(box, N, charges;
                        rc_candidates=(0.75, 0.85, 0.90, 1.00, 1.10, 1.20),
                        tol=5e-4, order=nothing, method=:c2_esp,
                        methods=(:c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown),
                        dispersion=false, coulomb_prefactor=1.0,
                        relative_permittivity=1.0, precision=Float32, max_mesh=512,
                        lj_cutoff=nothing, zero_lj_fraction=0.0,
                        state=nothing, benchmark_reps=7) -> NamedTuple

Jointly optimize `(method, rc, order, alpha/split_shape, mesh)` across `rc_candidates`
for long-range electrostatics (`method ∈ (:auto, :c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown)`)
and optional co-gridded `1/r⁶` lattice dispersion (`dispersion=true`), guaranteeing analytical
relative RMS force error `<= tol` across arbitrary orthorhombic/triclinic boxes, unit systems,
and particle densities.

When `method === :auto`, sweeps all eligible `methods` at the single target tolerance `tol`,
accounting for DualRC (`lj_cutoff > rc` and `zero_lj_fraction` `QRows` discount), stencil
node counts (`32`/`56`/`64`/`88`/`125`/`216`, BCC 2-coset), and FFT tiers (`SmallMeshFFT` /
`CompactFFT` / `BccFFT` / `USeriesSeparable` / cuFFT). Returns the single fastest configuration
and its full ranked `candidates` list (with `method` set to the winning concrete method).
"""
function tune_pme_parameters(box, N::Integer, charges;
                             rc_candidates=(0.75, 0.85, 0.90, 1.00, 1.10, 1.20),
                             tol::Real=5e-4,
                             order::Union{Nothing,Integer,Tuple,AbstractVector}=nothing,
                             method::Symbol=:c2_esp,
                             methods=_ALL_ELECTROSTATICS_METHODS,
                             dispersion::Bool=false,
                             coulomb_prefactor::Real=1.0,
                             relative_permittivity::Real=1.0,
                             precision::Type{<:AbstractFloat}=Float32,
                             max_mesh::Integer=512,
                             lj_cutoff::Union{Nothing,Real}=nothing,
                             zero_lj_fraction::Real=0.0,
                             state::Union{Nothing,SimulationState}=nothing,
                             benchmark_reps::Integer=7)
    L = _normalize_box3(box)
    Ni = Int(N)
    Ni >= 1 || throw(ArgumentError("N must be at least 1; got $(N)."))
    tolf = Float64(tol)
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    method in _TUNE_METHODS ||
        throw(ArgumentError("method must be one of $(_TUNE_METHODS); got :$(method)."))
    pref = Float64(coulomb_prefactor)
    epsr = Float64(relative_permittivity)
    (isfinite(pref) && pref > 0.0) || throw(ArgumentError("coulomb_prefactor must be finite and positive."))
    (isfinite(epsr) && epsr > 0.0) || throw(ArgumentError("relative_permittivity must be finite and positive."))
    mm = Int(max_mesh)
    mm >= 4 || throw(ArgumentError("max_mesh must be at least 4; got $(max_mesh)."))
    lj_rc = _opt_real_gt("lj_cutoff", lj_cutoff, 0.0, true)
    zlj = Float64(zero_lj_fraction)
    (isfinite(zlj) && 0.0 <= zlj <= 1.0) ||
        throw(ArgumentError("zero_lj_fraction must lie in [0, 1]; got $(zero_lj_fraction)."))

    q_host = charges isa CUDA.AnyCuArray ? Array(charges) : charges
    length(q_host) == Ni ||
        throw(ArgumentError("length(charges) ($(length(q_host))) must equal N ($(Ni))."))
    qsq = 0.0
    n_nz = 0
    for q in q_host
        qf = Float64(q)
        isfinite(qf) || throw(ArgumentError("All charges must be finite."))
        if qf != 0.0
            qsq += qf * qf
            n_nz += 1
        end
    end
    qsq > 0.0 || throw(ArgumentError("charges must contain at least one nonzero charge."))

    V = L[1] * L[2] * L[3]
    a_chg = cbrt(V / Float64(n_nz))
    Lmin = minimum(L)
    rcs = Float64[Float64(r) for r in rc_candidates]
    isempty(rcs) && throw(ArgumentError("rc_candidates must not be empty."))

    sweep_methods = if method === :auto
        ms = Symbol[Symbol(m) for m in methods]
        isempty(ms) && throw(ArgumentError("methods must not be empty when method=:auto."))
        for m in ms
            m in _ALL_ELECTROSTATICS_METHODS ||
                throw(ArgumentError("Unsupported method :$(m) in methods list."))
        end
        ms
    else
        Symbol[method]
    end

    cands = NamedTuple[]
    for m in sweep_methods
        mc = _sweep_single_method(m, rcs, method === :auto ? nothing : order, tolf, L, Ni, a_chg,
                                  pref, epsr, dispersion, precision, mm, lj_rc, zlj)
        append!(cands, mc)
    end
    isempty(cands) && throw(ArgumentError(
        "No valid candidate in rc_candidates=$(rc_candidates) satisfies 2*rc < min(box)=$(Lmin) and max_mesh=$(mm) for method=:$(method) at tol=$(tolf)."))

    if state !== nothing && CUDA.functional()
        timed = NamedTuple[]
        for c in cands
            try
                t_ms = _time_pme_candidate_gpu(state, c, dispersion, Int(benchmark_reps))
                push!(timed, merge(c, (time_ms=t_ms,)))
            catch err
                (method === :auto && err isa ArgumentError) || rethrow()
            end
        end
        isempty(timed) && throw(ArgumentError("No candidate could be timed on the provided GPU state."))
        sort!(timed; by=c -> c.time_ms)
        cands = timed
    else
        sort!(cands; by=c -> c.estimated_cost)
    end
    best = cands[1]
    return (
        method=best.method,
        rc=best.rc,
        order=best.order,
        window=best.window,
        mesh=best.mesh,
        mesh_spacing=best.mesh_spacing,
        alpha=best.alpha,
        split_shape=best.split_shape,
        window_shape=best.window_shape,
        estimated_error=best.estimated_error,
        direct_error=best.direct_error,
        reciprocal_error=best.reciprocal_error,
        estimated_cost=best.estimated_cost,
        time_ms=best.time_ms,
        force=best.force,
        dispersion_force=best.dispersion_force,
        dispersion_param=best.dispersion_param,
        candidates=cands,
    )
end
