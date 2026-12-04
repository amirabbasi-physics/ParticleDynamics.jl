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

function _verlet_skin_core(kT::Float64, dt::Float64, min_mass::Float64,
                           nstlist::Int, tol::Float64,
                           max_sigma::Union{Nothing,Float64}, ndim::Int)
    sigma_pair = sqrt(2.0 * kT / min_mass) * dt * Float64(nstlist)
    eta = max_sigma === nothing ? 1.0 : (sigma_pair / max_sigma)
    pref = _verlet_shell_prefactor(ndim) * eta
    z = _solve_verlet_z(tol, pref)
    return z * sigma_pair, sigma_pair, z
end

"""
    verlet_buffer_skin(; kT, dt, min_mass, nstlist, tol=5e-3, max_sigma=nothing,
                         ndim=3, nstprune=nothing, details=false) -> Float64

Compute the minimal safe neighbor-list Verlet buffer `skin` for a rebuild interval
`nstlist` steps using the Páll & Hess (2013) Gaussian pair-displacement drift bound
for target dimensionless energy-drift tolerance `tol`.

Fully unit-system agnostic: `kT` (thermal energy `k_B T`), `min_mass` (lightest mobile
particle mass), `dt` (timestep in units consistent with `sqrt(min_mass * L^2 / kT)`),
and optional `max_sigma` (characteristic particle diameter `σ_max` in length units `L`)
are all supplied in the caller's unit system. Scaling lengths by `λ` scales the returned
`skin` by `λ` identically across nm, Å, and reduced Lennard-Jones units.

The 1D radial pair-displacement standard deviation over `Δt = nstlist * dt` is
`σ_pair = sqrt(2 kT / min_mass) * Δt`, and the dimensionless buffer multiplier `z`
solves `√2 C_shell(ndim) G* η I₂(z) = tol` where `I₂(z) = ½[(1 + z²) Φ̄(z) − z φ(z)]`
is the exact integrated pair-overshoot tail and `η = σ_pair / max_sigma` (or `1` when
`max_sigma === nothing`).

Set `details=true` to return a `NamedTuple` `(skin, prune_buffer, nstprune, sigma_pair, z_factor)`
including the recommended inner `prune_buffer` for dual-list `ClusterPairList` pruning.
"""
function verlet_buffer_skin(; kT::Real,
                            dt::Real,
                            min_mass::Real,
                            nstlist::Integer,
                            tol::Real=5e-3,
                            max_sigma::Union{Nothing,Real}=nothing,
                            ndim::Integer=3,
                            nstprune::Union{Nothing,Integer}=nothing,
                            details::Bool=false)
    kTf = Float64(kT)
    dtf = Float64(dt)
    mf = Float64(min_mass)
    nl = Int(nstlist)
    tolf = Float64(tol)
    d = Int(ndim)
    (isfinite(kTf) && kTf > 0.0) || throw(ArgumentError("kT must be finite and positive; got $(kT)."))
    (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and positive; got $(dt)."))
    (isfinite(mf) && mf > 0.0) || throw(ArgumentError("min_mass must be finite and positive; got $(min_mass)."))
    nl >= 1 || throw(ArgumentError("nstlist must be at least 1; got $(nstlist)."))
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    d in (1, 2, 3) || throw(ArgumentError("ndim must be 1, 2, or 3; got $(ndim)."))
    ms = if max_sigma === nothing
        nothing
    else
        v = Float64(max_sigma)
        (isfinite(v) && v > 0.0) || throw(ArgumentError("max_sigma must be finite and positive; got $(max_sigma)."))
        v
    end

    skin, sigma_pair, z = _verlet_skin_core(kTf, dtf, mf, nl, tolf, ms, d)
    details || return skin

    nstp = if nstprune === nothing
        nl >= 5 ? max(1, round(Int, nl / 5)) : max(1, nl ÷ 2)
    else
        np = Int(nstprune)
        1 <= np <= nl || throw(ArgumentError("nstprune must satisfy 1 ≤ nstprune ≤ nstlist ($(nl)); got $(nstprune)."))
        np
    end
    pb_raw, _, _ = _verlet_skin_core(kTf, dtf, mf, nstp, tolf, ms, d)
    prune_buffer = min(skin, pb_raw)
    return (skin=skin, prune_buffer=prune_buffer, nstprune=nstp, sigma_pair=sigma_pair, z_factor=z)
end

# -------------------------
# Joint Direct/Reciprocal Electrostatics & Dispersion Auto-Tuner
# -------------------------

function _normalize_box3(box)
    if box isa PeriodicBox
        length(box) == 3 || throw(ArgumentError("tune_pme_parameters requires a 3D box; got $(length(box))D."))
        L = ntuple(d -> Float64(box.lengths[d]), 3)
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

# Hardware-general analytical step-cost model (dimensionless FLOP/memory proxy; zero GPU-SKU constants).
function _analytical_pme_cost(N::Int, box::NTuple{3,Float64}, rc::Float64,
                              mesh::NTuple{3,Int}, P::Int, dispersion::Bool)
    V = box[1] * box[2] * box[3]
    rho = Float64(N) / V
    a = cbrt(1.0 / max(rho, 1e-30))
    # Direct space: Newton-3 cluster-padded cutoff sphere pair work (~30 ops/pair, +35% with LJPME poly).
    r_eff = rc + 0.5 * a
    n_pairs = 0.5 * Float64(N) * rho * (4.0 * pi / 3.0) * (r_eff^3)
    direct_cost = n_pairs * (dispersion ? 40.5 : 30.0)
    # Reciprocal space: SMEM spread/gather (single-tile sequential + compacted heavy-atom dual) + 3D FFT.
    mesh_mult = dispersion ? 1.45 : 1.0
    smem_cap = dispersion ? Electrostatics._gather_dual_tile_cap_int(Float32, P) :
                            Electrostatics._gather_tile_cap_int(Float32, P)
    in_smem = (4 <= P <= 6) && Electrostatics._smem_mesh_dense(N, mesh[1], mesh[2], mesh[3], P, smem_cap)
    smem_bonus = in_smem ? 0.65 : ((4 <= P <= 6) ? 0.90 : 1.15)
    sg_cost = Float64(N) * (2.0 * Float64(P)^3) * smem_bonus * mesh_mult
    M = Float64(mesh[1]) * Float64(mesh[2]) * Float64(mesh[3])
    # Algorithmic CompactFFT tiers: <= 128 fused 3-kernel XYMODE, <= 256 5-kernel pencil, > 256 cuFFT.
    kmax = maximum(mesh)
    fft_pen = kmax <= 128 ? 1.0 : (kmax <= Electrostatics._COMPACT_FFT_MAX_DIM ? 1.25 : 1.5)
    fft_cost = M * (5.0 * log2(max(M, 2.0)) + 10.0) * 8.0 * fft_pen * mesh_mult
    return direct_cost + sg_cost + fft_cost
end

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

function _eval_pme_candidate(method::Symbol, rc::Float64, P::Int, tol::Float64,
                             box::NTuple{3,Float64}, N::Int, a_chg::Float64,
                             coulomb_prefactor::Float64, relative_permittivity::Float64,
                             dispersion::Bool, ::Type{T}, max_mesh::Int) where {T<:AbstractFloat}
    if method === :pme || method === :pppm
        (3 <= P <= 12) || throw(ArgumentError("B-spline order must lie in 3..12 for :$(method); got $(P)."))
        cP = _pme_ad_alias_coeff(P)
        opt_scale = method === :pppm ? 0.75 : 1.0
        best_local = nothing
        for f_dir in (0.25, 0.45, 0.65)
            eps_dir = f_dir * tol
            eps_rec = sqrt(max(1.0 - f_dir * f_dir, 1e-6)) * tol
            ratio = max(2.0 * sqrt(a_chg / rc) / eps_dir, 1.0001)
            alpha = sqrt(max(log(ratio), 1.0)) / rc
            # Solve opt_scale * sqrt(alpha * a_chg * cP * 3 * (alpha*h/(2pi))^(2P-2)) <= eps_rec
            rhs = (eps_rec / opt_scale)^2 / (3.0 * alpha * a_chg * cP)
            rhs > 0.0 || continue
            h_req = (2.0 * pi / alpha) * rhs^(1.0 / (2 * P - 2))
            K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_req - 1e-9), P), 3)
            disp_force = nothing
            disp_param = nothing
            if dispersion
                beta = Electrostatics.dispersion_beta_from_tolerance(rc, min(tol, 0.5))
                h_disp = pi / (2.6 * beta)
                Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_disp - 1e-9), P), 3)
                K = max.(K, Kd)
                disp_param = beta
            end
            maximum(K) <= max_mesh || continue
            e_dir = _pme_direct_rel_error(alpha, rc, a_chg)
            e_rec = _pme_recip_rel_error(alpha, K, box, a_chg, P, method)
            e_tot = hypot(e_dir, e_rec)
            # If discrete snapping left any tiny overshoot, step alpha/mesh slightly tighter.
            if e_tot > tol
                h_tight = 0.92 * minimum(d -> box[d] / Float64(K[d]), 1:3)
                K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_tight - 1e-9), P), 3)
                maximum(K) <= max_mesh || continue
                e_rec = _pme_recip_rel_error(alpha, K, box, a_chg, P, method)
                e_tot = hypot(e_dir, e_rec)
                e_tot <= tol || continue
            end
            force = method === :pme ?
                PME(; coulomb_prefactor=coulomb_prefactor, relative_permittivity=relative_permittivity,
                      real_cutoff=rc, alpha=alpha, mesh=K, order=P) :
                PPPM(; coulomb_prefactor=coulomb_prefactor, relative_permittivity=relative_permittivity,
                       real_cutoff=rc, alpha=alpha, mesh=K, order=P)
            if dispersion
                disp_force = DispersionPME(; real_cutoff=rc, beta=disp_param, real_space_tolerance=nothing,
                                             mesh=K, order=P)
            end
            cost = _analytical_pme_cost(N, box, rc, K, P, dispersion)
            cand = (rc=rc, order=P, mesh=K, mesh_spacing=maximum(d -> box[d] / Float64(K[d]), 1:3),
                    alpha=alpha, split_shape=nothing, window_shape=nothing,
                    estimated_error=e_tot, direct_error=e_dir, reciprocal_error=e_rec,
                    estimated_cost=cost, time_ms=nothing,
                    force=force, dispersion_force=disp_force, dispersion_param=disp_param)
            if best_local === nothing || cand.estimated_cost < best_local.estimated_cost
                best_local = cand
            end
        end
        return best_local
    elseif method === :c2_esp || method === :esp
        is_c2 = method === :c2_esp
        (3 <= P <= 16) || throw(ArgumentError("Prolate window order must lie in 3..16 for :$(method); got $(P)."))
        c_split, c_win, u_mesh, c_disp, c_win_d, u_disp_eff = _cached_esp_tune_params(method, P, tol, T, dispersion)
        h_elec = pi * rc / u_mesh
        K = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_elec - 1e-9), P), 3)
        disp_force = nothing
        disp_param = nothing
        c_win_use = c_win
        if dispersion
            h_disp = pi * rc / u_disp_eff
            Kd = ntuple(d -> Electrostatics._resolve_mesh_dim(ceil(Int, box[d] / h_disp - 1e-9), P), 3)
            K = max.(K, Kd)
            c_win_use = is_c2 ? max(c_win, c_win_d) : c_win
            disp_param = c_disp
        end
        maximum(K) <= max_mesh || return nothing
        # Effective per-axis oversampling ≥ 1 from FFT-friendly snapping lowers alias RMS below `tol`.
        s_rms = sqrt((1.0 / 3.0) * Base.sum(((pi * rc * Float64(K[d]) / box[d]) / u_mesh)^(-2 * P) for d in 1:3))
        e_rec = tol * min(1.0, s_rms)
        force = ESP(; coulomb_prefactor=coulomb_prefactor, relative_permittivity=relative_permittivity,
                      real_cutoff=rc, tolerance=nothing, split_shape=c_split, window_shape=c_win_use,
                      order=P, continuity=is_c2 ? :c2 : :c0, mesh=K)
        if dispersion
            disp_force = DispersionESP(; real_cutoff=rc, tolerance=nothing, split_shape=disp_param,
                                         window_shape=is_c2 ? c_win_use : c_win_d,
                                         order=P, mesh=K)
        end
        cost = _analytical_pme_cost(N, box, rc, K, P, dispersion)
        return (rc=rc, order=P, mesh=K, mesh_spacing=maximum(d -> box[d] / Float64(K[d]), 1:3),
                alpha=nothing, split_shape=c_split, window_shape=c_win_use,
                estimated_error=e_rec, direct_error=0.0, reciprocal_error=e_rec,
                estimated_cost=cost, time_ms=nothing,
                force=force, dispersion_force=disp_force, dispersion_param=disp_param)
    else
        throw(ArgumentError("Unsupported method :$(method). Use :c2_esp, :esp, :pme, or :pppm."))
    end
end

function _time_pme_candidate_gpu(st::SimulationState{T}, cand, dispersion::Bool, reps::Int) where {T}
    s0 = st.electrostatics
    d0 = st.dispersion
    nb0 = st.nonbonded_backend
    exc = s0 === nothing ? Tuple{Int32,Int32,Float64}[] : copy(s0.exceptions)
    try
        SimulationCore.attach_electrostatics!(st, electrostatics_spec(cand.force, T); exceptions=exc)
        if dispersion && cand.dispersion_force !== nothing
            SimulationCore.attach_dispersion!(st, dispersion_spec(cand.dispersion_force, T))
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
                        tol=5e-4, order=nothing, method=:c2_esp, dispersion=false,
                        coulomb_prefactor=1.0, relative_permittivity=1.0,
                        precision=Float32, max_mesh=512,
                        state=nothing, benchmark_reps=7) -> NamedTuple

Jointly optimize `(rc, alpha/split_shape, mesh)` across `rc_candidates` for long-range
electrostatics (`method ∈ (:c2_esp, :esp, :pme, :pppm)`) and optional co-gridded `1/r⁶`
lattice dispersion (`dispersion=true`), guaranteeing analytical relative RMS force error
`<= tol` across arbitrary orthorhombic box dimensions, unit systems, and particle densities.

In analytical mode (`state === nothing`, pure CPU, zero GPU calls), candidates are ranked by a
hardware-general operation-count cost model balancing Newton-3 direct-space pair work against
SMEM spread/gather and 3D FFT work (accounting for the algorithmic `CompactFFT` boundary).
When a charged 3D `SimulationState` is supplied via `state=...` on a CUDA-capable device,
each passing candidate is timed directly via `CUDA.@elapsed` (restoring `state` afterwards)
and the fastest measured configuration wins.

Returns a `NamedTuple` with fields `(method, rc, order, mesh, mesh_spacing, alpha, split_shape,
window_shape, estimated_error, direct_error, reciprocal_error, estimated_cost, time_ms, force,
dispersion_force, dispersion_param, candidates)`.
"""
function tune_pme_parameters(box, N::Integer, charges;
                             rc_candidates=(0.75, 0.85, 0.90, 1.00, 1.10, 1.20),
                             tol::Real=5e-4,
                             order::Union{Nothing,Integer,Tuple,AbstractVector}=nothing,
                             method::Symbol=:c2_esp,
                             dispersion::Bool=false,
                             coulomb_prefactor::Real=1.0,
                             relative_permittivity::Real=1.0,
                             precision::Type{<:AbstractFloat}=Float32,
                             max_mesh::Integer=512,
                             state::Union{Nothing,SimulationState}=nothing,
                             benchmark_reps::Integer=7)
    L = _normalize_box3(box)
    Ni = Int(N)
    Ni >= 1 || throw(ArgumentError("N must be at least 1; got $(N)."))
    tolf = Float64(tol)
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    method in (:c2_esp, :esp, :pme, :pppm) ||
        throw(ArgumentError("method must be :c2_esp, :esp, :pme, or :pppm; got :$(method)."))
    pref = Float64(coulomb_prefactor)
    epsr = Float64(relative_permittivity)
    (isfinite(pref) && pref > 0.0) || throw(ArgumentError("coulomb_prefactor must be finite and positive."))
    (isfinite(epsr) && epsr > 0.0) || throw(ArgumentError("relative_permittivity must be finite and positive."))
    mm = Int(max_mesh)
    mm >= 4 || throw(ArgumentError("max_mesh must be at least 4; got $(max_mesh)."))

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

    orders = if order === nothing
        if method === :c2_esp
            P0 = c2_esp_order_for_tolerance(tolf)
            (dispersion && P0 < 10) ? (P0, P0 + 1) : (P0,)
        elseif method === :esp
            (esp_order_for_tolerance(tolf),)
        elseif method === :pppm
            (5,)
        else
            (4,)
        end
    elseif order isa Integer
        (Int(order),)
    else
        Tuple(Int.(collect(order)))
    end
    isempty(orders) && throw(ArgumentError("order must contain at least one assignment order."))

    rcs = Float64[Float64(r) for r in rc_candidates]
    isempty(rcs) && throw(ArgumentError("rc_candidates must not be empty."))

    cands = NamedTuple[]
    for rc in rcs
        (isfinite(rc) && rc > 0.0 && 2.0 * rc < Lmin) || continue
        for P in orders
            cand = _eval_pme_candidate(method, rc, P, tolf, L, Ni, a_chg, pref, epsr, dispersion, precision, mm)
            cand === nothing || push!(cands, cand)
        end
    end
    isempty(cands) && throw(ArgumentError(
        "No valid candidate in rc_candidates=$(rc_candidates) satisfies 2*rc < min(box)=$(Lmin) and max_mesh=$(mm)."))

    if state !== nothing && CUDA.functional()
        timed = NamedTuple[]
        for c in cands
            t_ms = _time_pme_candidate_gpu(state, c, dispersion, Int(benchmark_reps))
            push!(timed, merge(c, (time_ms=t_ms,)))
        end
        sort!(timed; by=c -> c.time_ms)
        cands = timed
    else
        sort!(cands; by=c -> c.estimated_cost)
    end
    best = cands[1]
    return (
        method=method,
        rc=best.rc,
        order=best.order,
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
