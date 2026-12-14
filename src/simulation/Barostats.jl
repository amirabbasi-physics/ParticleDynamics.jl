# =========================
#   Isotropic pressure control (3D): Monte Carlo volume moves and C-rescale
# =========================
#
# Both act at complete-step boundaries on all particle coordinates
# (`scale=:atoms`); velocities are never scaled. Host work per event is a few
# scalars: the RNG draws, Float64 energy/virial totals and the decision.

using Random: Xoshiro, randn, rand
import Random

# Counter-based streams: event k draws from Xoshiro seeded with (seed, k), so a
# restart needs only the seed and the counters, and particle order or the
# number of other random draws never affects the barostat.
_event_seed(seed::UInt64, k::Integer) = seed ⊻ (UInt64(k) * 0x9e3779b97f4a7c15)
_reseed!(rng::Xoshiro, seed::UInt64, k::Integer) = Random.seed!(rng, _event_seed(seed, k))

"""
    total_kinetic_energy(st) -> Float64

Σ m v²/2 over all particles (device reduction in Float64).
"""
function total_kinetic_energy(st::SimulationState)
    d3 = _is_3d(st)
    v2 = if d3
        CUDA.mapreduce((x, y, z) -> Float64(x)^2 + Float64(y)^2 + Float64(z)^2, +, st.vx, st.vy, st.vz)
    else
        CUDA.mapreduce((x, y) -> Float64(x)^2 + Float64(y)^2, +, st.vx, st.vy)
    end
    has_uniform_particle_mass(st) && return 0.5 * Float64(st.mass) * v2
    m = st.mass_particle
    w = if d3
        CUDA.mapreduce((mi, x, y, z) -> Float64(mi) * (Float64(x)^2 + Float64(y)^2 + Float64(z)^2), +, m, st.vx, st.vy, st.vz)
    else
        CUDA.mapreduce((mi, x, y) -> Float64(mi) * (Float64(x)^2 + Float64(y)^2), +, m, st.vx, st.vy)
    end
    return 0.5 * w
end

"""
    mechanical_pressure(st) -> Float64

Instantaneous `(2K + tr W)/(D V)` with the configurational virial `W = Σ r⊗F`
(including global terms). Refreshes stale virials.
"""
mechanical_pressure(st::SimulationState) =
    (2 * total_kinetic_energy(st) + total_virial_trace(st)) / ((_is_3d(st) ? 3 : 2) * cell_volume(st))

abstract type PressureControl end

function _check_barostat_state(st::SimulationState, name; molecular::Bool=false)
    # Rigid water: Monte Carlo moves and C-rescale scale molecules.
    molecular || (st.rigid_water === nothing && st.constraint_clusters === nothing) ||
        throw(ArgumentError("$(name) does not support holonomic constraints (molecular pressure); use MonteCarloVolumeMove"))
    _is_3d(st) || throw(ArgumentError("$(name) is implemented for 3D cells only."))
    if st.external_potential !== nothing && name == "StochasticCellRescaling"
        vtr_ok = isdefined(@__MODULE__, :provides_vtrace) ? provides_vtrace(st.external_potential) : false
        (provides_virial(st.external_potential) || vtr_ok) ||
            throw(ArgumentError("$(name) with an external potential requires provides_virial(pot) or provides_vtrace(pot)."))
    end
    st.freeze_mode == FREEZE_NONE || throw(ArgumentError("$(name) requires all particles mobile (no freeze controls)."))
    # electrostatics: validated with cell changes on the device engine
    st.tag === nothing || st.last_reorder_step < 0 ||
        throw(ArgumentError("$(name) requires spatial reordering to be off."))
    return nothing
end

"""
    MonteCarloVolumeMove(st; pressure, kT, log_volume_step=0.01, seed)

Isotropic log-volume Monte Carlo move: `η ~ U(-δ, δ)`, `V' = V e^η`, all
coordinates scaled by `e^(η/3)`, accepted with
`min(1, exp(-(U'-U + P(V'-V))/kT + (N+1)η))`. Energies in Float64. With rigid
water the move is molecular ([`set_cell_and_molecules!`](@ref)) and `N` counts
each water once.
"""
mutable struct MonteCarloVolumeMove{T<:AbstractFloat,Tf<:AbstractFloat} <: PressureControl
    pressure::Float64
    kT::Float64
    log_volume_step::Float64
    seed::UInt64
    rng::Xoshiro
    trial::TrialWorkspace{T,Tf}
    attempts::Int
    accepts::Int
    rejected_domain::Int
    # tuning (optional, bounded batches; frozen afterwards)
    tune_batches::Int
    batch_attempts::Int
    batch_accepts::Int
    # committed diagnostics
    volume_change::Float64
    energy_change::Float64
    pv_work::Float64
end

function MonteCarloVolumeMove(st::SimulationState{T,Tf}; pressure::Real, kT::Real, log_volume_step::Real=0.01,
                              seed::Integer, tune_batches::Integer=0) where {T,Tf}
    _check_barostat_state(st, "MonteCarloBarostat"; molecular=true)
    isfinite(pressure) || throw(ArgumentError("pressure must be finite"))
    kT > 0 && isfinite(kT) || throw(ArgumentError("kT must be positive"))
    0 < log_volume_step < 1 || throw(ArgumentError("log_volume_step must lie in (0, 1)"))
    return MonteCarloVolumeMove{T,Tf}(Float64(pressure), Float64(kT), Float64(log_volume_step), UInt64(seed),
                                      Xoshiro(UInt64(seed)), TrialWorkspace(st), 0, 0, 0,
                                      Int(tune_batches), 0, 0, 0.0, 0.0, 0.0)
end

"""
    monte_carlo_volume_move!(st, mc) -> Bool

Attempt one volume move. On rejection the state (cell, coordinates, forces,
energies, virials, validity) is restored exactly; the RNG and attempt count
still advance. Invalid trial cells or geometries are rejections.
"""
function monte_carlo_volume_move!(st::SimulationState{T}, mc::MonteCarloVolumeMove{T}) where {T}
    U = total_potential_energy(st)          # ensures valid energies at the committed state
    V = cell_volume(st)
    N = scaled_units(st)
    _reseed!(mc.rng, mc.seed, mc.attempts)
    η = mc.log_volume_step * (2 * rand(mc.rng) - 1)
    logu = log(rand(mc.rng))
    mc.attempts += 1
    Vt = V * exp(η)
    s = exp(η / 3)
    newbox = if st.triclinic_box !== nothing
        tb = st.triclinic_box; sT = T(s)
        Definitions.TriclinicBox3{T}(tb.ax * sT, tb.by * sT, tb.cz * sT, tb.bx * sT, tb.cx * sT, tb.cy * sT)
    else
        box = _current_box(st); ntuple(d -> box[d] * T(s), 3)
    end
    accepted = false
    if cell_supported(st, newbox) === nothing
        save_trial_state!(mc.trial, st)
        _set_cell_scaled!(st, newbox)
        Ut = try
            pot = st.external_potential
            if pot !== nothing && external_force_mode(pot) === :replace && _has_custom_external_energy(pot, st)
                Float64(external_energy(pot, st))
            else
                # Only the cell and coordinates changed (`moved`): the device engine that
                # owns the state evaluates the trial in place.
                evaluate_current_configuration!(st, true; freeze_spring=st.force_freeze_spring, moved=true)
                CUDA.mapreduce(Float64, +, st.Epot)
            end
        catch err
            err isa DomainError || (restore_trial_state!(mc.trial, st); rethrow())
            NaN
        end
        Vt = cell_volume(st)            # exact volume of the stored box
        log_acc = -(Ut - U + mc.pressure * (Vt - V)) / mc.kT + (N + 1) * log(Vt / V)
        if isfinite(log_acc) && logu < min(0.0, log_acc)
            accepted = true
            mc.accepts += 1
            mc.volume_change += Vt - V
            mc.energy_change += Ut - U
            mc.pv_work += mc.pressure * (Vt - V)
        else
            isfinite(Ut) || (mc.rejected_domain += 1)
            restore_trial_state!(mc.trial, st)
        end
    else
        mc.rejected_domain += 1
    end
    _mc_tune!(mc, accepted)
    return accepted
end

function _mc_tune!(mc::MonteCarloVolumeMove, accepted::Bool)
    mc.tune_batches > 0 || return nothing
    mc.batch_attempts += 1
    mc.batch_accepts += accepted
    if mc.batch_attempts == 100
        rate = mc.batch_accepts / 100
        # toward a 40% acceptance, bounded change per batch
        mc.log_volume_step = clamp(mc.log_volume_step * clamp(rate / 0.4, 0.5, 2.0), 1e-6, 0.5)
        mc.batch_attempts = 0
        mc.batch_accepts = 0
        mc.tune_batches -= 1
    end
    return nothing
end

acceptance_ratio(mc::MonteCarloVolumeMove) = mc.attempts == 0 ? NaN : mc.accepts / mc.attempts

"""
    StochasticCellRescaling(st; pressure, kT, compressibility, tau, seed)

Isotropic stochastic cell rescaling (Bernetti & Bussi 2020), unscaled-momentum
formulation in `λ = √V`:

    Pbaro = N kT/V + tr(W)/(3V)
    dλ = κλ/(2τ) [Pbaro - P + kT/(2V)] dt + √(kT κ/(2τ)) dW

integrated with one Euler–Maruyama step of the elapsed MD time per event.
Coordinates follow the cell; velocities are not scaled. With rigid water, N counts
molecules, `W` is the molecular virial ([`molecular_virial_trace`](@ref)) and each
molecule is translated with its centre of mass ([`set_cell_and_molecules!`](@ref)).
"""
const CRESCALE_MODES = (:isotropic, :semiisotropic, :anisotropic, :triclinic)

function _parse_barostat_tensor(val, mode::Symbol, label::AbstractString; is_compressibility::Bool=false)
    check_pos(x) = is_compressibility ? (isfinite(x) && x >= 0.0) : isfinite(x)
    if val isa Real
        v = Float64(val)
        (isfinite(v) && (!is_compressibility || v > 0.0)) ||
            throw(ArgumentError("$(label) must be $(is_compressibility ? "positive and finite" : "finite")"))
        off = (is_compressibility && mode === :triclinic) ? v : 0.0
        return (v, v, v, off, off, off)
    elseif (val isa Tuple || val isa AbstractVector) && length(val) == 2
        vxy, vz = Float64(val[1]), Float64(val[2])
        (check_pos(vxy) && check_pos(vz)) || throw(ArgumentError("$(label) components invalid"))
        return (vxy, vxy, vz, 0.0, 0.0, 0.0)
    elseif (val isa Tuple || val isa AbstractVector) && length(val) == 3
        vx, vy, vz = Float64(val[1]), Float64(val[2]), Float64(val[3])
        (check_pos(vx) && check_pos(vy) && check_pos(vz)) || throw(ArgumentError("$(label) components invalid"))
        return (vx, vy, vz, 0.0, 0.0, 0.0)
    elseif (val isa Tuple || val isa AbstractVector) && length(val) == 6
        t = ntuple(i -> Float64(val[i]), 6)
        all(check_pos, t) || throw(ArgumentError("$(label) 6-tensor components invalid"))
        return t
    else
        throw(ArgumentError("$(label) must be a Real or 2/3/6-element tensor; got $(typeof(val))"))
    end
end

# Exact closed-form 3×3 upper-triangular matrix exponential `exp([a d f; 0 b e; 0 0 c])`.
@inline function _expm_div1(a::Float64, b::Float64)
    ea = exp(a); d = b - a
    if abs(d) < 1e-6
        return ea * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0))))
    end
    return (exp(b) - ea) / d
end

@inline function _expm_div2(a::Float64, b::Float64, c::Float64)
    dab = abs(a - b); dbc = abs(b - c); dac = abs(a - c)
    if dab < 1e-5 && dbc < 1e-5
        m = (a + b + c) / 3.0
        da = a - m; db = b - m; dc = c - m
        # exp(m) * (1/2 + (da+db+dc)/6 + (da^2+db^2+dc^2+da*db+db*dc+da*dc)/24)
        s2 = da * da + db * db + dc * dc + da * db + db * dc + da * dc
        return exp(m) * (0.5 + s2 / 24.0)
    elseif dab < 1e-5
        # Limit b -> a: (exp(c) - exp(a)*(1 + (c - a))) / (c - a)^2
        d = c - a
        return (exp(c) - exp(a) * (1.0 + d)) / (d * d)
    elseif dbc < 1e-5
        d = a - c
        return (exp(a) - exp(c) * (1.0 + d)) / (d * d)
    elseif dac < 1e-5
        d = b - a
        return (exp(b) - exp(a) * (1.0 + d)) / (d * d)
    end
    return (_expm_div1(b, c) - _expm_div1(a, b)) / (c - a)
end

@inline function _upper_tri_expm6(e11::Float64, e12::Float64, e13::Float64,
                                  e22::Float64, e23::Float64, e33::Float64)
    m11 = exp(e11); m22 = exp(e22); m33 = exp(e33)
    m12 = e12 * _expm_div1(e11, e22)
    m23 = e23 * _expm_div1(e22, e33)
    m13 = e13 * _expm_div1(e11, e33) + e12 * e23 * _expm_div2(e11, e22, e33)
    return (m11, m12, m13, m22, m23, m33)
end

@inline function _apply_upper_tri_to_box(b::Definitions.TriclinicBox3{T}, M::NTuple{6,Float64}) where {T}
    m11, m12, m13, m22, m23, m33 = M
    ax = m11 * Float64(b.ax)
    bx = m11 * Float64(b.bx) + m12 * Float64(b.by)
    by = m22 * Float64(b.by)
    cx = m11 * Float64(b.cx) + m12 * Float64(b.cy) + m13 * Float64(b.cz)
    cy = m22 * Float64(b.cy) + m23 * Float64(b.cz)
    cz = m33 * Float64(b.cz)
    return Definitions.TriclinicBox3{T}(ax, by, cz, bx, cx, cy)
end

"""
    anisotropic_crescale_step(box, W6, N_units, kT, P0, kappa, tau, h, R6, mode) -> (new_box, M, P_inst)

Exact Bernetti–Bussi / Del Tatto (2022) upper-triangular log-strain C-rescale update
for `:isotropic`, `:semiisotropic`, `:anisotropic`, and `:triclinic` pressure control.
Returns the Minkowski-reduced `TriclinicBox3`, upper-triangular strain exponential
`M = exp(Δε)`, and instantaneous molecular pressure tensor `P_inst` in Voigt order
`(Pxx, Pyy, Pzz, Pxy, Pxz, Pyz)`.
"""
function anisotropic_crescale_step(box::Definitions.TriclinicBox3{T}, W6::NTuple{6,Float64},
                                   N_units::Float64, kT::Float64,
                                   P0::NTuple{6,Float64}, kappa::NTuple{6,Float64},
                                   tau::Float64, h::Float64, R6::NTuple{6,Float64},
                                   mode::Symbol) where {T<:AbstractFloat}
    V = Float64(Definitions.triclinic_volume(box))
    invV = 1.0 / V
    P_inst = (
        (N_units * kT + W6[1]) * invV,
        (N_units * kT + W6[2]) * invV,
        (N_units * kT + W6[3]) * invV,
        W6[4] * invV, W6[5] * invV, W6[6] * invV,
    )
    e11 = 0.0; e22 = 0.0; e33 = 0.0; e12 = 0.0; e13 = 0.0; e23 = 0.0
    if mode === :isotropic
        Piso = (P_inst[1] + P_inst[2] + P_inst[3]) / 3.0
        P0iso = (P0[1] + P0[2] + P0[3]) / 3.0
        k = (kappa[1] + kappa[2] + kappa[3]) / 3.0
        de = (k / (3.0 * tau)) * (Piso - P0iso) * h + sqrt(2.0 * k * kT * h / (9.0 * V * tau)) * R6[1]
        e11 = de; e22 = de; e33 = de
    elseif mode === :semiisotropic
        Pxy = 0.5 * (P_inst[1] + P_inst[2]); P0xy = 0.5 * (P0[1] + P0[2]); kxy = 0.5 * (kappa[1] + kappa[2])
        dxy = kxy > 0.0 ? ((kxy / (3.0 * tau)) * (Pxy - P0xy) * h + sqrt(kxy * kT * h / (3.0 * V * tau)) * R6[1]) : 0.0
        dz  = kappa[3] > 0.0 ? ((kappa[3] / (3.0 * tau)) * (P_inst[3] - P0[3]) * h + sqrt(2.0 * kappa[3] * kT * h / (3.0 * V * tau)) * R6[3]) : 0.0
        e11 = dxy; e22 = dxy; e33 = dz
    else
        # :anisotropic and :triclinic diagonal strains
        c_fac = h / (3.0 * tau); n_fac = 2.0 * kT * h / (3.0 * V * tau)
        e11 = kappa[1] > 0.0 ? (kappa[1] * c_fac * (P_inst[1] - P0[1]) + sqrt(kappa[1] * n_fac) * R6[1]) : 0.0
        e22 = kappa[2] > 0.0 ? (kappa[2] * c_fac * (P_inst[2] - P0[2]) + sqrt(kappa[2] * n_fac) * R6[2]) : 0.0
        e33 = kappa[3] > 0.0 ? (kappa[3] * c_fac * (P_inst[3] - P0[3]) + sqrt(kappa[3] * n_fac) * R6[3]) : 0.0
        if mode === :triclinic
            e12 = kappa[4] > 0.0 ? (kappa[4] * c_fac * (P_inst[4] - P0[4]) + sqrt(kappa[4] * n_fac) * R6[4]) : 0.0
            e13 = kappa[5] > 0.0 ? (kappa[5] * c_fac * (P_inst[5] - P0[5]) + sqrt(kappa[5] * n_fac) * R6[5]) : 0.0
            e23 = kappa[6] > 0.0 ? (kappa[6] * c_fac * (P_inst[6] - P0[6]) + sqrt(kappa[6] * n_fac) * R6[6]) : 0.0
        end
    end
    M = _upper_tri_expm6(e11, e12, e13, e22, e23, e33)
    raw_box = _apply_upper_tri_to_box(box, M)
    new_box = mode === :triclinic ? Definitions.minkowski_reduce(raw_box) : raw_box
    return new_box, M, P_inst
end

"""
    StochasticCellRescalingState

State for isotropic, semi-isotropic, anisotropic, or triclinic stochastic cell
rescaling (Bernetti & Bussi 2020): scalar `λ = √V` formulation for `:isotropic`,
or exact upper-triangular `exp(Δε)` matrix formulation for `:semiisotropic`,
`:anisotropic`, and Minkowski-reduced `:triclinic` modes. Coordinates follow the
cell; velocities are not scaled. With rigid water or constraint clusters,
molecules/clusters are translated rigidly by centre of mass
([`set_cell_and_molecules!`](@ref)).
"""
mutable struct StochasticCellRescalingState <: PressureControl
    pressure::Float64
    kT::Float64
    compressibility::Float64
    tau::Float64
    seed::UInt64
    rng::Xoshiro
    events::Int
    volume_change::Float64
    last_pressure::Float64
    mode::Symbol
    pressure_tensor::NTuple{6,Float64}
    compressibility_tensor::NTuple{6,Float64}
end

function StochasticCellRescalingState(st::SimulationState; pressure, kT::Real, compressibility,
                                      tau::Real, seed::Integer, mode::Symbol=:isotropic)
    _check_barostat_state(st, "StochasticCellRescaling"; molecular=true)
    mode in CRESCALE_MODES ||
        throw(ArgumentError("StochasticCellRescaling mode must be one of $(CRESCALE_MODES); got :$(mode)"))
    kT > 0 && isfinite(kT) || throw(ArgumentError("kT must be positive"))
    tau > 0 && isfinite(tau) || throw(ArgumentError("tau must be positive"))
    pt = _parse_barostat_tensor(pressure, mode, "pressure")
    kt = _parse_barostat_tensor(compressibility, mode, "compressibility"; is_compressibility=true)
    any(>(0.0), kt) || throw(ArgumentError("compressibility must have at least one positive component"))
    p_iso = (pt[1] + pt[2] + pt[3]) / 3.0
    k_iso = (kt[1] + kt[2] + kt[3]) / 3.0
    return StochasticCellRescalingState(p_iso, Float64(kT), k_iso, Float64(tau),
                                        UInt64(seed), Xoshiro(UInt64(seed)), 0, 0.0, NaN,
                                        mode, pt, kt)
end

"""
    stochastic_cell_rescale!(st, cr, h; compute_energy=true)

One C-rescale event over elapsed MD time `h`. Uses a fresh virial (scalar trace
for `:isotropic` or full 6-component tensor for `:semiisotropic`/`:anisotropic`/
`:triclinic`) at the current coordinates, scales the cell and coordinates, and
re-evaluates forces (and energies when requested) at the new cell. A nonpositive
or unsupported trial cell leaves the state unchanged and throws `DomainError`.
"""
function stochastic_cell_rescale!(st::SimulationState{T}, cr::StochasticCellRescalingState, h::Real;
                                  compute_energy::Bool=true) where {T}
    h > 0 && isfinite(h) || throw(ArgumentError("elapsed time must be positive"))
    V = cell_volume(st)
    N = scaled_units(st)
    if cr.mode !== :isotropic
        W6 = _molecular_virial_tensor(st)
        _reseed!(cr.rng, cr.seed, cr.events)
        R6 = ntuple(_ -> randn(cr.rng), 6)
        cr.events += 1
        cur_tb = _current_triclinic(st)
        new_tb, _, P_inst = anisotropic_crescale_step(
            cur_tb, W6, Float64(N), cr.kT, cr.pressure_tensor, cr.compressibility_tensor,
            cr.tau, Float64(h), R6, cr.mode)
        cr.last_pressure = (P_inst[1] + P_inst[2] + P_inst[3]) / 3.0
        if cr.mode === :triclinic || st.triclinic_box !== nothing
            reason = cell_supported(st, new_tb)
            reason === nothing || throw(DomainError(new_tb, "C-rescale trial cell unsupported: $(reason)"))
            _set_cell_scaled!(st, new_tb)
        else
            newbox = (new_tb.ax, new_tb.by, new_tb.cz)
            reason = cell_supported(st, newbox)
            reason === nothing || throw(DomainError(newbox, "C-rescale trial cell unsupported: $(reason)"))
            _set_cell_scaled!(st, newbox)
        end
        cr.volume_change += cell_volume(st) - V
        evaluate_current_configuration!(st, compute_energy; freeze_spring=st.force_freeze_spring, moved=true)
        return st
    end
    # Isotropic path (Bernetti & Bussi 2020 in λ = √V)
    W = molecular_virial_trace(st)
    Θ = cr.kT; κ = cr.compressibility; τ = cr.tau
    Pbaro = N * Θ / V + W / (3V)
    cr.last_pressure = Pbaro
    λ = sqrt(V)
    drift = κ * λ / (2τ) * (Pbaro - cr.pressure + Θ / (2V))
    amp = sqrt(Θ * κ / (2τ))
    _reseed!(cr.rng, cr.seed, cr.events)
    R = randn(cr.rng)
    cr.events += 1
    λt = λ + h * drift + sqrt(h) * amp * R
    (isfinite(λt) && λt > 0) || throw(DomainError(λt, "C-rescale produced a nonpositive volume; reduce tau/compressibility ratio or the event interval"))
    s = cbrt(λt^2 / V)
    newbox = if st.triclinic_box !== nothing
        tb = st.triclinic_box; sT = T(s)
        Definitions.TriclinicBox3{T}(tb.ax * sT, tb.by * sT, tb.cz * sT, tb.bx * sT, tb.cx * sT, tb.cy * sT)
    else
        box = _current_box(st); ntuple(d -> box[d] * T(s), 3)
    end
    reason = cell_supported(st, newbox)
    reason === nothing || throw(DomainError(newbox, "C-rescale trial cell unsupported: $(reason)"))
    _set_cell_scaled!(st, newbox)
    cr.volume_change += cell_volume(st) - V
    evaluate_current_configuration!(st, compute_energy; freeze_spring=st.force_freeze_spring, moved=true)
    return st
end

# ------------------------- device-resident pressure control -------------------------

"""
    MonteCarloBarostatSpec(; pressure, temperature=nothing, kT=nothing, frequency=25,
                             mode=:isotropic, scale=:molecules, seed=0x4d434231,
                             max_dV_frac=0.01, tune=true)

Device-resident Monte Carlo barostat specification (OpenMM-style uniform `ΔV` moves
with exact `Float64` Metropolis criterion and counter-based Philox RNG). Supports:
- `mode = :isotropic` (scales `Lx, Ly, Lz` isotropically),
- `mode = :semiisotropic` (scales `xy` and `z` independently, alternating per attempt;
  `pressure` may be a scalar or `(P_xy, P_z)`),
- `mode = :z` / `:z_only` (scales `Lz` only at fixed cross-section `Lx * Ly`, for slabs/membranes).
- `scale = :molecules` (default: rigid center-of-mass translation of every rigid water,
  bonded connected component, and monatomic ion/atom) or `:atoms`.
- `tune = true` (default): OpenMM's adaptive step-size rule (every 10 attempts per axis:
  `< 25%` acceptance scales `dV_max /= 1.1`, `> 75%` scales `dV_max *= 1.1`).

Does not require virials and works with any potential (including non-neutral Ewald/PME/ESP
with dynamic `U_bg(V)`, dispersion mesh, rigid waters, bonded biomolecules, and external potentials).
Attach with [`attach_pressure_control!`](@ref).
"""
mutable struct MonteCarloBarostatSpec <: PressureControl
    pressure_xy::Float64
    pressure_z::Float64
    kT::Float64
    frequency::Int
    mode::Symbol
    scale::Symbol
    seed::UInt64
    max_dV_frac::Float64
    tune::Bool
    # Live counters & adaptive state (synced from device)
    attempts::Int
    accepts::Int
    rejected_domain::Int
    attempts_xy::Int
    accepts_xy::Int
    attempts_z::Int
    accepts_z::Int
    batch_attempts_xy::Int
    batch_accepts_xy::Int
    batch_attempts_z::Int
    batch_accepts_z::Int
    dV_max_xy::Float64
    dV_max_z::Float64
    volume_change::Float64
    energy_change::Float64
    pv_work::Float64
    last_dH::Float64
    last_accepted::Bool
    pressure_tensor::NTuple{6,Float64}
    max_shear_frac::Float64
end

function _normalize_mc_mode(mode::Symbol)
    mode === :z_only && return :z
    mode in (:isotropic, :semiisotropic, :z, :anisotropic, :triclinic) ||
        throw(ArgumentError("MonteCarloBarostatSpec mode must be :isotropic, :semiisotropic, :z (:z_only), :anisotropic, or :triclinic; got :$(mode)"))
    return mode
end

function _parse_mc_pressure(pressure)
    if pressure isa Real
        p = Float64(pressure)
        isfinite(p) || throw(ArgumentError("pressure must be finite"))
        return (p, p, (p, p, p, 0.0, 0.0, 0.0))
    elseif (pressure isa Tuple || pressure isa AbstractVector) && length(pressure) == 2
        pxy = Float64(pressure[1]); pz = Float64(pressure[2])
        (isfinite(pxy) && isfinite(pz)) || throw(ArgumentError("pressure components must be finite"))
        return (pxy, pz, (pxy, pxy, pz, 0.0, 0.0, 0.0))
    elseif (pressure isa Tuple || pressure isa AbstractVector) && length(pressure) == 3
        px, py, pz = Float64(pressure[1]), Float64(pressure[2]), Float64(pressure[3])
        (isfinite(px) && isfinite(py) && isfinite(pz)) || throw(ArgumentError("pressure components must be finite"))
        return (0.5 * (px + py), pz, (px, py, pz, 0.0, 0.0, 0.0))
    elseif (pressure isa Tuple || pressure isa AbstractVector) && length(pressure) == 6
        pt = ntuple(i -> Float64(pressure[i]), 6)
        all(isfinite, pt) || throw(ArgumentError("pressure tensor components must be finite"))
        return (0.5 * (pt[1] + pt[2]), pt[3], pt)
    else
        throw(ArgumentError("pressure must be a finite Real or 2/3/6-element tensor; got $(typeof(pressure))"))
    end
end

function MonteCarloBarostatSpec(; pressure, temperature=nothing, kT=nothing,
                                frequency::Union{Nothing,Integer}=nothing,
                                interval::Union{Nothing,Integer}=nothing,
                                mode::Symbol=:isotropic, scale::Symbol=:molecules,
                                seed::Integer=0x4d434231, max_dV_frac::Real=0.01,
                                max_shear_frac::Real=0.01, tune::Bool=true)
    pxy, pz, pt = _parse_mc_pressure(pressure)
    temp = if kT !== nothing && temperature !== nothing
        isapprox(Float64(kT), Float64(temperature); rtol=1e-6) ||
            throw(ArgumentError("kT=$(kT) and temperature=$(temperature) disagree"))
        Float64(kT)
    elseif kT !== nothing
        Float64(kT)
    elseif temperature !== nothing
        Float64(temperature)
    else
        throw(ArgumentError("MonteCarloBarostatSpec requires either `kT` or `temperature`"))
    end
    temp > 0 && isfinite(temp) || throw(ArgumentError("kT/temperature must be positive and finite"))
    freq = if frequency !== nothing && interval !== nothing
        Int(frequency) == Int(interval) || throw(ArgumentError("frequency=$(frequency) and interval=$(interval) disagree"))
        Int(frequency)
    elseif frequency !== nothing
        Int(frequency)
    elseif interval !== nothing
        Int(interval)
    else
        25
    end
    freq >= 1 || throw(ArgumentError("frequency must be >= 1"))
    m = _normalize_mc_mode(mode)
    scale in (:molecules, :atoms) || throw(ArgumentError("scale must be :molecules or :atoms; got :$(scale)"))
    0 < Float64(max_dV_frac) < 0.5 || throw(ArgumentError("max_dV_frac must lie in (0, 0.5)"))
    0 < Float64(max_shear_frac) < 0.5 || throw(ArgumentError("max_shear_frac must lie in (0, 0.5)"))
    return MonteCarloBarostatSpec(pxy, pz, temp, freq, m, scale, UInt64(seed), Float64(max_dV_frac), Bool(tune),
                                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, NaN, false,
                                  pt, Float64(max_shear_frac))
end

function _check_mc_barostat_state(st::SimulationState, mc::MonteCarloBarostatSpec)
    _is_3d(st) || throw(ArgumentError("MonteCarloBarostatSpec requires a 3D periodic simulation state."))
    st.freeze_mode == FREEZE_NONE ||
        throw(ArgumentError("MonteCarloBarostatSpec requires all particles mobile (no freeze controls)."))
    (st.tag === nothing || st.last_reorder_step < 0) ||
        throw(ArgumentError("MonteCarloBarostatSpec requires spatial reordering to be off."))
    (mc.scale === :molecules || (st.rigid_water === nothing && st.constraint_clusters === nothing)) ||
        throw(ArgumentError("MonteCarloBarostatSpec with holonomic constraints requires scale=:molecules."))
    has_bonded_mols = (st.bonds !== nothing || st.bonded !== nothing ||
                       st.rigid_water !== nothing || st.constraint_clusters !== nothing)
    if mc.scale === :molecules && has_bonded_mols
        if st.mass_particle === nothing
            st.mass > zero(st.mass) ||
                throw(ArgumentError("MonteCarloBarostatSpec with scale=:molecules and bonded/constrained molecules requires positive particle masses (got mass=$(st.mass))."))
        else
            all(>(zero(eltype(st.mass_particle))), Array(st.mass_particle)) ||
                throw(ArgumentError("MonteCarloBarostatSpec with scale=:molecules and bonded/constrained molecules requires positive particle masses (zero mass causes division by zero in molecular COM scaling)."))
        end
    end
    return nothing
end

function MonteCarloBarostatSpec(st::SimulationState; kwargs...)
    mc = MonteCarloBarostatSpec(; kwargs...)
    _check_mc_barostat_state(st, mc)
    V0 = cell_volume(st)
    mc.dV_max_xy = mc.max_dV_frac * V0
    mc.dV_max_z = mc.max_dV_frac * V0
    return mc
end

acceptance_ratio(mc::MonteCarloBarostatSpec) = mc.attempts == 0 ? NaN : mc.accepts / mc.attempts

"""Pressure control applied on the device engine: `control` every `interval` steps."""
struct DevicePressureControl{C<:PressureControl}
    control::C
    interval::Int
end

"""
    attach_pressure_control!(st, control::StochasticCellRescalingState; interval) -> st

Device-resident pressure control: from the next `step!` on, the device engine applies the
C-rescale event of `control` every `interval` steps inside its captured step graphs, with
no host synchronization (the virial of the step before each event, the Gaussian draw,
the scale, molecular scaling and the mesh refresh all run on the device). The host box
(`st.box3`) and the counters of `control` are refreshed at host boundaries (observables,
evaluations, writers, `synchronize_state!`). Supported on the cluster-pair backend (3D)
with NVE, CSVR or Nosé–Hoover integration; `interval ≥ 2`.
[`detach_pressure_control!`](@ref) removes it. The host event
[`stochastic_cell_rescale!`](@ref) stays available for other states.
"""
function attach_pressure_control!(st::SimulationState, control::StochasticCellRescalingState; interval::Integer)
    interval >= 2 || throw(ArgumentError("interval must be at least 2 (the step before an event provides the virial)"))
    st.pressure_control = DevicePressureControl(control, Int(interval))
    invalidate_forces!(st)   # the next step captures graphs with the event variant
    return st
end

function attach_pressure_control!(st::SimulationState, control::MonteCarloBarostatSpec;
                                  interval::Integer=control.frequency)
    interval >= 1 || throw(ArgumentError("interval must be at least 1"))
    _check_mc_barostat_state(st, control)
    V0 = cell_volume(st)
    control.dV_max_xy <= 0.0 && (control.dV_max_xy = control.max_dV_frac * V0)
    control.dV_max_z <= 0.0 && (control.dV_max_z = control.max_dV_frac * V0)
    st.pressure_control = DevicePressureControl(control, Int(interval))
    invalidate_forces!(st)
    return st
end

"""
    detach_pressure_control!(st) -> st

Remove the device-resident pressure control (the host box is synchronized first).
"""
function detach_pressure_control!(st::SimulationState)
    st.pressure_control === nothing && return st
    _engine_boundary!(st.engine, st)
    st.pressure_control = nothing
    invalidate_forces!(st)
    return st
end

# ---------------------------- restart records ----------------------------

const _MC_RECORD = 1.0
const _CR_RECORD = 2.0
const _DMC_RECORD = 3.0

"""
    pressure_control_record(c) -> Vector{Float64}

Counters, tuned parameters and committed diagnostics needed to continue the
pressure-control stream after a restart (the seed itself is stored with the
counters so a mismatching descriptor is detected).
"""
pressure_control_record(c::MonteCarloVolumeMove) =
    Float64[_MC_RECORD, reinterpret(Float64, c.seed), c.attempts, c.accepts, c.rejected_domain, c.tune_batches,
            c.batch_attempts, c.batch_accepts, c.log_volume_step, c.volume_change, c.energy_change, c.pv_work]
pressure_control_record(c::StochasticCellRescalingState) =
    Float64[_CR_RECORD, reinterpret(Float64, c.seed), c.events, c.volume_change]

function restore_pressure_control!(c::MonteCarloVolumeMove, r::AbstractVector{<:Real})
    (length(r) == 12 && r[1] == _MC_RECORD) || throw(ArgumentError("not a Monte Carlo barostat record"))
    reinterpret(UInt64, Float64(r[2])) == c.seed || throw(ArgumentError("barostat record seed does not match the descriptor"))
    c.attempts, c.accepts, c.rejected_domain = Int(r[3]), Int(r[4]), Int(r[5])
    c.tune_batches, c.batch_attempts, c.batch_accepts = Int(r[6]), Int(r[7]), Int(r[8])
    c.log_volume_step = Float64(r[9])
    c.volume_change, c.energy_change, c.pv_work = Float64(r[10]), Float64(r[11]), Float64(r[12])
    return c
end

function restore_pressure_control!(c::StochasticCellRescalingState, r::AbstractVector{<:Real})
    (length(r) == 4 && r[1] == _CR_RECORD) || throw(ArgumentError("not a C-rescale barostat record"))
    reinterpret(UInt64, Float64(r[2])) == c.seed || throw(ArgumentError("barostat record seed does not match the descriptor"))
    c.events = Int(r[3])
    c.volume_change = Float64(r[4])
    return c
end

pressure_control_record(c::MonteCarloBarostatSpec) =
    Float64[_DMC_RECORD, reinterpret(Float64, c.seed), c.attempts, c.accepts, c.rejected_domain,
            c.attempts_xy, c.accepts_xy, c.attempts_z, c.accepts_z,
            c.batch_attempts_xy, c.batch_accepts_xy, c.batch_attempts_z, c.batch_accepts_z,
            c.dV_max_xy, c.dV_max_z, c.volume_change, c.energy_change, c.pv_work]

function restore_pressure_control!(c::MonteCarloBarostatSpec, r::AbstractVector{<:Real})
    (length(r) == 18 && r[1] == _DMC_RECORD) || throw(ArgumentError("not a device Monte Carlo barostat record"))
    reinterpret(UInt64, Float64(r[2])) == c.seed || throw(ArgumentError("barostat record seed does not match the descriptor"))
    c.attempts, c.accepts, c.rejected_domain = Int(r[3]), Int(r[4]), Int(r[5])
    c.attempts_xy, c.accepts_xy, c.attempts_z, c.accepts_z = Int(r[6]), Int(r[7]), Int(r[8]), Int(r[9])
    c.batch_attempts_xy, c.batch_accepts_xy, c.batch_attempts_z, c.batch_accepts_z = Int(r[10]), Int(r[11]), Int(r[12]), Int(r[13])
    c.dV_max_xy, c.dV_max_z = Float64(r[14]), Float64(r[15])
    c.volume_change, c.energy_change, c.pv_work = Float64(r[16]), Float64(r[17]), Float64(r[18])
    return c
end
