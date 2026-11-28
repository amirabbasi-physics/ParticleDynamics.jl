# =========================
#   Reciprocal-Space Multiple Time Stepping (`BAOAB-RESPA` / `r-RESPA`) Guard & Config
# =========================
# Automated physics-grounded resonance guard and `EngineConfig` builder for
# reciprocal-space multiple time stepping (`mts_mesh_interval = M >= 1`), based
# on Morrone et al. (2010), Lagardère et al. (2019), Plé et al. (2023), and
# GROMACS 2024-2026 MTS guidelines.

const _RESPA_VALID_INTEGRATORS = (:baoab, :gsm, :nve, :csvr, :nhc)
const _RESPA_DAMPED_INTEGRATORS = (:baoab, :gsm)
const _RESPA_VALID_TIME_UNITS = (:ps, :fs, :reduced)

"""
    RespaStabilityReport

Diagnostic report returned by [`check_respa_stability`](@ref) assessing the
linear stability and parametric-resonance safety of reciprocal-space multiple
time stepping (`mts_mesh_interval = M`).

# Fields
- `safe::Bool`: `true` when the outer timestep lies within the validated
  stability window for the selected integrator, constraints, and cutoff.
- `mts_interval::Int`: reciprocal-space evaluation interval `M >= 1`.
- `inner_dt::Float64`: fast-force inner timestep `dt` (in caller's `time_unit`).
- `outer_dt::Float64`: slow-force outer timestep `M * dt` (in caller's `time_unit`).
- `fastest_period::Float64`: estimated shortest physical oscillation period
  `T_min` of unconstrained degrees of freedom (in caller's `time_unit`).
- `nyquist_limit::Float64`: Nyquist barrier `T_min / 2` (in caller's `time_unit`).
- `regime::Symbol`: one of `:single_timestep`, `:safe_gold_standard`,
  `:safe_damped_baoab`, `:caution_stiff_recip`, or `:unsafe_resonance`.
- `warnings::Vector{String}`: non-empty list of physical warnings and caveats.
- `recommendation::String`: actionable guidance for production settings.
"""
struct RespaStabilityReport
    safe::Bool
    mts_interval::Int
    inner_dt::Float64
    outer_dt::Float64
    fastest_period::Float64
    nyquist_limit::Float64
    regime::Symbol
    warnings::Vector{String}
    recommendation::String
end

function Base.show(io::IO, r::RespaStabilityReport)
    status = r.safe ? "SAFE" : "UNSAFE"
    print(io, "RespaStabilityReport(", status, ", regime=:", r.regime,
          ", M=", r.mts_interval, ", inner_dt=", round(r.inner_dt; sigdigits=4),
          ", outer_dt=", round(r.outer_dt; sigdigits=4),
          ", nyquist=", round(r.nyquist_limit; sigdigits=4), ")")
end

function _validate_respa_inputs(dt::Real, mts_mesh_interval::Integer, real_cutoff::Real,
                                integrator::Symbol, hmr_mass::Real, time_unit::Symbol)
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("dt must be finite and positive; got $(dt)."))
    M = Int(mts_mesh_interval)
    M >= 1 || throw(ArgumentError("mts_mesh_interval must be >= 1; got $(mts_mesh_interval)."))
    rc = Float64(real_cutoff)
    (isfinite(rc) && rc > 0.0) ||
        throw(ArgumentError("real_cutoff must be finite and positive; got $(real_cutoff)."))
    hmr = Float64(hmr_mass)
    (isfinite(hmr) && hmr >= 1.0) ||
        throw(ArgumentError("hmr_mass must be finite and >= 1.0; got $(hmr_mass)."))
    time_unit in _RESPA_VALID_TIME_UNITS ||
        throw(ArgumentError("time_unit must be :ps, :fs, or :reduced; got :$(time_unit)."))
    if !(integrator in _RESPA_VALID_INTEGRATORS)
        hint = integrator in (:brownian, :em, :baoa, :vv) ?
            " (overdamped Brownian, asymmetric BAOA, and GJF VV are incompatible with symmetric impulse RESPA)" : ""
        throw(ArgumentError("Unsupported RESPA integrator :$(integrator)$(hint). Use one of $(_RESPA_VALID_INTEGRATORS)."))
    end
    return dtf, M, rc, hmr
end

function _respa_stability_atomistic(dtf::Float64, M::Int, rc::Float64, integrator::Symbol,
                                    hydrogen_constrained::Bool, hmr::Float64,
                                    dispersion::Bool, to_fs::Float64)
    dt_fs = dtf * to_fs
    outer_fs = Float64(M) * dt_fs
    T_min_fs = hydrogen_constrained ? 19.6 : 10.0 * sqrt(hmr)
    nyq_fs = 0.5 * T_min_fs
    warnings = String[]

    if M == 1
        safe = dt_fs <= nyq_fs
        if !safe
            push!(warnings, "Single timestep $(round(dt_fs; digits=2)) fs exceeds Nyquist limit $(round(nyq_fs; digits=2)) fs.")
            rec = "Reduce dt below $(round(0.25 * T_min_fs; digits=2)) fs or enable hydrogen bond constraints."
            return RespaStabilityReport(false, M, dtf, Float64(M) * dtf, T_min_fs / to_fs, nyq_fs / to_fs,
                                        :unsafe_resonance, warnings, rec)
        end
        return RespaStabilityReport(true, M, dtf, Float64(M) * dtf, T_min_fs / to_fs, nyq_fs / to_fs,
                                    :single_timestep, warnings,
                                    "Single time step (mts_mesh_interval=1); reciprocal mesh evaluated every step.")
    end

    damped = integrator in _RESPA_DAMPED_INTEGRATORS
    stiff_disp = dispersion && rc < 0.80
    stiff_coul = !dispersion && rc < 0.85

    if hydrogen_constrained && hmr < 2.0 && dt_fs > 2.5
        push!(warnings, "Inner timestep $(round(dt_fs; digits=2)) fs exceeds standard 2.0-2.5 fs H-constrained window without HMR (hmr_mass=$(hmr)); enable HMR (3-4 Da) or reduce dt.")
    elseif !hydrogen_constrained && dt_fs > 1.25 * sqrt(hmr)
        push!(warnings, "Inner timestep $(round(dt_fs; digits=2)) fs is large for unconstrained hydrogen stretches (T_min=$(round(T_min_fs; digits=2)) fs).")
    end

    if stiff_disp
        stiff_ratio = (0.90 / rc)^3
        push!(warnings, "Short-cutoff lattice dispersion (real_cutoff=$(rc) nm < 0.80 nm) stiffens reciprocal dispersion curvature by ~$(round(stiff_ratio; digits=2))x relative to 0.90 nm.")
    elseif stiff_coul && outer_fs > 5.0
        push!(warnings, "Short direct-space cutoff (real_cutoff=$(rc) nm < 0.85 nm) increases reciprocal-space force stiffness at outer_dt=$(round(outer_fs; digits=2)) fs.")
    end

    safe = true
    regime = :safe_gold_standard
    recommendation = ""

    if dt_fs > nyq_fs
        safe = false
        regime = :unsafe_resonance
        push!(warnings, "Inner timestep $(round(dt_fs; digits=2)) fs exceeds Nyquist limit $(round(nyq_fs; digits=2)) fs.")
        recommendation = "Reduce inner dt or enable hydrogen bond constraints."
    elseif !hydrogen_constrained
        undamped_lim = 2.5 * sqrt(hmr)
        damped_lim = 4.0 * sqrt(hmr)
        gold_lim = 2.0 * sqrt(hmr)
        eff_lim = damped ? (stiff_disp ? min(damped_lim, 3.0 * sqrt(hmr)) : damped_lim) : undamped_lim
        if outer_fs > eff_lim
            safe = false
            regime = :unsafe_resonance
            push!(warnings, "Unconstrained H stretches (T_min=$(round(T_min_fs; digits=1)) fs) excite RESPA resonance at outer_dt=$(round(outer_fs; digits=2)) fs > $(round(eff_lim; digits=2)) fs for :$(integrator).")
            recommendation = "Constrain H-bonds (SETTLE/SHAKE/ConstraintClusters), reduce mts_mesh_interval to 1, or keep outer_dt <= $(round(eff_lim; digits=2)) fs."
        elseif stiff_disp && outer_fs > gold_lim
            safe = true
            regime = :caution_stiff_recip
            recommendation = "Valid with caution; increase real_cutoff >= 0.85 nm or constrain H-bonds for wider RESPA margin."
        elseif outer_fs <= gold_lim
            safe = true
            regime = :safe_gold_standard
            recommendation = "Safe unconstrained-H RESPA regime; enabling H-constraints unlocks larger dt."
        else
            safe = true
            regime = :safe_damped_baoab
            recommendation = "Safe Langevin-damped RESPA regime for unconstrained H; monitor temperature equipartition."
        end
    else
        if !damped
            eff_lim = stiff_disp ? 4.5 : 5.0
            if outer_fs > eff_lim
                safe = false
                regime = :unsafe_resonance
                push!(warnings, "Undamped/globally-thermostatted :$(integrator) hits impulse RESPA resonance above $(round(eff_lim; digits=1)) fs (outer_dt=$(round(outer_fs; digits=2)) fs).")
                recommendation = "Use :baoab (Langevin-damped BAOAB-RESPA, safe up to 8.5 fs with real_cutoff >= 0.85 nm), or keep outer_dt <= $(round(eff_lim; digits=1)) fs (e.g. 2 fs / M=2)."
            elseif stiff_disp && outer_fs > 4.0
                safe = true
                regime = :caution_stiff_recip
                recommendation = "Near reciprocal dispersion stiffness bound for :$(integrator); prefer real_cutoff >= 0.85 nm or outer_dt <= 4.0 fs."
            else
                safe = true
                regime = :safe_gold_standard
                recommendation = "Gold-standard symplectic r-RESPA regime (outer_dt=$(round(outer_fs; digits=2)) fs <= $(round(eff_lim; digits=1)) fs)."
            end
        elseif stiff_disp
            if outer_fs > 6.5
                safe = false
                regime = :unsafe_resonance
                push!(warnings, "Short-cutoff LJPME/DispersionESP (real_cutoff=$(rc) nm < 0.80 nm) exceeds damped BAOAB-RESPA stability bound (outer_dt=$(round(outer_fs; digits=2)) fs > 6.5 fs).")
                recommendation = "Increase real_cutoff >= 0.85 nm for 4 fs / 8 fs HMR BAOAB-RESPA with lattice dispersion, or reduce outer_dt <= 6.5 fs (e.g. mts_mesh_interval=1 or dt=0.002 ps)."
            elseif outer_fs > 4.5
                safe = true
                regime = :caution_stiff_recip
                recommendation = "Usable damped BAOAB-RESPA with short-cutoff dispersion; increasing real_cutoff >= 0.85 nm improves stability margin."
            else
                safe = true
                regime = :safe_gold_standard
                recommendation = "Safe gold-standard BAOAB-RESPA regime (outer_dt=$(round(outer_fs; digits=2)) fs <= 4.5 fs)."
            end
        else
            eff_lim = stiff_coul ? 7.5 : 8.5
            if outer_fs > eff_lim
                safe = false
                regime = :unsafe_resonance
                push!(warnings, "Outer timestep $(round(outer_fs; digits=2)) fs exceeds damped BAOAB-RESPA stability limit ($(round(eff_lim; digits=1)) fs for real_cutoff=$(rc) nm).")
                recommendation = "Reduce mts_mesh_interval or dt so outer_dt <= $(round(eff_lim; digits=1)) fs (and real_cutoff >= 0.85 nm for 8 fs outer steps)."
            elseif outer_fs > 5.0
                if stiff_coul
                    safe = true
                    regime = :caution_stiff_recip
                    recommendation = "Usable damped BAOAB-RESPA, but real_cutoff=$(rc) nm < 0.85 nm stiffens reciprocal forces; prefer real_cutoff >= 0.85 nm."
                else
                    safe = true
                    regime = :safe_damped_baoab
                    recommendation = "Safe Langevin-damped BAOAB-RESPA regime (outer_dt=$(round(outer_fs; digits=2)) fs <= 8.5 fs, real_cutoff=$(rc) nm >= 0.85 nm)."
                end
            else
                safe = true
                regime = :safe_gold_standard
                recommendation = "Gold-standard BAOAB-RESPA regime (outer_dt=$(round(outer_fs; digits=2)) fs <= 5.0 fs)."
            end
        end
    end

    return RespaStabilityReport(safe, M, dtf, Float64(M) * dtf, T_min_fs / to_fs, nyq_fs / to_fs,
                                regime, warnings, recommendation)
end

function _respa_stability_reduced(dtf::Float64, M::Int, rc::Float64, integrator::Symbol,
                                  hydrogen_constrained::Bool, dispersion::Bool)
    T_min = hydrogen_constrained ? 0.30 : 0.20
    nyq = 0.5 * T_min
    outer = Float64(M) * dtf
    warnings = String[]
    if M == 1
        safe = dtf <= nyq
        regime = safe ? :single_timestep : :unsafe_resonance
        safe || push!(warnings, "Reduced timestep $(dtf) exceeds Nyquist limit $(nyq).")
        rec = safe ? "Single time step (mts_mesh_interval=1)." : "Reduce dt below $(round(0.25 * T_min; sigdigits=3))."
        return RespaStabilityReport(safe, M, dtf, outer, T_min, nyq, regime, warnings, rec)
    end

    damped = integrator in _RESPA_DAMPED_INTEGRATORS
    stiff_disp = dispersion && rc < 2.2
    stiff_disp && push!(warnings, "Short reduced dispersion cutoff (real_cutoff=$(rc) < 2.2) stiffens reciprocal dispersion forces.")
    undamped_lim = (stiff_disp ? 0.22 : 0.25) * T_min
    damped_lim = (stiff_disp ? 0.32 : 0.42) * T_min

    if dtf > nyq
        push!(warnings, "Reduced inner timestep $(dtf) exceeds Nyquist limit $(nyq).")
        return RespaStabilityReport(false, M, dtf, outer, T_min, nyq, :unsafe_resonance, warnings,
                                    "Reduce inner dt below $(round(0.25 * T_min; sigdigits=3)).")
    elseif !damped
        if outer > undamped_lim
            push!(warnings, "Reduced outer_dt=$(round(outer; sigdigits=4)) exceeds undamped RESPA limit $(round(undamped_lim; sigdigits=4)) for :$(integrator).")
            return RespaStabilityReport(false, M, dtf, outer, T_min, nyq, :unsafe_resonance, warnings,
                                        "Use :baoab or keep outer_dt <= $(round(undamped_lim; sigdigits=4)).")
        end
        return RespaStabilityReport(true, M, dtf, outer, T_min, nyq, :safe_gold_standard, warnings,
                                    "Safe reduced-unit r-RESPA regime.")
    else
        if outer > damped_lim
            push!(warnings, "Reduced outer_dt=$(round(outer; sigdigits=4)) exceeds damped BAOAB-RESPA limit $(round(damped_lim; sigdigits=4)).")
            return RespaStabilityReport(false, M, dtf, outer, T_min, nyq, :unsafe_resonance, warnings,
                                        "Reduce mts_mesh_interval or dt so outer_dt <= $(round(damped_lim; sigdigits=4)).")
        elseif outer > undamped_lim
            regime = stiff_disp ? :caution_stiff_recip : :safe_damped_baoab
            rec = stiff_disp ? "Usable damped BAOAB-RESPA; prefer real_cutoff >= 2.2 for lattice dispersion." :
                               "Safe damped reduced-unit BAOAB-RESPA regime."
            return RespaStabilityReport(true, M, dtf, outer, T_min, nyq, regime, warnings, rec)
        else
            return RespaStabilityReport(true, M, dtf, outer, T_min, nyq, :safe_gold_standard, warnings,
                                        "Gold-standard reduced-unit BAOAB-RESPA regime.")
        end
    end
end

"""
    check_respa_stability(; dt, mts_mesh_interval=2, real_cutoff=0.9, integrator=:baoab,
                            hydrogen_constrained=true, hmr_mass=1.0, dispersion=false,
                            time_unit=:ps) -> RespaStabilityReport

Evaluate the resonance and linear stability safety of reciprocal-space multiple
time stepping (`BAOAB-RESPA` / `r-RESPA`) where the reciprocal mesh (Coulomb and
optional lattice dispersion) is evaluated every `mts_mesh_interval` steps with
outer timestep `outer_dt = mts_mesh_interval * dt`.

# Keywords
- `dt::Real`: inner (fast-force) timestep in `time_unit`.
- `mts_mesh_interval::Integer=2`: reciprocal-space evaluation cadence `M >= 1`.
- `real_cutoff::Real=0.9`: direct-space real cutoff (`nm` for `:ps`/`:fs`, `σ` for `:reduced`).
- `integrator::Symbol=:baoab`: one of `:baoab`, `:gsm`, `:nve`, `:csvr`, `:nhc`.
- `hydrogen_constrained::Bool=true`: whether X-H bonds / rigid water are constrained.
- `hmr_mass::Real=1.0`: hydrogen mass factor (`1.0` standard, `3.0`-`4.0` for HMR).
- `dispersion::Bool=false`: `true` when long-range `1/r⁶` lattice dispersion (`LJPME`/`DispersionESP`) is active.
- `time_unit::Symbol=:ps`: unit of `dt` (`:ps`, `:fs`, or `:reduced`).

# Stability Regimes
- `:safe_gold_standard`: e.g. `2 fs / 4 fs` (`M = 2`) for NVE, CSVR, NHC, or BAOAB with H-constraints.
- `:safe_damped_baoab`: e.g. `4 fs / 8 fs` (`M = 2`) with HMR and Langevin-damped `:baoab` at `real_cutoff >= 0.85 nm`.
- `:caution_stiff_recip`: usable but close to reciprocal force stiffening bounds (short cutoffs).
- `:unsafe_resonance`: outer timestep excites parametric impulse resonance (e.g. `> 5.0 fs` for NVE/CSVR, `> 8.5 fs` for BAOAB, `> 6.5 fs` for short-cutoff `LJPME` with `real_cutoff < 0.80 nm`, or `> 2.5 fs` for unconstrained H in NVE).
"""
function check_respa_stability(; dt::Real,
                                 mts_mesh_interval::Integer=2,
                                 real_cutoff::Real=0.9,
                                 integrator::Symbol=:baoab,
                                 hydrogen_constrained::Bool=true,
                                 hmr_mass::Real=1.0,
                                 dispersion::Bool=false,
                                 time_unit::Symbol=:ps)
    dtf, M, rc, hmr = _validate_respa_inputs(dt, mts_mesh_interval, real_cutoff, integrator, hmr_mass, time_unit)
    if time_unit === :reduced
        return _respa_stability_reduced(dtf, M, rc, integrator, hydrogen_constrained, dispersion)
    end
    to_fs = time_unit === :ps ? 1000.0 : 1.0
    return _respa_stability_atomistic(dtf, M, rc, integrator, hydrogen_constrained, hmr, dispersion, to_fs)
end

"""
    respa_engine_config(; mts_mesh_interval=2, dt, strict=true,
                          real_cutoff=0.9, integrator=:baoab,
                          hydrogen_constrained=true, hmr_mass=1.0,
                          dispersion=false, time_unit=:ps,
                          base=DeviceEngine.engine_config(), kwargs...) -> DeviceEngine.EngineConfig

Validate reciprocal-space multiple time stepping via [`check_respa_stability`](@ref)
and return a `DeviceEngine.EngineConfig` with `mts_mesh_interval` enabled.

When `strict=true` (default) and `report.safe == false`, throws an `ArgumentError`
explaining the resonance violation and recommended safe parameters. Additional
`EngineConfig` keyword overrides (such as `max_batch_steps` or `mesh_priority`)
are forwarded via `kwargs...`.
"""
function respa_engine_config(; mts_mesh_interval::Integer=2,
                               dt::Real,
                               strict::Bool=true,
                               real_cutoff::Real=0.9,
                               integrator::Symbol=:baoab,
                               hydrogen_constrained::Bool=true,
                               hmr_mass::Real=1.0,
                               dispersion::Bool=false,
                               time_unit::Symbol=:ps,
                               base::DeviceEngine.EngineConfig=DeviceEngine.engine_config(),
                               kwargs...)
    report = check_respa_stability(; dt, mts_mesh_interval, real_cutoff, integrator,
                                   hydrogen_constrained, hmr_mass, dispersion, time_unit)
    if strict && !report.safe
        reasons = isempty(report.warnings) ? "" : " " * join(report.warnings, " ")
        throw(ArgumentError(
            "Unsafe RESPA configuration (regime=:$(report.regime), M=$(report.mts_interval), " *
            "inner_dt=$(report.inner_dt), outer_dt=$(report.outer_dt) $(time_unit))." *
            reasons * " Recommendation: " * report.recommendation))
    end
    return DeviceEngine.engine_config(base; mts_mesh_interval=Int(mts_mesh_interval), kwargs...)
end
