# ------------------------------------------------------------------
# Ring-Polymer Molecular Dynamics (PIMD / RPMD / TRPMD) types,
# exact orthogonal normal-mode transforms, propagators, and
# Markland-Manolopoulos ring-polymer contraction matrices.
# ------------------------------------------------------------------

const PIMD_MODES = (:pile_l, :pile_g, :trpmd, :rpmd)
const PIMD_PROPAGATORS = (:exact, :cayley)
const PIMD_FAST_BEADS = (4, 6, 8, 12, 16, 24, 32, 64)

include("NormalModeFFT.jl")

"""
    RingPolymerSpec(; n_beads, temperature, mode=:pile_l, tau_centroid=1.0,
                      trpmd_lambda=0.5, pile_lambda=1.0, n_contract=0,
                      hbar=1.0, kB=1.0, propagator=:exact, seed=0x50494d4400000001)

Unit-system-agnostic specification for Path-Integral MD (`:pile_l`, `:pile_g`),
Thermostatted RPMD (`:trpmd`), and microcanonical RPMD (`:rpmd`), with optional
Markland-Manolopoulos ring-polymer contraction (`1 <= n_contract < n_beads`).

Thermal energy is `kT = kB * temperature` and ring-polymer spring frequency is
`ω_P = n_beads * kT / hbar`. Set `kB = 1.0, hbar = 1.0` for reduced units, or
supply physical `kB` and `hbar` in any consistent unit system.
"""
struct RingPolymerSpec
    n_beads::Int
    temperature::Float64
    mode::Symbol
    tau_centroid::Float64
    trpmd_lambda::Float64
    pile_lambda::Float64
    n_contract::Int
    hbar::Float64
    kB::Float64
    propagator::Symbol
    seed::UInt64
end

function RingPolymerSpec(; n_beads::Integer,
                           temperature::Real,
                           mode::Symbol=:pile_l,
                           tau_centroid::Real=1.0,
                           trpmd_lambda::Real=0.5,
                           pile_lambda::Real=1.0,
                           n_contract::Integer=0,
                           hbar::Real=1.0,
                           kB::Real=1.0,
                           propagator::Symbol=:exact,
                           seed::Integer=0x5049_4d44_0000_0001)
    P = Int(n_beads)
    P >= 1 || throw(ArgumentError("RingPolymerSpec n_beads must be >= 1; got $P."))
    temp = Float64(temperature)
    isfinite(temp) && temp > 0.0 ||
        throw(ArgumentError("RingPolymerSpec temperature must be finite and positive; got $temperature."))
    mode in PIMD_MODES ||
        throw(ArgumentError("RingPolymerSpec mode must be one of $(PIMD_MODES); got :$mode."))
    tau_c = Float64(tau_centroid)
    (tau_c > 0.0 || tau_c == 0.0) && !isnan(tau_c) ||
        throw(ArgumentError("RingPolymerSpec tau_centroid must be nonnegative (or Inf); got $tau_centroid."))
    tr_lam = Float64(trpmd_lambda)
    isfinite(tr_lam) && tr_lam >= 0.0 ||
        throw(ArgumentError("RingPolymerSpec trpmd_lambda must be finite and >= 0; got $trpmd_lambda."))
    pl_lam = Float64(pile_lambda)
    isfinite(pl_lam) && pl_lam >= 0.0 ||
        throw(ArgumentError("RingPolymerSpec pile_lambda must be finite and >= 0; got $pile_lambda."))
    Pc = Int(n_contract)
    (Pc == 0 || (1 <= Pc < P)) ||
        throw(ArgumentError("RingPolymerSpec n_contract must be 0 or satisfy 1 <= n_contract < n_beads ($P); got $Pc."))
    hb = Float64(hbar)
    isfinite(hb) && hb > 0.0 ||
        throw(ArgumentError("RingPolymerSpec hbar must be finite and positive; got $hbar."))
    kb = Float64(kB)
    isfinite(kb) && kb > 0.0 ||
        throw(ArgumentError("RingPolymerSpec kB must be finite and positive; got $kB."))
    propagator in PIMD_PROPAGATORS ||
        throw(ArgumentError("RingPolymerSpec propagator must be one of $(PIMD_PROPAGATORS); got :$propagator."))
    return RingPolymerSpec(P, temp, mode, tau_c, tr_lam, pl_lam, Pc, hb, kb, propagator, UInt64(seed))
end

@inline pimd_kT(spec::RingPolymerSpec) = spec.kB * spec.temperature
@inline ring_polymer_omega_p(spec::RingPolymerSpec) = spec.n_beads * pimd_kT(spec) / spec.hbar

"""
    normal_mode_frequencies(spec::RingPolymerSpec) -> Vector{Float64}

Exact free ring-polymer normal-mode angular frequencies
`ω_k = 2 ω_P sin(π k / P)` for `k = 0, ..., P - 1` (1-based indexing `k + 1`).
"""
function normal_mode_frequencies(spec::RingPolymerSpec)
    P = spec.n_beads
    ωP = ring_polymer_omega_p(spec)
    ω = Vector{Float64}(undef, P)
    @inbounds for k in 0:(P - 1)
        ω[k + 1] = k == 0 ? 0.0 : 2.0 * ωP * sin(π * k / P)
    end
    return ω
end

"""
    normal_mode_matrix(P::Integer, ::Type{T}=Float64) -> Matrix{T}

Orthogonal `P × P` real DFT matrix `C` (`C' * C == I_P`) mapping normal-mode
coordinates `q_nm` to bead coordinates `q = C * q_nm` (and `q_nm = C' * q`),
following Ceriotti et al. (J. Chem. Phys. 133, 124104, 2010):
- column `1` (`k = 0`): centroid `1/√P`
- column `k + 1` (`1 <= k <= floor((P-1)/2)`): cosine `√(2/P) cos(2π j k / P)`
- column `P - k + 1`: sine `√(2/P) sin(2π j k / P)`
- column `P÷2 + 1` (even `P`): Nyquist `(-1)^j / √P`.
"""
function normal_mode_matrix(P::Integer, ::Type{T}=Float64) where {T<:AbstractFloat}
    P >= 1 || throw(ArgumentError("n_beads must be >= 1; got $P."))
    C = Matrix{Float64}(undef, P, P)
    inv_sqrtP = inv(sqrt(Float64(P)))
    sqrt_2P = sqrt(2.0 / Float64(P))
    half = (P - 1) ÷ 2
    @inbounds for j in 0:(P - 1)
        C[j + 1, 1] = inv_sqrtP
        for k in 1:half
            θ = (2.0 * π * j * k) / P
            s, c = sincos(θ)
            C[j + 1, k + 1] = sqrt_2P * c
            C[j + 1, P - k + 1] = sqrt_2P * s
        end
        if iseven(P)
            C[j + 1, (P ÷ 2) + 1] = iseven(j) ? inv_sqrtP : -inv_sqrtP
        end
    end
    return T === Float64 ? C : T.(C)
end

"""
    normal_mode_propagator(spec::RingPolymerSpec, h::Real, ::Type{T}=Float64)
        -> (r11, r12, r21, r22)

Precomputed `2×2` symplectic free ring-polymer normal-mode propagation matrices
over step `h` (`h = dt/2` for BAOAB `A(dt/2)`). Supports both `:exact`
trigonometric evolution and `:cayley` (Korol-Bou-Rabee-Miller 2019).
"""
function normal_mode_propagator(spec::RingPolymerSpec, h::Real, ::Type{T}=Float64) where {T<:AbstractFloat}
    hf = Float64(h)
    ω = normal_mode_frequencies(spec)
    P = length(ω)
    r11 = Vector{T}(undef, P); r12 = Vector{T}(undef, P)
    r21 = Vector{T}(undef, P); r22 = Vector{T}(undef, P)
    @inbounds for k in 1:P
        wk = ω[k]
        if wk == 0.0
            r11[k] = one(T); r12[k] = T(hf); r21[k] = zero(T); r22[k] = one(T)
        elseif spec.propagator === :exact
            s, c = sincos(wk * hf)
            r11[k] = T(c); r12[k] = T(s / wk); r21[k] = T(-wk * s); r22[k] = T(c)
        else # :cayley
            a = 0.5 * wk * hf
            d = 1.0 + a * a
            diag = (1.0 - a * a) / d
            r11[k] = T(diag); r12[k] = T(hf / d); r21[k] = T(-(wk * wk * hf) / d); r22[k] = T(diag)
        end
    end
    return r11, r12, r21, r22
end

"""
    normal_mode_thermostat_coeffs(spec::RingPolymerSpec, dt::Real, ::Type{T}=Float64)
        -> (c1, c2, c_centroid)

Compute full-step `O(dt)` Ornstein-Uhlenbeck thermostat coefficients `(c1, c2)`
for each normal mode `k = 0..P-1` and the `:pile_g` centroid CSVR decay factor
`c_centroid = exp(-dt / tau_centroid)`.
"""
function normal_mode_thermostat_coeffs(spec::RingPolymerSpec, dt::Real, ::Type{T}=Float64) where {T<:AbstractFloat}
    dtf = Float64(dt)
    ω = normal_mode_frequencies(spec)
    P = length(ω)
    c1 = Vector{T}(undef, P)
    c2 = Vector{T}(undef, P)
    c_centroid = 1.0
    @inbounds for k in 1:P
        γ = if k == 1
            if spec.mode === :pile_l && isfinite(spec.tau_centroid) && spec.tau_centroid > 0.0
                inv(spec.tau_centroid)
            else
                if spec.mode === :pile_g && isfinite(spec.tau_centroid) && spec.tau_centroid > 0.0
                    c_centroid = exp(-dtf / spec.tau_centroid)
                end
                0.0
            end
        elseif spec.mode === :rpmd
            0.0
        elseif spec.mode === :trpmd
            2.0 * spec.trpmd_lambda * ω[k]
        else # :pile_l or :pile_g
            2.0 * spec.pile_lambda * ω[k]
        end
        if γ > 0.0
            e = exp(-γ * dtf)
            c1[k] = T(e)
            c2[k] = T(sqrt(max(0.0, 1.0 - e * e)))
        else
            c1[k] = one(T)
            c2[k] = zero(T)
        end
    end
    return c1, c2, c_centroid
end

"""
    contraction_matrix(P::Integer, Pc::Integer, ::Type{T}=Float64) -> (T_contract, T_project)

Markland-Manolopoulos ring-polymer contraction matrix `T_contract` (`Pc × P`)
mapping `P` full beads to `Pc` contracted beads (`q_c = T_contract * q`) via
low-frequency normal-mode truncation, together with the exact conservative force
projection matrix `T_project = (P / Pc) * T_contract'` (`P × Pc`) so that
`F_slow = T_project * F_c` is the exact negative gradient of
`U_eff = (P / Pc) * ∑_{c=1}^{Pc} V_slow(q_c)`.
"""
function contraction_matrix(P::Integer, Pc::Integer, ::Type{T}=Float64) where {T<:AbstractFloat}
    1 <= Pc <= P || throw(ArgumentError("contraction_matrix requires 1 <= Pc <= P; got Pc=$Pc, P=$P."))
    CP = normal_mode_matrix(P, Float64)
    CPc = normal_mode_matrix(Pc, Float64)
    S = zeros(Float64, Pc, P)
    α = sqrt(Float64(Pc) / Float64(P))
    S[1, 1] = α
    half = (Pc - 1) ÷ 2
    @inbounds for k in 1:half
        S[k + 1, k + 1] = α
        S[Pc - k + 1, P - k + 1] = α
    end
    if iseven(Pc)
        S[(Pc ÷ 2) + 1, (Pc ÷ 2) + 1] = α
    end
    Tc64 = CPc * S * transpose(CP)
    Tp64 = (Float64(P) / Float64(Pc)) * transpose(Tc64)
    return (T === Float64 ? Tc64 : T.(Tc64)), (T === Float64 ? Matrix{Float64}(Tp64) : T.(Tp64))
end

"""
    RingPolymerState{T,D,M,V}

Contiguous `(N, P)` ring-polymer state storing per-bead coordinates, velocities,
and forces on CPU (`Matrix{T}`) or GPU (`CuMatrix{T}`), precomputed normal-mode
rotation and thermostat tables, and optional Markland-Manolopoulos contraction
matrices and buffers.
"""
mutable struct RingPolymerState{T<:AbstractFloat,D,M<:AbstractMatrix{T},V<:AbstractVector{T},S<:AbstractVector{Float64},U<:AbstractVector{UInt64}}
    spec::RingPolymerSpec
    rx::M; ry::M; rz::M
    vx::M; vy::M; vz::M
    fx::M; fy::M; fz::M
    mass::V
    inv_mass::V
    box::NTuple{D,T}
    omega::Vector{Float64}
    C_nm::M
    tw_cos::V
    tw_sin::V
    fft_smooth::Bool
    fft_n4::Int32
    fft_n2::Int32
    fft_n3::Int32
    r11::V; r12::V; r21::V; r22::V
    c1::V; c2::V
    c_centroid::Float64
    dt_cached::Float64
    T_contract::M
    T_project::M
    rx_c::M; ry_c::M; rz_c::M
    fx_c::M; fy_c::M; fz_c::M
    step::Int
    step_dev::U
    kick_pending::Bool
    kick_dt::Float64
    fast_rng::Bool
    bead_energies::Vector{Float64}
    bead_virials::Vector{Float64}
    slow_energies::Vector{Float64}
    slow_virials::Vector{Float64}
    scratch_f64::S
    graph_cache::Dict{Any,Any}
end

function _pimd_mass_vectors(::Type{T}, N::Int, mass) where {T<:AbstractFloat}
    if mass isa Real
        m = Float64(mass)
        isfinite(m) && m > 0.0 || throw(ArgumentError("mass must be finite and positive; got $mass."))
        return fill(T(m), N), fill(T(inv(m)), N)
    end
    mv = T.(collect(mass))
    length(mv) == N || throw(DimensionMismatch("mass length ($(length(mv))) != N ($N)."))
    all(m -> isfinite(m) && m > zero(T), mv) ||
        throw(ArgumentError("All particle masses must be finite and positive."))
    return mv, T.(inv.(Float64.(mv)))
end

function RingPolymerState(spec::RingPolymerSpec, N::Integer, D::Integer, ::Type{T}=Float64;
                          mass=1.0, box=ntuple(_ -> T(Inf), Int(D)), dt::Real=0.001,
                          device::Bool=false, fast_rng::Bool=(T === Float32)) where {T<:AbstractFloat}
    Ni = Int(N); Di = Int(D)
    Ni >= 1 || throw(ArgumentError("RingPolymerState requires N >= 1; got $Ni."))
    Di in (2, 3) || throw(ArgumentError("RingPolymerState supports 2D or 3D; got D=$Di."))
    length(box) == Di || throw(ArgumentError("box must have length $Di."))
    box_t = ntuple(d -> T(box[d]), Di)
    P = spec.n_beads
    Pc = spec.n_contract
    m_h, im_h = _pimd_mass_vectors(T, Ni, mass)
    ω = normal_mode_frequencies(spec)
    C_h = normal_mode_matrix(P, T)
    is_sm, n4, n2, n3 = _pimd_fft_factors(P)
    tw_c_h, tw_s_h = _pimd_twiddle_tables(P, T)
    r11_h, r12_h, r21_h, r22_h = normal_mode_propagator(spec, 0.5 * Float64(dt), T)
    c1_h, c2_h, c_cent = normal_mode_thermostat_coeffs(spec, Float64(dt), T)
    Tc_h, Tp_h = Pc > 0 ? contraction_matrix(P, Pc, T) : (zeros(T, 0, 0), zeros(T, 0, 0))
    rz_rows = Di == 3 ? Ni : 0
    rz_cols = Di == 3 ? P : 0
    rzc_cols = (Di == 3 && Pc > 0) ? Pc : 0
    arr_m(r, c) = device ? CUDA.zeros(T, r, c) : zeros(T, r, c)
    up_m(a) = device ? CUDA.CuArray(a) : a
    up_v(a) = device ? CUDA.CuArray(a) : a
    scratch = device ? CUDA.zeros(Float64, 4) : zeros(Float64, 4)
    step_dev = device ? CUDA.zeros(UInt64, 1) : zeros(UInt64, 1)
    return RingPolymerState(
        spec,
        arr_m(Ni, P), arr_m(Ni, P), arr_m(rz_rows, rz_cols),
        arr_m(Ni, P), arr_m(Ni, P), arr_m(rz_rows, rz_cols),
        arr_m(Ni, P), arr_m(Ni, P), arr_m(rz_rows, rz_cols),
        up_v(m_h), up_v(im_h), box_t, ω, up_m(C_h),
        up_v(tw_c_h), up_v(tw_s_h), is_sm, n4, n2, n3,
        up_v(r11_h), up_v(r12_h), up_v(r21_h), up_v(r22_h),
        up_v(c1_h), up_v(c2_h), c_cent, Float64(dt),
        up_m(Tc_h), up_m(Tp_h),
        arr_m(Pc > 0 ? Ni : 0, Pc), arr_m(Pc > 0 ? Ni : 0, Pc), arr_m(Pc > 0 ? rz_rows : 0, rzc_cols),
        arr_m(Pc > 0 ? Ni : 0, Pc), arr_m(Pc > 0 ? Ni : 0, Pc), arr_m(Pc > 0 ? rz_rows : 0, rzc_cols),
        0, step_dev, false, Float64(dt), fast_rng,
        zeros(Float64, P), zeros(Float64, P),
        zeros(Float64, Pc), zeros(Float64, Pc), scratch, Dict{Any,Any}(),
    )
end

n_atoms(st::RingPolymerState) = size(st.rx, 1)
n_beads(st::RingPolymerState) = size(st.rx, 2)
spatial_dim(::RingPolymerState{T,D}) where {T,D} = D

"""
    update_propagator!(state::RingPolymerState, dt::Real) -> state

Recompute cached normal-mode rotation and thermostat tables whenever `dt` changes.
"""
function update_propagator!(st::RingPolymerState{T}, dt::Real) where {T}
    dtf = Float64(dt)
    isfinite(dtf) && dtf > 0.0 || throw(ArgumentError("dt must be finite and positive; got $dt."))
    st.dt_cached == dtf && return st
    r11_h, r12_h, r21_h, r22_h = normal_mode_propagator(st.spec, 0.5 * dtf, T)
    c1_h, c2_h, c_cent = normal_mode_thermostat_coeffs(st.spec, dtf, T)
    copyto!(st.r11, r11_h); copyto!(st.r12, r12_h)
    copyto!(st.r21, r21_h); copyto!(st.r22, r22_h)
    copyto!(st.c1, c1_h); copyto!(st.c2, c2_h)
    st.c_centroid = c_cent
    st.dt_cached = dtf
    empty!(st.graph_cache)
    return st
end
