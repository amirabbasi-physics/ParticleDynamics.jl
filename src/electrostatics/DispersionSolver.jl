# ==============================================================================
#   DispersionSpec and DispersionSolver (GPU 1/r⁶ Lattice Dispersion Engine)
# ==============================================================================

const DISPERSION_INFLUENCE_KINDS = (:spme, :p3m_ad, :c2_esp, :c2_esp_deconvolution)

"""
    DispersionSpec

Validated host-side description of a long-range `1/r⁶` lattice dispersion solver
(`DispersionPME` or `DispersionESP`). Uses analytic differentiation (`1` forward
and `1` inverse FFT per evaluation) and includes the mandatory `k = 0` mode in
both energy and diagonal global virial.
"""
struct DispersionSpec
    real_cutoff::Float64
    split::AbstractDispersionSplit
    window::AbstractWindow
    mesh::Union{Nothing,NTuple{3,Int}}
    mesh_spacing::Union{Nothing,Float64}
    influence::Symbol
    alias_order::Int
    real_space_modifier::Symbol
    lb_switch_fraction::Float64
end

function DispersionSpec(; real_cutoff::Real,
                          split::AbstractDispersionSplit,
                          window::AbstractWindow,
                          mesh=nothing,
                          mesh_spacing=nothing,
                          influence::Symbol,
                          alias_order::Integer=2,
                          real_space_modifier::Symbol=:none,
                          lb_switch_fraction::Real=0.85)
    isfinite(real_cutoff) && real_cutoff > 0 || throw(ArgumentError("Dispersion real_cutoff must be finite and positive."))
    influence in DISPERSION_INFLUENCE_KINDS || throw(ArgumentError("Unknown dispersion influence kind $(influence)."))
    if influence === :c2_esp || influence === :c2_esp_deconvolution
        split isa AnyProlateDispersionSplit &&
            (window isa C2ProlateWindow || window isa B2ProlateWindow) ||
            throw(ArgumentError("DispersionESP requires a C2 prolate dispersion split and a C2 prolate window."))
        isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
            throw(ArgumentError("Dispersion split cutoff $(split.cutoff) does not match real_cutoff $(real_cutoff)."))
        if window isa C2ProlateWindow
            window.order <= max_c2_prolate_order(window.shape) ||
                throw(ArgumentError("C2 prolate window width $(window.order) exceeds bandlimit bound $(max_c2_prolate_order(window.shape))."))
        end
    else
        split isa GaussianDispersionSplit && window isa BSplineWindow ||
            throw(ArgumentError("DispersionPME requires GaussianDispersionSplit and BSplineWindow."))
    end
    0 <= alias_order <= 6 || throw(ArgumentError("alias_order must lie in 0..6."))
    real_space_modifier in (:none, :potential_shift) ||
        throw(ArgumentError("Dispersion real_space_modifier must be :none or :potential_shift."))
    (isfinite(lb_switch_fraction) && 0.0 < lb_switch_fraction < 1.0) ||
        throw(ArgumentError("lb_switch_fraction must lie in (0, 1); got $(lb_switch_fraction)."))
    meshT = if mesh === nothing
        mesh_spacing === nothing && throw(ArgumentError("Provide either `mesh=(K1,K2,K3)` or `mesh_spacing`."))
        nothing
    else
        length(mesh) == 3 || throw(ArgumentError("Dispersion mesh must be 3D."))
        all(k -> k >= window_order(window), mesh) ||
            throw(ArgumentError("Every dispersion mesh dimension must be ≥ window order $(window_order(window))."))
        ntuple(i -> Int(mesh[i]), 3)
    end
    spacing = mesh_spacing === nothing ? nothing : Float64(mesh_spacing)
    spacing === nothing || (isfinite(spacing) && spacing > 0) ||
        throw(ArgumentError("Dispersion mesh_spacing must be finite and positive."))
    return DispersionSpec(Float64(real_cutoff), split, window, meshT, spacing,
                          influence, Int(alias_order), real_space_modifier, Float64(lb_switch_fraction))
end

function resolve_mesh(spec::DispersionSpec, box::NTuple{3,<:Real})
    spec.mesh === nothing || return spec.mesh
    h = spec.mesh_spacing::Float64
    P = window_order(spec.window)
    return ntuple(d -> _resolve_mesh_dim(ceil(Int, box[d] / h - 1e-9), P), 3)
end

mutable struct DispersionSolver{T,ST,W<:MeshWorkspace}
    spec::DispersionSpec
    rc2::T
    selfc::T                  # Φ₆(0); self energy per particle is +½ selfc · s6ᵢ²
    eshift::T                 # V_{6,s}(r_c) when real_space_modifier === :potential_shift
    zcoef::Float64            # ½ Φ̂₆(0) for the mandatory k = 0 mode
    s6total::Float64          # Σ s6ᵢ
    s6sq::Float64             # Σ s6ᵢ²
    bg::T                     # −zcoef · s6total / V (per-particle k = 0 potential factor)
    ubg::Float64              # −zcoef · s6total² / V (total k = 0 energy & diagonal virial)
    box::NTuple{3,Float64}
    stencil::ST
    ws::W
    exceptions::Vector{Tuple{Int32,Int32,Float64}}
    exo::CuArray{Int32,1}
    exj::CuArray{Int32,1}
    exs::CuArray{T,1}
    identity_order::CuArray{Int32,1}
    const compact_fft::Bool
    const smem_mesh::Bool
    influence_cache::Any
end

solver_mesh(s::DispersionSolver) = s.ws.mesh
gather_sets(::DispersionSolver) = true

function compute_dispersion_influence!(G::CuArray{Float64}, Vc::CuArray{Float64,2},
                                       spec::DispersionSpec, mesh::NTuple{3,Int},
                                       box::NTuple{3,Float64})
    K1, K2, K3 = mesh
    nmodes = _octant_modes(K1, K2, K3)
    threads = 128
    blocks = cld(nmodes, threads)
    keep = Any[]
    ewald = spec.influence in (:spme, :c2_esp_deconvolution)
    nmax_q = ewald ? 0 : spec.alias_order
    spectral = if spec.split isa GaussianDispersionSplit
        GaussianDispersionSpectral(spec.split.beta)
    else
        sp = spec.split::AnyProlateDispersionSplit
        kmax = _spectral_kmax_for_box(mesh, nmax_q, box)
        rq_h, wd_h = _dispersion_quadrature(sp, kmax)
        rq = CuArray(rq_h); wd = CuArray(wd_h)
        push!(keep, rq, wd)
        ProlateDispersionSpectral(sp.beta_ref, cudaconvert(rq), cudaconvert(wd))
    end
    # C = -1.0 because dispersion is attractive (-s6_i s6_j / r⁶)
    GC.@preserve keep begin
        if ewald
            D1 = CuArray(window_deconvolution(spec.window, K1))
            D2 = CuArray(window_deconvolution(spec.window, K2))
            D3 = CuArray(window_deconvolution(spec.window, K3))
            push!(keep, D1, D2, D3)
            @cuda threads=threads blocks=blocks _influence_ewald_kernel!(
                G, Vc, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), box, -1.0, spectral, Float64, Val(:full))
        else
            nmax = spec.alias_order
            U1 = CuArray(window_alias_table(spec.window, K1, nmax))
            U2 = CuArray(window_alias_table(spec.window, K2, nmax))
            U3 = CuArray(window_alias_table(spec.window, K3, nmax))
            push!(keep, U1, U2, U3)
            @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, -1.0, spectral,
                Int32(nmax), Val(false), Float64, Val(:full))
        end
        CUDA.synchronize()
    end
    return nothing
end

function _build_dispersion_influence_entry(s::DispersionSolver{T}, box_ref::NTuple{3,Float64},
                                           shrink_margin::Float64) where {T}
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    ewald = spec.influence in (:spme, :c2_esp_deconvolution)
    c2fast = !ewald && _use_c2fast_alias(spec, T)
    nmax = ewald ? 0 : (c2fast ? 2 : spec.alias_order)
    keep = Any[]
    kmax_table = Inf
    spectral = if spec.split isa GaussianDispersionSplit
        GaussianDispersionSpectral(spec.split.beta)
    else
        sp = spec.split::AnyProlateDispersionSplit
        lmin = ntuple(d -> min(box_ref[d], max(2.0 * sp.cutoff, shrink_margin * box_ref[d])), 3)
        kmax = _spectral_kmax_for_box(s.ws.mesh, nmax, lmin)
        rq_h, wd_h = _dispersion_quadrature(sp, kmax)
        rq = CuArray(rq_h); wd = CuArray(wd_h)
        exact = ProlateDispersionSpectral(sp.beta_ref, cudaconvert(rq), cudaconvert(wd))
        if T === Float32
            du = 0.05
            n = ceil(Int, sp.cutoff * kmax / du) + 4
            gd = CuVector{NTuple{2,Float32}}(undef, n); push!(keep, gd)
            GC.@preserve rq wd begin
                @cuda threads=128 blocks=cld(n, 128) _dispersion_table_f32_kernel!(gd, exact, sp.cutoff, du)
                CUDA.synchronize()
            end
            CUDA.unsafe_free!(rq); CUDA.unsafe_free!(wd)
            gpk0 = _phi6_hat_gauss_host(0.0, sp.beta_ref)[2] -
                   sum(wd_h[q] * (rq_h[q]^2) for q in eachindex(rq_h)) / 3.0
            kmax_table = (n - 2) * du / sp.cutoff
            FastTabulatedDispersionSpectral32(Float32(sp.cutoff), Float32(1.0 / du),
                                              Float32(sp.cutoff / du), Float32(gpk0), cudaconvert(gd))
        else
            # Float64: exact quadrature preserves full ~1e-15 accuracy across arbitrary NPT box changes.
            push!(keep, rq, wd)
            exact
        end
    end
    tables = if ewald
        (CuArray(T.(window_deconvolution(spec.window, K1))),
         CuArray(T.(window_deconvolution(spec.window, K2))),
         CuArray(T.(window_deconvolution(spec.window, K3))))
    else
        (CuArray(T.(window_alias_table(spec.window, K1, nmax))),
         CuArray(T.(window_alias_table(spec.window, K2, nmax))),
         CuArray(T.(window_alias_table(spec.window, K3, nmax))))
    end
    return (spectral=spectral, tables=tables, nmax=Int32(nmax), c2fast=c2fast, kmax_table=kmax_table, keep=keep)
end

function _dispersion_influence_tables(s::DispersionSolver{T}) where {T}
    c = s.influence_cache
    if c === nothing
        c = _build_dispersion_influence_entry(s, s.box, 0.45)
        s.influence_cache = c
    end
    return c
end

"""Ensure the cached device dispersion spectral table covers `box`; rebuilds on host if an
anisotropic NPT compression shrank any axis past the table domain. Returns `true` if rebuilt."""
function ensure_dispersion_influence_table!(s::DispersionSolver, box::NTuple{3,<:Real})
    c = _dispersion_influence_tables(s)
    isinf(c.kmax_table) && return false
    boxF = ntuple(d -> Float64(box[d]), 3)
    kneed = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), boxF)
    1.02 * kneed <= c.kmax_table && return false
    s.influence_cache = _build_dispersion_influence_entry(s, boxF, 0.70)
    return true
end

"""
    device_dispersion_influence!(solver, geom; launch=true, virial_mode=:full)

Dispersion influence function (and optionally virial coefficients) of `solver`
at the box in the device vector `geom`. `virial_mode` selects `:none` (G only),
`:trace` (G + scalar virial trace in `Vc[1:3, :] = tr/3`), or `:full`.
"""
function device_dispersion_influence!(s::DispersionSolver, geom; launch::Bool=true, virial_mode::Symbol=:full, G_out=s.ws.G)
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    c = _dispersion_influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        if geom isa Tuple
            ensure_dispersion_influence_table!(s, geom) && (c = _dispersion_influence_tables(s))
        else
            b = Array(view(geom, 1:3))
            ensure_dispersion_influence_table!(s, (Float64(b[1]), Float64(b[2]), Float64(b[3]))) && (c = _dispersion_influence_tables(s))
        end
    end
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = _octant_modes(K1, K2, K3); threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables
    R = eltype(G_out)
    K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    if spec.influence in (:spme, :c2_esp_deconvolution)
        if virial_mode === :none
            _launch_influence_ewald!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, R, Val(:none), launch, threads, blocks)
        elseif virial_mode === :trace
            _launch_influence_ewald!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, R, Val(:trace), launch, threads, blocks)
        else
            _launch_influence_ewald!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, R, Val(:full), launch, threads, blocks)
        end
    elseif c.c2fast
        if virial_mode === :none
            _launch_influence_c2fast!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, Val(:none), launch, threads, blocks)
        elseif virial_mode === :trace
            _launch_influence_c2fast!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, Val(:trace), launch, threads, blocks)
        else
            _launch_influence_c2fast!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, Val(:full), launch, threads, blocks)
        end
    else
        if virial_mode === :none
            _launch_influence_alias!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, c.nmax, Val(false), R, Val(:none), launch, threads, blocks)
        elseif virial_mode === :trace
            _launch_influence_alias!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, c.nmax, Val(false), R, Val(:trace), launch, threads, blocks)
        else
            _launch_influence_alias!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, c.nmax, Val(false), R, Val(:full), launch, threads, blocks)
        end
    end
    return nothing
end

function DispersionSolver(spec::DispersionSpec, ::Type{T}, box::NTuple{3,<:Real},
                          s6_weights::AbstractVector{<:Real},
                          exceptions::Vector{Tuple{Int32,Int32,Float64}},
                          slot_of::AbstractVector{<:Integer};
                          compact_fft::Bool=true,
                          smem_mesh::Bool=true) where {T<:AbstractFloat}
    boxF = ntuple(d -> Float64(box[d]), 3)
    2 * spec.real_cutoff < minimum(boxF) ||
        throw(ArgumentError("Dispersion real_cutoff=$(spec.real_cutoff) must be < half shortest box length $(minimum(boxF))."))
    window_resolved(spec.window, T) ||
        throw(ArgumentError("Dispersion prolate window is attenuated below $(T) Nyquist resolution; increase window shape or use Float64."))
    mesh = resolve_mesh(spec, boxF)
    ws = MeshWorkspace(T, mesh, false; compact_fft)
    N = length(s6_weights)
    slots = Tuple{Int32,Int32,Float64}[(Int32(slot_of[i]), Int32(slot_of[j]), sc) for (i, j, sc) in exceptions]
    exo, exj, exs = _exception_rows(T, N, slots)
    stencil = device_stencil(spec.window, T)
    esh = spec.real_space_modifier === :potential_shift ? T(dispersion_cutoff_energy(spec.split, spec.real_cutoff)) : zero(T)
    solver = DispersionSolver{T,typeof(stencil),typeof(ws)}(
        spec, T(spec.real_cutoff^2), T(dispersion_self_coefficient(spec.split)), esh,
        dispersion_zero_mode_coefficient(spec.split), 0.0, 0.0, zero(T), 0.0, boxF,
        stencil, ws, exceptions, exo, exj, exs, CuArray(Int32.(1:N)),
        compact_fft, smem_mesh, nothing)
    set_solver_dispersion_weights!(solver, s6_weights)
    refresh_geometry!(solver, boxF)
    return solver
end

function set_solver_dispersion_weights!(s::DispersionSolver{T}, s6_weights::AbstractVector{<:Real}) where {T}
    all(x -> isfinite(x) && x >= 0, s6_weights) || throw(ArgumentError("Dispersion √c6 weights must be finite and ≥ 0."))
    s.s6total = sum(Float64, s6_weights; init=0.0)
    s.s6sq = sum(x -> Float64(x)^2, s6_weights; init=0.0)
    _refresh_dispersion_zero_mode!(s)
    return s
end

function _refresh_dispersion_zero_mode!(s::DispersionSolver{T}) where {T}
    V = prod(s.box)
    s.bg = T(-s.zcoef * s.s6total / V)
    s.ubg = -s.zcoef * (s.s6total^2) / V
    return s
end

function refresh_geometry!(s::DispersionSolver{T}, box::NTuple{3,<:Real}) where {T}
    boxF = ntuple(d -> Float64(box[d]), 3)
    2 * s.spec.real_cutoff < minimum(boxF) ||
        throw(ArgumentError("Dispersion real_cutoff must stay below half the shortest box length."))
    s.box = boxF
    K1, K2, K3 = s.ws.mesh
    noct = _octant_modes(K1, K2, K3)
    G64 = CUDA.zeros(Float64, noct)
    V64 = CUDA.zeros(Float64, 6, noct)
    compute_dispersion_influence!(G64, V64, s.spec, s.ws.mesh, boxF)
    copyto!(s.ws.G, T.(G64))
    copyto!(s.ws.Vc, T.(V64))
    CUDA.unsafe_free!(G64)
    CUDA.unsafe_free!(V64)
    s.influence_cache = nothing
    _refresh_dispersion_zero_mode!(s)
    return s
end

function _add_or_store_global_virial_kernel!(Vg, acc, geom, zcoef_s6sq::Float64, add::Bool)
    i = threadIdx().x
    if i <= 6
        @inbounds L1, L2, L3 = map(Float64, Definitions.box_lengths(geom, Val(3)))
        ubg = -zcoef_s6sq / (L1 * L2 * L3)
        val = eltype(Vg)(acc[i + 1] + (i <= 3 ? ubg : 0.0))
        @inbounds Vg[i] = add ? Vg[i] + val : val
    end
    return
end

function _update_dispersion_global_virial!(Vglobal, s::DispersionSolver, geom; add::Bool=false)
    Lb = geom === nothing ? s.box : geom
    @cuda threads=6 blocks=1 _add_or_store_global_virial_kernel!(Vglobal, s.ws.acc, Lb, s.zcoef * (s.s6total^2), add)
    return nothing
end

# Dynamic k = 0 per-particle factor `-zcoef * s6total / V(geom)` when device barostat scales `geom`
function mesh_transform!(s::DispersionSolver{T}, rx, ry, rz, s6, compute_energy::Bool, order;
                         geom=nothing, part::Symbol=:all, perm=nothing, nsup=nothing,
                         virial::Bool=compute_energy, posq=nothing, s6_slot=nothing, bc=nothing) where {T}
    ws = s.ws
    K1, K2, K3 = Int32.(ws.mesh)
    Lb = geom === nothing ? T.(s.box) : geom
    N = length(rx)
    part === :clear && (fill!(ws.grid, zero(T)); return nothing)
    (part === :fft || part === :post_solve) && @goto transforms
    part === :spread_only || fill!(ws.grid, zero(T))
    P = _stencil_order(s.stencil)
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               (P == 4 || P == 5 || P == 6) && nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    if s.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
       _smem_mesh_dense(N, K1, K2, K3, P, _spread_tile_cap_int(T, P))
        nsmax = nref ÷ 64
        if nsmax > 0
            _launch_spread_supercluster!(ws.grid_flat, rx, ry, rz, s6, perm, nsup, Lb, K1, K2, K3, s.stencil, nsmax;
                                         posq=use_posq ? posq : nothing, s6_slot=use_posq ? s6_slot : nothing, bc=bc)
        end
    else
        @cuda threads=128 blocks=cld(N * MESH_LANES, 128) _spread_lines_kernel!(ws.grid_flat, rx, ry, rz, s6, order, Lb,
                                                                                K1, K2, K3, s.stencil, nothing)
    end
    (part === :spread || part === :spread_only) && return nothing
    @label transforms
    if s.compact_fft && ws.compact_fft !== nothing
        if part === :pre_solve
            _compact_fft_fwd_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat)
        elseif part === :post_solve
            _compact_fft_solve_bwd_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                           ws.G, ws.Vc, ws.acc, compute_energy; virial)
        else
            _compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                       ws.G, ws.Vc, ws.acc, compute_energy; virial)
        end
        return nothing
    end
    part === :post_solve || mul!(ws.spec, ws.plan_fwd, ws.grid)
    part === :pre_solve && return nothing
    nmodes = Int32(length(ws.spec_flat))
    compute_energy && fill!(ws.acc, 0.0)
    mthreads, mblocks = _launch1d(nmodes, 256)
    @cuda threads=mthreads blocks=mblocks _solve_kernel!(ws.spec_flat, ws.G, ws.Vc, ws.acc,
                                                         K1, K2, K3, Val(compute_energy))
    _c2r!(ws.grid, ws.plan_bwd, ws.spec)
    return nothing
end

function mesh_gather!(s::DispersionSolver{T}, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal,
                      compute_energy::Bool, order; geom=nothing, set::Bool=false, add_virial::Bool=false,
                      perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing,
                      f_scale::Real=1, launch::Bool=true) where {T}
    fs = f_scale == 1 ? nothing : T(f_scale)
    fs_tail = fs === nothing ? () : (fs,)
    ws = s.ws
    K1, K2, K3 = Int32.(ws.mesh)
    Lb = geom === nothing ? T.(s.box) : geom
    bg_v = -(s.zcoef * s.s6total)
    if s.smem_mesh && perm !== nothing && nsup !== nothing && _stencil_order(s.stencil) <= 8 && _smem_mesh_dense(length(rx), K1, K2, K3, _stencil_order(s.stencil), _gather_tile_cap_int(T, _stencil_order(s.stencil)))
        nsmax = length(perm) ÷ 64
        if nsmax > 0
            use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
                       length(posq) >= length(perm) && length(s6_slot) >= length(perm)
            _launch_gather_supercluster!(fx, fy, fz, Epot, rx, ry, rz, s6, perm, nsup, ws.grid_flat,
                Lb, K1, K2, K3, s.stencil, bg_v, nsmax, Val(compute_energy), Val(set);
                posq=use_posq ? posq : nothing, s6_slot=use_posq ? s6_slot : nothing, bc=bc, f_scale=fs, launch)
        end
    else
        k = @cuda launch=false _gather_ad_lines_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, s6, order, ws.grid_flat, Lb, K1, K2, K3, s.stencil,
            bg_v, Val(compute_energy), Val(set), fs_tail...)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, s6, order, ws.grid_flat, Lb, K1, K2, K3, s.stencil,
            bg_v, Val(compute_energy), Val(set), fs_tail...; threads=128, blocks=cld(length(rx) * MESH_LANES, 128))
    end
    compute_energy && launch && _update_dispersion_global_virial!(Vglobal, s, geom; add=add_virial)
    return nothing
end

dispersion_mesh_energy(s::DispersionSolver) = Array(view(s.ws.acc, 1:1))[1]
dispersion_self_energy(s::DispersionSolver) = 0.5 * Float64(s.selfc) * s.s6sq
dispersion_zero_mode_energy(s::DispersionSolver) = -s.zcoef * (s.s6total^2) / prod(s.box)

const _DISP_METHOD_CODE = Dict(:spme => 1.0, :p3m_ad => 2.0, :c2_esp => 3.0, :c2_esp_deconvolution => 4.0)

function _disp_settings_method_code(spec::DispersionSpec)
    if spec.split isa FewestPSWFC2DispersionSplit || spec.window isa B2ProlateWindow
        return spec.influence === :c2_esp ? 5.0 : 6.0
    end
    return _DISP_METHOD_CODE[spec.influence]
end

function dispersion_settings_record(s::DispersionSolver{T}) where {T}
    spec = s.spec
    shape = spec.split isa GaussianDispersionSplit ? spec.split.beta : spec.split.shape
    wshape = (spec.window isa AnyProlateWindow || spec.window isa B2ProlateWindow) ? spec.window.shape : 0.0
    mesh = s.ws.mesh
    return Float64[1.0, _disp_settings_method_code(spec), spec.real_cutoff, shape,
                   spec.window.order, wshape, mesh[1], mesh[2], mesh[3], spec.alias_order,
                   8 * sizeof(T), spec.real_space_modifier === :potential_shift ? 1.0 : 0.0,
                   spec.lb_switch_fraction]
end

function dispersion_exceptions_record(s::DispersionSolver)
    out = Float64[]
    for (i, j, sc) in s.exceptions
        push!(out, i, j, sc)
    end
    return out
end
