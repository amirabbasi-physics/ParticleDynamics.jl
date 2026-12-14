# ==============================================================================
#   Solver Extensions: u-Series Factored/Separable Execution & Midtown Dispatch
# ==============================================================================
# Keeps `Solver.jl`, `DispersionSolver.jl`, `DualSpread.jl`, and `DualGather.jl`
# well below the 700 LOC static hygiene gate while cleanly wiring:
#   - `USeriesFactoredPlan` (with GPU-resident 1D NPT box refresh + CompactFFT fusion)
#   - `USeriesSeparablePlan` (direct 1D-X -> 1D-Y -> 1D-Z real-space convolution)
#   - `MidtownCubeSWindow` (32/56/88 AD, IK, single, and dual LJPME spread/gather)

@inline _is_useries_special_influence(infl::Symbol) =
    infl === :useries_factored || infl === :useries_separable

# ------------------------------------------------------------------------------
# u-Series Factored (1D L1-Cached) & Real-Space Separable Solver Plan Cache
# ------------------------------------------------------------------------------

mutable struct _USeriesFactoredSolverCache{T<:AbstractFloat,P<:USeriesFactoredPlan{T}}
    plan::P
    D1_dev::CuVector{T}
    D2_dev::CuVector{T}
    D3_dev::CuVector{T}
    a2_dev::CuVector{T}
    cj_dev::CuVector{T}
    kmax_table::Float64
    nmax::Int32
end

function _build_useries_factored_cache(s::ElectrostaticsSolver{T}, boxF::NTuple{3,Float64}) where {T}
    plan = USeriesFactoredPlan(s.spec.split::USeriesSplit, s.spec.window, s.ws.mesh, boxF, Float64(s.C);
                               T=T, tol=(T === Float32 ? 1e-8 : 1e-12), device=true)
    return _USeriesFactoredSolverCache{T,typeof(plan)}(
        plan, CuArray(T.(plan.D1)), CuArray(T.(plan.D2)), CuArray(T.(plan.D3)),
        CuArray(T.(plan.a2)), CuArray(T.(plan.cj)), Inf, Int32(0))
end

function _useries_factored_refresh_1d_kernel!(Ex::CuDeviceMatrix{T}, Ey::CuDeviceMatrix{T}, Ez::CuDeviceMatrix{T},
                                              kx::CuDeviceVector{T}, ky::CuDeviceVector{T}, kz::CuDeviceVector{T},
                                              D1::CuDeviceVector{T}, D2::CuDeviceVector{T}, D3::CuDeviceVector{T},
                                              a2::CuDeviceVector{T}, cj::CuDeviceVector{T},
                                              geom, C::Float64, K1::Int32, K2::Int32, K3::Int32,
                                              nterms::Int32) where {T}
    geom = _const_ro(geom); D1 = _const_ro(D1); D2 = _const_ro(D2); D3 = _const_ro(D3)
    a2 = _const_ro(a2); cj = _const_ro(cj)
    @inbounds L1, L2, L3 = map(Float64, Definitions.box_lengths(geom, Val(3)))
    CoverV = C / (L1 * L2 * L3)
    inv1 = 2.0 * pi / L1; inv2 = 2.0 * pi / L2; inv3 = 2.0 * pi / L3
    K1h = (K1 >> Int32(1)) + Int32(1)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        if tid <= K1h
            m0 = tid - Int32(1)
            kv = inv1 * Float64(m0); kx[tid] = T(kv); k2 = kv * kv; d1 = Float64(D1[tid])
            for j in Int32(1):nterms
                Ex[tid, j] = T(CoverV * Float64(cj[j]) * d1 * exp(-0.5 * Float64(a2[j]) * k2))
            end
        end
        if tid <= K2
            m0 = tid - Int32(1); sm = m0 <= (K2 >> Int32(1)) ? m0 : m0 - K2
            kv = inv2 * Float64(sm); ky[tid] = T(kv); k2 = kv * kv; d2 = Float64(D2[tid])
            for j in Int32(1):nterms
                Ey[tid, j] = T(d2 * exp(-0.5 * Float64(a2[j]) * k2))
            end
        end
        if tid <= K3
            m0 = tid - Int32(1); sm = m0 <= (K3 >> Int32(1)) ? m0 : m0 - K3
            kv = inv3 * Float64(sm); kz[tid] = T(kv); k2 = kv * kv; d3 = Float64(D3[tid])
            for j in Int32(1):nterms
                Ez[tid, j] = T(d3 * exp(-0.5 * Float64(a2[j]) * k2))
            end
        end
    end
    return
end

function _device_refresh_useries_factored!(s::ElectrostaticsSolver{T}, geom; launch::Bool=true) where {T}
    c = _get_useries_plan_cache(s)::_USeriesFactoredSolverCache{T}
    p = c.plan; K1, K2, K3 = Int32.(p.mesh); nmax_k = max(Int(K1) ÷ 2 + 1, Int(K2), Int(K3))
    threads = min(256, max(32, cld(nmax_k, 32) * 32)); blocks = cld(nmax_k, threads)
    k = @cuda launch=false _useries_factored_refresh_1d_kernel!(
        p.Ex, p.Ey, p.Ez, p.kx, p.ky, p.kz, c.D1_dev, c.D2_dev, c.D3_dev, c.a2_dev, c.cj_dev,
        geom, Float64(s.C), K1, K2, K3, Int32(p.nterms))
    launch && k(p.Ex, p.Ey, p.Ez, p.kx, p.ky, p.kz, c.D1_dev, c.D2_dev, c.D3_dev, c.a2_dev, c.cj_dev,
                geom, Float64(s.C), K1, K2, K3, Int32(p.nterms); threads, blocks)
    return nothing
end

function _get_useries_plan_cache(s::ElectrostaticsSolver{T}) where {T}
    c = s.influence_cache
    if s.spec.influence === :useries_factored
        if !(c isa _USeriesFactoredSolverCache{T})
            c = _build_useries_factored_cache(s, s.box)
            s.influence_cache = c
        end
        return c
    elseif s.spec.influence === :useries_separable
        if !(c isa USeriesSeparablePlan{T})
            c = USeriesSeparablePlan(s.spec.split::USeriesSplit, s.spec.window, s.ws.mesh, s.box, Float64(s.C);
                                     T=T, tol=(T === Float32 ? 1e-8 : 1e-12), device=true)
            s.influence_cache = c
        end
        return c
    end
    return nothing
end

function _refresh_solver_useries_plan!(s::ElectrostaticsSolver{T}, boxF::NTuple{3,Float64}) where {T}
    infl = s.spec.influence
    _is_useries_special_influence(infl) || return nothing
    if infl === :useries_factored
        c = s.influence_cache
        if c isa _USeriesFactoredSolverCache{T}
            refresh_useries_factored_plan!(c.plan, boxF)
        else
            s.influence_cache = _build_useries_factored_cache(s, boxF)
        end
    else
        c = s.influence_cache
        if c isa USeriesSeparablePlan{T}
            refresh_useries_separable_plan!(c, boxF)
        else
            s.influence_cache = USeriesSeparablePlan(s.spec.split::USeriesSplit, s.spec.window, s.ws.mesh, boxF, Float64(s.C);
                                                     T=T, tol=(T === Float32 ? 1e-8 : 1e-12), device=true)
        end
    end
    return nothing
end

function _useries_factored_solve_bwd!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE},
                                      plan::USeriesFactoredPlan{T},
                                      grid_flat::CuArray{T,1}, spec_flat::CuArray{Complex{T},1},
                                      acc::CuArray{Float64,1}, compute_energy::Bool;
                                      virial::Bool=compute_energy) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE}
    bz = cld(Int(p.K1) ÷ 2 + 1, TX) * Int(p.K2); do_vir = compute_energy && virial
    tz = do_vir ? p.threads_z_vir : p.threads_z; smem_z = 2 * TX * Int(p.K3) * sizeof(Complex{T})
    compute_energy && fill!(acc, 0.0)
    k = @cuda launch=false _useries_pencil_z_solve_kernel!(
        spec_flat, plan.Ex, plan.Ey, plan.Ez, plan.neg_a2, plan.kx, plan.ky, plan.kz,
        acc, p.tw_z, Int32(plan.nterms), Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
        Val(compute_energy), Val(do_vir))
    _configure_compact_smem!(k, smem_z)
    k(spec_flat, plan.Ex, plan.Ey, plan.Ez, plan.neg_a2, plan.kx, plan.ky, plan.kz,
      acc, p.tw_z, Int32(plan.nterms), Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
      Val(compute_energy), Val(do_vir); threads=tz, blocks=bz, shmem=smem_z)
    _launch_pencil_bwd_xy!(p, grid_flat, spec_flat, Val(1))
    return nothing
end

function _useries_mesh_solve!(s::ElectrostaticsSolver{T}, compute_energy::Bool, virial::Bool, part::Symbol) where {T}
    ws = s.ws
    if s.spec.influence === :useries_factored
        plan = (_get_useries_plan_cache(s)::_USeriesFactoredSolverCache{T}).plan
        if s.compact_fft && ws.compact_fft !== nothing
            if part === :pre_solve
                _compact_fft_fwd_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat)
            elseif part === :post_solve
                _useries_factored_solve_bwd!(ws.compact_fft, plan, ws.grid_flat, ws.spec_flat, ws.acc, compute_energy; virial)
            else
                useries_factored_fft_convolve!(ws.compact_fft, plan, ws.grid_flat, ws.spec_flat, ws.acc, compute_energy; virial)
            end
            return nothing
        end
        part === :post_solve || mul!(ws.spec, ws.plan_fwd, ws.grid)
        part === :pre_solve && return nothing
        useries_factored_kspace_mul!(ws.spec, plan, ws.acc; compute_energy, virial)
        _c2r!(ws.grid, ws.plan_bwd, ws.spec)
        return nothing
    end
    part === :pre_solve && return nothing
    plan = _get_useries_plan_cache(s)::USeriesSeparablePlan{T}
    useries_separable_realspace_convolve!(ws.grid, plan, ws.acc; compute_energy, virial, neutral=false)
    return nothing
end

# ------------------------------------------------------------------------------
# Midtown CubeS Single & Dual Mesh Spread / Gather Dispatch Helpers
# ------------------------------------------------------------------------------

function _midtown_single_spread!(s::Union{ElectrostaticsSolver{T},DispersionSolver{T}},
                                 rx, ry, rz, w, order; geom=nothing, perm=nothing, nsup=nothing,
                                 posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing) where {T}
    ws = s.ws; K1, K2, K3 = Int32.(ws.mesh); Lb = geom === nothing ? T.(s.box) : geom
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    P = _stencil_order(s.stencil)
    is_disp = s isa DispersionSolver
    use_posq = posq !== nothing && eltype(posq) === NTuple{4,T} && nref >= 64 && length(posq) >= nref &&
               (!is_disp || (s6_slot !== nothing && eltype(s6_slot) === T && length(s6_slot) >= nref))
    cap_s = _spread_tile_cap_int(T, P)
    nvox_act = (s.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq)) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, s.box, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_s)) : nothing
    use_smem = s.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
               _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_s, nvox_act)
    nsmax = use_smem ? (nref ÷ 64) : 0
    midtown_spread!(ws.grid, rx, ry, rz, w, use_smem ? perm : order, Lb, ws.mesh, s.stencil;
                    nsup=use_smem ? nsup : nothing, posq=use_posq ? posq : nothing,
                    s6_slot=(use_posq && is_disp) ? s6_slot : nothing,
                    bc=bc3, nsmax, smem=use_smem)
    return nothing
end

function _midtown_single_gather!(s::Union{ElectrostaticsSolver{T},DispersionSolver{T}},
                                 rx, ry, rz, w, fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order;
                                 geom=nothing, set::Bool=false, add_virial::Bool=false,
                                 perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing,
                                 sbh=nothing, f_scale::Real=1, launch::Bool=true,
                                 fc_out=nothing, fc_scale::Real=0.0) where {T}
    ws = s.ws; K1, K2, K3 = Int32.(ws.mesh); Lb = geom === nothing ? T.(s.box) : geom
    fs = f_scale == 1 ? nothing : T(f_scale)
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    is_disp = s isa DispersionSolver
    use_dyn_bg = is_disp ? (s.dynamic_weights && compute_energy) :
                           (s.dynamic_weights && compute_energy && s.spec.net_charge === :background)
    bg_v = use_dyn_bg ? 0.0 : (is_disp ? -(s.zcoef * s.s6total) : _bg_v(s))
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    P = _stencil_order(s.stencil)
    use_posq = posq !== nothing && eltype(posq) === NTuple{4,T} && nref >= 64 && length(posq) >= nref &&
               (!is_disp || (s6_slot !== nothing && eltype(s6_slot) === T && length(s6_slot) >= nref))
    cap_g = _gather_tile_cap_int(T, P)
    nvox_act = (s.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq)) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, s.box, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_g)) : nothing
    use_smem = (fc_out !== nothing && nsup !== nothing && (perm !== nothing || use_posq)) ||
               (s.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
                _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_g, nvox_act))
    nsmax = use_smem ? (nref ÷ 64) : 0
    if !is_disp && is_ik(s)
        ff = ws.field::NTuple{3,CuArray{T,3}}
        midtown_gather_ik!(fx, fy, fz, Epot, rx, ry, rz, w, use_smem ? perm : order,
                           ff[1], ff[2], ff[3], ws.grid, Lb, ws.mesh, s.stencil;
                           nsup=use_smem ? nsup : nothing, posq=use_posq ? posq : nothing,
                           bc=bc3, nsmax, bg_v, compute_energy, set, f_scale=fs,
                           fc_out, fc_scale, smem=use_smem, launch)
    else
        midtown_gather!(fx, fy, fz, Epot, rx, ry, rz, w, use_smem ? perm : order,
                        ws.grid, Lb, ws.mesh, s.stencil;
                        nsup=use_smem ? nsup : nothing, posq=use_posq ? posq : nothing,
                        s6_slot=(use_posq && is_disp) ? s6_slot : nothing,
                        bc=bc3, nsmax, bg_v, compute_energy, set, f_scale=fs,
                        fc_out, fc_scale, smem=use_smem, launch)
    end
    if use_dyn_bg && launch && Epot !== nothing && w !== nothing && N > 0
        bthreads, bblocks = _launch1d(N, 256)
        coef = is_disp ? -s.zcoef : (-Float64(s.C) * s.bgcoef)
        @cuda threads=bthreads blocks=bblocks _add_dyn_bg_epot_kernel!(Epot, w, s.bg_buf, Lb, coef)
    end
    if compute_energy && launch && Vglobal !== nothing
        is_disp ? _update_dispersion_global_virial!(Vglobal, s, geom; add=add_virial) :
                  _store_global_virial!(Vglobal, s, geom)
    end
    return nothing
end

function _midtown_dual_spread_stage!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                                     rx, ry, rz, q, s6, order; geom=nothing, perm=nothing, nsup=nothing,
                                     posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing) where {T}
    K1, K2, K3 = Int32.(dw.mesh); Lb = geom === nothing ? T.(sq.box) : geom
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    P = _stencil_order(sq.stencil)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    cap_s = _spread_dual_tile_cap_int(T, P)
    nvox_act = (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq)) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, sq.box, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_s)) : nothing
    use_smem = sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
               _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_s, nvox_act)
    nsmax = use_smem ? (nref ÷ 64) : 0
    midtown_dual_spread!(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, use_smem ? perm : order,
                         Lb, dw.mesh, sq.stencil; nsup=use_smem ? nsup : nothing,
                         posq=use_posq ? posq : nothing, s6_slot=use_posq ? s6_slot : nothing,
                         bc=bc3, nsmax, smem=use_smem)
    return nothing
end

function _midtown_dual_gather_full!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                                    rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order;
                                    geom=nothing, set::Bool=false, perm=nothing, nsup=nothing,
                                    posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                                    f_scale::Real=1, launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0) where {T}
    K1, K2, K3 = Int32.(dw.mesh); Lb = geom === nothing ? T.(sq.box) : geom
    fs = f_scale == 1 ? nothing : T(f_scale)
    bgq_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * sq.qtotal) : 0.0
    bgd_v = -sd.zcoef * sd.s6total
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    P = _stencil_order(sq.stencil)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    cap_g = _gather_dual_tile_cap_int(T, P)
    nvox_act = (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq)) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, sq.box, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_g)) : nothing
    use_smem = (fc_out !== nothing && nsup !== nothing && (perm !== nothing || use_posq)) ||
               (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
                _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_g, nvox_act))
    nsmax = use_smem ? (nref ÷ 64) : 0
    midtown_dual_gather!(fx, fy, fz, Epot, rx, ry, rz, q, s6, use_smem ? perm : order,
                         dw.grid_q_flat, dw.grid_d_flat, Lb, dw.mesh, sq.stencil;
                         nsup=use_smem ? nsup : nothing, posq=use_posq ? posq : nothing,
                         s6_slot=use_posq ? s6_slot : nothing, bc=bc3, nsmax,
                         bgq_v, bgd_v, compute_energy, set, f_scale=fs,
                         fc_out, fc_scale, smem=use_smem, launch)
    compute_energy && launch && Vglobal !== nothing && _store_dual_global_virial!(Vglobal, dw, sq, sd, geom)
    return nothing
end

# ------------------------------------------------------------------------------
# Settings Record Helpers (keeps Solver.jl <= 700 LOC)
# ------------------------------------------------------------------------------

const _METHOD_CODE = Dict(:spme => 1.0, :p3m_ad => 2.0, :p3m_ik => 3.0, :esp => 4.0, :esp_deconvolution => 5.0,
                          :c2_esp => 6.0, :c2_esp_deconvolution => 7.0, :bcc => 10.0,
                          :useries => 11.0, :useries_deconvolution => 12.0,
                          :useries_factored => 13.0, :useries_separable => 14.0,
                          :midtown_ad => 15.0, :midtown_ik => 16.0)

function _settings_method_code(spec::ElectrostaticsSpec)
    if (spec.influence === :c2_esp || spec.influence === :c2_esp_deconvolution) &&
       (spec.split isa FewestPSWFC2Split || spec.window isa B2ProlateWindow || spec.window isa B4ProlateWindow)
        return spec.influence === :c2_esp ? 8.0 : 9.0
    end
    return _METHOD_CODE[spec.influence]
end

@inline _split_record_shape(sp::GaussianSplit) = sp.alpha
@inline _split_record_shape(sp::BccCoulombSplit) = Float64(sp.order)
@inline _split_record_shape(sp::USeriesSplit) = sp.b
@inline _split_record_shape(sp::AnyProlateSplit) = sp.shape

@inline _window_record_shape(w::Union{AnyProlateWindow,B2ProlateWindow,B4ProlateWindow}) = w.shape
@inline _window_record_shape(w::MidtownCubeSWindow) = Float64(w.nodes)
@inline _window_record_shape(::AbstractWindow) = 0.0

# ------------------------------------------------------------------------------
# TriclinicBox3 Solver Constructors, Mesh Resolution, & Geometry Refresh
# ------------------------------------------------------------------------------

function resolve_mesh(spec::Union{ElectrostaticsSpec,DispersionSpec}, box::Definitions.TriclinicBox3)
    spec.mesh === nothing || return spec.mesh
    h = spec.mesh_spacing::Float64
    P = window_order(spec.window)
    ph = Definitions.triclinic_perp_heights(Definitions.triclinic_box_from_geom(box, Float64))
    return ntuple(d -> _resolve_mesh_dim(ceil(Int, ph[d] / h - 1e-9), P), 3)
end

function ensure_dispersion_influence_table!(s::DispersionSolver, box::Definitions.TriclinicBox3)
    s.ws isa BccMeshWorkspace && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic requires lattice=:sc."))
    c = _dispersion_influence_tables(s)
    isinf(c.kmax_table) && return false
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    h1, h2, h3 = Definitions.triclinic_perp_heights(b64)
    kneed = max(_spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), (h1, h2, h3)),
                _spectral_kmax_for_triclinic(s.ws.mesh, Int(c.nmax), b64))
    1.02 * kneed <= c.kmax_table && return false
    s.influence_cache = _build_dispersion_influence_entry(s, (h1, h2, h3), 0.70)
    return true
end

function ElectrostaticsSolver(spec::ElectrostaticsSpec, ::Type{T}, box::Definitions.TriclinicBox3,
                              charges::AbstractVector{<:Real},
                              exceptions::Vector{Tuple{Int32,Int32,Float64}},
                              slot_of::AbstractVector{<:Integer};
                              lj_exceptions::Vector{Tuple{Int32,Int32,Float64}}=Tuple{Int32,Int32,Float64}[],
                              compact_fft::Bool=true, smem_mesh::Bool=true,
                              dynamic_weights::Bool=false) where {T<:AbstractFloat}
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    hmin = minimum(Definitions.triclinic_perp_heights(b64))
    2 * spec.real_cutoff < hmin ||
        throw(ArgumentError("real_cutoff=$(spec.real_cutoff) must be smaller than half the shortest triclinic height $(hmin)."))
    is_bcc(spec) && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic requires lattice=:sc."))
    window_resolved(spec.window, T) ||
        throw(ArgumentError("Assignment window of width $(spec.window.order) is below $(T) Nyquist resolution."))
    mesh = resolve_mesh(spec, b64)
    all(k -> k >= window_order(spec.window), mesh) ||
        throw(ArgumentError("Every mesh dimension must be at least the assignment order."))
    ik_mode = spec.influence === :p3m_ik || spec.influence === :midtown_ik
    ws = MeshWorkspace(T, mesh, ik_mode; compact_fft, triclinic=true)
    C = coulomb_constant(spec); N = length(charges)
    slots = Tuple{Int32,Int32,Float64}[(Int32(slot_of[i]), Int32(slot_of[j]), sc) for (i, j, sc) in exceptions]
    exo, exj, exs = _exception_rows(T, N, slots)
    stencil = device_stencil(spec.window, T)
    boxF = (b64.ax, b64.by, b64.cz)
    solver = ElectrostaticsSolver{T,typeof(device_pair_kernel(spec.split, T)),typeof(stencil),typeof(ws)}(
        spec, T(C), T(spec.real_cutoff^2), T(self_coefficient(spec.split)),
        spec.real_space_modifier === :potential_shift ? T(cutoff_energy(spec.split, spec.real_cutoff)) : zero(T),
        background_coefficient(spec.split), 0.0, 0.0, zero(T), 0.0, CUDA.zeros(Float64, 2), boxF,
        device_pair_kernel(spec.split, T), stencil, ws,
        exceptions, lj_exceptions, exo, exj, exs, CuArray(Int32.(1:N)),
        compact_fft, smem_mesh, dynamic_weights, nothing, nothing, b64)
    set_solver_charges!(solver, charges)
    refresh_geometry!(solver, b64)
    return solver
end

function refresh_geometry!(s::ElectrostaticsSolver{T}, box::Definitions.TriclinicBox3) where {T}
    s.ws isa BccMeshWorkspace && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic requires lattice=:sc."))
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    hmin = minimum(Definitions.triclinic_perp_heights(b64))
    2 * s.spec.real_cutoff < hmin ||
        throw(ArgumentError("real_cutoff must stay below half the shortest triclinic height $(hmin)."))
    s.box = (b64.ax, b64.by, b64.cz)
    s.triclinic_box = b64
    K1, K2, K3 = s.ws.mesh
    nmodes = _full_r2c_modes(K1, K2, K3)
    if length(s.ws.G) != nmodes
        s.ws.G = CUDA.zeros(T, nmodes)
        s.ws.Vc = CUDA.zeros(T, 6, nmodes)
    end
    G64 = CUDA.zeros(Float64, nmodes); V64 = CUDA.zeros(Float64, 6, nmodes)
    compute_triclinic_influence!(G64, V64, s.spec, s.ws.mesh, b64, Float64(s.C))
    copyto!(s.ws.G, T.(G64)); copyto!(s.ws.Vc, T.(V64))
    CUDA.unsafe_free!(G64); CUDA.unsafe_free!(V64)
    s.influence_cache = nothing
    _refresh_background!(s)
    return s
end

function DispersionSolver(spec::DispersionSpec, ::Type{T}, box::Definitions.TriclinicBox3,
                          s6_weights::AbstractVector{<:Real},
                          exceptions::Vector{Tuple{Int32,Int32,Float64}},
                          slot_of::AbstractVector{<:Integer};
                          compact_fft::Bool=true, smem_mesh::Bool=true,
                          dynamic_weights::Bool=false) where {T<:AbstractFloat}
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    hmin = minimum(Definitions.triclinic_perp_heights(b64))
    2 * spec.real_cutoff < hmin ||
        throw(ArgumentError("Dispersion real_cutoff=$(spec.real_cutoff) must be < half shortest triclinic height $(hmin)."))
    is_bcc(spec) && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic requires lattice=:sc."))
    window_resolved(spec.window, T) ||
        throw(ArgumentError("Dispersion window is attenuated below $(T) Nyquist resolution."))
    mesh = resolve_mesh(spec, b64)
    ws = MeshWorkspace(T, mesh, false; compact_fft, triclinic=true)
    N = length(s6_weights)
    slots = Tuple{Int32,Int32,Float64}[(Int32(slot_of[i]), Int32(slot_of[j]), sc) for (i, j, sc) in exceptions]
    exo, exj, exs = _exception_rows(T, N, slots)
    stencil = device_stencil(spec.window, T)
    esh = spec.real_space_modifier === :potential_shift ? T(dispersion_cutoff_energy(spec.split, spec.real_cutoff)) : zero(T)
    boxF = (b64.ax, b64.by, b64.cz)
    solver = DispersionSolver{T,typeof(stencil),typeof(ws)}(
        spec, T(spec.real_cutoff^2), T(dispersion_self_coefficient(spec.split)), esh,
        dispersion_zero_mode_coefficient(spec.split), 0.0, 0.0, 0.0, 0.0, 1.0,
        zero(T), 0.0, CUDA.zeros(Float64, 2), boxF,
        stencil, ws, exceptions, exo, exj, exs, CuArray(Int32.(1:N)),
        compact_fft, smem_mesh, dynamic_weights, nothing, b64)
    set_solver_dispersion_weights!(solver, s6_weights)
    refresh_geometry!(solver, b64)
    return solver
end

function refresh_geometry!(s::DispersionSolver{T}, box::Definitions.TriclinicBox3) where {T}
    s.ws isa BccMeshWorkspace && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic requires lattice=:sc."))
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    hmin = minimum(Definitions.triclinic_perp_heights(b64))
    2 * s.spec.real_cutoff < hmin ||
        throw(ArgumentError("Dispersion real_cutoff must stay below half shortest triclinic height $(hmin)."))
    s.box = (b64.ax, b64.by, b64.cz)
    s.triclinic_box = b64
    K1, K2, K3 = s.ws.mesh
    nmodes = _full_r2c_modes(K1, K2, K3)
    if length(s.ws.G) != nmodes
        s.ws.G = CUDA.zeros(T, nmodes)
        s.ws.Vc = CUDA.zeros(T, 6, nmodes)
    end
    G64 = CUDA.zeros(Float64, nmodes); V64 = CUDA.zeros(Float64, 6, nmodes)
    compute_triclinic_dispersion_influence!(G64, V64, s.spec, s.ws.mesh, b64)
    copyto!(s.ws.G, T.(G64)); copyto!(s.ws.Vc, T.(V64))
    CUDA.unsafe_free!(G64); CUDA.unsafe_free!(V64)
    s.influence_cache = nothing
    _refresh_dispersion_zero_mode!(s)
    return s
end
