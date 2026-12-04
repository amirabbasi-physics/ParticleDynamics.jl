# =========================
#   Host setup & device-resident NPT influence refresh
# =========================

"""
    compute_influence!(G, Vc, spec, mesh, box, C)

Fill the influence function `G` and virial coefficients `Vc` (Float64 device
arrays on the half spectrum) for the given box. Called at setup and after any
box change; never during ordinary stepping.
"""
function compute_influence!(G::CuArray{Float64}, Vc::CuArray{Float64,2},
                            spec::ElectrostaticsSpec, mesh::NTuple{3,Int},
                            box::NTuple{3,Float64}, C::Float64)
    K1, K2, K3 = mesh
    nmodes = _octant_modes(K1, K2, K3)
    threads = 128
    blocks = cld(nmodes, threads)
    keep = Any[]                       # device arrays referenced by the launched kernel
    ewald = spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution)
    nmax_q = ewald ? 0 : spec.alias_order
    spectral = if spec.split isa GaussianSplit
        GaussianSpectral(spec.split.alpha)
    else
        sp = spec.split::AnyProlateSplit
        kmax = _spectral_kmax_for_box(mesh, nmax_q, box)
        xq_h, wchi_h = _prolate_quadrature(sp, kmax)
        xq = CuArray(xq_h); wchi = CuArray(wchi_h)
        push!(keep, xq, wchi)
        ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
    end
    GC.@preserve keep begin
        if ewald
            D1 = CuArray(window_deconvolution(spec.window, K1))
            D2 = CuArray(window_deconvolution(spec.window, K2))
            D3 = CuArray(window_deconvolution(spec.window, K3))
            push!(keep, D1, D2, D3)
            @cuda threads=threads blocks=blocks _influence_ewald_kernel!(
                G, Vc, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral, Float64, Val(:full))
        else
            nmax = spec.alias_order
            U1 = CuArray(window_alias_table(spec.window, K1, nmax))
            U2 = CuArray(window_alias_table(spec.window, K2, nmax))
            U3 = CuArray(window_alias_table(spec.window, K3, nmax))
            push!(keep, U1, U2, U3)
            if spec.influence === :p3m_ik
                @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                    G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                    Int32(nmax), Val(true), Float64, Val(:full))
            else
                @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                    G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                    Int32(nmax), Val(false), Float64, Val(:full))
            end
        end
        CUDA.synchronize()                 # keep the referenced arrays alive until the kernel has run
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Device-resident refresh (device-resident barostat): the influence function
# and virial coefficients at the box held in a run's device geometry vector, written
# straight into the solver's G and Vc. The window tables and the prolate quadrature
# live on `s.influence_cache` built once, so a refresh allocates nothing, never touches
# the host and can be captured in a step graph.

@inline function _stream_is_capturing()
    if isdefined(CUDA, :is_capturing)
        return CUDA.is_capturing(CUDA.stream())
    elseif isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :is_capturing)
        return CUDA.CUDACore.is_capturing(CUDA.stream())
    end
    return false
end

"""Ensure the cached device spectral table covers `box`; rebuilds on host if an
anisotropic NPT compression shrank any axis past the table domain. Returns `true`
if the table was rebuilt (captured CUDA graphs should be refreshed)."""
function ensure_influence_table!(s, box::NTuple{3,<:Real})
    c = _influence_tables(s)
    isinf(c.kmax_table) && return false
    boxF = ntuple(d -> Float64(box[d]), 3)
    kneed = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), boxF)
    1.02 * kneed <= c.kmax_table && return false
    s.influence_cache = _build_influence_entry(s, boxF, 0.70)
    return true
end

function _dispatch_device_influence!(s, geom, c, ::Val{VMODE}, launch::Bool, G_out=s.ws.G) where {VMODE}
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = _octant_modes(K1, K2, K3); threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables
    R = eltype(G_out)
    K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    C64 = Float64(s.C)
    if spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution)
        _launch_influence_ewald!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(VMODE), launch, threads, blocks)
    elseif spec.influence === :p3m_ik
        _launch_influence_alias!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(true), R, Val(VMODE), launch, threads, blocks)
    elseif c.c2fast
        _launch_influence_c2fast!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, Val(VMODE), launch, threads, blocks)
    else
        _launch_influence_alias!(G_out, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(false), R, Val(VMODE), launch, threads, blocks)
    end
    return nothing
end

"""
    device_influence!(solver, geom; launch=true, virial_mode=:full, G_out=solver.ws.G)

Influence function (and optionally virial coefficients) of `solver` at the box
in the device vector `geom`, written into `G_out` (default: `solver.ws.G`) and `solver.ws.Vc`.
`virial_mode` selects `:none` (G only, e.g. Monte Carlo barostat), `:trace`
(G + scalar virial trace in `Vc[1:3, :] = tr/3`, e.g. isotropic C-rescale), or
`:full` (6-component `Vc`). With `launch=false` only compiles the kernel.
"""
function device_influence!(s, geom; launch::Bool=true, virial_mode::Symbol=:full, G_out=s.ws.G)
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    c = _influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        if geom isa Tuple
            ensure_influence_table!(s, geom) && (c = _influence_tables(s))
        else
            b = Array(view(geom, 1:3))
            ensure_influence_table!(s, (Float64(b[1]), Float64(b[2]), Float64(b[3]))) && (c = _influence_tables(s))
        end
    end
    if virial_mode === :none
        _dispatch_device_influence!(s, geom, c, Val(:none), launch, G_out)
    elseif virial_mode === :trace
        _dispatch_device_influence!(s, geom, c, Val(:trace), launch, G_out)
    else
        _dispatch_device_influence!(s, geom, c, Val(:full), launch, G_out)
    end
    return nothing
end
