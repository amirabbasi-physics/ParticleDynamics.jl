# ==============================================================================
#   Fused Dual-Mesh Workspace (q, √c6) for Co-Grid Electrostatics + Dispersion
# ==============================================================================
# When Coulomb (1/r) and Dispersion (1/r⁶) share the same 3D mesh `(K₁, K₂, K₃)`
# and window stencil `S`, one particle traversal evaluates the 3P window weights
# once per particle, spreads `(qᵢ, s6ᵢ)` into a batched `(K₁, K₂, K₃, 2)` grid,
# runs a single batched 2-field FFT R2C/C2R pair, solves both spectra in one
# pass, and gathers `−qᵢ ∇φ_q − s6ᵢ ∇φ_d` in one pass.

mutable struct DualMeshWorkspace{T,G,S}
    mesh::NTuple{3,Int}
    grid2::CuArray{T,4}               # (K1, K2, K3, 2)
    grid_q_flat::G                    # contiguous 1D views of the two fields
    grid_d_flat::G
    spec2::CuArray{Complex{T},4}      # (K1÷2+1, K2, K3, 2)
    spec_q_flat::S
    spec_d_flat::S
    _plan_fwd::Any
    _plan_bwd::Any
    acc::CuArray{Float64,1}           # 7-element combined energy + 6 virial accumulator
    grid2_flat::CuArray{T,1}
    spec2_flat::CuArray{Complex{T},1}
    compact_fft::Union{Nothing,CompactFFTPlan}
    const use_compact_fft::Bool
end

function Base.propertynames(::DualMeshWorkspace, private::Bool=false)
    pub = (:mesh, :grid2, :grid_q_flat, :grid_d_flat, :spec2, :spec_q_flat, :spec_d_flat,
           :plan_fwd, :plan_bwd, :acc, :grid2_flat, :spec2_flat, :compact_fft, :use_compact_fft)
    return private ? (pub..., :_plan_fwd, :_plan_bwd) : pub
end

function Base.getproperty(dw::DualMeshWorkspace, s::Symbol)
    if s === :plan_fwd
        p = getfield(dw, :_plan_fwd)
        if p === nothing
            p = CUDA.CUFFT.plan_rfft(getfield(dw, :grid2), (1, 2, 3))
            setfield!(dw, :_plan_fwd, p)
        end
        return p
    elseif s === :plan_bwd
        p = getfield(dw, :_plan_bwd)
        if p === nothing
            p = CUDA.CUFFT.plan_brfft(getfield(dw, :spec2), getfield(dw, :mesh)[1], (1, 2, 3))
            setfield!(dw, :_plan_bwd, p)
        end
        return p
    end
    return getfield(dw, s)
end

has_cufft_plans(dw::DualMeshWorkspace) = getfield(dw, :_plan_fwd) !== nothing && getfield(dw, :_plan_bwd) !== nothing

function DualMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}; compact_fft::Bool=true) where {T<:AbstractFloat}
    K1, K2, K3 = mesh
    K1h = K1 ÷ 2 + 1
    nnodes128 = Int128(K1) * K2 * K3
    nmodes128 = Int128(K1h) * K2 * K3
    2 * nnodes128 < typemax(Int32) && 2 * nmodes128 < typemax(Int32) ||
        throw(ArgumentError("Dual mesh $(mesh) is too large for 32-bit grid indexing."))
    bytes = 2 * nnodes128 * sizeof(T) + 2 * nmodes128 * sizeof(Complex{T})
    free = CUDA.free_memory() + CUDA.cached_memory()
    bytes < free ||
        throw(ArgumentError("Dual mesh $(mesh) needs ≈$(round(bytes / 2^20; digits=1)) MiB of device memory; only $(round(free / 2^20; digits=1)) MiB are free."))
    nnodes = Int(nnodes128)
    nmodes = Int(nmodes128)
    grid2 = CUDA.zeros(T, K1, K2, K3, 2)
    spec2 = CUDA.zeros(Complex{T}, K1h, K2, K3, 2)
    gflat = reshape(grid2, :)
    sflat = reshape(spec2, :)
    gq = view(gflat, 1:nnodes)
    gd = view(gflat, (nnodes + 1):(2 * nnodes))
    sq = view(sflat, 1:nmodes)
    sd = view(sflat, (nmodes + 1):(2 * nmodes))
    cfft = compact_fft ? maybe_compact_fft_plan(T, mesh) : nothing
    # Skip eager cuFFT plan allocation when CompactFFT handles the mesh (saves tens of MiB VRAM).
    plan_fwd = cfft === nothing ? CUDA.CUFFT.plan_rfft(grid2, (1, 2, 3)) : nothing
    plan_bwd = cfft === nothing ? CUDA.CUFFT.plan_brfft(spec2, K1, (1, 2, 3)) : nothing
    acc = CUDA.zeros(Float64, 7)
    return DualMeshWorkspace{T,typeof(gq),typeof(sq)}(
        mesh, grid2, gq, gd, spec2, sq, sd, plan_fwd, plan_bwd, acc,
        gflat, sflat, cfft, compact_fft)
end

function dual_mesh_compatible(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    !is_ik(sq) && sq.ws.mesh == sd.ws.mesh && typeof(sq.stencil) === typeof(sd.stencil) &&
        sq.stencil == sd.stencil && sq.compact_fft == sd.compact_fft && sq.smem_mesh == sd.smem_mesh
end

function get_dual_workspace(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    want_cfft = sq.compact_fft && sd.compact_fft
    w = sq.dual_ws
    if !(w isa DualMeshWorkspace{T}) || w.mesh != sq.ws.mesh || w.use_compact_fft != want_cfft
        w = DualMeshWorkspace(T, sq.ws.mesh; compact_fft=want_cfft)
        sq.dual_ws = w
    end
    return w::DualMeshWorkspace{T}
end
