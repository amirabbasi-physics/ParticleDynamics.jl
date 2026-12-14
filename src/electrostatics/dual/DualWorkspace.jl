# ==============================================================================
#   Fused Multi-Mesh Workspace (NF ∈ {2, 3}) for Co-Grid Electrostatics + Dispersion
# ==============================================================================
# Generalizes `DualMeshWorkspace{T}` -> `MultiMeshWorkspace{T,NF}`:
#   - `NF == 2` (`DualMeshWorkspace{T}`): `(q, s6)` for Rank-1 co-grid LJPME/ESP.
#   - `NF == 3` (`TriMeshWorkspace{T}`):  `(q, s6_1, s6_2)` for Rank-2 SVD C₆.
# One particle traversal evaluates the 3P window weights per particle, spreads
# into a batched `(K₁, K₂, K₃, NF)` grid, transforms all `NF` fields together,
# solves all spectra in one pass, and gathers forces & energies sequentially
# through a single shared-memory tile.

mutable struct MultiMeshWorkspace{T,NF,G,S}
    mesh::NTuple{3,Int}
    grids::CuArray{T,4}               # (K1, K2, K3, NF)
    grid_views::NTuple{NF,G}          # contiguous 1D views for fields 1..NF
    specs::CuArray{Complex{T},4}      # (K1÷2+1, K2, K3, NF)
    spec_views::NTuple{NF,S}          # contiguous 1D views for spectra 1..NF
    _plan_fwd::Any
    _plan_bwd::Any
    acc::CuArray{Float64,1}           # 7-element combined energy + 6 virial accumulator
    grids_flat::CuArray{T,1}
    specs_flat::CuArray{Complex{T},1}
    compact_fft::Union{Nothing,CompactFFTPlan}
    const use_compact_fft::Bool
end

const DualMeshWorkspace{T} = MultiMeshWorkspace{T,2}
const TriMeshWorkspace{T}  = MultiMeshWorkspace{T,3}

nfields(::MultiMeshWorkspace{T,NF}) where {T,NF} = NF

function Base.propertynames(::MultiMeshWorkspace{T,NF}, private::Bool=false) where {T,NF}
    pub = (:mesh, :grids, :grid_views, :specs, :spec_views, :grids_flat, :specs_flat,
           :grid2, :grid_q_flat, :grid_d_flat, :spec2, :spec_q_flat, :spec_d_flat,
           :plan_fwd, :plan_bwd, :acc, :grid2_flat, :spec2_flat, :compact_fft, :use_compact_fft)
    extra = NF >= 3 ? (:grid_d1_flat, :grid_d2_flat, :spec_d1_flat, :spec_d2_flat) : ()
    return private ? (pub..., extra..., :_plan_fwd, :_plan_bwd) : (pub..., extra...)
end

function Base.getproperty(mw::MultiMeshWorkspace{T,NF}, s::Symbol) where {T,NF}
    if s === :plan_fwd
        p = getfield(mw, :_plan_fwd)
        if p === nothing
            p = CUDA.CUFFT.plan_rfft(getfield(mw, :grids), (1, 2, 3))
            setfield!(mw, :_plan_fwd, p)
        end
        return p
    elseif s === :plan_bwd
        p = getfield(mw, :_plan_bwd)
        if p === nothing
            p = CUDA.CUFFT.plan_brfft(getfield(mw, :specs), getfield(mw, :mesh)[1], (1, 2, 3))
            setfield!(mw, :_plan_bwd, p)
        end
        return p
    elseif s === :grid2
        return getfield(mw, :grids)
    elseif s === :spec2
        return getfield(mw, :specs)
    elseif s === :grid2_flat
        return getfield(mw, :grids_flat)
    elseif s === :spec2_flat
        return getfield(mw, :specs_flat)
    elseif s === :grid_q_flat
        return getfield(mw, :grid_views)[1]
    elseif s === :grid_d_flat || s === :grid_d1_flat
        return getfield(mw, :grid_views)[2]
    elseif s === :grid_d2_flat
        NF >= 3 || error("grid_d2_flat requires MultiMeshWorkspace with NF >= 3; got NF=$(NF).")
        return getfield(mw, :grid_views)[3]
    elseif s === :spec_q_flat
        return getfield(mw, :spec_views)[1]
    elseif s === :spec_d_flat || s === :spec_d1_flat
        return getfield(mw, :spec_views)[2]
    elseif s === :spec_d2_flat
        NF >= 3 || error("spec_d2_flat requires MultiMeshWorkspace with NF >= 3; got NF=$(NF).")
        return getfield(mw, :spec_views)[3]
    end
    return getfield(mw, s)
end

has_cufft_plans(mw::MultiMeshWorkspace) =
    getfield(mw, :_plan_fwd) !== nothing && getfield(mw, :_plan_bwd) !== nothing

function MultiMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}, ::Val{NF};
                            compact_fft::Bool=true) where {T<:AbstractFloat,NF}
    (NF === 2 || NF === 3) || throw(ArgumentError("MultiMeshWorkspace supports NF ∈ {2, 3}; got NF=$(NF)."))
    K1, K2, K3 = mesh
    K1h = K1 ÷ 2 + 1
    nnodes128 = Int128(K1) * K2 * K3
    nmodes128 = Int128(K1h) * K2 * K3
    NF * nnodes128 < typemax(Int32) && NF * nmodes128 < typemax(Int32) ||
        throw(ArgumentError("Multi-mesh $(mesh) (NF=$(NF)) is too large for 32-bit grid indexing."))
    bytes = NF * nnodes128 * sizeof(T) + NF * nmodes128 * sizeof(Complex{T})
    free = CUDA.free_memory() + CUDA.cached_memory()
    bytes < free ||
        throw(ArgumentError("Multi-mesh $(mesh) (NF=$(NF)) needs ≈$(round(bytes / 2^20; digits=1)) MiB of device memory; only $(round(free / 2^20; digits=1)) MiB are free."))
    nnodes = Int(nnodes128)
    nmodes = Int(nmodes128)
    grids = CUDA.zeros(T, K1, K2, K3, NF)
    specs = CUDA.zeros(Complex{T}, K1h, K2, K3, NF)
    gflat = reshape(grids, :)
    sflat = reshape(specs, :)
    gviews = ntuple(f -> view(gflat, ((f - 1) * nnodes + 1):(f * nnodes)), Val(NF))
    sviews = ntuple(f -> view(sflat, ((f - 1) * nmodes + 1):(f * nmodes)), Val(NF))
    cfft = (compact_fft && (NF == 2 || NF == 3)) ? maybe_compact_fft_plan(T, mesh) : nothing
    plan_fwd = cfft === nothing ? CUDA.CUFFT.plan_rfft(grids, (1, 2, 3)) : nothing
    plan_bwd = cfft === nothing ? CUDA.CUFFT.plan_brfft(specs, K1, (1, 2, 3)) : nothing
    acc = CUDA.zeros(Float64, 7)
    return MultiMeshWorkspace{T,NF,typeof(gviews[1]),typeof(sviews[1])}(
        mesh, grids, gviews, specs, sviews, plan_fwd, plan_bwd, acc,
        gflat, sflat, cfft, compact_fft)
end

function MultiMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}, nf::Integer;
                            compact_fft::Bool=true) where {T<:AbstractFloat}
    nf == 2 && return MultiMeshWorkspace(T, mesh, Val(2); compact_fft)
    nf == 3 && return MultiMeshWorkspace(T, mesh, Val(3); compact_fft)
    throw(ArgumentError("MultiMeshWorkspace supports nf ∈ {2, 3}; got nf=$(nf)."))
end

DualMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}; compact_fft::Bool=true) where {T<:AbstractFloat} =
    MultiMeshWorkspace(T, mesh, Val(2); compact_fft)

TriMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}; compact_fft::Bool=true) where {T<:AbstractFloat} =
    MultiMeshWorkspace(T, mesh, Val(3); compact_fft)

function dual_mesh_compatible(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    !is_ik(sq) && !_is_useries_special_influence(sq.spec.influence) &&
        (is_bcc(sq) == is_bcc(sd)) && sd.spec.lb_rank == 1 && sq.ws.mesh == sd.ws.mesh &&
        typeof(sq.stencil) === typeof(sd.stencil) &&
        sq.stencil == sd.stencil && sq.compact_fft == sd.compact_fft && sq.smem_mesh == sd.smem_mesh
end

function tri_mesh_compatible(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    !is_ik(sq) && !_is_useries_special_influence(sq.spec.influence) &&
        !(sq.stencil isa AbstractMidtownCubeSStencil) &&
        !is_bcc(sq) && !is_bcc(sd) && sd.spec.lb_rank == 2 && sq.ws.mesh == sd.ws.mesh &&
        typeof(sq.stencil) === typeof(sd.stencil) &&
        sq.stencil == sd.stencil && sq.smem_mesh == sd.smem_mesh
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

function get_tri_workspace(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}) where {T}
    want_cfft = sq.compact_fft && sd.compact_fft
    w = sq.dual_ws
    if !(w isa TriMeshWorkspace{T}) || w.mesh != sq.ws.mesh || w.use_compact_fft != want_cfft
        w = TriMeshWorkspace(T, sq.ws.mesh; compact_fft=want_cfft)
        sq.dual_ws = w
    end
    return w::TriMeshWorkspace{T}
end
