# =========================
#   Virial (GPU)
# =========================
@inline _virial_ncomponents(st::SimulationState) = st.rz === nothing ? 3 : 6

"""
    virial_components(st)

Return the component ordering used by the current simulation state's virial
tensors.

- 2D: `(:xx, :yy, :xy)`
- 3D: `(:xx, :yy, :zz, :xy, :xz, :yz)`
"""
virial_components(st::SimulationState) =
    st.rz === nothing ? (:xx, :yy, :xy) : (:xx, :yy, :zz, :xy, :xz, :yz)

"""
    has_global_virial(st) -> Bool

True while a term without a per-particle virial decomposition (the
reciprocal-space electrostatic tensor) contributes to `st.virial_global`.
"""
has_global_virial(st::SimulationState) = st.electrostatics !== nothing || st.dispersion !== nothing

"""
    global_virial_trace(st; accumulated=false)

Trace of the global virial contribution (zero without such terms).
"""
function global_virial_trace(st::SimulationState{T}; accumulated::Bool=false) where {T<:AbstractFloat}
    has_global_virial(st) || return zero(T)
    D = _is_3d(st) ? 3 : 2
    g = Array(accumulated ? st.virial_global_accum : st.virial_global)
    return T(Base.sum(view(g, 1:D)))
end

@inline function _virial_buffer(st::SimulationState, part::Symbol, accumulated::Bool)
    if accumulated
        part === :total || throw(ArgumentError("only the total virial tensor has an accumulated buffer"))
        return st.virial_tensor_accum
    end
    if part === :total
        return st.virial_tensor
    elseif part === :nonbonded
        return st.virial_nonbonded
    elseif part === :bonded
        return st.virial_bonded
    end
    throw(ArgumentError("unknown virial part $(part); use :total, :nonbonded, :bonded, or :reciprocal"))
end

"""
    virial_tensor(st; part=:total, accumulated=false)

Return the particle-summed configurational virial tensor components as a
`NamedTuple`. The stored sign convention is the raw configurational virial
`W = Σ r_ij ⊗ F_ij`, so pressure/stress formulas may need an additional minus
sign depending on convention.

Component ordering follows:
- 2D: `(:xx, :yy, :xy)`
- 3D: `(:xx, :yy, :zz, :xy, :xz, :yz)`

`part` selects `:total` (per-particle terms, reciprocal-space electrostatic
virial and rigid-water constraint virial), `:nonbonded` (vdW plus real-space
Coulomb and exception corrections), `:bonded`, or `:reciprocal` (the global
electrostatic mesh tensor only).

The primary buffers remain GPU-resident in `SimulationState`; this helper
reduces the selected tensor to a small host-side summary for diagnostics.
Virial buffers are refreshed by force evaluations with `compute_energy=true`.
Rigid-water contributions are recomputed from current coordinates, velocities
and conservative forces when sampled; they are not stored in `st.virial`.
"""
function virial_tensor(st::SimulationState{T}; part::Symbol=:total, accumulated::Bool=false) where {T<:AbstractFloat}
    (st.rigid_water !== nothing || st.constraint_clusters !== nothing) && !accumulated && part === :total &&
        evaluate_configuration!(st, EvaluationRequest(virial=true))
    comps = if part === :reciprocal
        Array(accumulated ? st.virial_global_accum : st.virial_global)
    else
        c = vec(Array(CUDA.sum(_virial_buffer(st, part, accumulated); dims=1)))
        part === :total && has_global_virial(st) &&
            (c .+= Array(accumulated ? st.virial_global_accum : st.virial_global))
        c
    end
    if part === :total && (st.rigid_water !== nothing || st.constraint_clusters !== nothing)
        comps .+= _constraint_virial_components(st; accumulated)
    end
    if st.rz === nothing
        return (xx=comps[1], yy=comps[2], xy=comps[3])
    end
    return (xx=comps[1], yy=comps[2], zz=comps[3], xy=comps[4], xz=comps[5], yz=comps[6])
end

"""
    total_virial_tensor(st::SimulationState) -> Tuple

Evaluate the configuration with virial accumulation enabled and return the total
configurational virial tensor components as a tuple of `Float64` values
(`(xx, yy, xy)` in 2D, `(xx, yy, zz, xy, xz, yz)` in 3D).
"""
function total_virial_tensor(st::SimulationState)
    evaluate_configuration!(st, EvaluationRequest(virial=true))
    vt = virial_tensor(st; part=:total)
    return st.rz === nothing ?
        (Float64(vt.xx), Float64(vt.yy), Float64(vt.xy)) :
        (Float64(vt.xx), Float64(vt.yy), Float64(vt.zz), Float64(vt.xy), Float64(vt.xz), Float64(vt.yz))
end

function _molecular_virial_tensor(st::SimulationState)
    W = total_virial_tensor(st)
    (st.rz === nothing || (st.rigid_water === nothing && st.constraint_clusters === nothing)) && return W
    cc = _constraint_virial_components(st)
    w = Float64[W[k] - cc[k] for k in 1:6]
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    fx = Float64.(Array(st.fx)); fy = Float64.(Array(st.fy)); fz = Float64.(Array(st.fz))
    tb = _current_triclinic(st)
    if st.rigid_water !== nothing
        ws = st.rigid_water.workspace
        atoms = Array(ws.atoms); ims = Array(ws.inverse_masses)
        @inbounds for k in eachindex(atoms)
            i1, i2, i3 = atoms[k]; im1, im2, im3 = ims[k]
            m1 = 1.0 / Float64(im1); m2 = 1.0 / Float64(im2); m3 = 1.0 / Float64(im3)
            invM = 1.0 / (m1 + m2 + m3)
            d2 = Definitions.triclinic_delta(tb, rx[i2] - rx[i1], ry[i2] - ry[i1], rz[i2] - rz[i1])
            d3 = Definitions.triclinic_delta(tb, rx[i3] - rx[i1], ry[i3] - ry[i1], rz[i3] - rz[i1])
            cx = (m2 * d2[1] + m3 * d3[1]) * invM
            cy = (m2 * d2[2] + m3 * d3[2]) * invM
            cz = (m2 * d2[3] + m3 * d3[3]) * invM
            for (idx, dx, dy, dz) in ((i1, -cx, -cy, -cz),
                                      (i2, d2[1] - cx, d2[2] - cy, d2[3] - cz),
                                      (i3, d3[1] - cx, d3[2] - cy, d3[3] - cz))
                w[1] -= dx * fx[idx]; w[2] -= dy * fy[idx]; w[3] -= dz * fz[idx]
                w[4] -= 0.5 * (dx * fy[idx] + dy * fx[idx])
                w[5] -= 0.5 * (dx * fz[idx] + dz * fx[idx])
                w[6] -= 0.5 * (dy * fz[idx] + dz * fy[idx])
            end
        end
    end
    if st.constraint_clusters !== nothing
        cws = st.constraint_clusters.workspace
        im_all = st.inv_mass_particle === nothing ? nothing : Float64.(Array(st.inv_mass_particle))
        @inline mass_of(i) = im_all === nothing ? Float64(st.mass) : 1.0 / im_all[i]
        for sc in ConstraintClusters.star_cluster_members(cws)
            ic = Int(sc.c); k = Int(sc.k); mc = mass_of(ic)
            mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0
            ds = Vector{NTuple{3,Float64}}(undef, k)
            for m in 1:k
                jm = Int(sc.h[m]); mm = mass_of(jm)
                d = Definitions.triclinic_delta(tb, rx[jm] - rx[ic], ry[jm] - ry[ic], rz[jm] - rz[ic])
                ds[m] = d; mtot += mm; cx += mm * d[1]; cy += mm * d[2]; cz += mm * d[3]
            end
            invM = 1.0 / mtot; cx *= invM; cy *= invM; cz *= invM
            w[1] -= (-cx) * fx[ic]; w[2] -= (-cy) * fy[ic]; w[3] -= (-cz) * fz[ic]
            w[4] -= 0.5 * ((-cx) * fy[ic] + (-cy) * fx[ic])
            w[5] -= 0.5 * ((-cx) * fz[ic] + (-cz) * fx[ic])
            w[6] -= 0.5 * ((-cy) * fz[ic] + (-cz) * fy[ic])
            for m in 1:k
                jm = Int(sc.h[m]); d = ds[m]
                dx = d[1] - cx; dy = d[2] - cy; dz = d[3] - cz
                w[1] -= dx * fx[jm]; w[2] -= dy * fy[jm]; w[3] -= dz * fz[jm]
                w[4] -= 0.5 * (dx * fy[jm] + dy * fx[jm])
                w[5] -= 0.5 * (dx * fz[jm] + dz * fx[jm])
                w[6] -= 0.5 * (dy * fz[jm] + dz * fy[jm])
            end
        end
        for gc in ConstraintClusters.general_cluster_members(cws)
            na = length(gc.atoms); na > 0 || continue
            ox = zeros(Float64, na); oy = zeros(Float64, na); oz = zeros(Float64, na)
            adj = [Int[] for _ in 1:na]
            for (u, v) in zip(gc.e1, gc.e2); push!(adj[u], v); push!(adj[v], u); end
            vis = falses(na); vis[1] = true; q = Int[1]
            while !isempty(q)
                p = popfirst!(q); jp = Int(gc.atoms[p])
                for c in adj[p]
                    vis[c] && continue; vis[c] = true; jc = Int(gc.atoms[c])
                    d = Definitions.triclinic_delta(tb, rx[jc] - rx[jp], ry[jc] - ry[jp], rz[jc] - rz[jp])
                    ox[c] = ox[p] + d[1]; oy[c] = oy[p] + d[2]; oz[c] = oz[p] + d[3]
                    push!(q, c)
                end
            end
            mtot = 0.0; cx = 0.0; cy = 0.0; cz = 0.0
            for a in 1:na
                ma = mass_of(Int(gc.atoms[a]))
                mtot += ma; cx += ma * ox[a]; cy += ma * oy[a]; cz += ma * oz[a]
            end
            invM = 1.0 / mtot; cx *= invM; cy *= invM; cz *= invM
            for a in 1:na
                ja = Int(gc.atoms[a])
                dx = ox[a] - cx; dy = oy[a] - cy; dz = oz[a] - cz
                w[1] -= dx * fx[ja]; w[2] -= dy * fy[ja]; w[3] -= dz * fz[ja]
                w[4] -= 0.5 * (dx * fy[ja] + dy * fx[ja])
                w[5] -= 0.5 * (dx * fz[ja] + dz * fx[ja])
                w[6] -= 0.5 * (dy * fz[ja] + dz * fy[ja])
            end
        end
    end
    return (w[1], w[2], w[3], w[4], w[5], w[6])
end

function _combine_virial2_kernel!(virial::CuDeviceVector{T},
                                  total::CuDeviceMatrix{T},
                                  nonbonded::CuDeviceMatrix{T},
                                  bonded::CuDeviceMatrix{T}) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(virial); if i > N; return; end
    @inbounds begin
        vxx = nonbonded[i, 1] + bonded[i, 1]
        vyy = nonbonded[i, 2] + bonded[i, 2]
        vxy = nonbonded[i, 3] + bonded[i, 3]
        total[i, 1] = vxx
        total[i, 2] = vyy
        total[i, 3] = vxy
        virial[i] = vxx + vyy
    end
    return
end

function _combine_virial3_kernel!(virial::CuDeviceVector{T},
                                  total::CuDeviceMatrix{T},
                                  nonbonded::CuDeviceMatrix{T},
                                  bonded::CuDeviceMatrix{T}) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(virial); if i > N; return; end
    @inbounds begin
        vxx = nonbonded[i, 1] + bonded[i, 1]
        vyy = nonbonded[i, 2] + bonded[i, 2]
        vzz = nonbonded[i, 3] + bonded[i, 3]
        vxy = nonbonded[i, 4] + bonded[i, 4]
        vxz = nonbonded[i, 5] + bonded[i, 5]
        vyz = nonbonded[i, 6] + bonded[i, 6]
        total[i, 1] = vxx
        total[i, 2] = vyy
        total[i, 3] = vzz
        total[i, 4] = vxy
        total[i, 5] = vxz
        total[i, 6] = vyz
        virial[i] = vxx + vyy + vzz
    end
    return
end

function _combine_virial!(st::SimulationState{T}) where {T<:AbstractFloat}
    N = length(st.virial)
    N == 0 && return nothing
    threads = min(256, N)
    blocks = cld(N, threads)
    if st.rz === nothing
        k = CUDA.@cuda launch=false _combine_virial2_kernel!(st.virial, st.virial_tensor, st.virial_nonbonded, st.virial_bonded)
        k(st.virial, st.virial_tensor, st.virial_nonbonded, st.virial_bonded; threads, blocks)
    else
        k = CUDA.@cuda launch=false _combine_virial3_kernel!(st.virial, st.virial_tensor, st.virial_nonbonded, st.virial_bonded)
        k(st.virial, st.virial_tensor, st.virial_nonbonded, st.virial_bonded; threads, blocks)
    end
    return nothing
end

function _accumulate_virial2!(virial_accum::CuDeviceVector{TA},
                              virial::CuDeviceVector{T},
                              virial_tensor_accum::CuDeviceMatrix{TA},
                              virial_tensor::CuDeviceMatrix{T}) where {TA<:AbstractFloat,T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(virial); if i > N; return; end
    @inbounds begin
        virial_accum[i] += TA(virial[i])
        virial_tensor_accum[i, 1] += TA(virial_tensor[i, 1])
        virial_tensor_accum[i, 2] += TA(virial_tensor[i, 2])
        virial_tensor_accum[i, 3] += TA(virial_tensor[i, 3])
    end
    return
end

function _accumulate_virial3!(virial_accum::CuDeviceVector{TA},
                              virial::CuDeviceVector{T},
                              virial_tensor_accum::CuDeviceMatrix{TA},
                              virial_tensor::CuDeviceMatrix{T}) where {TA<:AbstractFloat,T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(virial); if i > N; return; end
    @inbounds begin
        virial_accum[i] += TA(virial[i])
        virial_tensor_accum[i, 1] += TA(virial_tensor[i, 1])
        virial_tensor_accum[i, 2] += TA(virial_tensor[i, 2])
        virial_tensor_accum[i, 3] += TA(virial_tensor[i, 3])
        virial_tensor_accum[i, 4] += TA(virial_tensor[i, 4])
        virial_tensor_accum[i, 5] += TA(virial_tensor[i, 5])
        virial_tensor_accum[i, 6] += TA(virial_tensor[i, 6])
    end
    return
end

"""
    accumulate_virial!(st)

Add the instantaneous virial trace and total virial tensor into their
per-interval accumulators, including the global (reciprocal electrostatic)
tensor. `st.virial` remains the scalar per-particle trace of the
configurational virial tensor for backward compatibility.
"""
function accumulate_virial!(st::SimulationState{T}) where {T<:AbstractFloat}
    if st.rigid_water !== nothing || st.constraint_clusters !== nothing
        evaluate_configuration!(st, EvaluationRequest(virial=true))
        st.rigid_water === nothing || _constraint_virial_buffer(st)
        st.constraint_clusters === nothing || _cluster_virial_buffer(st)
    end
    N = length(st.virial)
    N == 0 && return nothing
    threads = min(256, N)
    blocks  = cld(N, threads)
    if st.rz === nothing
        k = CUDA.@cuda launch=false _accumulate_virial2!(st.virial_accum, st.virial, st.virial_tensor_accum, st.virial_tensor)
        k(st.virial_accum, st.virial, st.virial_tensor_accum, st.virial_tensor; threads, blocks)
    else
        k = CUDA.@cuda launch=false _accumulate_virial3!(st.virial_accum, st.virial, st.virial_tensor_accum, st.virial_tensor)
        k(st.virial_accum, st.virial, st.virial_tensor_accum, st.virial_tensor; threads, blocks)
    end
    has_global_virial(st) && (st.virial_global_accum .+= st.virial_global)
    st.rigid_water === nothing || (st.rigid_water.virial_accum .+= st.rigid_water.virial)
    st.constraint_clusters === nothing || (st.constraint_clusters.virial_accum .+= st.constraint_clusters.virial)
    return nothing
end
