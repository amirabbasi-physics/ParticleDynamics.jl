# =========================
#   Energy accumulation (GPU)
# =========================
function _accumulate_energies!(Ekin_accum, Epot_accum, Ekin, Epot)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(Ekin); if i > N; return; end
    @inbounds begin
        TA = eltype(Ekin_accum)
        Ekin_accum[i] += TA(Ekin[i])
        Epot_accum[i] += TA(Epot[i])
    end
    return
end

"""
    accumulate_energies!(st)

Add the instantaneous `Ekin`/`Epot` buffers into their per-interval accumulators.
Call once per logging interval before computing entropy production.
"""
function accumulate_energies!(st::SimulationState{T}) where {T<:AbstractFloat}
    N = length(st.Ekin)
    N == 0 && return nothing
    threads = min(256, N)
    blocks  = cld(N, threads)
    k = CUDA.@cuda launch=false _accumulate_energies!(st.Ekin_accum, st.Epot_accum, st.Ekin, st.Epot)
    k(st.Ekin_accum, st.Epot_accum, st.Ekin, st.Epot; threads, blocks)
    return nothing
end
