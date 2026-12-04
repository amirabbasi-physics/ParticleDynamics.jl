# Feature: periodic device-resident center-of-mass (COM) linear momentum removal.
# Runs inside captured CUDA graphs after the completed step's final kick (`after_kick!`)
# every `interval` steps (`(state[DN_STEP] + 1) % interval == 0`), using Float64 warp/block
# reductions to subtract v_com = (Σ m_i v_i) / (Σ m_i) from all positive-mass mobile atoms
# while keeping per-particle `Ekin` consistent and subtracting D translational DOF.
# Uniform velocity shifts preserve all holonomic distance velocity constraints exactly.

struct COMRemoverFeature{M} <: EngineFeature
    interval::Int32
    dim::Int
    mass_arr::M             # state.mass_particle (or nothing for uniform mass; sorted by MassFeature)
    mass_scalar::Float64
    buf::CuVector{Float64}  # [Px, Py, Pz, Mtot]
end

function make_feature(::Type{COMRemoverFeature}, st::SC.SimulationState{T}, spec) where {T}
    (SC._com_removal_active(st) && !(spec isa BrownianFamily)) || return nothing
    dim = st.rz === nothing ? 2 : 3
    return COMRemoverFeature(Int32(st.com_remove_interval), dim, st.mass_particle, Float64(st.mass), CUDA.zeros(Float64, 4))
end
feature_signature(::Type{COMRemoverFeature}, st, spec) =
    (SC._com_removal_active(st) && !(spec isa BrownianFamily)) ? st.com_remove_interval : 0
constrained_dof(f::COMRemoverFeature) = f.dim

@inline function _com_warp_sum(x::Float64)
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    return x
end

function _com_accum_kernel!(buf, v::NTuple{D,<:CuDeviceVector{T}}, mass_arr, mass_scalar::Float64,
                            state, interval::Int32) where {D,T}
    ((UInt64(@inbounds state[NL.DN_STEP]) + UInt64(1)) % UInt64(interval) != UInt64(0)) && return nothing
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    spx = CuStaticSharedArray(Float64, 8)
    spy = CuStaticSharedArray(Float64, 8)
    spz = CuStaticSharedArray(Float64, 8)
    sm  = CuStaticSharedArray(Float64, 8)
    px = 0.0; py = 0.0; pz = 0.0; m = 0.0
    if i <= length(v[1])
        @inbounds begin
            mi = mass_arr === nothing ? mass_scalar : Float64(mass_arr[i])
            if mi > 0.0
                m = mi
                px = mi * Float64(v[1][i])
                py = mi * Float64(v[2][i])
                if D == 3
                    pz = mi * Float64(v[3][i])
                end
            end
        end
    end
    px = _com_warp_sum(px)
    py = _com_warp_sum(py)
    if D == 3
        pz = _com_warp_sum(pz)
    end
    m = _com_warp_sum(m)
    @inbounds if lane == Int32(0)
        spx[warp] = px; spy[warp] = py; sm[warp] = m
        D == 3 && (spz[warp] = pz)
    end
    sync_threads()
    @inbounds if warp == Int32(1)
        nwarps = (blockDim().x + Int32(31)) >> Int32(5)
        bpx = lane < nwarps ? spx[lane + Int32(1)] : 0.0
        bpy = lane < nwarps ? spy[lane + Int32(1)] : 0.0
        bpz = (D == 3 && lane < nwarps) ? spz[lane + Int32(1)] : 0.0
        bm  = lane < nwarps ? sm[lane + Int32(1)] : 0.0
        bpx = _com_warp_sum(bpx)
        bpy = _com_warp_sum(bpy)
        D == 3 && (bpz = _com_warp_sum(bpz))
        bm  = _com_warp_sum(bm)
        if lane == Int32(0) && bm > 0.0
            Definitions.@red buf[1] += bpx
            Definitions.@red buf[2] += bpy
            D == 3 && (Definitions.@red buf[3] += bpz)
            Definitions.@red buf[4] += bm
        end
    end
    return nothing
end

function _com_subtract_kernel!(buf, v::NTuple{D,<:CuDeviceVector{T}}, Ekin, mass_arr, mass_scalar::Float64,
                               state, interval::Int32) where {D,T}
    ((UInt64(@inbounds state[NL.DN_STEP]) + UInt64(1)) % UInt64(interval) != UInt64(0)) && return nothing
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(v[1]) && return nothing
    @inbounds begin
        mtot = buf[4]
        mtot > 0.0 || return nothing
        mi = mass_arr === nothing ? mass_scalar : Float64(mass_arr[i])
        mi > 0.0 || return nothing
        invM = inv(mtot)
        vxn = Float64(v[1][i]) - buf[1] * invM
        vyn = Float64(v[2][i]) - buf[2] * invM
        v[1][i] = T(vxn)
        v[2][i] = T(vyn)
        if D == 3
            vzn = Float64(v[3][i]) - buf[3] * invM
            v[3][i] = T(vzn)
            Ekin === nothing || (Ekin[i] = T(0.5 * mi * (vxn * vxn + vyn * vyn + vzn * vzn)))
        else
            Ekin === nothing || (Ekin[i] = T(0.5 * mi * (vxn * vxn + vyn * vyn)))
        end
    end
    return nothing
end

function _com_reset_kernel!(buf, state, interval::Int32)
    ((UInt64(@inbounds state[NL.DN_STEP]) + UInt64(1)) % UInt64(interval) != UInt64(0)) && return nothing
    t = threadIdx().x
    t <= Int32(4) && (@inbounds buf[t] = 0.0)
    return nothing
end

function after_kick!(run, com::COMRemoverFeature; energy::Bool, launch::Bool=true)
    s = run.neighbors.state
    N = length(run.v[1])
    N <= 1 && return nothing
    th = run.thermostat
    ekin = (th !== nothing && hasproperty(th, :Ekin)) ? th.Ekin : nothing
    a1 = (com.buf, run.v, com.mass_arr, com.mass_scalar, s, com.interval)
    a2 = (com.buf, run.v, ekin, com.mass_arr, com.mass_scalar, s, com.interval)
    a3 = (com.buf, s, com.interval)
    k1 = @cuda launch=false NL._device_if_valid!(s, _com_accum_kernel!, a1...)
    k2 = @cuda launch=false NL._device_if_valid!(s, _com_subtract_kernel!, a2...)
    k3 = @cuda launch=false NL._device_if_valid!(s, _com_reset_kernel!, a3...)
    if launch
        bl = cld(N, 256)
        k1(s, _com_accum_kernel!, a1...; threads=256, blocks=bl)
        k2(s, _com_subtract_kernel!, a2...; threads=256, blocks=bl)
        k3(s, _com_reset_kernel!, a3...; threads=32, blocks=1)
    end
    return nothing
end
