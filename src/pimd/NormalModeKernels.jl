# ------------------------------------------------------------------
# Fused 2-buffer SMEM GPU & CPU normal-mode kernels, cached device
# SMEM probe, Markland-Manolopoulos contraction / force projection,
# and exact centroid virial kinetic-energy & pressure estimators.
# ------------------------------------------------------------------

include("NormalModeOps.jl")

# ------------------ GPU Kernels (zero raw CUDA.@atomic, 0 B local spill) ------------------

function _pimd_zero_scratch_kernel!(buf)
    if threadIdx().x == Int32(1) && blockIdx().x == Int32(1)
        @inbounds begin
            buf[Int32(1)] = 0.0
            buf[Int32(2)] = 0.0
        end
    end
    return nothing
end

function _pimd_advance_step_kernel!(step_dev)
    if threadIdx().x == Int32(1) && blockIdx().x == Int32(1)
        @inbounds step_dev[Int32(1)] += UInt64(1)
    end
    return nothing
end

function _pimd_kick_half_kernel!(vx, vy, vz, fx, fy, fz, inv_mass, half_dt::T,
                                 N::Int32, P::Int32, ::Val{D}) where {T,D}
    idx = (Int32(blockIdx().x) - Int32(1)) * Int32(blockDim().x) + Int32(threadIdx().x)
    total = N * P
    idx > total && return nothing
    b = (idx - Int32(1)) ÷ N + Int32(1)
    i = idx - (b - Int32(1)) * N
    @inbounds begin
        h = half_dt * inv_mass[i]
        vx[i, b] = fma(h, fx[i, b], vx[i, b])
        vy[i, b] = fma(h, fy[i, b], vy[i, b])
        D == 3 && (vz[i, b] = fma(h, fz[i, b], vz[i, b]))
    end
    return nothing
end

# Fused 2-buffer SMEM 1D normal-mode propagator: each thread owns one atom `i`,
# bank-conflict-free SMEM layout `s[tid + j * bdim]` (nbuf = 2 for ALL phases 0,1,2;
# P=64, F64 uses 1024 B/thr -> >= 32 thr/CTA = 100% warp utilization; zero .local spill).
function _pimd_nm_smem_kernel!(rx, ry, rz, vx, vy, vz, fx, fy, fz,
                               mass, inv_mass, C_nm, tw_c, tw_s,
                               r11, r12, r21, r22, c1, c2,
                               k0_buf, box::NTuple{D,T}, kick_dt::T, kT_bead::T,
                               seed::UInt64, step_src, N::Int32, P::Int32,
                               n4::Int32, n2::Int32, n3::Int32,
                               ::Val{D}, ::Val{DO_KICK}, ::Val{PHASE},
                               ::Val{USE_FFT}, ::Val{FAST_RNG}) where {T,D,DO_KICK,PHASE,USE_FFT,FAST_RNG}
    bdim = blockDim().x % Int32
    tid = threadIdx().x % Int32
    i = ((blockIdx().x % Int32) - Int32(1)) * bdim + tid
    smem = @inbounds CUDA.CuDynamicSharedArray(T, Int(Int32(2) * bdim * P), 0)
    base_q = tid
    base_v = tid + bdim * P
    C_c   = CUDA.Const(C_nm)
    tw_cc = CUDA.Const(tw_c); tw_sc = CUDA.Const(tw_s)
    r11_c = CUDA.Const(r11);  r12_c = CUDA.Const(r12)
    r21_c = CUDA.Const(r21);  r22_c = CUDA.Const(r22)
    c1_c  = CUDA.Const(c1);   c2_c  = CUDA.Const(c2)
    step_val = _pimd_read_step(step_src)
    inv_sP  = inv(Base.sqrt_llvm(T(P)))
    inv_s2P = inv(Base.sqrt_llvm(T(2) * T(P)))
    k0_acc = 0.0
    if i <= N
        @inbounds begin
            im_i = inv_mass[i]
            m_i = mass[i]
            h_kick = kick_dt * im_i
            sigma_v = Base.sqrt_llvm(kT_bead * im_i)
            alpha_cent = PHASE == 2 ? T(k0_buf[Int32(2)]) : one(T)
            for d in Int32(1):Int32(D)
                q_arr = d == Int32(1) ? rx : (d == Int32(2) ? ry : rz)
                v_arr = d == Int32(1) ? vx : (d == Int32(2) ? vy : vz)
                f_arr = d == Int32(1) ? fx : (d == Int32(2) ? fy : fz)
                Ld = _pimd_box_d(box, d)
                invLd = isfinite(Ld) ? inv(Ld) : zero(T)
                if USE_FFT
                    if PHASE == 2
                        _pimd_nm_fft_phase2_dim!(q_arr, v_arr, smem, base_q, smem, base_v, bdim,
                                                 tw_cc, tw_sc, r11_c, r12_c, r21_c, r22_c,
                                                 i, P, n4, n2, n3, Ld, invLd, alpha_cent, inv_sP, inv_s2P)
                    else
                        k0_acc += _pimd_nm_fft_phase01_dim!(
                            q_arr, v_arr, f_arr, smem, base_q, smem, base_v, bdim,
                            tw_cc, tw_sc, r11_c, r12_c, r21_c, r22_c, c1_c, c2_c,
                            i, d, P, n4, n2, n3, Ld, invLd, h_kick, sigma_v, m_i,
                            inv_sP, inv_s2P, seed, step_val, Val(DO_KICK), Val(PHASE), Val(FAST_RNG))
                    end
                else
                    k0_acc += _pimd_nm_matvec_dim!(
                        q_arr, v_arr, f_arr, smem, base_q, smem, base_v, bdim,
                        C_c, r11_c, r12_c, r21_c, r22_c, c1_c, c2_c,
                        i, d, P, Ld, invLd, h_kick, sigma_v, m_i, alpha_cent,
                        seed, step_val, Val(DO_KICK), Val(PHASE), Val(FAST_RNG))
                end
            end
        end
    end
    if PHASE == 1
        k0_acc += CUDA.shfl_down_sync(0xffffffff, k0_acc, UInt32(16))
        k0_acc += CUDA.shfl_down_sync(0xffffffff, k0_acc, UInt32(8))
        k0_acc += CUDA.shfl_down_sync(0xffffffff, k0_acc, UInt32(4))
        k0_acc += CUDA.shfl_down_sync(0xffffffff, k0_acc, UInt32(2))
        k0_acc += CUDA.shfl_down_sync(0xffffffff, k0_acc, UInt32(1))
        ((tid - Int32(1)) & Int32(31)) == Int32(0) && k0_acc != 0.0 && (@inbounds Definitions.@red k0_buf[1] += k0_acc)
    end
    return nothing
end

function _pimd_pile_g_csvr_kernel!(k0_buf, Kbar::Float64, c_cent::Float64, Nf::Int32,
                                   seed::UInt64, step_src)
    if threadIdx().x == Int32(1) && blockIdx().x == Int32(1)
        @inbounds begin
            step_val = _pimd_read_step(step_src)
            K0 = k0_buf[Int32(1)]
            k0_buf[Int32(2)] = _pimd_csvr_alpha(K0, Kbar, c_cent, Int(Nf), seed, step_val)
        end
    end
    return nothing
end

function _pimd_contract_kernel!(rx_c, ry_c, rz_c, rx, ry, rz, T_con,
                                box::NTuple{D,T}, N::Int32, P::Int32, Pc::Int32, ::Val{D}) where {T,D}
    i = (Int32(blockIdx().x) - Int32(1)) * Int32(blockDim().x) + Int32(threadIdx().x)
    i > N && return nothing
    Tc = CUDA.Const(T_con)
    @inbounds for d in Int32(1):Int32(D)
        q_in = d == Int32(1) ? rx : (d == Int32(2) ? ry : rz)
        q_out = d == Int32(1) ? rx_c : (d == Int32(2) ? ry_c : rz_c)
        Ld = _pimd_box_d(box, d); invLd = isfinite(Ld) ? inv(Ld) : zero(T)
        qref = q_in[i, Int32(1)]
        for c in Int32(1):Pc
            acc = 0.0
            for b in Int32(2):P
                acc = fma(Tc[c, b], Float64(_pimd_mic(q_in[i, b] - qref, Ld, invLd)), acc)
            end
            q_out[i, c] = _pimd_wrap(T(Float64(qref) + acc), Ld, invLd)
        end
    end
    return nothing
end

function _pimd_project_forces_kernel!(fx, fy, fz, fx_c, fy_c, fz_c, T_proj,
                                      N::Int32, P::Int32, Pc::Int32, ::Val{D}) where {D}
    i = (Int32(blockIdx().x) - Int32(1)) * Int32(blockDim().x) + Int32(threadIdx().x)
    i > N && return nothing
    T = eltype(fx)
    Tp = CUDA.Const(T_proj)
    @inbounds for d in Int32(1):Int32(D)
        f_out = d == Int32(1) ? fx : (d == Int32(2) ? fy : fz)
        f_in = d == Int32(1) ? fx_c : (d == Int32(2) ? fy_c : fz_c)
        for b in Int32(1):P
            acc = zero(T)
            for c in Int32(1):Pc
                acc = fma(Tp[b, c], f_in[i, c], acc)
            end
            f_out[i, b] += acc
        end
    end
    return nothing
end

function _pimd_estimators_kernel!(out, rx, ry, rz, fx, fy, fz, mass, box::NTuple{D,T},
                                  ωP2::Float64, N::Int32, P::Int32, ::Val{D}) where {T,D}
    i = (Int32(blockIdx().x) - Int32(1)) * Int32(blockDim().x) + Int32(threadIdx().x)
    cv = 0.0; spr = 0.0; rg2 = 0.0
    if i <= N
        invP = inv(Float64(P))
        @inbounds begin
            m_i = Float64(mass[i])
            for d in Int32(1):Int32(D)
                q_arr = d == Int32(1) ? rx : (d == Int32(2) ? ry : rz)
                f_arr = d == Int32(1) ? fx : (d == Int32(2) ? fy : fz)
                Ld = _pimd_box_d(box, d); invLd = isfinite(Ld) ? inv(Ld) : zero(T)
                qref = q_arr[i, Int32(1)]
                mean_dq = 0.0
                for b in Int32(2):P
                    mean_dq += Float64(_pimd_mic(q_arr[i, b] - qref, Ld, invLd))
                end
                mean_dq *= invP
                prev_dq = 0.0
                for b in Int32(1):P
                    dq = b == Int32(1) ? 0.0 : Float64(_pimd_mic(q_arr[i, b] - qref, Ld, invLd))
                    rel = dq - mean_dq
                    cv -= rel * Float64(f_arr[i, b])
                    rg2 += rel * rel
                    if b > Int32(1)
                        dd = dq - prev_dq
                        spr += m_i * ωP2 * dd * dd
                    end
                    prev_dq = dq
                end
                if P > Int32(1)
                    spr += m_i * ωP2 * prev_dq * prev_dq
                end
            end
        end
    end
    for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
        cv  += CUDA.shfl_down_sync(0xffffffff, cv, off)
        spr += CUDA.shfl_down_sync(0xffffffff, spr, off)
        rg2 += CUDA.shfl_down_sync(0xffffffff, rg2, off)
    end
    if ((Int32(threadIdx().x) - Int32(1)) & Int32(31)) == Int32(0)
        @inbounds begin
            cv  != 0.0 && (Definitions.@red out[1] += cv)
            spr != 0.0 && (Definitions.@red out[2] += spr)
            rg2 != 0.0 && (Definitions.@red out[3] += rg2)
        end
    end
    return nothing
end

# ------------------ Cached Device SMEM & Host/Device Launchers ------------------

const _PIMD_MAX_SMEM_FAST = zeros(Int, 64)
const _PIMD_MAX_SMEM_LOCK = ReentrantLock()

@inline function _pimd_cached_max_smem(dev_id::Int, query_fn)
    idx = dev_id + 1
    if 1 <= idx <= length(_PIMD_MAX_SMEM_FAST)
        cached = @inbounds _PIMD_MAX_SMEM_FAST[idx]
        cached > 0 && return cached
        val = Int(query_fn())
        @lock _PIMD_MAX_SMEM_LOCK begin
            @inbounds _PIMD_MAX_SMEM_FAST[idx] = val
        end
        return val
    end
    return Int(query_fn())
end

function _pimd_reset_max_smem_cache!()
    @lock _PIMD_MAX_SMEM_LOCK fill!(_PIMD_MAX_SMEM_FAST, 0)
    return nothing
end

@inline function _pimd_device_max_smem()
    dev = CUDA.device()
    return _pimd_cached_max_smem(Int(CUDA.deviceid(dev)),
        () -> CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK))
end

@inline function _pimd_smem_launch_config(::Type{T}, P::Int, nbuf::Int;
                                          max_smem::Int=49152,
                                          require_warp::Bool=(nbuf == 2)) where {T}
    per_thr = nbuf * max(P, 1) * sizeof(T)
    if require_warp
        max_t = (max_smem ÷ per_thr) & ~31
        max_t >= 32 || throw(ArgumentError(
            "GPU PILE-G SMEM normal-mode kernel requires at least $(32 * per_thr) B <= $(max_smem) B (T=$T, P=$P)."))
        threads = min(128, max_t)
        return threads, threads * per_thr
    end
    max_t = max_smem ÷ per_thr
    max_t >= 1 || throw(ArgumentError(
        "GPU SMEM normal-mode kernel requires at least $(per_thr) B <= $(max_smem) B (T=$T, P=$P)."))
    threads = max_t >= 32 ? min(128, max_t & ~31) : (max_t >= 16 ? 16 : max_t)
    return threads, threads * per_thr
end

"""
    pimd_kick_half!(state::RingPolymerState, dt::Real) -> state

Apply a half-step velocity kick `v_b += (dt/2) * inv_mass * F_b` across all beads.
"""
function pimd_kick_half!(st::RingPolymerState{T,D,<:CUDA.CuMatrix}, dt::Real) where {T,D}
    N = n_atoms(st); P = n_beads(st)
    total = N * P
    total == 0 && return st
    threads = min(256, total)
    blocks = cld(total, threads)
    @cuda threads=threads blocks=blocks _pimd_kick_half_kernel!(
        st.vx, st.vy, st.vz, st.fx, st.fy, st.fz, st.inv_mass,
        T(0.5 * Float64(dt)), Int32(N), Int32(P), Val(D))
    return st
end

function pimd_kick_half!(st::RingPolymerState{T,D,Matrix{T}}, dt::Real) where {T,D}
    h = 0.5 * Float64(dt)
    N = n_atoms(st); P = n_beads(st)
    @inbounds for b in 1:P, i in 1:N
        hi = h * Float64(st.inv_mass[i])
        st.vx[i, b] = T(Float64(st.vx[i, b]) + hi * Float64(st.fx[i, b]))
        st.vy[i, b] = T(Float64(st.vy[i, b]) + hi * Float64(st.fy[i, b]))
        D == 3 && (st.vz[i, b] = T(Float64(st.vz[i, b]) + hi * Float64(st.fz[i, b])))
    end
    return st
end

"""
    pimd_normal_mode_step!(state::RingPolymerState, dt::Real;
                           do_kick=false, kick_scale=1.0,
                           fast_rng=state.fast_rng, step_dev=nothing) -> state

Execute the fused 2-buffer normal-mode BAOAB evolution (`[B(kick_scale * dt/2) ->] A(dt/2) -> O(dt) -> A(dt/2)`)
using `O(P log P)` radix-2/3/4 butterfly FFT (or general-`P` fallback), precomputed exact or Cayley
rotation matrices, and counter-based Philox RNG for `:pile_l`, `:pile_g`, `:trpmd`, or `:rpmd`.
Set `kick_scale=2.0` (with `do_kick=true`) to fuse the previous step's trailing `B(dt/2)` with the
current step's leading `B(dt/2)` into a single `B(dt)`. Pass `step_dev=state.step_dev` inside CUDA Graphs.
"""
function pimd_normal_mode_step!(st::RingPolymerState{T,D,<:CUDA.CuMatrix}, dt::Real;
                                do_kick::Bool=false,
                                kick_scale::Real=1.0,
                                fast_rng::Bool=st.fast_rng,
                                step_dev=nothing) where {T,D}
    step_dev === nothing && update_propagator!(st, dt)
    N = n_atoms(st); P = n_beads(st)
    N == 0 && return st
    kick_dt = T(0.5 * Float64(dt) * Float64(kick_scale))
    kT_bead = T(P * pimd_kT(st.spec))
    step_src = step_dev === nothing ? UInt64(st.step) : step_dev
    max_smem = _pimd_device_max_smem()
    use_fft = st.fft_smooth
    if st.spec.mode === :pile_g && st.c_centroid < 1.0
        threads, shmem = _pimd_smem_launch_config(T, P, 2; max_smem=max_smem, require_warp=true)
        blocks = cld(N, threads)
        @cuda threads=1 blocks=1 _pimd_zero_scratch_kernel!(st.scratch_f64)
        @cuda threads=threads blocks=blocks shmem=shmem _pimd_nm_smem_kernel!(
            st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.fx, st.fy, st.fz,
            st.mass, st.inv_mass, st.C_nm, st.tw_cos, st.tw_sin,
            st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
            st.scratch_f64, st.box, kick_dt, kT_bead, st.spec.seed, step_src,
            Int32(N), Int32(P), st.fft_n4, st.fft_n2, st.fft_n3,
            Val(D), Val(do_kick), Val(1), Val(use_fft), Val(fast_rng))
        Kbar = 0.5 * D * N * Float64(P) * pimd_kT(st.spec)
        @cuda threads=1 blocks=1 _pimd_pile_g_csvr_kernel!(
            st.scratch_f64, Kbar, st.c_centroid, Int32(D * N), st.spec.seed, step_src)
        @cuda threads=threads blocks=blocks shmem=shmem _pimd_nm_smem_kernel!(
            st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.fx, st.fy, st.fz,
            st.mass, st.inv_mass, st.C_nm, st.tw_cos, st.tw_sin,
            st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
            st.scratch_f64, st.box, kick_dt, kT_bead, st.spec.seed, step_src,
            Int32(N), Int32(P), st.fft_n4, st.fft_n2, st.fft_n3,
            Val(D), Val(false), Val(2), Val(use_fft), Val(fast_rng))
    else
        threads, shmem = _pimd_smem_launch_config(T, P, 2; max_smem=max_smem, require_warp=false)
        blocks = cld(N, threads)
        @cuda threads=threads blocks=blocks shmem=shmem _pimd_nm_smem_kernel!(
            st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.fx, st.fy, st.fz,
            st.mass, st.inv_mass, st.C_nm, st.tw_cos, st.tw_sin,
            st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
            st.scratch_f64, st.box, kick_dt, kT_bead, st.spec.seed, step_src,
            Int32(N), Int32(P), st.fft_n4, st.fft_n2, st.fft_n3,
            Val(D), Val(do_kick), Val(0), Val(use_fft), Val(fast_rng))
    end
    return st
end

function pimd_normal_mode_step!(st::RingPolymerState{T,D,Matrix{T}}, dt::Real;
                                do_kick::Bool=false,
                                kick_scale::Real=1.0,
                                fast_rng::Bool=st.fast_rng,
                                step_dev=nothing) where {T,D}
    update_propagator!(st, dt)
    N = n_atoms(st); P = n_beads(st)
    N == 0 && return st
    kick_dt = T(0.5 * Float64(dt) * Float64(kick_scale))
    kT_bead = T(Float64(P) * pimd_kT(st.spec))
    step_u64 = step_dev === nothing ? UInt64(st.step) : @inbounds step_dev[1]
    pile_g = st.spec.mode === :pile_g && st.c_centroid < 1.0
    q_buf = Vector{T}(undef, P); v_buf = Vector{T}(undef, P)
    inv_sP = inv(sqrt(T(P)))
    inv_s2P = inv(sqrt(T(2) * T(P)))
    K0 = 0.0
    @inbounds for d in Int32(1):Int32(D)
        q_arr = d == Int32(1) ? st.rx : (d == Int32(2) ? st.ry : st.rz)
        v_arr = d == Int32(1) ? st.vx : (d == Int32(2) ? st.vy : st.vz)
        f_arr = d == Int32(1) ? st.fx : (d == Int32(2) ? st.fy : st.fz)
        Ld = st.box[d]; invLd = isfinite(Ld) ? inv(Ld) : zero(T)
        for i in Int32(1):Int32(N)
            im_i = st.inv_mass[i]; m_i = st.mass[i]
            h_kick = kick_dt * im_i
            sigma_v = sqrt(kT_bead * im_i)
            if st.fft_smooth
                K0 += _pimd_nm_fft_phase01_dim!(
                    q_arr, v_arr, f_arr, q_buf, Int32(1), v_buf, Int32(1), Int32(1),
                    st.tw_cos, st.tw_sin, st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
                    i, d, Int32(P), st.fft_n4, st.fft_n2, st.fft_n3, Ld, invLd, h_kick, sigma_v, m_i,
                    inv_sP, inv_s2P, st.spec.seed, step_u64,
                    Val(do_kick), Val(pile_g ? 1 : 0), Val(fast_rng))
            else
                K0 += _pimd_nm_matvec_dim!(
                    q_arr, v_arr, f_arr, q_buf, Int32(1), v_buf, Int32(1), Int32(1),
                    st.C_nm, st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
                    i, d, Int32(P), Ld, invLd, h_kick, sigma_v, m_i, one(T),
                    st.spec.seed, step_u64, Val(do_kick), Val(pile_g ? 1 : 0), Val(fast_rng))
            end
        end
    end
    if pile_g
        Kbar = 0.5 * D * N * Float64(P) * pimd_kT(st.spec)
        α = T(_pimd_csvr_alpha(K0, Kbar, st.c_centroid, D * N, st.spec.seed, step_u64))
        @inbounds for d in Int32(1):Int32(D)
            q_arr = d == Int32(1) ? st.rx : (d == Int32(2) ? st.ry : st.rz)
            v_arr = d == Int32(1) ? st.vx : (d == Int32(2) ? st.vy : st.vz)
            f_arr = d == Int32(1) ? st.fx : (d == Int32(2) ? st.fy : st.fz)
            Ld = st.box[d]; invLd = isfinite(Ld) ? inv(Ld) : zero(T)
            for i in Int32(1):Int32(N)
                if st.fft_smooth
                    _pimd_nm_fft_phase2_dim!(
                        q_arr, v_arr, q_buf, Int32(1), v_buf, Int32(1), Int32(1),
                        st.tw_cos, st.tw_sin, st.r11, st.r12, st.r21, st.r22,
                        i, Int32(P), st.fft_n4, st.fft_n2, st.fft_n3, Ld, invLd, α, inv_sP, inv_s2P)
                else
                    _pimd_nm_matvec_dim!(
                        q_arr, v_arr, f_arr, q_buf, Int32(1), v_buf, Int32(1), Int32(1),
                        st.C_nm, st.r11, st.r12, st.r21, st.r22, st.c1, st.c2,
                        i, d, Int32(P), Ld, invLd, zero(T), zero(T), st.mass[i], α,
                        st.spec.seed, step_u64, Val(false), Val(2), Val(fast_rng))
                end
            end
        end
    end
    return st
end

"""
    pimd_contract_positions!(state::RingPolymerState) -> state

Compute Markland-Manolopoulos contracted bead coordinates `q_c = T_{P->Pc} q`
(unwrapped per atom via minimum image relative to bead 1) into `state.rx_c, ry_c[, rz_c]`.
"""
function pimd_contract_positions!(st::RingPolymerState{T,D,<:CUDA.CuMatrix}) where {T,D}
    Pc = st.spec.n_contract
    N = n_atoms(st); P = n_beads(st)
    (Pc > 0 && N > 0) || return st
    threads = min(256, N); blocks = cld(N, threads)
    @cuda threads=threads blocks=blocks _pimd_contract_kernel!(
        st.rx_c, st.ry_c, st.rz_c, st.rx, st.ry, st.rz, st.T_contract,
        st.box, Int32(N), Int32(P), Int32(Pc), Val(D))
    return st
end

function pimd_contract_positions!(st::RingPolymerState{T,D,Matrix{T}}) where {T,D}
    Pc = st.spec.n_contract
    Pc > 0 || return st
    N = n_atoms(st); P = n_beads(st)
    Tc = st.T_contract
    @inbounds for d in 1:D
        q_in = d == 1 ? st.rx : (d == 2 ? st.ry : st.rz)
        q_out = d == 1 ? st.rx_c : (d == 2 ? st.ry_c : st.rz_c)
        Ld = st.box[d]; invLd = isfinite(Ld) ? inv(Ld) : zero(T)
        for i in 1:N
            qref = q_in[i, 1]
            for c in 1:Pc
                acc = 0.0
                for b in 2:P
                    acc += Float64(Tc[c, b]) * Float64(_pimd_mic(q_in[i, b] - qref, Ld, invLd))
                end
                q_out[i, c] = _pimd_wrap(T(Float64(qref) + acc), Ld, invLd)
            end
        end
    end
    return st
end

"""
    pimd_project_forces!(state::RingPolymerState) -> state

Project contracted slow forces back onto all `P` full beads via
`F += (P / Pc) * T_{P->Pc}' * F_c`.
"""
function pimd_project_forces!(st::RingPolymerState{T,D,<:CUDA.CuMatrix}) where {T,D}
    Pc = st.spec.n_contract
    N = n_atoms(st); P = n_beads(st)
    (Pc > 0 && N > 0) || return st
    threads = min(256, N); blocks = cld(N, threads)
    @cuda threads=threads blocks=blocks _pimd_project_forces_kernel!(
        st.fx, st.fy, st.fz, st.fx_c, st.fy_c, st.fz_c, st.T_project,
        Int32(N), Int32(P), Int32(Pc), Val(D))
    return st
end

function pimd_project_forces!(st::RingPolymerState{T,D,Matrix{T}}) where {T,D}
    Pc = st.spec.n_contract
    Pc > 0 || return st
    N = n_atoms(st); P = n_beads(st)
    Tp = st.T_project
    @inbounds for d in 1:D
        f_out = d == 1 ? st.fx : (d == 2 ? st.fy : st.fz)
        f_in = d == 1 ? st.fx_c : (d == 2 ? st.fy_c : st.fz_c)
        for i in 1:N, b in 1:P
            acc = 0.0
            for c in 1:Pc
                acc += Float64(Tp[b, c]) * Float64(f_in[i, c])
            end
            f_out[i, b] = T(Float64(f_out[i, b]) + acc)
        end
    end
    return st
end
