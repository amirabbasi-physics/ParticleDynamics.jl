# Feature: Extended-Lagrangian Auxiliary Degrees of Freedom (`AuxiliaryDOFFeature`).
# Wraps one or more `SimulationCore.AuxiliaryDOFSpec`s attached to `st` and integrates
# them symplectically (`:nve` or `:langevin_baoab`) with optional `SumConstraint` or
# `HardWallConstraint` inside the exact same CUDA graphs as physical MD:
#   - `SumConstraint`: exact 2-kernel fusion (Reduce -> Apply) with ping-pong banks,
#     DF64 / fast-SFU noise in `:mixed`/`:f32`, strict FP64 in `:f64`, and race-free
#     inline `q_tgt` + `L.qs` + `L.posq[slot][4]` + `qbg` update when `couple_to_charge`.
#   - `NoAuxConstraint` / `HardWallConstraint`: single fused kernel (+ optional inline q).
# Excluded from physical `Ekin`, physical thermostat DOFs, and COM momentum removal.

struct AuxDOFDeviceSlot{T<:AbstractFloat,C<:SC.AbstractAuxConstraint,V<:CuVector{T},B<:CuVector{Float64}}
    spec::SC.AuxiliaryDOFSpec{T,C,V}
    s_save::V
    vs_save::V
    sum_buf::B
    inv_wsum::Float64
end

struct AuxiliaryDOFFeature{S<:Tuple} <: EngineFeature
    slots::S
    any_charge_coupled::Bool
    has_mc::Bool
    n_atoms::Int
end

has_aux_dof(::AuxiliaryDOFFeature) = true
has_pre_mesh_hook(f::AuxiliaryDOFFeature) = f.any_charge_coupled

function sorted_real(f::AuxiliaryDOFFeature)
    out = Any[]
    for sl in f.slots
        sp = sl.spec
        if length(sp.s) == f.n_atoms
            push!(out, sp.s, sp.vs, sp.fs, sp.inv_mass)
        end
    end
    return Tuple(out)
end

function _make_aux_slot(sp::SC.AuxiliaryDOFSpec)
    dev_sp = SC.to_device(sp)
    T = eltype(dev_sp.s)
    n = length(dev_sp)
    wsum = dev_sp.constraint isa SC.SumConstraint ?
        Float64(CUDA.mapreduce(Float64, +, dev_sp.inv_mass; init=0.0)) : 0.0
    inv_wsum = wsum > 0.0 ? inv(wsum) : 0.0
    s_save = similar(dev_sp.s, max(n, 1)); fill!(s_save, zero(T))
    vs_save = similar(dev_sp.s, max(n, 1)); fill!(vs_save, zero(T))
    # 20 Float64 slots: [1..5] even drift bank, [6..10] odd drift bank, [11..15] kick bank, [16..20] spare
    sum_buf = CUDA.zeros(Float64, 20)
    return AuxDOFDeviceSlot{T,typeof(dev_sp.constraint),typeof(dev_sp.s),typeof(sum_buf)}(
        dev_sp, s_save, vs_save, sum_buf, inv_wsum)
end

function make_feature(::Type{AuxiliaryDOFFeature}, st, spec)
    lst = SC.auxiliary_dofs(st)
    isempty(lst) && return nothing
    slots = Tuple(_make_aux_slot(sp) for sp in lst)
    any_q = any(sl -> sl.spec.couple_to_charge, slots)
    has_mc = st.pressure_control !== nothing && st.pressure_control.control isa SC.MonteCarloBarostatSpec
    return AuxiliaryDOFFeature(slots, any_q, has_mc, length(st.rx))
end

function feature_signature(::Type{AuxiliaryDOFFeature}, st, spec)
    lst = SC.auxiliary_dofs(st)
    isempty(lst) && return nothing
    return Tuple(SC.aux_fingerprint(sp) for sp in lst)
end

function _dispose_feature!(f::AuxiliaryDOFFeature)
    for sl in f.slots; _safe_free!(sl.s_save); _safe_free!(sl.vs_save); _safe_free!(sl.sum_buf); end
    return nothing
end

aux_reset_bufs!(f::AuxiliaryDOFFeature) = (for sl in f.slots; fill!(sl.sum_buf, 0.0); end; nothing)

# ------------------------------------------------------------------
# Device math helpers (exact parity with `SimulationCore.aux_step_host!`)
# ------------------------------------------------------------------

@inline function _aux_philox_words(seed::UInt64, step::UInt64, idx::UInt32)
    c0 = idx; c1 = UInt32(0x4155_5830)
    c2 = step % UInt32; c3 = (step >> 32) % UInt32
    k0 = seed % UInt32; k1 = (seed >> 32) % UInt32
    @inbounds for r in 1:10
        r > 1 && (k0 += 0x9E3779B9; k1 += 0xBB67AE85)
        p0 = UInt64(0xD2511F53) * UInt64(c0)
        p1 = UInt64(0xCD9E8D57) * UInt64(c2)
        c0, c1, c2, c3 = ((p1 >> 32) % UInt32) ⊻ c1 ⊻ k0, p1 % UInt32,
                         ((p0 >> 32) % UInt32) ⊻ c3 ⊻ k1, p0 % UInt32
    end
    return c0, c1, c2, c3
end

@inline function _aux_gpu_philox_normal(seed::UInt64, step::UInt64, idx::UInt32)
    c0, c1, c2, c3 = _aux_philox_words(seed, step, idx)
    u1 = (Float64((UInt64(c0) << 20) | (UInt64(c1) >> 12)) + 0.5) * 2.0^-52
    u2 = (Float64((UInt64(c2) << 20) | (UInt64(c3) >> 12)) + 0.5) * 2.0^-52
    return sqrt(-2.0 * log(u1)) * cospi(2.0 * u2)
end

@inline function _aux_gpu_philox_normal_f32(seed::UInt64, step::UInt64, idx::UInt32)
    c0, _, c2, _ = _aux_philox_words(seed, step, idx)
    return _box_muller1(_open01(Float32, c0), _open01(Float32, c2))
end

@inline function _aux_eta_term(c2::Float64, kT::Float64, w::Float64,
                               seed::UInt64, step::UInt64, idx::UInt32, ::Val{FAST}) where {FAST}
    if FAST
        xi = _aux_gpu_philox_normal_f32(seed, step, idx)
        amp = RWC.FloatFloat(c2) * RWC.ff_sqrt(RWC.FloatFloat(kT) * RWC.FloatFloat(w))
        return amp * xi
    end
    return c2 * sqrt(kT * w) * _aux_gpu_philox_normal(seed, step, idx)
end

@inline function _aux_fold_hardwall(x::Float64, v::Float64, lo::Float64, hi::Float64)
    (x >= lo && x <= hi) && return x, v
    span = hi - lo
    two_span = 2.0 * span
    u = x - lo
    u -= two_span * floor(u / two_span)
    if u <= span
        return lo + u, v
    else
        return lo + (two_span - u), -v
    end
end

@inline function _aux_warp_sum_f64(x::Float64)
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(16))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(8))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(4))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(2))
    x += CUDA.shfl_down_sync(0xffffffff, x, UInt32(1))
    return x
end

const _AUX_CP_HAS_F32_ERR = isdefined(ClusterPairs, :_fixed32_stage1_error)

@inline function _aux_fc_abort!(state, fc)
    if fc !== nothing && _AUX_CP_HAS_F32_ERR && ClusterPairs._fixed32_stage1_error(fc)
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds begin
                state[NL.DN_VALID] = Int64(0)
                state[NL.DN_ERROR] = NL.DN_CAPACITY_ERROR
                state[NL.DN_SECTION] = Int64(1)
            end
        end
        return true
    end
    return false
end

@inline function _aux_write_inline_q!(q_pack, i::Int32, s_new::Float64,
                                      ::Val{HAS_POSQ}, ::Val{DO_QBG}) where {HAS_POSQ,DO_QBG}
    q_tgt, posq, qs, slot_of, _ = q_pack
    @inbounds begin
        q_tgt[i] = eltype(q_tgt)(s_new)
        if slot_of !== nothing
            s0 = CUDA.Const(slot_of)[i]
            slot = s0 + Int32(1)
            qi = eltype(qs)(s_new)
            qs[slot] = qi
            if HAS_POSQ
                unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, pointer(posq)),
                              Float32(qi), s0 * Int32(4) + Int32(4))
            end
            if DO_QBG
                qd = Float64(qi)
                return qd, qd * qd
            end
        end
    end
    return 0.0, 0.0
end

# ------------------------------------------------------------------
# GPU kernels (2-kernel SumConstraint fusion + inline charge packing)
# ------------------------------------------------------------------

# SumConstraint Kernel 1: fused 5-sum reduction (Σ w f, Σ η, Σ s, Σ v, Σ_{w=0} v) + optional qbg zero.
function _aux_sum_reduce_kernel!(sum_buf, s, vs, fs, inv_mass, state, fc, qbg,
                                 c2::Float64, kT::Float64, seed::UInt64,
                                 ::Val{LANGEVIN}, ::Val{FAST}, ::Val{ZERO_QBG}) where {LANGEVIN,FAST,ZERO_QBG}
    _aux_fc_abort!(state, fc) && return nothing
    tid0 = threadIdx().x - Int32(1)
    lane = tid0 & Int32(31)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    step_u = @inbounds UInt64(state[NL.DN_STEP])
    base = Int(step_u & UInt64(1)) * 5
    if ZERO_QBG && blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        Tq = eltype(qbg)
        @inbounds (qbg[1] = zero(Tq); qbg[2] = zero(Tq))
    end
    wf = 0.0; eta = 0.0; si = 0.0; vi = 0.0; vfroz = 0.0
    if i <= length(s)
        @inbounds begin
            w = Float64(inv_mass[i])
            si = Float64(s[i]); vi = Float64(vs[i])
            if w > 0.0
                wf = w * Float64(fs[i])
                if LANGEVIN
                    eta = Float64(_aux_eta_term(c2, kT, w, seed, step_u, UInt32(i), Val(FAST)))
                end
            else
                vfroz = vi
            end
        end
    end
    swf = _aux_warp_sum_f64(wf)
    seta = LANGEVIN ? _aux_warp_sum_f64(eta) : 0.0
    ss = _aux_warp_sum_f64(si)
    sv = _aux_warp_sum_f64(vi)
    svf = _aux_warp_sum_f64(vfroz)
    if lane == Int32(0)
        @inbounds begin
            swf != 0.0 && (Definitions.@red sum_buf[base + 1] += swf)
            LANGEVIN && seta != 0.0 && (Definitions.@red sum_buf[base + 2] += seta)
            ss != 0.0 && (Definitions.@red sum_buf[base + 3] += ss)
            sv != 0.0 && (Definitions.@red sum_buf[base + 4] += sv)
            svf != 0.0 && (Definitions.@red sum_buf[base + 5] += svf)
        end
    end
    return nothing
end

# SumConstraint Kernel 2: fused B+proj+A1+O+proj+A2 + ping-pong bank cleanup + optional inline q_tgt/qs/posq/qbg.
function _aux_sum_apply_kernel!(s, vs, fs, inv_mass, sum_buf, state, fc, q_pack,
                                dt::Float64, c1::Float64, c2::Float64, kT::Float64,
                                target::Float64, inv_wsum::Float64, seed::UInt64,
                                ::Val{LANGEVIN}, ::Val{PRE_B2}, ::Val{FAST},
                                ::Val{INLINE_Q}, ::Val{HAS_POSQ}, ::Val{DO_QBG}) where {LANGEVIN,PRE_B2,FAST,INLINE_Q,HAS_POSQ,DO_QBG}
    _aux_fc_abort!(state, fc) && return nothing
    tid0 = threadIdx().x - Int32(1)
    lane = tid0 & Int32(31)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    step_u = @inbounds UInt64(state[NL.DN_STEP])
    bank = Int(step_u & UInt64(1))
    base = bank * 5
    other = (1 - bank) * 5
    if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        @inbounds begin
            sum_buf[other + 1] = 0.0; sum_buf[other + 2] = 0.0
            sum_buf[other + 3] = 0.0; sum_buf[other + 4] = 0.0; sum_buf[other + 5] = 0.0
            sum_buf[11] = 0.0; sum_buf[12] = 0.0
        end
    end
    @inbounds begin
        s_wf = sum_buf[base + 1]
        s_eta = LANGEVIN ? sum_buf[base + 2] : 0.0
        s_s = sum_buf[base + 3]
        s_v = sum_buf[base + 4]
        s_vfroz = sum_buf[base + 5]
    end
    lam_f  = s_wf * inv_wsum
    lam_v1 = s_v * inv_wsum
    lam_v2 = LANGEVIN ? (s_eta + (1.0 - c1) * s_vfroz) * inv_wsum : 0.0
    lam_s  = (s_s - dt * s_vfroz - target) * inv_wsum
    T = eltype(s)
    sq = 0.0; sq2 = 0.0
    if i <= length(s)
        @inbounds begin
            w = Float64(inv_mass[i])
            si = Float64(s[i])
            if w > 0.0
                vi = Float64(vs[i])
                fi = Float64(fs[i]) - lam_f
                h_k = PRE_B2 ? dt : 0.5 * dt
                if FAST
                    w_ff = RWC.FloatFloat(w)
                    v1_ff = RWC.FloatFloat(vi) + w_ff * (RWC.FloatFloat(h_k) * RWC.FloatFloat(fi) - RWC.FloatFloat(lam_v1))
                    if LANGEVIN
                        eta_ff = _aux_eta_term(c2, kT, w, seed, step_u, UInt32(i), Val(true))
                        v2_ff = RWC.FloatFloat(c1) * v1_ff + eta_ff - RWC.FloatFloat(lam_v2) * w_ff
                        ds_ff = RWC.FloatFloat(0.5 * dt) * (v1_ff + v2_ff) - RWC.FloatFloat(lam_s) * w_ff
                    else
                        v2_ff = v1_ff
                        ds_ff = RWC.FloatFloat(dt) * v1_ff - RWC.FloatFloat(lam_s) * w_ff
                    end
                    s_new = RWC.ff_add_f64(si, ds_ff)
                    v_new = Float64(v2_ff)
                else
                    v1 = vi + w * (h_k * fi - lam_v1)
                    if LANGEVIN
                        eta = _aux_eta_term(c2, kT, w, seed, step_u, UInt32(i), Val(false))
                        v2 = c1 * v1 + eta - lam_v2 * w
                        s_new = si + 0.5 * dt * (v1 + v2) - lam_s * w
                    else
                        v2 = v1
                        s_new = si + dt * v1 - lam_s * w
                    end
                    v_new = v2
                end
                s[i] = T(s_new); vs[i] = T(v_new)
            else
                s_new = si
            end
            if INLINE_Q
                sq, sq2 = _aux_write_inline_q!(q_pack, i, s_new, Val(HAS_POSQ), Val(DO_QBG))
            end
        end
    end
    if INLINE_Q && DO_QBG
        s1 = _aux_warp_sum_f64(sq); s2 = _aux_warp_sum_f64(sq2)
        if lane == Int32(0)
            qbg = q_pack[5]; Tq = eltype(qbg)
            @inbounds begin
                s1 != 0.0 && (Definitions.@red qbg[1] += Tq(s1))
                s2 != 0.0 && (Definitions.@red qbg[2] += Tq(s2))
            end
        end
    end
    return nothing
end

# SumConstraint Kick Kernel 1: fused (Σ w f, Σ v) into sum_buf[11..12].
function _aux_kick_reduce_kernel!(sum_buf, vs, fs, inv_mass)
    tid0 = threadIdx().x - Int32(1)
    lane = tid0 & Int32(31)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    wf = 0.0; vi = 0.0
    if i <= length(vs)
        @inbounds begin
            w = Float64(inv_mass[i])
            vi = Float64(vs[i])
            w > 0.0 && (wf = w * Float64(fs[i]))
        end
    end
    swf = _aux_warp_sum_f64(wf); sv = _aux_warp_sum_f64(vi)
    if lane == Int32(0)
        @inbounds begin
            swf != 0.0 && (Definitions.@red sum_buf[11] += swf)
            sv != 0.0 && (Definitions.@red sum_buf[12] += sv)
        end
    end
    return nothing
end

# SumConstraint Kick Kernel 2: fused B2 + velocity projection (reads sum_buf[11..12]).
function _aux_kick_apply_kernel!(vs, fs, inv_mass, sum_buf, h2::Float64, inv_wsum::Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(vs) && return nothing
    T = eltype(vs)
    @inbounds begin
        w = Float64(inv_mass[i])
        if w > 0.0
            lam_f = sum_buf[11] * inv_wsum
            lam_v = sum_buf[12] * inv_wsum
            v_new = Float64(vs[i]) + w * (h2 * (Float64(fs[i]) - lam_f) - lam_v)
            vs[i] = T(v_new)
        end
    end
    return nothing
end

# Fused single-launch drift (`B1(h/2) -> A1(h/2) -> [O(h)] -> A2(h/2)`) for NoAuxConstraint / HardWallConstraint.
function _aux_drift_fused_kernel!(s, vs, fs, inv_mass, state, fc, q_pack,
                                  h::Float64, c1::Float64, c2::Float64,
                                  kT::Float64, seed::UInt64, lo::Float64, hi::Float64,
                                  ::Val{LANGEVIN}, ::Val{HARDWALL}, ::Val{PRE_B2}, ::Val{FAST},
                                  ::Val{INLINE_Q}, ::Val{HAS_POSQ}, ::Val{DO_QBG}) where {LANGEVIN,HARDWALL,PRE_B2,FAST,INLINE_Q,HAS_POSQ,DO_QBG}
    _aux_fc_abort!(state, fc) && return nothing
    tid0 = threadIdx().x - Int32(1)
    lane = tid0 & Int32(31)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    T = eltype(s)
    h2 = 0.5 * h
    sq = 0.0; sq2 = 0.0
    if i <= length(s)
        @inbounds begin
            w = Float64(inv_mass[i])
            xi = Float64(s[i])
            if w > 0.0
                vi = Float64(vs[i])
                fi = Float64(fs[i])
                vi += (PRE_B2 ? h : h2) * w * fi
                if LANGEVIN
                    xi += h2 * vi
                    HARDWALL && ((xi, vi) = _aux_fold_hardwall(xi, vi, lo, hi))
                    step_u = UInt64(state[NL.DN_STEP])
                    eta = Float64(_aux_eta_term(c2, kT, w, seed, step_u, UInt32(i), Val(FAST)))
                    vi = c1 * vi + eta
                    xi += h2 * vi
                    HARDWALL && ((xi, vi) = _aux_fold_hardwall(xi, vi, lo, hi))
                else
                    xi += h * vi
                    HARDWALL && ((xi, vi) = _aux_fold_hardwall(xi, vi, lo, hi))
                end
                s[i] = T(xi); vs[i] = T(vi)
            end
            if INLINE_Q
                sq, sq2 = _aux_write_inline_q!(q_pack, i, xi, Val(HAS_POSQ), Val(DO_QBG))
            end
        end
    end
    if INLINE_Q && DO_QBG
        s1 = _aux_warp_sum_f64(sq); s2 = _aux_warp_sum_f64(sq2)
        if lane == Int32(0)
            qbg = q_pack[5]; Tq = eltype(qbg)
            @inbounds begin
                s1 != 0.0 && (Definitions.@red qbg[1] += Tq(s1))
                s2 != 0.0 && (Definitions.@red qbg[2] += Tq(s2))
            end
        end
    end
    return nothing
end

function _aux_b_sub_kernel!(vs, fs, inv_mass, h_kick::Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(vs) && return nothing
    T = eltype(vs)
    @inbounds begin
        w = Float64(inv_mass[i])
        w > 0.0 && (vs[i] = T(Float64(vs[i]) + h_kick * w * Float64(fs[i])))
    end
    return nothing
end

function _aux_zero_qbg_kernel!(qbg)
    Tq = eltype(qbg)
    @inbounds (qbg[1] = zero(Tq); qbg[2] = zero(Tq))
    return nothing
end

function _aux_copy_cast_kernel!(dst, src)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(src) && (@inbounds dst[i] = eltype(dst)(src[i]))
    return nothing
end

function _aux_scale_scalar_kernel!(s, inv_mass, sc::Float64)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(s) && (@inbounds inv_mass[i] > zero(eltype(inv_mass)) && (s[i] = eltype(s)(Float64(s[i]) * sc)))
    return nothing
end

function _aux_scale_buf_kernel!(s, inv_mass, buf, idx::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(s) && (@inbounds inv_mass[i] > zero(eltype(inv_mass)) && (s[i] = eltype(s)(Float64(s[i]) * Float64(buf[idx]))))
    return nothing
end

function _aux_scale_iso_buf_kernel!(s, inv_mass, buf, ix::Int32, iy::Int32, iz::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= length(s)
        @inbounds if inv_mass[i] > zero(eltype(inv_mass))
            sc = cbrt(Float64(buf[ix]) * Float64(buf[iy]) * Float64(buf[iz]))
            s[i] = eltype(s)(Float64(s[i]) * sc)
        end
    end
    return nothing
end

# ------------------------------------------------------------------
# Launch helpers
# ------------------------------------------------------------------

@inline function _aux_launch_guarded!(ws, kernel, args, n::Int; launch::Bool, threads::Int=256)
    n <= 0 && return nothing
    st = ws.state
    k = @cuda launch=false NL._device_if_valid!(st, kernel, args...)
    if launch
        bl = cld(n, threads)
        k(st, kernel, args...; threads=threads, blocks=bl)
    end
    return nothing
end

@inline function _aux_fc_arg(run)
    run.cluster === nothing && return nothing
    return ClusterPairs._slot_forces(run.cluster.eng)
end

@inline function _aux_q_pack(run, sl::AuxDOFDeviceSlot, inline_q::Bool)
    if !(inline_q && sl.spec.couple_to_charge && run.cluster !== nothing && run.cluster.q !== nothing)
        return nothing, false, false, false
    end
    b = run.cluster; L = b.eng.list
    qbg = (b.solver !== nothing && b.solver.dynamic_weights) ? b.solver.bg_buf : nothing
    has_posq = (eltype(L.qs) === Float32) && (length(L.posq) == L.nslot) && (L.nslot > 0)
    do_qbg = qbg !== nothing
    return (b.q, L.posq, L.qs, L.slot_of, qbg), true, has_posq, do_qbg
end

@inline function _aux_can_inline_q(run)
    (run.cluster === nothing || run.cluster.q === nothing) && return false
    n_coupled = 0; N = length(run.r[1])
    for f in run.features
        f isa AuxiliaryDOFFeature || continue
        for sl in f.slots
            if sl.spec.couple_to_charge
                length(sl.spec.s) == N || return false
                n_coupled += 1
            end
        end
    end
    return n_coupled == 1
end

function _aux_enqueue_slot_reduce!(run, sl::AuxDOFDeviceSlot{T,C}, dt::Float64,
                                   pre_b2::Val{PRE_B2}; launch::Bool, inline_q::Bool=false) where {T,C,PRE_B2}
    sp = sl.spec; n = length(sp.s)
    n == 0 && return nothing
    ws = run.neighbors
    fast_noise = force_eltype(run) === Float32
    fc = PRE_B2 ? _aux_fc_arg(run) : nothing
    is_lan = sp.thermostat === :langevin_baoab && Float64(sp.gamma) > 0.0
    c1 = is_lan ? exp(-Float64(sp.gamma) * dt) : 1.0
    c2 = is_lan ? sqrt(max(0.0, 1.0 - c1 * c1)) : 0.0
    kT = Float64(sp.kT)
    q_pack, do_iq, _, do_qbg = _aux_q_pack(run, sl, inline_q)
    if C <: SC.SumConstraint && sl.inv_wsum > 0.0
        qbg = (do_iq && do_qbg) ? q_pack[5] : nothing
        args = (sl.sum_buf, sp.s, sp.vs, sp.fs, sp.inv_mass, ws.state, fc, qbg,
                c2, kT, sp.seed, Val(is_lan), Val(fast_noise), Val(do_iq && do_qbg))
        _aux_launch_guarded!(ws, _aux_sum_reduce_kernel!, args, n; launch)
    elseif do_iq
        # Charge-coupled NoAux/HardWall defers its write until apply phase (after join(nw, ns)) to avoid posq race;
        # zero qbg here on the concurrent branch if dynamic_weights is active.
        do_qbg && _aux_launch_guarded!(ws, _aux_zero_qbg_kernel!, (q_pack[5],), 1; launch, threads=1)
    else
        is_hw = C <: SC.HardWallConstraint
        lo = is_hw ? Float64(sp.constraint.lo) : 0.0
        hi = is_hw ? Float64(sp.constraint.hi) : 0.0
        args = (sp.s, sp.vs, sp.fs, sp.inv_mass, ws.state, fc, nothing, dt, c1, c2, kT, sp.seed, lo, hi,
                Val(is_lan), Val(is_hw), pre_b2, Val(fast_noise), Val(false), Val(false), Val(false))
        _aux_launch_guarded!(ws, _aux_drift_fused_kernel!, args, n; launch)
    end
    return nothing
end

function _aux_enqueue_slot_apply!(run, sl::AuxDOFDeviceSlot{T,C}, dt::Float64,
                                  pre_b2::Val{PRE_B2}; launch::Bool, inline_q::Bool=false) where {T,C,PRE_B2}
    sp = sl.spec; n = length(sp.s)
    n == 0 && return nothing
    ws = run.neighbors
    fast_noise = force_eltype(run) === Float32
    fc = PRE_B2 ? _aux_fc_arg(run) : nothing
    is_lan = sp.thermostat === :langevin_baoab && Float64(sp.gamma) > 0.0
    c1 = is_lan ? exp(-Float64(sp.gamma) * dt) : 1.0
    c2 = is_lan ? sqrt(max(0.0, 1.0 - c1 * c1)) : 0.0
    kT = Float64(sp.kT)
    q_pack, do_iq, has_posq, do_qbg = _aux_q_pack(run, sl, inline_q)
    if C <: SC.SumConstraint && sl.inv_wsum > 0.0
        args = (sp.s, sp.vs, sp.fs, sp.inv_mass, sl.sum_buf, ws.state, fc, q_pack,
                dt, c1, c2, kT, Float64(sp.constraint.target), sl.inv_wsum, sp.seed,
                Val(is_lan), pre_b2, Val(fast_noise), Val(do_iq), Val(has_posq), Val(do_qbg))
        _aux_launch_guarded!(ws, _aux_sum_apply_kernel!, args, n; launch)
    elseif do_iq
        is_hw = C <: SC.HardWallConstraint
        lo = is_hw ? Float64(sp.constraint.lo) : 0.0
        hi = is_hw ? Float64(sp.constraint.hi) : 0.0
        args = (sp.s, sp.vs, sp.fs, sp.inv_mass, ws.state, fc, q_pack, dt, c1, c2, kT, sp.seed, lo, hi,
                Val(is_lan), Val(is_hw), pre_b2, Val(fast_noise), Val(true), Val(has_posq), Val(do_qbg))
        _aux_launch_guarded!(ws, _aux_drift_fused_kernel!, args, n; launch)
    end
    return nothing
end

function _aux_enqueue_kick_slot!(ws, sl::AuxDOFDeviceSlot{T,C}, dt::Float64; launch::Bool) where {T,C}
    sp = sl.spec; n = length(sp.s)
    n == 0 && return nothing
    h2 = 0.5 * dt
    if C <: SC.SumConstraint && sl.inv_wsum > 0.0
        _aux_launch_guarded!(ws, _aux_kick_reduce_kernel!, (sl.sum_buf, sp.vs, sp.fs, sp.inv_mass), n; launch)
        _aux_launch_guarded!(ws, _aux_kick_apply_kernel!, (sp.vs, sp.fs, sp.inv_mass, sl.sum_buf, h2, sl.inv_wsum), n; launch)
    else
        _aux_launch_guarded!(ws, _aux_b_sub_kernel!, (sp.vs, sp.fs, sp.inv_mass, h2), n; launch)
    end
    return nothing
end

# ------------------------------------------------------------------
# EngineFeature hook implementations
# ------------------------------------------------------------------

function aux_drift_reduce!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false)
    h = Float64(dt); for sl in f.slots; _aux_enqueue_slot_reduce!(run, sl, h, Val(false); launch, inline_q); end; nothing
end
function aux_drift_apply!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false)
    h = Float64(dt); for sl in f.slots; _aux_enqueue_slot_apply!(run, sl, h, Val(false); launch, inline_q); end; nothing
end
function aux_fused_step_reduce!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false)
    h = Float64(dt); for sl in f.slots; _aux_enqueue_slot_reduce!(run, sl, h, Val(true); launch, inline_q); end; nothing
end
function aux_fused_step_apply!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false)
    h = Float64(dt); for sl in f.slots; _aux_enqueue_slot_apply!(run, sl, h, Val(true); launch, inline_q); end; nothing
end
aux_drift!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false) =
    (aux_drift_reduce!(run, f, dt; launch, inline_q); aux_drift_apply!(run, f, dt; launch, inline_q); nothing)
aux_fused_step!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true, inline_q::Bool=false) =
    (aux_fused_step_reduce!(run, f, dt; launch, inline_q); aux_fused_step_apply!(run, f, dt; launch, inline_q); nothing)
aux_kick!(run, f::AuxiliaryDOFFeature, dt; launch::Bool=true) =
    (ws = run.neighbors; h = Float64(dt); for sl in f.slots; _aux_enqueue_kick_slot!(ws, sl, h; launch); end; nothing)

function pre_mesh!(run, f::AuxiliaryDOFFeature; launch::Bool=true)
    f.any_charge_coupled || return nothing
    ws = run.neighbors
    q_tgt = if run.cluster !== nothing
        run.cluster.q
    elseif run.mesh !== nothing
        run.mesh.q
    else
        nothing
    end
    q_tgt === nothing && return nothing
    for sl in f.slots
        sl.spec.couple_to_charge || continue
        n = length(sl.spec.s)
        _aux_launch_guarded!(ws, _aux_copy_cast_kernel!, (q_tgt, sl.spec.s), n; launch)
    end
    if run.cluster !== nothing
        b = run.cluster
        qbg = (b.solver !== nothing && b.solver.dynamic_weights) ? b.solver.bg_buf : nothing
        if launch
            ClusterPairs.repack_weights!(b.eng, q_tgt, nothing; update_q=true, update_s6=false, q_bg_buf=qbg)
        else
            L = b.eng.list
            if L.nslot > 0
                do_qbg = qbg !== nothing
                do_qbg && (@cuda launch=false ClusterPairs._zero_bg2_kernel!(qbg))
                has_posq = (eltype(L.qs) === Float32) && (length(L.posq) == L.nslot)
                qbg_arg = do_qbg ? qbg : L.dummy
                @cuda launch=false ClusterPairs._repack_weights_kernel!(
                    L.posq, L.qs, L.s6, L.perm, q_tgt, L.s6, qbg_arg, L.dummy, L.counts,
                    Val(true), Val(false), Val(has_posq), Val(do_qbg), Val(false))
            end
        end
    end
    return nothing
end

function mc_save!(run, f::AuxiliaryDOFFeature; launch::Bool=true)
    ws = run.neighbors
    for sl in f.slots
        n = length(sl.spec.s)
        _aux_launch_guarded!(ws, _aux_copy_cast_kernel!, (sl.s_save, sl.spec.s), n; launch)
        _aux_launch_guarded!(ws, _aux_copy_cast_kernel!, (sl.vs_save, sl.spec.vs), n; launch)
    end
    return nothing
end

function mc_restore!(run, f::AuxiliaryDOFFeature; launch::Bool=true)
    ws = run.neighbors
    for sl in f.slots
        n = length(sl.spec.s)
        _aux_launch_guarded!(ws, _aux_copy_cast_kernel!, (sl.spec.s, sl.s_save), n; launch)
        _aux_launch_guarded!(ws, _aux_copy_cast_kernel!, (sl.spec.vs, sl.vs_save), n; launch)
    end
    return nothing
end

function mc_scale!(run, f::AuxiliaryDOFFeature, scale; launch::Bool=true)
    ws = run.neighbors
    for sl in f.slots
        sl.spec.mc_mode === :scale_linear || continue
        n = length(sl.spec.s)
        if scale isa Real
            _aux_launch_guarded!(ws, _aux_scale_scalar_kernel!, (sl.spec.s, sl.spec.inv_mass, Float64(scale)), n; launch)
        elseif scale isa AbstractVector
            _aux_launch_guarded!(ws, _aux_scale_buf_kernel!, (sl.spec.s, sl.spec.inv_mass, scale, Int32(1)), n; launch)
        elseif scale isa Tuple && length(scale) == 2
            _aux_launch_guarded!(ws, _aux_scale_buf_kernel!, (sl.spec.s, sl.spec.inv_mass, scale[1], Int32(scale[2])), n; launch)
        elseif scale isa Tuple && length(scale) == 4
            _aux_launch_guarded!(ws, _aux_scale_iso_buf_kernel!, (sl.spec.s, sl.spec.inv_mass, scale[1], Int32(scale[2]), Int32(scale[3]), Int32(scale[4])), n; launch)
        end
    end
    return nothing
end
