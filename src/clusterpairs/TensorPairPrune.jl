# =========================
#   Tensor-Core FP16 `mma.sync.aligned.m16n8k8` Pair-List Screening (`sm >= 80` + Exact Fallback)
# =========================
# Exact conservative `hi + lo` binary16 norm splitting + warp-level `mma.sync.aligned.m16n8k8`
# (`@llvm.nvvm.mma.m16n8k8.row.col.f32.f32`) for `ClusterPairList` pruning (`m8o`, `cntc`):
# - Processes 2 `cjf` entries (4 `J_4` half-clusters = 16 `j`-atoms) × 8 `C_8` `i`-clusters
#   per warp step: 32-lane parallel AABB pre-filter + 1 `mma.m16n8k8` per active `C_8` cluster
#   (128 atom-pairs per instruction, 2 `vote_ballot_sync`, zero shuffles).
# - Encodes uniform, 2-role (`E, M, L`), and 3-role (`E, M1, M2, L11, L12, L22`) dual-cutoff
#   travel budgets directly into the split norm offsets + 8th FP16 feature lane.
# - Guarded on `sm >= 80` + host-verified inequalities + per-atom local coordinate domain check
#   `|local_coord| <= domain_lim` with exact FP32 scalar fallback (ZERO missed pairs ever).

const _TENSOR_MMA_CAP_CACHE = Dict{Int,Bool}()

function _tensor_mma_supported()
    CUDA.functional() || return false
    dev = CUDA.device()
    id = Int(CUDA.deviceid(dev))
    return get!(_TENSOR_MMA_CAP_CACHE, id) do
        CUDA.capability(dev) >= v"8.0"
    end
end

"""
    TensorPruneRoleParams

Immutable device parameter pack for conservative FP16 Tensor-Core (`m16n8k8`) pair screening
with uniform, 2-role, or 3-role dual-cutoff radii and exact FP32 fallback radii.
"""
struct TensorPruneRoleParams
    mode::Int32                  # 0 = uniform, 1 = 2-role, 2 = 3-role
    domain_lim::Float32          # coordinate domain bound D (4.0 for nm MD, 16.0 general)
    rp_max::Float32              # max unpadded prune radius (for per-block Lmax shift padding)
    base_i::NTuple{3,Float32}    # per-role norm base subtracted from |Q(p_i)|^2
    base_j::NTuple{3,Float32}    # per-role norm base subtracted from |Q(p_j)|^2
    last_i::NTuple{3,UInt16}     # 8th FP16 feature bits for i-atoms
    last_j::NTuple{3,UInt16}     # 8th FP16 feature bits for j-atoms
    rp2_exact::NTuple{6,Float32} # exact unpadded (r00^2, r01^2, r02^2, r11^2, r12^2, r22^2)
    tensor_ok::Bool              # true iff all 9 inequalities & range bounds host-verified
end

@inline _f16_round_down_u16(x::Float64) = (h = Float16(x); !isfinite(h) ? UInt16(0x7c00) : reinterpret(UInt16, Float64(h) > x ? prevfloat(h) : h))
@inline _f16_round_up_u16(x::Float64)   = (h = Float16(x); !isfinite(h) ? UInt16(0x7c00) : reinterpret(UInt16, Float64(h) < x ? nextfloat(h) : h))
@inline _u16_to_f64(u::UInt16) = Float64(reinterpret(Float16, u))

"""
    prepare_tensor_prune_params(rp::Real; dual_roles=nothing, domain_lim::Real=0.0) -> TensorPruneRoleParams

Compute host-verified conservative FP16 Tensor-Core screening parameters for cutoff `rp`
(or multi-role `DualRCRoleConfig`). Guarantees `base_i[ri] + base_j[rj] - last_i[ri]*last_j[rj]
>= padded_r2(ri, rj)` for all 9 role pairs so zero true pairs within cutoff are ever dropped.
"""
function prepare_tensor_prune_params(rp::Real; dual_roles=nothing, domain_lim::Real=0.0)
    has_roles = dual_roles !== nothing && dual_roles.active
    mode = !has_roles ? Int32(0) : (dual_roles.nroles >= Int32(3) ? Int32(2) : Int32(1))
    r_mat = Matrix{Float64}(undef, 3, 3)
    if !has_roles
        fill!(r_mat, Float64(rp))
    else
        for ri in 0:2, rj in 0:2
            r_mat[ri + 1, rj + 1] = Float64(role_pair_prune_r(dual_roles, Int32(ri), Int32(rj)))
        end
    end
    rp_max = maximum(r_mat)
    r2_exact = (Float32(r_mat[1, 1]^2), Float32(r_mat[1, 2]^2), Float32(r_mat[1, 3]^2),
                Float32(r_mat[2, 2]^2), Float32(r_mat[2, 3]^2), Float32(r_mat[3, 3]^2))
    # D=4 for nm MD (0.4% pad), D=16 general (Å)
    D = domain_lim > 0 ? Float64(domain_lim) : (rp_max <= 2.2 ? 4.0 : 16.0)
    delta_q = sqrt(3.0) * D / 2048.0
    pad_const = delta_q * delta_q + 4.0 * max(3.0 * D * D, rp_max * rp_max) / 1048576.0 + 0.001 * (D / 4.0)^2
    pad_lin = 2.02 * delta_q
    target = [r_mat[a, b]^2 + pad_lin * r_mat[a, b] + pad_const for a in 1:3, b in 1:3]
    max_t = maximum(target)

    bi = zeros(Float64, 3); bj = zeros(Float64, 3)
    li = fill(UInt16(0), 3); lj = fill(UInt16(0), 3)
    ok = isfinite(max_t) && max_t > 0.0 && max_t < 4000.0 && D <= 16.0
    if ok
        if mode == Int32(0)
            bi .= 0.5 * target[1, 1]; bj .= 0.5 * target[1, 1]
        elseif mode == Int32(1)
            E = target[1, 1]; M = max(E, target[1, 2], target[1, 3]); L = max(M, target[2, 2], target[2, 3], target[3, 3])
            bi[1] = bj[1] = 0.5 * E; bi[2] = bi[3] = bj[2] = bj[3] = M - 0.5 * E
            delta_u16 = _f16_round_down_u16(2.0 * M - L - E)
            li[2] = li[3] = UInt16(0x3c00); lj[2] = lj[3] = delta_u16
        else
            E = target[1, 1]; M1 = target[1, 2]; M2 = target[1, 3]
            L11 = target[2, 2]; L12 = target[2, 3]; L22 = target[3, 3]
            bi[1] = bj[1] = 0.5 * E; bi[2] = bj[2] = M1 - 0.5 * E; bi[3] = bj[3] = M2 - 0.5 * E
            G11 = L11 - 2.0 * bi[2]; G12 = L12 - bi[2] - bi[3]; G22 = L22 - 2.0 * bi[3]
            if max(G11, G12, G22) > 0.0
                u1 = sqrt(max(0.0, G11)); u2 = sqrt(max(0.0, G22))
                if G12 > 0.0
                    if u1 == 0.0 && u2 == 0.0
                        u1 = u2 = sqrt(G12)
                    elseif u1 == 0.0
                        u1 = G12 / u2
                    elseif u2 == 0.0
                        u2 = G12 / u1
                    elseif u1 * u2 < G12
                        s = sqrt(G12 / (u1 * u2)); u1 *= s; u2 *= s
                    end
                end
                u1_h = _f16_round_up_u16(u1); u2_h = _f16_round_up_u16(u2)
                li[2] = u1_h; li[3] = u2_h
                lj[2] = u1_h == UInt16(0) ? UInt16(0) : (u1_h ⊻ UInt16(0x8000))
                lj[3] = u2_h == UInt16(0) ? UInt16(0) : (u2_h ⊻ UInt16(0x8000))
            end
        end
    end
    bi32 = ntuple(k -> Float32(bi[k]), 3); bj32 = ntuple(k -> Float32(bj[k]), 3)
    li3 = (li[1], li[2], li[3]); lj3 = (lj[1], lj[2], lj[3])
    for k in 1:3
        ok &= isfinite(reinterpret(Float16, li3[k])) & isfinite(reinterpret(Float16, lj3[k])) &
              isfinite(bi32[k]) & isfinite(bj32[k])
    end
    if ok
        bi_v = [bi32[1], bi32[2], bi32[3]]; bj_v = [bj32[1], bj32[2], bj32[3]]
        for a in 1:3, b in 1:3
            eff = Float64(bi_v[a]) + Float64(bj_v[b]) - _u16_to_f64(li3[a]) * _u16_to_f64(lj3[b])
            if eff < target[a, b]
                bump = Float32(nextfloat(Float32(0.5 * (target[a, b] - eff))))
                bi_v[a] = nextfloat(bi_v[a] + bump); bj_v[b] = nextfloat(bj_v[b] + bump)
            end
        end
        bi32 = (bi_v[1], bi_v[2], bi_v[3]); bj32 = (bj_v[1], bj_v[2], bj_v[3])
        for a in 1:3, b in 1:3
            eff = Float64(bi32[a]) + Float64(bj32[b]) - _u16_to_f64(li3[a]) * _u16_to_f64(lj3[b])
            ok &= isfinite(eff) && eff >= target[a, b] && eff < 8000.0
        end
    end
    return TensorPruneRoleParams(mode, Float32(D), Float32(rp_max), bi32, bj32, li3, lj3, r2_exact, ok)
end

# ---------- Pure CPU Bit-Exact Oracle for FP16 `hi+lo` + `m16n8k8` Screening ----------

function _cpu_pack_atom(p::NTuple{3,Float32}, live::Bool, base2::Float32, last_u16::UInt16, is_j::Bool)
    if !live
        return is_j ? (Float16(0), Float16(0), Float16(0), reinterpret(Float16, UInt16(0x7800)),
                       Float16(0), Float16(1), Float16(1), Float16(0)) :
                      (Float16(0), Float16(0), Float16(0), Float16(1),
                       Float16(1), reinterpret(Float16, UInt16(0x7800)), Float16(0), Float16(0))
    end
    xh = Float16(p[1]); yh = Float16(p[2]); zh = Float16(p[3])
    xq = Float32(xh); yq = Float32(yh); zq = Float32(zh)
    n = muladd(xq, xq, muladd(yq, yq, zq * zq)) - base2
    hn = Float16(n); ln = Float16(n - Float32(hn))
    lh = reinterpret(Float16, last_u16)
    return is_j ? (Float16(-2.0f0 * xq), Float16(-2.0f0 * yq), Float16(-2.0f0 * zq), hn, ln, Float16(1), Float16(1), lh) :
                  (xh, yh, zh, Float16(1), Float16(1), hn, ln, lh)
end

"""
    cpu_tensor_pair_screen(pi, i_roles, pj, j_roles, tp; shift_pad=0.0f0) -> (hits4::NTuple{4,Bool}, D::Matrix{Float32})

Bit-exact host oracle reproducing the binary16 `hi+lo` quantization and FP32 accumulation of
`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` for 16 `j`-atoms (4 `J_4` halves) × 8 `i`-atoms.
"""
function cpu_tensor_pair_screen(pi::AbstractVector{NTuple{3,Float32}}, i_roles::AbstractVector{<:Integer},
                                pj::AbstractVector{NTuple{3,Float32}}, j_roles::AbstractVector{<:Integer},
                                tp::TensorPruneRoleParams; shift_pad::Float32=0.0f0)
    length(pi) == 8 && length(pj) == 16 || throw(DimensionMismatch("Expected 8 i-atoms and 16 j-atoms."))
    A = Matrix{Float16}(undef, 16, 8); B = Matrix{Float16}(undef, 8, 8)
    @inbounds for j in 1:16
        r = tp.mode == Int32(0) ? 1 : (clamp(Int(j_roles[j]), 0, 2) + 1)
        row = _cpu_pack_atom(pj[j], !isnan(pj[j][1]), tp.base_j[r] + shift_pad, tp.last_j[r], true)
        for k in 1:8; A[j, k] = row[k]; end
    end
    @inbounds for i in 1:8
        r = tp.mode == Int32(0) ? 1 : (clamp(Int(i_roles[i]), 0, 2) + 1)
        col = _cpu_pack_atom(pi[i], !isnan(pi[i][1]), tp.base_i[r], tp.last_i[r], false)
        for k in 1:8; B[k, i] = col[k]; end
    end
    D = zeros(Float32, 16, 8)
    @inbounds for j in 1:16, i in 1:8
        acc = 0.0f0
        for k in 1:8; acc = muladd(Float32(A[j, k]), Float32(B[k, i]), acc); end
        D[j, i] = acc
    end
    hits = ntuple(4) do h
        hit = false
        @inbounds for j in (4 * (h - 1) + 1):(4 * h), i in 1:8
            (reinterpret(UInt32, D[j, i]) & UInt32(0x80000000)) != UInt32(0) && (hit = true)
        end
        hit
    end
    return hits, D
end

# ---------- Device LLVM / NVVM PTX Intrinsics (`m16n8k8` Tensor Core + Binary16 Pack) ----------

@inline _f32_to_f16_rn_u16(x::Float32) = Base.llvmcall(("""
    define i16 @entry(float %x) #0 { %h = fptrunc float %x to half
        %u = bitcast half %h to i16
        ret i16 %u }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), UInt16, Tuple{Float32}, x)

@inline _f16_u16_to_f32(u::UInt16) = Base.llvmcall(("""
    define float @entry(i16 %u) #0 { %h = bitcast i16 %u to half
        %x = fpext half %h to float
        ret float %x }
    attributes #0 = { alwaysinline nounwind readnone }
    """, "entry"), Float32, Tuple{UInt16}, u)

let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(3) %p", "", "ptr addrspace(3) %p") :
        ("i8 addrspace(3)* %p", "%q = bitcast i8 addrspace(3)* %p to <4 x i32> addrspace(3)*\n        ", "<4 x i32> addrspace(3)* %q")
    ir = """
    define void @entry($sig, i32 %w0, i32 %w1, i32 %w2, i32 %w3) #0 {
        $(cast)%v0 = insertelement <4 x i32> undef, i32 %w0, i32 0
        %v1 = insertelement <4 x i32> %v0, i32 %w1, i32 1
        %v2 = insertelement <4 x i32> %v1, i32 %w2, i32 2
        %v3 = insertelement <4 x i32> %v2, i32 %w3, i32 3
        store <4 x i32> %v3, $ptr, align 16
        ret void }
    attributes #0 = { alwaysinline nounwind }
    """
    @eval @inline function _sts_v4u32!(a, idx::Int32, w0::UInt32, w1::UInt32, w2::UInt32, w3::UInt32)
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt128,3},UInt32,UInt32,UInt32,UInt32}, pointer(a, idx), w0, w1, w2, w3)
        return nothing
    end
end

# Lowers directly in NVPTX to `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`.
@inline _mma_m16n8k8_f32_f16(a0::UInt32, a1::UInt32, b0::UInt32) = Base.llvmcall(("""
    declare { float, float, float, float } @llvm.nvvm.mma.m16n8k8.row.col.f32.f32(<2 x half>, <2 x half>, <2 x half>, float, float, float, float)
    define [4 x float] @entry(i32 %a0, i32 %a1, i32 %b0) #0 {
        %va0 = bitcast i32 %a0 to <2 x half>
        %va1 = bitcast i32 %a1 to <2 x half>
        %vb0 = bitcast i32 %b0 to <2 x half>
        %res = call { float, float, float, float } @llvm.nvvm.mma.m16n8k8.row.col.f32.f32(<2 x half> %va0, <2 x half> %va1, <2 x half> %vb0, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00)
        %d0 = extractvalue { float, float, float, float } %res, 0
        %d1 = extractvalue { float, float, float, float } %res, 1
        %d2 = extractvalue { float, float, float, float } %res, 2
        %d3 = extractvalue { float, float, float, float } %res, 3
        %r0 = insertvalue [4 x float] undef, float %d0, 0
        %r1 = insertvalue [4 x float] %r0, float %d1, 1
        %r2 = insertvalue [4 x float] %r1, float %d2, 2
        %r3 = insertvalue [4 x float] %r2, float %d3, 3
        ret [4 x float] %r3 }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), NTuple{4,Float32}, Tuple{UInt32,UInt32,UInt32}, a0, a1, b0)

@inline _join_u16(lo::UInt16, hi::UInt16) = UInt32(lo) | (UInt32(hi) << Int32(16))
@inline _pick_role3_f32(t::NTuple{3,Float32}, r::Int32) = r == Int32(0) ? t[1] : (r == Int32(1) ? t[2] : t[3])
@inline _pick_role3_u16(t::NTuple{3,UInt16}, r::Int32) = r == Int32(0) ? t[1] : (r == Int32(1) ? t[2] : t[3])

@inline function _pick_pair_rp2_exact(tp::TensorPruneRoleParams, ri::Int32, rj::Int32, ::Val{ROLE}) where {ROLE}
    ROLE || return tp.rp2_exact[1]
    a = min(ri, rj); b = max(ri, rj)
    a == Int32(0) && return b == Int32(0) ? tp.rp2_exact[1] : (b == Int32(1) ? tp.rp2_exact[2] : tp.rp2_exact[3])
    a == Int32(1) && return b == Int32(1) ? tp.rp2_exact[4] : tp.rp2_exact[5]
    return tp.rp2_exact[6]
end

@inline function _pack_tensor_u32x4(px::Float32, py::Float32, pz::Float32, live::Bool,
                                    base2::Float32, last_u16::UInt16, ::Val{IS_J}) where {IS_J}
    one_h = UInt16(0x3c00)
    if !live
        # Padding slot: hi = +32768.0h (0x7800), coords = lo = last = 0 => dot >= +28768 > 0 (0 NaNs, 0 false hits)
        pad_h = UInt16(0x7800)
        return IS_J ? (UInt32(0), _join_u16(UInt16(0), pad_h), _join_u16(UInt16(0), one_h), _join_u16(one_h, UInt16(0))) :
                      (UInt32(0), _join_u16(UInt16(0), one_h), _join_u16(one_h, pad_h), UInt32(0))
    end
    xh = _f32_to_f16_rn_u16(px); yh = _f32_to_f16_rn_u16(py); zh = _f32_to_f16_rn_u16(pz)
    xq = _f16_u16_to_f32(xh); yq = _f16_u16_to_f32(yh); zq = _f16_u16_to_f32(zh)
    n = muladd(xq, xq, muladd(yq, yq, zq * zq)) - base2
    hi = _f32_to_f16_rn_u16(n)
    lo = _f32_to_f16_rn_u16(n - _f16_u16_to_f32(hi))
    if IS_J
        return (_join_u16(_f32_to_f16_rn_u16(-2.0f0 * xq), _f32_to_f16_rn_u16(-2.0f0 * yq)),
                _join_u16(_f32_to_f16_rn_u16(-2.0f0 * zq), hi),
                _join_u16(lo, one_h),
                _join_u16(one_h, last_u16))
    else
        return (_join_u16(xh, yh), _join_u16(zh, one_h), _join_u16(one_h, hi), _join_u16(lo, last_u16))
    end
end

# ---------- 8-Warp Dynamic-Queue Tensor-Core (`m16n8k8`) Prune Kernel ----------

function _prune_tensor_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, scio, sc_len, cjf, m8f, xid, masks, counts,
                                   box, cl_has_lj, sc_has_lj, slot_role, tp::TensorPruneRoleParams,
                                   rp_L::Float32, rp_E::Float32, rp_M::Float32, nsplit_shift::Int32,
                                   ::Val{ZERO_NSLOW}, ::Val{RANGED}, vt::Val{TRI},
                                   vr::Val{ROLE}) where {ZERO_NSLOW,RANGED,TRI,ROLE}
    S = blockIdx().x - Int32(1); part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)

    si_posq = CuStaticSharedArray(UInt128, SUPER); ssh = CuStaticSharedArray(UInt128, 33)
    s_ilo = CuStaticSharedArray(UInt128, 8); s_ihi = CuStaticSharedArray(UInt128, 8)
    s_bmat = CuStaticSharedArray(UInt128, SUPER); s_amat = CuStaticSharedArray(UInt128, 8 * 16)
    slow_e = CuStaticSharedArray(Int32, 256); swcnt = CuStaticSharedArray(Int32, 8)
    smeta = CuStaticSharedArray(Float32, 10); sh_ctl = CuStaticSharedArray(Int32, 6)
    s_irole = CuStaticSharedArray(UInt8, SUPER)

    s_bmat_u32 = _smem_vec(s_bmat, UInt32, 0, SUPER * 4)
    s_amat_u32 = _smem_vec(s_amat, UInt32, 0, 8 * 64)
    scio_c = CUDA.Const(scio); sc_len_c = CUDA.Const(sc_len)
    cjf_c = CUDA.Const(cjf); xid_c = CUDA.Const(xid); masks_c = CUDA.Const(masks)
    cl_lj_c = CUDA.Const(cl_has_lj); sr_c = CUDA.Const(slot_role)
    g_base = S * Int32(SUPER)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rp_self = ROLE ? _fmin(rp_L, _fmin(rp_E, rp_M)) : rp_L

    @inbounds begin
        ZERO_NSLOW && S == Int32(0) && part == Int32(0) && tid == Int32(0) && (counts[CL_NSLOW] = Int32(0))
        e0 = scio_c[S + Int32(1)]
        ne = RANGED ? sc_len_c[S + Int32(1)] : (scio_c[S + Int32(2)] - e0)
        ea = e0 + ((ne * part) >> nsplit_shift); eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)

        if tid < Int32(SUPER)
            p0 = _ldg_v4f32(posq, g_base + Int32(1)); live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            if tid == Int32(0)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz
                sh_ctl[1] = Int32(0); sh_ctl[2] = ea + Int32(1); sh_ctl[3] = ea
            end
            p = _ldg_v4f32(posq, g_base + tid + Int32(1))
            px = p[1] - cx; py = p[2] - cy; pz = p[3] - cz
            r2i = muladd(px, px, muladd(py, py, pz * pz))
            _sts_v4f32!(si_posq, tid + Int32(1), (px, py, pz, r2i))
            live = !isnan(px)
            ir_u8 = (ROLE && live) ? sr_c[g_base + tid + Int32(1)] : UInt8(0)
            s_irole[tid + Int32(1)] = ir_u8
            ir = Int32(ir_u8)
            w_dom = vote_all_sync(0xffffffff, !live || ((abs(px) <= tp.domain_lim) & (abs(py) <= tp.domain_lim) & (abs(pz) <= tp.domain_lim)))
            lane == Int32(0) && (sh_ctl[5 + wid] = w_dom ? Int32(1) : Int32(0))
            w0, w1, w2, w3 = _pack_tensor_u32x4(px, py, pz, live, _pick_role3_f32(tp.base_i, ir), _pick_role3_u16(tp.last_i, ir), Val(false))
            _sts_v4u32!(s_bmat, tid + Int32(1), w0, w1, w2, w3)
            lx = live ? px : Inf32; ux = live ? px : -Inf32
            ly = live ? py : Inf32; uy = live ? py : -Inf32
            lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            for off in (UInt32(1), UInt32(2), UInt32(4))
                lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off)); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
                ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off)); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
                lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off)); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
            end
            cbits = (vote_ballot_sync(0xffffffff, live) >> (lane & ~Int32(7))) & UInt32(0xff)
            if (lane & Int32(7)) == Int32(0)
                cid0 = tid >> Int32(3)
                _sts_v4f32!(s_ilo, cid0 + Int32(1), cbits == UInt32(0) ? (NaN32, NaN32, NaN32, NaN32) : (lx, ly, lz, 0.0f0))
                _sts_v4f32!(s_ihi, cid0 + Int32(1), cbits == UInt32(0) ? (NaN32, NaN32, NaN32, NaN32) : (ux, uy, uz, 0.0f0))
                rp_acc = rp_self - eps(Float32) * 32.0f0 * (rp_self + max(Lx, Ly, Lz))
                rp2_acc = rp_acc > 0.0f0 ? (rp_acc * rp_acc) : 0.0f0
                dx = ux - lx; dy = uy - ly; dz = uz - lz
                ok_c = (cbits == UInt32(0)) || (muladd(dx, dx, muladd(dy, dy, dz * dz)) < rp2_acc)
                h0_l = count_ones(cbits & UInt32(0x0f)) >= 2
                h1_l = ((cbits & UInt32(0xf0)) != UInt32(0)) & (count_ones(cbits) >= 2)
                swcnt[cid0 + Int32(1)] = (ok_c ? (Int32(1) << cid0) : Int32(0)) |
                                         (h0_l ? (Int32(1) << (cid0 + Int32(8))) : Int32(0)) |
                                         (h1_l ? (Int32(1) << (cid0 + Int32(16))) : Int32(0))
            end
            mr = live ? r2i : 0.0f0
            for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
                mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, off))
            end
            lane == Int32(0) && (smeta[5 + wid] = mr)
        elseif wid == Int32(2)
            p0 = _ldg_v4f32(posq, g_base + Int32(1)); live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            sv = lane < Int32(27) ? _shift_vec_tri_or_ortho(lane, Lx, Ly, Lz, box, vt) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
            _sts_v4f32!(ssh, lane + Int32(1), (sv[1] - cx, sv[2] - cy, sv[3] - cz, 0.0f0))
        end
    end
    sync_threads()

    @inbounds if tid == Int32(0)
        _init_prune_smeta!(smeta, ssh, swcnt, sh_ctl, rp_L, rp_E, rp_M, Lx, Ly, Lz, vr)
        sh_ctl[5] = (tp.tensor_ok && sh_ctl[5] != Int32(0) && sh_ctl[6] != Int32(0)) ? Int32(1) : Int32(0)
    end
    sync_threads()

    @inbounds begin
        i_domain = sh_ctl[5] != Int32(0)
        i_sc_lj = ROLE ? UInt32(sc_has_lj[S + Int32(1)]) : UInt32(0xff)
        Lmax = max(Lx, Ly, Lz)
        shift_pad = eps(Float32) * 32.0f0 * (tp.rp_max * Lmax + tp.rp_max * tp.rp_max)
        # Load all 64 i-atoms' B-matrix fragments into 8 UInt32 registers per thread (0 bank conflicts)
        Base.Cartesian.@nexprs 8 c -> (b_c = i_domain ? s_bmat_u32[Int32((c - 1) * 32) + lane + Int32(1)] : UInt32(0))

        qh = lane >> Int32(3); kk = lane & Int32(7); h_e = qh & Int32(1)
        src_r = (((lane >> Int32(2)) & Int32(3)) << Int32(3)) + Int32(1)
        ti_s = lane & Int32(7); tj_s = lane >> Int32(3)
        wlive_lane = Int32(0)

        while true
            base_e = Int32(0)
            lane == Int32(0) && (base_e = _fetch_add_blk!(pointer(sh_ctl, 2), Int32(16)))
            base_e = shfl_sync(0xffffffff, base_e, UInt32(1))
            base_e > eb && break
            e_lim = min(base_e + Int32(15), eb)

            eA = base_e
            while eA <= e_lim
                eB = eA + Int32(1)
                e_q = (qh < Int32(2)) ? eA : eB
                in_b = e_q <= e_lim
                ent = in_b ? cjf_c[e_q] : UInt32(0)
                m16 = in_b ? _ldg_u16_aligned(m8f, e_q) : UInt16(0)
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                is_diag = (cj >> Int32(3)) == S
                fast = in_b & (m16 != UInt16(0)) & (sh_id < Int32(27))
                mh_byte = fast ? (h_e == Int32(0) ? UInt32(m16 & UInt16(0xff)) : UInt32(m16 >> Int32(8))) : UInt32(0)
                self_hit = false
                if fast && is_diag
                    sfl = reinterpret(UInt32, sh_ctl[4]); k_self = cj & Int32(7)
                    if (sh_id == Int32(13)) & (((sfl >> k_self) & UInt32(1)) != UInt32(0))
                        sh_off = h_e == Int32(0) ? (k_self + Int32(8)) : (k_self + Int32(16))
                        if (kk == k_self) & (((mh_byte >> k_self) & UInt32(1)) != UInt32(0)) &
                           (((sfl >> sh_off) & UInt32(1)) != UInt32(0))
                            self_hit = true
                        end
                        mh_byte &= ~(UInt32(1) << k_self)
                    else
                        fast = false; mh_byte = UInt32(0)
                    end
                end

                # 32-lane parallel AABB check across all 4 J_4 halves × 8 C_8 i-clusters
                want_kk = ((mh_byte >> kk) & UInt32(1)) != UInt32(0)
                aabb_hit = false
                if want_kk
                    sh = _lds_v4f32(ssh, sh_id + Int32(1))
                    jh = cj * Int32(2) + h_e + Int32(1)
                    jlo = _ldg_v4f32(bb_lo, jh); jhi = _ldg_v4f32(bb_hi, jh)
                    ilo = _lds_v4f32(s_ilo, kk + Int32(1)); ihi = _lds_v4f32(s_ihi, kk + Int32(1))
                    gx = _fmax(0.0f0, _fmax(ilo[1] - (jhi[1] + sh[1]), (jlo[1] + sh[1]) - ihi[1]))
                    gy = _fmax(0.0f0, _fmax(ilo[2] - (jhi[2] + sh[2]), (jlo[2] + sh[2]) - ihi[2]))
                    gz = _fmax(0.0f0, _fmax(ilo[3] - (jhi[3] + sh[3]), (jlo[3] + sh[3]) - ihi[3]))
                    rp2_rej = if ROLE
                        i_lj = ((i_sc_lj >> kk) & UInt32(1)) != UInt32(0)
                        j_lj = ((UInt32(cl_lj_c[cj + Int32(1)]) >> h_e) & UInt32(1)) != UInt32(0)
                        _role_pick_r2(i_lj, j_lj, smeta[6], smeta[10], smeta[8], Val(true))
                    else
                        smeta[6]
                    end
                    aabb_hit = muladd(gx, gx, muladd(gy, gy, gz * gz)) < rp2_rej
                end

                unk_all = vote_ballot_sync(0xffffffff, aabb_hit)
                acc_all = vote_ballot_sync(0xffffffff, self_hit)
                union_unk = (unk_all | (unk_all >> Int32(8)) | (unk_all >> Int32(16)) | (unk_all >> Int32(24))) & UInt32(0xff)

                if union_unk != UInt32(0)
                    cj_r = shfl_sync(0xffffffff, cj, src_r)
                    sh_r = shfl_sync(0xffffffff, sh_id, src_r)
                    jx = NaN32; jy = NaN32; jz = NaN32; jlive = false; jrole = Int32(0)
                    if lane < Int32(16)
                        qh_r = lane >> Int32(2)
                        if ((unk_all >> (qh_r << Int32(3))) & UInt32(0xff)) != UInt32(0)
                            js = cj_r * Int32(8) + ((qh_r & Int32(1)) << Int32(2)) + (lane & Int32(3)) + Int32(1)
                            jp = _ldg_v4f32(posq, js); shv = _lds_v4f32(ssh, sh_r + Int32(1))
                            jx = jp[1] + shv[1]; jy = jp[2] + shv[2]; jz = jp[3] + shv[3]
                            jlive = !isnan(jx)
                            jrole = (ROLE && jlive) ? Int32(sr_c[js]) : Int32(0)
                        end
                    end
                    in_dom_j = (lane >= Int32(16)) || !jlive ||
                               ((abs(jx) <= tp.domain_lim) & (abs(jy) <= tp.domain_lim) & (abs(jz) <= tp.domain_lim))
                    if i_domain && vote_all_sync(0xffffffff, in_dom_j)
                        if lane < Int32(16)
                            w0, w1, w2, w3 = _pack_tensor_u32x4(jx, jy, jz, jlive,
                                                                _pick_role3_f32(tp.base_j, jrole) + shift_pad,
                                                                _pick_role3_u16(tp.last_j, jrole), Val(true))
                            _sts_v4u32!(s_amat, wid * Int32(16) + lane + Int32(1), w0, w1, w2, w3)
                        end
                        sync_warp()
                        a0 = s_amat_u32[wid * Int32(64) + lane + Int32(1)]
                        a1 = s_amat_u32[wid * Int32(64) + lane + Int32(33)]
                        tc_all = UInt32(0); um = union_unk
                        while um != UInt32(0)
                            c0 = unsafe_trunc(Int32, trailing_zeros(um)); um &= um - UInt32(1)
                            b_c = Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> b_d
                            d0, d1, d2, d3 = _mma_m16n8k8_f32_f16(a0, a1, b_c)
                            bl = vote_ballot_sync(0xffffffff, ((reinterpret(UInt32, d0) | reinterpret(UInt32, d1)) & UInt32(0x80000000)) != UInt32(0))
                            bh = vote_ballot_sync(0xffffffff, ((reinterpret(UInt32, d2) | reinterpret(UInt32, d3)) & UInt32(0x80000000)) != UInt32(0))
                            bit = UInt32(1) << c0
                            (bl & UInt32(0x0000ffff)) != UInt32(0) && (tc_all |= bit)
                            (bl & UInt32(0xffff0000)) != UInt32(0) && (tc_all |= bit << Int32(8))
                            (bh & UInt32(0x0000ffff)) != UInt32(0) && (tc_all |= bit << Int32(16))
                            (bh & UInt32(0xffff0000)) != UInt32(0) && (tc_all |= bit << Int32(24))
                        end
                        acc_all |= (tc_all & unk_all)
                    else
                        # Exact FP32 scalar fallback when any atom exceeds the binary16 local domain
                        if lane < Int32(16)
                            _sts_v4f32!(s_amat, wid * Int32(16) + lane + Int32(1), (jx, jy, jz, Float32(jrole)))
                        end
                        sync_warp()
                        for qh_s in Int32(0):Int32(3)
                            uq = (unk_all >> (qh_s << Int32(3))) & UInt32(0xff)
                            if uq != UInt32(0)
                                jp_s = _lds_v4f32(s_amat, wid * Int32(16) + qh_s * Int32(4) + tj_s + Int32(1))
                                jr_s = ROLE ? unsafe_trunc(Int32, jp_s[4]) : Int32(0)
                                while uq != UInt32(0)
                                    c0 = unsafe_trunc(Int32, trailing_zeros(uq)); uq &= uq - UInt32(1)
                                    ip_s = _lds_v4f32(si_posq, c0 * Int32(8) + ti_s + Int32(1))
                                    dx = ip_s[1] - jp_s[1]; dy = ip_s[2] - jp_s[2]; dz = ip_s[3] - jp_s[3]
                                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                                    ir_s = ROLE ? Int32(s_irole[c0 * Int32(8) + ti_s + Int32(1)]) : Int32(0)
                                    rp2_lim = _pick_pair_rp2_exact(tp, ir_s, jr_s, vr) + shift_pad
                                    vote_any_sync(0xffffffff, r2 < rp2_lim) && (acc_all |= UInt32(1) << (qh_s * Int32(8) + c0))
                                end
                            end
                        end
                    end
                end

                # Deferred 32-lane parallel exclusion check
                ex_hit = false
                if fast & ((ent & UInt32(1)) != UInt32(0)) & want_kk & (((acc_all >> lane) & UInt32(1)) == UInt32(0))
                    xb = (xid_c[e_q] - Int32(1)) * Int32(8)
                    exm = h_e == Int32(0) ? UInt64(0x0f0f0f0f0f0f0f0f) : UInt64(0xf0f0f0f0f0f0f0f0)
                    ex_hit = (masks_c[xb + kk + Int32(1)] & exm) != UInt64(0)
                end
                acc_all |= vote_ballot_sync(0xffffffff, ex_hit)

                if ((lane == Int32(0)) | (lane == Int32(16))) && in_b
                    if fast
                        out_m = lane == Int32(0) ? unsafe_trunc(UInt16, acc_all & UInt32(0xffff)) :
                                                   unsafe_trunc(UInt16, acc_all >> Int32(16))
                        _store_u16_aligned!(m8o, e_q, out_m)
                        out_m != UInt16(0) && (wlive_lane += Int32(1))
                    elseif m16 != UInt16(0)
                        qs = _fetch_add_blk!(pointer(sh_ctl, 1), Int32(1))
                        qs < Int32(256) && (slow_e[qs + Int32(1)] = e_q)
                    else
                        _store_u16_aligned!(m8o, e_q, UInt16(0))
                    end
                end
                eA += Int32(2)
            end
        end

        wlive = wlive_lane + shfl_sync(0xffffffff, wlive_lane, UInt32(17))
        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            wadd = _drain_slow_prune!(m8o, slow_e, nslow, sh_ctl[3], eb, S, reinterpret(UInt32, sh_ctl[4]),
                                      si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c, smeta,
                                      S * Int32(CLUSTER), wid, lane, lane & Int32(7), lane >> Int32(3), box, vt)
            lane == Int32(0) && (wlive += wadd)
        end
        if lane == Int32(0) && wlive != Int32(0)
            Definitions.@red cntc[S + Int32(1)] += wlive
        end
    end
    return
end

# ---------- Unified Prune Dispatch Helpers (keeps EngineLaunch.jl <= 700 LOC) ----------

function _enqueue_tensor_prune_f32!(L::ClusterPairList{Float32}, geom, rp::Float32, ns_p::Int,
                                    dual_roles, zero_nslow::Bool, ranged::Bool, tri::Bool)
    has_roles = dual_roles !== nothing && dual_roles.active
    rp_L = has_roles ? Float32(dual_roles.rp_L) : rp
    rp_E = has_roles ? Float32(dual_roles.rp_E) : rp
    rp_M = has_roles ? Float32(dual_roles.rp_M) : rp
    tp = prepare_tensor_prune_params(rp; dual_roles=(has_roles ? dual_roles : nothing))
    off_arg = ranged ? L.sc_off : L.scio; len_arg = ranged ? L.sc_len : L.scio
    @cuda threads=256 blocks=(L.NSmax, ns_p) _prune_tensor_f32_kernel!(
        L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts,
        geom, L.cluster_has_lj, L.sc_has_lj, L.slot_role, tp, rp_L, rp_E, rp_M,
        Int32(trailing_zeros(ns_p)), Val(zero_nslow), Val(ranged), Val(tri), Val(has_roles))
    return nothing
end

function _enqueue_f32_prune_dispatch!(eng, geom, rp::Float32, ns_p::Int, zero_nslow::Bool)
    L = eng.list; ranged = L.ranged_outer; tri = _is_triclinic_box(geom)
    dr = eng.dual_roles; has_roles = dr !== nothing && dr.active
    if eng.use_tensor_prune && _tensor_mma_supported()
        _enqueue_tensor_prune_f32!(L, geom, rp, ns_p, dr, zero_nslow, ranged, tri)
        return nothing
    end
    off_arg = ranged ? L.sc_off : L.scio; len_arg = ranged ? L.sc_len : L.scio
    if has_roles
        @cuda threads=256 blocks=(L.NSmax, ns_p) _prune_aabb_f32_kernel!(
            L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts,
            geom, Float32(dr.rp_L), Float32(dr.rp_E), Float32(dr.rp_M), L.cluster_has_lj, L.sc_has_lj,
            Int32(trailing_zeros(ns_p)), Val(zero_nslow), Val(ranged), Val(tri), Val(true))
    else
        @cuda threads=256 blocks=(L.NSmax, ns_p) _prune_aabb_f32_kernel!(
            L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts,
            geom, rp, Int32(trailing_zeros(ns_p)), Val(zero_nslow), Val(ranged), Val(tri))
    end
    return nothing
end
