# =========================
#   Wave 3 Fast Tight-AABB Prune, Scan/Compact, and Outer List Rebuild
# =========================
# Hardware-general GPU kernels (zero device-specific hardcoding) for:
# - Single-pass 1-thread-per-J_4 dynamic-queue exact F32-shift pruning (`_prune_aabb_f32_kernel!`,
#   `_update_bbox_f32_kernel!`) with tight per-J_4 (4-atom) vs C_8 AABB rejection (skipping `posq`
#   loads completely when all active C_8 tiles are culled), 1-sync prologue, 3-FFMA early-exit
#   exact checks (natural 48 regs, 0 B spills, zero missed pairs), and unlimited-overflow slow drain
# - Warp-shuffle 1-block exclusive scan (`_scan_sciw_1block_kernel!`) and tile scan
#   (`_scan_tiles_warp_kernel!`)
# - Coalesced 2x-unrolled RO-cached UInt16 + parallel `cjf` prefetch compaction with full-live
#   fast path and hasx-only xid copy (`_compact_from_cjf_kernel!`)
# - Fast outer list rebuild (`FAST_BUILD[]`): fused column key+histogram, 1-block column->super
#   metadata, `LDG.128`-packed single-pass 128-thread search with 1-warp S2 bitonic pre-sort +
#   lock-free 4-warp ordered Phase 2 (`ns2 <= 128`, eliminating the 1024-entry bitonic sort), and
#   edge-parallel warp-aggregated 2-pass exclusion mapping.

const FAST_BUILD = Ref(true)

# ---------- relaxed device/block atomic & packed UInt16 helpers ----------

@inline function _atomic_add_i32_dev!(p::Core.LLVMPtr{Int32,1}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

@inline function _atomic_add_i32_blk!(p::Core.LLVMPtr{Int32,3}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(3) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(3) %p, i32 %v syncscope("block") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,3},Int32}, p, v)
end

@inline function _atomic_or_u64_dev!(p::Core.LLVMPtr{UInt64,1}, v::UInt64)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, i64 %v) #0 {
        %old = atomicrmw or ptr addrspace(1) %p, i64 %v syncscope("device") monotonic
        ret void
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt64,1},UInt64}, p, v)
    return nothing
end

@inline function _atomic_cas_i32_dev!(p::Core.LLVMPtr{Int32,1}, cmp::Int32, val::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %cmp, i32 %val) #0 {
        %res = cmpxchg ptr addrspace(1) %p, i32 %cmp, i32 %val syncscope("device") monotonic monotonic
        %old = extractvalue { i32, i1 } %res, 0
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32,Int32}, p, cmp, val)
end

@inline function _load_u16_aligned(a, e::Int32)
    p16 = reinterpret(Core.LLVMPtr{UInt16,1}, pointer(a))
    return unsafe_load(p16, e)
end

@inline function _ldg_u16_aligned(a, e::Int32)
    p16 = reinterpret(Core.LLVMPtr{UInt16,1}, pointer(a)) + (Int64(e) - Int64(1)) * Int64(2)
    return Base.llvmcall(("""
    define i16 @entry(ptr addrspace(1) %p) #0 {
        %v = load i16, ptr addrspace(1) %p, align 2, !invariant.load !0
        ret i16 %v
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), UInt16, Tuple{Core.LLVMPtr{UInt16,1}}, p16)
end

@inline function _store_u16_aligned!(a, e::Int32, v::UInt16)
    p16 = reinterpret(Core.LLVMPtr{UInt16,1}, pointer(a))
    unsafe_store!(p16, v, e)
    return nothing
end

# True 16-byte aligned 128-bit vector loads/stores (NVPTX LDG.E.CONSTANT.128 / STG.E.128 / LDS.128 / STS.128)
@inline function _ldg_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <4 x float>, ptr addrspace(1) %p, align 16, !invariant.load !0
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, p)
end

@inline function _stg_v4f32!(a, idx::Int32, v::NTuple{4,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, [4 x float] %s) #0 {
        %x = extractvalue [4 x float] %s, 0
        %y = extractvalue [4 x float] %s, 1
        %z = extractvalue [4 x float] %s, 2
        %w = extractvalue [4 x float] %s, 3
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(1) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{4,Float32},1},NTuple{4,Float32}}, p, v)
    return nothing
end

@inline function _lds_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(3) %p) #0 {
        %v = load <4 x float>, ptr addrspace(3) %p, align 16
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{UInt128,3}}, p)
end

@inline function _sts_v4f32!(a, idx::Int32, v::NTuple{4,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(3) %p, [4 x float] %s) #0 {
        %x = extractvalue [4 x float] %s, 0
        %y = extractvalue [4 x float] %s, 1
        %z = extractvalue [4 x float] %s, 2
        %w = extractvalue [4 x float] %s, 3
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(3) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt128,3},NTuple{4,Float32}}, p, v)
    return nothing
end

@inline _fmax(a::Float32, b::Float32) = ccall("llvm.maxnum.f32", llvmcall, Float32, (Float32, Float32), a, b)
@inline _fmin(a::Float32, b::Float32) = ccall("llvm.minnum.f32", llvmcall, Float32, (Float32, Float32), a, b)

# ---------- warp-shuffle scans ----------

function _scan_tiles_warp_kernel!(values, totals, input)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    i = (blockIdx().x - Int32(1)) * blockDim().x + t + Int32(1)
    wtot = CuStaticSharedArray(Int32, 8)
    input_c = CUDA.Const(input)
    @inbounds begin
        x = i <= length(input_c) ? input_c[i] : Int32(0)
        for off in (1, 2, 4, 8, 16)
            y = shfl_up_sync(0xffffffff, x, off)
            lane >= Int32(off) && (x += y)
        end
        lane == Int32(31) && (wtot[wid + Int32(1)] = x)
        sync_threads()
        if wid == Int32(0)
            w = lane < Int32(8) ? wtot[lane + Int32(1)] : Int32(0)
            for off in (1, 2, 4)
                y = shfl_up_sync(0xffffffff, w, off)
                lane >= Int32(off) && (w += y)
            end
            lane < Int32(8) && (wtot[lane + Int32(1)] = w)
        end
        sync_threads()
        woff = wid > Int32(0) ? wtot[wid] : Int32(0)
        v = woff + x
        i <= length(values) && (values[i] = v)
        t == Int32(255) && (totals[blockIdx().x] = v)
    end
    return
end

# Single-block warp-shuffle exclusive prefix sum of `cntc[1..nsmax]` into `sciw[1..nsmax+1]`
# (4 elements/thread -> 1024 elements/iteration, 2 barriers/iteration).
function _scan_sciw_1block_kernel!(sciw, cntc, nsmax::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    cntc_c = CUDA.Const(cntc)
    carry = Int32(0)
    ping = Int32(0)
    @inbounds begin
        t == Int32(0) && (sciw[1] = Int32(0))
        base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(2)) + Int32(1)
            a0 = i0 <= nsmax ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= nsmax ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= nsmax ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= nsmax ? cntc_c[i0 + Int32(3)] : Int32(0)
            p0 = a0
            p1 = p0 + a1
            p2 = p1 + a2
            p3 = p2 + a3
            x = p3
            for off in (1, 2, 4, 8, 16)
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= Int32(off) && (x += y)
            end
            ewarp = x - p3
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (1, 2, 4)
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= Int32(off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (sciw[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (sciw[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (sciw[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (sciw[i0 + Int32(4)] = pref + p3)
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(1024)
        end
    end
    return
end

# ---------- Wave 3 Fast J_4 Tight-AABB + 1-Thread-Per-J_4 Dynamic Exact Prune ----------

# Zeroes `cntc[1..nsmax]` and computes exact tight per-J_4 (4-atom half-cluster) AABBs into
# `bb_lo[1..2nc]` and `bb_hi[1..2nc]` (1 `LDG.128` per atom, 2 warp shuffles, 0 extra buffers).
# Empty J_4 halves store NaN32 so downstream AABB comparisons automatically evaluate false.
function _update_bbox_f32_kernel!(bb_lo, bb_hi, cntc, posq, nc::Int32, nsmax::Int32)
    g = (blockIdx().x - Int32(1)) * blockDim().x + (threadIdx().x - Int32(1))
    @inbounds g < nsmax && (cntc[g + Int32(1)] = Int32(0))
    nslot = nc << Int32(3)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    (g - lane) >= nslot && return
    sub = lane & Int32(3)
    grp = lane & ~Int32(3)
    @inbounds begin
        valid = g < nslot
        p = valid ? _ldg_v4f32(posq, g + Int32(1)) : (NaN32, NaN32, NaN32, 0.0f0)
        px = p[1]; py = p[2]; pz = p[3]
        live = !isnan(px)
        lx = live ? px : Inf32; ux = live ? px : -Inf32
        ly = live ? py : Inf32; uy = live ? py : -Inf32
        lz = live ? pz : Inf32; uz = live ? pz : -Inf32
        lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, Int32(1)))
        ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, Int32(1)))
        ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, Int32(1)))
        uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, Int32(1)))
        lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, Int32(1)))
        uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, Int32(1)))
        lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, Int32(2)))
        ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, Int32(2)))
        ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, Int32(2)))
        uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, Int32(2)))
        lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, Int32(2)))
        uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, Int32(2)))
        lb = vote_ballot_sync(0xffffffff, live)
        hbits = (lb >> grp) & UInt32(0xf)
        if valid && sub == Int32(0)
            h = (g >> Int32(2)) + Int32(1)
            if hbits == UInt32(0)
                _stg_v4f32!(bb_lo, h, (NaN32, NaN32, NaN32, NaN32))
                _stg_v4f32!(bb_hi, h, (NaN32, NaN32, NaN32, NaN32))
            else
                _stg_v4f32!(bb_lo, h, (lx, ly, lz, 0.0f0))
                _stg_v4f32!(bb_hi, h, (ux, uy, uz, 0.0f0))
            end
        end
    end
    return
end

# Lean warp-cooperative drain for rare slow-path entries (diagonal intra-super-cluster or
# `sh_id == 27` periodic MIC). Handles both normal `slow_e[1..nslow]` and `nslow > 256`
# overflow via direct range scan so `slow_e` can never overflow even on giant synthetic boxes.
@inline function _drain_slow_prune!(m8o, slow_e, nslow::Int32, ea::Int32, eb::Int32, S::Int32,
                                    si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c,
                                    smeta, ci0::Int32, wid::Int32, lane::Int32, ti::Int32, tj4::Int32)
    wadd = Int32(0)
    @inbounds begin
        b4 = _lds_v4f32(ssh, Int32(28))
        bx = b4[1]; by = b4[2]; bz = b4[3]
        rp2_s = smeta[4]; cx = smeta[1]; cy = smeta[2]; cz = smeta[3]
        ovf = nslow > Int32(256)
        q = ovf ? (ea + Int32(1) + wid) : (wid + Int32(1))
        qlim = ovf ? eb : nslow
        while q <= qlim
            e_s = ovf ? q : slow_e[q]
            ent_s = cjf_c[e_s]
            cj_s = Int32(ent_s >> Int32(6))
            sh_s = Int32((ent_s >> Int32(1)) & UInt32(31))
            m16_s = _ldg_u16_aligned(m8f, e_s)
            is_slow = !ovf || ((m16_s != UInt16(0)) & ((sh_s >= Int32(27)) | ((cj_s >> Int32(3)) == S)))
            if is_slow
                hasx_s = (ent_s & UInt32(1)) != UInt32(0)
                use_shift = sh_s < Int32(27)
                sx = -cx; sy = -cy; sz = -cz
                if use_shift
                    shv = _lds_v4f32(ssh, sh_s + Int32(1))
                    sx = shv[1]; sy = shv[2]; sz = shv[3]
                end
                xb_s = hasx_s ? (xid_c[e_s] - Int32(1)) * Int32(8) : Int32(0)
                out_s = UInt16(0)
                for h in Int32(0):Int32(1)
                    mh_s = h == Int32(0) ? UInt32(m16_s & UInt16(0xff)) : UInt32(m16_s >> Int32(8))
                    if mh_s != UInt32(0)
                        tj = tj4 + (h << Int32(2))
                        jp = _ldg_v4f32(posq, cj_s * Int32(8) + tj + Int32(1))
                        xj = jp[1] + sx; yj = jp[2] + sy; zj = jp[3] + sz
                        mw = UInt32(0); mc = mh_s
                        while mc != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ip = _lds_v4f32(si_posq, kk * Int32(8) + ti + Int32(1))
                            dx = ip[1] - xj; dy = ip[2] - yj; dz = ip[3] - zj
                            if !use_shift
                                dx -= ifelse(dx > 0.5f0 * bx, bx, ifelse(dx < -0.5f0 * bx, -bx, 0.0f0))
                                dy -= ifelse(dy > 0.5f0 * by, by, ifelse(dy < -0.5f0 * by, -by, 0.0f0))
                                dz -= ifelse(dz > 0.5f0 * bz, bz, ifelse(dz < -0.5f0 * bz, -bz, 0.0f0))
                            end
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj_s != ci0 + kk) | (tj > ti)) & (r2 < Inf32)
                            ex = hasx_s ? (((masks_c[xb_s + kk + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                            vote_any_sync(0xffffffff, ok & ((r2 < rp2_s) | ex)) && (mw |= UInt32(1) << kk)
                        end
                        out_s |= unsafe_trunc(UInt16, mw) << (h << Int32(3))
                    end
                end
                if lane == Int32(0)
                    _store_u16_aligned!(m8o, e_s, out_s)
                    wadd += (out_s != UInt16(0)) ? Int32(1) : Int32(0)
                end
            end
            q += Int32(8)
        end
    end
    return wadd
end

# 8-warp (256-thread) single-pass 1-thread-per-J_4 dynamic exact F32-shift pruning kernel:
# - 1-sync prologue shifts the super-cluster's 64 atoms to its local origin, builds 8 exact
#   C_8 AABBs in SMEM (`s_ilo`/`s_ihi`), and fuses `-c` into `ssh[1..27]`.
# - Dynamic 16-entry per-warp work queue (`sh_ctl[2]`) eliminates tail-chunk barrier stalls
#   with zero mid-loop `sync_threads()` and natural 48-register / 0-spill footprint.
# - Each thread owns 1 J_4 half-cluster: fast-path handles `sh_id < 27 && offdiag` (including
#   excluded off-diagonal entries via exact 64-bit half-mask check), culls far tiles via tight
#   `J_4` vs `C_8` AABB (`~34%` rejected, skipping `posq` completely whenever `unk8 == 0`), and
#   runs exact 3-FFMA dot-product checks with immediate first-hit early-exit on surviving tiles.
# - Rare diagonal / `sh_id == 27` entries drain once after the fast loop via `_drain_slow_prune!`.
function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, scio, cjf, m8f, xid, masks, counts,
                                 box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                 rp::Float32, nsplit_shift::Int32)
    S = blockIdx().x - Int32(1)
    part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || counts[CL_ERR] != Int32(0)) && return
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj4 = lane >> Int32(3)

    si_posq = CuStaticSharedArray(UInt128, SUPER)
    ssh     = CuStaticSharedArray(UInt128, 28)
    s_ilo   = CuStaticSharedArray(UInt128, 8)
    s_ihi   = CuStaticSharedArray(UInt128, 8)
    slow_e  = CuStaticSharedArray(Int32, 256)
    swcnt   = CuStaticSharedArray(Int32, 8)
    smeta   = CuStaticSharedArray(Float32, 4)
    sh_ctl  = CuStaticSharedArray(Int32, 2) # [1] = slow_n, [2] = next dynamic entry

    scio_c = CUDA.Const(scio)
    cjf_c  = CUDA.Const(cjf)
    xid_c  = CUDA.Const(xid)
    masks_c = CUDA.Const(masks)
    g_base = S * Int32(SUPER); ci0 = S * Int32(CLUSTER)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    @inbounds begin
        e0 = scio_c[S + Int32(1)]; ne = scio_c[S + Int32(2)] - e0
        ea = e0 + ((ne * part) >> nsplit_shift)
        eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)

        if tid < Int32(SUPER)
            p0 = _ldg_v4f32(posq, g_base + Int32(1))
            live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            if tid == Int32(0)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz
                sh_ctl[1] = Int32(0)
                sh_ctl[2] = ea + Int32(1)
            end
            p = _ldg_v4f32(posq, g_base + tid + Int32(1))
            px = p[1] - cx; py = p[2] - cy; pz = p[3] - cz
            r2i = muladd(px, px, muladd(py, py, pz * pz))
            _sts_v4f32!(si_posq, tid + Int32(1), (px, py, pz, r2i))
            live = !isnan(px)
            lx = live ? px : Inf32; ux = live ? px : -Inf32
            ly = live ? py : Inf32; uy = live ? py : -Inf32
            lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            for off in (Int32(1), Int32(2), Int32(4))
                lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off))
                ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
                ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off))
                uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
                lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off))
                uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
            end
            grp8 = lane & ~Int32(7)
            lb = vote_ballot_sync(0xffffffff, live)
            cbits = (lb >> grp8) & UInt32(0xff)
            if ti == Int32(0)
                cid = (tid >> Int32(3)) + Int32(1)
                if cbits == UInt32(0)
                    _sts_v4f32!(s_ilo, cid, (NaN32, NaN32, NaN32, NaN32))
                    _sts_v4f32!(s_ihi, cid, (NaN32, NaN32, NaN32, NaN32))
                else
                    _sts_v4f32!(s_ilo, cid, (lx, ly, lz, 0.0f0))
                    _sts_v4f32!(s_ihi, cid, (ux, uy, uz, 0.0f0))
                end
            end
            mr = live ? r2i : 0.0f0
            for off in (16, 8, 4, 2, 1)
                mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, off))
            end
            lane == Int32(0) && (swcnt[wid + Int32(1)] = reinterpret(Int32, mr))
        elseif tid < Int32(SUPER + 27)
            p0 = _ldg_v4f32(posq, g_base + Int32(1))
            live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            ksh = tid - Int32(SUPER)
            sv = _shift_vec(ksh, Lx, Ly, Lz)
            _sts_v4f32!(ssh, ksh + Int32(1), (sv[1] - cx, sv[2] - cy, sv[3] - cz, 0.0f0))
        end
    end
    sync_threads()

    @inbounds begin
        Lmax = max(Lx, Ly, Lz)
        mr = _fmax(reinterpret(Float32, swcnt[1]), reinterpret(Float32, swcnt[2]))
        rp2 = rp * rp
        rp2_s = rp2 + eps(Float32) * (32.0f0 * rp * Lmax + 32.0f0 * rp2)
        dot_pad = eps(Float32) * 32.0f0 * (mr + rp2_s + 2.0f0 * rp * sqrt(mr))
        rp2_dot = rp2_s + dot_pad
        rp2_rej = rp2_dot + eps(Float32) * 64.0f0 * (mr + rp2_dot + rp * Lmax)
        if tid == Int32(0)
            _sts_v4f32!(ssh, Int32(28), (Lx, Ly, Lz, rp2_dot))
            smeta[4] = rp2_s
        end

        wlive = Int32(0)
        h_e = lane & Int32(1)
        k_l = lane >> Int32(1)

        while true
            base_e = Int32(0)
            if lane == Int32(0)
                base_e = _atomic_add_i32_blk!(pointer(sh_ctl, 2), Int32(16))
            end
            base_e = shfl_sync(0xffffffff, base_e, Int32(1))
            base_e > eb && break

            e_g = base_e + k_l
            in_b = e_g <= eb
            ent = in_b ? cjf_c[e_g] : UInt32(0)
            m16 = in_b ? _ldg_u16_aligned(m8f, e_g) : UInt16(0)
            cj = Int32(ent >> Int32(6))
            sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            hasx = (ent & UInt32(1)) != UInt32(0)
            fast = in_b & (m16 != UInt16(0)) & (sh_id < Int32(27)) & ((cj >> Int32(3)) != S)
            acc8 = UInt32(0)

            if fast
                mh = h_e == Int32(0) ? UInt32(m16 & UInt16(0xff)) : UInt32(m16 >> Int32(8))
                if mh != UInt32(0)
                    sh = _lds_v4f32(ssh, sh_id + Int32(1))
                    xb = hasx ? (xid_c[e_g] - Int32(1)) * Int32(8) : Int32(0)
                    exm = h_e == Int32(0) ? UInt64(0x0f0f0f0f0f0f0f0f) : UInt64(0xf0f0f0f0f0f0f0f0)
                    jh = cj * Int32(2) + h_e + Int32(1)
                    jlo = _ldg_v4f32(bb_lo, jh); jhi = _ldg_v4f32(bb_hi, jh)
                    jlx = jlo[1] + sh[1]; jly = jlo[2] + sh[2]; jlz = jlo[3] + sh[3]
                    jux = jhi[1] + sh[1]; juy = jhi[2] + sh[2]; juz = jhi[3] + sh[3]
                    unk8 = UInt32(0); mc = mh
                    while mc != UInt32(0)
                        kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                        b = UInt32(1) << kk
                        if hasx && ((masks_c[xb + kk + Int32(1)] & exm) != UInt64(0))
                            acc8 |= b; continue
                        end
                        ilo = _lds_v4f32(s_ilo, kk + Int32(1)); ihi = _lds_v4f32(s_ihi, kk + Int32(1))
                        gx = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1]))
                        gy = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2]))
                        gz = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                        if muladd(gx, gx, muladd(gy, gy, gz * gz)) < rp2_rej
                            unk8 |= b
                        end
                    end
                    if unk8 != UInt32(0)
                        jbase = cj * Int32(8) + h_e * Int32(4)
                        p0 = _ldg_v4f32(posq, jbase + Int32(1)); p1 = _ldg_v4f32(posq, jbase + Int32(2))
                        p2 = _ldg_v4f32(posq, jbase + Int32(3)); p3 = _ldg_v4f32(posq, jbase + Int32(4))
                        x0 = p0[1] + sh[1]; y0 = p0[2] + sh[2]; z0 = p0[3] + sh[3]
                        x1 = p1[1] + sh[1]; y1 = p1[2] + sh[2]; z1 = p1[3] + sh[3]
                        x2 = p2[1] + sh[1]; y2 = p2[2] + sh[2]; z2 = p2[3] + sh[3]
                        x3 = p3[1] + sh[1]; y3 = p3[2] + sh[2]; z3 = p3[3] + sh[3]
                        m0j = rp2_dot - muladd(x0, x0, muladd(y0, y0, z0 * z0))
                        m1j = rp2_dot - muladd(x1, x1, muladd(y1, y1, z1 * z1))
                        m2j = rp2_dot - muladd(x2, x2, muladd(y2, y2, z2 * z2))
                        m3j = rp2_dot - muladd(x3, x3, muladd(y3, y3, z3 * z3))
                        nx0 = -2.0f0 * x0; ny0 = -2.0f0 * y0; nz0 = -2.0f0 * z0
                        nx1 = -2.0f0 * x1; ny1 = -2.0f0 * y1; nz1 = -2.0f0 * z1
                        nx2 = -2.0f0 * x2; ny2 = -2.0f0 * y2; nz2 = -2.0f0 * z2
                        nx3 = -2.0f0 * x3; ny3 = -2.0f0 * y3; nz3 = -2.0f0 * z3
                        while unk8 != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(unk8)); unk8 &= unk8 - UInt32(1)
                            hit = false
                            for ai in Int32(1):Int32(8)
                                ip = _lds_v4f32(si_posq, kk * Int32(8) + ai)
                                if (muladd(ip[3], nz0, muladd(ip[2], ny0, muladd(ip[1], nx0, ip[4]))) < m0j) |
                                   (muladd(ip[3], nz1, muladd(ip[2], ny1, muladd(ip[1], nx1, ip[4]))) < m1j) |
                                   (muladd(ip[3], nz2, muladd(ip[2], ny2, muladd(ip[1], nx2, ip[4]))) < m2j) |
                                   (muladd(ip[3], nz3, muladd(ip[2], ny3, muladd(ip[1], nx3, ip[4]))) < m3j)
                                    hit = true; break
                                end
                            end
                            hit && (acc8 |= UInt32(1) << kk)
                        end
                    end
                end
            elseif in_b && h_e == Int32(0)
                if m16 != UInt16(0)
                    qs = _atomic_add_i32_blk!(pointer(sh_ctl, 1), Int32(1))
                    qs < Int32(256) && (slow_e[qs + Int32(1)] = e_g)
                else
                    _store_u16_aligned!(m8o, e_g, UInt16(0))
                end
            end

            other_acc = shfl_xor_sync(0xffffffff, acc8, Int32(1))
            live_out = false
            if fast && h_e == Int32(0)
                out_m = unsafe_trunc(UInt16, acc8 | (other_acc << Int32(8)))
                _store_u16_aligned!(m8o, e_g, out_m)
                live_out = out_m != UInt16(0)
            end
            dlbal = vote_ballot_sync(0xffffffff, live_out)
            lane == Int32(0) && (wlive += Int32(count_ones(dlbal)))
        end

        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            wlive += _drain_slow_prune!(m8o, slow_e, nslow, ea, eb, S, si_posq, ssh, posq,
                                        cjf_c, m8f, xid_c, masks_c, smeta, ci0, wid, lane, ti, tj4)
        end
        lane == Int32(0) && (swcnt[wid + Int32(1)] = wlive)
    end
    sync_threads()
    if tid == Int32(0)
        @inbounds begin
            tot = swcnt[1] + swcnt[2] + swcnt[3] + swcnt[4] + swcnt[5] + swcnt[6] + swcnt[7] + swcnt[8]
            if tot != Int32(0)
                if nsplit_shift == Int32(0)
                    cntc[S + Int32(1)] = tot
                else
                    Definitions.@red cntc[S + Int32(1)] += tot
                end
            end
        end
    end
    return
end

# ---------- fast working-list compaction ----------

# Coalesced 2x-unrolled (64 entries/iter) RO-cached UInt16 + parallel `cjf` prefetch compaction
# with full-live straight-copy fast path, early-exit, and hasx-only xid copy.
function _compact_from_cjf_kernel!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, scio, ::Val{FILL}) where {FILL}
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds (S > counts_c[CL_NS] || counts_c[CL_ERR] != Int32(0)) && return
    cjf_c  = CUDA.Const(cjf)
    xido_c = CUDA.Const(xido)
    scio_c = CUDA.Const(scio)
    sciw_c = CUDA.Const(sciw)
    @inbounds begin
        e0 = scio_c[S]; e1 = scio_c[S + Int32(1)]
        out = FILL ? sciw_c[S] : Int32(0)
        n_target = FILL ? (sciw_c[S + Int32(1)] - out) : Int32(-1)
        if FILL && n_target == Int32(0)
            return
        end
        if FILL && n_target == (e1 - e0)
            e = e0 + lane + Int32(1)
            p = out + lane + Int32(1)
            while e <= e1
                m16 = _ldg_u16_aligned(m8, e)
                ent = cjf_c[e]
                cjw[p] = ent
                _store_u16_aligned!(m8w, p, m16)
                (ent & UInt32(1)) != UInt32(0) && (xidw[p] = xido_c[e])
                e += Int32(32); p += Int32(32)
            end
            return
        end
        n = Int32(0)
        lmask = (UInt32(1) << lane) - UInt32(1)
        base = e0
        while base < e1
            ea = base + lane + Int32(1)
            eb = ea + Int32(32)
            m16_a = ea <= e1 ? _ldg_u16_aligned(m8, ea) : UInt16(0)
            ent_a = (FILL && ea <= e1) ? cjf_c[ea] : UInt32(0)
            m16_b = eb <= e1 ? _ldg_u16_aligned(m8, eb) : UInt16(0)
            ent_b = (FILL && eb <= e1) ? cjf_c[eb] : UInt32(0)

            live_a = m16_a != UInt16(0)
            bal_a = vote_ballot_sync(0xffffffff, live_a)
            if bal_a != UInt32(0)
                if FILL && live_a
                    pos = out + n + (bal_a == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_a & lmask))) + Int32(1)
                    cjw[pos] = ent_a
                    _store_u16_aligned!(m8w, pos, m16_a)
                    (ent_a & UInt32(1)) != UInt32(0) && (xidw[pos] = xido_c[ea])
                end
                n += Int32(count_ones(bal_a))
                if FILL && n >= n_target
                    break
                end
            end

            live_b = m16_b != UInt16(0)
            bal_b = vote_ballot_sync(0xffffffff, live_b)
            if bal_b != UInt32(0)
                if FILL && live_b
                    pos = out + n + (bal_b == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_b & lmask))) + Int32(1)
                    cjw[pos] = ent_b
                    _store_u16_aligned!(m8w, pos, m16_b)
                    (ent_b & UInt32(1)) != UInt32(0) && (xidw[pos] = xido_c[eb])
                end
                n += Int32(count_ones(bal_b))
                if FILL && n >= n_target
                    break
                end
            end
            base += Int32(64)
        end
        (!FILL && lane == Int32(0)) && (cnt[S] = n)
    end
    return
end

# ---------- fast outer build: binning & columns -> super-clusters ----------

function _zero_bcnt_and_err_kernel!(bcnt, counts)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        if i == Int32(1)
            counts[CL_ERR] = Int32(0)
            counts[CL_NP] = Int32(0)
            counts[CL_NLJ] = Int32(0)
            counts[CL_UNSORTED] = Int32(0)
        end
        i <= length(bcnt) && (bcnt[i] = Int32(0))
    end
    return
end

# Fused column+z-bin key computation AND relaxed bin histogram (eliminates L.col and 2nd histogram).
function _column_key_hist_kernel!(bin, bcnt, counts, rx, ry, rz,
                                  box::Union{NTuple{3,T},AbstractVector{T}},
                                  ncx::Int32, ncy::Int32, nzb::Int32) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    @inbounds begin
        x = _build_wrap(rx_c[i], Lx); y = _build_wrap(ry_c[i], Ly); z = _build_wrap(rz_c[i], Lz)
        if !(isfinite(x) & isfinite(y) & isfinite(z))
            counts[CL_ERR] = CL_ERR_NONFINITE
            x = zero(T); y = zero(T); z = zero(T)
        end
        ox = T === Float32 ? T(0.5) * Lx : zero(T)
        oy = T === Float32 ? T(0.5) * Ly : zero(T)
        oz = T === Float32 ? T(0.5) * Lz : zero(T)
        cx = clamp(unsafe_trunc(Int32, (x + ox) / Lx * T(ncx)), Int32(0), ncx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, (y + oy) / Ly * T(ncy)), Int32(0), ncy - Int32(1))
        cz = clamp(unsafe_trunc(Int32, (z + oz) / Lz * T(nzb)), Int32(0), nzb - Int32(1))
        b = (cx + ncx * cy) * nzb + cz
        bin[i] = b
        Definitions.@red bcnt[b + Int32(1)] += Int32(1)
    end
    return
end

function _bin_scatter_fast_kernel!(order, cursor, bin)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(bin) && return
    bin_c = CUDA.Const(bin)
    @inbounds begin
        p = _atomic_add_i32_dev!(pointer(cursor, bin_c[i] + Int32(1)), Int32(1))
        order[p + Int32(1)] = Int32(i)
    end
    return
end

# Fused 1-block column counts, super-cluster offsets, and super-cluster metadata from `bin_incl`
# (for `ncol <= 1024`, replacing 9 launches + the slow column histogram!).
function _cols_to_super_1block_kernel!(colstart, cnt, nsc, col_sc_off, sc_first, sc_n, sc_col,
                                       counts, bin_incl, ncol::Int32, nzb::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    bin_incl_c = CUDA.Const(bin_incl)
    carry = Int32(0)
    ping = Int32(0)
    @inbounds begin
        if t == Int32(0)
            col_sc_off[1] = Int32(0)
            counts[CL_NP] = Int32(0)
            counts[CL_NLJ] = Int32(0)
            counts[CL_UNSORTED] = Int32(0)
        end
        base = Int32(0)
        while base < ncol
            c = base + t + Int32(1)
            c0 = Int32(0); nc_c = Int32(0); ns_c = Int32(0)
            if c <= ncol
                c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
                c1 = bin_incl_c[c * nzb]
                nc_c = c1 - c0
                ns_c = cld(nc_c, Int32(SUPER))
                colstart[c] = c0
                cnt[c] = nc_c
                nsc[c] = ns_c
            end
            x = ns_c
            for off in (1, 2, 4, 8, 16)
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= Int32(off) && (x += y)
            end
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (1, 2, 4)
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= Int32(off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
            end
            sync_threads()
            woff = wid > Int32(0) ? wtot[wbase + wid] : Int32(0)
            incl_c = carry + woff + x
            if c <= ncol
                col_sc_off[c + Int32(1)] = incl_c
                s0 = incl_c - ns_c
                k = Int32(0)
                while k < ns_c
                    S = s0 + k + Int32(1)
                    sc_first[S] = c0 + k * Int32(SUPER)
                    sc_n[S] = min(Int32(SUPER), nc_c - k * Int32(SUPER))
                    sc_col[S] = c - Int32(1)
                    k += Int32(1)
                end
                c == ncol && (counts[CL_NS] = incl_c)
            end
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(256)
        end
    end
    return
end

# General multi-block column extraction from `bin_incl` when `ncol > 1024`.
function _cols_extract_from_bin_kernel!(colstart, cnt, nsc, bin_incl, ncol::Int32, nzb::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > ncol && return
    bin_incl_c = CUDA.Const(bin_incl)
    @inbounds begin
        c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
        nc_c = bin_incl_c[c * nzb] - c0
        colstart[c] = c0
        cnt[c] = nc_c
        nsc[c] = cld(nc_c, Int32(SUPER))
    end
    return
end

function _copy3_kernel!(d1, d2, d3, s1, s2, s3)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(d1) && return
    s1_c = CUDA.Const(s1); s2_c = CUDA.Const(s2); s3_c = CUDA.Const(s3)
    @inbounds begin
        d1[i] = s1_c[i]
        d2[i] = s2_c[i]
        d3[i] = s3_c[i]
    end
    return
end

# ---------- fast outer search: packed Float32 bboxes + single-pass search+sort ----------

# Packs (bcx..bhz) into `bb_lo[1..2nc]` and (sbcx..sbhz) into `bb_hi[1..2ns]` as NTuple{4,Float32}
# (2 LDG.128 per cluster instead of 6 scalar loads across 6 arrays), and zeroes `counts[CL_NE]`.
function _pack_bbox_f32_kernel!(bb_lo, bb_hi, counts, bcx, bcy, bcz, bhx, bhy, bhz,
                                sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, nc::Int32, nsmax::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    @inbounds begin
        c == Int32(1) && (counts[CL_NE] = Int32(0))
        if c <= nc
            idx = (c - Int32(1)) * Int32(2) + Int32(1)
            _stg_v4f32!(bb_lo, idx, (bcx_c[c], bcy_c[c], bcz_c[c], bhx_c[c]))
            _stg_v4f32!(bb_lo, idx + Int32(1), (bhy_c[c], bhz_c[c], 0.0f0, 0.0f0))
        end
        if c <= nsmax
            sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
            sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
            idx = (c - Int32(1)) * Int32(2) + Int32(1)
            _stg_v4f32!(bb_hi, idx, (sbcx_c[c], sbcy_c[c], sbcz_c[c], sbhx_c[c]))
            _stg_v4f32!(bb_hi, idx + Int32(1), (sbhy_c[c], sbhz_c[c], 0.0f0, 0.0f0))
        end
    end
    return
end

# Single-pass 128-thread (4-warp) block-per-super-cluster outer search + in-SMEM bitonic sort.
# Writes sorted segments (n <= 1024) into scratch `cjw` via relaxed atomic offset `counts[CL_NE]`,
# storing (n, off) in (cntc[S], sciw[S]). Any rare super-cluster with n > 1024 sets sciw[S] = -1
# and is filled directly into `cjo` by `_scatter_cjw_to_cjo_kernel!`. Overflow (off + n > necap)
# skips global writes safely and is latched by `_scan_scio_1block_kernel!`.
function _search_sort_1pass_kernel!(cntc, sciw, cjw, counts, sc_col, col_sc_off,
                                    ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                    bcx, bcy, bcz, bhx, bhy, bhz,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                    bb_lo, bb_hi,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, rl2::T,
                                    necap::Int32, ::Val{PACKED}) where {T,PACKED}
    S = blockIdx().x
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5)
    lane = tid & Int32(31)

    @inbounds begin
        if S > counts[CL_NS] || counts[CL_ERR] != Int32(0)
            if tid == Int32(0) && S <= length(cntc)
                cntc[S] = Int32(0)
                sciw[S] = Int32(0)
            end
            return
        end
    end

    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz

    si_bb  = CuStaticSharedArray(NTuple{6,T}, CLUSTER)
    sh_s2  = CuStaticSharedArray(Int32, 512)
    sh_ent = CuStaticSharedArray(UInt32, 1024)
    sh_cnt = CuStaticSharedArray(Int32, 6) # [1] = ns2 / off, [2] = nent, [3..6] = warp counts

    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    sc_col_c = CUDA.Const(sc_col); col_sc_off_c = CUDA.Const(col_sc_off)

    ci0 = (S - Int32(1)) * Int32(CLUSTER)
    @inbounds begin
        if tid < Int32(CLUSTER)
            ci = ci0 + tid + Int32(1)
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(1))
                v2 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(2))
                si_bb[tid + Int32(1)] = (v1[1], v1[2], v1[3], v1[4], v2[1], v2[2])
            else
                si_bb[tid + Int32(1)] = (bcx_c[ci], bcy_c[ci], bcz_c[ci], bhx_c[ci], bhy_c[ci], bhz_c[ci])
            end
        end
        if tid < Int32(2)
            sh_cnt[tid + Int32(1)] = Int32(0)
        end
        c = sc_col_c[S]
        if PACKED
            sv1 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1))
            sv2 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(2))
            s1x = sv1[1]; s1y = sv1[2]; s1z = sv1[3]; h1x = sv1[4]; h1y = sv2[1]; h1z = sv2[2]
        else
            s1x = sbcx_c[S]; s1y = sbcy_c[S]; s1z = sbcz_c[S]
            h1x = sbhx_c[S]; h1y = sbhy_c[S]; h1z = sbhz_c[S]
        end
    end
    sync_threads()

    cx = c % ncx; cy = c ÷ ncx
    nxr = min(Int32(2) * mx + Int32(1), ncx)
    nyr = min(Int32(2) * my + Int32(1), ncy)
    ncol_s = nxr * nyr
    x0 = nxr == ncx ? Int32(0) : cx - mx
    y0 = nyr == ncy ? Int32(0) : cy - my
    lmask = (UInt32(1) << lane) - UInt32(1)

    # Phase 1: 4 warps collect surviving S2 super-clusters across all neighbor columns
    @inbounds begin
        k = wid
        while k < ncol_s
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            base = lo
            while base <= hi
                S2 = base + lane
                ok = (S2 <= hi) && (S2 >= S)
                if ok
                    if PACKED
                        sv1 = _ldg_v4f32(bb_hi, (S2 - Int32(1)) * Int32(2) + Int32(1))
                        sv2 = _ldg_v4f32(bb_hi, (S2 - Int32(1)) * Int32(2) + Int32(2))
                        ok = _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                                       sv1[1], sv1[2], sv1[3], sv1[4], sv2[1], sv2[2],
                                       hx, hy, hz, Lx, Ly, Lz) < rl2
                    else
                        ok = _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                                       sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                                       sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                                       hx, hy, hz, Lx, Ly, Lz) < rl2
                    end
                end
                bal = vote_ballot_sync(0xffffffff, ok)
                if bal != UInt32(0)
                    leader = Int32(trailing_zeros(bal))
                    pos0 = Int32(0)
                    if lane == leader
                        pos0 = _atomic_add_i32_blk!(pointer(sh_cnt, 1), Int32(count_ones(bal)))
                    end
                    pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                    if ok
                        pos = pos0 + Int32(count_ones(bal & lmask))
                        pos < Int32(512) && (sh_s2[pos + Int32(1)] = S2)
                    end
                end
                base += Int32(32)
            end
            k += Int32(4)
        end
    end
    sync_threads()

    @inbounds ns2 = sh_cnt[1]
    if ns2 == Int32(0)
        if tid == Int32(0)
            @inbounds begin
                cntc[S] = Int32(0)
                sciw[S] = Int32(0)
            end
        end
        return
    end

    # Phase 2: 128 threads = 16 cj groups x 8 ci lanes (100% SIMD, ci bbox in registers!)
    kk0 = tid & Int32(7)
    g = tid >> Int32(3)
    g_in_warp = g & Int32(3)
    ci = ci0 + kk0 + Int32(1)
    @inbounds ix, iy, iz, hix, hiy, hiz = si_bb[kk0 + Int32(1)]
    i_ok = !isnan(ix)

    # Fast path (ns2 <= 128 -> <= 256 cj/warp): sort sh_s2[1..ns2] in 1 warp (0 sync_threads),
    # then partition sorted S2 slices across 4 warps -> lock-free ordered sh_ent, ZERO 1024-sort!
    @inbounds if ns2 <= Int32(128)
        if wid == Int32(0) && ns2 > Int32(1)
            P = Int32(1)
            while P < ns2
                P <<= Int32(1)
            end
            k_p = lane + Int32(1)
            while k_p <= P
                k_p > ns2 && (sh_s2[k_p] = typemax(Int32))
                k_p += Int32(32)
            end
            sync_warp()
            halfP = P >> Int32(1)
            sz = Int32(2)
            while sz <= P
                st = sz >> Int32(1)
                while st > Int32(0)
                    idx = lane
                    while idx < halfP
                        k0 = (idx << Int32(1)) - (idx & (st - Int32(1)))
                        l0 = k0 + st
                        a = sh_s2[k0 + Int32(1)]
                        b = sh_s2[l0 + Int32(1)]
                        up = (k0 & sz) == Int32(0)
                        if (a > b) == up
                            sh_s2[k0 + Int32(1)] = b
                            sh_s2[l0 + Int32(1)] = a
                        end
                        idx += Int32(32)
                    end
                    sync_warp()
                    st >>= Int32(1)
                end
                sz <<= Int32(1)
            end
        end
        sync_threads()

        slice = (ns2 + Int32(3)) >> Int32(2)
        s_lo = wid * slice
        s_hi = min(ns2, s_lo + slice)
        w_off = wid << Int32(8)
        n_w = Int32(0)
        c_end = s_hi << Int32(3)
        base_c = s_lo << Int32(3)
        while base_c < c_end
            idx = base_c + g_in_warp
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = false
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(1))
                if i_ok && !isnan(v1[1]) && (cj >= ci)
                    v2 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(2))
                    hit = _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                    v1[1], v1[2], v1[3], v1[4], v2[1], v2[2],
                                    hx, hy, hz, Lx, Ly, Lz) < rl2
                end
            else
                jx = bcx_c[cj]
                if i_ok && !isnan(jx) && (cj >= ci)
                    hit = _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                    jx, bcy_c[cj], bcz_c[cj], bhx_c[cj], bhy_c[cj], bhz_c[cj],
                                    hx, hy, hz, Lx, Ly, Lz) < rl2
                end
            end
            bal = vote_ballot_sync(0xffffffff, hit)
            m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                if emit
                    pos = n_w + Int32(count_ones(ebal & lmask))
                    sh_ent[w_off + pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m
                end
                n_w += Int32(count_ones(ebal))
            end
            base_c += Int32(4)
        end
        lane == Int32(0) && (sh_cnt[Int32(3) + wid] = n_w)
        sync_threads()

        n0 = sh_cnt[3]; n1 = sh_cnt[4]; n2 = sh_cnt[5]; n3 = sh_cnt[6]
        n = n0 + n1 + n2 + n3
        if n == Int32(0)
            if tid == Int32(0)
                cntc[S] = Int32(0)
                sciw[S] = Int32(0)
            end
            return
        end
        if tid == Int32(0)
            off = _atomic_add_i32_dev!(pointer(counts, CL_NE), n)
            cntc[S] = n
            sciw[S] = off
            sh_cnt[1] = off
        end
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            my_pref = wid == Int32(0) ? Int32(0) :
                      wid == Int32(1) ? n0 :
                      wid == Int32(2) ? (n0 + n1) : (n0 + n1 + n2)
            k_w = lane + Int32(1)
            while k_w <= n_w
                cjw[off + my_pref + k_w] = sh_ent[w_off + k_w]
                k_w += Int32(32)
            end
        end
        return
    end

    @inbounds if ns2 <= Int32(512)
        total_cj = ns2 << Int32(3)
        idx = g
        while idx < total_cj
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = false
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(1))
                if i_ok && !isnan(v1[1]) && (cj >= ci)
                    v2 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(2))
                    hit = _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                    v1[1], v1[2], v1[3], v1[4], v2[1], v2[2],
                                    hx, hy, hz, Lx, Ly, Lz) < rl2
                end
            else
                jx = bcx_c[cj]
                if i_ok && !isnan(jx) && (cj >= ci)
                    hit = _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                    jx, bcy_c[cj], bcz_c[cj], bhx_c[cj], bhy_c[cj], bhz_c[cj],
                                    hx, hy, hz, Lx, Ly, Lz) < rl2
                end
            end
            bal = vote_ballot_sync(0xffffffff, hit)
            m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                leader = Int32(trailing_zeros(ebal))
                pos0 = Int32(0)
                if lane == leader
                    pos0 = _atomic_add_i32_blk!(pointer(sh_cnt, 2), Int32(count_ones(ebal)))
                end
                pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                if emit
                    pos = pos0 + Int32(count_ones(ebal & lmask))
                    pos < Int32(1024) && (sh_ent[pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                end
            end
            idx += Int32(16)
        end
    else
        # Extreme synthetic fallback (>512 surviving S2 super-clusters for one S)
        for k in Int32(0):(ncol_s - Int32(1))
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            for S2 in max(lo, S):hi
                if _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                             sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                             sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
                    if g < Int32(CLUSTER)
                        cj = (S2 - Int32(1)) * Int32(CLUSTER) + g + Int32(1)
                        jx = bcx_c[cj]
                        hit = i_ok && !isnan(jx) && (cj >= ci) &&
                              (_bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                         jx, bcy_c[cj], bcz_c[cj], bhx_c[cj], bhy_c[cj], bhz_c[cj],
                                         hx, hy, hz, Lx, Ly, Lz) < rl2)
                    else
                        cj = Int32(1); hit = false
                    end
                    bal = vote_ballot_sync(0xffffffff, hit)
                    m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
                    emit = (g < Int32(CLUSTER)) && (kk0 == Int32(0)) && (m != UInt32(0))
                    ebal = vote_ballot_sync(0xffffffff, emit)
                    if ebal != UInt32(0)
                        leader = Int32(trailing_zeros(ebal))
                        pos0 = Int32(0)
                        if lane == leader
                            pos0 = _atomic_add_i32_blk!(pointer(sh_cnt, 2), Int32(count_ones(ebal)))
                        end
                        pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                        if emit
                            pos = pos0 + Int32(count_ones(ebal & lmask))
                            pos < Int32(1024) && (sh_ent[pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                        end
                    end
                end
            end
        end
    end
    sync_threads()

    @inbounds n = sh_cnt[2]
    if n == Int32(0)
        if tid == Int32(0)
            @inbounds begin
                cntc[S] = Int32(0)
                sciw[S] = Int32(0)
            end
        end
        return
    end
    if n > Int32(1024)
        if tid == Int32(0)
            @inbounds begin
                cntc[S] = n
                sciw[S] = Int32(-1)
                counts[CL_UNSORTED] = Int32(1)
            end
        end
        return
    end

    # Phase 3: 100%-active in-SMEM bitonic sort + atomic claim into scratch `cjw`
    @inbounds begin
        if n > Int32(1)
            P = Int32(1)
            while P < n
                P <<= Int32(1)
            end
            k = tid + Int32(1)
            while k <= P
                k > n && (sh_ent[k] = typemax(UInt32))
                k += Int32(128)
            end
            sync_threads()
            halfP = P >> Int32(1)
            size = Int32(2)
            while size <= P
                stride = size >> Int32(1)
                while stride > Int32(0)
                    idx = tid
                    while idx < halfP
                        k0 = (idx << Int32(1)) - (idx & (stride - Int32(1)))
                        l0 = k0 + stride
                        a = sh_ent[k0 + Int32(1)]
                        b = sh_ent[l0 + Int32(1)]
                        up = (k0 & size) == Int32(0)
                        if (a > b) == up
                            sh_ent[k0 + Int32(1)] = b
                            sh_ent[l0 + Int32(1)] = a
                        end
                        idx += Int32(128)
                    end
                    sync_threads()
                    stride >>= Int32(1)
                end
                size <<= Int32(1)
            end
        end
        if tid == Int32(0)
            off = _atomic_add_i32_dev!(pointer(counts, CL_NE), n)
            cntc[S] = n
            sciw[S] = off
            sh_cnt[1] = off
        end
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            k = tid + Int32(1)
            while k <= n
                cjw[off + k] = sh_ent[k]
                k += Int32(128)
            end
        end
    end
    return
end

# Coalesced scatter-copy of sorted `cjw` segments into CSR `cjo` + zero `xido`.
# Handles any extreme synthetic block with `sciw[S] < 0` (`n > 1024`) via direct fill.
function _scatter_cjw_to_cjo_kernel!(cjo, xido, scio, sciw, cjw, counts, sc_col, col_sc_off,
                                     ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                     bcx, bcy, bcz, bhx, bhy, bhz,
                                     sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                     box::Union{NTuple{3,T},AbstractVector{T}}, rl2::T) where {T}
    S = blockIdx().x
    tid = threadIdx().x - Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds (S > counts_c[CL_NS] || counts_c[CL_ERR] != Int32(0)) && return
    scio_c = CUDA.Const(scio); sciw_c = CUDA.Const(sciw); cjw_c = CUDA.Const(cjw)
    @inbounds begin
        e0 = scio_c[S]
        n = scio_c[S + Int32(1)] - e0
        n == Int32(0) && return
        off = sciw_c[S]
        if off >= Int32(0)
            k = tid + Int32(1)
            while k <= n
                cjo[e0 + k] = cjw_c[off + k]
                xido[e0 + k] = Int32(0)
                k += Int32(128)
            end
            return
        end
    end
    # Rare fallback: n > 1024 for this super-cluster -> direct fill into cjo[e0+1..e0+n]
    lane = tid & Int32(31); kk0 = tid & Int32(7); g = tid >> Int32(3); g_in_warp = g & Int32(3)
    sh_pos = CuStaticSharedArray(Int32, 1)
    tid == Int32(0) && (@inbounds sh_pos[1] = Int32(0))
    sync_threads()
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    sc_col_c = CUDA.Const(sc_col); col_sc_off_c = CUDA.Const(col_sc_off)
    ci0 = (S - Int32(1)) * Int32(CLUSTER); ci = ci0 + kk0 + Int32(1)
    @inbounds begin
        ix = bcx_c[ci]; iy = bcy_c[ci]; iz = bcz_c[ci]
        hix = bhx_c[ci]; hiy = bhy_c[ci]; hiz = bhz_c[ci]
        i_ok = !isnan(ix)
        c = sc_col_c[S]
        s1x = sbcx_c[S]; s1y = sbcy_c[S]; s1z = sbcz_c[S]
        h1x = sbhx_c[S]; h1y = sbhy_c[S]; h1z = sbhz_c[S]
        cx = c % ncx; cy = c ÷ ncx
        nxr = min(Int32(2) * mx + Int32(1), ncx); nyr = min(Int32(2) * my + Int32(1), ncy)
        x0 = nxr == ncx ? Int32(0) : cx - mx; y0 = nyr == ncy ? Int32(0) : cy - my
        lmask = (UInt32(1) << lane) - UInt32(1)
        for k in Int32(0):(nxr * nyr - Int32(1))
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            for S2 in max(lo, S):hi
                if _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                             sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                             sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
                    if g < Int32(CLUSTER)
                        cj = (S2 - Int32(1)) * Int32(CLUSTER) + g + Int32(1)
                        jx = bcx_c[cj]
                        hit = i_ok && !isnan(jx) && (cj >= ci) &&
                              (_bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                                         jx, bcy_c[cj], bcz_c[cj], bhx_c[cj], bhy_c[cj], bhz_c[cj],
                                         hx, hy, hz, Lx, Ly, Lz) < rl2)
                    else
                        cj = Int32(1); hit = false
                    end
                    bal = vote_ballot_sync(0xffffffff, hit)
                    m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
                    emit = (g < Int32(CLUSTER)) && (kk0 == Int32(0)) && (m != UInt32(0))
                    ebal = vote_ballot_sync(0xffffffff, emit)
                    if ebal != UInt32(0)
                        leader = Int32(trailing_zeros(ebal))
                        pos0 = Int32(0)
                        if lane == leader
                            pos0 = _atomic_add_i32_blk!(pointer(sh_pos, 1), Int32(count_ones(ebal)))
                        end
                        pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                        if emit
                            pos = pos0 + Int32(count_ones(ebal & lmask))
                            cjo[e0 + pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m
                            xido[e0 + pos + Int32(1)] = Int32(0)
                        end
                    end
                end
            end
        end
    end
    return
end

# 1-block exclusive scan of `cntc[1..nsmax]` -> `scio[1..nsmax+1]` with capacity check + nx zero.
function _scan_scio_1block_kernel!(scio, cntc, counts, nx_buf, nsmax::Int32, necap::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    cntc_c = CUDA.Const(cntc)
    @inbounds begin
        ns_live = counts[CL_ERR] == Int32(0) ? counts[CL_NS] : Int32(0)
        if t == Int32(0)
            scio[1] = Int32(0)
            nx_buf[1] = Int32(0)
        end
        carry = Int32(0)
        ping = Int32(0)
        base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(2)) + Int32(1)
            a0 = i0 <= ns_live ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= ns_live ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= ns_live ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= ns_live ? cntc_c[i0 + Int32(3)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            x = p3
            for off in (1, 2, 4, 8, 16)
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= Int32(off) && (x += y)
            end
            ewarp = x - p3
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (1, 2, 4)
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= Int32(off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (scio[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (scio[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (scio[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (scio[i0 + Int32(4)] = pref + p3)
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(1024)
        end
        if t == Int32(0)
            counts[CL_NE] = carry
            if carry > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY
                counts[CL_REQ] = carry
            end
        end
    end
    return
end

# General fallback for NSmax > 16384: sets scio from scanned `incl` + capacity check + nx zero.
function _entry_offsets_from_sc_kernel!(scio, incl, counts, nx_buf, necap::Int32)
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    S > length(incl) && return
    @inbounds begin
        if S == Int32(1)
            scio[1] = Int32(0)
            nx_buf[1] = Int32(0)
        end
        scio[S + Int32(1)] = incl[S]
        if S == length(incl)
            ne = incl[S]
            counts[CL_NE] = ne
            if ne > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY
                counts[CL_REQ] = ne
            end
        end
    end
    return
end

# ---------- fast edge-parallel warp-aggregated exclusion mapping ----------

# Returns `i ∈ lo..hi` such that `exo_c[i] <= p < exo_c[i + 1]` (handles zero-degree gaps cleanly).
@inline function _find_csr_row(exo_c, p::Int32, lo::Int32, hi::Int32)
    l = lo; h = hi
    @inbounds while l < h
        mid = (l + h + Int32(1)) >> Int32(1)
        if exo_c[mid] <= p
            l = mid
        else
            h = mid - Int32(1)
        end
    end
    return l
end

@inline function _lookup_outer_entry(cjo, lo::Int32, hi::Int32, cj::Int32, k::Int32,
                                     same_S::Bool, sorted::Bool)
    @inbounds begin
        if sorted
            if same_S
                hi_loc = min(hi, lo + (cj & Int32(7)))
                for q in lo:hi_loc
                    ent = cjo[q]
                    v = ent >> Int32(9)
                    if v == UInt32(cj)
                        return (((ent >> k) & UInt32(1)) != UInt32(0)) ? q : Int32(-1)
                    elseif v > UInt32(cj)
                        return Int32(-1)
                    end
                end
                return Int32(-1)
            end
            l = lo; h = hi
            while l <= h
                mid = (l + h) >> Int32(1)
                ent = cjo[mid]
                v = ent >> Int32(9)
                if v < UInt32(cj)
                    l = mid + Int32(1)
                elseif v > UInt32(cj)
                    h = mid - Int32(1)
                else
                    return (((ent >> k) & UInt32(1)) != UInt32(0)) ? mid : Int32(-1)
                end
            end
            return Int32(-1)
        else
            for q in lo:hi
                ent = cjo[q]
                if (ent >> Int32(9)) == UInt32(cj) && ((ent >> k) & UInt32(1)) != UInt32(0)
                    return q
                end
            end
            return Int32(-1)
        end
    end
end

# Pass 1 (1 thread per CSR edge -> 100% load-balanced across all SMs even on solute+water!):
# Claims unique `xid` per excluded outer entry via relaxed CAS + 1 warp-aggregated counter add.
function _excl_pass1_edge_kernel!(xido, nx_buf, counts, exo, exj, slot_of, scio, cjo)
    M = Int32(length(exj))
    N = Int32(length(slot_of))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return

    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    warp_p1 = min(warp_p0 + Int32(31), M)
    p = warp_p0 + lane

    exo_c = CUDA.Const(exo); exj_c = CUDA.Const(exj)
    slot_c = CUDA.Const(slot_of); scio_c = CUDA.Const(scio); cjo_c = CUDA.Const(cjo)

    i_lo = lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1)
    i_hi = lane == Int32(1) ? _find_csr_row(exo_c, warp_p1, Int32(1), N) : Int32(1)
    i_lo = shfl_sync(0xffffffff, i_lo, Int32(1))
    i_hi = shfl_sync(0xffffffff, i_hi, Int32(2))

    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    e = Int32(-1)
    won = false
    @inbounds if p <= M
        i = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        j = exj_c[p]
        si = slot_c[i]; sj = slot_c[j]
        ci = si >> Int32(3); cj = sj >> Int32(3)
        if (ci < cj) | ((ci == cj) & ((si & Int32(7)) < (sj & Int32(7))))
            S = ci >> Int32(3); k = ci & Int32(7)
            lo = scio_c[S + Int32(1)] + Int32(1)
            hi = scio_c[S + Int32(2)]
            e = _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted)
            if e > Int32(0) && xido[e] == Int32(0)
                won = _atomic_cas_i32_dev!(pointer(xido, e), Int32(0), Int32(-1)) == Int32(0)
            end
        end
    end
    wbal = vote_ballot_sync(0xffffffff, won)
    if wbal != UInt32(0)
        leader = Int32(trailing_zeros(wbal))
        base_id = Int32(0)
        if lane == leader
            base_id = _atomic_add_i32_dev!(pointer(nx_buf, 1), Int32(count_ones(wbal)))
        end
        base_id = shfl_sync(0xffffffff, base_id, leader + Int32(1))
        if won
            id = base_id + Int32(count_ones(wbal & ((UInt32(1) << lane) - UInt32(1)))) + Int32(1)
            @inbounds xido[e] = id
        end
    end
    return
end

# Coalesced zeroing of ONLY the `8 * nx` allocated mask words (typically 5-15% of `nexcap`).
function _zero_allocated_masks_kernel!(masks, nx_buf, counts)
    @inbounds counts[CL_ERR] != Int32(0) && return
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds lim = nx_buf[1] * Int32(CLUSTER)
    idx <= lim && (@inbounds masks[idx] = UInt64(0))
    return
end

# Pass 2 (1 thread per CSR edge): sets mask bits via relaxed 64-bit atomic OR and collects
# scaled/out-of-list pairs via warp-aggregated atomic allocation on `CL_NP` / `CL_NLJ`.
function _excl_pass2_edge_kernel!(masks, xido, counts, pi, pj, pc, lji, ljj, ljs, ljin,
                                  exo, exj, exs, exlj, slot_of, scio, cjo,
                                  ::Val{HASLJ}, ::Val{DISP}, ::Val{COUL}) where {HASLJ,DISP,COUL}
    M = Int32(length(exj))
    N = Int32(length(slot_of))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return

    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    warp_p1 = min(warp_p0 + Int32(31), M)
    p = warp_p0 + lane

    exo_c = CUDA.Const(exo); exj_c = CUDA.Const(exj)
    exs_c = CUDA.Const(exs); exlj_c = CUDA.Const(exlj)
    slot_c = CUDA.Const(slot_of); scio_c = CUDA.Const(scio)
    cjo_c = CUDA.Const(cjo); xido_c = CUDA.Const(xido)

    i_lo = lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1)
    i_hi = lane == Int32(1) ? _find_csr_row(exo_c, warp_p1, Int32(1), N) : Int32(1)
    i_lo = shfl_sync(0xffffffff, i_lo, Int32(1))
    i_hi = shfl_sync(0xffffffff, i_hi, Int32(2))

    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    T = eltype(pc)
    need_coul = false; need_lj = false
    i = Int32(0); j = Int32(0); c_val = zero(T); lj_val = zero(T); lj_in_flag = UInt8(0)

    @inbounds if p <= M
        i = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        j = exj_c[p]
        si = slot_c[i]; sj = slot_c[j]
        ci = si >> Int32(3); cj = sj >> Int32(3)
        si_loc = si & Int32(7); sj_loc = sj & Int32(7)
        if (ci < cj) | ((ci == cj) & (si_loc < sj_loc))
            S = ci >> Int32(3); k = ci & Int32(7)
            lo = scio_c[S + Int32(1)] + Int32(1)
            hi = scio_c[S + Int32(2)]
            e = _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted)
            s = exs_c[p]
            if e > Int32(0)
                bit = UInt64(1) << (si_loc * Int32(8) + sj_loc)
                _atomic_or_u64_dev!(pointer(masks, (xido_c[e] - Int32(1)) * Int32(8) + k + Int32(1)), bit)
                if COUL && s != zero(T)
                    need_coul = true; c_val = s
                end
                if HASLJ
                    slj = exlj_c[p]
                    if slj != zero(T)
                        need_lj = true; lj_val = slj; lj_in_flag = UInt8(1)
                    end
                end
            else
                if COUL && s != one(T)
                    need_coul = true; c_val = s - one(T)
                end
                if HASLJ && DISP
                    slj = exlj_c[p]
                    if slj != one(T)
                        need_lj = true; lj_val = slj; lj_in_flag = UInt8(0)
                    end
                end
            end
        end
    end
    lmask = (UInt32(1) << lane) - UInt32(1)
    if COUL
        cbal = vote_ballot_sync(0xffffffff, need_coul)
        if cbal != UInt32(0)
            leader = Int32(trailing_zeros(cbal))
            base_n = Int32(0)
            if lane == leader
                base_n = _atomic_add_i32_dev!(pointer(counts, CL_NP), Int32(count_ones(cbal)))
            end
            base_n = shfl_sync(0xffffffff, base_n, leader + Int32(1))
            if need_coul
                idx = base_n + Int32(count_ones(cbal & lmask)) + Int32(1)
                @inbounds (pi[idx] = i; pj[idx] = j; pc[idx] = c_val)
            end
        end
    end
    if HASLJ
        lbal = vote_ballot_sync(0xffffffff, need_lj)
        if lbal != UInt32(0)
            leader = Int32(trailing_zeros(lbal))
            base_m = Int32(0)
            if lane == leader
                base_m = _atomic_add_i32_dev!(pointer(counts, CL_NLJ), Int32(count_ones(lbal)))
            end
            base_m = shfl_sync(0xffffffff, base_m, leader + Int32(1))
            if need_lj
                idx = base_m + Int32(count_ones(lbal & lmask)) + Int32(1)
                @inbounds (lji[idx] = i; ljj[idx] = j; ljs[idx] = lj_val; ljin[idx] = lj_in_flag)
            end
        end
    end
    return
end

# ---------- fast build_cjf (CUDA.Const + UInt16 m8f write) ----------

function _build_cjf_fast_kernel!(cjf, m8f, cjo, counts, xido, scio, bcx, bcy, bcz, bhx, bhy, bhz,
                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi,
                                 box::Union{NTuple{3,T},AbstractVector{T}}, rlist::T, safe_pad::T,
                                 ::Val{HASEX}, ::Val{PACKED}) where {T,HASEX,PACKED}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds (S > counts_c[CL_NS] || counts_c[CL_ERR] != Int32(0)) && return
    xido_c = CUDA.Const(xido); scio_c = CUDA.Const(scio)
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    @inbounds begin
        e0 = scio_c[S]; e1 = scio_c[S + Int32(1)]
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        if PACKED
            sv1 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1))
            sv2 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(2))
            cSx = sv1[1]; cSy = sv1[2]; cSz = sv1[3]; hSx = sv1[4]; hSy = sv2[1]; hSz = sv2[2]
        else
            cSx = sbcx_c[S]; cSy = sbcy_c[S]; cSz = sbcz_c[S]
            hSx = sbhx_c[S]; hSy = sbhy_c[S]; hSz = sbhz_c[S]
        end
        box_ok = (Lx <= T(40) * rlist) & (Ly <= T(40) * rlist) & (Lz <= T(40) * rlist) &
                 (hSx < T(0.35) * Lx) & (hSy < T(0.35) * Ly) & (hSz < T(0.35) * Lz)
        e = e0 + lane + Int32(1)
        while e <= e1
            ent = cjo[e]
            cj = ent >> Int32(9)
            c = Int32(cj) + Int32(1)
            m = unsafe_trunc(UInt16, ent & UInt32(0xff))
            hasx_bit = HASEX ? (xido_c[e] != Int32(0) ? UInt32(1) : UInt32(0)) : UInt32(0)
            if HASEX && hasx_bit != UInt32(0)
                cjo[e] = ent | (UInt32(1) << Int32(8))
            end
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (c - Int32(1)) * Int32(2) + Int32(1))
                v2 = _ldg_v4f32(bb_lo, (c - Int32(1)) * Int32(2) + Int32(2))
                bx = v1[1]; by = v1[2]; bz = v1[3]; hcx = v1[4]; hcy = v2[1]; hcz = v2[2]
            else
                bx = bcx_c[c]; by = bcy_c[c]; bz = bcz_c[c]
                hcx = bhx_c[c]; hcy = bhy_c[c]; hcz = bhz_c[c]
            end
            safe = box_ok &
                   (hcx < T(0.35) * Lx) & (hcy < T(0.35) * Ly) & (hcz < T(0.35) * Lz) &
                   (T(2) * (hSx + hcx) + safe_pad < Lx) &
                   (T(2) * (hSy + hcy) + safe_pad < Ly) &
                   (T(2) * (hSz + hcz) + safe_pad < Lz)
            sh = if safe
                ix = Int32(1) + _shift_of(cSx - bx, hx)
                iy = Int32(1) + _shift_of(cSy - by, hy)
                iz = Int32(1) + _shift_of(cSz - bz, hz)
                UInt32(ix + Int32(3) * iy + Int32(9) * iz)
            else
                UInt32(27)
            end
            cjf[e] = (cj << Int32(6)) | (sh << Int32(1)) | hasx_bit
            _store_u16_aligned!(m8f, e, m | (m << Int32(8)))
            e += Int32(32)
        end
    end
    return
end

# ---------- clean build! stage dispatchers (minimal hooks from List.jl) ----------

function _build_bin_and_cols!(L::ClusterPairList{T}, rx, ry, rz) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N)
    tb, bb = _launch1(L.nbin)
    if FAST_BUILD[]
        @cuda threads=tb blocks=bb _zero_bcnt_and_err_kernel!(L.bcnt, c)
        @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, g, L.ncx, L.ncy, L.nzb)
        incl = scan!(L.scan_bin, L.bcnt)
        @cuda threads=tb blocks=bb _exclusive_kernel!(L.cursor, incl, L.bcnt)
        @cuda threads=th blocks=bl _bin_scatter_fast_kernel!(L.border, L.cursor, L.bin)
        if L.ncol <= 1024
            @cuda threads=256 blocks=1 _cols_to_super_1block_kernel!(
                L.colstart, L.cnt, L.nsc, L.col_sc_off, L.sc_first, L.sc_n, L.sc_col,
                c, incl, Int32(L.ncol), L.nzb)
        else
            tc, bc = _launch1(L.ncol)
            @cuda threads=tc blocks=bc _cols_extract_from_bin_kernel!(L.colstart, L.cnt, L.nsc, incl, Int32(L.ncol), L.nzb)
            incl_sc = scan!(L.scan_col, L.nsc)
            @cuda threads=tc blocks=bc _super_offsets_kernel!(L.col_sc_off, incl_sc, c)
            @cuda threads=tc blocks=bc _super_meta_kernel!(L.sc_first, L.sc_n, L.sc_col, L.colstart, L.cnt, L.col_sc_off)
        end
        return nothing
    end
    # Reference fallback path (`FAST_BUILD[] == false`)
    @cuda threads=1 blocks=1 _fill_kernel!(view(c, CL_ERR:CL_ERR), Int32(0))
    @cuda threads=th blocks=bl _column_key_kernel!(L.bin, L.col, c, rx, ry, rz, g, L.ncx, L.ncy, L.nzb)
    kfill!(L.bcnt, Int32(0))
    @cuda threads=th blocks=bl _column_histogram_kernel!(L.bcnt, L.bin)
    incl = scan!(L.scan_bin, L.bcnt)
    @cuda threads=tb blocks=bb _exclusive_kernel!(L.cursor, incl, L.bcnt)
    @cuda threads=th blocks=bl _bin_scatter_kernel!(L.border, L.cursor, L.bin)
    kfill!(L.cnt, Int32(0))
    @cuda threads=th blocks=bl _column_histogram_kernel!(L.cnt, L.col)
    tc, bc = _launch1(L.ncol)
    incl = scan!(L.scan_col, L.cnt)
    @cuda threads=tc blocks=bc _exclusive_kernel!(L.colstart, incl, L.cnt)
    @cuda threads=tc blocks=bc _super_count_kernel!(L.nsc, L.cnt)
    incl = scan!(L.scan_col, L.nsc)
    @cuda threads=tc blocks=bc _super_offsets_kernel!(L.col_sc_off, incl, c)
    @cuda threads=tc blocks=bc _super_meta_kernel!(L.sc_first, L.sc_n, L.sc_col, L.colstart, L.cnt, L.col_sc_off)
    return nothing
end

function _build_search_excl_cjf!(L::ClusterPairList{T}, rx, ry, rz, exo, exj, exs, exlj,
                                 disp::Bool, coul::Bool, safe_pad::T) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N)
    rl2 = L.rlist^2
    if FAST_BUILD[] && FAST_SEARCH[]
        packed = (T === Float32)
        if packed
            nc = Int32(CLUSTER * L.NSmax)
            tp, bp = _launch1(nc)
            @cuda threads=tp blocks=bp _pack_bbox_f32_kernel!(L.bb_lo, L.bb_hi, c,
                                                              L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                                              L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                              nc, Int32(L.NSmax))
        else
            @cuda threads=1 blocks=1 _fill_kernel!(view(c, CL_NE:CL_NE), Int32(0))
        end
        bargs = (c, L.sc_col, L.col_sc_off, L.ncx, L.ncy, L.mx, L.my,
                 L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                 L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz)
        @cuda threads=128 blocks=L.NSmax _search_sort_1pass_kernel!(L.cntc, L.sciw, L.cjw, bargs...,
                                                                    L.bb_lo, L.bb_hi, g, rl2,
                                                                    Int32(L.necap), Val(packed))
        if L.NSmax <= 16384
            @cuda threads=256 blocks=1 _scan_scio_1block_kernel!(L.scio, L.cntc, c, L.cntS, Int32(L.NSmax), Int32(L.necap))
        else
            incl = scan!(L.scan_sc, L.cntc)
            t6, b6 = _launch1(L.NSmax)
            @cuda threads=t6 blocks=b6 _entry_offsets_from_sc_kernel!(L.scio, incl, c, L.cntS, Int32(L.necap))
        end
        @cuda threads=128 blocks=L.NSmax _scatter_cjw_to_cjo_kernel!(L.cjo, L.xido, L.scio, L.sciw, L.cjw,
                                                                     bargs..., g, rl2)
        hasex = exo !== nothing && L.npmax > 0 && length(exj) > 0
        if hasex
            haslj = exlj !== nothing
            exlj_arg = haslj ? exlj : exs
            M = length(exj)
            tx, bx = _launch1(M)
            tm, bm = _launch1(CLUSTER * L.nexcap)
            @cuda threads=tx blocks=bx _excl_pass1_edge_kernel!(L.xido, L.cntS, c,
                                                                exo, exj, L.slot_of, L.scio, L.cjo)
            @cuda threads=tm blocks=bm _zero_allocated_masks_kernel!(L.masks, L.cntS, c)
            @cuda threads=tx blocks=bx _excl_pass2_edge_kernel!(L.masks, L.xido, c, L.pi, L.pj, L.pc,
                                                                L.lji, L.ljj, L.ljs, L.ljin,
                                                                exo, exj, exs, exlj_arg,
                                                                L.slot_of, L.scio, L.cjo,
                                                                Val(haslj), Val(disp), Val(coul))
        end
        @cuda threads=128 blocks=cld(L.NSmax, 4) _build_cjf_fast_kernel!(L.cjf, L.m8f, L.cjo, c, L.xido, L.scio,
                                                                         L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                                                         L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                                         L.bb_lo, L.bb_hi,
                                                                         g, L.rlist, safe_pad, Val(hasex), Val(packed))
        L.prune_pending = true
        @cuda threads=th blocks=bl _copy3_kernel!(L.rx0, L.ry0, L.rz0, rx, ry, rz)
        return nothing
    end
    # Reference fallback path (`FAST_BUILD[] == false` or `FAST_SEARCH[] == false`)
    sargs = (c, L.sc_col, L.col_sc_off, L.ncx, L.ncy, L.mx, L.my, L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
             L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz, g, rl2)
    wblocks = cld(L.NSmax * Int(L.ncs), 4)
    kfill!(L.cntS, Int32(0))
    if FAST_SEARCH[]
        @cuda threads=128 blocks=wblocks _search_warp_kernel_fast!(L.cntS, L.cntS, L.cjo, L.ncs, sargs..., Val(false))
        incl = scan!(L.scan_scs, L.cntS)
        t6, b6 = _launch1(L.NSmax)
        @cuda threads=t6 blocks=b6 _entry_offsets_kernel!(L.scio, incl, c, Int32(L.necap), L.ncs)
        @cuda threads=128 blocks=wblocks _search_warp_kernel_fast!(L.cntS, incl, L.cjo, L.ncs, sargs..., Val(true))
    else
        @cuda threads=128 blocks=wblocks _search_warp_kernel!(L.cntS, L.cntS, L.cjo, L.ncs, sargs..., Val(false))
        incl = scan!(L.scan_scs, L.cntS)
        t6, b6 = _launch1(L.NSmax)
        @cuda threads=t6 blocks=b6 _entry_offsets_kernel!(L.scio, incl, c, Int32(L.necap), L.ncs)
        @cuda threads=128 blocks=wblocks _search_warp_kernel!(L.cntS, incl, L.cjo, L.ncs, sargs..., Val(true))
    end
    @cuda threads=256 blocks=L.NSmax _sort_entries_kernel!(L.cjo, L.scio, c)
    te, be = _launch1(L.necap)
    if exo !== nothing && L.npmax > 0
        kfill!(L.flag, Int32(0)); kfill!(L.masks, UInt64(0))
        haslj = exlj !== nothing
        exlj_arg = haslj ? exlj : exs
        @cuda threads=th blocks=bl _exclusion_kernel!(L.flag, L.masks, L.xido, c, L.pi, L.pj, L.pc,
                                                      L.lji, L.ljj, L.ljs, L.ljin,
                                                      exo, exj, exs, exlj_arg,
                                                      L.slot_of, L.scio, L.cjo,
                                                      Val(1), Val(haslj), Val(disp), Val(coul))
        kcopy!(L.xido, scan!(L.scan_e, L.flag))
        @cuda threads=te blocks=be _flag_entries_kernel!(L.cjo, L.flag, L.xido, c)
        @cuda threads=th blocks=bl _exclusion_kernel!(L.flag, L.masks, L.xido, c, L.pi, L.pj, L.pc,
                                                      L.lji, L.ljj, L.ljs, L.ljin,
                                                      exo, exj, exs, exlj_arg,
                                                      L.slot_of, L.scio, L.cjo,
                                                      Val(2), Val(haslj), Val(disp), Val(coul))
    else
        kfill!(L.xido, Int32(0))
    end
    @cuda threads=128 blocks=cld(L.NSmax, 4) _build_cjf_kernel!(L.cjf, L.m8f, c, L.cjo, L.scio,
                                                                L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                                                L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                                g, L.rlist, safe_pad)
    L.prune_pending = true
    kcopy!(L.rx0, rx); kcopy!(L.ry0, ry); kcopy!(L.rz0, rz)
    return nothing
end
