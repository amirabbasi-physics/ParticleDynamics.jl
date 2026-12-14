# Slot Coordinate/Static Packing and Force Scatter Kernels
# (Fixed32ForceMatrix & Fixed64ForceMatrix live in FixedForceAccum.jl)

# ---------- slot coordinate & static parameter packing ----------

@inline function _wrap_to_cluster_f32(x::Tr, y::Tr, z::Tr, fcx::Float32, fcy::Float32, fcz::Float32,
                                      box, ::Val{TRI}) where {Tr<:AbstractFloat,TRI}
    if TRI
        b = Definitions.triclinic_box_from_geom(box, Tr)
        fx, fy, fz = Definitions.cart_to_frac(b, x, y, z)
        kx = round(fx - Tr(fcx)); ky = round(fy - Tr(fcy)); kz = round(fz - Tr(fcz))
        xw = muladd(-kz, b.cx, muladd(-ky, b.bx, muladd(-kx, b.ax, x)))
        yw = muladd(-kz, b.cy, muladd(-ky, b.by, y))
        zw = muladd(-kz, b.cz, z)
        return Float32(xw), Float32(yw), Float32(zw)
    else
        Lx, Ly, Lz = _box_lengths_T(Tr, box)
        kx = round((x - Tr(fcx) * Lx) * inv(Lx))
        ky = round((y - Tr(fcy) * Ly) * inv(Ly))
        kz = round((z - Tr(fcz) * Lz) * inv(Lz))
        return Float32(muladd(-kx, Lx, x)), Float32(muladd(-ky, Ly, y)), Float32(muladd(-kz, Lz, z))
    end
end

@inline function _pack_posq_f32_body!(s::Int32, n_live::Int32, posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                      box, ::Val{CHARGED}, ::Val{TRI}) where {CHARGED,TRI}
    s > n_live && return
    perm = CUDA.Const(perm)
    bcx_f = CUDA.Const(bcx_f); bcy_f = CUDA.Const(bcy_f); bcz_f = CUDA.Const(bcz_f)
    rx = CUDA.Const(rx); ry = CUDA.Const(ry); rz = CUDA.Const(rz)
    CHARGED && (q = CUDA.Const(q))
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
        else
            c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
            xw, yw, zw = _wrap_to_cluster_f32(rx[i], ry[i], rz[i],
                                              Float32(bcx_f[c]), Float32(bcy_f[c]), Float32(bcz_f[c]),
                                              box, Val(TRI))
            _stg_v4f32!(posq, s, (xw, yw, zw, CHARGED ? Float32(q[i]) : 0.0f0))
        end
    end
    return
end

# Fast coordinates-only pack into packed `NTuple{4,Float32}` `posq` for non-build steps.
# Co-scales cluster reference centers with the current device box (NPT-safe, ortho/triclinic,
# F32 or mixed F64 coords) and pads empty slots with NaN so `r² < rc²` naturally skips padding.
function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box,
                                vc::Val{CHARGED}) where {CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    _pack_posq_f32_body!(s, unsafe_trunc(Int32, length(perm)), posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box, vc, Val(false))
    return
end

function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box,
                                counts, vc::Val{CHARGED}) where {CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _pack_posq_f32_body!(s, n_live, posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box, vc, Val(false))
    return
end

function _pack_posq_f32_kernel!(posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box,
                                counts, vc::Val{CHARGED}, vt::Val{TRI}) where {CHARGED,TRI}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _pack_posq_f32_body!(s, n_live, posq, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q, box, vc, vt)
    return
end

# Fused `posq` pack + per-4-atom (`J_4`/`C_4`) tight AABB update + `cntc` zeroing (3-launch prune).
function _pack_posq_aabb_f32_kernel!(posq, bb_lo, bb_hi, cntc, bcx_f, bcy_f, bcz_f, perm, rx, ry, rz, q,
                                     box, counts, nsmax::Int32,
                                     ::Val{CHARGED}, ::Val{TRI}) where {CHARGED,TRI}
    g = (blockIdx().x - Int32(1)) * blockDim().x + (threadIdx().x - Int32(1))
    @inbounds g < nsmax && (cntc[g + Int32(1)] = Int32(0))
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    (g - lane) >= n_live && return
    s = g + Int32(1)
    sub = lane & Int32(3); grp = lane & ~Int32(3)
    perm_c = CUDA.Const(perm)
    bcx_c = CUDA.Const(bcx_f); bcy_c = CUDA.Const(bcy_f); bcz_c = CUDA.Const(bcz_f)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    CHARGED && (q = CUDA.Const(q))
    px = NaN32; py = NaN32; pz = NaN32
    @inbounds if s <= n_live
        i = perm_c[s]
        if i == Int32(0)
            _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
        else
            c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
            px, py, pz = _wrap_to_cluster_f32(rx_c[i], ry_c[i], rz_c[i],
                                              Float32(bcx_c[c]), Float32(bcy_c[c]), Float32(bcz_c[c]),
                                              box, Val(TRI))
            _stg_v4f32!(posq, s, (px, py, pz, CHARGED ? Float32(q[i]) : 0.0f0))
        end
    end
    live = !isnan(px)
    lx = live ? px : Inf32; ux = live ? px : -Inf32
    ly = live ? py : Inf32; uy = live ? py : -Inf32
    lz = live ? pz : Inf32; uz = live ? pz : -Inf32
    for off in (UInt32(1), UInt32(2))
        lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off)); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
        ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off)); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
        lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off)); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
    end
    hbits = (vote_ballot_sync(0xffffffff, live) >> grp) & UInt32(0xf)
    @inbounds if g < n_live && sub == Int32(0)
        h = (g >> Int32(2)) + Int32(1)
        if hbits == UInt32(0)
            _stg_v4f32!(bb_lo, h, (NaN32, NaN32, NaN32, NaN32))
            _stg_v4f32!(bb_hi, h, (NaN32, NaN32, NaN32, NaN32))
        else
            _stg_v4f32!(bb_lo, h, (lx, ly, lz, 0.0f0))
            _stg_v4f32!(bb_hi, h, (ux, uy, uz, 0.0f0))
        end
    end
    return
end

# Coordinates-only pack for Float64 / non-F32-shift steps (capped to live super-clusters).
function _pack_coords_only_kernel!(xs, ys, zs, qs, perm, rx, ry, rz, q, box,
                                   counts, ::Val{CHARGED}) where {CHARGED}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    s > n_live && return
    T = eltype(xs); Tr = eltype(rx)
    tri = _is_triclinic_box(box)
    Lx, Ly, Lz = _box_lengths_T(Tr, box)
    perm = CUDA.Const(perm)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            qs[s] = zero(T)
        else
            if tri
                bt = Definitions.triclinic_box_from_geom(box, Tr)
                xw, yw, zw = Definitions.triclinic_wrap(bt, rx[i], ry[i], rz[i])
                xs[s] = T(xw); ys[s] = T(yw); zs[s] = T(zw)
            else
                xs[s] = T(force_coordinate(rx[i], Lx))
                ys[s] = T(force_coordinate(ry[i], Ly))
                zs[s] = T(force_coordinate(rz[i], Lz))
            end
            qs[s] = CHARGED ? T(q[i]) : zero(T)
        end
    end
    return
end

# Active-LJ-compacted slot packing kernels: map raw atom types `1..ntypes` through `typ_map`
# (`0` for zero-LJ/padding, `1..n_act` for deduplicated active LJ types) into `ts` (and `ts8`).
@inline function _pack_static_compact_body!(qs, ts, ts8, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                                            ::Val{CHARGED}, ::Val{SEP}, ::Val{MIX}, ::Val{DISPTAB},
                                            ::Val{MASK_ZLJ}, ::Val{WRITE_QS}, ::Val{WRITE_TS8}) where {CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_QS,WRITE_TS8}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    s > n_live && return
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map); typ = CUDA.Const(typ)
    T = eltype(qs)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            WRITE_QS && (qs[s] = zero(T))
            t_out = MASK_ZLJ ? Int32(0) : Int32(1)
            ts[s] = t_out
            WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            ty = typ[i]
            WRITE_QS && (qs[s] = CHARGED ? T(q[i]) : zero(T))
            t_out = MASK_ZLJ ? typ_map[ty] : ty
            ts[s] = t_out
            WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
            if SEP
                s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
            elseif DISPTAB
                s6s[s] = s6t[ty]
            elseif MIX
                s6s[s] = s6t[i]
            end
        end
    end
    return
end

function _pack_static_compact_kernel!(qs, ts, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                                      vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX}, vd::Val{DISPTAB},
                                      vz::Val{MASK_ZLJ}, wq::Val{WRITE_QS}) where {CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_QS}
    _pack_static_compact_body!(qs, ts, ts, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                               vc, vs, vm, vd, vz, wq, Val(false))
    return
end

function _pack_static_compact_kernel!(qs, ts, ts8, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                                      vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX}, vd::Val{DISPTAB},
                                      vz::Val{MASK_ZLJ}, wq::Val{WRITE_QS}, w8::Val{WRITE_TS8}) where {CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_QS,WRITE_TS8}
    _pack_static_compact_body!(qs, ts, ts8, s6s, s12s, perm, q, typ, s6t, s12t, typ_map, counts,
                               vc, vs, vm, vd, vz, wq, w8)
    return
end

function _pack_lj_compact_kernel!(xs, ys, zs, posq, bcx_f, bcy_f, bcz_f, qs, ts, ts8, s6s, s12s, perm, rx, ry, rz,
                                  q, typ, s6t, s12t, typ_map, box, counts,
                                  ::Val{CHARGED}, ::Val{SEP}, ::Val{BUILD}, ::Val{MIX}, ::Val{DISPTAB},
                                  ::Val{F32S}, ::Val{MASK_ZLJ}, ::Val{WRITE_TS8}, ::Val{TRI}) where {CHARGED,SEP,BUILD,MIX,DISPTAB,F32S,MASK_ZLJ,WRITE_TS8,TRI}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    s > n_live && return
    T = eltype(xs); Tr = eltype(rx)
    Lx, Ly, Lz = _box_lengths_T(Tr, box)
    perm = CUDA.Const(perm); typ_map = CUDA.Const(typ_map); typ = CUDA.Const(typ)
    @inbounds begin
        i = perm[s]
        if i == Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            F32S && !BUILD && _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
            qs[s] = zero(T)
            t_out = MASK_ZLJ ? Int32(0) : Int32(1)
            ts[s] = t_out
            WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
            if SEP || MIX || DISPTAB
                s6s[s] = zero(T); s12s[s] = zero(T)
            end
        else
            x = rx[i]; y = ry[i]; z = rz[i]
            if TRI
                bt = Definitions.triclinic_box_from_geom(box, Tr)
                xw, yw, zw = Definitions.triclinic_wrap(bt, x, y, z)
                xs[s] = T(xw); ys[s] = T(yw); zs[s] = T(zw)
            elseif BUILD
                xs[s] = T(_build_wrap(x, Lx)); ys[s] = T(_build_wrap(y, Ly)); zs[s] = T(_build_wrap(z, Lz))
            else
                xs[s] = T(force_coordinate(x, Lx)); ys[s] = T(force_coordinate(y, Ly)); zs[s] = T(force_coordinate(z, Lz))
            end
            qi = CHARGED ? T(q[i]) : zero(T)
            if F32S && !BUILD
                c = ((s - Int32(1)) >> Int32(3)) + Int32(1)
                pw_x, pw_y, pw_z = _wrap_to_cluster_f32(x, y, z, Float32(bcx_f[c]), Float32(bcy_f[c]), Float32(bcz_f[c]), box, Val(TRI))
                _stg_v4f32!(posq, s, (pw_x, pw_y, pw_z, Float32(qi)))
            end
            ty = typ[i]
            qs[s] = qi
            t_out = MASK_ZLJ ? typ_map[ty] : ty
            ts[s] = t_out
            WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
            if SEP
                s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
            elseif DISPTAB
                s6s[s] = s6t[ty]
            elseif MIX
                s6s[s] = s6t[i]
            end
        end
    end
    return
end

# ---------- slot force/energy/virial scatter & zeroing ----------

# Slot buffers → storage order (overwriting or adding to the force slot), self energy, and
# zeroing of occupied slot buffers for the next evaluation. Capped to `counts[CL_NS] * SUPER`
# and skips `i == 0` padding slots (pair kernels never accumulate into padding or dead slots).
@inline function _scatter_body!(s::Int32, n_live::Int32, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q,
                                halfCself::T, ::Val{E}, ::Val{CHARGED}, ::Val{ADD},
                                s6s, halfdself::T, ::Val{DISP},
                                err_state=nothing, err_sec::Int64=Int64(0)) where {T,E,CHARGED,ADD,DISP}
    s > n_live && return
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Tf_out = eltype(fx)
    @inbounds begin
        i = perm[s]
        i == Int32(0) && return
        stage1 = _fixed32_stage1_error(fc)
        stage2 = false
        if _fixed64_error(fc)
            fxs = Tf_out(NaN); fys = Tf_out(NaN); fzs = Tf_out(NaN)
        elseif stage1
            fxs = zero(Tf_out); fys = zero(Tf_out); fzs = zero(Tf_out)
        else
            fxs, fys, fzs, stage2 = _read_fc_slot(fc, s, Tf_out)
        end
        _zero_force_slot!(fc, s)
        if stage2
            _latch_fixed32_overflow!(fc)
        end
        if err_state !== nothing && (stage1 || stage2)
            _latch_err_state!(err_state, fc.counts, err_sec)
        end
        if !stage1
            if ADD
                fx[i] += fxs; fy[i] += fys; fz[i] += fzs
            else
                fx[i] = fxs; fy[i] = fys; fz[i] = fzs
            end
        end
        if E
            ei = Ec[s]
            if CHARGED
                qi = q[i]
                ei -= halfCself * qi * qi
            end
            if DISP   # the mesh's dispersion self-interaction −½ Φ₆(0) s6ᵢ² is removed here
                s6i = s6s[s]
                ei += T(halfdself) * s6i * s6i
            end
            Epot[i] = ADD ? Epot[i] + ei : ei
            Ec[s] = zero(T)
            for k in 1:6
                V[i, k] = Vc[s, k]
                Vc[s, k] = zero(T)
            end
        end
    end
    return
end

function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ve::Val{E}, vc::Val{CHARGED}, va::Val{ADD},
                          s6s, halfdself::T, vd::Val{DISP}) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _scatter_limit(fc, unsafe_trunc(Int32, length(perm)))
    _scatter_body!(s, n_live, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself, ve, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ve::Val{E}, vc::Val{CHARGED}, va::Val{ADD},
                          s6s, halfdself::T, vd::Val{DISP}, counts) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _scatter_body!(s, n_live, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself, ve, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_kernel!(fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself::T,
                          ve::Val{E}, vc::Val{CHARGED}, va::Val{ADD},
                          s6s, halfdself::T, vd::Val{DISP}, counts, err_state, err_sec::Int64) where {T,E,CHARGED,ADD,DISP}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _scatter_body!(s, n_live, fx, fy, fz, Epot, V, fc, Ec, Vc, perm, q, halfCself, ve, vc, va, s6s, halfdself, vd, err_state, err_sec)
    return
end

@inline function _scatter_scalar_body!(n_live::Int32, fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                       ::Val{CHARGED}, ::Val{ADD},
                                       s6s, halfdself::T, ::Val{DISP},
                                       err_state=nothing, err_sec::Int64=Int64(0)) where {T,CHARGED,ADD,DISP}
    blk_base = (blockIdx().x - Int32(1)) * blockDim().x
    blk_base >= n_live && return
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    s = blk_base + threadIdx().x
    perm = CUDA.Const(perm)
    CHARGED && (q = CUDA.Const(q))
    DISP && (s6s = CUDA.Const(s6s))
    Tf_out = eltype(fx)
    self_acc = 0.0
    @inbounds if s <= n_live
        i = perm[s]
        if i != Int32(0)
            stage1 = _fixed32_stage1_error(fc)
            stage2 = false
            if _fixed64_error(fc)
                fxs = Tf_out(NaN); fys = Tf_out(NaN); fzs = Tf_out(NaN)
            elseif stage1
                fxs = zero(Tf_out); fys = zero(Tf_out); fzs = zero(Tf_out)
            else
                fxs, fys, fzs, stage2 = _read_fc_slot(fc, s, Tf_out)
            end
            _zero_force_slot!(fc, s)
            if stage2
                _latch_fixed32_overflow!(fc)
            end
            if err_state !== nothing && (stage1 || stage2)
                _latch_err_state!(err_state, fc.counts, err_sec)
            end
            if !stage1
                if ADD
                    fx[i] += fxs; fy[i] += fys; fz[i] += fzs
                else
                    fx[i] = fxs; fy[i] = fys; fz[i] = fzs
                end
            end
            if CHARGED
                qi = Float64(q[i])
                self_acc -= Float64(halfCself) * qi * qi
            end
            if DISP
                s6i = Float64(s6s[s])
                self_acc += Float64(halfdself) * s6i * s6i
            end
        end
    end
    if CHARGED || DISP
        s64 = _warp_sum_f64(self_acc)
        lane == Int32(0) && s64 != 0.0 && (Definitions.@red E_scalar[1] += s64)
    end
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 vc::Val{CHARGED}, va::Val{ADD},
                                 s6s, halfdself::T, vd::Val{DISP}) where {T,CHARGED,ADD,DISP}
    n_live = _scatter_limit(fc, unsafe_trunc(Int32, length(perm)))
    _scatter_scalar_body!(n_live, fx, fy, fz, E_scalar, fc, perm, q, halfCself, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 vc::Val{CHARGED}, va::Val{ADD},
                                 s6s, halfdself::T, vd::Val{DISP}, counts) where {T,CHARGED,ADD,DISP}
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _scatter_scalar_body!(n_live, fx, fy, fz, E_scalar, fc, perm, q, halfCself, vc, va, s6s, halfdself, vd)
    return
end

function _scatter_scalar_kernel!(fx, fy, fz, E_scalar, fc, perm, q, halfCself::T,
                                 vc::Val{CHARGED}, va::Val{ADD},
                                 s6s, halfdself::T, vd::Val{DISP}, counts, err_state, err_sec::Int64) where {T,CHARGED,ADD,DISP}
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    _scatter_scalar_body!(n_live, fx, fy, fz, E_scalar, fc, perm, q, halfCself, vc, va, s6s, halfdself, vd, err_state, err_sec)
    return
end

# ---------- dynamic per-step weight repacking (q(t), s6(t)) & [Σw, Σw²] reduction ----------

function _zero_bg2_kernel!(buf)
    @inbounds (buf[1] = zero(eltype(buf)); buf[2] = zero(eltype(buf)))
    return
end

function _repack_weights_kernel!(posq, qs, s6s, perm, q, s6, q_bg_buf, s6_bg_buf, counts,
                                 ::Val{UPD_Q}, ::Val{UPD_S6}, ::Val{HAS_POSQ},
                                 ::Val{DO_QBG}, ::Val{DO_S6BG}) where {UPD_Q,UPD_S6,HAS_POSQ,DO_QBG,DO_S6BG}
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    T = eltype(qs)
    perm_c = CUDA.Const(perm); UPD_Q && (q = CUDA.Const(q)); UPD_S6 && (s6 = CUDA.Const(s6))
    sq = 0.0; sq2 = 0.0; sd = 0.0; sd2 = 0.0
    @inbounds if s <= n_live
        i = perm_c[s]
        if i == Int32(0)
            if UPD_Q
                qs[s] = zero(T)
                HAS_POSQ && unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, pointer(posq)), 0.0f0, (s - Int32(1)) * Int32(4) + Int32(4))
            end
            UPD_S6 && (s6s[s] = zero(T))
        else
            if UPD_Q
                qi = T(q[i]); qs[s] = qi
                HAS_POSQ && unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, pointer(posq)), Float32(qi), (s - Int32(1)) * Int32(4) + Int32(4))
                if DO_QBG; qd = Float64(qi); sq = qd; sq2 = qd * qd; end
            end
            if UPD_S6
                di = T(s6[i]); s6s[s] = di
                if DO_S6BG; dd = Float64(di); sd = dd; sd2 = dd * dd; end
            end
        end
    end
    if DO_QBG
        s1 = _warp_sum_f64(sq); s2 = _warp_sum_f64(sq2)
        if lane == Int32(0)
            Tq = eltype(q_bg_buf)
            s1 != 0.0 && (Definitions.@red q_bg_buf[1] += Tq(s1))
            s2 != 0.0 && (Definitions.@red q_bg_buf[2] += Tq(s2))
        end
    end
    if DO_S6BG
        d1 = _warp_sum_f64(sd); d2 = _warp_sum_f64(sd2)
        if lane == Int32(0)
            Td = eltype(s6_bg_buf)
            d1 != 0.0 && (Definitions.@red s6_bg_buf[1] += Td(d1))
            d2 != 0.0 && (Definitions.@red s6_bg_buf[2] += Td(d2))
        end
    end
    return
end

"""
    repack_weights!(eng, q=nothing, s6=nothing; update_q=true, update_s6=false,
                    q_bg_buf=nothing, s6_bg_buf=nothing)

In-place CUDA-graph-safe update of cluster-slot charges (`L.qs` and `L.posq[s][4]`) and/or
dispersion weights (`L.s6`) from storage-ordered device vectors `q` / `s6` after dynamic per-step
weight changes (`q(t)`, `s6(t)`). When `q_bg_buf` or `s6_bg_buf` (2-element device vectors) are
provided, computes `[∑ w_i, ∑ w_i²]` in Float64 precision inside the same pass.
"""
function repack_weights!(eng, q=nothing, s6=nothing;
                         update_q::Bool=true, update_s6::Bool=false,
                         q_bg_buf=nothing, s6_bg_buf=nothing)
    L = eng.list
    L.nslot > 0 || return nothing
    upd_q = update_q && q !== nothing
    upd_s6 = update_s6 && s6 !== nothing
    (upd_q || upd_s6) || return nothing
    do_qbg = upd_q && q_bg_buf !== nothing
    do_s6bg = upd_s6 && s6_bg_buf !== nothing
    do_qbg && (@cuda threads=1 blocks=1 _zero_bg2_kernel!(q_bg_buf))
    do_s6bg && (@cuda threads=1 blocks=1 _zero_bg2_kernel!(s6_bg_buf))
    has_posq = (eltype(L.qs) === Float32) && (length(L.posq) == L.nslot)
    th, bl = _launch1(L.nslot)
    q_arg = upd_q ? q : L.qs
    s6_arg = upd_s6 ? s6 : L.s6
    qbg_arg = do_qbg ? q_bg_buf : L.dummy
    s6bg_arg = do_s6bg ? s6_bg_buf : L.dummy
    @cuda threads=th blocks=bl _repack_weights_kernel!(
        L.posq, L.qs, L.s6, L.perm, q_arg, s6_arg, qbg_arg, s6bg_arg, L.counts,
        Val(upd_q), Val(upd_s6), Val(has_posq), Val(do_qbg), Val(do_s6bg))
    return nothing
end
