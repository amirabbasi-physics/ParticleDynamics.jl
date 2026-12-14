# Included in ParticleDynamics.DeviceEngine. Device Monte Carlo barostat kernels:
# deterministic atomic-free Float64 energy reductions, state & working-list save/restore,
# Philox volume proposals, and Float64 Metropolis decision + OpenMM adaptive dV_max tuning.

# Feature-detected adapter for Stream 1's E_SCALAR (`Val(:scalar)` + `eng.E_scalar`).
@inline _mc_use_scalar_energy(eng) = hasproperty(eng, :E_scalar)
@inline _mc_is_bonded_feature(f) = f isa Union{BondFeature,BondedTermsFeature}
@inline _mc_is_other_energy_feature(f) = !(f isa Union{
    UnwrapFeature,MassFeature,BondExclusionFeature,CollisionFeature,COMRemoverFeature,
    RigidWaterFeature,ConstraintClustersFeature,OUFeature,BondFeature,BondedTermsFeature} ||
    _is_aux_dof_feature(f) || (f isa ExternalPotentialFeature && f.capturable && _ext_volume_invariant(f.pot)))
@inline _mc_has_bonded_energy(run) = any(
    f -> !(f isa Union{UnwrapFeature,MassFeature,BondExclusionFeature,CollisionFeature,COMRemoverFeature,
                       RigidWaterFeature,ConstraintClustersFeature,OUFeature} ||
           _is_aux_dof_feature(f) || (f isa ExternalPotentialFeature && f.capturable && _ext_volume_invariant(f.pot))),
    run.features)

# Host-side capture-time molecule id map built from `bar`'s rigid scaling groups.
# Returns `nothing` immediately in O(1) for atomic scaling (`scale === :atoms`) or
# monatomic-only systems where no multi-atom rigid groups exist.
function _mc_mol_ids(bar::DeviceMonteCarloBarostat, N::Int)
    (bar.waters === nothing && length(bar.mol_off) <= 1 && length(bar.lmol_atom_off) <= 1) && return nothing
    mol_of = zeros(Int32, N)
    nid = Int32(0)
    if bar.waters !== nothing
        @inbounds for (o, h1, h2) in Array(bar.waters[1])
            nid += Int32(1)
            mol_of[Int(o)] = nid; mol_of[Int(h1)] = nid; mol_of[Int(h2)] = nid
        end
    end
    if length(bar.mol_off) > 1
        off = Array(bar.mol_off); at = Array(bar.mol_atoms)
        @inbounds for m in 1:(length(off) - 1)
            nid += Int32(1)
            for k in Int(off[m]):(Int(off[m + 1]) - 1)
                mol_of[Int(at[k])] = nid
            end
        end
    end
    if length(bar.lmol_atom_off) > 1
        loff = Array(bar.lmol_atom_off); lat = Array(bar.lmol_atoms)
        @inbounds for m in 1:(length(loff) - 1)
            nid += Int32(1)
            for k in Int(loff[m]):(Int(loff[m + 1]) - 1)
                mol_of[Int(lat[k])] = nid
            end
        end
    end
    if !isempty(bar.free_idx)
        @inbounds for a in Array(bar.free_idx)
            nid += Int32(1)
            mol_of[Int(a)] = nid
        end
    end
    return mol_of
end

# Exact check: under rigid molecular COM scaling (`scale === :molecules`), every intramolecular
# bonded term has strictly invariant internal distances (ΔU_bonded ≡ 0), so MC steps & trials
# can compute forces only (`energy=false`) and skip virial_bonded zeroing/atomics + Epot reductions.
function _mc_bonded_invariant(run, bar::DeviceMonteCarloBarostat; mol_of=nothing)
    any(_mc_is_bonded_feature, run.features) || return false
    any(_mc_is_other_energy_feature, run.features) && return false
    mo = mol_of === nothing ? _mc_mol_ids(bar, length(run.r[1])) : mol_of
    mo === nothing && return false
    for f in run.features
        if f isa BondFeature
            (f.tag === nothing && f.slot_of === nothing) || return false
            bidx = Array(f.bonds.index); bflat = Array(f.bonds.flat); bcnt = Array(f.bonds.counts)
            @inbounds for i in eachindex(bcnt)
                mi = mo[i]
                off = Int(bidx[i])
                for c in 1:Int(bcnt[i])
                    j = Int(bflat[off + c])
                    (mi != Int32(0) && mo[j] == mi) || return false
                end
            end
        elseif f isa BondedTermsFeature
            (f.tag === nothing && f.slot_of === nothing) || return false
            for fam in f.terms.families
                cols = fam.table.atoms
                K = length(cols)
                hcols = ntuple(c -> Array(cols[c]), K)
                nt = length(hcols[1])
                @inbounds for t in 1:nt
                    m1 = mo[Int(hcols[1][t])]
                    m1 == Int32(0) && return false
                    for c in 2:K
                        mo[Int(hcols[c][t])] == m1 || return false
                    end
                end
            end
        end
    end
    return true
end

# Exact check: all excluded / 1-4 pairs are strictly intramolecular under `scale === :molecules`,
# allowing MC steps & trials to compute 1-4 forces via fused `Static14Table` with `energy=false`.
function _mc_exceptions_invariant(run, cb, bar::DeviceMonteCarloBarostat; mol_of=nothing)
    cb.static14 === nothing && return false
    eng = cb.eng
    (eng.exo === nothing || eng.exj === nothing) && return false
    mo = mol_of === nothing ? _mc_mol_ids(bar, length(run.r[1])) : mol_of
    mo === nothing && return false
    exo_h = Array(eng.exo); exj_h = Array(eng.exj)
    @inbounds for i in 1:eng.list.N
        p0 = Int(exo_h[i]); p1 = Int(exo_h[i + 1]) - 1
        p0 <= p1 || continue
        mi = mo[i]
        mi == Int32(0) && return false
        for p in p0:p1
            mo[Int(exj_h[p])] == mi || return false
        end
    end
    c = eng.corrections
    if c !== nothing && c.coul_shift !== nothing
        cs1 = Array(c.coul_shift[1]); cs2 = Array(c.coul_shift[2])
        @inbounds for k in eachindex(cs1)
            m1 = mo[Int(cs1[k])]
            (m1 != Int32(0) && mo[Int(cs2[k])] == m1) || return false
        end
    end
    return true
end

function _mc_invariance_flags(run, cb, bar::DeviceMonteCarloBarostat)
    mol_of = _mc_mol_ids(bar, length(run.r[1]))
    mol_of === nothing && return false, false
    return _mc_bonded_invariant(run, bar; mol_of), _mc_exceptions_invariant(run, cb, bar; mol_of)
end

function _mc_enqueue_pairs_energy!(eng::CP.ClusterPairEngine)
    if _mc_use_scalar_energy(eng)
        CP.enqueue_pairs!(eng, Val(:scalar), Val(false); trace=false)
    else
        CP.enqueue_pairs!(eng, true, Val(false))
    end
    return nothing
end

function _mc_enqueue_scatter_energy!(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q, typ, fx, fy, fz, Epot, V;
                                     add::Bool=false, skip_14_energy::Bool=false, emit_14::Bool=true,
                                     in_rlist::Bool=false, static14=nothing) where {T}
    if _mc_use_scalar_energy(eng)
        if skip_14_energy
            L = eng.list
            th, bl = CP._launch1(L.nslot)
            charged = eng.coulomb && q !== nothing
            @cuda threads=th blocks=bl CP._scatter_scalar_kernel!(
                fx, fy, fz, eng.E_scalar, CP._slot_forces(eng), L.perm,
                charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                Val(charged), Val(add),
                L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
            if emit_14
                _enqueue_exceptions!(eng, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, false;
                                     trace=false, in_rlist, static14)
            end
        elseif static14 !== nothing
            L = eng.list
            th, bl = CP._launch1(L.nslot)
            charged = eng.coulomb && q !== nothing
            @cuda threads=th blocks=bl CP._scatter_scalar_kernel!(
                fx, fy, fz, eng.E_scalar, CP._slot_forces(eng), L.perm,
                charged ? q : L.qs, T(0.5) * eng.coul.C * eng.selfc,
                Val(charged), Val(add),
                L.s6, T(0.5) * eng.dselfc, Val(eng.dispersion), L.counts)
            if emit_14
                _enqueue_exceptions!(eng, rx, ry, rz, q, typ, fx, fy, fz, eng.E_scalar, V, Val(:scalar);
                                     trace=false, in_rlist, static14)
            end
        else
            CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, Val(:scalar); trace=false, add=add)
        end
    else
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, true; add=add)
    end
    return nothing
end

function _mc_mesh_energy_terms(cb)
    ubg_q = cb.solver === nothing ? 0.0 : ES._ubg_v(cb.solver)
    ubg_d = cb.dsolver === nothing ? 0.0 : -cb.dsolver.zcoef * (cb.dsolver.s6total^2 + cb.dsolver.sign2 * (cb.dsolver.s6_2total^2))
    ubg_v = ubg_q + ubg_d
    cb.tri !== nothing && return cb.tri.acc, nothing, ubg_v
    cb.dual !== nothing && return cb.dual.acc, nothing, ubg_v
    acc_q = cb.solver === nothing ? nothing : cb.solver.ws.acc
    acc_d = cb.dsolver === nothing ? nothing : cb.dsolver.ws.acc
    return acc_q, acc_d, ubg_v
end

# Deterministic two-pass Float64 sum of per-particle energies (zero CUDA.@atomic)
function _mc_sum_pass1_kernel!(scratch, Epot)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    x = i <= length(Epot) ? @inbounds(Float64(Epot[i])) : 0.0
    s = _block_sum(x)
    @inbounds if threadIdx().x == Int32(1)
        scratch[blockIdx().x] = s
    end
    return nothing
end

function _mc_sum_pass2_kernel!(buf, slot::Int32, scratch, n::Int32)
    tid = threadIdx().x
    s = 0.0
    k = tid
    @inbounds while k <= n
        s += scratch[k]
        k += blockDim().x
    end
    s = _block_sum(s)
    @inbounds if tid == Int32(1)
        buf[slot] = s
    end
    return nothing
end

function _mc_sum_pass2_total_kernel!(buf, slot::Int32, scratch, n::Int32,
                                     acc_q, acc_d, geom, ubg_v::Float64, e_scalar)
    tid = threadIdx().x
    s = 0.0
    k = tid
    @inbounds while k <= n
        s += scratch[k]
        k += blockDim().x
    end
    s = _block_sum(s)
    @inbounds if tid == Int32(1)
        acc_q !== nothing && (s += acc_q[1])
        acc_d !== nothing && (s += acc_d[1])
        if ubg_v != 0.0
            L = Definitions.box_lengths(geom, Val(3))
            s += ubg_v / (Float64(L[1]) * Float64(L[2]) * Float64(L[3]))
        end
        e_scalar !== nothing && (s += e_scalar[1])
        buf[slot] = s
    end
    return nothing
end

function _mc_scalar_total_kernel!(buf, slot::Int32, acc_q, acc_d, geom, ubg_v::Float64, e_scalar)
    @inbounds begin
        s = e_scalar !== nothing ? e_scalar[1] : 0.0
        acc_q !== nothing && (s += acc_q[1])
        acc_d !== nothing && (s += acc_d[1])
        if ubg_v != 0.0
            L = Definitions.box_lengths(geom, Val(3))
            s += ubg_v / (Float64(L[1]) * Float64(L[2]) * Float64(L[3]))
        end
        buf[slot] = s
    end
    return nothing
end

function _mc_zero_energy_kernel!(Epot)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(Epot) && (@inbounds Epot[i] = zero(eltype(Epot)))
    return nothing
end

function _mc_reduce_energy!(buf, slot::Int32, scratch, Epot)
    N = length(Epot)
    nblocks = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblocks _mc_sum_pass1_kernel!(scratch, Epot)
    @cuda threads=256 blocks=1 _mc_sum_pass2_kernel!(buf, slot, scratch, Int32(nblocks))
    return nothing
end

function _mc_reduce_total_energy!(buf, slot::Int32, scratch, run, cb, geom;
                                  state=nothing, launch::Bool=true, skip_bonded_epot::Bool=false)
    eng = cb.eng
    use_scalar = _mc_use_scalar_energy(eng)
    e_scalar = use_scalar ? eng.E_scalar : nothing
    acc_q, acc_d, ubg_v = _mc_mesh_energy_terms(cb)
    need_epot = !use_scalar || (!skip_bonded_epot && _mc_has_bonded_energy(run))
    if !need_epot
        if state === nothing
            k = @cuda launch=false _mc_scalar_total_kernel!(buf, slot, acc_q, acc_d, geom, ubg_v, e_scalar)
            launch && k(buf, slot, acc_q, acc_d, geom, ubg_v, e_scalar; threads=1, blocks=1)
        else
            k = @cuda launch=false NL._device_if_valid!(state, _mc_scalar_total_kernel!, buf, slot, acc_q, acc_d, geom, ubg_v, e_scalar)
            launch && k(state, _mc_scalar_total_kernel!, buf, slot, acc_q, acc_d, geom, ubg_v, e_scalar; threads=1, blocks=1)
        end
        return nothing
    end
    N = length(run.energy)
    nblocks = cld(max(N, 1), 256)
    if state === nothing
        k1 = @cuda launch=false _mc_sum_pass1_kernel!(scratch, run.energy)
        k2 = @cuda launch=false _mc_sum_pass2_total_kernel!(buf, slot, scratch, Int32(nblocks), acc_q, acc_d, geom, ubg_v, e_scalar)
        if launch
            k1(scratch, run.energy; threads=256, blocks=nblocks)
            k2(buf, slot, scratch, Int32(nblocks), acc_q, acc_d, geom, ubg_v, e_scalar; threads=256, blocks=1)
        end
    else
        k1 = @cuda launch=false NL._device_if_valid!(state, _mc_sum_pass1_kernel!, scratch, run.energy)
        k2 = @cuda launch=false NL._device_if_valid!(state, _mc_sum_pass2_total_kernel!, buf, slot, scratch, Int32(nblocks), acc_q, acc_d, geom, ubg_v, e_scalar)
        if launch
            k1(state, _mc_sum_pass1_kernel!, scratch, run.energy; threads=256, blocks=nblocks)
            k2(state, _mc_sum_pass2_total_kernel!, buf, slot, scratch, Int32(nblocks), acc_q, acc_d, geom, ubg_v, e_scalar; threads=256, blocks=1)
        end
    end
    return nothing
end

# Single-launch copy of active working cluster list `(sciw, cjw, m8w, xidw)` (avoids re-prune on MC reject)
function _mc_copy_wlist_kernel!(dst_sci, dst_cj, dst_m8, dst_xid,
                                src_sci, src_cj, src_m8, src_xid, counts)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    @inbounds begin
        ns = counts[CP.CL_NS]
        ns_p1 = min(ns + Int32(1), Int32(length(src_sci)))
        i = tid
        while i <= ns_p1
            dst_sci[i] = src_sci[i]
            i += stride
        end
        nw = ns_p1 > Int32(0) ? min(src_sci[ns_p1], Int32(length(src_cj))) : Int32(0)
        two_m8 = length(src_m8) == 2 * length(src_cj)
        j = tid
        while j <= nw
            cj_j = src_cj[j]
            dst_cj[j] = cj_j
            (cj_j & UInt32(1)) != UInt32(0) && (dst_xid[j] = src_xid[j])
            if two_m8
                j2 = j + j; dst_m8[j2 - Int32(1)] = src_m8[j2 - Int32(1)]; dst_m8[j2] = src_m8[j2]
            else; dst_m8[j] = src_m8[j]; end
            j += stride
        end
    end
    return nothing
end

function _mc_ensure_wlist_save!(bar::DeviceMonteCarloBarostat, L)
    ws = bar.wlist_save[]
    nsci = length(L.sciw); ncj = length(L.cjw)
    if ws !== nothing && length(ws[1]) == nsci && length(ws[2]) == ncj
        return ws
    end
    if ws !== nothing
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!, ws)
    end
    ws = (CUDA.zeros(Int32, nsci), CUDA.zeros(UInt32, ncj), CUDA.zeros(UInt8, length(L.m8w)), CUDA.zeros(Int32, ncj))
    bar.wlist_save[] = ws
    return ws
end

function _mc_copy_wlist!(dst, src, counts; launch::Bool=true)
    n = max(length(src[2]), length(src[1]), 1)
    blocks = min(cld(n, 256), 512)
    k = @cuda launch=false _mc_copy_wlist_kernel!(dst..., src..., counts)
    launch && k(dst..., src..., counts; threads=256, blocks=blocks)
    return nothing
end

# Save / restore state on device
function _mc_save_state_kernel!(rx_s, ry_s, rz_s, fx_s, fy_s, fz_s, e_s,
                                rx, ry, rz, fx, fy, fz, Epot)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        rx_s[i] = rx[i]; ry_s[i] = ry[i]; rz_s[i] = rz[i]
        fx_s[i] = fx[i]; fy_s[i] = fy[i]; fz_s[i] = fz[i]
        e_s[i] = Epot[i]
    end
    return nothing
end

function _mc_save_state_opt_kernel!(rx_s, ry_s, rz_s, fx_s, fy_s, fz_s, e_s,
                                    rx, ry, rz, fx, fy, fz, Epot,
                                    ::Val{SAVE_E}, ::Val{ZERO_E}) where {SAVE_E,ZERO_E}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        rx_s[i] = rx[i]; ry_s[i] = ry[i]; rz_s[i] = rz[i]
        fx_s[i] = fx[i]; fy_s[i] = fy[i]; fz_s[i] = fz[i]
        if SAVE_E
            e_s[i] = Epot[i]
        end
        if ZERO_E
            Epot[i] = zero(eltype(Epot))
        end
    end
    return nothing
end

function _mc_copy3_kernel!(dx, dy, dz, sx, sy, sz)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(sx) && return nothing
    @inbounds begin
        dx[i] = sx[i]; dy[i] = sy[i]; dz[i] = sz[i]
    end
    return nothing
end

function _mc_copy_vglobal_kernel!(dst, src)
    i = threadIdx().x
    if i <= length(src)
        @inbounds dst[i] = src[i]
    end
    return nothing
end

function _mc_copy_vec_kernel!(dst, src)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(src) && (@inbounds dst[i] = src[i])
    return nothing
end

function _mc_copy_vec!(dst, src)
    n = length(src)
    n > 0 && @cuda threads=256 blocks=cld(n, 256) _mc_copy_vec_kernel!(dst, src)
    return nothing
end

function _mc_restore_geom_kernel!(geom, buf)
    T = eltype(geom)
    @inbounds begin
        geom[1] = T(buf[_MC_BOX_SAVE])
        geom[2] = T(buf[_MC_BOX_SAVE + Int32(1)])
        geom[3] = T(buf[_MC_BOX_SAVE + Int32(2)])
    end
    return nothing
end

function _mc_invalidate_refs_kernel!(refs, r, geom)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        L = Definitions.box_lengths(geom, Val(3)); T = eltype(r[1])
        refs[1][i] = r[1][i] + T(0.25) * L[1]
        refs[2][i] = r[2][i] + T(0.25) * L[2]
        refs[3][i] = r[3][i] + T(0.25) * L[3]
    end
    return nothing
end

# Shared Philox trial proposal helper (guarantees fast & fallback paths agree bit-for-bit)
@inline function _mc_propose_trial(::Type{T}, L1::Float64, L2::Float64, L3::Float64, buf,
                                   seed::UInt64, mode::Int32, min_box::Float64,
                                   shrink::Float64, check_grid::Bool) where {T}
    @inbounds begin
        Vold = L1 * L2 * L3
        k = unsafe_trunc(UInt64, buf[_MC_ATTEMPTS])
        w0, w1, w2, w3 = _philox_words(seed, k, Int32(0), _MC_STREAM)
        u_vol = _open01(Float64, w0, w1)
        u_acc = _open01(Float64, w2, w3)

        axis = mode == _MC_MODE_ISO ? Int32(0) :
               mode == _MC_MODE_Z ? Int32(2) :
               ((k & UInt64(1)) == UInt64(0) ? Int32(1) : Int32(2))
        dV_max = axis == Int32(2) ? buf[_MC_DVMAX_Z] : buf[_MC_DVMAX_XY]
        dV = (2.0 * u_vol - 1.0) * dV_max
        Vprop = Vold + dV

        sx = -1.0; sy = -1.0; sz = -1.0
        if Vprop > 0.0
            ratio = Vprop / Vold
            if axis == Int32(0)
                s = cbrt(ratio); sx = s; sy = s; sz = s
            elseif axis == Int32(1)
                s = sqrt(ratio); sx = s; sy = s; sz = 1.0
            else
                sx = 1.0; sy = 1.0; sz = ratio
            end
        end

        T1 = T(sx * L1); T2 = T(sy * L2); T3 = T(sz * L3)
        L1n = Float64(T1); L2n = Float64(T2); L3n = Float64(T3)
        Vnew = L1n * L2n * L3n
        ok = isfinite(L1n) && isfinite(L2n) && isfinite(L3n) &&
             sx > 0.0 && sy > 0.0 && sz > 0.0 &&
             L1n > min_box && L2n > min_box && L3n > min_box && Vnew > 0.0

        need_grid = ok && check_grid &&
                    (L1n < shrink * buf[_MC_REF] ||
                     L2n < shrink * buf[_MC_REF + Int32(1)] ||
                     L3n < shrink * buf[_MC_REF + Int32(2)])
        return Vold, Vnew, T1, T2, T3, L1n, L2n, L3n, u_acc, axis, ok, need_grid
    end
end

# 1-thread Philox volume proposal kernel
function _mc_propose_kernel!(buf, geom, seed::UInt64, mode::Int32, min_box::Float64,
                             shrink::Float64, check_grid::Bool)
    T = eltype(geom)
    @inbounds begin
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        buf[_MC_BOX_SAVE] = L1; buf[_MC_BOX_SAVE + Int32(1)] = L2; buf[_MC_BOX_SAVE + Int32(2)] = L3
        Vold, Vnew, T1, T2, T3, L1n, L2n, L3n, u_acc, axis, ok, need_grid =
            _mc_propose_trial(T, L1, L2, L3, buf, seed, mode, min_box, shrink, check_grid)
        buf[_MC_VOLD] = Vold
        if ok
            geom[1] = T1; geom[2] = T2; geom[3] = T3
            # Store exact scale factors corresponding to the stored T box lengths
            buf[_MC_SX] = L1n / L1
            buf[_MC_SY] = L2n / L2
            buf[_MC_SZ] = L3n / L3
        else
            buf[_MC_SX] = 1.0; buf[_MC_SY] = 1.0; buf[_MC_SZ] = 1.0
        end
        buf[_MC_VNEW] = Vnew
        buf[_MC_UACC] = u_acc
        buf[_MC_AXIS] = Float64(axis)
        buf[_MC_PROPOSED_OK] = ok ? 1.0 : 0.0
        buf[_MC_NEED_GRID] = need_grid ? 1.0 : 0.0
    end
    return nothing
end

# Fast graph-resident proposal kernel: sets mc_flags[1] = 1 and updates geom iff
# state has no latched error, box is valid, grid is unchanged, and |s - 1| <= max_dscale.
# Otherwise leaves geom and buf untouched and latches DN_MC_FALLBACK into state[DN_ERROR]
# so async execution pauses cleanly and recovers at the next host boundary.
function _mc_propose_fast_kernel!(state, buf, mc_flags, geom, seed::UInt64, mode::Int32,
                                  min_box::Float64, shrink::Float64, check_grid::Bool,
                                  max_dscale::Float64)
    T = eltype(geom)
    @inbounds begin
        mc_flags[Int32(2)] = Int32(0)
        mc_flags[Int32(3)] = Int32(0)
        if state[NL.DN_ERROR] != Int64(0)
            mc_flags[Int32(1)] = Int32(0)
            return nothing
        end
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        Vold, Vnew, T1, T2, T3, L1n, L2n, L3n, u_acc, axis, ok, need_grid =
            _mc_propose_trial(T, L1, L2, L3, buf, seed, mode, min_box, shrink, check_grid)
        s1 = ok ? (L1n / L1) : 1.0
        s2 = ok ? (L2n / L2) : 1.0
        s3 = ok ? (L3n / L3) : 1.0
        small_move = ok && !need_grid && max_dscale > 0.0 &&
                     abs(s1 - 1.0) <= max_dscale &&
                     abs(s2 - 1.0) <= max_dscale &&
                     abs(s3 - 1.0) <= max_dscale
        if small_move
            buf[_MC_BOX_SAVE] = L1; buf[_MC_BOX_SAVE + Int32(1)] = L2; buf[_MC_BOX_SAVE + Int32(2)] = L3
            buf[_MC_VOLD] = Vold
            geom[1] = T1; geom[2] = T2; geom[3] = T3
            buf[_MC_SX] = s1; buf[_MC_SY] = s2; buf[_MC_SZ] = s3
            buf[_MC_VNEW] = Vnew
            buf[_MC_UACC] = u_acc
            buf[_MC_AXIS] = Float64(axis)
            buf[_MC_PROPOSED_OK] = 1.0
            buf[_MC_NEED_GRID] = 0.0
            mc_flags[Int32(1)] = Int32(1)
        else
            state[NL.DN_ERROR] = DN_MC_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            mc_flags[Int32(1)] = Int32(0)
        end
    end
    return nothing
end

# Shared OpenMM 10-attempt adaptive dV_max tuning helper (used by both decide kernels)
@inline function _mc_update_adaptive_dv!(buf, axis::Int32, accept::Bool, Vcur::Float64, V0::Float64, tune::Bool)
    @inbounds begin
        if axis == Int32(2)
            buf[_MC_ATTEMPTS_Z] += 1.0
            accept && (buf[_MC_ACCEPTS_Z] += 1.0)
            if tune
                ba = buf[_MC_BATCH_ATT_Z] + 1.0
                bc = buf[_MC_BATCH_ACC_Z] + (accept ? 1.0 : 0.0)
                if ba >= 10.0
                    rate = bc / ba
                    dVm = buf[_MC_DVMAX_Z]
                    if rate < 0.25
                        dVm /= 1.1
                    elseif rate > 0.75
                        dVm *= 1.1
                    end
                    buf[_MC_DVMAX_Z] = clamp(dVm, 1e-7 * V0, 0.3 * Vcur)
                    ba = 0.0; bc = 0.0
                end
                buf[_MC_BATCH_ATT_Z] = ba
                buf[_MC_BATCH_ACC_Z] = bc
            end
        else
            buf[_MC_ATTEMPTS_XY] += 1.0
            accept && (buf[_MC_ACCEPTS_XY] += 1.0)
            if tune
                ba = buf[_MC_BATCH_ATT_XY] + 1.0
                bc = buf[_MC_BATCH_ACC_XY] + (accept ? 1.0 : 0.0)
                if ba >= 10.0
                    rate = bc / ba
                    dVm = buf[_MC_DVMAX_XY]
                    if rate < 0.25
                        dVm /= 1.1
                    elseif rate > 0.75
                        dVm *= 1.1
                    end
                    buf[_MC_DVMAX_XY] = clamp(dVm, 1e-7 * V0, 0.3 * Vcur)
                    ba = 0.0; bc = 0.0
                end
                buf[_MC_BATCH_ATT_XY] = ba
                buf[_MC_BATCH_ACC_XY] = bc
            end
        end
    end
    return nothing
end

# 1-thread Float64 Metropolis decision + OpenMM 10-attempt adaptive dV_max tuning
function _mc_decide_kernel!(buf, P_xy::Float64, P_z::Float64, kT::Float64, n_mol::Float64,
                            V0::Float64, tune::Bool, ::Val{DOMAIN_REJECT}) where {DOMAIN_REJECT}
    @inbounds begin
        axis = unsafe_trunc(Int32, buf[_MC_AXIS])
        Vold = buf[_MC_VOLD]
        Vnew = buf[_MC_VNEW]
        accept = false
        dH = NaN
        dU = 0.0
        dV = 0.0
        P_ext = axis == Int32(2) ? P_z : P_xy

        if DOMAIN_REJECT
            buf[_MC_REJECTED_DOM] += 1.0
        else
            Uold = buf[_MC_UOLD]
            Unew = buf[_MC_UNEW]
            u_acc = buf[_MC_UACC]
            dU = Unew - Uold
            dV = Vnew - Vold
            dH = dU + P_ext * dV - n_mol * kT * log(Vnew / Vold)
            accept = isfinite(dH) && (dH <= 0.0 || u_acc < exp(-dH / kT))
            if !isfinite(Unew)
                buf[_MC_REJECTED_DOM] += 1.0
            end
        end

        buf[_MC_ATTEMPTS] += 1.0
        buf[_MC_LAST_DH] = dH
        buf[_MC_ACCEPTED] = accept ? 1.0 : 0.0
        if accept
            buf[_MC_ACCEPTS] += 1.0
            buf[_MC_DV_CUM] += dV
            buf[_MC_DU_CUM] += dU
            buf[_MC_PV_CUM] += P_ext * dV
        end
        _mc_update_adaptive_dv!(buf, axis, accept, accept ? Vnew : Vold, V0, tune)
    end
    return nothing
end

# Decide kernel variant that also writes mc_flags[2] = Int32(!accept) for conditional reject node
function _mc_decide_fast_kernel!(buf, mc_flags, P_xy::Float64, P_z::Float64, kT::Float64,
                                 n_mol::Float64, V0::Float64, tune::Bool)
    @inbounds begin
        axis = unsafe_trunc(Int32, buf[_MC_AXIS])
        Vold = buf[_MC_VOLD]
        Vnew = buf[_MC_VNEW]
        P_ext = axis == Int32(2) ? P_z : P_xy
        Uold = buf[_MC_UOLD]
        Unew = buf[_MC_UNEW]
        u_acc = buf[_MC_UACC]
        dU = Unew - Uold
        dV = Vnew - Vold
        dH = dU + P_ext * dV - n_mol * kT * log(Vnew / Vold)
        accept = isfinite(dH) && (dH <= 0.0 || u_acc < exp(-dH / kT))
        if !isfinite(Unew)
            buf[_MC_REJECTED_DOM] += 1.0
        end

        buf[_MC_ATTEMPTS] += 1.0
        buf[_MC_LAST_DH] = dH
        buf[_MC_ACCEPTED] = accept ? 1.0 : 0.0
        mc_flags[Int32(2)] = accept ? Int32(0) : Int32(1)
        mc_flags[Int32(3)] = accept ? Int32(1) : Int32(0)
        if accept
            buf[_MC_ACCEPTS] += 1.0
            buf[_MC_DV_CUM] += dV
            buf[_MC_DU_CUM] += dU
            buf[_MC_PV_CUM] += P_ext * dV
        end
        _mc_update_adaptive_dv!(buf, axis, accept, accept ? Vnew : Vold, V0, tune)
    end
    return nothing
end

_mc_fast_graph_eligible(run, st) = _mc_fast_baro_ok(run) && !_host_forces(run) &&
    (run.cluster.eng.list.nstlist > 0) &&
    (st.rigid_water === nothing || rw_fast_path(run)) &&
    !any(needs_neighbors, run.features) &&
    !(run.thermostat isa BrownianData && run.thermostat.midpoint)

function _mc_max_dscale(eng::CP.ClusterPairEngine{T}) where {T}
    r_out = Float64(eng.rmax) + Float64(eng.skin)
    r_prn = Float64(eng.rmax) + max(Float64(eng.prune_buffer), 0.0)
    r_out > floatmin(Float64) || return 0.0
    margin = (r_out - r_prn) / r_out
    margin > Float64(eps(T)) || return 0.0
    return clamp(0.4 * margin, 0.0, 0.025)
end
