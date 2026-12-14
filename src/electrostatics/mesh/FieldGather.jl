# ==============================================================================
#   Bare Reciprocal Potential & Electric Field Gather (Neutral-Site Safe)
# ==============================================================================
# Evaluates the bare mesh potential φ(r_i) and electric field E(r_i) = -∇φ(r_i)
# at every site i (including q_i == 0 neutral sites and virtual sites). Supports:
#   - Dynamic SMEM tiering up to 4096 F32 / 2048 F64 + `cp.async.8B` preload &
#     bank-conflict stride padding.
#   - `TPA1`, `TPA2`, and `TPA4` dispatch (`_select_mesh_tpa_v15_dev`).
#   - Optional slot-ordered `(phi_slot, E_slot)` output mode (`slot_out=true`)
#     for zero-scatter polarizable, fluctuating-charge, or multipole pair kernels.
#   - Full `TriclinicBox3` support (`E_cart = -H^{-1} (K .* g)`) and CPU reference.

@inline _field_site_index(order::Nothing, t::Int32) = t
@inline _field_site_index(order, t::Int32) = @inbounds order[t]

@inline function _write_field_out!(phi_out, Ex, Ey, Ez, idx::Int32,
                                   phi::T, gx::T, gy::T, gz::T,
                                   K1::Int32, K2::Int32, K3::Int32,
                                   inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                   ::Val{DO_PHI}, ::Val{SET}, box=nothing) where {T,DO_PHI,SET}
    cx, cy, cz = _mesh_grad_to_cart(gx, gy, gz, K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
    ex = -cx; ey = -cy; ez = -cz
    @inbounds if SET
        Ex[idx] = ex; Ey[idx] = ey; Ez[idx] = ez
        DO_PHI && (phi_out[idx] = phi)
    else
        Ex[idx] += ex; Ey[idx] += ey; Ez[idx] += ez
        DO_PHI && (phi_out[idx] += phi)
    end
    return nothing
end

function _gather_field_smem_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz,
                                    perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                    grid, box, K1::Int32, K2::Int32, K3::Int32,
                                    stencil::S, cap, ::Val{DO_PHI}, ::Val{SET}, ::Val{SLOT_OUT}) where {S,DO_PHI,SET,SLOT_OUT}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]))
    active = i != Int32(0)
    _, _, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, one(T), active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
        inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, cap, Val(DO_PHI))
    if active
        dst = SLOT_OUT ? slot : i
        _write_field_out!(phi_out, Ex, Ey, Ez, dst, phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(DO_PHI), Val(SET), box)
    elseif SLOT_OUT && SET
        @inbounds (Ex[slot] = zero(T); Ey[slot] = zero(T); Ez[slot] = zero(T); DO_PHI && (phi_out[slot] = zero(T)))
    end
    return
end
function _gather_field_smem_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz,
                                    perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                    grid, box, K1::Int32, K2::Int32, K3::Int32,
                                    stencil::S, cap, ::Val{DO_PHI}, ::Val{SET}) where {S,DO_PHI,SET}
    _gather_field_smem_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid, box, K1, K2, K3,
                               stencil, cap, Val(DO_PHI), Val(SET), Val(false)); return
end

function _gather_field_posq_smem_kernel!(phi_out, Ex, Ey, Ez, posq,
                                         perm, nsup::CuDeviceVector{Int32},
                                         grid, box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil::S, bc, cap, ::Val{DO_PHI}, ::Val{SET}, ::Val{SLOT_OUT}) where {S,DO_PHI,SET,SLOT_OUT}
    perm !== nothing && (perm = _const_ro(perm))
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    i = SLOT_OUT ? slot : (@inbounds perm[slot])
    active = SLOT_OUT ? isfinite(xi) : ((i != Int32(0)) & isfinite(xi))
    _, _, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, one(T), active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
        inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap, Val(DO_PHI))
    if active
        _write_field_out!(phi_out, Ex, Ey, Ez, i, phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(DO_PHI), Val(SET), box)
    elseif SLOT_OUT && SET
        @inbounds (Ex[slot] = zero(T); Ey[slot] = zero(T); Ez[slot] = zero(T); DO_PHI && (phi_out[slot] = zero(T)))
    end
    return
end
function _gather_field_posq_smem_kernel!(phi_out, Ex, Ey, Ez, posq,
                                         perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         grid, box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil::S, bc, cap, ::Val{DO_PHI}, ::Val{SET}) where {S,DO_PHI,SET}
    _gather_field_posq_smem_kernel!(phi_out, Ex, Ey, Ez, posq, perm, nsup, grid, box, K1, K2, K3,
                                    stencil, bc, cap, Val(DO_PHI), Val(SET), Val(false)); return
end

function _gather_field_tpa_atom_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        ::Val{P}, cap, ::Val{TPA}, ::Val{DO_PHI}, ::Val{SET}, ::Val{SLOT_OUT}) where {S,P,TPA,DO_PHI,SET,SLOT_OUT}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(TPA))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]))
    active = i != Int32(0)
    phi, gx, gy, gz = _gather_tpa_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, nothing, Val(P), cap, Val(TPA), Val(DO_PHI))
    if sub == Int32(0)
        if active
            dst = SLOT_OUT ? slot : i
            _write_field_out!(phi_out, Ex, Ey, Ez, dst, phi, gx, gy, gz,
                              K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(DO_PHI), Val(SET), box)
        elseif SLOT_OUT && SET
            @inbounds (Ex[slot] = zero(T); Ey[slot] = zero(T); Ez[slot] = zero(T); DO_PHI && (phi_out[slot] = zero(T)))
        end
    end
    return
end

function _gather_field_tpa_posq_kernel!(phi_out, Ex, Ey, Ez, posq,
                                        perm, nsup::CuDeviceVector{Int32},
                                        grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bc,
                                        ::Val{P}, cap, ::Val{TPA}, ::Val{DO_PHI}, ::Val{SET}, ::Val{SLOT_OUT}) where {S,P,TPA,DO_PHI,SET,SLOT_OUT}
    perm !== nothing && (perm = _const_ro(perm))
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(TPA))
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    i = SLOT_OUT ? slot : (@inbounds perm[slot])
    active = SLOT_OUT ? isfinite(xi) : ((i != Int32(0)) & isfinite(xi))
    phi, gx, gy, gz = _gather_tpa_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc, Val(P), cap, Val(TPA), Val(DO_PHI))
    if sub == Int32(0)
        if active
            _write_field_out!(phi_out, Ex, Ey, Ez, i, phi, gx, gy, gz,
                              K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(DO_PHI), Val(SET), box)
        elseif SLOT_OUT && SET
            @inbounds (Ex[slot] = zero(T); Ey[slot] = zero(T); Ez[slot] = zero(T); DO_PHI && (phi_out[slot] = zero(T)))
        end
    end
    return
end

function _gather_field_lines_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz, order, n::Int32,
                                     grid::CuDeviceVector{T}, box,
                                     K1::Int32, K2::Int32, K3::Int32,
                                     stencil::S, ::Val{DO_PHI}, ::Val{SET}) where {T,S,DO_PHI,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    grid = _const_ro(grid); box = _const_ro(box)
    P = _stencil_order(stencil); Tr = eltype(rx)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= n
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = active ? _field_site_index(order, t) : Int32(1)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        wl, dl, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        d3 = ntuple(k -> _lane_shfl(dl[3], o[3] + Int32(k)), Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if active && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                s0, sz = _zgather(grid, n1 + K1 * n2 + Int32(1), K1 * K2, k3, K3, w3, d3)
                w12 = wx * wy
                DO_PHI && (phi = muladd(w12, s0, phi))
                gz = muladd(w12, sz, gz)
                gx = muladd(dx * wy, s0, gx); gy = muladd(wx * dy, s0, gy)
            end
        end
    end
    gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz)
    DO_PHI && (phi = _sum16(phi))
    if lane == Int32(0) && active
        _write_field_out!(phi_out, Ex, Ey, Ez, i, phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(DO_PHI), Val(SET), box)
    end
    return
end

function _gather_field_ik_kernel!(phi_out, Ex, Ey, Ez, rx, ry, rz, order, n::Int32,
                                  ex_g::CuDeviceVector{T}, ey_g::CuDeviceVector{T}, ez_g::CuDeviceVector{T},
                                  pot::CuDeviceVector{T}, box, K1::Int32, K2::Int32, K3::Int32,
                                  stencil::S, ::Val{DO_PHI}, ::Val{SET}) where {T,S,DO_PHI,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    ex_g = _const_ro(ex_g); ey_g = _const_ro(ey_g); ez_g = _const_ro(ez_g); pot = _const_ro(pot); box = _const_ro(box)
    Tr = eltype(rx)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv_warp(box, Tr, T, wlane)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > n && return
    @inbounds begin
        i = _field_site_index(order, t)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        k1, w1, _ = window_stencil(stencil, u1)
        k2, w2, _ = window_stencil(stencil, u2)
        k3, w3, _ = window_stencil(stencil, u3)
        P = _stencil_order(stencil)
        sx = zero(T); sy = zero(T); sz = zero(T); phi = zero(T)
        for j3 in Int32(0):Int32(P - 1)
            n3 = _wrap_node(k3 + j3, K3)
            w3j = _tsel(w3, j3)
            for j2 in Int32(0):Int32(P - 1)
                n2 = _wrap_node(k2 + j2, K2)
                base = K1 * (n2 + K2 * n3)
                w23 = _tsel(w2, j2) * w3j
                for j1 in Int32(0):Int32(P - 1)
                    n1 = _wrap_node(k1 + j1, K1)
                    l = base + n1 + Int32(1)
                    w = w23 * _tsel(w1, j1)
                    sx += w * ex_g[l]; sy += w * ey_g[l]; sz += w * ez_g[l]
                    DO_PHI && (phi += w * pot[l])
                end
            end
        end
        if SET
            Ex[i] = sx; Ey[i] = sy; Ez[i] = sz
            DO_PHI && (phi_out[i] = phi)
        else
            Ex[i] += sx; Ey[i] += sy; Ez[i] += sz
            DO_PHI && (phi_out[i] += phi)
        end
    end
    return
end

function _launch_gather_field_dyn!(phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid, box,
                                   K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                   cap::Int, tpa::Int, ::Val{DO_PHI}, ::Val{SET}, ::Val{SLOT_OUT};
                                   posq=nothing, bc=nothing, launch::Bool=true) where {DO_PHI,SET,SLOT_OUT}
    T = eltype(grid); P = _stencil_order(stencil)
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    grid_c = _maybe_cpasync_grid(grid, K1)
    perm_arg = (SLOT_OUT && posq !== nothing) ? nothing : perm
    if tpa >= 2 && (P == 4 || P == 5 || P == 6)
        vP = P == 4 ? Val(4) : (P == 5 ? Val(5) : Val(6))
        vTPA = (tpa == 4 && P == 4) ? Val(4) : Val(2)
        thr = (tpa == 4 && P == 4) ? GATHER_TPA4_THREADS : GATHER_TPA2_THREADS
        if posq !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_field_tpa_posq_kernel!(
                phi, Ex, Ey, Ez, posq, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
                vP, cap_i32, vTPA, Val(DO_PHI), Val(SET), Val(SLOT_OUT))
            _configure_mesh_smem!(k, shmem)
            launch && k(phi, Ex, Ey, Ez, posq, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
                        vP, cap_i32, vTPA, Val(DO_PHI), Val(SET), Val(SLOT_OUT); threads=thr, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_field_tpa_atom_kernel!(
                phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
                vP, cap_i32, vTPA, Val(DO_PHI), Val(SET), Val(SLOT_OUT))
            _configure_mesh_smem!(k, shmem)
            launch && k(phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
                        vP, cap_i32, vTPA, Val(DO_PHI), Val(SET), Val(SLOT_OUT); threads=thr, blocks=nsmax, shmem)
        end
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_field_posq_smem_kernel!(
            phi, Ex, Ey, Ez, posq, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
            cap_i32, Val(DO_PHI), Val(SET), Val(SLOT_OUT))
        _configure_mesh_smem!(k, shmem)
        launch && k(phi, Ex, Ey, Ez, posq, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
                    cap_i32, Val(DO_PHI), Val(SET), Val(SLOT_OUT); threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_field_smem_kernel!(
            phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
            cap_i32, Val(DO_PHI), Val(SET), Val(SLOT_OUT))
        _configure_mesh_smem!(k, shmem)
        launch && k(phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
                    cap_i32, Val(DO_PHI), Val(SET), Val(SLOT_OUT); threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end

# Exact CPU reference gather for bare (phi, E = -∇phi) on host arrays (supports orthorhombic & TriclinicBox3
# as well as slot-ordered output via `perm` + `slot_out=true`).
function _gather_field_cpu!(phi_out, Ex, Ey, Ez, grid::AbstractVector{T},
                            rx::AbstractVector, ry::AbstractVector, rz::AbstractVector,
                            box, mesh::NTuple{3,Integer}, stencil, set::Bool;
                            perm=nothing, slot_out::Bool=false) where {T<:AbstractFloat}
    K1, K2, K3 = Int32.(mesh); Tr = eltype(rx)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    k1k2 = K1 * K2
    do_phi = phi_out !== nothing
    if slot_out && perm !== nothing
        @inbounds for slot in eachindex(perm)
            i = Int(perm[slot])
            if i == 0
                if set
                    Ex[slot] = zero(T); Ey[slot] = zero(T); Ez[slot] = zero(T)
                    do_phi && (phi_out[slot] = zero(T))
                end
                continue
            end
            u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
            k1, w1, dw1 = window_stencil(stencil, u1); k2, w2, dw2 = window_stencil(stencil, u2); k3, w3, dw3 = window_stencil(stencil, u3)
            phi, gx, gy, gz = _gather3d_glob(grid, _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                                             K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(do_phi))
            _write_field_out!(phi_out, Ex, Ey, Ez, Int32(slot), phi, gx, gy, gz,
                              K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(do_phi), Val(set), box)
        end
        return nothing
    end
    @inbounds for i in eachindex(rx)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        k1, w1, dw1 = window_stencil(stencil, u1); k2, w2, dw2 = window_stencil(stencil, u2); k3, w3, dw3 = window_stencil(stencil, u3)
        phi, gx, gy, gz = _gather3d_glob(grid, _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                                         K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(do_phi))
        _write_field_out!(phi_out, Ex, Ey, Ez, Int32(i), phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Val(do_phi), Val(set), box)
    end
    return nothing
end

"""
    mesh_gather_field!(solver, rx, ry, rz, phi, Ex, Ey, Ez;
                       order=nothing, geom=nothing, set=true, perm=nothing,
                       nsup=nothing, posq=nothing, bc=nothing, sbh=nothing,
                       slot_out=false, launch=true)
    mesh_gather_field!(phi, Ex, Ey, Ez, grid, rx, ry, rz, box, mesh, stencil;
                       order=nothing, set=true, perm=nothing, slot_out=false)

Gather the bare reciprocal potential `phi` (pass `nothing` to skip) and electric
field `E = -∇phi` (`Ex, Ey, Ez`) at every site `(rx[i], ry[i], rz[i])`, without
skipping `q == 0` neutral sites. Set `slot_out=true` to write coalesced
slot-ordered `(phi_slot, E_slot)` arrays indexed by super-cluster slot.
"""
function mesh_gather_field!(s::ElectrostaticsSolver{T}, rx, ry, rz, phi, Ex, Ey, Ez;
                            order=nothing, geom=nothing, set::Bool=true,
                            perm=nothing, nsup=nothing, posq=nothing, bc=nothing,
                            sbh=nothing, slot_out::Bool=false, launch::Bool=true) where {T}
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    N == 0 && return nothing
    ws = s.ws
    K1, K2, K3 = Int32.(ws.mesh)
    Lb = _solver_box(s, geom, T)
    do_phi = phi !== nothing
    P = _stencil_order(s.stencil)
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    posq_use = (posq !== nothing && eltype(posq) === NTuple{4,T} && nref >= 64 && length(posq) >= nref) ? posq : nothing
    can_smem = !is_ik(s) && nsup !== nothing && (perm !== nothing || (slot_out && posq_use !== nothing)) && P <= 8
    cap_max = _mesh_max_dyn_cap_int(T, P)
    box_h = _get_triclinic_box(s) !== nothing ? _get_triclinic_box(s) : s.box
    nvox_act = can_smem ? _resolve_actual_nvox(sbh3, bc3, nsup, N, box_h, K1, K2, K3, P;
                                               allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_max)) : nothing
    slot_out && !can_smem &&
        throw(ArgumentError("slot_out=true mesh_gather_field! requires non-ik AD solver with slot data (nsup and perm/posq, P <= 8)."))
    if is_ik(s)
        pthreads, pblocks = _launch1d(N, 128)
        ff = ws.field_flat::NTuple{3,CuArray{T,1}}
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        k = @cuda launch=false _gather_field_ik_kernel!(
            phi, Ex, Ey, Ez, rx, ry, rz, order, Int32(N), ff[1], ff[2], ff[3], ws.grid_flat,
            box_d, K1, K2, K3, s.stencil, Val(do_phi), Val(set))
        launch && k(phi, Ex, Ey, Ez, rx, ry, rz, order, Int32(N), ff[1], ff[2], ff[3], ws.grid_flat,
                    box_d, K1, K2, K3, s.stencil, Val(do_phi), Val(set); threads=pthreads, blocks=pblocks)
    elseif slot_out || (s.smem_mesh && can_smem && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_max, nvox_act))
        nsmax = nref ÷ 64
        if nsmax > 0
            cap_i = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
            tpa = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap_i, T)
            _launch_gather_field_dyn!(phi, Ex, Ey, Ez, rx, ry, rz, perm, nsup, ws.grid_flat,
                                      Lb, K1, K2, K3, s.stencil, nsmax, cap_i, tpa,
                                      Val(do_phi), Val(set), Val(slot_out);
                                      posq=posq_use, bc=bc3, launch)
        end
    else
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        k = @cuda launch=false _gather_field_lines_kernel!(
            phi, Ex, Ey, Ez, rx, ry, rz, order, Int32(N), ws.grid_flat, box_d, K1, K2, K3,
            s.stencil, Val(do_phi), Val(set))
        launch && k(phi, Ex, Ey, Ez, rx, ry, rz, order, Int32(N), ws.grid_flat, box_d, K1, K2, K3,
                    s.stencil, Val(do_phi), Val(set); threads=128, blocks=cld(N * MESH_LANES, 128))
    end
    return nothing
end

function mesh_gather_field!(phi, Ex, Ey, Ez, grid::AbstractVector{T}, rx, ry, rz,
                            box, mesh::NTuple{3,Integer}, stencil;
                            order=nothing, set::Bool=true, perm=nothing, slot_out::Bool=false) where {T<:AbstractFloat}
    N = length(rx)
    N == 0 && return nothing
    if grid isa CuArray
        slot_out && throw(ArgumentError("slot_out=true on GPU requires the ElectrostaticsSolver mesh_gather_field! overload with perm/nsup."))
        K1, K2, K3 = Int32.(mesh)
        Lb = box isa Tuple ? T.(box) : box
        do_phi = phi !== nothing
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        @cuda threads=128 blocks=cld(N * MESH_LANES, 128) _gather_field_lines_kernel!(
            phi, Ex, Ey, Ez, rx, ry, rz, order, Int32(N), grid, box_d, K1, K2, K3,
            stencil, Val(do_phi), Val(set))
    else
        _gather_field_cpu!(phi, Ex, Ey, Ez, grid, rx, ry, rz, box, mesh, stencil, set; perm, slot_out)
    end
    return nothing
end

"""
    reciprocal_field!(solver, rx, ry, rz, q, phi, Ex, Ey, Ez;
                      order=solver.identity_order, geom=nothing, set=true,
                      perm=nothing, nsup=nothing, posq=nothing, bc=nothing,
                      sbh=nothing, slot_out=false, compute_energy=false)

Run the reciprocal spread + FFT + spectral solve + inverse FFT on `(rx, ry, rz, q)`
and gather the bare reciprocal potential `phi` and electric field `E = -∇phi` at
every site (including `q == 0` neutral sites).
"""
function reciprocal_field!(s::ElectrostaticsSolver{T}, rx, ry, rz, q, phi, Ex, Ey, Ez;
                           order=s.identity_order, geom=nothing, set::Bool=true,
                           perm=nothing, nsup=nothing, posq=nothing, bc=nothing,
                           sbh=nothing, slot_out::Bool=false, compute_energy::Bool=false) where {T}
    need_e = compute_energy || (is_ik(s) && phi !== nothing)
    mesh_transform!(s, rx, ry, rz, q, need_e, order; geom, perm, nsup, posq, bc, sbh)
    mesh_gather_field!(s, rx, ry, rz, phi, Ex, Ey, Ez; order, geom, set, perm, nsup, posq, bc, sbh, slot_out)
    return nothing
end
