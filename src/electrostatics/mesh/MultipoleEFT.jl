# ==============================================================================
#   Fused L = 0, 1, 2 Multipole Mesh Gather -> Energy, Forces & Torques (EFT)
# ==============================================================================
# Computes conservative energies, forces, and torques DIRECTLY from register-resident
# `(c000, g1c, g2c, g3c)` inside the separable gather kernel — eliminating the
# 160 B/atom scattered `(phi, g1, g2, g3)` DRAM round-trip and second EFT launch.
# Supports:
#   - `L ∈ {0, 1, 2}` (charges, dipoles, quadrupoles) on orthorhombic & `TriclinicBox3`.
#   - Direct `fc_out` (`fc_i32`/`fc_i64` via `_accum_fc_slot!`), `posq`, `mu_slot`,
#     `bc`/`sbh`, dynamic SMEM (<= 4096), `cp.async.8B`, and `TPA1`/`TPA2`.
#   - Optional `store_bare_field=true` to also write `(phi, g1, g2, g3)` when needed
#     (zero overhead when `false`).

@inline function _write_fused_mp_eft!(Epot, fx, fy, fz, fc_out, fc_scale::Float32,
                                      tx, ty, tz, phi_out, g1_out, g2_out, g3_out,
                                      i::Int32, slot::Int32,
                                      qi::T, mui, thi, c000::T,
                                      g1::NTuple{3,T}, g2::NTuple{6,T}, g3::NTuple{10,T},
                                      escale::T, f_scale, ::Val{L}, ::Val{SET}, ::Val{STORE_BARE}) where {T,L,SET,STORE_BARE}
    if STORE_BARE && i != Int32(0)
        _write_mp_gather_cart_out!(phi_out, g1_out, g2_out, g3_out, i, c000, g1, g2, g3, Val(L), Val(SET))
    end
    g2_arg = L >= 1 ? g2 : nothing
    g3_arg = L >= 2 ? g3 : nothing
    en, fxi, fyi, fzi, txi, tyi, tzi = multipole_site_eft(qi, mui, thi, c000, g1, g2_arg, g3_arg; energy_scale=escale)
    fxi = _apply_fscale(fxi, f_scale); fyi = _apply_fscale(fyi, f_scale); fzi = _apply_fscale(fzi, f_scale)
    if fc_out !== nothing
        _accum_fc_slot!(fc_out, slot, fxi, fyi, fzi, fc_scale)
    elseif i != Int32(0)
        _mp_set1!(fx, i, fxi, Val(SET)); _mp_set1!(fy, i, fyi, Val(SET)); _mp_set1!(fz, i, fzi, Val(SET))
    end
    if i != Int32(0)
        Epot !== nothing && _mp_set1!(Epot, i, en, Val(SET))
        if tx !== nothing
            txi = _apply_fscale(txi, f_scale); tyi = _apply_fscale(tyi, f_scale); tzi = _apply_fscale(tzi, f_scale)
            _mp_set1!(tx, i, txi, Val(SET)); _mp_set1!(ty, i, tyi, Val(SET)); _mp_set1!(tz, i, tzi, Val(SET))
        end
    end
    return nothing
end

function _gather_mp_eft_smem_kernel!(Epot, fx, fy, fz, fc_out, fc_scale::Float32, tx, ty, tz,
                                     phi_out, g1_out, g2_out, g3_out,
                                     rx, ry, rz, q, mu, theta,
                                     perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                     grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                     escale::T, f_scale, ::Val{L}, cap, ::Val{SET}, ::Val{STORE_BARE}, ::Val{TPA}) where {S,T,L,SET,STORE_BARE,TPA}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); mu = _const_ro(mu); theta = _const_ro(theta)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]))
    active = i != Int32(0)
    c000, g1c, g2c, g3c = _gather_mp_smem_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, nothing, Val(L), cap, Val(TPA))
    if active && sub == Int32(0)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
        qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz = _load_raw_multipole(q, mu, theta, i, T, Val(L))
        mui = (L >= 1 && mu !== nothing) ? (mx, my, mz) : nothing
        thi = (L >= 2 && theta !== nothing) ? (txx, tyy, tzz, txy, txz, tyz) : nothing
        _write_fused_mp_eft!(Epot, fx, fy, fz, fc_out, fc_scale, tx, ty, tz, phi_out, g1_out, g2_out, g3_out,
                             i, slot, qi, mui, thi, c000, g1, g2, g3, escale, f_scale, Val(L), Val(SET), Val(STORE_BARE))
    end
    return
end

function _gather_mp_eft_posq_smem_kernel!(Epot, fx, fy, fz, fc_out, fc_scale::Float32, tx, ty, tz,
                                          phi_out, g1_out, g2_out, g3_out,
                                          posq, mu_slot, mu, theta,
                                          perm, nsup::CuDeviceVector{Int32},
                                          grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bc,
                                          escale::T, f_scale, ::Val{L}, cap, ::Val{SET}, ::Val{STORE_BARE}, ::Val{TPA}) where {S,T,L,SET,STORE_BARE,TPA}
    mu !== nothing && (mu = _const_ro(mu))
    theta !== nothing && (theta = _const_ro(theta))
    perm !== nothing && (perm = _const_ro(perm))
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    i = perm !== nothing ? (@inbounds perm[slot]) : Int32(0)
    active = isfinite(xi) && (fc_out !== nothing || i != Int32(0))
    c000, g1c, g2c, g3c = _gather_mp_smem_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc, Val(L), cap, Val(TPA))
    if active && sub == Int32(0)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
        mui = if L >= 1
            if mu_slot !== nothing
                mx, my, mz, _ = _ldg_posq(mu_slot, slot)
                (mx, my, mz)
            elseif mu !== nothing && i != Int32(0)
                @inbounds (T(mu[1, i]), T(mu[2, i]), T(mu[3, i]))
            else
                nothing
            end
        else
            nothing
        end
        thi = (L >= 2 && theta !== nothing && i != Int32(0)) ?
              (@inbounds (T(theta[1, i]), T(theta[2, i]), T(theta[3, i]), T(theta[4, i]), T(theta[5, i]), T(theta[6, i]))) : nothing
        _write_fused_mp_eft!(Epot, fx, fy, fz, fc_out, fc_scale, tx, ty, tz, phi_out, g1_out, g2_out, g3_out,
                             i, slot, qi, mui, thi, c000, g1, g2, g3, escale, f_scale, Val(L), Val(SET), Val(STORE_BARE))
    end
    return
end

function _gather_mp_eft_global_kernel!(Epot, fx, fy, fz, tx, ty, tz,
                                       phi_out, g1_out, g2_out, g3_out,
                                       rx, ry, rz, q, mu, theta, order, n::Int32,
                                       grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       escale::T, f_scale, ::Val{L}, ::Val{SET}, ::Val{STORE_BARE}) where {S,T,L,SET,STORE_BARE}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); mu = _const_ro(mu); theta = _const_ro(theta)
    grid = _const_ro(grid); box = _const_ro(box)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > n && return
    Tr = eltype(rx); P = _stencil_order(stencil)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    i = _field_site_index(order, t)
    @inbounds u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
    k1, w1, dw1, d2w1, d3w1 = _mp_gather_stencil(stencil, u1, Val(L))
    k2, w2, dw2, d2w2, d3w2 = _mp_gather_stencil(stencil, u2, Val(L))
    k3 = _window_base(stencil, u3)
    c000, g1c, g2c, g3c = _gather_mp_contract(
        grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
        K1, K2, K3, K1 * K2, w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, Int32(0), Int32(P - 1), Val(L), Val(false))
    met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
    g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
    qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz = _load_raw_multipole(q, mu, theta, i, T, Val(L))
    mui = (L >= 1 && mu !== nothing) ? (mx, my, mz) : nothing
    thi = (L >= 2 && theta !== nothing) ? (txx, tyy, tzz, txy, txz, tyz) : nothing
    _write_fused_mp_eft!(Epot, fx, fy, fz, nothing, 0.0f0, tx, ty, tz, phi_out, g1_out, g2_out, g3_out,
                         i, Int32(0), qi, mui, thi, c000, g1, g2, g3, escale, f_scale, Val(L), Val(SET), Val(STORE_BARE))
    return
end

"""
    mesh_gather_multipole_eft!(Epot, fx, fy, fz, tx, ty, tz,
                               grid, rx, ry, rz, q, mu, theta, box, mesh, stencil;
                               order=nothing, perm=nothing, nsup=nothing, posq=nothing,
                               mu_slot=nothing, bc=nothing, sbh=nothing, set=true,
                               energy_scale=0.5, f_scale=1, fc_out=nothing, fc_scale=0.0,
                               store_bare_field=false, phi=nothing, g1=nothing, g2=nothing,
                               g3=nothing, launch=true)
    mesh_gather_multipole_eft!(solver::ElectrostaticsSolver, Epot, fx, fy, fz, tx, ty, tz,
                               rx, ry, rz, q, mu=nothing, theta=nothing; ...)

Fused `L ∈ {0, 1, 2}` multipole mesh gather directly computing conservative site
energies (`Epot`), Cartesian forces (`fx, fy, fz` or direct slot-ordered `fc_out`
`fc_i32`/`fc_i64`), and torques (`tx, ty, tz`) from register-resident potential
derivatives (`c000, g1, g2, g3`), eliminating the 160 B/atom intermediate DRAM
round-trip and second EFT kernel launch. Set `store_bare_field=true` to also write
`(phi, g1, g2, g3)`.
"""
function mesh_gather_multipole_eft!(Epot, fx, fy, fz, tx, ty, tz,
                                    grid::AbstractVector{T}, rx, ry, rz, q, mu, theta,
                                    box, mesh::NTuple{3,Integer}, stencil;
                                    order=nothing, perm=nothing, nsup=nothing,
                                    posq=nothing, mu_slot=nothing, bc=nothing, sbh=nothing,
                                    set::Bool=true, energy_scale::Real=0.5, f_scale::Real=1,
                                    fc_out=nothing, fc_scale::Real=0.0,
                                    store_bare_field::Bool=false,
                                    phi=nothing, g1=nothing, g2=nothing, g3=nothing,
                                    launch::Bool=true) where {T<:AbstractFloat}
    L = theta !== nothing ? 2 : ((mu !== nothing || mu_slot !== nothing) ? 1 : 0)
    _validate_multipole_stencil(stencil, L)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    N == 0 && return nothing
    K1, K2, K3 = Int32.(mesh)
    esc = T(energy_scale)
    fs = f_scale == 1 ? nothing : T(f_scale)
    sb = store_bare_field && (phi !== nothing || g1 !== nothing || g2 !== nothing || g3 !== nothing)
    if grid isa CuArray
        Lb = box isa Tuple ? T.(box) : box
        P = _stencil_order(stencil)
        bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
        nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
        need_perm = (fc_out === nothing) || (Epot !== nothing) || (tx !== nothing) || sb ||
                    (L >= 2 && theta !== nothing) || (L >= 1 && mu !== nothing && mu_slot === nothing)
        use_posq = posq !== nothing && eltype(posq) === NTuple{4,T} && nref >= 64 && length(posq) >= nref &&
                   (!need_perm || perm !== nothing)
        mu_sl = (use_posq && mu_slot !== nothing && eltype(mu_slot) === NTuple{4,T} && length(mu_slot) >= nref) ? mu_slot : nothing
        cap_max = _mesh_max_dyn_cap_int(T, P)
        can_smem = nsup !== nothing && (perm !== nothing || use_posq) && P <= 8
        fc_out !== nothing && !can_smem &&
            throw(ArgumentError("Direct fc_out mesh_gather_multipole_eft! requires slot data (nsup and perm/posq, P <= 8)."))
        nvox_act = can_smem ? _resolve_actual_nvox(sbh3, bc3, nsup, N, box, K1, K2, K3, P;
                                                   allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_max)) : nothing
        if (fc_out !== nothing) || (can_smem && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_max, nvox_act))
            nsmax = nref ÷ 64
            if nsmax > 0
                cap_i = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
                cap_i32 = Int32(cap_i); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
                use_tpa2 = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap_i, T) >= 2
                vTPA = use_tpa2 ? Val(2) : Val(1)
                thr = use_tpa2 ? GATHER_TPA2_THREADS : GATHER_SMEM_THREADS
                grid_c = _maybe_cpasync_grid(grid, K1)
                fcs = fc_out !== nothing ? _resolve_fc_scale(fc_out, fc_scale) : 0.0f0
                bc_use = (bc3 !== nothing && length(bc3[1]) >= nsmax) ? bc3 : nothing
                if use_posq
                    box_d = _prep_mesh_box(Lb, T, T)
                    perm_arg = need_perm ? perm : nothing
                    k = @cuda launch=false _gather_mp_eft_posq_smem_kernel!(
                        Epot, fx, fy, fz, fc_out, fcs, tx, ty, tz, phi, g1, g2, g3,
                        posq, mu_sl, mu, theta, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
                        esc, fs, Val(L), cap_i32, Val(set), Val(sb), vTPA)
                    _configure_mesh_smem!(k, shmem)
                    launch && k(Epot, fx, fy, fz, fc_out, fcs, tx, ty, tz, phi, g1, g2, g3,
                                posq, mu_sl, mu, theta, perm_arg, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use,
                                esc, fs, Val(L), cap_i32, Val(set), Val(sb), vTPA; threads=thr, blocks=nsmax, shmem)
                else
                    box_d = _prep_mesh_box(Lb, eltype(rx), T)
                    k = @cuda launch=false _gather_mp_eft_smem_kernel!(
                        Epot, fx, fy, fz, fc_out, fcs, tx, ty, tz, phi, g1, g2, g3,
                        rx, ry, rz, q, mu, theta, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
                        esc, fs, Val(L), cap_i32, Val(set), Val(sb), vTPA)
                    _configure_mesh_smem!(k, shmem)
                    launch && k(Epot, fx, fy, fz, fc_out, fcs, tx, ty, tz, phi, g1, g2, g3,
                                rx, ry, rz, q, mu, theta, perm, nsup, grid_c, box_d, K1, K2, K3, stencil,
                                esc, fs, Val(L), cap_i32, Val(set), Val(sb), vTPA; threads=thr, blocks=nsmax, shmem)
                end
                return nothing
            end
        end
        t, b = _launch1d(N, 128)
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        k = @cuda launch=false _gather_mp_eft_global_kernel!(
            Epot, fx, fy, fz, tx, ty, tz, phi, g1, g2, g3,
            rx, ry, rz, q, mu, theta, order, Int32(N), grid, box_d, K1, K2, K3, stencil,
            esc, fs, Val(L), Val(set), Val(sb))
        launch && k(Epot, fx, fy, fz, tx, ty, tz, phi, g1, g2, g3,
                    rx, ry, rz, q, mu, theta, order, Int32(N), grid, box_d, K1, K2, K3, stencil,
                    esc, fs, Val(L), Val(set), Val(sb); threads=t, blocks=b)
    else
        Tr = eltype(rx); P = _stencil_order(stencil)
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        k1k2 = K1 * K2
        @inbounds for i in Int32(1):Int32(N)
            u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
            k1, w1, dw1, d2w1, d3w1 = _mp_gather_stencil(stencil, u1, Val(L))
            k2, w2, dw2, d2w2, d3w2 = _mp_gather_stencil(stencil, u2, Val(L))
            k3 = _window_base(stencil, u3)
            c000, g1c, g2c, g3c = _gather_mp_contract(
                grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                K1, K2, K3, k1k2, w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, Int32(0), Int32(P - 1), Val(L), Val(false))
            g1v, g2v, g3v = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
            qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz = _load_raw_multipole(q, mu, theta, i, T, Val(L))
            mui = (L >= 1 && mu !== nothing) ? (mx, my, mz) : nothing
            thi = (L >= 2 && theta !== nothing) ? (txx, tyy, tzz, txy, txz, tyz) : nothing
            _write_fused_mp_eft!(Epot, fx, fy, fz, nothing, 0.0f0, tx, ty, tz, phi, g1, g2, g3,
                                 i, Int32(0), qi, mui, thi, c000, g1v, g2v, g3v, esc, fs, Val(L), Val(set), Val(sb))
        end
    end
    return nothing
end

function mesh_gather_multipole_eft!(s::ElectrostaticsSolver{T}, Epot, fx, fy, fz, tx, ty, tz,
                                    rx, ry, rz, q, mu=nothing, theta=nothing;
                                    geom=nothing, order=s.identity_order, perm=nothing, nsup=nothing,
                                    posq=nothing, mu_slot=nothing, bc=nothing, sbh=nothing,
                                    set::Bool=true, energy_scale::Real=0.5, f_scale::Real=1,
                                    fc_out=nothing, fc_scale::Real=0.0,
                                    store_bare_field::Bool=false,
                                    phi=nothing, g1=nothing, g2=nothing, g3=nothing,
                                    launch::Bool=true) where {T}
    return mesh_gather_multipole_eft!(Epot, fx, fy, fz, tx, ty, tz,
                                      s.ws.grid_flat, rx, ry, rz, q, mu, theta,
                                      _solver_box(s, geom, T), s.ws.mesh, s.stencil;
                                      order, perm, nsup, posq, mu_slot, bc, sbh, set,
                                      energy_scale, f_scale, fc_out, fc_scale,
                                      store_bare_field, phi, g1, g2, g3, launch)
end
