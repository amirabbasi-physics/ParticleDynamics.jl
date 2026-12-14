# =========================
#   Zero-LJ (CoulombOnly) Cluster Separation & Multi-Role Dual-Cutoff Travel Budgets
# =========================
# 100% system-agnostic (zero water/TIP3P hardcoding): detects zero-LJ atom types directly from
# `epsilon_pair` or the flat LJ table, separates zero-LJ (`Q`) and LJ-active (`LJ`) atoms into
# compact pure-Q / pure-LJ clusters within each super-cluster (`role_sort`), maintains exact
# per-cluster / per-J_4 / per-super-cluster LJ metadata (`cluster_has_lj`, `sc_has_lj`), and
# provides 2-role / 3-role displacement triggers + inline role-radius helpers for `ListBuild` & `ListPrune`.

"""
    lj_active_type_mask(epsilon_pair::AbstractMatrix) -> Vector{Bool}
    lj_active_type_mask(table::AbstractVector{<:NTuple{4,<:Real}}, ntypes::Integer) -> Vector{Bool}

System-agnostic detector of LJ-active atom types (`true` iff type `t` has any nonzero
Lennard-Jones interaction across row or column `t`). Works for any system with zero-LJ sites
(water H, polarizable shells, Drude particles, dummy sites).
"""
function lj_active_type_mask(epsilon_pair::AbstractMatrix)
    n = size(epsilon_pair, 1)
    size(epsilon_pair, 2) == n || throw(DimensionMismatch("epsilon_pair must be square (got $(size(epsilon_pair)))."))
    mask = falses(n)
    @inbounds for a in 1:n
        act = false
        for b in 1:n
            if epsilon_pair[a, b] != 0 || epsilon_pair[b, a] != 0
                act = true
                break
            end
        end
        mask[a] = act
    end
    return Vector{Bool}(mask)
end

function lj_active_type_mask(table::AbstractVector{<:NTuple{4,<:Real}}, ntypes::Integer)
    n = Int(ntypes)
    length(table) >= n * n || throw(DimensionMismatch("LJ table length $(length(table)) < $(n * n)."))
    mask = falses(n)
    @inbounds for a in 1:n
        act = false
        for b in 1:n
            c6, c12, _, esh = table[(a - 1) * n + b]
            c6b, c12b, _, eshb = table[(b - 1) * n + a]
            if c6 != 0 || c12 != 0 || esh != 0 || c6b != 0 || c12b != 0 || eshb != 0
                act = true
                break
            end
        end
        mask[a] = act
    end
    return Vector{Bool}(mask)
end

"""
    DualRCRoleConfig{T}

Immutable device-ready configuration for 2-role or 3-role dual-cutoff (`r_coul < r_lj`)
pair-list travel budgets and conservative cluster-pair squared radii:
- Role `0` (`Q`, zero-LJ): interacts only up to `r_coul` with displacement budgets `(b0, p0)`.
- Role `1` (`LJ_1`, LJ-active): interacts up to `r_lj` with roles `1, 2` and `r_coul` with `0`.
- Role `2` (`LJ_2`, optional slower LJ-active): independent budgets `(b2, p2)` (`b2 == b1` for 2-role).

Cluster-level conservative radii `(E, M, L)` guarantee zero missed pairs even for mixed clusters:
`E = r_E`, `M = max(r_E, r_M)`, `L = max(r_E, r_M, r_L)`.
"""
struct DualRCRoleConfig{T}
    active::Bool
    nroles::Int32
    r_coul::T
    r_lj::T
    b_build::NTuple{3,T}
    b_prune::NTuple{3,T}
    rl2_E::T; rl2_M::T; rl2_L::T
    rp2_E::T; rp2_M::T; rp2_L::T
    rp_E::T;  rp_M::T;  rp_L::T
end

"""
    dual_rc_role_config(T, r_coul, r_lj; skin_Q, skin_LJ=skin_Q, skin_LJ2=skin_LJ,
                        pbuf_Q=0.5*skin_Q, pbuf_LJ=0.5*skin_LJ, pbuf_LJ2=0.5*skin_LJ2,
                        nroles=2) -> DualRCRoleConfig{T}

Build a verified multi-role dual-cutoff travel-budget descriptor with half-skin rebuild triggers
`b_r = skin_r / 2` and half-buffer prune triggers `p_r = pbuf_r / 2`.
"""
function dual_rc_role_config(::Type{T}, r_coul::Real, r_lj::Real;
                             skin_Q::Real, skin_LJ::Real=skin_Q, skin_LJ2::Real=skin_LJ,
                             pbuf_Q::Real=0.5 * skin_Q, pbuf_LJ::Real=0.5 * skin_LJ,
                             pbuf_LJ2::Real=0.5 * skin_LJ2, nroles::Integer=2) where {T}
    nr = Int32(nroles)
    (nr == Int32(2) || nr == Int32(3)) || throw(ArgumentError("DualRCRoleConfig nroles must be 2 or 3 (got $nroles)."))
    rc = Float64(r_coul); rlj = Float64(r_lj)
    (rc >= 0.0 && rlj >= rc) || throw(ArgumentError("DualRCRoleConfig requires 0 <= r_coul <= r_lj (got $rc, $rlj)."))
    s0 = Float64(skin_Q); s1 = Float64(skin_LJ); s2 = nr == Int32(3) ? Float64(skin_LJ2) : s1
    p0 = Float64(pbuf_Q); p1 = Float64(pbuf_LJ); p2 = nr == Int32(3) ? Float64(pbuf_LJ2) : p1
    (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0 &&
     0.0 <= p0 <= s0 && 0.0 <= p1 <= s1 && 0.0 <= p2 <= s2) ||
        throw(ArgumentError("DualRCRoleConfig requires 0 <= pbuf_r <= skin_r for all roles."))
    b0 = 0.5 * s0; b1 = 0.5 * s1; b2 = 0.5 * s2
    q0 = 0.5 * p0; q1 = 0.5 * p1; q2 = 0.5 * p2
    b_lj_max = max(b1, b2); q_lj_max = max(q1, q2)
    rE = rc + 2.0 * b0
    rM = max(rE, rc + b0 + b_lj_max)
    rL = max(rM, rlj + 2.0 * b_lj_max)
    pE = rc + 2.0 * q0
    pM = max(pE, rc + q0 + q_lj_max)
    pL = max(pM, rlj + 2.0 * q_lj_max)
    return DualRCRoleConfig{T}(
        rlj > rc, nr, T(rc), T(rlj),
        (T(b0), T(b1), T(b2)), (T(q0), T(q1), T(q2)),
        T(rE * rE), T(rM * rM), T(rL * rL),
        T(pE * pE), T(pM * pM), T(pL * pL),
        T(pE), T(pM), T(pL),
    )
end

@inline function role_pair_list_r(cfg::DualRCRoleConfig{T}, ri::Int32, rj::Int32) where {T}
    rc = ((ri > Int32(0)) & (rj > Int32(0))) ? cfg.r_lj : cfg.r_coul
    bi = ri == Int32(0) ? cfg.b_build[1] : (ri == Int32(1) ? cfg.b_build[2] : cfg.b_build[3])
    bj = rj == Int32(0) ? cfg.b_build[1] : (rj == Int32(1) ? cfg.b_build[2] : cfg.b_build[3])
    return rc + bi + bj
end

@inline function role_pair_prune_r(cfg::DualRCRoleConfig{T}, ri::Int32, rj::Int32) where {T}
    rc = ((ri > Int32(0)) & (rj > Int32(0))) ? cfg.r_lj : cfg.r_coul
    pi = ri == Int32(0) ? cfg.b_prune[1] : (ri == Int32(1) ? cfg.b_prune[2] : cfg.b_prune[3])
    pj = rj == Int32(0) ? cfg.b_prune[1] : (rj == Int32(1) ? cfg.b_prune[2] : cfg.b_prune[3])
    return rc + pi + pj
end

function build_role_of_type(has_lj_h::AbstractVector{UInt8}; role2_types=nothing)
    n = length(has_lj_h)
    roles = Vector{UInt8}(undef, max(n, 1))
    @inbounds for a in 1:n
        roles[a] = has_lj_h[a] != UInt8(0) ? UInt8(1) : UInt8(0)
    end
    n == 0 && (roles[1] = UInt8(0))
    if role2_types !== nothing
        for a in role2_types
            ai = Int(a)
            if 1 <= ai <= n && has_lj_h[ai] != UInt8(0)
                @inbounds roles[ai] = UInt8(2)
            end
        end
    end
    return roles
end

# ---------- Role-Aware 64-Atom Super-Cluster Spatial Sort (Zero-LJ / LJ-Active Separation) ----------
# Partitions `n <= 64` atoms into compact 3D pure-LJ clusters (`0 .. k_lj-1`) and pure-Q clusters
# (`k_lj .. 7`): 0 mixed clusters whenever `cld(n_lj,8) + cld(n_q,8) <= 8`, and at most 1 spatially
# compact mixed boundary cluster (high-x LJ meeting high-x Q, ordered LJ-first) when full (`n >= 57`).
@inline function _role_sort64_assign!(s_g, s_k, s_i, s_ay, s_az, s_w0, n::Int32,
                                      ax::T, lj_t::Int32, t::Int32) where {T}
    @inbounds begin
        g1 = t >= n ? Int32(2) : (Int32(1) - lj_t)
        k1 = t >= n ? T(Inf) : (lj_t != Int32(0) ? ax : -ax)
        g1, _, orig = _bitonic_sort64!(s_g, s_k, s_i, g1, k1, t, t)
        blj = vote_ballot_sync(0xffffffff, g1 == Int32(0))
        t == Int32(0) && (s_w0[1] = Int32(count_ones(blj)))
        t == Int32(32) && (s_g[1] = Int32(count_ones(blj)))
        sync_threads()
        n_lj = s_w0[1] + s_g[1]
        sync_threads()

        n_q = n - n_lj
        k_lj = (n_lj + Int32(7)) >> Int32(3)
        k_q = (n_q + Int32(7)) >> Int32(3)
        pure_pad = (k_lj + k_q) <= Int32(8)
        rem_lj = n_lj & Int32(7)
        q_bnd = (!pure_pad && rem_lj != Int32(0)) ? (Int32(8) - rem_lj) : Int32(0)
        lj_full = pure_pad ? n_lj : (n_lj - rem_lj)
        lj_h0 = lj_full >= Int32(16) ? (((lj_full + Int32(7)) >> Int32(4)) << Int32(3)) : lj_full
        q_start = n_lj + q_bnd
        n_q_pure = n - q_start
        q_h0 = n_q_pure >= Int32(16) ? (((n_q_pure + Int32(7)) >> Int32(4)) << Int32(3)) : n_q_pure

        g2 = t >= n ? Int32(6) :
             (t < lj_h0 ? Int32(0) :
             (t < lj_full ? Int32(1) :
             (t < n_lj ? Int32(2) :
             (t < q_start ? Int32(3) :
             (t < q_start + q_h0 ? Int32(4) : Int32(5))))))
        ay_o = t < n ? s_ay[orig + Int32(1)] : T(Inf)
        _, _, orig = _bitonic_sort64!(s_g, s_k, s_i, g2, ay_o, orig, t)

        lj_y0 = lj_h0 >= Int32(16) ? (((lj_h0 + Int32(7)) >> Int32(4)) << Int32(3)) : lj_h0
        lj_rem = lj_full - lj_h0
        lj_y1 = lj_rem >= Int32(16) ? (lj_h0 + (((lj_rem + Int32(7)) >> Int32(4)) << Int32(3))) : lj_full
        q_y0 = q_h0 >= Int32(16) ? (q_start + (((q_h0 + Int32(7)) >> Int32(4)) << Int32(3))) : (q_start + q_h0)
        q_rem = n - (q_start + q_h0)
        q_y1 = q_rem >= Int32(16) ? (q_start + q_h0 + (((q_rem + Int32(7)) >> Int32(4)) << Int32(3))) : n

        g3 = t >= n ? Int32(10) :
             (t < lj_y0 ? Int32(0) :
             (t < lj_h0 ? Int32(1) :
             (t < lj_y1 ? Int32(2) :
             (t < lj_full ? Int32(3) :
             (t < n_lj ? Int32(4) :
             (t < q_start ? Int32(5) :
             (t < q_y0 ? Int32(6) :
             (t < q_start + q_h0 ? Int32(7) :
             (t < q_y1 ? Int32(8) : Int32(9))))))))))
        az_o = t < n ? s_az[orig + Int32(1)] : T(Inf)
        _, _, orig = _bitonic_sort64!(s_g, s_k, s_i, g3, az_o, orig, t)

        s_i[t + Int32(1)] = Int32(-1)
        sync_threads()
        if t < n
            dst = (pure_pad && t >= n_lj) ? (k_lj * Int32(CLUSTER) + (t - n_lj)) : t
            s_i[dst + Int32(1)] = orig
        end
        sync_threads()
        return s_i[t + Int32(1)]
    end
end

# ---------- Exact Per-Cluster / Per-J_4 / Per-Super-Cluster LJ Activity Metadata ----------
# `cluster_has_lj[c]::UInt8`: for C_8, bit 0 = J_4#0 (0..3) has LJ, bit 1 = J_4#1 (4..7) has LJ
# (so `!= 0` iff C_8 cluster has any LJ); for C_4, bit 0 = C_4 cluster has any LJ.
# `sc_has_lj[S]::UInt8`: 8-bit mask where bit `k` is 1 iff cluster `k ∈ 0..7` of super-cluster `S` has LJ.
function _compute_cluster_lj_meta_kernel!(cluster_has_lj, sc_has_lj, slot_role,
                                          perm, typ, has_lj_t, role_of_type, counts,
                                          ::Val{C4}) where {C4}
    S = blockIdx().x
    t = threadIdx().x - Int32(1)
    @inbounds begin
        sup = C4 ? Int32(SUPER_C4) : Int32(SUPER)
        s = (S - Int32(1)) * sup + t + Int32(1)
        if S > counts[CL_NS]
            t < Int32(CLUSTER) && (cluster_has_lj[(S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)] = UInt8(0))
            slot_role[s] = UInt8(0)
            t == Int32(0) && (sc_has_lj[S] = UInt8(0))
            return
        end
        pi = perm[s]
        has_lj = false
        r_u8 = UInt8(0)
        if pi != Int32(0)
            ty = typ[pi]
            has_lj = has_lj_t[ty] != UInt8(0)
            r_u8 = role_of_type[ty]
        end
        slot_role[s] = r_u8
        bal = vote_ballot_sync(0xffffffff, has_lj)
        if C4
            if t < Int32(CLUSTER)
                c_lj = ((bal >> (t << Int32(2))) & UInt32(0xf)) != UInt32(0)
                cluster_has_lj[(S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)] = c_lj ? UInt8(1) : UInt8(0)
            end
            if t == Int32(0)
                sm = UInt8(0)
                for k in Int32(0):Int32(7)
                    (((bal >> (k << Int32(2))) & UInt32(0xf)) != UInt32(0)) && (sm |= UInt8(1) << k)
                end
                sc_has_lj[S] = sm
            end
        else
            sh_b = CuStaticSharedArray(UInt32, 2)
            lane = t & Int32(31); wid = t >> Int32(5)
            lane == Int32(0) && (sh_b[wid + Int32(1)] = bal)
            sync_threads()
            if t < Int32(CLUSTER)
                w = sh_b[(t >> Int32(2)) + Int32(1)]
                off8 = (t & Int32(3)) << Int32(3)
                b0 = ((w >> off8) & UInt32(0x0f)) != UInt32(0)
                b1 = ((w >> (off8 + Int32(4))) & UInt32(0x0f)) != UInt32(0)
                cluster_has_lj[(S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)] =
                    (b0 ? UInt8(1) : UInt8(0)) | (b1 ? UInt8(2) : UInt8(0))
            end
            if t == Int32(0)
                w0 = sh_b[1]; w1 = sh_b[2]
                sm = UInt8(0)
                for k in Int32(0):Int32(3)
                    (((w0 >> (k << Int32(3))) & UInt32(0xff)) != UInt32(0)) && (sm |= UInt8(1) << k)
                    (((w1 >> (k << Int32(3))) & UInt32(0xff)) != UInt32(0)) && (sm |= UInt8(1) << (k + Int32(4)))
                end
                sc_has_lj[S] = sm
            end
        end
    end
    return
end

function _update_cluster_lj_meta!(L::ClusterPairList, typ, has_lj_t, role_of_type)
    L.NSmax > 0 || return nothing
    is_c4 = L.c_size == Int32(4)
    th = is_c4 ? SUPER_C4 : SUPER
    @cuda threads=th blocks=L.NSmax _compute_cluster_lj_meta_kernel!(
        L.cluster_has_lj, L.sc_has_lj, L.slot_role, L.perm, typ, has_lj_t, role_of_type, L.counts, Val(is_c4))
    return nothing
end

# ---------- Multi-Role (2-Role / 3-Role) Displacement Trigger Kernel ----------

function _role_displacement_kernel!(flags, rx, ry, rz, rx0, ry0, rz0, px0, py0, pz0,
                                    typ, role_of_type, box,
                                    b_build::NTuple{3,T}, b_prune::NTuple{3,T}) where {T}
    tri = _is_triclinic_box(box)
    Lx, Ly, Lz = _box_lengths_T(T, box)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    rb = 0.0f0; rp = 0.0f0
    typ_c = CUDA.Const(typ); role_c = CUDA.Const(role_of_type)
    @inbounds if i <= length(rx)
        Tr = eltype(rx)
        r_id = role_c[typ_c[i]]
        bb = r_id == UInt8(0) ? b_build[1] : (r_id == UInt8(1) ? b_build[2] : b_build[3])
        bp = r_id == UInt8(0) ? b_prune[1] : (r_id == UInt8(1) ? b_prune[2] : b_prune[3])
        tb2 = bb * bb; tp2 = bp * bp
        x = rx[i]; y = ry[i]; z = rz[i]
        dx1 = T(x - Tr(rx0[i])); dy1 = T(y - Tr(ry0[i])); dz1 = T(z - Tr(rz0[i]))
        dx2 = T(x - Tr(px0[i])); dy2 = T(y - Tr(py0[i])); dz2 = T(z - Tr(pz0[i]))
        if tri
            bt = Definitions.triclinic_box_from_geom(box, T)
            dx1, dy1, dz1 = Definitions.triclinic_delta(bt, dx1, dy1, dz1)
            rb = Float32(_ratio(muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1)), tb2))
            isfinite(rb) || (rb = Inf32)
            dx2, dy2, dz2 = Definitions.triclinic_delta(bt, dx2, dy2, dz2)
            rp = Float32(_ratio(muladd(dx2, dx2, muladd(dy2, dy2, dz2 * dz2)), tp2))
        else
            dx1 = _mic(dx1, Lx); dy1 = _mic(dy1, Ly); dz1 = _mic(dz1, Lz)
            rb = Float32(_ratio(muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1)), tb2))
            isfinite(rb) || (rb = Inf32)
            dx2 = _mic(dx2, Lx); dy2 = _mic(dy2, Ly); dz2 = _mic(dz2, Lz)
            rp = Float32(_ratio(muladd(dx2, dx2, muladd(dy2, dy2, dz2 * dz2)), tp2))
        end
    end
    ra = _warp_max(max(rb, rp)); rb = _warp_max(rb)
    sh = CuStaticSharedArray(Float32, (2, 32))
    lane = (threadIdx().x - Int32(1)) & Int32(31); w = (threadIdx().x - Int32(1)) >> Int32(5)
    if lane == Int32(0)
        @inbounds sh[1, w + 1] = ra
        @inbounds sh[2, w + 1] = rb
    end
    sync_threads()
    if w == Int32(0)
        nw = (blockDim().x + Int32(31)) >> Int32(5)
        a = lane < nw ? (@inbounds sh[1, lane + 1]) : 0.0f0
        c = lane < nw ? (@inbounds sh[2, lane + 1]) : 0.0f0
        a = _warp_max(a); c = _warp_max(c)
        if lane == Int32(0)
            CUDA.atomic_max!(pointer(flags, 1), reinterpret(UInt32, a))
            CUDA.atomic_max!(pointer(flags, 2), reinterpret(UInt32, c))
        end
    end
    return
end

# ---------- Shared Inline Helpers for Role-Aware ListBuild & ListPrune ----------

@inline function _dualrc_rp2_pad(rp::Float32, Lmax::Float32, mr::Float32, smr::Float32)
    rp2 = rp * rp
    rp2_s = rp2 + eps(Float32) * (32.0f0 * rp * Lmax + 32.0f0 * rp2)
    rp2_dot = rp2_s + eps(Float32) * 32.0f0 * (mr + rp2_s + 2.0f0 * rp * smr)
    rp2_rej = rp2_dot + eps(Float32) * 64.0f0 * (mr + rp2_dot + rp * Lmax)
    return rp2_s, rp2_dot, rp2_rej
end

@inline function _init_prune_smeta!(smeta, ssh, swcnt, sh_ctl, rp_L::Float32, rp_E::Float32, rp_M::Float32,
                                    Lx::Float32, Ly::Float32, Lz::Float32, ::Val{ROLE}) where {ROLE}
    @inbounds begin
        Lmax = max(Lx, Ly, Lz)
        mr = _fmax(smeta[5], smeta[6])
        smr = Base.sqrt_llvm(mr)
        rsL, rdL, rjL = _dualrc_rp2_pad(rp_L, Lmax, mr, smr)
        _sts_v4f32!(ssh, Int32(33), (Lx, Ly, Lz, rdL))
        smeta[4] = rsL; smeta[5] = rdL; smeta[6] = rjL
        if ROLE
            _, rdE, rjE = _dualrc_rp2_pad(rp_E, Lmax, mr, smr)
            _, rdM, rjM = _dualrc_rp2_pad(rp_M, Lmax, mr, smr)
            smeta[7] = rdE; smeta[8] = rjE; smeta[9] = rdM; smeta[10] = rjM
        end
        sh_ctl[4] = swcnt[1] | swcnt[2] | swcnt[3] | swcnt[4] | swcnt[5] | swcnt[6] | swcnt[7] | swcnt[8]
    end
    return nothing
end

@inline function _role_pick_r2(lj_a::Bool, lj_b::Bool, rL::T, rM::T, rE::T, ::Val{ROLE}) where {T,ROLE}
    ROLE || return rL
    return (lj_a & lj_b) ? rL : ((lj_a | lj_b) ? rM : rE)
end

function _uniform_active_rc2(::Type{T}, ljp_host::Vector{NTuple{4,T}}) where {T}
    ref = zero(T)
    @inbounds for e in ljp_host
        if e[1] != zero(T) || e[2] != zero(T) || e[4] != zero(T)
            e[3] > zero(T) || return zero(T)
            if ref == zero(T)
                ref = e[3]
            elseif !isapprox(Float64(e[3]), Float64(ref); rtol=1e-6, atol=0.0)
                return zero(T)
            end
        end
    end
    return ref
end

# Engine-level auto-resolution of `DualRCRoleConfig` and `role_sort`
function _init_dual_roles(::Type{T}, has_zero_lj::Bool, same_rc::Bool, coulomb_on::Bool,
                          coul_rc2::T, lrc2u::T, skin::Real, prune_buffer::Real,
                          has_lj_h::Vector{UInt8}, dual_roles_arg, role_sort_arg,
                          role2_types) where {T}
    role_of_type_h = build_role_of_type(has_lj_h; role2_types=role2_types)
    role_of_type = CuVector{UInt8}(role_of_type_h)
    coul_lt_lj = coulomb_on && !same_rc && (Float64(lrc2u) > Float64(coul_rc2) > 0.0)
    cfg = if dual_roles_arg isa DualRCRoleConfig{T}
        dual_roles_arg
    elseif dual_roles_arg isa DualRCRoleConfig
        dual_rc_role_config(T, dual_roles_arg.r_coul, dual_roles_arg.r_lj;
                            skin_Q=2.0 * Float64(dual_roles_arg.b_build[1]),
                            skin_LJ=2.0 * Float64(dual_roles_arg.b_build[2]),
                            skin_LJ2=2.0 * Float64(dual_roles_arg.b_build[3]),
                            pbuf_Q=2.0 * Float64(dual_roles_arg.b_prune[1]),
                            pbuf_LJ=2.0 * Float64(dual_roles_arg.b_prune[2]),
                            pbuf_LJ2=2.0 * Float64(dual_roles_arg.b_prune[3]),
                            nroles=dual_roles_arg.nroles)
    elseif coul_lt_lj && has_zero_lj
        dual_rc_role_config(T, sqrt(Float64(coul_rc2)), sqrt(Float64(lrc2u));
                            skin_Q=Float64(skin), skin_LJ=Float64(skin),
                            pbuf_Q=Float64(prune_buffer), pbuf_LJ=Float64(prune_buffer),
                            nroles=(role2_types === nothing ? 2 : 3))
    else
        nothing
    end
    rsort = if role_sort_arg === :auto
        coul_lt_lj && has_zero_lj
    else
        Bool(role_sort_arg) && has_zero_lj
    end
    return cfg, role_of_type, rsort
end

function _enqueue_decide_disp!(eng, rx, ry, rz)
    L = eng.list; T = eltype(L.rx0); th, bl = _launch1(L.N)
    dr = eng.dual_roles
    typ = (dr !== nothing && dr.active) ? _seg_typ_arg(eng) : nothing
    if typ !== nothing && length(eng.role_of_type) > 0
        @cuda threads=th blocks=bl _role_displacement_kernel!(
            L.flags, rx, ry, rz, L.rx0, L.ry0, L.rz0, L.px0, L.py0, L.pz0,
            typ, eng.role_of_type, L.geom, dr.b_build, dr.b_prune)
    else
        @cuda threads=th blocks=bl _displacement_kernel!(
            L.flags, rx, ry, rz, L.rx0, L.ry0, L.rz0, L.px0, L.py0, L.pz0,
            L.geom, T(eng.skin / 2)^2, T(eng.prune_buffer / 2)^2)
    end
    return nothing
end
