# Device-resident pressure control.
#
# An isotropic C-rescale event (Bernetti & Bussi 2020, the formulation of
# `SimulationCore.stochastic_cell_rescale!`) runs as device kernels inside the
# captured step graph, every `interval` steps, with no host synchronization:
#
#   1. at the end of every sampled step (forces and positions agree there): the
#      configurational virial trace without the constraint part, minus the
#      intramolecular term Σ_i (r_i − R_M)·F_i of every rigid water (molecular virial),
#      overwritten into the barostat buffer; the step before an event is sampled;
#   2. one thread: P = N kT/V + W/(3V), λ' = λ + h κλ/(2τ)(P − P0 + kT/(2V)) +
#      √h √(kT κ/(2τ)) R with a Philox Gaussian keyed on the event counter, the
#      scale s = ∛(λ'²/V), the new box written into the device geometry;
#   3. molecular scaling (waters translated with their centres of mass, other
#      particles scaled), wrapped and unwrapped coordinates;
#   4. the mesh influence function at the new box.
#
# Exact (displacement-triggered) lists are rebuilt after every cell change: the displacement
# check measures motion in the current box only, and a contraction can bring a pair from
# outside the list radius inside the cutoff while every particle stays within half the skin.
# The event moves the list references a quarter box away, so the
# step's decision rebuilds. Buffered lists (fixed intervals) keep their list across scaling,
# as GROMACS does; their error is bounded statistically, not by the displacement check. The
# pair kernels image every pair with the current device box.
#
# The event sits after the drift and the position constraints and before the list
# decision and the force evaluation of the step, so the forces of the step are at the
# scaled positions (GROMACS order: scale after the update). Velocities are not scaled.
# Host mirrors of the box are refreshed at host boundaries only.

const _BARO_W = 1        # virial accumulator (reset after each event)
const _BARO_S = 2        # scale factor of the last event
const _BARO_EVENTS = 3   # events so far
const _BARO_P = 4        # last instantaneous pressure (molecular)
const _BARO_DV = 5       # accumulated volume change
const _BARO_REF = 6      # 6:8 box lengths at the last host setup (grid validity)
const _BARO_LEN = 8
const _BARO_STREAM = UInt32(0x50524553)   # Philox stream of the barostat ("PRES")
const DN_BAROSTAT_ERROR = Int64(-31)      # latched: nonpositive volume or grid limit exceeded

struct DeviceCRescale
    pressure::Float64
    kT::Float64
    compressibility::Float64
    tau::Float64
    h::Float64          # elapsed time per event (interval·dt)
    seed::UInt64
    units::Float64      # scaled units: molecules (each rigid water and constraint cluster once)
    interval::Int
    buf::CuVector{Float64}
    waters::Any         # (atoms, inverse_masses) of the rigid waters, or nothing
    clusters::Any       # ConstraintClusters.ConstraintClusterWorkspace, or nothing
    in_water::Any       # per-particle mask of all rigid-water + cluster atoms, or nothing
    unwrap::Any         # unwrapped coordinates (tuple), or nothing
end

function DeviceCRescale(st, cr, interval::Integer, dt)
    rw = st.rigid_water
    cc = st.constraint_clusters
    buf = CUDA.zeros(Float64, _BARO_LEN)
    copyto!(view(buf, _BARO_REF:_BARO_REF+2), Float64.(collect(st.box3)))
    copyto!(view(buf, _BARO_EVENTS:_BARO_EVENTS), Float64[cr.events])
    in_mol = (rw !== nothing && cc !== nothing) ? (rw.in_water .| cc.in_cluster) :
             (rw !== nothing ? rw.in_water : (cc !== nothing ? cc.in_cluster : nothing))
    return DeviceCRescale(cr.pressure, cr.kT, cr.compressibility, cr.tau, Float64(interval) * Float64(dt), cr.seed,
        Float64(SC.scaled_units(st)), Int(interval), buf,
        rw === nothing ? nothing : (rw.workspace.atoms, rw.workspace.inverse_masses),
        cc === nothing ? nothing : cc.workspace,
        in_mol,
        st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap))
end

# ---- 1. molecular virial -------------------------------------------------------------
function _baro_zero_kernel!(buf)
    @inbounds buf[_BARO_W] = 0.0
    return nothing
end

function _baro_rows_kernel!(buf, virial, fx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    w = 0.0
    if i <= size(virial, 1)
        @inbounds begin
            vb = _find(fx, Val(:vbond))   # bonded rows (feature), never the constraint rows
            w = _obs_virial(vb, virial, i, 1) + _obs_virial(vb, virial, i, 2) + _obs_virial(vb, virial, i, 3)
        end
    end
    w = _block_sum(w)
    threadIdx().x == 1 && CUDA.@atomic buf[_BARO_W] += w
    return nothing
end

function _baro_water_kernel!(buf, rx, ry, rz, fx, fy, fz, atoms, inverse_masses, geom)
    T = eltype(rx)
    box = Definitions.box_lengths(geom, Val(3))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(atoms)
        @inbounds begin
            ids = atoms[i]; w = inverse_masses[i]
            raw = RWC._load_water(rx, ry, rz, ids)
            x = RWC.local_water(raw, raw[1], box)
            m1 = one(T) / w[1]; m2 = one(T) / w[2]; m3 = one(T) / w[3]
            c = (m1 * x[1] + m2 * x[2] + m3 * x[3]) / (m1 + m2 + m3)
            for k in 1:3
                j = ids[k]; d = x[k] - c
                acc += Float64(d[1]) * Float64(fx[j]) + Float64(d[2]) * Float64(fy[j]) + Float64(d[3]) * Float64(fz[j])
            end
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && CUDA.@atomic buf[_BARO_W] -= acc
    return nothing
end

function _baro_star_cluster_kernel!(buf, r, f, topo, invm, geom)
    rx, ry, rz = r; fx, fy, fz = f
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    L = Definitions.box_lengths(geom, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(c_idx)
        @inbounds begin
            ic = c_idx[i]; k = k_bonds[i]
            mc = 1.0 / inv_mc[i]
            rc = CC._load3(rx, ry, rz, ic)
            fc = CC._load3(fx, fy, fz, ic)
            mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

            j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
            x1 = CC._mic3(CC._load3(rx, ry, rz, j1) - rc, L64)
            mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

            j2 = ic; x2 = x1
            if k >= Int32(2)
                j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
                x2 = CC._mic3(CC._load3(rx, ry, rz, j2) - rc, L64)
                mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
            end
            j3 = ic; x3 = x1
            if k >= Int32(3)
                j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
                x3 = CC._mic3(CC._load3(rx, ry, rz, j3) - rc, L64)
                mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
            end
            j4 = ic; x4 = x1
            if k >= Int32(4)
                j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
                x4 = CC._mic3(CC._load3(rx, ry, rz, j4) - rc, L64)
                mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
            end
            com = CC.SVector{3,Float64}(cx / mtot, cy / mtot, cz / mtot)
            acc = CC._dot3(-com, fc) + CC._dot3(x1 - com, CC._load3(fx, fy, fz, j1))
            k >= Int32(2) && (acc += CC._dot3(x2 - com, CC._load3(fx, fy, fz, j2)))
            k >= Int32(3) && (acc += CC._dot3(x3 - com, CC._load3(fx, fy, fz, j3)))
            k >= Int32(4) && (acc += CC._dot3(x4 - com, CC._load3(fx, fy, fz, j4)))
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_general_cluster_kernel!(buf, r, f, gtopo, gbufs, geom)
    rx, ry, rz = r; fx, fy, fz = f
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    L = Definitions.box_lengths(geom, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    acc = 0.0
    if g <= length(atom_off)
        @inbounds begin
            a0 = Int(atom_off[g]); na = Int(atom_len[g])
            ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
            mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
            for k in 2:na
                p = Int(parent[a0 + k])
                jk = atoms[a0 + k]; jp = atoms[a0 + p]
                xk = ox[a0 + p] + CC._mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
                yk = oy[a0 + p] + CC._mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
                zk = oz[a0 + p] + CC._mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
                ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
                mk = 1.0 / inv_mass[a0 + k]
                mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
            end
            cx /= mtot; cy /= mtot; cz /= mtot
            for k in 1:na
                j = atoms[a0 + k]
                acc += (ox[a0 + k] - cx) * Float64(fx[j]) +
                       (oy[a0 + k] - cy) * Float64(fy[j]) +
                       (oz[a0 + k] - cz) * Float64(fz[j])
            end
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

# Block sum of one Float64 per thread (blockDim ≤ 1024, multiple of 32).
@inline function _block_sum(x::Float64)
    lane = (threadIdx().x - 1) % 32; wid = (threadIdx().x - 1) ÷ 32
    for off in (16, 8, 4, 2, 1)
        x += CUDA.shfl_down_sync(0xffffffff, x, off)
    end
    sh = CuStaticSharedArray(Float64, 32)
    lane == 0 && (@inbounds sh[wid + 1] = x)
    sync_threads()
    nw = (blockDim().x + 31) ÷ 32
    x = (threadIdx().x <= nw) ? (@inbounds sh[threadIdx().x]) : 0.0
    if wid == 0
        for off in (16, 8, 4, 2, 1)
            x += CUDA.shfl_down_sync(0xffffffff, x, off)
        end
    end
    return x
end

# ---- 2. the event (one thread) -----------------------------------------------------------
function _baro_event_kernel!(buf, geom, vglobal, state, P0::Float64, kT::Float64, kappa::Float64, tau::Float64,
                             h::Float64, units::Float64, seed::UInt64, shrink::Float64)
    T = eltype(geom)
    @inbounds begin
        W = buf[_BARO_W]
        if vglobal !== nothing
            W += Float64(vglobal[1]) + Float64(vglobal[2]) + Float64(vglobal[3])
        end
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        V = L1 * L2 * L3
        P = units * kT / V + W / (3V)
        lam = sqrt(V)
        drift = kappa * lam / (2tau) * (P - P0 + kT / (2V))
        amp = sqrt(kT * kappa / (2tau))
        k = unsafe_trunc(UInt64, buf[_BARO_EVENTS])
        w0, w1, w2, _ = _philox_words(seed, k, 0, _BARO_STREAM)
        R, _ = _box_muller(_open01(Float64, w0, w1), (Float64(w2) + 0.5) * 2.0^-32)
        lam2 = lam + h * drift + sqrt(h) * amp * R
        s = lam2 > 0 ? cbrt(lam2 * lam2 / V) : -1.0
        # the cluster grid covers boxes down to `shrink` × the box of its host setup
        ok = isfinite(s) && s > 0 && s * L1 >= shrink * buf[_BARO_REF] && s * L2 >= shrink * buf[_BARO_REF + 1] &&
             s * L3 >= shrink * buf[_BARO_REF + 2]
        if !ok
            state[NL.DN_ERROR] == 0 && (state[NL.DN_ERROR] = DN_BAROSTAT_ERROR)
            s = 1.0
        end
        geom[1] = T(s * L1); geom[2] = T(s * L2); geom[3] = T(s * L3)
        buf[_BARO_S] = s
        buf[_BARO_P] = P
        buf[_BARO_DV] += (s^3 - 1) * V
        buf[_BARO_EVENTS] += 1
    end
    return nothing
end

# ---- 3. molecular scaling ---------------------------------------------------------------
function _baro_scale_free_kernel!(rx, ry, rz, in_water, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        (in_water !== nothing && in_water[i]) && return nothing
        s = T(buf[_BARO_S]); L = Definitions.box_lengths(geom, Val(3))
        x = rx[i] * s; y = ry[i] * s; z = rz[i] * s
        rx[i] = WRAP ? _wrap(x, L[1]) : x
        ry[i] = WRAP ? _wrap(y, L[2]) : y
        rz[i] = WRAP ? _wrap(z, L[3]) : z
    end
    return nothing
end

function _baro_scale_water_kernel!(rx, ry, rz, atoms, inverse_masses, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        s = T(buf[_BARO_S]); L = Definitions.box_lengths(geom, Val(3)); Lold = map(x -> x / s, L)
        ids = atoms[i]; w = inverse_masses[i]
        raw = RWC._load_water(rx, ry, rz, ids)
        # wrapped coordinates: the molecule made whole around its oxygen in the old box
        x = WRAP ? RWC.local_water(raw, raw[1], Lold) : (raw[1] - raw[1], raw[2] - raw[1], raw[3] - raw[1])
        m1 = one(T) / w[1]; m2 = one(T) / w[2]; m3 = one(T) / w[3]
        com = raw[1] + (m1 * x[1] + m2 * x[2] + m3 * x[3]) / (m1 + m2 + m3)
        d = (s - one(T)) * com
        for k in 1:3
            j = ids[k]; p = raw[1] + x[k] + d
            rx[j] = WRAP ? _wrap(p[1], L[1]) : p[1]
            ry[j] = WRAP ? _wrap(p[2], L[2]) : p[2]
            rz[j] = WRAP ? _wrap(p[3], L[3]) : p[3]
        end
    end
    return nothing
end

function _baro_scale_star_cluster_kernel!(r, topo, invm, buf, geom, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    T = eltype(rx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        s = buf[_BARO_S]
        L = Definitions.box_lengths(geom, Val(3))
        Lnew = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
        Lold = (Lnew[1] / s, Lnew[2] / s, Lnew[3] / s)
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = CC._load3(rx, ry, rz, ic)
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        r1 = CC._load3(rx, ry, rz, j1)
        x1 = WRAP ? CC._mic3(r1 - rc, Lold) : (r1 - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

        j2 = ic; x2 = x1
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            r2 = CC._load3(rx, ry, rz, j2)
            x2 = WRAP ? CC._mic3(r2 - rc, Lold) : (r2 - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        j3 = ic; x3 = x1
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            r3 = CC._load3(rx, ry, rz, j3)
            x3 = WRAP ? CC._mic3(r3 - rc, Lold) : (r3 - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        j4 = ic; x4 = x1
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            r4 = CC._load3(rx, ry, rz, j4)
            x4 = WRAP ? CC._mic3(r4 - rc, Lold) : (r4 - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end

        com = rc + CC.SVector{3,Float64}(cx / mtot, cy / mtot, cz / mtot)
        d = (s - 1.0) * com
        pc = rc + d
        rx[ic] = T(WRAP ? CC._wrap_coord64(pc[1], Lnew[1]) : pc[1])
        ry[ic] = T(WRAP ? CC._wrap_coord64(pc[2], Lnew[2]) : pc[2])
        rz[ic] = T(WRAP ? CC._wrap_coord64(pc[3], Lnew[3]) : pc[3])
        p1 = rc + x1 + d
        rx[j1] = T(WRAP ? CC._wrap_coord64(p1[1], Lnew[1]) : p1[1])
        ry[j1] = T(WRAP ? CC._wrap_coord64(p1[2], Lnew[2]) : p1[2])
        rz[j1] = T(WRAP ? CC._wrap_coord64(p1[3], Lnew[3]) : p1[3])
        if k >= Int32(2)
            p2 = rc + x2 + d
            rx[j2] = T(WRAP ? CC._wrap_coord64(p2[1], Lnew[1]) : p2[1])
            ry[j2] = T(WRAP ? CC._wrap_coord64(p2[2], Lnew[2]) : p2[2])
            rz[j2] = T(WRAP ? CC._wrap_coord64(p2[3], Lnew[3]) : p2[3])
        end
        if k >= Int32(3)
            p3 = rc + x3 + d
            rx[j3] = T(WRAP ? CC._wrap_coord64(p3[1], Lnew[1]) : p3[1])
            ry[j3] = T(WRAP ? CC._wrap_coord64(p3[2], Lnew[2]) : p3[2])
            rz[j3] = T(WRAP ? CC._wrap_coord64(p3[3], Lnew[3]) : p3[3])
        end
        if k >= Int32(4)
            p4 = rc + x4 + d
            rx[j4] = T(WRAP ? CC._wrap_coord64(p4[1], Lnew[1]) : p4[1])
            ry[j4] = T(WRAP ? CC._wrap_coord64(p4[2], Lnew[2]) : p4[2])
            rz[j4] = T(WRAP ? CC._wrap_coord64(p4[3], Lnew[3]) : p4[3])
        end
    end
    return nothing
end

function _baro_scale_general_cluster_kernel!(r, gtopo, gbufs, buf, geom, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    T = eltype(rx)
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        s = buf[_BARO_S]
        L = Definitions.box_lengths(geom, Val(3))
        Lnew = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
        Lold = (Lnew[1] / s, Lnew[2] / s, Lnew[3] / s)
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0 = CC._load3(rx, ry, rz, j0)
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp])
            dy = Float64(ry[jk]) - Float64(ry[jp])
            dz = Float64(rz[jk]) - Float64(rz[jp])
            xk = ox[a0 + p] + (WRAP ? CC._mic64(dx, Lold[1]) : dx)
            yk = oy[a0 + p] + (WRAP ? CC._mic64(dy, Lold[2]) : dy)
            zk = oz[a0 + p] + (WRAP ? CC._mic64(dz, Lold[3]) : dz)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        com_x = r0[1] + cx / mtot; com_y = r0[2] + cy / mtot; com_z = r0[3] + cz / mtot
        dx_s = (s - 1.0) * com_x; dy_s = (s - 1.0) * com_y; dz_s = (s - 1.0) * com_z
        for k in 1:na
            j = atoms[a0 + k]
            px = r0[1] + ox[a0 + k] + dx_s
            py = r0[2] + oy[a0 + k] + dy_s
            pz = r0[3] + oz[a0 + k] + dz_s
            rx[j] = T(WRAP ? CC._wrap_coord64(px, Lnew[1]) : px)
            ry[j] = T(WRAP ? CC._wrap_coord64(py, Lnew[2]) : py)
            rz[j] = T(WRAP ? CC._wrap_coord64(pz, Lnew[3]) : pz)
        end
    end
    return nothing
end

"""Molecular virial of the completed step into the barostat buffer (end of every sampled
step of a run with device pressure control); `launch=false` compiles only."""
function enqueue_virial_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_zero_kernel!, bar.buf)
    launch && k0(state, _baro_zero_kernel!, bar.buf; threads=1, blocks=1)
    k1 = @cuda launch=false NL._device_if_valid!(state, _baro_rows_kernel!, bar.buf, run.virial, run.fx)
    kw(k1, (state, _baro_rows_kernel!, bar.buf, run.virial, run.fx), N)
    if bar.waters !== nothing
        atoms, im = bar.waters
        k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
        kw(k2, (state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom), length(atoms))
    end
    if bar.clusters !== nothing
        cws = bar.clusters; cs = cws.stars; cg = cws.general
        if cs.n > 0
            a2s = (state, _baro_star_cluster_kernel!, bar.buf, run.r, run.f, CC.star_topo(cs), CC.star_invm(cs), geom)
            k2s = @cuda launch=false NL._device_if_valid!(a2s...)
            kw(k2s, a2s, cs.n)
        end
        if cg.n > 0
            a2g = (state, _baro_general_cluster_kernel!, bar.buf, run.r, run.f, CC.gen_topo(cg), CC.gen_bufs(cg), geom)
            k2g = @cuda launch=false NL._device_if_valid!(a2g...)
            kw(k2g, a2g, cg.n)
        end
    end
    return nothing
end

function _baro_trace_kernel!(buf, vtr)
    @inbounds begin buf[_BARO_W] = vtr[1]; vtr[1] = 0.0 end
    return nothing
end

"""Molecular virial from the pairs' virial trace of a trace step (no energies, no per-particle
virial rows): Σ r·f of the pair kernels, minus the rigid waters' intramolecular term; the event
adds the mesh's global virial. `launch=false` compiles only."""
function enqueue_virial_trace_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; state = ws.state; vtr = b.eng.vtrace
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_trace_kernel!, bar.buf, vtr)
    launch && k0(state, _baro_trace_kernel!, bar.buf, vtr; threads=1, blocks=1)
    if bar.waters !== nothing
        atoms, im = bar.waters
        k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
        launch && k2(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom;
                     threads=256, blocks=cld(max(length(atoms), 1), 256))
    end
    return nothing
end

"""Can the step before an event use a trace step? Not with bonded virial rows or LJ
bond-exclusion corrections (they keep per-particle virial rows only)."""
virial_trace_ok(run) = run.cluster !== nothing && run.cluster.eng.corrections === nothing &&
    all(f -> f isa Union{UnwrapFeature,MassFeature,RigidWaterFeature}, run.features)

"""Enqueue one device C-rescale event (inside a capture or eagerly) after the drift and
the position constraints of an event step; it reads the virial of the sampled step
before. `launch=false` compiles only."""
function enqueue_crescale!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    vg = b.Vglobal
    k3 = @cuda launch=false NL._device_if_valid!(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT,
        bar.compressibility, bar.tau, bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK)
    launch && k3(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT, bar.compressibility, bar.tau,
                 bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK; threads=1, blocks=1)
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        k4 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap)
        kw(k4, (state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap), N)
        if bar.waters !== nothing
            atoms, im = bar.waters
            k5 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_water_kernel!, coords..., atoms, im, bar.buf, geom, wrap)
            kw(k5, (state, _baro_scale_water_kernel!, coords..., atoms, im, bar.buf, geom, wrap), length(atoms))
        end
        if bar.clusters !== nothing
            cws = bar.clusters; cs = cws.stars; cg = cws.general
            if cs.n > 0
                a5s = (state, _baro_scale_star_cluster_kernel!, coords, CC.star_topo(cs), CC.star_invm(cs), bar.buf, geom, wrap)
                k5s = @cuda launch=false NL._device_if_valid!(a5s...)
                kw(k5s, a5s, cs.n)
            end
            if cg.n > 0
                a5g = (state, _baro_scale_general_cluster_kernel!, coords, CC.gen_topo(cg), CC.gen_bufs(cg), bar.buf, geom, wrap)
                k5g = @cuda launch=false NL._device_if_valid!(a5g...)
                kw(k5g, a5g, cg.n)
            end
        end
    end
    for refs in _exact_list_refs(run, b)
        k6 = @cuda launch=false NL._device_if_valid!(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom)
        kw(k6, (state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom), N)
    end
    b.solver === nothing || ES.device_influence!(b.solver, geom; launch)
    (hasproperty(b, :dsolver) && b.dsolver !== nothing) && ES.device_dispersion_influence!(b.dsolver, geom; launch)
    return nothing
end

# Reference positions of the run's exact lists: the ELL rows (always displacement-triggered) and
# a cluster list without fixed intervals.
function _exact_list_refs(run, b)
    out = Any[]
    nb = run.neighbors.list
    (nb.rref_z !== nothing && length(nb.rref_x) == length(run.r[1])) && push!(out, (nb.rref_x, nb.rref_y, nb.rref_z))
    eng = b.eng
    (eng !== nothing && eng.list.nstlist == 0) && push!(out, (eng.list.rx0, eng.list.ry0, eng.list.rz0))
    return out
end

# After a cell change (s ≠ 1): references a quarter box from the scaled positions, so the next
# displacement check exceeds any half skin (list radius < L/2) and requests a rebuild.
function _baro_invalidate_refs_kernel!(refs, r, buf, geom)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        buf[_BARO_S] == 1.0 && return nothing
        L = Definitions.box_lengths(geom, Val(3)); T = eltype(r[1])
        refs[1][i] = r[1][i] + T(0.25) * L[1]
        refs[2][i] = r[2][i] + T(0.25) * L[2]
        refs[3][i] = r[3][i] + T(0.25) * L[3]
    end
    return nothing
end

"""The barostat context of a run: the cluster backend, or for an ELL run (no mesh, no
cluster list) a stand-in with the same fields."""
_baro_ctx(run) = run.cluster !== nothing ? run.cluster :
    (barostat=run.barostat, Vglobal=run.mesh === nothing ? nothing : run.mesh.Vglobal,
     solver=run.mesh === nothing ? nothing : run.mesh.solver, dsolver=nothing, eng=nothing)
_has_barostat(run) = (run.cluster !== nothing && run.cluster.barostat !== nothing) || run.barostat !== nothing

"""Host mirrors of the device box after device events (boundaries only: one small read)."""
function sync_device_box!(e, st)
    _has_barostat(e.run) || return nothing
    if e.run.cluster === nothing   # ELL run
        g = Array(e.run.neighbors.geom); box = (g[1], g[2], g[3])
        box == st.box3 && return nothing
        st.box3 = box; e.run.neighbors.box = box; e.graph_box = box
        e.run.mesh === nothing || (e.run.mesh.solver.box = Float64.(box); ES._refresh_background!(e.run.mesh.solver))
        return nothing
    end
    b = e.run.cluster
    g = Array(e.run.neighbors.geom)
    box = (g[1], g[2], g[3])
    box == st.box3 && return nothing
    st.box3 = box
    e.run.neighbors.box = box
    b.eng.list.box = box
    b.solver === nothing || (b.solver.box = Float64.(box); ES._refresh_background!(b.solver))
    b.dsolver === nothing || (b.dsolver.box = Float64.(box); ES._refresh_dispersion_zero_mode!(b.dsolver))
    e.graph_box = box   # the graphs read the device box: no recapture
    return nothing
end


# ======================================================================================
#   Device-resident Monte Carlo Barostat (`:isotropic`, `:semiisotropic`, `:z`)
# ======================================================================================
#
# OpenMM-style uniform ΔV proposals with exact Float64 Metropolis acceptance, counter-based
# Philox RNG, molecular COM scaling (rigid waters, BFS-unwrapped bonded connected components,
# and free monatomic atoms/ions), and OpenMM's 10-attempt adaptive dV_max tuning rule.
#
# All reductions are atomic-free deterministic two-pass Float64 reductions (zero CUDA.@atomic).
# Does not require virials and works with any potential (including non-neutral Ewald/PME/ESP
# with dynamic U_bg(V), lattice dispersion mesh, bonded biomolecules, rigid waters, ideal gas,
# and external potentials).

const _MC_UOLD          = Int32(1)
const _MC_UNEW          = Int32(2)
const _MC_VOLD          = Int32(3)
const _MC_VNEW          = Int32(4)
const _MC_SX            = Int32(5)
const _MC_SY            = Int32(6)
const _MC_SZ            = Int32(7)
const _MC_BOX_SAVE      = Int32(8)    # 8:10 saved (Lx, Ly, Lz)
const _MC_REF           = Int32(11)   # 11:13 grid reference (Lx, Ly, Lz)
const _MC_ATTEMPTS      = Int32(14)
const _MC_ACCEPTS       = Int32(15)
const _MC_REJECTED_DOM  = Int32(16)
const _MC_ATTEMPTS_XY   = Int32(17)
const _MC_ACCEPTS_XY    = Int32(18)
const _MC_ATTEMPTS_Z    = Int32(19)
const _MC_ACCEPTS_Z     = Int32(20)
const _MC_BATCH_ATT_XY  = Int32(21)
const _MC_BATCH_ACC_XY  = Int32(22)
const _MC_BATCH_ATT_Z   = Int32(23)
const _MC_BATCH_ACC_Z   = Int32(24)
const _MC_DVMAX_XY      = Int32(25)
const _MC_DVMAX_Z       = Int32(26)
const _MC_DV_CUM        = Int32(27)
const _MC_DU_CUM        = Int32(28)
const _MC_PV_CUM        = Int32(29)
const _MC_LAST_DH       = Int32(30)
const _MC_ACCEPTED      = Int32(31)
const _MC_PROPOSED_OK   = Int32(32)
const _MC_NEED_GRID     = Int32(33)
const _MC_UACC          = Int32(34)
const _MC_AXIS          = Int32(35)   # 0 = isotropic, 1 = xy, 2 = z
const _MC_LEN           = 35

const _MC_MODE_ISO      = Int32(0)
const _MC_MODE_SEMI     = Int32(1)
const _MC_MODE_Z        = Int32(2)
const _MC_STREAM        = UInt32(0x4d434231)   # Philox stream ("MCB1")

struct DeviceMonteCarloBarostat{T<:AbstractFloat}
    pressure_xy::Float64
    pressure_z::Float64
    kT::Float64
    mode::Int32
    seed::UInt64
    tune::Bool
    V0::Float64
    n_mol::Float64
    min_box_cutoff::Float64
    check_grid::Bool
    buf::CuVector{Float64}
    reduce_scratch::CuVector{Float64}
    # Saved state for O(1) GPU restore on rejection
    r_save::NTuple{3,CuVector{T}}
    unwrap_save::Union{Nothing,NTuple{3,CuVector{T}}}
    f_save::NTuple{3,CuVector{T}}
    Epot_save::CuVector{T}
    Vglobal_save::Union{Nothing,CuVector{T}}
    unwrap::Union{Nothing,NTuple{3,CuVector{T}}}
    # Molecular grouping (3 disjoint buckets: free atoms, rigid waters, general bonded molecules)
    free_idx::CuVector{Int32}
    waters::Any                          # (atoms, inverse_masses) or nothing
    mol_off::CuVector{Int32}             # CSR offsets (length n_bonded_mol + 1)
    mol_atoms::CuVector{Int32}           # BFS-ordered atom indices
    mol_parent::CuVector{Int32}          # BFS parent index in mol_atoms (0 for root)
    mol_mass::CuVector{Float64}          # atom masses for bonded molecules
    whole_x::CuVector{Float64}           # BFS whole-coordinate scratch (Float64)
    whole_y::CuVector{Float64}
    whole_z::CuVector{Float64}
end

# Union-find helpers for building molecular connected components on host (once at setup)
function _uf_find!(parent::Vector{Int}, x::Int)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

function _uf_union!(parent::Vector{Int}, a::Int, b::Int)
    ra = _uf_find!(parent, a); rb = _uf_find!(parent, b)
    ra == rb && return false
    parent[rb] = ra
    return true
end

function _build_mc_molecules(st::SC.SimulationState, scale::Symbol)
    N = length(st.rx)
    masses = st.mass_particle === nothing ? fill(Float64(st.mass), N) : Float64.(Array(st.mass_particle))
    if scale === :atoms
        return (Float64(N), CuArray(Int32.(1:N)), nothing,
                CuArray(Int32[1]), CuArray(Int32[]), CuArray(Int32[]), CuArray(Float64[]),
                CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1))
    end
    rw = st.rigid_water
    in_water = rw === nothing ? falses(N) : Bool.(Array(rw.in_water))
    n_waters = rw === nothing ? 0 : length(rw.workspace.atoms)
    waters = rw === nothing ? nothing : (rw.workspace.atoms, rw.workspace.inverse_masses)

    adj = [Int[] for _ in 1:N]
    uf = collect(1:N)

    # 0. Holonomic constraint clusters (X-H bonds may not be present in st.bonded)
    if st.constraint_clusters !== nothing
        for (a, b) in st.constraint_clusters.workspace.constrained_pairs
            u = Int(a); v = Int(b)
            if !in_water[u] && !in_water[v] && u != v
                push!(adj[u], v); push!(adj[v], u)
                _uf_union!(uf, u, v)
            end
        end
    end

    # 1. Prefer 2-body bonds from typed bonded families so BFS edges are physical 1-2 bonds
    if st.bonded !== nothing
        for fam in st.bonded.families
            cols = fam.table.atoms
            if length(cols) == 2
                a1 = Array(cols[1]); a2 = Array(cols[2])
                for t in eachindex(a1)
                    u = Int(a1[t]); v = Int(a2[t])
                    if !in_water[u] && !in_water[v] && u != v
                        push!(adj[u], v); push!(adj[v], u)
                        _uf_union!(uf, u, v)
                    end
                end
            end
        end
        # 2. Higher-arity families (angles/torsions/impropers) only if they link unconnected atoms
        for fam in st.bonded.families
            cols = fam.table.atoms
            K = length(cols)
            K >= 3 || continue
            hcols = ntuple(c -> Array(cols[c]), K)
            nt = length(hcols[1])
            for t in 1:nt
                for c in 1:(K - 1)
                    u = Int(hcols[c][t]); v = Int(hcols[c + 1][t])
                    if !in_water[u] && !in_water[v] && u != v && _uf_union!(uf, u, v)
                        push!(adj[u], v); push!(adj[v], u)
                    end
                end
            end
        end
    end

    # 3. Legacy BondList: links chains when st.bonded is absent, or any unconnected pairs
    if st.bonds !== nothing
        bidx = Array(st.bonds.index)
        bflat = Array(st.bonds.flat)
        bcnt = Array(st.bonds.counts)
        for i in 1:N
            in_water[i] && continue
            off = Int(bidx[i])
            for c in 1:Int(bcnt[i])
                j = Int(bflat[off + c])
                if !in_water[j] && i < j && _uf_union!(uf, i, j)
                    push!(adj[i], j); push!(adj[j], i)
                end
            end
        end
    end

    # 4. BFS connected components over non-water atoms
    visited = copy(in_water)
    free_vec = Int32[]
    off_vec = Int32[]
    atoms_vec = Int32[]
    parent_vec = Int32[]
    mass_vec = Float64[]
    n_mol_bonded = 0

    for i in 1:N
        visited[i] && continue
        if isempty(adj[i])
            visited[i] = true
            push!(free_vec, Int32(i))
        else
            start_pos = length(atoms_vec) + 1
            push!(off_vec, Int32(start_pos))
            visited[i] = true
            push!(atoms_vec, Int32(i))
            push!(parent_vec, Int32(0))
            push!(mass_vec, masses[i])
            head = start_pos
            while head <= length(atoms_vec)
                u = Int(atoms_vec[head])
                for v in adj[u]
                    visited[v] && continue
                    visited[v] = true
                    push!(atoms_vec, Int32(v))
                    push!(parent_vec, Int32(head))
                    push!(mass_vec, masses[v])
                end
                head += 1
            end
            n_mol_bonded += 1
        end
    end
    push!(off_vec, Int32(length(atoms_vec) + 1))

    n_mol = Float64(length(free_vec) + n_waters + n_mol_bonded)
    nscratch = max(length(atoms_vec), 1)
    return (n_mol, CuArray(free_vec), waters,
            CuArray(off_vec), CuArray(atoms_vec), CuArray(parent_vec), CuArray(mass_vec),
            CUDA.zeros(Float64, nscratch), CUDA.zeros(Float64, nscratch), CUDA.zeros(Float64, nscratch))
end

function DeviceMonteCarloBarostat(st::SC.SimulationState{T}, mc::SC.MonteCarloBarostatSpec;
                                  min_box_cutoff::Float64=1e-6, check_grid::Bool=true) where {T}
    N = length(st.rx)
    boxF = Float64.(collect(st.box3))
    V0 = prod(boxF)
    dV_xy = mc.dV_max_xy > 0.0 ? mc.dV_max_xy : mc.max_dV_frac * V0
    dV_z  = mc.dV_max_z  > 0.0 ? mc.dV_max_z  : mc.max_dV_frac * V0

    hbuf = zeros(Float64, _MC_LEN)
    hbuf[_MC_BOX_SAVE:_MC_BOX_SAVE+2] .= boxF
    hbuf[_MC_REF:_MC_REF+2] .= boxF
    hbuf[_MC_ATTEMPTS]      = Float64(mc.attempts)
    hbuf[_MC_ACCEPTS]       = Float64(mc.accepts)
    hbuf[_MC_REJECTED_DOM]  = Float64(mc.rejected_domain)
    hbuf[_MC_ATTEMPTS_XY]   = Float64(mc.attempts_xy)
    hbuf[_MC_ACCEPTS_XY]    = Float64(mc.accepts_xy)
    hbuf[_MC_ATTEMPTS_Z]    = Float64(mc.attempts_z)
    hbuf[_MC_ACCEPTS_Z]     = Float64(mc.accepts_z)
    hbuf[_MC_BATCH_ATT_XY]  = Float64(mc.batch_attempts_xy)
    hbuf[_MC_BATCH_ACC_XY]  = Float64(mc.batch_accepts_xy)
    hbuf[_MC_BATCH_ATT_Z]   = Float64(mc.batch_attempts_z)
    hbuf[_MC_BATCH_ACC_Z]   = Float64(mc.batch_accepts_z)
    hbuf[_MC_DVMAX_XY]      = dV_xy
    hbuf[_MC_DVMAX_Z]       = dV_z
    hbuf[_MC_DV_CUM]        = mc.volume_change
    hbuf[_MC_DU_CUM]        = mc.energy_change
    hbuf[_MC_PV_CUM]        = mc.pv_work
    hbuf[_MC_LAST_DH]       = mc.last_dH
    hbuf[_MC_ACCEPTED]      = mc.last_accepted ? 1.0 : 0.0

    mode_code = mc.mode === :isotropic ? _MC_MODE_ISO :
                mc.mode === :semiisotropic ? _MC_MODE_SEMI : _MC_MODE_Z

    nblocks = cld(max(N, 1), 256)
    r_save = (CuVector{T}(undef, N), CuVector{T}(undef, N), CuVector{T}(undef, N))
    unwrap = st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap)
    unwrap_save = unwrap === nothing ? nothing : (CuVector{T}(undef, N), CuVector{T}(undef, N), CuVector{T}(undef, N))
    f_save = (CuVector{T}(undef, N), CuVector{T}(undef, N), CuVector{T}(undef, N))
    Epot_save = CuVector{T}(undef, N)
    meshed = st.electrostatics !== nothing || st.dispersion !== nothing
    Vglobal_save = meshed ? CuVector{T}(undef, length(st.virial_global)) : nothing

    n_mol, free_idx, waters, mol_off, mol_atoms, mol_parent, mol_mass, wx, wy, wz =
        _build_mc_molecules(st, mc.scale)

    return DeviceMonteCarloBarostat{T}(
        mc.pressure_xy, mc.pressure_z, mc.kT, mode_code, mc.seed, mc.tune, V0, n_mol,
        min_box_cutoff, check_grid, CuArray(hbuf), CUDA.zeros(Float64, nblocks),
        r_save, unwrap_save, f_save, Epot_save, Vglobal_save, unwrap,
        free_idx, waters, mol_off, mol_atoms, mol_parent, mol_mass, wx, wy, wz,
    )
end

# ---- MC device helpers (no defaulted trailing arguments, zero CUDA.@atomic) -----------

@inline function _mc_wrap(x::Float64, L::Float64)
    return x - L * floor(x / L + 0.5)
end

@inline function _mc_wrap_T(::Type{T}, x::Float64, L::T) where {T}
    Lf = Float64(L)
    w = T(x - Lf * floor(x / Lf + 0.5))
    h = T(0.5) * L
    w >= h && (w -= L)
    w < -h && (w += L)
    return clamp(w, -h, h)
end

@inline function _mc_min_image(dx::Float64, L::Float64)
    return dx - L * round(dx / L)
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

function _mc_reduce_energy!(buf, slot::Int32, scratch, Epot)
    N = length(Epot)
    nblocks = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblocks _mc_sum_pass1_kernel!(scratch, Epot)
    @cuda threads=256 blocks=1 _mc_sum_pass2_kernel!(buf, slot, scratch, Int32(nblocks))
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

# 1-thread Philox volume proposal kernel
function _mc_propose_kernel!(buf, geom, seed::UInt64, mode::Int32, min_box::Float64,
                             shrink::Float64, check_grid::Bool)
    T = eltype(geom)
    @inbounds begin
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        buf[_MC_BOX_SAVE] = L1; buf[_MC_BOX_SAVE + Int32(1)] = L2; buf[_MC_BOX_SAVE + Int32(2)] = L3
        Vold = L1 * L2 * L3
        buf[_MC_VOLD] = Vold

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

# Molecular COM scaling kernels (anisotropic (sx, sy, sz) in Float64)
function _mc_scale_free_kernel!(rx, ry, rz, free_idx, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(free_idx) && return nothing
    @inbounds begin
        i = free_idx[t]
        sx = buf[_MC_SX]; sy = buf[_MC_SY]; sz = buf[_MC_SZ]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = Float64(L[1]); Ly = Float64(L[2]); Lz = Float64(L[3])
        x = Float64(rx[i]) * sx; y = Float64(ry[i]) * sy; z = Float64(rz[i]) * sz
        rx[i] = WRAP ? _mc_wrap_T(T, x, L[1]) : T(x)
        ry[i] = WRAP ? _mc_wrap_T(T, y, L[2]) : T(y)
        rz[i] = WRAP ? _mc_wrap_T(T, z, L[3]) : T(z)
    end
    return nothing
end

function _mc_scale_water_kernel!(rx, ry, rz, atoms, inverse_masses, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        sx = buf[_MC_SX]; sy = buf[_MC_SY]; sz = buf[_MC_SZ]
        Lold_x = buf[_MC_BOX_SAVE]; Lold_y = buf[_MC_BOX_SAVE + Int32(1)]; Lold_z = buf[_MC_BOX_SAVE + Int32(2)]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = Float64(L[1]); Ly = Float64(L[2]); Lz = Float64(L[3])
        ids = atoms[i]; w = inverse_masses[i]
        i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
        x1 = Float64(rx[i1]); y1 = Float64(ry[i1]); z1 = Float64(rz[i1])
        x2 = Float64(rx[i2]); y2 = Float64(ry[i2]); z2 = Float64(rz[i2])
        x3 = Float64(rx[i3]); y3 = Float64(ry[i3]); z3 = Float64(rz[i3])
        if WRAP
            dx2 = _mc_min_image(x2 - x1, Lold_x); dy2 = _mc_min_image(y2 - y1, Lold_y); dz2 = _mc_min_image(z2 - z1, Lold_z)
            dx3 = _mc_min_image(x3 - x1, Lold_x); dy3 = _mc_min_image(y3 - y1, Lold_y); dz3 = _mc_min_image(z3 - z1, Lold_z)
        else
            dx2 = x2 - x1; dy2 = y2 - y1; dz2 = z2 - z1
            dx3 = x3 - x1; dy3 = y3 - y1; dz3 = z3 - z1
        end
        m1 = 1.0 / Float64(w[1]); m2 = 1.0 / Float64(w[2]); m3 = 1.0 / Float64(w[3])
        invM = 1.0 / (m1 + m2 + m3)
        comx = x1 + (m2 * dx2 + m3 * dx3) * invM
        comy = y1 + (m2 * dy2 + m3 * dy3) * invM
        comz = z1 + (m2 * dz2 + m3 * dz3) * invM
        shx = (sx - 1.0) * comx; shy = (sy - 1.0) * comy; shz = (sz - 1.0) * comz
        p1x = x1 + shx;       p1y = y1 + shy;       p1z = z1 + shz
        p2x = x1 + dx2 + shx; p2y = y1 + dy2 + shy; p2z = z1 + dz2 + shz
        p3x = x1 + dx3 + shx; p3y = y1 + dy3 + shy; p3z = z1 + dz3 + shz
        if WRAP
            rx[i1] = _mc_wrap_T(T, p1x, L[1]); ry[i1] = _mc_wrap_T(T, p1y, L[2]); rz[i1] = _mc_wrap_T(T, p1z, L[3])
            rx[i2] = _mc_wrap_T(T, p2x, L[1]); ry[i2] = _mc_wrap_T(T, p2y, L[2]); rz[i2] = _mc_wrap_T(T, p2z, L[3])
            rx[i3] = _mc_wrap_T(T, p3x, L[1]); ry[i3] = _mc_wrap_T(T, p3y, L[2]); rz[i3] = _mc_wrap_T(T, p3z, L[3])
        else
            rx[i1] = T(p1x); ry[i1] = T(p1y); rz[i1] = T(p1z)
            rx[i2] = T(p2x); ry[i2] = T(p2y); rz[i2] = T(p2z)
            rx[i3] = T(p3x); ry[i3] = T(p3y); rz[i3] = T(p3z)
        end
    end
    return nothing
end

function _mc_scale_bonded_mol_kernel!(rx, ry, rz, mol_off, mol_atoms, mol_parent, mol_mass,
                                      wx, wy, wz, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    nmol = length(mol_off) - Int32(1)
    m > nmol && return nothing
    @inbounds begin
        s0 = mol_off[m]; s1 = mol_off[m + Int32(1)] - Int32(1)
        sx = buf[_MC_SX]; sy = buf[_MC_SY]; sz = buf[_MC_SZ]
        Lold_x = buf[_MC_BOX_SAVE]; Lold_y = buf[_MC_BOX_SAVE + Int32(1)]; Lold_z = buf[_MC_BOX_SAVE + Int32(2)]
        L = Definitions.box_lengths(geom, Val(3))
        Lx = Float64(L[1]); Ly = Float64(L[2]); Lz = Float64(L[3])

        # Pass 1: BFS unwrap along spanning tree in Lold and accumulate Float64 mass-weighted COM
        M = 0.0; cx = 0.0; cy = 0.0; cz = 0.0
        for k in s0:s1
            idx = mol_atoms[k]
            p = mol_parent[k]
            xk = Float64(rx[idx]); yk = Float64(ry[idx]); zk = Float64(rz[idx])
            if WRAP && p > Int32(0)
                px = wx[p]; py = wy[p]; pz = wz[p]
                xk = px + _mc_min_image(xk - px, Lold_x)
                yk = py + _mc_min_image(yk - py, Lold_y)
                zk = pz + _mc_min_image(zk - pz, Lold_z)
            end
            wx[k] = xk; wy[k] = yk; wz[k] = zk
            mk = mol_mass[k]
            M += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        invM = 1.0 / M
        shx = (sx - 1.0) * (cx * invM)
        shy = (sy - 1.0) * (cy * invM)
        shz = (sz - 1.0) * (cz * invM)

        # Pass 2: rigid translation of every atom in molecule, then wrap into Lnew
        for k in s0:s1
            idx = mol_atoms[k]
            px = wx[k] + shx; py = wy[k] + shy; pz = wz[k] + shz
            if WRAP
                rx[idx] = _mc_wrap_T(T, px, L[1])
                ry[idx] = _mc_wrap_T(T, py, L[2])
                rz[idx] = _mc_wrap_T(T, pz, L[3])
            else
                rx[idx] = T(px); ry[idx] = T(py); rz[idx] = T(pz)
            end
        end
    end
    return nothing
end

function _mc_scale_all!(run, bar::DeviceMonteCarloBarostat, geom)
    nfree = length(bar.free_idx)
    nbmol = length(bar.mol_off) - 1
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        if nfree > 0
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(
                coords..., bar.free_idx, bar.buf, geom, wrap)
        end
        if bar.waters !== nothing
            atoms, im = bar.waters
            nw = length(atoms)
            nw > 0 && @cuda threads=256 blocks=cld(nw, 256) _mc_scale_water_kernel!(
                coords..., atoms, im, bar.buf, geom, wrap)
        end
        if nbmol > 0
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap)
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

        Vcur = accept ? Vnew : Vold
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

"""Execute one device-resident Monte Carlo barostat attempt at a completed step boundary."""
function device_mc_barostat_attempt!(e, st)
    run = e.run
    b = _baro_ctx(run)
    bar = b.barostat
    bar isa DeviceMonteCarloBarostat || return false
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1])

    # 0. Settle earlier steps (capacity recovery, step-counter check) in the current box first
    SC._engine_boundary!(e, st)
    old_box = st.box3

    # 1. Deterministic Float64 reduction of U_old = Σ Epot (atomic-free)
    _mc_reduce_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run.energy)

    # 2. Save current (r, unwrap, f, Epot, Vglobal) on GPU
    nblk = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
        bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy)
    if bar.unwrap !== nothing
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...)
    end
    if bar.Vglobal_save !== nothing && b.Vglobal !== nothing
        @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(bar.Vglobal_save, b.Vglobal)
    end

    # 3. Propose trial volume & box using counter-based Philox RNG on GPU
    @cuda threads=1 blocks=1 _mc_propose_kernel!(
        bar.buf, geom, bar.seed, bar.mode, bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid)

    # Read 2 status flags (16 bytes): (proposed_ok, need_grid)
    flags = Array(view(bar.buf, Int(_MC_PROPOSED_OK):Int(_MC_NEED_GRID)))
    proposed_ok = flags[1] != 0.0
    need_grid = flags[2] != 0.0

    if !proposed_ok
        @cuda threads=1 blocks=1 _mc_decide_kernel!(
            bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(true))
        _sync_pressure_control!(e, st)
        return false
    end

    # 4. If trial box shrank beyond GEOMETRY_SHRINK * L_ref, re-center neighbor grid cleanly
    if need_grid
        trial_box = Tuple(Array(geom))
        if run.cluster !== nothing
            realloc = CP.setup!(run.cluster.eng, trial_box)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            if realloc
                e.stale_storage = true; e.stale = true
            end
        elseif _list_needed(run)
            realloc = NL.set_device_box!(ws, trial_box, run.r)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            if realloc
                e.stale_storage = true; e.stale = true
            end
        end
    end

    # 5. Scale molecules (rigid COM translation) + refresh mesh influence functions on GPU
    _mc_scale_all!(run, bar, geom)
    b.solver === nothing || ES.device_influence!(b.solver, geom)
    b.dsolver === nothing || ES.device_dispersion_influence!(b.dsolver, geom)

    # 6. Evaluate trial energy U_new = U(r_new, box_new) on GPU (no virials required)
    ws.box = Tuple(Array(geom))
    old_necap = run.cluster === nothing ? 0 : run.cluster.eng.list.necap
    if run.cluster !== nothing
        CP.request_build!(run.cluster.eng.list)
    elseif _list_needed(run)
        nb = ws.list
        if nb.rref_z !== nothing && length(nb.rref_x) == N
            @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
        end
        _evaluation_list!(e)
    end

    if _host_forces(run)
        st.box3 = Tuple(Array(geom))
        e.host_call = true
        try
            host_force!(_host_feature(run), st, true)
        finally
            e.host_call = false
        end
        features_after_force!(run; energy=true)
    else
        enqueue_force!(run; energy=true)
    end

    if run.cluster !== nothing && run.cluster.eng.list.necap != old_necap
        e.stale_storage = true; e.stale = true
    end

    # 7. Deterministic Float64 reduction of U_new = Σ Epot (atomic-free)
    _mc_reduce_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run.energy)

    # 8. Exact Float64 Metropolis decision + OpenMM adaptive tuning on GPU
    @cuda threads=1 blocks=1 _mc_decide_kernel!(
        bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(false))

    accepted = Array(view(bar.buf, Int(_MC_ACCEPTED):Int(_MC_ACCEPTED)))[1] != 0.0

    if accepted
        # Accepted: (r, unwrap, f, Epot, Vglobal, geom) already hold exact new state!
        if st.rigid_water !== nothing
            RWC.save_reference!(st.rigid_water.workspace, run.r...)
        end
        if st.constraint_clusters !== nothing
            CC.save_reference!(st.constraint_clusters.workspace, run.r...)
        end
        run.sample_hook !== nothing && run.sample_hook()
    else
        # Rejected: restore exact pre-trial state on GPU
        @cuda threads=1 blocks=1 _mc_restore_geom_kernel!(geom, bar.buf)
        @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        if bar.unwrap !== nothing
            @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...)
        end
        if bar.Vglobal_save !== nothing && b.Vglobal !== nothing
            @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(b.Vglobal, bar.Vglobal_save)
        end
        b.solver === nothing || ES.device_influence!(b.solver, geom)
        b.dsolver === nothing || ES.device_dispersion_influence!(b.dsolver, geom)

        if _host_forces(run)
            st.box3 = old_box
        end
        ws.box = old_box
        if need_grid && run.cluster !== nothing
            run.cluster.eng.list.box = old_box
        end

        # Restore neighbor list validity at (r_old, L_old)
        if run.cluster !== nothing
            L = run.cluster.eng.list
            if L.nstlist > 0
                # Buffered fixed-interval list: rebuild immediately so e.fast sees valid pairs
                CP.enqueue_build!(run.cluster.eng, run.r...)
                while CP.ensure_capacity!(L)
                    CP.enqueue_build!(run.cluster.eng, run.r...)
                end
                if L.necap != old_necap
                    e.stale_storage = true; e.stale = true
                end
                CP._pack!(run.cluster.eng, run.r..., run.cluster.q, run.cluster.typ)
                CP.enqueue_prune!(run.cluster.eng, run.r...; mark=true)
                if _has_mesh(run.cluster)
                    copyto!(run.cluster.order, CP.mesh_order(run.cluster.eng))
                end
            else
                CP.request_build!(L)
            end
        elseif _list_needed(run)
            nb = ws.list
            if nb.rref_z !== nothing && length(nb.rref_x) == N
                @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
            end
        end
    end

    st.force_valid = true
    st.energy_valid = true
    e.moved = false
    _sync_pressure_control!(e, st)
    return accepted
end
