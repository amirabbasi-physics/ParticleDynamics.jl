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
const _BARO_REF = 6       # 6:8 box lengths at the last host setup (grid validity)
const _BARO_NEED_GRID = 9 # 1.0 when shrinkage past GEOMETRY_SHRINK requires host grid re-center
const _BARO_LEN = 9
const _BARO_STREAM = UInt32(0x50524553)   # Philox stream of the barostat ("PRES")
const DN_BAROSTAT_ERROR = Int64(-31)      # latched: nonpositive or nonfinite volume
const DN_MC_FALLBACK = Int64(-32)         # latched: async MC fast path hit need_grid / large move / domain reject
const DN_CRESCALE_FALLBACK = Int64(-33)   # latched: C-rescale box shrank past GEOMETRY_SHRINK * L_ref

function _precompute_water_f23(::Type{T}, inverse_masses) where {T}
    him = Array(inverse_masses)
    out = Vector{NTuple{2,T}}(undef, length(him))
    @inbounds for i in eachindex(him)
        w = him[i]
        m1 = 1.0 / Float64(w[1]); m2 = 1.0 / Float64(w[2]); m3 = 1.0 / Float64(w[3])
        invM = 1.0 / (m1 + m2 + m3)
        out[i] = (T(m2 * invM), T(m3 * invM))
    end
    return CuArray(out)
end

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
    water_f23::Any      # precomputed (m2/M, m3/M) per water in T, or nothing
    clusters::Any       # ConstraintClusters.ConstraintClusterWorkspace, or nothing
    in_water::Any       # per-particle mask of all rigid-water + cluster atoms, or nothing
    has_free::Bool      # whether any atom is outside rigid waters and constraint clusters
    unwrap::Any         # unwrapped coordinates (tuple), or nothing
end

function DeviceCRescale(st::SC.SimulationState{T}, cr, interval::Integer, dt) where {T}
    rw = st.rigid_water
    cc = st.constraint_clusters
    buf = CUDA.zeros(Float64, _BARO_LEN)
    copyto!(view(buf, _BARO_REF:_BARO_REF+2), Float64.(collect(st.box3)))
    copyto!(view(buf, _BARO_EVENTS:_BARO_EVENTS), Float64[cr.events])
    in_mol = (rw !== nothing && cc !== nothing) ? (rw.in_water .| cc.in_cluster) :
             (rw !== nothing ? rw.in_water : (cc !== nothing ? cc.in_cluster : nothing))
    has_free = in_mol === nothing || !all(Array(in_mol))
    wf23 = rw === nothing ? nothing : _precompute_water_f23(T, rw.workspace.inverse_masses)
    return DeviceCRescale(cr.pressure, cr.kT, cr.compressibility, cr.tau, Float64(interval) * Float64(dt), cr.seed,
        Float64(SC.scaled_units(st)), Int(interval), buf,
        rw === nothing ? nothing : (rw.workspace.atoms, rw.workspace.inverse_masses),
        wf23,
        cc === nothing ? nothing : cc.workspace,
        in_mol, has_free,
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
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] += w
    return nothing
end

function _baro_water_kernel!(buf, rx, ry, rz, fx, fy, fz, atoms, inverse_masses, geom)
    T = eltype(rx)
    box = @inbounds Definitions.box_lengths(geom, Val(3))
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
    threadIdx().x == 1 && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_water_fast_kernel!(buf, rx, ry, rz, fx, fy, fz, atoms, water_f23, geom)
    T = eltype(rx)
    sbox = CuStaticSharedArray(T, 6)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        b = Definitions.box_lengths(geom, Val(3))
        L = tid == Int32(0) ? b[1] : (tid == Int32(1) ? b[2] : b[3])
        sbox[tid + Int32(1)] = L
        sbox[tid + Int32(4)] = inv(L)
    end
    sync_threads()
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    acc = 0.0
    if i <= length(atoms)
        @inbounds begin
            ids = atoms[i]; f2, f3 = water_f23[i]
            i1 = ids[1]; i2 = ids[2]; i3 = ids[3]
            Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]
            ix = sbox[4]; iy = sbox[5]; iz = sbox[6]
            x1 = rx[i1]; dx2 = rx[i2] - x1; dx2 -= Lx * round(dx2 * ix); dx3 = rx[i3] - x1; dx3 -= Lx * round(dx3 * ix)
            cx = muladd(f2, dx2, f3 * dx3)
            y1 = ry[i1]; dy2 = ry[i2] - y1; dy2 -= Ly * round(dy2 * iy); dy3 = ry[i3] - y1; dy3 -= Ly * round(dy3 * iy)
            cy = muladd(f2, dy2, f3 * dy3)
            z1 = rz[i1]; dz2 = rz[i2] - z1; dz2 -= Lz * round(dz2 * iz); dz3 = rz[i3] - z1; dz3 -= Lz * round(dz3 * iz)
            cz = muladd(f2, dz2, f3 * dz3)
            acc = Float64(-cx) * Float64(fx[i1]) + Float64(-cy) * Float64(fy[i1]) + Float64(-cz) * Float64(fz[i1]) +
                  Float64(dx2 - cx) * Float64(fx[i2]) + Float64(dy2 - cy) * Float64(fy[i2]) + Float64(dz2 - cz) * Float64(fz[i2]) +
                  Float64(dx3 - cx) * Float64(fx[i3]) + Float64(dy3 - cy) * Float64(fy[i3]) + Float64(dz3 - cz) * Float64(fz[i3])
        end
    end
    acc = _block_sum(acc)
    threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] -= acc
    return nothing
end

function _baro_star_cluster_kernel!(buf, r, f, topo, invm, geom)
    rx, ry, rz = r; fx, fy, fz = f
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    sL = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        L = Definitions.box_lengths(geom, Val(3))
        Ld = tid == Int32(0) ? Float64(L[1]) : (tid == Int32(1) ? Float64(L[2]) : Float64(L[3]))
        sL[tid + Int32(1)] = Ld
        sL[tid + Int32(4)] = inv(Ld)
    end
    sync_threads()
    @inbounds begin
        L64 = (sL[1], sL[2], sL[3])
        invL64 = (sL[4], sL[5], sL[6])
    end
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
            x1 = CC._mic3_inv(CC._load3(rx, ry, rz, j1) - rc, L64, invL64)
            mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

            j2 = ic; x2 = x1
            if k >= Int32(2)
                j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
                x2 = CC._mic3_inv(CC._load3(rx, ry, rz, j2) - rc, L64, invL64)
                mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
            end
            j3 = ic; x3 = x1
            if k >= Int32(3)
                j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
                x3 = CC._mic3_inv(CC._load3(rx, ry, rz, j3) - rc, L64, invL64)
                mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
            end
            j4 = ic; x4 = x1
            if k >= Int32(4)
                j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
                x4 = CC._mic3_inv(CC._load3(rx, ry, rz, j4) - rc, L64, invL64)
                mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
            end
            inv_mtot = inv(mtot)
            com = CC.SVector{3,Float64}(cx * inv_mtot, cy * inv_mtot, cz * inv_mtot)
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
    L = @inbounds Definitions.box_lengths(geom, Val(3))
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
        T1 = T(s * L1); T2 = T(s * L2); T3 = T(s * L3)
        L1n = Float64(T1); L2n = Float64(T2); L3n = Float64(T3)
        valid_vol = isfinite(s) && s > 0.0 && isfinite(L1n) && isfinite(L2n) && isfinite(L3n) &&
                    L1n > 0.0 && L2n > 0.0 && L3n > 0.0
        if !valid_vol
            if state[NL.DN_ERROR] == Int64(0)
                state[NL.DN_ERROR] = DN_BAROSTAT_ERROR
                state[NL.DN_VALID] = Int64(0)
            end
            buf[_BARO_S] = 1.0
            buf[_BARO_NEED_GRID] = 0.0
            return nothing
        end
        # The cluster/cell grid covers boxes down to `shrink` × the box of its host setup.
        # Valid shrinkage past `shrink` applies the box & coordinate scaling, then latches
        # `DN_CRESCALE_FALLBACK` right after scaling so the host boundary re-centers the grid,
        # recaptures graphs, and resumes this step cleanly from its rebuild section.
        need_grid = (L1n < shrink * buf[_BARO_REF]) ||
                    (L2n < shrink * buf[_BARO_REF + 1]) ||
                    (L3n < shrink * buf[_BARO_REF + 2])
        geom[1] = T1; geom[2] = T2; geom[3] = T3
        buf[_BARO_S] = s
        buf[_BARO_P] = P
        buf[_BARO_DV] += (s^3 - 1) * V
        buf[_BARO_EVENTS] += 1
        buf[_BARO_NEED_GRID] = need_grid ? 1.0 : 0.0
    end
    return nothing
end

function _baro_check_grid_kernel!(buf, state, counts)
    @inbounds if buf[_BARO_NEED_GRID] != 0.0
        if state[NL.DN_ERROR] == Int64(0)
            state[NL.DN_ERROR] = DN_CRESCALE_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            state[NL.DN_SECTION] = Int64(1)
        end
        if counts !== nothing && counts[CP.CL_ERR] == Int32(0)
            counts[CP.CL_ERR] = CP.CL_ERR_BAND_CROSS
        end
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

function _baro_scale_water_kernel!(rx, ry, rz, atoms, water_f23, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    sc = CuStaticSharedArray(T, 16)
    @inbounds if threadIdx().x == Int32(1)
        s64 = buf[_BARO_S]
        ds = T(s64 - 1.0)
        L = Definitions.box_lengths(geom, Val(3))
        Lx = L[1]; Ly = L[2]; Lz = L[3]
        Lox64 = Float64(Lx) / s64; Loy64 = Float64(Ly) / s64; Loz64 = Float64(Lz) / s64
        Lox = T(Lox64); Loy = T(Loy64); Loz = T(Loz64)
        sc[1] = ds
        sc[2] = Lox; sc[3] = Loy; sc[4] = Loz
        sc[5] = Lx;  sc[6] = Ly;  sc[7] = Lz
        sc[8] = T(Float64(Lx) - Lox64); sc[9] = T(Float64(Ly) - Loy64); sc[10] = T(Float64(Lz) - Loz64)
        sc[11] = one(T) / Lox; sc[12] = one(T) / Loy; sc[13] = one(T) / Loz
        sc[14] = one(T) / Lx;  sc[15] = one(T) / Ly;  sc[16] = one(T) / Lz
    end
    sync_threads()
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ds = sc[1]
        ids = atoms[i]; f2, f3 = water_f23[i]
        i1 = ids[1]; i2 = ids[2]; i3 = ids[3]

        # X
        x1 = rx[i1]; x2 = rx[i2]; x3 = rx[i3]
        if WRAP
            Lold = sc[2]; Ln = sc[5]; dL = sc[8]; inv_o = sc[11]; inv_n = sc[14]
            img2 = round((x1 - x2) * inv_o); img3 = round((x1 - x3) * inv_o)
            dx2 = muladd(img2, Lold, x2 - x1); dx3 = muladd(img3, Lold, x3 - x1)
            sh = ds * muladd(f2, dx2, muladd(f3, dx3, x1))
            rx[i1] = _mc_wrap_T_fast(x1 + sh, Ln, inv_n)
            rx[i2] = _mc_wrap_T_fast(x2 + muladd(-img2, dL, sh), Ln, inv_n)
            rx[i3] = _mc_wrap_T_fast(x3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = ds * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            rx[i1] = x1 + sh; rx[i2] = x2 + sh; rx[i3] = x3 + sh
        end

        # Y
        y1 = ry[i1]; y2 = ry[i2]; y3 = ry[i3]
        if WRAP
            Lold = sc[3]; Ln = sc[6]; dL = sc[9]; inv_o = sc[12]; inv_n = sc[15]
            img2 = round((y1 - y2) * inv_o); img3 = round((y1 - y3) * inv_o)
            dy2 = muladd(img2, Lold, y2 - y1); dy3 = muladd(img3, Lold, y3 - y1)
            sh = ds * muladd(f2, dy2, muladd(f3, dy3, y1))
            ry[i1] = _mc_wrap_T_fast(y1 + sh, Ln, inv_n)
            ry[i2] = _mc_wrap_T_fast(y2 + muladd(-img2, dL, sh), Ln, inv_n)
            ry[i3] = _mc_wrap_T_fast(y3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = ds * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            ry[i1] = y1 + sh; ry[i2] = y2 + sh; ry[i3] = y3 + sh
        end

        # Z
        z1 = rz[i1]; z2 = rz[i2]; z3 = rz[i3]
        if WRAP
            Lold = sc[4]; Ln = sc[7]; dL = sc[10]; inv_o = sc[13]; inv_n = sc[16]
            img2 = round((z1 - z2) * inv_o); img3 = round((z1 - z3) * inv_o)
            dz2 = muladd(img2, Lold, z2 - z1); dz3 = muladd(img3, Lold, z3 - z1)
            sh = ds * muladd(f2, dz2, muladd(f3, dz3, z1))
            rz[i1] = _mc_wrap_T_fast(z1 + sh, Ln, inv_n)
            rz[i2] = _mc_wrap_T_fast(z2 + muladd(-img2, dL, sh), Ln, inv_n)
            rz[i3] = _mc_wrap_T_fast(z3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = ds * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            rz[i1] = z1 + sh; rz[i2] = z2 + sh; rz[i3] = z3 + sh
        end
    end
    return nothing
end

function _baro_scale_star_cluster_kernel!(r, topo, invm, buf, geom, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    T = eltype(rx)
    sL = CuStaticSharedArray(Float64, 13)
    tid = threadIdx().x - Int32(1)
    @inbounds if tid < Int32(3)
        s = buf[_BARO_S]
        L = Definitions.box_lengths(geom, Val(3))
        Ln = tid == Int32(0) ? Float64(L[1]) : (tid == Int32(1) ? Float64(L[2]) : Float64(L[3]))
        Lo = Ln / s
        sL[tid + Int32(1)] = Ln
        sL[tid + Int32(4)] = inv(Ln)
        sL[tid + Int32(7)] = Lo
        sL[tid + Int32(10)] = inv(Lo)
        tid == Int32(0) && (sL[13] = s - 1.0)
    end
    sync_threads()
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        Lnew = (sL[1], sL[2], sL[3])
        invLn = (sL[4], sL[5], sL[6])
        Lold = (sL[7], sL[8], sL[9])
        invLo = (sL[10], sL[11], sL[12])
        ds = sL[13]
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = CC._load3(rx, ry, rz, ic)
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        r1 = CC._load3(rx, ry, rz, j1)
        x1 = WRAP ? CC._mic3_inv(r1 - rc, Lold, invLo) : (r1 - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

        j2 = ic; x2 = x1
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            r2 = CC._load3(rx, ry, rz, j2)
            x2 = WRAP ? CC._mic3_inv(r2 - rc, Lold, invLo) : (r2 - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        j3 = ic; x3 = x1
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            r3 = CC._load3(rx, ry, rz, j3)
            x3 = WRAP ? CC._mic3_inv(r3 - rc, Lold, invLo) : (r3 - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        j4 = ic; x4 = x1
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            r4 = CC._load3(rx, ry, rz, j4)
            x4 = WRAP ? CC._mic3_inv(r4 - rc, Lold, invLo) : (r4 - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end

        inv_mtot = inv(mtot)
        com = rc + CC.SVector{3,Float64}(cx * inv_mtot, cy * inv_mtot, cz * inv_mtot)
        d = ds * com
        pc = WRAP ? CC._mic3_inv(rc + d, Lnew, invLn) : (rc + d)
        rx[ic] = T(pc[1]); ry[ic] = T(pc[2]); rz[ic] = T(pc[3])
        p1 = WRAP ? CC._mic3_inv(rc + x1 + d, Lnew, invLn) : (rc + x1 + d)
        rx[j1] = T(p1[1]); ry[j1] = T(p1[2]); rz[j1] = T(p1[3])
        if k >= Int32(2)
            p2 = WRAP ? CC._mic3_inv(rc + x2 + d, Lnew, invLn) : (rc + x2 + d)
            rx[j2] = T(p2[1]); ry[j2] = T(p2[2]); rz[j2] = T(p2[3])
        end
        if k >= Int32(3)
            p3 = WRAP ? CC._mic3_inv(rc + x3 + d, Lnew, invLn) : (rc + x3 + d)
            rx[j3] = T(p3[1]); ry[j3] = T(p3[2]); rz[j3] = T(p3[3])
        end
        if k >= Int32(4)
            p4 = WRAP ? CC._mic3_inv(rc + x4 + d, Lnew, invLn) : (rc + x4 + d)
            rx[j4] = T(p4[1]); ry[j4] = T(p4[2]); rz[j4] = T(p4[3])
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
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            kw(k2, (state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom), length(atoms))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            kw(k2, (state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom), length(atoms))
        end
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

function _baro_zero_vtr_kernel!(vtr)
    @inbounds vtr[1] = 0.0
    return nothing
end

function _baro_vbond_rows_kernel!(buf, fx, N::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w = 0.0
    @inbounds begin
        vb = _find(fx, Val(:vbond))
        if vb !== nothing && i <= N
            w = Float64(vb.vbond[i, 1]) + Float64(vb.vbond[i, 2]) + Float64(vb.vbond[i, 3])
        end
    end
    w = _block_sum(w)
    threadIdx().x == Int32(1) && Definitions.@red buf[_BARO_W] += w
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
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            launch && k2(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom;
                         threads=256, blocks=cld(max(length(atoms), 1), 256))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            launch && k2(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom;
                         threads=256, blocks=cld(max(length(atoms), 1), 256))
        end
    end
    return nothing
end

"""Full molecular virial sample using the fast `VTRACE` pair kernels (`E=false, trace=true`)
plus bonded virial rows (`vbond`) and intramolecular rigid-water & constraint-cluster virials."""
function enqueue_virial_trace_full_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state; vtr = b.eng.vtrace
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_trace_kernel!, bar.buf, vtr)
    launch && k0(state, _baro_trace_kernel!, bar.buf, vtr; threads=1, blocks=1)
    if _find(run.fx, Val(:vbond)) !== nothing
        k1 = @cuda launch=false NL._device_if_valid!(state, _baro_vbond_rows_kernel!, bar.buf, run.fx, Int32(N))
        kw(k1, (state, _baro_vbond_rows_kernel!, bar.buf, run.fx, Int32(N)), N)
    end
    if bar.waters !== nothing
        atoms, im = bar.waters
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            kw(k2, (state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom), length(atoms))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            kw(k2, (state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom), length(atoms))
        end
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

"""Can the step before an event use a trace step? Not with bonded virial rows or LJ
bond-exclusion corrections on `ClusterPairEngine` (they keep per-particle virial rows only)."""
virial_trace_ok(run) = run.cluster !== nothing &&
    (run.cluster.eng isa CP.CellMatrixEngine || run.cluster.eng.corrections === nothing) &&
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
        if bar.has_free
            k4 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap)
            kw(k4, (state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap), N)
        end
        if bar.waters !== nothing
            atoms = bar.waters[1]
            k5 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
            kw(k5, (state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap), length(atoms); threads=128)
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
    if b.eng isa CP.CellMatrixEngine && b.eng.nstlist == Int32(0)
        k6c = @cuda launch=false NL._device_if_valid!(state, CP._cm_request_rebuild_kernel!, b.eng.need_rebuild)
        launch && k6c(state, CP._cm_request_rebuild_kernel!, b.eng.need_rebuild; threads=1, blocks=1)
    end
    cnts = b.eng === nothing ? nothing : CP.engine_counts(b.eng)
    k7 = @cuda launch=false NL._device_if_valid!(state, _baro_check_grid_kernel!, bar.buf, state, cnts)
    launch && k7(state, _baro_check_grid_kernel!, bar.buf, state, cnts; threads=1, blocks=1)
    b.solver === nothing || ES.device_influence!(b.solver, geom; launch, virial_mode=:trace)
    (hasproperty(b, :dsolver) && b.dsolver !== nothing) && ES.device_dispersion_influence!(b.dsolver, geom; launch, virial_mode=:trace)
    return nothing
end

# Reference positions of the run's exact lists: the ELL rows (always displacement-triggered) and
# a cluster list without fixed intervals.
function _exact_list_refs(run, b)
    out = Any[]
    nb = run.neighbors.list
    (nb.rref_z !== nothing && length(nb.rref_x) == length(run.r[1])) && push!(out, (nb.rref_x, nb.rref_y, nb.rref_z))
    eng = b.eng
    (eng isa CP.ClusterPairEngine && eng.list.nstlist == 0) && push!(out, (eng.list.rx0, eng.list.ry0, eng.list.rz0))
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

"""Refresh full 6-component reciprocal virial coefficients at the current device box
(needed only when full tensor observables or explicit host evaluations run after fast
`:trace`/`:none` barostat refreshes)."""
function _refresh_baro_full_virial!(run)
    _has_barostat(run) || return nothing
    geom = run.neighbors.geom
    if run.cluster === nothing
        run.mesh === nothing || ES.device_influence!(run.mesh.solver, geom; virial_mode=:full)
        return nothing
    end
    b = run.cluster
    b.solver === nothing || ES.device_influence!(b.solver, geom; virial_mode=:full)
    b.dsolver === nothing || ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=:full)
    return nothing
end

"""Host mirrors of the device box after device events (boundaries only: one small read)."""
function sync_device_box!(e, st)
    _has_barostat(e.run) || return nothing
    if e.run.cluster === nothing   # ELL run
        g = Array(e.run.neighbors.geom); box = (g[1], g[2], g[3])
        box == st.box3 && return nothing
        st.box3 = box; e.run.neighbors.box = box; e.graph_box = box
        if e.run.mesh !== nothing
            e.run.mesh.solver.box = Float64.(box); ES._refresh_background!(e.run.mesh.solver)
            ES.ensure_influence_table!(e.run.mesh.solver, box) && (e.stale = true)
            ES.device_influence!(e.run.mesh.solver, e.run.neighbors.geom; virial_mode=:full)
        end
        bar = e.run.barostat
        if bar isa DeviceCRescale && _list_needed(e.run)
            ref = Array(view(bar.buf, _BARO_REF:_BARO_REF + 2))
            if any(d -> Float64(box[d]) < (CP.GEOMETRY_SHRINK + 0.005) * ref[d], 1:3)
                realloc = NL.set_device_box!(e.run.neighbors, box, e.run.r)
                copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
                e.stale = true
                realloc && (e.stale_storage = true)
            end
        end
        return nothing
    end
    b = e.run.cluster
    g = Array(e.run.neighbors.geom)
    box = (g[1], g[2], g[3])
    box == st.box3 && return nothing
    st.box3 = box
    e.run.neighbors.box = box
    CP.set_engine_box!(b.eng, box)
    if b.solver !== nothing
        b.solver.box = Float64.(box); ES._refresh_background!(b.solver)
        ES.ensure_influence_table!(b.solver, box) && (e.stale = true)
        ES.device_influence!(b.solver, e.run.neighbors.geom; virial_mode=:full)
    end
    if b.dsolver !== nothing
        b.dsolver.box = Float64.(box); ES._refresh_dispersion_zero_mode!(b.dsolver)
        ES.ensure_dispersion_influence_table!(b.dsolver, box) && (e.stale = true)
        ES.device_dispersion_influence!(b.dsolver, e.run.neighbors.geom; virial_mode=:full)
    end
    bar = b.barostat
    if bar isa DeviceCRescale
        ref = Array(view(bar.buf, _BARO_REF:_BARO_REF + 2))
        if any(d -> Float64(box[d]) < (CP.GEOMETRY_SHRINK + 0.005) * ref[d], 1:3)
            realloc = CP.setup!(b.eng, box)
            realloc && _sync_mesh_perm!(b)
            copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
            e.stale = true
            realloc && (e.stale_storage = true)
        end
    end
    e.graph_box = box   # the graphs read the device box: no recapture unless stale
    return nothing
end

"""Recover cleanly from a `DeviceCRescale` box shrinkage past `CP.GEOMETRY_SHRINK * L_ref`:
re-center the neighbor grid and spectral tables at the already-scaled device box, recapture
graphs, finish the interrupted event step from its rebuild section (without re-running drift
or the barostat event), and replay any skipped steps."""
function _recover_crescale_fallback!(e, st, status)
    run = e.run; ws = run.neighbors
    b = _baro_ctx(run); bar = b.barostat::DeviceCRescale
    lost = e.launched - (status.step - e.device_step0)
    1 <= lost <= length(e.flags) ||
        error("Device engine C-rescale fallback recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags = copy(e.flags[end - lost + 1:end]); section = NL.section_of(ws)
    g = Array(ws.geom)
    box = (g[1], g[2], g[3])

    if run.cluster !== nothing
        eng = run.cluster.eng
        fill!(CP.engine_counts(eng), Int32(0))
        realloc = CP.setup!(eng, box)
        realloc && _sync_mesh_perm!(run.cluster)
        if b.solver !== nothing
            b.solver.box = Float64.(box)
            ES._refresh_background!(b.solver)
            ES.ensure_influence_table!(b.solver, box)
            ES.device_influence!(b.solver, ws.geom; virial_mode=:full)
        end
        if b.dsolver !== nothing
            b.dsolver.box = Float64.(box)
            ES._refresh_dispersion_zero_mode!(b.dsolver)
            ES.ensure_dispersion_influence_table!(b.dsolver, box)
            ES.device_dispersion_influence!(b.dsolver, ws.geom; virial_mode=:full)
        end
    else
        NL.set_device_box!(ws, box, run.r)
        if run.mesh !== nothing
            run.mesh.solver.box = Float64.(box)
            ES._refresh_background!(run.mesh.solver)
            ES.ensure_influence_table!(run.mesh.solver, box)
            ES.device_influence!(run.mesh.solver, ws.geom; virial_mode=:full)
        end
    end

    copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
    copyto!(view(bar.buf, _BARO_NEED_GRID:_BARO_NEED_GRID), Float64[0.0])
    st.box3 = box
    ws.box = box
    e.graph_box = box
    e.stale = false
    e.stale_storage = false

    @info "Device engine: C-rescale box shrank past grid margin → re-centered grid at $box; replaying $lost step(s)"
    control_valid!(ws)
    _recapture!(e; warm=false)

    if run.cluster !== nothing
        eng = run.cluster.eng
        if eng isa CP.CellMatrixEngine
            # capture_virial_graph inside _recapture! runs a warmup enqueue_pairs! that clears need_rebuild
            fill!(eng.need_rebuild, Int32(1))
        else
            CP.request_build!(eng.list)
        end
        vtr_rec = flags[1] == 3 && virial_trace_ok(run)
        en_rec = flags[1] == 1 || flags[1] == 6 || (flags[1] == 3 && !vtr_rec)
        CUDA.launch(CUDA.instantiate(cluster_step_graph(run, run.cluster; energy=en_rec, virial=vtr_rec, resume=section)))
        e.build_pending = false
        _replay_cluster_flags!(e, st, view(flags, 2:length(flags)))
    else
        NL.rearm_capacity_rebuild!(ws)
        en1 = flags[1] == 1
        sections, suffix = step_plan(run)
        CUDA.launch(resume_graph(run, sections, section, suffix(en1)))
        enqueue_csvr_draws_now!(run)
        for f in view(flags, 2:length(flags))
            g_step = f == 4 ? e.sort : f == 2 ? e.event : f == 1 ? e.sampled : e.plain
            g_step isa SplitStep ? _launch_split!(g_step, e, st) : CUDA.launch(g_step)
        end
    end
    e.recoveries += 1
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
    G_save::Any                          # saved Coulomb mesh G/Vc for O(1) D2D restore on reject
    Vc_save::Any
    dG_save::Any                         # saved dispersion mesh G/Vc for O(1) D2D restore on reject
    dVc_save::Any
    unwrap::Union{Nothing,NTuple{3,CuVector{T}}}
    # Molecular grouping (4 disjoint buckets: free atoms, rigid waters, small bonded <=64, large bonded >64)
    free_idx::CuVector{Int32}
    waters::Any                          # (atoms, inverse_masses) or nothing
    water_f23::Any                       # precomputed (m2/M, m3/M) per water in T, or nothing
    mol_off::CuVector{Int32}             # small bonded molecules (1 thread / mol)
    mol_atoms::CuVector{Int32}
    mol_parent::CuVector{Int32}
    mol_mass::CuVector{Float64}
    mol_mass_T::CuVector{T}
    whole_x::CuVector{T}
    whole_y::CuVector{T}
    whole_z::CuVector{T}
    # Large bonded molecules (>64 atoms, e.g. proteins): Euler-tour SMEM scan (<=4096 atoms)
    # with automatic level-synchronous BFS fallback for giant molecules (>4096 atoms).
    lmol_atom_off::CuVector{Int32}       # length n_large + 1 (ranges into lmol_atoms)
    lmol_lvl_ptr::CuVector{Int32}        # length n_large + 1 (ranges into lmol_lvl_off)
    lmol_lvl_off::CuVector{Int32}        # per-level start/end indices in lmol_atoms
    lmol_atoms::CuVector{Int32}
    lmol_parent::CuVector{Int32}         # parent index in lmol_atoms (0 for level-0 root)
    lmol_parent_atom::CuVector{Int32}    # parent global atom id (0 for root)
    lmol_in::CuVector{Int32}             # Euler tour entry position (0 for root)
    lmol_out::CuVector{Int32}            # Euler tour exit position (0 for root)
    lmol_tour_len::CuVector{Int32}       # 2*(M-1) per large molecule
    lmol_max_tour::Int                   # max tour length across large molecules
    lmol_mass::CuVector{Float64}
    lmol_mass_T::CuVector{T}
    lmol_invM::CuVector{T}               # precomputed 1 / M_tot per large molecule
    lwhole_x::CuVector{Float64}
    lwhole_y::CuVector{Float64}
    lwhole_z::CuVector{Float64}
    # Device-resident fast MC CUDA graph cache, working-list save buffers & status flags
    # ([1]=fast_ran, [2]=rejected, [3]=accepted)
    mc_flags::CuVector{Int32}
    mc_fast_graph::Base.RefValue{Any}
    wlist_save::Base.RefValue{Any}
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

function _build_mc_molecules(st::SC.SimulationState{T}, scale::Symbol) where {T}
    N = length(st.rx)
    masses = st.mass_particle === nothing ? fill(Float64(st.mass), N) : Float64.(Array(st.mass_particle))
    if scale === :atoms
        return (Float64(N), CuArray(Int32.(1:N)), nothing,
                CuArray(Int32[1]), CuArray(Int32[]), CuArray(Int32[]), CuArray(Float64[]), CuArray(T[]),
                CUDA.zeros(T, 1), CUDA.zeros(T, 1), CUDA.zeros(T, 1),
                CuArray(Int32[1]), CuArray(Int32[1]), CuArray(Int32[1]),
                CuArray(Int32[]), CuArray(Int32[]), CuArray(Int32[]),
                CuArray(Int32[]), CuArray(Int32[]), CuArray(Int32[]), 0,
                CuArray(Float64[]), CuArray(T[]), CuArray(T[]),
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

    # 4. BFS connected components over non-water atoms (bucket <=64 small vs >64 large)
    visited = copy(in_water)
    free_vec = Int32[]
    off_vec = Int32[]
    atoms_vec = Int32[]
    parent_vec = Int32[]
    mass_vec = Float64[]
    loff_vec = Int32[]
    llvl_ptr = Int32[]
    llvl_off = Int32[]
    latoms_vec = Int32[]
    lparent_vec = Int32[]
    lpatom_vec = Int32[]
    lin_vec = Int32[]
    lout_vec = Int32[]
    ltour_len_vec = Int32[]
    lmax_tour = 0
    lmass_vec = Float64[]
    n_mol_bonded = 0

    for i in 1:N
        visited[i] && continue
        if isempty(adj[i])
            visited[i] = true
            push!(free_vec, Int32(i))
        else
            # Collect full connected component first
            comp = Int[i]
            visited[i] = true
            head = 1
            while head <= length(comp)
                u = comp[head]
                for v in adj[u]
                    visited[v] && continue
                    visited[v] = true
                    push!(comp, v)
                end
                head += 1
            end
            n_mol_bonded += 1
            if length(comp) <= 64
                start_pos = length(atoms_vec) + 1
                push!(off_vec, Int32(start_pos))
                seen = Dict{Int,Int}(comp[1] => start_pos)
                push!(atoms_vec, Int32(comp[1]))
                push!(parent_vec, Int32(0))
                push!(mass_vec, masses[comp[1]])
                qhead = start_pos
                while qhead <= length(atoms_vec)
                    u = Int(atoms_vec[qhead])
                    for v in adj[u]
                        haskey(seen, v) && continue
                        seen[v] = length(atoms_vec) + 1
                        push!(atoms_vec, Int32(v))
                        push!(parent_vec, Int32(qhead))
                        push!(mass_vec, masses[v])
                    end
                    qhead += 1
                end
            else
                # Large molecule (e.g. protein): find approximate tree center via double-BFS
                # to halve spanning-tree depth for level-synchronous GPU BFS.
                function _farthest(src::Int)
                    dist = Dict{Int,Int}(src => 0)
                    par = Dict{Int,Int}(src => 0)
                    q = Int[src]
                    qh = 1
                    while qh <= length(q)
                        u = q[qh]; du = dist[u]
                        for v in adj[u]
                            haskey(dist, v) && continue
                            dist[v] = du + 1; par[v] = u; push!(q, v)
                        end
                        qh += 1
                    end
                    return q[end], par
                end
                u1, _ = _farthest(comp[1])
                u2, par12 = _farthest(u1)
                path = Int[u2]
                cur = u2
                while par12[cur] != 0
                    cur = par12[cur]; push!(path, cur)
                end
                root = path[cld(length(path), 2)]
                start_pos = length(latoms_vec) + 1
                push!(loff_vec, Int32(start_pos))
                push!(llvl_ptr, Int32(length(llvl_off) + 1))
                seen = Dict{Int,Int}(root => start_pos)
                push!(latoms_vec, Int32(root))
                push!(lparent_vec, Int32(0))
                push!(lpatom_vec, Int32(0))
                push!(lmass_vec, masses[root])
                push!(llvl_off, Int32(start_pos))
                lvl_lo = start_pos
                lvl_hi = start_pos
                while lvl_lo <= lvl_hi
                    next_lo = length(latoms_vec) + 1
                    for k in lvl_lo:lvl_hi
                        u = Int(latoms_vec[k])
                        for v in adj[u]
                            haskey(seen, v) && continue
                            seen[v] = length(latoms_vec) + 1
                            push!(latoms_vec, Int32(v))
                            push!(lparent_vec, Int32(k))
                            push!(lpatom_vec, Int32(u))
                            push!(lmass_vec, masses[v])
                        end
                    end
                    push!(llvl_off, Int32(length(latoms_vec) + 1))
                    lvl_lo = next_lo
                    lvl_hi = length(latoms_vec)
                end
                # Build Euler tour of this spanning tree for O(1)-pass parallel GPU unwrap
                M = length(latoms_vec) - start_pos + 1
                children = [Int[] for _ in 1:M]
                for loc in 2:M
                    p_loc = Int(lparent_vec[start_pos + loc - 1]) - start_pos + 1
                    push!(children[p_loc], loc)
                end
                in_p = zeros(Int32, M)
                out_p = zeros(Int32, M)
                stk = Tuple{Int,Int}[]
                for c in Iterators.reverse(children[1])
                    push!(stk, (c, 0))
                end
                tpos = Int32(0)
                while !isempty(stk)
                    node, ph = pop!(stk)
                    if ph == 0
                        tpos += Int32(1)
                        in_p[node] = tpos
                        push!(stk, (node, 1))
                        for c in Iterators.reverse(children[node])
                            push!(stk, (c, 0))
                        end
                    else
                        tpos += Int32(1)
                        out_p[node] = tpos
                    end
                end
                append!(lin_vec, in_p)
                append!(lout_vec, out_p)
                push!(ltour_len_vec, tpos)
                lmax_tour = max(lmax_tour, Int(tpos))
            end
        end
    end
    push!(off_vec, Int32(length(atoms_vec) + 1))
    push!(loff_vec, Int32(length(latoms_vec) + 1))
    push!(llvl_ptr, Int32(length(llvl_off) + 1))
    isempty(llvl_off) && push!(llvl_off, Int32(1))

    n_mol = Float64(length(free_vec) + n_waters + n_mol_bonded)
    nscratch = max(length(atoms_vec), 1)
    lnscratch = max(length(latoms_vec), 1)
    nlarge = length(loff_vec) - 1
    linvm_vec = Vector{T}(undef, nlarge)
    for m in 1:nlarge
        s0 = Int(loff_vec[m]); s1 = Int(loff_vec[m + 1]) - 1
        mtot = 0.0
        for k in s0:s1
            mtot += lmass_vec[k]
        end
        linvm_vec[m] = T(1.0 / mtot)
    end
    return (n_mol, CuArray(free_vec), waters,
            CuArray(off_vec), CuArray(atoms_vec), CuArray(parent_vec), CuArray(mass_vec), CuArray(T.(mass_vec)),
            CUDA.zeros(T, nscratch), CUDA.zeros(T, nscratch), CUDA.zeros(T, nscratch),
            CuArray(loff_vec), CuArray(llvl_ptr), CuArray(llvl_off),
            CuArray(latoms_vec), CuArray(lparent_vec), CuArray(lpatom_vec),
            CuArray(lin_vec), CuArray(lout_vec), CuArray(ltour_len_vec), lmax_tour,
            CuArray(lmass_vec), CuArray(T.(lmass_vec)), CuArray(linvm_vec),
            CUDA.zeros(Float64, lnscratch), CUDA.zeros(Float64, lnscratch), CUDA.zeros(Float64, lnscratch))
end

function DeviceMonteCarloBarostat(st::SC.SimulationState{T}, mc::SC.MonteCarloBarostatSpec;
                                  min_box_cutoff::Float64=0.0, check_grid::Bool=true) where {T}
    N = length(st.rx)
    boxF = Float64.(collect(st.box3))
    min_box_eff = min_box_cutoff > 0.0 ? min_box_cutoff : Float64(eps(T)) * minimum(boxF)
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

    G_save   = st.electrostatics === nothing ? nothing : similar(st.electrostatics.ws.G)
    Vc_save  = st.electrostatics === nothing ? nothing : similar(st.electrostatics.ws.Vc)
    dG_save  = st.dispersion === nothing ? nothing : similar(st.dispersion.ws.G)
    dVc_save = st.dispersion === nothing ? nothing : similar(st.dispersion.ws.Vc)

    n_mol, free_idx, waters, mol_off, mol_atoms, mol_parent, mol_mass, mol_mass_T, wx, wy, wz,
        loff, llptr, lloff, latoms, lpar, lpatom, lin, lout, ltour_len, lmax_tour,
        lmass, lmass_T, linvm, lwx, lwy, lwz =
        _build_mc_molecules(st, mc.scale)
    water_f23 = waters === nothing ? nothing : _precompute_water_f23(T, waters[2])

    return DeviceMonteCarloBarostat{T}(
        mc.pressure_xy, mc.pressure_z, mc.kT, mode_code, mc.seed, mc.tune, V0, n_mol,
        min_box_eff, check_grid, CuArray(hbuf), CUDA.zeros(Float64, nblocks),
        r_save, unwrap_save, f_save, Epot_save, Vglobal_save, G_save, Vc_save, dG_save, dVc_save, unwrap,
        free_idx, waters, water_f23, mol_off, mol_atoms, mol_parent, mol_mass, mol_mass_T, wx, wy, wz,
        loff, llptr, lloff, latoms, lpar, lpatom, lin, lout, ltour_len, lmax_tour,
        lmass, lmass_T, linvm, lwx, lwy, lwz,
        CUDA.zeros(Int32, 3), Ref{Any}(nothing), Ref{Any}(nothing),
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

@inline function _mc_wrap_T_inv(::Type{T}, x::Float64, L::T, invLf::Float64) where {T}
    Lf = Float64(L)
    w = T(x - Lf * floor(x * invLf + 0.5))
    h = T(0.5) * L
    w >= h && (w -= L)
    w < -h && (w += L)
    return clamp(w, -h, h)
end

@inline function _mc_min_image_inv(dx::Float64, L::Float64, invL::Float64)
    return dx - L * round(dx * invL)
end

@inline function _mc_min_image_T(dx::T, L::T, invL::T) where {T}
    return dx - L * round(dx * invL)
end

@inline function _mc_wrap_T_fast(x::T, L::T, invL::T) where {T}
    w = x - L * floor(muladd(x, invL, T(0.5)))
    h = T(0.5) * L
    w = ifelse(w >= h, w - L, w)
    w = ifelse(w < -h, w + L, w)
    return clamp(w, -h, h)
end

@inline _block_sum_T(x::Float64) = _block_sum(x)
@inline function _block_sum_T(x::Float32)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    wid = (threadIdx().x - Int32(1)) >> Int32(5)
    for off in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        x += CUDA.shfl_down_sync(0xffffffff, x, off)
    end
    sh = CuStaticSharedArray(Float32, 32)
    lane == Int32(0) && (@inbounds sh[wid + Int32(1)] = x)
    sync_threads()
    nw = (blockDim().x + Int32(31)) >> Int32(5)
    x = (threadIdx().x <= nw) ? (@inbounds sh[threadIdx().x]) : 0.0f0
    if wid == Int32(0)
        for off in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
            x += CUDA.shfl_down_sync(0xffffffff, x, off)
        end
    end
    return x
end

# Feature-detected adapter for Stream 1's E_SCALAR (`Val(:scalar)` + `eng.E_scalar`).
@inline _mc_use_scalar_energy(eng) = hasproperty(eng, :E_scalar)
@inline _mc_has_bonded_energy(run) = any(
    f -> !(f isa Union{UnwrapFeature,MassFeature,BondExclusionFeature,CollisionFeature,
                       RigidWaterFeature,ConstraintClustersFeature,OUFeature}),
    run.features)

function _mc_enqueue_pairs_energy!(eng::CP.ClusterPairEngine)
    if _mc_use_scalar_energy(eng)
        CP.enqueue_pairs!(eng, Val(:scalar), Val(false); trace=false)
    else
        CP.enqueue_pairs!(eng, true, Val(false))
    end
    return nothing
end
function _mc_enqueue_pairs_energy!(cm::CP.CellMatrixEngine)
    CP.enqueue_pairs!(cm, Val(:scalar); trace=false)
    return nothing
end

function _mc_enqueue_scatter_energy!(eng::CP.ClusterPairEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V; add::Bool=false)
    if _mc_use_scalar_energy(eng)
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, Val(:scalar); trace=false, add=add)
    else
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, true; add=add)
    end
    return nothing
end
function _mc_enqueue_scatter_energy!(cm::CP.CellMatrixEngine, rx, ry, rz, q, typ, fx, fy, fz, Epot, V; add::Bool=false)
    CP.enqueue_unsort_scatter!(cm, rx, ry, rz, q, fx, fy, fz, Epot, V, Val(:scalar); add=add)
    CP.enqueue_exclusions!(cm, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, Val(:scalar); trace=false)
    return nothing
end

function _mc_mesh_energy_terms(cb)
    ubg_q = cb.solver === nothing ? 0.0 : ES._ubg_v(cb.solver)
    ubg_d = cb.dsolver === nothing ? 0.0 : -cb.dsolver.zcoef * (cb.dsolver.s6total^2)
    ubg_v = ubg_q + ubg_d
    if cb.dual !== nothing
        return cb.dual.acc, nothing, ubg_v
    end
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
                                  state=nothing, launch::Bool=true)
    eng = cb.eng
    use_scalar = _mc_use_scalar_energy(eng)
    e_scalar = use_scalar ? eng.E_scalar : nothing
    acc_q, acc_d, ubg_v = _mc_mesh_energy_terms(cb)
    need_epot = !use_scalar || _mc_has_bonded_energy(run)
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
        j = tid
        while j <= nw
            dst_cj[j] = src_cj[j]
            dst_xid[j] = src_xid[j]
            j2 = j + j
            dst_m8[j2 - Int32(1)] = src_m8[j2 - Int32(1)]
            dst_m8[j2] = src_m8[j2]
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
    ws = (similar(L.sciw), similar(L.cjw), similar(L.m8w), similar(L.xidw))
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

# Molecular COM scaling kernels (native-T with full-precision delta ds = T(s - 1.0) and dL = T(Lnew - Lold))
function _mc_scale_free_kernel!(rx, ry, rz, free_idx, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(free_idx) && return nothing
    @inbounds begin
        i = free_idx[t]
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        L = Definitions.box_lengths(geom, Val(3))
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        x = muladd(xi, dsx, xi); y = muladd(yi, dsy, yi); z = muladd(zi, dsz, zi)
        if WRAP
            rx[i] = _mc_wrap_T_fast(x, L[1], one(T) / L[1])
            ry[i] = _mc_wrap_T_fast(y, L[2], one(T) / L[2])
            rz[i] = _mc_wrap_T_fast(z, L[3], one(T) / L[3])
        else
            rx[i] = x; ry[i] = y; rz[i] = z
        end
    end
    return nothing
end

@inline function _mc_load_water_scale_consts!(sc, buf, geom, ::Type{T}) where {T}
    @inbounds if threadIdx().x == Int32(1)
        sc[1] = T(buf[_MC_SX] - 1.0); sc[2] = T(buf[_MC_SY] - 1.0); sc[3] = T(buf[_MC_SZ] - 1.0)
        Lox64 = buf[_MC_BOX_SAVE]; Loy64 = buf[_MC_BOX_SAVE + Int32(1)]; Loz64 = buf[_MC_BOX_SAVE + Int32(2)]
        Lox = T(Lox64); Loy = T(Loy64); Loz = T(Loz64)
        L = Definitions.box_lengths(geom, Val(3))
        Lx = L[1]; Ly = L[2]; Lz = L[3]
        sc[4] = Lox; sc[5] = Loy; sc[6] = Loz
        sc[7] = Lx;  sc[8] = Ly;  sc[9] = Lz
        sc[10] = T(Float64(Lx) - Lox64); sc[11] = T(Float64(Ly) - Loy64); sc[12] = T(Float64(Lz) - Loz64)
        sc[13] = one(T) / Lox; sc[14] = one(T) / Loy; sc[15] = one(T) / Loz
        sc[16] = one(T) / Lx;  sc[17] = one(T) / Ly;  sc[18] = one(T) / Lz
    end
    sync_threads()
    return nothing
end

@inline function _mc_scale_water_body!(rx, ry, rz, i1::Int32, i2::Int32, i3::Int32,
                                       f2::T, f3::T, sc, ::Val{WRAP}) where {T,WRAP}
    @inbounds begin
        # X
        x1 = rx[i1]; x2 = rx[i2]; x3 = rx[i3]
        if WRAP
            ds = sc[1]; Lold = sc[4]; Ln = sc[7]; dL = sc[10]; inv_o = sc[13]; inv_n = sc[16]
            img2 = round((x1 - x2) * inv_o); img3 = round((x1 - x3) * inv_o)
            dx2 = muladd(img2, Lold, x2 - x1); dx3 = muladd(img3, Lold, x3 - x1)
            sh = ds * muladd(f2, dx2, muladd(f3, dx3, x1))
            rx[i1] = _mc_wrap_T_fast(x1 + sh, Ln, inv_n)
            rx[i2] = _mc_wrap_T_fast(x2 + muladd(-img2, dL, sh), Ln, inv_n)
            rx[i3] = _mc_wrap_T_fast(x3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[1] * muladd(f2, x2 - x1, muladd(f3, x3 - x1, x1))
            rx[i1] = x1 + sh; rx[i2] = x2 + sh; rx[i3] = x3 + sh
        end
        # Y
        y1 = ry[i1]; y2 = ry[i2]; y3 = ry[i3]
        if WRAP
            ds = sc[2]; Lold = sc[5]; Ln = sc[8]; dL = sc[11]; inv_o = sc[14]; inv_n = sc[17]
            img2 = round((y1 - y2) * inv_o); img3 = round((y1 - y3) * inv_o)
            dy2 = muladd(img2, Lold, y2 - y1); dy3 = muladd(img3, Lold, y3 - y1)
            sh = ds * muladd(f2, dy2, muladd(f3, dy3, y1))
            ry[i1] = _mc_wrap_T_fast(y1 + sh, Ln, inv_n)
            ry[i2] = _mc_wrap_T_fast(y2 + muladd(-img2, dL, sh), Ln, inv_n)
            ry[i3] = _mc_wrap_T_fast(y3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[2] * muladd(f2, y2 - y1, muladd(f3, y3 - y1, y1))
            ry[i1] = y1 + sh; ry[i2] = y2 + sh; ry[i3] = y3 + sh
        end
        # Z
        z1 = rz[i1]; z2 = rz[i2]; z3 = rz[i3]
        if WRAP
            ds = sc[3]; Lold = sc[6]; Ln = sc[9]; dL = sc[12]; inv_o = sc[15]; inv_n = sc[18]
            img2 = round((z1 - z2) * inv_o); img3 = round((z1 - z3) * inv_o)
            dz2 = muladd(img2, Lold, z2 - z1); dz3 = muladd(img3, Lold, z3 - z1)
            sh = ds * muladd(f2, dz2, muladd(f3, dz3, z1))
            rz[i1] = _mc_wrap_T_fast(z1 + sh, Ln, inv_n)
            rz[i2] = _mc_wrap_T_fast(z2 + muladd(-img2, dL, sh), Ln, inv_n)
            rz[i3] = _mc_wrap_T_fast(z3 + muladd(-img3, dL, sh), Ln, inv_n)
        else
            sh = sc[3] * muladd(f2, z2 - z1, muladd(f3, z3 - z1, z1))
            rz[i1] = z1 + sh; rz[i2] = z2 + sh; rz[i3] = z3 + sh
        end
    end
    return nothing
end

function _mc_scale_water_kernel!(rx, ry, rz, atoms, inverse_masses, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    sc = CuStaticSharedArray(T, 18)
    _mc_load_water_scale_consts!(sc, buf, geom, T)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ids = atoms[i]; w = inverse_masses[i]
        p23 = w[2] * w[3]; p13 = w[1] * w[3]; p12 = w[1] * w[2]
        invS = one(T) / (p23 + p13 + p12)
        _mc_scale_water_body!(rx, ry, rz, ids[1], ids[2], ids[3], p13 * invS, p12 * invS, sc, Val(WRAP))
    end
    return nothing
end

function _mc_scale_water_fast_kernel!(rx, ry, rz, atoms, water_f23, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    sc = CuStaticSharedArray(T, 18)
    _mc_load_water_scale_consts!(sc, buf, geom, T)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(atoms) && return nothing
    @inbounds begin
        ids = atoms[i]; f2, f3 = water_f23[i]
        _mc_scale_water_body!(rx, ry, rz, ids[1], ids[2], ids[3], f2, f3, sc, Val(WRAP))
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
        dsx = T(buf[_MC_SX] - 1.0); dsy = T(buf[_MC_SY] - 1.0); dsz = T(buf[_MC_SZ] - 1.0)
        Lold_x = T(buf[_MC_BOX_SAVE]); Lold_y = T(buf[_MC_BOX_SAVE + Int32(1)]); Lold_z = T(buf[_MC_BOX_SAVE + Int32(2)])
        L = Definitions.box_lengths(geom, Val(3))
        inv_ox = one(T) / Lold_x; inv_oy = one(T) / Lold_y; inv_oz = one(T) / Lold_z
        inv_nx = one(T) / L[1];   inv_ny = one(T) / L[2];   inv_nz = one(T) / L[3]

        # Pass 1: BFS unwrap along spanning tree in Lold and accumulate mass-weighted COM in T
        M = zero(T); cx = zero(T); cy = zero(T); cz = zero(T)
        for k in s0:s1
            idx = mol_atoms[k]
            p = mol_parent[k]
            xk = rx[idx]; yk = ry[idx]; zk = rz[idx]
            if WRAP && p > Int32(0)
                px = wx[p]; py = wy[p]; pz = wz[p]
                xk = px + _mc_min_image_T(xk - px, Lold_x, inv_ox)
                yk = py + _mc_min_image_T(yk - py, Lold_y, inv_oy)
                zk = pz + _mc_min_image_T(zk - pz, Lold_z, inv_oz)
            end
            wx[k] = xk; wy[k] = yk; wz[k] = zk
            mk = mol_mass[k]
            M += mk; cx = muladd(mk, xk, cx); cy = muladd(mk, yk, cy); cz = muladd(mk, zk, cz)
        end
        invM = one(T) / M
        shx = dsx * (cx * invM)
        shy = dsy * (cy * invM)
        shz = dsz * (cz * invM)

        # Pass 2: rigid translation of every atom in molecule, then wrap into Lnew
        for k in s0:s1
            idx = mol_atoms[k]
            px = wx[k] + shx; py = wy[k] + shy; pz = wz[k] + shz
            if WRAP
                rx[idx] = _mc_wrap_T_fast(px, L[1], inv_nx)
                ry[idx] = _mc_wrap_T_fast(py, L[2], inv_ny)
                rz[idx] = _mc_wrap_T_fast(pz, L[3], inv_nz)
            else
                rx[idx] = px; ry[idx] = py; rz[idx] = pz
            end
        end
    end
    return nothing
end

# Parallel level-synchronous BFS molecular scaling (1 block of 256 threads per large molecule)
function _mc_scale_large_mol_kernel!(rx, ry, rz, lmol_atom_off, lmol_lvl_ptr, lmol_lvl_off,
                                     lmol_atoms, lmol_parent, lmol_mass,
                                     wx, wy, wz, buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = blockIdx().x
    tid = threadIdx().x
    s_inv = CuStaticSharedArray(Float64, 6)
    s_sh  = CuStaticSharedArray(Float64, 3)
    L = @inbounds Definitions.box_lengths(geom, Val(3))
    @inbounds begin
        Lold_x = buf[_MC_BOX_SAVE]; Lold_y = buf[_MC_BOX_SAVE + Int32(1)]; Lold_z = buf[_MC_BOX_SAVE + Int32(2)]
        if tid == Int32(1)
            s_inv[1] = inv(Lold_x)
        elseif tid == Int32(2)
            s_inv[2] = inv(Lold_y)
        elseif tid == Int32(3)
            s_inv[3] = inv(Lold_z)
        elseif tid == Int32(4)
            s_inv[4] = inv(Float64(L[1]))
        elseif tid == Int32(5)
            s_inv[5] = inv(Float64(L[2]))
        elseif tid == Int32(6)
            s_inv[6] = inv(Float64(L[3]))
        end
        sync_threads()
        inv_ox = s_inv[1]; inv_oy = s_inv[2]; inv_oz = s_inv[3]
        inv_nx = s_inv[4]; inv_ny = s_inv[5]; inv_nz = s_inv[6]

        l0 = lmol_lvl_ptr[m]; l1 = lmol_lvl_ptr[m + Int32(1)] - Int32(1)
        M_acc = 0.0; cx_acc = 0.0; cy_acc = 0.0; cz_acc = 0.0
        for lvl in l0:(l1 - Int32(1))
            a0 = lmol_lvl_off[lvl]; a1 = lmol_lvl_off[lvl + Int32(1)] - Int32(1)
            k = a0 + tid - Int32(1)
            while k <= a1
                idx = lmol_atoms[k]
                p = lmol_parent[k]
                xk = Float64(rx[idx]); yk = Float64(ry[idx]); zk = Float64(rz[idx])
                if WRAP && p > Int32(0)
                    px = wx[p]; py = wy[p]; pz = wz[p]
                    xk = px + _mc_min_image_inv(xk - px, Lold_x, inv_ox)
                    yk = py + _mc_min_image_inv(yk - py, Lold_y, inv_oy)
                    zk = pz + _mc_min_image_inv(zk - pz, Lold_z, inv_oz)
                end
                wx[k] = xk; wy[k] = yk; wz[k] = zk
                mk = lmol_mass[k]
                M_acc += mk; cx_acc += mk * xk; cy_acc += mk * yk; cz_acc += mk * zk
                k += blockDim().x
            end
            sync_threads()
        end
        M_tot  = _block_sum(M_acc)
        cx_tot = _block_sum(cx_acc)
        cy_tot = _block_sum(cy_acc)
        cz_tot = _block_sum(cz_acc)
        if tid == Int32(1)
            invM = inv(M_tot)
            s_sh[1] = (buf[_MC_SX] - 1.0) * (cx_tot * invM)
            s_sh[2] = (buf[_MC_SY] - 1.0) * (cy_tot * invM)
            s_sh[3] = (buf[_MC_SZ] - 1.0) * (cz_tot * invM)
        end
        sync_threads()
        shx = s_sh[1]; shy = s_sh[2]; shz = s_sh[3]

        s0 = lmol_atom_off[m]; s1 = lmol_atom_off[m + Int32(1)] - Int32(1)
        k = s0 + tid - Int32(1)
        while k <= s1
            idx = lmol_atoms[k]
            px = wx[k] + shx; py = wy[k] + shy; pz = wz[k] + shz
            if WRAP
                rx[idx] = _mc_wrap_T_inv(T, px, L[1], inv_nx)
                ry[idx] = _mc_wrap_T_inv(T, py, L[2], inv_ny)
                rz[idx] = _mc_wrap_T_inv(T, pz, L[3], inv_nz)
            else
                rx[idx] = T(px); ry[idx] = T(py); rz[idx] = T(pz)
            end
            k += blockDim().x
        end
    end
    return nothing
end

const _MC_EULER_SMEM_CAP = 8192   # handles molecules up to 4,097 atoms in 16 KB Int16 SMEM

# O(1)-pass Euler-tour parallel unwrap + Float64 COM reduction + shift/wrap for large molecules.
# One block (256 threads) per large molecule; handles 1 axis at a time in 16 KB SMEM with zero
# sequential BFS levels and zero global scratch arrays (~6-8 us/launch for 2,489-atom DHFR).
function _mc_scale_large_euler_axis!(coord, s0::Int32, s1::Int32, tour_len::Int32,
                                     lmol_atoms, lmol_patom, lmol_in, lmol_out, lmol_mass,
                                     L_old::Float64, inv_old::Float64, L_new::T, inv_new::Float64,
                                     scale_ax::Float64, M_tot::Float64, ::Val{WRAP},
                                     s_tour, s_warp, s_sh) where {T,WRAP}
    tid = threadIdx().x
    lane = ((tid - Int32(1)) & Int32(31)) + Int32(1)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds begin
        if WRAP && tour_len > Int32(0)
            # 1. Compute exact integer edge periodic-image jumps in parallel & write +/- to Euler tour
            k = s0 + tid - Int32(1)
            while k <= s1
                pa = lmol_patom[k]
                if pa > Int32(0)
                    a = lmol_atoms[k]
                    e = unsafe_trunc(Int16, round((Float64(coord[pa]) - Float64(coord[a])) * inv_old))
                    s_tour[lmol_in[k]] = e
                    s_tour[lmol_out[k]] = -e
                end
                k += blockDim().x
            end
            sync_threads()

            # 2. Chunked 256-thread inclusive prefix sum over s_tour[1..tour_len]
            chunk = cld(tour_len, blockDim().x)
            c0 = (tid - Int32(1)) * chunk + Int32(1)
            c1 = min(tid * chunk, tour_len)
            acc = Int32(0)
            p = c0
            while p <= c1
                acc += Int32(s_tour[p])
                s_tour[p] = Int16(acc)
                p += Int32(1)
            end
            val = acc
            for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                up = CUDA.shfl_up_sync(0xffffffff, val, d)
                lane > d && (val += up)
            end
            lane == Int32(32) && (s_warp[warp] = val)
            sync_threads()
            if warp == Int32(1)
                wval = lane <= Int32(8) ? s_warp[lane] : Int32(0)
                for d in (Int32(1), Int32(2), Int32(4))
                    up = CUDA.shfl_up_sync(0xffffffff, wval, d)
                    lane > d && (wval += up)
                end
                lane <= Int32(8) && (s_warp[lane] = wval)
            end
            sync_threads()
            wpref = warp > Int32(1) ? s_warp[warp - Int32(1)] : Int32(0)
            pref = wpref + (val - acc)
            if pref != Int32(0)
                p = c0
                while p <= c1
                    s_tour[p] = Int16(Int32(s_tour[p]) + pref)
                    p += Int32(1)
                end
            end
            sync_threads()
        end

        # 3. Parallel Float64 COM numerator using exact unwrapped coordinates
        c_acc = 0.0
        k = s0 + tid - Int32(1)
        while k <= s1
            a = lmol_atoms[k]
            img = (WRAP && lmol_in[k] > Int32(0)) ? Int32(s_tour[lmol_in[k]]) : Int32(0)
            uk = muladd(L_old, Float64(img), Float64(coord[a]))
            c_acc = muladd(lmol_mass[k], uk, c_acc)
            k += blockDim().x
        end
        c_tot = _block_sum(c_acc)
        if tid == Int32(1)
            s_sh[1] = (scale_ax - 1.0) * (c_tot / M_tot)
        end
        sync_threads()
        sh = s_sh[1]

        # 4. Parallel atom translation and wrap into new box
        k = s0 + tid - Int32(1)
        while k <= s1
            a = lmol_atoms[k]
            img = (WRAP && lmol_in[k] > Int32(0)) ? Int32(s_tour[lmol_in[k]]) : Int32(0)
            pk = muladd(L_old, Float64(img), Float64(coord[a])) + sh
            coord[a] = WRAP ? _mc_wrap_T_inv(T, pk, L_new, inv_new) : T(pk)
            k += blockDim().x
        end
        sync_threads()
    end
    return nothing
end

function _mc_scale_large_euler_kernel!(rx, ry, rz, lmol_atom_off, lmol_atoms, lmol_patom,
                                       lmol_in, lmol_out, lmol_tour_len, lmol_mass,
                                       buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = blockIdx().x
    tid = threadIdx().x
    s_tour = CuStaticSharedArray(Int16, _MC_EULER_SMEM_CAP)
    s_warp = CuStaticSharedArray(Int32, 8)
    s_sh   = CuStaticSharedArray(Float64, 1)
    s_inv  = CuStaticSharedArray(Float64, 6)
    @inbounds begin
        L = Definitions.box_lengths(geom, Val(3))
        Lold_x = buf[_MC_BOX_SAVE]; Lold_y = buf[_MC_BOX_SAVE + Int32(1)]; Lold_z = buf[_MC_BOX_SAVE + Int32(2)]
        if tid == Int32(1); s_inv[1] = inv(Lold_x)
        elseif tid == Int32(2); s_inv[2] = inv(Lold_y)
        elseif tid == Int32(3); s_inv[3] = inv(Lold_z)
        elseif tid == Int32(4); s_inv[4] = inv(Float64(L[1]))
        elseif tid == Int32(5); s_inv[5] = inv(Float64(L[2]))
        elseif tid == Int32(6); s_inv[6] = inv(Float64(L[3]))
        end
        s0 = lmol_atom_off[m]; s1 = lmol_atom_off[m + Int32(1)] - Int32(1)
        tlen = lmol_tour_len[m]
        M_acc = 0.0
        k = s0 + tid - Int32(1)
        while k <= s1
            M_acc += lmol_mass[k]
            k += blockDim().x
        end
        M_tot = _block_sum(M_acc)
        if tid == Int32(1)
            s_sh[1] = M_tot
        end
        sync_threads()
        M_tot = s_sh[1]
        inv_ox = s_inv[1]; inv_oy = s_inv[2]; inv_oz = s_inv[3]
        inv_nx = s_inv[4]; inv_ny = s_inv[5]; inv_nz = s_inv[6]

        _mc_scale_large_euler_axis!(rx, s0, s1, tlen, lmol_atoms, lmol_patom, lmol_in, lmol_out, lmol_mass,
                                    Lold_x, inv_ox, L[1], inv_nx, buf[_MC_SX], M_tot, Val(WRAP), s_tour, s_warp, s_sh)
        _mc_scale_large_euler_axis!(ry, s0, s1, tlen, lmol_atoms, lmol_patom, lmol_in, lmol_out, lmol_mass,
                                    Lold_y, inv_oy, L[2], inv_ny, buf[_MC_SY], M_tot, Val(WRAP), s_tour, s_warp, s_sh)
        _mc_scale_large_euler_axis!(rz, s0, s1, tlen, lmol_atoms, lmol_patom, lmol_in, lmol_out, lmol_mass,
                                    Lold_z, inv_oz, L[3], inv_nz, buf[_MC_SZ], M_tot, Val(WRAP), s_tour, s_warp, s_sh)
    end
    return nothing
end

# Fast 3-axis parallel native-T Euler-tour molecular COM scaling:
# blocks = (nlarge, 3), threads = 1024 — runs X, Y, Z concurrently on 3 SMs in native T
# with shared uniform constants, zero-crossing PBC fast path (skips prefix sum when whole),
# precomputed lmol_invM, root-relative COM, and full-precision delta shifts (< 2e-7 nm vs Float64).
function _mc_scale_large_euler_fast_kernel!(rx, ry, rz, lmol_atom_off, lmol_atoms, lmol_patom,
                                            lmol_in, lmol_out, lmol_tour_len, lmol_mass_T, lmol_invM,
                                            buf, geom, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = blockIdx().x
    ax = blockIdx().y
    tid = threadIdx().x
    lane = ((tid - Int32(1)) & Int32(31)) + Int32(1)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    s_tour  = CuStaticSharedArray(Int16, _MC_EULER_SMEM_CAP)
    s_warp  = CuStaticSharedArray(Int32, 32)
    s_c     = CuStaticSharedArray(T, 6)
    s_sh    = CuStaticSharedArray(T, 1)
    s_cross = CuStaticSharedArray(Int32, 1)
    @inbounds begin
        coord = ax == Int32(1) ? rx : (ax == Int32(2) ? ry : rz)
        if tid == Int32(1)
            L = Definitions.box_lengths(geom, Val(3))
            L_new = ax == Int32(1) ? L[1] : (ax == Int32(2) ? L[2] : L[3])
            L_old64 = ax == Int32(1) ? buf[_MC_BOX_SAVE] :
                      (ax == Int32(2) ? buf[_MC_BOX_SAVE + Int32(1)] : buf[_MC_BOX_SAVE + Int32(2)])
            scale64 = ax == Int32(1) ? buf[_MC_SX] : (ax == Int32(2) ? buf[_MC_SY] : buf[_MC_SZ])
            L_old = T(L_old64)
            s_c[1] = L_old
            s_c[2] = one(T) / L_old
            s_c[3] = L_new
            s_c[4] = one(T) / L_new
            s_c[5] = T(scale64 - 1.0)
            s_c[6] = T(Float64(L_new) - L_old64)
            s_cross[1] = Int32(0)
        end
        sync_threads()
        L_old = s_c[1]; inv_old = s_c[2]; L_new = s_c[3]; inv_new = s_c[4]; ds = s_c[5]; dL = s_c[6]

        s0 = lmol_atom_off[m]; s1 = lmol_atom_off[m + Int32(1)] - Int32(1)
        tour_len = lmol_tour_len[m]
        r_root = coord[lmol_atoms[s0]]

        any_cross = false
        if WRAP && tour_len > Int32(0)
            local_cross = false
            k = s0 + tid - Int32(1)
            while k <= s1
                pa = lmol_patom[k]
                if pa > Int32(0)
                    a = lmol_atoms[k]
                    e = unsafe_trunc(Int16, round((coord[pa] - coord[a]) * inv_old))
                    s_tour[lmol_in[k]] = e
                    s_tour[lmol_out[k]] = -e
                    local_cross |= (e != Int16(0))
                end
                k += blockDim().x
            end
            local_cross && (s_cross[1] = Int32(1))
            sync_threads()
            any_cross = s_cross[1] != Int32(0)

            if any_cross
                chunk = cld(tour_len, blockDim().x)
                c0 = (tid - Int32(1)) * chunk + Int32(1)
                c1 = min(tid * chunk, tour_len)
                acc = Int32(0)
                p = c0
                while p <= c1
                    acc += Int32(s_tour[p])
                    s_tour[p] = Int16(acc)
                    p += Int32(1)
                end
                val = acc
                for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                    up = CUDA.shfl_up_sync(0xffffffff, val, d)
                    lane > d && (val += up)
                end
                lane == Int32(32) && (s_warp[warp] = val)
                sync_threads()
                nwarps = (blockDim().x + Int32(31)) >> Int32(5)
                if warp == Int32(1)
                    wval = lane <= nwarps ? s_warp[lane] : Int32(0)
                    for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                        up = CUDA.shfl_up_sync(0xffffffff, wval, d)
                        lane > d && (wval += up)
                    end
                    lane <= nwarps && (s_warp[lane] = wval)
                end
                sync_threads()
                wpref = warp > Int32(1) ? s_warp[warp - Int32(1)] : Int32(0)
                pref = wpref + (val - acc)
                if pref != Int32(0)
                    p = c0
                    while p <= c1
                        s_tour[p] = Int16(Int32(s_tour[p]) + pref)
                        p += Int32(1)
                    end
                end
                sync_threads()
            end
        end

        c_acc = zero(T)
        k = s0 + tid - Int32(1)
        if any_cross
            while k <= s1
                a = lmol_atoms[k]
                img = lmol_in[k] > Int32(0) ? Int32(s_tour[lmol_in[k]]) : Int32(0)
                uk_rel = muladd(L_old, T(img), coord[a]) - r_root
                c_acc = muladd(lmol_mass_T[k], uk_rel, c_acc)
                k += blockDim().x
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                c_acc = muladd(lmol_mass_T[k], coord[a] - r_root, c_acc)
                k += blockDim().x
            end
        end
        c_tot = _block_sum_T(c_acc)
        if tid == Int32(1)
            s_sh[1] = ds * muladd(c_tot, lmol_invM[m], r_root)
        end
        sync_threads()
        sh = s_sh[1]

        k = s0 + tid - Int32(1)
        if WRAP
            if any_cross
                while k <= s1
                    a = lmol_atoms[k]
                    img = lmol_in[k] > Int32(0) ? Int32(s_tour[lmol_in[k]]) : Int32(0)
                    pk = coord[a] + muladd(-T(img), dL, sh)
                    coord[a] = _mc_wrap_T_fast(pk, L_new, inv_new)
                    k += blockDim().x
                end
            else
                while k <= s1
                    a = lmol_atoms[k]
                    coord[a] = _mc_wrap_T_fast(coord[a] + sh, L_new, inv_new)
                    k += blockDim().x
                end
            end
        else
            while k <= s1
                a = lmol_atoms[k]
                coord[a] = coord[a] + sh
                k += blockDim().x
            end
        end
    end
    return nothing
end

function _mc_scale_all!(run, bar::DeviceMonteCarloBarostat, geom)
    nfree = length(bar.free_idx)
    nbmol = length(bar.mol_off) - 1
    nlarge = length(bar.lmol_atom_off) - 1
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        if nfree > 0
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(
                coords..., bar.free_idx, bar.buf, geom, wrap)
        end
        if bar.waters !== nothing
            atoms = bar.waters[1]
            nw = length(atoms)
            nw > 0 && @cuda threads=128 blocks=cld(nw, 128) _mc_scale_water_fast_kernel!(
                coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
        end
        if nbmol > 0
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap)
        end
        if nlarge > 0
            if bar.lmol_max_tour <= _MC_EULER_SMEM_CAP
                @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_fast_kernel!(
                    coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                    bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                    bar.buf, geom, wrap)
            else
                @cuda threads=256 blocks=nlarge _mc_scale_large_mol_kernel!(
                    coords..., bar.lmol_atom_off, bar.lmol_lvl_ptr, bar.lmol_lvl_off,
                    bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                    bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.buf, geom, wrap)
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

_mc_fast_graph_eligible(run, st) = run.cluster !== nothing && !_host_forces(run) &&
    (run.cluster.eng isa CP.CellMatrixEngine ? (run.cluster.eng.skin_eff > zero(run.cluster.eng.skin_eff)) : (run.cluster.eng.list.nstlist > 0)) &&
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
function _mc_max_dscale(cm::CP.CellMatrixEngine{T}) where {T}
    sk = Float64(cm.skin_eff)
    sk > 0.0 || return 0.0
    if cm.nstlist > Int32(0)
        denom = Float64(cm.rmax) + sk
        denom > floatmin(Float64) || return 0.0
        margin = sk / denom
        margin > Float64(eps(T)) || return 0.0
        return clamp(0.4 * margin, 0.0, 0.025)
    end
    # Exact displacement-triggered list guarantees 0.25*skin spare margin between any pair
    rmax = Float64(cm.rmax)
    rmax > floatmin(Float64) || return 0.0
    margin = 0.20 * sk / rmax
    margin > Float64(eps(T)) || return 0.0
    return min(0.005, max(0.0, margin))
end

# Lightweight MC-energy step graph (step kind 5): runs a normal integration step computing
# forces + total potential energy into `bar.buf[_MC_UOLD]` (via Stream 1's `E_SCALAR` when
# available + `acc[1]` reciprocal mesh energy), while skipping `_observable_partial_kernel_`,
# `_combine_virial!`, `_store_global_virial!`, per-atom mesh energy gather, and constraint virials.
function _compile_mc_step!(run; warm::Bool=true)
    cb = run.cluster; bar = cb.barostat::DeviceMonteCarloBarostat
    ws = run.neighbors; eng = cb.eng
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    _mc_reduce_total_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run, cb, ws.geom; state=ws.state, launch=false)
    use_scalar = _mc_use_scalar_energy(eng)
    early = GATHER_EARLY[] && _has_mesh(cb) && _gather_sets(cb)
    if (use_scalar && _mc_has_bonded_energy(run)) || (!use_scalar && early)
        @cuda launch=false NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
    end
    if warm && use_scalar
        # Warm scalar pair/scatter specializations on scratch/non-mutating pass before capture
        _mc_enqueue_pairs_energy!(eng)
        f_tmp = (bar.f_save[1], bar.f_save[2], bar.f_save[3])
        _mc_enqueue_scatter_energy!(eng, run.r..., cb.q, cb.typ, f_tmp..., bar.Epot_save, run.virial; add=early)
    end
    return nothing
end

function _append_mc_energy_step!(graph::CUDA.CuGraph, deps, run, b;
                                 resume::Integer=0, fast::Bool=false, known::Symbol=:none,
                                 high::Bool=MESH_PRIORITY[], skip_drift::Bool=false)
    CCm = NL.ConditionalCUDA
    eng = b.eng; is_cm = eng isa CP.CellMatrixEngine; L = is_cm ? nothing : eng.list
    ws = run.neighbors; r = run.r; th = run.thermostat
    bar = b.barostat::DeviceMonteCarloBarostat
    geom = ws.geom
    hs = host_scheduled(run)
    fold = FOLD_TAIL[]
    (fast && !(hs && resume == 0)) && throw(ArgumentError("fast MC step needs host-scheduled non-resume step"))
    known in (:none, :prune, :build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known !== :none && !(hs && !fast && resume == 0)) && throw(ArgumentError("known-schedule MC step needs host-scheduled non-fast step"))
    early = GATHER_EARLY[] && _has_mesh(b) && _gather_sets(b)
    sidebath = RW_BATH_SIDE[] && rw_fast_path(run) && th isa CSVRData && resume == 0
    par_cc = _rw_cc_parallel(run, false, resume)
    cc = par_cc ? _cc_feature(run) : nothing
    hstep = hs ? (ws.state, NL.DN_STEP) : nothing
    if is_cm
        decide = () -> (CP.enqueue_refresh_check!(eng, r..., b.q); nothing)
        dstep = if fast
            () -> (CP.enqueue_refresh_posq!(eng, r..., b.q); @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, eng.counts))
        elseif known === :build
            () -> nothing
        else
            decide
        end
        build1 = () -> begin
            NL.mark_section!(ws, 1)
            CP.enqueue_build_only!(eng, r..., b.q, b.typ; save_ref=(eng.skin_eff > zero(eltype(r[1])) && known !== :build))
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, eng.counts)
            features_after_rebuild!(run)
        end
        sections = Any[
            (resume == 1 ? decide : (() -> (enqueue_drift!(run; csvr=!sidebath); features_position_sample!(run); dstep())),
             known === :build ? nothing : eng.need_rebuild, Int32(1), fast ? nothing : build1),
        ]
    else
        decide = () -> CP.enqueue_decide!(eng, r...; step=hstep)
        d0 = rw_fast_path(run) && (_cc_feature(run) === nothing || L.nstlist > 0) ? () -> CP.enqueue_decide_only!(eng; step=hstep) : decide
        dstep = fast ? (() -> nothing) : d0
        build1 = () -> begin
            NL.mark_section!(ws, 1)
            CP.enqueue_build!(eng, r...)
            CP._pack_static!(eng, b.q, b.typ)
            _validate_static_14!(b)
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, L.counts)
            features_after_rebuild!(run)
        end
        pack1 = () -> begin
            features_position_sample!(run)
            CP._pack_coords!(eng, r..., b.q)
        end
        prune1 = () -> CP.enqueue_prune!(eng, r...)
        sections = Any[
            (resume == 1 ? decide : (() -> (enqueue_drift!(run; csvr=!sidebath); dstep())),
             known === :build ? nothing : L.counts, CP.CL_BUILD, fast ? nothing : build1),
            (pack1, known === :none ? L.counts : nothing, CP.CL_PRUNE, fast ? nothing : prune1),
        ]
    end
    use_scalar = _mc_use_scalar_energy(eng)
    has_bonded_e = _mc_has_bonded_energy(run)
    need_zero_e = (use_scalar && has_bonded_e) || (!use_scalar && early)
    overlap_bonded_mc = MESH_OVERLAP_BONDED[] && early && use_scalar && resume == 0 && MESH_PARALLEL[]
    nblk_e = cld(max(length(run.energy), 1), 256)
    pairs_fn = () -> begin
        if need_zero_e && !overlap_bonded_mc
            @cuda threads=256 blocks=nblk_e NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
        end
        _mc_enqueue_pairs_energy!(eng)
        early || _mc_enqueue_scatter_energy!(eng, r..., b.q, b.typ, run.f..., run.energy, run.virial; add=false)
    end
    mesh_fn = !_has_mesh(b) ? nothing : () -> begin
        _mesh_transform!(b, r, true, b.spread_order; geom, virial=false)
        early && _mesh_gather!(b, r, run.f, run.energy, false, b.order; geom, set=true)
        if overlap_bonded_mc
            if has_bonded_e
                @cuda threads=256 blocks=nblk_e NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
            end
            features_after_force!(run; energy=true)
        end
        nothing
    end
    side_fn = sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    join_fn = () -> begin
        if early
            _mc_enqueue_scatter_energy!(eng, r..., b.q, b.typ, run.f..., run.energy, run.virial; add=true)
        elseif _has_mesh(b)
            _mesh_gather!(b, r, run.f, run.energy, false, b.order; geom)
        end
        if _has_mesh(b) && !(fold && fast)
            is_cm || CP.kcopy!(b.order, CP.mesh_order(eng))
            (ES.SPREAD_SMEM[] || ES.GATHER_SMEM[]) && _kcopy_mesh_perm!(b)
        end
        overlap_bonded_mc || features_after_force!(run; energy=true)
        _mc_reduce_total_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run, b, geom; state=ws.state)
        folded = enqueue_kick!(run; advance=fold && quiet_after_kick(run, false),
                               report=!csvr_lazy_report(run))
        features_after_kick!(run; energy=false)
        folded || NL.advance_device_neighbor_step!(ws)
    end

    if mesh_fn !== nothing && !MESH_PARALLEL[]
        mfn = mesh_fn; pfn = pairs_fn
        pairs_fn = () -> (mfn(); pfn())
        mesh_fn = nothing
    end

    cur = CCm.CUgraphNode[deps...]
    firsts = Vector{Vector{CCm.CUgraphNode}}()
    for (si, (prefix, flags, idx, body)) in enumerate(sections)
        empty_p1 = !is_cm && fast && body === nothing && si == 1 && resume == 0
        if par_cc && !skip_drift && si == 1 && resume == 0
            nw = NL._add_child_graph!(graph, NL.capture_graph(() -> enqueue_rw_drift!(run; solute=false)), cur)
            ns = NL._add_child_graph!(graph, NL.capture_graph(() -> (enqueue_rw_solute_drift!(run); after_position!(run, cc))), cur)
            cur = CCm.CUgraphNode[nw, ns]
            if empty_p1
                push!(firsts, cur)
                continue
            end
        elseif skip_drift && empty_p1
            push!(firsts, cur)
            continue
        end
        skip_d = (par_cc || skip_drift) && si == 1 && resume == 0
        if body === nothing
            first = NL._add_child_graph!(graph, NL.capture_graph() do
                if skip_d
                    _RW_CC_SKIP_DRIFT[] = true
                    try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
                else
                    prefix()
                end
            end, cur)
            push!(firsts, CCm.CUgraphNode[first]); cur = CCm.CUgraphNode[first]
            continue
        end
        if flags === nothing
            first = NL._add_child_graph!(graph, NL.capture_graph() do
                if skip_d
                    _RW_CC_SKIP_DRIFT[] = true
                    try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
                else
                    prefix()
                end
            end, cur)
            push!(firsts, CCm.CUgraphNode[first])
            cur = CCm.CUgraphNode[NL._add_child_graph!(graph, NL.capture_graph(body), CCm.CUgraphNode[first])]
            continue
        end
        handle = Ref{CCm.CUgraphConditionalHandle}()
        CCm.cuGraphConditionalHandleCreate(handle, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false NL._device_set_flag_condition_kernel!(handle[], flags, Int32(idx))
        CUDA.synchronize()
        before = NL.capture_graph() do
            if skip_d
                _RW_CC_SKIP_DRIFT[] = true
                try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
            else
                prefix()
            end
            CUDA.@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(handle[], flags, Int32(idx))
        end
        first = NL._add_child_graph!(graph, before, cur)
        push!(firsts, CCm.CUgraphNode[first])
        conditional, bgraph = NL._add_conditional_graph!(graph, handle[], first)
        NL._add_child_graph!(bgraph, NL.capture_graph(body), CCm.CUgraphNode[])
        cur = CCm.CUgraphNode[conditional]
    end

    cur = CCm.CUgraphNode[NL._add_child_graph!(graph, NL.capture_graph(pairs_fn), cur)]
    if mesh_fn !== nothing
        push!(cur, NL._add_child_graph!(graph, NL.capture_graph(mesh_fn; high), firsts[1]))
    end
    if side_fn !== nothing
        push!(cur, NL._add_child_graph!(graph, NL.capture_graph(side_fn), firsts[1]))
    end
    if par_cc
        jpre = NL._add_child_graph!(graph, NL.capture_graph() do
            _RW_CC_SKIP_KICK[] = true; _RW_WRITE_EKIN[] = false
            try; join_fn(); finally; _RW_CC_SKIP_KICK[] = false; _RW_WRITE_EKIN[] = true; end
        end, cur)
        kw = NL._add_child_graph!(graph, NL.capture_graph(() -> enqueue_rw_kick!(run; advance=true, solute=false, write_ekin=false)), CCm.CUgraphNode[jpre])
        ks = NL._add_child_graph!(graph, NL.capture_graph(() -> (enqueue_rw_solute_kick!(run; write_ekin=false); after_kick!(run, cc; energy=false))), CCm.CUgraphNode[jpre])
        cur = CCm.CUgraphNode[kw, ks]
    else
        jnode = NL._add_child_graph!(graph, NL.capture_graph() do
            _RW_WRITE_EKIN[] = false
            try; join_fn(); finally; _RW_WRITE_EKIN[] = true; end
        end, cur)
        cur = CCm.CUgraphNode[jnode]
    end
    return cur
end

"""Capture the lightweight MC-energy step graph (kind 5) for buffered MonteCarloBarostat runs."""
function capture_mc_step_graph(run; resume::Integer=0, high::Bool=MESH_PRIORITY[], warm::Bool=true)
    cb = run.cluster
    _compile_mc_step!(run; warm)
    CUDA.synchronize()
    graph = CUDA.CuGraph()
    _append_mc_energy_step!(graph, NL.ConditionalCUDA.CUgraphNode[], run, cb; resume, high)
    return CUDA.instantiate(graph, high ? GRAPH_FLAGS() : 0)
end

function _compile_crescale_virial!(run; warm::Bool=true)
    cb = run.cluster; eng = cb.eng; is_cm = eng isa CP.CellMatrixEngine
    ws = run.neighbors; r = run.r
    early = GATHER_EARLY[] && _has_mesh(cb) && _gather_sets(cb)
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    @cuda launch=false _baro_zero_vtr_kernel!(eng.vtrace)
    enqueue_virial_trace_full_sample!(run, cb; launch=false)
    if warm
        # Precompile trace=true pair & scatter specializations without mutating run.f or vtrace
        f_tmp = (similar(run.f[1]), similar(run.f[2]), similar(run.f[3]))
        if is_cm
            CP.enqueue_pairs!(eng, Val(:none); trace=true)
            CP.enqueue_unsort_scatter!(eng, r..., cb.q, f_tmp..., run.energy, run.virial, Val(:none); add=early)
            CP.enqueue_exclusions!(eng, r..., cb.q, cb.typ, f_tmp..., run.energy, run.virial, Val(:none); trace=true)
        else
            CP.enqueue_pairs!(eng, false, Val(false); trace=true)
            CP.enqueue_scatter!(eng, r..., cb.q, f_tmp..., run.energy, run.virial, false; trace=true, add=early)
        end
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!, f_tmp)
        fill!(eng.vtrace, 0.0)
    end
    return nothing
end

function _append_crescale_virial_step!(graph::CUDA.CuGraph, deps, run, cb;
                                       fast::Bool=false, known::Symbol=:none,
                                       high::Bool=MESH_PRIORITY[],
                                       skip_drift::Bool=false, defer_kick::Bool=false,
                                       skip_pack::Bool=false)
    CCm = NL.ConditionalCUDA
    eng = cb.eng; is_cm = eng isa CP.CellMatrixEngine; L = is_cm ? nothing : eng.list
    ws = run.neighbors; r = run.r; th = run.thermostat
    geom = ws.geom
    hs = host_scheduled(run)
    fold = FOLD_TAIL[]
    (fast && !hs) && throw(ArgumentError("fast C-rescale virial step needs host-scheduled fixed list intervals"))
    known in (:none, :prune, :build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known !== :none && !(hs && !fast)) && throw(ArgumentError("known-schedule C-rescale virial step needs host-scheduled non-fast step"))
    early = GATHER_EARLY[] && _has_mesh(cb) && _gather_sets(cb)
    sidebath = RW_BATH_SIDE[] && rw_fast_path(run) && th isa CSVRData
    par_cc = _rw_cc_parallel(run, false, 0)
    cc = par_cc ? _cc_feature(run) : nothing
    self_pack = !skip_drift && !skip_pack && _can_fuse_posq(run, cb) && _cc_feature(run) === nothing && known !== :build
    do_skip_pack = skip_pack || self_pack
    hstep = hs ? (ws.state, NL.DN_STEP) : nothing
    if is_cm
        decide = () -> (CP.enqueue_refresh_check!(eng, r..., cb.q); nothing)
        dstep = if fast
            () -> (CP.enqueue_refresh_posq!(eng, r..., cb.q); @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, eng.counts))
        elseif known === :build
            () -> nothing
        else
            decide
        end
        build1 = () -> begin
            NL.mark_section!(ws, 1)
            CP.enqueue_build_only!(eng, r..., cb.q, cb.typ; save_ref=(eng.skin_eff > zero(eltype(r[1])) && known !== :build))
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, eng.counts)
            features_after_rebuild!(run)
        end
        sections = Any[
            (() -> (enqueue_drift!(run; csvr=!sidebath); features_position_sample!(run); dstep()),
             known === :build ? nothing : eng.need_rebuild, Int32(1), fast ? nothing : build1),
        ]
    else
        decide = () -> CP.enqueue_decide!(eng, r...; step=hstep)
        d0 = rw_fast_path(run) && (_cc_feature(run) === nothing || L.nstlist > 0) ? () -> CP.enqueue_decide_only!(eng; step=hstep) : decide
        dstep = fast ? (() -> nothing) : d0
        build1 = () -> begin
            NL.mark_section!(ws, 1)
            CP.enqueue_build!(eng, r...)
            CP._pack_static!(eng, cb.q, cb.typ)
            do_skip_pack && CP._pack_coords!(eng, r..., cb.q)
            _validate_static_14!(cb)
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state, L.counts)
            features_after_rebuild!(run)
        end
        pack1 = () -> begin
            features_position_sample!(run)
            do_skip_pack || CP._pack_coords!(eng, r..., cb.q)
        end
        prune1 = () -> CP.enqueue_prune!(eng, r...)
        sections = Any[
            (() -> (enqueue_drift!(run; csvr=!sidebath, pack_posq=self_pack); dstep()),
             known === :build ? nothing : L.counts, CP.CL_BUILD, fast ? nothing : build1),
            (pack1, known === :none ? L.counts : nothing, CP.CL_PRUNE, fast ? nothing : prune1),
        ]
    end
    in_rlist = _exclusions_within_rlist(run, cb)
    overlap_bonded_v = MESH_OVERLAP_BONDED[] && early && MESH_PARALLEL[]
    pairs_fn = () -> begin
        @cuda threads=1 blocks=1 _baro_zero_vtr_kernel!(eng.vtrace)
        if is_cm
            CP.enqueue_pairs!(eng, Val(:none); trace=true)
            if !early
                CP.enqueue_unsort_scatter!(eng, r..., cb.q, run.f..., run.energy, run.virial, Val(:none); add=false)
                CP.enqueue_exclusions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, Val(:none); trace=true)
            end
        else
            CP.enqueue_pairs!(eng, false, Val(false); trace=true)
            if !early
                _enqueue_scatter_only!(eng, r..., cb.q, run.f..., run.energy, run.virial, false; add=false)
                _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false; trace=true, in_rlist, static14=cb.static14)
            end
        end
    end
    mesh_fn = !_has_mesh(cb) ? nothing : () -> begin
        _mesh_transform!(cb, r, true, cb.spread_order; geom)
        early && _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true)
        overlap_bonded_v && features_after_force!(run; energy=true)
        nothing
    end
    side_fn = sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    join_fn = () -> begin
        if early
            if is_cm
                CP.enqueue_unsort_scatter!(eng, r..., cb.q, run.f..., run.energy, run.virial, Val(:none); add=true)
                CP.enqueue_exclusions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, Val(:none); trace=true)
            else
                _enqueue_scatter_only!(eng, r..., cb.q, run.f..., run.energy, run.virial, false; add=true)
                _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false; trace=true, in_rlist, static14=cb.static14)
            end
        elseif _has_mesh(cb)
            _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom)
        end
        if _has_mesh(cb)
            _store_trace_virial!(cb; geom)
            if !(fold && fast)
                _kcopy_mesh_order_perm!(cb, known === :build)
            end
        end
        overlap_bonded_v || features_after_force!(run; energy=true)
        enqueue_virial_trace_full_sample!(run, cb)
        folded = enqueue_kick!(run; advance=fold && quiet_after_kick(run, false),
                               report=!csvr_lazy_report(run))
        features_after_kick!(run; energy=false)
        folded || NL.advance_device_neighbor_step!(ws)
    end
    if mesh_fn !== nothing && !MESH_PARALLEL[]
        mfn = mesh_fn; pfn = pairs_fn
        pairs_fn = () -> (mfn(); pfn())
        mesh_fn = nothing
    end
    cur = CCm.CUgraphNode[deps...]
    firsts = Vector{Vector{CCm.CUgraphNode}}()
    for (si, (prefix, flags, idx, body)) in enumerate(sections)
        empty_p1 = !is_cm && fast && body === nothing && si == 1
        if par_cc && !skip_drift && si == 1
            nw = NL._add_child_graph!(graph, NL.capture_graph(() -> enqueue_rw_drift!(run; solute=false)), cur)
            ns = NL._add_child_graph!(graph, NL.capture_graph(() -> (enqueue_rw_solute_drift!(run); after_position!(run, cc))), cur)
            cur = CCm.CUgraphNode[nw, ns]
            if empty_p1
                push!(firsts, cur)
                continue
            end
        elseif skip_drift && empty_p1
            push!(firsts, cur)
            continue
        end
        skip_d = (par_cc || skip_drift) && si == 1
        if body === nothing
            first = NL._add_child_graph!(graph, NL.capture_graph() do
                if skip_d
                    _RW_CC_SKIP_DRIFT[] = true
                    try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
                else
                    prefix()
                end
            end, cur)
            push!(firsts, CCm.CUgraphNode[first]); cur = CCm.CUgraphNode[first]
            continue
        end
        if flags === nothing
            first = NL._add_child_graph!(graph, NL.capture_graph() do
                if skip_d
                    _RW_CC_SKIP_DRIFT[] = true
                    try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
                else
                    prefix()
                end
            end, cur)
            push!(firsts, CCm.CUgraphNode[first])
            cur = CCm.CUgraphNode[NL._add_child_graph!(graph, NL.capture_graph(body), CCm.CUgraphNode[first])]
            continue
        end
        handle = Ref{CCm.CUgraphConditionalHandle}()
        CCm.cuGraphConditionalHandleCreate(handle, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false NL._device_set_flag_condition_kernel!(handle[], flags, Int32(idx))
        CUDA.synchronize()
        before = NL.capture_graph() do
            if skip_d
                _RW_CC_SKIP_DRIFT[] = true
                try; prefix(); finally; _RW_CC_SKIP_DRIFT[] = false; end
            else
                prefix()
            end
            CUDA.@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(handle[], flags, Int32(idx))
        end
        first = NL._add_child_graph!(graph, before, cur)
        push!(firsts, CCm.CUgraphNode[first])
        conditional, bgraph = NL._add_conditional_graph!(graph, handle[], first)
        NL._add_child_graph!(bgraph, NL.capture_graph(body), CCm.CUgraphNode[])
        cur = CCm.CUgraphNode[conditional]
    end
    cur = CCm.CUgraphNode[NL._add_child_graph!(graph, NL.capture_graph(pairs_fn), cur)]
    mesh_fn !== nothing && push!(cur, NL._add_child_graph!(graph, NL.capture_graph(mesh_fn; high), firsts[1]))
    side_fn !== nothing && push!(cur, NL._add_child_graph!(graph, NL.capture_graph(side_fn), firsts[1]))
    if defer_kick
        jpre = NL._add_child_graph!(graph, NL.capture_graph() do
            _RW_CC_SKIP_KICK[] = true; _RW_WRITE_EKIN[] = false
            try; join_fn(); finally; _RW_CC_SKIP_KICK[] = false; _RW_WRITE_EKIN[] = true; end
        end, cur)
        adv = NL._add_child_graph!(graph, NL.capture_graph(() -> NL.advance_device_neighbor_step!(ws)), cur)
        cur = CCm.CUgraphNode[jpre, adv]
    elseif par_cc
        jpre = NL._add_child_graph!(graph, NL.capture_graph() do
            _RW_CC_SKIP_KICK[] = true; _RW_WRITE_EKIN[] = false
            try; join_fn(); finally; _RW_CC_SKIP_KICK[] = false; _RW_WRITE_EKIN[] = true; end
        end, cur)
        kw = NL._add_child_graph!(graph, NL.capture_graph(() -> enqueue_rw_kick!(run; advance=true, solute=false, write_ekin=false)), CCm.CUgraphNode[jpre])
        ks = NL._add_child_graph!(graph, NL.capture_graph(() -> (enqueue_rw_solute_kick!(run; write_ekin=false); after_kick!(run, cc; energy=false))), CCm.CUgraphNode[jpre])
        cur = CCm.CUgraphNode[kw, ks]
    else
        jnode = NL._add_child_graph!(graph, NL.capture_graph() do
            _RW_WRITE_EKIN[] = false
            try; join_fn(); finally; _RW_WRITE_EKIN[] = true; end
        end, cur)
        cur = CCm.CUgraphNode[jnode]
    end
    return cur
end

"""Lightweight step-before-event virial graph for `DeviceCRescale` when `virial_trace_ok(run)`
is false (e.g. bonded terms / ConstraintClusters / 1-4 corrections): runs the fast `VTRACE`
pair + 1-4 correction kernels (`E=false, trace=true`),
bonded virials (`vbond`), reciprocal mesh virial trace, and molecular virial subtraction into
`bar.buf[_BARO_W]`, while skipping `E=true` 6-component pair virials, `enqueue_observables!`,
per-atom mesh energy gather, and constraint virials."""
function capture_crescale_virial_graph(run; high::Bool=MESH_PRIORITY[], warm::Bool=true)
    cb = run.cluster
    _compile_crescale_virial!(run; warm)
    graph = CUDA.CuGraph()
    _append_crescale_virial_step!(graph, NL.ConditionalCUDA.CUgraphNode[], run, cb; high)
    return CUDA.instantiate(graph, high ? GRAPH_FLAGS() : 0)
end

_crescale_fast_virial_ok(run, st) = run.cluster !== nothing && !_host_forces(run) &&
    (st.rigid_water === nothing || rw_fast_path(run)) &&
    !any(needs_neighbors, run.features) &&
    !(run.thermostat isa BrownianData && run.thermostat.midpoint)

function _compile_mc_fast!(run, bar::DeviceMonteCarloBarostat)
    ws = run.neighbors; geom = ws.geom
    cb = run.cluster; eng = cb.eng; is_cm = eng isa CP.CellMatrixEngine; L = is_cm ? nothing : eng.list
    max_ds = _mc_max_dscale(eng)
    early = GATHER_EARLY[] && _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run)
    has_cc = ccf !== nothing
    wsave = is_cm ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = is_cm ? nothing : (L.sciw, L.cjw, L.m8w, L.xidw)
    use_scalar = _mc_use_scalar_energy(eng)
    has_bonded_e = _mc_has_bonded_energy(run)
    need_epot = !use_scalar || has_bonded_e
    need_zero_e = (use_scalar && has_bonded_e) || (!use_scalar && early)

    _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, geom; launch=false)
    @cuda launch=false _mc_save_state_opt_kernel!(bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy, Val(need_epot), Val(need_zero_e))
    @cuda launch=false _mc_save_state_opt_kernel!(run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save, Val(need_epot), Val(false))
    bar.unwrap !== nothing && (@cuda launch=false _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...))
    (cb.solver !== nothing && bar.G_save !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(bar.G_save, cb.solver.ws.G))
    (cb.dsolver !== nothing && bar.dG_save !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(bar.dG_save, cb.dsolver.ws.G))
    is_cm || _mc_copy_wlist!(wsave, wlive, L.counts; launch=false)
    @cuda launch=false _mc_propose_fast_kernel!(ws.state, bar.buf, bar.mc_flags, geom, bar.seed, bar.mode,
                                               bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
    @cuda launch=false _mc_decide_fast_kernel!(bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z,
                                               bar.kT, bar.n_mol, bar.V0, bar.tune)
    @cuda launch=false _mc_restore_geom_kernel!(geom, bar.buf)
    cb.solver === nothing || ES.device_influence!(cb.solver, geom; launch=false, virial_mode=:none)
    cb.dsolver === nothing || ES.device_dispersion_influence!(cb.dsolver, geom; launch=false, virial_mode=:none)
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        length(bar.free_idx) > 0 && (@cuda launch=false _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, geom, wrap))
        if bar.waters !== nothing && length(bar.waters[1]) > 0
            @cuda launch=false _mc_scale_water_fast_kernel!(coords..., bar.waters[1], bar.water_f23, bar.buf, geom, wrap)
        end
        length(bar.mol_off) > 1 && (@cuda launch=false _mc_scale_bonded_mol_kernel!(
            coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
            bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap))
        if length(bar.lmol_atom_off) > 1
            if bar.lmol_max_tour <= _MC_EULER_SMEM_CAP
                @cuda launch=false _mc_scale_large_euler_fast_kernel!(
                    coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                    bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                    bar.buf, geom, wrap)
            else
                @cuda launch=false _mc_scale_large_mol_kernel!(
                    coords..., bar.lmol_atom_off, bar.lmol_lvl_ptr, bar.lmol_lvl_off,
                    bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                    bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.buf, geom, wrap)
            end
        end
    end
    if has_cc
        cws = ccf.ws
        cws.stars.n > 0 && (@cuda launch=false CC._save_star_kernel!(CC.star_refs(cws.stars), CC.star_topo(cws.stars), run.r))
        cws.general.n > 0 && (@cuda launch=false CC._save_general_kernel!(CC.gen_refs(cws.general), cws.general.atoms, run.r))
    end
    return nothing
end

"""Append the zero-host-sync conditional MC barostat attempt DAG onto `graph` after `deps`,
returning its terminal node(s). Shared by standalone `_capture_mc_fast_graph` and full-cycle
NPT-MC super-batch graphs."""
function _append_mc_fast_body!(graph::CUDA.CuGraph, deps, run, bar::DeviceMonteCarloBarostat;
                               high::Bool=MESH_PRIORITY[])
    CCm = NL.ConditionalCUDA
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); nblk = cld(max(N, 1), 256)
    cb = run.cluster; eng = cb.eng; is_cm = eng isa CP.CellMatrixEngine; L = is_cm ? nothing : eng.list; r = run.r
    max_ds = _mc_max_dscale(eng)
    early = GATHER_EARLY[] && _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run)
    has_cc = ccf !== nothing
    wsave = is_cm ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = is_cm ? nothing : (L.sciw, L.cjw, L.m8w, L.xidw)
    use_scalar = _mc_use_scalar_energy(eng)
    has_bonded_e = _mc_has_bonded_energy(run)
    need_epot = !use_scalar || has_bonded_e
    need_zero_e = (use_scalar && has_bonded_e) || (!use_scalar && early)
    overlap_bonded_mc = MESH_OVERLAP_BONDED[] && early && use_scalar && MESH_PARALLEL[]

    h_trial = Ref{CCm.CUgraphConditionalHandle}()
    h_reject = Ref{CCm.CUgraphConditionalHandle}()
    CCm.cuGraphConditionalHandleCreate(h_trial, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CCm.cuGraphConditionalHandleCreate(h_reject, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_reject[], bar.mc_flags, Int32(2))
    h_accept = Ref{CCm.CUgraphConditionalHandle}()
    if has_cc
        CCm.cuGraphConditionalHandleCreate(h_accept, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
        @cuda launch=false NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    end
    CUDA.synchronize()

    # Node 1: propose fast (zero state mutation on error/fallback; latches DN_MC_FALLBACK if !small_move)
    n_prep = NL._add_child_graph!(graph, NL.capture_graph() do
        @cuda threads=1 blocks=1 _mc_propose_fast_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, bar.seed, bar.mode,
            bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    end, CCm.CUgraphNode[deps...])

    # Conditional Node 1: trial evaluation with full DAG parallelism
    cond_trial, body_trial = NL._add_conditional_graph!(graph, h_trial[], n_prep)
    n_save = NL._add_child_graph!(body_trial, NL.capture_graph() do
        @cuda threads=256 blocks=nblk _mc_save_state_opt_kernel!(
            bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy,
            Val(need_epot), Val(need_zero_e))
        bar.unwrap !== nothing && (@cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...))
    end, CCm.CUgraphNode[])

    # Disjoint molecular buckets scale concurrently after n_save
    scale_deps = CCm.CUgraphNode[]
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    nw_atoms = bar.waters === nothing ? 0 : length(bar.waters[1])
    if nfree > 0
        push!(scale_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, geom, wrap)
            end
        end, CCm.CUgraphNode[n_save]))
    end
    if nw_atoms > 0
        push!(scale_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
            atoms = bar.waters[1]
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=128 blocks=cld(nw_atoms, 128) _mc_scale_water_fast_kernel!(
                    coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
            end
        end, CCm.CUgraphNode[n_save]))
    end
    if nbmol > 0
        push!(scale_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                    coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                    bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap)
            end
        end, CCm.CUgraphNode[n_save]))
    end
    if nlarge > 0
        push!(scale_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                if bar.lmol_max_tour <= _MC_EULER_SMEM_CAP
                    @cuda threads=1024 blocks=(nlarge, 3) _mc_scale_large_euler_fast_kernel!(
                        coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                        bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                        bar.buf, geom, wrap)
                else
                    @cuda threads=256 blocks=nlarge _mc_scale_large_mol_kernel!(
                        coords..., bar.lmol_atom_off, bar.lmol_lvl_ptr, bar.lmol_lvl_off,
                        bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                        bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.buf, geom, wrap)
                end
            end
        end, CCm.CUgraphNode[n_save]))
    end
    isempty(scale_deps) && push!(scale_deps, n_save)

    pair_deps = copy(scale_deps)
    if !is_cm
        n_wsave = NL._add_child_graph!(body_trial, NL.capture_graph() do
            _mc_copy_wlist!(wsave, wlive, L.counts)
        end, CCm.CUgraphNode[])
        push!(pair_deps, n_wsave)
    end

    n_pairs = NL._add_child_graph!(body_trial, NL.capture_graph() do
        if is_cm
            CP.enqueue_refresh_posq!(eng, r..., cb.q)
        else
            CP._pack_coords!(eng, r..., cb.q)
            CP.enqueue_prune!(eng, r...; mark=false)
        end
        _mc_enqueue_pairs_energy!(eng)
        early || _mc_enqueue_scatter_energy!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial; add=false)
    end, pair_deps)

    tdeps = CCm.CUgraphNode[n_pairs]
    if _has_mesh(cb)
        infl_deps = CCm.CUgraphNode[]
        if cb.solver !== nothing
            push!(infl_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
                bar.G_save !== nothing && _mc_copy_vec!(bar.G_save, cb.solver.ws.G)
                ES.device_influence!(cb.solver, geom; virial_mode=:none)
            end, CCm.CUgraphNode[]))
        end
        if cb.dsolver !== nothing
            push!(infl_deps, NL._add_child_graph!(body_trial, NL.capture_graph() do
                bar.dG_save !== nothing && _mc_copy_vec!(bar.dG_save, cb.dsolver.ws.G)
                ES.device_dispersion_influence!(cb.dsolver, geom; virial_mode=:none)
            end, CCm.CUgraphNode[]))
        end
        n_mesh = NL._add_child_graph!(body_trial, NL.capture_graph(; high) do
            _mesh_transform!(cb, r, true, cb.spread_order; geom, virial=false)
            early && _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true)
            overlap_bonded_mc && features_after_force!(run; energy=true)
            nothing
        end, CCm.CUgraphNode[scale_deps..., infl_deps...])
        push!(tdeps, n_mesh)
    end

    NL._add_child_graph!(body_trial, NL.capture_graph() do
        if early
            _mc_enqueue_scatter_energy!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial; add=true)
        elseif _has_mesh(cb)
            _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom)
        end
        overlap_bonded_mc || features_after_force!(run; energy=true)
        _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, geom)
        @cuda threads=1 blocks=1 _mc_decide_fast_kernel!(
            bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune)
    end, tdeps)

    # Node 2: set h_reject (and h_accept if ConstraintClusters present)
    n_setpost = NL._add_child_graph!(graph, NL.capture_graph() do
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_reject[], bar.mc_flags, Int32(2))
        has_cc && (@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3)))
    end, CCm.CUgraphNode[cond_trial])

    # Conditional Node 2: reject restore (O(1) D2D copies + working list / posq restore)
    cond_rej, body_rej = NL._add_conditional_graph!(graph, h_reject[], n_setpost)
    NL._add_child_graph!(body_rej, NL.capture_graph() do
        @cuda threads=1 blocks=1 _mc_restore_geom_kernel!(geom, bar.buf)
        @cuda threads=256 blocks=nblk _mc_save_state_opt_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save,
            Val(need_epot), Val(false))
        bar.unwrap !== nothing && (@cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...))
        if cb.solver !== nothing && bar.G_save !== nothing
            _mc_copy_vec!(cb.solver.ws.G, bar.G_save)
        elseif cb.solver !== nothing
            ES.device_influence!(cb.solver, geom; virial_mode=:none)
        end
        if cb.dsolver !== nothing && bar.dG_save !== nothing
            _mc_copy_vec!(cb.dsolver.ws.G, bar.dG_save)
        elseif cb.dsolver !== nothing
            ES.device_dispersion_influence!(cb.dsolver, geom; virial_mode=:none)
        end
        if is_cm
            CP.enqueue_refresh_posq!(eng, r..., cb.q)
        else
            _mc_copy_wlist!(wlive, wsave, L.counts)
        end
    end, CCm.CUgraphNode[])

    # Conditional Node 3: accept reference refresh for ConstraintClusters (zero host sync!)
    if has_cc
        cond_acc, body_acc = NL._add_conditional_graph!(graph, h_accept[], n_setpost)
        NL._add_child_graph!(body_acc, NL.capture_graph() do
            CC.save_reference!(ccf.ws, run.r...)
        end, CCm.CUgraphNode[])
        return CCm.CUgraphNode[cond_rej, cond_acc]
    end
    return CCm.CUgraphNode[cond_rej]
end

"""Capture one single zero-host-sync conditional CUDA graph for a buffered fast-path MC barostat attempt:
  prep (propose fast -> latch DN_MC_FALLBACK on rare need_grid / large move)
  -> cond(trial: [save+scale || influence(virial_mode=:none) || save working list] ->
                 [pack+prune+pairs || mesh_transform+gather(energy=false)] ->
                 scatter/gather + bonded + reduce U_new + decide)
  -> cond(reject: restore geom/r/f/Epot/G/dG/working-list; zero re-pack, zero re-prune, zero Vc)
  -> cond(accept: CC.save_reference!)."""
function _capture_mc_fast_graph(run, bar::DeviceMonteCarloBarostat; high::Bool=MESH_PRIORITY[])
    _compile_mc_fast!(run, bar)
    graph = CUDA.CuGraph()
    _append_mc_fast_body!(graph, NL.ConditionalCUDA.CUgraphNode[], run, bar; high)
    return CUDA.instantiate(graph, high ? GRAPH_FLAGS() : 0)
end

"""Execute one device-resident Monte Carlo barostat attempt at a completed step boundary.
When `use_fast=true` and eligible, launches the async conditional CUDA graph with zero host
synchronization (rare grid-crossings / large moves latch `DN_MC_FALLBACK` and recover cleanly
at the next host boundary)."""
function device_mc_barostat_attempt!(e, st; use_fast::Bool=true)
    run = e.run
    b = _baro_ctx(run)
    bar = b.barostat
    bar isa DeviceMonteCarloBarostat || return false

    if use_fast && _mc_fast_graph_eligible(run, st)
        g = bar.mc_fast_graph[]
        if g === nothing
            g = _capture_mc_fast_graph(run, bar; high=_fast_high(e))
            bar.mc_fast_graph[] = g
        end
        CUDA.launch(g)
        st.force_valid = true
        st.energy_valid = false
        e.moved = false
        return false
    end

    SC._engine_boundary!(e, st)
    return _device_mc_barostat_fallback_core!(e, st; full_virial=!use_fast)
end

"""Host-assisted fallback MC barostat attempt at an already-synchronized step boundary.
Handles `need_grid`, large moves (`|s - 1| > max_dscale`), domain rejects, ELL backend,
host forces, and explicit `compute_energy=true` MC steps."""
function _device_mc_barostat_fallback_core!(e, st; full_virial::Bool=true)
    run = e.run
    b = _baro_ctx(run)
    bar = b.barostat::DeviceMonteCarloBarostat
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1])
    old_box = st.box3
    vmode = full_virial ? :full : :none

    # 1. Deterministic Float64 reduction of U_old = Σ Epot (atomic-free)
    _mc_reduce_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run.energy)

    # 2. Save current (r, unwrap, f, Epot, Vglobal) on GPU
    nblk = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
        bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy)
    if bar.unwrap !== nothing
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...)
    end
    if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
        @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(bar.Vglobal_save, b.Vglobal)
    end

    # 3. Propose trial volume & box using counter-based Philox RNG on GPU
    @cuda threads=1 blocks=1 _mc_propose_kernel!(
        bar.buf, geom, bar.seed, bar.mode, bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid)

    # Single D2H read of proposal metadata (sx, sy, sz, proposed_ok, need_grid)
    hbuf = Array(bar.buf)
    proposed_ok = hbuf[Int(_MC_PROPOSED_OK)] != 0.0
    need_grid = hbuf[Int(_MC_NEED_GRID)] != 0.0
    sx = hbuf[Int(_MC_SX)]; sy = hbuf[Int(_MC_SY)]; sz = hbuf[Int(_MC_SZ)]

    if !proposed_ok
        @cuda threads=1 blocks=1 _mc_decide_kernel!(
            bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(true))
        _sync_pressure_control!(e, st)
        return false
    end

    Tbox = eltype(geom)
    trial_box = (Tbox(sx * Float64(old_box[1])), Tbox(sy * Float64(old_box[2])), Tbox(sz * Float64(old_box[3])))

    # 4. If trial box shrank beyond GEOMETRY_SHRINK * L_ref, re-center neighbor grid cleanly
    if need_grid
        trial_box = Tuple(Array(geom))
        if run.cluster !== nothing
            realloc = CP.setup!(run.cluster.eng, trial_box)
            realloc && _sync_mesh_perm!(run.cluster)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            e.stale = true
            realloc && (e.stale_storage = true)
        elseif _list_needed(run)
            realloc = NL.set_device_box!(ws, trial_box, run.r)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            e.stale = true
            realloc && (e.stale_storage = true)
        end
    end

    # 5. Save mesh influence arrays (O(1) D2D copy for fast reject), scale molecules & refresh influence
    if b.solver !== nothing && bar.G_save !== nothing
        copyto!(bar.G_save, b.solver.ws.G)
        full_virial && copyto!(bar.Vc_save, b.solver.ws.Vc)
    end
    if b.dsolver !== nothing && bar.dG_save !== nothing
        copyto!(bar.dG_save, b.dsolver.ws.G)
        full_virial && copyto!(bar.dVc_save, b.dsolver.ws.Vc)
    end
    _mc_scale_all!(run, bar, geom)
    if b.solver !== nothing
        ES.ensure_influence_table!(b.solver, trial_box) && (e.stale = true)
        ES.device_influence!(b.solver, geom; virial_mode=vmode)
    end
    if b.dsolver !== nothing
        ES.ensure_dispersion_influence_table!(b.dsolver, trial_box) && (e.stale = true)
        ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
    end

    # 6. Evaluate trial energy U_new = U(r_new, box_new) on GPU
    ws.box = trial_box
    old_sig = run.cluster === nothing ? nothing : CP.engine_capacity_sig(run.cluster.eng)
    is_cm_fb = run.cluster !== nothing && run.cluster.eng isa CP.CellMatrixEngine
    max_ds_fb = run.cluster === nothing ? 0.0 : _mc_max_dscale(run.cluster.eng)
    fast_buffered = run.cluster !== nothing && !_host_forces(run) && !need_grid &&
                    max_ds_fb > 0.0 &&
                    (is_cm_fb ? (run.cluster.eng.skin_eff > zero(run.cluster.eng.skin_eff)) :
                                (run.cluster.eng.list.nstlist > 0)) &&
                    abs(sx - 1.0) <= min(0.005, max_ds_fb) &&
                    abs(sy - 1.0) <= min(0.005, max_ds_fb) &&
                    abs(sz - 1.0) <= min(0.005, max_ds_fb)
    if fast_buffered
        cb = run.cluster; eng = cb.eng; r = run.r
        if is_cm_fb
            CP.enqueue_refresh_posq!(eng, r..., cb.q)
            CP.compute_forces!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, true)
        else
            CP._pack_coords!(eng, r..., cb.q)
            CP.enqueue_prune!(eng, r...; mark=false)
            CP.enqueue_pairs!(eng, true, Val(false))
            CP.enqueue_scatter!(eng, r..., cb.q, run.f..., run.energy, run.virial, true)
        end
        if _has_mesh(cb)
            _mesh_transform!(cb, r, true, cb.spread_order; geom=ws.geom, virial=full_virial)
            _mesh_gather!(cb, r, run.f, run.energy, true, cb.order; geom=ws.geom)
        end
        features_after_force!(run; energy=true)
    else
        if run.cluster !== nothing
            CP.request_rebuild!(run.cluster.eng)
        elseif _list_needed(run)
            nb = ws.list
            if nb.rref_z !== nothing && length(nb.rref_x) == N
                @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
            end
            _evaluation_list!(e)
        end

        if _host_forces(run)
            st.box3 = trial_box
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
    end

    if run.cluster !== nothing && CP.engine_capacity_sig(run.cluster.eng) != old_sig
        e.stale_storage = true; e.stale = true
    end

    # 7. Deterministic Float64 reduction of U_new = Σ Epot (atomic-free)
    _mc_reduce_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run.energy)

    # 8. Exact Float64 Metropolis decision + OpenMM adaptive tuning on GPU
    @cuda threads=1 blocks=1 _mc_decide_kernel!(
        bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(false))

    accepted = Array(view(bar.buf, Int(_MC_ACCEPTED):Int(_MC_ACCEPTED)))[1] != 0.0

    if accepted
        if st.rigid_water !== nothing
            RWC.save_reference!(st.rigid_water.workspace, run.r...)
        end
        if st.constraint_clusters !== nothing
            CC.save_reference!(st.constraint_clusters.workspace, run.r...)
        end
        full_virial && run.sample_hook !== nothing && run.sample_hook()
    else
        @cuda threads=1 blocks=1 _mc_restore_geom_kernel!(geom, bar.buf)
        @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        if bar.unwrap !== nothing
            @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...)
        end
        if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
            @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(b.Vglobal, bar.Vglobal_save)
        end
        if b.solver !== nothing && bar.G_save !== nothing
            copyto!(b.solver.ws.G, bar.G_save)
            full_virial && copyto!(b.solver.ws.Vc, bar.Vc_save)
        elseif b.solver !== nothing
            ES.device_influence!(b.solver, geom; virial_mode=vmode)
        end
        if b.dsolver !== nothing && bar.dG_save !== nothing
            copyto!(b.dsolver.ws.G, bar.dG_save)
            full_virial && copyto!(b.dsolver.ws.Vc, bar.dVc_save)
        elseif b.dsolver !== nothing
            ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
        end

        if _host_forces(run)
            st.box3 = old_box
        end
        ws.box = old_box
        if need_grid && run.cluster !== nothing
            CP.set_engine_box!(run.cluster.eng, old_box)
        end

        if run.cluster !== nothing
            eng = run.cluster.eng
            if eng isa CP.CellMatrixEngine
                if fast_buffered
                    CP.enqueue_refresh_posq!(eng, run.r..., run.cluster.q)
                elseif eng.nstlist > Int32(0)
                    CP.request_rebuild!(eng)
                    CP.enqueue_prepare!(eng, run.r..., run.cluster.q, run.cluster.typ)
                    while CP.ensure_capacity!(eng)
                        CP.enqueue_prepare!(eng, run.r..., run.cluster.q, run.cluster.typ)
                    end
                    if CP.engine_capacity_sig(eng) != old_sig
                        e.stale_storage = true; e.stale = true
                    end
                    _has_mesh(run.cluster) && _sync_mesh_perm!(run.cluster)
                else
                    CP.request_rebuild!(eng)
                end
            else
                L = eng.list
                if fast_buffered
                    CP._pack_coords!(eng, run.r..., run.cluster.q)
                    CP.enqueue_prune!(eng, run.r...; mark=false)
                elseif L.nstlist > 0
                    CP.enqueue_build!(eng, run.r...)
                    while CP.ensure_capacity!(L)
                        CP.enqueue_build!(eng, run.r...)
                    end
                    _validate_static_14!(run.cluster)
                    if CP.engine_capacity_sig(eng) != old_sig
                        e.stale_storage = true; e.stale = true
                    end
                    CP._pack!(eng, run.r..., run.cluster.q, run.cluster.typ)
                    CP.enqueue_prune!(eng, run.r...; mark=true)
                    if _has_mesh(run.cluster)
                        copyto!(run.cluster.order, CP.mesh_order(eng))
                        _sync_mesh_perm!(run.cluster)
                    end
                else
                    CP.request_build!(L)
                end
            end
        elseif _list_needed(run)
            nb = ws.list
            if nb.rref_z !== nothing && length(nb.rref_x) == N
                @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
            end
        end
    end

    st.force_valid = true
    st.energy_valid = full_virial
    e.moved = false
    _sync_pressure_control!(e, st)
    return accepted
end
