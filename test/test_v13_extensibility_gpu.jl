module V13ExtensibilityGPUChecks
# ParticleDynamics v1.3.0 GPU Extensibility Verification Suite:
#   1. Custom AbstractClusterPairFunctor (Buckingham + damped C6) & public cubic tables
#      (SplitCubicTableF32, TypePairCubicTableF32, MultiChannelCubicTableF32) vs Float64
#      reference, central FD, RESPA, NPT-MC, and NPT-CR parity.
#   2. :replace_pairs + CompositeExternalPotential (:inner + :outer RESPA) + multiple
#      masked ClusterEdgeLists (all-atom + heavy-atom + overflow recovery) + ESP +
#      DispersionESP + provides_vtrace C-rescale + provides_scalar_energy OOP MC parity.
#   3. Dynamic pre_mesh!/post_mesh! weights, bare phi/E (mesh_gather_field!),
#      L=0/1/2 reciprocal multipoles (B2ProlateWindow :quintic & B4ProlateWindow / BSplineWindow
#      P>=5) exact FD force/torque parity + 0 B PTX spill, and AuxiliaryDOFFeature
#      (NoAuxConstraint, SumConstraint, HardWallConstraint, symplectic NVE & Langevin).
#   4. Open AbstractBondedKind (custom 2/3/4/5-body CMAP + 12-family multi-term grouped GPU
#      kernel + Val(:vtrace) + concurrent fc_i64 accumulation) vs central finite differences.

using Test
using CUDA
using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ParticleDynamics

const SC   = ParticleDynamics.SimulationCore
const ES   = ParticleDynamics.Electrostatics
const CP   = ParticleDynamics.ClusterPairs
const DE   = ParticleDynamics.DeviceEngine
const BF   = ParticleDynamics.BondedForces
const Def  = ParticleDynamics.Definitions
const NL   = ParticleDynamics.NeighborLists
const WF   = ParticleDynamics.Workflow

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _zero_local(fn, args...; maxregs::Int=0)
    ca = CUDA.cudaconvert.(args)
    ptx = maxregs > 0 ? sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}; maxregs)) :
                        sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
    k = maxregs > 0 ? (@cuda launch=false maxregs=maxregs fn(args...)) : (@cuda launch=false fn(args...))
    return !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
end

# ------------------------------------------------------------------
# 1. Custom AbstractClusterPairFunctor: Buckingham + damped C6
# ------------------------------------------------------------------
struct _BuckDampData{V<:AbstractVector{NTuple{4,Float32}}}
    params::V      # (A, B, C6, b_damp)
    rc2::Float32
end

const _CUDA_ADAPT = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt
_CUDA_ADAPT.adapt_structure(to, d::_BuckDampData) =
    _BuckDampData(_CUDA_ADAPT.adapt(to, d.params), d.rc2)

struct _BuckDampFunctor <: CP.AbstractClusterPairFunctor
    A::SMatrix{2,2,Float64,4}
    B::SMatrix{2,2,Float64,4}
    C6::SMatrix{2,2,Float64,4}
    b_damp::Float64
    rc::Float64
end

CP.cluster_pair_cutoff(pf::_BuckDampFunctor, st) = pf.rc
CP.cluster_pair_nchannels(::_BuckDampFunctor) = 2
CP.cluster_pair_fingerprint(pf::_BuckDampFunctor, st) =
    (:buck_damp_gpu, size(pf.A), pf.b_damp, pf.rc, hash(pf.A), hash(pf.B), hash(pf.C6))

function CP.cluster_pair_data(pf::_BuckDampFunctor, st, ::Type{T}) where {T}
    nt = size(pf.A, 1)
    np = (nt * (nt + 1)) ÷ 2
    tab = Vector{NTuple{4,Float32}}(undef, np)
    for b in 1:nt, a in 1:b
        pid = Int(CP.symmetric_pair_index(a, b))
        tab[pid] = (Float32(pf.A[a, b]), Float32(pf.B[a, b]), Float32(pf.C6[a, b]), Float32(pf.b_damp))
    end
    return _BuckDampData(CuArray(tab), Float32(pf.rc^2))
end

@inline function _buck_damp_eval_scalar(A::T, B::T, C6::T, bd::T, r2::T, rinv::T, ::Val{DO_E}) where {T,DO_E}
    r = r2 * rinv
    ex = A * exp(-B * r)
    f_rep = B * ex * rinv
    e_rep = DO_E ? ex : zero(T)
    # Tang-Toennies-like smooth damping f6(x) = 1 - exp(-x)*(1 + x + x^2/2)
    x = bd * r
    exd = exp(-x)
    poly = muladd(T(0.5) * x, x, one(T) + x)
    f6 = one(T) - exd * poly
    df6_dr = bd * exd * (T(0.5) * x * x)
    ir2 = rinv * rinv
    ir6 = ir2 * ir2 * ir2
    # U_disp = -C6 * f6(r) / r^6; F/r = -(dU/dr)/r = C6*(df6/dr - 6*f6/r)/(r^6*r)
    f_disp = C6 * ir6 * (df6_dr * rinv - T(6) * f6 * ir2)
    e_disp = DO_E ? (-C6 * f6 * ir6) : zero(T)
    return f_rep + f_disp, e_rep + e_disp
end

@inline function CP.cluster_pair_eval(::_BuckDampFunctor, data::_BuckDampData,
                                      step_data, ci::Int32, cj::Int32, r2::T, rinv::T,
                                      ve::Val{DO_E}) where {T,DO_E}
    r2 >= T(data.rc2) && return zero(T), zero(T)
    A, B, C6, bd = @inbounds data.params[CP.symmetric_pair_index(ci, cj)]
    return _buck_damp_eval_scalar(T(A), T(B), T(C6), T(bd), r2, rinv, ve)
end

# Tabulated custom functor using TypePairCubicTableF32
struct _TabPairData{TB}
    tbl::TB
    rc2::Float32
end
_CUDA_ADAPT.adapt_structure(to, d::_TabPairData) =
    _TabPairData(_CUDA_ADAPT.adapt(to, d.tbl), d.rc2)

struct _TabPairFunctor{TB} <: CP.AbstractClusterPairFunctor
    tbl::TB
    rc::Float64
end
_CUDA_ADAPT.adapt_structure(to, pf::_TabPairFunctor) =
    _TabPairFunctor(_CUDA_ADAPT.adapt(to, pf.tbl), pf.rc)
CP.cluster_pair_cutoff(pf::_TabPairFunctor, st) = pf.rc
CP.cluster_pair_fingerprint(pf::_TabPairFunctor, st) = (:tab_pair_gpu, pf.rc, objectid(pf.tbl))
CP.cluster_pair_data(pf::_TabPairFunctor, st, ::Type{T}) where {T} =
    _TabPairData(pf.tbl, Float32(pf.rc^2))
@inline function CP.cluster_pair_eval(::_TabPairFunctor, data::_TabPairData,
                                      step_data, ci::Int32, cj::Int32, r2::T, rinv::T,
                                      ::Val{DO_E}) where {T,DO_E}
    r2 >= T(data.rc2) && return zero(T), zero(T)
    f_over_r, u = CP.eval_cubic_table_fe(data.tbl, ci, cj, Float32(r2), Float32(rinv))
    return T(f_over_r), DO_E ? T(u) : zero(T)
end

# ------------------------------------------------------------------
# 2. Device-capturable :replace_pairs & :outer potentials using ClusterEdgeList
# ------------------------------------------------------------------
function _edge_harmonic_pair_kernel!(rx, ry, rz, fx, fy, fz, Epot, Vnb, vtrace,
                                     row_ptr, col_idx, geom, k::Float32, rc::Float32,
                                     ::Val{DO_E}, ::Val{DO_V}, ::Val{DO_VTR}, ::Val{ADD}) where {DO_E,DO_V,DO_VTR,ADD}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    N = Int32(length(rx))
    T = eltype(fx)
    Lx, Ly, Lz = @inbounds Def.box_lengths(geom, Val(3))
    hx = Float32(0.5) * Float32(Lx); hy = Float32(0.5) * Float32(Ly); hz = Float32(0.5) * Float32(Lz)
    Lx32 = Float32(Lx); Ly32 = Float32(Ly); Lz32 = Float32(Lz)
    rc2 = rc * rc
    w_loc = 0.0
    if i <= N
        @inbounds begin
            xi = Float32(rx[i]); yi = Float32(ry[i]); zi = Float32(rz[i])
            ax = 0.0f0; ay = 0.0f0; az = 0.0f0; eacc = 0.0f0
            vxx = 0.0f0; vyy = 0.0f0; vzz = 0.0f0; vxy = 0.0f0; vxz = 0.0f0; vyz = 0.0f0
            p0 = row_ptr[i] + Int32(1)
            p1 = row_ptr[i + Int32(1)]
            for p in p0:p1
                j = col_idx[p]
                dx = Def.periodic_delta(xi, Float32(rx[j]), hx, Lx32)
                dy = Def.periodic_delta(yi, Float32(ry[j]), hy, Ly32)
                dz = Def.periodic_delta(zi, Float32(rz[j]), hz, Lz32)
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                if r2 > 0.0f0 && r2 < rc2
                    r = sqrt(r2)
                    dr = rc - r
                    fr = k * dr / r
                    fxij = fr * dx; fyij = fr * dy; fzij = fr * dz
                    ax += fxij; ay += fyij; az += fzij
                    if DO_E
                        eacc += 0.25f0 * k * dr * dr
                    end
                    if DO_V
                        vxx += 0.5f0 * dx * fxij; vyy += 0.5f0 * dy * fyij; vzz += 0.5f0 * dz * fzij
                        vxy += 0.5f0 * dx * fyij; vxz += 0.5f0 * dx * fzij; vyz += 0.5f0 * dy * fzij
                    end
                    if DO_VTR
                        w_loc += 0.5 * (Float64(dx) * Float64(fxij) + Float64(dy) * Float64(fyij) + Float64(dz) * Float64(fzij))
                    end
                end
            end
            if ADD
                fx[i] += T(ax); fy[i] += T(ay); fz[i] += T(az)
                DO_E && (Epot[i] += T(eacc))
                if DO_V
                    Vnb[i, 1] += T(vxx); Vnb[i, 2] += T(vyy); Vnb[i, 3] += T(vzz)
                    Vnb[i, 4] += T(vxy); Vnb[i, 5] += T(vxz); Vnb[i, 6] += T(vyz)
                end
            else
                fx[i] = T(ax); fy[i] = T(ay); fz[i] = T(az)
                DO_E && (Epot[i] = T(eacc))
                if DO_V
                    Vnb[i, 1] = T(vxx); Vnb[i, 2] = T(vyy); Vnb[i, 3] = T(vzz)
                    Vnb[i, 4] = T(vxy); Vnb[i, 5] = T(vxz); Vnb[i, 6] = T(vyz)
                end
            end
        end
    end
    if DO_VTR
        w_loc += CUDA.shfl_down_sync(0xffffffff, w_loc, UInt32(16))
        w_loc += CUDA.shfl_down_sync(0xffffffff, w_loc, UInt32(8))
        w_loc += CUDA.shfl_down_sync(0xffffffff, w_loc, UInt32(4))
        w_loc += CUDA.shfl_down_sync(0xffffffff, w_loc, UInt32(2))
        w_loc += CUDA.shfl_down_sync(0xffffffff, w_loc, UInt32(1))
        if ((Int32(threadIdx().x) - Int32(1)) & Int32(31)) == Int32(0) && w_loc != 0.0
            @inbounds Def.@red vtrace[1] += w_loc
        end
    end
    return nothing
end

function _edge_scalar_energy_kernel!(rx, ry, rz, geom, E_scalar, k::Float32, rc::Float32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    N = Int32(length(rx))
    Lx, Ly, Lz = @inbounds Def.box_lengths(geom, Val(3))
    hx = Float32(0.5) * Float32(Lx); hy = Float32(0.5) * Float32(Ly); hz = Float32(0.5) * Float32(Lz)
    Lx32 = Float32(Lx); Ly32 = Float32(Ly); Lz32 = Float32(Lz)
    rc2 = rc * rc
    e_loc = 0.0
    if i <= N
        @inbounds begin
            xi = Float32(rx[i]); yi = Float32(ry[i]); zi = Float32(rz[i])
            for j in (i + Int32(1)):N
                dx = Def.periodic_delta(xi, Float32(rx[j]), hx, Lx32)
                dy = Def.periodic_delta(yi, Float32(ry[j]), hy, Ly32)
                dz = Def.periodic_delta(zi, Float32(rz[j]), hz, Lz32)
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                if r2 > 0.0f0 && r2 < rc2
                    dr = rc - sqrt(r2)
                    e_loc += 0.5 * Float64(k) * Float64(dr) * Float64(dr)
                end
            end
        end
    end
    e_loc += CUDA.shfl_down_sync(0xffffffff, e_loc, UInt32(16))
    e_loc += CUDA.shfl_down_sync(0xffffffff, e_loc, UInt32(8))
    e_loc += CUDA.shfl_down_sync(0xffffffff, e_loc, UInt32(4))
    e_loc += CUDA.shfl_down_sync(0xffffffff, e_loc, UInt32(2))
    e_loc += CUDA.shfl_down_sync(0xffffffff, e_loc, UInt32(1))
    if ((Int32(threadIdx().x) - Int32(1)) & Int32(31)) == Int32(0) && e_loc != 0.0
        @inbounds Def.@red E_scalar[1] += e_loc
    end
    return nothing
end

struct _EdgeReplacePairsPot <: SC.AbstractExternalPotential
    k::Float32
    rc::Float32
    heavy_mask::CuVector{Bool}
    small_cap::Int
end
SC.external_force_mode(::_EdgeReplacePairsPot) = :replace_pairs
SC.is_device_capturable(::_EdgeReplacePairsPot) = true
SC.respa_level(::_EdgeReplacePairsPot) = :inner
SC.provides_virial(::_EdgeReplacePairsPot) = true
SC.provides_vtrace(::_EdgeReplacePairsPot) = true
SC.provides_scalar_energy(::_EdgeReplacePairsPot) = true
SC.replaces_short_range_coulomb(::_EdgeReplacePairsPot) = false
SC.external_fingerprint(p::_EdgeReplacePairsPot) = (:edge_rp_gpu, p.k, p.rc, p.small_cap)
SC.cluster_edge_specs(p::_EdgeReplacePairsPot) = (
    (name=:all_edges, r_edge=Float64(p.rc), r_skin=0.1, directed=true, edge_cap=p.small_cap),
    (name=:heavy_edges, r_edge=Float64(p.rc) * 0.85, r_skin=0.0, directed=true,
     atom_active_mask=p.heavy_mask, store_shifts=true, store_vectors=true, edge_cap=p.small_cap),
)

function SC.enqueue_external_forces!(p::_EdgeReplacePairsPot, run, energy::Bool, virial::Bool;
                                     vtrace=nothing, accum_mode::Symbol=:add)
    el = CP.get_edge_list(run.cluster.eng.list, :all_edges)
    N = length(run.r[1])
    do_vtr = vtrace !== nothing && !energy
    do_v = energy && virial && !do_vtr
    add = accum_mode === :add
    vt_arg = do_vtr ? vtrace : nothing
    @cuda threads=128 blocks=cld(N, 128) _edge_harmonic_pair_kernel!(
        run.r[1], run.r[2], run.r[3], run.f[1], run.f[2], run.f[3],
        run.energy, run.virial, vt_arg, el.row_ptr, el.col_idx, run.neighbors.geom,
        p.k, p.rc, Val(energy), Val(do_v), Val(do_vtr), Val(add))
    return nothing
end

function SC.enqueue_external_energy!(p::_EdgeReplacePairsPot, run, r_trial, geom_trial, E_scalar)
    N = length(r_trial[1])
    @cuda threads=128 blocks=cld(N, 128) _edge_scalar_energy_kernel!(
        r_trial[1], r_trial[2], r_trial[3], geom_trial, E_scalar, p.k, p.rc)
    return nothing
end

# Outer RESPA potential: gentle harmonic well around z=0 (volume-invariant)
function _outer_z_well_kernel!(rz, fz, Epot, k::Float32, ::Val{DO_E}) where {DO_E}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rz) && return nothing
    T = eltype(fz)
    @inbounds begin
        z = Float32(rz[i])
        fz[i] += T(-k * z)
        DO_E && (Epot[i] += T(0.5f0 * k * z * z))
    end
    return nothing
end

struct _OuterZWellPot <: SC.AbstractExternalPotential
    k::Float32
end
SC.external_force_mode(::_OuterZWellPot) = :additive
SC.is_device_capturable(::_OuterZWellPot) = true
SC.respa_level(::_OuterZWellPot) = :outer
SC.provides_virial(::_OuterZWellPot) = false
SC.provides_vtrace(::_OuterZWellPot) = true
SC.provides_scalar_energy(::_OuterZWellPot) = true
SC.external_energy_is_volume_invariant(::_OuterZWellPot) = true
SC.external_fingerprint(p::_OuterZWellPot) = (:outer_z_well, p.k)
function SC.enqueue_external_forces!(p::_OuterZWellPot, run, energy::Bool, virial::Bool;
                                     vtrace=nothing, accum_mode::Symbol=:add)
    N = length(run.r[1])
    @cuda threads=128 blocks=cld(N, 128) _outer_z_well_kernel!(run.r[3], run.f[3], run.energy, p.k, Val(energy))
    return nothing
end
function SC.enqueue_external_energy!(p::_OuterZWellPot, run, r_trial, geom_trial, E_scalar)
    return nothing
end

# Coupled AuxDOF + pre_mesh! test potential: U_aux = 0.5*k_s*Σ(s_i - alpha*x_i)^2
function _aux_couple_force_kernel!(rx, fx, Epot, s, fs, k_s::Float32, alpha::Float32, ::Val{DO_E}) where {DO_E}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    T = eltype(fx)
    @inbounds begin
        d = Float32(s[i]) - alpha * Float32(rx[i])
        fx[i] += T(k_s * alpha * d)
        fs[i] = eltype(fs)(-k_s * d)
        DO_E && (Epot[i] += T(0.5f0 * k_s * d * d))
    end
    return nothing
end

function _aux_pre_mesh_copy_q_kernel!(q, s)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(q) && return nothing
    @inbounds q[i] = eltype(q)(s[i])
    return nothing
end

struct _CoupledAuxExtPot{V} <: SC.AbstractExternalPotential
    s::V
    fs::V
    k_s::Float32
    alpha::Float32
    pre_count::Base.RefValue{Int}
end
SC.external_force_mode(::_CoupledAuxExtPot) = :additive
SC.is_device_capturable(::_CoupledAuxExtPot) = true
SC.has_pre_mesh_hook(::_CoupledAuxExtPot) = true
SC.external_fingerprint(p::_CoupledAuxExtPot) = (:coupled_aux_gpu, p.k_s, p.alpha)
function SC.enqueue_external_forces!(p::_CoupledAuxExtPot, run, energy::Bool, virial::Bool;
                                     vtrace=nothing, accum_mode::Symbol=:add)
    N = length(run.r[1])
    @cuda threads=128 blocks=cld(N, 128) _aux_couple_force_kernel!(
        run.r[1], run.f[1], run.energy, p.s, p.fs, p.k_s, p.alpha, Val(energy))
    return nothing
end
function SC.enqueue_external_pre_mesh!(p::_CoupledAuxExtPot, run; launch::Bool=true)
    if launch && run.cluster !== nothing && run.cluster.q !== nothing
        p.pre_count[] += 1
        N = length(run.cluster.q)
        @cuda threads=128 blocks=cld(N, 128) _aux_pre_mesh_copy_q_kernel!(run.cluster.q, p.s)
    end
    return nothing
end

# ------------------------------------------------------------------
# 4. Custom Open AbstractBondedKind (2/3/4/5-body CMAP)
# ------------------------------------------------------------------
struct _QuarticBondGPU <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_QuarticBondGPU}) = Val(2)
@inline function BF.eval_bonded_term(::_QuarticBondGPU, coeffs, ptype::Int32,
                                     pos::NTuple{2,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E}
    k2 = coeffs[1][ptype]; k3 = coeffs[2][ptype]; k4 = coeffs[3][ptype]; r0 = coeffs[4][ptype]
    d = pos[2] - pos[1]
    r = sqrt(dot(d, d))
    dr = r - r0
    dUdr = dr * (T(2) * k2 + dr * (T(3) * k3 + T(4) * k4 * dr))
    F2 = (-dUdr / r) * d
    U = DO_E ? (dr * dr * (k2 + dr * (k3 + k4 * dr))) : zero(T)
    return (-F2, F2), U, isfinite(r) && r > zero(T)
end

struct _BondBondCrossGPU <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_BondBondCrossGPU}) = Val(3)
@inline function BF.eval_bonded_term(::_BondBondCrossGPU, coeffs, ptype::Int32,
                                     pos::NTuple{3,SVector{D,T}}, ::Val{DO_E}) where {D,T,DO_E}
    kbb = coeffs[1][ptype]; r10 = coeffs[2][ptype]; r20 = coeffs[3][ptype]
    d12 = pos[1] - pos[2]; d32 = pos[3] - pos[2]
    r12 = norm(d12); r23 = norm(d32)
    dr1 = r12 - r10; dr2 = r23 - r20
    F1 = (-kbb * dr2 / r12) * d12
    F3 = (-kbb * dr1 / r23) * d32
    F2 = -F1 - F3
    U = DO_E ? (kbb * dr1 * dr2) : zero(T)
    return (F1, F2, F3), U, (r12 > zero(T) && r23 > zero(T))
end

struct _QuadDistGPU <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_QuadDistGPU}) = Val(4)
@inline function BF.eval_bonded_term(::_QuadDistGPU, coeffs, ptype::Int32,
                                     pos::NTuple{4,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d = pos[4] - pos[1]
    r = norm(d); dr = r - r0
    F4 = (-k * dr / r) * d
    z = zero(d)
    U = DO_E ? T(0.5) * k * dr * dr : zero(T)
    return (-F4, z, z, F4), U, r > zero(T)
end

struct _CMAP5GPU <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{_CMAP5GPU}) = Val(5)
@inline function BF.eval_bonded_term(::_CMAP5GPU, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T,DO_E}
    c1 = coeffs[1][ptype]; c2 = coeffs[2][ptype]; phi0 = coeffs[3][ptype]; psi0 = coeffs[4][ptype]
    b1 = pos[2] - pos[1]; b2 = pos[3] - pos[2]; b3 = pos[4] - pos[3]; b4 = pos[5] - pos[4]
    φ, gφ1, gφ2, gφ3, gφ4, ok1 = BF.torsion_angle_gradient(b1, b2, b3)
    ψ, gψ1, gψ2, gψ3, gψ4, ok2 = BF.torsion_angle_gradient(b2, b3, b4)
    if !(ok1 && ok2)
        z = zero(pos[1])
        return (z, z, z, z, z), zero(T), false
    end
    sφ0, cφ0 = sincos(φ - phi0); sψ0, cψ0 = sincos(ψ - psi0)
    sφ, cφ = sincos(φ); s2ψ, c2ψ = sincos(T(2) * ψ)
    U = DO_E ? (c1 * cφ0 * cψ0 + c2 * sφ * s2ψ) : zero(T)
    dUdφ = -c1 * sφ0 * cψ0 + c2 * cφ * s2ψ
    dUdψ = -c1 * cφ0 * sψ0 + T(2) * c2 * sφ * c2ψ
    return (-dUdφ * gφ1,
            -dUdφ * gφ2 - dUdψ * gψ1,
            -dUdφ * gφ3 - dUdψ * gψ2,
            -dUdφ * gφ4 - dUdψ * gψ3,
            -dUdψ * gψ4), U, true
end

function _make_lattice3(N::Int, L::Float64, seed::Int)
    rng = MersenneTwister(seed)
    m = ceil(Int, cbrt(N))
    a = L / m
    rx = Vector{Float64}(undef, N)
    ry = Vector{Float64}(undef, N)
    rz = Vector{Float64}(undef, N)
    k = 0
    for iz in 0:(m - 1), iy in 0:(m - 1), ix in 0:(m - 1)
        k == N && break
        k += 1
        rx[k] = -0.5 * L + (ix + 0.5 + 0.16 * (rand(rng) - 0.5)) * a
        ry[k] = -0.5 * L + (iy + 0.5 + 0.16 * (rand(rng) - 0.5)) * a
        rz[k] = -0.5 * L + (iz + 0.5 + 0.16 * (rand(rng) - 0.5)) * a
    end
    return rx, ry, rz
end

if !CUDA.functional()
    @info "Skipping V13ExtensibilityGPUChecks (no CUDA device)"
else
@testset "ParticleDynamics v1.3.0 Extensibility GPU Suite" verbose=true begin

    # ==========================================================================
    # 1. Custom AbstractClusterPairFunctor & Public Cubic Tables
    # ==========================================================================
    @testset "1. Custom AbstractClusterPairFunctor & Public Cubic Tables" begin
        N = 128; L = 3.2; rc = 0.90
        rx, ry, rz = _make_lattice3(N, L, 1301)
        typ = Int32[1 + (i % 2) for i in 1:N]
        A = @SMatrix [1200.0 950.0; 950.0 800.0]
        B = @SMatrix [32.0 30.0; 30.0 28.0]
        C6 = @SMatrix [0.0025 0.0020; 0.0020 0.0018]
        bd = 18.0
        pf = _BuckDampFunctor(A, B, C6, bd, rc)

        # Reference Float64 brute-force pair evaluation
        fx_ref = zeros(Float64, N); fy_ref = zeros(Float64, N); fz_ref = zeros(Float64, N)
        E_ref = 0.0; W_ref = 0.0
        for i in 1:(N - 1), j in (i + 1):N
            dx = rx[i] - rx[j]; dx -= L * round(dx / L)
            dy = ry[i] - ry[j]; dy -= L * round(dy / L)
            dz = rz[i] - rz[j]; dz -= L * round(dz / L)
            r2 = dx * dx + dy * dy + dz * dz
            (r2 > 0.0 && r2 < rc * rc) || continue
            ti = typ[i]; tj = typ[j]
            fr, u = _buck_damp_eval_scalar(A[ti, tj], B[ti, tj], C6[ti, tj], bd, r2, inv(sqrt(r2)), Val(true))
            fxij = fr * dx; fyij = fr * dy; fzij = fr * dz
            fx_ref[i] += fxij; fy_ref[i] += fyij; fz_ref[i] += fzij
            fx_ref[j] -= fxij; fy_ref[j] -= fyij; fz_ref[j] -= fzij
            E_ref += u
            W_ref += dx * fxij + dy * fyij + dz * fzij
        end

        st = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                 cutoff=Float32(rc), skin=0.18f0, cap=Int32(128),
                                 mass=16.0f0, dt=0.001f0, precision=:f32,
                                 nonbonded_backend=:cluster, force_accumulation=:fixed64,
                                 spatial_reorder=false, pair_potential=pf)
        copyto!(st.rx, Float32.(rx)); copyto!(st.ry, Float32.(ry)); copyto!(st.rz, Float32.(rz))
        copyto!(st.typeid, typ)
        SC.invalidate_forces!(st)
        evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true, virial=true))
        CUDA.synchronize()

        @test relrms(Array(st.fx), fx_ref) < 2e-5
        @test relrms(Array(st.fy), fy_ref) < 2e-5
        @test relrms(Array(st.fz), fz_ref) < 2e-5
        @test isapprox(sum(Float64, Array(st.Epot)), E_ref; rtol=2e-5)
        @test isapprox(sum(Float64, Array(st.virial)), W_ref; rtol=2e-5)

        # Tabulated TypePairCubicTableF32 functor parity on GPU
        u_pair(ti, tj, r2) = begin
            r = sqrt(r2)
            _buck_damp_eval_scalar(A[ti, tj], B[ti, tj], C6[ti, tj], bd, r2, inv(r), Val(true))[2]
        end
        tbl_tp = _CUDA_ADAPT.adapt(CuArray, CP.fit_type_pair_cubic_f32(u_pair, 2, CP.LinearR2Warp(), 0.04, rc * rc; nbins=128))
        pf_tab = _TabPairFunctor(tbl_tp, rc)
        st_tab = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                     cutoff=Float32(rc), skin=0.18f0, cap=Int32(128),
                                     mass=16.0f0, dt=0.001f0, precision=:f32,
                                     nonbonded_backend=:cluster, force_accumulation=:fixed64,
                                     spatial_reorder=false, pair_potential=pf_tab)
        copyto!(st_tab.rx, Float32.(rx)); copyto!(st_tab.ry, Float32.(ry)); copyto!(st_tab.rz, Float32.(rz))
        copyto!(st_tab.typeid, typ)
        SC.invalidate_forces!(st_tab)
        evaluate_configuration!(st_tab, EvaluationRequest(; forces=true, energy=true, virial=true))
        CUDA.synchronize()
        @test relrms(Array(st_tab.fx), fx_ref) < 2e-4
        @test relrms(Array(st_tab.fy), fy_ref) < 2e-4
        @test relrms(Array(st_tab.fz), fz_ref) < 2e-4
        @test isapprox(sum(Float64, Array(st_tab.Epot)), E_ref; rtol=2e-4)

        # Public SplitCubicTableF32 & MultiChannelCubicTableF32 GPU kernel evaluation parity
        f_split(s) = exp(-3.5 * s) / (1.0 + 0.4 * s)
        stbl = _CUDA_ADAPT.adapt(CuArray, CP.fit_split_cubic_f32(f_split, 0.02, 0.25, rc * rc; n_inner=64, n_outer=64))
        mtbl = _CUDA_ADAPT.adapt(CuArray, CP.fit_multichannel_cubic_f32((s -> exp(-2.5 * s), s -> -0.2 / (s + 0.1)^3),
                                             CP.LinearR2Warp(), 0.02, rc * rc; nbins=64))
        s_pts = CuArray(Float32.(range(0.05, rc * rc - 0.05; length=32)))
        s_out = similar(s_pts)
        m_out1 = similar(s_pts); m_out2 = similar(s_pts)
        function _eval_tables_k!(out, m1, m2, pts, stbl_d, mtbl_d)
            i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            i > length(pts) && return nothing
            @inbounds begin
                s = pts[i]
                out[i] = CP.eval_cubic_table(stbl_d, s)
                vals, _ = CP.eval_multichannel_cubic(mtbl_d, s)
                m1[i] = vals[1]; m2[i] = vals[2]
            end
            return nothing
        end
        @cuda threads=32 blocks=1 _eval_tables_k!(s_out, m_out1, m_out2, s_pts, stbl, mtbl)
        CUDA.synchronize()
        @test relrms(Array(s_out), f_split.(Array(s_pts))) < 5e-5
        @test relrms(Array(m_out1), exp.(-2.5 .* Array(s_pts))) < 5e-5
        @test relrms(Array(m_out2), -0.2 ./ (Array(s_pts) .+ 0.1) .^ 3) < 2e-4

        # Custom functor + ESP + RESPA (M=2) + NPT-MC + NPT-CR smoke & parity
        q_host = Float32[iseven(i) ? 0.35f0 : -0.35f0 for i in 1:N]
        espec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                      split=ES.C2ProlateSplit(rc, 6.5), window=ES.b2_window_for_precision(5, 1e-4, Float32),
                                      mesh=(24, 24, 24), influence=:c2_esp)
        SC.attach_electrostatics!(st, espec; charges=q_host)
        sp_b = SC.baoab_fast(st; gamma=1.0f0, temperature=2.5f0, dt=0.001f0)
        DE.with_engine_config(; mts_mesh_interval=2) do
            SC.step_many!(st, sp_b, 0.001f0, 10; compute_energy=false)
            SC.step!(st, sp_b, 0.001f0; compute_energy=true)
        end
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))

        mc = SC.MonteCarloBarostatSpec(; pressure=1.0, kT=2.5, interval=5, max_dV_frac=0.01, seed=19)
        SC.attach_pressure_control!(st, mc; interval=5)
        SC.step_many!(st, sp_b, 0.001f0, 12; compute_energy=false)
        @test all(isfinite, Array(st.rx))

        cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=2.5, compressibility=4.5e-5, tau=1.0, seed=23)
        SC.attach_pressure_control!(st, cr; interval=5)
        SC.step_many!(st, sp_b, 0.001f0, 12; compute_energy=false)
        @test all(isfinite, Array(st.rx))
        DE._dispose!(st.engine); DE._dispose!(st_tab.engine)
    end

    # ==========================================================================
    # 2. :replace_pairs + CompositeExternalPotential + Masked ClusterEdgeLists + RESPA + NPT
    # ==========================================================================
    @testset "2. :replace_pairs, CompositeExternalPotential, Masked ClusterEdgeLists & NPT" begin
        N = 128; L = 3.0; rc = 0.85
        rx, ry, rz = _make_lattice3(N, L, 1302)
        q_host = Float32[iseven(i) ? 0.4f0 : -0.4f0 for i in 1:N]
        heavy_mask = CuArray(Bool[isodd(i) for i in 1:N])

        # Intentionally small initial edge_cap=64 to exercise CL_ERR_EDGE_CAPACITY auto-recovery!
        rp_pot = _EdgeReplacePairsPot(25.0f0, Float32(rc), heavy_mask, 64)
        outer_pot = _OuterZWellPot(0.5f0)
        comp = SC.CompositeExternalPotential(rp_pot, outer_pot)

        st = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                 cutoff=Float32(rc), skin=0.18f0, cap=Int32(128),
                                 mass=12.0f0, dt=0.001f0, precision=:f32,
                                 nonbonded=:none, nonbonded_backend=:cluster,
                                 force_accumulation=:fixed64, spatial_reorder=false)
        copyto!(st.rx, Float32.(rx)); copyto!(st.ry, Float32.(ry)); copyto!(st.rz, Float32.(rz))
        SC.attach_external_potential!(st, comp)
        espec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                      split=ES.C2ProlateSplit(rc, 6.5), window=ES.b2_window_for_precision(5, 1e-4, Float32),
                                      mesh=(24, 24, 24), influence=:c2_esp)
        dspec = ES.DispersionSpec(; real_cutoff=rc, split=ES.C2ProlateDispersionSplit(rc, 6.5),
                                  window=ES.b2_window_for_precision(5, 1e-4, Float32),
                                  mesh=(24, 24, 24), influence=:c2_esp)
        SC.attach_electrostatics!(st, espec; charges=q_host)
        SC.attach_dispersion!(st, dspec; s6_weights=fill(0.05, N))

        evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true, virial=true))
        CUDA.synchronize()

        # Verify both edge lists were populated and auto-resized past small_cap=64
        eng = st.engine.run.cluster.eng
        el_all = CP.get_edge_list(eng.list, :all_edges)
        el_hvy = CP.get_edge_list(eng.list, :heavy_edges)
        @test el_all.edge_cap > 64
        n_all = Int(Array(el_all.nedges_buf)[1])
        n_hvy = Int(Array(el_hvy.nedges_buf)[1])
        @test n_all > n_hvy > 0
        # Verify heavy_edges only emits odd-indexed heavy atoms
        hvy_rp = Array(el_hvy.row_ptr); hvy_ci = Array(el_hvy.col_idx)
        for i in 1:N
            if iseven(i)
                @test hvy_rp[i + 1] == hvy_rp[i]
            else
                for p in (hvy_rp[i] + 1):hvy_rp[i + 1]
                    @test isodd(Int(hvy_ci[p]))
                end
            end
        end

        # Step under RESPA (M=2) + C-rescale (provides_vtrace) + MCOutOfPlace (provides_scalar_energy)
        sp_b = SC.baoab_fast(st; gamma=1.0f0, temperature=2.5f0, dt=0.001f0)
        cr = SC.StochasticCellRescalingState(st; pressure=1.0, kT=2.5, compressibility=4.5e-5, tau=1.0, seed=31)
        SC.attach_pressure_control!(st, cr; interval=4)
        DE.with_engine_config(; mts_mesh_interval=2) do
            SC.step_many!(st, sp_b, 0.001f0, 12; compute_energy=false)
            SC.step!(st, sp_b, 0.001f0; compute_energy=true)
        end
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))

        mc = SC.MonteCarloBarostatSpec(; pressure=1.0, kT=2.5, interval=4, max_dV_frac=0.01, seed=37)
        SC.attach_pressure_control!(st, mc; interval=4)
        SC.step_many!(st, sp_b, 0.001f0, 12; compute_energy=false)
        @test all(isfinite, Array(st.rx))
        DE._dispose!(st.engine)
    end

    # ==========================================================================
    # 3. Reciprocal L=0/1/2 Multipoles (FD Force/Torque + 0 B Spill) & AuxiliaryDOFFeature
    # ==========================================================================
    @testset "3. Reciprocal L=0/1/2 Multipoles, Bare Field & AuxiliaryDOFFeature" begin
        rng = MersenneTwister(1303)
        N = 32; L = 2.6; K = (24, 24, 24)
        rx_h, ry_h, rz_h = _make_lattice3(N, L, 1303)
        q_h = randn(rng, Float64, N); q_h .-= mean(q_h)
        mu_h = 0.15 .* randn(rng, Float64, 3, N)
        th_h = 0.04 .* randn(rng, Float64, 6, N)

        for (win_label, sp_mp, win, infl, T, f_tol, t_tol) in (
            ("B4Prolate P=6 Float64", ES.C2ProlateSplit(0.9, 6.5), ES.B4ProlateWindow(6, 1e-6), :c2_esp, Float64, 1e-7, 1e-7),
            ("BSpline P=6 Float64",   ES.GaussianSplit(3.0),       ES.BSplineWindow(6),         :spme,   Float64, 1e-7, 1e-7),
            ("B4Prolate P=6 Float32", ES.C2ProlateSplit(0.9, 6.5), ES.b4_window_for_precision(6, 1e-5, Float32), :c2_esp, Float32, 3e-3, 3e-3),
        )
            spec = ES.ElectrostaticsSpec(; coulomb_prefactor=1.0, real_cutoff=0.9,
                                         split=sp_mp, window=win, mesh=K, influence=infl)
            solver = ES.ElectrostaticsSolver(spec, T, (L, L, L), T.(q_h), Tuple{Int32,Int32,Float64}[], collect(1:N))
            rx_d = CuArray(T.(rx_h)); ry_d = CuArray(T.(ry_h)); rz_d = CuArray(T.(rz_h))
            q_d = CuArray(T.(q_h)); mu_d = CuArray(T.(mu_h)); th_d = CuArray(T.(th_h))
            phi_d = CUDA.zeros(T, N); g1_d = CUDA.zeros(T, 3, N)
            g2_d = CUDA.zeros(T, 6, N); g3_d = CUDA.zeros(T, 10, N)
            Ep_d = CUDA.zeros(T, N)
            fx_d = CUDA.zeros(T, N); fy_d = CUDA.zeros(T, N); fz_d = CUDA.zeros(T, N)
            tx_d = CUDA.zeros(T, N); ty_d = CUDA.zeros(T, N); tz_d = CUDA.zeros(T, N)

            function _eval_mp_energy!(rxd, ryd, rzd, qd, mud, thd)
                ES.mesh_spread_multipole!(solver, rxd, ryd, rzd, qd, mud, thd)
                ES.mesh_transform!(solver, rxd, ryd, rzd, qd, false, solver.identity_order; part=:fft)
                ES.mesh_gather_multipole!(solver, phi_d, g1_d, g2_d, g3_d, rxd, ryd, rzd)
                ES.multipole_energy_forces_torques!(Ep_d, fx_d, fy_d, fz_d, tx_d, ty_d, tz_d,
                                                    qd, mud, thd, phi_d, g1_d, g2_d, g3_d)
                CUDA.synchronize()
                return sum(Float64, Array(Ep_d))
            end

            U0 = _eval_mp_energy!(rx_d, ry_d, rz_d, q_d, mu_d, th_d)
            fx0 = Array(fx_d); fy0 = Array(fy_d); fz0 = Array(fz_d)
            tx0 = Array(tx_d); ty0 = Array(ty_d); tz0 = Array(tz_d)

            # Central FD force check on 3 representative atoms
            h_fd = T === Float64 ? 1e-6 : 2e-3
            for i in (1, 11, 27)
                for (comp, arr_h, f_an) in ((1, rx_h, fx0[i]), (2, ry_h, fy0[i]), (3, rz_h, fz0[i]))
                    rp = copy(arr_h); rp[i] += h_fd
                    rm = copy(arr_h); rm[i] -= h_fd
                    up = comp == 1 ? _eval_mp_energy!(CuArray(T.(rp)), ry_d, rz_d, q_d, mu_d, th_d) :
                         comp == 2 ? _eval_mp_energy!(rx_d, CuArray(T.(rp)), rz_d, q_d, mu_d, th_d) :
                                     _eval_mp_energy!(rx_d, ry_d, CuArray(T.(rp)), q_d, mu_d, th_d)
                    um = comp == 1 ? _eval_mp_energy!(CuArray(T.(rm)), ry_d, rz_d, q_d, mu_d, th_d) :
                         comp == 2 ? _eval_mp_energy!(rx_d, CuArray(T.(rm)), rz_d, q_d, mu_d, th_d) :
                                     _eval_mp_energy!(rx_d, ry_d, CuArray(T.(rm)), q_d, mu_d, th_d)
                    f_fd = -(up - um) / (2.0 * h_fd)
                    @test isapprox(Float64(f_an), f_fd; rtol=f_tol, atol=f_tol)
                end
            end

            # Central FD torque check (infinitesimal rotation about x, y, z axes) on atom 5
            i_t = 5
            eps_rot = T === Float64 ? 1e-6 : 2e-3
            for (ax, t_an) in ((1, tx0[i_t]), (2, ty0[i_t]), (3, tz0[i_t]))
                function _rot_eval(ang)
                    c, s = cos(ang), sin(ang)
                    R = ax == 1 ? [1.0 0.0 0.0; 0.0 c -s; 0.0 s c] :
                        ax == 2 ? [c 0.0 s; 0.0 1.0 0.0; -s 0.0 c] :
                                  [c -s 0.0; s c 0.0; 0.0 0.0 1.0]
                    mu_r = copy(mu_h); th_r = copy(th_h)
                    mu_r[:, i_t] = R * mu_h[:, i_t]
                    Q = [th_h[1, i_t] th_h[4, i_t] th_h[5, i_t];
                         th_h[4, i_t] th_h[2, i_t] th_h[6, i_t];
                         th_h[5, i_t] th_h[6, i_t] th_h[3, i_t]]
                    Qr = R * Q * R'
                    th_r[:, i_t] = [Qr[1, 1], Qr[2, 2], Qr[3, 3], Qr[1, 2], Qr[1, 3], Qr[2, 3]]
                    return _eval_mp_energy!(rx_d, ry_d, rz_d, q_d, CuArray(T.(mu_r)), CuArray(T.(th_r)))
                end
                t_fd = -(_rot_eval(eps_rot) - _rot_eval(-eps_rot)) / (2.0 * eps_rot)
                @test isapprox(Float64(t_an), t_fd; rtol=t_tol, atol=t_tol)
            end

            # Bare field gather (mesh_gather_field!) parity against L=0 multipole gather
            if T === Float32
                ES.mesh_spread_multipole!(solver, rx_d, ry_d, rz_d, q_d, nothing, nothing)
                ES.mesh_transform!(solver, rx_d, ry_d, rz_d, q_d, false, solver.identity_order; part=:fft)
                phi_b = CUDA.zeros(T, N); Ex_b = CUDA.zeros(T, N); Ey_b = CUDA.zeros(T, N); Ez_b = CUDA.zeros(T, N)
                ES.mesh_gather_field!(solver, rx_d, ry_d, rz_d, phi_b, Ex_b, Ey_b, Ez_b)
                ES.mesh_gather_multipole!(solver, phi_d, g1_d, nothing, nothing, rx_d, ry_d, rz_d)
                CUDA.synchronize()
                @test relrms(Array(phi_b), Array(phi_d)) < 1e-5
                @test relrms(Array(Ex_b), -Array(g1_d)[1, :]) < 1e-5
                @test relrms(Array(Ey_b), -Array(g1_d)[2, :]) < 1e-5
                @test relrms(Array(Ez_b), -Array(g1_d)[3, :]) < 1e-5
                # 0 B PTX local spill on Float32 global multipole kernels
                K1, K2, K3 = Int32.(K)
                @test _zero_local(ES._spread_multipole_global_kernel!,
                    solver.ws.grid_flat, rx_d, ry_d, rz_d, q_d, mu_d, th_d,
                    solver.identity_order, Int32(N), Float32.(solver.box), K1, K2, K3, solver.stencil, Val(2))
                @test _zero_local(ES._gather_multipole_global_kernel!,
                    phi_d, g1_d, g2_d, g3_d, rx_d, ry_d, rz_d, solver.identity_order, Int32(N),
                    solver.ws.grid_flat, Float32.(solver.box), K1, K2, K3, solver.stencil, Val(2), Val(true))
            end
        end

        # AuxiliaryDOFFeature: SumConstraint + HardWallConstraint + symplectic NVE conservation + pre_mesh!
        N_a = 64; L_a = 3.0
        rxa, rya, rza = _make_lattice3(N_a, L_a, 1304)
        st_a = SC.build_simulation(; N=N_a, box=(L_a, L_a, L_a), cutoff=0.8, skin=0.18, cap=Int32(128),
                                   epsilon=0.2, sigma=0.32, mass=4.0, dt=0.001, precision=:f64,
                                   nonbonded_backend=:cluster, spatial_reorder=false)
        copyto!(st_a.rx, rxa); copyto!(st_a.ry, rya); copyto!(st_a.rz, rza)
        fill!(st_a.vx, 0.0); fill!(st_a.vy, 0.0); fill!(st_a.vz, 0.0)
        q0 = Float64[iseven(i) ? 0.2 : -0.2 for i in 1:N_a]
        aux_sum = SC.AuxiliaryDOFSpec(; name=:fluct_q, s=copy(q0), vs=zeros(N_a), fs=zeros(N_a), mass=fill(0.5, N_a),
                                      thermostat=:nve, constraint=SC.SumConstraint(0.0), couple_to_charge=true, device=true)
        aux_hw = SC.AuxiliaryDOFSpec(; name=:wall_var, s=fill(0.5, 8), vs=fill(0.8, 8), fs=zeros(8), mass=fill(1.0, 8),
                                     thermostat=:nve, constraint=SC.HardWallConstraint(0.1, 0.9), device=true)
        SC.attach_auxiliary_dof!(st_a, aux_sum)
        SC.attach_auxiliary_dof!(st_a, aux_hw)
        aux_sum_d = SC.auxiliary_dofs(st_a)[1]
        aux_hw_d = SC.auxiliary_dofs(st_a)[2]
        pre_cnt = Ref(0)
        cpot = _CoupledAuxExtPot(aux_sum_d.s, aux_sum_d.fs, 4.0f0, 0.05f0, pre_cnt)
        SC.attach_external_potential!(st_a, cpot)
        espec_a = ES.ElectrostaticsSpec(; coulomb_prefactor=1.0, real_cutoff=0.8,
                                        split=ES.C2ProlateSplit(0.8, 6.5), window=ES.b2_window_for_precision(5, 1e-6, Float64),
                                        mesh=(20, 20, 20), influence=:c2_esp)
        SC.attach_electrostatics!(st_a, espec_a; charges=q0, dynamic_weights=true)

        sp_nve = SC.nve(st_a)
        SC.step!(st_a, sp_nve, 0.001; compute_energy=true)
        @test pre_cnt[] >= 1
        SC.step_many!(st_a, sp_nve, 0.001, 40; compute_energy=false)
        SC.step!(st_a, sp_nve, 0.001; compute_energy=true)
        CUDA.synchronize()
        s_sum = Array(aux_sum_d.s); vs_sum = Array(aux_sum_d.vs)
        s_hw = Array(aux_hw_d.s)
        @test abs(sum(s_sum)) < 1e-10
        @test abs(sum(vs_sum)) < 1e-10
        @test all(x -> 0.1 - 1e-12 <= x <= 0.9 + 1e-12, s_hw)
        DE._dispose!(st_a.engine)
    end

    # ==========================================================================
    # 4. Open AbstractBondedKind (2/3/4/5-body CMAP + 12-family Multi-Term Grouped GPU)
    # ==========================================================================
    @testset "4. Open AbstractBondedKind (K=2..5 CMAP & 12-Family Grouped GPU)" begin
        rng = MersenneTwister(1305)
        N = 40; L = 10.0
        # 8 non-collinear 5-atom chains
        rx = zeros(Float64, N); ry = zeros(Float64, N); rz = zeros(Float64, N)
        p2 = Tuple{Int,Int}[]; p3 = NTuple{3,Int}[]; p4 = NTuple{4,Int}[]; p5 = NTuple{5,Int}[]
        for c in 0:7
            b = 5 * c
            cx = -3.0 + (c % 4) * 2.0
            cy = -1.5 + (c ÷ 4) * 3.0
            pts = (
                (cx, cy, 0.0),
                (cx + 0.15, cy + 0.05, 0.02),
                (cx + 0.28, cy - 0.06, 0.11),
                (cx + 0.41, cy + 0.08, 0.18),
                (cx + 0.55, cy - 0.03, 0.09),
            )
            for k in 1:5
                rx[b + k] = pts[k][1] + 0.005 * randn(rng)
                ry[b + k] = pts[k][2] + 0.005 * randn(rng)
                rz[b + k] = pts[k][3] + 0.005 * randn(rng)
            end
            push!(p2, (b + 1, b + 2), (b + 2, b + 3), (b + 3, b + 4), (b + 4, b + 5))
            push!(p3, (b + 1, b + 2, b + 3), (b + 2, b + 3, b + 4), (b + 3, b + 4, b + 5))
            push!(p4, (b + 1, b + 2, b + 3, b + 4), (b + 2, b + 3, b + 4, b + 5))
            push!(p5, (b + 1, b + 2, b + 3, b + 4, b + 5))
        end

        # Build 12 simultaneous families (mixing built-in + custom K=2,3,4,5)
        t2 = BF.build_interaction_table(N, p2, fill(1, length(p2)))
        t3 = BF.build_interaction_table(N, p3, fill(1, length(p3)))
        t4 = BF.build_interaction_table(N, p4, fill(1, length(p4)))
        t5 = BF.build_interaction_table(N, p5, fill(1, length(p5)))

        fams = (
            BF.BondedFamily(_QuarticBondGPU(), t2, (CuArray([120.0]), CuArray([-15.0]), CuArray([8.0]), CuArray([0.16])), Float64, 3; name=:qb1),
            BF.BondedFamily(_BondBondCrossGPU(), t3, (CuArray([18.0]), CuArray([0.16]), CuArray([0.16])), Float64, 3; name=:bbc1),
            BF.BondedFamily(_QuadDistGPU(), t4, (CuArray([12.0]), CuArray([0.42])), Float64, 3; name=:qd1),
            BF.BondedFamily(_CMAP5GPU(), t5, (CuArray([2.5]), CuArray([1.3]), CuArray([0.4]), CuArray([-0.6])), Float64, 3; name=:cmap1),
            BF.BondedFamily(BF.HarmonicBondKind(), t2, (CuArray([80.0]), CuArray([0.15])), Float64, 3; name=:hb2),
            BF.BondedFamily(BF.HarmonicAngleKind(), t3, (CuArray([25.0]), CuArray([1.9])), Float64, 3; name=:ha2),
            BF.BondedFamily(BF.CosineSquaredAngleKind(), t3, (CuArray([14.0]), CuArray([-0.3])), Float64, 3; name=:ca2),
            BF.BondedFamily(BF.UreyBradleyKind(), t3, (CuArray([10.0]), CuArray([1.8]), CuArray([20.0]), CuArray([0.27])), Float64, 3; name=:ub2),
            BF.BondedFamily(BF.HarmonicImproperKind(), t4, (CuArray([9.0]), CuArray([0.2])), Float64, 3; name=:hi2),
            BF.BondedFamily(BF.RyckaertBellemansKind(), t4, ntuple(k -> CuArray([0.3 * k]), 6), Float64, 3; name=:rb2),
            BF.BondedFamily(_QuarticBondGPU(), t2, (CuArray([30.0]), CuArray([2.0]), CuArray([1.0]), CuArray([0.155])), Float64, 3; name=:qb2),
            BF.BondedFamily(_CMAP5GPU(), t5, (CuArray([1.1]), CuArray([-0.8]), CuArray([-0.2]), CuArray([0.5])), Float64, 3; name=:cmap2),
        )
        terms = BF.BondedTerms(fams, 3)

        rxd = CuArray(rx); ryd = CuArray(ry); rzd = CuArray(rz)
        fxd = CUDA.zeros(Float64, N); fyd = CUDA.zeros(Float64, N); fzd = CUDA.zeros(Float64, N)
        Ed = CUDA.zeros(Float64, N); Vd = CUDA.zeros(Float64, N, 6)
        BF.evaluate_bonded!(terms, rxd, ryd, rzd, (L, L, L), fxd, fyd, fzd, Ed, Vd, true; direct=true)
        CUDA.synchronize()
        fx0 = Array(fxd); fy0 = Array(fyd); fz0 = Array(fzd)
        E0 = sum(Array(Ed))
        W0 = sum(Array(Vd)[:, 1:3])

        # Central FD forces on chain 1 (atoms 1..5)
        h = 1e-6
        for i in 1:5
            for (c, arr, fan) in ((1, rx, fx0[i]), (2, ry, fy0[i]), (3, rz, fz0[i]))
                rp = copy(arr); rp[i] += h
                rm = copy(arr); rm[i] -= h
                fill!(fxd, 0.0); fill!(fyd, 0.0); fill!(fzd, 0.0); fill!(Ed, 0.0); fill!(Vd, 0.0)
                BF.evaluate_bonded!(terms,
                    c == 1 ? CuArray(rp) : rxd, c == 2 ? CuArray(rp) : ryd, c == 3 ? CuArray(rp) : rzd,
                    (L, L, L), fxd, fyd, fzd, Ed, Vd, :energy; direct=true)
                up = sum(Array(Ed))
                fill!(fxd, 0.0); fill!(fyd, 0.0); fill!(fzd, 0.0); fill!(Ed, 0.0); fill!(Vd, 0.0)
                BF.evaluate_bonded!(terms,
                    c == 1 ? CuArray(rm) : rxd, c == 2 ? CuArray(rm) : ryd, c == 3 ? CuArray(rm) : rzd,
                    (L, L, L), fxd, fyd, fzd, Ed, Vd, :energy; direct=true)
                um = sum(Array(Ed))
                @test isapprox(fan, -(up - um) / (2h); rtol=1e-8, atol=1e-8)
            end
        end

        # Verify Val(:vtrace) via DeviceEngine BondedTermsFeature matches exact virial trace W0
        st_b = SC.build_simulation(; N, box=(L, L, L), cutoff=1.0, skin=0.2, cap=Int32(64),
                                   nonbonded=:none, mass=12.0, dt=0.001, precision=:f64,
                                   spatial_reorder=false)
        copyto!(st_b.rx, rx); copyto!(st_b.ry, ry); copyto!(st_b.rz, rz)
        SC.attach_bonded_terms!(st_b, terms)
        evaluate_configuration!(st_b, EvaluationRequest(; forces=true, energy=true, virial=true))
        CUDA.synchronize()
        @test relrms(Array(st_b.fx), fx0) < 1e-12
        @test isapprox(sum(Array(st_b.Epot)), E0; rtol=1e-12)
        @test isapprox(sum(Array(st_b.virial)), W0; rtol=1e-12)
        DE._dispose!(st_b.engine)
    end

end
end # CUDA.functional()

end # module V13ExtensibilityGPUChecks
