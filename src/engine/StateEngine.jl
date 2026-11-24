# Included in ParticleDynamics.DeviceEngine. Public SimulationState integration
# and force evaluation replay captured CUDA graphs over the state's own arrays.

"""Per-case settings measured for Argon at
N = 1e4/1e5/1e6 and number density 0.05/0.3/0.8 (LJ, rc = 2.5σ). Classes in
between are provisional: the rule is validated only at the measured points."""
const ENGINE_SETTINGS = Dict(
    # (size class, density class) => (builder lanes, force lanes, skin, fused, cell_sub)
    (1,1)=>(8,8,1.00,true,1), (1,2)=>(8,8,0.70,true,1), (1,3)=>(8,8,0.35,true,1), (1,4)=>(16,8,0.35,true,2),
    (2,1)=>(1,2,0.55,true,1), (2,2)=>(1,4,0.35,false,1),(2,3)=>(8,2,0.35,true,1), (2,4)=>(8,2,0.35,true,1),
    (3,1)=>(1,1,0.55,true,1), (3,2)=>(1,2,0.45,true,1), (3,3)=>(8,2,0.45,false,1),(3,4)=>(8,2,0.45,false,1))

# Classes use expected neighbors per atom, ρ·4π/3·rc³, so the LJ (rc = 2.5)
# measurements carry over to other cutoffs: the measured densities 0.05/0.3/0.8
# give 3.3/19.6/52.4 neighbors; class borders at density 0.15/0.55 give 9.8/36.0.
# Class 4 (≥ 72 neighbors, the geometric mean of Argon 10k's 55 and molten NaCl 10.6k's 101):
# long rows, where 16 builder lanes and cells of half the list radius (fewer candidates per
# row) shorten the rebuild. Rows are bitwise identical across builder lanes;
# cell_sub changes the visit order (forces at summation noise). Measured at N ≈ 1e4 only:
# larger sizes keep the class-3 settings.
# Skin scales with rc/2.5 (provisional for non-LJ potentials until timed).
# Spread visit order of ELL and ClusterBackend mesh runs: particle t → ((t−1)·S mod N) + 1 with S coprime to N
# near N/φ, for grids that stay in L2 (≤ SPREAD_STRIDE_BYTES); identity otherwise or with
# SPREAD_STRIDE[] = false. Sorted storage puts the particles of one warp and block next to each
# other, so their atomics contend for the same nodes; on a grid larger than L2 the strided order
# loses the locality instead (salt, ms/step: ESP 24³ at 10k 0.1169 → 0.1117, ESP 48³ at 97k
# 0.635 → 0.609, PME 144³ (12 MB) at 97k 0.737 → 0.909, PME 64³ at 10k unchanged).
const SPREAD_STRIDE=Ref(true)
const SPREAD_STRIDE_BYTES=2^21
function _spread_order(N,grid_bytes=0)
    SPREAD_STRIDE[] && N>2 && grid_bytes<=SPREAD_STRIDE_BYTES || return Int32.(1:N)
    S=round(Int,N/1.618033988749895)
    while gcd(S,N)!=1; S+=1; end
    return Int32[mod((t-1)*S,N)+1 for t in 1:N]
end

# Benchmark override of the policy skin (NaN: the table's). Tuning aid, not an API.
const ENGINE_SKIN=Ref(NaN)
# Device cell grid: cells of width rlist/cell_sub (when the box holds 2·cell_sub+1 per dimension).
# Benchmark override of the policy's cell_sub (0: the table's). Tuning aid, not an API.
const CELL_SUB=Ref(0)
# Neighbor-list diagnostics (candidate and accepted-pair counts, build causes) of state engines:
# off by default — they feed only `NL.device_neighbor_diagnostics` and cost an extra ballot per
# candidate chunk plus statistics kernels (salt 10k: 176 → 144 µs per build).
const ENGINE_DIAGNOSTICS=Ref(false)

function engine_settings(N::Integer,density::Real;cutoff::Real=2.5,dims::Integer=3)
    # 2D: area density, disc of radius rc (provisional: classes measured in 3D)
    neighbors=dims==3 ? density*4pi/3*cutoff^3 : density*pi*cutoff^2
    size_class=N<=30_000 ? 1 : N<=300_000 ? 2 : 3
    density_class=neighbors<9.8 ? 1 : neighbors<36.0 ? 2 : neighbors<72.0 ? 3 : 4
    b,f,s,u,c=ENGINE_SETTINGS[(size_class,density_class)]
    dims==2 && (b=1; u=false; c=1) # cooperative builder, fusion and finer cells are 3D-only
    return (;build_lanes=b,force_lanes=f,skin=s*cutoff/2.5,fused=u,cell_sub=c)
end

# Charged states on the dense list (15 Oct 2026): charges, a mesh solver without Coulomb
# exceptions or bonded exclusions (excluded pairs need reciprocal-space subtraction on the
# cluster backend), 3D.
_ell_charged_ok(st)=st.electrostatics!==nothing && st.charge!==nothing && st.rz!==nothing &&
    length(st.electrostatics.exj)==0 && isempty(st.electrostatics.lj_exceptions) && isempty(st.lj_exceptions) &&
    !(st.bonds!==nothing && st.exclude_bonded)

"""Device pair model, its coefficient arrays and the neighbor-list cutoff
(largest pair cutoff) for the state's nonbonded description."""
function pair_model(st::SC.SimulationState{T}) where {T}
    m,data,rc=_lj_pair_model(st)
    s=st.electrostatics
    (s===nothing || st.nonbonded_backend===:cluster) && return m,data,rc
    coul=ClusterPairs.coulomb_polynomial(s.spec.split,Float64(s.C);T=T,cutoff=s.spec.real_cutoff,eshift=Float64(s.eshift))
    return ChargedPairs(m,coul,T(0.5*Float64(s.C)*Float64(s.selfc))),(data...,st.charge),max(rc,Float64(s.spec.real_cutoff))
end

function _lj_pair_model(st::SC.SimulationState{T}) where {T}
    lj=st.pair_lj
    # No pair term: the list only serves features; keep its radius within a quarter of the box
    # (ideal gases under a barostat shrink below the nominal cutoff).
    st.nb_kind==SC.NB_KIND_NONE && return NoPairs(),(),
        min(Float64(st.nbh isa NL.NeighborMatrix ? st.nbh.cutoff : lj.rcut),minimum(Float64.(_box(st)))/4)
    if st.nb_kind==SC.NB_KIND_SOFTREP
        sr=st.softrep
        return UniformSoftRepulsive(sr.ϵ,sr.σ),(),Float64(sr.σ)
    end
    wca=st.nb_kind==SC.NB_KIND_WCA
    mod=st.vdw_modifier
    shift=SC._lj_shifted(st)   # potential-shift modifier (LJ only)
    switched=!wca && mod in (:force_switch,:potential_switch)
    rsw=T(st.vdw_switch_distance)
    if st.sigma_pair!==nothing
        if switched
            mode=mod===:force_switch ? 1 : 2
            return PairMatrixSwitchedLJ{T,mode}(rsw,rsw*rsw),(st.typeid,st.sigma_pair,st.epsilon_pair,st.rcut_pair),
                Float64(maximum(st.rcut_pair))
        end
        return (wca ? PairMatrixWCA() : PairMatrixLJ{shift}()),(st.typeid,st.sigma_pair,st.epsilon_pair,st.rcut_pair),
            Float64(maximum(st.rcut_pair))
    elseif st.sigma_particle!==nothing
        switched && throw(ArgumentError("vdw_modifier=:$(mod) does not support per-particle mixed sigma LJ on the :ell backend."))
        return (wca ? MixedSigmaWCA{T}(lj.ϵ,st.rcut_factor) :
                MixedSigmaLJ{T}(lj.ϵ,st.rcut_factor,shift ? lj_cutoff_energy(one(T),lj.ϵ,st.rcut_factor) : zero(T))),
            (st.sigma_particle,),Float64(st.rcut_factor)*Float64(maximum(st.sigma_particle))
    elseif wca
        m=UniformWCA(lj.ϵ,lj.σ)
        return m,(),max(Float64(lj.rcut),sqrt(Float64(m.rc2)))
    elseif switched
        return UniformSwitchedLJ(T,lj.ϵ,lj.σ,rsw,lj.rcut,mod),(),Float64(lj.rcut)
    end
    return UniformLJ{T}(lj.ϵ,lj.σ,lj.rcut^2,shift ? lj_cutoff_energy(lj.σ,lj.ϵ,lj.rcut) : zero(T)),(),Float64(lj.rcut)
end

"""Configurations the device engine runs: 2D/3D, every integrator family,
on the dense ELL list with LJ or WCA (uniform, mixed σ or pair-matrix
coefficients) or uniform soft repulsion; unwrapped coordinates,
per-particle masses, freezing, collision counting, legacy
harmonic/FENE bonds, typed bonded families and bonded exclusions, sorted or not;
external force providers with a split graph per step (see
`external_supported`); the cluster-pair backend with or without electrostatics (see `cluster_supported`); small boxes with all-pairs rows; states with typed
stencil lists, whose per-type cutoffs the pair models apply on one list of the
largest radius."""
function engine_supported(st::SC.SimulationState,spec)
    # lattice dispersion runs on the cluster-pair backend only
    (st.dispersion===nothing || st.nonbonded_backend===:cluster) || return false
    spec isa SC.NVESpec || langevin_supported(st,spec) || csvr_supported(st,spec) || nhc_supported(st,spec) ||
        brownian_supported(st,spec) || return false
    _pressure_control_reason(st,spec)===nothing || return false   # device pressure control
    st.external_potential===nothing || return external_supported(st)
    st.nonbonded_backend===:cluster && return cluster_supported(st,spec)
    kind_ok=st.nb_kind in (SC.NB_KIND_LJ,SC.NB_KIND_WCA,SC.NB_KIND_NONE) ||
        (st.nb_kind==SC.NB_KIND_SOFTREP && st.softrep!==nothing && st.sigma_pair===nothing && st.sigma_particle===nothing)
    pairs_ok=st.sigma_pair===nothing || (st.epsilon_pair!==nothing && st.rcut_pair!==nothing)
    return (st.rz!==nothing ? st.box3!==nothing : st.box2!==nothing) && kind_ok && pairs_ok &&
        st.nonbonded_backend===:ell && st.nbh isa Union{NL.NeighborMatrix,NL.AllPairsNeighborMatrix,NL.StencilNeighborMatrix} &&
        bonded_supported(st) &&
        (st.electrostatics===nothing || _ell_charged_ok(st)) && st.external_potential===nothing &&
        _rigid_ok(st,spec) && st.cluster===nothing &&
        _list_feasible(st)
end

"""Why the device engine does not take `st` with `spec` (`nothing`: it does). Every
public step runs on the engine (no staged fallback), so these become errors."""
function engine_unsupported_reason(st::SC.SimulationState,spec)
    r=_integrator_reason(st,spec); r===nothing || return r
    r=_pressure_control_reason(st,spec); r===nothing || return r
    if st.external_potential!==nothing
        external_supported(st) && return nothing
        return "external force providers need an unsorted state without bonds, electrostatics, dispersion, " *
            "rigid water, constraint clusters or the cluster backend; collision counting with a provider needs the cell-list backend"
    end
    (st.dispersion===nothing || st.nonbonded_backend===:cluster) ||
        return "long-range dispersion runs on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
    if st.nonbonded_backend===:cluster
        cluster_supported(st,spec) && return nothing
        try SC._cluster_supported(st) catch err; return sprint(showerror,err) end
        bonded_supported(st) || return _bonded_reason(st)
        _rigid_ok(st,spec) || return _rigid_reason()
        return "this cluster-pair configuration (charges without a solver?) is not supported"
    end
    (st.rz!==nothing ? st.box3!==nothing : st.box2!==nothing) || return "the state has no periodic box"
    st.nb_kind==SC.NB_KIND_SOFTREP && (st.sigma_pair!==nothing || st.sigma_particle!==nothing) &&
        return "soft repulsion supports uniform parameters only (no pair matrices or per-particle σ)"
    st.sigma_pair===nothing || (st.epsilon_pair!==nothing && st.rcut_pair!==nothing) ||
        return "pair-matrix coefficients need sigma_pair, epsilon_pair and rcut_pair"
    (st.electrostatics===nothing || _ell_charged_ok(st)) ||
        return (st.bonds!==nothing && st.exclude_bonded) ?
            "long-range electrostatics with excluded bonds run on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))" :
            "long-range electrostatics with pair exceptions run on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
    isempty(st.lj_exceptions) ||
        return "per-pair LJ exceptions run on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
    st.nbh isa Union{NL.NeighborMatrix,NL.AllPairsNeighborMatrix,NL.StencilNeighborMatrix} ||
        return "unknown neighbor container $(typeof(st.nbh))"
    bonded_supported(st) || return _bonded_reason(st)
    _rigid_ok(st,spec) || return _rigid_reason()
    _list_feasible(st) || return "the pair cutoff exceeds half the box (no periodic image is unique)"
    return engine_supported(st,spec) ? nothing : "unsupported configuration"
end
_bonded_reason(st)="bonded terms: legacy harmonic or FENE bonds and typed BondedTerms are supported; got $(typeof(st.bonding))"
function _integrator_reason(st,spec)
    spec isa SC.NVESpec && return nothing
    if spec isa LangevinSpec || spec isa BrownianFamily
        p=spec.params
        (p.corr_time===nothing || p.ou!==nothing) || return "coloured noise needs the OU workspace (set_ou_spectrum!)"
        length(p.gamma)==length(st.rx)==length(p.noise_scale) || return "the integrator was built for another particle count"
        spec isa LangevinSpec && p.mass!=st.mass && return "the integrator's mass differs from the state's"
        _friction_ok(spec,p.gamma) || return spec isa SC.VVSpec ? "friction must be nonnegative for every particle" :
            "friction must be positive for every particle"
        return nothing
    elseif spec isa SC.CSVRSpec
        p=spec.params; B=length(p.target_temperature)
        B<=CSVR_MAX_BATHS || return "at most $(CSVR_MAX_BATHS) CSVR baths"
        csvr_supported(st,spec) && return nothing
        return "CSVR needs positive targets and τ per bath and the state's mass"
    elseif spec isa SC.NHCSpec
        p=spec.params; B=length(p.target_temperature)
        B<=CSVR_MAX_BATHS || return "at most $(CSVR_MAX_BATHS) Nosé–Hoover baths"
        p.mass==st.mass || return "the integrator's mass differs from the state's"
        try SC.validate_integrator_inputs!(spec,st,st.dt) catch err; return sprint(showerror,err) end
        nhc_supported(st,spec) && return nothing
        return "unsupported Nosé–Hoover propagator $(p.propagator)"
    end
    return "integrator $(nameof(typeof(spec))) is not available"
end

"""Why the device pressure control cannot run on `st` with `spec` (`nothing`: it can)."""
_is_mc_barostat(pc) = pc !== nothing && pc.control isa SC.MonteCarloBarostatSpec

function _pressure_control_reason(st,spec)
    st.pressure_control===nothing && return nothing
    st.external_potential===nothing || return "device pressure control does not support external force providers"
    st.coll_enabled && return "device pressure control does not support collision counting"
    st.freeze_mode==SC.FREEZE_NONE || return "device pressure control requires all particles mobile (no freeze controls)"
    if _is_mc_barostat(st.pressure_control)
        (st.rz!==nothing && st.box3!==nothing) || return "device Monte Carlo barostat requires a 3D periodic system"
        return nothing
    end
    if st.nonbonded_backend!==:cluster   # ELL (device pressure control on the dense list): 3D pair potentials without topology
        (st.rz!==nothing && st.box3!==nothing) || return "device pressure control on the dense list is 3D"
        (st.bonds===nothing && st.bonded===nothing && (st.electrostatics===nothing || _ell_charged_ok(st)) &&
         st.rigid_water===nothing && st.constraint_clusters===nothing) ||
            return "device pressure control with bonds, electrostatics or rigid water runs on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
        if (st.sigma_pair===nothing || (st.epsilon_pair!==nothing && st.rcut_pair!==nothing)) &&
           !(st.nb_kind==SC.NB_KIND_SOFTREP && st.softrep===nothing)
            first(_ell_list_mode(st)) &&
                return "device pressure control needs a cell grid (the box is too small for the list radius)"
        end
    end
    spec isa Union{SC.NVESpec,SC.CSVRSpec,SC.NHCSpec,SC.VVSpec,SC.BAOABSpec,SC.GSMSpec} ||
        return "device pressure control supports NVE, CSVR, Nosé–Hoover and the Langevin (BAOAB/GSM/VV) integrators"
    return nothing
end

"""cluster-pair states (`set_nonbonded_backend!(st, :cluster)`): 3D, LJ (uniform or
pair table) or no vdW term, with or without an electrostatics solver; the staged
backend's own restrictions (no mixed σ, no bonded vdW exclusions, no collisions)
plus no rigid water and no external provider. Euler–Heun runs two cluster
evaluations per step."""
function cluster_supported(st::SC.SimulationState,spec)
    st.rz!==nothing && st.box3!==nothing || return false
    _pressure_control_reason(st,spec)===nothing || return false
    (try SC._cluster_supported(st); true catch; false end) || return false
    return bonded_supported(st) && _rigid_ok(st,spec) && st.external_potential===nothing &&
        (st.electrostatics===nothing || st.charge!==nothing)
end

# Holonomic constraints (rigid water and constraint clusters) support NVE, CSVR, BAOAB (LangevinMiddle),
# and NHC once `NHCData` carries `cdof`.
_nhc_rigid_ok()=hasfield(NHCData,:cdof)
_rigid_ok(st,spec)=(st.rigid_water===nothing && st.constraint_clusters===nothing) ||
    spec isa Union{SC.NVESpec,SC.CSVRSpec,SC.BAOABSpec} ||
    (_nhc_rigid_ok() && spec isa SC.NHCSpec)
_rigid_reason()=_nhc_rigid_ok() ?
    "holonomic constraints (rigid water / constraint clusters) run with NVE, CSVR, NHC or BAOAB" :
    "holonomic constraints (rigid water / constraint clusters) run with NVE, CSVR or BAOAB"

const LangevinSpec=Union{SC.BAOABSpec,SC.GSMSpec,SC.BAOASpec,SC.VVSpec}

"""BAOAB/GSM with white noise (no OU/coloured noise), positive friction and
the state's uniform mass. Per-particle γ and temperature are supported."""
function langevin_supported(st::SC.SimulationState,spec)
    spec isa LangevinSpec || return false
    p=spec.params
    return (p.corr_time===nothing || p.ou!==nothing) && length(p.gamma)==length(st.rx)==length(p.noise_scale) &&
        p.mass==st.mass && _friction_ok(spec,p.gamma)
end
# Velocity Verlet (GJF) is well defined without friction (γ = 0: plain velocity Verlet);
# BAOAB, BAOA and GSM need γ > 0 (their staged validation says so).
_friction_ok(spec,gamma)=spec isa SC.VVSpec ? minimum(gamma)>=0 : minimum(gamma)>0

"""CSVR with up to $(CSVR_MAX_BATHS) baths, positive targets and τ, the state's uniform mass."""
function csvr_supported(st::SC.SimulationState,spec)
    spec isa SC.CSVRSpec || return false
    p=spec.params; B=length(p.target_temperature)
    return 1<=B<=CSVR_MAX_BATHS && length(p.tau)==B && all(>(0),p.target_temperature) && all(>(0),p.tau) &&
        p.mass==st.mass
end

"""NHC (any propagator, chain length and substeps) with up to $(CSVR_MAX_BATHS) baths and the
state's uniform mass."""
function nhc_supported(st::SC.SimulationState,spec)
    spec isa SC.NHCSpec || return false
    p=spec.params; B=length(p.target_temperature)
    p.propagator in (SC.NHC_PROPAGATOR_LEGACY,SC.NHC_PROPAGATOR_GROMACS,SC.NHC_PROPAGATOR_LAMMPS) || return false
    return 1<=B<=CSVR_MAX_BATHS && p.mass==st.mass && (try SC.validate_integrator_inputs!(spec,st,st.dt); true catch; false end)
end

const BrownianFamily=Union{SC.BrownianSpec,SC.EMSpec}

"""Euler–Maruyama and Euler–Heun with white noise and positive friction;
per-particle γ and temperature are supported."""
function brownian_supported(st::SC.SimulationState,spec)
    spec isa BrownianFamily || return false
    p=spec.params
    return (p.corr_time===nothing || p.ou!==nothing) && length(p.gamma)==length(st.rx)==length(p.noise_scale) &&
        minimum(p.gamma)>0
end

# The dense cell list needs >= 3 cells per dimension: cell size rc+skin <= margin*L/3
# (matching Run's CP.GEOMETRY_SHRINK allowance when device pressure control is attached).
_cell_margin(st)=st.pressure_control===nothing ? 1.0 : Float64(CP.GEOMETRY_SHRINK)
_max_skin(st)=0.999*(_cell_margin(st)*minimum(Float64.(_box(st)))/3-pair_model(st)[3])
# All-pairs rows: the list radius must stay within half the box (one image per pair).
_max_allpairs_skin(st)=0.999*(minimum(Float64.(_box(st)))/2-pair_model(st)[3])
_list_feasible(st)=_max_skin(st)>0 || _max_allpairs_skin(st)>=0
const ALLPAIRS_MAX_N=32_768
"""Graph launches between automatic host boundaries in `step!` (device status check,
capacity recovery). Above the 500 traced steps of a residency audit, which start at a
boundary."""
const BOUNDARY_LAUNCHES=1000
"""Neighbor rows for a box: cells with the desired skin while at least 3 cells per
side fit it; all pairs when the cell skin would be under a quarter of the policy skin
(the list would be rebuilt almost every step) or no cell grid fits; else cells with
the largest fitting skin. All-pairs rows cost O(N²) per rebuild, so they are used up
to `ALLPAIRS_MAX_N` particles while a cell grid remains possible."""
function _desired_skin(st::SC.SimulationState{T},policy_skin::Float64) where {T}
    isnan(ENGINE_SKIN[]) || return Float64(ENGINE_SKIN[])
    # `build_simulation` / `CellList` default to `skin = 0.4` (reduced LJ units). Respect an
    # explicit user-supplied wider skin on `st.nbh` (never shrinking it down to `policy_skin`)
    # while preserving benchmark defaults and cell-grid/allpairs thresholds.
    if hasproperty(st.nbh,:skin)
        uskin=Float64(st.nbh.skin)
        if isfinite(uskin) && uskin>policy_skin && st.nbh.skin!=T(0.4)
            return uskin
        end
    end
    return policy_skin
end
function _list_mode(st,skin,policy_skin=skin)
    cells=_max_skin(st)
    cells>=skin && return (false,skin)
    pairs=_max_allpairs_skin(st)
    if cells<=0 || (cells<0.25*policy_skin && length(st.rx)<=ALLPAIRS_MAX_N && pairs>=0)
        return (true,max(min(skin,pairs),0.0))
    end
    return (false,cells)
end
function _ell_list_mode(st::SC.SimulationState)
    N=length(st.rx); box=_box(st); D=length(box); density=N/prod(Float64.(box))
    _,_,list_cutoff=pair_model(st)
    s=engine_settings(N,density;cutoff=list_cutoff,dims=D)
    skin=_desired_skin(st,s.skin)
    return _list_mode(st,skin,s.skin)
end
_box(st)=st.rz===nothing ? st.box2 : st.box3
_coords(st)=st.rz===nothing ? (st.rx,st.ry) : (st.rx,st.ry,st.rz)
_velocities(st)=st.rz===nothing ? (st.vx,st.vy) : (st.vx,st.vy,st.vz)
_forces(st)=st.rz===nothing ? (st.fx,st.fy) : (st.fx,st.fy,st.fz)
_old_forces(st)=st.rz===nothing ? (st.f0x,st.f0y) : (st.f0x,st.f0y,st.f0z)

mutable struct StateEngine
    run::Any
    plain::Any
    sampled::Any
    fingerprint::Any
    spec::Any          # integrator spec of the capture (fingerprint checks outside step!)
    settings::NamedTuple
    launched::Int      # graph launches since capture
    device_step0::Int  # device step counter at capture
    host_call::Bool    # inside the host force call of a split step
    flags::Vector{Int8} # graph of every launch since the last boundary: 0 plain, 1 sampled, 2 pressure event
                        # (capacity recovery replays them)
    recoveries::Int    # capacity recoveries so far
    graph_box::Any     # box the graphs captured (box changes)
    stale::Bool        # the box differs from graph_box, or list storage was reallocated since capture
    stale_storage::Bool
    moved::Bool        # forces invalid only because `set_box!` moved the cell (and scaled coordinates) on the engine
    event::Any         # step graph with a device pressure event, or nothing
    virial::Any        # step graph before an event: virial trace only (kind 3), or nothing
    fast::Any          # plain step without list decisions between scheduled steps (HOST_SCHEDULE), or nothing
    sort::Any          # host-scheduled sort step of a fused ELL run (HOST_SORT), or nothing
    sort_due::Int      # device step of the next sort step
    tune::Any          # mesh-priority choice of the fast graph (MeshTune), or nothing
    prune::Any         # scheduled plain step with its pruning pass unconditional (KNOWN_SCHEDULE), or nothing
    build::Any         # scheduled plain build step without conditional nodes (KNOWN_SCHEDULE), or nothing
    mc_step::Any       # lightweight MC-energy step graph (kind 5: skips observables/virials), or nothing
    batches::Dict{Any,Any} # lazy K-step batched CUDA graph cache (cleared on recapture/dispose)
    build_pending::Bool    # pending cluster request_build! must not be skipped by :fast/:prune
end

"""Enable K-step unconditional batched CUDA graphs inside `step_many!` / `Workflow.run!`."""
const BATCH_GRAPH=Ref(true)
"""Maximum plain steps captured into one batched CUDA graph (caps capture latency & memory)."""
const MAX_BATCH_STEPS=Ref(20)
"""Maximum barostat cycle length captured into one full-cycle NPT super-batch CUDA graph."""
const MAX_SUPER_BATCH_STEPS=Ref(50)
"""Maximum distinct batched CUDA graphs cached per `StateEngine` instance."""
const MAX_CACHED_BATCHES=Ref(16)

"""Choice of the fast step graph's mesh priority (`MESH_PRIORITY_TUNE`): after `MESH_TUNE_WARM`
fast launches, `MESH_TUNE_ROUNDS` pairs of `MESH_TUNE_BLOCK`-launch blocks alternate the
high-priority variant (`alt`) and the regular one, each launch timed by device events; the
variant with the lower median duration becomes `e.fast`. The physics is the same either way."""
mutable struct MeshTune
    alt::Any                    # high-priority fast graph (until decided)
    n::Int                      # fast launches seen
    samples::Vector{Any}        # (start event, stop event, high)
    decided::Bool
    high::Bool                  # the choice once decided
end
MeshTune(alt)=MeshTune(alt,0,Any[],false,false)
const MESH_TUNE_WARM=40
const MESH_TUNE_BLOCK=8
const MESH_TUNE_ROUNDS=4

_fast_high(e)=e.tune===nothing ? MESH_PRIORITY[] : e.tune.decided && e.tune.high

function _tuned_launch!(t::MeshTune,e)
    t.n+=1
    k=t.n-MESH_TUNE_WARM
    k<=0 && (CUDA.launch(e.fast); return nothing)
    high=isodd(cld(k,MESH_TUNE_BLOCK))
    a=CUDA.CuEvent(); b=CUDA.CuEvent()
    CUDA.record(a); CUDA.launch(high ? t.alt : e.fast); CUDA.record(b)
    push!(t.samples,(a,b,high))
    k<2*MESH_TUNE_BLOCK*MESH_TUNE_ROUNDS && return nothing
    CUDA.device_synchronize()
    med(h)=(x=sort([CUDA.elapsed(s[1],s[2]) for s in t.samples if s[3]==h]); x[cld(length(x),2)])
    t.high=med(true)<med(false)
    if t.high
        e.fast=t.alt
        e.prune===nothing || (e.prune=capture_known_graph(e.run,:prune;high=true))
        e.build===nothing || (e.build=capture_known_graph(e.run,:build;high=true))
        e.event===nothing || (e.event=capture_event_graph(e.run;high=true))
        e.virial===nothing || (e.virial=virial_trace_ok(e.run) ? capture_virial_graph(e.run;high=true) : capture_crescale_virial_graph(e.run;high=true,warm=false))
        e.mc_step===nothing || (e.mc_step=capture_mc_step_graph(e.run;high=true,warm=false))
        if _has_barostat(e.run)
            bar=_baro_ctx(e.run).barostat
            bar isa DeviceMonteCarloBarostat && (bar.mc_fast_graph[]=nothing)
        end
    end
    t.alt=nothing; empty!(t.samples); t.decided=true
    return nothing
end

_particle_arrays(st)=(st.rx,st.ry,st.rz,st.vx,st.vy,st.vz,st.fx,st.fy,st.fz,st.f0x,st.f0y,st.f0z,
    st.Epot,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
    st.virial_nonbonded,st.virial_bonded,st.virial_tensor,st.virial_tensor_accum,st.typeid,st.tag)

# Anything a captured graph depends on: buffer addresses and physical/graph
# parameters, and the integrator (its kind and, for Langevin, its arrays).
_param_ver(spec)=isdefined(SC,:_param_version) ? SC._param_version(spec) : UInt64(0)
_spec_signature(spec::SC.NVESpec)=(:nve,)
# Keyed on the parameter arrays, not the spec object: `step!(st, ::BAOABParams, dt)`
# wraps the same parameters in a new spec on every call.
_spec_signature(spec::LangevinSpec)=(typeof(spec).name.name,pointer(spec.params.gamma),
    pointer(spec.params.noise_scale),spec.params.mass,spec.params.dt,
    spec.params isa SC.BAOABParams ? spec.params.track_thermo : true,_param_ver(spec))
function _spec_signature(spec::SC.CSVRSpec)
    ws=spec.workspace; p=spec.params
    return (:csvr,map(pointer,(ws.particle_bath_id,ws.target_temperature,ws.tau,ws.kinetic_total_per_bath,
        ws.cumulative_energy_exchange_per_bath,ws.last_velocity_scale_per_bath,ws.dof_per_bath)),
        Tuple(p.target_temperature),Tuple(p.tau),p.mass,p.interval,_param_ver(spec))
end
function _spec_signature(spec::SC.NHCSpec)
    ws=spec.workspace; p=spec.params
    return (:nhc,map(pointer,(ws.xi,ws.eta,ws.chain_force,ws.chain_masses,ws.target_temperature,ws.particle_bath_id,
        ws.dof_per_bath,ws.kinetic_total_per_bath,ws.kinetic_stage_start_per_bath,ws.cumulative_energy_exchange_per_bath,
        ws.thermostat_kinetic_per_bath,ws.thermostat_potential_per_bath,ws.last_velocity_scale_per_bath)),
        Tuple(p.target_temperature),Tuple(p.tau),p.substeps,p.chain_length,Tuple(p.chain_masses),p.propagator,p.mass,_param_ver(spec))
end
_spec_signature(spec::BrownianFamily)=(typeof(spec).name.name,pointer(spec.params.gamma),
    pointer(spec.params.noise_scale),spec.params.dt,_param_ver(spec))
_spec_signature(spec)=(:unsupported,objectid(spec))
_fingerprint(st,dt,spec)=(_spec_signature(spec),feature_signatures(st,spec),_fingerprint(st,dt))
_fingerprint(st,dt)=(map(a->a===nothing ? nothing : pointer(a),_particle_arrays(st)),
    map(a->a===nothing ? nothing : pointer(a),(st.sigma_particle,st.sigma_pair,st.epsilon_pair,st.rcut_pair)),
    (length(st.rx),_box(st),st.pair_lj,st.nb_kind,st.softrep,st.rcut_factor,st.vdw_modifier,st.vdw_switch_distance,
     st.force_accumulation,st.mass,dt,st.reorder_interval,CP.CELL_MATRIX[],CP.LB_SHARED[],CP.INT32_SLOTS[],
     CP.FAST_PAIR_BODY[],CP.CP4E_OPT[],CP.FAST_PRUNE[],CP.FAST_SEARCH[],CP.FAST_BUILD[],CP.ZERO_LJ_SEG[],Electrostatics.SPREAD_SMEM[],Electrostatics.GATHER_SMEM[],Electrostatics.COMPACT_FFT[],
     RWC.SETTLE_F64[],RWC.SETTLE_MODE[],CC.CONSTRAINT_F64[],RW_CC_PARALLEL[],MESH_OVERLAP_BONDED[],FUSED_14[],
     RW_WARP_F32[],CC_WARP_FUSE[],FUSED_POSQ[],CC_BRANCH_HIGH[]),
    _feature_signature(st))

# Everything `engine_supported` inspects besides coefficients: attaching any of
# these changes the fingerprint and forces a fresh support check.
_feature_signature(st)=((st.rz===nothing,st.nonbonded_backend,typeof(st.nbh),st.mass_particle===nothing,
    st.bonds===nothing,st.bonding===nothing,st.bonded===nothing,st.charge===nothing,st.electrostatics===nothing,
    st.dispersion===nothing,st.external_potential===nothing,st.freeze_mask===nothing),
    (st.coll_enabled,st.rigid_water===nothing,st.constraint_clusters===nothing,st.rx_unwrap===nothing,st.cluster===nothing,
     st.cluster===nothing ? nothing : objectid(st.cluster),
     st.electrostatics===nothing ? nothing : (objectid(st.electrostatics),st.electrostatics.qtotal),
     st.dispersion===nothing ? nothing : objectid(st.dispersion),
     st.pressure_control===nothing ? nothing : objectid(st.pressure_control),
     objectid(st.lj_exceptions),length(st.lj_exceptions),
     hasproperty(st.nbh,:skin) ? st.nbh.skin : nothing))

_thermostat(st,spec::SC.NVESpec)=nothing
function _thermostat(st,spec::SC.CSVRSpec)
    SC.ensure_integrator_workspace!(spec,st) # sizes/copies the per-bath arrays, as each staged step does
    ws=spec.workspace; B=length(spec.params.target_temperature)
    all_bath1=B==1 && all(==(Int32(1)),Array(ws.particle_bath_id))
    return CSVRData(ws.particle_bath_id,ws.target_temperature,ws.tau,ws.kinetic_total_per_bath,
        ws.cumulative_energy_exchange_per_bath,ws.last_velocity_scale_per_bath,ws.dof_per_bath,st.Ekin,
        CUDA.zeros(Float64,B),CUDA.zeros(Int32,B),rand(UInt64),CuArray(_constraint_dof_per_bath(st,ws.particle_bath_id,B)),
        CUDA.zeros(Float64,B),CUDA.zeros(Int32,B),Int32(spec.params.interval),all_bath1)
end

# 3 constraints per rigid water, counted in the bath of its atoms (a water split across
# baths is rejected because each constrained molecule must belong to one bath).
function _constraint_dof_per_bath(st,bath_id,B)
    c=zeros(Float64,B)
    (st.rigid_water===nothing && st.constraint_clusters===nothing) && return c
    ids=Array(bath_id)
    if st.rigid_water!==nothing
        for (o,h1,h2) in Array(st.rigid_water.workspace.atoms)
            b=ids[o]
            ids[h1]==b && ids[h2]==b || throw(ArgumentError("A rigid water's atoms must share one thermostat bath"))
            1<=b<=B && (c[b]+=3)
        end
    end
    if st.constraint_clusters!==nothing
        ws=st.constraint_clusters.workspace
        for sc in CC.star_cluster_members(ws)
            b=ids[sc.c]
            for m in 1:Int(sc.k)
                ids[sc.h[m]]==b || throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1<=b<=B && (c[b]+=Int(sc.k))
        end
        for gc in CC.general_cluster_members(ws)
            b=ids[gc.atoms[1]]
            for a in gc.atoms
                ids[a]==b || throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1<=b<=B && (c[b]+=length(gc.e1))
        end
    end
    return c
end
function _nhc_cdof_arg(st,bath_id,B)
    hasfield(NHCData,:cdof) || return nothing
    (st.rigid_water===nothing && st.constraint_clusters===nothing) && return nothing
    cd=_constraint_dof_per_bath(st,bath_id,B)
    ft=fieldtype(NHCData,:cdof)
    et=if ft isa Union
        nn=Base.typesplit(ft,Nothing)
        nn<:AbstractArray ? eltype(nn) : Float64
    elseif ft<:AbstractArray
        eltype(ft)
    else
        Float64
    end
    return CuArray(et<:Integer ? et.(round.(Int,cd)) : et.(cd))
end
function _thermostat(st,spec::SC.NHCSpec)
    SC.ensure_integrator_workspace!(spec,st)
    SC._nhc_update_dof_per_bath!(spec,st)        # dof for the first pre-stage
    SC._ensure_nhc_kinetic_initialized!(spec,st) # K for the first pre-stage (host flag, once)
    B=length(spec.params.target_temperature)
    kacc=CUDA.zeros(Float64,B); nacc=CUDA.zeros(Int32,B)
    if hasfield(NHCData,:cdof)
        cdof=_nhc_cdof_arg(st,spec.workspace.particle_bath_id,B)
        if applicable(NHCData,spec,st.Ekin,kacc,nacc,cdof)
            return NHCData(spec,st.Ekin,kacc,nacc,cdof)
        end
        return NHCData(spec,st.Ekin,kacc,nacc;cdof=cdof)
    end
    return NHCData(spec,st.Ekin,kacc,nacc)
end
_thermostat(st,spec::BrownianFamily)=BrownianData(spec isa SC.BrownianSpec,spec.params.gamma,
    spec.params.noise_scale,st.dq,st.dU,st.tag,rand(UInt64))
_scheme(::Union{SC.BAOABSpec,SC.GSMSpec})=LANGEVIN_BAOAB
_scheme(::SC.BAOASpec)=LANGEVIN_BAOA
_scheme(::SC.VVSpec)=LANGEVIN_GJF
_thermostat(st,spec,dt)=_thermostat(st,spec)
function _thermostat(st::SC.SimulationState{T},spec::LangevinSpec,dt::T) where {T}
    sch=_scheme(spec)
    N=length(st.rx)
    if sch==LANGEVIN_GJF
        c64=CuVector{Float64}(undef,0); rr64=CuVector{Float64}(undef,0)
        cT=CuVector{T}(undef,0); rrT=CuVector{T}(undef,0)
        wc=WaterBaoabConsts()
    else
        dt64=Float64(dt)
        g_h=Array(spec.params.gamma); s_h=Array(spec.params.noise_scale)
        im_h=st.inv_mass_particle===nothing ? fill(inv(T(st.mass)),N) : Array(st.inv_mass_particle)
        c64_h=Vector{Float64}(undef,N); rr64_h=Vector{Float64}(undef,N)
        @inbounds for i in 1:N
            g64=Float64(g_h[i]); im64=Float64(im_h[i])
            gdt=g64*dt64
            ci=exp(-gdt*im64)
            rri=(gdt>0.0 && im64>0.0) ? sqrt(max(1.0-ci*ci,0.0)*im64/(2.0*gdt)) : 0.0
            c64_h[i]=ci; rr64_h[i]=rri
        end
        wc=WaterBaoabConsts()
        if st.rigid_water!==nothing
            wat=Array(st.rigid_water.workspace.atoms)
            if !isempty(wat)
                o0,h10,h20=wat[1]
                gO=Float64(g_h[o0]); sO=Float64(s_h[o0]); cO=c64_h[o0]; rrO=rr64_h[o0]
                gH=Float64(g_h[h10]); sH=Float64(s_h[h10]); cH=c64_h[h10]; rrH=rr64_h[h10]
                unif=(Float64(g_h[h20])==gH && Float64(s_h[h20])==sH && c64_h[h20]==cH && rr64_h[h20]==rrH)
                if unif
                    @inbounds for (o,h1,h2) in wat
                        if Float64(g_h[o])!=gO || Float64(s_h[o])!=sO || c64_h[o]!=cO || rr64_h[o]!=rrO ||
                           Float64(g_h[h1])!=gH || Float64(s_h[h1])!=sH || c64_h[h1]!=cH || rr64_h[h1]!=rrH ||
                           Float64(g_h[h2])!=gH || Float64(s_h[h2])!=sH || c64_h[h2]!=cH || rr64_h[h2]!=rrH
                            unif=false; break
                        end
                    end
                end
                unif && (wc=WaterBaoabConsts(true,gO,sO,cO,rrO,gH,sH,cH,rrH))
            end
        end
        c64=CuArray(c64_h); rr64=CuArray(rr64_h)
        cT=T===Float64 ? c64 : CuArray(T.(c64_h))
        rrT=T===Float64 ? rr64 : CuArray(T.(rr64_h))
    end
    track = spec.params isa SC.BAOABParams ? spec.params.track_thermo : true
    return LangevinData(sch,spec isa SC.VVSpec ? _old_forces(st) : nothing,
        spec.params.gamma,spec.params.noise_scale,st.dq,st.dU,st.Ekin,
        st.tag,rand(UInt64),c64,rr64,cT,rrT,wc,track) # seed from the host RNG: `Random.seed!` makes runs reproducible
end

"""Capture an engine for `st`. With `evaluation=true` the engine only evaluates
forces outside `step!`: no graphs, no fusion and no spatial sorting (callers such as
the minimizer keep slot-indexed data), NVE features, and a fingerprint that never
matches a stepping spec, so the first `step!` captures a stepping engine."""
function _capture_engine(st::SC.SimulationState{T},dt::T,spec=SC.nve(st);evaluation::Bool=false) where {T}
    st.nonbonded_backend===:cluster && return _capture_cluster_engine(st,dt,spec;evaluation)
    N=length(st.rx); box=_box(st); D=length(box); density=N/prod(Float64.(box))
    model,model_data,list_cutoff=pair_model(st)
    s=engine_settings(N,density;cutoff=list_cutoff,dims=D)
    policy_skin=s.skin
    evaluation && (s=merge(s,(;fused=false)))
    s=merge(s,(;skin=_desired_skin(st,policy_skin)))
    CELL_SUB[]>0 && (s=merge(s,(;cell_sub=CELL_SUB[])))
    thermostat=_thermostat(st,spec,dt)
    features=make_features(st,spec)  # Features.jl registry (unwrap, masses, freeze, OU, …)
    host=any(host_forces,features)   # forces from the host between graph segments
    # fusable thermostats (NVE, single-bath CSVR, and single-bath BAOAB)
    (_thermostat_fusable(thermostat,D) &&
        all(f->fusable(f) || (model isa ChargedPairs && f isa MassFeature),features) && !(model isa NoPairs)) ||
        (s=merge(s,(;fused=false))) # other thermostats, most features and pair-free states run unfused
    # the fused gather-kick differentiates the potential grid (analytic-differentiation gather):
    # P3M-ik runs unfused, through `mesh_gather!`
    (st.electrostatics===nothing || ES.gather_sets(st.electrostatics)) || (s=merge(s,(;fused=false)))
    # Spec-owned per-particle arrays are permuted with the particles by sorting.
    spec_real=thermostat isa Union{LangevinData,BrownianData} ? (thermostat.gamma,thermostat.noise) : ()
    spec_int=thermostat isa CSVRData ? (thermostat.bath_id,) :
        thermostat isa NHCData ? (spec.workspace.particle_bath_id,) : ()
    lj=st.pair_lj
    allpairs,skin_=_list_mode(st,s.skin,policy_skin)            # small boxes: all-pairs rows
    allpairs && st.pressure_control!==nothing && !_is_mc_barostat(st.pressure_control) && !evaluation &&
        throw(ArgumentError("Device pressure control needs a cell grid (the box is too small for the list radius)"))
    s=merge(s,(;skin=skin_)); allpairs && (s=merge(s,(;build_lanes=1)))
    skin=T(s.skin)
    reach=list_cutoff+s.skin
    # Uniform-density estimate; the user's `cap` (scaled to this radius) is a floor.
    cap=max(ceil(Int,1.5*(D==3 ? 4pi/3*reach^3 : pi*reach^2)*density+64),_user_cap(st,reach,D))
    combine=()->SC._combine_virial!(st)
    shared=(f=_forces(st),energy=st.Epot,virial=st.virial_nonbonded,tags=st.tag,
        extra_real=(_old_forces(st)...,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
            (st.sigma_particle===nothing ? () : (st.sigma_particle,))...,(st.charge===nothing ? () : (st.charge,))...,
            spec_real...,features_sorted_real(features)...),
        extra_int=(st.typeid,spec_int...,features_sorted_int(features)...),extra_mat=(st.virial_bonded,st.virial_tensor,st.virial_tensor_accum),
        slot_of=_topology_map(st)[2])   # sorted bonded states: id → slot, refreshed at every sort
    pc=st.pressure_control
    baro=if evaluation || pc===nothing
        nothing
    elseif pc.control isa SC.MonteCarloBarostatSpec
        solver_rc=st.electrostatics===nothing ? 0.0 : 2.0*Float64(st.electrostatics.spec.real_cutoff)
        rlist=Float64(list_cutoff)+Float64(skin)
        min_box,chk_grid=if allpairs
            (max(max(2.0*rlist,solver_rc)*(1.0+1e-4),floatmin(Float64)),false)
        else
            (max(max(3.0*rlist,solver_rc)*(1.0+1e-4),floatmin(Float64)),true)
        end
        DeviceMonteCarloBarostat(st,pc.control;min_box_cutoff=min_box,check_grid=chk_grid)
    else
        DeviceCRescale(st,pc.control,pc.interval,dt)
    end
    mesh=(st.electrostatics===nothing || st.nonbonded_backend===:cluster) ? nothing :
        (solver=st.electrostatics,q=st.charge,Vglobal=st.virial_global,order=CuArray(Int32.(1:N)),
         sorder=CuArray(_spread_order(N,prod(st.electrostatics.ws.mesh)*sizeof(T))),   # spread visit order
         xq=CuArray{NTuple{4,VecElement{T}}}(undef,N))   # packed (x, y, z, q), written by the spread
    _wrap_into_box!(st)   # guard initial ELL binning against 1-ulp out-of-box coordinates (e.g. InitGenerators)
    make(cap)=Run(_coords(st),_velocities(st),box;cutoff=T(list_cutoff),skin,cap,dt,mass=st.mass,barostat=baro,mesh,
        sigma=lj.σ,epsilon=lj.ϵ,step=st.step,spatial_reorder=!evaluation && st.tag!==nothing && !allpairs,allpairs,
        reorder_interval=st.reorder_interval,force_lanes=s.force_lanes,build_lanes=s.build_lanes,
        rebuild_policy=:displacement,fused=s.fused,shared,sample_hook=host ? nothing : combine,model,model_data,
        thermostat,features,cell_sub=s.cell_sub,diagnostics=ENGINE_DIAGNOSTICS[])
    # Size capacity from the measured maximum row, with headroom for later
    # density fluctuations; the estimate assumes uniform density. A row that
    # still overflows during a run latches an error reported at the next boundary.
    run=try
        make(cap)
    catch err
        err isa NL.NeighborCapacityError || rethrow()
        nothing
    end
    required=run===nothing ? cap_required(st,T(list_cutoff),skin,box;allpairs) : NL.device_neighbor_status(run.neighbors;check=false).required
    target=max(cap,ceil(Int,1.3*required)+16)
    if run===nothing || target>cap
        run=nothing; GC.gc(); CUDA.reclaim()
        run=make(target)
    end
    # Compile the hook's kernel outside capture (recomputes st.virial; harmless). The
    # staged provider path never combines the virial, so host-force runs have no hook;
    # their first forces (and energies) come from the provider at the current positions.
    host ? host_force!(_host_feature(run),st,true) : combine()
    CUDA.synchronize()
    plain,sampled=evaluation ? (nothing,nothing) : capture_graphs(run)
    event=(evaluation || !(baro isa DeviceCRescale)) ? nothing : capture_event_graph(run)
    sortg=(evaluation || !host_sorted(run)) ? nothing : capture_sort_graph(run)
    status=NL.device_neighbor_status(run.neighbors)
    sync_ordering_state!(run,st)
    fp=evaluation ? _evaluation_fingerprint(st,dt) : _fingerprint(st,dt,spec)
    due=sortg===nothing ? 0 : status.step+run.ordering.interval
    return StateEngine(run,plain,sampled,fp,evaluation ? nothing : spec,s,0,status.step,false,Int8[],0,box,false,false,false,event,nothing,nothing,
        sortg,due,nothing,nothing,nothing,nothing,Dict{Any,Any}(),false)
end
"""Cluster-pair runs: the cluster backend supplies pair (and mesh) forces; the ELL
workspace is the control block. Its list is built only when a feature reads contact
rows (collision counting, the vdW cutoff plus the cluster skin)."""

function _capture_cluster_engine(st::SC.SimulationState{T},dt::T,spec;evaluation::Bool=false) where {T}
    N=length(st.rx); box=st.box3
    eng=SC._cluster_engine!(st)
    CP.setup!(eng,box)
    pc=st.pressure_control
    baro=if evaluation || pc===nothing
        nothing
    elseif pc.control isa SC.MonteCarloBarostatSpec
        solver_rc=st.electrostatics===nothing ? 0.0 : 2.0*Float64(st.electrostatics.spec.real_cutoff)
        dsolver_rc=st.dispersion===nothing ? 0.0 : 2.0*Float64(st.dispersion.spec.real_cutoff)
        min_box=max(max(2.0*Float64(CP.engine_rlist(eng)),solver_rc,dsolver_rc)*(1.0+1e-4),floatmin(Float64))
        DeviceMonteCarloBarostat(st,pc.control;min_box_cutoff=min_box,check_grid=true)
    else
        DeviceCRescale(st,pc.control,pc.interval,dt)
    end
    meshed=st.electrostatics!==nothing || st.dispersion!==nothing
    backend=ClusterBackend(eng,st.electrostatics,st.charge,st.typeid,meshed ? st.virial_global : nothing;
        barostat=baro,dsolver=st.dispersion,dw=st.dispersion===nothing ? nothing : SC.dispersion_weights(st))
    thermostat=_thermostat(st,spec,dt)
    features=make_features(st,spec)
    spec_real=thermostat isa Union{LangevinData,BrownianData} ? (thermostat.gamma,thermostat.noise) : ()
    spec_int=thermostat isa CSVRData ? (thermostat.bath_id,) :
        thermostat isa NHCData ? (spec.workspace.particle_bath_id,) : ()
    combine=()->SC._combine_virial!(st)
    shared=(f=_forces(st),energy=st.Epot,virial=st.virial_nonbonded,tags=st.tag,
        extra_real=(_old_forces(st)...,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
            spec_real...,features_sorted_real(features)...),
        extra_int=(st.typeid,spec_int...,features_sorted_int(features)...),extra_mat=(st.virial_bonded,st.virial_tensor,st.virial_tensor_accum))
    lj=st.pair_lj
    keep=any(needs_neighbors,features)   # collision counting: real ELL contact rows
    if keep
        ccut=Float64(st.rcut_pair===nothing ? st.pair_lj.rcut : maximum(Array(st.rcut_pair)))
        cskin=Float64(eng.skin); reach=ccut+cskin; density=N/prod(Float64.(box))
        lap=any(L->floor(L/reach)<3,Float64.(box))   # small boxes: all-pairs contact rows
        lap && 2reach>minimum(Float64.(box)) && throw(ArgumentError(
            "Collision counting needs the contact radius $(reach) within half the box $(box)"))
        lcut,lskin=T(ccut),T(cskin); lcap=min(N,ceil(Int,1.5*4pi/3*reach^3*density+64))
    else
        lcut,lskin,lcap,lap=T(minimum(Float64.(box))/4),zero(T),1,false   # control block only: any valid cell grid
    end
    run=Run(_coords(st),_velocities(st),box;cutoff=lcut,skin=lskin,cap=lcap,dt,mass=st.mass,
        sigma=lj===nothing ? one(T) : lj.σ,epsilon=lj===nothing ? one(T) : lj.ϵ,step=st.step,
        spatial_reorder=false,rebuild_policy=:displacement,fused=false,shared,sample_hook=combine,
        thermostat,features,cluster=backend,allpairs=lap)
    # one device box for the run: the cluster list reads the workspace's geometry
    CP.set_engine_geom!(eng,run.neighbors.geom)
    if keep   # first contact rows (grown here if the estimate is short), then the flags
        ws=run.neighbors
        _wrap_into_box!(st;contact_rows=true)   # rows need centered coordinates; drifts keep them so
        # every reference defined (the control block is marked valid; request_device_rebuild!
        # offsets only x): uninitialized y/z references could read as NaN in the decision
        foreach(copyto!,_refs(ws.list,Val(length(box))),_coords(st))
        for _ in 1:4
            NL.request_device_rebuild!(ws,_coords(st)); decide_policy!(ws,run.r,Val(:displacement))
            enqueue_rebuild!(run;reorder=false)
            status=NL.device_neighbor_status(ws;check=false)
            status.error==NL.DN_CAPACITY_ERROR || break
            NL.resize_capacity!(ws,ceil(Int,1.3*status.required)+16); NL.rearm_capacity_rebuild!(ws)
        end
        NL.device_neighbor_status(ws)   # any other latched error throws here, at capture
    end
    enqueue_force!(run;energy=false)   # first list (sized here) and forces
    combine()
    CUDA.synchronize()
    plain,sampled=evaluation ? (nothing,nothing) : capture_graphs(run)
    event=(baro isa DeviceCRescale) ? capture_event_graph(run) : nothing
    virial=(!evaluation && baro isa DeviceCRescale) ?
        (virial_trace_ok(run) ? capture_virial_graph(run) :
         (_crescale_fast_virial_ok(run,st) ? capture_crescale_virial_graph(run) : nothing)) : nothing
    mc_step=(!evaluation && baro isa DeviceMonteCarloBarostat && _mc_fast_graph_eligible(run,st)) ?
        capture_mc_step_graph(run) : nothing
    status=NL.device_neighbor_status(run.neighbors)
    fp=evaluation ? _evaluation_fingerprint(st,dt) : _fingerprint(st,dt,spec)
    fast=(evaluation || !host_scheduled(run)) ? nothing : capture_fast_graph(run)
    tune=(fast===nothing || MESH_PRIORITY[] || !MESH_PRIORITY_TUNE[] || run.cluster.solver===nothing) ? nothing :
        MeshTune(capture_fast_graph(run;high=true))
    known=fast!==nothing && KNOWN_SCHEDULE[]
    pruneg=known ? capture_known_graph(run,:prune) : nothing
    buildg=known ? capture_known_graph(run,:build) : nothing
    s=(;build_lanes=1,force_lanes=1,skin=Float64(eng.skin),fused=false,cell_sub=1)
    return StateEngine(run,plain,sampled,fp,evaluation ? nothing : spec,s,0,status.step,false,Int8[],0,box,false,false,false,event,virial,fast,
        nothing,0,tune,pruneg,buildg,mc_step,Dict{Any,Any}(),false)
end

_evaluation_fingerprint(st,dt)=(:evaluation,feature_signatures(st,SC.nve(st)),_fingerprint(st,dt)...)
"""The fingerprint the engine was captured with, recomputed for the current state."""
_engine_fingerprint(st,e)=e.spec===nothing ? _evaluation_fingerprint(st,e.run.dt) : _fingerprint(st,e.run.dt,e.spec)

"""The user's list capacity (`build_simulation(cap=…)`, sized for the staged radius
rc + skin), scaled to the engine's list radius `reach`. This is a floor, so
users who expect their system to densify can reserve room."""
_user_cap(st,reach,D)=st.nbh isa NL.NeighborMatrix ?
    ceil(Int,Int(st.nbh.cap)*(reach/(Float64(st.nbh.cutoff)+Float64(st.nbh.skin)))^D) : 0

# Required capacity after a failed estimate: build a throwaway list with ample
# capacity at the same radius (construction-time host boundary only).
function cap_required(st,cutoff,skin,box;allpairs::Bool=false)
    N=length(st.rx); T=eltype(st.rx)
    ws=NL.DeviceNeighborWorkspace(T,N,box;cutoff,skin=T(skin),cap=N,step=st.step,allpairs)
    NL.decide_device_neighbors!(ws,_coords(st)...)
    refs=_refs(ws.list,Val(length(box)))
    NL._device_rebuild!(ws,_coords(st),refs)
    return NL.device_neighbor_status(ws).required
end

"""Check device status at a host boundary: a neighbor-capacity overflow is repaired
(`_recover_capacity!`), other latched errors throw here, and the device step
counter must match the graph launches issued since capture."""
function SC._engine_boundary!(e::StateEngine,st)
    CUDA.device_synchronize()
    while true
        status=NL.device_neighbor_status(e.run.neighbors;check=false)
        if status.error==NL.DN_CAPACITY_ERROR
            e.run.cluster===nothing ? _recover_capacity!(e,st,status) : _recover_cluster!(e,st,status)
        elseif status.error==DN_MC_FALLBACK
            _recover_mc_fallback!(e,st,status)
        elseif @isdefined(DN_CRESCALE_FALLBACK) && status.error==DN_CRESCALE_FALLBACK
            _recover_crescale_fallback!(e,st,status)
        else
            break
        end
    end
    features_at_boundary!(e.run)   # e.g. OU active_idx back to storage slots
    status=NL.device_neighbor_status(e.run.neighbors) # throws on latched errors
    status.step==e.device_step0+e.launched ||
        error("Device engine step counter $(status.step) differs from launches $(e.device_step0+e.launched)")
    # Ordinary cluster steps may leave bath totals lazy; public observations and
    # state hand-offs must see the completed-step K, including after recovery.
    csvr_lazy_report(e.run) && !st.energy_valid && enqueue_csvr_report!(e.run,e.run.thermostat)
    !st.energy_valid && refresh_rw_ekin!(e.run)
    empty!(e.flags)
    sync_ordering_state!(e.run,st)
    _sync_pressure_control!(e,st)
    return nothing
end

"""Device pressure control at a host boundary: the host box mirrors and the barostat
counters follow the device (one small read); the fingerprint follows the box, so no
recapture is triggered."""
function _sync_pressure_control!(e::StateEngine,st)
    _has_barostat(e.run) || return nothing
    bar=_baro_ctx(e.run).barostat
    sync_device_box!(e,st)
    buf=Array(bar.buf); pc=st.pressure_control
    if pc!==nothing
        if bar isa DeviceCRescale && pc.control isa SC.StochasticCellRescalingState
            cr=pc.control
            cr.events=Int(buf[_BARO_EVENTS]); cr.volume_change=buf[_BARO_DV]
            cr.last_pressure=buf[_BARO_EVENTS]>0 ? buf[_BARO_P] : NaN
        elseif bar isa DeviceMonteCarloBarostat && pc.control isa SC.MonteCarloBarostatSpec
            mc=pc.control
            mc.attempts=Int(buf[_MC_ATTEMPTS]); mc.accepts=Int(buf[_MC_ACCEPTS])
            mc.rejected_domain=Int(buf[_MC_REJECTED_DOM])
            mc.attempts_xy=Int(buf[_MC_ATTEMPTS_XY]); mc.accepts_xy=Int(buf[_MC_ACCEPTS_XY])
            mc.attempts_z=Int(buf[_MC_ATTEMPTS_Z]); mc.accepts_z=Int(buf[_MC_ACCEPTS_Z])
            mc.batch_attempts_xy=Int(buf[_MC_BATCH_ATT_XY]); mc.batch_accepts_xy=Int(buf[_MC_BATCH_ACC_XY])
            mc.batch_attempts_z=Int(buf[_MC_BATCH_ATT_Z]); mc.batch_accepts_z=Int(buf[_MC_BATCH_ACC_Z])
            mc.dV_max_xy=buf[_MC_DVMAX_XY]; mc.dV_max_z=buf[_MC_DVMAX_Z]
            mc.volume_change=buf[_MC_DV_CUM]; mc.energy_change=buf[_MC_DU_CUM]; mc.pv_work=buf[_MC_PV_CUM]
            mc.last_dH=buf[_MC_LAST_DH]; mc.last_accepted=(buf[_MC_ACCEPTED]!=0.0)
        end
    end
    e.fingerprint=_engine_fingerprint(st,e)
    return nothing
end

"""Capacity recovery. A list that overflowed since the last
boundary stopped the device in the failed step's rebuild: after that step's drift
(and any due sort), with every later launch skipped. Grow the list from the
device-reported requirement, recapture the graphs on the same run (seeds,
thermostat and feature state and the sorting schedule are unchanged), redo the
failed rebuild and finish that step from its section, then replay the skipped
steps with their recorded energy flags. Noise is keyed on the device step, so the
trajectory is the one an ample list would have produced."""
function _recover_capacity!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors
    lost=e.launched-(status.step-e.device_step0)
    1<=lost<=length(e.flags) ||
        error("Device engine capacity recovery: $lost skipped steps, $(length(e.flags)) recorded")
    run.traversal.packed===nothing || error("Capacity recovery supports the ELL layout")
    flags=e.flags[end-lost+1:end]; section=NL.section_of(ws)
    old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
    @info "Device engine: neighbor capacity $old → $cap (the system densified); replaying $lost step(s)"
    NL.resize_capacity!(ws,cap)
    _recapture!(e)   # the graphs captured the old storage
    NL.rearm_capacity_rebuild!(ws)
    sampled(f)=f in (1,2)   # 4: the sort step (no energies), replayed as captured
    g=sampled(flags[1]) ? e.sampled : e.plain
    if g isa SplitStep
        segs,_,_=split_plan(run); j,k=split_section(segs,section)
        _launch_split!(g,e,st;first=j,resume=resume_graph(run,segs[j][1],k,segs[j][2]))
    else
        sections,suffix=step_plan(run)
        CUDA.launch(resume_graph(run,sections,section,suffix(sampled(flags[1]))))
    end
    enqueue_csvr_draws_now!(run)
    for f in flags[2:end]
        g=f==4 ? e.sort : sampled(f) ? e.sampled : e.plain
        g isa SplitStep ? _launch_split!(g,e,st) : CUDA.launch(g)
    end
    e.recoveries+=1
    return nothing
end

function _launch_mc_fast_async!(e::StateEngine)
    bar=_baro_ctx(e.run).barostat::DeviceMonteCarloBarostat
    g=bar.mc_fast_graph[]
    if g===nothing
        g=_capture_mc_fast_graph(e.run,bar;high=_fast_high(e))
        bar.mc_fast_graph[]=g
    end
    CUDA.launch(g)
    return nothing
end

function _replay_cluster_flags!(e::StateEngine,st,flags)
    ws=e.run.neighbors
    for f in flags
        if f==5
            CUDA.launch(e.mc_step)
            _launch_mc_fast_async!(e)
        elseif f==6
            NL.device_neighbor_status(ws;check=false).error!=0 && break
            CUDA.launch(e.sampled)
            NL.device_neighbor_status(ws;check=false).error!=0 && break
            _device_mc_barostat_fallback_core!(e,st;full_virial=true)
            if e.stale
                _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
            end
        else
            CUDA.launch(f==3 ? e.virial : f==2 ? e.event : f==1 ? e.sampled : e.plain)
        end
    end
    return nothing
end

"""Cluster-pair capacity recovery: the outer list overflowed in the rebuild of the
failed step (after its drift). Grow it from the required entries, recapture, redo
that step from its decision (the drift already ran) and replay the skipped steps."""
function _recover_cluster!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors; eng=run.cluster.eng
    lost=e.launched-(status.step-e.device_step0)
    1<=lost<=length(e.flags) ||
        error("Device engine capacity recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags=copy(e.flags[end-lost+1:end]); section=NL.section_of(ws)
    if eng isa CP.CellMatrixEngine
        c=Array(eng.counts)
        if c[CP.CL_ERR]==CP.CL_ERR_CAPACITY || c[CP.CL_ERR]==CP.CL_ERR_BAND_CROSS
            old_sig=CP.engine_capacity_sig(eng)
            CP.ensure_capacity!(eng)
            _sync_mesh_perm!(run.cluster)
            @info "Device engine: CellMatrix capacity/grid $old_sig → $(CP.engine_capacity_sig(eng)); replaying $lost step(s)"
            control_valid!(ws)
            _recapture!(e)
        else                               # the ELL contact rows (collision counting)
            old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
            @info "Device engine: contact-row capacity $old → $cap; replaying $lost step(s)"
            NL.resize_capacity!(ws,cap)
            _recapture!(e)
            NL.rearm_capacity_rebuild!(ws)
        end
    else
        L=eng.list
        c=Array(L.counts)
        if c[CP.CL_ERR]==CP.CL_ERR_CAPACITY   # the cluster outer list overflowed
            old=L.necap; need=max(Int(status.required),Int(c[CP.CL_REQ]))
            CP._alloc_entries!(L,ceil(Int,1.25*need)+1024)
            @info "Device engine: cluster-pair list capacity $old → $(L.necap) entries; replaying $lost step(s)"
            CP.request_build!(L)
            control_valid!(ws)
            _recapture!(e)
        else                                   # the ELL contact rows (collision counting)
            old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
            @info "Device engine: contact-row capacity $old → $cap; replaying $lost step(s)"
            NL.resize_capacity!(ws,cap)
            _recapture!(e)
            NL.rearm_capacity_rebuild!(ws)
        end
    end
    # If a concurrent-branch capacity overflow skipped the guarded CSVR side bath on the
    # failed step, finish consuming its pending half-step K before the resume kick reads scale[1].
    if rw_fast_path(run) && run.thermostat isa CSVRData && Int(only(Array(run.thermostat.nacc)))>0
        enqueue_rw_bath!(run)
    end
    # the failed step resumes at its rebuild section (a pressure event before it already ran)
    if flags[1]==5 && e.mc_step!==nothing
        CUDA.launch(capture_mc_step_graph(run;resume=section,high=_fast_high(e),warm=false))
        _launch_mc_fast_async!(e)
    else
        vtr_rec = flags[1]==3 && virial_trace_ok(run)
        en_rec  = flags[1]==1 || flags[1]==6 || (flags[1]==3 && !vtr_rec)
        CUDA.launch(CUDA.instantiate(cluster_step_graph(run,run.cluster;energy=en_rec,virial=vtr_rec,resume=section)))
        if flags[1]==6 && NL.device_neighbor_status(ws;check=false).error==0
            _device_mc_barostat_fallback_core!(e,st;full_virial=true)
            if e.stale
                _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
            end
        end
    end
    _replay_cluster_flags!(e,st,view(flags,2:length(flags)))
    e.recoveries+=1
    return nothing
end

"""Async MonteCarloBarostat fallback recovery: an async MC attempt hit a rare grid
crossing (`need_grid`), large move (`|s-1| > max_dscale`), or domain reject and latched
`DN_MC_FALLBACK`, pausing all subsequent integration steps. Clear the latch, restore exact
forces/energies at the frozen state, run the host-assisted fallback attempt, recapture if
storage changed, and replay any skipped steps."""
function _recover_mc_fallback!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors
    lost=e.launched-(status.step-e.device_step0)
    0<=lost<=length(e.flags) ||
        error("Device engine MC fallback recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags=lost>0 ? copy(e.flags[end-lost+1:end]) : Int8[]
    control_valid!(ws)
    sync_device_box!(e,st)
    _refresh_baro_full_virial!(run)
    old_sig=run.cluster===nothing ? nothing : CP.engine_capacity_sig(run.cluster.eng)
    enqueue_force!(run;energy=true)
    if run.cluster!==nothing && CP.engine_capacity_sig(run.cluster.eng)!=old_sig
        e.stale_storage=true; e.stale=true
    end
    _device_mc_barostat_fallback_core!(e,st;full_virial=false)
    if e.stale
        _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
    end
    !isempty(flags) && _replay_cluster_flags!(e,st,flags)
    return nothing
end

"""Evaluate forces and optionally energies/virials at the current coordinates using
the engine that owns the state. The captured fingerprint and tether must match;
invalidated forces require a known coordinate-only move or an evaluation engine.
Otherwise the caller creates a new evaluation engine. The list is checked and
rebuilt when needed without sorting, so slot-indexed data remains valid.
Device errors (for example the FENE domain check) surface at the closing boundary."""
function SC._engine_evaluate!(e::StateEngine,st::SC.SimulationState,energy::Bool,spring::Bool;
                              moved::Bool=false,create::Bool=false)
    run=e.run
    # Evaluation-only engines (configuration evaluation): invalid forces only mean moved coordinates; the
    # fingerprint covers every structural change that also invalidates forces.
    ((moved || e.moved || st.force_valid || e.spec===nothing) && !e.host_call && spring==_tether_active(run) &&
        e.fingerprint==_engine_fingerprint(st,e)) || return false
    e.spec===nothing && !st.force_valid && _wrap_into_box!(st)   # evaluation-only: user edits
    try
        SC._engine_boundary!(e,st)    # earlier steps: device status, capacity recovery
        energy && _has_barostat(run) && _refresh_baro_full_virial!(run)
        run.cluster===nothing && _list_needed(run) && _evaluation_list!(e)
        if _host_forces(run)
            e.host_call=true          # a provider must not evaluate through the state
            try
                host_force!(_host_feature(run),st,energy)
            finally
                e.host_call=false
            end
            features_after_force!(run;energy)
        else
            enqueue_force!(run;energy)
            run.cluster!==nothing && (e.build_pending=false)
            energy && run.sample_hook!==nothing && run.sample_hook()
        end
        SC._engine_boundary!(e,st)    # device checks (e.g. the FENE domain) throw here, as staged
    catch
        _abandon_engine!(e,st)        # latched device state: the next evaluation starts afresh
        rethrow()
    end
    st.force_valid=true; st.energy_valid=energy; st.force_freeze_spring=spring; e.moved=false
    return true
end

"""Public evaluations of a state without an engine create an evaluation-only engine
(configuration evaluation; `create`, the default of `evaluate_current_configuration!`): no graphs,
no sorting, slot order unchanged. No staged fallback: coordinates a user
placed outside the box are wrapped to their image inside it first (`_wrap_into_box!`)."""
function SC._engine_evaluate!(::Nothing,st::SC.SimulationState{T},energy::Bool,spring::Bool;
                              moved::Bool=false,create::Bool=false) where {T}
    # Untethered forces of a tethered state (the tether is a restraint): an evaluation
    # engine captured with the freeze control off (its fingerprint differs, so the next
    # tethered evaluation or step captures again).
    if create && !spring && _freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING
        mode=st.freeze_mode; st.freeze_mode=SC.FREEZE_NONE
        try
            return SC._engine_evaluate!(nothing,st,energy,false;moved,create)
        finally
            st.freeze_mode=mode
        end
    end
    (create && _evaluation_eligible(st,spring)) || return false
    _wrap_into_box!(st)
    st.engine=_capture_engine(st,T(st.dt),SC.nve(st);evaluation=true)
    return SC._engine_evaluate!(st.engine,st,energy,spring;moved=true)
end

# Periodic image inside the engine's centered box [-L/2, L/2] for coordinates outside it
# (user edits between evaluations); coordinates already inside are untouched. Cluster-pair
# states take any image, so they are left as they are.
function _wrap_into_box_kernel!(x,L::T) where {T}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(x) && return nothing
    @inbounds begin
        v=x[i]; h=T(0.5)*L
        if isfinite(v) && (v<-h || v>h)
            w=v-L*round(v/L)
            w<-h && (w+=L)
            w>h && (w-=L)
            x[i]=clamp(w,-h,h)
        end
    end
    return nothing
end
function _wrap_into_box!(st;contact_rows::Bool=false)
    # cluster pairs take any image; their ELL contact rows (collision counting) do not
    st.nonbonded_backend===:cluster && !contact_rows && return nothing
    for (x,L) in zip(_coords(st),_box(st))
        @cuda threads=256 blocks=cld(length(x),256) _wrap_into_box_kernel!(x,eltype(x)(L))
    end
    return nothing
end
_evaluation_eligible(st,spring)=isfinite(st.dt) && st.dt>0 && st.external_potential===nothing &&
    spring==(_freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING) && engine_supported(st,SC.nve(st))

"""Drop an engine whose device state latched an error (or that cannot follow a new
cell): the next step or evaluation captures afresh from the state, whose arrays the
engine shared; forces are invalid."""
function _abandon_engine!(e::StateEngine,st)
    st.engine===e || return nothing
    st.engine=nothing; _dispose!(e)
    st.force_valid=false; st.energy_valid=false
    return nothing
end
SC._engine_invalidated!(e::StateEngine)=(e.moved=false; nothing)
"""Settle the engine's pending steps and discard it (no staged list is rebuilt)."""
const _REENTRANT_PROVIDER="An external force provider must not evaluate forces through the state or step it " *
    "(called from `external_forces!` during a device-engine step)"
function SC._drop_engine!(e::StateEngine,st)
    st.engine===e || return nothing
    e.host_call && error(_REENTRANT_PROVIDER)
    try
        SC._engine_boundary!(e,st)
    finally
        st.engine=nothing; _dispose!(e)
    end
    return nothing
end
function SC._evaluation_refusal(st::SC.SimulationState,spring::Bool)
    (isfinite(st.dt) && st.dt>0) || return "the state's dt must be finite and positive"
    spring==(_freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING) ||
        return "the requested freeze tether ($(spring)) differs from the state's freeze control"
    return something(engine_unsupported_reason(st,SC.nve(st)),"unsupported configuration")
end
_tether_active(run)=any(f->f isa FreezeFeature && f.active && f.mode==FREEZE_SPRING_ENGINE,run.features)
SC._engine_neighbor_rows(e::StateEngine)=(e.run.neighbors.list.neighbors_flat,e.run.neighbors.list.counts)

"""Box change on the engine (`set_box!`, e.g. barostat events): the device
geometry follows and the next coverage check rebuilds the list. Graphs hold the box
in their kernel arguments, so they are re-instantiated lazily at the next `step!`; a
rejected trial restores the captured box and needs none, unless cell storage was
reallocated. Collision counting follows: the requested rebuild re-initializes the
contact flags from the re-snapshot positions. A box the engine's cell grid cannot
take drops the engine (the next step captures one with a smaller skin or all-pairs
rows)."""
function SC._engine_set_box!(e::StateEngine,st,box)
    try
        SC._engine_boundary!(e,st)    # earlier steps settle first (recovery replays them in the old box)
        if e.run.cluster!==nothing   # cluster list geometry; the control block keeps the volume
            realloc=CP.setup!(e.run.cluster.eng,box)
            realloc && _sync_mesh_perm!(e.run.cluster)
            e.build_pending=true
            bar=e.run.cluster.barostat   # device pressure control: grid reference = this setup
            if bar isa DeviceCRescale
                copyto!(view(bar.buf,_BARO_REF:_BARO_REF+2),Float64.(collect(box)))
            elseif bar isa DeviceMonteCarloBarostat
                copyto!(view(bar.buf,Int(_MC_REF):Int(_MC_REF+2)),Float64.(collect(box)))
            end
            NL.set_device_box!(e.run.neighbors,box,_coords(st))
        else
            realloc=NL.set_device_box!(e.run.neighbors,box,_coords(st))
            bar=e.run.barostat
            if bar isa DeviceCRescale
                copyto!(view(bar.buf,_BARO_REF:_BARO_REF+2),Float64.(collect(box)))
            elseif bar isa DeviceMonteCarloBarostat
                copyto!(view(bar.buf,Int(_MC_REF):Int(_MC_REF+2)),Float64.(collect(box)))
            end
        end
        e.stale_storage|=realloc
        e.stale=e.stale_storage || box!=e.graph_box
        e.fingerprint=_engine_fingerprint(st,e)
        e.moved=!st.force_valid
    catch err
        err isa ArgumentError || rethrow()
        _abandon_engine!(e,st)
    end
    return nothing
end
"""Recapture every step graph of `e` (regular, sampled and the pressure-event graph)."""
function _recapture!(e;warm::Bool=true)
    hi=_fast_high(e)
    e.plain,e.sampled=capture_graphs(e.run;warm,high=hi)
    e.event===nothing || (e.event=capture_event_graph(e.run;high=hi))
    e.virial===nothing || (e.virial=virial_trace_ok(e.run) ? capture_virial_graph(e.run;high=hi) : capture_crescale_virial_graph(e.run;high=hi,warm))
    e.fast===nothing || (e.fast=capture_fast_graph(e.run;high=hi))
    if e.tune!==nothing && !e.tune.decided   # restart the choice on the new graphs
        e.tune.alt=capture_fast_graph(e.run;high=true); e.tune.n=0; empty!(e.tune.samples)
    end
    e.sort===nothing || (e.sort=capture_sort_graph(e.run))
    e.prune===nothing || (e.prune=capture_known_graph(e.run,:prune;high=hi))
    e.build===nothing || (e.build=capture_known_graph(e.run,:build;high=hi))
    e.mc_step===nothing || (e.mc_step=capture_mc_step_graph(e.run;high=hi,warm))
    empty!(e.batches)
    if _has_barostat(e.run)
        bar=_baro_ctx(e.run).barostat
        if bar isa DeviceMonteCarloBarostat
            bar.mc_fast_graph[]=nothing
        end
    end
    warm && (e.build_pending=false)
    return nothing
end

function _refresh_graphs!(e::StateEngine,st)
    SC._engine_boundary!(e,st)
    _recapture!(e)
    e.graph_box=_box(st); e.stale=false; e.stale_storage=false
    return nothing
end

"""List maintenance for an evaluation outside `step!`: the displacement check at the
current coordinates and, when it requests one, a rebuild without sorting. An
overflow here is outside any step (step recovery cannot replay it), so it is
repaired here: grow the list, recapture the graphs, rebuild again."""
function _evaluation_list!(e::StateEngine)
    run=e.run; ws=run.neighbors
    decide_policy!(ws,run.r,Val(run.rebuild_policy))
    NL.device_neighbor_status(ws;check=false).requested || return nothing
    enqueue_rebuild!(run;reorder=false)
    status=NL.device_neighbor_status(ws;check=false)
    status.error==NL.DN_CAPACITY_ERROR || return nothing
    old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
    @info "Device engine: neighbor capacity $old → $cap (the system densified; evaluation outside step!)"
    NL.resize_capacity!(ws,cap)
    e.plain===nothing || _recapture!(e)   # evaluation-only engines have none
    NL.rearm_capacity_rebuild!(ws)
    enqueue_rebuild!(run;reorder=false)
    return nothing
end

"""Test hook: shrink the list to the current maximum row and rebuild it now, so the
next growth of a row overflows (capacity recovery tests). The first rebuild measures
the rows at the current positions (the last build's maximum may be smaller, and a
rebuild that overflows outside a step cannot be recovered); the second fills the
tightened list. Graphs are recaptured."""
function tighten_capacity!(st)
    e=st.engine; run=e.run; ws=run.neighbors
    NL.rearm_capacity_rebuild!(ws); enqueue_rebuild!(run)
    NL.resize_capacity!(ws,max(1,NL.device_neighbor_status(ws).required))
    NL.rearm_capacity_rebuild!(ws); enqueue_rebuild!(run)
    _recapture!(e)
    return st
end
"""Test hook (cluster-pair runs): shrink the outer list to half the current need, so
the next rebuild (requested here) overflows and is recovered at the next boundary.
Graphs are recaptured."""
function tighten_cluster_capacity!(st)
    e=st.engine; eng=e.run.cluster.eng
    if eng isa CP.CellMatrixEngine
        ns=Int(Array(eng.alloc_cnt)[1])
        mt=ns>0 ? Int(maximum(Array(eng.tile_cnt)[1:ns])) : 16
        CP.setup!(eng,eng.box;cap_col=Int(eng.cap_col),cap_t=max(1,mt÷2))
        _sync_mesh_perm!(e.run.cluster)
    else
        L=eng.list
        need=Int(Array(L.counts)[CP.CL_NE])
        CP._alloc_entries!(L,max(1,need÷2)); CP.request_build!(L)
    end
    _recapture!(e;warm=false)   # no eager build: the graph overflows
    e.build_pending=true
    return st
end

"""Test hook: the same two extra rebuilds as `tighten_capacity!`, without shrinking."""
function force_rebuild!(st)
    e=st.engine; run=e.run
    for _ in 1:2
        NL.rearm_capacity_rebuild!(run.neighbors); enqueue_rebuild!(run)
    end
    return st
end

_safe_free!(::Nothing)=nothing
_safe_free!(a::CuArray)=(CUDA.unsafe_free!(a); nothing)
_safe_free!(t::Tuple)=(foreach(_safe_free!,t); nothing)
_safe_free!(v::AbstractVector)=(eltype(v)<:CuArray && foreach(_safe_free!,v); nothing)
_safe_free!(x)=nothing

_dispose_ordering!(::Nothing)=nothing
function _dispose_ordering!(ow::OrderingWorkspace)
    _safe_free!(ow.scratch)
    _safe_free!(ow.virial_scratch)
    _safe_free!(ow.tag_scratch)
    _safe_free!(ow.cell_scratch)
    _safe_free!(ow.state)
    _safe_free!(ow.extra_real_scratch)
    _safe_free!(ow.extra_int_scratch)
    _safe_free!(ow.extra_mat_scratch)
    return nothing
end

_dispose_feature!(::EngineFeature)=nothing
function _dispose_feature!(f::RigidWaterFeature)
    _safe_free!(f.vcons)
    _safe_free!(f.solute_ids)
    _safe_free!(f.solute_imass)
    return nothing
end
function _dispose_feature!(f::ConstraintClustersFeature)
    _safe_free!(f.vclust)
    if f.ws.free_cache!==nothing
        _,fids,fim=f.ws.free_cache
        _safe_free!(fids)
        _safe_free!(fim)
        f.ws.free_cache=nothing
    end
    return nothing
end
_dispose_feature!(f::OUFeature)=(_safe_free!(f.col); nothing)
_dispose_feature!(f::BondFeature)=(_safe_free!(f.invalid); nothing)

_dispose_thermostat!(::Any)=nothing
function _dispose_thermostat!(th::LangevinData)
    _safe_free!(th.c64)
    _safe_free!(th.rr64)
    th.cT!==th.c64 && _safe_free!(th.cT)
    th.rrT!==th.rr64 && _safe_free!(th.rrT)
    return nothing
end
function _dispose_thermostat!(th::CSVRData)
    _safe_free!(th.kacc)
    _safe_free!(th.nacc)
    _safe_free!(th.cdof)
    _safe_free!(th.kfull)
    _safe_free!(th.nfull)
    return nothing
end
function _dispose_thermostat!(th::NHCData)
    _safe_free!(th.kacc)
    _safe_free!(th.nacc)
    hasproperty(th,:cdof) && _safe_free!(getproperty(th,:cdof))
    return nothing
end

_dispose_barostat!(::Nothing)=nothing
function _dispose_barostat!(bar::DeviceCRescale)
    _safe_free!(bar.buf)
    _safe_free!(bar.water_f23)
    # `in_water` is freshly allocated by `rw.in_water .| cc.in_cluster` only when both exist;
    # otherwise it aliases `st.rigid_water.in_water` or `st.constraint_clusters.in_cluster`.
    (bar.waters!==nothing && bar.clusters!==nothing) && _safe_free!(bar.in_water)
    return nothing
end
function _dispose_barostat!(bar::DeviceMonteCarloBarostat)
    bar.mc_fast_graph[]=nothing
    if bar.wlist_save[]!==nothing
        foreach(_safe_free!,bar.wlist_save[])
        bar.wlist_save[]=nothing
    end
    _safe_free!(bar.buf)
    _safe_free!(bar.reduce_scratch)
    _safe_free!(bar.r_save)
    _safe_free!(bar.unwrap_save)
    _safe_free!(bar.f_save)
    _safe_free!(bar.Epot_save)
    _safe_free!(bar.Vglobal_save)
    _safe_free!(bar.G_save)
    _safe_free!(bar.Vc_save)
    _safe_free!(bar.dG_save)
    _safe_free!(bar.dVc_save)
    _safe_free!(bar.free_idx)
    _safe_free!(bar.water_f23)
    _safe_free!(bar.mol_off)
    _safe_free!(bar.mol_atoms)
    _safe_free!(bar.mol_parent)
    _safe_free!(bar.mol_mass)
    _safe_free!(bar.mol_mass_T)
    _safe_free!(bar.whole_x)
    _safe_free!(bar.whole_y)
    _safe_free!(bar.whole_z)
    _safe_free!(bar.lmol_atom_off)
    _safe_free!(bar.lmol_lvl_ptr)
    _safe_free!(bar.lmol_lvl_off)
    _safe_free!(bar.lmol_atoms)
    _safe_free!(bar.lmol_parent)
    _safe_free!(bar.lmol_parent_atom)
    _safe_free!(bar.lmol_in)
    _safe_free!(bar.lmol_out)
    _safe_free!(bar.lmol_tour_len)
    _safe_free!(bar.lmol_mass)
    _safe_free!(bar.lmol_mass_T)
    _safe_free!(bar.lmol_invM)
    _safe_free!(bar.lwhole_x)
    _safe_free!(bar.lwhole_y)
    _safe_free!(bar.lwhole_z)
    _safe_free!(bar.mc_flags)
    return nothing
end

"""Free the GPU workspaces a replaced engine owns (never the state's arrays), in stream
order on the task stream. Otherwise their finalizers run later on other threads and can
land inside a graph capture of the replacing engine, invalidating it (seen 13 Oct once R3
phase 2 made every first evaluation create an evaluation-only engine)."""
function _dispose!(e::StateEngine)
    CUDA.device_synchronize()
    run=e.run
    # the state's cluster list outlives the run: it keeps its own copy of the device box
    if run.cluster!==nothing && CP.engine_geom(run.cluster.eng)===run.neighbors.geom
        CP.set_engine_geom!(run.cluster.eng,copy(run.neighbors.geom))
    end
    for x in (run.neighbors,run.neighbors.list,run.traversal,run.observables,run.fusion)
        x===nothing || _free_fields!(x)
    end
    _dispose_ordering!(run.ordering)
    foreach(_dispose_feature!,run.features)
    _dispose_thermostat!(run.thermostat)
    if run.mesh!==nothing
        _safe_free!(run.mesh.order)
        run.mesh.sorder!==run.mesh.order && _safe_free!(run.mesh.sorder)
        _safe_free!(run.mesh.xq)
    end
    run.barostat!==nothing && _dispose_barostat!(run.barostat)
    if run.cluster!==nothing
        if run.cluster.barostat!==nothing && run.cluster.barostat!==run.barostat
            _dispose_barostat!(run.cluster.barostat)
        end
        run.cluster.barostat=nothing
        run.cluster.spread_order!==nothing && run.cluster.spread_order!==run.cluster.order &&
            _safe_free!(run.cluster.spread_order)
        _safe_free!(run.cluster.order)
        _safe_free!(run.cluster.perm)
        _safe_free!(run.cluster.nsup)
        run.cluster.spread_order=nothing; run.cluster.order=nothing
        run.cluster.perm=nothing; run.cluster.nsup=nothing
        if run.cluster.static14!==nothing
            s14=run.cluster.static14
            _safe_free!(s14.ij); _safe_free!(s14.c0)
            _safe_free!(s14.ce); _safe_free!(s14.static_ok)
            run.cluster.static14=nothing
        end
    end
    empty!(e.batches)
    e.tune===nothing || (e.tune.alt=nothing; empty!(e.tune.samples))
    e.plain=nothing; e.sampled=nothing; e.event=nothing; e.virial=nothing; e.fast=nothing; e.sort=nothing; e.tune=nothing
    e.prune=nothing; e.build=nothing; e.mc_step=nothing
    CUDA.device_synchronize()
    return nothing
end
function _free_fields!(x)
    for f in fieldnames(typeof(x))
        _safe_free!(getfield(x,f))
    end
    return nothing
end

"""Hand the state back to the staged path."""

SC.step!(st::SC.SimulationState{T},spec::SC.NVESpec{T},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    _engine_step!(st,spec,dt,compute_energy)
SC.step!(st::SC.SimulationState{T},spec::Union{SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    _engine_step!(st,spec,dt,compute_energy)

function _engine_step!(st::SC.SimulationState{T},spec,dt::Real,compute_energy::Bool) where {T<:AbstractFloat}
    dtT=T(dt)
    all_before_step!(st)   # host-only feature hooks (e.g. an expired freeze turns off, as staged)
    isfinite(dtT) && dtT>zero(T) || throw(ArgumentError("dt must be finite and positive"))
    e=st.engine
    e isa StateEngine && e.host_call && error(_REENTRANT_PROVIDER)
    # A cell change (`set_box!`) only moved the cell and coordinates the engine follows:
    # forces at the new cell come from the engine instead of a recapture.
    (e isa StateEngine && e.moved && !st.force_valid && e.fingerprint==_fingerprint(st,dtT,spec)) &&
        SC._engine_evaluate!(e,st,false,_tether_active(e.run))
    e=st.engine
    # Fast path: host-only fingerprint (addresses, parameters, feature signature).
    # The support check (which may reduce coefficient arrays on the GPU) runs only
    # when the fingerprint changes, i.e. when a capture is due anyway.
    # `invalidate_forces!` (manual position/velocity edits) also recaptures: the
    # graph's first kick would otherwise consume forces of the old positions.
    if !(e isa StateEngine) || !st.force_valid || e.fingerprint!=_fingerprint(st,dtT,spec)
        # Staged input checks (e.g. a Langevin spec's noise is built for its own dt)
        # throw before anything changes; dt is in the fingerprint, so they run on each change.
        SC.validate_integrator_inputs!(spec,st,dtT)
        if !engine_supported(st,spec)   # no staged fallback
            r=engine_unsupported_reason(st,spec)
            throw(ArgumentError("The device engine does not run this state: " * something(r,"unsupported configuration")))
        end
        e===nothing || (SC._engine_boundary!(e,st); _dispose!(e))
        st.engine=nothing
        # Staged NVE/CSVR clear the stochastic heat/work channels after another integrator.
        if spec isa Union{SC.NVESpec,SC.CSVRSpec,SC.NHCSpec} && st.last_integrator!=SC.integrator_id(spec)
            fill!(st.dq,zero(T)); fill!(st.dU,zero(T))
        end
        st.engine=e=_capture_engine(st,dtT,spec)
    end
    e.stale && _refresh_graphs!(e,st)  # the box changed since capture (barostat event)
    # A periodic boundary bounds how long a latched overflow can wait for its recovery
    # (later launches are no-ops until then) and the recorded flags of a long run.
    length(e.flags)>=BOUNDARY_LAUNCHES && SC._engine_boundary!(e,st)
    kind=_launch_kind(st,e,compute_energy)
    compute_energy && _has_barostat(e.run) && _refresh_baro_full_virial!(e.run)
    g=kind==5 ? e.mc_step : kind==6 ? e.sampled : kind==3 ? e.virial : kind==2 ? e.event : kind==1 ? e.sampled : e.plain
    # host-scheduled fixed intervals: plain steps between scheduled ones need no list decision
    (kind==0 && !e.build_pending && e.fast!==nothing && !scheduled_step(e.run,e.device_step0+e.launched)) && (g=e.fast)
    # host-scheduled known decisions: a scheduled plain step prunes, a build step also rebuilds
    (kind==0 && !e.build_pending && g===e.plain && e.prune!==nothing) && (g=build_step(e.run,e.device_step0+e.launched) ? e.build : e.prune)
    # host-scheduled sorting: a plain step at or past the due step is the sort step (flag 4)
    if kind==0 && e.sort!==nothing && e.device_step0+e.launched>=e.sort_due
        g=e.sort; kind=Int8(4); e.sort_due=e.device_step0+e.launched+e.run.ordering.interval
        st.last_reorder_step=max(st.last_reorder_step,st.step)
    end
    if g===e.fast && e.tune!==nothing && !e.tune.decided
        _tuned_launch!(e.tune,e)   # the first fast steps choose the mesh priority
    else
        g isa SplitStep ? _launch_split!(g,e,st) : CUDA.launch(g)
    end
    e.launched+=1; e.moved=false
    e.build_pending && g!==e.fast && (e.build_pending=false)
    push!(e.flags,kind)
    # Device steps end with forces (and, when sampled, energies) at the new positions.
    st.force_valid=true
    st.energy_valid=(kind==1 || kind==6)
    # an event step's graph computes no energies (the barostat read its virial a step
    # earlier); energies requested on it come from one evaluation at the new positions
    kind==2 && compute_energy && SC._engine_evaluate!(e,st,true,_tether_active(e.run))
    # device Monte Carlo barostat: attempt one volume move at completed step boundaries
    if _is_mc_barostat(st.pressure_control) && (st.step+1)%st.pressure_control.interval==0
        device_mc_barostat_attempt!(e,st;use_fast=(kind==Int8(5)))
    end
    all_after_step!(st)
    st.step+=1
    st.last_integrator=SC.integrator_id(spec)
    return nothing
end

"""Graph of the next launch: 2 for a device C-rescale event (every `interval` steps of the
host step counter), 5 for a lightweight MC-energy step (skipping observables/virials),
6 for a full sampled step followed by an MC attempt, 1 for a sampled step (requested or
the step before a C-rescale event whose end-of-step virial the event reads), 3 for a
virial-trace step before C-rescale, 0 otherwise. Host bookkeeping only."""
function _launch_kind(st,e,compute_energy::Bool)
    pc=st.pressure_control
    pc===nothing && return Int8(compute_energy)
    if _is_mc_barostat(pc)
        if (st.step+1)%pc.interval==0
            return (!compute_energy && e.mc_step!==nothing) ? Int8(5) : Int8(6)
        end
        return Int8(compute_energy)
    end
    e.event===nothing && return Int8(compute_energy)
    (st.step+1)%pc.interval==0 && return Int8(2)
    compute_energy && return Int8(1)
    (st.step+2)%pc.interval==0 && return e.virial===nothing ? Int8(1) : Int8(3)
    return Int8(0)
end

"""Launch the segments of a split step with the host force hook between them.
If the hook throws, the step stops after its drift, as on the staged path: forces
are marked invalid, so the next step recaptures from the current positions (the
device step counter has not advanced)."""
function _launch_split!(g::SplitStep,e::StateEngine,st;first::Int=1,resume=nothing)
    f=_host_feature(e.run); n=length(g.segments)
    for k in first:n
        CUDA.launch(k==first && resume!==nothing ? resume : g.segments[k])
        k==n && break
        e.host_call=true
        try
            host_force!(f,st,g.energy && k==n-1)
        catch
            st.force_valid=false; st.energy_valid=false
            rethrow()
        finally
            e.host_call=false
        end
    end
    return nothing
end

SC.step_graph!(st::SC.SimulationState{T},spec::Union{SC.NVESpec{T},SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    SC.step!(st,spec,dt;compute_energy)

# Maximum consecutive plain (kind==0, no barostat event/virial/MC, no freeze expiry, no sort due)
# steps starting at `st.step` within `limit`.
function _plain_batch_limit(st,e::StateEngine,limit::Int)
    cap=min(limit,BOUNDARY_LAUNCHES-length(e.flags))
    cap<=0 && return 0
    if st.freeze_mode!=SC.FREEZE_NONE && st.freeze_until>=0
        cap=min(cap,max(0,st.freeze_until-st.step))
    end
    if e.sort!==nothing
        dstep=e.device_step0+e.launched
        cap=min(cap,max(0,e.sort_due-dstep))
    end
    pc=st.pressure_control
    if pc!==nothing && (_is_mc_barostat(pc) || e.event!==nothing)
        iv=pc.interval
        r=(st.step+1)%iv
        to_ev=r==0 ? 0 : (iv-r)
        if _is_mc_barostat(pc)
            cap=min(cap,to_ev)
        else
            cap=min(cap,max(0,to_ev-1))
        end
    end
    return cap
end

# Build a plain host-scheduled step-kind vector of length K starting at device phase `pl = dstep % nl`.
function _plain_schedule_kinds(pl::Integer,K::Integer,nl::Integer,np::Integer,known::Bool)
    pli=Int(pl); Ki=Int(K); nli=Int(nl); npi=Int(np)
    kinds=Vector{Symbol}(undef,Ki)
    @inbounds for k in 0:(Ki-1)
        p=(pli+k)%nli
        kinds[k+1]=p==0 ? (known ? :build : :plain) :
                   (p%npi==0 ? (known ? :prune : :plain) : :fast)
    end
    return kinds
end

# Choose full-cycle barostat super-batch `(key, K, mode, kinds_or_nothing)` covering an entire
# `iv`-step NPT-MC or NPT-CR cycle (`2 <= iv <= MAX_SUPER_BATCH_STEPS[]`) in one CUDA graph.
function _select_super_batch_plan(st,e::StateEngine,rem::Int)
    run=e.run
    (run.cluster!==nothing && !e.build_pending) || return nothing
    pc=st.pressure_control
    pc===nothing && return nothing
    iv=pc.interval
    (2<=iv<=MAX_SUPER_BATCH_STEPS[] && rem>=iv && (st.step%iv)==0) || return nothing
    if st.freeze_mode!=SC.FREEZE_NONE && st.freeze_until>=0 && (st.freeze_until-st.step)<iv
        return nothing
    end
    if e.sort!==nothing && (e.sort_due-(e.device_step0+e.launched))<iv
        return nothing
    end
    is_mc=_is_mc_barostat(pc)
    if is_mc
        e.mc_step!==nothing || return nothing
    else
        (e.event!==nothing && e.virial!==nothing) || return nothing
    end
    mode=is_mc ? :mc : :cr
    eng=run.cluster.eng
    if e.fast!==nothing
        nl=Int(CP.engine_nstlist(eng)); np=Int(CP.engine_nstprune(eng))
        dstep=e.device_step0+e.launched
        pl=dstep%nl; known=e.prune!==nothing
        key=is_mc ? (:npt_mc_cycle,iv,pl,nl,np,known) : (:npt_cr_cycle,iv,pl,nl,np,known)
        haskey(e.batches,key) && return (key,iv,mode,nothing)
        length(e.batches)<MAX_CACHED_BATCHES[] || return nothing
        kinds=Vector{Symbol}(undef,iv)
        if is_mc
            @inbounds for k in 0:(iv-2)
                p=(pl+k)%nl
                kinds[k+1]=p==0 ? (known ? :build : :plain) :
                           (p%np==0 ? (known ? :prune : :plain) : :fast)
            end
            pm=(pl+iv-1)%nl
            @inbounds kinds[iv]=pm==0 ? (known ? :mc_build : :mc_step) :
                                (pm%np==0 ? (known ? :mc_prune : :mc_step) : :mc_fast)
        else
            @inbounds for k in 0:(iv-3)
                p=(pl+k)%nl
                kinds[k+1]=p==0 ? (known ? :build : :plain) :
                           (p%np==0 ? (known ? :prune : :plain) : :fast)
            end
            pv=(pl+iv-2)%nl
            @inbounds kinds[iv-1]=pv==0 ? (known ? :virial_build : :virial) :
                                  (pv%np==0 ? (known ? :virial_prune : :virial) : :virial_fast)
            pe=(pl+iv-1)%nl
            is_cm=eng isa CP.CellMatrixEngine
            @inbounds kinds[iv]=is_cm ? :event :
                                (pe==0 ? (known ? :event_build : :event) :
                                 (pe%np==0 ? (known ? :event_prune : :event) : :event_fast))
        end
        return (key,iv,mode,kinds)
    end
    key=is_mc ? (:npt_mc_plain,iv) : (:npt_cr_plain,iv)
    haskey(e.batches,key) && return (key,iv,mode,nothing)
    length(e.batches)<MAX_CACHED_BATCHES[] || return nothing
    kinds=is_mc ? Symbol[fill(:plain,iv-1)...,:mc_step] : Symbol[fill(:plain,iv-2)...,:virial,:event]
    return (key,iv,mode,kinds)
end

# Choose canonical plain batch `(key, kinds)` of length K in 2..avail for the current device step.
# Supports arbitrary-phase full list cycles in NVT / partial cycles while keeping cache bounded.
function _select_batch_plan(e::StateEngine,avail::Int)
    avail<2 && return nothing
    maxb=max(2,MAX_BATCH_STEPS[])
    run=e.run
    if run.cluster!==nothing && e.fast!==nothing
        nl=Int(CP.engine_nstlist(run.cluster.eng)); np=Int(CP.engine_nstprune(run.cluster.eng))
        dstep=e.device_step0+e.launched
        pl=dstep%nl; pp=dstep%np
        known=e.prune!==nothing
        pending=e.build_pending
        if !pending && nl<=maxb && avail>=nl
            key=(:list_cycle,pl,nl,np,known)
            if pl==0 || haskey(e.batches,key) || length(e.batches)<MAX_CACHED_BATCHES[]
                return key,_plain_schedule_kinds(pl,nl,nl,np,known)
            end
        end
        if pp==0 && np>=2 && np<=maxb && avail>=np
            first_k=pl==0 ? (known ? :build : :plain) : ((known && !pending) ? :prune : :plain)
            key=(:prune_cycle,first_k,np)
            if haskey(e.batches,key) || length(e.batches)<MAX_CACHED_BATCHES[]
                kinds=Symbol[first_k,fill(:fast,np-1)...]
                return key,kinds
            end
        end
        if pp>0
            kf=min(avail,np-pp,maxb)
            if kf>=2
                key=pending ? (:pending_fast,kf) : (:fast_only,kf)
                if haskey(e.batches,key) || length(e.batches)<MAX_CACHED_BATCHES[]
                    if pending
                        return key,Symbol[:plain,fill(:fast,kf-1)...]
                    end
                    return key,fill(:fast,kf)
                end
            end
        end
        return nothing
    end
    for K in (min(20,maxb),min(10,maxb),min(4,maxb))
        if K>=2 && avail>=K
            key=(:plain_batch,K)
            if haskey(e.batches,key) || length(e.batches)<MAX_CACHED_BATCHES[]
                return key,fill(:plain,K)
            end
        end
    end
    return nothing
end

function _engine_step_many!(st::SC.SimulationState{T},spec,dt::Real,nsteps::Int,compute_energy::Bool) where {T<:AbstractFloat}
    nsteps<=0 && return nothing
    if nsteps==1 || compute_energy || !BATCH_GRAPH[]
        for _ in 1:nsteps
            _engine_step!(st,spec,dt,compute_energy)
        end
        return nothing
    end
    dtT=T(dt)
    isfinite(dtT) && dtT>zero(T) || throw(ArgumentError("dt must be finite and positive"))
    done=0
    all_before_step!(st)
    if !(st.engine isa StateEngine) || !st.force_valid || st.engine.stale ||
       st.engine.fingerprint!=_fingerprint(st,dtT,spec)
        _engine_step!(st,spec,dt,false)
        done+=1
        done>=nsteps && return nothing
    end
    e=st.engine
    if e.plain isa SplitStep
        while done<nsteps
            _engine_step!(st,spec,dt,false)
            done+=1
        end
        return nothing
    end
    while done<nsteps
        all_before_step!(st)
        e=st.engine
        if !(e isa StateEngine) || !st.force_valid || e.stale ||
           e.fingerprint!=_fingerprint(st,dtT,spec) ||
           (e.tune!==nothing && !e.tune.decided)
            _engine_step!(st,spec,dt,false)
            done+=1
            continue
        end
        length(e.flags)>=BOUNDARY_LAUNCHES && SC._engine_boundary!(e,st)
        rem=nsteps-done
        splan=_select_super_batch_plan(st,e,rem)
        if splan!==nothing
            skey,K,smode,skinds=splan
            if !isempty(e.flags) && length(e.flags)+K>BOUNDARY_LAUNCHES
                SC._engine_boundary!(e,st)
                (e.stale || e.build_pending) && continue
                # Re-select in case recovery changed device_step0/launched or cleared batches
                splan=_select_super_batch_plan(st,e,rem)
                splan===nothing && continue
                skey,K,smode,skinds=splan
            end
            g=get(e.batches,skey,nothing)
            if g===nothing
                g=capture_batch_steps(e.run,skinds;high=_fast_high(e),warm=false)
                e.batches[skey]=g
            end
            CUDA.launch(g)
            e.launched+=K; e.moved=false
            nold=length(e.flags); resize!(e.flags,nold+K)
            @inbounds for j in (nold+1):(nold+K)
                e.flags[j]=Int8(0)
            end
            if smode===:mc
                @inbounds e.flags[nold+K]=Int8(5)
            else
                @inbounds (e.flags[nold+K-1]=Int8(3); e.flags[nold+K]=Int8(2))
            end
            st.force_valid=true
            st.energy_valid=false
            all_after_step!(st)
            st.step+=K
            st.last_integrator=SC.integrator_id(spec)
            done+=K
            continue
        end
        if !isempty(e.flags) && e.fast!==nothing && !e.build_pending && e.run.cluster!==nothing
            nl_p=Int(CP.engine_nstlist(e.run.cluster.eng))
            if nl_p<=max(2,MAX_BATCH_STEPS[]) && rem>=nl_p && length(e.flags)+nl_p>BOUNDARY_LAUNCHES
                SC._engine_boundary!(e,st)
                (e.stale || e.build_pending) && continue
            end
        end
        avail=_plain_batch_limit(st,e,rem)
        plan=avail>=2 ? _select_batch_plan(e,avail) : nothing
        if plan===nothing
            _engine_step!(st,spec,dt,false)
            done+=1
            continue
        end
        key,kinds=plan
        K=length(kinds)
        g=get(e.batches,key,nothing)
        if g===nothing
            g=capture_batch_steps(e.run,kinds;high=_fast_high(e))
            e.batches[key]=g
        end
        CUDA.launch(g)
        e.launched+=K; e.moved=false
        e.build_pending && kinds[1]!==:fast && (e.build_pending=false)
        nold=length(e.flags); resize!(e.flags,nold+K)
        @inbounds for j in (nold+1):(nold+K)
            e.flags[j]=Int8(0)
        end
        st.force_valid=true
        st.energy_valid=false
        all_after_step!(st)
        st.step+=K
        st.last_integrator=SC.integrator_id(spec)
        done+=K
    end
    return nothing
end

SC.step_many!(st::SC.SimulationState{T},spec::SC.NVESpec{T},dt::Real,nsteps::Integer;compute_energy::Bool=false) where {T<:AbstractFloat}=
    _engine_step_many!(st,spec,dt,Int(nsteps),compute_energy)
SC.step_many!(st::SC.SimulationState{T},spec::Union{SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real,nsteps::Integer;compute_energy::Bool=false) where {T<:AbstractFloat}=
    _engine_step_many!(st,spec,dt,Int(nsteps),compute_energy)

"""Explicit host boundary for a state advanced by the device engine (no-op otherwise)."""
synchronize_state!(st::SC.SimulationState)=(SC._engine_boundary!(st.engine,st); st)

# Direct integrator-observable reads need the same freshness as full step samples.
function SC._ensure_csvr_report_sample!(e::StateEngine,st,spec)
    csvr_lazy_report(e.run) && SC._engine_boundary!(e,st)
    return nothing
end
