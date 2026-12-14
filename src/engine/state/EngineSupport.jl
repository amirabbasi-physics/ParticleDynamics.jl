# Included in ParticleDynamics.DeviceEngine. Configuration support predicates,
# pair-model selection, neighbor-list skin/mode policy, and state accessors.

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

function engine_settings(N::Integer,density::Real;cutoff::Real=2.5,dims::Integer=3)
    # 2D: area density, disc of radius rc (provisional: classes measured in 3D)
    neighbors=dims==3 ? density*4pi/3*cutoff^3 : density*pi*cutoff^2
    size_class=N<=30_000 ? 1 : N<=300_000 ? 2 : 3
    density_class=neighbors<9.8 ? 1 : neighbors<36.0 ? 2 : neighbors<72.0 ? 3 : 4
    b,f,s,u,c=ENGINE_SETTINGS[(size_class,density_class)]
    return (;build_lanes=b,force_lanes=f,skin=s*cutoff/2.5,fused=u,cell_sub=c)
end

# Charged states on the dense list (15 Oct 2026): charges, a mesh solver without Coulomb
# exceptions or bonded exclusions (excluded pairs need reciprocal-space subtraction on the
# cluster backend), 3D.
_ell_charged_ok(st)=st.electrostatics!==nothing && st.charge!==nothing && st.rz!==nothing &&
    length(st.electrostatics.exj)==0 && isempty(st.electrostatics.lj_exceptions) && isempty(st.lj_exceptions) &&
    !(st.bonds!==nothing && st.exclude_bonded)

# Cluster-backend helpers (`SC._cluster_supported` / `SC._cluster_engine!`) now handle
# `:additive` and `:replace_pairs` natively (including attaching `cluster_edge_specs`).
_with_additive_hidden(f,st::SC.SimulationState)=f()

"""Device pair model, its coefficient arrays and the neighbor-list cutoff
(largest pair cutoff) for the state's nonbonded description."""
function pair_model(st::SC.SimulationState{T,Tf}) where {T,Tf}
    if st.external_potential!==nothing && SC.external_force_mode(st.external_potential)===:replace
        pot=st.external_potential
        if SC.needs_neighbor_list(pot)
            rc=hasproperty(st.nbh,:cutoff) ? Float64(st.nbh.cutoff) : Float64(st.pair_lj.rcut)
            return NoPairs(),(),rc
        elseif st.coll_enabled
            _,_,rc=_lj_pair_model(st)
            return NoPairs(),(),rc
        else
            rc_raw=hasproperty(st.nbh,:cutoff) ? Float64(st.nbh.cutoff) : Float64(st.pair_lj.rcut)
            return NoPairs(),(),min(rc_raw,minimum(Float64.(_box(st)))/4)
        end
    end
    m,data,rc=_lj_pair_model(st)
    s=st.electrostatics
    (s===nothing || st.nonbonded_backend===:cluster) && return m,data,rc
    coul=SC._coulomb_poly_for_solver(s,Tf)
    return ChargedPairs(m,coul,Tf(0.5*Float64(s.C)*Float64(s.selfc))),(data...,st.charge),max(rc,Float64(s.spec.real_cutoff))
end

function _lj_pair_model(st::SC.SimulationState{T,Tf}) where {T,Tf}
    if st.pair_potential!==nothing
        pot=st.pair_potential
        pot isa SC.AbstractPairPotential ||
            throw(ArgumentError("AbstractClusterPairFunctor runs on the :cluster nonbonded backend (set_nonbonded_backend!(st, :cluster))."))
        return CustomPairModel(pot),SC.pair_data(pot,st),Float64(SC.pair_cutoff(pot))
    end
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
    rsw=Tf(st.vdw_switch_distance)
    if st.sigma_pair!==nothing
        if switched
            mode=mod===:force_switch ? 1 : 2
            return PairMatrixSwitchedLJ{Tf,mode}(rsw,rsw*rsw),(st.typeid,st.sigma_pair,st.epsilon_pair,st.rcut_pair),
                Float64(maximum(st.rcut_pair))
        end
        return (wca ? PairMatrixWCA() : PairMatrixLJ{shift}()),(st.typeid,st.sigma_pair,st.epsilon_pair,st.rcut_pair),
            Float64(maximum(st.rcut_pair))
    elseif st.sigma_particle!==nothing
        switched && throw(ArgumentError("vdw_modifier=:$(mod) does not support per-particle mixed sigma LJ on the :ell backend."))
        return (wca ? MixedSigmaWCA{Tf}(lj.ϵ,st.rcut_factor) :
                MixedSigmaLJ{Tf}(lj.ϵ,st.rcut_factor,shift ? lj_cutoff_energy(one(Tf),lj.ϵ,st.rcut_factor) : zero(Tf))),
            (st.sigma_particle,),Float64(st.rcut_factor)*Float64(maximum(st.sigma_particle))
    elseif wca
        m=UniformWCA(lj.ϵ,lj.σ)
        return m,(),max(Float64(lj.rcut),sqrt(Float64(m.rc2)))
    elseif switched
        return UniformSwitchedLJ(Tf,lj.ϵ,lj.σ,rsw,lj.rcut,mod),(),Float64(lj.rcut)
    end
    return UniformLJ{Tf}(lj.ϵ,lj.σ,lj.rcut^2,shift ? lj_cutoff_energy(lj.σ,lj.ϵ,lj.rcut) : zero(Tf)),(),Float64(lj.rcut)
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
function _triclinic_sheared_reason(st::SC.SimulationState)
    sheared = st.triclinic_box !== nothing && !Definitions.is_orthorhombic(st.triclinic_box)
    tri_baro = st.pressure_control !== nothing && hasproperty(st.pressure_control.control, :mode) &&
               st.pressure_control.control.mode === :triclinic
    (sheared || tri_baro) || return nothing
    st.nonbonded_backend === :cluster ||
        return "sheared triclinic cells and :triclinic barostats require the :cluster nonbonded backend"
    (st.electrostatics === nothing && st.dispersion === nothing) ||
        return "sheared triclinic cells and :triclinic barostats do not support long-range mesh solvers yet"
    (st.rigid_water === nothing && st.constraint_clusters === nothing) ||
        return "sheared triclinic cells and :triclinic barostats do not support holonomic constraints (rigid water / constraint clusters) yet"
    st.freeze_mode == SC.FREEZE_NONE ||
        return "sheared triclinic cells do not support freeze constraints yet"
    return nothing
end

function engine_supported(st::SC.SimulationState,spec)
    # lattice dispersion runs on the cluster-pair backend only
    (st.dispersion===nothing || st.nonbonded_backend===:cluster) || return false
    _triclinic_sheared_reason(st)===nothing || return false
    spec isa SC.NVESpec || langevin_supported(st,spec) || csvr_supported(st,spec) || nhc_supported(st,spec) ||
        brownian_supported(st,spec) || return false
    _pressure_control_reason(st,spec)===nothing || return false   # device pressure control
    if st.external_potential!==nothing
        mode=SC.external_force_mode(st.external_potential)
        mode===:replace && return external_supported(st,spec)
        mode in (:additive,:replace_pairs) || return false
        (mode===:replace_pairs && st.nonbonded_backend!==:cluster) && return false
        (SC.is_device_capturable(st.external_potential) || st.tag===nothing) || return false
    end
    st.nonbonded_backend===:cluster && return cluster_supported(st,spec)
    st.pair_potential isa ClusterPairs.AbstractClusterPairFunctor && return false
    kind_ok=st.pair_potential!==nothing ||
        st.nb_kind in (SC.NB_KIND_LJ,SC.NB_KIND_WCA,SC.NB_KIND_NONE) ||
        (st.nb_kind==SC.NB_KIND_SOFTREP && st.softrep!==nothing && st.sigma_pair===nothing && st.sigma_particle===nothing)
    pairs_ok=st.pair_potential!==nothing || st.sigma_pair===nothing || (st.epsilon_pair!==nothing && st.rcut_pair!==nothing)
    return (st.rz!==nothing ? st.box3!==nothing : st.box2!==nothing) && kind_ok && pairs_ok &&
        st.nonbonded_backend===:ell && st.nbh isa Union{NL.NeighborMatrix,NL.AllPairsNeighborMatrix,NL.StencilNeighborMatrix} &&
        bonded_supported(st) &&
        (st.electrostatics===nothing || _ell_charged_ok(st)) &&
        _rigid_ok(st,spec) && st.cluster===nothing &&
        _list_feasible(st)
end

"""Why the device engine does not take `st` with `spec` (`nothing`: it does). Every
public step runs on the engine (no staged fallback), so these become errors."""
function engine_unsupported_reason(st::SC.SimulationState,spec)
    r=_integrator_reason(st,spec); r===nothing || return r
    r=_pressure_control_reason(st,spec); r===nothing || return r
    r=_triclinic_sheared_reason(st); r===nothing || return r
    if st.external_potential!==nothing
        mode=SC.external_force_mode(st.external_potential)
        if mode===:replace
            external_supported(st,spec) && return nothing
            return "external force providers with external_force_mode=:replace need an unsorted :ell state without bonds, " *
                "electrostatics or dispersion (rigid water / constraint clusters require is_device_capturable=true); " *
                "collision counting with a provider needs the cell-list backend"
        elseif mode===:replace_pairs
            st.nonbonded_backend===:cluster ||
                return "external_force_mode=:replace_pairs runs on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
            (!SC.is_device_capturable(st.external_potential) && st.tag!==nothing) &&
                return "host-synced :replace_pairs external potentials require spatial_reorder=false"
        elseif mode!==:additive
            return "external_force_mode must be :replace, :additive or :replace_pairs; got :$(mode)"
        elseif !SC.is_device_capturable(st.external_potential) && st.tag!==nothing
            return "host-synced additive external potentials require spatial_reorder=false"
        end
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
    st.pair_potential isa ClusterPairs.AbstractClusterPairFunctor &&
        return "AbstractClusterPairFunctor runs on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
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
    if st.external_potential!==nothing
        pot=st.external_potential
        if _is_mc_barostat(st.pressure_control)
            (SC.is_device_capturable(pot) || SC._has_custom_external_energy(pot,st)) ||
                return "device Monte Carlo barostat with an external potential requires is_device_capturable(pot)=true or a specialized external_energy(pot, st) method"
        else
            (SC.is_device_capturable(pot) && (SC.provides_virial(pot) || SC.provides_vtrace(pot))) ||
                return "device pressure control with an external potential requires is_device_capturable(pot)=true and provides_virial(pot)=true or provides_vtrace(pot)=true"
        end
    end
    st.coll_enabled && return "device pressure control does not support collision counting"
    st.freeze_mode==SC.FREEZE_NONE || return "device pressure control requires all particles mobile (no freeze controls)"
    if _is_mc_barostat(st.pressure_control)
        (st.rz!==nothing && st.box3!==nothing) || return "device Monte Carlo barostat requires a 3D periodic system"
        return nothing
    end
    if st.nonbonded_backend!==:cluster   # ELL (device pressure control on the dense list): 3D pair potentials without topology
        (st.rz!==nothing && st.box3!==nothing) || return "device pressure control on the dense list is 3D"
        ext_rep = st.external_potential!==nothing && SC.external_force_mode(st.external_potential)===:replace
        (st.bonds===nothing && st.bonded===nothing && (st.electrostatics===nothing || _ell_charged_ok(st)) &&
         (ext_rep || (st.rigid_water===nothing && st.constraint_clusters===nothing))) ||
            return "device pressure control with bonds, electrostatics or rigid water runs on the cluster-pair backend (set_nonbonded_backend!(st, :cluster))"
        if (st.pair_potential!==nothing) ||
           ((st.sigma_pair===nothing || (st.epsilon_pair!==nothing && st.rcut_pair!==nothing)) &&
            !(st.nb_kind==SC.NB_KIND_SOFTREP && st.softrep===nothing))
            first(_ell_list_mode(st)) &&
                return "device pressure control needs a cell grid (the box is too small for the list radius)"
        end
    end
    spec isa Union{SC.NVESpec,SC.CSVRSpec,SC.NHCSpec,SC.VVSpec,SC.BAOABSpec,SC.GSMSpec} ||
        return "device pressure control supports NVE, CSVR, Nosé–Hoover and the Langevin (BAOAB/GSM/VV) integrators"
    return nothing
end

"""cluster-pair states (`set_nonbonded_backend!(st, :cluster)`): 3D, LJ (uniform or
pair table), custom `AbstractPairPotential` / `AbstractClusterPairFunctor`, or no vdW term,
with or without an electrostatics/dispersion solver; supports `:additive` and `:replace_pairs`
external potentials (rejects `:replace` providers). Euler–Heun runs two cluster evaluations per step."""
function cluster_supported(st::SC.SimulationState,spec)
    st.rz!==nothing && st.box3!==nothing || return false
    _pressure_control_reason(st,spec)===nothing || return false
    _triclinic_sheared_reason(st)===nothing || return false
    ext_ok = st.external_potential===nothing ||
        SC.external_force_mode(st.external_potential) in (:additive,:replace_pairs)
    ext_ok || return false
    (try SC._cluster_supported(st); true catch; false end) || return false
    return bonded_supported(st) && _rigid_ok(st,spec) &&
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
    eskin=engine_config().skin
    isnan(eskin) || return Float64(eskin)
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

"""Choice of mesh priority (`high=false` vs `high=true`):
- In `step_many!` (production path), tunes directly on the actual K-step batched CUDA graph
  by alternating `high=true` and `high=false` on matched-workload batches (after 1 warm batch),
  timed with `CuEvent`s, picking the lower median in ~5–7 batches (<15 ms on typical systems).
- In single-step `step!`, alternates `e.fast` and `t.alt` after `MESH_TUNE_WARM` launches.
The physics is identical either way."""
mutable struct MeshTune
    alt::Any                    # high-priority single-step fast graph (lazy; until decided)
    n::Int                      # single-step fast launches seen
    samples::Vector{Any}        # (start event, stop event, high) for single-step tuning
    decided::Bool
    high::Bool                  # the choice once decided
    bn::Int                     # batch launches seen during batch tuning
    bsig::Any                   # matched batch workload signature (K, nbuilds, nprunes)
    bsamples::Vector{Any}       # (start event, stop event, high) for batch tuning
    bcache::Dict{Any,Any}       # (key, high) => CuGraphExec during batch tuning
    brepeat::Bool               # true when batch key repeats every launch
end
MeshTune(alt=nothing)=MeshTune(alt,0,Any[],false,false,0,nothing,Any[],Dict{Any,Any}(),false)
const MESH_TUNE_WARM=40
const MESH_TUNE_BLOCK=8
const MESH_TUNE_ROUNDS=4

_fast_high(e)=e.tune===nothing ? engine_config().mesh_priority : e.tune.decided && e.tune.high

function _clear_batch_tune!(t::MeshTune)
    t.bn=0; t.bsig=nothing; empty!(t.bsamples); empty!(t.bcache); t.brepeat=false
    return nothing
end

function _apply_mesh_tune_winner!(e,t::MeshTune;from_batch::Bool=false)
    if t.high
        if !from_batch
            r_ev=_respa_default_role(e.run,:event); r_vi=_respa_default_role(e.run,:virial); r_f=_respa_default_role(e.run,:fast)
            e.fast===nothing || (e.fast=t.alt!==nothing ? t.alt : capture_fast_graph(e.run;high=true,respa_role=r_f))
            e.prune===nothing || (e.prune=capture_known_graph(e.run,:prune;high=true,respa_role=r_f))
            e.build===nothing || (e.build=capture_known_graph(e.run,:build;high=true,respa_role=r_f))
            e.event===nothing || (e.event=capture_event_graph(e.run;high=true,respa_role=r_ev))
            e.virial===nothing || (e.virial=virial_trace_ok(e.run) ? capture_virial_graph(e.run;high=true,respa_role=r_vi) : capture_crescale_virial_graph(e.run;high=true,warm=false,respa_role=r_vi))
            e.mc_step===nothing || (e.mc_step=capture_mc_step_graph(e.run;high=true,warm=false,respa_role=r_ev))
        end
        e.respa_singles===nothing || empty!(e.respa_singles)
        if _has_barostat(e.run)
            bar=_baro_ctx(e.run).barostat
            bar isa DeviceMonteCarloBarostat && (bar.mc_fast_graph[]=nothing)
        end
    end
    t.alt=nothing; empty!(t.samples); _clear_batch_tune!(t); t.decided=true
    return nothing
end

@inline function _respa_default_role(run,kind::Symbol)
    (run.cluster===nothing || !_respa_active(run.cluster)) && return :none
    kind===:event && return :last
    kind===:virial && return run.cluster.mts_interval==2 ? :first : :mid
    return :first
end

function _batch_tune_sig(kinds::AbstractVector{Symbol})
    nb=0; np=0
    @inbounds for k in kinds
        if k===:build || k===:mc_build || k===:virial_build || k===:event_build
            nb+=1
        elseif k===:prune || k===:mc_prune || k===:virial_prune || k===:event_prune
            np+=1
        end
    end
    return (length(kinds),nb,np)
end

@inline function _batch_key_repeating(key)
    key isa Tuple || return false
    tag=key[1]
    (tag===:list_cycle || tag===:plain_batch) && return true
    if (tag===:npt_mc_cycle || tag===:npt_cr_cycle) && length(key)>=5
        return key[2]%key[5]==0
    end
    return false
end

@inline function _batch_tune_eligible(key)
    key isa Tuple || return false
    tag=key[1]
    return tag===:list_cycle || tag===:npt_mc_cycle || tag===:npt_cr_cycle ||
           tag===:npt_mc_plain || tag===:npt_cr_plain || tag===:plain_batch
end

function _tuned_batch_launch!(t::MeshTune,e,key,kinds::AbstractVector{Symbol};warm::Bool=true)
    if t.bn==0
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    if !_batch_tune_eligible(key)
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    sig=_batch_tune_sig(kinds)
    if t.bsig===nothing
        t.bsig=sig
        t.brepeat=_batch_key_repeating(key)
    end
    if sig!=t.bsig
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    if t.brepeat
        if !haskey(t.bcache,(key,false))
            g=capture_batch_steps(e.run,kinds;high=false,warm)
            t.bcache[(key,false)]=g
            CUDA.launch(g)
            t.bn+=1
            return nothing
        elseif !haskey(t.bcache,(key,true))
            g=capture_batch_steps(e.run,kinds;high=true,warm)
            t.bcache[(key,true)]=g
            CUDA.launch(g)
            t.bn+=1
            return nothing
        end
    end
    sidx=length(t.bsamples)+1
    h=iseven(sidx)
    g=get!(()->capture_batch_steps(e.run,kinds;high=h,warm),t.bcache,(key,h))
    a=CUDA.CuEvent(); b=CUDA.CuEvent()
    CUDA.record(a); CUDA.launch(g); CUDA.record(b)
    push!(t.bsamples,(a,b,h))
    t.bn+=1
    target_pairs=3
    length(t.bsamples)<2*target_pairs && return nothing
    CUDA.device_synchronize()
    med_hi(hi)=(xs=sort!([CUDA.elapsed(s[1],s[2]) for s in t.bsamples if s[3]==hi]); xs[cld(length(xs),2)])
    t.high=med_hi(true)<0.996*med_hi(false)
    maxc=engine_config().max_cached_batches
    empty!(e.batches)
    for ((bk,bh),bg) in t.bcache
        bh==t.high && length(e.batches)<maxc && (e.batches[bk]=bg)
    end
    _apply_mesh_tune_winner!(e,t;from_batch=true)
    return nothing
end

function _tuned_launch!(t::MeshTune,e)
    t.n+=1
    k=t.n-MESH_TUNE_WARM
    k<=0 && (CUDA.launch(e.fast); return nothing)
    t.alt===nothing && (t.alt=capture_fast_graph(e.run;high=true))
    high=isodd(cld(k,MESH_TUNE_BLOCK))
    a=CUDA.CuEvent(); b=CUDA.CuEvent()
    CUDA.record(a); CUDA.launch(high ? t.alt : e.fast); CUDA.record(b)
    push!(t.samples,(a,b,high))
    k<2*MESH_TUNE_BLOCK*MESH_TUNE_ROUNDS && return nothing
    CUDA.device_synchronize()
    med(h)=(x=sort([CUDA.elapsed(s[1],s[2]) for s in t.samples if s[3]==h]); x[cld(length(x),2)])
    t.high=med(true)<med(false)
    _apply_mesh_tune_winner!(e,t)
    return nothing
end
