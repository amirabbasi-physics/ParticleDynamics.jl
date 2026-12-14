# Included in ParticleDynamics.DeviceEngine. Device-resident pressure control
# types, buffer slot constants, error codes (`DN_BAROSTAT_ERROR`, `DN_MC_FALLBACK`,
# `DN_CRESCALE_FALLBACK`), molecular component grouping, and GPU disposal helpers.

const _BARO_W = 1        # virial accumulator (reset after each event)
const _BARO_S = 2        # scale factor of the last event
const _BARO_EVENTS = 3   # events so far
const _BARO_P = 4        # last instantaneous pressure (molecular)
const _BARO_DV = 5       # accumulated volume change
const _BARO_REF = 6       # 6:8 box lengths at the last host setup (grid validity)
const _BARO_NEED_GRID = 9 # 1.0 when shrinkage past GEOMETRY_SHRINK requires host grid re-center
const _BARO_L64 = 10      # 10:12 Float64 shadow box lengths (prevents Float32 stalling)
const _BARO_SX = 13       # exact realized scale Lnew[1]/Lold[1]
const _BARO_SY = 14       # exact realized scale Lnew[2]/Lold[2]
const _BARO_SZ = 15       # exact realized scale Lnew[3]/Lold[3]
const _BARO_LOLD = 16     # 16:18 previous realized device box lengths (Float64)
const _BARO_LEN = 18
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

const _CR_MODE_ISO      = Int32(0)
const _CR_MODE_SEMI     = Int32(1)
const _CR_MODE_ANISO    = Int32(2)
const _CR_MODE_TRI      = Int32(3)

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
    mode::Int32
    pressure_tensor::NTuple{6,Float64}
    compressibility_tensor::NTuple{6,Float64}
    w_tensor::CuVector{Float64}       # 6-component molecular virial tensor (Voigt: xx,yy,zz,xy,xz,yz)
    geom_triclinic::CuVector{Float64}     # 12-element device triclinic box [ax,by,cz,bx,cx,cy,inv...,u21,u31,u32]
    geom_triclinic_old::CuVector{Float64} # 12-element pre-event triclinic box (for PBC unwrapping during scaling)
    m_affine::CuVector{Float64}           # 6-element upper-triangular strain exponential [m11,m12,m13,m22,m23,m33]
end

function DeviceCRescale(st::SC.SimulationState{T}, cr, interval::Integer, dt) where {T}
    rw = st.rigid_water
    cc = st.constraint_clusters
    buf = CUDA.zeros(Float64, _BARO_LEN)
    b64 = Float64.(collect(st.box3))
    tb = st.triclinic_box !== nothing ?
        Definitions.triclinic_box_from_geom(st.triclinic_box, Float64) :
        Definitions.triclinic_box_from_geom(st.box3, Float64)
    ref64 = st.triclinic_box !== nothing ? collect(Definitions.triclinic_perp_heights(tb)) : b64
    copyto!(view(buf, _BARO_REF:_BARO_REF+2), ref64)
    copyto!(view(buf, _BARO_L64:_BARO_L64+2), b64)
    copyto!(view(buf, _BARO_SX:_BARO_SZ), Float64[1.0, 1.0, 1.0])
    copyto!(view(buf, _BARO_LOLD:_BARO_LOLD+2), b64)
    copyto!(view(buf, _BARO_EVENTS:_BARO_EVENTS), Float64[cr.events])
    in_mol = (rw !== nothing && cc !== nothing) ? (rw.in_water .| cc.in_cluster) :
             (rw !== nothing ? rw.in_water : (cc !== nothing ? cc.in_cluster : nothing))
    has_free = in_mol === nothing || !all(Array(in_mol))
    wf23 = rw === nothing ? nothing : _precompute_water_f23(T, rw.workspace.inverse_masses)
    m_sym = hasproperty(cr, :mode) ? cr.mode : :isotropic
    mode_code = m_sym === :isotropic ? _CR_MODE_ISO :
                m_sym === :semiisotropic ? _CR_MODE_SEMI :
                m_sym === :anisotropic ? _CR_MODE_ANISO : _CR_MODE_TRI
    pt = hasproperty(cr, :pressure_tensor) ? cr.pressure_tensor :
         (cr.pressure, cr.pressure, cr.pressure, 0.0, 0.0, 0.0)
    kt = hasproperty(cr, :compressibility_tensor) ? cr.compressibility_tensor :
         (cr.compressibility, cr.compressibility, cr.compressibility, 0.0, 0.0, 0.0)
    gtri_v = Definitions.triclinic_geom_vector(tb)
    geom_tri = CuArray(gtri_v)
    geom_tri_old = CuArray(copy(gtri_v))
    m_aff = CuArray(Float64[1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    return DeviceCRescale(cr.pressure, cr.kT, cr.compressibility, cr.tau, Float64(interval) * Float64(dt), cr.seed,
        Float64(SC.scaled_units(st)), Int(interval), buf,
        rw === nothing ? nothing : (rw.workspace.atoms, rw.workspace.inverse_masses),
        wf23,
        cc === nothing ? nothing : cc.workspace,
        in_mol, has_free,
        st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap),
        mode_code, pt, kt, CUDA.zeros(Float64, 6), geom_tri, geom_tri_old, m_aff)
end

"""The barostat context of a run: the cluster backend, or for an ELL run (no mesh, no
cluster list) a stand-in with the same fields."""
_baro_ctx(run) = run.cluster !== nothing ? run.cluster :
    (barostat=run.barostat, Vglobal=run.mesh === nothing ? nothing : run.mesh.Vglobal,
     solver=run.mesh === nothing ? nothing : run.mesh.solver, dsolver=nothing, eng=nothing)
_has_barostat(run) = (run.cluster !== nothing && run.cluster.barostat !== nothing) || run.barostat !== nothing

# ======================================================================================
#   Device-resident Monte Carlo Barostat (`:isotropic`, `:semiisotropic`, `:z`)
# ======================================================================================
#
# OpenMM-style uniform ΔV proposals with exact Float64 Metropolis acceptance, counter-based
# Philox RNG, molecular COM scaling (rigid waters, BFS-unwrapped bonded connected components,
# and free monatomic atoms/ions), and OpenMM's 10-attempt adaptive dV_max tuning rule.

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
const _MC_PRUNE_BOX     = Int32(36)   # 3 slots: 36, 37, 38 = box lengths at last mark_pruned!
const _MC_DMAX          = Int32(39)   # 1 slot: max affine-mapped displacement since last prune
const _MC_LEN           = 40

const _MC_MODE_ISO      = Int32(0)
const _MC_MODE_SEMI     = Int32(1)
const _MC_MODE_Z        = Int32(2)
const _MC_MODE_ANISO    = Int32(3)
const _MC_MODE_TRICLINIC = Int32(4)
const _MC_STREAM        = UInt32(0x4d434231)   # Philox stream ("MCB1")

struct DeviceMonteCarloBarostat{T<:AbstractFloat,Tf<:AbstractFloat}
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
    unwrap_save::Union{Nothing,NTuple{3,CuVector{Float64}}}
    f_save::NTuple{3,CuVector{Tf}}
    Epot_save::CuVector{Tf}
    Vglobal_save::Union{Nothing,CuVector{Tf}}
    G_save::Any                          # saved Coulomb mesh G/Vc for O(1) D2D restore on reject
    Vc_save::Any
    dG_save::Any                         # saved dispersion mesh G/Vc for O(1) D2D restore on reject
    dVc_save::Any
    unwrap::Union{Nothing,NTuple{3,CuVector{Float64}}}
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
    geom_trial::CuVector{T}
    mc_fast_graph::Base.RefValue{Any}
    wlist_save::Base.RefValue{Any}
    pressure_tensor::NTuple{6,Float64}
    max_shear_frac::Float64
    geom_triclinic::CuVector{Float64}
    geom_triclinic_trial::CuVector{Float64}
    m_affine::CuVector{Float64}
    dV_max_axes::CuVector{Float64}
    E_ext_scalar::CuVector{Float64}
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

function DeviceMonteCarloBarostat(st::SC.SimulationState{T,Tf}, mc::SC.MonteCarloBarostatSpec;
                                  min_box_cutoff::Float64=0.0, check_grid::Bool=true) where {T,Tf}
    N = length(st.rx)
    boxF = Float64.(collect(st.box3))
    min_box_eff = min_box_cutoff > 0.0 ? min_box_cutoff : Float64(eps(T)) * minimum(boxF)
    V0 = SC.cell_volume(st)
    dV_xy = mc.dV_max_xy > 0.0 ? mc.dV_max_xy : mc.max_dV_frac * V0
    dV_z  = mc.dV_max_z  > 0.0 ? mc.dV_max_z  : mc.max_dV_frac * V0

    tb_init = st.triclinic_box !== nothing ?
        Definitions.triclinic_box_from_geom(st.triclinic_box, Float64) :
        Definitions.triclinic_box_from_geom(st.box3, Float64)
    hbuf = zeros(Float64, _MC_LEN)
    hbuf[_MC_BOX_SAVE:_MC_BOX_SAVE+2] .= boxF
    hbuf[_MC_REF:_MC_REF+2] .= (st.triclinic_box !== nothing ? collect(Definitions.triclinic_perp_heights(tb_init)) : boxF)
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
                mc.mode === :semiisotropic ? _MC_MODE_SEMI :
                mc.mode === :z ? _MC_MODE_Z :
                mc.mode === :anisotropic ? _MC_MODE_ANISO : _MC_MODE_TRICLINIC

    nblocks = cld(max(N, 1), 256)
    r_save = (CUDA.zeros(T, N), CUDA.zeros(T, N), CUDA.zeros(T, N))
    unwrap = st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap)
    unwrap_save = unwrap === nothing ? nothing : (CUDA.zeros(Float64, N), CUDA.zeros(Float64, N), CUDA.zeros(Float64, N))
    f_save = (CUDA.zeros(Tf, N), CUDA.zeros(Tf, N), CUDA.zeros(Tf, N))
    Epot_save = CUDA.zeros(Tf, N)
    meshed = st.electrostatics !== nothing || st.dispersion !== nothing
    Vglobal_save = meshed ? CUDA.zeros(Tf, length(st.virial_global)) : nothing

    G_save   = _alloc_infl_save(_solver_influence_bufs(st.electrostatics))
    Vc_save  = _alloc_infl_save(_solver_vc_bufs(st.electrostatics))
    dG_save  = _alloc_infl_save(_solver_influence_bufs(st.dispersion))
    dVc_save = _alloc_infl_save(_solver_vc_bufs(st.dispersion))

    n_mol, free_idx, waters, mol_off, mol_atoms, mol_parent, mol_mass, mol_mass_T, wx, wy, wz,
        loff, llptr, lloff, latoms, lpar, lpatom, lin, lout, ltour_len, lmax_tour,
        lmass, lmass_T, linvm, lwx, lwy, lwz =
        _build_mc_molecules(st, mc.scale)
    water_f23 = waters === nothing ? nothing : _precompute_water_f23(T, waters[2])
    pt = hasproperty(mc, :pressure_tensor) ? mc.pressure_tensor :
         (mc.pressure_xy, mc.pressure_xy, mc.pressure_z, 0.0, 0.0, 0.0)
    mshear = hasproperty(mc, :max_shear_frac) ? mc.max_shear_frac : 0.01
    tb = st.triclinic_box !== nothing ?
        Definitions.triclinic_box_from_geom(st.triclinic_box, Float64) :
        Definitions.triclinic_box_from_geom(st.box3, Float64)
    gtri_v = Definitions.triclinic_geom_vector(tb)
    dv_axes = CuArray(Float64[dV_xy, dV_xy, dV_z, mshear * tb.ax, mshear * tb.ax, mshear * tb.by])

    return DeviceMonteCarloBarostat{T,Tf}(
        mc.pressure_xy, mc.pressure_z, mc.kT, mode_code, mc.seed, mc.tune, V0, n_mol,
        min_box_eff, check_grid, CuArray(hbuf), CUDA.zeros(Float64, nblocks),
        r_save, unwrap_save, f_save, Epot_save, Vglobal_save, G_save, Vc_save, dG_save, dVc_save, unwrap,
        free_idx, waters, water_f23, mol_off, mol_atoms, mol_parent, mol_mass, mol_mass_T, wx, wy, wz,
        loff, llptr, lloff, latoms, lpar, lpatom, lin, lout, ltour_len, lmax_tour,
        lmass, lmass_T, linvm, lwx, lwy, lwz,
        CUDA.zeros(Int32, 6), CuArray(T.(boxF)), Ref{Any}(nothing), Ref{Any}(nothing),
        pt, mshear, CuArray(copy(gtri_v)), CuArray(copy(gtri_v)),
        CuArray(Float64[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]), dv_axes, CUDA.zeros(Float64, 1),
    )
end

# ---- GPU disposal helpers shared by barostats and StateEngine ------------------------
_safe_free!(::Nothing)=nothing
_safe_free!(a::CuArray)=(CUDA.unsafe_free!(a); nothing)
_safe_free!(t::Tuple)=(foreach(_safe_free!,t); nothing)
_safe_free!(v::AbstractVector)=(eltype(v)<:CuArray && foreach(_safe_free!,v); nothing)
_safe_free!(x)=nothing

_dispose_barostat!(::Nothing)=nothing
function _dispose_barostat!(bar::DeviceCRescale)
    _safe_free!(bar.buf)
    _safe_free!(bar.water_f23)
    _safe_free!(bar.w_tensor)
    _safe_free!(bar.geom_triclinic)
    _safe_free!(bar.geom_triclinic_old)
    _safe_free!(bar.m_affine)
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
    _safe_free!(bar.geom_trial)
    _safe_free!(bar.geom_triclinic)
    _safe_free!(bar.geom_triclinic_trial)
    _safe_free!(bar.m_affine)
    _safe_free!(bar.dV_max_axes)
    _safe_free!(bar.E_ext_scalar)
    return nothing
end
