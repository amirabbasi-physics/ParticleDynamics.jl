# =======================================================================
# GSD topology, constraint, exception, and solver-log chunk writers
# =======================================================================

function _bonded_family_section(fam)
    K = length(fam.table.atoms)
    K == 2 && return :bonds
    K == 3 && return :angles
    sname = String(fam.name)
    if startswith(sname, "impropers") || occursin("Improper", string(nameof(typeof(fam.kind))))
        return :impropers
    end
    return :dihedrals
end

function _collect_typed_section(families, ::Val{K}) where {K}
    typenames = String[]
    type_map = Dict{String,UInt32}()
    typeids = UInt32[]
    rows = NTuple{K,UInt32}[]
    for fam in families
        n = length(fam.table)
        n == 0 && continue
        cols = ntuple(a -> Array(fam.table.atoms[a]), K)
        pt = Array(fam.table.ptype)
        fname = String(fam.name)
        for t in 1:n
            tname = string(fname, "_", Int(pt[t]))
            tid = get!(type_map, tname) do
                push!(typenames, tname)
                UInt32(length(typenames) - 1)
            end
            push!(typeids, tid)
            push!(rows, ntuple(a -> UInt32(Int(cols[a][t]) - 1), K))
        end
    end
    return typenames, typeids, rows
end

function _write_topology_section!(h, section::Symbol, typenames::Vector{String},
                                  typeids::Vector{UInt32}, rows::Vector{NTuple{K,UInt32}}) where {K}
    n = length(rows)
    grp = Array{UInt32}(undef, n, K)
    @inbounds for k in 1:n, c in 1:K
        grp[k, c] = rows[k][c]
    end
    if section === :bonds
        GSDFiles.write_bonds_N!(h, n)
        if n > 0
            GSDFiles.write_bonds_types!(h, typenames)
            GSDFiles.write_bonds_typeid!(h, typeids)
            GSDFiles.write_bonds_group!(h, grp)
        end
    elseif section === :angles
        GSDFiles.write_angles_N!(h, n)
        if n > 0
            GSDFiles.write_angles_types!(h, typenames)
            GSDFiles.write_angles_typeid!(h, typeids)
            GSDFiles.write_angles_group!(h, grp)
        end
    elseif section === :dihedrals
        GSDFiles.write_dihedrals_N!(h, n)
        if n > 0
            GSDFiles.write_dihedrals_types!(h, typenames)
            GSDFiles.write_dihedrals_typeid!(h, typeids)
            GSDFiles.write_dihedrals_group!(h, grp)
        end
    elseif section === :impropers
        GSDFiles.write_impropers_N!(h, n)
        if n > 0
            GSDFiles.write_impropers_types!(h, typenames)
            GSDFiles.write_impropers_typeid!(h, typeids)
            GSDFiles.write_impropers_group!(h, grp)
        end
    end
    return nothing
end

function _write_bonded_topology_chunks!(h, st)
    bond_fams = Any[]
    angle_fams = Any[]
    dihedral_fams = Any[]
    improper_fams = Any[]
    if hasproperty(st, :bonded) && st.bonded !== nothing
        for fam in st.bonded.families
            sec = _bonded_family_section(fam)
            if sec === :bonds
                push!(bond_fams, fam)
            elseif sec === :angles
                push!(angle_fams, fam)
            elseif sec === :dihedrals
                push!(dihedral_fams, fam)
            else
                push!(improper_fams, fam)
            end
        end
    end

    if !isempty(bond_fams)
        b_names, b_tids, b_rows = _collect_typed_section(bond_fams, Val(2))
        if hasproperty(st, :bonds) && st.bonds !== nothing
            seen = Set{Tuple{UInt32,UInt32}}()
            for (u1, u2) in b_rows
                push!(seen, u1 < u2 ? (u1, u2) : (u2, u1))
            end
            idx    = Vector{Int32}(undef, length(st.bonds.index));  copyto!(idx, st.bonds.index)
            counts = Vector{Int32}(undef, length(st.bonds.counts)); copyto!(counts, st.bonds.counts)
            flat   = Vector{Int32}(undef, length(st.bonds.flat));   copyto!(flat, st.bonds.flat)
            CUDA.synchronize()
            extra_tid = nothing
            for i in 1:length(idx)
                base = Int(idx[i])
                nb   = Int(counts[i])
                for t in 0:(nb-1)
                    j = Int(flat[base + t + 1])
                    if j > i
                        p = (UInt32(i - 1), UInt32(j - 1))
                        if !(p in seen)
                            if extra_tid === nothing
                                push!(b_names, "bond")
                                extra_tid = UInt32(length(b_names) - 1)
                            end
                            push!(b_rows, p)
                            push!(b_tids, extra_tid)
                            push!(seen, p)
                        end
                    end
                end
            end
        end
        _write_topology_section!(h, :bonds, b_names, b_tids, b_rows)
    elseif hasproperty(st, :bonds) && (st.bonds !== nothing)
        idx    = Vector{Int32}(undef, length(st.bonds.index));    copyto!(idx, st.bonds.index)
        counts = Vector{Int32}(undef, length(st.bonds.counts));   copyto!(counts, st.bonds.counts)
        flat   = Vector{Int32}(undef, length(st.bonds.flat));     copyto!(flat, st.bonds.flat)
        CUDA.synchronize()

        pairs = Vector{NTuple{2,UInt32}}()
        pairs_size = 0
        for i in 1:length(idx)
            base = Int(idx[i])
            nb   = Int(counts[i])
            for t in 0:(nb-1)
                j = Int(flat[base + t + 1])
                if j > i
                    push!(pairs, (UInt32(i-1), UInt32(j-1)))
                    pairs_size += 1
                end
            end
        end
        if pairs_size > 0
            GSDFiles.write_bonds_N!(h, pairs_size)
            GSDFiles.write_bonds_types!(h, ["bond"])
            GSDFiles.write_bonds_typeid!(h, fill(UInt32(0), pairs_size))
            grp = Array{UInt32}(undef, pairs_size, 2)
            @inbounds for k in 1:pairs_size
                grp[k,1] = pairs[k][1]
                grp[k,2] = pairs[k][2]
            end
            GSDFiles.write_bonds_group!(h, grp)
        else
            GSDFiles.write_bonds_N!(h, 0)
        end
    end

    if !isempty(angle_fams)
        a_names, a_tids, a_rows = _collect_typed_section(angle_fams, Val(3))
        _write_topology_section!(h, :angles, a_names, a_tids, a_rows)
    end
    if !isempty(dihedral_fams)
        d_names, d_tids, d_rows = _collect_typed_section(dihedral_fams, Val(4))
        _write_topology_section!(h, :dihedrals, d_names, d_tids, d_rows)
    end
    if !isempty(improper_fams)
        i_names, i_tids, i_rows = _collect_typed_section(improper_fams, Val(4))
        _write_topology_section!(h, :impropers, i_names, i_tids, i_rows)
    end
    return nothing
end

function _write_constraints_chunks!(h, st)
    has_rw = hasproperty(st, :rigid_water) && st.rigid_water !== nothing
    has_cc = hasproperty(st, :constraint_clusters) && st.constraint_clusters !== nothing
    (has_rw || has_cc) || return nothing

    typenames = String[]
    type_map = Dict{String,UInt32}()
    function get_tid(label::String)
        return get!(type_map, label) do
            push!(typenames, label)
            UInt32(length(typenames) - 1)
        end
    end

    pairs_u32 = NTuple{2,UInt32}[]
    typeids = UInt32[]
    values = Float64[]

    if has_rw
        ws = st.rigid_water.workspace
        oh = sqrt(Float64(ws.lengths2_f64[1]))
        hh = sqrt(Float64(ws.lengths2_f64[3]))
        tid_oh = get_tid("water_oh")
        tid_hh = get_tid("water_hh")
        for (o, h1, h2) in Array(ws.atoms)
            uo = UInt32(Int(o) - 1)
            u1 = UInt32(Int(h1) - 1)
            u2 = UInt32(Int(h2) - 1)
            push!(pairs_u32, (uo, u1)); push!(typeids, tid_oh); push!(values, oh)
            push!(pairs_u32, (uo, u2)); push!(typeids, tid_oh); push!(values, oh)
            push!(pairs_u32, (u1, u2)); push!(typeids, tid_hh); push!(values, hh)
        end
    end

    if has_cc
        ws = st.constraint_clusters.workspace
        tid_c = get_tid("constraint")
        for s in ws.host_stars
            uc = UInt32(Int(s.c) - 1)
            for m in 1:Int(s.k)
                uh = UInt32(Int(s.h[m]) - 1)
                push!(pairs_u32, (uc, uh))
                push!(typeids, tid_c)
                push!(values, sqrt(Float64(s.d_sq[m])))
            end
        end
        for g in ws.host_general
            for e in eachindex(g.e1)
                u1 = UInt32(Int(g.atoms[g.e1[e]]) - 1)
                u2 = UInt32(Int(g.atoms[g.e2[e]]) - 1)
                push!(pairs_u32, (u1, u2))
                push!(typeids, tid_c)
                push!(values, sqrt(Float64(g.d_sq[e])))
            end
        end
    end

    Nc = length(pairs_u32)
    GSDFiles.write_chunk_raw!(h.user, "constraints/N";
                              type_code=GSDFiles._R_UINT32, N=1, M=1, data=UInt32[UInt32(Nc)])
    if Nc > 0
        A, NT, M = _gsd_types_table(typenames)
        GSDFiles.write_chunk_raw!(h.user, "constraints/types";
                                  type_code=GSDFiles._R_INT8, N=NT, M=M, data=GSDFiles.rowmajor(A))
        GSDFiles.write_chunk_raw!(h.user, "constraints/typeid";
                                  type_code=GSDFiles._R_UINT32, N=Nc, M=1, data=typeids)
        grp = Array{UInt32}(undef, Nc, 2)
        @inbounds for k in 1:Nc
            grp[k, 1] = pairs_u32[k][1]
            grp[k, 2] = pairs_u32[k][2]
        end
        GSDFiles.write_chunk_raw!(h.user, "constraints/group";
                                  type_code=GSDFiles._R_UINT32, N=Nc, M=2, data=GSDFiles.rowmajor(grp))
        GSDFiles.write_chunk_raw!(h.user, "constraints/value";
                                  type_code=UInt8(10), N=Nc, M=1, data=values)
    end
    return nothing
end

function _write_solver_log_chunks!(h, st)
    if hasproperty(st, :electrostatics) && st.electrostatics !== nothing
        rec = Electrostatics.settings_record(st.electrostatics)
        # on-disk GSD type 10 = double (written raw, like the virial chunk)
        GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/settings"; type_code=UInt8(10),
                                  N=length(rec), M=1, data=rec)
        exc = Electrostatics.exceptions_record(st.electrostatics)
        isempty(exc) || GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/exceptions"; type_code=UInt8(10),
                                                  N=length(exc) ÷ 3, M=3, data=exc)
        ljexc = Electrostatics.lj_exceptions_record(st.electrostatics)
        isempty(ljexc) || GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/lj_exceptions"; type_code=UInt8(10),
                                                    N=length(ljexc) ÷ 3, M=3, data=ljexc)
    end
    if hasproperty(st, :lj_exceptions) && !isempty(st.lj_exceptions)
        lj_out = Float64[]
        sizehint!(lj_out, 3 * length(st.lj_exceptions))
        for (i, j, sc) in st.lj_exceptions
            push!(lj_out, Float64(i), Float64(j), Float64(sc))
        end
        GSDFiles.write_chunk_raw!(h.user, "log/nonbonded/lj_exceptions"; type_code=UInt8(10),
                                  N=length(lj_out) ÷ 3, M=3, data=lj_out)
    end
    if hasproperty(st, :dispersion) && st.dispersion !== nothing
        drec = Electrostatics.dispersion_settings_record(st.dispersion)
        GSDFiles.write_chunk_raw!(h.user, "log/dispersion/settings"; type_code=UInt8(10),
                                  N=length(drec), M=1, data=drec)
        dexc = Electrostatics.dispersion_exceptions_record(st.dispersion)
        isempty(dexc) || GSDFiles.write_chunk_raw!(h.user, "log/dispersion/exceptions"; type_code=UInt8(10),
                                                   N=length(dexc) ÷ 3, M=3, data=dexc)
    end
    return nothing
end
