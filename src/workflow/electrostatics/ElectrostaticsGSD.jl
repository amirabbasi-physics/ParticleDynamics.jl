"""
    electrostatics_from_settings(record, exceptions=()) -> ElectrostaticsForce

Rebuild the exact workflow descriptor from a settings record (see
`Electrostatics.settings_record`). The stored mesh is used verbatim.
"""
function electrostatics_from_settings(rec::AbstractVector{<:Real}, exceptions=())
    length(rec) >= 14 && rec[1] == 1.0 || throw(ArgumentError("Unsupported electrostatics settings record."))
    method = Int(rec[2])
    mesh = (Int(rec[9]), Int(rec[10]), Int(rec[11]))
    net = rec[13] == 1.0 ? :background : :error
    modifier = (length(rec) >= 15 && rec[15] == 1.0) ? :potential_shift : :none
    has_lj = any(e -> length(e) == 4, exceptions)
    pairs = if has_lj
        Tuple{Int32,Int32,Float64,Float64}[(Int32(e[1]), Int32(e[2]), Float64(e[3]),
                                            length(e) == 4 ? Float64(e[4]) : 1.0) for e in exceptions]
    else
        Tuple{Int32,Int32,Float64}[(Int32(e[1]), Int32(e[2]), Float64(e[3])) for e in exceptions]
    end
    common = (coulomb_prefactor=Float64(rec[3]), relative_permittivity=Float64(rec[4]),
              real_cutoff=Float64(rec[5]), mesh=mesh, net_charge=net, real_space_modifier=modifier,
              exclusions=:none, scaled_pairs=pairs)
    if method == 1
        return PME(; common..., alpha=Float64(rec[6]), order=Int(rec[7]))
    elseif method == 2 || method == 3
        return PPPM(; common..., alpha=Float64(rec[6]), order=Int(rec[7]),
                    differentiation=method == 2 ? :ad : :ik, alias_order=Int(rec[12]))
    elseif method == 4 || method == 5
        return ESP(; common..., tolerance=nothing, split_shape=Float64(rec[6]), order=Int(rec[7]),
                   window_shape=Float64(rec[8]), alias_order=Int(rec[12]),
                   continuity=:c0, influence=method == 4 ? :optimal : :deconvolution)
    elseif method == 6 || method == 7
        return ESP(; common..., tolerance=nothing, split_shape=Float64(rec[6]), order=Int(rec[7]),
                   window_shape=Float64(rec[8]), alias_order=Int(rec[12]),
                   continuity=:c2, kernel=:slepian, influence=method == 6 ? :optimal : :deconvolution)
    elseif method == 8 || method == 9
        return ESP(; common..., tolerance=nothing, split_shape=Float64(rec[6]), order=Int(rec[7]),
                   window_shape=Float64(rec[8]), alias_order=Int(rec[12]),
                   continuity=:c2, kernel=:b2, influence=method == 8 ? :optimal : :deconvolution)
    end
    throw(ArgumentError("Unknown electrostatics method code $(method)."))
end

"""
    electrostatics_from_gsd(path; frame=nothing, step=nothing) -> ElectrostaticsForce or nothing

Read the solver settings and exceptions stored in a GSD frame written while
electrostatics was attached, and return the matching descriptor (`nothing`
if the frame carries no electrostatics record). `frame` is a strict 1-based
frame index (`-1` or `nothing` = last); `step` selects by `configuration/step`.
"""
function electrostatics_from_gsd(path::AbstractString;
                                 frame::Union{Nothing,Integer}=nothing,
                                 step::Union{Nothing,Integer}=nothing)
    rec = read_gsd_log(path, "log/electrostatics/settings"; frame=frame, step=step)
    rec === nothing && return nothing
    exc = read_gsd_log(path, "log/electrostatics/exceptions"; frame=frame, step=step)
    lj_exc = read_gsd_log(path, "log/electrostatics/lj_exceptions"; frame=frame, step=step)
    if lj_exc === nothing || isempty(lj_exc)
        triples = exc === nothing ? () :
                  [(exc[3k - 2], exc[3k - 1], exc[3k]) for k in 1:(length(exc) ÷ 3)]
        return electrostatics_from_settings(rec, triples)
    end
    coul_map = Dict{Tuple{Int32,Int32},Float64}()
    if exc !== nothing
        for k in 1:(length(exc) ÷ 3)
            coul_map[(Int32(exc[3k - 2]), Int32(exc[3k - 1]))] = Float64(exc[3k])
        end
    end
    lj_map = Dict{Tuple{Int32,Int32},Float64}()
    for k in 1:(length(lj_exc) ÷ 3)
        lj_map[(Int32(lj_exc[3k - 2]), Int32(lj_exc[3k - 1]))] = Float64(lj_exc[3k])
    end
    allkeys = sort!(collect(union(keys(coul_map), keys(lj_map))))
    quads = Tuple{Int32,Int32,Float64,Float64}[(k[1], k[2], get(coul_map, k, 1.0), get(lj_map, k, 1.0)) for k in allkeys]
    return electrostatics_from_settings(rec, quads)
end
