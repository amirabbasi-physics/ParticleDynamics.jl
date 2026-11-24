# Host-side graph partitioning into star & general constraint clusters,
# H-bond extraction, and hydrogen mass repartitioning (HMR) utilities.

struct HostStarCluster
    c::Int32
    h::NTuple{4,Int32}
    k::Int32
    d_sq::NTuple{4,Float64}
    inv_mc::Float64
    inv_mh::NTuple{4,Float64}
end

struct HostGeneralCluster
    atoms::Vector{Int32}
    parent::Vector{Int32}
    inv_mass::Vector{Float64}
    e1::Vector{Int32}
    e2::Vector{Int32}
    d_sq::Vector{Float64}
end

function partition_constraints(constraints, masses::AbstractVector{<:Real})
    N = length(masses)
    all(m -> isfinite(m) && m > 0, masses) ||
        throw(ArgumentError("Particle masses must be finite and positive"))

    edges = Tuple{Int32,Int32,Float64}[]
    seen = Set{Tuple{Int32,Int32}}()
    adj = Dict{Int32,Vector{Tuple{Int32,Float64}}}()
    max_dist = 0.0

    for c in constraints
        i_raw, j_raw, d_raw = c[1], c[2], c[3]
        i = Int32(i_raw); j = Int32(j_raw); d = Float64(d_raw)
        (1 <= i <= N && 1 <= j <= N) ||
            throw(ArgumentError("Constraint atom index ($i, $j) out of range 1:$N"))
        i != j || throw(ArgumentError("Self-loop constraint on atom $i"))
        (isfinite(d) && d > 0.0) ||
            throw(ArgumentError("Constraint distance must be finite and positive, got $d"))
        key = i < j ? (i, j) : (j, i)
        key in seen && throw(ArgumentError("Duplicate constraint between atoms $(key[1]) and $(key[2])"))
        push!(seen, key)
        push!(edges, (key[1], key[2], d))
        push!(get!(adj, key[1], Tuple{Int32,Float64}[]), (key[2], d))
        push!(get!(adj, key[2], Tuple{Int32,Float64}[]), (key[1], d))
        max_dist = max(max_dist, d)
    end
    isempty(edges) && throw(ArgumentError("Empty constraint list"))

    visited = Set{Int32}()
    stars = HostStarCluster[]
    generals = HostGeneralCluster[]
    verts = sort!(collect(keys(adj)))

    for start in verts
        start in visited && continue
        comp = Int32[start]
        parent = Int32[1]
        local_idx = Dict{Int32,Int32}(start => Int32(1))
        push!(visited, start)
        head = 1
        while head <= length(comp)
            u = comp[head]
            for (v, _) in adj[u]
                if !(v in visited)
                    push!(visited, v)
                    push!(comp, v)
                    push!(parent, Int32(head))
                    local_idx[v] = Int32(length(comp))
                end
            end
            head += 1
        end

        comp_edges = Tuple{Int32,Int32,Float64}[]
        for u in comp
            for (v, d) in adj[u]
                u < v && push!(comp_edges, (u, v, d))
            end
        end

        na = length(comp)
        ne = length(comp_edges)
        is_star = false
        center = Int32(0)
        if ne == na - 1 && 1 <= ne <= 4
            if ne == 1
                u, v = comp[1], comp[2]
                mu, mv = Float64(masses[u]), Float64(masses[v])
                center = (mu > mv || (mu == mv && u < v)) ? u : v
                is_star = true
            else
                deg_k = Int32[]
                all_leaves = true
                for u in comp
                    du = length(adj[u])
                    if du == ne
                        push!(deg_k, u)
                    elseif du != 1
                        all_leaves = false
                    end
                end
                if length(deg_k) == 1 && all_leaves
                    center = deg_k[1]
                    is_star = true
                end
            end
        end

        if is_star
            nbrs = sort!(copy(adj[center]); by = first)
            k = Int32(length(nbrs))
            h1 = nbrs[1][1]; d1_sq = nbrs[1][2]^2; w1 = inv(Float64(masses[h1]))
            h2 = k >= 2 ? nbrs[2][1] : center; d2_sq = k >= 2 ? nbrs[2][2]^2 : 1.0; w2 = k >= 2 ? inv(Float64(masses[h2])) : 0.0
            h3 = k >= 3 ? nbrs[3][1] : center; d3_sq = k >= 3 ? nbrs[3][2]^2 : 1.0; w3 = k >= 3 ? inv(Float64(masses[h3])) : 0.0
            h4 = k >= 4 ? nbrs[4][1] : center; d4_sq = k >= 4 ? nbrs[4][2]^2 : 1.0; w4 = k >= 4 ? inv(Float64(masses[h4])) : 0.0
            push!(stars, HostStarCluster(
                center, (h1, h2, h3, h4), k,
                (d1_sq, d2_sq, d3_sq, d4_sq),
                inv(Float64(masses[center])), (w1, w2, w3, w4),
            ))
        else
            inv_m = Float64[inv(Float64(masses[u])) for u in comp]
            e1 = Int32[local_idx[e[1]] for e in comp_edges]
            e2 = Int32[local_idx[e[2]] for e in comp_edges]
            dsq = Float64[e[3]^2 for e in comp_edges]
            push!(generals, HostGeneralCluster(comp, parent, inv_m, e1, e2, dsq))
        end
    end

    sort!(stars; by = s -> (s.k, s.c))
    pairs = sort!(collect(seen))
    return stars, generals, pairs, max_dist
end

function extract_hbond_constraints(bonds, masses::AbstractVector{<:Real};
                                   h_mass_cutoff::Real=2.0, exclude_atoms=nothing)
    excl = exclude_atoms === nothing ? Set{Int32}() : Set{Int32}(Int32.(exclude_atoms))
    h_constraints = Tuple{Int32,Int32,Float64}[]
    remaining = eltype(bonds)[]
    for b in bonds
        i = Int32(b[1]); j = Int32(b[2])
        r0 = Float64(b[4])
        if !(i in excl) && !(j in excl) && (masses[i] < h_mass_cutoff || masses[j] < h_mass_cutoff)
            push!(h_constraints, (i, j, r0))
        else
            push!(remaining, b)
        end
    end
    return h_constraints, remaining
end

function apply_hmr(masses::AbstractVector{<:Real}, constraints;
                   hydrogen_mass::Real=1.5, h_mass_cutoff::Real=2.0, exclude_atoms=nothing)
    hm = Float64(hydrogen_mass)
    hm > 0.0 && isfinite(hm) || throw(ArgumentError("hydrogen_mass must be positive and finite"))
    excl = exclude_atoms === nothing ? Set{Int32}() : Set{Int32}(Int32.(exclude_atoms))
    out = Float64.(masses)
    repartitioned = Set{Int32}()
    for c in constraints
        i = Int32(c[1]); j = Int32(c[2])
        (i in excl || j in excl) && continue
        mi = Float64(masses[i]); mj = Float64(masses[j])
        is_hi = mi < h_mass_cutoff
        is_hj = mj < h_mass_cutoff
        is_hi == is_hj && continue
        h, heavy = is_hi ? (i, j) : (j, i)
        h in repartitioned && continue
        dm = hm - out[h]
        out[heavy] - dm > 0.0 ||
            throw(ArgumentError("HMR hydrogen_mass=$hm leaves non-positive mass on heavy atom $heavy"))
        out[h] = hm
        out[heavy] -= dm
        push!(repartitioned, h)
    end
    return out
end
