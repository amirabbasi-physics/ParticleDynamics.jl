# Shared pure-stdlib utilities for ParticleDynamics.jl scientific validation tutorials.
# Zero external dependencies beyond Julia stdlib (`Statistics`, `Printf`, `DelimitedFiles`).

using Statistics
using Printf
using DelimitedFiles

"""Return `true` when `TUTORIAL_FAST=1` (short GPU CI smoke mode, < 60 s)."""
tutorial_fast()::Bool = lowercase(strip(get(ENV, "TUTORIAL_FAST", "0"))) in ("1", "true", "yes")

"""Return and create the output directory for a tutorial (`TUTORIAL_OUT` override or `<dir>/out`)."""
function tutorial_out_dir(tutorial_dir::AbstractString)::String
    d = strip(get(ENV, "TUTORIAL_OUT", ""))
    out = isempty(d) ? joinpath(tutorial_dir, "out") : d
    mkpath(out)
    return out
end

"""
    block_stats(x; nblocks=8) -> (; mean, sem, std, nblocks)

Compute block-averaged mean and standard error of the mean across `nblocks`
contiguous equal-length blocks of time-series vector `x`. Falls back cleanly
when `length(x) < 2 * nblocks`.
"""
function block_stats(x::AbstractVector{<:Real}; nblocks::Int=8)
    n = length(x)
    n > 0 || throw(ArgumentError("block_stats requires a non-empty vector"))
    xf = Float64.(x)
    m = mean(xf)
    s = n > 1 ? std(xf) : 0.0
    nb = min(nblocks, max(1, n ÷ 2))
    if nb < 2
        return (; mean=m, sem=(n > 1 ? s / sqrt(n) : 0.0), std=s, nblocks=1)
    end
    blen = n ÷ nb
    bmeans = [mean(@view xf[((b - 1) * blen + 1):(b * blen)]) for b in 1:nb]
    sem = std(bmeans) / sqrt(nb)
    return (; mean=mean(bmeans), sem=sem, std=s, nblocks=nb)
end

"""Write a simple numeric/string CSV file with header."""
function write_csv(path::AbstractString, header::AbstractVector{<:AbstractString}, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(r, ","))
        end
    end
    return path
end

"""Read a CSV file with header into a Dict{String, Vector{String}}."""
function read_csv_columns(path::AbstractString)
    lines = filter(!isempty, strip.(readlines(path)))
    length(lines) >= 1 || throw(ArgumentError("Empty CSV: $path"))
    hdr = String.(strip.(split(lines[1], ",")))
    cols = Dict{String,Vector{String}}(h => String[] for h in hdr)
    for line in lines[2:end]
        parts = strip.(split(line, ","))
        length(parts) == length(hdr) || continue
        for (h, p) in zip(hdr, parts)
            push!(cols[h], String(p))
        end
    end
    return cols
end

"""Parse a column from `read_csv_columns` as `Vector{Float64}`."""
col_f64(cols::Dict{String,Vector{String}}, key::AbstractString) = parse.(Float64, cols[key])

"""
    verify_range(label, val, err, lo, hi; unit="", fast_relax=false) -> Bool

Print a structured quantitative validation line and return whether `val` (or its
`± 2*err` confidence interval) falls within `[lo, hi]`.
"""
function verify_range(label::AbstractString, val::Real, err::Real, lo::Real, hi::Real;
                      unit::AbstractString="", fast_relax::Bool=false)
    ok = (val + 2 * err >= lo) && (val - 2 * err <= hi)
    u = isempty(unit) ? "" : " " * unit
    status = ok ? "PASS" : (fast_relax ? "FAST_WARN" : "FAIL")
    @printf("  [%-9s] %-36s = %10.5g ± %-8.3g%s   (target: [%g, %g]%s)\n",
            status, label, Float64(val), Float64(err), u, Float64(lo), Float64(hi), u)
    return ok || fast_relax
end
