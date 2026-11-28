# Shared pure-stdlib utilities for ParticleDynamics scientific validation tutorials.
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
    verify_range(label, val, err, lo, hi; unit="", fast_relax=false, allow_ci_overlap=false) -> Bool

Print a structured quantitative validation line and return whether `val` lies in
`[lo, hi]`. By default (`allow_ci_overlap=false`), the point estimate itself
must satisfy `lo <= val <= hi` so large error bars cannot trivially pass a
target interval; when `allow_ci_overlap=true`, `val ± 2*err` overlapping
`[lo, hi]` is accepted and flagged if the point estimate lies outside `[lo, hi]`.
"""
function verify_range(label::AbstractString, val::Real, err::Real, lo::Real, hi::Real;
                      unit::AbstractString="", fast_relax::Bool=false,
                      allow_ci_overlap::Bool=false)
    v = Float64(val); e = Float64(err); l = Float64(lo); h = Float64(hi)
    in_box = (v >= l) && (v <= h)
    ci_hit = (v + 2.0 * e >= l) && (v - 2.0 * e <= h)
    ok = allow_ci_overlap ? ci_hit : in_box
    u = isempty(unit) ? "" : " " * unit
    status = ok ? (in_box ? "PASS" : "PASS_CI") : (fast_relax ? "FAST_WARN" : "FAIL")
    @printf("  [%-9s] %-36s = %10.5g ± %-8.3g%s   (target: [%g, %g]%s)\n",
            status, label, v, e, u, l, h, u)
    return ok || fast_relax
end

"""
    verify_consistent(label, val, err, ref; ref_err=0.0, zmax=2.5, unit="", fast_relax=false) -> Bool

Test statistical consistency `|val - ref| <= zmax * sqrt(err^2 + ref_err^2)` and
report the explicit difference `Δ = val - ref ± σ_comb` and `z`-score.
"""
function verify_consistent(label::AbstractString, val::Real, err::Real, ref::Real;
                           ref_err::Real=0.0, zmax::Real=2.5,
                           unit::AbstractString="", fast_relax::Bool=false)
    v = Float64(val); e = Float64(err); r = Float64(ref); re = Float64(ref_err)
    diff = v - r
    comb = hypot(e, re)
    z = comb > 0.0 ? abs(diff) / comb : (diff == 0.0 ? 0.0 : Inf)
    ok = z <= Float64(zmax)
    u = isempty(unit) ? "" : " " * unit
    status = ok ? "PASS" : (fast_relax ? "FAST_WARN" : "FAIL")
    @printf("  [%-9s] %-36s = %10.5g ± %-8.3g%s  (ref %g ± %g, Δ=%+.4g ± %.3g, %.2fσ)\n",
            status, label, v, e, u, r, re, diff, comb, z)
    return ok || fast_relax
end

"""
    verify_check(label, ok::Bool, detail="") -> Bool

Report a software/API/identity sanity check (`[CHECK]`) separately from
physical validation tallies so mathematical tautologies and regression checks
are never conflated with scientific validation metrics.
"""
function verify_check(label::AbstractString, ok::Bool, detail::AbstractString="")
    status = ok ? "CHECK_OK" : "CHECK_FAIL"
    if isempty(detail)
        @printf("  [%-10s] %s\n", status, label)
    else
        @printf("  [%-10s] %-36s  (%s)\n", status, label, detail)
    end
    return ok
end

"""
    report_diagnostic(label, val, err=0.0; unit="", note="")

Print a non-gated informational/diagnostic quantity (`[DIAG]`) without scoring
it as PASS/FAIL.
"""
function report_diagnostic(label::AbstractString, val::Real, err::Real=0.0;
                           unit::AbstractString="", note::AbstractString="")
    u = isempty(unit) ? "" : " " * unit
    n = isempty(note) ? "" : "  [$note]"
    if err > 0
        @printf("  [DIAG     ] %-36s = %10.5g ± %-8.3g%s%s\n",
                label, Float64(val), Float64(err), u, n)
    else
        @printf("  [DIAG     ] %-36s = %10.5g%s%s\n",
                label, Float64(val), u, n)
    end
    return nothing
end
