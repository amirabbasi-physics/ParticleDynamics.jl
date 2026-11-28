#!/usr/bin/env julia
# Tutorial T12: Quantitative Polymer Melt Conformation, Entanglement Onset & Restart Analysis
# ==============================================================================
# Reads TableWriter CSVs & unwrapped GSD trajectories (`read_gsd_frame!`) from
# `tutorials/T12_kremer_grest_polymers/run.jl` and separates software/checkpoint
# regression checks (`verify_check`) from physical validation (`verify_range`,
# `verify_consistent`) and non-gated diagnostics (`report_diagnostic`):
#   Software & checkpoint regression checks:
#     1. GSD checkpoint reload parity (positions, velocities, unwrapped coords,
#        periodic images, bond topology, step counter, live GPU |dU/N|, boundary kink)
#     2. FENE bond-length integrity (max l_b < R0 = 1.5 across all melts)
#   Physical validation & diagnostics:
#     3. Chain conformations (<l_b>, <Ree^2>, <Rg^2>, <Ree^2>/<Rg^2>, internal
#        distance scaling <R^2(n)>/(n <l_b^2>), C_inf, C_b(s), l_p, nematic S_2)
#     4. Isolated-triplet (1-3 WCA + CosineSquaredAngleForce) reference vs melt
#        <cos psi> and FRC (explicitly exposing the k_bend = 0 cancellation
#        between angle compression and correlation-hole swelling; Hsu & Kremer 2016)
#     5. Multi-origin inner-monomer MSD g_1(t), COM-frame MSD g_2(t), and chain COM
#        MSD g_3(t) spanning > 4 decades (burst + stitched Stage 1 + Stage 2),
#        Rouse-normalized g_1(t)/t^(1/2), and local slope alpha(t) = d ln g_1/d ln t
#        characterizing sub-Rouse slowing down at entanglement onset (N = 100,
#        Z = N / N_e,ppa ~ 1.15 with N_e,ppa ~ 85-87; Everaers et al. 2004;
#        Hsu & Kremer 2016 — no forced asymptotic t^(1/4) tau_e extraction).
#     6. Finite-size box diagnostic L / R_ee (flagging L < 2 R_ee self-image overlap).
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T12_kremer_grest_polymers/analyze.jl
#   julia --project tutorials/T12_kremer_grest_polymers/analyze.jl

using ParticleDynamics: read_gsd_frame!, Writers
using Statistics
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

function read_kv_csv(path::AbstractString)
    cols = read_csv_columns(path)
    return Dict(k => v for (k, v) in zip(cols["key"], cols["value"]))
end

@inline _mimg(d::Float64, L::Float64) = d - L * round(d / L)

"""Return the number of frames stored in a GSD file."""
function gsd_nframes(path::AbstractString)::Int
    r = Writers.GSDFiles.open_read(path)
    try
        isempty(r.index) && return 0
        return Int(maximum(e -> e.frame, r.index)) + 1
    finally
        Writers.GSDFiles.close(r)
    end
end

"""Read all frames from a GSD file into host arrays (wrapped + unwrapped + step)."""
function load_gsd_trajectory(path::AbstractString)
    nf = gsd_nframes(path)
    nf > 0 || error("Empty GSD file: $path")
    f1 = read_gsd_frame!(path; frame=1)
    N = f1.N
    L = Float64(f1.box[1])

    steps = Vector{Int}(undef, nf)
    rx_all = Matrix{Float64}(undef, N, nf)
    ry_all = Matrix{Float64}(undef, N, nf)
    rz_all = Matrix{Float64}(undef, N, nf)
    ux_all = Matrix{Float64}(undef, N, nf)
    uy_all = Matrix{Float64}(undef, N, nf)
    uz_all = Matrix{Float64}(undef, N, nf)

    for k in 1:nf
        fr = k == 1 ? f1 : read_gsd_frame!(path; frame=k)
        steps[k] = fr.step
        rx_all[:, k] .= Float64.(fr.rx)
        ry_all[:, k] .= Float64.(fr.ry)
        rz_all[:, k] .= Float64.(fr.rz)
        posu = fr.particle_properties[:position_unwrapped]
        ux_all[:, k] .= Float64.(@view posu[:, 1])
        uy_all[:, k] .= Float64.(@view posu[:, 2])
        uz_all[:, k] .= Float64.(@view posu[:, 3])
    end
    return (; nf, N, L, steps, rx=rx_all, ry=ry_all, rz=rz_all, ux=ux_all, uy=uy_all, uz=uz_all)
end

# ------------------------------------------------------------------------------
# 1. Isolated-Triplet Boltzmann Reference (1-3 WCA + CosineSquaredAngleForce)
# ------------------------------------------------------------------------------

"""
Isolated-triplet Boltzmann integral for <cos(psi)> where psi = pi - theta under
U(psi) = U_WCA(l_b*sqrt(2*(1+cos psi))) + 0.5*k_bend*(1 - cos psi)^2.
Returns `(; alpha_bare, Cinf_bare, alpha_13, Cinf_13, lp_over_lb_13)`.
Note: In dense flexible melts (k_bend = 0), intermolecular packing compresses
<cos(psi)> below `alpha_13` while intramolecular correlation-hole / back-folding
correlations raise `C_inf` above the Markovian FRC formula `(1+alpha)/(1-alpha)`
(Hsu & Kremer 2016).
"""
function isolated_triplet_reference(k_bend::Float64; l_b::Float64=0.97, kT::Float64=1.0, ngrid::Int=20001)
    rc = 2.0^(1.0 / 6.0)
    dc = 2.0 / (ngrid - 1)
    num0 = 0.0; den0 = 0.0
    num1 = 0.0; den1 = 0.0
    @inbounds for i in 1:ngrid
        c = -1.0 + (i - 1) * dc
        trap = (i == 1 || i == ngrid) ? 0.5 : 1.0
        u_ang = 0.5 * k_bend * (1.0 - c)^2
        w0 = exp(-u_ang / kT) * trap
        num0 += c * w0
        den0 += w0
        r13 = l_b * sqrt(max(2.0 * (1.0 + c), 1.0e-12))
        u_wca = if r13 < rc
            invr2 = 1.0 / (r13 * r13)
            invr6 = invr2 * invr2 * invr2
            min(4.0 * (invr6 * invr6 - invr6) + 1.0, 1.0e6)
        else
            0.0
        end
        w1 = exp(-(u_ang + u_wca) / kT) * trap
        num1 += c * w1
        den1 += w1
    end
    a0 = num0 / den0
    a1 = num1 / den1
    cinf0 = (1.0 + a0) / max(1.0 - a0, 1.0e-12)
    cinf1 = (1.0 + a1) / max(1.0 - a1, 1.0e-12)
    lp1 = a1 > 1.0e-6 ? -1.0 / log(a1) : 0.0
    return (; alpha_bare=a0, Cinf_bare=cinf0, alpha_13=a1, Cinf_13=cinf1, lp_over_lb_13=lp1)
end

"""Freely Rotating Chain discrete internal distance ratio <R^2(n)> / (n l_b^2)."""
@inline function frc_internal_ratio(n::Int, alpha::Float64)
    abs(alpha) < 1.0e-10 && return 1.0
    return (1.0 + alpha) / (1.0 - alpha) - (2.0 * alpha / n) * (1.0 - alpha^n) / (1.0 - alpha)^2
end

"""Wormlike Chain (Kratky-Porod) internal distance ratio <R^2(n)> / (n l_b^2)."""
@inline function wlc_internal_ratio(n::Int, lp_over_lb::Float64)
    lp_over_lb <= 0.0 && return 1.0
    x = n / lp_over_lb
    return 2.0 * lp_over_lb * (1.0 - (1.0 - exp(-x)) / x)
end

# ------------------------------------------------------------------------------
# 2. Polymer Conformation & Bond Integrity Analysis
# ------------------------------------------------------------------------------

function analyze_conformations(rx::Matrix{Float64}, ry::Matrix{Float64}, rz::Matrix{Float64},
                               L::Float64, M::Int, NB::Int;
                               frame_indices=1:size(rx, 2))
    nfr = length(frame_indices)
    nb_chain = NB - 1

    ree2_t = Vector{Float64}(undef, nfr)
    rg2_t = Vector{Float64}(undef, nfr)
    ratio_t = Vector{Float64}(undef, nfr)
    lb_t = Vector{Float64}(undef, nfr)
    lb2_t = Vector{Float64}(undef, nfr)
    s2_t = Vector{Float64}(undef, nfr)

    h_lo, h_hi, h_nbins = 0.75, 1.45, 140
    h_dl = (h_hi - h_lo) / h_nbins
    bond_hist = zeros(Float64, h_nbins)
    max_lb = 0.0
    min_lb = Inf
    bond_sum = 0.0
    bond_sq_sum = 0.0
    bond_cnt = 0

    r2_n_frame = zeros(Float64, nb_chain, nfr)
    cb_s_frame = zeros(Float64, nb_chain, nfr)

    cx = Vector{Float64}(undef, NB)
    cy = Vector{Float64}(undef, NB)
    cz = Vector{Float64}(undef, NB)
    ux = Vector{Float64}(undef, nb_chain)
    uy = Vector{Float64}(undef, nb_chain)
    uz = Vector{Float64}(undef, nb_chain)

    @inbounds for (fi, f) in enumerate(frame_indices)
        ree2_acc = 0.0
        rg2_acc = 0.0
        lb_acc = 0.0
        lb2_acc = 0.0
        qxx = 0.0; qyy = 0.0; qzz = 0.0; qxy = 0.0; qxz = 0.0; qyz = 0.0
        nb_tot_f = M * nb_chain

        for c in 0:(M - 1)
            off = c * NB
            cx[1] = 0.0; cy[1] = 0.0; cz[1] = 0.0
            for b in 2:NB
                i1 = off + b - 1
                i2 = off + b
                dx = _mimg(rx[i2, f] - rx[i1, f], L)
                dy = _mimg(ry[i2, f] - ry[i1, f], L)
                dz = _mimg(rz[i2, f] - rz[i1, f], L)
                cx[b] = cx[b - 1] + dx
                cy[b] = cy[b - 1] + dy
                cz[b] = cz[b - 1] + dz
                l2 = dx * dx + dy * dy + dz * dz
                l = sqrt(l2)
                lb_acc += l
                lb2_acc += l2
                bond_sum += l
                bond_sq_sum += l2
                bond_cnt += 1
                l > max_lb && (max_lb = l)
                l < min_lb && (min_lb = l)
                bi = floor(Int, (l - h_lo) / h_dl) + 1
                if 1 <= bi <= h_nbins
                    bond_hist[bi] += 1.0
                end
                invl = 1.0 / l
                bx = dx * invl; by = dy * invl; bz = dz * invl
                ux[b - 1] = bx; uy[b - 1] = by; uz[b - 1] = bz
                qxx += bx * bx; qyy += by * by; qzz += bz * bz
                qxy += bx * by; qxz += bx * bz; qyz += by * bz
            end

            ree2_acc += cx[NB]^2 + cy[NB]^2 + cz[NB]^2
            mx = 0.0; my = 0.0; mz = 0.0
            for b in 1:NB
                mx += cx[b]; my += cy[b]; mz += cz[b]
            end
            mx /= NB; my /= NB; mz /= NB
            rg2_c = 0.0
            for b in 1:NB
                rg2_c += (cx[b] - mx)^2 + (cy[b] - my)^2 + (cz[b] - mz)^2
            end
            rg2_acc += rg2_c / NB

            for n in 1:nb_chain
                s_r2 = 0.0
                n_pairs = NB - n
                for b in 1:n_pairs
                    ddx = cx[b + n] - cx[b]
                    ddy = cy[b + n] - cy[b]
                    ddz = cz[b + n] - cz[b]
                    s_r2 += ddx * ddx + ddy * ddy + ddz * ddz
                end
                r2_n_frame[n, fi] += s_r2 / n_pairs
            end

            for s in 0:(nb_chain - 1)
                sc = 0.0
                np = nb_chain - s
                for b in 1:np
                    sc += ux[b] * ux[b + s] + uy[b] * uy[b + s] + uz[b] * uz[b + s]
                end
                cb_s_frame[s + 1, fi] += sc / np
            end
        end

        ree2_f = ree2_acc / M
        rg2_f = rg2_acc / M
        ree2_t[fi] = ree2_f
        rg2_t[fi] = rg2_f
        ratio_t[fi] = ree2_f / rg2_f
        lb_t[fi] = lb_acc / nb_tot_f
        lb2_t[fi] = lb2_acc / nb_tot_f
        r2_n_frame[:, fi] ./= M
        cb_s_frame[:, fi] ./= M

        inv_nb = 1.0 / nb_tot_f
        Q = Symmetric([
            1.5 * qxx * inv_nb - 0.5  1.5 * qxy * inv_nb        1.5 * qxz * inv_nb;
            1.5 * qxy * inv_nb        1.5 * qyy * inv_nb - 0.5  1.5 * qyz * inv_nb;
            1.5 * qxz * inv_nb        1.5 * qyz * inv_nb        1.5 * qzz * inv_nb - 0.5
        ])
        s2_t[fi] = maximum(eigvals(Q))
    end

    lb_mean = bond_sum / bond_cnt
    lb2_mean = bond_sq_sum / bond_cnt
    lb_std = sqrt(max(0.0, lb2_mean - lb_mean^2))
    bond_hist ./= (bond_cnt * h_dl)
    hist_centers = [h_lo + (i - 0.5) * h_dl for i in 1:h_nbins]

    st_ree2 = block_stats(ree2_t; nblocks=8)
    st_rg2 = block_stats(rg2_t; nblocks=8)
    st_ratio = block_stats(ratio_t; nblocks=8)
    st_lb = block_stats(lb_t; nblocks=8)
    st_s2 = block_stats(s2_t; nblocks=8)

    dn_mean = Vector{Float64}(undef, nb_chain)
    dn_sem = Vector{Float64}(undef, nb_chain)
    for n in 1:nb_chain
        series_n = vec(r2_n_frame[n, :]) ./ (n .* lb2_t)
        bs = block_stats(series_n; nblocks=8)
        dn_mean[n] = bs.mean
        dn_sem[n] = bs.sem
    end

    cb_mean = Vector{Float64}(undef, nb_chain)
    cb_sem = Vector{Float64}(undef, nb_chain)
    for s in 1:nb_chain
        bs = block_stats(vec(cb_s_frame[s, :]); nblocks=8)
        cb_mean[s] = bs.mean
        cb_sem[s] = bs.sem
    end

    c_end_series = ree2_t ./ ((NB - 1) .* lb2_t)
    st_c_end = block_stats(c_end_series; nblocks=8)
    if NB >= 40
        nlo = max(10, round(Int, 0.35 * NB))
        nhi = min(nb_chain, round(Int, 0.75 * NB))
        plat_series = [mean(r2_n_frame[n, fi] / (n * lb2_t[fi]) for n in nlo:nhi) for fi in 1:nfr]
        st_cinf = block_stats(plat_series; nblocks=8)
    else
        st_cinf = st_c_end
    end

    alpha1 = cb_mean[2]
    alpha1_sem = cb_sem[2]
    lp_nn = alpha1 > 1.0e-4 ? -lb_mean / log(alpha1) : 0.0
    s_cut = findfirst(s -> s >= 2 && cb_mean[s] <= 0.0, 1:nb_chain)
    s_max_int = s_cut === nothing ? nb_chain : (s_cut - 1)
    lp_int = lb_mean * (0.5 + sum(cb_mean[2:s_max_int]))
    fit_s = [s - 1 for s in 2:min(nb_chain, 10) if cb_mean[s] > 0.06]
    lp_exp = lp_nn
    if length(fit_s) >= 2
        xs = Float64.(fit_s) .* lb_mean
        ys = [log(cb_mean[s + 1]) for s in fit_s]
        xm = mean(xs); ym = mean(ys)
        slope = sum((xs .- xm) .* (ys .- ym)) / max(sum((xs .- xm).^2), 1.0e-12)
        if slope < -1.0e-6
            lp_exp = -1.0 / slope
        end
    end

    return (;
        lb_mean, lb_sem=st_lb.sem, lb_std, lb2_mean, min_lb, max_lb,
        ree2_mean=st_ree2.mean, ree2_sem=st_ree2.sem, ree2_t,
        rg2_mean=st_rg2.mean, rg2_sem=st_rg2.sem, rg2_t,
        ratio_mean=st_ratio.mean, ratio_sem=st_ratio.sem,
        c_end_mean=st_c_end.mean, c_end_sem=st_c_end.sem,
        cinf_mean=st_cinf.mean, cinf_sem=st_cinf.sem,
        alpha1, alpha1_sem, lp_nn, lp_int, lp_exp,
        s2_mean=st_s2.mean, s2_sem=st_s2.sem,
        dn_mean, dn_sem, cb_mean, cb_sem,
        hist_centers, bond_hist,
    )
end

# ------------------------------------------------------------------------------
# 3. Multi-Origin Unwrapped MSDs: g_1(t), g_2(t), g_3(t) & Local Slope alpha(t)
# ------------------------------------------------------------------------------

function build_log_lags(max_lag::Int; pts_per_decade::Int=18)
    lags = Int[]
    for k in 1:min(12, max_lag)
        push!(lags, k)
    end
    if max_lag > 12
        cur = 12.0
        fac = 10.0^(1.0 / pts_per_decade)
        while cur < max_lag
            cur *= fac
            ki = round(Int, cur)
            if ki <= max_lag && (isempty(lags) || ki > lags[end])
                push!(lags, ki)
            end
        end
        lags[end] < max_lag && push!(lags, max_lag)
    end
    return lags
end

"""
Compute Kremer-Grest multi-origin MSDs g_1(t) (inner monomers), g_2(t)
(inner monomers in chain COM frame), and g_3(t) (chain COM) with system COM
drift removed and per-chain SEMs across the M chains.
"""
function compute_polymer_msds(ux::Matrix{Float64}, uy::Matrix{Float64}, uz::Matrix{Float64},
                              steps::Vector{Int}, dt::Float64, M::Int, NB::Int;
                              inner_frac::Float64=0.10, max_lag_frac::Float64=0.65)
    N, nf = size(ux)
    @assert N == M * NB
    dstep = steps[2] - steps[1]
    dt_frame = dstep * dt

    n_in = max(2, round(Int, inner_frac * NB))
    iseven(NB) && isodd(n_in) && (n_in += 1)
    i_lo = div(NB - n_in, 2) + 1
    i_hi = i_lo + n_in - 1
    inner_range = i_lo:i_hi

    ux_c = similar(ux); uy_c = similar(uy); uz_c = similar(uz)
    cmx = Matrix{Float64}(undef, M, nf)
    cmy = Matrix{Float64}(undef, M, nf)
    cmz = Matrix{Float64}(undef, M, nf)
    @inbounds for f in 1:nf
        sx = 0.0; sy = 0.0; sz = 0.0
        for i in 1:N
            sx += ux[i, f]; sy += uy[i, f]; sz += uz[i, f]
        end
        sx /= N; sy /= N; sz /= N
        for i in 1:N
            ux_c[i, f] = ux[i, f] - sx
            uy_c[i, f] = uy[i, f] - sy
            uz_c[i, f] = uz[i, f] - sz
        end
        for c in 1:M
            off = (c - 1) * NB
            mx = 0.0; my = 0.0; mz = 0.0
            for b in 1:NB
                mx += ux_c[off + b, f]
                my += uy_c[off + b, f]
                mz += uz_c[off + b, f]
            end
            cmx[c, f] = mx / NB
            cmy[c, f] = my / NB
            cmz[c, f] = mz / NB
        end
    end

    max_lag = max(1, floor(Int, max_lag_frac * (nf - 1)))
    lags = build_log_lags(max_lag; pts_per_decade=18)
    nl = length(lags)

    t_lag = Vector{Float64}(undef, nl)
    g1 = Vector{Float64}(undef, nl); g1_sem = Vector{Float64}(undef, nl)
    g2 = Vector{Float64}(undef, nl); g2_sem = Vector{Float64}(undef, nl)
    g3 = Vector{Float64}(undef, nl); g3_sem = Vector{Float64}(undef, nl)

    g1_chain = Vector{Float64}(undef, M)
    g2_chain = Vector{Float64}(undef, M)
    g3_chain = Vector{Float64}(undef, M)

    @inbounds for (li, k) in enumerate(lags)
        t_lag[li] = k * dt_frame
        n_orig = nf - k
        stride = max(1, n_orig ÷ 250)
        origs = 1:stride:n_orig
        inv_no = 1.0 / length(origs)
        inv_in = 1.0 / length(inner_range)
        for c in 1:M
            off = (c - 1) * NB
            s1 = 0.0; s2 = 0.0; s3 = 0.0
            for f0 in origs
                f1 = f0 + k
                dcmx = cmx[c, f1] - cmx[c, f0]
                dcmy = cmy[c, f1] - cmy[c, f0]
                dcmz = cmz[c, f1] - cmz[c, f0]
                s3 += dcmx * dcmx + dcmy * dcmy + dcmz * dcmz
                s1_f = 0.0; s2_f = 0.0
                for b in inner_range
                    idx = off + b
                    dx = ux_c[idx, f1] - ux_c[idx, f0]
                    dy = uy_c[idx, f1] - uy_c[idx, f0]
                    dz = uz_c[idx, f1] - uz_c[idx, f0]
                    s1_f += dx * dx + dy * dy + dz * dz
                    rx2 = dx - dcmx; ry2 = dy - dcmy; rz2 = dz - dcmz
                    s2_f += rx2 * rx2 + ry2 * ry2 + rz2 * rz2
                end
                s1 += s1_f * inv_in
                s2 += s2_f * inv_in
            end
            g1_chain[c] = s1 * inv_no
            g2_chain[c] = s2 * inv_no
            g3_chain[c] = s3 * inv_no
        end
        g1[li] = mean(g1_chain); g1_sem[li] = std(g1_chain) / sqrt(M)
        g2[li] = mean(g2_chain); g2_sem[li] = std(g2_chain) / sqrt(M)
        g3[li] = mean(g3_chain); g3_sem[li] = std(g3_chain) / sqrt(M)
    end
    return (; t=t_lag, g1, g1_sem, g2, g2_sem, g3, g3_sem, inner_range)
end

"""Merge high-resolution burst MSD with long-time main MSD."""
function merge_burst_and_main_msd(burst, main)
    t_cut = main.t[1] * 0.999
    keep_b = findall(t -> t < t_cut, burst.t)
    return (
        t      = vcat(burst.t[keep_b], main.t),
        g1     = vcat(burst.g1[keep_b], main.g1),
        g1_sem = vcat(burst.g1_sem[keep_b], main.g1_sem),
        g2     = vcat(burst.g2[keep_b], main.g2),
        g2_sem = vcat(burst.g2_sem[keep_b], main.g2_sem),
        g3     = vcat(burst.g3[keep_b], main.g3),
        g3_sem = vcat(burst.g3_sem[keep_b], main.g3_sem),
    )
end

"""Fit log-log power-law exponent alpha on [t_lo, t_hi] and return `(; alpha, err, npts)`."""
function fit_powerlaw_slope(t::Vector{Float64}, y::Vector{Float64}, t_lo::Float64, t_hi::Float64)
    idx = findall(i -> t_lo <= t[i] <= t_hi && y[i] > 0.0, eachindex(t))
    length(idx) >= 2 || return (; alpha=NaN, err=NaN, npts=length(idx))
    lx = log.(t[idx])
    ly = log.(y[idx])
    xm = mean(lx); ym = mean(ly)
    sxx = sum((lx .- xm).^2)
    alpha = sum((lx .- xm) .* (ly .- ym)) / max(sxx, 1.0e-12)
    resid = ly .- (ym .+ alpha .* (lx .- xm))
    err = length(idx) > 2 ? sqrt(sum(abs2, resid) / ((length(idx) - 2) * sxx)) : 0.0
    return (; alpha, err, npts=length(idx))
end

"""Compute smooth local logarithmic slope alpha(t) = d ln(y) / d ln(t) over multiplicative window."""
function local_log_slope(t::Vector{Float64}, y::Vector{Float64}; half_decade::Float64=0.28)
    n = length(t)
    alphas = fill(NaN, n)
    fac = 10.0^half_decade
    for i in 1:n
        fit = fit_powerlaw_slope(t, y, t[i] / fac, t[i] * fac)
        fit.npts >= 3 && (alphas[i] = fit.alpha)
    end
    return alphas
end

# ------------------------------------------------------------------------------
# 4. Main Analysis Pipeline
# ------------------------------------------------------------------------------

function main()
    outdir = tutorial_out_dir(@__DIR__)
    cfg = read_kv_csv(joinpath(outdir, "run_config.csv"))
    fast = parse(Bool, cfg["fast_mode"])
    dt = parse(Float64, cfg["dt"])
    M_short = parse(Int, cfg["M_short"])
    N_short = parse(Int, cfg["N_short"])
    M_ent = parse(Int, cfg["M_ent"])
    N_ent = parse(Int, cfg["N_ent"])
    M_semi = parse(Int, cfg["M_semi"])
    N_semi = parse(Int, cfg["N_semi"])
    kbend_list = parse.(Float64, split(cfg["kbend_list"], ";"))

    println("="^78)
    @printf("Tutorial T12 Quantitative Analysis (%s mode)\n", fast ? "TUTORIAL_FAST" : "PRODUCTION")
    println("="^78)

    checks_ok = true
    n_checks = 0; n_checks_pass = 0
    record_check(ok::Bool) = (n_checks += 1; ok && (n_checks_pass += 1); checks_ok &= ok)

    phys_ok = true
    n_phys = 0; n_phys_pass = 0
    record_phys(ok::Bool) = (n_phys += 1; ok && (n_phys_pass += 1); phys_ok &= ok)

    # ------------------------------------------------------------------
    # Part A: Short Unentangled Flexible Rouse Melt (N = 20)
    # ------------------------------------------------------------------
    println("\n[1] Short Unentangled Melt (N=$(N_short), M=$(M_short), k_bend=0)")
    tr_short = load_gsd_trajectory(joinpath(outdir, "short_N$(N_short).gsd"))
    tr_short_burst = load_gsd_trajectory(joinpath(outdir, "short_N$(N_short)_burst.gsd"))
    th_short = read_csv_columns(joinpath(outdir, "short_N$(N_short)_thermo.csv"))
    T_short = block_stats(col_f64(th_short, "thermo.temperature"); nblocks=8)
    U_short = block_stats(col_f64(th_short, "thermo.potential_energy") ./ (M_short * N_short); nblocks=8)
    P_short = block_stats(col_f64(th_short, "press.pressure"); nblocks=8)
    conf_short = analyze_conformations(tr_short.rx, tr_short.ry, tr_short.rz, tr_short.L, M_short, N_short)

    msd_short_main = compute_polymer_msds(tr_short.ux, tr_short.uy, tr_short.uz, tr_short.steps, dt, M_short, N_short;
                                          inner_frac=0.20, max_lag_frac=0.60)
    msd_short_burst = compute_polymer_msds(tr_short_burst.ux, tr_short_burst.uy, tr_short_burst.uz, tr_short_burst.steps, dt, M_short, N_short;
                                           inner_frac=0.20, max_lag_frac=0.20)
    msd_short = merge_burst_and_main_msd(msd_short_burst, msd_short_main)
    alpha_short_loc = local_log_slope(msd_short.t, msd_short.g1)

    if !fast
        fit_short_rouse = fit_powerlaw_slope(msd_short.t, msd_short.g1, 15.0, 200.0)
        fit_short_diff = fit_powerlaw_slope(msd_short.t, msd_short.g1, 800.0, 2200.0)
        fit_short_g3 = fit_powerlaw_slope(msd_short.t, msd_short.g3, 500.0, 2200.0)
        d_idx = findall(t -> 800.0 <= t <= 2200.0, msd_short.t)
        D_cm_short = mean(msd_short.g3[d_idx] ./ (6.0 .* msd_short.t[d_idx]))
        D_cm_short_sem = std(msd_short.g3[d_idx] ./ (6.0 .* msd_short.t[d_idx])) / sqrt(length(d_idx))
    else
        fit_short_rouse = fit_powerlaw_slope(msd_short.t, msd_short.g1, 4.0, 40.0)
        fit_short_diff = fit_powerlaw_slope(msd_short.t, msd_short.g1, 20.0, 70.0)
        fit_short_g3 = fit_powerlaw_slope(msd_short.t, msd_short.g3, 10.0, 70.0)
        D_cm_short = msd_short.g3[end] / (6.0 * msd_short.t[end])
        D_cm_short_sem = msd_short.g3_sem[end] / (6.0 * msd_short.t[end])
    end

    record_check(verify_check("N=$(N_short) FENE bond bound max l_b < 1.38", conf_short.max_lb < 1.38,
                              @sprintf("max l_b = %.4f σ (R0 = 1.5 σ)", conf_short.max_lb)))
    record_phys(verify_range("N=$(N_short) T*", T_short.mean, T_short.sem, 0.985, 1.015; fast_relax=fast))
    record_phys(verify_range("N=$(N_short) <l_b>", conf_short.lb_mean, conf_short.lb_sem, 0.960, 0.978; unit="σ", fast_relax=fast))
    record_phys(verify_consistent("N=$(N_short) <Ree^2>/<Rg^2> vs Gaussian", conf_short.ratio_mean, conf_short.ratio_sem, 6.0;
                                  zmax=fast ? 5.0 : 3.5, fast_relax=fast))
    record_phys(verify_range("N=$(N_short) C_{N-1}", conf_short.c_end_mean, conf_short.c_end_sem, 1.50, 1.88; fast_relax=fast))
    record_phys(verify_range("N=$(N_short) Rouse slope alpha(g1)", fit_short_rouse.alpha, fit_short_rouse.err, 0.48, 0.72; fast_relax=fast))
    record_phys(verify_range("N=$(N_short) Diffusive slope alpha(g1)", fit_short_diff.alpha, fit_short_diff.err, 0.82, 1.10; fast_relax=fast))
    DN_val = D_cm_short * N_short
    DN_sem = D_cm_short_sem * N_short
    report_diagnostic("N=$(N_short) D_CM * N vs KG 1990 (0.065)", DN_val, DN_sem;
                      note=@sprintf("Δ=%+.4f ± %.4f (%+.1f%%), P*=%.3f", DN_val - 0.065, DN_sem,
                                    100.0 * (DN_val - 0.065) / 0.065, P_short.mean))

    # ------------------------------------------------------------------
    # Part B: Entanglement-Onset Melt (N = 100, Z ~ 1.15) + GSD Checkpoint Restart Audit
    # ------------------------------------------------------------------
    println("\n[2] Entanglement-Onset Melt (N=$(N_ent), M=$(M_ent), N_tot=$(M_ent*N_ent)) & GSD Checkpoint Audit")
    s1_gsd_path = joinpath(outdir, "ent_N$(N_ent)_stage1.gsd")
    s2_gsd_path = joinpath(outdir, "ent_N$(N_ent)_stage2.gsd")
    tr_s1 = load_gsd_trajectory(s1_gsd_path)
    tr_s2 = load_gsd_trajectory(s2_gsd_path)
    tr_ent_burst = load_gsd_trajectory(joinpath(outdir, "ent_N$(N_ent)_burst.gsd"))

    # GSD boundary regression check (Stage 1 last frame vs Stage 2 frame 1)
    f_s1_end = read_gsd_frame!(s1_gsd_path; frame=-1)
    f_s2_beg = read_gsd_frame!(s2_gsd_path; frame=1)
    live_audit = read_kv_csv(joinpath(outdir, "checkpoint_live_audit.csv"))

    disk_step_eq = (f_s1_end.step == f_s2_beg.step)
    disk_bonds_eq = (f_s1_end.topology.bonds.tuples == f_s2_beg.topology.bonds.tuples)
    disk_img_eq = (f_s1_end.particle_properties[:image] == f_s2_beg.particle_properties[:image])
    disk_dr = max(
        maximum(abs.(Float64.(f_s2_beg.rx) .- Float64.(f_s1_end.rx))),
        maximum(abs.(Float64.(f_s2_beg.ry) .- Float64.(f_s1_end.ry))),
        maximum(abs.(Float64.(f_s2_beg.rz) .- Float64.(f_s1_end.rz))),
    )
    disk_dv = max(
        maximum(abs.(Float64.(f_s2_beg.vx) .- Float64.(f_s1_end.vx))),
        maximum(abs.(Float64.(f_s2_beg.vy) .- Float64.(f_s1_end.vy))),
        maximum(abs.(Float64.(f_s2_beg.vz) .- Float64.(f_s1_end.vz))),
    )
    disk_du = maximum(abs.(
        Float64.(f_s2_beg.particle_properties[:position_unwrapped]) .-
        Float64.(f_s1_end.particle_properties[:position_unwrapped])
    ))
    live_dU = parse(Float64, live_audit["dU_per_N_abs"])
    live_dT = parse(Float64, live_audit["dT_abs"])

    # Stitch Stage 1 (frames 1..nf1) + Stage 2 (frames 2..nf2) into one continuous trajectory
    steps_ent = vcat(tr_s1.steps, tr_s2.steps[2:end])
    rx_ent = hcat(tr_s1.rx, tr_s2.rx[:, 2:end])
    ry_ent = hcat(tr_s1.ry, tr_s2.ry[:, 2:end])
    rz_ent = hcat(tr_s1.rz, tr_s2.rz[:, 2:end])
    ux_ent = hcat(tr_s1.ux, tr_s2.ux[:, 2:end])
    uy_ent = hcat(tr_s1.uy, tr_s2.uy[:, 2:end])
    uz_ent = hcat(tr_s1.uz, tr_s2.uz[:, 2:end])
    nf1 = tr_s1.nf
    nf_tot = length(steps_ent)
    t_ckpt = steps_ent[nf1] * dt

    # Single-interval unwrapped displacement across the restart boundary (nf1 -> nf1+1)
    step_msd_1 = Vector{Float64}(undef, nf_tot - 1)
    @inbounds for k in 1:(nf_tot - 1)
        s = 0.0
        for i in 1:(M_ent * N_ent)
            dx = ux_ent[i, k + 1] - ux_ent[i, k]
            dy = uy_ent[i, k + 1] - uy_ent[i, k]
            dz = uz_ent[i, k + 1] - uz_ent[i, k]
            s += dx * dx + dy * dy + dz * dz
        end
        step_msd_1[k] = s / (M_ent * N_ent)
    end
    msd_boundary = step_msd_1[nf1]
    interior_vals = [step_msd_1[k] for k in eachindex(step_msd_1) if k != nf1]
    msd_int_mean = mean(interior_vals)
    msd_int_std = max(std(interior_vals), 1.0e-12)
    boundary_kink_z = abs(msd_boundary - msd_int_mean) / msd_int_std

    th_s1 = read_csv_columns(joinpath(outdir, "ent_N$(N_ent)_stage1_thermo.csv"))
    th_s2 = read_csv_columns(joinpath(outdir, "ent_N$(N_ent)_stage2_thermo.csv"))
    N_tot_ent = M_ent * N_ent
    T_s1 = block_stats(col_f64(th_s1, "thermo.temperature"); nblocks=8)
    T_s2 = block_stats(col_f64(th_s2, "thermo.temperature"); nblocks=8)
    U_s1 = block_stats(col_f64(th_s1, "thermo.potential_energy") ./ N_tot_ent; nblocks=8)
    U_s2 = block_stats(col_f64(th_s2, "thermo.potential_energy") ./ N_tot_ent; nblocks=8)
    P_s1 = block_stats(col_f64(th_s1, "press.pressure"); nblocks=8)
    P_s2 = block_stats(col_f64(th_s2, "press.pressure"); nblocks=8)

    conf_s1 = analyze_conformations(tr_s1.rx, tr_s1.ry, tr_s1.rz, tr_s1.L, M_ent, N_ent)
    conf_s2 = analyze_conformations(tr_s2.rx, tr_s2.ry, tr_s2.rz, tr_s2.L, M_ent, N_ent)
    conf_ent = analyze_conformations(rx_ent, ry_ent, rz_ent, tr_s1.L, M_ent, N_ent)

    dT_stage_z = abs(T_s2.mean - T_s1.mean) / max(sqrt(T_s1.sem^2 + T_s2.sem^2), 1.0e-12)
    dU_stage_z = abs(U_s2.mean - U_s1.mean) / max(sqrt(U_s1.sem^2 + U_s2.sem^2), 1.0e-12)
    dlb_stage_z = abs(conf_s2.lb_mean - conf_s1.lb_mean) / max(sqrt(conf_s1.lb_sem^2 + conf_s2.lb_sem^2), 1.0e-12)
    dRee_stage_z = abs(conf_s2.ree2_mean - conf_s1.ree2_mean) / max(sqrt(conf_s1.ree2_sem^2 + conf_s2.ree2_sem^2), 1.0e-12)

    # Software checkpoint regression checks (demoted via verify_check, NOT physics validation)
    println("  -- Software & Checkpoint Regression Checks --")
    record_check(verify_check("GSD checkpoint pos/vel/unwrap reload",
                              disk_dr <= 1.0e-12 && disk_dv <= 1.0e-12 && disk_du <= 1.0e-12,
                              @sprintf("max|Δr|=%.1e, max|Δv|=%.1e, max|Δr_u|=%.1e", disk_dr, disk_dv, disk_du)))
    record_check(verify_check("GSD checkpoint live GPU |dU/N|", live_dU <= 1.0e-4,
                              @sprintf("|ΔU/N| = %.2e, |ΔT| = %.2e", live_dU, live_dT)))
    record_check(verify_check("GSD checkpoint metadata/topology", disk_step_eq && disk_bonds_eq && disk_img_eq,
                              @sprintf("step=%s bonds=%s image=%s (t_ckpt=%.1f τ)",
                                       string(disk_step_eq), string(disk_bonds_eq), string(disk_img_eq), t_ckpt)))
    record_check(verify_check("Unwrapped restart boundary continuity", fast || boundary_kink_z <= 3.0,
                              @sprintf("step MSD=%.3f vs interior %.3f±%.3f (%.2fσ)",
                                       msd_boundary, msd_int_mean, msd_int_std, boundary_kink_z)))
    record_check(verify_check("N=$(N_ent) FENE bond bound max l_b < 1.38", conf_ent.max_lb < 1.38,
                              @sprintf("max l_b = %.4f σ (R0 = 1.5 σ)", conf_ent.max_lb)))

    # Stage 1 -> Stage 2 ensemble continuity & N=100 physical conformations
    println("  -- Physical Validation (Conformation & Ensemble Continuity) --")
    record_phys(verify_consistent("Stage 2 vs Stage 1 T*", T_s2.mean, T_s2.sem, T_s1.mean;
                                  ref_err=T_s1.sem, zmax=3.0, fast_relax=fast))
    record_phys(verify_consistent("Stage 2 vs Stage 1 U*/N", U_s2.mean, U_s2.sem, U_s1.mean;
                                  ref_err=U_s1.sem, zmax=3.0, fast_relax=fast))
    record_phys(verify_range("N=$(N_ent) <l_b>", conf_ent.lb_mean, conf_ent.lb_sem, 0.962, 0.978; unit="σ", fast_relax=fast))
    record_phys(verify_consistent("N=$(N_ent) <Ree^2>/<Rg^2> vs Gaussian", conf_ent.ratio_mean, conf_ent.ratio_sem, 6.0;
                                  zmax=fast ? 5.0 : 3.5, fast_relax=fast))
    record_phys(verify_range("N=$(N_ent) C_inf plateau", conf_ent.cinf_mean, conf_ent.cinf_sem, 1.65, 1.92; fast_relax=fast))

    # Multi-origin MSDs across stitched Stage 1 + Stage 2 (inner 5 monomers for N = 100)
    msd_ent_main = compute_polymer_msds(ux_ent, uy_ent, uz_ent, steps_ent, dt, M_ent, N_ent;
                                        inner_frac=0.05, max_lag_frac=0.625)
    msd_ent_burst = compute_polymer_msds(tr_ent_burst.ux, tr_ent_burst.uy, tr_ent_burst.uz, tr_ent_burst.steps, dt, M_ent, N_ent;
                                         inner_frac=0.05, max_lag_frac=0.16)
    msd_ent = merge_burst_and_main_msd(msd_ent_burst, msd_ent_main)
    alpha_ent_loc = local_log_slope(msd_ent.t, msd_ent.g1)

    if !fast
        # Rouse regime and sub-Rouse entanglement-onset slowing down (Z = N/N_e,ppa ~ 1.15;
        # no asymptotic t^(1/4) reptation regime exists at N = 100, so we do NOT extract tau_e
        # from a forced t^(1/4) asymptote intersection).
        fit_ent_rouse = fit_powerlaw_slope(msd_ent.t, msd_ent.g1, 60.0, 600.0)
        fit_ent_subrouse = fit_powerlaw_slope(msd_ent.t, msd_ent.g1, 4_500.0, 10_500.0)
        fit_ent_g2_sub = fit_powerlaw_slope(msd_ent.t, msd_ent.g2, 4_500.0, 10_500.0)
        norm_ent = msd_ent.g1 ./ sqrt.(msd_ent.t)
        r_idx = findall(t -> 100.0 <= t <= 500.0, msd_ent.t)
        peak_norm = maximum(norm_ent[r_idx])
        tail_idx = findall(t -> 10_000.0 <= t <= 18_000.0, msd_ent.t)
        tail_norm = isempty(tail_idx) ? norm_ent[end] : minimum(norm_ent[tail_idx])
        downturn_ratio = tail_norm / peak_norm
        win_min = findall(i -> msd_ent.t[i] >= 500.0 && isfinite(alpha_ent_loc[i]), eachindex(msd_ent.t))
        kmin = isempty(win_min) ? argmin(abs.(msd_ent.t .- 7_000.0)) : win_min[argmin(alpha_ent_loc[win_min])]
        t_min_alpha = msd_ent.t[kmin]
        alpha_min_loc = alpha_ent_loc[kmin]
    else
        fit_ent_rouse = fit_powerlaw_slope(msd_ent.t, msd_ent.g1, 4.0, 40.0)
        fit_ent_subrouse = fit_powerlaw_slope(msd_ent.t, msd_ent.g1, 20.0, 75.0)
        fit_ent_g2_sub = fit_powerlaw_slope(msd_ent.t, msd_ent.g2, 20.0, 75.0)
        norm_ent = msd_ent.g1 ./ sqrt.(msd_ent.t)
        peak_norm = maximum(norm_ent)
        downturn_ratio = norm_ent[end] / max(peak_norm, 1.0e-12)
        t_min_alpha = msd_ent.t[end]
        alpha_min_loc = fit_ent_subrouse.alpha
    end

    record_phys(verify_range("N=$(N_ent) Rouse slope alpha_R", fit_ent_rouse.alpha, fit_ent_rouse.err, 0.45, 0.62; fast_relax=fast))
    record_phys(verify_range("N=$(N_ent) Sub-Rouse onset slope alpha", fit_ent_subrouse.alpha, fit_ent_subrouse.err, 0.25, 0.42; fast_relax=fast))
    record_phys(verify_range("N=$(N_ent) g1/t^0.5 downturn ratio", downturn_ratio, 0.0, 0.40, 0.88; fast_relax=fast))

    # Non-gated physical diagnostics: Z = N/N_e,ppa, FRC cancellation, and finite-size L/R_ee
    println("  -- Non-Gated Physical Diagnostics (N=$(N_ent)) --")
    Z_ppa = N_ent / 86.0
    report_diagnostic("N=$(N_ent) entanglement onset alpha_min", fit_ent_subrouse.alpha, fit_ent_subrouse.err;
                      note=@sprintf("Z=N/N_e,ppa≈%.2f (N_e,ppa≈85-87); downturn=%.3f, t_min≈%.0f τ, alpha(g2)=%.3f",
                                    Z_ppa, downturn_ratio, t_min_alpha, fit_ent_g2_sub.alpha))

    th_ent = isolated_triplet_reference(0.0; l_b=conf_ent.lb_mean)
    Cinf_frc_meas = (1.0 + conf_ent.alpha1) / max(1.0 - conf_ent.alpha1, 1.0e-12)
    dC_frc = conf_ent.cinf_mean - Cinf_frc_meas
    zC_frc = conf_ent.cinf_sem > 0 ? dC_frc / conf_ent.cinf_sem : 0.0
    report_diagnostic("N=$(N_ent) C_inf - C_inf^FRC(meas)", dC_frc, conf_ent.cinf_sem;
                      note=@sprintf("meas C_inf=%.3f vs FRC(<cos ψ>=%.3f)=%.3f (%+.1fσ); 1-3 WCA <cos ψ>=%.3f -> %.3f",
                                    conf_ent.cinf_mean, conf_ent.alpha1, Cinf_frc_meas, zC_frc,
                                    th_ent.alpha_13, th_ent.Cinf_13))

    Ree_ent = sqrt(conf_ent.ree2_mean)
    L_over_Ree = tr_s1.L / Ree_ent
    report_diagnostic("N=$(N_ent) box ratio L / R_ee", L_over_Ree;
                      note=@sprintf("L=%.2f σ vs 2*R_ee=%.2f σ (%s)",
                                    tr_s1.L, 2.0 * Ree_ent,
                                    L_over_Ree < 2.0 ? "L < 2 R_ee: finite-size self-image caveat" : "L >= 2 R_ee"))

    # ------------------------------------------------------------------
    # Part C: Semi-Flexible Melts (`CosineSquaredAngleForce`)
    # ------------------------------------------------------------------
    println("\n[3] Semi-Flexible Melts (N=$(N_semi), M=$(M_semi), CosineSquaredAngleForce)")
    semi_rows = Vector{Any}()
    internal_semi_rows = Vector{Any}()
    cb_semi_rows = Vector{Any}()

    th0 = isolated_triplet_reference(0.0; l_b=conf_short.lb_mean)
    push!(semi_rows, [
        0.0, M_short, N_short,
        @sprintf("%.5f", T_short.mean), @sprintf("%.5f", T_short.sem),
        @sprintf("%.5f", U_short.mean), @sprintf("%.5f", U_short.sem),
        @sprintf("%.5f", conf_short.lb_mean), @sprintf("%.5f", conf_short.lb_sem), @sprintf("%.4f", conf_short.max_lb),
        @sprintf("%.4f", conf_short.ree2_mean), @sprintf("%.4f", conf_short.ree2_sem),
        @sprintf("%.4f", conf_short.rg2_mean), @sprintf("%.4f", conf_short.rg2_sem),
        @sprintf("%.4f", conf_short.ratio_mean), @sprintf("%.4f", conf_short.ratio_sem),
        @sprintf("%.4f", conf_short.c_end_mean), @sprintf("%.4f", conf_short.c_end_sem),
        @sprintf("%.5f", conf_short.alpha1), @sprintf("%.5f", conf_short.alpha1_sem),
        @sprintf("%.4f", conf_short.lp_nn), @sprintf("%.4f", conf_short.lp_int), @sprintf("%.4f", conf_short.lp_exp),
        @sprintf("%.4f", conf_short.s2_mean),
        @sprintf("%.5f", th0.alpha_13), @sprintf("%.4f", th0.Cinf_13), @sprintf("%.4f", th0.lp_over_lb_13 * conf_short.lb_mean),
    ])
    for n in 1:(N_short - 1)
        push!(internal_semi_rows, [
            0.0, n,
            @sprintf("%.5f", conf_short.dn_mean[n]), @sprintf("%.5f", conf_short.dn_sem[n]),
            @sprintf("%.5f", frc_internal_ratio(n, conf_short.alpha1)),
            @sprintf("%.5f", frc_internal_ratio(n, th0.alpha_13)),
            @sprintf("%.5f", wlc_internal_ratio(n, conf_short.lp_int / conf_short.lb_mean)),
        ])
    end
    for s in 0:(N_short - 2)
        push!(cb_semi_rows, [0.0, s, @sprintf("%.5f", conf_short.cb_mean[s + 1]), @sprintf("%.5f", conf_short.cb_sem[s + 1])])
    end

    prev_c = conf_short.c_end_mean
    hist_k4 = nothing
    for kb in kbend_list
        ktag = @sprintf("k%d", round(Int, kb))
        tr_sf = load_gsd_trajectory(joinpath(outdir, "semi_$(ktag).gsd"))
        th_sf = read_csv_columns(joinpath(outdir, "semi_$(ktag)_thermo.csv"))
        T_sf = block_stats(col_f64(th_sf, "thermo.temperature"); nblocks=8)
        U_sf = block_stats(col_f64(th_sf, "thermo.potential_energy") ./ (M_semi * N_semi); nblocks=8)
        conf_sf = analyze_conformations(tr_sf.rx, tr_sf.ry, tr_sf.rz, tr_sf.L, M_semi, N_semi)
        th_pred = isolated_triplet_reference(kb; l_b=conf_sf.lb_mean)
        if abs(kb - 4.0) < 0.1
            hist_k4 = conf_sf
        end

        record_check(verify_check("Semi k=$(kb) FENE bond bound max l_b < 1.38", conf_sf.max_lb < 1.38,
                                  @sprintf("max l_b = %.4f σ (R0 = 1.5 σ)", conf_sf.max_lb)))
        record_phys(verify_range("Semi k=$(kb) T*", T_sf.mean, T_sf.sem, 0.985, 1.015; fast_relax=fast))
        record_phys(verify_range("Semi k=$(kb) isotropic S_2", conf_sf.s2_mean, conf_sf.s2_sem, 0.0, 0.12; fast_relax=fast))
        dC_stiff = conf_sf.c_end_mean - prev_c
        record_phys(verify_range("Semi k=$(kb) stiffening ΔC_{N-1} > 0", dC_stiff, conf_sf.c_end_sem, 0.0, 5.0; fast_relax=fast))
        report_diagnostic("Semi k=$(kb) <cos psi> vs 1-3 WCA", conf_sf.alpha1, conf_sf.alpha1_sem;
                          note=@sprintf("isolated 1-3 WCA=%.3f, Δ=%+.3f; C_{N-1}=%.3f vs FRC_13=%.3f",
                                        th_pred.alpha_13, conf_sf.alpha1 - th_pred.alpha_13,
                                        conf_sf.c_end_mean, frc_internal_ratio(N_semi - 1, th_pred.alpha_13)))
        prev_c = conf_sf.c_end_mean

        push!(semi_rows, [
            kb, M_semi, N_semi,
            @sprintf("%.5f", T_sf.mean), @sprintf("%.5f", T_sf.sem),
            @sprintf("%.5f", U_sf.mean), @sprintf("%.5f", U_sf.sem),
            @sprintf("%.5f", conf_sf.lb_mean), @sprintf("%.5f", conf_sf.lb_sem), @sprintf("%.4f", conf_sf.max_lb),
            @sprintf("%.4f", conf_sf.ree2_mean), @sprintf("%.4f", conf_sf.ree2_sem),
            @sprintf("%.4f", conf_sf.rg2_mean), @sprintf("%.4f", conf_sf.rg2_sem),
            @sprintf("%.4f", conf_sf.ratio_mean), @sprintf("%.4f", conf_sf.ratio_sem),
            @sprintf("%.4f", conf_sf.c_end_mean), @sprintf("%.4f", conf_sf.c_end_sem),
            @sprintf("%.5f", conf_sf.alpha1), @sprintf("%.5f", conf_sf.alpha1_sem),
            @sprintf("%.4f", conf_sf.lp_nn), @sprintf("%.4f", conf_sf.lp_int), @sprintf("%.4f", conf_sf.lp_exp),
            @sprintf("%.4f", conf_sf.s2_mean),
            @sprintf("%.5f", th_pred.alpha_13), @sprintf("%.4f", th_pred.Cinf_13), @sprintf("%.4f", th_pred.lp_over_lb_13 * conf_sf.lb_mean),
        ])
        for n in 1:(N_semi - 1)
            push!(internal_semi_rows, [
                kb, n,
                @sprintf("%.5f", conf_sf.dn_mean[n]), @sprintf("%.5f", conf_sf.dn_sem[n]),
                @sprintf("%.5f", frc_internal_ratio(n, conf_sf.alpha1)),
                @sprintf("%.5f", frc_internal_ratio(n, th_pred.alpha_13)),
                @sprintf("%.5f", wlc_internal_ratio(n, conf_sf.lp_int / conf_sf.lb_mean)),
            ])
        end
        for s in 0:(N_semi - 2)
            push!(cb_semi_rows, [kb, s, @sprintf("%.5f", conf_sf.cb_mean[s + 1]), @sprintf("%.5f", conf_sf.cb_sem[s + 1])])
        end
    end

    # ------------------------------------------------------------------
    # 5. Write Clean Summary CSVs for `plot.py` and Documentation Tables
    # ------------------------------------------------------------------
    write_csv(
        joinpath(outdir, "summary_bond_hist.csv"),
        ["l_b", "P_short_N20", "P_ent_stage1", "P_ent_stage2", "P_semi_k4"],
        [
            [
                @sprintf("%.4f", conf_short.hist_centers[i]),
                @sprintf("%.6f", conf_short.bond_hist[i]),
                @sprintf("%.6f", conf_s1.bond_hist[i]),
                @sprintf("%.6f", conf_s2.bond_hist[i]),
                @sprintf("%.6f", hist_k4 === nothing ? 0.0 : hist_k4.bond_hist[i]),
            ]
            for i in eachindex(conf_short.hist_centers)
        ],
    )

    write_csv(
        joinpath(outdir, "summary_internal_entangled.csv"),
        ["n", "dn_s1", "dn_s1_sem", "dn_s2", "dn_s2_sem", "dn_all", "dn_all_sem", "dn_frc_meas", "dn_frc_13wca"],
        [
            [
                n,
                @sprintf("%.5f", conf_s1.dn_mean[n]), @sprintf("%.5f", conf_s1.dn_sem[n]),
                @sprintf("%.5f", conf_s2.dn_mean[n]), @sprintf("%.5f", conf_s2.dn_sem[n]),
                @sprintf("%.5f", conf_ent.dn_mean[n]), @sprintf("%.5f", conf_ent.dn_sem[n]),
                @sprintf("%.5f", frc_internal_ratio(n, conf_ent.alpha1)),
                @sprintf("%.5f", frc_internal_ratio(n, th_ent.alpha_13)),
            ]
            for n in 1:(N_ent - 1)
        ],
    )

    write_csv(
        joinpath(outdir, "summary_semiflexible.csv"),
        [
            "k_bend", "M", "NB", "T_mean", "T_sem", "U_per_N_mean", "U_per_N_sem",
            "lb_mean", "lb_sem", "max_lb", "Ree2_mean", "Ree2_sem", "Rg2_mean", "Rg2_sem",
            "ratio_mean", "ratio_sem", "C_end_mean", "C_end_sem",
            "alpha1", "alpha1_sem", "lp_nn", "lp_int", "lp_exp", "S2_mean",
            "th_alpha13", "th_Cinf13", "th_lp13",
        ],
        semi_rows,
    )
    write_csv(
        joinpath(outdir, "summary_internal_semiflexible.csv"),
        ["k_bend", "n", "dn_mean", "dn_sem", "dn_frc_meas", "dn_frc_13wca", "dn_wlc_int"],
        internal_semi_rows,
    )
    write_csv(
        joinpath(outdir, "summary_cb_semiflexible.csv"),
        ["k_bend", "s", "cb_mean", "cb_sem"],
        cb_semi_rows,
    )
    k_grid = collect(range(0.0, 9.0; length=91))
    write_csv(
        joinpath(outdir, "summary_semiflexible_theory.csv"),
        ["k_bend", "alpha_13", "Cinf_13", "C19_13", "lp_over_lb_13"],
        [
            begin
                th = isolated_triplet_reference(kv; l_b=0.97)
                [
                    @sprintf("%.3f", kv),
                    @sprintf("%.5f", th.alpha_13),
                    @sprintf("%.5f", th.Cinf_13),
                    @sprintf("%.5f", frc_internal_ratio(N_semi - 1, th.alpha_13)),
                    @sprintf("%.5f", th.lp_over_lb_13),
                ]
            end
            for kv in k_grid
        ],
    )

    write_csv(
        joinpath(outdir, "summary_msd_short.csv"),
        ["t", "g1", "g1_sem", "g2", "g2_sem", "g3", "g3_sem", "g1_over_sqrt_t", "alpha_local"],
        [
            [
                @sprintf("%.5f", msd_short.t[i]),
                @sprintf("%.6e", msd_short.g1[i]), @sprintf("%.6e", msd_short.g1_sem[i]),
                @sprintf("%.6e", msd_short.g2[i]), @sprintf("%.6e", msd_short.g2_sem[i]),
                @sprintf("%.6e", msd_short.g3[i]), @sprintf("%.6e", msd_short.g3_sem[i]),
                @sprintf("%.6e", msd_short.g1[i] / sqrt(msd_short.t[i])),
                isnan(alpha_short_loc[i]) ? "NaN" : @sprintf("%.5f", alpha_short_loc[i]),
            ]
            for i in eachindex(msd_short.t)
        ],
    )
    write_csv(
        joinpath(outdir, "summary_msd_entangled.csv"),
        ["t", "g1", "g1_sem", "g2", "g2_sem", "g3", "g3_sem", "g1_over_sqrt_t", "alpha_local"],
        [
            [
                @sprintf("%.5f", msd_ent.t[i]),
                @sprintf("%.6e", msd_ent.g1[i]), @sprintf("%.6e", msd_ent.g1_sem[i]),
                @sprintf("%.6e", msd_ent.g2[i]), @sprintf("%.6e", msd_ent.g2_sem[i]),
                @sprintf("%.6e", msd_ent.g3[i]), @sprintf("%.6e", msd_ent.g3_sem[i]),
                @sprintf("%.6e", msd_ent.g1[i] / sqrt(msd_ent.t[i])),
                isnan(alpha_ent_loc[i]) ? "NaN" : @sprintf("%.5f", alpha_ent_loc[i]),
            ]
            for i in eachindex(msd_ent.t)
        ],
    )

    t_th1 = parse.(Float64, th_s1["step"]) .* dt
    T_th1 = col_f64(th_s1, "thermo.temperature")
    U_th1 = col_f64(th_s1, "thermo.potential_energy") ./ N_tot_ent
    t_th2 = parse.(Float64, th_s2["step"]) .* dt
    T_th2 = col_f64(th_s2, "thermo.temperature")
    U_th2 = col_f64(th_s2, "thermo.potential_energy") ./ N_tot_ent
    write_csv(
        joinpath(outdir, "summary_checkpoint_thermo.csv"),
        ["stage", "t", "T", "U_per_N"],
        vcat(
            [[1, @sprintf("%.4f", t_th1[i]), @sprintf("%.6f", T_th1[i]), @sprintf("%.6f", U_th1[i])] for i in eachindex(t_th1)],
            [[2, @sprintf("%.4f", t_th2[i]), @sprintf("%.6f", T_th2[i]), @sprintf("%.6f", U_th2[i])] for i in eachindex(t_th2)],
        ),
    )

    b1 = div(N_ent, 2)
    b2 = N_ent + div(N_ent, 2)
    b3 = 2 * N_ent + div(N_ent, 2)
    write_csv(
        joinpath(outdir, "summary_checkpoint_frames.csv"),
        ["frame", "stage", "t", "Ree2", "Rg2", "step_msd_1", "u1_x", "u2_y", "u3_z"],
        [
            [
                k,
                k <= nf1 ? 1 : 2,
                @sprintf("%.4f", steps_ent[k] * dt),
                @sprintf("%.5f", conf_ent.ree2_t[k]),
                @sprintf("%.5f", conf_ent.rg2_t[k]),
                k < nf_tot ? @sprintf("%.6f", step_msd_1[k]) : "NaN",
                @sprintf("%.5f", ux_ent[b1, k] - ux_ent[b1, nf1]),
                @sprintf("%.5f", uy_ent[b2, k] - uy_ent[b2, nf1]),
                @sprintf("%.5f", uz_ent[b3, k] - uz_ent[b3, nf1]),
            ]
            for k in 1:nf_tot
        ],
    )

    all_ok = checks_ok && phys_ok
    write_csv(
        joinpath(outdir, "summary_metrics.csv"),
        ["key", "value"],
        [
            ["fast_mode", fast],
            ["M_short", M_short], ["N_short", N_short],
            ["M_ent", M_ent], ["N_ent", N_ent],
            ["M_semi", M_semi], ["N_semi", N_semi],
            ["T_short_mean", @sprintf("%.5f", T_short.mean)], ["T_short_sem", @sprintf("%.5f", T_short.sem)],
            ["U_short_mean", @sprintf("%.5f", U_short.mean)], ["U_short_sem", @sprintf("%.5f", U_short.sem)],
            ["P_short_mean", @sprintf("%.4f", P_short.mean)], ["P_short_sem", @sprintf("%.4f", P_short.sem)],
            ["lb_short_mean", @sprintf("%.5f", conf_short.lb_mean)], ["lb_short_sem", @sprintf("%.5f", conf_short.lb_sem)],
            ["max_lb_short", @sprintf("%.4f", conf_short.max_lb)],
            ["Ree2_short_mean", @sprintf("%.4f", conf_short.ree2_mean)], ["Ree2_short_sem", @sprintf("%.4f", conf_short.ree2_sem)],
            ["Rg2_short_mean", @sprintf("%.4f", conf_short.rg2_mean)], ["Rg2_short_sem", @sprintf("%.4f", conf_short.rg2_sem)],
            ["ratio_short_mean", @sprintf("%.4f", conf_short.ratio_mean)], ["ratio_short_sem", @sprintf("%.4f", conf_short.ratio_sem)],
            ["Cend_short_mean", @sprintf("%.4f", conf_short.c_end_mean)], ["Cend_short_sem", @sprintf("%.4f", conf_short.c_end_sem)],
            ["alpha_short_rouse", @sprintf("%.4f", fit_short_rouse.alpha)], ["alpha_short_rouse_err", @sprintf("%.4f", fit_short_rouse.err)],
            ["alpha_short_diff", @sprintf("%.4f", fit_short_diff.alpha)], ["alpha_short_diff_err", @sprintf("%.4f", fit_short_diff.err)],
            ["alpha_short_g3", @sprintf("%.4f", fit_short_g3.alpha)],
            ["D_cm_short", @sprintf("%.6f", D_cm_short)], ["D_cm_short_sem", @sprintf("%.6f", D_cm_short_sem)],
            ["T_ent_s1_mean", @sprintf("%.5f", T_s1.mean)], ["T_ent_s1_sem", @sprintf("%.5f", T_s1.sem)],
            ["T_ent_s2_mean", @sprintf("%.5f", T_s2.mean)], ["T_ent_s2_sem", @sprintf("%.5f", T_s2.sem)],
            ["U_ent_s1_mean", @sprintf("%.5f", U_s1.mean)], ["U_ent_s1_sem", @sprintf("%.5f", U_s1.sem)],
            ["U_ent_s2_mean", @sprintf("%.5f", U_s2.mean)], ["U_ent_s2_sem", @sprintf("%.5f", U_s2.sem)],
            ["P_ent_s1_mean", @sprintf("%.4f", P_s1.mean)], ["P_ent_s2_mean", @sprintf("%.4f", P_s2.mean)],
            ["lb_ent_mean", @sprintf("%.5f", conf_ent.lb_mean)], ["lb_ent_sem", @sprintf("%.5f", conf_ent.lb_sem)],
            ["max_lb_ent", @sprintf("%.4f", conf_ent.max_lb)],
            ["Ree2_ent_mean", @sprintf("%.3f", conf_ent.ree2_mean)], ["Ree2_ent_sem", @sprintf("%.3f", conf_ent.ree2_sem)],
            ["Ree2_s1_mean", @sprintf("%.3f", conf_s1.ree2_mean)], ["Ree2_s1_sem", @sprintf("%.3f", conf_s1.ree2_sem)],
            ["Ree2_s2_mean", @sprintf("%.3f", conf_s2.ree2_mean)], ["Ree2_s2_sem", @sprintf("%.3f", conf_s2.ree2_sem)],
            ["Rg2_ent_mean", @sprintf("%.3f", conf_ent.rg2_mean)], ["Rg2_ent_sem", @sprintf("%.3f", conf_ent.rg2_sem)],
            ["ratio_ent_mean", @sprintf("%.4f", conf_ent.ratio_mean)], ["ratio_ent_sem", @sprintf("%.4f", conf_ent.ratio_sem)],
            ["Cinf_ent_mean", @sprintf("%.4f", conf_ent.cinf_mean)], ["Cinf_ent_sem", @sprintf("%.4f", conf_ent.cinf_sem)],
            ["Cinf_frc_meas", @sprintf("%.4f", Cinf_frc_meas)],
            ["Cend_ent_mean", @sprintf("%.4f", conf_ent.c_end_mean)], ["Cend_ent_sem", @sprintf("%.4f", conf_ent.c_end_sem)],
            ["L_ent", @sprintf("%.4f", tr_s1.L)], ["L_over_Ree", @sprintf("%.4f", L_over_Ree)],
            ["alpha_ent_rouse", @sprintf("%.4f", fit_ent_rouse.alpha)], ["alpha_ent_rouse_err", @sprintf("%.4f", fit_ent_rouse.err)],
            ["alpha_ent_subrouse", @sprintf("%.4f", fit_ent_subrouse.alpha)], ["alpha_ent_subrouse_err", @sprintf("%.4f", fit_ent_subrouse.err)],
            ["alpha_min_loc", @sprintf("%.4f", alpha_min_loc)], ["t_min_alpha", @sprintf("%.1f", t_min_alpha)],
            ["peak_norm", @sprintf("%.4f", peak_norm)], ["downturn_ratio", @sprintf("%.4f", downturn_ratio)],
            ["t_ckpt", @sprintf("%.2f", t_ckpt)],
            ["disk_dr", @sprintf("%.3e", disk_dr)], ["disk_dv", @sprintf("%.3e", disk_dv)], ["disk_du", @sprintf("%.3e", disk_du)],
            ["live_dU", @sprintf("%.3e", live_dU)], ["live_dT", @sprintf("%.3e", live_dT)],
            ["boundary_kink_z", @sprintf("%.3f", boundary_kink_z)],
            ["msd_boundary", @sprintf("%.5f", msd_boundary)], ["msd_int_mean", @sprintf("%.5f", msd_int_mean)],
            ["dT_stage_z", @sprintf("%.3f", dT_stage_z)], ["dU_stage_z", @sprintf("%.3f", dU_stage_z)],
            ["dlb_stage_z", @sprintf("%.3f", dlb_stage_z)], ["dRee_stage_z", @sprintf("%.3f", dRee_stage_z)],
            ["checks_passed", checks_ok], ["phys_passed", phys_ok], ["all_checks_passed", all_ok],
        ],
    )

    println("\n" * "="^78)
    @printf("Software/checkpoint checks : %d/%d OK\n", n_checks_pass, n_checks)
    @printf("Physical validation        : %d/%d PASS\n", n_phys_pass, n_phys)
    println(all_ok ? "RESULT: T12 software checks and physical validation passed." :
                     "RESULT: T12 had one or more failed checks — inspect output above.")
    println("="^78)
    all_ok || exit(1)
end

main()
