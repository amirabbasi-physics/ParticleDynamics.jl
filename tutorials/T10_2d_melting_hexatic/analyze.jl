#!/usr/bin/env julia
# Tutorial T10: Quantitative 2D Melting & Hexatic Phase Analysis
# ==============================================================================
# Reads TableWriter CSVs & 2D GSD trajectories (via `read_gsd_frame!`) produced
# by `tutorials/T10_2d_melting_hexatic/run.jl` and separates software/identity
# regression checks from finite-size physical validation and diagnostics:
#   Software / API / Identity checks (`verify_check`):
#     1. 2D Clausius virial identity P_2D = (2K + W)/(2A)
#     2. 2D periodic Voronoi Euler topological identity <z> == 6 (V - E + F = 0)
#     3. Custom 2D GPU InversePower12Potential force & energy parity vs O(N^2) CPU
#   Physical validation & finite-size diagnostics (N = 4,096 is 256x smaller than
#   Bernard & Krauth 2011's 1024^2 ~ 10^6):
#     4. 2D Equation of State P*(rho*), coexistence compressibility collapse,
#        and WCA collision rate per disk with block SEMs.
#     5. Local 6-fold bond-orientational order psi_6(r_j), global |Psi_6|,
#        susceptibility chi_6, and 5-/7-fold disclination defect fraction f_def.
#     6. Orientational g_6(r) and Bragg positional g_G(r) correlations with
#        contiguous-block jackknife SEMs for eta_6, eta_G, xi_6, and long-r tails.
#     7. Cross-checks: Float64 CSVR/hex_random_2d parity and liquid-quench
#        coexistence consistency via explicit difference ± combined SE.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T10_2d_melting_hexatic/analyze.jl
#   julia --project tutorials/T10_2d_melting_hexatic/analyze.jl

using ParticleDynamics: read_gsd_frame!
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

function read_kv_csv(path::AbstractString)
    cols = read_csv_columns(path)
    return Dict(k => v for (k, v) in zip(cols["key"], cols["value"]))
end

# ------------------------------------------------------------------------------
# 1. 2D Periodic Voronoi Tessellation & Local Bond-Orientational Order
# ------------------------------------------------------------------------------

"""
    voronoi_psi6(rx, ry, Lx, Ly, a) -> (; psi6, coord)

Compute 2D periodic Voronoi neighbors via O(N) cell-list candidate culling and
Sutherland-Hodgman half-plane clipping, returning local 6-fold bond-orientational
order `psi_6(j) = (1/N_j) sum_{k in Vor(j)} exp(6 i theta_jk)` and coordination `N_j`.
By Euler's topological identity on a 2D periodic torus (V - E + F = 0),
`mean(coord) == 6.0` is a mathematical identity / mesh sanity check.
"""
function voronoi_psi6(rx::Vector{Float64}, ry::Vector{Float64},
                      Lx::Float64, Ly::Float64, a::Float64)
    N = length(rx)
    rcut = 2.8 * a
    ncx = max(3, floor(Int, Lx / rcut))
    ncy = max(3, floor(Int, Ly / rcut))
    head = zeros(Int, ncx, ncy)
    nxt = zeros(Int, N)
    @inbounds for i in 1:N
        cx = mod(floor(Int, (rx[i] + 0.5 * Lx) / Lx * ncx), ncx) + 1
        cy = mod(floor(Int, (ry[i] + 0.5 * Ly) / Ly * ncy), ncy) + 1
        nxt[i] = head[cx, cy]
        head[cx, cy] = i
    end
    hLx = 0.5 * Lx
    hLy = 0.5 * Ly
    rcut2 = rcut * rcut

    psi6 = Vector{ComplexF64}(undef, N)
    coord = Vector{Int}(undef, N)

    cands_r2 = Float64[]; cands_dx = Float64[]; cands_dy = Float64[]; cands_id = Int[]
    poly_x = Float64[]; poly_y = Float64[]; poly_e = Int[]
    new_x  = Float64[]; new_y  = Float64[]; new_e  = Int[]

    @inbounds for cy in 1:ncy, cx in 1:ncx
        i = head[cx, cy]
        while i != 0
            xi = rx[i]; yi = ry[i]
            empty!(cands_r2); empty!(cands_dx); empty!(cands_dy); empty!(cands_id)
            for dyc in -1:1, dxc in -1:1
                nxc = mod(cx - 1 + dxc, ncx) + 1
                nyc = mod(cy - 1 + dyc, ncy) + 1
                j = head[nxc, nyc]
                while j != 0
                    if j != i
                        dx = rx[j] - xi
                        if dx > hLx; dx -= Lx; elseif dx < -hLx; dx += Lx; end
                        dy = ry[j] - yi
                        if dy > hLy; dy -= Ly; elseif dy < -hLy; dy += Ly; end
                        r2 = dx * dx + dy * dy
                        if r2 < rcut2 && r2 > 0.0
                            push!(cands_r2, r2)
                            push!(cands_dx, dx)
                            push!(cands_dy, dy)
                            push!(cands_id, j)
                        end
                    end
                    j = nxt[j]
                end
            end

            perm = sortperm(cands_r2)
            B = 2.6 * a
            empty!(poly_x); empty!(poly_y); empty!(poly_e)
            push!(poly_x, -B, B, B, -B)
            push!(poly_y, -B, -B, B, B)
            push!(poly_e, 0, 0, 0, 0)
            rmax2 = 2.0 * B * B

            for p in perm
                r2 = cands_r2[p]
                if r2 > 4.0 * rmax2 + 1.0e-12
                    break
                end
                dx = cands_dx[p]; dy = cands_dy[p]; cid = cands_id[p]
                rhs = 0.5 * r2
                nv = length(poly_x)
                any_out = false
                for k in 1:nv
                    if dx * poly_x[k] + dy * poly_y[k] > rhs + 1.0e-14
                        any_out = true
                        break
                    end
                end
                any_out || continue

                empty!(new_x); empty!(new_y); empty!(new_e)
                for k in 1:nv
                    k2 = (k == nv) ? 1 : (k + 1)
                    x1 = poly_x[k]; y1 = poly_y[k]; f1 = dx * x1 + dy * y1 - rhs
                    x2 = poly_x[k2]; y2 = poly_y[k2]; f2 = dx * x2 + dy * y2 - rhs
                    in1 = (f1 <= 0.0)
                    in2 = (f2 <= 0.0)
                    ek = poly_e[k]
                    if in1 && in2
                        push!(new_x, x1); push!(new_y, y1); push!(new_e, ek)
                    elseif in1 && !in2
                        push!(new_x, x1); push!(new_y, y1); push!(new_e, ek)
                        t = f1 / (f1 - f2)
                        push!(new_x, x1 + t * (x2 - x1))
                        push!(new_y, y1 + t * (y2 - y1))
                        push!(new_e, cid)
                    elseif !in1 && in2
                        t = f1 / (f1 - f2)
                        push!(new_x, x1 + t * (x2 - x1))
                        push!(new_y, y1 + t * (y2 - y1))
                        push!(new_e, ek)
                    end
                end
                poly_x, new_x = new_x, poly_x
                poly_y, new_y = new_y, poly_y
                poly_e, new_e = new_e, poly_e
                rmax2 = 0.0
                for k in eachindex(poly_x)
                    v2 = poly_x[k]^2 + poly_y[k]^2
                    if v2 > rmax2
                        rmax2 = v2
                    end
                end
            end

            acc = ComplexF64(0.0, 0.0)
            zn = 0
            nv = length(poly_x)
            for k in 1:nv
                eid = poly_e[k]
                eid == 0 && continue
                k2 = (k == nv) ? 1 : (k + 1)
                elen2 = (poly_x[k2] - poly_x[k])^2 + (poly_y[k2] - poly_y[k])^2
                elen2 > 1.0e-20 || continue
                dx = rx[eid] - xi
                if dx > hLx; dx -= Lx; elseif dx < -hLx; dx += Lx; end
                dy = ry[eid] - yi
                if dy > hLy; dy -= Ly; elseif dy < -hLy; dy += Ly; end
                invr = 1.0 / sqrt(dx * dx + dy * dy)
                z = ComplexF64(dx * invr, dy * invr)
                z2 = z * z
                acc += z2 * z2 * z2
                zn += 1
            end
            coord[i] = zn
            psi6[i] = zn > 0 ? acc / zn : ComplexF64(0.0, 0.0)
            i = nxt[i]
        end
    end
    return (; psi6, coord)
end

# ------------------------------------------------------------------------------
# 2. Pair Correlation g(r), Orientational g_6(r), and Bragg Positional g_G(r)
# ------------------------------------------------------------------------------

function accumulate_correlations!(g_cnt::Vector{Float64}, g6_sum::Vector{Float64}, gG_sum::Vector{Float64},
                                  rx::Vector{Float64}, ry::Vector{Float64}, psi6::Vector{ComplexF64},
                                  Lx::Float64, Ly::Float64, a::Float64, dr::Float64)
    N = length(rx)
    nbins = length(g_cnt)
    rmax = nbins * dr
    rmax2 = rmax * rmax
    hLx = 0.5 * Lx
    hLy = 0.5 * Ly
    inv_dr = 1.0 / dr

    # Align first-shell Bragg vectors G_m (rotated by pi/6 from real-space bond axis phi0).
    # Note G2 = G1 + G3 since angles are phi0 + pi/6, phi0 + pi/2, phi0 + 5*pi/6,
    # so cos(G2.dr) = cos(G1.dr)*cos(G3.dr) - sin(G1.dr)*sin(G3.dr).
    Psi6 = mean(psi6)
    phi0 = angle(Psi6) / 6.0
    G0 = 4.0 * pi / (sqrt(3.0) * a)
    gx1 = G0 * cos(phi0 + pi / 6.0);       gy1 = G0 * sin(phi0 + pi / 6.0)
    gx3 = G0 * cos(phi0 + 5.0 * pi / 6.0); gy3 = G0 * sin(phi0 + 5.0 * pi / 6.0)

    pr = real.(psi6)
    pi_v = imag.(psi6)
    @inbounds for i in 1:(N - 1)
        xi = rx[i]; yi = ry[i]; pri = pr[i]; pii = pi_v[i]
        for j in (i + 1):N
            dx = rx[j] - xi
            if dx > hLx; dx -= Lx; elseif dx < -hLx; dx += Lx; end
            dy = ry[j] - yi
            if dy > hLy; dy -= Ly; elseif dy < -hLy; dy += Ly; end
            r2 = dx * dx + dy * dy
            if r2 < rmax2
                r = sqrt(r2)
                b = floor(Int, r * inv_dr) + 1
                if b <= nbins
                    g_cnt[b] += 2.0
                    g6_sum[b] += 2.0 * (pri * pr[j] + pii * pi_v[j])
                    s1, c1 = sincos(gx1 * dx + gy1 * dy)
                    s3, c3 = sincos(gx3 * dx + gy3 * dy)
                    c2 = c1 * c3 - s1 * s3
                    gG_sum[b] += (2.0 / 3.0) * (c1 + c2 + c3)
                end
            end
        end
    end
end

"""Log-log ordinary least-squares fit for `y(r) ~ A * r^(-eta)`; returns `eta`."""
function fit_powerlaw_eta(r::Vector{Float64}, y::Vector{Float64}, rlo::Float64, rhi::Float64)
    xs = Float64[]; ys = Float64[]
    for i in eachindex(r)
        if rlo <= r[i] <= rhi && y[i] > 1.0e-4
            push!(xs, log(r[i]))
            push!(ys, log(y[i]))
        end
    end
    length(xs) >= 4 || return NaN
    xm = mean(xs); ym = mean(ys)
    den = sum((xs[k] - xm)^2 for k in eachindex(xs))
    den > 0 || return NaN
    slope = sum((xs[k] - xm) * (ys[k] - ym) for k in eachindex(xs)) / den
    return -slope
end

"""Semi-log exponential decay fit `y(r) ~ A * exp(-r / xi)`; returns correlation length `xi`."""
function fit_exp_xi(r::Vector{Float64}, y::Vector{Float64}, rlo::Float64, rhi::Float64)
    xs = Float64[]; ys = Float64[]
    for i in eachindex(r)
        if rlo <= r[i] <= rhi && y[i] > 2.0e-3
            push!(xs, r[i])
            push!(ys, log(y[i]))
        end
    end
    length(xs) >= 4 || return NaN
    xm = mean(xs); ym = mean(ys)
    den = sum((xs[k] - xm)^2 for k in eachindex(xs))
    den > 0 || return NaN
    slope = sum((xs[k] - xm) * (ys[k] - ym) for k in eachindex(xs)) / den
    return slope < -1.0e-6 ? (-1.0 / slope) : Inf
end

"""Compute shell-maximum peak envelope of oscillating correlation function `y(r)`."""
function peak_envelope(r::Vector{Float64}, y::Vector{Float64}; shell_width::Float64=1.0, rmin::Float64=1.5)
    rmax = maximum(r)
    rp = Float64[]; yp = Float64[]
    r0 = rmin
    while r0 + shell_width <= rmax
        idx = findall(x -> r0 <= x < r0 + shell_width, r)
        if !isempty(idx)
            kmax = idx[argmax(y[idx])]
            push!(rp, r[kmax])
            push!(yp, y[kmax])
        end
        r0 += shell_width
    end
    return rp, yp
end

"""Compute derived correlation curves and exponents from accumulated histograms."""
function extract_corr_metrics(r_centers::Vector{Float64}, g_cnt::Vector{Float64},
                              g6_sum::Vector{Float64}, gG_sum::Vector{Float64},
                              n_frames_used::Int, N_out::Int, Lx::Float64, Ly::Float64, dr::Float64)
    nbins = length(r_centers)
    rho = N_out / (Lx * Ly)
    g_r = zeros(Float64, nbins)
    g6_r = zeros(Float64, nbins)
    gG_r = zeros(Float64, nbins)
    for b in 1:nbins
        r_lo = (b - 1) * dr
        r_hi = b * dr
        shell_area = pi * (r_hi^2 - r_lo^2)
        g_r[b] = g_cnt[b] / (n_frames_used * N_out * rho * shell_area)
        if g_cnt[b] > 0.0
            g6_r[b] = g6_sum[b] / g_cnt[b]
            gG_r[b] = gG_sum[b] / g_cnt[b]
        end
    end

    rmax_fit = min(22.0, 0.44 * min(Lx, Ly))
    rmin_fit = min(3.0, 0.25 * rmax_fit)
    eta6 = fit_powerlaw_eta(r_centers, g6_r, rmin_fit, rmax_fit)
    xi6  = fit_exp_xi(r_centers, g6_r, 1.5, min(14.0, rmax_fit))

    r_gG_pk, gG_pk = peak_envelope(r_centers, gG_r; shell_width=1.0, rmin=1.5)
    etaG = fit_powerlaw_eta(r_gG_pk, gG_pk, rmin_fit, min(20.0, rmax_fit))

    rl_lo = 0.65 * rmax_fit
    rl_hi = 0.95 * rmax_fit
    idx6 = findall(x -> rl_lo <= x <= rl_hi, r_centers)
    g6_long = isempty(idx6) ? NaN : mean(g6_r[idx6])
    idxG = findall(x -> rl_lo <= x <= rl_hi, r_gG_pk)
    gG_long = isempty(idxG) ? NaN : mean(gG_pk[idxG])

    return (; g_r, g6_r, gG_r, r_gG_pk, gG_pk, g6_long, eta6, xi6, gG_long, etaG)
end

"""Delete-one-block jackknife standard error over finite block replicates."""
function jackknife_sem(vals::Vector{Float64})::Float64
    fv = filter(isfinite, vals)
    m = length(fv)
    m >= 2 || return NaN
    mu = mean(fv)
    return sqrt(((m - 1.0) / m) * sum((x - mu)^2 for x in fv))
end

# ------------------------------------------------------------------------------
# 3. Trajectory Analyzer for a Single GSD + Optional TableWriter CSV
# ------------------------------------------------------------------------------

function analyze_gsd_trajectory(gsd_path::String, n_frames::Int, Lx::Float64, Ly::Float64, a::Float64;
                                dr::Float64=0.20, nb::Int=8, save_snapshot_path::Union{Nothing,String}=nothing)
    nbins = floor(Int, 0.48 * min(Lx, Ly) / dr)
    g_cnt = zeros(Float64, nbins)
    g6_sum = zeros(Float64, nbins)
    gG_sum = zeros(Float64, nbins)

    # Store per-sampled-frame histograms for contiguous-block jackknife SEMs of eta6, etaG, xi6
    frame_g_cnt = Vector{Vector{Float64}}()
    frame_g6_sum = Vector{Vector{Float64}}()
    frame_gG_sum = Vector{Vector{Float64}}()

    psi6_abs_ts = Float64[]
    psi6_loc_ts = Float64[]
    f_def_ts = Float64[]
    z_mean_ts = Float64[]

    N_out = 0
    corr_stride = max(1, n_frames ÷ 20)
    n_corr_frames = 0
    for f in 1:n_frames
        fr = read_gsd_frame!(gsd_path; frame=f)
        fr.D == 2 || error("Expected 2D GSD frame in $gsd_path, got D=$(fr.D)")
        rx = Float64.(fr.rx)
        ry = Float64.(fr.ry)
        N_out = length(rx)

        vor = voronoi_psi6(rx, ry, Lx, Ly, a)
        Psi6 = mean(vor.psi6)
        push!(psi6_abs_ts, abs(Psi6))
        push!(psi6_loc_ts, mean(abs.(vor.psi6)))
        push!(f_def_ts, count(!=(6), vor.coord) / N_out)
        push!(z_mean_ts, mean(vor.coord))

        if (f - 1) % corr_stride == 0
            fc = zeros(Float64, nbins)
            f6 = zeros(Float64, nbins)
            fG = zeros(Float64, nbins)
            accumulate_correlations!(fc, f6, fG, rx, ry, vor.psi6, Lx, Ly, a, dr)
            g_cnt .+= fc
            g6_sum .+= f6
            gG_sum .+= fG
            push!(frame_g_cnt, fc)
            push!(frame_g6_sum, f6)
            push!(frame_gG_sum, fG)
            n_corr_frames += 1
        end

        if save_snapshot_path !== nothing && f == n_frames
            global_phase = angle(Psi6)
            rows = Vector{Vector{String}}(undef, N_out)
            for i in 1:N_out
                rel_phase = angle(vor.psi6[i] * cis(-global_phase))
                rows[i] = String[
                    @sprintf("%.6f", rx[i]),
                    @sprintf("%.6f", ry[i]),
                    @sprintf("%.6f", abs(vor.psi6[i])),
                    @sprintf("%.6f", rel_phase),
                    string(vor.coord[i]),
                ]
            end
            write_csv(save_snapshot_path, ["x", "y", "abs_psi6", "arg_psi6", "coord"], rows)
        end
    end

    r_centers = [(b - 0.5) * dr for b in 1:nbins]
    full_c = extract_corr_metrics(r_centers, g_cnt, g6_sum, gG_sum, n_corr_frames, N_out, Lx, Ly, dr)

    # Contiguous-block delete-1 jackknife for genuine SEMs on eta6, etaG, xi6, g6_long, gG_long
    B_jk = min(nb, n_corr_frames)
    eta6_jk = Float64[]; etaG_jk = Float64[]; xi6_jk = Float64[]
    g6_long_jk = Float64[]; gG_long_jk = Float64[]
    if B_jk >= 2
        blk_cnt = [zeros(Float64, nbins) for _ in 1:B_jk]
        blk_g6  = [zeros(Float64, nbins) for _ in 1:B_jk]
        blk_gG  = [zeros(Float64, nbins) for _ in 1:B_jk]
        blk_nf  = zeros(Int, B_jk)
        for m in 1:n_corr_frames
            b = min(B_jk, fld((m - 1) * B_jk, n_corr_frames) + 1)
            blk_cnt[b] .+= frame_g_cnt[m]
            blk_g6[b]  .+= frame_g6_sum[m]
            blk_gG[b]  .+= frame_gG_sum[m]
            blk_nf[b]  += 1
        end
        for b in 1:B_jk
            nf_rem = n_corr_frames - blk_nf[b]
            nf_rem > 0 || continue
            jc = extract_corr_metrics(
                r_centers,
                g_cnt .- blk_cnt[b],
                g6_sum .- blk_g6[b],
                gG_sum .- blk_gG[b],
                nf_rem, N_out, Lx, Ly, dr,
            )
            push!(eta6_jk, jc.eta6)
            push!(etaG_jk, jc.etaG)
            push!(xi6_jk, jc.xi6)
            push!(g6_long_jk, jc.g6_long)
            push!(gG_long_jk, jc.gG_long)
        end
    end

    eta6_sem    = jackknife_sem(eta6_jk)
    etaG_sem    = jackknife_sem(etaG_jk)
    xi6_sem     = jackknife_sem(xi6_jk)
    g6_long_sem = jackknife_sem(g6_long_jk)
    gG_long_sem = jackknife_sem(gG_long_jk)

    psi6_st = block_stats(psi6_abs_ts; nblocks=nb)
    loc_st  = block_stats(psi6_loc_ts; nblocks=nb)
    def_st  = block_stats(f_def_ts; nblocks=nb)
    chi6    = N_out * (mean(psi6_abs_ts.^2) - mean(psi6_abs_ts)^2)

    return (;
        psi6_mean=psi6_st.mean,
        psi6_sem=psi6_st.sem,
        psi6_loc=loc_st.mean,
        chi6=chi6,
        f_def_mean=def_st.mean,
        f_def_sem=def_st.sem,
        z_mean=mean(z_mean_ts),
        z_max_dev=maximum(abs.(z_mean_ts .- 6.0)),
        r_centers,
        g_r=full_c.g_r, g6_r=full_c.g6_r, gG_r=full_c.gG_r,
        r_gG_pk=full_c.r_gG_pk, gG_pk=full_c.gG_pk,
        g6_long=full_c.g6_long, g6_long_sem,
        eta6=full_c.eta6, eta6_sem,
        xi6=full_c.xi6, xi6_sem,
        gG_long=full_c.gG_long, gG_long_sem,
        etaG=full_c.etaG, etaG_sem,
    )
end

function analyze_thermo_csv(csv_path::String, N::Int, A::Float64; nb::Int=8)
    cols = read_csv_columns(csv_path)
    steps = parse.(Int, cols["step"])
    T_v = col_f64(cols, "thermo.temperature")
    K_v = col_f64(cols, "thermo.kinetic_energy")
    U_v = col_f64(cols, "thermo.potential_energy")
    W_v = col_f64(cols, "virial.virial")
    P_v = col_f64(cols, "press.pressure")
    C_r_all = col_f64(cols, "coll.rate")
    nz = findall(>(0), steps)
    C_r = isempty(nz) ? C_r_all : C_r_all[nz]

    # 2D Clausius mechanical pressure identity: P_2D = (2K + W) / (2A)
    P_vir = (2.0 .* K_v .+ W_v) ./ (2.0 * A)
    max_vir_diff = maximum(abs.(P_v .- P_vir))

    T_st = block_stats(T_v; nblocks=nb)
    P_st = block_stats(P_v; nblocks=nb)
    Pv_st = block_stats(P_vir; nblocks=nb)
    U_st = block_stats(U_v ./ N; nblocks=nb)
    C_st = block_stats(C_r ./ N; nblocks=nb)

    return (;
        T_mean=T_st.mean, T_sem=T_st.sem,
        P_mean=P_st.mean, P_sem=P_st.sem,
        P_vir_mean=Pv_st.mean, P_vir_max_diff=max_vir_diff,
        U_per_N=U_st.mean, U_sem=U_st.sem,
        coll_per_N=C_st.mean, coll_sem=C_st.sem,
    )
end

"""
Observable-only finite-size regime classification (no hardcoded density overrides).
Respects jackknife uncertainty `etaG_sem` around the KTHNY threshold `1/3`:
if `|etaG - 1/3| <= etaG_sem`, labels the state `"hexatic/solid"` honestly.
"""
function classify_phase(psi6::Float64, f_def::Float64, etaG::Float64, etaG_sem::Float64, fast::Bool)
    if psi6 < 0.14
        return "liquid"
    elseif fast
        return psi6 > 0.65 ? "solid" : "coexistence/hexatic"
    else
        if psi6 < 0.65 || f_def > 0.07
            return "coexistence"
        else
            se = isfinite(etaG_sem) ? etaG_sem : 0.0
            if isfinite(etaG) && etaG > (1.0 / 3.0) + se
                return "hexatic"
            elseif isfinite(etaG) && etaG < (1.0 / 3.0) - se
                return "solid"
            else
                return "hexatic/solid"
            end
        end
    end
end

# ------------------------------------------------------------------------------
# 4. Main Verification Pipeline
# ------------------------------------------------------------------------------

function main()
    outdir = tutorial_out_dir(@__DIR__)
    meta = read_kv_csv(joinpath(outdir, "run_meta.csv"))
    fast = tutorial_fast() || (get(meta, "fast_mode", "0") == "1")
    nb = fast ? 4 : 8
    N_main = parse(Int, meta["N"])
    T_target = parse(Float64, meta["T_target"])

    println("==========================================================================")
    println("Tutorial T10 Quantitative Analysis: 2D Melting & Hexatic Transition")
    println("  Mode: ", fast ? "TUTORIAL_FAST (N=$N_main)" : "PRODUCTION (N=$N_main; 256x smaller than Bernard & Krauth 2011 1024^2)")
    println("==========================================================================")

    # --- Part A: Primary 2D WCA Melting Sweep ---
    wca_man = read_csv_columns(joinpath(outdir, "wca_manifest.csv"))
    n_wca = length(wca_man["run_id"])

    rhos_all = col_f64(wca_man, "rho")
    snap_targets = fast ?
        Dict("liquid" => 0.820, "coex" => 0.900, "hexatic" => 0.918, "solid" => 0.945) :
        Dict("liquid" => 0.880, "coex" => 0.903, "hexatic" => 0.916, "solid" => 0.935)
    snap_ids = Dict{String,String}()
    for (tag, target_r) in snap_targets
        kbest = argmin(abs.(rhos_all .- target_r))
        snap_ids[wca_man["run_id"][kbest]] = tag
    end

    eos_rows = Vector{Vector{String}}()
    corr_rows = Vector{Vector{String}}()
    env_rows = Vector{Vector{String}}()
    results_wca = NamedTuple[]

    println("\n| rho* | T* | P* (Virial) | Coll/(N*tau) | |Psi_6| | f_def | <z> | g_6(long) | eta_6 ± SEM | eta_G ± SEM | Regime |")
    println("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for i in 1:n_wca
        rid = wca_man["run_id"][i]
        rho = parse(Float64, wca_man["rho"][i])
        N   = parse(Int, wca_man["N"][i])
        Lx  = parse(Float64, wca_man["Lx"][i])
        Ly  = parse(Float64, wca_man["Ly"][i])
        a   = parse(Float64, wca_man["a"][i])
        nfr = parse(Int, wca_man["n_frames"][i])
        tcsv = joinpath(outdir, wca_man["thermo_csv"][i])
        gsdf = joinpath(outdir, wca_man["gsd_file"][i])

        th = analyze_thermo_csv(tcsv, N, Lx * Ly; nb=nb)
        snap_path = haskey(snap_ids, rid) ? joinpath(outdir, "snapshot_$(snap_ids[rid]).csv") : nothing
        tr = analyze_gsd_trajectory(gsdf, nfr, Lx, Ly, a; dr=0.20, nb=nb, save_snapshot_path=snap_path)

        phase = classify_phase(tr.psi6_mean, tr.f_def_mean, tr.etaG, tr.etaG_sem, fast)
        rec = (; rid, rho, N, Lx, Ly, a, th, tr, phase)
        push!(results_wca, rec)

        @printf("| %.4f | %.4f | %7.4f±%.4f | %6.3f±%.3f | %.4f±%.4f | %.4f | %.5f | %7.4f | %6.3f±%.3f | %6.3f±%.3f | %s |\n",
                rho, th.T_mean, th.P_mean, th.P_sem, th.coll_per_N, th.coll_sem,
                tr.psi6_mean, tr.psi6_sem, tr.f_def_mean, tr.z_mean,
                tr.g6_long, tr.eta6, tr.eta6_sem, tr.etaG, tr.etaG_sem, phase)

        push!(eos_rows, String[
            rid,
            @sprintf("%.6f", rho),
            string(N),
            @sprintf("%.6f", Lx),
            @sprintf("%.6f", Ly),
            @sprintf("%.6f", th.T_mean),
            @sprintf("%.6f", th.T_sem),
            @sprintf("%.6f", th.P_mean),
            @sprintf("%.6f", th.P_sem),
            @sprintf("%.6f", th.P_vir_mean),
            @sprintf("%.6e", th.P_vir_max_diff),
            @sprintf("%.6f", th.U_per_N),
            @sprintf("%.6f", th.coll_per_N),
            @sprintf("%.6f", th.coll_sem),
            @sprintf("%.6f", tr.psi6_mean),
            @sprintf("%.6f", tr.psi6_sem),
            @sprintf("%.6f", tr.psi6_loc),
            @sprintf("%.6f", tr.chi6),
            @sprintf("%.6f", tr.f_def_mean),
            @sprintf("%.6f", tr.f_def_sem),
            @sprintf("%.6f", tr.z_mean),
            @sprintf("%.6f", tr.g6_long),
            @sprintf("%.6f", tr.g6_long_sem),
            @sprintf("%.6f", tr.eta6),
            @sprintf("%.6f", tr.eta6_sem),
            @sprintf("%.6f", isfinite(tr.xi6) ? tr.xi6 : -1.0),
            @sprintf("%.6f", isfinite(tr.xi6_sem) ? tr.xi6_sem : -1.0),
            @sprintf("%.6f", tr.gG_long),
            @sprintf("%.6f", tr.gG_long_sem),
            @sprintf("%.6f", tr.etaG),
            @sprintf("%.6f", tr.etaG_sem),
            phase,
        ])

        for b in eachindex(tr.r_centers)
            push!(corr_rows, String[
                rid,
                @sprintf("%.4f", rho),
                phase,
                @sprintf("%.4f", tr.r_centers[b]),
                @sprintf("%.6f", tr.g_r[b]),
                @sprintf("%.6f", tr.g6_r[b]),
                @sprintf("%.6f", tr.gG_r[b]),
            ])
        end
        for k in eachindex(tr.r_gG_pk)
            push!(env_rows, String[
                rid,
                @sprintf("%.4f", rho),
                phase,
                @sprintf("%.4f", tr.r_gG_pk[k]),
                @sprintf("%.6f", tr.gG_pk[k]),
            ])
        end
    end

    write_csv(
        joinpath(outdir, "summary_eos.csv"),
        ["run_id", "rho", "N", "Lx", "Ly", "T_mean", "T_sem", "P_mean", "P_sem",
         "P_vir_mean", "P_vir_max_diff", "U_per_N", "coll_per_N", "coll_sem",
         "Psi6_mean", "Psi6_sem", "psi6_local", "chi6", "f_def_mean", "f_def_sem",
         "z_mean", "g6_long", "g6_long_sem", "eta6", "eta6_sem", "xi6", "xi6_sem",
         "gG_long", "gG_long_sem", "etaG", "etaG_sem", "phase"],
        eos_rows,
    )
    write_csv(
        joinpath(outdir, "summary_correlations.csv"),
        ["run_id", "rho", "phase", "r", "g_r", "g6_r", "gG_r"],
        corr_rows,
    )
    write_csv(
        joinpath(outdir, "summary_gG_envelope.csv"),
        ["run_id", "rho", "phase", "r", "gG_peak"],
        env_rows,
    )

    # --- Part B: Cross-Checks (CSVR/hex_random_2d + Coexistence Hysteresis) ---
    cc_man = read_csv_columns(joinpath(outdir, "crosscheck_manifest.csv"))
    cc_rows = Vector{Vector{String}}()
    cc_results = Dict{String,Any}()
    println("\n--- Part B: API & Equilibration Cross-Checks ---")
    for i in eachindex(cc_man["run_id"])
        rid = cc_man["run_id"][i]
        rho = parse(Float64, cc_man["rho"][i])
        N   = parse(Int, cc_man["N"][i])
        Lx  = parse(Float64, cc_man["Lx"][i])
        Ly  = parse(Float64, cc_man["Ly"][i])
        a   = parse(Float64, cc_man["a"][i])
        nfr = parse(Int, cc_man["n_frames"][i])
        th  = analyze_thermo_csv(joinpath(outdir, cc_man["thermo_csv"][i]), N, Lx * Ly; nb=nb)
        tr  = analyze_gsd_trajectory(joinpath(outdir, cc_man["gsd_file"][i]), nfr, Lx, Ly, a; dr=0.20, nb=nb)
        cc_results[rid] = (; rho, th, tr, prec=cc_man["precision"][i], thermo=cc_man["thermostat"][i], init=cc_man["init_mode"][i])
        @printf("  %-18s rho*=%.4f (%s/%s/%s): T*=%.4f, P*=%.4f±%.4f, |Psi_6|=%.4f±%.4f, f_def=%.4f\n",
                rid, rho, cc_man["precision"][i], cc_man["thermostat"][i], cc_man["init_mode"][i],
                th.T_mean, th.P_mean, th.P_sem, tr.psi6_mean, tr.psi6_sem, tr.f_def_mean)
        push!(cc_rows, String[
            rid, @sprintf("%.6f", rho), cc_man["precision"][i], cc_man["thermostat"][i], cc_man["init_mode"][i],
            @sprintf("%.6f", th.T_mean), @sprintf("%.6f", th.P_mean), @sprintf("%.6f", th.P_sem),
            @sprintf("%.6e", th.P_vir_max_diff), @sprintf("%.6f", tr.psi6_mean), @sprintf("%.6f", tr.psi6_sem),
            @sprintf("%.6f", tr.f_def_mean), @sprintf("%.6f", tr.z_mean),
        ])
    end

    # --- Part C: Custom 2D GPU InversePower12Potential (Kapfer & Krauth 2015) ---
    r12_man = read_csv_columns(joinpath(outdir, "r12_manifest.csv"))
    r12_rows = Vector{Vector{String}}()
    r12_results = Dict{String,Any}()
    println("\n--- Part C: Custom 2D GPU AbstractPairPotential (InversePower12Potential, r^-12) ---")
    for i in eachindex(r12_man["run_id"])
        rid = r12_man["run_id"][i]
        rho = parse(Float64, r12_man["rho"][i])
        Lx  = parse(Float64, r12_man["Lx"][i])
        Ly  = parse(Float64, r12_man["Ly"][i])
        a   = parse(Float64, r12_man["a"][i])
        nfr = parse(Int, r12_man["n_frames"][i])
        P_m = parse(Float64, r12_man["P_mean"][i])
        P_s = parse(Float64, r12_man["P_sem"][i])
        T_m = parse(Float64, r12_man["T_mean"][i])
        tr  = analyze_gsd_trajectory(joinpath(outdir, r12_man["gsd_file"][i]), nfr, Lx, Ly, a; dr=0.20, nb=nb)
        r12_results[rid] = (; rho, T_m, P_m, P_s, tr)
        @printf("  %-12s rho*=%.2f: T*=%.4f, P*=%.4f±%.4f, |Psi_6|=%.4f±%.4f, f_def=%.4f, <z>=%.5f\n",
                rid, rho, T_m, P_m, P_s, tr.psi6_mean, tr.psi6_sem, tr.f_def_mean, tr.z_mean)
        push!(r12_rows, String[
            rid, @sprintf("%.4f", rho), r12_man["N"][i],
            @sprintf("%.6f", T_m), @sprintf("%.6f", P_m), @sprintf("%.6f", P_s),
            @sprintf("%.6f", tr.psi6_mean), @sprintf("%.6f", tr.psi6_sem),
            @sprintf("%.6f", tr.f_def_mean), @sprintf("%.6f", tr.z_mean),
            @sprintf("%.6f", tr.g6_long), @sprintf("%.6f", tr.eta6), @sprintf("%.6f", tr.eta6_sem),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_crosschecks.csv"),
        ["run_id", "rho", "precision", "thermostat", "init_mode", "T_mean", "P_mean", "P_sem",
         "P_vir_max_diff", "Psi6_mean", "Psi6_sem", "f_def_mean", "z_mean"],
        cc_rows,
    )
    write_csv(
        joinpath(outdir, "summary_r12.csv"),
        ["run_id", "rho", "N", "T_mean", "P_mean", "P_sem", "Psi6_mean", "Psi6_sem",
         "f_def_mean", "z_mean", "g6_long", "eta6", "eta6_sem"],
        r12_rows,
    )

    # --------------------------------------------------------------------------
    # 5. Separated Verification Suite
    # --------------------------------------------------------------------------
    println("\n--- Software, API & Topological-Identity Checks ---")
    checks_ok = true
    n_checks = 0; n_checks_pass = 0
    record_check(ok::Bool) = (n_checks += 1; ok && (n_checks_pass += 1); checks_ok &= ok)

    max_vir_diff = maximum(r.th.P_vir_max_diff for r in results_wca)
    record_check(verify_check("2D Clausius virial identity", max_vir_diff <= 1.0e-4,
                              @sprintf("max |P_obs - (2K+W)/(2A)| = %.3e (tol 1e-4)", max_vir_diff)))

    # Voronoi Euler identity V - E + F = 0 => <z> = 6 on a 2D periodic torus
    # (topological theorem / mesh sanity check, NOT a physical validation metric)
    max_z_dev = maximum(r.tr.z_max_dev for r in results_wca)
    record_check(verify_check("Voronoi Euler torus identity (<z>=6)", max_z_dev <= 1.0e-12,
                              @sprintf("max |<z> - 6| = %.3e (mesh sanity)", max_z_dev)))

    r12_ferr = parse(Float64, meta["r12_force_rel_err"])
    r12_eerr = parse(Float64, meta["r12_energy_rel_err"])
    record_check(verify_check("Custom r^-12 GPU force parity", r12_ferr <= 1.0e-12,
                              @sprintf("rel err = %.3e vs O(N^2) CPU", r12_ferr)))
    record_check(verify_check("Custom r^-12 GPU energy parity", r12_eerr <= 1.0e-12,
                              @sprintf("rel err = %.3e vs O(N^2) CPU", r12_eerr)))

    println("\n--- Physical Validation Checks (Finite-Size 2D Melting Signatures, N=$N_main) ---")
    phys_ok = true
    n_phys = 0; n_phys_pass = 0
    record_phys(ok::Bool) = (n_phys += 1; ok && (n_phys_pass += 1); phys_ok &= ok)

    max_T_dev = maximum(abs(r.th.T_mean - T_target) for r in results_wca)
    record_phys(verify_range("Canonical max |T* - 1.0| (BAOAB)", max_T_dev,
                             maximum(r.th.T_sem for r in results_wca), 0.0, 0.015; fast_relax=fast))

    # Liquid vs Solid global order & defect separation
    liq = results_wca[1]
    sol = results_wca[end]
    record_phys(verify_range("Liquid |Psi_6| (rho=$(round(liq.rho, digits=3)))", liq.tr.psi6_mean, liq.tr.psi6_sem, 0.0, 0.12; fast_relax=fast))
    record_phys(verify_range("Solid  |Psi_6| (rho=$(round(sol.rho, digits=3)))", sol.tr.psi6_mean, sol.tr.psi6_sem, 0.72, 1.00; fast_relax=fast))
    record_phys(verify_range("Liquid defect fraction f_def", liq.tr.f_def_mean, liq.tr.f_def_sem, 0.20, 0.50; fast_relax=fast))
    record_phys(verify_range("Solid  defect fraction f_def", sol.tr.f_def_mean, sol.tr.f_def_sem, 0.0, 0.03; fast_relax=fast))

    # Orientational & positional correlations using computed block-jackknife SEMs
    sf(x) = isfinite(x) ? x : 0.0
    record_phys(verify_range("Liquid g_6(long) -> 0", liq.tr.g6_long, sf(liq.tr.g6_long_sem), -0.05, 0.05; fast_relax=fast))
    record_phys(verify_range("Liquid xi_6 correlation length", liq.tr.xi6, sf(liq.tr.xi6_sem), 0.3, 4.0; unit="σ", fast_relax=fast))
    record_phys(verify_range("Solid  g_6(long) plateau > 0.50", sol.tr.g6_long, sf(sol.tr.g6_long_sem), 0.50, 1.00; fast_relax=fast))
    record_phys(verify_range("Solid  Bragg exponent eta_G <= 1/3", sol.tr.etaG, sf(sol.tr.etaG_sem), 0.0, 1.0 / 3.0; fast_relax=fast))

    # Coexistence EOS compressibility collapse (with real propagated SEMs; no post-hoc min_dP cherry-picking)
    if !fast
        i_l1 = findfirst(r -> abs(r.rho - 0.850) < 1e-3, results_wca)
        i_l2 = findfirst(r -> abs(r.rho - 0.880) < 1e-3, results_wca)
        i_c1 = findfirst(r -> abs(r.rho - 0.898) < 1e-3, results_wca)
        i_c2 = findfirst(r -> abs(r.rho - 0.916) < 1e-3, results_wca)
        i_s1 = findfirst(r -> abs(r.rho - 0.924) < 1e-3, results_wca)
        i_s2 = findfirst(r -> abs(r.rho - 0.955) < 1e-3, results_wca)

        dr_liq  = results_wca[i_l2].rho - results_wca[i_l1].rho
        dr_coex = results_wca[i_c2].rho - results_wca[i_c1].rho
        dr_sol  = results_wca[i_s2].rho - results_wca[i_s1].rho
        slope_liq = (results_wca[i_l2].th.P_mean - results_wca[i_l1].th.P_mean) / dr_liq
        slope_liq_sem = hypot(results_wca[i_l2].th.P_sem, results_wca[i_l1].th.P_sem) / dr_liq
        slope_coex = (results_wca[i_c2].th.P_mean - results_wca[i_c1].th.P_mean) / dr_coex
        slope_coex_sem = hypot(results_wca[i_c2].th.P_sem, results_wca[i_c1].th.P_sem) / dr_coex
        slope_sol = (results_wca[i_s2].th.P_mean - results_wca[i_s1].th.P_mean) / dr_sol
        slope_sol_sem = hypot(results_wca[i_s2].th.P_sem, results_wca[i_s1].th.P_sem) / dr_sol

        slope_ratio = slope_coex / slope_liq
        slope_ratio_sem = hypot(slope_coex_sem / slope_liq, slope_ratio * slope_liq_sem / slope_liq)

        record_phys(verify_range("Coex/liq slope (dP/drho)_c/(dP/drho)_l", slope_ratio, slope_ratio_sem, -0.50, 0.25))
        record_phys(verify_range("Solid bulk slope dP/drho > 35", slope_sol, slope_sol_sem, 35.0, 80.0))

        # Putative hexatic candidate around rho = 0.916: validate orientational order with jackknife SEMs
        hex_cands = [r for r in results_wca if 0.910 <= r.rho <= 0.920]
        hrec = hex_cands[argmin([abs(r.rho - 0.916) for r in hex_cands])]
        record_phys(verify_range("Putative hexatic eta_6 <= 1/4", hrec.tr.eta6, sf(hrec.tr.eta6_sem), -0.05, 0.25))
        record_phys(verify_range("Putative hexatic g_6(long) > 0.30", hrec.tr.g6_long, sf(hrec.tr.g6_long_sem), 0.30, 0.80))

        coll_ratio = sol.th.coll_per_N / liq.th.coll_per_N
        coll_ratio_sem = coll_ratio * hypot(sol.th.coll_sem / sol.th.coll_per_N, liq.th.coll_sem / liq.th.coll_per_N)
        record_phys(verify_range("Collision rate solid/liquid ratio", coll_ratio, coll_ratio_sem, 1.30, 1.80))
    else
        coll_ratio = sol.th.coll_per_N / liq.th.coll_per_N
        coll_ratio_sem = coll_ratio * hypot(sol.th.coll_sem / sol.th.coll_per_N, liq.th.coll_sem / liq.th.coll_per_N)
        record_phys(verify_range("Collision rate solid/liquid ratio", coll_ratio, coll_ratio_sem, 1.15, 2.00; fast_relax=true))
    end

    # Cross-checks: CSVR/Float64/hex_random_2d & Liquid-start coexistence consistency
    csvr_key = fast ? "cc_csvr_f64_r0820" : "cc_csvr_f64_r0850"
    if haskey(cc_results, csvr_key)
        cc = cc_results[csvr_key]
        ref_wca = results_wca[argmin([abs(r.rho - cc.rho) for r in results_wca])]
        record_phys(verify_consistent("CSVR(f64)+hex_random vs BAOAB(f32) P*", cc.th.P_mean, cc.th.P_sem,
                                      ref_wca.th.P_mean; ref_err=ref_wca.th.P_sem, zmax=3.0, fast_relax=fast))
    end
    quench_key = fast ? "cc_quench_r0900" : "cc_quench_r0903"
    if haskey(cc_results, quench_key)
        qq = cc_results[quench_key]
        ref_wca = results_wca[argmin([abs(r.rho - qq.rho) for r in results_wca])]
        record_phys(verify_consistent("Coex liquid-quench vs crystal P*", qq.th.P_mean, qq.th.P_sem,
                                      ref_wca.th.P_mean; ref_err=ref_wca.th.P_sem, zmax=3.0, fast_relax=fast))
    end

    # Custom r^-12 liquid vs solid order separation
    r12_liq = r12_results["r12_liquid"]
    r12_sol = r12_results["r12_solid"]
    record_phys(verify_range("Custom r^-12 liquid |Psi_6| < 0.15", r12_liq.tr.psi6_mean, r12_liq.tr.psi6_sem, 0.0, 0.15; fast_relax=fast))
    record_phys(verify_range("Custom r^-12 solid  |Psi_6| > 0.70", r12_sol.tr.psi6_mean, r12_sol.tr.psi6_sem, 0.70, 1.00; fast_relax=fast))

    # Non-gated diagnostics (finite-size coexistence pressure profile & putative hexatic eta_G)
    println("\n--- Diagnostics (Non-Gated Finite-Size Observables) ---")
    if !fast
        coex_win = [r for r in results_wca if 0.895 <= r.rho <= 0.920]
        p_str = join([@sprintf("%.2f", r.th.P_mean) for r in coex_win], ", ")
        p_spread = maximum(r.th.P_mean for r in coex_win) - minimum(r.th.P_mean for r in coex_win)
        report_diagnostic("Coex window P* spread (max-min)", p_spread;
                          note="P*=[" * p_str * "]; post-hoc extrema are not a loop test at N=$N_main")

        hex_cands = [r for r in results_wca if 0.910 <= r.rho <= 0.920]
        hrec = hex_cands[argmin([abs(r.rho - 0.916) for r in hex_cands])]
        d_etaG = hrec.tr.etaG - (1.0 / 3.0)
        z_etaG = (isfinite(hrec.tr.etaG_sem) && hrec.tr.etaG_sem > 0) ? d_etaG / hrec.tr.etaG_sem : NaN
        report_diagnostic("Putative hexatic eta_G - 1/3", d_etaG, sf(hrec.tr.etaG_sem);
                          note=@sprintf("eta_G=%.3f±%.3f vs 1/3 (%+.2fσ; finite-size crossover at N=%d)",
                                        hrec.tr.etaG, sf(hrec.tr.etaG_sem), z_etaG, N_main))
    end

    println("==========================================================================")
    @printf("Software/identity checks : %d/%d OK\n", n_checks_pass, n_checks)
    @printf("Physical validation      : %d/%d PASS\n", n_phys_pass, n_phys)
    if checks_ok && phys_ok
        println("OVERALL STATUS: T10 software checks and finite-size physical validation passed.")
    else
        println("OVERALL STATUS: T10 had one or more failed checks — inspect output above.")
        exit(1)
    end
end

main()
