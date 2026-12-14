module V14ElectrostaticsMethodsCPUChecks
# Comprehensive CPU verification for v1.4 electrostatics method upgrades:
#   1. Exact (mesh, rc, P, tol) table & grid inversion for C² fewest-PSWF splits + B₂*g windows
#      (against flatironinstitute/pme_kernels data and direct periodic Ewald CPU reference)
#   2. True single-knob iso-tolerance cross-method auto-tuner (`method = :auto`) across ALL 7
#      long-range methods (:c2_esp, :esp, :pme, :pppm, :bcc, :useries, :midtown) and
#      `compare_electrostatics_methods` on biomolecule, water, ionic, and slab boxes.
using Test, Random, LinearAlgebra, ParticleDynamics

# Dependency-free exact 3D separable DFT / IDFT via 1D BLAS matrix multiplies (zero FFTW dep).
function _dft_matrix(n::Int, sgn::Float64)
    M = Matrix{ComplexF64}(undef, n, n)
    s = sgn * 2.0 * pi / Float64(n)
    @inbounds for k in 0:(n - 1), j in 0:(n - 1)
        sn, cs = sincos(s * (k * j))
        M[k + 1, j + 1] = ComplexF64(cs, sn)
    end
    return M
end

function _cpu_fft3_convolve(grid::Array{Float64,3}, I_opt::Array{Float64,3})
    n = size(grid, 1)
    F = _dft_matrix(n, -1.0)
    B = _dft_matrix(n, 1.0) ./ Float64(n)
    # 3-axis separable forward DFT: (x -> y -> z)
    buf = ComplexF64.(grid)
    # Transform along dim 1: F * reshape(buf, n, n*n)
    t1 = reshape(F * reshape(buf, n, n * n), n, n, n)
    # Transform along dim 2
    t2 = similar(t1)
    @inbounds for z in 1:n
        t2[:, :, z] = t1[:, :, z] * transpose(F)
    end
    # Transform along dim 3: reshape(t2, n*n, n) * transpose(F)
    spec = reshape(reshape(t2, n * n, n) * transpose(F), n, n, n)
    spec .*= I_opt
    # Inverse 3-axis separable DFT
    u3 = reshape(reshape(spec, n * n, n) * transpose(B), n, n, n)
    u2 = similar(u3)
    @inbounds for z in 1:n
        u2[:, :, z] = u3[:, :, z] * transpose(B)
    end
    u1 = reshape(B * reshape(u2, n, n * n), n, n, n)
    return real.(u1)
end

const ES = ParticleDynamics.Electrostatics
const WF = ParticleDynamics.Workflow

# Pure-Julia exact periodic Ewald sum (Float64, tin-foil BC, C=1) for direct CPU parity checks.
function _cpu_exact_ewald_forces(X::Matrix{Float64}, q::Vector{Float64}, L::Float64)
    N = length(q)
    alpha = 1.05 * sqrt(log(1e14)) / (0.5 * L)
    F = zeros(Float64, 3, N)
    # Direct space (minimum image)
    two_a_sp = 2.0 * alpha / sqrt(pi)
    @inbounds for i in 1:(N - 1), j in (i + 1):N
        dx = X[1, i] - X[1, j]; dx -= L * round(dx / L)
        dy = X[2, i] - X[2, j]; dy -= L * round(dy / L)
        dz = X[3, i] - X[3, j]; dz -= L * round(dz / L)
        r2 = dx * dx + dy * dy + dz * dz
        r = sqrt(r2); ar = alpha * r
        fac = q[i] * q[j] * (ES._host_erfc(ar) / r + two_a_sp * exp(-ar * ar)) / r2
        F[1, i] += fac * dx; F[2, i] += fac * dy; F[3, i] += fac * dz
        F[1, j] -= fac * dx; F[2, j] -= fac * dy; F[3, j] -= fac * dz
    end
    # Reciprocal space (half-sphere)
    kmax = 2.0 * alpha * sqrt(log(1e14))
    nmax = ceil(Int, kmax * L / (2.0 * pi))
    kmax2 = kmax * kmax
    V = L^3; step = 2.0 * pi / L
    @inbounds for gx in 0:nmax, gy in -nmax:nmax, gz in -nmax:nmax
        (gx == 0 && (gy < 0 || (gy == 0 && gz <= 0))) && continue
        kx = gx * step; ky = gy * step; kz = gz * step
        k2 = kx * kx + ky * ky + kz * kz
        k2 <= kmax2 || continue
        fk = (8.0 * pi / V) * exp(-k2 / (4.0 * alpha * alpha)) / k2
        sr = 0.0; si = 0.0
        for i in 1:N
            sn, cs = sincos(kx * X[1, i] + ky * X[2, i] + kz * X[3, i])
            sr += q[i] * cs; si += q[i] * sn
        end
        for i in 1:N
            sn, cs = sincos(kx * X[1, i] + ky * X[2, i] + kz * X[3, i])
            # imag(conj(S) * exp(i k.x)) = sr * sn - si * cs
            c = fk * q[i] * (sr * sn - si * cs)
            F[1, i] += c * kx; F[2, i] += c * ky; F[3, i] += c * kz
        end
    end
    return F
end

# Pure-CPU C²-ESP + B₂*g PME force evaluation (optimal AD influence, exact host FFT)
# to verify that `solve_c2_b2_for_grid` achieves strictly lower real Ewald force error.
function _cpu_c2_b2_pme_forces(X::Matrix{Float64}, q::Vector{Float64}, L::Float64,
                               n::Int, split::ES.FewestPSWFC2Split, win::ES.B2ProlateWindow)
    N = length(q); P = win.order; h = L / n; rc = split.cutoff
    F = zeros(Float64, 3, N)
    # 1. Exact local short-range forces of FewestPSWFC2Split
    es_t = Tuple(split.es); des_t = Tuple(split.des); inv_rc = 1.0 / rc
    @inbounds for i in 1:(N - 1), j in (i + 1):N
        dx = X[1, i] - X[1, j]; dx -= L * round(dx / L)
        dy = X[2, i] - X[2, j]; dy -= L * round(dy / L)
        dz = X[3, i] - X[3, j]; dz -= L * round(dz / L)
        r2 = dx * dx + dy * dy + dz * dz
        r = sqrt(r2)
        r < rc || continue
        t = r * inv_rc; s = 2.0 * t - 1.0
        Es = ES.clenshaw(es_t, s); dEs = ES.clenshaw(des_t, s)
        fac = q[i] * q[j] * (Es / r - dEs * inv_rc) / r2
        F[1, i] += fac * dx; F[2, i] += fac * dy; F[3, i] += fac * dz
        F[1, j] -= fac * dx; F[2, j] -= fac * dy; F[3, j] -= fac * dz
    end
    # 2. Optimal AD influence function on n^3 grid (matching pme_kernels/influence.py)
    ft = ES._b2_ft_evaluator(win, 128)
    ks = [m <= n ÷ 2 ? m : m - n for m in 0:(n - 1)]
    qs = (2.0 * pi / n) .* ks
    F1 = zeros(Float64, n); G1 = zeros(Float64, n)
    for idx in 1:n
        fsum = 0.0; gsum = 0.0
        for m in -6:6
            qm = qs[idx] + 2.0 * pi * m
            p2 = ft(qm)^2
            fsum += p2; gsum += (qm / h)^2 * p2
        end
        F1[idx] = fsum; G1[idx] = gsum
    end
    ms = -2:2
    p2s = [ft(qs[idx] + 2.0 * pi * m)^2 for m in ms, idx in 1:n]
    kms = [ks[idx] + n * m for m in ms, idx in 1:n]
    xq = split.xq; wchi = split.wchi
    # Note: split.wchi is already normalized to ∫₀¹ χ(x) dx = 1 (matching Splits.jl spectral_g).
    chi_hat(u) = sum(wchi[k] * cos(u * xq[k]) for k in eachindex(xq))
    max_n2 = 3 * maximum(abs, kms)^2
    chi_tab = [chi_hat(2.0 * pi * sqrt(Float64(nn)) * rc / L) for nn in 0:max_n2]
    I_opt = zeros(Float64, n, n, n)
    nh = n ÷ 2
    @inbounds for iz in 1:n, iy in 1:n, ix in 1:n
        (ix == 1 && iy == 1 && iz == 1) && continue
        (abs(ks[ix]) < nh && abs(ks[iy]) < nh && abs(ks[iz]) < nh) || continue
        Fx = F1[ix]; Fy = F1[iy]; Fz = F1[iz]
        A = Fx * Fy * Fz * (G1[ix] * Fy * Fz + Fx * G1[iy] * Fz + Fx * Fy * G1[iz])
        B = 0.0
        for a in 1:5, b in 1:5, c in 1:5
            n2 = kms[a, ix]^2 + kms[b, iy]^2 + kms[c, iz]^2
            B += p2s[a, ix] * p2s[b, iy] * p2s[c, iz] * chi_tab[n2 + 1]
        end
        I_opt[ix, iy, iz] = (4.0 * pi * B) / A
    end
    # 3. Spread -> FFT -> I_opt -> IFFT -> AD Gather
    st = ES.host_piecewise_stencil(win, Float64)
    grid = zeros(Float64, n, n, n)
    inv_h3 = 1.0 / (h^3)
    k0s = zeros(Int, 3, N)
    ws = Array{Float64}(undef, P, 3, N)
    ds = Array{Float64}(undef, P, 3, N)
    @inbounds for i in 1:N
        for d in 1:3
            k0, w, dw = ES.window_stencil(st, X[d, i] / h)
            k0s[d, i] = Int(k0)
            for j in 1:P
                ws[j, d, i] = w[j]; ds[j, d, i] = dw[j]
            end
        end
        qi = q[i] * inv_h3
        for a in 1:P
            ix = mod(k0s[1, i] + a - 1, n) + 1; wx = qi * ws[a, 1, i]
            for b in 1:P
                iy = mod(k0s[2, i] + b - 1, n) + 1; wxy = wx * ws[b, 2, i]
                for c in 1:P
                    iz = mod(k0s[3, i] + c - 1, n) + 1
                    grid[ix, iy, iz] += wxy * ws[c, 3, i]
                end
            end
        end
    end
    phi = _cpu_fft3_convolve(grid, I_opt)
    inv_h = 1.0 / h
    @inbounds for i in 1:N
        fx = 0.0; fy = 0.0; fz = 0.0
        for a in 1:P
            ix = mod(k0s[1, i] + a - 1, n) + 1
            wx = ws[a, 1, i]; dx = ds[a, 1, i]
            for b in 1:P
                iy = mod(k0s[2, i] + b - 1, n) + 1
                wy = ws[b, 2, i]; dy = ds[b, 2, i]
                for c in 1:P
                    iz = mod(k0s[3, i] + c - 1, n) + 1
                    p = phi[ix, iy, iz]
                    wz = ws[c, 3, i]; dz = ds[c, 3, i]
                    fx += p * dx * wy * wz
                    fy += p * wx * dy * wz
                    fz += p * wx * wy * dz
                end
            end
        end
        # Note: window_stencil returns d/du phi(j - u) = -phi'(u - j); force = -q/h * d/du phi(u - j) = -q/h * dw
        F[1, i] -= q[i] * inv_h * fx
        F[2, i] -= q[i] * inv_h * fy
        F[3, i] -= q[i] * inv_h * fz
    end
    return F
end

@testset "v1.4 Grid Inversion & 7-Method Iso-Tolerance Auto-Tuner (CPU)" verbose=true begin

    @testset "1. SIKernelData Table Integrity & Exact (P, h/rc) Table Inversion" begin
        # All 43 pme_kernels entries present, monotonic in h/rc per P, exact upsampling identity
        @test length(ES._SI_KERNEL_INDEX) == 43
        for P in 4:10
            entries = ES._si_kernel_entries_for_order(P)
            @test !isempty(entries)
            for i in 1:(length(entries) - 1)
                @test entries[i].h_over_rc > entries[i + 1].h_over_rc
                @test entries[i].tol > entries[i + 1].tol
                @test entries[i].c_s < entries[i + 1].c_s
            end
            for e in entries
                @test isapprox(ES._si_upsampling_ratio(1.0, e.c_s, e.h_over_rc), e.s_star; rtol=1e-12)
                inv = ES._si_invert_h_over_rc(P, e.h_over_rc)
                @test inv.in_table_range
                @test isapprox(inv.tol_table, e.tol; rtol=1e-10)
                @test isapprox(inv.c_s_table, e.c_s; rtol=1e-10)
                @test isapprox(inv.s_star_table, e.s_star; rtol=1e-10)
                @test inv.entry_id == e.id
            end
        end
        # Analytical bandwidth formula matches pme_kernels/params.py within 0.02 for 1e-4..1e-8
        for (tol, cs_ref, _) in ES._SI_C2_COULOMB_TABLE[3:end]
            @test abs(ES._si_bandwidth_approx(tol) - cs_ref) < 0.02
        end
    end

    @testset "2. solve_c2_b2_for_grid & solve_c2_b2_dispersion_for_grid vs Table 5.2 & Direct Ewald" begin
        # 2a. Every pme_kernels Table 5.2 entry (P=4,5,6; tol=1e-2..1e-6) meets tol on its table grid
        for e in ES._SI_KERNEL_INDEX
            (e.order in (4, 5, 6) && e.tol >= 1e-6) || continue
            rc = 0.9
            n = ES._resolve_mesh_dim(ceil(Int, 6.0 / (e.h_over_rc * rc) - 1e-9), e.order)
            res = ES.solve_c2_b2_for_grid((n, n, n), (6.0, 6.0, 6.0), rc, e.order, e.tol, Float64)
            @test res.split isa ES.FewestPSWFC2Split
            @test res.window isa ES.B2ProlateWindow
            @test res.window.order == e.order
            @test ES.window_resolved(res.window, Float64)
            @test isapprox(res.s, pi * rc / (res.c_split * (6.0 / n)); rtol=1e-12)
            @test res.est_direct_err >= 0.0 && res.est_recip_err >= 0.0
            @test hypot(res.est_direct_err, res.est_recip_err) <= e.tol
            @test res.meets_tol
        end

        # 2b. Deliberately too-coarse grid reports meets_tol = false while returning best balanced params
        coarse = ES.solve_c2_b2_for_grid((24, 24, 24), (6.0, 6.0, 6.0), 0.9, 4, 1e-4, Float32)
        @test !coarse.meets_tol
        @test hypot(coarse.est_direct_err, coarse.est_recip_err) > 1e-4
        @test ES.window_resolved(coarse.window, Float32)

        # 2c. Exact dimensional scale invariance (nm -> Å) & anisotropic grid support
        r_nm = ES.solve_c2_b2_for_grid((48, 48, 48), (6.0, 6.0, 6.0), 0.9, 4, 5e-4, Float32)
        r_ang = ES.solve_c2_b2_for_grid((48, 48, 48), (60.0, 60.0, 60.0), 9.0, 4, 5e-4, Float32)
        @test isapprox(r_nm.c_split, r_ang.c_split; rtol=1e-12)
        @test isapprox(r_nm.s, r_ang.s; rtol=1e-12)
        @test r_nm.window.kernel_id == r_ang.window.kernel_id
        @test isapprox(r_nm.est_direct_err, r_ang.est_direct_err; rtol=1e-12)
        @test isapprox(r_nm.est_recip_err, r_ang.est_recip_err; rtol=1e-12)
        @test r_nm.meets_tol && r_ang.meets_tol

        r_aniso = ES.solve_c2_b2_for_grid((32, 48, 96), (4.0, 6.0, 12.0), 0.9, 5, 1e-4, Float32)
        @test r_aniso.meets_tol
        @test isapprox(r_aniso.s, pi * 0.9 / (r_aniso.c_split * 0.125); rtol=1e-12)

        # 2d. Direct periodic Ewald CPU force check: solve_c2_b2_for_grid strictly beats naive c_s(tol)
        #     on realistic dense-charge configurations (mean spacing a ≈ 0.85 < rc = 0.9)
        rng = MersenneTwister(2026)
        N_ew = 96; L_ew = 4.0; rc_ew = 0.9
        X_ew = L_ew .* rand(rng, 3, N_ew)
        q_ew = Float64[isodd(i) ? 1.0 : -1.0 for i in 1:N_ew]
        F_ref = _cpu_exact_ewald_forces(X_ew, q_ew, L_ew)
        norm_ref = norm(F_ref)
        for (P, n, tol) in ((4, 32, 5e-4), (5, 24, 1e-4), (6, 24, 1e-4))
            inv = ES.solve_c2_b2_for_grid((n, n, n), (L_ew, L_ew, L_ew), rc_ew, P, tol, Float64)
            F_opt = _cpu_c2_b2_pme_forces(X_ew, q_ew, L_ew, n, inv.split, inv.window)
            err_opt = norm(F_opt .- F_ref) / norm_ref
            # Naive tol-only selection ignoring fixed mesh
            sp_naive = ES.FewestPSWFC2Split(rc_ew, ES.fewest_pswf_c2_coulomb_shape(tol))
            w_naive = ES.B2ProlateWindow(P, tol)
            F_naive = _cpu_c2_b2_pme_forces(X_ew, q_ew, L_ew, n, sp_naive, w_naive)
            err_naive = norm(F_naive .- F_ref) / norm_ref
            @test err_opt < err_naive
            @test err_opt <= 1.5 * tol
        end

        # 2e. Dispersion 1/r⁶ grid inversion
        for (P, n, tol) in ((4, 64, 5e-4), (5, 48, 1e-4), (6, 40, 1e-4))
            dres = ES.solve_c2_b2_dispersion_for_grid((n, n, n), (6.0, 6.0, 6.0), 0.9, P, tol, Float32)
            @test dres.split isa ES.FewestPSWFC2DispersionSplit
            @test dres.window isa ES.B2ProlateWindow
            @test ES.window_resolved(dres.window, Float32)
            @test dres.meets_tol
        end
    end

    @testset "3. Workflow Integration: ESP/DispersionESP Grid Inversion, USeries & Midtown Descriptors" begin
        # 3a. ESP(continuity=:c2, kernel=:b2) uses solve_c2_b2_for_grid when mesh && box are given,
        #     and preserves 100% legacy behavior when mesh === nothing or box === nothing
        ef_grid = ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=5e-4,
                      continuity=:c2, kernel=:b2, order=4, mesh=(48, 48, 48))
        sp_with_box = electrostatics_spec(ef_grid, Float32; box=(6.0, 6.0, 6.0))
        sp_no_box = electrostatics_spec(ef_grid, Float32)
        inv_ref = ES.solve_c2_b2_for_grid((48, 48, 48), (6.0, 6.0, 6.0), 0.9, 4, 5e-4, Float32)
        @test isapprox(sp_with_box.split.shape, inv_ref.c_split; rtol=1e-12)
        @test sp_with_box.window.kernel_id == inv_ref.window.kernel_id
        # Legacy path without box uses tolerance-only shape
        @test isapprox(sp_no_box.split.shape, ES.fewest_pswf_c2_coulomb_shape(5e-4); rtol=1e-12)
        # Legacy path with mesh === nothing unchanged even when box is passed
        ef_nomesh = ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=1e-4,
                        continuity=:c2, kernel=:b2)
        sp_nomesh_a = electrostatics_spec(ef_nomesh, Float32)
        sp_nomesh_b = electrostatics_spec(ef_nomesh, Float32; box=(6.0, 6.0, 6.0))
        @test isapprox(sp_nomesh_a.split.shape, sp_nomesh_b.split.shape; rtol=1e-12)
        @test sp_nomesh_a.window.kernel_id == sp_nomesh_b.window.kernel_id

        # 3b. DispersionESP grid inversion when mesh && box given, legacy otherwise
        df_grid = DispersionESP(real_cutoff=0.9, tolerance=1e-4, kernel=:b2, order=5, mesh=(48, 48, 48))
        dsp_box = dispersion_spec(df_grid, Float32; box=(6.0, 6.0, 6.0))
        dsp_nobox = dispersion_spec(df_grid, Float32)
        dinv_ref = ES.solve_c2_b2_dispersion_for_grid((48, 48, 48), (6.0, 6.0, 6.0), 0.9, 5, 1e-4, Float32)
        @test isapprox(dsp_box.split.shape, dinv_ref.c_split; rtol=1e-12)
        @test dsp_box.window.kernel_id == dinv_ref.window.kernel_id
        @test isapprox(dsp_nobox.split.shape, ES.fewest_pswf_c2_dispersion_shape(1e-4); rtol=1e-12)

        # 3c. USeries, DispersionUSeries, and Midtown window workflow descriptors
        uf = WF.USeries(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=5e-4,
                        base=1.63, continuity=:c2, order=4, window=:bspline, convolution=:factored)
        @test uf isa ElectrostaticsForce
        @test uf.continuity === :c2 && uf.convolution === :factored
        duf = WF.DispersionUSeries(real_cutoff=0.9, tolerance=1e-4, continuity=:c1)
        @test duf isa DispersionForce
        for (wsym, npts, ord) in ((:midtown_32, 32, 4), (:midtown_56, 56, 4), (:midtown_88, 88, 6),
                                  (:midtown_quad4, 64, 4), (:midtown_quad6, 216, 6))
            @test WF._midtown_node_count(wsym) == npts
            @test WF._midtown_window_order(wsym) == ord
            pf = PPPM(coulomb_prefactor=138.935458, real_cutoff=0.9, alpha=3.4, mesh=(36, 36, 36),
                      order=ord, window=wsym)
            @test pf.window === wsym
        end
        @test_throws ArgumentError WF._resolve_workflow_window(:invalid_win, 4, 1e-4, Float32)
        # Midtown calibrated C¹-AD vs C⁰-IK accuracy scaling (#366 contract)
        e32_ad = WF._midtown_recip_error(:midtown_32, 3.0, (60, 60, 60), (6.0, 6.0, 6.0), 0.22, :ad)
        e32_ik = WF._midtown_recip_error(:midtown_32, 3.0, (60, 60, 60), (6.0, 6.0, 6.0), 0.22, :ik)
        e56_ad = WF._midtown_recip_error(:midtown_56, 3.0, (60, 60, 60), (6.0, 6.0, 6.0), 0.22, :ad)
        e88_ad = WF._midtown_recip_error(:midtown_88, 3.0, (60, 60, 60), (6.0, 6.0, 6.0), 0.22, :ad)
        @test e32_ik < e32_ad
        @test e88_ad < e56_ad < e32_ad
    end

    @testset "4. 7-Method Iso-Tolerance Auto-Tuner (method=:auto, :bcc, compare_electrostatics_methods)" begin
        systems = (
            ("Biomolecule (DHFR-like)", (6.22, 6.22, 6.22), 23_558, (0.65, 0.75, 0.85, 0.90, 1.00, 1.10), 0.90, 0.65, false),
            ("Bulk Water", (6.7, 6.7, 6.7), 30_000, (0.65, 0.75, 0.85, 0.90, 1.00, 1.10), 0.90, 2.0 / 3.0, false),
            ("5M NaCl Ionic", (6.8, 6.8, 6.8), 31_800, (0.65, 0.75, 0.85, 0.90, 1.00, 1.10), 0.90, 0.55, false),
            ("Slab 3:1", (4.0, 4.0, 12.0), 19_200, (0.75, 0.85, 0.90, 1.00, 1.10), nothing, 0.0, true),
        )
        for (name, box, N, rcs, lj_rc, zlj, is_slab) in systems
            q = Float64[i % 3 == 1 ? -0.8476 : 0.4238 for i in 1:N]
            for tol in (1e-3, 5e-4, 1e-4, 1e-5)
                # 4a. method=:auto sweeps all 7 methods and returns a concrete winning method
                ra = tune_pme_parameters(box, N, q; rc_candidates=rcs, tol=tol, method=:auto,
                                         coulomb_prefactor=138.935458, lj_cutoff=lj_rc, zero_lj_fraction=zlj)
                @test ra.method in WF._ALL_ELECTROSTATICS_METHODS
                @test ra.method !== :auto
                @test ra.estimated_error <= tol + 1e-12
                @test issorted([c.estimated_cost for c in ra.candidates])
                min_methods = (tol >= 1e-4) ? 7 : (is_slab ? 5 : 6)
                @test length(unique([c.method for c in ra.candidates])) >= min_methods
                if is_slab
                    # On high-aspect slabs, BCC loses custom BccFFT -> SC method wins :auto
                    @test ra.method !== :bcc
                end

                # 4b. compare_electrostatics_methods matches method=:auto winner
                tbl = WF.compare_electrostatics_methods(box, N, q; rc_candidates=rcs, tol=tol,
                                                        coulomb_prefactor=138.935458,
                                                        lj_cutoff=lj_rc, zero_lj_fraction=zlj)
                @test length(tbl) == 7
                @test tbl[1].feasible
                @test tbl[1].method === ra.method
                @test isapprox(tbl[1].estimated_cost, ra.estimated_cost; rtol=1e-12)
                for row in tbl
                    row.feasible && @test row.estimated_error <= tol + 1e-12
                end

                # 4c. Explicit method=:bcc across tol ∈ (1e-3, 5e-4, 1e-4) (+ 1e-5 when feasible)
                if tol >= 1e-4
                    rb = tune_pme_parameters(box, N, q; rc_candidates=rcs, tol=tol, method=:bcc,
                                             coulomb_prefactor=138.935458, lj_cutoff=lj_rc, zero_lj_fraction=zlj)
                    @test rb.method === :bcc
                    @test rb.order == 4
                    @test rb.estimated_error <= tol + 1e-12
                    spec_b = electrostatics_spec(rb.force, Float32; box=box, n_atoms=N)
                    @test ES.is_bcc(spec_b)
                    @test ES.resolve_mesh(spec_b, box) == rb.mesh
                end
            end
        end

        # 4d. Exact unit-system invariance (nm -> Å) for method=:auto, :bcc, :useries, :midtown
        N_u = 21_600
        q_u = Float64[i % 3 == 1 ? -0.8476 : 0.4238 for i in 1:N_u]
        rc_nm = (0.70, 0.80, 0.90, 1.00, 1.10)
        rc_ang = 10.0 .* rc_nm
        for meth in (:auto, :bcc, :useries, :midtown, :c2_esp)
            r_nm = tune_pme_parameters((6.0, 6.0, 6.0), N_u, q_u; rc_candidates=rc_nm, tol=5e-4,
                                       method=meth, lj_cutoff=0.90, zero_lj_fraction=2.0 / 3.0)
            r_ang = tune_pme_parameters((60.0, 60.0, 60.0), N_u, q_u; rc_candidates=rc_ang, tol=5e-4,
                                        method=meth, lj_cutoff=9.0, zero_lj_fraction=2.0 / 3.0)
            @test r_ang.method === r_nm.method
            @test r_ang.mesh == r_nm.mesh
            @test r_ang.order == r_nm.order
            @test r_ang.window === r_nm.window
            @test isapprox(r_ang.rc, 10.0 * r_nm.rc; rtol=1e-12)
            @test isapprox(r_ang.estimated_error, r_nm.estimated_error; rtol=1e-12)
        end

        # 4e. DualRC zero-LJ QRows discount monotonicity & co-gridded dispersion across methods
        c_no_qrows = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.70, (32, 32, 32), 4, false;
                                                method=:bcc, lj_cutoff=0.90, zero_lj_fraction=0.0, squared_near=true)
        c_qrows = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.70, (32, 32, 32), 4, false;
                                             method=:bcc, lj_cutoff=0.90, zero_lj_fraction=2.0 / 3.0, squared_near=true)
        @test c_qrows < c_no_qrows
        # Empirically calibrated GPU cost ordering: CubeS 32 < 56 < 88, separable P=4 < P=5 < P=6,
        # separable B2*g P=5 faster than non-separable CubeS-88, and CompactFFT < Factored1D < SeparableRS.
        c32 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 4, false; method=:midtown, window=:midtown_32)
        c56 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 4, false; method=:midtown, window=:midtown_56)
        c88 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 6, false; method=:midtown, window=:midtown_88)
        c64 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 4, false; method=:pppm, window=:bspline)
        c125 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 5, false; method=:c2_esp, window=:b2)
        c216 = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (36, 36, 36), 6, false; method=:pppm, window=:bspline)
        @test c32 < c56 < c88
        @test c64 < c125 < c216
        @test c125 < c88
        cu_fft = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (24, 24, 24), 5, false; method=:useries, window=:b2, convolution=:fft)
        cu_fac = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (24, 24, 24), 5, false; method=:useries, window=:b2, convolution=:factored)
        cu_sep = WF._analytical_method_cost(N_u, (6.0, 6.0, 6.0), 0.90, (24, 24, 24), 5, false; method=:useries, window=:b2, convolution=:separable)
        @test cu_fft < cu_fac < cu_sep

        # Co-gridded lattice dispersion for :bcc, :useries, :midtown, :auto
        p_grid = c2_b2_params_for_grid((48, 48, 48), (6.0, 6.0, 6.0), 0.90, 5, 5e-4, Float32)
        @test p_grid.meets_tol && p_grid.c_split > 0 && p_grid.s > 1.0 && p_grid.est_total_err <= 5e-4
        for meth in (:bcc, :useries, :midtown, :auto)
            rd = tune_pme_parameters((6.0, 6.0, 6.0), N_u, q_u; tol=5e-4, method=meth,
                                     dispersion=true, coulomb_prefactor=138.935458)
            @test rd.dispersion_force !== nothing
            @test rd.dispersion_force.mesh == rd.mesh
            @test rd.estimated_error <= 5e-4 + 1e-12
            if rd.method === :bcc
                dspec = dispersion_spec(rd.dispersion_force, Float32; box=(6.0, 6.0, 6.0))
                @test ES.resolve_mesh(dspec, (6.0, 6.0, 6.0)) == rd.mesh
            end
        end
    end

    @testset "5. Static Hygiene Audit of All Owned Files (<= 700 LOC, 0 @noinline, 0 Ambiguities)" begin
        root = normpath(joinpath(@__DIR__, ".."))
        owned = (
            "src/electrostatics/windows/SIKernelData.jl",
            "src/electrostatics/windows/SIWindows.jl",
            "src/workflow/electrostatics/ElectrostaticsSpecs.jl",
            "src/workflow/electrostatics/ElectrostaticsTuning.jl",
            "src/workflow/Dispersion.jl",
            "src/workflow/AutoTune.jl",
            "src/workflow/AutoTuneMethods.jl",
        )
        for rel in owned
            p = joinpath(root, rel)
            @test isfile(p)
            txt = read(p, String)
            lines = split(txt, '\n')
            @test length(lines) <= 700
            @test Meta.parseall(txt) isa Expr
            code = [l for l in lines if !startswith(lstrip(l), '#')]
            @test !any(l -> occursin("@noinline", l), code)
            @test !any(l -> occursin("CUDA.@atomic", l), code)
        end
        @test isempty(Test.detect_ambiguities(ParticleDynamics; recursive=true))
    end
end

end # module V14ElectrostaticsMethodsCPUChecks
