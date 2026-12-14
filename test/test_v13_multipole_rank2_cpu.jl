using Test
using LinearAlgebra
using Random
using ParticleDynamics

const ES = ParticleDynamics.Electrostatics

# Exact 3D separable DFT convolution on CPU: Phi = IDFT(G * DFT(rho)) for small grids.
function _cpu_spectral_convolve(rho::Array{T,3}, G::Array{Float64,3}) where {T}
    K1, K2, K3 = size(rho)
    # 1D DFT matrices (tiny grids K <= 12 -> fast and zero external FFT dependency)
    F1 = [cis(-2pi * (k - 1) * (n - 1) / K1) for k in 1:K1, n in 1:K1]
    F2 = [cis(-2pi * (k - 1) * (n - 1) / K2) for k in 1:K2, n in 1:K2]
    F3 = [cis(-2pi * (k - 1) * (n - 1) / K3) for k in 1:K3, n in 1:K3]
    buf = ComplexF64.(rho)
    tmp = similar(buf)
    # Forward 3D DFT: x -> y -> z
    for k3 in 1:K3, k2 in 1:K2
        tmp[:, k2, k3] .= F1 * buf[:, k2, k3]
    end
    for k3 in 1:K3, k1 in 1:K1
        buf[k1, :, k3] .= F2 * tmp[k1, :, k3]
    end
    for k2 in 1:K2, k1 in 1:K1
        tmp[k1, k2, :] .= F3 * buf[k1, k2, :]
    end
    # Multiply by real symmetric influence G (with k=0 zeroed)
    spec = tmp .* G
    # Inverse 3D DFT (1/(K1*K2*K3))
    iF1 = conj.(F1) ./ K1
    iF2 = conj.(F2) ./ K2
    iF3 = conj.(F3) ./ K3
    for k2 in 1:K2, k1 in 1:K1
        buf[k1, k2, :] .= iF3 * spec[k1, k2, :]
    end
    for k3 in 1:K3, k1 in 1:K1
        tmp[k1, :, k3] .= iF2 * buf[k1, :, k3]
    end
    for k3 in 1:K3, k2 in 1:K2
        buf[:, k2, k3] .= iF1 * tmp[:, k2, k3]
    end
    return T.(real.(buf))
end

function _make_gaussian_influence(mesh::NTuple{3,Int}, box::NTuple{3,Float64}, alpha::Float64=1.2)
    K1, K2, K3 = mesh
    Lx, Ly, Lz = box
    V = Lx * Ly * Lz
    G = zeros(Float64, K1, K2, K3)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1 - 1)
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        s1 = m1 <= K1 ÷ 2 ? m1 : m1 - K1
        s2 = m2 <= K2 ÷ 2 ? m2 : m2 - K2
        s3 = m3 <= K3 ÷ 2 ? m3 : m3 - K3
        kx = 2pi * s1 / Lx; ky = 2pi * s2 / Ly; kz = 2pi * s3 / Lz
        k2 = kx * kx + ky * ky + kz * kz
        G[m1 + 1, m2 + 1, m3 + 1] = (4pi / V) * exp(-k2 / (4 * alpha * alpha)) / k2
    end
    return G
end

function _rot_matrix(axis::Int, theta::Float64)
    c, s = cos(theta), sin(theta)
    if axis == 1
        return [1.0 0.0 0.0; 0.0 c -s; 0.0 s c]
    elseif axis == 2
        return [c 0.0 s; 0.0 1.0 0.0; -s 0.0 c]
    else
        return [c -s 0.0; s c 0.0; 0.0 0.0 1.0]
    end
end

@testset "ParticleDynamics v1.3.0: SMEM DR Guard, Multipoles & Rank-2 C6 (CPU)" begin
    @testset "1. Component 1: Int32 SMEM Dynamic-Range Guard" begin
        @test ES._SMEM_I32_DR_CAP === 2048.0f0
        # Normal biomolecular dynamic ranges stay on fast Int32 SMEM
        @test ES._smem_i32_scale_ok(1.0f0, 1.0f0)
        @test ES._smem_i32_scale_ok(2.0f0, 0.05f0)
        @test ES._smem_i32_scale_ok(2.0f0, 0.001f0)   # DR = 2000 <= 2048
        @test ES._smem_i32_scale_ok(2048.0f0, 1.0f0)  # exact cap
        @test ES._smem_i32_scale_ok(1.0f-15, 1.0f-15)
        @test ES._smem_i32_scale_ok(1.0f19, 1.0f19)
        # Extreme dynamic-range blocks (10^4+) trigger Float32 atomic fallback
        @test !ES._smem_i32_scale_ok(2049.0f0, 1.0f0)
        @test !ES._smem_i32_scale_ok(1.0f0, 1.0f-4)   # DR = 10^4
        @test !ES._smem_i32_scale_ok(1.0f0, 1.0f-6)   # DR = 10^6
        @test !ES._smem_i32_scale_ok(0.0f0, ES._DR_MIN_SENTINEL)
        @test !ES._smem_i32_scale_ok(1.0f-21, 1.0f-21)
        @test !ES._smem_i32_scale_ok(1.0f21, 1.0f21)
        @test !ES._smem_i32_scale_ok(Inf32, 1.0f0)
        @test !ES._smem_i32_scale_ok(NaN32, 1.0f0)
        @test !ES._smem_i32_scale_ok(1.0f0, NaN32)
    end

    @testset "2. B2ProlateWindow :quintic M=32 & _pw_eval_val_d1_d2 (L = 1)" begin
        w_cub = ES.B2ProlateWindow(5, 1e-4)
        w_qnt = ES.B2ProlateWindow(5, 1e-4; degree=:quintic)
        @test w_cub.degree === :cubic
        @test w_qnt.degree === :quintic
        st_c32 = ES.host_piecewise_stencil(w_cub, Float32)
        st_q32 = ES.host_piecewise_stencil(w_qnt, Float32)
        st_q64 = ES.host_piecewise_stencil(w_qnt, Float64)
        @test eltype(st_c32.tab) === NTuple{4,Float32}
        @test eltype(st_q32.tab) === NTuple{6,Float32}
        @test length(st_q32.tab) == (32 * 5) ÷ 2
        @test st_c32 != st_q32

        for P in (4, 5, 6)
            w = ES.B2ProlateWindow(P, 1e-4; degree=:quintic)
            st64 = ES.host_piecewise_stencil(w, Float64)
            st32 = ES.host_piecewise_stencil(w, Float32)
            max_e0 = 0.0; max_e1 = 0.0; max_e2 = 0.0; max_fd2 = 0.0; max_e2_32 = 0.0
            h = 1e-6
            for u in range(0.03, 1.97; length=41)
                k0, ws, d1, d2 = ES.window_stencil_d2(st64, u)
                kp, _, d1p, _ = ES.window_stencil_d2(st64, u + h)
                km, _, d1m, _ = ES.window_stencil_d2(st64, u - h)
                for j in 0:(P - 1)
                    t = (k0 + j) - u
                    max_e0 = max(max_e0, abs(ws[j + 1] - ES.b2_window_eval(w, t; deriv=0)))
                    max_e1 = max(max_e1, abs(d1[j + 1] - (-ES.b2_window_eval(w, t; deriv=1))))
                    max_e2 = max(max_e2, abs(d2[j + 1] - ES.b2_window_eval(w, t; deriv=2)))
                    if kp == k0 && km == k0
                        fd2 = (d1p[j + 1] - d1m[j + 1]) / (2h)
                        max_fd2 = max(max_fd2, abs(d2[j + 1] - fd2))
                    end
                end
                _, _, _, d2_32 = ES.window_stencil_d2(st32, Float32(u))
                for j in 1:P
                    max_e2_32 = max(max_e2_32, abs(Float64(d2_32[j]) - d2[j]))
                end
            end
            @test max_e0 < 1e-10
            @test max_e1 < 5e-8
            @test max_e2 < 2e-5
            @test max_fd2 < 2e-6
            @test max_e2_32 < 2e-3
        end
    end

    @testset "3. BSplineWindow analytic (w, dw, d2w, d3w) FD & C³ continuity" begin
        for P in (5, 6, 7, 8)
            st = ES.BSplineStencil{P}()
            h = 1e-5
            max_e1 = 0.0; max_e2 = 0.0; max_e3 = 0.0
            for u in range(0.07, 1.93; length=37)
                k0, w, d1, d2, d3 = ES.window_stencil_d3(st, u)
                kp, wp, d1p, d2p, _ = ES.window_stencil_d3(st, u + h)
                km, wm, d1m, d2m, _ = ES.window_stencil_d3(st, u - h)
                # Moment identities
                @test isapprox(sum(w), 1.0; atol=1e-14)
                @test abs(sum(d1)) < 1e-13
                @test abs(sum(d2)) < 1e-12
                @test abs(sum(d3)) < 1e-11
                if kp == k0 && km == k0
                    for j in 1:P
                        max_e1 = max(max_e1, abs(d1[j] - (wp[j] - wm[j]) / (2h)))
                        max_e2 = max(max_e2, abs(d2[j] - (d1p[j] - d1m[j]) / (2h)))
                        max_e3 = max(max_e3, abs(d3[j] - (d2p[j] - d2m[j]) / (2h)))
                    end
                end
            end
            @test max_e1 < 1e-9
            @test max_e2 < 1e-8
            @test max_e3 < 1e-7
            # Verify C³ continuity of d3 across integer knot u = 1.0
            eps_u = 1e-8
            kl, _, _, _, d3l = ES.window_stencil_d3(st, 1.0 - eps_u)
            kr, _, _, _, d3r = ES.window_stencil_d3(st, 1.0 + eps_u)
            for node in (kl):(kr + P - 1)
                vl = (kl <= node <= kl + P - 1) ? d3l[node - kl + 1] : 0.0
                vr = (kr <= node <= kr + P - 1) ? d3r[node - kr + 1] : 0.0
                @test abs(vl - vr) < 1e-5
            end
        end
    end

    @testset "4. B4ProlateWindow (P ∈ 6..10): C⁴ smoothness, moments & septic Hermite LUT" begin
        for P in (6, 7, 8, 9, 10)
            w = ES.B4ProlateWindow(P, 1e-4)
            @test ES.window_order(w) == P
            @test isapprox(ES.prolate_window_transform(w, 0.0), 1.0; atol=1e-12)
            for n in 1:3
                @test abs(ES.prolate_window_transform(w, 2pi * n)) < 1e-15
            end
            # Exact vanishing at boundary |t| = P/2 through 4th derivative
            for d in 0:4
                @test ES.b4_window_eval(w, 0.5 * P; deriv=d) == 0.0
                @test abs(ES.b4_window_eval(w, 0.5 * P - 1e-9; deriv=d)) < 1e-7
            end
            # Exact host FD parity on d1..d3
            h = 1e-5
            for t in (0.13, 0.77, 1.42, 0.5 * P - 0.35)
                @test abs((ES.b4_window_eval(w, t + h; deriv=0) - ES.b4_window_eval(w, t - h; deriv=0)) / (2h) -
                          ES.b4_window_eval(w, t; deriv=1)) < 1e-9
                @test abs((ES.b4_window_eval(w, t + h; deriv=1) - ES.b4_window_eval(w, t - h; deriv=1)) / (2h) -
                          ES.b4_window_eval(w, t; deriv=2)) < 1e-8
                @test abs((ES.b4_window_eval(w, t + h; deriv=2) - ES.b4_window_eval(w, t - h; deriv=2)) / (2h) -
                          ES.b4_window_eval(w, t; deriv=3)) < 1e-7
            end
            # Septic Hermite LUT parity & exact charge/dipole/quadrupole/octupole conservation
            st64 = ES.host_piecewise_stencil(w, Float64; subintervals=32)
            st32 = ES.host_piecewise_stencil(w, Float32; subintervals=32)
            @test eltype(st64.tab) === NTuple{8,Float64}
            @test eltype(st32.tab) === NTuple{8,Float32}
            m2_ref = nothing
            max_m0 = 0.0; max_m1 = 0.0; max_m2_var = 0.0; max_m3 = 0.0
            max_e0 = 0.0; max_e3 = 0.0; max_e3_32 = 0.0
            for u in range(0.02, 1.98; length=41)
                k0, ws, d1, d2, d3 = ES.window_stencil_d3(st64, u)
                m0 = sum(ws)
                m1 = sum((k0 + j - 1 - u) * ws[j] for j in 1:P)
                m2 = sum((k0 + j - 1 - u)^2 * ws[j] for j in 1:P)
                m3 = sum((k0 + j - 1 - u)^3 * ws[j] for j in 1:P)
                m2_ref === nothing && (m2_ref = m2)
                max_m0 = max(max_m0, abs(m0 - 1.0))
                max_m1 = max(max_m1, abs(m1))
                max_m2_var = max(max_m2_var, abs(m2 - m2_ref))
                max_m3 = max(max_m3, abs(m3))
                for j in 0:(P - 1)
                    t = (k0 + j) - u
                    max_e0 = max(max_e0, abs(ws[j + 1] - ES.b4_window_eval(w, t; deriv=0)))
                    max_e3 = max(max_e3, abs(d3[j + 1] - (-ES.b4_window_eval(w, t; deriv=3))))
                end
                _, _, _, _, d3_32 = ES.window_stencil_d3(st32, Float32(u))
                for j in 1:P
                    max_e3_32 = max(max_e3_32, abs(Float64(d3_32[j]) - d3[j]))
                end
            end
            @test max_m0 < 1e-12
            @test max_m1 < 1e-12
            @test max_m2_var < 1e-11
            @test max_m3 < 1e-11
            @test max_e0 < 1e-11
            @test max_e3 < 2e-5
            @test max_e3_32 < 3e-5
            # Deconvolution, alias table & precision-aware selector
            D = ES.window_deconvolution(w, 16)
            U = ES.window_alias_table(w, 16, 2)
            @test length(D) == 16 && all(x -> isfinite(x) && x > 0.0, D)
            @test size(U) == (5, 16) && all(isfinite, U)
            w32 = ES.b4_window_for_precision(P, 1e-4, Float32)
            @test w32 isa ES.B4ProlateWindow
        end
    end

    @testset "5. Bare FieldGather & L=0/1/2 MultipoleMesh Exact FD Energy, Force & Torque Parity (CPU)" begin
        rng = MersenneTwister(20261301)
        box = (2.7, 2.9, 3.1)
        mesh = (10, 10, 10)
        G = _make_gaussian_influence(mesh, box, 1.3)
        N = 7
        rx = [0.2 + 2.3 * rand(rng) for _ in 1:N]
        ry = [0.2 + 2.5 * rand(rng) for _ in 1:N]
        rz = [0.2 + 2.7 * rand(rng) for _ in 1:N]
        q = randn(rng, N)
        q .-= sum(q) / N
        q[end] = 0.0  # explicit neutral probe site to test non-skipping field gather!
        mu = 0.25 .* randn(rng, 3, N)
        theta = 0.15 .* randn(rng, 6, N)

        # 5A. Bare FieldGather on neutral + charged sites matches FD of phi
        st_b2 = ES.host_piecewise_stencil(ES.B2ProlateWindow(5, 1e-4; degree=:quintic), Float64)
        rho0 = zeros(Float64, prod(mesh))
        ES.mesh_spread_multipole!(rho0, rx, ry, rz, q, nothing, nothing, box, mesh, st_b2)
        phi_grid = vec(_cpu_spectral_convolve(reshape(rho0, mesh), G))
        phi = zeros(Float64, N); Ex = zeros(Float64, N); Ey = zeros(Float64, N); Ez = zeros(Float64, N)
        ES.mesh_gather_field!(phi, Ex, Ey, Ez, phi_grid, rx, ry, rz, box, mesh, st_b2)
        @test phi[end] != 0.0 && (abs(Ex[end]) + abs(Ey[end]) + abs(Ez[end]) > 0.0)
        h = 1e-6
        for i in (1, N)
            rxp = copy(rx); rxp[i] += h; rxm = copy(rx); rxm[i] -= h
            pp = zeros(Float64, N); pm = zeros(Float64, N); dum = zeros(Float64, N)
            ES.mesh_gather_field!(pp, dum, dum, dum, phi_grid, rxp, ry, rz, box, mesh, st_b2)
            ES.mesh_gather_field!(pm, dum, dum, dum, phi_grid, rxm, ry, rz, box, mesh, st_b2)
            @test isapprox(Ex[i], -(pp[i] - pm[i]) / (2h); rtol=1e-8, atol=1e-10)
        end

        # 5B. Full L = 2 (monopole + dipole + quadrupole) FD force & torque parity
        # tested on BOTH B4ProlateWindow(6) and BSplineWindow(6)
        st_b4 = ES.host_piecewise_stencil(ES.B4ProlateWindow(6, 1e-4), Float64; subintervals=32)
        st_bs = ES.BSplineStencil{6}()
        @test_throws ArgumentError ES.mesh_spread_multipole!(zeros(Float64, prod(mesh)), rx, ry, rz, q, mu, theta, box, mesh, ES.BSplineStencil{4}())

        for (label, st) in (("B4ProlateWindow(6)", st_b4), ("BSplineWindow(6)", st_bs))
            function eval_system(rx_, ry_, rz_, q_, mu_, theta_)
                rho = zeros(Float64, prod(mesh))
                ES.mesh_spread_multipole!(rho, rx_, ry_, rz_, q_, mu_, theta_, box, mesh, st)
                pgrid = vec(_cpu_spectral_convolve(reshape(rho, mesh), G))
                U_grid = 0.5 * dot(rho, pgrid)
                ph = zeros(Float64, N); g1 = zeros(Float64, 3, N); g2 = zeros(Float64, 6, N); g3 = zeros(Float64, 10, N)
                ES.mesh_gather_multipole!(ph, g1, g2, g3, pgrid, rx_, ry_, rz_, box, mesh, st)
                Ep = zeros(Float64, N)
                fx = zeros(Float64, N); fy = zeros(Float64, N); fz = zeros(Float64, N)
                tx = zeros(Float64, N); ty = zeros(Float64, N); tz = zeros(Float64, N)
                ES.multipole_energy_forces_torques!(Ep, fx, fy, fz, tx, ty, tz, q_, mu_, theta_, ph, g1, g2, g3)
                return U_grid, sum(Ep), fx, fy, fz, tx, ty, tz
            end

            U_grid, U_site, fx, fy, fz, tx, ty, tz = eval_system(rx, ry, rz, q, mu, theta)
            # Adjoint identity: 1/2 <rho, Phi> == sum_i E_site_i
            @test isapprox(U_grid, U_site; rtol=1e-12, atol=1e-13)
            # Exact rigid-translation conservation: sum_i F_i matches -dU/d(shift)
            hs = 1e-6
            @test isapprox(sum(fx), -(eval_system(rx .+ hs, ry, rz, q, mu, theta)[1] -
                                      eval_system(rx .- hs, ry, rz, q, mu, theta)[1]) / (2hs); rtol=1e-7, atol=1e-9)
            @test isapprox(sum(fy), -(eval_system(rx, ry .+ hs, rz, q, mu, theta)[1] -
                                      eval_system(rx, ry .- hs, rz, q, mu, theta)[1]) / (2hs); rtol=1e-7, atol=1e-9)
            @test isapprox(sum(fz), -(eval_system(rx, ry, rz .+ hs, q, mu, theta)[1] -
                                      eval_system(rx, ry, rz .- hs, q, mu, theta)[1]) / (2hs); rtol=1e-7, atol=1e-9)

            # Finite-difference forces (every axis on sites 1, 3, 5)
            hf = 1e-6
            max_f_err = 0.0
            for i in (1, 3, 5)
                for (ax, arr, fcomp) in ((1, rx, fx[i]), (2, ry, fy[i]), (3, rz, fz[i]))
                    ap = copy(arr); ap[i] += hf
                    am = copy(arr); am[i] -= hf
                    Up = ax == 1 ? eval_system(ap, ry, rz, q, mu, theta)[1] :
                         ax == 2 ? eval_system(rx, ap, rz, q, mu, theta)[1] :
                                   eval_system(rx, ry, ap, q, mu, theta)[1]
                    Um = ax == 1 ? eval_system(am, ry, rz, q, mu, theta)[1] :
                         ax == 2 ? eval_system(rx, am, rz, q, mu, theta)[1] :
                                   eval_system(rx, ry, am, q, mu, theta)[1]
                    fd = -(Up - Um) / (2hf)
                    max_f_err = max(max_f_err, abs(fcomp - fd) / max(abs(fd), 1.0))
                end
            end
            @test max_f_err < 1e-8

            # Finite-difference torques via finite 3D rotation R(±dω) on μ and R Θ Rᵀ
            ht = 1e-6
            max_t_err = 0.0
            for i in (1, 2, 4)
                mu0 = mu[:, i]
                th0 = [theta[1, i] theta[4, i] theta[5, i];
                       theta[4, i] theta[2, i] theta[6, i];
                       theta[5, i] theta[6, i] theta[3, i]]
                for (ax, tcomp) in ((1, tx[i]), (2, ty[i]), (3, tz[i]))
                    Rp = _rot_matrix(ax, ht); Rm = _rot_matrix(ax, -ht)
                    mup = copy(mu); mum = copy(mu)
                    thp = copy(theta); thm = copy(theta)
                    mup[:, i] .= Rp * mu0; mum[:, i] .= Rm * mu0
                    Tp = Rp * th0 * transpose(Rp); Tm = Rm * th0 * transpose(Rm)
                    thp[:, i] .= (Tp[1,1], Tp[2,2], Tp[3,3], Tp[1,2], Tp[1,3], Tp[2,3])
                    thm[:, i] .= (Tm[1,1], Tm[2,2], Tm[3,3], Tm[1,2], Tm[1,3], Tm[2,3])
                    Up = eval_system(rx, ry, rz, q, mup, thp)[1]
                    Um = eval_system(rx, ry, rz, q, mum, thm)[1]
                    td = -(Up - Um) / (2ht)
                    max_t_err = max(max_t_err, abs(tcomp - td) / max(abs(td), 1.0))
                end
            end
            @test max_t_err < 1e-8
        end

        # 5C. L = 1 (charges + dipoles) on B2ProlateWindow(:quintic)
        rho1 = zeros(Float64, prod(mesh))
        ES.mesh_spread_multipole!(rho1, rx, ry, rz, q, mu, nothing, box, mesh, st_b2)
        pgrid1 = vec(_cpu_spectral_convolve(reshape(rho1, mesh), G))
        ph1 = zeros(Float64, N); g11 = zeros(Float64, 3, N); g21 = zeros(Float64, 6, N)
        ES.mesh_gather_multipole!(ph1, g11, g21, nothing, pgrid1, rx, ry, rz, box, mesh, st_b2)
        Ep1 = zeros(Float64, N); fx1 = zeros(Float64, N); fy1 = zeros(Float64, N); fz1 = zeros(Float64, N)
        tx1 = zeros(Float64, N); ty1 = zeros(Float64, N); tz1 = zeros(Float64, N)
        ES.multipole_energy_forces_torques!(Ep1, fx1, fy1, fz1, tx1, ty1, tz1, q, mu, nothing, ph1, g11, g21, nothing)
        @test isapprox(0.5 * dot(rho1, pgrid1), sum(Ep1); rtol=1e-12)
        # Scalar multipole_site_eft sanity check
        e_s, fx_s, fy_s, fz_s, tx_s, ty_s, tz_s = ES.multipole_site_eft(
            q[1], (mu[1,1], mu[2,1], mu[3,1]), nothing, ph1[1],
            (g11[1,1], g11[2,1], g11[3,1]), (g21[1,1], g21[2,1], g21[3,1], g21[4,1], g21[5,1], g21[6,1]), nothing)
        @test isapprox(e_s, Ep1[1]; atol=1e-14) && isapprox(fx_s, fx1[1]; atol=1e-14) && isapprox(tx_s, tx1[1]; atol=1e-14)
    end

    @testset "6. Component 7B: Rank-2 SVD C₆, DispersionSpec(lb_rank=2) & MultiMeshWorkspace" begin
        # Workspace type aliases & backward compatibility
        @test ES.DualMeshWorkspace{Float32} === ES.MultiMeshWorkspace{Float32,2}
        @test ES.DualMeshWorkspace{Float64} === ES.MultiMeshWorkspace{Float64,2}
        @test ES.TriMeshWorkspace{Float32} === ES.MultiMeshWorkspace{Float32,3}
        @test ES.TriMeshWorkspace{Float64} === ES.MultiMeshWorkspace{Float64,3}

        # DispersionSpec lb_rank validation
        sp_d = ES.FewestPSWFC2DispersionSplit(0.9, ES.fewest_pswf_c2_dispersion_shape(1e-4))
        w_d = ES.B2ProlateWindow(5, 1e-4)
        dspec1 = ES.DispersionSpec(; real_cutoff=0.9, split=sp_d, window=w_d, mesh=(24, 24, 24), influence=:c2_esp)
        dspec2 = ES.DispersionSpec(; real_cutoff=0.9, split=sp_d, window=w_d, mesh=(24, 24, 24), influence=:c2_esp, lb_rank=2)
        @test dspec1.lb_rank == 1
        @test dspec2.lb_rank == 2
        @test_throws ArgumentError ES.DispersionSpec(; real_cutoff=0.9, split=sp_d, window=w_d, mesh=(24, 24, 24), influence=:c2_esp, lb_rank=3)

        # Geometric mixing -> exact Rank-1 (effective_rank == 1, s6_2 == 0)
        s_geom = [0.5, 1.2, 2.3]
        c6_geom = s_geom * transpose(s_geom)
        d_geom = ES.dispersion_rank2_decomposition(c6_geom; counts=[100, 200, 300])
        @test d_geom.effective_rank == 1
        @test all(==(0.0), d_geom.s6_2)
        @test d_geom.rel_err_rank2 < 1e-13

        # Binary strongly size-asymmetric Lorentz-Berthelot mixture -> exact machine precision
        d_bin = ES.dispersion_rank2_from_lj([0.25, 0.50], [0.5, 1.5]; counts=[500, 500])
        @test d_bin.effective_rank == 2
        @test d_bin.sign2 == -1.0
        @test d_bin.rel_err_rank1 > 4e-3
        @test d_bin.rel_err_rank2 < 1e-13

        # Multi-species heterogeneous Lorentz-Berthelot mixture -> < 0.05% error
        sigs = [0.24, 0.31, 0.37, 0.45]
        epss = [0.15, 0.55, 0.90, 1.65]
        cnts = [400, 1200, 500, 250]
        d_mix = ES.dispersion_rank2_from_lj(sigs, epss; counts=cnts)
        @test d_mix.effective_rank == 2
        @test d_mix.sign2 == -1.0
        @test d_mix.rel_err_rank1 > 1e-2
        @test d_mix.rel_err_rank2 < 5e-4   # < 0.05%!
        c6_exact = [4.0 * sqrt(epss[a] * epss[b]) * (0.5 * (sigs[a] + sigs[b]))^6 for a in 1:4, b in 1:4]
        c6_rec = ES.dispersion_rank2_reconstruct(d_mix)
        @test size(c6_rec) == (4, 4)
        @test isapprox(c6_rec, transpose(c6_rec); atol=1e-15)

        # Absent active species projection stays finite and accurate (3 present types -> tiny 3rd singular value)
        d_abs = ES.dispersion_rank2_from_lj(sigs, epss; counts=[400, 1200, 0, 250])
        @test all(isfinite, d_abs.s6_1) && all(isfinite, d_abs.s6_2)
        @test d_abs.rel_err_rank2 < 1e-4

        # Verify Rank-2 self and zero-mode energies vs exact full-C6 sums
        typ = vcat(fill(1, 12), fill(2, 24), fill(3, 10), fill(4, 6))
        s1_atom = [d_mix.s6_1[t] for t in typ]
        s2_atom = [d_mix.s6_2[t] for t in typ]
        selfc = 1.75; zcoef = 2.4; V = 27.0
        e_self_exact = 0.5 * selfc * sum(c6_exact[t, t] for t in typ)
        e_self_r2 = ES.dispersion_rank2_self_energy(selfc, s1_atom, s2_atom, d_mix.sign2)
        @test abs(e_self_r2 - e_self_exact) / abs(e_self_exact) < 5e-4

        e_z0_exact = -(zcoef / V) * sum(c6_exact[ti, tj] for ti in typ, tj in typ)
        e_z0_r2 = ES.dispersion_rank2_zero_mode_energy(zcoef, s1_atom, s2_atom, d_mix.sign2, V)
        @test abs(e_z0_r2 - e_z0_exact) / abs(e_z0_exact) < 5e-4
    end

    @testset "7. Exported GPU API Method Signatures" begin
        @test hasmethod(ES.set_dynamic_weights!, Tuple{ES.ElectrostaticsSolver,Bool})
        @test hasmethod(ES.set_dynamic_weights!, Tuple{ES.DispersionSolver,Bool})
        @test !isempty(methods(ES.reciprocal_field!))
        @test !isempty(methods(ES.tri_mesh_transform!))
        @test !isempty(methods(ES.tri_mesh_gather!))
    end
end
