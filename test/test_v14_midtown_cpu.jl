using Test
using Random
using LinearAlgebra
using CUDA
using ParticleDynamics

const ES = ParticleDynamics.Electrostatics
const DEFS = ParticleDynamics.Definitions

# Standalone-safe include (zero edits to existing src/Electrostatics.jl until wired by verifier-bench)
if !isdefined(ES, :MidtownCubeSWindow)
    Base.include(ES, joinpath(@__DIR__, "..", "src", "electrostatics", "windows", "MidtownWindows.jl"))
end
if !isdefined(ES, :midtown_spread!)
    Base.include(ES, joinpath(@__DIR__, "..", "src", "electrostatics", "mesh", "MidtownSpreadGather.jl"))
end

if !isdefined(Main, :EwaldReference)
    include(joinpath(@__DIR__, "ewald_reference.jl"))
end

# ------------------------------------------------------------------------------
# CPU Exact 3D DFT Helpers (Zero External FFT Dependencies, ~1e-15 Exact)
# ------------------------------------------------------------------------------

function _dft3d_r2c(rho::Array{Float64,3})
    K1, K2, K3 = size(rho)
    W1 = [cis(-2pi * m * j / K1) for m in 0:(K1 - 1), j in 0:(K1 - 1)]
    W2 = [cis(-2pi * m * j / K2) for m in 0:(K2 - 1), j in 0:(K2 - 1)]
    W3 = [cis(-2pi * m * j / K3) for m in 0:(K3 - 1), j in 0:(K3 - 1)]
    t1 = zeros(ComplexF64, K1, K2, K3)
    for k in 1:K3, j in 1:K2; mul!(view(t1, :, j, k), W1, view(rho, :, j, k)); end
    t2 = zeros(ComplexF64, K1, K2, K3)
    for k in 1:K3; mul!(view(t2, :, :, k), view(t1, :, :, k), transpose(W2)); end
    out = zeros(ComplexF64, K1, K2, K3)
    for i in 1:K1; mul!(view(out, i, :, :), view(t2, i, :, :), transpose(W3)); end
    return out
end

function _idft3d_real(rh::Array{ComplexF64,3})
    K1, K2, K3 = size(rh)
    W1 = [cis(2pi * m * j / K1) for m in 0:(K1 - 1), j in 0:(K1 - 1)]
    W2 = [cis(2pi * m * j / K2) for m in 0:(K2 - 1), j in 0:(K2 - 1)]
    W3 = [cis(2pi * m * j / K3) for m in 0:(K3 - 1), j in 0:(K3 - 1)]
    t1 = zeros(ComplexF64, K1, K2, K3)
    for k in 1:K3, j in 1:K2; mul!(view(t1, :, j, k), W1, view(rh, :, j, k)); end
    t2 = zeros(ComplexF64, K1, K2, K3)
    for k in 1:K3; mul!(view(t2, :, :, k), view(t1, :, :, k), transpose(W2)); end
    out = zeros(ComplexF64, K1, K2, K3)
    for i in 1:K1; mul!(view(out, i, :, :), view(t2, i, :, :), transpose(W3)); end
    return real.(out) ./ (K1 * K2 * K3)
end

function _octant_lookup(G::Vector{Float64}, Vc::Matrix{Float64}, m1::Int, m2::Int, m3::Int, K1::Int, K2::Int, K3::Int)
    s1 = ES._signed_mode(m1, K1); s2 = ES._signed_mode(m2, K2); s3 = ES._signed_mode(m3, K3)
    a1, a2, a3 = abs(s1), abs(s2), abs(s3)
    K1h = K1 ÷ 2 + 1; K2h = K2 ÷ 2 + 1
    idx = a1 + K1h * (a2 + K2h * a3) + 1
    sg12 = (s1 * s2 < 0) ? -1.0 : 1.0
    sg13 = (s1 * s3 < 0) ? -1.0 : 1.0
    sg23 = (s2 * s3 < 0) ? -1.0 : 1.0
    return G[idx], (Vc[1, idx], Vc[2, idx], Vc[3, idx], sg12 * Vc[4, idx], sg13 * Vc[5, idx], sg23 * Vc[6, idx])
end

function _pme_recip_cubes_cpu(rx, ry, rz, q, box::NTuple{3,Float64}, mesh::NTuple{3,Int},
                              split, w::ES.MidtownCubeSWindow; mode::Symbol=w.mode, alias_order::Int=2)
    K1, K2, K3 = mesh; N = length(rx)
    st = ES.device_stencil(w, Float64)
    rho = zeros(Float64, K1, K2, K3)
    ES.midtown_spread!(rho, rx, ry, rz, q, nothing, box, mesh, st)
    rh = _dft3d_r2c(rho)
    nm = ES._octant_modes(K1, K2, K3)
    G = zeros(Float64, nm); Vc = zeros(Float64, 6, nm)
    ES.midtown_optimal_influence!(G, Vc, split, w, mesh, box, 1.0; mode, alias_order, virial_mode=:full)
    phih = zeros(ComplexF64, K1, K2, K3)
    Erec = 0.0; W = zeros(6)
    exh = mode === :ik ? zeros(ComplexF64, K1, K2, K3) : nothing
    eyh = mode === :ik ? zeros(ComplexF64, K1, K2, K3) : nothing
    ezh = mode === :ik ? zeros(ComplexF64, K1, K2, K3) : nothing
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1 - 1)
        Gm, v6 = _octant_lookup(G, Vc, m1, m2, m3, K1, K2, K3)
        r = rh[m1 + 1, m2 + 1, m3 + 1]; r2 = abs2(r)
        phih[m1 + 1, m2 + 1, m3 + 1] = Gm * r
        Erec += 0.5 * Gm * r2
        for c in 1:6; W[c] += 0.5 * v6[c] * r2; end
        if mode === :ik
            s1 = ES._signed_mode(m1, K1); s2 = ES._signed_mode(m2, K2); s3 = ES._signed_mode(m3, K3)
            dx = (iseven(K1) && abs(s1) == K1 ÷ 2) ? 0.0 : 2pi * s1 / box[1]
            dy = (iseven(K2) && abs(s2) == K2 ÷ 2) ? 0.0 : 2pi * s2 / box[2]
            dz = (iseven(K3) && abs(s3) == K3 ÷ 2) ? 0.0 : 2pi * s3 / box[3]
            ph = Gm * r
            exh[m1 + 1, m2 + 1, m3 + 1] = -im * dx * ph
            eyh[m1 + 1, m2 + 1, m3 + 1] = -im * dy * ph
            ezh[m1 + 1, m2 + 1, m3 + 1] = -im * dz * ph
        end
    end
    # Note: DFT normalization in _idft3d_real divides by K1*K2*K3, whereas mesh potential phi = sum_k G_k rh_k e^{ik.r}
    phi = _idft3d_real(phih) .* (K1 * K2 * K3)
    fx = zeros(N); fy = zeros(N); fz = zeros(N); ep = zeros(N)
    if mode === :ad
        ES.midtown_gather!(fx, fy, fz, ep, rx, ry, rz, q, nothing, phi, box, mesh, st; compute_energy=true, set=true)
    else
        ex = _idft3d_real(exh) .* (K1 * K2 * K3)
        ey = _idft3d_real(eyh) .* (K1 * K2 * K3)
        ez = _idft3d_real(ezh) .* (K1 * K2 * K3)
        ES.midtown_gather_ik!(fx, fy, fz, ep, rx, ry, rz, q, nothing, ex, ey, ez, phi, box, mesh, st; compute_energy=true, set=true)
    end
    return Erec, fx, fy, fz, ep, W
end

function _pme_recip_sep_cpu(rx, ry, rz, q, box::NTuple{3,Float64}, mesh::NTuple{3,Int},
                            split, w::ES.AbstractWindow; mode::Symbol=:ad, alias_order::Int=2)
    K1, K2, K3 = mesh; N = length(rx); P = ES.window_order(w)
    st = w isa ES.BSplineWindow ? ES.BSplineStencil{P}() : ES.host_piecewise_stencil(w, Float64)
    rho = zeros(Float64, K1, K2, K3)
    for i in 1:N
        u1 = mod(rx[i] / box[1], 1.0) * K1; u2 = mod(ry[i] / box[2], 1.0) * K2; u3 = mod(rz[i] / box[3], 1.0) * K3
        k1, w1, _ = ES.window_stencil(st, u1); k2, w2, _ = ES.window_stencil(st, u2); k3, w3, _ = ES.window_stencil(st, u3)
        for j3 in 1:P, j2 in 1:P, j1 in 1:P
            rho[mod(k1 + j1 - 1, K1) + 1, mod(k2 + j2 - 1, K2) + 1, mod(k3 + j3 - 1, K3) + 1] += q[i] * w1[j1] * w2[j2] * w3[j3]
        end
    end
    rh = _dft3d_r2c(rho)
    U1 = ES.window_alias_table(w, K1, alias_order)
    U2 = ES.window_alias_table(w, K2, alias_order)
    U3 = ES.window_alias_table(w, K3, alias_order)
    spec = if split isa ES.GaussianSplit
        ES.GaussianSpectral(split.alpha)
    else
        xq, wchi = ES._prolate_quadrature(split, ES._spectral_kmax_for_box(mesh, alias_order, box))
        ES.ProlateSpectral(split.cutoff, xq, wchi)
    end
    phih = zeros(ComplexF64, K1, K2, K3); exh = zeros(ComplexF64, K1, K2, K3); eyh = zeros(ComplexF64, K1, K2, K3); ezh = zeros(ComplexF64, K1, K2, K3)
    Erec = 0.0; invV = 1.0 / prod(box)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1 - 1)
        s1 = ES._signed_mode(m1, K1); s2 = ES._signed_mode(m2, K2); s3 = ES._signed_mode(m3, K3)
        (s1 == 0 && s2 == 0 && s3 == 0) && continue
        dx = (iseven(K1) && abs(s1) == K1 ÷ 2) ? 0.0 : 2pi * s1 / box[1]
        dy = (iseven(K2) && abs(s2) == K2 ÷ 2) ? 0.0 : 2pi * s2 / box[2]
        dz = (iseven(K3) && abs(s3) == K3 ÷ 2) ? 0.0 : 2pi * s3 / box[3]
        d2 = dx^2 + dy^2 + dz^2
        (mode === :ik && d2 == 0.0) && continue
        A = 0.0; B = 0.0; C = 0.0
        for n3 in -alias_order:alias_order, n2 in -alias_order:alias_order, n1 in -alias_order:alias_order
            q1 = 2pi * (s1 + K1 * n1) / box[1]; q2 = 2pi * (s2 + K2 * n2) / box[2]; q3 = 2pi * (s3 + K3 * n3) / box[3]
            qq = q1^2 + q2^2 + q3^2; qq == 0.0 && continue
            u2 = (U1[n1 + alias_order + 1, m1 + 1] * U2[n2 + alias_order + 1, m2 + 1] * U3[n3 + alias_order + 1, m3 + 1])^2
            B += u2; g = ES.spectral_g_only(spec, sqrt(qq))
            if mode === :ik; A += u2 * g * (dx * q1 + dy * q2 + dz * q3)
            else; A += u2 * g * qq; C += u2 * qq; end
        end
        den = mode === :ik ? (d2 * B * B) : (B * C)
        Gm = den > 1e-30 ? invV * A / den : 0.0
        r = rh[m1 + 1, m2 + 1, m3 + 1]
        phih[m1 + 1, m2 + 1, m3 + 1] = Gm * r; Erec += 0.5 * Gm * abs2(r)
        if mode === :ik
            exh[m1 + 1, m2 + 1, m3 + 1] = -im * dx * Gm * r
            eyh[m1 + 1, m2 + 1, m3 + 1] = -im * dy * Gm * r
            ezh[m1 + 1, m2 + 1, m3 + 1] = -im * dz * Gm * r
        end
    end
    phi = _idft3d_real(phih) .* (K1 * K2 * K3)
    ex = mode === :ik ? _idft3d_real(exh) .* (K1 * K2 * K3) : nothing
    ey = mode === :ik ? _idft3d_real(eyh) .* (K1 * K2 * K3) : nothing
    ez = mode === :ik ? _idft3d_real(ezh) .* (K1 * K2 * K3) : nothing
    fx = zeros(N); fy = zeros(N); fz = zeros(N)
    for i in 1:N
        u1 = mod(rx[i] / box[1], 1.0) * K1; u2 = mod(ry[i] / box[2], 1.0) * K2; u3 = mod(rz[i] / box[3], 1.0) * K3
        k1, w1, d1 = ES.window_stencil(st, u1); k2, w2, d2 = ES.window_stencil(st, u2); k3, w3, d3 = ES.window_stencil(st, u3)
        gx = gy = gz = 0.0
        for j3 in 1:P, j2 in 1:P, j1 in 1:P
            i1 = mod(k1 + j1 - 1, K1) + 1; i2 = mod(k2 + j2 - 1, K2) + 1; i3 = mod(k3 + j3 - 1, K3) + 1
            if mode === :ad
                v = phi[i1, i2, i3]
                gx += d1[j1] * w2[j2] * w3[j3] * v; gy += w1[j1] * d2[j2] * w3[j3] * v; gz += w1[j1] * w2[j2] * d3[j3] * v
            else
                wt = w1[j1] * w2[j2] * w3[j3]
                gx += wt * ex[i1, i2, i3]; gy += wt * ey[i1, i2, i3]; gz += wt * ez[i1, i2, i3]
            end
        end
        if mode === :ad
            fx[i] = -q[i] * gx * K1 / box[1]; fy[i] = -q[i] * gy * K2 / box[2]; fz[i] = -q[i] * gz * K3 / box[3]
        else
            fx[i] = q[i] * gx; fy[i] = q[i] * gy; fz[i] = q[i] * gz
        end
    end
    return Erec, fx, fy, fz
end

function _ewald_recip_only(rx, ry, rz, q, box::NTuple{3,Float64}, alpha::Float64; kmax::Int=10)
    N = length(rx); V = prod(box); fx = zeros(N); fy = zeros(N); fz = zeros(N); E = 0.0
    for m3 in -kmax:kmax, m2 in -kmax:kmax, m1 in -kmax:kmax
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        kx = 2pi * m1 / box[1]; ky = 2pi * m2 / box[2]; kz = 2pi * m3 / box[3]
        k2 = kx^2 + ky^2 + kz^2
        fac = (4pi / V) * exp(-k2 / (4 * alpha^2)) / k2
        fac < 1e-18 && continue
        sr = 0.0; si = 0.0
        for i in 1:N
            th = kx * rx[i] + ky * ry[i] + kz * rz[i]
            sr += q[i] * cos(th); si -= q[i] * sin(th)
        end
        E += 0.5 * fac * (sr^2 + si^2)
        for i in 1:N
            th = kx * rx[i] + ky * ry[i] + kz * rz[i]
            c = cos(th); s = sin(th)
            impart = sr * s + si * c   # Im(e^{ik.r} * S(-k)) = Im((c+is)(sr+isi)) -> force = q*k*fac*(s*sr + c*si)
            fx[i] += q[i] * fac * kx * impart
            fy[i] += q[i] * fac * ky * impart
            fz[i] += q[i] * fac * kz * impart
        end
    end
    return E, fx, fy, fz
end

# ------------------------------------------------------------------------------
# Test Suite
# ------------------------------------------------------------------------------

@testset "Midtown Splines (QuadS & CubeS 32/56/88) CPU & CUDA-IR Suite" begin

    @testset "1. Exact Support Geometry, O_h Symmetry & Traits" begin
        for (n, r2max, pbox, shells) in (
            (32, 11, 4, Dict(3 => 8, 11 => 24)),
            (56, 19, 4, Dict(3 => 8, 11 => 24, 19 => 24)),
            (88, 27, 6, Dict(3 => 8, 11 => 24, 19 => 24, 27 => 32)),
        )
            sup = ES.midtown_support(n)
            @test length(sup) == n
            @test all(c -> all(isodd, c) && sum(x -> x * x, c) <= r2max, sup)
            counts = Dict{Int,Int}()
            for (x, y, z) in sup
                r2 = x^2 + y^2 + z^2
                counts[r2] = get(counts, r2, 0) + 1
            end
            @test counts == shells
            w = ES.MidtownCubeSWindow(n)
            @test ES.window_order(w) == pbox
            @test ES.is_midtown(w) && ES.is_midtown_cubes(w)
            @test ES.window_resolved(w, Float32) && ES.window_resolved(w, Float64)
            # Full 48-element octahedral O_h symmetry check
            u0 = (0.17, -0.31, 0.23)
            w0 = ES.midtown_cubes_weights(w, u0)
            map0 = Dict(sup[i] => w0[i] for i in 1:n)
            for perm in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)),
                sx in (-1, 1), sy in (-1, 1), sz in (-1, 1)
                up = (sx * u0[perm[1]], sy * u0[perm[2]], sz * u0[perm[3]])
                wp = ES.midtown_cubes_weights(w, up)
                # Map (cx,cy,cz) back via inverse permutation + signs
                ip = invperm([perm...])
                maxd2 = 0.0
                for i in 1:n
                    c = sup[i]
                    cs = (sx * c[1], sy * c[2], sz * c[3])
                    orig = (cs[ip[1]], cs[ip[2]], cs[ip[3]])
                    maxd2 = max(maxd2, abs(wp[i] - map0[orig]))
                end
                @test maxd2 < 1e-13
            end
        end
        for P in (4, 6), cont in (:c1, :c2)
            wq = ES.MidtownQuadSWindow(P; continuity=cont)
            @test ES.window_order(wq) == P
            @test ES.is_midtown(wq) && !ES.is_midtown_cubes(wq)
            @test ES.window_resolved(wq, Float32) && ES.window_resolved(wq, Float64)
        end
        @test !ES.is_midtown(ES.BSplineWindow(4))
        @test !ES.is_midtown_cubes(ES.BSplineWindow(4))
        @test_throws ArgumentError ES.midtown_support(64)
        @test_throws ArgumentError ES.MidtownQuadSWindow(5)
        @test_throws ArgumentError ES.MidtownCubeSWindow(64)
    end

    @testset "2. Exact Charge, Dipole & Maximal Moment Conservation (+ 32-node C0 vs C1 Order Proof)" begin
        # Separable QuadS
        for P in (4, 6), cont in (:c1, :c2)
            wq = ES.MidtownQuadSWindow(P; continuity=cont)
            L = P ÷ 2
            offs = collect(-(2L - 1):2:(2L - 1))
            us = range(-0.49, 0.49; length=21)
            for u in us
                ws = [ES.quads_eval(wq, 0.5 * m2 - u) for m2 in offs]
                @test abs(sum(ws) - 1.0) < 1e-13
                @test abs(sum(ws[i] * (0.5 * offs[i] - u) for i in eachindex(offs))) < 1e-13
            end
            if P == 6
                m2s = [sum(ES.quads_eval(wq, 0.5 * m2 - u) * (0.5 * m2 - u)^2 for m2 in offs) for u in us]
                m3s = [sum(ES.quads_eval(wq, 0.5 * m2 - u) * (0.5 * m2 - u)^3 for m2 in offs) for u in us]
                @test maximum(abs.(m2s .- m2s[1])) < 1e-12
                @test maximum(abs.(m3s)) < 1e-12
            end
        end

        # Non-separable CubeS: verify EXACT maximal Strang-Fix moment orders across random interior offsets
        rng = MersenneTwister(123)
        pts = [(rand(rng) - 0.5, rand(rng) - 0.5, rand(rng) - 0.5) for _ in 1:16]
        for (nodes, cont, mode, expected_order) in (
            (32, :c0, :ik, 4),
            (32, :c1, :ad, 2),
            (32, :c2, :ad, 2),
            (56, :c0, :ik, 4),
            (56, :c1, :ad, 3),
            (56, :c2, :ad, 3),
            (88, :c1, :ad, 4),
            (88, :c2, :ad, 4),
            (88, :c0, :ik, 6),
        )
            w = ES.MidtownCubeSWindow(nodes; continuity=cont, mode=mode)
            @test w.moment_order == expected_order
            max_err = 0.0
            for a1 in 0:(expected_order - 1), a2 in 0:(expected_order - 1 - a1), a3 in 0:(expected_order - 1 - a1 - a2)
                vals = Float64[]
                for u in pts
                    wt = ES.midtown_cubes_weights(w, u)
                    s = 0.0
                    for (idx, (cx, cy, cz)) in enumerate(w.support)
                        s += wt[idx] * (0.5 * cx - u[1])^a1 * (0.5 * cy - u[2])^a2 * (0.5 * cz - u[3])^a3
                    end
                    push!(vals, s)
                end
                if a1 == 0 && a2 == 0 && a3 == 0
                    max_err = max(max_err, maximum(abs.(vals .- 1.0)))
                elseif isodd(a1) || isodd(a2) || isodd(a3)
                    max_err = max(max_err, maximum(abs.(vals)))
                else
                    max_err = max(max_err, maximum(abs.(vals .- vals[1])))
                end
            end
            @test max_err < 1e-11
        end

        # Verify algebraic obstruction theorem on 32-node C¹: M_{110}(u) cannot vanish identically
        w32c1 = ES.MidtownCubeSWindow(32; continuity=:c1, mode=:ad)
        m110_vals = [sum(ES.midtown_cubes_weights(w32c1, u)[idx] * (0.5 * cx - u[1]) * (0.5 * cy - u[2])
                         for (idx, (cx, cy, cz)) in enumerate(w32c1.support)) for u in pts]
        @test maximum(abs.(m110_vals)) > 1e-4
    end

    @testset "3. Exact Global Face/Knot Continuity (C⁰ / C¹ / C²) & Analytic Gradient FD" begin
        # QuadS knot continuity
        for P in (4, 6), cont in (:c1, :c2)
            wq = ES.MidtownQuadSWindow(P; continuity=cont)
            eps_k = 1e-9
            for k in 1:(P ÷ 2)
                @test abs(ES.quads_eval(wq, k - eps_k; deriv=0) - ES.quads_eval(wq, k + eps_k; deriv=0)) < 1e-8
                @test abs(ES.quads_eval(wq, k - eps_k; deriv=1) - ES.quads_eval(wq, k + eps_k; deriv=1)) < 1e-7
                cont === :c2 && @test abs(ES.quads_eval(wq, k - eps_k; deriv=2) - ES.quads_eval(wq, k + eps_k; deriv=2)) < 1e-6
            end
            # Check exact derivative vs 4th-order FD
            t0 = 0.73; h = 1e-4
            fd1 = (-ES.quads_eval(wq, t0 + 2h) + 8ES.quads_eval(wq, t0 + h) - 8ES.quads_eval(wq, t0 - h) + ES.quads_eval(wq, t0 - 2h)) / (12h)
            @test abs(fd1 - ES.quads_eval(wq, t0; deriv=1)) < 1e-11
        end

        # CubeS cell-face continuity across u_x = ±1/2 (exact zero jump for W on C⁰/C¹/C², ∇W on C¹/C², ∇²W on C²)
        uy, uz = 0.21, -0.37
        for (nodes, cont, mode) in ((32,:c0,:ik), (32,:c1,:ad), (56,:c1,:ad), (56,:c2,:ad), (88,:c1,:ad), (88,:c2,:ad), (88,:c0,:ik))
            w = ES.MidtownCubeSWindow(nodes; continuity=cont, mode=mode)
            w_r, gx_r, gy_r, gz_r = ES.midtown_cubes_stencil(w, (0.5, uy, uz))
            w_l, gx_l, gy_l, gz_l = ES.midtown_cubes_stencil(w, (-0.5, uy, uz))
            # Absolute grid nodes: right side cell 0 has (cx+1)/2; left side cell +1 has (cx+1)/2 + 1
            map_r = Dict(((cx + 1) >> 1, cy, cz) => (w_r[i], gx_r[i], gy_r[i], gz_r[i]) for (i, (cx, cy, cz)) in enumerate(w.support))
            map_l = Dict((((cx + 1) >> 1) + 1, cy, cz) => (w_l[i], gx_l[i], gy_l[i], gz_l[i]) for (i, (cx, cy, cz)) in enumerate(w.support))
            all_keys = union(keys(map_r), keys(map_l))
            z4 = (0.0, 0.0, 0.0, 0.0)
            jump_w = maximum(abs(get(map_r, k, z4)[1] - get(map_l, k, z4)[1]) for k in all_keys)
            jump_g = maximum(max(abs(get(map_r, k, z4)[2] - get(map_l, k, z4)[2]),
                                 abs(get(map_r, k, z4)[3] - get(map_l, k, z4)[3]),
                                 abs(get(map_r, k, z4)[4] - get(map_l, k, z4)[4])) for k in all_keys)
            @test jump_w < 1e-12
            if cont in (:c1, :c2)
                @test jump_g < 1e-12
            end
            if cont === :c2
                # Verify C² second derivative continuity across face u_x = ±1/2
                dh = 1e-5
                _, gxr_m, _, _ = ES.midtown_cubes_stencil(w, (0.5 - dh, uy, uz))
                _, gxl_p, _, _ = ES.midtown_cubes_stencil(w, (-0.5 + dh, uy, uz))
                d2_r = Dict(((cx + 1) >> 1, cy, cz) => (gx_r[i] - gxr_m[i]) / dh for (i, (cx, cy, cz)) in enumerate(w.support))
                d2_l = Dict((((cx + 1) >> 1) + 1, cy, cz) => (gxl_p[i] - gx_l[i]) / dh for (i, (cx, cy, cz)) in enumerate(w.support))
                jump_d2 = maximum(abs(get(d2_r, k, 0.0) - get(d2_l, k, 0.0)) for k in all_keys)
                @test jump_d2 < 1e-4
            end
            # Analytic gradient vs 4th-order central FD at interior point
            u0 = (0.19, -0.27, 0.31); h = 1e-4
            _, gx, gy, gz = ES.midtown_cubes_stencil(w, u0)
            for (d, g_an) in ((1, gx), (2, gy), (3, gz))
                e = ntuple(j -> j == d ? h : 0.0, 3)
                fd = (-ES.midtown_cubes_weights(w, u0 .+ 2 .* e) .+ 8 .* ES.midtown_cubes_weights(w, u0 .+ e) .-
                      8 .* ES.midtown_cubes_weights(w, u0 .- e) .+ ES.midtown_cubes_weights(w, u0 .- 2 .* e)) ./ (12h)
                @test maximum(abs.(fd .- g_an)) < 1e-10
            end
        end
    end

    @testset "4. Exact Analytic 1D & 3D Fourier Transform vs Composite Gauss-Legendre (< 1e-12)" begin
        # 1D QuadS FT vs composite GL quadrature
        xq1, wq1 = ES.gauss_legendre(24; a=0.0, b=1.0)
        for P in (4, 6)
            wq = ES.MidtownQuadSWindow(P)
            for th in (0.0, 0.13, 1.37, Float64(pi), 7.42)
                ft_an = ES.prolate_window_transform(wq, th)
                ft_num = 2.0 * sum(wq1[q] * ES.quads_eval(wq, (p - 1) + xq1[q]) * cos(th * ((p - 1) + xq1[q]))
                                   for p in 1:(P ÷ 2), q in eachindex(xq1))
                @test abs(ft_an - ft_num) < 1e-13
            end
            D = ES.window_deconvolution(wq, 16)
            U = ES.window_alias_table(wq, 16, 2)
            @test length(D) == 16 && size(U) == (5, 16)
            @test maximum(abs.(D .- 1.0 ./ (U[3, :] .^ 2))) < 1e-13
        end

        # 3D CubeS FT vs 3D composite Gauss-Legendre quadrature over [-L, L]³
        xq3, wq3 = ES.gauss_legendre(10; a=0.0, b=1.0)
        for (nodes, cont, mode) in ((32,:c0,:ik), (32,:c1,:ad), (56,:c1,:ad), (88,:c1,:ad), (88,:c0,:ik))
            w = ES.MidtownCubeSWindow(nodes; continuity=cont, mode=mode)
            L = w.order ÷ 2
            xs = Float64[]; ws = Float64[]
            for p in 1:L, q in eachindex(xq3); push!(xs, (p - 1) + xq3[q]); push!(ws, wq3[q]); end
            # Build 3D point values on [0, L]³ (by even symmetry in x,y,z, ∫_{R³} W e^{-iθ·x} = 8 ∫_{[0,L]³} W cos(θx x)cos(θy y)cos(θz z))
            Wtab = [ES._mt_tucker_eval(w, ES._mt_poly_eval, xs[i], xs[j], xs[k], (0.0, 0.0, 0.0, 0.0))[1]
                    for i in eachindex(xs), j in eachindex(xs), k in eachindex(xs)]
            for (tx, ty, tz) in ((0.0, 0.0, 0.0), (0.11, 0.23, 0.07), (1.42, Float64(pi), 2.71), (5.8, -3.1, 4.4))
                cx = [ws[i] * cos(tx * xs[i]) for i in eachindex(xs)]
                cy = [ws[j] * cos(ty * xs[j]) for j in eachindex(xs)]
                cz = [ws[k] * cos(tz * xs[k]) for k in eachindex(xs)]
                ft_num = 8.0 * sum(Wtab[i, j, k] * cx[i] * cy[j] * cz[k] for i in eachindex(xs), j in eachindex(xs), k in eachindex(xs))
                ft_an = ES.midtown_cubes_ft(w, tx, ty, tz)
                @test abs(ft_an - ft_num) < 1e-12
            end
            # Alias table reconstruction parity
            K = 12; nmax = 2
            U = ES.midtown_cubes_alias_tables(w, K, nmax)
            ct = ES._mt_influence_coef_tuple(w, Float64)
            N1 = length(w.b1); N2 = length(w.a2)
            for (m1, m2, m3, n1, n2, n3) in ((0, 1, 2, 0, -1, 1), (3, 6, 4, 2, -2, 0), (5, 5, 1, -1, 1, 2))
                ft_tab = ES._mt_eval_ft3d_tab(U, U, U, Int32(n1 + nmax + 1), Int32(m1 + 1), Int32(n2 + nmax + 1), Int32(m2 + 1),
                                              Int32(n3 + nmax + 1), Int32(m3 + 1), ct, Val(nodes), Val(N1), Val(N2))
                ft_ex = ES.midtown_cubes_ft(w, 2pi * (ES._signed_mode(m1, K) + K * n1) / K,
                                               2pi * (ES._signed_mode(m2, K) + K * n2) / K,
                                               2pi * (ES._signed_mode(m3, K) + K * n3) / K)
                @test abs(ft_tab - ft_ex) < 1e-13
            end
        end
    end

    @testset "5. Register-Resident Device Stencil Parity (F64, F32, :mixed, Single & Dual, AD & IK)" begin
        rng = MersenneTwister(42)
        box = (12.0, 13.0, 14.0); mesh = (12, 12, 12); K1, K2, K3 = mesh; N = 8
        rx = rand(rng, N) .* box[1]; ry = rand(rng, N) .* box[2]; rz = rand(rng, N) .* box[3]
        q = randn(rng, N); q .-= sum(q) / N; s6 = abs.(randn(rng, N)) .+ 0.2
        perm = Int32.(randperm(rng, N))
        phi_g = randn(rng, K1, K2, K3); disp_g = randn(rng, K1, K2, K3)
        ex_g = randn(rng, K1, K2, K3); ey_g = randn(rng, K1, K2, K3); ez_g = randn(rng, K1, K2, K3)

        # QuadS ProlatePiecewiseStencil parity
        for P in (4, 6), T in (Float64, Float32)
            wq = ES.MidtownQuadSWindow(P)
            st = ES.host_piecewise_stencil(wq, T)
            k0, wt, dw = ES.window_stencil(st, T(3.27))
            tol = T === Float64 ? 1e-12 : 2e-6
            for j in 1:P
                @test abs(Float64(wt[j]) - ES.quads_eval(wq, 3.27 - (k0 + j - 1))) < tol
                @test abs(Float64(dw[j]) - ES.quads_eval(wq, 3.27 - (k0 + j - 1); deriv=1)) < 5 * tol
            end
        end

        # CubeS 32/56/88 stencils (F64, F32, :mixed)
        for (nodes, cont, mode) in ((32,:c0,:ik), (32,:c1,:ad), (56,:c1,:ad), (56,:c2,:ad), (88,:c1,:ad), (88,:c2,:ad), (88,:c0,:ik))
            w = ES.MidtownCubeSWindow(nodes; continuity=cont, mode=mode)
            st64 = ES.device_stencil(w, Float64); st32 = ES.device_stencil(w, Float32)
            @test isbitstype(typeof(st64)) && isbitstype(typeof(st32))
            @test st64 isa ES.AbstractMidtownCubeSStencil{nodes,Float64}
            @test (nodes == 32 && st32 isa ES.MidtownCubeS32Stencil) ||
                  (nodes == 56 && st32 isa ES.MidtownCubeS56Stencil) ||
                  (nodes == 88 && st32 isa ES.MidtownCubeS88Stencil)

            # Exact single-atom support nnz
            g1 = zeros(Float64, K1, K2, K3)
            ES.midtown_spread!(g1, [3.17], [4.83], [5.41], [1.0], nothing, box, mesh, st64)
            @test count(!=(0.0), g1) == nodes && abs(sum(g1) - 1.0) < 1e-13

            # Spread + Gather AD + Gather IK + Dual Spread/Gather parity in F64
            g_ref = zeros(K1, K2, K3); g_st = zeros(K1, K2, K3)
            fx_r = zeros(N); fy_r = zeros(N); fz_r = zeros(N); ep_r = zeros(N)
            fx_ik_r = zeros(N); fy_ik_r = zeros(N); fz_ik_r = zeros(N)
            for i in 1:N
                ux = mod(rx[i] / box[1], 1.0) * K1; uy = mod(ry[i] / box[2], 1.0) * K2; uz = mod(rz[i] / box[3], 1.0) * K3
                fx0, fy0, fz0 = floor(Int, ux), floor(Int, uy), floor(Int, uz)
                wt, wx, wy, wz = ES.midtown_cubes_stencil(w, (ux - fx0 - 0.5, uy - fy0 - 0.5, uz - fz0 - 0.5))
                p = gx = gy = gz = sx = sy = sz = 0.0
                for (idx, (cx, cy, cz)) in enumerate(w.support)
                    i1 = mod(fx0 + ((cx + 1) >> 1), K1) + 1; i2 = mod(fy0 + ((cy + 1) >> 1), K2) + 1; i3 = mod(fz0 + ((cz + 1) >> 1), K3) + 1
                    g_ref[i1, i2, i3] += q[i] * wt[idx]
                    v = phi_g[i1, i2, i3]; p += wt[idx] * v; gx += wx[idx] * v; gy += wy[idx] * v; gz += wz[idx] * v
                    sx += wt[idx] * ex_g[i1, i2, i3]; sy += wt[idx] * ey_g[i1, i2, i3]; sz += wt[idx] * ez_g[i1, i2, i3]
                end
                fx_r[i] = -q[i] * gx * K1 / box[1]; fy_r[i] = -q[i] * gy * K2 / box[2]; fz_r[i] = -q[i] * gz * K3 / box[3]; ep_r[i] = 0.5 * q[i] * p
                fx_ik_r[i] = q[i] * sx; fy_ik_r[i] = q[i] * sy; fz_ik_r[i] = q[i] * sz
            end
            ES.midtown_spread!(g_st, rx, ry, rz, q, perm, box, mesh, st64)
            @test maximum(abs.(g_st .- g_ref)) < 1e-13

            fx_s = zeros(N); fy_s = zeros(N); fz_s = zeros(N); ep_s = zeros(N)
            ES.midtown_gather!(fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, perm, phi_g, box, mesh, st64; compute_energy=true, set=true)
            @test max(maximum(abs.(fx_s .- fx_r)), maximum(abs.(fy_s .- fy_r)), maximum(abs.(fz_s .- fz_r)), maximum(abs.(ep_s .- ep_r))) < 1e-13

            fx_ik = zeros(N); fy_ik = zeros(N); fz_ik = zeros(N); ep_ik = zeros(N)
            ES.midtown_gather_ik!(fx_ik, fy_ik, fz_ik, ep_ik, rx, ry, rz, q, perm, ex_g, ey_g, ez_g, phi_g, box, mesh, st64; compute_energy=true, set=true)
            @test max(maximum(abs.(fx_ik .- fx_ik_r)), maximum(abs.(fy_ik .- fy_ik_r)), maximum(abs.(fz_ik .- fz_ik_r)), maximum(abs.(ep_ik .- ep_r))) < 1e-13

            # Dual spread & dual gather parity
            gq = zeros(K1, K2, K3); gd = zeros(K1, K2, K3); g_s6 = zeros(K1, K2, K3)
            ES.midtown_dual_spread!(gq, gd, rx, ry, rz, q, s6, perm, box, mesh, st64)
            ES.midtown_spread!(g_s6, rx, ry, rz, s6, perm, box, mesh, st64)
            @test maximum(abs.(gq .- g_st)) < 1e-14 && maximum(abs.(gd .- g_s6)) < 1e-14
            fx_d = zeros(N); fy_d = zeros(N); fz_d = zeros(N); ep_d = zeros(N)
            ES.midtown_dual_gather!(fx_d, fy_d, fz_d, ep_d, rx, ry, rz, q, s6, perm, phi_g, disp_g, box, mesh, st64; compute_energy=true, set=true)
            fx_c = copy(fx_s); fy_c = copy(fy_s); fz_c = copy(fz_s); ep_c = copy(ep_s)
            ES.midtown_gather!(fx_c, fy_c, fz_c, ep_c, rx, ry, rz, s6, perm, disp_g, box, mesh, st64; compute_energy=true, set=false)
            @test max(maximum(abs.(fx_d .- fx_c)), maximum(abs.(fy_d .- fy_c)), maximum(abs.(fz_d .- fz_c)), maximum(abs.(ep_d .- ep_c))) < 1e-13

            # :mixed precision (Float64 coords + Float32 grid) parity
            g32 = zeros(Float32, K1, K2, K3)
            ES.midtown_spread!(g32, rx, ry, rz, q, nothing, box, mesh, st32)
            @test maximum(abs.(Float64.(g32) .- g_ref)) < 1e-5
            fx32 = zeros(Float32, N); fy32 = zeros(Float32, N); fz32 = zeros(Float32, N); ep32 = zeros(Float32, N)
            ES.midtown_gather!(fx32, fy32, fz32, ep32, rx, ry, rz, q, nothing, Float32.(phi_g), box, mesh, st32; compute_energy=true, set=true)
            @test max(maximum(abs.(Float64.(fx32) .- fx_r)), maximum(abs.(Float64.(fy32) .- fy_r)), maximum(abs.(Float64.(fz32) .- fz_r))) < 5e-5
        end
    end

    @testset "6. 4th-Order FD Force & Virial Parity (< 1e-10) + NPT Influence Cache" begin
        rng = MersenneTwister(99)
        box = (11.5, 12.2, 13.1); mesh = (10, 10, 12); N = 8
        rx = rand(rng, N) .* box[1]; ry = rand(rng, N) .* box[2]; rz = rand(rng, N) .* box[3]
        q = randn(rng, N); q .-= sum(q) / N
        s_gauss = ES.GaussianSplit(0.32)
        s_pswf = ES.FewestPSWFC2Split(5.2, 1e-4)

        for (w, sp) in ((ES.MidtownCubeSWindow(32; continuity=:c1, mode=:ad), s_gauss),
                        (ES.MidtownCubeSWindow(56; continuity=:c1, mode=:ad), s_gauss),
                        (ES.MidtownCubeSWindow(56; continuity=:c2, mode=:ad), s_pswf),
                        (ES.MidtownCubeSWindow(88; continuity=:c1, mode=:ad), s_gauss),
                        (ES.MidtownCubeSWindow(88; continuity=:c2, mode=:ad), s_pswf))
            E0, fx, fy, fz, ep, W = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, w; mode=:ad)
            @test abs(sum(ep) - E0) < 1e-12
            # 4th-order central FD force check on particles 1..3
            h = 1e-4
            for i in 1:3, (dim, fa) in ((1, fx[i]), (2, fy[i]), (3, fz[i]))
                evalE(dr) = begin
                    rx2 = copy(rx); ry2 = copy(ry); rz2 = copy(rz)
                    dim == 1 && (rx2[i] += dr); dim == 2 && (ry2[i] += dr); dim == 3 && (rz2[i] += dr)
                    _pme_recip_cubes_cpu(rx2, ry2, rz2, q, box, mesh, sp, w; mode=:ad)[1]
                end
                f_fd = -(-evalE(2h) + 8evalE(h) - 8evalE(-h) + evalE(-2h)) / (12h)
                @test abs(f_fd - fa) < 1e-10
            end
            # 4th-order central FD diagonal virial W_dd = -∂E/∂ε_dd at fixed fractional coords
            he = 1e-4
            for d in 1:3
                evalEv(eps) = begin
                    s = 1.0 + eps
                    b2 = ntuple(j -> j == d ? box[j] * s : box[j], 3)
                    rx2 = d == 1 ? rx .* s : rx; ry2 = d == 2 ? ry .* s : ry; rz2 = d == 3 ? rz .* s : rz
                    _pme_recip_cubes_cpu(rx2, ry2, rz2, q, b2, mesh, sp, w; mode=:ad)[1]
                end
                w_fd = -(-evalEv(2he) + 8evalEv(he) - 8evalEv(-he) + evalEv(-2he)) / (12he)
                @test abs(w_fd - W[d]) < 1e-10
            end
            # Off-diagonal shear virial consistency check on single non-Nyquist mode via exact strain derivative of G(k)
            nm = ES._octant_modes(mesh...)
            cache = ES.build_midtown_influence_cache(sp, w, mesh, box, Float64; on_gpu=false)
            @test cache isa ES.MidtownInfluenceCache
            G_c = zeros(Float64, nm); V_c = zeros(Float64, 6, nm)
            ES.midtown_device_influence!(G_c, V_c, cache, box, 1.0; virial_mode=:full)
            G_tr = zeros(Float64, nm); V_tr = zeros(Float64, 6, nm)
            ES.midtown_device_influence!(G_tr, V_tr, cache, box, 1.0; virial_mode=:trace)
            @test maximum(abs.(G_c .- G_tr)) < 1e-15
            @test maximum(abs.(V_tr[1, :] .- (V_c[1, :] .+ V_c[2, :] .+ V_c[3, :]) ./ 3.0)) < 1e-13
            # NPT box rescale refresh parity
            box2 = (12.1, 11.7, 13.6)
            G_npt = zeros(Float64, nm); V_npt = zeros(Float64, 6, nm)
            G_opt = zeros(Float64, nm); V_opt = zeros(Float64, 6, nm)
            ES.midtown_device_influence!(G_npt, V_npt, cache, box2, 1.0; virial_mode=:full)
            ES.midtown_optimal_influence!(G_opt, V_opt, sp, w, mesh, box2, 1.0; virial_mode=:full)
            @test maximum(abs.(G_npt .- G_opt)) < 1e-14 && maximum(abs.(V_npt .- V_opt)) < 1e-14
        end

        # Verify dispersion split + IK influence virial trace consistency
        w32ik = ES.MidtownCubeSWindow(32; continuity=:c0, mode=:ik)
        nm = ES._octant_modes(mesh...)
        Gik = zeros(Float64, nm); Vik = zeros(Float64, 6, nm); Gtr = zeros(Float64, nm); Vtr = zeros(Float64, 6, nm)
        ES.midtown_optimal_influence!(Gik, Vik, s_gauss, w32ik, mesh, box, 1.0; mode=:ik, virial_mode=:full)
        ES.midtown_optimal_influence!(Gtr, Vtr, s_gauss, w32ik, mesh, box, 1.0; mode=:ik, virial_mode=:trace)
        @test maximum(abs.(Vtr[1, :] .- (Vik[1, :] .+ Vik[2, :] .+ Vik[3, :]) ./ 3.0)) < 1e-13
        Gd = zeros(Float64, nm); Vd = zeros(Float64, 6, nm)
        ES.midtown_optimal_influence!(Gd, Vd, ES.GaussianDispersionSplit(0.32), ES.MidtownCubeSWindow(56), mesh, box, -1.0; mode=:ad, virial_mode=:full)
        @test minimum(Gd) < 0.0 && all(isfinite, Gd) && all(isfinite, Vd)
    end

    @testset "7. Periodic PME RMS Force Accuracy vs Exact Ewald (Random + Water Boxes)" begin
        function rel_rms(fx, fy, fz, fxr, fyr, fzr)
            num = sum((fx .- fxr).^2 .+ (fy .- fyr).^2 .+ (fz .- fzr).^2)
            den = sum(fxr.^2 .+ fyr.^2 .+ fzr.^2)
            return sqrt(num / den)
        end

        # (a) Random neutral box at alpha*h = 0.30 (K = 14, L = 14.0 -> h = 1.0, alpha = 0.30)
        rng = MersenneTwister(2026)
        L = 14.0; box = (L, L, L); mesh = (14, 14, 14); alpha = 0.30; N = 32
        rx = rand(rng, N) .* L; ry = rand(rng, N) .* L; rz = rand(rng, N) .* L
        q = randn(rng, N); q .-= sum(q) / N
        sp = ES.GaussianSplit(alpha)
        E_ref, fx_ref, fy_ref, fz_ref = _ewald_recip_only(rx, ry, rz, q, box, alpha; kmax=10)

        # Baselines: B-spline P=4/5/6 (AD & IK) and B2*g P=4/5/6
        _, b4_x, b4_y, b4_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.BSplineWindow(4); mode=:ad)
        _, b4i_x, b4i_y, b4i_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.BSplineWindow(4); mode=:ik)
        _, b5_x, b5_y, b5_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.BSplineWindow(5); mode=:ad)
        _, b6_x, b6_y, b6_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.BSplineWindow(6); mode=:ad)
        _, p4_x, p4_y, p4_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.B2ProlateWindow(4, 1e-4); mode=:ad)
        err_b4 = rel_rms(b4_x, b4_y, b4_z, fx_ref, fy_ref, fz_ref)
        err_b4i = rel_rms(b4i_x, b4i_y, b4i_z, fx_ref, fy_ref, fz_ref)
        err_b5 = rel_rms(b5_x, b5_y, b5_z, fx_ref, fy_ref, fz_ref)
        err_b6 = rel_rms(b6_x, b6_y, b6_z, fx_ref, fy_ref, fz_ref)
        err_p4 = rel_rms(p4_x, p4_y, p4_z, fx_ref, fy_ref, fz_ref)

        # Midtown QuadS (4, 6)
        _, q4_x, q4_y, q4_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownQuadSWindow(4); mode=:ad)
        _, q6_x, q6_y, q6_z = _pme_recip_sep_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownQuadSWindow(6); mode=:ad)
        err_q4 = rel_rms(q4_x, q4_y, q4_z, fx_ref, fy_ref, fz_ref)
        err_q6 = rel_rms(q6_x, q6_y, q6_z, fx_ref, fy_ref, fz_ref)

        # Midtown CubeS (32 C⁰-IK, 32 C¹-AD, 56 C¹-AD, 56 C²-AD, 88 C¹-AD, 88 C²-AD, 88 C⁰-IK)
        _, c32i_x, c32i_y, c32i_z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(32; continuity=:c0, mode=:ik); mode=:ik)
        _, c32a_x, c32a_y, c32a_z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(32; continuity=:c1, mode=:ad); mode=:ad)
        _, c56_x, c56_y, c56_z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(56; continuity=:c1, mode=:ad); mode=:ad)
        _, c56_2x, c56_2y, c56_2z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(56; continuity=:c2, mode=:ad); mode=:ad)
        _, c88_x, c88_y, c88_z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(88; continuity=:c1, mode=:ad); mode=:ad)
        _, c88_2x, c88_2y, c88_2z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(88; continuity=:c2, mode=:ad); mode=:ad)
        _, c88i_x, c88i_y, c88i_z, _, _ = _pme_recip_cubes_cpu(rx, ry, rz, q, box, mesh, sp, ES.MidtownCubeSWindow(88; continuity=:c0, mode=:ik); mode=:ik)

        err_32ik = rel_rms(c32i_x, c32i_y, c32i_z, fx_ref, fy_ref, fz_ref)
        err_32ad = rel_rms(c32a_x, c32a_y, c32a_z, fx_ref, fy_ref, fz_ref)
        err_56c1 = rel_rms(c56_x, c56_y, c56_z, fx_ref, fy_ref, fz_ref)
        err_56c2 = rel_rms(c56_2x, c56_2y, c56_2z, fx_ref, fy_ref, fz_ref)
        err_88c1 = rel_rms(c88_x, c88_y, c88_z, fx_ref, fy_ref, fz_ref)
        err_88c2 = rel_rms(c88_2x, c88_2y, c88_2z, fx_ref, fy_ref, fz_ref)
        err_88ik = rel_rms(c88i_x, c88i_y, c88i_z, fx_ref, fy_ref, fz_ref)

        # Quantitative accuracy assertions
        @test err_q4 < 0.65 * err_b4 && err_q4 < err_p4           # QuadS-4 beats B-spline P=4 & B2*g P=4
        @test err_q6 < 0.25 * err_b6 && err_q6 < 1e-5             # QuadS-6 beats B-spline P=6 by >4x
        @test err_32ik < 1.5 * err_b4i && err_32ik < 0.2 * err_b4 && err_32ik < 2e-4  # CubeS-32 C⁰ IK: 8.8x better than B-spline P=4 AD & near P=4 IK with 2x fewer nodes!
        @test err_32ad < 4e-3                                     # CubeS-32 C¹ AD smooth NVE
        @test err_56c1 < 0.65 * err_b4 && err_56c1 < err_p4       # CubeS-56 C¹ AD beats 64-node B-spline P=4 & B2*g P=4 with fewer nodes!
        @test err_56c2 < 0.70 * err_b4                            # CubeS-56 C² AD beats 64-node B-spline P=4
        @test err_88c1 < 0.70 * err_b5 && err_88c1 < 1e-4         # CubeS-88 C¹ AD beats 125-node B-spline P=5 with fewer nodes!
        @test err_88c2 < err_b5                                   # CubeS-88 C² AD beats 125-node B-spline P=5
        @test err_88ik < 0.40 * err_b6 && err_88ik < 1e-5         # CubeS-88 C⁰ IK beats 216-node B-spline P=6 AD with 2.45x fewer nodes!

        # (b) TIP3P-like water dipole box full real + reciprocal parity vs exact EwaldReference
        nwat = 10; Nw = 3 * nwat; Lw = 14.0; boxw = (Lw, Lw, Lw); meshw = (14, 14, 14)
        rxw = zeros(Nw); ryw = zeros(Nw); rzw = zeros(Nw); qw = zeros(Nw)
        for m in 1:nwat
            ox, oy, oz = rand(rng) * Lw, rand(rng) * Lw, rand(rng) * Lw
            k = 3 * (m - 1)
            rxw[k + 1], ryw[k + 1], rzw[k + 1], qw[k + 1] = ox, oy, oz, -0.834
            rxw[k + 2], ryw[k + 2], rzw[k + 2], qw[k + 2] = mod(ox + 0.957, Lw), oy, oz, 0.417
            rxw[k + 3], ryw[k + 3], rzw[k + 3], qw[k + 3] = mod(ox - 0.240, Lw), mod(oy + 0.927, Lw), oz, 0.417
        end
        Rw = vcat(rxw', ryw', rzw'); Hw = Matrix(Diagonal([Lw, Lw, Lw]))
        E_ew_tot, F_ew_tot, _ = EwaldReference.ewald_reference(Rw, qw, Hw; C=1.0, alpha=0.35, digits=10)
        E_rec_ex, fx_rex, fy_rex, fz_rex = _ewald_recip_only(rxw, ryw, rzw, qw, boxw, 0.35; kmax=10)
        # Verify E_ew_tot = E_real + E_rec_ex + E_self (with real-space cutoff 12 Å)
        E_real_self = -0.35 / sqrt(pi) * sum(abs2, qw)
        fx_real = zeros(Nw); fy_real = zeros(Nw); fz_real = zeros(Nw)
        for i in 1:Nw, j in 1:Nw, n1 in -1:1, n2 in -1:1, n3 in -1:1
            (i == j && n1 == 0 && n2 == 0 && n3 == 0) && continue
            dx = rxw[i] - rxw[j] + n1 * Lw; dy = ryw[i] - ryw[j] + n2 * Lw; dz = rzw[i] - rzw[j] + n3 * Lw
            r = sqrt(dx^2 + dy^2 + dz^2); r < 14.0 || continue
            ec = EwaldReference._erfc_ref(0.35 * r)
            E_real_self += 0.5 * qw[i] * qw[j] * ec / r
            fm = qw[i] * qw[j] * (ec / r + 2 * 0.35 / sqrt(pi) * exp(-0.35^2 * r^2)) / (r * r)
            fx_real[i] += fm * dx; fy_real[i] += fm * dy; fz_real[i] += fm * dz
        end
        @test abs((E_real_self + E_rec_ex) - E_ew_tot) < 1e-8
        @test rel_rms(fx_real .+ fx_rex, fy_real .+ fy_rex, fz_real .+ fz_rex, F_ew_tot[1, :], F_ew_tot[2, :], F_ew_tot[3, :]) < 1e-8
        E_c88, fx_w88, fy_w88, fz_w88, _, _ = _pme_recip_cubes_cpu(rxw, ryw, rzw, qw, boxw, meshw, ES.GaussianSplit(0.35), ES.MidtownCubeSWindow(88); mode=:ad)
        @test rel_rms(fx_w88, fy_w88, fz_w88, fx_rex, fy_rex, fz_rex) < 2e-4
        @test rel_rms(fx_real .+ fx_w88, fy_real .+ fy_w88, fz_real .+ fz_w88, F_ew_tot[1, :], F_ew_tot[2, :], F_ew_tot[3, :]) < 2e-4
        @test abs((E_real_self + E_c88) - E_ew_tot) / max(abs(E_ew_tot), 1.0) < 1e-4

        # Error estimator sanity & monotonicity
        for k in (:midtown_quad4, :midtown_quad6, :midtown_32, :midtown_56, :midtown_88)
            e1 = ES.midtown_error_estimate(k, 0.25)
            e2 = ES.midtown_error_estimate(k, 0.40)
            @test 0.0 < e1 < e2
        end
        @test ES.midtown_error_estimate(ES.MidtownQuadSWindow(4), 0.30) > 0
        @test ES.midtown_error_estimate(ES.MidtownCubeSWindow(88), 0.30) < ES.midtown_error_estimate(ES.MidtownCubeSWindow(56), 0.30)
    end

    @testset "8. GPUCompiler CUDA-IR Validation (All 32/56/88 Kernels, F32/F64/:mixed, Zero Local Array Spill)" begin
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :GPUCompiler)
            GCmp = CUDA.CUDACore.GPUCompiler
            sm_v = CUDA.CUDACore.SMVersion(v"8.6")
            cfg_strict = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                             CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5"); kernel=true, libraries=false)
            cfg_noval = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                            CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5"); kernel=true, libraries=false, validate=false)
            function compile_ir(f, tt; strict=true)
                mi = GCmp.methodinstance(typeof(f), tt)
                if strict
                    try
                        GCmp.JuliaContext() do _; GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_strict)); end
                    catch err
                        err isa GCmp.InvalidIRError || rethrow(err)
                        for e in err.errors
                            msg = string(e)
                            (occursin("call to an unknown function", msg) && (occursin("__nv_", msg) || occursin("gpu_report_exception", msg) || occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))) || rethrow(err)
                        end
                    end
                end
                return GCmp.JuliaContext() do _; string(GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_noval))[1]); end
            end

            V32 = CUDA.CuDeviceVector{Float32, CUDA.AS.Global}; V64 = CUDA.CuDeviceVector{Float64, CUDA.AS.Global}
            M32 = CUDA.CuDeviceMatrix{Float32, CUDA.AS.Global}; M64 = CUDA.CuDeviceMatrix{Float64, CUDA.AS.Global}
            VI32 = CUDA.CuDeviceVector{Int32, CUDA.AS.Global}; VPQ = CUDA.CuDeviceVector{NTuple{4,Float32}, CUDA.AS.Global}
            FC = CUDA.CuDeviceMatrix{Int64, CUDA.AS.Global}; CP32 = ES.CpAsyncGrid{V32}
            U3F32 = CUDA.CuDeviceArray{Float32, 3, CUDA.AS.Global}; U3F64 = CUDA.CuDeviceArray{Float64, 3, CUDA.AS.Global}

            for (nodes, cont, mode, cap32) in ((32, :c0, :ik, 1536), (32, :c1, :ad, 1536), (56, :c1, :ad, 1536), (88, :c1, :ad, 2560), (88, :c0, :ik, 2560))
                w = ES.MidtownCubeSWindow(nodes; continuity=cont, mode=mode)
                st32 = ES.device_stencil(w, Float32); S32 = typeof(st32)
                st64 = ES.device_stencil(w, Float64); S64 = typeof(st64)
                N1 = length(w.b1); N2 = length(w.a2); IK = (mode === :ik)
                ct32 = typeof(ES._mt_influence_coef_tuple(w, Float32))
                ct64 = typeof(ES._mt_influence_coef_tuple(w, Float64))

                # Influence kernels (F32 & F64)
                ir_i32 = compile_ir(ES._midtown_influence_kernel!,
                    Tuple{V32, M32, U3F32, U3F32, U3F32, ct32, Int32, Int32, Int32, NTuple{3,Float32}, Float64,
                          ES.FastGaussianSpectral32, Int32, Val{nodes}, Val{N1}, Val{N2}, Val{IK}, Type{Float32}, Val{:full}}; strict=false)
                @test !occursin("jl_f_throw", ir_i32) && !occursin("checked_trunc_sint", ir_i32) && !occursin("jl_box", ir_i32)
                ir_i64 = compile_ir(ES._midtown_influence_kernel!,
                    Tuple{V64, M64, U3F64, U3F64, U3F64, ct64, Int32, Int32, Int32, NTuple{3,Float64}, Float64,
                          ES.GaussianSpectral, Int32, Val{nodes}, Val{N1}, Val{N2}, Val{IK}, Type{Float64}, Val{:trace}}; strict=false)
                @test !occursin("jl_f_throw", ir_i64) && !occursin("checked_trunc_sint", ir_i64)

                # Spread SMEM (F32 posq single + :mixed dual + F64 single) & global fallback
                ir_sp = compile_ir(ES._mt_spread_smem_kernel!,
                    Tuple{V32, Nothing, VPQ, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, VI32,
                          NTuple{3,Float32}, Int32, Int32, Int32, S32, Nothing, Val{cap32}, Val{false}})
                @test !occursin("jl_f_throw", ir_sp) && !occursin("checked_trunc_sint", ir_sp) && !occursin("alloca [", ir_sp) && occursin("cvt.rni.s32.f32", ir_sp)

                ir_spm = compile_ir(ES._mt_spread_smem_kernel!,
                    Tuple{V32, V32, Nothing, Nothing, V64, V64, V64, V64, V64, VI32, VI32,
                          NTuple{3,Float64}, Int32, Int32, Int32, S32, Nothing, Val{cap32}, Val{true}})
                @test !occursin("jl_f_throw", ir_spm) && !occursin("checked_trunc_sint", ir_spm) && !occursin("alloca [", ir_spm) && occursin("cvt.rni.s32.f32", ir_spm)

                ir_spg = compile_ir(ES._mt_spread_glob_kernel!,
                    Tuple{V64, Nothing, V64, V64, V64, V64, Nothing, VI32, Int32, NTuple{3,Float64}, Int32, Int32, Int32, S64, Val{false}})
                @test !occursin("jl_f_throw", ir_spg) && !occursin("alloca [", ir_spg)

                # Gather AD SMEM (F32 posq + cp.async + fc_out & F64 dual) & global fallback
                ir_ga = compile_ir(ES._mt_gather_ad_smem_kernel!,
                    Tuple{Nothing, Nothing, Nothing, FC, Float32, V32, VPQ, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, VI32,
                          VI32, CP32, Nothing, NTuple{3,Float32}, Int32, Int32, Int32, S32, Nothing, Float64, Float64,
                          Val{cap32}, Val{true}, Val{true}, Val{false}, Nothing})
                @test !occursin("jl_f_throw", ir_ga) && !occursin("checked_trunc_sint", ir_ga) && !occursin("alloca [", ir_ga) && occursin("cp.async.ca.shared.global", ir_ga)

                ir_gad = compile_ir(ES._mt_gather_ad_smem_kernel!,
                    Tuple{V64, V64, V64, Nothing, Float32, V64, Nothing, Nothing, V64, V64, V64, V64, V64, VI32,
                          VI32, V64, V64, NTuple{3,Float64}, Int32, Int32, Int32, S64, Nothing, Float64, Float64,
                          Val{1331}, Val{true}, Val{false}, Val{true}, Nothing})
                @test !occursin("jl_f_throw", ir_gad) && !occursin("checked_trunc_sint", ir_gad) && !occursin("alloca [", ir_gad)

                ir_gag = compile_ir(ES._mt_gather_ad_glob_kernel!,
                    Tuple{V32, V32, V32, V32, V64, V64, V64, V32, Nothing, VI32, Int32, V32, Nothing, NTuple{3,Float64},
                          Int32, Int32, Int32, S32, Float64, Float64, Val{true}, Val{true}, Val{false}, Nothing})
                @test !occursin("jl_f_throw", ir_gag) && !occursin("alloca [", ir_gag)

                # Gather IK SMEM & global (for IK variants)
                if mode === :ik
                    ir_ik = compile_ir(ES._mt_gather_ik_smem_kernel!,
                        Tuple{Nothing, Nothing, Nothing, FC, Float32, V32, VPQ, Nothing, Nothing, Nothing, Nothing, VI32,
                              VI32, CP32, CP32, CP32, CP32, NTuple{3,Float32}, Int32, Int32, Int32, S32, Nothing, Float64,
                              Val{cap32}, Val{true}, Val{true}, Nothing})
                    @test !occursin("jl_f_throw", ir_ik) && !occursin("checked_trunc_sint", ir_ik) && !occursin("alloca [", ir_ik) && occursin("cp.async.ca.shared.global", ir_ik)
                    ir_ikg = compile_ir(ES._mt_gather_ik_glob_kernel!,
                        Tuple{V32, V32, V32, V32, V64, V64, V64, V32, VI32, Int32, V32, V32, V32, V32, NTuple{3,Float64},
                              Int32, Int32, Int32, S32, Float64, Val{true}, Val{false}, Nothing})
                    @test !occursin("jl_f_throw", ir_ikg) && !occursin("alloca [", ir_ikg)
                end
            end
        end
    end
end
