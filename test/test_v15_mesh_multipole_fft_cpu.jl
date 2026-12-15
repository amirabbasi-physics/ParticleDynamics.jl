using Test
using LinearAlgebra
using Random
using CUDA
using ParticleDynamics

const Def = ParticleDynamics.Definitions
const ES = ParticleDynamics.Electrostatics

# Minimal duck-typed Fixed32 matrix mirroring ClusterPairs' Fixed32ForceMatrix contract
struct _V15TestFixed32Matrix{A<:AbstractMatrix{Int32},C<:AbstractVector{Int32}} <: AbstractMatrix{Int32}
    data::A
    counts::C
    scale::Float32
    inv_scale::Float32
end
Base.size(m::_V15TestFixed32Matrix) = size(m.data)
Base.size(m::_V15TestFixed32Matrix, d::Integer) = size(m.data, d)
Base.IndexStyle(::Type{<:_V15TestFixed32Matrix}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(m::_V15TestFixed32Matrix, i::Int) = m.data[i]
Base.@propagate_inbounds Base.getindex(m::_V15TestFixed32Matrix, i::Int, j::Int) = m.data[i, j]
Base.@propagate_inbounds Base.setindex!(m::_V15TestFixed32Matrix, v, i::Int) = (m.data[i] = v)
Base.@propagate_inbounds Base.setindex!(m::_V15TestFixed32Matrix, v, i::Int, j::Int) = (m.data[i, j] = v)
@inline Base.pointer(m::_V15TestFixed32Matrix) = pointer(m.data)
@inline Base.pointer(m::_V15TestFixed32Matrix, i::Integer) = pointer(m.data, i)

# Exact 3D separable DFT convolution on CPU for small meshes (zero external FFT dependency)
function _v15_cpu_spectral_convolve(rho::Array{T,3}, G::Array{Float64,3}) where {T}
    K1, K2, K3 = size(rho)
    F1 = [cis(-2pi * (k - 1) * (n - 1) / K1) for k in 1:K1, n in 1:K1]
    F2 = [cis(-2pi * (k - 1) * (n - 1) / K2) for k in 1:K2, n in 1:K2]
    F3 = [cis(-2pi * (k - 1) * (n - 1) / K3) for k in 1:K3, n in 1:K3]
    buf = ComplexF64.(rho); tmp = similar(buf)
    for k3 in 1:K3, k2 in 1:K2; tmp[:, k2, k3] .= F1 * buf[:, k2, k3]; end
    for k3 in 1:K3, k1 in 1:K1; buf[k1, :, k3] .= F2 * tmp[k1, :, k3]; end
    for k2 in 1:K2, k1 in 1:K1; tmp[k1, k2, :] .= F3 * buf[k1, k2, :]; end
    spec = tmp .* G
    iF1 = conj.(F1) ./ K1; iF2 = conj.(F2) ./ K2; iF3 = conj.(F3) ./ K3
    for k2 in 1:K2, k1 in 1:K1; buf[k1, k2, :] .= iF3 * spec[k1, k2, :]; end
    for k3 in 1:K3, k1 in 1:K1; tmp[k1, :, k3] .= iF2 * buf[k1, :, k3]; end
    for k3 in 1:K3, k2 in 1:K2; buf[:, k2, k3] .= iF1 * tmp[:, k2, k3]; end
    return T.(real.(buf))
end

function _v15_make_triclinic_gaussian_G(mesh::NTuple{3,Int}, tb::Def.TriclinicBox3{Float64}, alpha::Float64=1.1)
    K1, K2, K3 = mesh
    V = tb.ax * tb.by * tb.cz
    G = zeros(Float64, K1, K2, K3)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1 - 1)
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        s1 = m1 <= K1 ÷ 2 ? m1 : m1 - K1
        s2 = m2 <= K2 ÷ 2 ? m2 : m2 - K2
        s3 = m3 <= K3 ÷ 2 ? m3 : m3 - K3
        kx, ky, kz = ES.triclinic_kvec(tb, Float64(s1), Float64(s2), Float64(s3))
        k2 = kx * kx + ky * ky + kz * kz
        G[m1 + 1, m2 + 1, m3 + 1] = (4pi / V) * exp(-k2 / (4 * alpha * alpha)) / k2
    end
    return G
end

function _v15_rot_mat(axis::Int, theta::Float64)
    c, s = cos(theta), sin(theta)
    if axis == 1
        return [1.0 0.0 0.0; 0.0 c -s; 0.0 s c]
    elseif axis == 2
        return [c 0.0 s; 0.0 1.0 0.0; -s 0.0 c]
    else
        return [c -s 0.0; s c 0.0; 0.0 0.0 1.0]
    end
end

@testset "ParticleDynamics v1.5 Phase 2: TriMesh, MultipoleEFT, SMEM, SmallMeshFFT, Triclinic & C2 BCC (CPU)" begin

    # ==========================================================================
    # Track 1: Rank-2 TriMesh (Val(3) CompactFFT) & Zero-VRAM NegatedTable
    # ==========================================================================
    @testset "1. NegatedTable & Rank-2 TriMesh Val(3) Spectral Solve Parity" begin
        v1 = Float32[1.5, -2.25, 0.0, 4.75]
        nv1 = ES.NegatedTable(v1)
        @test nv1.a === v1
        @test size(nv1) == size(v1)
        @test IndexStyle(typeof(nv1)) == IndexStyle(typeof(v1))
        @test ES._const_ro(nv1) isa ES.NegatedTable
        @test ES._const_ch(nv1) isa ES.NegatedTable
        for i in 1:length(v1)
            @test nv1[i] === -v1[i]
            @test nv1[Int32(i)] === -v1[i]
        end

        m2 = Float32[1 -2 3; -4 5 -6]
        nm2 = ES.NegatedTable(m2)
        @test size(nm2) == (2, 3)
        for j in 1:3, i in 1:2
            @test nm2[i, j] === -m2[i, j]
            @test nm2[Int32(i), Int32(j)] === -m2[i, j]
        end

        # Verify 3-channel (q, d1, d2) spectral solve with NegatedTable matches _solve_tri_kernel! formula
        rng = MersenneTwister(1501)
        K1, K2, K3 = 8, 8, 8
        K1h, K2h, K3h = K1 ÷ 2 + 1, K2 ÷ 2 + 1, K3 ÷ 2 + 1
        noct = K1h * K2h * K3h
        Gq = randn(rng, Float64, noct)
        Gd = randn(rng, Float64, noct)
        Vcq = randn(rng, Float64, 6, noct)
        Vcd = randn(rng, Float64, 6, noct)
        zq = ComplexF64.(randn(rng, K1h, K2, K3), randn(rng, K1h, K2, K3))
        zd1 = ComplexF64.(randn(rng, K1h, K2, K3), randn(rng, K1h, K2, K3))
        zd2 = ComplexF64.(randn(rng, K1h, K2, K3), randn(rng, K1h, K2, K3))

        for sign2 in (1.0, -1.0)
            Gd2 = sign2 < 0 ? ES.NegatedTable(Gd) : Gd
            Vcd2 = sign2 < 0 ? ES.NegatedTable(Vcd) : Vcd
            Gs = (Gq, Gd, Gd2)
            Vcs = (Vcq, Vcd, Vcd2)
            @test ES._ch_g(Gs, Int32(0), Int32(1)) === Gq[1]
            @test ES._ch_g(Gs, Int32(1), Int32(1)) === Gd[1]
            @test ES._ch_g(Gs, Int32(2), Int32(1)) === Gd2[1]
            @test ES._ch_vc(Vcs, Int32(1), Int32(2), Int32(1)) === Vcd2[1, 1]
            @test ES._nf_count(Val(3)) == 3

            e_ref = 0.0; v_ref = zeros(6)
            e_ch = 0.0; v_ch = zeros(6)
            max_z_err = 0.0
            for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
                neg2 = m2 > K2 ÷ 2; neg3 = m3 > K3 ÷ 2
                oct = m1 + K1h * ((neg2 ? K2 - m2 : m2) + K2h * (neg3 ? K3 - m3 : m3)) + 1
                w = (m1 == 0 || m1 == K1 ÷ 2) ? 0.5 : 1.0
                z1 = zq[m1 + 1, m2 + 1, m3 + 1]
                z2 = zd1[m1 + 1, m2 + 1, m3 + 1]
                z3 = zd2[m1 + 1, m2 + 1, m3 + 1]
                aq = w * abs2(z1); ad = w * (abs2(z2) + sign2 * abs2(z3))
                e_ref += aq * Gq[oct] + ad * Gd[oct]
                for c in 1:6
                    s = c <= 3 ? 1.0 : (c == 4 ? (neg2 ? -1.0 : 1.0) : (c == 5 ? (neg3 ? -1.0 : 1.0) : ((neg2 != neg3) ? -1.0 : 1.0)))
                    v_ref[c] += s * (aq * Vcq[c, oct] + ad * Vcd[c, oct])
                end
                # 3-channel independent evaluation via NegatedTable
                zs = (z1, z2, z3)
                for ch in 1:3
                    g_val = ES._ch_g(Gs, Int32(ch - 1), Int32(oct))
                    ac = w * abs2(zs[ch])
                    e_ch += ac * g_val
                    for c in 1:6
                        s = c <= 3 ? 1.0 : (c == 4 ? (neg2 ? -1.0 : 1.0) : (c == 5 ? (neg3 ? -1.0 : 1.0) : ((neg2 != neg3) ? -1.0 : 1.0)))
                        v_ch[c] += s * ac * ES._ch_vc(Vcs, Int32(c), Int32(ch - 1), Int32(oct))
                    end
                end
                max_z_err = max(max_z_err, abs(z3 * (sign2 * Gd[oct]) - z3 * ES._ch_g(Gs, Int32(2), Int32(oct))))
            end
            @test abs(e_ref - e_ch) < 1e-12
            @test maximum(abs.(v_ref .- v_ch)) < 1e-12
            @test max_z_err == 0.0
        end
    end

    # ==========================================================================
    # Track 2: 2x LDG.128 B2/B4 LUTs, Fused MultipoleEFT & FieldGather
    # ==========================================================================
    @testset "2a. 32B-Aligned B2(:quintic) LUT Parity & L=2 Validation Guard" begin
        for P in (4, 5, 6)
            w_q = ES.B2ProlateWindow(P, 1e-4; degree=:quintic)
            st_host6 = ES.host_piecewise_stencil(w_q, Float32)
            @test eltype(st_host6.tab) === NTuple{6,Float32}
            tab8 = ES._build_quintic_padded8_half_table(w_q, Float32, 32)
            @test eltype(tab8) === NTuple{8,Float32}
            @test length(tab8) == length(st_host6.tab)
            st_pad8 = ES.ProlatePiecewiseStencil{P,Float32,32,Vector{NTuple{8,Float32}}}(tab8, st_host6.kernel_id)
            @test st_pad8.kernel_id > Int32(0)

            # L=1 accepts both NTuple{6} and padded NTuple{8} B2(:quintic);
            # L=2 MUST still reject padded NTuple{8} B2(:quintic) while accepting B4ProlateWindow!
            @test ES._validate_multipole_stencil(st_pad8, 1) === nothing
            @test_throws ArgumentError ES._validate_multipole_stencil(st_pad8, 2)

            max_e0 = 0.0f0; max_e1 = 0.0f0; max_e2 = 0.0f0
            max_z_sp = 0.0f0; max_z_ga = 0.0f0
            for u in range(0.03f0, 1.97f0; length=41)
                k6, w6, d16, d26 = ES.window_stencil_d2(st_host6, u)
                k8, w8, d18, d28 = ES.window_stencil_d2(st_pad8, u)
                @test k6 == k8
                for j in 1:P
                    max_e0 = max(max_e0, abs(w6[j] - w8[j]))
                    max_e1 = max(max_e1, abs(d16[j] - d18[j]))
                    max_e2 = max(max_e2, abs(d26[j] - d28[j]))
                    # Verify on-the-fly z-node streaming matches full tuple stencil
                    ws, d1s, d2s = ES._pw_node_eval_spread(st_pad8, u, Int32(j - 1), Val(1))
                    wg, d1g, d2g, _ = ES._pw_node_eval_gather(st_pad8, u, Int32(j - 1), Val(1))
                    max_z_sp = max(max_z_sp, abs(ws - w8[j]), abs(d1s - d18[j]))
                    max_z_ga = max(max_z_ga, abs(wg - w8[j]), abs(d1g - d18[j]), abs(d2g - d28[j]))
                end
            end
            @test max_e0 < 1e-7
            @test max_e1 < 1e-6
            @test max_e2 < 1e-5
            @test max_z_sp < 1e-7
            @test max_z_ga < 1e-6
        end

        # Verify B4ProlateWindow L=2 acceptance and on-the-fly z-node streaming exactness
        w_b4 = ES.B4ProlateWindow(6, 1e-5)
        st_b4 = ES.host_piecewise_stencil(w_b4, Float64)
        @test st_b4.kernel_id < Int32(0)
        @test ES._validate_multipole_stencil(st_b4, 2) === nothing
        max_b4_err = 0.0
        for u in range(0.07, 1.93; length=29)
            _, w, d1, d2, d3 = ES.window_stencil_d3(st_b4, u)
            for j in 1:6
                ws, d1s, d2s = ES._pw_node_eval_spread(st_b4, u, Int32(j - 1), Val(2))
                wg, d1g, d2g, d3g = ES._pw_node_eval_gather(st_b4, u, Int32(j - 1), Val(2))
                max_b4_err = max(max_b4_err, abs(ws - w[j]), abs(d1s - d1[j]), abs(d2s - d2[j]),
                                 abs(wg - w[j]), abs(d1g - d1[j]), abs(d2g - d2[j]), abs(d3g - d3[j]))
            end
        end
        @test max_b4_err < 1e-14
    end

    @testset "2b. Fused mesh_gather_multipole_eft! Parity (L=0,1,2; F64 & F32; store_bare_field)" begin
        rng = MersenneTwister(1502)
        N = 20
        mesh = (10, 10, 10)
        box = (3.2, 3.5, 3.1)
        rx64 = rand(rng, N) .* box[1]; ry64 = rand(rng, N) .* box[2]; rz64 = rand(rng, N) .* box[3]
        q64 = randn(rng, N); q64 .-= sum(q64) / N
        mu64 = 0.25 .* randn(rng, 3, N)
        th64 = 0.12 .* randn(rng, 6, N)
        grid64 = randn(rng, prod(mesh))

        for (T, st, tol) in (
            (Float64, ES.BSplineStencil{6}(), 1e-12),
            (Float64, ES.host_piecewise_stencil(ES.B4ProlateWindow(6, 1e-5), Float64), 1e-12),
            (Float32, ES.BSplineStencil{5}(), 1e-5),
        )
            rx = T.(rx64); ry = T.(ry64); rz = T.(rz64)
            q = T.(q64); mu = T.(mu64); th = T.(th64); grid = T.(grid64)
            for L in (0, 1, 2)
                mu_a = L >= 1 ? mu : nothing
                th_a = L >= 2 ? th : nothing

                # Separate gather + EFT reference
                phi_r = zeros(T, N); g1_r = zeros(T, 3, N)
                g2_r = L >= 1 ? zeros(T, 6, N) : nothing
                g3_r = L >= 2 ? zeros(T, 10, N) : nothing
                ES.mesh_gather_multipole!(phi_r, g1_r, g2_r, g3_r, grid, rx, ry, rz, box, mesh, st; set=true)
                Ep_r = zeros(T, N); fx_r = zeros(T, N); fy_r = zeros(T, N); fz_r = zeros(T, N)
                tx_r = L >= 1 ? zeros(T, N) : nothing
                ty_r = L >= 1 ? zeros(T, N) : nothing
                tz_r = L >= 1 ? zeros(T, N) : nothing
                ES.multipole_energy_forces_torques!(Ep_r, fx_r, fy_r, fz_r, tx_r, ty_r, tz_r,
                                                    q, mu_a, th_a, phi_r, g1_r, g2_r, g3_r; set=true, energy_scale=0.5)

                # Fused gather+EFT (store_bare_field=false)
                Ep_f = zeros(T, N); fx_f = zeros(T, N); fy_f = zeros(T, N); fz_f = zeros(T, N)
                tx_f = L >= 1 ? zeros(T, N) : nothing
                ty_f = L >= 1 ? zeros(T, N) : nothing
                tz_f = L >= 1 ? zeros(T, N) : nothing
                ES.mesh_gather_multipole_eft!(Ep_f, fx_f, fy_f, fz_f, tx_f, ty_f, tz_f,
                                              grid, rx, ry, rz, q, mu_a, th_a, box, mesh, st;
                                              set=true, energy_scale=0.5, store_bare_field=false)
                @test maximum(abs.(Ep_f .- Ep_r)) < tol
                @test maximum(abs.(fx_f .- fx_r)) < tol
                @test maximum(abs.(fy_f .- fy_r)) < tol
                @test maximum(abs.(fz_f .- fz_r)) < tol
                if L >= 1
                    @test maximum(abs.(tx_f .- tx_r)) < tol
                    @test maximum(abs.(ty_f .- ty_r)) < tol
                    @test maximum(abs.(tz_f .- tz_r)) < tol
                end

                # Fused gather+EFT with store_bare_field=true, f_scale=0.75, energy_scale=0.25, set=false accumulate
                phi_b = zeros(T, N); g1_b = zeros(T, 3, N)
                g2_b = L >= 1 ? zeros(T, 6, N) : nothing
                g3_b = L >= 2 ? zeros(T, 10, N) : nothing
                Ep_a = fill(T(1.25), N); fx_a = fill(T(-0.5), N); fy_a = fill(T(0.25), N); fz_a = fill(T(0.75), N)
                tx_a = L >= 1 ? fill(T(0.1), N) : nothing
                ty_a = L >= 1 ? fill(T(-0.2), N) : nothing
                tz_a = L >= 1 ? fill(T(0.3), N) : nothing
                ES.mesh_gather_multipole_eft!(Ep_a, fx_a, fy_a, fz_a, tx_a, ty_a, tz_a,
                                              grid, rx, ry, rz, q, mu_a, th_a, box, mesh, st;
                                              set=false, energy_scale=0.25, f_scale=0.75,
                                              store_bare_field=true, phi=phi_b, g1=g1_b, g2=g2_b, g3=g3_b)
                @test maximum(abs.(Ep_a .- (T(1.25) .+ T(0.5) .* Ep_r))) < tol
                @test maximum(abs.(fx_a .- (T(-0.5) .+ T(0.75) .* fx_r))) < tol
                @test maximum(abs.(fy_a .- (T(0.25) .+ T(0.75) .* fy_r))) < tol
                @test maximum(abs.(fz_a .- (T(0.75) .+ T(0.75) .* fz_r))) < tol
                @test maximum(abs.(phi_b .- phi_r)) < tol
                @test maximum(abs.(g1_b .- g1_r)) < tol
                L >= 1 && @test maximum(abs.(g2_b .- g2_r)) < tol
                L >= 2 && @test maximum(abs.(g3_b .- g3_r)) < tol
                if L >= 1
                    @test maximum(abs.(tx_a .- (T(0.1) .+ T(0.75) .* tx_r))) < tol
                end
            end
        end
    end

    @testset "2c. FieldGather Slot-Ordered Mode & TriclinicBox3 Bare Field FD Parity" begin
        rng = MersenneTwister(1503)
        N = 18; nslots = 24
        mesh = (10, 10, 10)
        box = (3.0, 3.2, 3.4)
        st = ES.BSplineStencil{5}()
        rx = rand(rng, N) .* box[1]; ry = rand(rng, N) .* box[2]; rz = rand(rng, N) .* box[3]
        grid = randn(rng, prod(mesh))

        # Atom-ordered baseline
        phi_a = zeros(N); Ex_a = zeros(N); Ey_a = zeros(N); Ez_a = zeros(N)
        ES.mesh_gather_field!(phi_a, Ex_a, Ey_a, Ez_a, grid, rx, ry, rz, box, mesh, st; set=true)

        # Slot-ordered with permutation + padded zero slots (tests neutral-site & zero-slot zeroing)
        perm = zeros(Int32, nslots)
        p_idx = randperm(rng, N)
        for k in 1:N
            perm[k + (k > 9 ? 3 : 0)] = Int32(p_idx[k])
        end
        phi_s = fill(99.0, nslots); Ex_s = fill(99.0, nslots); Ey_s = fill(99.0, nslots); Ez_s = fill(99.0, nslots)
        ES.mesh_gather_field!(phi_s, Ex_s, Ey_s, Ez_s, grid, rx, ry, rz, box, mesh, st;
                              perm, slot_out=true, set=true)
        for s in 1:nslots
            i = perm[s]
            if i == 0
                @test phi_s[s] == 0.0 && Ex_s[s] == 0.0 && Ey_s[s] == 0.0 && Ez_s[s] == 0.0
            else
                @test abs(phi_s[s] - phi_a[i]) < 1e-13
                @test abs(Ex_s[s] - Ex_a[i]) < 1e-13
                @test abs(Ey_s[s] - Ey_a[i]) < 1e-13
                @test abs(Ez_s[s] - Ez_a[i]) < 1e-13
            end
        end

        # TriclinicBox3 bare electric field E = -∇φ 4-point finite-difference parity < 1e-10
        tb = Def.TriclinicBox3(3.1, 0.55, 3.3, -0.42, 0.61, 3.0)
        st6 = ES.BSplineStencil{6}()
        phi_t = zeros(N); Ex_t = zeros(N); Ey_t = zeros(N); Ez_t = zeros(N)
        ES.mesh_gather_field!(phi_t, Ex_t, Ey_t, Ez_t, grid, rx, ry, rz, tb, mesh, st6; set=true)
        h = 1e-4
        max_fd_err = 0.0
        for d in 1:3
            rxp1 = copy(rx); ryp1 = copy(ry); rzp1 = copy(rz)
            rxm1 = copy(rx); rym1 = copy(ry); rzm1 = copy(rz)
            rxp2 = copy(rx); ryp2 = copy(ry); rzp2 = copy(rz)
            rxm2 = copy(rx); rym2 = copy(ry); rzm2 = copy(rz)
            if d == 1; rxp1 .+= h; rxm1 .-= h; rxp2 .+= 2h; rxm2 .-= 2h
            elseif d == 2; ryp1 .+= h; rym1 .-= h; ryp2 .+= 2h; rym2 .-= 2h
            else; rzp1 .+= h; rzm1 .-= h; rzp2 .+= 2h; rzm2 .-= 2h; end
            pp1 = zeros(N); pm1 = zeros(N); pp2 = zeros(N); pm2 = zeros(N); dum = zeros(N)
            ES.mesh_gather_field!(pp1, dum, dum, dum, grid, rxp1, ryp1, rzp1, tb, mesh, st6; set=true)
            ES.mesh_gather_field!(pm1, dum, dum, dum, grid, rxm1, rym1, rzm1, tb, mesh, st6; set=true)
            ES.mesh_gather_field!(pp2, dum, dum, dum, grid, rxp2, ryp2, rzp2, tb, mesh, st6; set=true)
            ES.mesh_gather_field!(pm2, dum, dum, dum, grid, rxm2, rym2, rzm2, tb, mesh, st6; set=true)
            fd = -(-pp2 .+ 8.0 .* pp1 .- 8.0 .* pm1 .+ pm2) ./ (12.0 * h)
            Ed = d == 1 ? Ex_t : (d == 2 ? Ey_t : Ez_t)
            max_fd_err = max(max_fd_err, maximum(abs.(Ed .- fd)))
        end
        @test max_fd_err < 1e-10
    end

    # ==========================================================================
    # Track 3: Universal SC & Dual SMEM Dynamic Tiering, Widened TPA2 & Padding
    # ==========================================================================
    @testset "3. Dynamic SMEM Tiering (<=4096), Widened TPA2 & Bank-Conflict Padding" begin
        # Dynamic SMEM extends up to 4096 F32 (eliminates 64^3 Spread SMEM cliff)
        @test ES._mesh_dyn_cap(5, Float32, 23558, 64, 64, 64, 3100.0) == 3840
        @test ES._mesh_dyn_cap(5, Float32, 23558, 64, 64, 64, 3800.0) == 4096
        @test ES._mesh_dyn_cap(5, Float32, 23558, 64, 64, 64, 5000.0) == 4096
        # DHFR 42^3 P=6 (~1500 nvox) shrinks from static 2560 (10.3 KiB) -> 1856 (~7.4 KiB)
        @test ES._mesh_dyn_cap(6, Float32, 23558, 42, 42, 42, 1500.0) <= 1920
        @test ES._mesh_dyn_cap(4, Float64, 10000, 32, 32, 32, 1800.0) == 2048

        # Dual/TriMesh 2-tile vs sequential tiering
        mode2, cap2 = ES._dual_mode_cap_v15(5, Float32, 23558, 42, 42, 42, 1100.0, 48 * 1024; allow_two_tile=true)
        @test mode2 === :two_tile && cap2 <= 1536
        mode_s, cap_s = ES._dual_mode_cap_v15(5, Float32, 23558, 64, 64, 64, 2900.0, 48 * 1024; allow_two_tile=true)
        @test mode_s === :seq_tpa2 && cap_s >= 3072 && cap_s <= 4096

        # Widened TPA2 hardware-general gate (RTX 3090: 82 SMs, 1536 thr/SM -> ns_est*64 < 82*768 -> ns_est < 984)
        # DHFR 23,558 atoms -> ns_est = 369: legacy (<= 2*82 = 164) returned 1, widened returns 2!
        @test ES._select_mesh_tpa_v15(5, 369, 1280, 4, 82, 1536, 65536, 100 * 1024; widened=false) == 1
        @test ES._select_mesh_tpa_v15(5, 369, 1280, 4, 82, 1536, 65536, 100 * 1024; widened=true) == 2
        # Large system (> 1000 super-clusters) stays TPA1
        @test ES._select_mesh_tpa_v15(5, 1200, 1280, 4, 82, 1536, 65536, 100 * 1024; widened=true) == 1
        # Small P=4 system (<= nsm) keeps TPA4
        @test ES._select_mesh_tpa_v15(4, 64, 1024, 4, 82, 1536, 65536, 100 * 1024; widened=true) == 4

        # Odd-stride Spread padding & cp.async Gather bank-conflict stride padding
        nx_p, nxy_p, nv_p = ES._spread_pad_x(Int32(10), Int32(10), Int32(10), Int32(64), Int32(2048))
        @test nx_p == Int32(11) && nxy_p == Int32(110) && nv_p == Int32(1100)
        # If padding would exceed cap, keeps unpadded nx
        nx_f, _, nv_f = ES._spread_pad_x(Int32(10), Int32(10), Int32(10), Int32(64), Int32(1024))
        @test nx_f == Int32(10) && nv_f == Int32(1000)
        # cp.async Gather bank-conflict padding (nx_al = 12 has (12 & 2) == 0 -> pads to 14 when fitting cap)
        ok_c, x_sh, ox_ev, nxp_c, nxps_c, nx_t = ES._cpasync_gather_dims(Int32(12), Int32(10), Int32(10), Int32(0), Int32(64), Int32(2048))
        @test ok_c && x_sh == Int32(0) && ox_ev == Int32(0) && nxp_c == Int32(6) && nxps_c == Int32(7) && nx_t == Int32(14)
        # nx_al = 10 already has (10 & 2) != 0 -> no extra padding needed
        ok_c2, _, _, nxp2, nxps2, nx_t2 = ES._cpasync_gather_dims(Int32(10), Int32(10), Int32(10), Int32(0), Int32(64), Int32(2048))
        @test ok_c2 && nxp2 == Int32(5) && nxps2 == Int32(5) && nx_t2 == Int32(10)
    end

    # ==========================================================================
    # Track 4: SmallMeshFFT (<= 64^3 + Batched PIMD), Nyquist Z-Packing & XY15
    # ==========================================================================
    @testset "4. Concurrency-Aware SmallMeshFFT, Nyquist Z-Packing & XY15 Selection" begin
        # 4a. Nyquist kx = K1/2 tail packing tile counts
        @test ES._z_nyq_packed(33, 16) == true   # 64^3: K1h = 33, TX = 16
        @test ES._z_nyq_packed(17, 16) == true   # 32^3: K1h = 17, TX = 16
        @test ES._z_nyq_packed(49, 16) == true   # 96^3: K1h = 49, TX = 16
        @test ES._z_nyq_packed(65, 16) == true   # 128^3: K1h = 65, TX = 16
        @test ES._z_nyq_packed(22, 16) == false  # 42^3: K1h = 22 (6-wide tail, not 1-wide)
        @test ES._z_tiles_per_ch(33, 64, 16) == 132   # down from 320 (-58.75%!)
        @test ES._z_tiles_per_ch(17, 32, 16) == 34    # down from 64
        @test ES._z_tiles_per_ch(49, 96, 16) == 294   # down from 384
        @test ES._z_tiles_per_ch(65, 128, 16) == 520  # down from 640

        # 4b. Exact 1-to-1 bijection check of Nyquist-packed Z-tile modal mapping (ortho & triclinic)
        for (K1, K2, TX) in ((64, 64, 16), (32, 32, 16), (48, 36, 16))
            K1h = K1 ÷ 2 + 1
            K2h = K2 ÷ 2 + 1
            nreg = K1h ÷ TX
            nyq = ES._z_nyq_packed(K1h, TX)
            ntiles = ES._z_tiles_per_ch(K1h, K2, TX)
            for TRIC in (false, true)
                visited = zeros(Int, K1h, K2)
                for tile_local in 0:(ntiles - 1)
                    if nyq && tile_local >= nreg * K2
                        nyq_i = tile_local - nreg * K2
                        y0 = nyq_i * TX
                        clen = min(TX, K2 - y0)
                        for lx in 0:(clen - 1)
                            m_lx, neg_y_l, kx_l = ES._z_lane_modal(true, Int32(0), Int32(lx), Int32(y0),
                                                                   Int32(K1h), Int32(K2), false, Int32(0),
                                                                   Int32(K1 ÷ 2), Val(TRIC))
                            y = y0 + lx
                            @test kx_l == Int32(K1 ÷ 2)
                            @test neg_y_l == (TRIC ? false : (y > K2 ÷ 2))
                            expected_m = TRIC ? (Int32(K1 ÷ 2) + Int32(K1h) * Int32(y) + Int32(1)) :
                                                (Int32(K1 ÷ 2) + Int32(K1h) * Int32(neg_y_l ? K2 - y : y) + Int32(1))
                            @test m_lx == expected_m
                            visited[Int(kx_l) + 1, y + 1] += 1
                        end
                    else
                        ntx_r = nyq ? nreg : cld(K1h, TX)
                        y = tile_local ÷ ntx_r
                        tx_idx = tile_local - y * ntx_r
                        kx0 = tx_idx * TX
                        clen = min(TX, K1h - kx0)
                        neg_y = TRIC ? false : (y > K2 ÷ 2)
                        ym = neg_y ? K2 - y : y
                        m_base = TRIC ? (Int32(kx0) + Int32(K1h) * Int32(y)) : (Int32(kx0) + Int32(K1h) * Int32(ym))
                        for lx in 0:(clen - 1)
                            m_lx, neg_y_l, kx_l = ES._z_lane_modal(false, m_base, Int32(lx), Int32(y),
                                                                   Int32(K1h), Int32(K2), neg_y, Int32(kx0),
                                                                   Int32(K1 ÷ 2), Val(TRIC))
                            @test kx_l == Int32(kx0 + lx)
                            @test neg_y_l == neg_y
                            @test m_lx == m_base + Int32(lx) + Int32(1)
                            visited[Int(kx_l) + 1, y + 1] += 1
                        end
                    end
                end
                @test all(==(1), visited)
            end
        end

        # 4c. XY15 preference at 64^3 and 72^3 on 100 KiB SMEM (3 blk/SM -> +50% occupancy!)
        max_smem = 100 * 1024; two_cap = (max_smem ÷ 2) - 1024; three_cap = (max_smem ÷ 3) - 1024
        s2_64 = ES._xy2bcf_smem_elems(32, 33, 64) * sizeof(ComplexF32)
        s15_64 = ES._xy15_smem_elems(32, 33, 64) * sizeof(ComplexF32)
        mode64, sm64 = ES._select_xy_mode_even(s2_64, s15_64, max_smem, two_cap, three_cap)
        @test mode64 == 2 && sm64 == s15_64 && sm64 <= three_cap && s2_64 > three_cap
        s2_72 = ES._xy2bcf_smem_elems(36, 37, 72) * sizeof(ComplexF32)
        s15_72 = ES._xy15_smem_elems(36, 37, 72) * sizeof(ComplexF32)
        mode72, sm72 = ES._select_xy_mode_even(s2_72, s15_72, max_smem, two_cap, three_cap)
        @test mode72 == 2 && sm72 == s15_72 && sm72 <= three_cap
        # 48^3 fits XY2BCF at 3 blk/SM -> stays XY2BCF (mode 3)
        s2_48 = ES._xy2bcf_smem_elems(24, 25, 48) * sizeof(ComplexF32)
        s15_48 = ES._xy15_smem_elems(24, 25, 48) * sizeof(ComplexF32)
        mode48, sm48 = ES._select_xy_mode_even(s2_48, s15_48, max_smem, two_cap, three_cap)
        @test mode48 == 3 && sm48 == s2_48 && sm48 <= three_cap

        # 4d. Concurrency-safe tier selection: NEVER persistent when concurrent=true!
        @test ES._SMALL_FFT_PERS_MAX_DIM == 64
        @test ES._SMALL_FFT_PERS_AUTO_MAX_DIM == 64
        @test ES._SMALL_FFT_PERS_MAX_NF == 32
        @test ES._select_compact_fft_tier(12, 12, 12, 1, true, true, true) === :one_cta
        @test ES._select_compact_fft_tier(24, 24, 24, 1, true, true, true) === :three_launch
        @test ES._select_compact_fft_tier(27, 27, 27, 1, true, true, true) === :three_launch
        @test ES._select_compact_fft_tier(42, 42, 42, 1, false, true, true) === :three_launch
        @test ES._select_compact_fft_tier(64, 64, 64, 1, false, true, true) === :three_launch
        @test ES._select_compact_fft_tier(42, 42, 42, 1, false, true, false) === :persistent
        @test ES._select_compact_fft_tier(64, 64, 64, 1, false, true, false) === :persistent
        @test ES._select_compact_fft_tier(48, 48, 48, 3, false, true, false) === :persistent
        @test ES._select_compact_fft_tier(32, 32, 32, 16, false, true, false) === :persistent
        @test ES._select_compact_fft_tier(12, 12, 12, 1, true, true, false) === :one_cta
    end

    # ==========================================================================
    # Track 5: fc_i32 CAS Overflow Latch & Full TriclinicBox3 L=0,1,2 Multipole FD
    # ==========================================================================
    @testset "5a. Universal fc_i32 Conversion, Scale & CAS 0->8 Overflow Latch" begin
        data = zeros(Int32, 8, 3)
        counts = zeros(Int32, 8)
        fc32 = _V15TestFixed32Matrix(data, counts, Float32(1 << 16), Float32(2.0^-16))
        @test ES._resolve_fc_scale(fc32, 0.0) === Float32(1 << 16)
        @test ES._resolve_fc_scale(data, 0.0) === ES._MESH_FX32_DEFAULT_SCALE
        @test ES._resolve_fc_scale(zeros(Int64, 8, 3), 0.0) === ES._MESH_FX64_DEFAULT_SCALE
        @test ES._resolve_fc_scale(fc32, 1024.0) === 1024.0f0

        # Normal conversion rounds accurately (both Float32 and Float64 inputs)
        @test ES._mesh_to_fixed32(fc32, 1.5f0, fc32.scale) == round(Int32, 1.5f0 * fc32.scale)
        @test ES._mesh_to_fixed32(fc32, -2.25f0, fc32.scale) == round(Int32, -2.25f0 * fc32.scale)
        @test ES._mesh_to_fixed32(fc32, 0.125, fc32.scale) == round(Int32, 0.125 * Float64(fc32.scale))
        @test counts[ES._MESH_CL_ERR_IDX] == Int32(0)

        # Single-contribution overflow triggers CAS 0 -> 8 (CL_ERR_FX32_OVERFLOW) and returns 0
        @test ES._mesh_to_fixed32(fc32, 1.0f10, fc32.scale) == Int32(0)
        @test counts[ES._MESH_CL_ERR_IDX] == ES._MESH_CL_ERR_FX32_OVERFLOW

        # Non-finite input MUST overwrite with CL_ERR_NONFINITE (5)
        @test ES._mesh_to_fixed32(fc32, NaN32, fc32.scale) == Int32(0)
        @test counts[ES._MESH_CL_ERR_IDX] == ES._MESH_CL_ERR_NONFINITE

        # Subsequent overflow MUST NOT overwrite CL_ERR_NONFINITE (5) via CAS 0 -> 8!
        @test ES._mesh_to_fixed32(fc32, 1.0f10, fc32.scale) == Int32(0)
        @test counts[ES._MESH_CL_ERR_IDX] == ES._MESH_CL_ERR_NONFINITE
    end

    @testset "5b. Full TriclinicBox3 L=0,1,2 Multipole Mesh Energy, Force & Torque FD Parity" begin
        rng = MersenneTwister(1505)
        N = 10
        mesh = (8, 8, 8)
        tb = Def.TriclinicBox3(3.1, 0.62, 3.2, -0.45, 0.58, 3.0)
        G_tric = _v15_make_triclinic_gaussian_G(mesh, tb, 1.05)
        st = ES.BSplineStencil{6}()

        # Verify _TriclinicGeomVec parity with TriclinicBox3
        gvec = ES._TriclinicGeomVec(Float64[tb.ax, tb.by, tb.cz, tb.bx, tb.cx, tb.cy,
                                            tb.inv_ax, tb.inv_by, tb.inv_cz, tb.u21, tb.u31, tb.u32])
        inv_tb = ES._mesh_box_inv(tb, Float64, Float64)
        inv_gv = ES._mesh_box_inv(gvec, Float64, Float64)
        @test inv_tb == inv_gv
        @test ES._mesh_xyz_grid_u(1.2, 2.1, 0.7, tb, inv_tb[1], inv_tb[2], inv_tb[3], Int32(8), Int32(8), Int32(8), Float64) ==
              ES._mesh_xyz_grid_u(1.2, 2.1, 0.7, gvec, inv_gv[1], inv_gv[2], inv_gv[3], Int32(8), Int32(8), Int32(8), Float64)
        @test ES._mp_metric(tb, Int32(8), Int32(8), Int32(8), inv_tb[4], inv_tb[5], inv_tb[6]) ==
              ES._mp_metric(gvec, Int32(8), Int32(8), Int32(8), inv_gv[4], inv_gv[5], inv_gv[6])

        # Generate random sites & multipoles inside triclinic box
        rx = rand(rng, N) .* 2.8; ry = rand(rng, N) .* 2.8; rz = rand(rng, N) .* 2.8
        q = randn(rng, N); q .-= sum(q) / N
        mu = 0.25 .* randn(rng, 3, N)
        th = 0.12 .* randn(rng, 6, N)

        function eval_tric_U(rx_, ry_, rz_, q_, mu_, th_, L)
            grid = zeros(Float64, prod(mesh))
            ES.mesh_spread_multipole!(grid, rx_, ry_, rz_, q_, L >= 1 ? mu_ : nothing, L >= 2 ? th_ : nothing, tb, mesh, st)
            phi_g = _v15_cpu_spectral_convolve(reshape(grid, mesh), G_tric)
            Ep = zeros(N); fx = zeros(N); fy = zeros(N); fz = zeros(N)
            tx = zeros(N); ty = zeros(N); tz = zeros(N)
            ES.mesh_gather_multipole_eft!(Ep, fx, fy, fz, tx, ty, tz,
                                          vec(phi_g), rx_, ry_, rz_, q_,
                                          L >= 1 ? mu_ : nothing, L >= 2 ? th_ : nothing,
                                          tb, mesh, st; set=true, energy_scale=0.5)
            return sum(Ep), fx, fy, fz, tx, ty, tz
        end

        h = 1e-6
        for L in (0, 1, 2)
            U0, fx, fy, fz, tx, ty, tz = eval_tric_U(rx, ry, rz, q, mu, th, L)
            # Force FD parity: F_i = -∂U/∂r_i on genuinely skewed TriclinicBox3
            max_f_err = 0.0
            for i in 1:4, d in 1:3
                rxp = copy(rx); ryp = copy(ry); rzp = copy(rz)
                rxm = copy(rx); rym = copy(ry); rzm = copy(rz)
                if d == 1; rxp[i] += h; rxm[i] -= h
                elseif d == 2; ryp[i] += h; rym[i] -= h
                else; rzp[i] += h; rzm[i] -= h; end
                Up, _, _, _, _, _, _ = eval_tric_U(rxp, ryp, rzp, q, mu, th, L)
                Um, _, _, _, _, _, _ = eval_tric_U(rxm, rym, rzm, q, mu, th, L)
                fd = -(Up - Um) / (2h)
                fa = d == 1 ? fx[i] : (d == 2 ? fy[i] : fz[i])
                max_f_err = max(max_f_err, abs(fa - fd))
            end
            @test max_f_err < 1e-9

            # Torque FD parity: τ_i = -∂U/∂ω_i under infinitesimal rigid rotation of (μ_i, Θ_i)
            if L >= 1
                max_t_err = 0.0
                for i in 1:4, ax in 1:3
                    Rp = _v15_rot_mat(ax, h); Rm = _v15_rot_mat(ax, -h)
                    mup = copy(mu); mum = copy(mu)
                    mup[:, i] = Rp * mu[:, i]; mum[:, i] = Rm * mu[:, i]
                    thp = copy(th); thm = copy(th)
                    if L >= 2
                        Q0 = [th[1,i] th[4,i] th[5,i]; th[4,i] th[2,i] th[6,i]; th[5,i] th[6,i] th[3,i]]
                        Qp = Rp * Q0 * transpose(Rp); Qm = Rm * Q0 * transpose(Rm)
                        thp[:, i] = [Qp[1,1], Qp[2,2], Qp[3,3], Qp[1,2], Qp[1,3], Qp[2,3]]
                        thm[:, i] = [Qm[1,1], Qm[2,2], Qm[3,3], Qm[1,2], Qm[1,3], Qm[2,3]]
                    end
                    Up, _, _, _, _, _, _ = eval_tric_U(rx, ry, rz, q, mup, thp, L)
                    Um, _, _, _, _, _, _ = eval_tric_U(rx, ry, rz, q, mum, thm, L)
                    fd = -(Up - Um) / (2h)
                    ta = ax == 1 ? tx[i] : (ax == 2 ? ty[i] : tz[i])
                    max_t_err = max(max_t_err, abs(ta - fd))
                end
                @test max_t_err < 1e-9
            end
        end
    end

    # ==========================================================================
    # Track 6: Exact C² BCC Near-Split & BCC 0.25*Re(conj(Z)*Z') Energy + Packing
    # ==========================================================================
    @testset "6a. Exact C²(ℝ) BCC Squared-Cubic Near-Split Continuity (V_s = V_s' = V_s'' = 0 at rc)" begin
        box = (3.0, 3.0, 3.0); rc = 0.9
        for ord in (1, 2)
            sp = ES.make_bcc_coulomb_split(box, rc, 24; order=ord, squared_near=true)
            b = sp.near_sq_b
            @test b !== nothing && length(b) == 4
            # Exact C² constraint: b_1 = 3 / (4 b_0)
            @test abs(b[2] - 0.75 / b[1]) < 1e-14
            # Check exact analytic V_s(rc^-) = 0, V_s'(rc^-) = 0, and V_s''(rc^-) = 0!
            A1 = ES.chebyshev_eval(sp.A, 1.0)
            dA1 = ES.chebyshev_eval(sp.dA, 1.0)
            d2A1 = ES.chebyshev_eval(ES.chebyshev_derivative(sp.dA), 1.0)
            V_end = 1.0 / rc - (2.0 / rc) * A1
            F_end = 1.0 / (rc * rc) + (4.0 / (rc * rc)) * dA1
            dF_end = -2.0 / (rc^3) + (4.0 / (rc^3)) * dA1 + (16.0 / (rc^3)) * d2A1
            @test abs(V_end) < 1e-12
            @test abs(F_end) < 1e-11
            @test abs(dF_end) < 1e-9
            # Also verify analytic squared-cubic F_sq(r) has O((rc - r)^2) vanishing & low F32 error
            F_sq(r) = (t = 1.0 - (r / rc)^2; pt = b[1] + t * (b[2] + t * (b[3] + t * b[4]));
                       1.0 / (r * r) + r * (b[1]^2 - 1.0 - pt * pt) / (rc^3))
            h = 1e-4
            dF_sq = (3.0 * F_sq(rc) - 4.0 * F_sq(rc - h) + F_sq(rc - 2h)) / (2.0 * h)
            @test abs(dF_sq) < 1e-7
            @test 0.15 <= b[1] <= 2.5
        end
    end

    @testset "6b. BCC Custom Z-Kernel Energy 0.25*Σ Re(conj(Z)*Z') & Packed Green Parity" begin
        rng = MersenneTwister(1506)
        for (mesh, R, S) in (((16, 16, 16), 1, 16), ((12, 16, 10), 0, 0))
            N1, N2, N3 = mesh
            box = (3.0, 3.2, 3.1)
            sp = ES.make_bcc_coulomb_split(box, 0.9, mesh; order=1, squared_near=true)
            Gp, Gm, Vp, Vm = ES.bcc_coulomb_influence(sp, box, 1.0; virial=false)
            ES._bcc_symmetrize_half!(Gp, Gm, mesh)
            blend = ES.prepare_bcc_blend(Gp, Gm, mesh)
            gnat = ES._prepare_bcc_green_from_blend(blend, mesh; order=:natural, T=Float64)

            # Random two-coset real density grids A, B
            A = randn(rng, N1, N2, N3); B = randn(rng, N1, N2, N3)
            # Compute 3D complex FFT of Z = A + i B via separable DFT
            Z0 = ComplexF64.(A, B)
            F1 = [cis(-2pi * (k - 1) * (n - 1) / N1) for k in 1:N1, n in 1:N1]
            F2 = [cis(-2pi * (k - 1) * (n - 1) / N2) for k in 1:N2, n in 1:N2]
            F3 = [cis(-2pi * (k - 1) * (n - 1) / N3) for k in 1:N3, n in 1:N3]
            tmp = similar(Z0); Z = similar(Z0)
            for k3 in 1:N3, k2 in 1:N2; tmp[:, k2, k3] .= F1 * Z0[:, k2, k3]; end
            for k3 in 1:N3, k1 in 1:N1; Z[k1, :, k3] .= F2 * tmp[k1, :, k3]; end
            for k2 in 1:N2, k1 in 1:N1; tmp[k1, k2, :] .= F3 * Z[k1, k2, :]; end
            Z .= tmp

            # Exact E_mesh from packed green_nat: E = 0.25 * Σ Re(conj(Z[k]) * Z'[k])
            e_from_green = 0.0
            for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:(N1 - 1)
                idx = ix + N1 * (iy + N2 * iz) + 1
                cx = ix == 0 ? 0 : N1 - ix
                cy = iy == 0 ? 0 : N2 - iy
                cz = iz == 0 ? 0 : N3 - iz
                z = Z[ix + 1, iy + 1, iz + 1]
                zc = Z[cx + 1, cy + 1, cz + 1]
                g = gnat[idx]
                z_out = ComplexF64(g[1], 0.0) * z + ComplexF64(0.0, g[2]) * conj(zc)
                e_from_green += 0.25 * (real(z) * real(z_out) + imag(z) * imag(z_out))
            end

            # Exact reference energy via half-spectrum coset sum (matches BccFFT.jl _bcc_cufft_blend_kernel!)
            ph1 = ES._bcc_make_phase1d(N1); ph2 = ES._bcc_make_phase1d(N2); ph3 = ES._bcc_make_phase1d(N3)
            H1 = N1 ÷ 2
            e_ref = 0.0
            for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:(N1 - 1)
                idx0 = ix + N1 * (iy + N2 * iz)
                cx = ix == 0 ? 0 : N1 - ix; cy = iy == 0 ? 0 : N2 - iy; cz = iz == 0 ? 0 : N3 - iz
                idxc = cx + N1 * (cy + N2 * cz)
                idx0 <= idxc || continue
                use_a = ix <= H1
                hx = use_a ? ix : cx; hy = use_a ? iy : cy; hz = use_a ? iz : cz
                za = use_a ? Z[ix + 1, iy + 1, iz + 1] : Z[cx + 1, cy + 1, cz + 1]
                zc = use_a ? Z[cx + 1, cy + 1, cz + 1] : Z[ix + 1, iy + 1, iz + 1]
                a = 0.5 * (za + conj(zc))
                b = -0.5im * (za - conj(zc))
                ph = ph1[hx + 1] * ph2[hy + 1] * ph3[hz + 1]
                qp = 0.5 * (a + ph * b); qm = 0.5 * (a - ph * b)
                gp = Gp[hx + 1, hy + 1, hz + 1]; gm = Gm[hx + 1, hy + 1, hz + 1]
                em = 0.5 * (abs2(qp) * gp + abs2(qm) * gm)
                e_ref += (idx0 == idxc ? em : 2.0 * em)
            end
            @test abs(e_from_green - e_ref) / max(abs(e_ref), 1.0) < 1e-12

            # Verify out-of-place packed green indexing matches _prepare_bcc_green_from_blend(:packed)
            if R > 0
                gpack = ES._prepare_bcc_green_from_blend(blend, mesh; order=:packed, R, S, T=Float64)
                N = R * S
                for xb in 0:(N - 1), yb in 0:(N - 1), zb in 0:(N - 1)
                    kx = Int(ES._bcc_frequency(Val(R), Val(S), Int32(xb)))
                    ky = Int(ES._bcc_frequency(Val(R), Val(S), Int32(yb)))
                    kz = Int(ES._bcc_frequency(Val(R), Val(S), Int32(zb)))
                    idx_p = zb + N * (yb + N * xb) + 1
                    idx_n = kx + N * (ky + N * kz) + 1
                    @test gpack[idx_p] == gnat[idx_n]
                end
            end
        end
    end

    # ==========================================================================
    # Track 7: GPUCompiler.compile(:llvm) Zero-Spill & ISA Verification Audit
    # ==========================================================================
    @testset "7. GPUCompiler LLVM IR Audit (Zero Local Spills, 2x LDG.128, cp.async, cmpxchg)" begin
        @test isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :GPUCompiler)
        GCmp = CUDA.CUDACore.GPUCompiler
        sm_v = CUDA.CUDACore.SMVersion(v"8.6")
        cfg_val = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                      CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                      kernel=true, libraries=false)
            cfg_ir  = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                      CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                      kernel=true, libraries=false, validate=false)
            function compile_ir(f, tt)
                mi = GCmp.methodinstance(typeof(f), tt)
                try
                    GCmp.JuliaContext() do _; GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_val)); end
                catch err
                    err isa GCmp.InvalidIRError || rethrow(err)
                    for e in err.errors
                        msg = string(e)
                        (occursin("call to an unknown function", msg) && (occursin("__nv_", msg) || occursin("gpu_report_exception", msg) || occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))) || rethrow(err)
                    end
                end
                return GCmp.JuliaContext() do _
                    string(GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_ir))[1])
                end
            end
        # Verify zero dynamically-indexed local-memory allocas (real PTX spills) in LLVM IR
        function has_dyn_alloca(ir::AbstractString)
            alloc_vars = Set{String}()
            for raw in split(ir, "\n")
                s = strip(raw)
                if occursin(" = alloca ", s)
                    push!(alloc_vars, split(s, " =")[1])
                elseif occursin(" = getelementptr ", s)
                    for v in alloc_vars
                        if occursin("ptr " * v * ",", s) || occursin("ptr " * v * " ", s)
                            push!(alloc_vars, split(s, " =")[1])
                            last_op = strip(split(s, ",")[end])
                            occursin("%", split(last_op, " ")[end]) && return true
                            break
                        end
                    end
                end
            end
            return false
        end

        DV32 = CUDA.CuDeviceVector{Float32,CUDA.AS.Global}; DV64 = CUDA.CuDeviceVector{Float64,CUDA.AS.Global}
        DM32 = CUDA.CuDeviceMatrix{Float32,CUDA.AS.Global}; DM64 = CUDA.CuDeviceMatrix{Float64,CUDA.AS.Global}
        DI32 = CUDA.CuDeviceVector{Int32,CUDA.AS.Global}; DU32 = CUDA.CuDeviceVector{UInt32,CUDA.AS.Global}
        CV32 = CUDA.CuDeviceVector{ComplexF32,CUDA.AS.Global}
        PQ32 = CUDA.CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}
        G2_32 = CUDA.CuDeviceVector{NTuple{2,Float32},CUDA.AS.Global}
        T4I32 = CUDA.CuDeviceVector{NTuple{4,Int32},CUDA.AS.Global}
        CP32 = ES.CpAsyncGrid{DV32}
        FX32 = _V15TestFixed32Matrix{CUDA.CuDeviceMatrix{Int32,CUDA.AS.Global},DI32}
        NG32V = ES.NegatedTable{Float32,1,DV32}
        NG32M = ES.NegatedTable{Float32,2,DM32}
        TB32 = Def.TriclinicBox3{Float32}
        BC32 = NTuple{3,DV32}

        ST_PW4 = ES.ProlatePiecewiseStencil{4,Float32,32,CUDA.CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}}
        ST_PW5 = ES.ProlatePiecewiseStencil{5,Float32,32,CUDA.CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}}
        ST_PW6 = ES.ProlatePiecewiseStencil{6,Float32,32,CUDA.CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}}
        ST_Q6_8 = ES.ProlatePiecewiseStencil{6,Float32,32,CUDA.CuDeviceVector{NTuple{8,Float32},CUDA.AS.Global}}
        ST_BS4 = ES.BSplineStencil{4}; ST_BS5 = ES.BSplineStencil{5}

        # 7a. Verify 32B-aligned 2x 16B-aligned LDG.128 path on NTuple{8,Float32} B2/B4 LUTs
        function _test_pw8_kernel!(out::CUDA.CuDeviceVector{Float32,CUDA.AS.Global}, st::ST_Q6_8, u::Float32)
            _, w, d1, d2 = ES.window_stencil_d2(st, u)
            @inbounds out[1] = w[1] + d1[1] + d2[1]
            return
        end
        ir_pw8 = compile_ir(_test_pw8_kernel!, Tuple{DV32, ST_Q6_8, Float32})
        @test occursin("align 16", ir_pw8) && (occursin("i64 16", ir_pw8) || occursin("<4 x float>", ir_pw8))
        @test !occursin("alloca [", ir_pw8) && !occursin("jl_f_throw", ir_pw8)
        src_b4 = read(joinpath(@__DIR__, "..", "src", "electrostatics", "windows", "B4Windows.jl"), String)
        @test count("load <4 x float>, ptr addrspace(1)", src_b4) == 2
        @test count("!invariant.load !0", src_b4) == 2

        # 7b. TriMeshP56 Spread + Triclinic Solve + TriMeshGather (TWODISP=true/false, posq, fc_i32, cp.async, TriclinicBox3)
        for TWODISP in (true, false), BOX in (NTuple{3,Float32}, TB32)
            ir_ts = compile_ir(ES._spread_tri_posq_supercluster_kernel!,
                               Tuple{DV32, DV32, DV32, PQ32, DV32, DV32, DI32, BOX,
                                     Int32, Int32, Int32, ST_PW5, BC32, Val{5}, Int32, Val{TWODISP}})
            @test !has_dyn_alloca(ir_ts) && !occursin("jl_f_throw", ir_ts)
            BOX === NTuple{3,Float32} && @test !occursin("alloca [", ir_ts)

            ir_tg = compile_ir(ES._gather_tri_posq_fc_kernel!,
                               Tuple{FX32, Float32, Nothing, PQ32, DV32, DV32, Nothing, DI32, CP32, CP32, CP32,
                                     BOX, Int32, Int32, Int32, ST_PW5, Float64, Float64, Float64, BC32,
                                     Val{5}, Int32, Val{TWODISP}, Val{false}, Val{false}, Nothing})
            @test occursin("cp.async.ca.shared.global", ir_tg)
            @test occursin("cmpxchg", ir_tg)
            @test !has_dyn_alloca(ir_tg) && !occursin("jl_f_throw", ir_tg)
            BOX === NTuple{3,Float32} && @test !occursin("alloca [", ir_tg)
        end
        ir_tsolv = compile_ir(ES._solve_tri_triclinic_kernel!,
                              Tuple{CV32, CV32, CV32, DV32, DM32, DV32, DM32, Float64, DV64,
                                    Int32, Int32, Int32, Val{true}, Val{true}})
        @test !occursin("alloca [", ir_tsolv) && !occursin("jl_f_throw", ir_tsolv)

        # 7c. MultipoleMesh Spread, MultipoleGather & Fused MultipoleEFT (L=0,1,2; TPA1/2; posq/mu_slot/fc_i32; ortho & TriclinicBox3)
        for (L, ST) in ((0, ST_BS4), (1, ST_Q6_8), (2, ST_BS5), (2, ST_Q6_8))
            MU = L >= 1 ? DM32 : Nothing
            TH = L >= 2 ? DM32 : Nothing
            G2 = L >= 1 ? DM32 : Nothing
            G3 = L >= 2 ? DM32 : Nothing
            MUS = L == 1 ? PQ32 : Nothing
            for TPA in (1, 2)
                ir_msp = compile_ir(ES._spread_multipole_posq_smem_kernel!,
                                    Tuple{DV32, PQ32, MUS, MU, TH, DI32, DI32, TB32,
                                          Int32, Int32, Int32, ST, BC32, Val{L}, Int32, Val{TPA}})
                @test !occursin("alloca [", ir_msp) && !occursin("jl_f_throw", ir_msp)

                ir_mga = compile_ir(ES._gather_multipole_posq_smem_kernel!,
                                    Tuple{DV32, DM32, G2, G3, PQ32, DI32, DI32, CP32, TB32,
                                          Int32, Int32, Int32, ST, BC32, Val{L}, Int32, Val{true}, Val{TPA}})
                @test occursin("cp.async.ca.shared.global", ir_mga)
                @test !has_dyn_alloca(ir_mga) && !occursin("jl_f_throw", ir_mga)

                ir_eft = compile_ir(ES._gather_mp_eft_posq_smem_kernel!,
                                    Tuple{DV32, Nothing, Nothing, Nothing, FX32, Float32,
                                          L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing,
                                          Nothing, Nothing, Nothing, Nothing,
                                          PQ32, MUS, MU, TH, DI32, DI32, CP32, NTuple{3,Float32},
                                          Int32, Int32, Int32, ST, BC32,
                                          Float32, Nothing, Val{L}, Int32, Val{true}, Val{false}, Val{TPA}})
                @test occursin("cp.async.ca.shared.global", ir_eft)
                @test occursin("cmpxchg", ir_eft)
                @test !occursin("alloca [", ir_eft) && !occursin("jl_f_throw", ir_eft)
            end
            ir_eft_tb = compile_ir(ES._gather_mp_eft_posq_smem_kernel!,
                                   Tuple{DV32, Nothing, Nothing, Nothing, FX32, Float32,
                                         L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing,
                                         Nothing, Nothing, Nothing, Nothing,
                                         PQ32, MUS, MU, TH, DI32, DI32, CP32, TB32,
                                         Int32, Int32, Int32, ST, BC32,
                                         Float32, Nothing, Val{L}, Int32, Val{true}, Val{false}, Val{1}})
            @test !has_dyn_alloca(ir_eft_tb) && !occursin("jl_f_throw", ir_eft_tb)

            ir_eft_g = compile_ir(ES._gather_mp_eft_global_kernel!,
                                  Tuple{DV32, DV32, DV32, DV32,
                                        L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing, L >= 1 ? DV32 : Nothing,
                                        DV32, DM32, G2, G3,
                                        DV64, DV64, DV64, DV32, MU, TH, Nothing, Int32,
                                        DV32, TB32, Int32, Int32, Int32, ST,
                                        Float32, Nothing, Val{L}, Val{true}, Val{true}})
            @test !has_dyn_alloca(ir_eft_g) && !occursin("jl_f_throw", ir_eft_g)
        end

        # 7d. FieldGather (cp.async, dynamic SMEM, TPA2/TPA4, slot_out=true, ortho & TriclinicBox3)
        for TPA in (2, 4)
            ir_fg = compile_ir(ES._gather_field_tpa_posq_kernel!,
                               Tuple{DV32, DV32, DV32, DV32, PQ32, Nothing, DI32, CP32, NTuple{3,Float32},
                                     Int32, Int32, Int32, ST_PW4, BC32, Val{4}, Int32, Val{TPA}, Val{true}, Val{true}, Val{true}})
            @test occursin("cp.async.ca.shared.global", ir_fg)
            @test !occursin("alloca [", ir_fg) && !occursin("jl_f_throw", ir_fg)
        end
        ir_fg_tb = compile_ir(ES._gather_field_tpa_posq_kernel!,
                              Tuple{DV32, DV32, DV32, DV32, PQ32, Nothing, DI32, CP32, TB32,
                                    Int32, Int32, Int32, ST_PW4, BC32, Val{4}, Int32, Val{2}, Val{true}, Val{true}, Val{true}})
        @test !has_dyn_alloca(ir_fg_tb) && !occursin("jl_f_throw", ir_fg_tb)

        # 7e. PencilKernels 64^3 Nyquist-packed Z-solve (Val(1) & Val(3) with NegatedTable, ortho & triclinic)
        G3T = Tuple{DV32, DV32, NG32V}; V3T = Tuple{DM32, DM32, NG32M}
        for TRIC in (false, true), VIR in (false, true)
            ir_z3 = compile_ir(ES._pencil_z_solve_batch_kernel!,
                               Tuple{CV32, G3T, V3T, DV64, CV32,
                                     Val{true}, Val{(4, 8)}, Val{(8, 8)}, Val{(8, 8)}, Val{16},
                                     Val{true}, Val{VIR}, Val{3}, Val{TRIC}})
            @test !occursin("alloca [", ir_z3) && !occursin("jl_f_throw", ir_z3) && !occursin("checked_trunc_sint", ir_z3)
        end

        # 7f. SmallMeshPersistent 64^3 XYMODE=2 (XY15) for NF=1, NF=3 (NegatedTable), NF=4, NF=16 (PIMD)
        for (NF, GT, VT) in ((1, DV32, DM32), (3, G3T, V3T), (4, DV32, DM32), (16, DV32, DM32))
            ir_p64 = compile_ir(ES._small_mesh_persistent_kernel!,
                                Tuple{CV32, CV32, GT, VT, DV64, CV32, CV32, CV32, CV32, DU32,
                                      Val{true}, Val{(4, 8)}, Val{(8, 8)}, Val{(8, 8)}, Val{16}, Val{2},
                                      Val{true}, Val{false}, Val{NF}, Val{false}})
            @test !has_dyn_alloca(ir_p64) && !occursin("jl_f_throw", ir_p64) && !occursin("checked_trunc_sint", ir_p64)
        end

        # 7g. SC & Dual Gather with fc_i32 (cmpxchg) + cp.async.8B + dynamic SMEM
        ir_gs32 = compile_ir(ES._gather_ad_lines_posq_smem_fc_kernel!,
                             Tuple{FX32, Float32, Nothing, PQ32, Nothing, Nothing, DI32, CP32, NTuple{3,Float32},
                                   Int32, Int32, Int32, ST_PW5, Float64, BC32, Int32, Val{false}, Val{false}, Nothing})
        @test occursin("cp.async.ca.shared.global", ir_gs32) && occursin("cmpxchg", ir_gs32)
        @test !occursin("alloca [", ir_gs32) && !occursin("jl_f_throw", ir_gs32)

        ir_dg32 = compile_ir(ES._gather_dual_seq_posq_fc_kernel!,
                             Tuple{FX32, Float32, Nothing, PQ32, DV32, Nothing, DI32, CP32, CP32, NTuple{3,Float32},
                                   Int32, Int32, Int32, ST_PW5, Float64, Float64, BC32, Val{5}, Int32, Val{false}, Val{false}, Nothing})
        @test occursin("cp.async.ca.shared.global", ir_dg32) && occursin("cmpxchg", ir_dg32)
        @test !occursin("alloca [", ir_dg32) && !occursin("jl_f_throw", ir_dg32)

        ir_d2t32 = compile_ir(ES._gather_dual_tpa2_posq_fc_kernel!,
                              Tuple{FX32, Float32, Nothing, PQ32, DV32, Nothing, DI32, CP32, CP32, NTuple{3,Float32},
                                    Int32, Int32, Int32, ST_PW5, Float64, Float64, BC32, Val{5}, Int32, Val{true}, Val{false}, Val{false}, Nothing})
        @test occursin("cp.async.ca.shared.global", ir_d2t32) && occursin("cmpxchg", ir_d2t32)
        @test !occursin("alloca [", ir_d2t32) && !occursin("jl_f_throw", ir_d2t32)

        # 7h. BCC Val(ENERGY) Z-green kernel (WRITE_PLANE=true/false) & out-of-place green kernel
        for (R, S, B) in ((1, 16, 4), (3, 8, 8), (1, 32, 4)), WP in (true, false)
            ir_bz = compile_ir(ES._bcc_fft_z_green_kernel!,
                               Tuple{CV32, G2_32, CV32, T4I32, DV64, Val{R}, Val{S}, Val{B}, Val{true}, Val{WP}})
            @test !has_dyn_alloca(ir_bz) && !occursin("jl_f_throw", ir_bz)
        end
        ir_bgo = compile_ir(ES._bcc_device_green_out_kernel!,
                            Tuple{G2_32, DV32, DV32, DV32, G2_32, G2_32,
                                  CUDA.CuDeviceVector{ComplexF64,CUDA.AS.Global},
                                  CUDA.CuDeviceVector{ComplexF64,CUDA.AS.Global},
                                  CUDA.CuDeviceVector{ComplexF64,CUDA.AS.Global},
                                  Float32, Float32, Float32, Float32, DV32,
                                  Int32, Int32, Int32, Int32, Val{1}, Val{32}, Val{true}, Val{false}})
        @test !occursin("alloca [", ir_bgo) && !occursin("jl_f_throw", ir_bgo)
    end
end
