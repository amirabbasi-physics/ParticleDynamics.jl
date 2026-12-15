using Test
using LinearAlgebra
using Random
using StaticArrays
using CUDA
using ParticleDynamics

const Def = ParticleDynamics.Definitions
const ES = ParticleDynamics.Electrostatics

# Load TriclinicInfluence & SmallMeshFFT directly if Electrostatics.jl has not yet wired their includes
# (allows standalone verification before integration AND tests ES directly once wired).
const _HAS_TRICLINIC_IN_ES = isdefined(ES, :triclinic_kvec)
const _HAS_SMALL_FFT_IN_ES = isdefined(ES, :_small_fft_1cta_layout)

module _V13StandaloneTestBridge
    using CUDA
    using LinearAlgebra
    using ParticleDynamics
    const Definitions = ParticleDynamics.Definitions
    const ES = ParticleDynamics.Electrostatics
    using ParticleDynamics.Electrostatics:
        ElectrostaticsSpec, GaussianSplit, AnyProlateSplit, GaussianSpectral, ProlateSpectral,
        spectral_g, spectral_g_only, _const_ro, _is_nyquist, _accum_sym6, _full_r2c_modes,
        _octant_modes, _fft_pad, _ch_g, _ch_vc, _const_ch, _nf_count, _nf_val,
        _block_accumulate1!, _block_accumulate7!, _block_accumulate_ch1!, _block_accumulate_ch7!,
        _warp_sum, _pencil_dims, _pencil_z_tile_eval!,
        _butterfly2, _butterfly3, _butterfly4, _butterfly5, _butterfly6,
        _butterfly7, _butterfly8, _butterfly9, _butterfly10,
        _butterfly_tuple, _store_tuple!, _bf_step!, _bf_eval_realpair, _bf_store_realpair!,
        _bf_eval_odd2row, _bf_store_odd2row!, _reverse_val,
        _r2c_pair_combine, _c2r_pack_elem, _c2r_x_load_tuple, _xy15_stage!, _xy15_x_fwd_rest!,
        _xy2bcf_layout, _xy2bcf_r2c_y_fwd!, _xy2bcf_c2r_x_bwd!, _xy_slice_bases,
        _xy2bcf_odd_layout, _xy2bcf_odd_r2c_y_fwd!, _xy2bcf_odd_c2r_x_bwd!,
        _odd_c2r_pack_elem, _odd_c2r_x_load_tuple,
        window_deconvolution, window_alias_table, _prolate_quadrature,
        _influence_tables, _stream_is_capturing, ensure_influence_table!,
        CompactPencilFFTPlan, _device_caps, _device_max_threads_per_block, _configure_compact_smem!

    const _REPO = dirname(@__DIR__)
    if !isdefined(ES, :triclinic_kvec)
        include(joinpath(_REPO, "src/electrostatics/influence/TriclinicInfluence.jl"))
    end
    if !isdefined(ES, :_small_fft_1cta_layout)
        include(joinpath(_REPO, "src/electrostatics/fft/SmallMeshFFT.jl"))
    end
end

const TI = _HAS_TRICLINIC_IN_ES ? ES : _V13StandaloneTestBridge
const SM = _HAS_SMALL_FFT_IN_ES ? ES : _V13StandaloneTestBridge

# Pure CPU reference 1D/3D DFT (no FFTW dependency required)
function _ref_dft1d(x::AbstractVector{ComplexF64}, sign::Int)
    N = length(x)
    out = zeros(ComplexF64, N)
    for k in 0:(N - 1)
        s = 0.0 + 0.0im
        for n in 0:(N - 1)
            ang = sign * 2pi * n * k / N
            s += x[n + 1] * ComplexF64(cos(ang), sin(ang))
        end
        out[k + 1] = s
    end
    return out
end

function _ref_rfft3d(g::Array{Float64,3})
    K1, K2, K3 = size(g)
    K1h = K1 ÷ 2 + 1
    t1 = Array{ComplexF64,3}(undef, K1h, K2, K3)
    for k3 in 1:K3, k2 in 1:K2
        f = _ref_dft1d(ComplexF64.(g[:, k2, k3]), -1)
        t1[:, k2, k3] .= f[1:K1h]
    end
    t2 = similar(t1)
    for k3 in 1:K3, k1 in 1:K1h
        t2[k1, :, k3] .= _ref_dft1d(t1[k1, :, k3], -1)
    end
    t3 = similar(t1)
    for k2 in 1:K2, k1 in 1:K1h
        t3[k1, k2, :] .= _ref_dft1d(t2[k1, k2, :], -1)
    end
    return t3
end

function _ref_irfft3d(spec::Array{ComplexF64,3}, K1::Int)
    K1h, K2, K3 = size(spec)
    t3 = similar(spec)
    for k2 in 1:K2, k1 in 1:K1h
        t3[k1, k2, :] .= _ref_dft1d(spec[k1, k2, :], 1)
    end
    t2 = similar(spec)
    for k3 in 1:K3, k1 in 1:K1h
        t2[k1, :, k3] .= _ref_dft1d(t3[k1, :, k3], 1)
    end
    out = Array{Float64,3}(undef, K1, K2, K3)
    full = Vector{ComplexF64}(undef, K1)
    for k3 in 1:K3, k2 in 1:K2
        for k1 in 0:(K1 - 1)
            full[k1 + 1] = k1 < K1h ? t2[k1 + 1, k2, k3] : conj(t2[K1 - k1 + 1, k2, k3])
        end
        out[:, k2, k3] .= real.(_ref_dft1d(full, 1))
    end
    return out
end

# Exact CPU mirror of 1-CTA in-place DIT2 forward / DIF2 backward 1D transform
function _cpu_dit2_fwd!(v::Vector{ComplexF64}, tw::Vector{ComplexF64}, F::Tuple)
    if length(F) == 1
        R = F[1]
        a = ntuple(k -> v[k], R)
        y = ES._butterfly_tuple(a, Val(-1))
        for k in 1:R; v[k] = y[k]; end
        return v
    end
    R1, R2 = F
    for n1 in 0:(R1 - 1)
        a = ntuple(n2 -> v[n1 + R1 * (n2 - 1) + 1], R2)
        u = ES._butterfly_tuple(a, Val(-1))
        v[n1 + 1] = u[1]
        for k2 in 1:(R2 - 1)
            v[n1 + R1 * k2 + 1] = u[k2 + 1] * tw[n1 * k2 + 1]
        end
    end
    for k2 in 0:(R2 - 1)
        a = ntuple(n1 -> v[(n1 - 1) + R1 * k2 + 1], R1)
        y = ES._butterfly_tuple(a, Val(-1))
        for k1 in 0:(R1 - 1)
            v[k1 + R1 * k2 + 1] = y[k1 + 1]
        end
    end
    return v
end

function _cpu_dif2_bwd!(v::Vector{ComplexF64}, tw::Vector{ComplexF64}, F::Tuple)
    if length(F) == 1
        R = F[1]
        a = ntuple(k -> v[k], R)
        y = ES._butterfly_tuple(a, Val(1))
        for k in 1:R; v[k] = y[k]; end
        return v
    end
    R1, R2 = F
    for k2 in 0:(R2 - 1)
        a = ntuple(k1 -> v[(k1 - 1) + R1 * k2 + 1], R1)
        u = ES._butterfly_tuple(a, Val(1))
        v[R1 * k2 + 1] = u[1]
        for n1 in 1:(R1 - 1)
            v[n1 + R1 * k2 + 1] = u[n1 + 1] * conj(tw[n1 * k2 + 1])
        end
    end
    for n1 in 0:(R1 - 1)
        a = ntuple(k2 -> v[n1 + R1 * (k2 - 1) + 1], R2)
        y = ES._butterfly_tuple(a, Val(1))
        for n2 in 0:(R2 - 1)
            v[n1 + R1 * n2 + 1] = y[n2 + 1]
        end
    end
    return v
end

function _cpu_twiddles(N::Int)
    return [ComplexF64(cos(-2pi * t / N), sin(-2pi * t / N)) for t in 0:(N - 1)]
end

# Reference orthorhombic octant solve energy/virial on CPU
function _cpu_octant_solve_ref(spec::Array{ComplexF64,3}, G_oct::Vector{Float64},
                               Vc_oct::Matrix{Float64}, K1::Int, K2::Int, K3::Int)
    K1h = K1 ÷ 2 + 1; K2h = K2 ÷ 2 + 1
    out = similar(spec)
    acc = zeros(Float64, 7)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
        neg2 = m2 > (K2 >> 1); neg3 = m3 > (K3 >> 1)
        ky_o = neg2 ? (K2 - m2) : m2; kz_o = neg3 ? (K3 - m3) : m3
        oct = m1 + K1h * (ky_o + K2h * kz_o) + 1
        Gm = G_oct[oct]
        z = spec[m1 + 1, m2 + 1, m3 + 1]
        out[m1 + 1, m2 + 1, m3 + 1] = z * Gm
        w = (m1 == 0 || (iseven(K1) && m1 == K1 ÷ 2)) ? 0.5 : 1.0
        a = w * abs2(z)
        a2 = neg2 ? -a : a; a3 = neg3 ? -a : a; a23 = (neg2 != neg3) ? -a : a
        acc[1] += a * Gm
        acc[2] += a * Vc_oct[1, oct]; acc[3] += a * Vc_oct[2, oct]; acc[4] += a * Vc_oct[3, oct]
        acc[5] += a2 * Vc_oct[4, oct]; acc[6] += a3 * Vc_oct[5, oct]; acc[7] += a23 * Vc_oct[6, oct]
    end
    return out, acc
end

function _brute_min_image(box::Def.TriclinicBox3{Float64}, dx::Float64, dy::Float64, dz::Float64)
    s1, s2, s3 = Def.cart_to_frac(box, dx, dy, dz)
    c1, c2, c3 = -round(Int, s1), -round(Int, s2), -round(Int, s3)
    best2 = Inf
    best = (dx, dy, dz)
    for n3 in (c3 - 2):(c3 + 2), n2 in (c2 - 2):(c2 + 2), n1 in (c1 - 2):(c1 + 2)
        sx, sy, sz = Def.frac_to_cart(box, Float64(n1), Float64(n2), Float64(n3))
        cx, cy, cz = dx + sx, dy + sy, dz + sz
        d2 = cx^2 + cy^2 + cz^2
        if d2 < best2
            best2 = d2; best = (cx, cy, cz)
        end
    end
    return best
end

# LQ rotate general 3×3 matrix H (rows = lattice vectors) to lower-triangular TriclinicBox3 (without shear reduction)
function _lq_lower_box(H::Matrix{Float64})
    a = SVector{3,Float64}(H[1, 1], H[1, 2], H[1, 3])
    b = SVector{3,Float64}(H[2, 1], H[2, 2], H[2, 3])
    c = SVector{3,Float64}(H[3, 1], H[3, 2], H[3, 3])
    ax = norm(a); e1 = a / ax
    bx = dot(b, e1); bp = b - bx * e1
    by = norm(bp); e2 = bp / by
    e3 = cross(e1, e2)
    cx = dot(c, e1); cy = dot(c, e2); cz = abs(dot(c, e3))
    return Def.TriclinicBox3{Float64}(ax, by, cz, bx, cx, cy)
end

@testset "v1.3.0 Component 7C & 9.1: Triclinic Geometry, Full R2C Influence & SmallMeshFFT (CPU)" verbose=true begin

    @testset "1. TriclinicBox3 Construction, Layout & Transforms (Float32 & Float64)" begin
        for T in (Float32, Float64)
            tol = T === Float64 ? 1e-13 : 2e-6
            # Orthorhombic lift & compatibility with geom[1:3]
            bo = Def.TriclinicBox3((T(4.0), T(5.0), T(6.0)))
            @test Def.is_orthorhombic(bo)
            @test Def.is_orthorhombic((T(4.0), T(5.0), T(6.0)))
            @test Def.is_minkowski_reduced(bo)
            @test Def.box_lengths(bo, Val(3)) == (T(4.0), T(5.0), T(6.0))
            @test Def.triclinic_volume(bo) ≈ T(120.0)
            @test Def.triclinic_perp_heights(bo) == (T(4.0), T(5.0), T(6.0))
            @test Def.triclinic_perp_heights((T(4.0), T(5.0), T(6.0))) == (T(4.0), T(5.0), T(6.0))
            @test Def.triclinic_volume((T(4.0), T(5.0), T(6.0))) ≈ T(120.0)

            # 60-degree hexagonal cell
            L = T(3.6); Lz = T(5.0)
            bhex = Def.triclinic_box_from_lengths_angles(L, L, Lz, pi / 2, pi / 2, pi / 3; T=T)
            @test !Def.is_orthorhombic(bhex)
            @test Def.is_minkowski_reduced(bhex; atol=T(1e-5))
            @test isapprox(bhex.bx, T(0.5) * L; rtol=tol)
            @test isapprox(bhex.by, T(sqrt(3) / 2) * L; rtol=tol)
            @test isapprox(Def.triclinic_volume(bhex), L * L * T(sqrt(3) / 2) * Lz; rtol=tol)
            h1, h2, h3 = Def.triclinic_perp_heights(bhex)
            @test isapprox(h1, T(sqrt(3) / 2) * L; rtol=tol)
            @test isapprox(h2, T(sqrt(3) / 2) * L; rtol=tol)
            @test isapprox(h3, Lz; rtol=tol)

            # General 3D triclinic cell & 12-element geom_triclinic buffer round-trip
            bt = Def.triclinic_box_from_lengths_angles(4.2, 3.8, 4.5, deg2rad(78.0), deg2rad(103.0), deg2rad(68.0); T=T)
            gvec = Def.triclinic_geom_vector(bt)
            gtup = Def.triclinic_geom_tuple(bt)
            @test length(gvec) == 12 && length(gtup) == 12
            @test Def.box_lengths(gvec, Val(3)) == (bt.ax, bt.by, bt.cz)
            bt2 = Def.triclinic_box_from_geom(gvec, T)
            @test bt2 == bt
            @test Def.triclinic_box_from_geom(gvec[1:6], T).ax == bt.ax
            @test Def.is_orthorhombic(Def.triclinic_box_from_geom(gvec[1:3], T))
            @test Def.triclinic_box_from_geom(bt, Float64) isa Def.TriclinicBox3{Float64}
            @test Def.is_orthorhombic(Def.triclinic_box_from_geom((3.0, 4.0, 5.0), T))

            H = Def.triclinic_matrix(bt)
            @test Def.TriclinicBox3(Matrix(H)).ax ≈ bt.ax
            @test isapprox(Def.triclinic_volume(Matrix(H)), Def.triclinic_volume(bt); rtol=tol)
            hM = Def.triclinic_perp_heights(Matrix(H))
            hb = Def.triclinic_perp_heights(bt)
            for d in 1:3; @test isapprox(hM[d], hb[d]; rtol=tol); end

            # cart_to_frac / frac_to_cart exact round-trip (scalars, NTuple, SVector)
            rng = MersenneTwister(101 + sizeof(T))
            for _ in 1:50
                r = (T(randn(rng) * 3), T(randn(rng) * 3), T(randn(rng) * 3))
                s = Def.cart_to_frac(bt, r)
                r2 = Def.frac_to_cart(bt, s)
                @test norm(Float64.(collect(r2) .- collect(r))) < (T === Float64 ? 1e-13 : 2e-5)
                @test Def.cart_to_frac(bt, SVector{3,T}(r)) ≈ SVector{3,T}(s)
                @test Def.frac_to_cart(bt, SVector{3,T}(s)) ≈ SVector{3,T}(r2)
            end
        end
    end

    @testset "2. Triclinic Wrap, Exact Minimum-Image Delta, Minkowski Reduction & 27 Shifts" begin
        bhex = Def.triclinic_box_from_lengths_angles(1.0, 1.0, 1.2, pi / 2, pi / 2, pi / 3; T=Float64)
        btri = Def.minkowski_reduce(Def.triclinic_box_from_lengths_angles(3.7, 3.3, 4.1, deg2rad(76.0), deg2rad(106.0), deg2rad(66.0); T=Float64))
        # Rhombic dodecahedron & truncated octahedron
        d = 3.0
        brd = Def.TriclinicBox3{Float64}(d, d, d / sqrt(2), 0.0, 0.5 * d, 0.5 * d)
        bto = Def.TriclinicBox3{Float64}(d, 2 * sqrt(2) * d / 3, sqrt(6) * d / 3, d / 3, -d / 3, sqrt(2) * d / 3)

        # Tricky corner-shell point in 60-degree hexagonal cell where sequential back-sub alone fails
        dx, dy, dz = Def.triclinic_delta(bhex, 0.45, 0.40, 0.0)
        bx, by, bz = _brute_min_image(bhex, 0.45, 0.40, 0.0)
        @test norm([dx - bx, dy - by, dz - bz]) < 1e-13
        @test dx^2 + dy^2 + dz^2 < 0.45^2 + 0.40^2

        rng = MersenneTwister(202607)
        for box in (bhex, btri, brd, bto)
            @test Def.is_minkowski_reduced(box; atol=1e-12)
            for _ in 1:150
                ri = (randn(rng) * 4.0, randn(rng) * 4.0, randn(rng) * 4.0)
                rj = (randn(rng) * 4.0, randn(rng) * 4.0, randn(rng) * 4.0)
                # Wrap lands inside [-0.5, 0.5)^3 and differs by integer lattice vector
                rw = Def.triclinic_wrap(box, ri)
                sw = Def.cart_to_frac(box, rw)
                @test all(x -> -0.5 - 1e-12 <= x < 0.5 + 1e-12, sw)
                ds = Def.cart_to_frac(box, ri[1] - rw[1], ri[2] - rw[2], ri[3] - rw[3])
                @test all(x -> abs(x - round(x)) < 1e-12, ds)
                # Already-wrapped point is preserved
                @test Def.triclinic_wrap(box, SVector{3}(rw)) ≈ SVector{3}(rw)

                # Minimum-image displacement matches brute-force 7^3 search & is shift-invariant
                dm = Def.triclinic_delta(box, ri, rj)
                db = _brute_min_image(box, ri[1] - rj[1], ri[2] - rj[2], ri[3] - rj[3])
                @test isapprox(sum(abs2, dm), sum(abs2, db); atol=1e-13, rtol=1e-12)
                @test Def.triclinic_delta(box, SVector{3}(ri), SVector{3}(rj)) ≈ SVector{3}(dm)
                nsh = (rand(rng, -2:2), rand(rng, -2:2), rand(rng, -2:2))
                sh = Def.frac_to_cart(box, nsh[1], nsh[2], nsh[3])
                dm_sh = Def.triclinic_delta(box, ri[1] + sh[1], ri[2] + sh[2], ri[3] + sh[3], rj[1], rj[2], rj[3])
                @test norm(collect(dm_sh) .- collect(dm)) < 1e-12
            end
        end

        # Float32 TwoDiff boundary precision test
        b32 = Def.TriclinicBox3{Float32}(10.0f0, 10.0f0, 10.0f0, 2.5f0, -1.5f0, 2.0f0)
        dx32, dy32, dz32 = Def.triclinic_delta(b32, 4.99999f0, 0.0f0, 0.0f0, -4.99999f0, 0.0f0, 0.0f0)
        @test abs(Float64(dx32) - (-2e-5)) < 1e-6

        # Minkowski shear reduction & unimodular transform U
        bshear = Def.TriclinicBox3{Float64}(3.0, 2.8, 3.5, 11.2, -8.3, 12.1)
        @test !Def.is_minkowski_reduced(bshear)
        bred, U = Def.minkowski_reduce_transform(bshear)
        @test Def.is_minkowski_reduced(bred)
        @test round(Int, det(Float64.(U))) == 1
        @test Def.triclinic_matrix(bred) ≈ U * Def.triclinic_matrix(bshear)
        @test isapprox(Def.triclinic_volume(bred), Def.triclinic_volume(bshear); rtol=1e-14)
        @test Def.minkowski_reduce(bred) == bred

        # Arbitrary rotated 3×3 matrix H -> lower-triangular reduced matrix
        Q = Matrix(qr(randn(MersenneTwister(99), 3, 3)).Q)
        Hrot = Matrix(Def.triclinic_matrix(bshear)) * Q
        Hred = Def.minkowski_reduce(Hrot)
        @test abs(Hred[1, 2]) < 1e-13 && abs(Hred[1, 3]) < 1e-13 && abs(Hred[2, 3]) < 1e-13
        @test Def.is_minkowski_reduced(Def.TriclinicBox3(Hred))
        @test isapprox(Def.triclinic_volume(Hred), abs(det(Hrot)); rtol=1e-13)

        # All 27 shift vectors & ClusterPairs index ordering
        sh27 = Def.triclinic_shift_vectors(btri)
        @test length(sh27) == 27
        @test sh27[14] == (0.0, 0.0, 0.0)
        @test Def.triclinic_shift_vectors(Matrix(Def.triclinic_matrix(btri))) == sh27
        @test Def.triclinic_shift_vectors((3.0, 4.0, 5.0))[14] == (0.0, 0.0, 0.0)
        for iz in -1:1, iy in -1:1, ix in -1:1
            k = Int32((ix + 1) + 3 * (iy + 1) + 9 * (iz + 1))
            sv = Def.triclinic_shift_vec(btri, k)
            @test sv == sh27[k + 1]
            @test norm(collect(sv) .- collect(Def.frac_to_cart(btri, Float64(ix), Float64(iy), Float64(iz)))) < 1e-14
        end
    end

    @testset "3. Triclinic Full R2C Influence: k·r, Orthorhombic Parity, Hermitian, FD Virials & Shear Invariance" begin
        btri = Def.triclinic_box_from_lengths_angles(3.5, 3.2, 3.9, deg2rad(78.0), deg2rad(104.0), deg2rad(67.0); T=Float64)
        bhex = Def.triclinic_box_from_lengths_angles(3.6, 3.6, 4.2, pi / 2, pi / 2, pi / 3; T=Float64)

        # k · r == 2π (m · s) identity & exact kmax bound
        rng = MersenneTwister(3030)
        for _ in 1:40
            m = (rand(rng, -8:8), rand(rng, -8:8), rand(rng, -8:8))
            s = (randn(rng), randn(rng), randn(rng))
            r = Def.frac_to_cart(btri, s)
            kv = TI.triclinic_kvec(btri, Float64(m[1]), Float64(m[2]), Float64(m[3]))
            @test isapprox(kv[1]*r[1] + kv[2]*r[2] + kv[3]*r[3], 2pi * (m[1]*s[1] + m[2]*s[2] + m[3]*s[3]); atol=1e-13)
        end
        km = TI._spectral_kmax_for_triclinic((8, 10, 12), 1, btri)
        km_brute = maximum(let kv = TI.triclinic_kvec(btri, Float64(m1), Float64(m2), Float64(m3))
                               sqrt(kv[1]^2 + kv[2]^2 + kv[3]^2)
                           end for m1 in -12:12, m2 in -15:15, m3 in -18:18)
        @test isapprox(km, km_brute; rtol=1e-14)

        # Orthorhombic reduction parity (Ewald, AD, ik) on even & odd meshes
        alpha = 0.85; sp = ES.GaussianSpectral(alpha); C = 138.935458
        w4 = ES.BSplineWindow(4)
        for mesh in ((8, 8, 8), (9, 8, 7))
            K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1; nmodes = ES._full_r2c_modes(K1, K2, K3)
            bo = Def.TriclinicBox3((3.4, 3.9, 4.3))
            D1, D2, D3 = ES.window_deconvolution(w4, K1), ES.window_deconvolution(w4, K2), ES.window_deconvolution(w4, K3)
            G_e = zeros(Float64, nmodes); V_e = zeros(Float64, 6, nmodes)
            TI.compute_triclinic_influence_host!(G_e, V_e, D1, D2, D3, mesh, bo, C, sp; ewald=true)
            # Check exact match with direct orthorhombic formula & octant sign parity
            Vvol = 3.4 * 3.9 * 4.3
            for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
                idx = m1 + K1h * (m2 + K2 * m3) + 1
                if m1 == 0 && m2 == 0 && m3 == 0
                    @test G_e[idx] == 0.0 && all(iszero, V_e[:, idx])
                    continue
                end
                s2 = m2 <= K2 ÷ 2 ? m2 : m2 - K2
                s3 = m3 <= K3 ÷ 2 ? m3 : m3 - K3
                kx = 2pi * m1 / 3.4; ky = 2pi * s2 / 3.9; kz = 2pi * s3 / 4.3
                k = sqrt(kx^2 + ky^2 + kz^2)
                g, gpk = ES.spectral_g(sp, k)
                cD = (C / Vvol) * D1[m1 + 1] * D2[m2 + 1] * D3[m3 + 1]
                @test isapprox(G_e[idx], cD * g; rtol=1e-13)
                @test isapprox(V_e[1, idx], cD * (g + gpk * kx^2); rtol=1e-13)
                @test isapprox(V_e[2, idx], cD * (g + gpk * ky^2); rtol=1e-13)
                @test isapprox(V_e[3, idx], cD * (g + gpk * kz^2); rtol=1e-13)
                ny1 = iseven(K1) && m1 == K1 ÷ 2; ny2 = iseven(K2) && m2 == K2 ÷ 2; ny3 = iseven(K3) && m3 == K3 ÷ 2
                @test isapprox(V_e[4, idx], (ny1 || ny2) ? 0.0 : cD * gpk * kx * ky; atol=1e-13, rtol=1e-12)
                @test isapprox(V_e[5, idx], (ny1 || ny3) ? 0.0 : cD * gpk * kx * kz; atol=1e-13, rtol=1e-12)
                @test isapprox(V_e[6, idx], (ny2 || ny3) ? 0.0 : cD * gpk * ky * kz; atol=1e-13, rtol=1e-12)
            end
        end

        # Hermitian symmetry + exact 6-component finite-difference virials Vc_ab == -∂G/∂ε_ab
        # across Ewald, optimal AD (nmax=1), and optimal ik (nmax=1) on general triclinic & hexagonal cells!
        mesh = (6, 8, 6); K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1; nmodes = ES._full_r2c_modes(K1, K2, K3)
        D1, D2, D3 = ES.window_deconvolution(w4, K1), ES.window_deconvolution(w4, K2), ES.window_deconvolution(w4, K3)
        U1, U2, U3 = ES.window_alias_table(w4, K1, 1), ES.window_alias_table(w4, K2, 1), ES.window_alias_table(w4, K3, 1)
        δ = 1e-6
        strains = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))

        for box in (bhex, btri), (label, ewald, ik, nmax, T1, T2, T3) in (
                (:ewald, true, false, 0, D1, D2, D3),
                (:ad,    false, false, 1, U1, U2, U3),
                (:ik,    false, true,  1, U1, U2, U3),
            )
            G0 = zeros(Float64, nmodes); V0 = zeros(Float64, 6, nmodes)
            TI.compute_triclinic_influence_host!(G0, V0, T1, T2, T3, mesh, box, C, sp; ewald, ik, nmax)

            # 1. Hermitian symmetry on m1 == 0 and m1 == K1÷2 (exact R2C/C2R reality!)
            for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1)
                m2c = mod(-m2, K2); m3c = mod(-m3, K3)
                for m1 in (0, K1 ÷ 2)
                    i1 = m1 + K1h * (m2 + K2 * m3) + 1
                    i2 = m1 + K1h * (m2c + K2 * m3c) + 1
                    @test isapprox(G0[i1], G0[i2]; atol=1e-13, rtol=1e-12)
                    @test norm(V0[:, i1] .- V0[:, i2]) <= 1e-11 * max(norm(V0[:, i1]), 1.0)
                end
            end

            # 2. Trace mode matches (V1 + V2 + V3) / 3
            Gt = zeros(Float64, nmodes); Vt = zeros(Float64, 6, nmodes)
            TI.compute_triclinic_influence_host!(Gt, Vt, T1, T2, T3, mesh, box, C, sp; ewald, ik, nmax, virial_mode=:trace)
            @test isapprox(Gt, G0; atol=1e-14, rtol=1e-13)
            for idx in 1:nmodes
                @test isapprox(Vt[1, idx], (V0[1, idx] + V0[2, idx] + V0[3, idx]) / 3.0; atol=1e-13, rtol=1e-12)
            end

            # 3. Finite-difference 6-component virials -∂G/∂ε_ab on ALL modes (including Nyquist!)
            H0 = Matrix(Def.triclinic_matrix(box))   # rows = a, b, c; H_col = H0'
            Gp = zeros(Float64, nmodes); Gm = zeros(Float64, nmodes); Vdum = zeros(Float64, 6, nmodes)
            for (c_idx, (a_d, b_d)) in enumerate(strains)
                # Infinitesimal deformation H_col(±δ) = (I ± δ e_a e_b^T) H_col -> H_row(±δ) = H0 * (I ± δ e_b e_a^T)
                M_p = Matrix{Float64}(I, 3, 3); M_p[b_d, a_d] += δ
                M_m = Matrix{Float64}(I, 3, 3); M_m[b_d, a_d] -= δ
                bp = _lq_lower_box(H0 * M_p)
                bm = _lq_lower_box(H0 * M_m)
                TI.compute_triclinic_influence_host!(Gp, Vdum, T1, T2, T3, mesh, bp, C, sp; ewald, ik, nmax, virial_mode=:none)
                TI.compute_triclinic_influence_host!(Gm, Vdum, T1, T2, T3, mesh, bm, C, sp; ewald, ik, nmax, virial_mode=:none)
                fd = -(Gp .- Gm) ./ (2 * δ)
                @test norm(V0[c_idx, :] .- fd) / max(norm(fd), 1e-30) < 1e-7
            end
        end

        # 4. Exact box-shear / Minkowski-reduction invariance of full 3D reciprocal Ewald energy & virial!
        # Take 12 charges in a box H and a unimodularly sheared equivalent box H' = U * H (same lattice).
        # Using exact continuum Fourier transform of point charges on mesh (plane-wave phase exp(-2πi m·s)),
        # verify reciprocal Ewald energy & all 6 virial components are identical across equivalent cells!
        b_base = Def.TriclinicBox3{Float64}(3.2, 3.0, 3.4, 0.7, -0.5, 0.6)
        b_shear = Def.TriclinicBox3{Float64}(3.2, 3.0, 3.4, 0.7 + 3.2, -0.5 + 0.7 - 3.2, 0.6 + 3.0)
        @test isapprox(Def.triclinic_matrix(Def.minkowski_reduce(b_shear)), Def.triclinic_matrix(b_base); atol=1e-14)
        K = (16, 16, 16); K1h = K[1] ÷ 2 + 1; nm = ES._full_r2c_modes(K...)
        rng_s = MersenneTwister(777)
        Nchg = 12
        pos = [SVector{3}(randn(rng_s), randn(rng_s), randn(rng_s)) for _ in 1:Nchg]
        qs = randn(rng_s, Nchg); qs .-= sum(qs) / Nchg
        D_ones = ones(Float64, 16)   # pure Ewald continuum limit (exact shear invariance across equivalent cells)
        sp_ew = ES.GaussianSpectral(0.65)
        function _ewald_ev_tric(box)
            Gf = zeros(Float64, nm); Vf = zeros(Float64, 6, nm)
            TI.compute_triclinic_influence_host!(Gf, Vf, D_ones, D_ones, D_ones, K, box, C, sp_ew; ewald=true)
            E = 0.0; W = zeros(Float64, 6)
            for m3 in 0:(K[3] - 1), m2 in 0:(K[2] - 1), m1 in 0:(K1h - 1)
                idx = m1 + K1h * (m2 + K[2] * m3) + 1
                s2 = m2 <= K[2] ÷ 2 ? m2 : m2 - K[2]
                s3 = m3 <= K[3] ÷ 2 ? m3 : m3 - K[3]
                kv = TI.triclinic_kvec(box, Float64(m1), Float64(s2), Float64(s3))
                rh = 0.0 + 0.0im
                for i in 1:Nchg
                    ph = kv[1]*pos[i][1] + kv[2]*pos[i][2] + kv[3]*pos[i][3]
                    rh += qs[i] * ComplexF64(cos(ph), -sin(ph))
                end
                w = (m1 == 0 || m1 == K[1] ÷ 2) ? 0.5 : 1.0
                a = w * abs2(rh)
                E += a * Gf[idx]
                for c in 1:6; W[c] += a * Vf[c, idx]; end
            end
            return E, W
        end
        E_base, W_base = _ewald_ev_tric(b_base)
        E_shear, W_shear = _ewald_ev_tric(b_shear)
        @test isapprox(E_base, E_shear; rtol=1e-10)
        @test norm(W_base .- W_shear) / norm(W_base) < 1e-10
    end

    @testset "4. SmallMeshFFT 1-CTA Sizing, DIT2/DIF2 3D Exactness, Val(NF), Conjugate Pair & Barrier Logic" begin
        # 1. Dynamic hardware-general 1-CTA SMEM sizing across synthetic GPU opt-in budgets
        for (mesh, nf, budget, expect_fit) in (
                ((20, 20, 20), 1, 100_352, true),
                ((20, 20, 20), 2, 100_352, true),    # Dual 20^3 fits 99 KiB opt-in SMEM!
                ((24, 24, 24), 1, 100_352, true),
                ((24, 24, 24), 2, 100_352, false),   # Dual 24^3 falls back to Persistent on 99 KiB
                ((24, 24, 24), 2, 228_000, true),    # Dual 24^3 fits 1-CTA on 228 KiB Hopper/Blackwell!
                ((27, 27, 27), 1, 100_352, true),    # DHFR PME 27^3 fits 1-CTA on 99 KiB!
                ((27, 27, 27), 2, 100_352, false),   # Dual 27^3 falls back to Persistent on 99 KiB
                ((27, 27, 27), 2, 228_000, true),    # Dual 27^3 fits 1-CTA on 228 KiB!
                ((27, 27, 27), 1,  48_000, false),   # Small-SMEM GPU dynamically falls back!
                ((20, 20, 20), 1,  48_000, true),    # 20^3 fits even 48 KiB SMEM!
                ((28, 28, 28), 1, 228_000, false),   # > 27 -> Persistent tier
                ((36, 36, 36), 1, 228_000, false),
            )
            K1, K2, K3 = mesh; ev = iseven(K1)
            fx = ES._compact_fft_factors(ev ? K1 ÷ 2 : K1)
            fy = ES._compact_fft_factors(K2); fz = ES._compact_fft_factors(K3)
            lay = SM._small_fft_1cta_layout(Float32, K1, K2, K3, ev, fx, fy, fz, nf, budget)
            if expect_fit
                @test lay !== nothing
                @test lay.smem_bytes <= budget
                @test 128 <= lay.threads <= 1024 && lay.threads % 32 == 0
                if length(fx) == 1
                    @test lay.bz == 0 && lay.xscr_elems == 0
                else
                    @test lay.bz >= 1 && lay.xscr_elems > 0
                end
            else
                @test lay === nothing
            end
        end

        # 2. Exact bijection of _dit2_freq / _dit2_slot and 1D DIT2 fwd + DIF2 bwd across ALL smooth 4..27
        rng = MersenneTwister(9191)
        for N in (4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 25, 27)
            F = ES._compact_fft_factors(N)
            @test length(F) <= 2
            seen = falses(N)
            for slot in 0:(N - 1)
                k = Int(SM._dit2_freq(Int32(slot), Val(F)))
                @test 0 <= k < N && !seen[k + 1]
                seen[k + 1] = true
                @test Int(SM._dit2_slot(Int32(k), Val(F))) == slot
            end
            x0 = ComplexF64.(randn(rng, N), randn(rng, N))
            Xref = _ref_dft1d(x0, -1)
            tw = _cpu_twiddles(N)
            buf = copy(x0)
            _cpu_dit2_fwd!(buf, tw, F)
            # Verify digit-reversed spectrum matches exact DFT at mapped frequency
            for slot in 0:(N - 1)
                k = Int(SM._dit2_freq(Int32(slot), Val(F)))
                @test abs(buf[slot + 1] - Xref[k + 1]) < 1e-12 * norm(Xref)
            end
            # Multiply by arbitrary real weights at mapped frequencies & run DIF2 backward
            w = rand(rng, N) .+ 0.2
            for slot in 0:(N - 1)
                k = Int(SM._dit2_freq(Int32(slot), Val(F)))
                buf[slot + 1] *= w[k + 1]
            end
            _cpu_dif2_bwd!(buf, tw, F)
            yref = _ref_dft1d(Xref .* w, 1)
            @test norm(buf .- yref) / norm(yref) < 1e-13
        end

        # 3. Full 3D 1-CTA algorithm simulation (even & odd K1, 1-stage & 2-stage X, orthorhombic & triclinic, NF=1,2,3)
        for (mesh, nf, tric) in (((8, 6, 8), 1, false), ((12, 12, 12), 2, false), ((9, 9, 9), 3, false),
                                 ((12, 10, 12), 1, true), ((15, 12, 9), 2, true))
            K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1
            FY = ES._compact_fft_factors(K2); FZ = ES._compact_fft_factors(K3)
            tw_y = _cpu_twiddles(K2); tw_z = _cpu_twiddles(K3)
            grids = [randn(rng, K1, K2, K3) for _ in 1:nf]
            nmodes = tric ? ES._full_r2c_modes(K1, K2, K3) : ES._octant_modes(K1, K2, K3)
            Gs_vec = [rand(rng, nmodes) .+ 0.1 for _ in 1:nf]
            Vcs_mat = [randn(rng, 6, nmodes) for _ in 1:nf]
            if tric
                # Enforce Hermitian symmetry on kx=0 and kx=K1÷2 planes as physical triclinic G_full satisfies
                for ch in 1:nf, kz in 0:(K3 - 1), ky in 0:(K2 - 1)
                    kyc = mod(-ky, K2); kzc = mod(-kz, K3)
                    for kx in (iseven(K1) ? (0, K1 ÷ 2) : (0,))
                        i1 = kx + K1h * (ky + K2 * kz) + 1
                        i2 = kx + K1h * (kyc + K2 * kzc) + 1
                        v = 0.5 * (Gs_vec[ch][i1] + Gs_vec[ch][i2])
                        Gs_vec[ch][i1] = v; Gs_vec[ch][i2] = v
                    end
                end
            end
            Gs_t = Tuple(Gs_vec); Vcs_t = Tuple(Vcs_mat)
            acc_sim = zeros(Float64, 7); acc_ref = zeros(Float64, 7)
            for ch in 0:(nf - 1)
                # Reference 3D R2C -> Solve -> C2R
                sp_ref = _ref_rfft3d(grids[ch + 1])
                if tric
                    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
                        mr = m1 + K1h * (m2 + K2 * m3) + 1
                        z = sp_ref[m1 + 1, m2 + 1, m3 + 1]
                        Gm = ES._ch_g(Gs_t, Int32(ch), Int32(mr))
                        sp_ref[m1 + 1, m2 + 1, m3 + 1] = z * Gm
                        w = (m1 == 0 || (iseven(K1) && m1 == K1 ÷ 2)) ? 0.5 : 1.0
                        a = w * abs2(z)
                        acc_ref[1] += a * Gm
                        for c in 1:6; acc_ref[c + 1] += a * ES._ch_vc(Vcs_t, Int32(c), Int32(ch), Int32(mr)); end
                    end
                else
                    sp_ref, a_ch = _cpu_octant_solve_ref(sp_ref, Gs_vec[ch + 1], Vcs_mat[ch + 1], K1, K2, K3)
                    acc_ref .+= a_ch
                end
                g_ref = _ref_irfft3d(sp_ref, K1)

                # Simulated 1-CTA SMEM DIT2-Y + DIT2-Z + digit-reversed solve + DIF2-Z + DIF2-Y
                sp_s = Array{ComplexF64,3}(undef, K1h, K2, K3)
                for k3 in 1:K3, k2 in 1:K2
                    f = _ref_dft1d(ComplexF64.(grids[ch + 1][:, k2, k3]), -1)
                    sp_s[:, k2, k3] .= f[1:K1h]
                end
                for k3 in 1:K3, k1 in 1:K1h
                    v = copy(sp_s[k1, :, k3]); _cpu_dit2_fwd!(v, tw_y, FY); sp_s[k1, :, k3] .= v
                end
                for k2 in 1:K2, k1 in 1:K1h
                    v = copy(sp_s[k1, k2, :]); _cpu_dit2_fwd!(v, tw_z, FZ); sp_s[k1, k2, :] .= v
                end
                K2h = K2 ÷ 2 + 1
                for z_slot in 0:(K3 - 1), y_slot in 0:(K2 - 1), kx in 0:(K1h - 1)
                    ky = Int(SM._dit2_freq(Int32(y_slot), Val(FY)))
                    kz = Int(SM._dit2_freq(Int32(z_slot), Val(FZ)))
                    neg2 = !tric && (ky > (K2 >> 1)); neg3 = !tric && (kz > (K3 >> 1))
                    mr = tric ? (kx + K1h * (ky + K2 * kz) + 1) :
                                (kx + K1h * ((neg2 ? (K2 - ky) : ky) + K2h * (neg3 ? (K3 - kz) : kz)) + 1)
                    z = sp_s[kx + 1, y_slot + 1, z_slot + 1]
                    Gm = ES._ch_g(Gs_t, Int32(ch), Int32(mr))
                    sp_s[kx + 1, y_slot + 1, z_slot + 1] = z * Gm
                    w = (kx == 0 || (iseven(K1) && kx == K1 ÷ 2)) ? 0.5 : 1.0
                    a = w * abs2(z)
                    a2 = neg2 ? -a : a; a3 = neg3 ? -a : a; a23 = (neg2 != neg3) ? -a : a
                    acc_sim[1] += a * Gm
                    acc_sim[2] += a * ES._ch_vc(Vcs_t, Int32(1), Int32(ch), Int32(mr))
                    acc_sim[3] += a * ES._ch_vc(Vcs_t, Int32(2), Int32(ch), Int32(mr))
                    acc_sim[4] += a * ES._ch_vc(Vcs_t, Int32(3), Int32(ch), Int32(mr))
                    acc_sim[5] += a2 * ES._ch_vc(Vcs_t, Int32(4), Int32(ch), Int32(mr))
                    acc_sim[6] += a3 * ES._ch_vc(Vcs_t, Int32(5), Int32(ch), Int32(mr))
                    acc_sim[7] += a23 * ES._ch_vc(Vcs_t, Int32(6), Int32(ch), Int32(mr))
                end
                for k2 in 1:K2, k1 in 1:K1h
                    v = copy(sp_s[k1, k2, :]); _cpu_dif2_bwd!(v, tw_z, FZ); sp_s[k1, k2, :] .= v
                end
                for k3 in 1:K3, k1 in 1:K1h
                    v = copy(sp_s[k1, :, k3]); _cpu_dif2_bwd!(v, tw_y, FY); sp_s[k1, :, k3] .= v
                end
                g_sim = Array{Float64,3}(undef, K1, K2, K3)
                full = Vector{ComplexF64}(undef, K1)
                for k3 in 1:K3, k2 in 1:K2
                    for k1 in 0:(K1 - 1)
                        full[k1 + 1] = k1 < K1h ? sp_s[k1 + 1, k2, k3] : conj(sp_s[K1 - k1 + 1, k2, k3])
                    end
                    g_sim[:, k2, k3] .= real.(_ref_dft1d(full, 1))
                end
                @test norm(g_sim .- g_ref) / norm(g_ref) < 1e-12
            end
            @test norm(acc_sim .- acc_ref) / max(norm(acc_ref), 1e-30) < 1e-12
        end

        # 4. Val(NF) channel helpers (_ch_g, _ch_vc, _nf_count, _nf_val, _nf_is_batched)
        @test ES._nf_count(Val(false)) == 1 && ES._nf_count(Val(true)) == 2 && ES._nf_count(Val(3)) == 3
        @test ES._nf_val(Val(false)) === Val(1) && ES._nf_val(Val(true)) === Val(2) && ES._nf_val(Val(4)) === Val(4)
        @test ES._nf_is_batched(Val(1)) === Val(false) && ES._nf_is_batched(Val(3)) === Val(true)
        g1 = [1.0, 2.0, 3.0]; g2 = [4.0, 5.0, 6.0]; g3 = [-7.0, -8.0, -9.0]
        gmat = hcat(g1, g2, g3)
        @test ES._ch_g(g1, Int32(2), Int32(2)) == 2.0                 # shared PIMD single-G
        @test ES._ch_g((g1, g2, g3), Int32(2), Int32(3)) == -9.0      # heterogeneous NF=3 tuple
        @test ES._ch_g(gmat, Int32(1), Int32(2)) == 5.0               # stacked per-replica matrix
        vc3 = reshape(collect(1.0:36.0), 6, 3, 2)
        @test ES._ch_vc(vc3, Int32(4), Int32(1), Int32(2)) == vc3[4, 2, 2]

        # 5. Conjugate-paired `_load_g_oct_tuple` / `_solve_scale_store!` / `_solve_store_selfconj!` parity
        for N in (12, 15, 16, 20, 24, 27, 30, 36, 45, 48, 60, 64, 80, 96, 100, 120, 128)
            F = ES._compact_fft_factors(N)
            R = F[end]; M = N ÷ R; Nh = N ÷ 2 + 1
            Goct = rand(rng, Nh) .+ 0.1
            y_all = [ComplexF64(randn(rng), randn(rng)) for _ in 1:N]
            dst_pair = zeros(ComplexF64, N)
            et_pair = 0.0
            for j in 0:(M ÷ 2)
                y = ntuple(r -> y_all[j + (r - 1) * M + 1], R)
                if j == 0
                    et_pair = ES._solve_store_selfconj!(dst_pair, Int32(1), Int32(M), y, Int32(1), Int32(1),
                                                        Goct, Int32(0), et_pair, Val(N), Val(M), Val(false), Val(true))
                elseif iseven(M) && j == M ÷ 2
                    et_pair = ES._solve_store_selfconj!(dst_pair, Int32(j + 1), Int32(M), y, Int32(1), Int32(1),
                                                        Goct, Int32(0), et_pair, Val(N), Val(M), Val(true), Val(true))
                else
                    gs = ES._load_g_oct_tuple(Goct, Int32(0), Int32(1), Int32(1), Int32(j), Val(N), Val(M), Val(R))
                    et_pair = ES._solve_scale_store!(dst_pair, Int32(j + 1), Int32(M), y, gs, et_pair, Val(false), Val(true))
                    jc = M - j
                    yc = ntuple(r -> y_all[jc + (r - 1) * M + 1], R)
                    et_pair = ES._solve_scale_store!(dst_pair, Int32(jc + 1), Int32(M), yc, gs, et_pair, Val(true), Val(true))
                end
            end
            dst_ref = [y_all[kz + 1] * Goct[(kz <= N ÷ 2 ? kz : N - kz) + 1] for kz in 0:(N - 1)]
            et_ref = sum(abs2(y_all[kz + 1]) * Goct[(kz <= N ÷ 2 ? kz : N - kz) + 1] for kz in 0:(N - 1))
            @test norm(dst_pair .- dst_ref) / norm(dst_ref) < 1e-14
            @test isapprox(et_pair, et_ref; rtol=1e-14)
            dst_flat = zeros(ComplexF64, N)
            et_flat = 0.0
            for j in 0:(M - 1)
                y = ntuple(r -> y_all[j + (r - 1) * M + 1], R)
                et_flat = ES._solve_store_flat!(dst_flat, Int32(j + 1), Int32(M), y, Int32(1), Int32(1),
                                                Int32(j), Goct, Int32(0), et_flat, Val(N), Val(M), Val(true))
            end
            @test norm(dst_flat .- dst_ref) / norm(dst_ref) < 1e-14
            @test isapprox(et_flat, et_ref; rtol=1e-14)
        end

        # 6. Cooperative-groups self-resetting flip-bit grid barrier arithmetic (random arrival orders)
        for nblocks in (UInt32(1), UInt32(2), UInt32(7), UInt32(30), UInt32(36), UInt32(72))
            bar = UInt32(0)
            for gen in 1:10
                order = randperm(rng, Int(nblocks))
                old_arrs = Vector{UInt32}(undef, Int(nblocks))
                for (step, blk) in enumerate(order)
                    nb = blk == 1 ? (UInt32(0x80000000) - (nblocks - UInt32(1))) : UInt32(1)
                    old_arrs[blk] = bar
                    bar += nb
                    if step < Int(nblocks)
                        # Before the last CTA arrives, NO CTA sees bit 31 flipped!
                        for prev in order[1:step]
                            @test ((bar ⊻ old_arrs[prev]) & UInt32(0x80000000)) == UInt32(0)
                        end
                    end
                end
                # Once the last CTA arrives, ALL CTAs see bit 31 flipped and low 31 bits reset to 0!
                @test (bar & UInt32(0x7fffffff)) == UInt32(0)
                for blk in 1:Int(nblocks)
                    @test ((bar ⊻ old_arrs[blk]) & UInt32(0x80000000)) != UInt32(0)
                end
            end
        end

        # 7. `_smem_line_base` & real GPUCompiler CUDA-IR validation of `_small_mesh_1cta_kernel!`
        #    (verifies all 1-stage & 2-stage `_smem_axis_inplace!` `:x`/`:y`/`:z` `@generated` expansions).
        @test SM._smem_line_base(Int32(5), Int32(100), Int32(0), Int32(0), Val(:x)) == Int32(106)
        @test SM._smem_line_base(Int32(14), Int32(0), Int32(13), Int32(312), Val(:y)) == Int32(314)
        @test SM._smem_line_base(Int32(315), Int32(0), Int32(312), Int32(7488), Val(:z)) == Int32(7492)
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :GPUCompiler)
            GCmp = CUDA.CUDACore.GPUCompiler
            sm_v = CUDA.CUDACore.SMVersion(v"8.6")
            cfg_val = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                          CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                          kernel=true, libraries=false)
            cfg = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                      CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                      kernel=true, libraries=false, validate=false)
            DV32 = CUDA.CuDeviceVector{Float32, CUDA.AS.Global}
            CV32 = CUDA.CuDeviceVector{ComplexF32, CUDA.AS.Global}
            DM32 = CUDA.CuDeviceMatrix{Float32, CUDA.AS.Global}
            FV64 = CUDA.CuDeviceVector{Float64, CUDA.AS.Global}
            for (GT, EV, FX, FY, FZ, EN, VIR, TRI) in (
                (CV32, true,  (10,),  (4, 5), (4, 5), false, false, false),
                (CV32, true,  (3, 4), (4, 6), (4, 6), true,  true,  false),
                (DV32, false, (3, 9), (3, 9), (3, 9), true,  true,  true),
            )
                tt = Tuple{GT, DV32, DM32, FV64, CV32, CV32, CV32, CV32, Int32, Int32, Int32,
                           Val{EV}, Val{FX}, Val{FY}, Val{FZ}, Val{EN}, Val{VIR}, Val{1}, Val{TRI}}
                mi = GCmp.methodinstance(typeof(SM._small_mesh_1cta_kernel!), tt)
                try
                    GCmp.JuliaContext() do _; GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_val)); end
                catch err
                    err isa GCmp.InvalidIRError || rethrow(err)
                    for e in err.errors
                        msg = string(e)
                        (occursin("call to an unknown function", msg) && (occursin("__nv_", msg) || occursin("gpu_report_exception", msg) || occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))) || rethrow(err)
                    end
                end
                ir_len = GCmp.JuliaContext() do _
                    length(string(GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg))[1]))
                end
                @test ir_len > 10_000
            end
        end
    end

end
