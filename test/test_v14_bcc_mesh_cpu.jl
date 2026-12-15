using Test
using LinearAlgebra
using Random
using CUDA
using ParticleDynamics

const ES = ParticleDynamics.Electrostatics
const DEF = ParticleDynamics.Definitions

include("ewald_reference.jl")
include("dispersion_reference.jl")
using .EwaldReference: ewald_reference
using .DispersionReference: dispersion_reference

# ==============================================================================
# CPU Reference Helpers: Two-Coset BCC DFT & Custom Packed (R, S) FFT Simulator
# ==============================================================================

function _dft1d(x::AbstractVector{ComplexF64}, sign::Float64)
    N = length(x)
    y = zeros(ComplexF64, N)
    step = sign * 2.0 * pi / N
    @inbounds for k in 0:(N - 1)
        s = ComplexF64(0.0)
        for n in 0:(N - 1)
            sn, cs = sincos(step * k * n)
            s += x[n + 1] * ComplexF64(cs, sn)
        end
        y[k + 1] = s
    end
    return y
end

function _dft3d(A::Array{ComplexF64,3}, sign::Float64)
    N1, N2, N3 = size(A)
    B = similar(A)
    for k in 1:N3, j in 1:N2; B[:, j, k] = _dft1d(view(A, :, j, k), sign); end
    C = similar(A)
    for k in 1:N3, i in 1:N1; C[i, :, k] = _dft1d(view(B, i, :, k), sign); end
    D = similar(A)
    for j in 1:N2, i in 1:N1; D[i, j, :] = _dft1d(view(C, i, j, :), sign); end
    return D
end

function _bcc_cpu_spread(R::Matrix{Float64}, w::Vector{Float64}, box::NTuple{3,Float64},
                         mesh::NTuple{3,Int}, win::ES.BccSI4Window)
    N1, N2, N3 = mesh
    A = zeros(Float64, N1, N2, N3); B = zeros(Float64, N1, N2, N3)
    c64 = ntuple(i -> Float64(win.c[i]), Val(5))
    invL = (1.0 / box[1], 1.0 / box[2], 1.0 / box[3])
    for i in eachindex(w)
        wi = w[i]; wi == 0.0 && continue
        for (cos_idx, off, G) in ((0, 0.0, A), (1, 0.5, B))
            s1 = R[1, i] * invL[1]; s1 -= floor(s1); u1 = s1 * N1 - off; f1 = floor(u1); b1 = mod(Int(f1) - 1, N1); t1 = u1 - f1
            s2 = R[2, i] * invL[2]; s2 -= floor(s2); u2 = s2 * N2 - off; f2 = floor(u2); b2 = mod(Int(f2) - 1, N2); t2 = u2 - f2
            s3 = R[3, i] * invL[3]; s3 -= floor(s3); u3 = s3 * N3 - off; f3 = floor(u3); b3 = mod(Int(f3) - 1, N3); t3 = u3 - f3
            w1 = ES.bcc_si4_weights(c64, t1); w2 = ES.bcc_si4_weights(c64, t2); w3 = ES.bcc_si4_weights(c64, t3)
            @inbounds for j3 in 0:3
                k3 = mod(b3 + j3, N3) + 1; w3v = wi * w3[j3 + 1]
                for j2 in 0:3
                    k2 = mod(b2 + j2, N2) + 1; w23 = w3v * w2[j2 + 1]
                    for j1 in 0:3
                        k1 = mod(b1 + j1, N1) + 1
                        G[k1, k2, k3] += w23 * w1[j1 + 1]
                    end
                end
            end
        end
    end
    return A, B
end

function _bcc_cpu_solve(A::Array{Float64,3}, B::Array{Float64,3},
                        Gp::Array{Float64,3}, Gm::Array{Float64,3},
                        Vp::Array{Float64,4}, Vm::Array{Float64,4})
    mesh = size(A); N1, N2, N3 = mesh; H1 = N1 ÷ 2; D1 = H1 + 1
    Z = ComplexF64.(A, B)
    Zh = _dft3d(Z, -1.0)
    Ps = copy(Gp); Ms = copy(Gm); ES._bcc_symmetrize_half!(Ps, Ms, mesh)
    blend = ES.prepare_bcc_blend(Ps, Ms, mesh)
    gnat = ES._prepare_bcc_green_from_blend(blend, mesh; order=:natural, T=Float64)
    Zout = similar(Zh)
    E = 0.0; W = zeros(Float64, 6)
    Gp_v = vec(Ps); Gm_v = vec(Ms)
    Vp_m = isempty(Vp) ? zeros(Float64, 6, 0) : reshape(Vp, 6, length(Gp_v))
    Vm_m = isempty(Vm) ? zeros(Float64, 6, 0) : reshape(Vm, 6, length(Gm_v))
    has_v = !isempty(Vp)
    ph1 = ES._bcc_make_phase1d(N1); ph2 = ES._bcc_make_phase1d(N2); ph3 = ES._bcc_make_phase1d(N3)
    for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:(N1 - 1)
        ixc = ix == 0 ? 0 : (N1 - ix); iyc = iy == 0 ? 0 : (N2 - iy); izc = iz == 0 ? 0 : (N3 - iz)
        idx = ix + N1 * (iy + N2 * iz) + 1
        idxc = ixc + N1 * (iyc + N2 * izc) + 1
        ga = gnat[idx]
        za = Zh[ix + 1, iy + 1, iz + 1]; zc = Zh[ixc + 1, iyc + 1, izc + 1]
        Zout[ix + 1, iy + 1, iz + 1] = ComplexF64(ga[1] * real(za) + ga[2] * imag(zc),
                                                  ga[1] * imag(za) + ga[2] * real(zc))
        if idx <= idxc
            use_a = ix <= H1
            hx = use_a ? ix : ixc; hy = use_a ? iy : iyc; hz = use_a ? iz : izc
            hidx = Int32(hx + D1 * (hy + N2 * hz) + 1)
            em, w1, w2, w3, w4, w5, w6 = ES._bcc_energy_virial_mode(
                use_a ? za : zc, use_a ? zc : za, Gp_v[hidx], Gm_v[hidx],
                Vp_m, Vm_m, hidx, Int32(hx), Int32(hy), Int32(hz),
                ph1, ph2, ph3, Val(has_v))
            mult = idx == idxc ? 1.0 : 2.0
            E += mult * em
            if has_v
                W[1] += mult * w1; W[2] += mult * w2; W[3] += mult * w3
                W[4] += mult * w4; W[5] += mult * w5; W[6] += mult * w6
            end
        end
    end
    Zback = _dft3d(Zout, 1.0)
    return real.(Zback), imag.(Zback), E, W
end

function _bcc_cpu_gather(R::Matrix{Float64}, w::Vector{Float64}, PhiA::Array{Float64,3}, PhiB::Array{Float64,3},
                         box::NTuple{3,Float64}, win::ES.BccSI4Window)
    N1, N2, N3 = size(PhiA); N = length(w)
    F = zeros(Float64, 3, N); Ep = zeros(Float64, N)
    c64 = ntuple(i -> Float64(win.c[i]), Val(5))
    invL = (1.0 / box[1], 1.0 / box[2], 1.0 / box[3])
    sL = (N1 * invL[1], N2 * invL[2], N3 * invL[3])
    for i in 1:N
        wi = w[i]; wi == 0.0 && continue
        phi = 0.0; gx = 0.0; gy = 0.0; gz = 0.0
        for (off, P) in ((0.0, PhiA), (0.5, PhiB))
            s1 = R[1, i] * invL[1]; s1 -= floor(s1); u1 = s1 * N1 - off; f1 = floor(u1); b1 = mod(Int(f1) - 1, N1); t1 = u1 - f1
            s2 = R[2, i] * invL[2]; s2 -= floor(s2); u2 = s2 * N2 - off; f2 = floor(u2); b2 = mod(Int(f2) - 1, N2); t2 = u2 - f2
            s3 = R[3, i] * invL[3]; s3 -= floor(s3); u3 = s3 * N3 - off; f3 = floor(u3); b3 = mod(Int(f3) - 1, N3); t3 = u3 - f3
            w1, dw1 = ES.bcc_si4_stencil(c64, t1); w2, dw2 = ES.bcc_si4_stencil(c64, t2); w3, dw3 = ES.bcc_si4_stencil(c64, t3)
            @inbounds for j3 in 0:3
                k3 = mod(b3 + j3, N3) + 1; w3j = w3[j3 + 1]; dw3j = dw3[j3 + 1]
                for j2 in 0:3
                    k2 = mod(b2 + j2, N2) + 1; w2j = w2[j2 + 1]; dw2j = dw2[j2 + 1]
                    for j1 in 0:3
                        k1 = mod(b1 + j1, N1) + 1
                        val = P[k1, k2, k3]
                        phi += val * w1[j1 + 1] * w2j * w3j
                        gx += val * dw1[j1 + 1] * w2j * w3j
                        gy += val * w1[j1 + 1] * dw2j * w3j
                        gz += val * w1[j1 + 1] * w2j * dw3j
                    end
                end
            end
        end
        Ep[i] = 0.25 * wi * phi
        F[1, i] = -0.5 * wi * gx * sL[1]
        F[2, i] = -0.5 * wi * gy * sL[2]
        F[3, i] = -0.5 * wi * gz * sL[3]
    end
    return Ep, F
end

function _bcc_cpu_coulomb_total(R::Matrix{Float64}, q::Vector{Float64}, box::NTuple{3,Float64},
                                sp::ES.BccCoulombSplit, C::Float64; background::Bool=false)
    N = length(q)
    Gp, Gm, Vp, Vm, self_off = ES.bcc_coulomb_influence(sp, box, C; virial=true)
    A, B = _bcc_cpu_spread(R, q, box, sp.mesh, sp.window)
    PhiA, PhiB, E_mesh, W_mesh = _bcc_cpu_solve(A, B, Gp, Gm, Vp, Vm)
    Ep_m, F_m = _bcc_cpu_gather(R, q, PhiA, PhiB, box, sp.window)
    # Real space using BccPairKernel
    pk = ES.device_pair_kernel(sp, Float64)
    rc2 = sp.cutoff^2
    E_real = 0.0; F_real = zeros(Float64, 3, N); W_real = zeros(Float64, 6)
    for i in 1:N, j in (i + 1):N
        dx = R[1, i] - R[1, j]; dx -= round(dx / box[1]) * box[1]
        dy = R[2, i] - R[2, j]; dy -= round(dy / box[2]) * box[2]
        dz = R[3, i] - R[3, j]; dz -= round(dz / box[3]) * box[3]
        r2 = dx * dx + dy * dy + dz * dz
        r2 < rc2 || continue
        r = sqrt(r2); invr = 1.0 / r
        ep, fp = ES.pair_kernel(pk, r, invr)
        s = C * q[i] * q[j]; f = s * fp
        E_real += s * ep
        F_real[1, i] += f * dx; F_real[2, i] += f * dy; F_real[3, i] += f * dz
        F_real[1, j] -= f * dx; F_real[2, j] -= f * dy; F_real[3, j] -= f * dz
        W_real[1] += f * dx * dx; W_real[2] += f * dy * dy; W_real[3] += f * dz * dz
        W_real[4] += f * dx * dy; W_real[5] += f * dx * dz; W_real[6] += f * dy * dz
    end
    selfc = sp.far_at_zero - 2.0 * self_off
    E_self = -0.5 * C * selfc * sum(abs2, q)
    Q = sum(q); V = prod(box)
    E_bg = background ? (-C * ES.background_coefficient(sp) * Q * Q / V) : 0.0
    W_tot = W_real .+ W_mesh
    if background
        W_tot[1] += E_bg; W_tot[2] += E_bg; W_tot[3] += E_bg
    end
    return (E=E_real + E_mesh + E_self + E_bg, E_mesh=E_mesh, E_mesh_gather=sum(Ep_m),
            F=F_real .+ F_m, F_mesh=F_m, W=W_tot, W_mesh=W_mesh, self_off=self_off)
end

function _bcc_cpu_dispersion_total(R::Matrix{Float64}, s6::Vector{Float64}, box::NTuple{3,Float64},
                                   sp::ES.BccDispersionSplit)
    N = length(s6)
    Gp, Gm, Vp, Vm, _, _, sc = ES.bcc_dispersion_influence(sp.base, sp.mesh, box, sp.window; alias_order=sp.alias_order, virial=true)
    A, B = _bcc_cpu_spread(R, s6, box, sp.mesh, sp.window)
    PhiA, PhiB, E_mesh, W_mesh = _bcc_cpu_solve(A, B, Gp, Gm, Vp, Vm)
    Ep_m, F_m = _bcc_cpu_gather(R, s6, PhiA, PhiB, box, sp.window)
    rc2 = sp.cutoff^2
    E_real = 0.0; F_real = zeros(Float64, 3, N); W_real = zeros(Float64, 6)
    for i in 1:N, j in (i + 1):N
        dx = R[1, i] - R[1, j]; dx -= round(dx / box[1]) * box[1]
        dy = R[2, i] - R[2, j]; dy -= round(dy / box[2]) * box[2]
        dz = R[3, i] - R[3, j]; dz -= round(dz / box[3]) * box[3]
        r2 = dx * dx + dy * dy + dz * dz
        r2 < rc2 || continue
        corr, fcorr = ES.dispersion_long_range_correction(sp, r2)
        ir2 = 1.0 / r2; ir6 = ir2 * ir2 * ir2
        ep = -(ir6 - corr)
        fp = -(6.0 * ir6 * ir2 - fcorr)
        s = s6[i] * s6[j]; f = s * fp
        E_real += s * ep
        F_real[1, i] += f * dx; F_real[2, i] += f * dy; F_real[3, i] += f * dz
        F_real[1, j] -= f * dx; F_real[2, j] -= f * dy; F_real[3, j] -= f * dz
        W_real[1] += f * dx * dx; W_real[2] += f * dy * dy; W_real[3] += f * dz * dz
        W_real[4] += f * dx * dy; W_real[5] += f * dx * dz; W_real[6] += f * dy * dz
    end
    E_self = 0.5 * sc * sum(abs2, s6)
    zcoef = ES.dispersion_zero_mode_coefficient(sp)
    E_z = -zcoef * sum(s6)^2 / prod(box)
    W_tot = W_real .+ W_mesh
    W_tot[1] += E_z; W_tot[2] += E_z; W_tot[3] += E_z
    return (E=E_real + E_mesh + E_self + E_z, E_mesh=E_mesh, E_mesh_gather=sum(Ep_m),
            F=F_real .+ F_m, F_mesh=F_m, W=W_tot, W_mesh=W_mesh)
end

# Exact CPU mirror of the custom GPU warp-shuffle / mixed-radix `(R, S)` 1D FFT & 3D pipeline.
function _cpu_bcc_line_fft(a::Vector{ComplexF32}, R::Int, S::Int, roots::Vector{ComplexF32}, inv::Bool)
    N = R * S
    # Lane-grouped representation: cols[r+1, l+1] = a[r*S + l + 1]
    cols = [a[r * S + l + 1] for r in 0:(R - 1), l in 0:(S - 1)]
    function odd_pass!()
        R == 1 && return
        for l in 1:S
            t = ES._bcc_odd_dft(ntuple(r -> cols[r, l], Val(R)), Val(inv))
            for r in 1:R; cols[r, l] = t[r]; end
        end
    end
    function tw_pass!()
        R == 1 && return
        for r in 1:(R - 1), l in 0:(S - 1)
            tw = roots[S + r * S + l + 1]
            cols[r + 1, l + 1] = ES._cf32_mul(cols[r + 1, l + 1], inv ? conj(tw) : tw)
        end
    end
    function subwarp_pass!()
        h = inv ? 1 : (S ÷ 2)
        while inv ? (h < S) : (h >= 1)
            next_c = similar(cols)
            for r in 1:R
                vals = [cols[r, l + 1] for l in 0:(S - 1)]
                if inv
                    for l in 0:(S - 1)
                        hi = (l & h) != 0
                        if h == 2 && hi && ((l & 1) != 0)
                            vals[l + 1] = ES._cf32_rot_p(vals[l + 1])
                        elseif h >= 4 && hi
                            vals[l + 1] = ES._cf32_mul(vals[l + 1], conj(roots[(l & (h - 1)) * (S ÷ (2 * h)) + 1]))
                        end
                    end
                end
                for l in 0:(S - 1)
                    partner = vals[(l ⊻ h) + 1]
                    v = (l & h) != 0 ? (partner - vals[l + 1]) : (partner + vals[l + 1])
                    if !inv
                        hi = (l & h) != 0
                        if h == 2 && hi && ((l & 1) != 0)
                            v = ES._cf32_rot_m(v)
                        elseif h >= 4 && hi
                            v = ES._cf32_mul(v, roots[(l & (h - 1)) * (S ÷ (2 * h)) + 1])
                        end
                    end
                    next_c[r, l + 1] = v
                end
            end
            cols = next_c
            h = inv ? (h * 2) : (h ÷ 2)
        end
    end
    if inv; subwarp_pass!(); tw_pass!(); odd_pass!()
    else; odd_pass!(); tw_pass!(); subwarp_pass!()
    end
    out = Vector{ComplexF32}(undef, N)
    for r in 0:(R - 1), l in 0:(S - 1); out[r * S + l + 1] = cols[r + 1, l + 1]; end
    return out
end

function _cpu_bcc_custom_convolve(A::Array{Float32,3}, B::Array{Float32,3},
                                  Gp::Array{Float64,3}, Gm::Array{Float64,3})
    N = size(A, 1); R, S, Bblk, _, _ = ES._bcc_fft_params(N)
    roots = ES._bcc_make_roots(R, S); tasks = ES._bcc_make_tasks(R, S, Bblk)
    green = ES.prepare_bcc_green(Gp, Gm, (N, N, N); order=:packed, R, S, T=Float32)
    # Pass 1: xy forward -> plane[yb+1, xb+1, z+1]
    plane = Array{ComplexF32,3}(undef, N, N, N)
    for iz in 1:N
        sh = Array{ComplexF32,2}(undef, N, N)
        for iy in 1:N
            line = [ComplexF32(A[ix, iy, iz], B[ix, iy, iz]) for ix in 1:N]
            sh[iy, :] = _cpu_bcc_line_fft(line, R, S, roots, false)
        end
        for xb in 1:N
            plane[:, xb, iz] = _cpu_bcc_line_fft(sh[:, xb], R, S, roots, false)
        end
    end
    # Pass 2: z_green via conjugate tasks
    vR = Val(R); vS = Val(S)
    for (x, y, xp, yp) in tasks
        self = (x == xp) && (y == yp)
        za_f = Array{ComplexF32,2}(undef, N, Bblk)
        zb_f = Array{ComplexF32,2}(undef, N, Bblk)
        for w in 0:(Bblk - 1)
            za_f[:, w + 1] = _cpu_bcc_line_fft([plane[y + w + 1, x + 1, iz] for iz in 1:N], R, S, roots, false)
            if !self
                wc = Int(ES._bcc_conj_bin(vR, vS, Int32(y + w))) & (Bblk - 1)
                zb_f[:, wc + 1] = _cpu_bcc_line_fft([plane[yp + wc + 1, xp + 1, iz] for iz in 1:N], R, S, roots, false)
            end
        end
        za_b = similar(za_f); zb_b = similar(zb_f)
        for w in 0:(Bblk - 1)
            wc = Int(ES._bcc_conj_bin(vR, vS, Int32(y + w))) & (Bblk - 1)
            la = Vector{ComplexF32}(undef, N); lb = Vector{ComplexF32}(undef, N)
            for zb in 0:(N - 1)
                zc = Int(ES._bcc_conj_bin(vR, vS, Int32(zb)))
                ga = green[zb + N * ((Int(y) + w) + N * Int(x)) + 1]
                la[zb + 1] = ES._bcc_apply_green(ga, za_f[zb + 1, w + 1], (self ? za_f : zb_f)[zc + 1, wc + 1])
                if !self
                    gb = green[zb + N * ((Int(yp) + wc) + N * Int(xp)) + 1]
                    lb[zb + 1] = ES._bcc_apply_green(gb, zb_f[zb + 1, wc + 1], za_f[zc + 1, w + 1])
                end
            end
            za_b[:, w + 1] = _cpu_bcc_line_fft(la, R, S, roots, true)
            !self && (zb_b[:, wc + 1] = _cpu_bcc_line_fft(lb, R, S, roots, true))
        end
        for w in 0:(Bblk - 1), iz in 1:N
            plane[y + w + 1, x + 1, iz] = za_b[iz, w + 1]
            !self && (plane[yp + w + 1, xp + 1, iz] = zb_b[iz, w + 1])
        end
    end
    # Pass 3: xy inverse -> Aout, Bout
    Aout = similar(A); Bout = similar(B)
    for iz in 1:N
        sh = Array{ComplexF32,2}(undef, N, N)
        for xb in 1:N; sh[xb, :] = _cpu_bcc_line_fft(plane[:, xb, iz], R, S, roots, true); end
        for iy in 1:N
            line = _cpu_bcc_line_fft(sh[:, iy], R, S, roots, true)
            for ix in 1:N; Aout[ix, iy, iz] = real(line[ix]); Bout[ix, iy, iz] = imag(line[ix]); end
        end
    end
    return Aout, Bout
end

# ==============================================================================
# Test Suite
# ==============================================================================

@testset "v14 BCC Two-Coset Reciprocal Mesh, Squared-Cubic Near, cp.async & Audit Regressions" begin

    @testset "1. BccSI4Window P=4 moment-exact polynomial & derivatives" begin
        w64 = ES.BccSI4Window()
        w32 = ES.BccSI4Window{Float32}()
        @test ES.window_order(w64) == 4
        @test ES.window_resolved(w64, Float32) && ES.window_resolved(w64, Float64)
        st64 = ES.device_stencil(w64, Float64)
        st32 = ES.device_stencil(w32, Float32)
        @test st64 isa ES.BccSI4Stencil{Float64}
        @test st32 isa ES.BccSI4Stencil{Float32}
        @test st64 == ES.device_stencil(w64, Float64)
        @test ES.DEFAULT_BCC_SI4_COEFFS == w64.c

        # Exact charge & dipole conservation + exact FD derivative dW/du
        h = 1e-6
        for t in range(0.0, 1.0; length=21)
            w, dw = ES.bcc_si4_stencil(w64.c, t)
            @test sum(w) ≈ 1.0 atol=1e-15
            @test ((-1.0 - t) * w[1] + (-t) * w[2] + (1.0 - t) * w[3] + (2.0 - t) * w[4]) ≈ 0.0 atol=1e-15
            @test sum(dw) ≈ 0.0 atol=1e-14
            if h < t < 1.0 - h
                wp = ES.bcc_si4_weights(w64.c, t + h)
                wm = ES.bcc_si4_weights(w64.c, t - h)
                for j in 1:4
                    @test abs(dw[j] - (wp[j] - wm[j]) / (2 * h)) < 1e-10
                end
            end
            w_f32, dw_f32 = ES.bcc_si4_stencil(st32.c, Float32(t))
            @test abs(sum(w_f32) - 1.0f0) < 1e-6
            @test maximum(abs.(Float64.(dw_f32) .- collect(dw))) < 1e-5
        end
        # C^1 continuity across cell boundary (cell 0, t=1) <-> (cell 1, t=0)
        w0, dw0 = ES.bcc_si4_stencil(w64.c, 0.0)
        w1, dw1 = ES.bcc_si4_stencil(w64.c, 1.0)
        @test isapprox(w0[4], 0.0; atol=1e-15) && isapprox(dw0[4], 0.0; atol=1e-15)
        @test isapprox(w1[1], 0.0; atol=1e-15) && isapprox(dw1[1], 0.0; atol=1e-15)
        @test isapprox(w0[1], w1[2]; atol=1e-15) && isapprox(w0[2], w1[3]; atol=1e-15) && isapprox(w0[3], w1[4]; atol=1e-15)
        @test isapprox(dw0[1], dw1[2]; atol=1e-15) && isapprox(dw0[2], dw1[3]; atol=1e-15) && isapprox(dw0[3], dw1[4]; atol=1e-15)

        # Spectrum, deconvolution, alias table
        ft, wt = ES.bcc_si4_spectrum(w64, 16; max_k=32)
        @test isapprox(ft[1], 1.0; atol=1e-14)
        @test isapprox(wt[1], 1.0; atol=1e-14)
        @test all(x -> x > 0.0, ft[1:9])
        D = ES.window_deconvolution(w64, 16)
        @test length(D) == 16 && isapprox(D[1], 1.0; atol=1e-14)
        U = ES.window_alias_table(w64, 16, 2)
        @test size(U) == (5, 16) && isapprox(U[3, 1], 1.0; atol=1e-14)
    end

    @testset "2. BccCoulombSplit, Madelung constant & 5-FMA squared-cubic near fit" begin
        # Exact Madelung constant -2.8372974794806176 / L (cross-checked against EwaldReference)
        L = 3.7
        mad = ES.bcc_periodic_regular((L, L, L))
        E1_ref, _, _ = ewald_reference(zeros(3, 1), [1.0], Matrix{Float64}(I, 3, 3); C=1.0, background=true)
        @test abs(mad * L - 2.0 * E1_ref) < 1e-13
        @test abs(mad * L - (-2.8372974794806176)) < 1e-13
        # Scale invariance on orthorhombic box
        b1 = (2.1, 2.7, 4.3)
        @test abs(10.0 * ES.bcc_periodic_regular(10.0 .* b1) - ES.bcc_periodic_regular(b1)) < 1e-13

        box = (3.0, 3.0, 3.0); rc = 0.9
        sp1 = ES.make_bcc_coulomb_split(box, rc, 24; order=1, squared_near=true)
        sp2 = ES.make_bcc_coulomb_split(box, rc, 24; order=2, squared_near=false)
        @test sp1.water_weight == 0.0 && sp1.target_water == 0.0
        @test sp1.order == 1 && sp2.order == 2
        @test ES.bcc_squared_near_params(sp2) === nothing
        @test ES.bcc_squared_near_params(ES.GaussianSplit(3.0)) === nothing

        # 5-FMA squared-cubic near params contract & exact parity with long_range_correction
        sqp = ES.bcc_squared_near_params(sp1)
        @test sqp !== nothing
        p, c0, rc2_f32 = sqp
        @test p isa NTuple{4,Float32} && c0 isa Float32 && rc2_f32 ≈ Float32(rc^2)
        b = sp1.near_sq_b
        @test b !== nothing
        for r in (0.15, 0.32, 0.55, 0.78, 0.89)
            s = r * r; ir = 1.0 / r; ir2 = 1.0 / s
            corr, fcorr = ES.long_range_correction(sp1, s)
            f_cheb = ir * ir2 - fcorr
            t = 1.0 - s / (rc * rc)
            pt = b[1] + t * (b[2] + t * (b[3] + t * b[4]))
            f_sq64 = ir * ir2 + (b[1]^2 - 1.0) / rc^3 - (pt * pt) / rc^3
            @test abs(f_cheb - f_sq64) / max(abs(f_cheb), 1.0) < 1e-12
            # 5-FMA Float32 formula
            r2f = Float32(s); irf = Float32(ir); ir2f = Float32(ir2)
            vf = muladd(r2f, muladd(r2f, muladd(r2f, p[4], p[3]), p[2]), p[1])
            f_sq32 = muladd(-vf, vf, muladd(irf, ir2f, c0))
            @test abs(Float64(f_sq32) - f_cheb) / max(abs(f_cheb), 1.0) < 2e-5
        end

        # C^1 / C^2 endpoints: e_near(rc) == 0, f_near(rc) == 0
        for sp in (sp1, sp2)
            corr_end, fcorr_end = ES.long_range_correction(sp, rc^2)
            @test abs(1.0 / rc - corr_end) < 1e-12
            @test abs(1.0 / rc^3 - fcorr_end) < 1e-11
            # BccPairKernel 4-point FD force parity < 1e-11
            pk = ES.device_pair_kernel(sp, Float64)
            h = 1e-4
            for r in (0.2, 0.45, 0.75)
                _, fp = ES.pair_kernel(pk, r, 1.0 / r)
                e_p1, _ = ES.pair_kernel(pk, r + h, 1.0 / (r + h))
                e_m1, _ = ES.pair_kernel(pk, r - h, 1.0 / (r - h))
                e_p2, _ = ES.pair_kernel(pk, r + 2h, 1.0 / (r + 2h))
                e_m2, _ = ES.pair_kernel(pk, r - 2h, 1.0 / (r - 2h))
                fd = -(-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * h)
                @test abs(fp * r - fd) / max(abs(fd), 1.0) < 1e-11
            end
        end
    end

    @testset "3. Full 3D BCC Coulomb: FD force/virial parity & Ewald accuracy (agnostic + water + NaCl + slab)" begin
        rng = MersenneTwister(202612)
        C = 138.935457644382

        # (a) Exact FD force & diagonal virial parity on random point charges (system-agnostic default!)
        box = (2.4, 2.6, 2.8); N = 14; rc = 0.85
        R = [rand(rng) * box[d] for d in 1:3, _ in 1:N]
        q = randn(rng, N); q .-= sum(q) / N
        sp = ES.make_bcc_coulomb_split(box, rc, (16, 16, 16); order=1, squared_near=true)
        res = _bcc_cpu_coulomb_total(R, q, box, sp, C)
        @test abs(res.E_mesh - res.E_mesh_gather) < 1e-11 * max(abs(res.E_mesh), 1.0)
        # Exact force == -dU/dr < 1e-10 (4th-order central FD, cancellation-free single-atom dE_mesh + dE_real)
        Gp_fd, Gm_fd, _, _, _ = ES.bcc_coulomb_influence(sp, box, C; virial=false)
        pk_fd = ES.device_pair_kernel(sp, Float64); rc2_fd = sp.cutoff^2
        h = 5e-5; max_fd_err = 0.0
        for i in 1:4, d in 1:3
            function _dE_pair(delta)
                Rp = copy(R); Rm = copy(R); Rp[d, i] += delta; Rm[d, i] -= delta
                Ap_i, Bp_i = _bcc_cpu_spread(Rp[:, i:i], q[i:i], box, sp.mesh, sp.window)
                Am_i, Bm_i = _bcc_cpu_spread(Rm[:, i:i], q[i:i], box, sp.mesh, sp.window)
                Ap, Bp = _bcc_cpu_spread(Rp, q, box, sp.mesh, sp.window)
                Am, Bm = _bcc_cpu_spread(Rm, q, box, sp.mesh, sp.window)
                PhAs, PhBs, _, _ = _bcc_cpu_solve(Ap .+ Am, Bp .+ Bm, Gp_fd, Gm_fd, zeros(Float64, 6, 0, 0, 0), zeros(Float64, 6, 0, 0, 0))
                dE_m = 0.25 * (dot(Ap_i .- Am_i, PhAs) + dot(Bp_i .- Bm_i, PhBs))
                dE_r = 0.0
                for j in 1:N
                    j == i && continue
                    for (sgn, Rk) in ((1.0, Rp), (-1.0, Rm))
                        dx = Rk[1, i] - Rk[1, j]; dx -= round(dx / box[1]) * box[1]
                        dy = Rk[2, i] - Rk[2, j]; dy -= round(dy / box[2]) * box[2]
                        dz = Rk[3, i] - Rk[3, j]; dz -= round(dz / box[3]) * box[3]
                        r2 = dx * dx + dy * dy + dz * dz
                        r2 < rc2_fd || continue
                        r = sqrt(r2); ep, _ = ES.pair_kernel(pk_fd, r, 1.0 / r)
                        dE_r += sgn * C * q[i] * q[j] * ep
                    end
                end
                return dE_m + dE_r
            end
            # 4th-order central FD: -(8*(E(+h)-E(-h)) - (E(+2h)-E(-2h))) / (12*h)
            fd = -(8.0 * _dE_pair(h) - _dE_pair(2.0 * h)) / (12.0 * h)
            max_fd_err = max(max_fd_err, abs(res.F[d, i] - fd) / max(abs(fd), 1.0))
        end
        @test max_fd_err < 1e-10

        # Exact diagonal mesh virial parity W_mesh[d] == -L_d * dU_mesh/dL_d at fixed fractional coords
        Sfrac = [R[d, i] / box[d] for d in 1:3, i in 1:N]
        eps_v = 1e-5
        for d in 1:3
            bp = ntuple(k -> k == d ? box[k] * (1.0 + eps_v) : box[k], 3)
            bm = ntuple(k -> k == d ? box[k] * (1.0 - eps_v) : box[k], 3)
            Rp = [Sfrac[k, i] * bp[k] for k in 1:3, i in 1:N]
            Rm = [Sfrac[k, i] * bm[k] for k in 1:3, i in 1:N]
            Up = _bcc_cpu_coulomb_total(Rp, q, bp, sp, C).E_mesh
            Um = _bcc_cpu_coulomb_total(Rm, q, bm, sp, C).E_mesh
            # Note: E_mesh uses fixed fractional coords, so W_mesh_dd = -dU_mesh/d(ln L_d)
            # Wait: check finite-diff virial on full periodic system via EwaldReference too
            w_fd = -(Up - Um) / (2 * eps_v)
            @test abs(res.W_mesh[d] - w_fd) / max(abs(w_fd), 1.0) < 1e-5
        end

        # Compare random point charges against EwaldReference
        H = Diagonal(collect(box)) |> Matrix
        Eref, Fref, Wref = ewald_reference(R, q, H; C=C)
        f_rms_ref = sqrt(sum(abs2, Fref) / N)
        f_rms_err = sqrt(sum(abs2, res.F .- Fref) / N) / f_rms_ref
        @test f_rms_err < 5e-4
        @test abs(res.E - Eref) / max(abs(Eref), 1.0) < 5e-4
        Wref6 = [Wref[1, 1], Wref[2, 2], Wref[3, 3], Wref[1, 2], Wref[1, 3], Wref[2, 3]]
        @test norm(res.W .- Wref6) / max(norm(Wref6), 1.0) < 5e-3

        # NPT anisotropic box resize accuracy (reuses sp via bcc_coulomb_influence)
        box2 = (2.6, 2.4, 3.0)
        R2 = [Sfrac[d, i] * box2[d] for d in 1:3, i in 1:N]
        res2 = _bcc_cpu_coulomb_total(R2, q, box2, sp, C)
        Eref2, Fref2, _ = ewald_reference(R2, q, Matrix(Diagonal(collect(box2))); C=C)
        @test sqrt(sum(abs2, res2.F .- Fref2) / N) / sqrt(sum(abs2, Fref2) / N) < 1e-3
        @test abs(res2.E - Eref2) / max(abs(Eref2), 1.0) < 1e-3

        # (b) Rigid SPC/TIP3P-like water box (point-charge default AND water_weight=1.0)
        nw = 8; box_w = (2.2, 2.2, 2.2)
        Rw = zeros(Float64, 3, 3 * nw); qw = zeros(Float64, 3 * nw)
        for m in 0:(nw - 1)
            ox = ((m & 1) + 0.5) * box_w[1] / 2 + 0.08 * randn(rng)
            oy = (((m >> 1) & 1) + 0.5) * box_w[2] / 2 + 0.08 * randn(rng)
            oz = (((m >> 2) & 1) + 0.5) * box_w[3] / 2 + 0.08 * randn(rng)
            Rw[:, 3m + 1] .= (ox, oy, oz); qw[3m + 1] = -0.834
            Rw[:, 3m + 2] .= (ox + 0.0757, oy + 0.0586, oz); qw[3m + 2] = 0.417
            Rw[:, 3m + 3] .= (ox - 0.0757, oy + 0.0586, oz); qw[3m + 3] = 0.417
        end
        Ew_ref, Fw_ref, _ = ewald_reference(Rw, qw, Matrix(Diagonal(collect(box_w))); C=C)
        for ww in (0.0, 1.0)
            spw = ES.make_bcc_coulomb_split(box_w, 0.85, 16; order=1, squared_near=true, water_weight=ww)
            rw = _bcc_cpu_coulomb_total(Rw, qw, box_w, spw, C)
            @test sqrt(sum(abs2, rw.F .- Fw_ref) / (3 * nw)) / sqrt(sum(abs2, Fw_ref) / (3 * nw)) < 5e-4
            @test abs(rw.E - Ew_ref) / max(abs(Ew_ref), 1.0) < 5e-4
        end

        # (c) NaCl ionic box
        box_n = (2.2, 2.2, 2.2); Rn = zeros(Float64, 3, 16); qn = zeros(Float64, 16)
        idx_n = 0
        for ix in 0:1, iy in 0:1, iz in 0:3
            idx_n += 1
            Rn[:, idx_n] .= ((ix + 0.25) * 1.1 + 0.05 * randn(rng), (iy + 0.25) * 1.1 + 0.05 * randn(rng), (iz + 0.25) * 0.55 + 0.03 * randn(rng))
            qn[idx_n] = isodd(ix + iy + iz) ? 1.0 : -1.0
        end
        sp_n = ES.make_bcc_coulomb_split(box_n, 0.85, 16; order=1, squared_near=true)
        res_n = _bcc_cpu_coulomb_total(Rn, qn, box_n, sp_n, C)
        En_ref, Fn_ref, _ = ewald_reference(Rn, qn, Matrix(Diagonal(collect(box_n))); C=C)
        @test sqrt(sum(abs2, res_n.F .- Fn_ref) / 16) / sqrt(sum(abs2, Fn_ref) / 16) < 5e-4
        @test abs(res_n.E - En_ref) / max(abs(En_ref), 1.0) < 5e-4

        # (d) Elongated slab box (2.0, 2.0, 4.0) with non-cubic mesh (16, 16, 32)
        box_s = (2.0, 2.0, 4.0); Ns = 12
        Rs = [rand(rng) * box_s[d] for d in 1:3, _ in 1:Ns]
        qs = randn(rng, Ns); qs .-= sum(qs) / Ns
        sp_s = ES.make_bcc_coulomb_split(box_s, 0.8, (16, 16, 32); order=1, squared_near=true)
        res_s = _bcc_cpu_coulomb_total(Rs, qs, box_s, sp_s, C)
        Es_ref, Fs_ref, _ = ewald_reference(Rs, qs, Matrix(Diagonal(collect(box_s))); C=C)
        @test sqrt(sum(abs2, res_s.F .- Fs_ref) / Ns) / sqrt(sum(abs2, Fs_ref) / Ns) < 5e-4
        @test abs(res_s.E - Es_ref) / max(abs(Es_ref), 1.0) < 5e-4
    end

    @testset "4. Full 3D BCC 1/r^6 Dispersion (Gaussian & C2 Prolate): FD parity & reference accuracy" begin
        rng = MersenneTwister(202613)
        box = (2.4, 2.6, 2.8); N = 12; rc = 0.9
        R = [rand(rng) * box[d] for d in 1:3, _ in 1:N]
        # Keep minimum separation > 0.35 nm so 1/r^6 is well-conditioned
        for i in 1:N
            R[1, i] = ((mod(i - 1, 3) + 0.5) / 3) * box[1] + 0.08 * randn(rng)
            R[2, i] = ((mod((i - 1) ÷ 3, 2) + 0.5) / 2) * box[2] + 0.08 * randn(rng)
            R[3, i] = (((i - 1) ÷ 6 + 0.5) / 2) * box[3] + 0.08 * randn(rng)
        end
        s6 = 0.04 .+ 0.06 .* rand(rng, N)
        H = Matrix(Diagonal(collect(box)))
        Ed_ref, Fd_ref, Wd_ref = dispersion_reference(R, s6, H)

        base_g = ES.GaussianDispersionSplit(ES.dispersion_beta_from_tolerance(1.05, 1e-4))
        base_c2 = ES.FewestPSWFC2DispersionSplit(rc, ES.fewest_pswf_c2_dispersion_shape(1e-4))
        for (base, rc_d, mesh_d) in ((base_g, 1.05, (24, 24, 24)), (base_c2, rc, (16, 16, 16)))
            spd = ES.make_bcc_dispersion_split(box, rc_d, mesh_d; base_split=base)
            res = _bcc_cpu_dispersion_total(R, s6, box, spd)
            @test abs(res.E_mesh - res.E_mesh_gather) < 1e-11 * max(abs(res.E_mesh), 1.0)
            # Exact FD force parity < 1e-10 (cancellation-free single-atom dE)
            Gp_d, Gm_d, _, _, _, _, _ = ES.bcc_dispersion_influence(spd.base, spd.mesh, box, spd.window; alias_order=spd.alias_order, virial=false)
            h = 1e-6; max_fd = 0.0; rc2_d = spd.cutoff^2
            for i in 1:3, d in 1:3
                Rp = copy(R); Rm = copy(R); Rp[d, i] += h; Rm[d, i] -= h
                Ap_i, Bp_i = _bcc_cpu_spread(Rp[:, i:i], s6[i:i], box, spd.mesh, spd.window)
                Am_i, Bm_i = _bcc_cpu_spread(Rm[:, i:i], s6[i:i], box, spd.mesh, spd.window)
                Ap, Bp = _bcc_cpu_spread(Rp, s6, box, spd.mesh, spd.window)
                Am, Bm = _bcc_cpu_spread(Rm, s6, box, spd.mesh, spd.window)
                PhAs, PhBs, _, _ = _bcc_cpu_solve(Ap .+ Am, Bp .+ Bm, Gp_d, Gm_d, zeros(Float64, 6, 0, 0, 0), zeros(Float64, 6, 0, 0, 0))
                dE_m = 0.25 * (dot(Ap_i .- Am_i, PhAs) + dot(Bp_i .- Bm_i, PhBs))
                dE_r = 0.0
                for j in 1:N
                    j == i && continue
                    for (sgn, Rk) in ((1.0, Rp), (-1.0, Rm))
                        dx = Rk[1, i] - Rk[1, j]; dx -= round(dx / box[1]) * box[1]
                        dy = Rk[2, i] - Rk[2, j]; dy -= round(dy / box[2]) * box[2]
                        dz = Rk[3, i] - Rk[3, j]; dz -= round(dz / box[3]) * box[3]
                        r2 = dx * dx + dy * dy + dz * dz
                        r2 < rc2_d || continue
                        corr, _ = ES.dispersion_long_range_correction(spd, r2)
                        ir2 = 1.0 / r2
                        dE_r += sgn * s6[i] * s6[j] * (-(ir2 * ir2 * ir2 - corr))
                    end
                end
                fd = -(dE_m + dE_r) / (2 * h)
                max_fd = max(max_fd, abs(res.F[d, i] - fd) / max(abs(fd), 1.0))
            end
            @test max_fd < 1e-10
            # Accuracy vs DispersionReference
            @test sqrt(sum(abs2, res.F .- Fd_ref) / N) / sqrt(sum(abs2, Fd_ref) / N) < 2e-3
            @test abs(res.E - Ed_ref) / max(abs(Ed_ref), 1.0) < 2e-3
            Wd_ref6 = [Wd_ref[1, 1], Wd_ref[2, 2], Wd_ref[3, 3], Wd_ref[1, 2], Wd_ref[1, 3], Wd_ref[2, 3]]
            @test norm(res.W .- Wd_ref6) / max(norm(Wd_ref6), 1.0) < 5e-3
        end
    end

    @testset "5. System- & Unit-Agnostic select_bcc_grid Auto-Selector" begin
        # Cubic biomolecular box, small atomic liquid, ionic liquid, and 3:1 slab box
        sel_bio = ES.select_bcc_grid((6.0, 6.0, 6.0), 21000, 1e-4; rc_max=1.2)
        @test sel_bio.mesh[1] == sel_bio.mesh[2] == sel_bio.mesh[3]
        @test sel_bio.N in ES.BCC_SUPPORTED_N
        @test sel_bio.rel_rms <= 1e-4
        @test sel_bio.split isa ES.BccCoulombSplit && sel_bio.split.water_weight == 0.0

        sel_liq = ES.select_bcc_grid((2.5, 2.5, 2.5), 500, 5e-4; rc_max=1.0)
        @test sel_liq.N in ES.BCC_SUPPORTED_N && sel_liq.rel_rms <= 5e-4

        sel_slab = ES.select_bcc_grid((3.0, 3.0, 9.0), 3000, 5e-4; rc_max=1.2)
        @test sel_slab.mesh[3] > sel_slab.mesh[1]
        @test all(n -> n in ES.BCC_SUPPORTED_N, sel_slab.mesh)

        # Unit-scaling invariance (nm -> Angstrom, 10x)
        sel_a = ES.select_bcc_grid((3.0, 3.0, 3.0), 1000, 5e-4; rc_max=1.1)
        sel_b = ES.select_bcc_grid((30.0, 30.0, 30.0), 1000, 5e-4; rc_max=11.0)
        @test sel_a.mesh == sel_b.mesh
        @test isapprox(sel_b.rc, 10.0 * sel_a.rc; rtol=1e-12)
        @test isapprox(sel_a.rel_rms, sel_b.rel_rms; rtol=1e-8)
    end

    @testset "6. Packed 3D BCC FFT Parity (N ∈ {16,24,32,40,48} custom + odd/slab natural)" begin
        rng = MersenneTwister(202614)
        # All 5 custom GPU radix-2/3/5 sizes
        for N in (16, 24, 32, 40, 48)
            mesh = (N, N, N); H1 = N ÷ 2
            Gp = rand(rng, H1 + 1, N, N); Gm = rand(rng, H1 + 1, N, N)
            Gp[1, 1, 1] = 0.0; Gm[1, 1, 1] = 0.0
            A32 = randn(rng, Float32, N, N, N); B32 = randn(rng, Float32, N, N, N)
            Ac, Bc = _cpu_bcc_custom_convolve(A32, B32, Gp, Gm)
            Ar, Br, _, _ = _bcc_cpu_solve(Float64.(A32), Float64.(B32), Gp, Gm, zeros(Float64, 6, 0, 0, 0), zeros(Float64, 6, 0, 0, 0))
            err = max(norm(Float64.(Ac) .- Ar), norm(Float64.(Bc) .- Br)) / max(norm(Ar), norm(Br))
            @test err < 2e-5
        end

        # Natural order (CUFFT fallback): odd N=27 and non-cubic slab (16, 12, 18) vs direct two-coset mode sum
        for mesh in ((9, 9, 9), (8, 10, 12))
            N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2
            Gp = rand(rng, H1 + 1, N2, N3); Gm = rand(rng, H1 + 1, N2, N3)
            Gp[1, 1, 1] = 0.0; Gm[1, 1, 1] = 0.0
            A = randn(rng, N1, N2, N3); B = randn(rng, N1, N2, N3)
            PhiA, PhiB, E_packed, _ = _bcc_cpu_solve(A, B, Gp, Gm, zeros(Float64, 6, 0, 0, 0), zeros(Float64, 6, 0, 0, 0))
            # Direct uncoupled two-coset reference
            Ah = _dft3d(ComplexF64.(A), -1.0); Bh = _dft3d(ComplexF64.(B), -1.0)
            Psym = copy(Gp); Msym = copy(Gm); ES._bcc_symmetrize_half!(Psym, Msym, mesh)
            E_ref = 0.0; PAh = similar(Ah); PBh = similar(Bh)
            for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:(N1 - 1)
                flip = ix > H1
                kx = flip ? (N1 - ix) : ix; ky = flip ? ((N2 - iy) % N2) : iy; kz = flip ? ((N3 - iz) % N3) : iz
                gp = Psym[kx + 1, ky + 1, kz + 1]; gm = Msym[kx + 1, ky + 1, kz + 1]
                sx = ix <= H1 ? ix : ix - N1; sy = iy <= H2 ? iy : iy - N2; sz = iz <= H3 ? iz : iz - N3
                ph = exp(-im * pi * (sx / N1 + sy / N2 + sz / N3))
                if flip
                    # Check Hermitian symmetry of phase at signed negative mode
                    sxk = kx; syk = ky <= H2 ? ky : ky - N2; szk = kz <= H3 ? kz : kz - N3
                    ph = conj(exp(-im * pi * (sxk / N1 + syk / N2 + szk / N3)))
                end
                a = Ah[ix + 1, iy + 1, iz + 1]; b = Bh[ix + 1, iy + 1, iz + 1]
                qp = 0.5 * (a + ph * b); qm = 0.5 * (a - ph * b)
                E_ref += 0.5 * (gp * abs2(qp) + gm * abs2(qm))
                R = 0.5 * (gp + gm); H = 0.5 * (gp - gm) * ph
                PAh[ix + 1, iy + 1, iz + 1] = R * a + H * b
                PBh[ix + 1, iy + 1, iz + 1] = conj(H) * a + R * b
            end
            PA_ref = real.(_dft3d(PAh, 1.0)); PB_ref = real.(_dft3d(PBh, 1.0))
            @test norm(PhiA .- PA_ref) / norm(PA_ref) < 1e-13
            @test norm(PhiB .- PB_ref) / norm(PB_ref) < 1e-13
            @test abs(E_packed - E_ref) / abs(E_ref) < 1e-13
            @test abs(0.25 * (dot(A, PhiA) + dot(B, PhiB)) - E_ref) / abs(E_ref) < 1e-13
        end
    end

    @testset "7. Spec Contracts, Public Exports & Static API Surface" begin
        box = (3.0, 3.0, 3.0); rc = 0.9
        sp = ES.make_bcc_coulomb_split(box, rc, 16)
        spd = ES.make_bcc_dispersion_split(box, rc, 16)
        spec_sc = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=rc,
                                        split=ES.GaussianSplit(3.0), window=ES.BSplineWindow(4),
                                        mesh=(16, 16, 16), influence=:spme)
        @test spec_sc.lattice === :sc && !ES.is_bcc(spec_sc)
        spec_opt = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=rc,
                                         split=ES.GaussianSplit(3.0), window=ES.BSplineWindow(4),
                                         mesh=(16, 16, 16), influence=:spme, lattice=:bcc)
        @test spec_opt.lattice === :bcc && ES.is_bcc(spec_opt)
        spec_bcc = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=rc,
                                         split=sp, window=ES.BccSI4Window(), influence=:bcc)
        @test spec_bcc.lattice === :bcc && ES.is_bcc(spec_bcc) && spec_bcc.mesh == (16, 16, 16)
        @test_throws ArgumentError ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=rc,
                                                         split=sp, window=ES.BSplineWindow(4), influence=:bcc)

        dspec_sc = ES.DispersionSpec(; real_cutoff=rc, split=ES.GaussianDispersionSplit(3.0),
                                     window=ES.BSplineWindow(4), mesh=(16, 16, 16), influence=:spme)
        @test dspec_sc.lattice === :sc && !ES.is_bcc(dspec_sc)
        dspec_bcc = ES.DispersionSpec(; real_cutoff=rc, split=spd, window=ES.BccSI4Window(), influence=:bcc)
        @test dspec_bcc.lattice === :bcc && ES.is_bcc(dspec_bcc) && dspec_bcc.mesh == (16, 16, 16)

        # Reference exported host/GPU orchestrator symbols for static export coverage
        @test !isempty(methods(ES.bcc_fft_convolve!))
        @test !isempty(methods(ES.bcc_dual_spread!))
        @test !isempty(methods(ES.bcc_dual_gather!))
        @test ES.BccMeshWorkspace <: ES.AbstractMeshWorkspace
        @test ES.MeshWorkspace <: ES.AbstractMeshWorkspace
        @test ES.BccFFTPlan isa DataType
        @test !isempty(methods(ES.tri_mesh_gather!))
        @test !isempty(methods(ES._dispatch_device_influence!))
        # Audit #321 #4: verify _dispatch_device_influence! accepts 7 args (including Vc_out)
        @test any(m -> m.nargs == 8, methods(ES._dispatch_device_influence!))
        # Audit #321 #5: _validate_multipole_stencil rejects unsupported stencils for L=1,2 (CPU-safe)
        st_b2 = ES.ProlatePiecewiseStencil{4,Float64,16,Vector{NTuple{4,Float64}}}(Vector{NTuple{4,Float64}}(undef, 1), Int32(0))
        st_b4 = ES.ProlatePiecewiseStencil{6,Float64,16,Vector{NTuple{8,Float64}}}(Vector{NTuple{8,Float64}}(undef, 1), Int32(0))
        st_bs4 = ES.device_stencil(ES.BSplineWindow(4), Float64)
        st_bs5 = ES.device_stencil(ES.BSplineWindow(5), Float64)
        st_si4 = ES.device_stencil(ES.BccSI4Window(), Float64)
        st_pr = ES.device_stencil(ES.ProlateWindow(4, 9.0), Float64)
        @test ES._validate_multipole_stencil(st_b2, 1) === nothing
        @test ES._validate_multipole_stencil(st_b4, 2) === nothing
        @test ES._validate_multipole_stencil(st_bs4, 1) === nothing
        @test ES._validate_multipole_stencil(st_bs5, 2) === nothing
        @test_throws ArgumentError ES._validate_multipole_stencil(st_b2, 2)
        @test_throws ArgumentError ES._validate_multipole_stencil(st_bs4, 2)
        @test_throws ArgumentError ES._validate_multipole_stencil(st_pr, 1)
        @test_throws ArgumentError ES._validate_multipole_stencil(st_si4, 1)
        @test_throws ArgumentError ES._validate_multipole_stencil(st_si4, 2)

        # Audit #321 #2 & #3: CPU `:mixed` (Tr=Float64, T=Float32) MultipoleMesh & FieldGather
        rx64 = [0.25, 1.35, 2.15]; ry64 = [0.55, 1.45, 2.25]; rz64 = [0.85, 1.55, 2.35]
        q32 = Float32[0.5, -0.3, -0.2]; mu32 = Float32[0.1 -0.1 0.05; 0.0 0.2 -0.1; -0.05 0.0 0.1]
        grid32 = zeros(Float32, 8 * 8 * 8)
        st_bs4_32 = ES.device_stencil(ES.BSplineWindow(4), Float32)
        ES.mesh_spread_multipole!(grid32, rx64, ry64, rz64, q32, mu32, nothing, (3.0, 3.0, 3.0), (8, 8, 8), st_bs4_32)
        @test any(!iszero, grid32)
        phi32 = zeros(Float32, 3); g1_32 = zeros(Float32, 3, 3); g2_32 = zeros(Float32, 6, 3)
        ES.mesh_gather_multipole!(phi32, g1_32, g2_32, nothing, grid32, rx64, ry64, rz64, (3.0, 3.0, 3.0), (8, 8, 8), st_bs4_32)
        @test all(isfinite, phi32) && all(isfinite, g1_32) && all(isfinite, g2_32)
        Ex32 = zeros(Float32, 3); Ey32 = zeros(Float32, 3); Ez32 = zeros(Float32, 3)
        ES.mesh_gather_field!(phi32, Ex32, Ey32, Ez32, grid32, rx64, ry64, rz64, (3.0, 3.0, 3.0), (8, 8, 8), st_bs4_32)
        @test all(isfinite, Ex32) && all(isfinite, Ey32) && all(isfinite, Ez32)

        # Audit #321 #8: Expr(:meta, :inline) present on _pencil_dims and _nf_is_batched
        @test ES._pencil_dims(Val(true), Val((8,)), Val((8,)), Val((8,)), Val(16)) ==
              (Val(16), Val(9), Val(8), Val(8), Val(8), Val(1))
        @test ES._nf_is_batched(Val(2)) === Val(true) && ES._nf_is_batched(Val(1)) === Val(false)
    end

    @testset "8. GPUCompiler CUDA-IR Validation (BCC FFT, BCC Spread/Gather, cp.async & #321/#328 Regressions)" begin
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :GPUCompiler)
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
            DV32 = CUDA.CuDeviceVector{Float32, CUDA.AS.Global}
            DV64 = CUDA.CuDeviceVector{Float64, CUDA.AS.Global}
            DM32 = CUDA.CuDeviceMatrix{Float32, CUDA.AS.Global}
            DM64 = CUDA.CuDeviceMatrix{Float64, CUDA.AS.Global}
            DMI64 = CUDA.CuDeviceMatrix{Int64, CUDA.AS.Global}
            DI32 = CUDA.CuDeviceVector{Int32, CUDA.AS.Global}
            DU32 = CUDA.CuDeviceVector{UInt32, CUDA.AS.Global}
            CV32 = CUDA.CuDeviceVector{ComplexF32, CUDA.AS.Global}
            CV64 = CUDA.CuDeviceVector{ComplexF64, CUDA.AS.Global}
            G2_32 = CUDA.CuDeviceVector{NTuple{2,Float32}, CUDA.AS.Global}
            G2_64 = CUDA.CuDeviceVector{NTuple{2,Float64}, CUDA.AS.Global}
            T4I32 = CUDA.CuDeviceVector{NTuple{4,Int32}, CUDA.AS.Global}
            PQ32 = CUDA.CuDeviceVector{NTuple{4,Float32}, CUDA.AS.Global}
            CP32 = ES.CpAsyncGrid{DV32}
            ST_BCC32 = ES.BccSI4Stencil{Float32}
            ST_BCC64 = ES.BccSI4Stencil{Float64}
            ST_BS4_32 = ES.BSplineStencil{4}
            ST_BS5_32 = ES.BSplineStencil{5}
            ST_PW4_32 = ES.ProlatePiecewiseStencil{4,Float32,16,CUDA.CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}}
            ST_PW6_B4 = ES.ProlatePiecewiseStencil{6,Float32,16,CUDA.CuDeviceVector{NTuple{8,Float32},CUDA.AS.Global}}

            # 8a. BCC custom FFT kernels across ALL 5 sizes N ∈ {16, 24, 32, 40, 48}
            for N in (16, 24, 32, 40, 48)
                R, S, Bblk, BS_xy, DUP = ES._bcc_fft_params(N)
                for inv in (false, true)
                    ir = compile_ir(ES._bcc_fft_xy_kernel!, Tuple{DV32, CV32, CV32, Val{R}, Val{S}, Val{BS_xy}, Val{DUP}, Val{inv}})
                    @test length(ir) > 2_000 && !occursin("jl_f_throw", ir)
                end
                irz = compile_ir(ES._bcc_fft_z_green_kernel!, Tuple{CV32, G2_32, CV32, T4I32, Val{R}, Val{S}, Val{Bblk}})
                @test length(irz) > 2_000 && !occursin("jl_f_throw", irz)
            end

            # 8b. BCC CUFFT pack/unpack/blend kernels (F32 & F64, energy + virial)
            @test length(compile_ir(ES._bcc_pack_z_kernel!, Tuple{CV32, DV32, Int32})) > 400
            @test length(compile_ir(ES._bcc_unpack_z_kernel!, Tuple{DV32, CV32, Int32})) > 400
            for (CT, GT, VT, MT, EN, VR) in ((CV32, G2_32, DV32, DM32, false, false),
                                             (CV32, G2_32, DV32, DM32, true, true),
                                             (CV64, G2_64, DV64, DM64, true, true))
                ir = compile_ir(ES._bcc_cufft_blend_kernel!, Tuple{CT, GT, VT, VT, MT, MT, CV64, CV64, CV64, DV64, Int32, Int32, Int32, Val{EN}, Val{VR}})
                @test length(ir) > 1_000 && !occursin("jl_f_throw", ir)
            end

            # 8c. BCC Spread kernels (posq, atom F32, atom F64, atom :mixed, single & dual, global fallback)
            for dual in (false, true)
                GD = dual ? DV32 : Nothing
                S6S = dual ? DV32 : Nothing
                ir_p = compile_ir(ES._bcc_spread_posq_smem_kernel!,
                                  Tuple{DV32, GD, PQ32, S6S, DI32, NTuple{3,Float32}, Int32, Int32, Int32, ST_BCC32, Val{1024}, Val{dual}})
                @test length(ir_p) > 2_000 && !occursin("jl_f_throw", ir_p)
                ir_m = compile_ir(ES._bcc_spread_atom_smem_kernel!,
                                  Tuple{DV32, GD, DV64, DV64, DV64, DV32, S6S, DI32, DI32, DV64, Int32, Int32, Int32, ST_BCC32, Val{1024}, Val{dual}})
                @test length(ir_m) > 2_000 && !occursin("jl_f_throw", ir_m)
            end
            ir_s64 = compile_ir(ES._bcc_spread_atom_smem_kernel!,
                                Tuple{DV64, Nothing, DV64, DV64, DV64, DV64, Nothing, DI32, DI32, NTuple{3,Float64}, Int32, Int32, Int32, ST_BCC64, Val{768}, Val{false}})
            @test length(ir_s64) > 2_000 && !occursin("jl_f_throw", ir_s64)
            ir_sg = compile_ir(ES._bcc_spread_atoms_kernel!,
                               Tuple{DV32, DV64, DV64, DV64, DV32, DI32, DV64, Int32, Int32, Int32, ST_BCC32})
            @test length(ir_sg) > 1_000 && !occursin("jl_f_throw", ir_sg)

            # 8d. BCC Gather kernels (cp.async ON vs OFF, fc_out Int64, dual (q,s6), :mixed)
            ir_cp_on = compile_ir(ES._bcc_gather_posq_smem_kernel!,
                                  Tuple{Nothing, Nothing, Nothing, DMI64, Float32, Nothing, PQ32, Nothing, Nothing, DI32,
                                        DV32, Nothing, NTuple{3,Float32}, Int32, Int32, Int32, ST_BCC32,
                                        Float64, Float64, Val{1024}, Val{false}, Val{false}, Val{true}, Val{false}, Nothing})
            @test occursin("cp.async.ca.shared.global", ir_cp_on) && occursin("cp.async.wait_all", ir_cp_on)
            @test !occursin("jl_f_throw", ir_cp_on)

            ir_cp_off = compile_ir(ES._bcc_gather_posq_smem_kernel!,
                                   Tuple{DV32, DV32, DV32, Nothing, Float32, DV32, PQ32, DV32, DI32, DI32,
                                         DV32, DV32, NTuple{3,Float32}, Int32, Int32, Int32, ST_BCC32,
                                         Float64, Float64, Val{1024}, Val{true}, Val{true}, Val{false}, Val{true}, Float32})
            @test !occursin("cp.async.ca.shared.global", ir_cp_off) && !occursin("jl_f_throw", ir_cp_off)

            ir_gm = compile_ir(ES._bcc_gather_atom_smem_kernel!,
                               Tuple{DV32, DV32, DV32, DMI64, Float32, DV32, DV64, DV64, DV64, DV32, DV32, DI32, DI32,
                                     DV32, DV32, DV64, Int32, Int32, Int32, ST_BCC32,
                                     Float64, Float64, Val{1024}, Val{true}, Val{false}, Val{true}, Val{true}, Nothing})
            @test occursin("cp.async.ca.shared.global", ir_gm) && !occursin("jl_f_throw", ir_gm)

            ir_ga = compile_ir(ES._bcc_gather_atoms_kernel!,
                               Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, DV32, DI32, DV32, DV64,
                                     Int32, Int32, Int32, ST_BCC32, Float64, Val{true}, Val{true}, Nothing})
            @test length(ir_ga) > 1_000 && !occursin("jl_f_throw", ir_ga)

            # 8e. GatherSmem & SpreadGatherTPA cp.async (CpAsyncGrid ON vs raw CuDeviceVector OFF)
            ir_gs_on = compile_ir(ES._gather_ad_lines_posq_smem_fc_kernel!,
                                  Tuple{DMI64, Float32, Nothing, PQ32, Nothing, Nothing, DI32, CP32, NTuple{3,Float32},
                                        Int32, Int32, Int32, ST_PW4_32, Float64, Nothing, Val{1024}, Val{false}, Val{false}, Nothing})
            @test occursin("cp.async.ca.shared.global", ir_gs_on) && occursin("cp.async.wait_all", ir_gs_on) && !occursin("jl_f_throw", ir_gs_on)
            ir_gs_off = compile_ir(ES._gather_ad_lines_posq_smem_fc_kernel!,
                                   Tuple{DMI64, Float32, Nothing, PQ32, Nothing, Nothing, DI32, DV32, NTuple{3,Float32},
                                         Int32, Int32, Int32, ST_PW4_32, Float64, Nothing, Val{1024}, Val{false}, Val{false}, Nothing})
            @test !occursin("cp.async.ca.shared.global", ir_gs_off) && !occursin("jl_f_throw", ir_gs_off)

            ir_tpa_on = compile_ir(ES._gather_tpa_posq_fc_kernel!,
                                   Tuple{DMI64, Float32, Nothing, PQ32, Nothing, DI32, CP32, NTuple{3,Float32},
                                         Int32, Int32, Int32, ST_PW4_32, Float64, Nothing, Val{4}, Val{1024}, Val{2}, Val{false}, Val{false}, Nothing})
            @test occursin("cp.async.ca.shared.global", ir_tpa_on) && occursin("cp.async.wait_all", ir_tpa_on) && !occursin("jl_f_throw", ir_tpa_on)
            ir_tpa_off = compile_ir(ES._gather_tpa_posq_fc_kernel!,
                                    Tuple{DMI64, Float32, Nothing, PQ32, Nothing, DI32, DV32, NTuple{3,Float32},
                                          Int32, Int32, Int32, ST_PW4_32, Float64, Nothing, Val{4}, Val{1024}, Val{2}, Val{false}, Val{false}, Nothing})
            @test !occursin("cp.async.ca.shared.global", ir_tpa_off) && !occursin("jl_f_throw", ir_tpa_off)

            # 8f. Audit #321 #1, #7 & #328 #25: TriMeshP56 ALL 4 kernels in :mixed + f_scale + zero throw_boundserror
            ir_t1 = compile_ir(ES._spread_tri_seq_supercluster_kernel!,
                               Tuple{DV32, DV32, DV32, DV64, DV64, DV64, DV32, DV32, DV32, DI32, DI32, DV64, Int32, Int32, Int32, ST_PW4_32, Val{4}, Val{1024}})
            @test !occursin("jl_f_throw", ir_t1) && !occursin("gpu_report_exception", ir_t1)
            ir_t2 = compile_ir(ES._spread_tri_lines_kernel!,
                               Tuple{DV32, DV32, DV32, DV64, DV64, DV64, DV32, DV32, DV32, DI32, DV64, Int32, Int32, Int32, ST_PW4_32})
            @test !occursin("jl_f_throw", ir_t2) && !occursin("gpu_report_exception", ir_t2)
            ir_t3 = compile_ir(ES._gather_tri_seq_supercluster_kernel!,
                               Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, DV32, DV32, DV32, DI32, DI32, DV32, DV32, DV32, DV64,
                                     Int32, Int32, Int32, ST_PW4_32, Float64, Float64, Float64, Val{4}, Val{1024}, Val{true}, Val{false}, Float32})
            @test !occursin("jl_f_throw", ir_t3) && !occursin("gpu_report_exception", ir_t3)
            ir_t4 = compile_ir(ES._gather_ad_tri_lines_kernel!,
                               Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, DV32, DV32, DV32, DI32, DV32, DV32, DV32, DV64,
                                     Int32, Int32, Int32, ST_PW4_32, Float64, Float64, Float64, Val{true}, Val{false}, Float32})
            @test !occursin("jl_f_throw", ir_t4) && !occursin("gpu_report_exception", ir_t4) && (Base.JLOptions().check_bounds == 1 || !occursin("throw_boundserror", ir_t4))

            # 8g. Audit #321 #2: MultipoleMesh ALL 4 kernels in :mixed (L=0, 1, 2)
            for (L, ST) in ((0, ST_BS4_32), (1, ST_BS4_32), (2, ST_BS5_32), (2, ST_PW6_B4))
                MU = L >= 1 ? DM32 : Nothing
                TH = L >= 2 ? DM32 : Nothing
                G2 = L >= 1 ? DM32 : Nothing
                G3 = L >= 2 ? DM32 : Nothing
                ir_ms = compile_ir(ES._spread_multipole_smem_kernel!,
                                   Tuple{DV32, DV64, DV64, DV64, DV32, MU, TH, DI32, DI32, DV64, Int32, Int32, Int32, ST, Val{L}, Val{1024}})
                ir_mg = compile_ir(ES._spread_multipole_global_kernel!,
                                   Tuple{DV32, DV64, DV64, DV64, DV32, MU, TH, Nothing, Int32, DV64, Int32, Int32, Int32, ST, Val{L}})
                ir_gs = compile_ir(ES._gather_multipole_smem_kernel!,
                                   Tuple{DV32, DM32, G2, G3, DV64, DV64, DV64, DI32, DI32, DV32, DV64, Int32, Int32, Int32, ST, Val{L}, Val{1024}, Val{true}})
                ir_gg = compile_ir(ES._gather_multipole_global_kernel!,
                                   Tuple{DV32, DM32, G2, G3, DV64, DV64, DV64, Nothing, Int32, DV32, DV64, Int32, Int32, Int32, ST, Val{L}, Val{true}})
                @test !occursin("jl_f_throw", ir_ms) && !occursin("jl_f_throw", ir_mg)
                @test !occursin("jl_f_throw", ir_gs) && !occursin("jl_f_throw", ir_gg)
            end

            # 8h. Audit #321 #3: FieldGather, RealSpace (+ BccPairKernel), DualSpread/DualGather/DualSpreadP56 in :mixed
            @test !occursin("jl_f_throw", compile_ir(ES._gather_field_smem_kernel!,
                  Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, DI32, DI32, DV32, DV64, Int32, Int32, Int32, ST_BS4_32, Val{1024}, Val{true}, Val{true}}))
            @test !occursin("jl_f_throw", compile_ir(ES._gather_field_lines_kernel!,
                  Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, Nothing, Int32, DV32, DV64, Int32, Int32, Int32, ST_BS4_32, Val{true}, Val{true}}))
            @test !occursin("jl_f_throw", compile_ir(ES._gather_field_ik_kernel!,
                  Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, Nothing, Int32, DV32, DV32, DV32, DV32, DV64, Int32, Int32, Int32, ST_BS4_32, Val{true}, Val{true}}))
            @test !occursin("jl_f_throw", compile_ir(ES._coulomb_real_kernel!,
                  Tuple{DV32, DV32, DV32, DV32, DM32, DV64, DV64, DV64, DV32, DI32, DI32, DI32, DI32, DV32,
                        Float32, Float32, Float32, Float32, Float32, Float32, Float32, ES.BccPairKernel{Float32}, Val{false}, Val{true}, Val{1}}))
            @test !occursin("jl_f_throw", compile_ir(ES._spread_dual_p4_supercluster_kernel!,
                  Tuple{DV32, DV32, DV64, DV64, DV64, DV32, DV32, DI32, DI32, DV64, Int32, Int32, Int32, ST_PW4_32, Val{1024}}))
            @test !occursin("jl_f_throw", compile_ir(ES._gather_dual_p4_ad_lines_smem_kernel!,
                  Tuple{DV32, DV32, DV32, DV32, DV64, DV64, DV64, DV32, DV32, DI32, DI32, DV32, DV32, DV64,
                        Int32, Int32, Int32, ST_PW4_32, Float64, Float64, Val{1024}, Val{true}, Val{false}, Nothing}))
            @test !occursin("jl_f_throw", compile_ir(ES._spread_dual_seq_supercluster_kernel!,
                  Tuple{DV32, DV32, DV64, DV64, DV64, DV32, DV32, DI32, DI32, DV64, Int32, Int32, Int32, ST_PW4_32, Val{4}, Val{1024}}))

            # 8i. Audit #321 #8: SmallMeshFFT persistent kernel has zero checked_trunc_sint
            ir_pers = compile_ir(ES._small_mesh_persistent_kernel!,
                                 Tuple{CV32, CV32, DV32, DM32, DV64, CV32, CV32, CV32, CV32, DU32,
                                       Val{true}, Val{(8,)}, Val{(4, 4)}, Val{(4, 4)}, Val{16}, Val{3},
                                       Val{true}, Val{true}, Val{1}, Val{false}})
            @test !occursin("checked_trunc_sint", ir_pers) && !occursin("jl_f_throw", ir_pers)

            # 8j. Review #336 regressions: TPA spread kernels (raw grid, no CpAsyncGrid!),
            #     BCC dual acc sum kernel, and GPU-resident BCC NPT influence refresh kernels
            ir_sp_tpa1 = compile_ir(ES._spread_tpa_posq_kernel!,
                                    Tuple{DV32, PQ32, DI32, NTuple{3,Float32}, Int32, Int32, Int32,
                                          ST_PW4_32, Nothing, Val{4}, Val{1024}, Val{2}})
            ir_sp_tpa2 = compile_ir(ES._spread_tpa_atom_kernel!,
                                    Tuple{DV32, DV32, DV32, DV32, DV32, DI32, DI32, NTuple{3,Float32}, Int32, Int32, Int32,
                                          ST_PW4_32, Val{4}, Val{1024}, Val{2}})
            @test !occursin("jl_f_throw", ir_sp_tpa1) && !occursin("jl_f_throw", ir_sp_tpa2)
            @test !occursin("cp.async", ir_sp_tpa1) && !occursin("cp.async", ir_sp_tpa2)
            # Static check: _launch_spread_tpa_cap! never wraps grid in _maybe_cpasync_grid; no dead _bcc_single_transform! in mesh_gather!
            src_tpa = read(joinpath(@__DIR__, "..", "src", "electrostatics", "mesh", "SpreadGatherTPA.jl"), String)
            m_sp = match(r"function _launch_spread_tpa_cap!.*?^end"ms, src_tpa)
            @test m_sp !== nothing && !occursin("_maybe_cpasync_grid", m_sp.match)
            for fname in ("Solver.jl", "DispersionSolver.jl")
                src_s = read(joinpath(@__DIR__, "..", "src", "electrostatics", fname), String)
                m_mg = match(r"function mesh_gather!.*?^end"ms, src_s)
                @test m_mg !== nothing && !occursin("_bcc_single_transform!", m_mg.match)
            end

            ir_dacc = compile_ir(ES._bcc_sum_acc_kernel!, Tuple{DV64, DV64, DV64})
            @test !occursin("jl_f_throw", ir_dacc)

            # GPU-resident BCC NPT influence refresh kernels (Coulomb + Dispersion, F32 + F64, none/trace/full, green builder)
            for (DVt, DMt, F2t, Ct, USE_SF) in (
                (DV32, DM32, G2_32, Float32, false),
                (DV32, DM32, G2_32, Float32, true),
                (DV64, DM64, G2_64, Float64, false),
            )
                for IS_COUL in (true, false)
                    (USE_SF && !IS_COUL) && continue
                    for VMODE in (:none, :trace, :full)
                        ir_inf = compile_ir(ES._bcc_device_influence_half_kernel!,
                                            Tuple{DVt, DVt, DMt, DMt, DVt, DVt, DVt, F2t, F2t,
                                                  Ct, Ct, Ct, Ct, DVt, Int32, Int32, Int32, Int32,
                                                  Val{IS_COUL}, Val{USE_SF}, Val{VMODE}})
                        @test length(ir_inf) > 500 && !occursin("jl_f_throw", ir_inf) && !occursin("gpu_report_exception", ir_inf)
                    end
                end
            end
            for (F2t, DVt, Rv, Sv) in ((G2_32, DV32, 0, 0), (G2_32, DV32, 1, 32), (G2_32, DV32, 3, 16), (G2_64, DV64, 0, 0))
                ir_bg = compile_ir(ES._bcc_build_green_kernel!,
                                   Tuple{F2t, F2t, DVt, DVt, CV64, CV64, CV64, Int32, Int32, Int32, Val{Rv}, Val{Sv}})
                @test length(ir_bg) > 300 && !occursin("jl_f_throw", ir_bg) && !occursin("gpu_report_exception", ir_bg)
            end
        end
    end

    @testset "9. BCC NPT Device-Influence Hermite Table Parity (Coulomb & Dispersion, Rescaled Box)" begin
            C = 138.935457644382
            box0 = (2.4, 2.6, 2.8); box_npt = (2.25, 2.45, 2.65)
            # (a) Coulomb point-charge (F64 & F32) + water_weight=0.5 (F64)
            for (ww, Tt, tol_g, tol_v) in ((0.0, Float64, 1e-8, 1e-7), (0.0, Float32, 2e-5, 2e-4), (0.5, Float64, 1e-8, 1e-7))
                sp = ES.make_bcc_coulomb_split(box0, 0.85, (16, 16, 16); water_weight=ww)
                h = ES._build_bcc_influence_host_tables(sp, sp.mesh, box0, 0.45, Tt)
                Gp_ref, Gm_ref, Vp_ref, Vm_ref, _ = ES.bcc_coulomb_influence(sp, box_npt, C; virial=true)
                # Evaluate Hermite table directly at representative k modes (matches _bcc_device_influence_half_kernel! math)
                N1, N2, N3 = sp.mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2; M = Int(h.nmax)
                st = ntuple(d -> Tt(2pi / box_npt[d]), Val(3)); CoverV = Tt(C / prod(box_npt))
                max_g = 0.0; max_v = 0.0
                for (ix, iy, iz) in ((0, 0, 1), (1, 2, 3), (4, 12, 13), (8, 8, 8), (0, 8, 13), (8, 3, 14))
                    ox = ix; oy = iy <= H2 ? iy : N2 - iy; oz = iz <= H3 ? iz : N3 - iz
                    Ap = zeros(Tt, 2); Bp = zeros(Tt, 2); Cp = zeros(Tt, 2)
                    av = zeros(Tt, 6, 2); cv = zeros(Tt, 6, 2)
                    for kk in -M:M, jj in -M:M, ii in -M:M
                        u = ox + N1 * ii; v = oy + N2 * jj; widx = oz + N3 * kk
                        q1 = Tt(u) * st[1]; q2 = Tt(v) * st[2]; q3 = Tt(widx) * st[3]
                        qq = q1 * q1 + q2 * q2 + q3 * q3; qq == zero(Tt) && continue
                        kr = sqrt(qq); t = kr * h.rc_inv_du
                        p = h.wt1[abs(u) + 1] * h.wt2[abs(v) + 1] * h.wt3[abs(widx) + 1]
                        src, dst = h.use_sf ? begin
                            swc = ES._bcc_hermite_val(h.sf_tbl, t)
                            (muladd(h.ww, swc, one(Tt) - h.ww), muladd(h.tw, swc, one(Tt) - h.tw))
                        end : (one(Tt), one(Tt))
                        cv_t, dc_t = ES._bcc_hermite_both(h.tbl, t)
                        gk2 = Tt(4pi) * cv_t; hfac = (Tt(4pi) * (dc_t * h.rc_inv_du)) / kr
                        br = iseven(ii + jj + kk) ? 1 : 2
                        wsrc = p * src; wdst = p * dst
                        Bp[br] += wsrc; Cp[br] += wdst * qq; Ap[br] += wsrc * dst * gk2
                        h_t = wsrc * dst * hfac; hc_t = Tt(2) * wdst
                        qq6 = (q1 * q1, q2 * q2, q3 * q3, q1 * q2, q1 * q3, q2 * q3)
                        for c in 1:6; av[c, br] += h_t * qq6[c]; cv[c, br] += hc_t * qq6[c]; end
                    end
                    f1 = CoverV / (Bp[1] * Cp[1]); gp = f1 * Ap[1]; r1 = gp / Cp[1]
                    f2 = CoverV / (Bp[2] * Cp[2]); gm = f2 * Ap[2]; r2 = gm / Cp[2]
                    ny1 = (ix == H1); ny2 = (iy == H2); ny3 = (iz == H3)
                    sw = ((ix == 0) || ny1) && isodd(Int(ny1) + Int(ny2) + Int(ny3))
                    gp_s = sw ? Tt(0.5) * (gp + gm) : gp; gm_s = sw ? gp_s : gm
                    max_g = max(max_g, abs(Float64(gp_s) - Gp_ref[ix + 1, iy + 1, iz + 1]) / max(abs(Gp_ref[ix + 1, iy + 1, iz + 1]), 1.0))
                    max_g = max(max_g, abs(Float64(gm_s) - Gm_ref[ix + 1, iy + 1, iz + 1]) / max(abs(Gm_ref[ix + 1, iy + 1, iz + 1]), 1.0))
                    sy = iy <= H2 ? one(Tt) : -one(Tt); sz = iz <= H3 ? one(Tt) : -one(Tt)
                    vp = ntuple(c -> c <= 3 ? (gp + f1 * av[c, 1] - r1 * cv[c, 1]) :
                        (c == 4 ? ((ny1 || ny2) ? zero(Tt) : sy * (f1 * av[4, 1] - r1 * cv[4, 1])) :
                         c == 5 ? ((ny1 || ny3) ? zero(Tt) : sz * (f1 * av[5, 1] - r1 * cv[5, 1])) :
                                  ((ny2 || ny3) ? zero(Tt) : (sy * sz) * (f1 * av[6, 1] - r1 * cv[6, 1]))), Val(6))
                    vm = ntuple(c -> c <= 3 ? (gm + f2 * av[c, 2] - r2 * cv[c, 2]) :
                        (c == 4 ? ((ny1 || ny2) ? zero(Tt) : sy * (f2 * av[4, 2] - r2 * cv[4, 2])) :
                         c == 5 ? ((ny1 || ny3) ? zero(Tt) : sz * (f2 * av[5, 2] - r2 * cv[5, 2])) :
                                  ((ny2 || ny3) ? zero(Tt) : (sy * sz) * (f2 * av[6, 2] - r2 * cv[6, 2]))), Val(6))
                    for c in 1:6
                        vpc = sw ? Tt(0.5) * (vp[c] + vm[c]) : vp[c]
                        vmc = sw ? vpc : vm[c]
                        max_v = max(max_v, abs(Float64(vpc) - Vp_ref[c, ix + 1, iy + 1, iz + 1]) / max(abs(Vp_ref[c, ix + 1, iy + 1, iz + 1]), 1.0))
                        max_v = max(max_v, abs(Float64(vmc) - Vm_ref[c, ix + 1, iy + 1, iz + 1]) / max(abs(Vm_ref[c, ix + 1, iy + 1, iz + 1]), 1.0))
                    end
                end
                @test max_g < tol_g
                @test max_v < tol_v
            end

            # (b) Dispersion (Gaussian & C2 Prolate) Hermite table parity at rescaled NPT box
            for sp_d in (ES.make_bcc_dispersion_split(box0, 0.90, (16, 16, 16); beta=3.2),
                         ES.make_bcc_dispersion_split(box0, 0.90, (16, 16, 16); tol=1e-4))
                h = ES._build_bcc_influence_host_tables(sp_d, sp_d.mesh, box0, 0.45, Float64)
                Gp_ref, Gm_ref, Vp_ref, Vm_ref, _, _, _ = ES.bcc_dispersion_influence(sp_d.base, sp_d.mesh, box_npt, sp_d.window; alias_order=sp_d.alias_order, virial=true)
                N1, N2, N3 = sp_d.mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2; M = Int(h.nmax)
                st = ntuple(d -> 2pi / box_npt[d], Val(3)); CoverV = -1.0 / prod(box_npt)
                max_g = 0.0; max_v = 0.0
                for (ix, iy, iz) in ((0, 0, 1), (2, 3, 5), (8, 8, 8), (0, 8, 12))
                    ox = ix; oy = iy <= H2 ? iy : N2 - iy; oz = iz <= H3 ? iz : N3 - iz
                    Ap = zeros(2); Bp = zeros(2); Cp = zeros(2); av = zeros(6, 2); cv = zeros(6, 2)
                    for kk in -M:M, jj in -M:M, ii in -M:M
                        u = ox + N1 * ii; v = oy + N2 * jj; widx = oz + N3 * kk
                        q1 = u * st[1]; q2 = v * st[2]; q3 = widx * st[3]
                        qq = q1 * q1 + q2 * q2 + q3 * q3; qq == 0.0 && continue
                        kr = sqrt(qq); t = kr * h.rc_inv_du
                        p = h.wt1[abs(u) + 1] * h.wt2[abs(v) + 1] * h.wt3[abs(widx) + 1]
                        gv_t, dg_t = ES._bcc_hermite_both(h.tbl, t)
                        gk2 = gv_t * qq; hfac = muladd(kr, dg_t * h.rc_inv_du, 2.0 * gv_t)
                        br = iseven(ii + jj + kk) ? 1 : 2
                        Bp[br] += p; Cp[br] += p * qq; Ap[br] += p * gk2
                        h_t = p * hfac; hc_t = 2.0 * p
                        qq6 = (q1 * q1, q2 * q2, q3 * q3, q1 * q2, q1 * q3, q2 * q3)
                        for c in 1:6; av[c, br] += h_t * qq6[c]; cv[c, br] += hc_t * qq6[c]; end
                    end
                    f1 = CoverV / (Bp[1] * Cp[1]); gp = f1 * Ap[1]; r1 = gp / Cp[1]
                    f2 = CoverV / (Bp[2] * Cp[2]); gm = f2 * Ap[2]; r2 = gm / Cp[2]
                    ny1 = (ix == H1); ny2 = (iy == H2); ny3 = (iz == H3)
                    sw = ((ix == 0) || ny1) && isodd(Int(ny1) + Int(ny2) + Int(ny3))
                    gp_s = sw ? 0.5 * (gp + gm) : gp; gm_s = sw ? gp_s : gm
                    max_g = max(max_g, abs(gp_s - Gp_ref[ix + 1, iy + 1, iz + 1]) / max(abs(Gp_ref[ix + 1, iy + 1, iz + 1]), 1.0))
                    max_g = max(max_g, abs(gm_s - Gm_ref[ix + 1, iy + 1, iz + 1]) / max(abs(Gm_ref[ix + 1, iy + 1, iz + 1]), 1.0))
                    vp1 = gp + f1 * av[1, 1] - r1 * cv[1, 1]; vm1 = gm + f2 * av[1, 2] - r2 * cv[1, 2]
                    vp1s = sw ? 0.5 * (vp1 + vm1) : vp1
                    max_v = max(max_v, abs(vp1s - Vp_ref[1, ix + 1, iy + 1, iz + 1]) / max(abs(Vp_ref[1, ix + 1, iy + 1, iz + 1]), 1.0))
                end
                @test max_g < 1e-8
                @test max_v < 1e-7
            end
        end

end
