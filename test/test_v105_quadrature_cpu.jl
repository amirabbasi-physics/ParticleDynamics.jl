module V105QuadratureCPUChecks
# CPU unit tests for dynamic prolate spectral quadrature order scaling (v1.0.5):
# verifies zero-overhead reuse of default nquad=128 at normal k*r_c and automatic
# high-k scaling eliminating Gauss-Legendre aliasing above k*r_c ~ 400 for both
# dispersion (C2ProlateDispersionSplit) and Coulomb (ProlateSplit / C2ProlateSplit).
using Test
using ParticleDynamics

const ES = ParticleDynamics.Electrostatics

function _eval_disp_spectral_host(beta_ref::Float64, rq::Vector{Float64}, wd::Vector{Float64}, k::Float64)
    g, gpk = ES._phi6_hat_gauss_host(k, beta_ref)
    @inbounds for q in eachindex(rq, wd)
        r = rq[q]; w = wd[q]; kr = k * r
        if kr < 1e-4
            kr2 = kr * kr
            g += w * (1.0 - kr2 / 6.0 + (kr2 * kr2) / 120.0)
            gpk += w * (r * r) * (-1.0 / 3.0 + kr2 / 30.0 - (kr2 * kr2) / 840.0)
        else
            sn, cs = sincos(kr)
            ikr = 1.0 / kr
            s0 = sn * ikr
            g += w * s0
            gpk += w * (r * r) * (cs - s0) / (kr * kr)
        end
    end
    return g, gpk
end

@testset "v1.0.5 Prolate spectral quadrature high-k guard (CPU)" begin
    @testset "Constructor nquad validation" begin
        @test_throws ArgumentError ES.C2ProlateDispersionSplit(1.0, 13.0; nquad=8)
        @test_throws ArgumentError ES.C2ProlateSplit(1.0, 13.0; nquad=8)
        @test_throws ArgumentError ES.ProlateSplit(1.0, 13.0; nquad=8)
    end

    @testset "_required_prolate_nquad scaling policy" begin
        @test ES._required_prolate_nquad(0.0, 128) == 128
        @test ES._required_prolate_nquad(250.0, 128) == 128
        @test ES._required_prolate_nquad(300.0, 128) == 128
        @test ES._required_prolate_nquad(Inf, 128) == 128
        @test ES._required_prolate_nquad(500.0, 128) >= 256
        @test ES._required_prolate_nquad(500.0, 128) % 32 == 0
        @test ES._required_prolate_nquad(1000.0, 128) >= 512
        @test ES._required_prolate_nquad(1000.0, 128) % 32 == 0
    end

    @testset "C2ProlateDispersionSplit high-k quadrature accuracy" begin
        sp = ES.C2ProlateDispersionSplit(1.0, 13.232)
        sp_ref = ES.C2ProlateDispersionSplit(1.0, 13.232; nquad=2048)

        # Normal mesh wavevectors reuse default buffers without reallocation
        rq0, wd0 = ES._dispersion_quadrature(sp, 200.0)
        @test rq0 === sp.rq && wd0 === sp.w_dphi && length(rq0) == 128

        # Extreme fine mesh wavevectors (k*r_c up to 1000) scale nquad and stay alias-free
        rq_hi, wd_hi = ES._dispersion_quadrature(sp, 1000.0)
        @test length(rq_hi) >= 512 && length(wd_hi) == length(rq_hi)
        for k in (100.0, 450.0, 550.0, 800.0, 1000.0)
            g, gpk = _eval_disp_spectral_host(sp.beta_ref, rq_hi, wd_hi, k)
            gr, gpkr = _eval_disp_spectral_host(sp_ref.beta_ref, sp_ref.rq, sp_ref.w_dphi, k)
            @test abs(g - gr) < 1e-8
            @test abs(gpk - gpkr) < 1e-12
        end
    end

    @testset "Coulomb ProlateSplit & C2ProlateSplit high-k quadrature accuracy" begin
        for (Tsplit, shape) in ((ES.ProlateSplit, 12.0), (ES.C2ProlateSplit, 13.0))
            sp = Tsplit(1.0, shape)
            sp_ref = Tsplit(1.0, shape; nquad=2048)

            xq0, wc0 = ES._prolate_quadrature(sp, 200.0)
            @test xq0 === sp.xq && wc0 === sp.wchi && length(xq0) == 128

            xq_hi, wc_hi = ES._prolate_quadrature(sp, 1000.0)
            @test length(xq_hi) >= 512 && length(wc_hi) == length(xq_hi)
            s_hi = ES.ProlateSpectral(sp.cutoff, xq_hi, wc_hi)
            s_ref = ES.ProlateSpectral(sp_ref.cutoff, sp_ref.xq, sp_ref.wchi)
            for k in (100.0, 450.0, 550.0, 800.0, 1000.0)
                g, gpk = ES.spectral_g(s_hi, k)
                gr, gpkr = ES.spectral_g(s_ref, k)
                @test abs(g - gr) < 1e-13
                @test abs(gpk - gpkr) < 1e-13
            end
        end
    end
end

end # module V105QuadratureCPUChecks
