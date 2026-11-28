using Test
using Random
using ParticleDynamics

const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics

@testset "Wave 1 Direct-Space ClusterPairs (CPU)" begin
    @testset "1. Upper-Triangular Half-Shell Ownership (_owns_sc_pair & _owns_slot_pair)" begin
        NS = 200
        # 1a. Strict uniqueness and 0-based / 1-based invariance across all pairs
        for a in Int32(0):Int32(NS - 1)
            @test CP._owns_sc_pair(a, a)
            @test CP._owns_sc_pair(a + Int32(1), a + Int32(1))
            for b in (a + Int32(1)):Int32(NS - 1)
                ab0 = CP._owns_sc_pair(a, b)
                ba0 = CP._owns_sc_pair(b, a)
                @test ab0 && !ba0
                @test ab0 == CP._owns_sc_pair(a + Int32(1), b + Int32(1))
                @test ba0 == CP._owns_sc_pair(b + Int32(1), a + Int32(1))
            end
        end

        # 1b. Every unordered slot pair across and within super-clusters is owned strictly once
        slots = Int32[0, 1, 7, 8, 15, 63, 64, 65, 71, 72, 127, 128, 135, 192, 255]
        for i in eachindex(slots)
            si = slots[i]
            @test !CP._owns_slot_pair(si, si)
            for j in (i + 1):length(slots)
                sj = slots[j]
                oij = CP._owns_slot_pair(si, sj)
                oji = CP._owns_slot_pair(sj, si)
                @test oij != oji
                Si = si >> Int32(6); Sj = sj >> Int32(6)
                if Si != Sj
                    @test oij == CP._owns_sc_pair(Si, Sj)
                else
                    @test oij == (si < sj)
                end
            end
        end
    end

    @testset "2. _lookup_outer_entry sorted binary search with S2 < S predecessors" begin
        # Simulate super-cluster S = 10 owning S2 ∈ {1, 3, 5, 7, 9, 10, 12, 14}
        # Note cj for S=10 are 80..87 (0-based), preceded by cj < 80!
        cjo = UInt32[]
        for S2 in (1, 3, 5, 7, 9, 10, 12, 14)
            for sub in 0:7
                cj = S2 * 8 + sub
                # For same_S (S2 == 10), mask bit k only set when cj >= 80 + k
                m = S2 == 10 ? UInt32((1 << (sub + 1)) - 1) : UInt32(0xff)
                push!(cjo, (UInt32(cj) << 9) | m)
            end
        end
        lo = Int32(1); hi = Int32(length(cjo))
        for (idx, ent) in enumerate(cjo)
            cj = Int32(ent >> 9)
            same_S = (cj >> Int32(3)) == Int32(10)
            for k in Int32(0):Int32(7)
                expected = (((ent >> k) & UInt32(1)) != UInt32(0)) ? Int32(idx) : Int32(-1)
                @test CP._lookup_outer_entry(cjo, lo, hi, cj, k, same_S, true) == expected
                @test CP._lookup_outer_entry(cjo, lo, hi, cj, k, same_S, false) == expected
            end
        end
        # Missing cj returns -1
        @test CP._lookup_outer_entry(cjo, lo, hi, Int32(16), Int32(0), false, true) == Int32(-1)
        @test CP._lookup_outer_entry(cjo, lo, hi, Int32(999), Int32(0), false, true) == Int32(-1)
    end

    @testset "3. Uniform-r² PiecewiseCubicTableF32 Accuracy & Auto-Selection" begin
        # 3a. Exact accuracy across GaussianSplit & C2ProlateSplit (nm and Å cutoffs)
        coul_cases = [
            ("Gaussian tol=5e-4 rc=0.90", ES.GaussianSplit(2.461 / 0.90), 0.90, 138.935458, 2.5e-7),
            ("Gaussian tol=1e-4 rc=0.90", ES.GaussianSplit(2.751 / 0.90), 0.90, 138.935458, 2.5e-7),
            ("Gaussian tol=1e-5 rc=0.90", ES.GaussianSplit(3.123 / 0.90), 0.90, 138.935458, 2.5e-7),
            ("Gaussian tol=1e-4 rc=1.20", ES.GaussianSplit(2.751 / 1.20), 1.20, 138.935458, 2.5e-7),
            ("Gaussian tol=5e-4 rc=12.0A", ES.GaussianSplit(2.461 / 12.0), 12.0, 332.0637, 2.5e-7),
            ("C2Prolate P=4 tol=5e-4 rc=0.90", ES.C2ProlateSplit(0.90, ES.generalized_prolate_shape_for_tolerance(5e-4, 2)), 0.90, 138.935458, 2.5e-7),
            ("C2Prolate P=4 tol=3e-4 rc=0.90", ES.C2ProlateSplit(0.90, ES.generalized_prolate_shape_for_tolerance(3e-4, 2)), 0.90, 138.935458, 2.5e-7),
            ("C2Prolate P=4 tol=1e-4 rc=0.90", ES.C2ProlateSplit(0.90, ES.generalized_prolate_shape_for_tolerance(1e-4, 2)), 0.90, 138.935458, 2.5e-7),
            ("C2Prolate P=4 tol=5e-4 rc=12.0A", ES.C2ProlateSplit(12.0, ES.generalized_prolate_shape_for_tolerance(5e-4, 2)), 12.0, 332.0637, 2.5e-7),
        ]
        rng = MersenneTwister(20261126)
        for (name, sp, rc, C, max_rel_lim) in coul_cases
            cp32 = CP.coulomb_polynomial(sp, C; T=Float32, cutoff=rc)
            tbl = CP._get_or_fit_coul_cubic_f32(cp32)
            @test tbl !== nothing
            @test tbl.nbins in (Int32(16), Int32(32), Int32(64))
            src = sp isa ES.AnyProlateSplit ? ES.ProlateCorrection(sp) : sp
            rc2 = Float64(rc)^2
            s_min = 1e-6 * rc2
            # Evaluate on 8192 points across [1e-6*rc2, rc2] (strictly above ProlateCorrection's
            # t < 1e-4 h=1e-3 finite-difference branch) + verify r2=0 and r2>rc2 finiteness/clamping
            pts = Float32[Float32(s_min), prevfloat(Float32(rc2)), Float32(rc2)]
            append!(pts, Float32.(s_min .+ (rc2 - s_min) .* rand(rng, 8189)))
            ref = [ES.long_range_correction(src, min(Float64(r2), rc2))[2] for r2 in pts]
            scale = maximum(abs, ref)
            max_rel = maximum(abs(Float64(CP.eval_cubic_table(tbl, pts[i])) - ref[i]) for i in eachindex(pts)) / scale
            @test max_rel < max_rel_lim

            # Backward-compatible 1-arg `_fast_coul_arg` vs 2-arg `_fast_coul_arg(cp32, tbl)`
            c1 = CP._fast_coul_arg(cp32)
            @test c1 isa CP._FastCoul && c1.pf == cp32.pf && c1.sx == cp32.sx
            c2 = CP._fast_coul_arg(cp32, tbl)
            @test c2 isa CP._FastCoulTab && c2.nbins == tbl.nbins && c2.inv_h == tbl.inv_h
            # Boundary safety: r2 == rc2 and r2 slightly > rc2 must not throw or produce NaN
            v_hi = CP._eval_cubic_tab(tbl.tab, tbl.nbins, tbl.inv_h, nextfloat(Float32(rc2)))
            @test isfinite(v_hi)
            v_lo = CP._eval_cubic_tab(tbl.tab, tbl.nbins, tbl.inv_h, 0.0f0)
            @test isfinite(v_lo)
        end

        # 3b. Dispersion splits (`GaussianDispersionSplit` and `C2ProlateDispersionSplit`)
        disp_cases = [
            ("GaussDisp rc=0.70", ES.GaussianDispersionSplit(2.8 / 0.70), 0.70),
            ("GaussDisp rc=0.90", ES.GaussianDispersionSplit(2.8 / 0.90), 0.90),
            ("C2ProlateDisp rc=0.70", ES.C2ProlateDispersionSplit(0.70, ES.generalized_prolate_shape_for_tolerance(5e-4, 2)), 0.70),
            ("C2ProlateDisp rc=0.90", ES.C2ProlateDispersionSplit(0.90, ES.generalized_prolate_shape_for_tolerance(1e-4, 2)), 0.90),
        ]
        for (name, dsp, rc) in disp_cases
            dp32 = CP.dispersion_polynomial(dsp; T=Float32, cutoff=rc)
            tbl = CP._get_or_fit_disp_cubic_f32(dp32)
            @test tbl !== nothing
            @test tbl.nbins in (Int32(16), Int32(32), Int32(64))
            rc2 = Float64(rc)^2
            s_min = 1e-6 * rc2
            pts = Float32[Float32(s_min), prevfloat(Float32(rc2))]
            append!(pts, Float32.(s_min .+ (rc2 - s_min) .* rand(rng, 4094)))
            ref = [CP._exact_disp_pf(dsp, min(Float64(r2), rc2)) for r2 in pts]
            scale = maximum(abs, ref)
            max_rel = maximum(abs(Float64(CP.eval_cubic_table(tbl, pts[i])) - ref[i]) for i in eachindex(pts)) / scale
            @test max_rel < 2.5e-7
            d1 = CP._fast_disp_arg(dp32)
            @test d1 isa CP._FastDisp && d1.pf == dp32.pf && d1.sx == dp32.sx
            d2 = CP._fast_disp_arg(dp32, tbl)
            @test d2 isa CP._FastDispTab && d2.nbins == tbl.nbins
        end
        @test CP._fast_disp_arg(nothing, nothing) === nothing
        @test CP._fast_coul_arg(nothing, nothing) === nothing

        # 3c. Low-degree (`deg <= 5`, e.g. Reaction Field `deg 0`) stays on Horner (returns nothing)
        rf = CP.coulomb_reaction_field(138.935458, 0.9; T=Float32)
        @test length(rf.pf) == 1
        @test CP._get_or_fit_coul_cubic_f32(rf) === nothing
        @test CP._fast_coul_arg(rf, nothing) isa CP._FastCoul

        # 3d. Float64 Clenshaw polynomial path remains completely untouched
        sp64 = ES.GaussianSplit(3.0)
        cp64 = CP.coulomb_polynomial(sp64, 1.0; T=Float64, cutoff=1.2)
        @test cp64 isa CP.CoulombPolynomial{Float64}
        for r in (0.15, 0.5, 1.1)
            f, e = CP.pair_force(r^2, 1 / r, 1.0, 0.0, 0.0, 0.0, 0.0, false, cp64,
                                 Val(0), Val(false), Val(true), Val(true))
            @test abs(e - ES._host_erfc(3.0 * r) / r) < 1e-12 / r
            @test abs(f - (ES._host_erfc(3.0 * r) / r + 2 * 3.0 / sqrt(pi) * exp(-9.0 * r^2)) / r^2) < 1e-12 / r^3
        end
    end

    @testset "4. Column Sizing Aspect Ratio Improvement (round vs floor)" begin
        # Box just below 5.0 * b: floor gives 4 (pancake aspect 1.9:1), round gives 5 (near-cubic 1.0:1)
        b = 1.0
        Lx = 4.95
        ncx_old = max(1, floor(Int, Lx / b))
        ncx_new = max(1, round(Int, Lx / b))
        @test ncx_old == 4 && ncx_new == 5
        @test abs((Lx / ncx_new) / b - 1.0) < 0.02
    end

    @testset "5. SLJP2 Scalar Energy & Inline Exclusion Parity (_f32_eval_slow)" begin
        sp = ES.GaussianSplit(2.751 / 0.90)
        cp32 = CP.coulomb_polynomial(sp, 138.935458; T=Float32, cutoff=0.90)
        ctab = CP._get_or_fit_coul_cubic_f32(cp32)
        fc_tab = CP._fast_coul_arg(cp32, ctab)
        dsp = ES.C2ProlateDispersionSplit(0.90, ES.generalized_prolate_shape_for_tolerance(1e-4, 2))
        dp32 = CP.dispersion_polynomial(dsp; T=Float32, cutoff=0.90)
        dtab = CP._get_or_fit_disp_cubic_f32(dp32)
        fd_tab = CP._fast_disp_arg(dp32, dtab)
        ljsw0 = CP.LJClusterSwitch{Float32,0}(0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)

        qi = 0.5f0; qj = -0.7f0
        c6 = 2.5f-3; c12 = 1.8f-6
        rc2 = cp32.rc2
        irc6 = inv(rc2)^3
        s6 = sqrt(c6)
        ss6 = Float32[s6]; ss6t = Float32[s6]
        sljp2_std = NTuple{2,Float32}[(6.0f0 * c6, 12.0f0 * c12)]
        sljp2_disp = NTuple{2,Float32}[(c6, 12.0f0 * c12)]
        sljp4_unsh = NTuple{4,Float32}[(c6, c12, rc2, 0.0f0)]
        sljp4_sh = NTuple{4,Float32}[(c6, c12, rc2, (c12 * irc6 - c6) * irc6)]
        sljp4_disp = NTuple{4,Float32}[(c6, c12, rc2, c12 * irc6 * irc6)]
        lj_u0 = (0.0f0, 0.0f0, rc2, 0.0f0)

        # 5a. SLJP2 Val(:scalar) parameter reconstruction matches exact SLJP4 (unshifted, pshift, LJPME)
        for (disp_on, shift_on, sl2, sl4) in (
            (false, false, sljp2_std,  sljp4_unsh),
            (false, true,  sljp2_std,  sljp4_sh),
            (true,  false, sljp2_disp, sljp4_disp),
        )
            for excluded in (false, true), r2 in (0.09f0, 0.25f0, 0.64f0)
                rinv = inv(sqrt(r2))
                f4, u4 = CP._f32_eval_slow(
                    r2, rinv, qi, qj, excluded, Int32(1), Int32(0), Int32(1),
                    0.0f0, 0.0f0, lj_u0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                    0.0f0, 0.0f0, 0.0f0, rc2, irc6,
                    sl2, sl4, sl4, sl2, sl2, ss6, ss6t,
                    cp32, dp32, ljsw0,
                    Val(CP.LJ_TABLE_SHARED), Val(true), Val(true), Val(disp_on),
                    Val(shift_on), Val(false), Val(false), Val(false), Val(false),
                    Val(true), Val(true),
                )
                f2, u2 = CP._f32_eval_slow(
                    r2, rinv, qi, qj, excluded, Int32(1), Int32(0), Int32(1),
                    0.0f0, 0.0f0, lj_u0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                    0.0f0, 0.0f0, 0.0f0, rc2, irc6,
                    sl2, sl4, sl4, sl2, sl2, ss6, ss6t,
                    cp32, dp32, ljsw0,
                    Val(CP.LJ_TABLE_SHARED), Val(true), Val(true), Val(disp_on),
                    Val(shift_on), Val(true), Val(false), Val(false), Val(false),
                    Val(true), Val(true),
                )
                @test isapprox(f2, f4; rtol=1f-6, atol=1f-7)
                @test isapprox(u2, u4; rtol=1f-6, atol=1f-7)
            end
        end

        # 5b. Inline fast-path exclusion math (`rinv_c = excluded ? 0 : rinv`, cubic tables) vs exact `_f32_eval_slow`
        for disp_on in (false, true), ljexcl in (false, true), excluded in (false, true)
            for r2 in (0.0f0, 0.04f0, 0.25f0, 0.60f0, 0.80f0)
                pos = r2 > 0.0f0
                (pos || excluded) || continue
                rinv = pos ? inv(sqrt(r2)) : 0.0f0
                rinv_c = excluded ? 0.0f0 : rinv
                ir2 = rinv * rinv
                pf = CP._f32_eval_coul_pf(fc_tab, r2, 0.0f0, Val(false))
                f_in = (cp32.C * qi * qj) * muladd(rinv_c, ir2, -pf)
                exl = ljexcl & excluded
                if disp_on
                    if exl
                        pf6 = CP._f32_eval_disp_pf(fd_tab, r2, 0.0f0, Val(false), Val(false))
                        f_in = muladd(c6, pf6, f_in)
                    elseif pos
                        ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                        pf6 = CP._f32_eval_disp_pf(fd_tab, r2, 0.0f0, Val(false), Val(false))
                        f_in += muladd(12.0f0 * c12 * ir6, ir8, -c6 * muladd(6.0f0, ir8, -pf6))
                    end
                elseif !exl && pos
                    ir6 = ir2 * ir2 * ir2
                    f_in = muladd(muladd(12.0f0 * c12, ir6, -6.0f0 * c6), ir6 * ir2, f_in)
                end
                # Exact algebraic parity using the same cubic descriptors (`fc_tab`, `fd_tab`)
                f_ref_tab, _ = CP._f32_eval_slow(
                    r2, rinv, qi, qj, excluded, Int32(1), Int32(0), Int32(1),
                    0.0f0, 0.0f0, lj_u0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                    0.0f0, 0.0f0, 0.0f0, rc2, irc6,
                    disp_on ? sljp2_disp : sljp2_std, sljp4_unsh, sljp4_unsh,
                    sljp2_std, sljp2_std, ss6, ss6t,
                    fc_tab, fd_tab, ljsw0,
                    Val(CP.LJ_TABLE_SHARED), Val(ljexcl), Val(true), Val(disp_on),
                    Val(false), Val(true), Val(false), Val(!disp_on), Val(true),
                    Val(true), Val(false),
                )
                @test isapprox(f_in, f_ref_tab; rtol=1f-6, atol=5f-6)
                # Parity vs Float32 monomial polynomial (within monomial truncation scale near rc)
                f_ref_poly, _ = CP._f32_eval_slow(
                    r2, rinv, qi, qj, excluded, Int32(1), Int32(0), Int32(1),
                    0.0f0, 0.0f0, lj_u0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                    0.0f0, 0.0f0, 0.0f0, rc2, irc6,
                    disp_on ? sljp2_disp : sljp2_std, sljp4_unsh, sljp4_unsh,
                    sljp2_std, sljp2_std, ss6, ss6t,
                    cp32, dp32, ljsw0,
                    Val(CP.LJ_TABLE_SHARED), Val(ljexcl), Val(true), Val(disp_on),
                    Val(false), Val(true), Val(false), Val(!disp_on), Val(true),
                    Val(true), Val(false),
                )
                @test isapprox(f_in, f_ref_poly; rtol=1f-5, atol=1f-4)
            end
        end
    end

    @testset "6. Bounding-Sphere Stage-1 Prune Culling (0 Missed Pairs)" begin
        rng = MersenneTwister(42)
        rp = 0.90f0; rp2 = rp * rp; Lmax = 5.0f0; smr = 0.0f0
        rp2_rej = rp2 + eps(Float32) * 32.0f0 * (rp2 + Lmax * Lmax + smr * smr)
        rp_sph = sqrt(rp2_rej) + eps(Float32) * 64.0f0 * (rp + Lmax + smr)
        missed = 0; sph_rej = 0
        for _ in 1:20_000
            ci0 = (rand(rng, Float32) * 3, rand(rng, Float32) * 3, rand(rng, Float32) * 3)
            cj0 = (ci0[1] + (rand(rng, Float32) - 0.5f0) * 2.2f0,
                   ci0[2] + (rand(rng, Float32) - 0.5f0) * 2.2f0,
                   ci0[3] + (rand(rng, Float32) - 0.5f0) * 2.2f0)
            pi = [(ci0[1] + (rand(rng, Float32) - 0.5f0) * 0.45f0,
                   ci0[2] + (rand(rng, Float32) - 0.5f0) * 0.45f0,
                   ci0[3] + (rand(rng, Float32) - 0.5f0) * 0.45f0) for _ in 1:8]
            pj = [(cj0[1] + (rand(rng, Float32) - 0.5f0) * 0.35f0,
                   cj0[2] + (rand(rng, Float32) - 0.5f0) * 0.35f0,
                   cj0[3] + (rand(rng, Float32) - 0.5f0) * 0.35f0) for _ in 1:4]
            ilo = (minimum(p -> p[1], pi), minimum(p -> p[2], pi), minimum(p -> p[3], pi))
            ihi = (maximum(p -> p[1], pi), maximum(p -> p[2], pi), maximum(p -> p[3], pi))
            jlo = (minimum(p -> p[1], pj), minimum(p -> p[2], pj), minimum(p -> p[3], pj))
            jhi = (maximum(p -> p[1], pj), maximum(p -> p[2], pj), maximum(p -> p[3], pj))
            dx = max(0.0f0, max(ilo[1] - jhi[1], jlo[1] - ihi[1]))
            dy = max(0.0f0, max(ilo[2] - jhi[2], jlo[2] - ihi[2]))
            dz = max(0.0f0, max(ilo[3] - jhi[3], jlo[3] - ihi[3]))
            (dx * dx + dy * dy + dz * dz) < rp2_rej || continue
            cxi = 0.5f0 * (ilo[1] + ihi[1]); cyi = 0.5f0 * (ilo[2] + ihi[2]); czi = 0.5f0 * (ilo[3] + ihi[3])
            cxj = 0.5f0 * (jlo[1] + jhi[1]); cyj = 0.5f0 * (jlo[2] + jhi[2]); czj = 0.5f0 * (jlo[3] + jhi[3])
            Ri = sqrt(maximum(p -> (p[1] - cxi)^2 + (p[2] - cyi)^2 + (p[3] - czi)^2, pi))
            Rj = sqrt(maximum(p -> (p[1] - cxj)^2 + (p[2] - cyj)^2 + (p[3] - czj)^2, pj))
            rsum = rp_sph + Rj + Ri
            cd2 = (cxi - cxj)^2 + (cyi - cyj)^2 + (czi - czj)^2
            if !(cd2 < rsum * rsum)
                sph_rej += 1
                min_d2 = minimum((a[1] - b[1])^2 + (a[2] - b[2])^2 + (a[3] - b[3])^2 for a in pi, b in pj)
                min_d2 < rp2 && (missed += 1)
            end
        end
        @test missed == 0
        @test sph_rej > 0
    end
end
