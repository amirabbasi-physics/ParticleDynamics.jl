using Test
using ParticleDynamics
using ParticleDynamics: Backends, SimulationCore, Workflow, Writers, IntegratorInterfaces

const _GSDFiles = Writers.GSDFiles

struct _DummyCPUIntegratorSpec <: IntegratorInterfaces.AbstractIntegratorSpec{Float64} end
struct _DummyCPUObservable <: ParticleDynamics.Observable
    name::Symbol
end

@testset "Coverage Gaps (CPU)" begin
    @testset "ElectrostaticsGSD: settings & synthetic GSD round-trips" begin
        # Validation guards
        @test_throws ArgumentError Workflow.electrostatics_from_settings(Float64[1.0, 1.0, 1.0])
        @test_throws ArgumentError Workflow.electrostatics_from_settings(
            Float64[2.0, 1.0, 1.0, 1.0, 3.0, 0.5, 4.0, 0.0, 16, 16, 16, 2, 1.0, 64.0, 0.0])
        @test_throws ArgumentError Workflow.electrostatics_from_settings(
            Float64[1.0, 99.0, 1.0, 1.0, 3.0, 0.5, 4.0, 0.0, 16, 16, 16, 2, 1.0, 64.0, 0.0])

        # All 7 method codes + :background/:error + :potential_shift/:none + 3-tuple/4-tuple/mixed exceptions
        base_rec(m; net=1.0, mod=0.0, wshape=4.0) = Float64[
            1.0, Float64(m), 138.935, 1.0, 3.0, 0.8, 4.0, wshape, 16, 16, 16, 2, net, 64.0, mod
        ]

        f1 = Workflow.electrostatics_from_settings(base_rec(1; net=0.0, mod=1.0), [(1, 2, 0.5)])
        @test f1 isa PME
        @test f1.net_charge === :error
        @test f1.real_space_modifier === :potential_shift
        @test f1.mesh == (16, 16, 16)
        @test f1.scaled_pairs == Tuple{Int32,Int32,Float64}[(Int32(1), Int32(2), 0.5)]

        f2 = Workflow.electrostatics_from_settings(base_rec(2; net=1.0, mod=0.0), [(1, 2, 0.5, 0.25), (2, 3, 0.0)])
        @test f2 isa PPPM && f2.differentiation === :ad && f2.net_charge === :background
        @test f2.scaled_pairs == Tuple{Int32,Int32,Float64,Float64}[
            (Int32(1), Int32(2), 0.5, 0.25),
            (Int32(2), Int32(3), 0.0, 1.0),
        ]

        f3 = Workflow.electrostatics_from_settings(base_rec(3))
        @test f3 isa PPPM && f3.differentiation === :ik

        f4 = Workflow.electrostatics_from_settings(base_rec(4))
        @test f4 isa ESP && f4.continuity === :c0 && f4.influence === :optimal

        f5 = Workflow.electrostatics_from_settings(base_rec(5))
        @test f5 isa ESP && f5.continuity === :c0 && f5.influence === :deconvolution

        f6 = Workflow.electrostatics_from_settings(base_rec(6))
        @test f6 isa ESP && f6.continuity === :c2 && f6.influence === :optimal

        f7 = Workflow.electrostatics_from_settings(base_rec(7))
        @test f7 isa ESP && f7.continuity === :c2 && f7.influence === :deconvolution

        # 14-element legacy record (without modifier entry)
        f14 = Workflow.electrostatics_from_settings(base_rec(1)[1:14])
        @test f14 isa PME && f14.real_space_modifier === :none

        # electrostatics_from_gsd: no record, Coulomb-only exceptions, and merged Coulomb + LJ exceptions
        mktempdir() do tmp
            p_empty = joinpath(tmp, "no_es.gsd")
            Writers.gsd_open(p_empty) do h
                _GSDFiles.write_configuration_step!(h, UInt64(0))
                _GSDFiles.write_particles_N!(h, 2)
                _GSDFiles.end_frame!(h)
            end
            @test Workflow.electrostatics_from_gsd(p_empty) === nothing

            p_coul = joinpath(tmp, "coul_only.gsd")
            rec = base_rec(4; net=1.0, mod=1.0)
            Writers.gsd_open(p_coul) do h
                _GSDFiles.write_configuration_step!(h, UInt64(10))
                _GSDFiles.write_particles_N!(h, 4)
                _GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/settings";
                                           type_code=UInt8(10), N=length(rec), M=1, data=rec)
                exc = Float64[1.0, 2.0, 0.0, 1.0, 3.0, 0.5]
                _GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/exceptions";
                                           type_code=UInt8(10), N=length(exc), M=1, data=exc)
                _GSDFiles.end_frame!(h)
            end
            fc = Workflow.electrostatics_from_gsd(p_coul; step=10)
            @test fc isa ESP && fc.continuity === :c0 && fc.influence === :optimal
            @test fc.scaled_pairs == Tuple{Int32,Int32,Float64}[
                (Int32(1), Int32(2), 0.0), (Int32(1), Int32(3), 0.5)]

            p_both = joinpath(tmp, "coul_and_lj.gsd")
            Writers.gsd_open(p_both) do h
                _GSDFiles.write_configuration_step!(h, UInt64(20))
                _GSDFiles.write_particles_N!(h, 4)
                _GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/settings";
                                           type_code=UInt8(10), N=length(rec), M=1, data=rec)
                exc = Float64[1.0, 2.0, 0.0, 1.0, 3.0, 0.8333]
                lj_exc = Float64[1.0, 2.0, 0.0, 2.0, 4.0, 0.5]
                _GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/exceptions";
                                           type_code=UInt8(10), N=length(exc), M=1, data=exc)
                _GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/lj_exceptions";
                                           type_code=UInt8(10), N=length(lj_exc), M=1, data=lj_exc)
                _GSDFiles.end_frame!(h)
            end
            fb = Workflow.electrostatics_from_gsd(p_both; frame=1)
            @test fb isa ESP
            @test fb.scaled_pairs == Tuple{Int32,Int32,Float64,Float64}[
                (Int32(1), Int32(2), 0.0, 0.0),
                (Int32(1), Int32(3), 0.8333, 1.0),
                (Int32(2), Int32(4), 1.0, 0.5),
            ]
        end
    end

    @testset "TableWriter: validation, formatting, labels, flattening & append IO" begin
        @test_throws ArgumentError Workflow._validate_writer(TableWriter("a.csv"; mode=:bad))
        @test_throws ArgumentError Workflow._validate_writer(TableWriter("a.csv"; format=:bad))
        @test_throws ArgumentError Workflow._validate_writer(TableWriter("a.csv"; style=:bad))

        w_sci = TableWriter("out.csv"; format=:scientific, style=:auto)
        w_pln = TableWriter("out.log"; format=:plain, mode=:append, style=:auto)
        @test Workflow._validate_writer(w_sci) === w_sci
        @test Workflow._table_style(w_sci) === :csv
        @test Workflow._table_style(w_pln) === :log
        @test Workflow._table_style(TableWriter("out.txt"; style=:log)) === :log
        @test Workflow._writer_append_mode(w_pln)
        @test !Workflow._writer_append_mode(w_sci)

        # _format_table_value branches
        @test occursin("e+", Workflow._format_table_value(w_sci, 12.5))
        @test Workflow._format_table_value(w_pln, 12.5) == "12.5"
        @test Workflow._format_table_value(w_sci, 42) == "42"
        @test Workflow._format_table_value(w_sci, :nve) == "nve"
        @test Workflow._format_table_value(w_sci, nothing) == ""
        @test Workflow._format_table_value(w_sci, "abc") == "abc"

        # _log_format_value branches
        @test occursin("e", Workflow._log_format_value(1.25))
        @test Workflow._log_format_value(7) == "7"
        @test occursin("e", Workflow._log_format_value(1 // 2))
        @test Workflow._log_format_value(:ok) == "ok"
        @test Workflow._log_format_value(nothing) == ""
        @test Workflow._log_format_value("txt") == "txt"

        # _titleize_label, _workflow_group_name, _group_suffix
        @test Workflow._titleize_label(:mean_Msd) == "Mean MSD"
        @test Workflow._titleize_label("vel_Vacf") == "Vel VACF"
        @test Workflow._titleize_label(:mean_msd) == "Mean msd"
        g_hot = Group(:hot, AllSelection())
        @test Workflow._workflow_group_name(ThermodynamicObservable(g_hot)) === :hot
        @test Workflow._workflow_group_name(ThermodynamicObservable(:cold)) === :cold
        @test Workflow._workflow_group_name(ThermodynamicObservable(123)) === nothing
        @test Workflow._workflow_group_name(BathExchangeObservable()) === nothing
        @test Workflow._group_suffix(ThermodynamicObservable(:all)) == ""
        @test Workflow._group_suffix(ThermodynamicObservable(g_hot)) == " (hot)"
        @test Workflow._group_suffix(BathExchangeObservable()) == ""

        # _log_field_label across all Observable subtypes and fields
        th = ThermodynamicObservable(g_hot)
        for (fld, expected) in (
            (:temperature, "Temperature (hot)"),
            (:kinetic_energy, "E_kin (hot)"),
            (:potential_energy, "E_pot (hot)"),
            (:total_energy, "E_tot (hot)"),
            (:virial, "virial (hot)"),
            (:kinetic_energy_accumulated, "E_kin accum (hot)"),
            (:potential_energy_accumulated, "E_pot accum (hot)"),
            (:virial_accumulated, "virial accum (hot)"),
            (:custom_metric, "Custom metric (hot)"),
        )
            @test Workflow._log_field_label(th, fld) == expected
        end

        bath = BathExchangeObservable()
        for (fld, expected) in (
            (:heat, "Bath Energy"),
            (:entropy, "Bath Entropy"),
            (:entropy_production_rate, "Entropy Production Rate"),
            (:temperature_error, "Temperature Error"),
            (:extended_hamiltonian, "Extended Hamiltonian"),
            (:thermostat_kinetic, "Thermostat Kinetic"),
            (:thermostat_potential, "Thermostat Potential"),
            (:other_field, "Other field"),
        )
            @test Workflow._log_field_label(bath, fld) == expected
        end

        vir = VirialObservable(g_hot)
        @test Workflow._log_field_label(vir, :virial) == "virial (hot)"
        @test Workflow._log_field_label(vir, :virial_accumulated) == "virial accum (hot)"
        @test Workflow._log_field_label(vir, :other) == "Other (hot)"

        col = CollisionObservable()
        @test Workflow._log_field_label(col, :counts) == "collision counts"
        @test Workflow._log_field_label(col, :rate) == "collision rate"
        @test Workflow._log_field_label(col, :pair_counts) == "pair collision counts"
        @test Workflow._log_field_label(col, :pair_rates) == "pair collision rate"
        @test Workflow._log_field_label(col, :other) == "Other"
        @test Workflow._log_collision_pair_label(:A_B, :pair_counts) == "A/B collision counts"
        @test Workflow._log_collision_pair_label(:A_B, :pair_rates) == "A/B collision rate"

        msd = MSDObservable(g_hot)
        vacf = VACFObservable(:all)
        @test Workflow._log_field_label(msd, :msd) == "MSD (hot)"
        @test Workflow._log_field_label(vacf, :vacf) == "VACF"
        @test Workflow._log_field_label(msd, :elapsed_time) == "elapsed time (hot)"
        @test Workflow._log_field_label(msd, :elapsed_steps) == "elapsed steps (hot)"
        @test Workflow._log_field_label(msd, :extra) == "Extra (hot)"

        dummy_obs = _DummyCPUObservable(:d)
        @test Workflow._log_field_label(dummy_obs, :foo_bar) == "Foo bar"

        # _flatten_table_value: NamedTuple, AbstractDict, AbstractVector, scalar
        h_nt, v_nt = Workflow._flatten_table_value("p", (a=1, b=(c=2, d=3)))
        @test h_nt == ["p.a", "p.b.c", "p.b.d"] && v_nt == Any[1, 2, 3]
        h_d, v_d = Workflow._flatten_table_value("d", Dict(:z => 9, :a => 4))
        @test h_d == ["d.a", "d.z"] && v_d == Any[4, 9]
        h_v, v_v = Workflow._flatten_table_value("v", [10, 20])
        @test h_v == ["v[1]", "v[2]"] && v_v == [10, 20]
        h_s, v_s = Workflow._flatten_table_value("s", 3.5)
        @test h_s == ["s"] && v_s == [3.5]

        # _center_text & _log_widths
        @test Workflow._center_text("hi", 6) == "  hi  "
        @test Workflow._log_widths(["Time", "Longer Header Name"]) == [15, 20]

        # _open_writer! / _close_writer! idempotency & append header detection
        mktempdir() do tmp
            fpath = joinpath(tmp, "sub", "tbl.csv")
            w = TableWriter(fpath; mode=:replace)
            ctx = Workflow.WriterContext(w, nothing, Workflow._WriterRequest[], nothing,
                                         String[], false, false, false, false, false, false, 0.0,
                                         Dict{Any,Any}(), Dict{Any,Any}())
            Workflow._open_writer!(ctx, w)
            @test ctx.handle !== nothing && !ctx.header_written && ctx.opened
            println(ctx.handle, "step,val")
            # Second open is a no-op
            h1 = ctx.handle
            Workflow._open_writer!(ctx, w)
            @test ctx.handle === h1
            Workflow._close_writer!(ctx, w)
            @test ctx.handle === nothing
            # Second close is a no-op
            Workflow._close_writer!(ctx, w)
            @test ctx.handle === nothing
            # Re-opening an already-opened context appends and preserves existing header
            Workflow._open_writer!(ctx, w)
            @test ctx.header_written
            Workflow._close_writer!(ctx, w)
        end
    end

    @testset "Backends: CPU normalization, guards & compat env handling" begin
        @test Backends.normalize_backend(Backends.CUDABackend()) === Backends.CUDABackend()
        @test Backends.normalize_backend(Backends.CPUBackend()) === Backends.CPUBackend()
        @test Backends.normalize_backend(:cuda) === Backends.CUDABackend()
        @test Backends.normalize_backend(:cpu) === Backends.CPUBackend()
        @test_throws ArgumentError Backends.normalize_backend(:rocm)
        @test_throws ArgumentError Backends.ensure_available(Backends.CPUBackend())
        @test_throws ErrorException Backends.storage_backend([1.0, 2.0])

        # NEQSIMGPU_CUDA_COMPAT=off early return
        withenv("NEQSIMGPU_CUDA_COMPAT" => "off") do
            @test Backends.initialize_backend_runtime!() === nothing
        end
        # Malformed legacy version falls back safely without throwing
        withenv("NEQSIMGPU_CUDA_COMPAT" => "auto", "NEQSIMGPU_CUDA_LEGACY_VERSION" => "not-a-version") do
            @test Backends.initialize_backend_runtime!() === nothing
        end
    end

    @testset "SimulationCore: CPU integrator helpers" begin
        @test_throws ArgumentError SimulationCore._require_positive_dt!(0.0)
        @test_throws ArgumentError SimulationCore._require_positive_dt!(-1e-3)
        @test_throws ArgumentError SimulationCore._require_positive_dt!(NaN)
        @test_throws ArgumentError SimulationCore._require_positive_dt!(Inf)
        @test SimulationCore._require_positive_dt!(1e-3) === nothing

        dummy = _DummyCPUIntegratorSpec()
        @test SimulationCore._param_version(dummy) == UInt64(0)
        @test SimulationCore._bump_param_version!(dummy) === dummy

        # Regression: loose-tolerance ESP must pick a window shape supporting its chosen order P
        sp_loose = Workflow.electrostatics_spec(ESP(coulomb_prefactor=1.0, real_cutoff=3.0, tolerance=2e-2), Float64)
        @test sp_loose.window.order <= ParticleDynamics.Electrostatics.max_prolate_order(sp_loose.window.shape)
    end
end
