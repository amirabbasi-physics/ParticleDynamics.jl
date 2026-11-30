using Test
using CUDA
using ParticleDynamics

function _strip_julia_comments_and_strings(text::AbstractString)
    out = IOBuffer()
    i = firstindex(text)
    last_i = lastindex(text)
    while i <= last_i
        ch = text[i]
        nxt = nextind(text, i)
        if ch == '#' && nxt <= last_i && text[nxt] == '='
            depth = 1
            i = nextind(text, nxt)
            while i <= last_i && depth > 0
                c = text[i]
                n = nextind(text, i)
                if c == '#' && n <= last_i && text[n] == '='
                    depth += 1
                    i = nextind(text, n)
                elseif c == '=' && n <= last_i && text[n] == '#'
                    depth -= 1
                    i = nextind(text, n)
                else
                    c == '\n' && write(out, '\n')
                    i = n
                end
            end
            continue
        elseif ch == '#'
            while i <= last_i && text[i] != '\n'
                i = nextind(text, i)
            end
            continue
        elseif ch == '"' && nxt <= last_i && text[nxt] == '"' &&
               nextind(text, nxt) <= last_i && text[nextind(text, nxt)] == '"'
            i = nextind(text, nextind(text, nxt))
            while i <= last_i
                c = text[i]
                n = nextind(text, i)
                if c == '\\' && n <= last_i
                    text[n] == '\n' && write(out, '\n')
                    i = nextind(text, n)
                elseif c == '"' && n <= last_i && text[n] == '"' &&
                       nextind(text, n) <= last_i && text[nextind(text, n)] == '"'
                    i = nextind(text, nextind(text, n))
                    break
                else
                    c == '\n' && write(out, '\n')
                    i = n
                end
            end
            continue
        elseif ch == '"'
            write(out, '"')
            i = nxt
            while i <= last_i
                c = text[i]
                n = nextind(text, i)
                if c == '\\' && n <= last_i
                    text[n] == '\n' && write(out, '\n')
                    i = nextind(text, n)
                elseif c == '"'
                    write(out, '"')
                    i = n
                    break
                else
                    c == '\n' && write(out, '\n')
                    i = n
                end
            end
            continue
        end
        write(out, ch)
        i = nxt
    end
    return String(take!(out))
end

function _all_submodules(m::Module, seen::Set{Module}=Set{Module}())
    m in seen && return seen
    push!(seen, m)
    for nm in names(m; all=true)
        isdefined(m, nm) || continue
        val = getfield(m, nm)
        if val isa Module && parentmodule(val) === m && val !== m
            _all_submodules(val, seen)
        end
    end
    return seen
end

function _walk_jl_files(root::AbstractString)
    files = String[]
    for (dir, _, names_in_dir) in walkdir(root)
        for fn in names_in_dir
            endswith(fn, ".jl") && push!(files, joinpath(dir, fn))
        end
    end
    sort!(files)
    return files
end

@testset "Static Hygiene & Quality Gates (CPU)" begin
    repo_root = dirname(@__DIR__)
    src_files = _walk_jl_files(joinpath(repo_root, "src"))

    @testset "All exported symbols are defined across all submodules" begin
        undef_exports = Tuple{Module,Symbol}[]
        for m in _all_submodules(ParticleDynamics)
            for sym in names(m)
                isdefined(m, sym) || push!(undef_exports, (m, sym))
            end
        end
        @test isempty(undef_exports)
    end

    @testset "Zero method ambiguities across ParticleDynamics" begin
        ambs = Test.detect_ambiguities(ParticleDynamics; recursive=true)
        if !isempty(ambs)
            @warn "Detected method ambiguities" count=length(ambs) first=ambs[1]
        end
        @test isempty(ambs)
    end

    @testset "Source invariants: <=700 LOC, zero @noinline, zero raw CUDA.@atomic" begin
        too_long = Tuple{String,Int}[]
        bad_noinline = String[]
        bad_atomic = String[]
        for p in src_files
            rel = relpath(p, repo_root)
            raw = read(p, String)
            nlines = count(==('\n'), raw) + (isempty(raw) || endswith(raw, '\n') ? 0 : 1)
            nlines > 700 && push!(too_long, (rel, nlines))
            cleaned = _strip_julia_comments_and_strings(raw)
            for (ln, line) in enumerate(split(cleaned, '\n'))
                occursin(r"@noinline\b", line) && push!(bad_noinline, "$rel:$ln")
                occursin(r"CUDA\.@atomic\b", line) && push!(bad_atomic, "$rel:$ln")
            end
        end
        @test isempty(too_long)
        @test isempty(bad_noinline)
        @test isempty(bad_atomic)
    end

    @testset "GPU kernel hygiene: zero nested @cuda closures, zero Core.Box in wrap_pbc!" begin
        nested_cuda = String[]
        for p in src_files
            rel = relpath(p, repo_root)
            cleaned = _strip_julia_comments_and_strings(read(p, String))
            lines = split(cleaned, '\n')
            nested_names = Set{String}()
            for line in lines
                m = match(r"^\s+function\s+([A-Za-z_]\w*)\s*\(", line)
                m !== nothing && push!(nested_names, String(m.captures[1]))
            end
            isempty(nested_names) && continue
            for (ln, line) in enumerate(lines)
                occursin("@cuda", line) || continue
                for nm in nested_names
                    if occursin(Regex("\\b$(nm)\\s*\\("), line)
                        push!(nested_cuda, "$rel:$ln launches nested closure $nm")
                    end
                end
            end
        end
        @test isempty(nested_cuda)

        for (fn, sig) in (
            (ParticleDynamics.Definitions.wrap_pbc2!, (CuArray{Float32,1}, CuArray{Float32,1}, Tuple{Float32,Float32})),
            (ParticleDynamics.Definitions.wrap_pbc3!, (CuArray{Float32,1}, CuArray{Float32,1}, CuArray{Float32,1}, Tuple{Float32,Float32,Float32})),
        )
            ci = Base.code_lowered(fn, sig)[1]
            @test !occursin("Core.Box", string(ci))
        end
    end

    @testset "Zero unguarded min(threads, N) + cld(N, threads) launches" begin
        hazards = String[]
        for p in src_files
            rel = relpath(p, repo_root)
            cleaned = _strip_julia_comments_and_strings(read(p, String))
            lines = split(cleaned, '\n')
            for (ln, line) in enumerate(lines)
                (occursin(r"\bmin\s*\(\s*\d+\s*,\s*[A-Za-z_]\w*\s*\)", line) ||
                 occursin(r"\bmin\s*\(\s*[A-Za-z_]\w*\s*,\s*\d+\s*\)", line)) || continue
                occursin("max(", line) && continue
                near_after = join(lines[ln:min(length(lines), ln + 2)], "\n")
                (occursin("thread", lowercase(line)) && occursin("cld(", near_after)) || continue
                ctx = join(lines[max(1, ln - 6):min(length(lines), ln + 1)], "\n")
                guarded = any(g -> occursin(g, ctx), ("== 0", "<= 0", "==0", "<=0", "> 0", ">= 1", "< 1", "isempty", "max(1", "max( 1"))
                guarded || push!(hazards, "$rel:$ln: $(strip(line))")
            end
        end
        @test isempty(hazards)
    end

    @testset "Every exported top-level symbol and submodule function is referenced in test/" begin
        test_files = filter(p -> basename(p) != "test_static_hygiene_cpu.jl",
                            _walk_jl_files(joinpath(repo_root, "test")))
        test_corpus = join([read(p, String) for p in test_files], "\n")

        # 1. All top-level exports in ParticleDynamics
        missing_top = Symbol[]
        for sym in names(ParticleDynamics)
            sym === :ParticleDynamics && continue
            pat = Regex("\\b" * replace(String(sym), "!" => "\\!") * "(?![A-Za-z0-9_!])")
            occursin(pat, test_corpus) || push!(missing_top, sym)
        end
        if !isempty(missing_top)
            @warn "Top-level exported symbols never referenced in test/" missing_top
        end
        @test isempty(missing_top)

        # 2. All lowercase (function/constant) exports across all submodules
        missing_sub = Tuple{Module,Symbol}[]
        for m in _all_submodules(ParticleDynamics)
            for sym in names(m)
                s = String(sym)
                isempty(s) && continue
                islowercase(first(s)) || continue
                pat = Regex("\\b" * replace(s, "!" => "\\!") * "(?![A-Za-z0-9_!])")
                occursin(pat, test_corpus) || push!(missing_sub, (m, sym))
            end
        end
        if !isempty(missing_sub)
            @warn "Submodule exported functions never referenced in test/" missing_sub
        end
        @test isempty(missing_sub)
    end
end
