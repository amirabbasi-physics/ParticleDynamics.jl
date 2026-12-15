# ==============================================================================
#   Packed Complex 3D BCC FFT (Warp-Shuffle / Radix-2/3/5 + CUFFT Fallback)
# ==============================================================================
# Evaluates both real BCC cosets (A, B) via ONE complex 3D transform Z = A + iB
# with the 2-real-multiplier conjugate k-space blend:
#   Z'(k) = (R + Im(H)) Z(k) + i Re(H) conj(Z(-k)).
# Custom warp-shuffle / mixed-radix GPU kernels for N ∈ {16, 24, 32, 40, 48}
# (force-only, 0 B spill) + race-free in-place CUFFT complex-3D fallback for
# energy/virial, Float64, and general orthorhombic meshes (N1, N2, N3).

abstract type AbstractMeshWorkspace{T} end

@inline _bcc_bitrev(::Val{8}, l::Int32) = ((l & Int32(1)) << Int32(2)) | (l & Int32(2)) | ((l >> Int32(2)) & Int32(1))
@inline _bcc_bitrev(::Val{16}, l::Int32) = ((l & Int32(1)) << Int32(3)) | ((l & Int32(2)) << Int32(1)) | ((l & Int32(4)) >> Int32(1)) | ((l & Int32(8)) >> Int32(3))
@inline _bcc_bitrev(::Val{32}, l::Int32) = ((l & Int32(1)) << Int32(4)) | ((l & Int32(2)) << Int32(2)) | (l & Int32(4)) | ((l & Int32(8)) >> Int32(2)) | ((l & Int32(16)) >> Int32(4))
@inline _bcc_log2s(::Val{8}) = Int32(3)
@inline _bcc_log2s(::Val{16}) = Int32(4)
@inline _bcc_log2s(::Val{32}) = Int32(5)
@inline _bcc_log2b(::Val{4}) = Int32(2)
@inline _bcc_log2b(::Val{8}) = Int32(3)
@inline _bcc_log2b(::Val{16}) = Int32(4)
@inline _bcc_divmod_r(::Val{1}, k::Int32) = (k, Int32(0))
@inline _bcc_divmod_r(::Val{3}, k::Int32) = (q = (k * Int32(171)) >> Int32(9); (q, k - Int32(3) * q))
@inline _bcc_divmod_r(::Val{5}, k::Int32) = (q = (k * Int32(205)) >> Int32(10); (q, k - Int32(5) * q))

@inline function _bcc_frequency(::Val{R}, ::Val{S}, idx::Int32) where {R,S}
    return (idx >> _bcc_log2s(Val(S))) + Int32(R) * _bcc_bitrev(Val(S), idx & Int32(S - 1))
end

@inline function _bcc_conj_bin(::Val{1}, ::Val{S}, idx::Int32) where {S}
    k = _bcc_bitrev(Val(S), idx)
    return _bcc_bitrev(Val(S), (Int32(S) - k) & Int32(S - 1))
end

@inline function _bcc_conj_bin(::Val{R}, ::Val{S}, idx::Int32) where {R,S}
    k = _bcc_frequency(Val(R), Val(S), idx)
    kc = ifelse(k == Int32(0), Int32(0), Int32(R * S) - k)
    q, rem = _bcc_divmod_r(Val(R), kc)
    return (rem << _bcc_log2s(Val(S))) + _bcc_bitrev(Val(S), q)
end

"""
    prepare_bcc_blend(G_plus, G_minus, mesh) -> Array{NTuple{3,Float64},3}

Form symmetrized half-spectrum `(R, Re(H), Im(H))` blend of shape `(N1÷2+1, N2, N3)`.
"""
function prepare_bcc_blend(G_plus::AbstractArray{<:Real,3}, G_minus::AbstractArray{<:Real,3}, mesh::NTuple{3,Int})
    N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2; D1 = H1 + 1
    (size(G_plus) == (D1, N2, N3) && size(G_minus) == (D1, N2, N3)) ||
        throw(DimensionMismatch("Expected half-spectrum shape $((D1, N2, N3))."))
    P = Float64.(G_plus); Mi = Float64.(G_minus)
    _bcc_symmetrize_half!(P, Mi, mesh)
    blend = Array{NTuple{3,Float64},3}(undef, D1, N2, N3)
    invN1 = 1.0 / N1; invN2 = 1.0 / N2; invN3 = 1.0 / N3
    @inbounds for iz in 0:(N3 - 1)
        sz = iz <= H3 ? iz : iz - N3
        for iy in 0:(N2 - 1)
            sy = iy <= H2 ? iy : iy - N2
            for ix in 0:H1
                a = P[ix + 1, iy + 1, iz + 1]; b = Mi[ix + 1, iy + 1, iz + 1]; d = 0.5 * (a - b)
                sn, cs = sincos(-pi * (ix * invN1 + sy * invN2 + sz * invN3))
                blend[ix + 1, iy + 1, iz + 1] = (0.5 * (a + b), d * cs, d * sn)
            end
        end
    end
    return blend
end

"""
    prepare_bcc_green(G_plus, G_minus, mesh; order=:natural, R=1, S=mesh[1], T=Float32)

Precompute packed 2-real-multiplier complex-FFT Green's table `(R + Im(H), Re(H))`.
"""
function prepare_bcc_green(G_plus::AbstractArray{<:Real,3}, G_minus::AbstractArray{<:Real,3}, mesh::NTuple{3,Int};
                           order::Symbol=:natural, R::Int=1, S::Int=mesh[1], T::Type{<:AbstractFloat}=Float32)
    return _prepare_bcc_green_from_blend(prepare_bcc_blend(G_plus, G_minus, mesh), mesh; order, R, S, T)
end

function _prepare_bcc_green_from_blend(blend::Array{NTuple{3,Float64},3}, mesh::NTuple{3,Int};
                                       order::Symbol=:natural, R::Int=1, S::Int=mesh[1],
                                       T::Type{<:AbstractFloat}=Float32)
    N1, N2, N3 = mesh; H1 = N1 ÷ 2
    out = Vector{NTuple{2,T}}(undef, N1 * N2 * N3)
    if order === :natural
        @inbounds for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:(N1 - 1)
            flip = ix > H1
            kx = flip ? (N1 - ix) : ix; ky = flip ? ((N2 - iy) % N2) : iy; kz = flip ? ((N3 - iz) % N3) : iz
            rv, hr, hi = blend[kx + 1, ky + 1, kz + 1]
            out[ix + N1 * (iy + N2 * iz) + 1] = (T(rv + (flip ? -hi : hi)), T(hr))
        end
    elseif order === :packed
        N = R * S
        (N1 == N && N2 == N && N3 == N) || throw(ArgumentError("Packed BCC green requires cubic ($(N)³); got $(mesh)."))
        vR = Val(R); vS = Val(S)
        @inbounds for xb in 0:(N - 1), yb in 0:(N - 1), zb in 0:(N - 1)
            kx = Int(_bcc_frequency(vR, vS, Int32(xb)))
            ky = Int(_bcc_frequency(vR, vS, Int32(yb)))
            kz = Int(_bcc_frequency(vR, vS, Int32(zb)))
            flip = kx > H1
            flip && (kx = N - kx; ky = (N - ky) % N; kz = (N - kz) % N)
            rv, hr, hi = blend[kx + 1, ky + 1, kz + 1]
            out[zb + N * (yb + N * xb) + 1] = (T(rv + (flip ? -hi : hi)), T(hr))
        end
    else
        throw(ArgumentError("Unknown BCC green order $(order); expected :natural or :packed."))
    end
    return out
end

function _bcc_make_roots(R::Int, S::Int)
    tau = 2.0 * pi
    out = zeros(ComplexF32, R == 1 ? (S ÷ 2) : (S + R * S))
    @inbounds for i in 0:(S ÷ 2 - 1)
        a = tau * i / S; out[i + 1] = ComplexF32(cos(a), -sin(a))
    end
    S >= 4 && (out[S ÷ 4 + 1] = ComplexF32(0.0f0, -1.0f0))
    if R > 1
        @inbounds for r in 0:(R - 1), lane in 0:(S - 1)
            a = tau * r * lane / (R * S); out[S + r * S + lane + 1] = ComplexF32(cos(a), -sin(a))
        end
    end
    return out
end

function _bcc_make_tasks(R::Int, S::Int, B::Int)
    N = R * S; vR = Val(R); vS = Val(S); tasks = NTuple{4,Int32}[]
    for x in 0:(N - 1), y in 0:B:(N - 1)
        xp = Int(_bcc_conj_bin(vR, vS, Int32(x)))
        yp = (Int(_bcc_conj_bin(vR, vS, Int32(y))) ÷ B) * B
        x * N + y <= xp * N + yp && push!(tasks, (Int32(x), Int32(y), Int32(xp), Int32(yp)))
    end
    return tasks
end

# ------------------------------------------------------------------------------
# Device Warp-Shuffle / Mixed-Radix 1D FFT Primitives (0 B `.local` spill)
# ------------------------------------------------------------------------------

@inline _cf32_mul(a::ComplexF32, b::ComplexF32) =
    ComplexF32(muladd(-imag(a), imag(b), real(a) * real(b)), muladd(imag(a), real(b), real(a) * imag(b)))
@inline _cf32_fma(a::ComplexF32, s::Float32, b::ComplexF32) =
    ComplexF32(muladd(real(a), s, real(b)), muladd(imag(a), s, imag(b)))
@inline _cf32_rot_p(a::ComplexF32) = ComplexF32(-imag(a), real(a))
@inline _cf32_rot_m(a::ComplexF32) = ComplexF32(imag(a), -real(a))
@inline _cf32_shfl_xor(a::ComplexF32, stride::Int32) =
    ComplexF32(shfl_xor_sync(0xffffffff, real(a), stride), shfl_xor_sync(0xffffffff, imag(a), stride))
@inline _cf32_shfl_idx(a::ComplexF32, lane1::Int32) =
    ComplexF32(shfl_sync(0xffffffff, real(a), lane1), shfl_sync(0xffffffff, imag(a), lane1))
@inline _bcc_apply_green(g::NTuple{2,Float32}, a::ComplexF32, c::ComplexF32) =
    ComplexF32(muladd(g[2], imag(c), g[1] * real(a)), muladd(g[2], real(c), g[1] * imag(a)))

@inline _bcc_odd_dft(a::NTuple{1,ComplexF32}, ::Val{INV}) where {INV} = a
@inline function _bcc_odd_dft(a::NTuple{3,ComplexF32}, ::Val{INV}) where {INV}
    sgn = INV ? 0.8660254037844386f0 : -0.8660254037844386f0
    p = a[1]; s1 = a[2] + a[3]; d1 = a[2] - a[3]
    e = _cf32_fma(s1, -0.5f0, p); o = _cf32_rot_p(d1) * sgn
    return (p + s1, e + o, e - o)
end
@inline function _bcc_odd_dft(a::NTuple{5,ComplexF32}, ::Val{INV}) where {INV}
    p = a[1]; s1 = a[2] + a[5]; d1 = a[2] - a[5]; s2 = a[3] + a[4]; d2 = a[3] - a[4]
    c1 = 0.30901699437494745f0; c2 = -0.8090169943749474f0
    a1 = INV ? 0.9510565162951535f0 : -0.9510565162951535f0
    a2 = INV ? 0.5877852522924732f0 : -0.5877852522924732f0
    e1 = _cf32_fma(s2, c2, _cf32_fma(s1, c1, p)); e2 = _cf32_fma(s2, c1, _cf32_fma(s1, c2, p))
    o1 = _cf32_rot_p(_cf32_fma(d2, a2, d1 * a1)); o2 = _cf32_rot_p(_cf32_fma(d2, -a1, d1 * a2))
    return (p + s1 + s2, e1 + o1, e2 + o2, e2 - o2, e1 - o1)
end

@inline function _bcc_subwarp_stage_1(t::ComplexF32, lane::Int32, roots, ::Val{H}, ::Val{S}, ::Val{INV}) where {H,S,INV}
    hi = (lane & Int32(H)) != Int32(0)
    if INV
        if H == 2
            hi && ((lane & Int32(1)) != Int32(0)) && (t = _cf32_rot_p(t))
        elseif H >= 4
            hi && (t = _cf32_mul(t, conj(@inbounds roots[(lane & Int32(H - 1)) * Int32(S ÷ (2 * H)) + Int32(1)])))
        end
    end
    r = _cf32_shfl_xor(t, Int32(H))
    t = ifelse(hi, r - t, r + t)
    if !INV
        if H == 2
            hi && ((lane & Int32(1)) != Int32(0)) && (t = _cf32_rot_m(t))
        elseif H >= 4
            hi && (t = _cf32_mul(t, @inbounds roots[(lane & Int32(H - 1)) * Int32(S ÷ (2 * H)) + Int32(1)]))
        end
    end
    return t
end

@generated function _bcc_subwarp_stage(a::NTuple{R,ComplexF32}, lane::Int32, roots, ::Val{H}, ::Val{S}, ::Val{INV}) where {R,H,S,INV}
    return Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, [:(_bcc_subwarp_stage_1(a[$j], lane, roots, Val($H), Val($S), Val($INV))) for j in 1:R]...))))
end

@generated function _bcc_subwarp_fft(a::NTuple{R,ComplexF32}, lane::Int32, roots, ::Val{S}, ::Val{INV}) where {R,S,INV}
    ex = Expr(:block, Expr(:meta, :inline))
    h = INV ? 1 : (S ÷ 2)
    while INV ? (h < S) : (h >= 1)
        push!(ex.args, :(a = _bcc_subwarp_stage(a, lane, roots, Val($h), Val($S), Val($INV))))
        h = INV ? (h * 2) : (h ÷ 2)
    end
    push!(ex.args, :(return a))
    return ex
end

@generated function _bcc_apply_mixed_tw(a::NTuple{R,ComplexF32}, lane::Int32, roots, ::Val{S}, ::Val{INV}) where {R,S,INV}
    R == 1 && return Expr(:block, Expr(:meta, :inline), :(return a))
    args = Expr[:(a[1])]
    for j in 1:(R - 1)
        idx = Int32(S + j * S + 1)
        push!(args, :(_cf32_mul(a[$(j + 1)], $(INV ? :(conj(@inbounds roots[$idx + lane])) : :(@inbounds roots[$idx + lane])))))
    end
    return Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, args...))))
end

@inline function _bcc_line_fft(a::NTuple{R,ComplexF32}, lane::Int32, roots, ::Val{S}, ::Val{INV}) where {R,S,INV}
    if INV
        return _bcc_odd_dft(_bcc_apply_mixed_tw(_bcc_subwarp_fft(a, lane, roots, Val(S), Val(true)), lane, roots, Val(S), Val(true)), Val(true))
    end
    return _bcc_subwarp_fft(_bcc_apply_mixed_tw(_bcc_odd_dft(a, Val(false)), lane, roots, Val(S), Val(false)), lane, roots, Val(S), Val(false))
end

# ------------------------------------------------------------------------------
# Custom GPU Kernels: Pass 1/3 (`xy`) and Pass 2 (`z_green`)
# ------------------------------------------------------------------------------

@generated function _bcc_load_xy_line(grid, plane, base::Int32, rn::Int32, l::Int32, ::Val{R}, ::Val{S}, ::Val{INV}) where {R,S,INV}
    args = [INV ? :(@inbounds plane[base + Int32($(j * S)) + l]) :
                  :(@inbounds ComplexF32(grid[base + Int32($(j * S)) + l], grid[base + Int32($(j * S)) + l + rn])) for j in 0:(R - 1)]
    return Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, args...))))
end

@generated function _bcc_store_sh_part!(sh, i::Int32, l::Int32, part::Int32, a::NTuple{R,ComplexF32}, ::Val{S}, ::Val{ND}) where {R,S,ND}
    ex = Expr(:block, Expr(:meta, :inline))
    for j in 0:(R - 1)
        if ND == R * S
            push!(ex.args, :(@inbounds sh[i + Int32(1), Int32($(j * S)) + l + Int32(1)] = a[$(j + 1)]))
        else
            push!(ex.args, :(k = Int32($(j * S)) + l; ifelse(part == Int32(0), k < Int32($ND), k >= Int32($ND)) && (@inbounds sh[i + Int32(1), k - part * Int32($ND) + Int32(1)] = a[$(j + 1)])))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _bcc_load_sh_col(sh, i::Int32, l::Int32, ::Val{R}, ::Val{S}) where {R,S}
    return Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, [:(@inbounds sh[Int32($(j * S)) + l + Int32(1), i + Int32(1)]) for j in 0:(R - 1)]...))))
end

@generated function _bcc_store_xy_line!(grid, plane, base::Int32, rn::Int32, l::Int32, a::NTuple{R,ComplexF32}, ::Val{S}, ::Val{INV}) where {R,S,INV}
    ex = Expr(:block, Expr(:meta, :inline))
    for j in 0:(R - 1)
        k = Int32(j * S)
        push!(ex.args, INV ? :(@inbounds (v = a[$(j + 1)]; grid[base + $k + l] = real(v); grid[base + $k + l + rn] = imag(v))) :
                             :(@inbounds plane[base + $k + l] = a[$(j + 1)]))
    end
    push!(ex.args, :(return nothing))
    return ex
end

function _bcc_fft_xy_kernel!(grid::CuDeviceVector{Float32}, plane::CuDeviceVector{ComplexF32},
                             roots::CuDeviceVector{ComplexF32}, ::Val{R}, ::Val{S}, ::Val{BS}, ::Val{DUP}, ::Val{INV}) where {R,S,BS,DUP,INV}
    N = R * S; ND = N ÷ DUP; Tlines = BS ÷ S
    roots = _const_ro(roots)
    sh = CuStaticSharedArray(ComplexF32, (N, ND + 1))
    bid0 = blockIdx().x - Int32(1)
    z = DUP == 1 ? bid0 : (bid0 >> Int32(1))
    part = DUP == 1 ? Int32(0) : (bid0 & Int32(1))
    tid0 = threadIdx().x - Int32(1)
    l = tid0 & Int32(S - 1); j0 = tid0 >> _bcc_log2s(Val(S))
    rn = Int32(N * N * N); zbase = z * Int32(N * N) + Int32(1)
    off = Int32(0)
    while off < Int32(N)
        i = j0 + off; valid = i < Int32(N)
        a = valid ? _bcc_load_xy_line(grid, plane, zbase + i * Int32(N), rn, l, Val(R), Val(S), Val(INV)) : ntuple(_ -> zero(ComplexF32), Val(R))
        a = _bcc_line_fft(a, l, roots, Val(S), Val(INV))
        valid && _bcc_store_sh_part!(sh, i, l, part, a, Val(S), Val(ND))
        off += Int32(Tlines)
    end
    sync_threads()
    off = Int32(0)
    while off < Int32(ND)
        i = j0 + off; valid = i < Int32(ND)
        a = valid ? _bcc_load_sh_col(sh, i, l, Val(R), Val(S)) : ntuple(_ -> zero(ComplexF32), Val(R))
        a = _bcc_line_fft(a, l, roots, Val(S), Val(INV))
        valid && _bcc_store_xy_line!(grid, plane, zbase + (part * Int32(ND) + i) * Int32(N), rn, l, a, Val(S), Val(INV))
        off += Int32(Tlines)
    end
    return
end

@generated function _bcc_load_z_col(sh, slice::Int32, l::Int32, w::Int32, ::Val{R}, ::Val{S}) where {R,S}
    return Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, [:(@inbounds sh[Int32($(j * S)) + l + Int32(1), w + Int32(1), slice]) for j in 0:(R - 1)]...))))
end

@generated function _bcc_store_z_col!(sh, slice::Int32, l::Int32, w::Int32, a::NTuple{R,ComplexF32}, ::Val{S}) where {R,S}
    ex = Expr(:block, Expr(:meta, :inline))
    for j in 0:(R - 1); push!(ex.args, :(@inbounds sh[Int32($(j * S)) + l + Int32(1), w + Int32(1), slice] = a[$(j + 1)])); end
    push!(ex.args, :(return nothing))
    return ex
end

@inline _bcc_re_conj_dot(a::ComplexF32, ap::ComplexF32) =
    muladd(Float64(real(a)), Float64(real(ap)), Float64(imag(a)) * Float64(imag(ap)))

@generated function _bcc_blend_z_smem_e(a::NTuple{R,ComplexF32}, b::NTuple{R,ComplexF32}, sh, green,
                                        x::Int32, y::Int32, xp::Int32, yp::Int32, l::Int32, w::Int32, wc::Int32,
                                        self::Bool, ::Val{S}, ::Val{ENERGY}) where {R,S,ENERGY}
    N = R * S; ex = Expr(:block, Expr(:meta, :inline), :(e_loc = 0.0))
    a_syms = Symbol[]; b_syms = Symbol[]
    for j in 0:(R - 1)
        sa = Symbol(:ao, j); sb = Symbol(:bo, j)
        push!(a_syms, sa); push!(b_syms, sb)
        push!(ex.args, :(begin
            kk = Int32($(j * S)) + l; kc = _bcc_conj_bin(Val($R), Val($S), kk)
            a_in = a[$(j + 1)]
            $sa = _bcc_apply_green((@inbounds green[kk + Int32($N) * ((y + w) + Int32($N) * x) + Int32(1)]),
                                   a_in, (@inbounds sh[kc + Int32(1), wc + Int32(1), ifelse(self, Int32(1), Int32(2))]))
            $(ENERGY ? :(e_loc += _bcc_re_conj_dot(a_in, $sa)) : :nothing)
            $sb = self ? zero(ComplexF32) : begin
                b_in = b[$(j + 1)]
                bv = _bcc_apply_green((@inbounds green[kk + Int32($N) * ((yp + wc) + Int32($N) * xp) + Int32(1)]),
                                      b_in, (@inbounds sh[kc + Int32(1), w + Int32(1), Int32(1)]))
                $(ENERGY ? :(e_loc += _bcc_re_conj_dot(b_in, bv)) : :nothing)
                bv
            end
        end))
    end
    push!(ex.args, :(return $(Expr(:tuple, a_syms...)), $(Expr(:tuple, b_syms...)), e_loc))
    return ex
end

@inline function _bcc_fft_z_green_body!(plane::CuDeviceVector{ComplexF32}, green::CuDeviceVector{NTuple{2,Float32}},
                                       roots::CuDeviceVector{ComplexF32}, tasks::CuDeviceVector{NTuple{4,Int32}},
                                       acc, ::Val{R}, ::Val{S}, ::Val{B},
                                       ::Val{ENERGY}, ::Val{WRITE_PLANE}) where {R,S,B,ENERGY,WRITE_PLANE}
    N = R * S; BS = B * S; shb = _bcc_log2b(Val(B)); n2 = Int32(N * N)
    green = _const_ro(green); roots = _const_ro(roots); tasks = _const_ro(tasks)
    sh = CuStaticSharedArray(ComplexF32, (N, B + 1, 2))
    v = @inbounds tasks[blockIdx().x]
    x = v[1]; y = v[2]; xp = v[3]; yp = v[4]; self = (x == xp) & (y == yp)
    t = threadIdx().x - Int32(1); l = t & Int32(S - 1); w = t >> _bcc_log2s(Val(S))
    for j in Int32(0):Int32(R - 1)
        idx = t + j * Int32(BS); iz = idx >> shb; iy = idx & Int32(B - 1)
        @inbounds sh[iz + Int32(1), iy + Int32(1), Int32(1)] = plane[(y + iy) + Int32(N) * x + n2 * iz + Int32(1)]
        !self && (@inbounds sh[iz + Int32(1), iy + Int32(1), Int32(2)] = plane[(yp + iy) + Int32(N) * xp + n2 * iz + Int32(1)])
    end
    sync_threads()
    wc = _bcc_conj_bin(Val(R), Val(S), y + w) & Int32(B - 1)
    a = _bcc_line_fft(_bcc_load_z_col(sh, Int32(1), l, w, Val(R), Val(S)), l, roots, Val(S), Val(false))
    b = self ? ntuple(_ -> zero(ComplexF32), Val(R)) :
               _bcc_line_fft(_bcc_load_z_col(sh, Int32(2), l, wc, Val(R), Val(S)), l, roots, Val(S), Val(false))
    e_loc = 0.0
    if (R == 1) && (S == 32) && !self
        zp = _bcc_conj_bin(Val(1), Val(32), l) + Int32(1)
        ga = @inbounds green[l + Int32(N) * ((y + w) + Int32(N) * x) + Int32(1)]
        gb = @inbounds green[l + Int32(N) * ((yp + wc) + Int32(N) * xp) + Int32(1)]
        a1 = a[1]; b1 = b[1]
        a_out = _bcc_apply_green(ga, a1, _cf32_shfl_idx(b1, zp))
        b_out = _bcc_apply_green(gb, b1, _cf32_shfl_idx(a1, zp))
        ENERGY && (e_loc = _bcc_re_conj_dot(a1, a_out) + _bcc_re_conj_dot(b1, b_out))
        a = (a_out,); b = (b_out,)
    else
        sync_threads()
        _bcc_store_z_col!(sh, Int32(1), l, w, a, Val(S))
        !self && _bcc_store_z_col!(sh, Int32(2), l, wc, b, Val(S))
        sync_threads()
        a, b, e_loc = _bcc_blend_z_smem_e(a, b, sh, green, x, y, xp, yp, l, w, wc, self, Val(S), Val(ENERGY))
    end
    ENERGY && _block_accumulate1!(acc, 0.25 * e_loc)
    WRITE_PLANE || return
    a = _bcc_line_fft(a, l, roots, Val(S), Val(true))
    !self && (b = _bcc_line_fft(b, l, roots, Val(S), Val(true)))
    sync_threads()
    _bcc_store_z_col!(sh, Int32(1), l, w, a, Val(S))
    !self && _bcc_store_z_col!(sh, Int32(2), l, wc, b, Val(S))
    sync_threads()
    for j in Int32(0):Int32(R - 1)
        idx = t + j * Int32(BS); iz = idx >> shb; iy = idx & Int32(B - 1)
        @inbounds plane[(y + iy) + Int32(N) * x + n2 * iz + Int32(1)] = sh[iz + Int32(1), iy + Int32(1), Int32(1)]
        !self && (@inbounds plane[(yp + iy) + Int32(N) * xp + n2 * iz + Int32(1)] = sh[iz + Int32(1), iy + Int32(1), Int32(2)])
    end
    return nothing
end
function _bcc_fft_z_green_kernel!(plane::CuDeviceVector{ComplexF32}, green::CuDeviceVector{NTuple{2,Float32}},
                                  roots::CuDeviceVector{ComplexF32}, tasks::CuDeviceVector{NTuple{4,Int32}},
                                  acc, vR::Val{R}, vS::Val{S}, vB::Val{B},
                                  vE::Val{ENERGY}, vW::Val{WRITE_PLANE}) where {R,S,B,ENERGY,WRITE_PLANE}
    _bcc_fft_z_green_body!(plane, green, roots, tasks, acc, vR, vS, vB, vE, vW); return
end
function _bcc_fft_z_green_kernel!(plane::CuDeviceVector{ComplexF32}, green::CuDeviceVector{NTuple{2,Float32}},
                                  roots::CuDeviceVector{ComplexF32}, tasks::CuDeviceVector{NTuple{4,Int32}},
                                  vR::Val{R}, vS::Val{S}, vB::Val{B}) where {R,S,B}
    _bcc_fft_z_green_body!(plane, green, roots, tasks, nothing, vR, vS, vB, Val(false), Val(true)); return
end

# ------------------------------------------------------------------------------
# CUFFT Complex-3D Fallback (All Even/Odd Meshes, Float32/64, Energy + 6-Virial)
# ------------------------------------------------------------------------------

function _bcc_pack_z_kernel!(spec_z::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{T}, n3::Int32) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n3 && (@inbounds spec_z[i] = Complex{T}(grid[i], grid[i + n3]))
    return
end

function _bcc_unpack_z_kernel!(grid::CuDeviceVector{T}, spec_z::CuDeviceVector{Complex{T}}, n3::Int32) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n3 && (@inbounds (z = spec_z[i]; grid[i] = real(z); grid[i + n3] = imag(z)))
    return
end

function _bcc_make_phase1d(N::Int)
    H = N ÷ 2
    return ComplexF64[cis(-pi * (i <= H ? i : i - N) / N) for i in 0:(N - 1)]
end

@inline function _bcc_energy_virial_mode(za::Complex{T}, zc::Complex{T}, gp::Float64, gm::Float64,
                                         vp, vm, hidx::Int32, ix::Int32, iy::Int32, iz::Int32,
                                         ph1, ph2, ph3, ::Val{VIRIAL}) where {T,VIRIAL}
    ar = 0.5 * (Float64(real(za)) + Float64(real(zc))); ai = 0.5 * (Float64(imag(za)) - Float64(imag(zc)))
    br = 0.5 * (Float64(imag(za)) + Float64(imag(zc))); bi = 0.5 * (Float64(real(zc)) - Float64(real(za)))
    @inbounds begin
        p1 = ph1[ix + Int32(1)]; p2 = ph2[iy + Int32(1)]; p3 = ph3[iz + Int32(1)]
    end
    r12 = muladd(-imag(p1), imag(p2), real(p1) * real(p2))
    i12 = muladd(imag(p1), real(p2), real(p1) * imag(p2))
    cs = muladd(-i12, imag(p3), r12 * real(p3))
    sn = muladd(i12, real(p3), r12 * imag(p3))
    ebr = cs * br - sn * bi; ebi = cs * bi + sn * br
    qp2 = (0.5 * (ar + ebr))^2 + (0.5 * (ai + ebi))^2
    qm2 = (0.5 * (ar - ebr))^2 + (0.5 * (ai - ebi))^2
    em = 0.5 * (gp * qp2 + gm * qm2)
    VIRIAL || return em, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    @inbounds return (em,
        0.5 * (Float64(vp[1, hidx]) * qp2 + Float64(vm[1, hidx]) * qm2),
        0.5 * (Float64(vp[2, hidx]) * qp2 + Float64(vm[2, hidx]) * qm2),
        0.5 * (Float64(vp[3, hidx]) * qp2 + Float64(vm[3, hidx]) * qm2),
        0.5 * (Float64(vp[4, hidx]) * qp2 + Float64(vm[4, hidx]) * qm2),
        0.5 * (Float64(vp[5, hidx]) * qp2 + Float64(vm[5, hidx]) * qm2),
        0.5 * (Float64(vp[6, hidx]) * qp2 + Float64(vm[6, hidx]) * qm2))
end

function _bcc_cufft_blend_kernel!(spec_z::CuDeviceVector{Complex{T}}, green_nat::CuDeviceVector{NTuple{2,T}},
                                  Gp::CuDeviceVector{T}, Gm::CuDeviceVector{T},
                                  Vp::CuDeviceMatrix{T}, Vm::CuDeviceMatrix{T},
                                  ph1::CuDeviceVector{ComplexF64}, ph2::CuDeviceVector{ComplexF64}, ph3::CuDeviceVector{ComplexF64},
                                  acc::CuDeviceVector{Float64},
                                  N1::Int32, N2::Int32, N3::Int32, ::Val{ENERGY}, ::Val{VIRIAL}) where {T,ENERGY,VIRIAL}
    green_nat = _const_ro(green_nat); Gp = _const_ro(Gp); Gm = _const_ro(Gm); Vp = _const_ro(Vp); Vm = _const_ro(Vm)
    ph1 = _const_ro(ph1); ph2 = _const_ro(ph2); ph3 = _const_ro(ph3)
    n12 = N1 * N2; total = n12 * N3
    idx0 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    e = 0.0; w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if idx0 < total
        iz = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx0), reinterpret(UInt32, n12)))
        rem = idx0 - iz * n12
        iy = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, rem), reinterpret(UInt32, N1)))
        ix = rem - iy * N1
        ixc = ix == Int32(0) ? Int32(0) : (N1 - ix); iyc = iy == Int32(0) ? Int32(0) : (N2 - iy); izc = iz == Int32(0) ? Int32(0) : (N3 - iz)
        idxc = ixc + N1 * (iyc + N2 * izc)
        if idx0 <= idxc
            @inbounds begin
                za = spec_z[idx0 + Int32(1)]; ga = green_nat[idx0 + Int32(1)]
                H1 = N1 >> Int32(1); D1 = H1 + Int32(1)
                if idx0 == idxc
                    spec_z[idx0 + Int32(1)] = Complex{T}(muladd(ga[2], imag(za), ga[1] * real(za)), muladd(ga[2], real(za), ga[1] * imag(za)))
                    if ENERGY
                        hidx = ix + D1 * (iy + N2 * iz) + Int32(1)
                        e, w1, w2, w3, w4, w5, w6 = _bcc_energy_virial_mode(za, za, Float64(Gp[hidx]), Float64(Gm[hidx]), Vp, Vm, hidx, ix, iy, iz, ph1, ph2, ph3, Val(VIRIAL))
                    end
                else
                    zc = spec_z[idxc + Int32(1)]; gc = green_nat[idxc + Int32(1)]
                    spec_z[idx0 + Int32(1)] = Complex{T}(muladd(ga[2], imag(zc), ga[1] * real(za)), muladd(ga[2], real(zc), ga[1] * imag(za)))
                    spec_z[idxc + Int32(1)] = Complex{T}(muladd(gc[2], imag(za), gc[1] * real(zc)), muladd(gc[2], real(za), gc[1] * imag(zc)))
                    if ENERGY
                        use_a = ix <= H1
                        hx = use_a ? ix : ixc; hy = use_a ? iy : iyc; hz = use_a ? iz : izc
                        hidx = hx + D1 * (hy + N2 * hz) + Int32(1)
                        em, u1, u2, u3, u4, u5, u6 = _bcc_energy_virial_mode(
                            use_a ? za : zc, use_a ? zc : za, Float64(Gp[hidx]), Float64(Gm[hidx]),
                            Vp, Vm, hidx, hx, hy, hz, ph1, ph2, ph3, Val(VIRIAL))
                        e = 2.0 * em; w1 = 2.0 * u1; w2 = 2.0 * u2; w3 = 2.0 * u3; w4 = 2.0 * u4; w5 = 2.0 * u5; w6 = 2.0 * u6
                    end
                end
            end
        end
    end
    ENERGY && (VIRIAL ? _block_accumulate7!(acc, (e, w1, w2, w3, w4, w5, w6)) : _block_accumulate1!(acc, e))
    return
end

# ------------------------------------------------------------------------------
# `BccFFTPlan`, `BccMeshWorkspace`, and Execution Dispatch
# ------------------------------------------------------------------------------

struct BccFFTPlan
    N::Int; R::Int; S::Int; B::Int; BS_xy::Int; DUP::Int
    roots::CuArray{ComplexF32,1}; tasks::CuArray{NTuple{4,Int32},1}
end

function _bcc_fft_params(N::Int)
    N == 16 && return (1, 16, 4, 128, 1)
    N == 24 && return (3, 8,  8, 192, 1)
    N == 32 && return (1, 32, 4, 512, 1)
    N == 40 && return (5, 8,  8, 320, 1)
    N == 48 && return (3, 16, 16, 384, 2)
    return nothing
end

function maybe_bcc_fft_plan(::Type{T}, mesh::NTuple{3,Int}) where {T<:AbstractFloat}
    (T === Float32 && mesh[1] == mesh[2] == mesh[3]) || return nothing
    p = _bcc_fft_params(mesh[1]); p === nothing && return nothing
    R, S, B, BS_xy, DUP = p
    return BccFFTPlan(mesh[1], R, S, B, BS_xy, DUP, CuArray(_bcc_make_roots(R, S)), CuArray(_bcc_make_tasks(R, S, B)))
end

"""
    BccMeshWorkspace{T} <: AbstractMeshWorkspace{T}

Device workspace for two-coset BCC mesh electrostatics / dispersion.
"""
mutable struct BccMeshWorkspace{T<:AbstractFloat} <: AbstractMeshWorkspace{T}
    mesh::NTuple{3,Int}
    grid::CuArray{T,4}; grid_flat::CuArray{T,1}
    spec_z::CuArray{Complex{T},3}; spec_z_flat::CuArray{Complex{T},1}
    green_packed::CuArray{NTuple{2,T},1}; green_nat::CuArray{NTuple{2,T},1}
    G_plus::CuArray{T,1}; G_minus::CuArray{T,1}
    Vc_plus::CuArray{T,2}; Vc_minus::CuArray{T,2}
    ph1::CuArray{ComplexF64,1}; ph2::CuArray{ComplexF64,1}; ph3::CuArray{ComplexF64,1}
    fft_plan::Union{Nothing,BccFFTPlan}; _cufft_fwd::Any; _cufft_bwd::Any
    acc::CuArray{Float64,1}
end

function Base.getproperty(ws::BccMeshWorkspace, s::Symbol)
    if s === :cufft_fwd
        p = getfield(ws, :_cufft_fwd)
        p === nothing && (p = CUDA.CUFFT.plan_fft!(getfield(ws, :spec_z)); setfield!(ws, :_cufft_fwd, p))
        return p
    elseif s === :cufft_bwd
        p = getfield(ws, :_cufft_bwd)
        p === nothing && (p = CUDA.CUFFT.plan_bfft!(getfield(ws, :spec_z)); setfield!(ws, :_cufft_bwd, p))
        return p
    end
    return getfield(ws, s)
end

function BccMeshWorkspace(::Type{T}, mesh::NTuple{3,Int}; custom_fft::Bool=true) where {T<:AbstractFloat}
    N1, N2, N3 = mesh; n3 = Int128(N1) * N2 * N3; nhalf = Int128(N1 ÷ 2 + 1) * N2 * N3
    2 * n3 < typemax(Int32) || throw(ArgumentError("BCC mesh $(mesh) exceeds 32-bit grid indexing."))
    grid = CUDA.zeros(T, N1, N2, N3, 2); spec_z = CUDA.zeros(Complex{T}, N1, N2, N3)
    fp = custom_fft ? maybe_bcc_fft_plan(T, mesh) : nothing
    cfwd = fp === nothing ? CUDA.CUFFT.plan_fft!(spec_z) : nothing
    cbwd = fp === nothing ? CUDA.CUFFT.plan_bfft!(spec_z) : nothing
    return BccMeshWorkspace{T}(
        mesh, grid, reshape(grid, :), spec_z, reshape(spec_z, :),
        CUDA.fill((zero(T), zero(T)), Int(n3)), CUDA.fill((zero(T), zero(T)), Int(n3)),
        CUDA.zeros(T, Int(nhalf)), CUDA.zeros(T, Int(nhalf)),
        CUDA.zeros(T, 6, Int(nhalf)), CUDA.zeros(T, 6, Int(nhalf)),
        CuArray(_bcc_make_phase1d(N1)), CuArray(_bcc_make_phase1d(N2)), CuArray(_bcc_make_phase1d(N3)),
        fp, cfwd, cbwd, CUDA.zeros(Float64, 7))
end

function upload_bcc_influence!(ws::BccMeshWorkspace{T}, Gp::Array{Float64,3}, Gm::Array{Float64,3},
                               Vp::Array{Float64,4}, Vm::Array{Float64,4}) where {T}
    mesh = ws.mesh
    Ps = copy(Gp); Ms = copy(Gm); _bcc_symmetrize_half!(Ps, Ms, mesh)
    blend = prepare_bcc_blend(Ps, Ms, mesh)
    gnat = _prepare_bcc_green_from_blend(blend, mesh; order=:natural, T)
    copyto!(ws.green_nat, gnat)
    fp = ws.fft_plan
    copyto!(ws.green_packed, fp !== nothing ? _prepare_bcc_green_from_blend(blend, mesh; order=:packed, R=fp.R, S=fp.S, T) : gnat)
    copyto!(ws.G_plus, T.(vec(Ps))); copyto!(ws.G_minus, T.(vec(Ms)))
    if !isempty(Vp)
        nh = length(ws.G_plus)
        copyto!(ws.Vc_plus, T.(reshape(Vp, 6, nh))); copyto!(ws.Vc_minus, T.(reshape(Vm, 6, nh)))
    end
    return ws
end

function _launch_bcc_custom_xy!(grid_flat::CuArray{Float32,1}, plane::CuArray{ComplexF32,1},
                                fp::BccFFTPlan, ::Val{INV}) where {INV}
    N = fp.N
    if N == 16
        @cuda threads=128 blocks=16 _bcc_fft_xy_kernel!(grid_flat, plane, fp.roots, Val(1), Val(16), Val(128), Val(1), Val(INV))
    elseif N == 24
        @cuda threads=192 blocks=24 _bcc_fft_xy_kernel!(grid_flat, plane, fp.roots, Val(3), Val(8), Val(192), Val(1), Val(INV))
    elseif N == 32
        @cuda threads=512 blocks=32 _bcc_fft_xy_kernel!(grid_flat, plane, fp.roots, Val(1), Val(32), Val(512), Val(1), Val(INV))
    elseif N == 40
        @cuda threads=320 blocks=40 _bcc_fft_xy_kernel!(grid_flat, plane, fp.roots, Val(5), Val(8), Val(320), Val(1), Val(INV))
    elseif N == 48
        @cuda threads=384 blocks=96 _bcc_fft_xy_kernel!(grid_flat, plane, fp.roots, Val(3), Val(16), Val(384), Val(2), Val(INV))
    else
        throw(ArgumentError("Unsupported custom BCC FFT size $(N)."))
    end
    return nothing
end

function _launch_bcc_custom_z!(plane::CuArray{ComplexF32,1}, green::CuArray{NTuple{2,Float32},1},
                               acc, fp::BccFFTPlan, ::Val{ENERGY}, ::Val{WRITE_PLANE}) where {ENERGY,WRITE_PLANE}
    N = fp.N; nt = length(fp.tasks)
    if N == 16
        @cuda threads=64  blocks=nt _bcc_fft_z_green_kernel!(plane, green, fp.roots, fp.tasks, acc, Val(1), Val(16), Val(4), Val(ENERGY), Val(WRITE_PLANE))
    elseif N == 24
        @cuda threads=64  blocks=nt _bcc_fft_z_green_kernel!(plane, green, fp.roots, fp.tasks, acc, Val(3), Val(8), Val(8), Val(ENERGY), Val(WRITE_PLANE))
    elseif N == 32
        @cuda threads=128 blocks=nt _bcc_fft_z_green_kernel!(plane, green, fp.roots, fp.tasks, acc, Val(1), Val(32), Val(4), Val(ENERGY), Val(WRITE_PLANE))
    elseif N == 40
        @cuda threads=64  blocks=nt _bcc_fft_z_green_kernel!(plane, green, fp.roots, fp.tasks, acc, Val(5), Val(8), Val(8), Val(ENERGY), Val(WRITE_PLANE))
    elseif N == 48
        @cuda threads=256 blocks=nt _bcc_fft_z_green_kernel!(plane, green, fp.roots, fp.tasks, acc, Val(3), Val(16), Val(16), Val(ENERGY), Val(WRITE_PLANE))
    else
        throw(ArgumentError("Unsupported custom BCC FFT size $(N)."))
    end
    return nothing
end

function _launch_bcc_custom_convolve!(grid_flat::CuArray{Float32,1}, plane::CuArray{ComplexF32,1},
                                      green::CuArray{NTuple{2,Float32},1}, fp::BccFFTPlan;
                                      acc=nothing, compute_energy::Bool=false)
    _launch_bcc_custom_xy!(grid_flat, plane, fp, Val(false))
    compute_energy && fill!(acc, 0.0)
    _launch_bcc_custom_z!(plane, green, compute_energy ? acc : nothing, fp, Val(compute_energy), Val(true))
    _launch_bcc_custom_xy!(grid_flat, plane, fp, Val(true))
    return nothing
end

# Split MCOutOfPlace helpers for custom Float32 BCC FFT (zero live workspace mutation!).
function _bcc_fft_fwd_xy!(ws::BccMeshWorkspace{Float32};
                          grid_flat::CuArray{Float32,1}=ws.grid_flat,
                          plane::CuArray{ComplexF32,1}=ws.spec_z_flat)
    fp = ws.fft_plan
    fp === nothing && throw(ArgumentError("_bcc_fft_fwd_xy! requires custom BccFFTPlan."))
    _launch_bcc_custom_xy!(grid_flat, plane, fp, Val(false))
    return nothing
end

function _bcc_fft_z_energy!(ws::BccMeshWorkspace{Float32},
                            green_packed::CuArray{NTuple{2,Float32},1},
                            acc::CuArray{Float64,1};
                            plane::CuArray{ComplexF32,1}=ws.spec_z_flat)
    fp = ws.fft_plan
    fp === nothing && throw(ArgumentError("_bcc_fft_z_energy! requires custom BccFFTPlan."))
    fill!(acc, 0.0)
    _launch_bcc_custom_z!(plane, green_packed, acc, fp, Val(true), Val(false))
    return nothing
end

function _bcc_fft_bwd_from_spec!(ws::BccMeshWorkspace{Float32},
                                 green_packed::CuArray{NTuple{2,Float32},1};
                                 grid_flat::CuArray{Float32,1}=ws.grid_flat,
                                 plane::CuArray{ComplexF32,1}=ws.spec_z_flat)
    fp = ws.fft_plan
    fp === nothing && throw(ArgumentError("_bcc_fft_bwd_from_spec! requires custom BccFFTPlan."))
    _launch_bcc_custom_z!(plane, green_packed, nothing, fp, Val(false), Val(true))
    _launch_bcc_custom_xy!(grid_flat, plane, fp, Val(true))
    return nothing
end

"""
    bcc_fft_convolve!(ws::BccMeshWorkspace, compute_energy::Bool;
                      virial=compute_energy, green_packed=ws.green_packed, acc=ws.acc)

Packed two-coset 3D BCC convolution: custom warp-shuffle/mixed-radix GPU FFT for
force-only and energy-only (`virial=false`) `Float32` on `N ∈ {16, 24, 32, 40, 48}`,
CUFFT complex-3D fallback for virials, `Float64`, and general meshes.
"""
function bcc_fft_convolve!(ws::BccMeshWorkspace{T}, compute_energy::Bool;
                           virial::Bool=compute_energy,
                           green_packed=ws.green_packed,
                           acc=ws.acc) where {T}
    if !(compute_energy && virial) && ws.fft_plan !== nothing && T === Float32
        _launch_bcc_custom_convolve!(ws.grid_flat, ws.spec_z_flat, green_packed, ws.fft_plan; acc, compute_energy)
        return nothing
    end
    N1, N2, N3 = Int32.(ws.mesh); n3 = N1 * N2 * N3
    thr = 256; blk = cld(Int(n3), thr)
    @cuda threads=thr blocks=blk _bcc_pack_z_kernel!(ws.spec_z_flat, ws.grid_flat, n3)
    @static isdefined(CUDA.CUFFT, :execute!) ? CUDA.CUFFT.execute!(ws.cufft_fwd, ws.spec_z, ws.spec_z) : CUDA.CUFFT.unsafe_execute!(ws.cufft_fwd, ws.spec_z, ws.spec_z)
    compute_energy && fill!(acc, 0.0)
    @cuda threads=thr blocks=blk _bcc_cufft_blend_kernel!(
        ws.spec_z_flat, ws.green_nat, ws.G_plus, ws.G_minus, ws.Vc_plus, ws.Vc_minus,
        ws.ph1, ws.ph2, ws.ph3, acc, N1, N2, N3, Val(compute_energy), Val(virial))
    @static isdefined(CUDA.CUFFT, :execute!) ? CUDA.CUFFT.execute!(ws.cufft_bwd, ws.spec_z, ws.spec_z) : CUDA.CUFFT.unsafe_execute!(ws.cufft_bwd, ws.spec_z, ws.spec_z)
    @cuda threads=thr blocks=blk _bcc_unpack_z_kernel!(ws.grid_flat, ws.spec_z_flat, n3)
    return nothing
end
