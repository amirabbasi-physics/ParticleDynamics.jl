# ==============================================================================
#   Compile-time FFT Radix Butterflies {2..10} & Stockham Load/Store Primitives
# ==============================================================================

@inline _rot_i(z::Complex{T}) where {T} = Complex{T}(-imag(z), real(z))
@inline _rot_isign(z::Complex{T}, ::Val{-1}) where {T} = Complex{T}(imag(z), -real(z))
@inline _rot_isign(z::Complex{T}, ::Val{1}) where {T} = Complex{T}(-imag(z), real(z))

@inline function _butterfly2(a0::Complex{T}, a1::Complex{T}) where {T}
    return (a0 + a1, a0 - a1)
end

@inline function _butterfly3(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a2
    d1 = a1 - a2
    y0 = a0 + t1
    r1 = a0 - T(0.5) * t1
    s3 = T(SIGN * 0.86602540378443864676)
    i1 = _rot_i(s3 * d1)
    return (y0, r1 + i1, r1 - i1)
end

@inline function _butterfly4(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    p0 = a0 + a2; p1 = a0 - a2
    q0 = a1 + a3; q1 = _rot_isign(a1 - a3, Val(SIGN))
    return (p0 + q0, p1 + q1, p0 - q0, p1 - q1)
end

@inline function _butterfly5(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T}, a4::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a4; t2 = a2 + a3
    d1 = a1 - a4; d2 = a2 - a3
    y0 = a0 + t1 + t2
    c1 = T(0.30901699437494742410)
    c2 = T(-0.80901699437494742410)
    s1 = T(SIGN * 0.95105651629515357212)
    s2 = T(SIGN * 0.58778525229247312917)
    r1 = a0 + c1 * t1 + c2 * t2
    r2 = a0 + c2 * t1 + c1 * t2
    i1 = _rot_i(s1 * d1 + s2 * d2)
    i2 = _rot_i(s2 * d1 - s1 * d2)
    return (y0, r1 + i1, r2 + i2, r2 - i2, r1 - i1)
end

@inline function _butterfly6(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                             a3::Complex{T}, a4::Complex{T}, a5::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2 = _butterfly3(a0, a2, a4, Val(SIGN))
    o0, o1, o2 = _butterfly3(a1, a3, a5, Val(SIGN))
    s3 = T(SIGN * 0.86602540378443864676)
    u1 = o1 * Complex{T}(T(0.5), s3)
    u2 = o2 * Complex{T}(T(-0.5), s3)
    return (e0 + o0, e1 + u1, e2 + u2, e0 - o0, e1 - u1, e2 - u2)
end

@inline function _butterfly7(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T},
                             a4::Complex{T}, a5::Complex{T}, a6::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a6; t2 = a2 + a5; t3 = a3 + a4
    d1 = a1 - a6; d2 = a2 - a5; d3 = a3 - a4
    y0 = a0 + t1 + t2 + t3
    c1 = T(0.62348980185873353053)
    c2 = T(-0.22252093395631440429)
    c3 = T(-0.90096886790241912624)
    s1 = T(SIGN * 0.78183148246802980871)
    s2 = T(SIGN * 0.97492791218182360702)
    s3 = T(SIGN * 0.43388373911755812048)
    r1 = a0 + c1 * t1 + c2 * t2 + c3 * t3
    r2 = a0 + c2 * t1 + c3 * t2 + c1 * t3
    r3 = a0 + c3 * t1 + c1 * t2 + c2 * t3
    i1 = _rot_i(s1 * d1 + s2 * d2 + s3 * d3)
    i2 = _rot_i(s2 * d1 - s3 * d2 - s1 * d3)
    i3 = _rot_i(s3 * d1 - s1 * d2 + s2 * d3)
    return (y0, r1 + i1, r2 + i2, r3 + i3, r3 - i3, r2 - i2, r1 - i1)
end

@inline function _butterfly8(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T},
                             a4::Complex{T}, a5::Complex{T}, a6::Complex{T}, a7::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2, e3 = _butterfly4(a0, a2, a4, a6, Val(SIGN))
    o0, o1, o2, o3 = _butterfly4(a1, a3, a5, a7, Val(SIGN))
    h = T(0.70710678118654752440)
    hs = T(SIGN * 0.70710678118654752440)
    u1 = o1 * Complex{T}(h, hs)
    u2 = _rot_isign(o2, Val(SIGN))
    u3 = o3 * Complex{T}(-h, hs)
    return (e0 + o0, e1 + u1, e2 + u2, e3 + u3, e0 - o0, e1 - u1, e2 - u2, e3 - u3)
end

@inline function _butterfly9(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                             a3::Complex{T}, a4::Complex{T}, a5::Complex{T},
                             a6::Complex{T}, a7::Complex{T}, a8::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    u0, u1, u2 = _butterfly3(a0, a3, a6, Val(SIGN))
    v0, v1, v2 = _butterfly3(a1, a4, a7, Val(SIGN))
    w0, w1, w2 = _butterfly3(a2, a5, a8, Val(SIGN))
    w9_1 = Complex{T}(T(0.76604444311897803520), T(SIGN * 0.64278760968653932632))
    w9_2 = Complex{T}(T(0.17364817766693034885), T(SIGN * 0.98480775301220805937))
    w9_4 = Complex{T}(T(-0.93969262078590838405), T(SIGN * 0.34202014332566873304))
    y0, y3, y6 = _butterfly3(u0, v0, w0, Val(SIGN))
    y1, y4, y7 = _butterfly3(u1, v1 * w9_1, w1 * w9_2, Val(SIGN))
    y2, y5, y8 = _butterfly3(u2, v2 * w9_2, w2 * w9_4, Val(SIGN))
    return (y0, y1, y2, y3, y4, y5, y6, y7, y8)
end

@inline function _butterfly10(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                              a3::Complex{T}, a4::Complex{T}, a5::Complex{T},
                              a6::Complex{T}, a7::Complex{T}, a8::Complex{T},
                              a9::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2, e3, e4 = _butterfly5(a0, a2, a4, a6, a8, Val(SIGN))
    o0, o1, o2, o3, o4 = _butterfly5(a1, a3, a5, a7, a9, Val(SIGN))
    c1 = T(0.80901699437494742410); s1 = T(SIGN * 0.58778525229247312917)
    c2 = T(0.30901699437494742410); s2 = T(SIGN * 0.95105651629515357212)
    u1 = o1 * Complex{T}(c1, s1)
    u2 = o2 * Complex{T}(c2, s2)
    u3 = o3 * Complex{T}(-c2, s2)
    u4 = o4 * Complex{T}(-c1, s1)
    return (e0 + o0, e1 + u1, e2 + u2, e3 + u3, e4 + u4,
            e0 - o0, e1 - u1, e2 - u2, e3 - u3, e4 - u4)
end

@inline _tw_load(tw, idx::Int32, ::Val{-1}) = @inbounds tw[idx]
@inline _tw_load(tw, idx::Int32, ::Val{1}) = @inbounds conj(tw[idx])

@inline _apply_tw(a::Complex{T}, tw, idx::Int32, ::Val{1}, ::Val{SIGN}) where {T,SIGN} = a
@inline _apply_tw(a::Complex{T}, tw, idx::Int32, ::Val{M}, ::Val{SIGN}) where {T,M,SIGN} =
    a * _tw_load(tw, idx, Val(SIGN))

# Compile-time tuple-dispatched butterfly evaluators & load/store helpers (radices 2..10, 0 B spill).
@generated function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw,
                             ::Val{R}, ::Val{M}, ::Val{SIGN}) where {R,M,SIGN}
    exs = Expr[:(a0 = src[in0])]
    syms = Symbol[:a0]
    for k in 1:(R - 1)
        sym = Symbol(:a, k)
        push!(syms, sym)
        in_expr = k == 1 ? :(in0 + istep) : :(in0 + Int32($k) * istep)
        tw_expr = k == 1 ? :(jq + Int32(1)) : :(Int32($k) * jq + Int32(1))
        push!(exs, :($sym = _apply_tw(src[$in_expr], tw, $tw_expr, Val($M), Val($SIGN))))
    end
    bf_call = R == 2 ? :(_butterfly2($(syms...))) :
              Expr(:call, Symbol(:_butterfly, R), syms..., :(Val($SIGN)))
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(exs...); return $bf_call end))
end

@generated function _store_tuple!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}}) where {R,T}
    ex = Expr(:block, Expr(:meta, :inline))
    for r in 0:(R - 1)
        idx = r == 0 ? :out0 : (r == 1 ? :(out0 + ostep) : :(out0 + Int32($r) * ostep))
        push!(ex.args, :(@inbounds dst[$idx] = y[$(r + 1)]))
    end
    push!(ex.args, :(return nothing))
    return ex
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{R}, ::Val{M}, ::Val{SIGN}) where {R,M,SIGN}
    y = _bf_eval(src, in0, istep, jq, tw, Val(R), Val(M), Val(SIGN))
    _store_tuple!(dst, out0, m32, y)
    return nothing
end

@generated function _butterfly_tuple(a::NTuple{R,Complex{T}}, ::Val{SIGN}) where {R,T,SIGN}
    args = [:(a[$k]) for k in 1:R]
    bf_call = R == 2 ? :(_butterfly2($(args...))) :
              Expr(:call, Symbol(:_butterfly, R), args..., :(Val($SIGN)))
    return Expr(:block, Expr(:meta, :inline), :(return $bf_call))
end

@generated function _bf_eval_realpair(grid, p0::Int32, pstep::Int32, ::Val{R}, ::Val{SIGN}) where {R,SIGN}
    args = Expr[]
    for k in 0:(R - 1)
        p = k == 0 ? :p0 : :(p0 + Int32($k) * pstep)
        push!(args, :(Complex(grid[$p], grid[$p + Int32(1)])))
    end
    bf_call = R == 2 ? :(_butterfly2($(args...))) :
              Expr(:call, Symbol(:_butterfly, R), args..., :(Val($SIGN)))
    return Expr(:block, Expr(:meta, :inline), :(@inbounds return $bf_call))
end

@generated function _bf_store_realpair!(grid, p0::Int32, pstep::Int32, vals::NTuple{R,Complex{T}}) where {R,T}
    exs = Expr[]
    for k in 1:R
        p = k == 1 ? :p0 : :(p0 + Int32($(k - 1)) * pstep)
        push!(exs, :(v = vals[$k]), :(grid[$p] = real(v)), :(grid[$p + Int32(1)] = imag(v)))
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(exs...) end), :(return nothing))
end

@generated function _bf_eval_odd2row(grid, p0::Int32, p1::Int32,
                                     has_y1::Bool, pstep::Int32, ::Val{R}, ::Val{SIGN}) where {R,SIGN}
    T = eltype(grid)
    args = Expr[]
    for k in 0:(R - 1)
        off = k == 0 ? :(Int32(0)) : :(Int32($k) * pstep)
        push!(args, :(Complex{$T}(grid[p0 + $off], has_y1 ? grid[p1 + $off] : zero($T))))
    end
    bf_call = R == 2 ? :(_butterfly2($(args...))) :
              Expr(:call, Symbol(:_butterfly, R), args..., :(Val($SIGN)))
    return Expr(:block, Expr(:meta, :inline), :(@inbounds return $bf_call))
end

@generated function _bf_store_odd2row!(grid, p0::Int32, p1::Int32,
                                       has_y1::Bool, vals::NTuple{R,Complex{T}}) where {R,T}
    exs = Expr[]
    for k in 1:R
        off = k == 1 ? :(Int32(0)) : :(Int32($(k - 1)))
        push!(exs, :(v = vals[$k]), :(grid[p0 + $off] = real(v)),
              :(has_y1 && (grid[p1 + $off] = imag(v))))
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(exs...) end), :(return nothing))
end

@generated _val_k3(::Val{FZ}) where {FZ} = :(Val($(prod(FZ))))
@generated _is_even_len(::Val{F}) where {F} = :(Val($(iseven(length(F)))))
@generated _reverse_val(::Val{F}) where {F} = :(Val($(reverse(F))))
