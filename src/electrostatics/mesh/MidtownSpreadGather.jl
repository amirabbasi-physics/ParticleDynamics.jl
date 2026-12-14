# ==============================================================================
#   Midtown CubeS (32 / 56 / 88) Zero-Spill GPU SMEM Spread & Gather Kernels
# ==============================================================================
# Register-resident Tucker contractions (zero LUT loads, zero `.local` spills):
#   - `midtown_spread!`: 64-thread TPA1 SMEM (`Int32` DR guard, `posq`/`s6_slot`, `:mixed`).
#   - `midtown_gather!` / `midtown_gather_ik!`: AD & IK SMEM (`cp.async` 8B, `fc_out`, `:mixed`).
#   - `midtown_dual_spread!` / `midtown_dual_gather!`: co-gridded `(q, s6)` LJPME sequential SMEM.
# --- 1. Cell Coordinates, Indexers & Compile-Time Unrolled Horner Helpers ---
@inline function _mt_cell_coord(::AbstractMidtownCubeSStencil{N,T}, x::Tr, inv_L_r::Tr, K::Int32) where {N,T,Tr}
    P_half_m1 = N == 88 ? Int32(2) : Int32(1)
    fr = x * inv_L_r; fr -= floor(fr); u = T(fr * Tr(K)); u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T); fl = floor(u)
    return _wrap_node(unsafe_trunc(Int32, fl) - P_half_m1, K), (u - fl) - T(0.5)
end
@inline _grid_cell_p4(s::AbstractMidtownCubeSStencil{N,T}, x::T, inv_L::T, K::Int32) where {N,T} = _mt_cell_coord(s, x, inv_L, K)
struct _MTSmemIdx; base0::Int32; nx::Int32; nxy::Int32; end
struct _MTGlobIdx; b1::Int32; b2::Int32; b3::Int32; K1::Int32; K2::Int32; K3::Int32; k1k2::Int32; end
@inline _mt_lin(g::_MTSmemIdx, ix::Int32, iy::Int32, iz::Int32) = g.base0 + ix + g.nx * iy + g.nxy * iz
@inline _mt_lin(g::_MTGlobIdx, ix::Int32, iy::Int32, iz::Int32) = _wrap_node(g.b1 + ix, g.K1) + g.K1 * _wrap_node(g.b2 + iy, g.K2) + g.k1k2 * _wrap_node(g.b3 + iz, g.K3) + Int32(1)
@inline function _mt_store_node!(dest, l::Int32, val::T, ::Val{MODE}) where {T,MODE}
    MODE === :i32 ? (Definitions.@red dest[l] += _f32_to_i32_rn(Float32(val))) : MODE === :gpu ? (Definitions.@red dest[l] += val) : (@inbounds dest[l] += val); return nothing
end
@generated function _mt_horner_val(c::NTuple{M,T}, s::T, ::Val{OFF}, ::Val{D}) where {M,T,OFF,D}
    ex = Expr(:block, Expr(:meta, :inline), :(v = c[$(OFF + D + 1)])); for k in D:-1:1; push!(ex.args, :(v = muladd(v, s, c[$(OFF + k)]))); end; push!(ex.args, :(return v)); return ex
end
@generated function _mt_horner_both(c::NTuple{M,T}, s::T, ::Val{OFF}, ::Val{D}) where {M,T,OFF,D}
    ex = Expr(:block, Expr(:meta, :inline), :(v = c[$(OFF + D + 1)]), :(d = zero(T)))
    for k in D:-1:1; push!(ex.args, :(d = muladd(d, s, v)), :(v = muladd(v, s, c[$(OFF + k)]))); end; push!(ex.args, :(return v, d)); return ex
end
@generated _mt_eval_b1_val(b1::NTuple{M,T}, s::T, ::Val{N1}, ::Val{D}) where {M,T,N1,D} =
    Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, [:(_mt_horner_val(b1, s, Val($((f - 1) * (D + 1))), Val($D))) for f in 1:N1]...))))
@generated function _mt_eval_b1_both(b1::NTuple{M,T}, s::T, sgn::T, ::Val{N1}, ::Val{D}) where {M,T,N1,D}
    ex = Expr(:block, Expr(:meta, :inline)); vs = Symbol[]; ds = Symbol[]
    for f in 1:N1; v, d = Symbol(:v, f), Symbol(:d, f); push!(vs, v); push!(ds, d); push!(ex.args, :(($v, $d) = _mt_horner_both(b1, s, Val($((f - 1) * (D + 1))), Val($D))), :($d = sgn * $d)); end
    push!(ex.args, :(return $(Expr(:tuple, vs...)), $(Expr(:tuple, ds...)))); return ex
end
@generated function _mt_eval_a2_val(a2::NTuple{M,T}, s::T, outer::Bool, ::Val{N2}, ::Val{D}) where {M,T,N2,D}
    ex = Expr(:block, Expr(:meta, :inline)); vs = Symbol[]
    for f in 1:N2
        o1 = (f - 1) * 2 * (D + 1); o2 = o1 + D + 1; v = Symbol(:v, f); push!(vs, v); push!(ex.args, :($v = ifelse(outer, a2[$(o2 + D + 1)], a2[$(o1 + D + 1)])))
        for k in D:-1:1; push!(ex.args, :($v = muladd($v, s, ifelse(outer, a2[$(o2 + k)], a2[$(o1 + k)])))); end
    end
    push!(ex.args, :(return $(Expr(:tuple, vs...)))); return ex
end
@generated function _mt_eval_a2_both(a2::NTuple{M,T}, s::T, outer::Bool, sgn::T, ::Val{N2}, ::Val{D}) where {M,T,N2,D}
    ex = Expr(:block, Expr(:meta, :inline)); vs = Symbol[]; ds = Symbol[]
    for f in 1:N2
        o1 = (f - 1) * 2 * (D + 1); o2 = o1 + D + 1; v = Symbol(:v, f); d = Symbol(:d, f); push!(vs, v); push!(ds, d)
        push!(ex.args, :($v = ifelse(outer, a2[$(o2 + D + 1)], a2[$(o1 + D + 1)])), :($d = zero(T)))
        for k in D:-1:1; push!(ex.args, :($d = muladd($d, s, $v)), :($v = muladd($v, s, ifelse(outer, a2[$(o2 + k)], a2[$(o1 + k)])))); end
        push!(ex.args, :($d = sgn * $d))
    end
    push!(ex.args, :(return $(Expr(:tuple, vs...)), $(Expr(:tuple, ds...)))); return ex
end
@inline _mt_sel_tup(c::Bool, a::NTuple{K,T}, b::NTuple{K,T}) where {K,T} = ntuple(j -> ifelse(c, a[j], b[j]), Val(K))
@generated _mt_zeros(::Val{K}, ::Type{T}) where {K,T} = Expr(:block, Expr(:meta, :inline), :(return $(Expr(:tuple, [:(zero(T)) for _ in 1:K]...))))
@generated function _mt_dot(a::NTuple{K,T}, b::NTuple{K,T}) where {K,T}
    ex = Expr(:block, Expr(:meta, :inline), :(acc = a[1] * b[1])); for i in 2:K; push!(ex.args, :(acc = muladd(a[$i], b[$i], acc))); end; push!(ex.args, :(return acc)); return ex
end
# --- 2. Exact 32-Node Register-Resident Contractions (Spread, Val-Dot & AD Gather) ---
function _gen_mt32_val_ast(N1::Int, D::Int, mode::Symbol)
    np = D + 1; ex = Expr(:block, Expr(:meta, :inline), :(sxm = T(0.5) + tx), :(sxp = T(0.5) - tx), :(sym = T(0.5) + ty), :(syp = T(0.5) - ty), :(szm = T(0.5) + tz), :(szp = T(0.5) - tz))
    for ax in (:x, :y, :z), (hf, sv) in ((:m, Symbol(:s, ax, :m)), (:p, Symbol(:s, ax, :p))); push!(ex.args, :($(Symbol(:b, ax, hf)) = _mt_eval_b1_val(st.b1, $sv, Val($N1), Val($D)))); end
    for k in 0:1, j in 0:1, i in 0:1; push!(ex.args, :($(Symbol(:c, i, j, k)) = zero(T))); end
    mode === :dot && push!(ex.args, :(acc = zero(T)))
    emit(w, ix, iy, iz) = mode === :dot ? :(acc = muladd($w, (@inbounds buf[_mt_lin(idxr, Int32($ix), Int32($iy), Int32($iz))]), acc)) : :(_mt_store_node!(buf, _mt_lin(idxr, Int32($ix), Int32($iy), Int32($iz)), q_s * $w, Val($(QuoteNode(mode)))))
    for (a1, a2, a3, rx, ry, rz) in ((:x, :y, :z, (0, 3), (1, 2), (1, 2)), (:y, :x, :z, (1, 2), (0, 3), (1, 2)), (:z, :x, :y, (1, 2), (1, 2), (0, 3)))
        for w in 0:1, v in 0:1, u in 0:1; push!(ex.args, :($(Symbol(:k, a1, u, v, w)) = zero(T))); end
        b2m, b2p, b3m, b3p = Symbol(:b, a2, :m), Symbol(:b, a2, :p), Symbol(:b, a3, :m), Symbol(:b, a3, :p); s1m, s1p = Symbol(:s, a1, :m), Symbol(:s, a1, :p); p = 0
        for j in 1:N1, k in j:N1
            p += 1; o1 = (p - 1) * 2 * np; o2 = o1 + np
            push!(ex.args, :(a0 = _mt_horner_val(st.af, $s1m, Val($o2), Val($D))), :(a1v = _mt_horner_val(st.af, $s1m, Val($o1), Val($D))),
                           :(a2v = _mt_horner_val(st.af, $s1p, Val($o1), Val($D))), :(a3v = _mt_horner_val(st.af, $s1p, Val($o2), Val($D))))
            for (u, bu) in ((0, b2m), (1, b2p)), (v, bv) in ((0, b3m), (1, b3p))
                bp = j == k ? :($bu[$j] * $bv[$j]) : :(muladd($bu[$j], $bv[$k], $bu[$k] * $bv[$j]))
                k0 = a1 === :x ? Symbol(:kx, 0, u, v) : (a1 === :y ? Symbol(:ky, u, 0, v) : Symbol(:kz, u, v, 0)); k1 = a1 === :x ? Symbol(:kx, 1, u, v) : (a1 === :y ? Symbol(:ky, u, 1, v) : Symbol(:kz, u, v, 1))
                c0 = a1 === :x ? Symbol(:c, 0, u, v) : (a1 === :y ? Symbol(:c, u, 0, v) : Symbol(:c, u, v, 0)); c1 = a1 === :x ? Symbol(:c, 1, u, v) : (a1 === :y ? Symbol(:c, u, 1, v) : Symbol(:c, u, v, 1))
                push!(ex.args, :(bpv = $bp), :($k0 = muladd(a0, bpv, $k0)), :($k1 = muladd(a3v, bpv, $k1)), :($c0 = muladd(a1v, bpv, $c0)), :($c1 = muladd(a2v, bpv, $c1)))
            end
        end
        for iz in 0:1, iy in 0:1, ix in 0:1; push!(ex.args, emit(Symbol(:k, a1, ix, iy, iz), rx[ix + 1], ry[iy + 1], rz[iz + 1])); end
    end
    for iz in 0:1, iy in 0:1, ix in 0:1; push!(ex.args, emit(Symbol(:c, ix, iy, iz), ix + 1, iy + 1, iz + 1)); end
    push!(ex.args, mode === :dot ? :(return acc) : :(return nothing)); return ex
end
@generated _mt_spread_nodes!(buf, idxr, st::MidtownCubeS32Stencil{T,N1,D}, tx::T, ty::T, tz::T, q_s::T, ::Val{MODE}) where {T,N1,D,MODE} = _gen_mt32_val_ast(N1, D, MODE)
@generated _mt_val_dot(buf, idxr, st::MidtownCubeS32Stencil{T,N1,D}, tx::T, ty::T, tz::T) where {T,N1,D} = _gen_mt32_val_ast(N1, D, :dot)
function _gen_mt32_ad_ast(N1::Int, D::Int, energy::Bool)
    np = D + 1; ex = Expr(:block, Expr(:meta, :inline), :(sxm = T(0.5) + tx), :(sxp = T(0.5) - tx), :(sym = T(0.5) + ty), :(syp = T(0.5) - ty), :(szm = T(0.5) + tz), :(szp = T(0.5) - tz), :(phi = zero(T)), :(gx = zero(T)), :(gy = zero(T)), :(gz = zero(T)))
    for ax in (:x, :y, :z), (hf, sv, sgn) in ((:m, Symbol(:s, ax, :m), :(one(T))), (:p, Symbol(:s, ax, :p), :(-one(T)))); push!(ex.args, :(($(Symbol(:b, ax, hf)), $(Symbol(:db, ax, hf))) = _mt_eval_b1_both(st.b1, $sv, $sgn, Val($N1), Val($D)))); end
    for iz in 0:1, iy in 0:1, ix in 0:1; push!(ex.args, :($(Symbol(:v, ix, iy, iz)) = @inbounds src[_mt_lin(idxr, Int32($(ix + 1)), Int32($(iy + 1)), Int32($(iz + 1)))])); end
    for (a1, a2, a3, g1, g2, g3, rx, ry, rz) in ((:x, :y, :z, :gx, :gy, :gz, (0, 3), (1, 2), (1, 2)), (:y, :x, :z, :gy, :gx, :gz, (1, 2), (0, 3), (1, 2)), (:z, :x, :y, :gz, :gx, :gy, (1, 2), (1, 2), (0, 3)))
        for iz in 0:1, iy in 0:1, ix in 0:1; push!(ex.args, :($(Symbol(:u, ix, iy, iz)) = @inbounds src[_mt_lin(idxr, Int32($(rx[ix + 1])), Int32($(ry[iy + 1])), Int32($(rz[iz + 1])))])); end
        s1m, s1p = Symbol(:s, a1, :m), Symbol(:s, a1, :p); b2m, b2p, db2m, db2p = Symbol(:b, a2, :m), Symbol(:b, a2, :p), Symbol(:db, a2, :m), Symbol(:db, a2, :p); b3m, b3p, db3m, db3p = Symbol(:b, a3, :m), Symbol(:b, a3, :p), Symbol(:db, a3, :m), Symbol(:db, a3, :p); p = 0
        for j in 1:N1, k in j:N1
            p += 1; o1 = (p - 1) * 2 * np; o2 = o1 + np
            push!(ex.args, :((a0, da0) = _mt_horner_both(st.af, $s1m, Val($o2), Val($D))), :((a1v, da1) = _mt_horner_both(st.af, $s1m, Val($o1), Val($D))),
                           :((a2v, da2) = _mt_horner_both(st.af, $s1p, Val($o1), Val($D))), :(da2 = -da2), :((a3v, da3) = _mt_horner_both(st.af, $s1p, Val($o2), Val($D))), :(da3 = -da3))
            for (u, bu, dbu) in ((0, b2m, db2m), (1, b2p, db2p)), (v, bv, dbv) in ((0, b3m, db3m), (1, b3p, db3p))
                u0 = a1 === :x ? Symbol(:u, 0, u, v) : (a1 === :y ? Symbol(:u, u, 0, v) : Symbol(:u, u, v, 0)); u1 = a1 === :x ? Symbol(:u, 1, u, v) : (a1 === :y ? Symbol(:u, u, 1, v) : Symbol(:u, u, v, 1))
                v0 = a1 === :x ? Symbol(:v, 0, u, v) : (a1 === :y ? Symbol(:v, u, 0, v) : Symbol(:v, u, v, 0)); v1 = a1 === :x ? Symbol(:v, 1, u, v) : (a1 === :y ? Symbol(:v, u, 1, v) : Symbol(:v, u, v, 1))
                bp = j == k ? :($bu[$j] * $bv[$j]) : :(muladd($bu[$j], $bv[$k], $bu[$k] * $bv[$j])); db2 = j == k ? :($dbu[$j] * $bv[$j]) : :(muladd($dbu[$j], $bv[$k], $dbu[$k] * $bv[$j])); db3 = j == k ? :($bu[$j] * $dbv[$j]) : :(muladd($bu[$j], $dbv[$k], $bu[$k] * $dbv[$j]))
                push!(ex.args, :(f0 = muladd(a0, $u0, muladd(a1v, $v0, muladd(a2v, $v1, a3v * $u1)))), :(f1 = muladd(da0, $u0, muladd(da1, $v0, muladd(da2, $v1, da3 * $u1)))),
                               :(bpv = $bp), :($g1 = muladd(f1, bpv, $g1)), :($g2 = muladd(f0, $db2, $g2)), :($g3 = muladd(f0, $db3, $g3)))
                energy && push!(ex.args, :(phi = muladd(f0, bpv, phi)))
            end
        end
    end
    push!(ex.args, :(return phi, gx, gy, gz)); return ex
end
@generated _mt_gather_ad_nodes(src, idxr, st::MidtownCubeS32Stencil{T,N1,D}, tx::T, ty::T, tz::T, ::Val{ENERGY}) where {T,N1,D,ENERGY} = _gen_mt32_ad_ast(N1, D, ENERGY)

# --- 3. Exact 56-Node Streaming Contractions (8 Corners Skipped) ---

@generated function _mt_56_mv(m56::NTuple{MP,T}, v::NTuple{N2,T}, ::Val{K}, ::Val{N2}) where {MP,T,K,N2}
    bm = (K - 1) * N2 * N2; ex = Expr(:block, Expr(:meta, :inline)); os = Symbol[]
    for i in 1:N2
        s = Symbol(:o, i); push!(os, s); push!(ex.args, :($s = m56[$(bm + i)] * v[1]))
        for j in 2:N2; push!(ex.args, :($s = muladd(m56[$(bm + (j - 1) * N2 + i)], v[$j], $s))); end
    end
    push!(ex.args, :(return $(Expr(:tuple, os...)))); return ex
end
@generated function _mt_56_row_val(m56::NTuple{MP,T}, bz::NTuple{N1,T}, by::NTuple{N1,T}, az::NTuple{N2,T}, ay::NTuple{N2,T}, ::Val{N1}, ::Val{N2}) where {MP,T,N1,N2}
    ex = Expr(:block, Expr(:meta, :inline)); gs = [Symbol(:g, i) for i in 1:N2]; ss = [Symbol(:s, k) for k in 1:N1]
    for g in gs; push!(ex.args, :($g = zero(T))); end
    for k in 1:N1
        push!(ex.args, :(py = _mt_56_mv(m56, ay, Val($k), Val($N2))), :(pz = _mt_56_mv(m56, az, Val($k), Val($N2))), :($(ss[k]) = _mt_dot(ay, pz)), :(bzk = bz[$k]), :(byk = by[$k]))
        for i in 1:N2; push!(ex.args, :($(gs[i]) = muladd(bzk, py[$i], muladd(byk, pz[$i], $(gs[i]))))); end
    end
    push!(ex.args, :(return $(Expr(:tuple, gs...)), $(Expr(:tuple, ss...)))); return ex
end
@inline function _mt_56_val_engine(buf, idxr, st::MidtownCubeS56Stencil{T,N1,N2,D}, tx::T, ty::T, tz::T, q_s::T, ::Val{MODE}) where {T,N1,N2,D,MODE}
    sxm = T(0.5) + tx; sxp = T(0.5) - tx
    ax0 = _mt_eval_a2_val(st.a2, sxm, true, Val(N2), Val(D)); ax1 = _mt_eval_a2_val(st.a2, sxm, false, Val(N2), Val(D))
    ax2 = _mt_eval_a2_val(st.a2, sxp, false, Val(N2), Val(D)); ax3 = _mt_eval_a2_val(st.a2, sxp, true, Val(N2), Val(D))
    bx1 = _mt_eval_b1_val(st.b1, sxm, Val(N1), Val(D)); bx2 = _mt_eval_b1_val(st.b1, sxp, Val(N1), Val(D)); acc = zero(T)
    for iz in Int32(0):Int32(3)
        oz = (iz == Int32(0)) | (iz == Int32(3)); sz = ifelse(iz >= Int32(2), T(0.5) - tz, T(0.5) + tz)
        az = _mt_eval_a2_val(st.a2, sz, oz, Val(N2), Val(D)); bz = oz ? _mt_zeros(Val(N1), T) : _mt_eval_b1_val(st.b1, sz, Val(N1), Val(D))
        for iy in Int32(0):Int32(3)
            oy = (iy == Int32(0)) | (iy == Int32(3)); sy = ifelse(iy >= Int32(2), T(0.5) - ty, T(0.5) + ty)
            ay = _mt_eval_a2_val(st.a2, sy, oy, Val(N2), Val(D)); by = oy ? _mt_zeros(Val(N1), T) : _mt_eval_b1_val(st.b1, sy, Val(N1), Val(D))
            g, s = _mt_56_row_val(st.m56, bz, by, az, ay, Val(N1), Val(N2))
            w1 = _mt_dot(g, ax1) + _mt_dot(s, bx1); w2 = _mt_dot(g, ax2) + _mt_dot(s, bx2)
            l1 = _mt_lin(idxr, Int32(1), iy, iz); l2 = _mt_lin(idxr, Int32(2), iy, iz)
            MODE === :dot ? (acc = muladd(w1, (@inbounds buf[l1]), muladd(w2, (@inbounds buf[l2]), acc))) : (_mt_store_node!(buf, l1, q_s * w1, Val(MODE)); _mt_store_node!(buf, l2, q_s * w2, Val(MODE)))
            if !(oy & oz)
                w0 = _mt_dot(g, ax0); w3 = _mt_dot(g, ax3); l0 = _mt_lin(idxr, Int32(0), iy, iz); l3 = _mt_lin(idxr, Int32(3), iy, iz)
                MODE === :dot ? (acc = muladd(w0, (@inbounds buf[l0]), muladd(w3, (@inbounds buf[l3]), acc))) : (_mt_store_node!(buf, l0, q_s * w0, Val(MODE)); _mt_store_node!(buf, l3, q_s * w3, Val(MODE)))
            end
        end
    end
    return acc
end
@inline _mt_spread_nodes!(buf, idxr, st::MidtownCubeS56Stencil{T}, tx::T, ty::T, tz::T, q_s::T, ::Val{MODE}) where {T,MODE} = (_mt_56_val_engine(buf, idxr, st, tx, ty, tz, q_s, Val(MODE)); nothing)
@inline _mt_val_dot(buf, idxr, st::MidtownCubeS56Stencil{T}, tx::T, ty::T, tz::T) where {T} = _mt_56_val_engine(buf, idxr, st, tx, ty, tz, one(T), Val(:dot))

@generated function _mt_56_row_ad(m56::NTuple{MP,T}, cx::NTuple{N2,T}, dcx::NTuple{N2,T}, cb::NTuple{N1,T}, dcb::NTuple{N1,T},
                                  ay::NTuple{N2,T}, day::NTuple{N2,T}, by::NTuple{N1,T}, dby::NTuple{N1,T},
                                  az::NTuple{N2,T}, daz::NTuple{N2,T}, bz::NTuple{N1,T}, dbz::NTuple{N1,T}, ::Val{N1}, ::Val{N2}, ::Val{ENERGY}) where {MP,T,N1,N2,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline), :(p = zero(T)), :(gx = zero(T)), :(gy = zero(T)), :(gz = zero(T)))
    for k in 1:N1
        push!(ex.args, :(py = _mt_56_mv(m56, ay, Val($k), Val($N2))), :(dpy = _mt_56_mv(m56, day, Val($k), Val($N2))),
                       :(pz = _mt_56_mv(m56, az, Val($k), Val($N2))), :(dpz = _mt_56_mv(m56, daz, Val($k), Val($N2))),
                       :(uxy = _mt_dot(cx, py)), :(uxz = _mt_dot(cx, pz)), :(uyz = _mt_dot(ay, pz)), :(bzk = bz[$k]), :(byk = by[$k]), :(cbk = cb[$k]),
                       :(gx = muladd(bzk, _mt_dot(dcx, py), muladd(byk, _mt_dot(dcx, pz), muladd(dcb[$k], uyz, gx)))),
                       :(gy = muladd(bzk, _mt_dot(cx, dpy), muladd(dby[$k], uxz, muladd(cbk, _mt_dot(day, pz), gy)))),
                       :(gz = muladd(dbz[$k], uxy, muladd(byk, _mt_dot(cx, dpz), muladd(cbk, _mt_dot(ay, dpz), gz)))))
        ENERGY && push!(ex.args, :(p = muladd(bzk, uxy, muladd(byk, uxz, muladd(cbk, uyz, p)))))
    end
    push!(ex.args, :(return p, gx, gy, gz)); return ex
end
@inline function _mt_gather_ad_nodes(src, idxr, st::MidtownCubeS56Stencil{T,N1,N2,D}, tx::T, ty::T, tz::T, ::Val{ENERGY}) where {T,N1,N2,D,ENERGY}
    sxm = T(0.5) + tx; sxp = T(0.5) - tx
    ax0, dax0 = _mt_eval_a2_both(st.a2, sxm, true, one(T), Val(N2), Val(D)); ax1, dax1 = _mt_eval_a2_both(st.a2, sxm, false, one(T), Val(N2), Val(D))
    ax2, dax2 = _mt_eval_a2_both(st.a2, sxp, false, -one(T), Val(N2), Val(D)); ax3, dax3 = _mt_eval_a2_both(st.a2, sxp, true, -one(T), Val(N2), Val(D))
    bx1, dbx1 = _mt_eval_b1_both(st.b1, sxm, one(T), Val(N1), Val(D)); bx2, dbx2 = _mt_eval_b1_both(st.b1, sxp, -one(T), Val(N1), Val(D))
    phi = gx = gy = gz = zero(T)
    for iz in Int32(0):Int32(3)
        oz = (iz == Int32(0)) | (iz == Int32(3)); rz = iz >= Int32(2); sz = ifelse(rz, T(0.5) - tz, T(0.5) + tz); sgz = ifelse(rz, -one(T), one(T))
        az, daz = _mt_eval_a2_both(st.a2, sz, oz, sgz, Val(N2), Val(D)); bz, dbz = oz ? (_mt_zeros(Val(N1), T), _mt_zeros(Val(N1), T)) : _mt_eval_b1_both(st.b1, sz, sgz, Val(N1), Val(D))
        for iy in Int32(0):Int32(3)
            oy = (iy == Int32(0)) | (iy == Int32(3)); ry = iy >= Int32(2); sy = ifelse(ry, T(0.5) - ty, T(0.5) + ty); sgy = ifelse(ry, -one(T), one(T))
            ay, day = _mt_eval_a2_both(st.a2, sy, oy, sgy, Val(N2), Val(D)); by, dby = oy ? (_mt_zeros(Val(N1), T), _mt_zeros(Val(N1), T)) : _mt_eval_b1_both(st.b1, sy, sgy, Val(N1), Val(D))
            v1 = @inbounds src[_mt_lin(idxr, Int32(1), iy, iz)]; v2 = @inbounds src[_mt_lin(idxr, Int32(2), iy, iz)]
            v0 = !(oy & oz) ? (@inbounds src[_mt_lin(idxr, Int32(0), iy, iz)]) : zero(T); v3 = !(oy & oz) ? (@inbounds src[_mt_lin(idxr, Int32(3), iy, iz)]) : zero(T)
            cx = ntuple(i -> muladd(ax0[i], v0, muladd(ax1[i], v1, muladd(ax2[i], v2, ax3[i] * v3))), Val(N2))
            dcx = ntuple(i -> muladd(dax0[i], v0, muladd(dax1[i], v1, muladd(dax2[i], v2, dax3[i] * v3))), Val(N2))
            cb = ntuple(k -> muladd(bx1[k], v1, bx2[k] * v2), Val(N1)); dcb = ntuple(k -> muladd(dbx1[k], v1, dbx2[k] * v2), Val(N1))
            p, x1, y1, z1 = _mt_56_row_ad(st.m56, cx, dcx, cb, dcb, ay, day, by, dby, az, daz, bz, dbz, Val(N1), Val(N2), Val(ENERGY))
            ENERGY && (phi += p); gx += x1; gy += y1; gz += z1
        end
    end
    return phi, gx, gy, gz
end

# --- 4. Exact 88-Node Zero-Alloca Streaming Contractions (64 Inner + 24 Caps) ---

function _mt_sym3_pos(i::Int, j::Int, k::Int, N2::Int)
    a = min(i, min(j, k)); c = max(i, max(j, k)); b = i + j + k - a - c; off = 0
    for p in 1:(a - 1); m = N2 - p + 1; off += (m * (m + 1)) ÷ 2; end
    for q in a:(b - 1); off += N2 - q + 1; end
    return off + (c - b) + 1
end
@generated function _mt_88_core_gx(t88::NTuple{TP,T}, ay::NTuple{N2,T}, az::NTuple{N2,T}, ::Val{N2}) where {TP,T,N2}
    ex = Expr(:block, Expr(:meta, :inline)); gs = Symbol[]
    for i in 1:N2
        g = Symbol(:g, i); push!(gs, g); push!(ex.args, :($g = zero(T)))
        for k in 1:N2
            push!(ex.args, :(s = t88[$(_mt_sym3_pos(i, 1, k, N2))] * ay[1]))
            for j in 2:N2; push!(ex.args, :(s = muladd(t88[$(_mt_sym3_pos(i, j, k, N2))], ay[$j], s))); end
            push!(ex.args, :($g = muladd(s, az[$k], $g)))
        end
    end
    push!(ex.args, :(return $(Expr(:tuple, gs...)))); return ex
end
@generated function _mt_88_cap_val(af::NTuple{FP,T}, s::T, piece::Int32, b2::NTuple{N1,T}, b3::NTuple{N1,T}, ::Val{N1}, ::Val{D}) where {FP,T,N1,D}
    np = D + 1; ex = Expr(:block, Expr(:meta, :inline), :(acc = zero(T)), :(p1 = piece == Int32(1)), :(p2 = piece == Int32(2))); p = 0
    for j in 1:N1, k in j:N1
        p += 1; o1 = ((p - 1) * 3) * np; o2 = o1 + np; o3 = o2 + np
        push!(ex.args, :(v = ifelse(p1, af[$(o1 + D + 1)], ifelse(p2, af[$(o2 + D + 1)], af[$(o3 + D + 1)]))))
        for d in D:-1:1; push!(ex.args, :(v = muladd(v, s, ifelse(p1, af[$(o1 + d)], ifelse(p2, af[$(o2 + d)], af[$(o3 + d)]))))); end
        bp = j == k ? :(b2[$j] * b3[$j]) : :(muladd(b2[$j], b3[$k], b2[$k] * b3[$j]))
        push!(ex.args, :(acc = muladd(v, $bp, acc)))
    end
    push!(ex.args, :(return acc)); return ex
end
@generated function _mt_88_cap_ad(af::NTuple{FP,T}, s::T, piece::Int32, sgn::T, b2::NTuple{N1,T}, db2::NTuple{N1,T}, b3::NTuple{N1,T}, db3::NTuple{N1,T}, ::Val{N1}, ::Val{D}) where {FP,T,N1,D}
    np = D + 1; ex = Expr(:block, Expr(:meta, :inline), :(w = zero(T)), :(d1 = zero(T)), :(d2 = zero(T)), :(d3 = zero(T)), :(p1 = piece == Int32(1)), :(p2 = piece == Int32(2))); p = 0
    for j in 1:N1, k in j:N1
        p += 1; o1 = ((p - 1) * 3) * np; o2 = o1 + np; o3 = o2 + np
        push!(ex.args, :(v = ifelse(p1, af[$(o1 + D + 1)], ifelse(p2, af[$(o2 + D + 1)], af[$(o3 + D + 1)]))), :(dv = zero(T)))
        for d in D:-1:1; push!(ex.args, :(dv = muladd(dv, s, v)), :(v = muladd(v, s, ifelse(p1, af[$(o1 + d)], ifelse(p2, af[$(o2 + d)], af[$(o3 + d)]))))); end
        bp = j == k ? :(b2[$j] * b3[$j]) : :(muladd(b2[$j], b3[$k], b2[$k] * b3[$j]))
        db2e = j == k ? :(db2[$j] * b3[$j]) : :(muladd(db2[$j], b3[$k], db2[$k] * b3[$j]))
        db3e = j == k ? :(b2[$j] * db3[$j]) : :(muladd(b2[$j], db3[$k], b2[$k] * db3[$j]))
        push!(ex.args, :(bpv = $bp), :(w = muladd(v, bpv, w)), :(d1 = muladd(sgn * dv, bpv, d1)), :(d2 = muladd(v, $db2e, d2)), :(d3 = muladd(v, $db3e, d3)))
    end
    push!(ex.args, :(return w, d1, d2, d3)); return ex
end
@inline function _mt_88_emit(buf, idxr, ix::Int32, iy::Int32, iz::Int32, w::T, q_s::T, acc::T, ::Val{MODE}) where {T,MODE}
    l = _mt_lin(idxr, ix, iy, iz)
    MODE === :dot && return muladd(w, (@inbounds buf[l]), acc)
    _mt_store_node!(buf, l, q_s * w, Val(MODE)); return acc
end
@inline function _mt_88_val_engine(buf, idxr, st::MidtownCubeS88Stencil{T,N1,N2,D}, tx::T, ty::T, tz::T, q_s::T, ::Val{MODE}) where {T,N1,N2,D,MODE}
    sxm = T(0.5) + tx; sxp = T(0.5) - tx; sym = T(0.5) + ty; syp = T(0.5) - ty; szm = T(0.5) + tz; szp = T(0.5) - tz
    ax1 = _mt_eval_a2_val(st.a2, sxm, true, Val(N2), Val(D)); ax2 = _mt_eval_a2_val(st.a2, sxm, false, Val(N2), Val(D))
    ax3 = _mt_eval_a2_val(st.a2, sxp, false, Val(N2), Val(D)); ax4 = _mt_eval_a2_val(st.a2, sxp, true, Val(N2), Val(D))
    bx2 = _mt_eval_b1_val(st.b1, sxm, Val(N1), Val(D)); bx3 = _mt_eval_b1_val(st.b1, sxp, Val(N1), Val(D))
    by2 = _mt_eval_b1_val(st.b1, sym, Val(N1), Val(D)); by3 = _mt_eval_b1_val(st.b1, syp, Val(N1), Val(D))
    bz2 = _mt_eval_b1_val(st.b1, szm, Val(N1), Val(D)); bz3 = _mt_eval_b1_val(st.b1, szp, Val(N1), Val(D)); acc = zero(T)
    for iz in Int32(1):Int32(4)
        oz = (iz == Int32(1)) | (iz == Int32(4)); sz = ifelse(iz >= Int32(3), szp, szm); pz = ifelse(oz, Int32(2), Int32(1))
        bz = _mt_sel_tup(iz == Int32(2), bz2, bz3); az = _mt_eval_a2_val(st.a2, sz, oz, Val(N2), Val(D))
        for iy in Int32(1):Int32(4)
            oy = (iy == Int32(1)) | (iy == Int32(4)); sy = ifelse(iy >= Int32(3), syp, sym); py = ifelse(oy, Int32(2), Int32(1))
            by = _mt_sel_tup(iy == Int32(2), by2, by3); ay = _mt_eval_a2_val(st.a2, sy, oy, Val(N2), Val(D))
            g = _mt_88_core_gx(st.t88, ay, az, Val(N2))
            w1 = _mt_dot(g, ax1); w2 = _mt_dot(g, ax2); w3 = _mt_dot(g, ax3); w4 = _mt_dot(g, ax4)
            if !oy & !oz
                acc = _mt_88_emit(buf, idxr, Int32(0), iy, iz, _mt_88_cap_val(st.af, sxm, Int32(3), by, bz, Val(N1), Val(D)), q_s, acc, Val(MODE))
                acc = _mt_88_emit(buf, idxr, Int32(5), iy, iz, _mt_88_cap_val(st.af, sxp, Int32(3), by, bz, Val(N1), Val(D)), q_s, acc, Val(MODE))
                w1 += _mt_88_cap_val(st.af, sxm, Int32(2), by, bz, Val(N1), Val(D)); w2 += _mt_88_cap_val(st.af, sxm, Int32(1), by, bz, Val(N1), Val(D))
                w3 += _mt_88_cap_val(st.af, sxp, Int32(1), by, bz, Val(N1), Val(D)); w4 += _mt_88_cap_val(st.af, sxp, Int32(2), by, bz, Val(N1), Val(D))
            end
            !oz && (w2 += _mt_88_cap_val(st.af, sy, py, bx2, bz, Val(N1), Val(D)); w3 += _mt_88_cap_val(st.af, sy, py, bx3, bz, Val(N1), Val(D)))
            !oy && (w2 += _mt_88_cap_val(st.af, sz, pz, bx2, by, Val(N1), Val(D)); w3 += _mt_88_cap_val(st.af, sz, pz, bx3, by, Val(N1), Val(D)))
            acc = _mt_88_emit(buf, idxr, Int32(1), iy, iz, w1, q_s, acc, Val(MODE)); acc = _mt_88_emit(buf, idxr, Int32(2), iy, iz, w2, q_s, acc, Val(MODE))
            acc = _mt_88_emit(buf, idxr, Int32(3), iy, iz, w3, q_s, acc, Val(MODE)); acc = _mt_88_emit(buf, idxr, Int32(4), iy, iz, w4, q_s, acc, Val(MODE))
        end
    end
    for k0 in Int32(0):Int32(1), ka in Int32(0):Int32(1), kx in Int32(0):Int32(1)
        i0 = ifelse(k0 == Int32(0), Int32(0), Int32(5)); ia = Int32(2) + ka; ix = Int32(2) + kx
        bx = _mt_sel_tup(kx == Int32(0), bx2, bx3); by = _mt_sel_tup(ka == Int32(0), by2, by3); bz = _mt_sel_tup(ka == Int32(0), bz2, bz3)
        acc = _mt_88_emit(buf, idxr, ix, i0, ia, _mt_88_cap_val(st.af, ifelse(k0 == Int32(0), sym, syp), Int32(3), bx, bz, Val(N1), Val(D)), q_s, acc, Val(MODE))
        acc = _mt_88_emit(buf, idxr, ix, ia, i0, _mt_88_cap_val(st.af, ifelse(k0 == Int32(0), szm, szp), Int32(3), bx, by, Val(N1), Val(D)), q_s, acc, Val(MODE))
    end
    return acc
end
@inline _mt_spread_nodes!(buf, idxr, st::MidtownCubeS88Stencil{T}, tx::T, ty::T, tz::T, q_s::T, ::Val{MODE}) where {T,MODE} = (_mt_88_val_engine(buf, idxr, st, tx, ty, tz, q_s, Val(MODE)); nothing)
@inline _mt_val_dot(buf, idxr, st::MidtownCubeS88Stencil{T}, tx::T, ty::T, tz::T) where {T} = _mt_88_val_engine(buf, idxr, st, tx, ty, tz, one(T), Val(:dot))

@generated function _mt_88_core_ad(t88::NTuple{TP,T}, cx::NTuple{N2,T}, dcx::NTuple{N2,T}, ay::NTuple{N2,T}, day::NTuple{N2,T}, az::NTuple{N2,T}, daz::NTuple{N2,T}, ::Val{N2}, ::Val{ENERGY}) where {TP,T,N2,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline), :(p = zero(T)), :(gx = zero(T)), :(gy = zero(T)), :(gz = zero(T)))
    for k in 1:N2
        push!(ex.args, :(s0 = zero(T)), :(sx = zero(T)), :(sy = zero(T)))
        for j in 1:N2
            push!(ex.args, :(t0 = t88[$(_mt_sym3_pos(1, j, k, N2))] * cx[1]), :(txv = t88[$(_mt_sym3_pos(1, j, k, N2))] * dcx[1]))
            for i in 2:N2; pos = _mt_sym3_pos(i, j, k, N2); push!(ex.args, :(t0 = muladd(t88[$pos], cx[$i], t0)), :(txv = muladd(t88[$pos], dcx[$i], txv))); end
            push!(ex.args, :(s0 = muladd(t0, ay[$j], s0)), :(sx = muladd(txv, ay[$j], sx)), :(sy = muladd(t0, day[$j], sy)))
        end
        push!(ex.args, :(azk = az[$k]), :(gx = muladd(sx, azk, gx)), :(gy = muladd(sy, azk, gy)), :(gz = muladd(s0, daz[$k], gz)))
        ENERGY && push!(ex.args, :(p = muladd(s0, azk, p)))
    end
    push!(ex.args, :(return p, gx, gy, gz)); return ex
end
@inline _mt_acc4(phi::T, gx::T, gy::T, gz::T, v::T, w::T, dx::T, dy::T, dz::T, ::Val{ENERGY}) where {T,ENERGY} =
    (ENERGY ? muladd(w, v, phi) : phi, muladd(dx, v, gx), muladd(dy, v, gy), muladd(dz, v, gz))
@inline function _mt_gather_ad_nodes(src, idxr, st::MidtownCubeS88Stencil{T,N1,N2,D}, tx::T, ty::T, tz::T, ::Val{ENERGY}) where {T,N1,N2,D,ENERGY}
    sxm = T(0.5) + tx; sxp = T(0.5) - tx; sym = T(0.5) + ty; syp = T(0.5) - ty; szm = T(0.5) + tz; szp = T(0.5) - tz
    ax1, dax1 = _mt_eval_a2_both(st.a2, sxm, true, one(T), Val(N2), Val(D)); ax2, dax2 = _mt_eval_a2_both(st.a2, sxm, false, one(T), Val(N2), Val(D))
    ax3, dax3 = _mt_eval_a2_both(st.a2, sxp, false, -one(T), Val(N2), Val(D)); ax4, dax4 = _mt_eval_a2_both(st.a2, sxp, true, -one(T), Val(N2), Val(D))
    bx2, dbx2 = _mt_eval_b1_both(st.b1, sxm, one(T), Val(N1), Val(D)); bx3, dbx3 = _mt_eval_b1_both(st.b1, sxp, -one(T), Val(N1), Val(D))
    by2, dby2 = _mt_eval_b1_both(st.b1, sym, one(T), Val(N1), Val(D)); by3, dby3 = _mt_eval_b1_both(st.b1, syp, -one(T), Val(N1), Val(D))
    bz2, dbz2 = _mt_eval_b1_both(st.b1, szm, one(T), Val(N1), Val(D)); bz3, dbz3 = _mt_eval_b1_both(st.b1, szp, -one(T), Val(N1), Val(D))
    phi = gx = gy = gz = zero(T)
    for iz in Int32(1):Int32(4)
        oz = (iz == Int32(1)) | (iz == Int32(4)); rz = iz >= Int32(3); sz = ifelse(rz, szp, szm); sgz = ifelse(rz, -one(T), one(T))
        pz = ifelse(oz, Int32(2), Int32(1)); bz = _mt_sel_tup(iz == Int32(2), bz2, bz3); dbz = _mt_sel_tup(iz == Int32(2), dbz2, dbz3)
        az, daz = _mt_eval_a2_both(st.a2, sz, oz, sgz, Val(N2), Val(D))
        for iy in Int32(1):Int32(4)
            oy = (iy == Int32(1)) | (iy == Int32(4)); ry = iy >= Int32(3); sy = ifelse(ry, syp, sym); sgy = ifelse(ry, -one(T), one(T))
            py = ifelse(oy, Int32(2), Int32(1)); by = _mt_sel_tup(iy == Int32(2), by2, by3); dby = _mt_sel_tup(iy == Int32(2), dby2, dby3)
            ay, day = _mt_eval_a2_both(st.a2, sy, oy, sgy, Val(N2), Val(D))
            v1 = @inbounds src[_mt_lin(idxr, Int32(1), iy, iz)]; v2 = @inbounds src[_mt_lin(idxr, Int32(2), iy, iz)]
            v3 = @inbounds src[_mt_lin(idxr, Int32(3), iy, iz)]; v4 = @inbounds src[_mt_lin(idxr, Int32(4), iy, iz)]
            cx = ntuple(i -> muladd(ax1[i], v1, muladd(ax2[i], v2, muladd(ax3[i], v3, ax4[i] * v4))), Val(N2))
            dcx = ntuple(i -> muladd(dax1[i], v1, muladd(dax2[i], v2, muladd(dax3[i], v3, dax4[i] * v4))), Val(N2))
            p, x1, y1, z1 = _mt_88_core_ad(st.t88, cx, dcx, ay, day, az, daz, Val(N2), Val(ENERGY))
            ENERGY && (phi += p); gx += x1; gy += y1; gz += z1
            if !oy & !oz
                v0 = @inbounds src[_mt_lin(idxr, Int32(0), iy, iz)]; v5 = @inbounds src[_mt_lin(idxr, Int32(5), iy, iz)]
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxm, Int32(3), one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v0, w, dx, dy, dz, Val(ENERGY))
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxm, Int32(2), one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v1, w, dx, dy, dz, Val(ENERGY))
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxm, Int32(1), one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v2, w, dx, dy, dz, Val(ENERGY))
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxp, Int32(1), -one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v3, w, dx, dy, dz, Val(ENERGY))
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxp, Int32(2), -one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v4, w, dx, dy, dz, Val(ENERGY))
                w, dx, dy, dz = _mt_88_cap_ad(st.af, sxp, Int32(3), -one(T), by, dby, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v5, w, dx, dy, dz, Val(ENERGY))
            end
            if !oz
                w, dy, dx, dz = _mt_88_cap_ad(st.af, sy, py, sgy, bx2, dbx2, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v2, w, dx, dy, dz, Val(ENERGY))
                w, dy, dx, dz = _mt_88_cap_ad(st.af, sy, py, sgy, bx3, dbx3, bz, dbz, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v3, w, dx, dy, dz, Val(ENERGY))
            end
            if !oy
                w, dz, dx, dy = _mt_88_cap_ad(st.af, sz, pz, sgz, bx2, dbx2, by, dby, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v2, w, dx, dy, dz, Val(ENERGY))
                w, dz, dx, dy = _mt_88_cap_ad(st.af, sz, pz, sgz, bx3, dbx3, by, dby, Val(N1), Val(D)); phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, v3, w, dx, dy, dz, Val(ENERGY))
            end
        end
    end
    for k0 in Int32(0):Int32(1), ka in Int32(0):Int32(1), kx in Int32(0):Int32(1)
        i0 = ifelse(k0 == Int32(0), Int32(0), Int32(5)); ia = Int32(2) + ka; ix = Int32(2) + kx; sg = ifelse(k0 == Int32(0), one(T), -one(T))
        bx = _mt_sel_tup(kx == Int32(0), bx2, bx3); dbx = _mt_sel_tup(kx == Int32(0), dbx2, dbx3)
        by = _mt_sel_tup(ka == Int32(0), by2, by3); dby = _mt_sel_tup(ka == Int32(0), dby2, dby3)
        bz = _mt_sel_tup(ka == Int32(0), bz2, bz3); dbz = _mt_sel_tup(ka == Int32(0), dbz2, dbz3)
        vy = @inbounds src[_mt_lin(idxr, ix, i0, ia)]
        w, dy, dx, dz = _mt_88_cap_ad(st.af, ifelse(k0 == Int32(0), sym, syp), Int32(3), sg, bx, dbx, bz, dbz, Val(N1), Val(D))
        phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, vy, w, dx, dy, dz, Val(ENERGY))
        vz = @inbounds src[_mt_lin(idxr, ix, ia, i0)]
        w, dz, dx, dy = _mt_88_cap_ad(st.af, ifelse(k0 == Int32(0), szm, szp), Int32(3), sg, bx, dbx, by, dby, Val(N1), Val(D))
        phi, gx, gy, gz = _mt_acc4(phi, gx, gy, gz, vz, w, dx, dy, dz, Val(ENERGY))
    end
    return phi, gx, gy, gz
end

# --- 5. Super-Cluster SMEM & Global GPU Kernels (Single + Dual, AD + IK) ---
@inline function _mt_load_slot(posq, s6_slot, rx, ry, rz, q, s6, perm, slot::Int32, ::Type{T}, ::Type{Tr}, ::Val{DUAL}) where {T,Tr,DUAL}
    if posq !== nothing
        xi, yi, zi, q_raw = _ldg_posq(posq, slot)
        wi = (!DUAL && s6_slot !== nothing) ? (@inbounds _const_ro(s6_slot)[slot]) : q_raw
        s6i = DUAL ? (@inbounds _const_ro(s6_slot)[slot]) : zero(T); i = perm !== nothing ? (@inbounds _const_ro(perm)[slot]) : Int32(0)
        return i, Tr(xi), Tr(yi), Tr(zi), T(wi), T(s6i), isfinite(xi)
    end
    @inbounds i = _const_ro(perm)[slot]; xi = yi = zi = zero(Tr); wi = s6i = zero(T)
    i != Int32(0) && (@inbounds (xi = _const_ro(rx)[i]; yi = _const_ro(ry)[i]; zi = _const_ro(rz)[i]; wi = T(_const_ro(q)[i]); DUAL && (s6i = T(_const_ro(s6)[i]))))
    return i, xi, yi, zi, wi, s6i, i != Int32(0)
end
@inline function _mt_spread_channel!(grid, tile, qval::T, has_val::Bool, fits::Bool, qmax::Float32, qmin::Float32, b1::Int32, b2::Int32, b3::Int32,
                                     ref1::Int32, ref2::Int32, ref3::Int32, d1::Int32, d2::Int32, d3::Int32, dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                     nx::Int32, ny::Int32, nz::Int32, nxy::Int32, nvox::Int32, K1::Int32, K2::Int32, K3::Int32, t1::T, t2::T, t3::T, st, tid0::Int32) where {T}
    if fits & (T === Float32 ? _smem_i32_scale_ok(qmax, qmin) : true)
        _smem_zero_tile!(tile, nvox, tid0, Val(64), Val(true)); sync_threads()
        if has_val
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            _mt_spread_nodes!(tile, _MTSmemIdx(base0, nx, nxy), st, t1, t2, t3, T === Float32 ? (qval * (16777216.0f0 / qmax)) : qval, Val(T === Float32 ? :i32 : :gpu))
        end
        sync_threads()
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox, K1, K2, K3, tid0, T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0, Val(64), Val(T === Float32))
    elseif has_val; _mt_spread_nodes!(grid, _MTGlobIdx(b1, b2, b3, K1, K2, K3, K1 * K2), st, t1, t2, t3, qval, Val(:gpu))
    end
    return nothing
end
function _mt_spread_smem_kernel!(grid_q, grid_d, posq, s6_slot, rx, ry, rz, q, s6, perm, nsup::CuDeviceVector{Int32}, box, K1::Int32, K2::Int32, K3::Int32, st::AbstractMidtownCubeSStencil{N,T}, bc, ::Val{CAP}, ::Val{DUAL}) where {N,T,CAP,DUAL}
    nsup = _const_ro(nsup); box = _const_ro(box); S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    Tr = posq !== nothing ? T : eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31); slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    _, xi, yi, zi, qi, s6i, ok = _mt_load_slot(posq, s6_slot, rx, ry, rz, q, s6, perm, slot, T, Tr, Val(DUAL))
    hq = ok & (qi != zero(T)); hd = DUAL ? (ok & (s6i != zero(T))) : false; active = hq | hd
    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    b1, b2, b3, t1, t2, t3 = active ? _mt_cell3(st, xi, yi, zi, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3) : (Int32(0), Int32(0), Int32(0), zero(T), zero(T), zero(T))
    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, st, S_id, lane, warp_id, Val(2)); ref1 < Int32(0) && return
    qm = (T === Float32 && hq) ? abs(Float32(qi)) : 0.0f0; qmn = (T === Float32 && hq) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin = _smem_tile_bbox(b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(_stencil_order(st)), lane, warp_id, qm, qmn, Val(2), Val(1), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return
    fits = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)); nvox = unsafe_trunc(Int32, nvox64); nxy = nx * ny
    _mt_spread_channel!(grid_q, tile, qi, hq, fits, qmax, qmin, b1, b2, b3, ref1, ref2, ref3, d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox, K1, K2, K3, t1, t2, t3, st, tid0)
    if DUAL
        dm = (T === Float32 && hd) ? abs(Float32(s6i)) : 0.0f0; dmax, dmin = T === Float32 ? _bcc_reduce_minmax_2w(dm, hd ? dm : _DR_MIN_SENTINEL, lane, warp_id) : (1.0f0, 1.0f0); sync_threads()
        _mt_spread_channel!(grid_d, tile, s6i, hd, fits, dmax, dmin, b1, b2, b3, ref1, ref2, ref3, d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox, K1, K2, K3, t1, t2, t3, st, tid0)
    end
    return
end

@inline function _mt_cell3(st::AbstractMidtownCubeSStencil{N,T}, x::Tr, y::Tr, z::Tr, inv_Lx::Tr, inv_Ly::Tr, inv_Lz::Tr, K1::Int32, K2::Int32, K3::Int32) where {N,T,Tr}
    b1, t1 = _mt_cell_coord(st, x, inv_Lx, K1); b2, t2 = _mt_cell_coord(st, y, inv_Ly, K2); b3, t3 = _mt_cell_coord(st, z, inv_Lz, K3)
    return b1, b2, b3, t1, t2, t3
end
@inline function _mt_ad_accum(acc0::T, gx::T, gy::T, gz::T, w::T, p::T, x1::T, y1::T, z1::T, ::Val{ENERGY}, ::Val{DUAL}) where {T,ENERGY,DUAL}
    DUAL && return (ENERGY ? muladd(w, p, acc0) : acc0), muladd(w, x1, gx), muladd(w, y1, gy), muladd(w, z1, gz)
    return p, x1, y1, z1
end
@inline function _mt_ad_eval_pair(gq, gd, idxr, st, t1::T, t2::T, t3::T, qi::T, s6i::T, hq::Bool, hd::Bool, ::Val{ENERGY}, ::Val{DUAL}) where {T,ENERGY,DUAL}
    acc0 = gx = gy = gz = zero(T)
    if hq
        p, x1, y1, z1 = _mt_gather_ad_nodes(gq, idxr, st, t1, t2, t3, Val(ENERGY))
        acc0, gx, gy, gz = _mt_ad_accum(acc0, gx, gy, gz, qi, p, x1, y1, z1, Val(ENERGY), Val(DUAL))
    end
    if DUAL && hd
        pd, xd, yd, zd = _mt_gather_ad_nodes(gd, idxr, st, t1, t2, t3, Val(ENERGY))
        acc0, gx, gy, gz = _mt_ad_accum(acc0, gx, gy, gz, s6i, pd, xd, yd, zd, Val(ENERGY), Val(true))
    end
    return acc0, gx, gy, gz
end
function _mt_spread_glob_kernel!(grid_q, grid_d, rx, ry, rz, q, s6, order, n::Int32, box, K1::Int32, K2::Int32, K3::Int32, st::AbstractMidtownCubeSStencil{N,T}, ::Val{DUAL}) where {N,T,DUAL}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); box = _const_ro(box)
    s6 !== nothing && (s6 = _const_ro(s6)); order !== nothing && (order = _const_ro(order))
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; t > n && return
    @inbounds begin; i = order === nothing ? t : order[t]; qi = T(q[i]); s6i = DUAL ? T(s6[i]) : zero(T); end
    hq = qi != zero(T); hd = DUAL ? (s6i != zero(T)) : false; !(hq | hd) && return
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv(box, eltype(rx), T)
    b1, b2, b3, t1, t2, t3 = @inbounds _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3)
    idxr = _MTGlobIdx(b1, b2, b3, K1, K2, K3, K1 * K2)
    hq && _mt_spread_nodes!(grid_q, idxr, st, t1, t2, t3, qi, Val(:gpu)); DUAL && hd && _mt_spread_nodes!(grid_d, idxr, st, t1, t2, t3, s6i, Val(:gpu))
    return
end
function _mt_gather_ad_smem_kernel!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, posq, s6_slot, rx, ry, rz, q, s6, perm, nsup::CuDeviceVector{Int32},
                                    grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, st::AbstractMidtownCubeSStencil{N,T}, bc, bgq_v::Float64, bgd_v::Float64,
                                    ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, ::Val{DUAL}, f_scale) where {N,T,CAP,ENERGY,SET,DUAL}
    nsup = _const_ro(nsup); box = _const_ro(box); S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    Tr = posq !== nothing ? T : eltype(rx); @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31); slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    i, xi, yi, zi, qi, s6i, ok = _mt_load_slot(posq, s6_slot, rx, ry, rz, q, s6, perm, slot, T, Tr, Val(DUAL))
    ok = ok & (fc_out !== nothing || i != Int32(0)); hq = ok & (qi != zero(T)); hd = DUAL ? (ok & (s6i != zero(T))) : false; active = hq | hd
    cp_v = _grid_cpasync_val(grid_q); gq_raw = _unwrap_grid_raw(grid_q); gq_ro = _const_ro(gq_raw)
    gd_raw = DUAL ? _unwrap_grid_raw(grid_d) : gq_raw; gd_ro = DUAL ? _const_ro(gd_raw) : gq_ro
    tile = _gather_smem_tile_alloc(T, Val(CAP), cp_v)
    b1, b2, b3, t1, t2, t3 = active ? _mt_cell3(st, xi, yi, zi, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3) : (Int32(0), Int32(0), Int32(0), zero(T), zero(T), zero(T))
    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, st, S_id, lane, warp_id, Val(2))
    acc0 = gx = gy = gz = zero(T)
    if ref1 >= Int32(0)
        d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(_stencil_order(st)), lane, warp_id, 0.0f0, 0.0f0, Val(2), Val(1), Val(0))
        if nx > Int32(0)
            k1k2 = K1 * K2
            use_smem, use_cp, x_shift, nx_t, nxy_t = _smem_preload_gather_tile!(tile, gq_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(64), Val(CAP), cp_v)
            if use_smem
                use_cp && _cp_async_wait_all!(); sync_threads()
                idxr = _MTSmemIdx((d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1), nx_t, nxy_t)
                if hq; p, x1, y1, z1 = _mt_gather_ad_nodes(tile, idxr, st, t1, t2, t3, Val(ENERGY)); acc0, gx, gy, gz = _mt_ad_accum(acc0, gx, gy, gz, qi, p, x1, y1, z1, Val(ENERGY), Val(DUAL)); end
                if DUAL
                    sync_threads()
                    _, ucd, _, _, _ = _smem_preload_gather_tile!(tile, gd_raw, gd_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(64), Val(CAP), cp_v)
                    ucd && _cp_async_wait_all!(); sync_threads()
                    if hd; pd, xd, yd, zd = _mt_gather_ad_nodes(tile, idxr, st, t1, t2, t3, Val(ENERGY)); acc0, gx, gy, gz = _mt_ad_accum(acc0, gx, gy, gz, s6i, pd, xd, yd, zd, Val(ENERGY), Val(true)); end
                end
            else
                acc0, gx, gy, gz = _mt_ad_eval_pair(gq_ro, gd_ro, _MTGlobIdx(b1, b2, b3, K1, K2, K3, k1k2), st, t1, t2, t3, qi, s6i, hq, hd, Val(ENERGY), Val(DUAL))
            end
        end
    end
    _bcc_write_paired_out!(fx, fy, fz, fc_out, fc_scale, Epot, perm, slot, i, qi, s6i, active, acc0, gx, gy, gz, K1, K2, K3, T(Lx_b), T(Ly_b), T(Lz_b), inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), Val(DUAL))
    return
end
function _mt_gather_ad_glob_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order, n::Int32, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                    st::AbstractMidtownCubeSStencil{N,T}, bgq_v::Float64, bgd_v::Float64, ::Val{ENERGY}, ::Val{SET}, ::Val{DUAL}, f_scale) where {N,T,ENERGY,SET,DUAL}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); box = _const_ro(box)
    gq = _const_ro(grid_q); gd = DUAL ? _const_ro(grid_d) : gq; s6 !== nothing && (s6 = _const_ro(s6)); order !== nothing && (order = _const_ro(order))
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; t > n && return
    @inbounds begin; i = order === nothing ? t : order[t]; qi = T(q[i]); s6i = DUAL ? T(s6[i]) : zero(T); end
    hq = qi != zero(T); hd = DUAL ? (s6i != zero(T)) : false; active = hq | hd
    @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, eltype(rx), T); acc0 = gx = gy = gz = zero(T)
    if active
        b1, b2, b3, t1, t2, t3 = @inbounds _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3)
        acc0, gx, gy, gz = _mt_ad_eval_pair(gq, gd, _MTGlobIdx(b1, b2, b3, K1, K2, K3, K1 * K2), st, t1, t2, t3, qi, s6i, hq, hd, Val(ENERGY), Val(DUAL))
    end
    DUAL ? _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, active, gx, gy, gz, acc0, K1, K2, K3, T(Lx_b), T(Ly_b), T(Lz_b), inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET)) :
           _write_single_gather_out!(fx, fy, fz, Epot, i, qi, acc0, gx, gy, gz, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bgq_v, f_scale, Val(ENERGY), Val(SET))
    return
end
@inline function _mt_write_ik_out!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, perm, slot::Int32, i::Int32, qi::T, active::Bool,
                                   phi::T, sx::T, sy::T, sz::T, inv_Lx::T, inv_Ly::T, inv_Lz::T, bg_v::Float64, f_scale, ::Val{ENERGY}, ::Val{SET}) where {T,ENERGY,SET}
    qfs = _apply_fscale(qi, f_scale); bg = (ENERGY && bg_v != 0.0) ? T(bg_v * (Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz))) : zero(T)
    if fc_out !== nothing
        active && _accum_fc_slot!(fc_out, slot, qfs * sx, qfs * sy, qfs * sz, fc_scale)
        if ENERGY && Epot !== nothing && perm !== nothing
            @inbounds ip = perm[slot]
            ip != Int32(0) && (@inbounds (SET ? (Epot[ip] = active ? (T(0.5) * qi * phi + bg * qi) : zero(T)) : (active && (Epot[ip] += T(0.5) * qi * phi + bg * qi))))
        end
    elseif i != Int32(0)
        @inbounds if SET; fx[i] = qfs * sx; fy[i] = qfs * sy; fz[i] = qfs * sz; ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
        elseif active; fx[i] += qfs * sx; fy[i] += qfs * sy; fz[i] += qfs * sz; ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
        end
    end
    return nothing
end
@inline function _mt_ik_smem_pass(tile, g_raw, g_ro, idxr, st, t1::T, t2::T, t3::T, active::Bool, ref1::Int32, ref2::Int32, ref3::Int32,
                                  dmin1::Int32, dmin2::Int32, dmin3::Int32, nx::Int32, ny::Int32, nz::Int32, nvox64::Int64,
                                  K1::Int32, K2::Int32, K3::Int32, k1k2::Int32, tid0::Int32, ::Val{CAP}, cp_v) where {T,CAP}
    sync_threads(); _, ucp, _, _, _ = _smem_preload_gather_tile!(tile, g_raw, g_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(64), Val(CAP), cp_v)
    ucp && _cp_async_wait_all!(); sync_threads(); return active ? _mt_val_dot(tile, idxr, st, t1, t2, t3) : zero(T)
end
function _mt_gather_ik_smem_kernel!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, posq, rx, ry, rz, q, perm, nsup::CuDeviceVector{Int32},
                                    ex, ey, ez, pot, box, K1::Int32, K2::Int32, K3::Int32, st::AbstractMidtownCubeSStencil{N,T}, bc, bg_v::Float64,
                                    ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {N,T,CAP,ENERGY,SET}
    nsup = _const_ro(nsup); box = _const_ro(box); S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    Tr = posq !== nothing ? T : eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31); slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    i, xi, yi, zi, qi, _, ok = _mt_load_slot(posq, nothing, rx, ry, rz, q, nothing, perm, slot, T, Tr, Val(false))
    active = ok & (fc_out !== nothing || i != Int32(0)) & (qi != zero(T))
    cp_v = _grid_cpasync_val(ex); ex_raw = _unwrap_grid_raw(ex); ey_raw = _unwrap_grid_raw(ey); ez_raw = _unwrap_grid_raw(ez)
    ex_ro = _const_ro(ex_raw); ey_ro = _const_ro(ey_raw); ez_ro = _const_ro(ez_raw)
    pot_raw = ENERGY ? _unwrap_grid_raw(pot) : ex_raw; pot_ro = ENERGY ? _const_ro(pot_raw) : ex_ro
    tile = _gather_smem_tile_alloc(T, Val(CAP), cp_v)
    b1, b2, b3, t1, t2, t3 = active ? _mt_cell3(st, xi, yi, zi, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3) : (Int32(0), Int32(0), Int32(0), zero(T), zero(T), zero(T))
    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, st, S_id, lane, warp_id, Val(2))
    phi = sx = sy = sz = zero(T)
    if ref1 >= Int32(0)
        d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(_stencil_order(st)), lane, warp_id, 0.0f0, 0.0f0, Val(2), Val(1), Val(0))
        if nx > Int32(0)
            k1k2 = K1 * K2
            use_smem, use_cp, x_shift, nx_t, nxy_t = _smem_preload_gather_tile!(tile, ex_raw, ex_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(64), Val(CAP), cp_v)
            if use_smem
                idxr = _MTSmemIdx((d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1), nx_t, nxy_t)
                use_cp && _cp_async_wait_all!(); sync_threads(); active && (sx = _mt_val_dot(tile, idxr, st, t1, t2, t3))
                sy = _mt_ik_smem_pass(tile, ey_raw, ey_ro, idxr, st, t1, t2, t3, active, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(CAP), cp_v)
                sz = _mt_ik_smem_pass(tile, ez_raw, ez_ro, idxr, st, t1, t2, t3, active, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(CAP), cp_v)
                ENERGY && (phi = _mt_ik_smem_pass(tile, pot_raw, pot_ro, idxr, st, t1, t2, t3, active, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(CAP), cp_v))
            elseif active
                idxr = _MTGlobIdx(b1, b2, b3, K1, K2, K3, k1k2)
                sx = _mt_val_dot(ex_ro, idxr, st, t1, t2, t3); sy = _mt_val_dot(ey_ro, idxr, st, t1, t2, t3)
                sz = _mt_val_dot(ez_ro, idxr, st, t1, t2, t3); ENERGY && (phi = _mt_val_dot(pot_ro, idxr, st, t1, t2, t3))
            end
        end
    end
    _mt_write_ik_out!(fx, fy, fz, fc_out, fc_scale, Epot, perm, slot, i, qi, active, phi, sx, sy, sz, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end
function _mt_gather_ik_glob_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, n::Int32, ex, ey, ez, pot, box, K1::Int32, K2::Int32, K3::Int32,
                                    st::AbstractMidtownCubeSStencil{N,T}, bg_v::Float64, ::Val{ENERGY}, ::Val{SET}, f_scale) where {N,T,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); box = _const_ro(box)
    ex = _const_ro(ex); ey = _const_ro(ey); ez = _const_ro(ez); ENERGY && (pot = _const_ro(pot)); order !== nothing && (order = _const_ro(order))
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; t > n && return
    @inbounds begin; i = order === nothing ? t : order[t]; qi = T(q[i]); end
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, eltype(rx), T); active = qi != zero(T); phi = sx = sy = sz = zero(T)
    if active
        b1, b2, b3, t1, t2, t3 = @inbounds _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3)
        idxr = _MTGlobIdx(b1, b2, b3, K1, K2, K3, K1 * K2)
        sx = _mt_val_dot(ex, idxr, st, t1, t2, t3); sy = _mt_val_dot(ey, idxr, st, t1, t2, t3)
        sz = _mt_val_dot(ez, idxr, st, t1, t2, t3); ENERGY && (phi = _mt_val_dot(pot, idxr, st, t1, t2, t3))
    end
    _mt_write_ik_out!(fx, fy, fz, nothing, 0.0f0, Epot, nothing, Int32(0), i, qi, active, phi, sx, sy, sz, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end

# --- 6. Host/GPU Launchers (`midtown_spread!`, `midtown_gather!`, `midtown_gather_ik!`, Dual) ---

@inline function _mt_smem_meta(::Type{T}, N::Int, rx, perm, posq, bc, nsmax::Integer, mesh::NTuple{3,Int}) where {T}
    ns = nsmax > 0 ? Int(nsmax) : (perm !== nothing ? cld(length(perm), 64) : cld(length(posq), 64))
    bc_use = (bc !== nothing && length(bc[1]) >= ns) ? (bc[1], bc[2], bc[3]) : nothing
    Na = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = T === Float64 ? 1331 : (N == 88 ? 2560 : ((tr = _p4_single_tile_tier(Na, mesh...)) == 1 ? 1280 : (tr == 2 ? 1536 : 1792)))
    return ns, bc_use, cap
end
@inline _mt_dispatch_cap(f, cap::Int) = cap == 1280 ? f(Val(1280)) : cap == 1331 ? f(Val(1331)) : cap == 1536 ? f(Val(1536)) : cap == 1792 ? f(Val(1792)) : f(Val(2560))

function _mt_launch_spread!(grid_q, grid_d, rx, ry, rz, q, s6, order_or_perm, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil{N,T}, ::Val{DUAL};
                            nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing, nsmax::Integer=0, smem::Bool=true) where {N,T,DUAL}
    K1, K2, K3 = Int32.(mesh)
    if !(grid_q isa CuArray)
        inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv(box, eltype(rx), T); k1k2 = K1 * K2
        for t in 1:length(rx)
            i = order_or_perm === nothing ? t : Int(order_or_perm[t]); i == 0 && continue
            qi = T(q[i]); s6i = DUAL ? T(s6[i]) : zero(T); (qi == zero(T) && s6i == zero(T)) && continue
            b1, b2, b3, t1, t2, t3 = _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3)
            idxr = _MTGlobIdx(b1, b2, b3, K1, K2, K3, k1k2)
            qi != zero(T) && _mt_spread_nodes!(grid_q, idxr, st, t1, t2, t3, qi, Val(:cpu)); DUAL && s6i != zero(T) && _mt_spread_nodes!(grid_d, idxr, st, t1, t2, t3, s6i, Val(:cpu))
        end
        return nothing
    end
    gq_v = vec(grid_q); gd_v = DUAL ? vec(grid_d) : nothing
    if smem && nsup !== nothing
        ns, bc_use, cap = _mt_smem_meta(T, N, rx, order_or_perm, posq, bc, nsmax, mesh); ns == 0 && return nothing
        _mt_dispatch_cap(cap) do vc
            k = @cuda launch=false _mt_spread_smem_kernel!(gq_v, gd_v, posq, s6_slot, rx, ry, rz, q, s6, order_or_perm, nsup, box, K1, K2, K3, st, bc_use, vc, Val(DUAL))
            _configure_mesh_smem!(k); k(gq_v, gd_v, posq, s6_slot, rx, ry, rz, q, s6, order_or_perm, nsup, box, K1, K2, K3, st, bc_use, vc, Val(DUAL); threads=64, blocks=ns)
        end
        return nothing
    end
    n = Int32(order_or_perm === nothing ? length(rx) : length(order_or_perm)); n == Int32(0) && return nothing
    @cuda threads=128 blocks=cld(Int(n), 128) _mt_spread_glob_kernel!(gq_v, gd_v, rx, ry, rz, q, s6, order_or_perm, n, box, K1, K2, K3, st, Val(DUAL))
    return nothing
end
"""`midtown_spread!(grid, rx, ry, rz, q, order_or_perm, box, mesh, stencil; ...)`: zero-spill 32/56/88 Midtown CubeS spread."""
midtown_spread!(grid, rx, ry, rz, q, order_or_perm, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil; kwargs...) = _mt_launch_spread!(grid, nothing, rx, ry, rz, q, nothing, order_or_perm, box, mesh, st, Val(false); kwargs...)
"""`midtown_dual_spread!(grid_q, grid_d, rx, ry, rz, q, s6, order_or_perm, box, mesh, stencil; ...)`: co-gridded dual `(q, s6)` Midtown CubeS spread."""
midtown_dual_spread!(grid_q, grid_d, rx, ry, rz, q, s6, order_or_perm, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil; kwargs...) = _mt_launch_spread!(grid_q, grid_d, rx, ry, rz, q, s6, order_or_perm, box, mesh, st, Val(true); kwargs...)

function _mt_launch_gather_ad!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, grid_q, grid_d, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil{N,T}, ::Val{DUAL};
                               nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing, nsmax::Integer=0, bgq_v::Real=0.0, bgd_v::Real=0.0,
                               compute_energy::Bool=false, set::Bool=false, f_scale=nothing, fc_out=nothing, fc_scale::Real=0.0, smem::Bool=true, launch::Bool=true) where {N,T,DUAL}
    K1, K2, K3 = Int32.(mesh); ev = Val(compute_energy); sv = Val(set)
    if !(grid_q isa CuArray)
        launch || return nothing
        Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3)); inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, eltype(rx), T); k1k2 = K1 * K2
        for t in 1:length(rx)
            i = order_or_perm === nothing ? Int32(t) : Int32(order_or_perm[t]); i == Int32(0) && continue
            qi = T(q[i]); s6i = DUAL ? T(s6[i]) : zero(T); hq = qi != zero(T); hd = DUAL && (s6i != zero(T)); active = hq | hd
            b1, b2, b3, t1, t2, t3 = active ? _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3) : (Int32(0), Int32(0), Int32(0), zero(T), zero(T), zero(T))
            acc0, gx, gy, gz = active ? _mt_ad_eval_pair(grid_q, grid_d, _MTGlobIdx(b1, b2, b3, K1, K2, K3, k1k2), st, t1, t2, t3, qi, s6i, hq, hd, ev, Val(DUAL)) : (zero(T), zero(T), zero(T), zero(T))
            DUAL ? _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, active, gx, gy, gz, acc0, K1, K2, K3, T(Lx_b), T(Ly_b), T(Lz_b), inv_Lx, inv_Ly, inv_Lz, Float64(bgq_v), Float64(bgd_v), f_scale, ev, sv) :
                   _write_single_gather_out!(fx, fy, fz, Epot, i, qi, acc0, gx, gy, gz, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, Float64(bgq_v), f_scale, ev, sv)
        end
        return nothing
    end
    gq_v = _maybe_cpasync_grid(vec(grid_q), K1); gd_v = DUAL ? _maybe_cpasync_grid(vec(grid_d), K1) : nothing
    if smem && nsup !== nothing
        ns, bc_use, cap = _mt_smem_meta(T, N, rx, order_or_perm, posq, bc, nsmax, mesh); ns == 0 && return nothing
        fcs = fc_out === nothing ? 0.0f0 : _resolve_fc_scale(fc_out, fc_scale); perm_u = (fc_out !== nothing && posq !== nothing && !compute_energy) ? nothing : order_or_perm
        _mt_dispatch_cap(cap) do vc
            k = @cuda launch=false _mt_gather_ad_smem_kernel!(fx, fy, fz, fc_out, fcs, Epot, posq, s6_slot, rx, ry, rz, q, s6, perm_u, nsup, gq_v, gd_v, box, K1, K2, K3, st, bc_use, Float64(bgq_v), Float64(bgd_v), vc, ev, sv, Val(DUAL), f_scale)
            _configure_mesh_smem!(k); launch && k(fx, fy, fz, fc_out, fcs, Epot, posq, s6_slot, rx, ry, rz, q, s6, perm_u, nsup, gq_v, gd_v, box, K1, K2, K3, st, bc_use, Float64(bgq_v), Float64(bgd_v), vc, ev, sv, Val(DUAL), f_scale; threads=64, blocks=ns)
        end
        return nothing
    end
    n = Int32(order_or_perm === nothing ? length(rx) : length(order_or_perm)); n == Int32(0) && return nothing
    k = @cuda launch=false _mt_gather_ad_glob_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, n, vec(grid_q), DUAL ? vec(grid_d) : nothing, box, K1, K2, K3, st, Float64(bgq_v), Float64(bgd_v), ev, sv, Val(DUAL), f_scale)
    launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, n, vec(grid_q), DUAL ? vec(grid_d) : nothing, box, K1, K2, K3, st, Float64(bgq_v), Float64(bgd_v), ev, sv, Val(DUAL), f_scale; threads=128, blocks=cld(Int(n), 128))
    return nothing
end
"""`midtown_gather!(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, grid, box, mesh, stencil; ...)`: AD Midtown CubeS gather."""
midtown_gather!(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, grid, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil; bg_v::Real=0.0, kwargs...) = _mt_launch_gather_ad!(fx, fy, fz, Epot, rx, ry, rz, q, nothing, order_or_perm, grid, nothing, box, mesh, st, Val(false); bgq_v=bg_v, kwargs...)
"""`midtown_dual_gather!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, grid_q, grid_d, box, mesh, stencil; ...)`: co-gridded dual `(q, s6)` AD gather."""
midtown_dual_gather!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, grid_q, grid_d, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil; kwargs...) = _mt_launch_gather_ad!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order_or_perm, grid_q, grid_d, box, mesh, st, Val(true); kwargs...)

"""`midtown_gather_ik!(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, ex, ey, ez, pot, box, mesh, stencil; ...)`: IK field-grid Midtown CubeS gather."""
function midtown_gather_ik!(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, ex, ey, ez, pot, box, mesh::NTuple{3,Int}, st::AbstractMidtownCubeSStencil{N,T};
                            nsup=nothing, posq=nothing, bc=nothing, nsmax::Integer=0, bg_v::Real=0.0, compute_energy::Bool=false, set::Bool=false,
                            f_scale=nothing, fc_out=nothing, fc_scale::Real=0.0, smem::Bool=true, launch::Bool=true) where {N,T}
    K1, K2, K3 = Int32.(mesh); ev = Val(compute_energy); sv = Val(set)
    if !(ex isa CuArray)
        launch || return nothing
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, eltype(rx), T); k1k2 = K1 * K2
        for t in 1:length(rx)
            i = order_or_perm === nothing ? Int32(t) : Int32(order_or_perm[t]); i == Int32(0) && continue
            qi = T(q[i]); active = qi != zero(T); phi = sx = sy = sz = zero(T)
            if active
                b1, b2, b3, t1, t2, t3 = _mt_cell3(st, rx[i], ry[i], rz[i], inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3); idxr = _MTGlobIdx(b1, b2, b3, K1, K2, K3, k1k2)
                sx = _mt_val_dot(ex, idxr, st, t1, t2, t3); sy = _mt_val_dot(ey, idxr, st, t1, t2, t3); sz = _mt_val_dot(ez, idxr, st, t1, t2, t3); compute_energy && (phi = _mt_val_dot(pot, idxr, st, t1, t2, t3))
            end
            _mt_write_ik_out!(fx, fy, fz, nothing, 0.0f0, Epot, nothing, Int32(0), i, qi, active, phi, sx, sy, sz, inv_Lx, inv_Ly, inv_Lz, Float64(bg_v), f_scale, ev, sv)
        end
        return nothing
    end
    ex_v = _maybe_cpasync_grid(vec(ex), K1); ey_v = _maybe_cpasync_grid(vec(ey), K1); ez_v = _maybe_cpasync_grid(vec(ez), K1); pot_v = compute_energy ? _maybe_cpasync_grid(vec(pot), K1) : nothing
    if smem && nsup !== nothing
        ns, bc_use, cap = _mt_smem_meta(T, N, rx, order_or_perm, posq, bc, nsmax, mesh); ns == 0 && return nothing
        fcs = fc_out === nothing ? 0.0f0 : _resolve_fc_scale(fc_out, fc_scale); perm_u = (fc_out !== nothing && posq !== nothing && !compute_energy) ? nothing : order_or_perm
        _mt_dispatch_cap(cap) do vc
            k = @cuda launch=false _mt_gather_ik_smem_kernel!(fx, fy, fz, fc_out, fcs, Epot, posq, rx, ry, rz, q, perm_u, nsup, ex_v, ey_v, ez_v, pot_v, box, K1, K2, K3, st, bc_use, Float64(bg_v), vc, ev, sv, f_scale)
            _configure_mesh_smem!(k); launch && k(fx, fy, fz, fc_out, fcs, Epot, posq, rx, ry, rz, q, perm_u, nsup, ex_v, ey_v, ez_v, pot_v, box, K1, K2, K3, st, bc_use, Float64(bg_v), vc, ev, sv, f_scale; threads=64, blocks=ns)
        end
        return nothing
    end
    n = Int32(order_or_perm === nothing ? length(rx) : length(order_or_perm)); n == Int32(0) && return nothing
    k = @cuda launch=false _mt_gather_ik_glob_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, n, vec(ex), vec(ey), vec(ez), compute_energy ? vec(pot) : nothing, box, K1, K2, K3, st, Float64(bg_v), ev, sv, f_scale)
    launch && k(fx, fy, fz, Epot, rx, ry, rz, q, order_or_perm, n, vec(ex), vec(ey), vec(ez), compute_energy ? vec(pot) : nothing, box, K1, K2, K3, st, Float64(bg_v), ev, sv, f_scale; threads=128, blocks=cld(Int(n), 128))
    return nothing
end
