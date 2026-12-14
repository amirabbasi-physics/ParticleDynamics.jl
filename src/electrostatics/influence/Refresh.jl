# =========================
#   Host setup & device-resident NPT influence refresh
# =========================

"""
    compute_influence!(G, Vc, spec, mesh, box, C)

Fill the influence function `G` and virial coefficients `Vc` (Float64 device
arrays on the half spectrum) for the given box. Called at setup and after any
box change; never during ordinary stepping.
"""
function compute_influence!(G::CuArray{Float64}, Vc::CuArray{Float64,2},
                            spec::ElectrostaticsSpec, mesh::NTuple{3,Int},
                            box::NTuple{3,Float64}, C::Float64)
    if spec.window isa MidtownCubeSWindow
        return midtown_optimal_influence!(G, Vc, spec, box; mesh=mesh, virial_mode=:full)
    end
    K1, K2, K3 = mesh
    nmodes = _octant_modes(K1, K2, K3)
    threads = 128
    blocks = cld(nmodes, threads)
    keep = Any[]                       # device arrays referenced by the launched kernel
    ewald = spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution,
                               :useries_deconvolution, :useries_factored, :useries_separable)
    nmax_q = ewald ? 0 : spec.alias_order
    spectral = if spec.split isa GaussianSplit
        GaussianSpectral(spec.split.alpha)
    elseif spec.split isa USeriesSplit
        useries_spectral(spec.split, Float64)
    else
        sp = spec.split::AnyProlateSplit
        kmax = _spectral_kmax_for_box(mesh, nmax_q, box)
        xq_h, wchi_h = _prolate_quadrature(sp, kmax)
        xq = CuArray(xq_h); wchi = CuArray(wchi_h)
        push!(keep, xq, wchi)
        ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
    end
    GC.@preserve keep begin
        if ewald
            D1 = CuArray(window_deconvolution(spec.window, K1))
            D2 = CuArray(window_deconvolution(spec.window, K2))
            D3 = CuArray(window_deconvolution(spec.window, K3))
            push!(keep, D1, D2, D3)
            @cuda threads=threads blocks=blocks _influence_ewald_kernel!(
                G, Vc, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral, Float64, Val(:full))
        else
            nmax = spec.alias_order
            U1 = CuArray(window_alias_table(spec.window, K1, nmax))
            U2 = CuArray(window_alias_table(spec.window, K2, nmax))
            U3 = CuArray(window_alias_table(spec.window, K3, nmax))
            push!(keep, U1, U2, U3)
            if spec.influence === :p3m_ik || spec.influence === :midtown_ik
                @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                    G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                    Int32(nmax), Val(true), Float64, Val(:full))
            else
                @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                    G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                    Int32(nmax), Val(false), Float64, Val(:full))
            end
        end
        CUDA.synchronize()                 # keep the referenced arrays alive until the kernel has run
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Device-resident refresh (device-resident barostat): the influence function
# and virial coefficients at the box held in a run's device geometry vector, written
# straight into the solver's G and Vc. The window tables and the prolate quadrature
# live on `s.influence_cache` built once, so a refresh allocates nothing, never touches
# the host and can be captured in a step graph.

@inline function _stream_is_capturing()
    if isdefined(CUDA, :is_capturing)
        return CUDA.is_capturing(CUDA.stream())
    elseif isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :is_capturing)
        return CUDA.CUDACore.is_capturing(CUDA.stream())
    end
    return false
end

"""Ensure the cached device spectral table covers `box`; rebuilds on host if an
anisotropic NPT compression shrank any axis past the table domain. Returns `true`
if the table was rebuilt (captured CUDA graphs should be refreshed)."""
function ensure_influence_table!(s, box::NTuple{3,<:Real})
    s.ws isa BccMeshWorkspace && return _ensure_bcc_influence_table!(s, box)
    _is_useries_special_influence(s.spec.influence) && return false
    c = _influence_tables(s)
    isinf(c.kmax_table) && return false
    boxF = ntuple(d -> Float64(box[d]), 3)
    kneed = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), boxF)
    1.02 * kneed <= c.kmax_table && return false
    s.influence_cache = _build_influence_entry(s, boxF, 0.70)
    return true
end

function ensure_influence_table!(s, box::Definitions.TriclinicBox3)
    s.ws isa BccMeshWorkspace && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic NPT requires lattice=:sc."))
    c = _influence_tables(s)
    isinf(c.kmax_table) && return false
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    h1, h2, h3 = Definitions.triclinic_perp_heights(b64)
    korth = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), (h1, h2, h3))
    kneed = isdefined(@__MODULE__, :_spectral_kmax_for_triclinic) ?
            _spectral_kmax_for_triclinic(s.ws.mesh, Int(c.nmax), b64) : korth
    1.02 * kneed <= c.kmax_table && return false
    scale = korth / max(korth, 1.05 * kneed)
    s.influence_cache = _build_influence_entry(s, (h1 * scale, h2 * scale, h3 * scale), 0.70)
    return true
end

function _dispatch_device_influence!(s, geom, c, ::Val{VMODE}, launch::Bool, G_out=s.ws.G, Vc_out=s.ws.Vc) where {VMODE}
    if c isa MidtownInfluenceCache
        return midtown_device_influence!(G_out, Vc_out, c, geom, Float64(s.C); launch, virial_mode=VMODE)
    end
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = _octant_modes(K1, K2, K3); threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables
    R = eltype(G_out)
    K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    C64 = Float64(s.C)
    if spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution,
                          :useries_deconvolution, :useries_factored, :useries_separable)
        _launch_influence_ewald!(G_out, Vc_out, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(VMODE), launch, threads, blocks)
    elseif spec.influence === :p3m_ik || spec.influence === :midtown_ik
        _launch_influence_alias!(G_out, Vc_out, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(true), R, Val(VMODE), launch, threads, blocks)
    elseif c.c2fast
        _launch_influence_c2fast!(G_out, Vc_out, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, Val(VMODE), launch, threads, blocks)
    else
        _launch_influence_alias!(G_out, Vc_out, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(false), R, Val(VMODE), launch, threads, blocks)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Device-resident BCC NPT influence refresh (zero host round-trip, graph-safe)
# ---------------------------------------------------------------------------

@inline function _bcc_hermite_both(tbl, t::F) where {F<:AbstractFloat}
    !(t >= zero(F)) && return zero(F), zero(F)
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= unsafe_trunc(Int32, length(tbl) - 1)) && return zero(F), zero(F)
    th = t - F(j); tbl_c = _const_ro(tbl)
    @inbounds (p0 = tbl_c[j + Int32(1)]; p1 = tbl_c[j + Int32(2)])
    c0 = p0[1]; d0 = p0[2]; c1 = p1[1]; d1 = p1[2]; dc = c1 - c0
    a2 = muladd(F(3), dc, -muladd(F(2), d0, d1))
    a3 = muladd(F(-2), dc, d0 + d1)
    v = muladd(th, muladd(th, muladd(th, a3, a2), d0), c0)
    dv = muladd(th, muladd(F(3) * th, a3, F(2) * a2), d0)
    return v, dv
end

@inline function _bcc_hermite_val(tbl, t::F) where {F<:AbstractFloat}
    !(t >= zero(F)) && return zero(F)
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= unsafe_trunc(Int32, length(tbl) - 1)) && return zero(F)
    th = t - F(j); tbl_c = _const_ro(tbl)
    @inbounds (p0 = tbl_c[j + Int32(1)]; p1 = tbl_c[j + Int32(2)])
    c0 = p0[1]; d0 = p0[2]; c1 = p1[1]; d1 = p1[2]; dc = c1 - c0
    a2 = muladd(F(3), dc, -muladd(F(2), d0, d1))
    a3 = muladd(F(-2), dc, d0 + d1)
    return muladd(th, muladd(th, muladd(th, a3, a2), d0), c0)
end

function _build_bcc_influence_host_tables(sp, mesh::NTuple{3,Int}, box_ref::NTuple{3,Float64},
                                          shrink_margin::Float64, ::Type{T}) where {T<:AbstractFloat}
    N1, N2, N3 = mesh; M = sp.alias_order; rc = sp.cutoff
    lmin = ntuple(d -> min(box_ref[d], max(2.0 * rc, shrink_margin * box_ref[d])), Val(3))
    kmax = _spectral_kmax_for_box(mesh, M, lmin)
    du = T === Float32 ? 0.05 : 0.01
    n = ceil(Int, rc * kmax / du) + 4
    tbl = Vector{NTuple{2,T}}(undef, n)
    is_coul = sp isa BccCoulombSplit
    use_sf = is_coul && ((sp.water_weight > 0.0) || (sp.target_water > 0.0))
    sf_tbl = Vector{NTuple{2,T}}(undef, use_sf ? n : 1)
    sf_tbl[1] = (one(T), zero(T))
    if is_coul
        leg = sp.leg
        @inbounds for j in 1:n
            u = (j - 1) * du
            J, dJ = _bcc_hankel_both(u); ch = 0.0; dch = 0.0
            for d in 1:_BCC_B; ch += leg[d] * J[d]; dch += leg[d] * dJ[d]; end
            tbl[j] = (T(ch), T(dch * du))
            if use_sf
                k = u / rc; a1 = k * sp.roh; a2 = k * sp.rhh
                ds1 = abs(a1) < 1e-6 ? (-a1 / 3.0) : ((a1 * cos(a1) - sin(a1)) / (a1 * a1))
                ds2 = abs(a2) < 1e-6 ? (-a2 / 3.0) : ((a2 * cos(a2) - sin(a2)) / (a2 * a2))
                swc = 1.0 - (4.0 / 3.0) * _bcc_sinc(a1) + (1.0 / 3.0) * _bcc_sinc(a2)
                dswc = (-(4.0 / 3.0) * ds1 * (sp.roh / rc) + (1.0 / 3.0) * ds2 * (sp.rhh / rc)) * du
                sf_tbl[j] = (T(swc), T(dswc))
            end
        end
    else
        base = sp.base; inv_rc2 = 1.0 / (rc * rc)
        @inbounds for j in 1:n
            u = (j - 1) * du; k = u / rc
            g, gpk = _bcc_disp_spectral_host(base, k)
            tbl[j] = (T(g), T((u * gpk * inv_rc2) * du))
        end
    end
    _, wt1 = bcc_si4_spectrum(sp.window, N1; max_k=M * N1 + N1 ÷ 2)
    _, wt2 = bcc_si4_spectrum(sp.window, N2; max_k=M * N2 + N2 ÷ 2)
    _, wt3 = bcc_si4_spectrum(sp.window, N3; max_k=M * N3 + N3 ÷ 2)
    return (tbl=tbl, sf_tbl=sf_tbl, wt1=T.(wt1), wt2=T.(wt2), wt3=T.(wt3),
            rc_inv_du=T(rc / du), kmax_table=(n - 2) * du / rc, nmax=Int32(M),
            is_coul=is_coul, use_sf=use_sf,
            ww=is_coul ? T(sp.water_weight) : zero(T), tw=is_coul ? T(sp.target_water) : zero(T))
end

function _build_bcc_influence_entry(s, box_ref::NTuple{3,Float64}, shrink_margin::Float64)
    T = eltype(s.ws.G_plus)
    h = _build_bcc_influence_host_tables(s.spec.split, s.ws.mesh, box_ref, shrink_margin, T)
    return (tbl=CuArray(h.tbl), sf_tbl=CuArray(h.sf_tbl),
            wt1=CuArray(h.wt1), wt2=CuArray(h.wt2), wt3=CuArray(h.wt3),
            rc_inv_du=h.rc_inv_du, kmax_table=h.kmax_table, nmax=h.nmax,
            is_coul=h.is_coul, use_sf=h.use_sf, ww=h.ww, tw=h.tw)
end

function _bcc_influence_tables(s)
    c = s.influence_cache
    if c === nothing
        c = _build_bcc_influence_entry(s, s.box, 0.45)
        s.influence_cache = c
    end
    return c
end

function _ensure_bcc_influence_table!(s, box::NTuple{3,<:Real})
    c = _bcc_influence_tables(s)
    boxF = ntuple(d -> Float64(box[d]), Val(3))
    kneed = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), boxF)
    1.02 * kneed <= c.kmax_table && return false
    s.influence_cache = _build_bcc_influence_entry(s, boxF, 0.70)
    return true
end

function _bcc_device_influence_half_kernel!(Gp::CuDeviceVector{T}, Gm::CuDeviceVector{T},
                                            Vp::CuDeviceMatrix{T}, Vm::CuDeviceMatrix{T},
                                            wt1::CuDeviceVector{T}, wt2::CuDeviceVector{T}, wt3::CuDeviceVector{T},
                                            tbl::CuDeviceVector{NTuple{2,T}}, sf_tbl::CuDeviceVector{NTuple{2,T}},
                                            rc_inv_du::T, ww::T, tw::T, C_val::T, geom,
                                            N1::Int32, N2::Int32, N3::Int32, M::Int32,
                                            ::Val{IS_COUL}, ::Val{USE_SF}, ::Val{VMODE}) where {T,IS_COUL,USE_SF,VMODE}
    H1 = N1 >> Int32(1); D1 = H1 + Int32(1); H2 = N2 >> Int32(1); H3 = N3 >> Int32(1)
    nhalf = D1 * N2 * N3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > nhalf && return
    wt1 = _const_ro(wt1); wt2 = _const_ro(wt2); wt3 = _const_ro(wt3); geom = _const_ro(geom)
    idx0 = idx - Int32(1)
    q_d = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx0), reinterpret(UInt32, D1)))
    ix = idx0 - q_d * D1
    iz = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, q_d), reinterpret(UInt32, N2)))
    iy = q_d - iz * N2
    ox = ix; oy = ifelse(iy <= H2, iy, N2 - iy); oz = ifelse(iz <= H3, iz, N3 - iz)
    if (ox == Int32(0)) & (oy == Int32(0)) & (oz == Int32(0))
        @inbounds (Gp[idx] = zero(T); Gm[idx] = zero(T))
        if VMODE !== :none
            @inbounds for c in Int32(1):Int32(6); Vp[c, idx] = zero(T); Vm[c, idx] = zero(T); end
        end
        return
    end
    @inbounds L1, L2, L3 = map(T, Definitions.box_lengths(geom, Val(3)))
    st1 = T(2.0 * pi) / L1; st2 = T(2.0 * pi) / L2; st3 = T(2.0 * pi) / L3
    CoverV = C_val / (L1 * L2 * L3)
    Ap1 = zero(T); Bp1 = zero(T); Cp1 = zero(T); Ap2 = zero(T); Bp2 = zero(T); Cp2 = zero(T)
    av11 = zero(T); av12 = zero(T); av13 = zero(T); av14 = zero(T); av15 = zero(T); av16 = zero(T)
    cv11 = zero(T); cv12 = zero(T); cv13 = zero(T); cv14 = zero(T); cv15 = zero(T); cv16 = zero(T)
    av21 = zero(T); av22 = zero(T); av23 = zero(T); av24 = zero(T); av25 = zero(T); av26 = zero(T)
    cv21 = zero(T); cv22 = zero(T); cv23 = zero(T); cv24 = zero(T); cv25 = zero(T); cv26 = zero(T)
    for kk in -M:M, jj in -M:M, ii in -M:M
        u = ox + N1 * ii; v = oy + N2 * jj; widx = oz + N3 * kk
        q1 = T(u) * st1; q2 = T(v) * st2; q3 = T(widx) * st3
        qq = muladd(q1, q1, muladd(q2, q2, q3 * q3))
        qq == zero(T) && continue
        kr = sqrt(qq); t = kr * rc_inv_du
        @inbounds p = wt1[abs(u) + Int32(1)] * wt2[abs(v) + Int32(1)] * wt3[abs(widx) + Int32(1)]
        if USE_SF
            swc = _bcc_hermite_val(sf_tbl, t)
            src = muladd(ww, swc, one(T) - ww); dst = muladd(tw, swc, one(T) - tw)
        else
            src = one(T); dst = one(T)
        end
        if IS_COUL
            if VMODE === :none
                gk2 = T(4.0 * pi) * _bcc_hermite_val(tbl, t); hfac = zero(T)
            else
                cv_t, dc_t = _bcc_hermite_both(tbl, t); gk2 = T(4.0 * pi) * cv_t; hfac = (T(4.0 * pi) * (dc_t * rc_inv_du)) / kr
            end
        else
            if VMODE === :none
                gk2 = _bcc_hermite_val(tbl, t) * qq; hfac = zero(T)
            else
                gv_t, dg_t = _bcc_hermite_both(tbl, t); gk2 = gv_t * qq; hfac = muladd(kr, dg_t * rc_inv_du, T(2) * gv_t)
            end
        end
        wsrc = p * src; wdst = p * dst; ap_t = wsrc * dst * gk2; cp_t = wdst * qq
        h_t = wsrc * dst * hfac; hc_t = T(2) * wdst
        if ((ii + jj + kk) & Int32(1)) == Int32(0)
            Bp1 += wsrc; Cp1 += cp_t; Ap1 += ap_t
            if VMODE === :trace
                av11 = muladd(h_t, qq, av11); cv11 = muladd(hc_t, qq, cv11)
            elseif VMODE === :full
                q11 = q1 * q1; q22 = q2 * q2; q33 = q3 * q3; q12 = q1 * q2; q13 = q1 * q3; q23 = q2 * q3
                av11 = muladd(h_t, q11, av11); av12 = muladd(h_t, q22, av12); av13 = muladd(h_t, q33, av13)
                av14 = muladd(h_t, q12, av14); av15 = muladd(h_t, q13, av15); av16 = muladd(h_t, q23, av16)
                cv11 = muladd(hc_t, q11, cv11); cv12 = muladd(hc_t, q22, cv12); cv13 = muladd(hc_t, q33, cv13)
                cv14 = muladd(hc_t, q12, cv14); cv15 = muladd(hc_t, q13, cv15); cv16 = muladd(hc_t, q23, cv16)
            end
        else
            Bp2 += wsrc; Cp2 += cp_t; Ap2 += ap_t
            if VMODE === :trace
                av21 = muladd(h_t, qq, av21); cv21 = muladd(hc_t, qq, cv21)
            elseif VMODE === :full
                q11 = q1 * q1; q22 = q2 * q2; q33 = q3 * q3; q12 = q1 * q2; q13 = q1 * q3; q23 = q2 * q3
                av21 = muladd(h_t, q11, av21); av22 = muladd(h_t, q22, av22); av23 = muladd(h_t, q33, av23)
                av24 = muladd(h_t, q12, av24); av25 = muladd(h_t, q13, av25); av26 = muladd(h_t, q23, av26)
                cv21 = muladd(hc_t, q11, cv21); cv22 = muladd(hc_t, q22, cv22); cv23 = muladd(hc_t, q33, cv23)
                cv24 = muladd(hc_t, q12, cv24); cv25 = muladd(hc_t, q13, cv25); cv26 = muladd(hc_t, q23, cv26)
            end
        end
    end
    den1 = Bp1 * Cp1; ok1 = den1 > T(1e-24); f1 = ok1 ? (CoverV / den1) : zero(T); gp = f1 * Ap1; r1 = ok1 ? (gp / Cp1) : zero(T)
    den2 = Bp2 * Cp2; ok2 = den2 > T(1e-24); f2 = ok2 ? (CoverV / den2) : zero(T); gm = f2 * Ap2; r2 = ok2 ? (gm / Cp2) : zero(T)
    ev1 = (N1 & Int32(1)) == Int32(0); ev2 = (N2 & Int32(1)) == Int32(0); ev3 = (N3 & Int32(1)) == Int32(0)
    ny1 = ev1 & (ix == H1); ny2 = ev2 & (iy == H2); ny3 = ev3 & (iz == H3)
    sw = ((ix == Int32(0)) | ny1) & (((Int32(ny1) + Int32(ny2) + Int32(ny3)) & Int32(1)) == Int32(1))
    gavg = T(0.5) * (gp + gm)
    @inbounds (Gp[idx] = sw ? gavg : gp; Gm[idx] = sw ? gavg : gm)
    if VMODE === :trace
        vt1 = ok1 ? (gp + (f1 * av11 - r1 * cv11) * T(1.0 / 3.0)) : zero(T)
        vt2 = ok2 ? (gm + (f2 * av21 - r2 * cv21) * T(1.0 / 3.0)) : zero(T)
        vta = T(0.5) * (vt1 + vt2); vp_v = sw ? vta : vt1; vm_v = sw ? vta : vt2
        @inbounds begin
            Vp[1, idx] = vp_v; Vp[2, idx] = vp_v; Vp[3, idx] = vp_v; Vp[4, idx] = zero(T); Vp[5, idx] = zero(T); Vp[6, idx] = zero(T)
            Vm[1, idx] = vm_v; Vm[2, idx] = vm_v; Vm[3, idx] = vm_v; Vm[4, idx] = zero(T); Vm[5, idx] = zero(T); Vm[6, idx] = zero(T)
        end
    elseif VMODE === :full
        sy = iy <= H2 ? one(T) : -one(T); sz = iz <= H3 ? one(T) : -one(T)
        vp1 = ok1 ? (gp + f1 * av11 - r1 * cv11) : zero(T); vm1 = ok2 ? (gm + f2 * av21 - r2 * cv21) : zero(T)
        vp2 = ok1 ? (gp + f1 * av12 - r1 * cv12) : zero(T); vm2 = ok2 ? (gm + f2 * av22 - r2 * cv22) : zero(T)
        vp3 = ok1 ? (gp + f1 * av13 - r1 * cv13) : zero(T); vm3 = ok2 ? (gm + f2 * av23 - r2 * cv23) : zero(T)
        vp4 = (ok1 & !(ny1 | ny2)) ? sy * (f1 * av14 - r1 * cv14) : zero(T)
        vm4 = (ok2 & !(ny1 | ny2)) ? sy * (f2 * av24 - r2 * cv24) : zero(T)
        vp5 = (ok1 & !(ny1 | ny3)) ? sz * (f1 * av15 - r1 * cv15) : zero(T)
        vm5 = (ok2 & !(ny1 | ny3)) ? sz * (f2 * av25 - r2 * cv25) : zero(T)
        vp6 = (ok1 & !(ny2 | ny3)) ? (sy * sz) * (f1 * av16 - r1 * cv16) : zero(T)
        vm6 = (ok2 & !(ny2 | ny3)) ? (sy * sz) * (f2 * av26 - r2 * cv26) : zero(T)
        if sw
            a1 = T(0.5) * (vp1 + vm1); a2 = T(0.5) * (vp2 + vm2); a3 = T(0.5) * (vp3 + vm3)
            a4 = T(0.5) * (vp4 + vm4); a5 = T(0.5) * (vp5 + vm5); a6 = T(0.5) * (vp6 + vm6)
            vp1 = a1; vm1 = a1; vp2 = a2; vm2 = a2; vp3 = a3; vm3 = a3
            vp4 = a4; vm4 = a4; vp5 = a5; vm5 = a5; vp6 = a6; vm6 = a6
        end
        @inbounds begin
            Vp[1, idx] = vp1; Vp[2, idx] = vp2; Vp[3, idx] = vp3; Vp[4, idx] = vp4; Vp[5, idx] = vp5; Vp[6, idx] = vp6
            Vm[1, idx] = vm1; Vm[2, idx] = vm2; Vm[3, idx] = vm3; Vm[4, idx] = vm4; Vm[5, idx] = vm5; Vm[6, idx] = vm6
        end
    end
    return
end

function _bcc_build_green_kernel!(green_nat::CuDeviceVector{NTuple{2,T}}, green_packed::CuDeviceVector{NTuple{2,T}},
                                  Gp::CuDeviceVector{T}, Gm::CuDeviceVector{T},
                                  ph1::CuDeviceVector{ComplexF64}, ph2::CuDeviceVector{ComplexF64}, ph3::CuDeviceVector{ComplexF64},
                                  N1::Int32, N2::Int32, N3::Int32, ::Val{R}, ::Val{S}) where {T,R,S}
    n3 = N1 * N2 * N3; H1 = N1 >> Int32(1); D1 = H1 + Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > n3 && return
    Gp = _const_ro(Gp); Gm = _const_ro(Gm); ph1 = _const_ro(ph1); ph2 = _const_ro(ph2); ph3 = _const_ro(ph3)
    idx0 = idx - Int32(1)
    q1 = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx0), reinterpret(UInt32, N1)))
    ix = idx0 - q1 * N1
    iz = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, q1), reinterpret(UInt32, N2)))
    iy = q1 - iz * N2
    flip = ix > H1
    kx = ifelse(flip, N1 - ix, ix)
    ky = ifelse(flip & (iy != Int32(0)), N2 - iy, iy)
    kz = ifelse(flip & (iz != Int32(0)), N3 - iz, iz)
    hidx = kx + D1 * (ky + N2 * kz) + Int32(1)
    @inbounds begin
        a = Float64(Gp[hidx]); b = Float64(Gm[hidx])
        ph = ph1[kx + Int32(1)] * ph2[ky + Int32(1)] * ph3[kz + Int32(1)]
        rv = 0.5 * (a + b); d = 0.5 * (a - b); hr = d * real(ph); hi = d * imag(ph)
        green_nat[idx] = (T(rv + ifelse(flip, -hi, hi)), T(hr))
    end
    if R > 0
        zb = ix; xb = iz; yb = iy
        fx = _bcc_frequency(Val(R), Val(S), xb); fy = _bcc_frequency(Val(R), Val(S), yb); fz = _bcc_frequency(Val(R), Val(S), zb)
        flp = fx > H1
        px = ifelse(flp, N1 - fx, fx)
        py = ifelse(flp & (fy != Int32(0)), N1 - fy, fy)
        pz = ifelse(flp & (fz != Int32(0)), N1 - fz, fz)
        phidx = px + D1 * (py + N1 * pz) + Int32(1)
        @inbounds begin
            pa = Float64(Gp[phidx]); pb = Float64(Gm[phidx])
            pph = ph1[px + Int32(1)] * ph2[py + Int32(1)] * ph3[pz + Int32(1)]
            prv = 0.5 * (pa + pb); pd = 0.5 * (pa - pb); phr = pd * real(pph); phi = pd * imag(pph)
            green_packed[idx] = (T(prv + ifelse(flp, -phi, phi)), T(phr))
        end
    end
    return
end

function _launch_bcc_build_green!(ws, launch::Bool)
    N1, N2, N3 = Int32.(ws.mesh); thr = 256; blk = cld(Int(N1 * N2 * N3), thr)
    fp = ws.fft_plan
    if fp === nothing
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(0), Val(0))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(0), Val(0); threads=thr, blocks=blk)
    elseif fp.N == 16
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(1), Val(16))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(1), Val(16); threads=thr, blocks=blk)
    elseif fp.N == 24
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(3), Val(8))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(3), Val(8); threads=thr, blocks=blk)
    elseif fp.N == 32
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(1), Val(32))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(1), Val(32); threads=thr, blocks=blk)
    elseif fp.N == 40
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(5), Val(8))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(5), Val(8); threads=thr, blocks=blk)
    else
        k = @cuda launch=false _bcc_build_green_kernel!(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(3), Val(16))
        launch && k(ws.green_nat, ws.green_packed, ws.G_plus, ws.G_minus, ws.ph1, ws.ph2, ws.ph3, N1, N2, N3, Val(3), Val(16); threads=thr, blocks=blk)
    end
    return nothing
end

function _launch_bcc_half_vmode!(ws, c, C_val, geom, ::Val{IS_COUL}, ::Val{USE_SF}, ::Val{VMODE}, launch::Bool) where {IS_COUL,USE_SF,VMODE}
    N1, N2, N3 = Int32.(ws.mesh); nhalf = Int((N1 >> Int32(1) + Int32(1)) * N2 * N3)
    thr = 256; blk = cld(nhalf, thr)
    k = @cuda launch=false _bcc_device_influence_half_kernel!(
        ws.G_plus, ws.G_minus, ws.Vc_plus, ws.Vc_minus, c.wt1, c.wt2, c.wt3, c.tbl, c.sf_tbl,
        c.rc_inv_du, c.ww, c.tw, C_val, geom, N1, N2, N3, c.nmax, Val(IS_COUL), Val(USE_SF), Val(VMODE))
    launch && k(ws.G_plus, ws.G_minus, ws.Vc_plus, ws.Vc_minus, c.wt1, c.wt2, c.wt3, c.tbl, c.sf_tbl,
                c.rc_inv_du, c.ww, c.tw, C_val, geom, N1, N2, N3, c.nmax, Val(IS_COUL), Val(USE_SF), Val(VMODE);
                threads=thr, blocks=blk)
    return nothing
end

# Out-of-place trial `green_packed` (or `green_nat` when `R == 0`) generator for BCC `MCOutOfPlace`:
# writes directly to `green_out` in 1 kernel launch without mutating live `ws` arrays.
function _bcc_device_green_out_kernel!(green_out::CuDeviceVector{NTuple{2,T}},
                                       wt1::CuDeviceVector{T}, wt2::CuDeviceVector{T}, wt3::CuDeviceVector{T},
                                       tbl::CuDeviceVector{NTuple{2,T}}, sf_tbl::CuDeviceVector{NTuple{2,T}},
                                       ph1::CuDeviceVector{ComplexF64}, ph2::CuDeviceVector{ComplexF64}, ph3::CuDeviceVector{ComplexF64},
                                       rc_inv_du::T, ww::T, tw::T, C_val::T, geom,
                                       N1::Int32, N2::Int32, N3::Int32, M::Int32,
                                       ::Val{R}, ::Val{S}, ::Val{IS_COUL}, ::Val{USE_SF}) where {T,R,S,IS_COUL,USE_SF}
    n3 = N1 * N2 * N3; H1 = N1 >> Int32(1); H2 = N2 >> Int32(1); H3 = N3 >> Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > n3 && return
    wt1 = _const_ro(wt1); wt2 = _const_ro(wt2); wt3 = _const_ro(wt3)
    tbl = _const_ro(tbl); sf_tbl = _const_ro(sf_tbl)
    ph1 = _const_ro(ph1); ph2 = _const_ro(ph2); ph3 = _const_ro(ph3); geom = _const_ro(geom)
    idx0 = idx - Int32(1)
    q1 = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, idx0), reinterpret(UInt32, N1)))
    ix = idx0 - q1 * N1
    iz = reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, q1), reinterpret(UInt32, N2)))
    iy = q1 - iz * N2
    if R > 0
        fx = _bcc_frequency(Val(R), Val(S), iz); fy = _bcc_frequency(Val(R), Val(S), iy); fz = _bcc_frequency(Val(R), Val(S), ix)
    else
        fx = ix; fy = iy; fz = iz
    end
    flp = fx > H1
    px = ifelse(flp, N1 - fx, fx)
    py = ifelse(flp & (fy != Int32(0)), N2 - fy, fy)
    pz = ifelse(flp & (fz != Int32(0)), N3 - fz, fz)
    ox = px; oy = ifelse(py <= H2, py, N2 - py); oz = ifelse(pz <= H3, pz, N3 - pz)
    if (ox == Int32(0)) & (oy == Int32(0)) & (oz == Int32(0))
        @inbounds green_out[idx] = (zero(T), zero(T))
        return
    end
    @inbounds L1, L2, L3 = map(T, Definitions.box_lengths(geom, Val(3)))
    st1 = T(2.0 * pi) / L1; st2 = T(2.0 * pi) / L2; st3 = T(2.0 * pi) / L3
    CoverV = C_val / (L1 * L2 * L3)
    Ap1 = zero(T); Bp1 = zero(T); Cp1 = zero(T); Ap2 = zero(T); Bp2 = zero(T); Cp2 = zero(T)
    for kk in -M:M, jj in -M:M, ii in -M:M
        u = ox + N1 * ii; v = oy + N2 * jj; widx = oz + N3 * kk
        q1v = T(u) * st1; q2v = T(v) * st2; q3v = T(widx) * st3
        qq = muladd(q1v, q1v, muladd(q2v, q2v, q3v * q3v))
        qq == zero(T) && continue
        t = sqrt(qq) * rc_inv_du
        @inbounds p = wt1[abs(u) + Int32(1)] * wt2[abs(v) + Int32(1)] * wt3[abs(widx) + Int32(1)]
        if USE_SF
            swc = _bcc_hermite_val(sf_tbl, t)
            src = muladd(ww, swc, one(T) - ww); dst = muladd(tw, swc, one(T) - tw)
        else
            src = one(T); dst = one(T)
        end
        gk2 = IS_COUL ? (T(4.0 * pi) * _bcc_hermite_val(tbl, t)) : (_bcc_hermite_val(tbl, t) * qq)
        wsrc = p * src; wdst = p * dst; ap_t = wsrc * dst * gk2; cp_t = wdst * qq
        if ((ii + jj + kk) & Int32(1)) == Int32(0)
            Bp1 += wsrc; Cp1 += cp_t; Ap1 += ap_t
        else
            Bp2 += wsrc; Cp2 += cp_t; Ap2 += ap_t
        end
    end
    den1 = Bp1 * Cp1; gp = den1 > T(1e-24) ? ((CoverV / den1) * Ap1) : zero(T)
    den2 = Bp2 * Cp2; gm = den2 > T(1e-24) ? ((CoverV / den2) * Ap2) : zero(T)
    ev1 = (N1 & Int32(1)) == Int32(0); ev2 = (N2 & Int32(1)) == Int32(0); ev3 = (N3 & Int32(1)) == Int32(0)
    ny1 = ev1 & (px == H1); ny2 = ev2 & (py == H2); ny3 = ev3 & (pz == H3)
    sw = ((px == Int32(0)) | ny1) & (((Int32(ny1) + Int32(ny2) + Int32(ny3)) & Int32(1)) == Int32(1))
    gavg = T(0.5) * (gp + gm)
    pa = Float64(sw ? gavg : gp); pb = Float64(sw ? gavg : gm)
    @inbounds pph = ph1[px + Int32(1)] * ph2[py + Int32(1)] * ph3[pz + Int32(1)]
    prv = 0.5 * (pa + pb); pd = 0.5 * (pa - pb); phr = pd * real(pph); phi = pd * imag(pph)
    @inbounds green_out[idx] = (T(prv + ifelse(flp, -phi, phi)), T(phr))
    return
end

function _launch_bcc_green_out!(green_out, ws, c, C_val, geom, ::Val{IS_COUL}, ::Val{USE_SF}, launch::Bool) where {IS_COUL,USE_SF}
    N1, N2, N3 = Int32.(ws.mesh); thr = 256; blk = cld(Int(N1 * N2 * N3), thr)
    fp = ws.fft_plan
    vR, vS = fp === nothing ? (Val(0), Val(0)) :
             (fp.N == 16 ? (Val(1), Val(16)) :
              fp.N == 24 ? (Val(3), Val(8))  :
              fp.N == 32 ? (Val(1), Val(32)) :
              fp.N == 40 ? (Val(5), Val(8))  : (Val(3), Val(16)))
    k = @cuda launch=false _bcc_device_green_out_kernel!(
        green_out, c.wt1, c.wt2, c.wt3, c.tbl, c.sf_tbl, ws.ph1, ws.ph2, ws.ph3,
        c.rc_inv_du, c.ww, c.tw, C_val, geom, N1, N2, N3, c.nmax, vR, vS, Val(IS_COUL), Val(USE_SF))
    launch && k(green_out, c.wt1, c.wt2, c.wt3, c.tbl, c.sf_tbl, ws.ph1, ws.ph2, ws.ph3,
                c.rc_inv_du, c.ww, c.tw, C_val, geom, N1, N2, N3, c.nmax, vR, vS, Val(IS_COUL), Val(USE_SF);
                threads=thr, blocks=blk)
    return nothing
end

function _bcc_device_influence!(s, geom; launch::Bool=true, virial_mode::Symbol=:full,
                                G_out=nothing, Vc_out=nothing, triclinic::Bool=false)
    triclinic && throw(ArgumentError("BCC lattice currently supports orthorhombic boxes; triclinic NPT requires lattice=:sc."))
    ws = s.ws; T = eltype(ws.G_plus)
    out_of_place = G_out !== nothing
    if out_of_place
        (G_out isa AbstractVector{NTuple{2,T}} && Vc_out === nothing) ||
            throw(ArgumentError("Out-of-place BCC influence requires G_out::AbstractVector{NTuple{2,$(T)}} (`green_packed`) and Vc_out=nothing."))
    elseif Vc_out !== nothing
        throw(ArgumentError("Out-of-place Vc_out is not supported for BccMeshWorkspace; pass Vc_out=nothing."))
    end
    c = _bcc_influence_tables(s)
    if launch && !_stream_is_capturing()
        if geom isa Tuple
            _ensure_bcc_influence_table!(s, geom) && (c = _bcc_influence_tables(s))
        else
            b = Array(view(geom, 1:3))
            _ensure_bcc_influence_table!(s, (Float64(b[1]), Float64(b[2]), Float64(b[3]))) && (c = _bcc_influence_tables(s))
        end
    end
    C_val = c.is_coul ? T(s.C) : T(-1.0)
    v_coul = c.is_coul ? Val(true) : Val(false)
    v_sf = c.use_sf ? Val(true) : Val(false)
    if out_of_place
        _launch_bcc_green_out!(G_out, ws, c, C_val, geom, v_coul, v_sf, launch)
        return nothing
    end
    if virial_mode === :none
        _launch_bcc_half_vmode!(ws, c, C_val, geom, v_coul, v_sf, Val(:none), launch)
    elseif virial_mode === :trace
        _launch_bcc_half_vmode!(ws, c, C_val, geom, v_coul, v_sf, Val(:trace), launch)
    else
        _launch_bcc_half_vmode!(ws, c, C_val, geom, v_coul, v_sf, Val(:full), launch)
    end
    _launch_bcc_build_green!(ws, launch)
    return nothing
end

"""
    device_influence!(solver, geom; launch=true, virial_mode=:full, G_out=nothing, Vc_out=nothing)

Influence function (and optionally virial coefficients) of `solver` at the box
in the device vector `geom`, written into `G_out` (default: solver workspace) and
`Vc_out` (default: solver workspace). `virial_mode` selects `:none` (G only, e.g.
Monte Carlo barostat), `:trace` (G + scalar virial trace in `Vc[1:3, :] = tr/3`),
or `:full` (6-component `Vc`). With `launch=false` only compiles the kernel.
"""
function device_influence!(s, geom; launch::Bool=true, virial_mode::Symbol=:full,
                           G_out=nothing, Vc_out=nothing,
                           triclinic::Bool=_is_triclinic_mesh_box(geom))
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    s.ws isa BccMeshWorkspace && return _bcc_device_influence!(s, geom; launch, virial_mode, G_out, Vc_out, triclinic)
    G_eff = G_out === nothing ? s.ws.G : G_out
    Vc_eff = Vc_out === nothing ? s.ws.Vc : Vc_out
    if triclinic
        return device_triclinic_influence!(s, geom, G_eff, Vc_eff; launch, virial_mode)
    end
    if s.spec.influence === :useries_factored && G_out === nothing && Vc_out === nothing
        return _device_refresh_useries_factored!(s, geom; launch)
    elseif s.spec.influence === :useries_separable && G_out === nothing && Vc_out === nothing
        if launch
            box_now = geom isa Tuple ? ntuple(d -> Float64(geom[d]), 3) :
                      (b = Array(view(geom, 1:3)); (Float64(b[1]), Float64(b[2]), Float64(b[3])))
            _refresh_solver_useries_plan!(s, box_now)
        end
        return nothing
    end
    c = _influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        if geom isa Tuple
            ensure_influence_table!(s, geom) && (c = _influence_tables(s))
        else
            b = Array(view(geom, 1:3))
            ensure_influence_table!(s, (Float64(b[1]), Float64(b[2]), Float64(b[3]))) && (c = _influence_tables(s))
        end
    end
    if virial_mode === :none
        _dispatch_device_influence!(s, geom, c, Val(:none), launch, G_eff, Vc_eff)
    elseif virial_mode === :trace
        _dispatch_device_influence!(s, geom, c, Val(:trace), launch, G_eff, Vc_eff)
    else
        _dispatch_device_influence!(s, geom, c, Val(:full), launch, G_eff, Vc_eff)
    end
    return nothing
end
