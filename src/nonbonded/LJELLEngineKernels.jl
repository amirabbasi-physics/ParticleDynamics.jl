# Serial single-lane LJ kernels over ELL rows, kept for the device engine's fast
# path (`_enqueue_pair_force!`, uniform LJ with one force lane). The staged
# per-potential pair kernels they came from were removed with the staged engine.

function _lj3_ell_noE_kernel!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{Tf}, fy::CuDeviceVector{Tf}, fz::CuDeviceVector{Tf},
    neighbors_index::CuDeviceVector{Int32},
    neighbors_flat::CuDeviceVector{Int32},
    counts::CuDeviceVector{Int32}, cap::Int32,
    Lx::T, Ly::T, Lz::T, halfLx::T, halfLy::T, halfLz::T,
    ϵ::Tf, σ::Tf, cutoff2::Tf
) where {T<:AbstractFloat,Tf<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end

    @inbounds begin
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        accx = zero(Tf); accy = zero(Tf); accz = zero(Tf)

        nlist = counts[i]

        for t in 0:Int(nlist-1)
            j = neighbors_flat[_ell_index(i, t, N)]
            dx = Tf(periodic_delta(xi, rx[j], halfLx, Lx))
            dy = Tf(periodic_delta(yi, ry[j], halfLy, Ly))
            dz = Tf(periodic_delta(zi, rz[j], halfLz, Lz))
            r2 = muladd(dx, dx, muladd(dy, dy, dz*dz))
            if (r2 > zero(Tf)) & (r2 < cutoff2)
                invr2 = one(Tf) / r2
                s2    = (σ*σ) * invr2
                s6    = s2*s2*s2
                s12   = s6*s6
                f_over_r = Tf(24)*ϵ*(Tf(2)*s12 - s6)*invr2
                accx += f_over_r * dx
                accy += f_over_r * dy
                accz += f_over_r * dz
            end
        end

        fx[i] = accx; fy[i] = accy; fz[i] = accz
    end
    return
end

function _lj3_ell_kernel_virial!(
    rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
    fx::CuDeviceVector{Tf}, fy::CuDeviceVector{Tf}, fz::CuDeviceVector{Tf},
    Epot::CuDeviceVector{Tf}, V::CuDeviceMatrix{Tf},
    neighbors_index::CuDeviceVector{Int32},
    neighbors_flat::CuDeviceVector{Int32},
    counts::CuDeviceVector{Int32}, cap::Int32,
    Lx::T, Ly::T, Lz::T, halfLx::T, halfLy::T, halfLz::T,
    ϵ::Tf, σ::Tf, cutoff2::Tf, eshift::Tf   # eshift: u(r_c) (potential-shift modifier); explicit, see Traversal.jl
) where {T<:AbstractFloat,Tf<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end
    @inbounds begin
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        accx = zero(Tf); accy = zero(Tf); accz = zero(Tf); eacc = zero(Tf)
        vxx = zero(Tf); vyy = zero(Tf); vzz = zero(Tf); vxy = zero(Tf); vxz = zero(Tf); vyz = zero(Tf)
        nlist = counts[i]
        for t in 0:Int(nlist-1)
            j = neighbors_flat[_ell_index(i, t, N)]
            dx = Tf(periodic_delta(xi, rx[j], halfLx, Lx))
            dy = Tf(periodic_delta(yi, ry[j], halfLy, Ly))
            dz = Tf(periodic_delta(zi, rz[j], halfLz, Lz))
            r2 = muladd(dx, dx, muladd(dy, dy, dz*dz))
            if (r2 > zero(Tf)) & (r2 < cutoff2)
                fxij, fyij, fzij, ep = lj_pair_3d(dx, dy, dz, r2, ϵ, σ)
                accx += fxij; accy += fyij; accz += fzij
                eacc += Tf(0.5) * (ep - eshift)
                dvxx, dvyy, dvzz, dvxy, dvxz, dvyz = _half_virial3(dx, dy, dz, fxij, fyij, fzij)
                vxx += dvxx; vyy += dvyy; vzz += dvzz
                vxy += dvxy; vxz += dvxz; vyz += dvyz
            end
        end
        fx[i] = accx; fy[i] = accy; fz[i] = accz; Epot[i] = eacc
        V[i, 1] = vxx; V[i, 2] = vyy; V[i, 3] = vzz
        V[i, 4] = vxy; V[i, 5] = vxz; V[i, 6] = vyz
    end
    return
end
