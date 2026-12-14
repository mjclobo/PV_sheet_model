# =============================================================================
# Linear stability analysis (CPU only)
# -----------------------------------------------------------------------------
# Needs only LinearAlgebra and FFTW. It does not depend on QGModel or the GPU
# port: build a StabParams (from a model, or by hand) and pass plain Arrays.
#
# Entry points
#   StabParams(m)                          parameters from a QGModel (GPU or CPU)
#   sheet_L(p, kh)                         the single nz x nz sheet inversion matrix
#   background_from_q(p, qbar)             equilibrated jets from the mean PV qbar(y,z)
#   prescribed_only(p)                     same container, jets set to zero
#   linstab_local(p, U, Q, k, l)           local (y-independent) problem
#   linstab_local_y(p, Ubar, Qbar, k)      local problem at every y -> sigma(k, l, y)
#   linstab_global(p, qbar_or_bg, k_vec)   2D problem in y, returns GlobalStab
#   reconstruct_psi(p, mode_or_psi, k, z)  psi at any depth from the sheet values
#   background_U_at_z(p, bg, z)            total U(y, z) for steering-level maps
#
# Conventions (same as core.jl): perturbations ~ exp(i k x - i omega t), so
#   omega q_hat = M q_hat,   M = k*U + k*Q * L^-1,
# growth rate = imag(omega), phase speed c = omega / k.
# =============================================================================
using LinearAlgebra
using FFTW

# -----------------------------------------------------------------------------
# Parameters (decoupled from QGModel)
# -----------------------------------------------------------------------------
struct StabParams
    f::Float64
    N::Vector{Float64}      # buoyancy frequency per layer, length nz-1
    H::Vector{Float64}      # layer thickness, length nz-1
    u_bg::Vector{Float64}   # prescribed background flow at the sheets, length nz
    v_bg::Vector{Float64}
    qx::Vector{Float64}     # prescribed background PV gradients at the sheets
    qy::Vector{Float64}
    a::Float64              # domain length (square domain, as in the model)
    ny::Int
    nz::Int
end

# Duck-typed on purpose (no QGModel dependency); Array(...) brings GPU vectors to the host.
function StabParams(m)
    nz = m.nz
    return StabParams(Float64(m.f),
                      Float64.(Array(m.N))[1:nz-1], Float64.(Array(m.H))[1:nz-1],
                      Float64.(Array(m.u)), Float64.(Array(m.v)),
                      Float64.(Array(m.qx)), Float64.(Array(m.qy)),
                      Float64(m.a), m.n, nz)
end

ywavenumbers(p::StabParams) = fftfreq(p.ny, p.ny / p.a * 2π)      # same as the model's l
ygrid(p::StabParams) = collect(range(0, p.a, length = p.ny + 1)[1:end-1])
sheet_depths(p::StabParams) = vcat(0.0, -cumsum(p.H))             # z of each sheet, length nz

"""
    check_zonal_background(p; rtol=1e-8)

The 2D (y-dependent) operator assumes a zonal background: v = 0 and qx = 0.
"""
function check_zonal_background(p::StabParams; rtol = 1e-8)
    vscale = max(maximum(abs, p.u_bg), eps())
    qscale = max(maximum(abs, p.qy), eps())
    maximum(abs, p.v_bg) <= rtol * vscale ||
        error("Background v_bg is not ~0 ($(maximum(abs, p.v_bg))); the 2D operator assumes a zonal background.")
    maximum(abs, p.qx) <= rtol * qscale ||
        error("Background qx is not ~0 ($(maximum(abs, p.qx))); the 2D operator assumes a zonal background (sx = Sy = 0).")
    return nothing
end

# -----------------------------------------------------------------------------
# The ONE sheet inversion matrix (also used by core.jl's build_L_matrix)
# -----------------------------------------------------------------------------
# a = f kh / (N tanh mu),  b = f kh / (N sinh mu),  mu = N kh H / f.
# For large mu, tanh -> 1 and 1/sinh -> 2 exp(-mu); using those forms avoids
# overflow of sinh (matters for Float32 and for large kh).
function _sheet_coefs(f, N, H, kh)
    mu = N * kh * H / f
    c  = f * kh / N
    if mu > 30
        return c, 2c * exp(-mu)
    else
        return c / tanh(mu), c / sinh(mu)
    end
end

function sheet_L(f::Real, N::AbstractVector, H::AbstractVector, kh::Real, nz::Int)
    T = float(promote_type(typeof(f), typeof(kh), eltype(N)))
    L = zeros(T, nz, nz)
    a = Vector{T}(undef, nz - 1)
    b = Vector{T}(undef, nz - 1)
    for z in 1:nz-1
        a[z], b[z] = _sheet_coefs(f, N[z], H[z], kh)
    end

    L[1, 1] = -a[1]
    L[1, 2] = b[1]
    for z in 2:nz-1
        L[z, z-1] = b[z-1]
        L[z, z]   = -(a[z-1] + a[z])
        L[z, z+1] = b[z]
    end
    L[nz, nz-1] = b[nz-1]
    L[nz, nz]   = -a[nz-1]
    return L
end

sheet_L(p::StabParams, kh::Real) = sheet_L(p.f, p.N, p.H, kh, p.nz)

# -----------------------------------------------------------------------------
# Background flow (single source of truth: the mean PV qbar)
# -----------------------------------------------------------------------------
struct Background
    U::Matrix{Float64}      # (ny, nz) total zonal flow       = u_bg + dynamic jets
    Q::Matrix{Float64}      # (ny, nz) total PV gradient      = qy   + d(qbar)/dy
    psi::Matrix{Float64}    # (ny, nz) mean streamfunction of the jets
    qbar::Matrix{Float64}   # (ny, nz) mean PV the background was built from
end

"""
    prescribed_only(p)

Prescribed background only (u_bg, qy uniform in y), no jets.
"""
function prescribed_only(p::StabParams)
    U = repeat(reshape(p.u_bg, 1, :), p.ny, 1)
    Q = repeat(reshape(p.qy,   1, :), p.ny, 1)
    return Background(U, Q, zeros(p.ny, p.nz), zeros(p.ny, p.nz))
end

"""
    background_from_q(p, qbar)

Equilibrated background from the x- and time-mean model PV qbar(y, z)
(the k = 0 column of q_hat, inverse transformed in y):

    psi_hat(l) = L^-1(|l|) q_hat(l)   (l != 0)
    U(y,z) = u_bg(z) - d(psi)/dy
    Q(y,z) = qy(z)   + d(qbar)/dy

Everything is derived from qbar, so flow and PV gradient stay consistent.
"""
function background_from_q(p::StabParams, qbar::AbstractMatrix{<:Real})
    size(qbar) == (p.ny, p.nz) || error("qbar must have size (ny, nz) = ($(p.ny), $(p.nz)), got $(size(qbar))")
    check_zonal_background(p)

    l    = ywavenumbers(p)
    qhat = fft(Float64.(qbar), 1)
    psihat = zeros(ComplexF64, p.ny, p.nz)
    for j in 1:p.ny
        lj = abs(l[j])
        lj == 0 && continue                     # the mean (l = 0) mode is not inverted, as in the model
        psihat[j, :] = inv(sheet_L(p, lj)) * qhat[j, :]
    end

    psi  = real(ifft(psihat, 1))
    udyn = real(ifft(-1im .* l .* psihat, 1))   # u = -dpsi/dy
    dq   = real(ifft(1im .* l .* qhat, 1))      # d(qbar)/dy

    U = udyn .+ reshape(p.u_bg, 1, :)
    Q = dq   .+ reshape(p.qy,   1, :)
    return Background(U, Q, psi, Float64.(qbar))
end

# -----------------------------------------------------------------------------
# Local problem (the old `linstab`, but U and Q are arguments)
# -----------------------------------------------------------------------------
"""
    linstab_local(p, U, Q, k_vec, l_vec; V=zeros(nz), Qx=zeros(nz))

Eigenvalues/eigenvectors at each (k, l) for a y-independent background with
flow U (and optional V) and PV gradient Q (and optional Qx) at the sheets.
Returns `w` of shape (nl, nk, nz) and `v` of shape (nl, nk, nz, nz),
sorted by growth rate (imag part) descending.
"""
function linstab_local(p::StabParams, U::AbstractVector, Q::AbstractVector,
                       k_vec::AbstractVector, l_vec::AbstractVector;
                       V::AbstractVector = zeros(p.nz), Qx::AbstractVector = zeros(p.nz))
    nz = p.nz
    nk, nl = length(k_vec), length(l_vec)
    w_out = zeros(ComplexF64, nl, nk, nz)
    v_out = zeros(ComplexF64, nl, nk, nz, nz)

    for j in 1:nl, i in 1:nk
        k, l = k_vec[i], l_vec[j]
        kh = sqrt(k^2 + l^2)
        kh == 0.0 && continue

        Linv = inv(sheet_L(p, kh))
        M = Diagonal(k .* U .+ l .* V) + Diagonal(k .* Q .- l .* Qx) * Linv

        F = eigen(Matrix(M))
        idx = sortperm(imag.(F.values), rev = true)
        w_out[j, i, :]    = F.values[idx]
        v_out[j, i, :, :] = F.vectors[:, idx]
    end
    return w_out, v_out
end

# Backward-compatible wrapper for existing scripts: prescribed background of the model.
function linstab(m, k_vec::AbstractVector{Float64}, l_vec::AbstractVector{Float64})
    p = StabParams(m)
    return linstab_local(p, p.u_bg, p.qy, k_vec, l_vec; V = p.v_bg, Qx = p.qx)
end

"""
    linstab_local_y(p, Ubar, Qbar, k_vec; l_vec=[0.0])

Local analysis at every y with Ubar(y,z), Qbar(y,z) (e.g. from `background_from_q`).
Valid for the band where the jet varies slowly compared with the instability
(MLI scale); approximate for the mesoscale band.

Returns a NamedTuple of arrays of shape (nk, nl, ny) for the fastest mode:
`sigma` (growth rate), `omega` (complex), `cr` (real phase speed).
"""
function linstab_local_y(p::StabParams, Ubar::AbstractMatrix, Qbar::AbstractMatrix,
                         k_vec::AbstractVector; l_vec::AbstractVector = [0.0])
    nz = p.nz
    ny = size(Ubar, 1)
    size(Ubar) == (ny, nz) && size(Qbar) == (ny, nz) || error("Ubar and Qbar must both be (ny, nz)")
    nk, nl = length(k_vec), length(l_vec)

    sigma = zeros(nk, nl, ny)
    omega = zeros(ComplexF64, nk, nl, ny)
    cr    = zeros(nk, nl, ny)

    for il in 1:nl, ik in 1:nk
        k, l = k_vec[ik], l_vec[il]
        kh = sqrt(k^2 + l^2)
        kh == 0.0 && continue
        Linv = inv(sheet_L(p, kh))                 # depends on kh only, not on y
        for iy in 1:ny
            M = Diagonal(k .* view(Ubar, iy, :)) + Diagonal(k .* view(Qbar, iy, :)) * Linv
            vals = eigvals(Matrix(M))
            _, imax = findmax(imag.(vals))
            omega[ik, il, iy] = vals[imax]
            sigma[ik, il, iy] = imag(vals[imax])
            cr[ik, il, iy]    = k == 0 ? 0.0 : real(vals[imax]) / k
        end
    end
    return (sigma = sigma, omega = omega, cr = cr)
end

# -----------------------------------------------------------------------------
# Vertical reconstruction of psi between the sheets
# -----------------------------------------------------------------------------
# sinh(a)/sinh(b) for 0 <= a <= b without overflow.
function _ratio_sinh(a, b)
    a == 0 && return zero(float(a))
    b < 1e-2 && return sinh(a) / sinh(b)
    return exp(a - b) * (-expm1(-2a)) / (-expm1(-2b))
end

function sheet_layer(p::StabParams, z::Real)
    zs = sheet_depths(p)
    (z > zs[1] || z < zs[end]) && error("z = $z is outside the column [$(zs[end]), 0]")
    for layer in 1:p.nz-1
        z <= zs[layer] && z >= zs[layer+1] && return layer
    end
    error("could not locate z = $z")
end

"""
    reconstruct_psi_hat(p, psihat, k, z)

psihat is (ny, nz): psi at the sheets, spectral in y. Returns psi at depth z
(spectral in y), using the sinh interpolation of the model (same as get_psi_z).
"""
function reconstruct_psi_hat(p::StabParams, psihat::AbstractMatrix, k::Real, z::Real)
    layer = sheet_layer(p, z)
    zs = sheet_depths(p)
    dz = z - zs[layer]                       # in [-H, 0]
    Hl = p.H[layer]
    l  = ywavenumbers(p)

    out = Vector{ComplexF64}(undef, p.ny)
    for j in 1:p.ny
        kh = sqrt(k^2 + l[j]^2)
        if kh == 0.0
            r_top = (dz + Hl) / Hl
            r_bot = -dz / Hl
        else
            m  = p.N[layer] * kh / p.f
            mH = m * Hl
            r_top = _ratio_sinh(m * (dz + Hl), mH)
            r_bot = _ratio_sinh(-m * dz, mH)
        end
        out[j] = psihat[j, layer] * r_top + psihat[j, layer+1] * r_bot
    end
    return out
end

"""
    reconstruct_psi(p, psi_sheets, k, z)   # psi_sheets: (ny, nz) physical in y
    reconstruct_psi(p, mode, z)

psi(y) at depth z, physical in y.
"""
function reconstruct_psi(p::StabParams, psi_sheets::AbstractMatrix, k::Real, z::Real)
    return ifft(reconstruct_psi_hat(p, fft(psi_sheets, 1), k, z))
end

"""
    background_U_at_z(p, bg, z)

Total zonal flow U(y, z) at any depth: the prescribed flow (piecewise linear
between sheets) plus the jets reconstructed from bg.psi. For steering-level
maps use `background_U_at_z(p, bg, z) .- real(mode.c)`.
"""
function background_U_at_z(p::StabParams, bg::Background, z::Real)
    layer = sheet_layer(p, z)
    zs = sheet_depths(p)
    frac = (zs[layer] - z) / p.H[layer]
    u0 = p.u_bg[layer] + (p.u_bg[layer+1] - p.u_bg[layer]) * frac

    l = ywavenumbers(p)
    psihat_z = reconstruct_psi_hat(p, fft(bg.psi, 1), 0.0, z)
    udyn = real(ifft(-1im .* l .* psihat_z))
    return u0 .+ udyn
end

# -----------------------------------------------------------------------------
# Global (y-dependent) problem
# -----------------------------------------------------------------------------
struct StabMode
    k::Float64
    omega::ComplexF64
    c::ComplexF64                  # omega / k
    growth::Float64                # imag(omega)
    neutral::Bool                  # |growth| <= neutral tolerance
    psi::Matrix{ComplexF64}        # (ny, nz) streamfunction at the sheets, physical in y
    q::Matrix{ComplexF64}          # (ny, nz) PV at the sheets, physical in y
    eke::Matrix{Float64}           # (ny, nz) eddy kinetic energy, normalised (see below)
    y_centroid::Float64            # centre of the vertically summed EKE (periodic)
    y_width::Float64               # circular standard deviation of that EKE
end

struct GlobalStab
    k_vec::Vector{Float64}
    modes::Vector{Vector{StabMode}}      # modes[ik], sorted by growth descending
    y::Vector{Float64}
    neutral_tol::Vector{Float64}         # absolute tolerance used at each k
    method::Symbol
    meta::Dict{String,Any}
end

# Circulant matrix of multiplication by d(y) in spectral-y space: F diag(d) F^-1.
function _spectral_circulant(d::AbstractVector{<:Real})
    ny = length(d)
    dh = fft(ComplexF64.(d)) ./ ny
    C = Matrix{ComplexF64}(undef, ny, ny)
    for jp in 1:ny, j in 1:ny
        C[j, jp] = dh[mod(j - jp, ny) + 1]
    end
    return C
end

# L^-1 for every l at a given k: Linv[:, :, j] is the nz x nz inverse at kh = sqrt(k^2 + l_j^2).
function _linv_stack(p::StabParams, k::Real)
    l = ywavenumbers(p)
    Linv = Array{Float64,3}(undef, p.nz, p.nz, p.ny)
    for j in 1:p.ny
        Linv[:, :, j] = inv(sheet_L(p, sqrt(k^2 + l[j]^2)))
    end
    return Linv
end

# M = k ( diag(U) + diag(Q) F^-1 L^-1 F ) in spectral-y space, acting on q_hat.
# One column-scaling per (z1, z2) block, no dense matrix products.
function _global_operator(p::StabParams, k::Real, CU, CQ, Linv)
    ny, nz = p.ny, p.nz
    M = zeros(ComplexF64, ny * nz, ny * nz)
    for z1 in 1:nz
        r = (z1-1)*ny+1 : z1*ny
        for z2 in 1:nz
            c = (z2-1)*ny+1 : z2*ny
            scale = reshape(view(Linv, z1, z2, :), 1, ny)
            M[r, c] .= CQ[z1] .* scale
        end
        M[r, r] .+= CU[z1]
    end
    M .*= k
    return M
end

# Matrix-free M*x (for Arnoldi); identical operator to _global_operator.
function _make_apply(p::StabParams, k::Real, bg::Background, Linv)
    ny, nz = p.ny, p.nz
    return function (x)
        qh = reshape(x, ny, nz)
        ph = similar(qh)
        for z1 in 1:nz
            acc = zeros(ComplexF64, ny)
            for z2 in 1:nz
                acc .+= view(Linv, z1, z2, :) .* view(qh, :, z2)
            end
            ph[:, z1] = acc
        end
        out = fft(bg.U .* ifft(qh, 1) .+ bg.Q .* ifft(ph, 1), 1)
        return vec(k .* out)
    end
end

# Provided by linear_stability_krylov.jl (needs KrylovKit).
_krylov_eigs(args...; kwargs...) =
    error("method = :krylov needs KrylovKit: `using KrylovKit; include(\"linear_stability_krylov.jl\")`")

function _sorted_eigs(vals, vecs)
    idx = sortperm(imag.(vals), rev = true)
    return vals[idx], vecs[:, idx]
end

function _make_mode(p::StabParams, k::Float64, ω::ComplexF64, x::AbstractVector,
                    Linv, neutral_tol::Float64)
    ny, nz = p.ny, p.nz
    l = ywavenumbers(p)
    qhat = reshape(collect(x), ny, nz)

    psihat = zeros(ComplexF64, ny, nz)
    for j in 1:ny
        psihat[j, :] = Linv[:, :, j] * qhat[j, :]
    end

    psi  = ifft(psihat, 1)
    q    = ifft(qhat, 1)
    dpsi = ifft(1im .* l .* psihat, 1)

    # EKE = 1/2 (|u'|^2 + |v'|^2) with u' = -dpsi/dy, v' = i k psi (per unit amplitude).
    eke = 0.5 .* (abs2.(dpsi) .+ k^2 .* abs2.(psi))

    # Normalise so that the y-mean of the vertically summed EKE is 1: modes are
    # then comparable and `eke` directly shows where the mode lives.
    total = sum(eke) / ny
    if total > 0
        s = 1 / sqrt(total)
        psi .*= s; q .*= s; eke ./= total
    end

    # Localisation on the periodic y-axis (circular mean and standard deviation).
    w = vec(sum(eke, dims = 2))
    θ = 2π .* ygrid(p) ./ p.a
    zc = sum(w .* cis.(θ)) / max(sum(w), eps())
    R  = clamp(abs(zc), eps(), 1.0)
    centroid = mod(angle(zc), 2π) * p.a / (2π)
    width    = p.a / (2π) * sqrt(-2 * log(R))

    growth = imag(ω)
    return StabMode(k, ω, k == 0 ? complex(NaN, NaN) : ω / k, growth,
                    abs(growth) <= neutral_tol, psi, q, eke, centroid, width)
end

"""
    linstab_global(p, qbar_or_bg, k_vec; n_modes=20, neutral_rtol=1e-6,
                   method=:dense, meta=Dict())

2D linear stability in y for the zonal background built from the mean PV
`qbar(y, z)` (or from a ready `Background`, e.g. `prescribed_only(p)`).

For each k it returns the top `n_modes` plus every mode with growth above the
neutral tolerance. A mode is flagged `neutral` when |growth| <= neutral_rtol *
omega_scale, where omega_scale = |k| (max|U| + max|Q| max|L^-1|). Use a larger
`n_modes` to keep more neutral modes (needed for steering-level analysis).

method = :dense  full eigensolve (fine up to ny*nz of about 2000)
method = :krylov matrix-free Arnoldi for the leading modes (needs KrylovKit and
                 linear_stability_krylov.jl); recommended for large ny.

`meta` (e.g. config string, averaging window) is stored in the result.
"""
function linstab_global(p::StabParams, bg::Background, k_vec::AbstractVector{<:Real};
                        n_modes::Int = 20, neutral_rtol::Float64 = 1e-6,
                        method::Symbol = :dense, meta = Dict{String,Any}(),
                        krylovdim::Int = max(3n_modes, 40), tol::Float64 = 1e-10,
                        maxiter::Int = 300, verbose::Bool = true)
    check_zonal_background(p)
    ny, nz = p.ny, p.nz
    size(bg.U) == (ny, nz) && size(bg.Q) == (ny, nz) || error("Background must be (ny, nz) = ($ny, $nz)")
    method in (:dense, :krylov) || error("method must be :dense or :krylov")

    CU = method === :dense ? [_spectral_circulant(bg.U[:, z]) for z in 1:nz] : nothing
    CQ = method === :dense ? [_spectral_circulant(bg.Q[:, z]) for z in 1:nz] : nothing

    modes_all = Vector{Vector{StabMode}}()
    tols = Float64[]

    for (ik, k) in enumerate(k_vec)
        k = Float64(k)
        if k == 0.0
            push!(modes_all, StabMode[]); push!(tols, 0.0)
            continue
        end
        verbose && println("  -> k index $ik of $(length(k_vec)) (k = $k), method = $method")

        Linv = _linv_stack(p, k)
        ω_scale = abs(k) * (maximum(abs, bg.U) + maximum(abs, bg.Q) * maximum(abs, Linv))
        ntol = neutral_rtol * ω_scale

        if method === :dense
            M = _global_operator(p, k, CU, CQ, Linv)
            F = eigen(M)
            vals, vecs = _sorted_eigs(F.values, F.vectors)
        else
            # KrylovKit's tol is an absolute residual norm, while omega is ~1e-5 1/s.
            # Solve the scaled operator M / omega_scale (eigenvalues O(1)) so `tol` is relative.
            apply = _make_apply(p, k, bg, Linv)
            apply_scaled = x -> apply(x) ./ ω_scale
            v, V = _krylov_eigs(apply_scaled, ny * nz, n_modes; krylovdim = krylovdim, tol = tol, maxiter = maxiter)
            vals, vecs = _sorted_eigs(v .* ω_scale, V)
        end

        n_grow = count(imag.(vals) .> ntol)
        n_keep = clamp(max(n_modes, n_grow), 1, length(vals))
        method === :krylov && n_grow > n_modes &&
            @warn "k = $k: more than n_modes growing modes; Arnoldi returned only $(length(vals)). Increase n_modes."

        push!(modes_all, [_make_mode(p, k, ComplexF64(vals[i]), view(vecs, :, i), Linv, ntol) for i in 1:n_keep])
        push!(tols, ntol)
    end

    m = Dict{String,Any}("ny" => ny, "nz" => nz, "a" => p.a, "method" => String(method),
                         "n_modes" => n_modes, "neutral_rtol" => neutral_rtol,
                         "N" => p.N, "H" => p.H, "f" => p.f)
    merge!(m, Dict{String,Any}(string(kv.first) => kv.second for kv in meta))
    return GlobalStab(Float64.(collect(k_vec)), modes_all, ygrid(p), tols, method, m)
end

linstab_global(p::StabParams, qbar::AbstractMatrix{<:Real}, k_vec::AbstractVector{<:Real}; kwargs...) =
    linstab_global(p, background_from_q(p, qbar), k_vec; kwargs...)

"""
    reconstruct_psi(p, mode::StabMode, z)

Mode streamfunction at depth z (physical in y), reconstructed from the sheet values.
"""
reconstruct_psi(p::StabParams, mode::StabMode, z::Real) = reconstruct_psi(p, mode.psi, mode.k, z)

"""
    linstab_to_dict(res::GlobalStab)

Plain-array form (no custom types) for saving with JLD2/NPZ.
"""
function linstab_to_dict(res::GlobalStab)
    d = Dict{String,Any}("k_vec" => res.k_vec, "y" => res.y, "neutral_tol" => res.neutral_tol,
                         "method" => String(res.method), "meta" => res.meta)
    for (ik, ms) in enumerate(res.modes)
        isempty(ms) && continue
        pre = "k$(ik)_"
        d[pre * "omega"]    = [m.omega for m in ms]
        d[pre * "c"]        = [m.c for m in ms]
        d[pre * "growth"]   = [m.growth for m in ms]
        d[pre * "neutral"]  = [m.neutral for m in ms]
        d[pre * "y_centroid"] = [m.y_centroid for m in ms]
        d[pre * "y_width"]    = [m.y_width for m in ms]
        d[pre * "psi"] = cat((m.psi for m in ms)...; dims = 3)
        d[pre * "q"]   = cat((m.q for m in ms)...; dims = 3)
        d[pre * "eke"] = cat((m.eke for m in ms)...; dims = 3)
    end
    return d
end

# The old meridional entry point silently used the wrong background (dynamic flow
# only, and -U_yy instead of the mean PV gradient). Fail loudly instead.
linstab_meridional(args...; kwargs...) =
    error("linstab_meridional was replaced: use background_from_q(p, qbar) with linstab_global(p, qbar, k_vec), " *
          "or linstab_local_y. See linear_stability.jl.")
