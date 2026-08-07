# =============================================================================
# Linear Stability Analyzer (linstab)
# =============================================================================
using LinearAlgebra
using StaticArrays
using FFTW


"""
    linstab(m::QGModel, k_vec::AbstractVector{Float64}, l_vec::AbstractVector{Float64})

Computes the linear stability (eigenvalues and eigenvectors) of the background flow 
for a given grid of horizontal wavenumbers `k_vec` and `l_vec`.

Returns:
- `w`: Complex eigenvalues of shape (nl, nk, nz) sorted by growth rate (imaginary part) descending.
- `v`: Complex eigenvectors of shape (nl, nk, nz, nz).
"""
function linstab(m::QGModel, k_vec::AbstractVector{Float64}, l_vec::AbstractVector{Float64})
    nk = length(k_vec)
    nl = length(l_vec)
    nz = m.nz

    # Pre-allocate output arrays
    w_out = zeros(ComplexF64, nl, nk, nz)
    v_out = zeros(ComplexF64, nl, nk, nz, nz)

    for j in 1:nl
        for i in 1:nk
            k = k_vec[i]
            l = l_vec[j]
            kh = sqrt(k^2 + l^2)

            if kh == 0.0
                continue
            end

            # 1. Build the 4x4 Laplacian matrix (L)
            mu = m.N .* kh .* m.H[1:3] ./ m.f
            
            a1 = (m.f * kh / (m.N[1] * tanh(mu[1]))); b1 = (m.f * kh / (m.N[1] * sinh(mu[1])))
            a2 = (m.f * kh / (m.N[2] * tanh(mu[2]))); b2 = (m.f * kh / (m.N[2] * sinh(mu[2])))
            a3 = (m.f * kh / (m.N[3] * tanh(mu[3]))); b3 = (m.f * kh / (m.N[3] * sinh(mu[3])))
            
            # Using SMatrix for blazing fast stack-allocated inversion
            L_mat = @SMatrix [
                -a1      b1       0.0      0.0;
                 b1 -(a1+a2)       b2      0.0;
                0.0      b2 -(a2+a3)       b3;
                0.0     0.0       b3      -a3
            ]
            
            L_inv = inv(L_mat)

            # 2. Build the PV gradient (Q) and background flow (U) diagonals
            Q_diag = SVector{4, Float64}(k .* m.qy .- l .* m.qx)
            U_diag = SVector{4, Float64}(k .* m.u .+ l .* m.v)

            Q_mat = Diagonal(Q_diag)
            U_mat = Diagonal(U_diag)

            # 3. Form the linear operator matrix: U + Q * L_inv
            # (Matches Python's einsum logic perfectly)
            M = U_mat + Q_mat * L_inv

            # 4. Eigendecomposition
            # (Convert to standard Matrix for the generic LAPACK eigen solver)
            F = eigen(Matrix(M))
            vals = F.values
            vecs = F.vectors

            # 5. Sort by imaginary part (growth rate) in descending order
            idx = sortperm(imag.(vals), rev=true)
            
            w_out[j, i, :] = vals[idx]
            v_out[j, i, :, :] = vecs[:, idx]
        end
    end

    return w_out, v_out
end



"""
    linstab_meridional(m::QGModel, u_mean::Array{Float64, 2}, k_vec::AbstractVector{Float64})

Computes 2D meridional linear stability for a spatially varying background flow U(y, z).

# Inputs:
- `m`: The `QGModel` instance.
- `u_mean`: Time- and zonal-averaged zonal velocity profile of shape (Ny, Nz).
- `k_vec`: Array of zonal wavenumbers to analyze.

# Returns:
- `w`: Eigenvalues of shape (N_k, Ny * Nz) sorted by growth rate (imaginary part) descending.
- `v`: Eigenvectors of shape (N_k, Ny * Nz, Ny * Nz).
"""
function linstab_meridional(m::QGModel, u_mean::Matrix{Float64}, k_vec::AbstractVector{Float64})
    nk = length(k_vec)
    ny = m.n
    nz = m.nz
    dim_tot = ny * nz  #

    l_vec = fftfreq(ny, ny / m.a * 2π)

    # Pre-allocate output arrays
    w_out = zeros(ComplexF64, nk, dim_tot)
    v_out = zeros(ComplexF64, nk, dim_tot, dim_tot)

    # 1. Build 1D Fourier Transform Matrices along y (Ny x Ny)
    F_1d = plan_fft(zeros(ComplexF64, ny))
    F_mat = F_1d \ I(ny)   # Forward DFT matrix
    Finv_mat = F_1d * I(ny) # Inverse DFT matrix

    # 2. Compute background PV gradient profile \bar{\Theta}_y(y, z)
    # \bar{\Theta}_y = Q_y_background + d2U/dy2 (in spectral space)
    u_mean_spec = fft(u_mean, 1)
    d2u_dy2_spec = zeros(ComplexF64, ny, nz)
    for z in 1:nz
        d2u_dy2_spec[:, z] = -(l_vec .^ 2) .* u_mean_spec[:, z]
    end
    d2u_dy2 = real(ifft(d2u_dy2_spec, 1))

    # Total meridional PV gradient on physical y-grid
    qy_tot = zeros(Float64, ny, nz)
    for z in 1:nz
        qy_tot[:, z] .= m.qy[z] .- d2u_dy2[:, z]
    end

    # 3. Construct 2D physical diagonal operators (dim_tot x dim_tot)
    # Reshape U(y, z) and Q_y(y, z) into flat vectors ordered by [y1_z1..yn_z1, y1_z2..]
    U_flat = vec(u_mean)
    Qy_flat = vec(qy_tot)

    # Transform operators to 2D spectral space (Ny*Nz x Ny*Nz)
    # F_2d transforms y-space to l-space while keeping z-block structure intact
    F_block = kron(I(nz), F_mat)
    Finv_block = kron(I(nz), Finv_mat)

    # 4. Loop over zonal wavenumbers k
    for i in 1:nk
        k = k_vec[i]
        if k == 0.0
            continue
        end

        # Build block-diagonal L matrix in y-spectral space (dim_tot x dim_tot)
        L_spec = zeros(ComplexF64, dim_tot, dim_tot)
        for j in 1:ny
            l = l_vec[j]
            kh = sqrt(k^2 + l^2)
            if kh == 0.0 continue end

            # 4x4 sheet inversion matrix for wavenumber (k, l)
            mu = m.N .* kh .* m.H[1:3] ./ m.f
            a1 = (m.f * kh / (m.N[1] * tanh(mu[1]))); b1 = (m.f * kh / (m.N[1] * sinh(mu[1])))
            a2 = (m.f * kh / (m.N[2] * tanh(mu[2]))); b2 = (m.f * kh / (m.N[2] * sinh(mu[2])))
            a3 = (m.f * kh / (m.N[3] * tanh(mu[3]))); b3 = (m.f * kh / (m.N[3] * sinh(mu[3])))

            L_4x4 = [
                -a1      b1       0.0      0.0;
                 b1   -(a1+a2)    b2       0.0;
                0.0      b2    -(a2+a3)    b3;
                0.0     0.0       b3      -a3
            ]

            # Map 4x4 matrix into the global (Ny*Nz x Ny*Nz) block structure
            for z1 in 1:nz, z2 in 1:nz
                idx1 = (z1 - 1) * ny + j
                idx2 = (z2 - 1) * ny + j
                L_spec[idx1, idx2] = L_4x4[z1, z2]
            end
        end

        L_inv_spec = inv(L_spec)

        # Convert physical diagonal multiplication into spectral convolution matrices
        U_spec_op = F_block * Diagonal(U_flat) * Finv_block
        Qy_spec_op = F_block * Diagonal(Qy_flat) * Finv_block

        # Build system matrix M = k * L^-1 * U * L + k * L^-1 * Qy
        M = k .* (L_inv_spec * U_spec_op * L_spec) .+ k .* (L_inv_spec * Qy_spec_op)

        # 5. Solve Eigenvalues
        F = eigen(M)
        vals = F.values
        vecs = F.vectors

        # Sort by growth rate (imaginary part) descending
        idx = sortperm(imag.(vals), rev=true)

        w_out[i, :] = vals[idx]
        v_out[i, :, :] = vecs[:, idx]
    end

    return w_out, v_out
end



