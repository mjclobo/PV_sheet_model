# =============================================================================
# Linear Stability Analyzer (linstab)
# =============================================================================
using LinearAlgebra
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
    
    # Pre-allocate coefficient arrays for the loop
    a_coef = zeros(Float64, nz-1)
    b_coef = zeros(Float64, nz-1)

    for j in 1:nl
        for i in 1:nk
            k = k_vec[i]
            l = l_vec[j]
            kh = sqrt(k^2 + l^2)

            if kh == 0.0
                continue
            end

            # 1. Build the nz x nz Laplacian matrix (L)
            L_mat = zeros(ComplexF64, nz, nz)
            
            for z in 1:nz-1
                mu = m.N[z] * kh * m.H[z] / m.f
                a_coef[z] = (m.f * kh) / (m.N[z] * tanh(mu))
                b_coef[z] = (m.f * kh) / (m.N[z] * sinh(mu))
            end
            
            # Top boundary
            L_mat[1, 1] = -a_coef[1]
            L_mat[1, 2] = b_coef[1]
            
            # Interior tridiagonal elements
            for z in 2:nz-1
                L_mat[z, z-1] = b_coef[z-1]
                L_mat[z, z]   = -(a_coef[z-1] + a_coef[z])
                L_mat[z, z+1] = b_coef[z]
            end
            
            # Bottom boundary
            L_mat[nz, nz-1] = b_coef[nz-1]
            L_mat[nz, nz]   = -a_coef[nz-1]
            
            L_inv = inv(L_mat)

            # 2. Build the PV gradient (Q) and background flow (U) diagonals
            Q_diag = k .* m.qy .- l .* m.qx
            U_diag = k .* m.u .+ l .* m.v

            Q_mat = Diagonal(Q_diag)
            U_mat = Diagonal(U_diag)

            # 3. Form the linear operator matrix: U + Q * L_inv
            M = U_mat + Q_mat * L_inv

            # 4. Eigendecomposition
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
    linstab_meridional(m::QGModel, u_mean::Matrix{Float64}, k_vec::AbstractVector{Float64})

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
    dim_tot = ny * nz  

    l_vec = fftfreq(ny, ny / m.a * 2π)

    # Pre-allocate output arrays
    w_out = zeros(ComplexF64, nk, dim_tot)
    v_out = zeros(ComplexF64, nk, dim_tot, dim_tot)
    
    # Pre-allocate coefficient arrays
    a_coef = zeros(Float64, nz-1)
    b_coef = zeros(Float64, nz-1)


    # 1. Build 1D Fourier Transform Matrices along y (Ny x Ny)
    # Explicitly create a fully-realized ComplexF64 Identity Matrix
    I_mat = Matrix{ComplexF64}(I, ny, ny)
    
    # Apply FFT along the columns (dim 1) to build the operator matrices
    F_mat = fft(I_mat, 1)      # Forward DFT matrix
    Finv_mat = ifft(I_mat, 1)  # Inverse DFT matrix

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
    U_flat = vec(u_mean)
    Qy_flat = vec(qy_tot)

    # Force a fully dense Identity matrix to prevent slow Sparse-Dense fallbacks
    I_nz = Matrix{ComplexF64}(I, nz, nz)
    F_block = kron(I_nz, F_mat)
    Finv_block = kron(I_nz, Finv_mat)

    println("Precomputing spectral convolution operators...")
    # Precompute these OUTSIDE the k-loop (Massive Speedup!)
    U_spec_op = F_block * Diagonal(ComplexF64.(U_flat)) * Finv_block
    Qy_spec_op = F_block * Diagonal(ComplexF64.(Qy_flat)) * Finv_block

    # 4. Loop over zonal wavenumbers k
    for i in 1:nk
        k = k_vec[i]
        if k == 0.0
            continue
        end

        println("  -> Solving wavenumber $i of $nk...")

        # Pre-allocate BOTH the matrix and its inverse
        L_spec = zeros(ComplexF64, dim_tot, dim_tot)
        L_inv_spec = zeros(ComplexF64, dim_tot, dim_tot)
        
        for j in 1:ny
            l = l_vec[j]
            kh = sqrt(k^2 + l^2)
            if kh == 0.0 continue end

            # Build the generalized Nz x Nz sheet inversion matrix
            L_Nz = zeros(ComplexF64, nz, nz)
            
            for z in 1:nz-1
                mu = m.N[z] * kh * m.H[z] / m.f
                a_coef[z] = (m.f * kh) / (m.N[z] * tanh(mu))
                b_coef[z] = (m.f * kh) / (m.N[z] * sinh(mu))
            end
            
            L_Nz[1, 1] = -a_coef[1]; L_Nz[1, 2] = b_coef[1]
            for z in 2:nz-1
                L_Nz[z, z-1] = b_coef[z-1]
                L_Nz[z, z]   = -(a_coef[z-1] + a_coef[z])
                L_Nz[z, z+1] = b_coef[z]
            end
            L_Nz[nz, nz-1] = b_coef[nz-1]; L_Nz[nz, nz] = -a_coef[nz-1]

            # ONLY INVERT THE TINY 3x3 or 4x4 MATRIX! (Massive Speedup)
            L_Nz_inv = inv(L_Nz)

            # Map Nz x Nz matrix and its inverse directly into the global block structure
            for z1 in 1:nz, z2 in 1:nz
                idx1 = (z1 - 1) * ny + j
                idx2 = (z2 - 1) * ny + j
                L_spec[idx1, idx2] = L_Nz[z1, z2]
                L_inv_spec[idx1, idx2] = L_Nz_inv[z1, z2]
            end
        end

        # Build system matrix M = k * L^-1 * U * L + k * L^-1 * Qy
        M = k .* (L_inv_spec * U_spec_op * L_spec) .+ k .* (L_inv_spec * Qy_spec_op)

        # 5. Solve Eigenvalues (Now running on 1 clean thread!)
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



