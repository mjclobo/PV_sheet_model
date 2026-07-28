# =============================================================================
# Linear Stability Analyzer (linstab)
# =============================================================================
using LinearAlgebra
using StaticArrays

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
