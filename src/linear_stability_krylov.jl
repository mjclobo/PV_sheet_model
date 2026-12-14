# linear_stability_krylov.jl  -- optional matrix-free solver for linstab_global
#
#   using KrylovKit
#   include("linear_stability_krylov.jl")
#   res = linstab_global(p, qbar, k_vec; method = :krylov, n_modes = 20)
#
# Applies M*x with FFTs (O(nz ny log ny) per product, no dim^2 arrays) and finds the
# eigenvalues with the largest imaginary part (largest growth rate) by Arnoldi.
using KrylovKit
using Random

function _krylov_eigs(apply, dim::Int, n_modes::Int; krylovdim::Int, tol::Float64, maxiter::Int)
    x0 = randn(MersenneTwister(0), ComplexF64, dim)
    vals, vecs, info = eigsolve(apply, x0, n_modes, :LI;
                                krylovdim = krylovdim, tol = tol, maxiter = maxiter,
                                ishermitian = false)
    info.converged < n_modes &&
        @warn "Arnoldi converged $(info.converged) of $n_modes modes; raise krylovdim/maxiter."
    return ComplexF64.(vals), reduce(hcat, vecs)
end
