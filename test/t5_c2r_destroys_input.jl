using FFTW, LinearAlgebra
n, nz = 32, 4
q  = zeros(ComplexF64, n÷2+1, n, nz)
pl = plan_irfft(q, n, (1,2), flags=FFTW.MEASURE)
x  = randn(ComplexF64, n÷2+1, n, nz); x[1,1,:] .= 0; x[1,:,:] .= x[1,:,:]  # mean mode is zero on purpose
y  = zeros(n, n, nz); x0 = copy(x)
mul!(y, pl, x)
println("input modified by c2r multi-dim transform: ", x != x0)
println("mean-mode entry [1,1,1] before = ", x0[1,1,1], "   after = ", x[1,1,1])
