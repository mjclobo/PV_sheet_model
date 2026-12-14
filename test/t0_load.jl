src_dir = joinpath(@__DIR__, "..", "src") * "/"
using FFTW, LinearAlgebra, Printf
include(src_dir*"core.jl")
println("core.jl loaded OK")
nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
m = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
println("model built: ", typeof(m.q), " u=", m.u, " qy=", m.qy)
