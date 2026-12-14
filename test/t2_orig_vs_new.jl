using FFTW, LinearAlgebra, Printf, Random
module Orig
    using FFTW, LinearAlgebra, Printf
    src_dir = joinpath(@__DIR__, "fixtures", "original") * "/"
    include(joinpath(@__DIR__, "fixtures", "original", "core.jl"))
end
src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir*"core.jl")

nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-58s %.2e\n", ok ? "PASS" : "FAIL", name, err))

mo = Orig.FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
mn = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
for m in (mo, mn)
    m.nu = 1e34; m.diffexp = 8.0
end
mo.hypodiff .= [0.0, 1e-12, 2e-12, 3e-12]; set_hypodiff!(mn, [0.0, 1e-12, 2e-12, 3e-12])
Orig.init_drag!(mo; r_bottom=1e-7); init_drag!(mn; r_bottom=1e-7)
Random.seed!(5)
phys = 2e-7 .* randn(n, n, nz)
Orig.initq!(mo, phys); initq!(mn, phys)
chk("initq! identical", maximum(abs.(mo.q .- mn.q)), 0.0)
chk("L identical (relative)", maximum(abs.(mo.L .- mn.L))/maximum(abs.(mo.L)), 1e-12)
chk("L_inv identical (relative)", maximum(abs.(mo.L_inv .- mn.L_inv))/maximum(abs.(mo.L_inv)), 1e-12)
for s in 1:100
    Orig.timestep!(mo); timestep!(mn)
end
chk("100 steps: q (original core.jl vs new)", maximum(abs.(mo.q .- mn.q)), 1e-12*maximum(abs.(mo.q)))
chk("diffusion_factor not trivial (min < 0.999)", minimum(mn.diffusion_factor) < 0.999 ? 0.0 : 1.0, 0.0)
@printf("   min diffusion factor %.4f, max|q| %.3e\n", minimum(mn.diffusion_factor), maximum(abs, mn.q))
println(pass[] ? "ALL PASS" : "SOME FAILED")
