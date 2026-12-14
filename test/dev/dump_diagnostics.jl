# usage: julia t7_dump.jl <path to diagnostics.jl> <out.jld2>   -- records diagnostics outputs for before/after comparison
using FFTW, LinearAlgebra, Printf, Random, JLD2
src_dir = joinpath(@__DIR__, "..", "src") * "/"
dpath, out = ARGS[1], ARGS[2]
tmp = dpath
include(tmp)
nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
m = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
m.nu = 1e34; m.diffexp = 8.0; set_hypodiff!(m, [0.0,1e-12,2e-12,3e-12]); init_drag!(m; r_bottom=1e-7)
Random.seed!(11); initq!(m, 2e-7 .* randn(n, n, nz))
tr = init_tracer(m; κ=10.0, Γ=1e-5)
c0 = zeros(n,n,nz); for k in 1:nz; c0[:,:,k] .= reshape(sin.(2π .* (0:n-1) ./ n), 1, n) .* 1e-3; end
initc!(tr, m, c0)
zt = [-400.0, -1500.0, -3000.0]; fr = 3000.0
bud = UnifiedQGBudgets(fr, zt, n); keff = EffectiveDiffusivityTracker(fr, tr, n, nz, a)
for s in 1:20; timestep!(m, tr); compute!(bud, m); compute!(keff, m); end
d = Dict{String,Any}(string(k) => v for (k,v) in get_running_means(bud) if v isa AbstractArray)
d["K_eff"] = get_running_means(keff)["K_eff"]; d["C_eq"] = get_running_means(keff)["C_eq"]
jldsave(out; Dict(Symbol(k) => v for (k,v) in d)...)
println("dumped ", length(d), " arrays to ", out)
