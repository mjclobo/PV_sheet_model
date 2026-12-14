# "GPU" path test on the CPU: JLArray is a GPUArrays device array that errors on scalar indexing.
using FFTW, LinearAlgebra, Printf, Random, JLArrays, GPUArrays, JLD2
GPUArrays.allowscalar(false)

# --- test-only FFT shim: JLArray has no FFT library, so run the (CPU) plan on a host copy ---
const AF = parentmodule(plan_rfft)
struct HostPlan{P}; p::P; end
AF.plan_rfft(x::JLArray, region; kw...)  = HostPlan(plan_rfft(Array(x), region))
AF.plan_irfft(x::JLArray, n::Integer, region; kw...) = HostPlan(plan_irfft(Array(x), n, region))
LinearAlgebra.mul!(y::JLArray, P::HostPlan, x::JLArray) = (copyto!(y, P.p * Array(x)); y)
AF.irfft(x::JLArray, d::Integer, region) = JLArray(irfft(Array(x), d, region))

src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir*"core.jl")

nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-58s %.2e\n", ok ? "PASS" : "FAIL", name, err))

mc = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
mg = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0; ArrayType = JLArray)
println("device array type of q: ", typeof(mg.q).name.name, "   u: ", typeof(mg.u).name.name, "   plan: ", typeof(mg.plan_f).name.name)

for m in (mc, mg); m.nu = 1e34; m.diffexp = 8.0; end
set_hypodiff!(mc, [0.0,1e-12,2e-12,3e-12]); set_hypodiff!(mg, [0.0,1e-12,2e-12,3e-12])
init_drag!(mc; r_bottom=1e-7); init_drag!(mg; r_bottom=1e-7)

Random.seed!(7)
phys = 2e-7 .* randn(n, n, nz)
c0 = zeros(n,n,nz); for k in 1:nz; c0[:,:,k] .= reshape(sin.(2π .* (0:n-1) ./ n), 1, n) .* 1e-3; end
initq!(mc, phys); initq!(mg, phys)
trc = init_tracer(mc; κ=10.0, Γ=1e-5); trg = init_tracer(mg; κ=10.0, Γ=1e-5)
println("tracer c type: ", typeof(trg.c).name.name, "   Γ: ", typeof(trg.Γ).name.name)
initc!(trc, mc, c0); initc!(trg, mg, c0)
chk("initq! CPU vs device", maximum(abs.(Array(mg.q) .- mc.q)), 0.0)

for s in 1:60
    timestep!(mc, trc); timestep!(mg, trg)
end
chk("60 coupled steps: q   (device vs CPU)", maximum(abs.(Array(mg.q) .- mc.q)), 1e-12*maximum(abs.(mc.q)))
chk("60 coupled steps: tracer (device vs CPU)", maximum(abs.(Array(trg.c) .- trc.c)), 1e-12*maximum(abs.(trc.c)))
chk("clock identical", abs(mg.clock - mc.clock), 0.0)

# screenlog on device
has_nan = screenlog(mg, time()); chk("screenlog on device array, no NaN", has_nan ? 1.0 : 0.0, 0.0)

# checkpoint round trip onto the device
mktempdir() do d
    jldsave(joinpath(d,"c.jld2"); q=Array(mg.q), clock=mg.clock)
    m2 = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0; ArrayType = JLArray)
    load_checkpoint!(m2, joinpath(d,"c.jld2"))
    chk("load_checkpoint! onto device", maximum(abs.(Array(m2.q) .- Array(mg.q))), 0.0)
    m3 = FSS_Model(nz, 2n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0; ArrayType = JLArray)
    load_checkpoint!(m3, joinpath(d,"c.jld2"))
    chk("load_checkpoint! double resolution onto device", maximum(abs.(Array(m3.q)[1:n÷2+1,1:n÷2,:] .- 4 .* Array(mg.q)[:,1:n÷2,:])), 0.0)
end

# initq!/initc! with DEVICE array inputs must equal the host-input result
mref = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0); initq!(mref, phys)
mdev = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0; ArrayType = JLArray); initq!(mdev, JLArray(phys))
chk("initq! with a device-array input == host input", maximum(abs.(Array(mdev.q) .- mref.q)), 0.0)
trref = init_tracer(mref; κ=10.0, Γ=1e-5); initc!(trref, mref, c0)
trdev = init_tracer(mdev; κ=10.0, Γ=1e-5); initc!(trdev, mdev, JLArray(c0))
chk("initc! with a device-array input == host input", maximum(abs.(Array(trdev.c) .- trref.c)), 0.0)
println(pass[] ? "ALL PASS" : "SOME FAILED")
