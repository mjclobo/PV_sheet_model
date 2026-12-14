using FFTW, LinearAlgebra, Printf, Random, JLArrays, GPUArrays, JLD2
GPUArrays.allowscalar(false)
const AF = parentmodule(plan_rfft)
struct HostPlan{P}; p::P; end
AF.plan_rfft(x::JLArray, region; kw...)  = HostPlan(plan_rfft(Array(x), region))
AF.plan_irfft(x::JLArray, n::Integer, region; kw...) = HostPlan(plan_irfft(Array(x), n, region))
LinearAlgebra.mul!(y::JLArray, P::HostPlan, x::JLArray) = (copyto!(y, P.p * Array(x)); y)
AF.irfft(x::JLArray, d::Integer, region) = JLArray(irfft(Array(x), d, region))

src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir * "diagnostics.jl")
include(src_dir*"gpu_mirror.jl")
include(src_dir*"zonal_pv_tracker.jl")

nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-56s %.2e\n", ok ? "PASS" : "FAIL", name, err))

mk(; AT=Array) = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0; ArrayType=AT)
mc = mk(); mg = mk(AT=JLArray); mshadow = mk()
for m in (mc, mg, mshadow); m.nu = 1e34; m.diffexp = 8.0; end
for m in (mc, mg, mshadow); set_hypodiff!(m, [0.0,1e-12,2e-12,3e-12]); init_drag!(m; r_bottom=1e-7); end
Random.seed!(11); phys = 2e-7 .* randn(n, n, nz)
c0 = zeros(n,n,nz); for k in 1:nz; c0[:,:,k] .= reshape(sin.(2π .* (0:n-1) ./ n), 1, n) .* 1e-3; end
initq!(mc, phys); initq!(mg, phys)
trc = init_tracer(mc; κ=10.0, Γ=1e-5); trg = init_tracer(mg; κ=10.0, Γ=1e-5); trs = init_tracer(mshadow; κ=10.0, Γ=1e-5)
initc!(trc, mc, c0); initc!(trg, mg, c0)

zt = [-400.0, -1500.0, -3000.0]; fr = 3000.0
mkdiags(tr) = (core=CoreStatsTracker(fr), zonal=ZonalFlowTracker(fr), zpv=ZonalMeanPVTracker(fr),
               bud=UnifiedQGBudgets(fr, zt, n), phase=PhaseSpeedTracker(fr, zt, n),
               keff=EffectiveDiffusivityTracker(fr, tr, n, nz, a), eddy=EddyFluxTracker(fr, zt, n, tr))
dref = mkdiags(trc)                              # reference: run directly on the CPU model
dsh  = mkdiags(trs)                              # run on the CPU shadow via Mirrored
mir = (Mirrored(dsh.core, mshadow), Mirrored(dsh.zonal, mshadow),
       dsh.zpv,                                  # ZonalMeanPVTracker works on the device model directly
       Mirrored(dsh.bud, mshadow), Mirrored(dsh.phase, mshadow),
       Mirrored(dsh.keff, mshadow; tracer_gpu=trg, tracer_cpu=trs),
       Mirrored(dsh.eddy, mshadow; tracer_gpu=trg, tracer_cpu=trs))

const SCRATCH = (:qtmp,:k1,:k2,:k3,:k4,:rhs_buf,:Axp,:Ayp,:Bxp,:Byp,:u_phys,:v_phys,:Ax_phys,:Ay_phys,:Bx_phys,:By_phys)
mode = get(ENV, "SCRATCH", "none")
function prep!(m)
    for f in SCRATCH
        x = getfield(m, f)
        mode == "zero"    && fill!(x, 0)
        mode == "garbage" && (x .= (eltype(x) <: Complex ? 1e-3 .* randn(ComplexF64, size(x)) : 1e-3 .* randn(size(x))))
    end
end
println("scratch mode: ", mode)
for s in 1:20
    timestep!(mc, trc); foreach(d -> (prep!(mc); compute!(d, mc)), values(dref))
    timestep!(mg, trg); foreach(d -> (prep!(mshadow); compute!(d, mg)), mir)
end
chk("device model == CPU model after 20 steps", maximum(abs.(Array(mg.q) .- mc.q)), 1e-12*maximum(abs.(mc.q)))

eke_r = reduce(hcat, dref.core.eke_history); eke_s = reduce(hcat, dsh.core.eke_history)
chk("CoreStatsTracker (mirrored == direct)", maximum(abs.(eke_r .- eke_s)), 1e-12*maximum(abs.(eke_r)))
@printf("   %d diagnostic samples recorded\n", length(dref.core.t_history))
chk("sample times identical", maximum(abs.(dref.core.t_history .- dsh.core.t_history)), 0.0)
chk("ZonalFlowTracker (mirrored == direct)", maximum(maximum(abs.(x .- y)) for (x,y) in zip(dref.zonal.u_zm_history, dsh.zonal.u_zm_history)), 1e-12*maximum(maximum(abs, x) for x in dref.zonal.u_zm_history))
chk("ZonalMeanPVTracker (device direct == CPU)", maximum(maximum(abs.(x .- y)) for (x,y) in zip(dref.zpv.qzm_history, dsh.zpv.qzm_history)), 1e-12*maximum(maximum(abs, x) for x in dref.zpv.qzm_history))
# independent check of the k=0 column scaling: x-mean of the physical field
qk = copy(mc.q); qphys = mc.plan_i * qk
xmean = dropdims(sum(qphys, dims=1) ./ n, dims=1)
chk("ZonalMeanPVTracker == x-mean of irfft(q)", maximum(abs.(dref.zpv.qzm_history[end] .- xmean)), 1e-12*maximum(abs, xmean))
tm = time_mean_q(dref.zpv; t_start=3000.0, t_end=9000.0)
@printf("   time_mean_q window: %d samples, t=%g..%g\n", tm.n_samples, tm.t_first, tm.t_last)

br = get_running_means(dref.bud); bs = get_running_means(dsh.bud)
chk("UnifiedQGBudgets running means (mirrored == direct)", maximum(maximum(abs.(br[k] .- bs[k])) for k in keys(br) if br[k] isa AbstractArray), 1e-10*maximum(maximum(abs, br[k]) for k in keys(br) if br[k] isa AbstractArray))
for k in sort(collect(keys(br)))
    br[k] isa AbstractArray || continue
    @printf("   %-14s max|ref|=%.3e  max|diff|=%.3e  rel=%.1e\n", k, maximum(abs, br[k]), maximum(abs.(br[k] .- bs[k])), maximum(abs.(br[k] .- bs[k]))/max(maximum(abs, br[k]), 1e-300))
end
pr = get_running_means(dref.phase, mc); ps = get_running_means(dsh.phase, mshadow)
chk("PhaseSpeedTracker c_w (mirrored == direct)", maximum(abs.(pr["c_w"] .- ps["c_w"])), 1e-9)
kr = get_running_means(dref.keff); ks = get_running_means(dsh.keff)
chk("EffectiveDiffusivityTracker K_eff (mirrored == direct)", maximum(abs.(kr["K_eff"] .- ks["K_eff"])), 1e-9*max(1.0,maximum(abs, kr["K_eff"])))

# save paths
mktempdir() do d
    save_diagnostic!(mir[1], d); save_diagnostic!(mir[4], d); save_diagnostic!(mir[5], d); save_diagnostic!(dsh.zpv, d)
    println("   saved files: ", sort(readdir(d)))
end

er = get_running_means(dref.eddy); es = get_running_means(dsh.eddy)
for key in ("v_zeta_flux","v_b_flux","w_b_flux","v_c_flux","dq_dy","db_dy","dzeta_dy","dc_dy")
    chk("EddyFluxTracker $key (mirrored == direct)", maximum(abs.(er[key] .- es[key])), 1e-10*maximum(abs, er[key]) + 1e-300)
end
println(pass[] ? "ALL PASS" : "SOME FAILED")
