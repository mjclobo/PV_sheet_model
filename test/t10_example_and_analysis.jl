# Runs examples/run_example.jl (model + tracer + all diagnostics + saving) and then analysis/analysis.jl
# (with a stand-in for PyPlot) and checks that the plotted data is the saved EKE history.
using FFTW, LinearAlgebra, Printf, JLD2
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-66s %.2e\n", ok ? "PASS" : "FAIL", name, err))

out = mktempdir()
ENV["QG_OUT"] = out; ENV["QG_NSTEPS"] = "60"; ENV["QG_N"] = "32"
include(joinpath(@__DIR__, "..", "examples", "run_example.jl"))

files = sort(readdir(save_dir))
println("saved: ", files)
for fnm in ("core_stats.jld2", "hovmoller.jld2", "zonal_mean_pv.jld2", "unified_running_means.jld2", "eddy_fluxes.jld2", "effective_diffusivity.jld2")
    chk("output file exists: $fnm", isfile(joinpath(save_dir, fnm)) ? 0.0 : 1.0, 0.0)
end
chk("checkpoints written (StateSaver)", isdir(joinpath(save_dir, "data")) && !isempty(readdir(joinpath(save_dir, "data"))) ? 0.0 : 1.0, 0.0)
chk("all saved fields finite", all(isfinite, load(joinpath(save_dir, "eddy_fluxes.jld2"))["final_eddy_fluxes"]["v_b_flux"]) ? 0.0 : 1.0, 0.0)

# ---- analysis.jl with a recording stand-in for PyPlot ----
push!(LOAD_PATH, joinpath(@__DIR__, "fixtures", "stubs"))
base_path = out * "/"                                     # analysis.jl honours a base_path set by the run
include(joinpath(@__DIR__, "..", "analysis", "analysis.jl"))
LOG = Main.PyPlot.LOG
chk("analysis.jl plotted one curve", abs(length(LOG) - 1), 0)
x, y, kw = LOG[1]
eke_ref = reduce(hcat, core.eke_history)'
chk("analysis x axis == saved time / 86400 (days)", maximum(abs.(x .- core.t_history ./ 86400.0)), 0.0)
chk("analysis y axis == surface EKE of the run", maximum(abs.(y .- eke_ref[:, 1])), 0.0)
chk("budgets loaded: samples == budgets.n_samples", abs(Main.final_budgets["samples"] - budgets.n_samples), 0)
chk("z_targets loaded", maximum(abs.(Main.z_targets .- z_targets)), 0.0)
println(pass[] ? "ALL PASS" : "SOME FAILED")
