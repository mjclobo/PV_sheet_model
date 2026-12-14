# analysis.jl -- load saved diagnostics and plot.
#
# Run it after a model run in the same session (it uses the run's parameters Nft, L_domain, dt,
# sx, sy, N, H, Sx, nsteps to find the output folder), e.g. after examples/run_example.jl.
using JLD2
using PyPlot
using Printf

PyPlot.pygui(true)

# name save dir (a `base_path` already defined by the run script takes precedence)
base_path = @isdefined(base_path) ? base_path : "/home/matt/Desktop/research/QG/4Smodel/julia_output/"
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy,
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "_spin_up_ex/")

# Load a saved diagnostics file and create its variables in the workspace
function load_diag_dict(save_dir, filename)
    path = joinpath(save_dir, filename)
    isfile(path) || error("Diagnostics file not found: $path")
    data = load(path)

    println("Dynamically loading the following variables from $filename into the workspace:")
    for (key, value) in data
        # Convert the string key (e.g., "K_k") into a Julia Symbol (e.g., :K_k)
        sym = Symbol(key)
        # Dynamically assign the value to the variable name in the Main (global) scope
        Core.eval(Main, Expr(:(=), sym, value))
        println(" -> ", key)
    end
end

load_diag_dict(save_dir, "unified_running_means.jld2")   # final_budgets, z_targets
load_diag_dict(save_dir, "core_stats.jld2")              # time_hist, eke  (eke has shape (n_times, nz))

#########################################################
## Plotting
#########################################################
fig, ax = plt.subplots(1, 1, figsize=(10, 10))

# NOTE: the saved time axis is `time_hist` (the old script used `time`, which is Base.time).
ax.plot(time_hist ./ 86400.0, eke[:, 1], label="Surface EKE")
ax.set_xlabel("time (days)")
ax.set_ylabel("EKE")
ax.legend()
