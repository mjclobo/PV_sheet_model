using JLD2
using PyPlot

PyPlot.pygui(true)

# name save dir
base_path = "/home/matt/Desktop/research/QG/4Smodel/julia_output/" #
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy,
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "_spin_up_ex/")

# Load the entire file into a dictionary

function load_diag_dict(save_dir, filename)
    data = load(save_dir*filename)
    
    println("Dynamically loading the following variables into the workspace:")

    # Loop through the dictionary and create variables dynamically
    for (key, value) in data
        # Convert the string key (e.g., "K_k") into a Julia Symbol (e.g., :K_k)
        sym = Symbol(key)
    
        # Dynamically assign the value to the variable name in the Main (global) scope
        Core.eval(Main, Expr(:(=), sym, value))
    
        # Print the name of the variable that was just created
        println(" -> ", key)
    end
end


load_diag_dict(save_dir, "unified_running_means.jld2")
load_diag_dict(save_dir, "core_stats.jld2")


#########################################################
## Plotting
#########################################################
fig, ax = plt.subplots(1, 1, figsize=(10,10))

plt.plot(time ./ 86400.0, eke[:, 1], label="Surface EKE")










