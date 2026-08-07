# run.jl
src_dir = "/home/matt/Desktop/research/QG/4Smodel/PV_sheet_model/src/"
include(src_dir * "diagnostics.jl")

using LinearAlgebra
using Printf
using JLD2  # For saving/loading data exactly like Python's pickle and npz
using PyPlot
using FFTW



# =============================================================================
# Plot 2D Spectral Budgets
# =============================================================================
# 1. Load the running means and depth targets
budget_file = joinpath(save_dir, "unified_running_means.jld2")
@load budget_file final_budgets z_targets
println("Loaded budgets from: ", budget_file)

# 2. Extract the spatial frequencies from the initialized model
# k is positive only (rfft), l spans negative to positive
k_1d = model.k[:]   # [1, :, 1]
l_1d = model.l[:]   # [:, 1, 1]

# Shift the meridional wavenumber l so 0 is in the middle of the y-axis
l_shifted = fftshift(l_1d)

# 3. Setup a 4-panel plot for a few key terms
fig, axs = subplots(2, 2, figsize=(14, 10))
terms = ["K_k", "P_k", "KE_nonlin", "APE_mean_conv"]
titles = ["Kinetic Energy (K_k)", "Available Potential Energy (P_k)", 
          "Nonlinear KE Transfer", "Mean-to-Eddy APE Conversion"]

# Pick which depth target to visualize (1 = first depth in z_targets)
target_idx = 1
depth_label = z_targets[target_idx]

for i in 1:4
    ax = axs[i]
    term = terms[i]
    
    # Extract the 2D slice for this specific depth
    data_2d = final_budgets[term][:, :, target_idx]
    
    # Shift the data along the l-dimension (rows) to match l_shifted
    data_shifted = fftshift(data_2d, 1)
    
    # Determine colormap and symmetric/asymmetric limits
    if term == "K_k" || term == "P_k"
        # Positive definite energy reservoirs
        cmap = "magma"
        vmin = 0.0
        vmax = maximum(data_shifted)
    else
        # Fluxes/Transfers (can be negative or positive)
        cmap = "RdBu_r"
        vmax = maximum(abs.(data_shifted))
        # Handle the edge case of an empty array (like at initialization)
        vmax = vmax == 0.0 ? 1.0 : vmax 
        vmin = -vmax
    end
    
    # Plot using pcolormesh (shading="nearest" ensures grid boxes line up cleanly)
    c = ax.pcolormesh(k_1d, l_shifted, data_shifted', 
                      cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
    
    fig.colorbar(c, ax=ax)
    ax.set_title(titles[i], fontsize=14)
    ax.set_xlabel("Zonal wavenumber \$k\$")
    ax.set_ylabel("Meridional wavenumber \$l\$")
end

fig.suptitle("2D Spectral Budgets at \$z = $depth_label\$ m", fontsize=18)
tight_layout()

out_file = joinpath(save_dir, "budget_spectra_2D.png")
savefig(out_file)
println("Saved 2D spectra plot to: ", out_file)
close(fig)
