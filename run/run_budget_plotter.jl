# run.jl
src_dir = "/home/matt/Desktop/research/QG/4Smodel/julia_src/"
include(src_dir * "diagnostics.jl")

using LinearAlgebra
using Printf
using JLD2  # For saving/loading data exactly like Python's pickle and npz
using PyPlot
using FFTW


# =============================================================================
# Parameters
# =============================================================================
f  = 1e-4
N  = [1e-3, 3e-3, 6e-4]
H  = [150.0, 500.0, 2350.0]
Sy = [0.0, 0.0, 0.0]
Sx = [9e-5, 3e-4, 1e-5] 
sx = 0.0
sy = 1e-3

L_domain = 2e6
Nft = 256
dt = 1500.0

ndays  = 150.0  
nsteps = round(Int, ndays * 24 * 3600 / dt)
log_every = 250

# =============================================================================
# Save directory setup
# =============================================================================
base_path = "/home/matt/Desktop/research/QG/4Smodel/julia_output/" #
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy, 
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "_spin_up_ex/")

if !isdir(save_dir)
    mkpath(save_dir)
    println("Created directory: ", save_dir)
end

# =============================================================================
# Initialization
# =============================================================================
restart = false

if restart
    checkpoint_path = joinpath(save_dir, "checkpoint_latest.jld2")
    @load checkpoint_path model_state
    
    # Calculate the new doubled resolution
    new_Nft = model_state.n * 2
    println("Restart logic triggered: Scaling grid from $(model_state.n) to $(new_Nft)")
    
    # Initialize fresh model at DOUBLE resolution
    model = FSS_Model(4, new_Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
    
    # Map the old state into the new model
    double_resolution!(model, model_state)
    
    # --- Physics Setup for New Resolution ---
    kmax = π * new_Nft / L_domain
    model.nu = 1.0 / (kmax^16 * dt)
    model.diffexp = 16.0
    model.hypodiff = [0.0, 0.0, 0.0, 0.0] 
    
    # (Optional) Re-apply any drag logic here
    # init_drag!(model, r_surface=0.0, r_bottom=0.001)
else
    println("Initializing Fresh Model...")
    model = FSS_Model(4, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
    
    # Init PV with noise
    noise = randn(Nft, Nft, 4) * 1e-4
    mul!(model.q, model.plan_f, noise)
    model.q[1, 1, :] .= 0.0 
    
    # --- Exact Python Physics Setup ---
    kmax = π * Nft / L_domain
    model.nu = 1.0 / (kmax^16 * dt)
    model.diffexp = 16.0
    model.hypodiff = [0.0, 0.0, 0.0, 0.0]  
    
    init_drag!(model, r_surface=0.0, r_bottom=0.001)
    
    # Pre-calculate the exponential decay arrays
    update_diffusion!(model)
end

# =============================================================================
# Plot 2D Spectral Budgets
# =============================================================================
# 1. Load the running means and depth targets
budget_file = joinpath(save_dir, "unified_running_means.jld2")
@load budget_file final_budgets z_targets
println("Loaded budgets from: ", budget_file)

# 2. Extract the spatial frequencies from the initialized model
# k is positive only (rfft), l spans negative to positive
k_1d = model.k[1, :, 1]
l_1d = model.l[:, 1, 1]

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
    c = ax.pcolormesh(k_1d, l_shifted, data_shifted, 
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
