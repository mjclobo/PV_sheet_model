# run.jl
src_dir = "/home/matt/Desktop/research/QG/4Smodel/julia_src/"
include(src_dir * "diagnostics.jl")

using LinearAlgebra
using Printf
using JLD2  # For saving/loading data exactly like Python's pickle and npz
using Random: seed!

# =============================================================================
# Parameters
# =============================================================================
f  = 1e-4

#N  = [1e-3, 3e-3, 6e-4]

#=
# This produces strong jets with no hypodiff!
N  = [2e-3, 8e-3, 6e-4]
H  = [200.0, 500.0, 3300.0]
Sy = [0.0, 0.0, 0.0]
Sx = [6e-5, 1e-4, 5e-6] 
sx = 0.0
sy = 5e-4
=#

N  = [1e-3, 7e-3, 5e-4]
H  = [200.0, 500.0, 3300.0]
Sy = [0.0, 0.0, 0.0]
Sx = [6e-5, 2e-4, 5e-6] 
sx = 0.0
sy = 0.0 # 5e-4

L_domain = 4e6
Nft = 256
dt = 2500.0

ndays  = 1500.0  
nsteps = round(Int, ndays * 24 * 3600 / dt)
log_every = 250


#######################################
## INFO
#######################################
println("\n" * "="^45)
println("  Deformation Radii & Vertical Scales")
println("="^45)

# 1. Local layer-wise deformation radii: R_i = N_i * H_i / f
for i in 1:length(N)
    Rd_local = (N[i] * H[i]) / f
    @printf("  Layer %d Local Rd  : %7.2f km  (N = %.2e s⁻¹, H = %.0f m)\n", 
            i, Rd_local / 1000.0, N[i], H[i])
end

# 2. System-wide 1st Baroclinic Deformation Radius (WKB approximation)
Rd_1st = sum(N .* H) / (π * f)
@printf("  1st Baroclinic Rd : %7.2f km\n", Rd_1st / 1000.0)
println("="^45 * "\n")

# =============================================================================
# Save directory setup
# =============================================================================
base_path = "/home/matt/Desktop/research/QG/4Smodel/julia_output/" #
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy, 
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "_quad_drag_only_hinu/")

if !isdir(save_dir)
    mkpath(save_dir)
    println("Created directory: ", save_dir)
end

# =============================================================================
# Initialization
# =============================================================================

# Configuration flags
restart = false
double_res = false  # Set to true to double grid size, false to maintain resolution

if restart
    checkpoint_path = joinpath(save_dir, "checkpoint_latest.jld2")
    if !isfile(checkpoint_path)
        error("Checkpoint file not found: $checkpoint_path")
    end

    # Load saved state from JLD2
    @load checkpoint_path q clock
    saved_q = q
    saved_clock = clock
    
    # Infer saved resolution from spectral array shape (N/2+1, N, Nz)
    saved_Nft = size(saved_q, 2)

    if double_res
        new_Nft = 2 * saved_Nft
        dt = dt / 2.0  # Halve timestep to maintain CFL stability at 2x resolution

        # Instantiate higher-resolution model
        model = FSS_Model(4, new_Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)

        # Zero out spectral array and interpolate low-resolution modes
        fill!(model.q, 0.0 + 0.0im)
        half_old = div(saved_Nft, 2)
        old_nk = div(saved_Nft, 2) + 1

        # Copy positive and negative l frequencies in column-major layout
        model.q[1:old_nk, 1:half_old, :] .= saved_q[:, 1:half_old, :]
        model.q[1:old_nk, new_Nft - half_old + 1:new_Nft, :] .= saved_q[:, half_old + 1:saved_Nft, :]
        
        # Scale spectral coefficients by 4 for grid point expansion
        model.q .*= 4.0

        println("Model restarted from resolution $(saved_Nft) and doubled to $(new_Nft)")
    else
        new_Nft = saved_Nft

        # Instantiate model at the same resolution
        model = FSS_Model(4, new_Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
        model.q .= saved_q

        println("Model restarted with same resolution $(saved_Nft)")
    end

    # Set clock to saved simulation time
    model.clock = saved_clock

    # --- Physics Setup for New Resolution ---
    kmax = π * new_Nft / L_domain
    model.nu = 1.0 / (kmax^8 * dt)
    model.diffexp = 8.0
    model.hypodiff = [0.0, 0.0, 0.0, 0.0]

    init_drag!(model, r_surface=0.0, r_bottom=0.0)

    # Pre-calculate the exponential decay arrays
    update_diffusion!(model)

else
    println("Initializing Fresh Model...")
    model = FSS_Model(4, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)

    # Init PV with noise
    seed!(1234)
    noise = randn(Nft, Nft, 4) * 1e-3
    mul!(model.q, model.plan_f, noise)
    model.q[1, 1, :] .= 0.0 + 0.0im

    # --- Exact Python Physics Setup ---
    kmax = π * Nft / L_domain
    model.nu = 10.0 / (kmax^10 * dt)
    model.diffexp = 10.0
    model.hypodiff = 0.0 .* 1e-16 .* ones(4)

    init_drag!(model, r_surface=0.0, r_bottom=0.0)

    # Pre-calculate the exponential decay arrays
    update_diffusion!(model)
end


#=
if restart
    checkpoint_path = joinpath(save_dir, "checkpoint_latest.jld2")
    @load checkpoint_path model_state
   

   
    # --- Physics Setup for New Resolution ---
    kmax = π * new_Nft / L_domain
    model.nu = 1.0 / (kmax^8 * dt)
    model.diffexp = 8.0
    model.hypodiff = [0.0, 0.0, 0.0, 0.0] 
    
    init_drag!(model, r_surface=0.0, r_bottom=0.001)
    
    # Pre-calculate the exponential decay arrays
    update_diffusion!(model)
else
    println("Initializing Fresh Model...")
    model = FSS_Model(4, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
    
    # Init PV with noise
    seed!(1234)
    noise = randn(Nft, Nft, 4) * 1e-3
    mul!(model.q, model.plan_f, noise)
    model.q[1, 1, :] .= 0.0 
    
    # --- Exact Python Physics Setup ---
    kmax = π * Nft / L_domain
    model.nu =  10.0 / (kmax^8 * dt)
    model.diffexp = 8.0
    model.hypodiff = 0.0 .* 1e-16 .* ones(4)  
    
    init_drag!(model, r_surface=0.0, r_bottom=0.001)
    
    # Pre-calculate the exponential decay arrays
    update_diffusion!(model)
end
=#


# =============================================================================
# Diagnostics Setup
# =============================================================================
stats = CoreStatsTracker(12 * 3600.0) # 

# Track budgets at specific depths
z_targets = [0.0, -H[1], -H[1]-H[2]] 
budgets = UnifiedQGBudgets(3600.0 * 24.0, z_targets, model.n)

# Generate a 4-panel PV/EKE snapshot every 5 days
plot_freq = 15.0 * 86400.0
plotter = SnapshotPlotter(plot_freq, save_dir, stats)

# define diags tuple
diags = (stats, budgets, plotter)

# =============================================================================
# Main Loop
# =============================================================================
PyPlot.pygui(false)

simulate!(model, nsteps, diags, log_every=150)

PyPlot.pygui(true)
# =============================================================================
# Save Data to Disk
# =============================================================================
println("Saving data to disk...")

# Save EKE tracker data
tracker_file = joinpath(save_dir, "core_stats.jld2")
t_hist_arr = stats.t_history
eke_hist_arr = hcat(stats.eke_history...)' # Convert to matrix
@save tracker_file time=t_hist_arr eke=eke_hist_arr
println("Saved stats to: ", tracker_file)

# Save running mean budgets
final_budgets = get_running_means(budgets)
if !isnothing(final_budgets)
    budget_file = joinpath(save_dir, "unified_running_means.jld2")
    
    # Save the entire dictionary of 15 variables, plus the z_targets array
    @save budget_file final_budgets z_targets
    
    println("Saved all 14 budget terms and w_rms to: ", budget_file)
end

# Save model checkpoint (to restart later)
checkpoint_file = joinpath(save_dir, "checkpoint_latest.jld2")
q_state = model.q
clock_state = model.clock
@save checkpoint_file q=q_state clock=clock_state
println("Saved model checkpoint to: ", checkpoint_file)

println("Run finished")





