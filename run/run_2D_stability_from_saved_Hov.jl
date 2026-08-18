# analyze_stability.jl
src_dir = "/home/matt/Desktop/research/QG/4Smodel/PV_sheet_model/src/"
include(src_dir * "core.jl")               # Needed to build FSS_Model
include(src_dir * "linear_stability.jl")   # Your stability script

using LinearAlgebra
using Printf
using JLD2
using PyPlot
using Statistics

# =============================================================================
# 1. Re-define Parameters (Must exactly match the run that generated the data)
# =============================================================================
#=
f  = 1e-4

N  = [1e-3, 7e-3, 5e-4]
H  = [200.0, 500.0, 3300.0]
Sy = [0.0, 0.0, 0.0]
Sx = [6e-5, 2e-4, 5e-6] 
sx = 0.0
sy = 5e-4

L_domain = 4e6
Nft = 256
dt = 2500.0

# Rebuild the save directory string exactly as in run.jl
nsteps = round(Int, 10.0 * 24 * 3600 / dt) # Match the 10.0 days from your latest script
base_path = "/home/matt/Desktop/research/QG/4Smodel/julia_output/" 
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy, 
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "_quad_drag_only_hinu/")

println("Target directory: ", save_dir)

# =============================================================================
# 2. Re-initialize the Placeholder Model
# =============================================================================
println("Initializing placeholder QGModel for operators...")
model = FSS_Model(4, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
=#
# =============================================================================
# 3. Load & Process the Zonal Flow
# =============================================================================
hovmoller_path = joinpath(save_dir, "hovmoller.jld2")
if !isfile(hovmoller_path)
    error("Could not find hovmoller.jld2 in $save_dir")
end

println("Loading Hovmoller data...")
@load hovmoller_path time_Hov u_zm

# u_zm has shape (Ny, Nz, Nt)
Nt = size(u_zm, 3)

# Average over the second half of the simulation to ignore initial spin-up transients
spinup_idx = div(Nt, 2) + 1
u_mean = dropdims(mean(u_zm[:, :, spinup_idx:end], dims=3), dims=3)

println("Time-averaged background flow shape: ", size(u_mean))

# =============================================================================
# 4. Perform 2D Meridional Linear Stability Analysis
# =============================================================================
# Define the range of zonal wavenumbers to analyze (e.g., first 64 modes)
# mode 1 is fundamental wavelength (L_domain), mode 64 is L_domain / 64
max_mode = 64
k_vec = (2π / L_domain) .* collect(1:max_mode)
wavelengths = L_domain ./ collect(1:max_mode) ./ 1000.0 # Wavelengths in km

println("Computing eigenvalues for $(length(k_vec)) wavenumbers...")
w_out, v_out = linstab_meridional(model, u_mean, k_vec)

# Extract the maximum growth rate (largest imaginary part) for each k
max_growth_rates = [maximum(imag.(w_out[i, :])) for i in 1:length(k_vec)]

# Convert growth rates to inverse days for intuitive reading (1 / days)
growth_rates_per_day = max_growth_rates .* (24 * 3600.0)

# =============================================================================
# 5. Plotting
# =============================================================================
println("Generating stability plots...")
PyPlot.pygui(false)

y_coords = range(0, stop=L_domain, length=Nft) ./ 1000.0 # km

fig, axs = subplots(2, 1, figsize=(10, 10))

# Top Panel: Time-Averaged Zonal Jets
ax1 = axs[1]
for z in 1:model.nz
    ax1.plot(y_coords, u_mean[:, z], label="Layer $z", linewidth=2)
end
ax1.set_title("Time-Averaged Background Flow U(y, z)")
ax1.set_xlabel("Meridional Distance y (km)")
ax1.set_ylabel("Zonal Velocity (m/s)")
ax1.legend(loc="upper right")
ax1.grid(true, alpha=0.3)

# Bottom Panel: Growth Rates vs Wavelength
ax2 = axs[2]
ax2.plot(wavelengths, growth_rates_per_day, "r-o", linewidth=2, markersize=4)
ax2.set_title("2D Meridional Instability Growth Rates")
ax2.set_xlabel("Zonal Wavelength (km)")
ax2.set_ylabel("Max Growth Rate (days⁻¹)")
ax2.set_xlim(maximum(wavelengths), 0) # Flip X-axis so longest waves are on the left
ax2.grid(true, alpha=0.3)

# Mark the most unstable wavelength
max_rate, max_idx = findmax(growth_rates_per_day)
ax2.axvline(wavelengths[max_idx], color="k", linestyle="--", alpha=0.5)
ax2.text(wavelengths[max_idx], max_rate * 1.05, 
         @sprintf(" Most Unstable: %.1f km", wavelengths[max_idx]), 
         ha="right")

tight_layout()
plot_path = joinpath(save_dir, "linear_stability_analysis.png")
fig.savefig(plot_path, dpi=200)
close(fig)

println("Done! Saved plot to: ", plot_path)
