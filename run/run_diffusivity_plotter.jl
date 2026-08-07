# postprocess.jl
using JLD2
using PyPlot
using Statistics
using Printf

# =============================================================================
# 1. Model Parameters (Match your run.jl exactly)
# =============================================================================
L_domain = 4e6
Nft = 256
dy = L_domain / Nft
y_coords = range(0, stop=L_domain-dy, length=Nft) ./ 1000.0 # y in km

# Wavenumber array
k_x = (2π / L_domain) .* collect(0:(Nft/2))

# Background Tracer Gradient used in the run
Γ = 1.0

# Directory where data was saved
# save_dir = "/home/matt/Desktop/research/QG/4Smodel/julia_output/QG_Nft256_L4.0e+06_dt2500_sx0.0e+00_sy5.0e-04_N_1.0e-03_7.0e-03_5.0e-04_H_2.0e+02_5.0e+02_3.3e+03_Sx_6.0e-05_2.0e-04_5.0e-06_steps51840_quad_drag_only_hinu/"

# =============================================================================
# 2. Load Data
# =============================================================================
println("Loading diagnostics...")

# Load Eddy Fluxes
@load joinpath(save_dir, "eddy_fluxes.jld2") final_eddy_fluxes
v_b_flux = final_eddy_fluxes["v_b_flux"] # (Nk, Ny, Nz)
v_c_flux = final_eddy_fluxes["v_c_flux"]
db_dy    = final_eddy_fluxes["db_dy"]    # (Ny, Nz)
dc_dy    = final_eddy_fluxes["dc_dy"]
z_targets = final_eddy_fluxes["z_targets"]

# Load Phase Speeds
@load joinpath(save_dir, "phase_speeds.jld2") final_speeds
c_w   = final_speeds["c_w"]            # (Nk, Ny, Nz)
power = final_speeds["power_spectrum"] # (Nk, Ny, Nz)

# Load Zonal Mean Flow
@load joinpath(save_dir, "hovmoller.jld2") time_Hov u_zm
# u_zm is (Ny, Nz_model, Nt). We need the time-mean.
u_zm_mean = dropdims(mean(u_zm, dims=3), dims=3)

# =============================================================================
# 3. Compute Diffusivities & Phase Speeds
# =============================================================================
println("Computing physical metrics...")

# A. Energy-Weighted Mean Phase Speed
# c_w_mean = sum(c_w * power) / sum(power) across all k
c_w_mean = zeros(Nft, length(z_targets))
for i in 1:length(z_targets)
    for y in 1:Nft
        tot_power = sum(power[:, y, i])
        if tot_power > 0
            c_w_mean[y, i] = sum(c_w[:, y, i] .* power[:, y, i]) / tot_power
        else
            c_w_mean[y, i] = 0.0
        end
    end
end

# B. Helper function to safely divide by gradients (avoiding infinity at zeros)
function safe_diffusivity(flux, gradient; grad_threshold=1e-10)
    kappa = zeros(length(flux))
    for i in 1:length(flux)
        if abs(gradient[i]) > grad_threshold
            kappa[i] = -flux[i] / gradient[i]
        else
            kappa[i] = NaN # Mask out regions where gradient approaches zero
        end
    end
    return kappa
end

# C. Total Bulk Diffusivities
# Sum fluxes over all wavenumbers (dim=1)
v_b_bulk = dropdims(sum(v_b_flux, dims=1), dims=1)
v_c_bulk = dropdims(sum(v_c_flux, dims=1), dims=1)

# Total tracer gradient = perturbation gradient + background gradient
total_dc_dy = dc_dy .+ Γ

kappa_b = zeros(Nft, length(z_targets))
kappa_c = zeros(Nft, length(z_targets))

for i in 1:length(z_targets)
    kappa_b[:, i] = safe_diffusivity(v_b_bulk[:, i], db_dy[:, i])
    kappa_c[:, i] = safe_diffusivity(v_c_bulk[:, i], total_dc_dy[:, i])
end

# D. Scale-Dependent Tracer Diffusivities
# Define a wavelength cutoff, e.g., 50 km
lambda_cutoff = 50e3 
k_cutoff = 2π / lambda_cutoff

# Find the index in k_x corresponding to the cutoff
k_idx = findfirst(x -> x >= k_cutoff, k_x)
if isnothing(k_idx); k_idx = length(k_x); end

v_c_meso = dropdims(sum(v_c_flux[1:k_idx-1, :, :], dims=1), dims=1)
v_c_subm = dropdims(sum(v_c_flux[k_idx:end, :, :], dims=1), dims=1)

kappa_c_meso = zeros(Nft, length(z_targets))
kappa_c_subm = zeros(Nft, length(z_targets))

for i in 1:length(z_targets)
    # Divide BOTH by the total gradient to partition the bulk transport
    kappa_c_meso[:, i] = safe_diffusivity(v_c_meso[:, i], total_dc_dy[:, i])
    kappa_c_subm[:, i] = safe_diffusivity(v_c_subm[:, i], total_dc_dy[:, i])
end

# =============================================================================
# 4. Plotting
# =============================================================================
println("Generating plots...")
PyPlot.pygui(false)

z_idx = 1 # We will plot the surface layer first
depth_label = "Surface"

fig, axs = subplots(3, 1, figsize=(10, 12), sharex=true)

# Plot 1: Zonal Jet vs Phase Speed (Ferrari & Nikurashin suppression check)
ax1 = axs[1]
ax1.plot(y_coords, u_zm_mean[:, z_idx], "k-", linewidth=2, label="Mean Flow U(y)")
ax1.plot(y_coords, c_w_mean[:, z_idx], "r--", linewidth=2, label="Energy-weighted c_w")
ax1.set_ylabel("Velocity (m/s)")
ax1.set_title("Mean Zonal Flow vs. Eddy Phase Speed at $depth_label")
ax1.legend(loc="upper right")
ax1.grid(true, alpha=0.3)

# Plot 2: Tracer vs. Buoyancy Bulk Diffusivities (Smith & Marshall check)
ax2 = axs[2]
ax2.plot(y_coords, kappa_c[:, z_idx], "g-", linewidth=2, label="Tracer Diffusivity (κ_c)")
ax2.plot(y_coords, kappa_b[:, z_idx], "b--", linewidth=1.5, label="Buoyancy Diffusivity (κ_b)")
ax2.set_ylabel("Diffusivity (m^2/s)")
ax2.set_title("Bulk Diffusivities at $depth_label")
# Limit y-axis to ignore extreme spikes caused by zero-gradient crossings
ax2.set_ylim(-1000, 10000) 
ax2.legend(loc="upper right")
ax2.grid(true, alpha=0.3)

# Plot 3: Scale-Dependent Tracer Diffusivities
ax3 = axs[3]
ax3.plot(y_coords, kappa_c_meso[:, z_idx], "m-", linewidth=2, label="Mesoscale κ_c (λ > 50km)")
ax3.plot(y_coords, kappa_c_subm[:, z_idx], "c-", linewidth=2, label="Submesoscale κ_c (λ < 50km)")
ax3.set_xlabel("Meridional Distance y (km)")
ax3.set_ylabel("Diffusivity (m^2/s)")
ax3.set_title("Scale-Dependent Tracer Diffusivity at $depth_label")
ax3.set_ylim(-500, 5000)
ax3.legend(loc="upper right")
ax3.grid(true, alpha=0.3)

tight_layout()
fig.savefig(joinpath(save_dir, "diffusivity_analysis.png"), dpi=200)
close(fig)

println("Saved plot to: ", joinpath(save_dir, "diffusivity_analysis.png"))
