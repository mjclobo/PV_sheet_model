using JLD2
using PyPlot
using Printf

# =============================================================================
# Load Data
# =============================================================================
println("Loading data from: ", save_dir)

# 1. Load Hovmöller Data
hov_file = joinpath(save_dir, "hovmoller.jld2")
@load hov_file time_Hov u_zm
time_days = time_Hov ./ 86400.0
y_km = range(0, L_domain, length=Nft) ./ 1000.0

# 2. Load Eddy Flux Data
eddy_file = joinpath(save_dir, "eddy_fluxes.jld2")
@load eddy_file final_eddy_fluxes
v_zeta = final_eddy_fluxes["v_zeta_flux"]
v_b = final_eddy_fluxes["v_b_flux"]
z_targs = final_eddy_fluxes["z_targets"]

# Zonal wavenumbers (integer wave modes)
nk = size(v_zeta, 1)
k_modes = 0:(nk - 1)

# =============================================================================
# Plotting Setup
# =============================================================================
# Target the surface layer for the plots
target_layer_zm = 3    # Layer 1 for u_zm (Surface)
target_layer_flux = 3  # Index 1 in z_targets (z = 0.0)

fig, axs = subplots(1, 3, figsize=(18, 5), constrained_layout=true)

# -----------------------------------------------------------------------------
# Panel 1: Hovmöller of Zonal-Mean Zonal Flow (Surface)
# -----------------------------------------------------------------------------
ax1 = axs[1]
u_surf = u_zm[:, target_layer_zm, :] # Shape: (Ny, Nt)
vmax_u = maximum(abs.(u_surf))

c1 = ax1.pcolormesh(time_days, y_km, u_surf, cmap="RdBu_r", 
                    vmin=-vmax_u, vmax=vmax_u, shading="nearest")
ax1.set_title(@sprintf("Zonal mean zonal flow at z = %.0f m", z_targs[target_layer_zm]))
ax1.set_xlabel("Time (days)")
ax1.set_ylabel("Meridional Distance (km)")
fig.colorbar(c1, ax=ax1, label="u (m/s)")

# -----------------------------------------------------------------------------
# Panel 2: Eddy Heat Flux (v'b') vs y and k
# -----------------------------------------------------------------------------
ax2 = axs[2]
# Shape of fluxes is (Nk, Ny, N_targets). We transpose to plot y on the vertical axis.
vb_surf = v_b[:, :, target_layer_flux]' 

# We ignore k=0 (the mean flow) to highlight the eddy scales
vmax_vb = maximum(abs.(vb_surf[:, 2:end])) 

c2 = ax2.pcolormesh(k_modes[2:end], y_km, vb_surf[:, 2:end], cmap="PRGn", 
                    vmin=-vmax_vb, vmax=vmax_vb, shading="nearest")
ax2.set_title(@sprintf("Eddy Heat Flux at z = %.0f m", z_targs[target_layer_flux]))
ax2.set_xlabel("Zonal Wavenumber")
ax2.set_ylabel("Meridional Distance (km)")
ax2.set_xlim(1, 30) # Zoom in on the active mesoscale wavenumbers
fig.colorbar(c2, ax=ax2, label="v'b'")

# -----------------------------------------------------------------------------
# Panel 3: Eddy Vorticity Flux (v'ζ') vs y and k
# -----------------------------------------------------------------------------
ax3 = axs[3]
vzeta_surf = v_zeta[:, :, target_layer_flux]'

# Ignore k=0
vmax_vzeta = maximum(abs.(vzeta_surf[:, 2:end]))

c3 = ax3.pcolormesh(k_modes[2:end], y_km, vzeta_surf[:, 2:end], cmap="PuOr", 
                    vmin=-vmax_vzeta, vmax=vmax_vzeta, shading="nearest")
ax3.set_title(@sprintf("Eddy Vorticity Flux at z = %.0f m", z_targs[target_layer_flux]))
ax3.set_xlabel("Zonal Wavenumber")
ax3.set_ylabel("Meridional Distance (km)")
ax3.set_xlim(1, 30) # Zoom in on the active mesoscale wavenumbers
fig.colorbar(c3, ax=ax3, label="v'ζ'")

# =============================================================================
# Save & Show
# =============================================================================
plot_path = joinpath(save_dir, "hovmoller_and_fluxes.png")
savefig(plot_path, dpi=200, bbox_inches="tight")
println("Saved figure to: ", plot_path)

plt.show()
