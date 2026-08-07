# run.jl
src_dir = "/home/matt/Desktop/research/QG/4Smodel/julia_src/" 
include(src_dir * "diagnostics.jl")

using LinearAlgebra
using Printf
using JLD2  # For saving/loading data exactly like Python's pickle and npz
using PyPlot

# PyPlot.pygui(false)
# =============================================================================
# Parameters
# =============================================================================
#=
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

ndays  = 1.0  # Kept small for testing
nsteps = round(Int, ndays * 24 * 3600 / dt)
log_every = 10

# =============================================================================
# Save directory setup
# =============================================================================
base_path = "/home/matt/Desktop/research/QG/4Smodel/julia_output/" #
base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy, 
                    N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)

param_str = replace(base_str, "-" => "m")
save_dir = joinpath(base_path, param_str * "/")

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
    
    # In a full implementation, you would reconstruct the QGModel from model_state here
    println("Restart logic triggered (placeholder).")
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

=#

# Create 1D wavenumber vectors (same as Python logic)
k_1d = fftfreq(model.n, model.n / model.a * 2π)[1:div(model.n, 2)+1]
l_1d = fftfreq(model.n, model.n / model.a * 2π)

# Run the analyzer
w, v = linstab(model, k_1d, l_1d)

# w[:, :, 1] now contains the fastest growing modes (maximum imaginary part)
println("Maximum growth rate: ", maximum(imag.(w)))


# =============================================================================
# Plotting Utilities & LSA Visualization (Append to run_linear_analysis.jl)
# =============================================================================
using PyPlot

# Helper to find local maxima (equivalent to scipy.signal.find_peaks)
function find_peaks(y)
    peaks = Int[]
    for i in 2:length(y)-1
        if y[i] > y[i-1] && y[i] > y[i+1]
            push!(peaks, i)
        end
    end
    return peaks
end

# Helper to unwrap phase angles (equivalent to np.unwrap)
function unwrap_phase(p)
    p_out = copy(p)
    for i in 2:length(p_out)
        d = p_out[i] - p_out[i-1]
        while d > π
            p_out[i:end] .-= 2π
            d = p_out[i] - p_out[i-1]
        end
        while d < -π
            p_out[i:end] .+= 2π
            d = p_out[i] - p_out[i-1]
        end
    end
    return p_out
end

function get_continuous_amp_phase(sheet_psi, m::QGModel, k_mag)
    z_all = Float64[]; psi_all = ComplexF64[]
    depth_offset = 0.0

    for i in 1:3
        # 100 points per layer for a perfectly smooth curve
        z = range(0, m.H[i], length=100)
        mu = m.N[i] * k_mag / m.f
        
        psi_top = sheet_psi[i]
        psi_bot = sheet_psi[i+1]

        for z_val in z
            if mu == 0.0
                psi = psi_top * (m.H[i] - z_val) / m.H[i] + psi_bot * z_val / m.H[i]
            else
                psi = (psi_top * sinh(mu * (m.H[i] - z_val)) + psi_bot * sinh(mu * z_val)) / sinh(mu * m.H[i])
            end
            push!(z_all, -(depth_offset + z_val))
            push!(psi_all, psi)
        end
        depth_offset += m.H[i]
    end

    amp_cont = abs.(psi_all)
    phase_cont = unwrap_phase(angle.(psi_all)) .* (180.0 / π)

    # Pluck exact discrete values at layer interfaces (indices 1, 100, 200, 300)
    idx_sheets = [1, 100, 200, 300]
    amp_discrete = amp_cont[idx_sheets]
    phase_discrete = phase_cont[idx_sheets]

    return z_all, amp_cont, phase_cont, amp_discrete, phase_discrete
end

# =============================================================================
# Plot 1: Linear Stability Spectra and Continuous Mode Structure
# =============================================================================
println("Generating LSA Spectra Plot...")

# High-res logarithmic grid for plotting (like Python)
k_plot = 2 * π .* (10 .^ range(-6, stop=-3, length=500))
l_plot = [0.0]

w_plot, v_plot = linstab(model, k_plot, l_plot)

# Squeeze redundant l dimension (l_plot length is 1)
w_2d = w_plot[1, :, :]
v_2d = v_plot[1, :, :, :]

# Fastest growing mode is always index 1 because we sorted descending in linstab
max_growth = imag.(w_2d[:, 1])
max_growth_phase_speed = real.(w_2d[:, 1]) ./ k_plot

peak_indices = find_peaks(max_growth)
if length(peak_indices) > 3
    # Keep the top 3 highest peaks
    sorted_peaks = sort(peak_indices, by = i -> max_growth[i])
    peak_indices = sort(sorted_peaks[end-2:end])
end

peak_colors = ["crimson", "dodgerblue", "forestgreen"]
sheet_depths = [0.0, -model.H[1], -(model.H[1]+model.H[2]), -sum(model.H)]

fig, ax = subplots(2, 2, figsize=(14, 8))

# Background Spectra (Tiny dots)
ax[1, 1].semilogx(k_plot ./ (2π), real.(w_2d) ./ k_plot, color="lightgray", linestyle="none", marker=".", markersize=2)
ax[2, 1].semilogx(k_plot ./ (2π), imag.(w_2d) .* (86400*7), color="lightgray", linestyle="none", marker=".", markersize=2)

# Envelopes
ax[1, 1].semilogx(k_plot ./ (2π), max_growth_phase_speed, color="black", linewidth=1.5, label="Fastest Modes Envelope")
ax[2, 1].semilogx(k_plot ./ (2π), max_growth .* (86400*7), color="black", linewidth=1.5)

for (idx, peak_k_idx) in enumerate(peak_indices)
    k_peak = k_plot[peak_k_idx]
    color = peak_colors[mod1(idx, length(peak_colors))]
    label_name = @sprintf("Peak %d (k/2π=%.1e)", idx, k_peak/(2π))

    ax[1, 1].plot(k_peak / (2π), max_growth_phase_speed[peak_k_idx], marker="X", color=color, markersize=9, zorder=5)
    ax[2, 1].plot(k_peak / (2π), max_growth[peak_k_idx] * (86400*7), marker="X", color=color, markersize=9, zorder=5, label=label_name)

    eigenvector = v_2d[peak_k_idx, :, 1]
    eigenvector ./= eigenvector[1] # Normalize to surface

    z_cont, amp_cont, phase_cont, amp_disc, phase_disc = get_continuous_amp_phase(eigenvector, model, k_peak)

    # Amplitude Panel
    ax[1, 2].plot(amp_cont, z_cont, color=color, linewidth=2, label="Peak $idx")
    ax[1, 2].plot(amp_disc, sheet_depths, marker="o", linestyle="none", color=color)

    # Phase Panel
    ax[2, 2].plot(phase_cont, z_cont, color=color, linewidth=2)
    ax[2, 2].plot(phase_disc, sheet_depths, marker="o", linestyle="none", color=color)
end

ax[1, 1].set_ylabel("Phase speed (m/s)")
ax[2, 1].set_ylabel("Growth rate (1/week)")
ax[2, 1].set_xlabel("Wavenumber \$k / 2\\pi\$ (1/m)")
ax[1, 1].grid(true, which="both", alpha=0.3)
ax[2, 1].grid(true, which="both", alpha=0.3)
ax[1, 1].legend(loc="lower left")
ax[2, 1].legend(loc="lower left")
ax[1, 1].set_title("Phase Speed Spectrum")
ax[2, 1].set_title("Growth Rate Spectrum")

ax[1, 2].set_xlabel("Absolute Amplitude")
ax[1, 2].set_ylabel("Depth (m)")
ax[1, 2].grid(true, alpha=0.3)
ax[1, 2].legend()
ax[1, 2].set_title("Continuous Vertical Structure (Amplitude)")

ax[2, 2].set_xlabel("Phase Angle (Degrees)")
ax[2, 2].set_ylabel("Depth (m)")
ax[2, 2].grid(true, alpha=0.3)
ax[2, 2].set_title("Continuous Vertical Structure (Phase Tilt)")

tight_layout()
savefig(joinpath(save_dir, "LSA_Continuous_AmpPhase.png"))
close(fig)


# =============================================================================
# Plot 2: Green's Functions (Delta Forcings)
# =============================================================================
println("Generating Green's Functions Plot...")

fig, axs = subplots(1, 4, figsize=(10, 6), sharey=true)

bauhaus_colors = [
    [0.267, 0.400, 0.678],  
    [0.369, 0.541, 0.369],  
    [0.690, 0.290, 0.259],  
    [0.612, 0.376, 0.722]   
]

ks_greens = 2π ./ [5e3, 25e3, 125e3]
labels_greens = ["\$|\\mathbf{k}|^{-1} = 5\$ km", "\$|\\mathbf{k}|^{-1} = 25\$ km", "\$|\\mathbf{k}|^{-1} = 125\$ km"]
delta_labels = ["\$\\delta(z-z_{s})\$", "\$\\delta(z-z_{3/2})\$", "\$\\delta(z-z_{5/2})\$", "\$\\delta(z-z_{b})\$"]

for (i_k, k_val) in enumerate(ks_greens)
    # Generate the 4x4 matrix for this specific wavenumber
    # Note: we use kh as a 1x1x1 array to reuse build_L_matrix 
    kh_arr = reshape([k_val], 1, 1, 1)
    L_mat = build_L_matrix(kh_arr, model.f, model.N, model.H, 1, 1)
    A = L_mat[1, 1, :, :]

    for i in 1:4
        q = zeros(4)
        q[i] = 1.0
        psi_sheet = A \ q  # Solve A * psi = q

        z_cont, amp_cont, _, _, _ = get_continuous_amp_phase(psi_sheet, model, k_val)
        
        # Normalize relative to max absolute value
        amp_cont ./= maximum(abs.(amp_cont))
        
        axs[i].plot(amp_cont, z_cont, color=bauhaus_colors[i_k], linewidth=3, label=labels_greens[i_k])
        
        if i_k == 1
            axs[i].set_title(delta_labels[i], fontsize=20)
            axs[i].grid(true)
            axs[i].set_xlabel("\$\\psi\$ amp.", fontsize=20)
        end
    end
end

axs[1].set_ylabel("Depth (m)", fontsize=20)
axs[1].legend(loc="lower right", fontsize=12, bbox_to_anchor=(1.5, 0.0))
axs[2].set_zorder(-1)

savefig(joinpath(save_dir, "Greens_fcns.png"))
close(fig)


# =============================================================================
# Plot 3: Vertical Modes for specific Wavenumber
# =============================================================================
println("Generating Vertical Modes Plot...")

k_mode = 2π / 50e3
kh_arr = reshape([k_mode], 1, 1, 1)
L_mat = build_L_matrix(kh_arr, model.f, model.N, model.H, 1, 1)
A = L_mat[1, 1, :, :]
Linv = inv(A)

evals, evecs = eigen(Linv)

fig, axs = subplots(1, 4, figsize=(12, 7), sharey=true)

for i in 1:4
    vec = evecs[:, i]
    vec ./= maximum(abs.(vec))
    
    # z_cont has 100 points per layer (300 total)
    z_cont, _, _, _, _ = get_continuous_amp_phase(vec, model, k_mode)
    
    # Generate complex continuous curve to plot real part
    psi_cont = ComplexF64[]
    depth_offset = 0.0
    for layer in 1:3
        # FIX: Changed length from 200 to 100 to match z_cont
        z = range(0, model.H[layer], length=100) 
        mu = model.N[layer] * k_mode / model.f
        for z_val in z
            psi = (vec[layer] * sinh(mu * (model.H[layer] - z_val)) + vec[layer+1] * sinh(mu * z_val)) / sinh(mu * model.H[layer])
            push!(psi_cont, psi)
        end
    end
    
    axs[i].plot(real.(psi_cont), z_cont, "k")
    axs[i].plot(real.(vec), sheet_depths, "ro", markersize=6)
    axs[i].axvline(0, color="gray", linestyle="--")
    
    axs[i].set_title("Mode $i")
end

axs[1].set_ylabel("Depth (m)")
tight_layout()
savefig(joinpath(save_dir, "vert_modes.png"))
close(fig)

println("Plotting complete! Saved to ", save_dir)






PyPlot.pygui(true)

