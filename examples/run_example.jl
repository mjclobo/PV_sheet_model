# examples/run_example.jl -- a small end-to-end run: model + tracer + diagnostics + saving.
#
#   CPU:  julia --project=. examples/run_example.jl
#   GPU:  USE_GPU=1 julia --project=. examples/run_example.jl      (needs `] add CUDA`)
#
# Environment overrides for quick tests: QG_N (grid), QG_NSTEPS, QG_OUT (output folder).
using Printf, JLD2

const USE_GPU = get(ENV, "USE_GPU", "0") == "1"
src_dir = joinpath(@__DIR__, "..", "src") * "/"
USE_GPU && @eval using CUDA

include(src_dir * "diagnostics.jl")      # includes core.jl, tracer.jl, linear_stability.jl
include(src_dir * "gpu_mirror.jl")
include(src_dir * "zonal_pv_tracker.jl")

# ---------------- parameters (names match analysis/analysis.jl) ----------------
nz        = 4
Nft       = parse(Int, get(ENV, "QG_N", "32"))
L_domain  = 2.0e6
dt        = 600.0
nsteps    = parse(Int, get(ENV, "QG_NSTEPS", "60"))
f         = 1e-4
N         = [2e-3, 3e-3, 4e-3]
H         = [800.0, 1200.0, 2000.0]
Sx        = [1e-4, 8e-5, 5e-5]
Sy        = [0.0, 0.0, 0.0]
sx, sy    = 0.0, 0.0                     # bottom topographic slopes (stored on the model)
base_path = get(ENV, "QG_OUT", joinpath(@__DIR__, "..", "output")) * "/"

base_str = @sprintf("QG_Nft%d_L%.1e_dt%.0f_sx%.1e_sy%.1e_N_%.1e_%.1e_%.1e_H_%.1e_%.1e_%.1e_Sx_%.1e_%.1e_%.1e_steps%d",
                    Nft, L_domain, dt, sx, sy, N[1], N[2], N[3], H[1], H[2], H[3], Sx[1], Sx[2], Sx[3], nsteps)
save_dir = joinpath(base_path, replace(base_str, "-" => "m") * "_spin_up_ex/")
mkpath(save_dir)

# ---------------- model(s) ----------------
AT = USE_GPU ? CuArray : Array
m  = FSS_Model(nz, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy; ArrayType = AT)
m.nu = 1e34; m.diffexp = 8.0                         # hyperviscosity (example values)
init_drag!(m; r_bottom = 1e-7)
tr = init_tracer(m; κ = 10.0, Γ = 1e-5)

using Random; Random.seed!(1)
initq!(m, 2e-7 .* randn(Nft, Nft, nz))
c0 = zeros(Nft, Nft, nz); for k in 1:nz; c0[:, :, k] .= 1e-3 .* reshape(sin.(2π .* (0:Nft-1) ./ Nft), 1, Nft); end
initc!(tr, m, c0)

# On the GPU the (CPU-only) diagnostics run on a CPU shadow model; on the CPU they run directly.
if USE_GPU
    m_cpu  = FSS_Model(nz, Nft, L_domain, dt, f, N, H, Sx, Sy, sx, sy)
    tr_cpu = init_tracer(m_cpu; κ = 10.0, Γ = 1e-5)
    wrap(d; tracer = false) = tracer ? Mirrored(d, m_cpu; tracer_gpu = tr, tracer_cpu = tr_cpu) : Mirrored(d, m_cpu)
    dm, dtr = m_cpu, tr_cpu
else
    wrap(d; tracer = false) = d
    dm, dtr = m, tr
end

# ---------------- diagnostics ----------------
freq = 6 * dt
z_targets = [-400.0, -1500.0, -3000.0]
core    = CoreStatsTracker(freq)
zonal   = ZonalFlowTracker(freq)
zpv     = ZonalMeanPVTracker(freq)                                # zonal-mean PV for linear stability
budgets = UnifiedQGBudgets(freq, z_targets, Nft)
eddy    = EddyFluxTracker(freq, z_targets, Nft, dtr)              # tracer fields evaluated at z_targets
keff    = EffectiveDiffusivityTracker(freq, dtr, Nft, nz, L_domain)
saver   = StateSaver(freq * 5, save_dir)
diagnostics = (wrap(core), wrap(zonal), zpv, wrap(budgets), wrap(eddy; tracer = true),
               wrap(keff; tracer = true), wrap(saver))

simulate!(m, nsteps, diagnostics; log_every = 20, tracer = tr)

# ---------------- save ----------------
for d in (core, zonal, zpv, budgets, eddy, keff)
    save_diagnostic!(d, save_dir)
end
println("Outputs in: ", save_dir)
