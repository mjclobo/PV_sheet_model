# experiments/run_experiment.jl
# -----------------------------------------------------------------------------
# One script for every sibling run.  Configure it with environment variables
# (the SLURM template sets them); nothing else needs editing except the output
# path on the line marked  <<< SET THIS >>>.
#
#   CONFIG       3sheet | 4sheet                     (experiments/configs.jl)
#   RES          tiny | pilot | full                 (experiments/configs.jl)
#   NDAYS        total model days to reach           (default: preset)
#   SEED         noise seed                          (default 1234, as the original runs)
#   USE_GPU      1 -> CUDA, diagnostics on a CPU shadow model
#   TRACER       1 -> passive tracer + effective-diffusivity tracker
#   CKPT_DAYS    checkpoint + diagnostics flush interval          (default 20)
#   STATE_DAYS   StateSaver snapshots in <run>/data/              (default 50)
#   SNAP_DAYS    PNG snapshots in <run>/snapshot_plots/           (default 10)
#   DIAG_DAYS    sampling interval of the history diagnostics     (default 1)
#   WALL_HOURS   stop cleanly (checkpoint + exit code 3) before this much wall time
#   QG_NFT, QG_L_KM, QG_DT   override the resolution preset
#
# Physics settings are those of the original repository runs (run_3sheet_model.jl):
# hyperviscosity nu = 1/(kmax^10 dt) with kmax = pi*Nft/L, order 10, no hypodiffusion,
# no linear drag (the model's built-in quadratic bottom drag Cd = 2.5e-3 only),
# initial condition = white noise of amplitude 1e-3 in q, seed 1234.
#
# Restart is automatic: if <run>/checkpoint_latest.jld2 exists the run continues
# from it (raise NDAYS to extend a finished run).
#
#   CPU:  julia --project=. experiments/run_experiment.jl
#   GPU:  USE_GPU=1 julia --project=. experiments/run_experiment.jl    (needs CUDA in the environment)
# -----------------------------------------------------------------------------
using Printf, JLD2, Random
ENV["MPLBACKEND"] = get(ENV, "MPLBACKEND", "Agg")      # headless nodes: no display

# ============================ <<< SET THIS >>> ================================
# Parent folder for all runs; each distinct setup gets its own subfolder.
base_path = get(ENV, "QG_OUT", "/REPLACE/WITH/YOUR/OUTPUT/PATH/")
# ==============================================================================
occursin("REPLACE/WITH", base_path) && error("Set base_path (top of experiments/run_experiment.jl) or the QG_OUT environment variable.")

# ---------------------------- settings from the environment ----------------------------
envint(k, d)   = parse(Int,     get(ENV, k, string(d)))
envfloat(k, d) = parse(Float64, get(ENV, k, string(d)))
const USE_GPU   = get(ENV, "USE_GPU", "0") == "1"
const WITH_TRACER = get(ENV, "TRACER", "0") == "1"
const CONFIG    = get(ENV, "CONFIG", "4sheet")
const RESNAME   = get(ENV, "RES", "pilot")
const SEED      = envint("SEED", 1234)
const DIFFEXP   = 10.0
const t_script_start = time()

src_dir = joinpath(@__DIR__, "..", "src") * "/"
USE_GPU && @eval using CUDA
include(src_dir * "diagnostics.jl")      # core.jl, tracer.jl, linear_stability.jl, (snapshot_plotter.jl if PyPlot is found)
include(src_dir * "gpu_mirror.jl")
include(src_dir * "zonal_pv_tracker.jl")
include(joinpath(@__DIR__, "configs.jl"))
USE_GPU && CUDA.allowscalar(false)

check_siblings()
cfg  = get_config(CONFIG)
res0 = get_resolution(RESNAME)
res  = (Nft = envint("QG_NFT", res0.Nft), L = 1e3 * envfloat("QG_L_KM", res0.L / 1e3),
        dt = envfloat("QG_DT", res0.dt), ndays = envfloat("NDAYS", res0.ndays))
res = (; res..., L = Float64(res.L), dt = Float64(res.dt))

ckpt_days  = envfloat("CKPT_DAYS", 20)
state_days = envfloat("STATE_DAYS", 50)
snap_days  = envfloat("SNAP_DAYS", 10)
diag_days  = envfloat("DIAG_DAYS", 1)
wall_limit = envfloat("WALL_HOURS", Inf) * 3600

run_dir = joinpath(base_path, run_dirname(CONFIG, cfg, res; seed = SEED, diffexp = DIFFEXP))
mkpath(run_dir)
diag_dir = joinpath(run_dir, "diagnostics"); mkpath(diag_dir)
ckpt_path = joinpath(run_dir, "checkpoint_latest.jld2")

println("="^78)
println("config  : $CONFIG   resolution: $RESNAME -> Nft=$(res.Nft)  L=$(res.L/1e3) km  dt=$(res.dt) s  target=$(res.ndays) days")
println("device  : ", USE_GPU ? "GPU (CUDA)" : "CPU", "     tracer: ", WITH_TRACER, "     seed: ", SEED)
println("run dir : ", run_dir)
println("="^78)

# ---------------------------- model ----------------------------
AT = USE_GPU ? CuArray : Array
build_model(; ArrayType) = FSS_Model(cfg.nz, res.Nft, res.L, res.dt, F_CORIOLIS,
                                     cfg.N, cfg.H, cfg.Sx, cfg.Sy, cfg.sx, cfg.sy; ArrayType = ArrayType)

# Original-repo physics (see header).
function apply_original_physics!(m)
    kmax = π * m.n / m.a
    m.nu = 1.0 / (kmax^DIFFEXP * m.dt)
    m.diffexp = DIFFEXP
    set_hypodiff!(m, 0.0)
    init_drag!(m; r_surface = 0.0, r_bottom = 0.0)   # linear drag is unused; quadratic drag is built in
    update_diffusion!(m)
end

m = build_model(ArrayType = AT)
apply_original_physics!(m)
resolution_report(m)

# Parameters the offline stability analysis needs (no model required to rebuild them)
let p = StabParams(m)
    jldsave(joinpath(run_dir, "stab_params.jld2"); f = p.f, N = p.N, H = p.H, u_bg = p.u_bg, v_bg = p.v_bg,
            qx = p.qx, qy = p.qy, a = p.a, ny = p.ny, nz = p.nz,
            config = CONFIG, resolution = RESNAME, Nft = res.Nft, L = res.L, dt = res.dt, seed = SEED,
            sx = cfg.sx, sy = cfg.sy, Sx = cfg.Sx, diffexp = DIFFEXP, nu = m.nu)
end

# CPU shadow for the (CPU-only) diagnostics on a GPU run
if USE_GPU
    m_cpu = build_model(ArrayType = Array)
    apply_original_physics!(m_cpu)
end

# ---------------------------- tracer ----------------------------
tracer = WITH_TRACER ? init_tracer(m; κ = 10.0, Γ = 1.0) : nothing        # original settings
tr_cpu = (WITH_TRACER && USE_GPU) ? init_tracer(m_cpu; κ = 10.0, Γ = 1.0) : nothing

# ---------------------------- diagnostics ----------------------------
f_diag = diag_days * 86400.0
core  = CoreStatsTracker(f_diag)
zonal = ZonalFlowTracker(f_diag)
zpv   = ZonalMeanPVTracker(f_diag)
saver = StateSaver(state_days * 86400.0, run_dir)
plotter = isdefined(Main, :SnapshotPlotter) ?
          SnapshotPlotter(snap_days * 86400.0, run_dir, core; subdir = "snapshot_plots") : nothing
plotter === nothing && println("NOTE: PyPlot not found -> no snapshot PNGs (install PyPlot in this environment).")
keff = WITH_TRACER ? EffectiveDiffusivityTracker(f_diag, (USE_GPU ? tr_cpu : tracer), res.Nft, cfg.nz, res.L) : nothing

wrap(d)  = USE_GPU ? Mirrored(d, m_cpu) : d
wrapt(d) = USE_GPU ? Mirrored(d, m_cpu; tracer_gpu = tracer, tracer_cpu = tr_cpu) : d

diag_list = Any[wrap(core), wrap(zonal), zpv, wrap(saver)]
plotter === nothing || push!(diag_list, wrap(plotter))
keff === nothing || push!(diag_list, wrapt(keff))
diagnostics = Tuple(diag_list)

# ---------------------------- checkpoint I/O ----------------------------
function write_checkpoint()
    q_host = Array(m.q)
    tc = tracer === nothing ? ComplexF64[] : Array(tracer.c)
    ks = keff === nothing ? zeros(0, 0) : copy(keff.K_eff)
    ce = keff === nothing ? zeros(0, 0) : copy(keff.C_eq)
    kn = keff === nothing ? 0 : keff.n_samples
    tmp = ckpt_path * ".tmp"
    jldsave(tmp; q = q_host, clock = m.clock, tracer_c = tc, keff_sum = ks, ceq_sum = ce, keff_n = kn,
            config = CONFIG, Nft = res.Nft, nz = cfg.nz)
    mv(tmp, ckpt_path; force = true)
end

function flush_histories()
    isempty(core.t_history)  || save_diagnostic!(core,  diag_dir)
    isempty(zonal.t_history) || save_diagnostic!(zonal, diag_dir)
    isempty(zpv.t_history)   || save_diagnostic!(zpv,   diag_dir)
    keff === nothing || keff.n_samples == 0 || save_diagnostic!(keff, diag_dir)
end

# Histories are saved as one file per tracker, containing the WHOLE run so far; on a restart
# they are read back (truncated to the checkpoint time) and extended.
function restore_histories!(tmax)
    keep(t) = t <= tmax + 0.5 * res.dt
    f1 = joinpath(diag_dir, "core_stats.jld2")
    if isfile(f1)
        d = load(f1); t = d["time_hist"]; e = d["eke"]
        for i in eachindex(t); keep(t[i]) && (push!(core.t_history, t[i]); push!(core.eke_history, vec(e[i, :]))); end
    end
    f2 = joinpath(diag_dir, "hovmoller.jld2")
    if isfile(f2)
        d = load(f2); t = d["time_Hov"]; u = d["u_zm"]
        for i in eachindex(t); keep(t[i]) && (push!(zonal.t_history, t[i]); push!(zonal.u_zm_history, Matrix(u[:, :, i]))); end
    end
    f3 = joinpath(diag_dir, "zonal_mean_pv.jld2")
    if isfile(f3)
        d = load(f3); t = d["time_hist"]; q = d["qzm"]
        for i in eachindex(t); keep(t[i]) && (push!(zpv.t_history, t[i]); push!(zpv.qzm_history, Matrix(q[:, :, i]))); end
    end
end

# ---------------------------- initial condition / restart ----------------------------
if isfile(ckpt_path)
    println("Restarting from ", ckpt_path)
    load_checkpoint!(m, ckpt_path)
    d = load(ckpt_path)
    if tracer !== nothing && length(d["tracer_c"]) > 0
        copyto!(tracer.c, d["tracer_c"])
    end
    if keff !== nothing && d["keff_n"] > 0
        keff.K_eff .= d["keff_sum"]; keff.C_eq .= d["ceq_sum"]; keff.n_samples = d["keff_n"]
    end
    restore_histories!(m.clock)
    @printf("  restored to day %.2f (%d core / %d zonal-PV samples)\n", m.clock / 86400, length(core.t_history), length(zpv.t_history))
else
    println("Fresh start: white noise 1e-3 in q, seed $SEED")
    Random.seed!(SEED)
    initq!(m, randn(res.Nft, res.Nft, cfg.nz) .* 1e-3)
end

# ---------------------------- main loop (chunks between checkpoints) ----------------------------
target = res.ndays * 86400.0
steps_per_day = 86400.0 / res.dt
chunk_steps = max(1, round(Int, ckpt_days * 86400.0 / res.dt))
log_every = max(1, round(Int, steps_per_day))
status_file = joinpath(run_dir, "run_status.txt")

if m.clock >= target - 0.5 * res.dt
    println("Run already reached day $(res.ndays); raise NDAYS to extend it.")
    write(status_file, "complete day $(round(m.clock/86400, digits = 2))\n")
    exit(0)
end

incomplete = false
while m.clock < target - 0.5 * res.dt
    nsteps = min(chunk_steps, round(Int, (target - m.clock) / res.dt))
    t_chunk = time()
    simulate!(m, nsteps, diagnostics; log_every = log_every, tracer = tracer)
    # simulate! only prints when it blows up, so check explicitly (and do NOT overwrite the checkpoint)
    screenlog(m, t_script_start) && error("Model blew up before day $(round(m.clock/86400, digits = 2)); last checkpoint kept.")
    dt_chunk = time() - t_chunk
    @printf("  chunk: %d steps in %.1f s  (%.2f s per model day)\n", nsteps, dt_chunk, dt_chunk / (nsteps / steps_per_day))

    flush_histories()
    write_checkpoint()
    @printf("  checkpoint at day %.2f -> %s\n", m.clock / 86400, ckpt_path)

    if m.clock < target - 0.5 * res.dt && (time() - t_script_start) + 1.5 * dt_chunk + 120 > wall_limit
        println("Wall-time limit approaching: stopping cleanly. Resubmit to continue.")
        global incomplete = true
        break
    end
end

write(status_file, (incomplete ? "incomplete" : "complete") * " day $(round(m.clock/86400, digits = 2))\n")
println(incomplete ? "INCOMPLETE at day $(round(m.clock/86400, digits = 2))" : "DONE: day $(round(m.clock/86400, digits = 2))", "  outputs in $run_dir")
exit(incomplete ? 3 : 0)
