# gpu_mirror.jl  -- include AFTER diagnostics.jl
#
# Runs the existing (CPU) diagnostics against a CPU "shadow" copy of a GPU model.
# The GPU model steps the physics; when a diagnostic is due, only the PV state q
# (plus the tracer, if any, and the small physics parameters) is copied to the
# shadow, and the unchanged diagnostic runs there.
#
# Usage:
#   m_gpu  = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, sx, sy; ArrayType=CuArray)
#   m_cpu  = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, sx, sy)             # same args, CPU
#   tr_gpu = init_tracer(m_gpu;  κ=κ, Γ=Γ)
#   tr_cpu = init_tracer(m_cpu;  κ=κ, Γ=Γ)
#
#   # Build diagnostics exactly as before, but give them the CPU model/tracer:
#   stats  = CoreStatsTracker(freq)
#   eddy   = EddyFluxTracker(freq, z_targets, n, tr_cpu)
#   keff   = EffectiveDiffusivityTracker(freq, tr_cpu, n, nz, L)
#
#   diagnostics = (Mirrored(stats, m_cpu),
#                  Mirrored(eddy,  m_cpu; tracer_gpu=tr_gpu, tracer_cpu=tr_cpu),
#                  Mirrored(keff,  m_cpu; tracer_gpu=tr_gpu, tracer_cpu=tr_cpu))
#   simulate!(m_gpu, nsteps, diagnostics; tracer=tr_gpu)

struct Mirrored{D<:BaseDiagnostic, M<:QGModel, TG, TC} <: BaseDiagnostic
    inner::D
    m_cpu::M
    tracer_gpu::TG     # nothing, or the GPU PassiveTracer
    tracer_cpu::TC     # nothing, or its CPU shadow (a different concrete type)
end

function Mirrored(inner::BaseDiagnostic, m_cpu::QGModel;
                  tracer_gpu = nothing, tracer_cpu = nothing)
    (tracer_gpu === nothing) == (tracer_cpu === nothing) ||
        error("Pass both tracer_gpu and tracer_cpu, or neither.")
    return Mirrored(inner, m_cpu, tracer_gpu, tracer_cpu)
end

# Same trigger logic the diagnostics use internally, so we only copy when needed.
function _due(d, m::QGModel)
    hasproperty(d, :start_time) && m.clock < d.start_time && return false
    return should_update(d.frequency, m.clock, m.dt)
end

# GPU -> CPU shadow. Only q is needed: the diagnostics recompute p on the CPU
# with invert_pv!. Physics parameters users may change after construction are
# copied too (they are tiny).
function sync_to_host!(cpu::QGModel, gpu::QGModel)
    copyto!(cpu.q, gpu.q)
    cpu.clock   = gpu.clock
    cpu.dt      = gpu.dt
    cpu.nu      = gpu.nu
    cpu.diffexp = gpu.diffexp
    copyto!(cpu.hypodiff, gpu.hypodiff)
    copyto!(cpu.rdrag,    gpu.rdrag)
    return cpu
end

function compute!(d::Mirrored, m::QGModel)
    _due(d.inner, m) || return nothing
    sync_to_host!(d.m_cpu, m)
    if d.tracer_gpu !== nothing
        copyto!(d.tracer_cpu.c, d.tracer_gpu.c)
        d.tracer_cpu.κ = d.tracer_gpu.κ
    end
    compute!(d.inner, d.m_cpu)
    return nothing
end

# --- forwarding for saving / reading results ---------------------------------
save_diagnostic!(d::Mirrored, save_dir::String) = save_diagnostic!(d.inner, save_dir)

get_running_means(d::Mirrored) = get_running_means(d.inner)

# PhaseSpeedTracker needs the model grid; use the CPU shadow instead of a global `model`.
get_running_means(d::Mirrored{<:PhaseSpeedTracker}) = get_running_means(d.inner, d.m_cpu)

function save_diagnostic!(d::Mirrored{<:PhaseSpeedTracker}, save_dir::String)
    final_speeds = get_running_means(d.inner, d.m_cpu)
    if !isnothing(final_speeds)
        speed_file = joinpath(save_dir, "phase_speeds.jld2")
        @save speed_file final_speeds=final_speeds
        println("Saved PhaseSpeedTracker to: ", speed_file)
    end
end
