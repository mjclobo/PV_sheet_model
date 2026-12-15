# =============================================================================
# Eulerian flux-gradient diffusivity of a PassiveTracer (perturbation tracer, uniform background Γ)
#
#   K(y,z) = - <v c>_x,t / ( Γ + d<c>_x,t/dy )
#
# F = zonal mean of v*c, cbar = zonal mean of c (both per sheet), time-summed. Unlike the Nakamura
# K_eff (a function of equivalent latitude) this is a function of physical y, so it can be binned
# relative to the jets. Use it together with the tracker in diagnostics.jl as a cross-check.
# Works on CPU only: wrap with Mirrored on a GPU run.
# =============================================================================
mutable struct TracerFluxTracker <: BaseDiagnostic
    frequency::Float64
    start_time::Float64
    n_samples::Int
    tracer::PassiveTracer
    label::String
    F_sum::Array{Float64, 2}      # (n, nz)  sum of <v c>_x
    c_sum::Array{Float64, 2}      # (n, nz)  sum of <c>_x
end

TracerFluxTracker(freq::Float64, tracer::PassiveTracer, n::Int, nz::Int; label::String = "full", start_time::Float64 = 0.0) =
    TracerFluxTracker(freq, start_time, 0, tracer, label, zeros(n, nz), zeros(n, nz))

function compute!(d::TracerFluxTracker, m::QGModel)
    m.clock < d.start_time && return nothing
    should_update(d.frequency, m.clock, m.dt) || return nothing
    invert_pv!(m, m.q)                                   # m.p = psi of the current q
    for z in 1:m.nz
        @. m.Axp[:, :, 1] = 1im * m.k[:, :, 1] * m.p[:, :, z]          # v = dpsi/dx
        mul!(m.v_phys, m.plan_i, m.Axp)
        v = m.v_phys[:, :, 1]
        @. m.Axp[:, :, 1] = d.tracer.c[:, :, z]
        mul!(m.u_phys, m.plan_i, m.Axp)
        c = m.u_phys[:, :, 1]
        # physical arrays are (x, y): average over x (dim 1)
        d.F_sum[:, z] .+= vec(sum(v .* c, dims = 1)) ./ size(c, 1)
        d.c_sum[:, z] .+= vec(sum(c, dims = 1)) ./ size(c, 1)
    end
    d.n_samples += 1
    return nothing
end

function save_diagnostic!(d::TracerFluxTracker, save_dir::String)
    d.n_samples == 0 && return nothing
    f = joinpath(save_dir, "tracer_flux_" * d.label * ".jld2")
    jldsave(f; F = d.F_sum ./ d.n_samples, cbar = d.c_sum ./ d.n_samples, n_samples = d.n_samples,
            Gamma = Array(d.tracer.Γ), kappa = d.tracer.κ, label = d.label, mean_flow = d.tracer.mean_flow)
    return nothing
end
