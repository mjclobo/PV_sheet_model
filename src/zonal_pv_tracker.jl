# zonal_pv_tracker.jl  -- include AFTER diagnostics.jl
#
# Hovmoller tracker for the x-mean PV qbar(y, z, t): the k = 0 column of q_hat,
# inverse transformed in y. This is the single input the stability analysis needs
# (background_from_q derives the jets and the PV gradient from it).
#
# Works with a CPU model or a GPU model directly (only the k = 0 column is copied
# to the host), so it does not need the Mirrored wrapper.

mutable struct ZonalMeanPVTracker <: BaseDiagnostic
    frequency::Float64
    start_time::Float64
    t_history::Vector{Float64}
    qzm_history::Vector{Matrix{Float64}}   # (ny, nz) per sample
end

ZonalMeanPVTracker(freq; start_time = 0.0) =
    ZonalMeanPVTracker(Float64(freq), Float64(start_time), Float64[], Matrix{Float64}[])

function compute!(diag::ZonalMeanPVTracker, m::QGModel)
    m.clock < diag.start_time && return nothing
    should_update(diag.frequency, m.clock, m.dt) || return nothing

    # q_hat is an unnormalised rfft over x: q_hat(k=0, l) = n * FFT_y[ xmean(q) ](l),
    # so xmean(q)(y) = ifft_y( q_hat(k=0, :) / n ).
    qk0 = Array(m.q[1, :, :])                       # (ny, nz), copies only this slice off the GPU
    qzm = real(ifft(qk0 ./ m.n, 1))

    push!(diag.t_history, m.clock)
    push!(diag.qzm_history, qzm)
    return nothing
end

"""
    time_mean_q(tracker; t_start=-Inf, t_end=Inf)

Average qbar(y, z) over the window [t_start, t_end] (model seconds), e.g. after
spin-up. Returns (qbar, n_samples, t_first, t_last, window) so the window can be
stored with the stability output.
"""
function time_mean_q(d::ZonalMeanPVTracker; t_start::Real = -Inf, t_end::Real = Inf)
    idx = findall(t -> t_start <= t <= t_end, d.t_history)
    isempty(idx) && error("No samples in window [$t_start, $t_end]; have t = $(extrema(d.t_history)).")
    qbar = sum(d.qzm_history[idx]) ./ length(idx)
    return (qbar = qbar, n_samples = length(idx),
            t_first = d.t_history[idx[1]], t_last = d.t_history[idx[end]],
            window = (Float64(t_start), Float64(t_end)))
end

function save_diagnostic!(diag::ZonalMeanPVTracker, save_dir::String)
    isempty(diag.t_history) && return nothing
    file = joinpath(save_dir, "zonal_mean_pv.jld2")
    t_hist = diag.t_history
    qzm = cat(diag.qzm_history...; dims = 3)        # (ny, nz, nt)
    freq, t0 = diag.frequency, diag.start_time
    @save file time_hist=t_hist qzm=qzm frequency=freq start_time=t0
    println("Saved ZonalMeanPVTracker to: ", file)
end
