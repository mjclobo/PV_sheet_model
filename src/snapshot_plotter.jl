# snapshot_plotter.jl -- included by diagnostics.jl when PyPlot is available.
using PyPlot
using Printf

# =============================================================================
# Snapshot Plotter
# =============================================================================
mutable struct SnapshotPlotter <: BaseDiagnostic
    frequency::Float64
    save_dir::String
    tracker::CoreStatsTracker
    subdir::String          # PNGs go to joinpath(save_dir, subdir)
end

# Backward compatible: the old 3-argument call still writes to "<save_dir>/snapshots".
SnapshotPlotter(frequency, save_dir, tracker; subdir::AbstractString = "snapshots") =
    SnapshotPlotter(Float64(frequency), String(save_dir), tracker, String(subdir))


function compute!(diag::SnapshotPlotter, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        snap_dir = joinpath(diag.save_dir, diag.subdir)
        if !isdir(snap_dir)
            mkpath(snap_dir)
        end

        # FIX: Copy m.q to m.qtmp first so plan_i does not destroy m.q!
        m.qtmp .= m.q
        mul!(m.u_phys, m.plan_i, m.qtmp)

        qp = copy(m.u_phys)
        max_q = maximum(abs.(qp), dims=(1, 2))[1, 1, :]

        fig = figure(figsize=(14, 10), dpi=200)

        # Transpose qp (qp[:, :, i]') so x is horizontal and y is vertical
        for i in 1:min(4, m.nz)
            ax = subplot(2, 4, i > 2 ? i+2 : i)
            ax.imshow(qp[:, :, i]', origin="lower", cmap="bwr",
                      vmin=-max_q[i], vmax=max_q[i])
            ax.axis("off")
            ax.set_title("q$(i) at day: $(round(m.clock/86400))")
        end

        # EKE Plot
        ax_eke = subplot(1, 4, 3)
        if !isempty(diag.tracker.t_history)
            t_arr = diag.tracker.t_history ./ 86400.0
            eke_mat = hcat(diag.tracker.eke_history...)'
            for z in 1:m.nz
                ax_eke.plot(t_arr, eke_mat[:, z], label="layer $z")
            end
        end
        ax_eke.set_title("EKE")

        # Zonal Flow Plot
        ax_u = subplot(1, 4, 4)
        if !isempty(diag.tracker.eke_history)
            @. m.Axp = -1im * m.l * m.p

            # FIX: Axp is a scratch buffer so it's safe for plan_i
            mul!(m.u_phys, m.plan_i, m.Axp)
            u_zm = dropdims(sum(m.u_phys, dims=1) ./ m.n, dims=1)

            y_coords = 1:m.n
            for z in 1:m.nz
                ax_u.plot(u_zm[:, z], y_coords, label="layer $z")
            end
        end
        ax_u.set_title("Zonal-mean zonal flow")

        filename = joinpath(snap_dir, @sprintf("%015.0f.png", m.clock))
        savefig(filename, bbox_inches="tight", pad_inches=0)
        close(fig)
    end
end
