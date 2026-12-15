# =============================================================================
# Passive Tracer Advection Module (RK4)  -- CPU / GPU
# -----------------------------------------------------------------------------
# Array types follow the model: init_tracer allocates everything with
# `similar(m.q)`, `similar(m.u_phys)` and `similar(m.u)`, so a model built with
# ArrayType=CuArray gives a fully on-device tracer, and a CPU model gives Arrays.
# =============================================================================

mutable struct PassiveTracer{C, T, V}
    c::C                  # spectral tracer anomaly (N/2+1, N, Nz)
    c_phys::T             # physical-space scratch (N, N, Nz)
    c_tmp::C              # Scratch for intermediate RK4 states
    k1::C
    k2::C
    k3::C
    k4::C
    κ::Float64
    Γ::V                  # Vector (length N) to support Γ(y); lives on the same device as the model
    mean_flow::Bool       # true: advected by the full flow (zonal-mean jets + background u_bg + eddies)
                          # false: advected by the eddy flow only (kx != 0 part of psi, no u_bg): the
                          #        "U = 0" tracer used for K_{U=0} (Ferrari & Nikurashin 2010)
end

function init_tracer(m::QGModel; κ::Float64 = 10.0, Γ::Union{Real, AbstractVector{<:Real}} = 1.0, mean_flow::Bool = true)
    zeros_like(x) = fill!(similar(x), 0)

    c      = zeros_like(m.q)
    c_phys = zeros_like(m.u_phys)
    c_tmp  = zeros_like(m.q)
    k1     = zeros_like(m.q)
    k2     = zeros_like(m.q)
    k3     = zeros_like(m.q)
    k4     = zeros_like(m.q)

    # Promote a scalar Γ to a uniform vector on the y-grid, build on the host,
    # then copy into a device vector of the same kind as m.u.
    gamma_host = Γ isa Real ? fill(Float64(Γ), m.n) : Float64.(collect(Γ))
    length(gamma_host) == m.n || error("Γ must be a scalar or have length n = $(m.n)")
    gamma_vec = similar(m.u, Float64, m.n)
    copyto!(gamma_vec, gamma_host)

    return PassiveTracer(c, c_phys, c_tmp, k1, k2, k3, k4, κ, gamma_vec, mean_flow)
end

"""
    initc!(tracer::PassiveTracer, m::QGModel, c_phys::AbstractArray{Float64,3})

Optional helper: set the tracer from a physical-space field c'(x, y, z) (host or
device array). Mirrors `initq!`. Uses m.u_phys as scratch.
"""
function initc!(tracer::PassiveTracer, m::QGModel, c_phys::AbstractArray{Float64, 3})
    copyto!(m.u_phys, c_phys)
    mul!(tracer.c, m.plan_f, m.u_phys)
    @. tracer.c = tracer.c * m.dealias_mask
end

function tracer_rhs!(tracer::PassiveTracer, m::QGModel,
                     c_in::AbstractArray{ComplexF64, 3}, rhs_out::AbstractArray{ComplexF64, 3})
    κ = tracer.κ

    # 1. Compute physical tracer gradients (∇c')
    @. m.Axp = 1im * m.k * c_in
    @. m.Ayp = 1im * m.l * c_in
    mul!(m.Ax_phys, m.plan_i, m.Axp)
    mul!(m.Ay_phys, m.plan_i, m.Ayp)

    # 2. Get physical velocities from streamfunction
    if tracer.mean_flow
        @. m.Axp = -1im * m.l * m.p
    else
        # eddy-only tracer: drop the kx = 0 (zonal-mean jet) part of u; v has no kx = 0 part anyway
        @. m.Axp = -1im * m.l * m.p * (abs(m.k) > 0)
    end
    @. m.Ayp =  1im * m.k * m.p
    mul!(m.u_phys, m.plan_i, m.Axp)
    mul!(m.v_phys, m.plan_i, m.Ayp)

    # Add mean zonal flow (m.u, a device vector) to u_eddy for total advection
    tracer.mean_flow && (m.u_phys .+= reshape(m.u, 1, 1, m.nz))

    # 3. Compute total advection in physical space
    # Total Advection = u_tot * ∂c'/∂x + v_eddy * (∂c'/∂y + Γ(y))
    Γ_3D = reshape(tracer.Γ, 1, m.n, 1) # Reshape for broadcasting along the y-axis

    @. m.Bx_phys = m.u_phys * m.Ax_phys + m.v_phys * (m.Ay_phys + Γ_3D)
    mul!(m.Bxp, m.plan_f, m.Bx_phys)

    # 4 + 5. Full RHS (advection + diffusion) with the 2/3 dealiasing mask,
    # fused into a single broadcast (replaces the scalar triple loop).
    # The v'Γ term is already inside m.Bxp.
    @. rhs_out = (-m.Bxp - κ * m.kh^2 * c_in) * m.dealias_mask
end

# -----------------------------------------------------------------------------
# Coupled RK4 (used by timestep!(m, tracer) in core.jl)
#
# Tracer RK4 stage i must see the velocity of the SAME stage of the model's RK4,
# i.e. the streamfunction m.p = L_inv * q_stage. timestep! calls tracer_stage!
# right after advrhs! for that stage, when m.p holds exactly that stage's
# streamfunction. This makes the pair a single, consistent 4th-order scheme and
# needs no extra PV inversion.
# -----------------------------------------------------------------------------
function tracer_stage!(tracer::PassiveTracer, m::QGModel, stage::Int)
    dt = m.dt
    if stage == 1
        tracer_rhs!(tracer, m, tracer.c, tracer.k1)
    elseif stage == 2
        @. tracer.c_tmp = tracer.c + 0.5 * dt * tracer.k1
        tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k2)
    elseif stage == 3
        @. tracer.c_tmp = tracer.c + 0.5 * dt * tracer.k2
        tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k3)
    elseif stage == 4
        @. tracer.c_tmp = tracer.c + dt * tracer.k3
        tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k4)
    else
        error("RK4 stage must be 1-4, got $stage")
    end
    return nothing
end

function tracer_update!(tracer::PassiveTracer, m::QGModel)
    dt = m.dt
    @. tracer.c = tracer.c + (dt / 6.0) * (tracer.k1 + 2.0 * tracer.k2 + 2.0 * tracer.k3 + tracer.k4)
    return nothing
end

# -----------------------------------------------------------------------------
# Standalone (uncoupled) advance, for use outside simulate!.
# Advances the tracer over one dt with the velocity frozen at the model's current
# state. m.p is re-inverted from the current m.q first, because after timestep!
# m.p holds the streamfunction of RK stage 4 (an intermediate state), not of the
# updated q. Prefer timestep!(m, tracer), which is time-consistent.
# -----------------------------------------------------------------------------
function timestep_tracer!(tracer::PassiveTracer, m::QGModel)
    invert_pv!(m, m.q)
    for stage in 1:4
        tracer_stage!(tracer, m, stage)
    end
    tracer_update!(tracer, m)
end
