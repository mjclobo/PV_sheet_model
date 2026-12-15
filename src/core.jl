using FFTW
using LinearAlgebra
using Printf

# Directory of the src files. The run script may define `src_dir` first (as before);
# otherwise default to this file's directory.
if !@isdefined(src_dir)
    global src_dir = joinpath(@__DIR__, "")
end

# =============================================================================
# GPU notes
# -----------------------------------------------------------------------------
# * CPU (default):   m = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, sx, sy)
# * GPU (CUDA):      using CUDA
#                    m = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, sx, sy; ArrayType=CuArray)
#
# All arrays that are touched inside the time loop (state, buffers, grids, masks,
# background profiles, FFT plans, L_inv) live on the device. N, H and the other
# scalars stay on the host because they are only used during setup.
#
# Host <-> device rules:
#   - Never write single elements of device arrays (m.u[1] = ..., m.hypodiff[2] = ...).
#     Use `copyto!(m.hypodiff, host_vector)` or `m.hypodiff .= value`.
#   - Never broadcast a host Array into a device array (m.q .= host_array). Use copyto!.
# =============================================================================

# =============================================================================
# 1. Core Model Definition
# =============================================================================
mutable struct QGModel{T, C, P, IP, M, V, L4}
    nz::Int
    n::Int
    a::Float64
    dt::Float64
    clock::Float64

    # Grid arrays
    k::T            # Shape: (N/2+1, 1, 1)
    l::T            # Shape: (1, N, 1)
    kh::T           # Shape: (N/2+1, N, 1)
    x::T; y::T
    dealias_mask::M # Shape: (N/2+1, N, 1)

    # Background state
    f::Float64
    N::Vector{Float64}   # host only (setup)
    H::Vector{Float64}   # host only (setup)
    u::V                 # device vectors (length nz)
    v::V
    qx::V
    qy::V
    sx::Float64          # bottom topographic slope d(h)/dx (already folded into qx[nz])
    sy::Float64          # bottom topographic slope d(h)/dy (already folded into qy[nz])

    # Physics parameters
    rdrag::V
    nu::Float64
    diffexp::Float64
    hypodiff::V
    diffusion_factor::T
    diffusion_initialized::Bool

    # State and Operators (N/2+1, N, Nz)
    q::C
    L::L4
    L_inv::L4

    # Pre-allocated spectral buffers (N/2+1, N, Nz)
    qtmp::C; k1::C; k2::C; k3::C; k4::C
    p::C; rhs_buf::C
    Axp::C; Ayp::C; Bxp::C; Byp::C

    # Pre-allocated physical buffers (N, N, Nz)
    u_phys::T; v_phys::T
    Ax_phys::T; Ay_phys::T; Bx_phys::T; By_phys::T

    # FFT Plans
    plan_f::P
    plan_i::IP
end

include(src_dir*"linear_stability.jl")   # provides sheet_L, the single sheet-inversion builder
include(src_dir*"tracer.jl")

# =============================================================================
# 2. Initialization & Grid Setup
# =============================================================================
function FSS_Model(nz::Int, n::Int, a::Float64, dt::Float64,
                   f::Float64, N::Vector{Float64}, H::Vector{Float64},
                   Sx::Vector{Float64}, Sy::Vector{Float64}, sx::Float64, sy::Float64;
                   ArrayType = Array)
    # Everything is built on the host first, then moved with ArrayType(...).
    # ArrayType = Array (CPU) or CuArray (CUDA).
    dev(x) = ArrayType(x)

    # 1. Grid setup
    k_vec = abs.(fftfreq(n, n/a * 2π)[1:div(n,2)+1])
    l_vec = fftfreq(n, n/a * 2π)

    # Consistent 3D matrix shapes
    k_h  = collect(reshape(k_vec, length(k_vec), 1, 1)) # (N/2+1, 1, 1)
    l_h  = collect(reshape(l_vec, 1, length(l_vec), 1)) # (1, N, 1)
    kh_h = collect(@. sqrt(k_h^2 + l_h^2))              # (N/2+1, N, 1)

    x_h = collect(reshape(range(0, a, length=n+1)[1:end-1], n, 1, 1)) # (N, 1, 1)
    y_h = collect(reshape(range(0, a, length=n+1)[1:end-1], 1, n, 1)) # (1, N, 1)

    # 2/3 Orszag Dealiasing Mask (Precomputed 3D Matrix)
    k_max = (n / 3) * (2π / a)
    l_max = (n / 3) * (2π / a)
    mask_h = Array{Bool,3}(@. (abs(k_h) < k_max) & (abs(l_h) < l_max))

    # 2. Generalized Background State Setup (Arbitrary Nz)
    u_bg = zeros(Float64, nz)
    v_bg = zeros(Float64, nz)

    u_bg[1] = sum(Sx .* H)
    v_bg[1] = sum(Sy .* H)

    for i in 2:nz
        u_bg[i] = u_bg[i-1] - Sx[i-1] * H[i-1]
        v_bg[i] = v_bg[i-1] - Sy[i-1] * H[i-1]
    end
    # Ensure exact 0.0 at the bottom to clear floating point dust
    u_bg[nz] = 0.0
    v_bg[nz] = 0.0

    qx = zeros(Float64, nz)
    qy = zeros(Float64, nz)

    # Top sheet PV gradients
    qx[1] = -f^2 * Sy[1] / N[1]^2
    qy[1] =  f^2 * Sx[1] / N[1]^2

    # Interior sheets PV gradients
    for i in 2:nz-1
        qx[i] = f^2 * (Sy[i-1] / N[i-1]^2 - Sy[i] / N[i]^2)
        qy[i] = -f^2 * (Sx[i-1] / N[i-1]^2 - Sx[i] / N[i]^2)
    end

    # Bottom sheet PV gradients + Topography (sx, sy)
    qx[nz] = f^2 * Sy[nz-1] / N[nz-1]^2 + f * sx
    qy[nz] = -f^2 * Sx[nz-1] / N[nz-1]^2 + f * sy

    # Initialize default physics parameters
    rdrag = zeros(Float64, nz)
    nu = 0.0
    diffexp = 16.0
    hypodiff = zeros(Float64, nz)
    diffusion_factor = ones(Float64, div(n,2)+1, n, nz)

    # 3. Pre-allocate spectral arrays (N/2+1, N, Nz) on the device
    q = dev(zeros(ComplexF64, div(n,2)+1, n, nz))
    qtmp = similar(q); k1 = similar(q); k2 = similar(q); k3 = similar(q); k4 = similar(q)
    p = similar(q); rhs_buf = similar(q)
    Axp = similar(q); Ayp = similar(q); Bxp = similar(q); Byp = similar(q)

    # 4. Pre-allocate physical arrays (N, N, Nz) on the device
    phys_dummy = dev(zeros(Float64, n, n, nz))
    u_phys = similar(phys_dummy); v_phys = similar(phys_dummy)
    Ax_phys = similar(phys_dummy); Ay_phys = similar(phys_dummy)
    Bx_phys = similar(phys_dummy); By_phys = similar(phys_dummy)

    # FFT plans operating on dims (1, 2).
    # FFTW planner flags are CPU-only; CUFFT plans take no flags.
    if ArrayType === Array
        plan_f = plan_rfft(phys_dummy, (1, 2), flags=FFTW.MEASURE)
        plan_i = plan_irfft(q, n, (1, 2), flags=FFTW.MEASURE)
    else
        plan_f = plan_rfft(phys_dummy, (1, 2))
        plan_i = plan_irfft(q, n, (1, 2))
    end

    # 5. Inversion Matrix Setup (host, one-off), then moved to the device
    L_h = build_L_matrix(kh_h, f, N, H, nz, length(k_vec), length(l_vec))
    L_inv_h = zeros(ComplexF64, length(k_vec), length(l_vec), nz, nz)
    for i in 1:length(k_vec), j in 1:length(l_vec)
        if kh_h[i, j, 1] > 0
            L_inv_h[i, j, :, :] = inv(L_h[i, j, :, :])
        end
    end

    return QGModel(nz, n, a, dt, 0.0,
                   dev(k_h), dev(l_h), dev(kh_h), dev(x_h), dev(y_h), dev(mask_h),
                   f, N, H, dev(u_bg), dev(v_bg), dev(qx), dev(qy), sx, sy,
                   dev(rdrag), nu, diffexp, dev(hypodiff), dev(diffusion_factor), false,
                   q, dev(L_h), dev(L_inv_h),
                   qtmp, k1, k2, k3, k4, p, rhs_buf,
                   Axp, Ayp, Bxp, Byp,
                   u_phys, v_phys, Ax_phys, Ay_phys, Bx_phys, By_phys,
                   plan_f, plan_i)
end

# Host-only setup routine: `kh` must be a host Array.
function build_L_matrix(kh, f, N, H, nz, nk, nl)
    L = zeros(ComplexF64, nk, nl, nz, nz)
    for i in 1:nk, j in 1:nl
        kh_val = kh[i, j, 1]
        if kh_val == 0 continue end
        L[i, j, :, :] = sheet_L(f, N, H, kh_val, nz)   # shared with linear_stability.jl
    end
    return L
end

function init_drag!(m::QGModel; r_bottom=0.0, r_surface=0.0, r_interior=0.0)
    # Build on the host, then copy (no scalar indexing of device arrays).
    r = fill(Float64(r_interior), m.nz)
    r[1]   = r_surface
    r[end] = r_bottom
    copyto!(m.rdrag, r)
end

"""
    set_hypodiff!(m::QGModel, vals)

Set the per-layer hypodiffusion coefficients from a scalar or a host vector of
length nz. Use this instead of `m.hypodiff[z] = ...`, which would be scalar
indexing on a GPU array. Call `update_diffusion!(m)` afterwards (or set
`m.diffusion_initialized = false`).
"""
function set_hypodiff!(m::QGModel, vals)
    v = vals isa Number ? fill(Float64(vals), m.nz) : Float64.(collect(vals))
    copyto!(m.hypodiff, v)
    m.diffusion_initialized = false
end

# Fully vectorized (no scalar loops): works for Array and CuArray alike.
function update_diffusion!(m::QGModel)
    nu       = m.nu
    dt       = m.dt
    half_exp = m.diffexp / 2.0
    hypo     = reshape(m.hypodiff, 1, 1, :)   # (1, 1, nz)
    k2       = m.kh .^ 2                      # (nk, nl, 1)

    # ifelse evaluates both branches; at k2 == 0 the unused branch is Inf/NaN
    # but is discarded, and floating-point broadcasts do not throw.
    @. m.diffusion_factor = ifelse(k2 == 0.0, 1.0,
                                   exp(-nu * k2^half_exp * dt) * exp(-hypo / k2 * dt))
    m.diffusion_initialized = true
end

"""
    initq!(m::QGModel, q_phys::AbstractArray{Float64, 3})

Transforms a physical PV perturbation field q_phys(x, y, z) into
spectral space m.q using the model's forward FFT plan.
q_phys may be a host Array or a device array; it is copied into a device buffer.
"""
function initq!(m::QGModel, q_phys::AbstractArray{Float64, 3})
    copyto!(m.u_phys, q_phys)             # host->device copy if needed
    mul!(m.q, m.plan_f, m.u_phys)
    m.q[1, 1, :] .= 0.0 + 0.0im
    @. m.q = m.q * m.dealias_mask
end

# =============================================================================
# 3. Core Physics: RHS and Stepping (Vectorized Matrix Operations)
# =============================================================================

# p[:,:,z1] = sum_z2 L_inv[:,:,z1,z2] * q_in[:,:,z2]
# One whole-plane broadcast per (z1, z2) pair, instead of scalar loops over (i, j).
# L_inv is exactly zero at kh == 0, so the old `if kh > 0` guard is unnecessary.
function invert_pv!(m::QGModel, q_in)
    fill!(m.p, 0.0)
    nz = m.nz
    @views for z2 in 1:nz
        for z1 in 1:nz
            @. m.p[:, :, z1] += m.L_inv[:, :, z1, z2] * q_in[:, :, z2]
        end
    end
end

"""
    jacobian!(m::QGModel, A, B)

Calculates J(A, B) using matrix broadcasting and FFT plans.
Applies 2/3 dealiasing mask in matrix form.
"""
function jacobian!(m::QGModel, A, B)
    # 1. Spectral derivatives (vectorized over 3D matrix)
    @. m.Axp = 1im * m.k * A
    @. m.Ayp = 1im * m.l * A
    @. m.Bxp = 1im * m.k * B
    @. m.Byp = 1im * m.l * B

    # 2. Transform derivatives to physical space (N x N x Nz)
    mul!(m.Ax_phys, m.plan_i, m.Axp)
    mul!(m.Ay_phys, m.plan_i, m.Ayp)
    mul!(m.Bx_phys, m.plan_i, m.Bxp)
    mul!(m.By_phys, m.plan_i, m.Byp)

    # 3. Physical space cross-product
    @. m.u_phys = m.Ax_phys * m.By_phys - m.Ay_phys * m.Bx_phys

    # 4. Transform back to spectral space
    mul!(m.rhs_buf, m.plan_f, m.u_phys)

    # 5. Apply 2/3 dealiasing mask via matrix broadcasting
    @. m.rhs_buf = m.rhs_buf * m.dealias_mask
end


function advrhs!(rhs_out, q_in, m::QGModel; Cd::Float64 = 2.5e-3)
    nz = m.nz
    invert_pv!(m, q_in)
    jacobian!(m, m.p, q_in)

    # Reshape 1D (device) background profiles for 3D broadcasting
    u_3d  = reshape(m.u,  1, 1, :)
    v_3d  = reshape(m.v,  1, 1, :)
    qx_3d = reshape(m.qx, 1, 1, :)
    qy_3d = reshape(m.qy, 1, 1, :)

    # Advection + background RHS
    @. rhs_out = -m.rhs_buf -
                 1im * (m.k * u_3d + m.l * v_3d) * q_in -
                 1im * (m.k * qy_3d - m.l * qx_3d) * m.p

    # Quadratic bottom drag on the bottom sheet. m.rhs_buf has already been
    # consumed above, so a slice of it is a safe scratch (the old code reused a
    # slice of m.Axp, which the drag routine also uses internally).
    bot_drag_buf = view(m.rhs_buf, :, :, 1)
    compute_quadratic_bottom_drag!(bot_drag_buf, m, Cd)

    @views @. rhs_out[:, :, nz] += bot_drag_buf

    # Anchor domain-mean mode
    rhs_out[1, 1, :] .= 0.0 + 0.0im

    # Apply 2/3 dealiasing mask to complete RHS
    @. rhs_out = rhs_out * m.dealias_mask
end


"""
    compute_quadratic_bottom_drag!(drag_out, m::QGModel, Cd::Float64)

Computes the quadratic bottom drag -Cd * ∇ ⋅ (|u_b| ∇ψ_b) for the bottom sheet
using full 3D FFT buffers matching the model's 3D FFT plans.
"""
function compute_quadratic_bottom_drag!(drag_out, m::QGModel, Cd::Float64)
    nz = m.nz

    # 1. Prepare 3D spectral buffers for u_b and v_b at bottom layer
    fill!(m.Axp, 0.0 + 0.0im)
    fill!(m.Ayp, 0.0 + 0.0im)

    p_bot = view(m.p, :, :, nz)
    @views @. m.Axp[:, :, nz] =  1im * m.k * p_bot  # v_spec
    @views @. m.Ayp[:, :, nz] = -1im * m.l * p_bot  # u_spec

    # 2. Transform velocities to 3D physical space
    mul!(m.Ax_phys, m.plan_i, m.Axp) # v_phys
    mul!(m.Ay_phys, m.plan_i, m.Ayp) # u_phys

    # 3. Compute physical fluxes Fx and Fy at bottom layer
    fill!(m.Bx_phys, 0.0)
    fill!(m.By_phys, 0.0)

    v_bot_phys = view(m.Ax_phys, :, :, nz)
    u_bot_phys = view(m.Ay_phys, :, :, nz)

    @views @. m.Bx_phys[:, :, nz] =  sqrt(u_bot_phys^2 + v_bot_phys^2) * v_bot_phys
    @views @. m.By_phys[:, :, nz] = -sqrt(u_bot_phys^2 + v_bot_phys^2) * u_bot_phys

    # 4. Transform physical fluxes back to 3D spectral space
    mul!(m.Bxp, m.plan_f, m.Bx_phys) # Fx_spec
    mul!(m.Byp, m.plan_f, m.By_phys) # Fy_spec

    # 5. Compute spectral flux divergence into 2D drag_out view
    Fx_bot_spec = view(m.Bxp, :, :, nz)
    Fy_bot_spec = view(m.Byp, :, :, nz)

    @. drag_out = -Cd * (1im * m.k * Fx_bot_spec + 1im * m.l * Fy_bot_spec)
end


# Tracer hooks: no-ops when there is no tracer (resolved at compile time).
_tracer_stage!(::Nothing, m::QGModel, stage::Int) = nothing
_tracer_stage!(t::PassiveTracer, m::QGModel, stage::Int) = tracer_stage!(t, m, stage)
_tracer_update!(::Nothing, m::QGModel) = nothing
_tracer_update!(t::PassiveTracer, m::QGModel) = tracer_update!(t, m)
# several tracers at once (e.g. full-flow and eddy-only): pass a Tuple of PassiveTracers
_tracer_stage!(t::Tuple, m::QGModel, stage::Int) = foreach(x -> _tracer_stage!(x, m, stage), t)
_tracer_update!(t::Tuple, m::QGModel) = foreach(x -> _tracer_update!(x, m), t)

timestep!(m::QGModel) = timestep!(m, nothing)

"""
    timestep!(m::QGModel, tracer)

One RK4 step of the model. If `tracer` is a PassiveTracer it is advanced inside
the same RK4: tracer stage i is evaluated right after advrhs! of model stage i,
when m.p is that stage's streamfunction, so the tracer sees the velocity at the
matching stage time (rather than one frozen velocity).
"""
function timestep!(m::QGModel, tracer)
    if !m.diffusion_initialized
        update_diffusion!(m)
    end

    advrhs!(m.k1, m.q, m);    _tracer_stage!(tracer, m, 1)
    @. m.qtmp = m.q + 0.5 * m.dt * m.k1

    advrhs!(m.k2, m.qtmp, m); _tracer_stage!(tracer, m, 2)
    @. m.qtmp = m.q + 0.5 * m.dt * m.k2

    advrhs!(m.k3, m.qtmp, m); _tracer_stage!(tracer, m, 3)
    @. m.qtmp = m.q + m.dt * m.k3

    advrhs!(m.k4, m.qtmp, m); _tracer_stage!(tracer, m, 4)
    @. m.q = m.q + (m.dt / 6.0) * (m.k1 + 2*m.k2 + 2*m.k3 + m.k4)

    _tracer_update!(tracer, m)

    @. m.q = m.q * m.diffusion_factor
    m.clock += m.dt
end


"""
    load_checkpoint!(model::QGModel, filepath::String)

Reads on the host (JLD2 must be loaded by the caller, as before) and copies to
the model's device with copyto!.
"""
function load_checkpoint!(model::QGModel, filepath::String)
    if !isfile(filepath)
        error("Checkpoint file not found: $filepath")
    end

    # Load state from JLD2 file (host arrays)
    data = load(filepath)
    saved_q = data["q"]
    saved_clock = data["clock"]

    saved_nk, saved_nl, saved_nz = size(saved_q)
    target_nk, target_nl, target_nz = size(model.q)

    # 1. Layer count check
    if saved_nz != target_nz
        error("Layer count mismatch: checkpoint has $saved_nz layers, target model has $target_nz layers.")
    end

    # 2. Case A: Same Resolution Restart
    if saved_nk == target_nk && saved_nl == target_nl
        println("--> Loading checkpoint at SAME resolution ($(model.n)x$(model.n))...")
        copyto!(model.q, saved_q)
        model.clock = saved_clock
        println("    Successfully loaded state at Day $(round(model.clock / 86400, digits=2)).")
        return model

    # 3. Case B: Double Resolution Restart
    elseif target_nl == 2 * saved_nl
        println("--> Loading checkpoint with DOUBLE resolution ($(saved_nl)x$(saved_nl) -> $(model.n)x$(model.n))...")

        # Assemble on the host, then copy once.
        q_new = zeros(ComplexF64, target_nk, target_nl, target_nz)

        half_old = div(saved_nl, 2)
        old_nk = saved_nk

        # Copy positive and negative l frequencies in (N/2+1, N, Nz) spectral layout
        q_new[1:old_nk, 1:half_old, :] .= saved_q[:, 1:half_old, :]
        q_new[1:old_nk, model.n - half_old + 1:model.n, :] .= saved_q[:, half_old + 1:saved_nl, :]

        # Scale spectral amplitude by 4 to account for 2x2 grid point expansion
        q_new .*= 4.0
        copyto!(model.q, q_new)
        model.clock = saved_clock
        println("    Successfully interpolated state to double resolution at Day $(round(model.clock / 86400, digits=2)).")
        return model

    else
        error("Resolution mismatch: Checkpoint size ($(saved_nl)x$(saved_nl)) is incompatible with target model ($(model.n)x$(model.n)).")
    end
end

"""
    screenlog(model::QGModel, start_time::Float64)

Works for host and device models: the velocity transform and per-layer maxima are
computed on the device, and only nz scalars are copied back to the host.
"""
function screenlog(model::QGModel, start_time::Float64)
    wall_time = Base.time() - start_time
    model_day = model.clock / 86400.0

    dx = model.a / model.n
    u_spec = @. -1im * model.l * model.p                # device (nk, n, nz)
    u_phys = irfft(u_spec, model.n, (1, 2))             # allocating; does not touch model buffers

    # One reduction over (x, y) per layer, then a single small device->host copy
    max_u_layers = Array(vec(maximum(abs, u_phys; dims=(1, 2))))

    has_nans = false
    print(@sprintf("Day: %6.2f | Wall: %7.2fs |", model_day, wall_time))

    for i in 1:model.nz
        max_u = max_u_layers[i]
        cfl = max_u * model.dt / dx

        if isnan(max_u)
            has_nans = true
        end

        print(@sprintf(" cfl_%d:%.3e", i, cfl))
    end

    println()
    return has_nans
end


# (Tracer advancement is now coupled into timestep!(m, tracer) above.)


# simulate
"""
    simulate!(model::QGModel, nsteps::Int, diagnostics::Tuple; log_every::Int=10)
"""
function simulate!(model::QGModel, nsteps::Int, diagnostics::Tuple; log_every::Int=10, tracer=nothing)
    println("Starting simulation for $nsteps steps...")
    start_time = Base.time()

    for step in 1:nsteps
        # Model + tracer advance together in one RK4 (tracer === nothing is a no-op)
        timestep!(model, tracer)

        # Apply diagnostics correctly using the tuple passed as an argument
        foreach(diag -> compute!(diag, model), diagnostics)

        if step % log_every == 0
            has_nans = screenlog(model, start_time)

            if has_nans
                println("Model blew up at step $step (Day $(round(model.clock/86400, digits=2))).")
                break
            end
        end
    end
    println("Simulation ended.")
end
