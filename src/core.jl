using FFTW
using LinearAlgebra
using Printf

# =============================================================================
# 1. Core Model Definition
# =============================================================================
mutable struct QGModel{T, C, P, IP, M}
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
    N::Vector{Float64}
    H::Vector{Float64}
    u::Vector{Float64}
    v::Vector{Float64}
    qx::Vector{Float64}
    qy::Vector{Float64}
    
    # Physics parameters
    rdrag::Vector{Float64}
    nu::Float64
    diffexp::Float64
    hypodiff::Vector{Float64}
    diffusion_factor::T
    diffusion_initialized::Bool
    
    # State and Operators (N/2+1, N, Nz)
    q::C
    L::Array{ComplexF64, 4}
    L_inv::Array{ComplexF64, 4}
    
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

include(src_dir*"tracer.jl")

# =============================================================================
# 2. Initialization & Grid Setup
# =============================================================================
function FSS_Model(nz::Int, n::Int, a::Float64, dt::Float64, 
                   f::Float64, N::Vector{Float64}, H::Vector{Float64}, 
                   Sx::Vector{Float64}, Sy::Vector{Float64}, sx::Float64, sy::Float64)
    # 1. Grid setup
    k_vec = abs.(fftfreq(n, n/a * 2π)[1:div(n,2)+1])
    l_vec = fftfreq(n, n/a * 2π)
    
    # Consistent 3D matrix shapes
    k  = collect(reshape(k_vec, length(k_vec), 1, 1)) # (N/2+1, 1, 1)
    l  = collect(reshape(l_vec, 1, length(l_vec), 1)) # (1, N, 1)
    kh = collect(@. sqrt(k^2 + l^2))                  # (N/2+1, N, 1)
    
    x = collect(reshape(range(0, a, length=n+1)[1:end-1], n, 1, 1)) # (N, 1, 1)
    y = collect(reshape(range(0, a, length=n+1)[1:end-1], 1, n, 1)) # (1, N, 1)

    # 2/3 Orszag Dealiasing Mask (Precomputed 3D Matrix)
    k_max = (n / 3) * (2π / a)
    l_max = (n / 3) * (2π / a)
    dealias_mask = @. (abs(k) < k_max) & (abs(l) < l_max)

    # 2. Background state setup
    Ub = sum(Sx .* H[1:nz-1])
    Vb = sum(Sy .* H[1:nz-1])
    
    u_bg = [Ub, Ub - Sx[1]*H[1], Ub - Sx[1]*H[1] - Sx[2]*H[2], 0.0]
    v_bg = [Vb, Vb - Sy[1]*H[1], Vb - Sy[1]*H[1] - Sy[2]*H[2], 0.0]
    
    qx = [-f^2 * Sy[1] / N[1]^2,
           f^2 * (Sy[1] / N[1]^2 - Sy[2] / N[2]^2),
           f^2 * (Sy[2] / N[2]^2 - Sy[3] / N[3]^2),
           f^2 * Sy[3] / N[3]^2 + f * sx]
          
    qy = [ f^2 * Sx[1] / N[1]^2,
          -f^2 * (Sx[1] / N[1]^2 - Sx[2] / N[2]^2),
          -f^2 * (Sx[2] / N[2]^2 - Sx[3] / N[3]^2),
          -f^2 * Sx[3] / N[3]^2 + f * sy]

    # Initialize default physics parameters
    rdrag = zeros(Float64, nz)
    nu = 0.0
    diffexp = 16.0 
    hypodiff = zeros(Float64, nz)
    diffusion_factor = ones(Float64, div(n,2)+1, n, nz)

    # 3. Pre-allocate spectral arrays (N/2+1, N, Nz)
    q = zeros(ComplexF64, div(n,2)+1, n, nz)
    qtmp = similar(q); k1 = similar(q); k2 = similar(q); k3 = similar(q); k4 = similar(q)
    p = similar(q); rhs_buf = similar(q)
    Axp = similar(q); Ayp = similar(q); Bxp = similar(q); Byp = similar(q)
    
    # 4. Pre-allocate physical arrays (N, N, Nz)
    phys_dummy = zeros(Float64, n, n, nz)
    u_phys = similar(phys_dummy); v_phys = similar(phys_dummy)
    Ax_phys = similar(phys_dummy); Ay_phys = similar(phys_dummy)
    Bx_phys = similar(phys_dummy); By_phys = similar(phys_dummy)
    
    # FFT plans operating on dims (1, 2)
    plan_f = plan_rfft(phys_dummy, (1, 2), flags=FFTW.MEASURE)
    plan_i = plan_irfft(q, n, (1, 2), flags=FFTW.MEASURE)
    
    # 5. Inversion Matrix Setup (N/2+1, N, Nz, Nz)
    L = build_L_matrix(kh, f, N, H, length(k_vec), length(l_vec))
    L_inv = zeros(ComplexF64, length(k_vec), length(l_vec), nz, nz)
    for i in 1:length(k_vec), j in 1:length(l_vec)
        if kh[i, j, 1] > 0
            L_inv[i, j, :, :] = inv(L[i, j, :, :])
        end
    end

    return QGModel(nz, n, a, dt, 0.0, 
                   k, l, kh, x, y, dealias_mask,
                   f, N, H, u_bg, v_bg, qx, qy,
                   rdrag, nu, diffexp, hypodiff, diffusion_factor, false,
                   q, L, L_inv,
                   qtmp, k1, k2, k3, k4, p, rhs_buf,
                   Axp, Ayp, Bxp, Byp,
                   u_phys, v_phys, Ax_phys, Ay_phys, Bx_phys, By_phys,
                   plan_f, plan_i)
end

function build_L_matrix(kh, f, N, H, nk, nl)
    L = zeros(ComplexF64, nk, nl, 4, 4)
    for i in 1:nk, j in 1:nl
        kh_val = kh[i, j, 1]
        if kh_val == 0 continue end
        mu = N .* kh_val .* H[1:3] ./ f
        
        a1 = (f * kh_val / (N[1] * tanh(mu[1]))); b1 = (f * kh_val / (N[1] * sinh(mu[1])))
        a2 = (f * kh_val / (N[2] * tanh(mu[2]))); b2 = (f * kh_val / (N[2] * sinh(mu[2])))
        a3 = (f * kh_val / (N[3] * tanh(mu[3]))); b3 = (f * kh_val / (N[3] * sinh(mu[3])))
        
        L[i, j, 1, 1] = -a1;       L[i, j, 1, 2] = +b1
        L[i, j, 2, 1] = +b1;       L[i, j, 2, 2] = -(a1 + a2); L[i, j, 2, 3] = +b2
        L[i, j, 3, 2] = +b2;       L[i, j, 3, 3] = -(a2 + a3); L[i, j, 3, 4] = +b3
        L[i, j, 4, 3] = +b3;       L[i, j, 4, 4] = -a3
    end
    return L
end

function init_drag!(m::QGModel; r_bottom=0.0, r_surface=0.0, r_interior=0.0)
    fill!(m.rdrag, r_interior)
    m.rdrag[1] = r_surface
    m.rdrag[end] = r_bottom
end

function update_diffusion!(m::QGModel)
    for z in 1:m.nz
        for j in 1:size(m.diffusion_factor, 2), i in 1:size(m.diffusion_factor, 1)
            k2 = m.kh[i, j, 1]^2
            if k2 == 0.0
                m.diffusion_factor[i, j, z] = 1.0
            else
                hyper = exp(-m.nu * (k2^(m.diffexp / 2.0)) * m.dt)
                hypo  = exp(-m.hypodiff[z] / k2 * m.dt)
                m.diffusion_factor[i, j, z] = hyper * hypo
            end
        end
    end
    m.diffusion_initialized = true
end

"""
    initq!(m::QGModel, q_phys::Array{Float64, 3})

Transforms a physical PV perturbation field q_phys(x, y, z) into 
spectral space m.q using the model's forward FFT plan.
"""
function initq!(m::QGModel, q_phys::Array{Float64, 3})
    mul!(m.q, m.plan_f, q_phys)
    m.q[1, 1, :] .= 0.0 + 0.0im 
    @. m.q = m.q * m.dealias_mask
end

# =============================================================================
# 3. Core Physics: RHS and Stepping (Vectorized Matrix Operations)
# =============================================================================
#=
function invert_pv!(m::QGModel, q_in)
    fill!(m.p, 0.0)
    nk = size(q_in, 1)
    nl = size(q_in, 2)
    for j in 1:nl, i in 1:nk
        if m.kh[i, j, 1] > 0
            for z1 in 1:m.nz, z2 in 1:m.nz
                m.p[i, j, z1] += m.L_inv[i, j, z1, z2] * q_in[i, j, z2]
            end
        end
    end
end
=#
function invert_pv!(m::QGModel, q_in)
    fill!(m.p, 0.0)
    nk = size(q_in, 1)
    nl = size(q_in, 2)

    # Loop order flipped! Outer loops for Z, inner loops for spatial grid (i, j)
    # This perfectly matches Julia's column-major memory layout.
    for z2 in 1:m.nz
        for z1 in 1:m.nz
            for j in 1:nl
                for i in 1:nk
                    if m.kh[i, j, 1] > 0
                        @inbounds m.p[i, j, z1] += m.L_inv[i, j, z1, z2] * q_in[i, j, z2]
                    end
                end
            end
        end
    end
end

"""
    jacobian!(m::QGModel, A, B)

Calculates J(A, B) using matrix broadcasting and FFTW plans.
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

#=
"""
    advrhs!(rhs_out, q_in, m::QGModel)

Calculates the RHS of the QG equation using matrix operations.
"""
function advrhs!(rhs_out, q_in, m::QGModel)
    invert_pv!(m, q_in)
    jacobian!(m, m.p, q_in)

    # Reshape 1D background profiles to (1, 1, Nz) for 3D matrix broadcasting
    u_3d     = reshape(m.u, 1, 1, :)
    v_3d     = reshape(m.v, 1, 1, :)
    qx_3d    = reshape(m.qx, 1, 1, :)
    qy_3d    = reshape(m.qy, 1, 1, :)
    rdrag_3d = reshape(m.rdrag, 1, 1, :)

    # Fully vectorized RHS calculation
    @. rhs_out = -m.rhs_buf - 
                 1im * (m.k * u_3d + m.l * v_3d) * q_in - 
                 1im * (m.k * qy_3d - m.l * qx_3d) * m.p + 
                 rdrag_3d * (m.kh^2) * m.p

    # Anchor domain-mean mode
    rhs_out[1, 1, :] .= 0.0 + 0.0im

    # Apply 2/3 dealiasing mask to complete RHS
    @. rhs_out = rhs_out * m.dealias_mask

    # rhs_out .= zeros(size(rhs_out))
end
=#

function advrhs!(rhs_out, q_in, m::QGModel; Cd::Float64 = 2.5e-3)
    invert_pv!(m, q_in)
    jacobian!(m, m.p, q_in)

    # Reshape 1D background profiles for 3D broadcasting
    u_3d  = reshape(m.u, 1, 1, :)
    v_3d  = reshape(m.v, 1, 1, :)
    qx_3d = reshape(m.qx, 1, 1, :)
    qy_3d = reshape(m.qy, 1, 1, :)

    # Advection + background RHS
    @. rhs_out = -m.rhs_buf - 
                 1im * (m.k * u_3d + m.l * v_3d) * q_in - 
                 1im * (m.k * qy_3d - m.l * qx_3d) * m.p

    # Compute and add quadratic drag to the bottom sheet (z = m.nz)
    bot_drag_buf = view(m.Axp, :, :, 1) # Reuse scratch slice
    compute_quadratic_bottom_drag!(bot_drag_buf, m, Cd)
    
    @. rhs_out[:, :, m.nz] += bot_drag_buf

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
    @. m.Axp[:, :, nz] =  1im * m.k * p_bot  # v_spec
    @. m.Ayp[:, :, nz] = -1im * m.l * p_bot  # u_spec

    # 2. Transform velocities to 3D physical space
    mul!(m.Ax_phys, m.plan_i, m.Axp) # v_phys
    mul!(m.Ay_phys, m.plan_i, m.Ayp) # u_phys

    # 3. Compute physical fluxes Fx and Fy at bottom layer
    fill!(m.Bx_phys, 0.0)
    fill!(m.By_phys, 0.0)

    v_bot_phys = view(m.Ax_phys, :, :, nz)
    u_bot_phys = view(m.Ay_phys, :, :, nz)

    @. m.Bx_phys[:, :, nz] =  sqrt(u_bot_phys^2 + v_bot_phys^2) * v_bot_phys
    @. m.By_phys[:, :, nz] = -sqrt(u_bot_phys^2 + v_bot_phys^2) * u_bot_phys

    # 4. Transform physical fluxes back to 3D spectral space
    mul!(m.Bxp, m.plan_f, m.Bx_phys) # Fx_spec
    mul!(m.Byp, m.plan_f, m.By_phys) # Fy_spec

    # 5. Compute spectral flux divergence into 2D drag_out view
    Fx_bot_spec = view(m.Bxp, :, :, nz)
    Fy_bot_spec = view(m.Byp, :, :, nz)

    @. drag_out = -Cd * (1im * m.k * Fx_bot_spec + 1im * m.l * Fy_bot_spec)
end


function timestep!(m::QGModel)
    if !m.diffusion_initialized
        update_diffusion!(m)
    end

    advrhs!(m.k1, m.q, m)
    @. m.qtmp = m.q + 0.5 * m.dt * m.k1

    advrhs!(m.k2, m.qtmp, m)
    @. m.qtmp = m.q + 0.5 * m.dt * m.k2

    advrhs!(m.k3, m.qtmp, m)
    @. m.qtmp = m.q + m.dt * m.k3

    advrhs!(m.k4, m.qtmp, m)
    @. m.q = m.q + (m.dt / 6.0) * (m.k1 + 2*m.k2 + 2*m.k3 + m.k4)

    @. m.q = m.q * m.diffusion_factor
    m.clock += m.dt
end


#=
"""
    double_resolution!(new_model::QGModel, old_model::QGModel)
"""
function double_resolution!(new_model::QGModel, old_model::QGModel)
    old_n = old_model.n
    new_n = new_model.n

    if new_n != old_n * 2
        error("new_model must have exactly twice the grid size of old_model.")
    end

    half_old = div(old_n, 2)
    old_nk = div(old_n, 2) + 1

    fill!(new_model.q, 0.0)

    # Matrix slice assignment matching (N/2+1, N, Nz) layout
    new_model.q[1:old_nk, 1:half_old, :] .= old_model.q[:, 1:half_old, :]
    new_model.q[1:old_nk, new_n - half_old + 1:new_n, :] .= old_model.q[:, half_old + 1:old_n, :]

    new_model.q .*= 4.0
    new_model.clock = old_model.clock

    return new_model
end
=#



"""
    load_checkpoint!(model::QGModel, filepath::String)

Loads a saved simulation state from a .jld2 checkpoint file into `model`.
Automatically detects whether to load at same resolution or interpolate to double resolution.
"""
function load_checkpoint!(model::QGModel, filepath::String)
    if !isfile(filepath)
        error("Checkpoint file not found: $filepath")
    end

    # Load state from JLD2 file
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
        model.q .= saved_q
        model.clock = saved_clock
        println("    Successfully loaded state at Day $(round(model.clock / 86400, digits=2)).")
        return model

    # 3. Case B: Double Resolution Restart
    elseif target_nl == 2 * saved_nl
        println("--> Loading checkpoint with DOUBLE resolution ($(saved_nl)x$(saved_nl) -> $(model.n)x$(model.n))...")
        fill!(model.q, 0.0 + 0.0im)

        half_old = div(saved_nl, 2)
        old_nk = saved_nk

        # Copy positive and negative l frequencies in (N/2+1, N, Nz) spectral layout
        model.q[1:old_nk, 1:half_old, :] .= saved_q[:, 1:half_old, :]
        model.q[1:old_nk, model.n - half_old + 1:model.n, :] .= saved_q[:, half_old + 1:saved_nl, :]

        # Scale spectral amplitude by 4 to account for 2x2 grid point expansion
        model.q .*= 4.0
        model.clock = saved_clock
        println("    Successfully interpolated state to double resolution at Day $(round(model.clock / 86400, digits=2)).")
        return model

    else
        error("Resolution mismatch: Checkpoint size ($(saved_nl)x$(saved_nl)) is incompatible with target model ($(model.n)x$(model.n)).")
    end
end

"""
    screenlog(model::QGModel, start_time::Float64)
"""
function screenlog(model::QGModel, start_time::Float64)
    wall_time = Base.time() - start_time
    model_day = model.clock / 86400.0

    dx = model.a / model.n
    u_spec = -1im .* model.l .* model.p
    u_phys = irfft(u_spec, model.n, (1, 2))

    has_nans = false
    print(@sprintf("Day: %6.2f | Wall: %7.2fs |", model_day, wall_time))

    for i in 1:model.nz
        max_u = maximum(abs, view(u_phys, :, :, i))
        cfl = max_u * model.dt / dx

        if isnan(max_u)
            has_nans = true
        end

        print(@sprintf(" cfl_%d:%.3e", i, cfl))
    end

    println()
    return has_nans
end


# tracer-related
# Strict Type Barriers
advance_tracer!(::Nothing, m::QGModel) = nothing
advance_tracer!(tracer::PassiveTracer, m::QGModel) = timestep_tracer!(tracer, m)


# simulate
"""
    simulate!(model::QGModel, nsteps::Int, diagnostics::Tuple; log_every::Int=10)
"""
function simulate!(model::QGModel, nsteps::Int, diagnostics::Tuple; log_every::Int=10, tracer=nothing)
    println("Starting simulation for $nsteps steps...")
    start_time = Base.time()

    for step in 1:nsteps
        timestep!(model)

	# Type-Stable Tracer Step ---
        advance_tracer!(tracer, model)

        #for diag in diagnostics
        #    compute!(diag, model)
        #end
	foreach(diag -> compute!(diag, model), diags)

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
