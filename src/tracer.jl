# =============================================================================
# Passive Tracer Advection Module (RK4)
# =============================================================================

mutable struct PassiveTracer
    c::Array{ComplexF64, 3}       
    c_phys::Array{Float64, 3}     
    c_tmp::Array{ComplexF64, 3}   # Scratch for intermediate RK4 states
    k1::Array{ComplexF64, 3}
    k2::Array{ComplexF64, 3}
    k3::Array{ComplexF64, 3}
    k4::Array{ComplexF64, 3}
    κ::Float64                    
    Γ::Vector{Float64}            # Now a Vector to support Γ(y)
end

function init_tracer(m::QGModel; κ::Float64 = 10.0, Γ::Union{Float64, Vector{Float64}} = 1.0)
    c = zeros(ComplexF64, size(m.q))
    c_phys = zeros(Float64, size(m.u_phys))
    c_tmp = zeros(ComplexF64, size(m.q))
    k1 = zeros(ComplexF64, size(m.q))
    k2 = zeros(ComplexF64, size(m.q))
    k3 = zeros(ComplexF64, size(m.q))
    k4 = zeros(ComplexF64, size(m.q))
    
    # Automatically promote a scalar Γ to a uniform Vector matching the y-grid
    gamma_vec = Γ isa Float64 ? fill(Γ, m.n) : Γ
    
    return PassiveTracer(c, c_phys, c_tmp, k1, k2, k3, k4, κ, gamma_vec)
end

function tracer_rhs!(tracer::PassiveTracer, m::QGModel, c_in::Array{ComplexF64, 3}, rhs_out::Array{ComplexF64, 3})
    # 1. Compute physical tracer gradients (∇c')
    @. m.Axp = 1im * m.k * c_in
    @. m.Ayp = 1im * m.l * c_in
    mul!(m.Ax_phys, m.plan_i, m.Axp) 
    mul!(m.Ay_phys, m.plan_i, m.Ayp) 
    
    # 2. Get physical velocities from streamfunction
    @. m.Axp = -1im * m.l * m.p
    @. m.Ayp =  1im * m.k * m.p
    mul!(m.u_phys, m.plan_i, m.Axp) 
    mul!(m.v_phys, m.plan_i, m.Ayp) 
    
    # Add mean zonal flow (m.u) to u_eddy for total advection
    m.u_phys .+= reshape(m.u, 1, 1, m.nz)
    
    # 3. Compute total advection in physical space
    # Total Advection = u_tot * ∂c'/∂x + v_eddy * (∂c'/∂y + Γ(y))
    Γ_3D = reshape(tracer.Γ, 1, m.n, 1) # Reshape for broadcasting along the y-axis
    
    @. m.Bx_phys = m.u_phys * m.Ax_phys + m.v_phys * (m.Ay_phys + Γ_3D)
    mul!(m.Bxp, m.plan_f, m.Bx_phys) 
    
    # 4. Build full RHS
    for z in 1:m.nz
        for l in 1:size(m.p, 2), k in 1:size(m.p, 1)
            kh2 = m.kh[k, l, 1]^2
            
            # The v'Γ term is now natively included inside m.Bxp!
            rhs_out[k, l, z] = -m.Bxp[k, l, z] - (tracer.κ * kh2 * c_in[k, l, z])
        end
    end
    
    # 5. Apply the model's dealiasing mask
    @. rhs_out *= m.dealias_mask
end

function timestep_tracer!(tracer::PassiveTracer, m::QGModel)
    dt = m.dt
    
    # RK4 Stage 1
    tracer_rhs!(tracer, m, tracer.c, tracer.k1)
    
    # RK4 Stage 2
    @. tracer.c_tmp = tracer.c + 0.5 * dt * tracer.k1
    tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k2)
    
    # RK4 Stage 3
    @. tracer.c_tmp = tracer.c + 0.5 * dt * tracer.k2
    tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k3)
    
    # RK4 Stage 4
    @. tracer.c_tmp = tracer.c + dt * tracer.k3
    tracer_rhs!(tracer, m, tracer.c_tmp, tracer.k4)
    
    # Final Update
    @. tracer.c = tracer.c + (dt / 6.0) * (tracer.k1 + 2.0 * tracer.k2 + 2.0 * tracer.k3 + tracer.k4)
end





