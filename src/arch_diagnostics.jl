# diagnostics.jl
include(src_dir * "core.jl")
include(src_dir * "linear_stability.jl")


using StaticArrays
using JLD2
using PyPlot


# =============================================================================
# 1. Diagnostic Framework
# =============================================================================
abstract type BaseDiagnostic end

# Helper to check if it's time to compute
function should_update(frequency::Float64, clock::Float64, dt::Float64)
    return mod(clock + dt/2.0, frequency) < dt
end

# =============================================================================
# 2. Core Stats Tracker (EKE & Zonal Flow)
# =============================================================================
mutable struct CoreStatsTracker <: BaseDiagnostic
    frequency::Float64
    t_history::Vector{Float64}
    eke_history::Vector{Vector{Float64}}
end

CoreStatsTracker(freq) = CoreStatsTracker(freq, Float64[], Vector{Float64}[])

function compute!(diag::CoreStatsTracker, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        invert_pv!(m, m.q)
        
        # Parseval's theorem for Spectral EKE
        # Multiply everything except kx=0 and Nyquist by 2 (RFFT symmetry)
        eke_layer = zeros(Float64, m.nz)
        for z in 1:m.nz
            for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
                k2 = m.kh[l, k, 1]^2
                if k2 > 0
                    mag_sq = abs2(m.p[l, k, z]) * k2 * 0.5
                    # Apply symmetry factor for real FFT
                    factor = (k == 1 || k == size(m.p, 2)) ? 1.0 : 2.0
                    eke_layer[z] += mag_sq * factor
                end
            end
            # Normalize by physical grid size squared
            eke_layer[z] /= (m.n^2)^2
        end
        
        push!(diag.t_history, m.clock)
        push!(diag.eke_history, eke_layer)
    end
end

# =============================================================================
# 3. Green's Function Convolution for Vertical Velocity (Omega)
# =============================================================================
safesinh(x) = sinh(clamp(x, -700.0, 700.0))
safecosh(x) = cosh(clamp(x, -700.0, 700.0))

# This is the magic: A 6x6 solver that lives entirely in the CPU registers
function solve_green_6x6(layer_zp, zp, m1, m2, m3, z_sheets, d2, H_total, f)
    # If wave-number is zero, avoid division by zero
    m1_s = m1 == 0 ? 1e-10 : m1
    m2_s = m2 == 0 ? 1e-10 : m2
    m3_s = m3 == 0 ? 1e-10 : m3

    # MMatrix is a mutable StaticArray. It never hits the garbage collector.
    LHS = @MMatrix zeros(ComplexF64, 6, 6)
    RHS = @MVector zeros(ComplexF64, 6)

    # Translate the boundary conditions and interface matching logic
    if layer_zp == 0 
        LHS[1, 1] = safesinh(m1_s * zp); LHS[1, 2] = -safesinh(m1_s * (zp - z_sheets[2])); LHS[1, 3] = -safecosh(m1_s * (zp - z_sheets[2]))
        LHS[2, 1] = m1_s * safecosh(m1_s * zp); LHS[2, 2] = -m1_s * safecosh(m1_s * (zp - z_sheets[2])); LHS[2, 3] = -m1_s * safesinh(m1_s * (zp - z_sheets[2]))
        RHS[2]    = 1.0 / (f^2)
        LHS[3, 3] = 1.0; LHS[3, 4] = -safesinh(m2_s * d2); LHS[3, 5] = -safecosh(m2_s * d2)
        LHS[4, 2] = m1_s; LHS[4, 4] = -m2_s * safecosh(m2_s * d2); LHS[4, 5] = -m2_s * safesinh(m2_s * d2)
        LHS[5, 5] = 1.0; LHS[5, 6] = -safesinh(m3_s * (z_sheets[3] + H_total))
        LHS[6, 4] = m2_s; LHS[6, 6] = -m3_s * safecosh(m3_s * (z_sheets[3] + H_total))
    
    elseif layer_zp == 1
        LHS[1, 1] = safesinh(m1_s * z_sheets[2]); LHS[1, 2] = -safesinh(m2_s * (z_sheets[2] - zp)); LHS[1, 3] = -safecosh(m2_s * (z_sheets[2] - zp))
        LHS[2, 1] = m1_s * safecosh(m1_s * z_sheets[2]); LHS[2, 2] = -m2_s * safecosh(m2_s * (z_sheets[2] - zp)); LHS[2, 3] = -m2_s * safesinh(m2_s * (z_sheets[2] - zp))
        LHS[3, 3] = 1.0; LHS[3, 5] = -1.0
        LHS[4, 2] = m2_s; LHS[4, 4] = -m2_s
        RHS[4]    = 1.0 / (f^2)
        LHS[5, 4] = safesinh(m2_s * (z_sheets[3] - zp)); LHS[5, 5] = safecosh(m2_s * (z_sheets[3] - zp)); LHS[5, 6] = -safesinh(m3_s * (z_sheets[3] + H_total))
        LHS[6, 4] = m2_s * safecosh(m2_s * (z_sheets[3] - zp)); LHS[6, 5] = m2_s * safesinh(m2_s * (z_sheets[3] - zp)); LHS[6, 6] = -m3_s * safecosh(m3_s * (z_sheets[3] + H_total))
    
    elseif layer_zp == 2
        LHS[1, 1] = safesinh(m1_s * z_sheets[2]); LHS[1, 2] = -safesinh(m2_s * d2); LHS[1, 3] = -safecosh(m2_s * d2)
        LHS[2, 1] = m1_s * safecosh(m1_s * z_sheets[2]); LHS[2, 2] = -m2_s * safecosh(m2_s * d2); LHS[2, 3] = -m2_s * safesinh(m2_s * d2)
        LHS[3, 3] = 1.0; LHS[3, 4] = -safesinh(m3_s * (z_sheets[3] - zp)); LHS[3, 5] = -safecosh(m3_s * (z_sheets[3] - zp))
        LHS[4, 2] = m2_s; LHS[4, 4] = -m3_s * safecosh(m3_s * (z_sheets[3] - zp)); LHS[4, 5] = -m3_s * safesinh(m3_s * (z_sheets[3] - zp))
        LHS[5, 5] = 1.0; LHS[5, 6] = -safesinh(m3_s * (zp + H_total))
        LHS[6, 4] = m3_s; LHS[6, 6] = -m3_s * safecosh(m3_s * (zp + H_total))
        RHS[6]    = 1.0 / (f^2)
    end

    # Row normalization to prevent matrix singularity issues at high wavenumbers
    for i in 1:6
        row_max = maximum(abs.(LHS[i, :]))
        if row_max > 0
            LHS[i, :] ./= row_max
            RHS[i] /= row_max
        end
    end

    # SMatrix converts it to immutable for the final fast inversion
    return SMatrix{6,6}(LHS) \ SVector{6}(RHS)
end


# =============================================================================
# Full Continuous Unified QG Budgets & Omega Equation
# =============================================================================
mutable struct UnifiedQGBudgets <: BaseDiagnostic
    frequency::Float64
    n_samples::Int
    z_targets::Vector{Float64}
    n_quad::Int
    
    # 13 2D Spectral Budgets (Ny, Nx_spec, N_targets)
    K_k::Array{Float64, 3}; P_k::Array{Float64, 3}
    APE_mean_conv::Array{Float64, 3}; APE_w_conv::Array{Float64, 3}; APE_nonlin::Array{Float64, 3}
    KE_pres_work::Array{Float64, 3}; KE_w_conv::Array{Float64, 3}; KE_nonlin::Array{Float64, 3}
    PE_hyper::Array{Float64, 3}; KE_hyper::Array{Float64, 3}
    PE_hypo::Array{Float64, 3}; KE_hypo::Array{Float64, 3}
    KE_bot_drag::Array{Float64, 3}
    
    # 1 Physical Profile
    w_rms::Vector{Float64} 
end

function UnifiedQGBudgets(freq::Float64, z_targets::Vector{Float64}, n::Int; n_quad::Int=12)
    nx_spec = div(n, 2) + 1
    M = length(z_targets)
    arrays = [zeros(Float64, n, nx_spec, M) for _ in 1:13]
    UnifiedQGBudgets(freq, 0, z_targets, n_quad, arrays..., zeros(Float64, M))
end

# Exact analytical interpolation of streamfunction
function get_psi_z(m::QGModel, p_spec, z_val::Float64, layer::Int, l_idx::Int, k_idx::Int)
    kh = m.kh[l_idx, k_idx, 1]
    m_eff = kh * m.N[layer] / m.f
    
    z_top = layer == 1 ? 0.0 : -sum(m.H[1:layer-1])
    dz = z_val - z_top
    H_l = m.H[layer]
    
    psi_top = p_spec[l_idx, k_idx, layer]
    psi_bot = (layer == m.nz) ? 0.0 : p_spec[l_idx, k_idx, layer + 1]
    
    if m_eff == 0.0
        r_top = (dz + H_l) / H_l; r_bot = -dz / H_l
        r_d_top = 1.0 / H_l; r_d_bot = -1.0 / H_l
    else
        denom = safesinh(m_eff * H_l)
        r_top = safesinh(m_eff * (dz + H_l)) / denom
        r_bot = safesinh(-m_eff * dz) / denom
        r_d_top = m_eff * safecosh(m_eff * (dz + H_l)) / denom
        r_d_bot = m_eff * safecosh(-m_eff * dz) / denom
    end
    
    return psi_top * r_top + psi_bot * r_bot, psi_top * r_d_top - psi_bot * r_d_bot
end

# Evaluate piecewise analytical Green's Function
function eval_green(coefs, zt, zp, layer_zp, m1, m2, m3, z_sheets, H_total)
    G_val = 0.0 + 0.0im; dG_dz = 0.0 + 0.0im
    
    if layer_zp == 0
        if zt > zp
            G_val = coefs[1] * safesinh(m1 * zt); dG_dz = coefs[1] * m1 * safecosh(m1 * zt)
        elseif zt >= z_sheets[2]
            G_val = coefs[2] * safesinh(m1 * (zt - z_sheets[2])) + coefs[3] * safecosh(m1 * (zt - z_sheets[2]))
            dG_dz = coefs[2] * m1 * safecosh(m1 * (zt - z_sheets[2])) + coefs[3] * m1 * safesinh(m1 * (zt - z_sheets[2]))
        elseif zt >= z_sheets[3]
            G_val = coefs[4] * safesinh(m2 * (zt - z_sheets[3])) + coefs[5] * safecosh(m2 * (zt - z_sheets[3]))
            dG_dz = coefs[4] * m2 * safecosh(m2 * (zt - z_sheets[3])) + coefs[5] * m2 * safesinh(m2 * (zt - z_sheets[3]))
        else
            G_val = coefs[6] * safesinh(m3 * (zt + H_total)); dG_dz = coefs[6] * m3 * safecosh(m3 * (zt + H_total))
        end
    elseif layer_zp == 1
        if zt >= z_sheets[2]
            G_val = coefs[1] * safesinh(m1 * zt); dG_dz = coefs[1] * m1 * safecosh(m1 * zt)
        elseif zt > zp
            G_val = coefs[2] * safesinh(m2 * (zt - zp)) + coefs[3] * safecosh(m2 * (zt - zp))
            dG_dz = coefs[2] * m2 * safecosh(m2 * (zt - zp)) + coefs[3] * m2 * safesinh(m2 * (zt - zp))
        elseif zt >= z_sheets[3]
            G_val = coefs[4] * safesinh(m2 * (zt - zp)) + coefs[5] * safecosh(m2 * (zt - zp))
            dG_dz = coefs[4] * m2 * safecosh(m2 * (zt - zp)) + coefs[5] * m2 * safesinh(m2 * (zt - zp))
        else
            G_val = coefs[6] * safesinh(m3 * (zt + H_total)); dG_dz = coefs[6] * m3 * safecosh(m3 * (zt + H_total))
        end
    elseif layer_zp == 2
        if zt >= z_sheets[2]
            G_val = coefs[1] * safesinh(m1 * zt); dG_dz = coefs[1] * m1 * safecosh(m1 * zt)
        elseif zt >= z_sheets[3]
            G_val = coefs[2] * safesinh(m2 * (zt - z_sheets[3])) + coefs[3] * safecosh(m2 * (zt - z_sheets[3]))
            dG_dz = coefs[2] * m2 * safecosh(m2 * (zt - z_sheets[3])) + coefs[3] * m2 * safesinh(m2 * (zt - z_sheets[3]))
        elseif zt > zp
            G_val = coefs[4] * safesinh(m3 * (zt - zp)) + coefs[5] * safecosh(m3 * (zt - zp))
            dG_dz = coefs[4] * m3 * safecosh(m3 * (zt - zp)) + coefs[5] * m3 * safesinh(m3 * (zt - zp))
        else
            G_val = coefs[6] * safesinh(m3 * (zt + H_total)); dG_dz = coefs[6] * m3 * safecosh(m3 * (zt + H_total))
        end
    end
    return G_val, dG_dz
end

function compute!(diag::UnifiedQGBudgets, m::QGModel)
    if !should_update(diag.frequency, m.clock, m.dt) return end
    invert_pv!(m, m.q)
    
    z_sheets = [0.0, -m.H[1], -m.H[1]-m.H[2], -sum(m.H[1:3])]
    H_tot = sum(m.H[1:3])
    
    # 1. Setup Quadrature Nodes (Exact Python match)
    z_primes = Float64[]; weights = Float64[]; layer_ids = Int[]
    for l in 1:3
        nodes = range(z_sheets[l+1], stop=z_sheets[l], length=diag.n_quad)
        dw = step(nodes)
        w_layer = fill(dw, diag.n_quad)
        w_layer[1] *= 0.5; w_layer[end] *= 0.5
        
        append!(z_primes, nodes)
        append!(weights, w_layer)
        append!(layer_ids, fill(l-1, diag.n_quad))
    end
    
    # 2. Allocate spectrum containers for w
    w_spec = zeros(ComplexF64, m.n, div(m.n, 2) + 1, length(diag.z_targets))
    dwdz_spec = zeros(ComplexF64, m.n, div(m.n, 2) + 1, length(diag.z_targets))
    
    # 3. CONVOLUTION INTEGRAL: Loop over quadrature nodes
    for (idx, zp) in enumerate(z_primes)
        l_zp = layer_ids[idx]
        w_zp = weights[idx]
        
        for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
            if m.kh[l, k, 1] == 0.0 continue end
            psi_z, dpsi_dz = get_psi_z(m, m.p, zp, l_zp + 1, l, k)
            
            b_z = m.f * dpsi_dz

            u_spec = -1im * m.l[l, 1, 1] * psi_z
            v_spec =  1im * m.k[1, k, 1] * psi_z

            # Exact Spectral Derivatives of Q-components
            m.Axp[l, k, 1] = 1im * m.k[1, k, 1] * u_spec
            m.Ayp[l, k, 1] = 1im * m.l[l, 1, 1] * u_spec
            m.Bxp[l, k, 1] = 1im * m.k[1, k, 1] * v_spec
            m.Byp[l, k, 1] = 1im * m.l[l, 1, 1] * v_spec
            m.k1[l, k, 1]  = 1im * m.k[1, k, 1] * b_z
            m.k2[l, k, 1]  = 1im * m.l[l, 1, 1] * b_z
        end
        
        # Transform to physical space using full 3D plans
        mul!(m.u_phys, m.plan_i, m.Axp); ux = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Ayp); uy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Bxp); vx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Byp); vy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k1);  bx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k2);  by = m.u_phys[:, :, 1]

        # Calculate Q1 and Q2 directly into the first two layers of our 3D physical buffer
        @. m.v_phys[:, :, 1] = ux * bx + vx * by
        @. m.v_phys[:, :, 2] = uy * bx + vy * by
        
        # Zero out any remaining layers so they don't pollute the transform
        if m.nz > 2
            m.v_phys[:, :, 3:end] .= 0.0
        end

        # 3D forward FFT -> Q1_spec is in qtmp[:, :, 1], Q2_spec is in qtmp[:, :, 2]
        mul!(m.qtmp, m.plan_f, m.v_phys)

        # Convolve forcing with Green's Function
        for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
            kh = m.kh[l, k, 1]
            if kh == 0.0 continue end
            
            # FIXED: Explicit dimension broadcasting for m.k and m.l
            forcing = -2.0 * (1im * m.k[1, k, 1] * m.qtmp[l, k, 1] + 1im * m.l[l, 1, 1] * m.qtmp[l, k, 2])
            m1 = kh * m.N[1] / m.f; m2 = kh * m.N[2] / m.f; m3 = kh * m.N[3] / m.f
            
            coefs = solve_green_6x6(l_zp, zp, m1, m2, m3, z_sheets, z_sheets[2]-z_sheets[3], H_tot, m.f)
            
            for (i, zt) in enumerate(diag.z_targets)
                G_val, dG_dz = eval_green(coefs, zt, zp, l_zp, m1, m2, m3, z_sheets, H_tot)
                w_spec[l, k, i] += G_val * forcing * w_zp
                dwdz_spec[l, k, i] += dG_dz * forcing * w_zp
            end
        end
    end
    
    # 4. Continuous WKB Topography
    for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
        # FIXED: Explicit dimension broadcasting
        m.Axp[l, k, 1] = -1im * m.l[l, 1, 1] * m.p[l, k, m.nz]
        m.Ayp[l, k, 1] =  1im * m.k[1, k, 1] * m.p[l, k, m.nz]
    end
    
    # Zero out other layers for 3D FFT
    if m.nz > 1
        m.Axp[:, :, 2:end] .= 0.0
        m.Ayp[:, :, 2:end] .= 0.0
    end
    
    mul!(m.u_phys, m.plan_i, m.Axp); u_bot = m.u_phys[:, :, 1]
    mul!(m.v_phys, m.plan_i, m.Ayp); v_bot = m.v_phys[:, :, 1]

    sx_val = hasproperty(m, :sx) ? m.sx : 0.0
    sy_val = hasproperty(m, :sy) ? m.sy : 0.0
    
    # Re-use m.u_phys for the sum to save allocation
    @. m.u_phys[:, :, 1] = u_bot * sx_val + v_bot * sy_val
    if m.nz > 1
        m.u_phys[:, :, 2:end] .= 0.0
    end
    mul!(m.qtmp, m.plan_f, m.u_phys)
    
    for (i, zt) in enumerate(diag.z_targets)
        for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
            kh = m.kh[l, k, 1]
            if kh == 0.0 continue end
            
            m1 = kh * m.N[1] / m.f; m2 = kh * m.N[2] / m.f; m3 = kh * m.N[3] / m.f
            decay = zt < z_sheets[3] ? m3 * (zt + H_tot) : (zt < z_sheets[2] ? m3*m.H[3] + m2*(zt - z_sheets[3]) : m3*m.H[3] + m2*m.H[2] + m1*(zt - z_sheets[2]))
            total_decay = m3*m.H[3] + m2*m.H[2] + m1*m.H[1]
            
            m_eff = zt >= z_sheets[2] ? m1 : (zt >= z_sheets[3] ? m2 : m3)
            ratio = total_decay < 20.0 ? safesinh(total_decay - decay) / safesinh(total_decay) : exp(-decay)
            d_ratio = total_decay < 20.0 ? -m_eff * safecosh(total_decay - decay) / safesinh(total_decay) : -m_eff * exp(-decay)
            
            if m1 == 0.0
                ratio = -zt / H_tot; d_ratio = -1.0 / H_tot
            end
            
            w_spec[l, k, i] += m.qtmp[l, k, 1] * ratio
            dwdz_spec[l, k, i] += m.qtmp[l, k, 1] * d_ratio
        end
    end
    
    # 5. ALLOCATE ALL 14 ENERGY BUDGETS
    w_rms_step = zeros(Float64, length(diag.z_targets))
    
    for (i, zt) in enumerate(diag.z_targets)
        layer = zt >= z_sheets[2] ? 1 : (zt >= z_sheets[3] ? 2 : 3)
        N2 = m.N[layer]^2
        
        dU_dz = layer == 1 ? (m.u[1] - m.u[2]) / m.H[1] : (layer == 2 ? (m.u[2] - m.u[3]) / m.H[2] : m.u[3] / m.H[3])
        dV_dz = layer == 1 ? (m.v[1] - m.v[2]) / m.H[1] : (layer == 2 ? (m.v[2] - m.v[3]) / m.H[2] : m.v[3] / m.H[3])
        
	for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
            kh2 = m.kh[l, k, 1]^2
            if kh2 == 0.0 continue end
            
            psi_z, dpsi_dz = get_psi_z(m, m.p, zt, layer, l, k)
            b_z = m.f * dpsi_dz
            
            # Use k1, k2, k3 as safe temporary buffers that jacobian! won't overwrite
            m.k1[l, k, 1] = psi_z
            m.k2[l, k, 1] = b_z
            m.k3[l, k, 1] = -kh2 * psi_z
        end
        
        # Zero out other layers to prevent interference in the 3D FFT
        if m.nz > 1
            m.k1[:, :, 2:end] .= 0.0
            m.k2[:, :, 2:end] .= 0.0
            m.k3[:, :, 2:end] .= 0.0
        end
        
        jacobian!(m, m.k1, m.k2)
        J_psi_b = m.rhs_buf[:, :, 1]  # Slicing automatically creates a 2D copy
        
        jacobian!(m, m.k1, m.k3)
        J_psi_zeta = m.rhs_buf[:, :, 1] 

        for l in 1:size(m.p, 1), k in 1:size(m.p, 2)
            kh2 = m.kh[l, k, 1]^2
            if kh2 == 0.0 continue end
            
            psi_z = m.Axp[l, k, 1]
            b_z = m.Ayp[l, k, 1]
            w_z = w_spec[l, k, i]
            dw_dz_z = dwdz_spec[l, k, i]
            
            # FIXED: Explicit dimension broadcasting
            u_spec = -1im * m.l[l, 1, 1] * psi_z
            v_spec =  1im * m.k[1, k, 1] * psi_z
            
            # --- Energy Reservoirs ---
            diag.K_k[l, k, i] += 0.5 * kh2 * abs2(psi_z)
            diag.P_k[l, k, i] += 0.5 * abs2(b_z) / N2
            
            # --- Conversions & Non-linear Transfers ---
            diag.APE_mean_conv[l, k, i] += real((m.f / N2) * (dU_dz * conj(v_spec) - dV_dz * conj(u_spec)) * b_z)
            diag.APE_w_conv[l, k, i]    += real(-conj(w_z) * b_z)
            diag.APE_nonlin[l, k, i]    += real(-(1.0 / N2) * conj(b_z) * J_psi_b[l, k])
            
            diag.KE_pres_work[l, k, i]  += real(-m.f * (conj(dw_dz_z) * psi_z + conj(w_z) * (b_z / m.f)))
            diag.KE_w_conv[l, k, i]     += real(conj(w_z) * b_z)
            diag.KE_nonlin[l, k, i]     += real(conj(psi_z) * J_psi_zeta[l, k])
            
            # --- Dissipation ---
            hyper = m.nu * (kh2^(m.diffexp / 2.0)); hypo = m.hypodiff[layer] / kh2
            diag.PE_hyper[l, k, i] += -hyper * (0.5 * abs2(b_z) / N2)
            diag.KE_hyper[l, k, i] += -hyper * (0.5 * kh2 * abs2(psi_z))
            diag.PE_hypo[l, k, i]  += -hypo  * (0.5 * abs2(b_z) / N2)
            diag.KE_hypo[l, k, i]  += -hypo  * (0.5 * kh2 * abs2(psi_z))
            
            if layer == m.nz
                diag.KE_bot_drag[l, k, i] += -2.0 * m.rdrag[end] * (0.5 * kh2 * abs2(psi_z))
            end
        end
        
        # RMS W Calculation
        # FIXED: Pass a valid 3D array to the FFT plan by buffering into m.Axp
        m.Axp[:, :, 1] .= w_spec[:, :, i]
        if m.nz > 1
            m.Axp[:, :, 2:end] .= 0.0
        end
        mul!(m.u_phys, m.plan_i, m.Axp)
        
        w_phys_layer = m.u_phys[:, :, 1]
        w_rms_step[i] = sqrt(sum(w_phys_layer.^2) / length(w_phys_layer))
    end
    
    @. diag.w_rms += w_rms_step
    diag.n_samples += 1

end


function get_running_means(diag::UnifiedQGBudgets)
    if diag.n_samples == 0 return nothing end
    out = Dict{String, Any}("samples" => diag.n_samples)
    out["w_rms"] = diag.w_rms ./ diag.n_samples
    fields = [:K_k, :P_k, :APE_mean_conv, :APE_w_conv, :APE_nonlin, :KE_pres_work, :KE_w_conv, :KE_nonlin, :PE_hyper, :KE_hyper, :PE_hypo, :KE_hypo, :KE_bot_drag]
    for f in fields
        out[string(f)] = getfield(diag, f) ./ diag.n_samples
    end
    return out
end


# =============================================================================
# State Saver (Episodic Checkpointing)
# =============================================================================
mutable struct StateSaver <: BaseDiagnostic
    frequency::Float64
    save_dir::String
end

function compute!(diag::StateSaver, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        data_dir = joinpath(diag.save_dir, "data")
        if !isdir(data_dir)
            mkpath(data_dir)
        end
        
        filepath = joinpath(data_dir, @sprintf("%015.0f.jld2", m.clock))
        
        # Save the minimum state required to perfectly restart
        q_state = m.q
        clock_state = m.clock
        @save filepath q=q_state clock=clock_state
        println("Saved checkpoint to: ", filepath)
    end
end

# =============================================================================
# Snapshot Plotter
# =============================================================================
mutable struct SnapshotPlotter <: BaseDiagnostic
    frequency::Float64
    save_dir::String
    tracker::CoreStatsTracker
end

function compute!(diag::SnapshotPlotter, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        snap_dir = joinpath(diag.save_dir, "snapshots")
        if !isdir(snap_dir)
            mkpath(snap_dir)
        end
        
        # Invert to physical PV for plotting
        mul!(m.u_phys, m.plan_i, m.q) # Temporary use of u_phys buffer for q_phys
        qp = copy(m.u_phys)
        max_q = maximum(abs.(qp), dims=(1, 2))[1, 1, :]
        
        fig = figure(figsize=(14, 10), dpi=200)
        
        # 4-panel PV Plots (assumes 4 layers)
        for i in 1:4
            ax = subplot(2, 4, i > 2 ? i+2 : i)
            ax.imshow(qp[:, :, i], origin="lower", cmap="bwr", 
                      vmin=-max_q[i], vmax=max_q[i])
            ax.axis("off")

	    ax.set_title("q$(i) at day: $(round(model.clock/3600/24))")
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
        if !isempty(diag.tracker.eke_history) # Ensuring we have tracked data
            # Calculate zonal mean of physical u
            @. m.Axp = -1im * m.l * m.p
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













