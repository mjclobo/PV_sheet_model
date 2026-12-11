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
        
        # This was already perfectly generalized to m.nz!
        eke_layer = zeros(Float64, m.nz)
        nk = size(m.p, 1) # N/2 + 1
        nl = size(m.p, 2) # N

        for z in 1:m.nz
            for l in 1:nl, k in 1:nk
                k2 = m.kh[k, l, 1]^2
                if k2 > 0
                    mag_sq = abs2(m.p[k, l, z]) * k2 * 0.5
                    factor = (k == 1 || k == nk) ? 1.0 : 2.0
                    eke_layer[z] += mag_sq * factor
                end
            end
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

function solve_green(nz, layer_zp, zp, m_vec, z_sheets, d2, H_total, f)
    if nz == 4
        # --- ORIGINAL 4-SHEET (6x6) SOLVER ---
        m1_s = m_vec[1] == 0 ? 1e-10 : m_vec[1]
        m2_s = m_vec[2] == 0 ? 1e-10 : m_vec[2]
        m3_s = m_vec[3] == 0 ? 1e-10 : m_vec[3]

        LHS = @MMatrix zeros(ComplexF64, 6, 6)
        RHS = @MVector zeros(ComplexF64, 6)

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

        for i in 1:6
            row_max = maximum(abs.(LHS[i, :]))
            if row_max > 0
                LHS[i, :] ./= row_max
                RHS[i] /= row_max
            end
        end
        return SMatrix{6,6}(LHS) \ SVector{6}(RHS)

    elseif nz == 3
        # --- NEW 3-SHEET (4x4) SOLVER ---
        m1_s = m_vec[1] == 0 ? 1e-10 : m_vec[1]
        m2_s = m_vec[2] == 0 ? 1e-10 : m_vec[2]

        LHS = @MMatrix zeros(ComplexF64, 4, 4)
        RHS = @MVector zeros(ComplexF64, 4)

        if layer_zp == 0 
            # Source in Layer 1
            LHS[1, 1] = safesinh(m1_s * zp); LHS[1, 2] = -safesinh(m1_s * (zp - z_sheets[2])); LHS[1, 3] = -safecosh(m1_s * (zp - z_sheets[2]))
            LHS[2, 1] = m1_s * safecosh(m1_s * zp); LHS[2, 2] = -m1_s * safecosh(m1_s * (zp - z_sheets[2])); LHS[2, 3] = -m1_s * safesinh(m1_s * (zp - z_sheets[2]))
            RHS[2]    = 1.0 / (f^2)
            LHS[3, 3] = 1.0; LHS[3, 4] = -safesinh(m2_s * (z_sheets[2] + H_total))
            LHS[4, 2] = m1_s; LHS[4, 4] = -m2_s * safecosh(m2_s * (z_sheets[2] + H_total))
        elseif layer_zp == 1
            # Source in Layer 2
            LHS[1, 1] = safesinh(m1_s * z_sheets[2]); LHS[1, 2] = -safesinh(m2_s * (z_sheets[2] - zp)); LHS[1, 3] = -safecosh(m2_s * (z_sheets[2] - zp))
            LHS[2, 1] = m1_s * safecosh(m1_s * z_sheets[2]); LHS[2, 2] = -m2_s * safecosh(m2_s * (z_sheets[2] - zp)); LHS[2, 3] = -m2_s * safesinh(m2_s * (z_sheets[2] - zp))
            LHS[3, 3] = 1.0; LHS[3, 4] = -safesinh(m2_s * (zp + H_total))
            LHS[4, 2] = m2_s; LHS[4, 4] = -m2_s * safecosh(m2_s * (zp + H_total))
            RHS[4]    = 1.0 / (f^2)
        end

        for i in 1:4
            row_max = maximum(abs.(LHS[i, :]))
            if row_max > 0
                LHS[i, :] ./= row_max
                RHS[i] /= row_max
            end
        end
        
        # Pad back to length 6 with zeros so the struct layout and eval_green function remain identical
        res = SMatrix{4,4}(LHS) \ SVector{4}(RHS)
        return SVector{6, ComplexF64}(res[1], res[2], res[3], res[4], 0.0+0.0im, 0.0+0.0im)

    else
        error("Diagnostics currently only support 3 or 4 sheet configurations (m.nz = 3 or 4).")
    end
end


# =============================================================================
# Full Continuous Unified QG Budgets & Omega Equation
# =============================================================================
mutable struct UnifiedQGBudgets <: BaseDiagnostic
    frequency::Float64
    n_samples::Int
    z_targets::Vector{Float64}
    n_quad::Int
    
    # 13 2D Spectral Budgets (Nx_spec, Ny, N_targets)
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
    arrays = [zeros(Float64, nx_spec, n, M) for _ in 1:13]
    UnifiedQGBudgets(freq, 0, z_targets, n_quad, arrays..., zeros(Float64, M))
end


function get_psi_z(m::QGModel, p_spec, z_val::Float64, layer::Int, k_idx::Int, l_idx::Int)
    kh = m.kh[k_idx, l_idx, 1]
    m_eff = kh * m.N[layer] / m.f
    
    z_top = layer == 1 ? 0.0 : -sum(m.H[1:layer-1])
    dz = z_val - z_top
    H_l = m.H[layer]
    
    psi_top = p_spec[k_idx, l_idx, layer]
    psi_bot = (layer == m.nz) ? 0.0 : p_spec[k_idx, l_idx, layer + 1]
    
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

function eval_green(nz, coefs, zt, zp, layer_zp, m_vec, z_sheets, H_total)
    G_val = 0.0 + 0.0im; dG_dz = 0.0 + 0.0im
    
    if nz == 4
        m1, m2, m3 = m_vec[1], m_vec[2], m_vec[3]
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

    elseif nz == 3
        m1, m2 = m_vec[1], m_vec[2]
        if layer_zp == 0
            if zt > zp
                G_val = coefs[1] * safesinh(m1 * zt); dG_dz = coefs[1] * m1 * safecosh(m1 * zt)
            elseif zt >= z_sheets[2]
                G_val = coefs[2] * safesinh(m1 * (zt - z_sheets[2])) + coefs[3] * safecosh(m1 * (zt - z_sheets[2]))
                dG_dz = coefs[2] * m1 * safecosh(m1 * (zt - z_sheets[2])) + coefs[3] * m1 * safesinh(m1 * (zt - z_sheets[2]))
            else
                G_val = coefs[4] * safesinh(m2 * (zt + H_total)); dG_dz = coefs[4] * m2 * safecosh(m2 * (zt + H_total))
            end
        elseif layer_zp == 1
            if zt >= z_sheets[2]
                G_val = coefs[1] * safesinh(m1 * zt); dG_dz = coefs[1] * m1 * safecosh(m1 * zt)
            elseif zt > zp
                G_val = coefs[2] * safesinh(m2 * (zt - zp)) + coefs[3] * safecosh(m2 * (zt - zp))
                dG_dz = coefs[2] * m2 * safecosh(m2 * (zt - zp)) + coefs[3] * m2 * safesinh(m2 * (zt - zp))
            else
                G_val = coefs[4] * safesinh(m2 * (zt + H_total)); dG_dz = coefs[4] * m2 * safecosh(m2 * (zt + H_total))
            end
        end
    end

    return G_val, dG_dz
end

function compute!(diag::UnifiedQGBudgets, m::QGModel)
    if !should_update(diag.frequency, m.clock, m.dt) return end
    invert_pv!(m, m.q)
    
    # 1. Setup Z-sheets dynamically based on Nz
    z_sheets = zeros(Float64, m.nz)
    for i in 2:m.nz
        z_sheets[i] = z_sheets[i-1] - m.H[i-1]
    end
    H_tot = sum(m.H[1:m.nz-1])
    
    # 2. Setup Quadrature Nodes
    z_primes = Float64[]; weights = Float64[]; layer_ids = Int[]
    for l in 1:m.nz-1
        nodes = range(z_sheets[l+1], stop=z_sheets[l], length=diag.n_quad)
        dw = step(nodes)
        w_layer = fill(dw, diag.n_quad)
        w_layer[1] *= 0.5; w_layer[end] *= 0.5
        
        append!(z_primes, nodes)
        append!(weights, w_layer)
        append!(layer_ids, fill(l-1, diag.n_quad))
    end
    
    nk = div(m.n, 2) + 1
    nl = m.n
    
    # 3. Allocate spectrum containers for w (nk, nl, n_targets)
    w_spec = zeros(ComplexF64, nk, nl, length(diag.z_targets))
    dwdz_spec = zeros(ComplexF64, nk, nl, length(diag.z_targets))
    
    # 4. CONVOLUTION INTEGRAL
    for (idx, zp) in enumerate(z_primes)
        l_zp = layer_ids[idx]
        w_zp = weights[idx]
        
        for l in 1:nl, k in 1:nk
            if m.kh[k, l, 1] == 0.0 continue end
            psi_z, dpsi_dz = get_psi_z(m, m.p, zp, l_zp + 1, k, l)
            
            b_z = m.f * dpsi_dz

            u_spec = -1im * m.l[1, l, 1] * psi_z
            v_spec =  1im * m.k[k, 1, 1] * psi_z

            # Exact Spectral Derivatives of Q-components
            m.Axp[k, l, 1] = 1im * m.k[k, 1, 1] * u_spec
            m.Ayp[k, l, 1] = 1im * m.l[1, l, 1] * u_spec
            m.Bxp[k, l, 1] = 1im * m.k[k, 1, 1] * v_spec
            m.Byp[k, l, 1] = 1im * m.l[1, l, 1] * v_spec
            m.k1[k, l, 1]  = 1im * m.k[k, 1, 1] * b_z
            m.k2[k, l, 1]  = 1im * m.l[1, l, 1] * b_z
        end
        
        if m.nz > 1
            m.Axp[:, :, 2:end] .= 0.0
            m.Ayp[:, :, 2:end] .= 0.0
            m.Bxp[:, :, 2:end] .= 0.0
            m.Byp[:, :, 2:end] .= 0.0
            m.k1[:, :, 2:end]  .= 0.0
            m.k2[:, :, 2:end]  .= 0.0
        end

        # Transform to physical space
        mul!(m.u_phys, m.plan_i, m.Axp); ux = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Ayp); uy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Bxp); vx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Byp); vy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k1);  bx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k2);  by = m.u_phys[:, :, 1]

        # Calculate Q1 and Q2 directly into 3D physical buffer
        @. m.v_phys[:, :, 1] = ux * bx + vx * by
        @. m.v_phys[:, :, 2] = uy * bx + vy * by
        
        if m.nz > 2
            m.v_phys[:, :, 3:end] .= 0.0
        end

        # 3D forward FFT -> Q1_spec is in qtmp[k, l, 1], Q2_spec is in qtmp[k, l, 2]
        mul!(m.qtmp, m.plan_f, m.v_phys)

        # Convolve forcing with Green's Function
        for l in 1:nl, k in 1:nk
            kh = m.kh[k, l, 1]
            if kh == 0.0 continue end
            
            forcing = -2.0 * (1im * m.k[k, 1, 1] * m.qtmp[k, l, 1] + 1im * m.l[1, l, 1] * m.qtmp[k, l, 2])
            
            m_vec = zeros(Float64, 3)
            for z in 1:m.nz-1
                m_vec[z] = kh * m.N[z] / m.f
            end
            
            d2_val = m.nz >= 3 ? m.H[2] : 0.0
            coefs = solve_green(m.nz, l_zp, zp, m_vec, z_sheets, d2_val, H_tot, m.f)
            
            for (i, zt) in enumerate(diag.z_targets)
                G_val, dG_dz = eval_green(m.nz, coefs, zt, zp, l_zp, m_vec, z_sheets, H_tot)
                w_spec[k, l, i] += G_val * forcing * w_zp
                dwdz_spec[k, l, i] += dG_dz * forcing * w_zp
            end
        end
    end
    
    # 5. Continuous WKB Topography
    for l in 1:nl, k in 1:nk
        m.Axp[k, l, 1] = -1im * m.l[1, l, 1] * m.p[k, l, m.nz]
        m.Ayp[k, l, 1] =  1im * m.k[k, 1, 1] * m.p[k, l, m.nz]
    end
    
    if m.nz > 1
        m.Axp[:, :, 2:end] .= 0.0
        m.Ayp[:, :, 2:end] .= 0.0
    end
    
    mul!(m.u_phys, m.plan_i, m.Axp); u_bot = m.u_phys[:, :, 1]
    mul!(m.v_phys, m.plan_i, m.Ayp); v_bot = m.v_phys[:, :, 1]

    sx_val = hasproperty(m, :sx) ? m.sx : 0.0
    sy_val = hasproperty(m, :sy) ? m.sy : 0.0
    
    @. m.u_phys[:, :, 1] = u_bot * sx_val + v_bot * sy_val
    if m.nz > 1
        m.u_phys[:, :, 2:end] .= 0.0
    end
    mul!(m.qtmp, m.plan_f, m.u_phys)
    
    for (i, zt) in enumerate(diag.z_targets)
        for l in 1:nl, k in 1:nk
            kh = m.kh[k, l, 1]
            if kh == 0.0 continue end
            
            m_vec = zeros(Float64, 3)
            for z in 1:m.nz-1
                m_vec[z] = kh * m.N[z] / m.f
            end
            
            if m.nz == 4
                m1, m2, m3 = m_vec[1], m_vec[2], m_vec[3]
                decay = zt < z_sheets[3] ? m3 * (zt + H_tot) : (zt < z_sheets[2] ? m3*m.H[3] + m2*(zt - z_sheets[3]) : m3*m.H[3] + m2*m.H[2] + m1*(zt - z_sheets[2]))
                total_decay = m3*m.H[3] + m2*m.H[2] + m1*m.H[1]
                m_eff = zt >= z_sheets[2] ? m1 : (zt >= z_sheets[3] ? m2 : m3)
            elseif m.nz == 3
                m1, m2 = m_vec[1], m_vec[2]
                decay = zt < z_sheets[2] ? m2 * (zt + H_tot) : m2*m.H[2] + m1*(zt - z_sheets[2])
                total_decay = m2*m.H[2] + m1*m.H[1]
                m_eff = zt >= z_sheets[2] ? m1 : m2
            end
            
            ratio = total_decay < 20.0 ? safesinh(total_decay - decay) / safesinh(total_decay) : exp(-decay)
            d_ratio = total_decay < 20.0 ? -m_eff * safecosh(total_decay - decay) / safesinh(total_decay) : -m_eff * exp(-decay)
            
            if m_vec[1] == 0.0
                ratio = -zt / H_tot; d_ratio = -1.0 / H_tot
            end
            
            w_spec[k, l, i] += m.qtmp[k, l, 1] * ratio
            dwdz_spec[k, l, i] += m.qtmp[k, l, 1] * d_ratio
        end
    end
    
    # 6. ALLOCATE ALL 14 ENERGY BUDGETS
    w_rms_step = zeros(Float64, length(diag.z_targets))
    
    for (i, zt) in enumerate(diag.z_targets)
        if m.nz == 4
            layer = zt >= z_sheets[2] ? 1 : (zt >= z_sheets[3] ? 2 : 3)
        elseif m.nz == 3
            layer = zt >= z_sheets[2] ? 1 : 2
        end

        N2 = m.N[layer]^2
        
        # Greatly simplified thanks to arbitrary m.nz generalized backgrounds in core.jl
        dU_dz = (m.u[layer] - m.u[layer+1]) / m.H[layer]
        dV_dz = (m.v[layer] - m.v[layer+1]) / m.H[layer]
        
        for l in 1:nl, k in 1:nk
            kh2 = m.kh[k, l, 1]^2
            if kh2 == 0.0 continue end
            
            psi_z, dpsi_dz = get_psi_z(m, m.p, zt, layer, k, l)
            b_z = m.f * dpsi_dz
            
            m.k1[k, l, 1] = psi_z
            m.k2[k, l, 1] = b_z
            m.k3[k, l, 1] = -kh2 * psi_z
        end
        
        if m.nz > 1
            m.k1[:, :, 2:end] .= 0.0
            m.k2[:, :, 2:end] .= 0.0
            m.k3[:, :, 2:end] .= 0.0
        end
        
        jacobian!(m, m.k1, m.k2)
        J_psi_b = copy(m.rhs_buf[:, :, 1])
        
        jacobian!(m, m.k1, m.k3)
        J_psi_zeta = copy(m.rhs_buf[:, :, 1])

        for l in 1:nl, k in 1:nk
            kh2 = m.kh[k, l, 1]^2
            if kh2 == 0.0 continue end
            
            psi_z, dpsi_dz = get_psi_z(m, m.p, zt, layer, k, l)
            b_z = m.f * dpsi_dz
            w_z = w_spec[k, l, i]
            dw_dz_z = dwdz_spec[k, l, i]
            
            u_spec = -1im * m.l[1, l, 1] * psi_z
            v_spec =  1im * m.k[k, 1, 1] * psi_z
            
            # --- Energy Reservoirs ---
            diag.K_k[k, l, i] += 0.5 * kh2 * abs2(psi_z)
            diag.P_k[k, l, i] += 0.5 * abs2(b_z) / N2
            
            # --- Conversions & Non-linear Transfers ---
            diag.APE_mean_conv[k, l, i] += real((m.f / N2) * (dU_dz * conj(v_spec) - dV_dz * conj(u_spec)) * b_z)
            diag.APE_w_conv[k, l, i]    += real(-conj(w_z) * b_z)
            diag.APE_nonlin[k, l, i]    += real(-(1.0 / N2) * conj(b_z) * J_psi_b[k, l])
            
            diag.KE_pres_work[k, l, i]  += real(-m.f * (conj(dw_dz_z) * psi_z + conj(w_z) * (b_z / m.f)))
            diag.KE_w_conv[k, l, i]     += real(conj(w_z) * b_z)
            diag.KE_nonlin[k, l, i]     += real(conj(psi_z) * J_psi_zeta[k, l])
            
            # --- Dissipation ---
            hyper = m.nu * (kh2^(m.diffexp / 2.0)); hypo = m.hypodiff[layer] / kh2
            diag.PE_hyper[k, l, i] += -hyper * (0.5 * abs2(b_z) / N2)
            diag.KE_hyper[k, l, i] += -hyper * (0.5 * kh2 * abs2(psi_z))
            diag.PE_hypo[k, l, i]  += -hypo  * (0.5 * abs2(b_z) / N2)
            diag.KE_hypo[k, l, i]  += -hypo  * (0.5 * kh2 * abs2(psi_z))
            
            if layer == m.nz
                diag.KE_bot_drag[k, l, i] += -2.0 * m.rdrag[end] * (0.5 * kh2 * abs2(psi_z))
            end
        end
        
        # RMS W Calculation
        m.Axp[1:nk, 1:nl, 1] .= w_spec[:, :, i]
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



# =============================================================================
# Zonal Flow Hovmöller Tracker
# =============================================================================
mutable struct ZonalFlowTracker <: BaseDiagnostic
    frequency::Float64
    t_history::Vector{Float64}
    u_zm_history::Vector{Matrix{Float64}} # Stores an (Ny, Nz) matrix per time step
end

ZonalFlowTracker(freq) = ZonalFlowTracker(freq, Float64[], Matrix{Float64}[])

function compute!(diag::ZonalFlowTracker, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        # Ensure the streamfunction (p) is synced with the current PV (q)
        invert_pv!(m, m.q)

        # Calculate u in spectral space using a scratch buffer (Axp)
        # to prevent overwriting live state data during the FFT
        @. m.Axp = -1im * m.l * m.p
        mul!(m.u_phys, m.plan_i, m.Axp)

        # Average along the zonal (x) direction (Dimension 1)
        # Drop the singleton dimension to yield a 2D array: (Ny, Nz)
        u_zm = dropdims(sum(m.u_phys, dims=1) ./ m.n, dims=1)

        push!(diag.t_history, m.clock)
        push!(diag.u_zm_history, u_zm)
    end
end


# =============================================================================
# Eddy PV Flux Tracker (Heat, Vorticity, & Vertical Buoyancy Fluxes vs. y and k)
# Includes Zonal-Mean Gradients and Eulerian Tracer Flux for Diffusivity Calculations
# =============================================================================
# Parameterize the struct {P} to securely type the FFT plan instead of using Any
mutable struct EddyFluxTracker{P} <: BaseDiagnostic
    frequency::Float64
    start_time::Float64  
    n_samples::Int
    z_targets::Vector{Float64}
    n_quad::Int
    
    # 3D Arrays for running sums: (N_k, N_y, N_targets)
    v_zeta_flux::Array{Float64, 3}
    v_b_flux::Array{Float64, 3}
    w_b_flux::Array{Float64, 3}
    v_c_flux::Array{Float64, 3}  

    # 2D Arrays for running mean gradients: (N_y, N_targets)
    dq_dy::Array{Float64, 2}
    db_dy::Array{Float64, 2}
    dzeta_dy::Array{Float64, 2}
    dc_dy::Array{Float64, 2}     # <-- NEW: Tracer perturbation gradient
    
    plan_rfft_x::P
    tracer::PassiveTracer        
end

function EddyFluxTracker(freq::Float64, z_targets::Vector{Float64}, n::Int, tracer::PassiveTracer; n_quad::Int=12, start_time::Float64=0.0)
    nk = div(n, 2) + 1
    M = length(z_targets)
    
    v_zeta = zeros(Float64, nk, n, M)
    v_b = zeros(Float64, nk, n, M)
    w_b = zeros(Float64, nk, n, M)
    v_c = zeros(Float64, nk, n, M) 

    dq_dy = zeros(Float64, n, M)
    db_dy = zeros(Float64, n, M)
    dzeta_dy = zeros(Float64, n, M)
    dc_dy = zeros(Float64, n, M) # <-- NEW
    
    dummy_phys = zeros(Float64, n, n)
    # Using ESTIMATE is faster for startup than MEASURE and perfectly fine for 1D transforms
    plan_rfft_x = plan_rfft(dummy_phys, 1, flags=FFTW.ESTIMATE) 
    
    return EddyFluxTracker(freq, start_time, 0, z_targets, n_quad, v_zeta, v_b, w_b, v_c, dq_dy, db_dy, dzeta_dy, dc_dy, plan_rfft_x, tracer)
end

function compute!(diag::EddyFluxTracker, m::QGModel)
    # Explicitly return nothing to maintain type stability
    if m.clock < diag.start_time 
        return nothing 
    end

    if !should_update(diag.frequency, m.clock, m.dt) 
        return nothing 
    end

    invert_pv!(m, m.q)
    
    nk = size(m.p, 1)
    nl = size(m.p, 2)
    n_phys = m.n
    z_sheets = [0.0, -m.H[1], -m.H[1]-m.H[2], -sum(m.H[1:3])]
    H_tot = sum(m.H[1:3])
    
    # -------------------------------------------------------------------------
    # 1. Compute w_spec (omega) for all target depths via Green's function
    # -------------------------------------------------------------------------
    w_spec = zeros(ComplexF64, nk, nl, length(diag.z_targets))
    
    # Setup Quadrature Nodes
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
    
    # Convolution Integral for Interior Forcing
    for (idx, zp) in enumerate(z_primes)
        l_zp = layer_ids[idx]
        w_zp = weights[idx]
        
        for l in 1:nl, k in 1:nk
            if m.kh[k, l, 1] == 0.0 continue end
            psi_z, dpsi_dz = get_psi_z(m, m.p, zp, l_zp + 1, k, l)
            b_z = m.f * dpsi_dz

            u_spec = -1im * m.l[1, l, 1] * psi_z
            v_spec =  1im * m.k[k, 1, 1] * psi_z

            m.Axp[k, l, 1] = 1im * m.k[k, 1, 1] * u_spec
            m.Ayp[k, l, 1] = 1im * m.l[1, l, 1] * u_spec
            m.Bxp[k, l, 1] = 1im * m.k[k, 1, 1] * v_spec
            m.Byp[k, l, 1] = 1im * m.l[1, l, 1] * v_spec
            m.k1[k, l, 1]  = 1im * m.k[k, 1, 1] * b_z
            m.k2[k, l, 1]  = 1im * m.l[1, l, 1] * b_z
        end
        
        if m.nz > 1
            m.Axp[:, :, 2:end] .= 0.0; m.Ayp[:, :, 2:end] .= 0.0
            m.Bxp[:, :, 2:end] .= 0.0; m.Byp[:, :, 2:end] .= 0.0
            m.k1[:, :, 2:end]  .= 0.0; m.k2[:, :, 2:end]  .= 0.0
        end

        mul!(m.u_phys, m.plan_i, m.Axp); ux = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Ayp); uy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Bxp); vx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.Byp); vy = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k1);  bx = m.u_phys[:, :, 1]
        mul!(m.u_phys, m.plan_i, m.k2);  by = m.u_phys[:, :, 1]

        @. m.v_phys[:, :, 1] = ux * bx + vx * by
        @. m.v_phys[:, :, 2] = uy * bx + vy * by
        if m.nz > 2; m.v_phys[:, :, 3:end] .= 0.0; end

        mul!(m.qtmp, m.plan_f, m.v_phys)

        for l in 1:nl, k in 1:nk
            kh = m.kh[k, l, 1]
            if kh == 0.0 continue end
            
            forcing = -2.0 * (1im * m.k[k, 1, 1] * m.qtmp[k, l, 1] + 1im * m.l[1, l, 1] * m.qtmp[k, l, 2])
            m1 = kh * m.N[1] / m.f; m2 = kh * m.N[2] / m.f; m3 = kh * m.N[3] / m.f
            
            coefs = solve_green_6x6(l_zp, zp, m1, m2, m3, z_sheets, z_sheets[2]-z_sheets[3], H_tot, m.f)
            
            for (i, zt) in enumerate(diag.z_targets)
                G_val, _ = eval_green(coefs, zt, zp, l_zp, m1, m2, m3, z_sheets, H_tot)
                w_spec[k, l, i] += G_val * forcing * w_zp
            end
        end
    end
    
    # Boundary Forcing (WKB Topography)
    for l in 1:nl, k in 1:nk
        m.Axp[k, l, 1] = -1im * m.l[1, l, 1] * m.p[k, l, m.nz]
        m.Ayp[k, l, 1] =  1im * m.k[k, 1, 1] * m.p[k, l, m.nz]
    end
    if m.nz > 1
        m.Axp[:, :, 2:end] .= 0.0
        m.Ayp[:, :, 2:end] .= 0.0
    end
    
    mul!(m.u_phys, m.plan_i, m.Axp); u_bot = m.u_phys[:, :, 1]
    mul!(m.v_phys, m.plan_i, m.Ayp); v_bot = m.v_phys[:, :, 1]

    sx_val = hasproperty(m, :sx) ? m.sx : 0.0
    sy_val = hasproperty(m, :sy) ? m.sy : 0.0
    
    @. m.u_phys[:, :, 1] = u_bot * sx_val + v_bot * sy_val
    if m.nz > 1; m.u_phys[:, :, 2:end] .= 0.0; end
    mul!(m.qtmp, m.plan_f, m.u_phys)
    
    for (i, zt) in enumerate(diag.z_targets)
        for l in 1:nl, k in 1:nk
            kh = m.kh[k, l, 1]
            if kh == 0.0 continue end
            
            m1 = kh * m.N[1] / m.f; m2 = kh * m.N[2] / m.f; m3 = kh * m.N[3] / m.f
            decay = zt < z_sheets[3] ? m3 * (zt + H_tot) : (zt < z_sheets[2] ? m3*m.H[3] + m2*(zt - z_sheets[3]) : m3*m.H[3] + m2*m.H[2] + m1*(zt - z_sheets[2]))
            total_decay = m3*m.H[3] + m2*m.H[2] + m1*m.H[1]
            
            ratio = total_decay < 20.0 ? safesinh(total_decay - decay) / safesinh(total_decay) : exp(-decay)
            if m1 == 0.0 ratio = -zt / H_tot end
            
            w_spec[k, l, i] += m.qtmp[k, l, 1] * ratio
        end
    end
    
    # -------------------------------------------------------------------------
    # 2. Build Spectra components and transform
    # -------------------------------------------------------------------------
    for (i, zt) in enumerate(diag.z_targets)
        layer = zt >= z_sheets[2] ? 1 : (zt >= z_sheets[3] ? 2 : 3)
        
        # --- A. 1D Co-Spectra Fluxes ---
        for l in 1:nl, k in 1:nk
            kh2 = m.kh[k, l, 1]^2
            psi_z, dpsi_dz = get_psi_z(m, m.p, zt, layer, k, l)
            
            # Pack spectra into scratch buffers
            m.Axp[k, l, 1] =  1im * m.k[k, 1, 1] * psi_z  # v_spec
            m.Ayp[k, l, 1] = -kh2 * psi_z                 # zeta_spec
            m.Bxp[k, l, 1] =  m.f * dpsi_dz               # b_spec
            m.Byp[k, l, 1] =  w_spec[k, l, i]             # w_spec
        end
        
        if m.nz > 1
            m.Axp[:, :, 2:end] .= 0.0
            m.Ayp[:, :, 2:end] .= 0.0
            m.Bxp[:, :, 2:end] .= 0.0
            m.Byp[:, :, 2:end] .= 0.0
        end
        
        # Transform back to 2D physical space (x, y)
        mul!(m.u_phys, m.plan_i, m.Axp); v_phys = m.u_phys[:, :, 1]
        mul!(m.v_phys, m.plan_i, m.Ayp); zeta_phys = m.v_phys[:, :, 1]
        mul!(m.Ax_phys, m.plan_i, m.Bxp); b_phys = m.Ax_phys[:, :, 1]
        mul!(m.Ay_phys, m.plan_i, m.Byp); w_phys = m.Ay_phys[:, :, 1]
        
        # Grab Tracer Concentration & transform
        for l in 1:nl, k in 1:nk
            m.qtmp[k, l, 1] = diag.tracer.c[k, l, layer]
        end
        if m.nz > 1; m.qtmp[:, :, 2:end] .= 0.0; end
        mul!(m.Bx_phys, m.plan_i, m.qtmp); c_phys = m.Bx_phys[:, :, 1]
        
        # Transform to 1D spectral space along the x-axis -> (k, y)
        v_ky = diag.plan_rfft_x * v_phys
        zeta_ky = diag.plan_rfft_x * zeta_phys
        b_ky = diag.plan_rfft_x * b_phys
        w_ky = diag.plan_rfft_x * w_phys
        c_ky = diag.plan_rfft_x * c_phys
        
        # Compute 1D co-spectra (zonal mean fluxes) at each latitude y
        norm_factor = 1.0 / (n_phys^2)
        for y in 1:n_phys
            for k in 1:nk
                factor = (k == 1 || k == nk) ? 1.0 : 2.0
                
                diag.v_zeta_flux[k, y, i] += factor * real(conj(v_ky[k, y]) * zeta_ky[k, y]) * norm_factor
                diag.v_b_flux[k, y, i]    += factor * real(conj(v_ky[k, y]) * b_ky[k, y]) * norm_factor
                diag.w_b_flux[k, y, i]    += factor * real(conj(w_ky[k, y]) * b_ky[k, y]) * norm_factor
                diag.v_c_flux[k, y, i]    += factor * real(conj(v_ky[k, y]) * c_ky[k, y]) * norm_factor
            end
        end

        # --- B. Zonal-Mean Time-Mean Gradients ---
        # Isolate the k=0 (zonal wavenumber zero) mode to compute the exact zonal mean
        fill!(m.Axp, 0.0); fill!(m.Ayp, 0.0); fill!(m.Bxp, 0.0); fill!(m.Byp, 0.0) # <-- NEW: Zero Byp
        
        for l in 1:nl
            # 1 corresponds to k_x = 0
            psi_z, dpsi_dz = get_psi_z(m, m.p, zt, layer, 1, l)
            il = 1im * m.l[1, l, 1]
            
            m.Axp[1, l, 1] = il * (-m.kh[1, l, 1]^2 * psi_z)  # dzeta_dy
            m.Ayp[1, l, 1] = il * (m.f * dpsi_dz)             # db_dy
            m.Bxp[1, l, 1] = il * m.q[1, l, layer]            # dq_dy
            m.Byp[1, l, 1] = il * diag.tracer.c[1, l, layer]  # <-- NEW: dc_dy (perturbation gradient)
        end
        
        mul!(m.u_phys, m.plan_i, m.Axp)
        mul!(m.v_phys, m.plan_i, m.Ayp)
        mul!(m.Ax_phys, m.plan_i, m.Bxp)
        mul!(m.Ay_phys, m.plan_i, m.Byp) # <-- NEW
        
        # Extract the 1D physical y-profile (x=1 is identical for all x when k=0)
        @. diag.dzeta_dy[:, i] += m.u_phys[1, :, 1]
        @. diag.db_dy[:, i]    += m.v_phys[1, :, 1]
        @. diag.dq_dy[:, i]    += m.Ax_phys[1, :, 1]
        @. diag.dc_dy[:, i]    += m.Ay_phys[1, :, 1] # <-- NEW
    end
    
    diag.n_samples += 1

    return nothing
end

function get_running_means(diag::EddyFluxTracker)
    if diag.n_samples == 0 return nothing end
    return Dict(
        "samples" => diag.n_samples,
        "v_zeta_flux" => diag.v_zeta_flux ./ diag.n_samples,
        "v_b_flux" => diag.v_b_flux ./ diag.n_samples,
        "w_b_flux" => diag.w_b_flux ./ diag.n_samples,
        "v_c_flux" => diag.v_c_flux ./ diag.n_samples, 
        "dq_dy" => diag.dq_dy ./ diag.n_samples,
        "db_dy" => diag.db_dy ./ diag.n_samples,
        "dzeta_dy" => diag.dzeta_dy ./ diag.n_samples,
        "dc_dy" => diag.dc_dy ./ diag.n_samples, # <-- NEW
        "z_targets" => diag.z_targets
    )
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



# =============================================================================
# Zonal Flow Hovmöller Tracker
# =============================================================================
mutable struct ZonalFlowTracker <: BaseDiagnostic
    frequency::Float64
    t_history::Vector{Float64}
    u_zm_history::Vector{Matrix{Float64}} # Stores an (Ny, Nz) matrix per time step
end

ZonalFlowTracker(freq) = ZonalFlowTracker(freq, Float64[], Matrix{Float64}[])

function compute!(diag::ZonalFlowTracker, m::QGModel)
    if should_update(diag.frequency, m.clock, m.dt)
        # Ensure the streamfunction (p) is synced with the current PV (q)
        invert_pv!(m, m.q)

        # Calculate u in spectral space using a scratch buffer (Axp)
        # to prevent overwriting live state data during the FFT
        @. m.Axp = -1im * m.l * m.p
        mul!(m.u_phys, m.plan_i, m.Axp)

        # Average along the zonal (x) direction (Dimension 1)
        # Drop the singleton dimension to yield a 2D array: (Ny, Nz)
        u_zm = dropdims(sum(m.u_phys, dims=1) ./ m.n, dims=1)

        push!(diag.t_history, m.clock)
        push!(diag.u_zm_history, u_zm)
    end
end


# =============================================================================
# Phase Speed Tracker (Energy-Weighted Cross-Spectral Method)
# =============================================================================
mutable struct PhaseSpeedTracker{P} <: BaseDiagnostic
    frequency::Float64
    start_time::Float64
    n_samples::Int
    z_targets::Vector{Float64}

    # Storage for the previous timestep to calculate the time derivative
    psi_ky_prev::Array{ComplexF64, 3}

    # Running sums for the cross-spectrum
    cross_spectrum::Array{ComplexF64, 3}
    power_spectrum::Array{Float64, 3}

    last_time::Float64
    mean_dt::Float64

    plan_rfft_x::P
end

function PhaseSpeedTracker(freq::Float64, z_targets::Vector{Float64}, n::Int; start_time::Float64=0.0)
    nk = div(n, 2) + 1
    M = length(z_targets)

    psi_ky_prev = zeros(ComplexF64, nk, n, M)
    cross_spectrum = zeros(ComplexF64, nk, n, M)
    power_spectrum = zeros(Float64, nk, n, M)

    dummy_phys = zeros(Float64, n, n)
    plan_rfft_x = plan_rfft(dummy_phys, 1, flags=FFTW.ESTIMATE)

    return PhaseSpeedTracker(freq, start_time, 0, z_targets,
                             psi_ky_prev, cross_spectrum, power_spectrum,
                             0.0, 0.0, plan_rfft_x)
end

function compute!(diag::PhaseSpeedTracker, m::QGModel)
    if m.clock < diag.start_time return nothing end
    if !should_update(diag.frequency, m.clock, m.dt) return nothing end

    invert_pv!(m, m.q)

    nk = size(m.p, 1)
    nl = size(m.p, 2)
    n_phys = m.n
    
    # 1. Setup Z-sheets dynamically based on Nz
    z_sheets = zeros(Float64, m.nz)
    for i in 2:m.nz
        z_sheets[i] = z_sheets[i-1] - m.H[i-1]
    end

    for (i, zt) in enumerate(diag.z_targets)
        if m.nz == 4
            layer = zt >= z_sheets[2] ? 1 : (zt >= z_sheets[3] ? 2 : 3)
        elseif m.nz == 3
            layer = zt >= z_sheets[2] ? 1 : 2
        end

        # 1. Build physical streamfunction at target depth
        for l in 1:nl, k in 1:nk
            psi_z, _ = get_psi_z(m, m.p, zt, layer, k, l)
            m.Axp[k, l, 1] = psi_z
        end
        if m.nz > 1; m.Axp[:, :, 2:end] .= 0.0; end

        mul!(m.u_phys, m.plan_i, m.Axp)
        psi_phys = m.u_phys[:, :, 1]

        # 2. 1D FFT strictly along the x-axis -> (k, y)
        psi_ky = diag.plan_rfft_x * psi_phys

        # 3. Compute cross-spectrum if we have a previous sample
        if diag.n_samples > 0
            for y in 1:n_phys, k in 1:nk
                # Cross-spectrum: Ψ(t) * Ψ*(t - Δt)
                diag.cross_spectrum[k, y, i] += psi_ky[k, y] * conj(diag.psi_ky_prev[k, y, i])
                diag.power_spectrum[k, y, i] += abs2(psi_ky[k, y])
            end
        end

        # 4. Save current state for next step
        diag.psi_ky_prev[:, :, i] .= psi_ky
    end

    if diag.n_samples > 0
        diag.mean_dt += (m.clock - diag.last_time)
    end

    diag.last_time = m.clock
    diag.n_samples += 1

    return nothing
end

function get_running_means(diag::PhaseSpeedTracker, m::QGModel)
    if diag.n_samples <= 1 return nothing end

    nk, ny, M = size(diag.cross_spectrum)
    cw = zeros(Float64, nk, ny, M)

    avg_dt = diag.mean_dt / (diag.n_samples - 1)

    for i in 1:M
        for y in 1:ny
            for k in 1:nk
                k_x = m.k[k, 1, 1]
                if k_x == 0.0
                    cw[k, y, i] = 0.0
                else
                    # Phase shift Δθ = -k * c * Δt
                    # c = -Δθ / (k * Δt)
                    phase_shift = angle(diag.cross_spectrum[k, y, i])
                    cw[k, y, i] = -phase_shift / (k_x * avg_dt)
                end
            end
        end
    end

    return Dict(
        "samples" => diag.n_samples,
        "c_w" => cw,
        "power_spectrum" => diag.power_spectrum ./ (diag.n_samples - 1),
        "z_targets" => diag.z_targets,
        "avg_dt" => avg_dt
    )
end

# =============================================================================
# Effective Diffusivity Tracker (Nakamura Area-Coordinates)
# =============================================================================
mutable struct EffectiveDiffusivityTracker <: BaseDiagnostic
    frequency::Float64
    start_time::Float64
    n_samples::Int

    tracer::PassiveTracer  # Reference to the live tracer module
    L::Float64             # Domain length (assumes square domain)

    # 2D Arrays for running means: (N_y, N_layers)
    K_eff::Array{Float64, 2}
    C_eq::Array{Float64, 2}
end

function EffectiveDiffusivityTracker(freq::Float64, tracer::PassiveTracer, n::Int, nz::Int, L::Float64; start_time::Float64=0.0)
    K_eff = zeros(Float64, n, nz)
    C_eq = zeros(Float64, n, nz)

    return EffectiveDiffusivityTracker(freq, start_time, 0, tracer, L, K_eff, C_eq)
end

function compute!(diag::EffectiveDiffusivityTracker, m::QGModel)
    if m.clock < diag.start_time return nothing end
    if !should_update(diag.frequency, m.clock, m.dt) return nothing end

    nx = m.n
    ny = m.n
    dy = diag.L / ny

    # Create the background physical y-grid to add the mean gradient
    y_grid = [diag.L * (j - 1) / ny for i in 1:nx, j in 1:ny]

    for z in 1:m.nz
        # 1. Compute exact spectral gradients of the perturbation
        @. m.Axp[:, :, 1] = 1im * m.k[:, :, 1] * diag.tracer.c[:, :, z]
        @. m.Ayp[:, :, 1] = 1im * m.l[:, :, 1] * diag.tracer.c[:, :, z]

        # Transform perturbation gradients to physical space
        mul!(m.Ax_phys, m.plan_i, m.Axp) # ∂c'/∂x
        mul!(m.Ay_phys, m.plan_i, m.Ayp) # ∂c'/∂y

        # Transform perturbation concentration to physical space
        @. m.Axp[:, :, 1] = diag.tracer.c[:, :, z]
        mul!(m.u_phys, m.plan_i, m.Axp)
        c_phys = m.u_phys[:, :, 1]

        # 2. Add the background gradient to get TOTAL tracer fields
        # Total C = c' + Γ * y
        C_tot = c_phys .+ (diag.tracer.Γ .* y_grid)

        # |∇C|² = (∂c'/∂x)² + (∂c'/∂y + Γ)²
        grad_C_sq = m.Ax_phys[:, :, 1].^2 .+ (m.Ay_phys[:, :, 1] .+ diag.tracer.Γ).^2

        # 3. Flatten and Sort (Map to Equivalent Latitude)
        C_flat = vec(C_tot)
        g_flat = vec(grad_C_sq)

        sort_idx = sortperm(C_flat)
        C_sorted = C_flat[sort_idx]
        g_sorted = g_flat[sort_idx]

        # 4. Bin into Ny Equivalent Latitude Bands
        C_eq_step = zeros(ny)
        g_eq_step = zeros(ny)
        pts_per_bin = nx

        for j in 1:ny
            start_idx = (j - 1) * pts_per_bin + 1
            end_idx = j * pts_per_bin

            C_eq_step[j] = sum(C_sorted[start_idx:end_idx]) / pts_per_bin
            g_eq_step[j] = sum(g_sorted[start_idx:end_idx]) / pts_per_bin
        end

        # 5. Calculate Equivalent Gradient (∂C / ∂Ye)
        dC_dYe = zeros(ny)

        for j in 2:(ny-1)
            dC_dYe[j] = (C_eq_step[j+1] - C_eq_step[j-1]) / (2.0 * dy)
        end
        dC_dYe[1] = (C_eq_step[2] - C_eq_step[1]) / dy
        dC_dYe[ny] = (C_eq_step[ny] - C_eq_step[ny-1]) / dy

        # 6. Compute K_eff and add to running sum
        for j in 1:ny
            if abs(dC_dYe[j]) > 1e-10
                diag.K_eff[j, z] += diag.tracer.κ * g_eq_step[j] / (dC_dYe[j]^2)
            else
                diag.K_eff[j, z] += diag.tracer.κ
            end
            diag.C_eq[j, z] += C_eq_step[j]
        end
    end

    diag.n_samples += 1
    return nothing
end

function get_running_means(diag::EffectiveDiffusivityTracker)
    if diag.n_samples == 0 return nothing end
    return Dict(
        "samples" => diag.n_samples,
        "K_eff" => diag.K_eff ./ diag.n_samples,
        "C_eq" => diag.C_eq ./ diag.n_samples,
        "kappa_bg" => diag.tracer.κ
    )
end

# =============================================================================
# Automated Diagnostic Saving
# =============================================================================
using JLD2

# Fallback: Does nothing for diagnostics that don't explicitly need saving
# (e.g., SnapshotPlotter, StateSaver)
save_diagnostic!(diag::BaseDiagnostic, save_dir::String) = nothing

# CoreStatsTracker Saver
function save_diagnostic!(diag::CoreStatsTracker, save_dir::String)
    tracker_file = joinpath(save_dir, "core_stats.jld2")
    t_hist = diag.t_history
    eke_hist = hcat(diag.eke_history...)'
    
    @save tracker_file time_hist=t_hist eke=eke_hist
    println("Saved CoreStatsTracker to: ", tracker_file)
end

# ZonalFlowTracker Saver
function save_diagnostic!(diag::ZonalFlowTracker, save_dir::String)
    hov_file = joinpath(save_dir, "hovmoller.jld2")
    t_hov = diag.t_history
    u_zm_arr = cat(diag.u_zm_history..., dims=3) 
    
    @save hov_file time_Hov=t_hov u_zm=u_zm_arr
    println("Saved ZonalFlowTracker to: ", hov_file)
end

# UnifiedQGBudgets Saver
function save_diagnostic!(diag::UnifiedQGBudgets, save_dir::String)
    final_budgets = get_running_means(diag)
    if !isnothing(final_budgets)
        budget_file = joinpath(save_dir, "unified_running_means.jld2")
        z_targs = diag.z_targets
        
        @save budget_file final_budgets=final_budgets z_targets=z_targs
        println("Saved UnifiedQGBudgets to: ", budget_file)
    end
end

# EddyFluxTracker Saver
function save_diagnostic!(diag::EddyFluxTracker, save_dir::String)
    final_eddy_fluxes = get_running_means(diag)
    if !isnothing(final_eddy_fluxes)
        eddy_file = joinpath(save_dir, "eddy_fluxes.jld2")
        
        @save eddy_file final_eddy_fluxes=final_eddy_fluxes
        println("Saved EddyFluxTracker to: ", eddy_file)
    end
end


# PhaseSpeedTracker Saver
function save_diagnostic!(diag::PhaseSpeedTracker, save_dir::String)
    # Note: We need access to the model grid to extract wavenumbers (m.k)
    # We assume 'model' is in the global scope of your run script.
    final_speeds = get_running_means(diag, model)
    if !isnothing(final_speeds)
        speed_file = joinpath(save_dir, "phase_speeds.jld2")
        @save speed_file final_speeds=final_speeds
        println("Saved PhaseSpeedTracker to: ", speed_file)
    end
end


# EffectiveDiffusivityTracker Saver
function save_diagnostic!(diag::EffectiveDiffusivityTracker, save_dir::String)
    final_keff = get_running_means(diag)
    if !isnothing(final_keff)
        keff_file = joinpath(save_dir, "effective_diffusivity.jld2")
        @save keff_file final_keff=final_keff
        println("Saved EffectiveDiffusivityTracker to: ", keff_file)
    end
end











