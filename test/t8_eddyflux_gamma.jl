using FFTW, LinearAlgebra, Printf, Random
src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir * "diagnostics.jl")
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-66s %.2e\n", ok ? "PASS" : "FAIL", name, err))

function setup(nz, n; Γ=1e-5, H=[800.,1200.,2000.], N=[2e-3,3e-3,4e-3], Sx=[1e-4,8e-5,5e-5], seed=11)
    nzl = nz-1
    m = FSS_Model(nz, n, 2.0e6, 600.0, 1e-4, N[1:nzl], H[1:nzl], Sx[1:nzl], zeros(nzl), 0.0, 0.0)
    m.nu = 1e34; m.diffexp = 8.0; set_hypodiff!(m, range(0, 3e-12, length=nz) |> collect); init_drag!(m; r_bottom=1e-7)
    Random.seed!(seed); initq!(m, 2e-7 .* randn(n, n, nz))
    tr = init_tracer(m; κ=10.0, Γ=Γ)
    c0 = zeros(n,n,nz); for k in 1:nz; c0[:,:,k] .= reshape(sin.(2π .* (0:n-1) ./ n), 1, n) .* 1e-3; end
    initc!(tr, m, c0)
    for s in 1:15; timestep!(m, tr); end
    return m, tr
end

for (nz, zt) in ((4, [-400.0, -1500.0, -3000.0]), (3, [-400.0, -1500.0]))
    println("\n--- nz = $nz ---")
    n = 32; m, tr = setup(nz, n)
    nk = div(n,2)+1
    eddy = EddyFluxTracker(600.0, zt, n, tr)       # freq = dt  -> due every step
    bud  = UnifiedQGBudgets(600.0, zt, n)
    compute!(eddy, m); compute!(bud, m)
    @printf("   EddyFluxTracker ran: %d sample, all finite = %s\n", eddy.n_samples, all(isfinite, eddy.v_b_flux) && all(isfinite, eddy.w_b_flux))
    invert_pv!(m, m.q)
    fac = [(k == 1 || k == nk) ? 1.0 : 2.0 for k in 1:nk]
    for (i, zti) in enumerate(zt)
        layer = layer_of_depth(vcat(0.0, -cumsum(m.H[1:m.nz-1])), zti)
        ψ = zeros(ComplexF64, nk, n); dψ = zeros(ComplexF64, nk, n)
        for l in 1:n, k in 1:nk
            ψ[k,l], dψ[k,l] = get_psi_z(m, m.p, zti, layer, k, l)
        end
        kx = m.k[:,1,1]; kh2 = m.kh[:,:,1].^2
        zs = vcat(0.0, -cumsum(m.H[1:m.nz-1])); frac = (zs[layer] - zti) / m.H[layer]; rt, rb = 1 - frac, frac   # linear weights
        v̂ = 1im .* kx .* ψ; b̂ = m.f .* dψ; ζ̂ = -kh2 .* ψ; ĉ = rt .* tr.c[:,:,layer] .+ rb .* tr.c[:,:,layer+1]
        spec(A, B) = sum(fac .* real.(conj.(A) .* B)) / n^4        # domain mean via Parseval (rfft half-spectrum)
        sc(A, B) = sqrt(sum(fac .* abs2.(A)) * sum(fac .* abs2.(B))) / n^4   # natural scale (Cauchy-Schwarz bound)
        yk(F) = sum(F[:, :, i]) / n                                  # mean over y of sum over k of the co-spectrum
        scale = maximum(abs, eddy.v_b_flux[:,:,i]) * n
        chk("z=$zti  <v b>  co-spectrum == spectral Parseval sum", abs(yk(eddy.v_b_flux) - spec(v̂, b̂)), 1e-10*sc(v̂,b̂))
        chk("z=$zti  <v ζ>  co-spectrum == spectral Parseval sum", abs(yk(eddy.v_zeta_flux) - spec(v̂, ζ̂)), 1e-10*sc(v̂,ζ̂))
        chk("z=$zti  <v c>  (c interpolated to z) == spectral Parseval sum", abs(yk(eddy.v_c_flux) - spec(v̂, ĉ)), 1e-10*sc(v̂,ĉ))
        # w b: independent path = the budget's spectral APE_w_conv (= -Re(conj(w) b)) summed over (k,l)
        wb_budget = -sum(fac .* bud.APE_w_conv[:,:,i]) / n^4
        chk("z=$zti  <w b>  EddyFlux == -(APE_w_conv sum) from UnifiedQGBudgets", abs(yk(eddy.w_b_flux) - wb_budget), 1e-10*abs(wb_budget) + 1e-300)
        # mean gradients from the x-mean physical fields
        l = m.l[1,:,1]
        dy_spec(g) = real(ifft(1im .* l .* fft(g)))
        qph = m.plan_i * copy(m.q); qxm = vec(sum(rt .* qph[:,:,layer] .+ rb .* qph[:,:,layer+1], dims=1)) ./ n
        cph = m.plan_i * copy(tr.c); cxm = vec(sum(rt .* cph[:,:,layer] .+ rb .* cph[:,:,layer+1], dims=1)) ./ n
        chk("z=$zti  dq/dy (zonal mean) == spectral derivative of x-mean q", maximum(abs.(eddy.dq_dy[:,i] .- dy_spec(qxm))), 1e-9*maximum(abs, eddy.dq_dy[:,i]) + 1e-30)
        chk("z=$zti  dc/dy (zonal mean) == spectral derivative of x-mean c", maximum(abs.(eddy.dc_dy[:,i] .- dy_spec(cxm))), 1e-9*maximum(abs, eddy.dc_dy[:,i]) + 1e-30)
    end
end

# ---------------- EffectiveDiffusivity with non-uniform Γ(y) ----------------
println("\n--- EffectiveDiffusivityTracker with Γ(y) ---")
n = 32; L = 2.0e6
Γy = 1e-5 .* (1 .+ 0.3 .* sin.(2π .* (0:n-1) ./ n))
m, tr = setup(4, n; Γ=Γy)
fill!(tr.c, 0)                                             # no perturbation: C = background only
keff = EffectiveDiffusivityTracker(600.0, tr, n, 4, L)
compute!(keff, m)
Ke = keff.K_eff[:, 1]
@printf("   K_eff/kappa (c'=0), interior points: min %.4f  max %.4f\n", minimum(Ke[2:end-1])/tr.κ, maximum(Ke[2:end-1])/tr.κ)
chk("c'=0: K_eff == kappa in the interior (non-uniform Γ(y))", maximum(abs.(Ke[2:end-1] ./ tr.κ .- 1)), 0.02)
Ceq = keff.C_eq[:, 1]; dy = L/n
C0 = dy .* (cumsum(Γy) .- 0.5 .* (Γy .+ Γy[1]))
chk("c'=0: equivalent-latitude tracer == ∫Γ dy", maximum(abs.(Ceq .- C0)), 1e-12*maximum(abs, C0))

# uniform Γ must be unchanged from the old Γ*y construction
m2, tr2 = setup(4, n; Γ=1e-5); fill!(tr2.c, 0)
k2 = EffectiveDiffusivityTracker(600.0, tr2, n, 4, L); compute!(k2, m2)
chk("uniform Γ: C_eq == Γ*y (old construction)", maximum(abs.(k2.C_eq[:,1] .- 1e-5 .* L .* (0:n-1) ./ n)), 1e-12*1e-5*L)
println(pass[] ? "ALL PASS" : "SOME FAILED")
