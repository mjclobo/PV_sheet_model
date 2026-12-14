using FFTW, LinearAlgebra, Printf, Random
src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir * "diagnostics.jl")
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-70s %.2e\n", ok ? "PASS" : "FAIL", name, err))

nz, n = 4, 32; a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]; Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
mk(sx, sy) = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, sx, sy)

# ---------- topography is a model property ----------
m = mk(1e-3, 5e-4)
chk("model stores sx", abs(m.sx - 1e-3), 0.0); chk("model stores sy", abs(m.sy - 5e-4), 0.0)
m0 = mk(0.0, 0.0)
chk("qx[nz] contains f*sx", abs((m.qx[nz] - m0.qx[nz]) - f*1e-3), 1e-18)
chk("qy[nz] contains f*sy", abs((m.qy[nz] - m0.qy[nz]) - f*5e-4), 1e-18)

# ---------- WKB topographic w: exact check at the bottom ----------
# At z = -H_total the interior (Green's function) part vanishes, so w must equal u_b*sx + v_b*sy.
Random.seed!(4); initq!(m, 2e-7 .* randn(n, n, nz)); for s in 1:10; timestep!(m); end
invert_pv!(m, m.q)
Htot = sum(H); nk = div(n,2)+1
w_spec, _, _, _ = omega_spectra(m, [-Htot], 12)
# independent reference built from fresh arrays
ψb = copy(m.p[:,:,nz])
ub = irfft(-1im .* m.l[1,:,1]' .* ψb, n, (1,2)); vb = irfft(1im .* m.k[:,1,1] .* ψb, n, (1,2))
ref = rfft(ub .* m.sx .+ vb .* m.sy, (1,2))
mask = m.kh[:,:,1] .> 0                                     # the code skips the (0,0) mode
err = maximum(abs.((w_spec[:,:,1] .- ref)[mask]))
chk("w at the bottom == FFT(u_b*sx + v_b*sy)  (topography active)", err, 1e-9*maximum(abs.(ref[mask])))
chk("topographic w is non-trivial (max|w| > 0)", maximum(abs, w_spec[:,:,1]) > 0 ? 0.0 : 1.0, 0.0)
m.sx = 0.0; m.sy = 0.0
w0, _, _, _ = omega_spectra(m, [-Htot], 12)
chk("w at the bottom == 0 when sx = sy = 0", maximum(abs.(w0)), 1e-12*maximum(abs.(ref[mask])))
# linearity in the slope at an interior depth
function wtopo(sxv, syv; zt=-1500.0)
    m.sx = sxv; m.sy = syv; omega_spectra(m, [zt], 12)[1][:,:,1]
end
wa, wb, wc = wtopo(0.0, 0.0), wtopo(1e-3, 0.0), wtopo(2e-3, 0.0)
chk("w(z) is linear in sx", maximum(abs.((wc .- wa) .- 2 .* (wb .- wa))), 1e-9*maximum(abs.(wb .- wa)))
chk("slope changes interior w", maximum(abs.(wb .- wa)) > 0 ? 0.0 : 1.0, 0.0)
m.sx = 1e-3; m.sy = 5e-4

# ---------- sheet_weights ----------
zs = vcat(0.0, -cumsum(H))
for mode in (:linear, :sinh), layer in 1:3
    r_top, r_bot = sheet_weights(m, zs, layer, zs[layer], 2e-5, mode); chk("weights at top sheet of layer $layer ($mode) are (1,0)", abs(r_top-1)+abs(r_bot), 1e-12)
    r_top, r_bot = sheet_weights(m, zs, layer, zs[layer+1], 2e-5, mode); chk("weights at bottom sheet of layer $layer ($mode) are (0,1)", abs(r_top)+abs(r_bot-1), 1e-12)
end
chk("linear weights sum to 1", sum(sheet_weights(m, zs, 2, -1500.0, 3e-5, :linear)) - 1 |> abs, 1e-14)
rt, rb = sheet_weights(m, zs, 2, -1500.0, 1e-9, :sinh); lt, lb = sheet_weights(m, zs, 2, -1500.0, 1e-9, :linear)
chk(":sinh weights -> linear as kh -> 0", abs(rt-lt)+abs(rb-lb), 1e-6)
# :sinh weights are exactly the structure get_psi_z uses for psi
let layer = 2, zt = -1500.0, k_idx = 4, l_idx = 6
    kh = m.kh[k_idx, l_idx, 1]
    pt = zeros(ComplexF64, nk, n, nz); pt[k_idx,l_idx,layer] = 1.0
    psi_top, _ = get_psi_z(m, pt, zt, layer, k_idx, l_idx)
    pb = zeros(ComplexF64, nk, n, nz); pb[k_idx,l_idx,layer+1] = 1.0
    psi_bot, _ = get_psi_z(m, pb, zt, layer, k_idx, l_idx)
    r_top, r_bot = sheet_weights(m, zs, layer, zt, kh, :sinh)
    chk(":sinh weights == get_psi_z vertical structure", abs(psi_top - r_top) + abs(psi_bot - r_bot), 1e-12)
end

# ---------- EddyFluxTracker: everything at the same depth ----------
m = mk(0.0, 0.0); m.nu = 1e34; m.diffexp = 8.0
Random.seed!(9); initq!(m, 2e-7 .* randn(n, n, nz))
tr = init_tracer(m; κ=10.0, Γ=1e-5)
c0 = zeros(n,n,nz); for k in 1:nz; c0[:,:,k] .= (k .* 1e-3) .* reshape(sin.(2π .* (0:n-1) ./ n), 1, n); end; initc!(tr, m, c0)
for s in 1:10; timestep!(m, tr); end
nk = div(n,2)+1; fac = [(k == 1 || k == nk) ? 1.0 : 2.0 for k in 1:nk]
for interp in (:linear, :sinh), zt in (-400.0, -1500.0, -3000.0)
    e = EddyFluxTracker(600.0, [zt], n, tr; sheet_interp=interp); compute!(e, m); invert_pv!(m, m.q)
    layer = layer_of_depth(zs, zt)
    ψ = zeros(ComplexF64, nk, n); dψ = similar(ψ); ĉ = zeros(ComplexF64, nk, n)
    for l in 1:n, k in 1:nk
        ψ[k,l], dψ[k,l] = get_psi_z(m, m.p, zt, layer, k, l)
        rt, rb = interp === :linear ? ((zt - zs[layer] + H[layer])/H[layer], -(zt - zs[layer])/H[layer]) : sheet_weights(m, zs, layer, zt, m.kh[k,l,1], :sinh)
        ĉ[k,l] = rt*tr.c[k,l,layer] + rb*tr.c[k,l,layer+1]
    end
    v̂ = 1im .* m.k[:,1,1] .* ψ
    spec(A,B) = sum(fac .* real.(conj.(A) .* B)) / n^4
    sc = sqrt(sum(fac .* abs2.(v̂)) * sum(fac .* abs2.(ĉ))) / n^4
    chk("EddyFlux ($interp) z=$zt: <v c> uses c at z (not at the top sheet)", abs(sum(e.v_c_flux[:,:,1])/n - spec(v̂, ĉ)), 1e-10*sc)
    ctop = tr.c[:,:,layer]
    old_val = spec(v̂, ctop)
    @printf("      (the old top-sheet value would have been %.3e vs the interpolated %.3e)\n", old_val, spec(v̂, ĉ))
end
# at a sheet depth the result is exactly the sheet value
e = EddyFluxTracker(600.0, [-800.0], n, tr); compute!(e, m); invert_pv!(m, m.q)
ψ = zeros(ComplexF64, nk, n); for l in 1:n, k in 1:nk; ψ[k,l], _ = get_psi_z(m, m.p, -800.0, 1, k, l); end
v̂ = 1im .* m.k[:,1,1] .* ψ; sc = sqrt(sum(fac .* abs2.(v̂)) * sum(fac .* abs2.(tr.c[:,:,2]))) / n^4
chk("EddyFlux at the sheet depth z=-800: <v c> uses the sheet-2 tracer", abs(sum(e.v_c_flux[:,:,1])/n - sum(fac .* real.(conj.(v̂) .* tr.c[:,:,2]))/n^4), 1e-10*sc)
println(pass[] ? "ALL PASS" : "SOME FAILED")
