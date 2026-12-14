using FFTW, LinearAlgebra, Printf, Random, KrylovKit
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-62s %.2e\n", ok ? "PASS" : "FAIL", name, err))
hausdorff(A,B) = (d = abs.(A .- transpose(B)); max(maximum(minimum(d,dims=2)), maximum(minimum(d,dims=1))))

# ---------- Part A: standalone, no QGModel, no core.jl ----------
module Standalone
    using LinearAlgebra, FFTW
    include(joinpath(@__DIR__, "..", "src", "linear_stability.jl"))
end
SA = Standalone
f, a, ny, nz = 1e-4, 2.0e6, 32, 4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
u_bg = [0.276, 0.196, 0.10, 0.0]; qy = [2.5e-7, -1.6e-7, -5.8e-8, -3.1e-8]
p = SA.StabParams(f, N, H, u_bg, zeros(nz), zeros(nz), qy, a, ny, nz)
println("Part A: linear_stability.jl loaded standalone (no QGModel, no GPU)")

# sheet_L: threshold continuity and agreement with the naive formula
for kh in (1e-6, 1e-5, 1e-4)
    L = SA.sheet_L(p, kh); mu = N.*kh.*H./f
    naive_a = f*kh./(N.*tanh.(mu)); naive_b = f*kh./(N.*sinh.(mu))
    all(mu .< 30) && chk("sheet_L == naive formula (kh=$kh)", abs(L[1,1] + naive_a[1]) / naive_a[1] + abs(L[1,2]-naive_b[1])/naive_b[1], 1e-12)
end
let c = f*1e-3/N[1]; muL = 30.0; kh1 = muL*f/(N[1]*H[1])
    a1, b1 = SA._sheet_coefs(f, N[1], H[1], kh1*(1-1e-9)); a2, b2 = SA._sheet_coefs(f, N[1], H[1], kh1*(1+1e-9))
    chk("sheet_L continuous across the mu=30 branch switch", max(abs(a1-a2)/a1, abs(b1-b2)/b1), 1e-7)
end
chk("sheet_L finite for huge kh (no sinh overflow)", all(isfinite, SA.sheet_L(p, 1e-1)) ? 0.0 : 1.0, 0.0)
chk("sheet_L Float32 finite", all(isfinite, SA.sheet_L(1f-4, Float32.(N), Float32.(H), 5f-3, nz)) ? 0.0 : 1.0, 0.0)

k = 3 * 2π / a
# uniform background: global == union of local
bg0 = SA.prescribed_only(p)
res0 = SA.linstab_global(p, bg0, [k]; n_modes = ny*nz, verbose=false)
vals_g = [m.omega for m in res0.modes[1]]
l = SA.ywavenumbers(p)
w_loc, _ = SA.linstab_local(p, p.u_bg, p.qy, [k], l)
chk("uniform: global spectrum == union of local spectra", hausdorff(vals_g, vec(w_loc)), 1e-9*maximum(abs, vals_g))
chk("all ny*nz modes returned when n_modes is large", abs(length(res0.modes[1]) - ny*nz), 0)

# local_y consistency with local
Ub = repeat(reshape(p.u_bg,1,:), ny, 1); Qb = repeat(reshape(p.qy,1,:), ny, 1)
ly = SA.linstab_local_y(p, Ub, Qb, [k]; l_vec=[0.0, 2π/a])
wl, _ = SA.linstab_local(p, p.u_bg, p.qy, [k], [0.0, 2π/a])
chk("linstab_local_y == linstab_local (uniform)", abs(ly.sigma[1,2,5] - maximum(imag.(wl[2,1,:]))), 1e-15)
@printf("   prescribed-only max local growth over k: %.3e 1/s\n", maximum(SA.linstab_local_y(p, Ub, Qb, 2π/a .* (1:20); l_vec=[0.0]).sigma))

# zonal assertion
pbad = SA.StabParams(f, N, H, u_bg, fill(0.01,nz), zeros(nz), qy, a, ny, nz)
chk("check_zonal_background rejects v_bg != 0", (try SA.check_zonal_background(pbad); 1.0 catch; 0.0 end), 0.0)

# background_from_q round trip
Random.seed!(2); ys = SA.ygrid(p)
qbar = zeros(ny,nz); for z in 1:nz; qbar[:,z] = 1e-6*(randn()*cos.(2π*ys/a*2 .+ rand()) .+ 0.6*randn()*cos.(2π*ys/a*5)); end
bg = SA.background_from_q(p, qbar)
qh = fft(qbar,1); psih = fft(bg.psi,1)
errL = maximum(maximum(abs.(SA.sheet_L(p, abs(l[j])) * psih[j,:] - qh[j,:])) for j in 2:ny)
chk("L psi_hat == q_hat (equilibrated background)", errL, 1e-9*maximum(abs, qh))
Udyn = bg.U .- reshape(p.u_bg,1,:)
chk("U_dyn == -dpsi/dy", maximum(abs.(Udyn .+ real(ifft(1im .* l .* fft(bg.psi,1), 1)))), 1e-12*maximum(abs, Udyn))
chk("Q == qy + dq/dy", maximum(abs.((bg.Q .- reshape(p.qy,1,:)) .- real(ifft(1im .* l .* qh, 1)))), 1e-12*maximum(abs, bg.Q))
chk("prescribed_only has zero jets", maximum(abs.(bg0.U .- reshape(p.u_bg,1,:))), 0.0)

# dense operator vs the ORIGINAL three-product construction (psi-space), on a y-dependent background
function old_operator(p, U, Q, k)
    ny, nz = p.ny, p.nz; l = SA.ywavenumbers(p)
    F = fft(Matrix{ComplexF64}(I, ny, ny), 1); Fi = ifft(Matrix{ComplexF64}(I, ny, ny), 1)
    Fb = kron(Matrix{ComplexF64}(I,nz,nz), F); Fib = kron(Matrix{ComplexF64}(I,nz,nz), Fi)
    Uop = Fb*Diagonal(ComplexF64.(vec(U)))*Fib; Qop = Fb*Diagonal(ComplexF64.(vec(Q)))*Fib
    L = zeros(ComplexF64, ny*nz, ny*nz); Li = zeros(ComplexF64, ny*nz, ny*nz)
    for j in 1:ny
        Lj = SA.sheet_L(p, sqrt(k^2 + l[j]^2)); Lij = inv(Lj)
        for z1 in 1:nz, z2 in 1:nz
            L[(z1-1)*ny+j,(z2-1)*ny+j] = Lj[z1,z2]; Li[(z1-1)*ny+j,(z2-1)*ny+j] = Lij[z1,z2]
        end
    end
    k .* (Li*Uop*L) .+ k .* (Li*Qop)
end
Mold = old_operator(p, bg.U, bg.Q, k)
resN = SA.linstab_global(p, bg, [k]; n_modes = ny*nz, verbose=false)
vN = [m.omega for m in resN.modes[1]]; vO = eigvals(Mold)
chk("new global spectrum == original 3-product spectrum", hausdorff(vN, vO), 1e-7*maximum(abs, vO))
chk("max growth rate identical", abs(maximum(imag.(vN)) - maximum(imag.(vO))), 1e-9*maximum(abs, vO))

# top-n selection, ordering, mode fields
resT = SA.linstab_global(p, bg, [k]; n_modes = 5, verbose=false)
ms = resT.modes[1]
nuns = count(m -> m.growth > resT.neutral_tol[1], resN.modes[1])
chk("returns max(n_modes, n_growing) modes", abs(length(ms) - max(5, nuns)), 0)
chk("modes sorted by growth (descending)", issorted([m.growth for m in ms], rev=true) ? 0.0 : 1.0, 0.0)
m1 = ms[1]
chk("c == omega / k", abs(m1.c - m1.omega/k), 1e-18)
chk("EKE normalised: y-mean of sum over z is 1", abs(sum(m1.eke)/ny - 1), 1e-12)
chk("centroid inside [0, a)", (0 <= m1.y_centroid < a) ? 0.0 : 1.0, 0.0)
chk("psi/q/eke shapes (ny, nz)", (size(m1.psi) == (ny,nz) && size(m1.q) == (ny,nz) && size(m1.eke) == (ny,nz)) ? 0.0 : 1.0, 0.0)
chk("eigenfunction satisfies the eigenproblem (q-space residual)", begin
        qh1 = vec(fft(m1.q,1))
        # undo the mode normalisation: operator is linear, so residual of the normalised vector
        Mnew = SA._global_operator(p, k, [SA._spectral_circulant(bg.U[:,z]) for z in 1:nz], [SA._spectral_circulant(bg.Q[:,z]) for z in 1:nz], SA._linv_stack(p,k))
        norm(Mnew*qh1 - m1.omega*qh1)/norm(qh1) end, 1e-9*maximum(abs, vN))
@printf("   top mode: growth=%.3e 1/s  c=%.3f%+.3fim m/s  centroid/a=%.2f  width/a=%.2f  neutral=%s\n",
        m1.growth, real(m1.c), imag(m1.c), m1.y_centroid/a, m1.y_width/a, m1.neutral)
nneut = count(m -> m.neutral, resN.modes[1]); @printf("   %d of %d modes flagged neutral (tol %.2e)\n", nneut, length(resN.modes[1]), resN.neutral_tol[1])

# Krylov vs dense
Base.include(SA, joinpath(@__DIR__, "..", "src", "linear_stability_krylov.jl"))
resK = SA.linstab_global(p, bg, [k]; n_modes = 4, method=:krylov, verbose=false, krylovdim=60)
gd = sort([m.growth for m in resN.modes[1]], rev=true)[1:3]; gk = sort([m.growth for m in resK.modes[1]], rev=true)[1:3]
chk("Krylov top-3 growth rates == dense", maximum(abs.(gd .- gk)), 1e-7*maximum(abs.(gd)))
chk("matrix-free apply == dense M x", begin
        Linv = SA._linv_stack(p,k); x = randn(ComplexF64, ny*nz)
        Mm = SA._global_operator(p, k, [SA._spectral_circulant(bg.U[:,z]) for z in 1:nz], [SA._spectral_circulant(bg.Q[:,z]) for z in 1:nz], Linv)
        maximum(abs.(SA._make_apply(p,k,bg,Linv)(x) .- Mm*x))/maximum(abs.(Mm*x)) end, 1e-12)

# vertical reconstruction
zs = SA.sheet_depths(p)
chk("reconstruct_psi at z=0 == top sheet", maximum(abs.(SA.reconstruct_psi(p, m1, 0.0) .- m1.psi[:,1])), 1e-12*maximum(abs, m1.psi))
chk("reconstruct_psi at a sheet depth == sheet value", maximum(abs.(SA.reconstruct_psi(p, m1, zs[3]) .- m1.psi[:,3])), 1e-10*maximum(abs, m1.psi))
chk("reconstruct_psi at bottom sheet == bottom value", maximum(abs.(SA.reconstruct_psi(p, m1, zs[4]) .- m1.psi[:,4])), 1e-10*maximum(abs, m1.psi))
chk("background_U_at_z at sheets == bg.U", maximum(abs.(SA.background_U_at_z(p, bg, zs[2]) .- bg.U[:,2])), 1e-12*maximum(abs, bg.U))
chk("background_U_at_z midlayer is between sheets (prescribed)", begin
        Um = SA.background_U_at_z(p, bg0, (zs[1]+zs[2])/2); abs(Um[1] - (u_bg[1]+u_bg[2])/2) end, 1e-12)
d = SA.linstab_to_dict(resT); chk("linstab_to_dict has psi array (ny,nz,nmodes)", size(d["k1_psi"]) == (ny,nz,length(ms)) ? 0.0 : 1.0, 0.0)
chk("meta stored", haskey(resT.meta,"ny") ? 0.0 : 1.0, 0.0)
r2 = SA.linstab_global(p, bg, [k]; n_modes=2, verbose=false, meta=Dict("config"=>"test","avg_window"=>(1.0,2.0)))
chk("user meta (config, window) stored", (r2.meta["config"]=="test" && r2.meta["avg_window"]==(1.0,2.0)) ? 0.0 : 1.0, 0.0)
chk("old linstab_meridional fails loudly", (try SA.linstab_meridional(1,2,3); 1.0 catch; 0.0 end), 0.0)

# ---------- Part B: with core.jl and the ORIGINAL linstab ----------
println("\nPart B: against the original linstab on a real model")
module Orig
    using FFTW, LinearAlgebra, Printf
    src_dir = joinpath(@__DIR__, "fixtures", "original") * "/"
    include(joinpath(@__DIR__, "fixtures", "original", "core.jl"))
    include(joinpath(@__DIR__, "fixtures", "original", "linear_stability.jl"))
end
src_dir = joinpath(@__DIR__, "..", "src") * "/"
include(src_dir*"core.jl")
Sx = [1e-4, 8e-5, 5e-5]
mo = Orig.FSS_Model(nz, 32, a, 600.0, f, N, H, Sx, zeros(3), 0.0, 0.0)
mn = FSS_Model(nz, 32, a, 600.0, f, N, H, Sx, zeros(3), 0.0, 0.0)
kv = collect(2π/a .* (1:6)); lv = collect(2π/a .* (-2:2))
wo, vo = Orig.linstab(mo, kv, Float64.(lv)); wn, vn = linstab(mn, kv, Float64.(lv))
nl_, nk_ = size(wo, 1), size(wo, 2)
errs = [hausdorff(wo[j,i,:], wn[j,i,:]) for j in 1:nl_, i in 1:nk_]
chk("linstab wrapper == original linstab (eigenvalue sets, every k,l)", maximum(errs), 1e-12*maximum(abs, wo))
# eigenvectors: compare the leading mode wherever it is genuinely growing (neutral ties have arbitrary order)
verr = 0.0; nvec = 0
for j in 1:nl_, i in 1:nk_
    if imag(wo[j,i,1]) > 1e-10 && imag(wo[j,i,1]) - imag(wo[j,i,2]) > 1e-10
        global verr = max(verr, maximum(abs.(abs.(vo[j,i,:,1]) .- abs.(vn[j,i,:,1])))); global nvec += 1
    end
end
println("   compared leading eigenvectors at ", nvec, " (k,l) points")
chk("linstab wrapper == original linstab (leading eigenvectors)", nvec > 0 ? verr : 1.0, 1e-8)
pm = StabParams(mn)
chk("StabParams(m) copies model parameters", maximum(abs.(pm.qy .- mn.qy)) + maximum(abs.(pm.u_bg .- mn.u)), 0.0)
println(pass[] ? "ALL PASS" : "SOME FAILED")
