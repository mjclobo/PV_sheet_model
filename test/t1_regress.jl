src_dir = joinpath(@__DIR__, "..", "src") * "/"
using FFTW, LinearAlgebra, Printf, Random
include(src_dir*"core.jl")
Random.seed!(3)
nz, n = 4, 32
a = 2.0e6; dt = 600.0; f = 1e-4
N = [2e-3, 3e-3, 4e-3]; H = [800., 1200., 2000.]
Sx = [1e-4, 8e-5, 5e-5]; Sy = zeros(3)
m = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
nk = div(n,2)+1
pass = Ref(true)
chk(name, err, tol) = (ok = err <= tol; pass[] &= ok; @printf("%s  %-52s %.2e\n", ok ? "PASS" : "FAIL", name, err))

# ---------- ORIGINAL implementations (verbatim logic from the pre-GPU code) ----------
function orig_build_L(kh, f, N, H, nz, nk, nl)
    L = zeros(ComplexF64, nk, nl, nz, nz); a_coef = zeros(nz-1); b_coef = zeros(nz-1)
    for i in 1:nk, j in 1:nl
        kh_val = kh[i, j, 1]; if kh_val == 0 continue end
        for k in 1:nz-1
            mu = N[k]*kh_val*H[k]/f
            a_coef[k] = (f*kh_val)/(N[k]*tanh(mu)); b_coef[k] = (f*kh_val)/(N[k]*sinh(mu))
        end
        L[i,j,1,1] = -a_coef[1]; L[i,j,1,2] = b_coef[1]
        for k in 2:nz-1
            L[i,j,k,k-1] = b_coef[k-1]; L[i,j,k,k] = -(a_coef[k-1]+a_coef[k]); L[i,j,k,k+1] = b_coef[k]
        end
        L[i,j,nz,nz-1] = b_coef[nz-1]; L[i,j,nz,nz] = -a_coef[nz-1]
    end
    L
end
function orig_invert_pv!(m, q_in)
    fill!(m.p, 0.0); nk = size(q_in,1); nl = size(q_in,2)
    for z2 in 1:m.nz, z1 in 1:m.nz, j in 1:nl, i in 1:nk
        if m.kh[i,j,1] > 0
            @inbounds m.p[i,j,z1] += m.L_inv[i,j,z1,z2]*q_in[i,j,z2]
        end
    end
end
function orig_diffusion(m)
    D = ones(size(m.diffusion_factor))
    for z in 1:m.nz, j in 1:size(D,2), i in 1:size(D,1)
        k2 = m.kh[i,j,1]^2
        D[i,j,z] = k2 == 0.0 ? 1.0 : exp(-m.nu*(k2^(m.diffexp/2.0))*m.dt) * exp(-m.hypodiff[z]/k2*m.dt)
    end
    D
end
# original advrhs! with the original scratch aliasing (bottom drag buffer = slice of Axp)
function orig_advrhs!(rhs_out, q_in, m; Cd=2.5e-3)
    invert_pv!(m, q_in); jacobian!(m, m.p, q_in)
    u_3d = reshape(m.u,1,1,:); v_3d = reshape(m.v,1,1,:); qx_3d = reshape(m.qx,1,1,:); qy_3d = reshape(m.qy,1,1,:)
    @. rhs_out = -m.rhs_buf - 1im*(m.k*u_3d + m.l*v_3d)*q_in - 1im*(m.k*qy_3d - m.l*qx_3d)*m.p
    bot = view(m.Axp,:,:,1); compute_quadratic_bottom_drag!(bot, m, Cd)
    @. rhs_out[:,:,m.nz] += bot
    rhs_out[1,1,:] .= 0.0+0.0im
    @. rhs_out = rhs_out*m.dealias_mask
end

# (a) shared sheet_L vs original L
Lref = orig_build_L(m.kh, f, N, H, nz, nk, n)
chk("build_L_matrix (sheet_L) == original", maximum(abs.(m.L .- Lref)), 1e-12*maximum(abs.(Lref)))

# (b) invert_pv! broadcasts vs original loops
q = randn(ComplexF64, nk, n, nz) .* m.dealias_mask; q[1,1,:] .= 0
invert_pv!(m, q); p_new = copy(m.p); orig_invert_pv!(m, q); p_old = copy(m.p)
chk("invert_pv! == original loops", maximum(abs.(p_new .- p_old)), 1e-12*maximum(abs.(p_old)))
chk("invert_pv! zero at kh = 0", maximum(abs.(p_new[1,1,:])), 0.0)

# (c) update_diffusion! vectorised vs original loops, with nu and hypodiff set
m.nu = 1e12; set_hypodiff!(m, [0.0, 1e-9, 2e-9, 3e-9]); m.diffexp = 8.0
update_diffusion!(m)
chk("update_diffusion! == original loops", maximum(abs.(m.diffusion_factor .- orig_diffusion(m))), 1e-14)
chk("diffusion_factor in (0,1] and finite", all(isfinite, m.diffusion_factor) && maximum(m.diffusion_factor) <= 1 ? 0.0 : 1.0, 0.0)
m.nu = 0.0; set_hypodiff!(m, 0.0)

# (d) advrhs!: rhs_buf scratch vs original Axp-alias scratch
qq = randn(ComplexF64, nk, n, nz) .* m.dealias_mask .* 1e-7; qq[1,1,:] .= 0
r_new = similar(qq); r_old = similar(qq)
advrhs!(r_new, qq, m); orig_advrhs!(r_old, qq, m)
chk("advrhs! (rhs_buf scratch) == original aliasing", maximum(abs.(r_new .- r_old)), 1e-12*maximum(abs.(r_old)))

# (e) initq!, timesteps stay finite; tracer coupled step
phys = 1e-7 .* randn(n, n, nz)
initq!(m, phys)
tr = init_tracer(m; κ = 10.0, Γ = 1e-5)
c0 = zeros(n,n,nz); for k in 1:nz; c0[:, :, k] .= reshape(sin.(2π .* (0:n-1) ./ n), 1, n) .* 1e-3; end
initc!(tr, m, c0)
for s in 1:50; timestep!(m, tr); end
chk("50 coupled steps finite (q)", all(isfinite, m.q) ? 0.0 : 1.0, 0.0)
chk("50 coupled steps finite (tracer)", all(isfinite, tr.c) ? 0.0 : 1.0, 0.0)
@printf("   max|q|=%.3e  max|c|=%.3e  clock=%.0f\n", maximum(abs, m.q), maximum(abs, tr.c), m.clock)

# (f) tracer-free timestep!(m) == timestep!(m, nothing), and tracer does not perturb the model
m1 = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0); m2 = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
initq!(m1, phys); initq!(m2, phys); trb = init_tracer(m2; κ=10.0, Γ=1e-5)
for s in 1:20; timestep!(m1); timestep!(m2, trb); end
chk("model unaffected by coupled tracer", maximum(abs.(m1.q .- m2.q)), 0.0)

# (g) standalone timestep_tracer! re-inverts p from the current q
m3 = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0); initq!(m3, phys)
for s in 1:5; timestep!(m3); end
tr3 = init_tracer(m3; κ=10.0, Γ=1e-5); initc!(tr3, m3, c0)
timestep_tracer!(tr3, m3)
invert_pv!(m3, m3.q)
chk("standalone tracer step finite", all(isfinite, tr3.c) ? 0.0 : 1.0, 0.0)

# (h) screenlog
has_nan = screenlog(m, time())
chk("screenlog runs, no NaN", has_nan ? 1.0 : 0.0, 0.0)

# (i) load_checkpoint! same + double resolution
using JLD2
mktempdir() do d
    qs = copy(m.q); jldsave(joinpath(d,"c.jld2"); q=qs, clock=1234.0)
    m4 = FSS_Model(nz, n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
    load_checkpoint!(m4, joinpath(d,"c.jld2"))
    chk("checkpoint same-resolution restart", maximum(abs.(m4.q .- qs)) , 0.0)
    m5 = FSS_Model(nz, 2n, a, dt, f, N, H, Sx, Sy, 0.0, 0.0)
    load_checkpoint!(m5, joinpath(d,"c.jld2"))
    chk("checkpoint double-resolution copies low modes x4", maximum(abs.(m5.q[1:nk,1:n÷2,:] .- 4 .* qs[:,1:n÷2,:])), 0.0)
end
println(pass[] ? "ALL PASS" : "SOME FAILED")
