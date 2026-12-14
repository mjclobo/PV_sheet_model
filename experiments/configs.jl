# experiments/configs.jl
# -----------------------------------------------------------------------------
# Sibling experiment definitions, resolution presets, output-directory naming and
# a pre-run resolution report.  Plain data + small helpers: no model dependency
# except `resolution_report`, which needs a built model and linear_stability.jl.
#
# Sheets, not layers: "3sheet" has 3 PV sheets (surface, thermocline base, bottom)
# i.e. 2 layers; "4sheet" adds the mixed-layer base sheet, i.e. 3 layers.
# -----------------------------------------------------------------------------
using Printf

const F_CORIOLIS = 1e-4

# The 4sheet model is the 3sheet model with a mixed layer ADDED ON TOP: every layer
# below the ML (thermocline N, H, shear; abyssal N, H, shear) is identical, so the
# prescribed flow at the thermocline top, the PV gradients below it and the bottom
# slope match exactly.  Total depth differs by the ML thickness (3800 m vs 4000 m).
const CONFIGS = Dict{String,NamedTuple}(
    "3sheet" => (nz = 3,
                 N  = [7e-3, 5e-4],
                 H  = [500.0, 3300.0],
                 Sx = [2e-4, 5e-6],
                 Sy = [0.0, 0.0],
                 sx = 0.0, sy = 5e-4),
    "4sheet" => (nz = 4,
                 N  = [1e-3, 7e-3, 5e-4],
                 H  = [200.0, 500.0, 3300.0],
                 Sx = [6e-5, 2e-4, 5e-6],
                 Sy = [0.0, 0.0, 0.0],
                 sx = 0.0, sy = 5e-4),
)

# Resolution presets.  `ndays` is the default total model time for a spin-up.
#   tiny  : smoke tests only
#   pilot : decide whether jets form in a 1200 km box, and measure cost
#   full  : dx ~ 1.2 km, resolves the MLI peak (lambda ~ 8-10 km) with room to spare
const RESOLUTIONS = Dict{String,NamedTuple}(
    "tiny"  => (Nft = 64,   L = 1.2e6, dt = 2500.0, ndays = 20.0),
    "pilot" => (Nft = 512,  L = 1.2e6, dt = 600.0,  ndays = 400.0),
    "full"  => (Nft = 1024, L = 1.2e6, dt = 600.0,  ndays = 1500.0),
)

get_config(name::AbstractString) = haskey(CONFIGS, name) ? CONFIGS[name] :
    error("Unknown CONFIG \"$name\"; choose from $(sort(collect(keys(CONFIGS))))")
get_resolution(name::AbstractString) = haskey(RESOLUTIONS, name) ? RESOLUTIONS[name] :
    error("Unknown RES \"$name\"; choose from $(sort(collect(keys(RESOLUTIONS))))")

"""
    check_siblings()

Assert that 4sheet == 3sheet + a mixed layer on top (everything below the ML identical).
"""
function check_siblings()
    c3, c4 = CONFIGS["3sheet"], CONFIGS["4sheet"]
    c4.N[2:end]  == c3.N  || error("sibling check: thermocline/abyssal N differ")
    c4.H[2:end]  == c3.H  || error("sibling check: thermocline/abyssal H differ")
    c4.Sx[2:end] == c3.Sx || error("sibling check: thermocline/abyssal shear differ")
    (c4.sx, c4.sy) == (c3.sx, c3.sy) || error("sibling check: bottom slope differs")
    c4.N[1] < c4.N[2]     || error("sibling check: mixed layer must be less stratified than the thermocline")
    return true
end

# ---------------------------------------------------------------------------
# Output directory: one unique, parameter-derived folder per distinct run setup.
# Run length is NOT in the name, so a restart/extension finds the same folder.
# ---------------------------------------------------------------------------
"""
    run_dirname(name, cfg, res; seed, diffexp)

Parameter-derived directory name (same style as the original run scripts:
"%.1e" numbers, "-" replaced by "m").
"""
function run_dirname(name::AbstractString, cfg, res; seed::Integer, diffexp::Real = 10)
    vec_str(v) = join([@sprintf("%.1e", x) for x in v], "_")
    base = @sprintf("QG_%s_Nft%d_L%.1e_dt%.0f_nz%d_sx%.1e_sy%.1e_N_%s_H_%s_Sx_%s_hv%d_seed%d",
                    name, res.Nft, res.L, res.dt, cfg.nz, cfg.sx, cfg.sy,
                    vec_str(cfg.N), vec_str(cfg.H), vec_str(cfg.Sx), round(Int, diffexp), seed)
    return replace(base, "-" => "m")
end

# ---------------------------------------------------------------------------
# Resolution report: is the instability we care about resolved and undamped?
# ---------------------------------------------------------------------------
"""
    resolution_report(m; wavelengths_km, io=stdout)

Prints, for the prescribed background of the (already configured) model `m`:
the dealiased cutoff wavelength, and for each wavelength the local growth rate,
the hyperviscous damping rate nu*k^diffexp, and their ratio.  A ratio above
~0.1 means the filter is already eating that scale.  Requires linear_stability.jl.
"""
function resolution_report(m; wavelengths_km = [6, 8, 10, 15, 20, 30, 47, 60, 100, 200, 400], io = stdout)
    p  = StabParams(m)
    dx = m.a / m.n
    println(io, "\n", "="^78)
    @printf(io, "Resolution report   n = %d   L = %.0f km   dx = %.2f km   dt = %.0f s\n", m.n, m.a/1e3, dx/1e3, m.dt)
    @printf(io, "2/3-dealiased shortest wave: %.1f km   (hyperviscosity: nu = %.2e, order %d)\n",
            3dx/1e3, m.nu, round(Int, m.diffexp))
    mlscale = p.nz == 4 ? 2π * p.N[1] * p.H[1] / (p.f * 1.6) / 1e3 : NaN
    isnan(mlscale) || @printf(io, "Expected MLI peak wavelength (Eady, mu=1.6): %.1f km\n", mlscale)
    println(io, "-"^78)
    @printf(io, "%10s %10s %16s %16s %10s\n", "lambda(km)", "resolved?", "growth (1/day)", "hypervisc (1/day)", "damp/grow")
    for λ in wavelengths_km
        k = 2π / (λ * 1e3)
        w, _ = linstab_local(p, p.u_bg, p.qy, [k], [0.0])
        σ = maximum(imag.(w)) * 86400
        d = m.nu * k^m.diffexp * 86400
        ratio = σ > 1e-6 ? d / σ : NaN
        flag = λ * 1e3 < 3dx ? "no" : (isnan(ratio) ? "yes" : (ratio > 0.1 ? "DAMPED" : "yes"))
        @printf(io, "%10.1f %10s %16.4f %16.3e %10s\n", λ, flag, σ, d, isnan(ratio) ? "-" : @sprintf("%.2g", ratio))
    end
    println(io, "="^78, "\n")
    return nothing
end
