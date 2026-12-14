# PV_sheet_model (CPU/GPU)

Layered QG "sheet" model in Julia. Runs on CPU (`Array`) or GPU (`CuArray`).

## Layout
- `src/core.jl` model (`FSS_Model`, `timestep!`, `simulate!`), topography slopes `sx`, `sy` stored on the model
- `src/tracer.jl` passive tracer, coupled into the model RK4 (velocity is the stage velocity, not frozen)
- `src/diagnostics.jl` diagnostics (CPU); `src/snapshot_plotter.jl` is loaded only if PyPlot is installed
- `src/gpu_mirror.jl` `Mirrored(diag, m_cpu; ...)` runs CPU diagnostics on a GPU run
- `src/zonal_pv_tracker.jl`, `src/linear_stability.jl` (+ optional `linear_stability_krylov.jl`, needs KrylovKit)
- `analysis/analysis.jl`, `examples/run_example.jl`, `test/`

## Run
    julia --project=. examples/run_example.jl                # CPU
    USE_GPU=1 julia --project=. examples/run_example.jl      # GPU (add CUDA to the environment)
Tests: `julia --project=test -e 'using Pkg; Pkg.instantiate()'` then `julia --project=test test/runtests.jl`.
The CUDA path has only been exercised through JLArrays (scalar indexing disabled), not on a real GPU.

## Notes
- EddyFluxTracker evaluates `c`, `dc/dy`, `dq/dy` and `w` at the same depth `zt`. Sheet-only fields are interpolated
  with `sheet_interp = :linear` (default) or `:sinh`. Both are exact at sheet depths; PV between sheets is zero in this
  model, so `dq/dy` there is a convention.
- Bottom `w` includes the topographic term `u_b*sx + v_b*sy`.
- EffectiveDiffusivityTracker handles `Gamma(y)` (trapezoid-integrated background tracer).

## Bugs found in earlier versions (fixed)
- Topography silently ignored (`hasproperty(m,:sx)` was always false).
- c2r FFTs overwrite their input, so stale `k=l=0` values leaked into the omega-equation diagnostics; buffers are now cleared.
- Tracer used a stale streamfunction and frozen velocity across RK4 stages.
- `analysis.jl` plotted `time` (= `Base.time`); the saved axis is `time_hist`.
