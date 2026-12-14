`original/` holds the pre-GPU `core.jl` and `linear_stability.jl` as they were before the refactor
(`tracer.jl` there is a stub). The regression tests load them into a separate module and compare
results with the current code.
