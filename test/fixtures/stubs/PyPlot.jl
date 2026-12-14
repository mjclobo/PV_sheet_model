# Minimal stand-in for PyPlot used by the tests: records plot calls instead of drawing.
module PyPlot
export plt, pygui
const LOG = Any[]
pygui(::Bool) = nothing
struct Ax end
struct Plt end
function Base.getproperty(::Ax, s::Symbol)
    s === :plot && return (x, y; kw...) -> (push!(LOG, (copy(collect(x)), copy(collect(y)), Dict{Symbol,Any}(kw))); nothing)
    return (args...; kw...) -> nothing
end
function Base.getproperty(::Plt, s::Symbol)
    s === :subplots && return (args...; kw...) -> (nothing, Ax())
    s === :plot     && return (x, y; kw...) -> (push!(LOG, (copy(collect(x)), copy(collect(y)), Dict{Symbol,Any}(kw))); nothing)
    return (args...; kw...) -> nothing
end
const plt = Plt()
end
