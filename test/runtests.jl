# Runs every test script in its own Julia process and summarises the PASS/FAIL lines.
#   julia --project=test -e 'using Pkg; Pkg.instantiate()'     (once)
#   julia --project=test test/runtests.jl
tests = ["t0_load", "t1_regress", "t2_orig_vs_new", "t3_jlarray", "t4_diagnostics",
         "t5_c2r_destroys_input", "t6_linstab", "t8_eddyflux_gamma", "t9_topography_and_depth",
         "t10_example_and_analysis"]
julia = Base.julia_cmd()
failed = String[]
for t in tests
    buf = IOBuffer()
    proc = run(pipeline(ignorestatus(`$julia --project=$(@__DIR__) $(joinpath(@__DIR__, t * ".jl"))`); stdout = buf, stderr = buf))
    out = String(take!(buf))
    lines = split(out, '\n')
    npass = count(l -> startswith(l, "PASS"), lines); nfail = count(l -> startswith(l, "FAIL"), lines)
    bad = nfail > 0 || proc.exitcode != 0 || any(l -> startswith(l, "ERROR"), lines)
    println(rpad("== " * t, 36), lpad(string(npass), 3), " pass, ", nfail, " fail", bad ? "   <-- PROBLEM" : "")
    if bad
        push!(failed, t)
        foreach(l -> println("   ", l), filter(l -> startswith(l, "FAIL") || startswith(l, "ERROR"), lines)[1:min(end, 8)])
    end
end
println(isempty(failed) ? "\nAll test files passed." : "\nFailed: " * join(failed, ", "))
exit(isempty(failed) ? 0 : 1)
