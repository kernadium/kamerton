module KamertonEnzymeExt

using Kamerton
using Enzyme
using EnzymeCore
using EnzymeCore: Active, Annotation, Const, Duplicated, DuplicatedNoNeed, EnzymeRules

"""
Disable Enzyme's LLVM fast-math flag when the CPU training extension loads.

With fast-math enabled, single-threaded Enzyme runs contract `fmul fast` + `fadd fast`
into FMA while multi-threaded runs (`Threads.nthreads() > 1`) emit `atomicrmw fadd`
without FMA, making FP32 parameter gradients depend on Julia's thread count and relaxing
IEEE-754 reverse-mode semantics.
"""
function __init__()
    Enzyme.API.fast_math!(false)
    return nothing
end

include("compute/enzyme_cpu_vjp_helpers.jl")
include("compute/enzyme_cpu_rules.jl")
include("compute/enzyme_graph_backward.jl")
include("runner/enzyme_cpu_training.jl")
include("runner/enzyme_cpu_selftest.jl")
include("runner/enzyme_cpu_cache.jl")

end
