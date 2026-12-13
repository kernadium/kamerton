module KamertonReactantExt

using Reactant
using Kamerton
using SHA

# Only the Reactant extension needs these route helpers. A normal OpenBLAS load
# does not load Reactant; package extensions cannot import modules from Main.
include("../src/reactant_backend.jl")
include("../src/runner/reactant/reactant_target_identity.jl")
include("../src/runner/reactant/runner_reactant_route.jl")
include("runtime/reactant_compile_options.jl")
include("runtime/reactant_target_observation.jl")
include("compute/reactant_compute_backend.jl")
include("compute/reactant_backward_barriers.jl")
include("runner/reactant_runner_forward.jl")
include("runner/reactant_runner_forward_sequence.jl")
include("runner/reactant_runner_backward.jl")
include("runner/reactant_runner_cache.jl")
include("runner/reactant_runner_training.jl")
include("runner/reactant_runner_capabilities.jl")
include("runtime/reactant_capability_battery.jl")
include("runtime/reactant_runtime_probe.jl")

end
