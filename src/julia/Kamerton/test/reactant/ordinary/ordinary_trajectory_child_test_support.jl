# Child entry for ordinary_child_process_trajectory: one whole scenario run in this process, in
# one engine process, written back as its repeat words and the process it ran in.
import Logging, StyledStrings
import Serialization
using Kamerton
using Reactant
using Test

const ORDINARY_CHILD_ROSTER,
ORDINARY_CHILD_IDENTITY,
ORDINARY_CHILD_BACKEND,
ORDINARY_CHILD_OUTPUT = ARGS[(end-3):end]
ENV["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] = ORDINARY_CHILD_BACKEND
Reactant.set_default_backend(ORDINARY_CHILD_BACKEND)
const REACTANT_EXTENSION = Base.get_extension(Kamerton, :KamertonReactantExt)
for file in (
    "test_support.jl",
    "optimizer/optimizer_test_support.jl",
    "initialization/case_test_support.jl",
    "reactant/canonical/test_support.jl",
    "reactant/ordinary/ordinary_trajectory_test_support.jl",
    "reactant/ordinary/ordinary_trajectory_comparison_test_support.jl",
    "reactant/ordinary/ordinary_trajectory_cli_test_support.jl",
)
    include(joinpath(@__DIR__, "..", "..", file))
end
ordinary_child_fixture = ordinary_trajectory_fixture(ORDINARY_CHILD_ROSTER)
ordinary_child_run = ordinary_source_bound_trajectory(
    merge(
        ordinary_child_fixture,
        (;
            configuration = reactant_canonical_graph_configuration(
                ordinary_child_fixture.golden;
                backend = ORDINARY_CHILD_BACKEND,
            )
        ),
    ),
    ORDINARY_CHILD_IDENTITY;
    in_process = true,
)
open(ORDINARY_CHILD_OUTPUT, "w") do stream
    Serialization.serialize(
        stream,
        (
            ordinary_trajectory_repeat_words(ordinary_child_run),
            ordinary_child_run.processes,
        ),
    )
end
