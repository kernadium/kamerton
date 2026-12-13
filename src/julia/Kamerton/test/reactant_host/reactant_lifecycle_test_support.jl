# Backend-free lifecycle input construction, not a numerical executor or oracle.
function reactant_host_lifecycle_fixture()
    fixture = Module(gensym(:ReactantHostLifecycleFixture))
    Core.eval(fixture, :(using Kamerton))
    Core.eval(fixture, :(include(path::AbstractString) = Base.include(@__MODULE__, path)))
    Base.include(fixture, joinpath(@__DIR__, "../initialization/case_test_support.jl"))
    Base.include(fixture, joinpath(@__DIR__, "../reactant/canonical/test_support.jl"))
    return fixture
end

function with_reactant_host_lifecycle_inputs(
    operation,
    fixture,
    roster,
    identity;
    backend = "rocm",
)
    previous = Base.active_project()
    try
        Base.set_active_project(
            joinpath(@__DIR__, "../../environments/reactant/Project.toml"),
        )
        golden = Base.invokelatest(getfield(fixture, :reactant_canonical_case), roster)
        configuration = Base.invokelatest(
            getfield(fixture, :reactant_canonical_graph_configuration),
            golden;
            backend = backend,
        )
        initial = Base.invokelatest(
            getfield(fixture, :reactant_canonical_lifecycle_inputs),
            golden,
        )
        batches = Base.invokelatest(
            getfield(fixture, :reactant_canonical_lifecycle_train_inputs),
            initial,
            identity,
        )
        request, inputs = Base.invokelatest(
            getfield(fixture, :reactant_canonical_lifecycle_request),
            configuration,
            "train",
            identity,
            batches,
        )
        return operation((; golden, configuration, initial, batches, request, inputs))
    finally
        Base.set_active_project(previous)
    end
end
