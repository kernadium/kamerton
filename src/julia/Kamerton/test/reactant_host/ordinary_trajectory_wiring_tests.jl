isdefined(@__MODULE__, :reactant_canonical_lifecycle_request) ||
    include("../reactant/canonical/test_support.jl")
include("../reactant/ordinary/ordinary_trajectory_test_support.jl")

# Deliberately synthetic publication tags: this verifies wiring, never numeric execution.
function ordinary_trajectory_wiring_dispatcher(calls; fail_identity = nothing)
    return function (
        configuration,
        verb,
        identity,
        artifacts;
        roles = nothing,
        report_role = "parameter_state_report",
    )
        push!(calls, (; verb, identity, artifacts = copy(artifacts), configuration))
        identity == fail_identity && error("synthetic trajectory dispatcher failure")
        request, inputs = reactant_canonical_lifecycle_request(
            configuration,
            verb,
            identity,
            artifacts;
            roles,
        )
        core = Kamerton
        core._authenticate_dispatch_inputs(request, inputs)
        if verb == "forward"
            core._require_runner_forward_artifact_roles(
                request,
                configuration.workload_configuration,
            )
        elseif verb == "backward-from-cache"
            core._runner_require_cache_consumer_roles(request, false)
        elseif verb == "apply-optimizer"
            core._runner_require_verb_input_roles(
                request,
                core._RUNNER_APPLY_INPUTS,
                core._RUNNER_APPLY_OPTIONAL_INPUTS,
                "apply-optimizer",
            )
        else
            core._runner_require_verb_input_roles(
                request,
                core._RUNNER_RESET_INPUTS,
                core._RUNNER_RESET_OPTIONAL_INPUTS,
                "reset-neurons",
            )
        end
        outputs = Dict(
            declaration.name => RunnerArtifactPayload(
                declaration,
                Vector{UInt8}(codeunits(identity * ":" * declaration.name)),
            ) for declaration in request.expected_outputs
        )
        report = RunnerArtifactPayload(
            RunnerOutputDeclaration(
                report_role,
                core._RUNNER_PROTOCOL_CONTRACT_ID,
                "application/json",
                request.output_directory * "/report.json",
            ),
            core._canonical_json(Dict("synthetic_wiring_only" => identity, "verb" => verb)),
        )
        return (; request, outputs, report)
    end
end

@testset "Should chain only prior publications when the four-apply ordinary timeline is wired [$roster]" for roster in
                                                                                                             (
    "2a",
    "2b",
    "3",
)
    # Given: authenticated initial values/selectors and a synthetic publication-only dispatcher.
    core = Kamerton
    fixture = ordinary_trajectory_fixture(roster)
    initial = Dict(name => artifact.bytes for (name, artifact) in fixture.initial)
    calls = NamedTuple[]
    # When: the actual future-device trajectory driver wires all ordinary operations.
    trajectory = ordinary_training_trajectory(
        fixture,
        roster;
        dispatcher = ordinary_trajectory_wiring_dispatcher(calls),
    )
    # Then: later state/report/history are prior own outputs, never later golden starting states.
    @test Tuple(call.verb for call in calls) == (
        "forward",
        "backward-from-cache",
        "apply-optimizer",
        "forward",
        "backward-from-cache",
        "apply-optimizer",
        "reset-neurons",
        "forward",
        "backward-from-cache",
        "apply-optimizer",
        "forward",
        "backward-from-cache",
        "apply-optimizer",
    )
    @test length(trajectory.steps) == 4
    for index = 1:4
        step = trajectory.steps[index]
        prior =
            index == 1 ? nothing :
            index == 3 ? trajectory.reset : trajectory.steps[index-1].applied
        for role in core._RUNNER_UPDATE_STATE_ROLES
            @test step.incoming[role].bytes == (
                prior === nothing ? fixture.initial[role].bytes :
                prior.outputs["next_$role"].bytes
            )
        end
        selected = Dict(
            core._parse_json(core._runner_bytes(step.incoming["freeze_selection"].bytes)).members,
        )["frozen_cohort_ordinals"]
        @test selected == (index == 2 ? ["531"] : [])
        if index > 1
            @test step.incoming["parameter_state_report"] === prior.report
        end
        if index >= 3
            @test step.incoming["last_reset_event"].bytes ==
                  trajectory.reset.outputs["neuron_reset_event"].bytes
        else
            @test !haskey(step.incoming, "last_reset_event")
        end
    end
    @testset "Should project reset history by producer when an apply follows a reset [$roster]" begin
        # Given: the retained reset event survives both later optimizer updates.
        event = trajectory.steps[3].incoming["last_reset_event"]
        # When: the reset-produced and later apply-produced states feed graph requests.
        after_reset, after_apply = calls[8], calls[11]
        # Then: only the reset graph consumes the event; state consumers retain its history.
        @test after_reset.artifacts["last_reset_event"] === event
        @test after_reset.artifacts["parameter_state_report"] === trajectory.reset.report
        @test !haskey(after_apply.artifacts, "last_reset_event")
        @test after_apply.artifacts["parameter_state_report"] ===
              trajectory.steps[3].applied.report
        for call in (calls[10], calls[13])
            @test call.artifacts["last_reset_event"].bytes == event.bytes
        end
        @test trajectory.final_inputs["last_reset_event"].bytes == event.bytes
        @test all(!haskey(calls[index].artifacts, "last_reset_event") for index in (1, 4))
    end
    reset_call = calls[7]
    @test reset_call.configuration.workload_configuration === nothing
    @test !haskey(reset_call.artifacts, "freeze_selection")
    @test core._runner_reset_selection(
        fixture.configuration.model_configuration,
        reset_call.artifacts["reset_selection"],
    ) == (core.OptimizerResetCoordinate(1, 169),)
    @test Dict(name => artifact.bytes for (name, artifact) in fixture.initial) == initial
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should stop before later phases when the ordinary trajectory dispatcher fails" begin
    # Given: a wiring-only dispatcher that fails on the second backward operation.
    fixture = ordinary_trajectory_fixture("2a")
    calls = NamedTuple[]
    dispatcher = ordinary_trajectory_wiring_dispatcher(
        calls;
        fail_identity = "stop-apply02-backward",
    )
    # When: the existing trajectory driver reaches that failure.
    failure = captured_test_failure(
        () -> ordinary_training_trajectory(fixture, "stop"; dispatcher),
    )
    # Then: no optimizer/reset/continuation executes after the failed graph phase.
    @test failure isa ErrorException
    @test length(calls) == 5
    @test last(calls).identity == "stop-apply02-backward"
    @test !any(call -> call.verb == "reset-neurons", calls)
end
