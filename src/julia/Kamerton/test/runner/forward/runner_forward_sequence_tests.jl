using .RunnerTestSupport

@testset "Should require typed route absence when the loaded support roster is observed" begin
    # Given: the actual route loop, with an absent implementation or an internal probe fault.
    unavailable(_) = throw(CapabilityRefused("resident_prediction_route_not_implemented"))
    # When: an explicit absence is observed for every route.
    rows = Kamerton._runner_observe_resident_forward_rows("julia"; probe = unavailable)
    # Then: only the typed absence earns not_started; unrelated private failures escape.
    @test !isempty(rows)
    @test all(row -> row["status"] == "not_started", rows)
    @test_throws CapabilityRefused Kamerton._runner_observe_resident_forward_rows(
        "julia";
        probe = _ -> throw(CapabilityRefused("private_runtime_crash")),
    )
    @test_throws ErrorException Kamerton._runner_observe_resident_forward_rows(
        "julia";
        probe = _ -> error("planted internal failure"),
    )
end

# A test-side owner at the existing public prediction seam; no numerical skip hook.
mutable struct SequenceFaultOwner
    completed_count::UInt64
    prepared::Vector{UInt8}
    mode::Symbol
    outputs::Vector{Any}
    calls::Int
    stop_after::Int
end

@testset "Should refuse an invalid distinct-input bound when K is outside the retained resource domain [$case_id]" for (
    case_id,
    count,
) in (
    ("empty-K", 0),
    ("first-excess-K", 2046),
)
    # Given: an inventory outside the existing 1..2045 distinct-input limit.
    inputs = [(; name) for name in ("parameters", "forward_sequence_control")]
    append!(
        inputs,
        [(; name = "step_$(lpad(string(index - 1), 8, '0'))_input") for index = 1:count],
    )
    # When: the ordinary role gate checks the denominator before reading numerical bytes.
    # Then: neither zero nor the first excess count reaches model loading.
    @test_throws ConfigurationError Kamerton._runner_forward_sequence_roles((; inputs))
end

@testset "Should refuse nonprediction work when ordinary sequence admission sees forbidden fields [$case_id]" for (
    case_id,
    optimizer,
    loss,
    names,
) in (
    ("optimizer", :adamw32, nothing, ("output",)),
    ("loss", nothing, :mean_squared_error, ("output",)),
    ("extra-output", nothing, nothing, ("output", "activation_cache")),
)
    # Given: otherwise valid source roles with one loss, optimizer or extra-output mutation.
    inputs = [
        (; name, byte_count = UInt64(1), sha256 = repeat(string(index), 64)) for
        (index, name) in enumerate((
            "parameters",
            "forward_sequence_control",
            "step_00000000_input",
            "step_00000001_input",
        ))
    ]
    changed = (; inputs, expected_outputs = Tuple((; name) for name in names))
    configuration = (;
        optimizer_configuration = optimizer,
        workload_configuration = (; loss_identity = loss),
    )
    # When: the existing ordinary prediction-only gate admits the request.
    # Then: training state and extra publications cannot enter the resident prediction loop.
    @test_throws ConfigurationError Kamerton._runner_admit_forward_sequence(
        changed,
        configuration,
    )
end

@testset "Should keep CPU prediction unobserved when a Reactant GPU observation is bound" begin
    # Given: only the Reactant GPU provider was observed; neither CPU provider was.
    rows = Kamerton._runner_resident_forward_rows(
        "julia";
        observed_provider = "reactant_project_owned_optimizer",
    )
    cpu_rows = filter(row -> row["resolved_execution"]["device_id"] == "cpu", rows)
    @test Set(row["resolved_execution"]["provider_id"] for row in cpu_rows) ==
          Set(("julia_project_owned_blas", "reactant_project_owned_cpu_optimizer"))
    @test all(row -> row["status"] == "not_started", cpu_rows)
    cpu = only(
        row for
        row in cpu_rows if row["resolved_execution"]["backend_id"] == "reactant_xla"
    )
    # When: the unobserved CPU row is read and an invented not_claimed status is planted.
    @test cpu["status"] == "not_started"
    cpu["status"] = "not_claimed"
    # Then: an unobserved CPU never becomes implemented or acquires a new status vocabulary.
    @test_throws RunnerError Kamerton._runner_validate_resident_forward_rows(
        Kamerton._parse_json(Kamerton._canonical_json(rows)),
        "julia",
    )
end
Kamerton._prediction_prepared_identity(owner::SequenceFaultOwner) = owner.prepared
function sequence_fault_values(owner, input)
    owner.mode === :passthrough && return Tuple(vec(Array(input)))
    alternatives = (
        skip_block = ((4.0f0, 10.0f0), (-12.0f0, -28.0f0)),
        skip_normalization = ((6.0f0, 14.0f0), (4.0f0, 10.0f0)),
        transpose_projection = ((20.0f0, 28.0f0), (4.0f0, 6.0f0)),
    )
    expected = get(alternatives, owner.mode, ((12.0f0, 28.0f0), (4.0f0, 10.0f0)))
    return expected[mod1(owner.calls, 2)]
end

function Kamerton.predict!(owner::SequenceFaultOwner, input)
    owner.calls += 1
    owner.calls <= owner.stop_after && (owner.completed_count += UInt64(1))
    owner.mode === :replace && (owner.prepared = copy(owner.prepared))
    if owner.mode === :cached && owner.calls > 2
        return owner.outputs[mod1(owner.calls, 2)]
    elseif owner.mode === :stuck && !isempty(owner.outputs)
        return first(owner.outputs)
    end
    values = sequence_fault_values(owner, input)
    output = reshape(Float32[values...], 1, 2)
    push!(owner.outputs, output)
    return output
end

@testset "Should return only the final fresh prediction when the ordinary CPU executor cycles a bounded input list" begin
    # Given: an authenticated ordinary sequence with K=2 and N=4, ending on input two.
    request, configuration, _, inputs = runner_forward_sequence_fixture(count = 4)
    sources = Kamerton._runner_forward_sequence_sources(configuration, request, inputs)
    # When: the CPU executor handles the same sequence through an ordinary request.
    owner, final = Kamerton._cpu_forward_sequence(configuration, sources)
    result = runner_forward_execute(request, inputs)
    # Then: the completed count is N and the distinguishable last input crosses publication.
    expected = predict!(owner, last(sources.inputs))
    @test owner.completed_count == 5
    @test collect(final) == collect(expected)
    @test result.exit_code == 0
    @test length(result.outputs) == 1
    @test only(result.outputs).reference.name == "output"
    @test Kamerton._runner_bytes(only(result.outputs).bytes) ==
          Kamerton._runner_forward_tensorpack("output", final)
end

@testset "Should reject incomplete execution at the loop call site when K divides N [$case_id]" for (
    case_id,
    count,
) in (
    ("two-cycles", 4),
    ("three-cycles", 6),
)
    # Given: a test-side predictor stops advancing after one two-input cycle.
    owner = SequenceFaultOwner(0, UInt8[1], :fresh, Any[], 0, 2)
    inputs = [reshape(Float32[1, 0], 1, 2), reshape(Float32[0, -1], 1, 2)]
    request, _, _, _ = runner_forward_sequence_fixture(; count)
    # When: the actual shared cyclic loop calls the planted owner beyond that prefix.
    error = try
        Kamerton._runner_predict_sequence!(owner, inputs, count)
        nothing
    catch failure
        failure
    end
    # Then: removing the loop's completion guards makes this negative pass and the test fail.
    @test error isa EngineError
    @test Kamerton._runner_forward_failure(request, error).exit_code == 1
    @test Kamerton._runner_operation_error_class(error, "capabilities") ==
          (1, "capabilities_execution_failed")
end

@testset "Should refuse a broken resident probe when its test-side owner substitutes work [$case_id]" for (
    case_id,
    mode,
) in (
    ("cached-repeated-cycle", :cached),
    ("first-input-only", :stuck),
    ("replaced-weights", :replace),
    ("fresh-input-passthrough", :passthrough),
    ("fresh-skipped-block", :skip_block),
    ("fresh-dropped-normalization", :skip_normalization),
    ("fresh-transposed-output-projection", :transpose_projection),
)
    # Given: independently known two-dimensional support outputs and one planted owner fault.
    route = only(
        execution for
        execution in Kamerton._runner_declared_execution_routes("julia") if
        execution["provider_id"] == "julia_project_owned_blas" &&
            execution["configuration_id"] == "capability_query" &&
            execution["compute_dtype"] == "bf16"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    owner = SequenceFaultOwner(0, UInt8[1], mode, Any[], 0, 4)
    # When: the same probe used by both capability owners executes two complete cycles.
    # Then: cached returns, input substitution and resource replacement all refuse as execution1.
    @test_throws EngineError Kamerton._runner_resident_prediction_probe(owner, fixture)
end

@testset "Should authenticate a bounded distinct input sequence when ordinary forward loads one model" begin
    # Given: two distinct authenticated input packs and three requested forwards.
    request, configuration, parameters, inputs = runner_forward_sequence_fixture()
    # When: shared admission decodes the complete ordered source set.
    Kamerton._runner_admit_forward_sequence(request, configuration)
    sources = Kamerton._runner_forward_sequence_sources(configuration, request, inputs)
    # Then: the owner receives one parameter registry and the ordered finite list, not repeated state.
    @test sources.forward_count == 3
    @test length(sources.inputs) == 2
    @test sources.inputs[1][1, 1] == 0.25f0
    @test sources.inputs[2][1, 1] == -0.5f0
    @test length(sources.parameters) == length(parameters)
    @test Kamerton._runner_forward_sequence_roles(request) ==
          ["step_00000000_input", "step_00000001_input"]
end

@testset "Should reject an invalid count when forward sequence control violates its closed bound [$case_id]" for (
    case_id,
    count,
) in (
    ("boolean", true),
    ("zero", 0),
    ("below-K", 1),
    ("above-N-limit", 4097),
    ("fraction", 2.5),
)
    # Given: the same valid two-input sequence with one adjacent invalid count.
    request, _, _, inputs = runner_forward_sequence_fixture(; count)
    # When: the authenticated control is checked before numerical reads.
    # Then: no invalid count reaches model loading.
    @test_throws ConfigurationError Kamerton._runner_forward_sequence_count(
        request,
        last(inputs),
    )
end

@testset "Should admit a boundary count when canonical forward control reaches its boundary [$case_id]" for (
    case_id,
    count,
) in (
    ("N-equals-K", 2),
    ("maximum-N", 4096),
)
    # Given: two distinct inputs and an exact supported boundary count.
    request, _, _, inputs = runner_forward_sequence_fixture(; count)
    # When: ordinary admission checks the authenticated control without executing a benchmark.
    admitted = Kamerton._runner_forward_sequence_count(request, last(inputs))
    # Then: both inclusive bounds are admitted, independently of actual work execution.
    @test admitted == count
end

@testset "Should reject invalid input roles when a sequence inventory is mutated [$mutation]" for mutation in
                                                                                                  (
    "gap",
    "same_content",
    "unknown_role",
    "missing_control",
)
    # Given: a valid sequence with two different source artifacts.
    request, _, _, _ = runner_forward_sequence_fixture()
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    rows = [Dict(row.members) for row in document["inputs"]]
    if mutation == "gap"
        rows[3]["name"] = "step_00000002_input"
    elseif mutation == "same_content"
        rows[3]["sha256"] = rows[2]["sha256"]
        rows[3]["byte_count"] = rows[2]["byte_count"]
    elseif mutation == "unknown_role"
        rows[3]["name"] = "input"
    else
        pop!(rows)
    end
    document["inputs"] = rows
    changed = parse_request(Kamerton._canonical_json(document))
    # When: the exact role inventory is independently reconstructed.
    # Then: each mutation is rejected instead of silently truncating or reordering work.
    @test_throws ConfigurationError Kamerton._runner_forward_sequence_roles(changed)
end

@testset "Should reject invalid control fields when authenticated JSON is not the closed control [$case_id]" for (
    case_id,
    payload,
) in (
    (
        "noncanonical",
        "{\"schema\":\"kamerton.forward-sequence-control/v1\",\"forward_count\":3}",
    ),
    (
        "extra-member",
        "{\"forward_count\":3,\"other\":0,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
    ),
    (
        "wrong-schema",
        "{\"forward_count\":3,\"schema\":\"kamerton.forward-sequence-control/v2\"}",
    ),
    (
        "deep-json",
        "{\"forward_count\":3,\"schema\":" * repeat("[", 65) * "0" * repeat("]", 65) * "}",
    ),
)
    # Given: controls whose bytes are authenticated but whose protocol content is invalid.
    request, _, _, inputs = runner_forward_sequence_fixture()
    declaration = RunnerOutputDeclaration(
        last(inputs).reference.name,
        last(inputs).reference.contract_id,
        last(inputs).reference.media_type,
        last(inputs).reference.path,
    )
    mutated = RunnerArtifactPayload(declaration, Vector{UInt8}(codeunits(payload)))
    # When: canonical control validation inspects the authenticated bytes.
    # Then: both the canonical spelling and the exact field/version set are mandatory.
    @test_throws Union{ConfigurationError,RunnerError} Kamerton._runner_forward_sequence_count(
        request,
        mutated,
    )
end

@testset "Should fail control authentication before opening weights when a sequence count is invalid" begin
    # Given: an invalid control placed last, with no numerical artifact files on disk.
    request, configuration, _, inputs = runner_forward_sequence_fixture(count = 1)
    mktempdir() do directory
        write(joinpath(directory, last(inputs).reference.path), last(inputs).bytes)
        # When: ordinary ingress authenticates and admits the control before opening parameters.
        # Then: the count error wins over an absent numerical source file.
        @test_throws ConfigurationError Kamerton._runner_forward_read_inputs(
            request,
            configuration,
            directory,
        )
    end
end

@testset "Should refuse a loaded prediction with training state when weights-only inference is requested" begin
    # Given: a complete ordinary training configuration and matching host parameters.
    configuration, parameters, _, _, _, _ = native_phase_fixture(bf16 = true)
    # When: application code tries to use that state as a weights-only prediction owner.
    # Then: no optimizer or target is silently discarded to construct an inference owner.
    @test_throws EngineError load_prediction(configuration, parameters)
end

@testset "Should bind resident support to retained evidence when an advertised row is changed" begin
    # Given: the complete Julia route list with one observed Reactant provider.
    observed = Kamerton._runner_resident_forward_rows(
        "julia";
        observed_provider = "reactant_project_owned_optimizer",
    )
    evidence = (; root = Dict{String,Any}("resident_forward_sequence" => observed))
    result = Kamerton._runner_add_resident_forward_capability!(Dict{String,Any}(), evidence)
    # When: the normal result is joined to the retained evidence and the roster.
    parsed = Kamerton._parse_json(Kamerton._canonical_json(observed))
    @test Kamerton._runner_validate_resident_forward_rows(parsed, "julia") === nothing
    @test Kamerton._runner_require_resident_forward_evidence(result, evidence) === nothing
    changed = deepcopy(observed)
    changed[1]["status"] =
        changed[1]["status"] == "implemented" ? "not_started" : "implemented"
    result["resident_forward_sequence"] = changed
    # Then: an unobserved advertisement cannot borrow another capability artifact's authority.
    @test_throws RunnerError Kamerton._runner_require_resident_forward_evidence(
        result,
        evidence,
    )
    @test_throws RunnerError Kamerton._runner_validate_resident_forward_rows(
        parsed[1:1],
        "julia",
    )
end

@testset "Should decode a fresh support fixture when the public loaded-model probe is requested" begin
    # Given: one source-owned complete GPU execution identity.
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_optimizer"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    # When: backend-free fixture preparation authenticates parameters without importing a runtime.
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    # Then: the two inputs differ and no optimizer, target or claimed device result exists yet.
    @test fixture.configuration.optimizer_configuration === nothing
    @test fixture.configuration.workload_configuration.loss_identity === nothing
    @test fixture.inputs[1][1, 1] != fixture.inputs[2][1, 1]
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
