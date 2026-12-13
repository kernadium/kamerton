@testset "Should match exact formula answers when diagnostics inspects authenticated snapshots" begin
    # Given: the declared inputs and cases in this test
    for (case_id, loss_identity, correlation_bits, high_error_count) in (
        ("mean-squared-error", :mean_squared_error, 0x3fe924924924924a, 1),
        ("softmax-cross-entropy", :softmax_cross_entropy, 0x3fc2492492492493, 0),
    )
        @testset "Should match $case_id KAT when loss changes" begin
            # Given: sparse hand inputs spanning every diagnostic formula family
            request = diagnostic_formula_request(loss_identity = loss_identity)
            # When: the complete field registry is evaluated in its frozen arithmetic order
            inspection = inspect(request)
            # Then: independent fixed-bit answers, counts, and provenance match dotnet_educational
            diagnostic_assert_formula_kat(inspection, correlation_bits, high_error_count)
        end
    end
    # When: the declared cases execute their operations
    # Then: match exact formula answers when diagnostics inspects authenticated snapshots
end

@testset "Should characterize output-bias exclusion when existing formulas aggregate a layer" begin
    # Given: identical evidence with and without the optional output-head bias
    biasless = inspect(diagnostic_formula_request(output_bias = false))
    biased = inspect(diagnostic_formula_request(output_bias = true))
    # When: the final-layer aggregates and the bias-owned weight block are inspected
    biasless_weight = diagnostic_metric(biasless, :per_layer, 1, nothing, "weight_norm")
    biased_weight = diagnostic_metric(biased, :per_layer, 1, nothing, "weight_norm")
    biasless_update = diagnostic_metric(biasless, :per_layer, 1, nothing, "update_norm")
    biased_update = diagnostic_metric(biased, :per_layer, 1, nothing, "update_norm")
    bias_block = diagnostic_metric(biased, :per_weight_block, 7, 0, "absolute_mean")
    # Then: existing dotnet_educational and Julia behavior excludes bias while its own block remains visible
    @test diagnostic_bits(biased_weight) == diagnostic_bits(biasless_weight)
    @test diagnostic_bits(biased_update) == diagnostic_bits(biasless_update)
    @test diagnostic_bits(bias_block)[1] == reinterpret(UInt64, 6.0)
end

@testset "Should return no evidence when an authenticated metric source is missing" begin
    # Given: an authenticated snapshot with the first block's activation metric absent
    request = diagnostic_formula_request()
    neurons = copy(request.engine_snapshot.neurons)
    delete!(neurons, (0, :activation))
    engine = DiagnosticTestEngineSnapshot(
        request.engine_snapshot.configuration_sha256,
        request.engine_snapshot.generation_id,
        request.engine_snapshot.identity_sha256,
        request.engine_snapshot.parameters,
        request.engine_snapshot.gradients,
        request.engine_snapshot.losses,
        neurons,
        request.engine_snapshot.layers,
    )
    # When: inspection evaluates a registered formula without its required source
    inspection = inspect(
        DiagnosticInspectionRequest(
            request.configuration,
            engine,
            request.optimizer_snapshot,
        ),
    )
    metric = diagnostic_metric(inspection, :per_neuron, 0, 0, "activation_statistics")
    registered = Kamerton._DIAGNOSTIC_UNAVAILABLE_REASONS[:activation_source_unavailable]

    # Then: absence is explicit, registered, and never represented by numeric zero
    @test metric.disposition === :no_evidence
    @test metric.raw_numbers === nothing
    @test metric.provenance === nothing
    @test metric.unavailable_reason.reason_code == registered.reason_code
    @test metric.unavailable_reason.message == registered.message
end

@testset "Should refuse before subject allocation when the diagnostic roster is too large" begin
    # Given: a valid graph whose coarse neuron/layer roster exceeds the implementation cap
    configuration = ConfigurationRecord(
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = ModelConfiguration(
            input_width = 1,
            model_width = 1,
            intermediate_width = 2,
            block_count = 500_000,
            output_width = 1,
            output_bias = false,
            rms_epsilon = 1.0e-6,
        ),
        optimizer_configuration = nothing,
        execution_configuration = diagnostic_test_configuration().execution_configuration,
    )
    configuration_sha = configuration_sha256(serialize_configuration(configuration))
    engine = DiagnosticTestEngineSnapshot(
        configuration_sha,
        "resource-bound-generation",
        "a"^64,
        (),
        (),
        DiagnosticNumericSeries((1.0,)),
        Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}(),
        Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}(),
    )

    # When: inspect computes the coarse subject count before plan iteration or sizehint!
    error = captured_test_failure() do
        inspect(DiagnosticInspectionRequest(configuration, engine, nothing))
    end

    # Then: the allocation attempt is replaced by one typed resource refusal
    @test error isa DiagnosticError
    @test error.code === :resource_bound_exceeded
end

@testset "Should map coordinates to typed errors when public integers are oversized" begin
    # Given: the declared inputs and cases in this test
    for (case_id, constructor) in (
        (
            "matrix-row-count",
            () -> DiagnosticNumericMatrix(big(typemax(Int)) + 1, 1, (0.0,)),
        ),
        (
            "matrix-column-count",
            () -> DiagnosticNumericMatrix(1, big(typemax(Int)) + 1, (0.0,)),
        ),
        ("subject-primary", () -> DiagnosticSubjectId(:per_layer, big(typemax(Int)) + 1)),
        (
            "subject-member",
            () -> DiagnosticSubjectId(:per_neuron, 0, big(typemax(Int)) + 1),
        ),
        (
            "raw-count",
            () -> DiagnosticRawValue(:unsigned_count, 0.0, big(typemax(UInt64)) + 1),
        ),
        ("reset-block", () -> DiagnosticNeuronCoordinate(big(typemax(Int)) + 1, 0)),
        ("reset-intermediate", () -> DiagnosticNeuronCoordinate(0, big(typemax(Int)) + 1)),
    )
        @testset "Should map $case_id when integer exceeds representation" begin
            # Given: one exact integer just beyond local representation

            # When: the public DTO constructor checks it before conversion
            error = captured_test_failure() do
                constructor()
            end

            # Then: no raw InexactError or OverflowError crosses the diagnostic boundary
            @test error isa DiagnosticError
        end
    end
    # When: the declared cases execute their operations
    # Then: map coordinates to typed errors when public integers are oversized
end

@testset "Should retain exact thresholds when boundary values are inspected" begin
    # Given: values immediately below, exactly at, and above both frozen thresholds
    boundary = DiagnosticNumericSeries((0.0, 5.0e-9, 1.0e-8, 5.0e-5, 1.0e-4))

    # When: ordered zero and near-zero reductions traverse in declared order
    zero_fraction =
        Kamerton._diagnostic_fraction(boundary, Kamerton._DIAGNOSTIC_ZERO_ABSOLUTE)
    near_zero_fraction =
        Kamerton._diagnostic_fraction(boundary, Kamerton._DIAGNOSTIC_NEAR_ZERO_ABSOLUTE)

    # Then: exact thresholds remain excluded rather than becoming inclusive
    @test reinterpret(UInt64, zero_fraction) == 0x3fd999999999999a
    @test reinterpret(UInt64, near_zero_fraction) == 0x3fe999999999999a
end

@testset "Should refuse mixed generations when diagnostics authenticates snapshots" begin
    # Given: individually shaped engine and optimizer snapshots from different generations
    request = diagnostic_formula_request()
    optimizer = DiagnosticTestOptimizerSnapshot(
        request.optimizer_snapshot.configuration_sha256,
        "another-generation",
        request.optimizer_snapshot.identity_sha256,
        request.optimizer_snapshot.states,
        request.optimizer_snapshot.codebook,
    )

    # When: inspect authenticates their shared authority before evaluating formulas
    error = captured_test_failure() do
        inspect(
            DiagnosticInspectionRequest(
                request.configuration,
                request.engine_snapshot,
                optimizer,
            ),
        )
    end

    # Then: shape agreement cannot launder cross-generation evidence
    @test error isa DiagnosticError
    @test error.code === :snapshot_mismatch
end

@testset "Should sort advisory selections when an explicit policy proposes a reset" begin
    # Given: an authenticated inspection and unsorted caller-owned selections
    request = diagnostic_formula_request()
    inspection = inspect(request)
    policy = DiagnosticTestPolicy(
        "e"^64,
        (DiagnosticNeuronCoordinate(0, 1), DiagnosticNeuronCoordinate(0, 0)),
    )

    # When: diagnostics validates and canonicalizes the advisory policy result
    plan = propose_reset_plan(
        DiagnosticResetPlanRequest(request.configuration, inspection, policy),
    )

    # Then: plan identity is bound and no reset execution is implied
    @test plan.advisory_only
    @test plan.inspection_identity_sha256 == inspection.inspection_identity_sha256
    @test Tuple(value.intermediate_index for value in plan.selections) == (0, 1)
end

@testset "Should refuse empty advisory selections when reset planning executes" begin
    # Given: a valid inspection and an authenticated policy selecting no cohort
    request = diagnostic_formula_request()
    inspection = inspect(request)
    policy = DiagnosticTestPolicy("e"^64, ())

    # When: diagnostics attempts to construct an advisory plan
    error = captured_test_failure() do
        propose_reset_plan(
            DiagnosticResetPlanRequest(request.configuration, inspection, policy),
        )
    end

    # Then: an empty reset action cannot become a valid plan
    @test error isa DiagnosticError
    @test error.code === :invalid_reset_plan
end


@testset "Should refuse another configuration digest when advisory planning authenticates" begin
    # Given: an internally authenticated inspection and a different valid configuration
    request = diagnostic_formula_request()
    inspection = inspect(request)
    configuration = diagnostic_test_configuration(output_bias = true)
    policy = DiagnosticTestPolicy("e"^64, (DiagnosticNeuronCoordinate(0, 0),))

    # When: the inspection is presented as evidence for that other configuration
    error = captured_test_failure() do
        propose_reset_plan(DiagnosticResetPlanRequest(configuration, inspection, policy))
    end

    # Then: a valid but different configuration digest cannot authorize the inspection
    @test error isa DiagnosticError
    @test error.code === :invalid_inspection
end

@testset "Should refuse exact subject-roster mutation when advisory planning authenticates [$case_id]" for case_id in
                                                                                                           (
    "missing-subject",
    "extra-subject",
)
    # Given: a self-authenticated inspection with one whole configured subject missing or extra
    request = diagnostic_formula_request()
    inspection = inspect(request)
    metrics = collect(inspection.metrics)
    if case_id == "missing-subject"
        field_count = length(Kamerton._diagnostic_fields(:per_neuron))
        deleteat!(metrics, 1:field_count)
    else
        field_count = length(Kamerton._diagnostic_fields(:per_layer))
        subject = DiagnosticSubjectId(:per_layer, 2)
        append!(
            metrics,
            Tuple(
                diagnostic_rebind_subject(inspection, metric, subject) for
                metric in metrics[(end-field_count+1):end]
            ),
        )
    end
    forged = diagnostic_reseal_inspection(inspection, Tuple(metrics))
    policy = DiagnosticTestPolicy("e"^64, (DiagnosticNeuronCoordinate(0, 0),))

    # When: planning authenticates the exact model-derived subject denominator
    error = captured_test_failure() do
        propose_reset_plan(DiagnosticResetPlanRequest(request.configuration, forged, policy))
    end

    # Then: aggregate resealing cannot hide a missing or extra whole subject
    @test error isa DiagnosticError
    @test error.code === :invalid_inspection
end

# Named mutation rows separate fixture construction from each executed behavior.
const INSPECTION_MUTATIONS = (
    (
        "registry-version",
        inspection ->
            diagnostic_replace_inspection(inspection; registry = "unregistered"),
    ),
    (
        "configuration-identity",
        inspection ->
            diagnostic_replace_inspection(inspection; configuration = "invalid"),
    ),
    (
        "snapshot-identity",
        inspection -> diagnostic_replace_inspection(inspection; snapshot = "invalid"),
    ),
    (
        "field-registry-identity",
        inspection -> begin
            metrics = collect(inspection.metrics)
            field = metrics[1].field
            forged = DiagnosticFieldDefinition(
                field.field_id,
                field.level,
                field.formula_id * ".forged",
                field.provenance_class,
                field.components,
            )
            metrics[1] = diagnostic_replace_metric(metrics[1]; field = forged)
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "metric-evaluation-identity",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metrics[1] = diagnostic_replace_metric(metrics[1]; evaluation = "0"^64)
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "observed-provenance-identity",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metric = metrics[1]
            provenance =
                DiagnosticProvenance(metric.provenance.provenance_class, "invalid")
            metrics[1] = diagnostic_replace_metric(metric; provenance = provenance)
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "observed-provenance-class",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metric = metrics[1]
            provenance = DiagnosticProvenance(:optimizer_snapshot, "b"^64)
            metrics[1] = diagnostic_replace_metric(metric; provenance = provenance)
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "observed-union",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metric = metrics[1]
            unavailable =
                Kamerton._DIAGNOSTIC_UNAVAILABLE_REASONS[:activation_source_unavailable]
            metrics[1] = diagnostic_replace_metric(metric; unavailable = unavailable)
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "no-evidence-union",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metric = metrics[1]
            unavailable =
                Kamerton._DIAGNOSTIC_UNAVAILABLE_REASONS[:activation_source_unavailable]
            metrics[1] = diagnostic_replace_metric(
                metric;
                disposition = :no_evidence,
                unavailable = unavailable,
            )
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "no-evidence-reason-registry",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metric = metrics[1]
            metrics[1] = diagnostic_replace_metric(
                metric;
                disposition = :no_evidence,
                raw_numbers = nothing,
                provenance = nothing,
                unavailable = DiagnosticUnavailableReason("forged", "forged"),
            )
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "metric-registry-completeness",
        inspection -> diagnostic_replace_inspection(
            inspection;
            metrics = inspection.metrics[2:end],
        ),
    ),
    (
        "metric-empty-roster",
        inspection -> diagnostic_replace_inspection(inspection; metrics = ()),
    ),
    (
        "metric-registry-order",
        inspection -> begin
            metrics = collect(inspection.metrics)
            metrics[1], metrics[2] = metrics[2], metrics[1]
            diagnostic_replace_inspection(inspection; metrics = Tuple(metrics))
        end,
    ),
    (
        "inspection-identity",
        inspection -> diagnostic_replace_inspection(inspection; identity = "0"^64),
    ),
)

@testset "Should refuse exported inspection mutation [$case_id] when reset planning authenticates" for (
        case_id,
        mutate,
    ) in INSPECTION_MUTATIONS
    # Given: one adjacent mutation of an otherwise complete inspection DTO
    request = diagnostic_formula_request()
    inspection = mutate(inspect(request))
    policy = DiagnosticTestPolicy("e"^64, (DiagnosticNeuronCoordinate(0, 0),))

    # When: the exported inspection re-enters diagnostics at the planning boundary
    error = captured_test_failure() do
        propose_reset_plan(
            DiagnosticResetPlanRequest(request.configuration, inspection, policy),
        )
    end

    # Then: registry, metric, provenance, and aggregate identities remain authoritative
    @test error isa DiagnosticError
    @test error.code === :invalid_inspection
end
