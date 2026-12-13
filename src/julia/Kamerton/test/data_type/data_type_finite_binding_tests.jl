@testset "Should expose exact finite binding fields when provider result admission succeeds" begin
    # Given: one exact three-field request and the sole existing finite rule citation
    request = Kamerton._FiniteValidationBindingRequest(
        Kamerton.FP64,
        "edge.optimizer_state_codec_to_finite_validation",
        "load_state",
    )

    # When: provider identity, exact echo, rule, and capability authenticate together
    resolution = Kamerton._admit_finite_validation_binding_result(
        request,
        request,
        DATA_TYPE_TEST_PROVIDER_IDENTITY,
        DATA_TYPE_TEST_PROVIDER_IDENTITY,
        Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
    )

    # Then: result fields are exact and only a registered zero-field binding reaches validation
    @test resolution.refusal === nothing
    @test request.dtype === Kamerton.FP64
    @test request.consumer_edge_id == "edge.optimizer_state_codec_to_finite_validation"
    @test request.operation_id == "load_state"
    @test resolution.value.exact_request_echo === request
    @test resolution.value.provider_identity == DATA_TYPE_TEST_PROVIDER_IDENTITY
    @test Kamerton._FINITE_VALIDATION_RULE_REFERENCE == "NUMERICS-001:invariant-eight"
    @test resolution.value.resolved_rule_reference ==
          Kamerton._FINITE_VALIDATION_RULE_REFERENCE
    @test fieldcount(typeof(resolution.value.binding)) == 0
end

# Named mutation rows separate fixture construction from each executed behavior.
const FINITE_BINDING_MUTATIONS = let
    request = Kamerton._FiniteValidationBindingRequest(
        Kamerton.FP32,
        "edge.adamw_step_to_finite_validation",
        "apply_step",
    )
    admit_echo =
        echo -> Kamerton._admit_finite_validation_binding_result(
            request,
            echo,
            DATA_TYPE_TEST_PROVIDER_IDENTITY,
            DATA_TYPE_TEST_PROVIDER_IDENTITY,
            Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
        )
    (
        (
            "request-dtype",
            () -> admit_echo(
                Kamerton._FiniteValidationBindingRequest(
                    Kamerton.BF16,
                    request.consumer_edge_id,
                    request.operation_id,
                ),
            ),
        ),
        (
            "request-consumer-edge",
            () -> admit_echo(
                Kamerton._FiniteValidationBindingRequest(
                    Kamerton.FP32,
                    "edge.substituted",
                    request.operation_id,
                ),
            ),
        ),
        (
            "request-operation",
            () -> admit_echo(
                Kamerton._FiniteValidationBindingRequest(
                    Kamerton.FP32,
                    request.consumer_edge_id,
                    "substituted_operation",
                ),
            ),
        ),
        (
            "provider-identity",
            () -> Kamerton._admit_finite_validation_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                "substituted.provider",
                Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
            ),
        ),
        (
            "resolved-rule-reference",
            () -> Kamerton._admit_finite_validation_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                "NUMERICS-001 substituted invariant",
            ),
        ),
    )
end

@testset "Should reject each finite-validation binding field when provider evidence is mutated [$case_id]" for (
        case_id,
        admission,
    ) in FINITE_BINDING_MUTATIONS
    # Given: one otherwise exact finite provider result with one consumed field mutated

    # When: finite-validation authority is authenticated
    authentication = admission

    # Then: no opaque finite-validation capability is returned
    @test_throws DataTypeError authentication()
end

@testset "Should reject missing finite-validation binding material when result admission is attempted [$case_id]" for (
        case_id,
        admission,
    ) in let
        request = Kamerton._FiniteValidationBindingRequest(
            Kamerton.FP32,
            "edge.blockwise_q8_codec_to_finite_validation",
            "dump_state",
        )
        (
            (
                "missing-request",
                () -> Kamerton._admit_finite_validation_binding_result(
                    nothing,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
                ),
            ),
            (
                "missing-echo",
                () -> Kamerton._admit_finite_validation_binding_result(
                    request,
                    nothing,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
                ),
            ),
            (
                "missing-provider",
                () -> Kamerton._admit_finite_validation_binding_result(
                    request,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    nothing,
                    Kamerton._FINITE_VALIDATION_RULE_REFERENCE,
                ),
            ),
            (
                "missing-rule",
                () -> Kamerton._admit_finite_validation_binding_result(
                    request,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    nothing,
                ),
            ),
        )
    end
    # Given: one partial finite-validation provider response

    # When: the consumer boundary attempts complete admission
    authentication = admission

    # Then: partial material fails without finite-validation authority
    @test_throws DataTypeError authentication()
end

@testset "Should reject a nonboolean capability when data-type binding resolution executes [$case_id]" for (
        case_id,
        resolution,
    ) in let
        conversion_request, _ = conversion_binding_fixture()
        finite_request = Kamerton._FiniteValidationBindingRequest(
            Kamerton.FP32,
            "edge.cohort_transition_to_finite_validation",
            "reset_state",
        )
        (
            (
                "conversion",
                () -> Kamerton._resolve_conversion_binding(
                    conversion_request;
                    provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    implementation_capability = 1,
                ),
            ),
            (
                "finite-validation",
                () -> Kamerton._resolve_finite_validation_binding(
                    finite_request;
                    provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    implementation_capability = :available,
                ),
            ),
        )
    end
    # Given: one valid derived request paired with a nonboolean capability predicate

    # When: provider resolution authenticates the predicate type
    authentication = resolution

    # Then: malformed predicates fail rather than becoming truthy authority
    @test_throws DataTypeError authentication()
end

@testset "Should return typed refusal when a valid data-type capability predicate is false [$case_id]" for (
        case_id,
        resolution,
        expected_reason,
        expected_authority,
    ) in let
        conversion_request, _ = conversion_binding_fixture()
        finite_request = Kamerton._FiniteValidationBindingRequest(
            Kamerton.FP32,
            "edge.optimizer_state_to_finite_validation",
            "create_state",
        )
        fp16_request = Kamerton._FiniteValidationBindingRequest(
            Kamerton.FP16,
            "edge.adamw_step_to_finite_validation",
            "apply_step",
        )
        (
            (
                "conversion-stable-false",
                Kamerton._resolve_conversion_binding(
                    conversion_request;
                    provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    implementation_capability = false,
                ),
                :implementation_capability_false,
                nothing,
            ),
            (
                "finite-stable-false",
                Kamerton._resolve_finite_validation_binding(
                    finite_request;
                    provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    implementation_capability = false,
                ),
                :implementation_capability_false,
                nothing,
            ),
            (
                "fp16-deferred",
                Kamerton._resolve_finite_validation_binding(
                    fp16_request;
                    provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
                ),
                :fp16_finite_validation_deferred,
                Kamerton._FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
            ),
        )
    end
    # Given: one structurally valid derived request with an unavailable capability

    # When: provider resolution completes without minting authority
    refusal = resolution.refusal

    # Then: the closed result carries only the exact typed refusal
    @test resolution.value === nothing
    @test refusal.reason_code === expected_reason
    @test refusal.authority_reference == expected_authority
end
