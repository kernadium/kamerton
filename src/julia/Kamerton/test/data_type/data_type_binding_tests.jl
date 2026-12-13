function conversion_binding_fixture()
    request = Kamerton._ConversionBindingRequest(Kamerton.FP64, Kamerton.FP32)
    route = Kamerton._resolved_conversion_route_identity(Kamerton.FP32)
    return request, route
end

function mutated_route_identity(; asset_identity = nothing, route_identity = nothing)
    exact = Kamerton._resolved_conversion_route_identity(Kamerton.FP32)
    return Kamerton.ResolvedConversionRouteIdentity(
        something(asset_identity, exact.asset_identity),
        something(route_identity, exact.route_identity),
    )
end

@testset "Should expose only an authenticated zero-field binding when conversion result admission succeeds" begin
    # Given: exact request, provider, asset, route, and true implementation capability
    request, route = conversion_binding_fixture()

    # When: the internal consumer boundary authenticates the complete provider result
    resolution = Kamerton._admit_conversion_binding_result(
        request,
        request,
        DATA_TYPE_TEST_PROVIDER_IDENTITY,
        DATA_TYPE_TEST_PROVIDER_IDENTITY,
        route,
    )

    # Then: its opaque binding has no caller-authored identity fields or public constructor
    @test resolution.refusal === nothing
    @test request.source_dtype === Kamerton.FP64
    @test request.destination_dtype === Kamerton.FP32
    @test resolution.value.resolved_route_identity === route
    @test resolution.value.exact_request_echo === request
    @test resolution.value.provider_identity == DATA_TYPE_TEST_PROVIDER_IDENTITY
    @test fieldcount(typeof(resolution.value.binding)) == 0
    @test :DataTypeBinding ∉ names(Kamerton)
    @test :ResolvedConversionRouteIdentity ∉ names(Kamerton)
    @test_throws MethodError typeof(resolution.value.binding)()
end

# Named mutation rows separate fixture construction from each executed behavior.
const CONVERSION_BINDING_MUTATIONS = let
    request, exact_route = conversion_binding_fixture()
    route = exact_route.route_identity
    (
        (
            "request-source-dtype",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                Kamerton._ConversionBindingRequest(Kamerton.BF16, Kamerton.FP32),
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                exact_route,
            ),
        ),
        (
            "request-destination-dtype",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                Kamerton._ConversionBindingRequest(Kamerton.FP64, Kamerton.BF16),
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                exact_route,
            ),
        ),
        (
            "provider-identity",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                "substituted.provider",
                exact_route,
            ),
        ),
        (
            "asset-source-path",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                mutated_route_identity(
                    asset_identity = Kamerton._ScalarConversionAssetIdentity(
                        "substituted.json",
                    ),
                ),
            ),
        ),
        (
            "route-id",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                mutated_route_identity(
                    route_identity = Kamerton._ScalarConversionRouteIdentity(
                        :fp64_to_fp32_via_bf16,
                        route.source_dtype,
                        route.destination_dtype,
                        route.rounding,
                    ),
                ),
            ),
        ),
        (
            "route-source-dtype",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                mutated_route_identity(
                    route_identity = Kamerton._ScalarConversionRouteIdentity(
                        route.route_id,
                        Kamerton.FP32,
                        route.destination_dtype,
                        route.rounding,
                    ),
                ),
            ),
        ),
        (
            "route-destination-dtype",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                mutated_route_identity(
                    route_identity = Kamerton._ScalarConversionRouteIdentity(
                        route.route_id,
                        route.source_dtype,
                        Kamerton.BF16,
                        route.rounding,
                    ),
                ),
            ),
        ),
        (
            "route-rounding",
            () -> Kamerton._admit_conversion_binding_result(
                request,
                request,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                DATA_TYPE_TEST_PROVIDER_IDENTITY,
                mutated_route_identity(
                    route_identity = Kamerton._ScalarConversionRouteIdentity(
                        route.route_id,
                        route.source_dtype,
                        route.destination_dtype,
                        :toward_zero,
                    ),
                ),
            ),
        ),
    )
end

@testset "Should reject each conversion binding field when provider evidence is mutated [$case_id]" for (
        case_id,
        admission,
    ) in CONVERSION_BINDING_MUTATIONS
    # Given: one otherwise exact provider result with a single mutated consumed field

    # When: complete result authentication precedes capability construction
    authentication = admission

    # Then: no opaque conversion authority is returned
    @test_throws DataTypeError authentication()
end

@testset "Should reject missing conversion binding material when result admission is attempted [$case_id]" for (
        case_id,
        admission,
    ) in let
        request, route = conversion_binding_fixture()
        (
            (
                "missing-request",
                () -> Kamerton._admit_conversion_binding_result(
                    nothing,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    route,
                ),
            ),
            (
                "missing-echo",
                () -> Kamerton._admit_conversion_binding_result(
                    request,
                    nothing,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    route,
                ),
            ),
            (
                "missing-provider",
                () -> Kamerton._admit_conversion_binding_result(
                    request,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    nothing,
                    route,
                ),
            ),
            (
                "missing-route",
                () -> Kamerton._admit_conversion_binding_result(
                    request,
                    request,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    DATA_TYPE_TEST_PROVIDER_IDENTITY,
                    nothing,
                ),
            ),
        )
    end
    # Given: one partial conversion provider response

    # When: the consumer boundary attempts complete admission
    authentication = admission

    # Then: partial material fails without a binding result
    @test_throws DataTypeError authentication()
end

@testset "Should refuse every unnamed conversion tuple when route resolution is requested [$case_id]" for (
    case_id,
    source_dtype,
    destination_dtype,
) in (
    ("via-fp32-bf16", Kamerton.FP32, Kamerton.BF16),
    ("fp64-fp16", Kamerton.FP64, Kamerton.FP16),
    ("identity-fp64", Kamerton.FP64, Kamerton.FP64),
)
    # Given: a complete request tuple not named by the frozen direct-route asset
    request = Kamerton._ConversionBindingRequest(source_dtype, destination_dtype)

    # When: the provider resolves only exact asset-derived tuples
    resolution = Kamerton._resolve_conversion_binding(
        request;
        provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
    )

    # Then: no fallback or caller-authored route identity is invented
    @test resolution.value === nothing
    @test resolution.refusal.reason_code === :conversion_tuple_unsupported
end

@testset "Should reject forged authority when an operation consumes a data-type binding [$case_id]" for (
        case_id,
        operation,
    ) in let
        conversion_binding = authenticated_conversion_binding(Kamerton.FP32)
        finite_binding = authenticated_finite_validation_binding(Kamerton.FP64)
        forged_conversion =
            typeof(conversion_binding)(Kamerton._DATA_TYPE_BINDING_ADMISSION_TOKEN)
        (
            ("missing-conversion", () -> convert_scalar(1.0, nothing)),
            ("wrong-conversion-variant", () -> convert_scalar(1.0, finite_binding)),
            ("unregistered-conversion", () -> convert_scalar(1.0, forged_conversion)),
            ("missing-finite", () -> validate_finite(1.0, nothing)),
            ("wrong-finite-variant", () -> validate_finite(1.0, conversion_binding)),
        )
    end
    # Given: a missing, wrong-variant, or directly constructed unregistered binding

    # When: the facade operation authenticates authority before numeric work
    execution = operation

    # Then: forged authority fails as a data-type authentication error
    @test_throws DataTypeError execution()
end

@testset "Should reject direct capability construction when the admission token is not internal" begin
    # Given: one valid binding type and a freshly caller-minted token object
    binding = authenticated_conversion_binding(Kamerton.FP32)
    substituted_token = Kamerton._DataTypeBindingAdmissionToken()

    # When: a caller attempts to bypass provider-result authentication
    construction = () -> typeof(binding)(substituted_token)

    # Then: token identity prevents direct authority construction
    @test_throws DataTypeError construction()
end
