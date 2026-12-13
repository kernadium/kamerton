@testset "Should validate every postcondition when a binary32 reset completed exactly" begin
    # Given: independently captured before/after state, event, ledger, and replayed material
    request = completed_reset_fixture()

    # When: diagnostics authenticates the complete completed-reset transaction
    receipt = validate_completed_reset(request)

    # Then: one exact selection and both generation identities are proven
    @test receipt.validated_selection_count == 1
    @test receipt.pre_parameter_generation_id == "1"^64
    @test receipt.post_parameter_generation_id == "2"^64
end

@testset "Should refuse forged ordinary authentication when reset-slice digest is retained" begin
    # Given: replayed fp32 bytes whose ordinary payload digest was validly recomputed
    request = completed_reset_fixture()
    request = completed_reset_replace_request(
        request;
        material_replay = completed_reset_forged_material_replay(request),
    )

    # When: diagnostics independently derives the frozen parameter-domain digest
    error = captured_test_failure() do
        validate_completed_reset(request)
    end

    # Then: ordinary payload authentication cannot forge the retained event commitment
    @test error isa DiagnosticError
    @test error.code === :material_replay
    @test occursin("domain-separated event digest", error.message)
end

@testset "Should refuse replayed payload when its graph-plan extent is not exact" begin
    # Given: an otherwise authenticated replay with one additional fp32 element
    request = completed_reset_fixture()
    request = completed_reset_replace_request(
        request;
        material_replay = completed_reset_wrong_extent_replay(request),
    )

    # When: diagnostics checks the replay against the exact parameter-shape plan
    error = captured_test_failure() do
        validate_completed_reset(request)
    end

    # Then: a self-consistent ordinary payload cannot enlarge the selected row
    @test error isa DiagnosticError
    @test error.code === :material_replay
end

@testset "Should map IO failure when snapshot capture crosses its boundary" begin
    # Given: an otherwise valid request whose snapshot source reports a Julia IO failure
    request = completed_reset_replace_request(
        completed_reset_fixture();
        before = CompletedResetIoFailureSource(),
    )

    # When: completed-reset validation crosses the snapshot-source boundary
    error = captured_test_failure() do
        validate_completed_reset(request)
    end

    # Then: the stable authentication refusal replaces the implementation exception
    @test error isa DiagnosticError
    @test error.code === :input_authentication
    @test error.error_id == "diagnostics.completed_reset.input_authentication"
end

@testset "Should validate q8 images when a hybrid reset completed exactly" begin
    # Given: mixed nonzero q8 blocks and two selections sharing reset blocks
    replay = CompletedResetTestQ8Replay()
    request = completed_reset_fixture(blockwise_q8 = true, q8_replay = replay)

    # When: completed-reset validation independently replays every q8 moment image
    receipt = validate_completed_reset(request)

    # Then: four matrices and both moments prove masks, block identity, and tail handling
    @test receipt.validated_selection_count == 2
    @test length(replay.requests) == 8
    @test replay.untouched_blocks_exact[]
    @test all(replay.requests) do replay_request
        scales =
            reinterpret.(Float32, collect(something(replay_request.before.scales).bits))
        codes = something(replay_request.before.codes).bytes
        all(>(0.0f0), scales) && length(unique(codes)) > 2
    end
    plan = plan_parameter_shapes(request.configuration.model_configuration)
    for replay_request in replay.requests
        descriptor = only(
            filter(
                candidate ->
                    candidate.name.canonical_name ==
                    replay_request.parameter.name.canonical_name,
                plan,
            ),
        )
        expected = falses(Int(descriptor.shape.checked_element_count))
        for intermediate in (1, 2)
            expected .|= completed_reset_selected(descriptor, intermediate)
        end
        @test Tuple(expected) == replay_request.selected_elements
    end
    @test count(
        replay_request -> !any(replay_request.selected_elements),
        replay.requests,
    ) == 2
    up_request = only(
        filter(replay.requests) do replay_request
            replay_request.parameter.graph_role === :block_up_projection_weight &&
                replay_request.moment_kind === :first
        end,
    )
    @test count(identity, up_request.selected_elements[1:256]) == 128
    down_request = only(
        filter(replay.requests) do replay_request
            replay_request.parameter.graph_role === :block_down_projection_weight &&
                replay_request.moment_kind === :first
        end,
    )
    @test length(down_request.selected_elements) % 256 == 64
    @test any(down_request.selected_elements[(end-63):end])
end

@testset "Should map to DiagnosticError when completed-reset DTO integers are oversized" begin
    # Given: the completed reset action and its original source authorities.
    payload = completed_reset_payload((0.0f0,))
    moment = CompletedResetMomentSnapshot("binary32", payload, nothing, nothing)
    maximum_uint = big(typemax(UInt64)) + 1
    maximum_int = big(typemax(Int)) + 1
    for (case_id, constructor) in (
        (
            "binary32-bit-image",
            () -> CompletedResetBinary32Payload((big(typemax(UInt32)) + 1,), "0"^64),
        ),
        ("byte-image", () -> CompletedResetBytePayload((big(typemax(UInt8)) + 1,), "0"^64)),
        (
            "parameter-dimension",
            () -> CompletedResetParameterSnapshot(
                "p",
                (maximum_uint,),
                payload,
                moment,
                moment,
            ),
        ),
        (
            "cohort-update-count",
            () -> CompletedResetCohortSnapshot(payload, payload, maximum_uint),
        ),
        ("ledger-block", () -> CompletedResetLedgerEntrySnapshot(maximum_int, 0, 1)),
        ("ledger-intermediate", () -> CompletedResetLedgerEntrySnapshot(0, maximum_int, 1)),
        ("ledger-generation", () -> CompletedResetLedgerEntrySnapshot(0, 0, maximum_int)),
        (
            "event-block",
            () -> CompletedResetEventSliceSnapshot(
                maximum_int,
                0,
                0,
                1,
                "a"^64,
                "b"^64,
                "c"^64,
            ),
        ),
        (
            "event-intermediate",
            () -> CompletedResetEventSliceSnapshot(
                0,
                maximum_int,
                0,
                1,
                "a"^64,
                "b"^64,
                "c"^64,
            ),
        ),
        (
            "event-cohort",
            () -> CompletedResetEventSliceSnapshot(
                0,
                0,
                maximum_uint,
                1,
                "a"^64,
                "b"^64,
                "c"^64,
            ),
        ),
        (
            "event-generation",
            () -> CompletedResetEventSliceSnapshot(
                0,
                0,
                0,
                maximum_int,
                "a"^64,
                "b"^64,
                "c"^64,
            ),
        ),
    )
        @testset "Should map $case_id when completed-reset integer is oversized" begin
            # Given: one public completed-reset DTO conversion just beyond its integer range

            # When: the exported constructor checks the caller-owned integer
            error = captured_test_failure() do
                constructor()
            end

            # Then: no raw narrowing exception crosses the DTO boundary
            @test error isa DiagnosticError
        end
    end
    # When: each constructor receives an integer beyond the declared DTO width.
    # Then: the typed diagnostic boundary refuses narrowing without leaking a raw conversion error.
end

const _COMPLETED_RESET_MUTATION_EVENT_CASES = (
    (
        case_id = "binary32-selected-moment-nonzero",
        rule = :binary32_moment_image,
        request = () -> begin
            request = completed_reset_fixture()
            plan = plan_parameter_shapes(request.configuration.model_configuration)
            index = completed_reset_parameter_index(request, :block_up_projection_weight)
            after = completed_reset_after(request)
            parameter = after.parameters[index]
            selected_index =
                something(findfirst(completed_reset_selected(plan[index], 1)))
            payload = completed_reset_mutate_payload(
                something(parameter.first_moment.binary32),
                selected_index,
                0.25f0,
            )
            moment = completed_reset_replace_moment(
                parameter.first_moment;
                binary32 = payload,
            )
            parameter = completed_reset_replace_parameter(parameter; first = moment)
            completed_reset_replace_request(
                request;
                after = completed_reset_with_parameter(after, index, parameter),
            )
        end,
    ),
    (
        case_id = "cohort-update-count-changed",
        rule = :cohort_inventory,
        request = () -> begin
            request = completed_reset_fixture()
            after = completed_reset_after(request)
            cohorts = after.cohorts
            changed = CompletedResetCohortSnapshot(
                cohorts.first_beta_product,
                cohorts.second_beta_product,
                cohorts.update_count + 1,
            )
            completed_reset_replace_request(
                request;
                after = completed_reset_replace_state(after; cohorts = changed),
            )
        end,
    ),
    (
        case_id = "selected-cohort-product-not-one",
        rule = :cohort_values,
        request = () -> begin
            request = completed_reset_fixture()
            after = completed_reset_after(request)
            cohorts = after.cohorts
            event = something(after.last_reset_event)
            index = Int(event.selected_slices[1].update_cohort_ordinal) + 1
            first = completed_reset_mutate_payload(
                cohorts.first_beta_product,
                index,
                0.5f0,
            )
            changed = CompletedResetCohortSnapshot(
                first,
                cohorts.second_beta_product,
                cohorts.update_count,
            )
            completed_reset_replace_request(
                request;
                after = completed_reset_replace_state(after; cohorts = changed),
            )
        end,
    ),
    (
        case_id = "event-action-identity",
        rule = :event_action_identity,
        request = () ->
            completed_reset_mutate_event(completed_reset_fixture(); action = "a"^64),
    ),
    (
        case_id = "event-cohort-ordinal",
        rule = :event_cohort_binding,
        request = () -> begin
            request = completed_reset_fixture()
            slice =
                something(completed_reset_after(request).last_reset_event).selected_slices[1]
            completed_reset_mutate_event_slice(
                request,
                1;
                cohort = slice.update_cohort_ordinal + UInt64(1),
            )
        end,
    ),
    (
        case_id = "event-cohort-distinctness",
        rule = :event_cohort_binding,
        request = () -> begin
            request = completed_reset_fixture(blockwise_q8 = true)
            slices =
                something(completed_reset_after(request).last_reset_event).selected_slices
            completed_reset_mutate_event_slice(
                request,
                2;
                cohort = slices[1].update_cohort_ordinal,
            )
        end,
    ),
    (
        case_id = "event-pre-generation-binding",
        rule = :event_generation_binding,
        request = () -> completed_reset_mutate_event(
            completed_reset_fixture();
            pre_generation = "3"^64,
        ),
    ),
    (
        case_id = "event-post-generation-binding",
        rule = :event_generation_binding,
        request = () -> completed_reset_mutate_event(
            completed_reset_fixture();
            post_generation = "3"^64,
        ),
    ),
    (
        case_id = "event-generation-unchanged",
        rule = :event_generation_binding,
        request = () -> completed_reset_fixture(unchanged_generation = true),
    ),
    (
        case_id = "event-parameter-seed-binding",
        rule = :event_plan_binding,
        request = () -> completed_reset_mutate_event(
            completed_reset_fixture();
            seed = "0x0000000000000008",
        ),
    ),
    (
        case_id = "event-policy-binding",
        rule = :event_plan_binding,
        request = () ->
            completed_reset_mutate_event(completed_reset_fixture(); policy = "a"^64),
    ),
    (
        case_id = "event-empty-selection-roster",
        rule = :event_plan_binding,
        request = () ->
            completed_reset_mutate_event(completed_reset_fixture(); slices = ()),
    ),
    (
        case_id = "event-slice-digest",
        rule = :event_slice_digest,
        request = () -> completed_reset_mutate_event_slice(
            completed_reset_fixture(),
            1;
            up_sha = "invalid",
        ),
    ),
    (
        case_id = "event-slice-coordinate",
        rule = :event_slice_inventory,
        request = () -> completed_reset_mutate_event_slice(
            completed_reset_fixture(),
            1;
            intermediate = 0,
        ),
    ),
)
