const _COMPLETED_RESET_MUTATION_STATE_CASES = (
    (
        case_id = "reset-plan-not-advisory",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                false,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                plan.selections,
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-empty-selection-roster",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                (),
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-configuration-identity",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                "0"^64,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                plan.selections,
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-inspection-identity",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                "invalid",
                plan.policy_identity_sha256,
                plan.selections,
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-policy-identity",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                "invalid",
                plan.selections,
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-unsorted-selections",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture(blockwise_q8 = true)
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                reverse(plan.selections),
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-duplicate-selection",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                (plan.selections[1], plan.selections[1]),
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "reset-plan-outside-model",
        rule = :input_authentication,
        request = () -> begin
            request = completed_reset_fixture()
            plan = request.reset_plan
            changed = DiagnosticResetPlan(
                true,
                plan.configuration_sha256,
                plan.inspection_identity_sha256,
                plan.policy_identity_sha256,
                (DiagnosticNeuronCoordinate(0, 3),),
            )
            completed_reset_replace_request(request; reset_plan = changed)
        end,
    ),
    (
        case_id = "ledger-selected-advance",
        rule = :ledger_advance,
        request = () -> begin
            request = completed_reset_fixture()
            after = completed_reset_after(request)
            ledger = after.ledger
            changed = CompletedResetLedgerSnapshot(
                ledger.initialization_identity_sha256,
                (CompletedResetLedgerEntrySnapshot(0, 1, 2),),
                ledger.canonical_payload,
                ledger.payload_sha256,
            )
            completed_reset_replace_request(
                request;
                after = completed_reset_replace_state(after; ledger = changed),
            )
        end,
    ),
    (
        case_id = "ledger-generation-domain",
        rule = :ledger_domain,
        request = () -> begin
            request = completed_reset_fixture()
            after = completed_reset_after(request)
            ledger = after.ledger
            changed = CompletedResetLedgerSnapshot(
                ledger.initialization_identity_sha256,
                (CompletedResetLedgerEntrySnapshot(0, 1, 0),),
                ledger.canonical_payload,
                ledger.payload_sha256,
            )
            completed_reset_replace_request(
                request;
                after = completed_reset_replace_state(after; ledger = changed),
            )
        end,
    ),
    (
        case_id = "material-replay-inventory",
        rule = :material_replay,
        request = () -> completed_reset_replace_request(
            completed_reset_fixture();
            material_replay = CompletedResetTestMaterialReplay(()),
        ),
    ),
    (
        case_id = "q8-replayed-image",
        rule = :q8_moment_image,
        request = () -> begin
            replay = CompletedResetTestQ8Replay(mode = :changed_image)
            completed_reset_fixture(blockwise_q8 = true, q8_replay = replay)
        end,
    ),
    (
        case_id = "q8-replay-representation",
        rule = :q8_moment_replay,
        request = () -> begin
            replay = CompletedResetTestQ8Replay(mode = :wrong_representation)
            completed_reset_fixture(blockwise_q8 = true, q8_replay = replay)
        end,
    ),
    (
        case_id = "selected-parameter-material",
        rule = :selected_parameter_material,
        request = () -> begin
            request = completed_reset_fixture()
            plan = plan_parameter_shapes(request.configuration.model_configuration)
            index = completed_reset_parameter_index(request, :block_up_projection_weight)
            after = completed_reset_after(request)
            parameter = after.parameters[index]
            selected_index =
                something(findfirst(completed_reset_selected(plan[index], 1)))
            payload = completed_reset_mutate_payload(
                parameter.parameter,
                selected_index,
                9.0f0,
            )
            parameter = completed_reset_replace_parameter(parameter; values = payload)
            completed_reset_replace_request(
                request;
                after = completed_reset_with_parameter(after, index, parameter),
            )
        end,
    ),
    (
        case_id = "snapshot-schema-authority",
        rule = :snapshot_authority,
        request = () -> begin
            request = completed_reset_fixture()
            before = completed_reset_replace_state(
                completed_reset_before(request);
                schema = "unregistered",
            )
            completed_reset_replace_request(request; before = before)
        end,
    ),
    (
        case_id = "q8-negative-zero-scale",
        rule = :snapshot_finite_domain,
        request = () -> begin
            request = completed_reset_fixture(blockwise_q8 = true)
            before = completed_reset_before(request)
            index = completed_reset_q8_parameter_index(request)
            parameter = before.parameters[index]
            moment = completed_reset_mutate_q8_scale(parameter.first_moment, 1, -0.0f0)
            parameter = completed_reset_replace_parameter(parameter; first = moment)
            completed_reset_replace_request(
                request;
                before = completed_reset_with_parameter(before, index, parameter),
            )
        end,
    ),
    (
        case_id = "snapshot-parameter-inventory",
        rule = :snapshot_inventory,
        request = () -> begin
            request = completed_reset_fixture()
            before = completed_reset_before(request)
            parameter = completed_reset_replace_parameter(
                before.parameters[1];
                name = "forged.parameter",
            )
            completed_reset_replace_request(
                request;
                before = completed_reset_with_parameter(before, 1, parameter),
            )
        end,
    ),
    (
        case_id = "snapshot-parameter-payload-digest",
        rule = :snapshot_payload,
        request = () -> begin
            request = completed_reset_fixture()
            before = completed_reset_before(request)
            parameter = before.parameters[1]
            payload = CompletedResetBinary32Payload(parameter.parameter.bits, "0"^64)
            parameter = completed_reset_replace_parameter(parameter; values = payload)
            completed_reset_replace_request(
                request;
                before = completed_reset_with_parameter(before, 1, parameter),
            )
        end,
    ),
    (
        case_id = "q8-zero-scale-nonzero-codes",
        rule = :snapshot_representation,
        request = () -> begin
            request = completed_reset_fixture(blockwise_q8 = true)
            before = completed_reset_before(request)
            index = completed_reset_q8_parameter_index(request)
            parameter = before.parameters[index]
            moment = completed_reset_mutate_q8_scale(parameter.first_moment, 1, 0.0f0)
            parameter = completed_reset_replace_parameter(parameter; first = moment)
            completed_reset_replace_request(
                request;
                before = completed_reset_with_parameter(before, index, parameter),
            )
        end,
    ),
    (
        case_id = "untouched-parameter-element",
        rule = :untouched_parameter,
        request = () -> completed_reset_fixture(tamper_untouched = true),
    ),
)

@testset "Should fire every completed-reset rule when proofs have adjacent mutations" begin
    mutation_cases =
        (_COMPLETED_RESET_MUTATION_EVENT_CASES..., _COMPLETED_RESET_MUTATION_STATE_CASES...)

    # Given: one stable adjacent mutation for every rule in the closed production census
    # When: the declared cases execute their operations
    # Then: fire every completed-reset rule when proofs have adjacent mutations
    @test length(unique(case.case_id for case in mutation_cases)) == length(mutation_cases)
    @test Set(case.rule for case in mutation_cases) ==
          Set(Kamerton._COMPLETED_RESET_FAILURE_RULES)
    @test_throws ErrorException Kamerton._completed_reset_failure(
        :unregistered_rule,
        "must not escape the closed census",
    )

    for case in mutation_cases
        @testset "Should fire $(case.rule) [$(case.case_id)] when proof is mutated" begin
            # Given: one successfully constructed proof carrying exactly the adjacent mutation
            request = case.request()

            # When: the otherwise valid completed-reset proof crosses its trust boundary
            error = captured_test_failure() do
                validate_completed_reset(request)
            end

            # Then: the exact stable semantic rule is the only public refusal
            @test error isa DiagnosticError
            if error isa DiagnosticError
                @test error.code === case.rule
                @test error.error_id == "diagnostics.completed_reset.$(case.rule)"
            end
        end
    end
end
@testset "Should preserve binary32 hash domains when completed-reset images are $id" for (
    id,
    bits,
) in (
    ("empty", UInt32[]),
    ("signed-zero-and-subnormal", UInt32[0, 0x80000000, 1, 0x80000001]),
    ("finite-extremes", UInt32[0x3f800000, 0xbf800000, 0x7f7fffff]),
)
    # Given: explicitly encoded little-endian images and the domain-separated slice prefix
    bytes =
        UInt8[UInt8((value >> shift) & 0xff) for value in bits for shift in (0, 8, 16, 24)]
    prefix = "kamerton.neuron-reset-slice/v1\0block.000000.up_projection.weight\0fp32\0$(length(bits))\0"
    # When: both existing completed-reset digest entry points feed the shared byte encoder
    plain = Kamerton._completed_reset_hash_binary32(bits)
    slice = Kamerton._completed_reset_hash_slice("block.000000.up_projection.weight", bits)
    # Then: raw bytes and the prefixed domain remain independently authenticated
    @test plain == bytes2hex(sha256(bytes))
    @test slice == bytes2hex(sha256(vcat(collect(codeunits(prefix)), bytes)))
    @test plain != slice
end
