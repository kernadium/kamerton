# Developer isolated phases import canonical gradient bytes through private native products.
# They have no source-bound ordinary producer reports and are NOT standalone CLI qualification.
# Preserve these 13 checks; actual own-state chronology and public1-adv are separate.
if REACTANT_OPTIMIZER_TEST_BACKEND == "rocm"
    isdefined(@__MODULE__, :assert_calibrated_comparison_pass) ||
        include("../../calibrated/calibrated_graph_test_support.jl")
    include("q8_reset_tests.jl")
    include("../../optimizer/optimizer_freeze_checkpoint_tests.jl")
    @testset "Should preserve the GPU checkpoint when a q8 update is refused and frozen parameters are thawed" begin
        # Given: the declared ROCm execution and a real GPU observation.
        execution = calibrated_gpu_execution()
        context = REACTANT_EXTENSION._reactant_compute_observe_target(
            optimizer_test_record(; execution_configuration = execution),
        )
        # When: use that device for the refusal, retry, freeze and thaw sequence.
        @test context.observation.value == execution.device_id
        # Then: the helper compares the checkpoint bytes, parameter words and cohort ages.
        assert_optimizer_freeze_and_retry(
            context.backend,
            execution,
            :hybrid_blockwise_adamw8bit,
        )
    end

    @testset "Should report no evidence when ROCm master-weight updates lack a tolerance" begin
        # Given: the declared optimizer row and its authenticated reference inputs.
        core = Kamerton
        inventory = core._runner_read_selftest_inventory()
        context = core._runner_selftest_fixture_context(
            core._runner_selftest_inventory(inventory),
        )
        execution = calibrated_gpu_execution()
        selected = core._runner_selftest_selected_rows(execution, inventory)
        row = only(row for row in selected.rows if startswith(row["purpose"], "optimizer_"))
        # When: the native route applies every imported gradient in that row.
        result = assert_selftest_optimizer_no_evidence(
            context,
            row,
            execution,
            reactant_native_products_executor(),
        )
        # Then: exact beta products and update counts cannot stand in for a master-weight tolerance.
        @test result["verdict"] == "no_evidence"
    end

    @testset "Should independently judge ordinary Julia optimizer roles when authenticated native phase inputs execute" begin
        # Given: independent canonical reference assets and the actual ordinary native executor.
        core = Kamerton
        # When: each ordinary phase executes twice, then ONE existing canonical judge runs.
        results = assert_ordinary_optimizer_calibrated(
            reactant_native_products_executor(),
            calibrated_gpu_execution(),
        )
        # Then: own-route repeats stay exact and every role passes its canonical judgment.
        @test length(results) == 13
        println(
            "JULIA_ORDINARY_OPTIMIZER_COMPARISONS ",
            String(core._canonical_json(results)),
        )
    end
end
