# Memory that XLA plans for the compiled CPU programs. Nothing is executed here.

function _compiled_program_plan(program)
    statistics = Ref{Reactant.MLIR.API.JLCompiledMemoryStats}()
    GC.@preserve program Reactant.MLIR.API.PjRtLoadedExecutableGetCompiledMemoryStats(
        program.exec.exec,
        statistics,
    )
    optimized = join(string.(Reactant.XLA.get_hlo_modules(program.exec)), "\n")
    return (;
        working_bytes = Int(statistics[].temp_size_in_bytes),
        subtraction_count = length(collect(eachmatch(r"= \S+ subtract\(", optimized))),
    )
end

@testset "Should plan no second copy of a stored activation when the CPU forward pass and training step compile" begin
    # Given: two blocks whose widest layer has 128 columns, and a batch of 1,024 rows, so that
    # activations and not weights decide the size of the working memory.
    backend = REACTANT_EXTENSION.ReactantComputeBackend("cpu")
    rows, block_count, widest_layer = 1024, 2, 128
    fixture = _train_test_fixture(
        :adamw32;
        output_bias = false,
        model_width = 64,
        intermediate_width = widest_layer,
        batch_size = rows,
    )
    forward_configuration = ConfigurationRecord(;
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = fixture.model,
        workload_configuration = WorkloadConfiguration(;
            batch_size = UInt64(rows),
            loss_identity = nothing,
        ),
        optimizer_configuration = nothing,
        execution_configuration = declared_reactant_test_execution(
            "reactant_project_owned_cpu_optimizer",
        ),
    )

    # When: the loaded owners compile the programs that forward and training sessions run.
    predictor =
        Kamerton.compute_load_prediction(backend, forward_configuration, fixture.params)
    forward = _compiled_program_plan(predictor.executable)
    training = _compiled_program_plan(
        Kamerton.compute_prepare_training_step!(
            _train_load_owner(backend, fixture),
            OptimizerFreezeSelection(fixture.model),
        ),
    )

    # Then: the stores subtract nothing; the two subtractions per block belong to the sigmoid.
    @test forward.subtraction_count <= 2 * block_count
    # XLA plans 3.2 Float32 arrays of the widest layer for the forward pass and 22.5 for the
    # training step. The limits round that up to whole arrays, so neither program has room for
    # one more Float32 copy of the widest activation.
    widest_f32_array = rows * widest_layer * sizeof(Float32)
    @test forward.working_bytes < 4 * widest_f32_array
    @test training.working_bytes < 23 * widest_f32_array
end
