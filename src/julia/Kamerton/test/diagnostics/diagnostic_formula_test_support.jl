using SHA

struct DiagnosticTestEngineSnapshot <: AbstractDiagnosticEngineSnapshot
    configuration_sha256::String
    generation_id::String
    identity_sha256::String
    parameters::Tuple{Vararg{DiagnosticNumericSeries}}
    gradients::Tuple{Vararg{DiagnosticNumericSeries}}
    losses::DiagnosticNumericSeries
    neurons::Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}
    layers::Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}
end

Kamerton.diagnostic_configuration_sha256(value::DiagnosticTestEngineSnapshot) =
    value.configuration_sha256
Kamerton.diagnostic_parameter_generation_id(value::DiagnosticTestEngineSnapshot) =
    value.generation_id
Kamerton.diagnostic_snapshot_identity(value::DiagnosticTestEngineSnapshot) =
    value.identity_sha256
Kamerton.diagnostic_parameter(value::DiagnosticTestEngineSnapshot, index::Int) =
    0 <= index < length(value.parameters) ? value.parameters[index+1] : nothing
Kamerton.diagnostic_parameter_gradient(value::DiagnosticTestEngineSnapshot, index::Int) =
    0 <= index < length(value.gradients) ? value.gradients[index+1] : nothing
Kamerton.diagnostic_per_sample_losses(value::DiagnosticTestEngineSnapshot) = value.losses
Kamerton.diagnostic_neuron_signal(
    value::DiagnosticTestEngineSnapshot,
    block::Int,
    signal::Symbol,
) = get(value.neurons, (block, signal), nothing)
Kamerton.diagnostic_layer_signal(
    value::DiagnosticTestEngineSnapshot,
    layer::Int,
    signal::Symbol,
) = get(value.layers, (layer, signal), nothing)

struct DiagnosticTestOptimizerSnapshot <: AbstractDiagnosticOptimizerSnapshot
    configuration_sha256::String
    generation_id::String
    identity_sha256::String
    states::Tuple{Vararg{DiagnosticOptimizerParameterSnapshot}}
    codebook::DiagnosticNumericSeries
end

Kamerton.diagnostic_configuration_sha256(value::DiagnosticTestOptimizerSnapshot) =
    value.configuration_sha256
Kamerton.diagnostic_parameter_generation_id(value::DiagnosticTestOptimizerSnapshot) =
    value.generation_id
Kamerton.diagnostic_snapshot_identity(value::DiagnosticTestOptimizerSnapshot) =
    value.identity_sha256
Kamerton.diagnostic_optimizer_variant(::DiagnosticTestOptimizerSnapshot) =
    :hybrid_blockwise_adamw8bit
Kamerton.diagnostic_first_moment_codebook(value::DiagnosticTestOptimizerSnapshot) =
    value.codebook
Kamerton.diagnostic_optimizer_parameter_state(
    value::DiagnosticTestOptimizerSnapshot,
    index::Int,
) = 0 <= index < length(value.states) ? value.states[index+1] : nothing

function diagnostic_test_configuration(;
    variant = :hybrid_blockwise_adamw8bit,
    loss_identity = :mean_squared_error,
    output_bias = false,
)
    return ConfigurationRecord(
        workload_configuration = WorkloadConfiguration(
            batch_size = 3,
            loss_identity = loss_identity,
        ),
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = ModelConfiguration(
            input_width = 2048,
            model_width = 2,
            intermediate_width = 2,
            block_count = 1,
            output_width = 2,
            output_bias = output_bias,
            rms_epsilon = 1.0e-6,
        ),
        optimizer_configuration = OptimizerConfiguration(
            variant_payload = OptimizerVariantPayload(),
            optimizer_variant = variant,
            learning_rate = 0.5,
            beta_one = 0.0,
            beta_two = 0.0,
            optimizer_epsilon = 1.0,
            weight_decay = 0.0,
        ),
        execution_configuration = ExecutionConfiguration(
            engine_id = "julia",
            backend_id = "cpu_blas",
            provider_id = "julia_project_owned_blas",
            configuration_id = "diagnostic_formula_kat",
            target_id = "native",
            device_id = "cpu",
            master_dtype = :fp32,
            compute_dtype = :fp32,
            accumulation_dtype = :fp32,
            storage_dtype = :fp32,
            materialization_permission = "none",
        ),
    )
end

function diagnostic_sparse(descriptor, pairs...)
    values = zeros(Float64, Int(descriptor.shape.checked_element_count))
    for (index, value) in pairs
        values[index+1] = value
    end
    return DiagnosticNumericSeries(values)
end

function diagnostic_formula_request(;
    loss_identity = :mean_squared_error,
    output_bias = false,
)
    configuration = diagnostic_test_configuration(
        loss_identity = loss_identity,
        output_bias = output_bias,
    )
    configuration_sha = configuration_sha256(serialize_configuration(configuration))
    plan = plan_parameter_shapes(configuration.model_configuration)
    parameters = Tuple(diagnostic_sparse(descriptor) for descriptor in plan)
    gradients = Tuple(diagnostic_sparse(descriptor) for descriptor in plan)
    parameter_values = collect(parameters)
    gradient_values = collect(gradients)
    parameter_values[1] = diagnostic_sparse(plan[1], 0 => 3.0, 1 => -4.0)
    parameter_values[3] = diagnostic_sparse(plan[3], 0 => 3.0, 1 => 4.0)
    parameter_values[5] = diagnostic_sparse(plan[5], 0 => 3.0, 2 => 4.0)
    parameter_values[6] = diagnostic_sparse(plan[6], 0 => 1.0, 1 => 2.0)
    gradient_values[1] = diagnostic_sparse(plan[1], 0 => 1.0, 1 => -3.0)
    gradient_values[3] = diagnostic_sparse(plan[3], 0 => 1.0)
    gradient_values[6] = diagnostic_sparse(plan[6], 0 => 1.0)
    if output_bias
        bias_index =
            findfirst(descriptor -> descriptor.graph_role === :output_projection_bias, plan)
        parameter_values[bias_index] = diagnostic_sparse(plan[bias_index], 0 => 12.0)
        gradient_values[bias_index] = diagnostic_sparse(plan[bias_index], 0 => 4.0)
    end
    matrix(values) = DiagnosticNumericMatrix(3, 2, values)
    engine = DiagnosticTestEngineSnapshot(
        configuration_sha,
        "diagnostic-formula-kat-generation",
        "a"^64,
        Tuple(parameter_values),
        Tuple(gradient_values),
        DiagnosticNumericSeries(
            loss_identity === :mean_squared_error ? (1.0, 2.0, 4.0) : (4.0, 1.0, 2.0),
        ),
        Dict(
            (0, :activation) => matrix((1.0, 0.0, 0.0, 0.0, 3.0, 0.0)),
            (0, :gradient) => matrix((2.0, 1.0, -2.0, 0.0, 1.0, -1.0)),
            (0, :gate_preactivation) => matrix((10.0, -10.0, 10.0, -10.0, 10.0, -10.0)),
        ),
        Dict(
            (0, :activation) => matrix((3.0, 4.0, 0.0, 0.0, 0.0, 0.0)),
            (0, :activation_gradient) => matrix((0.0, 0.0, 6.0, 8.0, 0.0, 0.0)),
            (1, :activation) => matrix((1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
            (1, :activation_gradient) => matrix((2.0, 2.0, 2.0, 2.0, 2.0, 2.0)),
        ),
    )
    states = DiagnosticOptimizerParameterSnapshot[]
    for (index, descriptor) in enumerate(plan)
        count = Int(descriptor.shape.checked_element_count)
        first =
            index == 1 ? diagnostic_sparse(descriptor, 0 => 1.0, 1 => 2.0, 2 => 2.0) :
            diagnostic_sparse(descriptor)
        second =
            index == 1 ? diagnostic_sparse(descriptor, 0 => 4.0) :
            diagnostic_sparse(descriptor)
        products = DiagnosticNumericSeries(fill(1.0, count))
        push!(
            states,
            DiagnosticOptimizerParameterSnapshot(
                first,
                second,
                products,
                products,
                index == 1,
            ),
        )
    end
    codebook = DiagnosticNumericSeries(Float64.(Kamerton._q8_codebooks()[1]))
    optimizer = DiagnosticTestOptimizerSnapshot(
        configuration_sha,
        engine.generation_id,
        "b"^64,
        Tuple(states),
        codebook,
    )
    return DiagnosticInspectionRequest(configuration, engine, optimizer)
end

function diagnostic_metric(inspection, level, primary, member, suffix)
    subject = DiagnosticSubjectId(level, primary, member)
    return only(
        filter(
            metric ->
                metric.subject_id == subject && endswith(metric.field.field_id, ".$suffix"),
            inspection.metrics,
        ),
    )
end

diagnostic_bits(metric) = Tuple(
    reinterpret(UInt64, value.number) for value in something(metric.raw_numbers).values
)

diagnostic_count(metric) = only(something(metric.raw_numbers).values).count

struct DiagnosticTestPolicy <: AbstractDiagnosticResetPolicy
    identity::String
    selections::Tuple{Vararg{DiagnosticNeuronCoordinate}}
end

Kamerton.diagnostic_policy_identity(value::DiagnosticTestPolicy) = value.identity
Kamerton.select_reset_coordinates(value::DiagnosticTestPolicy, ::DiagnosticInspection) =
    value.selections

function diagnostic_replace_metric(
    metric;
    subject = metric.subject_id,
    field = metric.field,
    disposition = metric.disposition,
    raw_numbers = metric.raw_numbers,
    provenance = metric.provenance,
    unavailable = metric.unavailable_reason,
    evaluation = metric.evaluation_identity_sha256,
)
    return DiagnosticMetric(
        subject,
        field,
        disposition,
        raw_numbers,
        provenance,
        unavailable,
        evaluation,
    )
end

function diagnostic_replace_inspection(
    inspection;
    registry = inspection.registry_version,
    configuration = inspection.configuration_sha256,
    snapshot = inspection.snapshot_identity_sha256,
    metrics = inspection.metrics,
    identity = inspection.inspection_identity_sha256,
)
    return DiagnosticInspection(registry, configuration, snapshot, metrics, identity)
end

function diagnostic_reseal_inspection(inspection, metrics)
    identity = Kamerton._diagnostic_inspection_identity(
        inspection.configuration_sha256,
        inspection.snapshot_identity_sha256,
        metrics,
    )
    return diagnostic_replace_inspection(inspection; metrics = metrics, identity = identity)
end

function diagnostic_rebind_subject(inspection, metric, subject)
    identity = Kamerton._diagnostic_evaluation_identity(
        inspection.configuration_sha256,
        inspection.snapshot_identity_sha256,
        subject,
        metric.field,
        metric.disposition,
        metric.raw_numbers,
        metric.provenance,
        metric.unavailable_reason,
    )
    return diagnostic_replace_metric(metric; subject = subject, evaluation = identity)
end

include("diagnostic_formula_assertion_support.jl")
