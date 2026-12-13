# Shared graph evaluation helpers for six-scenario BF16 calibrated tests.
isdefined(@__MODULE__, :INITIALIZATION_REPOSITORY_ROOT) ||
    (const INITIALIZATION_REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "../../../../..")))
isdefined(@__MODULE__, :CALIBRATED_GRAPH_PHASES) ||
    include("calibrated_graph_test_support.jl")

function _suite_matrix_from_view(
    view::TensorView,
    ::Type{T},
) where {T<:Union{Float32,Core.BFloat16}}
    rows, cols = size(view)
    return T[
        Kamerton.compute_cast_scalar(T, Float32(view[row, col])) for
        row = 1:rows, col = 1:cols
    ]
end

function _suite_encode_matrix_record(
    name::String,
    matrix::AbstractMatrix{T},
) where {T<:Union{Float32,Core.BFloat16}}
    rows, cols = size(matrix)
    flat = Kamerton.row_major_from_matrix(matrix)
    dtype = T === Float32 ? Kamerton.FP32 : Kamerton.BF16
    return TensorRecord(;
        name,
        dtype,
        shape = (UInt64(rows), UInt64(cols)),
        payload = collect(reinterpret(UInt8, flat)),
    )
end

function _suite_load_graph_sources(fixture, backend)
    core = Kamerton
    execution = calibrated_execution_for_backend(backend)
    cfg = core._runner_selftest_configuration(fixture.context, fixture.source, execution)
    param_role =
        fixture.phase == "phase01" ? "initial_parameters" :
        fixture.phase * "_starting_parameters"
    inputs = Tuple(
        core._runner_selftest_payload(
            fixture.context,
            fixture.source.artifacts[role],
            name,
        ) for (role, name) in (
            (param_role, "parameters"),
            ("logical_input", "input"),
            ("logical_target", "target"),
        )
    )
    return cfg, core._runner_graph_sources(cfg, inputs)
end

function _suite_collect_forward_records(backend, forward_output)
    records = TensorRecord[]
    for (idx, block_output) in enumerate(forward_output.block_outputs)
        prefix = Kamerton._block_prefix(idx - 1)
        push!(
            records,
            _suite_encode_matrix_record(
                prefix * "normalized",
                Kamerton.backend_to_host(backend, block_output.normalized),
            ),
        )
        push!(
            records,
            _suite_encode_matrix_record(
                prefix * "gate_projection",
                Kamerton.backend_to_host(backend, block_output.gate_projection),
            ),
        )
        push!(
            records,
            _suite_encode_matrix_record(
                prefix * "next_residual_stream",
                Kamerton.backend_to_host(backend, block_output.next_residual_stream),
            ),
        )
    end
    push!(
        records,
        _suite_encode_matrix_record(
            "final_normalization.normalized",
            Kamerton.backend_to_host(backend, forward_output.final_normalization),
        ),
    )
    push!(
        records,
        _suite_encode_matrix_record(
            "output",
            Kamerton.backend_to_host(backend, forward_output.output),
        ),
    )
    return Tuple(records)
end

function _suite_class_onehot(class_indices::AbstractVector{UInt32}, num_classes::Int)
    all(value -> Int(value) < num_classes, class_indices) ||
        throw(OperatorError(:invalid_class_index, "target class index out of bounds"))
    classes = reshape(UInt32(0):UInt32(num_classes-1), 1, :)
    return Float32.(reshape(class_indices, :, 1) .== classes)
end

function _suite_prepare_target(backend, model, target_view)
    if target_view isa TensorView{UInt32}
        classes = UInt32[target_view[idx] for idx = 1:length(target_view)]
        onehot = _suite_class_onehot(classes, Int(model.output_width))
        return Kamerton.backend_array(backend, onehot), Val(:softmax_cross_entropy)
    end
    target_host = _suite_matrix_from_view(target_view, Core.BFloat16)
    return Kamerton.backend_array(backend, target_host), Val(:mse)
end

function _suite_collect_backward_records(backend, model, bwd)
    loss_f32 = Float32(only(Kamerton.backend_to_host(backend, bwd.loss)))
    bwd_records = (
        TensorRecord(;
            name = "loss",
            dtype = Kamerton.FP32,
            shape = (),
            payload = collect(reinterpret(UInt8, Float32[loss_f32])),
        ),
        _suite_encode_matrix_record(
            "input_gradient",
            Kamerton.backend_to_host(backend, bwd.input_gradient),
        ),
    )
    grad_records = Kamerton.compute_gradient_records(
        model,
        Kamerton.compute_parameters_to_host(backend, bwd.param_gradients),
    )
    return bwd_records, grad_records
end

function _suite_roundtrip_activation_cache(backend, cfg, cache)
    host_cache = Kamerton.compute_activation_cache_to_host(backend, cache)
    records = Kamerton.compute_activation_cache_records(host_cache)
    digest = Kamerton.compute_activation_cache_digest(records)
    bytes = write_tensor_pack(records)
    decoded = read_tensor_pack(
        bytes;
        expected_sha256 = digest,
        resource_budget = TensorPackResourceBudget(;
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = max(1, length(records)),
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
    restored =
        Kamerton.compute_restore_activation_cache(cfg, decoded; expected_digest = digest)
    return Kamerton.compute_place_activation_cache(backend, restored)
end

function _suite_eval_forward(backend, params, input_dev, rms_eps::Float32, use_cache::Bool)
    fwd_fn =
        use_cache ?
        (p, x) -> Kamerton.compute_graph_forward_with_cache(backend, p, x, rms_eps) :
        (p, x) -> Kamerton.compute_graph_forward(backend, p, x, rms_eps)
    fwd_step = Kamerton.backend_compile_step(backend, fwd_fn)
    return fwd_step(params, input_dev)
end

function _suite_eval_backward(
    backend,
    cfg,
    params,
    input_dev,
    fwd_out,
    target_dev,
    loss_kind,
    rms_eps::Float32,
    use_cache::Bool,
)
    use_cache || return Kamerton.compute_graph_backward(
        backend,
        params,
        input_dev,
        target_dev,
        loss_kind,
        rms_eps,
    )
    placed_cache = _suite_roundtrip_activation_cache(backend, cfg, fwd_out.cache)
    return Kamerton.compute_graph_backward_from_cache(
        backend,
        params,
        placed_cache,
        target_dev,
        loss_kind,
    )
end

function eval_calibrated_graph_phase(
    backend,
    roster::String,
    phase::String;
    include_backward::Bool = true,
    use_cache::Bool = false,
)
    fwd_fixture = calibrated_graph_fixture(roster, phase, "forward"; numeric_mode = "bf16")
    cfg, sources = _suite_load_graph_sources(fwd_fixture, backend)
    model = cfg.model_configuration
    params = Kamerton.compute_place_parameters(
        backend,
        Kamerton.compute_parameters_from_registry(model, sources.parameters),
    )
    input_dev = Kamerton.backend_array(
        backend,
        _suite_matrix_from_view(sources.input, Core.BFloat16),
    )
    rms_eps = Float32(model.rms_epsilon)
    fwd_out = _suite_eval_forward(backend, params, input_dev, rms_eps, use_cache)
    fwd_records = _suite_collect_forward_records(backend, fwd_out)
    obs_fwd = calibrated_graph_observation(fwd_fixture, (; records = fwd_records))
    exp_fwd_names =
        Set(record.name for record in calibrated_graph_fixture_records(fwd_fixture))
    if !include_backward
        return (;
            fwd_transport = calibrated_graph_phase_input(fwd_fixture, obs_fwd),
            bwd_transport = nothing,
            exp_fwd_names,
            exp_bwd_names = Set{String}(),
            fwd_fixture,
            obs_fwd,
        )
    end
    bwd_fixture = calibrated_graph_fixture(roster, phase, "backward"; numeric_mode = "bf16")
    target_dev, loss_kind = _suite_prepare_target(backend, model, sources.target)
    bwd = _suite_eval_backward(
        backend,
        cfg,
        params,
        input_dev,
        fwd_out,
        target_dev,
        loss_kind,
        rms_eps,
        use_cache,
    )
    bwd_records, grad_records = _suite_collect_backward_records(backend, model, bwd)
    products = (;
        records = fwd_records,
        backward_records = bwd_records,
        gradient_records = grad_records,
    )
    obs_bwd = calibrated_graph_observation(bwd_fixture, products)
    exp_bwd_names =
        Set(record.name for record in calibrated_graph_fixture_records(bwd_fixture))
    return (;
        fwd_transport = calibrated_graph_phase_input(fwd_fixture, obs_fwd),
        bwd_transport = calibrated_graph_phase_input(bwd_fixture, obs_bwd),
        exp_fwd_names,
        exp_bwd_names,
        fwd_fixture,
        obs_fwd,
    )
end

function _suite_corrupt_graph_forward_transport(phase_eval)
    records = collect(phase_eval.obs_fwd)
    bad_bytes = copy(Kamerton._payload_bytes(records[end]))
    bad_bytes[1:2] = UInt8[0x7f, 0x7f]
    records[end] = TensorRecord(;
        name = records[end].name,
        dtype = records[end].dtype,
        shape = records[end].shape,
        payload = bad_bytes,
    )
    return calibrated_graph_phase_input(phase_eval.fwd_fixture, Tuple(records))
end

function _suite_corrupt_optimizer_transport(opt_eval)
    bad = deepcopy(opt_eval.transport)
    orig_pack = hex2bytes(bad["candidate"]["payload_hex"])
    records = collect(
        read_tensor_pack(
            orig_pack;
            expected_sha256 = bad["candidate"]["sha256"],
            resource_budget = TensorPackResourceBudget(;
                maximum_file_byte_count = length(orig_pack),
                maximum_tensor_count = max(1, length(orig_pack) ÷ 32),
                maximum_total_payload_byte_count = length(orig_pack),
            ),
        ),
    )
    corrupt_bytes = copy(Kamerton._payload_bytes(records[1]))
    corrupt_bytes[1:4] = collect(reinterpret(UInt8, Float32[999.0f0]))
    records[1] = TensorRecord(;
        name = records[1].name,
        dtype = records[1].dtype,
        shape = records[1].shape,
        payload = corrupt_bytes,
    )
    bad["candidate"] = calibrated_optimizer_transport(write_tensor_pack(Tuple(records)))
    return bad
end
