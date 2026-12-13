# Test-only observation of one production train-step result, not a public export.
function ordinary_composed_incoming_cache(result)
    phase = result._phase
    cache = result.forward_result._cache
    phase.result === result.backward_result &&
    phase.parameter_generation === cache.parameter_generation &&
    phase.result.parameter_generation === phase.parameter_generation &&
    phase.source_state.parameter_generation_id ==
    phase.parameter_generation.parameter_generation_id ||
        throw(RunnerError(:snapshot_binding_failed, "composed incoming owners differ"))
    return phase, cache
end

ordinary_composed_observation_path(request_path) = request_path * ".composed-forward"

function _ordinary_write_composed_observation(
    request_path,
    records,
    input_sha256,
    target_sha256,
    parameter_generation_id,
)
    core = Kamerton
    bytes = core.write_tensor_pack(records)
    source = core._runner_source_context()
    header = Dict(
        "request_sha256" => bytes2hex(core.sha256(read(request_path))),
        "source_commit" => source.commit,
        "source_tree" => source.tree,
        "input_sha256" => input_sha256,
        "target_sha256" => target_sha256,
        "parameter_generation_id" => parameter_generation_id,
        "byte_count" => string(length(bytes)),
        "sha256" => bytes2hex(core.sha256(bytes)),
    )
    path = ordinary_composed_observation_path(request_path)
    ispath(path * ".tensorpack") || ispath(path * ".json") ?
    throw(RunnerError(:invalid_request, "composed observation already exists")) : nothing
    write(path * ".tensorpack", bytes)
    write(path * ".json", core._canonical_json(header))
    return nothing
end

function ordinary_composed_observation_export(
    trajectory,
    result,
    owned_runtime,
    extension,
    request_path,
    products,
)
    core = Kamerton
    phase, cache = ordinary_composed_incoming_cache(result)
    core.serialize_configuration(phase.configuration) ==
    core.serialize_configuration(trajectory.configuration) ||
        throw(RunnerError(:snapshot_binding_failed, "composed configuration differs"))
    imported = (
        input = cache.compute_input,
        client = trajectory.optimizer_trajectory.runtime_handle.backend_client,
        hardware_ordinal = trajectory.target_observation.pjrt_local_hardware_id,
    )
    # Check native target ownership before any device-to-host serialization.
    extension._require_reactant_observed_device(
        cache.target,
        imported.client,
        imported.hardware_ordinal,
    )
    records = extension._reactant_runner_retained_cache_records(
        trajectory.configuration,
        imported,
        extension._reactant_runner_retained_cache_values(cache, owned_runtime),
        owned_runtime,
    )
    output = only(record for record in records if record.name == "output")
    core.write_tensor_pack((output,)) == core.write_tensor_pack((products.output,)) ||
        throw(RunnerError(:snapshot_binding_failed, "composed public output differs"))
    return _ordinary_write_composed_observation(
        request_path,
        records,
        phase.input_sha256,
        phase.target_sha256,
        phase.source_state.parameter_generation_id.value,
    )
end

function ordinary_composed_compute_export(ctx, owner, entry, step, extension, request_path)
    core = Kamerton
    # Check native target and retained cache ownership before any host serialization.
    extension._reactant_verify_device_value(
        (entry.target, step.cache_d),
        ctx.client,
        ctx.hardware_ordinal,
    )
    host_cache = core.compute_activation_cache_to_host(ctx.backend, step.cache_d)
    records = core.compute_activation_cache_records(host_cache; include_aliases = false)
    output = only(record for record in records if record.name == "output")
    published_output = core._compute_cache_encode(
        "output",
        core.backend_to_host(ctx.backend, step.output_d),
    )
    core.write_tensor_pack((output,)) == core.write_tensor_pack((published_output,)) ||
        throw(RunnerError(:snapshot_binding_failed, "composed public output differs"))
    return _ordinary_write_composed_observation(
        request_path,
        records,
        entry.input_sha256,
        entry.target_sha256,
        owner.optimizer_state.parameter_generation_id.value,
    )
end

function ordinary_install_composed_observer(request_path)
    extension = Base.get_extension(Kamerton, :KamertonReactantExt)
    extension === nothing && error("composed observer requires the loaded extension")
    export_compute = ordinary_composed_compute_export
    Core.eval(
        extension,
        quote
            function _reactant_execute_train_step_kernel!(
                ctx,
                owner::Kamerton.ComputeTrainOwner,
                entry,
                freeze,
            )
                # Run the unified capture kernel so the observer reads the exact same-run cache.
                step =
                    _reactant_execute_train_step_capture_kernel!(ctx, owner, entry, freeze)
                $export_compute(ctx, owner, entry, step, $extension, $request_path)
                return (; step.output_d, step.loss_d, step.ig_d, step.grads_d)
            end
        end,
    )
    return nothing
end

function ordinary_composed_observation_command(arguments)
    core = Kamerton
    request, request_path, _ = core._runner_ordinary_invocation(arguments)
    request.verb == "train-step" ||
        throw(RunnerError(:invalid_request, "composed observation requires train-step"))
    backend = KamertonReactantHost._runner_reactant_backend(request.requested_execution)
    script =
        "include(" *
        repr(joinpath(@__DIR__, "../../../bin/reactant.jl")) *
        "); include(" *
        repr(joinpath(@__DIR__, "../../../bin/reactant_import.jl")) *
        "); include(" *
        repr(@__FILE__) *
        "); ordinary_install_composed_observer(" *
        repr(request_path) *
        "); exit(Base.invokelatest(reactant_ordinary_main, " *
        repr(collect(arguments)) *
        "; expected_backend=" *
        repr(backend) *
        "))"
    return KamertonReactantHost._reactant_probe_command(script, backend)
end

function ordinary_composed_observation_authenticate(header, published, source)
    core = Kamerton
    request = published.request
    header["request_sha256"] ==
    bytes2hex(core.sha256(core._runner_bytes(request.canonical_json))) &&
    header["source_commit"] == source.commit &&
    header["source_tree"] == source.tree ||
        throw(RunnerError(:snapshot_binding_failed, "composed request/source differs"))
    inputs = Dict(input.name => input for input in request.inputs)
    header["input_sha256"] == inputs["input"].sha256 &&
    header["target_sha256"] == inputs["target"].sha256 ||
        throw(RunnerError(:snapshot_binding_failed, "composed input identities differ"))
    report = Dict(core._parse_json(core._runner_bytes(published.report.bytes)).members)
    provenance = Dict(report["provenance"].members)
    before = Dict(Dict(provenance["update_evidence"].members)["before"].members)
    header["parameter_generation_id"] == before["parameter_generation_id"] ||
        throw(RunnerError(:snapshot_binding_failed, "composed incoming generation differs"))
    return nothing
end

function ordinary_composed_observation_read(
    base,
    identity,
    published,
    source,
    configuration,
)
    core = Kamerton
    path = ordinary_composed_observation_path(joinpath(base, identity * ".json"))
    header = core._runner_closed_object(
        core._parse_json(read(path * ".json")),
        (
            "request_sha256",
            "source_commit",
            "source_tree",
            "input_sha256",
            "target_sha256",
            "parameter_generation_id",
            "byte_count",
            "sha256",
        ),
        "test-only composed observation",
    )
    ordinary_composed_observation_authenticate(header, published, source)
    count = core._runner_byte_count(header["byte_count"], "composed pack extent")
    count < typemax(Int) || error("composed pack exceeds local indexing")
    bytes = open(path * ".tensorpack", "r") do stream
        read(stream, Int(count) + 1)
    end
    length(bytes) == count || error("composed pack extent differs")
    records = core.read_tensor_pack(
        bytes;
        expected_sha256 = header["sha256"],
        resource_budget = core.TensorPackResourceBudget(
            maximum_file_byte_count = count,
            maximum_tensor_count = count ÷ 64,
            maximum_total_payload_byte_count = count,
        ),
    )
    core._runner_cache_tensor_views(
        configuration,
        records;
        expected = core._runner_device_cache_plan(configuration),
    )
    output = only(record for record in records if record.name == "output")
    core.write_tensor_pack((output,)) ==
    core._runner_bytes(published.outputs["output"].bytes) ||
        throw(RunnerError(:snapshot_binding_failed, "composed published output differs"))
    return records
end
