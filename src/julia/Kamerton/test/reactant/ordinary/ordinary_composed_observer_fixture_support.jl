# Synthetic host controls for the test seam; never physical numerical evidence.
function ordinary_composed_observer_owners(fixture)
    core = Kamerton
    admitted = core._runner_train_step_state(fixture.configuration, fixture.initial)
    generation = (;
        parameter_generation_id = admitted.parameters.parameter_generation_id,
        owner = Ref(0),
    )
    backward = (; parameter_generation = generation)
    cache = (;
        parameter_generation = generation,
        compute_input = :synthetic_input,
        target = :synthetic_target,
    )
    phase = (;
        fixture.configuration,
        parameter_generation = generation,
        result = backward,
        source_state = (; parameter_generation_id = generation.parameter_generation_id),
        input_sha256 = fixture.initial["input"].reference.sha256,
        target_sha256 = fixture.initial["target"].reference.sha256,
    )
    result =
        (; _phase = phase, forward_result = (; _cache = cache), backward_result = backward)
    trajectory = (;
        fixture.configuration,
        optimizer_trajectory = (; runtime_handle = (; backend_client = :synthetic_client)),
        target_observation = (; pjrt_local_hardware_id = 0),
    )
    return (; generation, cache, result, trajectory)
end

function ordinary_composed_observer_records(configuration)
    core = Kamerton
    records = Tuple(
        TensorRecord(;
            name,
            dtype,
            shape,
            payload = zeros(UInt8, Int(prod(shape)) * (dtype === core.BF16 ? 2 : 4)),
        ) for (name, dtype, shape) in core._runner_device_cache_plan(configuration)
    )
    return records
end

function ordinary_composed_observer_port(records, cache)
    checks = Symbol[]
    extension = (;
        _require_reactant_observed_device = (allocation, client, ordinal) -> begin
            allocation === :synthetic_target && client === :synthetic_client && ordinal == 0 || error("foreign synthetic device")
            push!(checks, :target)
        end,
        _reactant_runner_retained_cache_values = (observed, runtime) -> begin
            observed === cache || error("foreign synthetic cache")
            push!(checks, :cache)
            return records
        end,
        _reactant_runner_retained_cache_records = (
            configuration,
            imported,
            values,
            runtime,
        ) -> begin
            values === records || error("foreign synthetic records")
            push!(checks, :records)
            return records
        end,
    )
    return (; extension, checks)
end

function ordinary_composed_observer_publication(prepared, generation, output)
    core = Kamerton
    report = core._canonical_json(
        Dict(
            "provenance" => Dict(
                "update_evidence" => Dict(
                    "before" => Dict(
                        "parameter_generation_id" =>
                            generation.parameter_generation_id.value,
                    ),
                ),
            ),
        ),
    )
    published = (;
        prepared.request,
        report = RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "parameter_state_report",
                core._RUNNER_PROTOCOL_CONTRACT_ID,
                "application/json",
                "synthetic-report.json",
            ),
            report,
        ),
        outputs = Dict(
            "output" => RunnerArtifactPayload(
                only(
                    row for
                    row in prepared.request.expected_outputs if row.name == "output"
                ),
                write_tensor_pack((output,)),
            ),
        ),
    )
    return published
end

function ordinary_composed_observer_fixture(base)
    fixture = ordinary_adversary_apply_fixture()
    prepared = ordinary_trajectory_cli_prepare(
        base,
        fixture.configuration,
        "train-step",
        "observer-control",
        fixture.initial;
        roles = Kamerton._RUNNER_TRAIN_STEP_OUTPUTS,
    )
    owners = ordinary_composed_observer_owners(fixture)
    records = ordinary_composed_observer_records(fixture.configuration)
    products = (; output = only(record for record in records if record.name == "output"))
    port = ordinary_composed_observer_port(records, owners.cache)
    published =
        ordinary_composed_observer_publication(prepared, owners.generation, products.output)
    source = (; commit = BACKWARD_SOURCE_COMMIT, tree = BACKWARD_SOURCE_TREE)
    return (; fixture, prepared, owners..., products, records, port..., published, source)
end
