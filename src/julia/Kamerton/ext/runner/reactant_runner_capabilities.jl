
function _reactant_capability_witnesses(fixture, results, owned_capability)
    engine = Kamerton
    environment = Bool(only(Array(results[9])))
    expectations = owned_capability.witness_expectations()
    witnesses = engine._StrictMathWitness[engine._StrictMathWitness(
        "environment",
        UInt64(1),
        UInt64(environment),
        environment,
    )]
    for (prefix, rows, values, valid) in (
        ("log32", fixture.logarithm_rows, Array(results[1]), Array(results[4])),
        ("div32", fixture.division_rows, Array(results[2]), Array(results[5])),
        ("sqrt32", fixture.square_root_rows, Array(results[3]), Array(results[6])),
    )
        for (index, row) in enumerate(rows)
            witness_id = "$prefix.$(index - 1)"
            expected = expectations[length(witnesses)+1]
            if expected.word == engine._STRICT_WITNESS_REFUSAL || !valid[index]
                # A false device status follows the same checked execution boundary
                # as the graph operators, rather than claiming an IEEE NaN is a refusal.
                refused = try
                    _require_finite_status(valid[index])
                    false
                catch error
                    error isa engine.DataTypeError || rethrow()
                    true
                end
                observed =
                    refused ? engine._STRICT_WITNESS_REFUSAL :
                    UInt64(reinterpret(UInt32, values[index]))
                push!(
                    witnesses,
                    engine._StrictMathWitness(
                        witness_id,
                        expected.word,
                        observed,
                        expected.word == observed,
                    ),
                )
            else
                push!(
                    witnesses,
                    engine._strict_value_witness(
                        witness_id,
                        row.expected_bits,
                        row.expected_class,
                        values[index],
                    ),
                )
            end
        end
    end
    return Tuple(witnesses)
end

"""Retain the optimized executable actually called on the observed device, not pre-lowering IR."""
function _reactant_capability_matmul_probes(client, observation, owned_capability)
    engine = Kamerton
    probes = Any[]
    for (dtype, storage) in (("bf16", Core.BFloat16), ("fp32", Float32))
        left = Reactant.to_rarray(fill(storage(0.5), 8, 8))
        right = Reactant.to_rarray(fill(storage(0.25), 8, 8))
        for allocation in (left, right)
            _require_reactant_observed_device(
                allocation,
                client,
                observation.pjrt_local_hardware_id,
            )
        end
        compiled = Reactant.@compile compile_options =
            _reactant_autotune_compile_options(; synchronous = true) _traced_capability_matmul_probe(
            left,
            right,
        )
        result, finite = compiled(left, right)
        _require_reactant_observed_device(
            result,
            client,
            observation.pjrt_local_hardware_id,
        )
        _require_finite_status(finite)
        all(==(storage(1)), Array(result)) || throw(
            owned_capability.failure(
                :capabilities_execution_failed,
                "Reactant executed matmul qualification returned an incorrect product",
            ),
        )
        modules = String[
            sprint(show, module_ir) for
            module_ir in Reactant.XLA.get_hlo_modules(compiled.exec)
        ]
        targets = owned_capability.vendor_targets(modules)
        push!(
            probes,
            Dict{String,Any}(
                "dtype" => dtype,
                "executed" => true,
                "hlo_modules" => modules,
                "vendor_custom_call_targets" => targets,
                "library_accelerated" => isempty(targets) ? "not_claimed" : true,
            ),
        )
    end
    return probes
end

const _REACTANT_CAPABILITY_CACHE_LOCK = ReentrantLock()
const _REACTANT_CAPABILITY_DTYPE_PROBES = Dict{Tuple{String,Int64},Any}()
const _REACTANT_CAPABILITY_RUNTIME_SHA256 = Dict{Tuple{String,Int64,Float64},String}()

function _reactant_cached_runtime_sha256(engine, runtime_path::String)
    file_stat = stat(runtime_path)
    cache_key = (runtime_path, Int64(file_stat.size), Float64(file_stat.mtime))
    return lock(_REACTANT_CAPABILITY_CACHE_LOCK) do
        get!(_REACTANT_CAPABILITY_RUNTIME_SHA256, cache_key) do
            bytes2hex(open(engine.sha256, runtime_path))
        end
    end
end

function _reactant_compiled_dtype_probe(backend_id::String, hardware_id::Int64, dtype_input)
    cache_key = (backend_id, hardware_id)
    return lock(_REACTANT_CAPABILITY_CACHE_LOCK) do
        get!(_REACTANT_CAPABILITY_DTYPE_PROBES, cache_key) do
            Reactant.@compile compile_options =
                _reactant_autotune_compile_options(; synchronous = true) _traced_reactant_dtype_probe(
                dtype_input,
            )
        end
    end
end

const _REACTANT_UNOBSERVED_TARGET = (
    observed = false,
    explanation = "the selected PJRT allocation could not establish its exact target join",
)

function _reactant_observe_capability_target(engine, dtype_input, client, device_id::String)
    return try
        _reactant_executed_target_observation(
            dtype_input,
            client,
            device_id,
            _runner_reactant_cpu_target_join;
            compute_cpu_sha256 = true,
        )
    catch error
        error isa engine.CapabilityRefused &&
        error.message == "target_identity_not_observed" || rethrow()
        nothing
    end
end

function _reactant_capability_target_join(engine, observation, owned_capability)
    if observation.scheme == engine._RUNNER_HOST_TARGET_SCHEME
        hasproperty(observation, :runtime_sha256) ||
            throw(engine.CapabilityRefused("target_identity_not_observed"))
        return owned_capability.cpu_target_record(observation, observation.runtime_sha256)
    end
    shim = only(
        _reactant_loaded_build_artifacts(
            owned_capability.loaded_artifact,
            owned_capability.failure,
        ),
    )
    return Dict{String,Any}(
        "pjrt_local_hardware_id" => string(observation.pjrt_local_hardware_id),
        "hip_device_ordinal" => string(observation.hip_device_ordinal),
        "target_value" => observation.value,
        "runtime_version" => string(observation.runtime_version),
        "runtime_path" => observation.runtime_path,
        "runtime_sha256" =>
            _reactant_cached_runtime_sha256(engine, observation.runtime_path),
        "shim_path" => shim["path"],
        "shim_sha256" => shim["sha256"],
    )
end

function _reactant_runtime_identity(engine, observation)
    return observation.scheme == engine._RUNNER_HOST_TARGET_SCHEME ?
           "Reactant $(Base.pkgversion(Reactant)) / PJRT CPU" :
           "Reactant $(Base.pkgversion(Reactant)) / HIP $(observation.runtime_version)"
end

function _reactant_probe_resident_forward(evidence, owned_capability)
    owned_capability.prediction_fixture === nothing && return evidence
    prepared = owned_capability.prediction_fixture()
    engine_id = prepared.configuration.execution_configuration.engine_id
    rows = Kamerton._runner_observe_resident_forward_rows(
        engine_id;
        probe = fixture -> begin
            route_execution = fixture.configuration.execution_configuration
            Kamerton._julia_reactant_backend_id(route_execution) ==
            owned_capability.backend_id || throw(
                Kamerton.CapabilityRefused(
                    "reactant_resident_prediction_route_not_implemented",
                ),
            )
            Kamerton._runner_resident_prediction_probe(fixture)
        end,
    )
    return merge(evidence, (; resident_forward_sequence = rows))
end

function _reactant_observe_target_context(engine, owned_capability, device_id::String)
    client = _require_reactant_optimizer_backend(owned_capability.backend_id)
    dtype_input = Reactant.to_rarray(Float32[1.5])
    observation =
        _reactant_observe_capability_target(engine, dtype_input, client, device_id)
    return client, dtype_input, observation
end

function _reactant_observed_target_record(engine, observation, owned_capability, words)
    return (;
        observed = true,
        target_value = observation.value,
        target_join = _reactant_capability_target_join(
            engine,
            observation,
            owned_capability,
        ),
        dtype_words = words,
        toolchain = _reactant_runtime_toolchain(observation, owned_capability.failure),
        runtime_identity = _reactant_runtime_identity(engine, observation),
    )
end

function _reactant_dtype_predicate_rows(owned_capability, words, accelerated)
    return Any[
        Dict{String,Any}(
            "dtype" => dtype,
            "type_present" => words[index] == owned_capability.dtype_probe_expected[index],
            "library_accelerated" => accelerated(index),
            "native_matrix_core_on_this_device" => "not_claimed",
        ) for (index, dtype) in enumerate(owned_capability.capability_dtypes)
    ]
end

function _reactant_runner_ordinary_observation(device_id::String, sources)
    engine = Kamerton
    owned_capability = sources.owned_capability
    client, dtype_input, observation =
        _reactant_observe_target_context(engine, owned_capability, device_id)
    observation === nothing && return _REACTANT_UNOBSERVED_TARGET
    hardware_id = Int64(observation.pjrt_local_hardware_id)
    _require_reactant_observed_device(
        dtype_input,
        client,
        observation.pjrt_local_hardware_id,
    )
    compiled = _reactant_compiled_dtype_probe(
        owned_capability.backend_id,
        hardware_id,
        dtype_input,
    )
    bf16_result, fp32_result = compiled(dtype_input)
    for allocation in (bf16_result, fp32_result)
        _require_reactant_observed_device(
            _reactant_graph_device_storage(allocation),
            client,
            observation.pjrt_local_hardware_id,
        )
    end
    words = engine._runner_array_dtype_words(bf16_result, fp32_result)
    dtype_predicates =
        _reactant_dtype_predicate_rows(owned_capability, words, _ -> "not_claimed")
    return merge(
        _reactant_observed_target_record(engine, observation, owned_capability, words),
        (; dtype_predicates),
    )
end

function _reactant_runner_capability_observation(device_id::String, sources)
    engine = Kamerton
    owned_capability = sources.owned_capability
    client, dtype_input, observation =
        _reactant_observe_target_context(engine, owned_capability, device_id)
    observation === nothing && return _REACTANT_UNOBSERVED_TARGET
    fixture, arrays =
        _reactant_capability_fixture_inputs(engine, dtype_input, client, observation)
    compiled = Reactant.@compile compile_options =
        _reactant_autotune_compile_options(; synchronous = true) _traced_reactant_capability_battery(
        arrays...,
    )
    results = compiled(arrays...)
    words, basic = _reactant_capability_scalar_evidence(
        engine,
        fixture,
        results,
        client,
        observation,
        owned_capability,
    )
    # Retain complete evidence even when exact scalar witnesses fail. Their false
    # predicate is not a global refusal of default graph repeatability.
    probes = _reactant_capability_matmul_probes(client, observation, owned_capability)
    registrations = owned_capability.registrations()
    evidence = _reactant_capability_route_evidence(
        owned_capability,
        basic,
        words,
        probes,
        registrations,
    )
    return _reactant_probe_resident_forward(evidence, owned_capability)
end

function _reactant_capability_fixture_inputs(engine, dtype_input, client, observation)
    fixture = engine._AUTHENTICATED_STRICT_MATH_FIXTURE[]
    fixture === nothing &&
        throw(engine.StrictMathFixtureError("strict fixture is not authenticated"))
    arrays = (
        Reactant.to_rarray(
            Float32[reinterpret(Float32, row.input_bits) for row in fixture.logarithm_rows],
        ),
        Reactant.to_rarray(
            Float32[
                reinterpret(Float32, row.numerator_bits) for row in fixture.division_rows
            ],
        ),
        Reactant.to_rarray(
            Float32[
                reinterpret(Float32, row.denominator_bits) for row in fixture.division_rows
            ],
        ),
        Reactant.to_rarray(
            Float32[
                reinterpret(Float32, row.input_bits) for row in fixture.square_root_rows
            ],
        ),
        dtype_input,
    )
    for allocation in arrays
        _require_reactant_observed_device(
            allocation,
            client,
            observation.pjrt_local_hardware_id,
        )
    end
    return fixture, arrays
end

function _reactant_capability_scalar_evidence(
    engine,
    fixture,
    results,
    client,
    observation,
    owned_capability,
)
    for allocation in results
        _require_reactant_observed_device(
            _reactant_graph_device_storage(allocation),
            client,
            observation.pjrt_local_hardware_id,
        )
    end
    witnesses = _reactant_capability_witnesses(fixture, results, owned_capability)
    words = engine._runner_array_dtype_words(results[7], results[8])
    basic = merge(
        _reactant_observed_target_record(engine, observation, owned_capability, words),
        (; witnesses),
    )
    return words, basic
end

function _reactant_capability_route_evidence(
    owned_capability,
    basic,
    words,
    probes,
    registrations,
)
    return merge(
        basic,
        (;
            matmul_probes = probes,
            dtype_predicates = _reactant_dtype_predicate_rows(
                owned_capability,
                words,
                index -> probes[index]["library_accelerated"],
            ),
            provider_predicates = Kamerton._runner_target_only_provider_predicates(
                registrations,
            ),
            topology_queries = Any[
                Dict{String,Any}(
                    "fact_id" => fact,
                    "query_result" => "not_exposed",
                    "runtime_property" => "pinned_pjrt_client_does_not_expose_" * fact,
                    "reason_code" => "runtime_query_not_exposed",
                ) for fact in owned_capability.topology_slot_ids
            ],
        ),
    )
end
