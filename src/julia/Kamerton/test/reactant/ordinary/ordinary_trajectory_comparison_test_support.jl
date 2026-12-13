# Serialize actual ordinary outputs to the existing judges; no numeric predicates here.
function ordinary_trajectory_pack(payload)
    bytes = Kamerton._runner_bytes(payload.bytes)
    return read_tensor_pack(
        bytes;
        expected_sha256 = payload.reference.sha256,
        resource_budget = TensorPackResourceBudget(;
            maximum_file_byte_count = payload.reference.byte_count,
            maximum_tensor_count = payload.reference.byte_count ÷ 64,
            maximum_total_payload_byte_count = payload.reference.byte_count,
        ),
    )
end

function ordinary_trajectory_graph_transports(step, roster)
    phase = "apply" * lpad(string(step.index), 2, '0')
    return ordinary_graph_publication_transports(step, roster, phase)
end

function ordinary_graph_publication_transports(graph, roster, phase)
    core = Kamerton
    cache = core._runner_cache_decode(graph.forward.outputs["activation_cache"])
    products = (
        (; records = cache.records),
        (;
            backward_records = ordinary_trajectory_pack(
                graph.backward.outputs["backward_output"],
            ),
            gradient_records = ordinary_trajectory_pack(
                graph.backward.outputs["gradient_snapshot"],
            ),
        ),
    )
    return map(("forward", "backward"), products) do direction, observed
        fixture = calibrated_graph_fixture(roster, phase, direction)
        calibrated_graph_phase_input(
            fixture,
            calibrated_graph_observation(fixture, observed),
        )
    end
end

function ordinary_trajectory_optimizer_transport(step, trajectory, fixture)
    core = Kamerton
    # Decode only the actual published state/report; golden state is solely the judge's reference.
    state_inputs = merge(
        step.incoming,
        reactant_canonical_lifecycle_state(
            step.applied;
            history = get(step.incoming, "last_reset_event", nothing),
        ),
    )
    state = core._runner_train_step_state(trajectory.configuration, state_inputs)
    candidate = (; parameter_registry = state.parameters, state_and_ledger = state.state)
    return calibrated_optimizer_phase_input(fixture, candidate)
end

function ordinary_trajectory_transports(trajectory, roster)
    graph = Tuple(
        transport for step in trajectory.steps for
        transport in ordinary_trajectory_graph_transports(step, roster)
    )
    optimizer = Tuple(
        ordinary_trajectory_optimizer_transport(
            step,
            trajectory,
            calibrated_optimizer_fixture(
                roster,
                "apply" * lpad(string(step.index), 2, '0'),
            ),
        ) for step in trajectory.steps
    )
    return (; graph, optimizer)
end

function ordinary_trajectory_repeat_words(trajectory)
    return (
        Tuple(
            Tuple(
                step.applied.outputs["next_$role"].bytes for
                role in Kamerton._RUNNER_UPDATE_STATE_ROLES
            ) for step in trajectory.steps
        ),
        Tuple(
            trajectory.reset.outputs[name].bytes for
            name in sort!(collect(keys(trajectory.reset.outputs)))
        ),
        Tuple(
            (
                Tuple(
                    (
                        record.name,
                        record.dtype,
                        record.shape,
                        Kamerton._payload_bytes(record),
                    ) for record in
                    Kamerton._runner_cache_decode(step.forward.outputs["activation_cache"]).records
                ),
                step.forward.outputs["output"].bytes,
                step.forward.outputs["loss"].bytes,
                step.backward.outputs["backward_output"].bytes,
                step.backward.outputs["gradient_snapshot"].bytes,
            ) for step in trajectory.steps
        ),
    )
end
