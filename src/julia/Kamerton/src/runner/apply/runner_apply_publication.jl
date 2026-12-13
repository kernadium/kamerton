"""Compose the four next-state outputs and the PROTOCOL-001 update evidence from one candidate."""
function _runner_apply_products(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    parameters::ParameterRegistry,
    admitted,
    candidate;
    update_count_delta::UInt64 = UInt64(1),
)
    before_count = admitted.state.optimizer_state.cohort_ages.update_count
    after_count = candidate.state_and_ledger.optimizer_state.cohort_ages.update_count
    update_count_delta > 0 &&
    before_count <= typemax(UInt64) - update_count_delta &&
    after_count == before_count + update_count_delta || throw(
        OptimizerError(
            :invalid_phase_authority,
            "optimizer execution must advance the diagnostic update count by its completed step count",
        ),
    )
    declarations = Dict(output.name => output for output in request.expected_outputs)
    dump = _runner_dump_candidate_state(configuration, candidate)
    produced = _runner_next_state_payloads(declarations, candidate.parameter_registry, dump)
    evidence = _runner_update_evidence(
        artifacts,
        produced,
        parameters.parameter_generation_id.value,
        before_count,
        candidate,
        after_count,
    )
    return Tuple(produced[declaration.name] for declaration in request.expected_outputs),
    evidence
end

function _runner_apply_result(
    request::RunnerRequest,
    outputs::Tuple,
    evidence,
    source_configuration_sha256::String;
    train_steps::Vector{Any} = Any[],
)
    return _runner_operation_result(
        request,
        0,
        outputs;
        train_steps,
        update_evidence = evidence,
        source_state_configuration_sha256 = source_configuration_sha256,
    )
end

_runner_apply_failure(request::RunnerRequest, error) =
    _runner_optimizer_failure(request, error, "apply_optimizer")
