function _runner_selftest_optimizer_step_bindings(context, product, step, index)
    step["apply_index"] == string(index) &&
    step["asset_version"] == "tol001_optimizer_apply_asset_v1" || throw(
        RunnerError(:invalid_selftest_fixture, "optimizer step order or version differs"),
    )
    expected_state = _runner_closed_object(
        step["expected_state"],
        (
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
        ),
        "expected optimizer state",
    )
    golden = _runner_selftest_optimizer_state(
        context,
        product.configuration,
        Tuple(pairs(expected_state)),
    )
    groups = Tuple(Dict(value.members) for value in step["groups"])
    Tuple(group["group"] for group in groups) == _RUNNER_SELFTEST_OPTIMIZER_GROUPS ||
        throw(RunnerError(:invalid_selftest_fixture, "optimizer comparison groups differ"))
    first_entry = Dict(first(first(groups)["comparisons"]).members)
    asset = _runner_selftest_asset(
        context,
        product.source,
        first_entry["tolerance_asset_identity"],
        "optimizer_apply_tolerance_v1",
    )
    asset["exact_update_count"] == step["exact_update_count"] || throw(
        RunnerError(:invalid_selftest_fixture, "step update count differs from asset"),
    )
    return groups, asset, golden
end

function _runner_selftest_optimizer_observed_state(product, index, asset, golden)
    candidate = product.products[index].candidate
    result = _tolerance_result_document(
        _tolerance_compare_optimizer_state(
            asset,
            product.configuration,
            golden,
            candidate,
            _RUNNER_SELFTEST_JULIA_ELEMENTARY_BINDINGS,
            _RUNNER_SELFTEST_JULIA_ELEMENTARY_ENVELOPES,
        ),
    )
    parameter_identity = _runner_selftest_pack_identity(
        write_tensor_pack(_engine_state_records(candidate.parameter_registry)),
    )
    state_identity = _runner_selftest_pack_identity(
        write_tensor_pack(
            _optimizer_state_records(
                candidate.state_and_ledger.optimizer_state,
                product.configuration.model_configuration,
            ),
        ),
    )
    return candidate, result, parameter_identity, state_identity
end

function _runner_selftest_optimizer_steps(
    context,
    variant,
    product,
    expected_identities,
    observed_identities,
)
    steps = Any[]
    for (index, step_value) in enumerate(variant["steps"])
        step = Dict(step_value.members)
        groups, asset, golden =
            _runner_selftest_optimizer_step_bindings(context, product, step, index)
        candidate, result, parameter_identity, state_identity =
            _runner_selftest_optimizer_observed_state(product, index, asset, golden)
        observed_groups = Any[]
        seen = Dict{String,Int}()
        for group in groups
            entries = Any[]
            asset_rows =
                group["group"] in _RUNNER_SELFTEST_OPTIMIZER_GROUPS[1:3] ?
                asset[group["group"]] : [asset[group["group"]]]
            Tuple(Dict(value.members)["comparison_id"] for value in group["comparisons"]) ==
            Tuple(Dict(value.members)["comparison_id"] for value in asset_rows) || throw(
                RunnerError(
                    :invalid_selftest_fixture,
                    "optimizer declared comparisons differ from whole asset",
                ),
            )
            observed_identity =
                group["group"] == "master_parameters" ? parameter_identity : state_identity
            for value in group["comparisons"]
                declaration = Dict(value.members)
                _runner_selftest_retain_pack_identities!(
                    expected_identities,
                    observed_identities,
                    seen,
                    _runner_selftest_optimizer_pack_name(step, group["group"]),
                    declaration["expected_pack_identity"],
                    observed_identity,
                )
                push!(
                    entries,
                    merge(
                        declaration,
                        Dict(
                            "observed_pack_identity" => observed_identity,
                            "tolerance_result" => result,
                        ),
                    ),
                )
            end
            push!(
                observed_groups,
                Dict("group" => group["group"], "comparisons" => entries),
            )
        end
        push!(
            steps,
            merge(
                step,
                Dict(
                    "groups" => observed_groups,
                    "observed_update_count" => string(
                        candidate.state_and_ledger.optimizer_state.cohort_ages.update_count,
                    ),
                ),
            ),
        )
    end
    return steps
end

const _RUNNER_SELFTEST_OPTIMIZER_GROUPS = (
    "master_parameters",
    "first_moments",
    "second_moments",
    "first_beta_product",
    "second_beta_product",
)


function _runner_selftest_optimizer_result(
    context,
    row,
    execution,
    executor::AbstractRunnerExecutor,
)
    products = _runner_selftest_optimizer_products(context, row, execution, executor)
    comparison = Dict(row["comparison"].members)
    evidence, expected_identities, observed_identities = Any[], Any[], Any[]
    for (value, product) in zip(comparison["variants"], products)
        variant = Dict(value.members)
        steps = _runner_selftest_optimizer_steps(
            context,
            variant,
            product,
            expected_identities,
            observed_identities,
        )
        push!(evidence, merge(variant, Dict("steps" => steps)))
    end
    statuses = [
        entry["tolerance_result"]["status"] for variant in evidence for
        step in variant["steps"] for group in step["groups"] for
        entry in group["comparisons"]
    ]
    verdict = _runner_selftest_verdict(statuses)
    return _runner_selftest_numerical_row_result(
        row,
        execution,
        expected_identities,
        observed_identities,
        "variants",
        evidence,
        verdict,
    )
end
