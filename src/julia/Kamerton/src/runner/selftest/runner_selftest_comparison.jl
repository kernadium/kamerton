function _runner_selftest_graph_phase_bindings(
    context,
    comparison,
    phase,
    products,
    execution,
)
    declarations = [
        Dict(value.members) for
        value in comparison["comparisons"] if Dict(value.members)["phase"] == phase
    ]
    isempty(declarations) &&
        throw(RunnerError(:invalid_selftest_fixture, "selftest omits a graph phase"))
    expected = _runner_selftest_graph_store_records(
        _runner_selftest_pack(context, first(declarations)["expected_pack_identity"]),
        phase,
    )
    asset = _runner_selftest_asset(
        context,
        products.source,
        first(declarations)["tolerance_asset_identity"],
        "graph_phase_tolerance_v1",
    )
    asset["phase"] == phase && asset["numeric_mode"] == String(execution.compute_dtype) ||
        throw(RunnerError(:invalid_selftest_fixture, "tolerance phase or mode differs"))
    return declarations, expected, asset
end

"""Check the tolerance rule name after runtime payload authentication."""
function _runner_require_selftest_asset_generation(asset)
    asset["tolerance_decision_id"] == "TOL-001" ||
        throw(RunnerError(:invalid_selftest_fixture, "tolerance decision differs"))
    return nothing
end
# No reviewed catalog route identifies Julia's elementary implementation. Keep the
# binding set empty; the canonical seed's mpmath implementation is not this engine.
const _RUNNER_SELFTEST_JULIA_ELEMENTARY_BINDINGS = ()
const _RUNNER_SELFTEST_JULIA_ELEMENTARY_ENVELOPES = ()

# The selected tolerance codec decodes canonical integral-looking binary64
# numbers outside the interoperable integer domain as Float64, not BigInt.
# Extents/counts stay decimal strings or bounded exact integers in that codec.
function _tolerance_json_numbers(value)
    value isa Integer &&
        !(value isa Bool) &&
        abs(big(value)) > _MAXIMUM_SAFE_JSON_INTEGER &&
        return Float64(value)
    value isa _JsonObject && return _JsonObject(
        Pair{String,Any}[
            name => _tolerance_json_numbers(item) for (name, item) in value.members
        ],
    )
    value isa Vector && return Any[_tolerance_json_numbers(item) for item in value]
    return value
end

function _runner_selftest_pack(context, identity)
    bytes = _runner_selftest_bytes(context.suite_root, identity)
    document = identity isa _JsonObject ? Dict(identity.members) : identity
    records = read_tensor_pack(
        bytes;
        expected_sha256 = document["sha256"],
        resource_budget = _runner_byte_length_tensorpack_budget(bytes, 64),
    )
    return Dict(record.name => record for record in records)
end

function _runner_selftest_pack_identity(bytes::Vector{UInt8})
    return Dict{String,Any}(
        "contract_id" => "kamerton:tensorpack:1.0",
        "media_type" => "application/vnd.kamerton.tensorpack.v1",
        "byte_count" => string(length(bytes)),
        "sha256" => bytes2hex(sha256(bytes)),
    )
end

"""Report carrier only. Nested comparison pack identities retain their four fields."""
function _runner_selftest_named_pack(name, identity)
    fields = identity isa _JsonObject ? Dict(identity.members) : identity
    return merge(Dict{String,Any}("name" => name), fields)
end

function _runner_selftest_retain_pack_identities!(
    expected_ids,
    observed_ids,
    seen,
    name,
    expected,
    observed,
)
    answer = _runner_selftest_named_pack(name, expected)
    actual = _runner_selftest_named_pack(name, observed)
    if haskey(seen, name)
        index = seen[name]
        _canonical_json(expected_ids[index]) == _canonical_json(answer) &&
        _canonical_json(observed_ids[index]) == _canonical_json(actual) || throw(
            RunnerError(
                :invalid_result,
                "selftest pack observations disagree across roles",
            ),
        )
    else
        push!(expected_ids, answer)
        push!(observed_ids, actual)
        seen[name] = length(expected_ids)
    end
    return nothing
end

function _runner_selftest_graph_pack_name(phase)
    phase == "canonical_forward_v1" && return "phase01_expected_forward"
    phase == "canonical_backward_v1" && return "phase01_expected_backward"
    throw(RunnerError(:invalid_selftest_fixture, "selftest graph phase differs"))
end

function _runner_selftest_optimizer_pack_name(step, group)
    state = Dict(step["expected_state"].members)
    role = group == "master_parameters" ? "parameters" : "optimizer_state_tensorpack"
    return Dict(state[role].members)["role"]
end

function _runner_selftest_asset(context, source, identity, kind::String)
    reference = identity isa _JsonObject ? Dict(identity.members) : identity
    matches = filter(
        value ->
            value["sha256"] == reference["sha256"] &&
            value["contract_id"] == "kamerton:tolerance:1.0",
        collect(values(source.artifacts)),
    )
    length(matches) == 1 || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "tolerance asset is not in selected retained case",
        ),
    )
    bytes = _runner_selftest_bytes(context.suite_root, only(matches))
    length(bytes) == _runner_byte_count(reference["byte_count"], "tolerance extent") ||
        throw(RunnerError(:invalid_selftest_fixture, "tolerance identities disagree"))
    wrapper = _runner_closed_object(
        _tolerance_json_numbers(_runner_selftest_json(bytes)),
        ("artifact_kind", "contract_id", "payload"),
        "tolerance wrapper",
    )
    wrapper["contract_id"] == "kamerton:tolerance:1.0" &&
    wrapper["artifact_kind"] == kind ||
        throw(RunnerError(:invalid_selftest_fixture, "tolerance wrapper kind differs"))
    fields =
        kind == "graph_phase_tolerance_v1" ?
        (
            "asset_version",
            "comparisons",
            "generation_route_contributions",
            "numeric_mode",
            "phase",
            "route_envelope_requirements",
            "tolerance_decision_id",
        ) :
        (
            "asset_version",
            "exact_update_count",
            "first_beta_product",
            "first_moments",
            "master_parameters",
            "route_envelope_requirements",
            "second_beta_product",
            "second_moments",
            "tolerance_decision_id",
        )
    asset = _runner_closed_object(wrapper["payload"], fields, "tolerance asset")
    _runner_require_selftest_asset_generation(asset)
    return asset
end


function _runner_selftest_backward_store_name(name::String)
    name == "loss" && return name
    name == "input_gradient" && return "input_projection.input_gradient"
    name == "final_normalization.normalization_scale" &&
        return "final_normalization.scale_gradient"
    endswith(name, ".normalization_scale") &&
        return chop(name; tail = length(".normalization_scale")) *
               ".normalization.scale_gradient"
    return name * "_gradient"
end

"""Existing canonical phase-to-store projection, applied to retained pack names only."""
function _runner_selftest_graph_store_records(records, phase::String)
    projected = Dict{String,TensorRecord}()
    for (name, record) in records
        name = name::String
        site = if phase == "canonical_forward_v1"
            name in ("prediction", "logits") ? "output_projection" : name
        else
            _runner_selftest_backward_store_name(name)
        end
        haskey(projected, site) &&
            throw(RunnerError(:invalid_selftest_fixture, "duplicate projected graph store"))
        projected[site] = record
    end
    return projected
end

function _runner_selftest_graph_result(
    context,
    row,
    execution,
    executor::AbstractRunnerExecutor,
)
    products = _runner_selftest_graph_products(executor, context, row, execution)
    comparison = Dict(row["comparison"].members)
    evidence = Any[]
    expected_identities, observed_identities = Any[], Any[]
    seen = Dict{String,Int}()
    for (phase, records) in (
        ("canonical_forward_v1", products.forward_records),
        ("canonical_backward_v1", products.backward_records),
    )
        declarations, expected, asset = _runner_selftest_graph_phase_bindings(
            context,
            comparison,
            phase,
            products,
            execution,
        )
        candidate = Dict(record.name => record for record in records)
        observed_identity = _runner_selftest_pack_identity(write_tensor_pack(records))
        result = _tolerance_compare_graph_observables(
            asset,
            declarations,
            expected,
            candidate,
            _RUNNER_SELFTEST_JULIA_ELEMENTARY_BINDINGS,
            _RUNNER_SELFTEST_JULIA_ELEMENTARY_ENVELOPES,
        )
        result_document = _tolerance_result_document(result)
        for declaration in declarations
            _runner_selftest_retain_pack_identities!(
                expected_identities,
                observed_identities,
                seen,
                products.source.artifacts[_runner_selftest_graph_pack_name(phase)]["role"],
                declaration["expected_pack_identity"],
                observed_identity,
            )
            push!(
                evidence,
                merge(
                    declaration,
                    Dict(
                        "observed_pack_identity" => observed_identity,
                        "tolerance_result" => result_document,
                    ),
                ),
            )
        end
    end
    verdict =
        _runner_selftest_verdict(value["tolerance_result"]["status"] for value in evidence)
    return _runner_selftest_numerical_row_result(
        row,
        execution,
        expected_identities,
        observed_identities,
        "comparisons",
        evidence,
        verdict,
    )
end
