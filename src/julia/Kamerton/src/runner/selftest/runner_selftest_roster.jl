"""Declaration-only selftest roster from the retained shared inventory.

No fixture executes here. Expected outputs and comparison groups are copied
byte-for-value from the authenticated common producer, never recomputed from
Julia numerical results. Registration and TOL qualification remain separate.
"""
const _RUNNER_SELFTEST_INVENTORY_PATH = "tests/conformance/selftest-fixtures/manifest.json"

function _runner_selftest_inventory(bytes::Vector{UInt8})
    document = _runner_closed_object(
        _parse_json(bytes),
        (
            "artifact_set_kind",
            "artifacts",
            "common_output_encoding",
            "common_rows",
            "contract_id",
            "generation_identity",
            "retained_suite",
            "route_sources",
            "route_templates",
        ),
        "common selftest inventory",
    )
    _canonical_json(document) == bytes || throw(
        RunnerError(
            :invalid_result,
            "selftest inventory must be canonical JSON; regenerate it rather than editing stored answers",
        ),
    )
    _runner_closed_object(
        document["generation_identity"],
        (
            "canonical_numerics_id",
            "generator_id",
            "input_files",
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        ),
        "selftest generation identity",
    )
    return document
end

function _runner_read_selftest_inventory(
    path::String = joinpath(_runner_repository_root(), _RUNNER_SELFTEST_INVENTORY_PATH),
)
    path == joinpath(_runner_repository_root(), _RUNNER_SELFTEST_INVENTORY_PATH) &&
    !islink(path) || throw(
        RunnerError(
            :invalid_result,
            "selftest inventory is outside the generated entrypoint; use the generator-owned manifest, not a caller-selected answer file",
        ),
    )
    isfile(path) || throw(
        RunnerError(
            :invalid_result,
            "generated common selftest inventory is absent; run its generator before selftest",
        ),
    )
    bytes = read(path)
    _runner_selftest_inventory(bytes)
    return bytes
end

function _runner_declared_selftest_roster(engine::String, bytes::Vector{UInt8})
    inventory = _runner_selftest_inventory(bytes)
    rows = Any[Dict(row.members) for row in inventory["common_rows"]]
    for route in _runner_declared_execution_routes(engine)
        suffix = bytes2hex(sha256(_canonical_json(route)))
        for value in inventory["route_templates"]
            entry = Dict(value.members)
            entry["numeric_mode"] == route["compute_dtype"] || continue
            row = Dict(entry["row"].members)
            row["fixture_id"] *= "__" * suffix
            row["comparison"] = merge(
                Dict(row["comparison"].members),
                Dict{String,Any}("admitted_route" => route),
            )
            push!(rows, row)
        end
    end
    sort!(rows; by = row -> row["fixture_id"])
    return _canonical_json(rows)
end

function _runner_selftest_roster_sha256(engine::String)
    return bytes2hex(
        sha256(_runner_declared_selftest_roster(engine, _runner_read_selftest_inventory())),
    )
end
